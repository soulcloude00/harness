"""Harbor installed-agent adapter for `arh` (Terminal-Bench and other Harbor datasets).

Usage (from the repo root, after building a static Linux binary):

    cargo zigbuild --release -p harness-cli --target x86_64-unknown-linux-musl
    PYTHONPATH=examples/harbor OPENAI_API_KEY=$SUBQ_API_KEY \\
      harbor run -d terminal-bench/terminal-bench@4.1.0 -e modal \\
        -a arh_agent:ArhAgent -m openai/subq-savant-1.4 --base-url https://api.subq.ai/v1

`ARH_LINUX_BINARY` overrides the binary path; `ARH_HARNESS` picks the harness (default
flow); `ARH_ATTEMPTS=N` runs best-of-N (N times the cost); `ARH_CROSS_CHECK=1` has a second
agent re-derive the key results before the run finishes (its events go to `check.jsonl`);
`ARH_TIME_LIMIT=SECS` tells the agent its time budget (set it to the task's agent timeout;
Harbor doesn't pass that to agents). The run's session log becomes an ATIF trajectory (`trajectory.json`).
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, override

from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ProviderAccess
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from harbor.utils.trajectory_utils import format_trajectory_json

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_BINARY = _REPO / "target/x86_64-unknown-linux-musl/release/arh"
_REMOTE_BINARY = "/usr/local/bin/arh"
_EVENTS = "arh.jsonl"
_STDERR = "arh.stderr.txt"
_TRAJECTORY = "trajectory.json"
_DONE = "arh.exit"
_CHECK = "check.jsonl"
_POLL_SECONDS = 20
_MAX_POLL_FAILURES = 30
_SAVE_EVERY_POLLS = 5


def _iso(seconds: Any) -> str | None:
    try:
        return datetime.fromtimestamp(int(seconds), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


class ArhAgent(BaseInstalledAgent):
    """Runs `arh -p` (headless) in the task container against an OpenAI-compatible endpoint."""

    capabilities = AgentCapabilities(base_url=True, atif=True)
    MODEL_CONNECTION = ModelConnectionSpec(
        base_url_destination_names={"default": None},
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["OPENAI_API_KEY"],
            base_url_candidate_names=["OPENAI_BASE_URL", "OPENAI_API_BASE"],
        ),
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
    )

    @staticmethod
    @override
    def name() -> str:
        return "arh"

    @override
    def get_version_command(self) -> str | None:
        return f"{_REMOTE_BINARY} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        return stdout.strip().removeprefix("arh").strip() or stdout.strip()

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        # arh speaks HTTP through the curl binary.
        await self.ensure_system_dependencies(environment, ("curl",))
        binary = Path(os.environ.get("ARH_LINUX_BINARY", _DEFAULT_BINARY))
        if not binary.is_file():
            raise FileNotFoundError(
                f"no Linux arh binary at {binary}; build it with `cargo zigbuild --release "
                "-p harness-cli --target x86_64-unknown-linux-musl` or set ARH_LINUX_BINARY"
            )
        await environment.upload_file(binary, "/tmp/arh")
        await self.exec_as_root(
            environment,
            command=f"install -m 0755 /tmp/arh {_REMOTE_BINARY} && rm -f /tmp/arh && "
            f"{_REMOTE_BINARY} --version",
        )

    def _endpoint_args(self, env: dict[str, str]) -> str:
        if not self.model_name:
            raise ValueError("pass -m provider/model, e.g. openai/subq-savant-1.4")
        model = self.model_name.split("/", 1)[-1]
        access = self.model_connection
        base_url = access.execution_base_url or ""
        if access.api_key:
            env["ARH_API_KEY"] = access.api_key
        if model.startswith("subq-") or "subq.ai" in base_url:
            # The built-in SubQ endpoint carries the model's profile (4M window, reasoning).
            if access.api_key:
                env["SUBQ_API_KEY"] = access.api_key
            return f"--endpoint subq --model {shlex.quote(model)}"
        args = f"--endpoint openai --model {shlex.quote(model)} --api-key-env ARH_API_KEY"
        if base_url:
            args += f" --base-url {shlex.quote(base_url)}"
        return args

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        env: dict[str, str] = {}
        endpoint = self._endpoint_args(env)
        harness = os.environ.get("ARH_HARNESS", "flow")
        attempts = int(os.environ.get("ARH_ATTEMPTS", "1"))
        # Tasks write answers outside any one folder (/results, /app); the container is
        # throwaway, so best-of-N tracks the whole machine except system folders.
        var = f"ARH_TASK_{uuid.uuid4().hex.upper()}"
        env[var] = instruction
        logs = self.environment_logs_dir
        # The logs folder is being written throughout; restoring it would rewind the logs.
        extra = (
            f" --attempts {attempts} --attempts-scope system "
            f"--attempts-skip {shlex.quote(str(logs))}"
            if attempts > 1
            else ""
        )
        limit = int(os.environ.get("ARH_TIME_LIMIT", "0") or 0)
        if limit > 0:
            # Leave room to stop cleanly and save logs before the hard kill.
            extra += f" --time-limit {max(limit - 600, 60)}"
        check_env = ""
        if os.environ.get("ARH_CROSS_CHECK", "").lower() in ("1", "true", "yes"):
            extra += " --cross-check"
            check_env = f"ARH_CHECK_LOG={shlex.quote(str(logs / _CHECK))} "
        events = shlex.quote(str(logs / _EVENTS))
        stderr = shlex.quote(str(logs / _STDERR))
        done = shlex.quote(str(logs / _DONE))
        # Start arh detached and poll for it. A trial can run for hours; one exec stream held
        # open that long dies with the provider's connection (Modal drops long gRPC streams),
        # which kills the trial. Polling makes a dropped connection cost one poll, not the run.
        script = (
            "#!/bin/sh\n"
            # The task container is the sandbox, and tasks install system packages: no bwrap.
            f"{check_env}{_REMOTE_BINARY} -p --json --approve auto --sandbox process {endpoint} "
            f'--harness {shlex.quote(harness)}{extra} "$task" </dev/null > {events} 2> {stderr}\n'
            f"echo $? > {done}\n"
        )
        await self.exec_as_agent(
            environment,
            command=(
                f"mkdir -p {shlex.quote(str(logs))}; rm -f {done}; "
                f'task="${var}"; unset {var}; export task; '
                f"cat > /tmp/arh-run.sh <<'ARH_SCRIPT_END'\n{script}ARH_SCRIPT_END\n"
                # Own session, so the launcher survives this exec's teardown.
                "if command -v setsid >/dev/null 2>&1; then "
                "nohup setsid sh /tmp/arh-run.sh >/dev/null 2>&1 & "
                "else nohup sh /tmp/arh-run.sh >/dev/null 2>&1 & fi"
            ),
            env=env,
        )
        failures = 0
        polls = 0
        while True:
            await asyncio.sleep(_POLL_SECONDS)
            polls += 1
            # Keep a recent copy of the logs: a container killed for memory takes them with it.
            if polls % _SAVE_EVERY_POLLS == 0:
                for name in (_EVENTS, _STDERR, _CHECK):
                    try:
                        await environment.download_file(str(logs / name), self.logs_dir / name)
                    except Exception as error:
                        self.logger.debug(f"could not save {name} mid-run: {error}")
            try:
                result = await self.exec_as_agent(
                    environment,
                    command=f"if [ -f {done} ]; then echo done; else echo running; fi",
                    timeout_sec=60,
                )
                failures = 0
            except Exception as error:  # a dropped connection: try again next poll
                failures += 1
                self.logger.debug(f"arh poll failed ({failures}): {error}")
                if failures >= _MAX_POLL_FAILURES:
                    raise
                continue
            if "done" in (getattr(result, "stdout", "") or ""):
                return

    # ── trajectory ───────────────────────────────────────────────────

    def _events(self) -> list[dict[str, Any]]:
        path = self.logs_dir / _EVENTS
        out = []
        try:
            for line in path.read_text(errors="replace").splitlines():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass
        return out

    def _trajectory(self, events: list[dict[str, Any]]) -> Trajectory | None:
        steps: list[Step] = []
        model = None
        pending: dict[str, ObservationResult] = {}
        last_agent: Step | None = None
        totals = Metrics(prompt_tokens=0, completion_tokens=0, cached_tokens=0)
        for event in events:
            kind = event.get("kind", {})
            t = kind.get("type")
            stamp = _iso(event.get("at"))
            if t == "session_started":
                model = kind.get("model")
            elif t == "user_message":
                steps.append(Step(step_id=len(steps) + 1, timestamp=stamp, source="user",
                                  message=kind.get("text", "")))
            elif t == "model_reply":
                usage = kind.get("usage", {})
                cached = int(usage.get("cache_read_tokens", 0))
                prompt = int(usage.get("input_tokens", 0)) + cached + int(usage.get("cache_write_tokens", 0))
                metrics = Metrics(prompt_tokens=prompt,
                                  completion_tokens=int(usage.get("output_tokens", 0)),
                                  cached_tokens=cached)
                totals.prompt_tokens += metrics.prompt_tokens
                totals.completion_tokens += metrics.completion_tokens
                totals.cached_tokens += metrics.cached_tokens
                calls = [
                    ToolCall(tool_call_id=c.get("id", ""), function_name=c.get("name", ""),
                             arguments=c.get("arguments") if isinstance(c.get("arguments"), dict) else {"raw": c.get("arguments")})
                    for c in kind.get("tool_calls", [])
                ]
                last_agent = Step(step_id=len(steps) + 1, timestamp=stamp, source="agent",
                                  model_name=model, message=kind.get("text", ""),
                                  tool_calls=calls or None, metrics=metrics)
                steps.append(last_agent)
            elif t == "tool_result" and last_agent is not None:
                result = ObservationResult(source_call_id=kind.get("call_id"),
                                           content=kind.get("output", ""))
                if last_agent.observation is None:
                    last_agent.observation = Observation(results=[])
                last_agent.observation.results.append(result)
            elif t in ("error", "verification", "loop_guard", "nudge"):
                steps.append(Step(step_id=len(steps) + 1, timestamp=stamp, source="system",
                                  message=json.dumps(kind)[:4000]))
        if not steps:
            return None
        return Trajectory(
            session_id=self.session_id if hasattr(self, "session_id") else None,
            agent=Agent(name="arh", version=self.version() or "unknown", model_name=model),
            steps=steps,
            final_metrics=FinalMetrics(
                total_prompt_tokens=totals.prompt_tokens,
                total_completion_tokens=totals.completion_tokens,
                total_cached_tokens=totals.cached_tokens,
                total_steps=len(steps),
            ),
        )

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        events = self._events()
        prompt = completion = cached = 0
        for event in events:
            kind = event.get("kind", {})
            if kind.get("type") == "model_reply":
                u = kind.get("usage", {})
                c = int(u.get("cache_read_tokens", 0))
                prompt += int(u.get("input_tokens", 0)) + c + int(u.get("cache_write_tokens", 0))
                completion += int(u.get("output_tokens", 0))
                cached += c
        context.n_input_tokens = prompt
        context.n_output_tokens = completion
        context.n_cache_tokens = cached
        try:
            trajectory = self._trajectory(events)
        except Exception:
            self.logger.exception("could not convert the arh session to ATIF")
            return
        if trajectory is not None:
            (self.logs_dir / _TRAJECTORY).write_text(
                format_trajectory_json(trajectory.to_json_dict())
            )
