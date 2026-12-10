"""Run a suite through several agent CLIs on the same SubQ model and grade with the same checks.

Usage: python3 -I examples/suites/compare_agents.py SUITE OUT_DIR AGENT[,AGENT...] RUNS JOBS
Agents: arh-flow, arh-guided, codex, opencode (arh-<harness> runs any harness). Needs SUBQ_API_KEY in the environment.
Codex and OpenCode run with private homes under OUT_DIR (your own configs are not read).
Set ARH_CMP_MODEL to change the model (default subq-savant-1.4).
Tokens are normalized to: every input token (uncached + cache read + cache write) + output.
"""

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time

SUITE, OUT, AGENTS, RUNS, JOBS = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]), int(sys.argv[5])
HERE = os.path.join(os.path.abspath(OUT), "homes")
MODEL = os.environ.get("ARH_CMP_MODEL", "subq-savant-1.4")
OPENCODE_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "provider": {"subq": {
        "npm": "@ai-sdk/openai-compatible", "name": "SubQ",
        "options": {"baseURL": "https://api.subq.ai/v1", "apiKey": "{env:SUBQ_API_KEY}"},
        "models": {MODEL: {"name": MODEL, "limit": {"context": 4000000, "output": 128000}}},
    }},
    "model": f"subq/{MODEL}", "autoupdate": False, "share": "disabled",
    "permission": {"edit": "allow", "bash": "allow", "webfetch": "deny"},
}
TIMEOUT = 900


def tasks():
    out = []
    with open(SUITE) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                out.append(json.loads(line))
    return out


def command(agent, prompt, work):
    env = dict(os.environ)
    if agent.startswith("arh"):
        harness = agent.split("-", 1)[1]
        return ["arh", "-p", "--json", "--approve", "auto", "--endpoint", "subq", "--model", MODEL,
                "--harness", harness, prompt], env
    if agent == "codex":
        env["CODEX_HOME"] = os.path.join(HERE, "codex-home")
        return ["codex", "exec", "--ignore-user-config", "--skip-git-repo-check", "-s", "workspace-write",
                "-c", "approval_policy=never", "-c", "model_provider=subq",
                "-c", 'model_providers.subq={name="SubQ",base_url="https://api.subq.ai/v1",env_key="SUBQ_API_KEY",wire_api="responses"}',
                "-c", "model_context_window=4000000",
                "-m", MODEL, "--json", prompt], env
    if agent == "opencode":
        oc = os.path.join(HERE, "oc")
        env.update(XDG_CONFIG_HOME=os.path.join(oc, "config"), XDG_DATA_HOME=os.path.join(oc, "data"),
                   XDG_CACHE_HOME=os.path.join(oc, "cache"), XDG_STATE_HOME=os.path.join(oc, "state"))
        return ["opencode", "run", "--standalone", "--auto", "--format", "json", "-m", f"subq/{MODEL}", prompt], env
    raise SystemExit(f"unknown agent {agent}")


def usage(agent, stdout):
    tokens, calls, error = 0, 0, None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if agent.startswith("arh"):
            kind = event.get("kind", {})
            if kind.get("type") == "model_reply":
                u = kind.get("usage", {})
                tokens += sum(u.get(k, 0) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
            elif kind.get("type") == "tool_call":
                calls += 1
            elif kind.get("type") == "error":
                error = kind.get("message")
        elif agent == "codex":
            if event.get("type") == "turn.completed":
                u = event.get("usage", {})
                # input_tokens already includes cached_input_tokens; output includes reasoning.
                tokens += u.get("input_tokens", 0) + u.get("cache_write_input_tokens", 0) + u.get("output_tokens", 0)
            elif event.get("type") == "item.completed" and event.get("item", {}).get("type") in ("command_execution", "file_change", "mcp_tool_call"):
                calls += 1
            elif event.get("type") in ("turn.failed", "error"):
                error = json.dumps(event)[:300]
        elif agent == "opencode":
            part = event.get("part", {})
            if event.get("type") == "step_finish":
                t = part.get("tokens", {})
                cache = t.get("cache", {})
                # Input excludes cache reads here, so add them; reasoning is reported apart from output.
                tokens += t.get("input", 0) + cache.get("read", 0) + cache.get("write", 0) + t.get("output", 0) + t.get("reasoning", 0)
            elif event.get("type") == "tool_use":
                calls += 1
            elif event.get("type") == "error":
                error = json.dumps(event)[:300]
    return tokens, calls, error


def run_one(agent, task, run):
    label = f"{agent}/{task['id']}-{run}"
    work = os.path.join(OUT, "work", agent, f"{task['id']}-{run}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for path, content in task["files"].items():
        full = os.path.join(work, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
    argv, env = command(agent, task["prompt"], work)
    started = time.time()
    try:
        proc = subprocess.run(argv, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
        stdout, stderr, end = proc.stdout, proc.stderr, f"exit {proc.returncode}"
    except subprocess.TimeoutExpired as e:
        stdout = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, end = "", "timeout"
    seconds = time.time() - started
    logs = os.path.join(OUT, "logs", agent)
    os.makedirs(logs, exist_ok=True)
    with open(os.path.join(logs, f"{task['id']}-{run}.jsonl"), "w") as f:
        f.write(stdout)
    with open(os.path.join(logs, f"{task['id']}-{run}.err"), "w") as f:
        f.write(stderr[-20000:])
    tokens, calls, error = usage(agent, stdout)
    check_env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    check_env.pop("SUBQ_API_KEY", None)
    try:
        check = subprocess.run(["sh", "-c", task["check"]], cwd=work, env=check_env, capture_output=True, text=True, timeout=120)
        passed = check.returncode == 0
        check_out = (check.stdout + check.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        passed, check_out = False, "check timed out"
    with open(os.path.join(logs, f"{task['id']}-{run}.check"), "w") as f:
        f.write(check_out)
    record = dict(agent=agent, task=task["id"], split=task.get("split", "search"), run=run, passed=passed,
                  end=end, seconds=round(seconds, 1), tokens=tokens, tool_calls=calls, error=error)
    print(f"{'✓' if passed else '✗'} {label} · {end} · {calls} calls · {tokens} tok · {seconds:.0f}s", flush=True)
    return record


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(HERE, "codex-home"), exist_ok=True)
    config_dir = os.path.join(HERE, "oc", "config", "opencode")
    os.makedirs(config_dir, exist_ok=True)
    with open(os.path.join(config_dir, "opencode.json"), "w") as f:
        json.dump(OPENCODE_CONFIG, f, indent=2)
    jobs = [(a, t, r) for r in range(RUNS) for t in tasks() for a in AGENTS]
    results = []
    with cf.ThreadPoolExecutor(JOBS) as pool:
        for record in pool.map(lambda j: run_one(*j), jobs):
            results.append(record)
            with open(os.path.join(OUT, "results.jsonl"), "a") as f:
                f.write(json.dumps(record) + "\n")
    print("\nagent          pass        tokens/solved   total tokens   median s")
    for agent in AGENTS:
        rs = [r for r in results if r["agent"] == agent]
        solved = sum(r["passed"] for r in rs)
        total = sum(r["tokens"] for r in rs)
        secs = sorted(r["seconds"] for r in rs)
        tps = total / solved if solved else float("inf")
        print(f"{agent:<14} {solved:>2}/{len(rs):<3} {100*solved/len(rs):>4.0f}%  {tps:>12,.0f}   {total:>12,}   {secs[len(secs)//2]:>6.0f}")


main()
