# Research Harness (`arh`)

A measurement-first research harness with a model-agnostic agent layer: one loop that can drive
ordinary autoregressive models, diffusion language models, and very-long-context models such as
SubQ Savant 1.4 (4M-token window).

- `harness-core`: experiment engine, ledger, metrics, memory/RSI, plus the model-facing
  foundation (capability profiles, cache-aware context planning, generation protocol, session
  log, tools/sandbox, provider adapters, cost accounting, benchmarks).
- `harness-cli` (`arh`): the command-line interface.
- `harness-app` (`research-harness`): the native desktop UI.
- `harness-tui`: flokr-style terminal dashboard components (agent sidebar with live status,
  approval cards, braille graphs) used by `arh swarm` and `arh watch`.

## Requirements

Rust 1.88+ (`cargo`). Optional: `git` (campaign mutation tracking), `python3` (starter
campaign evaluators), `curl` (HTTP transports and source ingestion), `pdftotext` (PDF ingestion).

## Quick start

```bash
cargo install --path crates/harness-cli     # installs `arh`
cd your-project
arh                                         # that's it
```

`arh` is the whole interface: an interactive coding agent in the terminal. Everything else
lives inside it behind `/`. For scripts there is one headless form, `arh -p`.

```bash
arh                                   # open the UI in this directory
arh "fix the failing test"            # open it and send a prompt
arh -c                                # continue this project's last session
arh -p "make the tests pass"          # headless: run to completion, print, exit 0 on success
cat build.log | arh -p --no-tools "list the distinct errors"   # one bounded model call
```

## Inside the UI

| Command | What it does |
|---|---|
| `/model` | pick a model (live list with context window, price, owner; `tab` → endpoints) |
| `/endpoint NAME [URL]` | switch provider: `local`, `chatgpt`, `anthropic`, `openai`, `gemini`, `openrouter`, `ollama`, `opencode-free`, `subq`, `demo`, … |
| `/key KEY` | store an API key for the current endpoint (per endpoint, file mode 0600, never shown) |
| `/login`, `/logout` | Sign in with ChatGPT and run on your Plus/Pro plan (endpoint `chatgpt`), or sign out |
| `/harness` | show or switch the harness: `flow` (default), `guided`, or an evolved one |
| `/improve [N]` | let the harness improve itself (below); `status` · `show ID` · `history` · `stop` |
| `/memory` | what this project remembers; `search QUERY` · `forget SESSION` · `clear` |
| `/swarm GOAL` | hand a multi-file build to a background team (below); `/swarm` status · `stop` · `report` · `demo` |
| `/settings` | tool display, animations, smooth streaming, mouse, approvals |
| `/resume`, `/clear` | saved sessions (per project) / new session |
| `/revert` | undo the last prompt: its file changes and its turn (the prompt goes back in the input) |
| `/fork` | continue in a copy of the conversation; the original stays in `/resume` |
| `/plan TASK` | ask for a plan first, with no changes; reply to go ahead |
| `/goal OBJECTIVE` | keep working (up to 50 rounds) until the agent reports it done or blocked; `status` · `resume` · `clear` |
| `/btw QUESTION` | side question about the work so far; not added to the conversation |
| `/context` | what the context window holds: system prompt, tools, messages, free |
| `/skills`, `/hooks` | skills and hooks arh found, and where from |
| `/NAME [task]` | run a skill (see below) |
| `!command` | run a command yourself; its output goes to the agent with your next message |
| `/copy` | copy the last reply · or drag across any text to select it, which copies on release |
| `/cost`, `/diff`, `/tools`, `/approve`, `/view`, `/expand`, `/help` | the rest |

Keys:
- `esc` interrupts the agent mid-stream; anything you type while it works is queued.
- `@` attaches a file (fuzzy completion).
- `ctrl+t` cycles tool display: full / compact / hidden. `ctrl+o` expands tool output.
- `shift+enter` adds a new line.
- Approval cards: `y` once, `a` always (per tool, or per program for shell), `n` deny.

**ChatGPT plan.** `/login` uses OpenAI's documented *Sign in with ChatGPT* flow for open-source, locally run apps: arh registers its own OAuth client (PKCE, a `127.0.0.1` callback), asks for permission to use your plan, and switches to the `chatgpt` endpoint (OpenAI Responses API). Tokens live in `chatgpt.json` (mode 0600), refresh automatically, and are unreadable from the sandbox like `keys.json`. arh never reads other apps' credentials, such as the Codex CLI's `auth.json`. Plus shares a 5-hour usage limit across every app on the plan; see chatgpt.com/settings/usage.

**Steering.** A message you send while the agent works reaches it at its next step, so you can redirect it without stopping it. Anything that arrives after its last step runs next.

**Skills and hooks from other agents.** Skills are `<name>/SKILL.md` folders in `.arh/skills`, `.agents/skills` or `.claude/skills` (in the project or your home), the format Claude Code, Codex and Devin read. Only names and descriptions go in the prompt, trimmed to about 3% of the window; the agent opens a skill when a task matches, and `/<name>` runs one. Hooks use Claude Code's format and files (`.claude/settings.json`, `.claude/settings.local.json`, `.arh/hooks.json`, `~/.claude/settings.json`, `~/.config/arh/hooks.json`) for `PreToolUse`, `PostToolUse`, `UserPromptSubmit` and `Stop`; matchers use Claude's tool names (`Bash`, `Edit`, `Write`, `Read`). They run in the agent's sandbox, so a cloned repository's hooks can do no more than the agent could. Repository skills, like `AGENTS.md`, are framed as repository text that can't widen the task.

**Folder notes.** `AGENTS.md`/`CLAUDE.md` files in subfolders are listed in the prompt (the agent reads the nearest before working there), and the guided harness attaches a folder's notes the first time it reads a file there. `AGENTS.local.md` holds personal notes.

**Cut-off replies.** A reply that stops at the output limit is continued, and the pieces join into one answer.

**Checkpoints.** Before each prompt, arh commits the workspace to a private git store in its data folder (`--git-dir` there, the workspace as work tree), so `/revert` can put files back and remove ones the agent created. Your project's own `.git` is never touched, and files your `.gitignore` excludes are never tracked, restored, or deleted. Workspaces with more than 20,000 tracked files, and your home folder, are not checkpointed.

**Headless runs (`arh -p`).**
- **Finish check.** The first time a run that used tools tries to finish, it is sent back once to re-read the task and show evidence for each requirement. Nobody reviews a headless answer before it counts, and confident wrong summaries were the main failure on Terminal-Bench.
- **Best-of-N.** `--attempts N` (up to 8) runs the task N times from the same starting workspace and keeps the best result. A harness verify hook decides when there is one; otherwise a model judge compares the answers and diffs. Only the workspace is restored between attempts. It costs N times as much.
- **Independent check.** `--cross-check`: when the run is about to finish, a second agent with a fresh context (and no edit tools) re-derives the results the task will be graded on, by a different route where it can, and compares them with the deliverables. If it disagrees, the run gets its report and must re-derive the disputed values and decide with evidence before finishing. Best-of-N can't catch a misread that every attempt shares; this can. It runs once per run and costs up to one more run.
- **Time budget.** `--time-limit SECS`: the model is told its wall-clock budget, sees it on the meter, and is told how much is left when it tries to finish, so it doesn't stop with a requirement unmet and hours to spare.
- **Quiet commands.** In flow, a command that prints nothing for 30 s (`quiet_return_secs` in the harness) keeps running as a background job and the model gets control back. It can wait on the job (`{"job": 1}`) or stop it (`{"job": 1, "kill": true}`). A server or a hung download then no longer holds the run until its timeout.

Settings and the active harness per model live in `~/.config/arh/config.json`. API keys live separately in `keys.json` (mode 0600). Sessions live in `~/.local/share/arh/`.

**Security model**
- The agent's shell, flow's `bash`, every plugin script, and the `/improve` proposer run in a sandbox. On macOS that's Seatbelt, which confines writes to the workspace and **denies reading `keys.json`**, so neither a model nor a prompt injection can read your stored keys.
- The shell environment never carries credentials.
- Destructive commands are always denied.
- `arh -p` sub-calls made from inside the sandbox get a key only if you turn on `/settings` → *Share key with sub-calls*. Otherwise sub-calls are simply not offered for endpoints that need a key.
- On Linux, arh uses bubblewrap (`bwrap`) when it is installed and allowed to create namespaces: writes are confined to the workspace (plus a private `/tmp`), `keys.json` and `chatgpt.json` are hidden, and networking is cut unless allowed. Otherwise (for example inside Docker's default seccomp profile) it falls back to the process backend, which provides timeouts, a clean environment, and cwd containment but no OS-level confinement, so run agents in a container there. `--sandbox bwrap|process|seatbelt|off` picks a backend explicitly.

## Share with someone on your network

```bash
arh share        # prints a one-line install command; Ctrl+C stops sharing
```

Anyone on the same network pastes the printed line into a terminal:

```bash
curl -fsSL http://<your-ip>:8765/install.sh | sh
```

It installs arh (macOS arm64/x64, Linux x64/arm64; Windows through WSL) and points it at SubQ
through your machine. Your API key never leaves your machine: friends get a share token that only
works against your relay, which forwards just chat, responses, and model listing, at most 6
requests at a time (SubQ allows 10 per key). Their usage counts against your SubQ account.
`arh share --rotate` issues a new token and cuts off earlier installs. Every relayed request is logged to `~/.local/share/arh/share/requests.jsonl` (computer, model, tokens, status, time); `--log-prompts` also records what was asked and answered, and the install script tells your friend that requests are logged. `arh share --logs` prints totals per computer and the latest requests. If port 8765 is taken, `arh share` uses the next free one and prints the right install line. Builds for other
platforms go in `~/.local/share/arh/share/` as `arh-<os>-<arch>`.

## Background swarms

For hosts that drive arh as a program (a chat app handing it a job), `arh -p --orchestrate --json` runs one
orchestrator that spawns sub-agents, settles their questions and asks the host only what it can't decide; see
`docs/orchestrator.md`.

`/swarm build a calculator package with tests` (or the agent's own `swarm` tool, which it uses
for work that splits into several files) hands the goal to an orchestrator that runs beside the
chat. The chat stays free; you see one status line, plus an approval card only when an action
needs you (in `ask` mode, labelled with the team member asking).

1. **Contract.** An orchestrator explores the workspace and writes the shared interfaces, one
   owner per file, and the shell checks that decide success.
2. **Builders.** One agent per file, up to four at a time. Each works in a private copy of the
   workspace and only its own file is merged back, so builders never collide and stray edits
   never land (the report lists any it discarded).
3. **Checks, review, fixes.** The contract's checks run, read-only reviewers compare the
   files with the contract, and a fixer resolves failures and findings (up to two rounds).
4. **Report.** One summary is the only thing that reaches the main session, which wakes up and
   tells you the outcome. `/swarm report` shows it in full; contracts and every agent's session
   are kept under `~/.local/share/arh/swarms/`.

On a local 35B model, a calculator package took about 2 minutes and 142K tokens, absorbed by
the team, while the main session used 4K. Both reviewers caught a precedence bug
(`10 - 2 + 3`) that the checks missed, and the fixer repaired it.

## Project memory

Every session in a project is kept as its memory, and the agent can look things up in it:
decisions, failed approaches, and what a command printed three sessions ago. Nothing is
summarised away. When compaction removes a turn from the context, the session is saved first,
and the placeholder tells the model which id to recall.

There are two ways in, over the same files:
- **Recall** (after memo): a BM25 search over past turns. It understands dates ("yesterday",
  "last week", "2026-12-03") and "latest", ranks a newer near-duplicate above the fact it
  replaces, and packs the best excerpts into a token budget. It makes no model calls. Guided
  harnesses get it as the `recall` tool; any harness can run `arh recall "query"`.
- **Read** (after RLM, Zhang/Kraska/Khattab, and Prime Intellect's RLMEnv): each session is also
  a plain-text file at `$ARH_ARCHIVE`, so the model can grep it or fan a question out over many
  sessions: `ls "$ARH_ARCHIVE"/*.md | arh -p --no-tools --map "what did we decide about X?"`.
  `--map` runs one sub-call per item in parallel, like RLM's `llm_batch`.

Swarm builders and sub-agents share the project's memory. The system prompt also includes the
workspace's `AGENTS.md` / `CLAUDE.md`.

## The harness improves itself

`/improve` runs a Meta-Harness search (arXiv 2603.28052) for the model you are using. It can change **anything about the harness that doesn't need recompiling**: prompts and settings, and also **new code**, meaning new tools and loop hooks written as scripts. That's what makes it work the same on any machine where `arh` is installed, with no Rust toolchain.

1. **Seeds.** The `flow` and `guided` presets, plus your current harness, run against a task suite with executable checks. The suite is your project's `.arh/suite.jsonl` (`/improve init` writes a starter one), or a bundled coding suite.
2. **Proposals.** A proposer agent reads every candidate's config, scripts, scores, and raw traces, then writes new harness folders. On macOS it also gets a sandboxed shell, confined to its proposals folder, so it can test its scripts. It can write nothing else.
3. **Validation gate.** Each proposal must pass before it costs any evaluation:
   - the config validates;
   - referenced scripts exist inside the folder;
   - scripts parse;
   - every new tool runs its example successfully.
4. **Scoring.** Survivors run in a sandbox, and the evaluator (which the search cannot change) scores them on a Pareto frontier of pass rate against tokens.
5. **Confirmation.** If a challenger beats the current harness, both re-run on fresh attempts before anything changes. In testing, two *identical* configs differed by about 30% in tokens between draws, so a single lucky run must not count. Identical proposals are rejected before evaluation.
6. **Guarded adoption.** The winner is adopted only if, on the combined runs:
   - its pass rate is at least the current harness's;
   - it is clearly better (a higher pass rate, or at least 20% fewer tokens per solved task);
   - it holds up on held-out tasks.

   Adoption copies the whole folder (config and scripts) and swaps it in atomically.

**You can watch it.** While a search runs, the chat shows:
- what it is doing now (for example "round 1/2 · scoring c4 flow-brief 5/12 · 4✓ 1✗");
- the proposer's reading of the traces: which tasks fail or waste tokens, and why;
- each proposal's hypothesis and exactly what it changes compared with your harness;
- every score next to yours ("+17 pts, 61% fewer tokens"), and every rejection with its reason;
- the final decision, with the list of changes if a harness is adopted.

`/improve status` shows the leaderboard. `/improve show c4` shows one candidate's changes, its
per-task runs, and the check output that explains each failure. `/improve history` lists past
searches and what each decided. The full event log is `events.jsonl` in the search's store.

Adopted harnesses are kept **per model**, and each `/improve` builds on the previous search. One search runs per model at a time (it's locked), and scratch workspaces are cleaned up.

## Write your own harness

A harness is a folder: `config.json`, plus optional `tools/` and `hooks/` scripts. Select it with `/harness /path/to/folder` or `--harness`. `examples/harnesses/test-first/` is a complete example: a `run_tests` tool that shows only failures, and a `verify` hook that won't accept "done" while tests fail.

```json
{
  "name": "test-first",
  "mode": "guided",
  "custom_tools": [{
    "name": "run_tests",
    "description": "Run the tests; show failures only",
    "parameters": {"type": "object", "properties": {}},
    "command": "sh \"$ARH_HARNESS_DIR/tools/run_tests.sh\"",
    "read_only": true, "timeout_secs": 600, "example": {}
  }],
  "hooks": { "verify": "sh \"$ARH_HARNESS_DIR/hooks/verify.sh\"" }
}
```

| Plugin | Input | Effect |
|---|---|---|
| tool | `$ARH_TOOL_ARGS` (JSON) | stdout is the result; a non-zero exit is an error |
| `bootstrap` hook | none | stdout is appended to the system prompt once |
| `tool_result` hook | `$ARH_HOOK_INPUT`: `{tool, arguments, ok, output}` | stdout replaces what the model sees |
| `context` hook | `$ARH_HOOK_INPUT`: the context as a JSON array | stdout is the new context (validated), or empty to keep it |
| `verify` hook | none (runs in the workspace) | exit 0 accepts "done"; otherwise the output goes back to the model (up to 2 rounds) |

Every plugin runs inside the same sandbox as the agent, with a timeout. Scripts are referenced as `$ARH_HARNESS_DIR/...` and must stay inside the folder.

## Harness design: three papers

The harness is one declarative `HarnessConfig` (prompt, tools, compaction, meter, context policy), selected with `/harness`, `--harness flow|guided|file.json`, or adopted by `/improve`.

- **Freehand** (Microsoft, arXiv 2612.02442). The default harness, `flow` (it was called `freehand`; the old name still works), lets the model decide how to work. It gives the model:
  - one `bash` tool, with a timeout the model chooses for each call;
  - a short, descriptive prompt;
  - a facts-only meter line after each turn;
  - a self-managed context: the model may edit its history at `$ARH_CONTEXT`, and every edit is validated, logged, and replayable.

  Compaction is last-resort only. The paper reports frontier models doing better with less scaffolding and weaker ones doing worse. In our runs flow matched guided's pass rate at half the tokens or less on both models tested, so it is the default; `guided` (typed tools, prescriptive prompt) remains for weaker models, for `--read-only`, and as an `/improve` seed. On SubQ even flow's short prompt is optional: a no-instructions variant tied it (6.9K vs 7.1K tokens per solve, both 100%).
- **Meta-Harness** (Stanford/MIT, arXiv 2603.28052): `/improve`, above. The proposer sees raw traces, not summaries, and the evaluator is immutable.
- **The Mismanaged Geniuses Hypothesis** (Zhang, Li, Khattab, 2026). Decomposition through code:
  - agents can call `arh -p --no-tools "q" < file` (one bounded model call) or `arh -p "subtask"` (a sub-agent) from the shell, and fan them out with `--map` or loops;
  - nesting is capped at depth 3, and sub-call cost rolls into the parent's meter.

All front ends share one agent loop. It provides:
- cache-aware context planning and a compaction ladder;
- retries with backoff, never repeating a call that can't succeed;
- schema validation before tools run, and a repeat-call guard;
- cancellation that aborts in-flight requests;
- a sandboxed shell (Seatbelt on macOS) with a credential-free environment, and workspace-confined file tools;
- a policy that always denies destructive commands;
- an event-sourced, replayable session log.

## Advanced commands

These are hidden from `--help` but stay available for automation:
- `arh swarm` (independent parallel agents on a full-screen dashboard);
- `arh evolve` (the search behind `/improve`);
- `arh recall` (project memory search, used by agents from the shell);
- `arh config`, `arh replay`, `arh models`, `arh endpoints`, `arh tools`;
- `arh swebench`;
- the research-campaign commands below.

## Research campaigns

```bash
arh init /tmp/demo --mode benchmark      # create a campaign workspace
arh doctor /tmp/demo                    # validate config and workspace
arh step /tmp/demo                      # one experiment iteration
arh run /tmp/demo --iterations 5         # several iterations
arh report /tmp/demo                    # markdown report
arh ingest /tmp/demo https://example.com/paper.pdf
arh prompt /tmp/demo                    # prompt for the next agent iteration
arh watch /tmp/demo --run 5             # live dashboard while iterations run
```

Modes: `training`, `literature`, `benchmark`, `meta`.

## SWE-bench grading

Grade predictions against test outcomes recorded outside the harness:

```bash
arh swebench \
  --tasks tasks.jsonl \
  --predictions predictions.jsonl \
  --outcomes outcomes.jsonl
```

The task file uses the public SWE-bench Verified JSONL schema; outcomes are
`{"instance_id", "passed", "failed", "cost", "tokens"}`. A prediction is resolved only when the
patch is non-empty, every `FAIL_TO_PASS` test passes, and every `PASS_TO_PASS` test still passes.

## Tests

```bash
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
```

## Docs

- `docs/HARNESS-DESIGN.md` - architecture, evidence-backed design rules, and measured ablations.
- `docs/orchestrator.md` - `arh -p --orchestrate`: sub-agents, the question chain, desktop and take-control requests,
  and the JSON line protocol a host (such as a chat assistant) uses to drive it.
- `reports/Best LLM harness methods.md` - the research synthesis behind the design.
- `AGENTS.md` - contributor notes for agents working in this repository.
