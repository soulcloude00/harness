# Research Harness · arh

Run a coding agent in your terminal, review its tool calls, and measure how well different
prompts, models and tools solve the same tasks. Use the desktop app to track experiment
history, compare results with a baseline and inspect the evidence behind each decision.

![The arh terminal with the Dusk + Dither landscape, prompt and project shortcuts](docs/images/arh.png)

## Quick start

Install with Rust and Cargo (1.88 or later). Run the offline demo in any project.

```bash
git clone https://github.com/soulcloude00/harness.git
cd harness
cargo install --locked --path crates/harness-cli
arh --endpoint demo
```

Press **F1** or type `/welcome`. Browse the guide with **←** and **→**. The first **Enter**
puts an example in the editor. Review it and press **Enter** again to send. The scripted
demo can list local files without a provider account or API key.

For a live model, open `/endpoint`, choose a provider, then use `/model`.
The CLI remembers your preferences. For scripts, use `arh -p`.

```bash
arh                                   # open the UI in this directory
arh "fix the failing test"            # open it and send a prompt
arh -c                                # continue this project's last session
arh -p "make the tests pass"          # headless: run to completion, print, exit 0 on success
cat build.log | arh -p --no-tools "list the distinct errors"   # one bounded model call
```

### Computer use

With a [Cua](https://cua.ai/docs/cua-cli/quickstart) desktop running locally and
a vision-capable model selected, start in view mode. Replace `desk` with the name
from `cua sb ls`.

```bash
arh --approve ask --cua view:desk
```

Use `/cua desk` for desktop input or `/cua with-tools desk` to work with code
and the desktop together. `/cua off` goes back to coding. Screenshots go to your
selected model. Use a sandbox without secrets. See the [computer use guide](docs/COMPUTER-USE.md)
for setup, approvals and local sandbox limits.

In desktop-only mode, **F1** shows a short guide to the selected access level.
The side panels show the sandbox and recent actions. You can read the exact text
in the approval prompt. Saved desktop calls hide the text argument. Prompts,
key presses and model descriptions can still include private information.

## Make the terminal yours

Open `/theme` and move with **↑** and **↓** to preview. **Enter** saves your choice and
**Esc** cancels. You can also switch directly with `/theme grove`.

| Theme | Appearance |
| --- | --- |
| `dusk+dither` | Violet lake at sunset with ordered dithering and a pixel wordmark |
| `dusk` | Smooth plum and apricot gradients |
| `dither` | Four-tone moonlight in silver and charcoal |
| `aurora` | Moving northern lights and a cold blue horizon |
| `grove` | Evergreen hills and morning mist |
| `sakura` | Light paper, pink petals and a snow-capped mountain |
| `terminal` | Your terminal's own palette and background |

[Compare all six illustrated themes](docs/images/arh-scenes.png). The gallery shows
the colors captured from `arh --endpoint demo` in a 180 × 46 terminal.

![Interactive theme picker with live color swatches](docs/images/themes.png)

Use a true-color terminal with Unicode block characters for the illustrated themes.
The landscape pauses while you type. Turn off animations in `/settings` for a still scene.
Wide windows also show quick actions and files. Press **Tab** to focus them and **Esc**
to return to your draft.

## Fullscreen workspace

The prompt stays at the bottom as you go from the welcome screen into a conversation.
It expands upward when you add lines. **Ctrl+B** hides or shows the side panels for this
session. Change **Side panels** in `/settings` to remember your preference.

| Terminal size | Layout |
| --- | --- |
| At least 150 columns and 24 rows | Prompt history and file shortcuts on the left, chat in the middle, session and changes on the right |
| At least 120 columns and 20 rows, below the larger layout | Chat with one panel on the right |
| Smaller panes | One column with the same commands and shortcuts |

Jump between prompts with **Alt+↑** and **Alt+↓**, or click a prompt in the left panel.
Use **Ctrl+F** to find a line. When scrolled up, click **↓ Latest** or press **Ctrl+End** to
return to live output without stopping a reply. Clicking a project file adds an `@path` to your draft.
The right panel shows context usage, the current plan when available, recent commands
and a file summary when a checkpointed turn finishes.

![Example conversation with navigation, tool output and a file summary](docs/images/arh-chat.png)

### Review changes

Press **Ctrl+R** or click a changed file to compare the workspace with the checkpoint
from before the last prompt. `/review 3` compares against the start of the last three
prompts. This includes your own edits made since the checkpoint. Inspect the comparison
before using `/revert`, which also restores those files. For the project's Git status and
diff summary use `/diff`.

- **←** and **→** switch files. **↑** and **↓** scroll. **[** and **]** jump between hunks.
- Wide panels show edits side by side. **S** switches to a unified diff and back.
- **R** refreshes from disk. **Esc** returns to the draft.
- A review uses a temporary index inside the private checkpoint store. The project staging area
  stays intact. Previews are limited to 2 MiB overall and 12,000 rendered rows per file.

![Checkpoint comparison with old and new lines and the next file below](docs/images/arh-review.png)

The screenshots show the terminal renderer with sample projects and conversations.
The offline demo runs a scripted survey.

## Inside the UI

| Command | What it does |
|---|---|
| `/welcome` · `F1` | Open or close the guide |
| `/theme [NAME]` | Preview or select a theme |
| `/find [TEXT]` · `Ctrl+F` | Search the conversation, navigate matches and jump to a result with Tab |
| `/sidebar` · `Ctrl+B` | Toggle the side panels for this session |
| `/review [N]` · `Ctrl+R` | Review changes since the last N prompts |
| `/license` | Read the license and project credits |
| `/model` | pick a model (live list with context window, price, owner; `tab` → endpoints) |
| `/endpoint NAME [URL]` | switch provider: `local`, `chatgpt`, `anthropic`, `openai`, `gemini`, `openrouter`, `ollama`, `opencode-free`, `subq`, `demo`, … |
| `/key KEY` | store an API key for the current endpoint (per endpoint, file mode 0600, never shown) |
| `/login`, `/logout` | Sign in with ChatGPT and run on your Plus/Pro plan (endpoint `chatgpt`), or sign out |
| `/harness` | show or switch the harness: `flow` (default), `guided`, or an evolved one |
| `/cua` · `/cua view NAME` · `/cua NAME` · `/cua off` | Check desktop access, share the screen, control a local sandbox or disconnect |
| `/improve plan [suite] [N]` | Preview the workload without starting any model calls |
| `/improve [suite] [N]` | Search in the background. Choose `challenge` or `hard` to override the project or coding suite |
| `/improve compare [suite] [preset]` | Compare all presets or pair the current harness with one preset on both splits |
| `/improve status` · `insights` · `show ID` | Inspect results, search strategies and failed checks |
| `/improve rollback` · `history` · `init` · `stop` | Restore the previous harness, see decisions, start a suite or cancel |
| `/memory` | what this project remembers; `search QUERY` · `forget SESSION` · `clear` |
| `/swarm GOAL` | hand a multi-file build to a background team (below); `/swarm` status · `stop` · `report` · `demo` |
| `/settings` | Theme, side panels, tool display, animations, smooth streaming, mouse and approvals |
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

### Keyboard controls

- `esc` interrupts the agent mid-stream. Send a message while it works to steer the next step.
- `@` attaches a file (fuzzy completion).
- `ctrl+t` cycles compact, hidden and full tool views. Compact is the initial view.
  `ctrl+o` expands tool output. Full view also prints search milestones when chat is idle.
- `shift+enter` adds a new line.
- In an approval prompt, scroll through the request with **↑** and **↓**. Press `y` once,
  `n` to deny, or `a` to remember the displayed scope for this session.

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
- The `/improve` proposer sees a temporary copy of search data through workspace file tools. It can submit changes only under `proposals/`. The evaluator runs task commands and plugin checks separately.
- On macOS, Seatbelt confines shell and plugin writes and denies reads of the configured credential files. Isolation depends on the selected backend. Review a project's suite and scripts before running them.
- Shell commands start with a filtered environment. Search evaluations disable credential sharing, cross-session memory and sub-agent delegation.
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

## Improve a harness with evidence

Use `/impr` then Tab to browse the options. Start with `/improve plan` to preview the suite,
the maximum workload for a fresh study and the conditions for changing your harness.
`/improve 1` runs one proposal round with your current model in the background. You can
keep chatting. `/improve stop` cancels the search. For an offline walkthrough with Python 3,
[try the comparison in demo mode](docs/IMPROVEMENT.md#compare-without-switching).

- **Choose tasks.** `/improve` uses `.arh/suite.jsonl` if present, otherwise six bundled coding tasks.
  `/improve init` writes a starter suite. `/improve challenge` runs eight transfer tasks with edge cases
  beyond their visible examples. `/improve hard` tests seven repository tasks and reserves
  six for held-out checks.
- **Compare without switching.** Use `/improve plan compare` to preview the run, then
  `/improve compare` to test the available presets and your current harness.
  For a smaller paired run, try `/improve plan compare guided` and `/improve compare guided`.
  For the larger repository suite, `/improve plan compare hard guided` shows the cost in
  task runs before you start. Every harness gets fresh attempts on all tasks.
  `/improve insights` shows where their results differ. See [the Qwen3-4B runs](docs/BENCHMARKS.md#selecting-a-repair-configuration)
  for a case where a search lead disappeared on fresh tasks.
- **Learn from failures.** The search compares `flow`, `guided` and your current harness. A proposer
  can inspect search traces, suggest a setting, or submit tools and hooks as scripts. Each round
  updates which strategies to try next. The model weights stay fixed.
- **Verify the result.** One challenger must beat your current harness on both search and a fresh
  repeat. It must solve more attempts or use at least 20% fewer measured tokens at equal solves.
  Losing solves on any task disqualifies it. Both harnesses also run against held-out tasks.
  A suite with no held-out tasks can report scores only.
- **Inspect and undo.** `/improve status` shows search, confirmation and held-out scores.
  `/improve show c002` opens a candidate's changes and check output. `/improve insights` shows
  strategy results and the next experiment. `/improve history` lists decisions.
  `/improve rollback` restores the previous harness for this model after an automatic adoption.

The search can make many paid calls. A fresh two-round run on the bundled coding suite with a
preset incumbent can use up to 72 task runs and two proposer runs. `--max-cost` applies per
priced run. See [the evaluation guide](docs/IMPROVEMENT.md) for the scoring rules, suite
format, isolation limits, files on disk and a reproducible local example.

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

The harness is a declarative `HarnessConfig` selected with `/harness`, `--harness flow|guided|file.json`, or adopted by `/improve`. The optional `finish_check` setting asks for a verification pass once per tool-using task. Headless `arh -p` already enables this check when tools are available.

- **Freehand** (Microsoft, arXiv 2612.02442). The default harness, `flow` (it was called `freehand`; the old name still works), lets the model decide how to work. It gives the model:
  - one `bash` tool, with a timeout the model chooses for each call;
  - a short, descriptive prompt;
  - a facts-only meter line after each turn;
  - a self-managed context: the model may edit its history at `$ARH_CONTEXT`, and every edit is validated, logged, and replayable.

  `flow` compacts context as a last resort. `guided` offers typed tools, a more prescriptive prompt and earlier compaction. Use [the benchmarks](docs/BENCHMARKS.md) to compare the trade-offs for specific models and tasks.
- [Meta-Harness](https://arxiv.org/abs/2603.28052) inspired the search over configurations and raw traces. The evaluator owns the checks and scores.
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

Open the native campaign workspace with `cargo run -p harness-app`. Choose the evaluation
command, primary metric and direction. Run the baseline, then compare measured results and
select an experiment to see its decision, output and artifacts. Use **⌘N** for a new
campaign, **⌘Enter** to create or step, **⌘R** to toggle the loop and **⌘I** for details.

![Campaign workspace showing a measured score curve, experiment history and inspector](docs/images/campaign.png)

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

## License and attribution

Research Harness is licensed under [Apache 2.0](LICENSE). Copyright 2026 HARESH-SC
([soulcloude00](https://github.com/soulcloude00)) and Research Harness contributors.

If you distribute the project or a derivative, include the license and keep the applicable
credits in [NOTICE](NOTICE). Mark files you change. See section 4 of the license for the
full redistribution terms. The UI code adapted from flokr and herdr-icon-agent-ui retains
its [MIT notices](THIRD_PARTY_NOTICES.md).

For a project page or credits screen, you can use this line.

> Built with [Research Harness (arh)](https://github.com/soulcloude00/harness) by HARESH-SC and contributors.
