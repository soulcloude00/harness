# Improving a harness

A harness controls how a model uses tools, sees context and decides when to finish. The model
weights stay fixed. There are two feedback loops in `arh`. One tests changes to a harness. The
other learns which kinds of changes have helped this model on this suite.

## A first run

Open `arh` with the model you want to evaluate. Try these commands in the composer.

| Command | Result |
|---|---|
| `/improve plan` | Preview the selected suite and workload without making model calls or writing results. |
| `/improve plan challenge 2` | Preview two rounds on the bundled transfer suite. |
| `/improve plan compare [suite] [preset]` | Preview how many tasks and attempts will run without making a model call. |
| `/improve compare [suite] [preset]` | Compare your active harness with one named preset or all available presets. |
| `/improve 1` | Start one background round on the project suite or the bundled coding suite. |
| `/improve challenge` | Run one round on four search tasks and four held-out tasks. |
| `/improve plan hard` | Preview a round on seven repository tasks with six held out. |
| `/improve hard` | Run a search on the 13-task [hard suite](BENCHMARKS.md#suites). |
| `/improve status` | Compare search, fresh confirmation and held-out results. |
| `/improve insights` | Inspect wins, rejected experiments, strategy rewards and the next planned experiment. |
| `/improve show c002` | Inspect one candidate's settings, individual attempts and failed check output. |
| `/improve stop` | Cancel the search and preserve completed scores. |
| `/improve history` | Review decisions across searches. |
| `/improve rollback` | Undo the most recent automatic installation for the current model. |

A search can make many billable requests. The default suite uses two rounds. Choose
`challenge` or `hard` to override the project suite and start with one round. Each search
requests two proposals per round and two attempts per task.
The interface allows 1–20 rounds. A proposal or task run may use multiple model calls. A
`--max-cost` setting is a limit per priced run. It does not cap the sum of the whole search.

A fresh two-round coding study with a preset incumbent can run up to 48 search attempts
(2 presets plus 4 proposals, 4 search tasks, 2 attempts each), 16 fresh confirmation attempts,
8 held-out attempts and 2 proposer runs. A custom incumbent adds another starting candidate.
Reusing a complete search score costs no new model calls. Retrying interrupted candidates can
add work on resume.

The live sidebar and status line follow the current phase and usage. Compact and hidden tool
views keep routine search updates out of the chat. Use `/view full` to see proposal notes and
scores when the chat is idle. `/improve status` shows solves per phase and search tokens per
solve. Its columns stack in narrow panes. The diamond marks the active harness at the time of
the report.

The summary separates new proposer tokens from task tokens and excludes cached results. It
estimates the price when every new run has pricing. A missing usage report or
a transport failure can leave a gap, even when the retry succeeds. The harness
keeps the reported tokens as a lower bound, omits the price and disallows a win
based on token savings. Explicit rate limits and context rejections are handled
separately. A spend cap uses reported usage and cannot account for missing replies.

`/cost`, headless reports, child-agent ledgers and swarm summaries carry this
uncertainty forward. The JSON orchestrator sets `incomplete_usage` to true and
`cost` to null when some usage is missing. Complete records keep their original
format. In the Rust benchmark API, `Attempt.cost` and `BenchmarkRun.cost` are
now optional. An explicit zero is still a valid price. Use `known_cost()` for
comparisons and `total_cost()` only for the reported subtotal.

An empty reasoning reply can retry within the configured output budget. When a
text response uses at least 98% of that budget, the harness can ask the model
to continue. If the next response hits that threshold and exactly repeats the
last fragment (at least 256 bytes), the harness keeps one copy and counts both
responses. It asks once for a shorter answer or one focused action. If the
last observation was a partial file read and search is available, it suggests
a short `grep` pattern to locate the next lines to read. The model chooses
the action. All permission and approval checks still apply.
A repeated cutoff after that restart ends the run as incomplete.
Recovery uses the same turn and spend limits. The optimizer can test
shorter response instructions when a search trace shows a restart.

Stopping cancels active model requests. A running tool or check may take until its
own timeout to finish.

## Compare without switching

To try the controls offline, open `arh --endpoint demo` in an empty directory with Python 3 on
your path. Run `/improve plan compare challenge`, then `/improve compare challenge`. Check
`/improve insights` when it finishes. With the default presets you should see 32 attempts and
zero solves. The scripted demo leaves the starter implementations unchanged, so each visible
example can pass while its full check still fails.

To compare just two configurations, select your harness using `/harness`. Preview
`/improve plan compare guided` and start it with `/improve compare guided`. On the
transfer suite use `/improve compare challenge guided`. The final argument is a
built-in preset name. The comparison counts identical configurations once, so
select a different preset if the preview shows only one harness. Project harness
files can be the active configuration. Desktop permissions stay out of all studies.

For a larger comparison, preview `/improve plan compare hard guided`. With `flow`
active, `/improve compare hard guided` runs 2 harnesses × 13 tasks × 2 attempts,
or **52 task runs**. A one-round search on those tasks can use up to 108 task
runs plus a proposer run with those two starting harnesses. The hard suite is
bundled with the CLI. It needs Python 3 and no project files.

Run `/improve compare` to get two fresh attempts per task for every distinct starting harness.
Each one runs both splits, even if it solves fewer search tasks. There are no proposal or
confirmation rounds. The bundled coding suite uses 24 attempts with the two presets. The
eight-task transfer suite uses 32. A third distinct harness adds another 12 or 16 attempts.

After a comparison, `/improve insights` shows task gains and losses relative to your starting
harness, reliability across attempts and total tokens on each split. The results belong to a
separate study. A later search cannot learn from these traces. Every comparison spends a
fresh set of model calls. Reopening a report is free of model calls.

If a split has an incomplete attempt, the report marks it `no paired result`. It still
lists each harness's recorded solves and token usage, with `/improve show` commands for
the individual attempts. Unmetered runs carry a warning instead of an estimated token
total. A complete split can still be compared independently.

The background evaluator carries forward the session's tool limits, sandbox choice, approval
rules and timeout. The `flow` preset needs shell access and is omitted from the default seeds
in read-only or shell-disabled sessions. Tasks that require writes cannot pass with read-only
tools. Each suite still executes its own checks, so inspect any project suite before running it.

## What counts as a win

1. Evaluate `flow`, `guided` and the active harness, deduplicated by configuration and script
   bytes. For each proposal, check its configuration, script paths, syntax and tool examples
   before running tasks.
2. Compare the same task ids and attempt indices. On **each task**, the number of passes
   must hold or improve. The total must increase, or stay equal with at least **20% fewer
   measured tokens** and at least one solve. Provider errors, duplicate attempts and
   mismatched grids invalidate a comparison.
3. Select one eligible challenger using search results. Freeze that choice. Run the same
   search tasks again for both candidates on fresh attempts. Apply the same win rule again.
   The confirmation result stands on its own.
4. On held-out tasks, require at least one challenger solve and no per-task loss. If both
   previous wins came from efficiency alone and held-out solves tie, the challenger must
   also preserve the token advantage there. A failed validation never selects a runner-up.
   Without a held-out split the result stays a report.
5. Check the active model, endpoint, study batch and incumbent again. Verify the evaluated
   configuration and script fingerprints after copying the winning version. Switch the
   per-model pointer atomically and keep its predecessor available for rollback.

Attempt numbers identify matched budget slots. They do not synchronize random samples from a
provider. Two successful comparisons reduce selection noise but cannot establish statistical
significance. A held-out set can also become familiar after repeated evaluations. Use a fresh
suite authored independently of the proposer for a final release decision.

## How the next experiment is chosen

The optimizer starts from measured search scores. It ranks reliability first, then the fraction
of tasks solved on every attempt, then tokens per solve. It retains specialists that solve a
task missed by the overall leader. It chooses a specific trace and one of four tactics.

| Tactic | Evidence to investigate |
|---|---|
| Repair | A costly failure, repeated calls, a failed shell command or a missing write |
| Economize | A successful task with high token usage |
| Transfer | Another candidate that does better on one task |
| Ablate | A setting that could be removed or simplified |

For repair, token savings and ablation, the optimizer first looks for eligible tasks it has studied
least often for this parent. It then favors less-studied attempts and uses effort to break ties.
An unsuccessful round still counts. This keeps a single long failure from consuming every round.
A new leader gets a fresh pass over its own traces. Transfer follows the donor's measured gain.

Untried tactics get a turn first. After that, UCB1 balances past reward and exploration.
Every requested proposal slot counts in the denominator. Missing, invalid, duplicate and
regressive proposals earn zero. A reliability gain earns more than an efficiency gain.
When a winning proposal changes just one field, the optimizer can try a more focused strategy
for that field. It gets no inherited reward. Each new experiment must earn its own credit.

The proposer gets a temporary, search-only view with raw traces, check logs, configs, scripts
and scores. The evaluator records changes to declared solution files before running the check.
The proposer has no shell. It can call `submit_change` with a setting, value and hypothesis,
or use `write_file` under `proposals/`. The tool accepts each of the
[experimental settings](#experimental-repair-settings) individually and checks
compatibility with the parent's tools before saving. A call to `submit_change`
uses a string for the value.

```json
{
  "setting": "relative_workspace",
  "value": "true",
  "notes": "Several file calls copied the entire workspace path."
}
```

A small edit on disk can inherit the named parent.

```json
{
  "parent": "c000",
  "name": "verify-once",
  "notes": "A completed run left its requested output unchanged.",
  "changes": { "finish_check": true }
}
```

A model can also submit a complete config or a folder with `config.json`, `tools/` and `hooks/`.
If a completed proposal round supplies nothing, the evaluator may spend one unused slot testing
one setting. For example, three consecutive calls with identical arguments and complete,
unchanged results can trigger a test of a two-call limit. This leaves room for one recheck.
Reruns separated by an edit, changing poll results and truncated output do not qualify.
Two or more built-in file calls with absolute path arguments can trigger a test
of `relative_workspace`. The search counts path arguments directly, ignoring
strings inside commands and source code.
The probe is recorded separately. The empty model round still earns zero.

This design draws on [Meta-Harness](https://arxiv.org/abs/2603.28052) for trace access and
[Agentic Harness Engineering](https://arxiv.org/abs/2604.25850) for connecting changes to
observed failures. The optimizer can change the proposed harness and its own search priorities.
The evaluator controls task checks, scores, promotion rules and permissions.

### Comparing small tool sets

The [example harnesses](../examples/harnesses) let you vary a few choices
without changing the evaluator. Launch one with `arh --harness examples/harnesses/terminal`
from the repository root. They are experimental and stay out of the default
comparison unless you select one.

| Example | What the agent sees |
| --- | --- |
| `terminal` | A single Bash tool and a short prompt, inspired by [mini-SWE-agent](https://mini-swe-agent.com/latest/) |
| `repair-small` | Read, search, exact replacement, write and shell tools with edit guidance |
| `ranges` | The same five roles, using line numbers for targeted edits |
| `mapped` | The `ranges` tools plus an initial outline of the workspace |

### Editing by line number

Open `arh --harness examples/harnesses/ranges` from this checkout to try
the experimental `ranges` configuration. It replaces exact-string matching with
`replace_lines`. That tool accepts a path, a one-based `start_line`, an optional
inclusive `end_line`, and the replacement `content`. An empty string deletes
the range. The agent must receive a complete numbered page on a previous
turn. A read batched with the edit or dropped by context trimming cannot grant
access. If a page was too large, the agent can ask for a smaller one. Each edit
invalidates the page, even for other lines in the same file. If an edit omits
`end_line` and repeats an entire visible block at the same location, the tool
asks for an explicit range to avoid duplicating the remaining lines.

The tool checks the SHA-256 of the file through the descriptor used to write it,
refuses unseen ranges and clipped lines, and returns a numbered preview of the
change. It preserves line endings and leaves bytes outside the range untouched.
These checks detect intervening edits up to the write. They do not lock out other
writers. Enable the tool in a guided harness by including both `read_file` and
`replace_lines` in its `tools` list. Read-only sessions omit it.

### A workspace map at startup

The `mapped` example adds one Python 3 bootstrap script to `ranges`. It lists
source files and likely definitions with line numbers. It gives priority to
names mentioned in multiple files, so an agent can open a relevant file before
spending turns on exploratory searches. The idea comes from
[Aider's repository map](https://aider.chat/docs/repomap.html).

```sh
arh --harness examples/harnesses/mapped
```

Review [the script](../examples/harnesses/mapped/hooks/map.py) before selecting
it. The hook runs in the configured plugin sandbox. Its output goes in the
model's initial instructions. It needs a Unix-like environment with Python 3.8+
and Git for a checkout. At a Git worktree root it considers only tracked paths.
In plain task directories it walks visible files. It skips symlinks and common
dependency and build directories. It reads at most 16 KiB per source file,
examines at most 256 files, and returns at most 2,400 characters. It includes
file paths, names and line numbers. It omits source bodies and comments.
Matching is heuristic and the map can go stale after edits.

Use `/improve plan compare guided` to preview a comparison with `guided`.
To isolate the map's contribution, compare the two example folders with the same
model, tasks and limits.

```sh
arh evolve --compare --store "$(mktemp -d)" --suite examples/suites/coding.jsonl \
  --seed examples/harnesses/ranges --seed examples/harnesses/mapped \
  --endpoint demo --runs 1 --jobs 1 --no-network
```

The demo is a smoke test. Choose a coding model to measure solves.

### Experimental repair settings

The following booleans default to `false`. Enable one at a time to isolate its
effect. Run the same tasks with the same model, sampling settings and budget.

- `relative_workspace` displays `.` as the root in the built-in prompt and
  environment snapshot. It asks the model to use relative paths. Copies of
  the same task can have identical starting prompts even when each one gets a
  different temporary directory. Tools keep their real working directory,
  file access checks and sandbox. Project notes, commands, hooks and tool
  output can still contain absolute paths.
- `edit_guidance` requires guided mode with `read_file`, `write_file` and `shell`.
  It can flag an unverified edit, a missing Python or Node dependency, an assertion
  failure or a test run that discovered zero tests. It offers at most one extra reminder
  before finishing. A successful command is evidence for the model to interpret.
  Only the evaluator's check determines a solve.
- `plan_first` spends the first model turn drafting a solution without tools.
  The remaining turns are for implementation and verification. The same model
  handles both stages within the original turn limit. Tasks with fewer than
  three available turns or no writable tools skip the design pass.

The experiments draw on [SWE-agent's agent-computer interface](https://swe-agent.com/latest/background/aci/),
[Aider's edit feedback](https://aider.chat/docs/usage/lint-test.html) and
[its architect/editor split](https://aider.chat/2024/09/26/architect.html).
Planning can hurt smaller models when they keep describing work instead of
calling tools. Use the trace to check which actions actually ran.

## Write a suite

Use `/improve init` to create `.arh/suite.jsonl`. Give every task a unique simple id, a
prompt and a trusted shell check. Exit zero means success. One JSON object goes on each line.

```jsonl
{"id":"port","split":"search","prompt":"Set port to 8080 in service.ini.","files":{"service.ini":"port=80\n"},"editable_files":["service.ini"],"check":"grep -qx port=8080 service.ini"}
{"id":"mode","split":"test","prompt":"Set MODE to prod in env.txt.","files":{"env.txt":"MODE=dev\n"},"editable_files":["env.txt"],"check":"grep -qx MODE=prod env.txt"}
```

When `editable_files` is present, the check runs in a pristine copy of the task with only
those files overlaid. Tests, dependencies and unrelated files revert to their starting state.
New files and deletions count as changes. Paths must be relative, and solution files must be
regular files. Older suites without `editable_files` run the check in the agent's workspace.
Use an explicit list for every new task.

Treat project checks and plugins as executable code. The default interactive search requests
network isolation for shell tools and excludes shared keys, personal history and subcalls.
Seatbelt and bubblewrap apply OS controls when available. The process backend alone provides
no filesystem isolation. Use a disposable container for untrusted code. A provider still sees
the prompts and files sent to it. Keep credentials and private production data out of suites.

## Inspect and reproduce

For a local OpenAI-compatible server, adapt the model and URL to your installation. This
research command writes a study and reports a decision. Automatic switching happens only
through the interactive command.

```sh
study=$(mktemp -d)
arh evolve --store "$study" --suite examples/suites/coding.jsonl \
  --endpoint local --model qwen3-4b --base-url http://127.0.0.1:18743/v1 --keyless \
  --jobs 1 --no-network --max-turns 10 --max-tokens 1024 \
  --incumbent flow --runs 1 --iterations 1 --candidates 1
arh evolve --store "$study" --show
```

To isolate the effect of a setting, use a separate comparison. The first seed is the
baseline unless you specify `--incumbent`. The example changes only `finish_check`, which
can trigger an extra verification turn. The guided preset supplies the remaining values.

```sh
study=$(mktemp -d)
arh evolve --compare --store "$study" --suite examples/suites/transfer.jsonl \
  --seed guided --seed examples/harnesses/guided-verify --runs 2 \
  --endpoint local --model qwen3-4b --base-url http://127.0.0.1:18743/v1 --keyless \
  --jobs 1 --no-network --max-turns 10 --max-tokens 1024
arh evolve --store "$study" --show
```

Interactive studies live under `evolve/` in the arh data directory. The first study uses
the model directory when its output paths are free. A different suite, model setting or
budget selects a separate `studies/<digest>/` directory. `active-study` points to it.
The study key cannot detect a provider silently replacing weights under the same model id.
Start with a new store if the backend changes.

| File | Contents |
|---|---|
| `frontier.md` and `test.md` | Search frontier and latest held-out table |
| `optimizer.jsonl` | Selected policy, evidence, requested slots and measured outcomes |
| `events.jsonl` | Live events and final decisions |
| `usage.json` | New proposer and evaluation usage for a completed batch |
| `proposer-logs/` | Raw proposer sessions |
| `candidates/<id>/scores-<phase>.json` | Latest results for a phase |
| `candidates/<id>/traces/<phase>/<batch>/` | Session traces and the corresponding score snapshot |
| `candidates/<id>/checks/<phase>/<batch>/` | Check diagnostics, including declared file changes |

Search scores may be reused. Only confirmation and held-out attempts belonging to the current
batch are eligible for a decision. The proposer never gets those logs or the full suite.
Keep stores private because traces can contain task data and model output.
