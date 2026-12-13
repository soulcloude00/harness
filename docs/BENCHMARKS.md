# Benchmarks

An attempt starts in a fresh task directory. The evaluator runs an executable check and
counts a solve only when it exits zero. The bundled suites declare which files carry into
a clean check directory. See [the evaluation protocol](IMPROVEMENT.md) for promotion rules,
token accounting and limits. Results below apply to the listed models, budgets and suites.

Older experiments call `flow` by its previous name, `freehand`. They predate the clean
solution overlay and the current search protocol. Treat them as historical measurements.

## Suites

- `examples/suites/coding.jsonl` contains four search and two held-out coding tasks.
- `examples/suites/transfer.jsonl` contains four search and four held-out tasks. Its starter
  files pass a visible example while failing additional edge cases. Use `/improve challenge`
  to test this suite independently of the current project's suite.
- `examples/suites/hard.jsonl` contains the thirteen tasks below. In the CLI,
  `/improve plan compare hard guided` previews a direct comparison of your current
  harness with `guided`. `/improve plan hard` previews a search.

| Task | Harness capability under stress |
|---|---|
| buried-failure | one failing test in thousands of lines of log noise: output truncation, search, context budget |
| cross-module-bug | symptom and cause in different modules: multi-file reading, root-cause fixing |
| surgical-edit | fix 1 of 30 near-identical functions in a 1,500-line file: paging, unique-match edits |
| implement-cli | build a 3-command CLI against a spec and tests: planning, writing, verifying |
| stacktrace-root-cause | crash in one module caused by another; the fix must not hide the exception |
| data-aggregation | exact aggregates over a 600-row CSV: the agent must write and run code |
| rename-refactor | rename a class across a package without breaking tests |
| find-the-constant | locate one value among 60 files: tool-heavy search |
| regression-safe-fix | fix a parser while 12 existing tests keep passing |
| json-migration | migrate three configs to a new schema exactly |
| perf-rewrite | O(n²) → fast enough for 200,000 items under a time limit |
| expression-parser | precedence, right-associativity, unary minus, error positions (20 cases) |
| lru-ttl-cache | LRU eviction with per-entry TTL and an injectable clock: edge cases |

The generators for the hard and transfer suites check that each starting implementation
fails its full check and that a reference solution passes. The transfer generator also
requires the starter to pass the visible example.

## HumanEval with repository tools

`examples/suites/humaneval.py` converts the
[pinned OpenAI HumanEval archive](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf)
to file-editing tasks. The upstream [MIT license](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/LICENSE)
covers the prompts and tests. Keep generated suites and the downloaded archive
outside the agent's workspace. Run generated code in an isolated environment.

```sh
tmp="$(mktemp -d)"
curl -fsSL https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz \
  -o "$tmp/HumanEval.jsonl.gz"
curl -fsSL https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/LICENSE \
  -o "$tmp/LICENSE"
python3 examples/suites/humaneval.py "$tmp/HumanEval.jsonl.gz" --limit 16 > "$tmp/tasks.jsonl"
arh evolve --compare --store "$tmp/study" --suite "$tmp/tasks.jsonl" \
  --seed guided --seed flow --runs 1 --jobs 1 --no-network \
  --endpoint local --base-url http://127.0.0.1:8080/v1 --model local-model --keyless \
  --max-turns 10 --max-tokens 1024
```

Set the model and URL to match your local server. The importer checks the
archive's SHA-256, orders the 164 tasks by the SHA-256 of their original IDs,
and alternates search and held-out membership. Omitting `--limit` includes all
164. Adding tasks leaves previous membership unchanged. The 16-task example
runs two configurations on eight search and eight held-out tasks, 32 attempts.

Each starter contains the original function specification and an unfinished body.
Only `solution.py` transfers to the clean check directory. The judge runs the
original tests in the solution's Python namespace so the tests can see helper
functions from the prompt. All 164 starters failed and all 164 reference solutions
passed the importer's checks in our validation run. Reference solutions are
absent from the generated suite. The model can read, edit, run code and retry.
These scores measure multi-turn agent performance. Compare them with runs using
the same tool access, task distribution and turn budget.

## Repair experiments on Qwen3-4B

We used [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF) Q4_K_M on
an Apple M4 with 16 GB of unified memory. The local server was llama.cpp build
12359 (`b1b770d90`), with a 16,384-token window, one slot, four CPU threads,
Jinja chat templates, reasoning disabled, temperature 0.2 and server seed 42.
The weights' SHA-256 was
`7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`.
We used one job, Seatbelt, `--no-network`, 10 turns and a maximum of 1,024
generated tokens per call. Each attempt got a fresh directory. Sampling and
different workspace paths can change results even with this server seed.

### What reached the model

We ran the same `python3 -m unittest discover` command on a fresh copy of
`buried-failure` with the `ranges` tools. A scripted client captured the command
response as sent to the model. We counted just that response with the local
Qwen3 tokenizer, without special tokens.

| Command response | Characters | Tokens | Visible INFO records |
|---|---:|---:|---:|
| Head and tail clipping | 7,991 | 3,537 | 179 |
| Fold repeated progress, then clip if needed | 1,112 | 358 | 2 |

Both responses contained the nonzero exit status, failing test name, assertion,
63-test count and failure summary. Folding reduced this observation by **89.9%**.
The result depends on how repetitive the logs are. These are tool output counts.
A complete run also pays for instructions, history, tool schemas and generation.

### Exploratory runs

These runs used only the search split. Each candidate had one attempt per task.
We changed the agent between studies, so only compare candidates within the same
study. A failed model request counts as an incomplete comparison.

| Study | Suite | Configurations | Solves / attempts | Task tokens |
|---|---|---|---:|---:|
| pilot | transfer | focused, probe-first, guided | 0/12 | 93,775 |
| coaching | transfer | repair, direct, plain | 0/12 | 147,338 |
| strategy | transfer | design, planner, act | 0/12 | 124,963 |
| repository | hard | guided, workshop | 2/14 | 175,414 |
| recovery | hard | guided, repair-small, terminal | 0/21 | 511,821 |

All 36 transfer attempts failed their checks. More verification prompts and a
design pass did not yield a solve. The repository run produced **no paired
result**. The model server rejected three requests that exceeded its context.
Both recorded solves were from `guided`.

In `recovery`, smaller local read pages and bounded context retries eliminated
context rejections in this run. `guided` exhausted its correction budget on
malformed edit arguments, so the paired comparison was still incomplete.
The stripped-down shell configuration (`terminal`) spent 107,939 tokens on
the noisy test task alone. These failures motivated the log folding and
offline guidance in subsequent runs.

### Selecting a repair configuration

**The extra search solves did not carry over.** In this small comparison
`guided` and `mapped` each solved three of eight held-out HumanEval tasks and
none of six held-out repository tasks. `mapped` used more reported tokens on
both held-out splits. We kept the defaults.

We used the same development binary for selection and the two fresh
comparisons, 95 attempts in total. Each configuration had one attempt per
task in each study. First we compared [three configurations](IMPROVEMENT.md#comparing-small-tool-sets)
on the seven search tasks from `hard`. `ranges` uses numbered line edits.
`mapped` adds an initial file and definition index to `ranges`.
We required at least one solve and no run errors, then chose the most solves,
breaking ties by fewer reported tokens and then the listed order. We froze the
winner before the other studies.

| Configuration | Search solves | Reported tokens |
|---|---:|---:|
| `repair-small` | 1/7 | 126,081 |
| `ranges` | 1/7 | 141,183 |
| `mapped` | 3/7 | 158,338+ |

All three solved `surgical-edit`. Only `mapped` solved `buried-failure`
and `cross-module-bug` in this selection run. The last task passed its
independent check at the turn limit.

### Fresh comparisons

We compared against `guided` on the 16-task [HumanEval sample](#humaneval-with-repository-tools)
and a fresh run of `hard`, with no model proposals or automatic switches.
HumanEval used file and shell tools. These numbers describe this particular
sample and budget. One attempt per task cannot establish reliability.

| Suite | Configuration | Search solves | Search tokens | Held-out solves | Held-out tokens |
|---|---|---:|---:|---:|---:|
| HumanEval | `guided` | 1/8 | 114,024+ | 3/8 | 95,722 |
| HumanEval | `mapped` | 2/8 | 127,984 | 3/8 | 109,521 |
| HumanEval | `flow` | 0/8 | 97,109 | 0/8 | 98,775 |
| hard | `guided` | 2/7 | 127,605 | 0/6 | 106,824 |
| hard | `mapped` | 3/7 | 129,798 | 0/6 | 137,583 |

- On held-out HumanEval, both solved 34. Only `guided` solved 61 and 85.
  Only `mapped` solved 114 and 151. Equal totals hide two regressions.
- On the fresh `hard` search split, `mapped` added `cross-module-bug`
  and `surgical-edit` but lost `perf-rewrite`. This fails the
  [per-task promotion rule](IMPROVEMENT.md#what-counts-as-a-win).

A `+` marks a lower bound. Three model calls timed out after the laptop
slept. Their retries completed and all three tasks failed their checks.
We kept the outcomes and summed all reported input, cache and output buckets.
The missing replies may have used additional tokens. The CLI now flags these
gaps and excludes incomplete measurements from efficiency wins.

An earlier selection run was interrupted by a machine restart. We discarded
that partial grid and started the full comparison afresh. The local inference
server was also restarted with the same settings during the completed study.
We make no timing comparison.

### Testing the revised tool feedback

We ran `mapped` again on all seven `hard` search tasks using the original
binary and [the revised build](https://github.com/soulcloude00/harness/commit/0835bbdf61198e32fbe94b818ae7e264cf46851d).
We alternated which build went first on each task. Both used the same
configuration, map script and turn budget. Each got a fresh directory and
one attempt. There were no transport errors in these 14 attempts.

| Build | Search solves | Reported tokens |
|---|---:|---:|
| Original | 2/7 | 154,868 |
| Revised | 1/7 | 159,652 |

Both solved `surgical-edit`. Only the original solved `buried-failure`.
In both traces the first edit introduced a syntax error. The original
run eventually reread the file and edited it. The revised run spent its
last five turns searching. On a miss in a named file, the revised tool suggested
searching the entire workspace. Several tool messages changed
between builds, and the model can sample different actions. This comparison
does not isolate the effect of that hint. The CLI now suggests broadening
the search only for a subdirectory with no candidate files and no glob filter.

The original was a development build from before the revision. Its binary
SHA-256 was `c336644dbb1220aad95e7b229111a6aa796e4cfba9c7fe9dc434bd14803e4183`.

### Recovering from a repeated cutoff

In a `guided` search run on `surgical-edit`, Qwen3-4B repeated a 3,041-character
fragment until the harness treated the run as complete. We replayed just
the first four responses on a fresh copy of the task. The first two called
`list_dir` and `read_file` on the source file. The next two each used 1,024
tokens and returned the same text. Both builds received the same first four
requests after normalizing the random workspace suffix for each seed.

For the fifth turn we made **one live call per build and seed**. We used
seeds 7, 42, 101 and 2026, alternating build order. At this point
[0835bbd](https://github.com/soulcloude00/harness/commit/0835bbdf61198e32fbe94b818ae7e264cf46851d)
included the duplicate text and asked the model to continue.
[423c288](https://github.com/soulcloude00/harness/commit/423c288a2b2c3543bc9de125ccae6510e40e04bc)
kept one copy and asked for a focused restart. Each call still had a
1,024-token output limit. Tools and the normal evaluator ran on the real
task files.

| Build | Live calls | Input tokens | Output tokens | Exact repeats | Checks passed |
|---|---:|---:|---:|---:|---:|
| `0835bbd` | 4 | 22,562 | 4,096 | 4 | 0 |
| `423c288` | 4 | 18,358 | 4,096 | 4 | 0 |

Both builds repeated the same fragment on every seed. Neither called a
tool on the live turn. The restart saved 1,051 input tokens per request
and classified the result as incomplete at the turn limit. The older
build recorded four completions. A better stop reason did not fix the file.
This replay isolates the next response to one failure. It is separate from
the full task results.

### Following a cutoff through the edit

We tried two changes to the same restart request on the same four seeds.
These were exploratory diagnostics. A local relay changed only the fifth
request from `423c288`. Each row below covers four live calls. We left the
tool permissions and output limit unchanged.

| Change | Input tokens | Output tokens | First action |
|---|---:|---:|---|
| Omit the unfinished draft | 14,242 | 4,096 | All four edits were cut off before the arguments could be parsed. |
| Keep one copy and suggest a short search | 18,374 | 116 | All four calls searched for the correct function. |

The first change prevented verbatim repetition but still produced no
executable action. The second used 29 output tokens per call. These eight
calls had no turns left to finish the repair.

[Build `737d3ea`](https://github.com/soulcloude00/harness/commit/737d3eafcc3033811baf6576762f5cf282abf9eb)
now suggests a short search when a repeated cutoff follows a partial file
read and both file reading and search are available. We tested that build
with the same four recorded responses and four seeds, this time allowing
up to six live turns within the original ten-turn budget. The relay checked
that the first live request matched the earlier search experiment.

All four found the right function on the next call. **One of the four
finished a valid repair.** Seed 42 made a single replacement in the target
file on turn ten and passed the independent check. Every run reached the
turn limit and the model produced five malformed tool calls across the four
runs. This is a diagnostic on a single known failure. We did not use it to
select a default.

The 24 live turns in these four continuations used 140,429 input and
14,666 output tokens. During seed 101 the laptop slept. Two calls timed
out and the test relay mistakenly counted retries as new turns. The
harness marked the run incomplete. We restored the responses already
received, verified that the next request matched the interrupted one and
continued from that point. Both redundant responses had the same content
as the reply the harness received. Their **16,034 additional tokens** are
listed separately. Including them, the continuations used 171,129 tokens,
excluding the original four-response prefix.

### Workspace paths and prompt stability

We recorded the first model request from `mapped` on each of the seven
`hard` search tasks. Each configuration ran twice on separate copies of each
task. A local endpoint returned a fixed reply. These 28 requests measure
prompt construction only.

We changed only [`relative_workspace`](IMPROVEMENT.md#experimental-repair-settings).
With the default setting, all seven pairs of requests differed in the
workspace header. With the relative header, all seven pairs matched exactly
as parsed JSON. Across settings, replacing the header with a shared label
made the requests identical for each task.

We counted the system message text with the Qwen3-4B tokenizer, without
special tokens, chat wrappers or tool schemas. The 14 full-path messages
totaled **4,749 tokens**. The 14 relative messages totaled **3,870**, a
difference of **18.5%**. Long temporary paths on this machine account for
much of that difference. Total task costs and solve rates could change
in either direction. Both presets keep the full path by default.

### Check these results

Run `python3 -I -B docs/benchmarks/check_repair.py` from this checkout.
The [checker](benchmarks/check_repair.py) uses the Python standard library.
It checks task and seed coverage, replays the selection rule and recomputes
the totals. Verifying a solve itself requires the original submission and
the evaluator.

- The [109 repair attempts](benchmarks/qwen3-4b-repair.csv) cover selection
  (`linecheck`), HumanEval (`human`), the fresh repository comparison
  (`retest`) and the two builds (`pair-original` and `pair-revised`). Each
  row records the independent check (`passed`), how the agent stopped
  (`end`), turns, reported tokens and any transport timeouts. Candidate IDs
  are local to a study.
- The [eight cutoff calls](benchmarks/qwen3-4b-cutoff.csv) are a separate
  diagnostic. Their token counts cover the live turn only. `duplicate_text`
  means an exact repeat. `executed_tools` counts dispatched calls, including
  any that failed.
- The [restart comparisons](benchmarks/qwen3-4b-recovery.csv) record the
  live turns after the fixed prefix. `next_tool` is the first tool dispatched
  on the first live turn. `malformed_calls` counts rejected argument objects
  across all live turns. `extra_replies` and `extra_tokens` report transport
  overhead separately from the accepted responses.
- The [system message counts](benchmarks/qwen3-4b-prompts.csv) include
  two independent copies of each task for each workspace setting.

All rows omit prompts, source code and model output.

## Local Qwen3-4B pilot

On `coding.jsonl` the search nominated a change to `guided` that enabled `finish_check`.
This candidate cleared both validation stages against the configured incumbent, `flow`.
Here are solves and total task tokens for each phase. A dash means the candidate did
not advance to that phase.

| Harness | Search | Fresh confirmation | Held out |
|---|---:|---:|---:|
| `flow` | 0/4 · 26,535 | 0/4 · 19,959 | 0/2 · 15,445 |
| `flow` with `finish_check` | 0/4 · 51,029 | — | — |
| `flow` with a portable Python editing hint | 0/4 · 66,282 | — | — |
| `guided` | 3/4 · 47,729 | — | — |
| `guided` with `finish_check` | 4/4 · 75,719 | 2/4 · 64,903 | 2/2 · 22,876 |
| Same, plus self-managed context | 2/4 · 55,401 | — | — |

The first model proposal added a verification pass. It used 59% more tokens than its parent
on the search tasks. The second enabled self-managed context and lost two solves. The
evaluator spent 445,878 tokens across 36 attempts, plus 13,634 tokens on two proposer runs.
Pricing was unavailable. The headless study left the interactive harness unchanged.

The challenger dropped from four solves to two on repeat. Only the incumbent and challenger
went through confirmation. This small run cannot establish that the verification pass
improves on `guided` alone. [Try the measured settings](../examples/harnesses/guided-verify/config.json)
on tasks that represent your workload.

### Follow-up on tool selection

In a second coding study, a smaller setup exposed `read_file`, `write_file`, `list_dir` and
`shell`, disabled decomposition, limited repeated calls and encouraged whole-file writes.
It solved 2/4 search tasks in 37,643 tokens. The standard `guided` harness solved the same
two in 36,158 tokens. The next prompt proposal solved 1/4 and earned zero search reward.
Both `guided` and the proposal passed the two held-out tasks. The smaller setup did not
advance to that split.

One whole-file write discarded unrelated JSON settings. Another attempt treated identical
edit arguments as proof that the desired code already existed, before reading it. Those
runs motivated two tool changes. Overwriting a small JSON object now reports how many keys
disappeared. An identical edit now checks whether the file was read and the target text
exists before describing the failed edit. These messages do not guarantee a correct edit.

### Pilot conditions

- [Qwen3-4B Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b)
  on Apple M4 with llama.cpp 12359, one slot, 16,384 context, server seed 42, temperature
  0.2 and reasoning disabled. Requests ran sequentially. A server seed does not guarantee
  identical completions across requests or platforms.
- One attempt per task per phase, ten turns per attempt, 1,024 output tokens per request,
  Seatbelt and no shell network. The four initial rows were seeds. The proposer had two
  rounds of one candidate each.
- The pilot ran during development of the clean solution overlay. Later builds added
  changed-file diagnostics and stale-file protection. Older results below used a different
  evaluation protocol.

## Transfer check on Qwen3-4B

Would the pilot's verification step help on harder tasks? We ran a
[fresh comparison](IMPROVEMENT.md#inspect-and-reproduce) of `guided` and the same harness
with `finish_check` on `transfer.jsonl`. Both ran twice on every task using the pilot's
model and per-attempt limits. Each task includes a visible example that already passes.
The evaluator checks additional cases. No harness was installed.

| Harness | Search | Held out | Total task tokens |
|---|---:|---:|---:|
| `guided` | 0/8 · 97,861 | 0/8 · 88,357 | 186,218 |
| `guided` with `finish_check` | 0/8 · 248,546 | 0/8 · 185,393 | 433,939 |

These are raw solve counts and recorded tokens. One `parallel-build` search attempt with
`finish_check` ended in an error after repeated malformed tool arguments. That split is
ineligible for a paired verdict. On the complete held-out split, the extra verification
step used 2.10 times as many tokens and gained no solves. With both scores at zero we
cannot tell which harness would perform better under a larger budget.

Across all 32 attempts, 16 checks ended with a failed assertion and six with a syntax or
indentation error. Five runs reached the turn limit. To check the evaluator separately,
a local fixture used `read_file` and `write_file` to apply the reference solutions. Both
harnesses passed all eight checks. The scripted demo left the starters unchanged and
passed none of its 32 attempts. These controls are excluded from the model results.

### Attempt data

The [score table](benchmarks/qwen3-4b.csv) contains all 84 task attempts from the local
studies. `pilot` covers the original comparison and validation, `tools` the follow-up
and `transfer` the independent comparison. Candidate ids are local to a study. Attempt
indices start at zero. Filter by study, candidate and phase, then sum `passed` and
`tokens` to reproduce the tables. `end` describes how the agent stopped. The evaluator
decides `passed` separately. The CSV omits raw conversations, file contents and proposer
calls.

## Results: cyber-frost-35b (local, vLLM), December 2026

Ten core tasks × 2 runs per harness:

| Harness | Pass | pass^2 | Tokens per solved task |
|---|---:|---:|---:|
| freehand | 100% (20/20) | 100% | 9,024 |
| guided | 100% (20/20) | 100% | 17,069 |

Per task, freehand used 1.3–4.4× fewer tokens. The largest gaps were data-aggregation (4.4×),
stacktrace-root-cause (2.8×), and cross-module-bug (2.4×). Guided was slightly cheaper only on
buried-failure (0.9×), where its typed `grep` tool cuts through log noise.

Earlier, on the six-task coding suite, a `/improve` round found `freehand-brief` (2.9K tokens
per task vs guided's 7.4K at the same 100% pass rate). The search also exposed a loop bug: the
task was being re-sent after every tool result, which inflated guided-mode runs about 8× (483K →
59K tokens for 8 runs once fixed).

### The three hardest tasks (perf-rewrite, expression-parser, lru-ttl-cache) × 3 runs

| Harness | Pass | pass^3 | Tokens (9 runs) |
|---|---:|---:|---:|
| freehand | 100% (9/9) | 100% | 69,375 |
| test-first (plugin harness) | 100% (9/9) | 100% | 218,112 |
| guided | 89% (8/9) | 67% | 549,096 |

Guided's failure is instructive. On one `expression-parser` run the model wrote a parser with a
position-tracking bug. It then spent 35 turns debugging (down to disassembling Python bytecode)
instead of rewriting 120 lines, hit the 40-turn budget, and used 458K tokens. Its sibling runs
passed in 4 turns: pass^k exposes this kind of unreliability where pass@k hides it.

The `test-first` plugin adds a compact `run_tests` tool and a `verify` hook to guided.
It passed all nine evaluator checks in this run. Freehand also passed all nine and used
fewer tokens. These scores predate a fix to the example plugin. Its verifier could lose
a failed runner's exit code when shortening output and could skip Python tests. The
evaluator checks are independent of that hook. This run cannot isolate the hook's effect.

## Results: SubQ Savant 1.4 (api.subq.ai), December 2026

All 13 tasks × 2 runs. arh, Codex CLI 0.172, and OpenCode 2.4.5 all ran on the same model, with
the same prompts, the same starting files, and the same immutable checks
(`examples/suites/compare_agents.py`). Tokens count every input token, cached or not, plus output.
Cost uses SubQ's prices: $0.10 per million input tokens, $0.01 cached, $0.50 output.

| Agent | Pass | Tokens per solved task | Cached share | Cost per 1,000 tasks |
|---|---:|---:|---:|---:|
| arh freehand | 100% (26/26) | **8.0K** | 7% | **$1.10** |
| arh guided | 100% (26/26) | 15.8K | 18% | $1.75 |
| Codex CLI | 100% (26/26) | 62.6K | 74% | $2.71 |
| OpenCode | 100% (26/26) | 80.1K | 67% | $3.65 |

This model saturates the suite, so the agents differ only in what each solve costs. arh
freehand was the cheapest on all 13 tasks, at 3.5–12× fewer tokens than Codex. Most of Codex's
and OpenCode's tokens are their large system prompts, re-sent on every call (about 24K and 13K
tokens on a one-line task). SubQ serves those mostly from cache, so the dollar gap (2.5–3.3×) is
smaller than the token gap. arh's own cache share is low; that is the next thing to improve.

**Long context.** Through `arh -p --no-tools`, SubQ found a single line hidden in about 1.2M
tokens of logs in 38 seconds, and in about 3.6M tokens in 104 seconds. The same test showed the
token estimator counting about 20% low on log text (2.99M estimated, 3.62M counted by SubQ). The
loop now calibrates its budget against the token counts the server reports, so a long session
near the 4M limit compacts before the server would reject a request.

## Reproduce

```bash
python3 examples/suites/gen_hard.py
python3 examples/suites/gen_transfer.py
arh evolve --store /tmp/bench --suite examples/suites/hard.jsonl \
  --iterations 0 --runs 2 --seed flow --seed guided \
  --seed examples/harnesses/test-first
arh evolve --store /tmp/bench --show         # the frontier table
```

Use `--iterations N` for proposal rounds. Add `--incumbent flow` to repeat the nominated
comparison on fresh attempts before the held-out check. The research command reports the
decision. Use `/improve` in the CLI for automatic per-model adoption.

Comparing agents on SubQ (needs `codex` and `opencode` on PATH and `SUBQ_API_KEY` set):

```bash
python3 -I examples/suites/compare_agents.py examples/suites/hard.jsonl /tmp/cmp \
  arh-flow,arh-guided,codex,opencode 2 6
```
