# Benchmarks

`flow` is the harness formerly called `freehand`; older tables use the old name.

How the harness performs, measured with its own evaluator: real task workspaces, a sandboxed
agent run, and an immutable shell `check` that decides success. Numbers are from one model on
one machine; rerun them for yours (commands below).

## Suites

- `examples/suites/coding.jsonl`: six small coding tasks (the `/improve` default).
- `examples/suites/hard.jsonl`: thirteen tasks that stress the harness rather than the model:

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

Every task is verified fair by `examples/suites/gen_hard.py`: it fails on the starting files
and passes with a reference solution.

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

The `test-first` plugin harness is guided plus a failures-only `run_tests` tool and a `verify`
hook. It brought guided to 9/9. Freehand solved the same run in 8 turns and stayed cheapest
overall, so on this model `/improve` would keep freehand or an evolved variant of it.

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
python3 examples/suites/gen_hard.py          # regenerate and verify the suite
arh evolve --store /tmp/bench --suite examples/suites/hard.jsonl \
  --iterations 0 --runs 2 --seed flow --seed guided \
  --seed examples/harnesses/test-first
arh evolve --store /tmp/bench --show         # the frontier table
```

Use `--iterations N` instead of `0` to let the proposer search for better harnesses, which is
what `/improve` does inside the UI.

Comparing agents on SubQ (needs `codex` and `opencode` on PATH and `SUBQ_API_KEY` set):

```bash
python3 -I examples/suites/compare_agents.py examples/suites/hard.jsonl /tmp/cmp \
  arh-flow,arh-guided,codex,opencode 2 6
```
