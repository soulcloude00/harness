# Harness design: model-agnostic, cache-first, evidence-bounded

Status: v0.1, December 2026. This document synthesizes six research passes (agent loops, context
engineering, diffusion LLMs, long context/SubQ, caching economics, harness landscape) into the
design implemented in `harness-core`. Vendor claims are labelled; unknowns are left unknown.

## Goals

1. One harness that serves ordinary autoregressive models, diffusion language models, and SubQ
   Savant 1.4 (4M-token context) without forking the loop.
2. Spend fewer tokens and dollars for the same capability: cache-first prompt layout, bounded
   observations, progressive tool disclosure, per-task cost accounting.
3. Make the model's strengths usable: parallel denoising for dLLMs, infilling/edit-as-redenoise,
   huge-context analysis for Savant, without pretending they are the same decoder.
4. Keep the existing measurement-first research loop (`CampaignStore`, ledger, metrics, RSI)
   intact; the model layer is an additive foundation.

## What the evidence actually supports

| Claim | Evidence | Design consequence |
|---|---|---|
| Long context degrades before it is full; distractors hurt | Chroma context-rot report (18 models); Lost in the Middle | Rank, dedupe, and focus context instead of stuffing |
| Prefix caching is the largest free lever | Provider docs: reads at 0.1x-0.03x input, warm prefix TTFT -88/-90% | Stable content first, dynamic last, deterministic serialization |
| Tool schemas dominate prompt cost at scale | GitHub MCP 3,546 tok/turn for 26 tools; code mode -58% to -93% input | Small tool surface, lazy schemas, code mode for large sets |
| Observation masking beats summarization on cost | JetBrains 2025, 10-turn window best over 250-turn runs | Compaction ladder: clear tool results -> mask -> summarize -> drop |
| Same model swings across scaffolds | SWE-bench Pro V2: task 32%, model 2.7%, scaffold 0.3% variance; TB2 IRT: model 88%, scaffold 8% | Evaluate the (model, scaffold) pair; report repeated runs |
| The harness decides the bill more reliably than the pass rate | "What Does a Harness Buy" (arXiv 2610.04433): up to 3x cost spread | Cost per successful task is a first-class metric |
| Diffusion is a decode-schedule difference | LLaDA/Dream/Fast-dLLM/dKV-Cache; DiffuAgent 2026 | Model the canvas, commit policy, edit policy, cache policy, commit trace |
| dLLMs are weak agent backbones today | DiffuAgent: malformed JSON, retry loops; useful as memory/tool-selection modules | Gate tool calls on full commit + schema validity; prefer dLLM in non-causal slots |
| SubQ Savant has a shared 4M window | SubQ docs (Dec 2026): input+output share 4M; reasoning always on | Reserve output budget explicitly or get empty content |

## Architecture

```
                 ┌─────────────────────────────┐
  campaign loop  │ runner / ledger / meta RSI  │  (existing)
                 └──────────────┬──────────────┘
                                │ one model call
                 ┌──────────────▼──────────────┐
                 │      generation protocol    │  GenerationRequest
                 │  AR | block diffusion |     │  canvas, commit/remask/edit,
                 │  infill/edit                │  stop policy, cache policy
                 └──────┬──────────────┬───────┘
                        │              │
          ┌─────────────▼───┐   ┌──────▼──────────────┐
          │ model profile   │   │   context planner   │
          │ capabilities,   │   │ sections, budget,   │
          │ window, cache,  │   │ cache prefix,       │
          │ reasoning, price│   │ compaction ladder   │
          └─────────────┬───┘   └──────┬──────────────┘
                        │              │
                 ┌──────▼──────────────▼───────┐
                 │        cost accounting      │  Usage -> CostBreakdown
                 └─────────────────────────────┘
```

Module map (implemented):
- `crates/harness-core/src/model_profile.rs` - capability descriptors and the profile registry.
- `crates/harness-core/src/context.rs` - budget, assembly, eviction/truncation, compaction plan.
- `crates/harness-core/src/generation.rs` - AR/block-diffusion/infill requests, validation,
  commit trace, tool-call barrier.
- `crates/harness-core/src/cost.rs` - disjoint token buckets, cache hit rate, cost breakdown,
  cost per success.
- `crates/harness-core/src/session.rs` - event-sourced JSONL session log (model calls, tool
  calls/results, approvals, compaction, errors, usage totals).
- `crates/harness-core/src/transcript.rs` - typed conversation items (user/assistant/tool
  result/policy rejection/summary), replay from a session, and text rendering.
- `crates/harness-core/src/tools.rs` - tool registry, permissions, executor/approver traits, and
  defensive tool-argument parsing.
- `crates/harness-core/src/agent_loop.rs` - the ReAct loop over `ModelClient`, `ToolExecutor`, and
  `Approver`, with context compaction, observation truncation, a spend guardrail, bounded
  retries, session resume, and per-run usage/cost accounting.
- `crates/harness-core/src/provider.rs` - OpenAI-compatible chat-completions adapter: request
  builder, response/usage parser, SSE streaming (text and tool-call deltas reassembled, usage from
  the final chunk), pluggable `HttpTransport`, a `curl` transport, and endpoint presets for SubQ,
  OpenCode Console, and OpenCode Zen.
- `crates/harness-core/src/anthropic.rs` - native Anthropic Messages adapter (content blocks,
  `tool_use`/`tool_result`, disjoint cache usage buckets, SSE streaming) and exact token counting
  through `/v1/messages/count_tokens`.
- `crates/harness-core/src/gemini.rs` - native Gemini adapter (`generateContent`/`countTokens`,
  user/model roles, `functionCall`/`functionResponse` parts, merged same-role turns, SSE streaming)
  with exact token counting.
- `crates/harness-core/src/tokenizer.rs` - `TokenCounter` trait and the heuristic fallback.
- `crates/harness-core/src/summarize.rs` - the `Summarizer` trait and a model-backed
  `ModelSummarizer` used by the compaction ladder.
- `crates/harness-core/src/sandbox.rs` - `Sandbox` backend trait, process-level backend,
  sandbox policy/output types, and a sandboxed `shell` tool executor.
- `crates/harness-core/src/evals.rs` - pass@k, pass^k, and cost per successful task.
- `crates/harness-core/src/bench.rs` - benchmark runner over a `BenchmarkScaffold`, aggregating
  pass@k, pass^k, tokens, cost, and cost per success into a markdown table, with raw run records.
- `crates/harness-core/src/workspace.rs` / `toolkit.rs` / `policy.rs` / `connect.rs` - coding
  tools, sandboxed toolkit, approval policy, endpoint resolution.
- `crates/harness-core/src/swebench.rs` - SWE-bench Verified adapter: public-dataset JSONL
  loading, prediction/outcome loading, official resolution grading, and a per-instance report.

## Ten design rules

1. **Capabilities are data, not branches.** A `ModelProfile` says what a model can do
   (`GenerationKind`, `ModelFeature`), what it costs, and how it caches. Adding a model is a
   profile, not a code path.

2. **The prompt is a cache line.** Stable sections (instructions, tool schemas, examples, pinned
   memory) are assembled first in canonical order; dynamic sections keep insertion order. The
   planner reports `cacheable_prefix_tokens`, the unbroken leading run that a provider can reuse.
   Never put a timestamp or request id before reusable content.

3. **Context is a budgeted cache, not a workspace.** `ContextBudget` reserves output tokens (only
   when input and output share a window) and a safety margin. Sections carry priority and a pin
   flag; eviction drops lowest priority first, and the marginal section is truncated (head + tail)
   rather than sacrificed whole.

4. **Compaction is a ladder.** `plan_compaction` emits, in order: clear old tool results, mask old
   observations, summarize into an external record, drop. Stable/pinned material is never touched.
   Every action reports its sequential reclaim estimate, so a plan can be audited.

5. **Deduplicate and rank before adding.** Exact duplicates are evicted during assembly. Retrieval
   should prefer precision over recall at long lengths: a focused 300-token prompt beat a 113k
   history in Chroma's LongMemEval probe.

6. **Subagents isolate context.** A subagent gets intent and references, not a copy of the parent
   context, and returns conclusions and artifact paths. Fan-out is for independent, read-heavy
   work; acting agents need the full trace.

7. **Tools are a narrow, typed surface.** Native JSON calls for a small stable set; code mode when
   tool count or intermediate payloads grow; progressive disclosure always. Every tool has
   permission metadata, and code runs in a sandbox.

8. **Diffusion is a first-class decode schedule.** `BlockDiffusionConfig` exposes block length,
   steps, commit policy (confidence/fixed/entropy), remasking, token-to-token edit, and guidance.
   `GenerationTrace` records a commit trace and counts forward passes, not just tokens, because
   confidence-thresholded decoding has a content-dependent step count.

9. **Never execute a half-denoised tool call.** `gate_tool_call` requires a fully committed span,
   schema-valid arguments, and a confidence floor. In agentic dLLM deployments, prefer the model
   for non-causal slots (memory summarization, tool selection, drafting) until tool-call validity
   is proven on your workload.

10. **Measure the bill and the reliability, not just the score.** Log per-call usage buckets, cache
    hit rate, per-section token attribution, and cost per successful task. Report pass^k, not only
    pass@k: reliability decays as p^k and is where harness engineering pays.

## Model profiles

`ModelProfile` fields: context window, optional output cap, shared input/output, supported
generation kinds, feature set, reasoning mode, fixed temperature, cache profile, pricing.

Built-ins:
- `generic-autoregressive` - 128K, native tools, optional reasoning, automatic prefix cache.
- `generic-block-diffusion` - 32K, block diffusion + infill, commit traces, constrained decoding.
- `subq-savant-1.4` - documented SubQ facts only:

| Fact | Value | Source |
|---|---|---|
| Context | 4M tokens, shared between input and output | docs.subq.ai FAQ / models |
| Reasoning | Always on; billed as output; effort low/high/max | docs.subq.ai models |
| Temperature | Fixed at 1 | docs.subq.ai models |
| Price | $0.10 / $0.01 cached / $0.50 per 1M input/cached/output | docs.subq.ai models |
| Cache minimum | Not published -> `None`, no invented number | unknown |
| Max output | Not published -> `None` | unknown |
| TTFT | 10.28 s at 1M, 45 s at 4M (company claim) | subq.ai Savant post |

The 12M-token figure is a research result, not a product window, and is not modeled.

## Context assembly and compaction

Assembly (`ContextPlan::assemble`):
1. Order stable kinds canonically, then dynamic sections in insertion order.
2. Deduplicate exact content.
3. If over budget, evict unpinned sections by (priority, size, order).
4. If the marginal section would overshoot, truncate it to the remaining budget (head 2/3,
   tail 1/3); evict if the remainder is below 16 tokens.
5. Report total, limit, over-budget amount, evictions with reasons, truncations, and the
   cacheable prefix.

Compaction (`plan_compaction`) keeps recent tool results (4) and recent history (8) verbatim,
reduces the rest to a 32-token digest, then summarizes at ~25% budget, then drops. It reports
`feasible: false` when only pinned material remains.

The agent also checks the structured transcript sent to providers. Repeated large
file reads retain the latest complete observation and keep every tool-call ID
paired. Small or unknown local contexts start with 128-line file pages. When a
provider explicitly rejects the context size, the agent can shorten tool output
and retry within the normal retry limit. The retry has a new request ID and
shares the same turn. Original results stay in the session log. No tool executes
again during this recovery. A prompt with no reducible output fails directly.

When a shell result exceeds its token cap, the agent folds adjacent `INFO`,
`DEBUG` or `TRACE` records with the same text and changing numbers. A run of
nine or more keeps the first and last record and reports the number skipped.
Other output, including test failures, stays in order. The usual head and tail
limit applies if the folded result is still too large. When a spill directory
is available the agent writes the original tool result there before folding.

`--no-network` also tells agents with a workspace shell to use local tools and
libraries. The sandbox backend determines enforcement. The execution fingerprint
separates scores collected before these agent changes from new experiments.
The task checks and promotion criteria stay the same.

[Desktop observations](COMPUTER-USE.md) reserve space in the context budget.
A screenshot travels with the next request and any retries, then expires.
The serialized transcript, context hooks and model-error logs omit the pixels.
The tool registry can mark a top-level argument private. Desktop typing uses
this for `text`. The loop records a placeholder on the proposed call and the
execution event, including proposals that policy blocks. The approver, tool
hooks and executor receive the actual arguments.

## Generation protocol

| Concept | Autoregressive | Block diffusion | Infill |
|---|---|---|---|
| Canvas | append-only | fixed block, masked | masked span |
| Commit | one token/pass | confidence, fixed, or entropy | denoise until resolved |
| Revision | none | remask, token-to-token edit | expand/delete if supported |
| Cache | exact prefix | exact prefix + approximate in-block | exact prefix |
| Accounting | tokens | forward passes, tokens/forward, remasks, edits | tokens |

Validation (`GenerationRequest::validate`) checks mode support, shared-window room, output caps,
threshold ranges, block/step bounds, variable-length editing support, native-tool support, and
cache refresh intervals.

## Evaluation plan

Follow the (model, scaffold) pair, and report:
- task success with repeated runs (pass^k), not a single pass@1;
- tokens and dollars per solved task, broken down by section;
- cache hit rate per request and per task;
- tool-call error rate and human interventions;
- for long context: RULER length sweep -> multi-needle/aggregation -> HELMET/LongBench v2/MRCR ->
  your own task through the real assembly pipeline;
- for diffusion: tool-call validity, NFE, tokens/forward, and edit acceptance with an external
  verifier.

## Implemented now vs. roadmap

Implemented: capability profiles, context budgeting/assembly/compaction planning, generation
request validation (including fixed-temperature and shared-window rules), commit trace, tool-call
gate, cost accounting, `arh models` CLI; a persistent JSONL session log; a typed transcript with
session replay; a permissioned tool registry with defensive argument parsing; the agent loop with
compaction, a spend guardrail, observation truncation, bounded retries, session resume, and
per-run usage/cost; an OpenAI-compatible chat-completions adapter with a pluggable transport,
SSE streaming, and SubQ/OpenCode endpoint presets (`arh endpoints`; chat is now the `arh` UI); a
model-backed summarizer wired into the compaction ladder; a sandbox backend trait with process and
macOS Seatbelt backends and a sandboxed shell tool; pass@k / pass^k / cost-per-success evaluation
metrics; and a benchmark runner with a comparative scaffold ablation (evidence below), plus a
SWE-bench Verified adapter with offline grading (`arh swebench`), and native Anthropic and Gemini
adapters with exact token counting.

Added in v0.2: a confined workspace toolset (`workspace.rs`: read/list/glob/grep/edit/write/todo,
symlink-safe path containment, read-before-write), a rule-based approval policy (`policy.rs`:
built-in destructive-command denies, read-only pipeline auto-approval, user rules), a coding
toolkit with a credential-free shell environment (`toolkit.rs`), protocol-aware endpoint presets
and one client factory (`connect.rs`, including an offline demo model), Claude Opus/Sonnet 5.5
profiles, and loop hardening in `agent_loop.rs`: cancellation, a live event observer, retry backoff
that skips permanent errors, argument validation before execution, a repeat-call guard, and tool
results for every proposed call (fixing invalid follow-up requests after a rejection). The
Anthropic adapter now groups tool results into one user turn and flags failures with `is_error`.
Front ends: `arh -p` (headless), `arh swarm` (parallel agents, optional git worktrees, live dashboard),
`arh watch`, `arh replay`, and the `harness-tui` crate.

Added in v0.3 (paper-aligned):
- `harness_config.rs`: the harness as data. `flow` (formerly `freehand`, the default) and `guided` presets, validation (the
  Meta-Harness interface check), prompts, toolkit selection, and the environment bootstrap.
- Freehand (arXiv 2612.02442): `bash` tool with per-call `timeout_s`, descriptive ~200-word
  prompt, facts-only meter (`LoopConfig::meter`), self-managed context (`Agent::context_file`:
  snapshot after each reply, merge the model's edit with the turn's new results, validate
  call/result pairing, adopt and log `TranscriptEdited`, or revert with a reason), last-resort
  compaction. Kept opt-in because the paper shows the effect reverses on weaker models.
- Meta-Harness (arXiv 2603.28052): `evolve.rs` (suite, scores, Pareto frontier) and `arh evolve`
  (candidate store with raw traces, proposer limited to `proposals/*.json`, sandboxed evaluator
  with executable checks, search/test split).
- MGH (Zhang, Li, Khattab 2026): decomposition through code. `arh -p --no-tools` (one bounded
  call over piped input, input clipped to the window) and `arh -p` as sub-agents, depth-limited via
  `ARH_DEPTH`, with usage rolled into the parent's meter through `ARH_USAGE_FILE`.
- The interactive TUI (`arh`), cancellable streaming (curl transport kill on cancel),
  per-endpoint stored keys, and a `local` preset.

Added in v0.4 (one surface, self-improving):
- A single entry point. `arh` is the UI, `arh -p` is headless (it replaced `exec`, `ask`, `chat`,
  and `llm`), and everything else is a slash command. The remaining subcommands are hidden.
- The task is a user turn in the transcript, sent once. Re-appending it after tool results made
  models re-verify finished work. On the coding suite this cut guided-mode tokens about 8x
  (483K to 59K for 8 runs) at an unchanged 100% pass rate.
- `/improve` searches for a better harness for the active model. Its current decision rules and
  evidence are described in [Improving a harness](IMPROVEMENT.md).
- UI: tool display modes, animations, smooth streaming, 60 fps pacing with synchronized updates,
  in-app text selection with clipboard copy, and a redesigned picker.

Added in v0.5 (code-level self-improvement):
- Harness plugins that need no compiler. A harness is a folder: `config.json` plus `tools/` and
  `hooks/` scripts, run through `PluginRuntime` inside the agent's sandbox. Custom tools take
  JSON from `$ARH_TOOL_ARGS`. `LoopHooks` adds four points: `tool_result` (rewrite
  observations), `context` (rewrite the history, validated by `validate_context`), `verify` (reject
  "done" with feedback, at most two rounds, logged as `Verification` events and replayed), and
  `bootstrap` (extend the system prompt).
- The proposer may submit scripts in `proposals/<name>/` with a config, as enforced by
  `ProposalsOnly`. The evaluator validates configurations, checks script paths and syntax,
  and runs tool examples in a sandbox before scoring. It installs only the evaluated
  config and scripts after checking their fingerprint again.
- `examples/suites/hard.jsonl`: 13 harness-stress tasks, each verified fair by `gen_hard.py`.
  `examples/harnesses/test-first` is a reference plugin harness. Results are in
  `docs/BENCHMARKS.md`.

## Working in a terminal

The composer and transcript share the same column edges from the welcome screen through
the first reply. The editor grows upward. At 120 columns the session panel fits beside a
chat at least 84 columns wide. At 150 columns a second panel holds prompt navigation and file
shortcuts. Short terminals drop the panels to keep room for the conversation. Tests cover
these transitions with a draft, an active request, a selection and an approval.

Three useful references for this design are the [Codex bottom pane](https://github.com/openai/codex/blob/main/codex-rs/tui/src/bottom_pane/mod.rs)
for keeping input and status together, [Claude Code fullscreen navigation](https://code.claude.com/docs/en/fullscreen)
for pausing auto-scroll and returning to the latest output, and [Devin CLI shortcuts](https://docs.devin.ai/cli/reference/keyboard-shortcuts)
for compact tool summaries with details on demand. The breakpoints and side panel contents
are specific to arh. See the [fullscreen controls](../README.md#fullscreen-workspace).

### Animation cost

The renderer draws two pixels per terminal cell. Changing one colour channel in either pixel
can resend both colours and a glyph. The smooth themes now round the moving light to six
steps between palette stops while keeping the underlying gradients at full precision.
Aurora drifts more slowly. Starting a draft pauses the scene clock.

| Theme | Previous bytes per frame | Current bytes per frame |
|---|---:|---:|
| Dusk + Dither | 1,846 | 1,846 |
| Dusk | 21,122 | 11,745 |
| Dither | 363 | 363 |
| Aurora | 113,856 | 25,702 |
| Grove | 30,906 | 6,253 |
| Sakura | 27,231 | 8,105 |

These are mean bytes written by Ratatui's Crossterm backend for the landscape alone in a
176 × 41 viewport. The baseline was commit `319b4c4`. Each scene ran for 16 frame updates
at 125 ms intervals starting at 0, 13 and 24.5 seconds, excluding the initial draw at each
start. The test `fullscreen_motion_preserves_the_palette_with_small_frame_diffs` tracks how
many cells change and how many colours survive. Actual terminal throughput varies with size
and frame timing.

## Learning from measured proposals

Each study has a fixed suite, execution settings and model. `harness-core::improvement` compares
the same tasks and attempt indices, then chooses a parent and a tactic from search data. A win
attributable to one changed setting can produce a more specific tactic. The new tactic starts
with zero trials. This gives the optimizer a way to change its own proposal strategy without
giving it write access to the evaluator or the ability to award itself credit.

The CLI supplies a temporary view of search traces to the proposer. Its tools can read files,
submit a single change with `submit_change`, or write a scoped proposal bundle. It has no shell.
The evaluator saves traces and checks per phase and per batch. If a task declares
`editable_files`, evaluation reconstructs the initial files and copies only the declared
solution files into a clean directory. Project memory, shared credentials and subcalls are
disabled for these experiments.

Search freezes one challenger before validation. It must meet the win condition again on fresh
attempts, with no loss on an individual task, then demonstrate held-out competence. A token win
requires complete usage data. No alternative challenger is selected using validation scores.
An adoption preserves the previous harness for `/improve rollback`.

`/improve compare` instead runs a fresh study with no selection step. Every distinct seed runs
on all available splits. Its report includes task regressions, gains and token use. Comparison
scores stay separate from the search history, and the interactive client cannot install a
comparison result. See the [protocol and limits](IMPROVEMENT.md) for implementation details.

### Further work

- Measure on larger, independently authored suites with additional models and random seeds.
- Add tokenizer-exact accounting for providers without a count endpoint.
- Extend OS isolation options in environments without Seatbelt or bubblewrap.

## Measured evidence (controlled ablation)

Run `cargo test -p harness-core --test harness_comparison -- --nocapture`.
The five synthetic tasks use the same scripted model policy. The full scaffold
has tools, bounded retries and six turns. The baseline has three turns without
tools or retries. Both use a 2K window for the long-context task.

| Three repeats per task | Full | Baseline |
|---|---:|---:|
| Solved | 12/15 | 3/15 |
| pass@3 | 80% | 20% |
| pass^3 | 80% | 20% |
| Reported tokens (lower bound) | 363,600 | 454,500 |

Both solved the direct question. Only the full scaffold solved the tool,
transient-failure and long-context tasks. Neither solved the impossible task.
The failure simulates a lost provider response, so the complete price is unknown
for both. Retries recovered the answer without recovering the missing counts.

The second test runs only the four fully metered tasks. These prices come from
the local SubQ profile applied to scripted token counts.

| Fully metered subset | Full | Baseline |
|---|---:|---:|
| Solved | 9/12 | 3/12 |
| Tokens | 333,300 | 454,500 |
| Total cost | $0.00792 | $0.01080 |
| Cost per success | $0.00088 | $0.00360 |

Isolation cost (`cargo test -p harness-core sandbox -- --nocapture`, 10 trivial commands):
plain process backend 73 ms, Seatbelt backend 83 ms - about 1 ms per command for OS-level write
and network confinement. The harness ablation above is byte-identical before and after adding
the sandbox backend, since the loop's tool executor is unchanged.

## References

Primary sources are linked inline in `research_notes/Best LLM harness methods/*.md` and in
`reports/Best LLM harness methods.md`. Core anchors: Chroma context rot; Lost in the Middle (TACL
2024); Anthropic context engineering; JetBrains context management; MemGPT; RLM (arXiv
2512.24601); LLaDA; Dream; Fast-dLLM; dKV-Cache; BD3-LM; DiffuAgent; SubQ docs; vLLM prefix
caching; SGLang RadixAttention; SWE-agent; SWE-bench Pro V2; Terminal-Bench 2.0 IRT study.
