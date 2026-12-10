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
- `/improve` is RSI inside the harness. It runs the Meta-Harness search for the current model,
  then adopts the winner per model, but only when it is no less reliable, clearly better (in pass
  rate or 10% fewer tokens per solved task), and holds up on held-out tasks
  (`evolve::choose_adoption`).
- UI: tool display modes, animations, smooth streaming, 60 fps pacing with synchronized updates,
  in-app text selection with clipboard copy, and a redesigned picker.

Added in v0.5 (code-level self-improvement):
- Harness plugins that need no compiler. A harness is a folder: `config.json` plus `tools/` and
  `hooks/` scripts, run through `PluginRuntime` inside the agent's sandbox. Custom tools take
  JSON from `$ARH_TOOL_ARGS`. `LoopHooks` adds four points: `tool_result` (rewrite
  observations), `context` (rewrite the history, validated by `validate_context`), `verify` (reject
  "done" with feedback, at most two rounds, logged as `Verification` events and replayed), and
  `bootstrap` (extend the system prompt).
- `/improve` proposals can be folders of code. The proposer may write `proposals/<name>/`
  (enforced by `ProposalsOnly`). On macOS it also gets a Seatbelt shell confined to `proposals/`
  for testing. Every proposal passes `check_proposal` before evaluation: config validation,
  referenced files inside the folder, script syntax, and each tool's `example` smoke run.
  Adoption copies the folder atomically. One search per store at a time (`StoreLock`), and
  scratch workspaces are deleted.
- `examples/suites/hard.jsonl`: 13 harness-stress tasks, each verified fair by `gen_hard.py`.
  `examples/harnesses/test-first` is a reference plugin harness. Results are in
  `docs/BENCHMARKS.md`.

Hardening found by live testing:
- A live `/improve` run showed the proposer's sandboxed shell could read the config file holding
  stored API keys (reads were unrestricted), and it copied that file into its proposals.
  - Keys now live in `keys.json`, and `ToolkitOptions::read_deny` passes it to Seatbelt as a read
    deny for every agent shell, plugin, and proposer process. This is verified: `cat` returns
    "Operation not permitted".
  - Sub-calls get a key only through the opt-in `share_key_with_subcalls` setting; otherwise
    decomposition is not advertised for keyed endpoints.
- The same run showed two identical configs differing by about 28% in tokens, enough to pass a
  10% adoption threshold by luck. `/improve` now rejects duplicate proposals, re-runs a
  challenger and the incumbent (`--incumbent`, `scores-confirm.json`) before adoption, and
  requires 20% on the combined runs.
- The proposer had spent its whole budget running its own evaluations. It now sees the meter,
  is told the evaluator scores everything, and has a turn budget in its task.

Roadmap (deliberately not faked in this pass):
- additional OS-level sandbox backends (Landlock on Linux, container) behind the existing trait;
- tokenizer-exact counting for providers without a count endpoint;
- live model evaluation against OpenCode free models (requires `OPENCODE_API_KEY`).

## Measured evidence (controlled ablation)

`cargo test -p harness-core --test harness_comparison -- --nocapture` runs five tasks x three
repeats through the same loop, the same scripted model policy, and the same SubQ pricing, varying
only the scaffold: full (tools + bounded retries + six turns) versus baseline (no tools, no
retries, three turns). The long-context task runs a 2K-token window with compaction enabled.

| metric | full | baseline |
|---|---:|---:|
| solved | 12/15 | 3/15 |
| pass@3 | 80% | 20% |
| pass^3 | 80% | 20% |
| total cost | $0.0086 | $0.0108 |
| cost per success | $0.0007 | $0.0036 |

A tool-dependent task, a transient-failure task, and a long-context task (six evidence-gathering
rounds under a 2K window) flip from unsolved to solved; a direct task is solved by both (the
baseline is not a strawman); an impossible task is solved by neither (the benchmark is not
rigged). The full scaffold both solves more and spends less per success, because the baseline
burns tokens on runs that cannot finish. This is a component ablation on a synthetic suite with
scripted models - not a leaderboard comparison against other production harnesses.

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
