# Agent-loop architecture and tool-use protocols for LLM harnesses

## Loop patterns: single ReAct loop vs plan/execute vs planner/worker/critic vs orchestrator/subagents

### Takeaway
The evidence supports a single interleaved ReAct-style loop as the default, with explicit planning only when the task is long-horizon and the plan is concrete and replannable, and with subagents used mainly for context isolation or genuinely independent fan-out, not as a default architecture.

### Cited Findings
- ReAct interleaves reasoning traces with actions and observations; on ALFWorld it beat the paper's named imitation-learning and RL baselines by 34 percentage points in absolute success rate (benchmark- and prompt-specific) — [Atlan](https://atlan.com/know/ai-agent/react-vs-plan-and-execute-agent-architecture); [Agentic Systems Quarterly](https://agenticsystemsquarterly.com/posts/react-vs-plan-and-execute-loops-in-production)
- Plan-and-Act results on WebArena-Lite: naive planner 20.60%, ReAct with no planner 36.97%, static well-built planner 43.63%, replanning after every action 53.94% — a naive planner is *worse* than no planner, while a grounded replanner is much better — [plan-and-act-agent repo](https://github.com/crzyc0d3r/plan-and-act-agent)
- ReWOO (planner emits tool calls with placeholders, workers fill evidence, solver answers) reported 5x token efficiency and a 4% accuracy improvement on HotpotQA relative to ReAct-style loops in the paper's setting — [Atlan](https://atlan.com/know/ai-agent/react-vs-plan-and-execute-agent-architecture)
- One practitioner comparison measured ReAct at ~2,000–3,000 tokens and $0.06–0.09/task vs Plan-and-Execute at ~3,000–4,500 tokens and $0.09–0.14/task, with task-completion accuracy 85% vs 92% (single workload, not a controlled study) — [DEV Community](https://dev.to/jamesli/react-vs-plan-and-execute-a-practical-comparison-of-llm-agent-patterns-4gh9)
- Anthropic distinguishes workflows (LLM calls on predefined code paths) from agents (LLM directs its own process and tool use); its five workflow patterns are prompt chaining, routing, parallelization, orchestrator-workers, and evaluator-optimizer; orchestrator-workers is recommended when subtasks cannot be predicted in advance (e.g. multi-file coding), and multi-agent systems for high-complexity separation of concerns — [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- Cognition argues against default multi-agent architectures for coding: subagents cannot share the full context, so decisions get lost in a "telephone game"; it recommends single-threaded linear agents with full context sharing and read-only subagents for research-like work — [Cognition, Don't build multi-agents](https://cognition.ai/blog/dont-build-multi-agents)
- ReAct's interleaved state is more resilient in dynamic environments (reported 20–30% higher success on multi-step web navigation), while Plan-and-Execute can finish stable long-form tasks with ~40% fewer LLM calls (secondary summary, no primary numbers shown) — [Inference Systems](https://inferensys.com/differences/agentic-workflow-orchestration-frameworks/stateful-vs-stateless-agent-architectures/react-agent-loop-state-vs-plan-and-execute-agent-state)

### Inferences
- The dominant variable is not "plan or not" but whether the plan is *grounded* (concrete steps the executor can execute) and *revised on surprise*. A planner that emits vague steps adds cost and hurts.
- ReAct is the right default because it is the cheapest correct loop and self-corrects from observations; plan/execute pays off when horizon is long and each step is expensive enough that re-deriving the global plan every turn is wasteful.
- Orchestrator/worker pays off when subtasks are independent or when a worker's context can be discarded after returning a summary. It underperforms for tightly coupled edits where each decision depends on the previous one.
- Planner/worker/critic is best treated as an evaluator-optimizer applied to artifacts (code, reports), not as the main control loop, since the critic's value depends entirely on the quality of its evaluation signal.

### Gaps
- No controlled comparison of planner/worker/critic against plain ReAct on the same benchmark was found in this search.
- Tree of Thoughts and Reflexion were not covered by the retrieved sources; their reported gains are not verifiable here.

## Tool calling representations: native JSON function calling vs code mode / CodeAct; progressive disclosure and tool search; MCP token costs; structured outputs

### Takeaway
For small, stable tool sets, native JSON function calling is the simplest and cheapest protocol; as tool count or intermediate payload size grows, code-execution interfaces (CodeAct / code-mode) and progressive tool disclosure dominate on tokens, while MCP's schema tax is the main thing to engineer around.

### Cited Findings
- CodeAct consolidates agent actions into executable Python; across 17 LLMs on API-Bank plus a new benchmark it reports up to 20% higher success than text/JSON action alternatives, and lets the agent revise prior actions or self-debug from interpreter errors — [CodeAct paper page](https://huggingface.co/papers/2402.01030); [ICML 2024 poster](https://icml.cc/virtual/2024/poster/33320)
- Anthropic's code-execution-with-MCP example reduces token usage from 150,000 to 2,000 (98.7%) by loading tool definitions on demand from a filesystem and filtering intermediate data inside the sandbox instead of passing it through the model; the post does not publish measurement method or model details (vendor illustration) — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp); [Oakgen analysis](https://oakgen.ai/blog/code-execution-with-mcp-token-savings)
- Anthropic's docs report ~38% fewer billed input tokens from code execution in an internal 75-tool benchmark with accuracy unchanged, and state that tool selection degrades past ~30–50 available tools (tool search addresses this) — [Oakgen summary of Anthropic docs](https://oakgen.ai/blog/code-execution-with-mcp-token-savings)
- Measured MCP schema overhead (per turn, schema only): GitHub MCP 3,546 tokens for 26 tools, GitLab 1,194 for 9, Slack 679 for 8; attaching all three costs ~5,400 tokens every turn before the user types anything — [MCP discussion #772](https://github.com/orgs/modelcontextprotocol/discussions/772)
- Progressive disclosure (search-then-load tool definitions) is reported to drop consumption from ~150,000 to ~2,000 tokens in Anthropic's example and 75–95% in meta-tool implementations; naive full-description loading is 3,000–5,000 tokens per tool, 30,000–50,000 for 10 tools (vendor/blog estimates) — [BuildMVPFast](https://www.buildmvpfast.com/blog/mcp-hidden-cost-cli-agent-infrastructure-2026); [Synaptic Labs](https://www.synapticlabs.ai/blogs/bounded-context-packs-meta-tool-pattern); [MCP-1st-Birthday guide](https://huggingface.co/spaces/MCP-1st-Birthday/mcp-extension-progressive-disclosure/blob/main/docs/guide_progressive_disclosure_implementation.md)
- A cross-server measurement reports MCP-induced input-token growth of 3.25x to 236.5x and an average 9.5% accuracy hit, attributed mostly to eager tool-definition loading and round-tripping data through the model (vendor blog measurement) — [Kloia](https://www.kloia.com/blog/how-to-optimize-mcp-token-usage)
- BFCL grades tool calls by AST matching and executable evaluation across simple, multiple, parallel, multi-turn and irrelevance categories; V4 weights are agentic 40%, multi-turn 30%, live 10%, non-live 10%, irrelevance 10%; the leaderboard distinguishes native function-calling models from prompt-based ones and applies format-sensitivity tests only to the prompt-based ones (JSON/Python/XML tool descriptions and call formats) — [HoneyHive](https://www.honeyhive.ai/learn/bfcl); [benchgraph](https://benchgraph.dev/b/bfcl)

### Inferences
- The crossover is roughly tool count and payload size: JSON function calling is optimal when the tool set is small and results are short; code mode wins when there are many tools, when results are large (the model should filter them before they enter context), and when the model needs loops/conditionals over calls.
- Code mode changes the failure surface: instead of "invalid JSON arguments", failures become runtime errors the model can read and self-correct, which is likely a large part of CodeAct's gain.
- MCP is not inherently expensive; the expense is eager `tools/list` schema injection plus routing every result through the model. Progressive disclosure and in-sandbox filtering are the two highest-leverage fixes.

### Gaps
- No retrieved source quantified structured-output / constrained-decoding effects on tool-call reliability (e.g. grammar-constrained JSON or strict schema modes). BFCL's parameter-validation category indirectly measures argument correctness, but no ablation was found.
- Toolformer was not covered by the retrieved sources.

## Parallel tool calls, speculative/optimistic tool execution, and structuring the loop so the model can act while tools run

### Takeaway
Parallelize independent calls the model already decided on, and speculate on the next call while the model is still generating, but keep speculative results isolated until the model confirms them.

### Cited Findings
- PASTE predicts concrete future tool invocations from recurring agent patterns and executes them speculatively while the LLM is still generating, with speculative results isolated from authoritative session state until the LLM confirms the invocation; it reduces exposed tool stalls across deep-research, software-engineering, and scientific-agent workloads — [PASTE, arXiv 2603.18897](https://arxiv.org/html/2603.18897)
- A worked example: three independent 300ms API calls take 900ms sequentially vs 300ms in parallel (3x); a reported composite of parallel + speculative execution gives ~1.5x, then another ~1.5–2x, over the sequential baseline (secondary vendor research) — [Zylos Research](https://zylos.ai/en/research/2026-04-08-speculative-execution-parallel-tool-calling-ai-agents)
- Speculative execution composes with parallel execution: parallel speeds up the batch the model already emitted, speculation acts one step earlier on a call the model has not yet decided; mispredictions waste compute and are discarded on a miss — [Viral Ruparel](https://viralruparel.com/blog/speculative-tool-execution-cut-agent-latency); [Agentic Design](https://agentic-design.ai/patterns/parallelization/speculative-tool-execution)
- BFCL includes a dedicated "parallel" category, i.e. emitting multiple calls in one turn is treated as a distinct capability to evaluate — [HoneyHive](https://www.honeyhive.ai/learn/bfcl)

### Inferences
- The safe structure is an async loop: dispatch all read-only calls concurrently, stream partial observations back as they arrive, and serialize write/side-effecting calls behind their ordering and approval constraints.
- Speculation should only cover idempotent, read-only tools, and results must be committed only on confirmation; otherwise the harness risks state divergence, which is a correctness bug, not just wasted compute.
- Latency gains from speculation are bounded by prediction accuracy; n-gram-style predictors over tool sequences are the cheap baseline, and the benefit concentrates in repetitive workflows (test→read→edit cycles).

### Gaps
- No end-to-end task-success measurements for speculation were found (only latency); the accuracy cost of mispredictions is unquantified.

## Context layout inside a loop: what to append, observation compression, error handling and retry, loop detection and termination

### Takeaway
Keep the reasoning trace and tool-call arguments intact, compress old *observations* rather than rewriting the whole history, and treat compaction as a failure-prone subsystem that needs thresholds, timeouts, and deterministic fallbacks.

### Cited Findings
- SWE-agent treats context management as a first-class ACI component alongside search/navigation, file viewer, file editor, and environment feedback (linter/syntax errors on edits) — [SWE-agent paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/5a7c947568c1b1328ccc5230172e1e7c-Paper-Conference.pdf)
- JetBrains compared LLM summarization (OpenHands-style) with observation masking (rolling window over tool outputs, keeping reasoning and actions) over runs of up to 250 turns on software-engineering agents; a 10-turn masking window was the best balance, masking is dramatically cheaper because it neither runs a summarizer nor risks expanding context, while summarization is the only approach that bounds context in principle — [JetBrains Research](https://blog.jetbrains.com/research/2025/12/efficient-context-management); [m2ml summary](https://m2ml.ai/post/observation-masking-beats-llm-summarization-for-agent-context-cmshm3knz0df611mphhwnsczb)
- Naive truncation breaks reasoning, and summarization was found unreliable in production; a hybrid of head/tail preservation plus a retrievable memory store held up better (practitioner talk) — [Sally-Ann Delucia](https://www.youtube.com/watch?v=esY99nYXxR4)
- A documented compaction failure loop: oversized context triggers summarization, the summarizer times out, no messages are deleted for safety, and the next message re-triggers the same failed compaction; compression needs timeout handling, token-estimation sanity checks, and deterministic fallback (blog analysis) — [Compresr](https://compresr.ai/blog/context-compression-vs-truncation-guide)
- Claude Code (reverse-engineered, secondary sources) uses automatic compaction at roughly 50% context usage with a forked subagent producing a structured summary and re-injection of the last file attachments, active skills (capped at 5,000 tokens per skill, 25,000 total), plan state and tool deltas; skills, CLAUDE.md and auto-memory are re-injected after compaction, and subagents run isolated loops with their own compaction — [vrungta](https://vrungta.substack.com/p/claude-code-architecture-reverse); [hidekazu-konishi](https://hidekazu-konishi.com/entry/claude_code_compaction_and_long_session_guide.html); [Fastio](https://fast.io/resources/claude-code-compaction)
- OpenHands models state as an append-only event stream of actions and observations, replayed into context each turn with condensation when it grows; no separate memory module — [OpenHands architecture](https://www.sandbase.ai/blog/inside-openhands-ai-coding-agent-architecture); [OpenHands paper](https://www.alphaxiv.org/abs/2407.16741)
- Loop termination in Claude Code is reported as a `maxTurns` cap plus a model-driven stop signal rather than a hard-coded exit, with runaway loops named as the top failure mode it addresses (reverse-engineered, secondary) — [vrungta](https://vrungta.substack.com/p/claude-code-architecture-reverse)
- In a scaffold ablation table (secondary, methodology unstated), adding retry logic to a minimal wrapper moved a SWE-bench-Pro-style score from 45% to 51%, and a full harness reached 60% vs 38% baseline — [BSWEN](https://docs.bswen.com/blog/2026-04-20-swe-bench-pro-agent-scaffold)

### Inferences
- Default policy: append full observations while they are small and recent; mask or truncate older ones; preserve every assistant reasoning turn and tool-call argument verbatim; summarize only as a last resort, and when summarizing, keep an external retrievable copy of the raw history.
- Error messages should be short, specific, and machine-actionable (the SWE-agent linter feedback principle); retries should be bounded and vary the action, with a no-progress detector on repeated identical calls or unchanged file state.
- Termination needs three layers: model-emitted finish, step/turn cap, and a progress heuristic (repeated observation hashes, no state delta). Compaction must have a fallback path (hard truncate to the last N turns) so a failed summary cannot wedge the loop.

### Gaps
- No controlled study comparing exact observation-budget policies (tokens per observation, head/tail vs middle-out truncation) was found.
- Retry/backoff design specifics (attempt counts, jitter, error classification) are sparsely documented publicly; the 13-point retry claim above is from a secondary blog with no methodology.

## Subagent orchestration: fan-out/fan-in, context isolation, handoffs, task state passing, cost accounting

### Takeaway
Use subagents to *isolate* context and to parallelize independent read-heavy work; never let them make coupled decisions that the parent cannot see, and pass full traces rather than summaries when a decision depends on earlier reasoning.

### Cited Findings
- Cognition's two principles: (1) maintain shared context across agents, (2) actions carry implicit decisions, so a subagent that acts without the parent's full context will make conflicting decisions; recommended pattern is a single-threaded main agent with read-only subagents for research — [Cognition](https://cognition.ai/blog/dont-build-multi-agents)
- Claude Code subagents run in a separate context window, do the noisy work (reading many files, scanning logs), and return only a conclusion; the main context never sees the bulk; subagents have their own compaction and can keep running in the background while the parent continues (secondary, reverse-engineered) — [hidekazu-konishi](https://hidekazu-konishi.com/entry/claude_code_compaction_and_long_session_guide.html); [vrungta](https://vrungta.substack.com/p/claude-code-architecture-reverse)
- A claimed 88–99% token reduction on large codebases from delegating file operations to Haiku subagents, with Haiku at roughly 1/20th the cost of the main model (vendor-style blog, no methodology) — [BSWEN](https://docs.bswen.com/blog/2026-03-20-claude-code-context-window-management)
- OpenHands's State object explicitly carries cumulative LLM cost and multi-agent delegation metadata alongside the event history, so cost and provenance are first-class data in the loop — [OpenHands case study](http://www.zhigouread.com/case-studies/openhands)
- Anthropic positions orchestrator-workers as the pattern for decomposable, unpredictable subtasks (multi-file coding, research) and multi-agent systems as appropriate when specialized agents handle separate concerns such as research and QA — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- GAIA leaderboards differ by what scaffolding they allow; HAL's bare-model vs scaffolded leaderboards for the same models can differ by 20–30 points, and fuller orchestration reports even higher system-level numbers (secondary summary) — [Digitortoise](https://digitortoise.com/ai-agent-benchmarks-guide)

### Inferences
- Fan-out is justified when (a) subtasks are independent, (b) each needs far more context than its conclusion, and (c) the parent only needs the conclusion. Fan-in should be explicit: each worker returns a structured result (files touched, findings, confidence, cost) rather than prose.
- Handoffs between *agents that act* should carry the full message trace, not a summary; handoffs to *research agents* can be summary-only because their output is informational.
- Cost accounting must be per-agent (tokens, wall-clock, tools) and attributed to the delegating task, otherwise fan-out silently dominates spend; the Haiku-subagent pattern is essentially a cost-routing decision.

### Gaps
- No public, controlled measurement of fan-out vs single-agent success rates on coding benchmarks was found; the case for/against rests on architectural argument (Cognition) and benchmark-scaffold variation (GAIA/HAL), not an ablation.

## Safety/approval gates, sandboxing, and how top coding agents structure their loops

### Takeaway
Every serious coding harness separates *policy* (the model proposes) from *execution* (a sandboxed runtime executes), and gates risky actions with per-tool allow/deny/ask rules; the loop itself is a simple observe→act→observe cycle wrapped in that permission layer.

### Cited Findings
- OpenHands: agent emits an Action, a Docker-sandboxed runtime executes it and returns an Observation, and an append-only event stream is the memory; the runtime exposes bash, an IPython server, and a Chromium/Playwright browser over a REST API, and the agent is just `step(state) -> action` — [OpenHands paper](https://www.alphaxiv.org/abs/2407.16741); [Sandbase analysis](https://www.sandbase.ai/blog/inside-openhands-ai-coding-agent-architecture)
- Claude Code is reported to expose six permission modes with per-tool allow/deny/ask rules using glob patterns, plus a hook architecture for intercepting tool calls (reverse-engineered, secondary) — [vrungta](https://vrungta.substack.com/p/claude-code-architecture-reverse)
- SWE-agent's ACI deliberately uses guardrails to prevent common mistakes and gives specific, concise error feedback (e.g. syntax errors on edit) rather than raw shell behavior; removing the `edit` command drops performance by 7.7 points in the paper's ablation (the ablation figure is from a secondary summary) — [SWE-agent paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/5a7c947568c1b1328ccc5230172e1e7c-Paper-Conference.pdf); [EmergentMind](https://www.emergentmind.com/topics/agent-computer-interface-aci)
- Anthropic's code-execution pattern explicitly puts tool calls inside a sandbox so intermediate data and sensitive values never enter the model context (privacy as a side effect of sandboxing) — [Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)
- Aider's loop enriches each request with a tree-sitter-derived, PageRank-ranked repository map packed into a token budget (default `--map-tokens` 1k), so the model always sees the structurally central symbols of the repo without loading files — [aider.chat](https://aider.chat/2023/10/22/repomap.html); [ArcYou teardown](https://arcyou.ai/en/teardowns/aider-repo-map)
- Claude Code's loop is described as a TAOR cycle (think-act-observe-repeat) with context assembly, compaction, permissions, and subagent spawning as the surrounding machinery rather than the loop itself (reverse-engineered, secondary) — [qubytes](https://qubytes.substack.com/p/claude-code-architecture-explained)

### Inferences
- The durable architecture across OpenHands, Claude Code, and SWE-agent is the same: a thin loop, a typed action/observation protocol, a sandbox that owns execution, and a policy layer outside the model. The model never gets ambient authority; it gets a narrow, reviewable action surface.
- Approval gating should be risk-tiered: read-only tools auto-allow, writes to workspace auto-allow or ask once, destructive/network/credential actions always ask; glob-scoped allowlists are the minimum viable mechanism.
- ACI design (bounded file views, line-numbered edits, lint feedback) is a safety mechanism as much as a capability one: it makes wrong actions fail loudly and cheaply before they touch state.

### Gaps
- Cline, OpenCode, Cursor, and Devin loop internals are not documented by any retrieved primary source; the only mentions were as examples of single-agent context engineering in the Cognition discussion.
- OSWorld and Terminal-Bench harness effects were not quantified by any retrieved source.

## What actually separates strong harnesses on benchmarks (SWE-bench Verified, Terminal-Bench, tau-bench, GAIA, BFCL, OSWorld)

### Takeaway
Published agent scores are system scores: the same model swings double digits across harnesses, and the harness differences that matter are context management, tool ergonomics, retry/error handling, turn budget, and verification. Benchmarks also differ in whether they reward capability (pass@k) or reliability (pass^k).

### Cited Findings
- Vals AI switched its SWE-bench Verified harness from SWE-Agent to mini-SWE-agent (bash-only) specifically because more sophisticated scaffolds boost scores but confound model capability with harness proficiency, aligning with the official leaderboard; the official self-submission board, a fixed bash-only harness, and vendor-tuned agents land several points apart for the same model — [Vals AI](https://www.linkedin.com/posts/vals-ai_weve-switched-our-swe-bench-verified-harness-activity-7442005757971038208-4Wav); [Local AI Master](https://localaimaster.com/models/swe-bench-explained-ai-benchmarks)
- SWE-bench Verified is usually run inside a scaffold (CodeAct- or SWE-agent-style), and the harness is itself a meaningful variable that should be checked when comparing scores — [Ertas AI](https://www.ertas.ai/benchmarks/swe-bench-verified)
- Three different agent systems running the same Claude Opus 4.5 on SWE-bench Pro produced 50.2%–55.4% (a 5.2-point spread from scaffold differences alone); Scale's analysis is cited as attributing 10–20-point swings to harness choices (secondary blog; the underlying numbers were not independently verified here) — [Digital Applied](https://www.digitalapplied.com/blog/swe-bench-verified-june-2026-benchmark-vs-scaffolding-analysis)
- A widely-circulated claim that the same model scores 80.9% vs 45.9% under different harnesses (a 35-point "scaffolding premium") appears in a secondary blog without traceable methodology and should be treated as unverified; the 5.2-point SWE-bench Pro spread is the more defensible magnitude (conflicting sources noted) — [AgentMarketCap](https://agentmarketcap.ai/blog/2026/04/07/agent-scaffolding-premium-swe-bench-harness-quality)
- tau-bench grades the final database state against the goal, not just the conversation, and introduced pass^k (all k runs succeed) as the reliability metric; gpt-4o agents succeeded on <50% of tasks, and pass^8 in retail was <25% — [tau-bench paper](https://arxiv.org/abs/2406.12045); [Hugging Face paper page](https://huggingface.co/papers/2406.12045)
- GAIA's HAL leaderboard shows 20–30-point differences between bare-model and scaffolded runs of the same models, and system-level orchestration entries score higher still (secondary summary) — [Digitortoise](https://digitortoise.com/ai-agent-benchmarks-guide)
- BFCL mixes categories where models fail very differently (e.g. one model at 0.928 simple_python vs 0.220 simple_javascript vs 0.440 sql), so a single overall accuracy hides tool-selection vs parameter-formatting vs irrelevance failures; V4 weights agentic 40%, multi-turn 30% (HoneyHive/benchgraph as above) — [benchgraph](https://benchgraph.dev/b/bfcl); [FutureAGI](https://futureagi.com/glossary/berkeley-function-calling-leaderboard-domain-specific-benchmark)
- The durable shape across trackers: a scaffold gap on GAIA and a reliability cliff on tau-bench pass^k (analysis) — [IoT Digital Twin PLM](https://iotdigitaltwinplm.com/ai-agent-benchmarks-swe-bench-gaia-tau-bench-2026)

### Inferences
- When comparing two harnesses, hold the model, tool set, max steps, seeds and scaffold constant and report the scaffold version; otherwise the comparison measures harness proficiency, not model capability.
- The harness levers that most plausibly produce the observed spreads are: (1) context management/compaction, (2) tool interface granularity and error messages, (3) retry and self-verification, (4) step budget and termination, (5) subagent context isolation. These map one-to-one onto the SWE-bench Pro and JetBrains findings above.
- Because pass^k decays like p^k, a harness that raises pass^1 modestly can still move pass^4 a lot; reliability engineering (deterministic tooling, state checks, retries) is therefore worth more on tau-bench-style tasks than a smarter planner.
- The most honest summary of benchmark deltas: benchmark→model ranking is stable at the top, but absolute numbers are not comparable across leaderboards, and single-model vendor claims without a named harness should be discounted.

### Gaps
- No retrieved source isolated the contribution of individual harness components on SWE-bench Verified with a proper ablation; the available numbers are cross-harness comparisons with confounded tool sets.
- Terminal-Bench and OSWorld scaffold effects are unquantified here.
