# Prompt/KV caching and token efficiency for LLM harnesses

Sources are primary vendor docs where available, plus papers and independent benchmarks. Prices and model lineups are as published in November–December 2026 and change frequently; every figure below is tied to the source that reported it. Where two sources disagree, both are shown.

## Provider prompt caching: mechanisms, minimums, TTLs, multipliers, gotchas

### Takeaway

All five providers implement the same primitive — reuse the KV state of an exact token prefix — but expose it differently: Anthropic uses explicit `cache_control` breakpoints (or one top-level automatic breakpoint), OpenAI and Gemini cache automatically by prefix, and DeepSeek runs an automatic disk-backed prefix cache. Reads are 10×–50× cheaper than fresh input; writes cost 1.25×–2× on Anthropic and can cost extra on OpenAI, while DeepSeek and Gemini implicit caching charge no write premium. The universal gotcha is that any byte change early in the prompt invalidates everything after it.

### Cited Findings

**Anthropic (Claude API)**
- Two modes: automatic caching via a single top-level `cache_control` field, or explicit breakpoints on individual content blocks; at most 4 breakpoints per request, and automatic caching consumes one slot. Render order is tools → system → messages, so a breakpoint on the last system block caches tools and system together. — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching); [anthropics/skills prompt-caching notes](https://github.com/anthropics/skills/blob/main/skills/claude-api/shared/prompt-caching.md)
- Pricing multipliers: 5-minute cache write 1.25× base input; 1-hour write 2×; cache read 0.1× on most models, 0.05× on Opus 5.5 and Sonnet 5.5, 0.025× on Fable/Mythos 5.1 and 5.2. TTL defaults to 5 minutes; 1 hour is optional. A hit refreshes the TTL, and generation time counts against the lifetime. — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing); [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- Caching pays for itself after one cache read with the 5-minute TTL, after two reads with the 1-hour TTL. Cache hits do not count against rate limits. Mixing TTLs requires longer-TTL entries to appear before shorter ones. — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- Minimum cacheable prefix is model-dependent and non-monotonic: 512 tokens on the newest Claude 5-generation models (Fable/Mythos 5.x, Opus 5.5, Sonnet 5.5, Haiku 5.5), 1,024 on Opus 4.8/Sonnet 5/Sonnet 4.6, 2,048 on Opus 4.7, and 4,096 on Opus 4.6/4.5 and Haiku 4.5. Shorter prompts are silently not cached (no error; `cache_creation_input_tokens` stays 0). — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching); [Bartłomiej Krupa, prompt cache floors](https://bartlomiejkrupa.dev/articles/prompt-cache-floors-by-model)
- Invalidation: any byte difference in the prefix, a changed `tool_choice`, added images, changed thinking config/effort, or reordered JSON keys (e.g. Swift/Go map ordering) invalidates the cache from that point on. Cache diagnostics can diff consecutive requests to find the divergence. Claude Code's `/compact` and adding an MCP server force an uncached turn. — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching); [Claude Code prompt caching docs](https://code.claude.com/docs/en/prompt-caching)
- Claude Code chooses TTL by billing context: 1-hour cache on a Claude subscription within plan usage, 5-minute cache on API key/credits/cloud providers. — [Claude Code prompt caching](https://code.claude.com/docs/en/prompt-caching)

**OpenAI**
- Prompt caching is on by default for supported models; docs describe cached input as "discounted up to 95%". The GPT-6 announcement says "discounts of up to 90% on cached input tokens" and a 30-minute reuse window, so the exact max discount is model-dependent and the two OpenAI sources differ. — [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching); [OpenAI, Better prompt caching for GPT-6](https://openai.com/index/better-prompt-caching-for-gpt-6)
- GPT-5.6+ controls: `prompt_cache_options.mode` (implicit vs explicit), explicit `prompt_cache_breakpoint` on content blocks, up to 4 breakpoints written per request, and matching against up to the latest 80 breakpoints in a conversation. TTL is `30m` by default or `12h`. Legacy `prompt_cache_retention` was `in_memory` (≈5–10 min of inactivity, up to 1 hour) or `24h` (typically ~30 min, up to 24 hours). — [OpenAI Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create); [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
- Requests are routed by a hash of the first ~256 tokens; `prompt_cache_key` is combined with that hash to improve routing stickiness. One coding customer's hit rate improved from 60% to 87% after adopting it. — [OpenAI prompt caching cookbook](https://developers.openai.com/cookbook/examples/prompt_caching_201)
- Cached input tokens still count toward tokens-per-minute rate limits; there is no manual cache clearing. Cache entries are KV tensors, not prompt text, and are not shared across organizations or regions. — [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
- Reusable instructions should go in a developer message at the start of `input`: instruction tokens in the `instructions` field are billed uncached on every request and do not carry over cache eligibility with `previous_response_id`. On older models, requests sharing a prefix and key above ~15 requests/minute can miss. — [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching); [Azure OpenAI prompt caching](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/prompt-caching)

**Google Gemini**
- Implicit caching is on by default for Gemini 2.5 and newer, with discounts of 95% on Gemini 4+, 90% on Gemini 3 and 2.5, and 75% on Gemini 2 and earlier (Google Cloud's overview); Vertex's overview states a flat 90% for 2.5+. Explicit `CachedContent` is supported only on the `generateContent` API (not the Interactions API, and not Gemini 4 Argon onward). — [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching); [Context caching overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/context-cache/context-cache-overview)
- Minimum cacheable input: 4,096 tokens for most Gemini 3/4 models, 2,048 for Gemini 2.5 Flash/Pro. Some Google pages list 6,144 for 3.0 Flash Preview, 3.1 Pro Preview, 3.7 Flash and 3.8 Flash implicit caching, so the published floor is inconsistent and should be treated as "well above 4K". — [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching); [LaoZhang analysis of Gemini caching pricing](https://blog.laozhang.ai/en/posts/gemini-context-caching)
- Explicit caching bills input tokens at standard price to create the cache, plus storage for the TTL duration; implicit caching has no storage cost. Explicit TTL defaults to 1 hour on Vertex with no documented maximum; implicit prefixes can live up to 24 hours. From January 12, 2027, Gemini 4 Hydrogen and later support TTL cache control with cache writes at 1.25× by default. — [Context caching overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/context-cache/context-cache-overview); [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching)
- Agent-loop gotcha on Gemini 4 Argon and newer: the full previous request is cached only if the new request adds at least 2,050 tokens; smaller additions cause the last 2,050 tokens to be reprocessed at the standard rate. Model output, thoughts and function results count toward the 2,050. — [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching)

**DeepSeek**
- Context caching on disk is enabled by default with no code change. Every request builds a disk cache; a later request hits only if it fully matches a persisted cache prefix unit. Units are persisted at the end of user input, at the end of model output, and when the system detects a common prefix across requests. Best-effort, not guaranteed; unused caches are cleared after roughly hours to days. No separate cache-write or storage fee is documented. — [DeepSeek context caching guide](https://api-docs.deepseek.com/guides/kv_cache/); [ByteCosts DeepSeek caching guide](https://bytecosts.com/blog/deepseek-context-caching-guide/)
- As of Dec 2026, deepseek-flash peak prices are $0.30/MTok cache-miss input, $0.006/MTok cache-hit input, $1.20/MTok output; deepseek-v4-pro is $1.32 / $0.044 / $3.96. A hit is therefore ~2% of a miss on Flash and ~3.3% on Pro, roughly a 97–98% discount. Off-peak rates are half. Peak is 01:00–04:00 and 06:00–10:00 UTC on weekdays. — [DeepSeek models & pricing](https://api-docs.deepseek.com/quick_start/pricing/); [Bearly DeepSeek pricing](https://bearly.ai/guides/deepseek-api-pricing)
- Usage is reported as `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`. — [DeepSeek context caching guide](https://api-docs.deepseek.com/guides/kv_cache/)

### Inferences
- For an agent harness making 20+ sequential calls per task with a fixed system prompt and tool set, the prefix is re-read far more often than it is written, so a near-100% prefix hit rate is the single largest cost lever available to the harness; at Anthropic's 0.1× read multiplier, 90% of input spend on repeated prefixes disappears.
- The per-model minimum being non-monotonic means routing a workload to a cheaper model can silently disable caching; harnesses should log `cache_creation_input_tokens` per model rather than assume caching is active.
- DeepSeek's "complete unit" matching is stricter than a generic longest-prefix match: an edited earlier turn can make the exact unit unreachable even though a shorter prefix exists. Append-only conversation transcripts maximize hits.

### Gaps
- The exact OpenAI per-model minimum cacheable length table was not captured (third-party summary says 1,024 visible tokens on newest models); treat as unverified.
- No source quantified DeepSeek's minimum prefix length or its maximum cache retention.
- No source quantified the latency (TTFT) benefit of provider prompt caching per model; only the cost multipliers are documented.

## Prefix-cache-friendly prompt design

### Takeaway

Order the prompt from most stable to least stable, serialize deterministically, and never put a timestamp, request ID, or per-user value before reusable content. Multi-turn conversations should be append-only so each turn reuses the previous prefix; compaction is the main harness action that breaks this, so it should be done deliberately and at cache-cold boundaries.

### Cited Findings
- Recommended ordering: system prompt → tools → few-shot examples → retrieved context → user query. "A single dynamic token near the top (a timestamp, a request ID, a per-user name) invalidates everything after it." — [AWS Builder Center, prompt caching with SGLang](https://builder.aws.com/content/3GUFqqZkV3SYF8hD9JSTSGfpWDe/prompt-caching-for-open-weight-llms-with-sglang-radix-attention)
- Anthropic's cache key is the exact bytes of the rendered prompt up to each breakpoint; reordered JSON keys or a different tool in the list invalidate all later breakpoints. Tool definitions render before system, so caching the system block caches tools too. — [anthropics/skills prompt-caching notes](https://github.com/anthropics/skills/blob/main/skills/claude-api/shared/prompt-caching.md)
- Anthropic automatic caching moves the breakpoint to the last cacheable block as the conversation grows, so multi-turn reuse requires no manual marker updates. — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- OpenAI: developer messages at the start of `input` remain in history when using `previous_response_id` and stay cache-eligible; the `instructions` field does not. Explicit breakpoints should be placed after the stable prefix when the default breakpoint includes changing content. — [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
- Gemini's own advice is to put large common content at the beginning and send similar prefixes close together in time. — [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching)
- Parallel requests that arrive before the first request has written the cache entry all miss; sparse traffic can miss because the TTL expired. Claude Code's `/compact`, adding an MCP server, or switching models forces an uncached turn. — [HoneyHive comparison of OpenAI/Anthropic/Google caching](https://www.honeyhive.ai/learn/prompt-caching); [Claude Code prompt caching](https://code.claude.com/docs/en/prompt-caching)
- Multi-tenant servers isolate caches with a salt/extra key (vLLM `cache_salt` in the first block hash; SGLang `extra_key`), so identical text in different tenants does not share KV. — [vLLM APC design doc](https://docs.vllm.ai/en/latest/design/prefix_caching); [SGLang radix_cache source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)

### Inferences
- Cache-aware compaction should summarize early history once, then keep the summary fixed and place it after the stable system/tools block; re-summarizing every turn or inserting the summary before the original system prompt destroys reuse on every subsequent call.
- Because parallel fan-out (subagents, batch calls) races the first cache write, a harness can pre-warm the cache with one cheap request before launching parallel work.
- Retrieval results should be appended in a stable order per document set, not re-ranked between turns, or the prefix breaks at the retrieval boundary.

### Gaps
- No source measured hit-rate delta from canonical JSON serialization in a real harness; the claim that it matters is documented qualitatively by Anthropic.
- No source quantified the cost of compaction-induced cache misses.

## Serving-side caching (vLLM, SGLang, routing, KV cache management)

### Takeaway

Open-source serving engines make prefix reuse nearly free: vLLM hashes KV blocks (16 tokens by default) and evicts LRU, SGLang keeps KV in a radix tree with leaf-first LRU and reference counting, and both expose cache-aware scheduling. In measured deployments, a warm prefix cut TTFT by ~88–90% on a 2,871-token prompt, and FP8 KV cache raised throughput ~15% while doubling resident context.

### Cited Findings

**vLLM Automatic Prefix Caching**
- Hash-based: each full block's hash covers the parent hash, the block's tokens, and extra metadata (LoRA ID, multimodal hash, cache salt). Only full blocks are cached; block size is 16 tokens by default. Since v0.11 the default hash is SHA-256; `sha256_cbor` gives reproducible cross-language hashing. Eviction is LRU. Partial-block matching (`--prefix-match-unit`) exists for hybrid models. — [vLLM APC design](https://docs.vllm.ai/en/latest/design/prefix_caching); [vLLM engine args](https://docs.vllm.ai/en/stable/configuration/engine_args)
- vLLM V1 enables prefix caching by default; measured overhead is <1% throughput loss at a 0% hit rate, with "several times" improvement at high hit rates. — [vLLM V1 announcement](https://vllm.ai/blog/2025-01-27-v1-alpha-release)

**SGLang RadixAttention**
- KV cache is kept in a radix tree across requests with LRU leaf-first eviction and per-node reference counts; common ancestors survive until their children are evicted. It is compatible with continuous batching, paged attention and tensor parallelism, with negligible overhead on a miss. — [SGLang paper (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf)
- Eviction policy is configurable (`lru` default, plus `slru`, `lfu`, `priority`, `tlru`, `joint_lru`, `state_cost`); the docs recommend starting with LRU and changing only against a measured hit rate. — [SGLang radix eviction policies](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy)

**Measured effects and routing**
- 2,871-token prompt, cache miss vs hit: DeepSeek-R1-Distill-Qwen-1.5B TTFT 190.6 ms → 23.7 ms (−87.6%); 7B 692.3 ms → 69.3 ms (−90.0%), with 2,870 of 2,871 tokens cached. SGLang's cache-aware router sends requests sharing a prefix to the same worker. — [AWS Builder Center](https://builder.aws.com/content/3GUFqqZkV3SYF8hD9JSTSGfpWDe/prompt-caching-for-open-weight-llms-with-sglang-radix-attention)
- Paged KV: blocks of 16 tokens with an append-only block table; for Qwen3-32B a token costs 256 KiB in BF16 and 128 KiB in FP8, so an 8k-input/512-output request needs ~2.08 GiB (BF16). — [Michał Wojdylak, KV cache in benchmarks](https://michalwojdylak.com/blog/kv-cache-llm-inference-benchmarks)
- Prompt Cache (modular attention reuse across prompts) reports 8× TTFT reduction on GPU and 60× on CPU. CacheBlend extends reuse to non-prefix chunks with selective recomputation (~18% of tokens); one independent study measured a 7–18% accuracy gap versus full prefill at r=15%, while an LMCache demo reported a 98% hit rate, 42% lower latency and 2× cache utilization. — [Prompt Cache, MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html); [CacheBlend, EuroSys 2025](https://dl.acm.org/doi/10.1145/3689031.3696098); [KV reuse study](https://arxiv.org/html/2603.20218); [LMCache CacheBlend demo](https://blog.lmcache.ai/en/2026/04/01/accelerating-openclaw-agents-with-cacheblend)

**KV cache quantization and offloading**
- FP8 KV halves cache memory. On Llama-3.1-8B under load, vLLM measured 14.9% higher output throughput, 13.0% faster runtime and 14.8% lower median inter-token latency; break-even context was ~7k tokens after kernel improvements. — [vLLM FP8 KV-cache blog](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html)
- Cloudflare: FP8 KV on Kimi K2.6 raised resident context from ~686k to ~1.37M tokens, reached 2,192 tok/s at 64 concurrent requests vs out-of-memory at 64 in BF16 (41% higher peak), at ~30% lower cost per token, with benchmark scores indistinguishable (GSM8K 94.24 vs 94.09, MMLU 89.11 vs 89.04). Per-token speed at equal concurrency is a few percent slower. — [Cloudflare, smaller faster safer models](https://blog.cloudflare.com/smaller-faster-safer-models/)
- KIVI 2-bit KV quantization: 2.6× lower peak memory, up to 4× larger batch, 2.35–3.47× throughput with near-identical quality. NVFP4 KV is ~50% smaller than FP8 with <1% accuracy loss and up to 3× better TTFT in NVIDIA's tests. Tiered KV offloading (GPU→CPU→NVMe) improved throughput up to 5.8× and cut mean TTFT from 60 s to 10 s on a 253B model. — [KIVI, ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html); [NVIDIA NVFP4 KV blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache); [Red Hat tiered KV offloading](http://developers.redhat.com/articles/2026/11/02/benchmarking-tiered-kv-cache-offloading-h100-gpus-openshift-ai-3-5)

### Inferences
- For self-hosted harnesses, prefix-aware routing is as important as the cache itself: with N replicas, random load balancing cuts expected hit rate roughly by N for a shared system prompt.
- KV quantization and offloading are operator levers, not harness levers; the harness only benefits indirectly through lower cost per token and higher concurrency.
- CacheBlend-style non-prefix reuse matters for agent harnesses because retrieved chunks and tool outputs move position between turns, which pure prefix caching cannot exploit.

### Gaps
- No source quantified cache-aware routing's hit-rate or cost effect on a real multi-replica harness.
- No source gave a paged-attention speedup number in isolation; PagedAttention's benefit is memory efficiency, not raw speed.
- No source compared vLLM APC vs SGLang RadixAttention head-to-head on the same workload.

## Token reduction techniques and evidence

### Takeaway

The reliable, large wins come from removing tokens the model never needed: shorter outputs, deferred tool definitions, code execution that keeps intermediate data out of context, and truncating tool results. Learned prompt compression (LLMLingua family) can shrink input 2–5× but evidence on end-to-end benefit is mixed and it can cost accuracy and latency. Every token-reduction technique that rewrites the prefix also destroys prompt-cache hits, so it must be evaluated net of that.

### Cited Findings

**Output length control**
- Output tokens cost several times input tokens and dominate latency. Structural constraints ("at most three bullets, 15 words each") are followed far more reliably than "be concise"; stop sequences and splitting short-answer from long-explanation calls are effective; on reasoning models the reasoning setting is the largest output lever. A worked example: with output/input price ratio 5, output is 16% of a RAG answer's cost, 38% of a chat turn, and 91% of a drafting tool's. — [Multigrid, output length control](https://multigrid.ai/learn/control-output-length)
- Concise CoT reduced average response length by 48.70% versus standard CoT (GPT-3.5 −47.62%, GPT-4 −49.77%) without a performance penalty. — [Concise Chain of Thought paper](https://arxiv.org/html/2401.05618)
- Benchmarking 12 models: responses are often far longer than necessary; a "provide only the minimal answer" prompt cut responses by up to 88% and energy by up to 58% while improving quality, with 25–60% energy savings across strategies. A later controlled study attributes the energy effect to output length rather than verb choice. — [Brevity is the soul of sustainability, ACL 2025](https://aclanthology.org/2025.findings-acl.1125); [GreenSwap, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2366.pdf)

**Tool schema and tool-result overhead**
- Code execution with MCP: one Google Drive→Salesforce workflow fell from 150,000 to 2,000 tokens (98.7%) by exposing tools as a code API, loading definitions on demand and keeping intermediate results in the sandbox. — [Anthropic, code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp)
- Tool Search Tool cut a 77K-token tool preamble to ~8.7K (85%) and raised Claude Opus 4 from 49% to 74% on Anthropic's internal MCP evaluation. Programmatic tool calling cut average usage from 43,588 to 27,297 tokens (37%) on complex research, and ~38% of billed input tokens on a 75-tool benchmark with unchanged accuracy. — [Milos Mitrovic summary of Anthropic tool-use releases](https://milos-mitrovic.online/blog/fixing-mcp-tool-bloat-tool-search-vs-code-execution)
- Independent Bifrost benchmark of Code Mode vs classic MCP: −58.2% input tokens at 96 tools, −84.5% at 251 tools, −92.8% at 508 tools, with pass rates ≥98.5%. Anthropic's 98.7% and Cloudflare's ~1,000 tokens (from 1.17M) are vendor-reported, single-workflow figures. An AIMultiple test with GPT-4.1 and 63 tools measured 78.5% fewer input tokens and 77.4% fewer total tokens, but ~7% higher latency and 120% more output tokens. A small synthetic reproduction found 70.6%→92.0% savings as data grew from 10 to 300 customers, with most savings coming from tool results rather than definitions. — [MCP tool calling at scale](https://maxim-articles.ghost.io/mcp-tool-calling-at-scale-cutting-token-cost); [Oakgen analysis](https://oakgen.ai/blog/code-execution-with-mcp-token-savings); [Zenn reproduction](https://zenn.dev/ma2no4413/articles/mcp-code-execution-token-benchmark)
- Tool definitions are 300–1,000 tokens each; five MCP servers can be ~55K tokens before the first user message, and Anthropic's internal configs reached 134K. Anthropic places tool-selection degradation at 30–50 tools; RAG-MCP measured 13.62% baseline tool-selection accuracy vs 43.13% with retrieval. — [Milos Mitrovic](https://milos-mitrovic.online/blog/fixing-mcp-tool-bloat-tool-search-vs-code-execution)

**Learned prompt compression**
- LLMLingua uses a small LM to prune low-information tokens and reports compression up to 20×; LLMLingua-2 reframes this as token classification with a BERT-sized encoder, reporting 2–5× compression, 3–6× faster compression than prior methods, 1.6–2.9× end-to-end latency reduction and 8× lower GPU memory. — [Prompt compression survey, NAACL 2025](https://aclanthology.org/2025.naacl-long.368.pdf); [LLMLingua-2, ACL 2024 Findings](https://aclanthology.org/2024.findings-acl.57)
- Extractive vs abstractive on MeetingBank QA: original prompt 87.75 EM at 3,003 tokens; GPT-4 abstractive compression 84.86 EM at 1,221 tokens (2.5×); LLMLingua-2 86.92 EM at 970 tokens (3.1×). Extractive token pruning matched abstractive quality at a higher ratio. — [LLMLingua-2 paper](https://aclanthology.org/2024.findings-acl.57.pdf)
- Counter-evidence: an independent production test compressed ~4,800-token prompts to 3,000/2,500/2,000 and saw accuracy fall 90% → 80% → 78% → 72.5%, while end-to-end latency rose from 6.0 s to 11.1–12.8 s because the compressor added 7–8 s. A latency study found no substantial end-to-end gain in optimized serving stacks; >1.3× speedups only with unoptimized frameworks, high-end GPUs, or >10k-token prompts at >4× compression, and LLMLingua-2 was the only practical variant. Code completion and synthetic tasks were most sensitive. — [Emumba compression test](http://emumba.com/resources/blogs/does-prompt-compression-lead-to-better-llm-performance/); [Prompt Compression in the Wild](https://arxiv.org/html/2604.02985)

**Dedup and truncation**
- Code execution inherently deduplicates and truncates: only what the script prints returns to context, so repeated tool results and full data tables never re-enter the window. The Zenn reproduction showed 1,807 tokens of raw order data disappearing from context entirely. — [Zenn reproduction](https://zenn.dev/ma2no4413/articles/mcp-code-execution-token-benchmark)

### Inferences
- Ranked by expected savings for a tool-heavy harness: (1) cap output length and reasoning effort, (2) move multi-step tool loops into code, (3) load tool schemas lazily, (4) truncate/summarize tool results, (5) learned compression last.
- Learned compression is most defensible on long retrieved documents that are read once, and least defensible on the cached system/tool prefix, where it both breaks the cache and risks removing instructions.
- Tool-result truncation is effectively free compared with LLMLingua: no extra model, no accuracy model risk beyond information loss, and it composes with caching because it usually happens at the tail of the prompt.

### Gaps
- No source quantified gist/soft-token compression or its accuracy trade-off.
- No source isolated the effect of deduplication alone.
- No source measured prompt compression net of lost cache hits.

## Inference speed techniques relevant to harness throughput

### Takeaway

Decode-side acceleration (speculative decoding, Medusa, multi-token prediction) delivers 1.5–5× at low batch sizes and is a serving-stack property, not something a harness controls directly. What a harness controls is the number of sequential model calls, output length, and how many independent calls run in parallel; those determine whether any of the serving speedups are felt.

### Cited Findings
- EAGLE-2 (dynamic draft trees) reports 2.5×–5× speedup, up to 5×, roughly 1.3× over EAGLE-1: 4.26× on Vicuna-13B MT-bench, 5.00× on LLaMA2-Chat-13B HumanEval at temperature 0, with average acceptance length ~4.8 tokens per cycle. EAGLE-3 reports up to 6.5× and a 1.38× throughput gain at batch size 64 in SGLang. vLLM's docs note observed EAGLE speedups are lower than the paper's reference numbers. — [EAGLE-2, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.422); [EAGLE repo](https://github.com/SafeAILab/EAGLE); [EAGLE-2 wiki](https://aiwiki.ai/wiki/eagle_2)
- Medusa: Medusa-1 >2.2× without quality loss, Medusa-2 2.3–2.8× per the paper (a secondary source quotes 2.3–3.6×). Typical acceptance makes non-greedy decoding lossy. — [Medusa, ICML 2024](https://proceedings.mlr.press/v235/cai24b.html); [POFE explainer](https://pofe.ai/learn/inference/medusa-eagle/)
- Multi-token prediction (MTP): DeepSeek-V3 reports 85–90% acceptance of the second drafted token and 1.8× tokens per second. SGLang on H200 measured 1.8× throughput at batch 1 and 1.5× at batch 32; AMD/SGLang measured 1.25–2.11×. Qwen3-Next also ships MTP. — [DeepSeek-V3 technical report](https://arxiv.org/html/2412.19437); [Microscale MTP lesson](https://www.microscale.academy/act/serving/lesson/mtp); [AMD MTP blog](https://rocm.blogs.amd.com/software-tools-optimization/mtp/README.html)
- Speculative decoding gains shrink at high batch sizes because the verify pass becomes compute-bound; production engines see less than paper numbers. — [Local AI Master speculative decoding guide](https://localaimaster.com/blog/speculative-decoding-guide)
- Code mode collapses a loop of tool calls into one model inference: "120 lookups become one inference instead of 120." — [Ironclad Academy, code mode](https://ironclad.academy/ai-engineering/articles/code-execution-vs-tool-calling)
- Prefill dominates TTFT on long prompts, which is why prefix-cache hits translate directly into latency: 87.6–90.0% lower TTFT was measured on a warm 2,871-token prefix. — [AWS Builder Center](https://builder.aws.com/content/3GUFqqZkV3SYF8hD9JSTSGfpWDe/prompt-caching-for-open-weight-llms-with-sglang-radix-attention)

### Inferences
- For a harness, the highest-leverage "speed" change is reducing sequential turns: a 5-turn tool loop at 2 s/turn costs 10 s of latency regardless of decoding speed, while code mode can make it one turn.
- Parallel independent tool calls reduce wall time roughly proportionally to fan-out, bounded by rate limits and cache-write races; no source measured this, but the latency arithmetic follows from sequential vs concurrent execution.
- Speculative decoding and MTP matter most for interactive latency at batch 1; at high concurrency the harness's cost per token is governed more by KV memory and batching.

### Gaps
- No sourced measurement of batched parallel tool calls in a harness.
- No sourced measurement of streaming's effect on perceived latency or token cost.
- No source quantified the interaction between prefix caching and speculative decoding throughput.

## Cost accounting: attribution, cache hit rate, cost per successful task

### Takeaway

Providers expose enough fields to compute cache hit rate and the input/output split per request, but none expose per-component attribution (system vs tools vs history vs retrieval) — that requires the harness to log the rendered prompt sections itself. Cost per successful task is the right north-star metric and is almost never reported by harness benchmarks; the evidence that exists is model-level (FLOPs or cost per correct answer).

### Cited Findings
- Usage fields: Anthropic returns `input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens` (with `ephemeral_5m_input_tokens` / `ephemeral_1h_input_tokens`) and `output_tokens`; OpenAI returns `input_tokens_details.cached_tokens` and `cache_write_tokens`; Gemini returns `usage.total_cached_tokens` / `cached_content_token_count` and `prompt_token_count`; DeepSeek returns `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`. — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching); [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching); [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching); [DeepSeek context caching guide](https://api-docs.deepseek.com/guides/kv_cache/)
- Hit-rate formula: sum hit tokens across requests and divide by the sum of hit and miss tokens, so long turns carry more weight; keep per-request counts for diagnosis. A first call with hit = 0 usually means something at the front of the prompt changes every time (a timestamp is the classic culprit); a mid-conversation collapse means the change sits mid-history. — [ByteCosts DeepSeek guide](https://bytecosts.com/blog/deepseek-context-caching-guide/); [DeepSeek caching guide](https://ai.en.chat-deep.ai/docs/deepseek-context-caching)
- Worked example (DeepSeek Flash, peak, 10k input + 2k output): all uncached $0.0054; 8k cached $0.003048, a 43.6% total saving and 78.4% input-cost saving, because output cost is unchanged. A cache-hit percentage must not be presented as the same percentage saved on the whole bill. — arithmetic from [Bearly DeepSeek pricing](https://bearly.ai/guides/deepseek-api-pricing); method from [deepseek caching explainer](https://ai.en.chat-deep.ai/docs/deepseek-context-caching)
- Anthropic break-even: 5-minute TTL pays off after one cache read, 1-hour TTL after two. OpenAI's cached input is up to 95% cheaper, Gemini implicit 75–95% depending on generation, DeepSeek ~97%. — [Anthropic prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching); [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching); [Gemini caching overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/context-cache/context-cache-overview)
- Cost per successful answer at model level: Datology reports 0.41 vs 0.43 TFLOPs per correct answer for a 4B curated model vs a 2B baseline, and ~35× more FLOPs per correct for Qwen3.5-4B, driven mainly by output verbosity (32.5 vs 1,284 mean output tokens). — [Datology, brevity is the soul of inference efficiency](https://www.datologyai.com/blog/brevity-is-the-soul-of-inference-efficiency)
- Output share of cost formula with price ratio k = P_out/P_in: `output_share = k·T_out / (T_in + k·T_out)`. Worked examples at k = 5: RAG answer 16%, chat turn 38%, drafting tool 91%, classification 2%. — [Multigrid](https://multigrid.ai/learn/control-output-length)

### Inferences
- A harness should emit one structured span per model call containing: model, rendered-section token counts (system, tools, history, retrieval, output), `cache_read`, `cache_write`, `output`, latency, and task/attempt IDs. That is sufficient to compute cost per component and cost per successful task without provider support.
- Cost per successful task = total spend / successes, counting retries and failed attempts; a cheaper model with a lower success rate can lose on this metric even at a lower price per token.
- Cache hit rate should be reported both per request and per task; the per-task view is what determines whether an agent's long tail is dominated by re-prefill.
- Because output is billed several times input, a harness's cost model should treat output tokens as the primary budget line for chat-style endpoints and input/cache as the primary line for long-context agent loops.

### Gaps
- No public harness benchmark was found that reports cost per successful task or per-component token attribution; most report pass rates only.
- No source standardized cache-hit-rate accounting across providers (they differ on whether cached tokens count toward rate limits and on write pricing).

## Practical checklist: highest-ROI optimizations

### Takeaway

Order by (expected savings × frequency) / implementation cost: maximize prefix-cache hits first, cut tool and result tokens second, cap output third, and only then consider learned compression. Caching is the only lever that is both free and compounding on every turn.

### Cited Findings
- Stable-prefix ordering is the highest-leverage caching change; a single early dynamic token invalidates everything after it. — [AWS Builder Center](https://builder.aws.com/content/3GUFqqZkV3SYF8hD9JSTSGfpWDe/prompt-caching-for-open-weight-llms-with-sglang-radix-attention)
- Code mode cut input tokens 58–93% depending on tool count in an independent benchmark, 98.7% in Anthropic's best-case workflow, and 78.5% in AIMultiple's test at the cost of ~7% latency and more output tokens. — [MCP tool calling at scale](https://maxim-articles.ghost.io/mcp-tool-calling-at-scale-cutting-token-cost); [Anthropic code execution](https://www.anthropic.com/engineering/code-execution-with-mcp); [Oakgen](https://oakgen.ai/blog/code-execution-with-mcp-token-savings)
- Minimal-answer prompting cut responses up to 88% and energy up to 58%; concise CoT cut length ~49%. — [Brevity paper](https://aclanthology.org/2025.findings-acl.1125); [Concise CoT](https://arxiv.org/html/2401.05618)
- Warm prefix cache cut TTFT 87.6–90.0% in a measured SGLang deployment. FP8 KV raised throughput ~15% and doubled context; NVFP4 roughly halves KV again. MTP gives ~1.5–1.8× decode. — [AWS Builder Center](https://builder.aws.com/content/3GUFqqZkV3SYF8hD9JSTSGfpWDe/prompt-caching-for-open-weight-llms-with-sglang-radix-attention); [vLLM FP8 KV blog](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html); [Microscale MTP](https://www.microscale.academy/act/serving/lesson/mtp)

### Inferences
Ranked checklist with expected magnitude (magnitudes are from the cited sources above; the ranking is mine):

1. **Freeze and front-load the prefix.** System + tools first, dynamic content last, no timestamps/IDs. Expected: 90%+ of repeated input cost eliminated when hits occur (Anthropic 0.1×, OpenAI up to 95% off, Gemini 75–95%, DeepSeek ~97%); TTFT −88–90% on self-hosted warm prefixes.
2. **Enable caching deliberately and verify it.** Anthropic automatic `cache_control` or an explicit breakpoint after tools+system; OpenAI `prompt_cache_key` for routing stickiness (60%→87% hit rate reported); check `cache_read`/`cache_creation` per model.
3. **Pick TTL by traffic shape.** 5m default; 1h only when sessions idle >5 minutes (write costs 2× vs 1.25×).
4. **Canonicalize serialization and tool ordering.** Deterministic JSON key order, stable schema order. Effect unquantified but prevents total cache loss.
5. **Defer tool definitions and compress tool results.** Lazy schema loading 85% off the preamble; code execution 58–93% off input at scale; sandbox required.
6. **Cap output structurally.** Shape constraints, stop sequences, max_tokens as a fuse, lower reasoning effort where task allows. 25–60% energy savings on general tasks; up to 88% response reduction on QA-style tasks.
7. **Keep multi-turn history append-only and compact rarely.** Compaction invalidates the prefix; do it at cache-cold boundaries and keep the summary stable afterward.
8. **Route by prefix when self-hosting.** Cache-aware routing is required for hits across replicas; APC is on by default in vLLM and RadixAttention in SGLang.
9. **Quantize/offload KV if self-hosting.** FP8 ~15% throughput and 2× context; NVFP4 ~2× more; tiered offload up to 5.8× throughput for long-context agentic workloads.
10. **Use speculative decoding/MTP if self-hosting.** 1.5–2× decode at low batch; diminishing returns at high concurrency.
11. **Avoid learned prompt compression unless the prompt is read-once and very long.** Independent tests show accuracy loss and latency overhead in optimized stacks; it also destroys cache hits.
12. **Instrument cost per successful task.** Log per-call usage fields and section token counts; optimize the metric rather than per-token price.

### Gaps
- Magnitudes for items 4 and 7 are unquantified in the sources.
- No source compared the full checklist end-to-end on one harness, so the combined savings cannot be stated as a single number; the levers partially overlap (e.g. code mode reduces both tool definitions and results, and shorter prompts reduce cache-write cost).
