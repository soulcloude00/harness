# Long-Context Inference and SubQ (Subquadratic) Models

Scope note on evidence labels used below: **[Company docs]** = official documentation/model card; **[Company claim]** = vendor-published benchmark or marketing claim not independently reproduced; **[Third-party]** = independent or external analysis/benchmark; **[Press]** = news coverage; **[Peer-reviewed]** = paper with review or archival publication; **[Vendor report]** = a report published by a company with a commercial interest in the topic.

---

## Key Question 1: SubQ / Subquadratic: who they are, the sparse-attention architecture, released models, context lengths, API and pricing

### Takeaway
Subquadratic is a startup (launched publicly May 2026, $29M seed) selling long-context models built on **SSA (Subquadratic Sparse Attention)** — content-dependent selection of which positions each query attends to, with exact attention over the selected positions and claimed linear scaling in both selection and attention. The currently documented production lineup is **SubQ Savant** (text/reasoning, 4M-token context, `subq-savant-1.4`) and **SubQ Snap** (decision model, 384K context). The **12M-token** figure is repeatedly used in marketing but is explicitly described by the company's FAQ as a research result still in development, not a product window.

### Cited Findings

**Company and people**
- Subquadratic launched publicly on May 5, 2026 with $29M in seed funding; co-founders are Justin Dangel (CEO) and Alexander Whedon (CTO); the architecture is a proprietary transformer with sparse attention. [Press: SiliconANGLE](https://siliconangle.com/2026/05/05/subquadratic-launches-29m-bring-12m-token-context-windows-ai/)
- Subquadratic describes itself as "a frontier AI research company building the most compute-, memory- and sample-efficient algorithms and models," and lists staff from Meta, Google, NVIDIA, Ai2, Hugging Face, TwelveLabs, LlamaIndex, Oxford, Cambridge, MIT and BYU. [Company docs: subq.ai](https://subq.ai/?via=ailibricom)
- One press piece calls it a "Miami-based startup." [Press: CryptoBriefing](https://cryptobriefing.com/subquadratic-launches-savant-long-context-ai/)

**SSA mechanism (what is public)**
- SSA is "a linearly scaling attention mechanism" whose core idea is **content-dependent selection**: "For each query, the model selects which parts of the sequence are worth attending to, and computes attention exactly over those positions." The company says it "does not approximate attention." [Company docs: How SSA Makes Long Context Practical](https://subq.ai/how-ssa-makes-long-context-practical)
- Savant's launch post describes SSA as "content-dependent sparse attention" where "both selection and attention scale linearly with sequence length, while retaining the ability to access information from anywhere in the context," explicitly contrasting it with "quadratically expensive selection mechanisms like DSA." [Company docs: Introducing SubQ Savant](https://subq.ai/introducing-subq-savant)
- The SubQ 1.1 Small technical report states SSA "scales linearly in both compute and memory with sequence length" and that the model was trained at context lengths up to two million tokens, with retrieval generalizing beyond the training window to exploratory evaluations at twelve million. [Company docs: SubQ-1.1-Small Technical Report PDF](https://subq.ai/docs/subq-1-1-small-model-card.pdf)
- A third-party technical analysis describes SSA's routing as "a learned content router [that] scores all n keys against the query representation and selects k positions," with exact softmax over the k selected positions, router cost O(n), and effective k ≈ 16,000 constant from 128K to 1M. The same analysis notes NSA's block-level indexer is subquadratic rather than linear. [Third-party analysis: Louis Wang](https://louiswang524.github.io/blog/ssa-subquadratic-sparse-attention)
- A secondary summary of the 1.1 Small report says "the internal mechanism by which SSA achieves this is held back as outside the scope of the report, which focuses instead on the requirements and the experimental program." [Third-party summary: PJFP](https://pjfp.com/subq-1-1-small-subquadratic-sparse-attention/)

**Training lineage (important for evaluating claims)**
- The SubQ 1.1 Small model card post states: "We started with an existing open-weight frontier model, replaced dense attention with SSA, and built long-context capability through staged context extension (262K, 512K, 1M, 2M) followed by roughly one trillion tokens of continued pretraining on naturally long artifacts: books, documents, and repository-scale code." [Company docs: Introducing SubQ 1.1 Small](https://subq.ai/subq-1-1-small-technical-report)
- The New Stack reports the same conversion approach and that "the company has not said which open-weight model it started from"; it also quotes Whedon saying "We're not a sparse attention company either" and that the company has worked on non-attention architectures. [Press: The New Stack](https://thenewstack.io/subquadratic-sparse-attention-no-attention)
- A third-party audit notes a contradiction: the May launch framing was "ground-up, designed from scratch," while the June technical report says the model was converted from an existing open-weight model; it also notes the Appen evaluation brief was commissioned by Subquadratic. [Third-party analysis: Locsic](https://locsic.com/thinking/subq-three-month-audit/)

**Model lineage and context lengths**
- `SubQ 1M-Preview` was the first model, announced as "the first LLM built on a fully subquadratic architecture"; the company claimed a research result at 12M tokens with "almost 1,000x" attention-compute reduction at that length. [Company claim: Introducing SubQ](https://subq.ai/introducing-subq)
- `SubQ 1.1 Small` was the "second iteration of the SSA model, at the smallest size," released June 16, 2026; the company said it was deploying with design partners and planned "a broader lineup of models ranging from 2M to 12M tokens later in the year." [Company docs: Introducing SubQ 1.1 Small](https://subq.ai/subq-1-1-small-technical-report)
- API docs list `subq-savant-1.4` (alias `subq-savant-latest`, context window 4M) and `subq-snap-1.2`/`subq-snap-latest` (decision model); `subq-preview` and `subq-1p2-medium` were deprecated/shut down on November 25, 2026, with `subq-savant-1.4` as the recommended replacement. [Company docs: Models](https://docs.subq.ai/using-the-api/models); [Company docs: Release notes](https://docs.subq.ai/using-the-api/release-notes)
- Release notes say "SubQ Savant, previously SubQ Preview, entered early access" and that "subq-preview already serves Savant 1.4." [Company docs: Release notes](https://docs.subq.ai/using-the-api/release-notes)
- The decision-model family: Snap Preview (Oct 2, 2026), Snap 1.1 (Oct 22, 2026), Snap 1.2 (Nov 11, 2026), Snap 1.3 (Dec 4, 2026), all with a 384K-token context window. [Company docs: Release notes](https://docs.subq.ai/using-the-api/release-notes); [Company docs: Introducing SubQ Snap](https://subq.ai/introducing-subq-snap)
- The FAQ answers the 12M question directly: "4M tokens, shared between input and output. The 12M-token figure is a research result that's still in development. We will continue to monitor the feasibility of a 12M token context window for our customer's production use cases." [Company docs: FAQ](https://docs.subq.ai/using-the-api/faq)

**Claimed capabilities and benchmarks (company-published unless noted)**
- RULER 128K: SubQ 1M-Preview 95.6% vs Claude Opus 4.6 94.8%; "SubQ Sparse Attention is 52× faster than FlashAttention … while requiring 63% less compute." [Company claim: Introducing SubQ](https://subq.ai/introducing-subq)
- MRCR v2 on the 1M-Preview: "Research result of 83 and a production model, third-party verified score of 65.9," compared with Claude Opus 4.7 (32.2), GPT 5.5 (74) and Gemini 3.1 Pro (26.3) in the company's own table. [Company claim: Introducing SubQ](https://subq.ai/introducing-subq)
- SubQ 1.1 Small: near-perfect needle-in-a-haystack retrieval up to 12M tokens; 64.5× less compute than dense attention and 56× faster than FlashAttention-2 at 1M. [Company claim: Introducing SubQ 1.1 Small](https://subq.ai/subq-1-1-small-technical-report)
- Product page for 1.1 Small: RULER (128K) 99.12%; NIAH 100% at 1M and 2M, 98% at 6M and 12M; GPQA Diamond 85.4, AutomationBench 13%, LiveCodeBench v6 pass@4 89.7. [Company claim: subquadratic.ai/product](https://www.subquadratic.ai/product)
- Attention FLOP reduction vs standard attention: 6.88× at 128K and 62.8× at 1M; prefill speedup 7.2× at 128K, 13.2× at 256K, 23.0× at 512K, 52.2× at 1M. [Company claim: How SSA Makes Long Context Practical](https://subq.ai/how-ssa-makes-long-context-practical)
- Appen's benchmark brief measured 56.2× end-to-end speedup at 1M tokens on an NVIDIA B200 (SSA 381 ms vs FlashAttention-2 21.4 s) and a 62.8× FLOP reduction, averaging 5 timed runs after 3 warmups. [Third-party benchmark: Appen](https://www.appen.com/research/benchmarking-subquadratics-latest-model-ssa-kernel)
- SiliconANGLE reported the company's RULER 128K cost framing: 95% accuracy at $8 for SubQ vs 94% at about $2,600 for Claude Opus, "roughly a 300-fold reduction in cost." [Press: SiliconANGLE](https://siliconangle.com/2026/05/05/subquadratic-launches-29m-bring-12m-token-context-windows-ai/)

**API availability and pricing**
- The API is OpenAI-compatible at `api.subq.ai/v1`; Savant supports Chat Completions and Responses APIs; the FAQ says it works with the OpenAI SDK and in coding agents that accept an OpenAI-compatible provider. [Company docs: FAQ](https://docs.subq.ai/using-the-api/faq)
- Two model families: Snap (`subq-snap-1.2`) returns typed decisions on the Decisions API; Savant (`subq-savant-1.4`, early access) generates text over up to 4M tokens on Chat Completions and Responses. [Company docs: API overview](https://docs.subq.ai/using-the-api)
- Savant pricing: $0.10 per 1M input tokens, $0.01 per 1M cached input, $0.50 per 1M output; "Rates are the same at any prompt length" (no long-context surcharge); reasoning bills as output tokens. [Company docs: Models](https://docs.subq.ai/using-the-api/models)
- Snap pricing: $0.04/1M text input, output free, image input billed at $0.08/1M after Snap 1.3. [Company docs: Release notes](https://docs.subq.ai/using-the-api/release-notes)
- Savant is enabled per organization in early access; until enabled, requests return `403 model_not_allowed` even with a valid key. [Company docs: Models](https://docs.subq.ai/using-the-api/models)
- **Conflicting statements on access:** the December 2 release note says Savant 1.4 is "now in public preview. Any organization can call it with an API key, with no access request," while the Models page (same docs) still says it is early access and requires per-organization enablement/request. The practical answer is to check the Models API with your key. [Company docs: Release notes](https://docs.subq.ai/using-the-api/release-notes); [Company docs: Models](https://docs.subq.ai/using-the-api/models)

### Inferences
- The public evidence supports "content-dependent sparse attention with exact attention over a selected subset, linear in sequence length" as the architectural family, but not the internal router design. Claims that SSA is categorically different from block/token-selection sparse attention (NSA, MoBA, DSA) should be treated as company claims until the mechanism is published.
- Because the model is a dense open-weight model converted to SSA and then continued-pretrained, the long-context capability is plausibly the product of both the SSA kernel and a large long-context training recipe, not attention alone. This matches the company's own statement that the training recipe was a central result.
- The 12M headline and the 4M product window should be kept separate in any harness decision: 4M is documented and billable, 12M is research.

### Gaps
- **Savant 1.0/1.1/1.2/1.3 lineage is not publicly documented.** Only Savant 1.4 appears in current docs; `subq-preview` already served 1.4. I found no public model cards or release posts for Savant 1.0–1.3, and no confirmation of whether those version numbers existed externally. Marked **unknown**.
- **Base model identity** for the SSA conversion is not disclosed. **Unknown.**
- **SSA router internals** (selection algorithm, k budget, block structure, training objective) are not published in the public technical report.
- **Independent model-level verification** of Savant benchmarks: I found none yet; Appen's brief covers the kernel and some benchmarks but was described as commissioned. The Savant claims remain vendor-reported.

---

## Key Question 2: Savant 1.4 — what is publicly documented about 4M context, sparse attention, decoding, tool calling, and usage

### Takeaway
Savant 1.4 (`subq-savant-1.4`) is documented as a 4M-token reasoning model with flat pricing, OpenAI-compatible Chat Completions/Responses endpoints, function calling, structured outputs, files and image input. What is *not* publicly documented is decode-time sparse-selection behavior and any Savant technical report; most public detail is API behavior and vendor benchmarks.

### Cited Findings
- "The long-context model for text generation. It reads up to 4M tokens in one request and reasons before it answers." Context window 4M tokens; features: reasoning, files, images (input only), function calling, structured outputs; endpoints Chat Completions and Responses. [Company docs: Models](https://docs.subq.ai/using-the-api/models)
- Input and output **share** the 4M-token window: "If the input plus max_tokens cannot fit, the API returns 400 context_length_exceeded"; `max_tokens` caps generated tokens including reasoning; the company recommends setting it above 16,000 or omitting it; a request can return 200 with `content` null and `finish_reason: "length"` (billed, nothing visible). [Company docs: Chat Completions API](https://docs.subq.ai/endpoints/chat-completions-api)
- Reasoning is always on at high effort by default; `low`, `high`, `max` effort are allowed; `none` returns 400. Temperature is fixed at 1 (any other value returns 400). [Company docs: Models](https://docs.subq.ai/using-the-api/models)
- Latency and throughput (company): median time to first token 10.28 s at 1M tokens and 45.00 s at 4M; 386 output tokens/s vs Haiku 5.5 248, Sonnet 5.5 151 in the company's chart. [Company claim: Introducing SubQ Savant](https://subq.ai/introducing-subq-savant)
- Efficiency (company): "At 4M tokens, SSA requires 575× fewer FLOPs per attention layer during prefill than dense grouped-query attention," with the gap growing from 23× at 128K to 575× at 4M. [Company claim: Introducing SubQ Savant](https://subq.ai/introducing-subq-savant)
- Benchmarks (company): RULER at 4M (13 tasks) 92.6; AA-LCR avg@3 84.5; LongBench V2 (8K–2M context range) 68; DeepSWE avg@4 66.4; Fin-RATE subset 52.2; GPQA Diamond 92.4. RULER falls from 98.0% at 128K to 92.6% at 4M. [Company claim: SubQ Savant page](https://subq.ai/savant); [Company claim: Introducing SubQ Savant](https://subq.ai/introducing-subq-savant)
- A secondary summary reports RULER 98.0% at 128K, 97.5% at 1M and 92.6% at 4M, and notes "Independent third-party benchmark verification has not yet been published." [Third-party summary: Ashutosh AI](https://ashutoshai.com/ai-compass/2026/12/02/subquadratic-subq-savant-4m-context-model/)
- A press summary reports 66.4% DeepSWE and "81.8% on SWE-Bench Verified variants"; the 81.8 figure does not appear on the official Savant page I retrieved, so treat it as press-reported. [Press: CryptoBriefing](https://cryptobriefing.com/subquadratic-launches-savant-long-context-ai/)
- API usage guidance: use Chat Completions if you build the message list yourself; use Responses for multi-turn work where the server stores history via `previous_response_id` or `conversation`; system prompts are `instructions` and are per turn, not inherited; built-in web search is available only on Responses. [Company docs: Generate text](https://docs.subq.ai/using-the-api/generate-text)
- The Responses API supports server-side conversation history, `instructions`, built-in web search, files by `file_id`, structured outputs and function calling; the Conversations endpoint can create/inspect/delete history. [Company docs: API overview](https://docs.subq.ai/using-the-api)
- No Savant technical report was found. The Savant launch post describes training methods at a high level: graph-based synthetic data generators producing long documents with programmatically verifiable answers, and post-training for retrieval/synthesis across millions of tokens and for recognizing insufficient evidence. [Company docs: Introducing SubQ Savant](https://subq.ai/introducing-subq-savant)

### Inferences
- For a harness, the most important documented constraints are operational: shared input+output budget, reasoning billed as output and always on, fixed temperature, and a 10–45 s TTFT at 1–4M tokens. Any agent loop must budget `max_tokens` for reasoning or it will silently get `content: null`.
- Flat per-token pricing makes huge prompts cheap in dollars but not in latency; the TTFT numbers imply interactive use at 4M is limited and batch/asynchronous use is the natural fit.
- Prefix caching matters economically: cached input is 10× cheaper than uncached ($0.01 vs $0.10 per 1M).

### Gaps
- **Decoding behavior is not publicly documented.** There is no public description of how sparse selection works token-by-token during decode, what the per-token decode cost is at 4M, or how KV cache is managed for SSA. The public numbers are prefill FLOPs and TTFT. Marked **unknown**.
- No public information on **max output tokens**, rate limits (docs reference a rate-limits page but I did not retrieve numbers), or whether caching is automatic or opt-in beyond the pricing fields.
- No independent Savant evaluation found.

---

## Key Question 3: General long-context inference mechanics (NSA, MoBA, DSA, Ring Attention, StreamingLLM, paged KV / prefix caching)

### Takeaway
There are two orthogonal families: **sparse attention** (compute less per token: NSA, MoBA, DSA, SSA) and **memory/serving systems** (Ring Attention for distributed sequence parallelism, StreamingLLM/attention sinks for KV eviction, paged KV + prefix caching for reuse). A harness benefits from all of them, but only prefix caching and context assembly are under the harness's control.

### Cited Findings

**Native Sparse Attention (NSA, DeepSeek)**
- NSA combines three branches per query: compressed coarse-grained tokens, selectively retained fine-grained token blocks, and a sliding window for local context, fused by learned gates; it is natively trainable end-to-end. [Peer-reviewed: arXiv 2502.11089](https://arxiv.org/abs/2502.11089); [ACL Anthology](https://aclanthology.org/2025.acl-long.1126/)
- NSA's selection operates at block granularity and loads each KV block once per GQA group into SRAM, aligning sparsity with GPU memory hierarchy; a 27B model matched or exceeded full attention on general benchmarks and achieved perfect NIAH. [Peer-reviewed summary: National Science Review](https://academic.oup.com/nsr/article/13/9/nwag212/8627038)
- NSA measured up to 9× forward, 6× backward and 11.6× decoding speedup at 64k on H800 GPUs. [Peer-reviewed summary: National Science Review](https://academic.oup.com/nsr/article/13/9/nwag212/8627038)

**Mixture of Block Attention (MoBA, Moonshot)**
- MoBA applies MoE-style top-k gating to KV blocks; the gate is parameter-free, scoring block i by the inner product of the query with the mean-pooled block keys; the query's own block is always selected and causality is preserved. [Peer-reviewed: NeurIPS 2025 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/19eae75beed66321d62272e794a9c2ac-Paper-Conference.pdf); [GitHub: MoonshotAI/MoBA](https://github.com/MoonshotAI/moba)
- MoBA can switch between full and sparse attention and requires continued training to get acceleration; it achieved 6.5× prefill speedup at 1M and scaled to 10M tokens (16× at 10M per Moonshot's post). [Company docs: Moonshot blog](https://platform.moonshot.cn/blog/posts/moba); [GitHub: MoonshotAI/MoBA](https://github.com/MoonshotAI/moba)
- It is deployed to serve Kimi's long-context requests. [GitHub: MoonshotAI/MoBA](https://github.com/MoonshotAI/moba)

**DeepSeek Sparse Attention (DSA)**
- DSA has two parts: a **lightning indexer** that computes a cheap relevance score between each query and every preceding token (few heads, ReLU, learnable head weights, FP8-capable), and **fine-grained token selection** that keeps the top-k index scores (k = 2048 by default) and runs main attention only over those KV entries. [Peer-reviewed-ish: DeepSeek-V3.2-Exp report PDF](https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3.2-Exp/main/DeepSeek_V3_2.pdf)
- DSA was added to DeepSeek-V3.1-Terminus by continued training; DeepSeek reports "significant efficiency improvements in both training and inference, especially in long-context scenarios" with virtually identical quality. [DeepSeek-V3.2-Exp report PDF](https://raw.githubusercontent.com/deepseek-ai/DeepSeek-V3.2-Exp/main/DeepSeek_V3_2.pdf); [GitHub: DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)
- In vLLM, the indexer needs its own K cache separate from the MLA cache, and the top-k kernel produces 2048 indices per query; block size 64 is required. [Third-party: vLLM blog](https://blog.vllm.ai/2025/09/29/deepseek-v3-2.html)
- At long context the indexer scan, not the sparse attention it feeds, becomes the decode bottleneck, which motivated cross-layer indexer reuse work (Multi-layer Indexer / IndexCache). [Third-party paper: arXiv 2611.03768](https://arxiv.org/html/2611.03768)
- DeepSeek V4 uses DSA with topk=512 according to DeepSeek's TopK kernel repository. [Third-party-ish: DeepSeek DeepSelect README](https://github.com/deepseek-ai/DeepSelect)

**Ring Attention**
- Ring Attention computes blockwise attention and feedforward while distributing the sequence across devices in a ring; each device holds a query block and rotates KV blocks, overlapping communication with computation, with exact (not approximate) attention. [Peer-reviewed: arXiv 2310.01889](https://arxiv.org/html/2310.01889); [ICLR 2024 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/1119587863e78451f080da2a768c4935-Paper-Conference.pdf)
- Context length scales linearly with device count; the paper reports training sequences exceeding 100 million tokens on TPUv4-1024 without approximation. [ICLR 2024 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/1119587863e78451f080da2a768c4935-Paper-Conference.pdf)
- PyTorch exposes context parallelism with Ring Attention for SDPA, supporting all-gather and all-to-all KV passing variants. [Third-party docs: PyTorch tutorial](https://docs.pytorch.org/tutorials/unstable/context_parallel.html)
- Causal attention creates load imbalance (early blocks do more work); Striped Attention assigns each device a stripe of the sequence to balance it. [Third-party explainer: Ultralytics](https://www.ultralytics.com/glossary/ring-attention)

**StreamingLLM / attention sinks**
- Models concentrate large attention on the first few tokens as "attention sinks"; when window attention evicts them, output collapses. Keeping just 4 initial tokens plus a sliding window lets Llama-2, MPT, Falcon and Pythia model 4M tokens without fine-tuning, with up to 22.2× speedup vs sliding-window recomputation. [Peer-reviewed: arXiv 2309.17453](https://arxiv.org/abs/2309.17453); [ICLR 2024 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf)
- Position IDs must be assigned relative to the cache, not the original text, when tokens are evicted. [Third-party explainer: Hugging Face blog](https://huggingface.co/blog/tomaarsen/attention-sinks)
- A dedicated learned sink token during pretraining lets a model stream with a single sink; the mechanism is now integrated in Hugging Face Transformers, NVIDIA TensorRT-LLM, and cited in OpenAI's GPT-OSS attention-sink design. [Third-party: MIT Han Lab blog](https://hanlab.mit.edu/blog/streamingllm)

**Paged KV cache and prefix caching**
- vLLM stores KV in fixed-size blocks and implements automatic prefix caching by hashing each block with its parent hash plus block tokens (plus LoRA/multimodal/salt extras); only full blocks are cached, and sha256 is the default hash since v0.11. [Company docs: vLLM prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching)
- SGLang's RadixAttention stores KV in a radix tree keyed by token prefix, reuses the longest matching prefix, evicts LRU leaves, and adds cache-aware scheduling; it is compatible with paged attention and continuous batching. [Peer-reviewed: SGLang NeurIPS 2024 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf); [LMSYS blog](https://www.lmsys.org/blog/2024-01-17-sglang)
- Page size controls reuse granularity: with `page_size = 64`, a 32-token prompt cannot be matched at all and a 65-token prompt caches only the first 64; `page_size = 1` gives maximum prefix reuse at some kernel cost. [Company docs: SGLang attention backend](https://docs.sglang.ai/advanced_features/attention_backend.html)
- SGLang HiCache extends RadixAttention to a three-tier hierarchy (GPU, host, external storage) for long-context and multi-turn workloads. [Company docs: SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_best_practices)
- PagedAttention's main gain is reduced fragmentation and higher concurrency; it does not reduce the theoretical KV payload per token. [Third-party analysis: Chinese infra notes](https://hd9568.github.io/blog/vllm-sglang-infra-interview-questions)

### Inferences
- Sparse attention reduces **compute** but not **KV memory**: caches still grow linearly with context, so paging/eviction/offload remains necessary even with SSA/NSA/DSA.
- DSA's indexer bottleneck is a warning for any "sparse attention makes long context free" assumption: the selection step itself can dominate decode.
- Attention sinks are an eviction heuristic, not a substitute for real long-context ability: they keep generation stable but the model still cannot access evicted tokens.
- Prefix caching is the single highest-leverage serving optimization for agent harnesses because agent prompts are append-only with a large stable prefix.

### Gaps
- No public details on how SubQ SSA's selection behaves during decode or how its KV cache is laid out; the mechanics above are for other architectures.

---

## Key Question 4: What changes for a harness when context is 1M–4M tokens

### Takeaway
At 1M–4M tokens the binding constraints shift from **token budget** to **attention reliability and latency**: you can afford to keep raw artifacts, but you must rank, dedup and order them deliberately; place stable material first for prefix-cache hits; and expect degradation on aggregation/counting tasks long before single-fact retrieval fails.

### Cited Findings
- Long-context models show a U-shaped performance curve: best when relevant information is at the beginning or end, worst in the middle, even for models explicitly built for long context; GPT-3.5-Turbo in the middle scored below its closed-book baseline (56.1%). [Peer-reviewed: Lost in the Middle, TACL 2024](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00638/119630)
- Chroma's context-rot report (18 models incl. GPT-4.1, Claude 4, Gemini 2.5, Qwen3): performance degrades as input grows even on simple tasks; degradation is faster when the needle is semantically dissimilar to the question; a single distractor reduces accuracy and four reduce it further; shuffled haystacks outperformed coherent ones; on LongMemEval, focused ~300-token prompts beat full ~113K-token histories across models. [Vendor report: Chroma](https://research.trychroma.com/context-rot)
- An OpenRouter run on five 1M-context models (Oct 22, 2026): single-fact recall, latest-value tracking and early-rule following stayed at 100% up to ~900K tokens, but counting three failed test runs fell from 67% at ~20K tokens to 40% at ~80K and 27% at ~600K. Dropping old turns to fit a budget cut accuracy at 2M characters from 49/60 to 9/60. Chunked compaction raised it from 49/60 to 54/60 while cutting average prompt from 605K to 112K tokens and cost from $0.224 to $0.041 per request. [Vendor report: OpenRouter](https://openrouter.ai/blog/tutorials/context-rot/)
- Prefix caching reuses KV for identical token prefixes and "won't change model outputs"; it is used by public endpoints and most open-source serving frameworks. [Company docs: vLLM](https://docs.vllm.ai/en/stable/design/prefix_caching)
- SubQ Savant cached input costs $0.01/1M vs $0.10/1M uncached, a 10× difference. [Company docs: Models](https://docs.subq.ai/using-the-api/models)
- Savant's median TTFT is 10.28 s at 1M and 45.00 s at 4M, with 386 output tokens/s. [Company claim: Introducing SubQ Savant](https://subq.ai/introducing-subq-savant)
- Four million tokens at Savant's input price is $0.40 (~$0.04 cached), versus the comparable Sonnet-class price of $2.00/1M input on the company's comparison table ($8.00 for 4M). [Company docs: SubQ Savant page](https://subq.ai/savant) (arithmetic is mine)

### Inferences (harness design)
- **Keep raw** when exactness matters: contracts, source code, stack traces, tool-call logs, and anything the answer must quote or cite verbatim. Sumarization is lossy and the model may need to re-derive details. The SubQ pitch ("without lossy retrieval pipelines") is directionally supported by context-rot findings that focused-but-short contexts can beat full ones only when the focus is correct; raw is safer when you cannot guarantee retrieval precision.
- **Retrieve/compact** when material is redundant, superseded, or low-similarity filler: repeated tool outputs, old file versions, boilerplate. Distractors measurably hurt, so "include everything that looks relevant" is a bad default.
- **Dedup** near-identical documents and repeated log lines; duplicates consume budget and act as distractors.
- **Rank** by query-aware similarity, not just lexical overlap; Chroma found low semantic similarity accelerates degradation.
- **Order for prefix caching**: put the stable prefix (system prompt, tool schemas, repo snapshot, static docs) first, append-only, with volatile content (timestamps, per-turn data) after it. Never reorder the prefix mid-session if you want cache hits. Use deterministic serialization (stable JSON key order) so token sequences match exactly.
- **Order for attention**: put the task/question both before and after the bulk material (query-aware contextualization), and put the most critical evidence near the beginning or end rather than buried in the middle.
- **Latency economics**: at 4M, a single call is a 45 s TTFT; use huge contexts for batch analysis and background agents, not per-keystroke interaction. Reasoning is always on and billed as output, so cap effort (`low`) for simple steps.
- **Budget output**: because input and output share the 4M window and reasoning counts against `max_tokens`, a harness must reserve output budget explicitly or get empty content with `finish_reason: length`.
- **Compaction trade-off**: dropping old turns can be much worse than summarizing them (OpenRouter: 49/60 → 9/60 when dropping; 54/60 with chunked compaction). Prefer structured compaction over eviction.

### Gaps
- No public data on how Savant's retrieval accuracy varies by needle position at 4M (the company reports an aggregate RULER score, not per-position curves).
- No public data on SSA's behavior with many similar distractors at multi-million lengths. **Unknown.**

---

## Key Question 5: How to benchmark a long-context harness honestly

### Takeaway
Use a ladder: synthetic length sweeps (RULER, multi-needle) to find the effective length, realistic task suites (HELMET, LongBench v2, MRCR) for capability, and your own task-specific eval through the actual harness pipeline. Sweep position, length, distractor count and context assembly, and report effective rather than claimed context.

### Cited Findings
- RULER has 13 tasks in 4 categories (retrieval, multi-hop tracing, aggregation, QA) and introduced "effective context length" as the longest length where a model still clears a threshold set by a reference model's short-context performance; many models advertising large windows fall below threshold at a fraction of the advertised length. [GitHub: NVIDIA/RULER](https://github.com/NVIDIA/RULER)
- HELMET covers seven task categories (citation, RAG, reranking, long-document QA, summarization, ICL, synthetic recall), is length-controllable, and uses model-based metrics; at 128K, GPT-4o-mini scores 100 on NIAH but 54.1 on HELMET, and Gemini-1.5-Flash scores 100 on NIAH but 50.7 on HELMET. [Peer-reviewed: HELMET ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/f5332c8273d02729730a9c24dec2135e-Paper-Conference.pdf); [GitHub: HELMET](https://github.com/princeton-nlp/HELMET)
- HELMET's authors note that improved prompting and few-shot demonstrations substantially change measured performance, i.e., benchmark scores are sensitive to harness choices. [Peer-reviewed: HELMET PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/f5332c8273d02729730a9c24dec2135e-Paper-Conference.pdf)
- LongBench v2 has 503 multiple-choice questions across six realistic categories (single-doc QA, multi-doc QA, in-context learning, dialogue, code repo, structured data), contexts 8K–2M words, designed to be hard for human experts with search tools in a short time. [Project page: LongBench v2](https://longbench2.github.io/)
- MRCR (multi-round co-reference resolution) over long multi-turn synthetic conversations is one of the five tasks in the Stanford HELM long-context leaderboard, alongside RULER SQuAD/HotPotQA and ∞Bench En.MC/En.Sum; GPT-4.1 scored MRCR accuracy 0.214 on that leaderboard. [Leaderboard: Stanford CRFM HELM](https://crfm.stanford.edu/helm/long-context/)
- Multi-needle variants exist inside RULER (multi-key, multi-value) and as separate benchmarks (e.g., HELMET's synthetic recall, LongBench v2's multi-document QA); RULER's design explicitly goes beyond single-fact NIAH because NIAH measures only shallow understanding. [GitHub: NVIDIA/RULER](https://github.com/NVIDIA/RULER)
- Chroma's methodology is a good template: hold the question and evidence fixed, vary only surrounding length; cross needle type × haystack topic × haystack structure × 8 lengths × 11 positions; use a judge aligned to human labels. [Vendor report: Chroma](https://research.trychroma.com/context-rot)
- SubQ's own Savant RULER claim is an aggregate at 4M (92.6 over 13 tasks), not a per-task/per-position breakdown; independent verification has not been published. [Company claim: SubQ Savant](https://subq.ai/savant); [Third-party summary: Ashutosh AI](https://ashutoshai.com/ai-compass/2026/12/02/subquadratic-subq-savant-4m-context-model/)

### Inferences (a practical benchmark plan)
- **Layer 1 – length sweep:** RULER at {8K, 32K, 128K, 512K, 1M, 2M, 4M} to find the effective length where each task category falls below a short-context baseline.
- **Layer 2 – multi-needle/aggregation:** several needles with different values, plus counting and "which version is latest" tasks, since counting/aggregation degrades far earlier than single-fact recall.
- **Layer 3 – realistic suites:** HELMET and LongBench v2 at the lengths you actually serve; MRCR if the workload is multi-turn agent history.
- **Layer 4 – task-specific:** run your own eval through the real harness assembly (same chunking, ranking, dedup, ordering), and ablate one component at a time. Compare "focused context" vs "full context" for the same questions to measure whether retrieval or reasoning is the bottleneck.
- **Report effective context, cost, and latency**, not just accuracy: TTFT, tokens sent, cache hit rate, and dollars per task.
- **Sweep positions and distractors**; a single aggregate score hides the U-curve and distractor sensitivity.
- **Repeat and use exact-match plus model-graded metrics**; model-graded scores are sensitive to prompt format.
- **Beware benchmark contamination and vendor-reported numbers**; prefer held-out/private data for decisions.

### Gaps
- No standard benchmark yet measures **harness-level** long-context behavior (assembly + caching + tool loop) rather than raw model capability; the plan above is an inference, not an established standard.
- Public per-position or per-task data for Savant at 4M is not available.
