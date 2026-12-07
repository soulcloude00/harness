# Diffusion language models (dLLMs): inference mechanics and what an agent/inference harness must do differently

Scope note: this is a harness-implementer's survey, not a diffusion-math survey. It distinguishes
peer-reviewed / primary-source facts from vendor claims, and flags where nothing reliable is public.
As of late 2026 the field has moved from "can masked diffusion match an 8B AR model?" to
"block-diffusion models are served in vLLM and SGLang" — but the harness-facing API surface is still
immature and highly model-specific.

---

## 1. Model families and their inference interfaces

### Takeaway
There are four practically distinct families a harness must handle: (a) full-sequence masked
diffusion (LLaDA, Dream), (b) commercial black-box diffusion APIs (Mercury, Gemini Diffusion),
(c) block / semi-autoregressive diffusion (BD3-LM, SDAR, LLaDA2.0, DiffusionGemma), and
(d) continuous or score-based discrete diffusion of historical interest (Diffusion-LM, SEDD).
They differ in *whether the generation length must be fixed up front*, *whether a KV cache is
usable*, and *whether editing/insertion is a native action*.

### Cited Findings
- **LLaDA** (Nie et al., NeurIPS 2025) is an 8B masked-diffusion LM trained from scratch on 2.3T
  tokens with fully bidirectional attention and a low-confidence remasking sampler; it is
  competitive with LLaMA3 8B on in-context learning and has a 126,464-token vocabulary. Official
  inference code is `ML-GSAI/LLaDA` (mirrored at `typesafe-ai/LLaDA`). Variants released later:
  LLaDA 1.5 (VRPO preference optimisation), LLaDA-MoE-7B-A1B, LLaDA2.0-mini (16B) and
  LLaDA2.0-flash (100B, block diffusion), and iLLaDA-8B (2026-06). —
  [LLaDA repo](https://github.com/typesafe-ai/LLaDA);
  [LLaDA paper (NeurIPS)](https://proceedings.neurips.cc/paper_files/paper/2025/file/48b383b24230e0e6e649d9c98dae4d8c-Paper-Conference.pdf)
- **LLaDA generation API is parameterised, not single-knob**: the reference call is
  `generate(..., steps=128, gen_length=128, block_length=64, temperature=0., cfg_scale=0.,
  remasking='low_confidence', enable_cache=True, cache_reloading_step=8)`. So the harness's
  diffusion config must carry *steps*, *gen_length*, *block_length*, *remasking policy*,
  *classifier-free-guidance scale*, and *cache refresh interval* as first-class fields. —
  [dKV-Cache repo README](https://github.com/horseee/dKV-Cache)
- **EOS handling is a policy, not a token.** LLaDA's own eval harness exposes `logits_eos_inf` and
  `confidence_eos_eot_inf` flags, and the authors note the instruct model "tends to generate
  excessive |EOS| tokens" because of EOS padding in SFT data; block-diffusion sampling mitigates
  this (GSM8K 69.4 → 78.6, Math 31.9 → 42.2) while *decreasing* accuracy on other benchmarks. Also
  notable: for likelihood-style (MMLU/HellaSwag) tasks LLaDA is run with `block_length = 3`, i.e.
  near-autoregressive, because diffusion likelihoods are only ELBO bounds. —
  [LLaDA EVAL.md](https://github.com/ML-GSAI/LLaDA/blob/main/EVAL.md)
- **Dream 7B** (HKUNLP + Huawei Noah's Ark) is a 7B dLM initialised from Qwen2.5-7B AR weights and
  trained on 580B tokens with "context-adaptive token-level noise rescheduling"; it advertises
  arbitrary-order generation, infilling, and tunable quality/speed. Later: Dream-Coder (code) and
  DreamOn (variable-length infilling). Open weights (Apache-2.0) at `Dream-org/Dream-v0-*-7B`. —
  [Dream blog](http://hkunlp.github.io/blog/2025/dream);
  [Dream 7B arXiv](https://arxiv.org/html/2508.15487)
- **DreamOn adds explicit length-control tokens** `<|expand|>` and `<|delete|>` so a mask span can
  grow or shrink during infilling instead of requiring the target length up front. This is the
  single most harness-relevant architectural change for an "edit a span" tool. —
  [Dream-Coder blog](https://hkunlp.github.io/blog/2025/dream-coder)
- **Mercury** (Inception Labs) is commercial and closed-weight. The Mercury technical report says
  the models are Transformer-based and diffusion-trained, with 1,109 tok/s (Coder Mini) and
  737 tok/s (Coder Small) on H100 measured by Artificial Analysis; by 2026 Inception ships
  Mercury 3 with a claimed 1M-token context, tool calling and structured outputs at 1,068 tok/s.
  These throughput and quality figures are **vendor-reported**. Inception's own report discloses
  little about the denoiser, block size, or sampler. —
  [Mercury arXiv:2506.17298](https://arxiv.org/abs/2506.17298);
  [Inception models page](https://www.inceptionlabs.ai/models)
- **Gemini Diffusion** (Google DeepMind, announced 2025-05-20) was an experimental waitlist-only
  demo, not a product. Google reports 1,479 tok/s sampling with 0.84 s overhead and benchmark
  parity with Gemini 2.0 Flash-Lite on code (HumanEval 89.6 vs 90.2) but *worse* on knowledge and
  hard reasoning (GPQA Diamond 40.4 vs 56.5; BBEX 15.0 vs 21.0; Global MMLU-Lite 69.1 vs 79.0).
  The successor **DiffusionGemma** (2026-06) is a 26B MoE (25.2B total / 3.8B active) released
  under Apache-2.0 with open weights. —
  [Gemini Diffusion page](https://deepmind.google/models/gemini-diffusion/);
  [DiffusionGemma announcement](https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/)
- **Diffusion-LM** and **SEDD** are the academic lineage. Diffusion-LM does continuous diffusion
  over token embeddings (worst perplexity of the family). SEDD (ICML 2024 best paper) learns
  "concrete scores" (probability ratios) with a score-entropy loss and matches GPT-2 likelihoods;
  it explicitly supports *controllable infilling* (MAUVE 0.942 with infill prompting vs 0.955 for
  nucleus GPT-2). SEDD's relevance today is conceptual: it establishes that arbitrary-position
  conditioning is native, not bolted on. —
  [SEDD (ICML)](https://proceedings.mlr.press/v235/lou24a.html);
  [SEDD repo](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion)
- **BD3-LM** (ICLR 2025) is the canonical block-diffusion formulation: an autoregressive
  factorisation over blocks with discrete diffusion inside each block. This is what makes
  *arbitrary-length generation* and *KV caching* possible at all. —
  [BD3-LM (ICLR)](https://proceedings.iclr.cc/paper_files/paper/2025/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf)
- **SDAR** (ACL 2026 Findings) converts an existing AR model (Qwen3, 1.7B–30B) into a block
  diffusion model with ~50B additional tokens; evaluation uses `block_length = 4`,
  `denoising_steps = 4`, greedy. Reported 2–4× faster inference than AR. LLaDA2.0 (MoE 16B/100B) and
  DiffusionGemma are also block-diffusion. —
  [SDAR (ACL)](https://aclanthology.org/2026.findings-acl.1110);
  [SDAR repo](https://github.com/JetAstra/SDAR)

### Inferences
- A harness cannot have one "diffusion decoding" code path. Minimum viable set:
  `full-sequence masked`, `block/semi-AR`, `infill/edit`. LLaDA-8B and Dream are the first;
  LLaDA2.0/SDAR/DiffusionGemma are the second; DreamOn/LLaDA2.1+ are the third.
- Fixed generation length is the default and is a real API constraint, not a detail. Any harness
  tool that produces text must either pre-size the canvas or use a model with expand/delete actions.
- Block size is a *deployment-time quality/efficiency variable*, not a constant: SDAR uses 4,
  SGLang defaults to 32 for LLaDA2, DreamReasoner reports that fixed large blocks cause
  "performance collapse" without curriculum training. Expose it.

### Gaps
- No public description of Mercury's or Gemini Diffusion's sampler, block size, mask schedule, or
  number of denoising steps. Any harness claims about them are inference from behaviour.
- No published, independently reproduced head-to-head of Mercury 3 vs AR models with speculative
  decoding on identical hardware. Vendor tok/s numbers are not comparable across setups.

---

## 2. Decoding algorithms: denoising, confidence unmasking, remasking, parallel decoding

### Takeaway
All practical dLLM decoding is a loop of *predict → score → commit a subset → optionally remask or
edit*. The knobs that matter to a harness are: how many positions are committed per step
(fixed vs confidence-thresholded), which positions are chosen (confidence, entropy, attention,
random), whether committed tokens can be *un*-committed (remasking / token-to-token editing), and
whether the canvas is split into blocks.

### Cited Findings
- The basic loop (from LLaDA-family implementations): keep the prompt fixed, initialise the
  generation region with mask tokens, run the full sequence through bidirectional attention,
  predict replacements for masked positions, and commit a scheduled number of positions by
  confidence rank. In the zero-temperature configuration decoding proceeds block by block. The
  LM head is the expensive part: LLaDA-8B projects a 4,096-dim hidden state over a 126,464-token
  vocabulary for every scored position, which is why "gather only unresolved positions" is the
  standard optimisation. —
  [Memory-efficient LM-head for LLaDA](https://lucaschow.ca/projects/llada-cuda-fused-kernel)
- **Parallel decoding degrades quality because conditional independence is violated.** Fast-dLLM
  identifies this as the root cause and proposes *confidence-aware parallel decoding*: unmask only
  tokens whose confidence exceeds a global threshold (default 0.9) instead of a fixed count.
  LLaDA's own authors observed dLLMs "perform best when generating tokens one at a time". The
  accompanying theorem is explicitly noted by the authors as assuming an idealised model. —
  [Fast-dLLM arXiv](https://arxiv.org/html/2505.22618);
  [Fast-dLLM project page](https://nvlabs.github.io/Fast-dLLM)
- **Remasking variants**: `low_confidence` (LLaDA default), random, entropy-based. dKV-Cache's
  LLaDA script exposes `remasking='low_confidence'` alongside `temperature`, `cfg_scale`,
  `block_length`, `steps`. Remasking means the harness must be able to represent a *non-monotonic*
  token state: a position can go `mask → token → mask → token`.
- **Token-to-token (T2T) editing** is now a first-class decode phase in LLaDA2.1: after
  mask-to-token filling, visible tokens are re-scored and overwritten when a new candidate exceeds
  an edit threshold. SGLang exposes this as the `JointThreshold` algorithm with separate
  `threshold` (M2T), `edit_threshold` (T2T, 0.0 = full editing), `max_post_edit_steps`, and a
  2-gram repetition penalty. LLaDA2.2 extends the action set to keep/substitute/delete/insert. —
  [Self-generated error training for T2T](https://arxiv.org/html/2606.17175);
  [SGLang dLLM docs](https://docs.sglang.io/docs/supported-models/diffusion_language_models)
- **Constrained decoding is possible but limited**: DINGO does dynamic programming over the
  intersection of the model distribution and a *regular-language* constraint, handling parallel
  token prediction where classic constrained decoding fails. It cannot enforce context-free
  grammars (so not arbitrary programming languages) and is evaluated with JSON schema + symbolic
  math. Alternative: S³ ("self-adaptive schema scaffolding") initialises the output canvas with a
  schema template full of masks and lets the dLLM fill it, with selective remasking. These are
  complementary: S³ for structure, DINGO for hard guarantees. —
  [DINGO (NeurIPS)](https://proceedings.neurips.cc/paper_files/paper/2025/file/eb17a2030d1bd4a1bd29531bcd626705-Paper-Conference.pdf);
  [S³ paper](https://arxiv.org/html/2507.04504v2)
- **Intra-block parallelism is task-dependent.** A 2026 experimental analysis finds code
  generation "heavily penalizes intra-block parallelism" (performance scales near-linearly toward
  1 token per step), math is more tolerant, and translation peaks at 1/2 before dropping. This is
  a strong argument for exposing a per-task parallelism ratio rather than a global threshold. —
  [Diffusion LMs: An Experimental Analysis](https://arxiv.org/html/2606.19475v2)
- **Classifier-free guidance** (`cfg_scale`) is used in LLaDA generation, inherited from the
  diffusion-for-images playbook, and is another decode-time knob with no AR analogue.

### Inferences
- The harness's decode config should be a struct, not a temperature: `{block_len, steps,
  commit_policy: Confidence(threshold) | Fixed(n) | Entropy, remask_policy: None | LowConfidence |
  Random, edit_policy: None | T2T(threshold, max_steps) | InsertDelete, cfg_scale, temperature,
  seed}`.
- Because committing is irreversible by default, *tool-call spans should be decoded
  conservatively* (low parallelism / high threshold) even when the surrounding prose is decoded
  aggressively. One bad committed token in a JSON tool call is a hard failure, while one bad
  adjective is not.
- Reproducibility: with confidence-thresholded parallel decoding, the number of forward passes
  depends on the content, so "same seed → same steps" does not hold. The harness must log the
  per-step commit trace to make runs replayable.

### Gaps
- No standard, cross-model definition of "confidence". It is the softmax probability of the
  argmax token at a masked position in LLaDA/Dream, but is not calibrated across models, and
  nothing establishes that a 0.9 threshold means the same thing for two dLLMs.
- No published comparison of remasking policies at equal NFE on agentic tasks.

---

## 3. KV caching for bidirectional diffusion decoding

### Takeaway
Exact KV caching is impossible within a denoising window because every position's keys and values
change as masks are replaced, and attention is bidirectional. Everything deployed is therefore an
*approximate* cache with an explicit staleness budget. Block diffusion is the one case where the
cache is exact across blocks. The harness implication: caching must be a quality knob with a
refresh interval, and correctness must be measured, not assumed.

### Cited Findings
- **Why it's hard**: "the bidirectional nature of attention in Diffusion LLMs precludes a fully
  equivalent KV Cache" (Fast-dLLM). The dLLM efficiency survey states the same: token
  representations are refined across denoising steps so cached states cannot be naively reused. —
  [Fast-dLLM (ICLR)](https://proceedings.iclr.cc/paper_files/paper/2026/file/5d8d4e6061c3ba96c240b7fa1ae3471d-Paper-Conference.pdf);
  [Efficient dLLM Survey](https://aclanthology.org/2026.findings-emnlp.1074.pdf)
- **Fast-dLLM** uses block-wise generation with a `PrefixCache` (clean prefix blocks) and a
  `DualCache` (prefix *and* masked suffix). After each block it recomputes. Reported: up to 27.6×
  throughput with minimal accuracy loss; on the concrete GSM8K 8-shot/1024-token A100
  batch-size-1 configuration, 0.7 tok/s → 19.3 tok/s (266 s → 12 s per sample) with accuracy
  77.3 → 76.0. For GSM8K 5-shot/256: 8.1×, 79.3 → 78.5. HumanEval 3.7–4.0× with slight accuracy
  *gain*. These are single-machine, single-batch numbers. —
  [Fast-dLLM arXiv](https://arxiv.org/html/2505.22618)
- **dKV-Cache** (NeurIPS 2025) delays caching: a token's K/V is written after it is decoded rather
  than at every step. Two variants: `Decode` (near-lossless, even improves long-sequence results)
  and `Greedy` (aggressive, shorter cache lifetime, quadratic-time speedups but measurable
  degradation). Reported 2–10× overall. The authors note acceleration is *not* significant at
  batch size 1 and can even be slower there, which is important for a single-user agent harness. —
  [dKV-Cache (NeurIPS)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/db0ee27cb50dd9087b133f6e7d28a90e-Abstract-Conference.html);
  [dKV-Cache repo](https://github.com/horseee/dKV-Cache)
- **Other cache families** (each a different staleness heuristic): `dLLM-Cache` (long-interval
  prompt caching + adaptive response caching verified by a "V-verify" on values, also skipping
  attention and FFN projections; claims ~9.1× FLOPs reduction), `d²Cache` (dual adaptive,
  1.9–4.8×), `Sparse-dLLM` (attention-saliency eviction), `Elastic-Cache` (attention-aware drift
  test on the most-attended token + depth-aware recompute-from-layer policy; reports up to
  ~45–53× on LLaDA-1.5 in its own table). All are training-free approximations. The numbers are
  not comparable across papers because baselines, batch size, and thresholds differ. —
  [dLLM-Cache](https://arxiv.org/html/2506.06295v3);
  [d²Cache (ICLR)](https://proceedings.iclr.cc/paper_files/paper/2026/file/de4f2e3b8263aff39f0dd7571a8dc4b1-Paper-Conference.pdf);
  [Elastic-Cache (ICLR)](https://proceedings.iclr.cc/paper_files/paper/2026/file/3afaa2102fb8ea44cbadc13e45bba718-Paper-Conference.pdf)
- **Block diffusion gives an exact cache across blocks**: BD3-LM "improves inference efficiency
  with KV caching and parallel token sampling" because previous blocks are clean and fixed. The
  cache problem only remains *inside* the active block. —
  [BD3-LM (ICLR)](https://proceedings.iclr.cc/paper_files/paper/2025/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf)
- **Prompt/prefix caching is exact and always safe**: the prompt is clean, fixed context; only the
  generation region is noisy. SGLang added a radix cache for dLLM prefill, and DiffusionGemma in
  vLLM distinguishes causal (encoder) attention from bidirectional (denoise) attention per
  request. This is the highest-value, lowest-risk cache for an agent harness with long system
  prompts. —
  [SGLang dLLM roadmap](https://github.com/sgl-project/sglang/issues/14199);
  [vLLM DiffusionGemma blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma)

### Inferences
- Treat the cache as a `(scope, refresh_interval)` pair: `scope ∈ {prompt, prefix_block,
  full_dual}`, `refresh ∈ {every step, every k steps, adaptive}`. Default for agent workloads:
  exact prompt/prefix cache, conservative in-block refresh.
- Because the error is a staleness error, it compounds with long generations and long contexts.
  A harness should re-enable exact recomputation for verification-sensitive spans (tool calls,
  diffs, final answers) rather than globally.
- Do not benchmark a dLLM harness at batch size 1 with an aggressive cache and conclude it is
  fast; dKV-Cache's own authors report batch-1 regressions.

### Gaps
- There is no formal bound on the output error introduced by approximate KV caching, and no
  standard benchmark that isolates cache-induced error from sampling error. "≈0 accuracy loss"
  claims are empirical and benchmark-specific.
- No published measurement of cache effects on *tool-call validity* or JSON schema adherence.

---

## 4. Infilling, editing, "diffusion of thought", iterative refinement, self-correction

### Takeaway
Infilling and editing are the dLLM capabilities that an agent harness should exploit, because
they map directly onto "fix this span" instead of "regenerate this file". The blockers are length
control (most dLLMs need the target length up front) and validation (an edit may be semantically
plausible but wrong). Length-aware variants (DreamOn's expand/delete, LLaDA2.x insertion/deletion)
are the ones worth building an edit tool on.

### Cited Findings
- **Mask-span infill is native**: SEDD demonstrates infilling prompting with near-nucleus quality
  (MAUVE 0.942 vs 0.955), because bidirectional attention conditions on both prefix and suffix.
  Dream advertises "infilling capabilities" as a headline inference-flexibility feature. A 2026
  EMNLP paper notes DLMs "naturally fit infilling" but are "sensitive to the length of the span",
  which must be fixed before generation. —
  [SEDD](https://proceedings.mlr.press/v235/lou24a.html);
  [Dream 7B](https://arxiv.org/html/2508.15487);
  [Predict, Don't Iterate (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1053)
- **Variable-length editing exists**: DreamOn uses `<|expand|>`/`<|delete|>`; LLaDA2.2 supports
  keep/substitute/delete/insert; LED (Levenshtein Editing for DLMs) trains insertion/deletion on
  top of replacement-only editing via LCS alignment and multi-stage self-generated errors. On
  LLaDA2.1-Mini Base (16B), LED raises a 12-benchmark average from 54.86 to 57.10 under
  confidence-guided decoding (tokens per forward 6.14 → 7.05), and from 27.52 to 47.19 under
  confidence-free decoding. —
  [Dream-Coder](https://hkunlp.github.io/blog/2025/dream-coder);
  [LED](https://arxiv.org/html/2611.23750v1)
- **Self-correction is trainable, not free**: ProSeCo trains the model to undo corruptions that
  arise from its own unmasking predictions, yielding 2–3× faster sampling at equal quality on
  LLaDA-8B SFT. The paper's own figure shows baseline block-AR samples collapsing by the third
  block while ProSeCo recovers. Separately, "Speculative Correction" argues block-AR diffusion
  forces DLMs "to operate against their architectural nature" and proposes draft-then-refine with
  bidirectional revision. —
  [ProSeCo](https://arxiv.org/html/2602.11590v2);
  [Speculative Correction](https://arxiv.org/html/2608.02625)
- **"Diffusion of Thought" (DoT)** integrates diffusion with chain-of-thought by noising only the
  rationale span while anchoring the problem context, with multi-pass `[s; r1; r2]` refinement.
  This is the conceptual ancestor of later "think in blocks then revise" schemes. —
  [DoT (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/be30024e7fa2c29cac7a6dafcbb8571f-Paper-Conference.pdf)
- **Code edit prediction is a real use case**: "Diff Diffusion" models edit paths from an original
  snippet to a revised one with same/delete/insert/replace/fill-mask actions, and argues that for
  IDE-style editing, locality + incrementality + parallel multi-position edits beat regenerating
  the sequence. Its own comparison table lists LLaDA2.1, LLaDA2.2, DreamOn, Edit Flows and DID as
  edit-capable dLLMs, and marks only Diff Diffusion as "production grade". —
  [Diff Diffusion](https://arxiv.org/html/2610.17831)

### Inferences
- The natural harness primitive is `edit_span(path, range, instruction, max_len_delta)` mapping to
  a mask-span re-denoise, *not* `write_file`. It should return a structured diff plus confidence,
  and the harness should re-run validation (compile, tests, linter) afterwards.
- Because most dLLMs cannot change length, the harness should either (a) reserve a padded span and
  trim, (b) use an expand/delete-capable model, or (c) do a two-pass: infill at fixed length then
  a separate delete/insert pass.
- "Iterative refinement" is only trustworthy when there is an external verifier. A dLLM's
  self-confidence is not evidence of correctness (the same model both proposes and accepts the
  edit), so the harness should treat the edit as a *proposal*, not a commit.

### Gaps
- No public benchmark of dLLM span-editing inside a real agent loop (edit → test → retry) with
  cost accounting.
- Variable-length editing is supported by very few checkpoints and no two implement the same
  action set, so a harness abstraction is necessarily a lowest-common-denominator or a
  per-model adapter.

---

## 5. Agentic constraints: tool calls, structured output, long reasoning, reasoning RL

### Takeaway
Tool calls are discrete, sequential, and schema-validated; masked diffusion is parallel,
continuous-ish, and confidence-driven. That mismatch is empirically real, not theoretical: the one
systematic agentic study of dLLMs finds malformed JSON and retry loops as characteristic failures,
while finding dLLMs useful in *non-causal auxiliary roles* (memory summarisation, tool selection).
Reasoning RL for dLLMs works but is harder than for AR models because exact per-token likelihood
is unavailable.

### Cited Findings
- **dLLMs as agent backbones are currently weak.** DiffuAgent (2026) evaluates dLLMs on embodied
  (AgentBoard) and tool-calling (BFCL) tasks and reports: "Efficiency ≠ Agentic Effectiveness";
  dLLMs "fail to maintain symbolic precision (e.g., strict JSON schemas) under diffusion noise"
  and exhibit "repeated attempts (retry loops)" in embodied settings. In memory-augmented agent
  tables, LLaDA-8B as a memory module reaches AlfWorld success 67.2 vs Qwen-8B 54.5 with memory
  and 36.6 without. The authors' conclusion is that dLLMs remain effective in non-causal
  auxiliary roles but "require causal and logically grounded mechanisms to function as full agent
  backbones". —
  [DiffuAgent paper](https://arxiv.org/html/2601.12979v1);
  [DiffuAgent site](https://coldmist-lu.github.io/DiffuAgent)
- **Structured output is being attacked from two directions**: hard constrained decoding
  (DINGO, regular languages only) and schema scaffolding (S³, initialise the canvas with a mask
  template derived from the schema). Mercury 2.5/3 advertise "schema-aligned JSON" and parallel
  tool calls, but as vendor claims with no published mechanism. —
  [DINGO](https://proceedings.neurips.cc/paper_files/paper/2025/file/eb17a2030d1bd4a1bd29531bcd626705-Paper-Conference.pdf);
  [S³](https://arxiv.org/html/2507.04504v2);
  [Mercury 2.5](https://www.inceptionlabs.ai/blog/introducing-mercury-2-5)
- **Serving stacks treat tool calling as prompt-format + parsing, not as diffusion-aware
  grammar.** A vLLM/MLX diffusion-lane PR states the design explicitly: tool calling "is
  prompt-driven plus output parsing — it doesn't need grammar-constrained decoding", gating on
  whether the tokenizer's chat template has a matching tool parser; `structured_outputs` still
  returned 400 on that lane. In other words, the harness, not the sampler, is responsible for
  schema validity today. —
  [omlx PR #1837](https://github.com/jundot/omlx/pull/1837)
- **Serving-layer reality (2026)**: vLLM's `DiffusionConfig` exposes `canvas_length` and
  `max_denoising_steps` and "reuses the speculative-decoding data path (draft token ids, scheduled
  spec decode tokens) with overloaded semantics for block-based generation"; DiffusionGemma is
  the first natively supported dLLM. SGLang supports LLaDA2.0, SDAR and DiffusionGemma with
  `--dllm-algorithm LowConfidence|JointThreshold`, FDFO scheduling (requests leave the batch when
  their block resolves), and block-granular streaming (one 32-token block at a time, not one
  token). Both facts matter to a harness: streaming is chunky and the scheduler is not
  request-uniform. —
  [vLLM DiffusionConfig docs](https://docs.vllm.ai/en/latest/api/vllm/config/diffusion/);
  [SGLang dLLM docs](https://docs.sglang.io/docs/supported-models/diffusion_language_models)
- **Reasoning RL works.** d1 combines masked SFT with `diffu-GRPO` (a critic-free policy-gradient
  method with a masked-prompt likelihood estimator). d1-LLaDA improves LLaDA-8B-Instruct from
  78.2 → 82.1 GSM8K, 36.2 → 40.2 MATH500, 20.7 → 42.2 Countdown, 11.7 → 22.1 Sudoku. The paper
  notes left-to-right decoding in blocks ("semi-autoregressive") performs slightly better in
  practice than fully arbitrary order. A 2026 survey table lists ~15 follow-ups (wd1, BGPO, DMPO,
  AGRPO, ESPO, IGPO, DiFFPO, d2, LLaDA 1.5, DCoLT), with best reported GSM8K up to 88.1 and
  HumanEval up to 59.1 (DCoLT). —
  [d1 (NeurIPS)](https://proceedings.neurips.cc/paper_files/paper/2025/file/52190a0362148d179f1cbd9080956872-Paper-Conference.pdf);
  [d1 repo](https://github.com/dllm-reasoning/d1);
  [RL-driven diffusion survey](https://arxiv.org/html/2610.21539v1)
- **Test-time search is the other reasoning route.** DiffuReason (ICML 2026) casts denoising as an
  MDP over "thought blocks" and runs MCTS (select/expand/simulate/revise) with a PRM+ORM, block
  length 64, on LLaDA-8B and WeDLM-8B. Note: there is an unrelated 2026 paper also named
  DiffuReason in sequential recommendation; the name is ambiguous. —
  [DiffuReason (ICML poster)](https://icml.cc/virtual/2026/poster/64457)
- **Long reasoning is where full-sequence diffusion struggles**: DreamReasoner-8B reports that
  "full-sequence diffusion struggles to maintain global coherence over long contexts,
  particularly for chain-of-thought reasoning", and that fixed large blocks cause collapse
  without a block-size curriculum. SDAR claims the first diffusion model capable of long
  chain-of-thought generation. —
  [DreamReasoner](https://arxiv.org/html/2606.19257);
  [SDAR](https://arxiv.org/html/2510.06303)

### Inferences
- For tool use, constrain the *commit boundary*: require all positions of the tool-call span to be
  resolved (and ideally schema-checked) before the harness executes anything. Treat a partially
  denoised tool call as never having happened.
- Prefer dLLMs in the agent's "fast, non-causal" slots (summarise memory, select among tools,
  draft a plan, propose an edit) and AR models for the "commit an action" slot if the deployment
  allows a mixture. This is exactly the division DiffuAgent's evidence supports.
- Reasoning RL for a dLLM harness matters because it changes *decode-time* behaviour, not just
  quality: RL-tuned models can be run with fewer denoising steps at equal accuracy (DiFFPO
  explicitly trains the sampler threshold jointly).

### Gaps
- No public, reproducible evaluation of a *multi-turn* dLLM agent with tool results fed back into
  the canvas. DiffuAgent is the closest and it is a single 2026 paper.
- Whether constrained decoding (DINGO-style) composes with block diffusion + KV caching at
  production speed is unestablished.

---

## 6. What a harness should abstract

### Takeaway
A dLLM-capable harness needs a *generation interface* that is a superset of the AR one: it must
describe a canvas, a commit schedule, an edit policy, and a cache policy; it must report
confidence rather than logprobs; and it must account for compute in forward passes, not tokens.
Everything below is a design inference from Sections 1–5, not a claim from a single source.

### Cited Findings (the facts the design rests on)
- LLaDA's reference generator takes `steps, gen_length, block_length, temperature, cfg_scale,
  remasking, enable_cache, cache_reloading_step` as separate arguments. —
  [dKV-Cache repo](https://github.com/horseee/dKV-Cache)
- The mask token id is model-specific but is a *config field*: iLLaDA "can directly reuse the
  existing LLaDA inference code" by setting `mask_id=5`. EOS suppression is likewise a flag
  (`logits_eos_inf`, `confidence_eos_eot_inf`). —
  [LLaDA repo](https://github.com/ML-GSAI/LLaDA);
  [LLaDA EVAL.md](https://github.com/ML-GSAI/LLaDA/blob/main/EVAL.md)
- dLLMs give ELBO likelihood bounds, not exact sequence likelihoods; d1's whole contribution
  includes a "efficient log probability estimation designed for masked dLLMs". SEDD perplexities
  are reported as upper bounds (`≤`). A harness must therefore not treat a dLLM's logprob as
  comparable to an AR model's. —
  [d1 repo](https://github.com/dllm-reasoning/d1);
  [SEDD](https://proceedings.mlr.press/v235/lou24a.html)
- Useful efficiency metrics are already `tokens per forward` (TPF) and NFE, not just tok/s:
  d3LLM reports TPF ≈ 9.9 for d3LLM-LLaDA and 4.9 for d3LLM-Dream; SDAR reports theoretical
  >5× / wall-clock 2.3× on H200; the DiffusionGemma vLLM post reports 1,288 tok/s on H200 at
  batch 1. —
  [d3LLM repo](https://github.com/hao-ai-lab/d3LLM);
  [SDAR](https://aclanthology.org/2026.findings-acl.1110);
  [vLLM DiffusionGemma](https://vllm.ai/blog/2026-06-10-diffusion-gemma)
- Streaming from a dLLM server is block-granular, not token-granular. —
  [SGLang dLLM docs](https://docs.sglang.io/docs/supported-models/diffusion_language_models)

### Inferences (concrete API shape)
1. **Capability descriptor per model**, negotiated at load time:
   `supports_blocks`, `supports_infill`, `supports_length_change`, `supports_editing`,
   `supports_constrained_decoding`, `mask_token_id`, `eos_policy`, `max_canvas`, `default_block`.
2. **One generation request type covering three modes**:
   `Mode::Autoregressive`, `Mode::BlockDiffusion { block, steps, threshold }`,
   `Mode::Infill { span, target_len, length_policy: Fixed | ExpandDelete }`, plus an optional
   `edit: EditPolicy`. AR is the degenerate case (`block = 1`, or `block = canvas` with `steps =
   canvas`).
3. **Commit trace as a first-class output**: for each step, which positions were committed,
   remasked, or edited, with confidence. This is the dLLM analogue of a token logprob stream and
   is the only way to debug a bad tool call.
4. **Confidence, explicitly labelled non-logprob**: return per-position confidence plus a
   `likelihood_kind: ElboBound` marker. If the harness needs a real logprob (e.g., for a grader or
   a reward model), it must either score in near-AR mode (LLaDA uses `block_length = 3` for
   likelihood tasks) or use a separate AR scorer.
5. **Compute accounting in NFE**: log `forward_passes`, `tokens_committed`, `tokens_remasked`,
   `tokens_edited`, `effective_tpf`, and `cache_refresh_count` per request. Wall-clock tok/s alone
   hides the fact that a "fast" dLLM can spend 8× the FLOPs per token.
6. **Stop criteria as a policy object**: `max_steps`, `max_nfe`, `confidence_floor`,
   `eos_policy: Suppress | Allow | ConfidenceGated`, `block_budget`. Do not rely on an EOS token.
7. **Cache policy**: exact prompt/prefix cache always; in-block cache with explicit
   `refresh_interval`; a `verify_span` flag that disables approximation for spans that will be
   executed (tool calls, patches).
8. **Tokenizer/mask handling in the adapter, not the core**: `mask_id`, `eos_id`, `eot_id`,
   `expand_id`, `delete_id` are per-model config, and the harness must round-trip a canvas that
   contains masks (i.e., it cannot assume every token id is a real token).
9. **Tool-call barrier**: the tool dispatcher only sees spans that are fully committed and
   schema-valid; otherwise it gets a `PendingDenoise` result. If the model supports constrained
   decoding, apply it to the tool-call span only.
10. **Edit tool as re-denoise**: `edit_span` masks a range and re-runs the denoiser with the
    surrounding file as fixed context, returning a diff + confidence, and never auto-committing
    without an external verifier.

### Gaps
- There is no standard schema for dLLM generation parameters across vendors; the struct above is a
  union of LLaDA's, SGLang's, and vLLM's current surfaces and will need per-model adapters.
- No harness in the wild exposes commit traces to users yet, so there is no usability evidence.

---

## 7. Practical benchmarks: which dLLMs are usable in 2026, throughput, failure modes

### Takeaway
Usable-in-production dLLMs in 2026 are: closed Mercury 3 (API) and open-weight block-diffusion
models (LLaDA2.0 mini/flash, SDAR, DiffusionGemma, Dream/LLaDA for research). Diffusion's
advantage is *low-latency, low-batch* generation; its disadvantage is high-batch throughput and
weaker agentic precision. The "10× faster" headline is a best case, and the honest number for a
plain LLaDA/Dream stack is closer to 13–28 tok/s.

### Cited Findings
- **The gap between naive and accelerated stacks is large.** On H100, GSM8K-CoT: Qwen2.5-7B 57.3
  tok/s, LLaDA 27.9, Fast-dLLM-LLaDA 114.3, dParallel 172.2, d3LLM-LLaDA 288.9; Dream 13.4,
  Fast-dLLM-Dream 77.3, Fast-dLLM-v2 150.0. A separate blog notes open dLLMs "often trail
  similarly sized AR models in accuracy" and reach "only about 20 tokens per second" in common
  stacks. —
  [d3LLM / AUP blog](https://haoailab.com/blogs/text-diffusion);
  [d3LLM repo](https://github.com/hao-ai-lab/d3LLM)
- **Serving-layer throughput (2026)**: vLLM reports DiffusionGemma FP8 at 1,288 tok/s on H200 and
  1,008 on H100 at batch 1 (~6× and ~5× an AR baseline). LMSYS reports LLaDA2.0-flash-CAP at
  935 tok/s vs gpt-oss-120B at 263 tok/s on a "quicksort in 10 languages" task with SGLang TP8 on
  8×H20; and 500 tok/s vs 383 (unaccelerated LLaDA2.0-flash) and 258/237 (AR baselines) at small
  batch with a 0.95 threshold. The quicksort task is explicitly chosen as one "particularly
  well-suited to diffusion LLMs", so it is not a neutral benchmark. —
  [vLLM DiffusionGemma](https://vllm.ai/blog/2026-06-10-diffusion-gemma);
  [LMSYS LLaDA2.0 post](https://www.lmsys.org/blog/2025-12-19-diffusion-llm)
- **Where diffusion wins and loses structurally**: DeepMind's own framing is faster inference,
  bidirectional attention, self-correction, adaptive computation and fast in-place editing, versus
  "lower throughput for large batches". The reason is that parallel decoding trades memory
  bandwidth for compute, which helps at low batch size and hurts when batching already saturates
  the GPU. Diffusion also has a real edge for *long, highly parallel* outputs (multi-language code,
  structured files) and for *editing*, where AR must re-emit the whole context. For agentic
  workloads, Mercury's pitch is that "agents wait on the model at every step, so small delays
  compound". —
  [Text Diffusion talk, DeepMind](https://ai.engineer/talks/r305-aQTaU0-text-diffusion);
  [Mercury 3 blog](https://www.inceptionlabs.ai/blog/introducing-mercury-3)
- **Quality positioning**: Gemini Diffusion was roughly Gemini 2.0 Flash-Lite on code and worse
  on knowledge/reasoning. Mercury is positioned by Inception as comparable to
  speed-optimised frontier models (GPT-6 Luna, Claude Haiku 5.5) rather than to frontier
  thinking models. Open block-diffusion models (SDAR-8B, LLaDA2.0, DreamReasoner-8B) are in the
  8B-class AR range on math/code, with DreamReasoner reporting LiveCodeBench pass@1 51.3 vs
  SDAR-30B-A3B-Sci 29.0. These are self-reported. —
  [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/);
  [Inception models](https://www.inceptionlabs.ai/models);
  [DreamReasoner](https://arxiv.org/html/2606.19257)
- **Known failure modes** (each sourced in earlier sections): excessive `|EOS|` generation
  (LLaDA); quality collapse from naive parallel decoding (Fast-dLLM, ProSeCo); fixed-length
  generation blocking natural infilling (DreamOn); retry loops and malformed JSON in agentic
  settings (DiffuAgent); performance collapse at large fixed block sizes for long CoT
  (DreamReasoner); accuracy degradation in aggressive caching (dKV-Cache Greedy); no exact
  sequence likelihood (SEDD, d1).

### Inferences
- For a *latency-sensitive single-user* harness (coding assistant, voice, interactive agent),
  block-diffusion dLLMs are already competitive and sometimes better. For a *throughput-bound
  batch* workload, AR + speculative decoding remains the right default.
- A harness should pick per-task decoding: high parallelism with a high confidence threshold for
  prose and long code files; near-sequential (low threshold crossing, small block) for JSON tool
  calls and final numeric answers. The evidence that code generation "heavily penalizes
  intra-block parallelism" while translation tolerates it is the strongest support for
  per-task profiles.

### Gaps
- No independent, apples-to-apples benchmark of Mercury 3 vs AR frontier models; all public
  Mercury numbers are vendor-reported.
- No published latency/quality curve comparing dLLMs to AR + speculative decoding on agentic
  tool-calling workloads, which is the decision a harness implementer actually faces.
- Public information on Gemini Diffusion's successor (DiffusionGemma) is a model card and a
  serving blog; its reasoning quality under long tool-use loops is not characterised.
