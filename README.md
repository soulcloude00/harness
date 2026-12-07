# Research Harness (`arh`)

A measurement-first research harness with a model-agnostic agent layer: one loop that can drive
ordinary autoregressive models, diffusion language models, and very-long-context models such as
SubQ Savant 1.4 (4M-token window).

- `harness-core`: experiment engine, ledger, metrics, memory/RSI, plus the model-facing
  foundation (capability profiles, cache-aware context planning, generation protocol, session
  log, tools/sandbox, provider adapters, cost accounting, benchmarks).
- `harness-cli` (`arh`): the command-line interface.
- `harness-app` (`research-harness`): the native desktop UI.

## Requirements

Rust 1.88+ (`cargo`). Optional: `git` (campaign mutation tracking), `python3` (starter
campaign evaluators), `curl` (HTTP transports and source ingestion), `pdftotext` (PDF ingestion).

## Quick start

From the repository root:

```bash
# Run the CLI without installing anything:
cargo run -p harness-cli -- --help

# Or install the `arh` binary into ~/.cargo/bin:
cargo install --path crates/harness-cli
arh --help
```

Open the desktop UI with:

```bash
cargo run -p harness-app
```

## Talk to a model

`arh chat` is an interactive REPL with streaming output, a sandboxed shell tool (asks before each
command), and resumable sessions. `arh ask` is the one-shot form.

```bash
export OPENCODE_API_KEY=...            # OpenCode Console / Zen free models
arh chat --endpoint opencode --model subq-savant-1.4-free

# Keyless free-tier relay (no API key; subject to OpenCode's free usage limits):
arh chat --endpoint opencode-free --model <free-model-id>

# Any OpenAI-compatible server, keyless (llama.cpp, Ollama, LM Studio, vLLM):
arh chat --base-url http://localhost:8080/v1 --keyless --model <model-id>

# Override one preset field instead:
arh ask --endpoint opencode-free --model <free-model-id> --base-url https://opencode.ai/zen/v1 "hi"

# One-shot:
arh ask --endpoint opencode --model subq-savant-1.4-free "explain this error: ..."

# SubQ's own endpoint:
export SUBQ_API_KEY=...
arh chat --endpoint subq --model subq-savant-1.4 --profile subq-savant-1.4

# Persist and resume a chat:
arh chat --endpoint opencode --model subq-savant-1.4-free --session .chat.jsonl
```

Useful discovery commands:

```bash
arh models          # capability profiles: window, modes, caching, pricing
arh endpoints       # endpoint presets, base URLs, and the env var each reads
```

`chat` requires `--model`; `REPL` is not an argument (the REPL is what `chat` opens).

## Research campaigns

```bash
arh init /tmp/demo --mode benchmark      # create a campaign workspace
arh doctor /tmp/demo                    # validate config and workspace
arh step /tmp/demo                      # one experiment iteration
arh run /tmp/demo --iterations 5         # several iterations
arh report /tmp/demo                    # markdown report
arh ingest /tmp/demo https://example.com/paper.pdf
arh prompt /tmp/demo                    # prompt for the next agent iteration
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
- `reports/Best LLM harness methods.md` - the research synthesis behind the design.
- `AGENTS.md` - contributor notes for agents working in this repository.
