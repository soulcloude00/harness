# Harness project notes

## Commands

- `cargo fmt --all`
- `cargo test --workspace --all-targets`
- `cargo clippy --workspace --all-targets -- -D warnings`
- CLI smoke: `cargo run -p harness-cli -- init /tmp/arh-demo --mode benchmark`, then `doctor`, `step`, and `report` on the same path.
- Agent smoke (offline): `cargo run -p harness-cli -- -p --endpoint demo --approve auto "survey the repo"`; swarm: `... swarm --endpoint demo -t a -t b --headless`.
- Interactive UI: `cargo run -p harness-cli` (no subcommand); offline: `... -- --endpoint demo`. Headless: `... -- -p "task"`.
- The user-facing surface is `arh` + `/commands` + `arh -p`. New features go in as slash commands (`tui/app.rs::command`), not new top-level subcommands; existing subcommands are hidden (`#[command(hide = true)]`).
- Tests must not read or write the developer's `~/.config/arh` (set UI fields explicitly in fixtures).
- Harness search smoke: `... evolve --store /tmp/s --suite examples/suites/coding.jsonl --iterations 1` (needs a real model).
- TUI eyeball: `cargo run -p harness-tui --example demo` (`-- --snapshot [campaign]` prints one frame).
- App snapshot with data: `cargo run -p harness-app -- --snap /tmp/h.png --scene campaign --size 1440x900`.
- Native UI: `cargo run -p harness-app`
- Headless UI snapshot (debug builds): `cargo run -p harness-app -- --snap /tmp/harness.png --scene default --size 1440x900`

## Architecture

- `harness-core`: measurement-first experiment engine, persistent ledger, metric parsing, source ingestion, reporting, memory, and RSI/meta-controller heuristics. Also hosts the model-facing foundation: capability profiles, cache-aware context planning/compaction, the generation protocol (autoregressive/block-diffusion/infill) and cost accounting.
- `harness-cli` (`arh`): operational CLI for init/doctor/step/run/report/ingest/prompt, plus the agent commands ask/chat/exec/swarm/watch/replay/tools.
- `harness-tui`: ratatui dashboard components ported from flokr (MIT, see `THIRD_PARTY_NOTICES.md`). It must not depend on `harness-core`; the CLI maps core events into its plain data model.
- `harness-app` (`research-harness`): native Rune UI. Keep all filesystem, shell, network, and experiment work in `worker.rs` background threads; never do blocking I/O in `view.rs` or `poll`.
- Rune is pinned to an exact `dev` revision in the root `Cargo.toml`; the `[patch.crates-io]` git revisions must remain the same revision.
- The harness is data: `HarnessConfig` (`harness_config.rs`) owns prompt, tools, compaction, meter, self-managed context, bootstrap, and decomposition. Front ends call `AgentArgs::prepare`; never hand-assemble tools/prompts.
- Harness plugins (`custom_tools`, `hooks`) are scripts run through `PluginRuntime` in the sandbox; they are the only way `/improve` adds code, so distributed binaries never need a compiler.
- `examples/suites/gen_hard.py` regenerates `hard.jsonl` and verifies every task fails at start and passes with its reference solution; run it after editing tasks.
- `arh evolve`: the evaluator writes scores; the proposer may only write `proposals/*.json` (`ProposalsOnly`). Keep it that way.
- Every proposed tool call must be answered by a `ToolResult` carrying its call id (rejections included); OpenAI/Anthropic reject requests otherwise.
- New endpoints are a row in `endpoint_presets()`; front ends go through `EndpointSpec`, never construct provider clients directly.
- The evaluator contract is intentionally immutable. Only paths listed in `editable_files` may be mutated by research agents.
