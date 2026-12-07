# Harness project notes

## Commands

- `cargo fmt --all`
- `cargo test --workspace --all-targets`
- `cargo clippy --workspace --all-targets -- -D warnings`
- CLI smoke: `cargo run -p harness-cli -- init /tmp/arh-demo --mode benchmark`, then `doctor`, `step`, and `report` on the same path.
- Native UI: `cargo run -p harness-app`
- Headless UI snapshot (debug builds): `cargo run -p harness-app -- --snap /tmp/harness.png --scene default --size 1440x900`

## Architecture

- `harness-core`: measurement-first experiment engine, persistent ledger, metric parsing, source ingestion, reporting, memory, and RSI/meta-controller heuristics. Also hosts the model-facing foundation: capability profiles, cache-aware context planning/compaction, the generation protocol (autoregressive/block-diffusion/infill) and cost accounting.
- `harness-cli` (`arh`): operational CLI for init/doctor/step/run/report/ingest/prompt.
- `harness-app` (`research-harness`): native Rune UI. Keep all filesystem, shell, network, and experiment work in `worker.rs` background threads; never do blocking I/O in `view.rs` or `poll`.
- Rune is pinned to an exact `dev` revision in the root `Cargo.toml`; the `[patch.crates-io]` git revisions must remain the same revision.
- The evaluator contract is intentionally immutable. Only paths listed in `editable_files` may be mutated by research agents.
