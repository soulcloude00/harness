#![forbid(unsafe_code)]

mod glyphs;
mod state;
mod view;
mod worker;

use rune::{AppSpec, Key, KeyEvent, Tx, Waker};
use state::AppState;

fn setup(s: &mut AppState, waker: Waker) {
    s.waker = Some(waker);
    worker::start_discovery(s);
}

fn poll(s: &mut AppState, t: f64, _: &mut Tx) -> bool {
    let changed = worker::drain_events(s);
    // Animate the spinner only while something is running, and only when its frame changes.
    let frame = glyphs::frame_index(t);
    let animate = (s.busy() || s.auto_loop) && frame != s.spin_frame;
    s.spin_frame = frame;
    changed || animate
}

fn on_key(s: &mut AppState, ev: &KeyEvent, _: &mut Tx) -> bool {
    match &ev.key {
        Key::Command('r') => {
            if s.auto_loop {
                s.auto_loop = false;
            } else if s.selected_root.is_some() {
                s.auto_loop = true;
                worker::step_campaign(s);
            }
            true
        }
        Key::Command('n') => {
            s.composer_open = !s.composer_open;
            true
        }
        Key::Command('d') => {
            worker::doctor_campaign(s);
            true
        }
        Key::Enter if ev.mods.cmd => {
            worker::step_campaign(s);
            true
        }
        _ => false,
    }
}

/// Snapshot scene: a ledger with every status the UI distinguishes, plus a running job.
fn sample_campaign(s: &mut AppState) {
    use harness_core::{CampaignLedger, ExperimentRecord, ExperimentStatus, default_config};
    use std::path::PathBuf;
    let root = PathBuf::from("/tmp/arh-demo");
    let config = default_config(
        harness_core::ResearchMode::Benchmark,
        root.clone(),
        "Tokenizer speedups",
    );
    let mut ledger = CampaignLedger::new(config);
    let rows = [
        (
            ExperimentStatus::Keep,
            Some(15.14),
            "Establish the untouched baseline",
        ),
        (
            ExperimentStatus::Keep,
            Some(15.62),
            "Cache merge ranks in a flat table",
        ),
        (
            ExperimentStatus::Discard,
            Some(15.40),
            "Unroll the pair-merge loop",
        ),
        (ExperimentStatus::Crash, None, "Switch to SIMD byte classes"),
        (
            ExperimentStatus::Keep,
            Some(16.31),
            "Reuse the scratch buffer across calls",
        ),
        (
            ExperimentStatus::WaitingForHuman,
            None,
            "Agent prompt written; waiting for edits",
        ),
        (
            ExperimentStatus::Running,
            None,
            "Batch pre-tokenization by script",
        ),
    ];
    for (index, (status, metric, hypothesis)) in rows.into_iter().enumerate() {
        ledger.experiments.push(ExperimentRecord {
            id: format!("exp-{index}"),
            iteration: index + 1,
            created_at: 0,
            finished_at: None,
            is_baseline: index == 0,
            hypothesis: hypothesis.into(),
            mutation_summary: String::new(),
            status,
            metric_value: metric,
            memory_mb: Some(8.0),
            metrics: Default::default(),
            duration_secs: metric.map(|_| 2.0),
            commit_before: None,
            commit_after: None,
            artifact_dir: root.join(format!("artifacts/exp-{index}")),
            prompt_file: root.join("prompt.md"),
            log_file: root.join("run.log"),
            decision_reason: format!("{} decision", status.label()),
            log_tail: String::new(),
            tags: Vec::new(),
        });
    }
    s.campaigns = vec![root.clone()];
    s.selected_root = Some(root);
    s.ledger = Some(ledger);
    s.select_latest_experiment();
    s.composer_open = false;
    s.auto_loop = true;
    s.busy_jobs = 1;
    s.spin_frame = 2;
}

fn main() {
    #[cfg(target_os = "macos")]
    rune::prewarm_gpu();
    rune::run(AppSpec::<AppState> {
        scenes: &[("default", |_| {}), ("campaign", sample_campaign)],
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        min_size: Some((1120.0, 700.0)),
        ..AppSpec::new(
            "Autoresearch Harness",
            (1440.0, 900.0),
            AppState::default,
            view::view,
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    #[test]
    fn shell_renders_and_exposes_primary_controls() {
        let mut rt = Runtime::new(
            AppState::default(),
            view::view,
            (1440.0, 900.0),
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("start-loop").is_some());
        assert!(rt.find("composer").is_some());
        assert!(rt.find("sidebar").is_some());
        assert!(rt.find("inspector").is_some());

        let (x, y) = rt.find("toggle-composer").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.composer_open);
        assert!(rt.find("composer").is_none());
    }
}
