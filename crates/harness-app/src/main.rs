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
        Key::Command('r') if s.active() || s.auto_loop => worker::toggle_loop(s),
        Key::Command('n') => s.toggle_composer(),
        Key::Command('d') if s.active() => worker::doctor_campaign(s),
        Key::Command('i') if s.active() => s.toggle_inspector(),
        Key::Enter if ev.mods.cmd && s.active() => worker::step_campaign(s),
        Key::Enter if ev.mods.cmd && s.composer_open && !s.browser_open => {
            worker::create_campaign(s)
        }
        Key::Escape if s.browser_open => s.toggle_browser(),
        Key::Escape if s.activity_open => s.activity_open = false,
        Key::Escape if s.composer_open && s.ledger.is_some() => s.toggle_composer(),
        _ => return false,
    }
    true
}

/// Snapshot scene: a ledger with every status the UI distinguishes, plus a running job.
fn sample_campaign(s: &mut AppState) {
    use harness_core::{CampaignLedger, ExperimentRecord, ExperimentStatus, default_config};
    use std::path::PathBuf;
    let root = PathBuf::from("~/research-campaigns/tokenizer-speedups");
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
            "Precompute common token boundaries",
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
            decision_reason: match status {
                ExperimentStatus::Keep if index == 0 => "Recorded the baseline.",
                ExperimentStatus::Keep => "Improved the score without increasing peak memory.",
                ExperimentStatus::Discard => "The score fell below the previous best.",
                ExperimentStatus::Crash => "The process exited before reporting a score.",
                ExperimentStatus::Running => {
                    "Evaluating the new tokenizer against the same benchmark."
                }
                _ => "Waiting for edits to the proposed implementation.",
            }
            .into(),
            log_tail: String::new(),
            tags: Vec::new(),
        });
    }
    s.campaigns = vec![
        root.clone(),
        PathBuf::from("~/research-campaigns/context-recall"),
        PathBuf::from("~/research-campaigns/attention-budget"),
    ];
    s.show_ledger(root, ledger);
    s.push_activity("Experiment 7 started. Running the benchmark.");
    s.auto_loop = true;
    s.busy_jobs = 1;
    s.spin_frame = 2;
}

fn main() {
    #[cfg(target_os = "macos")]
    rune::prewarm_gpu();
    let snapshot = cfg!(debug_assertions) && std::env::args_os().any(|a| a == "--snap");
    rune::run(AppSpec::<AppState> {
        scenes: &[("default", |_| {}), ("campaign", sample_campaign)],
        setup: if snapshot { None } else { Some(setup) },
        poll: Some(poll),
        on_key: Some(on_key),
        min_size: Some((820.0, 560.0)),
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

    fn click(rt: &mut Runtime<AppState>, key: &str) {
        let (x, y) = rt.find(key).unwrap_or_else(|| panic!("missing {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1. / 60.);
    }

    #[test]
    fn setup_has_only_actions_that_apply_and_validates_inline() {
        let mut rt = Runtime::new(
            AppState::default(),
            view::view,
            (1120., 720.),
            Env::new(true, 1.),
        );
        rt.state.workspace_input = rune::TextEdit::new("");
        rt.frame(0.);
        assert!(rt.find("composer").is_some());
        assert!(rt.find("start-loop").is_none());
        assert!(rt.find("inspector").is_none());
        click(&mut rt, "create-campaign");
        assert!(rt.state.form_error.is_some());
        assert!(!rt.state.busy());
    }

    #[test]
    fn compact_and_wide_windows_keep_navigation_and_detail_accessible() {
        for width in [820., 1120., 1440.] {
            let mut s = AppState::default();
            sample_campaign(&mut s);
            let mut rt = Runtime::new(s, view::view, (width, 900.), Env::new(width > 900., 1.));
            rt.frame(0.);
            assert_eq!(rt.find("sidebar").is_some(), width >= 1240.);
            assert_eq!(rt.find("campaign-picker").is_some(), width < 1240.);
            click(&mut rt, "start-loop");
            assert!(!rt.state.auto_loop);
            click(&mut rt, "toggle-inspector");
            assert!(!rt.state.inspector_open);
            click(&mut rt, "experiment/exp-4");
            assert!(rt.state.inspector_open);
            assert_eq!(rt.state.selected_experiment.as_deref(), Some("exp-4"));
            // Simulate a completion through Rune so it rebuilds disabled controls.
            rt.update(|s, _| s.busy_jobs = 0);
            rt.frame(0.1);
            click(&mut rt, "toggle-composer");
            assert!(rt.state.composer_open);
            click(&mut rt, "toggle-composer");
            assert!(rt.state.active());
        }
    }
}
