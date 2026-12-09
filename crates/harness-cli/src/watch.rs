//! `arh watch`: a live campaign dashboard (metric graph, best-so-far, experiment table), with
//! optional background iterations so you can watch the research loop work.

use std::io::IsTerminal;
use std::path::Path;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use harness_core::{CampaignLedger, CampaignStore, ExperimentStatus, MetricDirection, run_many};
use harness_tui::{CampaignView, DashboardState, ExperimentRow, View};

use crate::agent_cli::{absolutize, clip};

enum Update {
    Ledger(Box<CampaignLedger>),
    Note(String),
}

pub fn watch(path: &Path, iterations: usize) -> Result<(), String> {
    let root = absolutize(path);
    let store = CampaignStore::open(root.clone())?;
    let ledger = store.load()?;
    if !std::io::stdout().is_terminal() {
        return Err("watch needs a terminal; use `arh report` for text output".into());
    }
    let (tx, rx) = channel::<Update>();

    // Poll the ledger so changes from other processes (`arh run`, the app) show up too.
    {
        let tx = tx.clone();
        let root = root.clone();
        std::thread::spawn(move || {
            let Ok(store) = CampaignStore::open(root) else {
                return;
            };
            loop {
                std::thread::sleep(Duration::from_millis(750));
                match store.load() {
                    Ok(ledger) => {
                        if tx.send(Update::Ledger(Box::new(ledger))).is_err() {
                            return;
                        }
                    }
                    Err(error) => {
                        let _ = tx.send(Update::Note(format!("reload failed: {error}")));
                    }
                }
            }
        });
    }
    if iterations > 0 {
        let tx = tx.clone();
        let root = root.clone();
        std::thread::spawn(move || {
            let result = CampaignStore::open(root).and_then(|store| {
                run_many(&store, iterations, |record| {
                    let _ = tx.send(Update::Note(format!(
                        "iteration {} → {} ({})",
                        record.iteration,
                        record.status.label(),
                        record.metric_text()
                    )));
                })
            });
            let note = match result {
                Ok(records) => format!("background run finished: {} record(s)", records.len()),
                Err(error) => format!("background run stopped: {error}"),
            };
            let _ = tx.send(Update::Note(note));
        });
    }
    drop(tx);

    let mut state = DashboardState::new(
        format!("campaign · {}", ledger.config.name),
        root.display().to_string(),
    );
    state.view = View::Campaign;
    state.campaign = Some(campaign_view(&ledger, Vec::new()));
    state.status_line = if iterations > 0 {
        format!("running {iterations} iteration(s) in the background · q quit")
    } else {
        "watching ledger · q quit".into()
    };
    let started = Instant::now();
    let mut notes: Vec<String> = Vec::new();
    harness_tui::run(
        &mut state,
        |state| drain(state, &rx, &mut notes, started),
        |_, _| {},
    )
    .map_err(|e| format!("dashboard: {e}"))
}

fn drain(
    state: &mut DashboardState,
    rx: &Receiver<Update>,
    notes: &mut Vec<String>,
    started: Instant,
) -> bool {
    let mut latest = None;
    while let Ok(update) = rx.try_recv() {
        match update {
            Update::Ledger(ledger) => latest = Some(ledger),
            Update::Note(note) => {
                // Small terminals hide the notes panel; the footer always shows the latest.
                state.status_line = note.clone();
                notes.push(format!("{:>4}s {note}", started.elapsed().as_secs()));
                if notes.len() > 50 {
                    notes.remove(0);
                }
            }
        }
    }
    if let Some(ledger) = latest {
        state.campaign = Some(campaign_view(&ledger, notes.clone()));
    } else if let Some(campaign) = state.campaign.as_mut() {
        campaign.notes = notes.clone();
    }
    true
}

/// Map a ledger onto the dashboard's campaign model.
pub fn campaign_view(ledger: &CampaignLedger, notes: Vec<String>) -> CampaignView {
    let best = ledger.best_metric();
    let best_id = ledger
        .experiments
        .iter()
        .filter(|record| record.status == ExperimentStatus::Keep)
        .find(|record| record.metric_value.is_some() && record.metric_value == best)
        .map(|record| record.id.clone());
    CampaignView {
        name: ledger.config.name.clone(),
        mode: ledger.config.mode.label().to_string(),
        metric_name: ledger.config.metric.name.clone(),
        direction_lower_is_better: ledger.config.metric.direction == MetricDirection::Minimize,
        experiments: ledger
            .experiments
            .iter()
            .map(|record| ExperimentRow {
                iteration: record.iteration,
                status: status_name(record.status).to_string(),
                metric: record.metric_value,
                hypothesis: clip(&record.hypothesis, 120),
                reason: clip(&record.decision_reason, 120),
                is_best: best_id.as_deref() == Some(record.id.as_str()),
            })
            .collect(),
        notes,
    }
}

fn status_name(status: ExperimentStatus) -> &'static str {
    match status {
        ExperimentStatus::Planned => "planned",
        ExperimentStatus::Running => "running",
        ExperimentStatus::Keep => "keep",
        ExperimentStatus::Discard => "discard",
        ExperimentStatus::Crash => "crash",
        ExperimentStatus::Timeout => "timeout",
        ExperimentStatus::Blocked => "blocked",
        ExperimentStatus::WaitingForHuman => "waiting",
    }
}
