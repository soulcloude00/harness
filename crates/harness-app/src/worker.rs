use std::path::PathBuf;
use std::sync::mpsc::Sender;
use std::thread;

use harness_core::{
    CampaignStore, ExperimentStatus, MetricDirection, default_config, discover_campaigns,
    ingest_text, markdown_report, read_source, run_next, source_brief, validate_config,
};
use rune::Waker;

use crate::state::{AppState, UiEvent, expand_home};

fn send(tx: &Sender<UiEvent>, waker: &Option<Waker>, event: UiEvent) {
    let _ = tx.send(event);
    if let Some(wake) = waker {
        wake();
    }
}

fn spawn_job(s: &mut AppState, job: impl FnOnce(Sender<UiEvent>, Option<Waker>) + Send + 'static) {
    s.busy_jobs += 1;
    let tx = s.event_tx.clone();
    let waker = s.waker.clone();
    thread::spawn(move || job(tx, waker));
}

pub fn start_discovery(s: &mut AppState) {
    spawn_job(s, |tx, waker| {
        let mut roots = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            roots.extend(discover_campaigns(cwd, 3));
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            roots.extend(discover_campaigns(home.join("research-campaigns"), 3));
            roots.extend(discover_campaigns(home.join("dev"), 3));
        }
        roots.sort();
        roots.dedup();
        send(&tx, &waker, UiEvent::Discovery(roots));
    });
}

pub fn load_campaign(s: &mut AppState, root: PathBuf) {
    spawn_job(s, move |tx, waker| {
        let result = CampaignStore::open(root.clone()).and_then(|store| store.load());
        send(&tx, &waker, UiEvent::Loaded { root, result });
    });
}

pub fn create_campaign(s: &mut AppState) {
    let root = expand_home(s.workspace_input.text.trim());
    let fallback = root
        .file_name()
        .and_then(|x| x.to_str())
        .unwrap_or("Research Campaign")
        .replace('-', " ");
    let name = if s.campaign_name_input.text.trim().is_empty() {
        fallback
    } else {
        s.campaign_name_input.text.trim().to_string()
    };
    let mode = s.mode();
    let mut config = default_config(mode, root.clone(), name);
    if !s.run_command_input.text.trim().is_empty() {
        config.run_command = s.run_command_input.text.trim().to_string();
    }
    let agent = s.agent_command_input.text.trim();
    config.agent_command = (!agent.is_empty()).then(|| agent.to_string());
    let metric_name = s.metric_input.text.trim();
    if !metric_name.is_empty() && metric_name != config.metric.name {
        config.metric.regex = default_metric_regex(metric_name);
        config.metric.name = metric_name.to_string();
    }
    config.metric.direction = match mode {
        harness_core::ResearchMode::Training => MetricDirection::Minimize,
        _ => MetricDirection::Maximize,
    };

    spawn_job(s, move |tx, waker| {
        let result = CampaignStore::init(config).and_then(|store| store.load());
        send(&tx, &waker, UiEvent::Created { root, result });
    });
}

pub fn step_campaign(s: &mut AppState) {
    let Some(root) = s.selected_root.clone() else {
        s.push_activity("Select or create a campaign first.");
        return;
    };
    spawn_job(s, move |tx, waker| {
        let result = (|| {
            let store = CampaignStore::open(root.clone())?;
            let mut ledger = store.load()?;
            let record = run_next(&store, &mut ledger)?;
            let ledger = store.load().unwrap_or(ledger);
            Ok((record, ledger))
        })();
        send(
            &tx,
            &waker,
            UiEvent::StepFinished {
                root,
                result: Box::new(result),
            },
        );
    });
}

pub fn doctor_campaign(s: &mut AppState) {
    let Some(root) = s.selected_root.clone() else {
        s.push_activity("Select or create a campaign first.");
        return;
    };
    spawn_job(s, move |tx, waker| {
        let diagnostics = CampaignStore::open(root.clone())
            .and_then(|store| store.load())
            .map(|ledger| validate_config(&ledger.config));
        send(&tx, &waker, UiEvent::DoctorFinished { root, diagnostics });
    });
}

pub fn write_report(s: &mut AppState) {
    let Some(root) = s.selected_root.clone() else {
        s.push_activity("Select or create a campaign first.");
        return;
    };
    spawn_job(s, move |tx, waker| {
        let result = (|| {
            let store = CampaignStore::open(root.clone())?;
            let ledger = store.load()?;
            let output = store.harness_dir().join("report.md");
            std::fs::write(&output, markdown_report(&ledger))
                .map_err(|e| format!("write {}: {e}", output.display()))?;
            Ok(output)
        })();
        send(&tx, &waker, UiEvent::ReportFinished { result });
    });
}

pub fn ingest_source(s: &mut AppState) {
    let Some(root) = s.selected_root.clone() else {
        s.push_activity("Select or create a campaign before ingesting sources.");
        return;
    };
    let raw = s.source_input.text.trim().to_string();
    if raw.is_empty() {
        s.push_activity("Enter a paper path or URL before ingesting.");
        return;
    }
    let source = if raw.starts_with("http://") || raw.starts_with("https://") {
        raw
    } else {
        expand_home(&raw).to_string_lossy().to_string()
    };
    spawn_job(s, move |tx, waker| {
        let result = (|| {
            let store = CampaignStore::open(root.clone())?;
            let mut ledger = store.load()?;
            let (text, title) = read_source(&source)?;
            let record = ingest_text(&store, &mut ledger, title, &source, &text)?;
            let brief = source_brief(&record, &text);
            store.write_text(format!("sources/{}-brief.md", record.id), &brief)?;
            store.save(&ledger)?;
            Ok((format!("{} ({} bytes)", record.title, record.bytes), ledger))
        })();
        send(
            &tx,
            &waker,
            UiEvent::IngestFinished {
                root,
                result: Box::new(result),
            },
        );
    });
}

pub fn drain_events(s: &mut AppState) -> bool {
    let events: Vec<UiEvent> = s.event_rx.try_iter().collect();
    let mut changed = false;
    for event in events {
        changed |= apply_event(s, event);
    }
    if s.auto_loop && !s.busy() && s.selected_root.is_some() {
        step_campaign(s);
        changed = true;
    }
    changed
}

fn apply_event(s: &mut AppState, event: UiEvent) -> bool {
    match event {
        UiEvent::Discovery(roots) => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            let count = roots.len();
            s.campaigns = roots;
            if s.selected_root.is_none() {
                s.selected_root = s.campaigns.first().cloned();
                if let Some(root) = s.selected_root.clone() {
                    load_campaign(s, root);
                }
            }
            s.push_activity(format!("Discovered {count} campaign workspace(s)."));
            true
        }
        UiEvent::Loaded { root, result } => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            match result {
                Ok(ledger) => {
                    s.selected_root = Some(root.clone());
                    s.ledger = Some(ledger);
                    s.select_latest_experiment();
                    s.push_activity(format!("Loaded {}.", root.display()));
                }
                Err(error) => {
                    s.push_activity(format!("Could not load {}: {error}", root.display()))
                }
            }
            true
        }
        UiEvent::Created { root, result } => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            match result {
                Ok(ledger) => {
                    if !s.campaigns.contains(&root) {
                        s.campaigns.push(root.clone());
                        s.campaigns.sort();
                    }
                    s.selected_root = Some(root.clone());
                    s.ledger = Some(ledger);
                    s.selected_experiment = None;
                    s.composer_open = false;
                    s.push_activity(format!("Campaign initialized at {}.", root.display()));
                }
                Err(error) => s.push_activity(format!("Campaign initialization failed: {error}")),
            }
            true
        }
        UiEvent::StepFinished { root, result } => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            match *result {
                Ok((record, ledger)) => {
                    if s.selected_root.as_ref() == Some(&root) {
                        s.ledger = Some(ledger);
                        s.selected_experiment = Some(record.id.clone());
                    }
                    s.push_activity(format!(
                        "Iteration {} finished as {} — {} ({})",
                        record.iteration,
                        record.status.label(),
                        record.metric_text(),
                        record.decision_reason
                    ));
                    if matches!(
                        record.status,
                        ExperimentStatus::WaitingForHuman | ExperimentStatus::Blocked
                    ) {
                        s.auto_loop = false;
                        s.push_activity(
                            "Autonomous loop paused: human or agent intervention is required.",
                        );
                    }
                }
                Err(error) => {
                    s.auto_loop = false;
                    s.push_activity(format!("Experiment failed before completion: {error}"));
                }
            }
            true
        }
        UiEvent::DoctorFinished { root, diagnostics } => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            match diagnostics {
                Ok(diagnostics) => {
                    let errors = diagnostics.iter().filter(|d| d.level == "error").count();
                    let warnings = diagnostics.iter().filter(|d| d.level == "warn").count();
                    s.push_activity(format!(
                        "Doctor for {}: {errors} error(s), {warnings} warning(s).",
                        root.display()
                    ));
                    for diagnostic in diagnostics.iter().filter(|d| d.level != "ok").take(8) {
                        s.push_activity(format!("{}: {}", diagnostic.level, diagnostic.message));
                    }
                }
                Err(error) => s.push_activity(format!("Doctor failed: {error}")),
            }
            true
        }
        UiEvent::ReportFinished { result, .. } => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            match result {
                Ok(path) => {
                    s.push_activity(format!("Research report written to {}.", path.display()))
                }
                Err(error) => s.push_activity(format!("Report generation failed: {error}")),
            }
            true
        }
        UiEvent::IngestFinished { root, result } => {
            s.busy_jobs = s.busy_jobs.saturating_sub(1);
            match *result {
                Ok((summary, ledger)) => {
                    if s.selected_root.as_ref() == Some(&root) {
                        s.ledger = Some(ledger);
                    }
                    s.push_activity(format!("Ingested source: {summary}"));
                }
                Err(error) => s.push_activity(format!("Source ingestion failed: {error}")),
            }
            true
        }
    }
}

fn default_metric_regex(name: &str) -> String {
    let escaped = regex_escape(name);
    format!(r"(?m)^{escaped}:\s*([0-9]+(?:\.[0-9]+)?)")
}

fn regex_escape(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ' ') {
            out.push(ch);
        } else {
            out.push('\\');
            out.push(ch);
        }
    }
    out
}
