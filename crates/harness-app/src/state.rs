use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

use harness_core::{CampaignLedger, Diagnostic, ExperimentRecord, ResearchMode};
use rune::{TextEdit, Waker};

#[derive(Debug)]
pub enum UiEvent {
    Discovery(Vec<PathBuf>),
    Loaded {
        root: PathBuf,
        result: Result<CampaignLedger, String>,
    },
    Created {
        root: PathBuf,
        result: Result<CampaignLedger, String>,
    },
    StepFinished {
        root: PathBuf,
        result: Box<Result<(ExperimentRecord, CampaignLedger), String>>,
    },
    DoctorFinished {
        root: PathBuf,
        diagnostics: Result<Vec<Diagnostic>, String>,
    },
    ReportFinished {
        result: Result<PathBuf, String>,
    },
    IngestFinished {
        root: PathBuf,
        result: Box<Result<(String, CampaignLedger), String>>,
    },
}

pub struct AppState {
    pub waker: Option<Waker>,
    pub event_tx: Sender<UiEvent>,
    pub event_rx: Receiver<UiEvent>,
    pub workspace_input: TextEdit,
    pub campaign_name_input: TextEdit,
    pub run_command_input: TextEdit,
    pub agent_command_input: TextEdit,
    pub source_input: TextEdit,
    pub metric_input: TextEdit,
    pub mode_index: usize,
    pub campaigns: Vec<PathBuf>,
    pub selected_root: Option<PathBuf>,
    pub ledger: Option<CampaignLedger>,
    pub selected_experiment: Option<String>,
    pub activity: Vec<String>,
    pub busy_jobs: usize,
    pub auto_loop: bool,
    pub inspector_tab: usize,
    pub chart_hover: Option<usize>,
    pub composer_open: bool,
    /// Current spinner frame, advanced by `poll` while work is running.
    pub spin_frame: usize,
}

impl Default for AppState {
    fn default() -> Self {
        let (event_tx, event_rx) = channel();
        let workspace = default_workspace();
        let mode = ResearchMode::Training;
        let config = harness_core::default_config(mode, workspace.clone(), "Nanochat Training Lab");
        Self {
            waker: None,
            event_tx,
            event_rx,
            workspace_input: TextEdit::new(workspace.to_string_lossy().to_string()),
            campaign_name_input: TextEdit::new("Nanochat Training Lab"),
            run_command_input: TextEdit::new(config.run_command.clone()),
            agent_command_input: TextEdit::new(""),
            source_input: TextEdit::new(""),
            metric_input: TextEdit::new(config.metric.name.clone()),
            mode_index: 0,
            campaigns: Vec::new(),
            selected_root: None,
            ledger: None,
            selected_experiment: None,
            activity: vec!["Welcome. Create or select a campaign, then run a baseline.".into()],
            busy_jobs: 0,
            auto_loop: false,
            inspector_tab: 0,
            chart_hover: None,
            composer_open: true,
            spin_frame: 0,
        }
    }
}

impl AppState {
    pub fn mode(&self) -> ResearchMode {
        match self.mode_index {
            0 => ResearchMode::Training,
            1 => ResearchMode::Literature,
            2 => ResearchMode::Benchmark,
            _ => ResearchMode::Meta,
        }
    }

    pub fn push_activity(&mut self, message: impl Into<String>) {
        self.activity.push(message.into());
        if self.activity.len() > 240 {
            let drop = self.activity.len() - 240;
            self.activity.drain(0..drop);
        }
    }

    pub fn busy(&self) -> bool {
        self.busy_jobs > 0
    }

    pub fn selected_experiment(&self) -> Option<&ExperimentRecord> {
        let ledger = self.ledger.as_ref()?;
        let id = self.selected_experiment.as_deref()?;
        ledger.experiments.iter().find(|e| e.id == id)
    }

    pub fn select_latest_experiment(&mut self) {
        if let Some(ledger) = &self.ledger {
            self.selected_experiment = ledger.experiments.last().map(|e| e.id.clone());
        }
    }
}

pub fn default_workspace() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join("research-campaigns")
        .join("nanochat-training-lab")
}

pub fn expand_home(path: &str) -> PathBuf {
    if (path == "~" || path.starts_with("~/"))
        && let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
    {
        if path == "~" {
            return home;
        }
        return home.join(path.trim_start_matches("~/"));
    }
    let path = PathBuf::from(path);
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}
