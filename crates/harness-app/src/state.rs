use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

use harness_core::{CampaignLedger, Diagnostic, ExperimentRecord, ResearchMode, default_config};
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
    pub minimize: bool,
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
    pub browser_open: bool,
    pub inspector_open: bool,
    pub activity_open: bool,
    pub ledger_page: usize,
    pub ledger_filter: usize,
    pub creating: bool,
    pub form_error: Option<String>,
    /// Current spinner frame, advanced by `poll` while work is running.
    pub spin_frame: usize,
}

impl Default for AppState {
    fn default() -> Self {
        let (event_tx, event_rx) = channel();
        let workspace = "~/research-campaigns/nanochat-training-lab";
        let mode = ResearchMode::Training;
        let config = default_config(mode, PathBuf::from(workspace), "Nanochat Training Lab");
        Self {
            waker: None,
            event_tx,
            event_rx,
            workspace_input: TextEdit::new(workspace),
            campaign_name_input: TextEdit::new("Nanochat Training Lab"),
            run_command_input: TextEdit::new(config.run_command.clone()),
            agent_command_input: TextEdit::new(""),
            source_input: TextEdit::new(""),
            metric_input: TextEdit::new(config.metric.name.clone()),
            mode_index: 0,
            minimize: true,
            campaigns: Vec::new(),
            selected_root: None,
            ledger: None,
            selected_experiment: None,
            activity: Vec::new(),
            busy_jobs: 0,
            auto_loop: false,
            inspector_tab: 0,
            chart_hover: None,
            composer_open: true,
            browser_open: false,
            inspector_open: true,
            activity_open: false,
            ledger_page: 0,
            ledger_filter: 0,
            creating: false,
            form_error: None,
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

    pub fn change_mode(&mut self, index: usize) {
        if self.mode_index == index || self.creating {
            return;
        }
        // Preserve custom edits when moving between templates.
        let template = |mode| default_config(mode, PathBuf::new(), "template");
        let old = template(self.mode());
        self.mode_index = index;
        let new = template(self.mode());
        if self.run_command_input.text == old.run_command {
            self.run_command_input = TextEdit::new(new.run_command);
        }
        if self.metric_input.text == old.metric.name {
            self.metric_input = TextEdit::new(new.metric.name);
            self.minimize = matches!(
                new.metric.direction,
                harness_core::MetricDirection::Minimize
            );
        }
        self.form_error = None;
    }

    pub fn toggle_composer(&mut self) {
        if self.busy() {
            return;
        }
        self.browser_open = false;
        self.composer_open = self.ledger.is_none() || !self.composer_open;
        self.form_error = None;
        self.auto_loop = false;
    }

    pub fn toggle_browser(&mut self) {
        self.browser_open = !self.browser_open;
    }

    pub fn toggle_inspector(&mut self) {
        self.inspector_open = !self.inspector_open;
    }

    pub fn inspect(&mut self, id: String) {
        self.selected_experiment = Some(id);
        self.inspector_tab = 0;
        self.inspector_open = true;
    }

    pub fn active(&self) -> bool {
        self.ledger.is_some() && !self.composer_open && !self.browser_open
    }

    pub fn show_ledger(&mut self, root: PathBuf, ledger: CampaignLedger) {
        self.selected_root = Some(root);
        self.ledger = Some(ledger);
        self.source_input = TextEdit::new("");
        self.composer_open = false;
        self.browser_open = false;
        self.inspector_tab = 0;
        self.ledger_page = 0;
        self.ledger_filter = 0;
        self.chart_hover = None;
        self.form_error = None;
        self.select_latest_experiment();
    }

    pub fn select_latest_experiment(&mut self) {
        if let Some(ledger) = &self.ledger {
            self.selected_experiment = ledger.experiments.last().map(|e| e.id.clone());
        }
    }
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
