use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn new_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{:x}-{:x}", nanos & 0xffff_ffff_ffff, seq)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResearchMode {
    /// Karpathy-style bounded training experiments against an immutable metric.
    Training,
    /// Evidence, synthesis, citation and literature-gap research.
    Literature,
    /// Any command/benchmark-driven codebase or systems research.
    Benchmark,
    /// Improve the research program itself using outcomes from lower-level loops.
    Meta,
}

impl ResearchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Training => "training",
            Self::Literature => "literature",
            Self::Benchmark => "benchmark",
            Self::Meta => "meta",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Training => "Training",
            Self::Literature => "Literature",
            Self::Benchmark => "Benchmark",
            Self::Meta => "Meta / RSI",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    Minimize,
    Maximize,
}

impl MetricDirection {
    pub fn is_better(self, candidate: f64, incumbent: f64) -> bool {
        match self {
            Self::Minimize => candidate < incumbent,
            Self::Maximize => candidate > incumbent,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MetricSpec {
    pub name: String,
    /// Regex applied to the experiment log. Capture group 1 wins when present; otherwise the
    /// whole match is parsed as a floating-point number.
    pub regex: String,
    pub direction: MetricDirection,
    /// Optional regex extracting peak memory in MB.
    #[serde(default)]
    pub memory_regex: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MetricPattern {
    pub name: String,
    pub regex: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MutationRadius {
    Conservative,
    Balanced,
    Radical,
}

impl MutationRadius {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Conservative => "conservative",
            Self::Balanced => "balanced",
            Self::Radical => "radical",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RsiConfig {
    /// Whether the harness writes meta-level recommendations back into memory.
    pub enabled: bool,
    /// Run a meta-analysis after this many completed experiments.
    pub meta_every: usize,
    /// Default exploration radius passed to the external research agent.
    pub mutation_radius: MutationRadius,
    /// Above this crash rate the meta-controller recommends shrinking mutation radius.
    pub max_crash_rate: f64,
    /// Program.md edits are suggested, not applied by the harness itself. External agents may
    /// still edit files explicitly placed in editable_files by the operator.
    pub require_human_for_program_edits: bool,
}

impl Default for RsiConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            meta_every: 6,
            mutation_radius: MutationRadius::Balanced,
            max_crash_rate: 0.30,
            require_human_for_program_edits: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CampaignConfig {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    pub mode: ResearchMode,
    /// Repository or research workspace the campaign operates on.
    pub root: PathBuf,
    /// Files the research agent may edit. Keep this intentionally narrow.
    pub editable_files: Vec<String>,
    /// Files that define the evaluation contract and must not be edited by the agent.
    pub immutable_files: Vec<String>,
    /// Command producing the ground-truth metric on stdout/stderr or the metric file.
    pub run_command: String,
    /// Optional shell command template for an external coding/research agent.
    /// `{{workspace}}`, `{{prompt_file}}`, `{{experiment_id}}`, and `{{experiment_dir}}` are replaced.
    #[serde(default)]
    pub agent_command: Option<String>,
    /// Optional command run once by `arh doctor --fix` or before the first experiment.
    #[serde(default)]
    pub setup_command: Option<String>,
    pub metric: MetricSpec,
    #[serde(default)]
    pub secondary_metrics: Vec<MetricPattern>,
    /// Additional text parsed with the same metric patterns when present. Useful for agents or
    /// evaluators that write `quality: 0.82` rather than printing to stdout.
    #[serde(default)]
    pub metric_file: Option<String>,
    pub branch_prefix: String,
    pub time_budget_secs: u64,
    pub agent_timeout_secs: u64,
    pub max_iterations: usize,
    /// Commit editable files before an experiment when inside git.
    pub auto_commit: bool,
    /// Revert non-improving mutations. This is powerful and therefore explicit.
    pub allow_git_revert: bool,
    /// If no agent command exists, stop after writing an executable prompt for a human/agent.
    pub wait_for_human_when_no_agent: bool,
    #[serde(default)]
    pub rsi: RsiConfig,
    pub created_at: u64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentStatus {
    Planned,
    Running,
    Keep,
    Discard,
    Crash,
    Timeout,
    Blocked,
    WaitingForHuman,
}

impl ExperimentStatus {
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Planned | Self::Running)
    }

    pub fn counts_as_completed(self) -> bool {
        matches!(
            self,
            Self::Keep | Self::Discard | Self::Crash | Self::Timeout
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Running => "running",
            Self::Keep => "keep",
            Self::Discard => "discard",
            Self::Crash => "crash",
            Self::Timeout => "timeout",
            Self::Blocked => "blocked",
            Self::WaitingForHuman => "waiting",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ExperimentRecord {
    pub id: String,
    pub iteration: usize,
    pub created_at: u64,
    pub finished_at: Option<u64>,
    pub is_baseline: bool,
    pub hypothesis: String,
    pub mutation_summary: String,
    pub status: ExperimentStatus,
    pub metric_value: Option<f64>,
    pub memory_mb: Option<f64>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    pub duration_secs: Option<f64>,
    pub commit_before: Option<String>,
    pub commit_after: Option<String>,
    pub artifact_dir: PathBuf,
    pub prompt_file: PathBuf,
    pub log_file: PathBuf,
    pub decision_reason: String,
    pub log_tail: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

impl ExperimentRecord {
    pub fn metric_text(&self) -> String {
        self.metric_value.map_or("—".into(), |v| format!("{v:.6}"))
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    PositiveResult,
    NegativeResult,
    CrashPattern,
    Principle,
    OpenQuestion,
    Citation,
    MetaRecommendation,
    Source,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MemoryRecord {
    pub id: String,
    pub kind: MemoryKind,
    pub created_at: u64,
    pub statement: String,
    #[serde(default)]
    pub evidence: Vec<String>,
    pub confidence: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EventRecord {
    pub at: u64,
    pub level: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SourceRecord {
    pub id: String,
    pub title: String,
    pub uri: String,
    pub ingested_at: u64,
    pub bytes: usize,
    pub excerpt: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CampaignLedger {
    pub config: CampaignConfig,
    #[serde(default)]
    pub experiments: Vec<ExperimentRecord>,
    #[serde(default)]
    pub memory: Vec<MemoryRecord>,
    #[serde(default)]
    pub sources: Vec<SourceRecord>,
    pub updated_at: u64,
}

impl CampaignLedger {
    pub fn new(config: CampaignConfig) -> Self {
        Self {
            config,
            experiments: Vec::new(),
            memory: Vec::new(),
            sources: Vec::new(),
            updated_at: unix_now(),
        }
    }

    pub fn completed(&self) -> impl Iterator<Item = &ExperimentRecord> {
        self.experiments
            .iter()
            .filter(|e| e.status.counts_as_completed())
    }

    pub fn best_experiment(&self) -> Option<&ExperimentRecord> {
        let direction = self.config.metric.direction;
        self.experiments
            .iter()
            .filter(|e| matches!(e.status, ExperimentStatus::Keep) && e.metric_value.is_some())
            .min_by(|a, b| {
                let av = a.metric_value.unwrap_or(f64::NAN);
                let bv = b.metric_value.unwrap_or(f64::NAN);
                let natural = av.partial_cmp(&bv).unwrap_or(std::cmp::Ordering::Equal);
                match direction {
                    MetricDirection::Minimize => natural,
                    MetricDirection::Maximize => natural.reverse(),
                }
            })
    }

    pub fn best_metric(&self) -> Option<f64> {
        self.best_experiment().and_then(|e| e.metric_value)
    }

    pub fn next_iteration(&self) -> usize {
        self.experiments
            .iter()
            .map(|e| e.iteration)
            .max()
            .unwrap_or(0)
            + 1
    }

    pub fn keep_count(&self) -> usize {
        self.experiments
            .iter()
            .filter(|e| e.status == ExperimentStatus::Keep)
            .count()
    }

    pub fn crash_count(&self) -> usize {
        self.experiments
            .iter()
            .filter(|e| {
                matches!(
                    e.status,
                    ExperimentStatus::Crash | ExperimentStatus::Timeout
                )
            })
            .count()
    }

    pub fn completed_count(&self) -> usize {
        self.completed().count()
    }

    pub fn discard_streak(&self) -> usize {
        self.experiments
            .iter()
            .rev()
            .take_while(|e| {
                matches!(
                    e.status,
                    ExperimentStatus::Discard | ExperimentStatus::Crash | ExperimentStatus::Timeout
                )
            })
            .count()
    }
}
