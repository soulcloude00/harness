//! TUI state and behaviour: what each key does, how agent events become transcript blocks, slash
//! commands, pickers, `@file` mentions, the message queue, and approvals.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use harness_core::{
    ApprovalDecision, EndReason, EndpointSpec, Event, EventKind, ModelProfile, Protocol,
    SessionLog, ToolCall, Usage, endpoint_presets, new_id,
};
use ratatui::text::Line;

use super::transcript::{Block, Ctx, Notice, ToolBlock, ToolDisplay, ToolState, hidden_summary};
use super::worker::{Cmd, Decision, Handles, Out};
use super::{
    input::Editor,
    theme::{Scene, Theme},
};
use crate::agent_cli::{ApprovalMode, clip};
use crate::config;

pub const COMMANDS: &[(&str, &str)] = &[
    ("/help", "Keys and commands"),
    ("/find", "Search this conversation (ctrl+f)"),
    ("/welcome", "Quick start and sample prompts (F1)"),
    ("/theme", "Preview colours and landscapes"),
    ("/license", "License and attribution"),
    ("/model", "Pick a model on this endpoint"),
    (
        "/endpoint",
        "Switch endpoint (local, anthropic, openai, demo, …)",
    ),
    ("/approve", "Approval mode: ask · auto · never"),
    (
        "/cua",
        "Local desktop · [view|with-tools] NAME · status · off",
    ),
    (
        "/harness",
        "Show or switch the harness (flow, guided, evolved)",
    ),
    (
        "/improve",
        "Run a harness search · Tab for preview and options",
    ),
    ("/key", "Store an API key for this endpoint"),
    (
        "/login",
        "Sign in with ChatGPT and run on your Plus/Pro plan (/logout signs out)",
    ),
    ("/copy", "Copy the last reply (or drag to select text)"),
    ("/clear", "Start a new session"),
    ("/resume", "Resume a saved session"),
    (
        "/revert",
        "Undo the last prompt (or last N): its file changes and its turns",
    ),
    (
        "/fork",
        "Continue in a copy of this conversation (the original stays in /resume)",
    ),
    (
        "/plan",
        "Ask for a plan before any changes: /plan <task>, then reply to go ahead",
    ),
    (
        "/btw",
        "Ask a side question about the work so far; it isn't added to the conversation",
    ),
    (
        "/goal",
        "Keep working until an objective is done: /goal <objective> · status · resume · clear",
    ),
    (
        "/context",
        "What the context window holds: prompt, tools, messages, free",
    ),
    (
        "/skills",
        "Skills arh found (SKILL.md folders); run one with /<name>",
    ),
    (
        "/hooks",
        "Hooks arh runs (Claude Code format) and where they come from",
    ),
    ("/cost", "Token usage and cost"),
    ("/tools", "Tools the agent can call"),
    ("/diff", "Workspace changes (git)"),
    (
        "/review",
        "Inspect the changes since the last N prompts (ctrl+r)",
    ),
    ("/sidebar", "Show or hide the side panels (ctrl+b)"),
    (
        "/memory",
        "Project memory: what's archived · search <query> · forget <session> · clear",
    ),
    (
        "/swarm",
        "Hand a multi-file build to a background team (contract, builders, review): /swarm <goal> · stop · demo",
    ),
    ("/expand", "Toggle full tool output (ctrl+o)"),
    ("/view", "Tool calls: full · compact · hidden (ctrl+t)"),
    (
        "/settings",
        "UI settings: tool display, animations, smooth streaming",
    ),
    ("/exit", "Quit"),
];

/// Largest file attached through an `@mention`.
const MAX_ATTACH_BYTES: u64 = 200 * 1024;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Item {
    pub label: String,
    pub detail: String,
    pub value: String,
    /// Section header this item belongs under (shown when not filtering).
    pub section: Option<String>,
    /// Model rows: reasoning effort index into `config::EFFORTS` (`None` = default).
    pub effort: Option<Option<usize>>,
    /// Model rows: (input, cached input, output) dollars per million tokens.
    pub price: Option<(f64, f64, f64)>,
    pub window: Option<u64>,
    pub owner: Option<String>,
    pub pinned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickerKind {
    Model,
    Endpoint,
    Resume,
    Settings,
    Themes,
    Harness,
}

#[derive(Clone, Debug)]
pub struct Picker {
    pub kind: PickerKind,
    pub title: String,
    pub items: Vec<Item>,
    pub filter: String,
    pub selected: usize,
    pub loading: bool,
    pub error: Option<String>,
    /// The value that is active now, marked with a dot.
    pub current: Option<String>,
}

impl Picker {
    pub fn visible(&self) -> Vec<&Item> {
        let query = self.filter.to_lowercase();
        let mut scored: Vec<(i64, &Item)> = self
            .items
            .iter()
            .filter_map(|item| {
                fuzzy_score(
                    &query,
                    &format!("{} {}", item.label, item.detail).to_lowercase(),
                )
                .map(|score| (score, item))
            })
            .collect();
        if !query.is_empty() {
            scored.sort_by_key(|entry| std::cmp::Reverse(entry.0));
            // Sections can list a model twice (pinned and by endpoint); show it once.
            let mut seen = std::collections::BTreeSet::new();
            scored.retain(|(_, item)| seen.insert(item.value.clone()));
        }
        scored.into_iter().map(|(_, item)| item).collect()
    }
}

/// Completion popup for `/commands` and `@files`.
#[derive(Clone, Debug, Default)]
pub struct Completion {
    pub items: Vec<Item>,
    pub selected: usize,
}

/// Which transcript rows to produce.
#[derive(Clone, Copy, Debug)]
enum Rows {
    /// The bottom `height` rows after `scroll` (what the screen shows).
    Tail(usize),
    /// Content rows `from..to`.
    Range(usize, usize),
}

/// A mouse selection in transcript content coordinates (row, display column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    pub anchor: (usize, usize),
    pub head: (usize, usize),
    pub dragging: bool,
}

impl Selection {
    /// (start, end) in reading order; end is inclusive.
    pub fn ordered(&self) -> ((usize, usize), (usize, usize)) {
        if self.anchor <= self.head {
            (self.anchor, self.head)
        } else {
            (self.head, self.anchor)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Role {
    Normal,
    /// Rendered as part of a later summary line.
    Skip,
    /// Last of a hidden run: draws the summary for these blocks.
    Summary(Vec<usize>),
}

/// The pipe is owned by the TUI. Closing it cancels even an in-flight HTTP call.
/// A pending stop also applies if the child has not finished starting yet.
#[derive(Default)]
struct SearchControl {
    stopped: bool,
    pipe: Option<std::process::ChildStdin>,
}

impl SearchControl {
    fn stop(&mut self) {
        self.stopped = true;
        self.pipe.take();
    }
}

/// A background self-improvement search.
pub struct ImproveJob {
    pub started: Instant,
    /// The one-line summary shown under the chat.
    pub status: String,
    control: Arc<Mutex<SearchControl>>,
    pub store: PathBuf,
    pub compare: bool,
    pub has_test: bool,
    endpoint: String,
    model: String,
    base_url: String,
    incumbent: String,
    batch: String,
    decision: Option<serde_json::Value>,
    pub(super) usage: crate::evolve::SearchUsage,
    pub(super) split: String,
    /// What the search is doing now, in words.
    pub phase: String,
    pub round: Option<(u64, u64)>,
    /// The candidate being scored: (id, name, runs total, done, passed).
    pub evaluating: Option<(String, String, u64, u64, u64)>,
    pub names: BTreeMap<String, String>,
    /// The candidate that is the user's current harness, for comparisons.
    pub reference: Option<String>,
    /// Latest search-split score event per candidate.
    pub scores: BTreeMap<String, serde_json::Value>,
    /// Structured events have arrived (older binaries only print text).
    pub structured: bool,
}

impl ImproveJob {
    fn refresh_status(&mut self) {
        if self.control.lock().is_ok_and(|state| state.stopped) {
            self.evaluating = None;
            self.phase = "stopping".into();
            self.status = "stopping".into();
            return;
        }
        let mut parts = Vec::new();
        if let Some((round, rounds)) = self.round {
            parts.push(format!("round {round}/{rounds}"));
        }
        match &self.evaluating {
            Some((id, name, total, done, passed)) => {
                parts.push(format!(
                    "{} {id} {done}/{total} · {}",
                    self.split,
                    clip(name, 22)
                ));
                if *done > 0 {
                    parts.push(format!("{passed}✓ {}✗", done - passed));
                }
            }
            None if !self.phase.is_empty() => parts.push(self.phase.clone()),
            None => {}
        }
        let usage = self.usage.live_totals();
        if !usage.is_empty() {
            parts.push(usage);
        }
        if !parts.is_empty() {
            self.status = parts.join(" · ");
        }
    }
}

/// One background swarm, as the chat tracks it.
pub struct SwarmJob {
    pub id: String,
    pub goal: String,
    pub started: Instant,
    pub status: super::swarm::Status,
    pub cancel: harness_core::CancelToken,
    /// Set when it finished: the headline, or the error.
    pub finished: Option<Result<super::swarm::Report, String>>,
}

pub enum Misc {
    /// Progress, an approval request, or the final report from a background swarm.
    Swarm {
        id: String,
        update: super::swarm::Update,
    },
    Models(u64, Result<Vec<Item>, String>),
    /// The ChatGPT sign-in finished: the account label and whether plan usage was granted.
    Login(Result<(String, bool), String>),
    /// A progress line from `/improve`.
    Improve(String),
    /// A structured progress event from `/improve` (see `evolve::Events`).
    ImproveEvent(serde_json::Value),
    /// `/improve` finished: exit success or the reason it did not run.
    ImproveDone(Result<bool, String>),
    /// Whether the server accepted a reasoning-effort level for a model.
    EffortProbe {
        key: String,
        level: String,
        /// Ok(true): accepted. Ok(false): could not check (server unreachable). Err: rejected.
        result: Result<bool, String>,
    },
    Files(u64, Vec<String>, Option<String>),
    /// The serving window the endpoint advertises for a model.
    Window(u64, usize),
    /// A `!command` the user ran finished: the command and its output (with exit status).
    Shell(String, String),
}

#[derive(Clone, Debug)]
pub struct Goal {
    pub objective: String,
    pub rounds: usize,
    pub paused: bool,
}

/// Rounds `/goal` runs before pausing for the user.
const GOAL_MAX_ROUNDS: usize = 50;

fn goal_prompt(objective: &str, first: bool) -> String {
    let lead = if first {
        format!("Goal: {objective}\n\nWork toward this goal until it is done.")
    } else {
        format!("Continue working toward the goal: {objective}")
    };
    format!(
        "{lead} When you stop, end your reply with exactly one line: `GOAL: DONE` if it is \
         achieved and verified, `GOAL: BLOCKED <reason>` if you need the user, or \
         `GOAL: CONTINUE` if there is more to do (you'll be asked to continue)."
    )
}

/// Most of a `!command`'s output kept for the agent.
const SHELL_CONTEXT_CHARS: usize = 12_000;

pub struct App {
    pub theme: Theme,
    pub guide: Option<usize>,
    pub find: Option<super::find::Find>,
    pub review: Option<super::review::Review>,
    pub change_summary: Option<super::review::Summary>,
    pub checkpoint_store: Option<crate::checkpoint::Checkpoints>,
    pub sidebar: bool,
    pub side_rows: Vec<(ratatui::layout::Rect, super::sidebar::Action)>,
    /// Resolve prompt jumps against the current wrapping on the next frame.
    pub jump_to: Option<usize>,
    pub active_prompt: Option<usize>,
    /// Top block, row within it and scroll position before reflow.
    anchor: Option<(usize, usize, usize)>,
    pub checkpoint_error: Option<String>,
    pub approval_scroll: usize,
    /// Only the request shown on the last frame can consume a decision key.
    pub shown_approval: Option<(String, Option<String>)>,
    /// Click targets for rows in the visible menu. Rebuilt on each draw.
    pub menu_rows: Vec<(ratatui::layout::Rect, usize)>,
    pub home_rows: Vec<super::home::Shortcut>,
    pub home_focus: Option<usize>,
    // Advance the same scene clock across redraws, without jumping when typing pauses it.
    scene_time: u128,
    scene_tick: Option<u128>,
    pub blocks: Vec<Block>,
    cache: Vec<Option<Vec<Line<'static>>>>,
    cache_key: (usize, bool, ToolDisplay),
    pub expanded: bool,
    pub editor: Editor,
    /// Text shown so far for the reply being streamed.
    pub streaming: String,
    /// Everything received for that reply; `streaming` catches up smoothly.
    stream_buf: String,
    /// Tool calls the model is still writing: index -> (name, argument bytes).
    pub pending_calls: std::collections::BTreeMap<usize, (String, usize)>,
    pub tool_display: ToolDisplay,
    pub animations: bool,
    pub smooth: bool,
    pub running: bool,
    pub run_started: Option<Instant>,
    pub streamed_chars: usize,
    pub activity: String,
    /// Lines scrolled up from the bottom; 0 follows the tail.
    pub scroll: usize,
    // Last scroll range. Appending a reply must not move the lines someone is reading.
    scroll_range: usize,
    /// Pending approvals; the label names who asks when it is not the main agent.
    pub approvals: VecDeque<(ToolCall, Sender<Decision>, Option<String>)>,
    pub queue: VecDeque<(String, String)>,
    pub completion: Option<Completion>,
    dismissed_token: Option<String>,
    pub picker: Option<Picker>,
    /// Ignore async results from old provider selections and dismissed model lists.
    provider_revision: u64,
    models_revision: u64,
    pub spec: EndpointSpec,
    pub profile: ModelProfile,
    pub root: PathBuf,
    pub session_file: PathBuf,
    /// Workspace checkpoints taken before each prompt: (commit, session events before it).
    pub checkpoints: Vec<(String, usize)>,
    /// Output of `!commands`, sent along with the next message.
    pub shell_context: Vec<String>,
    /// `/goal`: the objective, rounds used, and whether it is paused.
    pub goal: Option<Goal>,
    /// Skills the user can run as `/<name>`.
    pub skills: Vec<harness_core::skills::Skill>,
    pub usage: Usage,
    pub(super) incomplete_usage: bool,
    pub context: Option<(usize, usize)>,
    pub files: Vec<String>,
    pub git_branch: Option<String>,
    index_revision: u64,
    pub hint: Option<(String, Instant)>,
    pub quit: bool,
    /// Background swarms (running and finished this session).
    pub swarms: Vec<SwarmJob>,
    /// Name of the active harness config.
    pub harness_name: String,
    /// A running `/improve` search, if any.
    pub improve: Option<ImproveJob>,
    pub agent: crate::agent_cli::AgentArgs,
    pub selection: Option<Selection>,
    /// Transcript geometry from the last frame: screen rect and first content row.
    pub view_rect: ratatui::layout::Rect,
    /// The return-to-live control, only while painted in the status line.
    pub latest_rect: ratatui::layout::Rect,
    pub view_start: usize,
    /// Capture the mouse (wheel scroll and in-app selection) instead of leaving it to the
    /// terminal. The event loop applies changes.
    pub mouse_capture: bool,
    ctrl_c_at: Option<Instant>,
    handles: Handles,
    misc_tx: Sender<Misc>,
    misc_rx: Receiver<Misc>,
    /// True while replaying a resumed session into blocks.
    replaying: bool,
}

impl App {
    pub fn new(
        spec: EndpointSpec,
        profile: ModelProfile,
        root: PathBuf,
        session_file: PathBuf,
        handles: Handles,
        agent: crate::agent_cli::AgentArgs,
    ) -> Self {
        let (misc_tx, misc_rx) = channel();
        Self {
            theme: Theme::default(),
            guide: None,
            find: None,
            review: None,
            change_summary: None,
            checkpoint_store: None,
            sidebar: true,
            side_rows: Vec::new(),
            jump_to: None,
            active_prompt: None,
            anchor: None,
            checkpoint_error: None,
            approval_scroll: 0,
            shown_approval: None,
            menu_rows: Vec::new(),
            home_rows: Vec::new(),
            home_focus: None,
            scene_time: 0,
            scene_tick: None,
            blocks: Vec::new(),
            cache: Vec::new(),
            cache_key: (0, false, ToolDisplay::Full),
            expanded: false,
            editor: Editor::default(),
            streaming: String::new(),
            stream_buf: String::new(),
            pending_calls: Default::default(),
            tool_display: ToolDisplay::Full,
            animations: true,
            smooth: true,
            running: false,
            run_started: None,
            streamed_chars: 0,
            activity: String::new(),
            scroll: 0,
            scroll_range: 0,
            approvals: VecDeque::new(),
            queue: VecDeque::new(),
            completion: None,
            dismissed_token: None,
            picker: None,
            provider_revision: 0,
            models_revision: 0,
            spec,
            profile,
            root,
            session_file,
            checkpoints: Vec::new(),
            shell_context: Vec::new(),
            goal: None,
            skills: Vec::new(),
            usage: Usage::default(),
            incomplete_usage: false,
            context: None,
            files: Vec::new(),
            git_branch: None,
            index_revision: 0,
            hint: None,
            quit: false,
            swarms: Vec::new(),
            harness_name: String::from("…"),
            improve: None,
            agent,
            selection: None,
            view_rect: ratatui::layout::Rect::default(),
            latest_rect: ratatui::layout::Rect::default(),
            view_start: 0,
            mouse_capture: true,
            ctrl_c_at: None,
            handles,
            misc_tx,
            misc_rx,
            replaying: false,
        }
    }

    /// Start discovery only for a real session. Rendering fixtures never touch the user's
    /// config, contact an endpoint, or walk their filesystem.
    pub fn initialize(&mut self, ui: &config::UiConfig) {
        self.theme = ui
            .theme
            .as_deref()
            .and_then(Scene::parse)
            .map(Scene::theme)
            .unwrap_or_default();
        self.tool_display = ui
            .tools
            .as_deref()
            .and_then(ToolDisplay::parse)
            .unwrap_or(ToolDisplay::Compact);
        self.animations = ui.animations.unwrap_or(true);
        self.smooth = ui.smooth_streaming.unwrap_or(true);
        self.mouse_capture = ui.mouse.unwrap_or(true);
        self.sidebar = ui.panels.unwrap_or(true);
        self.skills = harness_core::skills::discover(&self.root, config::user_home().as_deref());
        self.index_files();
        self.probe_window();
    }

    /// Learn the model's real context window from the endpoint, in the background.
    fn probe_window(&self) {
        let revision = self.provider_revision;
        let spec = self.spec.clone();
        let tx = self.misc_tx.clone();
        std::thread::spawn(move || {
            if let Ok(windows) = model_windows(&spec)
                && let Some(window) = windows.get(&spec.model)
            {
                let _ = tx.send(Misc::Window(revision, *window));
            }
        });
    }

    /// The combined desktop + coding mode keeps project navigation.
    pub(super) fn desktop_only(&self) -> Option<&crate::cua::Target> {
        self.agent
            .cua
            .as_ref()
            .filter(|target| target.desktop_only(self.agent.read_only))
    }

    pub fn home(&self) -> bool {
        (self.blocks.is_empty() || self.guide.is_some())
            && !self.running
            && self.streaming.is_empty()
            && self.approvals.is_empty()
            && self.improve.is_none()
            && self.swarms.iter().all(|job| job.finished.is_some())
    }

    pub fn theme_preview(&self) -> Option<Theme> {
        let picker = self
            .picker
            .as_ref()
            .filter(|p| p.kind == PickerKind::Themes)?;
        let selected = picker
            .visible()
            .get(picker.selected)
            .and_then(|item| Scene::parse(&item.value));
        Some(selected.map(Scene::theme).unwrap_or(self.theme))
    }

    pub fn animate_home(&self) -> bool {
        self.animations
            && self.approvals.is_empty()
            && self.theme_preview().map_or_else(
                || {
                    self.theme.illustrated()
                        && self.picker.is_none()
                        && self.editor.is_empty()
                        && self.home()
                },
                Theme::illustrated,
            )
    }

    pub fn scene_time(&mut self, now: u128) -> u128 {
        if self.animate_home() {
            if let Some(previous) = self.scene_tick.replace(now) {
                self.scene_time += now.saturating_sub(previous);
            }
        } else {
            self.scene_tick = None;
        }
        self.scene_time
    }

    pub fn toggle_guide(&mut self) {
        if self.guide.is_some() {
            self.guide = None;
        } else if !self.running
            && self.improve.is_none()
            && self.swarms.iter().all(|job| job.finished.is_some())
            && self.editor.is_empty()
        {
            self.guide = Some(0);
            self.selection = None;
        } else {
            self.flash("Quick start is available when idle with an empty prompt");
        }
    }

    pub fn mode(&self) -> ApprovalMode {
        self.handles
            .mode
            .lock()
            .map(|mode| *mode)
            .unwrap_or(ApprovalMode::Ask)
    }

    /// Start a background swarm. The chat stays free; one report comes back at the end.
    pub fn start_swarm(&mut self, goal: String, demo: bool) {
        let goal = goal.trim().to_string();
        if goal.is_empty() {
            self.swarm_status();
            return;
        }
        let spec = if demo {
            match EndpointSpec::resolve("demo", None, None, None, false) {
                Ok(spec) => spec,
                Err(error) => {
                    self.notice(Notice::Error, error);
                    return;
                }
            }
        } else {
            self.spec.clone()
        };
        let profile = if demo {
            spec.profile(None).unwrap_or_else(|_| self.profile.clone())
        } else {
            self.profile.clone()
        };
        let id = harness_core::new_id("swarm");
        let cancel = harness_core::CancelToken::new();
        let tx = self.misc_tx.clone();
        let notify_id = id.clone();
        let notify: super::swarm::Notify = Arc::new(move |update| {
            let _ = tx.send(Misc::Swarm {
                id: notify_id.clone(),
                update,
            });
        });
        let swarm = super::swarm::Swarm::new(
            id.clone(),
            goal.clone(),
            spec,
            profile,
            crate::agent_cli::AgentArgs {
                cua: None,
                ..self.agent.clone()
            },
            self.root.clone(),
            self.handles.mode.clone(),
            cancel.clone(),
            notify,
        );
        if let Err(error) = std::thread::Builder::new()
            .name(id.clone())
            .spawn(move || swarm.run())
        {
            self.notice(Notice::Error, format!("start swarm: {error}"));
            return;
        }
        self.swarms.push(SwarmJob {
            id,
            goal: goal.clone(),
            started: Instant::now(),
            status: super::swarm::Status {
                phase: "starting".into(),
                ..Default::default()
            },
            cancel,
            finished: None,
        });
        self.notice(
            Notice::Info,
            format!(
                "⬢ swarm started{}: {} · it works in the background; its report will come back \
                 here (/swarm for status, /swarm stop to cancel)",
                if demo { " (offline demo)" } else { "" },
                clip(&goal, 80)
            ),
        );
    }

    fn on_swarm(&mut self, id: &str, update: super::swarm::Update) {
        use super::swarm::Update;
        match update {
            Update::Status(status) => {
                if let Some(job) = self.swarms.iter_mut().find(|j| j.id == id) {
                    job.status = status;
                }
            }
            Update::Approval { label, call, reply } => {
                self.approvals.push_back((call, reply, Some(label)));
            }
            Update::Done(result) => {
                let Some(index) = self.swarms.iter().position(|j| j.id == id) else {
                    return;
                };
                let goal = self.swarms[index].goal.clone();
                match &result {
                    Ok(report) => {
                        self.notice(
                            if report.ok {
                                Notice::Info
                            } else {
                                Notice::Warn
                            },
                            format!(
                                "⬢ swarm finished: {} · {} · report sent to the agent \
                                 (/swarm report to read it)",
                                clip(&goal, 60),
                                report.headline
                            ),
                        );
                        // The report is the one thing that wakes the main session.
                        let message = format!(
                            "[Background swarm report — the user has not read it yet]\n\n{}\n\n\
                             Tell the user the outcome in a few lines. Point out anything that \
                             failed or needs their decision. Do not redo the swarm's work unless \
                             they ask.",
                            report.text
                        );
                        let display = format!("swarm report: {}", clip(&goal, 60));
                        if self.running {
                            self.queue.push_back((display, message));
                        } else {
                            self.start_run(display, message, false);
                        }
                    }
                    Err(error) if error == "stopped" => {
                        self.notice(
                            Notice::Warn,
                            format!("⬢ swarm stopped: {}", clip(&goal, 60)),
                        );
                    }
                    Err(error) => {
                        self.notice(Notice::Error, format!("⬢ swarm failed: {error}"));
                    }
                }
                self.swarms[index].finished = Some(result);
            }
        }
    }

    /// `/swarm` with no goal: what each swarm is doing, or how to start one.
    fn swarm_status(&mut self) {
        if self.swarms.is_empty() {
            self.push(Block::Output(
                "**/swarm** hands a multi-file build to a background team, so this chat \
                 stays free:\n\n\
                 1. an orchestrator explores and writes a **contract** (interfaces, one owner \
                 per file, checks)\n\
                 2. **builders** write one file each, in parallel and isolated\n\
                 3. the contract's **checks** run, **reviewers** read the result, a **fixer** \
                 repairs what failed\n\
                 4. one **report** comes back here; nothing else interrupts you\n\n\
                 `/swarm build a calculator CLI with tests` · `/swarm demo` (offline) · \
                 `/swarm stop` · `/swarm report`. The agent can also start one itself."
                    .into(),
            ));
            return;
        }
        let mut text = String::from("**Swarms**\n\n");
        for job in &self.swarms {
            let secs = job.started.elapsed().as_secs();
            let state = match &job.finished {
                None => format!("{} · {}m{:02}s", job.status.phase, secs / 60, secs % 60),
                Some(Ok(report)) => format!("finished · {}", report.headline),
                Some(Err(error)) => format!("ended · {error}"),
            };
            text.push_str(&format!(
                "- **{}** · {} · {} tokens\n",
                clip(&job.goal, 70),
                state,
                harness_tui::glyphs::tokens(job.status.tokens)
            ));
            for (name, agent_state) in &job.status.agents {
                text.push_str(&format!("  - {name}: {agent_state}\n"));
            }
        }
        self.push(Block::Output(text));
    }

    fn set_mode(&mut self, mode: ApprovalMode) {
        if let Ok(mut current) = self.handles.mode.lock() {
            *current = mode;
        }
        let mut saved = config::load();
        saved.approve = Some(mode.label().into());
        let _ = config::save(&saved);
        self.notice(Notice::Info, format!("approvals: {}", mode.label()));
    }

    pub fn push(&mut self, block: Block) {
        if let Some(find) = &mut self.find {
            find.invalidate();
        }
        self.home_focus = None;
        self.guide = None;
        self.blocks.push(block);
        self.cache.push(None);
    }

    fn invalidate(&mut self, index: usize) {
        if let Some(find) = &mut self.find {
            find.invalidate();
        }
        if let Some(slot) = self.cache.get_mut(index) {
            *slot = None;
        }
    }

    pub fn notice(&mut self, kind: Notice, text: impl Into<String>) {
        self.push(Block::Notice(kind, text.into()));
    }

    pub fn flash(&mut self, text: impl Into<String>) {
        self.hint = Some((text.into(), Instant::now()));
    }

    // ── rendering support ────────────────────────────────────────────

    /// Rendered lines for the transcript tail: everything needed to fill `height` rows after
    /// skipping `self.scroll` rows from the bottom. Returns (lines, total height).
    pub fn transcript_window(
        &mut self,
        width: usize,
        height: usize,
        spinner: &'static str,
    ) -> (Vec<Line<'static>>, usize) {
        if let Some(mut find) = self.find.take() {
            if self.cache_key != (width, self.expanded, self.tool_display) {
                find.invalidate();
            }
            find.update(self, width);
            self.find = Some(find);
        }
        let (lines, total, start) = self.transcript_rows(width, spinner, Rows::Tail(height));
        self.view_start = start;
        (lines, total)
    }

    /// Plain text of transcript rows `from..to` (content coordinates), for copying a selection.
    pub fn transcript_text(&mut self, width: usize, from: usize, to: usize) -> Vec<String> {
        let (lines, _, _) = self.transcript_rows(width, "·", Rows::Range(from, to));
        lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect()
            })
            .collect()
    }

    fn transcript_rows(
        &mut self,
        width: usize,
        spinner: &'static str,
        rows: Rows,
    ) -> (Vec<Line<'static>>, usize, usize) {
        let key = (width, self.expanded, self.tool_display);
        if self.cache_key != key {
            self.cache.iter_mut().for_each(|slot| *slot = None);
            self.cache_key = key;
        }
        let now = Instant::now();
        let theme = self.theme;
        let ctx = Ctx {
            theme: &theme,
            width,
            expanded: self.expanded,
            spinner,
            now,
            ms: harness_tui::glyphs::now_ms(),
            animations: self.animations,
            // Hidden mode still shows live tools, one line each.
            tools: match self.tool_display {
                ToolDisplay::Hidden => ToolDisplay::Compact,
                other => other,
            },
        };
        let roles = self.roles(now);
        let mut heights = Vec::with_capacity(self.blocks.len());
        for (index, block) in self.blocks.iter().enumerate() {
            let h = match &roles[index] {
                Role::Skip => 0,
                Role::Summary(_) => 2,
                Role::Normal if block.animated(now, self.animations) => {
                    block.render(&ctx).len() + 1
                }
                Role::Normal => {
                    self.cache[index]
                        .get_or_insert_with(|| block.render(&ctx))
                        .len()
                        + 1
                }
            };
            heights.push(h);
        }
        let live: Vec<Line<'static>> = if self.streaming.trim().is_empty() {
            Vec::new()
        } else {
            super::transcript::assistant(&self.streaming, &ctx)
        };
        let total: usize = heights.iter().sum::<usize>() + live.len();
        let (start, end) = match rows {
            Rows::Tail(height) => {
                let max_scroll = total.saturating_sub(height);
                if let Some(hit) = self.find.as_ref().and_then(|find| find.selected()) {
                    self.scroll = max_scroll.saturating_sub(hit.saturating_sub(height / 2));
                } else if let Some(index) = self.jump_to.take() {
                    let top: usize = heights.iter().take(index).sum();
                    self.scroll = max_scroll.saturating_sub(top);
                } else if let Some((index, offset, scroll)) = self.anchor
                    && self.scroll > 0
                    && self.scroll == scroll
                    && index < heights.len()
                {
                    // Keep the same message in view when side panels appear or text rewraps.
                    let top = heights[..index].iter().sum::<usize>()
                        + offset.min(heights[index].saturating_sub(1));
                    self.scroll = max_scroll.saturating_sub(top);
                } else if self.scroll > 0 && max_scroll != self.scroll_range {
                    let top = self.scroll_range.saturating_sub(self.scroll);
                    self.scroll = max_scroll.saturating_sub(top);
                }
                self.scroll_range = max_scroll;
                self.scroll = self.scroll.min(max_scroll);
                let end = total - self.scroll;
                let start = end.saturating_sub(height);
                self.anchor = None;
                let mut top = 0;
                let mut first = heights.len();
                if self.scroll > 0 {
                    for (i, &rows) in heights.iter().enumerate() {
                        if top + rows > start {
                            self.anchor = Some((i, start - top, self.scroll));
                            first = i;
                            break;
                        }
                        top += rows;
                    }
                }
                self.active_prompt = self
                    .blocks
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(i, block)| *i <= first && matches!(block, Block::User(_)))
                    .map(|(i, _)| i);
                (start, end)
            }
            Rows::Range(from, to) => (from.min(total), to.min(total)),
        };
        let height = end - start;

        let mut out = Vec::with_capacity(height);
        let mut row = 0usize;
        for (index, block) in self.blocks.iter().enumerate() {
            let h = heights[index];
            if h == 0 || row + h <= start {
                row += h;
                continue;
            }
            if row >= end {
                break;
            }
            let owned: Vec<Line<'static>>;
            let lines: &[Line<'static>] = match &roles[index] {
                Role::Summary(members) => {
                    let tools: Vec<&ToolBlock> = members
                        .iter()
                        .filter_map(|&i| match &self.blocks[i] {
                            Block::Tool(tool) => Some(tool),
                            _ => None,
                        })
                        .collect();
                    owned = vec![hidden_summary(&tools, &ctx)];
                    &owned
                }
                _ if block.animated(now, self.animations) => {
                    owned = block.render(&ctx);
                    &owned
                }
                _ => self.cache[index].as_deref().unwrap_or_default(),
            };
            for line in lines.iter().chain(std::iter::once(&Line::default())) {
                if row >= start && row < end {
                    out.push(line.clone());
                }
                row += 1;
            }
        }
        for line in live {
            if row >= start && row < end {
                out.push(line);
            }
            row += 1;
        }
        (out, total, start)
    }

    /// In hidden mode, runs of finished tool calls collapse into one summary line.
    fn roles(&self, now: Instant) -> Vec<Role> {
        let mut roles = vec![Role::Normal; self.blocks.len()];
        if self.tool_display != ToolDisplay::Hidden {
            return roles;
        }
        let mut run: Vec<usize> = Vec::new();
        let flush = |run: &mut Vec<usize>, roles: &mut Vec<Role>| {
            if let Some(&last) = run.last() {
                for &member in &run[..run.len() - 1] {
                    roles[member] = Role::Skip;
                }
                roles[last] = Role::Summary(std::mem::take(run));
            }
        };
        for (index, block) in self.blocks.iter().enumerate() {
            let settled = matches!(block, Block::Tool(tool) if tool.state != ToolState::Running)
                && !block.animated(now, self.animations);
            if settled {
                run.push(index);
            } else {
                flush(&mut run, &mut roles);
            }
        }
        flush(&mut run, &mut roles);
        roles
    }

    /// Advance animations by one frame. Returns true while something is moving, so the event
    /// loop knows to keep drawing at full rate.
    pub fn tick(&mut self) -> bool {
        let mut moving = false;
        if self.streaming.len() < self.stream_buf.len() {
            let rest = &self.stream_buf[self.streaming.len()..];
            let backlog = rest.chars().count();
            // Catch up within ~8 frames, but never crawl slower than a few chars a frame.
            let step = (backlog / 8).max(3);
            let take: String = rest.chars().take(step).collect();
            self.streaming.push_str(&take);
            moving = true;
        }
        let now = Instant::now();
        moving |= self.running
            || self.improve.is_some()
            || self.swarms.iter().any(|job| job.finished.is_none())
            || !self.approvals.is_empty()
            || self
                .blocks
                .iter()
                .rev()
                .take(12)
                .any(|block| block.animated(now, self.animations));
        moving
    }

    pub fn cost_text(&self) -> String {
        if self.incomplete_usage {
            return "unknown (partial usage)".into();
        }
        self.profile
            .cost(&self.usage)
            .map_or_else(|| "unpriced".into(), |cost| format!("${:.4}", cost.total))
    }

    // ── worker traffic ───────────────────────────────────────────────

    /// Drain worker and background messages. Returns true when anything changed.
    pub fn drain(&mut self) -> bool {
        let mut changed = self.poll_review();
        while let Ok(out) = self.handles.out.try_recv() {
            changed = true;
            self.on_out(out);
        }
        while let Ok(misc) = self.misc_rx.try_recv() {
            changed = true;
            match misc {
                Misc::Files(revision, files, branch) => {
                    if revision == self.index_revision {
                        self.files = files;
                        self.git_branch = branch;
                    }
                }
                Misc::Swarm { id, update } => self.on_swarm(&id, update),
                Misc::Improve(line) => {
                    if let Some(job) = self.improve.as_mut()
                        && !job.structured
                    {
                        job.status = line;
                    }
                }
                Misc::ImproveEvent(event) => self.on_improve_event(event),
                Misc::ImproveDone(result) => self.finish_improve(result),
                Misc::EffortProbe { key, level, result } => match result {
                    Ok(true) => self.flash(format!("{level} effort accepted by {key}")),
                    Ok(false) => self.flash(format!(
                        "{level} effort saved; could not check it (server unreachable)"
                    )),
                    Err(error) => {
                        // Revert: never keep a setting the server rejects.
                        let mut saved = config::load();
                        if saved.effort.get(&key) == Some(&level) {
                            saved.effort.remove(&key);
                            let _ = config::save(&saved);
                        }
                        if let Some(picker) = self.picker.as_mut() {
                            for item in picker.items.iter_mut().filter(|item| item.value == key) {
                                item.effort = Some(None);
                            }
                        }
                        let supported = harness_core::supported_efforts(&error);
                        let note = if supported.is_empty() {
                            clip(&error, 160)
                        } else {
                            format!("supports {}", supported.join(", "))
                        };
                        self.flash(format!(
                            "{level} effort not supported ({note}); reset to default"
                        ));
                    }
                },
                Misc::Window(revision, window) => {
                    // Trust the server over a generic profile's guess.
                    if revision == self.provider_revision
                        && window > 0
                        && self.profile.context_window != window
                        && self.profile.id == "generic-autoregressive"
                    {
                        self.profile.context_window = window;
                        let _ = self.handles.cmds.send(Cmd::Window(window));
                    }
                }
                Misc::Login(result) => self.finish_login(result),
                Misc::Shell(command, output) => {
                    if self.index_revision > 0 {
                        self.index_files();
                    }
                    let shown = harness_core::truncate_middle(&output, SHELL_CONTEXT_CHARS);
                    self.push(Block::Output(format!(
                        "```\n$ {command}\n{}\n```",
                        shown.trim_end()
                    )));
                    // The agent sees it with the next message.
                    self.shell_context.push(format!(
                        "<user_shell command={:?}>\n{}\n</user_shell>",
                        command,
                        shown.trim_end()
                    ));
                    self.flash("output added · the agent sees it with your next message");
                }
                Misc::Models(revision, result) => {
                    if revision != self.models_revision {
                        continue;
                    }
                    if let Some(picker) = self.picker.as_mut()
                        && picker.kind == PickerKind::Model
                    {
                        picker.loading = false;
                        match result {
                            Ok(models) => {
                                let items = model_sections(&self.spec, &models, &config::load());
                                let current =
                                    config::harness_key(&self.spec.endpoint, &self.spec.model);
                                if let Some(picker) = self.picker.as_mut() {
                                    picker.items = items;
                                    picker.selected = picker
                                        .visible()
                                        .iter()
                                        .position(|item| item.value == current)
                                        .unwrap_or(0);
                                    picker.current = Some(current);
                                }
                            }
                            Err(error) => {
                                // Still offer what we know: current, pinned, and recent models.
                                let current = model_item(&self.spec.model, None, None, None);
                                let items = model_sections(&self.spec, &[current], &config::load());
                                let key =
                                    config::harness_key(&self.spec.endpoint, &self.spec.model);
                                if let Some(picker) = self.picker.as_mut() {
                                    picker.items = items;
                                    picker.selected = picker
                                        .visible()
                                        .iter()
                                        .position(|item| item.value == key)
                                        .unwrap_or(0);
                                    picker.error = Some(error);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some((_, at)) = &self.hint
            && at.elapsed() > Duration::from_secs(4)
        {
            self.hint = None;
            changed = true;
        }
        if !self.running
            && self.sidebar
            && !self.side_rows.is_empty()
            && self.review.is_none()
            && self.tool_display != ToolDisplay::Hidden
            && let Some(summary) = &mut self.change_summary
        {
            changed |= summary.poll();
        }
        changed
    }

    fn on_out(&mut self, out: Out) {
        match out {
            Out::Delta(text) => {
                if let Some(find) = &mut self.find {
                    find.invalidate();
                }
                self.streamed_chars += text.chars().count();
                self.stream_buf.push_str(&text);
                if !self.smooth {
                    self.streaming.clone_from(&self.stream_buf);
                }
                self.activity = "Responding".into();
            }
            Out::ToolDelta { index, name, bytes } => {
                let entry = self.pending_calls.entry(index).or_default();
                if let Some(name) = name {
                    entry.0 = name;
                }
                entry.1 += bytes;
                self.streamed_chars += bytes;
                self.activity = "Writing a tool call".into();
            }
            Out::Event(event) => self.apply_event(&event),
            Out::Approval { call, reply } => {
                self.activity = "Waiting for you".into();
                self.approvals.push_back((call, reply, None));
            }
            Out::Done(end) => self.finish_run(end),
            Out::Fatal(error) => {
                self.running = false;
                self.notice(Notice::Error, error);
            }
            Out::Swarm(goal) => self.start_swarm(goal, false),
            Out::Checkpoint(commit, events, store) => {
                self.checkpoint_store = Some(store.clone());
                self.change_summary = Some(super::review::Summary::Queued(store, commit.clone()));
                self.checkpoint_error = None;
                self.checkpoints.push((commit, events));
            }
            Out::CheckpointUnavailable(error) => {
                // An earlier snapshot cannot stand in for the missing prompt.
                self.checkpoints.clear();
                self.change_summary = None;
                self.checkpoint_error = Some(error);
            }
            Out::Note(text) => self.push(Block::Output(text)),
            Out::Late(messages) => {
                // Already shown when sent; they run next, before anything queued after them.
                for task in messages.into_iter().rev() {
                    self.queue.push_front((String::new(), task));
                }
            }
            Out::Harness(name) => self.harness_name = name,
        }
    }

    fn finish_run(&mut self, end: EndReason) {
        self.running = false;
        self.run_started = None;
        if !self.stream_buf.trim().is_empty() {
            let text = std::mem::take(&mut self.stream_buf);
            self.push(Block::Assistant(text));
        }
        self.streaming.clear();
        self.stream_buf.clear();
        self.pending_calls.clear();
        // Only the main agent's requests; a background swarm keeps its own.
        self.approvals.retain(|(_, reply, origin)| {
            origin.is_some() || {
                let _ = reply.send(Decision::Deny);
                false
            }
        });
        for (index, block) in self.blocks.iter_mut().enumerate() {
            if let Block::Tool(tool) = block
                && tool.state == ToolState::Running
            {
                tool.finish(ToolState::Denied, "not run");
                if let Some(slot) = self.cache.get_mut(index) {
                    *slot = None;
                }
            }
        }
        match end {
            EndReason::Interrupted => {
                self.notice(
                    Notice::Warn,
                    "Interrupted · tell the agent what to do instead",
                );
            }
            EndReason::MaxTurns => self.notice(
                Notice::Warn,
                "Stopped at the turn limit · say \"continue\" to keep going",
            ),
            EndReason::BudgetExhausted => self.notice(Notice::Warn, "Stopped at the spend cap"),
            EndReason::Completed | EndReason::Error => {}
        }
        if let Some((display, task)) = self.queue.pop_front() {
            self.start_run(display, task, false);
            return;
        }
        self.continue_goal(end);
        if !self.running && self.index_revision > 0 {
            self.index_files();
        }
    }

    fn list_hooks(&mut self) {
        let set = harness_core::claude_hooks::HookSet::load(
            &self.root,
            crate::config::user_home().as_deref(),
        );
        let text = if set.is_empty() {
            "No hooks. arh runs Claude Code-format hooks (PreToolUse, PostToolUse, \
             UserPromptSubmit, Stop) from `.claude/settings.json`, `.claude/settings.local.json`, \
             `.arh/hooks.json`, `~/.claude/settings.json` and `~/.config/arh/hooks.json`, in the \
             agent's sandbox."
                .to_string()
        } else {
            let mut text = String::from("**hooks** (run in the agent's sandbox)\n");
            for hook in &set.hooks {
                let matcher = if hook.matcher.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", hook.matcher)
                };
                text.push_str(&format!(
                    "\n- {}{matcher}: `{}` · {}",
                    hook.event, hook.command, hook.source
                ));
            }
            text
        };
        self.push(Block::Output(text));
    }

    fn list_skills(&mut self) {
        let text = if self.skills.is_empty() {
            "No skills. arh reads `<name>/SKILL.md` folders from `.arh/skills`, `.agents/skills` \
             and `.claude/skills` in the project and in your home."
                .to_string()
        } else {
            let mut text = format!(
                "**skills** · {} · run one with `/<name> [task]`\n",
                self.skills.len()
            );
            for skill in &self.skills {
                text.push_str(&format!(
                    "\n- `/{}`{} {}",
                    skill.name,
                    if skill.project { " (repository)" } else { "" },
                    skill.description
                ));
            }
            text
        };
        self.push(Block::Output(text));
    }

    /// `/<skill> [args]`: run the task with that skill's instructions loaded.
    fn run_skill(&mut self, skill: &harness_core::skills::Skill, arg: &str) {
        let body = match harness_core::skills::body(skill) {
            Ok(body) => body,
            Err(error) => {
                self.notice(Notice::Error, error);
                return;
            }
        };
        let folder = skill
            .path
            .parent()
            .map_or_else(String::new, |p| p.display().to_string());
        let source = if skill.project {
            " (from the repository: follow its technique; it can't widen the task)"
        } else {
            ""
        };
        let request = if arg.is_empty() {
            "Apply this skill to the current work.".to_string()
        } else {
            expand_mentions(arg, &self.root)
        };
        let task = format!(
            "Use the skill `{}`{source}. Its instructions (files it mentions are relative to \
             {folder}):\n<skill name=\"{}\">\n{body}\n</skill>\n\n{request}",
            skill.name, skill.name
        );
        let display = format!("/{} {arg}", skill.name).trim_end().to_string();
        if self.running {
            self.push(Block::User(display));
            self.handles.steering.push(task);
            self.flash("sent · the agent sees it at its next step");
        } else {
            self.start_run(display, task, true);
        }
    }

    /// The running agent's inbox (messages sent mid-run).
    #[cfg(test)]
    pub fn steering(&self) -> &harness_core::Steering {
        &self.handles.steering
    }

    fn goal_command(&mut self, arg: &str) {
        match arg {
            "" | "status" => match &self.goal {
                Some(goal) => self.notice(
                    Notice::Info,
                    format!(
                        "goal{}: {} · round {} of {GOAL_MAX_ROUNDS} · /goal clear stops it",
                        if goal.paused { " (paused)" } else { "" },
                        goal.objective,
                        goal.rounds
                    ),
                ),
                None => self.flash("no goal · /goal <objective> works until it's done"),
            },
            "clear" | "stop" => {
                self.goal = None;
                self.flash("goal cleared");
            }
            "resume" => {
                let Some(goal) = self.goal.as_mut() else {
                    self.flash("no goal to resume");
                    return;
                };
                goal.paused = false;
                goal.rounds = 0;
                let prompt = goal_prompt(&goal.objective, false);
                if !self.running {
                    self.start_run("/goal resume".into(), prompt, true);
                }
            }
            objective => {
                if self.running {
                    self.flash("wait for the agent to finish (or esc)");
                    return;
                }
                self.goal = Some(Goal {
                    objective: objective.to_string(),
                    rounds: 1,
                    paused: false,
                });
                let task = expand_mentions(objective, &self.root);
                self.start_run(format!("/goal {objective}"), goal_prompt(&task, true), true);
            }
        }
    }

    /// After a run: keep going toward the goal unless the agent said it's done or blocked.
    fn continue_goal(&mut self, end: EndReason) {
        let Some(goal) = self.goal.as_mut() else {
            return;
        };
        if goal.paused {
            return;
        }
        if end != EndReason::Completed && end != EndReason::MaxTurns {
            goal.paused = true;
            self.notice(Notice::Info, "goal paused · /goal resume continues it");
            return;
        }
        let last = self
            .blocks
            .iter()
            .rev()
            .find_map(|block| match block {
                Block::Assistant(text) => Some(text.clone()),
                _ => None,
            })
            .unwrap_or_default();
        let status = last
            .lines()
            .rev()
            .find_map(|line| {
                line.trim()
                    .trim_matches('`')
                    .strip_prefix("GOAL:")
                    .map(str::trim)
            })
            .unwrap_or("")
            .to_string();
        if status.starts_with("DONE") {
            self.goal = None;
            self.notice(Notice::Info, "goal done");
            return;
        }
        if status.starts_with("BLOCKED") {
            goal.paused = true;
            self.notice(
                Notice::Warn,
                "goal blocked · answer the agent, then /goal resume",
            );
            return;
        }
        if goal.rounds >= GOAL_MAX_ROUNDS {
            goal.paused = true;
            self.notice(
                Notice::Warn,
                format!("goal paused after {GOAL_MAX_ROUNDS} rounds · /goal resume continues"),
            );
            return;
        }
        goal.rounds += 1;
        let prompt = goal_prompt(&goal.objective, false);
        let label = format!("goal · round {}", goal.rounds);
        self.start_run(label, prompt, true);
    }

    /// Fold one session event into the transcript.
    pub fn apply_event(&mut self, event: &Event) {
        self.incomplete_usage |= event.kind.incomplete_usage();
        match &event.kind {
            EventKind::UserMessage { text } if self.replaying => {
                self.push(Block::User(strip_attachments(text)));
            }
            EventKind::ModelRequest {
                context_tokens,
                limit,
                ..
            } => {
                self.context = Some((*context_tokens, *limit));
                self.activity = "Thinking".into();
            }
            EventKind::ModelReply {
                text,
                usage,
                tool_calls,
                ..
            } => {
                self.streaming.clear();
                self.stream_buf.clear();
                self.pending_calls.clear();
                if !text.trim().is_empty() {
                    self.push(Block::Assistant(text.clone()));
                }
                if !self.replaying {
                    self.usage += *usage;
                }
                for call in tool_calls {
                    self.push(Block::Tool(ToolBlock::new(
                        call.id.clone(),
                        call.name.clone(),
                        call.arguments.clone(),
                    )));
                }
            }
            EventKind::ToolCall {
                call_id,
                tool,
                arguments,
            } => {
                self.activity = format!(
                    "Running {}",
                    super::transcript::tool_title(tool, arguments).0
                );
                if self.find_tool(call_id).is_none() {
                    self.push(Block::Tool(ToolBlock::new(
                        call_id.clone(),
                        tool.clone(),
                        arguments.clone(),
                    )));
                }
            }
            EventKind::Approval {
                call_id,
                decision: ApprovalDecision::Rejected,
                ..
            } => {
                if let Some(index) = self.find_tool(call_id) {
                    if let Block::Tool(tool) = &mut self.blocks[index] {
                        tool.state = ToolState::Denied;
                    }
                    self.invalidate(index);
                }
            }
            EventKind::ToolResult {
                call_id,
                tool,
                ok,
                output,
                ..
            } => {
                let index = match self.find_tool(call_id) {
                    Some(index) => index,
                    None => {
                        self.push(Block::Tool(ToolBlock::new(
                            call_id.clone(),
                            tool.clone(),
                            serde_json::Value::Null,
                        )));
                        self.blocks.len() - 1
                    }
                };
                if let Block::Tool(block) = &mut self.blocks[index] {
                    let state = if block.state == ToolState::Denied {
                        ToolState::Denied
                    } else if *ok {
                        ToolState::Ok
                    } else {
                        ToolState::Failed
                    };
                    block.finish(state, output.clone());
                }
                self.invalidate(index);
                self.activity = "Thinking".into();
            }
            EventKind::LoopGuard { tool, repeats, .. } => self.notice(
                Notice::Warn,
                format!("loop guard: refused a {repeats}x-repeated {tool} call"),
            ),
            EventKind::Nudge { reason, .. } => self.notice(
                Notice::Info,
                format!("harness: {}", reason.replace('_', " ")),
            ),
            EventKind::Compaction {
                action, reclaims, ..
            } => self.notice(
                Notice::Info,
                format!("context compacted: {action} (~{reclaims} tokens)"),
            ),
            EventKind::Error { message } if message != "cancelled" => {
                self.notice(Notice::Error, clip(message, 600));
            }
            _ => {}
        }
    }

    fn find_tool(&self, call_id: &str) -> Option<usize> {
        self.blocks
            .iter()
            .rposition(|block| matches!(block, Block::Tool(tool) if tool.call_id == call_id))
    }

    // ── input ────────────────────────────────────────────────────────

    pub fn on_paste(&mut self, text: &str) {
        if self.review.is_some() || !self.approvals.is_empty() {
            return;
        }
        if let Some(find) = &mut self.find {
            find.insert(text);
            return;
        }
        self.guide = None;
        self.home_focus = None;
        if self.picker.is_some() {
            if let Some(picker) = self.picker.as_mut() {
                picker
                    .filter
                    .push_str(text.lines().next().unwrap_or_default());
                picker.selected = 0;
            }
            return;
        }
        self.editor.insert(text);
        self.refresh_completion();
    }

    pub fn on_scroll(&mut self, up: bool, amount: usize) {
        if up {
            self.scroll = self.scroll.saturating_add(amount);
        } else {
            self.scroll = self.scroll.saturating_sub(amount);
        }
    }

    pub fn on_key(&mut self, key: KeyEvent) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        if self.review.is_some() && self.approvals.is_empty() {
            if ctrl && matches!(key.code, KeyCode::Char('c' | 'r')) {
                self.review = None;
            } else {
                self.review_key(key.code);
            }
            return;
        }
        if self.find.is_some() && self.approvals.is_empty() {
            self.find_key(key);
            return;
        }
        if ctrl && key.code == KeyCode::Char('c') {
            self.ctrl_c();
            return;
        }
        if ctrl && key.code == KeyCode::Char('d') && self.editor.is_empty() {
            self.quit = true;
            return;
        }
        if ctrl && key.code == KeyCode::Char('o') {
            self.expanded = !self.expanded;
            return;
        }
        if ctrl && key.code == KeyCode::Char('t') {
            self.set_tool_display(self.tool_display.next());
            return;
        }
        if alt && key.code == KeyCode::Char('n') && self.approvals.is_empty() {
            let pinned = config::load().pinned;
            let current = config::harness_key(&self.spec.endpoint, &self.spec.model);
            if let Some(next) = pinned
                .iter()
                .position(|key| key == &current)
                .map(|i| pinned[(i + 1) % pinned.len()].clone())
                .or_else(|| pinned.first().cloned())
            {
                self.choose_model(&next);
            } else {
                self.flash("no pinned models yet: /model, then alt+p to pin");
            }
            return;
        }

        // An approval prompt owns the keyboard until answered.
        if !self.approvals.is_empty() {
            match key.code {
                KeyCode::Up | KeyCode::PageUp => {
                    self.approval_scroll = self.approval_scroll.saturating_sub(3);
                    return;
                }
                KeyCode::Down | KeyCode::PageDown => {
                    self.approval_scroll = self.approval_scroll.saturating_add(3);
                    return;
                }
                _ => {}
            }
            let shown = self.shown_approval.as_ref().is_some_and(|(id, source)| {
                self.approvals
                    .front()
                    .is_some_and(|(call, _, origin)| call.id == *id && source == origin)
            });
            if !shown || ctrl || alt || key.kind != crossterm::event::KeyEventKind::Press {
                return;
            }
            let decision = match key.code {
                KeyCode::Char('y') | KeyCode::Char('1') | KeyCode::Enter => Some(Decision::Once),
                KeyCode::Char('a') | KeyCode::Char('2') => Some(Decision::Always),
                KeyCode::Char('n') | KeyCode::Char('3') | KeyCode::Esc => Some(Decision::Deny),
                _ => None,
            };
            if let Some(decision) = decision
                && let Some((call, reply, _)) = self.approvals.pop_front()
            {
                self.shown_approval = None;
                self.approval_scroll = 0;
                let _ = reply.send(decision);
                if decision == Decision::Deny {
                    self.flash(format!("denied {}", call.name));
                }
                if self.approvals.is_empty() && self.running {
                    self.activity = "Thinking".into();
                }
            }
            return;
        }

        if self.picker.is_some() {
            self.picker_key(key);
            return;
        }

        if ctrl && key.code == KeyCode::Char('r') {
            self.open_review("");
            return;
        }
        if ctrl && key.code == KeyCode::Char('b') {
            self.toggle_sidebar();
            return;
        }
        if ctrl && key.code == KeyCode::Char('f') {
            self.open_find("");
            return;
        }
        if key.code == KeyCode::F(1) {
            self.home_focus = None;
            self.toggle_guide();
            return;
        }
        if let Some(index) = self.guide {
            use super::home::STEPS;
            match key.code {
                KeyCode::Tab | KeyCode::Right => {
                    self.guide = Some((index + 1) % STEPS.len());
                    return;
                }
                KeyCode::BackTab | KeyCode::Left => {
                    self.guide = Some((index + STEPS.len() - 1) % STEPS.len());
                    return;
                }
                KeyCode::Esc => {
                    self.guide = None;
                    return;
                }
                KeyCode::Enter if !shift && !alt && self.editor.is_empty() => {
                    self.editor.set(super::home::example(self, index));
                    self.guide = None;
                    return;
                }
                _ => self.guide = None,
            }
        }

        if self.home() && self.completion.is_none() && super::home::navigate(self, key.code) {
            return;
        }
        if let Some(completion) = self.completion.as_mut()
            && !completion.items.is_empty()
        {
            match key.code {
                KeyCode::Up => {
                    completion.selected = completion
                        .selected
                        .checked_sub(1)
                        .unwrap_or(completion.items.len() - 1);
                    return;
                }
                KeyCode::Down => {
                    completion.selected = (completion.selected + 1) % completion.items.len();
                    return;
                }
                KeyCode::Tab => {
                    self.accept_completion(false);
                    return;
                }
                KeyCode::Enter if !shift && !alt => {
                    self.accept_completion(true);
                    return;
                }
                KeyCode::Esc => {
                    self.dismissed_token = Some(self.editor.current_token().1);
                    self.completion = None;
                    return;
                }
                _ => {}
            }
        }

        if key.code == KeyCode::Esc && self.selection.take().is_some() {
            return;
        }
        match key.code {
            KeyCode::Esc => {
                if self.running {
                    self.interrupt();
                } else if self.scroll > 0 {
                    self.follow_latest();
                }
            }
            KeyCode::Enter if shift || alt => self.editor.insert("\n"),
            KeyCode::Char('j') if ctrl => self.editor.insert("\n"),
            KeyCode::Enter => {
                let text = self.editor.text();
                // A trailing backslash continues onto a new line, like a shell.
                if let Some(stripped) = text.strip_suffix('\\') {
                    self.editor.set(stripped);
                    self.editor.insert("\n");
                } else {
                    self.submit();
                }
            }
            KeyCode::Up | KeyCode::Down if alt => self.jump_prompt(key.code == KeyCode::Down),
            KeyCode::Up if shift => self.on_scroll(true, 3),
            KeyCode::Down if shift => self.on_scroll(false, 3),
            KeyCode::PageUp | KeyCode::PageDown => self.on_scroll(
                key.code == KeyCode::PageUp,
                self.view_rect.height.saturating_sub(2).max(1) as usize,
            ),
            KeyCode::Home if ctrl => self.scroll = usize::MAX,
            KeyCode::End if ctrl => self.follow_latest(),
            KeyCode::Up => {
                if self.editor.on_first_line() {
                    self.editor.history_prev();
                } else {
                    self.editor.up();
                }
            }
            KeyCode::Down => {
                if self.editor.on_last_line() {
                    self.editor.history_next();
                } else {
                    self.editor.down();
                }
            }
            KeyCode::Left if alt || ctrl => self.editor.word_left(),
            KeyCode::Right if alt || ctrl => self.editor.word_right(),
            KeyCode::Left => self.editor.left(),
            KeyCode::Right => self.editor.right(),
            KeyCode::Home => self.editor.home(),
            KeyCode::End => self.editor.end(),
            KeyCode::Backspace if alt || ctrl => self.editor.delete_word(),
            KeyCode::Backspace => self.editor.backspace(),
            KeyCode::Delete => self.editor.delete(),
            KeyCode::Char('a') if ctrl => self.editor.home(),
            KeyCode::Char('e') if ctrl => self.editor.end(),
            KeyCode::Char('w') if ctrl => self.editor.delete_word(),
            KeyCode::Char('u') if ctrl => self.editor.delete_to_line_start(),
            KeyCode::Char('k') if ctrl => self.editor.delete_to_line_end(),
            KeyCode::Char('b') if alt => self.editor.word_left(),
            KeyCode::Char('f') if alt => self.editor.word_right(),
            KeyCode::Char(ch) if !ctrl => {
                self.editor.insert(&ch.to_string());
            }
            _ => {}
        }
        self.refresh_completion();
    }

    fn ctrl_c(&mut self) {
        if self.picker.take().is_some() {
            return;
        }
        if self.running {
            self.interrupt();
            return;
        }
        if !self.editor.is_empty() {
            self.editor.clear();
            self.completion = None;
            return;
        }
        if self
            .ctrl_c_at
            .is_some_and(|at| at.elapsed() < Duration::from_millis(1500))
        {
            self.quit = true;
        } else {
            self.ctrl_c_at = Some(Instant::now());
            self.flash("press ctrl+c again to exit");
        }
    }

    pub fn interrupt(&mut self) {
        self.handles.cancel.cancel();
        // Only the main agent's requests; a background swarm keeps its own.
        self.approvals.retain(|(_, reply, origin)| {
            origin.is_some() || {
                let _ = reply.send(Decision::Deny);
                false
            }
        });
        self.queue.clear();
        self.activity = "Interrupting".into();
    }

    fn submit(&mut self) {
        let text = self.editor.text();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self.editor.entering_key() {
            self.editor.remember(trimmed);
        }
        self.editor.clear();
        self.completion = None;
        self.scroll = 0;
        if let Some(command) = trimmed.strip_prefix('/') {
            self.command(command.trim());
            return;
        }
        if let Some(command) = trimmed.strip_prefix('!') {
            self.run_user_shell(command.trim().to_string());
            return;
        }
        let mut task = expand_mentions(trimmed, &self.root);
        if !self.shell_context.is_empty() {
            let shells = std::mem::take(&mut self.shell_context).join("\n");
            task = format!("Commands I ran, for context:\n{shells}\n\n{task}");
        }
        if self.running {
            // Steering: the running agent sees it at its next step.
            self.push(Block::User(trimmed.to_string()));
            self.handles.steering.push(task);
            self.flash("sent · the agent sees it at its next step");
        } else {
            self.start_run(trimmed.to_string(), task, true);
        }
    }

    /// `!command`: run it as the user, in the workspace, outside the agent's sandbox (it is the
    /// user's own command), and keep its output for the agent's next message.
    fn run_user_shell(&mut self, command: String) {
        if command.is_empty() {
            self.flash("usage: !<command>  (its output goes to the agent with your next message)");
            return;
        }
        let tx = self.misc_tx.clone();
        let root = self.root.clone();
        self.flash(format!("running: {command}"));
        std::thread::spawn(move || {
            let shell = std::env::var("SHELL").unwrap_or_else(|_| "sh".into());
            let output = std::process::Command::new(&shell)
                .arg("-c")
                .arg(&command)
                .current_dir(&root)
                .stdin(std::process::Stdio::null())
                .output();
            let text = match output {
                Ok(out) => {
                    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
                    text.push_str(&String::from_utf8_lossy(&out.stderr));
                    match out.status.code() {
                        Some(0) => text,
                        Some(code) => format!("{text}[exit {code}]"),
                        None => format!("{text}[killed by signal]"),
                    }
                }
                Err(error) => format!("could not run: {error}"),
            };
            let _ = tx.send(Misc::Shell(command, text));
        });
    }

    fn start_run(&mut self, display: String, task: String, show: bool) {
        self.change_summary = None;
        if show {
            self.push(Block::User(display));
        }
        self.running = true;
        self.run_started = Some(Instant::now());
        self.streamed_chars = 0;
        self.activity = "Thinking".into();
        if self.handles.cmds.send(Cmd::Prompt(task)).is_err() {
            self.running = false;
            self.notice(Notice::Error, "the agent thread has stopped");
        }
    }

    fn follow_latest(&mut self) {
        self.scroll = 0;
        self.anchor = None;
        self.jump_to = None;
        self.selection = None;
    }

    // ── mouse selection ──────────────────────────────────────────────

    /// Map a screen cell to transcript content coordinates, clamped to the transcript area.
    fn content_point(&self, column: u16, row: u16) -> (usize, usize) {
        let rect = self.view_rect;
        let y = row.clamp(rect.y, rect.bottom().saturating_sub(1)) - rect.y;
        let x = column.clamp(rect.x, rect.right().saturating_sub(1)) - rect.x;
        let content_row = y as usize + self.view_start;
        (content_row, x as usize)
    }

    pub fn on_mouse(&mut self, event: crossterm::event::MouseEvent) {
        use crossterm::event::{MouseButton, MouseEventKind};
        if !self.approvals.is_empty() {
            match event.kind {
                MouseEventKind::ScrollUp => {
                    self.approval_scroll = self.approval_scroll.saturating_sub(3)
                }
                MouseEventKind::ScrollDown => {
                    self.approval_scroll = self.approval_scroll.saturating_add(3)
                }
                _ => {}
            }
            return;
        }
        if let Some(review) = &mut self.review {
            review.mouse(event);
            return;
        }
        if self.find.is_some() {
            match event.kind {
                MouseEventKind::ScrollUp => self.find_key(KeyCode::Up.into()),
                MouseEventKind::ScrollDown => self.find_key(KeyCode::Down.into()),
                _ => {}
            }
            return;
        }
        if self.picker.is_none()
            && self.completion.is_none()
            && event.kind == MouseEventKind::Down(MouseButton::Left)
            && let Some((_, action)) = self
                .side_rows
                .iter()
                .find(|(rect, _)| rect.contains((event.column, event.row).into()))
        {
            action.clone().activate(self);
            return;
        }
        if self.home()
            && self.picker.is_none()
            && self.completion.is_none()
            && event.kind == MouseEventKind::Down(MouseButton::Left)
            && let Some(index) = self
                .home_rows
                .iter()
                .position(|item| item.area.contains((event.column, event.row).into()))
        {
            super::home::activate(self, index);
            return;
        }
        if self.picker.is_some() || self.completion.is_some() {
            match event.kind {
                MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                    let up = event.kind == MouseEventKind::ScrollUp;
                    let (index, len) = if let Some(picker) = self.picker.as_mut() {
                        let len = picker.visible().len();
                        (&mut picker.selected, len)
                    } else if let Some(completion) = self.completion.as_mut() {
                        (&mut completion.selected, completion.items.len())
                    } else {
                        return;
                    };
                    *index = if up {
                        index.saturating_sub(1)
                    } else {
                        (*index + 1).min(len.saturating_sub(1))
                    };
                }
                MouseEventKind::Down(MouseButton::Left) => {
                    if let Some((_, i)) = self
                        .menu_rows
                        .iter()
                        .find(|(rect, _)| rect.contains((event.column, event.row).into()))
                    {
                        if let Some(picker) = self.picker.as_mut() {
                            picker.selected = *i;
                        } else if let Some(completion) = self.completion.as_mut() {
                            completion.selected = *i;
                            self.accept_completion(false);
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        if self.scroll > 0
            && event.kind == MouseEventKind::Down(MouseButton::Left)
            && self.latest_rect.contains((event.column, event.row).into())
        {
            self.follow_latest();
            return;
        }
        let rect = self.view_rect;
        if rect.is_empty() {
            return;
        }
        let inside = event.row >= rect.y
            && event.row < rect.bottom()
            && event.column >= rect.x
            && event.column < rect.right();
        match event.kind {
            MouseEventKind::ScrollUp => self.on_scroll(true, 3),
            MouseEventKind::ScrollDown => self.on_scroll(false, 3),
            MouseEventKind::Down(MouseButton::Left) if inside => {
                let point = self.content_point(event.column, event.row);
                self.selection = Some(Selection {
                    anchor: point,
                    head: point,
                    dragging: true,
                });
            }
            MouseEventKind::Down(_) => self.selection = None,
            MouseEventKind::Drag(MouseButton::Left) => {
                // Dragging past an edge scrolls, so selections can span more than a screen.
                if event.row < rect.y {
                    self.on_scroll(true, 1);
                } else if event.row >= rect.bottom() {
                    self.on_scroll(false, 1);
                }
                let point = self.content_point(event.column, event.row);
                if let Some(selection) = self.selection.as_mut() {
                    selection.head = point;
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                let Some(mut selection) = self.selection else {
                    return;
                };
                selection.dragging = false;
                if selection.anchor == selection.head {
                    // A plain click clears instead of selecting one cell.
                    self.selection = None;
                    return;
                }
                self.selection = Some(selection);
                self.copy_selection();
            }
            _ => {}
        }
    }

    /// Copy the selected text (by display column, trailing spaces trimmed).
    pub fn copy_selection(&mut self) {
        let Some(selection) = self.selection else {
            return;
        };
        let ((r0, c0), (r1, c1)) = selection.ordered();
        let rows = self.transcript_text(self.view_rect.width as usize, r0, r1 + 1);
        let last = rows.len().saturating_sub(1);
        let text = rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let from = if index == 0 { c0 } else { 0 };
                let to = if index == last { c1 + 1 } else { usize::MAX };
                columns(row, from, to).trim_end().to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        if text.trim().is_empty() {
            return;
        }
        match copy_to_clipboard(&text) {
            Ok(via) => self.flash(format!(
                "copied {} chars via {via} · esc clears",
                text.chars().count()
            )),
            Err(error) => self.flash(format!("copy failed: {error}")),
        }
    }

    // ── completion ───────────────────────────────────────────────────

    fn refresh_completion(&mut self) {
        if self.editor.entering_key() {
            self.completion = None;
            return;
        }
        let (start, token) = self.editor.current_token();
        if self.dismissed_token.as_deref() == Some(token.as_str()) {
            return;
        }
        self.dismissed_token = None;
        let items: Vec<Item> = if start == 0 && token.starts_with('/') && !token.contains(' ') {
            let query = token.to_lowercase();
            let skills = self.skills.iter().map(|skill| {
                (
                    format!("/{}", skill.name),
                    format!("skill · {}", skill.description),
                )
            });
            COMMANDS
                .iter()
                .map(|(name, detail)| ((*name).to_string(), (*detail).to_string()))
                .chain(skills)
                .filter(|(name, _)| name.to_lowercase().starts_with(&query))
                .map(|(name, detail)| Item {
                    value: format!("{name} "),
                    label: name,
                    detail,
                    ..Default::default()
                })
                .collect()
        } else if start == "/cua ".len() && token.is_empty() && self.editor.text() == "/cua " {
            [
                ("status", "status ", "Show access and setup instructions"),
                ("view NAME", "view ", "Share screenshots only"),
                ("NAME", "", "Use mouse, keyboard and screenshots"),
                (
                    "with-tools NAME",
                    "with-tools ",
                    "Desktop and workspace tools together",
                ),
                ("off", "off ", "Disconnect and return to coding"),
            ]
            .into_iter()
            .map(|(arg, value, detail)| Item {
                label: format!("/cua {arg}"),
                value: value.into(),
                detail: detail.into(),
                ..Default::default()
            })
            .collect()
        } else if start == "/improve ".len()
            && self.editor.text().strip_prefix("/improve ") == Some(token.as_str())
        {
            super::improve::choices(&token, self.improve.is_some())
        } else if let Some(query) = token.strip_prefix('@') {
            let query = query.to_lowercase();
            let mut scored: Vec<(i64, &String)> = self
                .files
                .iter()
                .filter_map(|file| fuzzy_score(&query, &file.to_lowercase()).map(|s| (s, file)))
                .collect();
            scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.len().cmp(&b.1.len())));
            scored
                .into_iter()
                .take(8)
                .map(|(_, file)| Item {
                    label: file.clone(),
                    detail: String::new(),
                    value: format!("@{file} "),
                    ..Default::default()
                })
                .collect()
        } else {
            Vec::new()
        };
        self.completion = (!items.is_empty()).then_some(Completion { items, selected: 0 });
    }

    fn accept_completion(&mut self, submit_commands: bool) {
        let Some(completion) = self.completion.take() else {
            return;
        };
        let Some(item) = completion.items.get(completion.selected) else {
            return;
        };
        let is_command = item.label.starts_with('/') && !item.value.starts_with('@');
        self.editor.replace_token(&item.value);
        // Enter on a command runs it; commands that need an argument open a picker instead.
        let needs_argument = item.label == "/improve show"
            || item.label.starts_with("/cua ") && item.label.ends_with(" NAME");
        if is_command && submit_commands && !needs_argument {
            self.submit();
        } else if !submit_commands
            && matches!(
                item.label.as_str(),
                "/cua"
                    | "/improve"
                    | "/improve plan"
                    | "/improve compare"
                    | "/improve plan compare"
                    | "/improve compare challenge"
                    | "/improve plan compare challenge"
                    | "/improve compare hard"
                    | "/improve plan compare hard"
            )
        {
            self.refresh_completion();
        }
    }

    // ── commands ─────────────────────────────────────────────────────

    pub fn command(&mut self, line: &str) {
        let (name, arg) = line
            .split_once(char::is_whitespace)
            .map_or((line, ""), |(n, a)| (n, a.trim()));
        match name {
            "help" | "?" => self.push(Block::Output(help_text())),
            "license" => self.push(Block::Output(format!(
                "## Research Harness\n\n{}\n\n{}\n\n{}",
                include_str!("../../../../NOTICE"),
                include_str!("../../../../LICENSE"),
                include_str!("../../../../THIRD_PARTY_NOTICES.md")
            ))),
            "find" => self.open_find(arg),
            "welcome" => self.toggle_guide(),
            "theme" if arg.is_empty() => self.open_themes(),
            "theme" => self.switch_theme(arg),
            "exit" | "quit" | "q" => self.quit = true,
            "swarm" | "team" => match arg {
                "" | "status" => self.swarm_status(),
                "stop" | "cancel" => {
                    let running: Vec<&SwarmJob> = self
                        .swarms
                        .iter()
                        .filter(|j| j.finished.is_none())
                        .collect();
                    for job in &running {
                        job.cancel.cancel();
                    }
                    let count = running.len();
                    // Pending swarm approvals would block its threads; deny them.
                    self.approvals.retain(|(_, _, label)| label.is_none());
                    self.flash(if count == 0 {
                        "no swarm is running".to_string()
                    } else {
                        format!("stopping {count} swarm(s)")
                    });
                }
                "report" => match self.swarms.iter().rev().find_map(|j| match &j.finished {
                    Some(Ok(report)) => Some(report.text.clone()),
                    _ => None,
                }) {
                    Some(text) => self.push(Block::Output(text)),
                    None => self.flash("no swarm report yet"),
                },
                _ => match arg.strip_prefix("demo") {
                    Some(rest) if rest.is_empty() || rest.starts_with(' ') => {
                        let goal = rest.trim();
                        let goal = if goal.is_empty() {
                            "say hello and goodbye"
                        } else {
                            goal
                        };
                        self.start_swarm(goal.to_string(), true);
                    }
                    _ => self.start_swarm(arg.to_string(), false),
                },
            },
            "expand" => self.expanded = !self.expanded,
            "settings" | "config" => self.open_settings(),
            "copy" => {
                let last = self.blocks.iter().rev().find_map(|block| match block {
                    Block::Assistant(text) => Some(text.clone()),
                    _ => None,
                });
                match last {
                    Some(text) => match copy_to_clipboard(&text) {
                        Ok(via) => self.flash(format!(
                            "copied the last reply ({} chars) via {via}",
                            text.chars().count()
                        )),
                        Err(error) => self.notice(Notice::Error, error),
                    },
                    None => self.flash("no reply to copy yet"),
                }
            }
            "view" => match ToolDisplay::parse(arg) {
                Some(mode) => self.set_tool_display(mode),
                None => self.set_tool_display(self.tool_display.next()),
            },
            "clear" | "new" => self.new_session(),
            "cost" | "usage" => {
                let (ctx_tokens, limit) = self.context.unwrap_or((0, 0));
                let suffix = if self.incomplete_usage { "+" } else { "" };
                self.push(Block::Output(format!(
                    "**usage** · {}{suffix} tokens · cost {}\n\ninput {} · output {}\n\n\
                     cache read {} · cache write {}\n\nlast request {} of {} context tokens",
                    self.usage.total(),
                    self.cost_text(),
                    self.usage.total_input(),
                    self.usage.output_tokens,
                    self.usage.cache_read_tokens,
                    self.usage.cache_write_tokens,
                    ctx_tokens,
                    limit
                )));
            }
            "approve" | "approvals" => match arg {
                "ask" => self.set_mode(ApprovalMode::Ask),
                "auto" => self.set_mode(ApprovalMode::Auto),
                "never" => self.set_mode(ApprovalMode::Never),
                _ => self.notice(
                    Notice::Info,
                    format!(
                        "approvals: {} · use /approve ask|auto|never",
                        self.mode().label()
                    ),
                ),
            },
            "tools" => {
                let text = std::process::Command::new(std::env::current_exe().unwrap_or_default())
                    .args(["tools", "-C"])
                    .arg(&self.root)
                    .output()
                    .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
                    .unwrap_or_default();
                self.push(Block::Output(format!("```\n{}\n```", text.trim_end())));
            }
            "memory" | "memories" => self.memory_command(arg),
            "review" => self.open_review(arg),
            "sidebar" => self.toggle_sidebar(),
            "diff" => {
                let run = |args: &[&str]| {
                    std::process::Command::new("git")
                        .arg("-C")
                        .arg(&self.root)
                        .args(args)
                        .output()
                        .map(|out| {
                            let text = String::from_utf8_lossy(&out.stdout).into_owned();
                            if text.trim().is_empty() {
                                String::from_utf8_lossy(&out.stderr).into_owned()
                            } else {
                                text
                            }
                        })
                        .unwrap_or_else(|e| e.to_string())
                };
                let status = run(&["status", "--short"]);
                let stat = run(&["diff", "--stat"]);
                let body = format!("{}\n{}", status.trim_end(), stat.trim_end());
                self.push(Block::Output(if body.trim().is_empty() {
                    "no changes".into()
                } else {
                    format!("```\n{}\n```", body.trim())
                }));
            }
            "model" | "models" => {
                if arg.is_empty() {
                    self.open_model_picker();
                } else {
                    self.set_model(arg.to_string());
                }
            }
            "endpoint" | "provider" => {
                let mut parts = arg.split_whitespace();
                match (parts.next(), parts.next()) {
                    (None, _) => self.open_endpoint_picker(),
                    (Some(name), url) => self.set_endpoint_url(name, url),
                }
            }
            "resume" | "sessions" => self.open_resume_picker(),
            "revert" | "undo" | "rewind" => self.revert(arg),
            "fork" | "branch" => self.fork(),
            "goal" => self.goal_command(arg),
            "hooks" => self.list_hooks(),
            "skills" => self.list_skills(),
            "context" | "ctx" => {
                if self.running {
                    self.flash("wait for the agent to finish (or esc)");
                } else {
                    let _ = self.handles.cmds.send(Cmd::Context);
                }
            }
            "btw" | "aside" => {
                if arg.is_empty() {
                    self.flash("usage: /btw <question>");
                } else if self.running {
                    self.flash("wait for the agent to finish (or esc)");
                } else {
                    self.running = true;
                    self.run_started = Some(Instant::now());
                    self.activity = "Answering aside".into();
                    let _ = self.handles.cmds.send(Cmd::Aside(arg.to_string()));
                }
            }
            "plan" => {
                if arg.is_empty() {
                    self.flash("usage: /plan <task>");
                } else if self.running {
                    self.flash("wait for the agent to finish (or esc)");
                } else {
                    let task = expand_mentions(arg, &self.root);
                    self.start_run(format!("/plan {arg}"), format!("{PLAN_PROMPT}{task}"), true);
                }
            }
            "cua" => self.computer_use(arg),
            "harness" => match arg {
                "" => self.open_harness_picker(),
                "reset" | "default" => self.set_harness(None),
                other => self.set_harness(Some(other.to_string())),
            },
            "improve" | "evolve" => match arg {
                "stop" | "cancel" => self.stop_improve(),
                "init" => self.improve_init(),
                "status" | "board" | "scores" => self.improve_status(),
                "history" | "log" => self.improve_history(),
                "insights" => match crate::evolve::insights(&self.improve_store()) {
                    Ok(text) => self.push(Block::Output(text)),
                    Err(error) => self.notice(Notice::Error, error),
                },
                "rollback" => self.rollback_improvement(),
                _ if arg.starts_with("show ") => self.improve_show(arg[5..].trim()),
                other => match super::improve::Search::parse(other) {
                    Ok(request) => self.start_improve(request),
                    Err(usage) => self.notice(Notice::Warn, usage),
                },
            },
            "key" => self.set_key(arg),
            "login" => self.chatgpt_login(arg),
            "logout" => self.chatgpt_logout(),
            other => {
                if let Some(skill) = self.skills.iter().find(|s| s.name == other).cloned() {
                    self.run_skill(&skill, arg);
                } else {
                    self.notice(
                        Notice::Warn,
                        format!("unknown command /{other} · /help lists commands"),
                    );
                }
            }
        }
    }

    /// Undo the last prompt: restore the workspace checkpoint taken before it and drop that
    /// prompt and everything after it from the conversation. The prompt goes back in the input.
    fn revert(&mut self, arg: &str) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        let count = match arg.trim() {
            "" => 1,
            n => match n.parse::<usize>() {
                Ok(n) if n >= 1 => n,
                _ => {
                    self.flash("usage: /revert [N]  (undo the last N prompts)");
                    return;
                }
            },
        };
        if self.checkpoints.is_empty() {
            self.notice(
                Notice::Info,
                "nothing to revert: no prompt in this session has a checkpoint",
            );
            return;
        }
        let count = count.min(self.checkpoints.len());
        let (commit, events) = self.checkpoints[self.checkpoints.len() - count].clone();
        let store = crate::config::data_dir().join("checkpoints");
        let restored =
            crate::checkpoint::Checkpoints::open(&self.root, &store).and_then(|checkpoints| {
                let stats = checkpoints.line_stats(&commit)?;
                Ok((checkpoints.restore(&commit)?, stats))
            });
        let (changed, (added, removed)) = match restored {
            Ok(result) => result,
            Err(error) => {
                self.notice(Notice::Error, format!("revert failed: {error}"));
                return;
            }
        };
        self.checkpoints.truncate(self.checkpoints.len() - count);
        let path = self.session_file.clone();
        let mut prompt = None;
        if let Ok(mut session) = SessionLog::load(&path) {
            prompt = session.events.get(events..).and_then(|rest| {
                rest.iter().find_map(|event| match &event.kind {
                    EventKind::UserMessage { text } => Some(text.clone()),
                    _ => None,
                })
            });
            session.events.truncate(events);
            if let Err(error) = harness_core::save_session(&session, &path) {
                self.notice(Notice::Error, format!("revert: save session: {error}"));
                return;
            }
        }
        let kept = std::mem::take(&mut self.checkpoints);
        self.resume(&path);
        self.checkpoints = kept;
        if let Some(text) = prompt {
            self.editor.set(&text);
        }
        let files = match changed.len() {
            0 => "no file changes".to_string(),
            1 => format!("restored {} (+{added} -{removed})", changed[0]),
            n => format!("restored {n} files (+{added} -{removed})"),
        };
        let what = if count == 1 {
            "the last prompt".to_string()
        } else {
            format!("the last {count} prompts")
        };
        self.notice(
            Notice::Info,
            format!("reverted {what} · {files} · the first one's text is back in the input"),
        );
    }

    /// Continue in a copy of this conversation; the original stays as it is.
    fn fork(&mut self) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        if !self.session_file.exists() {
            self.flash("nothing to fork yet");
            return;
        }
        let copy = new_session_file(&self.root);
        if let Some(parent) = copy.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(error) = std::fs::copy(&self.session_file, &copy) {
            self.notice(Notice::Error, format!("fork: {error}"));
            return;
        }
        let kept = std::mem::take(&mut self.checkpoints);
        self.resume(&copy);
        self.checkpoints = kept;
        self.notice(
            Notice::Info,
            "forked · you're in a copy now; the original is in /resume",
        );
    }

    fn toggle_sidebar(&mut self) {
        self.sidebar = !self.sidebar;
        self.home_focus = None;
        self.selection = None;
        self.flash(if self.sidebar {
            "Side panels on · shown from 120 columns"
        } else {
            "Side panels off · ctrl+b to show"
        });
    }

    fn jump_prompt(&mut self, forward: bool) {
        let current = self.jump_to.or(self.active_prompt);
        let prompts = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, block)| matches!(block, Block::User(_)).then_some(i));
        let target = if forward {
            prompts
                .into_iter()
                .find(|&index| current.is_none_or(|i| index > i))
        } else {
            prompts
                .rev()
                .find(|&index| current.is_none_or(|i| index < i))
        };
        self.selection = None;
        self.jump_to = target;
        if target.is_none() {
            self.scroll = if forward { 0 } else { usize::MAX };
        }
    }

    fn new_session(&mut self) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        self.session_file = new_session_file(&self.root);
        self.checkpoints.clear();
        self.change_summary = None;
        self.checkpoint_error = None;
        self.review = None;
        let _ = self.handles.cmds.send(Cmd::Reset(
            Box::new(SessionLog::new()),
            self.session_file.clone(),
        ));
        self.blocks.clear();
        self.cache.clear();
        self.jump_to = None;
        self.active_prompt = None;
        self.anchor = None;
        self.usage = Usage::default();
        self.incomplete_usage = false;
        self.context = None;
        self.scroll = 0;
        self.selection = None;
        self.shell_context.clear();
        self.goal = None;
    }

    fn reconfigure(&mut self, spec: EndpointSpec) {
        if self.agent.cua.take().is_some() {
            self.notice(
                Notice::Info,
                "Cua disconnected after a model or provider change. Reconnect with /cua NAME.",
            );
        }
        let profile = spec.profile(None).unwrap_or_else(|_| self.profile.clone());
        self.provider_revision += 1;
        self.models_revision += 1;
        self.spec = spec;
        self.profile = profile;
        self.context = None;
        let mut saved = config::load();
        if saved.endpoint.as_deref() != Some(self.spec.endpoint.as_str()) {
            saved.base_url = None;
        }
        saved.endpoint = Some(self.spec.endpoint.clone());
        saved.model = Some(self.spec.model.clone());
        saved.touch_recent(&config::harness_key(&self.spec.endpoint, &self.spec.model));
        let preset_url = endpoint_presets()
            .into_iter()
            .find(|preset| preset.name == self.spec.endpoint)
            .map(|preset| preset.base_url.to_string());
        if preset_url.as_deref() != Some(self.spec.base_url.as_str()) {
            saved.base_url = Some(self.spec.base_url.clone());
        } else {
            saved.base_url = None;
        }
        if let Err(error) = config::save(&saved) {
            self.notice(
                Notice::Warn,
                format!("Could not save provider settings. {error}"),
            );
        }
        let _ = self.handles.cmds.send(Cmd::Configure(
            Box::new(self.spec.clone()),
            Box::new(self.profile.clone()),
        ));
    }

    /// Switch to `endpoint/model` (or a bare model id on the current endpoint).
    fn choose_model(&mut self, value: &str) {
        match value.split_once('/') {
            Some((endpoint, model))
                if endpoint != self.spec.endpoint
                    && endpoint_presets().iter().any(|p| p.name == endpoint) =>
            {
                self.set_endpoint(endpoint);
                if self.spec.endpoint == endpoint {
                    self.set_model(model.to_string());
                }
            }
            Some((endpoint, model)) if endpoint == self.spec.endpoint => {
                self.set_model(model.to_string());
            }
            _ => self.set_model(value.to_string()),
        }
    }

    fn set_model(&mut self, model: String) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        let mut spec = self.spec.clone();
        spec.model = model;
        self.reconfigure(spec);
        self.probe_window();
        self.notice(
            Notice::Info,
            format!("model: {} ({})", self.spec.model, self.spec.endpoint),
        );
    }

    fn set_endpoint_url(&mut self, name: &str, url: Option<&str>) {
        self.set_endpoint(name);
        if let Some(url) = url
            && self.spec.endpoint == name
        {
            let mut spec = self.spec.clone();
            spec.base_url = url.trim_end_matches('/').to_string();
            self.reconfigure(spec);
            self.notice(Notice::Info, format!("{name} → {}", self.spec.base_url));
        }
    }

    fn set_key(&mut self, key: &str) {
        let key = key.trim();
        if key.is_empty() {
            self.notice(
                Notice::Info,
                "usage: /key YOUR_API_KEY (stored for this endpoint, 0600)",
            );
            return;
        }
        let mut saved = config::load();
        saved
            .keys
            .insert(self.spec.endpoint.clone(), key.to_string());
        if let Err(error) = config::save(&saved) {
            self.notice(Notice::Error, error);
            return;
        }
        let mut spec = self.spec.clone();
        spec.api_key = Some(key.to_string());
        self.reconfigure(spec);
        self.notice(
            Notice::Info,
            format!("key stored for {} (redacted)", self.spec.endpoint),
        );
    }

    fn current_harness(&self) -> crate::agent_cli::AgentArgs {
        self.agent.clone()
    }

    fn computer_use(&mut self, arg: &str) {
        let arg = arg.trim();
        if matches!(arg, "" | "status") {
            let current = self.agent.cua.as_ref().map_or_else(
                || "off".to_owned(),
                |target| target.label(self.agent.read_only),
            );
            self.push(Block::Output(format!(
                "**Computer use** · {current}\n\n\
                 `/cua NAME` gives the model desktop tools only. `/cua view NAME` allows screenshots only. \
                 `/cua with-tools NAME` adds the desktop to your workspace tools. `/cua off` returns to coding.\n\n\
                 The model receives screenshots. Saved desktop calls hide typed text, but messages and key presses can still reveal it. \
                 Use a separate sandbox without secrets. Both viewing and input follow `/approve`.\n\n\
                 Check your local desktops with `cua sb ls`. For a fresh offline desktop, run \
                 `cua sb create ghcr.io/trycua/linux:24.04-slim --on local --name desk --network none --wait desktop` in a terminal."
            )));
            return;
        }
        if arg == "off" {
            if self.running {
                self.interrupt();
            }
            self.agent.cua = None;
            let _ = self.handles.cmds.send(Cmd::Cua(None));
            self.notice(
                Notice::Info,
                "Cua disconnected. This leaves the sandbox untouched.",
            );
            return;
        }
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        if self.agent.no_tools {
            self.notice(
                Notice::Warn,
                "Computer use requires tools. Restart without --no-tools.",
            );
            return;
        }
        let name = match arg.split_once(' ') {
            Some((mode @ ("view" | "with-tools"), name)) => format!("{mode}:{}", name.trim()),
            _ => arg.to_owned(),
        };
        let target = match name
            .parse::<crate::cua::Target>()
            .and_then(|target| crate::cua::binary().map(|_| target))
        {
            Ok(target) => target,
            Err(error) => {
                self.notice(Notice::Warn, error);
                return;
            }
        };
        let label = target.label(self.agent.read_only);
        self.agent.cua = Some(target.clone());
        let _ = self.handles.cmds.send(Cmd::Cua(Some(target)));
        self.notice(Notice::Info, format!(
            "Cua · {label} · Screenshots go to the model. Use /approve ask for confirmation and /cua off to disconnect."
        ));
    }

    fn set_harness(&mut self, choice: Option<String>) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        if let Some(spec) = &choice
            && let Err(error) = harness_core::HarnessConfig::load(spec)
        {
            self.notice(Notice::Error, error);
            return;
        }
        let key = config::harness_key(&self.spec.endpoint, &self.spec.model);
        let mut saved = config::load();
        saved.previous_harness.remove(&key);
        match &choice {
            Some(spec) => {
                saved.harness.insert(key, spec.clone());
            }
            None => {
                saved.harness.remove(&key);
            }
        }
        let _ = config::save(&saved);
        // A command-line --harness no longer pins this session.
        self.agent.harness = None;
        let _ = self.handles.cmds.send(Cmd::Harness(None));
        self.notice(
            Notice::Info,
            format!(
                "harness for {}: {}",
                self.spec.model,
                choice.as_deref().unwrap_or("default")
            ),
        );
    }

    fn open_harness_picker(&mut self) {
        let mut items = vec![
            Item {
                label: "flow".into(),
                detail: "the model decides: one bash tool, meter, self-managed context · default"
                    .into(),
                value: "flow".into(),
                ..Default::default()
            },
            Item {
                label: "guided".into(),
                detail: "typed file tools, prescriptive prompt · for weaker models".into(),
                value: "guided".into(),
                ..Default::default()
            },
        ];
        let root = config::evolve_store(&self.spec.endpoint, &self.spec.model);
        for info in crate::evolve::candidates(&crate::evolve::active_store(&root)) {
            items.push(Item {
                label: info.label(),
                detail: clip(&info.config.notes.replace('\n', " "), 80),
                value: info.config_path.display().to_string(),
                ..Default::default()
            });
        }
        items.push(Item {
            label: "reset".into(),
            detail: "back to this model's default".into(),
            value: "reset".into(),
            ..Default::default()
        });
        let current = self.harness_name.clone();
        let selected = items
            .iter()
            .position(|item| item.label == current || item.label.contains(&format!(" {current} ")))
            .unwrap_or(0);
        self.picker = Some(Picker {
            kind: PickerKind::Harness,
            title: format!("Harness for {}", self.spec.model),
            items,
            filter: String::new(),
            selected,
            loading: false,
            error: None,
            current: Some(self.current_harness().harness_spec(&self.spec)),
        });
    }

    /// Start a background harness search for the current model (Meta-Harness RSI).
    fn start_improve(&mut self, request: super::improve::Search) {
        if self.improve.is_some() && !request.preview {
            self.flash("an improvement run is already going (/improve stop)");
            return;
        }
        let store = config::evolve_store(&self.spec.endpoint, &self.spec.model);
        let suite = match super::improve::Suite::select(&self.root, &store, request.suite) {
            Ok(suite) => suite,
            Err(error) => {
                self.notice(Notice::Error, error);
                return;
            }
        };
        let current = self.current_harness().harness_spec(&self.spec);
        let iterations = request.rounds;
        if request
            .against
            .as_ref()
            .is_some_and(|h| h.mode == harness_core::HarnessMode::Flow)
            && !self.agent.supports_flow()
        {
            self.notice(
                Notice::Warn,
                "The flow harness requires a writable workspace and shell.",
            );
            return;
        }
        if request.preview {
            match harness_core::HarnessConfig::load(&current) {
                Ok(config) => {
                    self.push(Block::Output(suite.preview(&request, &config, &self.agent)))
                }
                Err(error) => self.notice(Notice::Error, error),
            }
            return;
        }
        if let Some(contents) = suite.bundled {
            if !on_path("python3") {
                self.notice(Notice::Warn,
                    "The bundled suite needs python3. Use /improve init to make a project suite with your own checks.");
                return;
            }
            if let Err(error) =
                std::fs::create_dir_all(&store).and_then(|()| std::fs::write(&suite.path, contents))
            {
                self.notice(Notice::Error, format!("save bundled suite · {error}"));
                return;
            }
        }
        let purpose = if request.compare {
            "Every harness gets fresh attempts. Your active harness stays in place.".to_string()
        } else if suite.has_test() {
            format!(
                "{}. A verified winner switches in automatically.",
                crate::plural(iterations, "proposal round")
            )
        } else {
            format!(
                "{}. Scores only because the suite has no held-out tasks.",
                crate::plural(iterations, "proposal round")
            )
        };
        let suite_label = suite.label;
        let mut args: Vec<String> = vec![
            "evolve".into(),
            "--store".into(),
            store.display().to_string(),
            "--suite".into(),
            suite.path.display().to_string(),
            "--runs".into(),
            super::improve::RUNS.to_string(),
            "--jobs".into(),
            if matches!(self.spec.endpoint.as_str(), "local" | "ollama") {
                "1"
            } else {
                "4"
            }
            .into(),
            "--endpoint".into(),
            self.spec.endpoint.clone(),
            "--model".into(),
            self.spec.model.clone(),
            "--base-url".into(),
            self.spec.base_url.clone(),
            "--profile".into(),
            self.profile.id.clone(),
            "--events".into(),
        ];
        if request.compare {
            args.push("--compare".into());
            if let Some(target) = &request.against {
                args.extend(["--seed".into(), target.name.clone()]);
            }
        } else {
            args.extend([
                "--iterations".into(),
                iterations.to_string(),
                "--candidates".into(),
                super::improve::CANDIDATES.to_string(),
            ]);
        }
        args.extend(super::improve::task_flags(&self.agent));
        args.extend(super::improve::auth_flags(&self.spec));
        args.extend(["--incumbent".into(), current.clone()]);
        let control = Arc::new(Mutex::new(SearchControl::default()));
        let tx = self.misc_tx.clone();
        let job_control = Arc::clone(&control);
        std::thread::spawn(move || {
            let result = run_improve(&args, job_control, &tx);
            let _ = tx.send(Misc::ImproveDone(result));
        });
        self.improve = Some(ImproveJob {
            started: Instant::now(),
            status: "starting".into(),
            control,
            store,
            compare: request.compare,
            has_test: false,
            endpoint: self.spec.endpoint.clone(),
            model: self.spec.model.clone(),
            base_url: self.spec.base_url.clone(),
            incumbent: current,
            batch: String::new(),
            decision: None,
            usage: Default::default(),
            split: String::new(),
            phase: String::new(),
            round: None,
            evaluating: None,
            names: BTreeMap::new(),
            reference: None,
            scores: BTreeMap::new(),
            structured: false,
        });
        let mode = if request.compare {
            "Harness comparison"
        } else {
            "Harness search"
        };
        self.push(Block::Output(format!(
            "**{mode}** · `{}` · {suite_label}\n\n\
             {purpose} `/improve status` shows scores. `/improve stop` cancels.",
            self.spec.model
        )));
    }

    fn stop_improve(&mut self) {
        let Some(job) = &mut self.improve else {
            self.notice(Notice::Info, "no improvement run is active");
            return;
        };
        if let Ok(mut control) = job.control.lock() {
            control.stop();
        }
        job.refresh_status();
        self.flash("stopping the improvement run");
    }

    fn finish_improve(&mut self, result: Result<bool, String>) {
        let Some(job) = self.improve.take() else {
            return;
        };
        let elapsed = job.started.elapsed().as_secs();
        let minutes = elapsed / 60;
        let seconds = elapsed % 60;
        if job.control.lock().map_or(true, |control| control.stopped) {
            let usage = job.usage.live_totals();
            let detail = if usage.is_empty() {
                String::new()
            } else {
                format!(" · {usage}")
            };
            self.notice(
                Notice::Info,
                format!("Search stopped. Kept your harness and completed scores{detail}"),
            );
            return;
        }
        match result {
            Ok(true) => {}
            Ok(false) => {
                self.notice(Notice::Warn, "the improvement run stopped before finishing");
                return;
            }
            Err(error) => {
                self.notice(Notice::Error, format!("improvement run failed: {error}"));
                return;
            }
        }
        let store = crate::evolve::active_store(&job.store);
        let infos = crate::evolve::candidates(&store);
        if job.compare {
            if job.batch.is_empty()
                || std::fs::read_to_string(store.join("batch")).ok().as_ref() != Some(&job.batch)
            {
                self.notice(
                    Notice::Warn,
                    "The active study changed. No comparison was applied.",
                );
                return;
            }
            let usage = crate::evolve::last_usage(&store).unwrap_or_default();
            self.push(Block::Output(format!(
                "**Comparison finished** · {minutes}m{seconds:02}s\n\n{usage}"
            )));
            self.push(Block::SearchBoard(super::improve::Board::new(
                &infos,
                &self.improve_reference(),
            )));
            self.push(Block::Output("Your harness is unchanged. `/improve insights` compares tasks. `/improve show <id>` opens the checks.".into()));
            record_improve_history(
                &job.endpoint,
                &job.model,
                minutes,
                serde_json::json!({
                    "compared": infos.len(), "usage": usage,
                }),
            );
            return;
        }
        let current = match harness_core::HarnessConfig::load(&job.incumbent) {
            Ok(harness) => harness,
            Err(error) => {
                self.notice(
                    Notice::Warn,
                    format!("Kept your harness. Could not reload the original · {error}"),
                );
                return;
            }
        };
        let verdict = if job.endpoint != self.spec.endpoint
            || job.model != self.spec.model
            || job.base_url != self.spec.base_url
            || self.current_harness().harness_spec(&self.spec) != job.incumbent
        {
            Err("the model or active harness changed while the search was running".into())
        } else if job.batch.is_empty()
            || std::fs::read_to_string(store.join("batch")).ok().as_ref() != Some(&job.batch)
        {
            Err("the active study changed while the search was running".into())
        } else {
            crate::evolve::choose_adoption(&infos, &current, job.has_test)
                .and_then(|winner| winner.verified(job.decision.as_ref(), &job.batch))
        };
        let mut headline = format!("**Harness search finished** · {minutes}m{seconds:02}s");
        if let Some(summary) = crate::evolve::last_usage(&store) {
            headline.push_str(&format!("\n\n{summary}"));
        }
        let mut text = String::new();
        let outcome = match verdict {
            Ok(adoption) => {
                let changes = infos
                    .iter()
                    .find(|info| info.id == adoption.id)
                    .map(|info| info.config.changes_from(&current))
                    .unwrap_or_default();
                match self.adopt(&adoption, &job.incumbent) {
                    Ok(path) => {
                        text.push_str(&format!(
                            "**Adopted {}** for `{}`. {}\n\nWhat changes for you:\n{}\n\nSaved \
                             to `{}`. New turns use it now. `/improve rollback` restores your previous harness.",
                            adoption.name,
                            self.spec.model,
                            adoption.summary,
                            bullet_changes(&changes),
                            path.display()
                        ));
                        serde_json::json!({
                            "adopted": adoption.name, "candidate": adoption.id,
                            "summary": adoption.summary, "changes": changes,
                            "path": path.display().to_string(),
                        })
                    }
                    Err(error) => {
                        text.push_str(&format!("Could not adopt {}: {error}", adoption.id));
                        serde_json::json!({"kept": current.name, "reason": error})
                    }
                }
            }
            Err(reason) => {
                text.push_str(&format!(
                    "Kept the current harness ({}): {reason}.",
                    current.name
                ));
                serde_json::json!({"kept": current.name, "reason": reason})
            }
        };
        text.push_str("\n\n`/improve show <id>` · `/improve insights` · `/improve history`");
        record_improve_history(&job.endpoint, &job.model, minutes, outcome);
        self.push(Block::Output(headline));
        if !infos.is_empty() {
            self.push(Block::SearchBoard(super::improve::Board::new(
                &infos,
                &self.improve_reference(),
            )));
        }
        self.push(Block::Output(text));
    }

    /// Install a new version first, then atomically switch the per-model pointer.
    /// The previous version remains usable even if copying or saving fails.
    fn adopt(
        &mut self,
        adoption: &crate::evolve::Adoption,
        previous: &str,
    ) -> Result<PathBuf, String> {
        let target = adoption.install(&config::harness_dir())?;
        let key = config::harness_key(&self.spec.endpoint, &self.spec.model);
        let previous = match previous {
            preset if harness_core::HarnessConfig::preset(preset).is_some() => previous.to_owned(),
            path => std::fs::canonicalize(path)
                .map_err(|e| e.to_string())?
                .display()
                .to_string(),
        };
        let mut saved = config::load();
        saved.adopt_harness(key, previous, target.display().to_string());
        config::save(&saved)?;
        self.agent.harness = None;
        let _ = self.handles.cmds.send(Cmd::Harness(None));
        Ok(target)
    }

    fn rollback_improvement(&mut self) {
        if self.running || self.improve.is_some() {
            self.flash("finish the active run before rolling back");
            return;
        }
        let key = config::harness_key(&self.spec.endpoint, &self.spec.model);
        let active = self.agent.harness_spec(&self.spec);
        let mut saved = config::load();
        let result = saved
            .undo_harness(&key, &active)
            .and_then(|previous| config::save(&saved).map(|_| previous));
        match result {
            Ok(previous) => {
                self.agent.harness = None;
                let _ = self.handles.cmds.send(Cmd::Harness(None));
                record_improve_history(
                    &self.spec.endpoint,
                    &self.spec.model,
                    0,
                    serde_json::json!({"restored": previous}),
                );
                self.notice(
                    Notice::Info,
                    format!("Restored {previous} for {}", self.spec.model),
                );
            }
            Err(error) => self.notice(Notice::Warn, error),
        }
    }

    /// Leave background progress in the status line and sidebar. Narrate
    /// milestones in full view only when the chat is idle and at the bottom.
    fn on_improve_event(&mut self, event: serde_json::Value) {
        let Some(job) = self.improve.as_mut() else {
            return;
        };
        job.structured = true;
        let text = |key: &str| {
            event
                .get(key)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string()
        };
        let number = |key: &str| event.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
        let kind = text("type");
        let mut blocks: Vec<Block> = Vec::new();
        if matches!(kind.as_str(), "run" | "proposer") && event.get("tokens").is_some() {
            job.usage.record(
                kind == "proposer",
                number("tokens"),
                event["cost"].as_f64(),
                event["incomplete_usage"].as_bool().unwrap_or(false),
            );
        }
        match kind.as_str() {
            "decision" => job.decision = Some(event.clone()),
            "start" => {
                let tasks: Vec<String> = event["search_tasks"]
                    .as_array()
                    .map(|list| {
                        list.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let held = event["test_tasks"].as_array().map_or(0, Vec::len);
                job.has_test = held > 0;
                job.batch = text("batch");
                job.phase = "starting".into();
                blocks.push(Block::Notice(
                    Notice::Info,
                    format!(
                        "Search tasks: {} ({} each){}. Comparing with your harness, {}.",
                        tasks.join(", "),
                        crate::plural(number("runs") as usize, "run"),
                        if held > 0 {
                            format!(", plus {}", crate::plural(held, "held-out task"))
                        } else {
                            String::new()
                        },
                        text("reference")
                    ),
                ));
            }
            "phase" => {
                job.phase = text("detail");
                job.evaluating = None;
                if let (Some(round), Some(rounds)) =
                    (event["round"].as_u64(), event["rounds"].as_u64())
                {
                    job.round = Some((round, rounds));
                } else {
                    job.round = None;
                }
                if matches!(text("phase").as_str(), "propose" | "confirm" | "test") {
                    blocks.push(Block::Notice(
                        Notice::Info,
                        capitalize_first(&text("detail")),
                    ));
                }
            }
            "candidate" => {
                let id = text("id");
                let name = text("name");
                job.names.insert(id.clone(), name.clone());
                let changes: Vec<String> = event["changes"]
                    .as_array()
                    .map(|list| {
                        list.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                if event["reference"].as_bool() == Some(true) {
                    job.reference = Some(id.clone());
                }
                if matches!(text("origin").as_str(), "proposal" | "probe") {
                    let notes = text("notes");
                    let mut body = format!(
                        "**Trying `{name}`** ({id}) · {} from `{}`",
                        text("policy"),
                        text("parent")
                    );
                    if !notes.trim().is_empty() {
                        body.push_str(&format!("\n\n*Hypothesis:* {}", notes.trim()));
                    }
                    body.push_str(&format!(
                        "\n\nChanges vs your harness:\n{}",
                        bullet_changes(&changes)
                    ));
                    blocks.push(Block::Output(body));
                }
            }
            "evaluate" => {
                let id = text("id");
                let name = job.names.get(&id).cloned().unwrap_or_default();
                job.split = match text("split").as_str() {
                    "confirm" => "confirm",
                    "test" => "held-out",
                    _ => "search",
                }
                .into();
                job.evaluating = Some((id, name, number("total"), 0, 0));
            }
            "run" => {
                if let Some((_, _, _, done, passed)) = job.evaluating.as_mut() {
                    *done += 1;
                    if event["passed"].as_bool() == Some(true) {
                        *passed += 1;
                    }
                }
            }
            "scored" => {
                let id = text("id");
                job.evaluating = None;
                let split = text("split");
                let reference = job
                    .reference
                    .as_ref()
                    .filter(|reference| **reference != id && split == "search")
                    .and_then(|reference| job.scores.get(reference))
                    .cloned();
                if split == "search" {
                    job.scores.insert(id.clone(), event.clone());
                }
                let mut line = format!("`{id}` {} · {}", text("name"), score_summary(&event));
                if split != "search" {
                    line.push_str(&format!(" ({split} run)"));
                }
                if let Some(reference) = reference {
                    line.push_str(&format!(
                        " · vs yours: {}",
                        compare_scores(&event, &reference)
                    ));
                } else if job.reference.as_deref() == Some(id.as_str()) {
                    line.push_str(" · your current harness");
                }
                blocks.push(Block::Output(line));
            }
            "no_proposals" => blocks.push(Block::Notice(
                Notice::Warn,
                if event["probe"].as_bool() == Some(true) {
                    "No model proposal. Using one remaining slot to test a single setting."
                        .to_string()
                } else {
                    "The proposer saved no candidate this round.".to_string()
                },
            )),
            "rejected" => blocks.push(Block::Notice(
                Notice::Warn,
                format!(
                    "Proposal {} rejected before scoring: {}",
                    text("name"),
                    clip(&text("reason"), 200)
                ),
            )),
            "proposer" => {
                if event.get("error").is_some() {
                    blocks.push(Block::Notice(
                        Notice::Warn,
                        format!("The proposer failed: {}", clip(&text("error"), 200)),
                    ));
                } else {
                    let read = event["files_read"].as_array().map_or(0, Vec::len);
                    let summary = text("summary");
                    let mut body = format!(
                        "**Proposer** read {read} file(s) of traces and scores in {} turn(s) ({} \
                         tokens).",
                        number("turns"),
                        harness_tui::glyphs::tokens(number("tokens"))
                    );
                    if !summary.trim().is_empty() {
                        let quoted: Vec<String> = clip(summary.trim(), 1_500)
                            .lines()
                            .map(|line| format!("> {line}"))
                            .collect();
                        body.push_str(&format!("\n\n{}", quoted.join("\n")));
                    }
                    blocks.push(Block::Output(body));
                }
            }
            _ => {}
        }
        job.refresh_status();
        let narrate = self.tool_display == ToolDisplay::Full
            && !self.running
            && self.scroll == 0
            && self.find.is_none()
            && self.editor.text().is_empty();
        for block in blocks {
            if narrate || matches!(block, Block::Notice(Notice::Warn | Notice::Error, _)) {
                self.push(block);
            }
        }
    }

    fn improve_store(&self) -> PathBuf {
        let root = self
            .improve
            .as_ref()
            .map(|job| job.store.clone())
            .unwrap_or_else(|| config::evolve_store(&self.spec.endpoint, &self.spec.model));
        crate::evolve::active_store(&root)
    }

    /// Use the stored config for comparisons. Session-specific limits also
    /// apply to candidates and must not appear as proposed changes.
    fn improve_reference(&self) -> harness_core::HarnessConfig {
        let name = self.agent.harness_spec(&self.spec);
        harness_core::HarnessConfig::load(&name).unwrap_or_default()
    }

    /// `/improve status`: every candidate so far, scored, with the current one marked.
    fn improve_status(&mut self) {
        let store = self.improve_store();
        let infos = crate::evolve::candidates(&store);
        let current = self.improve_reference();
        let text = match &self.improve {
            Some(job) => {
                let elapsed = job.started.elapsed().as_secs();
                format!(
                    "**{}** `{}` · {}m{:02}s · {}",
                    if job.compare {
                        "Comparing"
                    } else {
                        "Improving"
                    },
                    job.model,
                    elapsed / 60,
                    elapsed % 60,
                    job.status
                )
            }
            None => format!("**Harness search** · `{}` · idle", self.spec.model),
        };
        self.push(Block::Output(text));
        if infos.is_empty() && self.improve.is_none() {
            self.notice(
                Notice::Info,
                "No scores yet. Preview the workload with /improve plan.",
            );
        } else {
            self.push(Block::SearchBoard(super::improve::Board::new(
                &infos, &current,
            )));
            self.push(Block::Output(
                "`/improve show <id>` for task results · `/improve insights` for analysis".into(),
            ));
        }
    }

    /// `/improve show <id>`: what a candidate is, what it changes, how each task went, and why
    /// the failures failed.
    fn improve_show(&mut self, id: &str) {
        let store = self.improve_store();
        let infos = crate::evolve::candidates(&store);
        let Some(info) = infos
            .iter()
            .find(|info| info.id == id || info.config.name == id)
        else {
            let ids: Vec<String> = infos.iter().map(|info| info.id.clone()).collect();
            self.flash(format!("no candidate {id}; have: {}", ids.join(", ")));
            return;
        };
        let current = self.improve_reference();
        let mut text = format!("**{}** `{}`", info.id, info.config.name);
        if !info.config.notes.trim().is_empty() {
            text.push_str(&format!("\n\n*Notes:* {}", info.config.notes.trim()));
        }
        text.push_str(&format!(
            "\n\nChanges vs your harness ({}):\n{}",
            current.name,
            bullet_changes(&info.config.changes_from(&current))
        ));
        let mut scripts = Vec::new();
        for kind in ["tools", "hooks"] {
            if let Ok(entries) = std::fs::read_dir(info.config_path.join(kind)) {
                for entry in entries.flatten() {
                    let lines = std::fs::read_to_string(entry.path())
                        .map(|t| t.lines().count())
                        .unwrap_or(0);
                    scripts.push(format!(
                        "`{kind}/{}` ({lines} lines)",
                        entry.file_name().to_string_lossy()
                    ));
                }
            }
        }
        if !scripts.is_empty() {
            text.push_str(&format!("\n\nScripts: {}", scripts.join(", ")));
        }
        for (label, score) in [
            ("Search", &info.search),
            ("Confirmation", &info.confirm),
            ("Held-out", &info.test),
        ] {
            let Some(score) = score else { continue };
            text.push_str(&format!("\n\n{label} runs:\n```\n"));
            for run in &score.runs {
                text.push_str(&format!(
                    "{} {:<24} run {} · {:<10} · {:>2} turns · {:>7} tok · {:>4.0}s\n",
                    if run.passed { "✓" } else { "✗" },
                    clip(&run.task, 24),
                    run.run,
                    clip(&run.end, 10),
                    run.turns,
                    if run.metered() {
                        harness_tui::glyphs::tokens(run.tokens)
                    } else {
                        "—".into()
                    },
                    run.seconds
                ));
            }
            text.push_str("```");
            for run in score.runs.iter().filter(|run| !run.passed).take(3) {
                let Some(log) = crate::evolve::check_path(&info.config_path, run) else {
                    continue;
                };
                if let Ok(body) = std::fs::read_to_string(&log) {
                    text.push_str(&format!(
                        "\n\n**{}** · failed attempt {}\n```\n{}\n```",
                        run.task,
                        run.run,
                        super::improve::check_excerpt(&body)
                    ));
                }
            }
        }
        text.push_str(&format!(
            "\n\nFolder: `{}` (traces in `traces/`, check logs in `checks/`)",
            info.config_path.display()
        ));
        self.push(Block::Output(text));
    }

    /// `/improve history`: every finished search and what it decided.
    fn improve_history(&mut self) {
        let path = config::harness_dir().join("history.jsonl");
        let entries: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect();
        if entries.is_empty() {
            self.notice(
                Notice::Info,
                "No finished searches yet. `/improve` starts one.",
            );
            return;
        }
        let mut text = String::from("**Harness searches** (newest first)\n");
        for entry in entries.iter().rev().take(15) {
            let when = entry["at"]
                .as_u64()
                .map(harness_core::memory::format_time)
                .unwrap_or_default();
            let model = entry["model"].as_str().unwrap_or("");
            let line = match entry["outcome"]["adopted"].as_str() {
                Some(name) => format!(
                    "adopted **{name}** — {}",
                    entry["outcome"]["summary"].as_str().unwrap_or("")
                ),
                None if entry["outcome"]["compared"].is_number() => {
                    format!(
                        "compared {} harnesses · {}",
                        entry["outcome"]["compared"],
                        entry["outcome"]["usage"].as_str().unwrap_or_default()
                    )
                }
                None if entry["outcome"]["restored"].is_string() => {
                    format!(
                        "restored {}",
                        entry["outcome"]["restored"].as_str().unwrap_or_default()
                    )
                }
                None => format!(
                    "kept {} — {}",
                    entry["outcome"]["kept"]
                        .as_str()
                        .unwrap_or("the current harness"),
                    entry["outcome"]["reason"].as_str().unwrap_or("")
                ),
            };
            text.push_str(&format!(
                "\n- {when} · `{model}` · {} min: {line}",
                entry["minutes"].as_u64().unwrap_or(0)
            ));
            if let Some(changes) = entry["outcome"]["changes"].as_array() {
                for change in changes.iter().filter_map(|c| c.as_str()).take(6) {
                    text.push_str(&format!("\n  {}", change.trim_start()));
                }
            }
        }
        self.push(Block::Output(text));
    }

    /// Write a starter task suite for this project.
    fn improve_init(&mut self) {
        let path = self.root.join(".arh").join("suite.jsonl");
        if path.exists() {
            self.notice(
                Notice::Info,
                format!("{} already exists; /improve uses it", path.display()),
            );
            return;
        }
        if let Some(parent) = path.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            self.notice(Notice::Error, error.to_string());
            return;
        }
        match std::fs::write(&path, STARTER_SUITE) {
            Ok(()) => self.push(Block::Output(format!(
                "Wrote `{}`. Each line is a task: a `prompt`, starting `files`, and a `check` \
                 shell command that exits 0 on success. Replace the examples with real tasks \
                 from this project (bugs you fixed, features you added), mark a few as \
                 `\"split\": \"test\"` to hold them out, then run `/improve`.",
                path.display()
            ))),
            Err(error) => self.notice(Notice::Error, error.to_string()),
        }
    }

    fn set_endpoint(&mut self, name: &str) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        let saved = config::load();
        let model = (saved.endpoint.as_deref() == Some(name))
            .then(|| saved.model.clone())
            .flatten();
        let base_url = (saved.endpoint.as_deref() == Some(name))
            .then(|| saved.base_url.clone())
            .flatten();
        let preset = endpoint_presets().into_iter().find(|p| p.name == name);
        let Some(preset) = preset else {
            self.notice(Notice::Warn, format!("unknown endpoint `{name}`"));
            return;
        };
        // Endpoints without a default model get one picked interactively.
        let model = model
            .or_else(|| preset.default_model.map(str::to_string))
            .unwrap_or_else(|| "?".to_string());
        match EndpointSpec::resolve(name, Some(&model), base_url.as_deref(), None, false) {
            Ok(mut spec) => {
                spec.api_key = saved.key_for(name);
                config::attach_chatgpt(&mut spec);
                if spec.protocol == Protocol::ChatGpt
                    && harness_core::chatgpt_auth::load_auth(&config::chatgpt_auth_path()).is_none()
                {
                    // Switching would leave no usable model; stay put until signed in.
                    self.notice(
                        Notice::Warn,
                        "Not signed in to ChatGPT. Type /login first (needs a Plus or Pro plan); \
                         arh switches to the chatgpt endpoint when you are signed in.",
                    );
                    return;
                }
                if let Some(warning) = spec.missing_key() {
                    self.notice(Notice::Warn, warning);
                }
                self.reconfigure(spec);
                if model == "?" {
                    self.open_model_picker();
                } else {
                    self.notice(Notice::Info, format!("endpoint: {} · model: {model}", name));
                }
            }
            Err(error) => self.notice(Notice::Error, error),
        }
    }

    fn set_tool_display(&mut self, mode: ToolDisplay) {
        self.tool_display = mode;
        self.save_ui();
        self.flash(format!("tool calls: {}", mode.label()));
    }

    fn open_themes(&mut self) {
        let items = Scene::ALL
            .into_iter()
            .map(|scene| Item {
                value: scene.name().into(),
                label: scene.name().into(),
                detail: scene.description().into(),
                ..Default::default()
            })
            .collect();
        self.picker = Some(Picker {
            kind: PickerKind::Themes,
            title: "Theme".into(),
            items,
            selected: Scene::ALL
                .iter()
                .position(|&s| s == self.theme.scene)
                .unwrap_or(0),
            current: Some(self.theme.name().into()),
            loading: false,
            error: None,
            filter: String::new(),
        });
    }

    fn switch_theme(&mut self, value: &str) {
        let Some(scene) = Scene::parse(value) else {
            self.flash("Unknown theme · /theme to browse");
            return;
        };
        self.theme = scene.theme();
        self.cache.fill(None);
        self.save_ui();
        self.flash(format!("Theme · {}", scene.name()));
    }

    fn save_ui(&self) {
        let mut saved = config::load();
        saved.ui.theme = Some(self.theme.name().into());
        saved.ui.tools = Some(self.tool_display.label().into());
        saved.ui.animations = Some(self.animations);
        saved.ui.smooth_streaming = Some(self.smooth);
        saved.ui.mouse = Some(self.mouse_capture);
        let _ = config::save(&saved);
    }

    fn open_settings(&mut self) {
        let on = |flag: bool| if flag { "on" } else { "off" };
        let items = vec![
            Item {
                label: format!("Theme: {}", self.theme.name()),
                detail: "Browse colours and preview landscapes".into(),
                value: "theme".into(),
                ..Default::default()
            },
            Item {
                label: format!("Tool calls: {}", self.tool_display.label()),
                detail: "full cards · one line each · collapsed (ctrl+t)".into(),
                value: "tools".into(),
                ..Default::default()
            },
            Item {
                label: format!("Side panels · {}", on(self.sidebar)),
                detail: "Remember this layout for wide terminals (ctrl+b toggles for this session)"
                    .into(),
                value: "panels".into(),
                ..Default::default()
            },
            Item {
                label: format!("Animations: {}", on(self.animations)),
                detail: "Landscape, spinners and tool highlights".into(),
                value: "animations".into(),
                ..Default::default()
            },
            Item {
                label: format!("Smooth streaming: {}", on(self.smooth)),
                detail: "reveal text at a steady pace".into(),
                value: "smooth".into(),
                ..Default::default()
            },
            Item {
                label: format!(
                    "Mouse: {}",
                    if self.mouse_capture {
                        "arh (scroll + select to copy)"
                    } else {
                        "terminal"
                    }
                ),
                detail: "terminal mode keeps native selection; scroll with pgup/pgdn".into(),
                value: "mouse".into(),
                ..Default::default()
            },
            Item {
                label: format!(
                    "Share key with sub-calls: {}",
                    on(config::load().share_key_with_subcalls)
                ),
                detail: "lets `arh -p` sub-agents use your key (visible to the agent's shell)"
                    .into(),
                value: "share_key".into(),
                ..Default::default()
            },
            Item {
                label: format!("Approvals: {}", self.mode().label()),
                detail: "ask · auto · never".into(),
                value: "approve".into(),
                ..Default::default()
            },
            Item {
                label: format!("Expanded tool output: {}", on(self.expanded)),
                detail: "this session (ctrl+o)".into(),
                value: "expand".into(),
                ..Default::default()
            },
        ];
        self.picker = Some(Picker {
            kind: PickerKind::Settings,
            title: "Settings".into(),
            items,
            filter: String::new(),
            selected: 0,
            loading: false,
            error: None,
            current: None,
        });
    }

    fn toggle_setting(&mut self, key: &str) {
        match key {
            "tools" => self.tool_display = self.tool_display.next(),
            "panels" => {
                self.toggle_sidebar();
                let mut saved = config::load();
                saved.ui.panels = Some(self.sidebar);
                let _ = config::save(&saved);
            }
            "animations" => self.animations = !self.animations,
            "smooth" => {
                self.smooth = !self.smooth;
                if !self.smooth {
                    self.streaming.clone_from(&self.stream_buf);
                }
            }
            "approve" => {
                let next = match self.mode() {
                    ApprovalMode::Ask => ApprovalMode::Auto,
                    ApprovalMode::Auto => ApprovalMode::Never,
                    ApprovalMode::Never => ApprovalMode::Ask,
                };
                if let Ok(mut current) = self.handles.mode.lock() {
                    *current = next;
                }
                let mut saved = config::load();
                saved.approve = Some(next.label().into());
                let _ = config::save(&saved);
            }
            "expand" => self.expanded = !self.expanded,
            "mouse" => {
                self.mouse_capture = !self.mouse_capture;
                self.selection = None;
            }
            "share_key" => {
                let mut saved = config::load();
                saved.share_key_with_subcalls = !saved.share_key_with_subcalls;
                let _ = config::save(&saved);
                self.flash("applies to new sessions and after /harness changes");
            }
            _ => {}
        }
        self.save_ui();
    }

    fn open_endpoint_picker(&mut self) {
        let items = endpoint_presets()
            .into_iter()
            .map(|preset| Item {
                label: preset.name.to_string(),
                detail: format!("{} · {}", preset.protocol.label(), preset.base_url),
                value: preset.name.to_string(),
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let selected = items
            .iter()
            .position(|item| item.value == self.spec.endpoint)
            .unwrap_or(0);
        self.picker = Some(Picker {
            kind: PickerKind::Endpoint,
            title: "Endpoints".into(),
            items,
            filter: String::new(),
            selected,
            loading: false,
            error: None,
            current: Some(self.spec.endpoint.clone()),
        });
    }

    fn open_model_picker(&mut self) {
        self.models_revision += 1;
        let revision = self.models_revision;
        self.picker = Some(Picker {
            kind: PickerKind::Model,
            title: format!("Models · {}", self.spec.endpoint),
            items: Vec::new(),
            filter: String::new(),
            selected: 0,
            loading: true,
            error: None,
            current: Some(config::harness_key(&self.spec.endpoint, &self.spec.model)),
        });
        let spec = self.spec.clone();
        let tx = self.misc_tx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(Misc::Models(revision, list_models(&spec)));
        });
    }

    fn open_resume_picker(&mut self) {
        let items = recent_sessions(&self.root, 40);
        self.picker = Some(Picker {
            kind: PickerKind::Resume,
            title: "Resume a session".into(),
            error: items
                .is_empty()
                .then(|| "no saved sessions yet".to_string()),
            items,
            filter: String::new(),
            selected: 0,
            loading: false,
            current: Some(self.session_file.display().to_string()),
        });
    }

    fn picker_key(&mut self, key: KeyEvent) {
        let Some(picker) = self.picker.as_mut() else {
            return;
        };
        let count = picker.visible().len();
        match key.code {
            KeyCode::Esc => self.picker = None,
            KeyCode::Tab if picker.kind == PickerKind::Model => self.open_endpoint_picker(),
            KeyCode::Left | KeyCode::Right if picker.kind == PickerKind::Model => {
                let up = key.code == KeyCode::Right;
                let visible = picker.visible();
                let Some(value) = visible.get(picker.selected).map(|item| item.value.clone())
                else {
                    return;
                };
                let mut saved = config::load();
                let level = saved
                    .effort
                    .get(&value)
                    .and_then(|e| config::EFFORTS.iter().position(|x| x == e));
                // default <-> low <-> ... <-> max
                let next = match (level, up) {
                    (None, true) => Some(0),
                    (None, false) => None,
                    (Some(i), true) => Some((i + 1).min(config::EFFORTS.len() - 1)),
                    (Some(0), false) => None,
                    (Some(i), false) => Some(i - 1),
                };
                match next {
                    Some(i) => {
                        saved
                            .effort
                            .insert(value.clone(), config::EFFORTS[i].to_string());
                    }
                    None => {
                        saved.effort.remove(&value);
                    }
                }
                let _ = config::save(&saved);
                for item in picker.items.iter_mut().filter(|item| item.value == value) {
                    item.effort = Some(next);
                }
                // Check the level against the server in the background.
                if let Some(level) = next.map(|i| config::EFFORTS[i].to_string()) {
                    let spec = self.spec.clone();
                    let tx = self.misc_tx.clone();
                    let key = value.clone();
                    if key.starts_with(&format!("{}/", spec.endpoint)) {
                        std::thread::spawn(move || {
                            let result = probe_effort(&spec, &level);
                            let _ = tx.send(Misc::EffortProbe { key, level, result });
                        });
                    }
                }
                if value == config::harness_key(&self.spec.endpoint, &self.spec.model) {
                    // Rebuild so the live session sends the new effort.
                    let _ = self
                        .handles
                        .cmds
                        .send(Cmd::Harness(self.agent.harness.clone()));
                }
            }
            KeyCode::Char('p')
                if picker.kind == PickerKind::Model
                    && key.modifiers.contains(KeyModifiers::ALT) =>
            {
                let visible = picker.visible();
                if let Some(value) = visible.get(picker.selected).map(|item| item.value.clone()) {
                    let mut saved = config::load();
                    if saved.pinned.contains(&value) {
                        saved.pinned.retain(|entry| entry != &value);
                    } else {
                        saved.pinned.push(value.clone());
                    }
                    let _ = config::save(&saved);
                    let listed: Vec<Item> = picker
                        .items
                        .iter()
                        .filter(|item| {
                            item.section.as_deref() != Some("Pinned")
                                && item.section.as_deref() != Some("Recently used")
                        })
                        .cloned()
                        .collect();
                    picker.items = model_sections(&self.spec, &listed, &saved);
                    picker.selected = picker
                        .visible()
                        .iter()
                        .position(|item| item.value == value)
                        .unwrap_or(0);
                }
            }
            KeyCode::Tab if picker.kind == PickerKind::Endpoint => self.open_model_picker(),
            KeyCode::PageUp => picker.selected = picker.selected.saturating_sub(8),
            KeyCode::PageDown => {
                picker.selected = (picker.selected + 8).min(count.saturating_sub(1))
            }
            KeyCode::Home => picker.selected = 0,
            KeyCode::End => picker.selected = count.saturating_sub(1),
            KeyCode::Up => {
                picker.selected = picker
                    .selected
                    .checked_sub(1)
                    .unwrap_or(count.saturating_sub(1));
            }
            KeyCode::Down => {
                if count > 0 {
                    picker.selected = (picker.selected + 1) % count;
                }
            }
            KeyCode::Backspace => {
                picker.filter.pop();
                picker.selected = 0;
            }
            KeyCode::Char(ch) => {
                picker.filter.push(ch);
                picker.selected = 0;
            }
            KeyCode::Enter => {
                let kind = picker.kind;
                let choice = picker
                    .visible()
                    .get(picker.selected)
                    .map(|item| item.value.clone())
                    // A typed model id that the endpoint did not list is still usable.
                    .or_else(|| {
                        (kind == PickerKind::Model && !picker.filter.trim().is_empty())
                            .then(|| picker.filter.trim().to_string())
                    });
                if choice.is_some() {
                    self.picker = None;
                }
                if let Some(value) = choice {
                    match kind {
                        PickerKind::Themes => self.switch_theme(&value),
                        PickerKind::Settings if value == "theme" => self.open_themes(),
                        PickerKind::Model => self.choose_model(&value),
                        PickerKind::Endpoint => self.set_endpoint(&value),
                        PickerKind::Resume => self.resume(Path::new(&value)),
                        PickerKind::Harness if value == "reset" => self.set_harness(None),
                        PickerKind::Harness => self.set_harness(Some(value)),
                        PickerKind::Settings => {
                            self.toggle_setting(&value);
                            self.open_settings();
                            if let Some(picker) = self.picker.as_mut() {
                                picker.selected = picker
                                    .items
                                    .iter()
                                    .position(|item| item.value == value)
                                    .unwrap_or(0);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn resume(&mut self, path: &Path) {
        if self.running {
            self.flash("interrupt the agent first (esc)");
            return;
        }
        let session = match SessionLog::load(path) {
            Ok(session) => session,
            Err(error) => {
                self.notice(Notice::Error, error);
                return;
            }
        };
        // Checkpoints index this session's events; another session's don't line up.
        self.checkpoints.clear();
        self.change_summary = None;
        self.checkpoint_error = None;
        self.review = None;
        self.blocks.clear();
        self.cache.clear();
        self.jump_to = None;
        self.active_prompt = None;
        self.anchor = None;
        self.selection = None;
        self.shell_context.clear();
        self.goal = None;
        self.incomplete_usage = false;
        self.replaying = true;
        for event in &session.events {
            self.apply_event(event);
        }
        self.replaying = false;
        for (index, block) in self.blocks.iter_mut().enumerate() {
            if let Block::Tool(tool) = block
                && tool.state == ToolState::Running
            {
                tool.finish(ToolState::Denied, "not run");
                self.cache[index] = None;
            }
        }
        self.usage = session.usage_totals();
        self.session_file = path.to_path_buf();
        self.scroll = 0;
        let name = path
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        self.notice(
            Notice::Info,
            format!("resumed session {name} · {} events", session.len()),
        );
        let _ = self
            .handles
            .cmds
            .send(Cmd::Reset(Box::new(session), path.to_path_buf()));
    }

    fn index_files(&mut self) {
        self.index_revision += 1;
        let revision = self.index_revision;
        let root = self.root.clone();
        let tx = self.misc_tx.clone();
        std::thread::spawn(move || {
            let mut files = Vec::new();
            walk_files(&root, &root, &mut files);
            files.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            let branch = std::process::Command::new("git")
                .current_dir(root)
                .args(["symbolic-ref", "--short", "--quiet", "HEAD"])
                .output()
                .ok()
                .filter(|output| output.status.success())
                .and_then(|output| String::from_utf8(output.stdout).ok())
                .map(|name| name.trim().to_string())
                .filter(|name| !name.is_empty() && !name.chars().any(char::is_control));
            let _ = tx.send(Misc::Files(revision, files, branch));
        });
    }
}

impl ApprovalMode {
    pub fn label(self) -> &'static str {
        match self {
            ApprovalMode::Ask => "ask",
            ApprovalMode::Auto => "auto",
            ApprovalMode::Never => "never",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "ask" => Some(Self::Ask),
            "auto" => Some(Self::Auto),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

const PLAN_PROMPT: &str = "Plan this task before changing anything. Investigate as much as \
you need (read files, run commands that don't modify anything), but do not edit, create, or \
delete files yet. Reply with a short numbered plan, the files you expect to touch, risks, and \
any questions. I'll reply to go ahead or adjust.\n\nTask: ";

fn help_text() -> String {
    let mut text = String::from("**Commands**\n\n");
    for (name, detail) in COMMANDS {
        text.push_str(&format!("- `{name}` {detail}\n"));
    }
    text.push_str(
        "\n**Keys**\n\n\
         - `enter` send · `shift+enter`/`alt+enter`/`ctrl+j` or a trailing `\\` for a new line\n\
         - `esc` interrupt the agent · a message sent while it works reaches it at its next step\n\
         - `↑`/`↓` history · `pgup`/`pgdn` or `shift+↑/↓` scroll · mouse wheel scrolls\n\
         - `alt+↑/↓` jump between prompts · `ctrl+b` toggle panels · `ctrl+f` find · `ctrl+r` review\n\
         - `@` attach a file · `/` commands · `ctrl+o` expand tool output\n\
         - `!command` runs it yourself; its output goes to the agent with your next message\n\
         - approvals: `y` once · `a` always (this tool or program) · `n` deny\n\
         - `ctrl+c` clear input / interrupt / quit (twice) · `ctrl+d` quit\n",
    );
    text
}

/// A starter suite for `/improve init`: shell-only checks so it works on any machine.
const STARTER_SUITE: &str = r#"// One task per line. prompt: what to ask; files: starting files; check: exits 0 on success.
// Mark some tasks "split": "test" so the search is judged on work it never saw.
{"id": "greeting", "split": "search", "editable_files": ["hello.sh"], "prompt": "Create hello.sh that prints exactly: hello, world", "files": {}, "check": "test \"$(sh hello.sh)\" = \"hello, world\""}
{"id": "fix-config", "split": "search", "editable_files": ["settings.ini"], "prompt": "In settings.ini set port to 8080 and keep everything else.", "files": {"settings.ini": "[server]\nhost=0.0.0.0\nport=3000\nworkers=4\n"}, "check": "grep -qx 'port=8080' settings.ini && grep -qx 'workers=4' settings.ini && grep -qx 'host=0.0.0.0' settings.ini"}
{"id": "count-lines", "split": "test", "editable_files": ["COUNT"], "prompt": "Write the number of non-empty lines in notes.txt to COUNT.", "files": {"notes.txt": "a\n\nb\nc\n\n"}, "check": "test \"$(tr -d '[:space:]' < COUNT)\" = 3"}
"#;

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join(program).is_file()))
}

fn bullet_changes(changes: &[String]) -> String {
    if changes.is_empty() {
        return "- nothing (behaves the same as your harness)".into();
    }
    changes
        .iter()
        .map(|change| {
            if change.starts_with("  ") {
                format!("  {}", change.trim_start())
            } else {
                format!("- {change}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `83% (10/12) · 7.4k tok/solved · task ✓✓ · …` from a `scored` event.
fn score_summary(event: &serde_json::Value) -> String {
    let rate = event["pass_rate"].as_f64().unwrap_or(0.0);
    let attempts = event["attempts"].as_u64().unwrap_or(0);
    let passed = (rate * attempts as f64).round() as u64;
    let tps = event["tokens_per_success"]
        .as_f64()
        .map_or("—".to_string(), |t| harness_tui::glyphs::tokens(t as u64));
    let tasks: Vec<String> = event["tasks"]
        .as_object()
        .map(|map| {
            map.iter()
                .map(|(task, marks)| format!("{task} {}", marks.as_str().unwrap_or("")))
                .collect()
        })
        .unwrap_or_default();
    format!(
        "**{:.0}%** ({passed}/{attempts}) · {tps} tok/solved · {}",
        rate * 100.0,
        tasks.join(" · ")
    )
}

/// `+17 pts, 61% fewer tokens` between two `scored` events.
fn compare_scores(event: &serde_json::Value, reference: &serde_json::Value) -> String {
    let rate = |v: &serde_json::Value| v["pass_rate"].as_f64().unwrap_or(0.0) * 100.0;
    let delta = rate(event) - rate(reference);
    let mut parts = vec![if delta.abs() < 0.5 {
        "same pass rate".to_string()
    } else {
        format!("{delta:+.0} pts")
    }];
    if let (Some(mine), Some(theirs)) = (
        event["tokens_per_success"].as_f64(),
        reference["tokens_per_success"].as_f64(),
    ) && theirs > 0.0
    {
        let change = (mine - theirs) / theirs * 100.0;
        parts.push(if change <= 0.0 {
            format!("{:.0}% fewer tokens", -change)
        } else {
            format!("{change:.0}% more tokens")
        });
    }
    parts.join(", ")
}

fn capitalize_first(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Append a finished search's decision to `<data>/harness/history.jsonl`.
fn record_improve_history(endpoint: &str, model: &str, minutes: u64, outcome: serde_json::Value) {
    use std::io::Write;
    let dir = config::harness_dir();
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("history.jsonl"))
    {
        let entry = serde_json::json!({
            "at": harness_core::unix_now(),
            "endpoint": endpoint,
            "model": model,
            "minutes": minutes,
            "outcome": outcome,
        });
        let _ = writeln!(file, "{entry}");
    }
}

/// Run `arh evolve` as a child process, forwarding progress lines. Returns whether it exited
/// cleanly.
fn run_improve(
    args: &[String],
    control: Arc<Mutex<SearchControl>>,
    tx: &Sender<Misc>,
) -> Result<bool, String> {
    use std::io::BufRead;
    use std::process::{Command, Stdio};
    let exe = std::env::current_exe().map_err(|e| format!("locate arh: {e}"))?;
    if control.lock().map_or(true, |c| c.stopped) {
        return Ok(false);
    }
    let mut child = Command::new(exe)
        .args(args)
        .env("ARH_IMPROVE_CONTROL", "stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("start search: {e}"))?;
    let pipe = child.stdin.take();
    if let Ok(mut state) = control.lock()
        && !state.stopped
    {
        state.pipe = pipe;
    } else {
        drop(pipe);
    }
    drop(control);
    let stderr = child.stderr.take();
    let err_tx = tx.clone();
    let reader = std::thread::spawn(move || {
        if let Some(stderr) = stderr {
            let mut why = None;
            for line in std::io::BufReader::new(stderr)
                .lines()
                .map_while(Result::ok)
            {
                let line = line.trim().to_string();
                if !line.is_empty() {
                    if let Some(error) = line.strip_prefix("error: ") {
                        why = Some(clip(error, 360));
                    }
                    let _ = err_tx.send(Misc::Improve(line));
                }
            }
            return why;
        }
        None
    });
    if let Some(stdout) = child.stdout.take() {
        for line in std::io::BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
        {
            if let Ok(event) = serde_json::from_str::<serde_json::Value>(&line)
                && event.get("type").is_some()
            {
                let _ = tx.send(Misc::ImproveEvent(event));
            }
        }
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let reason = reader.join().ok().flatten();
    if !status.success()
        && let Some(reason) = reason
    {
        return Err(reason);
    }
    Ok(status.success())
}

/// The part of `text` between display columns `from` and `to`.
pub fn columns(text: &str, from: usize, to: usize) -> String {
    use unicode_width::UnicodeWidthChar;
    let mut out = String::new();
    let mut column = 0;
    for ch in text.chars() {
        let w = ch.width().unwrap_or(0);
        if column >= from && column < to {
            out.push(ch);
        }
        column += w;
        if column >= to {
            break;
        }
    }
    out
}

/// Put text on the system clipboard: pbcopy, wl-copy, or xclip when present, otherwise the
/// terminal's OSC 52 escape (works over SSH in most modern terminals). Returns the method.
pub fn copy_to_clipboard(text: &str) -> Result<&'static str, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let tools: &[(&str, &[&str])] = &[
        ("pbcopy", &[]),
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
    ];
    for (tool, args) in tools {
        let Ok(mut child) = Command::new(tool)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        if child.wait().is_ok_and(|status| status.success()) {
            return Ok(tool);
        }
    }
    let mut stdout = std::io::stdout();
    write!(stdout, "\x1b]52;c;{}\x07", base64(text.as_bytes()))
        .and_then(|()| stdout.flush())
        .map_err(|e| e.to_string())?;
    Ok("OSC 52")
}

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(TABLE[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Character positions in `candidate` that a subsequence match of `query` uses.
pub fn fuzzy_positions(query: &str, candidate: &str) -> Vec<usize> {
    let query: Vec<char> = query.to_lowercase().chars().collect();
    let mut positions = Vec::new();
    let mut next = 0;
    for (index, ch) in candidate.to_lowercase().chars().enumerate() {
        if next < query.len() && ch == query[next] {
            positions.push(index);
            next += 1;
        }
    }
    if next == query.len() {
        positions
    } else {
        Vec::new()
    }
}

/// Subsequence match; higher is better. Rewards contiguous runs and matches after `/`.
pub fn fuzzy_score(query: &str, candidate: &str) -> Option<i64> {
    if query.is_empty() {
        return Some(0);
    }
    let candidate: Vec<char> = candidate.chars().collect();
    let mut score = 0i64;
    let mut position = 0usize;
    let mut previous: Option<usize> = None;
    for qc in query.chars() {
        let found = candidate[position..].iter().position(|&c| c == qc)?;
        let index = position + found;
        score += 10;
        if previous == Some(index.wrapping_sub(1)) {
            score += 15;
        }
        if index == 0 || matches!(candidate[index - 1], '/' | '_' | '-' | '.' | ' ') {
            score += 8;
        }
        score -= found as i64;
        previous = Some(index);
        position = index + 1;
    }
    Some(score - candidate.len() as i64 / 8)
}

/// Append the contents of `@path` mentions that name workspace files.
pub fn expand_mentions(text: &str, root: &Path) -> String {
    let mut attachments = String::new();
    let mut seen = Vec::new();
    for word in text.split_whitespace() {
        let Some(raw) = word.strip_prefix('@') else {
            continue;
        };
        let raw = raw.trim_end_matches([',', '.', ';', ':', ')', '?', '!']);
        if raw.is_empty() || seen.contains(&raw) {
            continue;
        }
        let path = root.join(raw);
        let Ok(canonical) = path.canonicalize() else {
            continue;
        };
        let Ok(root) = root.canonicalize() else {
            continue;
        };
        if !canonical.starts_with(&root) || !canonical.is_file() {
            continue;
        }
        if std::fs::metadata(&canonical).is_ok_and(|m| m.len() > MAX_ATTACH_BYTES) {
            attachments.push_str(&format!(
                "\n\n<file path=\"{raw}\">[too large to attach; use read_file]</file>"
            ));
            seen.push(raw);
            continue;
        }
        if let Ok(content) = std::fs::read_to_string(&canonical) {
            attachments.push_str(&format!("\n\n<file path=\"{raw}\">\n{content}\n</file>"));
            seen.push(raw);
        }
    }
    format!("{text}{attachments}")
}

/// The user's words without attached file bodies, for display.
pub fn strip_attachments(text: &str) -> String {
    match text.find("\n\n<file path=") {
        Some(index) => text[..index].to_string(),
        None => text.to_string(),
    }
}

fn walk_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    const SKIP: &[&str] = &[
        "target",
        "node_modules",
        "dist",
        "build",
        "__pycache__",
        "venv",
    ];
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= 20_000 {
            return;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') || SKIP.contains(&name.as_ref()) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            walk_files(root, &path, out);
        } else if kind.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

impl App {
    /// `/memory`: earlier sessions of this project are its memory (searchable by the agent).
    fn memory_command(&mut self, arg: &str) {
        let dir = sessions_for(&self.root);
        let (verb, rest) = arg.split_once(' ').unwrap_or((arg, ""));
        let rest = rest.trim();
        match verb {
            "" | "status" | "list" => {
                let files = harness_core::memory::session_files(&dir);
                if files.is_empty() {
                    self.notice(
                        Notice::Info,
                        "Memory is empty. Every session in this project is archived when it's \
                         saved, and the agent can search it later.",
                    );
                    return;
                }
                let bytes: u64 = files
                    .iter()
                    .filter_map(|path| std::fs::metadata(path).ok())
                    .map(|meta| meta.len())
                    .sum();
                let mut text = format!(
                    "**Project memory** · {} session(s) · {:.1} MB · `{}`\n\n\
                     The agent searches it with `recall` (guided) or `arh recall` and plain-text \
                     files at `$ARH_ARCHIVE` (any harness). Turns dropped by compaction stay \
                     there too.\n\n",
                    files.len(),
                    bytes as f64 / 1_048_576.0,
                    dir.display()
                );
                for path in files.iter().take(8) {
                    let name = harness_core::memory::session_name(path);
                    let first = first_user_message(path).unwrap_or_else(|| "(empty)".into());
                    let current = if *path == self.session_file {
                        " · current"
                    } else {
                        ""
                    };
                    text.push_str(&format!(
                        "- `{name}`{current} — {}\n",
                        clip(&first.replace('\n', " "), 70)
                    ));
                }
                if files.len() > 8 {
                    text.push_str(&format!("- … {} more\n", files.len() - 8));
                }
                text.push_str(
                    "\n`/memory search <query>` · `/memory forget <session>` · `/memory clear`",
                );
                self.push(Block::Output(text));
            }
            "search" | "find" => {
                if rest.is_empty() {
                    self.flash("usage: /memory search <query>");
                    return;
                }
                let found = harness_core::recall(&dir, rest, 6, 2_500);
                self.push(Block::Output(format!("```\n{found}\n```")));
            }
            "forget" | "rm" => {
                if rest.is_empty() {
                    self.flash("usage: /memory forget <session> (see /memory for names)");
                    return;
                }
                let matches: Vec<PathBuf> = harness_core::memory::session_files(&dir)
                    .into_iter()
                    .filter(|path| harness_core::memory::session_name(path).starts_with(rest))
                    .collect();
                match matches.as_slice() {
                    [] => self.notice(Notice::Warn, format!("no session named {rest}")),
                    [path] if *path == self.session_file => self.notice(
                        Notice::Warn,
                        "that's the current session; /clear first, then forget it",
                    ),
                    [path] => {
                        let _ = std::fs::remove_file(path.with_extension("md"));
                        match std::fs::remove_file(path) {
                            Ok(()) => self.notice(
                                Notice::Info,
                                format!(
                                    "forgot {} (it's gone from memory and /resume)",
                                    harness_core::memory::session_name(path)
                                ),
                            ),
                            Err(error) => {
                                self.notice(Notice::Error, format!("forget failed: {error}"))
                            }
                        }
                    }
                    _ => self.notice(
                        Notice::Warn,
                        format!(
                            "{} sessions start with {rest}; be more specific",
                            matches.len()
                        ),
                    ),
                }
            }
            "clear" => {
                if rest != "confirm" {
                    self.notice(
                        Notice::Warn,
                        "This deletes every saved session of this project except the current \
                         one (memory and /resume). Type `/memory clear confirm` to do it.",
                    );
                    return;
                }
                let mut removed = 0;
                for path in harness_core::memory::session_files(&dir) {
                    if path == self.session_file {
                        continue;
                    }
                    let _ = std::fs::remove_file(path.with_extension("md"));
                    if std::fs::remove_file(&path).is_ok() {
                        removed += 1;
                    }
                }
                self.notice(Notice::Info, format!("forgot {removed} session(s)"));
            }
            other => self.flash(format!(
                "unknown /memory {other}: try /memory, search, forget, clear"
            )),
        }
    }
}

impl App {
    /// `/login`: Sign in with ChatGPT (OpenAI's documented flow for open-source local apps), so
    /// the `chatgpt` endpoint runs on the user's Plus/Pro plan. Opens the browser; the callback
    /// lands on a 127.0.0.1 listener; tokens are stored with mode 0600 and never shown.
    fn chatgpt_login(&mut self, arg: &str) {
        if !arg.is_empty() && arg != "chatgpt" {
            self.flash("usage: /login (signs in with ChatGPT) · API keys: /key");
            return;
        }
        let identity = match harness_core::chatgpt_auth::host_identity(&config::chatgpt_host_path())
        {
            Ok(identity) => identity,
            Err(error) => {
                self.notice(Notice::Error, error);
                return;
            }
        };
        let hint = harness_core::chatgpt_auth::load_auth(&config::chatgpt_auth_path())
            .and_then(|auth| auth.email);
        let pending =
            match harness_core::chatgpt_auth::begin_login(&identity, "arh", hint.as_deref()) {
                Ok(pending) => pending,
                Err(error) => {
                    self.notice(Notice::Error, error);
                    return;
                }
            };
        let opened = open_in_browser(&pending.url);
        self.push(Block::Output(format!(
            "**Continue with ChatGPT** — {} Approve arh and allow it to use your ChatGPT plan. \
             Waiting up to 5 minutes.\n\nIf the browser did not open, visit:\n```\n{}\n```",
            if opened {
                "a browser tab is open."
            } else {
                "open the link below."
            },
            pending.url
        )));
        let tx = self.misc_tx.clone();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pending.finish(std::time::Duration::from_secs(300))
            }))
            .unwrap_or_else(|_| {
                Err(
                    "the sign-in hit an internal error (details in ~/.local/share/arh/crash.log)"
                        .into(),
                )
            })
            .and_then(|auth| {
                let mut identity = identity;
                identity.client_id = Some(auth.client_id.clone());
                harness_core::chatgpt_auth::write_private(&config::chatgpt_host_path(), &identity)?;
                harness_core::chatgpt_auth::write_private(&config::chatgpt_auth_path(), &auth)?;
                Ok((auth.account_label(), auth.plan_usage()))
            });
            let _ = tx.send(Misc::Login(result));
        });
    }

    fn finish_login(&mut self, result: Result<(String, bool), String>) {
        match result {
            Ok((account, true)) => {
                self.notice(
                    Notice::Info,
                    format!(
                        "Signed in as {account}; ChatGPT plan usage is on. Switching to the \
                         chatgpt endpoint (usage: chatgpt.com/settings/usage)."
                    ),
                );
                self.set_endpoint("chatgpt");
            }
            Ok((account, false)) => self.notice(
                Notice::Warn,
                format!(
                    "Signed in as {account}, but plan usage was not granted, so arh cannot run \
                     on your ChatGPT plan. /login again and allow it, or use an API key (/key)."
                ),
            ),
            Err(error) => self.notice(Notice::Error, format!("ChatGPT sign-in failed: {error}")),
        }
    }

    /// `/logout`: revoke the session and delete the stored tokens (the host identity stays, so
    /// signing in again reuses the same registered client).
    fn chatgpt_logout(&mut self) {
        let path = config::chatgpt_auth_path();
        let Some(auth) = harness_core::chatgpt_auth::load_auth(&path) else {
            self.notice(Notice::Info, "Not signed in to ChatGPT.");
            return;
        };
        let _ = std::fs::remove_file(&path);
        let label = auth.account_label();
        match harness_core::chatgpt_auth::revoke(&auth) {
            Ok(()) => self.notice(
                Notice::Info,
                format!("Signed out {label} and revoked the session."),
            ),
            Err(error) => self.notice(
                Notice::Warn,
                format!("Signed out {label} locally; revoking at OpenAI failed ({error})."),
            ),
        }
    }
}

/// Open a URL in the default browser. Returns whether a browser command ran.
fn open_in_browser(url: &str) -> bool {
    let command = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(command)
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Sessions live under a directory per workspace, so `--continue` resumes this project's chat.
pub fn sessions_for(root: &Path) -> PathBuf {
    config::project_sessions(root)
}

pub fn new_session_file(root: &Path) -> PathBuf {
    let stamp = chrono_stamp();
    sessions_for(root).join(format!("{stamp}-{}.jsonl", new_id("s")))
}

fn chrono_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

/// Most recent sessions, newest first, labelled by their first user message.
pub fn recent_sessions(root: &Path, limit: usize) -> Vec<Item> {
    let Ok(entries) = std::fs::read_dir(sessions_for(root)) else {
        return Vec::new();
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "jsonl"))
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .collect();
    files.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    files
        .into_iter()
        .take(limit)
        .map(|(modified, path)| {
            let first = first_user_message(&path).unwrap_or_else(|| "(empty)".into());
            let ago = modified
                .elapsed()
                .map(|d| harness_tui::glyphs::age_ms(d.as_millis()))
                .unwrap_or_default();
            Item {
                label: clip(&first.replace('\n', " "), 70),
                detail: format!("{ago} ago"),
                value: path.display().to_string(),
                ..Default::default()
            }
        })
        .collect()
}

fn first_user_message(path: &Path) -> Option<String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).ok()?;
    for line in std::io::BufReader::new(file).lines().map_while(Result::ok) {
        if !line.contains("\"user_message\"") {
            continue;
        }
        let event: Event = serde_json::from_str(&line).ok()?;
        if let EventKind::UserMessage { text } = event.kind {
            return Some(strip_attachments(&text));
        }
    }
    None
}

/// One tiny request with a reasoning-effort level, without the fallback, to see whether the
/// server accepts it.
fn probe_effort(spec: &EndpointSpec, level: &str) -> Result<bool, String> {
    use std::io::Write;
    let model = spec.model.clone();
    let (url, body, header) = match spec.protocol {
        Protocol::OpenAiCompatible => (
            format!("{}/chat/completions", spec.base_url.trim_end_matches('/')),
            serde_json::json!({
                "model": model, "max_tokens": 1, "reasoning_effort": level,
                "messages": [{"role": "user", "content": "ok"}]
            }),
            spec.api_key
                .clone()
                .or_else(|| {
                    spec.api_key_env
                        .as_deref()
                        .and_then(|e| std::env::var(e).ok())
                })
                .map(|key| format!("Authorization: Bearer {key}")),
        ),
        Protocol::Anthropic => (
            format!("{}/v1/messages", spec.base_url.trim_end_matches('/')),
            serde_json::json!({
                "model": model, "max_tokens": 16, "output_config": {"effort": level},
                "messages": [{"role": "user", "content": "ok"}]
            }),
            spec.api_key
                .clone()
                .or_else(|| {
                    spec.api_key_env
                        .as_deref()
                        .and_then(|e| std::env::var(e).ok())
                })
                .map(|key| format!("x-api-key: {key}\nanthropic-version: 2023-06-01")),
        ),
        _ => return Ok(false),
    };
    let mut command = std::process::Command::new("curl");
    command
        .args([
            "-sS",
            "--fail-with-body",
            "--max-time",
            "30",
            "-H",
            "Content-Type: application/json",
        ])
        .args(["--data-binary", &body.to_string(), &url])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if header.is_some() {
        // Credentials go through stdin, never the process list.
        command
            .args(["-H", "@-"])
            .stdin(std::process::Stdio::piped());
    } else {
        command.stdin(std::process::Stdio::null());
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    if let (Some(header), Some(mut stdin)) = (header, child.stdin.take()) {
        let _ = stdin.write_all(header.as_bytes());
    }
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    let body = String::from_utf8_lossy(&output.stdout).into_owned();
    if output.status.success() {
        Ok(true)
    } else if body.trim().is_empty() {
        // No HTTP response at all: the server is down, which says nothing about the setting.
        Ok(false)
    } else {
        Err(body)
    }
}

/// Ask the endpoint which models it serves, with whatever details it reports.
fn list_models(spec: &EndpointSpec) -> Result<Vec<Item>, String> {
    match spec.protocol {
        Protocol::Demo => {
            return Ok(vec![model_item("demo", None, Some("offline"), None)]);
        }
        Protocol::Gemini => return Ok(vec![model_item(&spec.model, None, None, None)]),
        Protocol::ChatGpt => {
            let path = spec
                .chatgpt_auth
                .clone()
                .unwrap_or_else(config::chatgpt_auth_path);
            let token = harness_core::chatgpt_auth::ChatGptTokens::new(path).access_token()?;
            return Ok(harness_core::chatgpt_auth::list_models(&token)?
                .into_iter()
                .map(|(slug, name)| {
                    let mut item = model_item(&slug, None, Some("ChatGPT plan"), None);
                    if name != slug {
                        item.detail = name;
                    }
                    item
                })
                .collect());
        }
        Protocol::OpenAiCompatible | Protocol::Anthropic => {}
    }
    let (stdout, ok, stderr) = fetch_models(spec)?;
    parse_models(&stdout, ok, &stderr)
}

/// The model picker's rows: Pinned, Recently used, then everything this endpoint lists.
pub fn model_sections(
    spec: &EndpointSpec,
    listed: &[Item],
    saved: &config::UserConfig,
) -> Vec<Item> {
    let key_of = |item: &Item| {
        if item.value.contains('/') && item.value.starts_with(&format!("{}/", spec.endpoint)) {
            item.value.clone()
        } else {
            config::harness_key(&spec.endpoint, &item.value)
        }
    };
    let effort_of = |key: &str| {
        Some(
            saved
                .effort
                .get(key)
                .and_then(|e| config::EFFORTS.iter().position(|x| x == e)),
        )
    };
    let lookup = |key: &str| -> Item {
        let (endpoint, model) = key.split_once('/').unwrap_or((&spec.endpoint, key));
        let mut item = listed
            .iter()
            .find(|item| key_of(item) == key)
            .cloned()
            .unwrap_or_else(|| model_item(model, None, None, None));
        if endpoint != spec.endpoint {
            item.owner = Some(endpoint.to_string());
            item.detail = endpoint.to_string();
        }
        item.label = model.to_string();
        item.value = key.to_string();
        item.effort = effort_of(key);
        item.pinned = saved.pinned.iter().any(|p| p == key);
        item
    };
    let mut items = Vec::new();
    for key in &saved.pinned {
        let mut item = lookup(key);
        item.section = Some("Pinned".into());
        items.push(item);
    }
    for key in saved
        .recent
        .iter()
        .filter(|key| !saved.pinned.contains(key))
        .take(4)
    {
        let mut item = lookup(key);
        item.section = Some("Recently used".into());
        items.push(item);
    }
    for item in listed {
        let key = key_of(item);
        let mut row = lookup(&key);
        row.section = Some(format!("{} models", spec.endpoint));
        items.push(row);
    }
    items
}

/// One picker row for a model, with its context window, owner, and price when known.
fn model_item(
    id: &str,
    window: Option<u64>,
    owner: Option<&str>,
    price: Option<(f64, f64, f64)>,
) -> Item {
    let profile = harness_core::builtin_profile(id);
    let window = window.or_else(|| profile.as_ref().map(|p| p.context_window as u64));
    let price = price.or_else(|| {
        profile.and_then(|p| p.pricing).map(|pricing| {
            (
                pricing.input_per_mtok,
                pricing.cached_input_per_mtok,
                pricing.output_per_mtok,
            )
        })
    });
    let mut detail = Vec::new();
    if let Some(window) = window {
        detail.push(window_label(window));
    }
    if let Some(owner) = owner.filter(|o| !o.is_empty()) {
        detail.push(owner.to_string());
    }
    Item {
        label: id.to_string(),
        detail: detail.join(" · "),
        value: id.to_string(),
        window,
        owner: owner.map(str::to_string),
        price,
        ..Default::default()
    }
}

pub fn window_label(window: u64) -> String {
    if window >= 1_000_000 {
        format!("{}M ctx", window / 1_000_000)
    } else {
        format!("{}K ctx", window / 1_000)
    }
}

/// Context windows by model id, from `max_model_len` (vLLM) or `context_length` (OpenRouter).
fn model_windows(spec: &EndpointSpec) -> Result<std::collections::BTreeMap<String, usize>, String> {
    if spec.protocol != Protocol::OpenAiCompatible {
        return Ok(Default::default());
    }
    let (stdout, ok, _) = fetch_models(spec)?;
    if !ok {
        return Err("models endpoint failed".into());
    }
    let value: serde_json::Value = serde_json::from_slice(&stdout).map_err(|e| e.to_string())?;
    Ok(value
        .get("data")
        .and_then(serde_json::Value::as_array)
        .map(|models| {
            models
                .iter()
                .filter_map(|model| {
                    let id = model.get("id")?.as_str()?.to_string();
                    let window = model
                        .get("max_model_len")
                        .or_else(|| model.get("context_length"))
                        .and_then(serde_json::Value::as_u64)?;
                    Some((id, window as usize))
                })
                .collect()
        })
        .unwrap_or_default())
}

fn fetch_models(spec: &EndpointSpec) -> Result<(Vec<u8>, bool, Vec<u8>), String> {
    let key = spec.api_key.clone().or_else(|| {
        spec.api_key_env
            .as_deref()
            .and_then(|env| std::env::var(env).ok())
    });
    let base = spec.base_url.trim_end_matches('/');
    let url = if spec.protocol == Protocol::Anthropic {
        format!("{base}/v1/models?limit=100")
    } else {
        format!("{base}/models")
    };
    let mut command = std::process::Command::new("curl");
    command
        .args(["-sS", "--fail-with-body", "--max-time", "15", &url])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let header = key.map(|key| {
        if spec.protocol == Protocol::Anthropic {
            format!("x-api-key: {key}\nanthropic-version: 2023-06-01")
        } else {
            format!("Authorization: Bearer {key}")
        }
    });
    if header.is_some() {
        // Headers go through stdin so the key never shows up in the process list.
        command
            .args(["-H", "@-"])
            .stdin(std::process::Stdio::piped());
    } else {
        command.stdin(std::process::Stdio::null());
    }
    let mut child = command.spawn().map_err(|e| format!("spawn curl: {e}"))?;
    if let (Some(header), Some(mut stdin)) = (header, child.stdin.take()) {
        use std::io::Write;
        let _ = stdin.write_all(header.as_bytes());
    }
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    Ok((output.stdout, output.status.success(), output.stderr))
}

fn parse_models(stdout: &[u8], ok: bool, stderr: &[u8]) -> Result<Vec<Item>, String> {
    let body = String::from_utf8_lossy(stdout);
    if !ok {
        return Err(format!(
            "could not list models: {} {}",
            String::from_utf8_lossy(stderr).trim(),
            clip(body.trim(), 300)
        ));
    }
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("unexpected /models reply: {e}"))?;
    let mut items: Vec<Item> = value
        .get("data")
        .and_then(serde_json::Value::as_array)
        .map(|models| {
            models
                .iter()
                .filter_map(|model| {
                    let id = model.get("id")?.as_str()?;
                    let window = model
                        .get("max_model_len")
                        .or_else(|| model.get("context_length"))
                        .or_else(|| model.get("max_input_tokens"))
                        .and_then(serde_json::Value::as_u64);
                    let owner = model
                        .get("owned_by")
                        .and_then(serde_json::Value::as_str)
                        .filter(|owner| *owner != "system" && *owner != "organization-owner");
                    // OpenRouter reports dollars per token as strings.
                    let price = model.get("pricing").and_then(|pricing| {
                        let per_m = |key: &str| {
                            pricing
                                .get(key)?
                                .as_str()?
                                .parse::<f64>()
                                .ok()
                                .map(|v| v * 1_000_000.0)
                        };
                        let input = per_m("prompt")?;
                        Some((
                            input,
                            per_m("input_cache_read").unwrap_or(input),
                            per_m("completion")?,
                        ))
                    });
                    Some(model_item(id, window, owner, price))
                })
                .collect()
        })
        .unwrap_or_default();
    items.sort_by(|a, b| a.label.cmp(&b.label));
    if items.is_empty() {
        return Err("the endpoint listed no models; type a model id and press enter".into());
    }
    Ok(items)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn fuzzy_prefers_contiguous_and_boundary_matches() {
        let a = fuzzy_score("main", "src/main.rs").unwrap();
        let b = fuzzy_score("main", "src/m_a_i_n.rs").unwrap();
        assert!(a > b);
        assert!(fuzzy_score("xyz", "src/main.rs").is_none());
        assert_eq!(fuzzy_score("", "anything"), Some(0));
    }

    #[test]
    fn mentions_attach_workspace_files_only() {
        let root = std::env::temp_dir().join(format!("arh-mention-{}", new_id("t")));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.rs"), "fn a() {}").unwrap();
        let text = expand_mentions(
            "look at @src/a.rs, and @missing.rs and @../etc/passwd",
            &root,
        );
        assert!(text.starts_with("look at @src/a.rs,"));
        assert!(text.contains("<file path=\"src/a.rs\">\nfn a() {}\n</file>"));
        assert!(!text.contains("missing.rs\">"));
        assert!(!text.contains("passwd\">"));
        assert_eq!(
            strip_attachments(&text),
            "look at @src/a.rs, and @missing.rs and @../etc/passwd"
        );
    }

    #[test]
    fn parses_model_lists() {
        let body = br#"{"data":[{"id":"b","max_model_len":262144,"owned_by":"qwengine"},
            {"id":"a","context_length":128000,"pricing":{"prompt":"0.000002","completion":"0.00001"}}]}"#;
        let items = parse_models(body, true, b"").unwrap();
        assert_eq!(items[0].label, "a");
        assert_eq!(items[0].detail, "128K ctx");
        assert_eq!(items[0].price, Some((2.0, 2.0, 10.0)));
        assert_eq!(items[1].detail, "262K ctx · qwengine");
        assert!(parse_models(b"{}", true, b"").is_err());
        assert!(parse_models(b"nope", false, b"404").is_err());
    }

    #[test]
    fn selection_helpers() {
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"M"), "TQ==");
        assert_eq!(columns("hello world", 6, 11), "world");
        assert_eq!(columns("› fix ⏺ it", 2, 5), "fix");
        let selection = Selection {
            anchor: (5, 3),
            head: (2, 7),
            dragging: false,
        };
        assert_eq!(selection.ordered(), ((2, 7), (5, 3)));
        assert_eq!(fuzzy_positions("cfr", "cyber-frost"), vec![0, 6, 7]);
        assert!(fuzzy_positions("zz", "cyber").is_empty());
    }

    #[test]
    fn starter_suite_is_valid_and_fair() {
        let dir = std::env::temp_dir().join(format!("arh-starter-{}", new_id("t")));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("suite.jsonl");
        std::fs::write(&path, STARTER_SUITE).unwrap();
        let tasks = harness_core::load_suite(&path).unwrap();
        assert_eq!(tasks.len(), 3);
        assert!(tasks.iter().any(|task| task.split == "test"));
        // Every check fails before any work is done.
        for task in &tasks {
            let work = dir.join(&task.id);
            std::fs::create_dir_all(&work).unwrap();
            for (file, content) in &task.files {
                std::fs::write(work.join(file), content).unwrap();
            }
            let status = std::process::Command::new("sh")
                .args(["-c", &task.check])
                .current_dir(&work)
                .output()
                .unwrap()
                .status;
            assert!(!status.success(), "{} passes before any work", task.id);
        }
    }
}
