//! The dashboard's data model, key handling, and terminal loop.
//!
//! Callers own a [`DashboardState`], fill it from their engine inside the `tick` callback of
//! [`run`], and act on the [`Action`]s the operator produces. Nothing here blocks on the engine.

use std::collections::VecDeque;
use std::io::{self, Stdout};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crate::glyphs;

pub use crate::render::render;

/// How many log lines an agent keeps before the oldest fall off.
pub const LOG_CAP: usize = 2_000;
/// How many throughput samples an agent keeps.
pub const HISTORY_CAP: usize = 512;
/// Lines a PageUp/PageDown moves the log by.
pub const PAGE: usize = 10;

/// An agent's lifecycle, flokr's status set plus the two a harness run adds (queued, failed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AgentStatus {
    /// Not started yet.
    Queued,
    /// A model call or tool is in flight.
    Working,
    /// Waiting for a person: an approval or an answer.
    Blocked,
    /// Finished a turn and waiting for the next prompt.
    Idle,
    /// Finished its task.
    Done,
    /// Ended with an error, a spend cap, or a cancel.
    Failed,
}

impl AgentStatus {
    pub const ALL: [AgentStatus; 6] = [
        AgentStatus::Working,
        AgentStatus::Blocked,
        AgentStatus::Idle,
        AgentStatus::Queued,
        AgentStatus::Done,
        AgentStatus::Failed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AgentStatus::Queued => "queued",
            AgentStatus::Working => "working",
            AgentStatus::Blocked => "needs you",
            AgentStatus::Idle => "idle",
            AgentStatus::Done => "done",
            AgentStatus::Failed => "failed",
        }
    }

    /// For rolling a group up to one dot: higher wins. A person being needed outranks everything,
    /// then something that broke, then finished work nobody has looked at, then motion.
    pub fn rank(self) -> u8 {
        match self {
            AgentStatus::Blocked => 5,
            AgentStatus::Failed => 4,
            AgentStatus::Done => 3,
            AgentStatus::Working => 2,
            AgentStatus::Idle => 1,
            AgentStatus::Queued => 0,
        }
    }

    /// The highest-ranked status among `statuses`, or `None` for an empty group.
    pub fn rollup(statuses: impl IntoIterator<Item = AgentStatus>) -> Option<AgentStatus> {
        statuses.into_iter().max_by_key(|s| s.rank())
    }

    /// The status glyph at wall-clock `ms`: a turning spinner while working, a check when done,
    /// an LED for the states that want a look, a quiet dot for queued.
    pub fn glyph(self, ms: u128) -> &'static str {
        match self {
            AgentStatus::Working => glyphs::spin_frame(ms),
            AgentStatus::Done => glyphs::DONE,
            AgentStatus::Blocked | AgentStatus::Idle | AgentStatus::Failed => glyphs::LED,
            AgentStatus::Queued => glyphs::QUIET,
        }
    }

    /// Whether the agent has stopped for good.
    pub fn is_terminal(self) -> bool {
        matches!(self, AgentStatus::Done | AgentStatus::Failed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogKind {
    User,
    Assistant,
    ToolCall,
    ToolResult { ok: bool },
    Error,
    Info,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogLine {
    pub kind: LogKind,
    pub text: String,
}

/// A tool call waiting on the operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingApproval {
    /// Caller-chosen id, echoed back in [`Action::Approve`] / [`Action::Reject`].
    pub id: u64,
    pub tool: String,
    pub summary: String,
}

/// One agent as the dashboard draws it.
#[derive(Clone, Debug)]
pub struct AgentRow {
    /// Caller-chosen stable id, echoed back in actions.
    pub id: usize,
    pub name: String,
    pub model: String,
    pub task: String,
    pub status: AgentStatus,
    pub turns: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cost: Option<f64>,
    pub incomplete_usage: bool,
    pub started_ms: Option<u128>,
    pub finished_ms: Option<u128>,
    pub last_tool: Option<String>,
    /// Live partial assistant text for the current turn.
    pub streaming: String,
    /// Capped at [`LOG_CAP`] lines by [`AgentRow::push_log`].
    pub log: VecDeque<LogLine>,
    /// Per-sample token counts, oldest first, for the throughput graphs.
    pub token_history: Vec<f64>,
    pub pending: Option<PendingApproval>,
}

impl AgentRow {
    pub fn new(
        id: usize,
        name: impl Into<String>,
        model: impl Into<String>,
        task: impl Into<String>,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            model: model.into(),
            task: task.into(),
            status: AgentStatus::Queued,
            turns: 0,
            input_tokens: 0,
            output_tokens: 0,
            cache_read_tokens: 0,
            cost: None,
            incomplete_usage: false,
            started_ms: None,
            finished_ms: None,
            last_tool: None,
            streaming: String::new(),
            log: VecDeque::new(),
            token_history: Vec::new(),
            pending: None,
        }
    }

    /// Append a log line, dropping the oldest past [`LOG_CAP`].
    pub fn push_log(&mut self, kind: LogKind, text: impl Into<String>) {
        self.log.push_back(LogLine {
            kind,
            text: text.into(),
        });
        while self.log.len() > LOG_CAP {
            self.log.pop_front();
        }
    }

    /// Append a throughput sample, dropping the oldest past [`HISTORY_CAP`].
    pub fn push_tokens(&mut self, tokens: f64) {
        self.token_history.push(tokens);
        if self.token_history.len() > HISTORY_CAP {
            let drop = self.token_history.len() - HISTORY_CAP;
            self.token_history.drain(..drop);
        }
    }

    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens + self.cache_read_tokens
    }

    /// How long the agent has run: to `finished_ms` if it stopped, else to `now_ms`.
    pub fn elapsed_ms(&self, now_ms: u128) -> Option<u128> {
        let start = self.started_ms?;
        Some(self.finished_ms.unwrap_or(now_ms).saturating_sub(start))
    }
}

/// One experiment in a campaign view.
#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentRow {
    pub iteration: usize,
    /// One of keep|discard|crash|timeout|running|planned|blocked|waiting.
    pub status: String,
    pub metric: Option<f64>,
    pub hypothesis: String,
    pub reason: String,
    pub is_best: bool,
}

/// A research campaign's ledger, as the dashboard draws it.
#[derive(Clone, Debug, PartialEq)]
pub struct CampaignView {
    pub name: String,
    pub mode: String,
    pub metric_name: String,
    pub direction_lower_is_better: bool,
    pub experiments: Vec<ExperimentRow>,
    pub notes: Vec<String>,
}

impl CampaignView {
    /// The best metric so far after each experiment that reported one, in iteration order.
    pub fn best_so_far(&self) -> Vec<f64> {
        let mut best: Option<f64> = None;
        self.experiments
            .iter()
            .filter_map(|e| e.metric.filter(|v| v.is_finite()))
            .map(|v| {
                let next = match best {
                    None => v,
                    Some(b) if self.direction_lower_is_better => b.min(v),
                    Some(b) => b.max(v),
                };
                best = Some(next);
                next
            })
            .collect()
    }

    /// Every finite metric, in iteration order.
    pub fn metrics(&self) -> Vec<f64> {
        self.experiments
            .iter()
            .filter_map(|e| e.metric.filter(|v| v.is_finite()))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Agents,
    Campaign,
}

/// Who a composed prompt goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Selected,
    All,
}

/// The prompt composer, open while the operator is typing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputState {
    pub target: Target,
    pub text: String,
}

/// Operator intent. Agent fields carry [`AgentRow::id`], not a list index.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    None,
    Quit,
    Approve {
        agent: usize,
        approval: u64,
    },
    Reject {
        agent: usize,
        approval: u64,
    },
    Cancel {
        agent: usize,
    },
    /// `agent` is the selected agent's id; for [`Target::All`] it is informational.
    SendPrompt {
        target: Target,
        agent: usize,
        text: String,
    },
    Refresh,
}

pub struct DashboardState {
    pub title: String,
    pub subtitle: String,
    pub view: View,
    pub agents: Vec<AgentRow>,
    /// Index into `agents`.
    pub selected: usize,
    /// Lines scrolled up from the tail of the active scroller; 0 follows the tail.
    pub log_scroll: usize,
    pub campaign: Option<CampaignView>,
    pub show_help: bool,
    pub input: Option<InputState>,
    pub started_ms: u128,
    pub status_line: String,
}

impl Default for DashboardState {
    fn default() -> Self {
        Self::new("harness", "")
    }
}

impl DashboardState {
    pub fn new(title: impl Into<String>, subtitle: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            subtitle: subtitle.into(),
            view: View::Agents,
            agents: Vec::new(),
            selected: 0,
            log_scroll: 0,
            campaign: None,
            show_help: false,
            input: None,
            started_ms: glyphs::now_ms(),
            status_line: String::new(),
        }
    }

    pub fn selected_agent(&self) -> Option<&AgentRow> {
        self.agents.get(self.selected)
    }

    pub fn selected_agent_mut(&mut self) -> Option<&mut AgentRow> {
        self.agents.get_mut(self.selected)
    }

    /// The agent with caller id `id`.
    pub fn agent_mut(&mut self, id: usize) -> Option<&mut AgentRow> {
        self.agents.iter_mut().find(|a| a.id == id)
    }

    /// How many agents are in each status, in [`AgentStatus::ALL`] order, zeros omitted.
    pub fn counts(&self) -> Vec<(AgentStatus, usize)> {
        AgentStatus::ALL
            .iter()
            .map(|s| (*s, self.agents.iter().filter(|a| a.status == *s).count()))
            .filter(|(_, n)| *n > 0)
            .collect()
    }

    /// "3 working · 1 needs you · 2 done", or "no agents".
    pub fn counts_text(&self) -> String {
        let counts = self.counts();
        if counts.is_empty() {
            return "no agents".into();
        }
        counts
            .iter()
            .map(|(s, n)| format!("{n} {}", s.label()))
            .collect::<Vec<_>>()
            .join(" · ")
    }

    pub fn total_tokens(&self) -> u64 {
        self.agents.iter().map(AgentRow::total_tokens).sum()
    }

    pub fn incomplete_usage(&self) -> bool {
        self.agents.iter().any(|agent| agent.incomplete_usage)
    }

    /// Do not present a subtotal as the price of a whole swarm.
    pub fn total_cost(&self) -> Option<f64> {
        if self.incomplete_usage() {
            return None;
        }
        let mut priced = self
            .agents
            .iter()
            .filter(|a| a.total_tokens() > 0 || a.cost.is_some())
            .peekable();
        priced.peek()?;
        priced.map(|a| a.cost).sum()
    }

    /// The agents' token histories summed sample-by-sample, aligned at the newest sample.
    pub fn throughput(&self) -> Vec<f64> {
        let len = self
            .agents
            .iter()
            .map(|a| a.token_history.len())
            .max()
            .unwrap_or(0);
        let mut out = vec![0.0; len];
        for agent in &self.agents {
            let offset = len - agent.token_history.len();
            for (i, v) in agent.token_history.iter().enumerate() {
                if v.is_finite() {
                    out[offset + i] += v;
                }
            }
        }
        out
    }

    fn clamp_selection(&mut self) {
        if self.agents.is_empty() {
            self.selected = 0;
        } else if self.selected >= self.agents.len() {
            self.selected = self.agents.len() - 1;
        }
    }

    fn select(&mut self, index: usize) {
        let before = self.selected;
        self.selected = index;
        self.clamp_selection();
        if self.selected != before {
            self.log_scroll = 0;
        }
    }

    fn effective_view(&self) -> View {
        match (self.view, &self.campaign) {
            (View::Campaign, Some(_)) => View::Campaign,
            _ => View::Agents,
        }
    }
}

/// Turn one key press into state changes and, when the caller must act, an [`Action`].
///
/// Answering an approval clears the selected agent's `pending` card immediately (and moves a
/// `Blocked` agent back to `Working`) so a second key press cannot answer it twice; the caller
/// delivers the decision.
pub fn handle_key(state: &mut DashboardState, key: KeyEvent) -> Action {
    handle_frame_key(state, key, true)
}

fn handle_frame_key(state: &mut DashboardState, key: KeyEvent, full_frame: bool) -> Action {
    if key.kind == KeyEventKind::Release {
        return Action::None;
    }
    state.clamp_selection();
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);

    if let Some(input) = state.input.as_mut() {
        match key.code {
            KeyCode::Esc => state.input = None,
            KeyCode::Char('c') if ctrl => state.input = None,
            KeyCode::Char('u') if ctrl => input.text.clear(),
            KeyCode::Enter => {
                let input = state.input.take().unwrap_or(InputState {
                    target: Target::Selected,
                    text: String::new(),
                });
                let text = input.text.trim().to_string();
                if text.is_empty() {
                    return Action::None;
                }
                let agent = state.selected_agent().map_or(0, |a| a.id);
                return Action::SendPrompt {
                    target: input.target,
                    agent,
                    text,
                };
            }
            KeyCode::Backspace => {
                input.text.pop();
            }
            KeyCode::Char(c) if !ctrl => input.text.push(c),
            _ => {}
        }
        return Action::None;
    }

    if state.show_help {
        match key.code {
            KeyCode::Char('c') if ctrl => return Action::Quit,
            KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') => state.show_help = false,
            _ => {}
        }
        return Action::None;
    }

    let view = state.effective_view();
    match key.code {
        KeyCode::Char('c') if ctrl => Action::Quit,
        KeyCode::Char('q') => Action::Quit,
        KeyCode::Char('?') => {
            state.show_help = true;
            Action::None
        }
        KeyCode::Tab | KeyCode::BackTab => {
            if state.campaign.is_some() {
                state.view = match view {
                    View::Agents => View::Campaign,
                    View::Campaign => View::Agents,
                };
                state.log_scroll = 0;
            }
            Action::None
        }
        KeyCode::Char('j') | KeyCode::Down => {
            match view {
                View::Agents => state.select(state.selected.saturating_add(1)),
                View::Campaign => state.log_scroll = state.log_scroll.saturating_sub(1),
            }
            Action::None
        }
        KeyCode::Char('k') | KeyCode::Up => {
            match view {
                View::Agents => state.select(state.selected.saturating_sub(1)),
                View::Campaign => state.log_scroll = state.log_scroll.saturating_add(1),
            }
            Action::None
        }
        KeyCode::Char('g') | KeyCode::Home => {
            if view == View::Agents {
                state.select(0);
            }
            Action::None
        }
        KeyCode::Char('G') | KeyCode::End => {
            match view {
                View::Agents => state.select(state.agents.len().saturating_sub(1)),
                View::Campaign => state.log_scroll = 0,
            }
            Action::None
        }
        KeyCode::PageUp => {
            state.log_scroll = state.log_scroll.saturating_add(PAGE);
            Action::None
        }
        KeyCode::PageDown => {
            state.log_scroll = state.log_scroll.saturating_sub(PAGE);
            Action::None
        }
        KeyCode::Char('y') | KeyCode::Char('n')
            if full_frame
                && view == View::Agents
                && key.kind == KeyEventKind::Press
                && !ctrl
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            let approve = key.code == KeyCode::Char('y');
            let Some(agent) = state.selected_agent_mut() else {
                return Action::None;
            };
            let Some(pending) = agent.pending.take() else {
                return Action::None;
            };
            if agent.status == AgentStatus::Blocked {
                agent.status = AgentStatus::Working;
            }
            let (agent, approval) = (agent.id, pending.id);
            if approve {
                Action::Approve { agent, approval }
            } else {
                Action::Reject { agent, approval }
            }
        }
        KeyCode::Char('c') => state
            .selected_agent()
            .map_or(Action::None, |a| Action::Cancel { agent: a.id }),
        KeyCode::Char('i') | KeyCode::Char('B') => {
            if !state.agents.is_empty() {
                state.input = Some(InputState {
                    target: if key.code == KeyCode::Char('B') {
                        Target::All
                    } else {
                        Target::Selected
                    },
                    text: String::new(),
                });
            }
            Action::None
        }
        KeyCode::Char('r') => Action::Refresh,
        _ => Action::None,
    }
}

/// Restores the terminal when dropped, whether the loop returns, errors, or unwinds.
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let guard = TerminalGuard;
        execute!(io::stdout(), EnterAlternateScreen)?;
        Ok(guard)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    let _ = execute!(io::stdout(), LeaveAlternateScreen, crossterm::cursor::Show);
}

/// Run the dashboard on the real terminal until `tick` returns false or the operator quits.
///
/// Owns raw mode and the alternate screen, restoring both on return and on panic (a panic hook
/// restores the terminal before the previous hook prints, so the message stays readable). Ticks
/// every 80 ms like flokr: `tick` drains the caller's channels into `state`, then the frame is
/// drawn, then input is read until the next tick is due. `on_action` sees every non-`None`
/// action; after it sees [`Action::Quit`] the loop ends.
pub fn run(
    state: &mut DashboardState,
    mut tick: impl FnMut(&mut DashboardState) -> bool,
    mut on_action: impl FnMut(&mut DashboardState, Action),
) -> io::Result<()> {
    let previous: Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync> =
        Arc::from(std::panic::take_hook());
    {
        let previous = Arc::clone(&previous);
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            previous(info);
        }));
    }
    let result = run_loop(state, &mut tick, &mut on_action);
    std::panic::set_hook(Box::new(move |info| previous(info)));
    result
}

fn run_loop(
    state: &mut DashboardState,
    tick: &mut dyn FnMut(&mut DashboardState) -> bool,
    on_action: &mut dyn FnMut(&mut DashboardState, Action),
) -> io::Result<()> {
    let _guard = TerminalGuard::enter()?;
    let mut terminal: Terminal<CrosstermBackend<Stdout>> =
        Terminal::new(CrosstermBackend::new(io::stdout()))?;
    terminal.hide_cursor()?;
    terminal.clear()?;
    let tick_every = Duration::from_millis(glyphs::TICK_MS);
    let mut redraw = |state: &DashboardState| -> io::Result<bool> {
        let now = glyphs::now_ms();
        let drawn = terminal.draw(|frame| render(frame, state, now))?;
        Ok(crate::render::fits(drawn.buffer.area))
    };
    loop {
        let frame_start = Instant::now();
        if !tick(state) {
            break;
        }
        let mut full_frame = redraw(state)?;
        loop {
            let left = tick_every.saturating_sub(frame_start.elapsed());
            if left.is_zero() || !event::poll(left)? {
                break;
            }
            match event::read()? {
                Event::Key(key) => {
                    let action = handle_frame_key(state, key, full_frame);
                    match action {
                        Action::None => {}
                        Action::Quit => {
                            on_action(state, Action::Quit);
                            return Ok(());
                        }
                        other => on_action(state, other),
                    }
                    // Redraw promptly after input rather than waiting out the tick.
                    full_frame = redraw(state)?;
                }
                Event::Resize(_, _) => {
                    full_frame = redraw(state)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn state_with(n: usize) -> DashboardState {
        let mut s = DashboardState::new("t", "");
        for i in 0..n {
            s.agents
                .push(AgentRow::new(100 + i, format!("a{i}"), "m", "task"));
        }
        s
    }

    #[test]
    fn rank_rolls_up_to_the_one_that_needs_you() {
        use AgentStatus::*;
        assert_eq!(AgentStatus::rollup([Working, Done, Blocked]), Some(Blocked));
        assert_eq!(AgentStatus::rollup([Working, Failed, Done]), Some(Failed));
        assert_eq!(AgentStatus::rollup([Idle, Working]), Some(Working));
        assert_eq!(AgentStatus::rollup([Queued]), Some(Queued));
        assert_eq!(AgentStatus::rollup([]), None);
    }

    #[test]
    fn selection_moves_and_clamps() {
        let mut s = state_with(3);
        s.log_scroll = 5;
        handle_key(&mut s, key(KeyCode::Char('j')));
        assert_eq!(s.selected, 1);
        assert_eq!(s.log_scroll, 0, "moving selection follows the new tail");
        handle_key(&mut s, key(KeyCode::Down));
        handle_key(&mut s, key(KeyCode::Down));
        assert_eq!(s.selected, 2);
        handle_key(&mut s, key(KeyCode::Char('g')));
        assert_eq!(s.selected, 0);
        handle_key(&mut s, key(KeyCode::Up));
        assert_eq!(s.selected, 0);
        handle_key(&mut s, key(KeyCode::Char('G')));
        assert_eq!(s.selected, 2);
        handle_key(&mut s, key(KeyCode::PageUp));
        assert_eq!(s.log_scroll, PAGE);
        handle_key(&mut s, key(KeyCode::PageDown));
        assert_eq!(s.log_scroll, 0);
    }

    #[test]
    fn approvals_carry_ids_and_clear_the_card() {
        let mut s = state_with(2);
        s.selected = 1;
        s.agents[1].status = AgentStatus::Blocked;
        s.agents[1].pending = Some(PendingApproval {
            id: 7,
            tool: "shell".into(),
            summary: "rm -rf build".into(),
        });
        assert_eq!(
            handle_key(&mut s, key(KeyCode::Char('y'))),
            Action::Approve {
                agent: 101,
                approval: 7
            }
        );
        assert!(s.agents[1].pending.is_none());
        assert_eq!(s.agents[1].status, AgentStatus::Working);
        // Nothing left to answer.
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('y'))), Action::None);

        s.agents[1].pending = Some(PendingApproval {
            id: 8,
            tool: "shell".into(),
            summary: "x".into(),
        });
        assert_eq!(
            handle_key(&mut s, key(KeyCode::Char('n'))),
            Action::Reject {
                agent: 101,
                approval: 8
            }
        );
    }

    #[test]
    fn composer_types_and_sends_to_the_selected_agent() {
        let mut s = state_with(2);
        s.selected = 1;
        handle_key(&mut s, key(KeyCode::Char('i')));
        assert_eq!(s.input.as_ref().unwrap().target, Target::Selected);
        for c in "fix it!".chars() {
            // 'q' and 'y' would be commands outside the composer; inside they are text.
            handle_key(&mut s, key(KeyCode::Char(c)));
        }
        handle_key(&mut s, key(KeyCode::Char('q')));
        handle_key(&mut s, key(KeyCode::Backspace));
        assert_eq!(
            handle_key(&mut s, key(KeyCode::Enter)),
            Action::SendPrompt {
                target: Target::Selected,
                agent: 101,
                text: "fix it!".into()
            }
        );
        assert!(s.input.is_none());
    }

    #[test]
    fn broadcast_targets_everyone_and_blank_sends_nothing() {
        let mut s = state_with(2);
        handle_key(&mut s, key(KeyCode::Char('B')));
        assert_eq!(s.input.as_ref().unwrap().target, Target::All);
        handle_key(&mut s, key(KeyCode::Char('g')));
        handle_key(&mut s, key(KeyCode::Char('o')));
        assert_eq!(
            handle_key(&mut s, key(KeyCode::Enter)),
            Action::SendPrompt {
                target: Target::All,
                agent: 100,
                text: "go".into()
            }
        );
        handle_key(&mut s, key(KeyCode::Char('i')));
        handle_key(&mut s, key(KeyCode::Char(' ')));
        assert_eq!(handle_key(&mut s, key(KeyCode::Enter)), Action::None);
        handle_key(&mut s, key(KeyCode::Char('i')));
        handle_key(&mut s, key(KeyCode::Esc));
        assert!(s.input.is_none());
    }

    #[test]
    fn quit_cancel_help_and_view_switching() {
        let mut s = state_with(1);
        assert_eq!(
            handle_key(&mut s, key(KeyCode::Char('c'))),
            Action::Cancel { agent: 100 }
        );
        handle_key(&mut s, key(KeyCode::Char('?')));
        assert!(s.show_help);
        // While help is open, q closes it instead of quitting.
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('q'))), Action::None);
        assert!(!s.show_help);
        // Tab does nothing without a campaign.
        handle_key(&mut s, key(KeyCode::Tab));
        assert_eq!(s.view, View::Agents);
        s.campaign = Some(CampaignView {
            name: "c".into(),
            mode: "training".into(),
            metric_name: "loss".into(),
            direction_lower_is_better: true,
            experiments: vec![],
            notes: vec![],
        });
        handle_key(&mut s, key(KeyCode::Tab));
        assert_eq!(s.view, View::Campaign);
        s.agents[0].pending = Some(PendingApproval {
            id: 11,
            tool: "shell".into(),
            summary: "echo hello".into(),
        });
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('y'))), Action::None);
        handle_key(&mut s, key(KeyCode::Tab));
        assert_eq!(
            handle_frame_key(&mut s, key(KeyCode::Char('y')), false),
            Action::None
        );
        assert_eq!(s.agents[0].pending.as_ref().unwrap().id, 11);
        assert_eq!(
            handle_key(
                &mut s,
                KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
            ),
            Action::Quit
        );
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('q'))), Action::Quit);
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('r'))), Action::Refresh);
    }

    #[test]
    fn empty_dashboard_ignores_agent_keys() {
        let mut s = state_with(0);
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('c'))), Action::None);
        assert_eq!(handle_key(&mut s, key(KeyCode::Char('y'))), Action::None);
        handle_key(&mut s, key(KeyCode::Char('i')));
        assert!(s.input.is_none());
        handle_key(&mut s, key(KeyCode::Char('j')));
        assert_eq!(s.selected, 0);
    }

    #[test]
    fn counts_totals_and_throughput() {
        let mut s = state_with(4);
        s.agents[0].status = AgentStatus::Working;
        s.agents[1].status = AgentStatus::Working;
        s.agents[2].status = AgentStatus::Blocked;
        s.agents[3].status = AgentStatus::Done;
        assert_eq!(s.counts_text(), "2 working · 1 needs you · 1 done");
        s.agents[0].input_tokens = 10;
        s.agents[1].output_tokens = 5;
        s.agents[0].cost = Some(0.5);
        s.agents[1].cost = Some(0.25);
        assert_eq!(s.total_tokens(), 15);
        assert_eq!(s.total_cost(), Some(0.75));
        s.agents[1].incomplete_usage = true;
        assert_eq!(s.total_cost(), None);
        s.agents[0].token_history = vec![1.0, 2.0, 3.0];
        s.agents[1].token_history = vec![10.0];
        assert_eq!(s.throughput(), vec![1.0, 2.0, 13.0]);
        assert_eq!(state_with(0).counts_text(), "no agents");
        assert_eq!(state_with(0).total_cost(), None);
    }

    #[test]
    fn logs_and_history_are_capped() {
        let mut a = AgentRow::new(0, "a", "m", "t");
        for i in 0..LOG_CAP + 5 {
            a.push_log(LogKind::Info, format!("{i}"));
        }
        assert_eq!(a.log.len(), LOG_CAP);
        assert_eq!(a.log.front().unwrap().text, "5");
        for _ in 0..HISTORY_CAP + 3 {
            a.push_tokens(1.0);
        }
        assert_eq!(a.token_history.len(), HISTORY_CAP);
        a.started_ms = Some(1_000);
        assert_eq!(a.elapsed_ms(5_000), Some(4_000));
        a.finished_ms = Some(2_000);
        assert_eq!(a.elapsed_ms(5_000), Some(1_000));
    }

    #[test]
    fn best_so_far_follows_direction() {
        let row = |i, m| ExperimentRow {
            iteration: i,
            status: "keep".into(),
            metric: m,
            hypothesis: String::new(),
            reason: String::new(),
            is_best: false,
        };
        let mut c = CampaignView {
            name: "c".into(),
            mode: "m".into(),
            metric_name: "loss".into(),
            direction_lower_is_better: true,
            experiments: vec![
                row(0, Some(3.0)),
                row(1, None),
                row(2, Some(4.0)),
                row(3, Some(1.0)),
            ],
            notes: vec![],
        };
        assert_eq!(c.metrics(), vec![3.0, 4.0, 1.0]);
        assert_eq!(c.best_so_far(), vec![3.0, 3.0, 1.0]);
        c.direction_lower_is_better = false;
        assert_eq!(c.best_so_far(), vec![3.0, 4.0, 4.0]);
    }
}
