//! The palette, after flokr's default theme: the terminal's own named colours, so the dashboard
//! sits inside whatever scheme the operator already uses. Status is the one place a named colour
//! earns its keep — "working" is the terminal's yellow, whatever that happens to be.

use ratatui::style::{Color, Modifier, Style};

use crate::dashboard::{AgentStatus, LogKind};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Palette {
    /// `None` leaves the chrome transparent so the terminal background shows through.
    pub panel: Option<Color>,
    pub text: Color,
    pub accent: Color,
    pub dim: Color,
    pub line: Color,
    pub edge: Color,
    /// Background of the selected row.
    pub sel: Color,
    pub working: Color,
    pub blocked: Color,
    pub done: Color,
    pub idle: Color,
    pub failed: Color,
    pub queued: Color,
    /// Tool-call marks.
    pub tool: Color,
    /// The user's own prompts.
    pub user: Color,
    /// The swarm/beam hue.
    pub swarm: Color,
    /// Graph lines, front to back.
    pub graph: Vec<Color>,
}

impl Default for Palette {
    fn default() -> Self {
        Self::dark()
    }
}

impl Palette {
    /// flokr's defaults: transparent chrome, named status hues.
    pub fn dark() -> Self {
        Self {
            panel: None,
            text: Color::Reset,
            accent: Color::LightCyan,
            dim: Color::DarkGray,
            line: Color::DarkGray,
            edge: Color::Reset,
            sel: Color::DarkGray,
            working: Color::Yellow,
            blocked: Color::Red,
            done: Color::Green,
            idle: Color::Blue,
            failed: Color::LightRed,
            queued: Color::DarkGray,
            tool: Color::Magenta,
            user: Color::Cyan,
            swarm: Color::LightBlue,
            graph: vec![
                Color::LightMagenta,
                Color::LightYellow,
                Color::LightGreen,
                Color::LightCyan,
            ],
        }
    }

    /// The base style for a pane region: a backing colour, or nothing at all.
    pub fn base(&self) -> Style {
        match self.panel {
            Some(c) => Style::default().bg(c),
            None => Style::default(),
        }
    }

    pub fn dim_style(&self) -> Style {
        Style::default().fg(self.dim)
    }

    /// The hue a status reads in.
    pub fn status(&self, status: AgentStatus) -> Color {
        match status {
            AgentStatus::Working => self.working,
            AgentStatus::Blocked => self.blocked,
            AgentStatus::Done => self.done,
            AgentStatus::Idle => self.idle,
            AgentStatus::Failed => self.failed,
            AgentStatus::Queued => self.queued,
        }
    }

    /// The hue an experiment status reads in.
    pub fn experiment(&self, status: &str) -> Color {
        match status {
            "keep" => self.done,
            "crash" | "timeout" => self.blocked,
            "running" => self.working,
            "waiting" | "blocked" => self.blocked,
            _ => self.dim,
        }
    }

    /// The style of a log line by kind.
    pub fn log(&self, kind: LogKind) -> Style {
        match kind {
            LogKind::User => Style::default().fg(self.user).add_modifier(Modifier::BOLD),
            LogKind::Assistant => Style::default().fg(self.text),
            LogKind::ToolCall => Style::default().fg(self.tool),
            LogKind::ToolResult { ok: true } => Style::default().fg(self.dim),
            LogKind::ToolResult { ok: false } => Style::default().fg(self.blocked),
            LogKind::Error => Style::default().fg(self.failed),
            LogKind::Info => Style::default().fg(self.dim).add_modifier(Modifier::ITALIC),
        }
    }

    /// The colour a 0..=1 load reads in: the status hues again, on purpose.
    pub fn heat(&self, v: f32) -> Color {
        if v < 0.5 {
            self.done
        } else if v < 0.85 {
            self.working
        } else {
            self.blocked
        }
    }

    /// A cue that breathes on the shared clock: `on` for half a beat, `off` for the other.
    pub fn pulse(&self, on: Color, off: Color, ms: u128) -> Color {
        if crate::glyphs::pulse_on(ms) { on } else { off }
    }
}
