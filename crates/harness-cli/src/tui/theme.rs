//! Colours for the interactive TUI. Named ANSI colours only, so the terminal's own theme (light
//! or dark) decides the actual shades, as flokr does.

use ratatui::style::Color;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Theme {
    pub text: Color,
    pub dim: Color,
    pub accent: Color,
    pub user: Color,
    pub heading: Color,
    pub code: Color,
    pub link: Color,
    pub tool: Color,
    pub ok: Color,
    pub err: Color,
    pub warn: Color,
    pub add: Color,
    pub del: Color,
    pub border: Color,
    pub focus: Color,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            text: Color::Reset,
            dim: Color::DarkGray,
            accent: Color::LightCyan,
            user: Color::Cyan,
            heading: Color::LightCyan,
            code: Color::LightYellow,
            link: Color::LightBlue,
            tool: Color::LightMagenta,
            ok: Color::Green,
            err: Color::LightRed,
            warn: Color::Yellow,
            add: Color::Green,
            del: Color::Red,
            border: Color::DarkGray,
            focus: Color::Cyan,
        }
    }
}
