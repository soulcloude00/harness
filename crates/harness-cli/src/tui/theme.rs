//! Named colour systems. The scene controls the illustration and motion, while
//! text, diffs, approvals and pickers all draw from the same semantic colours.

use ratatui::style::Color;

pub const fn rgb(hex: u32) -> Color {
    Color::Rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    Afterglow,
    Dusk,
    Dither,
    Aurora,
    Grove,
    Sakura,
    Terminal,
}

impl Scene {
    pub const ALL: [Self; 7] = [
        Self::Afterglow,
        Self::Dusk,
        Self::Dither,
        Self::Aurora,
        Self::Grove,
        Self::Sakura,
        Self::Terminal,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Afterglow => "dusk+dither",
            Self::Dusk => "dusk",
            Self::Dither => "dither",
            Self::Aurora => "aurora",
            Self::Grove => "grove",
            Self::Sakura => "sakura",
            Self::Terminal => "terminal",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Afterglow => "Dusk + Dither · pixel sunset over a violet lake",
            Self::Dusk => "Smooth twilight · peach, plum and still water",
            Self::Dither => "Monochrome · a moonlit print in silver ink",
            Self::Aurora => "Northern lights · mint ribbons over ice",
            Self::Grove => "Morning mist · layered evergreen hills",
            Self::Sakura => "Light · falling petals and distant snow",
            Self::Terminal => "Your terminal colours · no landscape",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        let key = value.to_ascii_lowercase().replace(' ', "");
        if matches!(
            key.as_str(),
            "afterglow" | "dither+dusk" | "duskdither" | "ditherdusk"
        ) {
            return Some(Self::Afterglow);
        }
        Self::ALL.into_iter().find(|s| s.name() == key)
    }

    pub fn theme(self) -> Theme {
        use Scene::*;
        // Background, raised, selection, text, secondary, primary, heading,
        // literal, link, border, focus. Diff meaning is consistent in every scene.
        let [
            canvas,
            surface,
            selected,
            text,
            dim,
            accent,
            heading,
            code,
            link,
            border,
            focus,
        ] = match self {
            Afterglow => [
                0x100f1c, 0x1d1b2e, 0x302a46, 0xefeaf7, 0xa59fba, 0xffb58a, 0xcdb6f3, 0xffd3a1,
                0xa1c6ff, 0x3b3650, 0x8270ac,
            ],
            Dusk => [
                0x19131f, 0x251c2e, 0x42304c, 0xf7eaf3, 0xb8a1b9, 0xffb791, 0xe6b0d9, 0xffcfb5,
                0xc4bfff, 0x48344c, 0x936f94,
            ],
            Dither => [
                0x101214, 0x1b1e21, 0x34383d, 0xf4f5f5, 0xacb0b4, 0xfafafa, 0xdbdfe2, 0xe6e9eb,
                0xd2dde6, 0x3e4146, 0x8a9196,
            ],
            Aurora => [
                0x081522, 0x102335, 0x153c4d, 0xe1f3f7, 0x96b3c8, 0x84ebcd, 0x9bceff, 0xbbe9da,
                0xa6b8ff, 0x284459, 0x519baf,
            ],
            Grove => [
                0x0e1916, 0x182922, 0x2c4436, 0xe7f1da, 0x9fb7a6, 0xe6d397, 0xadd8af, 0xf0dbc3,
                0x9cd5d3, 0x334b40, 0x69957e,
            ],
            Sakura => [
                0xfff7f4, 0xf9ecec, 0xedd8e3, 0x392839, 0x795e71, 0x993651, 0x784575, 0x8c4522,
                0x3a5689, 0xdac4cc, 0xa16180,
            ],
            Terminal => return Theme::terminal(),
        }
        .map(rgb);
        let [ok, err, warn] = match self {
            Sakura => [0x14694f, 0xaa233e, 0x8a4a12],
            Dither => [0xc1ded0, 0xe9b6bd, 0xedd5b4],
            _ => [0x86d7b9, 0xff90a5, 0xffcc87],
        }
        .map(rgb);
        Theme {
            scene: self,
            canvas,
            surface,
            selected,
            text,
            dim,
            accent,
            user: accent,
            heading,
            code,
            link,
            tool: heading,
            ok,
            err,
            warn,
            add: ok,
            del: err,
            border,
            focus,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Theme {
    pub scene: Scene,
    pub canvas: Color,
    pub surface: Color,
    pub selected: Color,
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
        Scene::Afterglow.theme()
    }
}

impl Theme {
    pub fn illustrated(self) -> bool {
        self.scene != Scene::Terminal
    }

    pub fn name(self) -> &'static str {
        self.scene.name()
    }

    pub fn terminal() -> Self {
        Self {
            scene: Scene::Terminal,
            canvas: Color::Reset,
            surface: Color::Reset,
            selected: Color::Reset,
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
