//! A terminal cell is about twice as tall as it is wide. Its foreground and
//! background make two square pixels. Shade in scene coordinates first, then
//! quantize in screen coordinates so the dither stays locked to the pixel grid.
use super::theme::{Scene, Theme, rgb};
use ratatui::{
    Frame,
    layout::Rect,
    style::{Color, Style},
    text::{Line, Span},
};

// Each ramp fades into the corresponding theme's canvas at both edges.
fn ramp(scene: Scene) -> [Color; 16] {
    match scene {
        Scene::Afterglow => [
            0x100f1c, 0x19162e, 0x251e44, 0x392b61, 0x50397c, 0x714994, 0x91569b, 0xb36399,
            0xd57390, 0xec8786, 0xfba182, 0xffb882, 0xffcd92, 0xffdfa7, 0xffedc3, 0xfff7df,
        ],
        Scene::Dusk => [
            0x19131f, 0x221a2e, 0x30243f, 0x413052, 0x523961, 0x6d4773, 0x8c5481, 0xab6286,
            0xc37389, 0xe48a86, 0xf19f87, 0xfbb28a, 0xffc598, 0xffdaaf, 0xffe7c8, 0xfff1e5,
        ],
        Scene::Dither => [
            0x101214, 0x1f2226, 0x2e3236, 0x3c4044, 0x494d51, 0x595e62, 0x686c70, 0x777c80,
            0x878c91, 0x95999d, 0xa6abaf, 0xb8bcc0, 0xcdd0d3, 0xdce0e2, 0xe9eced, 0xf7f8f8,
        ],
        Scene::Aurora => [
            0x081522, 0x102338, 0x183555, 0x234975, 0x3659a2, 0x4e61ab, 0x447fc2, 0x3e9bbd,
            0x43b9b3, 0x55cfb2, 0x70e2bf, 0x80f1ce, 0x9bf9e2, 0xc0f9f4, 0xd6f7ff, 0xf5ffff,
        ],
        Scene::Grove => [
            0x0e1916, 0x152b24, 0x1a3b30, 0x1e4e40, 0x255f4c, 0x31705b, 0x477f67, 0x58947b,
            0x74a58a, 0x86b598, 0xa4c6a7, 0xc2d6a9, 0xdedfa6, 0xf4e1a2, 0xffebbd, 0xfff5d3,
        ],
        Scene::Sakura => [
            0xfff7f4, 0xfbe7ea, 0xf6d7df, 0xf6c3d1, 0xf5afc4, 0xe693b3, 0xcf719e, 0xb34a78,
            0xccabc8, 0xb49cbb, 0x9e88aa, 0x7f6e98, 0x67547a, 0x593f61, 0x4b354e, 0x352435,
        ],
        Scene::Terminal => unreachable!("native terminal colours have no illustration"),
    }
    .map(rgb)
}

const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

// Drawn at pixel resolution so the wordmark stays independent of the user's font.
const LOGO: [&[u8]; 7] = [
    b"              ##    ",
    b"              ##    ",
    b" ####   ##### ##### ",
    b"    ##  ### # ##  ##",
    b" #####  ##    ##  ##",
    b"##  ##  ##    ##  ##",
    b" #####  ##    ##  ##",
];

fn noise(x: i32, y: i32) -> f32 {
    let mut n = (x as u32).wrapping_mul(0x9e37_79b9) ^ (y as u32).wrapping_mul(0x85eb_ca6b);
    n = (n ^ (n >> 16)).wrapping_mul(0x7feb_352d);
    (n ^ (n >> 15)) as f32 / u32::MAX as f32
}

fn ridge(x: f32, seed: i32) -> f32 {
    let i = x.floor() as i32;
    let f = x - x.floor();
    noise(i, seed) * (1.0 - f) + noise(i + 1, seed) * f
}

/// A one-channel RGB change resends the whole terminal cell. Round just the
/// moving light, leaving the underlying gradients at full colour precision.
/// Six steps between ramp stops keep the largest change to a few RGB levels.
fn moving_light(value: f32) -> f32 {
    (value * 6.).round() / 6.
}

pub(super) fn mix(a: Color, b: Color, t: f32) -> Color {
    let (Color::Rgb(r, g, b), Color::Rgb(x, y, z)) = (a, b) else {
        return a;
    };
    let blend = |lo: u8, hi: u8| (lo as f32 + t * (hi as f32 - lo as f32)).round() as u8;
    Color::Rgb(blend(r, x), blend(g, y), blend(b, z))
}

struct Landscape {
    scene: Scene,
    ramp: [Color; 16],
    width: usize,
    height: usize,
    sun: f32,
    horizon: f32,
    time: f32,
}

impl Landscape {
    fn new(scene: Scene, width: usize, height: usize, ms: u128) -> Self {
        Self {
            scene,
            ramp: ramp(scene),
            width,
            height,
            sun: (width as f32 * 0.68).round(),
            horizon: (height as f32 * 0.70).round(),
            time: (ms % 3_600_000) as f32 / 1000.0,
        }
    }

    fn ink(&self, x: usize, y: usize, shade: f32) -> Color {
        let shade = shade.clamp(0., 15.);
        let threshold = (BAYER[y % 4][x % 4] as f32 + 0.5) / 16.;
        match self.scene {
            Scene::Afterglow => self.ramp[((shade + threshold) as usize).min(15)],
            // A four-tone screen print, independent of the sunset palette.
            Scene::Dither => self.ramp[5 * ((shade / 5. + threshold) as usize).min(3)],
            _ => {
                let index = shade as usize;
                mix(
                    self.ramp[index],
                    self.ramp[(index + 1).min(15)],
                    shade.fract(),
                )
            }
        }
    }

    fn pixel(&self, col: usize, row: usize) -> Color {
        let u = (col as f32 + 0.5) / self.width as f32;
        let v = (row as f32 + 0.5) / self.height as f32;
        let mut shade = match self.scene {
            Scene::Aurora => self.aurora(u, v),
            Scene::Grove => self.grove(u, v),
            Scene::Sakura => self.sakura(u, v),
            _ => self.lake(col, row),
        };
        let fade = (u.min(1. - u) * 10.).min(1.) * ((1. - v) * 6.).min(1.);
        // Sakura's ramp includes adjacent ink and petal colours. Fade in RGB.
        if self.scene == Scene::Sakura {
            return mix(self.ramp[0], self.ink(col, row, shade), fade);
        }
        shade *= fade;
        if matches!(self.scene, Scene::Afterglow | Scene::Dither)
            && self.width >= 54
            && self.height >= 15
        {
            let scale = (self.width / 72).min(self.height / 17).clamp(1, 4);
            let left = self.width * 27 / 100 - 10 * scale;
            let top = (self.height * 42 / 100).saturating_sub(7 * scale / 2);
            let letter = |x: usize, y: usize| {
                LOGO.get(y.wrapping_sub(top) / scale)
                    .and_then(|line| line.get(x.wrapping_sub(left) / scale))
                    == Some(&b'#')
            };
            if letter(col, row) {
                return self.ramp[15];
            }
            if letter(col.saturating_sub(1), row.saturating_sub(1)) {
                return self.ramp[if self.scene == Scene::Dither { 0 } else { 1 }];
            }
        }
        self.ink(col, row, shade)
    }

    /// Two slowly drifting curtains behind a broken, snow-capped ridge.
    fn aurora(&self, u: f32, v: f32) -> f32 {
        let x = u * self.width as f32;
        let y = v * self.height as f32;
        let t = self.time * 0.055;
        let mut glow = 0.;
        for (offset, phase, level) in [(0.15, 0., 5.), (0.34, 2., 8.)] {
            let center =
                offset + (u * 8.0 + t + phase).sin() * 0.12 + (u * 17. - t + phase).cos() * 0.045;
            let wave = (v - center) * if v < center { 4.5 } else { 17. };
            let ray =
                (0.7 + ridge(x * 0.42 + t, 22) * 0.3) * (0.75 + 0.25 * (u * 7. + phase).cos());
            glow += (1. - wave.abs()).max(0.) * level * ray;
        }
        let mut shade = v * 5. + moving_light(glow);
        if noise(x as i32, y as i32) > 0.985 {
            shade += 6. + moving_light((x + self.time * 0.62).sin());
        }
        shade *= (v * 7.).min(1.);
        let ridge =
            0.61 + (u * 19.).sin() * 0.065 - ridge(u * 12., 32) * 0.16 + ridge(u * 49., 5) * 0.045;
        if v > ridge {
            shade = if v - ridge < 0.03 + noise(x as i32, 6) * 0.032 && ridge < 0.52 {
                11. - ridge * 4.
            } else {
                2.2 + (v - ridge) * 8.
            };
        }
        if v > 0.69 {
            let wave = (x * 0.29 + y * 4. + t * 2.).sin();
            let fade = 1. - (v - 0.69) * 2.8;
            let light = (u * 12. + t).cos() * 2.3 + wave * 0.6;
            shade = 5.3 * fade + moving_light(light * fade);
        }
        let bank = (u - 0.53).abs();
        if v > 0.88 - bank * 0.65 + 0.04 * (u * 31.).sin() && bank > 0.17 + (v - 0.69) * 0.6 {
            shade = 0.9;
        }
        shade
    }

    /// Three layers of evergreens, with mist drifting behind the nearer trees.
    fn grove(&self, u: f32, v: f32) -> f32 {
        let aspect = self.width as f32 / self.height as f32;
        let distance = ((u - 0.62) * aspect).hypot(v - 0.37);
        let sun = (1. - distance * 1.1).max(0.);
        let mut shade = (4. + v * 7. + sun.powi(2) * 6.) * (v * 5.).min(1.);
        if distance < 0.108 {
            shade = 15.;
        }
        for (layer, n) in [54., 32., 18.].into_iter().enumerate() {
            let i = layer as f32;
            let position = u * n;
            let tree = position as i32;
            let seed = noise(tree, layer as i32 + 44);
            let base = 0.59 + i * 0.15 + 0.065 * (u * 8. + i * 1.9).sin() - (u - 0.58).abs() * 0.34;
            let height = (0.09 + i * 0.12) * (0.38 + seed * 0.85);
            let local = (v - base + height) / height;
            let branch = (position.fract() - 0.5).abs();
            let spread = local * 0.78 * (0.7 + 0.3 * (local * 5.).fract());
            if v > base || (local > 0. && branch < spread) {
                let mist = (u * 12. + self.time * 0.18 + i + v * 14.).sin() * 0.5;
                shade = (5.5 - i * 2.4)
                    + (v - base).max(0.) * 12.
                    + sun * (2. - i)
                    + moving_light(mist * (2. - i));
            }
        }
        shade
    }

    /// A pale paper sky, snow line, lake and blossom branches. Petals move on
    /// separate long arcs, leaving the backlit mountain stationary.
    fn sakura(&self, u: f32, v: f32) -> f32 {
        let aspect = self.width as f32 / self.height as f32;
        let d = ((u - 0.68) * aspect).hypot(v - 0.34);
        let mut shade = if d < 0.133 { 4.35 } else { v * 2.5 };
        let slope = (u - 0.56).abs();
        let mountain =
            0.33 + (slope - 0.025).max(0.).powf(0.72) * 0.91 + ridge(u * 40., 54) * 0.015;
        if v > mountain {
            let snow = v < 0.44 + ridge(u * 91., 3) * 0.105;
            shade = if snow {
                0.1 + slope * 7.
            } else {
                8.5 + ridge(u * 37., 8) * 0.9 + (v - mountain) * 4.
            };
        }
        if v > 0.7 {
            let ripple = (v * 210. + u * 5. + self.time * 0.27).sin() * 0.37;
            shade = 1.2 + (v - 0.7) * 2. + moving_light(ripple);
        }
        for (side, base) in [(u, 0.17), (1. - u, 0.34)] {
            let arch = base + side * 0.76 + (side * 13.).sin() * 0.06;
            let soft = (v - arch).abs();
            if side < 0.28 && soft < 0.04 * (1. - side / 0.28) {
                shade = 13.;
            }
            let bud = (side * 24.).fract().hypot((v * 10.).fract());
            let n = noise((side * 66.) as i32, (v * 32.) as i32);
            if side < 0.32 && soft < 0.2 * (1. - side / 0.32) + n * 0.05 && (bud < 0.85 || n > 0.49)
            {
                shade = 2.2 + n * 4.0;
            }
        }
        if v < 0.85 {
            let drift = u + 0.02 * (v * 9. + self.time * 0.38).sin();
            let fall = v - self.time * 0.042;
            let row = (fall * 7.).floor() as i32;
            let col = (drift * 17.).floor() as i32;
            if noise(col, row) > 0.82
                && (drift * 17.).rem_euclid(1.) < 0.2
                && (fall * 7.).rem_euclid(1.) < 0.24
            {
                shade = 5.3;
            }
        }
        shade
    }

    fn lake(&self, col: usize, row: usize) -> f32 {
        let w = self.width as f32;
        let h = self.height as f32;
        let x = col as f32 + 0.5;
        let y = row as f32 + 0.5;
        let u = x / w;
        let v = y / h;
        let dx = x - self.sun;
        let glow = (1.0 - dx.abs() / (w * 0.56)).max(0.0);
        let mut shade;
        if y < self.horizon {
            let r = (h * 0.193).min(w * 0.09);
            let dy = y - (self.horizon - r - h * 0.045);
            let distance = dx.hypot(dy);
            shade = (v * 9.0 + glow * v * 7.0 + glow.powi(3) * 2.2) * (v * 6.0).min(1.0);
            // An occasional meteor dissolves in the same dither as the sky.
            let phase = (self.time % 26.0) / 4.5;
            if phase < 1.0 && w >= 52.0 && h >= 16.0 {
                let tail = (u - (0.60 - phase * 0.20)) * w;
                let path = 0.11 + phase * 0.22 - tail * 0.012;
                if (0.0..9.0).contains(&tail) && (v - path).abs() * h < 0.5 {
                    shade +=
                        7.0 * (1.0 - tail / 9.0).powi(2) * (phase * std::f32::consts::PI).sin();
                }
            }
            if distance < r {
                shade = 13.8 - dy * 1.5 / r;
            } else if v < 0.38 && noise(col as i32, 93 + row as i32) > 0.985 {
                // Fixed star positions, slowly varying intensity.
                shade += 3.3 + (self.time * 0.84 + x * 5.0).sin() * 1.35;
            }
            // A few horizontal, sunlit wisps.
            if v > 0.30 && v < 0.60 && ridge(x * 0.1, row as i32 + 78) > 0.83 {
                shade = shade * 0.75 + 2.8;
            }
        } else {
            let depth = (y - self.horizon) / (h - self.horizon);
            let wave = (dx * 0.44 + self.time * 0.94 + y * 4.0).sin();
            let sparkle = ridge(x * 0.35 + wave * 0.38 + self.time * 0.24, row as i32);
            let beam = (1.0 - (dx + wave * 1.3).abs() / (h * (0.32 - depth * 0.14))).max(0.0);
            let fade = 1.0 - depth * 0.9;
            let light = (sparkle * 1.1 + beam * (4.0 + sparkle * 7.4)) * fade;
            // The other lake scenes already quantize their light in ink().
            shade = (3.0 + glow * 3.5) * fade
                + if self.scene == Scene::Dusk {
                    moving_light(light)
                } else {
                    light
                };
        }

        // Leave the centre of the valley open for the reflection.
        let side = ((u - 0.64).abs() * if u < 0.64 { 1.56 } else { 2.78 }).min(1.0);
        let far = 0.67 - side * 0.24 - ridge(u * 13.0, 17) * 0.14 - ridge(u * 39.0, 18) * 0.06;
        let mid = 0.71 - side * side * 0.34 - ridge(u * 16.0, 11) * 0.115;
        if v >= far && y < self.horizon {
            shade = 4.1 + glow * 2.0 + (v - far) * 3.0;
        }
        if v >= mid && v < 0.67 + side * 0.12 {
            shade = 2.3 + glow * 1.8 + (v - mid) * 2.0;
        }
        let coast = 0.74 + side * 0.28;
        let near = 0.88 - side * side * 0.49 - ridge(u * 14.0, 24) * 0.10;
        let trees = noise(col as i32, 5).powi(3) * side * 0.16;
        if v >= near - trees && v < coast {
            shade = 0.55 + (1.0 - side) * 1.7;
        }
        shade
    }
}

pub fn draw(frame: &mut Frame, area: Rect, ms: u128, theme: Theme) {
    if !theme.illustrated() {
        return;
    }
    let scene = Landscape::new(
        theme.scene,
        area.width as usize,
        area.height as usize * 2,
        ms,
    );
    for y in 0..area.height {
        for x in 0..area.width {
            let top = scene.pixel(x as usize, y as usize * 2);
            let bottom = scene.pixel(x as usize, y as usize * 2 + 1);
            let cell = &mut frame.buffer_mut()[(area.x + x, area.y + y)];
            cell.set_symbol(if top == bottom { " " } else { "▀" })
                .set_fg(top)
                .set_bg(bottom);
        }
    }
}

/// Echo the palette in one quiet row of the active session. A slow pulse is
/// confined to the leading edge, so running a job doesn't animate the whole frame.
pub fn horizon(width: usize, time: Option<u128>, t: Theme) -> Line<'static> {
    let mut spans = Vec::new();
    let n = width.min(26);
    for i in 0..n {
        let fraction = i as f32 / n as f32;
        let light = time.map_or(0.0, |ms| {
            let x = (ms % 5400) as f32 / 5400.0;
            (1.0 - (x * 1.4 - 0.2 - fraction).abs() * 5.0).max(0.0)
        });
        let color = mix(
            t.border,
            t.accent,
            ((1. - fraction).powi(2) * 0.68 + light * 0.3).min(1.),
        );
        let glyph = if matches!(t.scene, Scene::Afterglow | Scene::Dither) && fraction < 0.6 {
            if fraction < 0.22 { "▒" } else { "░" }
        } else {
            "─"
        };
        spans.push(Span::styled(glyph, Style::default().fg(color)));
    }
    spans.push(Span::styled(
        "─".repeat(width - n),
        Style::default().fg(t.border),
    ));
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fullscreen_motion_preserves_the_palette_with_small_frame_diffs() {
        // One changed half-block resends a whole terminal cell. Sample at the
        // welcome screen's 125 ms cadence without relying on a wall clock.
        let (width, rows) = (176, 41);
        for scene in Scene::ALL {
            if scene == Scene::Terminal {
                continue;
            }
            let mut colors = std::collections::HashSet::new();
            let mut changes = 0;
            for time in [0, 1_500, 7_900, 17_340] {
                let from = Landscape::new(scene, width, rows * 2, time);
                let to = Landscape::new(scene, width, rows * 2, time + 125);
                let mut changed = 0;
                for y in 0..rows {
                    for x in 0..width {
                        let cell = |s: &Landscape| [s.pixel(x, y * 2), s.pixel(x, y * 2 + 1)];
                        let before = cell(&from);
                        if time == 0 {
                            colors.extend(before);
                        }
                        changed += usize::from(before != cell(&to));
                    }
                }
                let limit = if scene == Scene::Aurora { 12 } else { 6 };
                assert!(
                    changed * 100 < width * rows * limit,
                    "{scene:?}: {changed} cells"
                );
                changes += changed;
            }
            assert!(changes > 0, "{scene:?} froze");
            match scene {
                Scene::Afterglow => assert_eq!(colors.len(), 16),
                Scene::Dither => assert_eq!(colors.len(), 4),
                _ => assert!(colors.len() > 350, "{scene:?} lost its smooth gradient"),
            }
        }
    }

    #[test]
    fn animation_changes_highlights_without_redrawing_the_whole_sky() {
        let a = Landscape::new(Scene::Afterglow, 92, 24, 0);
        let b = Landscape::new(Scene::Afterglow, 92, 24, 700);
        let mut changed = 0;
        for y in 0..24 {
            for x in 0..92 {
                changed += usize::from(a.pixel(x, y) != b.pixel(x, y));
            }
        }
        assert!((8..300).contains(&changed), "{changed} pixels changed");
    }
}
