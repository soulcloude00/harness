//! Shared ink, type and original pixel art for the desktop surfaces.
use rune::{Color, El, Shape, TextStyle, canvas, color::hex, el, text};
use rune_kit::Kit;

fn ink(value: &str) -> Color {
    hex(value).expect("valid theme color")
}

pub(super) fn theme(dark: bool) -> Kit {
    let mut k = Kit::neutral(dark);
    let c = &mut k.c;
    if dark {
        c.page = ink("#100f1c");
        c.bg_deep = ink("#100f1c");
        c.bg_base = ink("#171523");
        c.layer_01 = ink("#191725");
        c.layer_02 = ink("#232034");
        c.layer_03 = ink("#332b4b");
        c.layer_04 = ink("#42375d");
        c.bg_button_neutral = c.layer_02;
        c.text_base = ink("#f1edf9");
        c.text_muted = ink("#cac3dd");
        c.text_faint = ink("#a39cb9");
        c.text_accent = ink("#ceb1ff");
        c.border_muted = ink("#2a263e");
        c.border_base = ink("#363049");
        c.border_strong = ink("#53486d");
        c.bg_accent = ink("#ffb480");
        c.submit_fg = c.page;
        c.submit_icon = c.page;
        c.success.icon = ink("#7fdec0");
        c.warning.icon = ink("#ffbd8e");
        c.danger.icon = ink("#ff849d");
        c.info.icon = ink("#adbdff");
    } else {
        c.page = ink("#f8f7fc");
        c.bg_deep = ink("#f1eff8");
        c.layer_01 = Color::WHITE;
        c.layer_02 = ink("#f4f1fa");
        c.layer_03 = ink("#ebe5fa");
        c.text_base = ink("#241e34");
        c.text_muted = ink("#534b67");
        c.text_faint = ink("#716583");
        c.text_accent = ink("#6746aa");
        c.bg_accent = ink("#5b3e9d");
        c.border_muted = ink("#eeebf4");
        c.border_base = ink("#dfdbeb");
        c.submit_fg = Color::WHITE;
        c.submit_icon = Color::WHITE;
    }
    c.icon_accent = c.text_accent;
    c.border_focus = c.text_accent;
    k
}

pub(super) fn heading(k: &Kit, value: impl Into<String>, size: f32) -> El {
    text(value.into())
        .font(TextStyle::new(size, 650.0).lh(size + 7.0))
        .color(k.c.text_base)
}

pub(super) fn label(k: &Kit, value: impl Into<String>) -> El {
    text(value.into())
        .font(k.ty.small_medium)
        .color(k.c.text_faint)
}

pub(super) fn h_rule(k: &Kit) -> El {
    el().h(1.0).w_full().fill(k.c.border_base)
}

pub(super) fn v_rule(k: &Kit) -> El {
    el().w(1.0).h_full().fill(k.c.border_base)
}

pub(super) fn logo() -> El {
    let mut shape =
        Shape::new()
            .view_box(16., 16.)
            .rounded_rect([0., 0., 16., 16.], 4., ink("#322451"));
    for (y, (x, width, color)) in [
        (6., 4., "#ffedc3"),
        (4., 8., "#ffcf97"),
        (3., 10., "#ffab7d"),
        (3., 10., "#fa8995"),
        (2., 12., "#c06daa"),
        (4., 8., "#9464b1"),
    ]
    .into_iter()
    .enumerate()
    {
        shape = shape.rect([x, 3. + y as f32 * 1.8, width, 1.4], ink(color));
    }
    canvas(shape).size(28., 28.)
}

/// A dithered night sky for the setup guide. Merge adjacent pixels into
/// rects and build a single shape, keeping the layout tree small.
pub(super) fn panorama() -> El {
    const WIDTH: usize = 90;
    const HEIGHT: usize = 32;
    const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    let palette = [
        "#161226", "#241c41", "#3e2d66", "#664793", "#9057a2", "#bf6899", "#eb7c8d", "#ffa476",
        "#ffce91", "#fff0c9",
    ]
    .map(ink);
    let pixel = |x: usize, y: usize| {
        let dither = BAYER[y % 4][x % 4] as f32 / 16.;
        let dx = x as f32 - 56.;
        let depth = y as f32;
        let offset = dx.abs();
        let ridge = (x as f32 * 0.3).sin() + (x as f32 * 0.71).cos() * 0.65;
        let shade = if depth > 27. - 0.34 * offset + ridge {
            0.
        } else if depth > 22. - 0.2 * offset - ridge {
            1.3
        } else if depth >= 21. {
            let reflection = (1. - offset / 8.).max(0.) * if y.is_multiple_of(2) { 5. } else { 2. };
            3. + reflection + (x as f32 / 3. + depth * 2.).sin()
        } else if depth > 20. - 0.14 * offset + ridge * 1.3 {
            2.4
        } else if dx.hypot(depth - 15.) < 6.5 {
            9.
        } else if y < 10 && (x * 97 + y * 17 + x * y) % 121 == 7 {
            7.
        } else {
            depth * 0.24 + (1. - offset / 40.).max(0.) * depth * 0.21
        };
        (shade + dither) as usize
    };
    let mut sky = Shape::new().view_box(WIDTH as f32, HEIGHT as f32);
    for y in 0..HEIGHT {
        let mut start = 0;
        while start < WIDTH {
            let index = pixel(start, y);
            let mut end = start + 1;
            while end < WIDTH && pixel(end, y) == index {
                end += 1;
            }
            sky = sky.rect(
                [start as f32, y as f32, (end - start) as f32, 1.],
                palette[index.min(palette.len() - 1)],
            );
            start = end;
        }
    }
    canvas(sky).size(360., 128.).radius(12.)
}
