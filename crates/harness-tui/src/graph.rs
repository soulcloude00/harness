//! A gotop-style line graph drawn in braille, ported nearly verbatim from flokr's `graph.rs`.
//!
//! One terminal cell is a braille cell: two dot columns by four dot rows, so a 25x4 strip is a
//! 50x16 plot — enough for several lines to keep their own shape, and it costs no font.
//!
//! A cell cannot hold two colours, so a cell that several lines cross is drawn in the colour of
//! whichever line put the most dots in it, ties going to the line drawn first. Counting dots keeps
//! the busiest line owning a cell, which is the one worth seeing.

use ratatui::prelude::*;

/// Braille dot bits by (row, column) inside a cell, row-major. The fourth row is the two high
/// bits because braille was six dots before it was eight, so the order is written out.
pub(crate) const DOTS: [u8; 8] = [0x01, 0x08, 0x02, 0x10, 0x04, 0x20, 0x40, 0x80];
const BRAILLE: u32 = 0x2800;
/// Dot columns and rows in one terminal cell.
const CW: usize = 2;
const CH: usize = 4;

/// The dot grid, plus who owns each cell's colour.
struct Canvas {
    w: usize,
    h: usize,
    mask: Vec<u8>,
    owner: Vec<u16>,
    score: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Canvas {
        Canvas {
            w,
            h,
            mask: vec![0; w * h],
            owner: vec![0; w * h],
            score: vec![0; w * h],
        }
    }

    /// Lay one line's dots down and settle the colour of every cell it touched.
    fn stroke(&mut self, dots: &[(usize, usize)], line: u16) {
        let mut hits: Vec<u8> = vec![0; self.w * self.h];
        for (x, y) in dots {
            if *x >= self.w * CW || *y >= self.h * CH {
                continue;
            }
            let i = (y / CH) * self.w + (x / CW);
            let bit = DOTS[(y % CH) * CW + (x % CW)];
            if self.mask[i] & bit == 0 {
                self.mask[i] |= bit;
                hits[i] = hits[i].saturating_add(1);
            }
        }
        for (i, hit) in hits.into_iter().enumerate() {
            if hit > self.score[i] {
                self.score[i] = hit;
                self.owner[i] = line;
            }
        }
    }

    /// The grid as rows of styled spans, top row first. Untouched cells are spaces, so the
    /// background shows through them.
    fn rows(&self, colors: &[Color]) -> Vec<Line<'static>> {
        (0..self.h)
            .map(|y| {
                let mut spans: Vec<Span<'static>> = vec![];
                for x in 0..self.w {
                    let i = y * self.w + x;
                    let (ch, hue) = match self.mask[i] {
                        0 => (' ', None),
                        m => (
                            char::from_u32(BRAILLE + m as u32).unwrap_or(' '),
                            colors.get(self.owner[i] as usize).copied(),
                        ),
                    };
                    // Runs of one colour merge into one span.
                    match (spans.last_mut(), hue) {
                        (Some(last), Some(c)) if last.style.fg == Some(c) => {
                            last.content.to_mut().push(ch)
                        }
                        (Some(last), None) if last.style.fg.is_none() => {
                            last.content.to_mut().push(ch)
                        }
                        _ => spans.push(match hue {
                            Some(c) => Span::styled(ch.to_string(), Style::default().fg(c)),
                            None => Span::raw(ch.to_string()),
                        }),
                    }
                }
                Line::from(spans)
            })
            .collect()
    }
}

/// Plot `series` — each a run of `0.0..=1.0` values, oldest first, with its colour — as `height`
/// rows of `width` cells, newest sample against the right edge.
///
/// Each sample owns one dot column and is joined to the one before it by a vertical run, so a line
/// stays a line across a jump. A pane too narrow for the whole history drops the oldest samples
/// rather than squashing them. Values outside `0..=1` are clamped; use [`plot_scaled`] for raw
/// data.
pub fn plot(series: &[(&[f64], Color)], width: u16, height: u16) -> Vec<Line<'static>> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return vec![];
    }
    let mut canvas = Canvas::new(w, h);
    let (cols, rows) = (w * CW, h * CH);
    for (s, (data, _)) in series.iter().enumerate() {
        let take = data.len().min(cols);
        let data = &data[data.len() - take..];
        let mut dots: Vec<(usize, usize)> = vec![];
        let mut prev: Option<usize> = None;
        for (i, v) in data.iter().enumerate() {
            let x = cols - take + i;
            let y = row_of(*v, rows);
            // Zero is the bottom row rather than nothing: an idle line draws a floor.
            let from = prev.unwrap_or(y);
            for y in from.min(y)..=from.max(y) {
                dots.push((x, y));
            }
            prev = Some(y);
        }
        canvas.stroke(&dots, s as u16);
    }
    let colors: Vec<Color> = series.iter().map(|(_, c)| *c).collect();
    canvas.rows(&colors)
}

/// The range [`plot_scaled`] mapped onto the plot's height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    pub min: f64,
    pub max: f64,
}

/// Plot raw values, scaling every series onto one shared `min..=max` taken from the finite values
/// across all of them. Non-finite samples are drawn on the floor. Returns the scale used, or
/// `None` when there is no finite data. A flat series sits in the middle of the plot.
pub fn plot_scaled(
    series: &[(&[f64], Color)],
    width: u16,
    height: u16,
) -> (Vec<Line<'static>>, Option<Scale>) {
    let finite = series
        .iter()
        .flat_map(|(data, _)| data.iter().copied())
        .filter(|v| v.is_finite());
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in finite {
        min = min.min(v);
        max = max.max(v);
    }
    if min > max {
        return (plot(&[], width, height), None);
    }
    let scaled: Vec<Vec<f64>> = series
        .iter()
        .map(|(data, _)| data.iter().map(|v| unit(*v, min, max)).collect())
        .collect();
    let refs: Vec<(&[f64], Color)> = scaled
        .iter()
        .zip(series)
        .map(|(data, (_, c))| (data.as_slice(), *c))
        .collect();
    (plot(&refs, width, height), Some(Scale { min, max }))
}

/// Map `v` from `min..=max` to `0..=1`; a degenerate range puts everything at the midpoint.
pub fn unit(v: f64, min: f64, max: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    if (max - min).abs() < f64::EPSILON {
        return 0.5;
    }
    ((v - min) / (max - min)).clamp(0.0, 1.0)
}

/// Resample `data` to `cols` points by linear interpolation, so a short series (a campaign's
/// dozen iterations) spans the whole plot instead of huddling against the right edge. A series
/// already at least `cols` long, or shorter than two points, is returned unchanged.
pub fn stretch(data: &[f64], cols: usize) -> Vec<f64> {
    if data.len() < 2 || data.len() >= cols {
        return data.to_vec();
    }
    let last = (data.len() - 1) as f64;
    (0..cols)
        .map(|i| {
            let t = i as f64 * last / (cols - 1) as f64;
            let lo = t.floor() as usize;
            let hi = (lo + 1).min(data.len() - 1);
            let f = t - lo as f64;
            data[lo] + (data[hi] - data[lo]) * f
        })
        .collect()
}

/// Which dot row a `0..=1` value sits on, counting down from the top.
fn row_of(v: f64, rows: usize) -> usize {
    let top = rows.saturating_sub(1) as f64;
    let v = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((1.0 - v) * top).round() as usize
}

/// A filled sparkline in braille, one row tall: `levels` are dot heights `0..=4`, oldest first,
/// newest against the right edge, two samples to a cell.
pub fn spark(levels: &[u8], cells: usize) -> String {
    let take = levels.len().min(cells * CW);
    let data = &levels[levels.len() - take..];
    let lead = cells * CW - take;
    (0..cells)
        .map(|x| {
            let mut mask = 0u8;
            for c in 0..CW {
                let i = x * CW + c;
                if i < lead {
                    continue;
                }
                let h = (data[i - lead] as usize).min(CH);
                for r in CH - h..CH {
                    mask |= DOTS[r * CW + c];
                }
            }
            match mask {
                0 => ' ',
                m => char::from_u32(BRAILLE + m as u32).unwrap_or(' '),
            }
        })
        .collect()
}

/// [`spark`] in colour bands: each cell wears the hue its taller sample reaches, the first colour
/// at the ceiling and the last on the floor.
pub fn spark_hued(levels: &[u8], cells: usize, colors: &[Color]) -> Vec<Span<'static>> {
    let take = levels.len().min(cells * CW);
    let data = &levels[levels.len() - take..];
    let lead = cells * CW - take;
    let mut spans: Vec<Span<'static>> = vec![];
    for (x, ch) in spark(levels, cells).chars().enumerate() {
        let peak = (0..CW)
            .filter_map(|c| {
                (x * CW + c)
                    .checked_sub(lead)
                    .map(|i| (data[i] as usize).min(CH))
            })
            .max()
            .unwrap_or(0);
        let hue = (peak > 0 && !colors.is_empty()).then(|| colors[(CH - peak) * colors.len() / CH]);
        match (spans.last_mut(), hue) {
            (Some(last), h) if last.style.fg == h => last.content.to_mut().push(ch),
            _ => spans.push(match hue {
                Some(c) => Span::styled(ch.to_string(), Style::default().fg(c)),
                None => Span::raw(ch.to_string()),
            }),
        }
    }
    spans
}

/// Raw samples as [`spark`] levels `1..=4` relative to their own maximum (zero stays a floor).
pub fn levels(samples: &[f64]) -> Vec<u8> {
    let max = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    samples
        .iter()
        .map(|v| {
            if max <= 0.0 || !v.is_finite() || *v <= 0.0 {
                1
            } else {
                (1.0 + (v / max) * 3.0).round().clamp(1.0, 4.0) as u8
            }
        })
        .collect()
}

/// Eighths of a block, for a one-cell load meter.
const BARS: [&str; 8] = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];

/// The single cell a `0..=1` load fills.
pub fn bar(v: f32) -> &'static str {
    let i = (v.clamp(0.0, 1.0) * BARS.len() as f32).ceil() as usize;
    BARS[i.saturating_sub(1).min(BARS.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(lines: &[Line]) -> Vec<String> {
        lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    }

    #[test]
    fn a_flat_idle_line_draws_a_floor() {
        let data = [0.0; 8];
        let out = text(&plot(&[(&data, Color::Green)], 4, 2));
        assert_eq!(out[0], "    ");
        assert_eq!(out[1], "⣀⣀⣀⣀");
    }

    #[test]
    fn a_pegged_line_draws_a_ceiling() {
        let data = [1.0; 4];
        let out = text(&plot(&[(&data, Color::Green)], 2, 2));
        assert_eq!(out[0], "⠉⠉");
        assert_eq!(out[1], "  ");
    }

    #[test]
    fn a_jump_stays_one_line() {
        let data = [0.0, 1.0];
        let out = text(&plot(&[(&data, Color::Green)], 1, 2));
        assert_eq!(out, vec!["⢸".to_string(), "⣸".to_string()]);
    }

    #[test]
    fn the_newest_sample_is_against_the_right_edge() {
        let data = [vec![0.0; 20], vec![1.0; 2]].concat();
        let out = text(&plot(&[(&data, Color::Green)], 2, 1));
        assert_eq!(out[0], "⣀⡏");
    }

    #[test]
    fn a_busy_line_keeps_its_own_colour() {
        let a = [0.0, 0.0];
        let b = [1.0, 0.0];
        let lines = plot(&[(&a, Color::Green), (&b, Color::Red)], 1, 1);
        let cell = lines[0].spans.first().expect("a cell");
        assert_eq!(cell.style.fg, Some(Color::Red));
    }

    #[test]
    fn nothing_banked_draws_nothing() {
        assert_eq!(text(&plot(&[], 3, 1)), vec!["   ".to_string()]);
        assert!(plot(&[], 0, 4).is_empty());
        assert!(plot(&[], 4, 0).is_empty());
    }

    #[test]
    fn a_single_point_is_one_dot_at_the_right_edge() {
        let data = [1.0];
        let out = text(&plot(&[(&data, Color::Green)], 2, 1));
        // The top-right dot of the last cell only.
        assert_eq!(out[0], " ⠈");
    }

    #[test]
    fn scaled_plots_share_one_range() {
        let a = [10.0, 20.0];
        let b = [15.0, f64::NAN];
        let (lines, scale) = plot_scaled(&[(&a, Color::Green), (&b, Color::Red)], 2, 1);
        assert_eq!(
            scale,
            Some(Scale {
                min: 10.0,
                max: 20.0
            })
        );
        assert_eq!(lines.len(), 1);
        let (_, none) = plot_scaled(&[(&[f64::NAN], Color::Green)], 2, 1);
        assert!(none.is_none());
        assert_eq!(unit(5.0, 5.0, 5.0), 0.5);
    }

    #[test]
    fn a_spark_stacks_two_samples_a_cell_from_the_floor() {
        assert_eq!(spark(&[4, 4], 1), "⣿");
        assert_eq!(spark(&[1, 1], 1), "⣀");
        assert_eq!(spark(&[0, 4], 1), "⢸");
        assert_eq!(spark(&[4, 0], 1), "⡇");
        assert_eq!(spark(&[2], 2), " ⢠");
        assert_eq!(spark(&[1, 2, 3, 4], 2), "⣠⣾");
        assert_eq!(spark(&[4, 4, 4, 1, 1], 1), "⣀");
        assert_eq!(spark(&[], 3), "   ");
        assert_eq!(spark(&[9, 9], 1), "⣿");
    }

    #[test]
    fn a_hued_spark_bands_by_height() {
        let hues = [Color::Magenta, Color::Yellow, Color::Green, Color::Cyan];
        let out = spark_hued(&[4, 4, 1, 1, 0, 0, 2, 3], 4, &hues);
        let text: String = out.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, spark(&[4, 4, 1, 1, 0, 0, 2, 3], 4));
        let fg: Vec<Option<Color>> = out.iter().map(|s| s.style.fg).collect();
        assert_eq!(
            fg,
            vec![
                Some(Color::Magenta),
                Some(Color::Cyan),
                None,
                Some(Color::Yellow)
            ]
        );
    }

    #[test]
    fn stretch_spans_the_plot_and_keeps_endpoints() {
        let out = stretch(&[0.0, 1.0], 5);
        assert_eq!(out, vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(stretch(&[3.0], 5), vec![3.0]);
        assert_eq!(stretch(&[1.0, 2.0, 3.0], 2), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn levels_scale_to_their_own_peak() {
        assert_eq!(levels(&[0.0, 5.0, 10.0]), vec![1, 3, 4]);
        assert_eq!(levels(&[0.0, 0.0]), vec![1, 1]);
    }

    #[test]
    fn the_load_bar_runs_from_a_tick_over_to_flat_out() {
        assert_eq!(bar(0.0), "▁");
        assert_eq!(bar(1.0), "█");
        assert_eq!(bar(0.5), "▄");
    }
}
