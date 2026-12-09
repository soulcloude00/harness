//! Lifecycle-state glyphs, ported from flokr's `icons.rs` (itself from herdr-icon-agent-ui).
//!
//! The state glyph says *how an agent is doing*; only it carries colour. Every mark here is a
//! single-width cell that renders without any extra font installed.

/// The working mark: a six-dot braille ring with one dot out, the gap travelling clockwise.
///
/// One frame differs from the next by a single dot, so the mark reads as one thing turning
/// rather than a cell repainting. Three rows by two columns is as near square as a braille cell
/// gets, so it sits level with the text beside it.
pub const SPIN: [&str; 6] = ["⠾", "⠷", "⠯", "⠟", "⠻", "⠽"];
/// One full turn: six frames at the 80 ms tick, so every redraw advances exactly one dot.
pub const SPIN_MS: u128 = 480;
/// Filled LED for blocked, idle and failed; colour alone separates them.
pub const LED: &str = "●";
/// Work that finished.
pub const DONE: &str = "✓";
/// Something that has not started, or is only a placeholder.
pub const QUIET: &str = "·";
/// A row waiting for a person: a chevron pointing at the name, breathing on the shared clock.
/// It sits in the column the selection bar uses, so a row says "you are here" or "come here".
pub const READY: &str = "▸";
/// The selection bar drawn in the same column as [`READY`].
pub const SELECTED: &str = "▌";
/// Tree connectors, the elbows `tree` draws a directory's children with.
pub const TREE_MID: &str = "├─";
pub const TREE_END: &str = "└─";
/// A vertical continuation under a [`TREE_MID`].
pub const TREE_BAR: &str = "│ ";
/// The swarm mark flokr puts on a card's head.
pub const HIVE: &str = "⬢";
/// The user-prompt mark.
pub const PROMPT: &str = "›";

/// The tick every animation in this crate is paced on.
pub const TICK_MS: u64 = 80;
/// One full breath of the [`READY`] chevron.
pub const PULSE_MS: u128 = 1400;
/// One lap of the approval card's border beam.
pub const BEAM_MS: u128 = 3200;

/// The spinner frame for a wall-clock instant, so every view agrees on one.
pub fn spin_frame(ms: u128) -> &'static str {
    SPIN[((ms / (SPIN_MS / SPIN.len() as u128)) % SPIN.len() as u128) as usize]
}

/// Whether a breathing cue is lit at wall-clock `ms`: on for half a beat, off for the other.
pub fn pulse_on(ms: u128) -> bool {
    ms % PULSE_MS < PULSE_MS / 2
}

/// Milliseconds since the Unix epoch — the clock the spinner, pulse and ages run on.
pub fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// An age in the few cells a row has for it: `42s`, `4m`, `1h05`.
pub fn age_ms(ms: u128) -> String {
    let s = ms / 1000;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m", s / 60)
    } else {
        format!("{}h{:02}", s / 3600, (s % 3600) / 60)
    }
}

/// A token count in at most five cells: `999`, `12.3k`, `4.1M`.
pub fn tokens(n: u64) -> String {
    if n < 1_000 {
        n.to_string()
    } else if n < 100_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else if n < 1_000_000 {
        format!("{}k", n / 1_000)
    } else {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    }
}

/// A cost with enough precision to be useful at agent scale.
pub fn money(cost: f64) -> String {
    if cost >= 100.0 {
        format!("${cost:.0}")
    } else if cost >= 1.0 {
        format!("${cost:.2}")
    } else {
        format!("${cost:.4}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spinner_advances_one_frame_per_tick() {
        assert_eq!(spin_frame(0), SPIN[0]);
        assert_eq!(spin_frame(80), SPIN[1]);
        assert_eq!(spin_frame(SPIN_MS), SPIN[0]);
        // Every frame is one single-width braille cell.
        for frame in SPIN {
            assert_eq!(frame.chars().count(), 1);
        }
    }

    #[test]
    fn pulse_breathes_on_and_off() {
        assert!(pulse_on(0));
        assert!(!pulse_on(PULSE_MS / 2));
        assert!(pulse_on(PULSE_MS));
    }

    #[test]
    fn ages_and_counts_fit_their_cells() {
        assert_eq!(age_ms(42_000), "42s");
        assert_eq!(age_ms(4 * 60_000 + 10), "4m");
        assert_eq!(age_ms(3_900_000), "1h05");
        assert_eq!(tokens(999), "999");
        assert_eq!(tokens(12_345), "12.3k");
        assert_eq!(tokens(250_000), "250k");
        assert_eq!(tokens(4_100_000), "4.1M");
        assert_eq!(money(0.01234), "$0.0123");
        assert_eq!(money(3.5), "$3.50");
    }
}
