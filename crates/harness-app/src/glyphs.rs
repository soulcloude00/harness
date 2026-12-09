//! Status glyphs shared with the terminal dashboard, ported from flokr (MIT; see
//! `THIRD_PARTY_NOTICES.md`): a six-dot braille spinner whose gap travels round the rim, filled
//! LEDs for states that need a look, a check for finished work, and a chevron for "needs you".

use harness_core::ExperimentStatus;

/// One turn of the working spinner; each frame differs from the next by a single dot.
pub const SPIN: [&str; 6] = ["⠾", "⠷", "⠯", "⠟", "⠻", "⠽"];
/// Milliseconds per spinner frame (flokr's sidebar tick).
pub const FRAME_MS: f64 = 80.0;
pub const LED: &str = "●";
pub const DONE: &str = "✓";
pub const QUIET: &str = "·";
pub const READY: &str = "▸";

/// Spinner frame index for a clock in seconds.
pub fn frame_index(seconds: f64) -> usize {
    if !seconds.is_finite() || seconds < 0.0 {
        return 0;
    }
    ((seconds * 1000.0 / FRAME_MS) as usize) % SPIN.len()
}

pub fn spin(frame: usize) -> &'static str {
    SPIN[frame % SPIN.len()]
}

/// The glyph a ledger row wears for its status.
pub fn status(status: ExperimentStatus, frame: usize) -> &'static str {
    match status {
        ExperimentStatus::Keep => DONE,
        ExperimentStatus::Discard => QUIET,
        ExperimentStatus::Crash | ExperimentStatus::Timeout | ExperimentStatus::Blocked => LED,
        ExperimentStatus::WaitingForHuman => READY,
        ExperimentStatus::Running | ExperimentStatus::Planned => spin(frame),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spinner_advances_one_frame_per_tick() {
        assert_eq!(frame_index(0.0), 0);
        assert_eq!(frame_index(0.081), 1);
        assert_eq!(frame_index(0.48), 0);
        assert_eq!(frame_index(f64::NAN), 0);
        assert_eq!(status(ExperimentStatus::Keep, 3), DONE);
        assert_eq!(status(ExperimentStatus::Running, 2), SPIN[2]);
    }
}
