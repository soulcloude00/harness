//! Terminal dashboard components for the research harness.
//!
//! The visual language — the braille spinner, status LEDs, the breathing "needs you" chevron,
//! tree elbows, the braille line graph and the travelling border beam — is ported from
//! [flokr](https://github.com/stackedlol/flokr) (MIT; see `THIRD_PARTY_NOTICES.md`).
//!
//! This crate deliberately does not depend on `harness-core`: it owns a plain data model
//! ([`DashboardState`], [`AgentRow`], [`CampaignView`]) that callers fill from whatever engine
//! they drive, and it reports operator intent back as [`Action`]s.
#![forbid(unsafe_code)]

pub mod dashboard;
pub mod glyphs;
pub mod graph;
mod render;
pub mod theme;

pub use dashboard::{
    Action, AgentRow, AgentStatus, CampaignView, DashboardState, ExperimentRow, InputState,
    LogKind, LogLine, PendingApproval, Target, View, handle_key, render, run,
};
pub use theme::Palette;
