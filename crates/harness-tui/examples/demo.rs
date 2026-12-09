//! Animated fake agents, to eyeball the dashboard.
//!
//! `cargo run -p harness-tui --example demo` runs it live (q quits).
//! `cargo run -p harness-tui --example demo -- --snapshot [campaign]` prints one frame as text.

use harness_tui::{
    Action, AgentRow, AgentStatus, CampaignView, DashboardState, ExperimentRow, LogKind,
    PendingApproval, Target, View, glyphs, render,
};

const SCRIPT: [(&str, &str); 6] = [
    ("tool", "shell cargo test -p parser"),
    (
        "ok",
        "exit: 1\n3 passed; 1 failed\nthread 'parse_nested' panicked at src/lib.rs:88",
    ),
    (
        "say",
        "The nested case fails because the depth counter is never decremented.",
    ),
    ("tool", "edit_file src/lib.rs"),
    ("ok", "replaced 1 occurrence"),
    (
        "say",
        "Fixed: decrement depth on close. Re-running the suite.",
    ),
];

fn seed() -> DashboardState {
    let mut s = DashboardState::new("swarm", "demo · 5 agents · scripted model");
    let tasks = [
        ("fix-parser", "Fix the failing nested-parse test"),
        ("perf", "Profile the tokenizer and cut allocations"),
        ("docs", "Document the public API of the context planner"),
        ("migrate", "Move the CLI to the new provider registry"),
        ("bench", "Run the scaffold ablation and summarise it"),
    ];
    for (i, (name, task)) in tasks.iter().enumerate() {
        let mut a = AgentRow::new(i, *name, "opus-sim", *task);
        a.push_log(LogKind::User, *task);
        s.agents.push(a);
    }
    s.campaign = Some(CampaignView {
        name: "Nanochat Training Lab".into(),
        mode: "training".into(),
        metric_name: "val_bpb".into(),
        direction_lower_is_better: true,
        experiments: (0..18)
            .map(|i| {
                let metric = 1.4 - (i as f64).sqrt() * 0.08 + ((i * 7) % 5) as f64 * 0.02;
                ExperimentRow {
                    iteration: i,
                    status: match i % 5 {
                        0 | 3 => "keep",
                        4 => "crash",
                        _ => "discard",
                    }
                    .into(),
                    metric: (i % 5 != 4).then_some(metric),
                    hypothesis: format!("try lr schedule variant {i}"),
                    reason: "metric moved within noise".into(),
                    is_best: i == 15,
                }
            })
            .collect(),
        notes: vec![
            "warmup over 200 steps is consistently better".into(),
            "crashes cluster around batch size 64".into(),
        ],
    });
    s
}

/// Advance the fake swarm one tick.
fn step(s: &mut DashboardState, tick: u64) {
    let now = glyphs::now_ms();
    for a in &mut s.agents {
        let phase = tick + a.id as u64 * 9;
        if a.status == AgentStatus::Queued && tick >= a.id as u64 * 6 {
            a.status = AgentStatus::Working;
            a.started_ms = Some(now);
        }
        if a.status != AgentStatus::Working {
            a.push_tokens(0.0);
            continue;
        }
        let burst = ((phase * 37) % 400) as f64;
        a.push_tokens(burst);
        a.input_tokens += burst as u64 * 3;
        a.output_tokens += burst as u64 / 4;
        a.cost = Some(a.input_tokens as f64 * 3e-6 + a.output_tokens as f64 * 15e-6);
        if phase.is_multiple_of(12) {
            let (kind, text) = SCRIPT[(phase as usize / 12 + a.id) % SCRIPT.len()];
            a.streaming.clear();
            match kind {
                "tool" => {
                    a.turns += 1;
                    a.last_tool = text.split_whitespace().next().map(str::to_string);
                    a.push_log(LogKind::ToolCall, text);
                }
                "ok" => a.push_log(
                    LogKind::ToolResult {
                        ok: !text.contains("failed"),
                    },
                    text,
                ),
                _ => a.push_log(LogKind::Assistant, text),
            }
        } else {
            a.streaming
                .push_str(["think", "ing ", "about ", "it… "][phase as usize % 4]);
        }
        if a.id == 1 && phase % 60 == 30 && a.pending.is_none() {
            a.status = AgentStatus::Blocked;
            a.pending = Some(PendingApproval {
                id: phase,
                tool: "shell".into(),
                summary: "rm -rf target/criterion && cargo bench".into(),
            });
        }
        if a.id == 2 && a.turns >= 3 {
            a.status = AgentStatus::Done;
            a.finished_ms = Some(now);
            a.streaming.clear();
        }
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut state = seed();
    if args.iter().any(|a| a == "--snapshot") {
        for tick in 0..120 {
            step(&mut state, tick);
        }
        if args.iter().any(|a| a == "campaign") {
            state.view = View::Campaign;
        }
        state.selected = 1;
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(130, 36)).unwrap();
        terminal.draw(|f| render(f, &state, glyphs::now_ms()))?;
        let buf = terminal.backend().buffer();
        for y in 0..buf.area.height {
            let line: String = (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect();
            println!("{line}");
        }
        return Ok(());
    }

    let mut tick = 0;
    harness_tui::run(
        &mut state,
        |s| {
            tick += 1;
            step(s, tick);
            true
        },
        |s, action| match action {
            Action::Approve { agent, .. } | Action::Reject { agent, .. } => {
                if let Some(a) = s.agent_mut(agent) {
                    let verdict = if matches!(action, Action::Approve { .. }) {
                        "approved"
                    } else {
                        "denied"
                    };
                    a.push_log(LogKind::Info, format!("operator {verdict} the call"));
                }
            }
            Action::Cancel { agent } => {
                if let Some(a) = s.agent_mut(agent) {
                    a.status = AgentStatus::Failed;
                    a.finished_ms = Some(glyphs::now_ms());
                    a.push_log(LogKind::Error, "cancelled by operator");
                }
            }
            Action::SendPrompt {
                target,
                agent,
                text,
            } => {
                for a in &mut s.agents {
                    if target == Target::All || a.id == agent {
                        a.push_log(LogKind::User, text.clone());
                        a.status = AgentStatus::Working;
                        a.finished_ms = None;
                    }
                }
                s.status_line = format!("sent: {text}");
            }
            Action::Refresh => s.status_line = "refreshed".into(),
            Action::None | Action::Quit => {}
        },
    )
}
