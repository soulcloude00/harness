use super::{
    h_rule, heading, label,
    ledger::{metric, status_color},
    scroll,
};
use crate::{state::AppState, worker};
use harness_core::{ExperimentRecord, MemoryKind};
use rune::{El, col, el, row, text};
use rune_kit::{Button, ButtonVariant, ControlSize, Kit, SegmentedControl, TextInput};

pub(super) fn panel(s: &AppState, k: &Kit, width: f32) -> El {
    let tabs = SegmentedControl::new(&["Detail", "Memory", "Program"], Some(s.inspector_tab))
        .label("Inspector tab")
        .width(None)
        .on_pick(|s: &mut AppState, i, _| s.inspector_tab = i)
        .build(k);
    let (key, body) = match s.inspector_tab {
        1 => ("memory", memory_panel(s, k)),
        2 => ("program", program_panel(s, k)),
        _ => (
            "detail",
            s.selected_experiment().map_or_else(
                || {
                    empty_panel(
                        k,
                        "No experiments yet",
                        "Run the baseline to see your first measurement here.",
                    )
                },
                |e| detail(k, e),
            ),
        ),
    };
    col()
        .key("inspector")
        .role("complementary")
        .label("Inspector")
        .w(width)
        .h_full()
        .fill(k.c.layer_01)
        .child(col().w_full().padding(14.).child(tabs))
        .child(h_rule(k))
        .child(scroll(key, body, k))
}

fn note(k: &Kit, title: &str, body: impl Into<String>, code: bool) -> El {
    col().w_full().gap(6.).child(label(k, title)).child(
        text(body.into())
            .font(if code { k.ty.mono } else { k.ty.body })
            .color(k.c.text_muted)
            .wrap(),
    )
}

fn detail(k: &Kit, e: &ExperimentRecord) -> El {
    let mut body = col()
        .w_full()
        .padding(18.)
        .gap(18.)
        .child(
            row()
                .w_full()
                .center_y()
                .child(label(k, format!("Experiment  #{:02}", e.iteration)))
                .child(el().grow(1.))
                .child(
                    text(e.status.label())
                        .font(k.ty.ui_medium)
                        .color(status_color(k, e.status)),
                ),
        )
        .child(heading(k, &e.hypothesis, 18.).wrap());
    let mut stats = row().w_full().gap(18.);
    let mut measured = false;
    for (name, value) in [
        ("Metric", e.metric_value.map(metric)),
        ("Duration", e.duration_secs.map(|v| format!("{v:.1}s"))),
        ("Memory", e.memory_mb.map(|v| format!("{v:.1} MB"))),
    ] {
        if let Some(value) = value {
            stats = stats.child(
                col()
                    .gap(3.)
                    .child(label(k, name))
                    .child(text(value).font(k.ty.mono).color(k.c.text_base)),
            );
            measured = true;
        }
    }
    if measured {
        body = body.child(stats);
    }
    body = body.child(h_rule(k));
    for (name, detail) in [
        ("Decision", &e.decision_reason),
        ("Changes", &e.mutation_summary),
    ] {
        if !detail.trim().is_empty() {
            body = body.child(note(k, name, detail, false));
        }
    }
    for (name, commit) in [("Before", &e.commit_before), ("After", &e.commit_after)] {
        if let Some(value) = commit {
            body = body.child(note(k, name, value, true));
        }
    }
    body = body.child(note(
        k,
        "Artifacts",
        e.artifact_dir.display().to_string(),
        true,
    ));
    if !e.log_tail.trim().is_empty() {
        body = body.child(
            note(k, "Last output", &e.log_tail, true)
                .padding(12.)
                .radius(8.)
                .fill(k.c.bg_deep),
        );
    }
    body
}

fn memory_panel(s: &AppState, k: &Kit) -> El {
    let Some(ledger) = &s.ledger else {
        return empty_panel(
            k,
            "No memory",
            "Load a campaign to inspect distilled knowledge.",
        );
    };
    let ingest_input = TextInput::new(&s.source_input)
        .placeholder("paper.pdf, notes.md, or https://…")
        .label("Paper or evidence source")
        .width(None)
        .on_edit(|s: &mut AppState| &mut s.source_input)
        .build(k);
    let ingest_button = Button::new("Ingest")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Small)
        .disabled(s.busy() || s.source_input.text.trim().is_empty())
        .on_press(worker::ingest_source)
        .build(k)
        .key("ingest-source");
    let mut body = col()
        .w_full()
        .padding(12.0)
        .gap(8.0)
        .child(heading(k, "Add evidence", 16.))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .center_y()
                .child(ingest_input)
                .child(ingest_button),
        )
        .child(h_rule(k));
    if ledger.memory.is_empty() {
        return body.child(
            col()
                .w_full()
                .padding(12.0)
                .gap(6.0)
                .child(
                    text("Memory is empty")
                        .font(k.ty.ui_medium)
                        .color(k.c.text_base),
                )
                .child(
                    text("Import a source or run a baseline to start collecting evidence.")
                        .font(k.ty.small)
                        .color(k.c.text_faint)
                        .wrap(),
                ),
        );
    }
    for item in ledger.memory.iter().rev() {
        let (label, color) = match item.kind {
            MemoryKind::PositiveResult => ("positive", k.c.success.icon),
            MemoryKind::NegativeResult => ("negative", k.c.warning.icon),
            MemoryKind::CrashPattern => ("crash", k.c.danger.icon),
            MemoryKind::MetaRecommendation => ("meta", k.c.text_accent),
            MemoryKind::OpenQuestion => ("question", k.c.info.icon),
            MemoryKind::Citation | MemoryKind::Source => ("source", k.c.info.icon),
            MemoryKind::Principle => ("principle", k.c.success.icon),
        };
        body = body.child(
            col()
                .key(format!("memory/{}", item.id))
                .w_full()
                .padding(10.0)
                .gap(5.0)
                .radius(k.radius.md)
                .fill(k.c.layer_02)
                .border(1.0, k.c.border_base)
                .child(
                    row()
                        .justify_between()
                        .center_y()
                        .child(text(label).font(k.ty.small_medium).color(color))
                        .child(
                            text(format!("{:.0}%", item.confidence * 100.0))
                                .font(k.ty.small)
                                .color(k.c.text_faint),
                        ),
                )
                .child(
                    text(item.statement.clone())
                        .font(k.ty.small)
                        .color(k.c.text_muted)
                        .wrap(),
                )
                .child(
                    text(item.evidence.join(", "))
                        .font(k.ty.mono)
                        .color(k.c.text_faint)
                        .single_line()
                        .truncate(),
                ),
        );
    }
    body
}

fn program_panel(s: &AppState, k: &Kit) -> El {
    let Some(ledger) = &s.ledger else {
        return el();
    };
    let c = &ledger.config;
    let auto = if c.rsi.enabled {
        format!("Every {} experiments", c.rsi.meta_every)
    } else {
        "Off".into()
    };
    col()
        .w_full()
        .padding(18.)
        .gap(18.)
        .child(heading(k, c.mode.label(), 18.))
        .child(note(k, "Workspace", c.root.display().to_string(), true))
        .child(note(
            k,
            "Primary metric",
            format!("{} · {}", c.metric.name, c.metric.direction.as_str()),
            false,
        ))
        .child(note(k, "Evaluation command", &c.run_command, true))
        .child(note(
            k,
            "Agent command",
            c.agent_command.as_deref().unwrap_or("Manual edits"),
            true,
        ))
        .child(h_rule(k))
        .child(note(k, "Editable paths", c.editable_files.join("\n"), true))
        .child(note(
            k,
            "Protected paths",
            c.immutable_files.join("\n"),
            true,
        ))
        .child(note(
            k,
            "Runtime limits",
            format!(
                "Evaluation  {}s\nAgent  {}s\nIterations  {}",
                c.time_budget_secs, c.agent_timeout_secs, c.max_iterations
            ),
            false,
        ))
        .child(note(k, "Branch prefix", &c.branch_prefix, true))
        .child(note(
            k,
            "Meta-analysis",
            format!(
                "{auto}\nMutation radius  {}\nCrash limit  {:.0}%",
                c.rsi.mutation_radius.as_str(),
                c.rsi.max_crash_rate * 100.
            ),
            false,
        ))
}

fn empty_panel(k: &Kit, title: &str, detail: &str) -> El {
    col()
        .w_full()
        .padding(22.)
        .gap(8.)
        .child(heading(k, title, 16.).wrap())
        .child(
            text(detail.to_string())
                .font(k.ty.body)
                .color(k.c.text_muted)
                .wrap(),
        )
}
