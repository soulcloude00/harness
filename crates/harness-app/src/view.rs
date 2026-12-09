use harness_core::{CampaignLedger, ExperimentRecord, ExperimentStatus, MemoryKind, analyze};
use rune::{Color, Cx, El, ScrollSpec, TextEdit, TextStyle, col, el, row, text};
use rune_kit::{
    Badge, BadgeVariant, Button, ButtonVariant, ControlSize, Kit, LineChart, Markdown, ScrollBar,
    SegmentedControl, TextInput, glyphs,
};

use crate::glyphs as marks;
use crate::state::AppState;
use crate::worker;

pub fn view(s: &AppState, cx: &mut Cx<AppState>) -> El {
    let k = Kit::neutral(cx.system_dark());
    col()
        .key("app")
        .w_full()
        .h_full()
        .fill(k.c.page)
        .child(titlebar(s, &k))
        .child(
            row()
                .key("body")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(sidebar(s, &k))
                .child(v_rule(&k))
                .child(main_pane(s, &k))
                .child(v_rule(&k))
                .child(inspector(s, &k)),
        )
}

fn titlebar(s: &AppState, k: &Kit) -> El {
    let running = s.auto_loop;
    let start = Button::new(if running { "Pause loop" } else { "Start loop" })
        .variant(if running {
            ButtonVariant::Warning
        } else {
            ButtonVariant::Submit
        })
        .control_size(ControlSize::Small)
        .shortcut("cmd+r")
        .on_press(|s: &mut AppState| {
            if s.auto_loop {
                s.auto_loop = false;
                s.push_activity("Autonomous loop paused by operator.");
            } else if s.selected_root.is_some() {
                s.auto_loop = true;
                s.push_activity("Autonomous loop started.");
                worker::step_campaign(s);
            } else {
                s.push_activity("Select or create a campaign before starting the loop.");
            }
        })
        .build(k)
        .key("start-loop");
    let step = Button::new("Step")
        .variant(ButtonVariant::Contrast)
        .control_size(ControlSize::Small)
        .shortcut("cmd+enter")
        .on_press(|s: &mut AppState| worker::step_campaign(s))
        .build(k)
        .key("step once");
    let doctor = Button::new("Doctor")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Small)
        .on_press(|s: &mut AppState| worker::doctor_campaign(s))
        .build(k)
        .key("doctor");
    let report = Button::new("Report")
        .variant(ButtonVariant::Outline)
        .control_size(ControlSize::Small)
        .on_press(|s: &mut AppState| worker::write_report(s))
        .build(k)
        .key("write-report");
    let new = Button::new("New")
        .variant(ButtonVariant::Ghost)
        .control_size(ControlSize::Small)
        .on_press(|s: &mut AppState| s.composer_open = !s.composer_open)
        .build(k)
        .key("toggle-composer");
    let busy = if s.busy() {
        format!("{} {} job(s)", marks::spin(s.spin_frame), s.busy_jobs)
    } else if s.auto_loop {
        format!("{} loop running", marks::spin(s.spin_frame))
    } else {
        format!("{} idle", marks::QUIET)
    };
    row()
        .key("titlebar")
        .w_full()
        .h(52.0)
        .px(14.0)
        .gap(12.0)
        .center_y()
        .fill(k.c.layer_01)
        .window_drag()
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(
                    text("◈")
                        .font(TextStyle::new(20.0, 700.0))
                        .color(k.c.text_accent),
                )
                .child(
                    text("Autoresearch Harness")
                        .font(k.ty.ui_medium)
                        .color(k.c.text_base),
                )
                .child(Badge::new("RSI").variant(BadgeVariant::Accent).build(k)),
        )
        .child(el().grow(1.0))
        .child(text(busy).font(k.ty.small).color(if s.busy() {
            k.c.warning.fg
        } else {
            k.c.text_faint
        }))
        .child(new)
        .child(report)
        .child(doctor)
        .child(step)
        .child(start)
}

fn sidebar(s: &AppState, k: &Kit) -> El {
    let mut list = col().key("campaign-list").w_full().gap(4.0);
    if s.campaigns.is_empty() {
        list = list.child(
            text("No campaign workspaces discovered yet.")
                .font(k.ty.small)
                .color(k.c.text_faint)
                .wrap()
                .padding(8.0),
        );
    }
    for root in &s.campaigns {
        let selected = s.selected_root.as_ref() == Some(root);
        let name = root
            .file_name()
            .and_then(|x| x.to_str())
            .unwrap_or("campaign")
            .to_string();
        let path = root.clone();
        let fill = if selected { k.c.layer_03 } else { k.c.layer_01 };
        let row_el = row()
            .key(format!("campaign/{}", root.display()))
            .role("button")
            .label(name.clone())
            .hit()
            .w_full()
            .h(42.0)
            .px(10.0)
            .gap(8.0)
            .center_y()
            .radius(k.radius.md)
            .fill(fill)
            .on_press(move |s: &mut AppState| {
                s.auto_loop = false;
                worker::load_campaign(s, path.clone());
            })
            .child(
                text(if selected && (s.busy() || s.auto_loop) {
                    marks::spin(s.spin_frame)
                } else if selected {
                    marks::LED
                } else {
                    marks::QUIET
                })
                .font(TextStyle::new(18.0, 700.0))
                .color(if selected {
                    k.c.success.icon
                } else {
                    k.c.icon_faint
                })
                .w(14.0),
            )
            .child(
                col()
                    .grow(1.0)
                    .min_w(0.0)
                    .child(
                        text(name)
                            .font(k.ty.ui_medium)
                            .color(k.c.text_base)
                            .single_line(),
                    )
                    .child(
                        text(root.display().to_string())
                            .font(k.ty.small)
                            .color(k.c.text_faint)
                            .single_line()
                            .truncate(),
                    ),
            );
        list = list.child(row_el);
    }

    let mut body = col()
        .key("sidebar-scroll-body")
        .w_full()
        .padding(10.0)
        .gap(10.0)
        .child(section_label(k, "CAMPAIGNS"))
        .child(list);
    if s.composer_open {
        body = body.child(composer(s, k));
    }

    col()
        .key("sidebar")
        .role("navigation")
        .label("Research campaigns")
        .w(292.0)
        .h_full()
        .fill(k.c.layer_01)
        .child(
            col()
                .key("sidebar-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(body)
                .scroll_bar(k),
        )
}

fn composer(s: &AppState, k: &Kit) -> El {
    let modes = ["Training", "Papers", "Bench", "Meta"];
    let segmented = SegmentedControl::new(&modes, Some(s.mode_index))
        .label("Campaign type")
        .fit()
        .on_pick(|s: &mut AppState, index, _| {
            s.mode_index = index;
            let mode = s.mode();
            let name = s.campaign_name_input.text.clone();
            let config = harness_core::default_config(
                mode,
                crate::state::expand_home(&s.workspace_input.text),
                name,
            );
            s.run_command_input = TextEdit::new(config.run_command);
            s.metric_input = TextEdit::new(config.metric.name);
        })
        .build(k);

    let create = Button::new("Initialize campaign")
        .variant(ButtonVariant::Submit)
        .control_size(ControlSize::Regular)
        .on_press(|s: &mut AppState| worker::create_campaign(s))
        .build(k)
        .key("create-campaign");

    col()
        .key("composer")
        .w_full()
        .padding(10.0)
        .gap(9.0)
        .radius(k.radius.lg)
        .fill(k.c.layer_02)
        .border(1.0, k.c.border_base)
        .child(section_label(k, "NEW RESEARCH LOOP"))
        .child(segmented)
        .child(field_label(k, "Name"))
        .child(
            TextInput::new(&s.campaign_name_input)
                .placeholder("Nanochat training lab")
                .label("Campaign name")
                .width(None)
                .on_edit(|s: &mut AppState| &mut s.campaign_name_input)
                .build(k),
        )
        .child(field_label(k, "Workspace"))
        .child(
            TextInput::new(&s.workspace_input)
                .placeholder("~/research-campaigns/project")
                .label("Workspace path")
                .width(None)
                .on_edit(|s: &mut AppState| &mut s.workspace_input)
                .build(k),
        )
        .child(field_label(k, "Immutable evaluation command"))
        .child(
            TextInput::new(&s.run_command_input)
                .placeholder("uv run train.py")
                .label("Evaluation command")
                .width(None)
                .on_edit(|s: &mut AppState| &mut s.run_command_input)
                .build(k),
        )
        .child(field_label(k, "Primary metric"))
        .child(
            TextInput::new(&s.metric_input)
                .placeholder("val_bpb")
                .label("Primary metric")
                .width(None)
                .on_edit(|s: &mut AppState| &mut s.metric_input)
                .build(k),
        )
        .child(field_label(k, "Agent command template (optional)"))
        .child(
            TextInput::new(&s.agent_command_input)
                .placeholder("agent-cli --prompt {{prompt_file}} --cwd {{workspace}}")
                .label("Agent command")
                .width(None)
                .on_edit(|s: &mut AppState| &mut s.agent_command_input)
                .build(k),
        )
        .child(
            text("The agent receives a scoped prompt; the evaluator remains immutable. Use the CLI for advanced file scope and metric regexes.")
                .font(k.ty.small)
                .color(k.c.text_faint)
                .wrap(),
        )
        .child(create)
}

fn main_pane(s: &AppState, k: &Kit) -> El {
    let content = if let Some(ledger) = &s.ledger {
        campaign_view(s, ledger, k)
    } else {
        empty_state(s, k)
    };
    col()
        .key("main")
        .role("main")
        .label("Research operations")
        .w(0.0)
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .fill(k.c.page)
        .child(content)
}

fn empty_state(_: &AppState, k: &Kit) -> El {
    col()
        .key("empty")
        .w_full()
        .h_full()
        .center()
        .gap(14.0)
        .padding(40.0)
        .child(text("Build a self-improving research organization").font(TextStyle::new(24.0, 650.0).lh(30.0)).color(k.c.text_base))
        .child(
            text("Create a measurable campaign. The harness writes the research program, invokes scoped agents, runs immutable evaluations, decides keep/discard, distills memory, and meta-analyzes the research process itself.")
                .font(k.ty.body)
                .color(k.c.text_muted)
                .wrap()
                .max_w(620.0),
        )
        .child(
            text("Start with “New” in the sidebar or select an existing campaign.")
                .font(k.ty.ui_medium)
                .color(k.c.text_accent),
        )
}

fn campaign_view(s: &AppState, ledger: &CampaignLedger, k: &Kit) -> El {
    let report = analyze(ledger);
    let best = ledger
        .best_metric()
        .map_or("—".into(), |v| format!("{v:.6}"));
    let cards = row()
        .key("metrics")
        .w_full()
        .gap(10.0)
        .child(stat_card(k, "BEST METRIC", best, k.c.success.icon))
        .child(stat_card(
            k,
            "KEEP RATE",
            format!("{:.0}%", report.keep_rate * 100.0),
            k.c.info.icon,
        ))
        .child(stat_card(
            k,
            "CRASH RATE",
            format!("{:.0}%", report.crash_rate * 100.0),
            if report.crash_rate > 0.3 {
                k.c.danger.icon
            } else {
                k.c.success.icon
            },
        ))
        .child(stat_card(
            k,
            "VELOCITY",
            format!("{:.1}", report.research_velocity),
            k.c.text_accent,
        ));

    let header = row()
        .key("campaign-header")
        .w_full()
        .gap(12.0)
        .center_y()
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .child(
                    text(ledger.config.name.clone())
                        .font(TextStyle::new(22.0, 650.0).lh(28.0))
                        .color(k.c.text_base)
                        .single_line(),
                )
                .child(
                    text(format!(
                        "{} • {} • metric {} ({})",
                        ledger.config.mode.label(),
                        ledger.config.root.display(),
                        ledger.config.metric.name,
                        ledger.config.metric.direction.as_str()
                    ))
                    .font(k.ty.small)
                    .color(k.c.text_faint)
                    .single_line()
                    .truncate(),
                ),
        )
        .child(
            Badge::new(ledger.config.rsi.mutation_radius.as_str())
                .variant(BadgeVariant::Subtle)
                .build(k),
        )
        .child(
            Badge::new(if ledger.config.rsi.enabled {
                "meta on"
            } else {
                "meta off"
            })
            .variant(BadgeVariant::Accent)
            .build(k),
        );

    let mut body = col()
        .key("campaign-scroll-body")
        .w_full()
        .padding(18.0)
        .gap(14.0)
        .child(header)
        .child(cards)
        .child(metric_chart(s, ledger, k))
        .child(section_label(k, "EXPERIMENT LEDGER"))
        .child(experiment_list(s, ledger, k))
        .child(activity_panel(s, k));

    if let Some(rec) = report.recommendations.first() {
        body = body.child(
            row()
                .key("meta-recommendation")
                .w_full()
                .padding(10.0)
                .gap(8.0)
                .radius(k.radius.md)
                .fill(k.c.info.bg)
                .border(1.0, k.c.info.border)
                .child(rune::icon(&glyphs::SPARKLE, 15.0).color(k.c.info.icon))
                .child(
                    text(format!("Meta-controller: {rec}"))
                        .font(k.ty.small_medium)
                        .color(k.c.info.fg)
                        .wrap(),
                ),
        );
    }

    col()
        .key("campaign-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body)
        .scroll_bar(k)
}

fn stat_card(k: &Kit, label: &str, value: String, color: Color) -> El {
    col()
        .key(format!("stat/{label}"))
        .grow(1.0)
        .min_w(0.0)
        .h(72.0)
        .padding(12.0)
        .gap(4.0)
        .radius(k.radius.lg)
        .fill(k.c.layer_01)
        .border(1.0, k.c.border_base)
        .child(
            text(label.to_string())
                .font(k.ty.small)
                .color(k.c.text_faint),
        )
        .child(
            text(value)
                .font(TextStyle::new(22.0, 650.0).lh(26.0))
                .color(color),
        )
}

fn metric_chart(s: &AppState, ledger: &CampaignLedger, k: &Kit) -> El {
    let measured: Vec<(usize, f64)> = ledger
        .experiments
        .iter()
        .filter_map(|e| e.metric_value.map(|v| (e.iteration, v)))
        .collect();
    let title = format!(
        "PRIMARY METRIC · {}",
        ledger.config.metric.name.to_uppercase()
    );
    if measured.len() < 2 {
        return col()
            .key("chart-empty")
            .w_full()
            .h(150.0)
            .center()
            .radius(k.radius.lg)
            .fill(k.c.layer_01)
            .border(1.0, k.c.border_base)
            .child(
                text("Run at least two measured experiments to draw the optimization curve.")
                    .font(k.ty.ui)
                    .color(k.c.text_faint),
            );
    }
    let start = measured.len().saturating_sub(48);
    let shown = &measured[start..];
    let labels = shown.iter().map(|(i, _)| i.to_string()).collect::<Vec<_>>();
    let values = shown.iter().map(|(_, v)| *v as f32).collect::<Vec<_>>();
    col()
        .key("chart-card")
        .w_full()
        .padding(14.0)
        .radius(k.radius.lg)
        .fill(k.c.layer_01)
        .border(1.0, k.c.border_base)
        .child(section_label(k, &title))
        .child(
            LineChart::new("primary-metric")
                .label("Primary metric by experiment")
                .labels(labels)
                .series(ledger.config.metric.name.clone(), values)
                .height(168.0)
                .hovered(s.chart_hover)
                .on_hover(|s: &mut AppState, i| s.chart_hover = i)
                .format(|v| format!("{v:.4}"))
                .build(k),
        )
}

fn experiment_list(s: &AppState, ledger: &CampaignLedger, k: &Kit) -> El {
    let mut list = col().key("experiments").w_full().gap(6.0);
    if ledger.experiments.is_empty() {
        return list.child(
            row()
                .w_full()
                .h(76.0)
                .center()
                .radius(k.radius.md)
                .fill(k.c.layer_01)
                .child(
                    text("No experiments yet. Run a baseline step.")
                        .font(k.ty.ui)
                        .color(k.c.text_faint),
                ),
        );
    }
    for experiment in ledger.experiments.iter().rev().take(80) {
        list = list.child(experiment_row(s, experiment, k));
    }
    list
}

fn experiment_row(s: &AppState, e: &ExperimentRecord, k: &Kit) -> El {
    let selected = s.selected_experiment.as_deref() == Some(e.id.as_str());
    let id = e.id.clone();
    let color = status_color(k, e.status);
    row()
        .key(format!("experiment/{}", e.id))
        .role("button")
        .label(format!("experiment {} {}", e.iteration, e.status.label()))
        .hit()
        .w_full()
        .padding(10.0)
        .gap(10.0)
        .center_y()
        .radius(k.radius.md)
        .fill(if selected { k.c.layer_03 } else { k.c.layer_01 })
        .border(
            1.0,
            if selected {
                k.c.border_focus
            } else {
                k.c.border_base
            },
        )
        .on_press(move |s: &mut AppState| s.selected_experiment = Some(id.clone()))
        .child(
            text(marks::status(e.status, s.spin_frame))
                .font(mark_font(e.status))
                .color(color)
                .w(14.0),
        )
        .child(
            col()
                .w(52.0)
                .child(
                    text(format!("#{}", e.iteration))
                        .font(k.ty.small_medium)
                        .color(k.c.text_base),
                )
                .child(text(e.status.label()).font(k.ty.small).color(color)),
        )
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .child(
                    text(e.hypothesis.clone())
                        .font(k.ty.ui_medium)
                        .color(k.c.text_base)
                        .single_line()
                        .truncate(),
                )
                .child(
                    text(format!(
                        "{} · {}",
                        e.decision_reason,
                        e.artifact_dir.display()
                    ))
                    .font(k.ty.small)
                    .color(k.c.text_faint)
                    .single_line()
                    .truncate(),
                ),
        )
        .child(
            col()
                .w(92.0)
                .items_end()
                .child(text(e.metric_text()).font(k.ty.mono).color(
                    if e.status == ExperimentStatus::Keep {
                        k.c.success.icon
                    } else {
                        k.c.text_muted
                    },
                ))
                .child(
                    text(e.duration_secs.map_or("—".into(), |v| format!("{v:.0}s")))
                        .font(k.ty.small)
                        .color(k.c.text_faint),
                ),
        )
}

fn activity_panel(s: &AppState, k: &Kit) -> El {
    let mut lines = col().key("activity-lines").w_full().gap(4.0);
    for (i, line) in s.activity.iter().enumerate() {
        lines = lines.child(
            text(format!("{:03}  {}", i + 1, line))
                .key(format!("activity/{i}"))
                .font(k.ty.mono)
                .color(if line.contains("failed") || line.contains("error") {
                    k.c.danger.fg
                } else {
                    k.c.text_muted
                })
                .wrap(),
        );
    }
    col()
        .key("activity")
        .w_full()
        .h(154.0)
        .padding(10.0)
        .radius(k.radius.lg)
        .fill(k.c.bg_deep)
        .border(1.0, k.c.border_base)
        .child(section_label(k, "OPERATIONS LOG"))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::stick_bottom())
                .child(lines)
                .scroll_bar(k),
        )
}

fn inspector(s: &AppState, k: &Kit) -> El {
    let tabs = SegmentedControl::new(&["Detail", "Memory", "Program"], Some(s.inspector_tab))
        .label("Inspector tab")
        .width(None)
        .on_pick(|s: &mut AppState, i, _| s.inspector_tab = i)
        .build(k);
    let body = match s.inspector_tab {
        0 => detail_panel(s, k),
        1 => memory_panel(s, k),
        _ => program_panel(s, k),
    };
    col()
        .key("inspector")
        .role("complementary")
        .label("Inspector")
        .w(350.0)
        .h_full()
        .fill(k.c.layer_01)
        .child(col().w_full().padding(10.0).child(tabs))
        .child(h_rule(k))
        .child(
            col()
                .key("inspector-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(body)
                .scroll_bar(k),
        )
}

fn detail_panel(s: &AppState, k: &Kit) -> El {
    let Some(e) = s
        .selected_experiment()
        .or_else(|| s.ledger.as_ref().and_then(|l| l.experiments.last()))
    else {
        return empty_panel(
            k,
            "No experiment selected",
            "Run a step or choose a ledger row.",
        );
    };
    let md = format!(
        "## Experiment {}\n\n**Status:** `{}`  \n**Metric:** `{}`  \n**Memory:** {}  \n**Duration:** {}\n\n### Hypothesis\n{}\n\n### Mutation summary\n{}\n\n### Decision\n{}\n\n### Commit\n- before: `{}`\n- after: `{}`\n\n### Artifacts\n`{}`\n\n### Log tail\n```text\n{}\n```",
        e.iteration,
        e.status.label(),
        e.metric_text(),
        e.memory_mb.map_or("—".into(), |v| format!("{v:.1} MB")),
        e.duration_secs.map_or("—".into(), |v| format!("{v:.1}s")),
        e.hypothesis,
        e.mutation_summary,
        e.decision_reason,
        e.commit_before.as_deref().unwrap_or("—"),
        e.commit_after.as_deref().unwrap_or("—"),
        e.artifact_dir.display(),
        if e.log_tail.trim().is_empty() {
            "no log output captured"
        } else {
            e.log_tail.as_str()
        },
    );
    col()
        .w_full()
        .padding(14.0)
        .child(Markdown::new(md).build(k).key("experiment-markdown"))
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
        .on_press(|s: &mut AppState| worker::ingest_source(s))
        .build(k)
        .key("ingest-source");
    let mut body = col()
        .w_full()
        .padding(12.0)
        .gap(8.0)
        .child(section_label(k, "ADD EVIDENCE"))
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
                .child(text("Memory is empty").font(k.ty.ui_medium).color(k.c.text_base))
                .child(
                    text("Ingest evidence above; terminal experiments and meta-analysis also write evidence-backed memory here.")
                        .font(k.ty.small)
                        .color(k.c.text_faint)
                        .wrap(),
                ),
        );
    }
    for item in ledger.memory.iter().rev().take(80) {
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
                    text(format!("evidence: {}", item.evidence.join(", ")))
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
        return empty_panel(k, "No program loaded", "Create or select a campaign first.");
    };
    let cfg = &ledger.config;
    let md = format!(
        "## Control plane\n\n**Mode:** `{}`  \n**Primary metric:** `{}` ({})  \n**Run command:** `{}`  \n**Agent command:** `{}`\n\n### Editable scope\n{}\n\n### Immutable contract\n{}\n\n### Runtime budget\n- evaluation: `{}s`\n- agent: `{}s`\n- max iterations: `{}`\n- branch prefix: `{}`\n\n### RSI controller\n- enabled: `{}`\n- cadence: every `{}` completed experiments\n- mutation radius: `{}`\n- crash-rate guardrail: `{:.0}%`\n\n### Operating model\nThe external agent proposes and edits inside scope. The harness owns measurement, ledgering, keep/discard, memory writeback, and meta-analysis. This separation is the core Karpathy pattern generalized into a recursive research organization.",
        cfg.mode.as_str(),
        cfg.metric.name,
        cfg.metric.direction.as_str(),
        cfg.run_command,
        cfg.agent_command
            .as_deref()
            .unwrap_or("manual / not configured"),
        cfg.editable_files
            .iter()
            .map(|x| format!("- `{x}`"))
            .collect::<Vec<_>>()
            .join("\n"),
        cfg.immutable_files
            .iter()
            .map(|x| format!("- `{x}`"))
            .collect::<Vec<_>>()
            .join("\n"),
        cfg.time_budget_secs,
        cfg.agent_timeout_secs,
        cfg.max_iterations,
        cfg.branch_prefix,
        cfg.rsi.enabled,
        cfg.rsi.meta_every,
        cfg.rsi.mutation_radius.as_str(),
        cfg.rsi.max_crash_rate * 100.0,
    );
    col()
        .w_full()
        .padding(14.0)
        .child(Markdown::new(md).build(k).key("program-markdown"))
}

fn empty_panel(k: &Kit, title: &str, detail: &str) -> El {
    col()
        .w_full()
        .padding(24.0)
        .gap(6.0)
        .child(
            text(title.to_string())
                .font(k.ty.ui_medium)
                .color(k.c.text_base),
        )
        .child(
            text(detail.to_string())
                .font(k.ty.small)
                .color(k.c.text_faint)
                .wrap(),
        )
}

fn status_color(k: &Kit, status: ExperimentStatus) -> Color {
    match status {
        ExperimentStatus::Keep => k.c.success.icon,
        ExperimentStatus::Discard => k.c.warning.icon,
        ExperimentStatus::Crash | ExperimentStatus::Timeout | ExperimentStatus::Blocked => {
            k.c.danger.icon
        }
        ExperimentStatus::Running | ExperimentStatus::Planned => k.c.info.icon,
        ExperimentStatus::WaitingForHuman => k.c.text_accent,
    }
}

fn section_label(k: &Kit, label: &str) -> El {
    text(label.to_string())
        .font(k.ty.small_medium)
        .color(k.c.text_faint)
}

fn field_label(k: &Kit, label: &str) -> El {
    text(label.to_string())
        .font(k.ty.small)
        .color(k.c.text_muted)
}

fn h_rule(k: &Kit) -> El {
    el().h(1.0).w_full().fill(k.c.border_base)
}

fn v_rule(k: &Kit) -> El {
    el().w(1.0).h_full().fill(k.c.border_base)
}

/// Braille, the middle dot, and the chevron draw small in fallback fonts; ✓ and ● do not.
fn mark_font(status: ExperimentStatus) -> TextStyle {
    match status {
        ExperimentStatus::Keep
        | ExperimentStatus::Crash
        | ExperimentStatus::Timeout
        | ExperimentStatus::Blocked => TextStyle::new(14.0, 700.0),
        _ => TextStyle::new(20.0, 800.0),
    }
}
