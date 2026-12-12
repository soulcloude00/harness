mod composer;
mod inspector;
mod ledger;
mod style;

use rune::{Cx, El, ScrollSpec, col, el, row, text};
use rune_kit::{Button, ButtonVariant, ControlSize, Kit, ScrollBar};

use crate::{glyphs as marks, state::AppState, worker};
use style::{h_rule, heading, label, v_rule};

pub fn view(s: &AppState, cx: &mut Cx<AppState>) -> El {
    let k = style::theme(cx.system_dark());
    let (width, height) = cx.window_size();
    let sidebar = width >= 1240. && s.active();
    let mut body = row().key("body").w_full().grow(1.).min_h(0.);
    if s.browser_open || sidebar {
        let w = if sidebar {
            (width * 0.16).min(256.)
        } else {
            width
        };
        body = body.child(campaigns(s, &k, w));
        if sidebar {
            body = body.child(v_rule(&k));
        }
    }
    if s.active() {
        let available = width
            - if sidebar {
                (width * 0.16).min(256.) + 1.
            } else {
                0.
            };
        let side = if s.inspector_open {
            (available * 0.3).clamp(288., 370.)
        } else {
            0.
        };
        body = body.child(ledger::overview(s, &k, available - side, height));
        if s.inspector_open {
            body = body.child(v_rule(&k)).child(inspector::panel(s, &k, side));
        }
    } else if !s.browser_open {
        body = body.child(composer::form(s, &k, width, height));
    }
    let mut root = col()
        .key("app")
        .w_full()
        .h_full()
        .fill(k.c.page)
        .child(titlebar(s, &k, width, sidebar))
        .child(h_rule(&k))
        .child(body);
    if s.active() || !s.activity.is_empty() {
        root = root.child(h_rule(&k)).child(activity(s, &k));
    }
    root
}

fn scroll(key: &'static str, body: El, k: &Kit) -> El {
    col()
        .key(key)
        .w_full()
        .grow(1.)
        .min_h(0.)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body)
        .scroll_bar(k)
}

fn action(
    k: &Kit,
    key: &'static str,
    name: &'static str,
    variant: ButtonVariant,
    disabled: bool,
    run: fn(&mut AppState),
) -> El {
    Button::new(name)
        .variant(variant)
        .control_size(ControlSize::Small)
        .disabled(disabled)
        .on_press(run)
        .build(k)
        .key(key)
}

fn titlebar(s: &AppState, k: &Kit, width: f32, sidebar: bool) -> El {
    use ButtonVariant::*;
    let mut bar = row()
        .key("titlebar")
        .w_full()
        .h(60.)
        .px(18.)
        .gap(9.)
        .center_y()
        .fill(k.c.layer_01)
        .window_drag()
        .child(style::logo())
        .child(heading(
            k,
            if width >= 1020. || !s.active() {
                "Autoresearch Harness"
            } else {
                "arh"
            },
            15.,
        ));
    if !sidebar && (!s.campaigns.is_empty() || s.browser_open) {
        bar = bar.child(action(
            k,
            "campaign-picker",
            if s.browser_open { "Back" } else { "Campaigns" },
            Ghost,
            s.creating,
            AppState::toggle_browser,
        ));
    }
    if s.active() {
        bar = bar.child(action(
            k,
            "toggle-composer",
            "+ New",
            Ghost,
            s.busy(),
            AppState::toggle_composer,
        ));
    }
    bar = bar.child(el().grow(1.));
    if s.busy() && (width >= 970. || !s.active()) {
        let status = if s.auto_loop {
            "Running"
        } else if s.creating {
            "Creating campaign"
        } else if s.ledger.is_none() {
            "Loading campaigns"
        } else {
            "Working"
        };
        bar = bar.child(
            text(format!("{}  {status}", marks::spin(s.spin_frame)))
                .font(k.ty.ui_medium)
                .color(k.c.text_accent),
        );
    }
    if s.active() {
        bar = bar
            .child(action(
                k,
                "toggle-inspector",
                if s.inspector_open {
                    "Hide details"
                } else {
                    "Show details"
                },
                Ghost,
                false,
                AppState::toggle_inspector,
            ))
            .child(action(
                k,
                "write-report",
                "Report",
                Ghost,
                s.busy(),
                worker::write_report,
            ))
            .child(action(
                k,
                "doctor",
                "Doctor",
                Ghost,
                s.busy(),
                worker::doctor_campaign,
            ))
            .child(action(
                k,
                "step-once",
                if s.ledger.as_ref().is_some_and(|l| l.experiments.is_empty()) {
                    "Run baseline"
                } else {
                    "Step"
                },
                Outline,
                s.busy(),
                worker::step_campaign,
            ));
    } else if s.ledger.is_some() && !s.browser_open {
        bar = bar.child(action(
            k,
            "toggle-composer",
            "Cancel",
            Outline,
            s.creating,
            AppState::toggle_composer,
        ));
    }
    if s.active() || s.auto_loop {
        bar = bar.child(action(
            k,
            "start-loop",
            if s.auto_loop {
                "Pause loop"
            } else {
                "Start loop"
            },
            if s.auto_loop { Warning } else { Submit },
            s.busy() && !s.auto_loop,
            worker::toggle_loop,
        ));
    }
    bar
}

fn campaigns(s: &AppState, k: &Kit, width: f32) -> El {
    let mut list = col()
        .key("campaign-list")
        .w_full()
        .max_w(680.)
        .padding(14.)
        .gap(6.)
        .child(
            row()
                .gap(6.)
                .center_y()
                .padding(6.)
                .child(heading(k, "Campaigns", 15.))
                .child(label(k, s.campaigns.len().to_string())),
        );
    for root in &s.campaigns {
        let selected = s.selected_root.as_ref() == Some(root);
        let name = root
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .replace('-', " ");
        let path = root.clone();
        let mut entry = row()
            .key(format!("campaign/{}", root.display()))
            .w_full()
            .h(56.)
            .px(10.)
            .role("button")
            .label(name.clone())
            .gap(8.)
            .center_y()
            .radius(k.radius.md)
            .fill(if selected { k.c.layer_03 } else { k.c.layer_01 })
            .child(
                text(if selected { marks::LED } else { marks::QUIET })
                    .font(k.ty.ui_medium)
                    .color(if selected {
                        k.c.text_accent
                    } else {
                        k.c.text_faint
                    }),
            )
            .child(
                col()
                    .grow(1.)
                    .min_w(0.)
                    .gap(3.)
                    .child(
                        text(name)
                            .font(k.ty.ui_medium)
                            .color(k.c.text_base)
                            .single_line()
                            .truncate(),
                    )
                    .child(
                        label(k, root.display().to_string())
                            .single_line()
                            .truncate(),
                    ),
            );
        if !s.busy() {
            entry = k.interactive(
                entry
                    .hit()
                    .on_press(move |s: &mut AppState| worker::load_campaign(s, path.clone())),
            );
        }
        list = list.child(entry);
    }
    col()
        .key("sidebar")
        .role("navigation")
        .label("Research campaigns")
        .w(width)
        .h_full()
        .fill(k.c.layer_01)
        .child(scroll(
            "sidebar-scroll",
            col().w_full().items_center().child(list),
            k,
        ))
}

fn activity(s: &AppState, k: &Kit) -> El {
    let mut pane = col().key("activity").w_full().fill(k.c.layer_01);
    let header = row()
        .key("toggle-activity")
        .role("button")
        .label("Toggle activity log")
        .hit()
        .w_full()
        .h(36.)
        .px(18.)
        .gap(12.)
        .center_y()
        .on_press(|s: &mut AppState| s.activity_open = !s.activity_open)
        .child(
            text(if s.activity_open {
                "−  Activity"
            } else {
                "+  Activity"
            })
            .font(k.ty.small_medium)
            .color(k.c.text_accent),
        )
        .child(
            label(k, s.activity.last().map(String::as_str).unwrap_or("Ready"))
                .single_line()
                .truncate()
                .grow(1.)
                .min_w(0.),
        );
    pane = pane.child(k.interactive(header));
    if s.activity_open {
        let mut lines = col().w_full().padding(14.).gap(6.);
        for (i, line) in s.activity.iter().enumerate() {
            lines = lines.child(
                text(line.clone())
                    .key(format!("activity/{i}"))
                    .font(k.ty.mono)
                    .color(if line.contains("failed") || line.starts_with("error") {
                        k.c.danger.fg
                    } else {
                        k.c.text_muted
                    })
                    .wrap(),
            );
        }
        pane = pane.child(
            col()
                .key("activity-history")
                .w_full()
                .h(140.)
                .fill(k.c.bg_deep)
                .scroll(ScrollSpec::stick_bottom())
                .child(lines)
                .scroll_bar(k),
        );
    }
    pane
}
