use rune::{El, col, el, row, text};
use rune_kit::{Button, ButtonVariant, Kit, SegmentedControl, TextInput};

use super::{
    scroll,
    style::{heading, label, panorama},
};
use crate::{state::AppState, worker};

fn field(k: &Kit, title: &str, control: El) -> El {
    col()
        .w_full()
        .gap(6.)
        .child(
            text(title.to_string())
                .font(k.ty.ui_medium)
                .color(k.c.text_muted),
        )
        .child(control)
}

fn guide(k: &Kit) -> El {
    let mut guide =
        col()
            .w(360.)
            .gap(20.)
            .child(panorama())
            .child(heading(k, "Your first experiment", 26.));
    for (n, title, body) in [
        (
            "01",
            "Choose a workspace",
            "Keep the project and its experiment history together in one folder.",
        ),
        (
            "02",
            "Set a target",
            "Pick a metric from the evaluation output. The evaluation command stays fixed across runs.",
        ),
        (
            "03",
            "Run the baseline",
            "Measure the starting point before an agent makes the first change.",
        ),
    ] {
        guide = guide.child(
            row()
                .w_full()
                .gap(14.)
                .child(text(n).font(k.ty.mono).color(k.c.text_accent))
                .child(
                    col()
                        .min_w(0.)
                        .grow(1.)
                        .gap(4.)
                        .child(heading(k, title, 15.))
                        .child(text(body).font(k.ty.body).color(k.c.text_muted).wrap()),
                ),
        );
    }
    guide
}

pub(super) fn form(s: &AppState, k: &Kit, width: f32, height: f32) -> El {
    let wide = width >= 1040.;
    let modes = SegmentedControl::new(
        &["Training", "Papers", "Benchmark", "Meta"],
        Some(s.mode_index),
    )
    .label("Campaign type")
    .width(None)
    .on_pick(|s: &mut AppState, index, _| s.change_mode(index))
    .build(k)
    .key("mode");
    let direction =
        SegmentedControl::new(&["Minimize", "Maximize"], Some(usize::from(!s.minimize)))
            .label("Metric direction")
            .width(None)
            .on_pick(|s: &mut AppState, i, _| {
                if !s.creating {
                    s.minimize = i == 0
                }
            })
            .build(k)
            .key("direction");
    let name = TextInput::new(&s.campaign_name_input)
        .placeholder("Name your campaign")
        .label("Campaign name")
        .width(None)
        .disabled(s.creating)
        .on_edit(|s: &mut AppState| &mut s.campaign_name_input)
        .build(k);
    let path = TextInput::new(&s.workspace_input)
        .placeholder("~/research-campaigns/project")
        .label("Workspace path")
        .width(None)
        .disabled(s.creating)
        .on_edit(|s: &mut AppState| &mut s.workspace_input)
        .build(k);
    let cmd = TextInput::new(&s.run_command_input)
        .placeholder("python3 train.py")
        .label("Evaluation command")
        .width(None)
        .disabled(s.creating)
        .on_edit(|s: &mut AppState| &mut s.run_command_input)
        .build(k);
    let metric = TextInput::new(&s.metric_input)
        .placeholder("val_bpb")
        .label("Primary metric")
        .width(None)
        .disabled(s.creating)
        .on_edit(|s: &mut AppState| &mut s.metric_input)
        .build(k);
    let agent = TextInput::new(&s.agent_command_input)
        .placeholder("agent-cli --prompt {{prompt_file}} --cwd {{workspace}}")
        .label("Agent command")
        .width(None)
        .disabled(s.creating)
        .on_edit(|s: &mut AppState| &mut s.agent_command_input)
        .build(k);
    let create = Button::new(if s.creating {
        "Creating…"
    } else {
        "Create campaign"
    })
    .variant(ButtonVariant::Submit)
    .disabled(s.busy())
    .on_press(worker::create_campaign)
    .build(k)
    .key("create-campaign");
    let compact = height < 710.;
    let mut form = col()
        .key("composer")
        .w(if wide { 550. } else { 620. })
        .padding(if compact { 18. } else { 26. })
        .gap(if compact { 10. } else { 16. })
        .radius(16.)
        .fill(k.c.layer_01)
        .border(1., k.c.border_base)
        .child(heading(k, "New campaign", 21.))
        .child(modes)
        .child(field(k, "Campaign name", name))
        .child(field(k, "Workspace folder", path))
        .child(field(k, "Evaluation command", cmd))
        .child(
            row()
                .gap(14.)
                .w_full()
                .child(
                    col()
                        .w(0.)
                        .grow(1.)
                        .min_w(0.)
                        .child(field(k, "Primary metric", metric)),
                )
                .child(col().w(206.).child(field(k, "Direction", direction))),
        )
        .child(field(k, "Agent command   ·   optional", agent));
    if let Some(error) = &s.form_error {
        form = form.child(
            text(error.clone())
                .font(k.ty.ui)
                .color(k.c.danger.fg)
                .wrap()
                .key("form-error"),
        );
    }
    form = form.child(
        row()
            .w_full()
            .gap(10.)
            .center_y()
            .child(
                label(k, "Leave blank to make edits manually.")
                    .wrap()
                    .min_w(0.),
            )
            .child(el().grow(1.))
            .child(create),
    );
    let mut content = row()
        .key("setup")
        .role("main")
        .label("Create a campaign")
        .w_full()
        .gap(58.)
        .center()
        .padding(20.)
        .min_h(
            (height
                - if s.activity_open {
                    240.
                } else if !s.activity.is_empty() {
                    100.
                } else {
                    62.
                })
            .max(0.),
        );
    if wide {
        content = content.child(guide(k));
    }
    scroll("setup-scroll", content.child(form), k)
}
