use super::{action, h_rule, heading, label, scroll};
use crate::{glyphs as marks, state::AppState};
use harness_core::{CampaignLedger, ExperimentRecord, ExperimentStatus, analyze};
use rune::{Color, El, TextStyle, col, el, row, text};
use rune_kit::{ButtonVariant, Kit, LineChart, SegmentedControl};

const PAGE_SIZE: usize = 20;

pub(super) fn metric(v: f64) -> String {
    if v.abs() >= 1e7 || (v != 0. && v.abs() < 0.0001) {
        format!("{v:.3e}")
    } else {
        format!("{v:.6}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

pub(super) fn overview(s: &AppState, k: &Kit, width: f32, height: f32) -> El {
    let ledger = s.ledger.as_ref().expect("active campaign");
    let report = analyze(ledger);
    let baseline = ledger
        .experiments
        .iter()
        .find(|e| e.is_baseline)
        .and_then(|e| e.metric_value);
    let best = ledger.best_metric();
    let caption = match (baseline, best) {
        (Some(initial), Some(best)) if initial != 0. => {
            let change = (best - initial) / initial.abs() * 100.;
            format!("{change:+.2}% from baseline")
        }
        _ => ledger.config.mode.label().to_string(),
    };
    let header = row()
        .key("campaign-header")
        .w_full()
        .center_y()
        .gap(12.)
        .child(
            col()
                .w(0.)
                .grow(1.)
                .min_w(0.)
                .gap(4.)
                .child(
                    heading(k, &ledger.config.name, 24.)
                        .single_line()
                        .truncate(),
                )
                .child(
                    label(k, ledger.config.root.display().to_string())
                        .single_line()
                        .truncate(),
                ),
        )
        .child(text(caption).font(k.ty.small_medium).color(k.c.text_accent));
    let count = ledger
        .experiments
        .iter()
        .filter(|e| e.status.counts_as_completed())
        .count();
    let percent = |rate: f64| {
        if count == 0 {
            "—".into()
        } else {
            format!("{:.0}%", rate * 100.)
        }
    };
    let mut stats = row().key("metrics").w_full().gap(12.);
    for (name, value, color) in [
        (
            "Best metric",
            best.map_or("—".into(), metric),
            k.c.text_accent,
        ),
        ("Keep rate", percent(report.keep_rate), k.c.success.icon),
        (
            "Crash rate",
            percent(report.crash_rate),
            if report.crash_rate > 0.3 {
                k.c.danger.icon
            } else {
                k.c.text_base
            },
        ),
        (
            "Velocity",
            if count == 0 {
                "—".into()
            } else {
                format!("{:.1}", report.research_velocity)
            },
            k.c.text_base,
        ),
    ] {
        stats = stats.child(
            col()
                .w(0.)
                .grow(1.)
                .min_w(0.)
                .gap(5.)
                .child(label(k, name))
                .child(
                    text(value)
                        .font(TextStyle::new(if width < 620. { 18. } else { 22. }, 650.).lh(26.))
                        .color(color)
                        .single_line()
                        .truncate(),
                ),
        );
    }
    let mut details = col()
        .w_full()
        .gap(16.)
        .padding(if width < 650. { 15. } else { 20. })
        .radius(14.)
        .fill(k.c.layer_01)
        .border(1., k.c.border_base)
        .child(stats)
        .child(h_rule(k));
    details = details.child(chart(s, ledger, k, height));
    let mut body = col()
        .key("main")
        .role("main")
        .label("Research operations")
        .w_full()
        .max_w(1200.)
        .padding(if width < 630. { 16. } else { 26. })
        .gap(20.)
        .child(header)
        .child(details)
        .child(history(s, ledger, k, width));
    if let Some(rec) = report.recommendations.first() {
        body = body.child(
            col()
                .key("meta-recommendation")
                .gap(6.)
                .w_full()
                .padding(14.)
                .radius(k.radius.md)
                .fill(k.c.layer_01)
                .child(label(k, "Recommendation"))
                .child(
                    text(rec.clone())
                        .font(k.ty.body)
                        .color(k.c.text_muted)
                        .wrap(),
                ),
        );
    }
    col().w(0.).min_w(0.).grow(1.).h_full().child(scroll(
        "campaign-scroll",
        col().w_full().items_center().child(body),
        k,
    ))
}

fn range(values: &[f32]) -> (f32, f32) {
    let (lo, hi) = values
        .iter()
        .copied()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let pad = if hi > lo {
        (hi - lo) * 0.18
    } else {
        (lo.abs() * 0.02).max(0.01)
    };
    (lo - pad, hi + pad)
}

fn chart(s: &AppState, ledger: &CampaignLedger, k: &Kit, height: f32) -> El {
    let metric = &ledger.config.metric;
    let title = row()
        .w_full()
        .center_y()
        .gap(8.)
        .child(
            heading(k, &metric.name, 15.)
                .single_line()
                .truncate()
                .min_w(0.),
        )
        .child(label(k, metric.direction.as_str()));
    let mut chart = col().w_full().gap(8.).child(title);
    // Use the most recent measured samples. Always label by the original
    // iteration, never turn a failed measurement into a zero.
    let mut measured: Vec<_> = ledger
        .experiments
        .iter()
        .rev()
        .filter_map(|e| e.metric_value.map(|v| (e.iteration, v as f32)))
        .filter(|(_, v)| v.is_finite())
        .take(48)
        .collect();
    if measured.len() < 2 {
        let msg = if measured.is_empty() {
            "Run the baseline to record the first measurement."
        } else {
            "The curve appears with the second measurement."
        };
        return chart.child(label(k, msg).wrap().key("chart-empty"));
    }
    measured.reverse();
    let (labels, values): (Vec<_>, Vec<_>) = measured
        .into_iter()
        .map(|(i, v)| (i.to_string(), v))
        .unzip();
    let (lo, hi) = range(&values);
    let places = (2.0 - (hi - lo).log10().floor()).clamp(1., 6.) as usize;
    chart = chart.child(
        LineChart::new("primary-metric")
            .label("Primary metric by measured experiment")
            .labels(labels)
            .series_colored(metric.name.clone(), values, k.c.text_accent)
            .range(lo, hi)
            .line_width(2.5)
            .height((height * 0.135).clamp(74., 170.))
            .hovered(s.chart_hover)
            .on_hover(|s: &mut AppState, i| s.chart_hover = i)
            .format(move |v| format!("{v:.places$}"))
            .build(k),
    );
    chart
}

fn matches_filter(status: ExperimentStatus, filter: usize) -> bool {
    use ExperimentStatus::*;
    match filter {
        1 => status == Keep,
        2 => matches!(status, Crash | Timeout | Blocked | WaitingForHuman),
        _ => true,
    }
}

fn history(s: &AppState, ledger: &CampaignLedger, k: &Kit, width: f32) -> El {
    let entries: Vec<_> = ledger
        .experiments
        .iter()
        .rev()
        .filter(|e| matches_filter(e.status, s.ledger_filter))
        .collect();
    let pages = entries.len().div_ceil(PAGE_SIZE);
    let page = s.ledger_page.min(pages.saturating_sub(1));
    let filter = SegmentedControl::new(&["All", "Kept", "Issues"], Some(s.ledger_filter))
        .label("Filter experiments")
        .fit()
        .on_pick(|s: &mut AppState, i, _| {
            s.ledger_page = 0;
            s.ledger_filter = i;
        })
        .build(k)
        .key("filter");
    let mut list = col().key("experiments").w_full().gap(4.).child(
        row()
            .w_full()
            .gap(9.)
            .center_y()
            .h(42.)
            .child(heading(k, "Experiments", 17.))
            .child(label(k, entries.len().to_string()))
            .child(el().grow(1.))
            .child(filter),
    );
    if pages > 1 {
        list = list.child(
            row()
                .w_full()
                .gap(10.)
                .center_y()
                .child(action(
                    k,
                    "newer",
                    "Newer",
                    ButtonVariant::Ghost,
                    page == 0,
                    |s| s.ledger_page = s.ledger_page.saturating_sub(1),
                ))
                .child(label(k, format!("Page {} of {pages}", page + 1)))
                .child(action(
                    k,
                    "older",
                    "Older",
                    ButtonVariant::Ghost,
                    page + 1 >= pages,
                    |s| s.ledger_page += 1,
                )),
        );
    }
    if entries.is_empty() {
        return list.child(
            label(
                k,
                if ledger.experiments.is_empty() {
                    "Your experiments will appear here."
                } else {
                    "No experiments match this filter."
                },
            )
            .padding(12.),
        );
    }
    let expanded = width >= 660.;
    let mut header = row()
        .w_full()
        .center_y()
        .h(28.)
        .gap(9.)
        .px(10.)
        .child(label(k, "Run").w(42.))
        .child(label(k, "Status").w(78.))
        .child(label(k, "Hypothesis").w(0.).grow(1.))
        .child(col().items_end().w(86.).child(label(k, "Metric")));
    if expanded {
        header = header.child(col().items_end().w(59.).child(label(k, "Duration")));
    }
    list = list.child(header).child(h_rule(k));
    for e in entries.into_iter().skip(page * PAGE_SIZE).take(PAGE_SIZE) {
        list = list.child(experiment_row(s, e, k, expanded));
    }
    list
}

fn experiment_row(s: &AppState, e: &ExperimentRecord, k: &Kit, expanded: bool) -> El {
    let selected = s.selected_experiment.as_deref() == Some(e.id.as_str());
    let id = e.id.clone();
    let color = status_color(k, e.status);
    let mut record = row()
        .key(format!("experiment/{}", e.id))
        .role("button")
        .hit()
        .w_full()
        .h(37.)
        .label(format!(
            "Experiment {} · {} · {}",
            e.iteration,
            e.status.label(),
            e.hypothesis
        ))
        .gap(9.)
        .px(10.)
        .center_y()
        .radius(8.)
        .fill(if selected { k.c.layer_03 } else { k.c.page })
        .on_press(move |s: &mut AppState| s.inspect(id.clone()))
        .child(
            text(format!("#{}", e.iteration))
                .font(k.ty.mono)
                .color(k.c.text_faint)
                .w(42.),
        )
        .child(
            row()
                .w(78.)
                .center_y()
                .gap(4.)
                .child(
                    text(marks::status(e.status, s.spin_frame))
                        .font(mark_font(e.status))
                        .color(color)
                        .w(13.),
                )
                .child(text(e.status.label()).font(k.ty.small_medium).color(color)),
        )
        .child(
            text(e.hypothesis.clone())
                .font(k.ty.ui)
                .color(k.c.text_base)
                .w(0.)
                .grow(1.)
                .min_w(0.)
                .single_line()
                .truncate(),
        )
        .child(
            col().w(86.).items_end().child(
                text(e.metric_value.map_or("—".into(), metric))
                    .font(k.ty.mono)
                    .color(k.c.text_base)
                    .single_line()
                    .truncate(),
            ),
        );
    if expanded {
        record = record.child(col().w(59.).items_end().child(label(
            k,
            e.duration_secs.map_or("—".into(), |v| format!("{v:.1}s")),
        )));
    }
    k.interactive(record)
}

pub(super) fn status_color(k: &Kit, status: ExperimentStatus) -> Color {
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plot_scales_to_measurements_and_handles_flat_series() {
        let (lo, hi) = range(&[15.14, 15.62, 16.31]);
        assert!(lo < 15.14 && hi > 16.31 && hi - lo < 2.);
        for v in [0., -1., 18.] {
            let (lo, hi) = range(&[v, v]);
            assert!(lo < v && v < hi);
        }
        assert_eq!(metric(-0.000001), "-1.000e-6");
    }
}
