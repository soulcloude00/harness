//! Drawing. Everything here is a pure function of the state and the wall clock, so a frame can be
//! rendered into a `TestBackend` and asserted on.

use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::dashboard::{
    AgentRow, AgentStatus, CampaignView, DashboardState, ExperimentRow, LogKind, Target, View,
};
use crate::glyphs;
use crate::graph;
use crate::theme::Palette;

/// Smallest frame the full layout is attempted in; below it a one-line summary is drawn.
const MIN_W: u16 = 24;
const MIN_H: u16 = 8;
/// Lines of one tool result shown before the rest is folded.
const RESULT_LINES: usize = 12;

pub(crate) fn fits(area: Rect) -> bool {
    area.width >= MIN_W && area.height >= MIN_H
}

/// Draw the whole dashboard for wall-clock `now_ms`.
pub fn render(frame: &mut Frame, state: &DashboardState, now_ms: u128) {
    let p = Palette::default();
    let area = frame.area();
    if p.panel.is_some() {
        frame.render_widget(Block::default().style(p.base()), area);
    }
    if !fits(area) {
        if state
            .selected_agent()
            .is_some_and(|agent| agent.pending.is_some())
        {
            frame.render_widget(Paragraph::new("Resize to 24 × 8"), area);
            return;
        }
        let line = Line::from(vec![
            Span::styled(format!("{} ", glyphs::HIVE), Style::default().fg(p.swarm)),
            Span::raw(state.counts_text()),
        ]);
        frame.render_widget(Paragraph::new(fit_line(line, area.width as usize)), area);
        return;
    }

    let [body, footer] = Layout::vertical([Constraint::Min(0), Constraint::Length(1)]).areas(area);
    let campaign = match (state.view, &state.campaign) {
        (View::Campaign, Some(c)) => Some(c),
        _ => None,
    };
    match campaign {
        Some(c) => render_campaign(frame, body, state, c, &p, now_ms),
        None => render_agents(frame, body, state, &p, now_ms),
    }
    render_footer(frame, footer, state, &p);
    if state.show_help {
        render_help(frame, area, state, &p);
    }
}

// ── agents view ──────────────────────────────────────────────────────

fn render_agents(frame: &mut Frame, area: Rect, s: &DashboardState, p: &Palette, now: u128) {
    // Never leave the decision keys active with only an agent list on screen.
    // On a split pane the request takes precedence over charts and log history.
    if (area.width < 56 || area.height < 16)
        && let Some(agent) = s.selected_agent()
        && let Some(pending) = &agent.pending
    {
        let card_h = (area.height - 1).min(11);
        let [top, request] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(card_h)]).areas(area);
        if top.height >= 5 {
            render_sidebar(frame, top, s, p, now);
        } else {
            let caption = format!("{}  ·  {}", agent.name, agent.task);
            frame.render_widget(
                Line::styled(
                    fit(&caption, top.width as usize),
                    Style::default().fg(p.text),
                ),
                top,
            );
        }
        render_approval(frame, request, pending, p, now);
        return;
    }
    let header_h = if area.height >= 18 { 4 } else { 3 };
    let [header, main] =
        Layout::vertical([Constraint::Length(header_h), Constraint::Min(0)]).areas(area);
    render_header(frame, header, s, p, now);

    if main.width < 56 {
        render_sidebar(frame, main, s, p, now);
        return;
    }
    let side_w = (main.width as u32 * 32 / 100).clamp(24, 44) as u16;
    let [side, detail] =
        Layout::horizontal([Constraint::Length(side_w), Constraint::Min(0)]).areas(main);
    render_sidebar(frame, side, s, p, now);
    render_detail(frame, detail, s, p, now);
}

fn card<'a>(p: &Palette, title: Line<'a>) -> Block<'a> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(p.line))
        .title(title)
}

fn render_header(frame: &mut Frame, area: Rect, s: &DashboardState, p: &Palette, now: u128) {
    let mut title = vec![
        Span::styled(format!(" {} ", glyphs::HIVE), Style::default().fg(p.swarm)),
        Span::styled(
            s.title.clone(),
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ),
    ];
    if !s.subtitle.is_empty() {
        title.push(Span::styled(
            format!(" · {}", s.subtitle),
            Style::default().fg(p.dim),
        ));
    }
    title.push(Span::raw(" "));
    let block = card(p, Line::from(title));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width == 0 {
        return;
    }

    // Row one: counts by status on the left, totals on the right.
    let mut counts: Vec<Span> = Vec::new();
    for (status, n) in s.counts() {
        if !counts.is_empty() {
            counts.push(Span::styled("  ", Style::default()));
        }
        counts.push(Span::styled(
            format!("{} ", status.glyph(now)),
            Style::default().fg(p.status(status)),
        ));
        counts.push(Span::styled(
            format!("{n} {}", status.label()),
            Style::default().fg(p.text),
        ));
    }
    if counts.is_empty() {
        counts.push(Span::styled("no agents", Style::default().fg(p.dim)));
    }
    let mut totals = format!("{} tok", glyphs::tokens(s.total_tokens()));
    if s.incomplete_usage() {
        totals.push_str(" · partial");
    } else if let Some(cost) = s.total_cost() {
        totals.push_str(&format!(" · {}", glyphs::money(cost)));
    }
    totals.push_str(&format!(
        " · {}",
        glyphs::age_ms(now.saturating_sub(s.started_ms))
    ));
    let right_w = (totals.width() as u16 + 1).min(inner.width / 2);
    let row = Rect { height: 1, ..inner };
    let [left, right] =
        Layout::horizontal([Constraint::Min(0), Constraint::Length(right_w)]).areas(row);
    frame.render_widget(
        Paragraph::new(fit_line(Line::from(counts), left.width as usize)),
        left,
    );
    frame.render_widget(
        Paragraph::new(Span::styled(
            fit(&totals, right.width as usize),
            Style::default().fg(p.dim),
        ))
        .right_aligned(),
        right,
    );

    // Row two: aggregate token throughput as a braille graph.
    if inner.height >= 2 {
        let row = Rect {
            y: inner.y + 1,
            height: 1,
            ..inner
        };
        let label = "throughput ";
        let label_w = (label.width() as u16).min(row.width);
        let [l, g] =
            Layout::horizontal([Constraint::Length(label_w), Constraint::Min(0)]).areas(row);
        frame.render_widget(
            Paragraph::new(Span::styled(label, Style::default().fg(p.dim))),
            l,
        );
        let series = s.throughput();
        let max = series.iter().copied().fold(0.0_f64, f64::max);
        let unit: Vec<f64> = series
            .iter()
            .map(|v| if max > 0.0 { v / max } else { 0.0 })
            .collect();
        let color = p.graph.first().copied().unwrap_or(p.text);
        let lines = graph::plot(&[(&unit, color)], g.width, 1);
        frame.render_widget(Paragraph::new(lines), g);
    }
}

fn render_sidebar(frame: &mut Frame, area: Rect, s: &DashboardState, p: &Palette, now: u128) {
    let block = card(
        p,
        Line::from(Span::styled(" agents ", Style::default().fg(p.text))),
    );
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 2 || inner.width < 4 {
        return;
    }
    if s.agents.is_empty() {
        frame.render_widget(
            Paragraph::new(Span::styled("no agents yet", Style::default().fg(p.dim))),
            inner,
        );
        return;
    }
    let visible = (inner.height / 2).max(1) as usize;
    let selected = s.selected.min(s.agents.len() - 1);
    let start = (selected + 1).saturating_sub(visible);
    let width = inner.width as usize;
    let mut lines: Vec<Line> = Vec::new();
    for (index, agent) in s.agents.iter().enumerate().skip(start).take(visible) {
        let is_sel = index == selected;
        let (top, sub) = agent_lines(agent, is_sel, width, p, now);
        lines.push(top);
        lines.push(sub);
    }
    if s.agents.len() > start + visible && lines.len() as u16 >= inner.height {
        // Leave the overflow hint in the last row.
        lines.truncate(inner.height as usize - 1);
        lines.push(Line::from(Span::styled(
            fit(
                &format!("  ↓ {} more", s.agents.len() - start - visible),
                width,
            ),
            Style::default().fg(p.dim),
        )));
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

/// An agent's two sidebar rows: mark, glyph and name; then the tree elbow with model, age, tokens.
fn agent_lines(
    a: &AgentRow,
    selected: bool,
    width: usize,
    p: &Palette,
    now: u128,
) -> (Line<'static>, Line<'static>) {
    let needs_you = a.status == AgentStatus::Blocked || a.pending.is_some();
    let mark = if needs_you {
        Span::styled(
            glyphs::READY,
            Style::default()
                .fg(p.pulse(p.blocked, p.dim, now))
                .add_modifier(Modifier::BOLD),
        )
    } else if selected {
        Span::styled(glyphs::SELECTED, Style::default().fg(p.accent))
    } else {
        Span::raw(" ")
    };
    let status = if a.pending.is_some() {
        AgentStatus::Blocked
    } else {
        a.status
    };
    let glyph = Span::styled(
        status.glyph(now).to_string(),
        Style::default().fg(p.status(status)),
    );
    let mut name_style = Style::default().fg(p.text);
    if selected {
        name_style = name_style.add_modifier(Modifier::BOLD);
    }
    let label = match status {
        AgentStatus::Blocked | AgentStatus::Failed => format!(" {}", status.label()),
        _ => String::new(),
    };
    let name_w = width.saturating_sub(4 + label.width());
    let top = Line::from(vec![
        mark,
        Span::raw(" "),
        glyph,
        Span::raw(" "),
        Span::styled(fit(&a.name, name_w), name_style),
        Span::styled(label, Style::default().fg(p.status(status))),
    ]);

    let mut meta = vec![a.model.clone()];
    if let Some(ms) = a.elapsed_ms(now) {
        meta.push(glyphs::age_ms(ms));
    }
    let total = a.total_tokens();
    if total > 0 {
        meta.push(glyphs::tokens(total));
    }
    let sub_style = Style::default().fg(if selected { p.text } else { p.dim });
    let elbow = format!("  {} ", glyphs::TREE_END);
    let rest = width.saturating_sub(elbow.width());
    let sub = Line::from(vec![
        Span::styled(elbow, Style::default().fg(p.line)),
        Span::styled(fit(&meta.join(" · "), rest), sub_style),
    ]);
    (top, sub)
}

fn render_detail(frame: &mut Frame, area: Rect, s: &DashboardState, p: &Palette, now: u128) {
    let Some(agent) = s.selected_agent() else {
        let block = card(p, Line::from(" detail "));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        frame.render_widget(
            Paragraph::new(Span::styled("nothing selected", Style::default().fg(p.dim))),
            inner,
        );
        return;
    };
    let status = if agent.pending.is_some() {
        AgentStatus::Blocked
    } else {
        agent.status
    };
    let title = Line::from(vec![
        Span::styled(
            format!(" {} ", status.glyph(now)),
            Style::default().fg(p.status(status)),
        ),
        Span::styled(
            agent.name.clone(),
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" · {} ", status.label()),
            Style::default().fg(p.status(status)),
        ),
    ]);
    let block = card(p, title).title_top(
        Line::from(Span::styled(
            format!(" {} ", agent.model),
            Style::default().fg(p.dim),
        ))
        .right_aligned(),
    );
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 4 {
        return;
    }
    let width = inner.width as usize;

    // Task, stats and the token spark.
    let mut head: Vec<Line> = Vec::new();
    let task_lines = wrap(&agent.task, width.saturating_sub(5).max(1));
    for (i, line) in task_lines.iter().take(2).enumerate() {
        let label = if i == 0 { "task " } else { "     " };
        let mut text = line.clone();
        if i == 1 && task_lines.len() > 2 {
            text = fit(&format!("{text} …"), width.saturating_sub(5));
        }
        head.push(Line::from(vec![
            Span::styled(label, Style::default().fg(p.dim)),
            Span::styled(text, Style::default().fg(p.text)),
        ]));
    }
    let mut stats = vec![format!("turn {}", agent.turns)];
    stats.push(format!("in {}", glyphs::tokens(agent.input_tokens)));
    stats.push(format!("out {}", glyphs::tokens(agent.output_tokens)));
    if agent.cache_read_tokens > 0 {
        stats.push(format!("cache {}", glyphs::tokens(agent.cache_read_tokens)));
    }
    if agent.incomplete_usage {
        stats.push("partial usage".into());
    } else if let Some(cost) = agent.cost {
        stats.push(glyphs::money(cost));
    }
    if let Some(ms) = agent.elapsed_ms(now) {
        stats.push(glyphs::age_ms(ms));
    }
    if let Some(tool) = &agent.last_tool {
        stats.push(format!("last {tool}"));
    }
    head.push(Line::from(Span::styled(
        fit(&stats.join(" · "), width),
        Style::default().fg(p.dim),
    )));
    if !agent.token_history.is_empty() && inner.height >= 12 {
        let label = "tokens ";
        let cells = width.saturating_sub(label.width());
        let mut spans = vec![Span::styled(label, Style::default().fg(p.dim))];
        spans.extend(graph::spark_hued(
            &graph::levels(&agent.token_history),
            cells,
            &p.graph,
        ));
        head.push(Line::from(spans));
    }
    let head_h = (head.len() as u16).min(inner.height);
    let rule_h = u16::from(inner.height > head_h);
    let card_h = agent.pending.as_ref().map_or(0, |request| {
        let detail = wrap(&request.summary, width.saturating_sub(2))
            .len()
            .clamp(1, 7) as u16;
        (4 + detail).min(inner.height.saturating_sub(head_h + rule_h))
    });
    let [head_area, rule_area, log_area, card_area] = Layout::vertical([
        Constraint::Length(head_h),
        Constraint::Length(rule_h),
        Constraint::Min(0),
        Constraint::Length(card_h),
    ])
    .areas(inner);
    frame.render_widget(Paragraph::new(head), head_area);

    let log = log_lines(agent, width, p, now);
    let h = log_area.height as usize;
    let max_scroll = log.len().saturating_sub(h);
    let scroll = s.log_scroll.min(max_scroll);
    if rule_area.height > 0 {
        let marker = if scroll > 0 {
            format!(" ↑{scroll} · PgDn ")
        } else {
            String::new()
        };
        let rule_w = width.saturating_sub(marker.width());
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("─".repeat(rule_w), Style::default().fg(p.line)),
                Span::styled(marker, Style::default().fg(p.accent)),
            ])),
            rule_area,
        );
    }
    let start = log.len().saturating_sub(h + scroll);
    let window: Vec<Line> = log.into_iter().skip(start).take(h).collect();
    frame.render_widget(Paragraph::new(window), log_area);

    if card_h > 0
        && let Some(pending) = &agent.pending
    {
        render_approval(frame, card_area, pending, p, now);
    }
}

/// The agent's log as wrapped, styled visual lines, the live stream at the tail.
fn log_lines(a: &AgentRow, width: usize, p: &Palette, now: u128) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    if a.log.is_empty() && a.streaming.is_empty() {
        out.push(Line::from(Span::styled(
            match a.status {
                AgentStatus::Queued => "queued…",
                _ => "waiting for the first event…",
            },
            Style::default().fg(p.dim),
        )));
        return out;
    }
    for (i, entry) in a.log.iter().enumerate() {
        let (first, rest): (&str, &str) = match entry.kind {
            LogKind::User => (glyphs::PROMPT, " "),
            LogKind::Assistant => ("", ""),
            LogKind::ToolCall => (glyphs::TREE_MID, "│ "),
            LogKind::ToolResult { .. } => (glyphs::TREE_END, "  "),
            LogKind::Error => (glyphs::LED, " "),
            LogKind::Info => (glyphs::QUIET, " "),
        };
        if entry.kind == LogKind::User && i > 0 {
            out.push(Line::default());
        }
        let first = if first.is_empty() {
            String::new()
        } else {
            format!("{first} ")
        };
        let rest = if rest.is_empty() {
            String::new()
        } else {
            format!("{rest} ")
        };
        let indent = first.width().max(rest.width());
        let body_w = width.saturating_sub(indent).max(1);
        let mut wrapped = wrap(&entry.text, body_w);
        if matches!(entry.kind, LogKind::ToolResult { .. }) && wrapped.len() > RESULT_LINES {
            let hidden = wrapped.len() - RESULT_LINES;
            wrapped.truncate(RESULT_LINES);
            wrapped.push(format!("… +{hidden} lines"));
        }
        let style = p.log(entry.kind);
        let mark_style = match entry.kind {
            LogKind::ToolCall | LogKind::ToolResult { .. } => Style::default().fg(p.line),
            _ => style,
        };
        for (j, text) in wrapped.into_iter().enumerate() {
            let prefix = if j == 0 { first.clone() } else { rest.clone() };
            out.push(Line::from(vec![
                Span::styled(pad(&prefix, indent), mark_style),
                Span::styled(text, style),
            ]));
        }
    }
    if !a.streaming.is_empty() {
        let style = p.log(LogKind::Assistant);
        let mut wrapped = wrap(&a.streaming, width.max(2) - 1);
        if wrapped.is_empty() {
            wrapped.push(String::new());
        }
        let last = wrapped.len() - 1;
        for (j, text) in wrapped.into_iter().enumerate() {
            let mut spans = vec![Span::styled(text, style)];
            if j == last && a.status == AgentStatus::Working {
                spans.push(Span::styled(
                    glyphs::spin_frame(now),
                    Style::default().fg(p.working),
                ));
            }
            out.push(Line::from(spans));
        }
    }
    out
}

fn render_approval(
    frame: &mut Frame,
    area: Rect,
    pending: &crate::dashboard::PendingApproval,
    p: &Palette,
    now: u128,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(p.blocked))
        .title(Line::from(Span::styled(
            format!(" {} approval needed ", glyphs::READY),
            Style::default().fg(p.blocked).add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(Clear, area);
    frame.render_widget(block, area);
    let width = inner.width as usize;
    let room = inner.height.saturating_sub(1) as usize;
    let mut lines = vec![Line::styled(
        fit(&pending.tool, width),
        Style::default().fg(p.tool).add_modifier(Modifier::BOLD),
    )];
    let summary = wrap(&pending.summary, width.max(1));
    for (n, part) in summary.iter().take(room.saturating_sub(1)).enumerate() {
        let value = if n + 2 == room && summary.len() > n + 1 {
            format!("{}…", fit(part, width.saturating_sub(1)))
        } else {
            part.clone()
        };
        lines.push(Line::styled(value, Style::default().fg(p.text)));
    }
    lines.resize_with(room, Line::default);
    lines.push(Line::from(vec![
        Span::styled(
            "y",
            Style::default().fg(p.done).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" approve · ", Style::default().fg(p.dim)),
        Span::styled(
            "n",
            Style::default().fg(p.blocked).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" deny", Style::default().fg(p.dim)),
    ]));
    frame.render_widget(Paragraph::new(lines), inner);
    beam(frame.buffer_mut(), area, p.blocked, Some(now));
}

// ── campaign view ────────────────────────────────────────────────────

fn render_campaign(
    frame: &mut Frame,
    area: Rect,
    s: &DashboardState,
    c: &CampaignView,
    p: &Palette,
    now: u128,
) {
    let graph_h = (area.height / 2).clamp(5, 12);
    let [summary, graph_area, table] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Length(graph_h),
        Constraint::Min(0),
    ])
    .areas(area);

    // Summary.
    let block = card(
        p,
        Line::from(vec![
            Span::styled(" ◆ ", Style::default().fg(p.accent)),
            Span::styled(
                c.name.clone(),
                Style::default().fg(p.text).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" · {} ", c.mode), Style::default().fg(p.dim)),
        ]),
    );
    let inner = block.inner(summary);
    frame.render_widget(block, summary);
    let best = c.best_so_far().last().copied();
    let count = |names: &[&str]| {
        c.experiments
            .iter()
            .filter(|e| names.contains(&e.status.as_str()))
            .count()
    };
    let arrow = if c.direction_lower_is_better {
        "↓ lower is better"
    } else {
        "↑ higher is better"
    };
    let spans = vec![
        Span::styled(
            format!("{} ", c.metric_name),
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("{arrow} · "), Style::default().fg(p.dim)),
        Span::styled("best ", Style::default().fg(p.dim)),
        Span::styled(
            best.map_or("—".into(), metric_text),
            Style::default().fg(p.done).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" · {} experiments  ", c.experiments.len()),
            Style::default().fg(p.dim),
        ),
        Span::styled(format!("{} ", glyphs::DONE), Style::default().fg(p.done)),
        Span::styled(format!("{} keep  ", count(&["keep"])), Style::default()),
        Span::styled(format!("{} ", glyphs::QUIET), Style::default().fg(p.dim)),
        Span::styled(
            format!("{} discard  ", count(&["discard"])),
            Style::default(),
        ),
        Span::styled(format!("{} ", glyphs::LED), Style::default().fg(p.blocked)),
        Span::styled(
            format!("{} crash", count(&["crash", "timeout"])),
            Style::default(),
        ),
    ];
    frame.render_widget(
        Paragraph::new(fit_line(Line::from(spans), inner.width as usize)),
        inner,
    );

    // Metric graph.
    let metric_color = p.graph.get(3).copied().unwrap_or(p.accent);
    let block = card(
        p,
        Line::from(Span::styled(
            format!(" {} by iteration ", c.metric_name),
            Style::default().fg(p.text),
        )),
    )
    .title_top(
        Line::from(vec![
            Span::styled(" ── ", Style::default().fg(metric_color)),
            Span::styled("metric ", Style::default().fg(p.dim)),
            Span::styled("── ", Style::default().fg(p.done)),
            Span::styled("best ", Style::default().fg(p.dim)),
        ])
        .right_aligned(),
    );
    let inner = block.inner(graph_area);
    frame.render_widget(block, graph_area);
    let metrics = c.metrics();
    let best_series = c.best_so_far();
    if inner.height > 0 && inner.width > 12 {
        let [labels, plot_area] =
            Layout::horizontal([Constraint::Length(11), Constraint::Min(0)]).areas(inner);
        if metrics.is_empty() {
            frame.render_widget(
                Paragraph::new(Span::styled(
                    "no metric reported yet",
                    Style::default().fg(p.dim),
                )),
                plot_area,
            );
        } else {
            // Each dot column is one sample, so stretch a short campaign across the plot.
            let cols = plot_area.width as usize * 2;
            let best_series = graph::stretch(&best_series, cols);
            let metrics = graph::stretch(&metrics, cols);
            let (lines, scale) = graph::plot_scaled(
                &[(&best_series, p.done), (&metrics, metric_color)],
                plot_area.width,
                plot_area.height,
            );
            frame.render_widget(Paragraph::new(lines), plot_area);
            if let Some(scale) = scale {
                let mut label_lines = vec![Line::default(); labels.height as usize];
                if let Some(first) = label_lines.first_mut() {
                    *first = Line::from(Span::styled(
                        fit(&metric_text(scale.max), 10),
                        Style::default().fg(p.dim),
                    ));
                }
                if labels.height > 1
                    && let Some(last) = label_lines.last_mut()
                {
                    *last = Line::from(Span::styled(
                        fit(&metric_text(scale.min), 10),
                        Style::default().fg(p.dim),
                    ));
                }
                frame.render_widget(Paragraph::new(label_lines), labels);
            }
        }
    }

    // Experiments table, with notes beside or below it when there is room.
    let (table_area, notes_area) = if c.notes.is_empty() {
        (table, None)
    } else if table.width >= 100 {
        let [t, n] =
            Layout::horizontal([Constraint::Percentage(66), Constraint::Min(0)]).areas(table);
        (t, Some(n))
    } else if table.height >= 12 {
        let notes_h = (c.notes.len() as u16).min(4) + 2;
        let [t, n] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(notes_h)]).areas(table);
        (t, Some(n))
    } else {
        (table, None)
    };
    render_experiments(frame, table_area, s, c, p, now);
    if let Some(area) = notes_area {
        let block = card(p, Line::from(" notes "));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let width = inner.width as usize;
        let mut lines: Vec<Line> = Vec::new();
        for note in c.notes.iter().rev() {
            for (j, text) in wrap(note, width.saturating_sub(2).max(1))
                .into_iter()
                .enumerate()
            {
                let mark = if j == 0 { "· " } else { "  " };
                lines.push(Line::from(vec![
                    Span::styled(mark, Style::default().fg(p.dim)),
                    Span::styled(text, Style::default().fg(p.text)),
                ]));
            }
            if lines.len() >= inner.height as usize {
                break;
            }
        }
        lines.truncate(inner.height as usize);
        frame.render_widget(Paragraph::new(lines), inner);
    }
}

fn experiment_glyph(e: &ExperimentRow, p: &Palette, now: u128) -> Span<'static> {
    let (glyph, color) = match e.status.as_str() {
        "keep" => (glyphs::DONE, p.done),
        "discard" | "planned" => (glyphs::QUIET, p.dim),
        "crash" | "timeout" => (glyphs::LED, p.blocked),
        "running" => (glyphs::spin_frame(now), p.working),
        "waiting" | "blocked" => (glyphs::READY, p.pulse(p.blocked, p.dim, now)),
        _ => (glyphs::QUIET, p.dim),
    };
    Span::styled(glyph.to_string(), Style::default().fg(color))
}

fn render_experiments(
    frame: &mut Frame,
    area: Rect,
    s: &DashboardState,
    c: &CampaignView,
    p: &Palette,
    now: u128,
) {
    let block = card(p, Line::from(" experiments "));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 10 {
        return;
    }
    let width = inner.width as usize;
    let fixed = 2 + 5 + 12;
    let text_w = width.saturating_sub(fixed);
    let hyp_w = text_w * 3 / 5;
    let reason_w = text_w.saturating_sub(hyp_w + 1);
    let header = Line::from(Span::styled(
        fit(
            &format!(
                "  {:>4} {:>11} {:<hyp_w$} {}",
                "#", "metric", "hypothesis", "decision"
            ),
            width,
        ),
        Style::default().fg(p.dim).add_modifier(Modifier::BOLD),
    ));
    let body_h = inner.height.saturating_sub(1) as usize;
    let total = c.experiments.len();
    let scroll = s.log_scroll.min(total.saturating_sub(body_h));
    let start = total.saturating_sub(body_h + scroll);
    let mut lines = vec![header];
    if c.experiments.is_empty() {
        lines.push(Line::from(Span::styled(
            "  no experiments yet",
            Style::default().fg(p.dim),
        )));
    }
    for e in c.experiments.iter().skip(start).take(body_h) {
        let metric_style = if e.is_best {
            Style::default().fg(p.done).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.text)
        };
        let metric = e.metric.map_or("—".into(), metric_text);
        let metric = if e.is_best {
            format!("★{metric}")
        } else {
            metric
        };
        lines.push(Line::from(vec![
            experiment_glyph(e, p, now),
            Span::raw(" "),
            Span::styled(format!("{:>4} ", e.iteration), Style::default().fg(p.dim)),
            Span::styled(format!("{:>11} ", fit(&metric, 11)), metric_style),
            Span::styled(
                pad(&fit(&first_line(&e.hypothesis), hyp_w), hyp_w + 1),
                Style::default().fg(p.text),
            ),
            Span::styled(
                fit(&first_line(&e.reason), reason_w),
                Style::default().fg(p.dim),
            ),
        ]));
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

// ── footer and help ──────────────────────────────────────────────────

fn render_footer(frame: &mut Frame, area: Rect, s: &DashboardState, p: &Palette) {
    let width = area.width as usize;
    if let Some(input) = &s.input {
        let label = match input.target {
            Target::All => format!("» all {} agents: ", s.agents.len()),
            Target::Selected => format!(
                "{} {}: ",
                glyphs::PROMPT,
                s.selected_agent().map_or("agent", |a| a.name.as_str())
            ),
        };
        let label = fit(&label, width / 2);
        let room = width.saturating_sub(label.width() + 1);
        let text = tail(&input.text, room);
        let cursor_x = area.x + (label.width() + text.width()) as u16;
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(
                    label,
                    Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
                ),
                Span::styled(text, Style::default().fg(p.text)),
            ])),
            area,
        );
        frame.set_cursor_position((cursor_x.min(area.right().saturating_sub(1)), area.y));
        return;
    }

    let mut keys: Vec<(&str, &str)> = match s.view {
        View::Campaign => vec![("j/k", "scroll")],
        View::Agents => vec![
            ("j/k", "select"),
            ("y/n", "approve"),
            ("i", "prompt"),
            ("B", "broadcast"),
            ("c", "cancel"),
        ],
    };
    // Switching views only makes sense when both have something to show.
    if s.campaign.is_some() && !s.agents.is_empty() {
        keys.push(("tab", "view"));
    }
    keys.push(("?", "help"));
    keys.push(("q", "quit"));
    let status_w = if s.status_line.is_empty() {
        0
    } else {
        (s.status_line.width() + 1).min(width / 2)
    };
    let room = width.saturating_sub(status_w);
    let mut spans: Vec<Span> = Vec::new();
    let mut used = 0;
    for (key, what) in keys {
        let item_w = key.width() + what.width() + 3;
        if used + item_w > room {
            break;
        }
        spans.push(Span::styled(
            key.to_string(),
            Style::default().fg(p.text).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            format!(" {what}  "),
            Style::default().fg(p.dim),
        ));
        used += item_w;
    }
    let [left, right] =
        Layout::horizontal([Constraint::Min(0), Constraint::Length(status_w as u16)]).areas(area);
    frame.render_widget(Paragraph::new(Line::from(spans)), left);
    if status_w > 0 {
        frame.render_widget(
            Paragraph::new(Span::styled(
                fit(&s.status_line, right.width as usize),
                Style::default().fg(p.accent),
            ))
            .right_aligned(),
            right,
        );
    }
}

const HELP: [(&str, &str); 14] = [
    (
        "j / k  ↑ / ↓",
        "select agent (scroll table in campaign view)",
    ),
    ("g / G", "first / last agent"),
    ("PgUp / PgDn", "scroll the log"),
    ("y", "approve the selected agent's tool call"),
    ("n", "deny it"),
    ("c", "cancel the selected agent"),
    ("i", "send a prompt to the selected agent"),
    ("B", "broadcast a prompt to every agent"),
    ("Enter / Esc", "send / close the composer"),
    ("tab", "switch agents / campaign view"),
    ("r", "refresh"),
    ("?", "toggle this help"),
    ("q  ctrl+c", "quit"),
    ("", ""),
];

fn render_help(frame: &mut Frame, area: Rect, s: &DashboardState, p: &Palette) {
    let w = area.width.min(64);
    let h = area.height.min(HELP.len() as u16 + 3);
    let rect = Rect {
        x: area.x + (area.width - w) / 2,
        y: area.y + (area.height - h) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, rect);
    let block = card(
        p,
        Line::from(Span::styled(
            " keys ",
            Style::default().fg(p.accent).add_modifier(Modifier::BOLD),
        )),
    )
    .border_style(Style::default().fg(p.accent));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    let key_w = 14;
    let mut lines: Vec<Line> = HELP
        .iter()
        .filter(|(k, _)| !k.is_empty())
        .map(|(k, what)| {
            Line::from(vec![
                Span::styled(
                    pad(k, key_w),
                    Style::default().fg(p.text).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    fit(what, (inner.width as usize).saturating_sub(key_w)),
                    Style::default().fg(p.dim),
                ),
            ])
        })
        .collect();
    lines.push(Line::from(Span::styled(
        fit(&state_hint(s), inner.width as usize),
        Style::default().fg(p.dim),
    )));
    frame.render_widget(Paragraph::new(lines), inner);
}

fn state_hint(s: &DashboardState) -> String {
    format!("{} · Esc closes", s.counts_text())
}

// ── border beam (flokr) ──────────────────────────────────────────────

/// Light and heavy strokes the beam runs along; rounded corners have no heavy form.
const STROKES: [(&str, &str); 6] = [
    ("─", "━"),
    ("│", "┃"),
    ("╭", "╭"),
    ("╮", "╮"),
    ("╰", "╰"),
    ("╯", "╯"),
];

/// A short bright run travelling clockwise round a card's border, the rest dimmed behind it.
/// Under the head the stroke goes heavy, so the glint is a shape and not only a shade.
pub(crate) fn beam(buf: &mut Buffer, rect: Rect, hue: Color, ms: Option<u128>) {
    let rect = rect.intersection(buf.area);
    let cells = perimeter(rect);
    let n = cells.len();
    if n == 0 {
        return;
    }
    let head = ms.map(|ms| ((ms % glyphs::BEAM_MS) as usize * n / glyphs::BEAM_MS as usize) % n);
    let lit = Style::default().fg(hue).remove_modifier(Modifier::DIM);
    let dim = Style::default().fg(hue).add_modifier(Modifier::DIM);
    for (q, (x, y)) in cells.into_iter().enumerate() {
        let cell = &mut buf[(x, y)];
        let Some(&(light, heavy)) = STROKES
            .iter()
            .find(|(l, h)| *l == cell.symbol() || *h == cell.symbol())
        else {
            continue;
        };
        let (sym, style) = match head.map(|h| (h + n - q) % n) {
            Some(0..=2) => (heavy, lit),
            Some(3..=6) => (light, lit),
            _ => (light, dim),
        };
        cell.set_symbol(sym).set_style(style);
    }
}

/// A rect's border cells clockwise from its top-left corner.
fn perimeter(rect: Rect) -> Vec<(u16, u16)> {
    if rect.width == 0 || rect.height == 0 {
        return vec![];
    }
    let (x0, y0) = (rect.x, rect.y);
    let (x1, y1) = (rect.x + rect.width - 1, rect.y + rect.height - 1);
    let mut out: Vec<(u16, u16)> = (x0..=x1).map(|x| (x, y0)).collect();
    out.extend((y0 + 1..=y1).map(|y| (x1, y)));
    if y1 > y0 {
        out.extend((x0..x1).rev().map(|x| (x, y1)));
    }
    if x1 > x0 {
        out.extend((y0 + 1..y1).rev().map(|y| (x0, y)));
    }
    out
}

// ── text helpers ─────────────────────────────────────────────────────

/// Truncate to `max` display cells, ending in `…` when anything was cut.
pub(crate) fn fit(s: &str, max: usize) -> String {
    if s.width() <= max {
        return s.to_string();
    }
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut w = 0;
    for ch in s.chars() {
        let cw = ch.width().unwrap_or(0);
        if w + cw > max - 1 {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.push('…');
    out
}

/// The last `max` display cells of `s`, so a long composer line shows where you are typing.
fn tail(s: &str, max: usize) -> String {
    if s.width() <= max {
        return s.to_string();
    }
    let mut out: Vec<char> = Vec::new();
    let mut w = 0;
    for ch in s.chars().rev() {
        let cw = ch.width().unwrap_or(0);
        if w + cw > max {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.into_iter().rev().collect()
}

/// Right-pad with spaces to `width` display cells.
fn pad(s: &str, width: usize) -> String {
    let w = s.width();
    if w >= width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(width - w))
    }
}

/// Truncate a line of spans to `max` cells, cutting the span that crosses the edge.
fn fit_line(line: Line<'static>, max: usize) -> Line<'static> {
    let mut used = 0;
    let mut spans = Vec::new();
    for span in line.spans {
        let w = span.content.width();
        if used + w <= max {
            used += w;
            spans.push(span);
        } else {
            let room = max - used;
            if room > 0 {
                spans.push(Span::styled(fit(&span.content, room), span.style));
            }
            break;
        }
    }
    Line::from(spans)
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").to_string()
}

fn metric_text(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".into()
    } else if !(0.001..100_000.0).contains(&a) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

/// Word-wrap to `width` display cells; words longer than a line are hard-broken. Control
/// characters (ANSI escapes included) are dropped and tabs become four spaces.
pub(crate) fn wrap(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for raw in text.split('\n') {
        let clean: String = raw
            .replace('\t', "    ")
            .chars()
            .filter(|c| !c.is_control())
            .collect();
        let mut line = String::new();
        let mut w = 0;
        for word in clean.split_inclusive(' ') {
            let ww = word.width();
            if w + ww <= width {
                line.push_str(word);
                w += ww;
                continue;
            }
            let bare = word.trim_end_matches(' ');
            if w + bare.width() <= width {
                line.push_str(bare);
                out.push(std::mem::take(&mut line));
                w = 0;
                continue;
            }
            if w > 0 {
                out.push(line.trim_end().to_string());
                line.clear();
                w = 0;
            }
            for ch in word.chars() {
                let cw = ch.width().unwrap_or(0);
                if w + cw > width && w > 0 {
                    out.push(std::mem::take(&mut line));
                    w = 0;
                }
                line.push(ch);
                w += cw;
            }
        }
        out.push(line.trim_end().to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard::{AgentRow, ExperimentRow, PendingApproval};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn draw(state: &DashboardState, w: u16, h: u16, now: u128) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|f| render(f, state, now)).unwrap();
        let buf = terminal.backend().buffer().clone();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn sample() -> DashboardState {
        let mut s = DashboardState::new("swarm", "4 agents · gpt-x");
        s.started_ms = 0;
        let mut a = AgentRow::new(0, "fix-tests", "gpt-x", "Make the failing tests pass");
        a.status = AgentStatus::Working;
        a.started_ms = Some(0);
        a.input_tokens = 12_345;
        a.output_tokens = 678;
        a.cost = Some(0.0123);
        a.turns = 3;
        a.last_tool = Some("shell".into());
        a.push_log(LogKind::User, "Make the failing tests pass");
        a.push_log(LogKind::ToolCall, "shell cargo test");
        a.push_log(LogKind::ToolResult { ok: true }, "exit: 0\n12 passed");
        a.streaming = "All tests pass now".into();
        a.token_history = vec![10.0, 200.0, 50.0];
        let mut b = AgentRow::new(1, "refactor", "gpt-x", "Refactor the parser");
        b.status = AgentStatus::Blocked;
        b.pending = Some(PendingApproval {
            id: 9,
            tool: "shell".into(),
            summary: "rm -rf target".into(),
        });
        let mut c = AgentRow::new(2, "docs", "gpt-x", "Write docs");
        c.status = AgentStatus::Done;
        c.started_ms = Some(0);
        c.finished_ms = Some(42_000);
        let mut d = AgentRow::new(3, "bench", "gpt-x", "Benchmark");
        d.status = AgentStatus::Done;
        s.agents = vec![a, b, c, d];
        s
    }

    #[test]
    fn agents_view_draws_counts_glyphs_and_log() {
        let s = sample();
        let out = draw(&s, 120, 32, 0);
        // Header counts, flokr order of business.
        assert!(out.contains("1 working"), "{out}");
        assert!(out.contains("1 needs you"));
        assert!(out.contains("2 done"));
        // The working agent spins; finished ones carry a check; the blocked one an LED + chevron.
        assert!(out.contains(glyphs::SPIN[0]));
        assert!(out.contains(glyphs::DONE));
        assert!(out.contains(glyphs::LED));
        assert!(out.contains(glyphs::READY));
        // Detail pane of the selected (first) agent with the tool tree and live stream.
        assert!(out.contains("fix-tests"));
        assert!(out.contains("├─ shell cargo test"));
        assert!(out.contains("└─ exit: 0"));
        assert!(out.contains("All tests pass now"));
        assert!(out.contains("12.3k"));
        assert!(out.contains("$0.0"));
        assert!(out.contains("throughput"));
        // Footer key help.
        assert!(out.contains("approve"));
    }

    #[test]
    fn selected_blocked_agent_shows_the_approval_card() {
        let mut s = sample();
        s.selected = 1;
        let out = draw(&s, 120, 32, 0);
        assert!(out.contains("approval needed"), "{out}");
        assert!(out.contains("rm -rf target"));
        assert!(out.contains("y approve · n deny"));
        // At t=0 the beam's head is on the top-left corner and its heavy tail runs up the
        // left wall just behind it.
        assert!(out.contains('┃'));
    }

    #[test]
    fn approval_details_and_decisions_fit_in_a_split_terminal() {
        let mut state = sample();
        state.selected = 1;
        assert!(draw(&state, 23, 7, 0).contains("Resize"));
        for (w, h) in [(24, 8), (48, 18), (56, 9), (96, 14), (120, 17)] {
            let out = draw(&state, w, h, 0);
            for text in [
                "approval needed",
                "shell",
                "rm -rf target",
                "y approve · n deny",
            ] {
                assert!(out.contains(text), "{w}×{h} missing {text}: {out}");
            }
        }
    }

    #[test]
    fn multiline_approvals_use_spare_rows_before_the_log() {
        let mut state = sample();
        state.selected = 1;
        state.agents[1].pending.as_mut().unwrap().summary =
            "first line\nsecond line\nlast line".into();
        for (width, height) in [(44, 16), (80, 24), (180, 60)] {
            let out = draw(&state, width, height, 0);
            assert!(
                out.contains("last line") && out.contains("y approve · n deny"),
                "{out}"
            );
        }
    }

    #[test]
    fn spinner_turns_with_the_clock() {
        let s = sample();
        let a = draw(&s, 120, 32, 0);
        let b = draw(&s, 120, 32, 80);
        assert!(a.contains(glyphs::SPIN[0]));
        assert!(b.contains(glyphs::SPIN[1]));
    }

    #[test]
    fn composer_and_help_render() {
        let mut s = sample();
        s.input = Some(crate::InputState {
            target: Target::All,
            text: "run the benches".into(),
        });
        let out = draw(&s, 100, 24, 0);
        assert!(out.contains("» all 4 agents: run the benches"), "{out}");
        s.input = None;
        s.show_help = true;
        let out = draw(&s, 100, 30, 0);
        assert!(out.contains("keys"));
        assert!(out.contains("broadcast a prompt"));
    }

    #[test]
    fn scrolled_log_shows_a_marker() {
        let mut s = sample();
        for i in 0..80 {
            s.agents[0].push_log(LogKind::Assistant, format!("line {i}"));
        }
        s.log_scroll = 5;
        let out = draw(&s, 120, 32, 0);
        assert!(out.contains("↑5 · PgDn"), "{out}");
        assert!(!out.contains("line 79"));
        assert!(out.contains("line 74"));
    }

    fn campaign() -> CampaignView {
        let row = |i, status: &str, m, best| ExperimentRow {
            iteration: i,
            status: status.into(),
            metric: m,
            hypothesis: format!("hypothesis {i}"),
            reason: format!("reason {i}"),
            is_best: best,
        };
        CampaignView {
            name: "Nanochat Lab".into(),
            mode: "training".into(),
            metric_name: "val_bpb".into(),
            direction_lower_is_better: true,
            experiments: vec![
                row(0, "keep", Some(1.2), false),
                row(1, "discard", Some(1.3), false),
                row(2, "crash", None, false),
                row(3, "keep", Some(0.9), true),
                row(4, "running", None, false),
            ],
            notes: vec!["warmup helps".into()],
        }
    }

    #[test]
    fn campaign_view_draws_graph_and_table() {
        let mut s = sample();
        s.campaign = Some(campaign());
        s.view = View::Campaign;
        let out = draw(&s, 130, 36, 0);
        assert!(out.contains("Nanochat Lab"), "{out}");
        assert!(out.contains("val_bpb by iteration"));
        assert!(out.contains("↓ lower is better"));
        assert!(out.contains("best 0.9000"));
        assert!(out.contains("2 keep"));
        assert!(out.contains("1 crash"));
        assert!(out.contains("★0.9000"));
        assert!(out.contains("hypothesis 3"));
        assert!(out.contains("warmup helps"));
        // Axis labels from the shared scale.
        assert!(out.contains("1.3000"));
        // Some braille from the plot.
        assert!(out.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)));
        assert!(out.contains("tab view"));
    }

    #[test]
    fn tiny_and_odd_sizes_never_panic() {
        let mut s = sample();
        s.campaign = Some(campaign());
        for (w, h) in [
            (1, 1),
            (10, 3),
            (23, 7),
            (24, 8),
            (30, 9),
            (40, 12),
            (55, 20),
        ] {
            for view in [View::Agents, View::Campaign] {
                s.view = view;
                s.selected = 1;
                s.show_help = true;
                draw(&s, w, h, 12_345);
                s.show_help = false;
                s.input = Some(crate::InputState {
                    target: Target::Selected,
                    text: "x".repeat(200),
                });
                draw(&s, w, h, 12_345);
                s.input = None;
            }
        }
        let empty = DashboardState::new("t", "");
        let out = draw(&empty, 80, 20, 0);
        assert!(out.contains("no agents"));
        let out = draw(&empty, 12, 3, 0);
        assert!(out.contains("no agents"));
    }

    #[test]
    fn text_helpers_respect_display_width() {
        assert_eq!(fit("hello", 10), "hello");
        assert_eq!(fit("hello world", 6), "hello…");
        assert_eq!(fit("日本語テキスト", 5), "日本…");
        assert_eq!(fit("abc", 0), "");
        assert_eq!(tail("abcdef", 3), "def");
        assert_eq!(
            wrap("the quick brown fox", 9),
            vec!["the quick", "brown fox"]
        );
        assert_eq!(wrap("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
        assert_eq!(wrap("a\nb", 4), vec!["a", "b"]);
        assert_eq!(wrap("\u{1b}[31mred", 10), vec!["[31mred"]);
        assert!(wrap("x", 0).is_empty());
        for line in wrap("日本語のテキストを折り返す", 5) {
            assert!(line.width() <= 5);
        }
        assert_eq!(metric_text(0.9), "0.9000");
        assert_eq!(metric_text(1e-6), "1.000e-6");
    }

    #[test]
    fn beam_perimeter_is_clockwise_and_complete() {
        let cells = perimeter(Rect::new(0, 0, 3, 3));
        assert_eq!(
            cells,
            vec![
                (0, 0),
                (1, 0),
                (2, 0),
                (2, 1),
                (2, 2),
                (1, 2),
                (0, 2),
                (0, 1)
            ]
        );
        assert!(perimeter(Rect::new(0, 0, 0, 3)).is_empty());
    }
}
