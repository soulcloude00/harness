//! A small markdown renderer that produces pre-wrapped ratatui lines.
//!
//! Wrapping happens here, not in the widget, so the transcript knows its exact height and can
//! scroll by line. Supported: headings, paragraphs, `-`/`*`/`+` and numbered lists with nesting,
//! block quotes, fenced code (kept verbatim, hard-wrapped), horizontal rules, tables (verbatim),
//! and inline `code`, **bold**, *italic*/_italic_, and [links](url).

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::theme::Theme;

/// Render markdown to lines no wider than `width`.
pub fn render(text: &str, width: usize, theme: &Theme) -> Vec<Line<'static>> {
    let width = width.max(8);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut in_code = false;
    let mut blank_pending = false;
    for raw in text.lines() {
        let trimmed = raw.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            if !in_code {
                if blank_pending && !out.is_empty() {
                    out.push(Line::default());
                }
                blank_pending = false;
                let lang = trimmed.trim_start_matches(['`', '~']).trim();
                if !lang.is_empty() {
                    out.push(Line::from(Span::styled(
                        format!("  {lang}"),
                        Style::default()
                            .fg(theme.dim)
                            .add_modifier(Modifier::ITALIC),
                    )));
                }
            }
            in_code = !in_code;
            continue;
        }
        if in_code {
            let style = Style::default().fg(theme.code);
            for piece in hard_wrap(raw, width.saturating_sub(2)) {
                out.push(Line::from(vec![
                    Span::styled("  ", style),
                    Span::styled(piece, style),
                ]));
            }
            continue;
        }
        if trimmed.is_empty() {
            blank_pending = true;
            continue;
        }
        if blank_pending && !out.is_empty() {
            out.push(Line::default());
        }
        blank_pending = false;
        out.extend(render_line(raw, width, theme));
    }
    out
}

fn render_line(raw: &str, width: usize, theme: &Theme) -> Vec<Line<'static>> {
    let indent = raw.len() - raw.trim_start().len();
    let trimmed = raw.trim_start();

    // Headings.
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
        let mut style = Style::default()
            .fg(theme.heading)
            .add_modifier(Modifier::BOLD);
        if hashes == 1 {
            style = style.add_modifier(Modifier::UNDERLINED);
        }
        let spans = inline(trimmed[hashes..].trim(), style, theme);
        return wrap(spans, width, Vec::new(), Vec::new());
    }
    // Horizontal rule.
    if trimmed.len() >= 3
        && (trimmed.chars().all(|c| c == '-')
            || trimmed.chars().all(|c| c == '*')
            || trimmed.chars().all(|c| c == '_'))
    {
        return vec![Line::from(Span::styled(
            "─".repeat(width.min(60)),
            Style::default().fg(theme.dim),
        ))];
    }
    // Tables stay verbatim; reflowing them destroys alignment.
    if trimmed.starts_with('|') {
        return hard_wrap(raw, width)
            .into_iter()
            .map(|piece| Line::from(Span::styled(piece, Style::default().fg(theme.text))))
            .collect();
    }
    // Block quote.
    if let Some(rest) = trimmed.strip_prefix('>') {
        let style = Style::default()
            .fg(theme.dim)
            .add_modifier(Modifier::ITALIC);
        let bar = vec![Span::styled("▎ ", Style::default().fg(theme.dim))];
        return wrap(inline(rest.trim(), style, theme), width, bar.clone(), bar);
    }
    // Lists.
    let pad = " ".repeat(indent.min(12));
    for marker in ["- ", "* ", "+ "] {
        if let Some(rest) = trimmed.strip_prefix(marker) {
            let (bullet, rest) = match rest.strip_prefix("[ ] ") {
                Some(rest) => ("☐ ", rest),
                None => match rest
                    .strip_prefix("[x] ")
                    .or_else(|| rest.strip_prefix("[X] "))
                {
                    Some(rest) => ("☒ ", rest),
                    None => ("• ", rest),
                },
            };
            let first = vec![
                Span::raw(pad.clone()),
                Span::styled(bullet, Style::default().fg(theme.accent)),
            ];
            let rest_prefix = vec![Span::raw(format!("{pad}  "))];
            return wrap(
                inline(rest, Style::default().fg(theme.text), theme),
                width,
                first,
                rest_prefix,
            );
        }
    }
    let digits = trimmed.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && digits < 4 {
        let after = &trimmed[digits..];
        if let Some(rest) = after
            .strip_prefix(". ")
            .or_else(|| after.strip_prefix(") "))
        {
            let number = format!("{}. ", &trimmed[..digits]);
            let hang = " ".repeat(number.width());
            let first = vec![
                Span::raw(pad.clone()),
                Span::styled(number, Style::default().fg(theme.accent)),
            ];
            return wrap(
                inline(rest, Style::default().fg(theme.text), theme),
                width,
                first,
                vec![Span::raw(format!("{pad}{hang}"))],
            );
        }
    }
    wrap(
        inline(trimmed, Style::default().fg(theme.text), theme),
        width,
        Vec::new(),
        Vec::new(),
    )
}

/// Parse inline markup into styled spans on top of `base`.
pub fn inline(text: &str, base: Style, theme: &Theme) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut bold = false;
    let mut italic = false;
    let mut i = 0;
    let style_now = |bold: bool, italic: bool| {
        let mut style = base;
        if bold {
            style = style.add_modifier(Modifier::BOLD);
        }
        if italic {
            style = style.add_modifier(Modifier::ITALIC);
        }
        style
    };
    let flush = |buf: &mut String, spans: &mut Vec<Span<'static>>, style: Style| {
        if !buf.is_empty() {
            spans.push(Span::styled(std::mem::take(buf), style));
        }
    };
    while i < chars.len() {
        let c = chars[i];
        match c {
            '`' => {
                if let Some(end) = chars[i + 1..].iter().position(|&ch| ch == '`') {
                    flush(&mut buf, &mut spans, style_now(bold, italic));
                    let code: String = chars[i + 1..i + 1 + end].iter().collect();
                    spans.push(Span::styled(code, Style::default().fg(theme.code)));
                    i += end + 2;
                    continue;
                }
                buf.push(c);
            }
            '*' | '_' if chars.get(i + 1) == Some(&c) => {
                flush(&mut buf, &mut spans, style_now(bold, italic));
                bold = !bold;
                i += 2;
                continue;
            }
            '*' | '_' => {
                // Treat as emphasis only at a word boundary, so snake_case and 2*3 survive.
                let prev = i.checked_sub(1).map(|p| chars[p]);
                let next = chars.get(i + 1).copied();
                let opens = !italic
                    && prev.is_none_or(|p| !p.is_alphanumeric())
                    && next.is_some_and(|n| !n.is_whitespace());
                let closes = italic
                    && prev.is_some_and(|p| !p.is_whitespace())
                    && next.is_none_or(|n| !n.is_alphanumeric());
                if opens || closes {
                    flush(&mut buf, &mut spans, style_now(bold, italic));
                    italic = !italic;
                } else {
                    buf.push(c);
                }
            }
            '[' => {
                // [label](url)
                let close = chars[i + 1..].iter().position(|&ch| ch == ']');
                if let Some(close) = close {
                    let after = i + 1 + close + 1;
                    if chars.get(after) == Some(&'(')
                        && let Some(end) = chars[after + 1..].iter().position(|&ch| ch == ')')
                    {
                        flush(&mut buf, &mut spans, style_now(bold, italic));
                        let label: String = chars[i + 1..i + 1 + close].iter().collect();
                        spans.push(Span::styled(
                            label,
                            style_now(bold, italic)
                                .fg(theme.link)
                                .add_modifier(Modifier::UNDERLINED),
                        ));
                        i = after + end + 2;
                        continue;
                    }
                }
                buf.push(c);
            }
            _ => buf.push(c),
        }
        i += 1;
    }
    flush(&mut buf, &mut spans, style_now(bold, italic));
    spans
}

/// Greedy word wrap of styled spans. `first` prefixes the first line, `rest` the others.
pub fn wrap(
    spans: Vec<Span<'static>>,
    width: usize,
    first: Vec<Span<'static>>,
    rest: Vec<Span<'static>>,
) -> Vec<Line<'static>> {
    let prefix_width = |prefix: &[Span]| prefix.iter().map(|s| s.content.width()).sum::<usize>();
    // Split into (text, style) tokens, keeping whitespace runs as their own tokens.
    let mut tokens: Vec<(String, Style)> = Vec::new();
    for span in spans {
        let mut current = String::new();
        let mut in_space = None;
        for ch in span.content.chars() {
            let space = ch == ' ';
            if in_space.is_some_and(|was| was != space) {
                tokens.push((std::mem::take(&mut current), span.style));
            }
            in_space = Some(space);
            current.push(ch);
        }
        if !current.is_empty() {
            tokens.push((current, span.style));
        }
    }

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut line: Vec<Span<'static>> = first.clone();
    let mut room = width.saturating_sub(prefix_width(&first)).max(1);
    let mut used = 0usize;
    let new_line = |lines: &mut Vec<Line<'static>>, line: &mut Vec<Span<'static>>| {
        // Drop trailing whitespace on a wrapped line.
        while line
            .last()
            .is_some_and(|span| span.content.trim().is_empty())
            && line.len() > rest.len()
        {
            line.pop();
        }
        lines.push(Line::from(std::mem::replace(line, rest.clone())));
    };
    for (text, style) in tokens {
        let token_width = text.width();
        let is_space = text.trim().is_empty();
        if used + token_width <= room {
            if !(is_space && used == 0 && !lines.is_empty()) {
                line.push(Span::styled(text, style));
                used += token_width;
            }
            continue;
        }
        if is_space {
            new_line(&mut lines, &mut line);
            room = width.saturating_sub(prefix_width(&rest)).max(1);
            used = 0;
            continue;
        }
        if used > 0 {
            new_line(&mut lines, &mut line);
            room = width.saturating_sub(prefix_width(&rest)).max(1);
            used = 0;
        }
        // A word longer than a whole line is split by display width.
        let mut piece = String::new();
        let mut piece_width = 0;
        for ch in text.chars() {
            let w = ch.width().unwrap_or(0);
            if piece_width + w > room {
                line.push(Span::styled(std::mem::take(&mut piece), style));
                new_line(&mut lines, &mut line);
                room = width.saturating_sub(prefix_width(&rest)).max(1);
                piece_width = 0;
            }
            piece.push(ch);
            piece_width += w;
        }
        if !piece.is_empty() {
            line.push(Span::styled(piece, style));
            used = piece_width;
        }
    }
    if line.len() > rest.len() || lines.is_empty() || used > 0 {
        lines.push(Line::from(line));
    }
    lines
}

/// Split one line into pieces of at most `width` display columns.
pub fn hard_wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let text = text.replace('\t', "    ");
    let mut out = Vec::new();
    let mut piece = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let w = ch.width().unwrap_or(0);
        if used + w > width {
            out.push(std::mem::take(&mut piece));
            used = 0;
        }
        piece.push(ch);
        used += w;
    }
    out.push(piece);
    out
}

/// Plain text of a line, for tests and copy.
#[cfg(test)]
pub fn plain(line: &Line) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

/// The display width of a line.
#[cfg(test)]
pub fn line_width(line: &Line) -> usize {
    line.spans.iter().map(|span| span.content.width()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(plain).collect()
    }

    #[test]
    fn wraps_words_within_width() {
        let theme = Theme::default();
        let lines = render("the quick brown fox jumps over the lazy dog", 15, &theme);
        for line in &lines {
            assert!(line_width(line) <= 15, "{:?}", plain(line));
        }
        assert_eq!(
            text(&lines),
            vec!["the quick brown", "fox jumps over", "the lazy dog"]
        );
    }

    #[test]
    fn renders_lists_with_hanging_indent() {
        let theme = Theme::default();
        let lines = render(
            "- alpha beta gamma delta\n2. one two three four",
            14,
            &theme,
        );
        assert_eq!(
            text(&lines),
            vec![
                "• alpha beta",
                "  gamma delta",
                "2. one two",
                "   three four"
            ]
        );
    }

    #[test]
    fn keeps_code_blocks_verbatim_and_styles_inline_markup() {
        let theme = Theme::default();
        let lines = render(
            "Use `cargo test` and **really** *mean* it.\n\n```rust\nfn  main() {}\n```",
            60,
            &theme,
        );
        let plain_lines = text(&lines);
        assert_eq!(plain_lines[0], "Use cargo test and really mean it.");
        assert_eq!(plain_lines[1], "");
        assert_eq!(plain_lines[2], "  rust");
        assert_eq!(plain_lines[3], "  fn  main() {}");
        let bold = lines[0]
            .spans
            .iter()
            .find(|span| span.content == "really")
            .unwrap_or_else(|| panic!("{:?}", lines[0].spans));
        assert!(bold.style.add_modifier.contains(Modifier::BOLD));
        let code = lines[0]
            .spans
            .iter()
            .find(|span| span.content == "cargo")
            .unwrap();
        assert_eq!(code.style.fg, Some(theme.code));
    }

    #[test]
    fn leaves_snake_case_alone_and_renders_links() {
        let theme = Theme::default();
        let lines = render("call my_func_name or see [docs](https://x.y)", 80, &theme);
        assert_eq!(text(&lines), vec!["call my_func_name or see docs"]);
    }

    #[test]
    fn splits_overlong_words() {
        let theme = Theme::default();
        let lines = render(&"x".repeat(25), 10, &theme);
        assert_eq!(
            text(&lines),
            vec!["x".repeat(10), "x".repeat(10), "x".repeat(5)]
        );
    }

    #[test]
    fn headings_and_rules() {
        let theme = Theme::default();
        let lines = render("# Title\n---\n> quoted", 30, &theme);
        assert_eq!(plain(&lines[0]), "Title");
        assert!(plain(&lines[1]).starts_with("───"));
        assert_eq!(plain(&lines[2]), "▎ quoted");
    }
}
