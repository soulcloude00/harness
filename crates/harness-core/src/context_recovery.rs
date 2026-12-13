//! A server can enforce a smaller window than the model profile, especially
//! for a locally hosted model. Recover only from an explicit size rejection.
use std::sync::LazyLock;

use regex::Regex;

use crate::context::{estimate_tokens, truncate_middle};
use crate::transcript::{Transcript, TranscriptItem};

#[derive(Debug, PartialEq)]
pub(crate) struct Overflow {
    pub window: Option<usize>,
}

pub(crate) fn overflow(message: &str) -> Option<Overflow> {
    // Provider messages can be wrapped in curl diagnostics. Do not treat
    // rate limits (tokens per minute), billing, or arbitrary 400s as context.
    let lower = message.to_ascii_lowercase();
    if ![
        "exceed_context_size_error",
        "exceeds the available context size",
        "context_length_exceeded",
        "maximum context length",
        "prompt is too long",
        "prompt is too large",
        "exceeds the maximum number of tokens allowed",
        "exceeds the maximum input tokens",
        "exceeds the context window",
        "input token count exceeds the maximum",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
    {
        return None;
    }
    static LIMIT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
        r#"(?:"n_ctx"\s*:\s*|available context size \(|maximum context length (?:is |of )|tokens\s*>\s*|maximum number of tokens allowed \(|maximum input tokens [(:]?\s*)(\d[\d,]*)"#
    ).unwrap()
    });
    let window = LIMIT
        .captures(&lower)
        .and_then(|cap| cap[1].replace(',', "").parse::<usize>().ok())
        .filter(|n| *n > 0);
    Some(Overflow { window })
}

/// Before discarding the middle of long command output, fold adjacent verbose
/// log records with the same text and changing counters. Never fold ordinary
/// data, warnings or errors. The original output goes to the spill file first.
pub(crate) fn fold_progress(output: &str) -> String {
    use std::borrow::Cow;

    fn pattern(line: &str) -> Option<Cow<'_, str>> {
        // Test runners sometimes print a progress dot without a newline.
        let text = line.trim_start_matches('.');
        let level = text
            .trim_start_matches('[')
            .split([':', ']', ' ', '\t'])
            .next()?;
        if !matches!(level, "INFO" | "DEBUG" | "TRACE") {
            return None;
        }
        static COUNTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9]+").unwrap());
        Some(COUNTER.replace_all(text, "#"))
    }

    let mut lines = output.split_inclusive('\n').peekable();
    let mut folded = String::new();
    while let Some(first) = lines.next() {
        folded.push_str(first);
        let Some(key) = pattern(first) else { continue };
        let start = folded.len();
        let mut count = 0;
        let mut last = "";
        while let Some(next) = lines.next_if(|line| pattern(line).as_ref() == Some(&key)) {
            last = next;
            count += 1;
            if count < 8 {
                folded.push_str(last);
            }
        }
        if count >= 8 {
            folded.truncate(start);
            folded.push_str(&format!("[{} similar log lines omitted]\n", count - 1));
            folded.push_str(last);
        }
    }
    folded
}

/// Prompts are sent from the structured transcript. Deduplicating only a
/// planning copy would leave large repeated file reads on the wire. Keep the
/// newest complete result, and never merge two clipped or failed reads.
pub(crate) fn deduplicate_reads(transcript: &mut Transcript) -> (Vec<String>, usize) {
    let mut seen = std::collections::HashSet::new();
    let mut duplicates = Vec::new();
    for (i, item) in transcript.items.iter().enumerate().rev() {
        if let TranscriptItem::ToolResult {
            tool,
            ok: true,
            truncated: false,
            output,
            ..
        } = item
            && matches!(tool.as_str(), "read_file" | "grep" | "list_dir" | "glob")
            && output.len() >= 2048
            && !seen.insert((tool, output))
        {
            duplicates.push(i);
        }
    }
    let mut changed = Vec::new();
    let mut reclaimed = 0;
    for i in duplicates {
        if let TranscriptItem::ToolResult {
            tool,
            output,
            truncated,
            ..
        } = &mut transcript.items[i]
        {
            let size = estimate_tokens(output);
            *output = format!("[Identical content appears in a later {tool} result.]");
            *truncated = true;
            changed.push(format!("tx-{i}"));
            reclaimed += size.saturating_sub(estimate_tokens(output));
        }
    }
    (changed, reclaimed)
}

/// Retain the beginnings and ends of observations, cutting the oldest first.
/// Preserve the original user messages and every tool call/result pair. The
/// session already contains the full original result and the call id.
pub(crate) fn shorten(transcript: &mut Transcript, mut needed: usize) -> (Vec<String>, usize) {
    let mut changed = Vec::new();
    let mut reclaimed = 0;
    for (i, item) in transcript.items.iter_mut().enumerate() {
        if needed == 0 {
            break;
        }
        let TranscriptItem::ToolResult {
            output, truncated, ..
        } = item
        else {
            continue;
        };
        let size = estimate_tokens(output);
        let keep = size.saturating_sub(needed).max(96);
        if keep >= size {
            continue;
        }
        *output = truncate_middle(output, keep);
        *truncated = true;
        let saved = size.saturating_sub(estimate_tokens(output));
        needed = needed.saturating_sub(saved);
        reclaimed += saved;
        changed.push(format!("tx-{i}"));
    }
    (changed, reclaimed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_large_reads_keep_all_ids_and_the_newest_full_observation() {
        let text = "data".repeat(1024);
        let mut transcript = Transcript::default();
        for (call_id, tool, ok, truncated, output) in [
            ("first", "read_file", true, false, text.clone()),
            ("failed", "read_file", false, false, text.clone()),
            ("part", "read_file", true, true, text.clone()),
            ("exec", "shell", true, false, text.clone()),
            ("changed", "read_file", true, false, format!("{text}!")),
            ("second", "read_file", true, false, text.clone()),
        ] {
            transcript.push(TranscriptItem::ToolResult {
                call_id: call_id.into(),
                tool: tool.into(),
                ok,
                truncated,
                output,
            });
        }
        let before = transcript.items.clone();
        let (changed, saved) = deduplicate_reads(&mut transcript);
        assert_eq!(changed, vec!["tx-0"]);
        assert!(saved > 900);
        assert_eq!(&transcript.items[1..], &before[1..]);
        assert!(
            matches!(&transcript.items[0],TranscriptItem::ToolResult{call_id,truncated:true,..} if call_id=="first")
        );
        assert_eq!(deduplicate_reads(&mut transcript).1, 0);
    }

    #[test]
    fn folding_keeps_failures_in_the_middle_of_numbered_progress_logs() {
        let progress = (0..100)
            .map(|i| {
                format!(
                    "{}INFO:job:sent {i} records\n",
                    if i % 5 == 0 { "." } else { "" }
                )
            })
            .collect::<String>();
        let failure = "WARNING:job:retry\nFAIL: test_upload\nAssertionError: 1 != 2\n";
        let source = format!("exit: 1\n{progress}{failure}{progress}FAILED");
        let result = fold_progress(&source);
        assert!(result.starts_with("exit: 1\n.INFO:job:sent 0 records\n"));
        assert!(result.ends_with("INFO:job:sent 99 records\nFAILED"));
        assert_eq!(result.matches("[98 similar log lines omitted]").count(), 2);
        assert!(result.contains(failure));
        assert!(estimate_tokens(&result) < 80);
    }

    #[test]
    fn folding_preserves_data_and_changes_in_diagnostics() {
        for line in [
            "WARN upload 3",
            "ERROR: upload 2",
            "1,2,3",
            "info.py:29",
            "let INFO = 7;",
        ] {
            let output = format!("{}\n終わり", format!("{line}\n").repeat(100));
            assert_eq!(fold_progress(&output), output);
        }
        let short = "[DEBUG] sending 30 bytes\n".repeat(8);
        let mixed = format!("{short}TRACE:received 1 byte\n{short}INFO:sent");
        assert_eq!(fold_progress(&mixed), mixed);
    }

    #[test]
    fn recognizes_provider_limits_without_guessing_from_the_prompt_count() {
        for message in [
            r#"curl: (22) HTTP 400 {"error":{"type":"exceed_context_size_error","n_prompt_tokens":18144,"n_ctx":16384}}"#,
            "request (18144 tokens) exceeds the available context size (16384 tokens)",
            "This model's maximum context length is 16,384 tokens. You requested 18144 tokens",
            "prompt is too long: 18144 tokens > 16384 maximum",
            "The input token count (18144) exceeds the maximum number of tokens allowed (16384).",
        ] {
            assert_eq!(
                overflow(message),
                Some(Overflow {
                    window: Some(16384)
                }),
                "{message}"
            );
        }
        assert_eq!(
            overflow("context_length_exceeded"),
            Some(Overflow { window: None })
        );
        for message in [
            "429 tokens per minute limit of 16384",
            "400 invalid tool result",
            "image too large",
            "max_tokens must be at most 4096",
        ] {
            assert_eq!(overflow(message), None);
        }
    }
}
