//! Event-sourced session log.
//!
//! The log is the source of truth for an agent run: every model request/reply, tool call,
//! approval, compaction, and error is an append-only typed event. Context is a derived view, so a
//! session can be replayed, audited, summarized, or resumed without trusting in-memory state.
//!
//! Persistence is JSONL (one event per line), which is crash-tolerant under append and diffable.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cost::{Usage, UsageReport};
use crate::generation::GenerationTrace;
use crate::model::unix_now;
use crate::tools::ApprovalDecision;

/// Why a session ended.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EndReason {
    /// The model produced a final answer with no pending tool calls.
    Completed,
    /// The turn budget was exhausted.
    MaxTurns,
    /// The configured spend cap was reached.
    BudgetExhausted,
    /// The caller stopped the run.
    Interrupted,
    /// A model or tool transport error ended the run.
    Error,
}

/// One entry in the append-only log.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    SessionStarted {
        model: String,
        #[serde(default)]
        workspace: Option<String>,
    },
    /// A new segment was appended to an existing session.
    SessionResumed {
        from_seq: u64,
    },
    UserMessage {
        text: String,
    },
    TurnStarted {
        turn: usize,
    },
    ModelRequest {
        request_id: String,
        context_tokens: usize,
        cacheable_prefix_tokens: usize,
        limit: usize,
    },
    /// A provider request may have generated tokens before the transport
    /// failed. A successful retry cannot account for the first attempt.
    UsageGap {
        request_id: String,
    },
    ModelReply {
        request_id: String,
        text: String,
        /// Visible reasoning returned with this reply, kept so a resumed session can pass it on.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        reasoning: String,
        usage: Usage,
        #[serde(default)]
        trace: Option<GenerationTrace>,
        /// Tool calls proposed in this reply, including rejected calls. Arguments
        /// marked private use the same placeholder in history and replay.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<crate::tools::ToolCall>,
    },
    ToolCall {
        call_id: String,
        tool: String,
        arguments: serde_json::Value,
    },
    ToolResult {
        call_id: String,
        tool: String,
        ok: bool,
        output: String,
        truncated: bool,
    },
    Approval {
        call_id: String,
        #[serde(default)]
        tool: String,
        decision: ApprovalDecision,
    },
    Compaction {
        action: String,
        section_ids: Vec<String>,
        reclaims: usize,
    },
    Error {
        message: String,
    },
    /// The model edited its own context file and the edit was adopted.
    TranscriptEdited {
        items_before: usize,
        items: Vec<crate::transcript::TranscriptItem>,
    },
    /// A verify hook judged the model's finished work.
    Verification {
        passed: bool,
        output: String,
    },
    /// The harness sent the model a message of its own (a finish check, a retry hint). `text`
    /// is what the model saw, so a resumed session replays it.
    Nudge {
        reason: String,
        text: String,
    },
    /// The loop refused to repeat an identical tool call.
    LoopGuard {
        call_id: String,
        tool: String,
        repeats: usize,
    },
    TurnFinished {
        turn: usize,
    },
    SessionFinished {
        reason: EndReason,
        turns: usize,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Event {
    pub seq: u64,
    pub at: u64,
    pub kind: EventKind,
}

impl EventKind {
    pub fn incomplete_usage(&self) -> bool {
        matches!(self, Self::UsageGap { .. })
            || matches!(self, Self::ModelReply { usage, .. } if usage.total() == 0)
    }
}

/// Append-only event log for one agent session.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SessionLog {
    pub events: Vec<Event>,
}

impl SessionLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an event, assigning the next sequence number and a timestamp.
    pub fn record(&mut self, kind: EventKind) {
        let seq = self.events.last().map_or(1, |event| event.seq + 1);
        self.events.push(Event {
            seq,
            at: unix_now(),
            kind,
        });
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// A gap remains a gap even after another request succeeds.
    pub fn incomplete_usage(&self) -> bool {
        self.events
            .iter()
            .any(|event| event.kind.incomplete_usage())
    }

    /// Sum of reported usage. With incomplete usage this is a lower bound.
    pub fn usage_totals(&self) -> Usage {
        self.usage_report().usage
    }

    pub fn usage_report(&self) -> UsageReport {
        let mut report = UsageReport::default();
        for event in &self.events {
            report.incomplete |= event.kind.incomplete_usage();
            if let EventKind::ModelReply { usage, .. } = &event.kind {
                report.usage += *usage;
            }
        }
        report
    }

    pub fn tool_call_count(&self) -> usize {
        self.events
            .iter()
            .filter(|event| matches!(event.kind, EventKind::ToolCall { .. }))
            .count()
    }

    /// Text of the most recent model reply.
    pub fn last_model_text(&self) -> Option<&str> {
        self.events
            .iter()
            .rev()
            .find_map(|event| match &event.kind {
                EventKind::ModelReply { text, .. } => Some(text.as_str()),
                _ => None,
            })
    }

    pub fn to_jsonl(&self) -> Result<String, String> {
        let mut out = String::new();
        for event in &self.events {
            out.push_str(
                &serde_json::to_string(event).map_err(|e| format!("serialize event: {e}"))?,
            );
            out.push('\n');
        }
        Ok(out)
    }

    pub fn from_jsonl(raw: &str) -> Result<Self, String> {
        let mut events = Vec::new();
        for (line_number, line) in raw.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let event = serde_json::from_str(line)
                .map_err(|e| format!("parse session line {}: {e}", line_number + 1))?;
            events.push(event);
        }
        Ok(Self { events })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        fs::write(path, self.to_jsonl()?).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_jsonl(&raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_log() -> SessionLog {
        let mut log = SessionLog::new();
        log.record(EventKind::SessionStarted {
            model: "subq-savant-1.4".into(),
            workspace: Some("/tmp/work".into()),
        });
        log.record(EventKind::UserMessage {
            text: "fix the test".into(),
        });
        log.record(EventKind::ModelReply {
            request_id: "req-1".into(),
            text: "looking".into(),
            usage: Usage {
                input_tokens: 100,
                cache_read_tokens: 900,
                cache_write_tokens: 50,
                output_tokens: 20,
            },
            trace: None,
            tool_calls: Vec::new(),
            reasoning: String::new(),
        });
        log.record(EventKind::ToolCall {
            call_id: "call-1".into(),
            tool: "read_file".into(),
            arguments: serde_json::json!({"path": "a.rs"}),
        });
        log.record(EventKind::Approval {
            call_id: "call-1".into(),
            tool: "read_file".into(),
            decision: ApprovalDecision::Approved,
        });
        log
    }

    #[test]
    fn assigns_monotonic_sequences() {
        let log = sample_log();
        let seqs: Vec<u64> = log.events.iter().map(|event| event.seq).collect();
        assert_eq!(seqs, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn totals_usage_and_counts_tools() {
        let log = sample_log();
        let usage = log.usage_totals();
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.cache_read_tokens, 900);
        assert_eq!(usage.output_tokens, 20);
        assert_eq!(log.tool_call_count(), 1);
        assert_eq!(log.last_model_text(), Some("looking"));
    }

    #[test]
    fn usage_uncertainty_survives_a_metered_reply_and_replay() {
        let mut log = sample_log();
        let reported = log.usage_totals();
        assert!(!log.incomplete_usage());
        log.record(EventKind::UsageGap {
            request_id: "lost".into(),
        });
        let next = sample_log()
            .events
            .into_iter()
            .find(|e| matches!(e.kind, EventKind::ModelReply { .. }))
            .unwrap();
        log.record(next.kind);
        let restored = SessionLog::from_jsonl(&log.to_jsonl().unwrap()).unwrap();
        assert!(restored.incomplete_usage());
        assert!(restored.usage_report().incomplete);
        assert_eq!(restored.usage_totals().total(), 2 * reported.total());
    }

    #[test]
    fn jsonl_round_trips() {
        let log = sample_log();
        let raw = log.to_jsonl().unwrap();
        assert_eq!(raw.lines().count(), log.len());
        assert_eq!(SessionLog::from_jsonl(&raw).unwrap(), log);
    }

    #[test]
    fn jsonl_survives_disk_round_trip() {
        let dir = std::env::temp_dir().join(format!("harness-session-{}", std::process::id()));
        let path = dir.join("session.jsonl");
        let log = sample_log();
        log.save(&path).unwrap();
        assert_eq!(SessionLog::load(&path).unwrap(), log);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reports_line_number_on_bad_jsonl() {
        let valid = serde_json::to_string(&Event {
            seq: 1,
            at: 0,
            kind: EventKind::UserMessage { text: "hi".into() },
        })
        .unwrap();
        let error = SessionLog::from_jsonl(&format!("{valid}\nnot json\n")).unwrap_err();
        assert!(error.contains("line 2"), "{error}");
    }
}
