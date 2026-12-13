//! Typed conversation transcript.
//!
//! The transcript is the semantic conversation state: user turns, assistant turns (with
//! structured tool calls), tool results, policy rejections, and compaction summaries. It is what
//! provider adapters translate into native chat roles, and what session replay reconstructs.
//!
//! [`Transcript::to_sections`] renders the same items into the text sections the context planner
//! budgets and orders, so a text-only client and a role-aware adapter see the same conversation.

use serde::{Deserialize, Serialize};

use crate::context::{ContextSection, SectionKind};
use crate::session::{EventKind, SessionLog};
use crate::tools::ToolCall;

/// One semantic turn.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TranscriptItem {
    User {
        text: String,
    },
    Assistant {
        text: String,
        #[serde(default)]
        tool_calls: Vec<ToolCall>,
        /// The model's visible reasoning for this turn, when the provider returns it. Sent back
        /// within the current task so a reasoning model continues its line of thought across
        /// tool calls instead of re-deriving it.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        reasoning: String,
    },
    ToolResult {
        call_id: String,
        tool: String,
        ok: bool,
        output: String,
        #[serde(default)]
        truncated: bool,
    },
    PolicyRejection {
        tool: String,
        reason: String,
    },
    /// A distilled replacement for earlier items.
    Summary {
        text: String,
        #[serde(default)]
        replaces: Vec<String>,
    },
}

/// A transient visual observation. Only the current request may contain it.
/// Never write pixels to transcripts, context files, session events or debug output.
#[derive(Clone, PartialEq, Eq)]
pub struct ToolImage {
    pub media_type: &'static str,
    pub base64: std::sync::Arc<str>,
    /// Trusted action feedback kept next to this image, never screen text.
    pub caption: &'static str,
    /// Require a readback with no tool calls for this observation.
    pub review_only: bool,
}

impl ToolImage {
    pub(crate) fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type, self.base64)
    }
}

impl std::fmt::Debug for ToolImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolImage")
            .field("media_type", &self.media_type)
            .field("encoded_bytes", &self.base64.len())
            .finish()
    }
}

/// Ordered conversation items. Every item renders to exactly one context section.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Transcript {
    pub items: Vec<TranscriptItem>,
    #[serde(skip)]
    pub image: Option<ToolImage>,
}

impl Transcript {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, item: TranscriptItem) {
        self.items.push(item);
    }

    /// The model should see one next step. A restart supersedes the earlier
    /// continuation prompt when the reply between them was an exact repeat.
    pub(crate) fn push_nudge(&mut self, reason: &str, text: &str) {
        if reason == "repeated_cutoff"
            && matches!(self.items.last(), Some(TranscriptItem::User { text }) if text == crate::agent_loop::TRUNCATED_NUDGE)
        {
            self.items.pop();
        }
        self.push(TranscriptItem::User { text: text.into() });
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Text of the most recent non-empty assistant message.
    pub fn last_assistant_text(&self) -> Option<&str> {
        self.items.iter().rev().find_map(|item| match item {
            TranscriptItem::Assistant { text, .. } if !text.is_empty() => Some(text.as_str()),
            _ => None,
        })
    }

    /// Render to context sections. Ids are `{prefix}-{index}` so a section can be mapped back to
    /// its item (the compaction step relies on this).
    pub fn to_sections(&self, prefix: &str) -> Vec<ContextSection> {
        let mut sections = Vec::with_capacity(self.items.len());
        for (index, item) in self.items.iter().enumerate() {
            let id = format!("{prefix}-{index}");
            match item {
                TranscriptItem::User { text } => {
                    sections.push(ContextSection::new(
                        id,
                        SectionKind::UserRequest,
                        text.clone(),
                    ));
                }
                TranscriptItem::Assistant {
                    text, tool_calls, ..
                } => {
                    let mut body = text.clone();
                    for call in tool_calls {
                        if !body.is_empty() {
                            body.push('\n');
                        }
                        body.push_str(&format!(
                            "Tool call `{}` arguments: {}",
                            call.name, call.arguments
                        ));
                    }
                    if !body.is_empty() {
                        sections.push(ContextSection::new(id, SectionKind::History, body));
                    }
                }
                TranscriptItem::ToolResult {
                    tool, ok, output, ..
                } => {
                    sections.push(ContextSection::new(
                        id,
                        SectionKind::ToolResult,
                        format!(
                            "Tool `{tool}` ({}):\n{output}",
                            if *ok { "ok" } else { "error" }
                        ),
                    ));
                }
                TranscriptItem::PolicyRejection { tool, reason } => {
                    sections.push(ContextSection::new(
                        id,
                        SectionKind::ToolResult,
                        format!("Tool `{tool}` was rejected by policy: {reason}"),
                    ));
                }
                TranscriptItem::Summary { text, .. } => {
                    sections.push(ContextSection::new(id, SectionKind::Memory, text.clone()));
                }
            }
        }
        sections
    }

    /// Rebuild the conversation from a session log.
    ///
    /// User messages, assistant turns, and tool results are replayed in order; tool-call events
    /// are attached to the assistant turn that produced them. Compaction summaries are not
    /// recoverable from the log, so masked content is reconstructed from the original events.
    pub fn from_session(session: &SessionLog) -> Self {
        // Calls whose outcome is logged as a tool result; for those, a rejection is replayed from
        // the result (which carries the call id), not as a free-standing policy note.
        let answered: std::collections::BTreeSet<&str> = session
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::ToolResult { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect();
        let mut transcript = Self::new();
        for event in &session.events {
            match &event.kind {
                EventKind::UserMessage { text } => {
                    transcript.push(TranscriptItem::User { text: text.clone() });
                }
                EventKind::ModelReply {
                    text,
                    tool_calls,
                    reasoning,
                    ..
                } => {
                    if !text.is_empty() || !tool_calls.is_empty() {
                        transcript.push(TranscriptItem::Assistant {
                            text: text.clone(),
                            tool_calls: tool_calls.clone(),
                            reasoning: reasoning.clone(),
                        });
                    }
                }
                EventKind::ToolCall {
                    call_id,
                    tool,
                    arguments,
                } => {
                    // Newer logs carry the calls on the reply itself; older logs only have these.
                    if transcript.has_tool_call(call_id) {
                        continue;
                    }
                    let call = ToolCall {
                        id: call_id.clone(),
                        name: tool.clone(),
                        arguments: arguments.clone(),
                    };
                    match transcript.items.last_mut() {
                        Some(TranscriptItem::Assistant { tool_calls, .. }) => {
                            tool_calls.push(call);
                        }
                        _ => transcript.push(TranscriptItem::Assistant {
                            text: String::new(),
                            tool_calls: vec![call],
                            reasoning: String::new(),
                        }),
                    }
                }
                EventKind::ToolResult {
                    call_id,
                    tool,
                    ok,
                    output,
                    truncated,
                } => {
                    transcript.push(TranscriptItem::ToolResult {
                        call_id: call_id.clone(),
                        tool: tool.clone(),
                        ok: *ok,
                        output: output.clone(),
                        truncated: *truncated,
                    });
                }
                EventKind::TranscriptEdited { items, .. } => {
                    transcript.items = items.clone();
                }
                EventKind::Verification {
                    passed: false,
                    output,
                } => {
                    transcript.push(TranscriptItem::User {
                        text: crate::agent_loop::verification_feedback(output),
                    });
                }
                EventKind::Nudge { reason, text } => transcript.push_nudge(reason, text),
                EventKind::Approval {
                    call_id,
                    tool,
                    decision: crate::tools::ApprovalDecision::Rejected,
                } if !answered.contains(call_id.as_str()) => {
                    transcript.push(TranscriptItem::PolicyRejection {
                        tool: tool.clone(),
                        reason: "rejected by policy".into(),
                    });
                }
                _ => {}
            }
        }
        transcript
    }

    fn has_tool_call(&self, call_id: &str) -> bool {
        self.items.iter().any(|item| match item {
            TranscriptItem::Assistant { tool_calls, .. } => {
                tool_calls.iter().any(|call| call.id == call_id)
            }
            _ => false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::SessionLog;
    use crate::tools::ApprovalDecision;

    fn session() -> SessionLog {
        let mut log = SessionLog::new();
        log.record(EventKind::SessionStarted {
            model: "m".into(),
            workspace: None,
        });
        log.record(EventKind::UserMessage {
            text: "do the task".into(),
        });
        log.record(EventKind::ModelReply {
            request_id: "r1".into(),
            text: "I will read it".into(),
            usage: crate::cost::Usage::default(),
            trace: None,
            tool_calls: Vec::new(),
            reasoning: String::new(),
        });
        log.record(EventKind::ToolCall {
            call_id: "c1".into(),
            tool: "read_file".into(),
            arguments: serde_json::json!({"path": "a.rs"}),
        });
        log.record(EventKind::Approval {
            call_id: "c1".into(),
            tool: "read_file".into(),
            decision: ApprovalDecision::Approved,
        });
        log.record(EventKind::ToolResult {
            call_id: "c1".into(),
            tool: "read_file".into(),
            ok: true,
            output: "contents".into(),
            truncated: false,
        });
        log.record(EventKind::ModelReply {
            request_id: "r2".into(),
            text: "done".into(),
            usage: crate::cost::Usage::default(),
            trace: None,
            tool_calls: Vec::new(),
            reasoning: String::new(),
        });
        log
    }

    #[test]
    fn replays_session_into_typed_items() {
        let transcript = Transcript::from_session(&session());
        assert_eq!(transcript.len(), 4);
        assert!(
            matches!(&transcript.items[0], TranscriptItem::User { text } if text == "do the task")
        );
        assert!(matches!(
            &transcript.items[1],
            TranscriptItem::Assistant {
                text, tool_calls, ..
            }
                if text == "I will read it" && tool_calls.len() == 1
        ));
        assert!(matches!(
            &transcript.items[2],
            TranscriptItem::ToolResult { output, .. } if output == "contents"
        ));
        assert_eq!(transcript.last_assistant_text(), Some("done"));
    }

    #[test]
    fn renders_one_section_per_item() {
        let transcript = Transcript::from_session(&session());
        let sections = transcript.to_sections("tx");
        assert_eq!(sections.len(), transcript.len());
        assert_eq!(sections[0].id, "tx-0");
        assert_eq!(sections[0].kind, SectionKind::UserRequest);
        assert_eq!(sections[1].kind, SectionKind::History);
        assert!(sections[1].content.contains("read_file"));
        assert_eq!(sections[2].kind, SectionKind::ToolResult);
        assert_eq!(sections[3].kind, SectionKind::History);
    }

    #[test]
    fn records_policy_rejections() {
        let mut log = SessionLog::new();
        log.record(EventKind::Approval {
            call_id: "c1".into(),
            tool: "write_file".into(),
            decision: ApprovalDecision::Rejected,
        });
        let transcript = Transcript::from_session(&log);
        assert!(matches!(
            &transcript.items[0],
            TranscriptItem::PolicyRejection { tool, .. } if tool == "write_file"
        ));
    }

    #[test]
    fn replays_rejected_calls_as_answered_tool_results() {
        let call = ToolCall {
            id: "c9".into(),
            name: "shell".into(),
            arguments: serde_json::json!({"command": "rm -rf /"}),
        };
        let mut log = SessionLog::new();
        log.record(EventKind::ModelReply {
            request_id: "r1".into(),
            text: String::new(),
            usage: crate::cost::Usage::default(),
            trace: None,
            tool_calls: vec![call],
            reasoning: String::new(),
        });
        log.record(EventKind::Approval {
            call_id: "c9".into(),
            tool: "shell".into(),
            decision: ApprovalDecision::Rejected,
        });
        log.record(EventKind::ToolResult {
            call_id: "c9".into(),
            tool: "shell".into(),
            ok: false,
            output: "rejected by policy".into(),
            truncated: false,
        });
        let transcript = Transcript::from_session(&log);
        // Every proposed call is answered by a result carrying its id, which is what
        // OpenAI/Anthropic require of the next request.
        assert_eq!(transcript.len(), 2);
        assert!(matches!(
            &transcript.items[0],
            TranscriptItem::Assistant { tool_calls, .. } if tool_calls[0].id == "c9"
        ));
        assert!(matches!(
            &transcript.items[1],
            TranscriptItem::ToolResult { call_id, ok: false, .. } if call_id == "c9"
        ));
    }

    #[test]
    fn serializes() {
        let transcript = Transcript::from_session(&session());
        let json = serde_json::to_string(&transcript).unwrap();
        assert_eq!(
            serde_json::from_str::<Transcript>(&json).unwrap(),
            transcript
        );
    }
}
