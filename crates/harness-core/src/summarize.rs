//! Context summarization for the compaction ladder.
//!
//! Summarizing is the lossiest reversible rung of compaction: it only makes sense once tool
//! results are cleared and old observations are masked. The trait keeps the policy pluggable and
//! [`ModelSummarizer`] provides a real implementation over any [`ModelClient`].
//!
//! Implementations own their spend: a summarizer backed by a model bills through its own client,
//! separate from the agent's usage record.

use crate::agent_loop::{ModelClient, ModelRequest};
use crate::context::{ContextBudget, ContextPlan, ContextSection, SectionKind};
use crate::generation::GenerationRequest;
use crate::model_profile::ModelProfile;
use crate::transcript::Transcript;

/// Compresses a group of sections into a bounded summary.
pub trait Summarizer {
    fn summarize(
        &mut self,
        sections: &[ContextSection],
        budget_tokens: usize,
    ) -> Result<String, String>;
}

/// Summarizer backed by a model client.
pub struct ModelSummarizer<'a> {
    pub client: &'a mut dyn ModelClient,
    pub profile: ModelProfile,
}

impl Summarizer for ModelSummarizer<'_> {
    fn summarize(
        &mut self,
        sections: &[ContextSection],
        budget_tokens: usize,
    ) -> Result<String, String> {
        let material = sections
            .iter()
            .map(|section| section.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let instructions = "Summarize earlier agent work so the agent can keep going. Preserve \
            decisions, file paths, ids, constraints, unresolved bugs, and open questions. Drop \
            redundant tool output. Be terse and factual; never invent results.";
        let task =
            format!("Summarize the following into at most {budget_tokens} tokens.\n\n{material}");
        let context = ContextPlan::assemble(
            vec![ContextSection::new(
                "summarize-task",
                SectionKind::UserRequest,
                task.clone(),
            )],
            ContextBudget::new(self.profile.context_window),
        );
        let request = ModelRequest {
            profile: self.profile.clone(),
            generation: GenerationRequest::autoregressive(),
            system: instructions.into(),
            task,
            transcript: Transcript::new(),
            tools: Vec::new(),
            context,
        };
        let reply = self.client.complete(&request)?;
        if reply.text.trim().is_empty() {
            Err("summarizer returned an empty summary".into())
        } else {
            Ok(reply.text)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_loop::ModelReply;
    use crate::model_profile::generic_autoregressive;

    struct RecordingClient {
        requests: Vec<ModelRequest>,
        reply: String,
    }

    impl ModelClient for RecordingClient {
        fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
            self.requests.push(request.clone());
            Ok(ModelReply::text(self.reply.clone()))
        }
    }

    #[test]
    fn builds_a_bounded_summarization_request() {
        let mut client = RecordingClient {
            requests: Vec::new(),
            reply: "condensed".into(),
        };
        let sections = vec![
            ContextSection::new("a", SectionKind::ToolResult, "first observation"),
            ContextSection::new("b", SectionKind::ToolResult, "second observation"),
        ];
        let summary = {
            let mut summarizer = ModelSummarizer {
                client: &mut client,
                profile: generic_autoregressive(),
            };
            summarizer.summarize(&sections, 128).unwrap()
        };
        assert_eq!(summary, "condensed");
        let request = &client.requests[0];
        assert!(request.task.contains("at most 128 tokens"));
        assert!(request.task.contains("first observation"));
        assert!(request.task.contains("second observation"));
        assert!(request.system.contains("Preserve"));
        assert_eq!(request.context.limit, 128_000);
    }

    #[test]
    fn empty_summary_is_an_error() {
        let mut client = RecordingClient {
            requests: Vec::new(),
            reply: "   ".into(),
        };
        let mut summarizer = ModelSummarizer {
            client: &mut client,
            profile: generic_autoregressive(),
        };
        assert!(summarizer.summarize(&[], 64).is_err());
    }
}
