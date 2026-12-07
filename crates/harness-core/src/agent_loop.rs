//! The agent loop: the thin control layer that ties context planning, generation, tools, session
//! logging, and cost accounting together.
//!
//! Design stance, from the harness research: a single interleaved ReAct-style loop is the
//! defensible default; subagents are for context isolation, not for coupling decisions. The loop
//! here is deliberately small and model-agnostic. Everything model-specific lives in
//! [`crate::model_profile`] and [`crate::generation`]; everything durable lives in
//! [`crate::session`].

use crate::context::{
    CompactionAction, CompactionPlan, ContextBudget, ContextPlan, ContextSection, SectionKind,
    estimate_tokens, plan_compaction, truncate_middle,
};
use crate::cost::{CostBreakdown, Usage};
use crate::generation::{GenerationRequest, GenerationTrace};
use crate::model::new_id;
use crate::model_profile::ModelProfile;
use crate::session::{EndReason, EventKind, SessionLog};
use crate::summarize::Summarizer;
use crate::tools::{
    ApprovalDecision, Approver, Permission, ToolCall, ToolExecutor, ToolRegistry, ToolSpec,
};
use crate::transcript::{Transcript, TranscriptItem};

/// One model call, fully assembled.
#[derive(Clone, Debug)]
pub struct ModelRequest {
    pub profile: ModelProfile,
    pub generation: GenerationRequest,
    /// System instructions. Also present in `context`.
    pub system: String,
    /// The live objective. Also present in `context`.
    pub task: String,
    /// Typed conversation for role-aware adapters.
    pub transcript: Transcript,
    /// Tool specs the model may call.
    pub tools: Vec<ToolSpec>,
    /// Budgeted, cache-ordered prompt view for text-only clients.
    pub context: ContextPlan,
}

impl ModelRequest {
    pub fn prompt(&self) -> String {
        self.context.render()
    }
}

/// One model answer.
#[derive(Clone, Debug, Default)]
pub struct ModelReply {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
    pub trace: Option<GenerationTrace>,
}

/// Incremental output from a streaming model call.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    TextDelta(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: String,
    },
    Usage(Usage),
    Done,
}

impl ModelReply {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    pub fn with_tool_call(mut self, call: ToolCall) -> Self {
        self.tool_calls.push(call);
        self
    }

    pub fn with_usage(mut self, usage: Usage) -> Self {
        self.usage = usage;
        self
    }
}

/// A model backend. Implementations adapt one provider or a local runtime.
pub trait ModelClient {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String>;

    /// Streaming variant. The default implementation delegates and emits the final text once.
    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let reply = self.complete(request)?;
        if !reply.text.is_empty() {
            on_event(&StreamEvent::TextDelta(reply.text.clone()));
        }
        Ok(reply)
    }
}

/// Loop limits and context policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopConfig {
    pub max_turns: usize,
    /// Tokens reserved for the reply, including always-on reasoning.
    pub reserve_output: usize,
    /// Slack for template overhead and estimate error.
    pub safety_margin: usize,
    /// Compact when the assembled prompt exceeds this fraction of the input limit.
    pub compact_at: f64,
    /// Target size after compaction, as a fraction of the input limit.
    pub compact_to: f64,
    /// Optional spend cap in the profile's pricing currency. Enforced only when the profile has
    /// pricing; the run stops before dispatching tools from the reply that crossed it.
    pub max_cost: Option<f64>,
    /// Bounded retries for a model-call error. Retries are logged, never silent.
    pub max_retries: usize,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            max_turns: 32,
            reserve_output: 8_192,
            safety_margin: 1_024,
            compact_at: 0.8,
            compact_to: 0.5,
            max_cost: None,
            max_retries: 2,
        }
    }
}

/// Result of one run, including the replayable session.
#[derive(Clone, Debug)]
pub struct AgentRun {
    pub session: SessionLog,
    pub final_text: String,
    pub turns: usize,
    pub end: EndReason,
    pub usage: Usage,
    /// Priced cost of `usage`, when the profile has pricing.
    pub cost: Option<CostBreakdown>,
}

/// A configured loop. Borrows the tool registry and the three pluggable behaviours.
pub struct Agent<'a> {
    pub profile: ModelProfile,
    pub config: LoopConfig,
    pub generation: GenerationRequest,
    pub tools: &'a ToolRegistry,
    pub model: &'a mut dyn ModelClient,
    pub executor: &'a mut dyn ToolExecutor,
    pub approver: &'a mut dyn Approver,
    /// Optional model-backed summarizer for the compaction ladder.
    pub summarizer: Option<&'a mut dyn Summarizer>,
    /// Optional live sink for streamed deltas. A retry after a mid-stream failure may re-emit a
    /// prefix, so sinks should be display-only and not authoritative state.
    pub stream_sink: Option<&'a mut dyn FnMut(&StreamEvent)>,
}

impl<'a> Agent<'a> {
    pub fn new(
        profile: ModelProfile,
        config: LoopConfig,
        tools: &'a ToolRegistry,
        model: &'a mut dyn ModelClient,
        executor: &'a mut dyn ToolExecutor,
        approver: &'a mut dyn Approver,
    ) -> Self {
        Self {
            profile,
            config,
            generation: GenerationRequest::autoregressive(),
            tools,
            model,
            executor,
            approver,
            summarizer: None,
            stream_sink: None,
        }
    }

    pub fn with_generation(mut self, generation: GenerationRequest) -> Self {
        self.generation = generation;
        self
    }

    pub fn with_summarizer(mut self, summarizer: &'a mut dyn Summarizer) -> Self {
        self.summarizer = Some(summarizer);
        self
    }

    pub fn with_stream_sink(mut self, sink: &'a mut dyn FnMut(&StreamEvent)) -> Self {
        self.stream_sink = Some(sink);
        self
    }

    /// Run one task to completion, turn limit, or error. Failures are recorded in the session
    /// rather than returned as `Err`, so every run is replayable.
    pub fn run(&mut self, task: &str, system: &str) -> AgentRun {
        self.run_session(SessionLog::new(), task, system)
    }

    /// Continue from a persisted session: history is replayed from the event log, cumulative
    /// usage and spend are carried over, and turn numbering continues where it stopped.
    ///
    /// Replay is exact for model replies and tool results. Content removed by an earlier
    /// compaction is reconstructed from the log rather than from the masked view, so the
    /// context planner may re-evict it.
    pub fn resume(&mut self, session: SessionLog, task: &str, system: &str) -> AgentRun {
        self.run_session(session, task, system)
    }

    fn run_session(&mut self, mut session: SessionLog, task: &str, system: &str) -> AgentRun {
        let start_turn = session
            .events
            .iter()
            .rev()
            .find_map(|event| match event.kind {
                EventKind::TurnStarted { turn } => Some(turn + 1),
                _ => None,
            })
            .unwrap_or(1);
        let mut transcript = Transcript::from_session(&session);
        if let Some(from_seq) = session.events.last().map(|event| event.seq) {
            session.record(EventKind::SessionResumed { from_seq });
        } else {
            session.record(EventKind::SessionStarted {
                model: self.profile.id.clone(),
                workspace: None,
            });
        }
        session.record(EventKind::UserMessage {
            text: task.to_string(),
        });

        let mut usage = session.usage_totals();
        let mut spent = self.profile.cost(&usage).map_or(0.0, |cost| cost.total);
        let mut final_text = transcript
            .last_assistant_text()
            .unwrap_or_default()
            .to_string();
        let mut end = EndReason::MaxTurns;
        let mut turns = start_turn.saturating_sub(1);

        if start_turn > self.config.max_turns {
            session.record(EventKind::SessionFinished { reason: end, turns });
            let cost = self.profile.cost(&usage);
            return AgentRun {
                session,
                final_text,
                turns,
                end,
                usage,
                cost,
            };
        }

        for turn in start_turn..=self.config.max_turns {
            turns = turn;
            session.record(EventKind::TurnStarted { turn });

            let budget = self.budget();
            let preplan = self.assemble(system, task, &transcript);
            if self.config.compact_at.is_finite()
                && self.config.compact_at > 0.0
                && preplan.total_tokens as f64
                    > budget.input_limit() as f64 * self.config.compact_at
            {
                let target = (budget.input_limit() as f64
                    * self.config.compact_to.clamp(0.05, 0.95))
                    as usize;
                let compaction = plan_compaction(&preplan.sections, target);
                apply_compaction(&mut transcript, &compaction, &mut session);
                self.apply_summaries(&mut transcript, &compaction, &mut session);
            }

            let plan = self.assemble(system, task, &transcript);
            let request_id = new_id("req");
            session.record(EventKind::ModelRequest {
                request_id: request_id.clone(),
                context_tokens: plan.total_tokens,
                cacheable_prefix_tokens: plan.cacheable_prefix_tokens,
                limit: plan.limit,
            });
            let request = ModelRequest {
                profile: self.profile.clone(),
                generation: self.generation.clone(),
                system: system.to_string(),
                task: task.to_string(),
                transcript: transcript.clone(),
                tools: self.tools.specs().cloned().collect(),
                context: plan,
            };

            let reply = match self.complete_with_retries(&request, &mut session) {
                Ok(reply) => reply,
                Err(_) => {
                    end = EndReason::Error;
                    session.record(EventKind::TurnFinished { turn });
                    break;
                }
            };

            add_usage(&mut usage, &reply.usage);
            if let Some(cost) = self.profile.cost(&reply.usage) {
                spent += cost.total;
            }
            session.record(EventKind::ModelReply {
                request_id,
                text: reply.text.clone(),
                usage: reply.usage,
                trace: reply.trace,
            });
            if !reply.text.is_empty() {
                final_text = reply.text.clone();
            }
            if !reply.text.is_empty() || !reply.tool_calls.is_empty() {
                transcript.push(TranscriptItem::Assistant {
                    text: reply.text.clone(),
                    tool_calls: reply.tool_calls.clone(),
                });
            }
            if reply.tool_calls.is_empty() {
                end = EndReason::Completed;
                session.record(EventKind::TurnFinished { turn });
                break;
            }
            if let Some(max_cost) = self.config.max_cost
                && spent >= max_cost
            {
                end = EndReason::BudgetExhausted;
                session.record(EventKind::TurnFinished { turn });
                break;
            }

            for call in &reply.tool_calls {
                self.dispatch(call, &mut session, &mut transcript);
            }
            session.record(EventKind::TurnFinished { turn });
        }

        session.record(EventKind::SessionFinished { reason: end, turns });
        let cost = self.profile.cost(&usage);
        AgentRun {
            session,
            final_text,
            turns,
            end,
            usage,
            cost,
        }
    }

    fn budget(&self) -> ContextBudget {
        ContextBudget::for_profile(&self.profile, self.config.reserve_output)
            .with_safety_margin(self.config.safety_margin)
    }

    /// Retry a failed model call, logging every attempt. Content-level problems are the model's
    /// reply, not an error, so only transport/runtime failures retry here.
    fn complete_with_retries(
        &mut self,
        request: &ModelRequest,
        session: &mut SessionLog,
    ) -> Result<ModelReply, String> {
        let mut attempt = 0;
        loop {
            let result = match self.stream_sink.as_mut() {
                Some(sink) => self.model.complete_streaming(request, &mut **sink),
                None => self.model.complete(request),
            };
            match result {
                Ok(reply) => return Ok(reply),
                Err(error) => {
                    session.record(EventKind::Error {
                        message: error.clone(),
                    });
                    if attempt >= self.config.max_retries {
                        return Err(error);
                    }
                    attempt += 1;
                }
            }
        }
    }

    fn assemble(&self, system: &str, task: &str, transcript: &Transcript) -> ContextPlan {
        let mut sections = Vec::with_capacity(transcript.len() + 3);
        sections.push(ContextSection::new(
            "system",
            SectionKind::Instructions,
            system,
        ));
        let schema = self.tools.schema_prompt();
        if !schema.is_empty() {
            sections.push(ContextSection::new(
                "tools",
                SectionKind::ToolSchema,
                schema,
            ));
        }
        sections.extend(transcript.to_sections("tx"));
        // The live objective goes last: attention is strongest at the start and end of a prompt.
        sections.push(ContextSection::new("task", SectionKind::UserRequest, task));
        ContextPlan::assemble(sections, self.budget())
    }

    fn dispatch(&mut self, call: &ToolCall, session: &mut SessionLog, transcript: &mut Transcript) {
        let permission = self.tools.decide(&call.name);
        let decision = match permission {
            Permission::Allow => ApprovalDecision::Approved,
            Permission::Deny => ApprovalDecision::Rejected,
            Permission::Ask => self.approver.approve(call, permission),
        };
        session.record(EventKind::Approval {
            call_id: call.id.clone(),
            tool: call.name.clone(),
            decision,
        });
        if decision == ApprovalDecision::Rejected {
            transcript.push(TranscriptItem::PolicyRejection {
                tool: call.name.clone(),
                reason: "do not retry the same call; change the request or explain the blocker"
                    .into(),
            });
            return;
        }

        session.record(EventKind::ToolCall {
            call_id: call.id.clone(),
            tool: call.name.clone(),
            arguments: call.arguments.clone(),
        });
        let (ok, mut output) = match self.executor.execute(call) {
            Ok(output) => (true, output),
            Err(error) => (false, error),
        };
        let cap = self
            .tools
            .get(&call.name)
            .map_or(2_000, |spec| spec.max_result_tokens);
        let mut truncated = false;
        if estimate_tokens(&output) > cap {
            output = truncate_middle(&output, cap);
            truncated = true;
        }
        session.record(EventKind::ToolResult {
            call_id: call.id.clone(),
            tool: call.name.clone(),
            ok,
            output: output.clone(),
            truncated,
        });
        transcript.push(TranscriptItem::ToolResult {
            call_id: call.id.clone(),
            tool: call.name.clone(),
            ok,
            output,
            truncated,
        });
    }

    /// Apply the summarize rung, which needs a model-backed summarizer.
    fn apply_summaries(
        &mut self,
        transcript: &mut Transcript,
        plan: &CompactionPlan,
        session: &mut SessionLog,
    ) {
        for action in &plan.actions {
            let CompactionAction::Summarize {
                section_ids,
                summary_budget,
                reclaims,
            } = action
            else {
                continue;
            };
            let Some(summarizer) = self.summarizer.as_mut() else {
                continue;
            };
            let sections: Vec<ContextSection> = transcript
                .to_sections("tx")
                .into_iter()
                .filter(|section| section_ids.contains(&section.id))
                .collect();
            if sections.is_empty() {
                continue;
            }
            match summarizer.summarize(&sections, *summary_budget) {
                Ok(summary) => {
                    insert_summary(transcript, section_ids, summary);
                    session.record(EventKind::Compaction {
                        action: "summarize".into(),
                        section_ids: section_ids.clone(),
                        reclaims: *reclaims,
                    });
                }
                Err(error) => {
                    session.record(EventKind::Error {
                        message: format!("summarization failed: {error}"),
                    });
                }
            }
        }
    }
}

fn apply_compaction(transcript: &mut Transcript, plan: &CompactionPlan, session: &mut SessionLog) {
    let ids: Vec<String> = transcript
        .to_sections("tx")
        .iter()
        .map(|section| section.id.clone())
        .collect();
    for action in &plan.actions {
        match action {
            CompactionAction::ClearToolResults {
                section_ids,
                reclaims,
            } => {
                for index in target_indices(&ids, section_ids) {
                    if let Some(TranscriptItem::ToolResult { output, .. }) =
                        transcript.items.get_mut(index)
                    {
                        *output =
                            "[tool result cleared; rerun the tool if the raw output is needed]"
                                .into();
                    }
                }
                session.record(EventKind::Compaction {
                    action: "clear_tool_results".into(),
                    section_ids: section_ids.clone(),
                    reclaims: *reclaims,
                });
            }
            CompactionAction::MaskObservations {
                section_ids,
                reclaims,
                ..
            } => {
                for index in target_indices(&ids, section_ids) {
                    match transcript.items.get_mut(index) {
                        Some(TranscriptItem::Assistant { text, .. }) => {
                            *text = "[observation masked; the raw turn remains in the session log]"
                                .into();
                        }
                        Some(TranscriptItem::ToolResult { output, .. }) => {
                            *output =
                                "[observation masked; the raw turn remains in the session log]"
                                    .into();
                        }
                        Some(TranscriptItem::Summary { text, .. }) => {
                            *text = "[summary masked]".into();
                        }
                        _ => {}
                    }
                }
                session.record(EventKind::Compaction {
                    action: "mask_observations".into(),
                    section_ids: section_ids.clone(),
                    reclaims: *reclaims,
                });
            }
            // Summarization is applied by `Agent::apply_summaries`; Drop is irreversible and left
            // to the caller.
            CompactionAction::Summarize { .. } | CompactionAction::Drop { .. } => {}
        }
    }
}

/// Replace the targeted items with one summary item.
fn insert_summary(transcript: &mut Transcript, section_ids: &[String], summary: String) {
    let ids: Vec<String> = transcript
        .to_sections("tx")
        .iter()
        .map(|section| section.id.clone())
        .collect();
    let indices = target_indices(&ids, section_ids);
    if indices.is_empty() {
        return;
    }
    let mut replacement = Some(TranscriptItem::Summary {
        text: summary,
        replaces: section_ids.to_vec(),
    });
    let mut items = Vec::with_capacity(transcript.items.len());
    for (index, item) in transcript.items.drain(..).enumerate() {
        if indices.contains(&index) {
            if let Some(replacement) = replacement.take() {
                items.push(replacement);
            }
        } else {
            items.push(item);
        }
    }
    transcript.items = items;
}

fn target_indices(ids: &[String], section_ids: &[String]) -> Vec<usize> {
    section_ids
        .iter()
        .filter_map(|wanted| ids.iter().position(|candidate| candidate == wanted))
        .collect()
}

fn add_usage(total: &mut Usage, delta: &Usage) {
    total.input_tokens += delta.input_tokens;
    total.cache_read_tokens += delta.cache_read_tokens;
    total.cache_write_tokens += delta.cache_write_tokens;
    total.output_tokens += delta.output_tokens;
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::cost::Usage;
    use crate::model_profile::{generic_autoregressive, subq_savant_1_4};
    use crate::tools::{AutoApprove, DenyAsk, Permission, ToolSpec};

    fn usage(input: u64, cached: u64, output: u64) -> Usage {
        Usage {
            input_tokens: input,
            cache_read_tokens: cached,
            cache_write_tokens: 0,
            output_tokens: output,
        }
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: serde_json::json!({}),
        }
    }

    fn registry() -> ToolRegistry {
        let mut tools = ToolRegistry::new();
        tools.register(
            ToolSpec::new("read_file", "Read a file", serde_json::json!({}))
                .with_permission(Permission::Allow),
        );
        tools.register(
            ToolSpec::new("write_file", "Write a file", serde_json::json!({}))
                .with_permission(Permission::Ask)
                .with_read_only(false),
        );
        tools
    }

    #[derive(Default)]
    struct ScriptedModel {
        replies: VecDeque<ModelReply>,
        requests: Vec<ModelRequest>,
    }

    impl ScriptedModel {
        fn new(replies: Vec<ModelReply>) -> Self {
            Self {
                replies: replies.into(),
                requests: Vec::new(),
            }
        }
    }

    impl ModelClient for ScriptedModel {
        fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
            self.requests.push(request.clone());
            self.replies
                .pop_front()
                .ok_or_else(|| "script exhausted".into())
        }
    }

    struct RecordingExecutor {
        output: String,
        calls: Vec<ToolCall>,
    }

    impl RecordingExecutor {
        fn new(output: impl Into<String>) -> Self {
            Self {
                output: output.into(),
                calls: Vec::new(),
            }
        }
    }

    impl ToolExecutor for RecordingExecutor {
        fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
            self.calls.push(call.clone());
            // Vary the output so repeated calls are not exact duplicates in the context planner.
            Ok(format!("{} {}", self.output, self.calls.len()))
        }
    }

    struct FixedApprover(ApprovalDecision);

    impl Approver for FixedApprover {
        fn approve(&mut self, _call: &ToolCall, _permission: Permission) -> ApprovalDecision {
            self.0
        }
    }

    struct RecordingSummarizer {
        calls: Vec<(usize, usize)>,
        reply: String,
    }

    impl Summarizer for RecordingSummarizer {
        fn summarize(
            &mut self,
            sections: &[ContextSection],
            budget_tokens: usize,
        ) -> Result<String, String> {
            self.calls.push((sections.len(), budget_tokens));
            Ok(self.reply.clone())
        }
    }

    #[test]
    fn compaction_uses_the_summarizer() {
        let mut tools = ToolRegistry::new();
        tools.register(
            ToolSpec::new("dump", "Dump data", serde_json::json!({}))
                .with_permission(Permission::Allow)
                .with_max_result_tokens(300),
        );
        let replies = (0..6)
            .map(|i| ModelReply {
                tool_calls: vec![call(&format!("c{i}"), "dump")],
                ..ModelReply::default()
            })
            .chain(std::iter::once(ModelReply::text("done")))
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut executor = RecordingExecutor::new("z".repeat(1_000));
        let mut approver = DenyAsk;
        let mut summarizer = RecordingSummarizer {
            calls: Vec::new(),
            reply: "SUMMARY-OF-EARLIER-WORK".into(),
        };
        let mut profile = generic_autoregressive();
        profile.context_window = 2_000;
        let config = LoopConfig {
            max_turns: 10,
            reserve_output: 100,
            safety_margin: 0,
            compact_at: 0.5,
            compact_to: 0.3,
            max_cost: None,
            max_retries: 2,
        };
        let run = {
            let mut agent = Agent::new(
                profile,
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_summarizer(&mut summarizer);
            agent.run("dump repeatedly", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert!(!summarizer.calls.is_empty());
        assert!(
            summarizer
                .calls
                .iter()
                .all(|(count, budget)| *count > 0 && *budget > 0)
        );
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::Compaction { action, .. } if action == "summarize"
        )));
        // The summary is part of the next request.
        assert!(
            model
                .requests
                .iter()
                .any(|request| request.prompt().contains("SUMMARY-OF-EARLIER-WORK"))
        );
    }

    struct FlakyModel {
        failures_left: usize,
        replies: VecDeque<ModelReply>,
    }

    impl ModelClient for FlakyModel {
        fn complete(&mut self, _request: &ModelRequest) -> Result<ModelReply, String> {
            if self.failures_left > 0 {
                self.failures_left -= 1;
                return Err("transient transport failure".into());
            }
            self.replies
                .pop_front()
                .ok_or_else(|| "script exhausted".into())
        }
    }

    #[test]
    fn retries_transient_model_errors() {
        let tools = registry();
        let mut model = FlakyModel {
            failures_left: 1,
            replies: VecDeque::from(vec![ModelReply::text("recovered")]),
        };
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("retry", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "recovered");
        assert_eq!(
            run.session
                .events
                .iter()
                .filter(|event| matches!(event.kind, EventKind::Error { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn gives_up_after_retry_budget() {
        let tools = registry();
        let mut model = FlakyModel {
            failures_left: 10,
            replies: VecDeque::new(),
        };
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            max_retries: 2,
            ..LoopConfig::default()
        };
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("retry", "be helpful")
        };

        assert_eq!(run.end, EndReason::Error);
        // One initial attempt plus two retries.
        assert_eq!(
            run.session
                .events
                .iter()
                .filter(|event| matches!(event.kind, EventKind::Error { .. }))
                .count(),
            3
        );
    }

    #[test]
    fn resumes_from_a_persisted_session() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![ModelReply {
            tool_calls: vec![call("c1", "read_file")],
            usage: usage(10, 0, 5),
            ..ModelReply::default()
        }]);
        let mut executor = RecordingExecutor::new("persisted output");
        let mut approver = DenyAsk;
        let first = {
            let config = LoopConfig {
                max_turns: 1,
                ..LoopConfig::default()
            };
            let mut agent = Agent::new(
                generic_autoregressive(),
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("read a.rs", "be helpful")
        };
        assert_eq!(first.end, EndReason::MaxTurns);
        assert_eq!(first.turns, 1);

        let mut model2 = ScriptedModel::new(vec![ModelReply::text("finished")]);
        let mut executor2 = RecordingExecutor::new("x");
        let mut approver2 = DenyAsk;
        let second = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model2,
                &mut executor2,
                &mut approver2,
            );
            agent.resume(first.session.clone(), "read a.rs", "be helpful")
        };

        assert_eq!(second.end, EndReason::Completed);
        assert_eq!(second.turns, 2);
        assert_eq!(second.final_text, "finished");
        // History from the first segment is replayed into the next request.
        assert!(model2.requests[0].prompt().contains("persisted output"));
        // Cumulative usage is carried forward.
        assert_eq!(second.usage.input_tokens, 10);
        assert!(
            second
                .session
                .events
                .iter()
                .any(|event| matches!(event.kind, EventKind::SessionResumed { .. }))
        );
    }

    #[test]
    fn runs_tool_then_completes() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "read_file")],
                usage: usage(10, 0, 5),
                ..ModelReply::default()
            },
            ModelReply::text("done").with_usage(usage(20, 100, 5)),
        ]);
        let mut executor = RecordingExecutor::new("file contents");
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("read a.rs", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.turns, 2);
        assert_eq!(run.final_text, "done");
        assert_eq!(executor.calls.len(), 1);
        assert_eq!(run.usage.input_tokens, 30);
        assert_eq!(run.usage.cache_read_tokens, 100);
        assert_eq!(run.session.tool_call_count(), 1);
        assert!(
            run.session
                .events
                .iter()
                .any(|event| matches!(&event.kind, EventKind::ToolResult { ok: true, .. }))
        );
        // The second request sees the observation from the first turn.
        assert!(model.requests[1].prompt().contains("file contents"));
    }

    #[test]
    fn rejects_ask_without_approval() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "write_file")],
                ..ModelReply::default()
            },
            ModelReply::text("blocked"),
        ]);
        let mut executor = RecordingExecutor::new("written");
        let mut approver = FixedApprover(ApprovalDecision::Rejected);
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("write a.rs", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert!(executor.calls.is_empty());
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::Approval {
                decision: ApprovalDecision::Rejected,
                ..
            }
        )));
        assert!(model.requests[1].prompt().contains("rejected by policy"));
    }

    #[test]
    fn denies_unknown_tools() {
        let tools = ToolRegistry::new();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "rm_rf")],
                ..ModelReply::default()
            },
            ModelReply::text("stopped"),
        ]);
        let mut executor = RecordingExecutor::new("should not run");
        let mut approver = AutoApprove;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("do something", "be helpful")
        };

        assert!(executor.calls.is_empty());
        assert_eq!(run.session.tool_call_count(), 0);
    }

    #[test]
    fn stops_at_max_turns() {
        let tools = registry();
        let replies = (0..10)
            .map(|i| ModelReply {
                tool_calls: vec![call(&format!("c{i}"), "read_file")],
                ..ModelReply::default()
            })
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            max_turns: 3,
            ..LoopConfig::default()
        };
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("loop", "be helpful")
        };

        assert_eq!(run.end, EndReason::MaxTurns);
        assert_eq!(run.turns, 3);
        assert_eq!(executor.calls.len(), 3);
    }

    #[test]
    fn truncates_large_tool_output() {
        let mut tools = ToolRegistry::new();
        tools.register(
            ToolSpec::new("dump", "Dump data", serde_json::json!({}))
                .with_permission(Permission::Allow)
                .with_max_result_tokens(20),
        );
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "dump")],
                ..ModelReply::default()
            },
            ModelReply::text("done"),
        ]);
        let mut executor = RecordingExecutor::new("word ".repeat(2_000));
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("dump", "be helpful")
        };

        let result = run
            .session
            .events
            .iter()
            .find_map(|event| match &event.kind {
                EventKind::ToolResult {
                    output, truncated, ..
                } => Some((output.clone(), *truncated)),
                _ => None,
            })
            .unwrap();
        assert!(result.1);
        assert!(estimate_tokens(&result.0) <= 20);
    }

    #[test]
    fn records_model_error() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("fail", "be helpful")
        };

        assert_eq!(run.end, EndReason::Error);
        assert!(
            run.session
                .events
                .iter()
                .any(|event| matches!(&event.kind, EventKind::Error { .. }))
        );
    }

    #[test]
    fn compacts_old_tool_results() {
        let mut tools = ToolRegistry::new();
        tools.register(
            ToolSpec::new("dump", "Dump data", serde_json::json!({}))
                .with_permission(Permission::Allow)
                .with_max_result_tokens(300),
        );
        let replies = (0..6)
            .map(|i| ModelReply {
                tool_calls: vec![call(&format!("c{i}"), "dump")],
                ..ModelReply::default()
            })
            .chain(std::iter::once(ModelReply::text("done")))
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut executor = RecordingExecutor::new("y".repeat(1_000));
        let mut approver = DenyAsk;
        let mut profile = generic_autoregressive();
        profile.context_window = 2_000;
        let config = LoopConfig {
            max_turns: 10,
            reserve_output: 100,
            safety_margin: 0,
            compact_at: 0.5,
            compact_to: 0.3,
            max_cost: None,
            max_retries: 2,
        };
        let run = {
            let mut agent = Agent::new(
                profile,
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("dump repeatedly", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert!(
            run.session
                .events
                .iter()
                .any(|event| matches!(&event.kind, EventKind::Compaction { .. }))
        );
    }

    #[test]
    fn subq_profile_reserves_reasoning_output() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![ModelReply::text("ok")]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            reserve_output: 100_000,
            ..LoopConfig::default()
        };
        let run = {
            let mut agent = Agent::new(
                subq_savant_1_4(),
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("hello", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        let request = &model.requests[0];
        assert_eq!(request.context.limit, 4_000_000 - 100_000 - 1_024);
    }

    #[test]
    fn stops_when_spend_cap_is_reached() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "read_file")],
                usage: usage(1_000_000, 0, 0),
                ..ModelReply::default()
            },
            ModelReply::text("should not run"),
        ]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            max_cost: Some(0.05),
            ..LoopConfig::default()
        };
        let run = {
            let mut agent = Agent::new(
                subq_savant_1_4(),
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("read", "be helpful")
        };

        assert_eq!(run.end, EndReason::BudgetExhausted);
        assert!(executor.calls.is_empty());
        assert!((run.cost.unwrap().total - 0.10).abs() < 1e-9);
    }

    struct StreamingModel {
        deltas: Vec<String>,
        reply: ModelReply,
        used_streaming: bool,
    }

    impl ModelClient for StreamingModel {
        fn complete(&mut self, _request: &ModelRequest) -> Result<ModelReply, String> {
            self.used_streaming = false;
            Ok(self.reply.clone())
        }

        fn complete_streaming(
            &mut self,
            _request: &ModelRequest,
            on_event: &mut dyn FnMut(&StreamEvent),
        ) -> Result<ModelReply, String> {
            self.used_streaming = true;
            for delta in &self.deltas {
                on_event(&StreamEvent::TextDelta(delta.clone()));
            }
            Ok(self.reply.clone())
        }
    }

    #[test]
    fn loop_forwards_stream_events() {
        let tools = registry();
        let mut model = StreamingModel {
            deltas: vec!["hel".into(), "lo".into()],
            reply: ModelReply::text("hello"),
            used_streaming: false,
        };
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let mut seen: Vec<StreamEvent> = Vec::new();
        let run = {
            let mut sink = |event: &StreamEvent| seen.push(event.clone());
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_stream_sink(&mut sink);
            agent.run("hi", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "hello");
        assert!(model.used_streaming);
        assert_eq!(
            seen,
            vec![
                StreamEvent::TextDelta("hel".into()),
                StreamEvent::TextDelta("lo".into())
            ]
        );
    }

    #[test]
    fn loop_uses_complete_without_a_sink() {
        let tools = registry();
        let mut model = StreamingModel {
            deltas: vec!["x".into()],
            reply: ModelReply::text("x"),
            used_streaming: false,
        };
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig::default(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("hi", "be helpful")
        };

        assert_eq!(run.end, EndReason::Completed);
        assert!(!model.used_streaming);
    }
}
