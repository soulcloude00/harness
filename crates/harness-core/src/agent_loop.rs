//! The agent loop: the thin control layer that ties context planning, generation, tools, session
//! logging, and cost accounting together.
//!
//! Design stance, from the harness research: a single interleaved ReAct-style loop is the
//! defensible default; subagents are for context isolation, not for coupling decisions. The loop
//! here is deliberately small and model-agnostic. Everything model-specific lives in
//! [`crate::model_profile`] and [`crate::generation`]; everything durable lives in
//! [`crate::session`].
//!
//! Reliability features, each logged rather than silent:
//! - bounded retries with exponential backoff, skipping errors that cannot succeed on retry
//!   (authentication, bad request);
//! - shallow schema validation of tool arguments before any side effect;
//! - a repeat guard that refuses the same call with the same arguments after
//!   [`LoopConfig::max_repeated_calls`] consecutive executions (the classic doom loop);
//! - cooperative cancellation between model calls and tool calls;
//! - every proposed tool call is answered with a result carrying its id, including rejections,
//!   which is what OpenAI- and Anthropic-style APIs require of the next request.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::context::{
    CompactionAction, CompactionPlan, ContextBudget, ContextPlan, ContextSection, SectionKind,
    estimate_tokens, plan_compaction, truncate_middle,
};
use crate::cost::{CostBreakdown, Usage, UsageReport};
use crate::edit_guidance::EditGuidance;
use crate::generation::{GenerationRequest, GenerationTrace};
use crate::model::new_id;
use crate::model_profile::ModelProfile;
use crate::session::{EndReason, Event, EventKind, SessionLog};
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
    /// A trailing user message sent after the transcript, for one-shot callers. The agent loop
    /// leaves it empty: its task is a user turn inside the transcript, so it is never re-sent
    /// after tool results (which made models believe the user had repeated the request).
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
    /// Visible reasoning the provider returned, if any (passed back within the task).
    pub reasoning: String,
    pub usage: Usage,
    pub trace: Option<GenerationTrace>,
}

/// Incremental output from a streaming model call.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    TextDelta(String),
    /// Visible reasoning text (providers that stream it separately from the answer).
    ReasoningDelta(String),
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

impl<T: ModelClient + ?Sized> ModelClient for Box<T> {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        (**self).complete(request)
    }

    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        (**self).complete_streaming(request, on_event)
    }
}

/// Extension points a harness can program without changing the engine (scripts, plugins).
/// Every hook is optional; the defaults leave the loop unchanged.
pub trait LoopHooks {
    /// Rewrite a tool's output before the model sees it (filter noise, summarise logs).
    fn tool_result(&mut self, _call: &ToolCall, _ok: bool, output: String) -> String {
        output
    }

    /// Propose a new context before a model call. `None` keeps it; `Some(Err)` is logged.
    /// Adopted contexts must keep every tool call paired with its result.
    fn context(&mut self, _transcript: &Transcript) -> Option<Result<Vec<TranscriptItem>, String>> {
        None
    }

    /// Check the work when the model says it is done. `None` means no verifier; a failure's
    /// text is sent back to the model and the run continues.
    fn verify(&mut self) -> Option<(bool, String)> {
        None
    }

    /// Before a tool call runs: `Err(reason)` blocks it (the model sees the reason),
    /// `Ok(Some(arguments))` replaces its arguments, `Ok(None)` lets it run as proposed.
    fn before_tool(&mut self, _call: &ToolCall) -> Result<Option<serde_json::Value>, String> {
        Ok(None)
    }

    /// When the user's message arrives: `Err(reason)` refuses it, `Ok(Some(text))` adds
    /// context the model sees alongside it.
    fn prompt(&mut self, _text: &str) -> Result<Option<String>, String> {
        Ok(None)
    }
}

/// Nudge reason (and verification label) of the independent review, so a resumed session that
/// was already reviewed is not reviewed again.
pub const REVIEW_REASON: &str = "cross_check";

/// What an independent review of a finished run found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Review {
    /// The review agrees; the text is its summary.
    Agrees(String),
    /// The review disagrees; the text goes to the model, which must reconcile before finishing.
    Disagrees(String),
}

/// An independent review: gets the final answer, returns what it found (`None`: it couldn't run).
pub type ReviewFn<'a> = dyn FnMut(&str) -> Option<Review> + 'a;

/// How many times a failed verification may send the model back to work in one run.
pub const MAX_VERIFY_ROUNDS: usize = 2;

/// Loop limits and context policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopConfig {
    /// Per user task. A resumed conversation keeps its cumulative turn numbers.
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
    /// Base delay before the first retry; doubles per attempt, capped at 30 s. Zero disables
    /// waiting (tests, local servers).
    pub retry_backoff_ms: u64,
    /// Refuse an identical tool call (same name and arguments) after this many consecutive
    /// executions. Zero disables the guard.
    pub max_repeated_calls: usize,
    /// Append a facts-only meter line (turn, context, tokens, spend, elapsed) to each turn's
    /// last tool result, so the model can budget for itself (Freehand).
    pub meter: bool,
    /// The first time a run that used tools tries to finish, send the model back once to
    /// check each requirement against evidence. For unattended runs (`arh -p`), where nobody
    /// reviews the answer before it counts.
    pub finish_check: bool,
    /// Give targeted tool feedback and ask once about an untested or missing edit.
    pub edit_guidance: bool,
    /// Take one tool-free turn to plan within the normal turn and spend limits.
    pub plan_first: bool,
    /// Wall-clock budget for the run, in seconds, when the caller has one (a benchmark's agent
    /// timeout). The model is told how much is left when it tries to finish, so it doesn't stop
    /// early with a requirement unmet and hours to spare.
    pub time_limit_secs: Option<u64>,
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
            retry_backoff_ms: 500,
            max_repeated_calls: 3,
            meter: false,
            finish_check: false,
            edit_guidance: false,
            plan_first: false,
            time_limit_secs: None,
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
    /// Cost is available only with complete usage and a priced profile.
    pub cost: Option<CostBreakdown>,
}

/// Messages the user sent while a run is working. The loop delivers them at its next step,
/// so the user can redirect the agent without stopping it. Cloning shares the inbox.
#[derive(Clone, Debug, Default)]
pub struct Steering(Arc<std::sync::Mutex<std::collections::VecDeque<String>>>);

impl Steering {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, text: impl Into<String>) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(text.into());
    }

    /// Take everything waiting.
    pub fn take(&self) -> Vec<String> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
}

/// A shareable stop flag. Cloning shares the flag.
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn reset(&self) {
        self.0.store(false, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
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
    /// Optional live sink for session events, delivered in order as the loop records them.
    pub observer: Option<&'a mut dyn FnMut(&Event)>,
    /// Cooperative stop flag, checked before each model call, tool call, and retry wait.
    pub cancel: Option<CancelToken>,
    steering: Option<Steering>,
    /// When set, the live transcript is mirrored to this JSON file after every turn and edits
    /// the model makes to it are validated and adopted before the next call (Freehand's
    /// self-managed context).
    pub context_file: Option<std::path::PathBuf>,
    /// JSONL ledger that sub-calls (`arh -p`) append usage to; folded into the meter.
    pub usage_ledger: Option<std::path::PathBuf>,
    /// Programmable hooks (see [`LoopHooks`]).
    pub hooks: Option<&'a mut dyn LoopHooks>,
    /// Independent review, run once when a run that used tools is about to finish. Gets the
    /// final answer; `None` means it could not run.
    pub review: Option<&'a mut ReviewFn<'a>>,
    /// Where full copies of truncated tool output go (the run's scratch folder).
    pub spill_dir: Option<std::path::PathBuf>,
    /// Session file in the project archive. The session is saved here before anything leaves
    /// the context (compaction, context edits), so dropped turns stay recallable.
    pub archive: Option<std::path::PathBuf>,
    emitted: usize,
    last_call: Option<String>,
    repeats: usize,
    /// Recent executed calls as (call signature, result digest), for alternation detection.
    recent: std::collections::VecDeque<(String, u64)>,
    started: Option<Instant>,
    live_usage: UsageReport,
    last_context: usize,
    /// Server-counted input tokens per estimated token, learned from replies (>= 1). The
    /// estimator runs ~20% low on some text (logs, code), which near a 4M window is the
    /// difference between fitting and a rejected request.
    calibration: f64,
    /// A smaller context window explicitly reported by this provider.
    observed_window: Option<usize>,
    context_written: Option<String>,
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
            observer: None,
            cancel: None,
            steering: None,
            emitted: 0,
            last_call: None,
            repeats: 0,
            recent: std::collections::VecDeque::new(),
            context_file: None,
            usage_ledger: None,
            hooks: None,
            review: None,
            archive: None,
            spill_dir: None,
            started: None,
            live_usage: UsageReport::default(),
            last_context: 0,
            calibration: 1.0,
            observed_window: None,
            context_written: None,
        }
    }

    /// Save the session to `path` (with its text rendering) before context is dropped.
    pub fn with_archive(mut self, path: std::path::PathBuf) -> Self {
        self.archive = Some(path);
        self
    }

    fn archive_now(&self, session: &SessionLog) -> bool {
        match &self.archive {
            Some(path) => crate::memory::save_session(session, path).is_ok(),
            None => false,
        }
    }

    pub fn with_context_file(mut self, path: std::path::PathBuf) -> Self {
        self.context_file = Some(path);
        self
    }

    pub fn with_hooks(mut self, hooks: &'a mut dyn LoopHooks) -> Self {
        self.hooks = Some(hooks);
        self
    }

    pub fn with_usage_ledger(mut self, path: std::path::PathBuf) -> Self {
        // The run's scratch folder also keeps full copies of truncated tool output.
        self.spill_dir = path.parent().map(|dir| dir.join("spill"));
        self.usage_ledger = Some(path);
        self
    }

    /// Save a tool's full output before it is truncated, and say where it is. The model can
    /// then read exactly the part it needs instead of re-running the command or losing it.
    fn spill(&self, call: &ToolCall, output: &str) -> Option<String> {
        let dir = self.spill_dir.as_ref()?;
        std::fs::create_dir_all(dir).ok()?;
        let name: String = call
            .id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(64)
            .collect();
        let path = dir.join(format!("{}-{name}.txt", call.name));
        let bytes = output.as_bytes();
        std::fs::write(&path, &bytes[..bytes.len().min(SPILL_MAX_BYTES)]).ok()?;
        let path = path.display();
        Some(format!(
            "\n[output truncated: all {} lines ({} chars) are saved at {path}; read parts with \
             `sed -n 'START,ENDp' {path}` or `grep -n PATTERN {path}`]",
            output.lines().count(),
            output.chars().count(),
        ))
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

    pub fn with_observer(mut self, observer: &'a mut dyn FnMut(&Event)) -> Self {
        self.observer = Some(observer);
        self
    }

    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Deliver messages the user sends mid-run at the next step (see [`Steering`]).
    pub fn with_review(mut self, review: &'a mut ReviewFn<'a>) -> Self {
        self.review = Some(review);
        self
    }

    pub fn with_steering(mut self, steering: Steering) -> Self {
        self.steering = Some(steering);
        self
    }

    fn steering_pending(&self) -> bool {
        self.steering.as_ref().is_some_and(|s| !s.is_empty())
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

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(CancelToken::is_cancelled)
    }

    /// Deliver events recorded since the last flush to the observer.
    fn flush(&mut self, session: &SessionLog) {
        if let Some(observer) = self.observer.as_mut() {
            for event in &session.events[self.emitted.min(session.events.len())..] {
                observer(event);
            }
        }
        self.emitted = session.events.len();
    }

    fn finish(
        &mut self,
        mut session: SessionLog,
        final_text: String,
        turns: usize,
        end: EndReason,
    ) -> AgentRun {
        self.executor.end_task();
        session.record(EventKind::SessionFinished { reason: end, turns });
        self.flush(&session);
        AgentRun {
            session,
            final_text,
            turns,
            end,
            usage: self.live_usage.usage,
            cost: self.live_usage.cost(&self.profile),
        }
    }

    fn run_session(&mut self, mut session: SessionLog, task: &str, system: &str) -> AgentRun {
        self.emitted = session.events.len();
        self.live_usage = session.usage_report();
        self.last_call = None;
        self.repeats = 0;
        self.recent.clear();
        self.started = Some(Instant::now());
        self.context_written = None;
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
        let hook = self
            .hooks
            .as_mut()
            .map_or(Ok(None), |hooks| hooks.prompt(task));
        if let Err(reason) = &hook {
            session.record(EventKind::Error {
                message: format!("a hook refused the message: {reason}"),
            });
            return self.finish(
                session,
                format!("Refused by a hook: {reason}"),
                start_turn.saturating_sub(1),
                EndReason::Error,
            );
        }
        session.record(EventKind::UserMessage {
            text: task.to_string(),
        });
        transcript.push(TranscriptItem::User {
            text: task.to_string(),
        });
        if let Ok(Some(context)) = hook {
            let text = format!("<hook_context>\n{context}\n</hook_context>");
            session.record(EventKind::Nudge {
                reason: "hook_context".into(),
                text: text.clone(),
            });
            transcript.push(TranscriptItem::User { text });
        }
        self.flush(&session);

        // Keep charging known usage against the cap even after a partial response.
        let previous_cost = self.profile.cost(&self.live_usage.usage);
        let max_cost = self.config.max_cost.filter(|_| previous_cost.is_some());
        let mut spent = previous_cost.map_or(0.0, |cost| cost.total);
        // The transcript retains old answers. A stopped follow-up must never
        // return one of them as the answer to the new task.
        let mut final_text = String::new();
        let mut end = EndReason::MaxTurns;
        let mut turns = start_turn.saturating_sub(1);

        let last_turn = turns.saturating_add(self.config.max_turns);
        if start_turn > last_turn {
            return self.finish(session, final_text, turns, end);
        }

        let mut verify_rounds = 0usize;
        let mut empty_retries = 0usize;
        let mut malformed_rounds = 0usize;
        let mut continuation = Continuation::default();
        let mut last_screen = None;
        // A new user task gets its own verification opportunity. Earlier tool
        // use in a resumed conversation must not trigger a check on a plain answer.
        let mut used_tools = false;
        let mut finish_checked = false;
        let mut guidance = if self.config.edit_guidance {
            EditGuidance::enabled(self.tools)
        } else {
            None
        };
        let mut reviewed = session.events.iter().any(|event| match &event.kind {
            EventKind::Nudge { reason, .. } => reason == REVIEW_REASON,
            EventKind::Verification { output, .. } => output.starts_with(REVIEW_REASON),
            _ => false,
        });
        for turn in start_turn..=last_turn {
            if self.cancelled() {
                end = EndReason::Interrupted;
                break;
            }
            // Cover resumed sessions and every continuation, including empty
            // replies, output truncation, verification and screen review.
            if max_cost.is_some_and(|limit| spent >= limit) {
                end = EndReason::BudgetExhausted;
                break;
            }
            turns = turn;
            session.record(EventKind::TurnStarted { turn });
            // Messages the user sent while the last step ran: they join the conversation now,
            // after the tool results, and the model sees them on this request.
            for text in self
                .steering
                .as_ref()
                .map(Steering::take)
                .unwrap_or_default()
            {
                continuation = Continuation::default();
                session.record(EventKind::UserMessage { text: text.clone() });
                transcript.push(TranscriptItem::User { text });
            }

            // The design turn uses the same client, accounting, cancellation and transcript
            // as every other turn. Never call a second agent outside the task budget.
            let planning = self.config.plan_first
                && turn == start_turn
                && last_turn.saturating_sub(turn) >= 2
                && self
                    .tools
                    .specs()
                    .any(|s| !s.read_only && s.permission != Permission::Deny);
            transcript.image = self
                .executor
                .begin_turn(turn == start_turn, self.cancel.as_ref());
            let reviewing = transcript
                .image
                .as_ref()
                .is_some_and(|image| image.review_only);
            let empty = ToolRegistry::new();
            let offered = if reviewing {
                &empty
            } else if planning {
                session.record(EventKind::Nudge {
                    reason: "plan_first".into(),
                    text: DESIGN_TASK.into(),
                });
                transcript.push(TranscriptItem::User {
                    text: DESIGN_TASK.into(),
                });
                &empty
            } else {
                self.tools
            };
            let budget = self.budget(&transcript);
            let (section_ids, reclaims) =
                crate::context_recovery::deduplicate_reads(&mut transcript);
            if reclaims > 0 {
                session.record(EventKind::Compaction {
                    action: "duplicate_reads".into(),
                    section_ids,
                    reclaims,
                });
            }
            // Compact the actual wire transcript. The fitted plan may have
            // already evicted the very tool result that caused the overflow.
            let sections = Self::context_sections(system, &transcript, offered);
            if self.config.compact_at.is_finite()
                && self.config.compact_at > 0.0
                && sections.iter().map(ContextSection::tokens).sum::<usize>() as f64
                    > budget.input_limit() as f64 * self.config.compact_at
            {
                let target = (budget.input_limit() as f64
                    * self.config.compact_to.clamp(0.05, 0.95))
                    as usize;
                let compaction = plan_compaction(&sections, target);
                let archived = !compaction.is_noop() && self.archive_now(&session);
                apply_compaction(&mut transcript, &compaction, &mut session, archived);
                self.apply_summaries(&mut transcript, &compaction, &mut session);
            }

            // Context hooks may edit the text history, never the pixels.
            let observation = transcript.image.take();
            let archive = self.archive.clone();
            if let Some(hooks) = self.hooks.as_mut()
                && let Some(proposal) = hooks.context(&transcript)
            {
                match proposal.and_then(|items| validate_context(&items).map(|()| items)) {
                    Ok(items) => {
                        if items != transcript.items {
                            let before = transcript.len();
                            transcript.items = items;
                            session.record(EventKind::TranscriptEdited {
                                items_before: before,
                                items: transcript.items.clone(),
                            });
                            if let Some(path) = &archive {
                                let _ = crate::memory::save_session(&session, path);
                            }
                        }
                    }
                    Err(problem) => session.record(EventKind::Error {
                        message: format!("context hook rejected: {problem}"),
                    }),
                }
            }
            transcript.image = observation;
            let plan = self.assemble(system, &transcript, offered);
            let mut request_id = self.record_request(&plan, &mut session);
            let mut generation = self.generation.clone();
            if planning || reviewing {
                generation.tool_protocol = crate::generation::ToolProtocol::None;
            }
            let mut request = ModelRequest {
                profile: self.profile.clone(),
                generation,
                system: system.to_string(),
                task: String::new(),
                transcript,
                tools: offered.specs().cloned().collect(),
                context: plan,
            };

            // The request keeps the observation for transport retries. It must
            // never reach history, tool hooks or future model requests.
            let result =
                self.complete_with_retries(&mut request, &mut request_id, offered, &mut session);
            transcript = request.transcript;
            let had_image = if let Some(image) = transcript.image.take() {
                // Repeated scrolls and key presses can make real progress
                // even though their text receipts are identical. Keep a
                // task-local hash only. A static screen keeps the guard.
                let screen = observation_hash(&image.base64);
                if last_screen
                    .replace(screen)
                    .is_some_and(|prev| prev != screen)
                {
                    self.last_call = None;
                    self.recent.clear();
                }
                true
            } else {
                false
            };
            let mut reply = match result {
                Ok(reply) => reply,
                Err(_) => {
                    end = if self.cancelled() {
                        EndReason::Interrupted
                    } else {
                        EndReason::Error
                    };
                    session.record(EventKind::TurnFinished { turn });
                    break;
                }
            };

            // A requested page may have been dropped or shortened by the
            // output cap, a hook, compaction or a context-size retry. Only
            // the final request can confirm which rows reached the model.
            if self.tools.get("replace_lines").is_some() {
                let reads: Vec<_> = transcript
                    .items
                    .iter()
                    .rev()
                    .take_while(|item| !matches!(item, TranscriptItem::Assistant { .. }))
                    .filter_map(|item| match item {
                        TranscriptItem::ToolResult {
                            call_id,
                            tool,
                            output,
                            ok: true,
                            truncated: false,
                        } if tool == "read_file" => Some((call_id.as_str(), output.as_str())),
                        _ => None,
                    })
                    .collect();
                self.executor.delivered_reads(&reads);
            }

            // A tool call written into the text (instead of the tool-call channel) is still a
            // tool call; ending the run on it would throw the turn away.
            if !planning
                && !reviewing
                && reply.tool_calls.is_empty()
                && !reply.text.trim().is_empty()
            {
                let names: Vec<&str> = offered.specs().map(|spec| spec.name.as_str()).collect();
                if let Some((calls, rest)) = crate::text_tools::extract(&reply.text, &names) {
                    session.record(EventKind::Error {
                        message: format!(
                            "recovered {} tool call(s) the model wrote as text",
                            calls.len()
                        ),
                    });
                    reply.tool_calls = calls;
                    reply.text = rest;
                }
            }
            self.live_usage.usage += reply.usage;
            self.live_usage.incomplete |= reply.usage.total() == 0;
            let counted = reply.usage.total_input();
            // A count above the window is not a measurement of this request (fakes, proxies
            // that report whole-conversation totals); don't learn from it.
            if !had_image
                && counted > 0
                && self.last_context >= 1_000
                && counted <= self.profile.context_window as u64
            {
                self.calibration = (counted as f64 / self.last_context as f64).clamp(1.0, 2.0);
            }
            if let Some(cost) = self.profile.cost(&reply.usage) {
                spent += cost.total;
            }
            // Replay providers require an object, even for rejected calls. Keep the
            // original call id and pair it with a useful error, never execute the
            // placeholder object or give a hook a chance to rewrite it.
            let mut malformed = Vec::new();
            for (i, call) in reply.tool_calls.iter_mut().enumerate() {
                if !call.arguments.is_object() {
                    malformed.push(i);
                    call.arguments = serde_json::json!({});
                }
            }
            // Record the same sanitized calls in logs, replay and follow-up
            // requests. Only the live approval and execution path uses originals.
            let history_calls: Vec<_> = reply
                .tool_calls
                .iter()
                .map(|call| self.tools.history_call(call))
                .collect();
            let cap = self.generation.stop.max_tokens;
            let cutoff = !planning
                && reply.tool_calls.is_empty()
                && !reply.text.trim().is_empty()
                && cap > 0
                && reply.usage.output_tokens as usize >= cap.saturating_mul(98).div_ceil(100);
            let repeated = continuation.append(&mut final_text, &reply.text, cutoff);
            // The previous turn already holds this exact fragment. Account for
            // every reply, but keep a duplicate out of chat, replay and context.
            session.record(EventKind::ModelReply {
                request_id,
                reasoning: reply.reasoning.clone(),
                text: if repeated {
                    String::new()
                } else {
                    reply.text.clone()
                },
                usage: reply.usage,
                trace: reply.trace,
                tool_calls: history_calls.clone(),
            });
            self.flush(&session);
            if !repeated && (!reply.text.is_empty() || !reply.tool_calls.is_empty()) {
                transcript.push(TranscriptItem::Assistant {
                    text: reply.text.clone(),
                    tool_calls: history_calls,
                    reasoning: reply.reasoning.clone(),
                });
            }
            if reviewing && !reply.tool_calls.is_empty() {
                // A provider may propose an input even without tools. Pair each
                // call id while keeping the review free of side effects.
                answer_unexecuted(
                    &reply.tool_calls,
                    "No tools ran during screen review. Report what you could verify.",
                    &mut session,
                    &mut transcript,
                );
                session.record(EventKind::TurnFinished { turn });
                self.flush(&session);
                continue;
            }
            if planning {
                // Some providers return calls even with no tools advertised. Answer every
                // call, and never execute a draft as an action.
                answer_unexecuted(
                    &reply.tool_calls,
                    "No tools ran during planning.",
                    &mut session,
                    &mut transcript,
                );
                if max_cost.is_some_and(|limit| spent >= limit) {
                    end = EndReason::BudgetExhausted;
                    session.record(EventKind::TurnFinished { turn });
                    break;
                }
                session.record(EventKind::Nudge {
                    reason: "implement_plan".into(),
                    text: IMPLEMENT_TASK.into(),
                });
                transcript.push(TranscriptItem::User {
                    text: IMPLEMENT_TASK.into(),
                });
                session.record(EventKind::TurnFinished { turn });
                self.flush(&session);
                continue;
            }
            // An empty reply is not an answer. With always-on reasoning (SubQ Savant, o-series)
            // it usually means the reasoning used the whole output budget, which is most likely
            // on the final, synthesising turn of a long task. Ask again with more room instead
            // of ending "completed" with nothing to show.
            if reply.text.trim().is_empty()
                && reply.tool_calls.is_empty()
                && empty_retries < MAX_EMPTY_RETRIES
            {
                empty_retries += 1;
                let cap = self.generation.stop.max_tokens;
                let hit_cap = cap > 0
                    && reply.usage.output_tokens as usize >= cap.saturating_mul(9).div_ceil(10);
                // Ask for a smaller step first. A retry may use spare reserved
                // space, but cannot expand the harness's per-call output budget.
                let ceiling = self
                    .profile
                    .max_output_tokens
                    .unwrap_or(EMPTY_RETRY_MAX_TOKENS)
                    .min(EMPTY_RETRY_MAX_TOKENS)
                    .min(self.config.reserve_output);
                let grow = hit_cap && empty_retries > 1 && cap < ceiling;
                if grow {
                    self.generation.stop.max_tokens = cap.saturating_mul(2).min(ceiling);
                }
                session.record(EventKind::Error {
                    message: if grow {
                        format!(
                            "empty reply after using all {cap} output tokens (reasoning); \
                             retrying with {}",
                            self.generation.stop.max_tokens
                        )
                    } else if hit_cap {
                        format!(
                            "empty reply after using all {cap} output tokens (reasoning); \
                             asking for a smaller step"
                        )
                    } else {
                        "empty reply; asking again".into()
                    },
                });
                // Hand the cut-off thinking back: without it each retry starts from scratch and
                // can spend its whole budget re-deriving the same plan (four empty replies in a
                // row on a hard task, then no attempt at all).
                let nudge = empty_reply_nudge(&reply.reasoning);
                session.record(EventKind::Nudge {
                    reason: "empty_reply".into(),
                    text: nudge.clone(),
                });
                transcript.push(TranscriptItem::User { text: nudge });
                session.record(EventKind::TurnFinished { turn });
                self.flush(&session);
                continue;
            }
            // The limit is on empty replies in a row; a long run may hit a few over its life.
            if !reply.text.trim().is_empty() || !reply.tool_calls.is_empty() {
                empty_retries = 0;
            }
            // Repeating the same request for a continuation can spend the rest
            // of the run on copies of one unfinished answer.
            if repeated
                && (continuation.restarting
                    || continuation.attempts >= MAX_TRUNCATION_CONTINUES
                    || turn == last_turn)
            {
                session.record(EventKind::Error {
                    message: "The model repeated a truncated reply. The answer is incomplete."
                        .into(),
                });
                end = if turn == last_turn {
                    EndReason::MaxTurns
                } else {
                    EndReason::Error
                };
                session.record(EventKind::TurnFinished { turn });
                break;
            }
            if cutoff && continuation.attempts < MAX_TRUNCATION_CONTINUES && turn < last_turn {
                continuation.attempts += 1;
                continuation.restarting = repeated;
                let (reason, prompt) = if repeated {
                    ("repeated_cutoff", restart_nudge(&transcript, offered))
                } else {
                    ("output_truncated", TRUNCATED_NUDGE)
                };
                session.record(EventKind::Nudge {
                    reason: reason.into(),
                    text: prompt.into(),
                });
                transcript.push_nudge(reason, prompt);
                session.record(EventKind::TurnFinished { turn });
                self.flush(&session);
                continue;
            }
            continuation = Continuation::default();
            // The user said something while this reply was being written: answer that before
            // ending the run.
            if reply.tool_calls.is_empty() && self.steering_pending() && turn < last_turn {
                session.record(EventKind::TurnFinished { turn });
                self.flush(&session);
                continue;
            }
            // Out of retries and still nothing: the run failed. Calling it "completed" lets a
            // caller (best-of-N, a benchmark) take an empty run for a finished one.
            if reply.tool_calls.is_empty() && reply.text.trim().is_empty() {
                session.record(EventKind::Error {
                    message: format!(
                        "no answer: {} empty replies in a row (reasoning used the whole output \
                         budget each time)",
                        empty_retries + 1
                    ),
                });
                end = EndReason::Error;
                session.record(EventKind::TurnFinished { turn });
                break;
            }
            if reply.tool_calls.is_empty()
                && !reviewing
                && !finish_checked
                && turn < last_turn
                && let Some((reason, prompt)) = guidance.as_ref()
                    .and_then(|progress| if used_tools {
                        progress.reminder()
                    } else {
                        (self.config.plan_first || reply.text.contains("```")).then_some(
                            "[harness] No tool ran. If the task requires work in the repository, use an actual tool call now. A code block or plan in chat will not change the workspace. Otherwise answer the question directly."
                        )
                    })
                    .map(|text| ("edit_guidance", text))
                    .or_else(|| (used_tools && self.config.finish_check).then_some((FINISH_CHECK_REASON, FINISH_CHECK)))
            {
                finish_checked = true;
                let text = match self.time_note() {
                    Some(note) => format!("{prompt}\n\n{note}"),
                    None => prompt.to_owned(),
                };
                session.record(EventKind::Nudge {
                    reason: reason.into(),
                    text: text.clone(),
                });
                transcript.push(TranscriptItem::User { text });
                session.record(EventKind::TurnFinished { turn });
                self.flush(&session);
                continue;
            }
            if reply.tool_calls.is_empty()
                && !reviewed
                && turn < last_turn
                && self.review.is_some()
                && transcript
                    .items
                    .iter()
                    .any(|item| matches!(item, TranscriptItem::ToolResult { .. }))
            {
                // A second agent re-derives the key results from scratch. Repeated attempts
                // share their blind spots; a different derivation path doesn't.
                reviewed = true;
                self.flush(&session);
                let verdict = self.review.as_mut().and_then(|review| review(&final_text));
                match verdict {
                    Some(Review::Disagrees(text)) => {
                        let text = match self.time_note() {
                            Some(note) => format!("{text}\n\n{note}"),
                            None => text,
                        };
                        session.record(EventKind::Nudge {
                            reason: REVIEW_REASON.into(),
                            text: text.clone(),
                        });
                        transcript.push(TranscriptItem::User { text });
                        session.record(EventKind::TurnFinished { turn });
                        self.flush(&session);
                        continue;
                    }
                    Some(Review::Agrees(summary)) => session.record(EventKind::Verification {
                        passed: true,
                        output: format!("{REVIEW_REASON}: {summary}"),
                    }),
                    None => {}
                }
            }
            if reply.tool_calls.is_empty() {
                let verdict = if verify_rounds < MAX_VERIFY_ROUNDS {
                    self.hooks.as_mut().and_then(|hooks| hooks.verify())
                } else {
                    None
                };
                if let Some((passed, output)) = verdict {
                    session.record(EventKind::Verification {
                        passed,
                        output: output.clone(),
                    });
                    if !passed {
                        verify_rounds += 1;
                        transcript.push(TranscriptItem::User {
                            text: verification_feedback(&output),
                        });
                        session.record(EventKind::TurnFinished { turn });
                        self.flush(&session);
                        continue;
                    }
                }
                end = EndReason::Completed;
                session.record(EventKind::TurnFinished { turn });
                break;
            }
            if let Some(max_cost) = max_cost
                && spent >= max_cost
            {
                end = EndReason::BudgetExhausted;
                answer_unexecuted(
                    &reply.tool_calls,
                    "not executed: the run's spend cap was reached",
                    &mut session,
                    &mut transcript,
                );
                session.record(EventKind::TurnFinished { turn });
                break;
            }

            // Snapshot the context (including this reply's pending calls) for the model to edit
            // while its tools run.
            self.write_context(&transcript);
            let snapshot_len = transcript.len();
            for (index, call) in reply.tool_calls.iter().enumerate() {
                if self.cancelled() {
                    answer_unexecuted(
                        &reply.tool_calls[index..],
                        "not executed: the operator cancelled the run",
                        &mut session,
                        &mut transcript,
                    );
                    break;
                }
                if malformed.contains(&index) {
                    let correction = match call.name.as_str() {
                        "edit_file" if self.tools.decide("read_file") != Permission::Deny => {
                            "First read a small range near the change using read_file with offset and limit. Then replace the shortest unique literal containing the change. Omit the rest of the function."
                        }
                        "replace_lines" => {
                            "Replace a smaller range. Include only the new lines in content."
                        }
                        _ => "Split long writes into smaller steps.",
                    };
                    answer(
                        call,
                        false,
                        format!(
                            "Invalid or truncated tool arguments. Nothing ran for this call. Send a shorter, complete JSON object. {correction}"
                        ),
                        &mut session,
                        &mut transcript,
                    );
                } else {
                    used_tools = true;
                    self.dispatch(call, &mut session, &mut transcript, guidance.as_mut());
                }
                self.flush(&session);
            }
            if malformed.len() == reply.tool_calls.len() && !self.cancelled() {
                malformed_rounds += 1;
                if malformed_rounds > self.config.max_retries.min(2) {
                    session.record(EventKind::Error {
                        message: "repeated malformed tool arguments after correction".into(),
                    });
                    session.record(EventKind::TurnFinished { turn });
                    end = EndReason::Error;
                    break;
                }
            } else {
                malformed_rounds = 0;
            }
            self.adopt_context_edits(&mut transcript, snapshot_len, &mut session);
            if self.config.meter {
                let line = self.meter_line(turn);
                if let Some(TranscriptItem::ToolResult { output, .. }) = transcript.items.last_mut()
                {
                    output.push('\n');
                    output.push_str(&line);
                }
            }
            self.write_context(&transcript);
            session.record(EventKind::TurnFinished { turn });
            self.flush(&session);
            if self.cancelled() {
                end = EndReason::Interrupted;
                break;
            }
        }

        self.finish(session, final_text, turns, end)
    }

    /// `[harness] turn 3 | context 12400 tokens | total in 80000 (cached 60000) out 2100 | $0.04
    /// | 2 min elapsed`: facts only, never advice.
    pub fn meter_line(&self, turn: usize) -> String {
        let mut report = self.live_usage;
        if let Some(ledger) = &self.usage_ledger {
            report.merge(read_usage_report(ledger));
        }
        let usage = report.usage;
        let spend = if report.incomplete {
            "partial usage".to_string()
        } else {
            report.cost(&self.profile).map_or_else(
                || "unpriced".to_string(),
                |cost| format!("${:.2}", cost.total),
            )
        };
        let minutes = self
            .started
            .map_or(0, |started| started.elapsed().as_secs() / 60);
        let limit = self
            .config
            .time_limit_secs
            .map_or(String::new(), |secs| format!(" of {}", secs / 60));
        format!(
            "[harness] turn {turn} | context {} tokens | total in {} (cached {}) out {} | {spend} | \
             {minutes}{limit} min elapsed",
            self.last_context,
            usage.total_input(),
            usage.cache_read_tokens,
            usage.output_tokens,
        )
    }

    /// How much of the run's time budget is left, for a model about to finish.
    fn time_note(&self) -> Option<String> {
        let limit = self.config.time_limit_secs?;
        let used = self
            .started
            .map_or(0, |started| started.elapsed().as_secs());
        let left = limit.saturating_sub(used);
        Some(format!(
            "[harness] Time: {} used of {}, {} left. If a requirement isn't met yet and time \
             remains, keep working on it rather than finishing; keep a working deliverable in \
             place as you go.",
            human_duration(used),
            human_duration(limit),
            human_duration(left)
        ))
    }

    fn write_context(&mut self, transcript: &Transcript) {
        let Some(path) = &self.context_file else {
            return;
        };
        let Ok(text) = serde_json::to_string_pretty(&transcript.items) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if std::fs::write(path, &text).is_ok() {
            self.context_written = Some(text);
        }
    }

    /// Adopt a model-edited context file if it is valid; otherwise revert it and say why.
    ///
    /// The file was snapshotted before this turn's tools ran, so the edit is merged with the
    /// results produced since (`transcript.items[snapshot_len..]`) and the merge is validated.
    fn adopt_context_edits(
        &mut self,
        transcript: &mut Transcript,
        snapshot_len: usize,
        session: &mut SessionLog,
    ) {
        let Some(path) = self.context_file.clone() else {
            return;
        };
        let Some(written) = self.context_written.clone() else {
            return;
        };
        let Ok(current) = std::fs::read_to_string(&path) else {
            return;
        };
        if current == written {
            return;
        }
        let fresh = transcript.items[snapshot_len.min(transcript.len())..].to_vec();
        let merged = parse_context_edit(&current).and_then(|mut items| {
            items.extend(fresh);
            validate_context(&items)?;
            Ok(items)
        });
        match merged {
            Ok(items) => {
                let before = transcript.len();
                transcript.items = items;
                session.record(EventKind::TranscriptEdited {
                    items_before: before,
                    items: transcript.items.clone(),
                });
                self.archive_now(session);
            }
            Err(problem) => {
                session.record(EventKind::Error {
                    message: format!("context edit rejected: {problem}"),
                });
                if let Some(TranscriptItem::ToolResult { output, .. }) = transcript.items.last_mut()
                {
                    output.push_str(&format!(
                        "\n[harness] your edit to the context file was rejected ({problem}) and \
                         reverted"
                    ));
                }
            }
        }
    }

    fn budget(&self, transcript: &Transcript) -> ContextBudget {
        // A bounded desktop image has a provider-specific token cost. Reserve
        // room without charging the base64 text to the context planner.
        let margin = self
            .config
            .safety_margin
            .saturating_add(if transcript.image.is_some() { 2048 } else { 0 });
        let mut budget = ContextBudget::for_profile(&self.profile, self.config.reserve_output)
            .with_safety_margin(margin);
        if let Some(window) = self.observed_window {
            budget.window = budget.window.min(window);
        }
        if self.calibration <= 1.0 {
            return budget;
        }
        // Shrink the usable window by the estimator's measured undercount.
        let limit = budget.input_limit() as f64;
        let extra = (limit * (1.0 - 1.0 / self.calibration)) as usize;
        budget.with_safety_margin(margin.saturating_add(extra))
    }

    fn record_request(&mut self, plan: &ContextPlan, session: &mut SessionLog) -> String {
        self.last_context = plan.total_tokens;
        let request_id = new_id("req");
        session.record(EventKind::ModelRequest {
            request_id: request_id.clone(),
            context_tokens: plan.total_tokens,
            cacheable_prefix_tokens: plan.cacheable_prefix_tokens,
            limit: plan.limit,
        });
        self.flush(session);
        request_id
    }

    /// A size rejection gets a smaller request on the same turn, without
    /// replaying tools, collecting images or running hooks again.
    fn recover_context(
        &mut self,
        overflow: crate::context_recovery::Overflow,
        request: &mut ModelRequest,
        tools: &ToolRegistry,
        session: &mut SessionLog,
    ) -> bool {
        if let Some(limit) = overflow.window {
            self.observed_window =
                Some(limit.min(self.observed_window.unwrap_or(self.profile.context_window)));
        }
        let size = Self::context_sections(&request.system, &request.transcript, tools)
            .iter()
            .map(ContextSection::tokens)
            .sum::<usize>();
        let limit = self.budget(&request.transcript).input_limit();
        let target = (size - size / 3).min(limit - limit / 10);
        let (section_ids, reclaims) =
            crate::context_recovery::shorten(&mut request.transcript, size.saturating_sub(target));
        if reclaims == 0 {
            return false;
        }
        session.record(EventKind::Compaction {
            action: "context_overflow".into(),
            section_ids,
            reclaims,
        });
        request.context = self.assemble(&request.system, &request.transcript, tools);
        true
    }

    /// Retry transport errors or an explicit context rejection within the same
    /// retry budget. A changed request gets its own id and context accounting.
    fn complete_with_retries(
        &mut self,
        request: &mut ModelRequest,
        request_id: &mut String,
        tools: &ToolRegistry,
        session: &mut SessionLog,
    ) -> Result<ModelReply, String> {
        let mut attempt = 0;
        let mut throttled = 0;
        loop {
            if self.cancelled() {
                return Err("cancelled".into());
            }
            let result = match self.stream_sink.as_mut() {
                Some(sink) => self.model.complete_streaming(request, &mut **sink),
                None => self.model.complete(request),
            };
            match result {
                Ok(reply) => return Ok(reply),
                Err(error) => {
                    // HTTP error bodies can echo the request, including a
                    // screenshot or a partial base64 string. Keep raw errors
                    // local to retry classification when a frame was sent.
                    let overflow = crate::context_recovery::overflow(&error);
                    let rate_limited = is_rate_limited(&error);
                    let retryable = is_retryable_error(&error);
                    let message = if request.transcript.image.is_some() {
                        if overflow.is_some() {
                            "The request with a screenshot exceeded the model context window."
                        } else if rate_limited {
                            "The provider rate-limited the screenshot request."
                        } else {
                            "The screenshot request failed. Check the connection and use a model with image input and tool calling."
                        }.into()
                    } else {
                        error.clone()
                    };
                    session.record(EventKind::Error { message });
                    // A transient failure may lose a generated response. Persist
                    // that uncertainty before waiting, even on the last attempt.
                    if retryable && !rate_limited && overflow.is_none() {
                        self.live_usage.incomplete = true;
                        session.record(EventKind::UsageGap {
                            request_id: request_id.clone(),
                        });
                    }
                    self.flush(session);
                    if let Some(overflow) = overflow {
                        if attempt >= self.config.max_retries
                            || self.cancelled()
                            || !self.recover_context(overflow, request, tools, session)
                        {
                            return Err(error);
                        }
                        attempt += 1;
                        *request_id = self.record_request(&request.context, session);
                        continue;
                    }
                    // Rate limits (429, "concurrent requests", overloaded) clear when other
                    // requests finish: wait them out on a longer budget instead of ending the
                    // run, which in a parallel benchmark would turn a busy minute into a failure.
                    if rate_limited && retryable {
                        if throttled >= RATE_LIMIT_RETRIES {
                            return Err(error);
                        }
                        throttled += 1;
                        if !self.wait(rate_limit_delay(throttled)) {
                            return Err("cancelled".into());
                        }
                        continue;
                    }
                    if !retryable || attempt >= self.config.max_retries {
                        return Err(error);
                    }
                    attempt += 1;
                    let delay = backoff_delay(self.config.retry_backoff_ms, attempt);
                    if !self.wait(delay) {
                        return Err("cancelled".into());
                    }
                }
            }
        }
    }

    /// Sleep for `delay`, waking early on cancellation. Returns false when cancelled.
    fn wait(&self, delay: Duration) -> bool {
        let deadline = Instant::now() + delay;
        while Instant::now() < deadline {
            if self.cancelled() {
                return false;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(left.min(Duration::from_millis(50)));
        }
        !self.cancelled()
    }

    fn context_sections(
        system: &str,
        transcript: &Transcript,
        tools: &ToolRegistry,
    ) -> Vec<ContextSection> {
        let mut sections = Vec::with_capacity(transcript.len() + 3);
        sections.push(ContextSection::new(
            "system",
            SectionKind::Instructions,
            system,
        ));
        let schema = tools.schema_prompt();
        if !schema.is_empty() {
            sections.push(ContextSection::new(
                "tools",
                SectionKind::ToolSchema,
                schema,
            ));
        }
        // The task is the transcript's latest user turn; user turns are pinned against eviction.
        sections.extend(transcript.to_sections("tx"));
        sections
    }

    fn assemble(&self, system: &str, transcript: &Transcript, tools: &ToolRegistry) -> ContextPlan {
        ContextPlan::assemble(
            Self::context_sections(system, transcript, tools),
            self.budget(transcript),
        )
    }

    fn dispatch(
        &mut self,
        call: &ToolCall,
        session: &mut SessionLog,
        transcript: &mut Transcript,
        guidance: Option<&mut EditGuidance>,
    ) {
        let edited;
        let call = match self.hooks.as_mut().map(|hooks| hooks.before_tool(call)) {
            Some(Err(reason)) => {
                if let Some(guidance) = guidance {
                    guidance.blocked(&call.name);
                }
                answer(
                    call,
                    false,
                    format!("blocked by a hook: {reason}"),
                    session,
                    transcript,
                );
                return;
            }
            Some(Ok(Some(arguments))) => {
                edited = ToolCall {
                    arguments,
                    ..call.clone()
                };
                &edited
            }
            _ => call,
        };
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
            if let Some(guidance) = guidance {
                guidance.blocked(&call.name);
            }
            let reason = if self.tools.get(&call.name).is_none() {
                format!(
                    "unknown tool `{}`; available tools: {}",
                    call.name,
                    self.tools
                        .specs()
                        .map(|spec| spec.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                "rejected by policy; do not retry the same call; change the request or explain \
                 the blocker"
                    .to_string()
            };
            answer(call, false, reason, session, transcript);
            return;
        }

        if let Some(spec) = self.tools.get(&call.name)
            && let Err(problem) = spec.validate_arguments(&call.arguments)
        {
            answer(
                call,
                false,
                format!("invalid arguments: {problem}. Fix the arguments and call again."),
                session,
                transcript,
            );
            return;
        }

        let signature = format!("{}\u{1f}{}", call.name, call.arguments);
        // A/B/A/B with unchanged results: the model is toggling between two actions that
        // keep returning the same thing, which the exact-repeat check cannot see.
        if self.config.max_repeated_calls > 0 && self.recent.len() >= 4 {
            let n = self.recent.len();
            let [a1, b1, a2, b2] = [
                &self.recent[n - 4],
                &self.recent[n - 3],
                &self.recent[n - 2],
                &self.recent[n - 1],
            ];
            if a1.0 != b1.0 && a1 == a2 && b1 == b2 && signature == a1.0 {
                session.record(EventKind::LoopGuard {
                    call_id: call.id.clone(),
                    tool: call.name.clone(),
                    repeats: 2,
                });
                answer(
                    call,
                    false,
                    "loop guard: you are alternating between the same two calls and both keep \
                     returning the same results, so repeating them will not help. Step back: \
                     list a few other possible causes, try the most likely, or answer with what \
                     you have."
                        .to_string(),
                    session,
                    transcript,
                );
                return;
            }
        }
        if self.last_call.as_deref() == Some(signature.as_str()) {
            self.repeats += 1;
        } else {
            self.last_call = Some(signature);
            self.repeats = 1;
        }
        if self.config.max_repeated_calls > 0 && self.repeats > self.config.max_repeated_calls {
            session.record(EventKind::LoopGuard {
                call_id: call.id.clone(),
                tool: call.name.clone(),
                repeats: self.repeats - 1,
            });
            answer(
                call,
                false,
                format!(
                    "loop guard: this exact `{}` call already ran {} times in a row with the same \
                     arguments, so its result will not change. Try a different approach, or \
                     answer with what you have.",
                    call.name,
                    self.repeats - 1
                ),
                session,
                transcript,
            );
            return;
        }

        let record = self.tools.history_call(call);
        session.record(EventKind::ToolCall {
            call_id: record.id,
            tool: record.name,
            arguments: record.arguments,
        });
        self.flush(session);
        let (ok, mut output) = match self.executor.execute(call) {
            Ok(output) => (true, output),
            Err(error) => (false, error),
        };
        let hint = guidance.and_then(|progress| progress.observe(call, ok, &output));
        if let Some(hooks) = self.hooks.as_mut() {
            output = hooks.tool_result(call, ok, output);
        }
        if let Some(hint) = hint {
            output.push_str("\n[harness] ");
            output.push_str(&hint);
        }
        let cap = self
            .tools
            .get(&call.name)
            .map_or(2_000, |spec| spec.max_result_tokens);
        // Keep one large observation from using most of a small model's
        // budget. The usual spill path preserves the original output.
        let room = self.budget(transcript).input_limit();
        let cap = if room >= 2048 { cap.min(room / 3) } else { cap };
        let mut truncated = false;
        if estimate_tokens(&output) > cap {
            let note = self
                .spill(call, &output)
                .filter(|note| estimate_tokens(note) < cap)
                .unwrap_or_default();
            if matches!(call.name.as_str(), "shell" | "bash") {
                output = crate::context_recovery::fold_progress(&output);
            }
            output = truncate_middle(&output, cap.saturating_sub(estimate_tokens(&note)));
            output.push_str(&note);
            truncated = true;
        }
        let signature = format!("{}\u{1f}{}", call.name, call.arguments);
        self.recent
            .push_back((signature, observation_hash((ok, &output))));
        if self.recent.len() > 8 {
            self.recent.pop_front();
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

/// Record and append a non-executed outcome for a proposed call, keyed by its id.
fn answer(
    call: &ToolCall,
    ok: bool,
    output: String,
    session: &mut SessionLog,
    transcript: &mut Transcript,
) {
    session.record(EventKind::ToolResult {
        call_id: call.id.clone(),
        tool: call.name.clone(),
        ok,
        output: output.clone(),
        truncated: false,
    });
    transcript.push(TranscriptItem::ToolResult {
        call_id: call.id.clone(),
        tool: call.name.clone(),
        ok,
        output,
        truncated: false,
    });
}

fn answer_unexecuted(
    calls: &[ToolCall],
    reason: &str,
    session: &mut SessionLog,
    transcript: &mut Transcript,
) {
    for call in calls {
        answer(call, false, reason.to_string(), session, transcript);
    }
}

/// Largest tool output kept in full when the model only sees a truncated view.
const SPILL_MAX_BYTES: usize = 32 * 1024 * 1024;

fn observation_hash(value: impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// How many empty replies in a row are retried before the run ends.
pub const MAX_EMPTY_RETRIES: usize = 3;
/// The largest output budget an empty-reply retry grows to.
const EMPTY_RETRY_MAX_TOKENS: usize = 65_536;
const EMPTY_REPLY_NUDGE: &str = "[harness] Your last reply was empty: it used the whole output \
budget on internal reasoning and produced nothing visible. Don't solve everything in one \
thought: take the next small step now (one tool call that tests or builds one piece), or give \
the answer if you have it. Write long answers to a file and summarise them.";

/// Most of the cut-off thinking handed back with an empty-reply nudge, in tokens.
const CARRIED_REASONING_TOKENS: usize = 6_000;

/// The empty-reply nudge, with the thinking that was cut off so the next try builds on it.
fn empty_reply_nudge(reasoning: &str) -> String {
    let reasoning = reasoning.trim();
    if !readable(reasoning) {
        return EMPTY_REPLY_NUDGE.to_string();
    }
    format!(
        "{EMPTY_REPLY_NUDGE}\n\nYour thinking before the cut-off is below (clipped), so you don't \
         have to redo it. Don't start over: continue from it and act now, e.g. write a first \
         version of the deliverable and test it.\n<your_thinking>\n{}\n</your_thinking>",
        crate::truncate_middle(reasoning, CARRIED_REASONING_TOKENS)
    )
}

/// `2 h 05 min`, `42 min`.
pub fn human_duration(secs: u64) -> String {
    let minutes = secs / 60;
    if minutes >= 60 {
        format!("{} h {:02} min", minutes / 60, minutes % 60)
    } else {
        format!("{minutes} min")
    }
}

/// Whether reasoning is prose the model can read back, not an opaque token. Some servers (SubQ,
/// sometimes) return encrypted reasoning (`rt1.0.DJcoz9…`) for round-tripping; handing that
/// back as "your thinking" costs thousands of tokens and says nothing.
fn readable(reasoning: &str) -> bool {
    let sample: String = reasoning.chars().take(2_000).collect();
    let chars = sample.chars().count();
    let spaces = sample.chars().filter(|c| c.is_whitespace()).count();
    chars > 0 && spaces * 40 >= chars
}

/// Only treat an exact, substantial repeat of the last cut-off fragment as
/// a stalled continuation. Shared introductions and short answers are common.
#[derive(Default)]
struct Continuation {
    attempts: usize,
    last_bytes: usize,
    restarting: bool,
}

impl Continuation {
    fn append(&mut self, answer: &mut String, text: &str, cutoff: bool) -> bool {
        if text.is_empty() {
            return false;
        }
        if cutoff
            && self.attempts > 0
            && self.last_bytes == text.len()
            && text.len() >= 256
            && answer.ends_with(text)
        {
            return true;
        }
        if self.attempts == 0 || self.restarting {
            answer.clear();
        }
        answer.push_str(text);
        self.last_bytes = text.len();
        false
    }
}

const SEARCH_RESTART_NUDGE: &str = "[harness] The continuation repeated a cut-off answer after a \
partial file read. For a file change, call grep now with a short pattern to locate the target. \
Read only the relevant lines. Keep code out of chat. Otherwise give a brief answer from scratch.";

/// Only redirect a stalled continuation immediately following a paged read.
/// Later user instructions, intervening calls and disabled tools take precedence.
fn restart_nudge(transcript: &Transcript, tools: &ToolRegistry) -> &'static str {
    if let [
        ..,
        TranscriptItem::ToolResult {
            tool,
            ok: true,
            output,
            ..
        },
        TranscriptItem::Assistant { tool_calls, .. },
        TranscriptItem::User { text },
    ] = transcript.items.as_slice()
        && text == TRUNCATED_NUDGE
        && tool_calls.is_empty()
        && tool == "read_file"
        && tools.decide("grep") != Permission::Deny
        && tools.decide("read_file") != Permission::Deny
        && crate::workspace::is_partial_read(output)
    {
        return SEARCH_RESTART_NUDGE;
    }
    RESTART_NUDGE
}

const RESTART_NUDGE: &str = "[harness] The continuation repeated the same cut-off text. \
Stop the repetition. If the task needs work in the repository, make one small tool call now. \
Otherwise give a short, self-contained answer from scratch. Skip the analysis and examples.";

/// How many cut-off replies in a row are continued.
const MAX_TRUNCATION_CONTINUES: usize = 3;
pub(crate) const TRUNCATED_NUDGE: &str = "[harness] Your reply was cut off at the output limit. Continue \
exactly where it stopped, without repeating what you already wrote (or make your next tool \
call).";

const DESIGN_TASK: &str = "[harness] First draft a concrete solution from the user's requirements. \
    Tools become available next turn. If the contract is clear, write a compact reference implementation \
    of the core algorithm from scratch. Spell out the operations behind any named technique. \
    Check it against a difficult boundary case. If critical details are missing, identify exactly \
    what to inspect. Skip the restatement and generic checklist.";
const IMPLEMENT_TASK: &str = "[harness] Tools are available. Read the relevant files, reconcile \
    the draft with their interfaces and apply the requested changes using tools. Test the result. \
    The draft above has not changed any files.";
const FINISH_CHECK_REASON: &str = "finish_check";
/// Sent once when an unattended run first tries to finish.
pub const FINISH_CHECK: &str = "[harness] Before this run ends, check the work. Nobody will \
review it before it counts.\n\
1. Re-read the original task. List every concrete requirement: files and paths, formats, \
exact names, values, constraints, and how success will be judged.\n\
2. For each one, run a command now that shows it holds. Don't rely on what you remember \
doing.\n\
3. Check results against something independent: tests, examples or reference data that came \
with the task, a second method, or sanity limits (units, ranges, magnitudes, known cases). \
A test you derived from your own approach can only confirm your own mistakes.\n\
4. If anything fails or you can't show it, fix it and check again. When everything holds, \
give your final answer.";

/// The message a failed verification sends back to the model.
pub fn verification_feedback(output: &str) -> String {
    format!(
        "[harness] Automatic verification failed, so the task is not done yet. Fix the \
         problem, then finish again.\n\n{}",
        truncate_middle(output.trim(), 1_500)
    )
}

/// Parse an edited context file: a JSON array of transcript items, or an object with `items`.
pub fn parse_context_edit(text: &str) -> Result<Vec<TranscriptItem>, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("not valid JSON: {e}"))?;
    let array = match value {
        serde_json::Value::Array(_) => value,
        serde_json::Value::Object(mut map) => map
            .remove("items")
            .ok_or("expected a JSON array of items")?,
        _ => return Err("expected a JSON array of items".into()),
    };
    serde_json::from_value(array).map_err(|e| format!("invalid item: {e}"))
}

/// Every tool result must answer a pending call and every call must be answered before the next
/// reply, which is what provider APIs require of a conversation.
pub fn validate_context(items: &[TranscriptItem]) -> Result<(), String> {
    let mut open: Vec<String> = Vec::new();
    for item in items {
        match item {
            TranscriptItem::Assistant { tool_calls, .. } => {
                if let Some(pending) = open.first() {
                    return Err(format!(
                        "tool call `{pending}` has no result before the next reply"
                    ));
                }
                open = tool_calls.iter().map(|call| call.id.clone()).collect();
            }
            TranscriptItem::ToolResult { call_id, .. } => {
                let Some(position) = open.iter().position(|id| id == call_id) else {
                    return Err(format!("result `{call_id}` does not answer a pending call"));
                };
                open.remove(position);
            }
            _ => {}
        }
    }
    match open.first() {
        Some(pending) => Err(format!("tool call `{pending}` has no result")),
        None => Ok(()),
    }
}

/// Sum a JSONL usage ledger (`{"input_tokens":..,"output_tokens":..,...}` per line).
pub fn read_usage_ledger(path: &std::path::Path) -> Usage {
    read_usage_report(path).usage
}

/// Missing ledgers are normal until a child finishes. Unreadable or malformed
/// ledgers must not make a partial total look complete.
pub fn read_usage_report(path: &std::path::Path) -> UsageReport {
    let mut total = UsageReport::default();
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            total.incomplete = error.kind() != std::io::ErrorKind::NotFound;
            return total;
        }
    };
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        match serde_json::from_str::<UsageReport>(line) {
            Ok(report) => total.merge(report),
            Err(_) => total.incomplete = true,
        }
    }
    total
}

/// Append one known usage record to a ledger.
pub fn append_usage_ledger(path: &std::path::Path, usage: &Usage) {
    append_usage_report(
        path,
        &UsageReport {
            usage: *usage,
            incomplete: false,
        },
    );
}

/// Best effort. A sub-call must not fail over accounting.
pub fn append_usage_report(path: &std::path::Path, report: &UsageReport) {
    use std::io::Write;
    if let Ok(line) = serde_json::to_string(report)
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let _ = writeln!(file, "{line}");
    }
}

/// Delay before retry `attempt` (1-based): `base * 2^(attempt-1)`, capped at 30 s.
/// How many times a rate-limited call is retried (about 6 minutes of waiting in total).
pub const RATE_LIMIT_RETRIES: usize = 10;

/// Whether an error is the provider asking us to slow down, as opposed to failing.
pub fn is_rate_limited(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    [
        " 429",
        "error: 429",
        "rate_limit",
        "rate limit",
        "too many requests",
        "concurrent requests",
        "overloaded",
        " 529",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

/// 2s, 4s, 8s … capped at 60s, with up to 25% jitter so parallel agents spread out.
pub fn rate_limit_delay(attempt: usize) -> Duration {
    let base = 2_000u64
        .saturating_mul(1 << attempt.saturating_sub(1).min(5))
        .min(60_000);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    Duration::from_millis(base + nanos % (base / 4 + 1))
}

pub fn backoff_delay(base_ms: u64, attempt: usize) -> Duration {
    let shift = attempt.saturating_sub(1).min(16) as u32;
    Duration::from_millis(base_ms.saturating_mul(1u64 << shift).min(30_000))
}

/// Whether a model-call error can plausibly succeed on retry. Rate limits, timeouts, server
/// errors, and dropped connections can; authentication failures and malformed requests cannot,
/// and retrying them only burns time.
pub fn is_retryable_error(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    // Quota exhaustion is reported as 429 but resets in hours, not seconds.
    const QUOTA: &[&str] = &[
        "freeusagelimiterror",
        "usage limit reached",
        "insufficient_quota",
        "subscription_sharing_usage_limit_exceeded",
        "quota exceeded",
        "billing",
    ];
    if QUOTA.iter().any(|marker| lower.contains(marker)) {
        return false;
    }
    // curl --fail-with-body reports "The requested URL returned error: 401".
    if let Some(index) = lower.find("returned error: ") {
        let code: String = lower[index + "returned error: ".len()..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(code) = code.parse::<u16>() {
            return code == 408 || code == 409 || code == 429 || code >= 500;
        }
    }
    const PERMANENT: &[&str] = &[
        "invalid_api_key",
        "invalid api key",
        "invalid x-api-key",
        "authentication_error",
        "unauthorized",
        "permission_denied",
        "permission denied",
        "missing api key",
        "no api key",
        "api key not valid",
        "invalid_request_error",
        "context_length_exceeded",
        "model_not_found",
        "not_found_error",
    ];
    !PERMANENT.iter().any(|marker| lower.contains(marker))
}

/// Compaction placeholders. When the session was archived first, they say how to get the text
/// back; otherwise they point at what the model can redo.
fn apply_compaction(
    transcript: &mut Transcript,
    plan: &CompactionPlan,
    session: &mut SessionLog,
    archived: bool,
) {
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
                    if let Some(TranscriptItem::ToolResult {
                        output, call_id, ..
                    }) = transcript.items.get_mut(index)
                    {
                        *output = if archived {
                            format!(
                                "[tool result cleared; archived — recall id {call_id} to read it]"
                            )
                        } else {
                            "[tool result cleared; rerun the tool if the raw output is needed]"
                                .into()
                        };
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
                            *text = if archived {
                                "[earlier reasoning masked; archived — `recall` can find it]"
                            } else {
                                "[observation masked; the raw turn remains in the session log]"
                            }
                            .into();
                        }
                        Some(TranscriptItem::ToolResult {
                            output, call_id, ..
                        }) => {
                            *output = if archived {
                                format!(
                                    "[observation masked; archived — recall id {call_id} to read it]"
                                )
                            } else {
                                "[observation masked; the raw turn remains in the session log]"
                                    .into()
                            };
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
    fn malformed_model_calls_are_answered_without_dispatch_or_loss_of_usage() {
        let body = serde_json::json!({
            "choices":[{"message":{"tool_calls":[
                {"id":"broken","function":{"name":"write_file","arguments":"{\"path\":\"cut"}},
                {"id":"ok","function":{"name":"read_file","arguments":"{}"}}
            ]}}],
            "usage":{"prompt_tokens":12,"completion_tokens":6}
        });
        let first = crate::provider::parse_chat_response(&body.to_string()).unwrap();
        let mut model = ScriptedModel::new(vec![first, ModelReply::text("done")]);
        let mut executor = RecordingExecutor::new("content");
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &registry(),
            &mut model,
            &mut executor,
            &mut AutoApprove,
        )
        .run("check", "system");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.usage.total(), 18);
        assert_eq!(executor.calls, vec![call("ok", "read_file")]);
        let next = &model.requests[1].transcript.items;
        assert!(next.iter().any(
            |item| matches!(item, TranscriptItem::Assistant { tool_calls, .. }
            if tool_calls.len() == 2 && tool_calls[0].arguments.is_object())
        ));
        assert!(next.iter().any(
            |item| matches!(item, TranscriptItem::ToolResult { call_id,ok:false,output,.. }
            if call_id == "broken" && output.contains("complete JSON object"))
        ));
        assert!(next.iter().any(
            |item| matches!(item, TranscriptItem::ToolResult { call_id,ok:true,.. }
            if call_id == "ok")
        ));
    }

    #[test]
    fn malformed_rounds_stop_at_the_configured_retry_limit() {
        let replies = (0..5)
            .map(|n| {
                let bad = ToolCall {
                    arguments: serde_json::Value::Null,
                    ..call(&format!("bad{n}"), "write_file")
                };
                ModelReply::default().with_tool_call(bad)
            })
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut executor = RecordingExecutor::new("unreachable");
        let config = LoopConfig {
            max_retries: 1,
            ..Default::default()
        };
        let run = Agent::new(
            generic_autoregressive(),
            config,
            &registry(),
            &mut model,
            &mut executor,
            &mut AutoApprove,
        )
        .run("check", "system");
        assert_eq!(run.end, EndReason::Error);
        assert_eq!(model.requests.len(), 2);
        assert!(executor.calls.is_empty());
        assert_eq!(
            run.session
                .events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolResult { ok: false, .. }))
                .count(),
            2
        );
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
            retry_backoff_ms: 0,
            max_repeated_calls: 0,
            meter: false,
            finish_check: false,
            edit_guidance: false,
            plan_first: false,
            time_limit_secs: None,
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

    #[test]
    fn a_smaller_server_window_shortens_the_result_without_replaying_a_write() {
        struct SmallerWindow {
            requests: Vec<ModelRequest>,
        }
        impl ModelClient for SmallerWindow {
            fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
                self.requests.push(request.clone());
                match self.requests.len() {
                    1=> Ok(ModelReply::default().with_tool_call(call("only-once","write_file"))),
                    2=> Err("HTTP 400: request (18144 tokens) exceeds the available context size (16384 tokens)".into()),
                    3=> Ok(ModelReply::text("done")),
                    _=> unreachable!(),
                }
            }
        }
        let original = "日本 abcdef 123".repeat(240);
        for (retries, body, expected) in [
            (1, original.as_str(), EndReason::Completed),
            (0, original.as_str(), EndReason::Error),
            (1, "tiny", EndReason::Error),
        ] {
            let mut model = SmallerWindow {
                requests: Vec::new(),
            };
            let mut executor = RecordingExecutor::new(body);
            let config = LoopConfig {
                max_retries: retries,
                retry_backoff_ms: 0,
                ..LoopConfig::default()
            };
            let run = Agent::new(
                generic_autoregressive(),
                config,
                &registry(),
                &mut model,
                &mut executor,
                &mut AutoApprove,
            )
            .run("user request", "system instructions");
            assert_eq!(run.end, expected);
            assert_eq!(executor.calls.len(), 1);
            if expected == EndReason::Error {
                assert_eq!(model.requests.len(), 2);
                continue;
            }
            assert!(
                !run.session
                    .events
                    .iter()
                    .any(|e| matches!(e.kind, EventKind::UsageGap { .. }))
            );
            let before = &model.requests[1];
            let after = &model.requests[2];
            assert_eq!(before.system, after.system);
            assert_eq!(before.transcript.items[..2], after.transcript.items[..2]);
            assert!(after.context.limit < before.context.limit && after.context.limit <= 16384);
            assert!(after.context.total_tokens < before.context.total_tokens);
            assert!(matches!(after.transcript.items.last(),
                Some(TranscriptItem::ToolResult{call_id,output,truncated:true,..})
                if call_id=="only-once" && output.contains("[truncated]")));
            assert!(run.session.events.iter().any(|e|matches!(&e.kind,EventKind::Compaction{action,reclaims,..} if action=="context_overflow" && *reclaims>0)));
            let requests: Vec<_> = run
                .session
                .events
                .iter()
                .filter_map(|e| match &e.kind {
                    EventKind::ModelRequest { request_id, .. } => Some(request_id),
                    _ => None,
                })
                .collect();
            assert_eq!(requests.len(), 3);
            assert_ne!(requests[1], requests[2]);
            assert!(run.session.events.iter().any(|e|matches!(&e.kind,EventKind::ModelReply{request_id,..} if request_id==requests[2])));
        }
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
            replies: VecDeque::from(vec![
                ModelReply::text("recovered").with_usage(usage(10, 2, 3)),
            ]),
        };
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            retry_backoff_ms: 0,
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
            let run = agent.run("retry", "be helpful");
            assert!(agent.meter_line(2).contains("partial usage"));
            run
        };

        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "recovered");
        assert_eq!(run.usage.total(), 15);
        assert_eq!(run.cost, None);
        let lost: Vec<_> = run
            .session
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::UsageGap { request_id } => Some(request_id),
                _ => None,
            })
            .collect();
        assert_eq!(lost.len(), 1);
        assert!(run.session.events.iter().any(|e| matches!(
            &e.kind, EventKind::ModelRequest { request_id, .. } if request_id == lost[0]
        )));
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
            retry_backoff_ms: 0,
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
                LoopConfig {
                    max_turns: 1,
                    ..LoopConfig::default()
                },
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
                LoopConfig {
                    retry_backoff_ms: 0,
                    ..LoopConfig::default()
                },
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
            retry_backoff_ms: 0,
            max_repeated_calls: 0,
            meter: false,
            finish_check: false,
            edit_guidance: false,
            plan_first: false,
            time_limit_secs: None,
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
    fn messages_sent_mid_run_reach_the_model_at_its_next_step() {
        let tools = registry();
        let read = ModelReply {
            tool_calls: vec![ToolCall {
                id: "r".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "a.rs"}),
            }],
            ..ModelReply::default()
        };
        let steering = Steering::new();
        let inbox = steering.clone();
        // The executor stands in for the user typing while a tool runs.
        struct Typing(Steering);
        impl ToolExecutor for Typing {
            fn execute(&mut self, _call: &ToolCall) -> Result<String, String> {
                self.0.push("use b.rs instead");
                Ok("contents".into())
            }
        }
        let mut model = ScriptedModel::new(vec![
            read,
            ModelReply::text("switching to b.rs; done"),
            ModelReply::text("late answer"),
        ]);
        let mut executor = Typing(inbox);
        let mut approver = AutoApprove;
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_steering(steering.clone())
        .run("fix a.rs", "sys");
        assert_eq!(run.final_text, "switching to b.rs; done");
        assert!(format!("{:?}", model.requests[1]).contains("use b.rs instead"));
        assert!(steering.is_empty());
        // Recorded as a user message, so the session replays it.
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::UserMessage { text } if text == "use b.rs instead"
        )));

        // A message that lands while the final reply is written keeps the run going.
        struct TypedDuringReply(Steering, usize);
        impl ModelClient for TypedDuringReply {
            fn complete(&mut self, _request: &ModelRequest) -> Result<ModelReply, String> {
                self.1 += 1;
                if self.1 == 1 {
                    self.0.push("one more thing");
                    Ok(ModelReply::text("done"))
                } else {
                    Ok(ModelReply::text("handled the extra thing"))
                }
            }
        }
        let steering = Steering::new();
        let mut model = TypedDuringReply(steering.clone(), 0);
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut RecordingExecutor::new("x"),
            &mut approver,
        )
        .with_steering(steering)
        .run("task", "sys");
        assert_eq!(run.final_text, "handled the extra thing");
    }

    #[test]
    fn a_reply_cut_off_at_the_output_limit_is_continued() {
        let tools = registry();
        let cut = |text: &str| ModelReply {
            usage: Usage {
                output_tokens: 1_000,
                ..Usage::default()
            },
            ..ModelReply::text(text)
        };
        let mut model = ScriptedModel::new(vec![cut("The answer is 4"), ModelReply::text("2.")]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let mut generation = GenerationRequest::autoregressive();
        generation.stop.max_tokens = 1_000;
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_generation(generation)
        .run("what is it?", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "The answer is 42.");
        assert!(format!("{:?}", model.requests[1]).contains("cut off at the output limit"));
    }

    fn cutoff_run(replies: Vec<ModelReply>, max_turns: usize) -> (AgentRun, Vec<ModelRequest>) {
        let tools = registry();
        let mut model = ScriptedModel::new(replies);
        let mut executor = RecordingExecutor::new("saved");
        let mut approver = AutoApprove;
        let mut generation = GenerationRequest::autoregressive();
        generation.stop.max_tokens = 1024;
        let run = Agent::new(
            subq_savant_1_4(),
            LoopConfig {
                max_turns,
                reserve_output: 1024,
                finish_check: false,
                ..LoopConfig::default()
            },
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_generation(generation)
        .run("write and verify", "sys");
        (run, model.requests)
    }

    #[test]
    fn reasoning_retries_cannot_expand_a_fixed_output_budget() {
        let empty = ModelReply::default().with_usage(usage(1, 0, 1024));
        let done = ModelReply::text("done").with_usage(usage(1, 0, 1));
        let (run, requests) = cutoff_run(vec![empty.clone(), empty, done], 3);
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(requests.len(), 3);
        assert!(
            requests
                .iter()
                .all(|r| r.generation.stop.max_tokens == 1024)
        );
        assert_eq!(run.usage.output_tokens, 2049);
    }

    #[test]
    fn only_a_stalled_page_read_with_search_available_suggests_a_targeted_lookup() {
        let mut history = Transcript::new();
        history.push(TranscriptItem::Assistant {
            text: String::new(),
            reasoning: String::new(),
            tool_calls: vec![call("a", "read_file")],
        });
        history.push(TranscriptItem::ToolResult {
            call_id: "a".into(),
            tool: "read_file".into(),
            ok: true,
            truncated: false,
            output: "     1\ta\n[lines 1-1 of 20; pass offset/limit to read more]\n[meter]".into(),
        });
        history.push(TranscriptItem::Assistant {
            text: "unfinished".repeat(40),
            reasoning: String::new(),
            tool_calls: vec![],
        });
        history.push_nudge("output_truncated", TRUNCATED_NUDGE);
        let mut tools = registry();
        assert_eq!(restart_nudge(&history, &tools), RESTART_NUDGE);
        let grep = ToolSpec::new("grep", "Find text", serde_json::json!({}));
        tools.register(grep.clone().with_permission(Permission::Deny));
        assert_eq!(restart_nudge(&history, &tools), RESTART_NUDGE);
        tools.register(grep.with_permission(Permission::Allow));
        assert_eq!(restart_nudge(&history, &tools), SEARCH_RESTART_NUDGE);

        let mut new_turn = history.clone();
        new_turn.push(TranscriptItem::User {
            text: "new task".into(),
        });
        assert_eq!(restart_nudge(&new_turn, &tools), RESTART_NUDGE);
        if let TranscriptItem::ToolResult { output, .. } = &mut history.items[1] {
            *output = "     1\ta\n".into();
        }
        assert_eq!(restart_nudge(&history, &tools), RESTART_NUDGE);
    }

    #[test]
    fn exact_repetition_at_the_output_limit_recovers_without_replaying_the_fragment() {
        let text = "A long draft that ran out of room. ".repeat(90);
        let cut = ModelReply::text(&text).with_usage(usage(100, 0, 1024));
        let action = ModelReply::default()
            .with_tool_call(call("c", "write_file"))
            .with_usage(usage(100, 0, 10));
        let done = ModelReply::text("saved").with_usage(usage(100, 0, 4));
        let (run, requests) = cutoff_run(vec![cut.clone(), cut, action, done], 6);
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "saved");
        assert_eq!(run.usage.output_tokens, 2062);
        assert_eq!(run.session.usage_totals(), run.usage);
        assert_eq!(run.session.tool_call_count(), 1);
        assert!(run.cost.is_some());
        let recovery = &requests[2].transcript;
        assert!(
            matches!(recovery.items.last(), Some(TranscriptItem::User { text }) if text == RESTART_NUDGE)
        );
        for transcript in [recovery, &Transcript::from_session(&run.session)] {
            assert!(!transcript.items.iter().any(|item| matches!(
                item, TranscriptItem::User { text } if text == TRUNCATED_NUDGE
            )));
            let copies = transcript
                .items
                .iter()
                .filter(|item| {
                    matches!(
                        item, TranscriptItem::Assistant { text: piece, .. } if piece == &text
                    )
                })
                .count();
            assert_eq!(copies, 1);
        }
    }

    #[test]
    fn an_exact_repeat_gets_one_restart_within_the_original_turn_budget() {
        let text = "重複した未完の断片".repeat(40);
        let cut = ModelReply::text(&text).with_usage(usage(1, 0, 1024));
        let short = ModelReply::text("brief answer").with_usage(usage(1, 0, 3));
        let (run, _) = cutoff_run(vec![cut.clone(), cut.clone(), short], 3);
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "brief answer");
        for (turns, count, expected) in [(2, 2, EndReason::MaxTurns), (8, 3, EndReason::Error)] {
            let (run, requests) = cutoff_run(vec![cut.clone(); 3], turns);
            assert_eq!(run.end, expected);
            assert_eq!(run.final_text, text);
            assert_eq!(requests.len(), count);
            assert_eq!(run.usage.output_tokens, count as u64 * 1024);
        }
    }

    #[test]
    fn overlapping_but_distinct_cutoffs_keep_their_text() {
        let common = "same introduction ".repeat(60);
        let first = ModelReply::text(format!("{common}A")).with_usage(usage(0, 0, 1024));
        let second = ModelReply::text(format!("{common}B")).with_usage(usage(0, 0, 1024));
        let (run, _) = cutoff_run(vec![first, second, ModelReply::text("!")], 3);
        assert_eq!(run.final_text, format!("{common}A{common}B!"));
    }

    #[test]
    fn an_independent_review_that_disagrees_sends_the_run_back_once() {
        let tools = registry();
        let read = || ModelReply {
            tool_calls: vec![ToolCall {
                id: "r".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "a.rs"}),
            }],
            ..ModelReply::default()
        };
        let mut model = ScriptedModel::new(vec![
            read(),
            ModelReply::text("efficiency 0.55"),
            read(),
            ModelReply::text("efficiency 0.97"),
        ]);
        let mut executor = RecordingExecutor::new("ok");
        let mut approver = AutoApprove;
        let mut seen: Vec<String> = Vec::new();
        let mut review = |answer: &str| {
            seen.push(answer.to_string());
            Some(Review::Disagrees("the checker got 0.97".into()))
        };
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_review(&mut review)
        .run("measure it", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "efficiency 0.97");
        // Reviewed once, on the first answer; the model saw the disagreement.
        assert_eq!(seen, vec!["efficiency 0.55".to_string()]);
        assert!(format!("{:?}", model.requests[2]).contains("the checker got 0.97"));
        // A resumed session is not reviewed again.
        let replayed = Transcript::from_session(&run.session);
        assert!(replayed.items.iter().any(
            |item| matches!(item, TranscriptItem::User { text } if text == "the checker got 0.97")
        ));

        // Agreement is recorded and the run ends; a run without tool use is never reviewed.
        let mut model =
            ScriptedModel::new(vec![read(), ModelReply::text("ok"), ModelReply::text("4")]);
        let mut calls = 0;
        let mut review = |_: &str| {
            calls += 1;
            Some(Review::Agrees("same result".into()))
        };
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_review(&mut review)
        .run("check", "sys");
        assert_eq!(run.final_text, "ok");
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::Verification { passed: true, output } if output.starts_with(REVIEW_REASON)
        )));
        let mut plain = ScriptedModel::new(vec![ModelReply::text("4")]);
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut plain,
            &mut executor,
            &mut approver,
        )
        .with_review(&mut review)
        .run("2+2", "sys");
        assert_eq!(run.final_text, "4");
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_run_with_a_time_limit_is_told_what_is_left_when_it_tries_to_finish() {
        let tools = registry();
        let read = || ModelReply {
            tool_calls: vec![ToolCall {
                id: "r".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "a.rs"}),
            }],
            ..ModelReply::default()
        };
        let config = LoopConfig {
            finish_check: true,
            time_limit_secs: Some(8 * 3600),
            ..LoopConfig::default()
        };
        let mut model = ScriptedModel::new(vec![
            read(),
            ModelReply::text("speed target not met; done"),
            ModelReply::text("done"),
        ]);
        let mut executor = RecordingExecutor::new("ok");
        let mut approver = AutoApprove;
        let run = Agent::new(
            generic_autoregressive(),
            config,
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .run("make it fast", "sys");
        assert_eq!(run.end, EndReason::Completed);
        let request = format!("{:?}", model.requests[2]);
        assert!(request.contains("used of 8 h 00 min"), "{request}");
        assert!(request.contains("keep working on it rather than finishing"));
        assert_eq!(human_duration(42 * 60 + 5), "42 min");
        assert_eq!(human_duration(2 * 3600 + 5 * 60), "2 h 05 min");
    }

    #[test]
    fn a_finish_check_belongs_to_one_user_task_in_a_resumed_session() {
        let tools = registry();
        let config = crate::HarnessConfig {
            finish_check: true,
            ..crate::HarnessConfig::guided()
        }
        .loop_config();
        let read = |id| ModelReply::default().with_tool_call(call(id, "read_file"));
        let mut model = ScriptedModel::new(vec![
            read("one"),
            ModelReply::text("done"),
            ModelReply::text("verified once"),
            ModelReply::text("plain answer"),
            read("two"),
            ModelReply::text("done"),
            ModelReply::text("verified twice"),
        ]);
        let mut executor = RecordingExecutor::new("ok");
        let mut approvals = AutoApprove;
        let mut agent = Agent::new(
            generic_autoregressive(),
            config,
            &tools,
            &mut model,
            &mut executor,
            &mut approvals,
        );
        let first = agent.run("first task", "sys");
        assert_eq!(first.final_text, "verified once");
        let plain = agent.resume(first.session, "simple follow-up", "sys");
        assert_eq!(plain.final_text, "plain answer");
        let second = agent.resume(plain.session, "another task", "sys");
        assert_eq!(second.final_text, "verified twice");
    }

    #[test]
    fn tool_images_are_delivered_once_to_each_wire_format_and_never_archived() {
        use crate::tools::ToolRouter;
        use crate::transcript::ToolImage;
        const PIXELS: &str = "PRIVATE_SCREEN_BYTES";
        #[derive(Default)]
        struct Screen(bool);
        impl ToolExecutor for Screen {
            fn begin_turn(&mut self, first: bool, _: Option<&CancelToken>) -> Option<ToolImage> {
                let pending = std::mem::take(&mut self.0);
                (pending && !first).then(|| ToolImage {
                    media_type: "image/png",
                    base64: PIXELS.into(),
                    caption: "Latest screen",
                    review_only: true,
                })
            }
            fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
                self.0 = call.id == "frame";
                Ok("ok".into())
            }
        }
        let tools = registry();
        let mut executor = ToolRouter::new().route(["read_file"], Box::new(Screen::default()));
        let mut model = ScriptedModel::new(vec![
            ModelReply::default().with_tool_call(call("frame", "read_file")),
            ModelReply::default().with_tool_call(call("text", "read_file")),
            ModelReply::text("done"),
        ]);
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut AutoApprove,
        )
        .run("inspect", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert!(model.requests[0].transcript.image.is_none());
        assert!(model.requests[2].transcript.image.is_none());
        let request = &model.requests[1];
        assert!(request.transcript.image.is_some());
        assert!(request.tools.is_empty());
        assert!(
            model.requests[2]
                .transcript
                .items
                .iter()
                .any(|item| matches!(
                    item,TranscriptItem::ToolResult {call_id,ok:false,output,..}
                        if call_id=="text" && output.contains("screen review")
                ))
        );
        assert!(!format!("{request:?}").contains(PIXELS));
        assert!(
            !serde_json::to_string(&request.transcript)
                .unwrap()
                .contains(PIXELS)
        );
        assert!(
            !serde_json::to_string(&run.session.events)
                .unwrap()
                .contains(PIXELS)
        );
        assert!(Transcript::from_session(&run.session).image.is_none());
        let url = format!("data:image/png;base64,{PIXELS}");
        let chat = crate::provider::build_messages(request);
        assert_eq!(chat[chat.len() - 2]["tool_call_id"], "frame");
        assert_eq!(chat.last().unwrap()["content"][0]["image_url"]["url"], url);
        assert_eq!(chat.last().unwrap()["content"][1]["text"], "Latest screen");
        let responses = crate::responses::build_request("vision", request);
        let parts = responses["input"].as_array().unwrap();
        assert_eq!(parts.last().unwrap()["content"][0]["image_url"], url);
        assert_eq!(parts.last().unwrap()["content"][1]["text"], "Latest screen");
        let claude = crate::anthropic::build_messages(request);
        let blocks = claude.last().unwrap()["content"].as_array().unwrap();
        assert_eq!(blocks[0]["tool_use_id"], "frame");
        assert_eq!(blocks[1]["source"]["data"], PIXELS);
        assert_eq!(blocks[2]["text"], "Latest screen");
        let gemini = crate::gemini::build_contents(request);
        let parts = gemini.last().unwrap()["parts"].as_array().unwrap();
        assert_eq!(parts[parts.len() - 2]["inlineData"]["data"], PIXELS);
        assert_eq!(parts.last().unwrap()["text"], "Latest screen");
    }

    #[test]
    fn plan_first_withholds_tools_for_one_metered_turn_and_pairs_unexpected_calls() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                text: "design".into(),
                tool_calls: vec![call("premature", "write_file")],
                usage: usage(12, 0, 4),
                ..Default::default()
            },
            ModelReply::default().with_tool_call(call("read", "read_file")),
            ModelReply::text("done"),
        ]);
        let mut executor = RecordingExecutor::new("contents");
        let config = LoopConfig {
            plan_first: true,
            max_turns: 3,
            ..LoopConfig::default()
        };
        let mut generation = GenerationRequest::autoregressive();
        generation.tool_protocol = crate::generation::ToolProtocol::NativeJson;
        let run = Agent::new(
            generic_autoregressive(),
            config,
            &tools,
            &mut model,
            &mut executor,
            &mut AutoApprove,
        )
        .with_generation(generation)
        .run("repair", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.turns, 3);
        assert_eq!(run.usage.total(), 16);
        assert_eq!(executor.calls.len(), 1);
        assert_eq!(executor.calls[0].id, "read");
        let [draft, apply, ..] = model.requests.as_slice() else {
            panic!("missing request")
        };
        assert!(draft.tools.is_empty());
        assert_eq!(
            draft.generation.tool_protocol,
            crate::generation::ToolProtocol::None
        );
        assert!(
            !draft
                .context
                .sections
                .iter()
                .any(|s| s.kind == SectionKind::ToolSchema)
        );
        assert_eq!(apply.tools.len(), 2);
        assert_eq!(
            apply.generation.tool_protocol,
            crate::generation::ToolProtocol::NativeJson
        );
        assert!(apply.transcript.items.iter().any(|i| matches!(i,
            TranscriptItem::ToolResult {call_id, ok:false, ..} if call_id == "premature"
        )));
        assert!(apply.transcript.items.iter().any(|i| matches!(i,
            TranscriptItem::Assistant {text, ..} if text == "design"
        )));
        validate_context(&Transcript::from_session(&run.session).items).unwrap();
    }

    #[test]
    fn plan_first_skips_short_read_only_and_tool_free_tasks() {
        for (turns, tools) in [
            (2, registry()),
            (4, registry().filtered(|s| s.read_only)),
            (4, ToolRegistry::new()),
        ] {
            let mut model = ScriptedModel::new(vec![ModelReply::text("answer")]);
            let mut executor = RecordingExecutor::new("");
            let config = LoopConfig {
                plan_first: true,
                max_turns: turns,
                ..LoopConfig::default()
            };
            let run = Agent::new(
                generic_autoregressive(),
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut AutoApprove,
            )
            .run("task", "sys");
            assert_eq!(run.end, EndReason::Completed);
            assert_eq!(run.turns, 1);
            assert_eq!(model.requests[0].tools.len(), tools.len());
        }
    }

    #[test]
    fn a_design_pass_cannot_spend_past_the_budget_or_execute_text_tools() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![ModelReply {
            text: r#"<tool_call>{"name":"write_file","arguments":{}}</tool_call>"#.into(),
            usage: usage(1_000_000, 0, 0),
            ..Default::default()
        }]);
        let mut executor = RecordingExecutor::new("");
        let config = LoopConfig {
            plan_first: true,
            max_cost: Some(0.05),
            ..LoopConfig::default()
        };
        let run = Agent::new(
            subq_savant_1_4(),
            config,
            &tools,
            &mut model,
            &mut executor,
            &mut AutoApprove,
        )
        .run("task", "sys");
        assert_eq!(run.end, EndReason::BudgetExhausted);
        assert!(executor.calls.is_empty());
        assert_eq!(model.requests.len(), 1);
        assert_eq!(run.session.tool_call_count(), 0);
    }

    #[test]
    fn edit_guidance_checks_only_the_latest_save_and_keeps_tool_ids() {
        let mut tools = registry();
        tools.register(crate::sandbox::shell_tool_spec());
        let action = |id, name| ModelReply::default().with_tool_call(call(id, name));
        let test = |id: &str| {
            ModelReply::default().with_tool_call(ToolCall {
                arguments: serde_json::json!({"command":"cargo test"}),
                ..call(id, "shell")
            })
        };
        let mut model = ScriptedModel::new(vec![
            action("a", "read_file"),
            test("before"),
            action("b", "write_file"),
            ModelReply::text("done"),
            test("after"),
            ModelReply::text("checked"),
            action("c", "write_file"),
            test("final"),
            ModelReply::text("verified"),
            action("d", "read_file"),
            ModelReply::text("proposed code"),
            ModelReply::text("no change"),
        ]);
        let mut executor = RecordingExecutor::new("exit: 0\n");
        let mut approvals = AutoApprove;
        let mut agent = Agent::new(
            generic_autoregressive(),
            LoopConfig {
                edit_guidance: true,
                ..LoopConfig::default()
            },
            &tools,
            &mut model,
            &mut executor,
            &mut approvals,
        );
        let first = agent.run("repair", "sys");
        assert_eq!(first.final_text, "checked");
        let second = agent.resume(first.session, "fix another", "sys");
        assert_eq!(second.final_text, "verified");
        let last = agent.resume(second.session, "suggest a fix", "sys");
        assert_eq!(last.final_text, "no change");
        let log = &last.session.events;
        let nudges: Vec<_> = log
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::Nudge { reason, text } if reason == "edit_guidance" => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(nudges.len(), 2);
        assert!(nudges[0].contains("last edit"));
        assert!(nudges[1].contains("No file edit"));
        let results: Vec<_> = log
            .iter()
            .filter_map(|event| match &event.kind {
                EventKind::ToolResult { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(results, ["a", "before", "b", "after", "c", "final", "d"]);
        validate_context(&Transcript::from_session(&last.session).items).unwrap();
    }

    #[test]
    fn edit_guidance_does_not_suggest_retrying_a_denied_write() {
        let mut tools = registry();
        tools.register(crate::sandbox::shell_tool_spec());
        let mut model = ScriptedModel::new(vec![
            ModelReply::default().with_tool_call(call("read", "read_file")),
            ModelReply::default().with_tool_call(call("write", "write_file")),
            ModelReply::text("blocked"),
        ]);
        let mut executor = RecordingExecutor::new("ok");
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig {
                edit_guidance: true,
                ..LoopConfig::default()
            },
            &tools,
            &mut model,
            &mut executor,
            &mut DenyAsk,
        )
        .run("repair", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(executor.calls.len(), 1);
        assert_eq!(model.requests.len(), 3);
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind, EventKind::ToolResult {call_id, ok:false, ..} if call_id == "write"
        )));
    }

    #[test]
    fn finish_check_sends_an_unattended_run_back_once() {
        let tools = registry();
        let read = || ModelReply {
            tool_calls: vec![ToolCall {
                id: "r".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "a.rs"}),
            }],
            ..ModelReply::default()
        };
        let config = LoopConfig {
            finish_check: true,
            time_limit_secs: None,
            ..LoopConfig::default()
        };
        let mut model = ScriptedModel::new(vec![
            read(),
            ModelReply::text("done"),
            read(),
            ModelReply::text("checked: done"),
        ]);
        let mut executor = RecordingExecutor::new("ok");
        let mut approver = AutoApprove;
        let run = Agent::new(
            generic_autoregressive(),
            config,
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .run("fix it", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "checked: done");
        // Exactly one check, and the model saw it.
        let nudges = run
            .session
            .events
            .iter()
            .filter(|event| matches!(event.kind, EventKind::Nudge { .. }))
            .count();
        assert_eq!(nudges, 1);
        assert!(format!("{:?}", model.requests[2]).contains("Re-read the original task"));
        // Replay rebuilds the same transcript, so a resumed run continues where it was.
        let replayed = Transcript::from_session(&run.session);
        assert!(
            replayed
                .items
                .iter()
                .any(|item| matches!(item, TranscriptItem::User { text } if text == FINISH_CHECK))
        );

        // A plain answer with no tool use is not checked.
        let mut model = ScriptedModel::new(vec![ModelReply::text("4")]);
        let run = Agent::new(
            generic_autoregressive(),
            config,
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .run("2+2?", "sys");
        assert_eq!(run.turns, 1);
        assert_eq!(run.final_text, "4");
    }

    #[test]
    fn alternating_between_two_calls_with_unchanged_results_is_stopped() {
        let tools = registry();
        let a = || ToolCall {
            id: "a".into(),
            name: "read_file".into(),
            arguments: serde_json::json!({"path": "a.rs"}),
        };
        let b = || ToolCall {
            id: "b".into(),
            name: "read_file".into(),
            arguments: serde_json::json!({"path": "b.rs"}),
        };
        let replies = [a(), b(), a(), b(), a()]
            .into_iter()
            .map(|call| ModelReply {
                tool_calls: vec![call],
                ..ModelReply::default()
            })
            .chain(std::iter::once(ModelReply::text("done")))
            .collect();
        struct Fixed(usize);
        impl ToolExecutor for Fixed {
            fn execute(&mut self, _call: &ToolCall) -> Result<String, String> {
                self.0 += 1;
                Ok("unchanged".into())
            }
        }
        let mut model = ScriptedModel::new(replies);
        let mut executor = Fixed(0);
        let mut approver = AutoApprove;
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .run("look", "sys");
        assert_eq!(run.end, EndReason::Completed);
        // Four calls ran; the fifth (A again) was refused with a nudge.
        assert_eq!(executor.0, 4);
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::ToolResult { output, .. } if output.contains("alternating")
        )));
        // Results that change (progress) are never treated as a loop.
        let replies = [a(), b(), a(), b(), a()]
            .into_iter()
            .map(|call| ModelReply {
                tool_calls: vec![call],
                ..ModelReply::default()
            })
            .chain(std::iter::once(ModelReply::text("done")))
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut changing = RecordingExecutor::new("progress");
        Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut changing,
            &mut approver,
        )
        .run("look", "sys");
        assert_eq!(changing.calls.len(), 5);
    }

    #[test]
    fn truncated_output_is_saved_in_full_and_the_path_is_given() {
        let mut tools = ToolRegistry::new();
        tools.register(
            ToolSpec::new("dump", "Dump data", serde_json::json!({}))
                .with_permission(Permission::Allow)
                .with_max_result_tokens(200),
        );
        let replies = vec![
            ModelReply {
                tool_calls: vec![call("c1", "dump")],
                ..ModelReply::default()
            },
            ModelReply::text("done"),
        ];
        let mut model = ScriptedModel::new(replies);
        let big: String = (0..2_000)
            .map(|i| format!("line {i} of output\n"))
            .collect();
        let mut executor = RecordingExecutor::new(big.clone());
        let mut approver = DenyAsk;
        let dir = std::env::temp_dir().join(crate::model::new_id("spill"));
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_usage_ledger(dir.join("usage.jsonl"))
        .run("dump", "sys");
        let shown = run
            .session
            .events
            .iter()
            .find_map(|event| match &event.kind {
                EventKind::ToolResult { output, .. } => Some(output.clone()),
                _ => None,
            })
            .unwrap();
        assert!(
            shown.contains("lines (") && shown.contains("are saved at"),
            "{shown}"
        );
        let saved = dir.join("spill").join("dump-c1.txt");
        assert!(shown.contains(&saved.display().to_string()));
        // The recording executor decorates its output; the full text must be there.
        assert!(std::fs::read_to_string(&saved).unwrap().contains(&big));
        assert!(
            estimate_tokens(&shown) <= 230,
            "{}",
            estimate_tokens(&shown)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn empty_reply_at_the_output_cap_is_retried_with_more_room() {
        let tools = registry();
        let empty = ModelReply {
            usage: Usage {
                input_tokens: 100,
                output_tokens: 4_096,
                ..Usage::default()
            },
            reasoning: "plan: use a spectral method on the disk".into(),
            ..ModelReply::default()
        };
        let mut model =
            ScriptedModel::new(vec![empty.clone(), empty, ModelReply::text("the answer")]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let mut generation = GenerationRequest::autoregressive();
        generation.stop.max_tokens = 4_096;
        let mut agent = Agent::new(
            generic_autoregressive(),
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_generation(generation);
        let run = agent.run("summarise everything", "sys");
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.final_text, "the answer");
        // The first retry asks for a smaller step at the same budget; the second grows it.
        assert_eq!(agent.generation.stop.max_tokens, 8_192);
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::Error { message } if message.contains("smaller step")
        )));
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::Error { message } if message.contains("retrying with 8192")
        )));
        // The cut-off thinking goes back with the retry, so it isn't redone from scratch.
        assert!(format!("{:?}", model.requests[1]).contains("plan: use a spectral method"));
        // An opaque (encrypted) reasoning token is not handed back.
        assert_eq!(
            empty_reply_nudge("rt1.0.DJcoz9eeCIb1QEQ25/7KbvU90UNUm5TzkSirWCmsSiSKkeaAPIdQ+o7KQdQ"),
            EMPTY_REPLY_NUDGE
        );
    }

    #[test]
    fn a_run_that_never_answers_ends_as_an_error_not_completed() {
        let tools = registry();
        let empty = || ModelReply {
            usage: Usage {
                input_tokens: 100,
                output_tokens: 4_096,
                ..Usage::default()
            },
            ..ModelReply::default()
        };
        let mut model = ScriptedModel::new((0..6).map(|_| empty()).collect());
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let mut generation = GenerationRequest::autoregressive();
        generation.stop.max_tokens = 4_096;
        let run = Agent::new(
            generic_autoregressive(),
            LoopConfig {
                finish_check: true,
                time_limit_secs: None,
                ..LoopConfig::default()
            },
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        )
        .with_generation(generation)
        .run("solve it", "sys");
        assert_eq!(run.end, EndReason::Error);
        assert!(run.final_text.is_empty());
        // The finish check never fired on an empty reply.
        assert!(!run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::Nudge { reason, .. } if reason == "finish_check"
        )));
    }

    #[test]
    fn budget_learns_the_servers_token_count() {
        let tools = registry();
        let reply = ModelReply {
            usage: Usage {
                input_tokens: 100_000,
                output_tokens: 10,
                ..Usage::default()
            },
            ..ModelReply::text("done")
        };
        let mut model = ScriptedModel::new(vec![reply]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let mut profile = generic_autoregressive();
        profile.context_window = 200_000;
        let mut agent = Agent::new(
            profile,
            LoopConfig::default(),
            &tools,
            &mut model,
            &mut executor,
            &mut approver,
        );
        let before = agent.budget(&Transcript::new()).input_limit();
        // ~1.5k estimated tokens of system prompt; the server "counts" far more.
        let run = agent.run("hi", &"word ".repeat(1_500));
        assert_eq!(run.end, EndReason::Completed);
        assert!(
            (agent.calibration - 2.0).abs() < 1e-9,
            "{}",
            agent.calibration
        );
        let after = agent.budget(&Transcript::new()).input_limit();
        assert!(after < before * 6 / 10, "{before} -> {after}");
    }

    #[test]
    fn compaction_archives_before_dropping_context() {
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
        let mut executor = RecordingExecutor::new(format!("needle-{}", "y".repeat(1_000)));
        let mut approver = DenyAsk;
        let mut profile = generic_autoregressive();
        profile.context_window = 2_000;
        let config = LoopConfig {
            max_turns: 10,
            reserve_output: 100,
            safety_margin: 0,
            compact_at: 0.5,
            compact_to: 0.3,
            retry_backoff_ms: 0,
            max_repeated_calls: 0,
            ..LoopConfig::default()
        };
        let dir = std::env::temp_dir().join(crate::model::new_id("archive"));
        let path = dir.join("1-s_test.jsonl");
        let run = {
            let mut agent = Agent::new(
                profile,
                config,
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_archive(path.clone());
            agent.run("dump repeatedly", "be helpful")
        };
        assert_eq!(run.end, EndReason::Completed);
        // Saved mid-run, before the first result left the context, with its text rendering.
        assert!(path.exists() && path.with_extension("md").exists());
        let recalled = crate::memory::recall_id(&dir, "c0", 2_000);
        assert!(recalled.contains("needle-"), "{recalled}");
        std::fs::remove_dir_all(&dir).unwrap();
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
    fn spend_cap_stops_follow_ups_and_empty_reply_retries_before_a_new_request() {
        for first_text in ["done", ""] {
            let tools = registry();
            let mut model = ScriptedModel::new(vec![
                ModelReply {
                    text: first_text.into(),
                    usage: usage(1_000_000, 0, 0),
                    ..ModelReply::default()
                },
                ModelReply::text("should not run"),
            ]);
            let mut executor = RecordingExecutor::new("");
            let mut approver = DenyAsk;
            let mut agent = Agent::new(
                subq_savant_1_4(),
                LoopConfig {
                    max_cost: Some(0.05),
                    ..LoopConfig::default()
                },
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            let first = agent.run("first", "sys");
            if first_text.is_empty() {
                assert_eq!(first.end, EndReason::BudgetExhausted);
            } else {
                assert_eq!(first.end, EndReason::Completed);
            }
            let follow_up = agent.resume(first.session, "second", "sys");
            assert_eq!(follow_up.end, EndReason::BudgetExhausted);
            assert!(follow_up.final_text.is_empty());
            assert_eq!(follow_up.turns, 1);
            drop(agent);
            assert_eq!(model.requests.len(), 1);
        }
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

    fn run_with(
        tools: &ToolRegistry,
        model: &mut dyn ModelClient,
        executor: &mut dyn ToolExecutor,
        approver: &mut dyn Approver,
        config: LoopConfig,
    ) -> AgentRun {
        let mut agent = Agent::new(
            generic_autoregressive(),
            config,
            tools,
            model,
            executor,
            approver,
        );
        agent.run("task", "be helpful")
    }

    fn quiet() -> LoopConfig {
        LoopConfig {
            retry_backoff_ms: 0,
            ..LoopConfig::default()
        }
    }

    #[test]
    fn rejected_calls_are_answered_with_their_call_id() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("w1", "write_file"), call("u1", "no_such_tool")],
                ..ModelReply::default()
            },
            ModelReply::text("ok"),
        ]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = FixedApprover(ApprovalDecision::Rejected);
        let run = run_with(&tools, &mut model, &mut executor, &mut approver, quiet());
        assert_eq!(run.end, EndReason::Completed);
        assert!(executor.calls.is_empty());
        let answered: Vec<(&str, bool)> = model.requests[1]
            .transcript
            .items
            .iter()
            .filter_map(|item| match item {
                TranscriptItem::ToolResult { call_id, ok, .. } => Some((call_id.as_str(), *ok)),
                _ => None,
            })
            .collect();
        assert_eq!(answered, vec![("w1", false), ("u1", false)]);
        assert!(
            model.requests[1]
                .prompt()
                .contains("unknown tool `no_such_tool`")
        );
        // Replaying the log reproduces the same, protocol-valid conversation.
        let replayed = Transcript::from_session(&run.session);
        assert!(replayed.items.iter().any(|item| matches!(
            item,
            TranscriptItem::Assistant { tool_calls, .. } if tool_calls.len() == 2
        )));
        assert!(
            !replayed
                .items
                .iter()
                .any(|item| matches!(item, TranscriptItem::PolicyRejection { .. }))
        );
    }

    #[test]
    fn invalid_arguments_are_reported_before_execution() {
        let mut tools = ToolRegistry::new();
        tools.register(
            ToolSpec::new(
                "read_file",
                "Read",
                serde_json::json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }),
            )
            .with_permission(Permission::Allow),
        );
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "read_file")],
                ..ModelReply::default()
            },
            ModelReply::text("fixed"),
        ]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let run = run_with(&tools, &mut model, &mut executor, &mut approver, quiet());
        assert_eq!(run.end, EndReason::Completed);
        assert!(executor.calls.is_empty());
        assert!(
            model.requests[1]
                .prompt()
                .contains("missing required argument(s): path")
        );
    }

    #[test]
    fn identical_inputs_continue_only_while_the_screen_changes() {
        struct Screen {
            changes: bool,
            count: usize,
        }
        impl ToolExecutor for Screen {
            fn begin_turn(
                &mut self,
                _: bool,
                _: Option<&CancelToken>,
            ) -> Option<crate::transcript::ToolImage> {
                let frame = if self.changes { self.count } else { 0 };
                Some(crate::transcript::ToolImage {
                    media_type: "image/png",
                    base64: format!("frame-{frame}").into(),
                    caption: "Current screen",
                    review_only: false,
                })
            }
            fn execute(&mut self, _: &ToolCall) -> Result<String, String> {
                self.count += 1;
                Ok("new screenshot".into())
            }
        }
        let mut tools = ToolRegistry::new();
        tools.register(ToolSpec::new("computer", "Input", serde_json::json!({})));
        for changes in [true, false] {
            let mut screen = Screen { changes, count: 0 };
            let replies = (0..4)
                .map(|i| {
                    ModelReply::default().with_tool_call(call(&format!("input-{i}"), "computer"))
                })
                .chain(std::iter::once(ModelReply::text("done")))
                .collect();
            let mut model = ScriptedModel::new(replies);
            let config = LoopConfig {
                max_repeated_calls: 2,
                ..quiet()
            };
            let run = Agent::new(
                generic_autoregressive(),
                config,
                &tools,
                &mut model,
                &mut screen,
                &mut AutoApprove,
            )
            .run("scroll", "sys");
            assert_eq!(run.end, EndReason::Completed);
            assert_eq!(screen.count, if changes { 4 } else { 2 });
        }
    }

    #[test]
    fn loop_guard_refuses_identical_repeated_calls() {
        let tools = registry();
        let replies = (0..6)
            .map(|i| ModelReply {
                tool_calls: vec![call(&format!("c{i}"), "read_file")],
                ..ModelReply::default()
            })
            .chain(std::iter::once(ModelReply::text("gave up")))
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut executor = RecordingExecutor::new("same");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            max_repeated_calls: 2,
            ..quiet()
        };
        let run = run_with(&tools, &mut model, &mut executor, &mut approver, config);
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(
            executor.calls.len(),
            2,
            "only the first two identical calls run"
        );
        let guards = run
            .session
            .events
            .iter()
            .filter(|event| matches!(event.kind, EventKind::LoopGuard { .. }))
            .count();
        assert_eq!(guards, 4);
        assert!(model.requests[3].prompt().contains("loop guard"));
    }

    #[test]
    fn cancellation_stops_before_the_next_call_and_answers_pending_tools() {
        let tools = registry();
        let cancel = CancelToken::new();
        struct CancellingExecutor(CancelToken, usize);
        impl ToolExecutor for CancellingExecutor {
            fn execute(&mut self, _call: &ToolCall) -> Result<String, String> {
                self.1 += 1;
                self.0.cancel();
                Ok("ran".into())
            }
        }
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("a", "read_file"), call("b", "read_file")],
                ..ModelReply::default()
            },
            ModelReply::text("never requested"),
        ]);
        let mut executor = CancellingExecutor(cancel.clone(), 0);
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                quiet(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_cancel(cancel.clone());
            agent.run("task", "be helpful")
        };
        assert_eq!(run.end, EndReason::Interrupted);
        assert_eq!(executor.1, 1);
        assert_eq!(model.requests.len(), 1);
        assert!(run.session.events.iter().any(|event| matches!(
            &event.kind,
            EventKind::ToolResult { call_id, ok: false, output, .. }
                if call_id == "b" && output.contains("cancelled")
        )));

        // A pre-cancelled token stops before any model call.
        let mut model = ScriptedModel::new(vec![ModelReply::text("x")]);
        let mut executor = RecordingExecutor::new("x");
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                quiet(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_cancel(cancel);
            agent.run("task", "be helpful")
        };
        assert_eq!(run.end, EndReason::Interrupted);
        assert!(model.requests.is_empty());
    }

    #[test]
    fn observer_sees_every_new_event_in_order() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "read_file")],
                ..ModelReply::default()
            },
            ModelReply::text("done"),
        ]);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let mut seen: Vec<u64> = Vec::new();
        let run = {
            let mut observe = |event: &Event| seen.push(event.seq);
            let mut agent = Agent::new(
                generic_autoregressive(),
                quiet(),
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_observer(&mut observe);
            agent.run("task", "be helpful")
        };
        let all: Vec<u64> = run.session.events.iter().map(|event| event.seq).collect();
        assert_eq!(seen, all);
        assert!(matches!(
            run.session.events.last().unwrap().kind,
            EventKind::SessionFinished { .. }
        ));
    }

    #[test]
    fn permanent_errors_are_not_retried() {
        let tools = registry();
        struct Unauthorized(usize);
        impl ModelClient for Unauthorized {
            fn complete(&mut self, _request: &ModelRequest) -> Result<ModelReply, String> {
                self.0 += 1;
                Err(
                    "curl failed (exit status: 22): curl: (22) The requested URL returned \
                     error: 401"
                        .into(),
                )
            }
        }
        let mut model = Unauthorized(0);
        let mut executor = RecordingExecutor::new("x");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            max_retries: 5,
            ..quiet()
        };
        let run = run_with(&tools, &mut model, &mut executor, &mut approver, config);
        assert_eq!(run.end, EndReason::Error);
        assert_eq!(model.0, 1);
    }

    #[test]
    fn classifies_retryable_errors_and_backs_off() {
        assert!(is_retryable_error("The requested URL returned error: 429"));
        assert!(is_retryable_error("The requested URL returned error: 503"));
        assert!(is_retryable_error("curl: (28) Operation timed out"));
        assert!(!is_retryable_error("The requested URL returned error: 400"));
        assert!(!is_retryable_error(
            "returned error: 429 {\"error\":{\"type\":\"FreeUsageLimitError\"}}"
        ));
        assert!(!is_retryable_error(
            r#"{"error":{"type":"authentication_error"}}"#
        ));
        assert_eq!(backoff_delay(500, 1), Duration::from_millis(500));
        assert_eq!(backoff_delay(500, 3), Duration::from_millis(2_000));
        assert_eq!(backoff_delay(500, 30), Duration::from_millis(30_000));
        assert_eq!(backoff_delay(0, 4), Duration::ZERO);
    }

    #[test]
    fn meter_footer_reports_facts_after_each_turn() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "read_file")],
                usage: usage(100, 50, 10),
                ..ModelReply::default()
            },
            ModelReply::text("done"),
        ]);
        let mut executor = RecordingExecutor::new("contents");
        let mut approver = DenyAsk;
        let config = LoopConfig {
            meter: true,
            ..quiet()
        };
        run_with(&tools, &mut model, &mut executor, &mut approver, config);
        let prompt = model.requests[1].prompt();
        assert!(prompt.contains("[harness] turn 1 | context "), "{prompt}");
        assert!(prompt.contains("total in 150 (cached 50) out 10"));
        assert!(prompt.contains("min elapsed"));
    }

    #[test]
    fn model_edits_to_the_context_file_are_validated_and_adopted() {
        let dir = std::env::temp_dir().join(format!("harness-ctx-{}", new_id("t")));
        let file = dir.join("transcript.json");
        let tools = registry();
        // The tool rewrites the context file, as a model would through the shell: call 1
        // produces bulky output, call 2 prunes it (valid), call 3 adds an orphan (invalid).
        struct Editor(std::path::PathBuf, usize);
        impl ToolExecutor for Editor {
            fn execute(&mut self, _call: &ToolCall) -> Result<String, String> {
                self.1 += 1;
                let text = std::fs::read_to_string(&self.0).unwrap();
                let mut items: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap();
                match self.1 {
                    1 => return Ok("BULKY OUTPUT".repeat(10)),
                    2 => {
                        for item in &mut items {
                            if item["type"] == "tool_result" {
                                item["output"] = "pruned".into();
                            }
                        }
                    }
                    _ => items.push(serde_json::json!({
                        "type": "tool_result", "call_id": "ghost", "tool": "x",
                        "ok": true, "output": "?"
                    })),
                }
                std::fs::write(&self.0, serde_json::to_string(&items).unwrap()).unwrap();
                Ok(format!("ran {}", self.1))
            }
        }
        let replies = (1..=3)
            .map(|i| ModelReply {
                tool_calls: vec![call(&format!("c{i}"), "read_file")],
                ..ModelReply::default()
            })
            .chain(std::iter::once(ModelReply::text("done")))
            .collect();
        let mut model = ScriptedModel::new(replies);
        let mut executor = Editor(file.clone(), 0);
        let mut approver = DenyAsk;
        let run = {
            let mut agent = Agent::new(
                generic_autoregressive(),
                LoopConfig {
                    max_repeated_calls: 0,
                    ..quiet()
                },
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            )
            .with_context_file(file.clone());
            agent.run("task", "be helpful")
        };
        assert_eq!(run.end, EndReason::Completed);
        assert!(model.requests[1].prompt().contains("BULKY OUTPUT"));
        // The pruning edit was adopted, and this turn's own result was kept.
        let third = model.requests[2].prompt();
        assert!(!third.contains("BULKY OUTPUT"), "{third}");
        assert!(third.contains("pruned"));
        assert!(third.contains("ran 2"));
        assert!(
            run.session
                .events
                .iter()
                .any(|event| matches!(event.kind, EventKind::TranscriptEdited { .. }))
        );
        // The orphan edit was rejected and reverted, with the reason shown to the model.
        let fourth = model.requests[3].prompt();
        assert!(fourth.contains("rejected"));
        assert!(
            !model.requests[3]
                .transcript
                .items
                .iter()
                .any(|item| matches!(
                    item,
                    TranscriptItem::ToolResult { call_id, .. } if call_id == "ghost"
                ))
        );
        // Replay reproduces the adopted edit.
        let replayed = Transcript::from_session(&run.session);
        assert!(!format!("{replayed:?}").contains("BULKY OUTPUT"));
    }

    #[test]
    fn context_edit_validation() {
        let ok = r#"[{"type":"user","text":"hi"},
            {"type":"assistant","text":"","tool_calls":[{"id":"a","name":"x","arguments":{}}]},
            {"type":"tool_result","call_id":"a","tool":"x","ok":true,"output":"o"}]"#;
        let items = parse_context_edit(ok).unwrap();
        assert_eq!(items.len(), 3);
        assert!(validate_context(&items).is_ok());
        let missing = r#"[{"type":"assistant","text":"","tool_calls":[{"id":"a","name":"x","arguments":{}}]}]"#;
        let items = parse_context_edit(missing).unwrap();
        assert!(validate_context(&items).unwrap_err().contains("no result"));
        assert!(parse_context_edit("{not json").is_err());
        assert!(parse_context_edit(r#"{"items": []}"#).unwrap().is_empty());
    }

    #[test]
    fn usage_ledger_round_trips() {
        let path = std::env::temp_dir().join(format!("harness-ledger-{}.jsonl", new_id("t")));
        append_usage_ledger(&path, &usage(10, 2, 3));
        append_usage_ledger(&path, &usage(5, 0, 1));
        let total = read_usage_ledger(&path);
        assert_eq!(
            (
                total.input_tokens,
                total.cache_read_tokens,
                total.output_tokens
            ),
            (15, 2, 4)
        );
        let legacy = std::fs::read_to_string(&path).unwrap();
        assert!(!legacy.contains("incomplete_usage"));
        assert!(!read_usage_report(&path).incomplete);
        append_usage_report(
            &path,
            &UsageReport {
                usage: usage(4, 0, 2),
                incomplete: true,
            },
        );
        let report = read_usage_report(&path);
        assert!(report.incomplete);
        assert_eq!(report.usage.total(), total.total() + 6);
        assert_eq!(report.cost(&subq_savant_1_4()), None);
        std::fs::write(&path, format!("{legacy}invalid\n")).unwrap();
        assert!(read_usage_report(&path).incomplete);
        assert_eq!(read_usage_ledger(&path), total);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_task_is_sent_once_and_never_after_tool_results() {
        let tools = registry();
        let mut model = ScriptedModel::new(vec![
            ModelReply {
                tool_calls: vec![call("c1", "read_file")],
                ..ModelReply::default()
            },
            ModelReply::text("fixed"),
        ]);
        let mut executor = RecordingExecutor::new("ok");
        let mut approver = DenyAsk;
        run_with(&tools, &mut model, &mut executor, &mut approver, quiet());
        let second = &model.requests[1];
        let users = second
            .transcript
            .items
            .iter()
            .filter(|item| matches!(item, TranscriptItem::User { .. }))
            .count();
        assert_eq!(users, 1);
        assert!(matches!(
            second.transcript.items.last(),
            Some(TranscriptItem::ToolResult { .. })
        ));
        // On the wire, the conversation ends with the tool result, not a repeated request.
        let messages = crate::provider::build_messages(second);
        assert_eq!(messages.last().unwrap()["role"], "tool");
    }

    #[test]
    fn rate_limits_are_recognised_and_backed_off() {
        let concurrent = "curl failed (exit status: 22): curl: (22) The requested URL returned \
            error: 429 {\"error\":{\"message\":\"Concurrent requests limit exceeded\"}}";
        assert!(is_rate_limited(concurrent) && is_retryable_error(concurrent));
        assert!(!is_rate_limited("curl failed: 401 unauthorized"));
        assert!(rate_limit_delay(1) >= Duration::from_secs(2));
        assert!(rate_limit_delay(10) <= Duration::from_secs(75));
        assert!(rate_limit_delay(3) >= Duration::from_secs(8));
    }
}
