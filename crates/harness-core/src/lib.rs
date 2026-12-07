#![forbid(unsafe_code)]

pub mod agent;
pub mod agent_loop;
pub mod anthropic;
pub mod bench;
pub mod context;
pub mod cost;
pub mod evals;
pub mod gemini;
pub mod generation;
pub mod meta;
pub mod metrics;
pub mod model;
pub mod model_profile;
pub mod paper;
pub mod provider;
pub mod report;
pub mod runner;
pub mod sandbox;
pub mod session;
pub mod store;
pub mod summarize;
pub mod swebench;
pub mod templates;
pub mod tokenizer;
pub mod tools;
pub mod transcript;

pub use agent::{materialize_command, render_agent_prompt};
pub use agent_loop::{
    Agent, AgentRun, LoopConfig, ModelClient, ModelReply, ModelRequest, StreamEvent,
};
pub use anthropic::{AnthropicClient, AnthropicConfig, AnthropicStreamState};
pub use bench::{BenchmarkReport, BenchmarkScaffold, BenchmarkTask, run_benchmark};
pub use context::{
    CompactionAction, CompactionPlan, ContextBudget, ContextPlan, ContextSection, SectionKind,
    estimate_tokens, plan_compaction, truncate_middle,
};
pub use cost::{CostBreakdown, Usage, cost_per_success};
pub use evals::{Attempt, EvalReport, TaskReport, combinations, pass_at_k, pass_pow_k};
pub use gemini::{GeminiClient, GeminiConfig, GeminiStreamState};
pub use generation::{
    BlockDiffusionConfig, CachePolicy, CommitPolicy, CommitStep, EditPolicy, GenerationMode,
    GenerationRequest, GenerationTrace, InfillConfig, LengthPolicy, RemaskPolicy, SamplingConfig,
    StopPolicy, ToolCallDecision, ToolCallProposal, ToolProtocol, gate_tool_call,
};
pub use meta::{MetaReport, analyze, choose_hypothesis, hypothesis_candidates};
pub use metrics::{extract_all, extract_metric};
pub use model::{
    CampaignConfig, CampaignLedger, EventRecord, ExperimentRecord, ExperimentStatus, MemoryKind,
    MemoryRecord, MetricDirection, MetricPattern, MetricSpec, MutationRadius, ResearchMode,
    RsiConfig, SourceRecord, new_id, unix_now,
};
pub use model_profile::{
    CacheKind, CacheProfile, GenerationKind, ModelFeature, ModelProfile, PricingProfile,
    ReasoningMode, builtin_profile, builtin_profiles,
};
pub use paper::{evidence_candidates, ingest_text, read_source, source_brief};
pub use provider::{
    CurlTransport, EndpointPreset, HttpTransport, OpenAiCompatibleClient, OpenAiCompatibleConfig,
    StreamAccumulator, endpoint_presets, parse_chat_response, parse_sse_body, parse_sse_data,
    parse_sse_line, sse_data,
};
pub use report::markdown_report;
pub use runner::{CommandOutcome, Diagnostic, execute_shell, run_many, run_next, validate_config};
pub use sandbox::{
    ProcessSandbox, Sandbox, SandboxIsolation, SandboxOutput, SandboxPolicy, SandboxRequest,
    ShellExecutor, shell_tool_spec,
};
#[cfg(target_os = "macos")]
pub use sandbox::{SeatbeltSandbox, seatbelt_profile};
pub use session::{EndReason, Event, EventKind, SessionLog};
pub use store::{CampaignStore, discover_campaigns};
pub use summarize::{ModelSummarizer, Summarizer};
pub use swebench::{
    OutcomeRecord, PatchRun, PatchRunner, RecordedOutcomes, SweBenchGrade, SweBenchPrediction,
    SweBenchReport, SweBenchTask, TestOutcome, load_outcomes, load_outcomes_file, load_predictions,
    load_predictions_file, load_tasks, load_tasks_file, run_swebench,
};
pub use templates::{default_config, program_markdown, slugify};
pub use tokenizer::{HeuristicCounter, TokenCounter};
pub use tools::{
    ApprovalDecision, Approver, AutoApprove, DenyAsk, Permission, ToolCall, ToolExecutor,
    ToolRegistry, ToolSpec, parse_tool_arguments,
};
pub use transcript::{Transcript, TranscriptItem};
