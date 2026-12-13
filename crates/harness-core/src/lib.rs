#![forbid(unsafe_code)]

pub mod agent;
pub mod agent_loop;
pub mod anthropic;
pub mod bench;
pub mod chatgpt_auth;
pub mod claude_hooks;
pub mod connect;
pub mod context;
mod context_recovery;
pub mod cost;
mod edit_guidance;
pub mod evals;
pub mod evolve;
pub mod gemini;
pub mod generation;
pub mod harness_config;
pub mod improvement;
pub mod memory;
pub mod meta;
pub mod metrics;
pub mod model;
pub mod model_profile;
pub mod paper;
pub mod policy;
pub mod provider;
pub mod report;
pub mod responses;
pub mod runner;
pub mod sandbox;
pub mod session;
pub mod skills;
pub mod store;
pub mod summarize;
pub mod swebench;
pub mod templates;
pub mod text_tools;
pub mod tokenizer;
pub mod toolkit;
pub mod tools;
pub mod transcript;
pub mod workspace;

pub use agent::{materialize_command, render_agent_prompt};
pub use agent_loop::{
    Agent, AgentRun, CancelToken, LoopConfig, LoopHooks, MAX_VERIFY_ROUNDS, ModelClient,
    ModelReply, ModelRequest, Review, Steering, StreamEvent, append_usage_ledger,
    append_usage_report, backoff_delay, is_retryable_error, parse_context_edit, read_usage_ledger,
    read_usage_report, validate_context,
};
pub use anthropic::{AnthropicClient, AnthropicConfig, AnthropicStreamState};
pub use bench::{BenchmarkReport, BenchmarkScaffold, BenchmarkTask, run_benchmark};
pub use connect::{DemoClient, EndpointSpec};
pub use context::{
    CompactionAction, CompactionPlan, ContextBudget, ContextPlan, ContextSection, SectionKind,
    estimate_tokens, plan_compaction, truncate_middle,
};
pub use cost::{CostBreakdown, Usage, UsageReport, cost_per_success};
pub use evals::{Attempt, EvalReport, TaskReport, combinations, pass_at_k, pass_pow_k};
pub use evolve::{
    CandidateScore, RunRecord, SuiteTask, frontier_markdown, load_suite, pareto_front,
};
pub use gemini::{GeminiClient, GeminiConfig, GeminiStreamState};
pub use generation::{
    BlockDiffusionConfig, CachePolicy, CommitPolicy, CommitStep, EditPolicy, GenerationMode,
    GenerationRequest, GenerationTrace, InfillConfig, LengthPolicy, RemaskPolicy, SamplingConfig,
    StopPolicy, ToolCallDecision, ToolCallProposal, ToolProtocol, gate_tool_call,
};
pub use harness_config::{
    BashExecutor, CustomTool, HarnessConfig, HarnessMode, Hooks, PluginRuntime, bash_tool_spec,
    environment_snapshot, referenced_files,
};
pub use memory::{
    MemoryIndex, MemoryTool, memory_note, recall, recall_id, recall_tool_spec, render_session,
    save_session,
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
pub use policy::{
    PolicyApprover, PolicyRule, RuleEffect, call_subject, default_deny_rules, is_read_only_command,
};
pub use provider::{
    CurlTransport, EndpointPreset, HttpTransport, OpenAiCompatibleClient, OpenAiCompatibleConfig,
    Protocol, StreamAccumulator, effort_fallback, endpoint_presets, parse_chat_response,
    parse_sse_body, parse_sse_data, parse_sse_line, sse_data, supported_efforts,
};
pub use report::markdown_report;
pub use runner::{CommandOutcome, Diagnostic, execute_shell, run_many, run_next, validate_config};
pub use sandbox::{
    ProcessSandbox, Sandbox, SandboxIsolation, SandboxOutput, SandboxPolicy, SandboxRequest,
    ShellExecutor, best_sandbox, shell_tool_spec,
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
pub use toolkit::{
    CODING_SYSTEM_PROMPT, PASSTHROUGH_ENV, ShellBackend, ToolkitOptions, coding_toolkit, safe_env,
};
pub use tools::{
    ApprovalDecision, Approver, AutoApprove, DenyAsk, Permission, ToolCall, ToolExecutor,
    ToolRegistry, ToolRouter, ToolSpec, parse_tool_arguments,
};
pub use transcript::{Transcript, TranscriptItem};
pub use workspace::{
    TodoItem, TodoStatus, WorkspaceTools, glob_to_regex, render_todos, workspace_tool_specs,
};
