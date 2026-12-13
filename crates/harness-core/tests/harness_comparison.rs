//! Comparative scaffold ablation on a controlled synthetic suite.
//!
//! Same tasks, same scripted model policy, same pricing. The only variable is the scaffold:
//! - full: tools enabled, bounded retries, room for multi-turn evidence gathering;
//! - baseline: no tools, no retries, short turn budget.
//!
//! This is an ablation, not a leaderboard. It shows which harness mechanisms change task
//! outcomes and what they cost; it does not claim superiority over other production harnesses.

use harness_core::{
    ApprovalDecision, Approver, BenchmarkScaffold, BenchmarkTask, LoopConfig, ModelClient,
    ModelReply, ModelRequest, Permission, ToolCall, ToolExecutor, ToolRegistry, ToolSpec,
    TranscriptItem, Usage, builtin_profile, run_benchmark,
};

/// Model policy shared by both scaffolds. It only answers a tool-dependent task after it has
/// actually seen a tool result, so the scaffold's tool surface determines success.
struct EvidenceModel {
    answer: String,
    requires_tool: bool,
    tool_path: String,
    tool_rounds: usize,
    failures_left: usize,
    calls: usize,
}

fn usage() -> Usage {
    Usage {
        input_tokens: 1_000,
        cache_read_tokens: 9_000,
        cache_write_tokens: 0,
        output_tokens: 100,
    }
}

impl ModelClient for EvidenceModel {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        self.calls += 1;
        if self.failures_left > 0 {
            self.failures_left -= 1;
            return Err("transient model failure".into());
        }
        let saw_tool_results = request
            .transcript
            .items
            .iter()
            // Only successful results are evidence; a rejected or failed call teaches nothing.
            .filter(|item| matches!(item, TranscriptItem::ToolResult { ok: true, .. }))
            .count();
        if self.requires_tool && saw_tool_results < self.tool_rounds {
            return Ok(ModelReply {
                tool_calls: vec![ToolCall {
                    id: format!("call-{}", self.calls),
                    name: "read_file".into(),
                    arguments: serde_json::json!({"path": self.tool_path}),
                }],
                usage: usage(),
                ..ModelReply::default()
            });
        }
        Ok(ModelReply::text(self.answer.clone()).with_usage(usage()))
    }
}

struct FixtureExecutor {
    output: String,
}

impl ToolExecutor for FixtureExecutor {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        // Vary by call id so repeated observations are not exact duplicates.
        Ok(format!("{} [{}]", self.output, call.id))
    }
}

struct AllowAll;

impl Approver for AllowAll {
    fn approve(&mut self, _call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        ApprovalDecision::Approved
    }
}

struct AblationScaffold {
    full: bool,
}

fn meta_str(task: &BenchmarkTask, key: &str) -> String {
    task.metadata
        .get(key)
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .to_string()
}

fn meta_bool(task: &BenchmarkTask, key: &str) -> bool {
    task.metadata
        .get(key)
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
}

fn meta_usize(task: &BenchmarkTask, key: &str) -> usize {
    task.metadata
        .get(key)
        .and_then(|value| value.as_u64())
        .unwrap_or(0) as usize
}

impl BenchmarkScaffold for AblationScaffold {
    fn model(&mut self, task: &BenchmarkTask, _attempt: usize) -> Box<dyn ModelClient> {
        Box::new(EvidenceModel {
            answer: meta_str(task, "answer"),
            requires_tool: meta_bool(task, "requires_tool"),
            tool_path: meta_str(task, "tool_path"),
            tool_rounds: meta_usize(task, "tool_rounds").max(1),
            failures_left: meta_usize(task, "failures_left"),
            calls: 0,
        })
    }

    fn executor(&mut self, task: &BenchmarkTask) -> Box<dyn ToolExecutor> {
        Box::new(FixtureExecutor {
            output: meta_str(task, "tool_output"),
        })
    }

    fn tools(&mut self, _task: &BenchmarkTask) -> ToolRegistry {
        let mut tools = ToolRegistry::new();
        if self.full {
            tools.register(
                ToolSpec::new(
                    "read_file",
                    "Read a file",
                    serde_json::json!({"type": "object"}),
                )
                .with_permission(Permission::Allow),
            );
        }
        tools
    }

    fn approver(&mut self) -> Box<dyn Approver> {
        Box::new(AllowAll)
    }

    fn profile(&self, task: &BenchmarkTask) -> harness_core::ModelProfile {
        // Priced profile so cost per success is meaningful.
        let mut profile = builtin_profile("subq-savant-1.4").unwrap();
        if meta_bool(task, "compact") {
            // A small window makes the long-context task exercise compaction.
            profile.context_window = 2_000;
        }
        profile
    }

    fn loop_config(&self, task: &BenchmarkTask) -> LoopConfig {
        if meta_bool(task, "compact") {
            LoopConfig {
                max_turns: 10,
                max_retries: 2,
                reserve_output: 100,
                safety_margin: 0,
                compact_at: 0.5,
                compact_to: 0.3,
                max_cost: None,
                retry_backoff_ms: 0,
                // The scripted policy gathers evidence by re-reading one file; the repeat guard
                // would (correctly) cut that short, so it is off for this synthetic task.
                max_repeated_calls: 0,
                meter: false,
                finish_check: false,
                edit_guidance: false,
                plan_first: false,
                time_limit_secs: None,
            }
        } else if self.full {
            LoopConfig {
                max_turns: 6,
                max_retries: 2,
                reserve_output: 2_000,
                retry_backoff_ms: 0,
                ..LoopConfig::default()
            }
        } else {
            LoopConfig {
                max_turns: 3,
                max_retries: 0,
                reserve_output: 2_000,
                ..LoopConfig::default()
            }
        }
    }
}

fn suite() -> Vec<BenchmarkTask> {
    vec![
        BenchmarkTask::new("direct", "Answer 42.", ["42"])
            .with_metadata(serde_json::json!({"answer": "42"})),
        BenchmarkTask::new("tool-evidence", "Find the secret code.", ["7"]).with_metadata(
            serde_json::json!({
                "requires_tool": true,
                "tool_path": "secret.txt",
                "tool_output": "the secret code is 7",
                "answer": "7",
            }),
        ),
        BenchmarkTask::new("transient-failure", "Answer stable.", ["stable"])
            .with_metadata(serde_json::json!({"failures_left": 1, "answer": "stable"})),
        BenchmarkTask::new("impossible", "Name the unicorn.", ["unicorn"])
            .with_metadata(serde_json::json!({"answer": "42"})),
        BenchmarkTask::new(
            "long-context",
            "Gather six observations, then answer six.",
            ["six"],
        )
        .with_metadata(serde_json::json!({
            "requires_tool": true,
            "tool_rounds": 6,
            "tool_path": "ledger.txt",
            "tool_output": "detailed observation line with identifiers and state. ".repeat(20),
            "answer": "six",
            "compact": true,
        })),
    ]
}

#[test]
fn full_scaffold_beats_baseline_on_tool_and_reliability_tasks() {
    let tasks = suite();
    let full = run_benchmark(&tasks, 3, 3, &mut AblationScaffold { full: true });
    let baseline = run_benchmark(&tasks, 3, 3, &mut AblationScaffold { full: false });

    println!("\n=== FULL SCAFFOLD ===\n{}", full.markdown());
    println!("=== BASELINE SCAFFOLD ===\n{}", baseline.markdown());

    assert_eq!(full.eval.successes(), 12);
    assert_eq!(baseline.eval.successes(), 3);
    assert!(full.pass_at_k() > baseline.pass_at_k());
    assert!(full.pass_pow_k() > baseline.pass_pow_k());
    assert!(
        (full.pass_pow_k() - 0.8).abs() < 1e-9,
        "{}",
        full.pass_pow_k()
    );
    assert!((baseline.pass_pow_k() - 0.2).abs() < 1e-9);
    // A lost reply makes the whole price uncertain, even with a successful retry.
    for report in [&full, &baseline] {
        assert_eq!(report.cost_per_success(), None);
        assert_eq!(report.runs.iter().filter(|r| r.incomplete_usage).count(), 3);
        assert!(
            report
                .runs
                .iter()
                .all(|r| r.cost.is_none() == (r.task_id == "transient-failure"))
        );
        assert!(report.markdown().contains("lower bounds"));
    }

    let task = |report: &harness_core::BenchmarkReport, id: &str| {
        report
            .tasks()
            .iter()
            .find(|task| task.task_id == id)
            .unwrap()
            .successes()
    };

    // The tool surface flips a task that needs evidence.
    assert_eq!(task(&full, "tool-evidence"), 3);
    assert_eq!(task(&baseline, "tool-evidence"), 0);
    // A long-context task succeeds only with tools plus compaction.
    assert_eq!(task(&full, "long-context"), 3);
    assert_eq!(task(&baseline, "long-context"), 0);
    assert!(
        full.runs
            .iter()
            .any(|run| run.task_id == "long-context" && run.compactions > 0),
        "the long-context task must exercise compaction"
    );
    // Retries flip a transient failure.
    assert_eq!(task(&full, "transient-failure"), 3);
    assert_eq!(task(&baseline, "transient-failure"), 0);
    // A task neither scaffold can solve stays unsolved: the benchmark is not rigged.
    assert_eq!(task(&full, "impossible"), 0);
    assert_eq!(task(&baseline, "impossible"), 0);
    // A direct task is solved by both: the baseline is not a strawman.
    assert_eq!(task(&full, "direct"), 3);
    assert_eq!(task(&baseline, "direct"), 3);
}

#[test]
fn price_comparison_requires_a_fully_metered_suite() {
    let tasks: Vec<_> = suite()
        .into_iter()
        .filter(|task| task.metadata.get("failures_left").is_none())
        .collect();
    assert_eq!(tasks.len(), 4);
    let full = run_benchmark(&tasks, 3, 3, &mut AblationScaffold { full: true });
    let baseline = run_benchmark(&tasks, 3, 3, &mut AblationScaffold { full: false });
    assert_eq!(full.eval.successes(), 9);
    assert_eq!(baseline.eval.successes(), 3);
    assert!(
        full.cost_per_success().unwrap() < baseline.cost_per_success().unwrap(),
        "full ${:?} vs baseline ${:?}",
        full.cost_per_success(),
        baseline.cost_per_success()
    );
}
