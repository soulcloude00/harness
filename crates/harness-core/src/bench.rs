//! Benchmark runner.
//!
//! Executes a task suite through the real [`crate::agent_loop::Agent`] and aggregates the
//! results with [`crate::evals`]: pass@k (capability), pass^k (reliability), tokens, total cost,
//! and cost per successful task.
//!
//! A benchmark is always a (model, scaffold, task) triple. The runner makes the scaffold an
//! explicit input through [`BenchmarkScaffold`], so two harness configurations can be compared on
//! identical tasks and scripted models - the ablation methodology the harness research
//! recommends. It is not a leaderboard: numbers are only comparable within one task suite.

use serde::{Deserialize, Serialize};

use crate::agent_loop::{Agent, LoopConfig, ModelClient};
use crate::evals::{Attempt, EvalReport, TaskReport};
use crate::model_profile::ModelProfile;
use crate::session::{EndReason, EventKind};
use crate::tools::{Approver, DenyAsk, ToolExecutor, ToolRegistry};

/// One benchmark task.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkTask {
    pub id: String,
    pub prompt: String,
    /// Substrings the final answer must contain (case-insensitive) to count as solved.
    pub expected: Vec<String>,
    /// Scaffold-specific fixtures (tool output, reference answer, fault injection, ...).
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl BenchmarkTask {
    pub fn new(
        id: impl Into<String>,
        prompt: impl Into<String>,
        expected: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            id: id.into(),
            prompt: prompt.into(),
            expected: expected.into_iter().map(Into::into).collect(),
            metadata: serde_json::Value::Null,
        }
    }

    pub fn with_metadata(mut self, metadata: serde_json::Value) -> Self {
        self.metadata = metadata;
        self
    }

    /// A task is solved only when every expected substring appears.
    pub fn is_solved(&self, answer: &str) -> bool {
        let answer = answer.to_lowercase();
        !self.expected.is_empty()
            && self
                .expected
                .iter()
                .all(|needle| answer.contains(&needle.to_lowercase()))
    }
}

/// Everything the runner needs to instantiate a harness for one attempt.
///
/// Implementations are responsible for giving every attempt a *fresh* model, executor, and tool
/// registry so runs are independent.
pub trait BenchmarkScaffold {
    fn model(&mut self, task: &BenchmarkTask, attempt: usize) -> Box<dyn ModelClient>;
    fn executor(&mut self, task: &BenchmarkTask) -> Box<dyn ToolExecutor>;
    fn tools(&mut self, task: &BenchmarkTask) -> ToolRegistry;
    fn approver(&mut self) -> Box<dyn Approver> {
        Box::new(DenyAsk)
    }
    fn profile(&self, _task: &BenchmarkTask) -> ModelProfile {
        crate::model_profile::generic_autoregressive()
    }
    fn loop_config(&self, _task: &BenchmarkTask) -> LoopConfig {
        LoopConfig::default()
    }
    fn system_prompt(&self) -> &str {
        "You are a careful agent. Use tools when they are available."
    }
}

/// One raw attempt, kept alongside the aggregates so a result can be audited.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkRun {
    pub task_id: String,
    pub attempt: usize,
    pub solved: bool,
    pub end: EndReason,
    pub turns: usize,
    pub compactions: usize,
    pub tokens: u64,
    pub cost: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub incomplete_usage: bool,
}

/// Aggregated results of one benchmark run.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkReport {
    /// The k used for pass@k / pass^k.
    pub k: usize,
    pub eval: EvalReport,
    #[serde(default)]
    pub runs: Vec<BenchmarkRun>,
}

impl BenchmarkReport {
    pub fn tasks(&self) -> &[TaskReport] {
        &self.eval.tasks
    }

    pub fn pass_at_k(&self) -> f64 {
        self.eval.mean_pass_at_k(self.k)
    }

    pub fn pass_pow_k(&self) -> f64 {
        self.eval.mean_pass_pow_k(self.k)
    }

    pub fn cost_per_success(&self) -> Option<f64> {
        self.eval.cost_per_success()
    }

    /// Markdown table with per-task metrics and a totals row.
    pub fn markdown(&self) -> String {
        let price = |cost: Option<f64>| {
            cost.map_or_else(|| "n/a".to_string(), |cost| format!("${cost:.4}"))
        };
        let tokens = |count: u64, partial: bool| {
            if partial {
                format!("{count}+")
            } else {
                count.to_string()
            }
        };
        let mut out = format!(
            "| task | runs | solved | pass@{} | pass^{} | tokens | cost | $/success |\n",
            self.k, self.k
        );
        out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|\n");
        for task in &self.eval.tasks {
            out.push_str(&format!(
                "| {} | {} | {} | {:.1}% | {:.1}% | {} | {} | {} |\n",
                task.task_id,
                task.runs(),
                task.successes(),
                task.pass_at_k(self.k) * 100.0,
                task.pass_pow_k(self.k) * 100.0,
                tokens(task.total_tokens(), task.incomplete_usage()),
                price(task.known_cost()),
                price(task.cost_per_success()),
            ));
        }
        out.push_str(&format!(
            "| **total** | {} | {} | {:.1}% | {:.1}% | {} | {} | {} |\n",
            self.eval.runs(),
            self.eval.successes(),
            self.pass_at_k() * 100.0,
            self.pass_pow_k() * 100.0,
            tokens(self.eval.total_tokens(), self.eval.incomplete_usage()),
            price(self.eval.known_cost()),
            price(self.cost_per_success()),
        ));
        if self.eval.incomplete_usage() {
            out.push_str(
                "\nToken counts marked + are lower bounds because some usage was missing.\n",
            );
        }
        out
    }
}

/// Run every task `repeats` times through `scaffold` and aggregate.
pub fn run_benchmark<S: BenchmarkScaffold>(
    tasks: &[BenchmarkTask],
    repeats: usize,
    k: usize,
    scaffold: &mut S,
) -> BenchmarkReport {
    let mut eval = EvalReport::new();
    let mut runs = Vec::new();
    for task in tasks {
        let mut report = TaskReport::new(task.id.clone());
        for attempt in 1..=repeats.max(1) {
            let mut model = scaffold.model(task, attempt);
            let mut executor = scaffold.executor(task);
            let mut approver = scaffold.approver();
            let tools = scaffold.tools(task);
            let profile = scaffold.profile(task);
            let config = scaffold.loop_config(task);
            let run = {
                let mut agent = Agent::new(
                    profile,
                    config,
                    &tools,
                    model.as_mut(),
                    executor.as_mut(),
                    approver.as_mut(),
                );
                agent.run(&task.prompt, scaffold.system_prompt())
            };
            let solved = run.end == EndReason::Completed && task.is_solved(&run.final_text);
            let incomplete_usage = run.session.incomplete_usage() || run.usage.total() == 0;
            let cost = run
                .cost
                .filter(|_| !incomplete_usage)
                .map(|cost| cost.total);
            let tokens = run.usage.total();
            report.record(Attempt {
                solved,
                cost,
                tokens,
                incomplete_usage,
            });
            runs.push(BenchmarkRun {
                task_id: task.id.clone(),
                attempt,
                solved,
                end: run.end,
                turns: run.turns,
                compactions: run
                    .session
                    .events
                    .iter()
                    .filter(|event| matches!(event.kind, EventKind::Compaction { .. }))
                    .count(),
                tokens,
                cost,
                incomplete_usage,
            });
        }
        eval.push(report);
    }
    BenchmarkReport { k, eval, runs }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_loop::{ModelReply, ModelRequest};
    use crate::tools::ToolCall;

    struct AlwaysAnswer {
        answer: String,
    }

    impl ModelClient for AlwaysAnswer {
        fn complete(&mut self, _request: &ModelRequest) -> Result<ModelReply, String> {
            Ok(ModelReply::text(self.answer.clone()))
        }
    }

    struct NoTools;

    impl ToolExecutor for NoTools {
        fn execute(&mut self, _call: &ToolCall) -> Result<String, String> {
            Err("no tools in this scaffold".into())
        }
    }

    struct EchoScaffold {
        answer: String,
    }

    impl BenchmarkScaffold for EchoScaffold {
        fn model(&mut self, _task: &BenchmarkTask, _attempt: usize) -> Box<dyn ModelClient> {
            Box::new(AlwaysAnswer {
                answer: self.answer.clone(),
            })
        }

        fn executor(&mut self, _task: &BenchmarkTask) -> Box<dyn ToolExecutor> {
            Box::new(NoTools)
        }

        fn tools(&mut self, _task: &BenchmarkTask) -> ToolRegistry {
            ToolRegistry::new()
        }

        fn loop_config(&self, _task: &BenchmarkTask) -> LoopConfig {
            LoopConfig {
                max_turns: 2,
                ..LoopConfig::default()
            }
        }
    }

    fn suite() -> Vec<BenchmarkTask> {
        vec![
            BenchmarkTask::new("solve", "say ok", ["OK"]),
            BenchmarkTask::new("fail", "say ok", ["never"]),
        ]
    }

    #[test]
    fn task_matching_is_case_insensitive_and_requires_all_needles() {
        let task = BenchmarkTask::new("t", "p", ["Alpha", "beta"]);
        assert!(task.is_solved("alpha and BETA"));
        assert!(!task.is_solved("alpha only"));
        assert!(!BenchmarkTask::new("t", "p", Vec::<String>::new()).is_solved(""));
    }

    #[test]
    fn runner_executes_and_aggregates() {
        let mut scaffold = EchoScaffold {
            answer: "ok".into(),
        };
        let report = run_benchmark(&suite(), 3, 2, &mut scaffold);
        assert_eq!(report.tasks().len(), 2);
        assert_eq!(report.tasks()[0].runs(), 3);
        assert_eq!(report.tasks()[0].successes(), 3);
        assert_eq!(report.tasks()[1].successes(), 0);
        assert_eq!(report.runs.len(), 6);
        assert!(report.runs.iter().any(|run| run.solved));
        assert!(report.runs.iter().all(|run| run.compactions == 0));
        assert!((report.pass_at_k() - 0.5).abs() < 1e-9);
        assert!((report.pass_pow_k() - 0.5).abs() < 1e-9);
        assert!(report.eval.incomplete_usage());
        assert_eq!(report.eval.known_cost(), None);
        assert_eq!(report.cost_per_success(), None);

        let table = report.markdown();
        assert!(table.contains("| solve |"));
        assert!(table.contains("0+ | n/a | n/a |"));
        assert!(!table.contains("$0.0000"));
        assert!(table.contains("pass^2"));
        assert!(table.contains("**total**"));
    }
}
