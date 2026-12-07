//! SWE-bench Verified adapter: task loading, patch grading, and reporting.
//!
//! The public dataset is JSONL with capitalized fields and string-encoded test lists
//! (`"FAIL_TO_PASS": "[\"test_x\"]"`). Loading is pure and offline; executing tests needs a
//! [`PatchRunner`] backed by the real repository environment (checkout, dependencies, container),
//! which is the deployment-specific part.
//!
//! Official resolution rule: a prediction is resolved only when the patch is non-empty, every
//! `FAIL_TO_PASS` test passes, and every `PASS_TO_PASS` test still passes.

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize};

use crate::evals::{Attempt, EvalReport, TaskReport};

/// One SWE-bench instance, reduced to the fields the harness needs.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SweBenchTask {
    pub instance_id: String,
    pub repo: String,
    pub base_commit: String,
    pub problem_statement: String,
    pub fail_to_pass: Vec<String>,
    pub pass_to_pass: Vec<String>,
}

/// One model prediction.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SweBenchPrediction {
    pub instance_id: String,
    #[serde(default)]
    pub model_patch: String,
}

/// Test results for one instance after applying a patch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TestOutcome {
    pub passed: BTreeSet<String>,
    pub failed: BTreeSet<String>,
}

impl TestOutcome {
    pub fn from_results(results: impl IntoIterator<Item = (String, bool)>) -> Self {
        let mut outcome = Self::default();
        for (test, passed) in results {
            if passed {
                outcome.passed.insert(test);
            } else {
                outcome.failed.insert(test);
            }
        }
        outcome
    }

    pub fn is_passed(&self, test: &str) -> bool {
        self.passed.contains(test)
    }
}

/// Outcome of executing one patch, including the spend that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct PatchRun {
    pub outcome: TestOutcome,
    pub cost: f64,
    pub tokens: u64,
}

/// Applies a patch to a task environment and runs its tests.
///
/// A live implementation needs the repository at `base_commit`, its installed dependencies, and
/// a test command per instance - typically a container per task.
pub trait PatchRunner {
    fn run(&mut self, task: &SweBenchTask, patch: &str) -> Result<PatchRun, String>;
}

/// Per-instance verdict with enough detail to debug a failure.
#[derive(Clone, Debug, PartialEq)]
pub struct SweBenchGrade {
    pub instance_id: String,
    pub resolved: bool,
    pub empty_patch: bool,
    pub missing_fail_to_pass: Vec<String>,
    pub broken_pass_to_pass: Vec<String>,
    pub cost: f64,
    pub tokens: u64,
    pub error: Option<String>,
}

/// Aggregated SWE-bench results.
#[derive(Clone, Debug, PartialEq)]
pub struct SweBenchReport {
    pub eval: EvalReport,
    pub grades: Vec<SweBenchGrade>,
}

impl SweBenchReport {
    pub fn resolved(&self) -> usize {
        self.grades.iter().filter(|grade| grade.resolved).count()
    }

    pub fn instances(&self) -> usize {
        self.grades.len()
    }

    pub fn resolved_rate(&self) -> f64 {
        if self.grades.is_empty() {
            0.0
        } else {
            self.resolved() as f64 / self.grades.len() as f64
        }
    }

    pub fn cost_per_success(&self) -> Option<f64> {
        self.eval.cost_per_success()
    }

    pub fn markdown(&self) -> String {
        let mut out = String::from("| instance | resolved | missing F2P | broken P2P | cost |\n");
        out.push_str("|---|---:|---:|---:|---:|\n");
        for grade in &self.grades {
            out.push_str(&format!(
                "| {} | {} | {} | {} | ${:.4} |\n",
                grade.instance_id,
                if grade.resolved { "yes" } else { "no" },
                grade.missing_fail_to_pass.len(),
                grade.broken_pass_to_pass.len(),
                grade.cost,
            ));
        }
        out.push_str(&format!(
            "| **total** | {}/{} ({:.1}%) | | | {} |\n",
            self.resolved(),
            self.instances(),
            self.resolved_rate() * 100.0,
            self.cost_per_success()
                .map_or_else(|| "n/a".to_string(), |cost| format!("${cost:.4}/success")),
        ));
        out
    }
}

#[derive(Deserialize)]
struct RawTask {
    instance_id: String,
    repo: String,
    base_commit: String,
    problem_statement: String,
    #[serde(rename = "FAIL_TO_PASS", deserialize_with = "string_or_seq")]
    fail_to_pass: Vec<String>,
    #[serde(rename = "PASS_TO_PASS", deserialize_with = "string_or_seq")]
    pass_to_pass: Vec<String>,
}

/// The public dataset encodes test lists as JSON strings; accept both that and real arrays.
fn string_or_seq<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrSeq {
        String(String),
        Seq(Vec<String>),
    }
    match StringOrSeq::deserialize(deserializer)? {
        StringOrSeq::String(raw) => serde_json::from_str(&raw).map_err(serde::de::Error::custom),
        StringOrSeq::Seq(values) => Ok(values),
    }
}

/// Parse the SWE-bench Verified test-split JSONL.
pub fn load_tasks(jsonl: &str) -> Result<Vec<SweBenchTask>, String> {
    let mut tasks = Vec::new();
    for (line_number, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let raw: RawTask = serde_json::from_str(line)
            .map_err(|e| format!("parse task line {}: {e}", line_number + 1))?;
        tasks.push(SweBenchTask {
            instance_id: raw.instance_id,
            repo: raw.repo,
            base_commit: raw.base_commit,
            problem_statement: raw.problem_statement,
            fail_to_pass: raw.fail_to_pass,
            pass_to_pass: raw.pass_to_pass,
        });
    }
    Ok(tasks)
}

pub fn load_tasks_file(path: &std::path::Path) -> Result<Vec<SweBenchTask>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    load_tasks(&raw)
}

/// Parse a predictions JSONL file.
pub fn load_predictions(jsonl: &str) -> Result<Vec<SweBenchPrediction>, String> {
    let mut predictions = Vec::new();
    for (line_number, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        predictions.push(
            serde_json::from_str(line)
                .map_err(|e| format!("parse prediction line {}: {e}", line_number + 1))?,
        );
    }
    Ok(predictions)
}

pub fn load_predictions_file(path: &std::path::Path) -> Result<Vec<SweBenchPrediction>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    load_predictions(&raw)
}

/// A test outcome recorded outside the harness (e.g., by the official SWE-bench container run).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OutcomeRecord {
    pub instance_id: String,
    #[serde(default)]
    pub passed: Vec<String>,
    #[serde(default)]
    pub failed: Vec<String>,
    #[serde(default)]
    pub cost: f64,
    #[serde(default)]
    pub tokens: u64,
}

/// Parse recorded outcomes JSONL.
pub fn load_outcomes(jsonl: &str) -> Result<Vec<OutcomeRecord>, String> {
    let mut records = Vec::new();
    for (line_number, line) in jsonl.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        records.push(
            serde_json::from_str(line)
                .map_err(|e| format!("parse outcome line {}: {e}", line_number + 1))?,
        );
    }
    Ok(records)
}

pub fn load_outcomes_file(path: &std::path::Path) -> Result<Vec<OutcomeRecord>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    load_outcomes(&raw)
}

/// Serves pre-recorded outcomes, so predictions can be graded without re-running the benchmark
/// environments. Use when tests ran in the official container harness.
#[derive(Clone, Debug, Default)]
pub struct RecordedOutcomes {
    pub records: Vec<OutcomeRecord>,
}

impl PatchRunner for RecordedOutcomes {
    fn run(&mut self, task: &SweBenchTask, _patch: &str) -> Result<PatchRun, String> {
        let record = self
            .records
            .iter()
            .find(|record| record.instance_id == task.instance_id)
            .ok_or_else(|| format!("no recorded outcome for {}", task.instance_id))?;
        let outcome = TestOutcome::from_results(
            record
                .passed
                .iter()
                .map(|test| (test.clone(), true))
                .chain(record.failed.iter().map(|test| (test.clone(), false))),
        );
        Ok(PatchRun {
            outcome,
            cost: record.cost,
            tokens: record.tokens,
        })
    }
}

fn grade_with(
    task: &SweBenchTask,
    prediction: Option<&SweBenchPrediction>,
    run: Option<&PatchRun>,
) -> SweBenchGrade {
    let empty_patch = prediction.is_none_or(|prediction| prediction.model_patch.trim().is_empty());
    let Some(run) = run else {
        return SweBenchGrade {
            instance_id: task.instance_id.clone(),
            resolved: false,
            empty_patch,
            missing_fail_to_pass: task.fail_to_pass.clone(),
            broken_pass_to_pass: Vec::new(),
            cost: 0.0,
            tokens: 0,
            error: None,
        };
    };
    if empty_patch {
        return SweBenchGrade {
            instance_id: task.instance_id.clone(),
            resolved: false,
            empty_patch: true,
            missing_fail_to_pass: task.fail_to_pass.clone(),
            broken_pass_to_pass: Vec::new(),
            cost: run.cost,
            tokens: run.tokens,
            error: None,
        };
    }
    let outcome = &run.outcome;
    let missing_fail_to_pass: Vec<String> = task
        .fail_to_pass
        .iter()
        .filter(|test| !outcome.is_passed(test))
        .cloned()
        .collect();
    let broken_pass_to_pass: Vec<String> = task
        .pass_to_pass
        .iter()
        .filter(|test| !outcome.is_passed(test))
        .cloned()
        .collect();
    SweBenchGrade {
        instance_id: task.instance_id.clone(),
        resolved: missing_fail_to_pass.is_empty() && broken_pass_to_pass.is_empty(),
        empty_patch: false,
        missing_fail_to_pass,
        broken_pass_to_pass,
        cost: run.cost,
        tokens: run.tokens,
        error: None,
    }
}

/// Grade every task against its prediction, executing patches through `runner`.
pub fn run_swebench(
    tasks: &[SweBenchTask],
    predictions: &[SweBenchPrediction],
    runner: &mut dyn PatchRunner,
) -> SweBenchReport {
    let mut eval = EvalReport::new();
    let mut grades = Vec::new();
    for task in tasks {
        let prediction = predictions
            .iter()
            .find(|prediction| prediction.instance_id == task.instance_id);
        let grade = match prediction {
            Some(prediction) if !prediction.model_patch.trim().is_empty() => {
                match runner.run(task, &prediction.model_patch) {
                    Ok(run) => grade_with(task, Some(prediction), Some(&run)),
                    Err(error) => SweBenchGrade {
                        instance_id: task.instance_id.clone(),
                        resolved: false,
                        empty_patch: false,
                        missing_fail_to_pass: task.fail_to_pass.clone(),
                        broken_pass_to_pass: Vec::new(),
                        cost: 0.0,
                        tokens: 0,
                        error: Some(error),
                    },
                }
            }
            _ => grade_with(task, prediction, None),
        };
        let mut report = TaskReport::new(task.instance_id.clone());
        report.record(Attempt::new(grade.resolved, grade.cost, grade.tokens));
        eval.push(report);
        grades.push(grade);
    }
    SweBenchReport { eval, grades }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TASKS: &str = r#"
{"instance_id":"django__django-11099","repo":"django/django","base_commit":"abc123","problem_statement":"Fix the validator.","FAIL_TO_PASS":"[\"tests/test_a.py::test_fix\"]","PASS_TO_PASS":"[\"tests/test_a.py::test_old\"]"}
{"instance_id":"sympy__sympy-20590","repo":"sympy/sympy","base_commit":"def456","problem_statement":"Symbol equality is wrong.","FAIL_TO_PASS":["test_eq"],"PASS_TO_PASS":["test_basic","test_hash"]}
"#;

    struct FixtureRunner {
        outcomes: Vec<(String, PatchRun)>,
        calls: Vec<(String, String)>,
    }

    impl PatchRunner for FixtureRunner {
        fn run(&mut self, task: &SweBenchTask, patch: &str) -> Result<PatchRun, String> {
            self.calls
                .push((task.instance_id.clone(), patch.to_string()));
            self.outcomes
                .iter()
                .find(|(id, _)| id == &task.instance_id)
                .map(|(_, run)| run.clone())
                .ok_or_else(|| format!("no fixture for {}", task.instance_id))
        }
    }

    fn run(tests: &[(&str, bool)], cost: f64, tokens: u64) -> PatchRun {
        PatchRun {
            outcome: TestOutcome::from_results(
                tests
                    .iter()
                    .map(|(name, passed)| ((*name).to_string(), *passed)),
            ),
            cost,
            tokens,
        }
    }

    #[test]
    fn loads_tasks_with_both_test_list_encodings() {
        let tasks = load_tasks(TASKS).unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].fail_to_pass, vec!["tests/test_a.py::test_fix"]);
        assert_eq!(tasks[0].pass_to_pass, vec!["tests/test_a.py::test_old"]);
        assert_eq!(tasks[1].fail_to_pass, vec!["test_eq"]);
        assert_eq!(tasks[1].pass_to_pass, vec!["test_basic", "test_hash"]);
    }

    #[test]
    fn rejects_malformed_jsonl_with_a_line_number() {
        let error = load_tasks("{\"instance_id\":\"x\"}\n").unwrap_err();
        assert!(error.contains("line 1"), "{error}");
    }

    #[test]
    fn grades_resolved_and_unresolved_cases() {
        let tasks = load_tasks(TASKS).unwrap();
        let resolved = grade_with(
            &tasks[0],
            Some(&SweBenchPrediction {
                instance_id: tasks[0].instance_id.clone(),
                model_patch: "diff --git a b".into(),
            }),
            Some(&run(
                &[
                    ("tests/test_a.py::test_fix", true),
                    ("tests/test_a.py::test_old", true),
                ],
                0.2,
                50,
            )),
        );
        assert!(resolved.resolved);

        let missing = grade_with(
            &tasks[0],
            Some(&SweBenchPrediction {
                instance_id: tasks[0].instance_id.clone(),
                model_patch: "diff".into(),
            }),
            Some(&run(
                &[
                    ("tests/test_a.py::test_fix", false),
                    ("tests/test_a.py::test_old", true),
                ],
                0.2,
                50,
            )),
        );
        assert!(!missing.resolved);
        assert_eq!(
            missing.missing_fail_to_pass,
            vec!["tests/test_a.py::test_fix"]
        );

        let regressed = grade_with(
            &tasks[1],
            Some(&SweBenchPrediction {
                instance_id: tasks[1].instance_id.clone(),
                model_patch: "diff".into(),
            }),
            Some(&run(
                &[
                    ("test_eq", true),
                    ("test_basic", true),
                    ("test_hash", false),
                ],
                0.2,
                50,
            )),
        );
        assert!(!regressed.resolved);
        assert_eq!(regressed.broken_pass_to_pass, vec!["test_hash"]);
    }

    #[test]
    fn empty_or_missing_predictions_are_unresolved_without_running() {
        let tasks = load_tasks(TASKS).unwrap();
        let mut runner = FixtureRunner {
            outcomes: Vec::new(),
            calls: Vec::new(),
        };
        let predictions = vec![SweBenchPrediction {
            instance_id: tasks[0].instance_id.clone(),
            model_patch: "   ".into(),
        }];
        let report = run_swebench(&tasks, &predictions, &mut runner);
        assert_eq!(report.instances(), 2);
        assert_eq!(report.resolved(), 0);
        assert!(report.grades.iter().all(|grade| grade.empty_patch));
        assert!(runner.calls.is_empty(), "no patch should be executed");
    }

    #[test]
    fn runs_predictions_and_aggregates_cost() {
        let tasks = load_tasks(TASKS).unwrap();
        let predictions = vec![
            SweBenchPrediction {
                instance_id: tasks[0].instance_id.clone(),
                model_patch: "patch-a".into(),
            },
            SweBenchPrediction {
                instance_id: tasks[1].instance_id.clone(),
                model_patch: "patch-b".into(),
            },
        ];
        let mut runner = FixtureRunner {
            outcomes: vec![
                (
                    tasks[0].instance_id.clone(),
                    run(
                        &[
                            ("tests/test_a.py::test_fix", true),
                            ("tests/test_a.py::test_old", true),
                        ],
                        0.25,
                        100,
                    ),
                ),
                (
                    tasks[1].instance_id.clone(),
                    run(
                        &[
                            ("test_eq", false),
                            ("test_basic", true),
                            ("test_hash", true),
                        ],
                        0.5,
                        200,
                    ),
                ),
            ],
            calls: Vec::new(),
        };
        let report = run_swebench(&tasks, &predictions, &mut runner);
        assert_eq!(runner.calls.len(), 2);
        assert_eq!(report.resolved(), 1);
        assert!((report.resolved_rate() - 0.5).abs() < 1e-9);
        assert!((report.cost_per_success().unwrap() - 0.75).abs() < 1e-9);
        let table = report.markdown();
        assert!(table.contains("django__django-11099"));
        assert!(table.contains("1/2 (50.0%)"));
    }

    #[test]
    fn runner_errors_become_unresolved_grades() {
        let tasks = load_tasks(TASKS).unwrap();
        let predictions = vec![SweBenchPrediction {
            instance_id: tasks[0].instance_id.clone(),
            model_patch: "patch".into(),
        }];
        let mut runner = FixtureRunner {
            outcomes: Vec::new(),
            calls: Vec::new(),
        };
        let report = run_swebench(&tasks, &predictions, &mut runner);
        assert_eq!(report.resolved(), 0);
        assert!(report.grades[0].error.is_some());
    }

    #[test]
    fn loads_predictions() {
        let predictions = load_predictions(
            r#"{"instance_id":"a","model_patch":"p","model_name_or_path":"m"}
{"instance_id":"b"}"#,
        )
        .unwrap();
        assert_eq!(predictions.len(), 2);
        assert_eq!(predictions[0].model_patch, "p");
        assert_eq!(predictions[1].model_patch, "");
    }

    #[test]
    fn grades_recorded_outcomes_without_an_environment() {
        let tasks = load_tasks(TASKS).unwrap();
        let predictions = vec![SweBenchPrediction {
            instance_id: tasks[0].instance_id.clone(),
            model_patch: "patch".into(),
        }];
        let records = load_outcomes(
            r#"{"instance_id":"django__django-11099","passed":["tests/test_a.py::test_fix","tests/test_a.py::test_old"],"cost":0.1,"tokens":10}"#,
        )
        .unwrap();
        let mut runner = RecordedOutcomes { records };
        let report = run_swebench(&tasks[..1], &predictions, &mut runner);
        assert_eq!(report.resolved(), 1);
        assert!((report.cost_per_success().unwrap() - 0.1).abs() < 1e-9);
    }
}
