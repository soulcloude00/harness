//! Harness search (Meta-Harness, arXiv 2603.28052): the data side.
//!
//! A suite of tasks with executable checks, per-candidate scores, and a Pareto frontier over
//! success and spend. The search loop itself (proposer agent, sandboxed evaluation) lives in the
//! CLI; this module stays pure so it can be tested without a model.
//!
//! Rules carried over from the paper:
//! - the evaluator writes scores; the proposer only reads them;
//! - the proposer sees raw traces, not summaries (summaries did not help in their ablation);
//! - candidates are selected on the search split only; the test split is run once at the end;
//! - the result is a frontier, not a single scalar.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::evals::{pass_at_k, pass_pow_k};

/// One task: files to create, a prompt, and a shell check that exits 0 on success.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SuiteTask {
    pub id: String,
    pub prompt: String,
    /// Workspace files to create before the run, path -> content.
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    /// When supplied, only these relative files are transferred to a pristine check workspace.
    /// This lets a suite expose tests for development without letting edits change the judge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editable_files: Option<Vec<String>>,
    /// Shell command run in the workspace after the agent finishes; exit 0 means solved.
    pub check: String,
    /// `search` (used for selection) or `test` (held out until the end).
    #[serde(default = "default_split")]
    pub split: String,
}

fn default_split() -> String {
    "search".into()
}

/// Load a JSONL suite. Blank lines and lines starting with `//` are ignored.
pub fn load_suite(path: &Path) -> Result<Vec<SuiteTask>, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    parse_suite(path, &text)
}

/// Validate a suite before it is saved or any agent is started.
pub fn parse_suite(path: &Path, text: &str) -> Result<Vec<SuiteTask>, String> {
    let mut tasks = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let task: SuiteTask = serde_json::from_str(line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), number + 1))?;
        if task.split != "search" && task.split != "test" {
            return Err(format!(
                "{}:{}: split must be `search` or `test`",
                path.display(),
                number + 1
            ));
        }
        // IDs become trace and check filenames. Reject aliases even on case-insensitive disks.
        if task.id.is_empty()
            || task.id.len() > 160
            || task.id.starts_with('.')
            || !task
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err(format!(
                "{}:{}: invalid task id",
                path.display(),
                number + 1
            ));
        }
        if task.check.trim().is_empty() {
            return Err(format!("task {}: empty check", task.id));
        }
        for file in task
            .files
            .keys()
            .chain(task.editable_files.iter().flatten())
        {
            if file.contains(['\\', '\0', ':'])
                || file.split('/').any(|part| matches!(part, "" | "." | ".."))
            {
                return Err(format!(
                    "task {}: file path `{file}` escapes the workspace",
                    task.id
                ));
            }
        }
        tasks.push(task);
    }
    let mut ids: Vec<_> = tasks
        .iter()
        .map(|task| task.id.to_ascii_lowercase())
        .collect();
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("task ids must be unique".into());
    }
    Ok(tasks)
}

/// One run of one task.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RunRecord {
    pub task: String,
    pub run: usize,
    pub passed: bool,
    pub end: String,
    pub turns: usize,
    pub tokens: u64,
    /// A lower bound when usage was missing or a model response was lost.
    #[serde(default)]
    pub incomplete_usage: bool,
    pub cost: Option<f64>,
    pub seconds: f64,
    /// Trace file, relative to the candidate directory.
    pub trace: String,
}

impl RunRecord {
    pub fn metered(&self) -> bool {
        self.tokens > 0 && !self.incomplete_usage
    }
}

/// Evaluator-written scores for one candidate on one split.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CandidateScore {
    pub candidate: String,
    pub split: String,
    pub runs: Vec<RunRecord>,
}

impl CandidateScore {
    pub fn attempts(&self) -> usize {
        self.runs.len()
    }

    pub fn solves(&self) -> usize {
        self.runs.iter().filter(|run| run.passed).count()
    }

    /// Mean per-run success.
    pub fn pass_rate(&self) -> f64 {
        if self.runs.is_empty() {
            return 0.0;
        }
        self.solves() as f64 / self.attempts() as f64
    }

    fn by_task(&self) -> BTreeMap<&str, (usize, usize)> {
        let mut map: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for run in &self.runs {
            let entry = map.entry(run.task.as_str()).or_default();
            entry.0 += 1;
            entry.1 += usize::from(run.passed);
        }
        map
    }

    /// Mean over tasks of pass@k with k = runs per task.
    pub fn pass_at_k(&self) -> f64 {
        mean(self.by_task().values().map(|(n, c)| pass_at_k(*n, *c, *n)))
    }

    /// Mean over tasks of pass^k (all k runs succeed): reliability.
    pub fn pass_pow_k(&self) -> f64 {
        mean(self.by_task().values().map(|(n, c)| pass_pow_k(*n, *c, *n)))
    }

    pub fn tokens(&self) -> u64 {
        self.runs.iter().map(|run| run.tokens).sum()
    }

    /// Only complete token totals can establish an efficiency win.
    pub fn metered_tokens(&self) -> Option<u64> {
        (!self.runs.is_empty() && self.runs.iter().all(RunRecord::metered)).then(|| self.tokens())
    }

    pub fn cost(&self) -> Option<f64> {
        self.metered_tokens()?;
        self.runs.iter().map(|run| run.cost).sum()
    }

    pub fn seconds(&self) -> f64 {
        self.runs.iter().map(|run| run.seconds).sum()
    }

    /// Tokens per solved run. None for missing usage or zero solves.
    pub fn tokens_per_success(&self) -> Option<f64> {
        let solved = self.solves();
        let total = self.metered_tokens()?;
        (solved > 0).then(|| total as f64 / solved as f64)
    }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if count == 0 { 0.0 } else { sum / count as f64 }
}

fn token_rank(score: &CandidateScore) -> u64 {
    score.metered_tokens().unwrap_or(u64::MAX)
}

/// Candidates not dominated on (higher pass rate, fewer tokens). Ties keep both.
/// An unmetered result cannot displace a measured one on token usage.
pub fn pareto_front(scores: &[CandidateScore]) -> Vec<String> {
    let dominated = |a: &CandidateScore| {
        scores.iter().any(|b| {
            b.candidate != a.candidate
                && b.pass_rate() >= a.pass_rate()
                && token_rank(b) <= token_rank(a)
                && (b.pass_rate() > a.pass_rate() || token_rank(b) < token_rank(a))
        })
    };
    scores
        .iter()
        .filter(|score| !dominated(score))
        .map(|score| score.candidate.clone())
        .collect()
}

/// The frontier table the proposer and the operator read.
pub fn frontier_markdown(scores: &[CandidateScore], notes: &BTreeMap<String, String>) -> String {
    let front = pareto_front(scores);
    let mut sorted: Vec<&CandidateScore> = scores.iter().collect();
    sorted.sort_by(|a, b| {
        b.pass_rate()
            .total_cmp(&a.pass_rate())
            .then_with(|| token_rank(a).cmp(&token_rank(b)))
    });
    let mut out = String::from(
        "| candidate | frontier | pass | pass^k | runs | tokens | tokens/solve | cost | notes |\n\
         |---|:-:|---:|---:|---:|---:|---:|---:|---|\n",
    );
    for score in sorted {
        out.push_str(&format!(
            "| {} | {} | {:.0}% | {:.0}% | {} | {} | {} | {} | {} |\n",
            score.candidate,
            if front.contains(&score.candidate) {
                "★"
            } else {
                ""
            },
            score.pass_rate() * 100.0,
            score.pass_pow_k() * 100.0,
            score.attempts(),
            score
                .metered_tokens()
                .map_or_else(|| "—".into(), |t| t.to_string()),
            score
                .tokens_per_success()
                .map_or_else(|| "—".to_string(), |t| format!("{t:.0}")),
            score
                .cost()
                .map_or_else(|| "—".to_string(), |c| format!("${c:.4}")),
            notes
                .get(&score.candidate)
                .map(|note| note.replace('|', "/").replace('\n', " "))
                .unwrap_or_default()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(task: &str, passed: bool, tokens: u64) -> RunRecord {
        RunRecord {
            task: task.into(),
            run: 0,
            passed,
            end: "completed".into(),
            turns: 1,
            tokens,
            incomplete_usage: false,
            cost: None,
            seconds: 1.0,
            trace: String::new(),
        }
    }

    fn score(id: &str, runs: Vec<RunRecord>) -> CandidateScore {
        CandidateScore {
            candidate: id.into(),
            split: "search".into(),
            runs,
        }
    }

    #[test]
    fn scores_reliability_and_efficiency() {
        let s = score(
            "c",
            vec![
                run("a", true, 100),
                run("a", true, 100),
                run("b", true, 100),
                run("b", false, 300),
            ],
        );
        assert!((s.pass_rate() - 0.75).abs() < 1e-9);
        assert!((s.pass_at_k() - 1.0).abs() < 1e-9);
        assert!((s.pass_pow_k() - 0.5).abs() < 1e-9);
        assert_eq!(s.tokens(), 600);
        assert_eq!(s.tokens_per_success(), Some(200.0));
        assert_eq!(s.cost(), None);
    }

    #[test]
    fn missing_usage_is_not_an_efficiency_win() {
        let a = score("known", vec![run("a", true, 200), run("b", true, 500)]);
        let mut b = score("unknown", vec![run("a", true, 100), run("b", true, 0)]);
        assert_eq!(b.metered_tokens(), None);
        b.runs[1].tokens = 10;
        b.runs[1].incomplete_usage = true;
        assert_eq!(b.metered_tokens(), None);
        assert_eq!(b.tokens_per_success(), None);
        assert_eq!(b.cost(), None);
        assert_eq!(pareto_front(&[a, b]), ["known"]);
    }

    #[test]
    fn frontier_keeps_non_dominated_candidates() {
        let scores = vec![
            score("accurate", vec![run("a", true, 900), run("b", true, 900)]),
            score("cheap", vec![run("a", true, 100), run("b", false, 100)]),
            score("worse", vec![run("a", true, 900), run("b", false, 900)]),
        ];
        assert_eq!(pareto_front(&scores), vec!["accurate", "cheap"]);
        let table = frontier_markdown(&scores, &BTreeMap::new());
        assert!(table.contains("| accurate | ★ | 100% |"));
        assert!(table.contains("| worse |  | 50% |"));
    }

    #[test]
    fn loads_and_validates_suites() {
        let dir = std::env::temp_dir().join(format!("harness-suite-{}", crate::new_id("t")));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("suite.jsonl");
        std::fs::write(
            &path,
            "// comment\n{\"id\":\"a\",\"prompt\":\"p\",\"files\":{\"x.py\":\"1\"},\"check\":\"true\"}\n\n\
             {\"id\":\"b\",\"prompt\":\"p\",\"check\":\"true\",\"split\":\"test\"}\n",
        )
        .unwrap();
        let tasks = load_suite(&path).unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].split, "search");
        std::fs::write(
            &path,
            "{\"id\":\"a\",\"prompt\":\"p\",\"files\":{\"../x\":\"1\"},\"check\":\"true\"}\n",
        )
        .unwrap();
        assert!(load_suite(&path).unwrap_err().contains("escapes"));
        for id in ["", ".", "..", "../task", "/tmp/a", "a/b", "a\\b", "a\nb"] {
            let line = serde_json::json!({"id":id, "prompt":"try", "check":"false"});
            std::fs::write(&path, line.to_string()).unwrap();
            assert!(load_suite(&path).is_err(), "{id:?}");
        }
        for file in [
            "",
            "../outside",
            "./b",
            "/absolute",
            "a//b",
            "C:\\x",
            "dir/",
        ] {
            let line = serde_json::json!({"id":"safe", "prompt":"try", "editable_files":[file], "check":"false"});
            std::fs::write(&path, line.to_string()).unwrap();
            assert!(load_suite(&path).is_err(), "{file:?}");
        }
        let task = |id| serde_json::json!({"id":id,"prompt":"try","check":"false"});
        std::fs::write(&path, format!("{}\n{}", task("Test"), task("test"))).unwrap();
        assert!(load_suite(&path).unwrap_err().contains("unique"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
