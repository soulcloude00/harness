//! Harness evaluation metrics.
//!
//! `pass@k` (at least one of k runs succeeds) flatters agents; `pass^k` (all k runs succeed)
//! measures reliability, which is what production cares about. They agree at k = 1 and diverge
//! quickly: a task solved 75% of the time has pass@8 near 1.0 and pass^8 near 0.1.
//!
//! Cost per solved task is the other north star: a harness that wins two accuracy points at
//! twice the bill is not winning.

use serde::{Deserialize, Serialize};

use crate::cost::cost_per_success;

/// One run of one task.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Attempt {
    pub solved: bool,
    /// None for an unpriced model or an incomplete count. Zero can be a real price.
    pub cost: Option<f64>,
    pub tokens: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub incomplete_usage: bool,
}

impl Attempt {
    pub fn new(solved: bool, cost: f64, tokens: u64) -> Self {
        Self {
            solved,
            cost: Some(cost),
            tokens,
            incomplete_usage: false,
        }
    }
}

/// Repeated attempts at one task.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TaskReport {
    pub task_id: String,
    pub attempts: Vec<Attempt>,
}

impl TaskReport {
    pub fn new(task_id: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            attempts: Vec::new(),
        }
    }

    pub fn record(&mut self, attempt: Attempt) {
        self.attempts.push(attempt);
    }

    pub fn runs(&self) -> usize {
        self.attempts.len()
    }

    pub fn successes(&self) -> usize {
        self.attempts
            .iter()
            .filter(|attempt| attempt.solved)
            .count()
    }

    /// Subtotal of reported costs. Use known_cost for comparisons.
    pub fn total_cost(&self) -> f64 {
        self.attempts
            .iter()
            .filter_map(|attempt| attempt.cost)
            .sum()
    }

    pub fn incomplete_usage(&self) -> bool {
        self.attempts.iter().any(|attempt| attempt.incomplete_usage)
    }

    pub fn known_cost(&self) -> Option<f64> {
        if self.incomplete_usage() {
            return None;
        }
        self.attempts.iter().map(|attempt| attempt.cost).sum()
    }

    pub fn total_tokens(&self) -> u64 {
        self.attempts.iter().map(|attempt| attempt.tokens).sum()
    }

    pub fn pass_at_k(&self, k: usize) -> f64 {
        pass_at_k(self.runs(), self.successes(), k)
    }

    pub fn pass_pow_k(&self, k: usize) -> f64 {
        pass_pow_k(self.runs(), self.successes(), k)
    }

    pub fn cost_per_success(&self) -> Option<f64> {
        cost_per_success(self.known_cost()?, self.successes())
    }
}

/// A suite of task reports.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct EvalReport {
    pub tasks: Vec<TaskReport>,
}

impl EvalReport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, task: TaskReport) {
        self.tasks.push(task);
    }

    pub fn runs(&self) -> usize {
        self.tasks.iter().map(TaskReport::runs).sum()
    }

    pub fn successes(&self) -> usize {
        self.tasks.iter().map(TaskReport::successes).sum()
    }

    /// Subtotal of reported costs. Use known_cost for comparisons.
    pub fn total_cost(&self) -> f64 {
        self.tasks.iter().map(TaskReport::total_cost).sum()
    }

    pub fn known_cost(&self) -> Option<f64> {
        self.tasks.iter().map(TaskReport::known_cost).sum()
    }

    pub fn incomplete_usage(&self) -> bool {
        self.tasks.iter().any(TaskReport::incomplete_usage)
    }

    pub fn total_tokens(&self) -> u64 {
        self.tasks.iter().map(TaskReport::total_tokens).sum()
    }

    /// Mean pass@k over tasks with at least k runs.
    pub fn mean_pass_at_k(&self, k: usize) -> f64 {
        self.mean_over_eligible(k, TaskReport::pass_at_k)
    }

    /// Mean pass^k over tasks with at least k runs.
    pub fn mean_pass_pow_k(&self, k: usize) -> f64 {
        self.mean_over_eligible(k, TaskReport::pass_pow_k)
    }

    pub fn cost_per_success(&self) -> Option<f64> {
        cost_per_success(self.known_cost()?, self.successes())
    }

    pub fn summary(&self, k: usize) -> String {
        format!(
            "{} tasks, {} runs, {} successes | pass@{k} {:.1}% | pass^{k} {:.1}% | {} total | {} per success",
            self.tasks.len(),
            self.runs(),
            self.successes(),
            self.mean_pass_at_k(k) * 100.0,
            self.mean_pass_pow_k(k) * 100.0,
            self.known_cost()
                .map_or_else(|| "n/a".into(), |cost| format!("${cost:.4}")),
            self.cost_per_success()
                .map_or_else(|| "n/a".to_string(), |cost| format!("${cost:.4}")),
        )
    }

    fn mean_over_eligible(&self, k: usize, metric: impl Fn(&TaskReport, usize) -> f64) -> f64 {
        let eligible: Vec<&TaskReport> =
            self.tasks.iter().filter(|task| task.runs() >= k).collect();
        if eligible.is_empty() {
            return 0.0;
        }
        eligible.iter().map(|task| metric(task, k)).sum::<f64>() / eligible.len() as f64
    }
}

/// Binomial coefficient C(n, k) as `f64`, computed iteratively to avoid overflow.
pub fn combinations(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut result = 1.0f64;
    for i in 0..k {
        result = result * (n - i) as f64 / (i + 1) as f64;
    }
    result
}

/// Unbiased pass@k estimate from n runs with c successes: `1 - C(n-c, k) / C(n, k)`.
///
/// Returns 0 when k is 0 or exceeds n.
pub fn pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 || k > n {
        return 0.0;
    }
    if c == 0 {
        return 0.0;
    }
    if n - c < k {
        return 1.0;
    }
    1.0 - combinations(n - c, k) / combinations(n, k)
}

/// Probability that all k runs succeed: `C(c, k) / C(n, k)`.
///
/// Returns 0 when k is 0, exceeds n, or exceeds the success count.
pub fn pass_pow_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 || k > n || c < k {
        return 0.0;
    }
    combinations(c, k) / combinations(n, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_combinations() {
        assert_eq!(combinations(4, 2), 6.0);
        assert_eq!(combinations(5, 0), 1.0);
        assert_eq!(combinations(5, 5), 1.0);
        assert_eq!(combinations(3, 5), 0.0);
        assert_eq!(combinations(52, 5), 2_598_960.0);
    }

    #[test]
    fn pass_at_k_and_pass_pow_k_diverge() {
        // 2 of 4 runs succeed.
        assert!((pass_at_k(4, 2, 1) - 0.5).abs() < 1e-9);
        assert!((pass_pow_k(4, 2, 1) - 0.5).abs() < 1e-9);
        assert!((pass_at_k(4, 2, 2) - 5.0 / 6.0).abs() < 1e-9);
        assert!((pass_pow_k(4, 2, 2) - 1.0 / 6.0).abs() < 1e-9);
        assert!((pass_at_k(4, 2, 4) - 1.0).abs() < 1e-9);
        assert!(pass_pow_k(4, 2, 4) == 0.0);
    }

    #[test]
    fn degenerate_cases() {
        assert_eq!(pass_at_k(3, 0, 2), 0.0);
        assert_eq!(pass_pow_k(3, 0, 2), 0.0);
        assert_eq!(pass_at_k(3, 3, 2), 1.0);
        assert_eq!(pass_pow_k(3, 3, 2), 1.0);
        assert_eq!(pass_at_k(0, 0, 1), 0.0);
        assert_eq!(pass_at_k(2, 1, 3), 0.0);
    }

    #[test]
    fn task_reports_cost_per_success() {
        let mut task = TaskReport::new("t1");
        task.record(Attempt::new(true, 0.30, 100));
        task.record(Attempt::new(false, 0.10, 50));
        assert_eq!(task.runs(), 2);
        assert_eq!(task.successes(), 1);
        assert!((task.total_cost() - 0.40).abs() < 1e-9);
        assert_eq!(task.total_tokens(), 150);
        assert!((task.cost_per_success().unwrap() - 0.40).abs() < 1e-9);

        let mut unsolved = TaskReport::new("t2");
        unsolved.record(Attempt::new(false, 1.0, 10));
        assert_eq!(unsolved.cost_per_success(), None);
    }

    #[test]
    fn aggregates_only_eligible_tasks() {
        let mut a = TaskReport::new("a");
        for _ in 0..4 {
            a.record(Attempt::new(true, 0.1, 10));
        }
        let mut b = TaskReport::new("b");
        b.record(Attempt::new(false, 0.2, 20));

        let mut report = EvalReport::new();
        report.push(a);
        report.push(b);
        assert_eq!(report.runs(), 5);
        assert_eq!(report.successes(), 4);
        // Only task a has >= 2 runs.
        assert!((report.mean_pass_at_k(2) - 1.0).abs() < 1e-9);
        assert!((report.mean_pass_pow_k(2) - 1.0).abs() < 1e-9);
        // At k=1 both tasks count: a is 1.0, b is 0.0.
        assert!((report.mean_pass_at_k(1) - 0.5).abs() < 1e-9);
        assert!((report.cost_per_success().unwrap() - 0.6 / 4.0).abs() < 1e-9);
        assert!(report.summary(2).contains("pass^2"));
    }

    #[test]
    fn a_real_zero_price_and_unknown_usage_are_distinct() {
        let mut task = TaskReport::new("case");
        task.record(Attempt::new(true, 0.0, 5));
        assert_eq!(task.cost_per_success(), Some(0.0));
        task.record(Attempt {
            solved: false,
            cost: None,
            tokens: 50,
            incomplete_usage: true,
        });
        assert_eq!(task.cost_per_success(), None);
        let mut report = EvalReport::new();
        report.push(task);
        assert_eq!(report.total_tokens(), 55);
        assert!(report.incomplete_usage());
        assert_eq!(report.known_cost(), None);
        assert_eq!(report.cost_per_success(), None);
        assert!(report.summary(1).contains("n/a total"));
        let json = serde_json::to_string(&report).unwrap();
        assert_eq!(serde_json::from_str::<EvalReport>(&json).unwrap(), report);
    }

    #[test]
    fn reports_serialize() {
        let mut task = TaskReport::new("t");
        task.record(Attempt::new(true, 0.1, 5));
        let json = serde_json::to_string(&task).unwrap();
        assert_eq!(serde_json::from_str::<TaskReport>(&json).unwrap(), task);
    }
}
