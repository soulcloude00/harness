//! Paired evidence and adaptive search for a frozen-model harness.
//!
//! Only the evaluator produces observations. The policy can change what the proposer
//! investigates, never the tests, scoring rules, promotion gates, or tool permissions.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{CandidateScore, RunRecord};

/// Compare the exact same task/attempt grid. Run indices identify budget slots, not
/// shared random seeds. Within a task we compare numbers solved, not the ordering of wins.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub attempts: usize,
    pub before: usize,
    pub after: usize,
    pub improved: Vec<String>,
    pub regressed: Vec<String>,
    /// Fraction saved at equal reliability. Missing usage must never look like a saving.
    pub savings: Option<f64>,
}

fn grid(score: &CandidateScore) -> Result<BTreeMap<(&str, usize), &RunRecord>, String> {
    let mut runs = BTreeMap::new();
    for run in &score.runs {
        if matches!(run.end.as_str(), "interrupted" | "error") || run.end.starts_with("error:") {
            return Err(format!(
                "{} has an incomplete run on {}",
                score.candidate, run.task
            ));
        }
        if runs.insert((run.task.as_str(), run.run), run).is_some() {
            return Err(format!(
                "{} has duplicate attempts on {}",
                score.candidate, run.task
            ));
        }
    }
    if runs.is_empty() {
        return Err(format!("{} has no attempts", score.candidate));
    }
    Ok(runs)
}

impl Comparison {
    pub fn paired(base: &CandidateScore, next: &CandidateScore) -> Result<Self, String> {
        let left = grid(base)?;
        let right = grid(next)?;
        if base.split != next.split || !left.keys().eq(right.keys()) {
            return Err("different tasks, runs or splits cannot be compared".into());
        }
        let mut changes = BTreeMap::new();
        let mut before = 0;
        let mut after = 0;
        for (key, a) in &left {
            let b = right[key];
            before += usize::from(a.passed);
            after += usize::from(b.passed);
            *changes.entry(key.0).or_insert(0_i64) += i64::from(b.passed) - i64::from(a.passed);
        }
        let mut improved = Vec::new();
        let mut regressed = Vec::new();
        for (task, delta) in changes {
            if delta > 0 {
                improved.push(task.to_owned());
            } else if delta < 0 {
                regressed.push(task.to_owned());
            }
        }
        let metered = base.runs.iter().chain(&next.runs).all(RunRecord::metered);
        let savings = (before > 0 && before == after && metered)
            .then(|| 1.0 - next.tokens() as f64 / base.tokens() as f64);
        Ok(Self {
            attempts: left.len(),
            before,
            after,
            improved,
            regressed,
            savings,
        })
    }

    /// Same standard for selection and a fresh confirmation. Losing a previously
    /// solved case cannot be hidden by gains on unrelated cases.
    pub fn win(&self) -> Result<(), String> {
        self.no_regression()?;
        if self.after > self.before || self.savings.is_some_and(|s| s >= 0.20 - 1e-9) {
            return Ok(());
        }
        Err("no clear win (needs more solves or 20% fewer metered tokens at equal solves)".into())
    }

    pub fn no_regression(&self) -> Result<(), String> {
        if !self.regressed.is_empty() {
            return Err(format!("lost solves on {}", self.regressed.join(", ")));
        }
        if self.after == 0 {
            return Err("no tasks solved".into());
        }
        Ok(())
    }

    pub fn summary(&self) -> String {
        let mut result = format!(
            "{}/{} → {}/{} solves",
            self.before, self.attempts, self.after, self.attempts
        );
        if let Some(fraction) = self.savings {
            result.push_str(&format!(" · {:+.1}% tokens", -100.0 * fraction));
        }
        if !self.regressed.is_empty() {
            result.push_str(&format!(" · lost {}", self.regressed.join(", ")));
        }
        result
    }

    /// Bounded credit for a proposer policy, never used as the promotion test.
    /// Stable reliability gains take priority over efficiency.
    fn reward(&self) -> f64 {
        if self.win().is_err() {
            0.0
        } else if self.after > self.before {
            0.5 + 0.5 * (self.after - self.before) as f64 / self.attempts as f64
        } else {
            0.5 * self.savings.unwrap_or_default()
        }
    }
}

/// A proposed change is credited to the policy that generated it, even when invalid.
/// Fields come from a structural diff against the named parent, never self-reported notes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub candidate: Option<String>,
    pub fields: Vec<String>,
    pub comparison: Option<Comparison>,
    pub rejection: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tactic {
    Repair,
    Economize,
    Transfer,
    Ablate,
}

impl Tactic {
    pub fn name(self) -> &'static str {
        match self {
            Self::Repair => "repair",
            Self::Economize => "economize",
            Self::Transfer => "transfer",
            Self::Ablate => "ablate",
        }
    }

    pub fn instruction(self) -> &'static str {
        match self {
            Self::Repair => {
                "Find the first wrong action in the failing trace. Prevent that failure across tasks."
            }
            Self::Economize => {
                "Trace wasted tokens in the selected solve. Remove repeated work while keeping verification."
            }
            Self::Transfer => {
                "Compare both candidates on the target. Isolate the donor's advantage and transfer just that behavior."
            }
            Self::Ablate => {
                "Remove or simplify one piece of scaffolding. Check the raw evidence for which step is redundant."
            }
        }
    }
}

/// A successful single-field intervention can spawn a new, narrower proposer
/// policy. It starts with no credit and has to earn its own reward on later children.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Policy {
    pub tactic: Tactic,
    pub field: Option<String>,
}

impl Policy {
    pub fn label(&self) -> String {
        match &self.field {
            Some(field) => format!("{} / {field}", self.tactic.name()),
            None => self.tactic.name().to_owned(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub policy: Policy,
    pub parent: String,
    pub donor: Option<String>,
    /// Previous measured intervention that created this policy.
    pub learned_from: Option<String>,
    pub task: String,
    pub run: usize,
    pub evidence: String,
}

impl Plan {
    pub fn brief(&self) -> String {
        let mut line = format!(
            "{} · {} on {} #{} · {}",
            self.policy.label(),
            self.parent,
            self.task,
            self.run,
            self.evidence
        );
        if let Some(id) = &self.donor {
            line.push_str(&format!(" · donor {id}"));
        }
        if let Some(id) = &self.learned_from {
            line.push_str(&format!(" · learned from {id}"));
        }
        line
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub plan: Plan,
    pub requested: usize,
    pub outcomes: Vec<Outcome>,
    /// An empty model batch can use one of its slots for a deterministic probe.
    /// Keep that result separate so the model never gets credit for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<Outcome>,
}

impl Trial {
    // One policy pull per proposal batch. Missing, broken and duplicate proposals
    // still consume slots, so producing many proposals cannot inflate the reward.
    pub fn reward(&self) -> f64 {
        let sum: f64 = self
            .outcomes
            .iter()
            .take(self.requested)
            .filter_map(|o| o.comparison.as_ref())
            .map(Comparison::reward)
            .fold(0.0, |s, r| s + r);
        sum / self.requested.max(1) as f64
    }
}

#[derive(Default, Debug)]
pub struct PolicyStats {
    pub batches: usize,
    pub wins: usize,
    pub attempts: usize,
    pub reward: f64,
}

impl PolicyStats {
    pub fn mean(&self) -> f64 {
        self.reward / self.batches.max(1) as f64
    }

    fn priority(&self, total: usize) -> f64 {
        if self.batches == 0 {
            f64::INFINITY
        } else {
            self.mean() + (2.0 * (total.max(1) as f64).ln() / self.batches as f64).sqrt()
        }
    }
}

pub fn policy_stats(history: &[Trial]) -> BTreeMap<Policy, PolicyStats> {
    let mut stats = BTreeMap::<Policy, PolicyStats>::new();
    for trial in history {
        let row = stats.entry(trial.plan.policy.clone()).or_default();
        row.batches += 1;
        row.attempts += trial.requested;
        row.reward += trial.reward();
        row.wins += trial
            .outcomes
            .iter()
            .filter_map(|o| o.comparison.as_ref())
            .filter(|c| c.win().is_ok())
            .count();
    }
    stats
}

/// Reliability first. Prefer a metered solution to an unmetered tie, then a stable id.
pub fn rank(a: &CandidateScore, b: &CandidateScore) -> std::cmp::Ordering {
    let price = |s: &CandidateScore| s.tokens_per_success().unwrap_or(f64::INFINITY);
    a.pass_rate()
        .total_cmp(&b.pass_rate())
        .then_with(|| a.pass_pow_k().total_cmp(&b.pass_pow_k()))
        .then_with(|| price(b).total_cmp(&price(a)))
        .then_with(|| b.candidate.cmp(&a.candidate))
}

fn task_stats<'a>(score: &'a CandidateScore, task: &str) -> (usize, u64, &'a RunRecord) {
    let runs = score.runs.iter().filter(|r| r.task == task);
    let solved = runs.clone().filter(|r| r.passed).count();
    let tokens = if runs.clone().all(RunRecord::metered) {
        runs.clone().map(|r| r.tokens).sum()
    } else {
        0
    };
    let example = runs
        .max_by_key(|r| (!r.passed, r.tokens))
        .expect("task in paired grid");
    (solved, tokens, example)
}

/// Choose a concrete parent, one raw trace to start with, and a search policy.
/// Explore untried eligible policies first, then UCB1 on measured batch rewards.
/// Confirmation and held-out scores must never steer the proposer.
pub fn plan(scores: &[CandidateScore], history: &[Trial]) -> Result<Plan, String> {
    let valid: Vec<_> = scores
        .iter()
        .filter(|s| s.split == "search" && grid(s).is_ok())
        .collect();
    let parent = valid
        .iter()
        .copied()
        .max_by(|a, b| rank(a, b))
        .ok_or("no complete search scores to learn from")?;
    let mut options = BTreeMap::<Tactic, (&RunRecord, Option<String>)>::new();
    // A stalled search otherwise keeps sending the same expensive trace to the
    // proposer. Spread attention across tasks, then attempts, for this parent.
    // Even an unproductive round used its turn. A new leader starts afresh.
    let mut tasks_seen = BTreeMap::new();
    let mut traces_seen = BTreeMap::new();
    for trial in history.iter().filter(|t| t.plan.parent == parent.candidate) {
        let task = trial.plan.task.as_str();
        *tasks_seen.entry(task).or_insert(0usize) += 1;
        *traces_seen.entry((task, trial.plan.run)).or_insert(0usize) += 1;
    }
    let coverage = |r: &RunRecord| {
        let task = r.task.as_str();
        Reverse((
            tasks_seen.get(task).copied().unwrap_or_default(),
            traces_seen.get(&(task, r.run)).copied().unwrap_or_default(),
        ))
    };
    let failed = parent
        .runs
        .iter()
        .filter(|r| !r.passed)
        .max_by_key(|r| (coverage(r), r.turns, r.tokens));
    if let Some(run) = failed {
        options.insert(Tactic::Repair, (run, None));
    }
    let expensive = parent
        .runs
        .iter()
        .filter(|r| r.passed)
        .max_by_key(|r| (coverage(r), r.tokens));
    if let Some(run) = expensive {
        options.insert(Tactic::Economize, (run, None));
    }
    let target = expensive.or(failed).expect("nonempty search score");
    options.insert(Tactic::Ablate, (target, None));

    // Keep specialists available even if they are dominated in the aggregate.
    let tasks: BTreeSet<_> = parent.runs.iter().map(|r| r.task.as_str()).collect();
    let mut best_gain = (0, 0);
    for other in &valid {
        if other.candidate == parent.candidate || Comparison::paired(parent, other).is_err() {
            continue;
        }
        for task in &tasks {
            let (a, cost_a, run) = task_stats(parent, task);
            let (b, cost_b, _) = task_stats(other, task);
            if b < a || b == 0 {
                continue;
            }
            let saved = if cost_b > 0 && cost_b as f64 <= cost_a as f64 * 0.8 {
                cost_a.saturating_sub(cost_b)
            } else {
                0
            };
            let gain = (b - a, saved);
            if gain > best_gain {
                best_gain = gain;
                options.insert(Tactic::Transfer, (run, Some(other.candidate.clone())));
            }
        }
    }

    let stats = policy_stats(history);
    let mut choices = Vec::new();
    // Credit only isolated changes. A multi-field bundle does not tell us which
    // edit helped. A specialization competes with its general policy independently.
    let mut learned = BTreeSet::new();
    for trial in history.iter().rev() {
        let tactic = trial.plan.policy.tactic;
        for o in trial.outcomes.iter().chain(&trial.probe) {
            if let (Some(id), [field], Some(delta)) =
                (&o.candidate, o.fields.as_slice(), &o.comparison)
                && options.contains_key(&tactic)
                && delta.win().is_ok()
                && valid.iter().any(|s| &s.candidate == id)
            {
                let policy = Policy {
                    tactic,
                    field: Some(field.clone()),
                };
                if learned.insert(policy.clone()) {
                    choices.push((policy, Some(id.clone())));
                }
            }
        }
    }
    choices.extend(options.keys().map(|t| {
        (
            Policy {
                tactic: *t,
                field: None,
            },
            None,
        )
    }));
    let priority = |p: &Policy| {
        stats
            .get(p)
            .map_or(f64::INFINITY, |s| s.priority(history.len()))
    };
    let (policy, learned_from) = choices
        .into_iter()
        .rev()
        .max_by(|(a, _), (b, _)| priority(a).total_cmp(&priority(b)))
        .expect("at least one tactic");
    let (run, donor) = options[&policy.tactic].clone();
    Ok(Plan {
        policy,
        parent: parent.candidate.clone(),
        donor,
        learned_from,
        task: run.task.clone(),
        run: run.run,
        evidence: format!(
            "{} · {} · {} turns · {} tokens",
            if run.passed { "pass" } else { "fail" },
            run.end,
            run.turns,
            run.tokens
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(id: &str, results: &[bool], tokens: u64) -> CandidateScore {
        let runs = results
            .iter()
            .enumerate()
            .map(|(n, &passed)| RunRecord {
                task: format!("t{n}"),
                run: 0,
                passed,
                tokens,
                end: "completed".into(),
                turns: 2,
                incomplete_usage: false,
                cost: None,
                seconds: 1.0,
                trace: String::new(),
            })
            .collect();
        CandidateScore {
            candidate: id.into(),
            split: "search".into(),
            runs,
        }
    }

    #[test]
    fn paired_grid_is_permutation_insensitive_and_rejects_corrupt_evidence() {
        let a = score("a", &[true, false], 100);
        let mut b = score("b", &[true, true], 200);
        b.runs.reverse();
        assert_eq!(Comparison::paired(&a, &b).unwrap().improved, ["t1"]);
        b.runs[0].run = 3;
        assert!(Comparison::paired(&a, &b).is_err());
        b.runs[0] = b.runs[1].clone();
        assert!(Comparison::paired(&a, &b).is_err());
        b.runs.clone_from(&a.runs);
        b.runs[0].end = "error: connection lost".into();
        assert!(Comparison::paired(&a, &b).is_err());
        assert!(plan(&[b], &[]).is_err());
    }

    #[test]
    fn gains_cannot_hide_regressions_or_unknown_usage() {
        let a = score("a", &[true, false, false], 100);
        let b = score("b", &[false, true, true], 5);
        let delta = Comparison::paired(&a, &b).unwrap();
        assert!(delta.win().unwrap_err().contains("t0"));
        assert_eq!(delta.reward(), 0.0);
        let mut b = score("b", &[true, false, false], 80);
        assert!(Comparison::paired(&a, &b).unwrap().win().is_ok());
        b.runs[2].incomplete_usage = true;
        assert!(Comparison::paired(&a, &b).unwrap().win().is_err());
        b.runs[2].incomplete_usage = false;
        b.runs[2].tokens = 0;
        assert!(Comparison::paired(&a, &b).unwrap().win().is_err());
        b.runs[2].tokens = 81;
        assert!(Comparison::paired(&a, &b).unwrap().win().is_err());
    }

    fn trial(plan: Plan, before: &CandidateScore, after: &CandidateScore) -> Trial {
        Trial {
            plan,
            requested: 2,
            probe: None,
            outcomes: vec![Outcome {
                candidate: Some(after.candidate.clone()),
                fields: vec!["meter".into()],
                comparison: Some(Comparison::paired(before, after).unwrap()),
                rejection: None,
            }],
        }
    }

    #[test]
    fn successful_isolated_edit_generates_a_new_uncredited_policy() {
        let a = score("a", &[true, false, false], 100);
        let b = score("b", &[true, true, false], 120);
        let first = plan(std::slice::from_ref(&a), &[]).unwrap();
        assert_eq!(first.policy.tactic, Tactic::Repair);
        let mut history = vec![trial(first, &a, &b)];
        assert!((history[0].reward() - 1.0 / 3.0).abs() < 1e-6);
        let mut test = score("private", &[true, true, true], 1);
        test.split = "test".into();
        let mut confirm = test.clone();
        confirm.split = "confirm".into();
        let scores = vec![a, b, test, confirm];
        let learned = plan(&scores, &history).unwrap();
        assert_eq!(learned.parent, "b");
        assert_eq!(learned.learned_from.as_deref(), Some("b"));
        assert_eq!(learned.task, "t2");
        assert_eq!(learned.policy.field.as_deref(), Some("meter"));
        assert!(!policy_stats(&history).contains_key(&learned.policy));
        history.push(Trial {
            plan: learned.clone(),
            requested: 1,
            outcomes: vec![],
            probe: None,
        });
        assert_eq!(policy_stats(&history)[&learned.policy].mean(), 0.0);
        assert_ne!(plan(&scores, &history).unwrap().policy, learned.policy);
        history[0].outcomes[0].fields.push("bootstrap".into());
        assert!(plan(&scores, &history[..1]).unwrap().learned_from.is_none());
    }

    #[test]
    fn a_plateau_explores_each_task_and_attempt_before_repeating_a_trace() {
        for passed in [false, true] {
            let mut parent = score("parent", &[passed; 4], 100);
            parent.runs[0].tokens = 10_000;
            for mut second in parent.runs.clone() {
                second.run = 1;
                second.tokens /= 2;
                parent.runs.push(second);
            }
            let mut history = Vec::new();
            let mut traces = BTreeSet::new();
            for round in 0..2 {
                let mut tasks = BTreeSet::new();
                for _ in 0..4 {
                    let p = plan(std::slice::from_ref(&parent), &history).unwrap();
                    if history.is_empty() {
                        assert_eq!((&*p.task, p.run), ("t0", 0));
                    }
                    assert!(
                        tasks.insert(p.task.clone()),
                        "repeated task in round {round}"
                    );
                    assert!(traces.insert((p.task.clone(), p.run)));
                    history.push(Trial {
                        plan: p,
                        requested: 1,
                        outcomes: vec![],
                        probe: None,
                    });
                }
            }
            // A new leader gets its own pass over the evidence.
            parent.candidate = "next".into();
            let next = plan(&[parent], &history[..1]).unwrap();
            assert_eq!((&*next.task, next.run), ("t0", 0));
        }
    }

    #[test]
    fn unproductive_policies_lose_priority_and_specialists_can_donate() {
        let a = score("a", &[true, true, false], 100);
        let b = score("b", &[false, false, true], 120);
        let scores = [a, b];
        let mut history = Vec::new();
        for tactic in [
            Tactic::Repair,
            Tactic::Economize,
            Tactic::Transfer,
            Tactic::Ablate,
        ] {
            let p = plan(&scores, &history).unwrap();
            assert_eq!(p.policy.tactic, tactic);
            if tactic == Tactic::Transfer {
                assert_eq!(p.donor.as_deref(), Some("b"));
                assert_eq!(p.task, "t2");
                let mut won = trial(p, &scores[0], &score("child", &[true, true, true], 150));
                won.outcomes[0].fields.clear();
                history.push(won);
            } else {
                history.push(Trial {
                    plan: p,
                    requested: 2,
                    outcomes: vec![],
                    probe: None,
                });
            }
        }
        assert_eq!(
            plan(&scores, &history).unwrap().policy.tactic,
            Tactic::Transfer
        );
    }
}
