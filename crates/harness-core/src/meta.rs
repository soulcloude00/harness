use crate::metrics::percent;
use crate::model::{
    CampaignLedger, ExperimentStatus, MemoryKind, MemoryRecord, MutationRadius, ResearchMode,
    new_id, unix_now,
};

#[derive(Clone, Debug, PartialEq)]
pub struct MetaReport {
    pub completed: usize,
    pub keep_rate: f64,
    pub crash_rate: f64,
    pub discard_streak: usize,
    pub best_metric: Option<f64>,
    pub research_velocity: f64,
    pub recommended_radius: MutationRadius,
    pub recommendations: Vec<String>,
}

pub fn analyze(ledger: &CampaignLedger) -> MetaReport {
    let completed = ledger.completed_count();
    let keeps = ledger.keep_count();
    let crashes = ledger.crash_count();
    let keep_rate = percent(keeps, completed);
    let crash_rate = percent(crashes, completed);
    let discard_streak = ledger.discard_streak();
    let improvements = count_improvements(ledger);
    let improvement_rate = percent(improvements, completed);
    let velocity =
        (100.0 * (0.55 * improvement_rate + 0.35 * keep_rate - 0.45 * crash_rate)).max(0.0);

    let mut recommendations = Vec::new();
    let mut radius = ledger.config.rsi.mutation_radius;
    if completed == 0 {
        recommendations.push("Establish a clean baseline before interpreting any mutation.".into());
    }
    if crash_rate > ledger.config.rsi.max_crash_rate && completed >= 3 {
        radius = MutationRadius::Conservative;
        recommendations.push(format!(
            "Crash rate is {:.0}%; shrink mutation radius, add a preflight smoke check, and repair the dominant crash motif before exploring.",
            crash_rate * 100.0
        ));
    }
    if discard_streak >= 4 {
        radius = MutationRadius::Radical;
        recommendations.push(format!(
            "The last {discard_streak} experiments failed to advance; switch exploration axis instead of tuning the same knob."
        ));
    }
    if keep_rate < 0.18 && completed >= 8 {
        recommendations.push("Improve hypothesis selection: mine negative results, run isolating ablations, and prefer interventions with mechanistic justification.".into());
    }
    if crash_rate <= ledger.config.rsi.max_crash_rate && discard_streak < 3 && keep_rate >= 0.18 {
        recommendations.push("Process is healthy; continue the current mutation radius and preserve strict keep/discard discipline.".into());
    }
    if ledger
        .memory
        .iter()
        .filter(|m| m.kind == MemoryKind::PositiveResult)
        .count()
        >= 3
    {
        recommendations.push("Several positive results exist; run a consolidation experiment that combines compatible independent wins and tests interaction effects.".into());
    }
    if recommendations.is_empty() {
        recommendations.push(
            "Collect more comparable experiments before changing the research program.".into(),
        );
    }

    MetaReport {
        completed,
        keep_rate,
        crash_rate,
        discard_streak,
        best_metric: ledger.best_metric(),
        research_velocity: velocity,
        recommended_radius: radius,
        recommendations,
    }
}

fn count_improvements(ledger: &CampaignLedger) -> usize {
    let direction = ledger.config.metric.direction;
    let mut best: Option<f64> = None;
    let mut improvements = 0;
    for experiment in ledger
        .experiments
        .iter()
        .filter(|e| e.status == ExperimentStatus::Keep)
    {
        let Some(value) = experiment.metric_value else {
            continue;
        };
        if best.is_none_or(|b| direction.is_better(value, b)) {
            best = Some(value);
            improvements += 1;
        }
    }
    improvements
}

pub fn memory_for_report(report: &MetaReport) -> MemoryRecord {
    MemoryRecord {
        id: new_id("meta"),
        kind: MemoryKind::MetaRecommendation,
        created_at: unix_now(),
        statement: format!(
            "Meta-analysis after {} completed experiments: velocity {:.1}, keep rate {:.0}%, crash rate {:.0}%, discard streak {}. {}",
            report.completed,
            report.research_velocity,
            report.keep_rate * 100.0,
            report.crash_rate * 100.0,
            report.discard_streak,
            report.recommendations.join(" ")
        ),
        evidence: Vec::new(),
        confidence: 0.72,
    }
}

pub fn hypothesis_candidates(mode: ResearchMode) -> Vec<&'static str> {
    match mode {
        ResearchMode::Training => vec![
            "Tune the optimizer learning rate upward and downward in small multiplicative steps to bracket the stable optimum.",
            "Test a smaller model with higher token throughput under the same wall-clock budget.",
            "Test a deeper or wider architecture only if throughput cost is plausibly repaid in validation quality.",
            "Ablate the activation, normalization, residual scaling, or initialization choice that is least justified by evidence.",
            "Tune the warmup and decay schedule to reduce early instability while preserving late-time exploitation.",
            "Try a memory-efficient attention or implementation simplification that increases tokens processed within the fixed budget.",
            "Combine two independent prior wins and measure whether their effects compose or interfere.",
            "Remove one piece of complexity and test whether parity is preserved; prefer simplification at equal metric.",
        ],
        ResearchMode::Literature => vec![
            "Convert the current synthesis into a claim-by-claim evidence matrix and fill the highest-impact missing citations.",
            "Prioritize primary sources over reviews and replace weak secondary evidence with exact methods or measurements.",
            "Add a contradiction section that steels both sides of the most important disagreement.",
            "Extract concrete open questions and rank them by decision value and cost of resolution.",
            "Tighten the synthesis around causal evidence, removing unsupported narrative claims.",
            "Search for replication failures, negative results, or boundary conditions missing from the current account.",
        ],
        ResearchMode::Benchmark => vec![
            "Reduce measurement noise by pinning workload shape, seed, compiler flags, and machine state before optimizing.",
            "Profile the dominant hotspot and test one targeted algorithmic or memory-layout intervention.",
            "Run a simplification ablation to determine whether the fastest implementation is still correct and necessary.",
            "Optimize constant factors only after asymptotic or data-movement hypotheses are exhausted.",
            "Test robustness under adversarial or skewed inputs, not only the convenient benchmark distribution.",
        ],
        ResearchMode::Meta => vec![
            "Revise the research program to increase information gain per experiment rather than raw experiment count.",
            "Introduce an explicit ablation cadence after every validated win to identify causal contribution.",
            "Adjust mutation radius based on crash and stagnation statistics from the ledger.",
            "Improve memory writeback so negative results constrain future hypothesis generation more strongly.",
            "Evaluate whether the current evaluator is too gameable and add an anti-overfitting audit without weakening it.",
        ],
    }
}

pub fn choose_hypothesis(ledger: &CampaignLedger) -> String {
    if ledger.experiments.is_empty() {
        return "Establish the untouched baseline with the exact immutable evaluator before any mutation.".into();
    }
    let candidates = hypothesis_candidates(ledger.config.mode);
    let tried: Vec<String> = ledger
        .experiments
        .iter()
        .map(|e| e.hypothesis.to_ascii_lowercase())
        .collect();
    for candidate in &candidates {
        let key = candidate
            .split_whitespace()
            .take(7)
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        if !tried.iter().any(|old| old.contains(&key)) {
            return (*candidate).to_string();
        }
    }
    let n = ledger.experiments.len();
    match ledger.config.mode {
        ResearchMode::Training => format!(
            "Exploration {n}: combine the strongest surviving idea with a controlled change in a different axis (capacity, schedule, optimizer, or throughput), keeping exactly one variable ambiguous at most."
        ),
        ResearchMode::Literature => format!(
            "Exploration {n}: pick the highest-confidence unsupported claim and either harden it with primary evidence or explicitly downgrade it."
        ),
        ResearchMode::Benchmark => format!(
            "Exploration {n}: test the next-largest measured bottleneck with a reversible implementation change and a correctness audit."
        ),
        ResearchMode::Meta => format!(
            "Exploration {n}: modify one process variable and compare research velocity over the next window of experiments."
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates::default_config;
    use std::path::PathBuf;

    #[test]
    fn empty_ledger_starts_with_baseline() {
        let ledger = CampaignLedger::new(default_config(
            ResearchMode::Training,
            PathBuf::from("."),
            "x",
        ));
        assert!(choose_hypothesis(&ledger).contains("baseline"));
    }

    #[test]
    fn report_warns_on_empty() {
        let ledger = CampaignLedger::new(default_config(
            ResearchMode::Training,
            PathBuf::from("."),
            "x",
        ));
        let report = analyze(&ledger);
        assert_eq!(report.completed, 0);
        assert!(report.recommendations[0].contains("baseline"));
    }
}
