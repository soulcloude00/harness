use std::path::Path;

use crate::meta::{analyze, choose_hypothesis};
use crate::model::{CampaignConfig, CampaignLedger, ExperimentStatus};

pub fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

pub fn materialize_command(
    template: &str,
    config: &CampaignConfig,
    prompt_file: &Path,
    experiment_id: &str,
    experiment_dir: &Path,
) -> String {
    template
        .replace(
            "{{workspace}}",
            &shell_quote(&config.root.to_string_lossy()),
        )
        .replace(
            "{{prompt_file}}",
            &shell_quote(&prompt_file.to_string_lossy()),
        )
        .replace("{{experiment_id}}", &shell_quote(experiment_id))
        .replace(
            "{{experiment_dir}}",
            &shell_quote(&experiment_dir.to_string_lossy()),
        )
}

pub fn render_agent_prompt(
    config: &CampaignConfig,
    ledger: &CampaignLedger,
    experiment_id: &str,
    experiment_dir: &Path,
) -> String {
    let report = analyze(ledger);
    let hypothesis = choose_hypothesis(ledger);
    let mut recent = String::new();
    for experiment in ledger.experiments.iter().rev().take(10).rev() {
        recent.push_str(&format!(
            "| {} | {} | {} | {} | {} |\n",
            experiment.iteration,
            experiment.status.label(),
            experiment
                .metric_value
                .map_or("—".into(), |v| format!("{v:.6}")),
            compact(&experiment.hypothesis, 76),
            compact(&experiment.decision_reason, 72),
        ));
    }
    if recent.is_empty() {
        recent.push_str("| — | — | — | no experiments yet | establish baseline |\n");
    }

    let mut memory = String::new();
    for item in ledger.memory.iter().rev().take(12).rev() {
        memory.push_str(&format!(
            "- **{:?}** (confidence {:.2}): {}\n",
            item.kind,
            item.confidence,
            compact(&item.statement, 180)
        ));
    }
    if memory.is_empty() {
        memory.push_str("- No distilled memory yet.\n");
    }

    format!(
        r#"You are invoked as one step in an autonomous research harness. Work only in the workspace described below.

# Campaign

- Name: {name}
- Mode: {mode}
- Workspace: `{workspace}`
- Experiment id: `{experiment_id}`
- Experiment artifact directory: `{experiment_dir}`
- Primary metric: `{metric}` ({direction})
- Regex expected in evaluator output: `{metric_regex}`
- Time budget: {time_budget} seconds
- Desired mutation radius: {radius}

# Immutable evaluation contract

The following paths are immutable during this experiment:

{immutable}

Never edit, delete, move, wrap, shadow, or weaken them. Never edit metric extraction. Never report a metric you did not observe.

# Editable scope

Only these paths may be edited:

{editable}

If a needed edit falls outside this scope, stop and explain the blocker in `agent_result.md` rather than broadening scope yourself.

# Current harness hypothesis suggestion

{hypothesis}

You may refine this hypothesis when evidence justifies it, but keep one dominant causal claim. Do not bundle unrelated edits.

# Recent experiment ledger

| iter | status | metric | hypothesis | decision |
|---:|---|---:|---|---|
{recent}

# Distilled memory

{memory}

# Meta-controller state

- completed experiments: {completed}
- keep rate: {keep_rate:.2}
- crash rate: {crash_rate:.2}
- discard/crash streak: {discard_streak}
- research velocity: {velocity:.2}
- recommendations:
{recommendations}

# Required procedure

1. Read `program.md` and the in-scope files before editing.
2. Write a precise hypothesis and expected effect.
3. Mutate only editable paths. Prefer the smallest testable diff.
4. Run the exact evaluation command if appropriate for your role: `{run_command}`.
5. Do not hide crashes. If a simple mechanical repair is possible, repair once and rerun; otherwise record the crash pattern.
6. Write `agent_result.md` in the experiment artifact directory with exactly these sections:
   - `## Hypothesis`
   - `## Mutation`
   - `## Files changed`
   - `## Expected effect`
   - `## Observed result`
   - `## Decision recommendation`
   - `## Memory update`
   - `## Next hypotheses`
7. If you create or update a metric file, use lines shaped as `name: number`; the configured metric file is `{metric_file}`.
8. Keep destructive operations out of scope: no deleting user files, no history rewriting, no dependency installation, no evaluator edits.

Be terse, exact, and evidence-driven.
"#,
        name = config.name,
        mode = config.mode.as_str(),
        workspace = config.root.display(),
        experiment_id = experiment_id,
        experiment_dir = experiment_dir.display(),
        metric = config.metric.name,
        direction = config.metric.direction.as_str(),
        metric_regex = config.metric.regex,
        time_budget = config.time_budget_secs,
        radius = config.rsi.mutation_radius.as_str(),
        immutable = bullets(&config.immutable_files),
        editable = bullets(&config.editable_files),
        hypothesis = hypothesis,
        recent = recent,
        memory = memory,
        completed = report.completed,
        keep_rate = report.keep_rate,
        crash_rate = report.crash_rate,
        discard_streak = report.discard_streak,
        velocity = report.research_velocity,
        recommendations = report
            .recommendations
            .iter()
            .map(|r| format!("  - {r}\n"))
            .collect::<String>(),
        run_command = config.run_command,
        metric_file = config.metric_file.as_deref().unwrap_or("none"),
    )
}

pub fn summarize_agent_result(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut sections = Vec::new();
    for wanted in [
        "## Mutation",
        "## Observed result",
        "## Decision recommendation",
        "## Memory update",
    ] {
        if let Some(start) = raw.find(wanted) {
            let rest = &raw[start + wanted.len()..];
            let end = rest.find("\n## ").unwrap_or_else(|| rest.len().min(360));
            let body = rest[..end.min(rest.len())].trim().replace('\n', " ");
            if !body.is_empty() {
                sections.push(body);
            }
        }
    }
    if sections.is_empty() {
        None
    } else {
        Some(compact(&sections.join(" / "), 700))
    }
}

pub fn status_from_agent_exit(success: bool) -> ExperimentStatus {
    if success {
        ExperimentStatus::Planned
    } else {
        ExperimentStatus::Blocked
    }
}

fn bullets(paths: &[String]) -> String {
    if paths.is_empty() {
        return "- none declared\n".into();
    }
    paths.iter().map(|p| format!("- `{p}`\n")).collect()
}

fn compact(value: &str, max_chars: usize) -> String {
    let squashed = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if squashed.chars().count() <= max_chars {
        return squashed;
    }
    let mut out: String = squashed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ResearchMode;
    use crate::templates::default_config;

    #[test]
    fn shell_quotes_paths() {
        assert_eq!(shell_quote("/tmp/a b"), "'/tmp/a b'");
        assert_eq!(shell_quote("a'b"), "'a'\\''b'");
    }

    #[test]
    fn prompt_contains_contract() {
        let config = default_config(ResearchMode::Training, "/tmp/x".into(), "x");
        let ledger = CampaignLedger::new(config.clone());
        let prompt = render_agent_prompt(
            &config,
            &ledger,
            "exp",
            Path::new("/tmp/x/.research-harness/artifacts/exp"),
        );
        assert!(prompt.contains("Immutable evaluation contract"));
        assert!(prompt.contains("agent_result.md"));
    }
}
