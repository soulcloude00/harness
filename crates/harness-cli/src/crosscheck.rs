//! Independent check of a headless run's result (`--cross-check`).
//!
//! When a run that used tools is about to finish, a second agent with a fresh context re-derives
//! the results the task will be graded on, by a different route where it can, and compares them
//! with the deliverables. Repeated attempts (best-of-N) share their blind spots: three runs that
//! misread the same requirement give the same wrong number, and a judge can't tell. A checker
//! that starts from the task, not from the first agent's reasoning, can.
//!
//! On a disagreement the main agent gets the checker's report and must reconcile: the checker
//! can be wrong too, so the main agent re-derives the disputed values and decides with evidence.
//! The checker can't edit files (its edit tools are removed); it runs once per run.

use std::io::Write as _;

use harness_core::{Agent, EndReason, Event, Review};

use crate::agent_cli::{AgentArgs, ApprovalMode, EndpointArgs, mode_approver};

const CHECKER_ROLE: &str = "\n\n# Your role: independent checker\n\
Another agent has finished the task below and is about to submit. Its work is probably mostly \
right, but it may contain a systematic error it cannot see: a misread requirement, wrong units \
or convention, a wrong formula or constant, the wrong input file or column, an off-by-one. \
Your job is to catch that.\n\
1. Re-read the task from scratch. List the specific results a grader will check (values, files, \
formats, thresholds).\n\
2. Re-derive the most important ones yourself from the original inputs *before* reading the \
other agent's scripts or notes. Take a different route where you can: another method, library \
or formula, your own reading of the data and the spec, a hand calculation on a small case.\n\
3. Check that the deliverables exist where the task says, in the required format, and that \
their values match yours within the task's tolerance.\n\
4. Do not change the deliverables or the other agent's files. Put scratch work under \
/tmp/arh-check.\n\
Be concrete: cite commands and numbers. Report only disagreements you can back with evidence, \
not style or polish. Finish with one final line, exactly `CHECK: AGREE` or `CHECK: DISAGREE`. \
Before it, for a disagreement, state each disputed result: what the deliverable says, what you \
got, and how you got it.";

/// Most turns the checker may take.
const MAX_CHECK_TURNS: usize = 60;

/// Run the checker on a finished run. `None` when it could not reach a verdict.
pub fn review(
    endpoint: &EndpointArgs,
    agent: &AgentArgs,
    task: &str,
    answer: &str,
    approve: ApprovalMode,
    quiet: bool,
) -> Option<Review> {
    match run_checker(endpoint, agent, task, answer, approve) {
        Ok((verdict, report, turns)) => {
            if !quiet {
                eprintln!(
                    "\narh: independent check {} after {turns} turn(s)",
                    if verdict { "agrees" } else { "disagrees" }
                );
            }
            Some(if verdict {
                Review::Agrees(summary(&report))
            } else {
                Review::Disagrees(reconcile(&report))
            })
        }
        Err(error) => {
            eprintln!("arh: independent check skipped ({error})");
            None
        }
    }
}

fn run_checker(
    endpoint: &EndpointArgs,
    agent: &AgentArgs,
    task: &str,
    answer: &str,
    approve: ApprovalMode,
) -> Result<(bool, String, usize), String> {
    let spec = endpoint.spec()?;
    let profile = endpoint.profile(&spec)?;
    let root = agent.workspace()?;
    let prepared = agent.prepare(&root, &spec)?;
    // Read-only tools plus the shell (for scratch work and recomputation); no file edits.
    let tools = prepared
        .tools
        .filtered(|spec| spec.read_only || matches!(spec.name.as_str(), "bash" | "shell"));
    let mut executor = prepared.executor;
    let mut approver = agent.policy(mode_approver(approve))?;
    let mut client = spec.client();
    let mut config = prepared.loop_config;
    config.finish_check = false;
    config.max_turns = config.max_turns.min(MAX_CHECK_TURNS);
    let system = format!("{}{CHECKER_ROLE}", prepared.system);
    let prompt = format!(
        "<task>\n{}\n</task>\n\n<other_agent_final_answer>\n{}\n</other_agent_final_answer>\n\n\
         Check this work as described in your role.",
        harness_core::truncate_middle(task, 40_000),
        harness_core::truncate_middle(answer, 8_000),
    );
    // ARH_CHECK_LOG: where the checker's events go (a benchmark keeps them with its logs).
    let mut log = std::env::var_os("ARH_CHECK_LOG").and_then(|path| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
    });
    let mut observe = |event: &Event| {
        if let Some(file) = log.as_mut()
            && let Ok(line) = serde_json::to_string(event)
        {
            let _ = writeln!(file, "{line}");
        }
    };
    let run = Agent::new(
        profile,
        config,
        &tools,
        &mut client,
        &mut executor,
        &mut approver,
    )
    .with_generation(prepared.generation)
    .with_observer(&mut observe)
    .with_usage_ledger(prepared.ledger.clone())
    .run(&prompt, &system);
    crate::agent_cli::report_usage_to_parent(&run.usage, &prepared.ledger);
    let verdict = verdict(&run.final_text).ok_or_else(|| match run.end {
        EndReason::Completed => "no CHECK line in its report".to_string(),
        end => format!("it ended without a verdict ({end:?})"),
    })?;
    Ok((verdict, run.final_text, run.turns))
}

/// `Some(true)` for `CHECK: AGREE`, `Some(false)` for `CHECK: DISAGREE`, from the last such line.
fn verdict(text: &str) -> Option<bool> {
    text.lines().rev().find_map(|line| {
        let line = line.trim().trim_matches(|c| c == '*' || c == '`').trim();
        let rest = line.strip_prefix("CHECK:")?;
        match rest.trim().trim_matches(|c| c == '*' || c == '`').trim() {
            "AGREE" => Some(true),
            "DISAGREE" => Some(false),
            _ => None,
        }
    })
}

/// What the main agent is told when the checker disagrees.
fn reconcile(report: &str) -> String {
    let report: String = report
        .lines()
        .filter(|line| !line.contains("CHECK:"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "An independent checker re-derived the key results of this task from scratch and \
         disagrees with yours:\n\n<checker_report>\n{}\n</checker_report>\n\nThe checker can be \
         wrong too. For each disputed result, re-derive it from the original inputs and the \
         task's exact wording, decide with evidence which is right, and fix the deliverables if \
         they are wrong. Then give your final answer.",
        harness_core::truncate_middle(report.trim(), 12_000)
    )
}

/// One line for the session log when the checker agrees.
fn summary(report: &str) -> String {
    let line = report
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.contains("CHECK:"))
        .unwrap_or("agrees");
    crate::agent_cli::clip(line, 200)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_verdict_and_builds_the_reconcile_message() {
        assert_eq!(verdict("all good\nCHECK: AGREE"), Some(true));
        assert_eq!(verdict("**CHECK: DISAGREE**\n"), Some(false));
        assert_eq!(verdict("`CHECK: DISAGREE`"), Some(false));
        assert_eq!(verdict("I'll CHECK: later"), None);
        assert_eq!(verdict("CHECK: maybe"), None);
        let text =
            reconcile("efficiency: file says 0.55, I get 0.97 (fit on column B)\nCHECK: DISAGREE");
        assert!(text.contains("0.55, I get 0.97"));
        assert!(!text.contains("CHECK:"));
        assert_eq!(
            summary("Values match to 1e-9.\n\nCHECK: AGREE"),
            "Values match to 1e-9."
        );
    }
}
