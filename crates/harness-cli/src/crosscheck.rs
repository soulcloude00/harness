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
Another agent has finished the task below and is about to submit. Its arithmetic is usually \
right. When it is wrong, it is usually wrong in *interpretation*: which quantity a number in the \
data is, which convention or model the field uses, which formula the task means, what a label \
or unit refers to. Re-doing its calculation along the same reading reproduces the same wrong \
number, so that alone proves little. Your job is to find the readings it did not consider.\n\
1. Re-read the task and inputs from scratch. List the results a grader will check (values, \
files, formats, thresholds).\n\
2. For each graded value, list the forks: places where another reasonable reading of the task, \
the data or the field's conventions gives a different value. Work out the value under each \
reading (use scratch scripts).\n\
3. Decide which reading is best supported: the task's exact wording, how the data is laid out \
and labelled, the field's standard practice, and consistency (a model or convention chosen for \
one part should hold for the parts that depend on it).\n\
4. Compare each result with typical values for this kind of system or measurement. A result far \
from typical (an efficiency, yield, rate or constant that an expert would find surprising) is a \
sign of a misread: find which reading gives a typical value.\n\
5. Check the deliverables exist where the task says, in the required format.\n\
6. Do not change the deliverables or the other agent's files. Put scratch work under \
/tmp/arh-check.\n\
Be concrete: cite commands and numbers. Ignore style and polish. Answer `CHECK: DISAGREE` when a \
graded value is wrong under the best-supported reading, or when another reading is at least as \
well supported and changes a graded value; a fork you mention is not a caveat to set aside. \
Answer `CHECK: AGREE` only when the deliverable's reading is clearly the best supported. Finish \
with one final line, exactly `CHECK: AGREE` or `CHECK: DISAGREE`. Before it, for a \
disagreement, state each disputed result: the deliverable's value and reading, the alternative \
value and reading, and why the alternative is at least as well supported.";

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
    crate::agent_cli::report_usage_to_parent(&run.session, &prepared.ledger);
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
         wrong too. For each disputed result, weigh both readings against the task's exact \
         wording, the data and the field's conventions, work out the value under the better one, \
         and fix the deliverables if they are wrong. Say which reading you chose and why. Then \
         give your final answer.",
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
