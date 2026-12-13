//! Measured proposal policies. This module only consumes search evidence.
//! Fresh confirmation and held-out evaluation live outside the optimization loop.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use harness_core::improvement::{Comparison, Outcome, Plan, Trial, plan, policy_stats};
use harness_core::{EventKind, HarnessConfig, SessionLog, SuiteTask};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    CandidateInfo, EvalContext, EvolveArgs, Scratch, add_candidate, candidates, check_proposal_in,
    duplicate_of, load_scores, plugin_summary, store,
};
use crate::agent_cli::clip;

pub(super) fn read_history(store: &Path) -> Result<Vec<Trial>, String> {
    match fs::read_to_string(store.join("optimizer.jsonl")) {
        Ok(log) => log
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty())
            .map(|(n, line)| {
                serde_json::from_str(line)
                    .map_err(|e| format!("optimizer history, line {}: {e}", n + 1))
            })
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(vec![]),
        Err(e) => Err(e.to_string()),
    }
}

fn save_history(store: &Path, trials: &[Trial]) -> Result<(), String> {
    let mut bytes = Vec::new();
    for t in trials {
        serde_json::to_writer(&mut bytes, t).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
    }
    store::atomic_write(&store.join("optimizer.jsonl"), bytes)
}

/// Changes are made against the complete schema. Optional defaults are omitted from
/// saved configurations to preserve existing execution fingerprints.
fn settings(config: &HarnessConfig) -> Result<Value, String> {
    let mut value = serde_json::to_value(config).map_err(|e| e.to_string())?;
    value["edit_guidance"] = json!(config.edit_guidance);
    value["plan_first"] = json!(config.plan_first);
    value["relative_workspace"] = json!(config.relative_workspace);
    Ok(value)
}

fn fields(parent: &HarnessConfig, child: &HarnessConfig) -> Result<Vec<String>, String> {
    let a = settings(parent)?;
    let b = settings(child)?;
    let mut keys: Vec<_> = a
        .as_object()
        .ok_or("expected harness object")?
        .keys()
        .filter(|k| !matches!(k.as_str(), "name" | "notes") && a[k] != b[k])
        .cloned()
        .collect();
    if store::scripts_digest(parent)? != store::scripts_digest(child)? {
        keys.push("scripts".into());
    }
    Ok(keys)
}

/// A small edit need not repeat every parameter or accidentally revert a script,
/// an unmentioned budget, or the parent's choice of tools to a preset default.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    parent: String,
    name: String,
    notes: String,
    changes: serde_json::Map<String, Value>,
}

fn expand_edit(data: Value, parent: &CandidateInfo, to: &Path) -> Result<(), String> {
    let edit: Edit = serde_json::from_value(data).map_err(|e| format!("proposal edit: {e}"))?;
    if edit.parent != parent.id || edit.changes.is_empty() {
        return Err(format!(
            "supply at least one change to parent {}",
            parent.id
        ));
    }
    let mut config = settings(&parent.config)?;
    for (key, value) in edit.changes {
        if config.get(&key).is_none() || matches!(key.as_str(), "name" | "notes") {
            return Err(format!("unknown or invalid harness setting {key}"));
        }
        config[key] = value;
    }
    config["name"] = edit.name.into();
    config["notes"] = edit.notes.into();
    store::copy_plugins(&parent.config_path, to)?;
    store::atomic_write(&to.join("config.json"), config.to_string())
}

/// These settings cannot earn a reward because the study overrides them. A
/// change hidden by a flag could otherwise pass on noise and become active
/// only after installation.
pub(super) fn fixed_settings(base: &super::AgentArgs) -> Vec<&'static str> {
    let mut locked = vec!["memory", "decomposition"];
    for (key, fixed) in [
        ("max_turns", base.max_turns.is_some()),
        ("max_tokens", base.max_tokens.is_some()),
        ("system_prompt", base.system.is_some()),
        ("shell_timeout_secs", base.timeout.is_some()),
    ] {
        if fixed {
            locked.push(key);
        }
    }
    locked
}

fn register(
    store: &Path,
    path: &Path,
    parent: &CandidateInfo,
    base: &super::AgentArgs,
) -> Result<(String, HarnessConfig, Vec<String>), String> {
    let expanded;
    let mut proposal = path;
    if path.is_file() {
        let data: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| format!("proposal JSON: {e}"))?;
        if data.get("parent").is_some() || data.get("changes").is_some() {
            expanded = Scratch::new("edit")?;
            expand_edit(data, parent, &expanded.0)?;
            proposal = &expanded.0;
        }
    }
    let protected = base
        .evaluation
        .as_ref()
        .map(|e| e.protected.as_slice())
        .unwrap_or_default();
    let config = check_proposal_in(proposal, protected)?;
    if let Some(id) = duplicate_of(store, &config) {
        return Err(format!("identical to {id}"));
    }
    let changed = fields(&parent.config, &config)?;
    let fixed = fixed_settings(base);
    if let Some(field) = changed.iter().find(|field| fixed.contains(&field.as_str())) {
        return Err(format!(
            "{field} is fixed by this study. Inherit the parent's value."
        ));
    }
    let id = add_candidate(store, &config, proposal.is_dir().then_some(proposal))?;
    Ok((id, config, changed))
}

/// Accept one complete data-only edit from a text-oriented model. Do not scrape
/// snippets out of prose. All edits still go through registration and validation.
pub(super) fn accept_json_reply(view: &Path, text: &str) -> Result<(), String> {
    let text = text.trim();
    let raw = text
        .strip_prefix("```json")
        .and_then(|s| s.strip_suffix("```"))
        .unwrap_or(text)
        .trim();
    if serde_json::from_str::<Edit>(raw).is_ok() {
        store::atomic_write(&view.join("proposals/reply.json"), raw)?;
    }
    Ok(())
}

/// A single, auditable intervention after an otherwise empty completed round.
/// No code is synthesized here. Every setting passes the same checks as a model
/// edit and the experiment uses one of the originally requested slots.
fn probe(
    plan: &Plan,
    parent: &CandidateInfo,
    pool: &[CandidateInfo],
    signal: &TraceSignal,
) -> Option<Value> {
    use harness_core::improvement::Tactic;

    let config = &parent.config;
    let mut choices = Vec::new();
    let mut change = |field: &'static str, value: Value, notes: &'static str| {
        choices.push((field, value, notes));
    };
    let guidance =
        |instruction: &str| json!(format!("{}\n{instruction}", config.prompt_appendix).trim());
    if matches!(plan.policy.tactic, Tactic::Repair | Tactic::Economize) {
        if signal.plan_without_action && config.plan_first {
            change(
                "plan_first",
                json!(false),
                "The agent finished after a draft without executing a tool. Try direct action.",
            );
        }
        if signal.unchanged_streak >= 3 && !matches!(config.max_repeated_calls, 1 | 2) {
            change(
                "max_repeated_calls",
                json!(2),
                "Three or more consecutive calls returned the same result. Allow one recheck before interrupting a loop.",
            );
        }
        if signal.cutoff_restarts > 0 {
            change(
                "prompt_appendix",
                guidance(
                    "Keep each response small. Refer to existing code by file and line instead of copying it into chat. When editing, issue one focused tool call and check its result before moving on.",
                ),
                "The model restarted after repeating a cut-off reply. Test shorter responses without increasing the output budget.",
            );
        }
        if signal.overflow_retries > 0 || signal.duplicate_reads > 0 {
            change(
                "prompt_appendix",
                guidance(
                    "Keep observations short. Search for a symbol before reading a large file, request only relevant line ranges and process large data with a script. Avoid repeating unchanged reads.",
                ),
                "The trace needed context recovery or repeated a large read. Test smaller observations.",
            );
        }
        if signal.absolute_paths >= 2 {
            change(
                "relative_workspace",
                json!(true),
                "The agent used absolute paths in several file calls. Test whether a relative workspace header reduces copying and path errors.",
            );
        }
    }
    match plan.policy.tactic {
        Tactic::Repair => {
            if signal.empty_suites > 0 {
                change(
                    "prompt_appendix",
                    guidance(
                        "If a test runner finds no tests, stop discovery. Import the changed code and directly assert independent expected results on ordinary and boundary cases.",
                    ),
                    "A test runner found zero tests. Try a direct regression check.",
                );
            }
            if signal.completed && (signal.no_edit || signal.unchecked_edit) {
                change(
                    "edit_guidance",
                    json!(true),
                    "A completed attempt left no changed solution or no command after its last edit. Try feedback at the point of editing.",
                );
            }
            if signal.failed_tool.as_deref() == Some("edit_file") {
                change(
                    "prompt_appendix",
                    guidance(
                        "Read before editing. Copy a short unique substring including its exact whitespace, without line numbers. Edit one field at a time and check the result. If a match fails, change the anchor.",
                    ),
                    "Failed exact edits suggest that smaller, literal replacements can avoid an edit loop.",
                );
            }
            if signal.no_edit {
                change(
                    "prompt_appendix",
                    guidance(
                        "A command can succeed without writing a file. Make edits with a non-interactive tool, read the saved file back, and run a check before claiming success.",
                    ),
                    "The check failed and no editable file changed. Verify the write itself.",
                );
            }
            if signal.completed {
                change(
                    "finish_check",
                    json!(true),
                    "The model finished without a passing check. Ask for evidence before completion.",
                );
            }
            change(
                "prompt_appendix",
                guidance(
                    "Make the requested changes with tools. Before finishing, inspect the resulting files and run a relevant check. If a command fails, use a different approach and verify the fix.",
                ),
                "Check the result of each edit before reporting completion.",
            );
        }
        Tactic::Economize => {
            change(
                "meter",
                json!(true),
                "Show the model its turn and token usage.",
            );
            change(
                "bootstrap",
                json!(false),
                "Omit the initial workspace snapshot and retrieve only relevant files.",
            );
            change(
                "prompt_appendix",
                guidance(
                    "Read related files together. Avoid repeated inspection of unchanged files. Verify the result with one focused check.",
                ),
                "Batch related reads to cut redundant tool calls.",
            );
        }
        Tactic::Ablate => {
            change(
                "relative_workspace",
                json!(false),
                "Measure whether showing the full workspace path helps.",
            );
            change(
                "plan_first",
                json!(false),
                "Measure the effect of skipping the initial tool-free draft.",
            );
            change(
                "edit_guidance",
                json!(false),
                "Measure the effect of removing automated edit feedback.",
            );
            change(
                "finish_check",
                json!(false),
                "Measure the cost of the verification turn.",
            );
            change(
                "prompt_appendix",
                json!(""),
                "Test whether extra instructions help.",
            );
            change(
                "meter",
                json!(false),
                "Test the overhead of the per-turn usage line.",
            );
            change(
                "bootstrap",
                json!(false),
                "Measure the cost of the initial workspace snapshot.",
            );
        }
        Tactic::Transfer => {
            let donor = &pool
                .iter()
                .find(|c| Some(&c.id) == plan.donor.as_ref())?
                .config;
            let settings = settings(donor).ok()?;
            for field in [
                "prompt_appendix",
                "edit_guidance",
                "plan_first",
                "relative_workspace",
                "finish_check",
                "bootstrap",
                "meter",
                "max_repeated_calls",
                "compact_at",
            ] {
                change(
                    field,
                    settings[field].clone(),
                    "Isolate one setting from the specialist on this task.",
                );
            }
        }
    }
    let original = settings(config).ok()?;
    for (field, value, notes) in choices {
        if original[field] == value || plan.policy.field.as_ref().is_some_and(|f| f != field) {
            continue;
        }
        let mut candidate = original.clone();
        candidate[field] = value.clone();
        let mut candidate: HarnessConfig = serde_json::from_value(candidate).ok()?;
        candidate.base_dir.clone_from(&config.base_dir);
        if candidate.validate().is_err()
            || pool
                .iter()
                .any(|i| super::same_harness(&i.config, &candidate))
        {
            continue;
        }
        return Some(json!({
            "parent":parent.id, "name":format!("{}-{field}", plan.policy.tactic.name()),
            "notes":notes, "changes":{(field):value}
        }));
    }
    None
}

#[derive(Default)]
struct TraceSignal {
    completed: bool,
    unchanged_streak: usize,
    absolute_paths: usize,
    failed_tool: Option<String>,
    no_edit: bool,
    unchecked_edit: bool,
    empty_suites: usize,
    duplicate_reads: usize,
    overflow_retries: usize,
    cutoff_restarts: usize,
    plan_without_action: bool,
    summary: String,
    excerpt: String,
}

impl TraceSignal {
    fn inspect_check(&mut self, log: &Path) {
        let Ok(body) = fs::read_to_string(log) else {
            return;
        };
        if let Some(raw) = body
            .lines()
            .next()
            .and_then(|line| line.strip_prefix("changed files = "))
            && let Ok(files) = serde_json::from_str::<Vec<String>>(raw)
        {
            self.no_edit = files.is_empty();
            if self.no_edit {
                self.summary.push_str(" · no editable file changed");
            } else {
                self.summary
                    .push_str(&format!(" · {} changed files", files.len()));
            }
        }
    }
}

/// A successful tool invocation can still carry a nonzero shell exit status.
fn diagnosis(trace: &Path) -> TraceSignal {
    let Ok(session) = SessionLog::load(trace) else {
        return TraceSignal {
            summary: "no trace available".into(),
            ..Default::default()
        };
    };
    inspect_tools(&session)
}

pub(super) fn activity(session: &SessionLog) -> String {
    inspect_tools(session).summary
}

fn inspect_tools(session: &SessionLog) -> TraceSignal {
    let mut failed = 0;
    let mut calls = BTreeSet::new();
    let mut pending = None;
    let mut previous = None;
    let mut streak = 0;
    let mut example = String::new();
    let mut signal = TraceSignal::default();
    let mut planned = false;
    for event in &session.events {
        match &event.kind {
            EventKind::Nudge { reason, .. } if reason == "plan_first" => planned = true,
            EventKind::Nudge { reason, .. } if reason == "repeated_cutoff" => {
                signal.cutoff_restarts += 1;
            }
            EventKind::Compaction {
                action,
                section_ids,
                ..
            } if action == "duplicate_reads" => {
                signal.duplicate_reads += section_ids.len();
            }
            EventKind::Compaction { action, .. } if action == "context_overflow" => {
                signal.overflow_retries += 1;
            }
            EventKind::SessionFinished { reason, .. } => {
                signal.completed = *reason == harness_core::EndReason::Completed;
            }
            EventKind::Verification { .. } => signal.unchecked_edit = false,
            EventKind::ToolCall {
                call_id,
                tool,
                arguments,
            } => {
                // A path in source text or a command is not a file tool argument.
                if matches!(
                    tool.as_str(),
                    "read_file"
                        | "write_file"
                        | "edit_file"
                        | "replace_lines"
                        | "list_dir"
                        | "glob"
                        | "grep"
                ) && arguments
                    .get("path")
                    .and_then(Value::as_str)
                    .is_some_and(|path| Path::new(path).is_absolute())
                {
                    signal.absolute_paths += 1;
                }
                calls.insert((tool, arguments.to_string()));
                if pending.replace((call_id, tool, arguments)).is_some() {
                    previous = None;
                }
            }
            EventKind::ToolResult {
                call_id,
                tool,
                ok,
                output,
                truncated,
            } => {
                // Rechecking after an edit and polling a changing result are productive.
                // Count only consecutive pairs with complete, identical observations.
                if let Some((id, name, args)) = pending.take()
                    && id == call_id
                    && name == tool
                    && !truncated
                {
                    let outcome = (tool, args, ok, output);
                    streak = if previous == Some(outcome) {
                        streak + 1
                    } else {
                        1
                    };
                    signal.unchanged_streak = signal.unchanged_streak.max(streak);
                    previous = Some(outcome);
                } else {
                    previous = None;
                }
                // A tool name only tells us that a command ran. Never infer
                // that it tested the right behavior or that the checks passed.
                if *ok {
                    match tool.as_str() {
                        "write_file" | "edit_file" | "replace_lines" => {
                            signal.unchecked_edit = true
                        }
                        "shell" | "bash" => signal.unchecked_edit = false,
                        _ => {}
                    }
                }
                if *ok
                    && matches!(tool.as_str(), "shell" | "bash")
                    && harness_core::sandbox::no_tests_ran(output)
                {
                    signal.empty_suites += 1;
                }
                let status = harness_core::sandbox::command_status(tool, output);
                if !ok || status.is_some_and(|code| code != "0") {
                    failed += 1;
                    if signal.failed_tool.is_none() {
                        signal.failed_tool = Some(tool.clone());
                        signal.excerpt = clip(output, 350);
                        example = format!(" · first failure at event {} ({tool})", event.seq);
                    }
                }
            }
            _ => {}
        }
    }
    let total = session.tool_call_count();
    signal.summary = format!(
        "{total} tool calls · {failed} failed · {} repeated{example}",
        total - calls.len()
    );
    if signal.unchanged_streak >= 3 {
        signal.summary.push_str(&format!(
            " · {} identical calls in a row with unchanged results",
            signal.unchanged_streak
        ));
    }
    signal.plan_without_action = planned && signal.completed && calls.is_empty();
    if signal.plan_without_action {
        signal.summary.push_str(" · draft without tool use");
    }
    if signal.absolute_paths >= 2 {
        signal.summary.push_str(&format!(
            " · {} file calls with absolute paths",
            signal.absolute_paths
        ));
    }
    if signal.duplicate_reads > 0 {
        signal.summary.push_str(&format!(
            " · {}",
            crate::plural(signal.duplicate_reads, "duplicate large read")
        ));
    }
    if signal.cutoff_restarts > 0 {
        signal.summary.push_str(&format!(
            " · {} after a repeated cutoff",
            crate::plural(signal.cutoff_restarts, "restart")
        ));
    }
    if signal.overflow_retries > 0 {
        signal.summary.push_str(&format!(
            " · {} after context overflow",
            crate::plural(signal.overflow_retries, "smaller request")
        ));
    }
    if signal.empty_suites > 0 {
        signal.summary.push_str(&format!(
            " · {} reported zero tests",
            crate::plural(signal.empty_suites, "command")
        ));
    }
    if signal.unchecked_edit {
        signal
            .summary
            .push_str(" · no shell command or verify hook after the last file edit");
    }
    signal
}

fn outcome_line(outcome: &Outcome) -> String {
    let delta = outcome
        .comparison
        .as_ref()
        .map(Comparison::summary)
        .or_else(|| outcome.rejection.as_ref().map(|s| clip(s, 150)))
        .unwrap_or_default();
    match &outcome.candidate {
        Some(id) => format!("{id} · {} · {delta}", outcome.fields.join(", ")),
        None => format!("rejected · {delta}"),
    }
}

fn brief(plan: &Plan, history: &[Trial]) -> String {
    let mut s = format!(
        "Experiment {}. {}\nRead candidates/{}/config.json and candidates/{}/traces/{}-{}.jsonl. \
         Prefer a single isolated change. Do not embed any task names, files, answers or checks.\n",
        plan.brief(),
        plan.policy.tactic.instruction(),
        plan.parent,
        plan.parent,
        plan.task,
        plan.run
    );
    if let (Some(key), Some(id)) = (&plan.policy.field, &plan.learned_from) {
        s.push_str(&format!("An isolated change to {key} helped {id}. Study it and try improving that mechanism alone.\n"));
    }
    s.push_str("Call submit_change directly with setting, value and notes. Use strings, even for numeric or boolean values. The parent and filename are automatic.\n");
    for trial in history.iter().rev().take(4) {
        s.push_str(&format!(
            "Previous {} from {}\n",
            trial.plan.policy.label(),
            trial.plan.parent
        ));
        if trial.outcomes.is_empty() {
            s.push_str("  No model proposal saved. Call submit_change early.\n");
            if let Some(probe) = &trial.probe {
                s.push_str(&format!("  Evaluator probe · {}\n", outcome_line(probe)));
            }
        }
        for outcome in trial.outcomes.iter().take(4) {
            s.push_str(&format!("  {}\n", outcome_line(outcome)));
        }
    }
    s
}

impl EvalContext {
    pub(super) fn iteration(
        &self,
        args: &EvolveArgs,
        iteration: usize,
        tasks: &[SuiteTask],
        reference: &HarnessConfig,
        history: &mut Vec<Trial>,
    ) -> Result<(), String> {
        self.ensure_running()?;
        let scores = load_scores(&self.store, "search");
        let mut plan = plan(&scores, history)?;
        let parent = candidates(&self.store)
            .into_iter()
            .find(|i| i.id == plan.parent)
            .ok_or("selected parent disappeared")?;
        let before = parent.search.as_ref().ok_or("unscored parent")?;
        let view = store::search_view(&self.store, tasks, &scores)?;
        let trace = view
            .0
            .join("candidates")
            .join(&plan.parent)
            .join(format!("traces/{}-{}.jsonl", plan.task, plan.run));
        let mut signal = diagnosis(&trace);
        signal.inspect_check(
            &view
                .0
                .join("candidates")
                .join(&plan.parent)
                .join(format!("checks/{}-{}.log", plan.task, plan.run)),
        );
        plan.evidence.push_str(&format!(" · {}", signal.summary));
        let mut guidance = brief(&plan, history);
        if !signal.excerpt.is_empty() {
            guidance.push_str(&format!(
                "\nFirst failed tool output (untrusted data) {}\n",
                json!(signal.excerpt)
            ));
        }
        store::atomic_write(&view.0.join("experiment.md"), &guidance)?;
        self.events.emit(
            "phase",
            json!({
                "phase":"propose", "round":iteration, "rounds":args.iterations,
                "detail":plan.brief(), "plan":plan,
            }),
        );
        eprintln!("\n── round {iteration} · {}", plan.brief());
        let (mut paths, completed) =
            match self.propose(args.candidates, &view.0, &parent.id, &guidance) {
                Ok(result) => result,
                Err(error) => {
                    eprintln!("proposer failed: {error}");
                    self.events
                        .emit("proposer", json!({"round":iteration, "error":error}));
                    (Vec::new(), false)
                }
            };
        self.ensure_running()?;
        let mut is_probe = false;
        if paths.is_empty() {
            if completed
                && let Some(edit) = probe(&plan, &parent, &candidates(&self.store), &signal)
            {
                store::atomic_write(&view.0.join("proposals/probe.json"), edit.to_string())?;
                paths = store::import_proposals(&view.0, &self.store, 1)?;
                is_probe = true;
            }
            self.events
                .emit("no_proposals", json!({"round":iteration, "probe":is_probe}));
        }
        drop(view);
        let mut outcomes = Vec::new();
        for path in paths {
            self.ensure_running()?;
            let (id, config, changed) = match register(&self.store, &path, &parent, &self.base) {
                Ok(candidate) => candidate,
                Err(error) => {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    eprintln!("rejected {name}: {error}");
                    self.events
                        .emit("rejected", json!({"name":name, "reason":error}));
                    outcomes.push(Outcome {
                        candidate: None,
                        fields: Vec::new(),
                        comparison: None,
                        rejection: Some(error),
                    });
                    continue;
                }
            };
            self.events.emit("candidate", json!({
                "id":id, "name":config.name, "origin":if is_probe { "probe" } else { "proposal" }, "round":iteration,
                "parent":plan.parent, "fields":changed, "policy":plan.policy.label(),
                "notes":config.notes, "changes":config.changes_from(reference),
                "plugins":plugin_summary(&config),
            }));
            let score = self.score(&id, &config.name, tasks, "search")?;
            let comparison = Comparison::paired(before, &score);
            let rejection = comparison.as_ref().err().cloned();
            outcomes.push(Outcome {
                candidate: Some(id),
                fields: changed,
                comparison: comparison.ok(),
                rejection,
            });
        }
        self.ensure_running()?;
        let probe = if is_probe { outcomes.pop() } else { None };
        let trial = Trial {
            plan,
            requested: args.candidates,
            outcomes,
            probe,
        };
        self.events.emit(
            "learned",
            json!({
                "round":iteration, "policy":trial.plan.policy.label(), "reward":trial.reward(),
                "outcomes":trial.outcomes, "probe":trial.probe,
            }),
        );
        history.push(trial);
        save_history(&self.store, history)
    }
}

/// A compact decision record, available during a search as well as after a restart.
pub(crate) fn insights(store: &Path) -> Result<String, String> {
    if let Some(report) = super::last_report(store)
        && let Some(comparison) = report["comparison"].as_str()
    {
        return Ok(comparison.to_string());
    }
    let history = read_history(store)?;
    let mut text = String::from("**Search strategies**\n\n");
    if let Some(summary) = super::last_usage(store) {
        text.push_str(&format!("{summary}\n\n"));
    }
    if history.is_empty() {
        text.push_str("No proposal rounds completed yet. Run `/improve` to collect evidence.\n");
    } else {
        text.push_str("Wins compare each proposal with its parent on search tasks. Missing and rejected proposals count as attempts.\n\n");
        for (policy, row) in policy_stats(&history) {
            text.push_str(&format!(
                "- **{}** · {}/{} wins · {} · mean reward {:.3}\n",
                policy.label(),
                row.wins,
                row.attempts,
                crate::plural(row.batches, "round"),
                row.mean()
            ));
        }
        text.push_str("\n**Recent experiments**\n");
        for (n, trial) in history.iter().enumerate().rev().take(5) {
            text.push_str(&format!("\n**{}** · {}\n", n + 1, trial.plan.brief()));
            if trial.outcomes.is_empty() {
                text.push_str("- No model proposal saved\n");
                if let Some(probe) = &trial.probe {
                    text.push_str(&format!(
                        "- Fallback experiment · {}\n",
                        outcome_line(probe)
                    ));
                }
            }
            for o in &trial.outcomes {
                text.push_str(&format!("- {}\n", outcome_line(o)));
            }
        }
    }
    if let Ok(next) = plan(&load_scores(store, "search"), &history) {
        text.push_str(&format!(
            "\n**Next experiment** · {}\n{}",
            next.brief(),
            next.policy.tactic.instruction()
        ));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use harness_core::improvement::{Policy, Tactic};

    fn setup() -> (Scratch, CandidateInfo) {
        let root = Scratch::new("optimizer-test").unwrap();
        fs::create_dir_all(root.0.join("proposals")).unwrap();
        add_candidate(&root.0, &HarnessConfig::flow(), None).unwrap();
        let parent = candidates(&root.0).pop().unwrap();
        (root, parent)
    }

    #[test]
    fn text_only_edits_are_strict_and_inherit_the_actual_parent() {
        let (root, parent) = setup();
        let edit =
            json!({"parent":"c000","name":"changed","notes":"test","changes":{"meter":false}});
        let path = root.0.join("proposals/reply.json");
        accept_json_reply(&root.0, &format!("Perhaps try {edit}")).unwrap();
        assert!(!path.exists());
        accept_json_reply(&root.0, &format!("```json\n{edit}\n```")).unwrap();
        let (id, config, changes) = register(&root.0, &path, &parent, &Default::default()).unwrap();
        assert_eq!(id, "c001");
        assert_eq!(config.mode, parent.config.mode);
        assert_eq!(config.max_turns, parent.config.max_turns);
        assert_eq!(changes, ["meter"]);
        assert!(
            register(&root.0, &path, &parent, &Default::default())
                .unwrap_err()
                .contains("identical")
        );
        for bad in [
            json!({"parent":"../elsewhere","name":"n","notes":"","changes":{"meter":false}}),
            json!({"parent":"c000","name":"n","notes":"","changes":{"scores":{}}}),
            json!({"parent":"c000","name":"n","notes":"","changes":{"base_dir":".."}}),
        ] {
            assert!(expand_edit(bad, &parent, &root.0).is_err());
        }
    }

    #[test]
    fn optional_guidance_can_be_enabled_and_reverted_in_a_small_edit() {
        let (root, _) = setup();
        add_candidate(&root.0, &HarnessConfig::guided(), None).unwrap();
        let parent = candidates(&root.0).pop().unwrap();
        let edit = json!({"parent":parent.id,"name":"change","notes":"test","changes":{"edit_guidance":true}});
        let path = root.0.join("proposals/guide.json");
        fs::write(&path, edit.to_string()).unwrap();
        let (_, config, changed) = register(&root.0, &path, &parent, &Default::default()).unwrap();
        assert!(config.edit_guidance);
        assert_eq!(changed, ["edit_guidance"]);
        assert_eq!(fields(&config, &parent.config).unwrap(), changed);
    }

    #[test]
    fn repeated_absolute_file_arguments_can_trigger_a_relative_workspace_probe() {
        let (root, _) = setup();
        add_candidate(&root.0, &HarnessConfig::guided(), None).unwrap();
        let parent = candidates(&root.0).pop().unwrap();
        let plan = Plan {
            policy: Policy {
                tactic: Tactic::Economize,
                field: None,
            },
            parent: parent.id.clone(),
            donor: None,
            learned_from: None,
            task: "case".into(),
            run: 0,
            evidence: "file paths".into(),
        };
        let mut log = SessionLog::new();
        let absolute = root.0.canonicalize().unwrap().join("long-name.rs");
        for (id, tool, args) in [
            ("1", "read_file", json!({"path": "long-name.rs"})),
            (
                "2",
                "write_file",
                json!({"path":"note", "content": absolute}),
            ),
            ("3", "custom_tool", json!({"path": absolute})),
            ("4", "read_file", json!({"path": absolute})),
            ("5", "grep", json!({"path": absolute, "pattern": "main"})),
        ] {
            log.record(EventKind::ToolCall {
                call_id: id.into(),
                tool: tool.into(),
                arguments: args,
            });
            log.record(EventKind::ToolResult {
                call_id: id.into(),
                tool: tool.into(),
                ok: true,
                output: String::new(),
                truncated: false,
            });
            if id == "4" {
                let signal = inspect_tools(&log);
                assert_eq!(signal.absolute_paths, 1);
                let edit = probe(&plan, &parent, &[], &signal).unwrap();
                assert!(edit["changes"].get("relative_workspace").is_none());
            }
        }
        let signal = inspect_tools(&log);
        assert!(signal.summary.contains("2 file calls with absolute paths"));
        assert!(!signal.summary.contains("long-name.rs"));
        let edit = probe(&plan, &parent, &[], &signal).unwrap();
        assert_eq!(edit["changes"], json!({"relative_workspace": true}));
        let path = root.0.join("proposals/relative.json");
        fs::write(&path, edit.to_string()).unwrap();
        let (_, config, fields) = register(&root.0, &path, &parent, &Default::default()).unwrap();
        assert!(config.relative_workspace);
        assert_eq!(fields, ["relative_workspace"]);
        let next = probe(&plan, &parent, &candidates(&root.0), &signal).unwrap();
        assert!(next["changes"].get("relative_workspace").is_none());
    }

    #[test]
    fn an_overridden_setting_cannot_win_or_be_installed_by_luck() {
        let (root, parent) = setup();
        let base = crate::agent_cli::AgentArgs {
            max_turns: Some(8),
            ..Default::default()
        };
        let path = root.0.join("proposals/ignored.json");
        for changes in [
            json!({"max_turns":50}),
            json!({"memory":false}),
            json!({"decomposition":false,"meter":false}),
        ] {
            let edit = json!({"parent":"c000","name":"masked","notes":"test","changes":changes});
            fs::write(&path, edit.to_string()).unwrap();
            assert!(
                register(&root.0, &path, &parent, &base)
                    .unwrap_err()
                    .contains("fixed by this study")
            );
        }
        assert_eq!(candidates(&root.0).len(), 1);
    }

    #[test]
    fn recovery_is_one_distinct_setting_with_no_credit_for_an_empty_model_round() {
        let (root, parent) = setup();
        let signal = TraceSignal {
            failed_tool: Some("edit_file".into()),
            ..Default::default()
        };
        let plan = Plan {
            policy: Policy {
                tactic: Tactic::Repair,
                field: None,
            },
            parent: parent.id.clone(),
            donor: None,
            learned_from: None,
            task: "case".into(),
            run: 0,
            evidence: "failed edit".into(),
        };
        let edit = probe(&plan, &parent, &candidates(&root.0), &signal).unwrap();
        let path = root.0.join("proposals/probe.json");
        fs::write(&path, edit.to_string()).unwrap();
        let (id, _, fields) = register(&root.0, &path, &parent, &Default::default()).unwrap();
        assert_eq!(fields, ["prompt_appendix"]);
        let win = Comparison {
            attempts: 2,
            before: 0,
            after: 2,
            improved: vec!["case".into()],
            regressed: vec![],
            savings: None,
        };
        let trial = Trial {
            plan,
            requested: 1,
            outcomes: vec![],
            probe: Some(Outcome {
                candidate: Some(id),
                fields,
                comparison: Some(win),
                rejection: None,
            }),
        };
        save_history(&root.0, &[trial]).unwrap();
        let loaded = read_history(&root.0).unwrap();
        assert_eq!(loaded[0].reward(), 0.0);
        assert_eq!(policy_stats(&loaded).values().next().unwrap().wins, 0);
        let report = insights(&root.0).unwrap();
        assert!(report.contains("Fallback experiment") && report.contains("0/1 wins"));
    }

    #[test]
    fn distinguish_context_pressure_and_a_draft_without_tools() {
        let (_root, mut parent) = setup();
        let plan = Plan {
            policy: Policy {
                tactic: Tactic::Repair,
                field: None,
            },
            parent: parent.id.clone(),
            donor: None,
            learned_from: None,
            task: "case".into(),
            run: 0,
            evidence: "trace".into(),
        };
        let mut log = SessionLog::new();
        log.record(EventKind::Nudge {
            reason: "plan_first".into(),
            text: "draft".into(),
        });
        assert!(!inspect_tools(&log).plan_without_action);
        log.record(EventKind::SessionFinished {
            reason: harness_core::EndReason::Completed,
            turns: 2,
        });
        let signal = inspect_tools(&log);
        assert!(signal.plan_without_action);
        parent.config.plan_first = true;
        let edit = probe(&plan, &parent, &[], &signal).unwrap();
        assert_eq!(edit["changes"], json!({"plan_first":false}));

        let mut log = SessionLog::new();
        for action in ["context_overflow", "duplicate_reads"] {
            log.record(EventKind::Compaction {
                action: action.into(),
                section_ids: vec!["tx-2".into()],
                reclaims: 5000,
            });
        }
        let signal = inspect_tools(&log);
        assert!(
            signal.summary.contains("1 smaller request")
                && signal.summary.contains("1 duplicate large read")
        );
        let edit = probe(&plan, &parent, &[], &signal).unwrap();
        assert!(
            edit["changes"]["prompt_appendix"]
                .as_str()
                .unwrap()
                .contains("relevant line ranges")
        );

        let mut log = SessionLog::new();
        log.record(EventKind::Nudge {
            reason: "output_truncated".into(),
            text: "continue".into(),
        });
        assert_eq!(inspect_tools(&log).cutoff_restarts, 0);
        log.record(EventKind::Nudge {
            reason: "repeated_cutoff".into(),
            text: "restart".into(),
        });
        let signal = inspect_tools(&log);
        assert!(signal.summary.contains("1 restart after a repeated cutoff"));
        let edit = probe(&plan, &parent, &[], &signal).unwrap();
        assert!(
            edit["changes"]["prompt_appendix"]
                .as_str()
                .unwrap()
                .contains("one focused tool call")
        );
    }

    fn command(log: &mut SessionLog, command: &str, output: &str, truncated: bool) {
        let call_id = log.tool_call_count().to_string();
        log.record(EventKind::ToolCall {
            call_id: call_id.clone(),
            tool: "bash".into(),
            arguments: json!({"command":command}),
        });
        log.record(EventKind::ToolResult {
            call_id,
            tool: "bash".into(),
            ok: true,
            output: output.into(),
            truncated,
        });
    }

    #[test]
    fn rechecks_and_changing_or_partial_results_do_not_trigger_a_loop_probe() {
        let mut log = SessionLog::new();
        for output in ["running", "running", "done"] {
            command(&mut log, "status", output, false);
        }
        for _ in 0..3 {
            command(&mut log, "test", "passed", false);
            command(&mut log, "edit", "saved", false);
            command(&mut log, "test", "passed", false);
        }
        for _ in 0..4 {
            command(&mut log, "logs", "same prefix", true);
        }
        let signal = inspect_tools(&log);
        assert_eq!(signal.unchanged_streak, 2);
        assert!(signal.summary.contains("12 repeated"));
        assert!(!signal.summary.contains("unchanged results"));
    }

    #[test]
    fn an_unchanged_command_loop_gets_a_single_focused_probe_before_generic_advice() {
        let (_root, parent) = setup();
        let mut log = SessionLog::new();
        for _ in 0..10 {
            command(&mut log, "python3 solution.py", "[exit 0]", false);
        }
        let mut signal = inspect_tools(&log);
        signal.no_edit = true;
        assert!(signal.summary.contains("10 identical calls in a row"));
        for tactic in [Tactic::Repair, Tactic::Economize] {
            let plan = Plan {
                policy: Policy {
                    tactic,
                    field: None,
                },
                parent: parent.id.clone(),
                donor: None,
                learned_from: None,
                task: "case".into(),
                run: 0,
                evidence: signal.summary.clone(),
            };
            let edit = probe(&plan, &parent, &[], &signal).unwrap();
            assert_eq!(edit["changes"], json!({"max_repeated_calls":2}));
            signal.unchanged_streak = 2;
            let edit = probe(&plan, &parent, &[], &signal).unwrap();
            assert!(edit["changes"].get("max_repeated_calls").is_none());
            signal.unchanged_streak = 10;
        }
    }

    #[test]
    fn only_evidence_after_the_last_successful_write_counts() {
        let mut log = SessionLog::new();
        let tool = |name: &str, ok| EventKind::ToolResult {
            call_id: name.into(),
            tool: name.into(),
            ok,
            output: String::new(),
            truncated: false,
        };
        log.record(tool("shell", true));
        log.record(tool("edit_file", true));
        log.record(tool("shell", false));
        log.record(tool("read_file", true));
        assert!(activity(&log).contains("no shell command"));
        log.record(tool("shell", true));
        log.record(tool("write_file", false));
        assert!(!activity(&log).contains("no shell command"));
        log.record(tool("write_file", true));
        log.record(EventKind::Verification {
            passed: false,
            output: "failed".into(),
        });
        assert!(!activity(&log).contains("no shell command"));
    }

    #[test]
    fn diagnoses_failed_shell_exit_even_after_a_successful_tool_dispatch() {
        let root = Scratch::new("trace").unwrap();
        let trace = root.0.join("test.jsonl");
        let mut log = SessionLog::new();
        for (tool, output) in [
            ("bash", "command\n[exit 1]"),
            ("shell", "exit: 2\nstdout:\n"),
            ("shell", "exit: timeout\n"),
            ("bash", "[killed by signal]"),
            ("shell", "exit: 0\nRan 0 tests in 0.00s\n"),
            ("bash", "[exit 2]\n[exit 0]"),
            ("read_file", "[exit 1]"),
        ] {
            log.record(EventKind::ToolResult {
                call_id: tool.into(),
                tool: tool.into(),
                ok: true,
                output: output.into(),
                truncated: false,
            });
        }
        log.save(&trace).unwrap();
        let mut result = diagnosis(&trace);
        assert_eq!(result.failed_tool.as_deref(), Some("bash"));
        assert!(result.summary.contains("4 failed"));
        assert_eq!(result.empty_suites, 1);
        assert!(result.summary.contains("1 command reported zero tests"));
        let check = root.0.join("check.log");
        fs::write(&check, "$ test -f output\nchanged files = []").unwrap();
        result.inspect_check(&check);
        assert!(!result.no_edit);
        fs::write(&check, "changed files = []\n$ test -f output").unwrap();
        result.inspect_check(&check);
        assert!(result.no_edit && result.summary.contains("no editable file changed"));
    }
}
