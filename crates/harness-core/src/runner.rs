use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use regex::Regex;
use wait_timeout::ChildExt;

use crate::agent::{materialize_command, render_agent_prompt, summarize_agent_result};
use crate::meta::{analyze, choose_hypothesis, memory_for_report};
use crate::metrics::{extract_all, extract_memory, improved, tail};
use crate::model::{
    CampaignConfig, CampaignLedger, ExperimentRecord, ExperimentStatus, MemoryKind, MemoryRecord,
    new_id, unix_now,
};
use crate::report::markdown_report;
use crate::store::CampaignStore;

const LOG_CAP_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct CommandOutcome {
    pub success: bool,
    pub timed_out: bool,
    pub exit_code: Option<i32>,
    pub duration_secs: f64,
    pub log_text: String,
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub level: &'static str,
    pub message: String,
}

pub fn validate_config(config: &CampaignConfig) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    if !config.root.exists() {
        out.push(Diagnostic {
            level: "error",
            message: format!("workspace does not exist: {}", config.root.display()),
        });
    }
    if config.run_command.trim().is_empty() {
        out.push(Diagnostic {
            level: "error",
            message: "run_command is empty".into(),
        });
    } else {
        let check = Command::new("sh")
            .arg("-n")
            .arg("-c")
            .arg(&config.run_command)
            .output();
        match check {
            Ok(output) if output.status.success() => out.push(Diagnostic {
                level: "ok",
                message: "run command has valid shell syntax".into(),
            }),
            Ok(output) => out.push(Diagnostic {
                level: "error",
                message: format!(
                    "run command shell syntax check failed: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                ),
            }),
            Err(e) => out.push(Diagnostic {
                level: "error",
                message: format!("unable to syntax-check run command: {e}"),
            }),
        }
    }
    if let Err(e) = Regex::new(&config.metric.regex) {
        out.push(Diagnostic {
            level: "error",
            message: format!("invalid primary metric regex: {e}"),
        });
    } else {
        out.push(Diagnostic {
            level: "ok",
            message: format!("primary metric `{}` regex compiles", config.metric.name),
        });
    }
    for pattern in &config.secondary_metrics {
        if let Err(e) = Regex::new(&pattern.regex) {
            out.push(Diagnostic {
                level: "error",
                message: format!("invalid secondary metric `{}` regex: {e}", pattern.name),
            });
        }
    }
    if config.editable_files.is_empty() {
        out.push(Diagnostic {
            level: "warn",
            message: "no editable files declared; agents cannot mutate anything".into(),
        });
    }
    for file in &config.immutable_files {
        let path = config.root.join(file);
        if path.exists() {
            out.push(Diagnostic {
                level: "ok",
                message: format!("immutable path exists: {file}"),
            });
        } else {
            out.push(Diagnostic {
                level: "warn",
                message: format!("immutable path is missing: {file}"),
            });
        }
    }
    for file in &config.editable_files {
        let path = config.root.join(file);
        if !path.exists() {
            out.push(Diagnostic {
                level: "warn",
                message: format!("editable path is missing: {file}"),
            });
        }
    }
    match &config.agent_command {
        Some(command) if command.contains("{{prompt_file}}") => {
            out.push(Diagnostic { level: "ok", message: "agent command receives a prompt file".into() });
        }
        Some(_) => out.push(Diagnostic {
            level: "warn",
            message: "agent command does not contain {{prompt_file}}; the agent may not receive instructions".into(),
        }),
        None => out.push(Diagnostic {
            level: "warn",
            message: "no agent command configured; post-baseline mutation steps will wait for a human".into(),
        }),
    }
    if git_output(&config.root, &["rev-parse", "--is-inside-work-tree"]).as_deref() == Some("true")
    {
        out.push(Diagnostic {
            level: "ok",
            message: "workspace is inside a git work tree".into(),
        });
    } else {
        out.push(Diagnostic {
            level: "warn",
            message: "workspace is not a git work tree; keep/discard cannot be branch-isolated"
                .into(),
        });
    }
    if config.allow_git_revert {
        out.push(Diagnostic {
            level: "warn",
            message: "git reverts are enabled; failed experiments may reset editable mutations"
                .into(),
        });
    }
    out
}

pub fn run_next(
    store: &CampaignStore,
    ledger: &mut CampaignLedger,
) -> Result<ExperimentRecord, String> {
    let config = ledger.config.clone();
    let validation_errors = validate_config(&config)
        .into_iter()
        .filter(|d| d.level == "error")
        .map(|d| d.message)
        .collect::<Vec<_>>();
    if !validation_errors.is_empty() {
        return Err(validation_errors.join("; "));
    }

    let pending_path = store.harness_dir().join("pending_experiment.json");
    let pending = read_pending_experiment(&pending_path);
    let resuming = pending.is_some();
    let iteration = pending
        .as_ref()
        .map_or_else(|| ledger.next_iteration(), |record| record.iteration);
    let is_baseline = !resuming && ledger.experiments.is_empty();
    let experiment_id = pending
        .as_ref()
        .map_or_else(|| new_id("exp"), |record| record.id.clone());
    let experiment_dir = pending.as_ref().map_or_else(
        || store.experiment_dir(&experiment_id),
        |record| {
            fs::create_dir_all(&record.artifact_dir)
                .map_err(|e| format!("create {}: {e}", record.artifact_dir.display()))?;
            Ok(record.artifact_dir.clone())
        },
    )?;
    let prompt_file = experiment_dir.join("prompt.md");
    let log_file = experiment_dir.join("run.log");
    let agent_log_file = experiment_dir.join("agent.log");
    let hypothesis = pending.as_ref().map_or_else(
        || choose_hypothesis(ledger),
        |record| record.hypothesis.clone(),
    );
    if !resuming {
        let prompt = render_agent_prompt(&config, ledger, &experiment_id, &experiment_dir);
        fs::write(&prompt_file, prompt)
            .map_err(|e| format!("write {}: {e}", prompt_file.display()))?;
    }

    let commit_before = pending
        .as_ref()
        .and_then(|record| record.commit_before.clone())
        .or_else(|| git_output(&config.root, &["rev-parse", "--short=7", "HEAD"]));
    let mut status = ExperimentStatus::Planned;
    let mut decision_reason = String::new();
    let mut metric_value = None;
    let mut memory_mb = None;
    let mut metrics = std::collections::BTreeMap::new();
    let mut duration_secs = None;
    let mut log_tail = String::new();
    let mut evaluate = true;

    store.event(
        "info",
        &format!("experiment {experiment_id} iteration {iteration} started"),
    )?;

    if !is_baseline && !resuming {
        if let Some(template) = config
            .agent_command
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let command = materialize_command(
                template,
                &config,
                &prompt_file,
                &experiment_id,
                &experiment_dir,
            );
            store.event(
                "info",
                &format!("experiment {experiment_id}: invoking agent"),
            )?;
            let agent = execute_shell(
                &command,
                &config.root,
                &agent_log_file,
                Duration::from_secs(config.agent_timeout_secs),
                &[
                    ("HARNESS_WORKSPACE", config.root.to_string_lossy().as_ref()),
                    ("HARNESS_PROMPT", prompt_file.to_string_lossy().as_ref()),
                    ("HARNESS_EXPERIMENT_ID", experiment_id.as_str()),
                    (
                        "HARNESS_EXPERIMENT_DIR",
                        experiment_dir.to_string_lossy().as_ref(),
                    ),
                ],
            )?;
            if agent.timed_out {
                status = ExperimentStatus::Blocked;
                decision_reason = format!("agent exceeded {}s timeout", config.agent_timeout_secs);
                evaluate = false;
            } else if !agent.success {
                status = ExperimentStatus::Blocked;
                decision_reason =
                    format!("agent exited unsuccessfully (code {:?})", agent.exit_code);
                evaluate = false;
            }
            log_tail = tail(&agent.log_text, 30);
        } else if config.wait_for_human_when_no_agent {
            let record = ExperimentRecord {
                id: experiment_id.clone(),
                iteration,
                created_at: unix_now(),
                finished_at: None,
                is_baseline,
                hypothesis: hypothesis.clone(),
                mutation_summary: hypothesis.clone(),
                status: ExperimentStatus::WaitingForHuman,
                metric_value: None,
                memory_mb: None,
                metrics: std::collections::BTreeMap::new(),
                duration_secs: None,
                commit_before,
                commit_after: None,
                artifact_dir: experiment_dir.clone(),
                prompt_file: prompt_file.clone(),
                log_file: log_file.clone(),
                decision_reason: format!(
                    "no agent command configured; executable prompt written to {}. Mutate the editable files manually or connect an agent, then run the next step to evaluate that exact pending experiment.",
                    prompt_file.display()
                ),
                log_tail: String::new(),
                tags: Vec::new(),
            };
            write_pending_experiment(&pending_path, &record)?;
            store.event(
                "info",
                &format!(
                    "experiment {experiment_id} is waiting for a human/external mutation; prompt {}",
                    prompt_file.display()
                ),
            )?;
            return Ok(record);
        }
    }

    let mut commit_after = commit_before.clone();
    if evaluate {
        if config.auto_commit {
            let (commit, warning) = commit_editable_changes(&config, iteration);
            if let Some(commit) = commit {
                commit_after = Some(commit);
            }
            if let Some(warning) = warning {
                store.event("warn", &format!("experiment {experiment_id}: {warning}"))?;
            }
        }

        let outcome = execute_shell(
            &config.run_command,
            &config.root,
            &log_file,
            Duration::from_secs(config.time_budget_secs),
            &[
                ("HARNESS_WORKSPACE", config.root.to_string_lossy().as_ref()),
                ("HARNESS_EXPERIMENT_ID", experiment_id.as_str()),
                (
                    "HARNESS_EXPERIMENT_DIR",
                    experiment_dir.to_string_lossy().as_ref(),
                ),
            ],
        )?;
        duration_secs = Some(outcome.duration_secs);
        let mut measurement_text = outcome.log_text.clone();
        if let Some(metric_file) = &config.metric_file {
            let path = config.root.join(metric_file);
            if let Ok(extra) = fs::read_to_string(&path) {
                measurement_text.push('\n');
                measurement_text.push_str(&extra);
            }
        }
        let (primary, all_metrics) =
            extract_all(&config.metric, &config.secondary_metrics, &measurement_text)?;
        metric_value = primary;
        metrics = all_metrics;
        memory_mb = extract_memory(&config.metric, &measurement_text)?;
        if log_tail.is_empty() {
            log_tail = tail(&outcome.log_text, 30);
        } else {
            log_tail.push_str("\n--- evaluation tail ---\n");
            log_tail.push_str(&tail(&outcome.log_text, 20));
        }

        if outcome.timed_out {
            status = ExperimentStatus::Timeout;
            decision_reason = format!(
                "evaluation exceeded hard budget of {}s",
                config.time_budget_secs
            );
        } else if !outcome.success {
            status = ExperimentStatus::Crash;
            decision_reason = format!(
                "evaluation exited unsuccessfully (code {:?})",
                outcome.exit_code
            );
        } else if metric_value.is_none() {
            status = ExperimentStatus::Crash;
            decision_reason = format!(
                "evaluation succeeded but primary metric `{}` was not found",
                config.metric.name
            );
        } else {
            let candidate = metric_value.unwrap_or(f64::NAN);
            let incumbent = ledger.best_metric();
            if is_baseline {
                status = ExperimentStatus::Keep;
                decision_reason = "baseline established as the initial reference".into();
            } else if improved(config.metric.direction, candidate, incumbent) {
                status = ExperimentStatus::Keep;
                decision_reason = match incumbent {
                    Some(best) => {
                        format!("primary metric improved from {best:.6} to {candidate:.6}")
                    }
                    None => "first valid measurement after baseline failure".into(),
                };
            } else if simplification_win(&hypothesis, candidate, incumbent) {
                status = ExperimentStatus::Keep;
                decision_reason = "metric parity with an explicit simplification hypothesis".into();
            } else {
                status = ExperimentStatus::Discard;
                decision_reason = match incumbent {
                    Some(best) => format!(
                        "primary metric did not improve: incumbent {best:.6}, candidate {candidate:.6}"
                    ),
                    None => "no valid incumbent exists, but candidate was not accepted".into(),
                };
            }
        }

        if config.allow_git_revert
            && !is_baseline
            && matches!(
                status,
                ExperimentStatus::Discard | ExperimentStatus::Crash | ExperimentStatus::Timeout
            )
            && let Some(before) = commit_before.as_deref()
        {
            match git_revert(&config.root, before) {
                Ok(()) => {
                    decision_reason
                        .push_str("; editable mutation reverted to pre-experiment commit");
                    commit_after = Some(before.to_string());
                }
                Err(e) => {
                    decision_reason.push_str(&format!("; revert failed: {e}"));
                    store.event(
                        "error",
                        &format!("experiment {experiment_id}: revert failed: {e}"),
                    )?;
                }
            }
        }
    }

    let agent_summary = summarize_agent_result(&experiment_dir.join("agent_result.md"));
    let mutation_summary = agent_summary.unwrap_or_else(|| {
        if is_baseline {
            "untouched baseline".into()
        } else {
            hypothesis.clone()
        }
    });

    let record = ExperimentRecord {
        id: experiment_id.clone(),
        iteration,
        created_at: unix_now(),
        finished_at: Some(unix_now()),
        is_baseline,
        hypothesis: hypothesis.clone(),
        mutation_summary,
        status,
        metric_value,
        memory_mb,
        metrics,
        duration_secs,
        commit_before,
        commit_after,
        artifact_dir: experiment_dir.clone(),
        prompt_file,
        log_file,
        decision_reason: decision_reason.clone(),
        log_tail,
        tags: Vec::new(),
    };

    if resuming {
        let _ = fs::remove_file(&pending_path);
    }

    if record.status.counts_as_completed() {
        ledger
            .memory
            .push(memory_for_experiment(&record, ledger.best_metric()));
    }
    ledger.experiments.push(record.clone());

    if ledger.config.rsi.enabled
        && ledger.completed_count() > 0
        && ledger
            .completed_count()
            .is_multiple_of(ledger.config.rsi.meta_every.max(1))
    {
        let report = analyze(ledger);
        ledger.memory.push(memory_for_report(&report));
        if report.recommended_radius != ledger.config.rsi.mutation_radius {
            ledger.config.rsi.mutation_radius = report.recommended_radius;
            ledger.memory.push(MemoryRecord {
                id: new_id("meta"),
                kind: MemoryKind::MetaRecommendation,
                created_at: unix_now(),
                statement: format!(
                    "Meta-controller adapted mutation radius to {} based on keep/crash/stagnation statistics.",
                    report.recommended_radius.as_str()
                ),
                evidence: vec![record.id.clone()],
                confidence: 0.68,
            });
        }
    }

    store.save(ledger)?;
    let report = markdown_report(ledger);
    if let Err(e) = fs::write(store.report_path(), report) {
        store.event("warn", &format!("could not write report: {e}"))?;
    }
    store.event(
        level_for(status),
        &format!(
            "experiment {} finished as {}: {}",
            record.id,
            status.label(),
            decision_reason
        ),
    )?;
    Ok(record)
}

pub fn run_many(
    store: &CampaignStore,
    iterations: usize,
    mut progress: impl FnMut(&ExperimentRecord),
) -> Result<Vec<ExperimentRecord>, String> {
    let mut ledger = store.load()?;
    let mut records = Vec::new();
    for _ in 0..iterations.max(1) {
        let record = run_next(store, &mut ledger)?;
        let terminal = record.status != ExperimentStatus::WaitingForHuman;
        progress(&record);
        records.push(record.clone());
        if !terminal {
            break;
        }
        if ledger.completed_count() >= ledger.config.max_iterations {
            break;
        }
    }
    Ok(records)
}

pub fn execute_shell(
    command: &str,
    cwd: &Path,
    log_file: &Path,
    timeout: Duration,
    envs: &[(&str, &str)],
) -> Result<CommandOutcome, String> {
    if let Some(parent) = log_file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let log = File::create(log_file).map_err(|e| format!("create {}: {e}", log_file.display()))?;
    let log_clone = log
        .try_clone()
        .map_err(|e| format!("clone log handle: {e}"))?;
    let started = Instant::now();
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdout(log_clone)
        .stderr(log);
    for (key, value) in envs {
        cmd.env(key, value);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn `{command}` in {}: {e}", cwd.display()))?;
    let wait = child
        .wait_timeout(timeout)
        .map_err(|e| format!("wait for command: {e}"))?;
    let (timed_out, status) = match wait {
        Some(status) => (false, Some(status)),
        None => {
            let _ = child.kill();
            let _ = child.wait();
            (true, None)
        }
    };
    let log_text = read_text_capped(log_file, LOG_CAP_BYTES).unwrap_or_default();
    Ok(CommandOutcome {
        success: status.is_some_and(|s| s.success()),
        timed_out,
        exit_code: status.and_then(|s| s.code()),
        duration_secs: started.elapsed().as_secs_f64(),
        log_text,
    })
}

fn simplification_win(hypothesis: &str, candidate: f64, incumbent: Option<f64>) -> bool {
    let Some(best) = incumbent else { return false };
    let near_equal = (candidate - best).abs() <= 0.000_002;
    let words = hypothesis.to_ascii_lowercase();
    near_equal
        && ["simplif", "remove", "delete", "ablate", "complexity"]
            .iter()
            .any(|needle| words.contains(needle))
}

fn memory_for_experiment(record: &ExperimentRecord, previous_best: Option<f64>) -> MemoryRecord {
    let (kind, confidence) = match record.status {
        ExperimentStatus::Keep => (MemoryKind::PositiveResult, 0.76),
        ExperimentStatus::Discard => (MemoryKind::NegativeResult, 0.70),
        ExperimentStatus::Crash | ExperimentStatus::Timeout => (MemoryKind::CrashPattern, 0.62),
        _ => (MemoryKind::NegativeResult, 0.5),
    };
    let metric = record
        .metric_value
        .map_or("no valid metric".into(), |v| format!("metric {v:.6}"));
    let baseline = if record.is_baseline {
        " Baseline reference."
    } else {
        ""
    };
    let prior = previous_best.map_or_else(String::new, |b| format!(" Prior best was {b:.6}."));
    MemoryRecord {
        id: new_id("mem"),
        kind,
        created_at: unix_now(),
        statement: format!(
            "Iteration {}: {}. Outcome {} with {}.{} Reason: {}",
            record.iteration,
            record.hypothesis,
            record.status.label(),
            metric,
            if baseline.is_empty() {
                prior
            } else {
                baseline.into()
            },
            record.decision_reason
        ),
        evidence: vec![record.id.clone()],
        confidence,
    }
}

fn level_for(status: ExperimentStatus) -> &'static str {
    match status {
        ExperimentStatus::Keep => "info",
        ExperimentStatus::Discard => "warn",
        ExperimentStatus::Crash | ExperimentStatus::Timeout | ExperimentStatus::Blocked => "error",
        _ => "info",
    }
}

fn read_pending_experiment(path: &Path) -> Option<ExperimentRecord> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn write_pending_experiment(path: &Path, record: &ExperimentRecord) -> Result<(), String> {
    let data = serde_json::to_string_pretty(record)
        .map_err(|e| format!("serialize pending experiment: {e}"))?;
    fs::write(path, data).map_err(|e| format!("write {}: {e}", path.display()))
}

fn git_output(root: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn commit_editable_changes(
    config: &CampaignConfig,
    iteration: usize,
) -> (Option<String>, Option<String>) {
    if git_output(&config.root, &["rev-parse", "--is-inside-work-tree"]).as_deref() != Some("true")
    {
        return (
            None,
            Some("not a git work tree; skipping auto-commit".into()),
        );
    }
    let mut status_args = vec!["status", "--porcelain", "--"];
    status_args.extend(config.editable_files.iter().map(String::as_str));
    let dirty = git_output(&config.root, &status_args).unwrap_or_default();
    if dirty.trim().is_empty() {
        return (
            git_output(&config.root, &["rev-parse", "--short=7", "HEAD"]),
            None,
        );
    }
    let mut add_args = vec!["add", "--"];
    add_args.extend(config.editable_files.iter().map(String::as_str));
    if git_output(&config.root, &add_args).is_none() {
        return (None, Some("git add of editable files failed".into()));
    }
    let message = format!("experiment {iteration}: autonomous mutation");
    if git_output(&config.root, &["commit", "-m", &message, "--"]).is_none() {
        return (None, Some("git commit failed (identity, hooks, or no changes); continuing without a mutation commit".into()));
    }
    (
        git_output(&config.root, &["rev-parse", "--short=7", "HEAD"]),
        None,
    )
}

fn git_revert(root: &Path, commit: &str) -> Result<(), String> {
    let output = Command::new("git")
        .args(["reset", "--hard", commit])
        .current_dir(root)
        .output()
        .map_err(|e| format!("spawn git reset: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).trim().to_string())
    }
}

fn read_text_capped(path: &Path, cap: u64) -> Result<String, String> {
    let metadata = fs::metadata(path).map_err(|e| format!("stat {}: {e}", path.display()))?;
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if metadata.len() <= cap {
        let mut buf = String::new();
        file.read_to_string(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        return Ok(buf);
    }
    file.seek(SeekFrom::End(-(cap as i64)))
        .map_err(|e| format!("seek {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ResearchMode;
    use crate::templates::default_config;
    use std::path::PathBuf;

    #[test]
    fn shell_execution_captures_output_and_timeout() {
        let dir = std::env::temp_dir().join(format!("harness-cmd-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let log = dir.join("out.log");
        let ok = execute_shell(
            "printf 'score: 1.5\\n'",
            &dir,
            &log,
            Duration::from_secs(2),
            &[],
        )
        .unwrap();
        assert!(ok.success);
        assert!(ok.log_text.contains("score: 1.5"));
        let slow = execute_shell("sleep 2", &dir, &log, Duration::from_millis(80), &[]).unwrap();
        assert!(slow.timed_out);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn validation_catches_empty_command() {
        let mut config = default_config(ResearchMode::Benchmark, PathBuf::from("."), "x");
        config.run_command.clear();
        assert!(validate_config(&config).iter().any(|d| d.level == "error"));
    }

    #[test]
    fn simplification_can_win_at_parity() {
        assert!(simplification_win(
            "remove complexity and simplify",
            1.0,
            Some(1.0)
        ));
        assert!(!simplification_win("increase capacity", 1.0, Some(1.0)));
    }

    #[test]
    fn human_pending_experiment_resumes_instead_of_stacking() {
        let root = std::env::temp_dir().join(format!("harness-resume-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let config = default_config(ResearchMode::Benchmark, root.clone(), "Resume");
        let store = CampaignStore::init(config).unwrap();
        let mut ledger = store.load().unwrap();

        let baseline = run_next(&store, &mut ledger).unwrap();
        assert_eq!(baseline.status, ExperimentStatus::Keep);
        assert_eq!(ledger.experiments.len(), 1);

        let pending = run_next(&store, &mut ledger).unwrap();
        assert_eq!(pending.status, ExperimentStatus::WaitingForHuman);
        assert_eq!(
            ledger.experiments.len(),
            1,
            "waiting probes are not terminal ledger entries"
        );
        assert!(store.harness_dir().join("pending_experiment.json").exists());

        fs::write(
            root.join("src/strategy.py"),
            "def solve(data):\n    return sorted(data)\n",
        )
        .unwrap();
        let resumed = run_next(&store, &mut ledger).unwrap();
        assert!(matches!(
            resumed.status,
            ExperimentStatus::Keep | ExperimentStatus::Discard
        ));
        assert_eq!(resumed.iteration, pending.iteration);
        assert_eq!(ledger.experiments.len(), 2);
        assert!(!store.harness_dir().join("pending_experiment.json").exists());
        let _ = fs::remove_dir_all(root);
    }
}
