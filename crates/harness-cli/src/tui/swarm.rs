//! Background swarm: an orchestrator that runs beside the chat.
//!
//! The main session hands over a one-line brief and goes back to the conversation. The
//! orchestrator then works on its own thread:
//!
//! 1. **Contract**: an agent explores the workspace and writes a contract: shared interfaces and
//!    conventions, one owner per file, and the shell checks that decide success.
//! 2. **Builders**: one agent per file, in parallel. Each works in its own scratch copy of the
//!    workspace (the OS sandbox confines its writes there) and only the file it owns is merged
//!    back, so builders never collide and stray edits never land.
//! 3. **Checks**: the contract's checks run against the merged workspace.
//! 4. **Reviewers**: read-only agents compare the files with the contract and the check output.
//! 5. **Fixes**: a fixer applies the findings and repairs failing checks, then the checks rerun.
//! 6. **Report**: one summary, the only thing that reaches the main session.
//!
//! Sub-agent chatter stays here. The chat sees a single live status line, plus an approval card
//! when an action needs a human decision.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use harness_core::{
    Agent, AgentRun, ApprovalDecision, Approver, CancelToken, EndReason, EndpointSpec,
    ModelProfile, Permission, SandboxPolicy, SandboxRequest, SessionLog, ToolCall,
    read_usage_ledger, safe_env,
};
use serde::{Deserialize, Serialize};

use super::worker::{Decision, always_key};
use crate::agent_cli::{AgentArgs, ApprovalMode};

/// Builders running at once (a local server serves a few requests well, not dozens).
const PARALLEL: usize = 4;
const MAX_FILES: usize = 8;
const MAX_CHECKS: usize = 4;
const FIX_ROUNDS: usize = 2;
/// Output budget per reply for swarm agents.
const SWARM_MAX_TOKENS: usize = 16_384;
/// Workspaces larger than this are not copied for builders.
const STAGE_LIMIT: u64 = 300 * 1024 * 1024;
/// Folders never copied into a builder's scratch workspace or counted as its edits.
const SKIP: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".arh",
    "dist",
    "build",
    ".next",
    ".mypy_cache",
    ".pytest_cache",
    ".DS_Store",
];

/// What the orchestrator tells the chat.
pub enum Update {
    Status(Status),
    /// An action needs a human decision; the card shows `label`.
    Approval {
        label: String,
        call: ToolCall,
        reply: Sender<Decision>,
    },
    Done(Result<Report, String>),
}

/// The live status line's data.
#[derive(Clone, Debug, Default)]
pub struct Status {
    pub phase: String,
    pub tokens: u64,
    /// Agent name and its state (working, done, failed, …), in start order.
    pub agents: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct Report {
    /// One line for the chat: files, checks, review.
    pub headline: String,
    /// The full markdown report the main agent receives.
    pub text: String,
    pub ok: bool,
}

/// The orchestrator's plan. The JSON shape is what the contract agent must produce.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Contract {
    #[serde(default)]
    pub summary: String,
    /// Shared interfaces, names, signatures, and conventions every builder follows.
    #[serde(default)]
    pub contract: String,
    #[serde(default)]
    pub files: Vec<FileTask>,
    /// Shell commands run from the workspace root; exit 0 means success.
    #[serde(default)]
    pub checks: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct FileTask {
    pub path: String,
    #[serde(default)]
    pub task: String,
}

#[derive(Clone, Debug, Default)]
struct Built {
    path: String,
    agent: String,
    written: bool,
    lines: usize,
    /// Files the builder changed outside its ownership; not merged.
    discarded: Vec<String>,
    end: String,
}

#[derive(Clone, Debug)]
struct CheckResult {
    command: String,
    passed: bool,
    output: String,
    /// Why it did not run (denied by the approver), if it did not.
    skipped: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Finding {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub issue: String,
}

pub type Notify = Arc<dyn Fn(Update) + Send + Sync>;

pub struct Swarm {
    pub id: String,
    pub goal: String,
    pub spec: EndpointSpec,
    pub profile: ModelProfile,
    pub agent: AgentArgs,
    pub root: PathBuf,
    pub mode: Arc<Mutex<ApprovalMode>>,
    pub cancel: CancelToken,
    pub notify: Notify,
    status: Mutex<Status>,
    always: Arc<Mutex<BTreeSet<String>>>,
}

impl Swarm {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        goal: String,
        spec: EndpointSpec,
        profile: ModelProfile,
        agent: AgentArgs,
        root: PathBuf,
        mode: Arc<Mutex<ApprovalMode>>,
        cancel: CancelToken,
        notify: Notify,
    ) -> Self {
        // Team members work in scratch copies but share the project's memory.
        let mut agent = agent;
        agent.memory_root.get_or_insert_with(|| root.clone());
        Self {
            id,
            goal,
            spec,
            profile,
            agent,
            root,
            mode,
            cancel,
            notify,
            status: Mutex::new(Status::default()),
            always: Arc::new(Mutex::new(BTreeSet::new())),
        }
    }

    /// Run to completion on the current thread and send `Update::Done`.
    pub fn run(self) {
        let result = self.execute();
        (self.notify)(Update::Done(result));
    }

    fn execute(&self) -> Result<Report, String> {
        let started = Instant::now();
        let logs = crate::config::data_dir().join("swarms").join(&self.id);
        std::fs::create_dir_all(&logs).map_err(|e| format!("create {}: {e}", logs.display()))?;
        std::fs::write(logs.join("goal.md"), &self.goal).map_err(|e| e.to_string())?;

        self.phase("writing the contract");
        let contract = if self.spec.endpoint == "demo" {
            Some(demo_contract(&self.goal))
        } else {
            self.write_contract(&logs)?
        };
        let Some(contract) = contract else {
            return self.solo(&logs, started);
        };
        let json = serde_json::to_string_pretty(&contract).map_err(|e| e.to_string())?;
        std::fs::write(logs.join("contract.json"), json).map_err(|e| e.to_string())?;
        self.stop_if_cancelled()?;

        self.phase(&format!("building {} file(s)", contract.files.len()));
        let built = self.build(&contract, &logs)?;
        self.stop_if_cancelled()?;

        self.phase("running checks");
        let mut checks = self.run_checks(&contract.checks);
        self.stop_if_cancelled()?;

        self.phase("reviewing");
        let findings = self.review(&contract, &checks, &logs);
        self.stop_if_cancelled()?;

        let mut rounds = 0;
        let mut fixed_findings = false;
        while rounds < FIX_ROUNDS
            && (checks.iter().any(|c| !c.passed && c.skipped.is_none())
                || (rounds == 0 && !findings.is_empty()))
        {
            rounds += 1;
            self.phase(&format!("fixing (round {rounds})"));
            let failing: Vec<&CheckResult> = checks.iter().filter(|c| !c.passed).collect();
            let review = if rounds == 1 { &findings[..] } else { &[] };
            self.fix(&contract, &failing, review, rounds, &logs)?;
            fixed_findings |= rounds == 1 && !findings.is_empty();
            self.stop_if_cancelled()?;
            self.phase("rerunning checks");
            checks = self.run_checks(&contract.checks);
        }

        let report = self.report(
            &contract,
            &built,
            &checks,
            &findings,
            fixed_findings,
            rounds,
            started,
            &logs,
        );
        let _ = std::fs::write(logs.join("report.md"), &report.text);
        Ok(report)
    }

    // ── phases ───────────────────────────────────────────────────────

    /// An agent explores the workspace (in a scratch copy, so nothing it writes lands) and
    /// returns the contract. `None` when it produced no usable contract.
    fn write_contract(&self, logs: &Path) -> Result<Option<Contract>, String> {
        let scratch = self.scratch("contract")?;
        let task = format!(
            "Goal from the user:\n\n{}\n\nYou are the orchestrator. Explore the workspace as \
             needed, then reply with ONLY a JSON object (no prose) of this shape:\n\n{}",
            self.goal, CONTRACT_SHAPE
        );
        let run = self.run_agent(
            "orchestrator",
            &scratch,
            &task,
            CONTRACT_ROLE,
            14,
            logs,
            None,
        )?;
        let mut contract = parse_contract(&run.final_text);
        if contract.is_none() && run.end == EndReason::Completed {
            // Usually a reply cut off at the output limit: ask once more, in the same session.
            let retry = self.run_agent(
                "orchestrator",
                &scratch,
                "Your reply was not one complete JSON object (it may have been cut off). Reply \
                 again with ONLY the JSON object, no prose, keeping `contract` under 1,200 words.",
                CONTRACT_ROLE,
                3,
                logs,
                Some(run.session),
            )?;
            contract = parse_contract(&retry.final_text);
        }
        let _ = std::fs::remove_dir_all(&scratch);
        Ok(contract)
    }

    fn build(&self, contract: &Contract, logs: &Path) -> Result<Vec<Built>, String> {
        let queue: Mutex<VecDeque<(usize, FileTask)>> =
            Mutex::new(contract.files.iter().cloned().enumerate().collect());
        let results: Mutex<Vec<Option<Result<Built, String>>>> =
            Mutex::new(vec![None; contract.files.len()]);
        let workers = contract.files.len().clamp(1, PARALLEL);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let next = queue.lock().ok().and_then(|mut q| q.pop_front());
                        let Some((index, file)) = next else { break };
                        if self.cancel.is_cancelled() {
                            break;
                        }
                        let built = self.build_one(index, &file, contract, logs);
                        if let Ok(mut slots) = results.lock() {
                            slots[index] = Some(built);
                        }
                    }
                });
            }
        });
        let results = results
            .into_inner()
            .map_err(|_| "builder panicked".to_string())?;
        let mut built = Vec::new();
        for (slot, file) in results.into_iter().zip(&contract.files) {
            match slot {
                Some(Ok(item)) => built.push(item),
                Some(Err(error)) => built.push(Built {
                    path: file.path.clone(),
                    end: format!("error: {error}"),
                    ..Built::default()
                }),
                None => built.push(Built {
                    path: file.path.clone(),
                    end: "not started".into(),
                    ..Built::default()
                }),
            }
        }
        Ok(built)
    }

    fn build_one(
        &self,
        index: usize,
        file: &FileTask,
        contract: &Contract,
        logs: &Path,
    ) -> Result<Built, String> {
        let name = format!("builder-{}", index + 1);
        let scratch = self.scratch(&name)?;
        let before = snapshot(&scratch);
        let teammates: Vec<String> = contract
            .files
            .iter()
            .filter(|other| other.path != file.path)
            .map(|other| format!("- `{}`: {}", other.path, other.task))
            .collect();
        let task = format!(
            "You are one builder on a team. The shared contract:\n\n{}\n\n{}\n\nYou own \
             exactly one file: `{}`.\nYour task: {}\n\nTeammates are writing these files in \
             parallel (they may not exist yet; rely on the contract for their interfaces):\n{}\n\n\
             Write only `{}`. Edits to any other file are discarded. When the file is complete, \
             reply with one line saying what it contains.",
            contract.summary,
            contract.contract,
            file.path,
            file.task,
            if teammates.is_empty() {
                "- (none)".to_string()
            } else {
                teammates.join("\n")
            },
            file.path,
        );
        let label = format!("{name} · {}", file.path);
        let run = self.run_agent(&label, &scratch, &task, BUILDER_ROLE, 30, logs, None);
        let after = snapshot(&scratch);
        let mut changed: Vec<String> = after
            .iter()
            .filter(|(path, stamp)| before.get(*path) != Some(stamp))
            .map(|(path, _)| path.clone())
            .collect();
        changed.sort();
        let owned = normalize(&file.path);
        let written = changed.contains(&owned) && scratch.join(&owned).is_file();
        let mut lines = 0;
        if written {
            let target = self.root.join(&owned);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::copy(scratch.join(&owned), &target).map_err(|e| e.to_string())?;
            lines = std::fs::read_to_string(&target)
                .map(|text| text.lines().count())
                .unwrap_or_default();
        }
        let _ = std::fs::remove_dir_all(&scratch);
        let run = run?;
        Ok(Built {
            path: owned.clone(),
            agent: name,
            written,
            lines,
            discarded: changed.into_iter().filter(|path| path != &owned).collect(),
            end: end_label(run.end).into(),
        })
    }

    fn run_checks(&self, checks: &[String]) -> Vec<CheckResult> {
        let mut results = Vec::new();
        let mut approver = match self.agent.policy(self.approver("checks")) {
            Ok(approver) => approver,
            Err(error) => {
                return checks
                    .iter()
                    .map(|command| CheckResult {
                        command: command.clone(),
                        passed: false,
                        output: String::new(),
                        skipped: Some(error.clone()),
                    })
                    .collect();
            }
        };
        for command in checks {
            let call = ToolCall {
                id: harness_core::new_id("check"),
                // Same name as the agents' shell tool, so "always allow" covers checks too.
                name: "bash".into(),
                arguments: serde_json::json!({ "command": command }),
            };
            if approver.approve(&call, Permission::Ask) != ApprovalDecision::Approved {
                results.push(CheckResult {
                    command: command.clone(),
                    passed: false,
                    output: String::new(),
                    skipped: Some("not approved".into()),
                });
                continue;
            }
            let mut env = safe_env();
            env.insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
            let outcome = harness_core::best_sandbox().run(&SandboxRequest {
                command: command.clone(),
                cwd: self.root.clone(),
                policy: SandboxPolicy {
                    writable_roots: vec![self.root.clone(), std::env::temp_dir()],
                    env,
                    timeout: Duration::from_secs(300),
                    ..SandboxPolicy::default()
                },
            });
            results.push(match outcome {
                Ok(output) => CheckResult {
                    command: command.clone(),
                    passed: output.success,
                    output: tail(&format!("{}{}", output.stdout, output.stderr), 3_000),
                    skipped: None,
                },
                Err(error) => CheckResult {
                    command: command.clone(),
                    passed: false,
                    output: error,
                    skipped: None,
                },
            });
        }
        results
    }

    fn review(&self, contract: &Contract, checks: &[CheckResult], logs: &Path) -> Vec<Finding> {
        let reviewers = if contract.files.len() > 3 { 2 } else { 1 };
        let groups: Vec<Vec<&FileTask>> = (0..reviewers)
            .map(|r| {
                contract
                    .files
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % reviewers == r)
                    .map(|(_, f)| f)
                    .collect()
            })
            .collect();
        let check_text = checks_markdown(checks);
        let findings: Mutex<Vec<Finding>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for (index, group) in groups.iter().enumerate() {
                let findings = &findings;
                let check_text = &check_text;
                scope.spawn(move || {
                    let name = format!("reviewer-{}", index + 1);
                    let Ok(scratch) = self.scratch(&name) else {
                        return;
                    };
                    let files: Vec<String> = group
                        .iter()
                        .map(|f| format!("- `{}`: {}", f.path, f.task))
                        .collect();
                    let task = format!(
                        "Review files a team just wrote against their contract.\n\nContract:\n\n\
                         {}\n\n{}\n\nFiles to review:\n{}\n\nCheck results:\n{}\n\nRead the \
                         files (and anything they use). Report only real defects: contract \
                         violations, bugs, missing behavior, broken interfaces between files. \
                         Reply with ONLY JSON: {{\"findings\": [{{\"file\": \"path\", \"issue\": \
                         \"what is wrong and how to fix it\"}}]}}; an empty list if the files \
                         are correct.",
                        contract.summary,
                        contract.contract,
                        files.join("\n"),
                        check_text
                    );
                    let run = self.run_agent(&name, &scratch, &task, REVIEWER_ROLE, 15, logs, None);
                    let _ = std::fs::remove_dir_all(&scratch);
                    if let Ok(run) = run
                        && let Ok(mut all) = findings.lock()
                    {
                        all.extend(parse_findings(&run.final_text));
                    }
                });
            }
        });
        findings.into_inner().unwrap_or_default()
    }

    fn fix(
        &self,
        contract: &Contract,
        failing: &[&CheckResult],
        findings: &[Finding],
        round: usize,
        logs: &Path,
    ) -> Result<(), String> {
        let failing_text: Vec<String> = failing
            .iter()
            .map(|c| format!("$ {}\n{}", c.command, c.output))
            .collect();
        let finding_text: Vec<String> = findings
            .iter()
            .map(|f| format!("- `{}`: {}", f.file, f.issue))
            .collect();
        let task = format!(
            "A team built this against a contract:\n\n{}\n\n{}\n\nFailing checks:\n\n{}\n\n\
             Review findings:\n{}\n\nFix the code so every check passes and the findings are \
             resolved. Keep the contract's interfaces. Run the checks yourself to confirm: {}",
            contract.summary,
            contract.contract,
            if failing_text.is_empty() {
                "(none)".into()
            } else {
                failing_text.join("\n\n")
            },
            if finding_text.is_empty() {
                "(none)".into()
            } else {
                finding_text.join("\n")
            },
            contract.checks.join(" ; "),
        );
        self.run_agent(
            &format!("fixer-{round}"),
            &self.root,
            &task,
            FIXER_ROLE,
            30,
            logs,
            None,
        )
        .map(|_| ())
    }

    /// No usable contract: one agent does the whole goal in the workspace.
    fn solo(&self, logs: &Path, started: Instant) -> Result<Report, String> {
        self.phase("working (no contract; single agent)");
        let run = self.run_agent("solo", &self.root, &self.goal, "", 40, logs, None)?;
        let status = self.snapshot_status();
        let answer = run.final_text.trim();
        let delivered = run.end == EndReason::Completed && !answer.is_empty();
        let body = if answer.is_empty() {
            // Say what happened rather than report "done" with nothing in it.
            let turns = run.turns;
            let last = run
                .session
                .events
                .iter()
                .rev()
                .find_map(|event| match &event.kind {
                    harness_core::EventKind::ModelReply { text, .. } if !text.trim().is_empty() => {
                        Some(text.trim().to_string())
                    }
                    _ => None,
                })
                .unwrap_or_default();
            format!(
                "**No result was delivered.** The agent stopped after {turns} turn(s) ({}) \
                 without a final answer. Its last visible message: \"{}\". The full session is \
                 `solo.jsonl` in the logs.",
                end_label(run.end),
                tail(&last, 300)
            )
        } else {
            answer.to_string()
        };
        let text = format!(
            "**Swarm report** · {}\n\nThe orchestrator could not produce a contract, so one \
             agent did the work directly ({}).\n\n{body}\n\n{} tokens · {} · logs `{}`",
            self.goal,
            end_label(run.end),
            harness_tui::glyphs::tokens(status.tokens),
            elapsed(started),
            logs.display()
        );
        let _ = std::fs::write(logs.join("report.md"), &text);
        Ok(Report {
            headline: format!(
                "single agent · {}",
                if delivered {
                    end_label(run.end)
                } else {
                    "no result"
                }
            ),
            ok: delivered,
            text,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn report(
        &self,
        contract: &Contract,
        built: &[Built],
        checks: &[CheckResult],
        findings: &[Finding],
        fixed_findings: bool,
        rounds: usize,
        started: Instant,
        logs: &Path,
    ) -> Report {
        let tokens = self.snapshot_status().tokens;
        let written = built.iter().filter(|b| b.written).count();
        let ran: Vec<&CheckResult> = checks.iter().filter(|c| c.skipped.is_none()).collect();
        let passed = ran.iter().filter(|c| c.passed).count();
        let ok = written == built.len() && passed == ran.len();
        let mut headline = format!("{written}/{} files", built.len());
        if !checks.is_empty() {
            headline.push_str(&format!(" · {passed}/{} checks pass", checks.len()));
        }
        if !findings.is_empty() {
            headline.push_str(&format!(
                " · {} review finding(s){}",
                findings.len(),
                if fixed_findings { " addressed" } else { "" }
            ));
        }

        let mut text = format!(
            "**Swarm report** · {}\n\n{} {}\n\n",
            self.goal,
            if ok { "✓" } else { "✗" },
            headline
        );
        if !contract.summary.is_empty() {
            text.push_str(&format!("{}\n\n", contract.summary));
        }
        text.push_str("**Files**\n\n");
        for item in built {
            let state = if item.written {
                format!("{} lines", item.lines)
            } else {
                format!("not written ({})", item.end)
            };
            text.push_str(&format!("- `{}` · {} · {}\n", item.path, item.agent, state));
        }
        if !checks.is_empty() {
            text.push_str("\n**Checks**\n\n");
            text.push_str(&checks_markdown(checks));
        }
        if !findings.is_empty() {
            text.push_str(&format!(
                "\n**Review** ({} finding(s){})\n\n",
                findings.len(),
                if fixed_findings {
                    ", sent to the fixer"
                } else {
                    ""
                }
            ));
            for finding in findings.iter().take(12) {
                text.push_str(&format!("- `{}`: {}\n", finding.file, finding.issue));
            }
        }
        if rounds > 0 {
            text.push_str(&format!("\nFix rounds: {rounds}\n"));
        }
        let discarded: Vec<String> = built
            .iter()
            .flat_map(|b| {
                b.discarded
                    .iter()
                    .map(move |p| format!("`{p}` ({})", b.agent))
            })
            .collect();
        if !discarded.is_empty() {
            text.push_str(&format!(
                "\nDiscarded edits outside file ownership: {}\n",
                discarded.join(", ")
            ));
        }
        text.push_str(&format!(
            "\n{} tokens · {} · contract and agent logs in `{}`\n",
            harness_tui::glyphs::tokens(tokens),
            elapsed(started),
            logs.display()
        ));
        Report { headline, text, ok }
    }

    // ── plumbing ─────────────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn run_agent(
        &self,
        label: &str,
        root: &Path,
        task: &str,
        role: &str,
        max_turns: usize,
        logs: &Path,
        resume: Option<SessionLog>,
    ) -> Result<AgentRun, String> {
        self.set_agent(label, "working");
        // Contracts and whole files are long, and reasoning models spend output tokens before
        // the visible reply: give swarm agents room, unless the model cannot take it.
        let mut roomy = self.agent.clone();
        roomy.max_tokens = Some(roomy.max_tokens.unwrap_or(0).max(SWARM_MAX_TOKENS));
        let prepared = roomy
            .prepare(root, &self.spec)
            .or_else(|_| self.agent.prepare(root, &self.spec));
        let crate::agent_cli::Prepared {
            tools,
            mut executor,
            system,
            mut loop_config,
            generation,
            context_file,
            ledger,
            mut hooks,
            ..
        } = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                self.set_agent(label, "failed");
                return Err(error);
            }
        };
        let mut approver = self.agent.policy(self.approver(label))?;
        let mut client = self.spec.client_with_cancel(Some(self.cancel.clone()));
        // `max_turns` counts from the start of a session, so a resumed one needs its earlier
        // turns added back, or a retry would end before it starts.
        let prior = resume.as_ref().map_or(0, |log| {
            log.events
                .iter()
                .filter(|event| matches!(event.kind, harness_core::EventKind::TurnStarted { .. }))
                .count()
        });
        loop_config.max_turns = loop_config.max_turns.min(max_turns) + prior;
        let system = if role.is_empty() {
            system
        } else {
            format!("{system}\n\n{role}")
        };
        let run = {
            let mut agent = Agent::new(
                self.profile.clone(),
                loop_config,
                &tools,
                &mut client,
                &mut executor,
                &mut approver,
            )
            .with_generation(generation)
            .with_usage_ledger(ledger.clone())
            .with_cancel(self.cancel.clone());
            if let Some(file) = &context_file {
                agent = agent.with_context_file(file.clone());
            }
            if let Some(runtime) = hooks.as_mut() {
                agent = agent.with_hooks(runtime);
            }
            agent.resume(resume.unwrap_or_default(), task, &system)
        };
        let file: String = label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect();
        let _ = run.session.save(&logs.join(format!("{file}.jsonl")));
        let children = read_usage_ledger(&ledger);
        self.add_tokens(run.usage.total() + children.total());
        self.set_agent(label, end_label(run.end));
        Ok(run)
    }

    fn approver(&self, label: &str) -> SwarmApprover {
        SwarmApprover {
            label: format!("swarm · {label}"),
            notify: self.notify.clone(),
            mode: self.mode.clone(),
            always: self.always.clone(),
        }
    }

    /// A private copy of the workspace for one agent.
    fn scratch(&self, name: &str) -> Result<PathBuf, String> {
        let dir = std::env::temp_dir().join(format!("arh-{}-{name}", self.id));
        let _ = std::fs::remove_dir_all(&dir);
        let mut budget = STAGE_LIMIT;
        stage(&self.root, &dir, &mut budget).inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&dir);
        })?;
        Ok(dir)
    }

    fn stop_if_cancelled(&self) -> Result<(), String> {
        if self.cancel.is_cancelled() {
            Err("stopped".into())
        } else {
            Ok(())
        }
    }

    fn phase(&self, phase: &str) {
        if let Ok(mut status) = self.status.lock() {
            status.phase = phase.to_string();
            (self.notify)(Update::Status(status.clone()));
        }
    }

    fn set_agent(&self, name: &str, state: &str) {
        if let Ok(mut status) = self.status.lock() {
            match status.agents.iter_mut().find(|(n, _)| n == name) {
                Some(entry) => entry.1 = state.to_string(),
                None => status.agents.push((name.to_string(), state.to_string())),
            }
            (self.notify)(Update::Status(status.clone()));
        }
    }

    fn add_tokens(&self, tokens: u64) {
        if let Ok(mut status) = self.status.lock() {
            status.tokens += tokens;
            (self.notify)(Update::Status(status.clone()));
        }
    }

    fn snapshot_status(&self) -> Status {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }
}

/// Approvals the policy does not settle go to the chat as a labelled card.
struct SwarmApprover {
    label: String,
    notify: Notify,
    mode: Arc<Mutex<ApprovalMode>>,
    always: Arc<Mutex<BTreeSet<String>>>,
}

impl Approver for SwarmApprover {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        if self
            .always
            .lock()
            .is_ok_and(|set| set.contains(&always_key(call)))
        {
            return ApprovalDecision::Approved;
        }
        match self.mode.lock().map(|m| *m).unwrap_or(ApprovalMode::Ask) {
            ApprovalMode::Auto => ApprovalDecision::Approved,
            ApprovalMode::Never => ApprovalDecision::Rejected,
            ApprovalMode::Ask => {
                let (reply, answer) = channel();
                (self.notify)(Update::Approval {
                    label: self.label.clone(),
                    call: call.clone(),
                    reply,
                });
                match answer.recv().unwrap_or(Decision::Deny) {
                    Decision::Once => ApprovalDecision::Approved,
                    Decision::Always => {
                        if let Ok(mut set) = self.always.lock() {
                            set.insert(always_key(call));
                        }
                        ApprovalDecision::Approved
                    }
                    Decision::Deny => ApprovalDecision::Rejected,
                }
            }
        }
    }
}

const CONTRACT_SHAPE: &str = r#"{
  "summary": "one paragraph: what is being built and how the pieces fit",
  "contract": "the shared interfaces every builder must follow: module and file names, function and class signatures with types, data formats, error behavior, naming and style conventions",
  "files": [{"path": "relative/path.ext", "task": "exactly what this file must contain"}],
  "checks": ["shell command run from the workspace root that exits 0 only when the work is correct"]
}"#;

const CONTRACT_ROLE: &str = "\
You are the orchestrator of a team of builder agents. Split the goal into 1-8 files, one builder \
per file; builders work in parallel and only see the contract, so make it precise: exact names, \
signatures, and behavior at every boundary between files. Include a test file as its own entry \
when the goal deserves tests. Checks must be fast, non-interactive commands that fail when the \
work is wrong (for example running the tests). Do not build anything yourself.

Explore only as much as the contract needs: list the tree and skim the key files; do not read \
every file in full (the team will). Write the contract within about 8 turns.

If the goal is to review, audit, or explain existing code rather than to build, each entry is a \
written report instead: path `arh-review/<area>.md`, and a task naming the files that reviewer \
covers and what to look for (bugs, risks, dead code, missing tests). Split the code so each \
reviewer gets a share it can read in full. Checks may then be an empty list.";

const BUILDER_ROLE: &str = "\
You are a builder on a team working in parallel. Follow the contract exactly at every boundary; \
other builders depend on it. Write your one file completely (no stubs or TODOs), check it as far \
as you can on its own, and stop.";

const REVIEWER_ROLE: &str = "\
You are a code reviewer. You cannot change files. Report concrete defects only, each with the \
fix; never report style preferences. Reply with the JSON the task asks for.";

const FIXER_ROLE: &str = "\
You fix a team's work after checks and review. Make the smallest changes that resolve every \
failure and finding, keep the contract's interfaces, and rerun the checks before finishing.";

/// The offline demo model cannot write a contract, so the demo uses a fixed one.
fn demo_contract(goal: &str) -> Contract {
    Contract {
        summary: format!("Demo plan for: {goal}"),
        contract: "Each file holds one line of text.".into(),
        files: vec![
            FileTask {
                path: "swarm-demo/a.txt".into(),
                task: "a greeting".into(),
            },
            FileTask {
                path: "swarm-demo/b.txt".into(),
                task: "a farewell".into(),
            },
        ],
        checks: vec!["test -d .".into()],
    }
}

/// Extract the contract JSON from an agent's reply and validate it.
pub fn parse_contract(text: &str) -> Option<Contract> {
    let mut contract: Contract = serde_json::from_str(json_object(text)?).ok()?;
    let mut seen = BTreeSet::new();
    contract.files.retain(|file| {
        let path = normalize(&file.path);
        // An echo of the example shape is not a plan.
        safe_relative(&path) && path != "relative/path.ext" && seen.insert(path)
    });
    for file in &mut contract.files {
        file.path = normalize(&file.path);
    }
    contract.files.truncate(MAX_FILES);
    contract.checks.retain(|check| !check.trim().is_empty());
    contract.checks.truncate(MAX_CHECKS);
    (!contract.files.is_empty()).then_some(contract)
}

/// Reviewer findings; free text that is not "no issues" becomes one finding.
pub fn parse_findings(text: &str) -> Vec<Finding> {
    #[derive(Deserialize)]
    struct Reply {
        #[serde(default)]
        findings: Vec<Finding>,
    }
    if let Some(reply) = json_object(text).and_then(|j| serde_json::from_str::<Reply>(j).ok()) {
        return reply
            .findings
            .into_iter()
            .filter(|f| {
                let issue = f.issue.trim();
                // An echo of the example in the prompt is not a finding.
                !issue.is_empty() && issue != "what is wrong and how to fix it"
            })
            .collect();
    }
    let lower = text.to_lowercase();
    if text.trim().is_empty()
        || [
            "no issues",
            "no defects",
            "lgtm",
            "looks correct",
            "no findings",
        ]
        .iter()
        .any(|phrase| lower.contains(phrase))
    {
        return Vec::new();
    }
    vec![Finding {
        file: String::new(),
        issue: tail(text.trim(), 600),
    }]
}

/// The JSON object in a reply: a fenced block, else the outermost braces.
fn json_object(text: &str) -> Option<&str> {
    if let Some(start) = text.find("```json") {
        let body = &text[start + 7..];
        if let Some(end) = body.find("```") {
            return Some(body[..end].trim());
        }
    }
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    (end > start).then(|| &text[start..=end])
}

fn normalize(path: &str) -> String {
    path.trim().trim_start_matches("./").replace('\\', "/")
}

fn safe_relative(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains(':')
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != ".." && part != ".")
        && !path.split('/').any(|part| SKIP.contains(&part))
}

/// Copy `from` into `to`, skipping caches, VCS data, symlinks, and files over 5 MB.
fn stage(from: &Path, to: &Path, budget: &mut u64) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(|e| format!("create {}: {e}", to.display()))?;
    for entry in std::fs::read_dir(from)
        .map_err(|e| e.to_string())?
        .flatten()
    {
        let name = entry.file_name();
        if SKIP.iter().any(|skip| name == *skip) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            stage(&path, &to.join(&name), budget)?;
        } else if kind.is_file() {
            let size = entry.metadata().map(|m| m.len()).unwrap_or_default();
            if size > 5 * 1024 * 1024 {
                continue;
            }
            *budget = budget.checked_sub(size).ok_or(
                "workspace is too large to give each builder a copy (over 300 MB); run the \
                 swarm from a smaller project folder",
            )?;
            std::fs::copy(&path, to.join(&name)).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Relative path → (size, modified) for every file outside the skipped folders.
fn snapshot(root: &Path) -> BTreeMap<String, (u64, Option<SystemTime>)> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, (u64, Option<SystemTime>)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if SKIP.iter().any(|skip| name == *skip) {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if kind.is_dir() {
                walk(root, &path, out);
            } else if kind.is_file()
                && let Ok(meta) = entry.metadata()
                && let Ok(relative) = path.strip_prefix(root)
            {
                out.insert(
                    relative.to_string_lossy().replace('\\', "/"),
                    (meta.len(), meta.modified().ok()),
                );
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn checks_markdown(checks: &[CheckResult]) -> String {
    if checks.is_empty() {
        return "(no checks)\n".into();
    }
    let mut text = String::new();
    for check in checks {
        let mark = match (&check.skipped, check.passed) {
            (Some(why), _) => format!("skipped ({why})"),
            (None, true) => "✓ pass".into(),
            (None, false) => "✗ fail".into(),
        };
        text.push_str(&format!("- `{}` {mark}\n", check.command));
        if !check.passed && check.skipped.is_none() && !check.output.trim().is_empty() {
            text.push_str(&format!("\n```text\n{}\n```\n", tail(&check.output, 1_200)));
        }
    }
    text
}

fn end_label(end: EndReason) -> &'static str {
    match end {
        EndReason::Completed => "done",
        EndReason::Interrupted => "stopped",
        EndReason::MaxTurns => "turn limit",
        EndReason::BudgetExhausted => "spend cap",
        EndReason::Error => "failed",
    }
}

fn tail(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut start = text.len() - max;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    format!("…{}", &text[start..])
}

fn elapsed(started: Instant) -> String {
    let secs = started.elapsed().as_secs();
    format!("{}m{:02}s", secs / 60, secs % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_sanitizes_contracts() {
        let reply = "Here it is:\n```json\n{\"summary\": \"calc\", \"contract\": \"add(a,b)\", \
            \"files\": [{\"path\": \"./calc/ops.py\", \"task\": \"ops\"}, \
            {\"path\": \"../escape.py\", \"task\": \"bad\"}, {\"path\": \"/abs.py\"}, \
            {\"path\": \"calc/ops.py\", \"task\": \"dup\"}, {\"path\": \".git/config\"}], \
            \"checks\": [\"python3 -m pytest -q\", \"  \"]}\n```";
        let contract = parse_contract(reply).unwrap();
        assert_eq!(contract.files.len(), 1);
        assert_eq!(contract.files[0].path, "calc/ops.py");
        assert_eq!(contract.checks, vec!["python3 -m pytest -q"]);
        assert!(parse_contract("no json here").is_none());
        assert!(parse_contract("{\"files\": []}").is_none());
    }

    #[test]
    fn parses_findings_leniently() {
        let json = r#"{"findings": [{"file": "a.py", "issue": "off by one"}, {"file": "b", "issue": ""}]}"#;
        assert_eq!(parse_findings(json).len(), 1);
        assert!(parse_findings("LGTM, no issues found.").is_empty());
        let echo = r#"Reply with ONLY JSON: {"findings": [{"file": "path", "issue": "what is wrong and how to fix it"}]}"#;
        assert!(parse_findings(echo).is_empty());
        assert_eq!(parse_findings("parser.py drops the sign").len(), 1);
    }

    #[test]
    fn stages_without_caches_and_detects_changes() {
        let root = std::env::temp_dir().join(format!("arh-stage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join("src/a.py"), "x = 1\n").unwrap();
        std::fs::write(root.join(".git/HEAD"), "ref").unwrap();
        let copy = root.with_extension("copy");
        let _ = std::fs::remove_dir_all(&copy);
        let mut budget = STAGE_LIMIT;
        stage(&root, &copy, &mut budget).unwrap();
        assert!(copy.join("src/a.py").is_file());
        assert!(!copy.join(".git").exists());
        let before = snapshot(&copy);
        std::fs::write(copy.join("src/b.py"), "y = 2\n").unwrap();
        let after = snapshot(&copy);
        let changed: Vec<&String> = after
            .iter()
            .filter(|(p, s)| before.get(*p) != Some(s))
            .map(|(p, _)| p)
            .collect();
        assert_eq!(changed, vec!["src/b.py"]);
        let mut tiny = 2;
        assert!(stage(&root, &root.with_extension("tiny"), &mut tiny).is_err());
        for dir in [&root, &copy, &root.with_extension("tiny")] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
