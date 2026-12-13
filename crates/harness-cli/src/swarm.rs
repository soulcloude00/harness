//! `arh swarm`: several agents working in parallel, each with its own model client, toolkit,
//! cancel token, and session log, shown on a flokr-style dashboard where the operator answers
//! approvals, cancels, and sends follow-up prompts.
//!
//! Threads own everything model- and tool-related; the UI thread only owns the dashboard state
//! and channels. Approvals cross the boundary as a request plus a one-shot reply channel, so an
//! agent blocks only itself while it waits for a human.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::Duration;

use clap::{Args, ValueEnum};
use harness_core::{
    Agent, ApprovalDecision, Approver, CancelToken, EndReason, EndpointSpec, Event, EventKind,
    ModelProfile, Permission, SessionLog, StreamEvent, ToolCall, new_id,
};
use harness_tui::{
    Action, AgentRow, AgentStatus, DashboardState, LogKind, PendingApproval, Target, glyphs,
};

use crate::agent_cli::{
    AgentArgs, ApprovalMode, EndpointArgs, clip, describe_call, end_label, mode_approver,
    result_preview, usage_line,
};

/// Workspace isolation for swarm members.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Isolation {
    /// All agents share the workspace (best for read-only or disjoint tasks).
    Shared,
    /// Each agent gets a detached git worktree of HEAD (best for agents that edit code).
    Worktree,
}

#[derive(Clone, Debug, Args)]
pub struct SwarmArgs {
    /// A task for one agent. Repeat for several agents.
    #[arg(long = "task", short = 't', value_name = "TASK")]
    pub tasks: Vec<String>,
    /// File with one task per line (blank lines and # comments ignored).
    #[arg(long)]
    pub tasks_file: Option<PathBuf>,
    /// Run N copies of each task (useful for pass^k-style reliability checks).
    #[arg(long, short = 'n', default_value_t = 1)]
    pub replicas: usize,
    /// Workspace isolation between agents.
    #[arg(long, value_enum, default_value_t = Isolation::Shared)]
    pub isolate: Isolation,
    /// How approvals are decided. With the dashboard, `ask` shows an approval card.
    #[arg(long, value_enum, default_value_t = ApprovalMode::Ask)]
    pub approve: ApprovalMode,
    /// Print progress lines instead of the dashboard (automatic when stdout is not a terminal).
    #[arg(long)]
    pub headless: bool,
    /// Directory for session logs and the summary report.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// From agent threads to the UI.
enum Msg {
    Event(usize, Box<Event>),
    Delta(usize, String),
    Approval {
        agent: usize,
        id: u64,
        call: ToolCall,
        reply: Sender<ApprovalDecision>,
    },
    Finished {
        agent: usize,
        end: EndReason,
        final_text: String,
        session_file: PathBuf,
    },
    Fatal(usize, String),
}

/// Asks the dashboard and blocks until the operator answers (or the UI goes away).
struct ChannelApprover {
    agent: usize,
    tx: Sender<Msg>,
    next: u64,
}

impl Approver for ChannelApprover {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        self.next += 1;
        let (reply, answer) = channel();
        let sent = self.tx.send(Msg::Approval {
            agent: self.agent,
            id: self.next,
            call: call.clone(),
            reply,
        });
        if sent.is_err() {
            return ApprovalDecision::Rejected;
        }
        answer.recv().unwrap_or(ApprovalDecision::Rejected)
    }
}

struct Member {
    name: String,
    task: String,
    root: PathBuf,
    cancel: CancelToken,
    prompts: Sender<String>,
}

pub fn swarm(endpoint: &EndpointArgs, agent: &AgentArgs, args: &SwarmArgs) -> Result<(), String> {
    let (report, out) = run_swarm(endpoint, agent, args)?;
    println!("{report}");
    eprintln!("sessions and summary: {}", out.display());
    Ok(())
}

/// Run the swarm (dashboard or headless) and return its summary report and log folder.
pub fn run_swarm(
    endpoint: &EndpointArgs,
    agent: &AgentArgs,
    args: &SwarmArgs,
) -> Result<(String, PathBuf), String> {
    let mut tasks = args.tasks.clone();
    if let Some(file) = &args.tasks_file {
        let text =
            std::fs::read_to_string(file).map_err(|e| format!("read {}: {e}", file.display()))?;
        tasks.extend(
            text.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(str::to_string),
        );
    }
    if tasks.is_empty() {
        return Err("no tasks; pass --task (repeatable) or --tasks-file".into());
    }
    let replicas = args.replicas.max(1);
    let tasks: Vec<String> = tasks
        .iter()
        .flat_map(|task| std::iter::repeat_n(task.clone(), replicas))
        .collect();

    let spec = endpoint.spec()?;
    let profile = endpoint.profile(&spec)?;
    let root = agent.workspace()?;
    let run_id = new_id("swarm");
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("arh-{run_id}")));
    std::fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let headless = args.headless || !std::io::stdout().is_terminal();
    // Without a dashboard there is nobody to ask; fall back to the policy alone.
    let approve = if headless && args.approve == ApprovalMode::Ask {
        eprintln!("note: headless swarm cannot prompt; approvals not covered by policy are denied");
        ApprovalMode::Never
    } else {
        args.approve
    };

    let (tx, rx) = channel::<Msg>();
    let mut members = Vec::new();
    let mut handles: Vec<JoinHandle<()>> = Vec::new();
    for (index, task) in tasks.iter().enumerate() {
        let name = format!("agent-{}", index + 1);
        let member_root = match args.isolate {
            Isolation::Shared => root.clone(),
            Isolation::Worktree => create_worktree(&root, &out, &name)?,
        };
        let (prompt_tx, prompt_rx) = channel::<String>();
        prompt_tx
            .send(task.clone())
            .map_err(|_| "prompt channel closed".to_string())?;
        let cancel = CancelToken::new();
        let worker = Worker {
            index,
            spec: spec.clone(),
            profile: profile.clone(),
            agent: agent.clone(),
            root: member_root.clone(),
            approve,
            interactive: !headless,
            cancel: cancel.clone(),
            prompts: prompt_rx,
            tx: tx.clone(),
            session_file: out.join(format!("{name}.jsonl")),
        };
        handles.push(
            std::thread::Builder::new()
                .name(name.clone())
                .spawn(move || worker.run())
                .map_err(|e| format!("spawn {name}: {e}"))?,
        );
        members.push(Member {
            name,
            task: task.clone(),
            root: member_root,
            cancel,
            prompts: prompt_tx,
        });
    }
    drop(tx);

    let outcomes = if headless {
        run_headless(&members, rx, &profile)
    } else {
        run_dashboard(&members, rx, &spec, &profile, &out)?
    };
    for member in &members {
        member.cancel.cancel();
    }
    // Dropping the prompt senders lets idle workers exit; busy ones stop at their next cancel
    // check. A worker inside a long model call is not waited for past a short grace period.
    members.clear();
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while handles.iter().any(|handle| !handle.is_finished()) && std::time::Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(50));
    }
    for handle in handles {
        if handle.is_finished() {
            let _ = handle.join();
        }
    }
    let report = summary_report(&spec, &profile, &tasks, &outcomes, args.isolate, &out);
    let report_path = out.join("summary.md");
    std::fs::write(&report_path, &report)
        .map_err(|e| format!("write {}: {e}", report_path.display()))?;
    Ok((report, out))
}

#[derive(Clone, Debug, Default)]
struct Outcome {
    end: Option<EndReason>,
    final_text: String,
    session_file: Option<PathBuf>,
    root: PathBuf,
}

struct Worker {
    index: usize,
    spec: EndpointSpec,
    profile: ModelProfile,
    agent: AgentArgs,
    root: PathBuf,
    approve: ApprovalMode,
    interactive: bool,
    cancel: CancelToken,
    prompts: Receiver<String>,
    tx: Sender<Msg>,
    session_file: PathBuf,
}

impl Worker {
    fn run(self) {
        if let Err(error) = self.serve() {
            let _ = self.tx.send(Msg::Fatal(self.index, error));
        }
    }

    fn serve(&self) -> Result<(), String> {
        let crate::agent_cli::Prepared {
            tools,
            mut executor,
            system,
            loop_config,
            generation,
            context_file,
            ledger,
            mut hooks,
            ..
        } = self.agent.prepare(&self.root, &self.spec)?;
        let fallback: Box<dyn Approver> = if self.interactive && self.approve == ApprovalMode::Ask {
            Box::new(ChannelApprover {
                agent: self.index,
                tx: self.tx.clone(),
                next: 0,
            })
        } else {
            mode_approver(self.approve)
        };
        let mut approver = self.agent.policy(fallback)?;
        let mut client = self.spec.client();
        let mut session = SessionLog::new();
        while let Ok(task) = self.prompts.recv() {
            self.cancel.reset();
            let run = {
                let tx = self.tx.clone();
                let index = self.index;
                let mut sink = move |event: &StreamEvent| {
                    if let StreamEvent::TextDelta(text) = event {
                        let _ = tx.send(Msg::Delta(index, text.clone()));
                    }
                };
                let tx = self.tx.clone();
                let mut observe = move |event: &Event| {
                    let _ = tx.send(Msg::Event(index, Box::new(event.clone())));
                };
                let mut agent_loop = Agent::new(
                    self.profile.clone(),
                    loop_config,
                    &tools,
                    &mut client,
                    &mut executor,
                    &mut approver,
                )
                .with_generation(generation.clone())
                .with_usage_ledger(ledger.clone())
                .with_cancel(self.cancel.clone())
                .with_stream_sink(&mut sink)
                .with_observer(&mut observe);
                if let Some(file) = &context_file {
                    agent_loop = agent_loop.with_context_file(file.clone());
                }
                if let Some(runtime) = hooks.as_mut() {
                    agent_loop = agent_loop.with_hooks(runtime);
                }
                agent_loop.resume(std::mem::take(&mut session), &task, &system)
            };
            session = run.session;
            session.save(&self.session_file)?;
            let finished = Msg::Finished {
                agent: self.index,
                end: run.end,
                final_text: run.final_text,
                session_file: self.session_file.clone(),
            };
            if self.tx.send(finished).is_err() {
                break;
            }
        }
        Ok(())
    }
}

fn run_headless(members: &[Member], rx: Receiver<Msg>, profile: &ModelProfile) -> Vec<Outcome> {
    let mut outcomes: Vec<Outcome> = members
        .iter()
        .map(|member| Outcome {
            root: member.root.clone(),
            ..Outcome::default()
        })
        .collect();
    let mut remaining = members.len();
    for member in members {
        eprintln!("[{}] {}", member.name, clip(&member.task, 120));
    }
    while remaining > 0 {
        let Ok(msg) = rx.recv() else { break };
        match msg {
            Msg::Event(agent, event) => {
                let name = &members[agent].name;
                match &event.kind {
                    EventKind::ToolCall {
                        tool, arguments, ..
                    } => eprintln!("[{name}] ⏺ {tool} {}", describe_call(tool, arguments)),
                    EventKind::ToolResult {
                        ok: false, output, ..
                    } => {
                        eprintln!(
                            "[{name}]   ✗ {}",
                            clip(output.lines().next().unwrap_or(""), 140)
                        );
                    }
                    EventKind::Error { message } => eprintln!("[{name}] ! {}", clip(message, 200)),
                    EventKind::LoopGuard { tool, .. } => {
                        eprintln!("[{name}] ↻ loop guard refused {tool}");
                    }
                    _ => {}
                }
            }
            Msg::Delta(..) => {}
            Msg::Approval { reply, .. } => {
                let _ = reply.send(ApprovalDecision::Rejected);
            }
            Msg::Finished {
                agent,
                end,
                final_text,
                session_file,
            } => {
                let session = SessionLog::load(&session_file).unwrap_or_default();
                eprintln!(
                    "[{}] {} · {}",
                    members[agent].name,
                    end_label(end),
                    usage_line(profile, &session)
                );
                let outcome = &mut outcomes[agent];
                outcome.end = Some(end);
                outcome.final_text = final_text;
                outcome.session_file = Some(session_file);
                remaining -= 1;
            }
            Msg::Fatal(agent, error) => {
                eprintln!("[{}] fatal: {error}", members[agent].name);
                outcomes[agent].end = Some(EndReason::Error);
                outcomes[agent].final_text = error;
                remaining -= 1;
            }
        }
    }
    outcomes
}

fn run_dashboard(
    members: &[Member],
    rx: Receiver<Msg>,
    spec: &EndpointSpec,
    profile: &ModelProfile,
    out: &Path,
) -> Result<Vec<Outcome>, String> {
    let mut state = DashboardState::new(
        format!("swarm · {} agent(s)", members.len()),
        spec.describe(),
    );
    let now = glyphs::now_ms();
    for (index, member) in members.iter().enumerate() {
        let mut row = AgentRow::new(index, &member.name, &spec.model, &member.task);
        row.status = AgentStatus::Working;
        row.started_ms = Some(now);
        row.push_log(LogKind::User, &member.task);
        state.agents.push(row);
    }
    state.status_line = format!("logs → {}", out.display());
    let mut outcomes: Vec<Outcome> = members
        .iter()
        .map(|member| Outcome {
            root: member.root.clone(),
            ..Outcome::default()
        })
        .collect();
    // Both the tick and the action handler touch pending approvals; they never run at once.
    let pending: RefCell<BTreeMap<(usize, u64), Sender<ApprovalDecision>>> =
        RefCell::new(BTreeMap::new());

    harness_tui::run(
        &mut state,
        |state| {
            while let Ok(msg) = rx.try_recv() {
                apply(
                    state,
                    msg,
                    profile,
                    &mut pending.borrow_mut(),
                    &mut outcomes,
                );
            }
            true
        },
        |state, action| match action {
            Action::Approve { agent, approval } | Action::Reject { agent, approval } => {
                let decision = if matches!(action, Action::Approve { .. }) {
                    ApprovalDecision::Approved
                } else {
                    ApprovalDecision::Rejected
                };
                if let Some(reply) = pending.borrow_mut().remove(&(agent, approval)) {
                    let _ = reply.send(decision);
                }
                if let Some(row) = state.agent_mut(agent) {
                    row.push_log(
                        LogKind::Info,
                        if decision == ApprovalDecision::Approved {
                            "approved by operator"
                        } else {
                            "denied by operator"
                        },
                    );
                }
            }
            Action::Cancel { agent } => {
                if let Some(member) = members.get(agent) {
                    member.cancel.cancel();
                }
                // Unblock a pending approval so the cancel takes effect immediately.
                let mut pending = pending.borrow_mut();
                let keys: Vec<_> = pending
                    .keys()
                    .filter(|(a, _)| *a == agent)
                    .copied()
                    .collect();
                for key in keys {
                    if let Some(reply) = pending.remove(&key) {
                        let _ = reply.send(ApprovalDecision::Rejected);
                    }
                }
                if let Some(row) = state.agent_mut(agent) {
                    row.pending = None;
                    row.push_log(LogKind::Info, "cancel requested");
                }
            }
            Action::SendPrompt {
                target,
                agent,
                text,
            } => {
                let targets: Vec<usize> = match target {
                    Target::Selected => vec![agent],
                    Target::All => (0..members.len()).collect(),
                };
                for id in targets {
                    let Some(member) = members.get(id) else {
                        continue;
                    };
                    if member.prompts.send(text.clone()).is_ok()
                        && let Some(row) = state.agent_mut(id)
                    {
                        row.push_log(LogKind::User, &text);
                        if row.status.is_terminal() || row.status == AgentStatus::Idle {
                            row.status = AgentStatus::Queued;
                        }
                        row.finished_ms = None;
                    }
                }
            }
            Action::Quit => {
                for member in members {
                    member.cancel.cancel();
                }
                for (_, reply) in std::mem::take(&mut *pending.borrow_mut()) {
                    let _ = reply.send(ApprovalDecision::Rejected);
                }
            }
            Action::Refresh | Action::None => {}
        },
    )
    .map_err(|e| format!("dashboard: {e}"))?;
    Ok(outcomes)
}

/// Fold one worker message into the dashboard.
fn apply(
    state: &mut DashboardState,
    msg: Msg,
    profile: &ModelProfile,
    pending: &mut BTreeMap<(usize, u64), Sender<ApprovalDecision>>,
    outcomes: &mut [Outcome],
) {
    match msg {
        Msg::Delta(agent, text) => {
            if let Some(row) = state.agent_mut(agent) {
                row.streaming.push_str(&text);
            }
        }
        Msg::Event(agent, event) => {
            if let Some(row) = state.agent_mut(agent) {
                apply_event(row, &event, profile);
            }
        }
        Msg::Approval {
            agent,
            id,
            call,
            reply,
        } => {
            pending.insert((agent, id), reply);
            if let Some(row) = state.agent_mut(agent) {
                row.status = AgentStatus::Blocked;
                row.pending = Some(PendingApproval {
                    id,
                    tool: call.name.clone(),
                    summary: describe_call(&call.name, &call.arguments),
                });
            }
        }
        Msg::Finished {
            agent,
            end,
            final_text,
            session_file,
        } => {
            if let Some(row) = state.agent_mut(agent) {
                row.status = match end {
                    EndReason::Completed => AgentStatus::Done,
                    EndReason::Interrupted => AgentStatus::Idle,
                    _ => AgentStatus::Failed,
                };
                row.finished_ms = Some(glyphs::now_ms());
                row.pending = None;
                row.push_log(LogKind::Info, format!("── {}", end_label(end)));
            }
            if let Some(outcome) = outcomes.get_mut(agent) {
                outcome.end = Some(end);
                outcome.final_text = final_text;
                outcome.session_file = Some(session_file);
            }
            let open = state
                .agents
                .iter()
                .filter(|row| !row.status.is_terminal() && row.status != AgentStatus::Idle)
                .count();
            if open == 0 {
                state.status_line =
                    "all agents finished · i follow up · B broadcast · q quit".into();
            }
        }
        Msg::Fatal(agent, error) => {
            if let Some(row) = state.agent_mut(agent) {
                row.status = AgentStatus::Failed;
                row.push_log(LogKind::Error, error.clone());
            }
            if let Some(outcome) = outcomes.get_mut(agent) {
                outcome.end = Some(EndReason::Error);
                outcome.final_text = error;
            }
        }
    }
}

fn apply_event(row: &mut AgentRow, event: &Event, profile: &ModelProfile) {
    if event.kind.incomplete_usage() {
        row.incomplete_usage = true;
        row.cost = None;
    }
    match &event.kind {
        EventKind::UserMessage { .. } | EventKind::SessionResumed { .. } => {
            row.status = AgentStatus::Working;
            row.started_ms.get_or_insert_with(glyphs::now_ms);
        }
        EventKind::TurnStarted { turn } => {
            row.turns = *turn;
            row.status = AgentStatus::Working;
        }
        EventKind::ModelReply { text, usage, .. } => {
            row.streaming.clear();
            if !text.trim().is_empty() {
                row.push_log(LogKind::Assistant, text.trim());
            }
            row.input_tokens += usage.input_tokens + usage.cache_write_tokens;
            row.output_tokens += usage.output_tokens;
            row.cache_read_tokens += usage.cache_read_tokens;
            row.push_tokens(usage.total() as f64);
            if !row.incomplete_usage
                && let Some(cost) = profile.cost(usage)
            {
                *row.cost.get_or_insert(0.0) += cost.total;
            }
        }
        EventKind::ToolCall {
            tool, arguments, ..
        } => {
            row.status = AgentStatus::Working;
            row.pending = None;
            row.last_tool = Some(tool.clone());
            row.push_log(
                LogKind::ToolCall,
                format!("{tool} {}", describe_call(tool, arguments)),
            );
        }
        EventKind::ToolResult { ok, output, .. } => {
            row.pending = None;
            if row.status == AgentStatus::Blocked {
                row.status = AgentStatus::Working;
            }
            row.push_log(LogKind::ToolResult { ok: *ok }, result_preview(output, 6));
        }
        EventKind::Approval {
            tool,
            decision: ApprovalDecision::Rejected,
            ..
        } => {
            row.pending = None;
            row.push_log(LogKind::Info, format!("{tool} rejected"));
        }
        EventKind::LoopGuard { tool, repeats, .. } => row.push_log(
            LogKind::Info,
            format!("loop guard: {tool} repeated {repeats}x, refused"),
        ),
        EventKind::Compaction {
            action, reclaims, ..
        } => row.push_log(
            LogKind::Info,
            format!("compaction: {action} (~{reclaims} tokens)"),
        ),
        EventKind::Error { message } => row.push_log(LogKind::Error, clip(message, 400)),
        _ => {}
    }
}

/// `git worktree add --detach` a private checkout of HEAD for one agent.
fn create_worktree(root: &Path, out: &Path, name: &str) -> Result<PathBuf, String> {
    let path = out.join("worktrees").join(name);
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["worktree", "add", "--detach", "--quiet"])
        .arg(&path)
        .arg("HEAD")
        .output()
        .map_err(|e| format!("run git: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "git worktree add failed (is {} a git repository with a commit?): {}",
            root.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    path.canonicalize()
        .map_err(|e| format!("worktree {}: {e}", path.display()))
}

fn summary_report(
    spec: &EndpointSpec,
    profile: &ModelProfile,
    tasks: &[String],
    outcomes: &[Outcome],
    isolation: Isolation,
    out: &Path,
) -> String {
    let completed = outcomes
        .iter()
        .filter(|outcome| outcome.end == Some(EndReason::Completed))
        .count();
    let mut total = harness_core::UsageReport::default();
    let mut report = format!(
        "# Swarm summary\n\n{} · {} agent(s) · {completed}/{} completed\n\n\
         | agent | end | turns | tokens | cost | task |\n|---|---|---:|---:|---:|---|\n",
        spec.describe(),
        tasks.len(),
        tasks.len()
    );
    for (index, (task, outcome)) in tasks.iter().zip(outcomes).enumerate() {
        let session = outcome
            .session_file
            .as_deref()
            .and_then(|path| SessionLog::load(path).ok());
        let missing = session.is_none();
        let session = session.unwrap_or_default();
        let mut usage = session.usage_report();
        usage.incomplete |= missing;
        total.merge(usage);
        let turns = session
            .events
            .iter()
            .filter(|event| matches!(event.kind, EventKind::TurnStarted { .. }))
            .count();
        let cost = usage.cost(profile).map(|cost| cost.total);
        let suffix = if usage.incomplete { "+" } else { "" };
        report.push_str(&format!(
            "| agent-{} | {} | {turns} | {}{suffix} | {} | {} |\n",
            index + 1,
            outcome.end.map_or("not finished", end_label),
            usage.usage.total(),
            cost.map_or_else(|| "—".to_string(), |cost| format!("${cost:.4}")),
            clip(&task.replace('|', "/"), 60)
        ));
    }
    if total.incomplete {
        report.push_str(
            "\nUsage is partial. Counts marked + are lower bounds. Total cost is unknown.\n",
        );
    } else if let Some(cost) = total.cost(profile) {
        report.push_str(&format!("\nTotal cost: ${:.4}\n", cost.total));
    }
    for (index, outcome) in outcomes.iter().enumerate() {
        if outcome.final_text.trim().is_empty() {
            continue;
        }
        report.push_str(&format!(
            "\n## agent-{}\n\n{}\n",
            index + 1,
            clip(outcome.final_text.trim(), 2_000)
        ));
        if isolation == Isolation::Worktree {
            report.push_str(&format!(
                "\nWorktree: `{}` (inspect with `git -C {} diff`)\n",
                outcome.root.display(),
                outcome.root.display()
            ));
        }
    }
    report.push_str(&format!("\nSession logs: `{}`\n", out.display()));
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use harness_core::{ToolCall, Usage, builtin_profile};

    fn event(kind: EventKind) -> Event {
        Event {
            seq: 1,
            at: 0,
            kind,
        }
    }

    #[test]
    fn events_drive_the_agent_row() {
        let profile = builtin_profile("claude-opus-5-5").unwrap();
        let mut row = AgentRow::new(0, "agent-1", "m", "task");
        apply_event(
            &mut row,
            &event(EventKind::TurnStarted { turn: 2 }),
            &profile,
        );
        assert_eq!(row.turns, 2);
        assert_eq!(row.status, AgentStatus::Working);
        row.streaming.push_str("partial");
        apply_event(
            &mut row,
            &event(EventKind::ModelReply {
                request_id: "r".into(),
                text: "looking".into(),
                usage: Usage {
                    input_tokens: 1_000_000,
                    output_tokens: 0,
                    ..Usage::default()
                },
                trace: None,
                tool_calls: vec![ToolCall {
                    id: "c".into(),
                    name: "shell".into(),
                    arguments: serde_json::json!({"command": "ls"}),
                }],
                reasoning: String::new(),
            }),
            &profile,
        );
        assert!(row.streaming.is_empty());
        assert_eq!(row.input_tokens, 1_000_000);
        assert!((row.cost.unwrap() - 4.0).abs() < 1e-9);
        apply_event(
            &mut row,
            &event(EventKind::UsageGap {
                request_id: "lost".into(),
            }),
            &profile,
        );
        assert!(row.incomplete_usage);
        assert_eq!(row.cost, None);
        apply_event(
            &mut row,
            &event(EventKind::ToolCall {
                call_id: "c".into(),
                tool: "shell".into(),
                arguments: serde_json::json!({"command": "ls"}),
            }),
            &profile,
        );
        assert_eq!(row.last_tool.as_deref(), Some("shell"));
        assert!(row.log.iter().any(|line| line.text == "shell ls"));
    }

    #[test]
    fn a_partial_agent_preserves_reported_tokens_without_pricing_the_whole_swarm() {
        let profile = builtin_profile("claude-opus-5-5").unwrap();
        let spec = EndpointSpec::resolve("demo", None, None, None, true).unwrap();
        let dir = std::env::temp_dir().join(new_id("swarm-cost"));
        std::fs::create_dir(&dir).unwrap();
        let mut log = SessionLog::new();
        log.record(EventKind::ModelReply {
            request_id: "r".into(),
            text: "ok".into(),
            usage: Usage {
                input_tokens: 1_000_000,
                ..Usage::default()
            },
            trace: None,
            tool_calls: vec![],
            reasoning: String::new(),
        });
        let outcomes = ["first", "second"].map(|name| {
            let path = dir.join(name);
            log.save(&path).unwrap();
            Outcome {
                session_file: Some(path),
                end: Some(EndReason::Completed),
                ..Default::default()
            }
        });
        let summary = || {
            summary_report(
                &spec,
                &profile,
                &["a".into(), "b".into()],
                &outcomes,
                Isolation::Shared,
                &dir,
            )
        };
        assert!(summary().contains("Total cost: $8.0000"));
        log.record(EventKind::UsageGap {
            request_id: "r".into(),
        });
        log.save(&dir.join("second")).unwrap();
        let text = summary();
        assert!(text.contains("1000000+ | —"));
        assert!(text.contains("$4.0000"));
        assert!(text.contains("Total cost is unknown"));
        assert!(!text.contains("Total cost: $"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn approvals_and_finish_update_the_dashboard() {
        let profile = builtin_profile("generic-autoregressive").unwrap();
        let mut state = DashboardState::new("t", "s");
        state.agents.push(AgentRow::new(0, "agent-1", "m", "task"));
        let mut pending = BTreeMap::new();
        let mut outcomes = vec![Outcome::default()];
        let (reply, answer) = channel();
        apply(
            &mut state,
            Msg::Approval {
                agent: 0,
                id: 7,
                call: ToolCall {
                    id: "c".into(),
                    name: "shell".into(),
                    arguments: serde_json::json!({"command": "make"}),
                },
                reply,
            },
            &profile,
            &mut pending,
            &mut outcomes,
        );
        assert_eq!(state.agents[0].status, AgentStatus::Blocked);
        assert_eq!(state.agents[0].pending.as_ref().unwrap().summary, "make");
        pending
            .remove(&(0, 7))
            .unwrap()
            .send(ApprovalDecision::Approved)
            .unwrap();
        assert_eq!(answer.recv().unwrap(), ApprovalDecision::Approved);

        apply(
            &mut state,
            Msg::Finished {
                agent: 0,
                end: EndReason::Completed,
                final_text: "done".into(),
                session_file: PathBuf::from("x.jsonl"),
            },
            &profile,
            &mut pending,
            &mut outcomes,
        );
        assert_eq!(state.agents[0].status, AgentStatus::Done);
        assert_eq!(outcomes[0].end, Some(EndReason::Completed));
        assert!(state.status_line.contains("all agents finished"));
    }

    #[test]
    fn channel_approver_fails_closed_when_the_ui_is_gone() {
        let (tx, rx) = channel();
        drop(rx);
        let mut approver = ChannelApprover {
            agent: 0,
            tx,
            next: 0,
        };
        let call = ToolCall {
            id: "c".into(),
            name: "shell".into(),
            arguments: serde_json::json!({}),
        };
        assert_eq!(
            approver.approve(&call, Permission::Ask),
            ApprovalDecision::Rejected
        );
    }
}
