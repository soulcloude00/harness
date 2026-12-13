//! The agent thread behind the TUI. It owns the model client, tools, session, and policy; the
//! UI talks to it through commands and receives events, stream deltas, and approval requests.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use harness_core::{
    Agent, ApprovalDecision, Approver, CancelToken, EndReason, EndpointSpec, Event, ModelProfile,
    Permission, SessionLog, StreamEvent, ToolCall,
};

use crate::agent_cli::{AgentArgs, ApprovalMode};

/// Operator answer to an approval prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Once,
    /// Approve and stop asking for this tool (for `shell`: this program) for the session.
    Always,
    Deny,
}

pub enum Cmd {
    Prompt(String),
    Configure(Box<EndpointSpec>, Box<ModelProfile>),
    /// A metadata-only update from the background window probe.
    Window(usize),
    /// Replace the session (new chat or resume).
    Reset(Box<SessionLog>, PathBuf),
    /// Switch harness: `Some(preset or file)`, or `None` for this model's saved default.
    Harness(Option<String>),
    /// Session-local desktop access. Never persist or grant to a child agent.
    Cua(Option<crate::cua::Target>),
    /// Report what the context window holds (`/context`).
    Context,
    /// A side question answered from the current conversation, which it doesn't join (`/btw`).
    Aside(String),
}

pub enum Out {
    Event(Box<Event>),
    Delta(String),
    /// A tool call being streamed: its index, name once known, and argument bytes so far.
    ToolDelta {
        index: usize,
        name: Option<String>,
        bytes: usize,
    },
    Approval {
        call: ToolCall,
        reply: Sender<Decision>,
    },
    Done(EndReason),
    Fatal(String),
    /// The active harness changed (its name).
    Harness(String),
    /// The agent delegated a goal to a background swarm.
    Swarm(String),
    /// The workspace was checkpointed before a prompt: the commit, and how many session
    /// events there were before it (for `/revert`).
    Checkpoint(String, usize, crate::checkpoint::Checkpoints),
    CheckpointUnavailable(String),
    /// Text to show as a reply block (reports, side answers).
    Note(String),
    /// Messages sent mid-run that arrived too late for it; they run next.
    Late(Vec<String>),
}

/// Refuses every tool call: side questions answer from what is already known.
struct RefuseAll;

impl harness_core::Approver for RefuseAll {
    fn approve(
        &mut self,
        _call: &harness_core::ToolCall,
        _permission: harness_core::Permission,
    ) -> harness_core::ApprovalDecision {
        harness_core::ApprovalDecision::Rejected
    }
}

/// A token breakdown of what the next request would carry.
fn context_report(
    system: &str,
    tools: &harness_core::ToolRegistry,
    session: &harness_core::SessionLog,
    window: usize,
) -> String {
    let system_tokens = harness_core::estimate_tokens(system);
    let tool_tokens = tools.schema_tokens();
    let transcript = harness_core::Transcript::from_session(session);
    let mut kinds: std::collections::BTreeMap<String, usize> = Default::default();
    for item in &transcript.items {
        let value = serde_json::to_value(item).unwrap_or_default();
        let kind = value
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("other")
            .replace('_', " ");
        *kinds.entry(kind).or_default() += harness_core::estimate_tokens(&value.to_string());
    }
    let messages: usize = kinds.values().sum();
    let used = system_tokens + tool_tokens + messages;
    let pct = |n: usize| {
        if window == 0 {
            String::new()
        } else {
            format!(" ({:.1}%)", n as f64 * 100.0 / window as f64)
        }
    };
    let mut out = format!(
        "**context** · about {used} of {window} tokens{}\n\n| part | tokens |\n|---|---|\n\
         | system prompt | {system_tokens}{} |\n| tool definitions | {tool_tokens}{} |\n",
        pct(used),
        pct(system_tokens),
        pct(tool_tokens)
    );
    for (kind, tokens) in &kinds {
        out.push_str(&format!("| {kind} | {tokens}{} |\n", pct(*tokens)));
    }
    out.push_str(&format!(
        "| free | {}{} |\n\nEstimates (about 4 characters per token); `/cost` shows what the \
         provider counted.",
        window.saturating_sub(used),
        pct(window.saturating_sub(used))
    ));
    out
}

/// Give the main agent a `swarm` tool: delegate a multi-file build to a background team and
/// keep talking. The call returns at once; the team's report arrives later as a new message.
fn with_swarm_tool(
    tools: &mut harness_core::ToolRegistry,
    executor: harness_core::ToolRouter<'static>,
    tx: Sender<Out>,
) -> harness_core::ToolRouter<'static> {
    if tools
        .specs()
        .all(|spec| matches!(spec.name.as_str(), "computer" | "computer_screenshot"))
    {
        return executor;
    }
    let names: Vec<String> = tools.specs().map(|spec| spec.name.clone()).collect();
    tools.register(
        harness_core::ToolSpec::new(
            "swarm",
            "Delegate a goal that splits into several files (a new module, a small app, a \
             multi-file feature) to a background team: an orchestrator writes a contract, \
             parallel builders write one file each, then checks, review, and fixes run. Returns \
             immediately; the team's single report arrives later as a new message. Do not wait \
             for it or do the same work yourself. Handle small or single-file changes directly.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The complete brief: what to build, where, constraints, and how success is checked."
                    }
                },
                "required": ["goal"]
            }),
        )
        .with_permission(harness_core::Permission::Ask)
        .with_read_only(false),
    );
    harness_core::ToolRouter::new()
        .route(names, executor)
        .route(["swarm"], SwarmTool { tx })
}

struct SwarmTool {
    tx: Sender<Out>,
}

impl harness_core::ToolExecutor for SwarmTool {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        let goal = call
            .arguments
            .get("goal")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|goal| !goal.is_empty())
            .ok_or("missing `goal`")?;
        self.tx
            .send(Out::Swarm(goal.to_string()))
            .map_err(|_| "the session is closing".to_string())?;
        Ok(
            "Swarm started in the background. Its report will arrive as a new message when it \
            finishes. Tell the user in one line that the team is working on it, then end your \
            turn."
                .into(),
        )
    }
}

/// An approval for one executable must not automatically apply to a different
/// program in a pipeline, a compound command, or a job-control request.
pub fn always_key(call: &ToolCall) -> String {
    if !matches!(call.name.as_str(), "shell" | "bash") {
        return call.name.clone();
    }
    if let Some(command) = call
        .arguments
        .get("command")
        .and_then(serde_json::Value::as_str)
        && call.arguments.get("job").is_none()
        && !command.contains([
            '|', '&', ';', '\n', '\r', '<', '>', '`', '$', '(', ')', '\\',
        ])
        && let Some(program) = command.split_whitespace().next()
        && program
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./+".contains(c))
    {
        return format!("{}:{program}", call.name);
    }
    format!("exact:{}:{}", call.name, call.arguments)
}

pub fn approval_scope(call: &ToolCall) -> String {
    let key = always_key(call);
    if key.starts_with("exact:") {
        return "this exact request".into();
    }
    if matches!(call.name.as_str(), "shell" | "bash")
        && let Some((_, program)) = key.split_once(':')
    {
        return format!("{program} commands");
    }
    call.name.clone()
}

struct UiApprover {
    tx: Sender<Out>,
    mode: Arc<Mutex<ApprovalMode>>,
    always: Arc<Mutex<BTreeSet<String>>>,
}

impl Approver for UiApprover {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        let mode = self.mode.lock().map(|m| *m).unwrap_or(ApprovalMode::Ask);
        if matches!(mode, ApprovalMode::Never) {
            return ApprovalDecision::Rejected;
        }
        if self
            .always
            .lock()
            .map(|set| set.contains(&always_key(call)))
            .unwrap_or(false)
        {
            return ApprovalDecision::Approved;
        }
        match mode {
            ApprovalMode::Auto => ApprovalDecision::Approved,
            ApprovalMode::Never => ApprovalDecision::Rejected,
            ApprovalMode::Ask => {
                let (reply, answer) = channel();
                if self
                    .tx
                    .send(Out::Approval {
                        call: call.clone(),
                        reply,
                    })
                    .is_err()
                {
                    return ApprovalDecision::Rejected;
                }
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

pub struct Handles {
    pub cmds: Sender<Cmd>,
    pub out: Receiver<Out>,
    pub cancel: CancelToken,
    pub mode: Arc<Mutex<ApprovalMode>>,
    /// Messages for the running agent, delivered at its next step.
    pub steering: harness_core::Steering,
}

pub struct Setup {
    pub spec: EndpointSpec,
    pub profile: ModelProfile,
    pub agent: AgentArgs,
    pub root: PathBuf,
    pub mode: ApprovalMode,
    pub session: SessionLog,
    pub session_file: PathBuf,
}

pub fn spawn(setup: Setup) -> Result<Handles, String> {
    let (cmd_tx, cmd_rx) = channel::<Cmd>();
    let (out_tx, out_rx) = channel::<Out>();
    let cancel = CancelToken::new();
    let mode = Arc::new(Mutex::new(setup.mode));
    let steering = harness_core::Steering::new();
    let handles = Handles {
        cmds: cmd_tx,
        out: out_rx,
        cancel: cancel.clone(),
        mode: Arc::clone(&mode),
        steering: steering.clone(),
    };
    std::thread::Builder::new()
        .name("arh-agent".into())
        .spawn(move || {
            if let Err(error) = serve(setup, cmd_rx, out_tx.clone(), cancel, mode, steering) {
                let _ = out_tx.send(Out::Fatal(error));
            }
        })
        .map_err(|e| format!("spawn agent thread: {e}"))?;
    Ok(handles)
}

fn serve(
    setup: Setup,
    cmds: Receiver<Cmd>,
    tx: Sender<Out>,
    cancel: CancelToken,
    mode: Arc<Mutex<ApprovalMode>>,
    steering: harness_core::Steering,
) -> Result<(), String> {
    let Setup {
        mut spec,
        mut profile,
        mut agent,
        root,
        session,
        mut session_file,
        ..
    } = setup;
    let crate::agent_cli::Prepared {
        mut tools,
        executor,
        mut system,
        mut loop_config,
        mut generation,
        mut context_file,
        mut ledger,
        mut hooks,
        harness,
    } = agent.prepare(&root, &spec)?;
    let mut executor = with_swarm_tool(&mut tools, executor, tx.clone());
    let _ = tx.send(Out::Harness(harness.name.clone()));
    let always = Arc::new(Mutex::new(BTreeSet::new()));
    let mut approver = agent.policy(UiApprover {
        tx: tx.clone(),
        mode,
        always: always.clone(),
    })?;
    let mut client = spec.client_with_cancel(Some(cancel.clone()));
    let mut session = session;
    // Opened on the first prompt; `Err` (no git, huge workspace) turns `/revert` off quietly.
    let mut checkpoints: Option<Result<crate::checkpoint::Checkpoints, String>> = None;
    let mut configuration_error = None;
    while let Ok(cmd) = cmds.recv() {
        // A provider change affects the harness preset, tool permissions, sub-call
        // environment and generation settings. Refresh them together before the next turn.
        match cmd {
            Cmd::Window(tokens) => profile.context_window = tokens,
            Cmd::Configure(..) | Cmd::Harness(_) | Cmd::Cua(_) => {
                // Never carry a desktop approval to a different target, model,
                // or harness (which could have its own tools with these names).
                if let Ok(mut grants) = always.lock() {
                    grants.remove("computer");
                    grants.remove("computer_screenshot");
                }
                let mut next = agent.clone();
                if let Cmd::Configure(new_spec, new_profile) = cmd {
                    // A desktop grant is scoped to the selected model and endpoint.
                    next.cua = None;
                    spec = *new_spec;
                    profile = *new_profile;
                    client = spec.client_with_cancel(Some(cancel.clone()));
                } else if let Cmd::Harness(choice) = cmd {
                    next.harness = choice;
                } else if let Cmd::Cua(target) = cmd {
                    next.cua = target;
                }
                match next.prepare(&root, &spec) {
                    Ok(prepared) => {
                        configuration_error = None;
                        agent = next;
                        tools = prepared.tools;
                        executor = with_swarm_tool(&mut tools, prepared.executor, tx.clone());
                        system = prepared.system;
                        loop_config = prepared.loop_config;
                        generation = prepared.generation;
                        context_file = prepared.context_file;
                        ledger = prepared.ledger;
                        hooks = prepared.hooks;
                        let _ = tx.send(Out::Harness(prepared.harness.name));
                    }
                    Err(error) => {
                        let message =
                            format!("Could not prepare the harness for {}. {error}", spec.model);
                        configuration_error = Some(message.clone());
                        let _ = tx.send(Out::Fatal(message));
                    }
                }
            }
            Cmd::Context | Cmd::Prompt(_) | Cmd::Aside(_) if configuration_error.is_some() => {
                // Never send a turn with the previous provider's tools or credentials.
                if let Some(error) = &configuration_error {
                    let _ = tx.send(Out::Fatal(error.clone()));
                }
            }
            Cmd::Context => {
                let report = context_report(&system, &tools, &session, profile.context_window);
                let _ = tx.send(Out::Note(report));
            }
            Cmd::Aside(question) => {
                // A copy of the conversation; the side question and its answer are dropped.
                let config = harness_core::LoopConfig {
                    max_turns: 2,
                    finish_check: false,
                    edit_guidance: false,
                    plan_first: false,
                    time_limit_secs: None,
                    ..loop_config
                };
                let mut refuse = RefuseAll;
                let mut no_tools = harness_core::ToolRouter::new();
                cancel.reset();
                let run = Agent::new(
                    profile.clone(),
                    config,
                    &tools,
                    &mut client,
                    &mut no_tools,
                    &mut refuse,
                )
                .with_generation(generation.clone())
                .with_cancel(cancel.clone())
                .resume(
                    session.clone(),
                    &format!(
                        "[side question: answer briefly from what you already know, without \
                         calling tools; this exchange is not kept in the conversation]\n\n\
                         {question}"
                    ),
                    &system,
                );
                let answer = if run.final_text.trim().is_empty() {
                    "(no answer)".to_string()
                } else {
                    run.final_text
                };
                let _ = tx.send(Out::Note(format!("**btw** · {question}\n\n{answer}")));
                let late = steering.take();
                if !late.is_empty() {
                    let _ = tx.send(Out::Late(late));
                }
                // Its own turn limit is an implementation detail, not something to report.
                let end = match run.end {
                    harness_core::EndReason::Interrupted => harness_core::EndReason::Interrupted,
                    _ => harness_core::EndReason::Completed,
                };
                let _ = tx.send(Out::Done(end));
            }
            Cmd::Reset(new_session, file) => {
                session = *new_session;
                session_file = file;
            }
            Cmd::Prompt(task) => {
                cancel.reset();
                let store = checkpoints.get_or_insert_with(|| {
                    crate::checkpoint::Checkpoints::open(
                        &root,
                        &crate::config::data_dir().join("checkpoints"),
                    )
                });
                let snapshot = store.as_ref().map_err(Clone::clone).and_then(|store| {
                    store
                        .snapshot(&crate::agent_cli::clip(&task, 72))
                        .map(|commit| (commit, store.clone()))
                });
                let _ = tx.send(match snapshot {
                    Ok((commit, store)) => Out::Checkpoint(commit, session.events.len(), store),
                    Err(error) => Out::CheckpointUnavailable(error),
                });
                let run = {
                    let delta_tx = tx.clone();
                    let mut sink = move |event: &StreamEvent| match event {
                        StreamEvent::TextDelta(text) => {
                            let _ = delta_tx.send(Out::Delta(text.clone()));
                        }
                        StreamEvent::ToolCallDelta {
                            index,
                            name,
                            arguments,
                            ..
                        } => {
                            let _ = delta_tx.send(Out::ToolDelta {
                                index: *index,
                                name: name.clone(),
                                bytes: arguments.len(),
                            });
                        }
                        _ => {}
                    };
                    let event_tx = tx.clone();
                    let mut observe = move |event: &Event| {
                        let _ = event_tx.send(Out::Event(Box::new(event.clone())));
                    };
                    let mut agent_loop = Agent::new(
                        profile.clone(),
                        loop_config,
                        &tools,
                        &mut client,
                        &mut executor,
                        &mut approver,
                    )
                    .with_generation(generation.clone())
                    .with_usage_ledger(ledger.clone())
                    .with_cancel(cancel.clone())
                    .with_steering(steering.clone())
                    .with_stream_sink(&mut sink)
                    .with_observer(&mut observe)
                    .with_archive(session_file.clone());
                    if let Some(file) = &context_file {
                        agent_loop = agent_loop.with_context_file(file.clone());
                    }
                    if let Some(runtime) = hooks.as_mut() {
                        agent_loop = agent_loop.with_hooks(runtime);
                    }
                    agent_loop.resume(std::mem::take(&mut session), &task, &system)
                };
                session = run.session;
                if let Some(parent) = session_file.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Err(error) = harness_core::save_session(&session, &session_file) {
                    let _ = tx.send(Out::Fatal(format!("save session: {error}")));
                }
                // Sent after the run's last step: they become the next prompt.
                let late = steering.take();
                if !late.is_empty() {
                    let _ = tx.send(Out::Late(late));
                }
                if tx.send(Out::Done(run.end)).is_err() {
                    break;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_report_breaks_the_window_down() {
        let mut session = harness_core::SessionLog::new();
        session.record(harness_core::EventKind::UserMessage {
            text: "fix the parser please".repeat(20),
        });
        let mut tools = harness_core::ToolRegistry::new();
        tools.register(harness_core::harness_config::bash_tool_spec());
        let report = context_report(&"system ".repeat(400), &tools, &session, 100_000);
        assert!(report.contains("| system prompt |"), "{report}");
        assert!(report.contains("| tool definitions |"), "{report}");
        assert!(report.contains("| user |"), "{report}");
        assert!(report.contains("| free |"), "{report}");
        assert!(report.contains("of 100000 tokens"), "{report}");
    }

    #[test]
    fn always_keys_group_shell_by_program() {
        let call = |name: &str, args: serde_json::Value| ToolCall {
            id: "1".into(),
            name: name.into(),
            arguments: args,
        };
        assert_eq!(
            always_key(&call(
                "shell",
                serde_json::json!({"command": "cargo test -p x"})
            )),
            "shell:cargo"
        );
        let bash = |command: &str| call("bash", serde_json::json!({"command":command}));
        assert_eq!(always_key(&bash("cargo test")), "bash:cargo");
        assert_ne!(always_key(&bash("cargo test")), always_key(&bash("make")));
        assert_ne!(
            always_key(&bash("cargo test")),
            always_key(&bash("cargo test && make"))
        );
        assert_eq!(
            approval_scope(&bash("cargo test | head")),
            "this exact request"
        );
        assert_eq!(
            always_key(&call("edit_file", serde_json::json!({"path": "a"}))),
            "edit_file"
        );
    }
}
