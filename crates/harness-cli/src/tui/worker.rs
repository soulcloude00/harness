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
    /// Replace the session (new chat or resume).
    Reset(Box<SessionLog>, PathBuf),
    /// Switch harness: `Some(preset or file)`, or `None` for this model's saved default.
    Harness(Option<String>),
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
    Checkpoint(String, usize),
}

/// Give the main agent a `swarm` tool: delegate a multi-file build to a background team and
/// keep talking. The call returns at once; the team's report arrives later as a new message.
fn with_swarm_tool(
    tools: &mut harness_core::ToolRegistry,
    executor: harness_core::ToolRouter<'static>,
    tx: Sender<Out>,
) -> harness_core::ToolRouter<'static> {
    if tools.specs().next().is_none() {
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

/// The key "always allow" remembers: the tool, or the program for shell commands.
pub fn always_key(call: &ToolCall) -> String {
    if call.name == "shell" {
        let program = call
            .arguments
            .get("command")
            .and_then(serde_json::Value::as_str)
            .and_then(|command| command.split_whitespace().next())
            .unwrap_or_default();
        format!("shell:{program}")
    } else {
        call.name.clone()
    }
}

struct UiApprover {
    tx: Sender<Out>,
    mode: Arc<Mutex<ApprovalMode>>,
    always: Arc<Mutex<BTreeSet<String>>>,
}

impl Approver for UiApprover {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        if self
            .always
            .lock()
            .map(|set| set.contains(&always_key(call)))
            .unwrap_or(false)
        {
            return ApprovalDecision::Approved;
        }
        let mode = self.mode.lock().map(|m| *m).unwrap_or(ApprovalMode::Ask);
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
    let handles = Handles {
        cmds: cmd_tx,
        out: out_rx,
        cancel: cancel.clone(),
        mode: Arc::clone(&mode),
    };
    std::thread::Builder::new()
        .name("arh-agent".into())
        .spawn(move || {
            if let Err(error) = serve(setup, cmd_rx, out_tx.clone(), cancel, mode) {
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
    let mut approver = agent.policy(UiApprover {
        tx: tx.clone(),
        mode,
        always: Arc::new(Mutex::new(BTreeSet::new())),
    })?;
    let mut client = spec.client_with_cancel(Some(cancel.clone()));
    let mut session = session;
    // Opened on the first prompt; `Err` (no git, huge workspace) turns `/revert` off quietly.
    let mut checkpoints: Option<Result<crate::checkpoint::Checkpoints, String>> = None;
    while let Ok(cmd) = cmds.recv() {
        match cmd {
            Cmd::Configure(new_spec, new_profile) => {
                spec = *new_spec;
                profile = *new_profile;
                client = spec.client_with_cancel(Some(cancel.clone()));
            }
            Cmd::Harness(choice) => {
                // Rebuild tools, prompt, and loop settings for a different harness. The
                // conversation is kept; only how the next turns run changes.
                let mut next = agent.clone();
                next.harness = choice;
                match next.prepare(&root, &spec) {
                    Ok(prepared) => {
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
                        let _ = tx.send(Out::Fatal(format!("switch harness: {error}")));
                    }
                }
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
                if let Ok(store) = store
                    && let Ok(commit) = store.snapshot(&crate::agent_cli::clip(&task, 72))
                {
                    let _ = tx.send(Out::Checkpoint(commit, session.events.len()));
                }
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
        assert_eq!(
            always_key(&call("edit_file", serde_json::json!({"path": "a"}))),
            "edit_file"
        );
    }
}
