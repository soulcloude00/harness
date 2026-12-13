//! `arh -p --orchestrate`: one orchestrator agent runs a task end to end. It spawns sub-agents,
//! answers their questions and approval requests, and escalates to whoever started it (the
//! "main agent": a chat assistant such as Sense, or the person at the terminal) only when it
//! cannot decide.
//!
//! Chain of decisions: sub-agent → orchestrator → main agent → human. Each level decides what
//! it reasonably can and passes up only what it cannot.
//!
//! With `--json` the process speaks a line protocol, so a host can drive it:
//!
//! stdout, one object per line (`type` is the tag):
//! - `started {run, model, workspace, run_dir}`
//! - `agent_started {agent, task}` / `agent_finished {agent, ok, end, text}`
//! - `progress {agent, text}`: a tool call, error or (with `-v`) a reply, for a live view
//! - `agent_question {id, agent, kind, text}`: a sub-agent asked the orchestrator (informational)
//! - `question {id, kind, text, options}`: the orchestrator needs the host; answer it on stdin
//! - `final {ok, end, text, turns, usage, cost, run_dir}` ends a run. With missing usage,
//!   `incomplete_usage` is true and `cost` is null.
//!
//! stdin, one object per line:
//! - `{"type":"answer","id":"h1","text":"..."}` answers a `question`
//! - `{"type":"message","text":"..."}` reaches the orchestrator at its next step
//! - `{"type":"cancel"}` stops everything
//!
//! When stdin closes, pending and later questions get "nobody is available" and the
//! orchestrator decides on its own; approvals it would have asked for are denied.

use std::collections::BTreeMap;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use harness_core::{
    Agent, ApprovalDecision, Approver, CancelToken, EndReason, EndpointSpec, Event, EventKind,
    ModelProfile, Permission, SessionLog, Steering, ToolCall, ToolExecutor, ToolSpec, Usage,
    UsageReport, append_usage_report, new_id,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent_cli::{
    AgentArgs, ApprovalMode, EndpointArgs, Prepared, check_depth, clip, describe_call, end_label,
    mode_approver, report_usage_to_parent,
};

/// Tools only the orchestrator has.
pub const ORCHESTRATOR_TOOLS: [&str; 10] = [
    "spawn_agent",
    "wait",
    "answer_agent",
    "message_agent",
    "cancel_agent",
    "ask_main",
    "use_desktop",
    "request_takeover",
    "use_apps",
    "use_secret",
];

/// Tools that never act on the computer, so they run while the person holds it (and must, or a paused run could
/// never coordinate, ask, or hear back).
const RUNS_WHILE_HELD: [&str; 12] = [
    "wait",
    "answer_agent",
    "message_agent",
    "cancel_agent",
    "ask_main",
    "use_desktop",
    "request_takeover",
    "ask_orchestrator",
    "spawn_agent",
    "recall",
    "use_apps",
    "use_secret",
];

const TAKEOVER_NOTE: &str = "When a step needs the person themselves on the screen (a CAPTCHA or other human check, \
signing in, a one-time code, a payment), call `request_takeover` saying exactly what they need to do. Never ask for \
passwords or codes in text. While the person holds the computer your actions wait; when they hand it back, look at \
the screen again before acting, since things may have changed.";

/// The longest a single `wait` blocks before reporting "still running".
const MAX_WAIT_SECS: u64 = 900;
/// How many times a run that finished with sub-agents still working is sent back to them.
const MAX_DRAIN_ROUNDS: usize = 2;
const POLL: Duration = Duration::from_millis(200);

const ORCHESTRATOR_NOTE: &str = "\
# You are the orchestrator

A main agent that talks to the human handed you this task. The human gave the first instruction \
and wants the finished result; everything in between is yours. Run it end to end:

- Plan, then split independent work across sub-agents with `spawn_agent`. Each sub-agent gets its \
own tools and this workspace but none of your context, so give it a complete, self-contained \
brief: goal, relevant paths and facts, constraints, and what to report back. Agents that edit \
must not touch the same files. Do small steps yourself.
- Call `wait` to collect finished work and sub-agents' questions. Sub-agents ask you before \
consequential or ambiguous steps, and approval requests for risky tool calls come to you too. \
Answer with `answer_agent`: approve what is safe and in scope, deny or redirect the rest with a \
reason. Use `message_agent` to redirect a working agent and `cancel_agent` to stop one.
- Decide everything you reasonably can. Use `ask_main` only for what truly needs the human or \
facts you cannot get: irreversible or outward-facing actions (sending messages, payments, \
deleting their data), confidential matters, or real ambiguity about what they want. Ask one \
clear question with options when you can.
- Work headless by default: the shell, scripts, command-line tools and a headless browser cover almost \
everything. Only when a step truly needs a screen (a site that blocks headless browsers, a desktop app, checking \
how something looks, filling a form by clicking) call `use_desktop` with the reason; it turns on this computer's \
desktop and tells you how to reach it, and you pass that on to the sub-agents that need it.
- When a step needs the person themselves on the screen (a CAPTCHA or other human check, signing in, a \
one-time code, a payment), call `request_takeover` saying exactly what they need to do; never ask for passwords or \
codes in text. While the person holds the computer, actions wait; when they hand it back, look again before acting.
- The person's own apps and data (their email, calendar, notes, contacts, what they told the assistant) are not on \
this computer. Ask for what you need from them with `use_apps`, as a plain request (\"the last 3 emails from Sam \
about the deck\", \"draft a reply to Sam saying Friday works\"); you get the facts back. Anything it would send or \
change waits for the person's confirmation.
- Passwords, API keys, tokens and other secrets come from the person's vault: call `use_secret` with its name \
(\"GitHub token\", \"login for acme.com\") and why; you get the path of a file that holds it. Use it only where \
it's needed (e.g. TOKEN=\"$(cat <path>)\" inside the command) and tell sub-agents the path, not the value. Never \
print, echo, log, copy or save a secret, and never put one in a message or your final answer. Never ask for \
secrets in text: if the person has none saved, `use_secret` asks them securely.
- Check results before you trust them. Do not finish while sub-agents are still running.
- Your final message is what the human receives: the outcome, where the results are, and anything \
they must do. Lead with the answer; keep it short.";

fn sub_agent_note(name: &str) -> String {
    format!(
        "\n\n# You are sub-agent `{name}`\n\nAn orchestrator assigned you this task and is \
         coordinating other agents. Work autonomously. Before a consequential, irreversible or \
         ambiguous step, or anything touching confidential data, call `ask_orchestrator` \
         instead of guessing; it answers or gets the answer from above. Some tool calls need \
         approval; those go to the orchestrator automatically. Your final message is your \
         report to the orchestrator: what you did, what you found (with paths), and anything \
         left undone. {TAKEOVER_NOTE}"
    )
}

// ── wire protocol ───────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Question,
    Approval,
    /// The run needs a screen: the host starts the computer's desktop and answers how to reach it.
    Desktop,
    /// The person must do a step on the screen themselves (a CAPTCHA, a sign-in, a code, a payment). The host
    /// hands them control and answers when they give it back.
    Takeover,
    /// Something from the person's own apps and data, which only the host can reach (their mail, calendar, notes,
    /// memory). The host does it and answers with the facts; writes go through the host's own confirmation.
    Apps,
    /// A secret from the person's vault (a password, an API key). `text` is the secret's name, then a newline and
    /// why it's needed. The host answers with where to read it (a file path), never the value in the text.
    Secret,
}

/// Lines written to stdout with `--json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Outbound {
    Started {
        run: String,
        model: String,
        workspace: String,
        run_dir: String,
    },
    AgentStarted {
        agent: String,
        task: String,
    },
    Progress {
        agent: String,
        text: String,
    },
    AgentQuestion {
        id: String,
        agent: String,
        kind: Kind,
        text: String,
    },
    Question {
        id: String,
        kind: Kind,
        text: String,
        options: Vec<String>,
        /// What the run will do if nobody answers in time (the host decides when that is).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default: Option<String>,
    },
    AgentFinished {
        agent: String,
        ok: bool,
        end: String,
        text: String,
    },
    Final {
        ok: bool,
        end: String,
        text: String,
        turns: usize,
        usage: Usage,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        incomplete_usage: bool,
        cost: Option<f64>,
        run_dir: String,
    },
}

/// Lines read from stdin with `--json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Inbound {
    Answer {
        id: String,
        text: String,
    },
    Message {
        text: String,
    },
    Cancel,
    /// The person took control of the computer: agents' actions wait until `resume`.
    Pause,
    /// The person handed the computer back, optionally saying what they did.
    Resume {
        #[serde(default)]
        note: Option<String>,
    },
}

/// Where protocol lines go.
pub trait Sink: Send + Sync {
    fn send(&self, message: Outbound);
}

/// JSON lines on stdout, or readable lines on stderr.
pub struct Stdout {
    pub json: bool,
}

impl Sink for Stdout {
    fn send(&self, message: Outbound) {
        if self.json {
            if let Ok(line) = serde_json::to_string(&message) {
                let mut out = io::stdout().lock();
                let _ = writeln!(out, "{line}");
                let _ = out.flush();
            }
            return;
        }
        let line = match &message {
            Outbound::Started { model, run_dir, .. } => {
                format!("arh orchestrator · {model} · logs {run_dir}")
            }
            Outbound::AgentStarted { agent, task } => {
                format!("+ {agent}: {}", clip(task, 120))
            }
            Outbound::Progress { agent, text } => format!("  {agent} · {text}"),
            Outbound::AgentQuestion {
                id, agent, text, ..
            } => format!("? {agent} asks ({id}): {}", clip(text, 200)),
            Outbound::Question { .. } => return,
            Outbound::AgentFinished { agent, end, .. } => format!("✓ {agent} {end}"),
            Outbound::Final { .. } => return,
        };
        eprintln!("{line}");
    }
}

/// Who answers the orchestrator's own questions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Host {
    /// A program on stdin (`--json`).
    Json,
    /// The person at this terminal.
    Console,
    /// Nobody; the orchestrator decides alone.
    Nobody,
}

// ── shared state ────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Status {
    Running,
    Finished { end: EndReason, text: String },
}

struct Member {
    task: String,
    status: Status,
    reported: bool,
    cancel: CancelToken,
    steering: Steering,
}

struct Pending {
    agent: String,
    kind: Kind,
    text: String,
    reply: Sender<String>,
    seen: bool,
}

#[derive(Default)]
struct State {
    agents: BTreeMap<String, Member>,
    order: Vec<String>,
    questions: BTreeMap<String, Pending>,
    host_waiting: BTreeMap<String, Sender<String>>,
    next_id: u64,
    host_gone: bool,
    /// The orchestrator is blocked in `wait`, so news reaches it there rather than by steering.
    waiting: bool,
    handles: Vec<JoinHandle<()>>,
    usage: UsageReport,
    /// The person holds the computer: actions wait (see `Gated`).
    paused: bool,
}

/// Runs one sub-agent to completion on the calling thread (already a fresh thread).
pub type SpawnFn =
    Arc<dyn Fn(&Arc<Board>, &str, &str, CancelToken, Steering) -> SubResult + Send + Sync>;

/// What a sub-agent run produced.
pub struct SubResult {
    pub end: EndReason,
    pub text: String,
    pub usage: UsageReport,
}

/// Everything the orchestrator, its sub-agents, and the stdin reader share.
pub struct Board {
    state: Mutex<State>,
    wake: Condvar,
    out: Arc<dyn Sink>,
    host: Host,
    /// Stops the whole run.
    pub cancel: CancelToken,
    /// Messages for the orchestrator, delivered at its next step.
    pub inbox: Steering,
    spawn: SpawnFn,
    /// Where the orchestrator's usage ledger is, so sub-agents' spend shows in its meter.
    ledger: Option<PathBuf>,
}

impl Board {
    pub fn new(out: Arc<dyn Sink>, host: Host, spawn: SpawnFn, ledger: Option<PathBuf>) -> Self {
        Self {
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
            out,
            host,
            cancel: CancelToken::new(),
            inbox: Steering::new(),
            spawn,
            ledger,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn send(&self, message: Outbound) {
        self.out.send(message);
    }

    fn next_id(state: &mut State, prefix: &str) -> String {
        state.next_id += 1;
        format!("{prefix}{}", state.next_id)
    }

    /// Start a sub-agent on its own thread. Names must be unique.
    pub fn spawn_agent(self: &Arc<Self>, name: Option<&str>, task: &str) -> Result<String, String> {
        if task.trim().is_empty() {
            return Err("task is empty".into());
        }
        if self.cancel.is_cancelled() {
            return Err("the run is stopping".into());
        }
        let mut state = self.lock();
        let name = match name.map(str::trim).filter(|n| !n.is_empty()) {
            Some(name) => {
                let name: String = name
                    .chars()
                    .map(|c| {
                        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                            c
                        } else {
                            '-'
                        }
                    })
                    .take(40)
                    .collect();
                if state.agents.contains_key(&name) {
                    return Err(format!("an agent named `{name}` already exists"));
                }
                name
            }
            None => format!("agent-{}", state.order.len() + 1),
        };
        let cancel = CancelToken::new();
        let steering = Steering::new();
        state.agents.insert(
            name.clone(),
            Member {
                task: task.to_string(),
                status: Status::Running,
                reported: false,
                cancel: cancel.clone(),
                steering: steering.clone(),
            },
        );
        state.order.push(name.clone());
        let board = Arc::clone(self);
        let (agent, brief) = (name.clone(), task.to_string());
        let handle = std::thread::Builder::new()
            .name(name.clone())
            .spawn(move || {
                let spawn = Arc::clone(&board.spawn);
                let result = spawn(&board, &agent, &brief, cancel, steering);
                board.finish(&agent, result);
            })
            .map_err(|e| format!("spawn {name}: {e}"))?;
        state.handles.push(handle);
        drop(state);
        self.send(Outbound::AgentStarted {
            agent: name.clone(),
            task: task.to_string(),
        });
        Ok(name)
    }

    fn finish(&self, agent: &str, result: SubResult) {
        if let Some(ledger) = &self.ledger {
            append_usage_report(ledger, &result.usage);
        }
        let ok = result.end == EndReason::Completed;
        {
            let mut state = self.lock();
            state.usage.merge(result.usage);
            // Questions it left open can no longer be answered usefully.
            state.questions.retain(|_, q| q.agent != agent);
            if let Some(member) = state.agents.get_mut(agent) {
                member.status = Status::Finished {
                    end: result.end,
                    text: result.text.clone(),
                };
            }
        }
        self.wake.notify_all();
        self.send(Outbound::AgentFinished {
            agent: agent.to_string(),
            ok,
            end: end_label(result.end).to_string(),
            text: result.text,
        });
    }

    /// Spend of every sub-agent so far.
    pub fn sub_usage(&self) -> UsageReport {
        self.lock().usage
    }

    pub fn running(&self) -> Vec<String> {
        let state = self.lock();
        state
            .order
            .iter()
            .filter(|name| matches!(state.agents[*name].status, Status::Running))
            .cloned()
            .collect()
    }

    /// A sub-agent asks the orchestrator and blocks until it answers, the agent is cancelled,
    /// or the run stops (`None`).
    pub fn ask_orchestrator(
        &self,
        agent: &str,
        kind: Kind,
        text: &str,
        cancel: &CancelToken,
    ) -> Option<String> {
        let (reply, answer) = channel();
        let id = {
            let mut state = self.lock();
            let id = Self::next_id(&mut state, "q");
            let seen = !state.waiting;
            state.questions.insert(
                id.clone(),
                Pending {
                    agent: agent.to_string(),
                    kind,
                    text: text.to_string(),
                    reply,
                    seen,
                },
            );
            if seen {
                // Busy elsewhere: deliver it with the orchestrator's next step.
                self.inbox.push(render_question(&id, agent, kind, text));
            }
            id
        };
        self.wake.notify_all();
        self.send(Outbound::AgentQuestion {
            id: id.clone(),
            agent: agent.to_string(),
            kind,
            text: text.to_string(),
        });
        let answer = loop {
            match answer.recv_timeout(POLL) {
                Ok(text) => break Some(text),
                Err(RecvTimeoutError::Disconnected) => break None,
                Err(RecvTimeoutError::Timeout) => {
                    if cancel.is_cancelled() || self.cancel.is_cancelled() {
                        break None;
                    }
                }
            }
        };
        self.lock().questions.remove(&id);
        answer
    }

    /// The orchestrator asks the main agent (or the person at the terminal). `None` means
    /// nobody answered.
    pub fn ask_host(&self, kind: Kind, text: &str, options: &[String]) -> Option<String> {
        self.ask_host_with(kind, text, options, None)
    }

    /// [`Board::ask_host`] with the answer the run would take if nobody replies in time.
    pub fn ask_host_with(
        &self,
        kind: Kind,
        text: &str,
        options: &[String],
        default: Option<&str>,
    ) -> Option<String> {
        self.ask_host_for(kind, text, options, default, None)
    }

    /// Asked on behalf of one agent: stopping that agent (`cancel`) withdraws the question too.
    pub fn ask_host_for(
        &self,
        kind: Kind,
        text: &str,
        options: &[String],
        default: Option<&str>,
        cancel: Option<&CancelToken>,
    ) -> Option<String> {
        match self.host {
            Host::Nobody => None,
            Host::Console if matches!(kind, Kind::Desktop | Kind::Apps | Kind::Secret) => None,
            Host::Console => console_ask(text, options),
            Host::Json => {
                let (reply, answer) = channel();
                let id = {
                    let mut state = self.lock();
                    if state.host_gone {
                        return None;
                    }
                    let id = Self::next_id(&mut state, "h");
                    state.host_waiting.insert(id.clone(), reply);
                    id
                };
                self.send(Outbound::Question {
                    id: id.clone(),
                    kind,
                    text: text.to_string(),
                    options: options.to_vec(),
                    default: default.map(str::to_string),
                });
                let answer = loop {
                    match answer.recv_timeout(POLL) {
                        Ok(text) => break Some(text),
                        Err(RecvTimeoutError::Disconnected) => break None,
                        Err(RecvTimeoutError::Timeout)
                            if self.cancel.is_cancelled()
                                || cancel.is_some_and(CancelToken::is_cancelled) =>
                        {
                            break None;
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                    }
                };
                self.lock().host_waiting.remove(&id);
                answer
            }
        }
    }

    /// Apply one control line from the host.
    pub fn handle(&self, line: Inbound) -> Result<(), String> {
        match line {
            Inbound::Answer { id, text } => {
                let reply = self.lock().host_waiting.remove(&id);
                match reply {
                    Some(reply) => {
                        let _ = reply.send(text);
                        Ok(())
                    }
                    None => Err(format!("no open question `{id}`")),
                }
            }
            Inbound::Message { text } => {
                self.inbox
                    .push(format!("[message from the main agent] {text}"));
                self.wake.notify_all();
                Ok(())
            }
            Inbound::Cancel => {
                self.stop();
                Ok(())
            }
            Inbound::Pause => {
                self.hold(true, None);
                Ok(())
            }
            Inbound::Resume { note } => {
                self.hold(false, note.as_deref());
                Ok(())
            }
        }
    }

    /// The person took (`true`) or handed back (`false`) the computer. Every agent hears it at its next step.
    pub fn hold(&self, held: bool, note: Option<&str>) {
        let mut state = self.lock();
        if state.paused == held {
            return;
        }
        state.paused = held;
        let text = if held {
            "[The person took control of the computer. Your actions wait until they hand it back.]"
                .to_string()
        } else {
            let said = note
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .map(|n| format!(" and said: {n}"))
                .unwrap_or_default();
            format!(
                "[The person handed the computer back{said}. Things on it may have changed: look again before acting.]"
            )
        };
        for member in state.agents.values() {
            if matches!(member.status, Status::Running) {
                member.steering.push(text.clone());
            }
        }
        drop(state);
        self.inbox.push(text);
        self.wake.notify_all();
    }

    #[cfg(test)]
    pub fn is_held(&self) -> bool {
        self.lock().paused
    }

    /// Block while the person holds the computer. `false` when the run or this agent was stopped meanwhile.
    pub fn wait_unheld(&self, cancel: &CancelToken) -> bool {
        let mut state = self.lock();
        while state.paused {
            if cancel.is_cancelled() || self.cancel.is_cancelled() {
                return false;
            }
            state = self
                .wake
                .wait_timeout(state, POLL)
                .map(|(guard, _)| guard)
                .unwrap_or_else(|e| e.into_inner().0);
        }
        true
    }

    /// The host went away: nobody will answer from now on.
    pub fn host_gone(&self) {
        let mut state = self.lock();
        state.host_gone = true;
        state.host_waiting.clear();
        let held = state.paused;
        drop(state);
        // Nobody is left to hand the computer back: don't keep the agents paused for a person who's gone.
        if held {
            self.hold(false, Some("(the session ended)"));
        }
    }

    /// Stop the orchestrator and every sub-agent.
    pub fn stop(&self) {
        self.cancel.cancel();
        let state = self.lock();
        for member in state.agents.values() {
            member.cancel.cancel();
        }
        drop(state);
        self.wake.notify_all();
    }

    /// Wait (bounded) for threads to exit after [`Board::stop`].
    pub fn join(&self, grace: Duration) {
        let handles = std::mem::take(&mut self.lock().handles);
        let deadline = Instant::now() + grace;
        while handles.iter().any(|h| !h.is_finished()) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        for handle in handles {
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
    }

    /// Block until something is new for the orchestrator (a finished agent, an unseen
    /// question, a host message) or the timeout passes, then report it.
    pub fn wait(&self, agents: &[String], timeout: Duration) -> String {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        for name in agents {
            if !state.agents.contains_key(name) {
                return format!("unknown agent `{name}`; known: {}", state.order.join(", "));
            }
        }
        state.waiting = true;
        loop {
            let finished = state
                .order
                .iter()
                .filter(|name| agents.is_empty() || agents.contains(name))
                .any(|name| {
                    let member = &state.agents[name];
                    !member.reported && !matches!(member.status, Status::Running)
                });
            let questions = state.questions.values().any(|q| !q.seen);
            let nothing_running = !state
                .agents
                .values()
                .any(|m| matches!(m.status, Status::Running));
            if finished
                || questions
                || !self.inbox.is_empty()
                || self.cancel.is_cancelled()
                || nothing_running
            {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            state = self
                .wake
                .wait_timeout(state, (deadline - now).min(Duration::from_secs(1)))
                .map(|(guard, _)| guard)
                .unwrap_or_else(|e| e.into_inner().0);
        }
        state.waiting = false;
        let mut report = Vec::new();
        for name in state.order.clone() {
            let member = state.agents.get_mut(&name).expect("ordered agent exists");
            if member.reported {
                continue;
            }
            match &member.status {
                Status::Running => {}
                Status::Finished { end, text } => {
                    report.push(format!(
                        "## `{name}` finished ({})\n{}",
                        end_label(*end),
                        clip(text.trim(), 6_000)
                    ));
                    member.reported = true;
                }
            }
        }
        for (id, question) in state.questions.iter_mut() {
            if !question.seen {
                report.push(render_question(
                    id,
                    &question.agent,
                    question.kind,
                    &question.text,
                ));
                question.seen = true;
            }
        }
        // Anything queued for the next step (host messages, questions that arrived while the
        // orchestrator was busy) is delivered here instead, once.
        let queued = self.inbox.take();
        let open: Vec<String> = state
            .questions
            .keys()
            .filter(|id| {
                let tag = format!("({id})");
                !report.iter().chain(&queued).any(|line| line.contains(&tag))
            })
            .cloned()
            .collect();
        report.extend(queued);
        if !open.is_empty() {
            report.push(format!(
                "Still unanswered (those agents are blocked until you answer): {}",
                open.join(", ")
            ));
        }
        if self.cancel.is_cancelled() {
            report.push("The run was cancelled.".into());
        }
        let running: Vec<String> = state
            .order
            .iter()
            .filter(|name| matches!(state.agents[*name].status, Status::Running))
            .cloned()
            .collect();
        if report.is_empty() {
            report.push(if running.is_empty() {
                "No agents are running and nothing is waiting for you.".to_string()
            } else {
                format!("No news after {}s.", timeout.as_secs())
            });
        }
        if !running.is_empty() {
            report.push(format!("Still running: {}", running.join(", ")));
        }
        report.join("\n\n")
    }

    /// Answer a sub-agent's question.
    pub fn answer(&self, id: &str, text: &str) -> Result<String, String> {
        let question = self.lock().questions.remove(id);
        let Some(question) = question else {
            return Err(format!(
                "no open question `{id}` (it may have been withdrawn)"
            ));
        };
        if question.kind == Kind::Approval && !is_yes(text) {
            // The approver only carries yes/no; tell the agent why at its next step.
            if let Some(member) = self.lock().agents.get(&question.agent) {
                member
                    .steering
                    .push(format!("[orchestrator, on your request {id}] {text}"));
            }
        }
        let _ = question.reply.send(text.to_string());
        Ok(format!("answered {id} ({})", question.agent))
    }

    pub fn message(&self, agent: &str, text: &str) -> Result<String, String> {
        let state = self.lock();
        let member = state
            .agents
            .get(agent)
            .ok_or_else(|| format!("unknown agent `{agent}`"))?;
        if !matches!(member.status, Status::Running) {
            return Err(format!("`{agent}` is not running"));
        }
        member.steering.push(format!("[orchestrator] {text}"));
        Ok(format!("sent to {agent}; it sees it at its next step"))
    }

    pub fn cancel_agent(&self, agent: &str) -> Result<String, String> {
        let state = self.lock();
        let member = state
            .agents
            .get(agent)
            .ok_or_else(|| format!("unknown agent `{agent}`"))?;
        member.cancel.cancel();
        Ok(format!("cancelling {agent}"))
    }

    /// One line per agent, for the drain prompt and logs.
    pub fn roster(&self) -> String {
        let state = self.lock();
        state
            .order
            .iter()
            .map(|name| {
                let member = &state.agents[name];
                let status = match &member.status {
                    Status::Running => "running".to_string(),
                    Status::Finished { end, .. } => end_label(*end).to_string(),
                };
                format!("- {name} ({status}): {}", clip(&member.task, 100))
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn render_question(id: &str, agent: &str, kind: Kind, text: &str) -> String {
    match kind {
        Kind::Question => format!(
            "## `{agent}` asks ({id})\n{text}\nAnswer with answer_agent(question_id=\"{id}\")."
        ),
        Kind::Desktop => format!("## `{agent}` needs the desktop ({id})\n{text}"),
        Kind::Takeover => format!("## `{agent}` needs the person on the screen ({id})\n{text}"),
        Kind::Apps => format!("## `{agent}` needs the person's apps ({id})\n{text}"),
        Kind::Secret => format!("## `{agent}` needs a secret ({id})\n{text}"),
        Kind::Approval => format!(
            "## `{agent}` needs approval ({id})\n{text}\nAnswer with answer_agent(question_id=\
             \"{id}\", answer=\"approve\") or a refusal with the reason."
        ),
    }
}

/// Does an answer grant an approval?
pub fn is_yes(text: &str) -> bool {
    let first = text
        .trim()
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        first.as_str(),
        "y" | "yes" | "ok" | "okay" | "approve" | "approved" | "allow" | "allowed" | "go" | "sure"
    )
}

fn console_ask(text: &str, options: &[String]) -> Option<String> {
    if !io::stdin().is_terminal() {
        return None;
    }
    let mut err = io::stderr().lock();
    let _ = writeln!(err, "\n? {text}");
    if !options.is_empty() {
        let _ = writeln!(err, "  options: {}", options.join(" / "));
    }
    let _ = write!(err, "> ");
    let _ = err.flush();
    drop(err);
    let mut line = String::new();
    io::stdin().read_line(&mut line).ok()?;
    let line = line.trim().to_string();
    (!line.is_empty()).then_some(line)
}

fn approval_text(who: &str, call: &ToolCall) -> String {
    format!(
        "{who} wants to run `{}`: {}",
        call.name,
        describe_call(&call.name, &call.arguments)
    )
}

/// A sub-agent's approvals go to the orchestrator.
struct ToOrchestrator {
    board: Arc<Board>,
    agent: String,
    cancel: CancelToken,
}

impl Approver for ToOrchestrator {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        let text = approval_text(&format!("`{}`", self.agent), call);
        match self
            .board
            .ask_orchestrator(&self.agent, Kind::Approval, &text, &self.cancel)
        {
            Some(answer) if is_yes(&answer) => ApprovalDecision::Approved,
            _ => ApprovalDecision::Rejected,
        }
    }
}

/// The orchestrator's own approvals go to the main agent.
struct ToHost {
    board: Arc<Board>,
}

impl Approver for ToHost {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        let options = ["approve".to_string(), "deny".to_string()];
        match self.board.ask_host(
            Kind::Approval,
            &approval_text("The orchestrator", call),
            &options,
        ) {
            Some(answer) if is_yes(&answer) => ApprovalDecision::Approved,
            _ => ApprovalDecision::Rejected,
        }
    }
}

// ── tools ───────────────────────────────────────────────────────────

pub fn orchestrator_tool_specs() -> Vec<ToolSpec> {
    let allow = |spec: ToolSpec| {
        spec.with_permission(Permission::Allow)
            .with_read_only(false)
    };
    vec![
        allow(ToolSpec::new(
            "spawn_agent",
            "Start a sub-agent on a self-contained task. It runs in parallel with its own tools \
             in this workspace and reports back through `wait`. Returns its name at once.",
            json!({
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Complete brief: goal, context, constraints, what to report."},
                    "name": {"type": "string", "description": "Short unique name, e.g. `tests` or `docs`."}
                },
                "required": ["task"]
            }),
        )),
        allow(ToolSpec::new(
            "wait",
            "Block until a sub-agent finishes, a sub-agent asks you something, or the main \
             agent messages you; then report it. Lists agents still running.",
            json!({
                "type": "object",
                "properties": {
                    "agents": {"type": "array", "items": {"type": "string"}, "description": "Only wake for these agents' results (questions always wake)."},
                    "timeout_secs": {"type": "integer", "description": "Give up after this long (default 600, max 900)."}
                }
            }),
        ))
        .with_max_result_tokens(8_000),
        allow(ToolSpec::new(
            "answer_agent",
            "Answer a sub-agent's question or approval request (by its id, e.g. q3). For \
             approvals, `approve` grants it; anything else denies it and is passed on as the reason.",
            json!({
                "type": "object",
                "properties": {
                    "question_id": {"type": "string"},
                    "answer": {"type": "string"}
                },
                "required": ["question_id", "answer"]
            }),
        )),
        allow(ToolSpec::new(
            "message_agent",
            "Send a running sub-agent a message (redirect, extra facts). It sees it at its next step.",
            json!({
                "type": "object",
                "properties": {
                    "agent": {"type": "string"},
                    "text": {"type": "string"}
                },
                "required": ["agent", "text"]
            }),
        )),
        allow(ToolSpec::new(
            "cancel_agent",
            "Stop a running sub-agent.",
            json!({
                "type": "object",
                "properties": {"agent": {"type": "string"}},
                "required": ["agent"]
            }),
        )),
        takeover_spec(),
        allow(ToolSpec::new(
            "use_apps",
            "Get something from the person's own apps and data (email, calendar, notes, contacts, their memory) \
             or ask for something to be done there. Plain words, one request. Returns the facts; sending or \
             changing anything waits for the person's confirmation.",
            json!({
                "type": "object",
                "properties": {"request": {"type": "string", "description": "What you need, e.g. \"the dates of my next two flights from my email\"."}},
                "required": ["request"]
            }),
        ))
        .with_max_result_tokens(6_000),
        allow(ToolSpec::new(
            "use_secret",
            "Get a password, API key, token or other secret from the person's vault, without it entering the \
             conversation. Returns the path of a file that holds the value (read it with $(cat <path>) where it's \
             used; never print it). If they have none saved under that name, they're asked for it securely.",
            json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "What it is, e.g. \"GitHub token\", \"OpenAI API key\", \"login for acme.com\"."},
                    "reason": {"type": "string", "description": "Why it's needed, in a few words, shown to the person if they're asked."}
                },
                "required": ["name", "reason"]
            }),
        )),
        allow(ToolSpec::new(
            "use_desktop",
            "Turn on this computer's desktop (screen, mouse, keyboard) for steps that cannot be done headless. \
             Returns how to reach it (e.g. the DISPLAY to use). Don't call it for work a shell or headless browser can do.",
            json!({
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "What needs the screen."}},
                "required": ["reason"]
            }),
        )),
        allow(ToolSpec::new(
            "ask_main",
            "Ask the main agent, who speaks for the human. Only for what you cannot decide: \
             irreversible or outward-facing actions, confidential matters, real ambiguity about \
             what the human wants. Blocks until answered.",
            json!({
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}, "description": "Choices, when there are a few."},
                    "default": {"type": "string", "description": "What you'll do if nobody answers in time: always give one when there's a sensible choice, so the job never stalls."}
                },
                "required": ["question"]
            }),
        )),
    ]
}

pub fn takeover_spec() -> ToolSpec {
    ToolSpec::new(
        "request_takeover",
        "Hand the computer to the person for a step only they can do on the screen: a CAPTCHA or other human check, \
         signing in, a one-time code, a payment. Say exactly what they need to do. Blocks until they hand it back.",
        json!({
            "type": "object",
            "properties": {"reason": {"type": "string", "description": "What they need to do, e.g. \"sign in to your bank\"."}},
            "required": ["reason"]
        }),
    )
    .with_permission(Permission::Allow)
    .with_read_only(false)
}

fn takeover(
    board: &Board,
    call: &ToolCall,
    cancel: Option<&CancelToken>,
) -> Result<String, String> {
    let reason = text_arg(call, "reason")?;
    Ok(match board.ask_host_for(Kind::Takeover, reason, &[], None, cancel) {
        Some(answer) => format!(
            "The person handed the computer back: {answer}. Look at the screen again before carrying on."
        ),
        None => "Nobody could take over right now. Skip this step if you can; otherwise stop and say in your \
                 report what needs the person."
            .to_string(),
    })
}

/// Holds back actions on the computer while the person controls it.
pub struct Gated<E> {
    pub inner: E,
    pub board: Arc<Board>,
    pub cancel: CancelToken,
}

impl<E: ToolExecutor> ToolExecutor for Gated<E> {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        if !RUNS_WHILE_HELD.contains(&call.name.as_str()) && !self.board.wait_unheld(&self.cancel) {
            return Err("stopped while the person held the computer".into());
        }
        self.inner.execute(call)
    }
}

/// A sub-agent's `request_takeover`: straight to the person, like a sign-in in dusk/OpenMausBot (no bot decides it).
struct TakeoverTool {
    board: Arc<Board>,
    cancel: Option<CancelToken>,
}

impl ToolExecutor for TakeoverTool {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        takeover(&self.board, call, self.cancel.as_ref())
    }
}

pub fn ask_orchestrator_spec() -> ToolSpec {
    ToolSpec::new(
        "ask_orchestrator",
        "Ask the orchestrator before a consequential, irreversible or ambiguous step, or one that \
         touches confidential data. Blocks until it answers.",
        json!({
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"]
        }),
    )
    .with_permission(Permission::Allow)
    .with_read_only(false)
}

fn text_arg<'v>(call: &'v ToolCall, name: &str) -> Result<&'v str, String> {
    call.arguments
        .get(name)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("`{name}` is required"))
}

/// Executes the orchestrator's tools against the board.
pub struct OrchestratorTools {
    pub board: Arc<Board>,
}

impl ToolExecutor for OrchestratorTools {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        let board = &self.board;
        match call.name.as_str() {
            "spawn_agent" => {
                let task = text_arg(call, "task")?;
                let name = call.arguments.get("name").and_then(Value::as_str);
                let name = board.spawn_agent(name, task)?;
                Ok(format!(
                    "started `{name}`. Call wait to collect its result and questions."
                ))
            }
            "wait" => {
                let agents: Vec<String> = call
                    .arguments
                    .get("agents")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let secs = call
                    .arguments
                    .get("timeout_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or(600)
                    .clamp(1, MAX_WAIT_SECS);
                Ok(board.wait(&agents, Duration::from_secs(secs)))
            }
            "answer_agent" => {
                board.answer(text_arg(call, "question_id")?, text_arg(call, "answer")?)
            }
            "message_agent" => board.message(text_arg(call, "agent")?, text_arg(call, "text")?),
            "cancel_agent" => board.cancel_agent(text_arg(call, "agent")?),
            "request_takeover" => takeover(board, call, None),
            "use_apps" => {
                let request = text_arg(call, "request")?;
                Ok(match board.ask_host(Kind::Apps, request, &[]) {
                    Some(answer) => answer,
                    None => "The person's apps can't be reached from here right now. Carry on without them and \
                             say in your final answer what you couldn't check."
                        .to_string(),
                })
            }
            "use_secret" => {
                let name = text_arg(call, "name")?.trim();
                let reason = text_arg(call, "reason")?.trim();
                let request = format!("{}\n{}", name.replace('\n', " "), reason);
                Ok(match board.ask_host(Kind::Secret, &request, &[]) {
                    Some(answer) => answer,
                    None => format!(
                        "No vault can be reached from here, so `{name}` isn't available. Don't ask for it in text; \
                         carry on without it and say in your final answer what needs it."
                    ),
                })
            }
            "use_desktop" => {
                let reason = text_arg(call, "reason")?;
                Ok(match board.ask_host(Kind::Desktop, reason, &[]) {
                    Some(answer) => answer,
                    None => "No desktop is available on this computer. Do it headless if you can; otherwise say \
                             in your final answer what needs a screen."
                        .to_string(),
                })
            }
            "ask_main" => {
                let question = text_arg(call, "question")?;
                let options: Vec<String> = call
                    .arguments
                    .get("options")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let default = call.arguments.get("default").and_then(Value::as_str);
                Ok(
                    match board.ask_host_with(Kind::Question, question, &options, default) {
                        Some(answer) => format!("The main agent answered: {answer}"),
                        None => {
                            "Nobody above you is available. Make the call yourself, choosing the \
                             safest reasonable option, and state the assumption in your final \
                             answer."
                                .to_string()
                        }
                    },
                )
            }
            other => Err(format!("unknown orchestrator tool `{other}`")),
        }
    }
}

/// A sub-agent's `ask_orchestrator`.
struct AskTool {
    board: Arc<Board>,
    agent: String,
    cancel: CancelToken,
}

impl ToolExecutor for AskTool {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        let question = text_arg(call, "question")?;
        match self
            .board
            .ask_orchestrator(&self.agent, Kind::Question, question, &self.cancel)
        {
            Some(answer) => Ok(format!("The orchestrator answered: {answer}")),
            None => Err("no answer (the run is stopping or you were cancelled)".into()),
        }
    }
}

/// Short live-view line for an event, if it is worth showing.
fn progress_text(event: &Event, verbose: bool) -> Option<String> {
    match &event.kind {
        EventKind::ToolCall {
            tool, arguments, ..
        } => {
            if ORCHESTRATOR_TOOLS.contains(&tool.as_str()) || tool == "ask_orchestrator" {
                return None;
            }
            Some(format!("{tool} {}", describe_call(tool, arguments)))
        }
        EventKind::Error { message } => Some(format!("error: {}", clip(message, 200))),
        EventKind::ModelReply { text, .. } if verbose && !text.trim().is_empty() => {
            Some(clip(text.trim(), 300))
        }
        _ => None,
    }
}

// ── running ─────────────────────────────────────────────────────────

/// Sub-agents built from the same endpoint and harness as the orchestrator.
fn real_spawner(
    spec: EndpointSpec,
    profile: ModelProfile,
    agent: AgentArgs,
    root: PathBuf,
    approve: ApprovalMode,
    run_dir: PathBuf,
    verbose: bool,
) -> SpawnFn {
    Arc::new(move |board, name, task, cancel, steering| {
        let run = || -> Result<SubResult, String> {
            let Prepared {
                mut tools,
                executor,
                mut system,
                loop_config,
                generation,
                context_file,
                ledger,
                mut hooks,
                ..
            } = agent.prepare(&root, &spec)?;
            tools.register(ask_orchestrator_spec());
            tools.register(takeover_spec());
            let mut executor = Gated {
                inner: executor
                    .route(
                        ["ask_orchestrator"],
                        AskTool {
                            board: Arc::clone(board),
                            agent: name.to_string(),
                            cancel: cancel.clone(),
                        },
                    )
                    .route(
                        ["request_takeover"],
                        TakeoverTool {
                            board: Arc::clone(board),
                            cancel: Some(cancel.clone()),
                        },
                    ),
                board: Arc::clone(board),
                cancel: cancel.clone(),
            };
            system.push_str(&sub_agent_note(name));
            let fallback: Box<dyn Approver> = match approve {
                ApprovalMode::Ask => Box::new(ToOrchestrator {
                    board: Arc::clone(board),
                    agent: name.to_string(),
                    cancel: cancel.clone(),
                }),
                mode => mode_approver(mode),
            };
            let mut approver = agent.policy(fallback)?;
            let mut client = spec.client_with_cancel(Some(cancel.clone()));
            let mut observe = |event: &Event| {
                if let Some(text) = progress_text(event, verbose) {
                    board.send(Outbound::Progress {
                        agent: name.to_string(),
                        text,
                    });
                }
            };
            let mut agent_loop = Agent::new(
                profile.clone(),
                loop_config,
                &tools,
                &mut client,
                &mut executor,
                &mut approver,
            )
            .with_generation(generation)
            .with_usage_ledger(ledger)
            .with_cancel(cancel.clone())
            .with_steering(steering)
            .with_observer(&mut observe);
            if let Some(file) = context_file {
                agent_loop = agent_loop.with_context_file(file);
            }
            if let Some(runtime) = hooks.as_mut() {
                agent_loop = agent_loop.with_hooks(runtime);
            }
            let run = agent_loop.run(task, &system);
            let _ = run.session.save(&run_dir.join(format!("{name}.jsonl")));
            Ok(SubResult {
                end: run.end,
                text: run.final_text,
                usage: run.session.usage_report(),
            })
        };
        run().unwrap_or_else(|error| SubResult {
            end: EndReason::Error,
            text: format!("could not start: {error}"),
            usage: UsageReport::default(),
        })
    })
}

/// Read control lines from stdin until it closes.
fn read_control(board: Arc<Board>) {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let result = serde_json::from_str::<Inbound>(line)
            .map_err(|e| format!("bad control line: {e}"))
            .and_then(|message| board.handle(message));
        if let Err(error) = result {
            eprintln!("arh: {error}");
        }
    }
    board.host_gone();
}

/// `arh -p --orchestrate`. Returns whether the orchestrator completed.
pub fn run(
    endpoint: &EndpointArgs,
    agent: &AgentArgs,
    prompt: &str,
    approve: ApprovalMode,
    json: bool,
    verbose: bool,
) -> Result<bool, String> {
    use std::io::Read;
    check_depth()?;
    let spec = endpoint.spec()?;
    let profile = endpoint.profile(&spec)?;
    let root = agent.workspace()?;
    let mut task = prompt.to_string();
    // With --json stdin is the control channel; otherwise piped text joins the task.
    let host = if json {
        Host::Json
    } else {
        if !io::stdin().is_terminal() {
            let mut piped = String::new();
            io::stdin()
                .read_to_string(&mut piped)
                .map_err(|e| format!("read stdin: {e}"))?;
            if !piped.trim().is_empty() {
                task = format!("{task}\n\n<input>\n{piped}\n</input>");
            }
        }
        if io::stdin().is_terminal() {
            Host::Console
        } else {
            Host::Nobody
        }
    };
    if task.trim().is_empty() {
        return Err("nothing to do: pass a task, e.g. arh -p --orchestrate \"...\"".into());
    }
    let Prepared {
        harness: _,
        mut tools,
        executor,
        mut system,
        mut loop_config,
        generation,
        context_file,
        ledger,
        mut hooks,
    } = agent.prepare(&root, &spec)?;
    let run_id = new_id("orch");
    let run_dir = std::env::temp_dir().join(format!("arh-{run_id}"));
    std::fs::create_dir_all(&run_dir).map_err(|e| format!("create {}: {e}", run_dir.display()))?;
    let out: Arc<dyn Sink> = Arc::new(Stdout { json });
    let spawner = real_spawner(
        spec.clone(),
        profile.clone(),
        agent.clone(),
        root.clone(),
        approve,
        run_dir.clone(),
        verbose,
    );
    let board = Arc::new(Board::new(out, host, spawner, Some(ledger.clone())));
    if json {
        let reader = Arc::clone(&board);
        std::thread::Builder::new()
            .name("control".into())
            .spawn(move || read_control(reader))
            .map_err(|e| format!("spawn control reader: {e}"))?;
    }
    board.send(Outbound::Started {
        run: run_id,
        model: spec.describe(),
        workspace: root.display().to_string(),
        run_dir: run_dir.display().to_string(),
    });
    for spec in orchestrator_tool_specs() {
        tools.register(spec);
    }
    let mut executor = Gated {
        inner: executor.route(
            ORCHESTRATOR_TOOLS,
            OrchestratorTools {
                board: Arc::clone(&board),
            },
        ),
        board: Arc::clone(&board),
        cancel: board.cancel.clone(),
    };
    system.push_str("\n\n");
    system.push_str(ORCHESTRATOR_NOTE);
    // Coordination takes turns of its own; give the orchestrator room.
    loop_config.max_turns = loop_config.max_turns.max(64);
    let fallback: Box<dyn Approver> = match (approve, host) {
        (ApprovalMode::Ask, Host::Json) => Box::new(ToHost {
            board: Arc::clone(&board),
        }),
        (mode, _) => mode_approver(mode),
    };
    let mut approver = agent.policy(fallback)?;
    let mut client = spec.client_with_cancel(Some(board.cancel.clone()));
    let mut session = SessionLog::new();
    let mut next = task.clone();
    let mut turns = 0;
    let mut end = EndReason::Error;
    let mut text = String::new();
    for round in 0..=MAX_DRAIN_ROUNDS {
        let run = {
            let mut observe = |event: &Event| {
                if let Some(text) = progress_text(event, verbose) {
                    board.send(Outbound::Progress {
                        agent: "orchestrator".into(),
                        text,
                    });
                }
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
            .with_cancel(board.cancel.clone())
            .with_steering(board.inbox.clone())
            .with_observer(&mut observe)
            .with_archive(run_dir.join("orchestrator.jsonl"));
            if let Some(file) = &context_file {
                agent_loop = agent_loop.with_context_file(file.clone());
            }
            if let Some(runtime) = hooks.as_mut() {
                agent_loop = agent_loop.with_hooks(runtime);
            }
            agent_loop.resume(std::mem::take(&mut session), &next, &system)
        };
        session = run.session;
        turns = run.turns;
        end = run.end;
        text = run.final_text;
        let running = board.running();
        if end != EndReason::Completed || running.is_empty() || round == MAX_DRAIN_ROUNDS {
            break;
        }
        next = format!(
            "You finished while sub-agents are still working:\n{}\n\nCall wait to collect \
             their results (or cancel_agent the ones you no longer need), then give your final \
             answer.",
            board.roster()
        );
    }
    board.stop();
    board.join(Duration::from_secs(3));
    let _ = harness_core::save_session(&session, &run_dir.join("orchestrator.jsonl"));
    report_usage_to_parent(&session, &ledger);
    let mut report = session.usage_report();
    report.merge(board.sub_usage());
    let cost = report.cost(&profile).map(|c| c.total);
    let ok = end == EndReason::Completed;
    board.send(Outbound::Final {
        ok,
        end: end_label(end).to_string(),
        text: text.clone(),
        turns,
        usage: report.usage,
        incomplete_usage: report.incomplete,
        cost,
        run_dir: run_dir.display().to_string(),
    });
    if !json {
        println!("{text}");
        eprintln!(
            "[{} after {turns} turn(s) · logs {}]",
            end_label(end),
            run_dir.display()
        );
    }
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Capture(Mutex<Vec<Outbound>>);

    impl Sink for Capture {
        fn send(&self, message: Outbound) {
            self.0.lock().unwrap().push(message);
        }
    }

    impl Capture {
        fn lines(&self) -> Vec<Outbound> {
            self.0.lock().unwrap().clone()
        }
    }

    fn board_with(host: Host, spawn: SpawnFn) -> (Arc<Board>, Arc<Capture>) {
        let capture = Arc::new(Capture::default());
        let out: Arc<dyn Sink> = capture.clone();
        (Arc::new(Board::new(out, host, spawn, None)), capture)
    }

    fn done(text: &str) -> SubResult {
        SubResult {
            end: EndReason::Completed,
            text: text.into(),
            usage: UsageReport {
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    ..Usage::default()
                },
                incomplete: false,
            },
        }
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: new_id("t"),
            name: name.into(),
            arguments,
        }
    }

    #[test]
    fn spawned_agents_report_through_wait() {
        let (board, capture) = board_with(
            Host::Nobody,
            Arc::new(|_, name, task, _, _| {
                let mut result = done(&format!("{name} did: {task}"));
                result.usage.incomplete = true;
                result
            }),
        );
        let mut tools = OrchestratorTools {
            board: Arc::clone(&board),
        };
        let started = tools
            .execute(&call(
                "spawn_agent",
                json!({"task": "count files", "name": "counter"}),
            ))
            .unwrap();
        assert!(started.contains("`counter`"));
        let report = tools
            .execute(&call("wait", json!({"timeout_secs": 5})))
            .unwrap();
        assert!(
            report.contains("`counter` finished (completed)"),
            "{report}"
        );
        assert!(report.contains("counter did: count files"));
        // Reported once.
        let again = tools
            .execute(&call("wait", json!({"timeout_secs": 1})))
            .unwrap();
        assert!(!again.contains("counter did"), "{again}");
        assert_eq!(board.sub_usage().usage.input_tokens, 10);
        assert!(board.sub_usage().incomplete);
        let lines = capture.lines();
        assert!(matches!(&lines[0], Outbound::AgentStarted { agent, .. } if agent == "counter"));
        assert!(
            lines
                .iter()
                .any(|l| matches!(l, Outbound::AgentFinished { ok: true, .. }))
        );
        // Duplicate names are refused.
        assert!(
            tools
                .execute(&call(
                    "spawn_agent",
                    json!({"task": "x", "name": "counter"})
                ))
                .is_err()
        );
    }

    #[test]
    fn sub_agent_questions_reach_the_orchestrator_and_block_until_answered() {
        let (board, _) = board_with(
            Host::Nobody,
            Arc::new(|board, name, _, cancel, _| {
                let answer = board
                    .ask_orchestrator(name, Kind::Question, "which branch?", &cancel)
                    .unwrap_or_default();
                done(&format!("used {answer}"))
            }),
        );
        let mut tools = OrchestratorTools {
            board: Arc::clone(&board),
        };
        tools
            .execute(&call("spawn_agent", json!({"task": "ship it"})))
            .unwrap();
        let report = tools
            .execute(&call("wait", json!({"timeout_secs": 5})))
            .unwrap();
        assert!(report.contains("`agent-1` asks (q1)"), "{report}");
        assert!(report.contains("which branch?"));
        assert!(report.contains("Still running: agent-1"));
        tools
            .execute(&call(
                "answer_agent",
                json!({"question_id": "q1", "answer": "main"}),
            ))
            .unwrap();
        let report = tools
            .execute(&call("wait", json!({"timeout_secs": 5})))
            .unwrap();
        assert!(report.contains("used main"), "{report}");
        assert!(
            tools
                .execute(&call(
                    "answer_agent",
                    json!({"question_id": "q1", "answer": "x"})
                ))
                .is_err()
        );
    }

    #[test]
    fn denied_approvals_carry_the_reason_to_the_agent() {
        let (board, _) = board_with(
            Host::Nobody,
            Arc::new(|board, name, _, cancel, steering| {
                let mut approver = ToOrchestrator {
                    board: Arc::clone(board),
                    agent: name.into(),
                    cancel,
                };
                let decision = approver.approve(
                    &call("shell", json!({"command": "rm -rf build"})),
                    Permission::Ask,
                );
                done(&format!("{decision:?} / {}", steering.take().join("|")))
            }),
        );
        let mut tools = OrchestratorTools {
            board: Arc::clone(&board),
        };
        tools
            .execute(&call("spawn_agent", json!({"task": "clean"})))
            .unwrap();
        let report = tools
            .execute(&call("wait", json!({"timeout_secs": 5})))
            .unwrap();
        assert!(report.contains("needs approval (q1)"), "{report}");
        assert!(report.contains("rm -rf build"));
        tools
            .execute(&call(
                "answer_agent",
                json!({"question_id": "q1", "answer": "no: keep build, it holds the release"}),
            ))
            .unwrap();
        let report = tools
            .execute(&call("wait", json!({"timeout_secs": 5})))
            .unwrap();
        assert!(report.contains("Rejected"), "{report}");
        assert!(report.contains("keep build"));
    }

    #[test]
    fn questions_asked_while_the_orchestrator_is_busy_arrive_by_steering() {
        let (board, _) = board_with(
            Host::Nobody,
            Arc::new(|board, name, _, cancel, _| {
                let answer = board.ask_orchestrator(name, Kind::Question, "ok?", &cancel);
                done(&format!("{answer:?}"))
            }),
        );
        board.spawn_agent(Some("a"), "task").unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while board.inbox.is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let delivered = board.inbox.take();
        assert_eq!(delivered.len(), 1);
        assert!(delivered[0].contains("`a` asks (q1)"));
        // Already delivered, so wait does not repeat it.
        let report = board.wait(&[], Duration::from_millis(300));
        assert!(!report.contains("asks"), "{report}");
        board.answer("q1", "yes").unwrap();
        board.join(Duration::from_secs(5));
    }

    #[test]
    fn host_questions_round_trip_over_the_control_protocol() {
        let (board, capture) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        let asker = Arc::clone(&board);
        let handle = std::thread::spawn(move || {
            let mut tools = OrchestratorTools { board: asker };
            tools
                .execute(&call(
                    "ask_main",
                    json!({"question": "Send the email to Sam?", "options": ["send", "hold"], "default": "hold"}),
                ))
                .unwrap()
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let id = loop {
            if let Some(Outbound::Question {
                id,
                options,
                default,
                ..
            }) = capture.lines().last().cloned()
            {
                assert_eq!(options, ["send", "hold"]);
                assert_eq!(default.as_deref(), Some("hold"));
                break id;
            }
            assert!(Instant::now() < deadline, "no question was sent");
            std::thread::sleep(Duration::from_millis(10));
        };
        let line: Inbound =
            serde_json::from_str(&format!(r#"{{"type":"answer","id":"{id}","text":"send"}}"#))
                .unwrap();
        board.handle(line).unwrap();
        assert_eq!(handle.join().unwrap(), "The main agent answered: send");
        assert!(
            board
                .handle(Inbound::Answer {
                    id,
                    text: "x".into()
                })
                .is_err()
        );
    }

    #[test]
    fn the_desktop_is_requested_from_the_host() {
        let (board, capture) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        let asker = Arc::clone(&board);
        let handle = std::thread::spawn(move || {
            OrchestratorTools { board: asker }
                .execute(&call(
                    "use_desktop",
                    json!({"reason": "the site blocks headless browsers"}),
                ))
                .unwrap()
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let id = loop {
            if let Some(Outbound::Question { id, kind, text, .. }) = capture.lines().last().cloned()
            {
                assert_eq!(kind, Kind::Desktop);
                assert!(text.contains("blocks headless"));
                break id;
            }
            assert!(Instant::now() < deadline, "no desktop request was sent");
            std::thread::sleep(Duration::from_millis(10));
        };
        board
            .handle(Inbound::Answer {
                id,
                text: "The desktop is on: DISPLAY=:0".into(),
            })
            .unwrap();
        assert_eq!(handle.join().unwrap(), "The desktop is on: DISPLAY=:0");
        // Without anyone to start it, the run carries on headless.
        let (board, _) = board_with(Host::Nobody, Arc::new(|_, _, _, _, _| done("")));
        let answer = OrchestratorTools { board }
            .execute(&call("use_desktop", json!({"reason": "x"})))
            .unwrap();
        assert!(answer.starts_with("No desktop is available"));
    }

    struct Counter(Arc<Mutex<Vec<String>>>);

    impl ToolExecutor for Counter {
        fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
            self.0.lock().unwrap().push(call.name.clone());
            Ok("ran".into())
        }
    }

    #[test]
    fn actions_wait_while_the_person_holds_the_computer() {
        let (board, _) = board_with(
            Host::Json,
            Arc::new(|_, _, _, cancel, _| {
                while !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                done("")
            }),
        );
        board.spawn_agent(Some("helper"), "browse").unwrap();
        let ran = Arc::new(Mutex::new(Vec::new()));
        let gated = |board: &Arc<Board>| Gated {
            inner: Counter(Arc::clone(&ran)),
            board: Arc::clone(board),
            cancel: CancelToken::new(),
        };
        board.handle(Inbound::Pause).unwrap();
        assert!(board.is_held());
        let mut shell = gated(&board);
        let handle =
            std::thread::spawn(move || shell.execute(&call("shell", json!({"command": "ls"}))));
        // Coordination still runs while the person holds it.
        gated(&board)
            .execute(&call("message_agent", json!({})))
            .unwrap();
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(
            *ran.lock().unwrap(),
            ["message_agent"],
            "the shell call waited"
        );
        let held_note = board.inbox.take();
        assert!(held_note[0].contains("took control"));
        board
            .handle(serde_json::from_str(r#"{"type":"resume","note":"signed in"}"#).unwrap())
            .unwrap();
        assert_eq!(handle.join().unwrap().unwrap(), "ran");
        assert_eq!(*ran.lock().unwrap(), ["message_agent", "shell"]);
        assert!(board.inbox.take()[0].contains("handed the computer back and said: signed in"));
        board.stop();
        board.join(Duration::from_secs(5));
    }

    #[test]
    fn a_held_computer_does_not_trap_a_cancelled_run() {
        let (board, _) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        board.hold(true, None);
        let cancel = CancelToken::new();
        let mut gated = Gated {
            inner: Counter(Arc::new(Mutex::new(Vec::new()))),
            board: Arc::clone(&board),
            cancel: cancel.clone(),
        };
        cancel.cancel();
        assert!(gated.execute(&call("shell", json!({}))).is_err());
    }

    #[test]
    fn agents_hand_the_screen_to_the_person_through_the_host() {
        let (board, capture) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        let asker = Arc::clone(&board);
        let handle = std::thread::spawn(move || {
            TakeoverTool {
                board: asker,
                cancel: None,
            }
            .execute(&call(
                "request_takeover",
                json!({"reason": "solve the CAPTCHA on the login page"}),
            ))
            .unwrap()
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let id = loop {
            if let Some(Outbound::Question { id, kind, text, .. }) = capture.lines().last().cloned()
            {
                assert_eq!(kind, Kind::Takeover);
                assert!(text.contains("CAPTCHA"));
                break id;
            }
            assert!(Instant::now() < deadline, "no takeover request was sent");
            std::thread::sleep(Duration::from_millis(10));
        };
        board
            .handle(Inbound::Answer {
                id,
                text: "done, I'm signed in".into(),
            })
            .unwrap();
        assert!(
            handle
                .join()
                .unwrap()
                .starts_with("The person handed the computer back: done")
        );
    }

    #[test]
    fn a_hold_ends_when_the_host_goes_away() {
        let (board, _) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        board.handle(Inbound::Pause).unwrap();
        assert!(board.is_held());
        board.host_gone();
        assert!(!board.is_held());
        assert!(board.wait_unheld(&CancelToken::new()));
    }

    #[test]
    fn stopping_an_agent_withdraws_its_takeover_request() {
        let (board, _) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        let cancel = CancelToken::new();
        let mut tool = TakeoverTool {
            board: Arc::clone(&board),
            cancel: Some(cancel.clone()),
        };
        let handle = std::thread::spawn(move || {
            tool.execute(&call("request_takeover", json!({"reason": "CAPTCHA"})))
                .unwrap()
        });
        std::thread::sleep(Duration::from_millis(100));
        cancel.cancel();
        assert!(handle.join().unwrap().starts_with("Nobody could take over"));
    }

    #[test]
    fn the_persons_apps_are_reached_through_the_host() {
        let (board, capture) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        let asker = Arc::clone(&board);
        let handle = std::thread::spawn(move || {
            OrchestratorTools { board: asker }
                .execute(&call(
                    "use_apps",
                    json!({"request": "my next two flights from my email"}),
                ))
                .unwrap()
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let id = loop {
            if let Some(Outbound::Question { id, kind, text, .. }) = capture.lines().last().cloned()
            {
                assert_eq!(kind, Kind::Apps);
                assert!(text.contains("flights"));
                break id;
            }
            assert!(Instant::now() < deadline, "no apps request was sent");
            std::thread::sleep(Duration::from_millis(10));
        };
        board
            .handle(Inbound::Answer {
                id,
                text: "BOM-LIS 14 Mar, LIS-BOM 28 Mar".into(),
            })
            .unwrap();
        assert_eq!(handle.join().unwrap(), "BOM-LIS 14 Mar, LIS-BOM 28 Mar");
        let line = serde_json::to_value(Outbound::Question {
            id: "h1".into(),
            kind: Kind::Apps,
            text: "t".into(),
            options: vec![],
            default: None,
        })
        .unwrap();
        assert_eq!(line["kind"], "apps");
    }

    #[test]
    fn secrets_come_from_the_host_as_a_file_never_as_text() {
        let (board, capture) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        let asker = Arc::clone(&board);
        let handle = std::thread::spawn(move || {
            OrchestratorTools { board: asker }
                .execute(&call(
                    "use_secret",
                    json!({"name": "GitHub token", "reason": "push the fix"}),
                ))
                .unwrap()
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let id = loop {
            if let Some(Outbound::Question { id, kind, text, .. }) = capture.lines().last().cloned()
            {
                assert_eq!(kind, Kind::Secret);
                assert_eq!(text, "GitHub token\npush the fix");
                break id;
            }
            assert!(Instant::now() < deadline, "no secret request was sent");
            std::thread::sleep(Duration::from_millis(10));
        };
        board
            .handle(Inbound::Answer {
                id,
                text: "It's in /tmp/s/github-token.".into(),
            })
            .unwrap();
        assert_eq!(handle.join().unwrap(), "It's in /tmp/s/github-token.");
        let line = serde_json::to_value(Outbound::Question {
            id: "h1".into(),
            kind: Kind::Secret,
            text: "t".into(),
            options: vec![],
            default: None,
        })
        .unwrap();
        assert_eq!(line["kind"], "secret");
        // With nobody to ask, the run hears there's no vault, and is told not to ask in text.
        let (alone, _) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        alone.host_gone();
        let said = OrchestratorTools { board: alone }
            .execute(&call(
                "use_secret",
                json!({"name": "GitHub token", "reason": "x"}),
            ))
            .unwrap();
        assert!(said.contains("No vault") && said.contains("Don't ask for it in text"));
    }

    #[test]
    fn without_a_host_the_orchestrator_decides_alone() {
        let (board, _) = board_with(Host::Json, Arc::new(|_, _, _, _, _| done("")));
        board.host_gone();
        let mut tools = OrchestratorTools { board };
        let answer = tools
            .execute(&call("ask_main", json!({"question": "?"})))
            .unwrap();
        assert!(answer.starts_with("Nobody above you is available"));
        assert_eq!(
            ToHost {
                board: Arc::clone(&tools.board)
            }
            .approve(
                &call("shell", json!({"command": "git push"})),
                Permission::Ask
            ),
            ApprovalDecision::Rejected
        );
    }

    #[test]
    fn host_messages_wake_wait_and_cancel_stops_everyone() {
        let (board, _) = board_with(
            Host::Json,
            Arc::new(|_, _, _, cancel, _| {
                while !cancel.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                SubResult {
                    end: EndReason::Interrupted,
                    text: String::new(),
                    usage: UsageReport::default(),
                }
            }),
        );
        board.spawn_agent(None, "long job").unwrap();
        let waker = Arc::clone(&board);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            waker
                .handle(Inbound::Message {
                    text: "also update the changelog".into(),
                })
                .unwrap();
        });
        let report = board.wait(&[], Duration::from_secs(5));
        assert!(report.contains("[message from the main agent] also update the changelog"));
        assert!(board.inbox.is_empty(), "delivered once, by wait");
        board.handle(Inbound::Cancel).unwrap();
        board.join(Duration::from_secs(5));
        assert!(board.running().is_empty());
    }

    #[test]
    fn approval_answers_are_read_generously() {
        for yes in ["approve", "Yes.", "ok, go ahead", "y"] {
            assert!(is_yes(yes), "{yes}");
        }
        for no in ["deny", "no: too risky", "", "not yet"] {
            assert!(!is_yes(no), "{no}");
        }
    }

    #[test]
    fn protocol_lines_have_stable_tags() {
        let line = serde_json::to_value(Outbound::Question {
            id: "h1".into(),
            kind: Kind::Approval,
            text: "t".into(),
            options: vec![],
            default: Some("skip it".into()),
        })
        .unwrap();
        assert_eq!(line["type"], "question");
        assert_eq!(line["kind"], "approval");
        assert_eq!(line["default"], "skip it");
        let parsed: Inbound = serde_json::from_str(r#"{"type":"cancel"}"#).unwrap();
        assert_eq!(parsed, Inbound::Cancel);
    }
}
