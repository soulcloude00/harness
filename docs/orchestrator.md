# `arh -p --orchestrate`: the orchestrator

One orchestrator agent runs a task end to end. It plans, spawns sub-agents that work in parallel, answers their
questions and approval requests, and escalates to whoever started it (the *host*: a chat assistant such as Sense, or the
person at the terminal) only when it cannot decide. Code: `crates/harness-cli/src/orchestrate.rs`.

```
sub-agent ──ask_orchestrator / approval──▶ orchestrator ──ask_main / approval──▶ host ──▶ human
                         request_takeover ─────────────────────────────────────▶ host (a person must act on screen)
```

## Running it

```sh
arh -p --orchestrate "compare these three CSVs and write a summary"          # in a terminal: you are the host
arh -p --orchestrate --json --approve auto "…"  < control  > events         # a program is the host
arh -p --orchestrate --json --endpoint demo "survey this folder, ask first"  # offline demo (spawns one helper)
```

With `--json`, stdout is the event stream and stdin is the control channel (below). Without it, progress goes to stderr,
the answer to stdout, and questions are asked on the terminal (or, without a terminal, decided by the orchestrator).
Endpoint, model, harness and sandbox flags are the usual `arh` ones; every sub-agent uses the same.

## The orchestrator's tools

| Tool | |
|---|---|
| `spawn_agent {task, name?}` | Start a sub-agent with its own tools in this workspace; returns its name at once |
| `wait {agents?, timeout_secs?}` | Block until a sub-agent finishes, one asks something, or the host messages; reports it (and what is still running) |
| `answer_agent {question_id, answer}` | Answer a sub-agent's question, or an approval (`approve`, or a refusal with the reason, which the agent is told) |
| `message_agent {agent, text}` / `cancel_agent {agent}` | Redirect or stop a sub-agent |
| `ask_main {question, options?, default?}` | Ask the host. `default`: what happens if nobody answers in time (the host decides when) |
| `use_desktop {reason}` | Ask the host to turn this computer's screen on; the answer says how to reach it (e.g. `DISPLAY=:0`) |
| `request_takeover {reason}` | A person must do a step on screen (CAPTCHA, sign-in, code, payment); blocks until they hand back |
| `use_secret {name, reason}` | A password, API key or token from the person's vault, without it entering the conversation: the host answers with the path of a file holding it (or asks the person securely if nothing is saved). Never printed or put in a message |
| `use_apps {request}` | Something from the person's own apps and data (mail, calendar, notes, memory), which only the host can reach; returns the facts. Sends and changes wait for the person's confirmation on the host's side |

Sub-agents get the normal toolkit plus `ask_orchestrator {question}` and `request_takeover {reason}`. Their tool calls
that need approval go to the orchestrator; the orchestrator's go to the host (`--approve ask`), or are decided by the
mode (`auto`: everything but the built-in deny list; `never`).

## Protocol (`--json`)

Out (stdout, one object per line, `type` is the tag):

| | |
|---|---|
| `started {run, model, workspace, run_dir}` | first line |
| `agent_started {agent, task}` · `agent_finished {agent, ok, end, text}` | sub-agents |
| `progress {agent, text}` | a tool call or error (with `-v`, replies too), for a live view |
| `agent_question {id, agent, kind, text}` | a sub-agent asked the orchestrator (informational) |
| `question {id, kind, text, options, default?}` | **the host must answer** (`kind`: `question`, `approval`, `desktop`, `takeover`, `apps`, `secret`; for `secret`, `text` is the name, a newline, then why) |
| `final {ok, end, text, turns, usage, cost, run_dir}` | last line; `text` is the orchestrator's report |

In (stdin):

| | |
|---|---|
| `{"type":"answer","id":"h1","text":"…"}` | answers a `question` |
| `{"type":"message","text":"…"}` | reaches the orchestrator at its next step |
| `{"type":"pause"}` / `{"type":"resume","note":"…"}` | a person took / handed back the computer: actions (not thinking, waiting or coordinating) wait in between; everyone is told, and told to look again after |
| `{"type":"cancel"}` | stop everything |

When stdin closes, open and later questions get "nobody is available" (the orchestrator decides; approvals are denied),
and a hold in progress ends.

## Behaviour worth knowing

- A question that arrives while the orchestrator is busy is delivered at its next step (steering), or by `wait`, once.
- If the orchestrator finishes while sub-agents still run, it is sent back (twice at most) to collect or cancel them.
- Sub-agents' usage is added to the orchestrator's meter and to `final.usage`.
- Sessions are saved in `run_dir` (`orchestrator.jsonl`, `<agent>.jsonl`).
- `--endpoint demo` with the orchestrator tools spawns one helper and waits; with "ask first" in the task it calls
  `ask_main` first: handy to test a host without a model or key.

## Building for VMs

Hosts that run jobs on Linux machines need a static build:

```sh
cargo zigbuild --release -p harness-cli --target x86_64-unknown-linux-musl   # target/x86_64-unknown-linux-musl/release/arh
```

arh calls models through `curl`, so the binary needs nothing else on the machine.

## Tests

`cargo test -p harness-cli orchestrate`: waiting and reporting, question routing and blocking, approvals and refusal
reasons, steering vs `wait`, host questions over the protocol, defaults, no-host behaviour, desktop and takeover
requests, holds (actions wait, coordination doesn't, cancellation isn't trapped, a lost host ends a hold), and stable
protocol tags.
