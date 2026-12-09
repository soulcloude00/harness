//! `arh evolve`: Meta-Harness-style search over harness configs (arXiv 2603.28052).
//!
//! Each candidate is a [`HarnessConfig`] in its own directory with the evaluator's scores and
//! the raw session traces of every run. A proposer agent (this harness, read-only over the
//! store, allowed to write only `proposals/*.json`) studies them and proposes new configs. Each
//! proposal passes an interface check before a sandboxed evaluation on the search split. The
//! result is a Pareto frontier over success and tokens, then a single held-out test pass.
//!
//! Store layout (what the proposer reads):
//! ```text
//! README.md                 how to read this store
//! suite.jsonl               the tasks (immutable)
//! frontier.md               ranked candidates, frontier marked ★
//! candidates/<id>/config.json
//! candidates/<id>/scores-search.json
//! candidates/<id>/traces/<task>-<run>.jsonl   full session event logs
//! candidates/<id>/checks/<task>-<run>.log     check command output
//! proposals/                the only place the proposer may write
//! ```

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use clap::Args;
use harness_core::{
    Agent, ApprovalDecision, Approver, CandidateScore, EndpointSpec, HarnessConfig, ModelProfile,
    Permission, ProcessSandbox, RunRecord, Sandbox, SandboxPolicy, SandboxRequest, SuiteTask,
    ToolCall, frontier_markdown, load_suite, pareto_front, safe_env,
};

use crate::agent_cli::{AgentArgs, EndpointArgs, Prepared, end_label};

#[derive(Clone, Debug, Args)]
pub struct EvolveArgs {
    /// Directory holding the search state (created if missing).
    #[arg(long)]
    pub store: PathBuf,
    /// Task suite (JSONL). Required the first time; copied into the store.
    #[arg(long)]
    pub suite: Option<PathBuf>,
    /// Proposer iterations.
    #[arg(long, default_value_t = 3)]
    pub iterations: usize,
    /// New candidates requested per iteration.
    #[arg(long, default_value_t = 2)]
    pub candidates: usize,
    /// Runs per task (k for pass^k).
    #[arg(long, default_value_t = 1)]
    pub runs: usize,
    /// Parallel task runs.
    #[arg(long, default_value_t = 4)]
    pub jobs: usize,
    /// Seed configs: presets or JSON files (default: guided and freehand).
    #[arg(long = "seed")]
    pub seeds: Vec<String>,
    /// Print the current frontier and exit.
    #[arg(long)]
    pub show: bool,
    /// The harness in use now (preset or folder). If a different candidate wins, both are run
    /// again before adoption so a lucky draw cannot replace it.
    #[arg(long)]
    pub incumbent: Option<String>,
    /// Write progress as JSON lines on stdout (what `/improve` follows). Always appended to
    /// `events.jsonl` in the store as well.
    #[arg(long)]
    pub events: bool,
}

/// The search's progress as structured events: appended to `<store>/events.jsonl` (the record of
/// what every search tried and why) and, with `--events`, streamed on stdout.
#[derive(Clone)]
pub struct Events {
    file: Arc<Mutex<Option<std::fs::File>>>,
    stdout: bool,
}

impl Events {
    fn open(store: &Path, stdout: bool) -> Self {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(store.join("events.jsonl"))
            .ok();
        Self {
            file: Arc::new(Mutex::new(file)),
            stdout,
        }
    }

    fn emit(&self, kind: &str, mut fields: serde_json::Value) {
        use std::io::Write;
        if let Some(map) = fields.as_object_mut() {
            map.insert("type".into(), kind.into());
            map.insert("at".into(), harness_core::unix_now().into());
        }
        let line = fields.to_string();
        if let Ok(mut file) = self.file.lock()
            && let Some(file) = file.as_mut()
        {
            let _ = writeln!(file, "{line}");
        }
        if self.stdout {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
    }
}

/// One scored candidate as an event: rates, tokens, and a ✓/✗ string per task.
fn score_event(id: &str, name: &str, score: &CandidateScore) -> serde_json::Value {
    let mut tasks: BTreeMap<String, String> = BTreeMap::new();
    for run in &score.runs {
        tasks
            .entry(run.task.clone())
            .or_default()
            .push(if run.passed { '✓' } else { '✗' });
    }
    serde_json::json!({
        "id": id,
        "name": name,
        "split": score.split,
        "pass_rate": score.pass_rate(),
        "pass_k": score.pass_pow_k(),
        "attempts": score.attempts(),
        "tokens": score.tokens(),
        "tokens_per_success": score.tokens_per_success(),
        "tasks": tasks,
    })
}

pub fn evolve(endpoint: &EndpointArgs, base: &AgentArgs, args: &EvolveArgs) -> Result<(), String> {
    std::fs::create_dir_all(&args.store).map_err(|e| format!("create store: {e}"))?;
    let store = args
        .store
        .canonicalize()
        .map_err(|e| format!("store {}: {e}", args.store.display()))?;
    if args.show {
        print!("{}", refresh_frontier(&store)?);
        return Ok(());
    }
    let _lock = StoreLock::acquire(&store)?;
    let suite_path = store.join("suite.jsonl");
    if let Some(suite) = &args.suite {
        std::fs::copy(suite, &suite_path).map_err(|e| format!("copy suite: {e}"))?;
    }
    if !suite_path.exists() {
        return Err("no suite yet; pass --suite tasks.jsonl".into());
    }
    let tasks = load_suite(&suite_path)?;
    let search: Vec<SuiteTask> = tasks
        .iter()
        .filter(|t| t.split == "search")
        .cloned()
        .collect();
    let test: Vec<SuiteTask> = tasks
        .iter()
        .filter(|t| t.split == "test")
        .cloned()
        .collect();
    if search.is_empty() {
        return Err("the suite has no `search` tasks".into());
    }
    std::fs::write(store.join("README.md"), STORE_README).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(store.join("proposals")).map_err(|e| e.to_string())?;

    let spec = endpoint.spec()?;
    let profile = endpoint.profile(&spec)?;
    let events = Events::open(&store, args.events);
    let ctx = EvalContext {
        store: store.clone(),
        spec: spec.clone(),
        profile: profile.clone(),
        base: base.clone(),
        runs: args.runs.max(1),
        jobs: args.jobs.max(1),
        events: events.clone(),
    };
    // Every change is described against the harness in use now (or guided, the default).
    let reference = match &args.incumbent {
        Some(incumbent) => HarnessConfig::load(incumbent)?,
        None => HarnessConfig::guided(),
    };
    let reference_name = reference.name.clone();
    let describe = |config: &HarnessConfig| -> Vec<String> { config.changes_from(&reference) };
    events.emit(
        "start",
        serde_json::json!({
            "model": spec.describe(),
            "search_tasks": search.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
            "test_tasks": test.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
            "runs": ctx.runs,
            "iterations": args.iterations,
            "candidates": args.candidates,
            "reference": reference_name,
        }),
    );
    // Suppress the human-readable tables on stdout when it carries events.
    let show = |text: String| {
        if !args.events {
            print!("{text}");
        }
    };
    eprintln!(
        "evolve: {} · {} search / {} test task(s) · {} run(s) each · store {}",
        spec.describe(),
        search.len(),
        test.len(),
        ctx.runs,
        store.display()
    );

    // Seeds.
    if existing_candidates(&store).is_empty() {
        let seeds = if args.seeds.is_empty() {
            vec!["guided".to_string(), "freehand".to_string()]
        } else {
            args.seeds.clone()
        };
        events.emit(
            "phase",
            serde_json::json!({"phase": "seeds", "detail": format!("scoring {} starting harness(es)", seeds.len())}),
        );
        for seed in seeds {
            let config = HarnessConfig::load(&seed)?;
            let id = add_candidate(&store, &config, harness_folder(&seed).as_deref())?;
            eprintln!("seed {id} ({}) …", config.name);
            events.emit(
                "candidate",
                serde_json::json!({
                    "id": id, "name": config.name, "origin": "seed",
                    "notes": config.notes, "changes": describe(&config),
                    "plugins": plugin_summary(&config),
                }),
            );
            let score = ctx.evaluate(&id, &search, "search")?;
            report(&id, &score);
            events.emit("scored", score_event(&id, &config.name, &score));
        }
    }
    show(refresh_frontier(&store)?);

    for iteration in 1..=args.iterations {
        eprintln!(
            "\n── iteration {iteration}: proposing {} config(s)",
            args.candidates
        );
        events.emit(
            "phase",
            serde_json::json!({
                "phase": "propose", "round": iteration, "rounds": args.iterations,
                "detail": format!("the proposer is reading every candidate's traces and writing {} new harness(es)", args.candidates),
            }),
        );
        let before = proposal_files(&store);
        if let Err(error) = ctx.propose(args.candidates) {
            eprintln!("proposer failed: {error}");
            events.emit(
                "proposer",
                serde_json::json!({"round": iteration, "error": error}),
            );
            continue;
        }
        let fresh: Vec<PathBuf> = proposal_files(&store)
            .into_iter()
            .filter(|path| !before.contains(path))
            .collect();
        if fresh.is_empty() {
            eprintln!("the proposer wrote no proposals this iteration");
            events.emit("no_proposals", serde_json::json!({"round": iteration}));
        }
        for path in fresh {
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            // Interface check before spending an evaluation: config, scripts, smoke tests.
            let config = match check_proposal(&path) {
                Ok(config) => config,
                Err(error) => {
                    eprintln!("rejected {name}: {error}");
                    events.emit(
                        "rejected",
                        serde_json::json!({"name": name, "reason": error}),
                    );
                    let _ = std::fs::write(
                        store.join("proposals").join(format!("{name}.rejected.txt")),
                        error,
                    );
                    continue;
                }
            };
            let folder = path.is_dir().then(|| path.clone());
            if let Some(existing) = duplicate_of(&store, &config) {
                eprintln!("rejected {name}: identical to {existing}");
                events.emit(
                    "rejected",
                    serde_json::json!({"name": name, "reason": format!("identical to {existing}")}),
                );
                let _ = std::fs::write(
                    store.join("proposals").join(format!("{name}.rejected.txt")),
                    format!("identical to candidate {existing}; propose a real change"),
                );
                continue;
            }
            let id = add_candidate(&store, &config, folder.as_deref())?;
            eprintln!(
                "candidate {id} from {name} ({}{}) …",
                config.name,
                plugin_summary(&config)
            );
            events.emit(
                "candidate",
                serde_json::json!({
                    "id": id, "name": config.name, "origin": "proposal", "round": iteration,
                    "notes": config.notes, "changes": describe(&config),
                    "plugins": plugin_summary(&config),
                }),
            );
            let score = ctx.evaluate(&id, &search, "search")?;
            report(&id, &score);
            events.emit("scored", score_event(&id, &config.name, &score));
        }
        show(refresh_frontier(&store)?);
    }

    // Confirmation: a challenger must win again on fresh runs before it can replace the
    // incumbent. Identical configs differ by ~30% in tokens between draws on small suites.
    if let Some(incumbent) = &args.incumbent {
        let infos = candidates(&store);
        let current = HarnessConfig::load(incumbent)?;
        let incumbent_id = infos
            .iter()
            .find(|info| same_harness(&info.config, &current))
            .map(|info| info.id.clone());
        if let (Some(incumbent_id), Some(winner)) = (incumbent_id, best_candidate(&infos))
            && winner != incumbent_id
        {
            eprintln!("\n── confirming {winner} against the current harness {incumbent_id}");
            events.emit(
                "phase",
                serde_json::json!({
                    "phase": "confirm",
                    "detail": format!("{winner} looks better than your harness ({incumbent_id}); re-running both on fresh attempts so a lucky draw can't win"),
                }),
            );
            for id in [&incumbent_id, &winner] {
                let score = ctx.evaluate(id, &search, "confirm")?;
                report(id, &score);
                let name = infos
                    .iter()
                    .find(|info| &info.id == id)
                    .map(|info| info.config.name.clone())
                    .unwrap_or_default();
                events.emit("scored", score_event(id, &name, &score));
            }
        }
    }

    // Held-out test split, frontier only.
    if !test.is_empty() {
        let scores = load_scores(&store, "search");
        let front = pareto_front(&scores);
        eprintln!(
            "\n── held-out test split: {} frontier candidate(s)",
            front.len()
        );
        events.emit(
            "phase",
            serde_json::json!({
                "phase": "test",
                "detail": format!("checking {} best candidate(s) on held-out tasks the search never saw", front.len()),
            }),
        );
        let mut test_scores = Vec::new();
        let names = candidate_notes(&store);
        for id in front {
            let score = ctx.evaluate(&id, &test, "test")?;
            report(&id, &score);
            let name = candidates(&store)
                .into_iter()
                .find(|info| info.id == id)
                .map(|info| info.config.name)
                .unwrap_or_default();
            events.emit("scored", score_event(&id, &name, &score));
            test_scores.push(score);
        }
        let table = frontier_markdown(&test_scores, &names);
        std::fs::write(store.join("test.md"), &table).map_err(|e| e.to_string())?;
        show(format!("\nTest split (held out):\n{table}\n"));
    }
    events.emit("finished", serde_json::json!({}));
    Ok(())
}

fn report(id: &str, score: &CandidateScore) {
    eprintln!(
        "  {id}: {:.0}% pass ({} runs) · pass^k {:.0}% · {} tokens",
        score.pass_rate() * 100.0,
        score.attempts(),
        score.pass_pow_k() * 100.0,
        score.tokens()
    );
}

struct EvalContext {
    store: PathBuf,
    spec: EndpointSpec,
    profile: ModelProfile,
    base: AgentArgs,
    runs: usize,
    jobs: usize,
    events: Events,
}

impl EvalContext {
    /// Run every (task, run) pair in sandboxed scratch workspaces and record evaluator scores.
    fn evaluate(
        &self,
        id: &str,
        tasks: &[SuiteTask],
        split: &str,
    ) -> Result<CandidateScore, String> {
        let dir = self.store.join("candidates").join(id);
        let config_path = dir.clone();
        self.events.emit(
            "evaluate",
            serde_json::json!({"id": id, "split": split, "total": tasks.len() * self.runs}),
        );
        std::fs::create_dir_all(dir.join("traces")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(dir.join("checks")).map_err(|e| e.to_string())?;
        let queue: Arc<Mutex<VecDeque<(SuiteTask, usize)>>> = Arc::new(Mutex::new(
            tasks
                .iter()
                .flat_map(|task| (0..self.runs).map(move |run| (task.clone(), run)))
                .collect(),
        ));
        let results: Arc<Mutex<Vec<RunRecord>>> = Arc::new(Mutex::new(Vec::new()));
        std::thread::scope(|scope| {
            for _ in 0..self.jobs {
                let queue = Arc::clone(&queue);
                let results = Arc::clone(&results);
                let config_path = config_path.clone();
                let dir = dir.clone();
                scope.spawn(move || {
                    loop {
                        let next = queue.lock().ok().and_then(|mut q| q.pop_front());
                        let Some((task, run)) = next else { break };
                        let record = self.run_one(id, &dir, &config_path, &task, run);
                        if let Ok(mut all) = results.lock() {
                            all.push(record);
                        }
                    }
                });
            }
        });
        let mut runs = Arc::try_unwrap(results)
            .map_err(|_| "evaluation threads still running")?
            .into_inner()
            .map_err(|_| "evaluation results poisoned")?;
        runs.sort_by(|a, b| a.task.cmp(&b.task).then(a.run.cmp(&b.run)));
        let score = CandidateScore {
            candidate: id.to_string(),
            split: split.to_string(),
            runs,
        };
        let json = serde_json::to_string_pretty(&score).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(format!("scores-{split}.json")), json)
            .map_err(|e| e.to_string())?;
        // Scratch workspaces are large and never read again; traces and checks are kept.
        let _ = std::fs::remove_dir_all(self.store.join("work").join(id));
        Ok(score)
    }

    fn run_one(
        &self,
        id: &str,
        dir: &Path,
        config: &Path,
        task: &SuiteTask,
        run: usize,
    ) -> RunRecord {
        let started = Instant::now();
        let label = format!("{}-{run}", task.id);
        let trace = format!("traces/{label}.jsonl");
        let mut record = RunRecord {
            task: task.id.clone(),
            run,
            passed: false,
            end: "error".into(),
            turns: 0,
            tokens: 0,
            cost: None,
            seconds: 0.0,
            trace: trace.clone(),
        };
        let outcome = (|| -> Result<(), String> {
            let workspace = self.store.join("work").join(id).join(&label);
            let _ = std::fs::remove_dir_all(&workspace);
            std::fs::create_dir_all(&workspace).map_err(|e| e.to_string())?;
            for (path, content) in &task.files {
                let file = workspace.join(path);
                if let Some(parent) = file.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                std::fs::write(&file, content).map_err(|e| e.to_string())?;
            }
            let workspace = workspace.canonicalize().map_err(|e| e.to_string())?;
            let mut agent_args = self.base.clone();
            agent_args.harness = Some(config.display().to_string());
            agent_args.workspace = Some(workspace.clone());
            let Prepared {
                tools,
                mut executor,
                system,
                loop_config,
                generation,
                context_file,
                ledger,
                mut hooks,
                ..
            } = agent_args.prepare(&workspace, &self.spec)?;
            // Evaluation runs unattended inside the sandbox; destructive commands stay denied.
            let mut approver = agent_args.policy(harness_core::AutoApprove)?;
            let mut client = self.spec.client();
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
                .with_usage_ledger(ledger.clone());
                if let Some(file) = context_file {
                    agent = agent.with_context_file(file);
                }
                if let Some(runtime) = hooks.as_mut() {
                    agent = agent.with_hooks(runtime);
                }
                agent.run(&task.prompt, &system)
            };
            run.session
                .save(&dir.join(&trace))
                .map_err(|e| format!("save trace: {e}"))?;
            let mut usage = run.usage;
            let children = harness_core::read_usage_ledger(&ledger);
            usage.input_tokens += children.input_tokens;
            usage.cache_read_tokens += children.cache_read_tokens;
            usage.output_tokens += children.output_tokens;
            record.end = end_label(run.end).to_string();
            record.turns = run.turns;
            record.tokens = usage.total();
            record.cost = self.profile.cost(&usage).map(|cost| cost.total);
            // The immutable check decides success, not the agent's own claim.
            let check = ProcessSandbox.run(&SandboxRequest {
                command: task.check.clone(),
                cwd: workspace,
                policy: SandboxPolicy {
                    // No bytecode, so a fast same-size edit can never be judged by a stale .pyc.
                    env: {
                        let mut env = safe_env();
                        env.insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
                        env
                    },
                    timeout: std::time::Duration::from_secs(120),
                    ..SandboxPolicy::default()
                },
            })?;
            record.passed = check.success;
            let log = format!(
                "$ {}\nexit: {:?}\n{}\n{}",
                task.check, check.exit_code, check.stdout, check.stderr
            );
            let _ = std::fs::write(dir.join("checks").join(format!("{label}.log")), log);
            Ok(())
        })();
        if let Err(error) = outcome {
            record.end = format!("error: {error}");
        }
        record.seconds = started.elapsed().as_secs_f64();
        self.events.emit(
            "run",
            serde_json::json!({
                "id": id, "task": record.task, "run": run, "passed": record.passed,
                "end": record.end, "turns": record.turns, "tokens": record.tokens,
                "seconds": record.seconds,
            }),
        );
        eprintln!(
            "    {} {label} · {} · {} turn(s) · {} tokens",
            if record.passed { "✓" } else { "✗" },
            record.end,
            record.turns,
            record.tokens
        );
        record
    }

    /// Run the proposer agent over the store. It reads everything and may write only under
    /// `proposals/`; on macOS it also gets a shell whose writes the OS confines to `proposals/`,
    /// so it can test the scripts it writes.
    fn propose(&self, count: usize) -> Result<(), String> {
        let mut agent_args = self.base.clone();
        agent_args.harness = Some("guided".into());
        agent_args.workspace = Some(self.store.clone());
        agent_args.max_turns = Some(80);
        agent_args.sandbox = "off".into();
        let mut prepared = agent_args.prepare(&self.store, &self.spec)?;
        // The proposer sees its own turn count and spend, so it can budget its work.
        prepared.loop_config.meter = true;
        let allowed = ["read_file", "list_dir", "glob", "grep", "write_file"];
        prepared.tools = prepared
            .tools
            .filtered(|spec| allowed.contains(&spec.name.as_str()));
        let proposals = self.store.join("proposals");
        let shell = proposer_shell(&proposals);
        let has_shell = shell.is_some();
        let mut executor: Box<dyn harness_core::ToolExecutor> = match shell {
            Some(shell) => {
                prepared.tools.register(harness_core::shell_tool_spec());
                Box::new(
                    harness_core::ToolRouter::new()
                        .route(allowed, prepared.executor)
                        .route(["shell"], shell),
                )
            }
            None => Box::new(prepared.executor),
        };
        let mut approver = ProposalsOnly {
            allow_shell: has_shell,
        };
        let mut client = self.spec.client();
        let task = proposer_task(count, has_shell, &self.store);
        let run = {
            let mut agent = Agent::new(
                self.profile.clone(),
                prepared.loop_config,
                &prepared.tools,
                &mut client,
                &mut executor,
                &mut approver,
            )
            .with_generation(prepared.generation);
            agent.run(&task, PROPOSER_SYSTEM)
        };
        let log = self.store.join("proposer-log.jsonl");
        let _ = run.session.save(&log);
        let read: Vec<String> = run
            .session
            .events
            .iter()
            .filter_map(|event| match &event.kind {
                harness_core::EventKind::ToolCall {
                    tool, arguments, ..
                } if tool == "read_file" => arguments
                    .get("path")
                    .and_then(|p| p.as_str())
                    .map(String::from),
                _ => None,
            })
            .collect();
        self.events.emit(
            "proposer",
            serde_json::json!({
                "end": end_label(run.end),
                "turns": run.turns,
                "tool_calls": run.session.tool_call_count(),
                "tokens": run.usage.total(),
                "files_read": read,
                "summary": run.final_text,
            }),
        );
        eprintln!(
            "proposer: {} after {} turn(s), {} tool call(s)",
            end_label(run.end),
            run.turns,
            run.session.tool_call_count()
        );
        Ok(())
    }
}

/// A shell for the proposer whose writes the OS confines to `proposals/` (macOS only).
fn proposer_shell(proposals: &Path) -> Option<Box<dyn harness_core::ToolExecutor>> {
    #[cfg(target_os = "macos")]
    {
        if Path::new("/usr/bin/sandbox-exec").exists() {
            let cwd = proposals.canonicalize().ok()?;
            let policy = SandboxPolicy {
                writable_roots: vec![cwd.clone()],
                // Stored credentials are off limits to the proposer.
                read_deny_roots: vec![crate::config::keys_path()],
                allow_network: false,
                timeout: std::time::Duration::from_secs(60),
                env: safe_env(),
                ..SandboxPolicy::default()
            };
            return Some(Box::new(harness_core::ShellExecutor::new(
                harness_core::SeatbeltSandbox::default(),
                cwd,
                policy,
            )));
        }
    }
    let _ = proposals;
    None
}

/// A short description of a candidate's plugins for progress lines.
fn plugin_summary(config: &HarnessConfig) -> String {
    let mut parts = Vec::new();
    if !config.custom_tools.is_empty() {
        let names: Vec<&str> = config
            .custom_tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        parts.push(format!("tools: {}", names.join(", ")));
    }
    let hooks: Vec<&str> = [
        ("bootstrap", config.hooks.bootstrap.is_some()),
        ("tool_result", config.hooks.tool_result.is_some()),
        ("context", config.hooks.context.is_some()),
        ("verify", config.hooks.verify.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, on)| on.then_some(name))
    .collect();
    if !hooks.is_empty() {
        parts.push(format!("hooks: {}", hooks.join(", ")));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("; {}", parts.join("; "))
    }
}

/// The interface check every proposal passes before it is evaluated: the config loads and
/// validates (including that referenced scripts exist inside its folder), scripts parse, and
/// every plugin tool with an `example` runs successfully on it.
pub fn check_proposal(path: &Path) -> Result<HarnessConfig, String> {
    let config = HarnessConfig::load(&path.display().to_string())?;
    let Some(dir) = config.base_dir.clone() else {
        return Ok(config);
    };
    if path.is_dir() {
        for file in walk(&dir) {
            let ext = file
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default();
            let check: Option<&[&str]> = match ext {
                "py" => Some(&["python3", "-m", "py_compile"]),
                "sh" => Some(&["sh", "-n"]),
                "js" => Some(&["node", "--check"]),
                _ => None,
            };
            let Some(check) = check else { continue };
            let Ok(output) = std::process::Command::new(check[0])
                .args(&check[1..])
                .arg(&file)
                .output()
            else {
                // The interpreter is missing; the smoke test below says so if it matters.
                continue;
            };
            if !output.status.success() {
                return Err(format!(
                    "{} does not parse: {}",
                    file.display(),
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
        }
        // Compiled bytecode must not ship with the candidate.
        let _ = std::fs::remove_dir_all(dir.join("tools").join("__pycache__"));
        let _ = std::fs::remove_dir_all(dir.join("hooks").join("__pycache__"));
    }
    let scratch = std::env::temp_dir().join(format!("arh-smoke-{}", harness_core::new_id("t")));
    std::fs::create_dir_all(&scratch).map_err(|e| e.to_string())?;
    let result = (|| {
        let runtime = config.plugin_runtime(
            &scratch,
            &harness_core::ToolkitOptions::default(),
            &BTreeMap::new(),
            &[],
            scratch.join(".hooks"),
        )?;
        let Some(mut runtime) = runtime else {
            return Ok(());
        };
        for tool in config.custom_tools.clone() {
            let Some(example) = tool.example.clone() else {
                continue;
            };
            harness_core::ToolExecutor::execute(
                &mut runtime,
                &ToolCall {
                    id: "smoke".into(),
                    name: tool.name.clone(),
                    arguments: example,
                },
            )
            .map_err(|error| format!("tool `{}` failed its example: {error}", tool.name))?;
        }
        Ok::<(), String>(())
    })();
    let _ = std::fs::remove_dir_all(&scratch);
    result.map(|()| config)
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.extend(walk(&path));
            } else {
                out.push(path);
            }
        }
    }
    out
}

/// The folder behind a seed spec (a preset has none).
fn harness_folder(spec: &str) -> Option<PathBuf> {
    let path = Path::new(spec);
    if path.is_dir() {
        Some(path.to_path_buf())
    } else if path.is_file() {
        path.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// One search per store at a time; a stale lock (dead process) is taken over.
struct StoreLock(PathBuf);

impl StoreLock {
    fn acquire(store: &Path) -> Result<Self, String> {
        let path = store.join(".lock");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let alive = text.trim().parse::<u32>().is_ok_and(|pid| {
                std::process::Command::new("kill")
                    .args(["-0", &pid.to_string()])
                    .stderr(std::process::Stdio::null())
                    .status()
                    .is_ok_and(|status| status.success())
            });
            if alive {
                return Err(format!(
                    "another harness search is running for this model (pid {}); wait for it \
                     or stop it",
                    text.trim()
                ));
            }
        }
        std::fs::write(&path, std::process::id().to_string()).map_err(|e| e.to_string())?;
        Ok(Self(path))
    }
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The proposer may write only proposals: `proposals/<name>.json`, or a folder
/// `proposals/<name>/` holding `config.json` plus scripts under `tools/` and `hooks/`.
struct ProposalsOnly {
    allow_shell: bool,
}

impl ProposalsOnly {
    fn path_allowed(path: &str) -> bool {
        let Some(rest) = path.strip_prefix("proposals/") else {
            return false;
        };
        let safe = |part: &str| {
            !part.is_empty()
                && part.len() <= 64
                && !part.starts_with('.')
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        let script = |name: &str| {
            [".py", ".sh", ".js", ".json", ".txt", ".md"]
                .iter()
                .any(|ext| name.ends_with(ext))
        };
        let parts: Vec<&str> = rest.split('/').collect();
        match parts.as_slice() {
            [file] => safe(file) && file.ends_with(".json") && file.len() > 5,
            [folder, "config.json"] => safe(folder),
            [folder, kind, file] => {
                safe(folder) && matches!(*kind, "tools" | "hooks") && safe(file) && script(file)
            }
            _ => false,
        }
    }
}

impl Approver for ProposalsOnly {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        let ok = match call.name.as_str() {
            "write_file" => Self::path_allowed(
                call.arguments
                    .get("path")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default(),
            ),
            // The OS sandbox confines this shell's writes to proposals/.
            "shell" => self.allow_shell,
            _ => false,
        };
        if ok {
            ApprovalDecision::Approved
        } else {
            ApprovalDecision::Rejected
        }
    }
}

const PROPOSER_SYSTEM: &str = "\
You improve an LLM agent harness: the code and configuration around a fixed model that decides \
what it sees, which tools it has, and how its work is checked. You can read everything in the \
store, and you write new harness proposals under proposals/: prompt and settings changes, and \
also new code (tools and hooks as scripts). You cannot change scores, traces, the suite, or \
existing candidates. Diagnose from the raw evidence: read failing traces and check logs, not \
just the scores. Prefer small, robust changes with a clear hypothesis.";

fn proposer_task(count: usize, has_shell: bool, store: &Path) -> String {
    let environment = harness_core::environment_snapshot(store);
    let tools_line = environment
        .lines()
        .find(|line| line.starts_with("Tools on PATH"))
        .unwrap_or("Tools on PATH: sh")
        .to_string();
    let shell_note = if has_shell {
        "You also have `shell`, which runs in proposals/ (its writes are confined there). Use it \
         to test your scripts, for example \
         `ARH_TOOL_ARGS='{\"path\":\".\"}' python3 my-harness/tools/x.py`."
    } else {
        "You have no shell here, so keep scripts simple; every tool with an `example` is \
         test-run before evaluation and rejected if it fails."
    };
    format!(
        "Propose {count} new harness(es) that should beat the current frontier on the search \
         tasks: first higher pass rate, then fewer tokens.\n\n\
         Start with README.md and frontier.md. Then compare candidates' configs and read traces \
         (candidates/<id>/traces/*.jsonl, one JSON event per line) and check logs for tasks that \
         failed or were expensive. Form a concrete hypothesis for each proposal.\n\n\
         A proposal is either proposals/<name>.json (settings only) or a folder \
         proposals/<name>/ with config.json plus scripts in tools/ and hooks/ (new code). \
         config.json fields (all optional; omitted ones take the guided defaults):\n\
         {SCHEMA}\n\n\
         Code conventions: commands run with `sh -c` in the task workspace, inside a sandbox, \
         with a timeout. Reference scripts as \"$ARH_HARNESS_DIR/tools/name.py\". A tool reads \
         its arguments as JSON from $ARH_TOOL_ARGS and prints its result; exit non-zero on \
         error. Hooks read JSON from the file named in $ARH_HOOK_INPUT. Use only what the \
         machine has ({tools_line}); prefer POSIX sh or the Python 3 standard library, no \
         network, no installs. Give every custom tool an `example` argument object; it is \
         test-run in an empty directory before evaluation. {shell_note}\n\n\
         Budget: you have 80 turns (the [harness] line shows the count). The evaluator runs \
         every proposal on the real tasks after you finish, so do not run tasks, agents, or \
         `arh` yourself and do not copy task files. Spend about 20 turns reading evidence, \
         write your proposals by turn 40, and stop. A proposal identical to an existing \
         candidate is rejected.\n\n\
         Put your hypothesis in `notes`, in one or two plain sentences a user can read. Your \
         final reply is shown to the user: start with two or three lines on what the traces \
         show (which tasks fail or waste tokens, and the cause you found), then one line per \
         proposal saying what you changed and which problem it targets."
    )
}

const SCHEMA: &str = r#"- name: string
- mode: "guided" (typed file tools + prescriptive prompt) | "freehand" (one bash tool, descriptive prompt)
- system_prompt: string or null (replaces the mode's prompt)
- prompt_appendix: string (added after the prompt; best place for targeted guidance, <= 8000 chars)
- bootstrap, meter, self_managed_context, decomposition: bool
- max_turns: 1..5000          - max_tokens: 256..262144
- compact_at: 0.05..1.0       - compact_to: 0.05..0.95, below compact_at
- max_repeated_calls (0 disables the repeat guard), max_retries 0..10, shell_timeout_secs 1..86400
- tools: null or a subset of ["read_file","write_file","edit_file","list_dir","glob","grep","todo_write","shell"] (guided only)
- custom_tools: [{"name": "snake_case", "description": "...", "parameters": {JSON schema object},
    "command": "python3 \"$ARH_HARNESS_DIR/tools/x.py\"", "read_only": true, "timeout_secs": 60,
    "example": {arguments for the smoke test}}]   (at most 16; names must not clash with built-ins)
- hooks: {
    "bootstrap": command whose stdout is appended to the system prompt once at start,
    "tool_result": command; input {tool, arguments, ok, output}; stdout replaces the output the model sees,
    "context": command; input = the context as a JSON array of items; stdout = new array (keep every tool call paired with its result) or empty to keep it,
    "verify": command run in the workspace when the model says it is done; exit 0 accepts, otherwise its output is sent back and the model keeps working (max 2 rounds),
    "timeout_secs": 1..600 }
- notes: string"#;

const STORE_README: &str = "\
# Harness search store

This directory is a Meta-Harness style search over harness configurations for one model.

- `suite.jsonl`: the tasks. Each has a prompt, starting files, and a `check` shell command that \
decides success. Only `search` tasks are evaluated during the search.
- `frontier.md`: every candidate ranked by pass rate then tokens; ★ marks the Pareto frontier.
- `candidates/<id>/config.json`: the harness configuration that was evaluated.
- `candidates/<id>/scores-search.json`: per-run results written by the evaluator.
- `candidates/<id>/traces/<task>-<run>.jsonl`: the full session event log of that run (model \
requests and replies, tool calls with arguments, tool results, errors, compaction).
- `candidates/<id>/checks/<task>-<run>.log`: output of the task's check command.
- `proposals/`: write new proposals here: `<name>.json`, or `<name>/config.json` plus
`tools/` and `hooks/` scripts.
";

fn add_candidate(
    store: &Path,
    config: &HarnessConfig,
    folder: Option<&Path>,
) -> Result<String, String> {
    let id = format!("c{:03}", existing_candidates(store).len());
    let dir = store.join("candidates").join(&id);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    // A folder harness brings its scripts; copy them so the candidate is self-contained.
    if let Some(folder) = folder {
        for kind in ["tools", "hooks"] {
            let source = folder.join(kind);
            if !source.is_dir() {
                continue;
            }
            for file in walk(&source) {
                let rel = file.strip_prefix(folder).map_err(|e| e.to_string())?;
                let target = dir.join(rel);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                std::fs::copy(&file, &target).map_err(|e| e.to_string())?;
            }
        }
    }
    let json = serde_json::to_string_pretty(config).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("config.json"), json).map_err(|e| e.to_string())?;
    Ok(id)
}

fn existing_candidates(store: &Path) -> Vec<String> {
    let mut ids: Vec<String> = std::fs::read_dir(store.join("candidates"))
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| entry.path().join("config.json").exists())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    ids.sort();
    ids
}

fn proposal_files(store: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(store.join("proposals"))
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| {
                    path.extension().is_some_and(|ext| ext == "json")
                        || path.join("config.json").is_file()
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

fn load_scores(store: &Path, split: &str) -> Vec<CandidateScore> {
    existing_candidates(store)
        .into_iter()
        .filter_map(|id| {
            let path = store
                .join("candidates")
                .join(&id)
                .join(format!("scores-{split}.json"));
            serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
        })
        .collect()
}

fn candidate_notes(store: &Path) -> BTreeMap<String, String> {
    existing_candidates(store)
        .into_iter()
        .filter_map(|id| {
            let text =
                std::fs::read_to_string(store.join("candidates").join(&id).join("config.json"))
                    .ok()?;
            let config: HarnessConfig = serde_json::from_str(&text).ok()?;
            Some((
                id,
                format!("{} ({:?}): {}", config.name, config.mode, config.notes),
            ))
        })
        .collect()
}

/// Rewrite `frontier.md` from the evaluator's scores and return it.
fn refresh_frontier(store: &Path) -> Result<String, String> {
    let scores = load_scores(store, "search");
    let table = frontier_markdown(&scores, &candidate_notes(store));
    let text = format!("# Frontier (search split)\n\n{table}");
    std::fs::write(store.join("frontier.md"), &text).map_err(|e| e.to_string())?;
    Ok(text)
}

/// The task suite bundled with `arh`, used by `/improve` when a project has none of its own.
pub const BUNDLED_SUITE: &str = include_str!("../../../examples/suites/coding.jsonl");

/// One evaluated candidate.
#[derive(Clone, Debug)]
pub struct CandidateInfo {
    pub id: String,
    pub config_path: PathBuf,
    pub config: HarnessConfig,
    pub search: Option<CandidateScore>,
    pub test: Option<CandidateScore>,
    /// Re-run on fresh attempts against the incumbent.
    pub confirmed: bool,
}

impl CandidateInfo {
    pub fn label(&self) -> String {
        match &self.search {
            Some(score) => format!(
                "{} {} · {:.0}% · {} tok/task",
                self.id,
                self.config.name,
                score.pass_rate() * 100.0,
                score
                    .tokens_per_success()
                    .map_or_else(|| "—".to_string(), |t| format!("{:.1}k", t / 1000.0))
            ),
            None => format!("{} {} · not scored", self.id, self.config.name),
        }
    }
}

pub fn candidates(store: &Path) -> Vec<CandidateInfo> {
    let read = |path: PathBuf| -> Option<CandidateScore> {
        serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
    };
    existing_candidates(store)
        .into_iter()
        .filter_map(|id| {
            let dir = store.join("candidates").join(&id);
            let config_path = dir.clone();
            let config = HarnessConfig::load(&dir.display().to_string()).ok()?;
            // Confirmation runs count as more search evidence.
            let confirm = read(dir.join("scores-confirm.json"));
            let confirmed = confirm.is_some();
            let search = match (read(dir.join("scores-search.json")), confirm) {
                (Some(mut search), Some(confirm)) => {
                    search.runs.extend(confirm.runs);
                    Some(search)
                }
                (search, _) => search,
            };
            Some(CandidateInfo {
                confirmed,
                search,
                test: read(dir.join("scores-test.json")),
                id,
                config_path,
                config,
            })
        })
        .collect()
}

/// The best scored candidate by pass rate, then tokens per solved task.
fn best_candidate(infos: &[CandidateInfo]) -> Option<String> {
    let tps = |score: &CandidateScore| score.tokens_per_success().unwrap_or(f64::INFINITY);
    infos
        .iter()
        .filter_map(|info| info.search.as_ref().map(|score| (info, score)))
        .max_by(|(_, a), (_, b)| {
            a.pass_rate()
                .total_cmp(&b.pass_rate())
                .then_with(|| tps(b).total_cmp(&tps(a)))
        })
        .map(|(info, _)| info.id.clone())
}

/// An existing candidate with the same behaviour and the same scripts, if any.
fn duplicate_of(store: &Path, config: &HarnessConfig) -> Option<String> {
    let scripts = |dir: Option<&Path>| -> Vec<(PathBuf, Vec<u8>)> {
        let Some(dir) = dir else { return Vec::new() };
        let mut files: Vec<(PathBuf, Vec<u8>)> = ["tools", "hooks"]
            .iter()
            .flat_map(|kind| walk(&dir.join(kind)))
            .filter(|file| !file.components().any(|c| c.as_os_str() == "__pycache__"))
            .filter_map(|file| {
                let rel = file.strip_prefix(dir).ok()?.to_path_buf();
                Some((rel, std::fs::read(&file).ok()?))
            })
            .collect();
        files.sort();
        files
    };
    let mine = scripts(config.base_dir.as_deref());
    candidates(store)
        .into_iter()
        .find(|info| {
            same_harness(&info.config, config) && scripts(info.config.base_dir.as_deref()) == mine
        })
        .map(|info| info.id)
}

/// A candidate cleared for adoption, with the evidence.
#[derive(Clone, Debug)]
pub struct Adoption {
    pub id: String,
    pub config_path: PathBuf,
    pub name: String,
    pub summary: String,
}

/// Same behaviour, ignoring labels.
fn same_harness(a: &HarnessConfig, b: &HarnessConfig) -> bool {
    let strip = |config: &HarnessConfig| HarnessConfig {
        name: String::new(),
        notes: String::new(),
        base_dir: None,
        ..config.clone()
    };
    strip(a) == strip(b)
}

/// Guarded self-improvement: adopt the best candidate only when it is at least as reliable as
/// the current harness, clearly better (pass rate, or 10% fewer tokens per solved task), and
/// holds up on the held-out tasks it never saw during the search.
pub fn choose_adoption(
    infos: &[CandidateInfo],
    current: &HarnessConfig,
    has_test_split: bool,
) -> Result<Adoption, String> {
    let scored: Vec<(&CandidateInfo, &CandidateScore)> = infos
        .iter()
        .filter_map(|info| info.search.as_ref().map(|score| (info, score)))
        .collect();
    let tps = |score: &CandidateScore| score.tokens_per_success().unwrap_or(f64::INFINITY);
    let (winner, best) = scored
        .iter()
        .copied()
        .max_by(|(_, a), (_, b)| {
            a.pass_rate()
                .total_cmp(&b.pass_rate())
                .then_with(|| tps(b).total_cmp(&tps(a)))
        })
        .ok_or("no candidate has been scored yet")?;
    if best.pass_rate() <= 0.0 {
        return Err("no candidate solved any search task".into());
    }
    let incumbent = scored
        .iter()
        .find(|(info, _)| same_harness(&info.config, current));
    if let Some((info, _)) = incumbent
        && info.id == winner.id
    {
        return Err(format!(
            "the current harness ({}) is still the best",
            current.name
        ));
    }
    let comparison = match incumbent {
        Some((_, now)) => {
            if best.pass_rate() + 1e-9 < now.pass_rate() {
                return Err("no candidate is as reliable as the current harness".into());
            }
            if !winner.confirmed {
                return Err(format!(
                    "{} has not been confirmed on fresh runs against the current harness",
                    winner.id
                ));
            }
            let more_reliable = best.pass_rate() > now.pass_rate() + 1e-9;
            // Beyond run-to-run noise: identical configs have differed by ~30% on small suites,
            // and confirmation doubles the sample, so ask for 20% on the combined runs.
            // Both unsolved means both are infinitely expensive, which is not "cheaper".
            let cheaper = tps(best).is_finite() && tps(best) <= tps(now) * 0.8;
            if !more_reliable && !cheaper {
                return Err("no candidate is clearly better than the current harness".into());
            }
            format!(
                "was {:.0}% at {} tok/task",
                now.pass_rate() * 100.0,
                kilo(tps(now))
            )
        }
        None => {
            if best.pass_rate() < 0.8 {
                return Err("the best candidate passes under 80% of the search tasks".into());
            }
            format!("current harness ({}) was not evaluated", current.name)
        }
    };
    if has_test_split {
        let test = winner
            .test
            .as_ref()
            .ok_or("the winner has not been checked on the held-out tasks")?;
        if test.pass_rate() + 0.15 < best.pass_rate() {
            return Err(format!(
                "{} did not hold up on held-out tasks ({:.0}% vs {:.0}%)",
                winner.id,
                test.pass_rate() * 100.0,
                best.pass_rate() * 100.0
            ));
        }
    }
    Ok(Adoption {
        id: winner.id.clone(),
        config_path: winner.config_path.clone(),
        name: winner.config.name.clone(),
        summary: format!(
            "{} ({}): {:.0}% pass at {} tok/task; {comparison}",
            winner.id,
            winner.config.name,
            best.pass_rate() * 100.0,
            kilo(tps(best)),
        ),
    })
}

fn kilo(tokens: f64) -> String {
    if tokens.is_finite() {
        format!("{:.1}k", tokens / 1000.0)
    } else {
        "—".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposer_may_only_write_new_proposal_files() {
        let call = |name: &str, path: &str| ToolCall {
            id: "1".into(),
            name: name.into(),
            arguments: serde_json::json!({"path": path, "content": "{}"}),
        };
        let mut gate = ProposalsOnly { allow_shell: false };
        let mut decide = |name: &str, path: &str| gate.approve(&call(name, path), Permission::Ask);
        assert_eq!(
            decide("write_file", "proposals/lean-freehand.json"),
            ApprovalDecision::Approved
        );
        for (name, path) in [
            ("write_file", "candidates/c000/scores-search.json"),
            ("write_file", "proposals/../frontier.md"),
            ("write_file", "proposals/x/y.json"),
            ("write_file", "proposals/notes.txt"),
            ("edit_file", "proposals/a.json"),
            ("write_file", "suite.jsonl"),
        ] {
            assert_eq!(decide(name, path), ApprovalDecision::Rejected, "{path}");
        }
    }

    #[test]
    fn candidates_are_numbered_and_frontier_is_written() {
        let store = std::env::temp_dir().join(format!("arh-evolve-{}", harness_core::new_id("t")));
        std::fs::create_dir_all(&store).unwrap();
        assert_eq!(
            add_candidate(&store, &HarnessConfig::guided(), None).unwrap(),
            "c000"
        );
        assert_eq!(
            add_candidate(&store, &HarnessConfig::freehand(), None).unwrap(),
            "c001"
        );
        let score = CandidateScore {
            candidate: "c001".into(),
            split: "search".into(),
            runs: vec![RunRecord {
                task: "t".into(),
                run: 0,
                passed: true,
                end: "completed".into(),
                turns: 2,
                tokens: 500,
                cost: None,
                seconds: 1.0,
                trace: "traces/t-0.jsonl".into(),
            }],
        };
        std::fs::write(
            store.join("candidates/c001/scores-search.json"),
            serde_json::to_string(&score).unwrap(),
        )
        .unwrap();
        let text = refresh_frontier(&store).unwrap();
        assert!(text.contains("| c001 | ★ | 100% |"));
        assert!(text.contains("freehand (Freehand)"));
        assert!(store.join("frontier.md").exists());
    }

    fn info(
        id: &str,
        config: HarnessConfig,
        pass: &[bool],
        tokens: u64,
        test: Option<&[bool]>,
    ) -> CandidateInfo {
        let score = |split: &str, results: &[bool]| CandidateScore {
            candidate: id.into(),
            split: split.into(),
            runs: results
                .iter()
                .enumerate()
                .map(|(run, passed)| RunRecord {
                    task: format!("t{run}"),
                    run: 0,
                    passed: *passed,
                    end: "completed".into(),
                    turns: 1,
                    tokens,
                    cost: None,
                    seconds: 1.0,
                    trace: String::new(),
                })
                .collect(),
        };
        CandidateInfo {
            id: id.into(),
            config_path: PathBuf::from(format!("{id}.json")),
            config,
            search: Some(score("search", pass)),
            test: test.map(|results| score("test", results)),
            confirmed: true,
        }
    }

    #[test]
    fn adoption_requires_reliability_improvement_and_generalisation() {
        let guided = HarnessConfig::guided();
        let freehand = HarnessConfig::freehand();
        let brief = HarnessConfig {
            name: "brief".into(),
            prompt_appendix: "be brief".into(),
            ..HarnessConfig::freehand()
        };
        // Cheaper at equal reliability, holds up on test: adopt.
        let infos = vec![
            info("c000", guided.clone(), &[true, true], 7_000, None),
            info(
                "c001",
                freehand.clone(),
                &[true, true],
                3_000,
                Some(&[true, true]),
            ),
        ];
        let adoption = choose_adoption(&infos, &guided, true).unwrap();
        assert_eq!(adoption.id, "c001");
        assert!(adoption.summary.contains("was 100% at 7.0k"));
        // Already the best: keep.
        assert!(
            choose_adoption(&infos, &freehand, true)
                .unwrap_err()
                .contains("still the best")
        );
        // A challenger that was never re-run against the incumbent cannot replace it.
        let mut unconfirmed = vec![
            info("c000", guided.clone(), &[true, true], 7_000, None),
            info(
                "c001",
                freehand.clone(),
                &[true, true],
                3_000,
                Some(&[true, true]),
            ),
        ];
        unconfirmed[1].confirmed = false;
        assert!(
            choose_adoption(&unconfirmed, &guided, true)
                .unwrap_err()
                .contains("confirmed")
        );
        // 15% cheaper is within run-to-run noise: keep.
        let infos = vec![
            info("c000", freehand.clone(), &[true, true], 3_000, None),
            info(
                "c001",
                brief.clone(),
                &[true, true],
                2_550,
                Some(&[true, true]),
            ),
        ];
        assert!(
            choose_adoption(&infos, &freehand, true)
                .unwrap_err()
                .contains("clearly better")
        );
        // Only 5% cheaper: not worth switching.
        let infos = vec![
            info("c000", freehand.clone(), &[true, true], 3_000, None),
            info(
                "c001",
                brief.clone(),
                &[true, true],
                2_900,
                Some(&[true, true]),
            ),
        ];
        assert!(
            choose_adoption(&infos, &freehand, true)
                .unwrap_err()
                .contains("clearly better")
        );
        // Better on search but falls apart on held-out tasks: reject.
        let infos = vec![
            info("c000", guided.clone(), &[true, false], 7_000, None),
            info(
                "c001",
                brief.clone(),
                &[true, true],
                3_000,
                Some(&[false, false]),
            ),
        ];
        assert!(
            choose_adoption(&infos, &guided, true)
                .unwrap_err()
                .contains("held-out")
        );
        // Never less reliable, even if much cheaper.
        let infos = vec![
            info("c000", guided.clone(), &[true, true], 7_000, None),
            info("c001", brief, &[true, false], 1_000, Some(&[true, false])),
        ];
        assert!(choose_adoption(&infos, &guided, true).is_err());
        // Nothing solved by anyone: unsolved is not "cheaper" (∞ ≤ 0.8·∞ must not count).
        let infos = vec![
            info("c000", guided.clone(), &[false, false], 7_000, None),
            info("c001", freehand, &[false, false], 1_000, Some(&[false])),
        ];
        assert!(
            choose_adoption(&infos, &guided, true)
                .unwrap_err()
                .contains("solved")
        );
    }

    #[test]
    fn proposals_may_be_folders_with_scripts() {
        for path in [
            "proposals/fast.json",
            "proposals/fast/config.json",
            "proposals/fast/tools/run_tests.py",
            "proposals/fast/hooks/verify.sh",
        ] {
            assert!(ProposalsOnly::path_allowed(path), "{path}");
        }
        for path in [
            "proposals/fast/other/x.py",
            "proposals/fast/tools/x.exe",
            "proposals/.hidden/config.json",
            "proposals/fast/tools/../../../suite.jsonl",
            "candidates/c000/config.json",
        ] {
            assert!(!ProposalsOnly::path_allowed(path), "{path}");
        }
        let mut shell = ProposalsOnly { allow_shell: true };
        let call = ToolCall {
            id: "1".into(),
            name: "shell".into(),
            arguments: serde_json::json!({"command": "ls"}),
        };
        assert_eq!(
            shell.approve(&call, Permission::Ask),
            ApprovalDecision::Approved
        );
    }

    #[test]
    fn the_gate_runs_scripts_and_candidates_keep_them() {
        let store = std::env::temp_dir().join(format!("arh-gate-{}", harness_core::new_id("t")));
        let proposal = store.join("proposals").join("with-tool");
        std::fs::create_dir_all(proposal.join("tools")).unwrap();
        std::fs::write(proposal.join("tools/count.sh"), "ls | wc -l | tr -d ' '\n").unwrap();
        let config = serde_json::json!({
            "name": "with-tool",
            "custom_tools": [{
                "name": "count_files",
                "description": "Count files in the workspace",
                "command": "sh \"$ARH_HARNESS_DIR/tools/count.sh\"",
                "example": {}
            }]
        });
        std::fs::write(proposal.join("config.json"), config.to_string()).unwrap();
        let checked = check_proposal(&proposal).unwrap();
        assert_eq!(checked.custom_tools.len(), 1);
        let id = add_candidate(&store, &checked, Some(&proposal)).unwrap();
        assert!(
            store
                .join("candidates")
                .join(&id)
                .join("tools/count.sh")
                .is_file()
        );
        // The candidate loads on its own, with its scripts.
        let infos = candidates(&store);
        assert_eq!(infos[0].config.custom_tools[0].name, "count_files");

        // A script that does not parse is rejected before any evaluation.
        std::fs::write(proposal.join("tools/count.sh"), "if then fi (\n").unwrap();
        assert!(
            check_proposal(&proposal)
                .unwrap_err()
                .contains("does not parse")
        );
        // A tool whose example fails is rejected too.
        std::fs::write(proposal.join("tools/count.sh"), "exit 3\n").unwrap();
        assert!(
            check_proposal(&proposal)
                .unwrap_err()
                .contains("failed its example")
        );
    }

    #[test]
    fn bundled_example_harness_passes_the_gate() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/harnesses/test-first");
        let config = check_proposal(&dir).unwrap();
        assert_eq!(config.custom_tools[0].name, "run_tests");
        assert!(config.hooks.verify.is_some());
    }

    #[test]
    fn identical_proposals_are_duplicates() {
        let store = std::env::temp_dir().join(format!("arh-dup-{}", harness_core::new_id("t")));
        std::fs::create_dir_all(&store).unwrap();
        add_candidate(&store, &HarnessConfig::freehand(), None).unwrap();
        // Same behaviour under another name and in another folder: a duplicate.
        let copy = HarnessConfig {
            name: "renamed".into(),
            notes: "same thing".into(),
            base_dir: Some(store.join("elsewhere")),
            ..HarnessConfig::freehand()
        };
        assert_eq!(duplicate_of(&store, &copy).as_deref(), Some("c000"));
        let changed = HarnessConfig {
            prompt_appendix: "be brief".into(),
            ..HarnessConfig::freehand()
        };
        assert!(duplicate_of(&store, &changed).is_none());
    }
}
