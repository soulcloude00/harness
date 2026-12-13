#![forbid(unsafe_code)]

mod agent_cli;
mod attempts;
mod checkpoint;
mod config;
mod crosscheck;
mod cua;
mod evolve;
mod orchestrate;
mod share;
mod swarm;
mod tui;
mod watch;

use std::path::{Path, PathBuf};

use agent_cli::{AgentArgs, ApprovalMode, EndpointArgs, absolutize};
use clap::{Parser, Subcommand, ValueEnum};
use harness_core::{
    CampaignLedger, CampaignStore, MetricDirection, RecordedOutcomes, ResearchMode,
    builtin_profiles, default_config, ingest_text, load_outcomes_file, load_predictions_file,
    load_tasks_file, markdown_report, materialize_command, read_source, render_agent_prompt,
    run_many, run_next, run_swebench, source_brief, validate_config,
};

#[derive(Parser)]
#[command(
    name = "arh",
    version,
    about = "A measurement-first coding agent harness that improves itself.",
    long_about = None,
    args_conflicts_with_subcommands = true,
    after_help = "\
Everything else lives inside the UI: type / for commands (/model, /endpoint, /key, /harness,
/improve, /settings, /resume, /help).

Examples:
  arh                                   open the interactive UI here
  arh \"fix the failing test\"            open it and send a prompt
  arh -c                                continue this project's last session
  arh -p \"make the tests pass\"          run headless and print the result
  cat build.log | arh -p --no-tools \"list the distinct errors\""
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
    /// Prompt to send: opens the UI with it, or runs it headless with --print.
    prompt: Option<String>,
    /// Headless: run the prompt (plus any piped stdin) to completion and print the result.
    /// Exits 0 only when the agent completes. With --no-tools it is a single model call.
    #[arg(long, short = 'p')]
    print: bool,
    /// With --print: emit every session event as JSON lines on stdout.
    #[arg(long)]
    json: bool,
    /// With --print: show longer tool output.
    #[arg(long, short = 'v')]
    verbose: bool,
    /// With --print: save (and resume from) this session log.
    #[arg(long)]
    session: Option<PathBuf>,
    #[command(flatten)]
    endpoint: EndpointArgs,
    #[command(flatten)]
    agent: AgentArgs,
    /// Use a local Cua desktop. NAME gives desktop tools only, view:NAME
    /// shares screenshots only, and with-tools:NAME also enables workspace
    /// tools. Images go to the selected model. Requires the Cua CLI.
    #[arg(long, value_name = "NAME", conflicts_with = "no_tools")]
    cua: Option<crate::cua::Target>,
    /// How tool calls that need approval are decided (default: saved setting, else ask).
    #[arg(long, value_enum)]
    approve: Option<ApprovalMode>,
    /// Continue this project's most recent session.
    #[arg(long, short = 'c')]
    r#continue: bool,
    /// Resume a specific session file.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// With --print: run the prompt once per stdin line, in parallel. A line naming a file sends
    /// that file's contents; any other line is sent as is. Prints one answer per item.
    #[arg(long)]
    map: bool,
    /// With --map: how many items run at once.
    #[arg(long, default_value_t = 4)]
    jobs: usize,
    /// With --print: run the task this many times from the same starting workspace and keep
    /// the best result (a verify hook decides, else a model judge). Costs N times as much.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=8))]
    attempts: u64,
    /// With --attempts: what is restored between attempts. `system` tracks everything but
    /// system folders, for throwaway containers whose tasks write outside the workspace.
    #[arg(long, value_enum, default_value = "workspace")]
    attempts_scope: attempts::Scope,
    /// With --attempts: a path never restored between attempts (repeatable), e.g. a folder
    /// where logs are being written.
    #[arg(long, value_name = "PATH")]
    attempts_skip: Vec<PathBuf>,
    /// With --print: run as an orchestrator that spawns sub-agents, answers their questions
    /// and approvals, and asks upward only when it must. With --json, stdin carries answers
    /// and messages (see `orchestrate.rs` for the line protocol).
    #[arg(long)]
    orchestrate: bool,
}

#[derive(Subcommand)]
enum Commands {
    #[command(hide = true)]
    /// Initialize a campaign workspace with program.md, evaluator scaffolding, and a ledger.
    Init {
        /// Campaign workspace/repository path.
        path: PathBuf,
        /// Human-readable campaign name.
        #[arg(long)]
        name: Option<String>,
        /// Research mode.
        #[arg(long, value_enum, default_value_t = Mode::Training)]
        mode: Mode,
        /// Immutable evaluation/training command.
        #[arg(long)]
        run_command: Option<String>,
        /// External agent command template. Use {{workspace}}, {{prompt_file}}, {{experiment_id}}, {{experiment_dir}}.
        #[arg(long)]
        agent_command: Option<String>,
        /// Primary metric name.
        #[arg(long)]
        metric: Option<String>,
        /// Primary metric regex. Capture group 1 is preferred.
        #[arg(long)]
        metric_regex: Option<String>,
        /// Metric direction.
        #[arg(long, value_enum)]
        direction: Option<Direction>,
        /// Hard evaluation timeout seconds.
        #[arg(long)]
        budget: Option<u64>,
        /// Allow failed non-baseline experiments to be reverted with git reset --hard.
        #[arg(long)]
        allow_git_revert: bool,
    },
    #[command(hide = true)]
    /// Validate a campaign configuration and workspace.
    Doctor { path: PathBuf },
    #[command(hide = true)]
    /// Execute exactly one experiment iteration.
    Step { path: PathBuf },
    #[command(hide = true)]
    /// Execute multiple experiment iterations, stopping on a human-wait condition or max iterations.
    Run {
        path: PathBuf,
        #[arg(long, default_value_t = 1)]
        iterations: usize,
    },
    #[command(hide = true)]
    /// Print or write a Markdown research report.
    Report {
        path: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    #[command(hide = true)]
    /// Ingest a text/markdown file, PDF (through pdftotext), URL (through curl), or stdin (`-`).
    Ingest {
        path: PathBuf,
        source: String,
        #[arg(long)]
        title: Option<String>,
    },
    #[command(hide = true)]
    /// Print the prompt that would be handed to an external research agent for the next iteration.
    Prompt { path: PathBuf },
    #[command(hide = true)]
    /// List built-in model capability profiles (context window, generation modes, caching, price).
    Models {
        /// Emit JSON instead of a human-readable listing.
        #[arg(long)]
        json: bool,
    },
    #[command(hide = true)]
    /// List endpoint presets: protocol, base URL, default model, and the key env var.
    Endpoints,
    #[command(hide = true)]
    /// Run several agents in parallel on a live dashboard (approve, cancel, follow up).
    Swarm {
        #[command(flatten)]
        endpoint: EndpointArgs,
        #[command(flatten)]
        agent: AgentArgs,
        #[command(flatten)]
        swarm: swarm::SwarmArgs,
    },
    #[command(hide = true)]
    /// Search over harness configs (Meta-Harness): a proposer agent reads every candidate's
    /// scores and raw traces, proposes new configs, and a sandboxed evaluator scores them.
    Evolve {
        #[command(flatten)]
        endpoint: EndpointArgs,
        #[command(flatten)]
        agent: AgentArgs,
        #[command(flatten)]
        evolve: evolve::EvolveArgs,
    },
    #[command(hide = true)]
    /// Live campaign dashboard; optionally run iterations in the background while watching.
    Watch {
        path: PathBuf,
        /// Run this many iterations in the background.
        #[arg(long, default_value_t = 0)]
        run: usize,
    },
    #[command(hide = true)]
    /// Print a saved session log as a timeline with token and cost totals.
    Replay {
        session: PathBuf,
        /// Profile used for pricing (default: the session's model id when it is built in).
        #[arg(long)]
        profile: Option<String>,
        /// Show request sizes and longer tool output.
        #[arg(long, short = 'v')]
        verbose: bool,
    },
    #[command(hide = true)]
    /// Show or update the saved defaults (endpoint, base URL, model, key) in ~/.config/arh.
    Config {
        /// Endpoint preset to use by default.
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Read the key from this environment variable at run time.
        #[arg(long)]
        api_key_env: Option<String>,
        /// Store this key in the config file (owner-only permissions).
        #[arg(long)]
        api_key: Option<String>,
        /// Default approval mode: ask, auto, or never.
        #[arg(long)]
        approve: Option<String>,
        /// Remove the saved config.
        #[arg(long)]
        reset: bool,
    },
    #[command(hide = true)]
    /// Share arh on this network: an install script, binaries, and a SubQ relay that keeps
    /// your key on this machine.
    Share {
        #[command(flatten)]
        share: share::ShareArgs,
    },
    #[command(hide = true)]
    /// Search this project's memory (saved sessions), or read one archived turn with --id.
    Recall {
        /// What to look for; dates ("yesterday", "2026-12-03") and "latest" anchor the search.
        query: Vec<String>,
        /// Read one archived turn: `session#seq`, `#seq` (newest session), or a tool call id.
        #[arg(long)]
        id: Option<String>,
        /// Max excerpts.
        #[arg(long, default_value_t = 6)]
        limit: usize,
        /// Token budget for the answer.
        #[arg(long, default_value_t = 2_500)]
        budget: usize,
        /// Workspace whose memory to search (default: $ARH_ARCHIVE, else the current directory).
        #[arg(long, short = 'C')]
        workspace: Option<PathBuf>,
    },
    #[command(hide = true)]
    /// List the tools an agent would get in a workspace, with permissions.
    Tools {
        #[command(flatten)]
        agent: AgentArgs,
    },
    #[command(hide = true)]
    /// Grade SWE-bench predictions against recorded test outcomes and print a report.
    Swebench {
        /// SWE-bench task JSONL (public dataset format).
        #[arg(long)]
        tasks: PathBuf,
        /// Predictions JSONL (instance_id + model_patch).
        #[arg(long)]
        predictions: PathBuf,
        /// Recorded outcomes JSONL (instance_id + passed/failed + optional cost/tokens).
        #[arg(long)]
        outcomes: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    Training,
    Literature,
    Benchmark,
    Meta,
}

impl From<Mode> for ResearchMode {
    fn from(value: Mode) -> Self {
        match value {
            Mode::Training => Self::Training,
            Mode::Literature => Self::Literature,
            Mode::Benchmark => Self::Benchmark,
            Mode::Meta => Self::Meta,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Direction {
    Minimize,
    Maximize,
}

impl From<Direction> for MetricDirection {
    fn from(value: Direction) -> Self {
        match value {
            Direction::Minimize => Self::Minimize,
            Direction::Maximize => Self::Maximize,
        }
    }
}

fn main() {
    if let Err(error) = real_main() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), String> {
    let mut cli = Cli::parse();
    cli.agent.cua = cli.cua.take();
    config::migrate();
    let Some(command) = cli.command else {
        if cli.agent.cua.is_some()
            && cli.print
            && (cli.orchestrate || cli.map || cli.attempts > 1 || cli.agent.cross_check)
        {
            return Err("Use --cua with a single interactive or print agent. Parallel agents and retries cannot share a desktop.".into());
        }
        if cli.print && cli.orchestrate {
            let prompt = cli.prompt.unwrap_or_default();
            let approve = cli.approve.unwrap_or(ApprovalMode::Ask);
            let completed = orchestrate::run(
                &cli.endpoint,
                &cli.agent,
                &prompt,
                approve,
                cli.json,
                cli.verbose,
            )?;
            if !completed {
                std::process::exit(2);
            }
            return Ok(());
        }
        if cli.print && cli.map {
            if !agent_cli::map(cli.jobs, cli.json)? {
                std::process::exit(2);
            }
            return Ok(());
        }
        if cli.print && cli.attempts > 1 {
            let prompt = cli.prompt.unwrap_or_default();
            let approve = cli.approve.unwrap_or(ApprovalMode::Ask);
            let completed = attempts::best_of(
                &cli.endpoint,
                &cli.agent,
                &prompt,
                approve,
                cli.json,
                cli.verbose,
                cli.attempts as usize,
                cli.attempts_scope,
                &cli.attempts_skip,
            )?;
            if !completed {
                std::process::exit(2);
            }
            return Ok(());
        }
        if cli.print {
            let prompt = cli.prompt.unwrap_or_default();
            let approve = cli.approve.unwrap_or(ApprovalMode::Ask);
            let completed = agent_cli::print(
                &cli.endpoint,
                &cli.agent,
                &prompt,
                approve,
                cli.session.as_deref(),
                cli.json,
                cli.verbose,
            )?;
            if !completed {
                std::process::exit(2);
            }
            return Ok(());
        }
        return tui::run(
            &cli.endpoint,
            &cli.agent,
            tui::TuiOptions {
                approve: cli.approve,
                resume: cli.resume,
                continue_last: cli.r#continue,
                prompt: cli.prompt,
            },
        );
    };
    match command {
        Commands::Init {
            path,
            name,
            mode,
            run_command,
            agent_command,
            metric,
            metric_regex,
            direction,
            budget,
            allow_git_revert,
        } => init(
            path,
            name,
            mode.into(),
            run_command,
            agent_command,
            metric,
            metric_regex,
            direction,
            budget,
            allow_git_revert,
        ),
        Commands::Doctor { path } => doctor(&path),
        Commands::Step { path } => {
            let store = CampaignStore::open(absolutize(&path))?;
            let mut ledger = store.load()?;
            let record = run_next(&store, &mut ledger)?;
            println!(
                "iteration {} => {} metric={} reason={}",
                record.iteration,
                record.status.label(),
                record.metric_text(),
                record.decision_reason
            );
            println!("artifacts: {}", record.artifact_dir.display());
            Ok(())
        }
        Commands::Run { path, iterations } => {
            let store = CampaignStore::open(absolutize(&path))?;
            let records = run_many(&store, iterations, |record| {
                println!(
                    "iteration {} => {} metric={} reason={}",
                    record.iteration,
                    record.status.label(),
                    record.metric_text(),
                    record.decision_reason
                );
            })?;
            println!("{} experiment record(s) written", records.len());
            Ok(())
        }
        Commands::Report { path, output } => {
            let store = CampaignStore::open(absolutize(&path))?;
            let ledger = store.load()?;
            let report = markdown_report(&ledger);
            if let Some(output) = output {
                std::fs::write(&output, report)
                    .map_err(|e| format!("write {}: {e}", output.display()))?;
                println!("wrote {}", output.display());
            } else {
                print!("{report}");
            }
            Ok(())
        }
        Commands::Ingest {
            path,
            source,
            title,
        } => ingest(&path, &source, title),
        Commands::Prompt { path } => {
            let store = CampaignStore::open(absolutize(&path))?;
            let ledger = store.load()?;
            let id = "next-experiment-preview";
            let dir = store.harness_dir().join("prompt-preview");
            print!("{}", render_agent_prompt(&ledger.config, &ledger, id, &dir));
            Ok(())
        }
        Commands::Models { json } => models(json),
        Commands::Endpoints => {
            agent_cli::endpoints();
            Ok(())
        }
        Commands::Swarm {
            endpoint,
            agent,
            swarm,
        } => swarm::swarm(&endpoint, &agent, &swarm),
        Commands::Watch { path, run } => watch::watch(&path, run),
        Commands::Evolve {
            endpoint,
            agent,
            evolve,
        } => evolve::evolve(&endpoint, &agent, &evolve),
        Commands::Replay {
            session,
            profile,
            verbose,
        } => agent_cli::replay(&session, profile.as_deref(), verbose),
        Commands::Tools { agent } => agent_cli::list_tools(&agent),
        Commands::Share { share } => share::share(&share),
        Commands::Recall {
            query,
            id,
            limit,
            budget,
            workspace,
        } => {
            let dir = match (workspace, std::env::var_os("ARH_ARCHIVE")) {
                (Some(path), _) => config::project_sessions(
                    &path
                        .canonicalize()
                        .map_err(|e| format!("workspace {}: {e}", path.display()))?,
                ),
                (None, Some(dir)) => PathBuf::from(dir),
                (None, None) => config::project_sessions(
                    &std::env::current_dir()
                        .and_then(|dir| dir.canonicalize())
                        .map_err(|e| format!("current dir: {e}"))?,
                ),
            };
            let text = match id {
                Some(id) => harness_core::recall_id(&dir, &id, budget),
                None if query.is_empty() => {
                    return Err("give a query, or --id to read one turn".into());
                }
                None => harness_core::recall(&dir, &query.join(" "), limit.clamp(1, 50), budget),
            };
            println!("{text}");
            Ok(())
        }
        Commands::Config {
            endpoint,
            base_url,
            model,
            api_key_env,
            api_key,
            approve,
            reset,
        } => {
            let mut saved = if reset {
                config::UserConfig::default()
            } else {
                config::load()
            };
            let changed = reset
                || endpoint.is_some()
                || base_url.is_some()
                || model.is_some()
                || api_key_env.is_some()
                || api_key.is_some()
                || approve.is_some();
            if let Some(endpoint) = endpoint.filter(|e| saved.endpoint.as_deref() != Some(e)) {
                // A different endpoint starts clean; its URL and model must not follow it.
                saved = config::UserConfig {
                    endpoint: Some(endpoint),
                    approve: saved.approve.clone(),
                    keys: std::mem::take(&mut saved.keys),
                    ..Default::default()
                };
            }
            saved.base_url = base_url.or(saved.base_url);
            saved.model = model.or(saved.model);
            saved.api_key_env = api_key_env.or(saved.api_key_env);
            if let Some(key) = api_key {
                let endpoint = saved
                    .endpoint
                    .clone()
                    .unwrap_or_else(|| agent_cli::DEFAULT_ENDPOINT.to_string());
                saved.keys.insert(endpoint, key);
            }
            saved.approve = approve.or(saved.approve);
            if changed {
                config::save(&saved)?;
            }
            print!("{}", config::describe(&saved));
            Ok(())
        }
        Commands::Swebench {
            tasks,
            predictions,
            outcomes,
        } => {
            let tasks = load_tasks_file(&tasks)?;
            let predictions = load_predictions_file(&predictions)?;
            let records = load_outcomes_file(&outcomes)?;
            let mut runner = RecordedOutcomes { records };
            let report = run_swebench(&tasks, &predictions, &mut runner);
            print!("{}", report.markdown());
            eprintln!(
                "resolved {}/{} | {}",
                report.resolved(),
                report.instances(),
                report.cost_per_success().map_or_else(
                    || "no successes".to_string(),
                    |cost| format!("${cost:.4}/success")
                )
            );
            Ok(())
        }
    }
}

fn models(json: bool) -> Result<(), String> {
    let profiles = builtin_profiles();
    if json {
        let text = serde_json::to_string_pretty(&profiles)
            .map_err(|e| format!("serialize model profiles: {e}"))?;
        println!("{text}");
        return Ok(());
    }
    for profile in profiles {
        let modes = profile
            .generation
            .iter()
            .map(|kind| format!("{kind:?}").to_lowercase())
            .collect::<Vec<_>>()
            .join(", ");
        let window = if profile.shared_input_output {
            format!("{} (shared input+output)", profile.context_window)
        } else {
            profile.context_window.to_string()
        };
        let pricing = profile.pricing.as_ref().map_or_else(
            || "unpriced".to_string(),
            |p| {
                format!(
                    "{} {:.2}/{:.2} cached/{:.2} per 1M input/cached/output",
                    p.currency, p.input_per_mtok, p.cached_input_per_mtok, p.output_per_mtok
                )
            },
        );
        println!("{}  [{}]", profile.id, profile.display_name);
        println!("  window:    {window}");
        println!("  modes:     {modes}");
        println!("  reasoning: {:?}", profile.reasoning);
        println!(
            "  cache:     {:?} (read x{:.2}, write x{:.2})",
            profile.cache.kind, profile.cache.read_multiplier, profile.cache.write_multiplier
        );
        println!("  pricing:   {pricing}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn init(
    path: PathBuf,
    name: Option<String>,
    mode: ResearchMode,
    run_command: Option<String>,
    agent_command: Option<String>,
    metric: Option<String>,
    metric_regex: Option<String>,
    direction: Option<Direction>,
    budget: Option<u64>,
    allow_git_revert: bool,
) -> Result<(), String> {
    let root = absolutize(&path);
    let inferred = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("research campaign")
        .replace('-', " ");
    let name = name.unwrap_or_else(|| title_case(&inferred));
    let mut config = default_config(mode, root.clone(), name);
    if let Some(command) = run_command {
        config.run_command = command;
    }
    if agent_command.is_some() {
        config.agent_command = agent_command;
    }
    if let Some(metric) = metric {
        config.metric.name = metric;
    }
    if let Some(regex) = metric_regex {
        config.metric.regex = regex;
    }
    if let Some(direction) = direction {
        config.metric.direction = direction.into();
    }
    if let Some(budget) = budget {
        config.time_budget_secs = budget;
    }
    config.allow_git_revert = allow_git_revert;
    let store = CampaignStore::init(config)?;
    println!("initialized {}", root.display());
    println!("program: {}", root.join("program.md").display());
    println!("ledger: {}", store.ledger_path().display());
    println!("next: arh doctor {}", root.display());
    Ok(())
}

fn doctor(path: &Path) -> Result<(), String> {
    let store = CampaignStore::open(absolutize(path))?;
    let ledger = store.load()?;
    let diagnostics = validate_config(&ledger.config);
    let mut errors = 0;
    for diagnostic in &diagnostics {
        if diagnostic.level == "error" {
            errors += 1;
        }
        println!("[{}] {}", diagnostic.level, diagnostic.message);
    }
    println!(
        "campaign `{}`: {} experiments, best metric {}",
        ledger.config.name,
        ledger.experiments.len(),
        ledger
            .best_metric()
            .map_or("—".into(), |v| format!("{v:.6}"))
    );
    if errors > 0 {
        Err(format!("{errors} blocking doctor error(s)"))
    } else {
        Ok(())
    }
}

fn ingest(path: &Path, source: &str, title: Option<String>) -> Result<(), String> {
    let store = CampaignStore::open(absolutize(path))?;
    let mut ledger = store.load()?;
    let (text, default_title) = read_source(source)?;
    let title = title.unwrap_or(default_title);
    let record = ingest_text(&store, &mut ledger, title, source, &text)?;
    let brief = source_brief(&record, &text);
    let brief_path = store.write_text(format!("sources/{}-brief.md", record.id), &brief)?;
    store.save(&ledger)?;
    println!("ingested {} ({} bytes)", record.title, record.bytes);
    println!("brief: {}", brief_path.display());
    Ok(())
}

/// Counts for regular English nouns used in CLI reports and the transcript.
fn plural(count: usize, word: &str) -> String {
    let suffix = if count == 1 {
        ""
    } else if word.ends_with('s') {
        "es"
    } else {
        "s"
    };
    format!("{count} {word}{suffix}")
}

fn title_case(value: &str) -> String {
    value
        .split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[allow(dead_code)]
fn preview_materialized_command(ledger: &CampaignLedger, template: &str) -> String {
    materialize_command(
        template,
        &ledger.config,
        Path::new("prompt.md"),
        "preview",
        Path::new("artifacts/preview"),
    )
}
