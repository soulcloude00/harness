#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use harness_core::{
    Agent, ApprovalDecision, Approver, CampaignLedger, CampaignStore, ContextBudget, ContextPlan,
    ContextSection, CurlTransport, EndpointPreset, GenerationRequest, LoopConfig, MetricDirection,
    ModelClient, ModelProfile, ModelRequest, OpenAiCompatibleClient, OpenAiCompatibleConfig,
    Permission, ProcessSandbox, RecordedOutcomes, ResearchMode, SandboxPolicy, SectionKind,
    SessionLog, ShellExecutor, StreamEvent, ToolCall, ToolRegistry, Transcript, builtin_profile,
    builtin_profiles, default_config, endpoint_presets, ingest_text, load_outcomes_file,
    load_predictions_file, load_tasks_file, markdown_report, materialize_command, read_source,
    render_agent_prompt, run_many, run_next, run_swebench, shell_tool_spec, source_brief,
    validate_config,
};

#[derive(Parser)]
#[command(name = "arh", version, about = "Measurement-first autonomous research harness", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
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
    /// Validate a campaign configuration and workspace.
    Doctor { path: PathBuf },
    /// Execute exactly one experiment iteration.
    Step { path: PathBuf },
    /// Execute multiple experiment iterations, stopping on a human-wait condition or max iterations.
    Run {
        path: PathBuf,
        #[arg(long, default_value_t = 1)]
        iterations: usize,
    },
    /// Print or write a Markdown research report.
    Report {
        path: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Ingest a text/markdown file, PDF (through pdftotext), URL (through curl), or stdin (`-`).
    Ingest {
        path: PathBuf,
        source: String,
        #[arg(long)]
        title: Option<String>,
    },
    /// Print the prompt that would be handed to an external research agent for the next iteration.
    Prompt { path: PathBuf },
    /// List built-in model capability profiles (context window, generation modes, caching, price).
    Models {
        /// Emit JSON instead of a human-readable listing.
        #[arg(long)]
        json: bool,
    },
    /// List built-in OpenAI-compatible endpoint presets and the env var each reads.
    Endpoints,
    /// Send one prompt to an endpoint and print the reply plus usage.
    Ask {
        #[command(flatten)]
        endpoint: EndpointArgs,
        /// Wire model id, e.g. `subq-savant-1.4-free`.
        #[arg(long)]
        model: String,
        /// Prompt text.
        prompt: String,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Capability profile id (see `arh models`).
        #[arg(long)]
        profile: Option<String>,
        /// Maximum output tokens (reasoning counts toward this on always-on models).
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
    },
    /// Interactive chat REPL with streaming output, a sandboxed shell tool, and session resume.
    Chat {
        #[command(flatten)]
        endpoint: EndpointArgs,
        /// Wire model id, e.g. `subq-savant-1.4-free`.
        #[arg(long)]
        model: String,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Capability profile id (see `arh models`).
        #[arg(long)]
        profile: Option<String>,
        /// Disable tools (plain chat).
        #[arg(long)]
        no_tools: bool,
        /// Maximum output tokens per turn.
        #[arg(long, default_value_t = 4096)]
        max_tokens: usize,
        /// Persist the session here and resume it on the next launch.
        #[arg(long)]
        session: Option<PathBuf>,
    },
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

/// Shared endpoint selection for commands that talk to a model.
#[derive(Clone, Debug, clap::Args)]
struct EndpointArgs {
    /// Endpoint preset name (see `arh endpoints`).
    #[arg(long, default_value = "opencode")]
    endpoint: String,
    /// Override the preset base URL, e.g. http://localhost:8080/v1.
    #[arg(long)]
    base_url: Option<String>,
    /// Override the API key environment variable.
    #[arg(long)]
    api_key_env: Option<String>,
    /// Send no Authorization header (local servers, keyless relays).
    #[arg(long)]
    keyless: bool,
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
    let cli = Cli::parse();
    match cli.command {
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
            endpoints();
            Ok(())
        }
        Commands::Ask {
            endpoint,
            model,
            prompt,
            system,
            profile,
            max_tokens,
        } => ask(
            &endpoint,
            &model,
            &prompt,
            system.as_deref(),
            profile.as_deref(),
            max_tokens,
        ),
        Commands::Chat {
            endpoint,
            model,
            system,
            profile,
            no_tools,
            max_tokens,
            session,
        } => chat(ChatOptions {
            endpoint,
            model,
            system,
            profile,
            no_tools,
            max_tokens,
            session,
        }),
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

fn endpoints() {
    for preset in endpoint_presets() {
        println!("{}  {}", preset.name, preset.base_url);
        println!(
            "  model: {}",
            preset.default_model.unwrap_or("<pass --model>")
        );
        println!(
            "  key:   {}",
            preset.api_key_env.unwrap_or("none (keyless)")
        );
    }
}

fn ask(
    endpoint: &EndpointArgs,
    model: &str,
    prompt: &str,
    system: Option<&str>,
    profile_id: Option<&str>,
    max_tokens: usize,
) -> Result<(), String> {
    let (base_url, api_key_env) = resolve_endpoint_args(endpoint)?;
    let profile = resolve_profile(profile_id)?;
    let mut config = OpenAiCompatibleConfig::new(base_url, model);
    if let Some(env) = api_key_env {
        config = config.with_api_key_env(env);
    }
    let mut client = OpenAiCompatibleClient::new(config, CurlTransport::default());

    let system = system.unwrap_or("You are a helpful assistant. Answer directly.");
    let context = ContextPlan::assemble(
        vec![
            ContextSection::new("system", SectionKind::Instructions, system),
            ContextSection::new("task", SectionKind::UserRequest, prompt),
        ],
        ContextBudget::for_profile(&profile, max_tokens),
    );
    let mut generation = GenerationRequest::autoregressive();
    generation.stop.max_tokens = max_tokens;
    let request = ModelRequest {
        profile: profile.clone(),
        generation,
        system: system.to_string(),
        task: prompt.to_string(),
        transcript: Transcript::new(),
        tools: Vec::new(),
        context,
    };
    let reply = client.complete(&request)?;
    println!("{}", reply.text);
    let cost = profile.cost(&reply.usage);
    eprintln!(
        "usage: input={} cached={} output={}{}",
        reply.usage.input_tokens,
        reply.usage.cache_read_tokens,
        reply.usage.output_tokens,
        cost.map_or_else(String::new, |cost| format!(" cost={:.6}", cost.total)),
    );
    Ok(())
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

fn absolutize(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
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

fn resolve_endpoint(name: &str) -> Result<EndpointPreset, String> {
    endpoint_presets()
        .into_iter()
        .find(|preset| preset.name == name)
        .ok_or_else(|| format!("unknown endpoint `{name}`; run `arh endpoints`"))
}

/// Resolve a preset plus CLI overrides into (base URL, optional key env var).
fn resolve_endpoint_args(args: &EndpointArgs) -> Result<(String, Option<String>), String> {
    let preset = resolve_endpoint(&args.endpoint)?;
    let base_url = args
        .base_url
        .clone()
        .unwrap_or_else(|| preset.base_url.to_string());
    let api_key_env = if args.keyless {
        None
    } else if let Some(env) = &args.api_key_env {
        Some(env.clone())
    } else {
        preset.api_key_env.map(str::to_string)
    };
    Ok((base_url, api_key_env))
}

fn resolve_profile(id: Option<&str>) -> Result<ModelProfile, String> {
    match id {
        Some(id) => {
            builtin_profile(id).ok_or_else(|| format!("unknown profile `{id}`; run `arh models`"))
        }
        None => builtin_profile("generic-autoregressive")
            .ok_or_else(|| "generic-autoregressive profile missing".to_string()),
    }
}

struct ChatOptions {
    endpoint: EndpointArgs,
    model: String,
    system: Option<String>,
    profile: Option<String>,
    no_tools: bool,
    max_tokens: usize,
    session: Option<PathBuf>,
}

fn chat(options: ChatOptions) -> Result<(), String> {
    let (base_url, api_key_env) = resolve_endpoint_args(&options.endpoint)?;
    let profile = resolve_profile(options.profile.as_deref())?;
    let mut config = OpenAiCompatibleConfig::new(&base_url, &options.model);
    if let Some(env) = api_key_env {
        config = config.with_api_key_env(env);
    }
    let mut client = OpenAiCompatibleClient::new(config, CurlTransport::default());

    let cwd = std::env::current_dir().map_err(|e| format!("current dir: {e}"))?;
    let mut tools = ToolRegistry::new();
    if !options.no_tools {
        tools.register(shell_tool_spec());
    }
    let mut executor = ShellExecutor::new(
        ProcessSandbox,
        cwd.clone(),
        SandboxPolicy {
            writable_roots: vec![cwd],
            timeout: std::time::Duration::from_secs(120),
            ..SandboxPolicy::default()
        },
    );
    let mut approver = ConsoleApprover;
    let mut session = match &options.session {
        Some(path) if path.exists() => SessionLog::load(path)?,
        _ => SessionLog::new(),
    };
    let system = options.system.clone().unwrap_or_else(|| {
        "You are a coding agent with a sandboxed shell tool. Be direct, use tools when they help, \
         and never claim a result you did not observe."
            .to_string()
    });
    let mut generation = GenerationRequest::autoregressive();
    generation.stop.max_tokens = options.max_tokens;
    let config = LoopConfig {
        reserve_output: options.max_tokens,
        ..LoopConfig::default()
    };

    println!(
        "chat: {} via {} | tools: {} | /exit to quit, /clear to reset, /cost for spend",
        options.model,
        base_url,
        if options.no_tools {
            "off"
        } else {
            "shell (asks first)"
        }
    );
    loop {
        print!("> ");
        io::stdout().flush().map_err(|e| format!("flush: {e}"))?;
        let mut line = String::new();
        if io::stdin()
            .read_line(&mut line)
            .map_err(|e| format!("read: {e}"))?
            == 0
        {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" => break,
            "/clear" => {
                session = SessionLog::new();
                println!("session cleared");
                continue;
            }
            "/cost" => {
                let usage = session.usage_totals();
                println!(
                    "session tokens {} | {}",
                    usage.total(),
                    profile.cost(&usage).map_or_else(
                        || "unpriced".to_string(),
                        |cost| format!("${:.6}", cost.total)
                    )
                );
                continue;
            }
            _ => {}
        }
        let prior_len = session.events.len();
        let run = {
            let mut sink = |event: &StreamEvent| {
                if let StreamEvent::TextDelta(text) = event {
                    print!("{text}");
                    let _ = io::stdout().flush();
                }
            };
            let mut agent = Agent::new(
                profile.clone(),
                config,
                &tools,
                &mut client,
                &mut executor,
                &mut approver,
            )
            .with_generation(generation.clone())
            .with_stream_sink(&mut sink);
            agent.resume(session.clone(), line, &system)
        };
        println!();
        for event in &run.session.events[prior_len..] {
            if let harness_core::EventKind::Error { message } = &event.kind {
                eprintln!("[error] {message}");
            }
        }
        session = run.session;
        if let Some(path) = &options.session {
            session.save(path)?;
        }
        eprintln!(
            "[session tokens {} | {}]",
            run.usage.total(),
            profile.cost(&run.usage).map_or_else(
                || "unpriced".to_string(),
                |cost| format!("${:.6}", cost.total)
            )
        );
    }
    Ok(())
}

struct ConsoleApprover;

impl Approver for ConsoleApprover {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        println!("\n[tool] {} {}", call.name, call.arguments);
        print!("allow? [y/N] ");
        let _ = io::stdout().flush();
        let mut answer = String::new();
        if io::stdin().read_line(&mut answer).is_err() {
            return ApprovalDecision::Rejected;
        }
        if matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            ApprovalDecision::Approved
        } else {
            ApprovalDecision::Rejected
        }
    }
}
