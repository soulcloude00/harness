//! Model-facing commands: `ask`, `chat`, `exec`, `replay`, and `tools`, plus the shared
//! endpoint/agent options and live event rendering that `swarm` reuses.

use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Args, ValueEnum};
use std::collections::BTreeMap;

use harness_core::{
    Agent, ApprovalDecision, Approver, AutoApprove, ContextBudget, DenyAsk, EndReason,
    EndpointSpec, Event, EventKind, GenerationRequest, HarnessConfig, LoopConfig, ModelProfile,
    Permission, PolicyApprover, PolicyRule, SessionLog, ShellBackend, StreamEvent, ToolCall,
    ToolProtocol, ToolRegistry, ToolRouter, ToolkitOptions, endpoint_presets, new_id,
};

/// Which endpoint and model to talk to. Without `--endpoint`, the saved user config
/// (`arh config`) applies, then the keyless `opencode-free` endpoint.
#[derive(Clone, Debug, Args)]
pub struct EndpointArgs {
    /// Endpoint preset (see `arh endpoints`): local, anthropic, openai, gemini, openrouter,
    /// ollama, opencode-free, demo, ...
    #[arg(long, env = "ARH_ENDPOINT")]
    pub endpoint: Option<String>,
    /// Wire model id; optional when the preset has a default.
    #[arg(long, env = "ARH_MODEL")]
    pub model: Option<String>,
    /// Override the preset base URL, e.g. http://localhost:8080/v1.
    #[arg(long, env = "ARH_BASE_URL")]
    pub base_url: Option<String>,
    /// Override the API key environment variable.
    #[arg(long)]
    pub api_key_env: Option<String>,
    /// Send no credentials (local servers, keyless relays).
    #[arg(long)]
    pub keyless: bool,
    /// Capability profile id (see `arh models`); inferred from the endpoint/model otherwise.
    #[arg(long)]
    pub profile: Option<String>,
}

/// Endpoint used when neither flags nor config pick one.
/// Delete per-run scratch folders (usage ledgers, context files) not touched for `max_age`.
/// Runs only ever write to their own folder, so anything this old is finished.
pub fn prune_stale(root: &Path, max_age: std::time::Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    let now = std::time::SystemTime::now();
    let mut removed = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let newest = std::fs::read_dir(&path)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|file| file.metadata().ok()?.modified().ok())
            .chain(entry.metadata().ok().and_then(|m| m.modified().ok()))
            .max();
        let stale = newest
            .and_then(|time| now.duration_since(time).ok())
            .is_some_and(|age| age > max_age);
        if stale && path.is_dir() && std::fs::remove_dir_all(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

pub const DEFAULT_ENDPOINT: &str = "opencode-free";

impl EndpointArgs {
    pub fn spec(&self) -> Result<EndpointSpec, String> {
        let spec = self.resolve(&crate::config::load())?;
        if let Some(warning) = spec.missing_key() {
            eprintln!("warning: {warning}");
        }
        Ok(spec)
    }

    /// Flags win; the saved config fills in only when no endpoint was named on the command line.
    pub fn resolve(&self, config: &crate::config::UserConfig) -> Result<EndpointSpec, String> {
        // Saved settings apply when no endpoint is named, or the saved one is named again.
        let use_config = config.endpoint.is_some()
            && (self.endpoint.is_none() || self.endpoint == config.endpoint);
        let pick = |flag: &Option<String>, saved: &Option<String>| {
            flag.clone()
                .or_else(|| if use_config { saved.clone() } else { None })
        };
        let endpoint = self
            .endpoint
            .clone()
            .or_else(|| config.endpoint.clone())
            .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string());
        let mut spec = EndpointSpec::resolve(
            &endpoint,
            pick(&self.model, &config.model).as_deref(),
            pick(&self.base_url, &config.base_url).as_deref(),
            pick(&self.api_key_env, &config.api_key_env).as_deref(),
            self.keyless,
        )?;
        if !self.keyless && self.api_key_env.is_none() {
            spec.api_key = config.key_for(&spec.endpoint);
        }
        // A sub-call inside the sandbox cannot read stored keys; the parent may hand one down.
        if spec.api_key.is_none()
            && !self.keyless
            && let Ok(key) = std::env::var("ARH_SUBCALL_KEY")
        {
            spec.api_key = Some(key);
        }
        crate::config::attach_chatgpt(&mut spec);
        Ok(spec)
    }

    pub fn profile(&self, spec: &EndpointSpec) -> Result<ModelProfile, String> {
        spec.profile(self.profile.as_deref())
    }
}

/// How `Ask`-permission tool calls are decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ApprovalMode {
    /// Ask a human for anything not covered by the rules (safe read-only commands pass).
    Ask,
    /// Approve everything except the built-in destructive-command deny list.
    Auto,
    /// Approve nothing that needs approval; read-only tools still run.
    Never,
}

/// Fixed at study start. The runtime directory is owned by the evaluator and
/// gets cleaned up with the study, outside the user's session archive.
#[derive(Clone, Debug)]
pub(crate) struct Evaluation {
    pub protected: Vec<PathBuf>,
    pub runtime: PathBuf,
    pub effort: Option<String>,
}

/// Agent loop and tool options shared by the UI, `-p`, `swarm`, and `evolve`.
#[derive(Clone, Debug, Args)]
pub struct AgentArgs {
    /// Workspace root the tools are confined to (default: current directory).
    #[arg(long, short = 'C')]
    pub workspace: Option<PathBuf>,
    /// Granted only by the top-level CLI or /cua, never by a harness.
    #[arg(skip)]
    pub cua: Option<crate::cua::Target>,
    /// System prompt override (default: the built-in coding prompt).
    #[arg(long)]
    pub system: Option<String>,
    /// Shell backend: auto (Seatbelt on macOS), seatbelt, process, or off.
    #[arg(long, default_value = "auto")]
    pub sandbox: String,
    /// Expose only read-only tools (no edits, writes, or shell).
    #[arg(long)]
    pub read_only: bool,
    /// Plain chat without any tools.
    #[arg(long)]
    pub no_tools: bool,
    /// Block network access for shell commands where the sandbox can enforce it.
    #[arg(long)]
    pub no_network: bool,
    /// Extra approval rules: `tool:regex` allows, `!tool:regex` denies. Repeatable.
    #[arg(long = "allow", value_name = "RULE")]
    pub rules: Vec<String>,
    /// Harness to run: `flow` (default: the model decides; one bash tool, meter,
    /// self-managed context), `guided` (typed tools, prescriptive prompt), or a JSON config.
    /// `freehand` is the old name of `flow`.
    #[arg(long, env = "ARH_HARNESS")]
    pub harness: Option<String>,
    /// Maximum model turns per task (default: the harness's).
    #[arg(long)]
    pub max_turns: Option<usize>,
    /// Stop when the run's priced cost reaches this many dollars.
    #[arg(long)]
    pub max_cost: Option<f64>,
    /// Maximum output tokens per model call (default: the harness's).
    #[arg(long)]
    pub max_tokens: Option<usize>,
    /// Default shell command timeout in seconds (default: the harness's).
    #[arg(long)]
    pub timeout: Option<u64>,
    /// With --print: before finishing, a second agent re-derives the key results from scratch
    /// and the run must reconcile any disagreement. Costs up to one more run.
    #[arg(long)]
    pub cross_check: bool,
    /// With --print: the run's wall-clock budget in seconds (e.g. a benchmark's agent
    /// timeout). The model is told it, and how much is left when it tries to finish.
    #[arg(long, value_name = "SECS")]
    pub time_limit: Option<u64>,
    /// The project whose memory this agent reads, when it runs in a copy of the workspace
    /// (swarm builders). Defaults to the workspace itself.
    #[arg(skip)]
    pub memory_root: Option<PathBuf>,
    /// Evaluation only. Keep the study and suite out of sandboxed commands and
    /// do not inherit personal hooks, skills, memory, or sub-call keys.
    #[arg(skip)]
    pub evaluation: Option<Evaluation>,
}

impl Default for AgentArgs {
    fn default() -> Self {
        Self {
            workspace: None,
            cua: None,
            system: None,
            sandbox: "auto".into(),
            read_only: false,
            no_tools: false,
            no_network: false,
            rules: Vec::new(),
            harness: None,
            max_turns: None,
            max_cost: None,
            max_tokens: None,
            timeout: None,
            cross_check: false,
            time_limit: None,
            memory_root: None,
            evaluation: None,
        }
    }
}

/// How deep sub-calls may nest (`arh -p` inside `arh -p` ...).
pub const MAX_DEPTH: usize = 3;

/// This process's sub-call depth, from `ARH_DEPTH`.
pub fn current_depth() -> usize {
    std::env::var("ARH_DEPTH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

/// Refuse to start when sub-calls have nested too deep.
pub fn check_depth() -> Result<(), String> {
    let depth = current_depth();
    if depth > MAX_DEPTH {
        return Err(format!(
            "sub-call depth {depth} exceeds the limit of {MAX_DEPTH}; solve this level directly"
        ));
    }
    Ok(())
}

/// Everything an agent run needs, built from the harness config.
pub struct Prepared {
    pub harness: HarnessConfig,
    pub tools: ToolRegistry,
    pub executor: ToolRouter<'static>,
    pub system: String,
    pub loop_config: LoopConfig,
    pub generation: GenerationRequest,
    /// Editable context file (self-managed context), if the harness uses one.
    pub context_file: Option<PathBuf>,
    /// Ledger that sub-calls append their usage to.
    pub ledger: PathBuf,
    /// The harness's script hooks, if it has any.
    pub hooks: Option<harness_core::PluginRuntime<Box<dyn harness_core::Sandbox + Send>>>,
}

impl AgentArgs {
    /// The memory archive for an agent working in `root`.
    pub fn archive_dir(&self, root: &Path) -> PathBuf {
        if current_depth() > 0
            && let Some(dir) = std::env::var_os("ARH_ARCHIVE")
        {
            return PathBuf::from(dir);
        }
        crate::config::project_sessions(self.memory_root.as_deref().unwrap_or(root))
    }

    pub fn workspace(&self) -> Result<PathBuf, String> {
        let path = match &self.workspace {
            Some(path) => absolutize(path),
            None => std::env::current_dir().map_err(|e| format!("current dir: {e}"))?,
        };
        path.canonicalize()
            .map_err(|e| format!("workspace {}: {e}", path.display()))
    }

    /// The harness config with command-line overrides applied.
    /// The harness to run: `--harness`, else the one adopted for this model, else `flow`
    /// (or `guided` when there is no shell for flow's single tool).
    pub fn harness_spec(&self, spec: &EndpointSpec) -> String {
        if let Some(harness) = &self.harness {
            return harness.clone();
        }
        let saved = crate::config::load();
        match saved
            .harness
            .get(&crate::config::harness_key(&spec.endpoint, &spec.model))
        {
            Some(chosen) if HarnessConfig::load(chosen).is_ok() => chosen.clone(),
            // Flow's one tool is the shell; without one, the typed tools are all there is.
            _ if !self.supports_flow() => "guided".to_string(),
            _ => "flow".to_string(),
        }
    }

    pub(crate) fn supports_flow(&self) -> bool {
        !self.read_only && !matches!(self.sandbox.as_str(), "off" | "none")
    }

    /// The harness config with command-line overrides applied.
    pub fn harness_config(&self, spec: &EndpointSpec) -> Result<HarnessConfig, String> {
        self.apply_overrides(HarnessConfig::load(&self.harness_spec(spec))?)
    }

    fn apply_overrides(&self, mut config: HarnessConfig) -> Result<HarnessConfig, String> {
        if let Some(system) = &self.system {
            config.system_prompt = Some(system.clone());
        }
        if let Some(turns) = self.max_turns {
            config.max_turns = turns.max(1);
        }
        if let Some(tokens) = self.max_tokens {
            config.max_tokens = tokens;
        }
        if let Some(timeout) = self.timeout {
            config.shell_timeout_secs = timeout.max(1);
        }
        if current_depth() >= MAX_DEPTH {
            config.decomposition = false;
        }
        config.validate()?;
        Ok(config)
    }

    /// Build tools, prompt, loop settings, and the sub-call environment for one agent.
    pub fn prepare(&self, root: &Path, spec: &EndpointSpec) -> Result<Prepared, String> {
        let desktop = self.cua.as_ref().filter(|_| {
            !self.no_tools
                && self.evaluation.is_none()
                && self.memory_root.is_none()
                && current_depth() == 0
        });
        // A view-only desktop must not inherit a shell, plugin, skill or
        // delegation route which could independently drive the same sandbox.
        let desktop_only = desktop.is_some_and(|target| target.desktop_only(self.read_only));
        let mut harness = if desktop_only {
            self.apply_overrides(crate::cua::desktop_harness())?
        } else {
            self.harness_config(spec)?
        };
        // Sub-calls run inside the sandbox, which cannot read stored keys. Share the key only
        // when the user opted in; otherwise don't advertise sub-calls that would fail.
        let isolated = self.evaluation.is_some() || desktop_only;
        let saved = if isolated {
            harness.decomposition = false;
            harness.memory = false;
            crate::config::UserConfig::default()
        } else {
            crate::config::load()
        };
        let key = spec.api_key.clone().or_else(|| {
            spec.api_key_env
                .as_deref()
                .and_then(|name| std::env::var(name).ok())
        });
        let shared_key = key.filter(|_| saved.share_key_with_subcalls);
        // ChatGPT plan usage: a sub-call gets a short-lived access token, never the refresh
        // token, and only when the user allowed sharing.
        let chatgpt = spec.protocol == harness_core::Protocol::ChatGpt;
        let chatgpt_token = (chatgpt && saved.share_key_with_subcalls)
            .then(|| {
                harness_core::chatgpt_auth::ChatGptTokens::new(crate::config::chatgpt_auth_path())
                    .access_token()
                    .ok()
            })
            .flatten();
        let needs_key = spec.api_key.is_some() || spec.api_key_env.is_some() || chatgpt;
        if needs_key && shared_key.is_none() && chatgpt_token.is_none() {
            harness.decomposition = false;
        }
        let live_root = self.evaluation.as_ref().map_or_else(
            || crate::config::data_dir().join("live"),
            |run| run.runtime.clone(),
        );
        if !isolated && current_depth() == 0 {
            prune_stale(&live_root, std::time::Duration::from_secs(3 * 24 * 3600));
        }
        let live = live_root.join(new_id("run"));
        std::fs::create_dir_all(&live).map_err(|e| format!("create {}: {e}", live.display()))?;
        let ledger = live.join("usage.jsonl");
        let context_file =
            (harness.self_managed_context && !self.no_tools).then(|| live.join("context.json"));
        let mut env = BTreeMap::new();
        env.insert("ARH_DEPTH".to_string(), (current_depth() + 1).to_string());
        if !isolated {
            env.insert("ARH_USAGE_FILE".to_string(), ledger.display().to_string());
        }
        // Fusion: sub-calls run on the sidekick model when one is set.
        let sidekick = saved
            .sidekick
            .as_deref()
            .and_then(|key| key.split_once('/'))
            .map(|(endpoint, model)| (endpoint.to_string(), model.to_string()));
        match &sidekick {
            Some((endpoint, model)) => {
                env.insert("ARH_ENDPOINT".to_string(), endpoint.clone());
                env.insert("ARH_MODEL".to_string(), model.clone());
                if endpoint == &spec.endpoint {
                    env.insert("ARH_BASE_URL".to_string(), spec.base_url.clone());
                }
            }
            None if isolated => {}
            None => {
                env.insert("ARH_ENDPOINT".to_string(), spec.endpoint.clone());
                env.insert("ARH_MODEL".to_string(), spec.model.clone());
                env.insert("ARH_BASE_URL".to_string(), spec.base_url.clone());
            }
        }
        if let Some(file) = &context_file {
            env.insert("ARH_CONTEXT".to_string(), file.display().to_string());
        }
        if let Some(key) = &shared_key {
            env.insert("ARH_SUBCALL_KEY".to_string(), key.clone());
        }
        if let Some(token) = &chatgpt_token {
            env.insert("ARH_CHATGPT_ACCESS_TOKEN".to_string(), token.clone());
        }
        // Sub-calls inherit their parent's archive; otherwise it's this project's sessions.
        let archive = (harness.memory && !isolated).then(|| self.archive_dir(root));
        if let Some(dir) = &archive {
            env.insert("ARH_ARCHIVE".to_string(), dir.display().to_string());
        }
        let mut read_deny = crate::config::secret_paths();
        if let Some(run) = &self.evaluation {
            read_deny.extend(run.protected.iter().cloned());
        }
        let (mut tools, mut executor) = if self.no_tools || desktop_only {
            (ToolRegistry::new(), ToolRouter::new())
        } else {
            // An unrecognized local model gets the generic profile. Its
            // nominal window is not the server's configured context size.
            // Start with a small page and let the model request more.
            let window = spec.profile(None).map_or(0, |p| {
                if spec.endpoint == "local" && p.id == "generic-autoregressive" {
                    0
                } else {
                    p.context_window
                }
            });
            let options = ToolkitOptions {
                shell: ShellBackend::parse(&self.sandbox)?,
                shell_timeout: Duration::from_secs(harness.shell_timeout_secs),
                read_lines: harness_core::toolkit::read_lines_for_window(window),
                read_deny: read_deny.clone(),
                allow_network: !self.no_network,
                read_only: self.read_only,
                memory_dir: archive.clone(),
                ..ToolkitOptions::default()
            };
            harness.toolkit(root, &options, &env, std::slice::from_ref(&live))?
        };
        let mut system = if desktop_only {
            harness.system_prompt.clone().unwrap_or_default()
        } else {
            harness.system_prompt(root)
        };
        if self.no_network && (tools.get("shell").is_some() || tools.get("bash").is_some()) {
            system.push_str(
                "\n\nRun workspace commands offline. Use existing tools and standard libraries. \
                 If a dependency is missing, try a local alternative. Avoid downloads, system \
                 installs and changes to system permissions.",
            );
        }
        if let Some(target) = desktop {
            executor = crate::cua::attach(
                target,
                &spec.model,
                self.read_only,
                &mut tools,
                executor,
                &mut system,
            )?;
        }
        // Skills (SKILL.md folders, the format other agents use): listed here, loaded on demand.
        if !self.no_tools && !isolated {
            let skills =
                harness_core::skills::discover(root, crate::config::user_home().as_deref());
            let guided = harness.mode == harness_core::HarnessMode::Guided;
            // About 3% of the window (4 chars a token), so a big skill library can't crowd
            // out the work on a small model.
            let window = spec.profile(None).map_or(32_000, |p| p.context_window);
            let budget = (window * 4 * 3 / 100).clamp(2_000, 24_000);
            if let Some(text) = harness_core::skills::prompt(&skills, guided, budget) {
                system.push_str("\n\n");
                system.push_str(&text);
            }
            if guided && !skills.is_empty() && tools.get("skill").is_none() {
                tools.register(harness_core::skills::tool_spec());
                executor = executor.route(["skill"], harness_core::skills::SkillTool { skills });
            }
        }
        if let Some(dir) = &archive
            && !self.no_tools
        {
            let sessions = harness_core::memory::session_files(dir).len();
            if sessions > 0 {
                system.push_str("\n\n");
                system.push_str(&harness_core::memory_note(
                    dir,
                    sessions,
                    tools.get("recall").is_some(),
                ));
            }
        }
        if let Some((_, model)) = &sidekick
            && harness.decomposition
        {
            system.push_str(&format!(
                "\n\nFusion: `arh -p` sub-calls run on {model}, a cheaper sidekick model. Delegate \
                 legwork to it (reading, summarising, searching, routine edits) and keep the \
                 decisions yourself."
            ));
        }
        let shell = ShellBackend::parse(&self.sandbox)?;
        let mut hooks = harness.plugin_runtime(
            root,
            &ToolkitOptions {
                shell,
                allow_network: !self.no_network,
                read_deny,
                ..ToolkitOptions::default()
            },
            &env,
            std::slice::from_ref(&live),
            live.join("hooks"),
            // Hooks people already wrote for Claude Code (and arh's own hooks.json).
            if isolated {
                harness_core::claude_hooks::HookSet::default()
            } else {
                harness_core::claude_hooks::HookSet::load(
                    root,
                    crate::config::user_home().as_deref(),
                )
            },
        )?;
        if let Some(text) = hooks.as_mut().and_then(|runtime| runtime.bootstrap()) {
            system.push_str("\n\n");
            system.push_str(&text);
        }
        let loop_config = LoopConfig {
            max_cost: self.max_cost,
            ..harness.loop_config()
        };
        let mut generation = GenerationRequest::autoregressive();
        generation.stop.max_tokens = harness.max_tokens;
        generation.sampling.reasoning_effort = match &self.evaluation {
            Some(run) => run.effort.clone(),
            None => saved
                .effort
                .get(&crate::config::harness_key(&spec.endpoint, &spec.model))
                .cloned(),
        };
        // Without this, adapters never send tool schemas and the model cannot call anything.
        if !tools.is_empty() {
            generation.tool_protocol = ToolProtocol::NativeJson;
        }
        Ok(Prepared {
            harness,
            tools,
            executor,
            system,
            loop_config,
            generation,
            context_file,
            ledger,
            hooks,
        })
    }

    /// Wrap `fallback` in the rule-based policy: destructive commands are always denied, safe
    /// read-only shell pipelines always pass, user rules apply, and the rest goes to `fallback`.
    pub fn policy<A: Approver>(&self, fallback: A) -> Result<PolicyApprover<A>, String> {
        let mut policy = PolicyApprover::new(fallback);
        for rule in &self.rules {
            policy = policy.with_rule(PolicyRule::parse(rule)?);
        }
        Ok(policy)
    }
}

/// Approver for an [`ApprovalMode`], with a console prompt for `Ask`.
pub fn mode_approver(mode: ApprovalMode) -> Box<dyn Approver> {
    match mode {
        ApprovalMode::Ask => Box::new(ConsoleApprover),
        ApprovalMode::Auto => Box::new(AutoApprove),
        ApprovalMode::Never => Box::new(DenyAsk),
    }
}

/// Prompts on the terminal. Fails closed when stdin is not interactive.
pub struct ConsoleApprover;

impl Approver for ConsoleApprover {
    fn approve(&mut self, call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        if !io::stdin().is_terminal() {
            eprintln!(
                "  ✗ {} needs approval but stdin is not a terminal; rejected (use --approve auto)",
                call.name
            );
            return ApprovalDecision::Rejected;
        }
        eprint!(
            "\n  ? allow {} {} [y/N] ",
            call.name,
            if call.name == "computer" {
                format!("{} · shares the resulting screen", call.arguments)
            } else if call.name == "replace_lines" {
                call.arguments.to_string()
            } else {
                describe_call(&call.name, &call.arguments)
            }
        );
        let _ = io::stderr().flush();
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

/// One-line human description of a tool call's arguments.
pub fn describe_call(tool: &str, arguments: &serde_json::Value) -> String {
    let field = |name: &str| arguments.get(name).and_then(serde_json::Value::as_str);
    let text = match tool {
        "shell" | "bash" => field("command").map(str::to_string),
        "computer_screenshot" => Some(match crate::cua::screenshot_delay(arguments) {
            Ok(0) => "share the sandbox screen with the model".into(),
            Ok(ms) => format!("wait {ms} ms, then share the sandbox screen with the model"),
            Err(_) => "invalid screenshot request".into(),
        }),
        "computer" => Some(crate::cua::input_summary(arguments)),
        "read_file" => {
            field("path").map(
                |path| match (arguments.get("offset"), arguments.get("limit")) {
                    (Some(offset), Some(limit)) => format!("{path} @{offset}+{limit}"),
                    (Some(offset), None) => format!("{path} @{offset}"),
                    _ => path.to_string(),
                },
            )
        }
        "replace_lines" => field("path").map(|path| {
            let start = &arguments["start_line"];
            let end = arguments.get("end_line").unwrap_or(start);
            if start == end {
                format!("{path}:{start}")
            } else {
                format!("{path}:{start}–{end}")
            }
        }),
        "write_file" | "edit_file" | "list_dir" => field("path").map(str::to_string),
        "glob" => field("pattern").map(str::to_string),
        "grep" => field("pattern").map(|pattern| match field("path") {
            Some(path) => format!("/{pattern}/ in {path}"),
            None => format!("/{pattern}/"),
        }),
        "todo_write" => arguments
            .get("todos")
            .and_then(serde_json::Value::as_array)
            .map(|todos| format!("{} item(s)", todos.len())),
        _ => None,
    };
    clip(
        &text
            .unwrap_or_else(|| arguments.to_string())
            .replace('\n', " ⏎ "),
        160,
    )
}

/// Clip to `max` characters with an ellipsis.
pub fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// First few non-empty lines of a tool result, for compact display.
pub fn result_preview(output: &str, lines: usize) -> String {
    let kept: Vec<&str> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .take(lines)
        .collect();
    let total = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count();
    let mut text = kept
        .iter()
        .map(|line| clip(line, 140))
        .collect::<Vec<_>>()
        .join("\n");
    if total > lines {
        text.push_str(&format!("\n… {} more line(s)", total - lines));
    }
    text
}

/// Renders session events as they happen. Assistant text is streamed separately, so replies are
/// not printed again here.
pub struct EventPrinter {
    pub streamed: bool,
    pub verbose: bool,
}

impl EventPrinter {
    pub fn print(&self, event: &Event) {
        match &event.kind {
            EventKind::ModelReply { text, .. } if !self.streamed && !text.is_empty() => {
                println!("{text}");
            }
            EventKind::ToolCall {
                tool, arguments, ..
            } => {
                eprintln!("\n  ⏺ {tool} {}", describe_call(tool, arguments));
            }
            EventKind::ToolResult {
                tool, ok, output, ..
            } => {
                let lines = if self.verbose { 40 } else { 4 };
                let failed = !ok
                    || harness_core::sandbox::command_status(tool, output)
                        .is_some_and(|code| code != "0");
                let mark = if failed { "✗" } else { "⎿" };
                for (index, line) in result_preview(output, lines).lines().enumerate() {
                    let lead = if index == 0 { mark } else { " " };
                    eprintln!("    {lead} {line}");
                }
                if !ok && tool.is_empty() {
                    eprintln!();
                }
            }
            EventKind::Approval {
                tool,
                decision: ApprovalDecision::Rejected,
                ..
            } => eprintln!("  ✗ {tool} rejected"),
            EventKind::LoopGuard { tool, repeats, .. } => {
                eprintln!("  ↻ loop guard: {tool} repeated {repeats}x, refused");
            }
            EventKind::Nudge { reason, .. } => {
                eprintln!("  ↺ harness: {}", reason.replace('_', " "))
            }
            EventKind::Compaction {
                action, reclaims, ..
            } => eprintln!("  ⇣ compaction: {action} (~{reclaims} tokens)"),
            EventKind::Error { message } => eprintln!("  ! {}", clip(message, 300)),
            _ => {}
        }
    }
}

/// Add this run (and its own sub-calls) to the parent agent's usage ledger, if there is one.
pub fn report_usage_to_parent(session: &SessionLog, own_ledger: &Path) {
    let Ok(parent) = std::env::var("ARH_USAGE_FILE") else {
        return;
    };
    let mut report = session.usage_report();
    report.merge(harness_core::read_usage_report(own_ledger));
    harness_core::append_usage_report(Path::new(&parent), &report);
}

pub fn end_label(end: EndReason) -> &'static str {
    match end {
        EndReason::Completed => "completed",
        EndReason::MaxTurns => "turn limit",
        EndReason::BudgetExhausted => "spend cap",
        EndReason::Interrupted => "interrupted",
        EndReason::Error => "error",
    }
}

pub fn usage_line(profile: &ModelProfile, session: &SessionLog) -> String {
    let report = session.usage_report();
    let usage = report.usage;
    let cost = if report.incomplete {
        "incomplete usage".to_string()
    } else {
        profile.cost(&usage).map_or_else(
            || "unpriced".to_string(),
            |cost| format!("${:.4}", cost.total),
        )
    };
    format!(
        "tokens in {} (cached {}) · out {} · tools {} · {cost}",
        usage.total_input(),
        usage.cache_read_tokens,
        usage.output_tokens,
        session.tool_call_count()
    )
}

// ── print (headless) ─────────────────────────────────────────────────

/// `arh -p`: run one task headless to completion and print the result. Piped stdin is
/// appended as input (clipped to fit the window, so every call stays in-distribution). With
/// `--no-tools` this is a single bounded model call: the sub-call primitive agents use from the
/// shell to decompose work. Returns whether the run completed.
/// Largest input one `--map` item may send, in characters.
const MAP_ITEM_CHARS: usize = 400_000;

/// `arh -p --map "question"`: the same call over every stdin line, `jobs` at a time, like RLM's
/// `llm_batch`. Each item re-runs this command (same flags, without `--map`) with the item as
/// stdin, so depth limits, endpoint settings, and usage accounting apply unchanged.
pub fn map(jobs: usize, json: bool) -> Result<bool, String> {
    use std::io::{BufRead, Read, Write};
    check_depth()?;
    if io::stdin().is_terminal() {
        return Err("--map reads items from stdin: one file path or text per line".into());
    }
    let items: Vec<String> = io::stdin()
        .lock()
        .lines()
        .map_while(Result::ok)
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
        .collect();
    if items.is_empty() {
        return Err("--map got no items on stdin".into());
    }
    if items.len() > 500 {
        return Err(format!("--map got {} items; the limit is 500", items.len()));
    }
    let exe = std::env::current_exe().map_err(|e| format!("locate arh: {e}"))?;
    // Same flags minus --map/--jobs; the prompt stays where it was.
    let mut args: Vec<String> = Vec::new();
    let mut raw = std::env::args().skip(1);
    while let Some(arg) = raw.next() {
        match arg.as_str() {
            "--map" => {}
            "--jobs" => {
                raw.next();
            }
            _ if arg.starts_with("--jobs=") => {}
            _ => args.push(arg),
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<(bool, String)>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let printed = std::sync::Mutex::new(0usize);
    let emit = || {
        // Print in input order as soon as each prefix is complete.
        let mut done = printed.lock().unwrap_or_else(|e| e.into_inner());
        while *done < items.len() {
            let slot = results[*done].lock().unwrap_or_else(|e| e.into_inner());
            let Some((ok, answer)) = slot.as_ref() else {
                break;
            };
            let item = &items[*done];
            let mut out = io::stdout().lock();
            if json {
                let line = serde_json::json!({"item": item, "ok": ok, "answer": answer});
                let _ = writeln!(out, "{line}");
            } else {
                let mark = if *ok { "" } else { " (failed)" };
                let _ = writeln!(
                    out,
                    "=== {item}{mark} ===
{}
",
                    answer.trim_end()
                );
            }
            let _ = out.flush();
            drop(slot);
            *done += 1;
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, 16).min(items.len()) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    let input = match std::fs::File::open(item) {
                        Ok(mut file) if Path::new(item).is_file() => {
                            let mut text = String::new();
                            match file.read_to_string(&mut text) {
                                Ok(_) => {
                                    if text.chars().count() > MAP_ITEM_CHARS {
                                        let cut: String =
                                            text.chars().take(MAP_ITEM_CHARS).collect();
                                        format!("{cut}\n[truncated at {MAP_ITEM_CHARS} characters]")
                                    } else {
                                        text
                                    }
                                }
                                Err(error) => format!("(could not read {item}: {error})"),
                            }
                        }
                        _ => item.clone(),
                    };
                    let outcome = run_item(&exe, &args, &input);
                    *results[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
                    emit();
                }
            });
        }
    });
    Ok(results.iter().all(|slot| {
        slot.lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|(ok, _)| *ok))
            .unwrap_or(false)
    }))
}

fn run_item(exe: &Path, args: &[String], input: &str) -> (bool, String) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let child = Command::new(exe)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(child) => child,
        Err(error) => return (false, format!("could not start arh: {error}")),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let input = input.to_string();
        // Write from a thread so a large input can't deadlock against a full stdout pipe.
        std::thread::spawn(move || {
            let _ = stdin.write_all(input.as_bytes());
        });
    }
    match child.wait_with_output() {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if output.status.success() {
                (true, stdout)
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let reason = stderr
                    .lines()
                    .rev()
                    .find(|line| !line.trim().is_empty())
                    .unwrap_or("failed");
                (
                    false,
                    if stdout.is_empty() {
                        reason.to_string()
                    } else {
                        stdout
                    },
                )
            }
        }
        Err(error) => (false, format!("arh failed: {error}")),
    }
}

pub fn print(
    endpoint: &EndpointArgs,
    agent: &AgentArgs,
    prompt: &str,
    approve: ApprovalMode,
    session_path: Option<&Path>,
    json: bool,
    verbose: bool,
) -> Result<bool, String> {
    use std::io::Read;
    check_depth()?;
    let spec = endpoint.spec()?;
    let profile = endpoint.profile(&spec)?;
    let mut piped = String::new();
    if !io::stdin().is_terminal() {
        io::stdin()
            .read_to_string(&mut piped)
            .map_err(|e| format!("read stdin: {e}"))?;
    }
    if prompt.trim().is_empty() && piped.trim().is_empty() {
        return Err("nothing to do: pass a prompt, e.g. arh -p \"fix the failing test\"".into());
    }
    let room = ContextBudget::for_profile(&profile, 8_192)
        .input_limit()
        .saturating_sub(4_096)
        * 3
        / 4;
    if harness_core::estimate_tokens(&piped) > room {
        piped = harness_core::truncate_middle(&piped, room);
        eprintln!("note: piped input was clipped to fit the model window");
    }
    let task = if piped.trim().is_empty() {
        prompt.to_string()
    } else if prompt.trim().is_empty() {
        piped
    } else {
        format!("{prompt}\n\n<input>\n{piped}\n</input>")
    };
    let task = task.as_str();
    let root = agent.workspace()?;
    let Prepared {
        harness,
        tools,
        mut executor,
        mut system,
        mut loop_config,
        generation,
        context_file,
        ledger,
        mut hooks,
    } = agent.prepare(&root, &spec)?;
    // Desktop tools refresh the screen after every action. A generic coding
    // finish check can prompt another input after the task is already complete.
    let desktop_only = agent
        .cua
        .as_ref()
        .is_some_and(|t| t.desktop_only(agent.read_only));
    // A repair harness already asks about missing evidence. Preserve an explicit
    // generic check, and keep the usual check if the repair tools are unavailable.
    loop_config.finish_check = !desktop_only
        && !tools.is_empty()
        && (loop_config.finish_check || !loop_config.edit_guidance || tools.get("shell").is_none());
    if let Some(secs) = agent.time_limit.filter(|_| !tools.is_empty()) {
        loop_config.time_limit_secs = Some(secs);
        system.push_str(&format!(
            "\n\nTime: you have about {} of wall-clock time for this task. The run is stopped \
             when it runs out, and whatever is on disk then is what counts: keep a working \
             deliverable in place as you go. Don't finish early while a requirement is unmet and \
             time remains.",
            harness_core::agent_loop::human_duration(secs)
        ));
    }
    let mut approver = agent.policy(mode_approver(approve))?;
    let mut client = spec.client();
    let session = match session_path {
        Some(path) if path.exists() => SessionLog::load(path)?,
        _ => SessionLog::new(),
    };
    if !json && !tools.is_empty() {
        eprintln!(
            "arh: {} · {} harness · {} tool(s) · workspace {}",
            spec.describe(),
            harness.name,
            tools.len(),
            root.display()
        );
    }
    let printer = EventPrinter {
        streamed: !json,
        verbose,
    };
    let mut review =
        |answer: &str| crate::crosscheck::review(endpoint, agent, task, answer, approve, json);
    let run = {
        let mut sink = |event: &StreamEvent| {
            if let StreamEvent::TextDelta(text) = event {
                print!("{text}");
                let _ = io::stdout().flush();
            }
        };
        let mut observe = |event: &Event| {
            if json {
                if let Ok(line) = serde_json::to_string(event) {
                    println!("{line}");
                }
            } else {
                printer.print(event);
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
        .with_observer(&mut observe)
        .with_usage_ledger(ledger.clone());
        if let Some(file) = context_file {
            agent_loop = agent_loop.with_context_file(file);
        }
        if let Some(runtime) = hooks.as_mut() {
            agent_loop = agent_loop.with_hooks(runtime);
        }
        if agent.cross_check && !tools.is_empty() {
            agent_loop = agent_loop.with_review(&mut review);
        }
        if !json {
            agent_loop = agent_loop.with_stream_sink(&mut sink);
        }
        if let Some(path) = session_path {
            agent_loop = agent_loop.with_archive(path.to_path_buf());
        }
        agent_loop.resume(session, task, &system)
    };
    if let Some(path) = session_path {
        harness_core::save_session(&run.session, path)?;
    }
    report_usage_to_parent(&run.session, &ledger);
    if !json {
        println!();
    }
    if !json && !tools.is_empty() {
        eprintln!(
            "[{} after {} turn(s) · {}]",
            end_label(run.end),
            run.turns,
            usage_line(&profile, &run.session)
        );
    }
    Ok(run.end == EndReason::Completed)
}

// ── replay ───────────────────────────────────────────────────────────

/// Print a session log as a readable timeline with totals.
pub fn replay(path: &Path, profile_id: Option<&str>, verbose: bool) -> Result<(), String> {
    let session = SessionLog::load(path)?;
    let printer = EventPrinter {
        streamed: false,
        verbose,
    };
    let mut model = String::from("unknown");
    let mut errors = 0usize;
    let mut turns = 0usize;
    let mut end = None;
    for event in &session.events {
        match &event.kind {
            EventKind::SessionStarted { model: id, .. } => {
                model = id.clone();
                println!("── session started · {id}");
            }
            EventKind::SessionResumed { from_seq } => println!("── resumed after #{from_seq}"),
            EventKind::UserMessage { text } => println!("\n› {}", clip(text, 400)),
            EventKind::TurnStarted { turn } => turns = turns.max(*turn),
            EventKind::ModelRequest {
                context_tokens,
                cacheable_prefix_tokens,
                ..
            } if verbose => println!(
                "  · request {context_tokens} tokens ({cacheable_prefix_tokens} cacheable prefix)"
            ),
            EventKind::Error { .. } => {
                errors += 1;
                printer.print(event);
            }
            EventKind::SessionFinished { reason, .. } => {
                end = Some(*reason);
                println!("── {}", end_label(*reason));
            }
            _ => printer.print(event),
        }
    }
    let profile = harness_core::builtin_profile(profile_id.unwrap_or(&model))
        .or_else(|| harness_core::builtin_profile("generic-autoregressive"))
        .ok_or("generic profile missing")?;
    println!(
        "\n{} events · {turns} turn(s) · {errors} error(s) · last end: {} · {}",
        session.len(),
        end.map_or("unfinished", end_label),
        usage_line(&profile, &session)
    );
    Ok(())
}

// ── tools / endpoints ────────────────────────────────────────────────

pub fn list_tools(agent: &AgentArgs) -> Result<(), String> {
    let root = agent.workspace()?;
    let spec = EndpointSpec::resolve("demo", None, None, None, true)?;
    let prepared = agent.prepare(&root, &spec)?;
    let tools = prepared.tools;
    println!(
        "harness: {} ({:?})",
        prepared.harness.name, prepared.harness.mode
    );
    println!("{} tool(s), workspace {}", tools.len(), root.display());
    println!("schema prompt ≈ {} tokens\n", tools.schema_tokens());
    for spec in tools.specs() {
        println!(
            "{:<11} {:<6} {:<9} {}",
            spec.name,
            format!("{:?}", spec.permission).to_lowercase(),
            if spec.read_only {
                "read-only"
            } else {
                "writes"
            },
            spec.description
        );
    }
    Ok(())
}

pub fn endpoints() {
    for preset in endpoint_presets() {
        println!(
            "{:<14} {:<18} {}",
            preset.name,
            preset.protocol.label(),
            preset.base_url
        );
        println!(
            "  model: {:<24} key: {}",
            preset.default_model.unwrap_or("<pass --model>"),
            preset.api_key_env.unwrap_or("none (keyless)")
        );
    }
}

pub fn absolutize(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn prunes_only_stale_run_folders() {
        let root = std::env::temp_dir().join(format!("arh-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("fresh")).unwrap();
        std::fs::write(root.join("fresh/usage.jsonl"), "").unwrap();
        assert_eq!(
            super::prune_stale(&root, std::time::Duration::from_secs(3600)),
            0
        );
        assert!(root.join("fresh").exists());
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(
            super::prune_stale(&root, std::time::Duration::from_millis(1)),
            1
        );
        assert!(!root.join("fresh").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn describes_calls_compactly() {
        assert_eq!(
            describe_call("shell", &json!({"command": "ls\n-la"})),
            "ls ⏎ -la"
        );
        assert_eq!(
            describe_call(
                "read_file",
                &json!({"path": "a.rs", "offset": 10, "limit": 5})
            ),
            "a.rs @10+5"
        );
        assert_eq!(
            describe_call("grep", &json!({"pattern": "fn main", "path": "src"})),
            "/fn main/ in src"
        );
        assert_eq!(
            describe_call("todo_write", &json!({"todos": [1, 2]})),
            "2 item(s)"
        );
        assert_eq!(describe_call("mystery", &json!({"x": 1})), r#"{"x":1}"#);
        assert_eq!(clip("abcdef", 4), "abc…");
    }

    #[test]
    fn previews_results() {
        let output = "a\n\nb\nc\nd\ne";
        assert_eq!(result_preview(output, 2), "a\nb\n… 3 more line(s)");
        assert_eq!(result_preview("x", 4), "x");
    }

    #[test]
    fn flags_beat_config_and_config_beats_default() {
        let none = EndpointArgs {
            endpoint: None,
            model: None,
            base_url: None,
            api_key_env: None,
            keyless: false,
            profile: None,
        };
        let empty = crate::config::UserConfig::default();
        let spec = none.resolve(&empty).unwrap();
        assert_eq!(spec.endpoint, DEFAULT_ENDPOINT);
        assert_eq!(spec.model, "big-pickle");

        let saved = crate::config::UserConfig {
            endpoint: Some("local".into()),
            base_url: Some("http://gpu:8000/v1".into()),
            model: Some("cyber".into()),
            keys: [("local".to_string(), "secret".to_string())].into(),
            ..Default::default()
        };
        let spec = none.resolve(&saved).unwrap();
        assert_eq!(spec.base_url, "http://gpu:8000/v1");
        assert_eq!(spec.model, "cyber");
        assert_eq!(spec.api_key.as_deref(), Some("secret"));
        assert!(!format!("{spec:?}").contains("secret"));

        let flagged = EndpointArgs {
            endpoint: Some("demo".into()),
            ..none
        };
        let spec = flagged.resolve(&saved).unwrap();
        assert_eq!(spec.endpoint, "demo");
        assert!(
            spec.api_key.is_none(),
            "config key never leaks to another endpoint"
        );
        // Naming the configured endpoint explicitly still finds its key.
        let explicit = EndpointArgs {
            endpoint: Some("local".into()),
            ..flagged
        };
        assert_eq!(
            explicit.resolve(&saved).unwrap().api_key.as_deref(),
            Some("secret")
        );
    }
}
