//! The standard coding toolkit: workspace file tools plus a sandboxed shell, behind one
//! [`ToolRouter`], with the system prompt that teaches a model to use them well.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use crate::sandbox::{ProcessSandbox, SandboxPolicy, ShellExecutor, shell_tool_spec};
use crate::tools::{ToolRegistry, ToolRouter};
use crate::workspace::{WorkspaceTools, workspace_tool_specs_with};

/// Environment variables passed through to sandboxed commands. Credentials are deliberately
/// absent: an agent's shell should not be able to read the harness's API keys.
pub const PASSTHROUGH_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "GOROOT",
    "JAVA_HOME",
    "PYENV_ROOT",
    "VIRTUAL_ENV",
    "NVM_DIR",
];

/// The passthrough environment from the current process, plus non-interactive defaults.
pub fn safe_env() -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = PASSTHROUGH_ENV
        .iter()
        .filter_map(|key| {
            std::env::var(key)
                .ok()
                .map(|value| (key.to_string(), value))
        })
        .collect();
    env.entry("PATH".into())
        .or_insert_with(|| "/usr/local/bin:/usr/bin:/bin".into());
    env.insert("TERM".into(), "dumb".into());
    env.insert("NO_COLOR".into(), "1".into());
    env.insert("GIT_PAGER".into(), "cat".into());
    env.insert("PAGER".into(), "cat".into());
    env
}

/// Which shell backend to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellBackend {
    /// Timeout, output cap, clean env, cwd containment.
    Process,
    /// macOS Seatbelt: process controls plus write confinement to the workspace.
    Seatbelt,
    /// Linux bubblewrap: the same confinement through namespaces.
    Bwrap,
    /// No shell tool.
    Off,
}

impl ShellBackend {
    /// Seatbelt where available, the process backend elsewhere.
    pub fn best_available() -> Self {
        if cfg!(target_os = "macos") && Path::new("/usr/bin/sandbox-exec").exists() {
            Self::Seatbelt
        } else if crate::sandbox::bwrap_works() {
            Self::Bwrap
        } else {
            Self::Process
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "process" => Ok(Self::Process),
            "seatbelt" => Ok(Self::Seatbelt),
            "bwrap" => Ok(Self::Bwrap),
            "off" | "none" => Ok(Self::Off),
            "auto" => Ok(Self::best_available()),
            other => Err(format!(
                "unknown sandbox `{other}`; use auto, seatbelt, bwrap, process, or off"
            )),
        }
    }
}

/// Options for [`coding_toolkit`].
#[derive(Clone, Debug)]
pub struct ToolkitOptions {
    pub shell: ShellBackend,
    pub shell_timeout: Duration,
    pub allow_network: bool,
    /// Expose only read-only tools (no edits, no writes, no shell).
    pub read_only: bool,
    /// Extra variables for shell commands (e.g. `ARH_CONTEXT`, sub-call settings).
    pub extra_env: BTreeMap<String, String>,
    /// Extra directories shell commands may write (e.g. the context file's directory).
    pub extra_writable: Vec<std::path::PathBuf>,
    /// Paths sandboxed commands may not read (stored credentials). Enforced by OS-level
    /// backends; the process backend cannot enforce it and is told nothing.
    pub read_deny: Vec<std::path::PathBuf>,
    /// The project's session archive; enables the `recall` tool.
    pub memory_dir: Option<std::path::PathBuf>,
    /// Lines `read_file` returns when the model doesn't pass a limit. Size it to the model's
    /// window: small pages waste turns on a large-context model.
    pub read_lines: usize,
    /// Enable line-range edits only when a harness requests this tool.
    pub line_edits: bool,
}

/// `read_file` page size for a model with this context window (tokens).
pub fn read_lines_for_window(context_window: usize) -> usize {
    match context_window {
        w if w >= 400_000 => 2_000,
        w if w >= 128_000 => 1_000,
        0..=16_384 => 128,
        _ => 400,
    }
}

impl ToolkitOptions {
    /// Read denies for a backend: only backends that can enforce them get any.
    pub fn read_deny_for(&self, backend: ShellBackend) -> Vec<std::path::PathBuf> {
        if matches!(backend, ShellBackend::Seatbelt | ShellBackend::Bwrap) {
            self.read_deny.clone()
        } else {
            Vec::new()
        }
    }
}

impl Default for ToolkitOptions {
    fn default() -> Self {
        Self {
            shell: ShellBackend::best_available(),
            shell_timeout: Duration::from_secs(120),
            allow_network: true,
            read_only: false,
            extra_env: BTreeMap::new(),
            extra_writable: Vec::new(),
            read_deny: Vec::new(),
            memory_dir: None,
            read_lines: 400,
            line_edits: false,
        }
    }
}

/// Build the registry and executor for a coding agent rooted at `root`.
pub fn coding_toolkit(
    root: &Path,
    options: &ToolkitOptions,
) -> Result<(ToolRegistry, ToolRouter<'static>), String> {
    let workspace = WorkspaceTools::new(root)?.with_read_lines(options.read_lines);
    let root = workspace.root().to_path_buf();
    let mut registry = ToolRegistry::new();
    let mut names = Vec::new();
    let mut specs = workspace_tool_specs_with(options.read_lines);
    if options.line_edits {
        specs.push(crate::workspace::replace_lines_spec());
    }
    for spec in specs {
        if options.read_only && !spec.read_only {
            continue;
        }
        names.push(spec.name.clone());
        registry.register(spec);
    }
    let mut router = ToolRouter::new().route(names, workspace);
    if !options.read_only && options.shell != ShellBackend::Off {
        let mut writable_roots = vec![root.clone()];
        writable_roots.extend(options.extra_writable.iter().cloned());
        let mut env = safe_env();
        env.extend(options.extra_env.clone());
        let policy = SandboxPolicy {
            writable_roots,
            read_deny_roots: options.read_deny_for(options.shell),
            allow_network: options.allow_network,
            timeout: options.shell_timeout,
            env,
            ..SandboxPolicy::default()
        };
        registry.register(shell_tool_spec());
        router = match options.shell {
            #[cfg(target_os = "macos")]
            ShellBackend::Seatbelt => router.route(
                ["shell"],
                ShellExecutor::new(crate::sandbox::SeatbeltSandbox::default(), root, policy),
            ),
            ShellBackend::Bwrap => router.route(
                ["shell"],
                ShellExecutor::new(crate::sandbox::BwrapSandbox::default(), root, policy),
            ),
            _ => router.route(["shell"], ShellExecutor::new(ProcessSandbox, root, policy)),
        };
    }
    Ok((registry, router))
}

/// System prompt for coding agents using [`coding_toolkit`]. Stable text only, so it caches.
pub const CODING_SYSTEM_PROMPT: &str = "\
You are a careful software engineering agent working inside a sandboxed workspace.

How to work:
- Explore before changing anything: list_dir, glob, and grep to find the relevant code, then \
read_file the parts you need. Prefer these tools over shell equivalents.
- For multi-step work, keep a short plan with todo_write and update it as items finish.
- Change files with edit_file (exact, unique old_string; re-read the file if a match fails) or \
write_file for new files. Read a file before editing or overwriting it.
- Use shell to build, test, and run things. Commands run in the workspace root with a timeout; \
prefer non-interactive flags.
- Verify your change (build, tests, or a direct check) before you say it works. If you could not \
verify, say so.
- If a tool call is rejected or fails, do not repeat it unchanged; adjust or explain the blocker.
- Finish with a brief summary: what changed, how you verified it, and anything left open. Never \
claim a result you did not observe.";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{ToolCall, ToolExecutor};

    #[test]
    fn page_unknown_and_small_contexts_conservatively() {
        assert_eq!(read_lines_for_window(0), 128);
        assert_eq!(read_lines_for_window(16_384), 128);
        assert_eq!(read_lines_for_window(64_000), 400);
        assert_eq!(read_lines_for_window(128_000), 1_000);
        assert_eq!(read_lines_for_window(400_000), 2_000);
    }

    #[test]
    fn safe_env_drops_credentials_and_sets_defaults() {
        let env = safe_env();
        assert!(env.contains_key("PATH"));
        assert_eq!(env.get("TERM").map(String::as_str), Some("dumb"));
        assert!(!env.keys().any(|key| key.ends_with("_API_KEY")));
    }

    #[test]
    fn toolkit_routes_workspace_and_shell_tools() {
        let root = std::env::temp_dir().join(format!("harness-toolkit-{}", crate::new_id("t")));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.txt"), "hello\n").unwrap();
        let options = ToolkitOptions {
            shell: ShellBackend::Process,
            ..ToolkitOptions::default()
        };
        let (registry, mut router) = coding_toolkit(&root, &options).unwrap();
        for name in ["read_file", "edit_file", "grep", "shell", "todo_write"] {
            assert!(registry.get(name).is_some(), "{name}");
            assert!(router.handles(name), "{name}");
        }
        let out = router
            .execute(&ToolCall {
                id: "1".into(),
                name: "shell".into(),
                arguments: serde_json::json!({"command": "cat a.txt && echo $TERM"}),
            })
            .unwrap();
        assert!(out.contains("hello"), "{out}");
        assert!(out.contains("dumb"), "{out}");

        let read_only = ToolkitOptions {
            read_only: true,
            ..options
        };
        let (registry, _) = coding_toolkit(&root, &read_only).unwrap();
        assert!(registry.get("read_file").is_some());
        assert!(registry.get("edit_file").is_none());
        assert!(registry.get("shell").is_none());
    }

    #[test]
    fn parses_backends() {
        assert_eq!(ShellBackend::parse("off").unwrap(), ShellBackend::Off);
        assert_eq!(
            ShellBackend::parse("process").unwrap(),
            ShellBackend::Process
        );
        assert!(ShellBackend::parse("docker").is_err());
    }
}
