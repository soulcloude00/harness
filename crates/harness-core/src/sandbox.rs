//! Sandbox abstraction behind tool execution.
//!
//! A harness must never give a model ambient authority: tools run under a policy and a backend
//! that owns execution. Two backends ship here:
//! - [`ProcessSandbox`]: portable process controls (cwd containment, clean environment, timeout,
//!   bounded output) with no OS isolation.
//! - [`SeatbeltSandbox`] (macOS): the same controls plus a Seatbelt profile that confines writes
//!   to the policy roots, denies reads under explicit deny roots, and denies networking unless
//!   allowed. Reads are otherwise permitted because process startup needs broad read access.
//!
//! OS-level read allowlisting is deliberately not claimed; use `read_deny_roots` for secrets.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;
use wait_timeout::ChildExt;

use crate::tools::{Permission, ToolCall, ToolExecutor, ToolSpec};

/// What a backend actually enforces, for audit and for not overclaiming.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SandboxIsolation {
    /// Nothing beyond running the command.
    None,
    /// Timeout, output cap, clean environment, cwd containment.
    Process,
    /// Process controls plus filesystem write confinement (and backend-specific read denies).
    Filesystem,
    /// Filesystem plus network confinement.
    FilesystemAndNetwork,
}

/// Limits and environment for one sandboxed command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// If non-empty, the working directory must live under one of these.
    pub writable_roots: Vec<PathBuf>,
    /// Read paths to deny explicitly. Backends that cannot enforce this must refuse the request.
    pub read_deny_roots: Vec<PathBuf>,
    /// Advisory for backends that can enforce it.
    pub allow_network: bool,
    pub timeout: Duration,
    /// Per-stream cap for stdout and stderr.
    pub max_output_bytes: usize,
    /// The complete child environment; the parent environment is not inherited.
    pub env: BTreeMap<String, String>,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            writable_roots: Vec::new(),
            read_deny_roots: Vec::new(),
            allow_network: false,
            timeout: Duration::from_secs(60),
            max_output_bytes: 256 * 1024,
            env: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxRequest {
    pub command: String,
    pub cwd: PathBuf,
    pub policy: SandboxPolicy,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SandboxOutput {
    pub success: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub duration_ms: u64,
}

/// Owns command execution. Implementations must not trust the command string.
pub trait Sandbox {
    /// Backend name for logs.
    fn backend(&self) -> &'static str;
    /// What this backend actually enforces.
    fn isolation(&self) -> SandboxIsolation;
    fn run(&mut self, request: &SandboxRequest) -> Result<SandboxOutput, String>;
    /// The confined command for `request`, unspawned, for callers that manage the process
    /// themselves (background jobs). `None` when the backend can't hand one out.
    fn command(&self, _request: &SandboxRequest) -> Option<Result<Command, String>> {
        None
    }
}

impl<T: Sandbox + ?Sized> Sandbox for Box<T> {
    fn backend(&self) -> &'static str {
        (**self).backend()
    }

    fn isolation(&self) -> SandboxIsolation {
        (**self).isolation()
    }

    fn run(&mut self, request: &SandboxRequest) -> Result<SandboxOutput, String> {
        (**self).run(request)
    }

    fn command(&self, request: &SandboxRequest) -> Option<Result<Command, String>> {
        (**self).command(request)
    }
}

/// The strongest sandbox available on this platform.
pub fn best_sandbox() -> Box<dyn Sandbox + Send> {
    #[cfg(target_os = "macos")]
    {
        if Path::new("/usr/bin/sandbox-exec").exists() {
            return Box::new(SeatbeltSandbox::default());
        }
    }
    if bwrap_works() {
        return Box::new(BwrapSandbox::default());
    }
    Box::new(ProcessSandbox)
}

/// Whether bubblewrap is installed and allowed to create namespaces here. Containers often
/// forbid it (Docker's default seccomp profile), so it is tried, not assumed. Checked once.
pub fn bwrap_works() -> bool {
    static WORKS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WORKS.get_or_init(|| {
        cfg!(target_os = "linux")
            && Command::new("bwrap")
                .args([
                    "--ro-bind",
                    "/",
                    "/",
                    "--dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "true",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|status| status.success())
    })
}

/// Linux backend: bubblewrap. The filesystem is mounted read-only except the writable roots
/// and a private /tmp, read-denied paths are hidden (an empty directory or /dev/null over
/// them), and the network namespace is unshared unless the policy allows networking.
#[derive(Clone, Debug)]
pub struct BwrapSandbox {
    pub executable: PathBuf,
}

impl Default for BwrapSandbox {
    fn default() -> Self {
        Self {
            executable: PathBuf::from("bwrap"),
        }
    }
}

/// The bubblewrap arguments (before `sh -c`) for a policy and working directory.
pub fn bwrap_args(policy: &SandboxPolicy, cwd: &Path) -> Vec<String> {
    let mut args: Vec<String> = [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for root in &policy.writable_roots {
        let root = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        let root = root.display().to_string();
        args.extend(["--bind".into(), root.clone(), root]);
    }
    for path in &policy.read_deny_roots {
        if path.is_dir() {
            args.extend(["--tmpfs".into(), path.display().to_string()]);
        } else if path.exists() {
            args.extend([
                "--ro-bind".into(),
                "/dev/null".into(),
                path.display().to_string(),
            ]);
        }
    }
    if !policy.allow_network {
        args.push("--unshare-net".into());
    }
    args.extend([
        "--die-with-parent".into(),
        "--chdir".into(),
        cwd.display().to_string(),
    ]);
    args
}

impl Sandbox for BwrapSandbox {
    fn backend(&self) -> &'static str {
        "bwrap"
    }

    fn isolation(&self) -> SandboxIsolation {
        SandboxIsolation::FilesystemAndNetwork
    }

    fn run(&mut self, request: &SandboxRequest) -> Result<SandboxOutput, String> {
        let command = self.command(request).expect("bwrap builds commands")?;
        run_process(command, &request.policy)
    }

    fn command(&self, request: &SandboxRequest) -> Option<Result<Command, String>> {
        Some((|| {
            validate_request(request)?;
            let mut command = Command::new(&self.executable);
            command
                .args(bwrap_args(&request.policy, &request.cwd))
                .arg("sh")
                .arg("-c")
                .arg(&request.command)
                .current_dir(&request.cwd);
            Ok(command)
        })())
    }
}

fn validate_request(request: &SandboxRequest) -> Result<(), String> {
    if !request.cwd.is_dir() {
        return Err(format!("cwd is not a directory: {}", request.cwd.display()));
    }
    if !request.policy.writable_roots.is_empty()
        && !request
            .policy
            .writable_roots
            .iter()
            .any(|root| path_is_within(&request.cwd, root))
    {
        return Err(format!(
            "cwd {} is outside the writable roots",
            request.cwd.display()
        ));
    }
    Ok(())
}

fn path_is_within(path: &Path, root: &Path) -> bool {
    let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    path.starts_with(root)
}

/// Baseline backend: no OS isolation, but real process-level controls.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessSandbox;

impl Sandbox for ProcessSandbox {
    fn backend(&self) -> &'static str {
        "process"
    }

    fn isolation(&self) -> SandboxIsolation {
        SandboxIsolation::Process
    }

    fn run(&mut self, request: &SandboxRequest) -> Result<SandboxOutput, String> {
        let command = self
            .command(request)
            .expect("process sandbox builds commands")?;
        run_process(command, &request.policy)
    }

    fn command(&self, request: &SandboxRequest) -> Option<Result<Command, String>> {
        Some((|| {
            validate_request(request)?;
            if !request.policy.read_deny_roots.is_empty() {
                return Err(
                    "process sandbox cannot enforce read_deny_roots; use an OS-level backend"
                        .into(),
                );
            }
            let mut command = Command::new("sh");
            command
                .arg("-c")
                .arg(&request.command)
                .current_dir(&request.cwd);
            Ok(command)
        })())
    }
}

/// Spawn, cap output, enforce the timeout, and reap. Shared by every backend.
fn run_process(mut command: Command, policy: &SandboxPolicy) -> Result<SandboxOutput, String> {
    let started = Instant::now();
    command
        .env_clear()
        .envs(&policy.env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| format!("spawn sandboxed command: {e}"))?;

    let cap = policy.max_output_bytes;
    let stdout = child.stdout.take().ok_or("sandbox stdout unavailable")?;
    let stderr = child.stderr.take().ok_or("sandbox stderr unavailable")?;
    let stdout_reader = std::thread::spawn(move || read_capped(stdout, cap));
    let stderr_reader = std::thread::spawn(move || read_capped(stderr, cap));

    let wait = child
        .wait_timeout(policy.timeout)
        .map_err(|e| format!("wait for sandboxed command: {e}"))?;
    let (timed_out, status) = match wait {
        Some(status) => (false, status),
        None => {
            let _ = child.kill();
            // A process stuck in the kernel (a hung GPU driver call) survives SIGKILL; waiting
            // for it without a limit hangs the whole run.
            let status = child
                .wait_timeout(REAP_LIMIT)
                .map_err(|e| format!("reap sandboxed command: {e}"))?
                .ok_or_else(|| {
                    format!(
                        "the command timed out and did not exit {}s after SIGKILL (stuck in \
                         the kernel, e.g. a hung GPU driver call); it was abandoned",
                        REAP_LIMIT.as_secs()
                    )
                })?;
            (true, status)
        }
    };
    let (stdout, stdout_truncated) = stdout_reader
        .join()
        .map_err(|_| "stdout reader panicked".to_string())?;
    let (stderr, stderr_truncated) = stderr_reader
        .join()
        .map_err(|_| "stderr reader panicked".to_string())?;

    Ok(SandboxOutput {
        success: status.success(),
        exit_code: status.code(),
        timed_out,
        stdout: String::from_utf8_lossy(&stdout).to_string(),
        stderr: String::from_utf8_lossy(&stderr).to_string(),
        truncated: stdout_truncated || stderr_truncated,
        duration_ms: started.elapsed().as_millis() as u64,
    })
}

/// A command running in the background, with its combined output collected as it arrives.
/// Dropping a job kills it (and everything it started).
pub struct Job {
    child: std::process::Child,
    output: std::sync::Arc<std::sync::Mutex<JobOutput>>,
    /// Bytes of `output` already handed to the caller.
    read: usize,
    started: Instant,
    status: Option<std::process::ExitStatus>,
    /// Survived SIGKILL and was given up on; never waited for again.
    abandoned: bool,
}

/// How long to wait for a killed process to exit before giving up on it.
pub const REAP_LIMIT: Duration = Duration::from_secs(10);

struct JobOutput {
    bytes: Vec<u8>,
    truncated: bool,
    last: Instant,
    /// Reader threads still attached to the child's pipes.
    open_streams: usize,
}

impl Job {
    /// Spawn `command` with the policy's environment and output cap. It runs in its own
    /// process group so a kill reaches what it started.
    pub fn spawn(mut command: Command, policy: &SandboxPolicy) -> Result<Self, String> {
        // One pipe for both streams, so output keeps the order the program wrote it in.
        let (mut reader, writer) =
            std::io::pipe().map_err(|e| format!("create output pipe: {e}"))?;
        let stderr = writer
            .try_clone()
            .map_err(|e| format!("create output pipe: {e}"))?;
        command
            .env_clear()
            .envs(&policy.env)
            .stdin(Stdio::null())
            .stdout(writer)
            .stderr(stderr);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = command
            .spawn()
            .map_err(|e| format!("spawn sandboxed command: {e}"))?;
        // The parent's copies of the write end must close, or the reader never sees EOF.
        drop(command);
        let output = std::sync::Arc::new(std::sync::Mutex::new(JobOutput {
            bytes: Vec::new(),
            truncated: false,
            last: Instant::now(),
            open_streams: 1,
        }));
        let cap = policy.max_output_bytes.saturating_mul(2);
        {
            let output = output.clone();
            std::thread::spawn(move || {
                let mut buffer = [0u8; 8 * 1024];
                loop {
                    match reader.read(&mut buffer) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            let mut out = output.lock().unwrap_or_else(|e| e.into_inner());
                            out.last = Instant::now();
                            let room = cap.saturating_sub(out.bytes.len());
                            if n > room {
                                out.truncated = true;
                            }
                            out.bytes.extend_from_slice(&buffer[..n.min(room)]);
                        }
                    }
                }
                let mut out = output.lock().unwrap_or_else(|e| e.into_inner());
                out.open_streams -= 1;
            });
        }
        Ok(Self {
            child,
            output,
            read: 0,
            started: Instant::now(),
            status: None,
            abandoned: false,
        })
    }

    /// The exit status, once the command has finished.
    pub fn status(&mut self) -> Option<std::process::ExitStatus> {
        if self.status.is_none() {
            self.status = self.child.try_wait().ok().flatten();
        }
        self.status
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Time since the command last wrote anything (or since it started).
    pub fn quiet_for(&self) -> Duration {
        self.output
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last
            .elapsed()
    }

    /// Wait until the command exits, `limit` passes, or (with `quiet`) it has written nothing
    /// for that long. Returns whether it exited.
    pub fn wait(&mut self, limit: Duration, quiet: Option<Duration>) -> bool {
        let deadline = Instant::now() + limit;
        loop {
            if self.status().is_some() {
                // Let the readers drain what is left in the pipes. A background grandchild may
                // hold them open indefinitely, so don't wait for it.
                let drained = Instant::now() + Duration::from_millis(500);
                while Instant::now() < drained
                    && self
                        .output
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .open_streams
                        > 0
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                return true;
            }
            if Instant::now() >= deadline || quiet.is_some_and(|q| self.quiet_for() >= q) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Output written since the last call, and whether any was dropped at the cap.
    pub fn take_output(&mut self) -> (String, bool) {
        let out = self.output.lock().unwrap_or_else(|e| e.into_inner());
        let new =
            String::from_utf8_lossy(&out.bytes[self.read.min(out.bytes.len())..]).into_owned();
        self.read = out.bytes.len();
        (new, out.truncated)
    }

    /// Stop the command and everything it started: SIGTERM first so it can clean up (flush
    /// files, remove locks), then SIGKILL if it is still running after `grace`. Returns whether
    /// it exited; a process that survives SIGKILL for [`REAP_LIMIT`] (stuck in the kernel, such
    /// as a hung GPU driver call) is abandoned rather than waited for forever.
    pub fn stop(&mut self, grace: Duration) -> bool {
        if self.status().is_some() {
            return true;
        }
        if self.abandoned {
            return false;
        }
        #[cfg(unix)]
        {
            let group = format!("-{}", self.child.id());
            let signal = |name: &str| {
                let _ = Command::new("kill")
                    .args([name, group.as_str()])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            };
            signal("-TERM");
            let deadline = Instant::now() + grace;
            while Instant::now() < deadline {
                if self.status().is_some() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            signal("-KILL");
        }
        let _ = self.child.kill();
        match self.child.wait_timeout(REAP_LIMIT) {
            Ok(Some(status)) => {
                self.status = Some(status);
                true
            }
            _ => {
                self.abandoned = true;
                false
            }
        }
    }

    /// Stop with the default 5 s grace period. Returns whether it exited.
    pub fn kill(&mut self) -> bool {
        self.stop(Duration::from_secs(5))
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // The run is over; don't hold its exit for long.
        let _ = self.stop(Duration::from_millis(500));
    }
}

/// Read a stream, keeping at most `cap` bytes but draining the rest so the child never blocks.
fn read_capped(mut reader: impl Read, cap: usize) -> (Vec<u8>, bool) {
    let mut kept = Vec::new();
    let mut truncated = false;
    let mut buffer = [0u8; 8 * 1024];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                let remaining = cap.saturating_sub(kept.len());
                if remaining == 0 {
                    truncated = true;
                    continue;
                }
                let take = remaining.min(read);
                kept.extend_from_slice(&buffer[..take]);
                if take < read {
                    truncated = true;
                }
            }
            Err(_) => break,
        }
    }
    (kept, truncated)
}

/// macOS Seatbelt backend. Uses `sandbox-exec` with a generated SBPL profile.
#[cfg(target_os = "macos")]
#[derive(Clone, Debug)]
pub struct SeatbeltSandbox {
    pub executable: PathBuf,
}

#[cfg(target_os = "macos")]
impl Default for SeatbeltSandbox {
    fn default() -> Self {
        Self {
            executable: PathBuf::from("/usr/bin/sandbox-exec"),
        }
    }
}

#[cfg(target_os = "macos")]
impl Sandbox for SeatbeltSandbox {
    fn backend(&self) -> &'static str {
        "seatbelt"
    }

    fn isolation(&self) -> SandboxIsolation {
        SandboxIsolation::FilesystemAndNetwork
    }

    fn run(&mut self, request: &SandboxRequest) -> Result<SandboxOutput, String> {
        let command = self.command(request).expect("seatbelt builds commands")?;
        run_process(command, &request.policy)
    }

    fn command(&self, request: &SandboxRequest) -> Option<Result<Command, String>> {
        Some((|| {
            validate_request(request)?;
            if !self.executable.is_file() {
                return Err(format!(
                    "Seatbelt backend unavailable: {} not found",
                    self.executable.display()
                ));
            }
            let profile = seatbelt_profile(&request.policy);
            let mut command = Command::new(&self.executable);
            command
                .arg("-p")
                .arg(profile)
                .arg("sh")
                .arg("-c")
                .arg(&request.command)
                .current_dir(&request.cwd);
            Ok(command)
        })())
    }
}

/// Build the SBPL profile.
///
/// Writes are confined to the writable roots (plus `/dev/null`), reads are allowed except under
/// `read_deny_roots`, and networking is denied unless `allow_network` is set. Paths are
/// canonicalized because Seatbelt matches physical paths while temp directories are symlinked
/// on macOS.
#[cfg(target_os = "macos")]
pub fn seatbelt_profile(policy: &SandboxPolicy) -> String {
    let mut profile = String::from(
        "(version 1)(deny default)(allow process*)(allow file-read*)(allow sysctl-read)(allow mach-lookup)",
    );
    for root in &policy.read_deny_roots {
        profile.push_str(&format!("(deny file-read* (subpath {}))", sbpl_path(root)));
    }
    profile.push_str("(allow file-write*");
    for root in &policy.writable_roots {
        profile.push_str(&format!(" (subpath {})", sbpl_path(root)));
    }
    profile.push_str(" (literal \"/dev/null\"))");
    if policy.allow_network {
        profile.push_str("(allow network*)");
    }
    profile
}

#[cfg(target_os = "macos")]
fn sbpl_path(path: &Path) -> String {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let text = canonical.to_string_lossy();
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Read a foreground command's exit status from the built-in tool results. A
/// successful dispatch can still report a timeout, signal or nonzero status.
/// Missing / unfamiliar status formats remain unknown. Never use this display
/// information as a verdict on a task.
pub fn command_status<'a>(tool: &str, output: &'a str) -> Option<&'a str> {
    let status = match tool {
        "shell" => output.lines().next()?.strip_prefix("exit: ")?.trim(),
        "bash" => {
            // Finished background jobs can be announced after the foreground status.
            let last = output.lines().rev().find(|line| {
                !(line.starts_with("[job ") && line.ends_with(" shows its output]"))
            })?;
            if last.starts_with("[timed out after ") && last.ends_with(']') {
                return Some("timeout");
            }
            if last == "[killed by signal]" {
                return Some("signal");
            }
            last.strip_prefix("[exit ")?.strip_suffix(']')?
        }
        _ => return None,
    };
    (matches!(status, "signal" | "timeout") || status.parse::<i32>().is_ok()).then_some(status)
}

/// Recognize common empty test runner summaries, even from a runner that exits zero.
/// This is a diagnostic hint only. A process can print arbitrary text.
pub fn no_tests_ran(output: &str) -> bool {
    output.lines().any(|line| {
        let s = line.trim();
        s.starts_with("Ran 0 tests in ")
            || s.starts_with("no tests ran in ")
            || s == "NO TESTS RAN"
            || s.starts_with("No tests found")
            || s.starts_with("collected 0 items")
    })
}

/// A `shell` tool executed through a [`Sandbox`].
pub struct ShellExecutor<S: Sandbox> {
    pub sandbox: S,
    pub cwd: PathBuf,
    pub policy: SandboxPolicy,
}

impl<S: Sandbox> ShellExecutor<S> {
    pub fn new(sandbox: S, cwd: impl Into<PathBuf>, policy: SandboxPolicy) -> Self {
        Self {
            sandbox,
            cwd: cwd.into(),
            policy,
        }
    }
}

impl<S: Sandbox> ToolExecutor for ShellExecutor<S> {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        if call.name != "shell" {
            return Err(format!("ShellExecutor cannot run `{}`", call.name));
        }
        let command = call
            .arguments
            .get("command")
            .and_then(Value::as_str)
            .ok_or_else(|| "shell tool requires a string `command` argument".to_string())?;
        let output = self.sandbox.run(&SandboxRequest {
            command: command.to_string(),
            cwd: self.cwd.clone(),
            policy: self.policy.clone(),
        })?;
        let mut text = String::new();
        text.push_str(&format!(
            "exit: {}\n",
            output.exit_code.map_or_else(
                || if output.timed_out {
                    "timeout".into()
                } else {
                    "signal".into()
                },
                |code| code.to_string()
            )
        ));
        if !output.stdout.is_empty() {
            text.push_str(&format!("stdout:\n{}\n", output.stdout));
        }
        if !output.stderr.is_empty() {
            text.push_str(&format!("stderr:\n{}\n", output.stderr));
        }
        if output.truncated {
            text.push_str("[output truncated]\n");
        }
        Ok(text)
    }
}

/// Tool spec matching [`ShellExecutor`].
pub fn shell_tool_spec() -> ToolSpec {
    ToolSpec::new(
        "shell",
        "Run a shell command inside the sandbox",
        serde_json::json!({
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"]
        }),
    )
    .with_permission(Permission::Ask)
    .with_read_only(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("harness-sandbox-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn request(cwd: &Path, command: &str) -> SandboxRequest {
        SandboxRequest {
            command: command.into(),
            cwd: cwd.to_path_buf(),
            policy: SandboxPolicy::default(),
        }
    }

    #[test]
    fn status_uses_the_command_envelope_and_ignores_unrelated_output() {
        for (tool, output, expected) in [
            ("shell", "exit: 1\nstdout:\nexit: 0", Some("1")),
            ("shell", "exit: timeout\n", Some("timeout")),
            ("bash", "[exit 2]\n[exit 0]", Some("0")),
            ("bash", "[killed by signal]", Some("signal")),
            ("bash", "[timed out after 3s]", Some("timeout")),
            (
                "bash",
                "text\n[exit 3]\n[job 4 finished: exit 0; shows its output]",
                Some("3"),
            ),
            ("bash", "[job 4 running]", None),
            ("shell", "exit: with care", None),
            ("read_file", "[exit 1]", None),
        ] {
            assert_eq!(command_status(tool, output), expected, "{tool} {output}");
        }
        assert!(no_tests_ran(
            "exit: 5\nstderr:\nRan 0 tests in 0.000s\n\nNO TESTS RAN"
        ));
        assert!(no_tests_ran("no tests ran in 0.01s\n[exit 5]"));
        assert!(!no_tests_ran("Ran 10 tests in 0.082s\nOK"));
    }

    #[test]
    fn runs_and_captures_output() {
        let dir = temp_dir("capture");
        let output = ProcessSandbox
            .run(&request(&dir, "printf 'hello'"))
            .unwrap();
        assert!(output.success);
        assert_eq!(output.exit_code, Some(0));
        assert_eq!(output.stdout, "hello");
        assert!(!output.timed_out);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn bwrap_args_confine_writes_hide_secrets_and_cut_the_network() {
        let dir = temp_dir("bwrap-args");
        let secret = dir.join("keys.json");
        std::fs::write(&secret, "{}").unwrap();
        let policy = SandboxPolicy {
            writable_roots: vec![dir.clone()],
            read_deny_roots: vec![secret.clone(), dir.join("missing")],
            allow_network: false,
            ..SandboxPolicy::default()
        };
        let args = bwrap_args(&policy, &dir).join(" ");
        let root = std::fs::canonicalize(&dir).unwrap().display().to_string();
        assert!(args.starts_with("--ro-bind / / --dev /dev --proc /proc --tmpfs /tmp"));
        assert!(args.contains(&format!("--bind {root} {root}")));
        assert!(args.contains(&format!("--ro-bind /dev/null {}", secret.display())));
        assert!(!args.contains("missing"));
        assert!(args.contains("--unshare-net"));
        let open = bwrap_args(
            &SandboxPolicy {
                allow_network: true,
                ..policy
            },
            &dir,
        );
        assert!(!open.iter().any(|a| a == "--unshare-net"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bwrap_confines_writes_when_available() {
        if !bwrap_works() {
            return;
        }
        let dir = temp_dir("bwrap-run");
        let mut req = request(
            &dir,
            "echo ok > inside.txt && (echo no > /etc/arh-escape || echo denied)",
        );
        req.policy.writable_roots = vec![dir.clone()];
        let out = BwrapSandbox::default().run(&req).unwrap();
        assert!(out.stdout.contains("denied"), "{out:?}");
        assert!(dir.join("inside.txt").exists());
    }

    #[test]
    fn reports_nonzero_exit() {
        let dir = temp_dir("exit");
        let output = ProcessSandbox.run(&request(&dir, "exit 3")).unwrap();
        assert!(!output.success);
        assert_eq!(output.exit_code, Some(3));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn times_out_and_kills() {
        let dir = temp_dir("timeout");
        let mut req = request(&dir, "while :; do :; done");
        req.policy.timeout = Duration::from_millis(80);
        let output = ProcessSandbox.run(&req).unwrap();
        assert!(output.timed_out);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_cwd_outside_writable_roots() {
        let dir = temp_dir("roots");
        let inside = dir.join("inside");
        std::fs::create_dir_all(&inside).unwrap();
        let mut req = request(&dir, "printf x");
        req.policy.writable_roots = vec![inside.clone()];
        assert!(ProcessSandbox.run(&req).is_err());
        req.cwd = inside;
        assert!(ProcessSandbox.run(&req).is_ok());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn process_backend_refuses_unenforceable_read_denies() {
        let dir = temp_dir("read-deny");
        let mut req = request(&dir, "printf x");
        req.policy.read_deny_roots = vec![dir.join("secret")];
        let error = ProcessSandbox.run(&req).unwrap_err();
        assert!(error.contains("read_deny_roots"), "{error}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn truncates_large_output() {
        let dir = temp_dir("truncate");
        let mut req = request(
            &dir,
            "i=0; while [ $i -lt 260 ]; do printf 'xxxxxxxxxxxxxxxxxxxx'; i=$((i+1)); done",
        );
        req.policy.max_output_bytes = 64;
        let output = ProcessSandbox.run(&req).unwrap();
        assert!(output.truncated);
        assert!(output.stdout.len() <= 64, "{}", output.stdout.len());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn does_not_inherit_the_parent_environment() {
        let dir = temp_dir("env");
        let mut req = request(&dir, "printf \"$HARNESS_SANDBOX_PROBE\"");
        req.policy
            .env
            .insert("HARNESS_SANDBOX_PROBE".into(), "explicit".into());
        let output = ProcessSandbox.run(&req).unwrap();
        assert_eq!(output.stdout, "explicit");

        let cleared = ProcessSandbox
            .run(&request(&dir, "printf \"$HOME\""))
            .unwrap();
        assert_eq!(cleared.stdout, "");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn shell_executor_formats_and_validates() {
        let dir = temp_dir("executor");
        let mut executor =
            ShellExecutor::new(ProcessSandbox, dir.clone(), SandboxPolicy::default());
        let call = ToolCall {
            id: "c1".into(),
            name: "shell".into(),
            arguments: serde_json::json!({"command": "printf hi"}),
        };
        let observation = executor.execute(&call).unwrap();
        assert!(observation.contains("exit: 0"));
        assert!(observation.contains("hi"));

        let wrong = ToolCall {
            id: "c2".into(),
            name: "read_file".into(),
            arguments: serde_json::json!({}),
        };
        assert!(executor.execute(&wrong).is_err());

        let missing = ToolCall {
            id: "c3".into(),
            name: "shell".into(),
            arguments: serde_json::json!({}),
        };
        assert!(executor.execute(&missing).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn shell_tool_spec_requires_approval() {
        let spec = shell_tool_spec();
        assert_eq!(spec.name, "shell");
        assert_eq!(spec.permission, Permission::Ask);
        assert!(!spec.read_only);
    }

    #[cfg(target_os = "macos")]
    fn time_backend<S: Sandbox>(sandbox: &mut S, dir: &Path, runs: usize) -> u128 {
        let req = request(dir, "printf x");
        let started = Instant::now();
        for _ in 0..runs {
            sandbox.run(&req).unwrap();
        }
        started.elapsed().as_millis()
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn reports_backend_and_isolation() {
        assert_eq!(ProcessSandbox.backend(), "process");
        assert_eq!(ProcessSandbox.isolation(), SandboxIsolation::Process);
        let seatbelt = SeatbeltSandbox::default();
        assert_eq!(seatbelt.backend(), "seatbelt");
        assert_eq!(seatbelt.isolation(), SandboxIsolation::FilesystemAndNetwork);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn seatbelt_profile_encodes_the_policy() {
        let policy = SandboxPolicy {
            writable_roots: vec![PathBuf::from("/tmp/harness-work")],
            read_deny_roots: vec![PathBuf::from("/tmp/harness-secret")],
            ..SandboxPolicy::default()
        };
        let profile = seatbelt_profile(&policy);
        assert!(profile.contains("(deny file-read* (subpath \"/tmp/harness-secret\"))"));
        assert!(profile.contains("(allow file-write* (subpath \"/tmp/harness-work\")"));
        assert!(!profile.contains("(allow network*)"));
        let networked = SandboxPolicy {
            allow_network: true,
            ..policy
        };
        assert!(seatbelt_profile(&networked).contains("(allow network*)"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn seatbelt_confines_writes_and_denied_reads() {
        let dir = temp_dir("seatbelt");
        let work = dir.join("work");
        let secret_dir = dir.join("secret");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&secret_dir).unwrap();
        std::fs::write(secret_dir.join("key.txt"), "top-secret").unwrap();
        let policy = SandboxPolicy {
            writable_roots: vec![work.clone()],
            read_deny_roots: vec![secret_dir.clone()],
            ..SandboxPolicy::default()
        };
        let req = SandboxRequest {
            command: format!(
                "printf ok > inside.txt; cat {}/key.txt 2>&1; printf bad > ../outside.txt 2>&1; true",
                secret_dir.display()
            ),
            cwd: work.clone(),
            policy,
        };
        let output = SeatbeltSandbox::default().run(&req).unwrap();
        assert!(work.join("inside.txt").exists());
        assert!(!dir.join("outside.txt").exists());
        assert!(!output.stdout.contains("top-secret"), "{}", output.stdout);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn seatbelt_matches_process_capability() {
        let dir = temp_dir("capability");
        let commands = [
            "printf hello",
            "printf 'a\\nb\\n'",
            "exit 3",
            "i=0; while [ $i -lt 3 ]; do printf x; i=$((i+1)); done",
        ];
        for command in commands {
            let req = request(&dir, command);
            let process = ProcessSandbox.run(&req).unwrap();
            let seatbelt = SeatbeltSandbox::default().run(&req).unwrap();
            assert_eq!(process.stdout, seatbelt.stdout, "{command}");
            assert_eq!(process.exit_code, seatbelt.exit_code, "{command}");
            assert_eq!(process.timed_out, seatbelt.timed_out, "{command}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn seatbelt_times_out() {
        let dir = temp_dir("seatbelt-timeout");
        let mut req = request(&dir, "while :; do :; done");
        req.policy.timeout = Duration::from_millis(80);
        let output = SeatbeltSandbox::default().run(&req).unwrap();
        assert!(output.timed_out);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Prints the per-command overhead of OS isolation. No timing assertion: this is a
    /// measurement, not a gate.
    #[cfg(target_os = "macos")]
    #[test]
    fn measures_isolation_cost() {
        let dir = temp_dir("cost");
        let runs = 10;
        let process = time_backend(&mut ProcessSandbox, &dir, runs);
        let seatbelt = time_backend(&mut SeatbeltSandbox::default(), &dir, runs);
        println!("isolation cost over {runs} runs: process {process}ms, seatbelt {seatbelt}ms");
        let _ = std::fs::remove_dir_all(dir);
    }
}
