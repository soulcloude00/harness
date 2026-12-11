//! Best-of-N for headless runs (`arh -p --attempts N`).
//!
//! Every attempt starts from the same files: they are snapshotted first, each attempt's result
//! is snapshotted after it, and the start is restored before the next one. A verify hook's
//! verdict picks the winner when there is one; otherwise a model judge compares the attempts'
//! answers and changes. The winner's files are then put back.
//!
//! Scope `workspace` (the default) tracks the workspace folder. Scope `system`, for throwaway
//! containers such as benchmark tasks, tracks every top-level folder except the system ones
//! (`/usr`, `/var`, `/proc`, …) and package caches, because tasks write answers to places like
//! `/results` and the agent may run from `/`. Installed packages carry over between attempts.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use harness_core::{
    Agent, AutoApprove, EventKind, LoopConfig, SessionLog, ToolRegistry, ToolRouter,
};

use crate::agent_cli::{AgentArgs, ApprovalMode, EndpointArgs};

/// What best-of-N restores between attempts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Scope {
    /// The workspace folder.
    Workspace,
    /// The whole machine except system folders (containers only).
    System,
}

/// Most bytes tracked in all (each attempt copies them).
const MAX_TRACKED_BYTES: u64 = 3 * 1024 * 1024 * 1024;
/// A system-scope folder bigger than this (a toolchain in /opt) is left untracked.
const MAX_ROOT_BYTES: u64 = 1024 * 1024 * 1024;
/// Top-level folders that are the system, not the task's files.
const SYSTEM_DIRS: &[&str] = &[
    "proc",
    "sys",
    "dev",
    "run",
    "tmp",
    "usr",
    "lib",
    "lib32",
    "lib64",
    "libx32",
    "bin",
    "sbin",
    "boot",
    "var",
    "snap",
    "nix",
    "mnt",
    "media",
    "lost+found",
];
/// Caches and package installs, skipped anywhere in system scope.
const CACHE_NAMES: &[&str] = &[
    ".cache",
    ".local",
    ".npm",
    ".cargo",
    ".rustup",
    "__pycache__",
];

/// The folders an attempt may change, and what inside them is left alone.
struct Tracked {
    roots: Vec<PathBuf>,
    /// Never copied, compared, or removed.
    skip_paths: Vec<PathBuf>,
    skip_names: &'static [&'static str],
}

impl Tracked {
    fn skips(&self, path: &Path) -> bool {
        self.skip_paths.iter().any(|skip| path.starts_with(skip))
            || path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| self.skip_names.contains(&name))
    }

    fn workspace(root: &Path) -> Result<Self, String> {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        if root.parent().is_none() || home.as_deref() == Some(root) {
            return Err(format!(
                "--attempts restores the workspace between attempts; run it in a project folder \
                 (not {}), or use --attempts-scope system in a throwaway container",
                root.display()
            ));
        }
        Ok(Self {
            roots: vec![root.to_path_buf()],
            skip_paths: vec![crate::config::data_dir()],
            skip_names: &[],
        })
    }

    fn system() -> Result<Self, String> {
        if !cfg!(target_os = "linux") {
            return Err(
                "--attempts-scope system is for throwaway Linux containers (it restores files \
                 across the machine); use the default workspace scope here"
                    .into(),
            );
        }
        let mut roots = Vec::new();
        let entries = fs::read_dir("/").map_err(|e| format!("read /: {e}"))?;
        let this = Self {
            roots: Vec::new(),
            skip_paths: vec![crate::config::data_dir()],
            skip_names: CACHE_NAMES,
        };
        let mut names: Vec<_> = entries.flatten().collect();
        names.sort_by_key(|entry| entry.file_name());
        for entry in names {
            let name = entry.file_name().to_string_lossy().into_owned();
            let is_dir = entry.file_type().is_ok_and(|kind| kind.is_dir());
            if !is_dir || SYSTEM_DIRS.contains(&name.as_str()) {
                continue;
            }
            let path = entry.path();
            let size = tree_size(&path, &|p| this.skips(p));
            if size > MAX_ROOT_BYTES {
                eprintln!(
                    "arh: not tracking {} between attempts ({} MB)",
                    path.display(),
                    size / (1024 * 1024)
                );
                continue;
            }
            roots.push(path);
        }
        Ok(Self { roots, ..this })
    }

    /// Never track this run's own output (`arh -p > events.jsonl`): restoring it would rewind
    /// the log mid-run. Plus any paths the caller excludes.
    fn skipping(mut self, extra: &[PathBuf]) -> Self {
        #[cfg(target_os = "linux")]
        for fd in ["/proc/self/fd/1", "/proc/self/fd/2"] {
            if let Ok(target) = fs::read_link(fd)
                && target.is_absolute()
            {
                self.skip_paths.push(target);
            }
        }
        self.skip_paths.extend(extra.iter().cloned());
        self
    }

    fn size(&self) -> u64 {
        self.roots
            .iter()
            .map(|root| tree_size(root, &|p| self.skips(p)))
            .sum()
    }

    /// Copy every tracked root into `dir` (root `i` at `dir/r{i}`).
    fn save(&self, dir: &Path) -> Result<(), String> {
        for (i, root) in self.roots.iter().enumerate() {
            copy_tree(root, &dir.join(format!("r{i}")), &|p| self.skips(p))?;
        }
        Ok(())
    }

    /// Make every tracked root match the copy in `dir`.
    fn restore(&self, dir: &Path) -> Result<(), String> {
        for (i, root) in self.roots.iter().enumerate() {
            mirror(&dir.join(format!("r{i}")), root, &|p| self.skips(p))?;
        }
        Ok(())
    }

    /// A unified diff of what changed between two saved copies.
    fn diff(&self, before: &Path, after: &Path) -> String {
        let mut out = String::new();
        for (i, root) in self.roots.iter().enumerate() {
            out.push_str(&changes(
                &before.join(format!("r{i}")),
                &after.join(format!("r{i}")),
                root,
            ));
        }
        if out.trim().is_empty() {
            "(no file changes)".into()
        } else {
            out
        }
    }
}

struct Attempt {
    snapshot: PathBuf,
    completed: bool,
    /// The verify hook's last verdict, when the harness has one.
    verified: Option<bool>,
    answer: String,
    changes: String,
}

#[allow(clippy::too_many_arguments)]
pub fn best_of(
    endpoint: &EndpointArgs,
    agent: &AgentArgs,
    prompt: &str,
    approve: ApprovalMode,
    json: bool,
    verbose: bool,
    attempts: usize,
    scope: Scope,
    skip: &[PathBuf],
) -> Result<bool, String> {
    use std::io::{IsTerminal, Read};
    let root = agent.workspace()?;
    let root = root
        .canonicalize()
        .map_err(|e| format!("workspace {}: {e}", root.display()))?;
    let tracked = match scope {
        Scope::Workspace => Tracked::workspace(&root)?,
        Scope::System => Tracked::system()?,
    }
    .skipping(skip);
    let size = tracked.size();
    if size > MAX_TRACKED_BYTES {
        return Err(format!(
            "--attempts copies the tracked files for every attempt; they are {} MB (limit {} MB)",
            size / (1024 * 1024),
            MAX_TRACKED_BYTES / (1024 * 1024)
        ));
    }
    // Every attempt gets the same task, including piped input (stdin can be read once).
    let mut piped = String::new();
    if !std::io::stdin().is_terminal() {
        std::io::stdin()
            .read_to_string(&mut piped)
            .map_err(|e| format!("read stdin: {e}"))?;
    }
    let task = match (prompt.trim().is_empty(), piped.trim().is_empty()) {
        (_, true) => prompt.to_string(),
        (true, false) => piped,
        (false, false) => format!("{prompt}\n\n<input>\n{piped}\n</input>"),
    };

    let work = crate::config::data_dir()
        .join("attempts")
        .join(harness_core::new_id("best"));
    let original = work.join("original");
    tracked.save(&original)?;
    let mut results = Vec::new();
    for index in 1..=attempts {
        if index > 1 {
            tracked.restore(&original)?;
        }
        eprintln!("arh: attempt {index} of {attempts}");
        let session_path = work.join(format!("attempt-{index}.jsonl"));
        let completed = crate::agent_cli::print(
            endpoint,
            agent,
            &task,
            approve,
            Some(&session_path),
            json,
            verbose,
        )
        .unwrap_or_else(|error| {
            eprintln!("arh: attempt {index} failed: {error}");
            false
        });
        let snapshot = work.join(format!("attempt-{index}"));
        tracked.save(&snapshot)?;
        let session = SessionLog::load(&session_path).unwrap_or_default();
        results.push(Attempt {
            completed,
            verified: last_verdict(&session),
            answer: final_answer(&session),
            changes: tracked.diff(&original, &snapshot),
            snapshot,
        });
    }

    let (winner, why) = choose(endpoint, &task, &results);
    tracked.restore(&results[winner].snapshot)?;
    eprintln!("arh: kept attempt {} of {attempts} ({why})", winner + 1);
    if !json {
        println!("\n{}", results[winner].answer);
    }
    let completed = results[winner].completed;
    let _ = fs::remove_dir_all(&work);
    Ok(completed)
}

/// Pick an attempt: verified ones first, then completed ones; a judge breaks ties.
fn choose(endpoint: &EndpointArgs, task: &str, results: &[Attempt]) -> (usize, String) {
    // An attempt with no answer and no file changes did nothing; never keep it over one that
    // did something.
    let did_something =
        |a: &Attempt| !a.answer.trim().is_empty() || a.changes.trim() != "(no file changes)";
    let candidates: Vec<usize> = (0..results.len())
        .filter(|&i| did_something(&results[i]))
        .collect();
    if candidates.len() == 1 {
        return (candidates[0], "the only one that produced anything".into());
    }
    let pool: Vec<usize> = if results.iter().any(|a| a.verified == Some(true)) {
        (0..results.len())
            .filter(|&i| results[i].verified == Some(true))
            .collect()
    } else if candidates.iter().any(|&i| results[i].completed) {
        candidates
            .iter()
            .copied()
            .filter(|&i| results[i].completed)
            .collect()
    } else if !candidates.is_empty() {
        candidates
    } else {
        (0..results.len()).collect()
    };
    if pool.len() == 1 {
        return (pool[0], "the only one that passed".into());
    }
    match judge(endpoint, task, results, &pool) {
        Ok((index, reason)) => (index, format!("judge: {reason}")),
        Err(error) => {
            eprintln!("arh: judge unavailable ({error}); keeping the first candidate");
            (pool[0], "first candidate".into())
        }
    }
}

const JUDGE_SYSTEM: &str = "You compare attempts at the same task and pick the one most likely \
to be judged correct. Check each attempt against the task's exact requirements (paths, formats, \
values, constraints). Prefer an attempt whose evidence shows it works over one that only claims \
to. Where attempts disagree on an answer, reason about which is right. Reply with your reasoning \
in a few sentences, then a final line `WINNER: <number>`.";

fn judge(
    endpoint: &EndpointArgs,
    task: &str,
    results: &[Attempt],
    pool: &[usize],
) -> Result<(usize, String), String> {
    let spec = endpoint.spec()?;
    let profile = endpoint.profile(&spec)?;
    let mut prompt = format!(
        "<task>\n{}\n</task>\n",
        harness_core::truncate_middle(task, 20_000)
    );
    for &i in pool {
        prompt.push_str(&format!(
            "\n<attempt number=\"{}\">\n<final_answer>\n{}\n</final_answer>\n<changes>\n{}\n\
             </changes>\n</attempt>\n",
            i + 1,
            harness_core::truncate_middle(&results[i].answer, 6_000),
            harness_core::truncate_middle(&results[i].changes, 12_000),
        ));
    }
    let tools = ToolRegistry::new();
    let mut client = spec.client();
    let mut executor = ToolRouter::new();
    let mut approver = AutoApprove;
    // Reasoning models think at length before comparing several long attempts; the default
    // 4K budget can go entirely to reasoning and leave no verdict.
    let mut generation = harness_core::GenerationRequest::autoregressive();
    generation.stop.max_tokens = 32_768;
    let run = Agent::new(
        profile,
        LoopConfig {
            max_turns: 4,
            ..LoopConfig::default()
        },
        &tools,
        &mut client,
        &mut executor,
        &mut approver,
    )
    .with_generation(generation)
    .run(&prompt, JUDGE_SYSTEM);
    let text = run.final_text;
    let number = text
        .lines()
        .rev()
        .find_map(|line| {
            let rest = line.trim().trim_matches('*').strip_prefix("WINNER:")?;
            rest.trim().trim_matches('*').parse::<usize>().ok()
        })
        .ok_or("no WINNER line in the judge's reply")?;
    let index = number
        .checked_sub(1)
        .filter(|i| pool.contains(i))
        .ok_or(format!(
            "the judge picked {number}, which is not a candidate"
        ))?;
    // The conclusion (the line before the verdict), not the opening line of the reasoning.
    let reason = text
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty() && !line.contains("WINNER:"))
        .unwrap_or("")
        .trim()
        .to_string();
    Ok((index, crate::agent_cli::clip(&reason, 160)))
}

fn last_verdict(session: &SessionLog) -> Option<bool> {
    session
        .events
        .iter()
        .rev()
        .find_map(|event| match &event.kind {
            EventKind::Verification { passed, .. } => Some(*passed),
            _ => None,
        })
}

fn final_answer(session: &SessionLog) -> String {
    session
        .events
        .iter()
        .rev()
        .find_map(|event| match &event.kind {
            EventKind::ModelReply { text, .. } if !text.trim().is_empty() => Some(text.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

/// What changed between two copies of one root, with paths shown under that root.
fn changes(before: &Path, after: &Path, root: &Path) -> String {
    if !before.exists() && !after.exists() {
        return String::new();
    }
    let diff = Command::new("diff")
        .args(["-ruN", "--exclude=.git"])
        .arg(before)
        .arg(after)
        .output();
    match diff {
        Ok(out) if out.status.code().is_some_and(|code| code <= 1) => {
            let shown = root.display().to_string();
            let shown = shown.trim_end_matches('/');
            String::from_utf8_lossy(&out.stdout)
                .replace(&format!("{}/", before.display()), &format!("a{shown}/"))
                .replace(&format!("{}/", after.display()), &format!("b{shown}/"))
        }
        _ => format!("(diff unavailable for {})\n", root.display()),
    }
}

fn tree_size(dir: &Path, skip: &dyn Fn(&Path) -> bool) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| !skip(&entry.path()))
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => tree_size(&entry.path(), skip),
            Ok(kind) if kind.is_file() => entry.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}

/// Copy a tree (skipping what `skip` says of the source path), keeping symlinks as symlinks
/// and file permissions. Unreadable entries are left out rather than failing the copy.
fn copy_tree(from: &Path, to: &Path, skip: &dyn Fn(&Path) -> bool) -> Result<(), String> {
    fs::create_dir_all(to).map_err(|e| format!("create {}: {e}", to.display()))?;
    let Ok(entries) = fs::read_dir(from) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let source = entry.path();
        if skip(&source) {
            continue;
        }
        let target = to.join(entry.file_name());
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            #[cfg(unix)]
            if let Ok(link) = fs::read_link(&source) {
                let _ = std::os::unix::fs::symlink(link, &target);
            }
        } else if kind.is_dir() {
            copy_tree(&source, &target, skip)?;
        } else if kind.is_file() {
            let _ = fs::copy(&source, &target);
        }
    }
    Ok(())
}

/// Make `to` match `from`, touching only what differs: entries `from` lacks are removed, and
/// files are rewritten only when their bytes differ. `skip` (of the live path in `to`) marks
/// entries that are neither compared nor removed.
fn mirror(from: &Path, to: &Path, skip: &dyn Fn(&Path) -> bool) -> Result<(), String> {
    fs::create_dir_all(to).map_err(|e| format!("create {}: {e}", to.display()))?;
    if let Ok(entries) = fs::read_dir(to) {
        for entry in entries.flatten() {
            let live = entry.path();
            if skip(&live) {
                continue;
            }
            let saved = from.join(entry.file_name());
            let (Ok(live_kind), saved_kind) = (entry.file_type(), fs::symlink_metadata(&saved))
            else {
                continue;
            };
            let same_kind = saved_kind.is_ok_and(|meta| {
                let kind = meta.file_type();
                kind.is_dir() == live_kind.is_dir() && kind.is_symlink() == live_kind.is_symlink()
            });
            // An entry the snapshot couldn't have read (another user's file) was never saved;
            // leave it alone rather than mistake it for one the attempt created.
            let readable = if live_kind.is_dir() {
                fs::read_dir(&live).is_ok()
            } else {
                // Sockets, pipes and devices are never saved or removed (opening a pipe blocks).
                live_kind.is_symlink() || (live_kind.is_file() && fs::File::open(&live).is_ok())
            };
            if !same_kind && readable {
                let removed = if live_kind.is_dir() {
                    fs::remove_dir_all(&live)
                } else {
                    fs::remove_file(&live)
                };
                if let Err(error) = removed {
                    eprintln!("arh: could not remove {}: {error}", live.display());
                }
            }
        }
    }
    let Ok(entries) = fs::read_dir(from) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let saved = entry.path();
        let live = to.join(entry.file_name());
        if skip(&live) {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            #[cfg(unix)]
            {
                let link = fs::read_link(&saved).map_err(|e| e.to_string())?;
                if fs::read_link(&live).ok().as_ref() != Some(&link) {
                    let _ = fs::remove_file(&live);
                    std::os::unix::fs::symlink(&link, &live)
                        .map_err(|e| format!("link {}: {e}", live.display()))?;
                }
            }
        } else if kind.is_dir() {
            mirror(&saved, &live, skip)?;
        } else if kind.is_file() {
            let same = fs::metadata(&live)
                .ok()
                .zip(entry.metadata().ok())
                .is_some_and(|(a, b)| a.len() == b.len())
                && fs::read(&live).ok() == fs::read(&saved).ok();
            if !same && let Err(error) = fs::copy(&saved, &live) {
                eprintln!("arh: could not restore {}: {error}", live.display());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_exactly_and_only_touches_what_changed() {
        let base = std::env::temp_dir().join(harness_core::new_id("arh-mirror"));
        let live = base.join("live");
        fs::create_dir_all(live.join("src")).unwrap();
        fs::create_dir_all(live.join(".cache/pip")).unwrap();
        fs::write(live.join("src/lib.rs"), "fn a() {}").unwrap();
        fs::write(live.join("README"), "hi").unwrap();
        fs::write(live.join(".cache/pip/wheel"), "cached").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("README", live.join("link")).unwrap();
        let tracked = Tracked {
            roots: vec![live.clone()],
            skip_paths: Vec::new(),
            skip_names: CACHE_NAMES,
        };
        let saved = base.join("saved");
        tracked.save(&saved).unwrap();
        assert!(!saved.join("r0/.cache").exists());
        // An attempt edits, adds, deletes, builds, and fills a cache.
        fs::write(live.join("src/lib.rs"), "fn b() {}").unwrap();
        fs::write(live.join("new.txt"), "x").unwrap();
        fs::remove_file(live.join("README")).unwrap();
        fs::create_dir_all(live.join("build/out")).unwrap();
        fs::write(live.join(".cache/pip/other"), "more").unwrap();
        let after = base.join("after");
        tracked.save(&after).unwrap();
        let diff = tracked.diff(&saved, &after);
        assert!(
            diff.contains("fn b() {}") || diff.contains("diff unavailable"),
            "{diff}"
        );
        assert!(
            diff.contains(&format!("b{}/src/lib.rs", live.display()))
                || diff.contains("unavailable"),
            "{diff}"
        );
        tracked.restore(&saved).unwrap();
        assert_eq!(
            fs::read_to_string(live.join("src/lib.rs")).unwrap(),
            "fn a() {}"
        );
        assert_eq!(fs::read_to_string(live.join("README")).unwrap(), "hi");
        assert!(!live.join("new.txt").exists() && !live.join("build").exists());
        #[cfg(unix)]
        assert_eq!(
            fs::read_link(live.join("link")).unwrap(),
            PathBuf::from("README")
        );
        // Caches are not the task's files: left as they are.
        assert!(live.join(".cache/pip/other").exists());
        // Skipped paths (this run's own log) are never rewound.
        let log = live.join("events.jsonl");
        fs::write(&log, "line 1\n").unwrap();
        let tracked = Tracked {
            roots: vec![live.clone()],
            skip_paths: Vec::new(),
            skip_names: CACHE_NAMES,
        }
        .skipping(std::slice::from_ref(&log));
        let start = base.join("start");
        tracked.save(&start).unwrap();
        fs::write(&log, "line 1\nline 2\n").unwrap();
        tracked.restore(&start).unwrap();
        assert_eq!(fs::read_to_string(&log).unwrap(), "line 1\nline 2\n");
        // And the winning attempt can be put back.
        tracked.restore(&after).unwrap();
        assert_eq!(
            fs::read_to_string(live.join("src/lib.rs")).unwrap(),
            "fn b() {}"
        );
        assert!(live.join("new.txt").exists());
        let _ = fs::remove_dir_all(&base);
    }
}
