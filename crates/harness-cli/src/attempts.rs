//! Best-of-N for headless runs (`arh -p --attempts N`).
//!
//! Each attempt starts from the same workspace: the workspace is snapshotted first, every
//! attempt's result is snapshotted after it, and the original is restored before the next one.
//! A verify hook's verdict picks the winner when there is one; otherwise a model judge compares
//! the attempts' answers and changes. The winner's files are then restored into the workspace.
//!
//! Only the workspace is isolated. Changes elsewhere (installed packages, /tmp) carry over from
//! one attempt to the next.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use harness_core::{
    Agent, AutoApprove, EventKind, LoopConfig, SessionLog, ToolRegistry, ToolRouter,
};

use crate::agent_cli::{AgentArgs, ApprovalMode, EndpointArgs};

/// Workspaces bigger than this are not snapshotted (each attempt copies it twice).
const MAX_WORKSPACE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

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
) -> Result<bool, String> {
    use std::io::{IsTerminal, Read};
    let root = agent.workspace()?;
    let root = root
        .canonicalize()
        .map_err(|e| format!("workspace {}: {e}", root.display()))?;
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if root.parent().is_none() || home.as_deref() == Some(root.as_path()) {
        return Err(format!(
            "--attempts restores the workspace between attempts; run it in a project folder, \
             not {}",
            root.display()
        ));
    }
    let size = tree_size(&root);
    if size > MAX_WORKSPACE_BYTES {
        return Err(format!(
            "--attempts copies the workspace for every attempt; {} is {} MB (limit {} MB)",
            root.display(),
            size / (1024 * 1024),
            MAX_WORKSPACE_BYTES / (1024 * 1024)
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
    copy_tree(&root, &original)?;
    let mut results = Vec::new();
    for index in 1..=attempts {
        if index > 1 {
            mirror(&original, &root)?;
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
        copy_tree(&root, &snapshot)?;
        let session = SessionLog::load(&session_path).unwrap_or_default();
        results.push(Attempt {
            completed,
            verified: last_verdict(&session),
            answer: final_answer(&session),
            changes: changes(&original, &snapshot),
            snapshot,
        });
    }

    let (winner, why) = choose(endpoint, &task, &results);
    mirror(&results[winner].snapshot, &root)?;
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
    let pool: Vec<usize> = if results.iter().any(|a| a.verified == Some(true)) {
        (0..results.len())
            .filter(|&i| results[i].verified == Some(true))
            .collect()
    } else if results.iter().any(|a| a.completed) {
        (0..results.len())
            .filter(|&i| results[i].completed)
            .collect()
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
    let run = Agent::new(
        profile,
        LoopConfig {
            max_turns: 2,
            ..LoopConfig::default()
        },
        &tools,
        &mut client,
        &mut executor,
        &mut approver,
    )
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
    let reason = text
        .lines()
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

/// What an attempt changed: a unified diff when `diff` is available, else a file list.
fn changes(original: &Path, snapshot: &Path) -> String {
    let diff = Command::new("diff")
        .args(["-ruN", "--exclude=.git"])
        .arg(original)
        .arg(snapshot)
        .output();
    if let Ok(out) = diff
        && out.status.code().is_some_and(|code| code <= 1)
    {
        let text = String::from_utf8_lossy(&out.stdout)
            .replace(&format!("{}/", original.display()), "a/")
            .replace(&format!("{}/", snapshot.display()), "b/");
        return if text.trim().is_empty() {
            "(no file changes in the workspace)".into()
        } else {
            text
        };
    }
    "(diff unavailable)".into()
}

fn tree_size(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => tree_size(&entry.path()),
            Ok(kind) if kind.is_file() => entry.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}

/// Copy a directory tree, keeping symlinks as symlinks and file permissions.
fn copy_tree(from: &Path, to: &Path) -> Result<(), String> {
    fs::create_dir_all(to).map_err(|e| format!("create {}: {e}", to.display()))?;
    for entry in fs::read_dir(from)
        .map_err(|e| format!("read {}: {e}", from.display()))?
        .flatten()
    {
        let source = entry.path();
        let target = to.join(entry.file_name());
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_symlink() {
            #[cfg(unix)]
            {
                let link = fs::read_link(&source).map_err(|e| e.to_string())?;
                std::os::unix::fs::symlink(link, &target)
                    .map_err(|e| format!("link {}: {e}", target.display()))?;
            }
        } else if kind.is_dir() {
            copy_tree(&source, &target)?;
        } else if kind.is_file() {
            fs::copy(&source, &target).map_err(|e| format!("copy {}: {e}", source.display()))?;
        }
    }
    Ok(())
}

/// Make `to` an exact copy of `from`: remove what `from` lacks, then copy everything over.
fn mirror(from: &Path, to: &Path) -> Result<(), String> {
    for entry in fs::read_dir(to)
        .map_err(|e| format!("read {}: {e}", to.display()))?
        .flatten()
    {
        let path = entry.path();
        let removed = match entry.file_type() {
            Ok(kind) if kind.is_dir() => fs::remove_dir_all(&path),
            _ => fs::remove_file(&path),
        };
        removed.map_err(|e| format!("remove {}: {e}", path.display()))?;
    }
    copy_tree(from, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_restores_a_tree_exactly() {
        let base = std::env::temp_dir().join(harness_core::new_id("arh-mirror"));
        let (a, b) = (base.join("a"), base.join("b"));
        fs::create_dir_all(a.join("src")).unwrap();
        fs::write(a.join("src/lib.rs"), "fn a() {}").unwrap();
        fs::write(a.join("README"), "hi").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("README", a.join("link")).unwrap();
        copy_tree(&a, &b).unwrap();
        // The attempt edits, adds, and deletes.
        fs::write(b.join("src/lib.rs"), "fn b() {}").unwrap();
        fs::write(b.join("new.txt"), "x").unwrap();
        fs::remove_file(b.join("README")).unwrap();
        fs::create_dir_all(b.join("build/out")).unwrap();
        let diff = changes(&a, &b);
        assert!(
            diff.contains("fn b() {}") || diff == "(diff unavailable)",
            "{diff}"
        );
        mirror(&a, &b).unwrap();
        assert_eq!(
            fs::read_to_string(b.join("src/lib.rs")).unwrap(),
            "fn a() {}"
        );
        assert_eq!(fs::read_to_string(b.join("README")).unwrap(), "hi");
        assert!(!b.join("new.txt").exists() && !b.join("build").exists());
        #[cfg(unix)]
        assert_eq!(
            fs::read_link(b.join("link")).unwrap(),
            PathBuf::from("README")
        );
        let _ = fs::remove_dir_all(&base);
    }
}
