//! Workspace checkpoints for `/revert`.
//!
//! Before each prompt the workspace is committed to a private git store under arh's data
//! directory (`--git-dir` there, `--work-tree` the workspace), so the project's own repository,
//! index, and history are never touched. Files the project ignores (.gitignore) are not
//! tracked, and so never restored or deleted.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Workspaces with more files than this (after .gitignore) are not checkpointed.
const MAX_FILES: usize = 20_000;

/// A review is local UI data. It is never attached to a prompt or session log.
#[derive(Debug)]
pub struct Change {
    pub path: String,
    pub lines: Option<(usize, usize)>,
    pub patch: String,
}

#[derive(Debug, Default)]
pub struct Changes {
    pub files: Vec<Change>,
    pub truncated: bool,
}

#[derive(Clone, Debug)]
pub struct Checkpoints {
    git_dir: PathBuf,
    root: PathBuf,
}

impl Checkpoints {
    /// The store for `root`, created on first use. `Err` says why checkpoints are off.
    pub fn open(root: &Path, store: &Path) -> Result<Self, String> {
        let root = root
            .canonicalize()
            .map_err(|e| format!("workspace {}: {e}", root.display()))?;
        let home = std::env::var_os("HOME").map(PathBuf::from);
        if root.parent().is_none() || home.as_deref() == Some(root.as_path()) {
            return Err("checkpoints are off in a home or root folder".into());
        }
        let key = {
            use sha2::{Digest, Sha256};
            let digest = Sha256::digest(root.display().to_string().as_bytes());
            digest[..8]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let git_dir = store.join(key);
        let this = Self { git_dir, root };
        if !this.git_dir.join("HEAD").exists() {
            std::fs::create_dir_all(&this.git_dir).map_err(|e| e.to_string())?;
            let init = Command::new("git")
                .args(["init", "--bare", "-q"])
                .arg(&this.git_dir)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map_err(|e| format!("git is needed for checkpoints: {e}"))?;
            if !init.success() {
                return Err("git init failed".into());
            }
            for (key, value) in [
                ("core.bare", "false"),
                ("core.autocrlf", "false"),
                ("commit.gpgsign", "false"),
                ("user.name", "arh"),
                ("user.email", "arh@localhost"),
            ] {
                this.git(&["config", key, value])?;
            }
        }
        let files = this.git(&["ls-files", "--cached", "--others", "--exclude-standard"])?;
        let count = files.lines().count();
        if count > MAX_FILES {
            return Err(format!(
                "checkpoints are off: {count} files (limit {MAX_FILES}); add a .gitignore"
            ));
        }
        Ok(this)
    }

    fn command(&self) -> Command {
        let mut command = Command::new("git");
        // Editors and Git hooks can export their own index. Never let a
        // checkpoint operation use it, including in a linked worktree.
        command
            .env_remove("GIT_INDEX_FILE")
            .env_remove("GIT_COMMON_DIR")
            .env_remove("GIT_OBJECT_DIRECTORY")
            .arg("--git-dir")
            .arg(&self.git_dir)
            .arg("--work-tree")
            .arg(&self.root)
            .current_dir(&self.root)
            .stdin(Stdio::null());
        command
    }

    fn git(&self, args: &[&str]) -> Result<String, String> {
        Self::run(self.command(), args)
    }

    fn run(mut command: Command, args: &[&str]) -> Result<String, String> {
        let out = command
            .args(args)
            .output()
            .map_err(|e| format!("git: {e}"))?;
        if out.status.success() {
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            Err(format!(
                "git {}: {}",
                args.first().unwrap_or(&""),
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
    }

    /// Commit the workspace as it is now; returns the commit id.
    pub fn snapshot(&self, label: &str) -> Result<String, String> {
        self.git(&["add", "-A", "."])?;
        self.git(&["commit", "-q", "--allow-empty", "--no-verify", "-m", label])?;
        Ok(self.git(&["rev-parse", "HEAD"])?.trim().to_string())
    }

    /// Compare the workspace (including new files) with the pre-prompt snapshot.
    /// An intent-to-add entry records a path without storing its new contents.
    /// Both the user's staging area and the checkpoint writer keep their indexes.
    pub fn review(&self, commit: &str) -> Result<Changes, String> {
        self.changes(commit, true)
    }

    pub fn summary(&self, commit: &str) -> Result<Changes, String> {
        self.changes(commit, false)
    }

    fn changes(&self, commit: &str, include_patch: bool) -> Result<Changes, String> {
        let index = self.git_dir.join(harness_core::new_id("review-index"));
        let command = || {
            let mut c = self.command();
            c.env("GIT_INDEX_FILE", &index);
            c
        };
        let result = (|| {
            Self::run(command(), &["read-tree", commit])?;
            Self::run(command(), &["add", "--intent-to-add", "--all", "--", "."])?;
            let mut diff = command();
            diff.args([
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--ita-invisible-in-index",
                "--numstat",
                "-z",
            ]);
            if include_patch {
                diff.arg("--patch");
            }

            // A single Git invocation keeps the byte-delimited paths, stats and
            // patches in the same order, even when other editors are active.
            const LIMIT: u64 = 2 * 1024 * 1024;
            let mut child = diff
                .args([commit, "--"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| e.to_string())?;
            let mut data = Vec::new();
            let read = child
                .stdout
                .take()
                .expect("piped diff")
                .take(LIMIT + 1)
                .read_to_end(&mut data);
            let truncated = data.len() as u64 > LIMIT;
            if truncated || read.is_err() {
                let _ = child.kill();
            }
            let status = child.wait().map_err(|e| e.to_string())?;
            read.map_err(|e| e.to_string())?;
            if !truncated && !status.success() {
                return Err("could not render checkpoint diff".into());
            }
            data.truncate(LIMIT as usize);
            parse_changes(&data, truncated)
        })();
        let _ = std::fs::remove_file(index);
        result
    }

    /// Files that differ between a checkpoint and the workspace now.
    pub fn changed_since(&self, commit: &str) -> Result<Vec<String>, String> {
        self.git(&["add", "-A", "."])?;
        Ok(self
            .git(&["diff", "--cached", "--name-only", commit])?
            .lines()
            .map(str::to_string)
            .collect())
    }

    /// Lines added and removed since `commit` (what a restore would undo).
    pub fn line_stats(&self, commit: &str) -> Result<(usize, usize), String> {
        self.git(&["add", "-A", "."])?;
        let mut added = 0;
        let mut removed = 0;
        for line in self
            .git(&["diff", "--cached", "--numstat", commit])?
            .lines()
        {
            let mut parts = line.split_whitespace();
            // Binary files show "-".
            added += parts
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0);
            removed += parts
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0);
        }
        Ok((added, removed))
    }

    /// Put the workspace back as it was at `commit`: changed files are restored, files created
    /// since are removed. The current state is committed first, so a revert can be undone.
    pub fn restore(&self, commit: &str) -> Result<Vec<String>, String> {
        let changed = self.changed_since(commit)?;
        self.snapshot("before revert")?;
        self.git(&["read-tree", "--reset", "-u", commit])?;
        Ok(changed)
    }
}

fn parse_changes(data: &[u8], truncated: bool) -> Result<Changes, String> {
    let raw = String::from_utf8_lossy(data);
    let (stats, patch) = match raw.split_once("\0\0") {
        Some(parts) => parts,
        // A truncated path is never selectable.
        None => (raw.rsplit_once('\0').map_or("", |(stats, _)| stats), ""),
    };
    let mut patches = patch.split("\ndiff --git ");
    let mut files = Vec::new();
    for record in stats.split_terminator('\0') {
        let mut fields = record.splitn(3, '\t');
        let added = fields.next().and_then(|s| s.parse().ok());
        let removed = fields.next().and_then(|s| s.parse().ok());
        let path = fields.next().ok_or("invalid diff statistics")?;
        // The file title uses the original UTF-8 path instead of Git's quoting.
        let patch = patches
            .next()
            .and_then(|diff| diff.split_once('\n'))
            .map_or("", |(_, body)| body);
        files.push(Change {
            path: path
                .chars()
                .map(|c| if c.is_control() { '�' } else { c })
                .collect(),
            lines: added.zip(removed),
            patch: patch.to_string(),
        });
    }
    Ok(Changes { files, truncated })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_is_relative_to_the_prompt_and_leaves_both_indexes_untouched() {
        let base = std::env::temp_dir().join(harness_core::new_id("arh-review"));
        let root = base.join("project");
        std::fs::create_dir_all(&root).unwrap();
        let git = |args: &[&str]| {
            let result = Command::new("git")
                .current_dir(&root)
                .args(args)
                .output()
                .unwrap();
            assert!(result.status.success());
            result.stdout
        };
        git(&["init", "-q"]);
        std::fs::write(root.join("a file.txt"), "staged\n").unwrap();
        git(&["add", "a file.txt"]);
        std::fs::write(root.join("a file.txt"), "my draft\n").unwrap();
        std::fs::write(root.join(".gitignore"), "private.txt\n").unwrap();
        std::fs::write(root.join("gone"), "remove me\n").unwrap();
        let store = Checkpoints::open(&root, &base.join("store")).unwrap();
        let commit = store.snapshot("before").unwrap();
        assert!(store.review(&commit).unwrap().files.is_empty());
        let user_index = git(&["ls-files", "--stage"]);
        let private = std::fs::read(store.git_dir.join("index")).unwrap();
        std::fs::write(root.join("a file.txt"), "updated\n").unwrap();
        std::fs::write(root.join("b.bin"), [0, 1, 2, 3]).unwrap();
        std::fs::write(root.join("new 文件"), "first\nsecond\n").unwrap();
        std::fs::write(root.join("private.txt"), "ignored").unwrap();
        std::fs::remove_file(root.join("gone")).unwrap();
        let summary = store.summary(&commit).unwrap();
        assert!(summary.files.iter().all(|f| f.patch.is_empty()));
        let result = store.review(&commit).unwrap();
        let counts = |changes: &Changes| {
            changes
                .files
                .iter()
                .map(|file| (file.path.clone(), file.lines))
                .collect::<Vec<_>>()
        };
        assert_eq!(counts(&summary), counts(&result));
        assert!(!result.truncated);
        assert_eq!(result.files.len(), 4);
        let file = |name: &str| result.files.iter().find(|f| f.path == name).unwrap();
        assert_eq!(file("a file.txt").lines, Some((1, 1)));
        assert!(file("a file.txt").patch.contains("-my draft\n+updated"));
        assert_eq!(file("b.bin").lines, None);
        assert!(file("gone").patch.contains("-remove me"));
        assert_eq!(file("new 文件").lines, Some((2, 0)));
        assert!(file("new 文件").patch.contains("+first"));
        assert_eq!(git(&["ls-files", "--stage"]), user_index);
        assert_eq!(std::fs::read(store.git_dir.join("index")).unwrap(), private);
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn restores_edits_and_removes_new_files_without_touching_the_projects_git() {
        let base = std::env::temp_dir().join(harness_core::new_id("arh-ckpt"));
        let root = base.join("proj");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.rs"), "one").unwrap();
        std::fs::write(root.join(".gitignore"), "target/\n").unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::write(root.join("target/big.bin"), "build output").unwrap();
        let store = base.join("store");
        let checkpoints = Checkpoints::open(&root, &store).unwrap();
        let before = checkpoints.snapshot("prompt 1").unwrap();
        // The agent edits, creates, deletes, and builds.
        std::fs::write(root.join("src/a.rs"), "two").unwrap();
        std::fs::write(root.join("src/new.rs"), "new").unwrap();
        std::fs::remove_file(root.join(".gitignore")).unwrap();
        std::fs::write(root.join(".gitignore"), "target/\n").unwrap();
        std::fs::write(root.join("target/big.bin"), "rebuilt").unwrap();
        assert_eq!(checkpoints.line_stats(&before).unwrap(), (2, 1));
        let mut changed = checkpoints.restore(&before).unwrap();
        changed.sort();
        assert_eq!(changed, vec!["src/a.rs", "src/new.rs"]);
        assert_eq!(
            std::fs::read_to_string(root.join("src/a.rs")).unwrap(),
            "one"
        );
        assert!(!root.join("src/new.rs").exists());
        // Ignored files are not the agent's work to undo: left alone.
        assert_eq!(
            std::fs::read_to_string(root.join("target/big.bin")).unwrap(),
            "rebuilt"
        );
        // A revert can itself be undone: the state before it was committed.
        assert!(
            checkpoints
                .git(&["log", "--oneline"])
                .unwrap()
                .contains("before revert")
        );
        // The project has no .git of its own and still doesn't.
        assert!(!root.join(".git").exists());
        let _ = std::fs::remove_dir_all(&base);
    }
}
