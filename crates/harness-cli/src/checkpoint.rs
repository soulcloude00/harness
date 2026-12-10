//! Workspace checkpoints for `/revert`.
//!
//! Before each prompt the workspace is committed to a private git store under arh's data
//! directory (`--git-dir` there, `--work-tree` the workspace), so the project's own repository,
//! index, and history are never touched. Files the project ignores (.gitignore) are not
//! tracked, and so never restored or deleted.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Workspaces with more files than this (after .gitignore) are not checkpointed.
const MAX_FILES: usize = 20_000;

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

    fn git(&self, args: &[&str]) -> Result<String, String> {
        let out = Command::new("git")
            .arg("--git-dir")
            .arg(&self.git_dir)
            .arg("--work-tree")
            .arg(&self.root)
            .args(args)
            .current_dir(&self.root)
            .stdin(Stdio::null())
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

#[cfg(test)]
mod tests {
    use super::*;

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
