use std::fs;
use std::path::{Path, PathBuf};

use crate::model::{CampaignConfig, CampaignLedger, EventRecord, ResearchMode, unix_now};
use crate::templates::{
    BENCHMARK_RUNNER, BENCHMARK_SH, BENCHMARK_STRATEGY, DEFAULT_SYNTHESIS, LITERATURE_EVALUATOR,
    META_EVALUATOR, TRAINING_PREPARE, TRAINING_TRAIN, program_markdown,
};

#[derive(Clone, Debug)]
pub struct CampaignStore {
    pub root: PathBuf,
}

impl CampaignStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn init(config: CampaignConfig) -> Result<Self, String> {
        fs::create_dir_all(&config.root)
            .map_err(|e| format!("create {}: {e}", config.root.display()))?;
        let store = Self::new(config.root.clone());
        fs::create_dir_all(store.harness_dir().join("artifacts"))
            .map_err(|e| format!("create harness artifacts: {e}"))?;
        if store.ledger_path().exists() {
            return Err(format!(
                "campaign already exists at {}",
                store.ledger_path().display()
            ));
        }

        let program_path = config.root.join("program.md");
        if !program_path.exists() {
            fs::write(&program_path, program_markdown(config.mode, &config.name))
                .map_err(|e| format!("write {}: {e}", program_path.display()))?;
        }
        match config.mode {
            ResearchMode::Literature => {
                write_if_missing(&config.root.join("synthesis.md"), DEFAULT_SYNTHESIS)?;
                write_executable_if_missing(
                    &config.root.join(".research-harness/evaluate.py"),
                    LITERATURE_EVALUATOR,
                )?;
            }
            ResearchMode::Meta => {
                write_executable_if_missing(
                    &config.root.join(".research-harness/meta_evaluate.py"),
                    META_EVALUATOR,
                )?;
            }
            ResearchMode::Training => {
                write_executable_if_missing(&config.root.join("prepare.py"), TRAINING_PREPARE)?;
                write_executable_if_missing(&config.root.join("train.py"), TRAINING_TRAIN)?;
            }
            ResearchMode::Benchmark => {
                write_executable_if_missing(&config.root.join("bench.sh"), BENCHMARK_SH)?;
                write_executable_if_missing(&config.root.join("bench.py"), BENCHMARK_RUNNER)?;
                write_executable_if_missing(
                    &config.root.join("src/strategy.py"),
                    BENCHMARK_STRATEGY,
                )?;
            }
        }

        let ledger = CampaignLedger::new(config);
        store.save(&ledger)?;
        store.event("info", "campaign initialized")?;
        Ok(store)
    }

    pub fn open(root: impl Into<PathBuf>) -> Result<Self, String> {
        let store = Self::new(root);
        if !store.ledger_path().exists() {
            return Err(format!(
                "no campaign ledger at {}",
                store.ledger_path().display()
            ));
        }
        Ok(store)
    }

    pub fn harness_dir(&self) -> PathBuf {
        self.root.join(".research-harness")
    }

    pub fn ledger_path(&self) -> PathBuf {
        self.harness_dir().join("ledger.json")
    }

    pub fn events_path(&self) -> PathBuf {
        self.harness_dir().join("events.jsonl")
    }

    pub fn report_path(&self) -> PathBuf {
        self.harness_dir().join("report.md")
    }

    pub fn load(&self) -> Result<CampaignLedger, String> {
        let raw = fs::read_to_string(self.ledger_path())
            .map_err(|e| format!("read {}: {e}", self.ledger_path().display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("parse {}: {e}", self.ledger_path().display()))
    }

    pub fn save(&self, ledger: &CampaignLedger) -> Result<(), String> {
        fs::create_dir_all(self.harness_dir())
            .map_err(|e| format!("create {}: {e}", self.harness_dir().display()))?;
        let mut ledger = ledger.clone();
        ledger.updated_at = unix_now();
        let tmp = self.harness_dir().join("ledger.json.tmp");
        let data =
            serde_json::to_string_pretty(&ledger).map_err(|e| format!("serialize ledger: {e}"))?;
        fs::write(&tmp, data).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        fs::rename(&tmp, self.ledger_path())
            .map_err(|e| format!("replace {}: {e}", self.ledger_path().display()))
    }

    pub fn event(&self, level: &str, message: &str) -> Result<(), String> {
        fs::create_dir_all(self.harness_dir())
            .map_err(|e| format!("create {}: {e}", self.harness_dir().display()))?;
        let event = EventRecord {
            at: unix_now(),
            level: level.into(),
            message: message.into(),
        };
        let line =
            serde_json::to_string(&event).map_err(|e| format!("serialize event: {e}"))? + "\n";
        use std::io::Write;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.events_path())
            .map_err(|e| format!("open {}: {e}", self.events_path().display()))?;
        file.write_all(line.as_bytes())
            .map_err(|e| format!("append {}: {e}", self.events_path().display()))
    }

    pub fn events(&self, limit: usize) -> Vec<EventRecord> {
        let Ok(raw) = fs::read_to_string(self.events_path()) else {
            return Vec::new();
        };
        raw.lines()
            .filter_map(|line| serde_json::from_str::<EventRecord>(line).ok())
            .rev()
            .take(limit)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }

    pub fn experiment_dir(&self, experiment_id: &str) -> Result<PathBuf, String> {
        let path = self.harness_dir().join("artifacts").join(experiment_id);
        fs::create_dir_all(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
        Ok(path)
    }

    pub fn write_text(&self, relative: impl AsRef<Path>, text: &str) -> Result<PathBuf, String> {
        let path = self.harness_dir().join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(path)
    }
}

pub fn discover_campaigns(base: impl AsRef<Path>, max_depth: usize) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut stack = vec![(base.as_ref().to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > max_depth {
            continue;
        }
        if dir.join(".research-harness/ledger.json").exists() {
            roots.push(dir.clone());
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if matches!(
                name.as_str(),
                "target" | ".git" | "node_modules" | "Library" | "Applications"
            ) {
                continue;
            }
            stack.push((path, depth + 1));
        }
    }
    roots.sort();
    roots
}

fn write_if_missing(path: &Path, text: &str) -> Result<(), String> {
    if !path.exists() {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

fn write_executable_if_missing(path: &Path, text: &str) -> Result<(), String> {
    write_if_missing(path, text)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions)
            .map_err(|e| format!("chmod {}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates::default_config;

    fn temp_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "harness-store-test-{}-{}",
            name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn initializes_and_round_trips_a_ledger() {
        let root = temp_root("roundtrip");
        let config = default_config(ResearchMode::Literature, root.clone(), "Round Trip");
        let store = CampaignStore::init(config).unwrap();
        assert!(root.join("program.md").exists());
        assert!(root.join("synthesis.md").exists());
        assert!(root.join(".research-harness/evaluate.py").exists());
        let ledger = store.load().unwrap();
        assert_eq!(ledger.config.name, "Round Trip");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn refuses_to_reinitialize() {
        let root = temp_root("twice");
        let config = default_config(ResearchMode::Benchmark, root.clone(), "Twice");
        let store = CampaignStore::init(config.clone()).unwrap();
        assert!(CampaignStore::init(config).is_err());
        assert!(store.load().is_ok());
        let _ = fs::remove_dir_all(root);
    }
}
