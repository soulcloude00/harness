//! Evidence is scoped to a suite and execution settings. Only a filtered, throwaway
//! snapshot of search data crosses from the evaluator to the proposer.

use std::fs;
use std::path::{Path, PathBuf};

use harness_core::{
    CandidateScore, EndpointSpec, HarnessConfig, ModelProfile, RunRecord, SuiteTask,
};
use sha2::{Digest, Sha256};

use super::{AgentArgs, ProposalsOnly, VIEW_README, candidate_notes, frontier_markdown};

pub(super) struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(prefix: &str) -> Result<Self, String> {
        let mut bytes = [0_u8; 16];
        getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
        let path =
            std::env::temp_dir().join(format!("arh-{prefix}-{:032x}", u128::from_le_bytes(bytes)));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&path)
            .map_err(|e| format!("create {prefix} workspace: {e}"))?;
        Ok(Self(path.canonicalize().map_err(|e| e.to_string())?))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn atomic_write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    let tmp = path.with_extension(harness_core::new_id("tmp"));
    fs::write(&tmp, bytes)
        .and_then(|()| fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("write {}: {e}", path.display())
        })
}

/// Changing tasks, endpoint, budgets, effort or evaluator protocol starts a separate
/// study. Store only the digest. URLs and command line overrides may contain secrets.
pub(super) fn study_key(
    tasks: &[SuiteTask],
    spec: &EndpointSpec,
    profile: &ModelProfile,
    base: &AgentArgs,
    runs: usize,
    effort: Option<&str>,
    comparison: Option<&str>,
) -> String {
    let values = serde_json::json!({
        // Start a new study when agent behavior changes, too. A baseline
        // recorded before context recovery and log folding is not comparable.
        "protocol": 5,
        // A direct comparison measures all seeds afresh. Its held-out results
        // and search traces must never become inputs to another optimization.
        "comparison": comparison,
        "suite": tasks, "runs": runs, "endpoint": spec.endpoint, "model": spec.model,
        "url": spec.base_url, "profile": profile, "effort": effort,
        "system": base.system, "sandbox": base.sandbox, "rules": base.rules,
        "read_only": base.read_only, "no_tools": base.no_tools, "no_network": base.no_network,
        "max_turns": base.max_turns, "max_tokens": base.max_tokens,
        "max_cost": base.max_cost, "timeout": base.timeout,
    });
    format!("{:x}", Sha256::digest(values.to_string()))
}

fn valid_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn active_store(root: &Path) -> PathBuf {
    let key = fs::read_to_string(root.join("active-study")).unwrap_or_default();
    if valid_key(&key) {
        root.join("studies").join(key)
    } else {
        root.to_path_buf()
    }
}

/// Preserve the original flat layout for the first study. Legacy scores, with no
/// execution fingerprint, stay on disk and are never used for an automatic decision.
pub(super) fn select_store(root: &Path, key: &str, tasks: &[SuiteTask]) -> Result<PathBuf, String> {
    let pointer = root.join("active-study");
    if pointer.try_exists().map_err(|e| e.to_string())? {
        let active = fs::read_to_string(&pointer).map_err(|e| e.to_string())?;
        if !active.is_empty() && !valid_key(&active) {
            return Err(format!(
                "{} contains unrelated data. Choose a separate store.",
                pointer.display()
            ));
        }
    }
    let first = fs::read_to_string(root.join("study.sha256")).ok();
    // A user may point --store at a directory that already contains their work.
    // Only claim a new flat store if every evaluator-owned path is available.
    let vacant = |name: &str| {
        root.join(name)
            .symlink_metadata()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    };
    let flat = first.as_deref() == Some(key)
        || (first.is_none()
            && [
                "README.md",
                "suite.jsonl",
                "batch",
                "candidates",
                "proposals",
                "proposer-logs",
                "optimizer.jsonl",
                "events.jsonl",
                "usage.json",
                "frontier.md",
                "test.md",
                "study.sha256",
                "active-study",
            ]
            .into_iter()
            .all(vacant));
    let dir = if flat {
        root.to_path_buf()
    } else {
        root.join("studies").join(key)
    };
    fs::create_dir_all(dir.join("proposals")).map_err(|e| e.to_string())?;
    write_suite(&dir, tasks.iter())?;
    atomic_write(&dir.join("study.sha256"), key)?;
    atomic_write(&pointer, if flat { "" } else { key })?;
    Ok(dir)
}

fn write_suite<'a>(dir: &Path, tasks: impl Iterator<Item = &'a SuiteTask>) -> Result<(), String> {
    let mut bytes = Vec::new();
    for t in tasks {
        serde_json::to_writer(&mut bytes, t).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
    }
    atomic_write(&dir.join("suite.jsonl"), bytes)
}

fn copy_regular(from: &Path, to: &Path) -> Result<(), String> {
    if !from.symlink_metadata().is_ok_and(|m| m.is_file()) {
        return Err(format!("expected regular file {}", from.display()));
    }
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::copy(from, to).map_err(|e| format!("copy {}: {e}", from.display()))?;
    Ok(())
}

/// The same exact set of files is copied, compared, and installed. Symlinks,
/// special files and generated bytecode must never become candidate inputs.
pub(super) fn plugin_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    fn visit(root: &Path, path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        let meta = path.symlink_metadata().map_err(|e| e.to_string())?;
        if meta.is_file() {
            out.push(path.strip_prefix(root).map_err(|e| e.to_string())?.into());
        } else if meta.is_dir() {
            for child in fs::read_dir(path).map_err(|e| e.to_string())? {
                let child = child.map_err(|e| e.to_string())?;
                if child.file_name() != "__pycache__" {
                    visit(root, &child.path(), out)?;
                }
            }
        } else {
            return Err(format!("invalid plugin path {}", path.display()));
        }
        Ok(())
    }
    let mut files = Vec::new();
    for kind in ["tools", "hooks"] {
        let path = dir.join(kind);
        if path.try_exists().map_err(|e| e.to_string())? {
            visit(dir, &path, &mut files)?;
        }
    }
    files.sort();
    Ok(files)
}

pub(super) fn copy_plugins(from: &Path, to: &Path) -> Result<(), String> {
    for file in plugin_files(from)? {
        copy_regular(&from.join(&file), &to.join(&file))?;
    }
    Ok(())
}

pub(crate) fn copy_harness(from: &Path, to: &Path) -> Result<(), String> {
    copy_regular(&from.join("config.json"), &to.join("config.json"))?;
    copy_plugins(from, to)
}

pub(super) fn scripts_digest(config: &HarnessConfig) -> Result<Vec<u8>, String> {
    let mut hash = Sha256::new();
    if let Some(dir) = &config.base_dir {
        for rel in plugin_files(dir)? {
            hash.update(rel.as_os_str().as_encoded_bytes());
            hash.update([0]);
            hash.update(Sha256::digest(
                fs::read(dir.join(&rel)).map_err(|e| e.to_string())?,
            ));
        }
    }
    Ok(hash.finalize().to_vec())
}

pub(super) fn fingerprint(config: &HarnessConfig) -> Result<String, String> {
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(config).map_err(|e| e.to_string())?);
    hash.update(scripts_digest(config)?);
    Ok(format!("{:x}", hash.finalize()))
}

/// The check log lives on the same relative path as its trace, including split
/// and batch. Do not follow paths supplied in arbitrary score files outside the store.
pub(crate) fn check_path(dir: &Path, run: &RunRecord) -> Option<PathBuf> {
    let suffix = Path::new(&run.trace).strip_prefix("traces").ok()?;
    if !suffix
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        return None;
    }
    Some(dir.join("checks").join(suffix).with_extension("log"))
}

pub(super) fn materialize(root: &Path, task: &SuiteTask) -> Result<(), String> {
    for (path, content) in &task.files {
        let file = root.join(path);
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&file, content).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Apply only the task author's declared solution files to a fresh checkout.
/// Unlisted tests, fixtures, and dependencies come from the original task.
pub(super) fn check_workspace(work: &Path, task: &SuiteTask) -> Result<Option<Scratch>, String> {
    let Some(files) = &task.editable_files else {
        return Ok(None);
    };
    let clean = Scratch::new("check")?;
    materialize(&clean.0, task)?;
    for rel in files {
        let from = work.join(rel);
        let to = clean.0.join(rel);
        if from.try_exists().map_err(|e| e.to_string())? {
            if !from.canonicalize().is_ok_and(|p| p.starts_with(work)) {
                return Err(format!("solution outside workspace: {rel}"));
            }
            copy_regular(&from, &to)?;
        } else if to.is_file() {
            fs::remove_file(to).map_err(|e| e.to_string())?;
        }
    }
    Ok(Some(clean))
}

/// Compare the bytes the evaluator will actually see, before the check runs.
/// Files with different lengths need no read, limiting work for generated outputs.
pub(super) fn changed_files<'a>(clean: &Path, task: &'a SuiteTask) -> Result<Vec<&'a str>, String> {
    let mut changed = Vec::new();
    for rel in task.editable_files.iter().flatten() {
        let path = clean.join(rel);
        let original = task.files.get(rel);
        let differs = match (original, path.try_exists().map_err(|e| e.to_string())?) {
            (Some(before), true) => {
                fs::metadata(&path).map_err(|e| e.to_string())?.len() != before.len() as u64
                    || fs::read(&path).map_err(|e| e.to_string())? != before.as_bytes()
            }
            (None, false) => false,
            _ => true,
        };
        if differs {
            changed.push(rel.as_str());
        }
    }
    Ok(changed)
}

/// Build the view from a small allowlist. Never copy the entire store, event
/// stream, previous proposals, validation traces, or a source suite with test tasks.
pub(super) fn search_view(
    store: &Path,
    tasks: &[SuiteTask],
    scores: &[CandidateScore],
) -> Result<Scratch, String> {
    let view = Scratch::new("proposer")?;
    let root = &view.0;
    fs::create_dir(root.join("proposals")).map_err(|e| e.to_string())?;
    atomic_write(&root.join("README.md"), VIEW_README)?;
    write_suite(root, tasks.iter().filter(|t| t.split == "search"))?;
    let mut visible = Vec::new();
    for score in scores.iter().filter(|s| s.split == "search") {
        let id = &score.candidate;
        let from = store.join("candidates").join(id);
        let to = root.join("candidates").join(id);
        copy_harness(&from, &to)?;
        let mut copy = score.clone();
        for run in &mut copy.runs {
            if !tasks
                .iter()
                .any(|t| t.split == "search" && t.id == run.task)
            {
                return Err("unexpected task in search evidence".into());
            }
            let file = format!("{}-{}.jsonl", run.task, run.run);
            let trace = Path::new(&run.trace);
            if !trace.starts_with("traces/search") || trace.file_name() != Some(file.as_ref()) {
                return Err("invalid search trace".into());
            }
            let log = check_path(&from, run).ok_or("invalid check path")?;
            let raw = from.join(trace);
            run.trace = format!("traces/{file}");
            if raw.exists() {
                copy_regular(&raw, &to.join(&run.trace))?;
            }
            if log.exists() {
                copy_regular(&log, &check_path(&to, run).ok_or("invalid check path")?)?;
            }
        }
        atomic_write(
            &to.join("scores-search.json"),
            serde_json::to_vec_pretty(&copy).map_err(|e| e.to_string())?,
        )?;
        visible.push(copy);
    }
    let table = frontier_markdown(&visible, &candidate_notes(root));
    atomic_write(&root.join("frontier.md"), table)?;
    Ok(view)
}

/// Import each new proposal under a unique name. A repeated filename in another
/// round cannot silently overwrite a previous proposal or get skipped as stale.
pub(super) fn import_proposals(
    view: &Path,
    store: &Path,
    limit: usize,
) -> Result<Vec<PathBuf>, String> {
    let mut result = Vec::new();
    for source in super::proposal_files(view).into_iter().take(limit) {
        let name = source
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid proposal name")?;
        let meta = source.symlink_metadata().map_err(|e| e.to_string())?;
        let path = format!("proposals/{name}");
        let target = store
            .join("proposals")
            .join(format!("{}-{name}", harness_core::new_id("p")));
        if meta.is_dir() && ProposalsOnly::path_allowed(&format!("{path}/config.json")) {
            for file in plugin_files(&source)? {
                let rel = file.to_string_lossy().replace('\\', "/");
                if !ProposalsOnly::path_allowed(&format!("{path}/{rel}")) {
                    return Err(format!("unexpected plugin path {rel}"));
                }
            }
            copy_harness(&source, &target)?;
        } else if meta.is_file() && ProposalsOnly::path_allowed(&path) {
            copy_regular(&source, &target)?;
        } else {
            return Err(format!("invalid proposal {name}"));
        }
        result.push(target);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evolve::{add_candidate, candidates};
    use serde_json::json;

    fn task(id: &str, split: &str) -> SuiteTask {
        serde_json::from_value(json!({
            "id":id, "split":split, "prompt":format!("work on {id}"), "check":"test -f output",
            "files":{"src/old":"original","test":"unmodified"},
            "editable_files":["src/old","output"]
        }))
        .unwrap()
    }

    fn score(split: &str, batch: &str) -> CandidateScore {
        CandidateScore {
            candidate: "c000".into(),
            split: split.into(),
            runs: vec![RunRecord {
                task: "example".into(),
                run: 0,
                passed: true,
                end: "completed".into(),
                turns: 1,
                tokens: 500,
                incomplete_usage: false,
                seconds: 1.0,
                cost: None,
                trace: format!("traces/{split}/{batch}/example-0.jsonl"),
            }],
        }
    }

    #[test]
    fn proposer_view_is_search_only_even_when_resuming() {
        let root = Scratch::new("view-test").unwrap();
        let tasks = [task("example", "search"), task("secret-test", "test")];
        let scores = [
            score("search", "a"),
            score("test", "b"),
            score("confirm", "b"),
        ];
        add_candidate(&root.0, &HarnessConfig::guided(), None).unwrap();
        write_suite(&root.0, tasks.iter()).unwrap();
        let dir = root.0.join("candidates/c000");
        for s in &scores {
            let r = &s.runs[0];
            let trace = dir.join(&r.trace);
            let log = check_path(&dir, r).unwrap();
            for path in [trace, log] {
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, &s.split).unwrap();
            }
            fs::write(
                dir.join(format!("scores-{}.json", s.split)),
                serde_json::to_vec(s).unwrap(),
            )
            .unwrap();
        }
        for rel in [
            "test.md",
            "frontier.md",
            "events.jsonl",
            "proposer-log.jsonl",
            "proposals/old.json",
        ] {
            let p = root.0.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "secret-test").unwrap();
        }
        let view = search_view(&root.0, &tasks, &scores).unwrap();
        assert_eq!(
            harness_core::load_suite(&view.0.join("suite.jsonl")).unwrap(),
            tasks[..1]
        );
        let shown = view.0.join("candidates/c000");
        assert_eq!(
            fs::read_to_string(shown.join("checks/example-0.log")).unwrap(),
            "search"
        );
        assert_eq!(
            fs::read_to_string(shown.join("traces/example-0.jsonl")).unwrap(),
            "search"
        );
        assert!(
            !fs::read_to_string(view.0.join("frontier.md"))
                .unwrap()
                .contains("secret-test")
        );
        for path in [
            "test.md",
            "events.jsonl",
            "proposer-log.jsonl",
            "proposals/old.json",
            "candidates/c000/scores-test.json",
            "candidates/c000/scores-confirm.json",
            "candidates/c000/traces/test",
            "candidates/c000/checks/confirm",
        ] {
            assert!(!view.0.join(path).exists(), "{path}");
        }
        let mut wrong = scores[0].clone();
        wrong.runs[0].trace = scores[2].runs[0].trace.clone();
        assert!(search_view(&root.0, &tasks, &[wrong]).is_err());
        let mut wrong = scores[0].clone();
        wrong.runs[0].trace = "traces/search/../../events.jsonl".into();
        assert!(check_path(&dir, &wrong.runs[0]).is_none());
    }

    #[test]
    fn same_proposal_filename_is_fresh_and_extra_submissions_are_capped() {
        let root = Scratch::new("import-test").unwrap();
        let view = Scratch::new("proposals").unwrap();
        fs::create_dir(root.0.join("proposals")).unwrap();
        fs::create_dir(view.0.join("proposals")).unwrap();
        let file = view.0.join("proposals/a.json");
        fs::write(&file, "one").unwrap();
        fs::write(view.0.join("proposals/b.json"), "overflow").unwrap();
        let a = import_proposals(&view.0, &root.0, 1).unwrap();
        fs::write(&file, "two").unwrap();
        let b = import_proposals(&view.0, &root.0, 1).unwrap();
        assert_eq!((a.len(), b.len()), (1, 1));
        assert_ne!(a, b);
        assert_eq!(fs::read_to_string(&a[0]).unwrap(), "one");
        assert_eq!(fs::read_to_string(&b[0]).unwrap(), "two");
    }

    #[test]
    fn pristine_checks_use_only_declared_changes() {
        let root = Scratch::new("solution").unwrap();
        let t = task("one", "test");
        materialize(&root.0, &t).unwrap();
        assert!(changed_files(&root.0, &t).unwrap().is_empty());
        fs::write(root.0.join("src/old"), "replaced").unwrap();
        assert_eq!(changed_files(&root.0, &t).unwrap(), ["src/old"]);
        fs::write(root.0.join("test"), "forged").unwrap();
        fs::write(root.0.join("output"), "computed").unwrap();
        fs::write(root.0.join("extra"), "not part of solution").unwrap();
        fs::remove_file(root.0.join("src/old")).unwrap();
        let check = check_workspace(&root.0, &t).unwrap().unwrap();
        assert_eq!(
            fs::read_to_string(check.0.join("test")).unwrap(),
            "unmodified"
        );
        assert_eq!(
            fs::read_to_string(check.0.join("output")).unwrap(),
            "computed"
        );
        assert_eq!(changed_files(&check.0, &t).unwrap(), ["src/old", "output"]);
        assert!(!check.0.join("extra").exists());
        assert!(!check.0.join("src/old").exists());
        let mut legacy = t;
        legacy.editable_files = None;
        assert!(check_workspace(&root.0, &legacy).unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn links_are_not_installable_or_scorable_files() {
        use std::os::unix::fs::symlink;
        let work = Scratch::new("link").unwrap();
        let external = Scratch::new("outside").unwrap();
        fs::write(external.0.join("source"), "data").unwrap();
        symlink(external.0.join("source"), work.0.join("output")).unwrap();
        assert!(check_workspace(&work.0, &task("a", "test")).is_err());
        symlink(&external.0, work.0.join("tools")).unwrap();
        assert!(plugin_files(&work.0).is_err());
    }

    #[test]
    fn validation_is_batch_scoped_and_config_edits_invalidate_scores() {
        let work = Scratch::new("epochs").unwrap();
        add_candidate(&work.0, &HarnessConfig::guided(), None).unwrap();
        let dir = work.0.join("candidates/c000");
        for split in ["search", "confirm", "test"] {
            fs::write(
                dir.join(format!("scores-{split}.json")),
                serde_json::to_vec(&score(split, "first")).unwrap(),
            )
            .unwrap();
        }
        fs::write(work.0.join("batch"), "first").unwrap();
        let info = candidates(&work.0).pop().unwrap();
        assert_eq!(info.search.unwrap().runs.len(), 1);
        assert!(info.confirm.is_some() && info.test.is_some());
        fs::write(work.0.join("batch"), "second").unwrap();
        let info = candidates(&work.0).pop().unwrap();
        assert!(info.search.is_some());
        assert!(info.confirm.is_none() && info.test.is_none());
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&HarnessConfig::flow()).unwrap(),
        )
        .unwrap();
        assert!(candidates(&work.0)[0].search.is_none());
    }

    #[test]
    fn a_store_in_an_existing_project_preserves_unrelated_files() {
        let root = Scratch::new("project").unwrap();
        for name in ["README.md", "suite.jsonl", "frontier.md"] {
            fs::write(root.0.join(name), "keep me").unwrap();
        }
        let key = "b".repeat(64);
        let dir = select_store(&root.0, &key, &[task("example", "search")]).unwrap();
        assert_eq!(dir, root.0.join("studies").join(&key));
        assert_eq!(active_store(&root.0), dir);
        for name in ["README.md", "suite.jsonl", "frontier.md"] {
            assert_eq!(fs::read_to_string(root.0.join(name)).unwrap(), "keep me");
        }
    }

    #[test]
    fn changed_task_budget_or_model_keeps_an_independent_history() {
        let root = Scratch::new("study-test").unwrap();
        let mut tasks = vec![task("example", "search")];
        let mut spec = EndpointSpec::resolve("local", Some("first"), None, None, true).unwrap();
        let profile = spec.profile(None).unwrap();
        let base = AgentArgs::default();
        let get = |tasks: &[SuiteTask], spec: &EndpointSpec, k| {
            study_key(tasks, spec, &profile, &base, k, None, None)
        };
        let key = get(&tasks, &spec, 1);
        let first = select_store(&root.0, &key, &tasks).unwrap();
        assert_eq!(active_store(&root.0), first);
        assert_ne!(key, get(&tasks, &spec, 2));
        spec.api_key = Some("ephemeral".into());
        assert_eq!(key, get(&tasks, &spec, 1));
        spec.model = "second".into();
        assert_ne!(key, get(&tasks, &spec, 1));
        spec.model = "first".into();
        tasks[0].check = "test -f something-else".into();
        let changed = get(&tasks, &spec, 1);
        assert_ne!(key, changed);
        let second = select_store(&root.0, &changed, &tasks).unwrap();
        assert_eq!(active_store(&root.0), second);
        assert_ne!(first, second);
        assert_eq!(
            harness_core::load_suite(&first.join("suite.jsonl")).unwrap()[0].check,
            "test -f output"
        );
        assert_eq!(
            select_store(&root.0, &key, &[task("example", "search")]).unwrap(),
            first
        );
        assert_eq!(active_store(&root.0), first);
    }
}
