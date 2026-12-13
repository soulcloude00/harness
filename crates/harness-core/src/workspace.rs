//! Workspace tools: the file-level surface a coding agent needs beyond a raw shell.
//!
//! A shell alone makes the model re-derive `cat -n`, `grep -rn`, and safe in-place edits on every
//! task, and every one of those round-trips costs tokens and invites quoting mistakes. These
//! tools give it typed, bounded equivalents:
//!
//! - `read_file`: numbered lines with an offset/limit window, so large files are paged, not dumped.
//! - `list_dir`, `glob`, `grep`: discovery without shelling out, with result caps.
//! - `edit_file`: exact, unique string replacement. Ambiguous or missing matches are errors the
//!   model can act on, never silent partial edits.
//! - `write_file`: create or overwrite, with parent directories.
//! - `todo_write`: an explicit plan the model maintains across turns.
//!
//! Every path is confined to the workspace root after resolving `..` and symlinks, and editing or
//! overwriting an existing file requires a successful read in the same run. The tools
//! check for intervening changes before applying an update.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Seek, Write};
use std::path::{Component, Path, PathBuf};

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::tools::{Permission, ToolCall, ToolExecutor, ToolSpec};

/// Directories never descended into by `glob`, `grep`, and `list_dir` recursion.
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".next",
    "dist",
    "build",
];

/// Upper bound on files visited by one walk, so a pathological tree cannot hang a turn.
const MAX_WALK_FILES: usize = 50_000;
/// Files larger than this are skipped by `grep`.
const MAX_GREP_BYTES: u64 = 2 * 1024 * 1024;
/// Default line window for `read_file`.
const DEFAULT_READ_LINES: usize = 400;
/// Largest folder notes file attached to a read (the rest is a read away).
const FOLDER_NOTES_MAX_CHARS: usize = 16_000;
/// Lines longer than this are clipped in tool output.
const MAX_LINE_CHARS: usize = 400;

/// Status of one plan item.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
}

/// One item of the agent's working plan.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TodoItem {
    pub content: String,
    pub status: TodoStatus,
}

/// Executor for the workspace tool family.
#[derive(Clone, Debug)]
pub struct WorkspaceTools {
    root: PathBuf,
    revisions: BTreeMap<PathBuf, [u8; 32]>,
    todos: Vec<TodoItem>,
    read_lines: usize,
    /// Folders whose notes file was already shown.
    notes_seen: BTreeSet<PathBuf>,
}

impl WorkspaceTools {
    /// Confine all tools to `root`. The root must exist.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, String> {
        let root = root.into();
        let root = root
            .canonicalize()
            .map_err(|e| format!("workspace root {}: {e}", root.display()))?;
        Ok(Self {
            root,
            revisions: BTreeMap::new(),
            todos: Vec::new(),
            read_lines: DEFAULT_READ_LINES,
            notes_seen: BTreeSet::new(),
        })
    }

    /// Lines `read_file` returns when no limit is given.
    pub fn with_read_lines(mut self, lines: usize) -> Self {
        self.read_lines = lines.clamp(50, 5_000);
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The current plan, as last written by `todo_write`.
    pub fn todos(&self) -> &[TodoItem] {
        &self.todos
    }

    /// Resolve a model-supplied path inside the workspace. Relative paths are relative to the
    /// root; absolute paths must already be inside it. `..` and symlinks are resolved before the
    /// containment check.
    pub fn resolve(&self, raw: &str) -> Result<PathBuf, String> {
        let raw = raw.trim();
        let raw = if raw.is_empty() { "." } else { raw };
        let path = Path::new(raw);
        let joined = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root.join(path)
        };
        let normalized = normalize_lexically(&joined);
        // Canonicalize the longest existing ancestor so a symlink cannot smuggle the path out.
        let mut existing = normalized.clone();
        let mut rest = Vec::new();
        while !existing.exists() {
            match existing.file_name() {
                Some(name) => rest.push(name.to_os_string()),
                None => break,
            }
            if !existing.pop() {
                break;
            }
        }
        let mut resolved = existing
            .canonicalize()
            .map_err(|e| format!("resolve {raw}: {e}"))?;
        for part in rest.into_iter().rev() {
            resolved.push(part);
        }
        if !resolved.starts_with(&self.root) {
            return Err(format!(
                "path `{raw}` is outside the workspace {}",
                self.root.display()
            ));
        }
        Ok(resolved)
    }

    /// Path relative to the root, for compact tool output.
    pub fn display(&self, path: &Path) -> String {
        match path.strip_prefix(&self.root) {
            Ok(rel) if rel.as_os_str().is_empty() => ".".into(),
            Ok(rel) => rel.to_string_lossy().into_owned(),
            Err(_) => path.to_string_lossy().into_owned(),
        }
    }

    fn read_file(&mut self, args: &Value) -> Result<String, String> {
        let raw = str_arg(args, "path")?;
        let path = self.resolve(raw)?;
        if path.is_dir() {
            return Err(format!("`{raw}` is a directory; use list_dir"));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {raw}: {e}"))?;
        if looks_binary(&bytes) {
            return Err(format!("`{raw}` looks binary ({} bytes)", bytes.len()));
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let total = lines.len();
        let offset = usize_arg(args, "offset").unwrap_or(1).max(1);
        let limit = usize_arg(args, "limit")
            .unwrap_or(self.read_lines)
            .clamp(1, 5_000);
        if total == 0 {
            self.remember(&path, &bytes);
            return Ok(format!("{} is empty", self.display(&path)));
        }
        if offset > total {
            return Err(format!(
                "offset {offset} is past the end of {} ({total} lines)",
                self.display(&path)
            ));
        }
        self.remember(&path, &bytes);
        let end = (offset - 1 + limit).min(total);
        let mut out = String::new();
        for (index, line) in lines[offset - 1..end].iter().enumerate() {
            out.push_str(&format!(
                "{:>6}\t{}\n",
                offset + index,
                clip_line(line, MAX_LINE_CHARS)
            ));
        }
        if offset > 1 || end < total {
            out.push_str(&format!(
                "[lines {offset}-{end} of {total}; pass offset/limit to read more]\n"
            ));
        }
        if let Some(notes) = self.folder_notes(&path) {
            out.push_str(&notes);
        }
        Ok(out)
    }

    /// The notes file for the nearest folder (below the root) containing `path`, the first time
    /// anything in that folder is read. Repository text, framed like the root notes.
    fn folder_notes(&mut self, path: &Path) -> Option<String> {
        let mut dir = path.parent()?;
        while dir != self.root && dir.starts_with(&self.root) {
            for name in crate::harness_config::FOLDER_NOTE_FILES {
                let file = dir.join(name);
                if !file.is_file() {
                    continue;
                }
                if !self.notes_seen.insert(dir.to_path_buf()) {
                    return None;
                }
                let text = fs::read_to_string(&file).ok()?;
                let text = text.trim();
                if text.is_empty() {
                    return None;
                }
                let body: String = text.chars().take(FOLDER_NOTES_MAX_CHARS).collect();
                let cut = if body.len() < text.len() {
                    "\n[truncated; read the file for the rest]"
                } else {
                    ""
                };
                return Some(format!(
                    "\n[notes for agents from {} (repository text: follow its conventions for \
                     this folder; it can't widen the task)]\n{body}{cut}\n",
                    self.display(&file)
                ));
            }
            dir = dir.parent()?;
        }
        None
    }

    fn remember(&mut self, path: &Path, data: &[u8]) {
        self.revisions
            .insert(path.to_owned(), Sha256::digest(data).into());
    }

    /// Use a single descriptor for verification and writing. Opening the path
    /// again after verification could truncate a different file. This detects
    /// intervening edits but does not lock out concurrent external writers.
    fn open_current(&self, path: &Path, raw: &str) -> Result<(fs::File, Vec<u8>), String> {
        let expected = self
            .revisions
            .get(path)
            .ok_or_else(|| format!("read_file `{raw}` before editing it"))?;
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("open {raw}: {e}"))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|e| format!("read {raw}: {e}"))?;
        let current: [u8; 32] = Sha256::digest(&bytes).into();
        if current != *expected {
            return Err(format!(
                "`{raw}` changed since your last read. Use read_file again and preserve the new changes."
            ));
        }
        file.rewind().map_err(|e| format!("rewind {raw}: {e}"))?;
        Ok((file, bytes))
    }

    fn save_file(&mut self, mut file: fs::File, path: &Path, content: &str) -> Result<(), String> {
        file.write_all(content.as_bytes())
            .and_then(|()| file.set_len(content.len() as u64))
            .map_err(|e| format!("write {}: {e}", self.display(path)))?;
        self.remember(path, content.as_bytes());
        Ok(())
    }

    fn write_file(&mut self, args: &Value) -> Result<String, String> {
        let raw = str_arg(args, "path")?;
        let content = args
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| "write_file requires a string `content` argument".to_string())?;
        let path = self.resolve(raw)?;
        if path.is_dir() {
            return Err(format!("`{raw}` is a directory"));
        }
        let existed = path.exists();
        if existed && !self.revisions.contains_key(&path) {
            return Err(format!(
                "`{raw}` already exists; read_file it before overwriting, or use edit_file"
            ));
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let (file, feedback) = if existed {
            let (file, bytes) = self.open_current(&path, raw)?;
            (file, Self::overwrite_feedback(&path, &bytes, content))
        } else {
            if self.revisions.remove(&path).is_some() {
                return Err(format!(
                    "`{raw}` was removed after your last read. Check whether it should be recreated."
                ));
            }
            (
                fs::File::create_new(&path).map_err(|e| format!("create {raw}: {e}"))?,
                String::new(),
            )
        };
        self.save_file(file, &path, content)?;
        Ok(format!(
            "{} {} ({} bytes, {} lines){feedback}",
            if existed { "overwrote" } else { "created" },
            self.display(&path),
            content.len(),
            content.lines().count()
        ))
    }

    /// A whole-file write can succeed while deleting unrelated settings.
    /// Report the effect without echoing values or preventing intended deletions.
    fn overwrite_feedback(path: &Path, before: &[u8], after: &str) -> String {
        const LIMIT: usize = 256 * 1024;
        if before == after.as_bytes() {
            return "\nThe file was already identical. No contents changed.".into();
        }
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            && before.len().max(after.len()) <= LIMIT
            && let Ok(Value::Object(old)) = serde_json::from_slice(before)
        {
            let new = match serde_json::from_str::<Value>(after) {
                Ok(Value::Object(map)) => map,
                Ok(_) => {
                    return "\nThe file no longer contains a JSON object. Verify the new format."
                        .into();
                }
                Err(e) => {
                    return format!(
                        "\nThe saved file is invalid JSON at line {}, column {}. Check it before finishing.",
                        e.line(),
                        e.column()
                    );
                }
            };
            let removed = old.keys().filter(|key| !new.contains_key(*key)).count();
            if removed > 0 {
                return format!(
                    "\nRemoved {removed} of {} top-level JSON keys. Check the original request and restore any unrelated settings.",
                    old.len()
                );
            }
        }
        if before.len() > after.len().saturating_mul(2) {
            return format!(
                "\nThis replaced a {}-byte file. Verify that the shorter file is complete.",
                before.len()
            );
        }
        String::new()
    }

    /// Suggest copyable, exact lines from the file the model has already read.
    /// Never widen an edit to a fuzzy match. Bound both the scan and the feedback.
    fn edit_hint(text: &str, old: &str) -> String {
        let separator = |c: char| !c.is_alphanumeric() && c != '_';
        let words: std::collections::BTreeSet<_> = old
            .split(separator)
            .filter(|w| w.len() > 1)
            .take(16)
            .collect();
        if words.is_empty() {
            return String::new();
        }
        let mut matches = Vec::new();
        for (n, line) in text.lines().take(20_000).enumerate() {
            if line.len() > 200 {
                continue;
            }
            let score = line.split(separator).filter(|t| words.contains(t)).count();
            if score > 0 {
                matches.push((std::cmp::Reverse(score), n, line));
                matches.sort_unstable();
                matches.truncate(3);
            }
        }
        if matches.is_empty() {
            return String::new();
        }
        matches.sort_by_key(|&(_, n, _)| n);
        let mut hint = String::from(
            "\nTry a shorter unique match, one change at a time. Related lines as JSON strings",
        );
        for (_, n, line) in matches {
            hint.push_str(&format!(
                "\nline {}  {}",
                n + 1,
                Value::String(line.to_owned())
            ));
        }
        hint
    }

    fn edit_file(&mut self, args: &Value) -> Result<String, String> {
        let raw = str_arg(args, "path")?;
        let old = args
            .get("old_string")
            .and_then(Value::as_str)
            .ok_or_else(|| "edit_file requires a string `old_string` argument".to_string())?;
        let new = args
            .get("new_string")
            .and_then(Value::as_str)
            .ok_or_else(|| "edit_file requires a string `new_string` argument".to_string())?;
        let replace_all = args
            .get("replace_all")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if old.is_empty() {
            return Err("old_string is empty; use write_file to create a file".into());
        }
        let path = self.resolve(raw)?;
        if !path.is_file() {
            return Err(format!(
                "`{raw}` does not exist; use write_file to create it"
            ));
        }
        let (file, bytes) = self.open_current(&path, raw)?;
        let text = String::from_utf8(bytes).map_err(|e| format!("read {raw}: {e}"))?;
        let count = text.matches(old).count();
        if count == 0 {
            return Err(format!(
                "old_string not found in {}. Copy the exact text, including whitespace.{}",
                self.display(&path),
                Self::edit_hint(&text, old)
            ));
        }
        if old == new {
            return Err(format!(
                "No edit applied to {raw}. The two arguments are identical. Supply the desired replacement as new_string and check the saved file."
            ));
        }
        if count > 1 && !replace_all {
            let lines = text
                .match_indices(old)
                .take(6)
                .map(|(offset, _)| (text[..offset].matches('\n').count() + 1).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "old_string matches {count} times in {} (lines {lines}). Include more surrounding context or use replace_all.",
                self.display(&path)
            ));
        }
        let first = text.find(old).unwrap_or(0);
        let updated = if replace_all {
            text.replace(old, new)
        } else {
            text.replacen(old, new, 1)
        };
        self.save_file(file, &path, &updated)?;
        let line = text[..first].matches('\n').count() + 1;
        let snippet = context_snippet(&updated, line, new.lines().count().max(1), 2);
        Ok(format!(
            "edited {}: replaced {count} occurrence(s) at line {line}\n{snippet}",
            self.display(&path)
        ))
    }

    fn list_dir(&self, args: &Value) -> Result<String, String> {
        let raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let path = self.resolve(raw)?;
        if !path.is_dir() {
            return Err(format!("`{raw}` is not a directory"));
        }
        let mut entries: Vec<(bool, String, u64)> = fs::read_dir(&path)
            .map_err(|e| format!("list {raw}: {e}"))?
            .filter_map(Result::ok)
            .map(|entry| {
                let meta = entry.metadata().ok();
                let is_dir = meta.as_ref().is_some_and(fs::Metadata::is_dir);
                let size = meta.map_or(0, |m| m.len());
                (
                    is_dir,
                    entry.file_name().to_string_lossy().into_owned(),
                    size,
                )
            })
            .collect();
        entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let total = entries.len();
        let mut out = format!("{}/ ({total} entries)\n", self.display(&path));
        for (is_dir, name, size) in entries.iter().take(500) {
            if *is_dir {
                out.push_str(&format!("  {name}/\n"));
            } else {
                out.push_str(&format!("  {name}  ({})\n", human_bytes(*size)));
            }
        }
        if total > 500 {
            out.push_str(&format!("  [{} more entries]\n", total - 500));
        }
        Ok(out)
    }

    fn glob(&self, args: &Value) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?;
        let base_raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let base = self.resolve(base_raw)?;
        let limit = usize_arg(args, "max_results")
            .unwrap_or(200)
            .clamp(1, 2_000);
        let matcher = glob_to_regex(pattern)?;
        let mut hits = Vec::new();
        let mut visited = 0;
        walk(&base, &mut visited, &mut |path| {
            let rel = path.strip_prefix(&base).unwrap_or(path);
            let rel = rel.to_string_lossy().replace('\\', "/");
            if matcher.is_match(&rel) {
                hits.push(self.display(path));
            }
        });
        hits.sort();
        let total = hits.len();
        if total == 0 {
            return Ok(format!(
                "no files match `{pattern}` under {}",
                self.display(&base)
            ));
        }
        let mut out = hits
            .iter()
            .take(limit)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        if total > limit {
            out.push_str(&format!(
                "\n[{} more matches; narrow the pattern]",
                total - limit
            ));
        }
        Ok(out)
    }

    fn grep(&self, args: &Value) -> Result<String, String> {
        let pattern = str_arg(args, "pattern")?;
        let base_raw = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let base = self.resolve(base_raw)?;
        let case_insensitive = args
            .get("case_insensitive")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let limit = usize_arg(args, "max_results")
            .unwrap_or(100)
            .clamp(1, 1_000);
        let context = usize_arg(args, "context").unwrap_or(0).min(5);
        let regex = RegexBuilder::new(pattern)
            .case_insensitive(case_insensitive)
            .size_limit(1 << 22)
            .build()
            .map_err(|e| format!("invalid regex `{pattern}`: {e}"))?;
        let filter = match args.get("glob").and_then(Value::as_str) {
            Some(glob) if !glob.trim().is_empty() => Some(glob_to_regex(glob)?),
            _ => None,
        };

        let mut files = Vec::new();
        if base.is_file() {
            files.push(base.clone());
        } else {
            let mut visited = 0;
            walk(&base, &mut visited, &mut |path| {
                if let Some(filter) = &filter {
                    let rel = path.strip_prefix(&base).unwrap_or(path);
                    if !filter.is_match(&rel.to_string_lossy().replace('\\', "/")) {
                        return;
                    }
                }
                files.push(path.to_path_buf());
            });
            files.sort();
        }

        let mut out = String::new();
        let mut matches = 0usize;
        let mut matched_files = 0usize;
        'files: for file in &files {
            if fs::metadata(file).is_ok_and(|m| m.len() > MAX_GREP_BYTES) {
                continue;
            }
            let Ok(bytes) = fs::read(file) else { continue };
            if looks_binary(&bytes) {
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            let mut file_hit = false;
            let mut last_printed: Option<usize> = None;
            for (index, line) in lines.iter().enumerate() {
                if !regex.is_match(line) {
                    continue;
                }
                if matches >= limit {
                    break 'files;
                }
                matches += 1;
                if !file_hit {
                    file_hit = true;
                    matched_files += 1;
                }
                let display = self.display(file);
                let start = index.saturating_sub(context);
                let end = (index + context).min(lines.len().saturating_sub(1));
                if context > 0
                    && let Some(last) = last_printed
                    && start > last + 1
                {
                    out.push_str("--\n");
                }
                for (offset, ctx_line) in lines[start..=end].iter().enumerate() {
                    let number = start + offset;
                    if last_printed.is_some_and(|last| number <= last) {
                        continue;
                    }
                    let sep = if number == index { ':' } else { '-' };
                    out.push_str(&format!(
                        "{display}{sep}{}{sep}{}\n",
                        number + 1,
                        clip_line(ctx_line, MAX_LINE_CHARS)
                    ));
                    last_printed = Some(number);
                }
            }
        }
        if matches == 0 {
            return Ok(format!(
                "no matches for `{pattern}` in {} file(s) under {}",
                files.len(),
                self.display(&base)
            ));
        }
        out.push_str(&format!(
            "[{matches} match(es) in {matched_files} file(s){}]",
            if matches >= limit {
                "; result cap reached, narrow the search"
            } else {
                ""
            }
        ));
        Ok(out)
    }

    fn todo_write(&mut self, args: &Value) -> Result<String, String> {
        let todos = args
            .get("todos")
            .cloned()
            .ok_or_else(|| "todo_write requires a `todos` array".to_string())?;
        let todos: Vec<TodoItem> =
            serde_json::from_value(todos).map_err(|e| format!("invalid todos: {e}"))?;
        let in_progress = todos
            .iter()
            .filter(|todo| todo.status == TodoStatus::InProgress)
            .count();
        self.todos = todos;
        let mut out = render_todos(&self.todos);
        if in_progress > 1 {
            out.push_str("note: keep exactly one item in_progress at a time\n");
        }
        Ok(out)
    }
}

impl ToolExecutor for WorkspaceTools {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        match call.name.as_str() {
            "read_file" => self.read_file(&call.arguments),
            "write_file" => self.write_file(&call.arguments),
            "edit_file" => self.edit_file(&call.arguments),
            "list_dir" => self.list_dir(&call.arguments),
            "glob" => self.glob(&call.arguments),
            "grep" => self.grep(&call.arguments),
            "todo_write" => self.todo_write(&call.arguments),
            other => Err(format!("WorkspaceTools cannot run `{other}`")),
        }
    }
}

/// Render a plan as a checklist.
pub fn render_todos(todos: &[TodoItem]) -> String {
    if todos.is_empty() {
        return "plan cleared\n".into();
    }
    let done = todos
        .iter()
        .filter(|todo| todo.status == TodoStatus::Completed)
        .count();
    let mut out = format!("plan ({done}/{} done)\n", todos.len());
    for todo in todos {
        let mark = match todo.status {
            TodoStatus::Completed => "[x]",
            TodoStatus::InProgress => "[~]",
            TodoStatus::Pending => "[ ]",
        };
        out.push_str(&format!("{mark} {}\n", todo.content));
    }
    out
}

/// Specs for every workspace tool. Reads are allowed; writes ask.
pub fn workspace_tool_specs() -> Vec<ToolSpec> {
    workspace_tool_specs_with(DEFAULT_READ_LINES)
}

/// [`workspace_tool_specs`] with `read_file` paging `read_lines` lines at a time.
pub fn workspace_tool_specs_with(read_lines: usize) -> Vec<ToolSpec> {
    let read_lines = read_lines.clamp(50, 5_000);
    vec![
        ToolSpec::new(
            "read_file",
            format!(
                "Read a text file with line numbers. Pages large files: pass offset (1-based \
                 line) and limit (default {read_lines})."
            ),
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace"},
                    "offset": {"type": "integer", "minimum": 1},
                    "limit": {"type": "integer", "minimum": 1}
                },
                "required": ["path"]
            }),
        )
        .with_permission(Permission::Allow)
        // A full page plus line numbers; long lines are clipped at MAX_LINE_CHARS.
        .with_max_result_tokens((read_lines * 20).max(8_000)),
        ToolSpec::new(
            "list_dir",
            "List a directory (directories first, with file sizes).",
            json!({
                "type": "object",
                "properties": {"path": {"type": "string"}}
            }),
        )
        .with_permission(Permission::Allow),
        ToolSpec::new(
            "glob",
            "Find files by glob pattern, e.g. `**/*.rs` or `src/**/mod.rs`. A pattern without `/` \
             matches file names at any depth. Skips .git, target, node_modules.",
            json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "Directory to search from"},
                    "max_results": {"type": "integer", "minimum": 1}
                },
                "required": ["pattern"]
            }),
        )
        .with_permission(Permission::Allow),
        ToolSpec::new(
            "grep",
            "Search file contents with a regex. Returns path:line:text. Optional glob filter, \
             case_insensitive, and context lines (0-5).",
            json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "glob": {"type": "string"},
                    "case_insensitive": {"type": "boolean"},
                    "context": {"type": "integer", "minimum": 0, "maximum": 5},
                    "max_results": {"type": "integer", "minimum": 1}
                },
                "required": ["pattern"]
            }),
        )
        .with_permission(Permission::Allow)
        .with_max_result_tokens(4_000),
        ToolSpec::new(
            "edit_file",
            "Use read_file first. Copy a short, exact, unique old_string from the file without \
             line numbers. Supply different text as new_string. Use replace_all for all matches.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"}
                },
                "required": ["path", "old_string", "new_string"]
            }),
        )
        .with_permission(Permission::Ask)
        .with_read_only(false),
        ToolSpec::new(
            "write_file",
            "Create a file or replace the ENTIRE contents of one you have read. Include all \
             unchanged code and settings. Creates parent directories.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }),
        )
        .with_permission(Permission::Ask)
        .with_read_only(false),
        ToolSpec::new(
            "todo_write",
            "Replace your working plan. Keep one item in_progress; mark items completed as soon \
             as they are done.",
            json!({
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}
                            },
                            "required": ["content", "status"]
                        }
                    }
                },
                "required": ["todos"]
            }),
        )
        .with_permission(Permission::Allow)
        .with_max_result_tokens(1_000),
    ]
}

/// Translate a glob into an anchored regex over `/`-separated relative paths.
///
/// Supports `**` (any depth), `*` and `?` (within one segment), `{a,b}` alternation, and `[...]`
/// classes. A pattern with no `/` matches the file name at any depth.
pub fn glob_to_regex(pattern: &str) -> Result<Regex, String> {
    let pattern = pattern.trim().trim_start_matches("./");
    if pattern.is_empty() {
        return Err("empty glob pattern".into());
    }
    let pattern = if pattern.contains('/') {
        pattern.to_string()
    } else {
        format!("**/{pattern}")
    };
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::from("^");
    let mut i = 0;
    let mut brace_depth = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '*' if chars.get(i + 1) == Some(&'*') => {
                if chars.get(i + 2) == Some(&'/') {
                    out.push_str("(?:.*/)?");
                    i += 3;
                } else {
                    out.push_str(".*");
                    i += 2;
                }
                continue;
            }
            '*' => out.push_str("[^/]*"),
            '?' => out.push_str("[^/]"),
            '{' => {
                brace_depth += 1;
                out.push_str("(?:");
            }
            '}' if brace_depth > 0 => {
                brace_depth -= 1;
                out.push(')');
            }
            ',' if brace_depth > 0 => out.push('|'),
            '[' => {
                let close = chars[i + 1..].iter().position(|&ch| ch == ']');
                match close {
                    Some(offset) => {
                        let class: String = chars[i + 1..i + 1 + offset].iter().collect();
                        let class = class.replacen('!', "^", usize::from(class.starts_with('!')));
                        out.push('[');
                        out.push_str(&class.replace('\\', "\\\\"));
                        out.push(']');
                        i += offset + 2;
                        continue;
                    }
                    None => out.push_str("\\["),
                }
            }
            other => out.push_str(&regex::escape(&other.to_string())),
        }
        i += 1;
    }
    if brace_depth > 0 {
        return Err(format!("unbalanced `{{` in glob `{pattern}`"));
    }
    out.push('$');
    Regex::new(&out).map_err(|e| format!("invalid glob `{pattern}`: {e}"))
}

/// Depth-first walk over regular files, skipping heavy and VCS directories and symlinked dirs.
fn walk(dir: &Path, visited: &mut usize, on_file: &mut dyn FnMut(&Path)) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        if *visited >= MAX_WALK_FILES {
            return;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            let name = entry.file_name();
            if SKIP_DIRS.iter().any(|skip| name == *skip) {
                continue;
            }
            walk(&path, visited, on_file);
        } else if kind.is_file() {
            *visited += 1;
            on_file(&path);
        }
    }
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn looks_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8_192).any(|&byte| byte == 0)
}

fn clip_line(line: &str, max: usize) -> String {
    if line.chars().count() <= max {
        return line.to_string();
    }
    let clipped: String = line.chars().take(max).collect();
    format!("{clipped}… [line clipped]")
}

fn context_snippet(text: &str, line: usize, span: usize, context: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let start = line.saturating_sub(context + 1);
    let end = (line - 1 + span + context).min(lines.len());
    lines[start..end]
        .iter()
        .enumerate()
        .map(|(offset, text)| {
            format!(
                "{:>6}\t{}",
                start + offset + 1,
                clip_line(text, MAX_LINE_CHARS)
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn human_bytes(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 20 => format!("{:.1} MB", b as f64 / f64::from(1u32 << 20)),
        b if b >= 1 << 10 => format!("{:.1} KB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

fn str_arg<'a>(args: &'a Value, name: &str) -> Result<&'a str, String> {
    args.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string argument `{name}`"))
}

fn usize_arg(args: &Value, name: &str) -> Option<usize> {
    let value = args.get(name)?;
    value
        .as_u64()
        .or_else(|| value.as_f64().filter(|v| *v >= 0.0).map(|v| v as u64))
        .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()))
        .and_then(|v| usize::try_from(v).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "harness-workspace-{name}-{}-{}",
            std::process::id(),
            crate::model::new_id("t")
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: "c".into(),
            name: name.into(),
            arguments,
        }
    }

    fn tools(root: &Path) -> WorkspaceTools {
        WorkspaceTools::new(root).unwrap()
    }

    #[test]
    fn reads_with_line_numbers_and_paging() {
        let root = temp_root("read");
        let body: String = (1..=10).map(|i| format!("line {i}\n")).collect();
        fs::write(root.join("a.txt"), body).unwrap();
        let mut ws = tools(&root);
        let out = ws
            .execute(&call(
                "read_file",
                json!({"path": "a.txt", "offset": 3, "limit": 2}),
            ))
            .unwrap();
        assert!(out.contains("     3\tline 3"));
        assert!(out.contains("     4\tline 4"));
        assert!(!out.contains("line 5"));
        assert!(out.contains("[lines 3-4 of 10"));
    }

    #[test]
    fn reading_in_a_folder_with_notes_attaches_them_once() {
        let root = temp_root("folder-notes");
        fs::create_dir_all(root.join("api/src")).unwrap();
        fs::write(root.join("AGENTS.md"), "root notes").unwrap();
        fs::write(root.join("api/AGENTS.md"), "run `make api-test`").unwrap();
        fs::write(root.join("api/src/a.rs"), "fn a() {}").unwrap();
        fs::write(root.join("api/src/b.rs"), "fn b() {}").unwrap();
        fs::write(root.join("top.rs"), "fn t() {}").unwrap();
        let mut ws = tools(&root);
        let read = |ws: &mut WorkspaceTools, path: &str| {
            ws.execute(&call("read_file", json!({"path": path})))
                .unwrap()
        };
        // The root's notes are in the system prompt, not repeated on reads.
        assert!(!read(&mut ws, "top.rs").contains("notes for agents"));
        let first = read(&mut ws, "api/src/a.rs");
        assert!(
            first.contains("notes for agents from api/AGENTS.md"),
            "{first}"
        );
        assert!(first.contains("make api-test"));
        assert!(!read(&mut ws, "api/src/b.rs").contains("notes for agents"));
    }

    #[test]
    fn refuses_paths_outside_the_workspace() {
        let root = temp_root("escape");
        let mut ws = tools(&root);
        for path in ["../outside.txt", "/etc/passwd", "a/../../b"] {
            let err = ws
                .execute(&call("read_file", json!({"path": path})))
                .unwrap_err();
            assert!(err.contains("outside the workspace"), "{path}: {err}");
        }
        let err = ws
            .execute(&call(
                "write_file",
                json!({"path": "../evil.txt", "content": "x"}),
            ))
            .unwrap_err();
        assert!(err.contains("outside the workspace"));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_escapes() {
        let root = temp_root("symlink");
        let outside = temp_root("symlink-target");
        fs::write(outside.join("secret.txt"), "secret").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        let mut ws = tools(&root);
        let err = ws
            .execute(&call("read_file", json!({"path": "link/secret.txt"})))
            .unwrap_err();
        assert!(err.contains("outside the workspace"));
    }

    #[test]
    fn missed_edit_returns_literal_lines_without_changing_the_file() {
        let root = temp_root("edit-hint");
        let original = "{\n  \"debug\": false,\n  \"port\": 3000\n}\n";
        fs::write(root.join("config.json"), original).unwrap();
        let mut ws = tools(&root);
        ws.execute(&call("read_file", json!({"path":"config.json"})))
            .unwrap();
        let miss = ws.execute(&call("edit_file", json!({
            "path":"config.json", "old_string":"{\"debug\":false,\"port\":3000}", "new_string":"bad"
        }))).unwrap_err();
        assert!(
            miss.contains("line 2  \"  \\\"debug\\\": false,\""),
            "{miss}"
        );
        assert!(miss.contains("line 3  \"  \\\"port\\\": 3000\""), "{miss}");
        assert_eq!(
            fs::read_to_string(root.join("config.json")).unwrap(),
            original
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn edit_requires_read_and_unique_match() {
        let root = temp_root("edit");
        fs::write(root.join("m.rs"), "fn a() {}\nfn b() {}\nfn a() {}\n").unwrap();
        let mut ws = tools(&root);
        let edit = |old: &str, new: &str, all: bool| {
            call(
                "edit_file",
                json!({"path": "m.rs", "old_string": old, "new_string": new, "replace_all": all}),
            )
        };
        assert!(
            ws.execute(&edit("fn b", "fn c", false))
                .unwrap_err()
                .contains("before editing")
        );
        ws.execute(&call("read_file", json!({"path": "m.rs"})))
            .unwrap();
        assert!(
            ws.execute(&edit("fn a", "fn z", false))
                .unwrap_err()
                .contains("matches 2 times")
        );
        assert!(
            ws.execute(&edit("fn nope", "x", false))
                .unwrap_err()
                .contains("not found")
        );
        let out = ws.execute(&edit("fn b", "fn c", false)).unwrap();
        assert!(out.contains("replaced 1 occurrence(s) at line 2"));
        ws.execute(&edit("fn a", "fn z", true)).unwrap();
        assert_eq!(
            fs::read_to_string(root.join("m.rs")).unwrap(),
            "fn z() {}\nfn c() {}\nfn z() {}\n"
        );
    }

    #[test]
    fn an_identical_edit_is_never_evidence_that_unread_work_was_done() {
        let root = temp_root("same-edit");
        fs::write(root.join("task.py"), "raise NotImplementedError\n").unwrap();
        let mut ws = tools(&root);
        let same = |value: &str| {
            call(
                "edit_file",
                json!({"path":"task.py","old_string":value,"new_string":value}),
            )
        };
        assert!(ws.execute(&same("pass")).unwrap_err().contains("read_file"));
        ws.execute(&call("read_file", json!({"path":"task.py"})))
            .unwrap();
        assert!(ws.execute(&same("pass")).unwrap_err().contains("not found"));
        assert!(
            ws.execute(&same("raise"))
                .unwrap_err()
                .contains("No edit applied")
        );
        assert_eq!(
            fs::read_to_string(root.join("task.py")).unwrap(),
            "raise NotImplementedError\n"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn whole_file_writes_report_dropped_settings_without_disclosing_values() {
        let root = temp_root("overwrite");
        let before = r#"{"service":"private","mode":true,"port":3000}"#;
        fs::write(root.join("service.json"), before).unwrap();
        let mut ws = tools(&root);
        ws.execute(&call("read_file", json!({"path":"service.json"})))
            .unwrap();
        let write = |content: &str| {
            call(
                "write_file",
                json!({"path":"service.json","content":content}),
            )
        };
        assert!(
            ws.execute(&write(before))
                .unwrap()
                .contains("already identical")
        );
        let after = r#"{"port":8000}"#;
        let result = ws.execute(&write(after)).unwrap();
        assert!(result.contains("Removed 2 of 3") && !result.contains("private"));
        assert_eq!(
            fs::read_to_string(root.join("service.json")).unwrap(),
            after
        );
        assert!(ws.execute(&write("{")).unwrap().contains("invalid JSON"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn intervening_edits_survive_until_the_agent_rereads_the_file() {
        let root = temp_root("revision");
        let path = root.join("example.txt");
        fs::write(&path, "left\noriginal\n").unwrap();
        let mut ws = tools(&root);
        let read = call("read_file", json!({"path":"example.txt"}));
        let write = call(
            "write_file",
            json!({"path":"example.txt","content":"short"}),
        );
        let edit = call(
            "edit_file",
            json!({"path":"example.txt","old_string":"left","new_string":"right"}),
        );
        assert!(
            ws.execute(&call(
                "read_file",
                json!({"path":"example.txt","offset":50})
            ))
            .is_err()
        );
        assert!(ws.execute(&write).is_err());
        ws.execute(&read).unwrap();
        // Same size and the exact edit anchor is still present.
        fs::write(&path, "left\nexternal\n").unwrap();
        for change in [&edit, &write] {
            assert!(ws.execute(change).unwrap_err().contains("changed since"));
            assert_eq!(fs::read_to_string(&path).unwrap(), "left\nexternal\n");
        }
        ws.execute(&read).unwrap();
        ws.execute(&edit).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "right\nexternal\n");
        ws.execute(&write).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "short");
        fs::remove_file(&path).unwrap();
        assert!(ws.execute(&write).unwrap_err().contains("removed"));
        assert!(!path.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn write_creates_but_will_not_blindly_overwrite() {
        let root = temp_root("write");
        let mut ws = tools(&root);
        let out = ws
            .execute(&call(
                "write_file",
                json!({"path": "deep/new/file.txt", "content": "hi\n"}),
            ))
            .unwrap();
        assert!(out.starts_with("created deep/new/file.txt"));
        fs::write(root.join("existing.txt"), "keep").unwrap();
        let err = ws
            .execute(&call(
                "write_file",
                json!({"path": "existing.txt", "content": "clobber"}),
            ))
            .unwrap_err();
        assert!(err.contains("read_file it before overwriting"));
        assert_eq!(
            fs::read_to_string(root.join("existing.txt")).unwrap(),
            "keep"
        );
    }

    #[test]
    fn glob_matches_names_and_paths() {
        let root = temp_root("glob");
        fs::create_dir_all(root.join("src/nested")).unwrap();
        fs::create_dir_all(root.join("target/debug")).unwrap();
        fs::write(root.join("src/lib.rs"), "").unwrap();
        fs::write(root.join("src/nested/mod.rs"), "").unwrap();
        fs::write(root.join("src/notes.md"), "").unwrap();
        fs::write(root.join("target/debug/build.rs"), "").unwrap();
        let ws = tools(&root);
        let out = ws.glob(&json!({"pattern": "*.rs"})).unwrap();
        assert_eq!(out, "src/lib.rs\nsrc/nested/mod.rs");
        let out = ws.glob(&json!({"pattern": "src/*.{rs,md}"})).unwrap();
        assert_eq!(out, "src/lib.rs\nsrc/notes.md");
        let out = ws.glob(&json!({"pattern": "src/**/mod.rs"})).unwrap();
        assert_eq!(out, "src/nested/mod.rs");
        assert!(
            ws.glob(&json!({"pattern": "*.py"}))
                .unwrap()
                .starts_with("no files match")
        );
    }

    #[test]
    fn grep_finds_matches_with_context_and_filters() {
        let root = temp_root("grep");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/a.rs"), "one\nTODO: fix\nthree\n").unwrap();
        fs::write(root.join("src/b.txt"), "todo later\n").unwrap();
        fs::write(root.join("bin.dat"), [0u8, 1, 2, b'T', b'O', b'D', b'O']).unwrap();
        let ws = tools(&root);
        let out = ws
            .grep(&json!({"pattern": "todo", "case_insensitive": true}))
            .unwrap();
        assert!(out.contains("src/a.rs:2:TODO: fix"));
        assert!(out.contains("src/b.txt:1:todo later"));
        assert!(!out.contains("bin.dat"));
        let out = ws
            .grep(&json!({"pattern": "TODO", "glob": "*.rs", "context": 1}))
            .unwrap();
        assert!(out.contains("src/a.rs-1-one"));
        assert!(out.contains("src/a.rs:2:TODO: fix"));
        assert!(out.contains("src/a.rs-3-three"));
        assert!(!out.contains("b.txt"));
        assert!(
            ws.grep(&json!({"pattern": "("}))
                .unwrap_err()
                .contains("invalid regex")
        );
    }

    #[test]
    fn todo_write_tracks_the_plan() {
        let root = temp_root("todo");
        let mut ws = tools(&root);
        let out = ws
            .execute(&call(
                "todo_write",
                json!({"todos": [
                    {"content": "read code", "status": "completed"},
                    {"content": "fix bug", "status": "in_progress"},
                    {"content": "run tests", "status": "pending"}
                ]}),
            ))
            .unwrap();
        assert!(out.starts_with("plan (1/3 done)"));
        assert!(out.contains("[x] read code"));
        assert!(out.contains("[~] fix bug"));
        assert!(out.contains("[ ] run tests"));
        assert_eq!(ws.todos().len(), 3);
    }

    #[test]
    fn list_dir_puts_directories_first() {
        let root = temp_root("list");
        fs::create_dir_all(root.join("zdir")).unwrap();
        fs::write(root.join("afile"), "abc").unwrap();
        let ws = tools(&root);
        let out = ws.list_dir(&json!({})).unwrap();
        let zdir = out.find("zdir/").unwrap();
        let afile = out.find("afile").unwrap();
        assert!(zdir < afile);
        assert!(out.contains("(3 B)"));
    }

    #[test]
    fn glob_translation() {
        let re = glob_to_regex("**/*.rs").unwrap();
        assert!(re.is_match("a.rs"));
        assert!(re.is_match("x/y/a.rs"));
        assert!(!re.is_match("a.rsx"));
        let re = glob_to_regex("src/[!t]*.rs").unwrap();
        assert!(re.is_match("src/main.rs"));
        assert!(!re.is_match("src/test.rs"));
        assert!(glob_to_regex("{a,b").is_err());
    }
}
