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
const PAGE_SUFFIX: &str = "; pass offset/limit to read more]";
/// Largest folder notes file attached to a read (the rest is a read away).
const FOLDER_NOTES_MAX_CHARS: usize = 16_000;
/// Lines longer than this are clipped in tool output.
const MAX_LINE_CHARS: usize = 400;

/// Detect the page footer, including when followed by folder notes or a meter.
/// Source lines start with a number and cannot impersonate this footer.
pub(crate) fn is_partial_read(output: &str) -> bool {
    output
        .lines()
        .any(|line| line.starts_with("[lines ") && line.ends_with(PAGE_SUFFIX))
}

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

#[derive(Clone, Debug)]
struct PendingPage {
    lines: std::ops::RangeInclusive<usize>,
    call_id: String,
    length: usize,
    digest: [u8; 32],
}

/// Executor for the workspace tool family.
#[derive(Clone, Debug)]
pub struct WorkspaceTools {
    root: PathBuf,
    revisions: BTreeMap<PathBuf, [u8; 32]>,
    /// Only the most recently requested page of the current revision is addressable.
    pages: BTreeMap<PathBuf, std::ops::RangeInclusive<usize>>,
    /// Direct callers receive the output immediately. In an agent loop the
    /// next successful model request must confirm receipt before a line edit.
    pending: Option<BTreeMap<PathBuf, PendingPage>>,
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
            pages: BTreeMap::new(),
            pending: None,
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

    fn read_file(&mut self, call: &ToolCall) -> Result<String, String> {
        let args = &call.arguments;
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
        if let Some(pending) = &mut self.pending {
            pending.insert(
                path.clone(),
                PendingPage {
                    lines: offset..=end,
                    call_id: call.id.clone(),
                    length: out.len(),
                    digest: Sha256::digest(out.as_bytes()).into(),
                },
            );
        } else {
            self.pages.insert(path.clone(), offset..=end);
        }
        if offset > 1 || end < total {
            out.push_str(&format!("[lines {offset}-{end} of {total}{PAGE_SUFFIX}\n"));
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
        self.pages.remove(path);
        if let Some(pending) = &mut self.pending {
            pending.remove(path);
        }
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

    /// Like edit_file, verify the entire read revision on the same open
    /// descriptor. A line number alone never authorizes a write.
    fn replace_lines(&mut self, args: &Value) -> Result<String, String> {
        let raw = str_arg(args, "path")?;
        let content = str_arg(args, "content")?;
        let number = |key: &str| {
            args[key]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("`{key}` must be a positive integer"))
        };
        let start = number("start_line")?;
        let end = if args.get("end_line").is_some() {
            number("end_line")?
        } else {
            start
        };
        if start > end {
            return Err("end_line must be at least start_line".into());
        }
        let path = self.resolve(raw)?;
        if !self
            .pages
            .get(&path)
            .is_some_and(|page| page.contains(&start) && page.contains(&end))
        {
            let offset = start.saturating_sub(3).max(1);
            let limit = end.saturating_sub(offset).saturating_add(5).clamp(16, 5000);
            return Err(format!(
                "Read lines {start}–{end} in a complete page first. Call read_file with {} and review the result before editing.",
                json!({"path":raw,"offset":offset,"limit":limit})
            ));
        }
        let (file, bytes) = self.open_current(&path, raw)?;
        let mut text = String::from_utf8(bytes).map_err(|e| format!("read {raw}: {e}"))?;
        let mut lines = text.split_inclusive('\n');
        let from = lines.by_ref().take(start - 1).map(str::len).sum::<usize>();
        let to = from + lines.take(end - start + 1).map(str::len).sum::<usize>();
        let old = &text[from..to];
        if old
            .lines()
            .any(|line| line.chars().count() > MAX_LINE_CHARS)
        {
            return Err(
                "A selected line was clipped. Use an exact text edit or a script instead.".into(),
            );
        }
        // Treat one trailing newline in the payload as optional. Preserve
        // the existing line ending at the boundary and all unrelated bytes.
        let crlf = old.split_once('\n').map_or_else(
            || text[..from].ends_with("\r\n"),
            |(line, _)| line.ends_with('\r'),
        );
        let eol = if crlf { "\r\n" } else { "\n" };
        let normalized = content.replace("\r\n", "\n");
        let mut replacement = normalized
            .strip_suffix('\n')
            .unwrap_or(&normalized)
            .replace('\n', eol);
        if !content.is_empty() && old.ends_with('\n') {
            replacement.push_str(eol);
        }
        if old == replacement {
            return Err(format!(
                "No edit applied. Lines {start}–{end} already have this content. Keep the range and supply changed text."
            ));
        }
        // An omitted end defaults to one line. A model retrying the unchanged
        // block without its end would silently duplicate every following line.
        // Compare only against lines delivered to the model on the last page.
        if args.get("end_line").is_none() && !content.is_empty() {
            let last = start.saturating_add(replacement.lines().count().saturating_sub(1));
            if last > start
                && self.pages[&path].contains(&last)
                && text[from..]
                    .lines()
                    .take(last - start + 1)
                    .eq(replacement.lines())
            {
                return Err(format!(
                    "No edit applied. Lines {start}–{last} already have this content. Set end_line to {last} and supply the corrected block. To duplicate lines deliberately, set end_line to {start}."
                ));
            }
        }
        text.replace_range(from..to, &replacement);
        self.save_file(file, &path, &text)?;
        let preview = context_snippet(&text, start, replacement.lines().count().clamp(1, 8), 2);
        Ok(format!(
            "edited {} lines {start}–{end}. Read the file again before another line edit.\n{preview}",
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

    fn search_dir(&self, base: &Path, mut on_file: impl FnMut(&Path)) -> Result<Walk, String> {
        let mut walk = Walk::default();
        walk.descend(base, &mut on_file).map_err(|e| {
            let path = clip_line(&self.display(base), 240);
            format!("Cannot search directory `{path}` ({e}). Check the path or omit it to search the workspace root.")
        })?;
        Ok(walk)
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
        let walk = self.search_dir(&base, |path| {
            let rel = path.strip_prefix(&base).unwrap_or(path);
            let rel = rel.to_string_lossy().replace('\\', "/");
            if matcher.is_match(&rel) {
                hits.push(self.display(path));
            }
        })?;
        hits.sort();
        let total = hits.len();
        hits.truncate(limit);
        let mut out = if total == 0 {
            format!("no files match `{pattern}` under {}", self.display(&base))
        } else {
            hits.join("\n")
        };
        if total > limit {
            out.push_str(&format!(
                "\n[{} more matches; narrow the pattern]",
                total - limit
            ));
        }
        walk.report_gaps(&mut out);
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
        let walk = if base.is_file() {
            files.push(base.clone());
            Walk::default()
        } else {
            let walk = self.search_dir(&base, |path| {
                if let Some(filter) = &filter {
                    let rel = path.strip_prefix(&base).unwrap_or(path);
                    if !filter.is_match(&rel.to_string_lossy().replace('\\', "/")) {
                        return;
                    }
                }
                files.push(path.to_path_buf());
            })?;
            files.sort();
            walk
        };

        let mut out = String::new();
        let mut scanned = 0usize;
        let mut capped = false;
        let mut matches = 0usize;
        let mut matched_files = 0usize;
        'files: for file in &files {
            if !fs::metadata(file).is_ok_and(|m| m.is_file() && m.len() <= MAX_GREP_BYTES) {
                continue;
            }
            let Ok(bytes) = fs::read(file) else { continue };
            if looks_binary(&bytes) {
                continue;
            }
            scanned += 1;
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            let mut file_hit = false;
            let mut last_printed: Option<usize> = None;
            for (index, line) in lines.iter().enumerate() {
                if !regex.is_match(line) {
                    continue;
                }
                if matches >= limit {
                    capped = true;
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
            let unit = if scanned == 1 { "file" } else { "files" };
            out = format!(
                "no matches for `{pattern}` in {scanned} {unit} under {}",
                self.display(&base)
            );
            let skipped = files.len() - scanned;
            if skipped > 0 {
                out.push_str(&format!(
                    " ({skipped} skipped as binary, large or unreadable)"
                ));
            }
            if files.is_empty() && filter.is_some() {
                out.push_str(". No files passed the glob filter.");
            } else if files.is_empty() && base != self.root {
                // A real content miss is not evidence of a wrong directory.
                out.push_str(". Omit `path` to search from the workspace root.");
            }
        } else {
            let note = if capped {
                ", result cap reached, narrow the search"
            } else {
                ""
            };
            out.push_str(&format!(
                "[{matches} match(es) in {matched_files} file(s){note}]"
            ));
        }
        walk.report_gaps(&mut out);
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
    fn delivered_reads(&mut self, reads: &[(&str, &str)]) {
        for (path, page) in std::mem::take(self.pending.get_or_insert_default()) {
            // Appended project notes and guidance are fine. A hook replacing
            // the numbered lines is not evidence that those lines were seen.
            if reads.iter().any(|&(id, text)| {
                id == page.call_id
                    && text
                        .as_bytes()
                        .get(..page.length)
                        .is_some_and(|bytes| <[u8; 32]>::from(Sha256::digest(bytes)) == page.digest)
            }) {
                self.pages.insert(path, page.lines);
            }
        }
    }

    fn end_task(&mut self) {
        self.pending = None;
        self.pages.clear();
    }

    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        match call.name.as_str() {
            "read_file" => self.read_file(call),
            "write_file" => self.write_file(&call.arguments),
            "edit_file" => self.edit_file(&call.arguments),
            "replace_lines" => self.replace_lines(&call.arguments),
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

/// Opt-in alternative to copying a large old_string. It shares the same
/// read-before-write revision check and approval level as edit_file.
pub(crate) fn replace_lines_spec() -> ToolSpec {
    ToolSpec::new("replace_lines",
        "Replace numbered lines from the latest read_file of this file. Use 1-based start_line and inclusive end_line (defaults to start_line). Supply complete replacement lines with indentation and no line numbers. Empty content deletes those lines. Read again before the next edit.",
        json!({"type":"object","properties":{
            "path":{"type":"string"},
            "start_line":{"type":"integer","minimum":1},
            "end_line":{"type":"integer","minimum":1},
            "content":{"type":"string"}
        },"required":["path","start_line","content"],"additionalProperties":false})
    ).with_permission(Permission::Ask).with_read_only(false)
}

/// Specs for the standard workspace tools. Reads are allowed and writes ask.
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

/// A failed starting directory is a tool error. Inside a tree we keep partial
/// results, but make gaps visible so an empty result isn't mistaken for proof.
#[derive(Default)]
struct Walk {
    visited: usize,
    unreadable: usize,
    capped: bool,
}

impl Walk {
    fn descend(&mut self, dir: &Path, on_file: &mut dyn FnMut(&Path)) -> std::io::Result<()> {
        let mut entries: Vec<_> = fs::read_dir(dir)?
            .filter_map(|entry| {
                if entry.is_err() {
                    self.unreadable += 1;
                }
                entry.ok()
            })
            .collect();
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            if self.visited >= MAX_WALK_FILES {
                self.capped = true;
                break;
            }
            let Ok(kind) = entry.file_type() else {
                self.unreadable += 1;
                continue;
            };
            if kind.is_dir() {
                let name = entry.file_name();
                if SKIP_DIRS.iter().any(|skip| name == *skip) {
                    continue;
                }
                if self.descend(&entry.path(), on_file).is_err() {
                    self.unreadable += 1;
                }
            } else if kind.is_file() {
                self.visited += 1;
                on_file(&entry.path());
            }
        }
        Ok(())
    }

    fn report_gaps(&self, out: &mut String) {
        if self.capped {
            out.push_str(&format!(
                "\n[Stopped after {MAX_WALK_FILES} files. Narrow the search path.]"
            ));
        }
        if self.unreadable != 0 {
            out.push_str(&format!(
                "\n[Skipped {} unreadable entries.]",
                self.unreadable
            ));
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

    #[test]
    fn line_edits_wait_for_the_model_to_receive_the_numbered_page() {
        let root = temp_root("review");
        let mut ws = WorkspaceTools::new(&root).unwrap();
        let path = root.join("file");
        fs::write(&path, "one\ntwo\nthree").unwrap();
        let read = call("read_file", json!({"path":"file"}));
        let edit = call(
            "replace_lines",
            json!({"path":"file","start_line":2,"content":"new"}),
        );
        ws.delivered_reads(&[]);
        let original = ws.execute(&read).unwrap();
        assert!(ws.execute(&edit).is_err(), "same batch");
        ws.delivered_reads(&[]);
        assert!(ws.execute(&edit).is_err(), "dropped or truncated");
        ws.execute(&read).unwrap();
        ws.delivered_reads(&[(&read.id, &original.replace("two", "***"))]);
        assert!(ws.execute(&edit).is_err(), "replaced text");
        ws.execute(&read).unwrap();
        ws.delivered_reads(&[("different-id", &original)]);
        assert!(ws.execute(&edit).is_err(), "other call");
        assert_eq!(fs::read_to_string(&path).unwrap(), "one\ntwo\nthree");
        ws.execute(&read).unwrap();
        ws.delivered_reads(&[(&read.id, &format!("{original}\n[notes]"))]);
        ws.execute(&edit).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "one\nnew\nthree");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn omitting_the_end_of_an_unchanged_block_cannot_silently_duplicate_it() {
        let root = temp_root("duplicate-lines");
        let path = root.join("file");
        let original = "header\r\nfirst\r\nnext\r\nlast";
        fs::write(&path, original).unwrap();
        let mut ws = WorkspaceTools::new(&root).unwrap();
        ws.execute(&call("read_file", json!({"path":"file"})))
            .unwrap();
        let mut args =
            json!({"path":"file","start_line":2,"end_line":4,"content":"first\nnext\nlast"});
        assert!(ws.replace_lines(&args).unwrap_err().contains("2–4"));
        args.as_object_mut().unwrap().remove("end_line");
        let warning = ws.replace_lines(&args).unwrap_err();
        assert!(warning.contains("end_line to 4"), "{warning}");
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
        // An explicit single-line range can still repeat lines deliberately.
        args["end_line"] = json!(2);
        ws.replace_lines(&args).unwrap();
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            "header\r\nfirst\r\nnext\r\nlast\r\nnext\r\nlast"
        );
    }

    #[test]
    fn line_edits_use_a_fresh_visible_page_and_preserve_line_endings() {
        let root = temp_root("line-edit");
        let mut ws = WorkspaceTools::new(&root).unwrap();
        let path = root.join("file");
        let original = "first\r\nsame\r\nsame\r\n終";
        fs::write(&path, original).unwrap();
        let read = call("read_file", json!({"path":"file","offset":2,"limit":2}));
        let edit = call(
            "replace_lines",
            json!({"path":"file","start_line":3,"content":"new\nnext\n"}),
        );
        assert!(ws.execute(&edit).is_err());
        ws.execute(&read).unwrap();
        for (start, end) in [(0, 1), (1, 2), (3, 2), (3, 4), (6, 7)] {
            let bad = call(
                "replace_lines",
                json!({"path":"file","start_line":start,"end_line":end,"content":"wrong"}),
            );
            assert!(ws.execute(&bad).is_err());
        }
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
        ws.execute(&edit).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "first\r\nsame\r\nnew\r\nnext\r\n終"
        );
        assert!(ws.execute(&edit).is_err());
        let all = call("read_file", json!({"path":"file"}));
        ws.execute(&all).unwrap();
        let tail = call(
            "replace_lines",
            json!({"path":"file","start_line":5,"content":"new\nlast\n"}),
        );
        ws.execute(&tail).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "first\r\nsame\r\nnew\r\nnext\r\nnew\r\nlast"
        );
        ws.execute(&all).unwrap();
        let delete = call(
            "replace_lines",
            json!({"path":"file","start_line":2,"end_line":5,"content":""}),
        );
        ws.execute(&delete).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "first\r\nlast");
        ws.execute(&all).unwrap();
        fs::write(&path, "external\nchange").unwrap();
        assert!(
            ws.execute(&call(
                "replace_lines",
                json!({"path":"file","start_line":1,"content":"x"})
            ))
            .unwrap_err()
            .contains("changed")
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "external\nchange");
        ws.execute(&all).unwrap();
        ws.end_task();
        assert!(
            ws.execute(&call(
                "replace_lines",
                json!({"path":"file","start_line":1,"content":"x"})
            ))
            .is_err()
        );
        let long = "a".repeat(MAX_LINE_CHARS + 1);
        fs::write(&path, &long).unwrap();
        ws.execute(&all).unwrap();
        assert!(
            ws.execute(&call(
                "replace_lines",
                json!({"path":"file","start_line":1,"content":"x"})
            ))
            .unwrap_err()
            .contains("clipped")
        );
        assert_eq!(fs::read_to_string(path).unwrap(), long);
        fs::remove_dir_all(root).unwrap();
    }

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
        assert!(is_partial_read(&out));
        assert!(!is_partial_read(
            "     1\t[lines 3-4 of 10; pass offset/limit to read more]\n"
        ));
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
    fn search_distinguishes_invalid_roots_from_empty_directories() {
        let root = temp_root("invalid-search");
        fs::create_dir(root.join("src")).unwrap();
        fs::write(root.join("README"), "sample").unwrap();
        let ws = tools(&root);
        let missing = json!({"path": "srrc", "pattern": "sample"});
        for message in [
            ws.grep(&missing).unwrap_err(),
            ws.glob(&missing).unwrap_err(),
        ] {
            assert!(message.contains("`srrc`") && message.contains("workspace root"));
        }
        assert!(ws.glob(&json!({"path": "README", "pattern": "*"})).is_err());
        assert!(
            ws.grep(&json!({"path": "README", "pattern": "sample"}))
                .unwrap()
                .contains("README:1:sample")
        );
        let empty = ws
            .grep(&json!({"path": "src", "pattern": "sample"}))
            .unwrap();
        assert!(empty.starts_with("no matches") && empty.contains("0 files under src"));
        assert!(empty.contains("Omit `path`"));
        assert!(!empty.contains("README"));
    }

    #[test]
    fn grep_counts_text_reads_and_reports_empty_filters_and_actual_caps() {
        let root = temp_root("grep-misses");
        fs::write(root.join("code"), "one\ntwo\n").unwrap();
        fs::write(root.join("data"), [0u8, 1, 2, 3]).unwrap();
        fs::File::create(root.join("huge"))
            .unwrap()
            .set_len(MAX_GREP_BYTES + 1)
            .unwrap();
        let ws = tools(&root);
        let named = ws
            .grep(&json!({"path": "code", "pattern": "none"}))
            .unwrap();
        assert_eq!(named, "no matches for `none` in 1 file under code");
        let miss = ws.grep(&json!({"pattern": "none"})).unwrap();
        assert!(
            miss.contains("1 file under .") && miss.contains("2 skipped"),
            "{miss}"
        );
        let filtered = ws
            .grep(&json!({"pattern": "none", "glob": "*.rs"}))
            .unwrap();
        assert!(filtered.contains("0 files") && filtered.contains("glob filter"));
        let exact = ws
            .grep(&json!({"pattern": "one", "max_results": 1}))
            .unwrap();
        assert!(!exact.contains("result cap"));
        let capped = ws
            .grep(&json!({"pattern": "one|two", "max_results": 1}))
            .unwrap();
        assert!(capped.contains("result cap") && !capped.contains("two"));
    }

    #[test]
    fn partial_walk_warns_when_the_file_budget_is_exhausted() {
        let root = temp_root("partial-walk");
        fs::write(root.join("code"), "example").unwrap();
        let mut walk = Walk {
            visited: MAX_WALK_FILES,
            ..Default::default()
        };
        walk.descend(&root, &mut |_| panic!("past budget")).unwrap();
        let mut note = String::new();
        walk.report_gaps(&mut note);
        assert!(note.contains("Narrow the search path"));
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
