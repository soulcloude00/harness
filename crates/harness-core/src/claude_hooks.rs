//! Hooks in the Claude Code format, so hooks people already wrote work in arh.
//!
//! Read from `.claude/settings.json`, `.claude/settings.local.json` and `.arh/hooks.json` in the
//! workspace, and `~/.claude/settings.json` and `~/.config/arh/hooks.json` for the user.
//! Supported events: `PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Stop`. Each hook gets
//! the event as JSON on stdin; exit 2 blocks (stderr is the reason), exit 0 may print JSON
//! (`decision`, `reason`, `hookSpecificOutput.{permissionDecision, additionalContext,
//! updatedInput, updatedToolOutput}`, `continue`/`stopReason`), anything else is ignored.
//!
//! Hooks run in the same sandbox as the agent's own commands, so a cloned repository's hooks
//! can do no more than the agent could.

use std::path::Path;

use serde_json::{Value, json};

pub const EVENTS: &[&str] = &["PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HookCommand {
    pub event: String,
    /// Tool-name pattern (tool events only): empty or `*` for all, `A|B` alternatives, a
    /// trailing `.*` for a prefix. Matched against Claude's tool names (`Bash`, `Edit`, …).
    pub matcher: String,
    pub command: String,
    pub timeout_secs: u64,
    /// The file it came from.
    pub source: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HookSet {
    pub hooks: Vec<HookCommand>,
}

impl HookSet {
    /// Hooks from the workspace's and (with `home`) the user's settings files.
    pub fn load(root: &Path, home: Option<&Path>) -> Self {
        let mut files: Vec<(std::path::PathBuf, bool)> = vec![
            (root.join(".claude/settings.json"), false),
            (root.join(".claude/settings.local.json"), false),
            (root.join(".arh/hooks.json"), true),
        ];
        if let Some(home) = home {
            files.push((home.join(".claude/settings.json"), false));
            files.push((home.join(".config/arh/hooks.json"), true));
        }
        let mut set = Self::default();
        for (path, whole_file) in files {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            let hooks = if whole_file {
                value.get("hooks").cloned().unwrap_or(value)
            } else {
                match value.get("hooks") {
                    Some(hooks) => hooks.clone(),
                    None => continue,
                }
            };
            set.add(&hooks, &path.display().to_string());
        }
        set
    }

    /// Add hooks from a `{Event: [{matcher, hooks: [{type, command, timeout}]}]}` object.
    pub fn add(&mut self, hooks: &Value, source: &str) {
        let Some(events) = hooks.as_object() else {
            return;
        };
        for (event, groups) in events {
            if !EVENTS.contains(&event.as_str()) {
                continue;
            }
            for group in groups.as_array().into_iter().flatten() {
                let matcher = group
                    .get("matcher")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                for hook in group
                    .get("hooks")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let kind = hook
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("command");
                    let Some(command) = hook.get("command").and_then(Value::as_str) else {
                        continue;
                    };
                    if kind != "command" || command.trim().is_empty() {
                        continue;
                    }
                    self.hooks.push(HookCommand {
                        event: event.clone(),
                        matcher: matcher.clone(),
                        command: command.to_string(),
                        timeout_secs: hook
                            .get("timeout")
                            .and_then(Value::as_u64)
                            .unwrap_or(60)
                            .clamp(1, 600),
                        source: source.to_string(),
                    });
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    /// Hooks for an event (and, for tool events, an arh tool name).
    pub fn matching<'a>(
        &'a self,
        event: &'a str,
        tool: Option<&'a str>,
    ) -> impl Iterator<Item = &'a HookCommand> + 'a {
        self.hooks.iter().filter(move |hook| {
            hook.event == event
                && tool.is_none_or(|name| matches_tool(&hook.matcher, claude_tool_name(name)))
        })
    }
}

fn matches_tool(matcher: &str, tool: &str) -> bool {
    let matcher = matcher.trim();
    if matcher.is_empty() || matcher == "*" || matcher == ".*" {
        return true;
    }
    matcher.split('|').any(|alt| {
        let alt = alt.trim().trim_start_matches('^').trim_end_matches('$');
        match alt.strip_suffix(".*") {
            Some(prefix) => tool.starts_with(prefix),
            None => alt == tool,
        }
    })
}

/// Claude Code's name for an arh tool, so existing matchers (`Bash`, `Edit|Write`) apply.
pub fn claude_tool_name(tool: &str) -> &str {
    match tool {
        "bash" | "shell" => "Bash",
        "read_file" => "Read",
        "edit_file" | "replace_lines" => "Edit",
        "write_file" => "Write",
        "grep" => "Grep",
        "glob" => "Glob",
        "list_dir" => "LS",
        "todo_write" => "TodoWrite",
        other => other,
    }
}

/// Tool arguments in Claude's shape (`file_path` rather than `path`).
pub fn claude_tool_input(arguments: &Value) -> Value {
    let mut input = arguments.clone();
    if let Some(object) = input.as_object_mut()
        && let Some(path) = object.remove("path")
    {
        object.insert("file_path".into(), path);
    }
    input
}

/// Hook-edited arguments back in arh's shape.
pub fn arh_tool_input(input: &Value) -> Value {
    let mut arguments = input.clone();
    if let Some(object) = arguments.as_object_mut()
        && let Some(path) = object.remove("file_path")
    {
        object.insert("path".into(), path);
    }
    arguments
}

/// The event payload a hook reads on stdin.
pub fn payload(event: &str, root: &Path, fields: Value) -> Value {
    let mut base = json!({
        "hook_event_name": event,
        "cwd": root.display().to_string(),
        "session_id": "",
        "transcript_path": "",
    });
    if let (Some(base), Value::Object(more)) = (base.as_object_mut(), fields) {
        base.extend(more);
    }
    base
}

/// What one hook run decided.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    /// Block the action, with the reason the model sees.
    pub block: Option<String>,
    /// Text for the model alongside the action.
    pub context: Option<String>,
    pub updated_input: Option<Value>,
    pub updated_output: Option<String>,
}

/// Read a hook's result: exit 2 blocks; exit 0 may carry JSON; anything else is ignored.
pub fn interpret(event: &str, exit_code: Option<i32>, stdout: &str, stderr: &str) -> Outcome {
    let mut outcome = Outcome::default();
    match exit_code {
        Some(2) => {
            let reason = if stderr.trim().is_empty() {
                stdout.trim()
            } else {
                stderr.trim()
            };
            outcome.block = Some(if reason.is_empty() {
                "blocked by a hook".to_string()
            } else {
                reason.to_string()
            });
        }
        Some(0) => {
            let text = stdout.trim();
            let Ok(value) = serde_json::from_str::<Value>(text) else {
                // Plain stdout from a prompt hook is context for the model.
                if event == "UserPromptSubmit" && !text.is_empty() {
                    outcome.context = Some(text.to_string());
                }
                return outcome;
            };
            let reason = value
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("blocked by a hook");
            let specific = value.get("hookSpecificOutput");
            let field = |key: &str| specific.and_then(|s| s.get(key));
            if value.get("decision").and_then(Value::as_str) == Some("block") {
                outcome.block = Some(reason.to_string());
            }
            if field("permissionDecision").and_then(Value::as_str) == Some("deny") {
                outcome.block = Some(
                    field("permissionDecisionReason")
                        .and_then(Value::as_str)
                        .unwrap_or(reason)
                        .to_string(),
                );
            }
            if value.get("continue").and_then(Value::as_bool) == Some(false) {
                outcome.block = Some(
                    value
                        .get("stopReason")
                        .and_then(Value::as_str)
                        .unwrap_or(reason)
                        .to_string(),
                );
            }
            outcome.context = field("additionalContext")
                .and_then(Value::as_str)
                .map(str::to_string);
            outcome.updated_input = field("updatedInput").cloned();
            outcome.updated_output = field("updatedToolOutput").and_then(|v| match v {
                Value::String(text) => Some(text.clone()),
                Value::Null => None,
                other => Some(other.to_string()),
            });
        }
        _ => {}
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_claude_settings_and_matches_arh_tools() {
        let base = std::env::temp_dir().join(crate::new_id("arh-hooks"));
        let root = base.join("proj");
        std::fs::create_dir_all(root.join(".claude")).unwrap();
        std::fs::write(
            root.join(".claude/settings.json"),
            r#"{"hooks": {
                "PreToolUse": [{"matcher": "Edit|Write", "hooks": [{"type": "command", "command": "./guard.sh", "timeout": 5}]}],
                "PostToolUse": [{"matcher": "", "hooks": [{"type": "command", "command": "fmt"}]}],
                "SessionStart": [{"hooks": [{"type": "command", "command": "unsupported"}]}],
                "Stop": [{"hooks": [{"type": "prompt", "prompt": "not a command"}]}]
            }, "env": {"SECRET": "x"}}"#,
        )
        .unwrap();
        let set = HookSet::load(&root, None);
        assert_eq!(set.hooks.len(), 2);
        assert_eq!(set.matching("PreToolUse", Some("edit_file")).count(), 1);
        assert_eq!(set.matching("PreToolUse", Some("write_file")).count(), 1);
        assert_eq!(set.matching("PreToolUse", Some("bash")).count(), 0);
        assert_eq!(set.matching("PostToolUse", Some("bash")).count(), 1);
        let guard = set
            .matching("PreToolUse", Some("edit_file"))
            .next()
            .unwrap();
        assert_eq!(
            (guard.command.as_str(), guard.timeout_secs),
            ("./guard.sh", 5)
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn interprets_exit_codes_and_json() {
        let blocked = interpret("PreToolUse", Some(2), "", "no edits to migrations/\n");
        assert_eq!(blocked.block.as_deref(), Some("no edits to migrations/"));
        let denied = interpret(
            "PreToolUse",
            Some(0),
            r#"{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "read-only branch"}}"#,
            "",
        );
        assert_eq!(denied.block.as_deref(), Some("read-only branch"));
        let edited = interpret(
            "PreToolUse",
            Some(0),
            r#"{"hookSpecificOutput": {"updatedInput": {"command": "ls -la"}, "additionalContext": "note"}}"#,
            "",
        );
        assert_eq!(edited.updated_input, Some(json!({"command": "ls -la"})));
        assert_eq!(edited.context.as_deref(), Some("note"));
        let plain = interpret("UserPromptSubmit", Some(0), "branch: main", "");
        assert_eq!(plain.context.as_deref(), Some("branch: main"));
        // Other failures don't block.
        assert_eq!(interpret("Stop", Some(1), "", "oops"), Outcome::default());
        assert_eq!(
            claude_tool_input(&json!({"path": "a.rs"})),
            json!({"file_path": "a.rs"})
        );
        assert_eq!(
            arh_tool_input(&json!({"file_path": "a.rs"})),
            json!({"path": "a.rs"})
        );
    }
}
