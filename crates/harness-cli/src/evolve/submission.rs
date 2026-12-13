//! Single-setting proposals avoid nesting a whole JSON document inside a
//! write_file call. The caller never supplies a path or a candidate id.

use std::path::{Path, PathBuf};

use harness_core::{HarnessConfig, ToolCall, ToolExecutor, ToolSpec};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{ProposalsOnly, candidates, proposal_files, same_harness, store};

pub(super) const NAME: &str = "submit_change";
const SETTINGS: &[&str] = &[
    "prompt_appendix",
    "finish_check",
    "plan_first",
    "edit_guidance",
    "relative_workspace",
    "max_repeated_calls",
    "meter",
    "bootstrap",
    "self_managed_context",
    "compact_at",
    "compact_to",
    "quiet_return_secs",
];

pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(NAME,
        "Submit one setting change to the selected parent. Inherit all other settings and scripts. Each call creates a separate proposal.",
        json!({
            "type":"object", "additionalProperties":false,
            "required":["setting","value","notes"],
            "properties":{
                "setting":{"type":"string","enum":SETTINGS},
                "value":{"type":"string","description":"New value as text. Use true or false for flags, digits for numbers and plain instructions for prompt_appendix."},
                "notes":{"type":"string","description":"How the observed behavior motivates this change."}
            }
        })
    ).with_read_only(false)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    setting: String,
    value: String,
    notes: String,
}

pub(super) struct Submission {
    view: PathBuf,
    parent: String,
    limit: usize,
}

impl Submission {
    pub fn new(view: &Path, parent: &str, limit: usize) -> Self {
        Self {
            view: view.to_owned(),
            parent: parent.to_owned(),
            limit,
        }
    }

    fn submit(&self, change: Change) -> Result<String, String> {
        let field = change.setting.as_str();
        if !SETTINGS.contains(&field) || change.notes.trim().is_empty() {
            return Err("choose one supported setting and explain the change in notes".into());
        }
        let files = proposal_files(&self.view);
        if files.len() >= self.limit {
            return Err("all proposal slots are full, summarize the changes now".into());
        }
        let pool = candidates(&self.view);
        let parent = pool
            .iter()
            .find(|i| i.id == self.parent)
            .ok_or("missing proposal parent")?;
        let mut config = serde_json::to_value(&parent.config).map_err(|e| e.to_string())?;
        let value = if field == "prompt_appendix" {
            Value::String(change.value)
        } else {
            serde_json::from_str(change.value.trim())
                .map_err(|_| format!("expected a boolean or number for {field}"))?
        };
        config[field] = value.clone();
        let mut candidate: HarnessConfig =
            serde_json::from_value(config).map_err(|e| e.to_string())?;
        candidate.base_dir.clone_from(&parent.config.base_dir);
        candidate.validate()?;
        if let Some(duplicate) = pool.iter().find(|i| same_harness(&candidate, &i.config)) {
            return Err(format!(
                "identical to {}. Try a different value or setting.",
                duplicate.id
            ));
        }
        let changes = json!({(field): value});
        for file in files.iter().filter(|p| p.is_file()) {
            if let Ok(raw) = std::fs::read(file)
                && let Ok(edit) = serde_json::from_slice::<Value>(&raw)
                && edit["parent"] == self.parent
                && edit["changes"] == changes
            {
                return Err("this proposal is already saved".into());
            }
        }
        let edit = json!({"parent":self.parent, "name":format!("{}-{field}", self.parent),
            "notes":change.notes, "changes":changes});
        let path = format!("proposals/{}.json", harness_core::new_id("change"));
        if !ProposalsOnly::path_allowed(&path) {
            return Err("invalid proposal path".into());
        }
        store::atomic_write(&self.view.join(&path), edit.to_string())?;
        let remaining = self.limit - files.len() - 1;
        Ok(format!("Saved {path}. {remaining} proposal slots left."))
    }
}

impl ToolExecutor for Submission {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        let change = serde_json::from_value(call.arguments.clone()).map_err(|e| e.to_string())?;
        self.submit(change)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evolve::{Scratch, add_candidate};

    #[test]
    fn optional_settings_can_be_submitted_without_rewriting_the_configuration() {
        let root = Scratch::new("optional-settings").unwrap();
        std::fs::create_dir(root.0.join("proposals")).unwrap();
        add_candidate(&root.0, &HarnessConfig::guided(), None).unwrap();
        let handler = Submission::new(&root.0, "c000", 3);
        for setting in ["plan_first", "edit_guidance", "relative_workspace"] {
            let change = |value: &str| Change {
                setting: setting.into(),
                value: value.into(),
                notes: "test".into(),
            };
            assert!(handler.submit(change("1")).is_err());
            assert!(handler.submit(change("false")).is_err());
            handler.submit(change("true")).unwrap();
        }
        assert_eq!(proposal_files(&root.0).len(), 3);
        assert_eq!(candidates(&root.0).len(), 1);
    }

    #[test]
    fn typed_changes_are_validated_before_drawing_a_slot_and_confined_to_proposals() {
        let root = Scratch::new("submission-test").unwrap();
        std::fs::create_dir(root.0.join("proposals")).unwrap();
        add_candidate(&root.0, &HarnessConfig::flow(), None).unwrap();
        let mut handler = Submission::new(&root.0, "c000", 2);
        let call = |setting: &str, value: &str| ToolCall {
            name: NAME.into(),
            id: "example".into(),
            arguments: json!({"setting":setting,"value":value,"notes":"test"}),
        };
        let mut forged = call("finish_check", "true");
        forged.arguments["path"] = json!("../frontier.md");
        assert!(handler.execute(&forged).is_err());
        for (setting, value) in [
            ("scores", "true"),
            ("compact_to", "1.2"),
            ("compact_at", "0.01"),
            ("meter", "true"),
            ("edit_guidance", "true"), // Requires guided tools.
            ("finish_check", "on"),
            ("max_repeated_calls", "false"),
        ] {
            assert!(handler.execute(&call(setting, value)).is_err());
        }
        assert!(proposal_files(&root.0).is_empty());
        assert!(handler.execute(&call("finish_check", "true")).is_ok());
        assert!(handler.execute(&call("finish_check", "true")).is_err());
        assert!(
            handler
                .execute(&call("prompt_appendix", "Use \"quotes\""))
                .is_ok()
        );
        assert!(handler.execute(&call("meter", "false")).is_err());
        let files = proposal_files(&root.0);
        assert_eq!(files.len(), 2);
        let changes: Vec<Value> = files
            .iter()
            .map(|path| {
                let edit: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                assert_eq!(edit["parent"], "c000");
                edit["changes"].clone()
            })
            .collect();
        assert!(changes.contains(&json!({"finish_check":true})));
        assert!(changes.contains(&json!({"prompt_appendix":"Use \"quotes\""})));
        assert!(!root.0.join("frontier.md").exists());
    }
}
