//! Tool registry, permissions, and the executor/approver interfaces.
//!
//! Tool interfaces are an experimental variable, not plumbing: the same model scores differently
//! with different tool granularity and error messages. This module keeps the surface small and
//! typed, attaches permission metadata to every tool, and lets the harness filter what a given
//! model sees.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::context::estimate_tokens;

/// What the harness may do without asking.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Permission {
    /// Execute without prompting.
    Allow,
    /// Ask the approver.
    Ask,
    /// Never execute.
    Deny,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    Approved,
    Rejected,
}

/// A tool as the model and the policy layer see it.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON schema for the arguments object.
    pub schema: serde_json::Value,
    pub permission: Permission,
    /// Read-only tools are safe to run in parallel and to speculate on.
    pub read_only: bool,
    /// Observation cap before the result enters context.
    pub max_result_tokens: usize,
}

impl ToolSpec {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        schema: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            schema,
            permission: Permission::Ask,
            read_only: true,
            max_result_tokens: 2_000,
        }
    }

    pub fn with_permission(mut self, permission: Permission) -> Self {
        self.permission = permission;
        self
    }

    pub fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    pub fn with_max_result_tokens(mut self, tokens: usize) -> Self {
        self.max_result_tokens = tokens;
        self
    }

    /// Compact text rendering used in the tool-schema context section.
    pub fn prompt_line(&self) -> String {
        format!(
            "- {}: {}\n  arguments: {}",
            self.name, self.description, self.schema
        )
    }

    /// Check arguments against the top level of the schema: object shape, required keys, and
    /// primitive property types. This is deliberately shallow; its job is to turn the common
    /// malformed-call failures into a precise message the model can fix in one turn, before any
    /// side effect runs.
    pub fn validate_arguments(&self, arguments: &serde_json::Value) -> Result<(), String> {
        let Some(schema) = self.schema.as_object() else {
            return Ok(());
        };
        if schema.is_empty() {
            return Ok(());
        }
        let declared_object = schema.get("type").and_then(|t| t.as_str()) == Some("object");
        let Some(args) = arguments.as_object() else {
            if declared_object {
                return Err(format!(
                    "`{}` expects a JSON object of arguments, got {}",
                    self.name,
                    json_kind(arguments)
                ));
            }
            return Ok(());
        };
        if let Some(required) = schema.get("required").and_then(|r| r.as_array()) {
            let missing: Vec<&str> = required
                .iter()
                .filter_map(|key| key.as_str())
                .filter(|key| args.get(*key).is_none_or(serde_json::Value::is_null))
                .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "`{}` is missing required argument(s): {}",
                    self.name,
                    missing.join(", ")
                ));
            }
        }
        if let Some(properties) = schema.get("properties").and_then(|p| p.as_object()) {
            for (key, value) in args {
                let Some(expected) = properties
                    .get(key)
                    .and_then(|p| p.get("type"))
                    .and_then(|t| t.as_str())
                else {
                    continue;
                };
                if value.is_null() {
                    continue;
                }
                let ok = match expected {
                    "string" => value.is_string(),
                    "boolean" => value.is_boolean(),
                    // Models often quote numbers; executors parse those leniently.
                    "integer" => {
                        value.is_i64()
                            || value.is_u64()
                            || value
                                .as_str()
                                .is_some_and(|s| s.trim().parse::<i64>().is_ok())
                    }
                    "number" => {
                        value.is_number()
                            || value
                                .as_str()
                                .is_some_and(|s| s.trim().parse::<f64>().is_ok())
                    }
                    "array" => value.is_array(),
                    "object" => value.is_object(),
                    _ => true,
                };
                if !ok {
                    return Err(format!(
                        "`{}` argument `{key}` must be {expected}, got {}",
                        self.name,
                        json_kind(value)
                    ));
                }
            }
        }
        Ok(())
    }
}

fn json_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// A placeholder for a tool argument omitted from the log and transcript.
pub const REDACTED_ARGUMENT: &str = "[redacted]";

/// The tools available for one run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolRegistry {
    tools: BTreeMap<String, ToolSpec>,
    private_args: BTreeMap<String, BTreeSet<String>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, spec: ToolSpec) {
        self.tools.insert(spec.name.clone(), spec);
    }

    /// Hide a top-level argument in assistant history and tool events. The
    /// approval prompt, validation, hooks and executor still see the original.
    pub fn redact_argument(&mut self, tool: &str, argument: &str) {
        self.private_args
            .entry(tool.into())
            .or_default()
            .insert(argument.into());
    }

    pub(crate) fn history_call(&self, call: &ToolCall) -> ToolCall {
        let mut record = call.clone();
        if let Some(keys) = self.private_args.get(&call.name) {
            for key in keys {
                if let Some(value) = record.arguments.get_mut(key) {
                    *value = REDACTED_ARGUMENT.into();
                }
            }
        }
        record
    }

    pub fn get(&self, name: &str) -> Option<&ToolSpec> {
        self.tools.get(name)
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn specs(&self) -> impl Iterator<Item = &ToolSpec> {
        self.tools.values()
    }

    /// Unknown tools are denied by default.
    pub fn decide(&self, name: &str) -> Permission {
        self.get(name)
            .map_or(Permission::Deny, |spec| spec.permission)
    }

    /// Restrict the registry to tools whose names satisfy `predicate`, e.g. per-model filtering.
    pub fn filtered(&self, predicate: impl Fn(&ToolSpec) -> bool) -> Self {
        Self {
            tools: self
                .tools
                .iter()
                .filter(|(_, spec)| predicate(spec))
                .map(|(name, spec)| (name.clone(), spec.clone()))
                .collect(),
            // A provider can still propose a disabled tool. Rejected calls
            // also appear on the recorded assistant turn.
            private_args: self.private_args.clone(),
        }
    }

    /// Render all tool schemas as one prompt section.
    pub fn schema_prompt(&self) -> String {
        self.tools
            .values()
            .map(ToolSpec::prompt_line)
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn schema_tokens(&self) -> usize {
        estimate_tokens(&self.schema_prompt())
    }
}

/// A concrete call proposed by the model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

impl ToolCall {
    /// Preserve the id and usage of a malformed provider call. The agent rejects
    /// non-object inputs before hooks and dispatch and sends the provider a paired
    /// error. Retrying an identical generation as a transport failure loses both.
    pub(crate) fn model_input(input: serde_json::Value) -> serde_json::Value {
        match input {
            serde_json::Value::String(raw) => parse_tool_arguments(&raw).unwrap_or_default(),
            value => value,
        }
    }

    /// Build a call from raw argument text, repairing common model formatting mistakes.
    pub fn parse(
        id: impl Into<String>,
        name: impl Into<String>,
        raw_arguments: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            id: id.into(),
            name: name.into(),
            arguments: parse_tool_arguments(raw_arguments)?,
        })
    }
}

/// Parse tool-call arguments defensively.
///
/// Diffusion models characteristically emit malformed JSON, and even autoregressive models wrap
/// arguments in prose or code fences. This accepts a bare object, a fenced block, JSON embedded in
/// prose, and trailing commas before a closing brace/bracket. It never invents missing fields.
pub fn parse_tool_arguments(raw: &str) -> Result<serde_json::Value, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(serde_json::json!({}));
    }
    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|rest| rest.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);
    if let Ok(value) = serde_json::from_str(unfenced) {
        return Ok(value);
    }
    let start = unfenced
        .find(['{', '['])
        .ok_or_else(|| "no JSON object in tool arguments".to_string())?;
    let end = unfenced
        .rfind(['}', ']'])
        .ok_or_else(|| "unterminated JSON in tool arguments".to_string())?;
    if end <= start {
        return Err("empty JSON span in tool arguments".into());
    }
    let candidate = &unfenced[start..=end];
    if let Ok(value) = serde_json::from_str(candidate) {
        return Ok(value);
    }
    let repaired = repair_trailing_commas(candidate);
    serde_json::from_str(&repaired).map_err(|e| format!("invalid tool arguments: {e}"))
}

/// Remove commas that directly precede a closing brace or bracket, ignoring string contents.
fn repair_trailing_commas(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut in_string = false;
    let mut escaped = false;
    for (index, ch) in chars.iter().enumerate() {
        if in_string {
            out.push(*ch);
            if escaped {
                escaped = false;
            } else if *ch == '\\' {
                escaped = true;
            } else if *ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                out.push(*ch);
            }
            ',' => {
                let next = chars[index + 1..].iter().find(|c| !c.is_whitespace());
                if !matches!(next, Some(&'}') | Some(&']')) {
                    out.push(',');
                }
            }
            _ => out.push(*ch),
        }
    }
    out
}

/// Runs a tool. Implementations own the sandbox and must not trust arguments.
pub trait ToolExecutor {
    /// Deliver the last observation only to the next model request. On a new
    /// user task any pending image and permission to act on it must be cleared.
    fn begin_turn(
        &mut self,
        _new_task: bool,
        _cancel: Option<&crate::agent_loop::CancelToken>,
    ) -> Option<crate::transcript::ToolImage> {
        None
    }

    /// For line edits, confirm complete read_file results in the request
    /// the model has just answered. Each entry is (call id, delivered text).
    fn delivered_reads(&mut self, _reads: &[(&str, &str)]) {}

    /// Release task-local resources even when a run is interrupted or hits a limit.
    fn end_task(&mut self) {}

    fn execute(&mut self, call: &ToolCall) -> Result<String, String>;
}

impl<T: ToolExecutor + ?Sized> ToolExecutor for Box<T> {
    fn begin_turn(
        &mut self,
        new_task: bool,
        cancel: Option<&crate::agent_loop::CancelToken>,
    ) -> Option<crate::transcript::ToolImage> {
        (**self).begin_turn(new_task, cancel)
    }

    fn delivered_reads(&mut self, reads: &[(&str, &str)]) {
        (**self).delivered_reads(reads);
    }

    fn end_task(&mut self) {
        (**self).end_task();
    }

    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        (**self).execute(call)
    }
}

/// Dispatches each call to the executor registered for its tool name, so independent tool
/// families (shell, workspace files, MCP-style bridges) compose behind one [`ToolExecutor`].
#[derive(Default)]
pub struct ToolRouter<'a> {
    routes: BTreeMap<String, usize>,
    executors: Vec<Box<dyn ToolExecutor + 'a>>,
}

impl<'a> ToolRouter<'a> {
    pub fn new() -> Self {
        Self {
            routes: BTreeMap::new(),
            executors: Vec::new(),
        }
    }

    /// Route every name in `names` to `executor`. A later route for the same name wins.
    pub fn route<I, S>(mut self, names: I, executor: impl ToolExecutor + 'a) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let index = self.executors.len();
        self.executors.push(Box::new(executor));
        for name in names {
            self.routes.insert(name.into(), index);
        }
        self
    }

    pub fn handles(&self, name: &str) -> bool {
        self.routes.contains_key(name)
    }
}

impl ToolExecutor for ToolRouter<'_> {
    fn begin_turn(
        &mut self,
        new_task: bool,
        cancel: Option<&crate::agent_loop::CancelToken>,
    ) -> Option<crate::transcript::ToolImage> {
        let mut latest = None;
        for executor in &mut self.executors {
            if let Some(image) = executor.begin_turn(new_task, cancel) {
                latest = Some(image);
            }
        }
        latest
    }

    fn delivered_reads(&mut self, reads: &[(&str, &str)]) {
        if let Some(&index) = self.routes.get("read_file") {
            self.executors[index].delivered_reads(reads);
        }
    }

    fn end_task(&mut self) {
        for executor in &mut self.executors {
            executor.end_task();
        }
    }

    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        let index = *self
            .routes
            .get(&call.name)
            .ok_or_else(|| format!("no executor is registered for tool `{}`", call.name))?;
        self.executors[index].execute(call)
    }
}

/// Human or policy gate for `Permission::Ask` tools.
pub trait Approver {
    fn approve(&mut self, call: &ToolCall, permission: Permission) -> ApprovalDecision;
}

impl<T: Approver + ?Sized> Approver for Box<T> {
    fn approve(&mut self, call: &ToolCall, permission: Permission) -> ApprovalDecision {
        (**self).approve(call, permission)
    }
}

/// Safe default: approve `Allow`, reject `Ask`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DenyAsk;

impl Approver for DenyAsk {
    fn approve(&mut self, _call: &ToolCall, permission: Permission) -> ApprovalDecision {
        match permission {
            Permission::Allow => ApprovalDecision::Approved,
            Permission::Ask | Permission::Deny => ApprovalDecision::Rejected,
        }
    }
}

/// Approve everything. For tests and fully trusted sandboxes only.
#[derive(Clone, Copy, Debug, Default)]
pub struct AutoApprove;

impl Approver for AutoApprove {
    fn approve(&mut self, _call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        ApprovalDecision::Approved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> ToolRegistry {
        let mut registry = ToolRegistry::new();
        registry.register(
            ToolSpec::new(
                "read_file",
                "Read a file",
                serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            )
            .with_permission(Permission::Allow),
        );
        registry.register(
            ToolSpec::new("write_file", "Write a file", serde_json::json!({}))
                .with_permission(Permission::Ask)
                .with_read_only(false),
        );
        registry
    }

    #[test]
    fn unknown_tools_are_denied() {
        assert_eq!(registry().decide("nope"), Permission::Deny);
        assert_eq!(registry().decide("read_file"), Permission::Allow);
    }

    #[test]
    fn redaction_survives_filtering_and_preserves_dispatch_and_call_ids() {
        let mut registry = registry();
        registry.redact_argument("write_file", "content");
        let call = ToolCall {
            id: "abc".into(),
            name: "write_file".into(),
            arguments: serde_json::json!({"path":"page","content":"original"}),
        };
        let hidden = registry.filtered(|s| s.read_only);
        assert_eq!(hidden.decide(&call.name), Permission::Deny);
        let record = hidden.history_call(&call);
        assert_eq!(record, registry.history_call(&call));
        assert_eq!(record.id, call.id);
        assert_eq!(record.arguments["path"], "page");
        assert_eq!(record.arguments["content"], REDACTED_ARGUMENT);
        assert_eq!(call.arguments["content"], "original");
    }

    #[test]
    fn filters_and_renders_schemas() {
        let read_only = registry().filtered(|spec| spec.read_only);
        assert_eq!(read_only.len(), 1);
        assert!(read_only.get("read_file").is_some());
        let prompt = registry().schema_prompt();
        assert!(prompt.contains("read_file"));
        assert!(prompt.contains("arguments:"));
        assert!(registry().schema_tokens() > 0);
    }

    #[test]
    fn deny_ask_approves_only_allow() {
        let call = ToolCall {
            id: "1".into(),
            name: "x".into(),
            arguments: serde_json::json!({}),
        };
        assert_eq!(
            DenyAsk.approve(&call, Permission::Allow),
            ApprovalDecision::Approved
        );
        assert_eq!(
            DenyAsk.approve(&call, Permission::Ask),
            ApprovalDecision::Rejected
        );
        assert_eq!(
            AutoApprove.approve(&call, Permission::Ask),
            ApprovalDecision::Approved
        );
    }

    #[test]
    fn parses_plain_fenced_and_empty_arguments() {
        assert_eq!(
            parse_tool_arguments(r#"{"path":"a.rs"}"#).unwrap(),
            serde_json::json!({"path": "a.rs"})
        );
        assert_eq!(
            parse_tool_arguments("```json\n{\"n\": 1}\n```").unwrap(),
            serde_json::json!({"n": 1})
        );
        assert_eq!(parse_tool_arguments("   ").unwrap(), serde_json::json!({}));
    }

    #[test]
    fn extracts_json_from_prose() {
        let raw = "Sure, here is the call: {\"path\": \"a.rs\"} - hope that helps";
        assert_eq!(
            parse_tool_arguments(raw).unwrap(),
            serde_json::json!({"path": "a.rs"})
        );
    }

    #[test]
    fn repairs_trailing_commas_without_touching_strings() {
        let raw = r#"{"a": 1, "b": [1, 2,], "c": "x,}"}"#;
        let value = parse_tool_arguments(raw).unwrap();
        assert_eq!(value, serde_json::json!({"a": 1, "b": [1, 2], "c": "x,}"}));
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_tool_arguments("no json here").is_err());
    }

    #[test]
    fn validates_required_and_typed_arguments() {
        let spec = ToolSpec::new(
            "edit",
            "Edit",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "all": {"type": "boolean"}
                },
                "required": ["path"]
            }),
        );
        assert!(
            spec.validate_arguments(&serde_json::json!({"path": "a"}))
                .is_ok()
        );
        assert!(
            spec.validate_arguments(&serde_json::json!({"path": "a", "limit": "10"}))
                .is_ok()
        );
        let err = spec
            .validate_arguments(&serde_json::json!({"limit": 1}))
            .unwrap_err();
        assert!(err.contains("missing required argument(s): path"));
        let err = spec
            .validate_arguments(&serde_json::json!({"path": 3}))
            .unwrap_err();
        assert!(err.contains("`path` must be string, got number"));
        let err = spec
            .validate_arguments(&serde_json::json!(["a"]))
            .unwrap_err();
        assert!(err.contains("expects a JSON object"));
        // Schemaless tools accept anything.
        let open = ToolSpec::new("x", "x", serde_json::json!({}));
        assert!(open.validate_arguments(&serde_json::json!(42)).is_ok());
    }

    struct Echo(&'static str);

    impl ToolExecutor for Echo {
        fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
            Ok(format!("{}:{}", self.0, call.name))
        }
    }

    #[test]
    fn router_dispatches_by_name() {
        let mut router = ToolRouter::new()
            .route(["a", "b"], Echo("first"))
            .route(["c"], Echo("second"));
        let call = |name: &str| ToolCall {
            id: "1".into(),
            name: name.into(),
            arguments: serde_json::json!({}),
        };
        assert_eq!(router.execute(&call("b")).unwrap(), "first:b");
        assert_eq!(router.execute(&call("c")).unwrap(), "second:c");
        assert!(
            router
                .execute(&call("zzz"))
                .unwrap_err()
                .contains("no executor")
        );
        assert!(router.handles("a") && !router.handles("zzz"));
    }

    #[test]
    fn tool_call_parse_builds_arguments() {
        let call = ToolCall::parse("c1", "read_file", r#"{"path": "a.rs"}"#).unwrap();
        assert_eq!(call.arguments["path"], "a.rs");
    }
}
