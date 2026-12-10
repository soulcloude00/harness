//! Recover tool calls a model wrote as text instead of using the native tool-call channel.
//!
//! Some models (and some serving stacks for them) occasionally emit their tool call inside the
//! message text. Treating that as the final answer ends the run (a harness leaderboard saw 201
//! of 600 attempts lost this way in another harness), so the loop parses a few well-known
//! formats, but only for tools the agent actually has, and only when the markup is
//! unambiguous: a call merely discussed in prose is never executed.

use serde_json::{Map, Value};

use crate::tools::ToolCall;

/// Calls found in `text`, plus the text with the call markup removed.
pub fn extract(text: &str, known: &[&str]) -> Option<(Vec<ToolCall>, String)> {
    let mut calls = Vec::new();
    let mut rest = text.to_string();
    for (open, close) in [
        ("<tool_call>", "</tool_call>"),
        ("<function_call>", "</function_call>"),
    ] {
        while let Some(start) = rest.find(open) {
            let Some(len) = rest[start..].find(close) else {
                break;
            };
            let inner = rest[start + open.len()..start + len].trim().to_string();
            rest.replace_range(start..start + len + close.len(), "");
            if let Some(call) = json_call(&inner, known, calls.len()) {
                calls.push(call);
            }
        }
    }
    while let Some(start) = rest.find("<function=") {
        let end = rest[start..]
            .find("</function>")
            .map(|i| start + i + "</function>".len())
            .unwrap_or(rest.len());
        let block = rest[start..end].to_string();
        rest.replace_range(start..end, "");
        if let Some(call) = xml_call(&block, known, calls.len()) {
            calls.push(call);
        }
    }
    // A reply that is nothing but one JSON call (optionally fenced).
    if calls.is_empty() {
        let bare = rest
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        if bare.starts_with('{')
            && let Some(call) = json_call(bare, known, 0)
        {
            calls.push(call);
            rest.clear();
        }
    }
    (!calls.is_empty()).then(|| (calls, rest.trim().to_string()))
}

fn json_call(text: &str, known: &[&str], index: usize) -> Option<ToolCall> {
    let value: Value = serde_json::from_str(text).ok()?;
    let name = value
        .get("name")
        .or_else(|| value.pointer("/function/name"))
        .and_then(Value::as_str)?;
    if !known.contains(&name) {
        return None;
    }
    let arguments = value
        .get("arguments")
        .or_else(|| value.get("parameters"))
        .or_else(|| value.pointer("/function/arguments"))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    // Arguments sometimes arrive as a JSON string.
    let arguments = match arguments {
        Value::String(raw) => serde_json::from_str(&raw).unwrap_or(Value::String(raw)),
        other => other,
    };
    arguments.is_object().then(|| ToolCall {
        id: format!("text_call_{index}"),
        name: name.to_string(),
        arguments,
    })
}

/// `<function=bash><parameter=command>ls</parameter></function>`
fn xml_call(block: &str, known: &[&str], index: usize) -> Option<ToolCall> {
    let head = block.strip_prefix("<function=")?;
    let name_end = head.find('>')?;
    let name = head[..name_end].trim();
    if !known.contains(&name) {
        return None;
    }
    let mut body = &head[name_end + 1..];
    let mut arguments = Map::new();
    while let Some(start) = body.find("<parameter=") {
        let after = &body[start + "<parameter=".len()..];
        let key_end = after.find('>')?;
        let key = after[..key_end].trim().to_string();
        let value_start = &after[key_end + 1..];
        let value_end = value_start
            .find("</parameter>")
            .unwrap_or(value_start.len());
        let raw = value_start[..value_end].trim_matches('\n');
        // Numbers and booleans keep their type; everything else is a string.
        let value = match serde_json::from_str::<Value>(raw) {
            Ok(v @ (Value::Number(_) | Value::Bool(_))) => v,
            _ => Value::String(raw.to_string()),
        };
        arguments.insert(key, value);
        body = &value_start[(value_end + "</parameter>".len()).min(value_start.len())..];
    }
    Some(ToolCall {
        id: format!("text_call_{index}"),
        name: name.to_string(),
        arguments: Value::Object(arguments),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const KNOWN: &[&str] = &["bash", "read_file"];

    #[test]
    fn recovers_hermes_style_calls() {
        let text = "Let me look.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n</tool_call>";
        let (calls, rest) = extract(text, KNOWN).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments["command"], "ls -la");
        assert_eq!(rest, "Let me look.");
    }

    #[test]
    fn recovers_xml_style_calls_with_typed_values() {
        let text = "<function=bash>\n<parameter=command>\npytest -q\n</parameter>\n<parameter=timeout_s>600</parameter>\n</function>";
        let (calls, _) = extract(text, KNOWN).unwrap();
        assert_eq!(calls[0].arguments["command"], "pytest -q");
        assert_eq!(calls[0].arguments["timeout_s"], 600);
    }

    #[test]
    fn recovers_a_bare_json_reply_and_string_arguments() {
        let text =
            "```json\n{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}\n```";
        let (calls, rest) = extract(text, KNOWN).unwrap();
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert!(rest.is_empty());
    }

    #[test]
    fn leaves_prose_and_unknown_tools_alone() {
        assert!(extract("Done. The fix is in a.rs.", KNOWN).is_none());
        // Discussing a call in prose (not the whole reply) is not a call.
        assert!(
            extract(
                "You could run {\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}} later.",
                KNOWN
            )
            .is_none()
        );
        assert!(
            extract(
                "<tool_call>{\"name\":\"rm_everything\",\"arguments\":{}}</tool_call>",
                KNOWN
            )
            .is_none()
        );
    }
}
