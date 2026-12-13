//! OpenAI Responses API adapter, used for ChatGPT plan usage (Sign in with ChatGPT).
//!
//! Plan usage accepts only streaming, stateless requests (`stream: true`, `store: false`), with
//! system text in `instructions`, and rejects sampling and output-length parameters
//! (<https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations>). A
//! request succeeds only once `response.completed` arrives.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::agent_loop::{ModelClient, ModelReply, ModelRequest, StreamEvent};
use crate::cost::Usage;
use crate::provider::{HttpTransport, StreamAccumulator, sse_data};
use crate::transcript::TranscriptItem;

/// Where the bearer token comes from (refreshing as needed).
pub type TokenFn = Box<dyn FnMut() -> Result<String, String> + Send>;

pub struct ResponsesClient<T> {
    pub base_url: String,
    pub model: String,
    token: TokenFn,
    transport: T,
}

impl<T: HttpTransport> ResponsesClient<T> {
    pub fn new(base_url: &str, model: &str, token: TokenFn, transport: T) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            token,
            transport,
        }
    }

    fn stream(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let token = (self.token)()?;
        let headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Authorization".to_string(), format!("Bearer {token}")),
        ];
        let url = format!("{}/responses", self.base_url);
        let body = build_request(&self.model, request).to_string();
        let mut state = StreamState::default();
        let mut accumulator = StreamAccumulator::default();
        let mut failure: Option<String> = None;
        let result = self
            .transport
            .post_json_stream(&url, &headers, &body, &mut |line| {
                let Some(data) = sse_data(line) else {
                    return Ok(());
                };
                match state.parse(data) {
                    Ok(events) => {
                        for event in events {
                            on_event(&event);
                            accumulator.apply(&event);
                        }
                        Ok(())
                    }
                    Err(error) => {
                        failure = Some(error.clone());
                        Err(error)
                    }
                }
            });
        if let Some(error) = failure {
            return Err(error);
        }
        result.map_err(|error| explain_error(&error))?;
        if !state.completed {
            return Err("the response stream ended before response.completed".into());
        }
        accumulator.finish()
    }
}

impl<T: HttpTransport> ModelClient for ResponsesClient<T> {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        // Plan usage only streams; a non-streaming caller still gets the assembled reply.
        self.stream(request, &mut |_| {})
    }

    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        self.stream(request, on_event)
    }
}

/// The request body: stateless, streaming, system text in `instructions`.
pub fn build_request(model: &str, request: &ModelRequest) -> Value {
    let mut input = Vec::new();
    let user =
        |text: &str| json!({"role": "user", "content": [{"type": "input_text", "text": text}]});
    for item in &request.transcript.items {
        match item {
            TranscriptItem::User { text } => input.push(user(text)),
            TranscriptItem::Assistant {
                text, tool_calls, ..
            } => {
                if !text.is_empty() {
                    input.push(json!({
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }));
                }
                for call in tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments.to_string(),
                    }));
                }
            }
            TranscriptItem::ToolResult {
                call_id, output, ..
            } => input.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            })),
            TranscriptItem::PolicyRejection { tool, reason } => {
                input.push(user(&format!(
                    "Tool `{tool}` was rejected by policy: {reason}"
                )));
            }
            TranscriptItem::Summary { text, .. } => {
                input.push(user(&format!("Summary of earlier work:\n{text}")));
            }
        }
    }
    if let Some(image) = &request.transcript.image {
        input.push(json!({"role":"user","content":[
            {"type":"input_image","image_url":image.data_url()},
            {"type":"input_text","text":image.caption}
        ]}));
    }
    if !request.task.trim().is_empty() {
        input.push(user(&request.task));
    }
    let mut body = json!({
        "model": model,
        "instructions": request.system,
        "input": input,
        "store": false,
        "stream": true,
    });
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|spec| {
                let mut tool = json!({
                    "type": "function",
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.schema,
                });
                // Responses can normalize all properties to required. Some
                // tools use mutually exclusive fields (e.g. click vs type).
                let required = spec.schema["required"].as_array();
                if spec.schema["properties"].as_object().is_some_and(|fields| {
                    fields
                        .keys()
                        .any(|key| !required.is_some_and(|keys| keys.iter().any(|k| k == key)))
                }) {
                    tool["strict"] = Value::Bool(false);
                }
                tool
            })
            .collect();
        body["tools"] = Value::Array(tools);
        body["tool_choice"] = json!("auto");
    }
    if let Some(effort) = &request.generation.sampling.reasoning_effort {
        body["reasoning"] = json!({ "effort": effort });
    }
    body
}

/// Turns Responses stream events into [`StreamEvent`]s.
#[derive(Default)]
pub struct StreamState {
    /// Output item id → tool-call index.
    calls: HashMap<String, usize>,
    /// Calls whose arguments arrived as deltas (so `output_item.done` must not repeat them).
    streamed: HashMap<usize, bool>,
    pub completed: bool,
}

impl StreamState {
    pub fn parse(&mut self, data: &str) -> Result<Vec<StreamEvent>, String> {
        if data == "[DONE]" {
            return Ok(Vec::new());
        }
        let event: Value =
            serde_json::from_str(data).map_err(|e| format!("invalid stream event: {e}"))?;
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        let mut out = Vec::new();
        match kind {
            "response.output_text.delta" => {
                if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                    out.push(StreamEvent::TextDelta(delta.to_string()));
                }
            }
            "response.output_item.added" => {
                let item = &event["item"];
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    let index = self.calls.len();
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        self.calls.insert(id.to_string(), index);
                    }
                    out.push(StreamEvent::ToolCallDelta {
                        index,
                        id: item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(String::from),
                        name: item.get("name").and_then(Value::as_str).map(String::from),
                        arguments: String::new(),
                    });
                }
            }
            "response.function_call_arguments.delta" => {
                let item = event.get("item_id").and_then(Value::as_str).unwrap_or("");
                if let (Some(&index), Some(delta)) = (
                    self.calls.get(item),
                    event.get("delta").and_then(Value::as_str),
                ) {
                    self.streamed.insert(index, true);
                    out.push(StreamEvent::ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments: delta.to_string(),
                    });
                }
            }
            "response.output_item.done" => {
                let item = &event["item"];
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    let id = item.get("id").and_then(Value::as_str).unwrap_or("");
                    let index = match self.calls.get(id) {
                        Some(&index) => index,
                        None => {
                            let index = self.calls.len();
                            self.calls.insert(id.to_string(), index);
                            index
                        }
                    };
                    if !self.streamed.get(&index).copied().unwrap_or(false) {
                        out.push(StreamEvent::ToolCallDelta {
                            index,
                            id: item
                                .get("call_id")
                                .and_then(Value::as_str)
                                .map(String::from),
                            name: item.get("name").and_then(Value::as_str).map(String::from),
                            arguments: item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                        });
                    }
                }
            }
            "response.completed" | "response.incomplete" => {
                self.completed = true;
                if let Some(usage) = event.pointer("/response/usage") {
                    out.push(StreamEvent::Usage(parse_usage(usage)));
                }
                out.push(StreamEvent::Done);
            }
            "response.failed" | "error" => {
                let error = event
                    .pointer("/response/error")
                    .or_else(|| event.get("error"))
                    .unwrap_or(&event);
                let code = error.get("code").and_then(Value::as_str).unwrap_or("error");
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("the response failed");
                return Err(explain_error(&format!("{code}: {message}")));
            }
            _ => {}
        }
        Ok(out)
    }
}

/// Responses usage counts cached tokens inside `input_tokens`; split them out.
pub fn parse_usage(usage: &Value) -> Usage {
    let input = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = usage
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(input);
    Usage {
        input_tokens: input - cached,
        cache_read_tokens: cached,
        cache_write_tokens: 0,
        output_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

/// Add a plain-language hint to ChatGPT plan-usage errors. These never fall back to another
/// billing path, so the user needs to know what to do.
pub fn explain_error(error: &str) -> String {
    let hint = if error.contains("subscription_sharing_usage_limit_exceeded") {
        "ChatGPT plan usage limit reached (Plus shares a 5-hour limit across apps; see \
         chatgpt.com/settings/usage)"
    } else if error.contains("subscription_sharing_user_not_eligible") {
        "this ChatGPT account's plan is not eligible (Plus or Pro required)"
    } else if error.contains("subscription_sharing_usage_unavailable")
        || error.contains("subscription_sharing_user_unavailable")
    {
        "ChatGPT plan usage is temporarily unavailable; retry shortly"
    } else if error.contains("subscription_sharing_unsupported_capability") {
        "this request uses something ChatGPT plan usage does not support"
    } else if error.contains("chatpass_v2_scope_not_authorized")
        || error.contains("subscription_sharing_invalid_user")
    {
        "plan usage is not authorized for this sign-in; run /login again"
    } else {
        return error.to_string();
    };
    format!("{hint} — {error}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{ContextBudget, ContextPlan};
    use crate::generation::GenerationRequest;
    use crate::model_profile::builtin_profiles;
    use crate::tools::{ToolCall, ToolSpec};
    use crate::transcript::Transcript;

    fn request() -> ModelRequest {
        let mut transcript = Transcript::default();
        transcript.push(TranscriptItem::User {
            text: "list files".into(),
        });
        transcript.push(TranscriptItem::Assistant {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "bash".into(),
                arguments: json!({"command": "ls"}),
            }],
            reasoning: String::new(),
        });
        transcript.push(TranscriptItem::ToolResult {
            call_id: "call_1".into(),
            tool: "bash".into(),
            ok: true,
            output: "a.rs".into(),
            truncated: false,
        });
        ModelRequest {
            profile: builtin_profiles().into_iter().next().unwrap(),
            generation: GenerationRequest::autoregressive(),
            system: "be brief".into(),
            task: String::new(),
            transcript,
            tools: vec![ToolSpec::new(
                "bash",
                "Run a command",
                json!({"type": "object"}),
            )],
            context: ContextPlan::assemble(Vec::new(), ContextBudget::new(1_000)),
        }
    }

    #[test]
    fn preserves_optional_action_fields_when_sending_tool_schemas() {
        let mut req = request();
        let schema = json!({
            "type":"object", "additionalProperties":false, "required":["action"],
            "properties":{"action":{"type":"string"},"x":{"type":"integer"},"text":{"type":"string"}}
        });
        req.tools
            .push(ToolSpec::new("computer", "Send input", schema.clone()));
        let tools = &build_request("gpt-x", &req)["tools"];
        assert!(tools[0].get("strict").is_none());
        assert_eq!(tools[1]["strict"], false);
        assert_eq!(tools[1]["parameters"], schema);
    }

    #[test]
    fn builds_a_stateless_streaming_request_without_forbidden_fields() {
        let body = build_request("gpt-x", &request());
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["instructions"], "be brief");
        assert_eq!(body["input"][1]["type"], "function_call");
        assert_eq!(body["input"][1]["arguments"], "{\"command\":\"ls\"}");
        assert_eq!(body["input"][2]["type"], "function_call_output");
        assert_eq!(body["input"][2]["call_id"], "call_1");
        assert_eq!(body["tools"][0]["name"], "bash");
        for forbidden in [
            "max_output_tokens",
            "temperature",
            "top_p",
            "previous_response_id",
            "user",
        ] {
            assert!(body.get(forbidden).is_none(), "{forbidden} must be omitted");
        }
    }

    #[test]
    fn parses_text_tool_calls_and_usage_from_the_stream() {
        let mut state = StreamState::default();
        let mut acc = StreamAccumulator::default();
        for line in [
            r#"{"type":"response.output_text.delta","delta":"Hi "}"#,
            r#"{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"bash"}}"#,
            r#"{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"command\":"}"#,
            r#"{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"\"ls\"}"}"#,
            r#"{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"bash","arguments":"{\"command\":\"ls\"}"}}"#,
            r#"{"type":"response.completed","response":{"usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":800},"output_tokens":20}}}"#,
        ] {
            for event in state.parse(line).unwrap() {
                acc.apply(&event);
            }
        }
        assert!(state.completed);
        let reply = acc.finish().unwrap();
        assert_eq!(reply.text, "Hi ");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].id, "call_9");
        assert_eq!(reply.tool_calls[0].arguments["command"], "ls");
        assert_eq!(reply.usage.input_tokens, 200);
        assert_eq!(reply.usage.cache_read_tokens, 800);
    }

    #[test]
    fn plan_usage_errors_explain_themselves() {
        let mut state = StreamState::default();
        let error = state
            .parse(r#"{"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"limit"}}}"#)
            .unwrap_err();
        assert!(error.contains("usage limit reached"), "{error}");
    }
}
