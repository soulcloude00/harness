//! Native Anthropic Messages API adapter.
//!
//! Distinct from the OpenAI-compatible adapter: Anthropic uses `x-api-key` +
//! `anthropic-version` headers, a top-level `system` field, content blocks (`text`, `tool_use`,
//! `tool_result`), and disjoint usage buckets that map directly onto [`Usage`].
//!
//! The client also implements [`TokenCounter`] through `/v1/messages/count_tokens`, which is the
//! exact token count for the deployed tokenizer without shipping vendor tokenizer files.

use serde_json::{Value, json};

use crate::agent_loop::{ModelClient, ModelReply, ModelRequest, StreamEvent};
use crate::cost::Usage;
use crate::provider::{HttpTransport, StreamAccumulator, sse_data};
use crate::tokenizer::TokenCounter;
use crate::tools::{ToolCall, ToolSpec};
use crate::transcript::TranscriptItem;

/// Endpoint configuration for the Anthropic Messages API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnthropicConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub version: String,
}

impl AnthropicConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: "https://api.anthropic.com".into(),
            model: model.into(),
            api_key: None,
            api_key_env: Some("ANTHROPIC_API_KEY".into()),
            version: "2023-06-01".into(),
        }
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn with_api_key_env(mut self, name: impl Into<String>) -> Self {
        self.api_key_env = Some(name.into());
        self
    }

    pub fn resolve_api_key(&self) -> Option<String> {
        self.api_key.clone().or_else(|| {
            self.api_key_env
                .as_ref()
                .and_then(|name| std::env::var(name).ok())
        })
    }

    pub fn messages_url(&self) -> String {
        format!("{}/v1/messages", self.base_url.trim_end_matches('/'))
    }

    pub fn count_tokens_url(&self) -> String {
        format!(
            "{}/v1/messages/count_tokens",
            self.base_url.trim_end_matches('/')
        )
    }
}

/// Anthropic Messages client over a pluggable transport.
pub struct AnthropicClient<T: HttpTransport> {
    pub config: AnthropicConfig,
    pub transport: T,
}

impl<T: HttpTransport> AnthropicClient<T> {
    pub fn new(config: AnthropicConfig, transport: T) -> Self {
        Self { config, transport }
    }

    /// Build the Messages request body. Pure and fixture-testable.
    pub fn build_request(&self, request: &ModelRequest) -> Value {
        let mut messages = build_messages(request);
        mark_cache_breakpoints(&mut messages);
        let mut body = json!({
            "model": self.config.model,
            "max_tokens": request.generation.stop.max_tokens,
            "messages": messages,
        });
        // Anthropic caches only what is marked. A breakpoint on the system prompt caches tools
        // plus system (tools precede system in the prefix); the message breakpoints follow the
        // conversation so each turn reads the previous turn's prefix from cache.
        if !request.system.is_empty() {
            body["system"] = json!([{
                "type": "text",
                "text": request.system,
                "cache_control": {"type": "ephemeral"},
            }]);
        }
        if request.profile.fixed_temperature.is_none()
            && let Some(temperature) = request.generation.sampling.temperature
        {
            body["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.generation.sampling.top_p {
            body["top_p"] = json!(top_p);
        }
        if let Some(effort) = &request.generation.sampling.reasoning_effort {
            body["output_config"] = json!({ "effort": effort });
        }
        let tools = anthropic_tools(&request.tools);
        if request.generation.tool_protocol == crate::generation::ToolProtocol::NativeJson
            && request
                .profile
                .has(crate::model_profile::ModelFeature::FunctionCalling)
            && !tools.is_empty()
        {
            body["tools"] = Value::Array(tools);
        }
        body
    }

    /// Parse a Messages response into a [`ModelReply`].
    pub fn parse_response(&self, body: &str) -> Result<ModelReply, String> {
        let value: Value =
            serde_json::from_str(body).map_err(|e| format!("invalid JSON response: {e}"))?;
        if value.get("error").is_some() {
            let message = value
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("unknown Anthropic error");
            return Err(format!("provider error: {message}"));
        }
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        if let Some(blocks) = value.get("content").and_then(Value::as_array) {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(chunk) = block.get("text").and_then(Value::as_str) {
                            text.push_str(chunk);
                        }
                    }
                    Some("tool_use") => {
                        let id = block.get("id").and_then(Value::as_str).unwrap_or("call");
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| "tool_use block missing name".to_string())?;
                        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        let arguments = ToolCall::model_input(input);
                        tool_calls.push(ToolCall {
                            id: id.to_string(),
                            name: name.to_string(),
                            arguments,
                        });
                    }
                    _ => {}
                }
            }
        }
        Ok(ModelReply {
            text,
            tool_calls,
            usage: parse_usage(value.get("usage")),
            trace: None,
            reasoning: String::new(),
        })
    }

    /// Streaming body: the Messages API takes a top-level `stream` flag.
    pub fn build_streaming_request(&self, request: &ModelRequest) -> Value {
        let mut body = self.build_request(request);
        body["stream"] = json!(true);
        body
    }

    /// Stream one completion, forwarding deltas and returning the assembled reply.
    pub fn stream(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let headers = self.headers()?;
        let url = self.config.messages_url();
        let body = self.build_streaming_request(request).to_string();
        let mut state = AnthropicStreamState::default();
        let mut accumulator = StreamAccumulator::default();
        let mut parse_error: Option<String> = None;
        let result = self
            .transport
            .post_json_stream(&url, &headers, &body, &mut |line| {
                let Some(data) = sse_data(line) else {
                    return Ok(());
                };
                match state.parse_event(data) {
                    Ok(events) => {
                        for event in events {
                            on_event(&event);
                            accumulator.apply(&event);
                        }
                        Ok(())
                    }
                    Err(error) => {
                        parse_error = Some(error);
                        Err("invalid Anthropic stream".to_string())
                    }
                }
            });
        if let Some(error) = parse_error {
            return Err(error);
        }
        result?;
        accumulator.finish()
    }

    fn headers(&self) -> Result<Vec<(String, String)>, String> {
        let api_key = self.config.resolve_api_key().ok_or_else(|| {
            format!(
                "missing API key: set {} or configure api_key",
                self.config
                    .api_key_env
                    .as_deref()
                    .unwrap_or("the provider key")
            )
        })?;
        Ok(vec![
            ("content-type".to_string(), "application/json".to_string()),
            ("x-api-key".to_string(), api_key),
            ("anthropic-version".to_string(), self.config.version.clone()),
        ])
    }
}

impl<T: HttpTransport> AnthropicClient<T> {
    fn complete_inner(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        let headers = self.headers()?;
        let body = self.build_request(request).to_string();
        let raw = self
            .transport
            .post_json(&self.config.messages_url(), &headers, &body)?;
        self.parse_response(&raw)
    }

    fn complete_streaming_inner(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        self.stream(request, on_event)
    }
}

impl<T: HttpTransport> ModelClient for AnthropicClient<T> {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        let result = self.complete_inner(request);
        match crate::provider::effort_fallback(request, &result) {
            Some(plain) => self.complete_inner(&plain),
            None => result,
        }
    }

    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let result = self.complete_streaming_inner(request, on_event);
        match crate::provider::effort_fallback(request, &result) {
            Some(plain) => self.complete_streaming_inner(&plain, on_event),
            None => result,
        }
    }
}

impl<T: HttpTransport> TokenCounter for AnthropicClient<T> {
    fn name(&self) -> &'static str {
        "anthropic-count-tokens"
    }

    fn is_exact(&self) -> bool {
        true
    }

    fn count(&mut self, text: &str) -> Result<usize, String> {
        let headers = self.headers()?;
        let body = json!({
            "model": self.config.model,
            "messages": [{"role": "user", "content": text}],
        })
        .to_string();
        let raw = self
            .transport
            .post_json(&self.config.count_tokens_url(), &headers, &body)?;
        let value: Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid count_tokens JSON: {e}"))?;
        value
            .get("input_tokens")
            .and_then(Value::as_u64)
            .map(|count| count as usize)
            .ok_or_else(|| "count_tokens response missing input_tokens".to_string())
    }
}

/// Map the typed transcript to Anthropic messages.
pub fn build_messages(request: &ModelRequest) -> Vec<Value> {
    let mut messages = Vec::new();
    for item in &request.transcript.items {
        match item {
            TranscriptItem::User { text } => {
                messages.push(json!({"role": "user", "content": text}));
            }
            TranscriptItem::Assistant {
                text, tool_calls, ..
            } => {
                let mut blocks = Vec::new();
                if !text.is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
                for call in tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id.clone(),
                        "name": call.name.clone(),
                        "input": call.arguments.clone(),
                    }));
                }
                if !blocks.is_empty() {
                    messages.push(json!({"role": "assistant", "content": blocks}));
                }
            }
            TranscriptItem::ToolResult {
                call_id,
                ok,
                output,
                ..
            } => {
                let mut block = json!({
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": output,
                });
                if !ok {
                    block["is_error"] = json!(true);
                }
                messages.push(json!({"role": "user", "content": [block]}));
            }
            TranscriptItem::PolicyRejection { tool, reason } => {
                messages.push(json!({
                    "role": "user",
                    "content": format!("Tool `{tool}` was rejected by policy: {reason}"),
                }));
            }
            TranscriptItem::Summary { text, .. } => {
                messages.push(json!({
                    "role": "user",
                    "content": format!("Summary of earlier work:\n{text}"),
                }));
            }
        }
    }
    if let Some(image) = &request.transcript.image {
        messages.push(json!({"role":"user", "content":[
            {"type":"image","source":{"type":"base64","media_type":image.media_type,"data":image.base64.as_ref()}},
            {"type":"text","text":image.caption}
        ]}));
    }
    if !request.task.trim().is_empty() {
        messages.push(json!({"role": "user", "content": request.task}));
    }
    merge_same_role(messages)
}

/// Put a cache breakpoint on the last block of the newest message and of the newest user
/// message before it. With the system breakpoint that is 3 of the 4 Anthropic allows; the
/// older one keeps the previous turn's prefix readable even if a turn appends many blocks
/// (each breakpoint looks back at most 20 blocks).
fn mark_cache_breakpoints(messages: &mut [Value]) {
    let mut marked = 0;
    for message in messages.iter_mut().rev() {
        if marked == 2 {
            break;
        }
        if marked == 1 && message.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let content = message.get_mut("content");
        let Some(content) = content else { continue };
        if let Some(text) = content.as_str() {
            if text.is_empty() {
                continue;
            }
            *content = json!([{"type": "text", "text": text}]);
        }
        let Some(last) = content.as_array_mut().and_then(|blocks| blocks.last_mut()) else {
            continue;
        };
        let empty_text = last.get("type").and_then(Value::as_str) == Some("text")
            && last
                .get("text")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty);
        if empty_text {
            continue;
        }
        last["cache_control"] = json!({"type": "ephemeral"});
        marked += 1;
    }
}

/// Merge adjacent messages with the same role into one message of content blocks. All tool
/// results answering one assistant turn must travel in a single user message (results first),
/// and the Messages API expects user and assistant turns to alternate.
fn merge_same_role(messages: Vec<Value>) -> Vec<Value> {
    fn blocks(content: &Value) -> Vec<Value> {
        match content {
            Value::Array(items) => items.clone(),
            Value::String(text) => vec![json!({"type": "text", "text": text})],
            other => vec![json!({"type": "text", "text": other.to_string()})],
        }
    }
    let mut merged: Vec<Value> = Vec::with_capacity(messages.len());
    for message in messages {
        if let Some(last) = merged.last_mut()
            && last["role"] == message["role"]
        {
            let mut combined = blocks(&last["content"]);
            let incoming = blocks(&message["content"]);
            // tool_result blocks must precede any text in a user message.
            let (results, rest): (Vec<Value>, Vec<Value>) = combined
                .drain(..)
                .chain(incoming)
                .partition(|block| block["type"] == "tool_result");
            last["content"] = Value::Array(results.into_iter().chain(rest).collect());
            continue;
        }
        merged.push(message);
    }
    merged
}

fn anthropic_tools(tools: &[ToolSpec]) -> Vec<Value> {
    tools
        .iter()
        .map(|spec| {
            json!({
                "name": spec.name.clone(),
                "description": spec.description.clone(),
                "input_schema": spec.schema.clone(),
            })
        })
        .collect()
}

/// Reassembles Anthropic Messages stream events. Unlike OpenAI chunks, Anthropic splits usage
/// across `message_start` (input and cache buckets) and `message_delta` (output), so the state
/// merges them.
#[derive(Clone, Debug, Default)]
pub struct AnthropicStreamState {
    usage: Usage,
}

impl AnthropicStreamState {
    pub fn parse_event(&mut self, data: &str) -> Result<Vec<StreamEvent>, String> {
        let value: Value = serde_json::from_str(data)
            .map_err(|e| format!("invalid Anthropic stream JSON: {e}"))?;
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
        let mut events = Vec::new();
        match kind {
            "message_start" => {
                self.usage = parse_usage(value.pointer("/message/usage"));
                events.push(StreamEvent::Usage(self.usage));
            }
            "content_block_start" => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = value.get("content_block");
                if block
                    .and_then(|block| block.get("type"))
                    .and_then(Value::as_str)
                    == Some("tool_use")
                {
                    events.push(StreamEvent::ToolCallDelta {
                        index,
                        id: block
                            .and_then(|block| block.get("id"))
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        name: block
                            .and_then(|block| block.get("name"))
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        arguments: String::new(),
                    });
                }
            }
            "content_block_delta" => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = value.get("delta");
                match delta
                    .and_then(|delta| delta.get("type"))
                    .and_then(Value::as_str)
                {
                    Some("text_delta") => {
                        if let Some(text) = delta
                            .and_then(|delta| delta.get("text"))
                            .and_then(Value::as_str)
                        {
                            events.push(StreamEvent::TextDelta(text.to_string()));
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial) = delta
                            .and_then(|delta| delta.get("partial_json"))
                            .and_then(Value::as_str)
                        {
                            events.push(StreamEvent::ToolCallDelta {
                                index,
                                id: None,
                                name: None,
                                arguments: partial.to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(usage) = value.get("usage") {
                    let delta = parse_usage(Some(usage));
                    if delta.input_tokens > 0 {
                        self.usage.input_tokens = delta.input_tokens;
                    }
                    if delta.cache_read_tokens > 0 {
                        self.usage.cache_read_tokens = delta.cache_read_tokens;
                    }
                    if delta.cache_write_tokens > 0 {
                        self.usage.cache_write_tokens = delta.cache_write_tokens;
                    }
                    if delta.output_tokens > 0 {
                        self.usage.output_tokens = delta.output_tokens;
                    }
                }
                events.push(StreamEvent::Usage(self.usage));
            }
            "message_stop" => events.push(StreamEvent::Done),
            "error" => {
                let message = value
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Anthropic stream error");
                return Err(format!("provider error: {message}"));
            }
            _ => {}
        }
        Ok(events)
    }
}

fn parse_usage(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    Usage {
        input_tokens: usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::context::{ContextBudget, ContextPlan};
    use crate::generation::GenerationRequest;
    use crate::model_profile::{generic_autoregressive, subq_savant_1_4};
    use crate::transcript::Transcript;

    #[derive(Default)]
    struct MockTransport {
        responses: VecDeque<String>,
        requests: Vec<RecordedRequest>,
    }

    struct RecordedRequest {
        url: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    impl HttpTransport for MockTransport {
        fn post_json(
            &mut self,
            url: &str,
            headers: &[(String, String)],
            body: &str,
        ) -> Result<String, String> {
            self.requests.push(RecordedRequest {
                url: url.to_string(),
                headers: headers.to_vec(),
                body: body.to_string(),
            });
            self.responses
                .pop_front()
                .ok_or_else(|| "transport script exhausted".into())
        }
    }

    fn sample_request() -> ModelRequest {
        let mut transcript = Transcript::new();
        transcript.push(TranscriptItem::Assistant {
            text: "reading".into(),
            tool_calls: vec![ToolCall {
                id: "toolu_1".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "a.rs"}),
            }],
            reasoning: String::new(),
        });
        transcript.push(TranscriptItem::ToolResult {
            call_id: "toolu_1".into(),
            tool: "read_file".into(),
            ok: true,
            output: "contents".into(),
            truncated: false,
        });
        let mut generation = GenerationRequest::autoregressive();
        generation.sampling.temperature = Some(0.5);
        generation.tool_protocol = crate::generation::ToolProtocol::NativeJson;
        ModelRequest {
            profile: generic_autoregressive(),
            generation,
            system: "sys".into(),
            task: "do it".into(),
            transcript,
            tools: vec![ToolSpec::new(
                "read_file",
                "Read a file",
                serde_json::json!({"type": "object"}),
            )],
            context: ContextPlan::assemble(Vec::new(), ContextBudget::new(1_000)),
        }
    }

    const RESPONSE: &str = r#"{
      "id": "msg_1",
      "type": "message",
      "role": "assistant",
      "content": [
        {"type": "text", "text": "I will read it."},
        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.rs"}}
      ],
      "model": "claude-test",
      "stop_reason": "tool_use",
      "usage": {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 800,
        "cache_creation_input_tokens": 50
      }
    }"#;

    fn client(transport: MockTransport) -> AnthropicClient<MockTransport> {
        AnthropicClient::new(
            AnthropicConfig::new("claude-test").with_api_key("test-key"),
            transport,
        )
    }

    #[test]
    fn builds_anthropic_messages_request() {
        let client = client(MockTransport::default());
        let body = client.build_request(&sample_request());
        assert_eq!(body["model"], "claude-test");
        assert_eq!(body["system"][0]["text"], "sys");
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        // The newest message carries the moving breakpoint.
        let last = body["messages"].as_array().unwrap().last().unwrap().clone();
        let blocks = last["content"].as_array().unwrap();
        assert_eq!(blocks.last().unwrap()["cache_control"]["type"], "ephemeral");
        let marks = body.to_string().matches("cache_control").count();
        assert!(marks <= 4, "{marks} breakpoints");
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["messages"][0]["role"], "assistant");
        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(body["messages"][0]["content"][1]["type"], "tool_use");
        assert_eq!(body["messages"][0]["content"][1]["name"], "read_file");
        assert_eq!(body["messages"][0]["content"][1]["input"]["path"], "a.rs");
        assert_eq!(body["messages"][1]["content"][0]["type"], "tool_result");
        assert_eq!(body["messages"][1]["content"][0]["tool_use_id"], "toolu_1");
        // The live task joins the tool results in one user turn, after them.
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"][1]["type"], "text");
        assert_eq!(body["messages"][1]["content"][1]["text"], "do it");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
        assert!(body["temperature"].is_number());
    }

    #[test]
    fn omits_temperature_for_fixed_profiles() {
        let client = client(MockTransport::default());
        let mut request = sample_request();
        request.profile = subq_savant_1_4();
        let body = client.build_request(&request);
        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn parses_text_tool_use_and_usage() {
        let client = client(MockTransport::default());
        let reply = client.parse_response(RESPONSE).unwrap();
        assert_eq!(reply.text, "I will read it.");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].id, "toolu_1");
        assert_eq!(reply.tool_calls[0].arguments["path"], "a.rs");
        assert_eq!(reply.usage.input_tokens, 100);
        assert_eq!(reply.usage.cache_read_tokens, 800);
        assert_eq!(reply.usage.cache_write_tokens, 50);
        assert_eq!(reply.usage.output_tokens, 20);
    }

    #[test]
    fn parses_error_bodies() {
        let client = client(MockTransport::default());
        let error = client
            .parse_response(r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad model"}}"#)
            .unwrap_err();
        assert!(error.contains("bad model"), "{error}");
        assert!(client.parse_response("not json").is_err());
    }

    #[test]
    fn posts_with_anthropic_headers() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![RESPONSE.to_string()]),
            requests: Vec::new(),
        });
        let reply = client.complete(&sample_request()).unwrap();
        assert_eq!(reply.text, "I will read it.");
        let recorded = &client.transport.requests[0];
        assert_eq!(recorded.url, "https://api.anthropic.com/v1/messages");
        assert!(
            recorded
                .headers
                .iter()
                .any(|(key, value)| key == "x-api-key" && value == "test-key")
        );
        assert!(
            recorded
                .headers
                .iter()
                .any(|(key, value)| key == "anthropic-version" && value == "2023-06-01")
        );
        assert!(recorded.body.contains("\"model\":\"claude-test\""));
    }

    #[test]
    fn counts_tokens_exactly() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![r#"{"input_tokens": 42}"#.to_string()]),
            requests: Vec::new(),
        });
        assert_eq!(client.name(), "anthropic-count-tokens");
        assert!(client.is_exact());
        assert_eq!(client.count("hello world").unwrap(), 42);
        let recorded = &client.transport.requests[0];
        assert_eq!(
            recorded.url,
            "https://api.anthropic.com/v1/messages/count_tokens"
        );
        assert!(recorded.body.contains("\"model\":\"claude-test\""));
        assert!(recorded.body.contains("hello world"));
    }

    #[test]
    fn missing_key_is_a_clear_error() {
        let mut client = AnthropicClient::new(
            AnthropicConfig::new("claude-test").with_api_key_env("SURELY_NOT_SET_ANTHROPIC_KEY"),
            MockTransport::default(),
        );
        let error = client.complete(&sample_request()).unwrap_err();
        assert!(error.contains("missing API key"), "{error}");
    }

    const STREAM: &str = r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"usage":{"input_tokens":100,"output_tokens":1,"cache_read_input_tokens":800,"cache_creation_input_tokens":50}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"read_file","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\""}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":":\"a.rs\"}"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}

event: message_stop
data: {"type":"message_stop"}
"#;

    #[test]
    fn streams_text_tool_calls_and_merged_usage() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![STREAM.to_string()]),
            requests: Vec::new(),
        });
        let mut events = Vec::new();
        let reply = client
            .stream(&sample_request(), &mut |event| events.push(event.clone()))
            .unwrap();
        assert_eq!(reply.text, "Hello");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments["path"], "a.rs");
        assert_eq!(reply.usage.input_tokens, 100);
        assert_eq!(reply.usage.cache_read_tokens, 800);
        assert_eq!(reply.usage.cache_write_tokens, 50);
        assert_eq!(reply.usage.output_tokens, 20);
        assert!(events.contains(&StreamEvent::TextDelta("Hel".into())));
        assert!(matches!(events.last(), Some(StreamEvent::Done)));
        assert!(
            client.transport.requests[0]
                .body
                .contains("\"stream\":true")
        );
    }

    #[test]
    fn stream_errors_are_reported() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![
                "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"overloaded\"}}\n"
                    .to_string(),
            ]),
            requests: Vec::new(),
        });
        let error = client.stream(&sample_request(), &mut |_| {}).unwrap_err();
        assert!(error.contains("overloaded"), "{error}");
    }

    #[test]
    fn groups_tool_results_into_one_user_turn_with_error_flags() {
        use crate::tools::ToolCall;
        let mut transcript = Transcript::new();
        transcript.push(TranscriptItem::User { text: "go".into() });
        transcript.push(TranscriptItem::Assistant {
            text: String::new(),
            tool_calls: vec![
                ToolCall {
                    id: "a".into(),
                    name: "shell".into(),
                    arguments: json!({}),
                },
                ToolCall {
                    id: "b".into(),
                    name: "shell".into(),
                    arguments: json!({}),
                },
            ],
            reasoning: String::new(),
        });
        for (id, ok) in [("a", true), ("b", false)] {
            transcript.push(TranscriptItem::ToolResult {
                call_id: id.into(),
                tool: "shell".into(),
                ok,
                output: "out".into(),
                truncated: false,
            });
        }
        let request = ModelRequest {
            profile: generic_autoregressive(),
            generation: GenerationRequest::autoregressive(),
            system: "s".into(),
            task: "continue".into(),
            transcript,
            tools: Vec::new(),
            context: ContextPlan::assemble(Vec::new(), ContextBudget::new(1_000)),
        };
        let messages = build_messages(&request);
        let roles: Vec<&str> = messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, vec!["user", "assistant", "user"]);
        let last = messages[2]["content"].as_array().unwrap();
        assert_eq!(last.len(), 3);
        assert_eq!(last[0]["tool_use_id"], "a");
        assert!(last[0].get("is_error").is_none());
        assert_eq!(last[1]["tool_use_id"], "b");
        assert_eq!(last[1]["is_error"], true);
        assert_eq!(last[2]["type"], "text");
    }
}
