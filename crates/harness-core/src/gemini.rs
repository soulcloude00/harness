//! Native Google Gemini adapter (`generateContent` / `countTokens`).
//!
//! Gemini differs from both other wire formats: roles are `user`/`model` only, tool results are
//! `functionResponse` parts on a user turn, tool calls are `functionCall` parts (with no call id),
//! and `systemInstruction` is a top-level field.
//!
//! Usage mapping assumes `promptTokenCount` includes cached tokens and that thinking tokens are
//! billed as output (`candidatesTokenCount + thoughtsTokenCount`).

use serde_json::{Value, json};

use crate::agent_loop::{ModelClient, ModelReply, ModelRequest, StreamEvent};
use crate::cost::Usage;
use crate::generation::ToolProtocol;
use crate::model_profile::ModelFeature;
use crate::provider::{HttpTransport, StreamAccumulator, sse_data};
use crate::tokenizer::TokenCounter;
use crate::tools::{ToolCall, ToolSpec};
use crate::transcript::TranscriptItem;

/// Endpoint configuration for the Gemini API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeminiConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
}

impl GeminiConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: "https://generativelanguage.googleapis.com".into(),
            model: model.into(),
            api_key: None,
            api_key_env: Some("GEMINI_API_KEY".into()),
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

    pub fn generate_content_url(&self) -> String {
        format!(
            "{}/v1beta/models/{}:generateContent",
            self.base_url.trim_end_matches('/'),
            self.model
        )
    }

    pub fn count_tokens_url(&self) -> String {
        format!(
            "{}/v1beta/models/{}:countTokens",
            self.base_url.trim_end_matches('/'),
            self.model
        )
    }

    pub fn stream_generate_content_url(&self) -> String {
        format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url.trim_end_matches('/'),
            self.model
        )
    }
}

/// Gemini client over a pluggable transport.
pub struct GeminiClient<T: HttpTransport> {
    pub config: GeminiConfig,
    pub transport: T,
}

impl<T: HttpTransport> GeminiClient<T> {
    pub fn new(config: GeminiConfig, transport: T) -> Self {
        Self { config, transport }
    }

    /// Build the `generateContent` request body. Pure and fixture-testable.
    pub fn build_request(&self, request: &ModelRequest) -> Value {
        let mut body = json!({"contents": build_contents(request)});
        if !request.system.trim().is_empty() {
            body["systemInstruction"] = json!({"parts": [{"text": request.system}]});
        }
        let mut generation = json!({"maxOutputTokens": request.generation.stop.max_tokens});
        if request.profile.fixed_temperature.is_none()
            && let Some(temperature) = request.generation.sampling.temperature
        {
            generation["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.generation.sampling.top_p {
            generation["topP"] = json!(top_p);
        }
        if let Some(seed) = request.generation.sampling.seed {
            generation["seed"] = json!(seed);
        }
        body["generationConfig"] = generation;
        if request.generation.tool_protocol == ToolProtocol::NativeJson
            && request.profile.has(ModelFeature::FunctionCalling)
            && !request.tools.is_empty()
        {
            body["tools"] = json!([{"functionDeclarations": gemini_tools(&request.tools)}]);
        }
        body
    }

    /// Parse a `generateContent` response into a [`ModelReply`].
    pub fn parse_response(&self, body: &str) -> Result<ModelReply, String> {
        let value: Value =
            serde_json::from_str(body).map_err(|e| format!("invalid JSON response: {e}"))?;
        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown Gemini error");
            return Err(format!("provider error: {message}"));
        }
        let candidate = value
            .get("candidates")
            .and_then(|candidates| candidates.get(0))
            .ok_or_else(|| "response has no candidates".to_string())?;
        let finish_reason = candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .unwrap_or("STOP");
        let parts = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("Gemini returned no content (finishReason {finish_reason})"))?;

        let mut text = String::new();
        let mut tool_calls = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            if let Some(chunk) = part.get("text").and_then(Value::as_str) {
                text.push_str(chunk);
            }
            if let Some(call) = part.get("functionCall") {
                let name = call
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "functionCall missing name".to_string())?;
                let raw = call.get("args").cloned().unwrap_or_else(|| json!({}));
                let arguments = ToolCall::model_input(raw);
                tool_calls.push(ToolCall {
                    // Gemini returns no call ids; the index is stable within a response.
                    id: format!("gemini-call-{index}"),
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        Ok(ModelReply {
            text,
            tool_calls,
            usage: parse_usage(value.get("usageMetadata")),
            trace: None,
            reasoning: String::new(),
        })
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
            ("x-goog-api-key".to_string(), api_key),
        ])
    }

    /// Stream one completion (`streamGenerateContent?alt=sse`), forwarding deltas.
    pub fn stream(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let headers = self.headers()?;
        let url = self.config.stream_generate_content_url();
        let body = self.build_request(request).to_string();
        let mut state = GeminiStreamState::default();
        let mut accumulator = StreamAccumulator::default();
        let mut parse_error: Option<String> = None;
        let result = self
            .transport
            .post_json_stream(&url, &headers, &body, &mut |line| {
                let Some(data) = sse_data(line) else {
                    return Ok(());
                };
                match state.parse_chunk(data) {
                    Ok(events) => {
                        for event in events {
                            on_event(&event);
                            accumulator.apply(&event);
                        }
                        Ok(())
                    }
                    Err(error) => {
                        parse_error = Some(error);
                        Err("invalid Gemini stream".to_string())
                    }
                }
            });
        if let Some(error) = parse_error {
            return Err(error);
        }
        result?;
        accumulator.finish()
    }
}

impl<T: HttpTransport> ModelClient for GeminiClient<T> {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        let headers = self.headers()?;
        let body = self.build_request(request).to_string();
        let raw = self
            .transport
            .post_json(&self.config.generate_content_url(), &headers, &body)?;
        self.parse_response(&raw)
    }

    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        self.stream(request, on_event)
    }
}

impl<T: HttpTransport> TokenCounter for GeminiClient<T> {
    fn name(&self) -> &'static str {
        "gemini-count-tokens"
    }

    fn is_exact(&self) -> bool {
        true
    }

    fn count(&mut self, text: &str) -> Result<usize, String> {
        let headers = self.headers()?;
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": text}]}],
        })
        .to_string();
        let raw = self
            .transport
            .post_json(&self.config.count_tokens_url(), &headers, &body)?;
        let value: Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid countTokens JSON: {e}"))?;
        value
            .get("totalTokens")
            .and_then(Value::as_u64)
            .map(|count| count as usize)
            .ok_or_else(|| "countTokens response missing totalTokens".to_string())
    }
}

/// Map the typed transcript to Gemini `contents`, merging consecutive same-role turns.
pub fn build_contents(request: &ModelRequest) -> Vec<Value> {
    let mut contents = Vec::new();
    for item in &request.transcript.items {
        match item {
            TranscriptItem::User { text } => {
                push_content(&mut contents, "user", vec![json!({"text": text})])
            }
            TranscriptItem::Assistant {
                text, tool_calls, ..
            } => {
                let mut parts = Vec::new();
                if !text.is_empty() {
                    parts.push(json!({"text": text}));
                }
                for call in tool_calls {
                    parts.push(json!({
                        "functionCall": {
                            "name": call.name.clone(),
                            "args": call.arguments.clone(),
                        }
                    }));
                }
                push_content(&mut contents, "model", parts);
            }
            TranscriptItem::ToolResult { tool, output, .. } => push_content(
                &mut contents,
                "user",
                vec![json!({
                    "functionResponse": {
                        "name": tool,
                        "response": {"result": output},
                    }
                })],
            ),
            TranscriptItem::PolicyRejection { tool, reason } => push_content(
                &mut contents,
                "user",
                vec![json!({"text": format!("Tool `{tool}` was rejected by policy: {reason}")})],
            ),
            TranscriptItem::Summary { text, .. } => push_content(
                &mut contents,
                "user",
                vec![json!({"text": format!("Summary of earlier work:\n{text}")})],
            ),
        }
    }
    if let Some(image) = &request.transcript.image {
        push_content(
            &mut contents,
            "user",
            vec![
                json!({
                    "inlineData":{"mimeType":image.media_type,"data":image.base64.as_ref()}
                }),
                json!({"text":image.caption}),
            ],
        );
    }
    if !request.task.trim().is_empty() {
        push_content(&mut contents, "user", vec![json!({"text": request.task})]);
    }
    contents
}

/// Gemini expects alternating roles; merge consecutive turns of the same role.
fn push_content(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut)
    {
        existing.extend(parts);
        return;
    }
    contents.push(json!({"role": role, "parts": parts}));
}

fn gemini_tools(tools: &[ToolSpec]) -> Vec<Value> {
    tools
        .iter()
        .map(|spec| {
            json!({
                "name": spec.name.clone(),
                "description": spec.description.clone(),
                "parameters": spec.schema.clone(),
            })
        })
        .collect()
}

/// Reassembles Gemini streaming chunks. Gemini emits whole parts per chunk (no partial-argument
/// deltas like OpenAI or Anthropic), so function calls are forwarded complete.
#[derive(Clone, Debug, Default)]
pub struct GeminiStreamState {
    next_call_index: usize,
}

impl GeminiStreamState {
    pub fn parse_chunk(&mut self, data: &str) -> Result<Vec<StreamEvent>, String> {
        let value: Value =
            serde_json::from_str(data).map_err(|e| format!("invalid Gemini stream JSON: {e}"))?;
        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown Gemini stream error");
            return Err(format!("provider error: {message}"));
        }
        let mut events = Vec::new();
        if let Some(candidate) = value
            .get("candidates")
            .and_then(|candidates| candidates.get(0))
        {
            if let Some(parts) = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
            {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        events.push(StreamEvent::TextDelta(text.to_string()));
                    }
                    if let Some(call) = part.get("functionCall") {
                        let name = call
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| "functionCall missing name".to_string())?;
                        let arguments = call.get("args").cloned().unwrap_or_else(|| json!({}));
                        let index = self.next_call_index;
                        self.next_call_index += 1;
                        events.push(StreamEvent::ToolCallDelta {
                            index,
                            id: Some(format!("gemini-call-{index}")),
                            name: Some(name.to_string()),
                            arguments: arguments.to_string(),
                        });
                    }
                }
            }
            if let Some(usage) = value.get("usageMetadata") {
                events.push(StreamEvent::Usage(parse_usage(Some(usage))));
            }
            if candidate
                .get("finishReason")
                .and_then(Value::as_str)
                .is_some()
            {
                events.push(StreamEvent::Done);
            }
        }
        Ok(events)
    }
}

fn parse_usage(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    let prompt = usage
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = usage
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let candidates = usage
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = usage
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Usage {
        input_tokens: prompt.saturating_sub(cached),
        cache_read_tokens: cached,
        cache_write_tokens: 0,
        output_tokens: candidates + thoughts,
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
        transcript.push(TranscriptItem::User {
            text: "earlier question".into(),
        });
        transcript.push(TranscriptItem::Assistant {
            text: "reading".into(),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "read_file".into(),
                arguments: serde_json::json!({"path": "a.rs"}),
            }],
            reasoning: String::new(),
        });
        transcript.push(TranscriptItem::ToolResult {
            call_id: "c1".into(),
            tool: "read_file".into(),
            ok: true,
            output: "contents".into(),
            truncated: false,
        });
        let mut generation = GenerationRequest::autoregressive();
        generation.sampling.temperature = Some(0.4);
        generation.tool_protocol = ToolProtocol::NativeJson;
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
      "candidates": [{
        "content": {
          "role": "model",
          "parts": [
            {"text": "I will read it."},
            {"functionCall": {"name": "read_file", "args": {"path": "a.rs"}}}
          ]
        },
        "finishReason": "STOP"
      }],
      "usageMetadata": {
        "promptTokenCount": 100,
        "candidatesTokenCount": 20,
        "thoughtsTokenCount": 5,
        "cachedContentTokenCount": 80
      }
    }"#;

    fn client(transport: MockTransport) -> GeminiClient<MockTransport> {
        GeminiClient::new(
            GeminiConfig::new("gemini-test").with_api_key("test-key"),
            transport,
        )
    }

    #[test]
    fn builds_generate_content_request() {
        let client = client(MockTransport::default());
        let body = client.build_request(&sample_request());
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "sys");
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][0]["parts"][0]["text"], "earlier question");
        assert_eq!(body["contents"][1]["role"], "model");
        assert_eq!(body["contents"][1]["parts"][0]["text"], "reading");
        assert_eq!(
            body["contents"][1]["parts"][1]["functionCall"]["name"],
            "read_file"
        );
        assert_eq!(
            body["contents"][2]["parts"][0]["functionResponse"]["name"],
            "read_file"
        );
        // Consecutive user turns (tool result, then task) are merged.
        assert_eq!(body["contents"].as_array().unwrap().len(), 3);
        assert_eq!(body["contents"][2]["parts"][1]["text"], "do it");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 4096);
        assert!(body["generationConfig"]["temperature"].is_number());
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            "read_file"
        );
    }

    #[test]
    fn omits_temperature_for_fixed_profiles() {
        let client = client(MockTransport::default());
        let mut request = sample_request();
        request.profile = subq_savant_1_4();
        assert!(
            client.build_request(&request)["generationConfig"]
                .get("temperature")
                .is_none()
        );
    }

    #[test]
    fn parses_text_function_call_and_usage() {
        let client = client(MockTransport::default());
        let reply = client.parse_response(RESPONSE).unwrap();
        assert_eq!(reply.text, "I will read it.");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments["path"], "a.rs");
        assert_eq!(reply.tool_calls[0].id, "gemini-call-1");
        assert_eq!(reply.usage.input_tokens, 20);
        assert_eq!(reply.usage.cache_read_tokens, 80);
        assert_eq!(reply.usage.output_tokens, 25);
    }

    #[test]
    fn parses_error_and_blocked_bodies() {
        let client = client(MockTransport::default());
        let error = client
            .parse_response(
                r#"{"error":{"code":400,"message":"bad model","status":"INVALID_ARGUMENT"}}"#,
            )
            .unwrap_err();
        assert!(error.contains("bad model"), "{error}");
        let blocked = client
            .parse_response(r#"{"candidates":[{"finishReason":"SAFETY"}]}"#)
            .unwrap_err();
        assert!(blocked.contains("SAFETY"), "{blocked}");
        assert!(client.parse_response("not json").is_err());
    }

    #[test]
    fn posts_with_gemini_headers_and_url() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![RESPONSE.to_string()]),
            requests: Vec::new(),
        });
        let reply = client.complete(&sample_request()).unwrap();
        assert_eq!(reply.text, "I will read it.");
        let recorded = &client.transport.requests[0];
        assert_eq!(
            recorded.url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
        );
        assert!(
            recorded
                .headers
                .iter()
                .any(|(key, value)| key == "x-goog-api-key" && value == "test-key")
        );
        assert!(recorded.body.contains("\"contents\""));
    }

    #[test]
    fn counts_tokens_exactly() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![r#"{"totalTokens": 17}"#.to_string()]),
            requests: Vec::new(),
        });
        assert_eq!(client.name(), "gemini-count-tokens");
        assert!(client.is_exact());
        assert_eq!(client.count("hello").unwrap(), 17);
        let recorded = &client.transport.requests[0];
        assert!(recorded.url.ends_with(":countTokens"));
        assert!(recorded.body.contains("hello"));
    }

    #[test]
    fn missing_key_is_a_clear_error() {
        let mut client = GeminiClient::new(
            GeminiConfig::new("gemini-test").with_api_key_env("SURELY_NOT_SET_GEMINI_KEY"),
            MockTransport::default(),
        );
        let error = client.complete(&sample_request()).unwrap_err();
        assert!(error.contains("missing API key"), "{error}");
    }

    const STREAM: &str = r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]}}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":5,"cachedContentTokenCount":80}}

data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read_file","args":{"path":"a.rs"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":20,"thoughtsTokenCount":5,"cachedContentTokenCount":80}}
"#;

    #[test]
    fn streams_text_function_calls_and_usage() {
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
        assert_eq!(reply.usage.input_tokens, 20);
        assert_eq!(reply.usage.cache_read_tokens, 80);
        assert_eq!(reply.usage.output_tokens, 25);
        assert!(events.contains(&StreamEvent::TextDelta("lo".into())));
        assert!(matches!(events.last(), Some(StreamEvent::Done)));
        assert!(
            client.transport.requests[0]
                .url
                .contains(":streamGenerateContent?alt=sse")
        );
    }

    #[test]
    fn stream_errors_are_reported() {
        let mut client = client(MockTransport {
            responses: VecDeque::from(vec![
                "data: {\"error\":{\"message\":\"quota exceeded\"}}\n".to_string(),
            ]),
            requests: Vec::new(),
        });
        let error = client.stream(&sample_request(), &mut |_| {}).unwrap_err();
        assert!(error.contains("quota exceeded"), "{error}");
    }
}
