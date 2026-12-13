//! OpenAI-compatible chat-completions adapter.
//!
//! SubQ Savant and most hosted/open models speak this wire format, so one adapter covers the
//! common case. The transport is a trait: the core stays dependency-free and tests use fixtures,
//! while real deployments plug in [`CurlTransport`] (or any HTTP client).
//!
//! Mapping notes:
//! - `prompt_tokens` is assumed to *include* cached tokens (OpenAI/SubQ style), and the harness
//!   stores disjoint buckets, so cached tokens are subtracted from fresh input.
//! - Tool arguments go through [`crate::tools::parse_tool_arguments`], which repairs the malformed
//!   JSON that diffusion models characteristically emit.
//! - Temperature is omitted for profiles that fix it (SubQ Savant fixes it at 1).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

use crate::agent_loop::{ModelClient, ModelReply, ModelRequest, StreamEvent};
use crate::cost::Usage;
use crate::generation::ToolProtocol;
use crate::model_profile::{ModelFeature, SUBQ_SAVANT_1_4};
use crate::tools::{ToolCall, ToolSpec};
use crate::transcript::TranscriptItem;

/// Wire protocol an endpoint speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    /// OpenAI chat-completions (most gateways and local servers).
    OpenAiCompatible,
    /// Anthropic Messages API.
    Anthropic,
    /// Google Gemini `generateContent`.
    Gemini,
    /// OpenAI Responses API on the user's ChatGPT plan (Sign in with ChatGPT).
    ChatGpt,
    /// Offline deterministic model for demos and smoke tests; no network.
    Demo,
}

impl Protocol {
    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "openai-compatible",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::ChatGpt => "chatgpt",
            Self::Demo => "demo",
        }
    }
}

/// A named endpoint the harness knows about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointPreset {
    pub name: &'static str,
    pub protocol: Protocol,
    pub base_url: &'static str,
    pub default_model: Option<&'static str>,
    /// `None` means the endpoint is keyless.
    pub api_key_env: Option<&'static str>,
    /// Built-in capability profile to use when the caller does not pick one.
    pub default_profile: Option<&'static str>,
}

/// Built-in endpoint presets. Model ids for gateways change often, so only stable defaults are
/// listed; pass a model id for the rest.
pub fn endpoint_presets() -> Vec<EndpointPreset> {
    let openai = |name, base_url, api_key_env| EndpointPreset {
        name,
        protocol: Protocol::OpenAiCompatible,
        base_url,
        default_model: None,
        api_key_env,
        default_profile: None,
    };
    vec![
        EndpointPreset {
            default_model: Some(SUBQ_SAVANT_1_4),
            default_profile: Some(SUBQ_SAVANT_1_4),
            ..openai("subq", "https://api.subq.ai/v1", Some("SUBQ_API_KEY"))
        },
        openai(
            "opencode",
            "https://opencode.ai/inference/openai/v1",
            Some("OPENCODE_API_KEY"),
        ),
        openai(
            "opencode-zen",
            "https://opencode.ai/zen/v1",
            Some("OPENCODE_API_KEY"),
        ),
        EndpointPreset {
            // OpenCode's keyless free tier; subject to its free-usage limit.
            default_model: Some("big-pickle"),
            ..openai("opencode-free", "https://opencode.ai/zen/v1", None)
        },
        EndpointPreset {
            name: "anthropic",
            protocol: Protocol::Anthropic,
            base_url: "https://api.anthropic.com",
            default_model: Some("claude-opus-5-5"),
            api_key_env: Some("ANTHROPIC_API_KEY"),
            default_profile: Some("claude-opus-5-5"),
        },
        EndpointPreset {
            name: "gemini",
            protocol: Protocol::Gemini,
            base_url: "https://generativelanguage.googleapis.com",
            default_model: None,
            api_key_env: Some("GEMINI_API_KEY"),
            default_profile: None,
        },
        openai(
            "openai",
            "https://api.openai.com/v1",
            Some("OPENAI_API_KEY"),
        ),
        openai(
            "openrouter",
            "https://openrouter.ai/api/v1",
            Some("OPENROUTER_API_KEY"),
        ),
        openai(
            "groq",
            "https://api.groq.com/openai/v1",
            Some("GROQ_API_KEY"),
        ),
        openai("local", "http://localhost:8000/v1", None),
        openai("ollama", "http://localhost:11434/v1", None),
        openai("lmstudio", "http://localhost:1234/v1", None),
        openai("llamacpp", "http://localhost:8080/v1", None),
        EndpointPreset {
            // Sign in with /login; inference runs on the user's ChatGPT Plus/Pro plan.
            name: "chatgpt",
            protocol: Protocol::ChatGpt,
            base_url: "https://api.openai.com/v1",
            default_model: None,
            api_key_env: None,
            default_profile: None,
        },
        EndpointPreset {
            name: "demo",
            protocol: Protocol::Demo,
            base_url: "offline",
            default_model: Some("demo"),
            api_key_env: None,
            default_profile: None,
        },
    ]
}

/// Minimal HTTP surface the adapter needs. Implementations may use curl, a blocking client, or a
/// test double.
pub trait HttpTransport {
    fn post_json(
        &mut self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
    ) -> Result<String, String>;

    /// Streaming POST: `on_line` receives one SSE line at a time (without the trailing newline).
    /// The default implementation buffers through [`HttpTransport::post_json`]; real transports
    /// override it to deliver lines as they arrive.
    fn post_json_stream(
        &mut self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        on_line: &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<(), String> {
        let response = self.post_json(url, headers, body)?;
        for line in response.lines() {
            on_line(line)?;
        }
        Ok(())
    }
}

/// Endpoint configuration for one OpenAI-compatible model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenAiCompatibleConfig {
    /// e.g. `https://api.subq.ai/v1`
    pub base_url: String,
    /// Wire model id, e.g. `subq-savant-1.4`.
    pub model: String,
    /// Literal key. Takes precedence over `api_key_env`.
    pub api_key: Option<String>,
    /// Environment variable holding the key.
    pub api_key_env: Option<String>,
    /// Send the model's earlier reasoning back within the current task (turned off for good if
    /// the server rejects it).
    pub echo_reasoning: bool,
    /// The field the server uses for reasoning (`reasoning` or `reasoning_content`); learned
    /// from its replies.
    pub reasoning_key: String,
}

impl OpenAiCompatibleConfig {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            api_key: None,
            api_key_env: None,
            echo_reasoning: true,
            reasoning_key: "reasoning".into(),
        }
    }

    /// The documented SubQ endpoint and model.
    pub fn subq_savant() -> Self {
        Self {
            base_url: "https://api.subq.ai/v1".into(),
            model: SUBQ_SAVANT_1_4.into(),
            api_key: None,
            api_key_env: Some("SUBQ_API_KEY".into()),
            echo_reasoning: true,
            reasoning_key: "reasoning".into(),
        }
    }

    /// OpenCode Console inference endpoint (OpenAI-compatible), including the free models.
    /// Docs: <https://opencode.ai/docs/console/models>
    pub fn opencode(model: impl Into<String>) -> Self {
        Self {
            base_url: "https://opencode.ai/inference/openai/v1".into(),
            model: model.into(),
            api_key: None,
            api_key_env: Some("OPENCODE_API_KEY".into()),
            echo_reasoning: true,
            reasoning_key: "reasoning".into(),
        }
    }

    /// OpenCode Zen gateway (OpenAI-compatible).
    pub fn opencode_zen(model: impl Into<String>) -> Self {
        Self {
            base_url: "https://opencode.ai/zen/v1".into(),
            model: model.into(),
            api_key: None,
            api_key_env: Some("OPENCODE_API_KEY".into()),
            echo_reasoning: true,
            reasoning_key: "reasoning".into(),
        }
    }

    /// Keyless OpenCode Zen relay for free-tier models (subject to OpenCode's free usage limits).
    pub fn opencode_free(model: impl Into<String>) -> Self {
        Self {
            base_url: "https://opencode.ai/zen/v1".into(),
            model: model.into(),
            api_key: None,
            api_key_env: None,
            echo_reasoning: true,
            reasoning_key: "reasoning".into(),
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

    pub fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }
}

/// OpenAI-compatible client over a pluggable transport.
pub struct OpenAiCompatibleClient<T: HttpTransport> {
    pub config: OpenAiCompatibleConfig,
    pub transport: T,
}

impl<T: HttpTransport> OpenAiCompatibleClient<T> {
    pub fn new(config: OpenAiCompatibleConfig, transport: T) -> Self {
        Self { config, transport }
    }

    /// Build the JSON request body. Pure and fixture-testable.
    pub fn build_request(&self, request: &ModelRequest) -> Value {
        self.build_request_inner(request, false)
    }

    /// Streaming body: `stream: true` plus a final usage chunk.
    pub fn build_streaming_request(&self, request: &ModelRequest) -> Value {
        let mut body = self.build_request_inner(request, true);
        body["stream_options"] = json!({"include_usage": true});
        body
    }

    fn build_request_inner(&self, request: &ModelRequest, stream: bool) -> Value {
        let mut body = json!({
            "model": self.config.model,
            "messages": build_messages_with_reasoning(
                request,
                self.config.echo_reasoning.then_some(self.config.reasoning_key.as_str()),
            ),
            "max_tokens": request.generation.stop.max_tokens,
        });
        if request.profile.fixed_temperature.is_none()
            && let Some(temperature) = request.generation.sampling.temperature
        {
            body["temperature"] = json!(temperature);
        }
        if let Some(top_p) = request.generation.sampling.top_p {
            body["top_p"] = json!(top_p);
        }
        if let Some(seed) = request.generation.sampling.seed {
            body["seed"] = json!(seed);
        }
        if let Some(effort) = &request.generation.sampling.reasoning_effort {
            body["reasoning_effort"] = json!(effort);
        }
        let tools = build_tools(&request.tools);
        if request.generation.tool_protocol == ToolProtocol::NativeJson
            && request.profile.has(ModelFeature::FunctionCalling)
            && !tools.is_empty()
        {
            body["tools"] = Value::Array(tools);
            body["tool_choice"] = json!("auto");
        }
        if stream {
            body["stream"] = json!(true);
        }
        body
    }

    /// Headers for a request. A key is optional: free-tier relays and local servers are keyless,
    /// and a provider that requires one will say so in its error.
    fn request_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        if let Some(api_key) = self.config.resolve_api_key() {
            headers.push(("Authorization".to_string(), format!("Bearer {api_key}")));
        }
        headers
    }

    /// Stream one completion, forwarding deltas to `on_event` and returning the assembled reply.
    pub fn stream(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let headers = self.request_headers();
        let url = self.config.chat_completions_url();
        let body = self.build_streaming_request(request).to_string();
        let mut accumulator = StreamAccumulator::default();
        let mut parse_error: Option<String> = None;
        let mut key_seen: Option<&'static str> = None;
        let result =
            self.transport.post_json_stream(
                &url,
                &headers,
                &body,
                &mut |line| match parse_sse_line(line) {
                    Ok(events) if key_seen.is_none() && line.contains("\"reasoning_content\"") => {
                        key_seen = Some("reasoning_content");
                        for event in events {
                            on_event(&event);
                            accumulator.apply(&event);
                        }
                        Ok(())
                    }
                    Ok(events) => {
                        for event in events {
                            on_event(&event);
                            accumulator.apply(&event);
                        }
                        Ok(())
                    }
                    Err(error) => {
                        parse_error = Some(error);
                        Err("invalid SSE stream".to_string())
                    }
                },
            );
        if let Some(error) = parse_error {
            return Err(error);
        }
        result?;
        if let Some(key) = key_seen {
            self.config.reasoning_key = key.into();
        }
        accumulator.finish()
    }
}

impl<T: HttpTransport> ModelClient for OpenAiCompatibleClient<T> {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        let mut result = self.complete_once(request);
        if self.reasoning_rejected(request, &result) {
            result = self.complete_once(request);
        }
        match effort_fallback(request, &result) {
            Some(plain) => self.complete_once(&plain),
            None => result,
        }
    }

    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let mut result = self.stream(request, on_event);
        if self.reasoning_rejected(request, &result) {
            result = self.stream(request, on_event);
        }
        match effort_fallback(request, &result) {
            Some(plain) => self.stream(&plain, on_event),
            None => result,
        }
    }
}

impl<T: HttpTransport> OpenAiCompatibleClient<T> {
    /// A server that rejects echoed reasoning (an unknown field to it) gets requests without it
    /// from now on. Returns whether to retry.
    fn reasoning_rejected<R>(
        &mut self,
        request: &ModelRequest,
        result: &Result<R, String>,
    ) -> bool {
        let Err(error) = result else { return false };
        let echoed = self.config.echo_reasoning
            && request.transcript.items.iter().any(|item| {
                matches!(item, TranscriptItem::Assistant { reasoning, .. } if !reasoning.is_empty())
            });
        let lower = error.to_ascii_lowercase();
        if echoed && lower.contains("400") && lower.contains("reasoning") {
            self.config.echo_reasoning = false;
            return true;
        }
        false
    }

    fn learn_reasoning_key(&mut self, raw: &str) {
        if raw.contains("\"reasoning_content\"") {
            self.config.reasoning_key = "reasoning_content".into();
        } else if raw.contains("\"reasoning\":") {
            self.config.reasoning_key = "reasoning".into();
        }
    }
}

impl<T: HttpTransport> OpenAiCompatibleClient<T> {
    fn complete_once(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        let headers = self.request_headers();
        let body = self.build_request(request).to_string();
        let raw = self
            .transport
            .post_json(&self.config.chat_completions_url(), &headers, &body)?;
        self.learn_reasoning_key(&raw);
        parse_chat_response(&raw)
    }
}

/// When a request fails because the server rejects the reasoning-effort setting, the same
/// request without it. A preference must never break a session.
pub fn effort_fallback<R>(
    request: &ModelRequest,
    result: &Result<R, String>,
) -> Option<ModelRequest> {
    let error = result.as_ref().err()?;
    request.generation.sampling.reasoning_effort.as_ref()?;
    let lower = error.to_ascii_lowercase();
    if !(lower.contains("reasoning_effort") || lower.contains("effort")) {
        return None;
    }
    let mut plain = request.clone();
    plain.generation.sampling.reasoning_effort = None;
    Some(plain)
}

/// The values a server says it supports, from an error like "supported values are xhigh,
/// high (default), low, and off (or none)".
pub fn supported_efforts(error: &str) -> Vec<String> {
    let lower = error.to_ascii_lowercase();
    let Some(index) = lower.find("supported values are") else {
        return Vec::new();
    };
    let rest = &lower[index + "supported values are".len()..];
    let rest = rest.split(['"', '}', '\n']).next().unwrap_or_default();
    rest.replace(" and ", ",")
        .split(',')
        .filter_map(|part| {
            let word = part.split_whitespace().next()?;
            let word = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            (!word.is_empty()).then(|| word.to_string())
        })
        .collect()
}

/// Map the typed transcript to OpenAI chat roles.
pub fn build_messages(request: &ModelRequest) -> Vec<Value> {
    build_messages_with_reasoning(request, None)
}

/// Like [`build_messages`], also passing each assistant turn's reasoning back under
/// `reasoning_key`, but only for turns after the newest user message: the model keeps its line
/// of thought across the tool calls of one task (DeepSeek's rule for thinking with tools), and
/// old tasks' reasoning never accumulates in the context.
pub fn build_messages_with_reasoning(
    request: &ModelRequest,
    reasoning_key: Option<&str>,
) -> Vec<Value> {
    let task_start = request
        .transcript
        .items
        .iter()
        .rposition(|item| matches!(item, TranscriptItem::User { .. }))
        .unwrap_or(0);
    let mut messages = Vec::new();
    if !request.system.trim().is_empty() {
        messages.push(json!({"role": "system", "content": request.system}));
    }
    for (index, item) in request.transcript.items.iter().enumerate() {
        match item {
            TranscriptItem::User { text } => {
                messages.push(json!({"role": "user", "content": text}));
            }
            TranscriptItem::Assistant {
                text,
                tool_calls,
                reasoning,
            } => {
                let mut message = json!({"role": "assistant", "content": text});
                if !tool_calls.is_empty() {
                    message["tool_calls"] =
                        Value::Array(tool_calls.iter().map(tool_call_json).collect());
                }
                if let Some(key) = reasoning_key
                    && index > task_start
                    && !reasoning.is_empty()
                {
                    message[key] = json!(reasoning);
                }
                messages.push(message);
            }
            TranscriptItem::ToolResult {
                call_id,
                tool,
                ok,
                output,
                ..
            } => {
                let content = if *ok {
                    output.clone()
                } else {
                    format!("error from `{tool}`: {output}")
                };
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                }));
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
    // Keep all function results contiguous before adding the visual observation.
    if let Some(image) = &request.transcript.image {
        messages.push(json!({"role":"user","content":[
            {"type":"image_url","image_url":{"url":image.data_url()}},
            {"type":"text","text":image.caption}
        ]}));
    }
    // The live objective goes last: the transcript is the conversation that led here.
    if !request.task.trim().is_empty() {
        messages.push(json!({"role": "user", "content": request.task}));
    }
    messages
}

/// Map tool specs to the OpenAI `tools` array.
pub fn build_tools(tools: &[ToolSpec]) -> Vec<Value> {
    tools
        .iter()
        .map(|spec| {
            json!({
                "type": "function",
                "function": {
                    "name": spec.name.clone(),
                    "description": spec.description.clone(),
                    "parameters": spec.schema.clone(),
                }
            })
        })
        .collect()
}

fn tool_call_json(call: &ToolCall) -> Value {
    json!({
        "id": call.id.clone(),
        "type": "function",
        "function": {
            "name": call.name.clone(),
            "arguments": call.arguments.to_string(),
        }
    })
}

/// Parse an OpenAI-compatible response body into a [`ModelReply`].
pub fn parse_chat_response(body: &str) -> Result<ModelReply, String> {
    let value: Value =
        serde_json::from_str(body).map_err(|e| format!("invalid JSON response: {e}"))?;
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown provider error");
        return Err(format!("provider error: {message}"));
    }
    let choice = value
        .get("choices")
        .and_then(|choices| choices.get(0))
        .ok_or_else(|| "response has no choices".to_string())?;
    let message = choice
        .get("message")
        .ok_or_else(|| "choice has no message".to_string())?;
    let text = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let id = call.get("id").and_then(Value::as_str).unwrap_or("call");
            let function = call
                .get("function")
                .ok_or_else(|| "tool call missing function".to_string())?;
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "tool call missing name".to_string())?;
            let input = function
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            tool_calls.push(ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments: ToolCall::model_input(input),
            });
        }
    }
    let reasoning = message
        .get("reasoning")
        .or_else(|| message.get("reasoning_content"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Ok(ModelReply {
        text,
        tool_calls,
        usage: parse_usage(value.get("usage")),
        trace: None,
        reasoning,
    })
}

fn parse_usage(usage: Option<&Value>) -> Usage {
    let Some(usage) = usage else {
        return Usage::default();
    };
    let prompt = usage
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let completion = usage
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = usage
        .get("cache_write_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Usage {
        input_tokens: prompt.saturating_sub(cached).saturating_sub(cache_write),
        cache_read_tokens: cached,
        cache_write_tokens: cache_write,
        output_tokens: completion,
    }
}

#[derive(Clone, Debug, Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// Reassembles OpenAI-style SSE deltas into a final [`ModelReply`].
#[derive(Clone, Debug, Default)]
pub struct StreamAccumulator {
    text: String,
    reasoning: String,
    tool_calls: BTreeMap<usize, PartialToolCall>,
    usage: Usage,
    done: bool,
}

impl StreamAccumulator {
    pub fn apply(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::TextDelta(delta) => self.text.push_str(delta),
            StreamEvent::ReasoningDelta(delta) => self.reasoning.push_str(delta),
            StreamEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments,
            } => {
                let entry = self.tool_calls.entry(*index).or_default();
                if let Some(id) = id {
                    entry.id = id.clone();
                }
                if let Some(name) = name {
                    entry.name = name.clone();
                }
                entry.arguments.push_str(arguments);
            }
            StreamEvent::Usage(usage) => self.usage = *usage,
            StreamEvent::Done => self.done = true,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Assemble the final reply. Tool arguments are parsed (and repaired) here.
    pub fn finish(self) -> Result<ModelReply, String> {
        let tool_calls = self
            .tool_calls
            .into_values()
            .map(|partial| {
                let id = if partial.id.is_empty() {
                    "call".to_string()
                } else {
                    partial.id
                };
                ToolCall {
                    id,
                    name: partial.name,
                    arguments: ToolCall::model_input(Value::String(partial.arguments)),
                }
            })
            .collect();
        Ok(ModelReply {
            text: self.text,
            tool_calls,
            usage: self.usage,
            trace: None,
            reasoning: self.reasoning,
        })
    }
}

/// Extract the payload of an SSE `data:` line. Returns `None` for blanks, comments, and other
/// fields (`event:`, `id:`, `retry:`).
pub fn sse_data(line: &str) -> Option<&str> {
    let line = line.trim_end();
    if line.is_empty() || line.starts_with(':') {
        return None;
    }
    line.strip_prefix("data:").map(str::trim)
}

/// Parse one SSE line. Comments, blanks, and non-`data:` fields yield nothing.
pub fn parse_sse_line(line: &str) -> Result<Vec<StreamEvent>, String> {
    match sse_data(line) {
        Some(data) => parse_sse_data(data),
        None => Ok(Vec::new()),
    }
}

/// Parse one SSE `data:` payload into stream events.
pub fn parse_sse_data(data: &str) -> Result<Vec<StreamEvent>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data == "[DONE]" {
        return Ok(vec![StreamEvent::Done]);
    }
    let value: Value = serde_json::from_str(data).map_err(|e| format!("invalid SSE JSON: {e}"))?;
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown provider error");
        return Err(format!("provider error: {message}"));
    }
    let mut events = Vec::new();
    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        for choice in choices {
            let Some(delta) = choice.get("delta") else {
                continue;
            };
            if let Some(content) = delta.get("content").and_then(Value::as_str)
                && !content.is_empty()
            {
                events.push(StreamEvent::TextDelta(content.to_string()));
            }
            // SubQ and recent vLLM say `reasoning`; DeepSeek and older vLLM `reasoning_content`.
            if let Some(thought) = delta
                .get("reasoning")
                .or_else(|| delta.get("reasoning_content"))
                .and_then(Value::as_str)
                && !thought.is_empty()
            {
                events.push(StreamEvent::ReasoningDelta(thought.to_string()));
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    events.push(StreamEvent::ToolCallDelta {
                        index: call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize,
                        id: call.get("id").and_then(Value::as_str).map(str::to_string),
                        name: call
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        arguments: call
                            .pointer("/function/arguments")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    });
                }
            }
        }
    }
    if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
        events.push(StreamEvent::Usage(parse_usage(Some(usage))));
    }
    Ok(events)
}

/// Parse a whole buffered SSE body into stream events.
pub fn parse_sse_body(body: &str) -> Result<Vec<StreamEvent>, String> {
    let mut events = Vec::new();
    for line in body.lines() {
        events.extend(parse_sse_line(line)?);
    }
    Ok(events)
}

/// HTTP transport backed by the `curl` binary, matching the rest of this dependency-light repo.
#[derive(Clone, Debug)]
pub struct CurlTransport {
    pub timeout_secs: u64,
    /// When set, cancelling kills an in-flight request (including one still waiting for its
    /// first byte), so an operator interrupt does not wait for a long generation to finish.
    pub cancel: Option<crate::agent_loop::CancelToken>,
}

impl Default for CurlTransport {
    fn default() -> Self {
        Self {
            timeout_secs: 600,
            cancel: None,
        }
    }
}

impl CurlTransport {
    pub fn with_cancel(cancel: crate::agent_loop::CancelToken) -> Self {
        Self {
            cancel: Some(cancel),
            ..Self::default()
        }
    }
}

/// A request body in a private temp file (mode 0600), removed when dropped.
struct BodyFile(std::path::PathBuf);

impl BodyFile {
    fn write(body: &str) -> Result<Self, String> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "arh-request-{}-{}-{}.json",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst),
            crate::model::unix_now()
        ));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(&path)
            .map_err(|e| format!("write request body {}: {e}", path.display()))?;
        file.write_all(body.as_bytes())
            .map_err(|e| format!("write request body: {e}"))?;
        // Cache diagnostics: `ARH_DUMP_REQUESTS=dir` keeps a copy of every request body, so
        // consecutive requests can be diffed for prefix changes.
        if let Some(dir) = std::env::var_os("ARH_DUMP_REQUESTS") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let name = format!(
                "{:020}-{}.json",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
                std::process::id()
            );
            let _ = std::fs::write(dir.join(name), body);
        }
        Ok(Self(path))
    }
}

impl Drop for BodyFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A value for a curl config file: double-quoted with `\` and `"` escaped.
pub(crate) fn curl_quote(value: &str) -> String {
    let mut out = String::from("\"");
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl CurlTransport {
    /// A curl invocation whose secrets never reach its argv: headers (API keys) go in a config
    /// read from stdin, because any local process (a sandboxed agent's `ps` included) can read
    /// another process's arguments. The body is a private temp file.
    fn command(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &BodyFile,
        stream: bool,
    ) -> (Command, String) {
        let timeout = self.timeout_secs.to_string();
        let mut command = Command::new("curl");
        command.args(["-sS", "--fail-with-body", "--max-time", &timeout, "-K", "-"]);
        if stream {
            command.arg("--no-buffer");
        }
        let mut config = format!(
            "url = {}\nrequest = \"POST\"\nheader = \"Content-Type: application/json\"\n",
            curl_quote(url)
        );
        // Adapters also send a content type; a second copy makes some servers (Fastify, as
        // SubQ runs) reject the request as an invalid media type.
        for (key, value) in headers {
            if key.eq_ignore_ascii_case("content-type") {
                continue;
            }
            config.push_str(&format!(
                "header = {}\n",
                curl_quote(&format!("{key}: {value}"))
            ));
        }
        config.push_str(&format!(
            "data-binary = {}\n",
            curl_quote(&format!("@{}", body.0.display()))
        ));
        (command, config)
    }
}

impl CurlTransport {
    /// Both regular JSON and SSE can block before the first byte. A waiter owns
    /// the child while the caller drains stdout, so cancellation never relies on
    /// a shell utility or a PID that could have been reused.
    fn transfer<T>(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        stream: bool,
        read: impl FnOnce(std::process::ChildStdout) -> Result<T, String>,
    ) -> Result<(T, std::process::ExitStatus, String), String> {
        use std::sync::mpsc::{self, RecvTimeoutError};
        if self.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Err("cancelled".into());
        }
        let body_file = BodyFile::write(body)?;
        let (mut command, config) = self.command(url, headers, &body_file, stream);
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn curl: {e}"))?;
        let mut stdin = child.stdin.take().expect("piped curl stdin");
        let stdout = child.stdout.take().expect("piped curl stdout");
        let mut stderr = child.stderr.take().expect("piped curl stderr");
        let writer = std::thread::spawn(move || stdin.write_all(config.as_bytes()));
        let error_reader = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let (done, receiver) = mpsc::channel();
        let cancel = self.cancel.clone();
        let waiter = std::thread::spawn(move || {
            let eof = loop {
                if cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
                    break false;
                }
                match receiver.recv_timeout(std::time::Duration::from_millis(40)) {
                    Ok(eof) => break eof,
                    Err(RecvTimeoutError::Disconnected) => break false,
                    Err(RecvTimeoutError::Timeout) => {}
                }
            };
            if !eof {
                let _ = child.kill();
            }
            child.wait()
        });
        let response = read(stdout);
        let _ = done.send(response.is_ok());
        let status = waiter
            .join()
            .map_err(|_| "curl waiter failed")?
            .map_err(|e| format!("wait for curl: {e}"))?;
        let stderr = error_reader.join().unwrap_or_default();
        let written = writer.join().map_err(|_| "curl config writer failed")?;
        if self.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Err("cancelled".into());
        }
        written.map_err(|e| format!("write curl config: {e}"))?;
        Ok((response?, status, stderr))
    }
}

impl HttpTransport for CurlTransport {
    fn post_json(
        &mut self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
    ) -> Result<String, String> {
        let (response, status, stderr) =
            self.transfer(url, headers, body, false, |mut stdout| {
                let mut text = String::new();
                stdout
                    .read_to_string(&mut text)
                    .map_err(|e| format!("read curl response: {e}"))?;
                Ok(text)
            })?;
        if !status.success() {
            return Err(format!(
                "curl failed ({status}): {} {}",
                stderr.trim(),
                response.trim()
            ));
        }
        Ok(response)
    }

    fn post_json_stream(
        &mut self,
        url: &str,
        headers: &[(String, String)],
        body: &str,
        on_line: &mut dyn FnMut(&str) -> Result<(), String>,
    ) -> Result<(), String> {
        let (error_body, status, stderr) = self.transfer(url, headers, body, true, |stdout| {
            // An HTTP error body is plain JSON, not SSE. Preserve its explanation.
            let mut error_body = String::new();
            for line in BufReader::new(stdout).lines() {
                let line = line.map_err(|e| format!("read stream: {e}"))?;
                let trimmed = line.trim_start();
                if !trimmed.is_empty()
                    && !trimmed.starts_with("data:")
                    && !trimmed.starts_with("event:")
                    && !trimmed.starts_with(':')
                    && error_body.len() < 2_048
                {
                    error_body.push_str(trimmed);
                    error_body.push('\n');
                }
                on_line(&line)?;
            }
            Ok(error_body)
        })?;
        if !status.success() {
            return Err(format!(
                "curl failed ({status}): {} {}",
                stderr.trim(),
                error_body.trim()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod curl_tests {
    use super::*;

    #[test]
    fn secrets_stay_out_of_argv_and_content_type_is_sent_once() {
        let body = BodyFile::write("{\"a\":\"b\\n\"}").unwrap();
        let headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Authorization".to_string(), "Bearer secret-key".to_string()),
        ];
        let (command, config) =
            CurlTransport::default().command("https://x.test/v1", &headers, &body, true);
        let argv: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(
            argv.iter().all(|arg| !arg.contains("secret-key")),
            "{argv:?}"
        );
        assert!(config.contains("header = \"Authorization: Bearer secret-key\""));
        assert_eq!(config.matches("Content-Type").count(), 1, "{config}");
        assert_eq!(curl_quote("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
        let path = body.0.clone();
        assert!(path.exists());
        drop(body);
        assert!(!path.exists());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{ContextBudget, ContextPlan};
    use crate::generation::GenerationRequest;
    use crate::model_profile::{generic_autoregressive, subq_savant_1_4};
    use crate::transcript::Transcript;

    #[derive(Default)]
    struct MockTransport {
        response: String,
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
            Ok(self.response.clone())
        }
    }

    fn sample_request(profile: crate::model_profile::ModelProfile) -> ModelRequest {
        let mut transcript = Transcript::new();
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
        generation.tool_protocol = ToolProtocol::NativeJson;
        generation.sampling.temperature = Some(0.7);
        ModelRequest {
            profile,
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

    fn client(transport: MockTransport) -> OpenAiCompatibleClient<MockTransport> {
        OpenAiCompatibleClient::new(
            OpenAiCompatibleConfig::new("https://api.subq.ai/v1", "subq-savant-1.4")
                .with_api_key("test-key"),
            transport,
        )
    }

    const RESPONSE: &str = r#"{
      "id": "chatcmpl-1",
      "choices": [{
        "index": 0,
        "message": {
          "role": "assistant",
          "content": "hi",
          "tool_calls": [{
            "id": "c9",
            "type": "function",
            "function": {"name": "read_file", "arguments": "```json\n{\"path\": \"a.rs\",}\n```"}
          }]
        },
        "finish_reason": "tool_calls"
      }],
      "usage": {
        "prompt_tokens": 1000,
        "completion_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 800}
      }
    }"#;

    #[test]
    fn builds_openai_chat_request() {
        let client = client(MockTransport::default());
        let body = client.build_request(&sample_request(generic_autoregressive()));
        assert_eq!(body["model"], "subq-savant-1.4");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "assistant");
        assert_eq!(
            body["messages"][1]["tool_calls"][0]["function"]["name"],
            "read_file"
        );
        assert_eq!(body["messages"][2]["role"], "tool");
        assert_eq!(body["messages"][2]["tool_call_id"], "c1");
        assert_eq!(body["messages"][3]["role"], "user");
        assert_eq!(body["messages"][3]["content"], "do it");
        assert_eq!(body["tools"][0]["function"]["name"], "read_file");
        assert_eq!(body["tool_choice"], "auto");
        let temperature = body["temperature"].as_f64().unwrap();
        assert!((temperature - 0.7).abs() < 1e-6, "{temperature}");
        assert_eq!(body["max_tokens"], 4096);
    }

    #[test]
    fn omits_temperature_for_fixed_temperature_profiles() {
        let client = client(MockTransport::default());
        let body = client.build_request(&sample_request(subq_savant_1_4()));
        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn parses_response_with_tool_call_and_cached_usage() {
        let reply = parse_chat_response(RESPONSE).unwrap();
        assert_eq!(reply.text, "hi");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments["path"], "a.rs");
        assert_eq!(reply.usage.input_tokens, 200);
        assert_eq!(reply.usage.cache_read_tokens, 800);
        assert_eq!(reply.usage.output_tokens, 50);
    }

    #[test]
    fn parses_error_bodies() {
        let error =
            parse_chat_response(r#"{"error":{"message":"model_not_allowed"}}"#).unwrap_err();
        assert!(error.contains("model_not_allowed"), "{error}");
        assert!(parse_chat_response("not json").is_err());
        assert!(parse_chat_response("{}").is_err());
    }

    #[test]
    fn posts_to_chat_completions_with_auth() {
        let mut client = client(MockTransport {
            response: RESPONSE.into(),
            requests: Vec::new(),
        });
        let reply = client
            .complete(&sample_request(generic_autoregressive()))
            .unwrap();
        assert_eq!(reply.text, "hi");
        let recorded = &client.transport.requests[0];
        assert_eq!(recorded.url, "https://api.subq.ai/v1/chat/completions");
        assert!(
            recorded
                .headers
                .iter()
                .any(|(key, value)| key == "Authorization" && value == "Bearer test-key")
        );
        assert!(recorded.body.contains("\"model\":\"subq-savant-1.4\""));
    }

    #[test]
    fn keyless_configs_send_no_authorization_header() {
        let mut client = OpenAiCompatibleClient::new(
            OpenAiCompatibleConfig::opencode_free("some-free-model"),
            MockTransport {
                response: RESPONSE.into(),
                requests: Vec::new(),
            },
        );
        client
            .complete(&sample_request(generic_autoregressive()))
            .unwrap();
        let recorded = &client.transport.requests[0];
        assert!(
            !recorded
                .headers
                .iter()
                .any(|(key, _)| key == "Authorization"),
            "keyless endpoint must not send an Authorization header"
        );
        assert_eq!(recorded.url, "https://opencode.ai/zen/v1/chat/completions");
    }

    #[test]
    fn subq_config_targets_documented_endpoint() {
        let config = OpenAiCompatibleConfig::subq_savant();
        assert_eq!(
            config.chat_completions_url(),
            "https://api.subq.ai/v1/chat/completions"
        );
        assert_eq!(config.model, "subq-savant-1.4");
    }

    #[test]
    fn opencode_configs_target_documented_endpoints() {
        let console = OpenAiCompatibleConfig::opencode("subq-savant-1.4-free");
        assert_eq!(
            console.chat_completions_url(),
            "https://opencode.ai/inference/openai/v1/chat/completions"
        );
        assert_eq!(console.api_key_env.as_deref(), Some("OPENCODE_API_KEY"));

        let zen = OpenAiCompatibleConfig::opencode_zen("big-pickle");
        assert_eq!(
            zen.chat_completions_url(),
            "https://opencode.ai/zen/v1/chat/completions"
        );

        let presets = endpoint_presets();
        assert!(presets.iter().any(|preset| preset.name == "opencode"));
        assert!(presets.iter().any(|preset| preset.name == "opencode-zen"));
        assert!(presets.iter().any(|preset| preset.name == "subq"));
        let free = presets
            .iter()
            .find(|preset| preset.name == "opencode-free")
            .unwrap();
        assert_eq!(free.api_key_env, None);
    }

    const SSE_BODY: &str = r#": keep-alive

data: {"choices":[{"delta":{"role":"assistant","content":"Hel"}}]}

data: {"choices":[{"delta":{"content":"lo"}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\""}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":\"a.rs\"}"}}]}}]}

data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":80}}}

data: [DONE]
"#;

    #[test]
    fn parses_sse_into_events() {
        let events = parse_sse_body(SSE_BODY).unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("Hel".into())));
        assert!(events.contains(&StreamEvent::TextDelta("lo".into())));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallDelta { index: 0, id: Some(id), name: Some(name), .. }
                if id == "call_1" && name == "read_file"
        )));
        assert!(matches!(events.last(), Some(StreamEvent::Done)));
        assert!(events.iter().any(
            |event| matches!(event, StreamEvent::Usage(usage) if usage.cache_read_tokens == 80)
        ));
    }

    #[test]
    fn accumulator_reassembles_text_tool_calls_and_usage() {
        let mut accumulator = StreamAccumulator::default();
        for event in parse_sse_body(SSE_BODY).unwrap() {
            accumulator.apply(&event);
        }
        assert!(accumulator.is_done());
        assert_eq!(accumulator.text(), "Hello");
        let reply = accumulator.finish().unwrap();
        assert_eq!(reply.text, "Hello");
        assert_eq!(reply.tool_calls.len(), 1);
        assert_eq!(reply.tool_calls[0].name, "read_file");
        assert_eq!(reply.tool_calls[0].arguments["path"], "a.rs");
        assert_eq!(reply.usage.input_tokens, 20);
        assert_eq!(reply.usage.cache_read_tokens, 80);
        assert_eq!(reply.usage.output_tokens, 10);
    }

    #[test]
    fn a_cut_off_stream_preserves_the_tool_id_for_correction() {
        let mut accumulator = StreamAccumulator::default();
        accumulator.apply(&StreamEvent::ToolCallDelta {
            index: 0,
            id: Some("unfinished".into()),
            name: Some("write_file".into()),
            arguments: "{\"content\":\"partial".into(),
        });
        accumulator.apply(&StreamEvent::Done);
        let reply = accumulator.finish().unwrap();
        assert_eq!(reply.tool_calls[0].id, "unfinished");
        assert!(reply.tool_calls[0].arguments.is_null());
    }

    #[test]
    fn rejects_malformed_sse() {
        assert!(parse_sse_line("data: not json").is_err());
        assert!(parse_sse_line("data: {\"error\":{\"message\":\"boom\"}}").is_err());
        // Non-data lines are ignored, not errors.
        assert!(parse_sse_line("event: ping").unwrap().is_empty());
        assert!(parse_sse_line(": comment").unwrap().is_empty());
        assert!(parse_sse_line("").unwrap().is_empty());
    }

    #[test]
    fn builds_streaming_request() {
        let client = client(MockTransport::default());
        let body = client.build_streaming_request(&sample_request(generic_autoregressive()));
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[test]
    fn streams_through_the_transport() {
        let mut client = client(MockTransport {
            response: SSE_BODY.into(),
            requests: Vec::new(),
        });
        let mut events = Vec::new();
        let reply = client
            .stream(&sample_request(generic_autoregressive()), &mut |event| {
                events.push(event.clone());
            })
            .unwrap();
        assert_eq!(reply.text, "Hello");
        assert_eq!(reply.tool_calls.len(), 1);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, StreamEvent::Usage(_)))
        );
        // Even the buffered default transport received a streaming request body.
        assert!(
            client.transport.requests[0]
                .body
                .contains("\"stream\":true")
        );
    }

    /// A transport whose first answer is a fixed error, then the scripted response.
    struct RejectOnce {
        error: Option<String>,
        inner: MockTransport,
    }

    impl HttpTransport for RejectOnce {
        fn post_json(
            &mut self,
            url: &str,
            headers: &[(String, String)],
            body: &str,
        ) -> Result<String, String> {
            let result = self.inner.post_json(url, headers, body);
            match self.error.take() {
                Some(error) => Err(error),
                None => result,
            }
        }
    }

    fn reasoning_task() -> ModelRequest {
        let mut request = sample_request(generic_autoregressive());
        let mut transcript = Transcript::new();
        transcript.push(TranscriptItem::User {
            text: "old task".into(),
        });
        transcript.push(TranscriptItem::Assistant {
            text: "done".into(),
            tool_calls: Vec::new(),
            reasoning: "old thoughts".into(),
        });
        transcript.push(TranscriptItem::User {
            text: "new task".into(),
        });
        transcript.push(TranscriptItem::Assistant {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "bash".into(),
                arguments: json!({"command": "ls"}),
            }],
            reasoning: "list first".into(),
        });
        transcript.push(TranscriptItem::ToolResult {
            call_id: "c1".into(),
            tool: "bash".into(),
            ok: true,
            output: "a".into(),
            truncated: false,
        });
        request.transcript = transcript;
        request
    }

    #[test]
    fn reasoning_streams_in_and_goes_back_only_for_the_current_task() {
        let mut acc = StreamAccumulator::default();
        for data in [
            r#"{"choices":[{"delta":{"reasoning":"think "}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"more"}}]}"#,
            r#"{"choices":[{"delta":{"content":"ok"}}]}"#,
        ] {
            for event in parse_sse_data(data).unwrap() {
                acc.apply(&event);
            }
        }
        let reply = acc.finish().unwrap();
        assert_eq!(reply.reasoning, "think more");
        assert_eq!(reply.text, "ok");
        let whole = r#"{"choices":[{"message":{"content":"391","reasoning":"17*23"}}]}"#;
        assert_eq!(parse_chat_response(whole).unwrap().reasoning, "17*23");

        let messages = build_messages_with_reasoning(&reasoning_task(), Some("reasoning"));
        let text = serde_json::to_string(&messages).unwrap();
        assert!(text.contains("\"reasoning\":\"list first\""), "{text}");
        assert!(
            !text.contains("old thoughts"),
            "an earlier task's reasoning stays out"
        );
        assert!(
            !serde_json::to_string(&build_messages(&reasoning_task()))
                .unwrap()
                .contains("list first")
        );
    }

    #[test]
    fn a_server_that_rejects_echoed_reasoning_gets_requests_without_it() {
        let mut client = OpenAiCompatibleClient::new(
            OpenAiCompatibleConfig::new("https://x.test/v1", "m"),
            RejectOnce {
                error: Some("curl: (22) 400 {\"error\":\"unknown field reasoning\"}".into()),
                inner: MockTransport {
                    response: r#"{"choices":[{"message":{"content":"fine"}}]}"#.into(),
                    requests: Vec::new(),
                },
            },
        );
        let reply = client.complete(&reasoning_task()).unwrap();
        assert_eq!(reply.text, "fine");
        assert!(!client.config.echo_reasoning);
        let bodies = &client.transport.inner.requests;
        assert!(bodies[0].body.contains("list first"));
        assert!(!bodies[1].body.contains("list first"));
    }

    #[test]
    fn parses_supported_effort_values() {
        let error = r#"curl: (22) 400 {"error":{"message":"unsupported reasoning_effort; supported values are xhigh, high (default), low, and off (or none)"}}"#;
        assert_eq!(
            supported_efforts(error),
            vec!["xhigh", "high", "low", "off"]
        );
        assert!(supported_efforts("other error").is_empty());
    }
}
