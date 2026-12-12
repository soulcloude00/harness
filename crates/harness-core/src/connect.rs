//! Endpoint resolution: turn a preset name plus overrides into a ready [`ModelClient`] and a
//! capability profile, whatever wire protocol the endpoint speaks.
//!
//! Every front end (CLI, swarm, native app) goes through [`EndpointSpec`], so adding a provider
//! is one preset row, not a new code path per command.

use std::time::Duration;

use serde_json::json;

use crate::agent_loop::{CancelToken, ModelClient, ModelReply, ModelRequest, StreamEvent};
use crate::anthropic::{AnthropicClient, AnthropicConfig};
use crate::context::estimate_tokens;
use crate::cost::Usage;
use crate::gemini::{GeminiClient, GeminiConfig};
use crate::model::new_id;
use crate::model_profile::{ModelProfile, builtin_profile, builtin_profiles};
use crate::provider::{
    CurlTransport, EndpointPreset, OpenAiCompatibleClient, OpenAiCompatibleConfig, Protocol,
    endpoint_presets,
};
use crate::tools::ToolCall;
use crate::transcript::TranscriptItem;

/// A fully resolved endpoint: protocol, URL, model, and where the key comes from.
#[derive(Clone, PartialEq, Eq)]
pub struct EndpointSpec {
    pub endpoint: String,
    pub protocol: Protocol,
    pub base_url: String,
    pub model: String,
    /// Environment variable holding the API key; `None` sends no credentials.
    pub api_key_env: Option<String>,
    /// A literal key (from user config). Takes precedence over `api_key_env`.
    pub api_key: Option<String>,
    /// The ChatGPT sign-in file, for the `chatgpt` endpoint.
    pub chatgpt_auth: Option<std::path::PathBuf>,
    default_profile: Option<String>,
}

// Hand-written so a stored key can never reach logs through `{:?}`.
impl std::fmt::Debug for EndpointSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EndpointSpec")
            .field("endpoint", &self.endpoint)
            .field("protocol", &self.protocol)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key_env", &self.api_key_env)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl EndpointSpec {
    /// Resolve a preset (see [`endpoint_presets`]) with optional overrides.
    pub fn resolve(
        endpoint: &str,
        model: Option<&str>,
        base_url: Option<&str>,
        api_key_env: Option<&str>,
        keyless: bool,
    ) -> Result<Self, String> {
        let preset = find_preset(endpoint)?;
        let model = model
            .map(str::to_string)
            .or_else(|| preset.default_model.map(str::to_string))
            .ok_or_else(|| {
                format!(
                    "endpoint `{endpoint}` has no default model; pass --model (see `arh endpoints`)"
                )
            })?;
        let api_key_env = if keyless {
            None
        } else {
            api_key_env
                .map(str::to_string)
                .or_else(|| preset.api_key_env.map(str::to_string))
        };
        Ok(Self {
            endpoint: preset.name.to_string(),
            protocol: preset.protocol,
            base_url: base_url.unwrap_or(preset.base_url).to_string(),
            model,
            api_key_env,
            api_key: None,
            chatgpt_auth: None,
            default_profile: preset.default_profile.map(str::to_string),
        })
    }

    /// Build a client for this endpoint. Each call returns an independent client, so concurrent
    /// agents never share transport state.
    pub fn client(&self) -> Box<dyn ModelClient + Send> {
        self.client_with_cancel(None)
    }

    /// Like [`EndpointSpec::client`], but `cancel` also aborts an in-flight HTTP request.
    pub fn client_with_cancel(&self, cancel: Option<CancelToken>) -> Box<dyn ModelClient + Send> {
        let transport = || CurlTransport {
            cancel: cancel.clone(),
            ..CurlTransport::default()
        };
        match self.protocol {
            Protocol::OpenAiCompatible => {
                let mut config = OpenAiCompatibleConfig::new(&self.base_url, &self.model);
                config.api_key_env = self.api_key_env.clone();
                config.api_key = self.api_key.clone();
                Box::new(OpenAiCompatibleClient::new(config, transport()))
            }
            Protocol::Anthropic => {
                let mut config = AnthropicConfig::new(&self.model);
                config.base_url = self.base_url.clone();
                config.api_key_env = self.api_key_env.clone();
                config.api_key = self.api_key.clone();
                Box::new(AnthropicClient::new(config, transport()))
            }
            Protocol::Gemini => {
                let mut config = GeminiConfig::new(&self.model);
                config.base_url = self.base_url.clone();
                config.api_key_env = self.api_key_env.clone();
                config.api_key = self.api_key.clone();
                Box::new(GeminiClient::new(config, transport()))
            }
            Protocol::ChatGpt => {
                let mut tokens = crate::chatgpt_auth::ChatGptTokens::new(
                    self.chatgpt_auth.clone().unwrap_or_default(),
                );
                Box::new(crate::responses::ResponsesClient::new(
                    &self.base_url,
                    &self.model,
                    Box::new(move || tokens.access_token()),
                    transport(),
                ))
            }
            Protocol::Demo => Box::new(DemoClient {
                cancel,
                ..DemoClient::new(Duration::from_millis(25))
            }),
        }
    }

    /// The capability profile: an explicit id wins, then the preset's default, then a built-in
    /// profile whose id equals the model id, then the generic autoregressive profile.
    pub fn profile(&self, explicit: Option<&str>) -> Result<ModelProfile, String> {
        if let Some(id) = explicit {
            return builtin_profile(id)
                .ok_or_else(|| format!("unknown profile `{id}`; run `arh models`"));
        }
        let by_model = builtin_profiles()
            .into_iter()
            .find(|profile| profile.id == self.model);
        Ok(self
            .default_profile
            .as_deref()
            .and_then(builtin_profile)
            .or(by_model)
            .or_else(|| builtin_profile("generic-autoregressive"))
            .expect("generic-autoregressive is built in"))
    }

    /// A warning when the endpoint expects a key that is not set.
    pub fn missing_key(&self) -> Option<String> {
        if self.api_key.is_some() {
            return None;
        }
        let env = self.api_key_env.as_deref()?;
        match std::env::var(env) {
            Ok(value) if !value.trim().is_empty() => None,
            _ => Some(format!(
                "{env} is not set; `{}` will likely reject requests (use --keyless for local \
                 servers)",
                self.endpoint
            )),
        }
    }

    /// One-line description for banners.
    pub fn describe(&self) -> String {
        format!(
            "{} via {} ({})",
            self.model,
            self.endpoint,
            self.protocol.label()
        )
    }
}

fn find_preset(name: &str) -> Result<EndpointPreset, String> {
    endpoint_presets()
        .into_iter()
        .find(|preset| preset.name == name)
        .ok_or_else(|| {
            let names: Vec<&str> = endpoint_presets().iter().map(|p| p.name).collect();
            format!("unknown endpoint `{name}`; known: {}", names.join(", "))
        })
}

/// A deterministic offline model. It explores with whichever read-only tools it is offered,
/// asks for one shell command (which exercises the approval path), then writes a summary of
/// what it observed. Useful for demos, UI work, and end-to-end smoke tests without a network.
#[derive(Clone, Debug)]
pub struct DemoClient {
    /// Pause per streamed chunk and before each tool call, so live UIs have something to show.
    pub delay: Duration,
    /// Stops a stream early, like an interrupted network request.
    pub cancel: Option<CancelToken>,
}

impl DemoClient {
    pub fn new(delay: Duration) -> Self {
        Self {
            delay,
            cancel: None,
        }
    }

    fn plan(&self, request: &ModelRequest) -> ModelReply {
        // The headless finish check is a synthetic user message. Keep the original
        // task and its observations instead of doing the same survey all over again.
        let task_turn = request.transcript.items.iter().enumerate().rev().find_map(
            |(index, item)| match item {
                TranscriptItem::User { text }
                    if !text.starts_with(crate::agent_loop::FINISH_CHECK) =>
                {
                    Some((index + 1, text.as_str()))
                }
                _ => None,
            },
        );
        let (start, task) = task_turn.unwrap_or((0, &request.task));
        let observations: Vec<(&str, bool, &str)> = request.transcript.items[start..]
            .iter()
            .filter_map(|item| match item {
                TranscriptItem::ToolResult {
                    tool, ok, output, ..
                } => Some((tool.as_str(), *ok, output.as_str())),
                _ => None,
            })
            .collect();
        let offered = |name: &str| request.tools.iter().any(|tool| tool.name == name);
        let mut steps: Vec<(&str, serde_json::Value)> = vec![
            ("list_dir", json!({"path": "."})),
            ("glob", json!({"pattern": "*.md"})),
            ("shell", json!({"command": "uname -a && date"})),
        ];
        if offered("bash") && !offered("list_dir") {
            // Flow exposes bash instead of the guided workspace tools. Use only
            // a fixed, bounded directory listing, subject to the normal policy.
            steps = vec![("bash", json!({"command": "ls -1F | head -n 20"}))];
        }
        // As an orchestrator (`arh -p --orchestrate`): hand the task to one sub-agent and
        // collect its report, asking the main agent first when the task says "ask first".
        let asked = request
            .transcript
            .items
            .iter()
            .find_map(|item| match item {
                TranscriptItem::User { text } => Some(text.trim().to_string()),
                _ => None,
            })
            .unwrap_or_else(|| request.task.trim().to_string());
        if offered("spawn_agent") {
            steps = vec![
                ("spawn_agent", json!({"task": asked, "name": "worker"})),
                ("wait", json!({"timeout_secs": 120})),
            ];
            if asked.to_ascii_lowercase().contains("ask first") {
                steps.insert(
                    0,
                    (
                        "ask_main",
                        json!({"question": "Go ahead with this task?", "options": ["yes", "no"]}),
                    ),
                );
            }
        }
        let available: Vec<&(&str, serde_json::Value)> =
            steps.iter().filter(|(name, _)| offered(name)).collect();
        let input_tokens = estimate_tokens(&request.prompt()) as u64;
        if let Some((name, arguments)) = available.get(observations.len()) {
            return ModelReply {
                text: if *name == "bash" {
                    "I'll list the first 20 entries in this workspace.".into()
                } else {
                    format!("Checking with `{name}`.")
                },
                tool_calls: vec![ToolCall {
                    id: new_id("demo"),
                    name: (*name).to_string(),
                    arguments: arguments.clone(),
                }],
                usage: Usage {
                    input_tokens,
                    output_tokens: 24,
                    ..Usage::default()
                },
                trace: None,
                reasoning: String::new(),
            };
        }
        let mut text = format!("## Demo summary\n\nTask: **{}**\n\n", task.trim());
        if observations.is_empty() {
            text.push_str("No tools were offered, so this answer is from the task alone.\n");
        }
        for (tool, ok, output) in &observations {
            if *tool == "bash"
                && *ok
                && let Some(list) = output.trim_end().strip_suffix("[exit 0]")
            {
                let entries: Vec<_> = list
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .take(20)
                    .map(|line| format!("`{line}`"))
                    .collect();
                if entries.is_empty() {
                    text.push_str("No visible entries in the workspace.\n");
                } else {
                    text.push_str(&format!(
                        "Workspace entries include {}.\n",
                        entries.join(", ")
                    ));
                }
                continue;
            }
            let first = output.lines().next().unwrap_or("").trim();
            text.push_str(&format!(
                "- `{tool}` ({}): {first}\n",
                if *ok { "ok" } else { "failed" }
            ));
        }
        text.push_str("\n```text\noffline demo model: no network, no key\n```\n\nDone.");
        let output_tokens = estimate_tokens(&text) as u64;
        ModelReply {
            text,
            tool_calls: Vec::new(),
            usage: Usage {
                input_tokens,
                output_tokens,
                ..Usage::default()
            },
            trace: None,
            reasoning: String::new(),
        }
    }
}

impl ModelClient for DemoClient {
    fn complete(&mut self, request: &ModelRequest) -> Result<ModelReply, String> {
        Ok(self.plan(request))
    }

    fn complete_streaming(
        &mut self,
        request: &ModelRequest,
        on_event: &mut dyn FnMut(&StreamEvent),
    ) -> Result<ModelReply, String> {
        let reply = self.plan(request);
        std::thread::sleep(self.delay * 8);
        for chunk in reply.text.split_inclusive(' ') {
            if self.cancel.as_ref().is_some_and(CancelToken::is_cancelled) {
                return Err("cancelled".into());
            }
            on_event(&StreamEvent::TextDelta(chunk.to_string()));
            std::thread::sleep(self.delay);
        }
        on_event(&StreamEvent::Usage(reply.usage));
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_loop::{Agent, LoopConfig};
    use crate::session::EndReason;
    use crate::tools::{AutoApprove, ToolExecutor, ToolRegistry};
    use crate::workspace::{WorkspaceTools, workspace_tool_specs};

    #[test]
    fn resolves_presets_with_overrides() {
        let spec = EndpointSpec::resolve("anthropic", None, None, None, false).unwrap();
        assert_eq!(spec.protocol, Protocol::Anthropic);
        assert_eq!(spec.model, "claude-opus-5-5");
        assert_eq!(spec.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(spec.profile(None).unwrap().id, "claude-opus-5-5");

        let spec = EndpointSpec::resolve(
            "ollama",
            Some("qwen3"),
            Some("http://gpu:11434/v1"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(spec.base_url, "http://gpu:11434/v1");
        assert!(spec.api_key_env.is_none());
        assert!(spec.missing_key().is_none());
        assert_eq!(spec.profile(None).unwrap().id, "generic-autoregressive");

        let spec = EndpointSpec::resolve("openai", Some("m"), None, None, true).unwrap();
        assert!(spec.api_key_env.is_none(), "--keyless drops the key");
        assert!(EndpointSpec::resolve("opencode", None, None, None, false).is_err());
        assert!(
            EndpointSpec::resolve("nope", Some("m"), None, None, false)
                .unwrap_err()
                .contains("known:")
        );
        assert!(spec.profile(Some("bogus")).is_err());
    }

    #[test]
    fn demo_flow_runs_once_and_keeps_the_task_through_finish_check() {
        let root = std::env::temp_dir().join(new_id("demo-flow"));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("README.md"), "demo").unwrap();
        let (tools, mut router) = crate::HarnessConfig::flow()
            .toolkit(
                &root,
                &crate::ToolkitOptions {
                    shell: crate::ShellBackend::Process,
                    ..Default::default()
                },
                &Default::default(),
                &[],
            )
            .unwrap();
        let mut model = DemoClient::new(Duration::ZERO);
        let mut approve = AutoApprove;
        let run = Agent::new(
            builtin_profile("generic-autoregressive").unwrap(),
            LoopConfig {
                finish_check: true,
                ..LoopConfig::default()
            },
            &tools,
            &mut model,
            &mut router,
            &mut approve,
        )
        .run("survey my project", "demo");
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.session.tool_call_count(), 1);
        for expected in ["survey my project", "README.md", "src/"] {
            assert!(run.final_text.contains(expected), "{}", run.final_text);
        }
    }

    #[test]
    fn demo_model_explores_then_summarizes() {
        let root = std::env::temp_dir().join(format!("harness-demo-{}", new_id("t")));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("README.md"), "# demo\n").unwrap();
        let mut tools = ToolRegistry::new();
        for spec in workspace_tool_specs() {
            tools.register(spec);
        }
        let mut model = DemoClient::new(Duration::ZERO);
        let mut executor: Box<dyn ToolExecutor> = Box::new(WorkspaceTools::new(&root).unwrap());
        let mut approver = AutoApprove;
        let run = {
            let mut agent = Agent::new(
                builtin_profile("generic-autoregressive").unwrap(),
                LoopConfig {
                    retry_backoff_ms: 0,
                    ..LoopConfig::default()
                },
                &tools,
                &mut model,
                &mut executor,
                &mut approver,
            );
            agent.run("survey the repo", "be helpful")
        };
        assert_eq!(run.end, EndReason::Completed);
        assert_eq!(run.session.tool_call_count(), 2);
        assert!(run.final_text.contains("Task: **survey the repo**"));
        assert!(run.final_text.contains("README.md"));
    }
}
