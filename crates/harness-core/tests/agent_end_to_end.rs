//! End-to-end: OpenAI-compatible wire format -> agent loop -> tool execution -> session ->
//! cost -> evaluation metrics, using SubQ Savant's documented profile.

use std::collections::VecDeque;

use harness_core::{
    Agent, ApprovalDecision, Approver, Attempt, EndReason, GenerationRequest, HttpTransport,
    LoopConfig, OpenAiCompatibleClient, OpenAiCompatibleConfig, Permission, TaskReport, ToolCall,
    ToolExecutor, ToolProtocol, ToolRegistry, ToolSpec, builtin_profile,
};

/// Serves scripted chat-completions bodies in order.
struct ScriptedTransport {
    responses: VecDeque<String>,
}

impl HttpTransport for ScriptedTransport {
    fn post_json(
        &mut self,
        _url: &str,
        _headers: &[(String, String)],
        _body: &str,
    ) -> Result<String, String> {
        self.responses
            .pop_front()
            .ok_or_else(|| "transport script exhausted".into())
    }
}

struct ReadFileExecutor {
    executed: usize,
}

impl ToolExecutor for ReadFileExecutor {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        self.executed += 1;
        let path = call.arguments["path"].as_str().unwrap_or("?");
        Ok(format!("contents of {path}"))
    }
}

struct AllowAll;

impl Approver for AllowAll {
    fn approve(&mut self, _call: &ToolCall, _permission: Permission) -> ApprovalDecision {
        ApprovalDecision::Approved
    }
}

fn response(
    content: &str,
    tool_arguments: Option<&str>,
    prompt: u64,
    cached: u64,
    completion: u64,
) -> String {
    let mut message = serde_json::json!({"role": "assistant", "content": content});
    if let Some(arguments) = tool_arguments {
        message["tool_calls"] = serde_json::json!([{
            "id": "c1",
            "type": "function",
            "function": {"name": "read_file", "arguments": arguments}
        }]);
    }
    serde_json::json!({
        "choices": [{"message": message}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached}
        }
    })
    .to_string()
}

#[test]
fn provider_loop_tool_session_cost_and_eval_compose() {
    let transport = ScriptedTransport {
        responses: VecDeque::from(vec![
            response("", Some(r#"{"path":"a.rs"}"#), 1_000, 800, 50),
            response("done", None, 1_200, 1_000, 10),
        ]),
    };
    let mut client = OpenAiCompatibleClient::new(
        OpenAiCompatibleConfig::subq_savant().with_api_key("test-key"),
        transport,
    );

    let mut tools = ToolRegistry::new();
    tools.register(
        ToolSpec::new(
            "read_file",
            "Read a file",
            serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        )
        .with_permission(Permission::Allow),
    );

    let mut executor = ReadFileExecutor { executed: 0 };
    let mut approver = AllowAll;
    let mut generation = GenerationRequest::autoregressive();
    generation.tool_protocol = ToolProtocol::NativeJson;

    let run = {
        let mut agent = Agent::new(
            builtin_profile("subq-savant-1.4").unwrap(),
            LoopConfig {
                max_turns: 4,
                reserve_output: 1_000,
                ..LoopConfig::default()
            },
            &tools,
            &mut client,
            &mut executor,
            &mut approver,
        )
        .with_generation(generation);
        agent.run("read a.rs", "You are a coding agent.")
    };

    assert_eq!(run.end, EndReason::Completed);
    assert_eq!(run.final_text, "done");
    assert_eq!(run.turns, 2);
    assert_eq!(executor.executed, 1);
    assert_eq!(run.session.tool_call_count(), 1);

    // Usage is mapped from both responses into disjoint buckets.
    assert_eq!(run.usage.input_tokens, 400);
    assert_eq!(run.usage.cache_read_tokens, 1_800);
    assert_eq!(run.usage.output_tokens, 60);

    // SubQ pricing: $0.10 input, $0.01 cached, $0.50 output per 1M.
    let cost = run.cost.expect("SubQ profile is priced");
    let expected = 400.0 / 1e6 * 0.10 + 1_800.0 / 1e6 * 0.01 + 60.0 / 1e6 * 0.50;
    assert!((cost.total - expected).abs() < 1e-12, "{}", cost.total);

    // The stable prefix (system + tool schema) is cacheable.
    let request = run
        .session
        .events
        .iter()
        .find_map(|event| match &event.kind {
            harness_core::EventKind::ModelRequest {
                cacheable_prefix_tokens,
                ..
            } => Some(*cacheable_prefix_tokens),
            _ => None,
        })
        .unwrap();
    assert!(request > 0);

    // Evaluation: one solved run is pass^1 = 1, and cost per success is priced.
    let mut task = TaskReport::new("end-to-end");
    task.record(Attempt::new(
        run.end == EndReason::Completed,
        cost.total,
        run.usage.total(),
    ));
    assert_eq!(task.pass_pow_k(1), 1.0);
    assert!(task.cost_per_success().is_some());
}
