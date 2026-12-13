//! The real CLI and provider adapter, with a deterministic loopback model.
//! This exercises the search and promotion protocol, not model quality.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{Value, json};

const SECRET: &str = "marker-held-out-only";
const HINT: &str = "Check the requested output before finishing.";

#[derive(Default)]
struct Fixture {
    challenges: usize,
    proposer_reads: usize,
    proposer_saw_test: bool,
    proposer_had_shell: bool,
}

impl Fixture {
    fn reply(&mut self, request: &Value) -> Value {
        let messages = request["messages"].as_array().unwrap();
        let text = request["messages"].to_string();
        let calls = messages.iter().filter(|m| m["role"] == "tool").count();
        let mut reply = json!({"role":"assistant", "content":"Done."});
        let mut tool = |name: &str, input: Value| {
            reply = json!({"role":"assistant","content":"","tool_calls":[{
                "id":format!("call-{calls}"),"index":0,"type":"function",
                "function":{"name":name,"arguments":input.to_string()}
            }]});
        };
        if text.contains("You improve an LLM agent harness") {
            self.proposer_saw_test |= text.contains(SECRET);
            self.proposer_had_shell |= request["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| matches!(t["function"]["name"].as_str(), Some("shell" | "bash")));
            if calls == 0 {
                tool("read_file", json!({"path":"suite.jsonl"}));
            } else if calls == 1 {
                if text.contains("public-search-id") {
                    self.proposer_reads += 1;
                }
                if self.proposer_reads == 1 {
                    tool(
                        "submit_change",
                        json!({"setting":"prompt_appendix","value":HINT,
                        "notes":"Avoid premature completion."}),
                    );
                } else {
                    let edit = json!({"parent":"c001","name":"verify","notes":"Avoid premature completion.",
                        "changes":{"prompt_appendix":HINT}});
                    tool(
                        "write_file",
                        json!({"path":"proposals/one.json","content":edit.to_string()}),
                    );
                }
            }
        } else if calls == 0 {
            let child = text.contains(HINT);
            if child && !text.contains(SECRET) {
                self.challenges += 1;
            }
            // The challenger wins search and fresh confirmation on the first
            // invocation. Its second confirmation loses, despite cached search success.
            let succeeds = child && (text.contains(SECRET) || self.challenges <= 2);
            tool(
                "write_file",
                json!({"path":"answer","content": if succeeds {"ok"} else {"wrong"}}),
            );
        }
        reply
    }

    fn handle(&mut self, stream: &mut TcpStream) {
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut reader = BufReader::new(&mut *stream);
        let mut size = 0;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                return;
            }
            if line.trim().is_empty() {
                break;
            }
            if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                size = n.trim().parse().unwrap();
            }
        }
        let mut bytes = vec![0; size];
        reader.read_exact(&mut bytes).unwrap();
        let request: Value = serde_json::from_slice(&bytes).unwrap();
        let reply = self.reply(&request);
        let finish = if reply.get("tool_calls").is_some() {
            "tool_calls"
        } else {
            "stop"
        };
        // On resume, omit usage only on the final reply of each task. The
        // first reply is still metered, so a nonzero total alone is misleading.
        let partial = self.proposer_reads > 1
            && reply.get("tool_calls").is_none()
            && !request["messages"]
                .to_string()
                .contains("You improve an LLM agent harness");
        let usage = if partial {
            Value::Null
        } else {
            json!({"prompt_tokens":90,"completion_tokens":10,"total_tokens":100})
        };
        let (kind, data) = if request["stream"] == true {
            let chunk = json!({"choices":[{"index":0,"delta":reply,"finish_reason":finish}], "usage":usage});
            (
                "text/event-stream",
                format!("data: {chunk}\n\ndata: [DONE]\n\n"),
            )
        } else {
            let body = json!({"choices":[{"index":0,"message":reply,"finish_reason":finish}], "usage":usage});
            ("application/json", body.to_string())
        };
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",data.len()).unwrap();
    }
}

#[test]
fn real_cli_proposes_scores_confirms_and_never_promotes_from_stale_evidence() {
    let root = std::env::temp_dir().join(harness_core::new_id("arh-integration"));
    std::fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let stopping = Arc::new(AtomicBool::new(false));
    let stopped = stopping.clone();
    let server = std::thread::spawn(move || {
        let mut fixture = Fixture::default();
        for stream in listener.incoming() {
            if stopped.load(Ordering::SeqCst) {
                break;
            }
            fixture.handle(&mut stream.unwrap());
        }
        fixture
    });
    let suite = root.join("fixture.jsonl");
    let task = |id: &str, split: &str| {
        json!({
            "id": id, "split":split,"prompt":format!("{id} Write ok to answer."),
            "editable_files":["answer"],"check":"test \"$(cat answer)\" = ok"
        })
    };
    std::fs::write(
        &suite,
        format!(
            "{}\n{}\n",
            task("public-search-id", "search"),
            task(SECRET, "test")
        ),
    )
    .unwrap();
    let store = root.join("store");
    let run = || {
        let output = Command::new(env!("CARGO_BIN_EXE_arh"))
            .current_dir(&root)
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_DATA_HOME", root.join("data"))
            .env("HOME", &root)
            .env("NO_PROXY", "127.0.0.1")
            .env("no_proxy", "127.0.0.1")
            .env_remove("ARH_HARNESS")
            .args([
                "evolve",
                "--endpoint",
                "local",
                "--keyless",
                "--model",
                "fixture",
                "--base-url",
            ])
            .arg(format!("http://{addr}/v1"))
            .arg("--store")
            .arg(&store)
            .arg("--suite")
            .arg(&suite)
            .args([
                "--incumbent",
                "guided",
                "--seed",
                "guided",
                "--sandbox",
                "off",
                "--no-network",
                "--iterations",
                "1",
                "--candidates",
                "1",
                "--max-turns",
                "4",
                "--jobs",
                "1",
                "--events",
            ])
            .output()
            .unwrap();
        let logs = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{logs}");
        let events: Vec<Value> = String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(events.iter().any(|e| e["type"] == "finished"), "{logs}");
        events
    };
    let first = run();
    let usage = |events: &[Value]| {
        events
            .iter()
            .find(|event| event["type"] == "finished")
            .unwrap()["usage"]
            .clone()
    };
    assert_eq!(usage(&first)["attempts"], 6);
    assert_eq!(usage(&first)["proposals"], 1);
    assert_eq!(usage(&first)["proposer_tokens"], 300);
    assert!(
        !root.join("data/arh/live").exists(),
        "evaluation must leave no user session state"
    );
    let winner = store.join("candidates/c001");
    let score = |split| {
        let bytes = std::fs::read(winner.join(format!("scores-{split}.json"))).unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()
    };
    assert!(
        first
            .iter()
            .any(|e| e["type"] == "decision" && e["candidate"] == "c001"),
        "{first:#?}"
    );
    let original = score("search");
    let confirmation = score("confirm");
    let old = winner.join(confirmation["runs"][0]["trace"].as_str().unwrap());
    assert_ne!(
        original["runs"][0]["trace"],
        confirmation["runs"][0]["trace"]
    );
    assert!(old.is_file());
    let changed = winner
        .join(
            confirmation["runs"][0]["trace"]
                .as_str()
                .unwrap()
                .replacen("traces/", "checks/", 1),
        )
        .with_extension("log");
    assert!(
        std::fs::read_to_string(changed)
            .unwrap()
            .starts_with("changed files = [\"answer\"]")
    );
    let second = run();
    stopping.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
    let fixture = server.join().unwrap();
    assert!(!fixture.proposer_saw_test && !fixture.proposer_had_shell);
    assert_eq!(fixture.proposer_reads, 2);
    assert_eq!(fixture.challenges, 3);
    assert_eq!(score("search"), original);
    assert_eq!(
        usage(&second)["attempts"],
        4,
        "cached searches must not be billed twice"
    );
    assert_eq!(usage(&second)["unmetered"], 4);
    assert!(score("confirm")["runs"][0]["tokens"].as_u64().unwrap() > 0);
    assert_eq!(score("confirm")["runs"][0]["incomplete_usage"], true);
    assert!(old.is_file());
    assert_ne!(score("confirm"), confirmation);
    assert!(
        second.iter().any(|e| e["type"] == "decision"
            && e["candidate"].is_null()
            && e["reason"].as_str().unwrap().contains("confirmation")),
        "{second:#?}"
    );
    let log = std::fs::read_to_string(store.join("optimizer.jsonl")).unwrap();
    assert_eq!(log.lines().count(), 2);
    assert!(!log.contains(SECRET));
    assert!(log.contains("identical to c001"));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn comparison_is_fresh_measures_both_splits_and_never_selects_a_winner() {
    let root = std::env::temp_dir().join(harness_core::new_id("arh-compare"));
    std::fs::create_dir_all(&root).unwrap();
    let suite = root.join("suite.jsonl");
    let task = |split: &str| {
        json!({
            "id":split,"split":split,"prompt":"Inspect this directory.",
            "editable_files":["answer"],"check":"true"
        })
    };
    let source = format!("{}\n{}\n", task("search"), task("test"));
    std::fs::write(&suite, &source).unwrap();
    for file in ["README.md", "frontier.md"] {
        std::fs::write(root.join(file), "keep me").unwrap();
    }
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_arh"))
            .current_dir(&root)
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_DATA_HOME", root.join("data"))
            .env("HOME", &root)
            .env_remove("ARH_HARNESS")
            .args([
                "evolve",
                "--store",
                ".",
                "--endpoint",
                "demo",
                "--max-turns",
                "2",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    let mut studies = Vec::new();
    for _ in 0..2 {
        let text = run(&[
            "--compare",
            "--events",
            "--suite",
            "suite.jsonl",
            "--incumbent",
            "guided",
            "--runs",
            "1",
            "--jobs",
            "1",
            "--no-network",
        ]);
        let events: Vec<Value> = text
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert!(
            !events
                .iter()
                .any(|e| matches!(e["type"].as_str(), Some("decision" | "proposer")))
        );
        let finished = events.last().unwrap();
        assert_eq!(finished["usage"]["attempts"], 4);
        assert_eq!(finished["usage"]["proposals"], 0);
        let report = finished["comparison"].as_str().unwrap();
        assert!(report.contains("baseline `c001`") && report.contains("Held out"));
        let key = std::fs::read_to_string(root.join("active-study")).unwrap();
        let study = root.join("studies").join(&key);
        for id in ["c000", "c001"] {
            let dir = study.join("candidates").join(id);
            assert!(dir.join("scores-search.json").is_file());
            assert!(dir.join("scores-test.json").is_file());
            assert!(!dir.join("scores-confirm.json").exists());
        }
        assert!(!study.join("optimizer.jsonl").exists());
        let frontier = study.join("frontier.md");
        std::fs::write(&frontier, "local notes").unwrap();
        assert!(run(&["--show"]).contains(report));
        assert_eq!(std::fs::read_to_string(&frontier).unwrap(), "local notes");
        studies.push(key);
    }
    assert_ne!(studies[0], studies[1]);
    for file in ["README.md", "frontier.md"] {
        assert_eq!(std::fs::read_to_string(root.join(file)).unwrap(), "keep me");
    }
    assert_eq!(std::fs::read_to_string(&suite).unwrap(), source);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn stopping_an_active_request_releases_the_store_without_publishing_partial_scores() {
    use std::process::Stdio;
    use std::time::Instant;

    let root = std::env::temp_dir().join(harness_core::new_id("arh-stop"));
    std::fs::create_dir_all(&root).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let store = root.join("store");
    let suite = root.join("tasks.jsonl");
    std::fs::write(&suite, json!({
        "id":"waiting", "split":"search", "prompt":"Write ok to answer.", "check":"test -f answer"
    }).to_string()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_arh"))
        .current_dir(&root)
        .env("HOME", &root)
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("NO_PROXY", "127.0.0.1")
        .env("no_proxy", "127.0.0.1")
        .env("ARH_IMPROVE_CONTROL", "stdin")
        .env_remove("ARH_HARNESS")
        .args([
            "evolve",
            "--endpoint",
            "local",
            "--keyless",
            "--model",
            "fixture",
            "--base-url",
        ])
        .arg(format!("http://{}/v1", listener.local_addr().unwrap()))
        .arg("--store")
        .arg(&store)
        .arg("--suite")
        .arg(&suite)
        .args([
            "--incumbent",
            "guided",
            "--seed",
            "guided",
            "--sandbox",
            "off",
            "--no-network",
            "--runs",
            "2",
            "--iterations",
            "1",
            "--jobs",
            "1",
            "--events",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Hold the first HTTP request open. Even a stalled provider should stop.
    let start = Instant::now();
    let _request = loop {
        if let Ok((socket, _)) = listener.accept() {
            break socket;
        }
        if child.try_wait().unwrap().is_some() || start.elapsed() > Duration::from_secs(15) {
            let _ = child.kill();
            let out = child.wait_with_output().unwrap();
            panic!("no HTTP request: {}", String::from_utf8_lossy(&out.stderr));
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(store.join(".lock").exists());
    drop(child.stdin.take());
    let stop = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if stop.elapsed() > Duration::from_secs(10) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("provider request did not cancel");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("search cancelled"), "{stderr}");
    assert!(!store.join(".lock").exists());
    assert!(!store.join("candidates/c000/scores-search.json").exists());
    assert!(!store.join("optimizer.jsonl").exists());
    assert!(!String::from_utf8_lossy(&output.stdout).contains("\"type\":\"decision\""));
    std::fs::remove_dir_all(root).unwrap();
}
