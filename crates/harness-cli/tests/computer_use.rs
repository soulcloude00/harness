//! Exercise the real CLI, model adapter and MCP pipes without a running Cua
//! desktop, developer credentials or a display.
#![cfg(unix)]

mod support;

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

use serde_json::json;

const PIXEL: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

#[test]
fn desktop_access_is_explicit_view_only_has_no_workspace_tools_and_pixels_are_transient() {
    let root = std::env::temp_dir().join(harness_core::new_id("arh-desktop"));
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(root.join("AGENTS.md"), "UNRELATED_WORKSPACE_NOTES").unwrap();
    let script = bin.join("cua");
    let fake = r#"#!/bin/sh
set -eu
echo "$*" >> "$HOME/launch.log"
[ -z "${ARH_FIXTURE_SECRET:-}" ] || exit 2
seq=2
while IFS= read -r line; do
    case "$line" in
        *notifications/initialized*) continue ;;
        *initialize*) echo '{"jsonrpc":"2.0","id":1,"result":{"capabilities":{"tools":{}}}}' ;;
        *computer_screenshot*)
            printf '{"jsonrpc":"2.0","id":%d,"result":{"content":[{"type":"image","mimeType":"image/png","data":"PIXEL"}]}}\n' "$seq"
            seq=$((seq+1)) ;;
        *computer_click*)
            case "$line" in *'"x":0'*'"y":0'*) ;; *) exit 4 ;; esac
            echo clicked >> "$HOME/clicks"
            printf '{"jsonrpc":"2.0","id":%d,"result":{"content":[]}}\n' "$seq"
            seq=$((seq+1)) ;;
        *computer_type*)
            case "$line" in *'"text":"DEMO_TYPED_PHRASE"'*) ;; *) exit 5 ;; esac
            echo typed >> "$HOME/typed"
            printf '{"jsonrpc":"2.0","id":%d,"result":{"content":[]}}\n' "$seq"
            seq=$((seq+1)) ;;
        *) exit 3 ;;
    esac
done
"#.replace("PIXEL",PIXEL);
    std::fs::write(&script, fake).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();

    let launch = root.join("launch.log");
    let mut paths = vec![bin];
    paths.extend(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    ));
    let paths = std::env::join_paths(paths).unwrap();
    for (id, target, read_only, approve, expected) in [
        ("off", None, false, "auto", false),
        ("view", Some("view:fixture"), false, "auto", true),
        ("echo", Some("view:fixture"), false, "auto", true),
        ("readonly", Some("with-tools:fixture"), true, "auto", true),
        ("deny", Some("fixture"), false, "never", false),
        ("control", Some("fixture"), false, "auto", true),
        ("mixed", Some("with-tools:fixture"), false, "auto", true),
    ] {
        let _ = std::fs::remove_file(&launch);
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let Some(request) = support::read_request(&mut stream) else {
                    break;
                };
                if id == "echo" && !requests.is_empty() {
                    let data = format!("invalid image {PIXEL}");
                    write!(stream,"HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",data.len()).unwrap();
                    requests.push(request);
                    continue;
                }
                let msg = if requests.is_empty() && target.is_some() {
                    json!({"role":"assistant","content":"","tool_calls":[{
                        "id":"screen","index":0,"type":"function",
                        "function":{"name":"computer_screenshot","arguments":"{}"}
                    }]})
                } else if id == "control" && requests.len() == 1 {
                    // A model can batch calls. Only one input may use the
                    // image. Both calls must still receive a tool result.
                    // Replay Qwen3-VL's normalized click against a 1×1 frame.
                    let args = json!({"action":"click","coordinate":[410,520]}).to_string();
                    let click = |n| {
                        json!({
                            "id":format!("click-{n}"),"index":n,"type":"function",
                            "function":{"name":"computer","arguments":args}
                        })
                    };
                    json!({"role":"assistant","content":"","tool_calls":[click(0),click(1)]})
                } else if (id == "control" && requests.len() == 2)
                    || (id == "deny" && requests.len() == 1)
                {
                    let args = json!({"action":"type","text":"DEMO_TYPED_PHRASE"}).to_string();
                    json!({"role":"assistant","content":"","tool_calls":[{
                        "id":"entry","index":0,"type":"function",
                        "function":{"name":"computer","arguments":args}
                    }]})
                } else {
                    json!({"role":"assistant","content":"Done."})
                };
                support::respond(
                    &mut stream,
                    &request,
                    msg,
                    json!({"prompt_tokens":80,"completion_tokens":8}),
                );
                requests.push(request);
            }
            requests
        });
        let session = root.join(format!("{id}.jsonl"));
        let mut cli = Command::new(env!("CARGO_BIN_EXE_arh"));
        cli.env_clear()
            .env("HOME", &root)
            .env("PATH", &paths)
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_DATA_HOME", root.join("data"))
            .env("NO_PROXY", "127.0.0.1")
            .env("ARH_FIXTURE_SECRET", "must-not-leak")
            .current_dir(&root)
            .args([
                "-p",
                "--json",
                "--keyless",
                "--endpoint",
                "local",
                "--model",
                if id == "control" {
                    "qwen3-vl-2b"
                } else {
                    "fixture"
                },
                "--base-url",
                &format!("http://{addr}/v1"),
                "--max-turns",
                "4",
                "--approve",
                approve,
                "--session",
            ])
            .arg(&session);
        if let Some(target) = target {
            cli.args(["--cua", target]);
        }
        if read_only {
            cli.arg("--read-only");
        }
        let result = cli.arg("Describe the sandbox").output().unwrap();
        drop(TcpStream::connect(addr));
        let requests = server.join().unwrap();
        assert_eq!(
            result.status.success(),
            id != "echo",
            "{id}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let names: Vec<_> = requests[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names.contains(&"computer_screenshot"),
            target.is_some(),
            "{id}"
        );
        assert_eq!(
            names.contains(&"computer"),
            matches!(id, "control" | "deny" | "mixed"),
            "{id}"
        );
        if matches!(id, "mixed" | "off") {
            assert!(names.contains(&"bash"));
        } else {
            assert!(names.iter().all(|n| n.starts_with("computer")));
            assert!(
                !requests[0]
                    .to_string()
                    .contains("UNRELATED_WORKSPACE_NOTES")
            );
        }
        assert_eq!(launch.exists(), expected, "{id}");
        if expected {
            let flags = std::fs::read_to_string(&launch).unwrap();
            assert!(flags.trim().ends_with("--sandbox local:fixture"));
            assert!(!flags.contains(":all"));
            assert_eq!(
                flags.contains("computer:click"),
                matches!(id, "mixed" | "control")
            );
        }
        if target.is_some() {
            assert!(
                requests[1]["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|m| m["role"] == "tool" && m["tool_call_id"] == "screen")
            );
        }
        if names.contains(&"computer") {
            let schema = &requests[0]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .find(|tool| tool["function"]["name"] == "computer")
                .unwrap()["function"]["parameters"]["properties"];
            assert_eq!(schema.get("coordinate").is_some(), id == "control");
            assert_eq!(schema.get("x").is_some(), id != "control");
        }
        if id == "control" {
            let messages = requests[2]["messages"].as_array().unwrap();
            let caption = messages.last().unwrap()["content"][1]["text"]
                .as_str()
                .unwrap();
            assert!(caption.contains("Click sent"));
            let receipt = |name| {
                messages
                    .iter()
                    .find(|m| m["role"] == "tool" && m["tool_call_id"] == name)
                    .unwrap()["content"]
                    .as_str()
                    .unwrap()
            };
            assert!(receipt("click-0").contains("screenshot attached"));
            assert!(receipt("click-1").contains("pending screenshot"));
            assert_eq!(
                std::fs::read_to_string(root.join("clicks")).unwrap(),
                "clicked\n"
            );
        }
        if matches!(id, "control" | "deny") {
            let last = requests.last().unwrap();
            assert!(last.to_string().contains("[redacted]"));
            assert!(
                last["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|m| m["role"] == "tool" && m["tool_call_id"] == "entry")
            );
            if id == "control" {
                assert_eq!(
                    std::fs::read_to_string(root.join("typed")).unwrap(),
                    "typed\n"
                );
            } else {
                assert!(!root.join("typed").exists());
            }
        }
        for (index, request) in requests.iter().enumerate() {
            assert!(!request.to_string().contains("DEMO_TYPED_PHRASE"));
            assert_eq!(
                request.to_string().matches(PIXEL).count(),
                usize::from(
                    (expected && index == 1) || (id == "control" && matches!(index, 2 | 3))
                ),
                "{id} request {index}"
            );
        }
        let events = std::fs::read_to_string(session).unwrap();
        if id == "echo" {
            assert!(events.contains("screenshot request failed"));
        }
        assert!(!events.contains("DEMO_TYPED_PHRASE"));
        assert!(!String::from_utf8_lossy(&result.stdout).contains("DEMO_TYPED_PHRASE"));
        assert!(!String::from_utf8_lossy(&result.stderr).contains("DEMO_TYPED_PHRASE"));
        assert!(!events.contains(PIXEL));
        assert!(!String::from_utf8_lossy(&result.stdout).contains(PIXEL));
        assert!(!String::from_utf8_lossy(&result.stderr).contains(PIXEL));
    }
    std::fs::remove_dir_all(root).unwrap();
}
