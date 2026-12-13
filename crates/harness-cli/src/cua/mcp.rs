//! One Cua MCP process per connected desktop. The process holds the screenshot
//! coordinate mapping. It never receives a model-supplied method or target.
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};

use harness_core::CancelToken;
use serde_json::{Value, json};

const MAX_LINE: u64 = 8 * 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(15);
const VIEW: &str = "computer:screenshot";
const INPUT: &str = "computer:screenshot,computer:click,computer:type,computer:key,\
    computer:scroll,computer:drag,computer:hotkey";

pub(super) struct Client {
    child: Child,
    send: SyncSender<Value>,
    receive: Receiver<Result<Value, String>>,
    seq: u64,
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Client {
    pub(super) fn connect(
        binary: &Path,
        target: &str,
        view_only: bool,
        cancel: &CancelToken,
    ) -> Result<Self, String> {
        let mut child = Command::new(binary)
            .args([
                "mcp",
                "--permissions",
                if view_only { VIEW } else { INPUT },
                "--sandbox",
                target,
            ])
            .current_dir(std::env::temp_dir())
            .env_clear()
            .envs(harness_core::toolkit::safe_env())
            .env("CUA_TELEMETRY", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not start Cua MCP. {e}"))?;
        let mut input = child.stdin.take().expect("piped Cua input");
        let mut output = BufReader::new(child.stdout.take().expect("piped Cua output"));
        let (send, pending) = mpsc::sync_channel::<Value>(2);
        let (replies, receive) = mpsc::sync_channel(1);
        // Keep both pipes off the agent thread so Esc and timeouts also work
        // when a subprocess stops reading or stalls in the middle of an image.
        std::thread::spawn(move || {
            while let Ok(request) = pending.recv() {
                if writeln!(input, "{request}")
                    .and_then(|_| input.flush())
                    .is_err()
                {
                    break;
                }
                if let Some(id) = request["id"].as_u64() {
                    let result = read_reply(&mut output, id);
                    let failed = result.is_err();
                    if replies.send(result).is_err() || failed {
                        break;
                    }
                }
            }
        });
        let mut client = Self {
            child,
            send,
            receive,
            seq: 0,
        };
        let hello = client.request(
            "initialize",
            json!({
                "protocolVersion":"2025-06-18", "capabilities":{},
                "clientInfo":{"name":"arh","version":env!("CARGO_PKG_VERSION")}
            }),
            cancel,
        )?;
        if !hello["capabilities"]["tools"].is_object() {
            return Err("Cua MCP did not advertise tools. Check your Cua CLI version.".into());
        }
        client
            .send
            .try_send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .map_err(|_| "Cua MCP stopped during initialization")?;
        Ok(client)
    }

    fn request(
        &mut self,
        method: &'static str,
        params: Value,
        cancel: &CancelToken,
    ) -> Result<Value, String> {
        if cancel.is_cancelled() {
            return Err("Cua request cancelled".into());
        }
        self.seq += 1;
        self.send
            .try_send(json!({"jsonrpc":"2.0","id":self.seq,"method":method,"params":params}))
            .map_err(|_| "Cua MCP is unavailable")?;
        let start = Instant::now();
        loop {
            if cancel.is_cancelled() {
                return Err("Cua request cancelled".into());
            }
            if start.elapsed() >= TIMEOUT {
                return Err("Cua MCP timed out after 15 seconds".into());
            }
            match self.receive.recv_timeout(Duration::from_millis(75)) {
                Ok(result) => return result,
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("Cua MCP exited unexpectedly".into());
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    pub(super) fn call(
        &mut self,
        tool: &'static str,
        args: Value,
        cancel: &CancelToken,
    ) -> Result<Value, String> {
        let result = self.request("tools/call", json!({"name":tool,"arguments":args}), cancel)?;
        if result["isError"].as_bool() == Some(true) {
            // Driver errors can echo typed text, screen data or local credentials.
            return Err(match result["structuredContent"]["error"]["kind"].as_str() {
                Some("not_found") => "Cua could not find the named local sandbox. Check `cua sb ls`.",
                _ => "Cua rejected the operation. Check that this sandbox has a running desktop and cua-spacesd.",
            }.into());
        }
        if !result["content"].is_array() {
            return Err("Cua returned a malformed tool result".into());
        }
        Ok(result)
    }
}

fn read_reply(from: &mut impl BufRead, id: u64) -> Result<Value, String> {
    loop {
        let mut line = Vec::new();
        from.take(MAX_LINE + 1)
            .read_until(b'\n', &mut line)
            .map_err(|_| "Cua read failed")?;
        if line.len() as u64 > MAX_LINE || !line.ends_with(b"\n") {
            return Err("Incomplete or oversized Cua reply".into());
        }
        let mut reply: Value =
            serde_json::from_slice(&line).map_err(|_| "Invalid JSON from Cua")?;
        if reply["jsonrpc"] != "2.0" {
            return Err("Invalid Cua MCP response".into());
        }
        if reply.get("id").is_none() && reply["method"].is_string() {
            continue;
        }
        if reply["id"] != id || !reply["result"].is_object() || reply.get("error").is_some() {
            return Err("Cua MCP rejected the request or replied out of sequence".into());
        }
        return Ok(reply["result"].take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_skips_notifications_but_never_accepts_unmatched_or_partial_replies() {
        let mut reply = b"{\"jsonrpc\":\"2.0\",\"method\":\"info\"}\n{\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"ok\":true}}\n".as_slice();
        assert_eq!(read_reply(&mut reply, 7).unwrap()["ok"], true);
        for mut bad in [
            b"{\"jsonrpc\":\"2.0\",\"id\":8,\"result\":{}}\n".as_slice(),
            b"{\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{}}",
            b"{\"jsonrpc\":\"2.0\",\"id\":7,\"error\":{\"message\":\"PRIVATE\"}}\n",
            b"PRIVATE\n",
        ] {
            assert!(!read_reply(&mut bad, 7).unwrap_err().contains("PRIVATE"));
        }
    }
}
