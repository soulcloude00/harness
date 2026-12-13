//! Minimal loopback fixture for the OpenAI-compatible provider.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use serde_json::{Value, json};

pub fn read_request(stream: &mut TcpStream) -> Option<Value> {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(&mut *stream);
    let mut size = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap() == 0 {
            return None;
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

    Some(request)
}

pub fn respond(stream: &mut TcpStream, request: &Value, reply: Value, usage: Value) {
    let finish = if reply.get("tool_calls").is_some() {
        "tool_calls"
    } else {
        "stop"
    };
    let (kind, data) = if request["stream"] == true {
        let chunk =
            json!({"choices":[{"index":0,"delta":reply,"finish_reason":finish}], "usage":usage});
        (
            "text/event-stream",
            format!("data: {chunk}\n\ndata: [DONE]\n\n"),
        )
    } else {
        let body =
            json!({"choices":[{"index":0,"message":reply,"finish_reason":finish}], "usage":usage});
        ("application/json", body.to_string())
    };
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",data.len()).unwrap();
}
