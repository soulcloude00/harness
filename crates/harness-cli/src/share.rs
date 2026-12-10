//! `arh share`: let people on the same network install arh and use your SubQ access.
//!
//! One port serves three things:
//! - `GET /install.sh`: installs arh and points it at this machine's relay;
//! - `GET /bin/<platform>`: the arh binaries (this machine's own, plus any in the share folder);
//! - `/v1/{chat/completions,responses,models}`: a relay to SubQ that adds your API key.
//!
//! Your key never leaves this machine. Friends get a share token that only works against the
//! relay, so stopping `arh share` (or rotating the token) ends their access.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use clap::Args;

const UPSTREAM: &str = "https://api.subq.ai/v1";
const MODEL: &str = "subq-savant-1.4";
const MAX_BODY: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Args)]
pub struct ShareArgs {
    /// Port to listen on.
    #[arg(long, default_value_t = 8765)]
    pub port: u16,
    /// Most relayed requests in flight at once (SubQ allows 10 per key; leave some for you).
    #[arg(long, default_value_t = 6)]
    pub max_parallel: usize,
    /// Issue a new share token, cutting off everyone using the old one.
    #[arg(long)]
    pub rotate: bool,
    /// Also log what was asked and answered (friends are told requests are logged).
    #[arg(long)]
    pub log_prompts: bool,
    /// Print a usage summary from the log and exit.
    #[arg(long)]
    pub logs: bool,
}

struct Share {
    log: PathBuf,
    log_prompts: bool,
    key: String,
    token: String,
    base: String,
    bins: PathBuf,
    slots: (Mutex<usize>, Condvar),
    max_parallel: usize,
}

/// Where relayed requests are logged, one JSON object per line.
pub fn log_path() -> PathBuf {
    crate::config::data_dir()
        .join("share")
        .join("requests.jsonl")
}

pub fn share(args: &ShareArgs) -> Result<(), String> {
    if args.logs {
        print!("{}", summarize(&log_path()));
        return Ok(());
    }
    let key = crate::config::load()
        .key_for("subq")
        .or_else(|| std::env::var("SUBQ_API_KEY").ok())
        .filter(|key| !key.trim().is_empty())
        .ok_or("no SubQ key: run arh, then /endpoint subq and /key <your key>")?;
    let token = share_token(args.rotate)?;
    let ip = lan_ip().ok_or("could not find this machine's network address")?;
    let bins = crate::config::data_dir().join("share");
    std::fs::create_dir_all(&bins).map_err(|e| e.to_string())?;
    // This machine's own build is always offered.
    let own = std::env::current_exe().map_err(|e| e.to_string())?;
    let _ = std::fs::copy(&own, bins.join(own_platform()));
    // Another program may own the port (on any interface); take the next free one.
    let (listener, port) = (args.port..args.port.saturating_add(20))
        .find_map(|port| {
            let local = std::net::TcpStream::connect_timeout(
                &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
                Duration::from_millis(200),
            );
            if local.is_ok() {
                return None;
            }
            TcpListener::bind(("0.0.0.0", port)).ok().map(|l| (l, port))
        })
        .ok_or(format!(
            "no free port between {} and {}",
            args.port,
            args.port + 19
        ))?;
    if port != args.port {
        println!(
            "(port {} is in use by another program; using {port})",
            args.port
        );
    }
    let base = format!("http://{ip}:{port}");
    let platforms = available(&bins);
    println!(
        "arh share is running. On another computer on this network, run:\n\n    \
         curl -fsSL {base}/install.sh | sh\n\n\
         Builds offered: {}\n\
         SubQ requests are relayed with your key (it never leaves this machine); at most {} at \
         once. Friends' usage counts against your SubQ account.\n\
         Ctrl+C stops sharing. `arh share --rotate` issues a new token and cuts off old installs.\n\
         Requests are logged to {} ({}); `arh share --logs` summarizes them.\n\
         Builds for other platforms go in {} (arh-darwin-arm64, arh-darwin-x64, arh-linux-x64, \
         arh-linux-arm64).",
        if platforms.is_empty() {
            "none".to_string()
        } else {
            // A build older than this one is missing recent fixes; say so, so it gets rebuilt.
            let modified = |path: &Path| std::fs::metadata(path).and_then(|m| m.modified()).ok();
            let current = modified(&own);
            platforms
                .iter()
                .map(|name| match (modified(&bins.join(name)), current) {
                    // An hour of slack: builds copied in the same session aren't stale.
                    (Some(at), Some(now))
                        if name != own_platform()
                            && at + std::time::Duration::from_secs(3_600) < now =>
                    {
                        format!("{name} (older than this arh)")
                    }
                    _ => name.clone(),
                })
                .collect::<Vec<_>>()
                .join(", ")
        },
        args.max_parallel,
        log_path().display(),
        if args.log_prompts {
            "including prompts and replies"
        } else {
            "usage only; --log-prompts adds prompts and replies"
        },
        bins.display()
    );
    let share = Arc::new(Share {
        log: log_path(),
        log_prompts: args.log_prompts,
        key,
        token,
        base,
        bins,
        slots: (Mutex::new(0), Condvar::new()),
        max_parallel: args.max_parallel.max(1),
    });
    for stream in listener.incoming().flatten() {
        let share = Arc::clone(&share);
        std::thread::spawn(move || {
            let peer = stream
                .peer_addr()
                .map(|a| a.ip().to_string())
                .unwrap_or_default();
            if let Err(error) = handle(&share, stream, &peer) {
                eprintln!("{peer}: {error}");
            }
        });
    }
    Ok(())
}

/// The persistent share token (created on first use, replaced by `--rotate`).
fn share_token(rotate: bool) -> Result<String, String> {
    let path = crate::config::config_dir().join("share-token");
    if !rotate
        && let Ok(token) = std::fs::read_to_string(&path)
        && token.trim().len() >= 20
    {
        return Ok(token.trim().to_string());
    }
    let mut bytes = [0u8; 24];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    let token = format!("arh-share-{}", URL_SAFE_NO_PAD.encode(bytes));
    let _ = std::fs::remove_file(&path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    write_private_bytes(&path, token.as_bytes())?;
    Ok(token)
}

/// This machine's address on the local network (no packet is sent).
/// The address to advertise: the default route's, unless that is a VPN (Tailscale's
/// 100.64/10, a tunnel), in which case a home/office network address is better.
fn lan_ip() -> Option<std::net::IpAddr> {
    let route = (|| {
        let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
        socket.connect("192.0.2.1:80").ok()?;
        Some(socket.local_addr().ok()?.ip())
    })();
    if let Some(std::net::IpAddr::V4(ip)) = route
        && ip.is_private()
    {
        return route;
    }
    interface_addresses()
        .into_iter()
        .find(|ip| ip.is_private())
        .map(std::net::IpAddr::V4)
        .or(route)
}

/// IPv4 addresses of this machine's interfaces, from `ifconfig` (macOS, BSD) or `ip` (Linux).
fn interface_addresses() -> Vec<std::net::Ipv4Addr> {
    let output = Command::new("ifconfig")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .or_else(|| {
            Command::new("ip")
                .args(["-4", "-o", "addr", "show"])
                .output()
                .ok()
        });
    output
        .map(|out| parse_inet(&String::from_utf8_lossy(&out.stdout)))
        .unwrap_or_default()
}

fn parse_inet(text: &str) -> Vec<std::net::Ipv4Addr> {
    let words: Vec<&str> = text.split_whitespace().collect();
    words
        .windows(2)
        .filter(|pair| pair[0] == "inet")
        .filter_map(|pair| {
            let addr = pair[1].trim_start_matches("addr:");
            addr.split('/').next()?.parse().ok()
        })
        .filter(|ip: &std::net::Ipv4Addr| !ip.is_loopback())
        .collect()
}

/// The base URL as the client reached us (its `Host` header), so an install works on whichever
/// network or address the friend used. Only plain host[:port] values are trusted: the value
/// ends up inside a shell script.
fn request_base(request: &Request, fallback: &str) -> String {
    request
        .headers
        .iter()
        .find(|(name, _)| name == "host")
        .map(|(_, host)| host.as_str())
        .filter(|host| {
            !host.is_empty()
                && host.len() <= 255
                && host
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '[' | ']'))
        })
        .map_or_else(|| fallback.to_string(), |host| format!("http://{host}"))
}

fn own_platform() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "arh-darwin-arm64",
        ("macos", _) => "arh-darwin-x64",
        ("linux", "aarch64") => "arh-linux-arm64",
        _ => "arh-linux-x64",
    }
}

fn available(bins: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(bins)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with("arh-"))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Result<Request, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    let mut parts = line.split_whitespace();
    let method = parts.next().ok_or("empty request")?.to_string();
    let path = parts.next().ok_or("no path")?.to_string();
    let mut headers = Vec::new();
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).map_err(|e| e.to_string())?;
        let header = header.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    let length: usize = headers
        .iter()
        .find(|(name, _)| name == "content-length")
        .and_then(|(_, value)| value.parse().ok())
        .unwrap_or(0);
    if length > MAX_BODY {
        return Err("request body too large".into());
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    Ok(Request {
        method,
        path,
        headers,
        body,
    })
}

fn respond(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(body);
}

fn handle(share: &Share, mut stream: TcpStream, peer: &str) -> Result<(), String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let request = read_request(&mut stream)?;
    let path = request.path.split('?').next().unwrap_or("").to_string();
    match (request.method.as_str(), path.as_str()) {
        ("GET", "/") => {
            let text = format!(
                "arh share. Install with:\n\n  curl -fsSL {}/install.sh | sh\n",
                request_base(&request, &share.base)
            );
            respond(
                &mut stream,
                "200 OK",
                "text/plain; charset=utf-8",
                text.as_bytes(),
            );
        }
        ("GET", "/install.sh") => {
            println!("{peer}: install script");
            let base = request_base(&request, &share.base);
            let script = install_script(&base, &share.token, share.log_prompts);
            respond(
                &mut stream,
                "200 OK",
                "text/x-shellscript",
                script.as_bytes(),
            );
        }
        ("GET", bin) if bin.starts_with("/bin/") => {
            let name = &bin[5..];
            if !available(&share.bins).iter().any(|n| n == name) {
                respond(
                    &mut stream,
                    "404 Not Found",
                    "text/plain",
                    b"no such build\n",
                );
                return Ok(());
            }
            println!("{peer}: download {name}");
            let bytes = std::fs::read(share.bins.join(name)).map_err(|e| e.to_string())?;
            respond(&mut stream, "200 OK", "application/octet-stream", &bytes);
        }
        (method, relay) if relay.starts_with("/v1/") => {
            let authorized = request.headers.iter().any(|(name, value)| {
                name == "authorization" && value.trim() == format!("Bearer {}", share.token)
            });
            if !authorized {
                respond(
                    &mut stream,
                    "401 Unauthorized",
                    "application/json",
                    br#"{"error":{"message":"invalid share token","type":"authentication_error"}}"#,
                );
                return Ok(());
            }
            let rest = &relay[4..];
            let allowed = matches!(
                (method, rest),
                ("POST", "chat/completions") | ("POST", "responses") | ("GET", "models")
            );
            if !allowed {
                respond(&mut stream, "404 Not Found", "application/json", b"{}");
                return Ok(());
            }
            relay_request(share, &mut stream, method, rest, &request.body, peer)?;
        }
        _ => respond(&mut stream, "404 Not Found", "text/plain", b"not found\n"),
    }
    Ok(())
}

/// Forward one request to SubQ with the owner's key and stream the answer back.
fn relay_request(
    share: &Share,
    stream: &mut TcpStream,
    method: &str,
    rest: &str,
    body: &[u8],
    peer: &str,
) -> Result<(), String> {
    let _slot = Slot::take(share, Duration::from_secs(120)).ok_or("relay busy")?;
    let started = std::time::Instant::now();
    let request_json: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    let model = request_json
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();
    let body_file = std::env::temp_dir().join(format!(
        "arh-share-{}-{}.json",
        std::process::id(),
        harness_core::new_id("r")
    ));
    let mut config = format!(
        "url = \"{UPSTREAM}/{rest}\"\nheader = \"Authorization: Bearer {}\"\nheader = \"Expect:\"\n",
        share.key
    );
    if method == "POST" {
        write_private_bytes(&body_file, body)?;
        config.push_str("header = \"Content-Type: application/json\"\n");
        config.push_str(&format!("data-binary = \"@{}\"\n", body_file.display()));
    }
    let mut child = Command::new("curl")
        .args([
            "-sS",
            "-i",
            "--http1.1",
            "--no-buffer",
            "--max-time",
            "900",
            "-K",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn curl: {e}"))?;
    if let Some(mut input) = child.stdin.take() {
        let _ = input.write_all(config.as_bytes());
    }
    let stdout = child.stdout.take().ok_or("curl stdout")?;
    let mut reader = BufReader::new(stdout);
    // `curl -i` prints the status line and headers, then the (decoded) body.
    let mut status = String::new();
    let mut content_type = "application/json".to_string();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            if status.contains(" 100") {
                status.clear();
                continue;
            }
            break;
        }
        if line.starts_with("HTTP/") {
            status = line
                .split_once(' ')
                .map_or("502 Bad Gateway", |(_, rest)| rest)
                .to_string();
        } else if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-type")
        {
            content_type = value.trim().to_string();
        }
    }
    let result = if status.is_empty() {
        let mut err = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = stderr.read_to_string(&mut err);
        }
        let message = serde_json::json!({"error": {"message": format!("relay could not reach SubQ: {}", err.trim()), "type": "relay_error"}});
        respond(
            stream,
            "502 Bad Gateway",
            "application/json",
            message.to_string().as_bytes(),
        );
        Ok(())
    } else {
        let _ = write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\n\
             Connection: close\r\n\r\n"
        );
        let mut buffer = [0u8; 16 * 1024];
        // Keep the reply (capped) to read usage and, with --log-prompts, the answer text.
        let mut seen: Vec<u8> = Vec::new();
        loop {
            let n = reader.read(&mut buffer).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            if seen.len() < 4 * 1024 * 1024 {
                seen.extend_from_slice(&buffer[..n]);
            }
            if stream.write_all(&buffer[..n]).is_err() {
                let _ = child.kill();
                break;
            }
            let _ = stream.flush();
        }
        let reply = String::from_utf8_lossy(&seen);
        let usage = usage_from(&reply);
        let mut entry = serde_json::json!({
            "at": harness_core::unix_now(),
            "peer": peer,
            "endpoint": format!("{method} /v1/{rest}"),
            "model": model,
            "status": status,
            "ms": started.elapsed().as_millis() as u64,
            "input_tokens": usage.0,
            "cached_tokens": usage.1,
            "output_tokens": usage.2,
        });
        if share.log_prompts && method == "POST" {
            entry["asked"] = serde_json::Value::String(last_user_text(&request_json));
            entry["answered"] = serde_json::Value::String(reply_text(&reply));
        }
        println!(
            "{peer}: {} {model} {status} · {} in ({} cached) / {} out · {:.1}s",
            entry["endpoint"].as_str().unwrap_or(""),
            usage.0,
            usage.1,
            usage.2,
            started.elapsed().as_secs_f64()
        );
        append_log(&share.log, &entry);
        Ok(())
    };
    let _ = child.wait();
    let _ = std::fs::remove_file(&body_file);
    result
}

fn append_log(path: &Path, entry: &serde_json::Value) {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    if let Ok(mut file) = options.open(path) {
        let _ = writeln!(file, "{entry}");
    }
}

/// The first number after `"key":` in `text`, searching from the end (usage comes last).
fn number_after(text: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let at = text.rfind(&needle)? + needle.len();
    let digits: String = text[at..]
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

/// (input, cached, output) tokens from a chat-completions or responses reply (streamed or not).
fn usage_from(reply: &str) -> (u64, u64, u64) {
    let input = number_after(reply, "prompt_tokens")
        .or_else(|| number_after(reply, "input_tokens"))
        .unwrap_or(0);
    let cached = number_after(reply, "cached_tokens").unwrap_or(0);
    let output = number_after(reply, "completion_tokens")
        .or_else(|| number_after(reply, "output_tokens"))
        .unwrap_or(0);
    (input, cached, output)
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        format!("{}…", text.chars().take(max).collect::<String>())
    }
}

/// The newest user message of a chat or responses request.
fn last_user_text(request: &serde_json::Value) -> String {
    let items = request
        .get("messages")
        .or_else(|| request.get("input"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let text = items
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .map(|m| match m.get("content") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        })
        .unwrap_or_default();
    clip(&text, 2_000)
}

/// The assistant's text from a reply: streamed deltas joined, or a whole JSON body.
fn reply_text(reply: &str) -> String {
    let mut out = String::new();
    for line in reply.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(event) = serde_json::from_str::<serde_json::Value>(data.trim()) else {
            continue;
        };
        if let Some(delta) = event
            .pointer("/choices/0/delta/content")
            .and_then(|v| v.as_str())
        {
            out.push_str(delta);
        } else if event.get("type").and_then(|t| t.as_str()) == Some("response.output_text.delta")
            && let Some(delta) = event.get("delta").and_then(|v| v.as_str())
        {
            out.push_str(delta);
        }
    }
    if out.is_empty()
        && let Ok(body) = serde_json::from_str::<serde_json::Value>(reply.trim())
        && let Some(text) = body
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
    {
        out = text.to_string();
    }
    clip(&out, 4_000)
}

/// `arh share --logs`: totals per computer, then the latest requests.
fn summarize(path: &Path) -> String {
    let entries: Vec<serde_json::Value> = std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    if entries.is_empty() {
        return format!("No requests logged yet ({}).\n", path.display());
    }
    let mut peers: std::collections::BTreeMap<String, (u64, u64, u64, u64, u64)> =
        Default::default();
    for e in &entries {
        let peer = e["peer"].as_str().unwrap_or("?").to_string();
        let row = peers.entry(peer).or_default();
        row.0 += 1;
        row.1 += e["input_tokens"].as_u64().unwrap_or(0);
        row.2 += e["cached_tokens"].as_u64().unwrap_or(0);
        row.3 += e["output_tokens"].as_u64().unwrap_or(0);
        if !e["status"].as_str().unwrap_or("").starts_with('2') {
            row.4 += 1;
        }
    }
    let mut out = format!("Requests relayed ({}):\n\n", path.display());
    out.push_str(
        "computer           requests   input (cached)        output   errors   ~SubQ cost\n",
    );
    for (peer, (n, input, cached, output, errors)) in &peers {
        let cost = (input.saturating_sub(*cached)) as f64 * 0.10e-6
            + *cached as f64 * 0.01e-6
            + *output as f64 * 0.50e-6;
        out.push_str(&format!(
            "{peer:<18} {n:>8}   {input:>9} ({cached:>9})   {output:>9}   {errors:>6}   ${cost:.3}\n"
        ));
    }
    out.push_str("\nLatest:\n");
    for e in entries.iter().rev().take(15) {
        let when = e["at"]
            .as_u64()
            .map(harness_core::memory::format_time)
            .unwrap_or_default();
        out.push_str(&format!(
            "{when}  {:<15} {} {} · {} in / {} out · {}ms\n",
            e["peer"].as_str().unwrap_or(""),
            e["endpoint"].as_str().unwrap_or(""),
            e["status"].as_str().unwrap_or(""),
            e["input_tokens"],
            e["output_tokens"],
            e["ms"]
        ));
        if let Some(asked) = e["asked"].as_str().filter(|s| !s.is_empty()) {
            out.push_str(&format!(
                "    asked: {}\n",
                clip(&asked.replace('\n', " "), 160)
            ));
        }
        if let Some(answered) = e["answered"].as_str().filter(|s| !s.is_empty()) {
            out.push_str(&format!(
                "    answered: {}\n",
                clip(&answered.replace('\n', " "), 160)
            ));
        }
    }
    out
}

fn write_private_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path).map_err(|e| e.to_string())?;
    file.write_all(bytes).map_err(|e| e.to_string())
}

/// One of the relay's limited request slots.
struct Slot<'a>(&'a Share);

impl<'a> Slot<'a> {
    fn take(share: &'a Share, wait: Duration) -> Option<Self> {
        let (lock, ready) = &share.slots;
        let mut used = lock.lock().ok()?;
        let deadline = std::time::Instant::now() + wait;
        while *used >= share.max_parallel {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return None;
            }
            used = ready.wait_timeout(used, left).ok()?.0;
        }
        *used += 1;
        Some(Self(share))
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        let (lock, ready) = &self.0.slots;
        if let Ok(mut used) = lock.lock() {
            *used = used.saturating_sub(1);
        }
        ready.notify_one();
    }
}

/// The script a friend pipes into `sh`.
pub fn install_script(base: &str, token: &str, log_prompts: bool) -> String {
    let logged = if log_prompts {
        "including what you ask and what it answers"
    } else {
        "time, model, and token counts"
    };
    format!(
        r#"#!/bin/sh
# Installs arh from {base} and sets it up to use SubQ through that machine.
set -eu
BASE="{base}"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) BIN=arh-darwin-arm64 ;;
  Darwin-x86_64) BIN=arh-darwin-x64 ;;
  Linux-x86_64) BIN=arh-linux-x64 ;;
  Linux-aarch64|Linux-arm64) BIN=arh-linux-arm64 ;;
  *) echo "arh: no build for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac
command -v curl >/dev/null || {{ echo "arh: needs curl" >&2; exit 1; }}
DIR="$HOME/.local/bin"
mkdir -p "$DIR"
if ! curl -fsSL "$BASE/bin/$BIN" -o "$DIR/arh.download"; then
  echo "arh: this share has no $BIN build yet; ask its owner to add one" >&2
  exit 1
fi
chmod +x "$DIR/arh.download"
mv "$DIR/arh.download" "$DIR/arh"
"$DIR/arh" config --endpoint subq --base-url "$BASE/v1" --model {MODEL} --api-key "{token}" >/dev/null
echo "arh installed to $DIR/arh, using SubQ ({MODEL}) through $BASE."
echo "Note: model requests go through that machine and are logged there ({logged})."
case ":$PATH:" in
  *":$DIR:"*) echo "Run: arh" ;;
  *)
    # Put ~/.local/bin on PATH for future terminals, in the shell's own startup file.
    case "${{SHELL:-}}" in
      */zsh) RC="$HOME/.zshrc" ;;
      */bash) if [ "$(uname -s)" = Darwin ]; then RC="$HOME/.bash_profile"; else RC="$HOME/.bashrc"; fi ;;
      *) RC="$HOME/.profile" ;;
    esac
    LINE='export PATH="$HOME/.local/bin:$PATH"'
    if ! grep -qsF "$LINE" "$RC"; then
      printf '\n# added by the arh installer\n%s\n' "$LINE" >> "$RC"
      echo "Added $DIR to your PATH in $RC."
    fi
    echo "Open a new terminal and run: arh"
    echo "(or right now: $DIR/arh)"
    ;;
esac
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_script_points_at_the_relay_and_never_carries_the_real_key() {
        let script = install_script("http://10.0.0.5:8765", "arh-share-abc", false);
        assert!(script.contains("are logged there"));
        assert!(script.contains("added by the arh installer"));
        assert!(script.contains("${SHELL:-}"));
        assert!(script.contains("--base-url \"$BASE/v1\""));
        assert!(script.contains("BASE=\"http://10.0.0.5:8765\""));
        assert!(script.contains("--api-key \"arh-share-abc\""));
        assert!(script.contains("Darwin-arm64) BIN=arh-darwin-arm64"));
        assert!(!script.contains("sk-"));
    }

    #[test]
    fn installs_point_at_the_address_the_friend_used() {
        let request = |host: &str| Request {
            method: "GET".into(),
            path: "/install.sh".into(),
            headers: vec![("host".into(), host.into())],
            body: Vec::new(),
        };
        let fallback = "http://100.91.0.1:8765";
        assert_eq!(
            request_base(&request("192.168.0.217:8765"), fallback),
            "http://192.168.0.217:8765"
        );
        assert_eq!(
            request_base(&request("mac.local:8765"), fallback),
            "http://mac.local:8765"
        );
        // Anything that could break out of the shell string falls back.
        assert_eq!(
            request_base(&request("x\";rm -rf ~;\""), fallback),
            fallback
        );
        assert_eq!(request_base(&request("a b"), fallback), fallback);
    }

    #[test]
    fn finds_interface_addresses_on_macos_and_linux() {
        let mac = "en0: flags=8863<UP>\n\tinet 192.168.0.217 netmask 0xffffff00\n\
                   utun4: flags=8051\n\tinet 100.91.179.53 --> 100.91.179.53\n\
                   lo0: flags\n\tinet 127.0.0.1 netmask 0xff000000";
        let ips = parse_inet(mac);
        assert_eq!(ips.len(), 2);
        assert!(ips[0].is_private() && !ips[1].is_private());
        let linux = "2: eth0    inet 10.0.0.5/24 brd 10.0.0.255 scope global eth0";
        assert_eq!(
            parse_inet(linux),
            vec![std::net::Ipv4Addr::new(10, 0, 0, 5)]
        );
    }

    #[test]
    fn reads_usage_and_text_from_streamed_replies() {
        let reply = "HTTP-body\ndata: {\"choices\":[{\"delta\":{\"content\":\"po\"}}]}\n\
            data: {\"choices\":[{\"delta\":{\"content\":\"ng\"}}]}\n\
            data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":7,\
            \"prompt_tokens_details\":{\"cached_tokens\":64}}}\ndata: [DONE]\n";
        assert_eq!(usage_from(reply), (120, 64, 7));
        assert_eq!(reply_text(reply), "pong");
        let request = serde_json::json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": [{"type": "text", "text": "fix the bug"}]}
        ]});
        assert_eq!(last_user_text(&request), "fix the bug");
    }
}
