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
}

struct Share {
    key: String,
    token: String,
    base: String,
    bins: PathBuf,
    slots: (Mutex<usize>, Condvar),
    max_parallel: usize,
}

pub fn share(args: &ShareArgs) -> Result<(), String> {
    let key = crate::config::load()
        .key_for("subq")
        .or_else(|| std::env::var("SUBQ_API_KEY").ok())
        .filter(|key| !key.trim().is_empty())
        .ok_or("no SubQ key: run arh, then /endpoint subq and /key <your key>")?;
    let token = share_token(args.rotate)?;
    let ip = lan_ip().ok_or("could not find this machine's network address")?;
    let base = format!("http://{ip}:{}", args.port);
    let bins = crate::config::data_dir().join("share");
    std::fs::create_dir_all(&bins).map_err(|e| e.to_string())?;
    // This machine's own build is always offered.
    let own = std::env::current_exe().map_err(|e| e.to_string())?;
    let _ = std::fs::copy(&own, bins.join(own_platform()));
    let listener = TcpListener::bind(("0.0.0.0", args.port))
        .map_err(|e| format!("listen on port {}: {e}", args.port))?;
    let platforms = available(&bins);
    println!(
        "arh share is running. On another computer on this network, run:\n\n    \
         curl -fsSL {base}/install.sh | sh\n\n\
         Builds offered: {}\n\
         SubQ requests are relayed with your key (it never leaves this machine); at most {} at \
         once. Friends' usage counts against your SubQ account.\n\
         Ctrl+C stops sharing. `arh share --rotate` issues a new token and cuts off old installs.\n\
         Builds for other platforms go in {} (arh-darwin-arm64, arh-darwin-x64, arh-linux-x64, \
         arh-linux-arm64).",
        if platforms.is_empty() {
            "none".to_string()
        } else {
            platforms.join(", ")
        },
        args.max_parallel,
        bins.display()
    );
    let share = Arc::new(Share {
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
fn lan_ip() -> Option<std::net::IpAddr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:80").ok()?;
    Some(socket.local_addr().ok()?.ip())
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
                share.base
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
            let script = install_script(&share.base, &share.token);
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
    println!("{peer}: {method} /v1/{rest}");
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
        loop {
            let n = reader.read(&mut buffer).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            if stream.write_all(&buffer[..n]).is_err() {
                let _ = child.kill();
                break;
            }
            let _ = stream.flush();
        }
        Ok(())
    };
    let _ = child.wait();
    let _ = std::fs::remove_file(&body_file);
    result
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
pub fn install_script(base: &str, token: &str) -> String {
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
case ":$PATH:" in
  *":$DIR:"*) echo "Run: arh" ;;
  *) echo "Add it to your PATH:  export PATH=\"$DIR:\$PATH\"   then run: arh" ;;
esac
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_script_points_at_the_relay_and_never_carries_the_real_key() {
        let script = install_script("http://10.0.0.5:8765", "arh-share-abc");
        assert!(script.contains("--base-url \"$BASE/v1\""));
        assert!(script.contains("BASE=\"http://10.0.0.5:8765\""));
        assert!(script.contains("--api-key \"arh-share-abc\""));
        assert!(script.contains("Darwin-arm64) BIN=arh-darwin-arm64"));
        assert!(!script.contains("sk-"));
    }
}
