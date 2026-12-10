//! Sign in with ChatGPT, for ChatGPT plan usage (OpenAI's documented flow for open-source,
//! locally run apps: <https://developers.openai.com/siwc/token-sharing-open-source>).
//!
//! The app registers its own OAuth client on first sign-in (`client_id=dynamic_agent_client`
//! plus a persistent `ext_agent_host_id`), uses PKCE with a `127.0.0.1` loopback callback,
//! and stores its own tokens. It never reads or reuses another app's credentials (such as the
//! Codex CLI's `auth.json`). Access tokens last an hour; refresh tokens rotate on every use.
//!
//! Every secret reaches curl through a config on stdin, never through argv, where any local
//! process (a sandboxed agent's `ps` included) could read it.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model::unix_now;
use crate::provider::curl_quote;

pub const AUTHORIZE_URL: &str = "https://auth.openai.com/api/accounts/authorize";
pub const TOKEN_URL: &str = "https://auth.openai.com/api/accounts/oauth/token";
pub const DISCOVERY_URL: &str = "https://auth.openai.com/.well-known/openid-configuration";
/// The API the tokens are minted for; also where inference goes.
pub const RESOURCE: &str = "https://api.openai.com/v1";
pub const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
/// The scope that authorizes ChatGPT plan usage. A sign-in without it is identity only.
pub const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
const DYNAMIC_CLIENT: &str = "dynamic_agent_client";
const CALLBACK_PATH: &str = "/auth/callback";
/// Refresh this long before the access token expires.
const REFRESH_MARGIN_SECS: u64 = 120;

/// Persistent per-machine identity. Created before the first sign-in and kept across sign-outs,
/// so re-authorizing reuses the same issued client.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct HostIdentity {
    pub ext_agent_host_id: String,
    #[serde(default)]
    pub client_id: Option<String>,
}

/// A signed-in session. Never logged; written with mode 0600.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatGptAuth {
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub subject: Option<String>,
    #[serde(default)]
    pub plan: Option<String>,
    pub client_id: String,
    pub ext_agent_host_id: String,
    #[serde(default)]
    pub id_token: Option<String>,
    pub access_token: String,
    pub refresh_token: String,
    #[serde(default)]
    pub token_type: Option<String>,
    pub expires_in: u64,
    #[serde(default)]
    pub scopes: Vec<String>,
    pub saved_at: u64,
}

impl std::fmt::Debug for ChatGptAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatGptAuth")
            .field("email", &self.email)
            .field("client_id", &self.client_id)
            .field("scopes", &self.scopes)
            .field("saved_at", &self.saved_at)
            .finish_non_exhaustive()
    }
}

impl ChatGptAuth {
    /// Whether the user granted ChatGPT plan usage (not just sign-in).
    pub fn plan_usage(&self) -> bool {
        self.scopes.iter().any(|scope| scope == PLAN_SCOPE)
    }

    pub fn expires_at(&self) -> u64 {
        self.saved_at + self.expires_in
    }

    pub fn needs_refresh(&self, now: u64) -> bool {
        now + REFRESH_MARGIN_SECS >= self.expires_at()
    }

    /// "you@example.com (Plus)" or a fallback.
    pub fn account_label(&self) -> String {
        let who = self
            .email
            .clone()
            .unwrap_or_else(|| "ChatGPT account".into());
        match &self.plan {
            Some(plan) => format!("{who} ({plan})"),
            None => who,
        }
    }
}

// ── storage ──────────────────────────────────────────────────────────

/// Write JSON atomically with mode 0600.
pub fn write_private(path: &Path, value: &impl Serialize) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&tmp)
        .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    drop(file);
    std::fs::rename(&tmp, path).map_err(|e| format!("save {}: {e}", path.display()))
}

pub fn load_auth(path: &Path) -> Option<ChatGptAuth> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// The host identity at `path`, created (with a fresh `urn:uuid:` id) on first use.
pub fn host_identity(path: &Path) -> Result<HostIdentity, String> {
    if let Some(identity) = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<HostIdentity>(&text).ok())
        .filter(|identity| !identity.ext_agent_host_id.is_empty())
    {
        return Ok(identity);
    }
    let identity = HostIdentity {
        ext_agent_host_id: format!("urn:uuid:{}", uuid_v4()?),
        client_id: None,
    };
    write_private(path, &identity)?;
    Ok(identity)
}

// ── randomness and PKCE ──────────────────────────────────────────────

fn random_bytes<const N: usize>() -> Result<[u8; N], String> {
    let mut bytes = [0u8; N];
    getrandom::fill(&mut bytes).map_err(|e| format!("random bytes: {e}"))?;
    Ok(bytes)
}

fn random_token() -> Result<String, String> {
    Ok(URL_SAFE_NO_PAD.encode(random_bytes::<32>()?))
}

fn uuid_v4() -> Result<String, String> {
    let mut b = random_bytes::<16>()?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let hex: String = b.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    ))
}

/// The S256 code challenge for a verifier.
pub fn code_challenge(verifier: &str) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()))
}

fn percent_encode(value: &str) -> String {
    value
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn percent_decode(value: &str) -> String {
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            // Byte-wise, so a '%' before multi-byte text cannot split a character.
            b'%' if i + 2 < bytes.len() => match (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                (Some(high), Some(low)) => {
                    out.push(high * 16 + low);
                    i += 2;
                }
                _ => out.push(b'%'),
            },
            byte => out.push(byte),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ── sign-in ──────────────────────────────────────────────────────────

/// One sign-in attempt in progress.
pub struct PendingLogin {
    pub url: String,
    pub redirect_uri: String,
    verifier: String,
    state: String,
    nonce: String,
    listener: TcpListener,
    host_id: String,
}

/// Start a sign-in: bind the loopback callback (port 1455, else any free port) and build the
/// authorize URL to open in the browser. `client_id` is the previously issued client, if any.
pub fn begin_login(
    identity: &HostIdentity,
    agent_name: &str,
    login_hint: Option<&str>,
) -> Result<PendingLogin, String> {
    let listener = TcpListener::bind("127.0.0.1:1455")
        .or_else(|_| TcpListener::bind("127.0.0.1:0"))
        .map_err(|e| format!("start the sign-in callback listener: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}{CALLBACK_PATH}");
    let verifier = random_token()?;
    let state = random_token()?;
    let nonce = random_token()?;
    let mut params: Vec<(&str, String)> = vec![
        ("response_type", "code".into()),
        (
            "client_id",
            identity
                .client_id
                .clone()
                .unwrap_or_else(|| DYNAMIC_CLIENT.into()),
        ),
        ("redirect_uri", redirect_uri.clone()),
        ("scope", SCOPES.into()),
        ("resource", RESOURCE.into()),
        ("state", state.clone()),
        ("nonce", nonce.clone()),
        ("code_challenge", code_challenge(&verifier)),
        ("code_challenge_method", "S256".into()),
        ("ext_agent_host_id", identity.ext_agent_host_id.clone()),
    ];
    if identity.client_id.is_none() {
        params.push(("agent_name_hint", agent_name.into()));
    }
    if let Some(hint) = login_hint {
        params.push(("login_hint", hint.into()));
    }
    let query: Vec<String> = params
        .iter()
        .map(|(k, v)| format!("{k}={}", percent_encode(v)))
        .collect();
    Ok(PendingLogin {
        url: format!("{AUTHORIZE_URL}?{}", query.join("&")),
        redirect_uri,
        verifier,
        state,
        nonce,
        listener,
        host_id: identity.ext_agent_host_id.clone(),
    })
}

/// The callback's query parameters.
#[derive(Debug, PartialEq)]
pub struct Callback {
    pub code: Option<String>,
    pub state: Option<String>,
    pub client_id: Option<String>,
    pub error: Option<String>,
    pub error_description: Option<String>,
}

/// Parse `GET /auth/callback?code=..&state=.. HTTP/1.1`.
pub fn parse_callback(request_line: &str) -> Result<Callback, String> {
    let target = request_line
        .split_whitespace()
        .nth(1)
        .ok_or("malformed callback request")?;
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    if path != CALLBACK_PATH {
        return Err(format!("unexpected path {path}"));
    }
    let mut callback = Callback {
        code: None,
        state: None,
        client_id: None,
        error: None,
        error_description: None,
    };
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let value = Some(percent_decode(value));
        match key {
            "code" => callback.code = value,
            "state" => callback.state = value,
            "client_id" => callback.client_id = value,
            "error" => callback.error = value,
            "error_description" => callback.error_description = value,
            _ => {}
        }
    }
    Ok(callback)
}

const DONE_PAGE: &str = "<!doctype html><meta charset=utf-8><title>arh</title>\
<body style=\"font-family:system-ui;margin:4rem\"><h2>Signed in to arh</h2>\
<p>You can close this tab and return to the terminal.</p></body>";

impl PendingLogin {
    /// Wait for the browser to come back (up to `timeout`), then exchange the code for tokens.
    pub fn finish(self, timeout: Duration) -> Result<ChatGptAuth, String> {
        let deadline = Instant::now() + timeout;
        self.listener
            .set_nonblocking(true)
            .map_err(|e| e.to_string())?;
        let callback = loop {
            match self.listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                    let mut line = String::new();
                    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
                    let _ = reader.read_line(&mut line);
                    // Drain headers so the browser sees a clean response.
                    let mut header = String::new();
                    while reader.read_line(&mut header).is_ok_and(|n| n > 2) {
                        header.clear();
                    }
                    let parsed = parse_callback(&line);
                    let (status, body) = match &parsed {
                        Ok(cb) if cb.error.is_none() && cb.code.is_some() => ("200 OK", DONE_PAGE),
                        Ok(_) => ("200 OK", "<p>Sign-in was not completed. Return to arh.</p>"),
                        Err(_) => ("404 Not Found", "not found"),
                    };
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    match parsed {
                        Ok(cb) => break cb,
                        Err(_) => continue, // favicon and other stray requests
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err("timed out waiting for the browser sign-in".into());
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(error) => return Err(format!("sign-in callback: {error}")),
            }
        };
        if callback.state.as_deref() != Some(self.state.as_str()) {
            return Err("sign-in callback state did not match; try again".into());
        }
        if let Some(error) = callback.error {
            return Err(match callback.error_description {
                Some(detail) => format!("sign-in was refused: {error} ({detail})"),
                None => format!("sign-in was refused: {error}"),
            });
        }
        let code = callback.code.ok_or("the callback carried no code")?;
        let client_id = callback
            .client_id
            .ok_or("the callback carried no client_id")?;
        let response = token_request(&[
            ("grant_type", "authorization_code"),
            ("client_id", &client_id),
            ("code", &code),
            ("code_verifier", &self.verifier),
            ("redirect_uri", &self.redirect_uri),
            ("resource", RESOURCE),
        ])?;
        let auth = auth_from_tokens(&response, &client_id, &self.host_id, None)?;
        // The ID token arrived over TLS straight from the token endpoint, which OIDC Core
        // §3.1.3.7 accepts in place of a signature check; the nonce must still match.
        if let Some(id_token) = &auth.id_token {
            let claims = jwt_claims(id_token).unwrap_or(Value::Null);
            if let Some(nonce) = claims.get("nonce").and_then(Value::as_str)
                && nonce != self.nonce
            {
                return Err("the ID token's nonce did not match this sign-in".into());
            }
        }
        Ok(auth)
    }
}

/// Refresh an expiring session. The refresh token rotates: the returned auth must replace the
/// stored one before anything else uses it.
pub fn refresh(auth: &ChatGptAuth) -> Result<ChatGptAuth, String> {
    let response = token_request(&[
        ("grant_type", "refresh_token"),
        ("client_id", &auth.client_id),
        ("refresh_token", &auth.refresh_token),
        ("resource", RESOURCE),
    ])?;
    auth_from_tokens(
        &response,
        &auth.client_id,
        &auth.ext_agent_host_id,
        Some(auth),
    )
}

/// Whether a refresh error means the session is gone and the user must sign in again.
pub fn needs_reauth(error: &str) -> bool {
    [
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    ]
    .iter()
    .any(|code| error.contains(code))
}

/// Revoke the refresh token (sign-out). An empty 200 is success.
pub fn revoke(auth: &ChatGptAuth) -> Result<(), String> {
    let discovery = curl(
        &["-sS", "--fail-with-body", "--max-time", "30", DISCOVERY_URL],
        "",
    )?;
    let endpoint = serde_json::from_str::<Value>(&discovery)
        .ok()
        .and_then(|v| v.get("revocation_endpoint")?.as_str().map(String::from))
        .ok_or("the sign-in server did not advertise a revocation endpoint")?;
    form_post(
        &endpoint,
        &[
            ("token", &auth.refresh_token),
            ("token_type_hint", "refresh_token"),
            ("client_id", &auth.client_id),
        ],
    )
    .map(|_| ())
}

fn token_request(fields: &[(&str, &str)]) -> Result<Value, String> {
    let raw = form_post(TOKEN_URL, fields)?;
    serde_json::from_str(&raw).map_err(|e| format!("token endpoint returned invalid JSON: {e}"))
}

fn form_post(url: &str, fields: &[(&str, &str)]) -> Result<String, String> {
    let mut config = format!("url = {}\n", curl_quote(url));
    for (key, value) in fields {
        config.push_str(&format!(
            "data-urlencode = {}\n",
            curl_quote(&format!("{key}={value}"))
        ));
    }
    curl(
        &["-sS", "--fail-with-body", "--max-time", "60", "-K", "-"],
        &config,
    )
}

fn curl(args: &[&str], stdin: &str) -> Result<String, String> {
    let mut child = Command::new("curl")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn curl: {e}"))?;
    if let Some(mut input) = child.stdin.take() {
        let _ = input.write_all(stdin.as_bytes());
    }
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    let body = String::from_utf8_lossy(&output.stdout).into_owned();
    if output.status.success() {
        Ok(body)
    } else {
        let mut stderr = String::new();
        let _ = (&output.stderr[..]).read_to_string(&mut stderr);
        Err(format!("{} {}", stderr.trim(), body.trim()))
    }
}

fn auth_from_tokens(
    response: &Value,
    client_id: &str,
    host_id: &str,
    previous: Option<&ChatGptAuth>,
) -> Result<ChatGptAuth, String> {
    let text = |key: &str| response.get(key).and_then(Value::as_str).map(String::from);
    let access_token = text("access_token").ok_or("the token response had no access_token")?;
    let refresh_token = text("refresh_token")
        .or_else(|| previous.map(|p| p.refresh_token.clone()))
        .ok_or("the token response had no refresh_token")?;
    let id_token = text("id_token").or_else(|| previous.and_then(|p| p.id_token.clone()));
    let claims = id_token
        .as_deref()
        .and_then(jwt_claims)
        .unwrap_or(Value::Null);
    let scopes: Vec<String> = match text("scope") {
        Some(scope) => scope.split_whitespace().map(String::from).collect(),
        None => previous.map(|p| p.scopes.clone()).unwrap_or_default(),
    };
    Ok(ChatGptAuth {
        email: claims
            .get("email")
            .and_then(Value::as_str)
            .map(String::from)
            .or_else(|| previous.and_then(|p| p.email.clone())),
        subject: claims
            .get("sub")
            .and_then(Value::as_str)
            .map(String::from)
            .or_else(|| previous.and_then(|p| p.subject.clone())),
        plan: plan_type(&claims).or_else(|| previous.and_then(|p| p.plan.clone())),
        client_id: client_id.to_string(),
        ext_agent_host_id: host_id.to_string(),
        id_token,
        access_token,
        refresh_token,
        token_type: text("token_type"),
        expires_in: response
            .get("expires_in")
            .and_then(Value::as_u64)
            .unwrap_or(3_600),
        scopes,
        saved_at: unix_now(),
    })
}

/// A JWT's payload, without verifying the signature (callers decide what they trust it for).
pub fn jwt_claims(token: &str) -> Option<Value> {
    let payload = token.split('.').nth(1)?;
    let bytes = URL_SAFE_NO_PAD.decode(payload.trim_end_matches('=')).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn plan_type(claims: &Value) -> Option<String> {
    claims
        .pointer("/https:~1~1api.openai.com~1auth/chatgpt_plan_type")
        .or_else(|| claims.get("chatgpt_plan_type"))
        .and_then(Value::as_str)
        .map(|plan| {
            let mut chars = plan.chars();
            chars
                .next()
                .map(|c| c.to_uppercase().chain(chars).collect())
                .unwrap_or_default()
        })
}

/// Models the signed-in account may use: `(slug, display name)`, as `/models` lists them.
pub fn list_models(access_token: &str) -> Result<Vec<(String, String)>, String> {
    let config = format!(
        "url = {}\nheader = {}\n",
        curl_quote(&format!("{RESOURCE}/models")),
        curl_quote(&format!("Authorization: Bearer {access_token}"))
    );
    let raw = curl(
        &["-sS", "--fail-with-body", "--max-time", "30", "-K", "-"],
        &config,
    )?;
    let value: Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid /models response: {e}"))?;
    let list = value
        .get("models")
        .or_else(|| value.get("data"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(list
        .iter()
        .filter(|m| {
            m.get("visibility")
                .and_then(Value::as_str)
                .is_none_or(|v| v == "list")
        })
        .filter_map(|m| {
            let slug = m.get("slug").or_else(|| m.get("id"))?.as_str()?.to_string();
            let name = m
                .get("display_name")
                .and_then(Value::as_str)
                .unwrap_or(&slug)
                .to_string();
            Some((slug, name))
        })
        .collect())
}

// ── token source ─────────────────────────────────────────────────────

/// Supplies a fresh access token, refreshing (and persisting the rotated refresh token) when the
/// current one is about to expire. Refreshes are serialized across processes with a lock file,
/// because two processes racing a rotating refresh token would invalidate the session.
pub struct ChatGptTokens {
    pub path: PathBuf,
}

impl ChatGptTokens {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn access_token(&mut self) -> Result<String, String> {
        // Sub-calls inside the sandbox cannot read the token file; the parent may hand them a
        // short-lived access token instead (only when the user allowed sharing).
        if let Ok(token) = std::env::var("ARH_CHATGPT_ACCESS_TOKEN")
            && !token.is_empty()
        {
            return Ok(token);
        }
        let auth = load_auth(&self.path).ok_or("not signed in to ChatGPT: run /login in arh")?;
        if !auth.plan_usage() {
            return Err(format!(
                "ChatGPT plan usage was not granted for {}; run /login again and allow it",
                auth.account_label()
            ));
        }
        if !auth.needs_refresh(unix_now()) {
            return Ok(auth.access_token);
        }
        let _lock = RefreshLock::acquire(&self.path.with_extension("lock"))?;
        // Another process may have refreshed while we waited for the lock.
        let auth = load_auth(&self.path).ok_or("the ChatGPT sign-in disappeared")?;
        if !auth.needs_refresh(unix_now()) {
            return Ok(auth.access_token);
        }
        match refresh(&auth) {
            Ok(fresh) => {
                write_private(&self.path, &fresh)?;
                Ok(fresh.access_token)
            }
            Err(error) if needs_reauth(&error) => {
                let _ = std::fs::remove_file(&self.path);
                Err("the ChatGPT session expired or was revoked: run /login again".into())
            }
            Err(error) => Err(format!("refresh the ChatGPT session: {error}")),
        }
    }
}

struct RefreshLock(PathBuf);

impl RefreshLock {
    fn acquire(path: &Path) -> Result<Self, String> {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
            {
                Ok(_) => return Ok(Self(path.to_path_buf())),
                Err(_) if Instant::now() < deadline => {
                    // A lock older than a minute belongs to a crashed process.
                    let stale = std::fs::metadata(path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .is_some_and(|age| age > Duration::from_secs(60));
                    if stale {
                        let _ = std::fs::remove_file(path);
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(error) => return Err(format!("lock {}: {error}", path.display())),
            }
        }
    }
}

impl Drop for RefreshLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_challenge_matches_rfc7636_example() {
        assert_eq!(
            code_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn authorize_url_carries_the_documented_parameters() {
        let identity = HostIdentity {
            ext_agent_host_id: "urn:uuid:00000000-0000-4000-8000-000000000000".into(),
            client_id: None,
        };
        let login = begin_login(&identity, "arh", None).unwrap();
        assert!(login.url.starts_with(AUTHORIZE_URL));
        for needle in [
            "client_id=dynamic_agent_client",
            "agent_name_hint=arh",
            "response_type=code",
            "code_challenge_method=S256",
            "scope=openid%20profile%20email%20offline_access%20resource.invoke%20chatgpt.tokens.use.direct",
            "resource=https%3A%2F%2Fapi.openai.com%2Fv1",
            "ext_agent_host_id=urn%3Auuid%3A",
            "redirect_uri=http%3A%2F%2F127.0.0.1%3A",
        ] {
            assert!(
                login.url.contains(needle),
                "{needle} missing from {}",
                login.url
            );
        }
        // Re-authorization uses the issued client and no name hint.
        let again = HostIdentity {
            client_id: Some("client_abc".into()),
            ..identity
        };
        drop(login);
        let login = begin_login(&again, "arh", Some("a@b.c")).unwrap();
        assert!(login.url.contains("client_id=client_abc"));
        assert!(!login.url.contains("agent_name_hint"));
        assert!(login.url.contains("login_hint=a%40b.c"));
    }

    #[test]
    fn parses_callbacks_and_errors() {
        let cb = parse_callback(
            "GET /auth/callback?code=abc%2F1&scope=x&state=s1&client_id=cid HTTP/1.1",
        )
        .unwrap();
        assert_eq!(cb.code.as_deref(), Some("abc/1"));
        assert_eq!(cb.state.as_deref(), Some("s1"));
        assert_eq!(cb.client_id.as_deref(), Some("cid"));
        let denied =
            parse_callback("GET /auth/callback?error=access_denied&state=s1 HTTP/1.1").unwrap();
        assert_eq!(denied.error.as_deref(), Some("access_denied"));
        assert!(parse_callback("GET /favicon.ico HTTP/1.1").is_err());
        // Never panics on odd escapes, multi-byte text, or a trailing '%'.
        let odd =
            parse_callback("GET /auth/callback?code=%E2%9C%93%zz%é%&state=%2 HTTP/1.1").unwrap();
        assert_eq!(odd.code.as_deref(), Some("✓%zz%é%"));
    }

    #[test]
    fn token_responses_become_a_session_with_plan_scope_and_claims() {
        let claims = URL_SAFE_NO_PAD.encode(
            r#"{"email":"a@b.c","sub":"user-1","https://api.openai.com/auth":{"chatgpt_plan_type":"plus"}}"#,
        );
        let response = serde_json::json!({
            "access_token": "at", "refresh_token": "rt", "id_token": format!("h.{claims}.s"),
            "token_type": "Bearer", "expires_in": 3600,
            "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
        });
        let auth = auth_from_tokens(&response, "cid", "host", None).unwrap();
        assert!(auth.plan_usage());
        assert_eq!(auth.account_label(), "a@b.c (Plus)");
        assert!(
            !format!("{auth:?}").contains("rt"),
            "Debug must not print tokens"
        );
        assert!(!auth.needs_refresh(auth.saved_at));
        assert!(auth.needs_refresh(auth.saved_at + 3_500));
        // A refresh without a new id_token keeps the identity.
        let rotated =
            serde_json::json!({"access_token": "at2", "refresh_token": "rt2", "expires_in": 3600});
        let next = auth_from_tokens(&rotated, "cid", "host", Some(&auth)).unwrap();
        assert_eq!(next.refresh_token, "rt2");
        assert_eq!(next.email.as_deref(), Some("a@b.c"));
        assert!(next.plan_usage());
        assert!(needs_reauth("{\"error\":\"refresh_token_reused\"}"));
    }

    #[test]
    fn host_identity_is_created_once_and_private() {
        let dir = std::env::temp_dir().join(crate::model::new_id("siwc"));
        let path = dir.join("host.json");
        let first = host_identity(&path).unwrap();
        assert!(first.ext_agent_host_id.starts_with("urn:uuid:"));
        assert_eq!(host_identity(&path).unwrap(), first);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
