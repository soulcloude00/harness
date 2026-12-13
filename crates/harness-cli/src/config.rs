//! User configuration (`~/.config/arh/config.json`) and data directories.
//!
//! The file can hold an API key, so it is written with owner-only permissions and never lives in
//! a repository.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Stored keys by endpoint name, so switching endpoints never sends one provider's key to
    /// another. Kept in a separate file (`keys.json`) that sandboxed agent processes cannot
    /// read; never written to `config.json`.
    #[serde(default, skip_serializing)]
    pub keys: BTreeMap<String, String>,
    /// Let `arh -p` sub-calls made from inside the agent's sandbox use the stored key for this
    /// endpoint (the key is then visible to the agent's shell). Off by default.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub share_key_with_subcalls: bool,
    /// Default approval mode for the TUI: ask, auto, or never.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approve: Option<String>,
    /// Interactive UI preferences.
    #[serde(default, skip_serializing_if = "UiConfig::is_default")]
    pub ui: UiConfig,
    /// Active harness per `endpoint/model` (a preset name or a config file). `/improve` writes
    /// here when it adopts a better harness, so improvements are kept per model.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub harness: BTreeMap<String, String>,
    /// Only an automatic adoption can create an undo point.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub previous_harness: BTreeMap<String, HarnessUndo>,
    /// Reasoning effort per `endpoint/model` (unset: the provider's default).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub effort: BTreeMap<String, String>,
    /// Pinned models (`endpoint/model`), cycled with alt+n.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned: Vec<String>,
    /// Most recently used models (`endpoint/model`), newest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent: Vec<String>,
    /// Fusion: a cheaper `endpoint/model` that `arh -p` sub-calls run on, so the lead model
    /// makes decisions and the sidekick does the legwork.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidekick: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HarnessUndo {
    pub installed: String,
    pub previous: String,
}

/// Effort levels, lowest first.
pub const EFFORTS: &[&str] = &["off", "low", "medium", "high", "xhigh", "max"];

impl UserConfig {
    pub fn adopt_harness(&mut self, key: String, previous: String, installed: String) {
        self.harness.insert(key.clone(), installed.clone());
        self.previous_harness.insert(
            key,
            HarnessUndo {
                installed,
                previous,
            },
        );
    }

    pub fn undo_harness(&mut self, key: &str, active: &str) -> Result<String, String> {
        let undo = self
            .previous_harness
            .get(key)
            .ok_or("no automatic adoption to undo for this model")?;
        if undo.installed != active || self.harness.get(key) != Some(&undo.installed) {
            return Err("the active harness has changed since the last adoption".into());
        }
        harness_core::HarnessConfig::load(&undo.previous)?;
        let previous = undo.previous.clone();
        self.harness.insert(key.to_owned(), previous.clone());
        self.previous_harness.remove(key);
        Ok(previous)
    }

    /// Record a model as just used (front of the recent list, at most 6).
    pub fn touch_recent(&mut self, key: &str) {
        self.recent.retain(|entry| entry != key);
        self.recent.insert(0, key.to_string());
        self.recent.truncate(6);
    }
}

/// The key the active harness is stored under.
pub fn harness_key(endpoint: &str, model: &str) -> String {
    format!("{endpoint}/{model}")
}

/// Where adopted harness configs live.
pub fn harness_dir() -> PathBuf {
    data_dir().join("harness")
}

/// Search state for one model's self-improvement.
pub fn evolve_store(endpoint: &str, model: &str) -> PathBuf {
    let slug: String = harness_key(endpoint, model)
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect();
    data_dir().join("evolve").join(slug)
}

/// Interactive UI preferences (`/settings` in the TUI).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UiConfig {
    /// Colour scheme for the interactive terminal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theme: Option<String>,
    /// The introductory tips have been used or dismissed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub onboarded: bool,
    /// Tool call display: full, compact, or hidden.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<String>,
    /// Spinners, shimmer, and completion flashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub animations: Option<bool>,
    /// Reveal streamed text at a steady pace instead of in network-sized bursts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth_streaming: Option<bool>,
    /// Capture the mouse for wheel scrolling and in-app selection (false: the terminal's own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouse: Option<bool>,
    /// Show context and navigation in wide terminals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub panels: Option<bool>,
}

impl UiConfig {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn config_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".config"))
        .join("arh")
}

pub fn data_dir() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local").join("share"))
        .join("arh")
}

pub fn sessions_dir() -> PathBuf {
    data_dir().join("sessions")
}

/// One directory per workspace: its saved sessions, which are also its memory archive.
pub fn project_sessions(root: &std::path::Path) -> PathBuf {
    let slug: String = root
        .to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    sessions_dir().join(slug.trim_matches('-'))
}

pub fn config_path() -> PathBuf {
    config_dir().join("config.json")
}

impl UserConfig {
    /// The stored key for `endpoint`, if any.
    pub fn key_for(&self, endpoint: &str) -> Option<String> {
        self.keys.get(endpoint).cloned().or_else(|| {
            (self.endpoint.as_deref() == Some(endpoint))
                .then(|| self.api_key.clone())
                .flatten()
        })
    }
}

/// Where stored API keys live: separate from settings, so the sandbox can deny it alone.
pub fn keys_path() -> PathBuf {
    config_dir().join("keys.json")
}

/// The ChatGPT sign-in (tokens; mode 0600).
/// The home folder for user-level skills and hooks (`~/.claude/…`). Tests get none, so they
/// never read the developer's home.
pub fn user_home() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    std::env::var_os("HOME").map(PathBuf::from)
}

pub fn chatgpt_auth_path() -> PathBuf {
    config_dir().join("chatgpt.json")
}

/// This machine's Sign in with ChatGPT identity (host id and issued client id).
pub fn chatgpt_host_path() -> PathBuf {
    config_dir().join("chatgpt-host.json")
}

/// Files sandboxed commands must never read.
pub fn secret_paths() -> Vec<PathBuf> {
    vec![keys_path(), chatgpt_auth_path()]
}

/// Point a `chatgpt` endpoint at the stored sign-in.
pub fn attach_chatgpt(spec: &mut harness_core::EndpointSpec) {
    if spec.protocol == harness_core::Protocol::ChatGpt && spec.chatgpt_auth.is_none() {
        spec.chatgpt_auth = Some(chatgpt_auth_path());
    }
}

/// Load the config; a missing or unreadable file is an empty config.
pub fn load() -> UserConfig {
    load_from(&config_dir())
}

pub fn save(config: &UserConfig) -> Result<PathBuf, String> {
    save_to(&config_dir(), config)
}

fn load_from(dir: &std::path::Path) -> UserConfig {
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
    let mut config: UserConfig = serde_json::from_str(&text).unwrap_or_default();
    // Older files kept keys inside config.json; pick them up so `save` can move them out.
    let legacy: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    if let Some(keys) = legacy.get("keys").and_then(|k| k.as_object()) {
        for (endpoint, key) in keys {
            if let Some(key) = key.as_str() {
                config.keys.insert(endpoint.clone(), key.to_string());
            }
        }
    }
    if let (Some(endpoint), Some(key)) = (config.endpoint.clone(), config.api_key.take()) {
        config.keys.entry(endpoint).or_insert(key);
    }
    if let Ok(text) = std::fs::read_to_string(dir.join("keys.json"))
        && let Ok(keys) = serde_json::from_str::<BTreeMap<String, String>>(&text)
    {
        config.keys.extend(keys);
    }
    config
}

/// True when config.json still holds keys from an older version (they move on next save).
pub fn has_legacy_keys() -> bool {
    std::fs::read_to_string(config_path())
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|value| value.get("keys").is_some() || value.get("api_key").is_some())
}

fn save_to(dir: &std::path::Path, config: &UserConfig) -> Result<PathBuf, String> {
    let path = dir.join("config.json");
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    // Keys first, owner-only, in their own file.
    let keys_file = dir.join("keys.json");
    if config.keys.is_empty() {
        let _ = std::fs::remove_file(&keys_file);
    } else {
        let keys = serde_json::to_string_pretty(&config.keys).map_err(|e| e.to_string())?;
        write_private(&keys_file, &(keys + "\n"))?;
    }
    let mut settings = config.clone();
    settings.api_key = None;
    let text =
        serde_json::to_string_pretty(&settings).map_err(|e| format!("encode config: {e}"))?;
    // A failed save must leave the user's last working harness pointer intact.
    let temp = dir.join(harness_core::new_id(".settings"));
    write_private(&temp, &(text + "\n"))?;
    std::fs::rename(&temp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&temp);
        format!("save {}: {e}", path.display())
    })?;
    Ok(path)
}

/// Write a file readable only by its owner, created with that mode (no window where it is
/// world-readable).
fn write_private(path: &std::path::Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod {}: {e}", path.display()))?;
    }
    file.write_all(text.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))
}

/// Move keys out of config.json written by older versions.
pub fn migrate() {
    if has_legacy_keys() {
        let _ = save(&load());
    }
}

/// Human-readable config with the key redacted.
pub fn describe(config: &UserConfig) -> String {
    let field = |name: &str, value: &Option<String>| {
        format!("{name:<12} {}\n", value.as_deref().unwrap_or("(default)"))
    };
    let mut out = format!("config: {}\n", config_path().display());
    out.push_str(&field("endpoint", &config.endpoint));
    out.push_str(&field("base_url", &config.base_url));
    out.push_str(&field("model", &config.model));
    out.push_str(&field("api_key_env", &config.api_key_env));
    out.push_str(&format!(
        "{:<12} {}\n",
        "api_key",
        if config.keys.is_empty() && config.api_key.is_none() {
            "(none)".to_string()
        } else {
            let names: Vec<&str> = config.keys.keys().map(String::as_str).collect();
            format!("stored for {} (redacted)", names.join(", "))
        }
    ));
    out.push_str(&field("approve", &config.approve));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_is_per_model_persistent_and_only_applies_to_the_adopted_harness() {
        let dir = std::env::temp_dir().join(harness_core::new_id("arh-undo"));
        let mut settings = UserConfig::default();
        let key = "local/a";
        settings.adopt_harness(key.into(), "guided".into(), "candidate".into());
        settings.harness.insert("local/b".into(), "flow".into());
        save_to(&dir, &settings).unwrap();
        let mut saved = load_from(&dir);
        assert!(saved.undo_harness("local/b", "flow").is_err());
        assert!(saved.undo_harness(key, "manual").is_err());
        assert_eq!(saved.harness[key], "candidate");
        assert_eq!(saved.undo_harness(key, "candidate").unwrap(), "guided");
        assert_eq!(saved.harness["local/b"], "flow");
        assert!(saved.undo_harness(key, "guided").is_err());
        save_to(&dir, &saved).unwrap();
        assert_eq!(load_from(&dir).harness[key], "guided");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn keys_never_land_in_config_json() {
        let dir = std::env::temp_dir().join(format!("arh-cfg-{}", harness_core::new_id("t")));
        std::fs::create_dir_all(&dir).unwrap();
        // A config from an older version with the key inline.
        std::fs::write(
            dir.join("config.json"),
            r#"{"endpoint":"local","model":"m","keys":{"local":"sekrit"}}"#,
        )
        .unwrap();
        let loaded = load_from(&dir);
        assert_eq!(loaded.key_for("local").as_deref(), Some("sekrit"));
        save_to(&dir, &loaded).unwrap();
        let settings = std::fs::read_to_string(dir.join("config.json")).unwrap();
        assert!(!settings.contains("sekrit"), "{settings}");
        let keys = std::fs::read_to_string(dir.join("keys.json")).unwrap();
        assert!(keys.contains("sekrit"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.join("keys.json"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // Round trip keeps the key.
        assert_eq!(load_from(&dir).key_for("local").as_deref(), Some("sekrit"));
    }
}
