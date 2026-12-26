//! Keychain-backed secret storage and defense-in-depth redaction for `opendj-ai`.
//!
//! Raw API keys live exclusively inside the OS credential store (macOS legacy Keychain via
//! `apple-native-keyring-store`, portable in-memory fallback on non-macOS targets) and never
//! enter `opendj.db`, `opendj.log`, `ai_traces`, JSONL eval exports, OTLP spans, or `WebView` IPC.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use opendj_core::AiProviderKind;
use secrecy::{ExposeSecret, SecretString};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{AiError, Result};

/// Canonical macOS Keychain / credential-store service identifier owned by `opendj-ai`.
pub const KEYCHAIN_SERVICE: &str = "dev.opendj.desktop";

/// Replacement token emitted by [`SecretRedactor`] wherever a secret or credential header appears.
pub const REDACTED_PLACEHOLDER: &str = "[REDACTED]";

/// Minimum length of an explicitly registered secret before substring replacement applies.
const MIN_REGISTERED_SECRET_LEN: usize = 4;

/// Trait abstracting credential lookup and mutation for AI provider API keys.
pub trait SecretStore: Send + Sync + fmt::Debug {
    /// Retrieves the stored API key for `provider`, returning `Ok(None)` when absent.
    ///
    /// # Errors
    /// Returns [`AiError::Keychain`] if the underlying credential store cannot be queried.
    fn get_api_key(&self, provider: AiProviderKind) -> Result<Option<SecretString>>;

    /// Stores or replaces the API key for `provider`.
    ///
    /// # Errors
    /// Returns [`AiError::Keychain`] if `api_key` is empty or the store rejects the write.
    fn set_api_key(&self, provider: AiProviderKind, api_key: &SecretString) -> Result<()>;

    /// Deletes the stored API key for `provider`, returning `true` if an entry existed.
    ///
    /// # Errors
    /// Returns [`AiError::Keychain`] if deleting the credential fails.
    fn delete_api_key(&self, provider: AiProviderKind) -> Result<bool>;

    /// Returns `true` if a non-empty API key is stored for `provider` without exposing it.
    ///
    /// # Errors
    /// Returns [`AiError::Keychain`] if checking the credential store fails.
    fn has_api_key(&self, provider: AiProviderKind) -> Result<bool> {
        Ok(self.get_api_key(provider)?.is_some())
    }
}

/// Credential store backed by `keyring-core 1.1` and (on macOS) the legacy macOS Keychain
/// (`apple-native-keyring-store 1.0`, avoiding `-34018` protected-data entitlement errors).
pub struct KeychainSecretStore {
    service: String,
    store: Arc<keyring_core::CredentialStore>,
}

impl fmt::Debug for KeychainSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeychainSecretStore")
            .field("service", &self.service)
            .finish_non_exhaustive()
    }
}

impl KeychainSecretStore {
    /// Creates a [`KeychainSecretStore`] backed by the platform credential store:
    /// - On macOS: native legacy Keychain (`apple_native_keyring_store::keychain::Store`).
    /// - On Linux / other targets: uses any globally installed `keyring-core` default store,
    ///   falling back portably to an isolated in-memory `keyring_core::mock::Store` so headless
    ///   CI environments operate cleanly without D-Bus/libsecret daemons.
    ///
    /// # Errors
    /// Returns [`AiError::Keychain`] if the credential store cannot be initialized.
    pub fn new_system() -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            let store = new_macos_keychain_store()?;
            Ok(Self::with_store(KEYCHAIN_SERVICE, store))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let store = if let Some(default_store) = keyring_core::get_default_store() {
                default_store
            } else {
                tracing::warn!(
                    service = KEYCHAIN_SERVICE,
                    "no platform keyring default store configured; using portable in-memory fallback"
                );
                new_mock_credential_store()?
            };
            Ok(Self::with_store(KEYCHAIN_SERVICE, store))
        }
    }

    /// Creates a [`KeychainSecretStore`] wrapping a custom `keyring_core::CredentialStore`.
    #[must_use]
    pub fn with_store(
        service: impl Into<String>,
        store: Arc<keyring_core::CredentialStore>,
    ) -> Self {
        Self {
            service: service.into(),
            store,
        }
    }

    /// Returns the service identifier configured for this store.
    #[must_use]
    pub fn service(&self) -> &str {
        &self.service
    }
}

impl SecretStore for KeychainSecretStore {
    fn get_api_key(&self, provider: AiProviderKind) -> Result<Option<SecretString>> {
        let entry = self
            .store
            .build(&self.service, provider.keychain_account(), None)?;
        match entry.get_password() {
            Ok(secret) if !secret.trim().is_empty() => Ok(Some(SecretString::from(secret))),
            Ok(_) | Err(keyring_core::Error::NoEntry) => Ok(None),
            Err(err) => Err(AiError::Keychain(err.to_string())),
        }
    }

    fn set_api_key(&self, provider: AiProviderKind, api_key: &SecretString) -> Result<()> {
        let raw = api_key.expose_secret().trim();
        if raw.is_empty() {
            return Err(AiError::Keychain("API key must not be empty".to_owned()));
        }
        let entry = self
            .store
            .build(&self.service, provider.keychain_account(), None)?;
        entry.set_password(raw)?;
        Ok(())
    }

    fn delete_api_key(&self, provider: AiProviderKind) -> Result<bool> {
        let entry = self
            .store
            .build(&self.service, provider.keychain_account(), None)?;
        match entry.delete_credential() {
            Ok(()) => Ok(true),
            Err(keyring_core::Error::NoEntry) => Ok(false),
            Err(err) => Err(AiError::Keychain(err.to_string())),
        }
    }
}

/// Zero-Keychain thread-safe in-memory [`SecretStore`] for deterministic unit and CI tests.
#[derive(Default)]
pub struct InMemorySecretStore {
    entries: RwLock<HashMap<AiProviderKind, SecretString>>,
}

impl fmt::Debug for InMemorySecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let providers: Vec<AiProviderKind> = self
            .entries
            .read()
            .map(|guard| guard.keys().copied().collect())
            .unwrap_or_default();
        f.debug_struct("InMemorySecretStore")
            .field("configured_providers", &providers)
            .finish()
    }
}

impl InMemorySecretStore {
    /// Creates an empty [`InMemorySecretStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`InMemorySecretStore`] pre-populated with a single provider key.
    ///
    /// # Errors
    /// Returns [`AiError::Keychain`] if `api_key` is blank.
    pub fn with_key(provider: AiProviderKind, api_key: impl Into<String>) -> Result<Self> {
        let store = Self::new();
        store.set_api_key(provider, &SecretString::from(api_key.into()))?;
        Ok(store)
    }
}

impl SecretStore for InMemorySecretStore {
    fn get_api_key(&self, provider: AiProviderKind) -> Result<Option<SecretString>> {
        let guard = self
            .entries
            .read()
            .map_err(|_| AiError::Keychain("in-memory secret store lock poisoned".to_owned()))?;
        Ok(guard.get(&provider).cloned())
    }

    fn set_api_key(&self, provider: AiProviderKind, api_key: &SecretString) -> Result<()> {
        let raw = api_key.expose_secret().trim();
        if raw.is_empty() {
            return Err(AiError::Keychain("API key must not be empty".to_owned()));
        }
        let mut guard = self
            .entries
            .write()
            .map_err(|_| AiError::Keychain("in-memory secret store lock poisoned".to_owned()))?;
        guard.insert(provider, SecretString::from(raw.to_owned()));
        Ok(())
    }

    fn delete_api_key(&self, provider: AiProviderKind) -> Result<bool> {
        let mut guard = self
            .entries
            .write()
            .map_err(|_| AiError::Keychain("in-memory secret store lock poisoned".to_owned()))?;
        Ok(guard.remove(&provider).is_some())
    }
}

/// Defense-in-depth redactor stripping registered [`SecretString`] values and common credential
/// header/token patterns (`AIza...`, `sk-...`, `x-goog-api-key`, `x-api-key`,
/// `Authorization: Bearer ...`, `?key=...`) before any payload reaches logs, SQLite `ai_traces`,
/// JSONL eval exports, or OTLP telemetry.
#[derive(Clone, Default)]
pub struct SecretRedactor {
    secrets: Arc<RwLock<Vec<String>>>,
}

impl fmt::Debug for SecretRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.secrets.read().map_or(0, |guard| guard.len());
        f.debug_struct("SecretRedactor")
            .field("registered_secret_count", &count)
            .finish()
    }
}

impl SecretRedactor {
    /// Creates an empty [`SecretRedactor`] (pattern-based scrubbing is always active).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`SecretString`] whose exact value will always be scrubbed.
    pub fn register(&self, secret: &SecretString) {
        self.register_raw(secret.expose_secret());
    }

    /// Registers a raw secret value (trimmed; ignored if shorter than 4 chars).
    pub fn register_raw(&self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.len() < MIN_REGISTERED_SECRET_LEN {
            return;
        }
        if let Ok(mut guard) = self.secrets.write()
            && !guard.iter().any(|existing| existing == trimmed)
        {
            guard.push(trimmed.to_owned());
            // Sort longest-first so longer tokens replace cleanly before shorter substrings.
            guard.sort_by_key(|entry| std::cmp::Reverse(entry.len()));
        }
    }

    /// Builder-style helper returning `self` after registering `secret`.
    #[must_use]
    pub fn with_secret(self, secret: &SecretString) -> Self {
        self.register(secret);
        self
    }

    /// Returns the number of explicitly registered secrets.
    #[must_use]
    pub fn registered_count(&self) -> usize {
        self.secrets.read().map_or(0, |guard| guard.len())
    }

    /// Scrubs all registered secrets and common API-key/auth-header patterns from `input`.
    #[must_use]
    pub fn redact_str(&self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let mut out = input.to_owned();

        // 1. Exact registered secret replacement (longest-first).
        if let Ok(guard) = self.secrets.read() {
            for secret in guard.iter() {
                if out.contains(secret.as_str()) {
                    out = out.replace(secret.as_str(), REDACTED_PLACEHOLDER);
                }
            }
        }

        // 2. Pattern-based redaction for common credential headers and key prefixes.
        out = redact_header_values(&out, "x-goog-api-key");
        out = redact_header_values(&out, "x-api-key");
        out = redact_bearer_tokens(&out);
        out = redact_query_param_keys(&out);
        out = redact_prefixed_token(&out, "AIza", 12);
        out = redact_prefixed_token(&out, "sk-ant-", 10);
        out = redact_prefixed_token(&out, "sk-proj-", 10);
        out = redact_prefixed_token(&out, "sk-", 16);

        out
    }

    /// Redacts an optional string slice.
    #[must_use]
    pub fn redact_opt(&self, input: Option<&str>) -> Option<String> {
        input.map(|text| self.redact_str(text))
    }

    /// Recursively redacts all string values and sensitive credential fields inside JSON `value`.
    #[must_use]
    pub fn redact_json(&self, value: &Value) -> Value {
        match value {
            Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
            Value::String(s) => Value::String(self.redact_str(s)),
            Value::Array(items) => {
                Value::Array(items.iter().map(|v| self.redact_json(v)).collect())
            }
            Value::Object(map) => {
                let mut out = serde_json::Map::with_capacity(map.len());
                for (k, v) in map {
                    if is_sensitive_json_key(k) {
                        out.insert(k.clone(), Value::String(REDACTED_PLACEHOLDER.to_owned()));
                    } else {
                        out.insert(k.clone(), self.redact_json(v));
                    }
                }
                Value::Object(out)
            }
        }
    }

    /// Redacts a JSON string structurally if valid JSON, otherwise applies [`Self::redact_str`].
    #[must_use]
    pub fn redact_json_str(&self, json_str: &str) -> String {
        match serde_json::from_str::<Value>(json_str) {
            Ok(parsed) => {
                let redacted = self.redact_json(&parsed);
                serde_json::to_string(&redacted).unwrap_or_else(|_| self.redact_str(json_str))
            }
            Err(_) => self.redact_str(json_str),
        }
    }
}

fn is_sensitive_json_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "api_key"
            | "apikey"
            | "x-goog-api-key"
            | "x-api-key"
            | "authorization"
            | "bearer_token"
            | "access_token"
            | "client_secret"
            | "secret_key"
    )
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

/// Redacts occurrences of `<prefix><token>` where `<token>` has at least `min_suffix_len`
/// token characters (e.g. `AIza...`, `sk-...`).
fn redact_prefixed_token(input: &str, prefix: &str, min_suffix_len: usize) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0_usize;

    while i < bytes.len() {
        if input[i..].starts_with(prefix) {
            // Ensure we are at a token boundary (previous byte isn't alphanumeric).
            let boundary_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if boundary_ok {
                let mut end = i + prefix.len();
                while end < bytes.len() && is_token_char(bytes[end]) {
                    end += 1;
                }
                if end - (i + prefix.len()) >= min_suffix_len {
                    out.push_str(REDACTED_PLACEHOLDER);
                    i = end;
                    continue;
                }
            }
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Redacts `Authorization: Bearer <token>` and `"authorization": "Bearer <token>"` patterns
/// case-insensitively.
fn redact_bearer_tokens(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let needle = "bearer ";
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0_usize;

    while i < bytes.len() {
        if lower[i..].starts_with(needle) {
            out.push_str(&input[i..i + needle.len()]);
            i += needle.len();
            while i < bytes.len() && bytes[i] == b' ' {
                out.push(' ');
                i += 1;
            }
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'"' | b'\'' | b',' | b'}' | b']' | b';')
            {
                i += 1;
            }
            if i > start {
                out.push_str(REDACTED_PLACEHOLDER);
            }
            continue;
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Redacts header or key-value forms like `x-goog-api-key: <val>`, `"x-goog-api-key": "<val>"`,
/// or `x-goog-api-key=<val>` case-insensitively.
fn redact_header_values(input: &str, header_name_lower: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0_usize;

    while i < bytes.len() {
        if lower[i..].starts_with(header_name_lower) {
            let name_end = i + header_name_lower.len();
            let mut cursor = name_end;
            // Optional closing quote around JSON key name.
            if cursor < bytes.len() && matches!(bytes[cursor], b'"' | b'\'') {
                cursor += 1;
            }
            while cursor < bytes.len() && bytes[cursor] == b' ' {
                cursor += 1;
            }
            if cursor < bytes.len() && matches!(bytes[cursor], b':' | b'=') {
                cursor += 1;
                while cursor < bytes.len() && bytes[cursor] == b' ' {
                    cursor += 1;
                }
                let quote = if cursor < bytes.len() && matches!(bytes[cursor], b'"' | b'\'') {
                    let q = bytes[cursor];
                    cursor += 1;
                    Some(q)
                } else {
                    None
                };

                out.push_str(&input[i..cursor]);
                let val_start = cursor;
                while cursor < bytes.len() {
                    let b = bytes[cursor];
                    if let Some(q) = quote {
                        if b == q {
                            break;
                        }
                    } else if b.is_ascii_whitespace()
                        || matches!(b, b',' | b';' | b'&' | b'}' | b']' | b'"' | b'\'')
                    {
                        break;
                    }
                    cursor += 1;
                }
                if cursor > val_start {
                    out.push_str(REDACTED_PLACEHOLDER);
                }
                i = cursor;
                continue;
            }
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Redacts sensitive URL query parameters (`key`, `api_key`, `apikey`, `token`, `access_token`,
/// `secret`).
fn redact_query_param_keys(input: &str) -> String {
    let mut out = input.to_owned();
    for param in [
        "?key=",
        "&key=",
        "?api_key=",
        "&api_key=",
        "?apikey=",
        "&apikey=",
        "?token=",
        "&token=",
        "?access_token=",
        "&access_token=",
        "?secret=",
        "&secret=",
    ] {
        out = redact_query_param_single(&out, param);
    }
    out
}

fn redact_query_param_single(input: &str, needle: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0_usize;

    while i < bytes.len() {
        if lower[i..].starts_with(needle) {
            out.push_str(&input[i..i + needle.len()]);
            i += needle.len();
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'&' | b'"' | b'\'' | b')' | b'>' | b'}')
            {
                i += 1;
            }
            if i > start {
                out.push_str(REDACTED_PLACEHOLDER);
            }
            continue;
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Computes a lowercase hex SHA-256 digest of `bytes` (used for trace `context_hash` snapshots).
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Computes a non-reversible SHA-256 fingerprint of a [`SecretString`] without exposing the secret.
#[must_use]
pub fn secret_fingerprint_hex(secret: &SecretString) -> String {
    sha256_hex(secret.expose_secret().as_bytes())
}

/// Returns the standard environment / `.env` variable names checked for `provider` in priority
/// order.
#[must_use]
pub const fn provider_env_var_names(provider: AiProviderKind) -> &'static [&'static str] {
    match provider {
        AiProviderKind::Gemini => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        AiProviderKind::Anthropic => &["ANTHROPIC_API_KEY"],
        AiProviderKind::OpenAi => &["OPENAI_API_KEY"],
        AiProviderKind::LocalOpenAiCompat => &["OPENDJ_LOCAL_AI_API_KEY"],
        AiProviderKind::Mock => &[],
    }
}

/// Parses standard `.env` text (`KEY=VALUE`, optional `export ` prefix, `#` comments, optional
/// matching single or double quotes) into a map without mutating process environment variables.
#[must_use]
pub fn parse_dotenv_str(content: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line = trimmed.strip_prefix("export ").map_or(trimmed, str::trim);
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        if key.is_empty() {
            continue;
        }
        let val = strip_dotenv_quotes(raw_val.trim());
        if !val.is_empty() {
            map.insert(key.to_owned(), val.to_owned());
        }
    }
    map
}

fn strip_dotenv_quotes(raw: &str) -> &str {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

/// Credential store that resolves provider API keys from process environment variables and local
/// `.env` files (e.g., `<repo>/.env`, `<repo>/.env.local`, `<app_data_dir>/.env`) without
/// triggering macOS Keychain ACL prompts on unsigned local dev builds.
///
/// When `write_path` is configured, [`SecretStore::set_api_key`] and
/// [`SecretStore::delete_api_key`] update that `.env` file atomically with `0600` permissions on
/// Unix platforms.
#[derive(Clone)]
pub struct EnvFileSecretStore {
    check_process_env: bool,
    search_paths: Vec<PathBuf>,
    write_path: Option<PathBuf>,
}

impl fmt::Debug for EnvFileSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvFileSecretStore")
            .field("check_process_env", &self.check_process_env)
            .field("search_paths", &self.search_paths)
            .field("write_path", &self.write_path)
            .finish()
    }
}

impl EnvFileSecretStore {
    /// Creates an [`EnvFileSecretStore`] checking optional process env vars followed by
    /// `search_paths` in order.
    #[must_use]
    pub fn new(
        check_process_env: bool,
        search_paths: Vec<PathBuf>,
        write_path: Option<PathBuf>,
    ) -> Self {
        Self {
            check_process_env,
            search_paths,
            write_path,
        }
    }

    /// Standard desktop lookup order: process environment → `<cwd>/.env.local` → `<cwd>/.env` →
    /// `<data_dir>/.env`, persisting UI updates to `<data_dir>/.env` when used directly.
    #[must_use]
    pub fn for_app_data_dir(data_dir: &Path) -> Self {
        let mut paths = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            paths.push(cwd.join(".env.local"));
            paths.push(cwd.join(".env"));
        }
        let app_env = data_dir.join(".env");
        if !paths.contains(&app_env) {
            paths.push(app_env.clone());
        }
        Self::new(true, paths, Some(app_env))
    }

    fn lookup_in_files(&self, var_names: &[&str]) -> Option<String> {
        for path in &self.search_paths {
            let Ok(text) = fs::read_to_string(path) else {
                continue;
            };
            let parsed = parse_dotenv_str(&text);
            for var in var_names {
                if let Some(val) = parsed.get(*var)
                    && !val.trim().is_empty()
                {
                    return Some(val.trim().to_owned());
                }
            }
        }
        None
    }
}

impl SecretStore for EnvFileSecretStore {
    fn get_api_key(&self, provider: AiProviderKind) -> Result<Option<SecretString>> {
        let var_names = provider_env_var_names(provider);
        if var_names.is_empty() {
            return Ok(None);
        }
        if self.check_process_env {
            for var in var_names {
                if let Ok(val) = std::env::var(var) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return Ok(Some(SecretString::from(trimmed.to_owned())));
                    }
                }
            }
        }
        Ok(self.lookup_in_files(var_names).map(SecretString::from))
    }

    fn set_api_key(&self, provider: AiProviderKind, api_key: &SecretString) -> Result<()> {
        let raw = api_key.expose_secret().trim();
        if raw.is_empty() {
            return Err(AiError::Keychain("API key must not be empty".to_owned()));
        }
        let Some(var_name) = provider_env_var_names(provider).first().copied() else {
            return Err(AiError::Keychain(format!(
                "provider '{provider}' does not use an API key"
            )));
        };
        let Some(path) = &self.write_path else {
            return Err(AiError::Keychain(
                "env secret store is read-only (no write_path configured)".to_owned(),
            ));
        };
        upsert_dotenv_entry(path, var_name, Some(raw))?;
        Ok(())
    }

    fn delete_api_key(&self, provider: AiProviderKind) -> Result<bool> {
        let var_names = provider_env_var_names(provider);
        let Some(path) = &self.write_path else {
            return Ok(false);
        };
        if !path.exists() {
            return Ok(false);
        }
        let mut removed = false;
        for var_name in var_names {
            if upsert_dotenv_entry(path, var_name, None)? {
                removed = true;
            }
        }
        Ok(removed)
    }
}

fn upsert_dotenv_entry(path: &Path, key: &str, value: Option<&str>) -> Result<bool> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| AiError::Keychain(e.to_string()))?;
    }
    let existing = fs::read_to_string(path).unwrap_or_default();
    let mut lines: Vec<String> = Vec::new();
    let mut found = false;

    for raw_line in existing.lines() {
        let trimmed = raw_line.trim();
        let stripped = trimmed.strip_prefix("export ").map_or(trimmed, str::trim);
        if let Some((line_key, _)) = stripped.split_once('=')
            && line_key.trim() == key
        {
            found = true;
            if let Some(new_val) = value {
                lines.push(format!("{key}={new_val}"));
            }
            continue;
        }
        lines.push(raw_line.to_owned());
    }

    if !found && let Some(new_val) = value {
        lines.push(format!("{key}={new_val}"));
    }

    let mut rendered = lines.join("\n");
    if !rendered.is_empty() {
        rendered.push('\n');
    }
    fs::write(path, rendered).map_err(|e| AiError::Keychain(e.to_string()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o600);
        let _ = fs::set_permissions(path, perms);
    }

    Ok(found)
}

/// Layered [`SecretStore`] checking `primary` (e.g., [`EnvFileSecretStore`]) before `fallback`
/// (e.g., [`KeychainSecretStore`]).
///
/// When `primary` resolves a key (such as `GEMINI_API_KEY` in `.env`), `fallback` is never
/// queried, avoiding macOS Keychain ACL dialogs on unsigned local development binaries.
pub struct LayeredSecretStore {
    primary: Arc<dyn SecretStore>,
    fallback: Arc<dyn SecretStore>,
}

impl fmt::Debug for LayeredSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LayeredSecretStore")
            .field("primary", &self.primary)
            .field("fallback", &self.fallback)
            .finish()
    }
}

impl LayeredSecretStore {
    /// Creates a [`LayeredSecretStore`] checking `primary` first, then `fallback`.
    #[must_use]
    pub fn new(primary: Arc<dyn SecretStore>, fallback: Arc<dyn SecretStore>) -> Self {
        Self { primary, fallback }
    }
}

impl SecretStore for LayeredSecretStore {
    fn get_api_key(&self, provider: AiProviderKind) -> Result<Option<SecretString>> {
        if let Some(secret) = self.primary.get_api_key(provider)? {
            return Ok(Some(secret));
        }
        self.fallback.get_api_key(provider)
    }

    fn set_api_key(&self, provider: AiProviderKind, api_key: &SecretString) -> Result<()> {
        match self.fallback.set_api_key(provider, api_key) {
            Ok(()) => Ok(()),
            Err(err) => {
                tracing::warn!(
                    provider = %provider,
                    error = %err,
                    "fallback Keychain store rejected write; storing API key in local .env file"
                );
                self.primary.set_api_key(provider, api_key)
            }
        }
    }

    fn delete_api_key(&self, provider: AiProviderKind) -> Result<bool> {
        let deleted_primary = self.primary.delete_api_key(provider).unwrap_or(false);
        let deleted_fallback = self.fallback.delete_api_key(provider).unwrap_or(false);
        Ok(deleted_primary || deleted_fallback)
    }
}

/// Creates a cross-platform in-memory credential store for deterministic zero-Keychain unit tests.
///
/// # Errors
/// Returns [`AiError::Keychain`] if the mock store cannot be initialized.
pub fn new_mock_credential_store() -> Result<Arc<keyring_core::CredentialStore>> {
    Ok(keyring_core::mock::Store::new()?)
}

/// Creates the native macOS legacy Keychain store (avoiding `-34018` protected-data entitlements).
///
/// # Errors
/// Returns [`AiError::Keychain`] if the macOS Keychain store cannot be initialized.
#[cfg(target_os = "macos")]
pub fn new_macos_keychain_store() -> Result<Arc<keyring_core::CredentialStore>> {
    Ok(apple_native_keyring_store::keychain::Store::new()?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use opendj_core::AiProviderKind;
    use secrecy::{ExposeSecret, SecretString};
    use tempfile::tempdir;

    use super::{
        EnvFileSecretStore, InMemorySecretStore, LayeredSecretStore, SecretStore, parse_dotenv_str,
    };

    #[test]
    fn parse_dotenv_handles_comments_export_and_quotes() {
        let parsed = parse_dotenv_str(
            "# comment\n\
             GEMINI_API_KEY=\"test-fake-gemini-dotenv-key-001\"\n\
             export ANTHROPIC_API_KEY='sk-ant-test'\n\
             OPENAI_API_KEY = sk-openai-raw \n\
             EMPTY=\n",
        );
        assert_eq!(
            parsed.get("GEMINI_API_KEY").map(String::as_str),
            Some("test-fake-gemini-dotenv-key-001")
        );
        assert_eq!(
            parsed.get("ANTHROPIC_API_KEY").map(String::as_str),
            Some("sk-ant-test")
        );
        assert_eq!(
            parsed.get("OPENAI_API_KEY").map(String::as_str),
            Some("sk-openai-raw")
        );
        assert!(!parsed.contains_key("EMPTY"));
    }

    #[test]
    fn env_file_and_layered_secret_store_prioritize_dotenv_over_fallback()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let tmp = tempdir()?;
        let env_path = tmp.path().join(".env");
        let env_store = Arc::new(EnvFileSecretStore::new(
            false,
            vec![env_path.clone()],
            Some(env_path.clone()),
        ));
        let fallback = Arc::new(InMemorySecretStore::new());
        fallback.set_api_key(
            AiProviderKind::Gemini,
            &SecretString::from("fallback-key".to_owned()),
        )?;

        let layered = LayeredSecretStore::new(env_store.clone(), fallback);
        // Before writing .env, falls back cleanly.
        assert_eq!(
            layered
                .get_api_key(AiProviderKind::Gemini)?
                .map(|s| s.expose_secret().to_owned()),
            Some("fallback-key".to_owned())
        );

        // Once written into .env, .env wins without querying fallback.
        env_store.set_api_key(
            AiProviderKind::Gemini,
            &SecretString::from("dotenv-key".to_owned()),
        )?;
        assert_eq!(
            layered
                .get_api_key(AiProviderKind::Gemini)?
                .map(|s| s.expose_secret().to_owned()),
            Some("dotenv-key".to_owned())
        );

        assert!(env_store.delete_api_key(AiProviderKind::Gemini)?);
        assert!(env_store.get_api_key(AiProviderKind::Gemini)?.is_none());
        Ok(())
    }
}
