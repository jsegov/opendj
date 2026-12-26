//! Keychain-backed secret storage and defense-in-depth redaction for `opendj-ai`.
//!
//! Raw API keys live exclusively inside the OS credential store (macOS legacy Keychain via
//! `apple-native-keyring-store`, portable in-memory fallback on non-macOS targets) and never
//! enter `opendj.db`, `opendj.log`, `ai_traces`, JSONL eval exports, OTLP spans, or `WebView` IPC.

use std::collections::HashMap;
use std::fmt;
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
