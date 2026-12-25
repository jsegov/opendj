//! Phase 2 Set IDE AI orchestrator, provider clients, Keychain secret store, Rig observability
//! hooks, and offline evaluation harness for `open-dj`.
//!
//! Wave 2A establishes the crate scaffold, verified dependency graph (`rig-core` + `rig-agent`
//! unified on `native-tls`, `schemars`, `keyring-core`, optional `otel` OTLP export), and shared
//! capability/error contracts ahead of Wave 2C implementation.

use std::sync::Arc;

use futures::future;
use opendj_core::{AiProviderKind, AiSpanKind, AiTraceSource};
use schemars::{JsonSchema, schema_for};
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Canonical macOS Keychain / credential-store service identifier owned by `opendj-ai`.
pub const KEYCHAIN_SERVICE: &str = "dev.opendj.desktop";

/// Maximum bounded concurrent fan-out subagents (`JoinSet` + `Semaphore`).
pub const MAX_SUBAGENT_CONCURRENCY: usize = 5;

/// Default Gemini API root URL re-exported from `rig-core`.
pub const GEMINI_API_BASE_URL: &str = rig_core::providers::gemini::BASE_URL;

/// Structured errors for `opendj-ai` orchestration, secret management, and schema validation.
#[derive(Debug, Error)]
pub enum AiError {
    /// Underlying JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying RFC 6902 patch validation or application error.
    #[error("JSON patch error: {0}")]
    Patch(#[from] json_patch::PatchError),

    /// Underlying local database error.
    #[error("database error: {0}")]
    Db(#[from] opendj_db::DbError),

    /// Underlying deterministic planner error.
    #[error("planner error: {0}")]
    Planner(#[from] opendj_planner::PlannerError),

    /// Underlying credential store error.
    #[error("keyring error: {0}")]
    Keyring(#[from] keyring_core::Error),

    /// Operation aborted via cooperative [`CancellationToken`].
    #[error("AI operation cancelled")]
    Cancelled,
}

/// Convenience result alias for `opendj-ai` operations.
pub type Result<T> = std::result::Result<T, AiError>;

/// Compile-time and runtime capability summary for `opendj-ai`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AiCrateCapabilities {
    /// Default AI provider backend (`gemini`).
    #[schemars(with = "String")]
    pub default_provider: AiProviderKind,
    /// Default trace source surface (`set_ide`).
    #[schemars(with = "String")]
    pub default_trace_source: AiTraceSource,
    /// Canonical Keychain service identifier (`"dev.opendj.desktop"`).
    pub keychain_service: String,
    /// Whether the native macOS legacy Keychain backend is compiled into this target.
    pub macos_keychain_compiled: bool,
    /// Whether the optional `otel` OTLP exporter feature is enabled.
    pub otel_enabled: bool,
    /// Supported `opendj-db` schema version at build time.
    pub db_schema_version: u32,
    /// Supported `opendj-planner` MIR feature version at build time.
    pub planner_mir_version: u16,
    /// Maximum bounded subagent concurrency permit count.
    pub max_subagent_concurrency: usize,
}

/// Returns the compile-time and runtime capabilities of this `opendj-ai` build.
#[must_use]
pub fn crate_capabilities() -> AiCrateCapabilities {
    let model_ref =
        rig_agent::ModelRef::from(rig_core::providers::gemini::completion::GEMINI_2_5_FLASH);
    let op = rig_core::telemetry::GenAiOperation::GenerateContent;
    tracing::debug!(
        model = model_ref.as_str(),
        operation = ?op,
        span_kind = AiSpanKind::AgentTurn.as_str(),
        "queried opendj-ai scaffold capabilities"
    );

    AiCrateCapabilities {
        default_provider: AiProviderKind::default(),
        default_trace_source: AiTraceSource::default(),
        keychain_service: KEYCHAIN_SERVICE.to_owned(),
        macos_keychain_compiled: cfg!(target_os = "macos"),
        otel_enabled: cfg!(feature = "otel"),
        db_schema_version: opendj_db::CURRENT_SCHEMA_VERSION,
        planner_mir_version: opendj_planner::SUPPORTED_MIR_VERSION,
        max_subagent_concurrency: MAX_SUBAGENT_CONCURRENCY,
    }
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

/// Generates a fresh lowercase hyphenated `UUIDv4` trace identifier.
#[must_use]
pub fn new_trace_id() -> String {
    Uuid::new_v4().to_string()
}

/// Generates a JSON Schema value for a `schemars::JsonSchema` tool argument or capability type.
///
/// # Errors
/// Returns [`AiError::Json`] if the generated schema cannot be converted to [`serde_json::Value`].
pub fn tool_json_schema<T: JsonSchema>() -> Result<serde_json::Value> {
    let schema = schema_for!(T);
    Ok(serde_json::to_value(schema)?)
}

/// Applies an RFC 6902 JSON patch to a target JSON document in place.
///
/// # Errors
/// Returns [`AiError::Patch`] if any patch operation fails against `doc`.
pub fn apply_json_patch(doc: &mut serde_json::Value, patch: &json_patch::Patch) -> Result<()> {
    json_patch::patch(doc, patch)?;
    Ok(())
}

/// Creates a bounded subagent concurrency limiter sized to [`MAX_SUBAGENT_CONCURRENCY`].
#[must_use]
pub fn new_subagent_semaphore() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(MAX_SUBAGENT_CONCURRENCY))
}

/// Resolves immediately unless `cancel` has already been triggered.
///
/// # Errors
/// Returns [`AiError::Cancelled`] when `cancel.is_cancelled()` is `true`.
pub async fn check_not_cancelled(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(AiError::Cancelled);
    }
    future::ready(Ok(())).await
}

/// Creates a cross-platform in-memory credential store for deterministic zero-Keychain unit tests.
///
/// # Errors
/// Returns [`AiError::Keyring`] if the mock store cannot be initialized.
pub fn new_mock_credential_store() -> Result<Arc<keyring_core::CredentialStore>> {
    Ok(keyring_core::mock::Store::new()?)
}

/// Creates the native macOS legacy Keychain store (avoiding `-34018` protected-data entitlements).
///
/// # Errors
/// Returns [`AiError::Keyring`] if the macOS Keychain store cannot be initialized.
#[cfg(target_os = "macos")]
pub fn new_macos_keychain_store() -> Result<Arc<keyring_core::CredentialStore>> {
    Ok(apple_native_keyring_store::keychain::Store::new()?)
}

/// Verifies that the optional `OpenTelemetry` OTLP exporter and `tracing-opentelemetry` layer types
/// are linked and ready when built with `--features otel`.
#[cfg(feature = "otel")]
#[must_use]
pub fn otel_exporter_layer_ready() -> bool {
    let builder = opentelemetry_otlp::SpanExporter::builder().with_http();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder().build();
    let tracer = opentelemetry::trace::TracerProvider::tracer(&provider, "opendj-ai");
    let ctx = tracing_opentelemetry::OpenTelemetrySpanExt::context(&tracing::Span::current());
    tracing::debug!(
        exporter = std::any::type_name_of_val(&builder),
        tracer = std::any::type_name_of_val(&tracer),
        context = std::any::type_name_of_val(&ctx),
        "verified opentelemetry otlp http exporter pipeline"
    );
    provider.shutdown().is_ok()
}
