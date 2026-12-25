use std::error::Error;

use opendj_ai::{
    AiCrateCapabilities, GEMINI_API_BASE_URL, KEYCHAIN_SERVICE, MAX_SUBAGENT_CONCURRENCY,
    apply_json_patch, check_not_cancelled, crate_capabilities, new_mock_credential_store,
    new_subagent_semaphore, new_trace_id, secret_fingerprint_hex, sha256_hex, tool_json_schema,
};
use opendj_core::{AiProviderKind, AiTraceSource};
use secrecy::SecretString;
use serde_json::json;
use tokio_util::sync::CancellationToken;

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn scaffold_capabilities_and_schema_generation() -> TestResult {
    let caps = crate_capabilities();
    assert_eq!(caps.default_provider, AiProviderKind::Gemini);
    assert_eq!(caps.default_trace_source, AiTraceSource::SetIde);
    assert_eq!(caps.keychain_service, KEYCHAIN_SERVICE);
    assert_eq!(caps.max_subagent_concurrency, MAX_SUBAGENT_CONCURRENCY);
    assert_eq!(caps.macos_keychain_compiled, cfg!(target_os = "macos"));
    assert_eq!(caps.otel_enabled, cfg!(feature = "otel"));
    assert_eq!(
        GEMINI_API_BASE_URL,
        "https://generativelanguage.googleapis.com"
    );

    let schema = tool_json_schema::<AiCrateCapabilities>()?;
    assert!(schema.is_object());
    assert!(schema.get("properties").is_some());

    let trace_id = new_trace_id();
    assert_eq!(trace_id.len(), 36);
    Ok(())
}

#[test]
fn sha256_secret_fingerprint_and_json_patch_smoke() -> TestResult {
    // NIST FIPS 180-4 SHA-256 test vectors.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let secret = SecretString::from("test-secret-do-not-log");
    let fp = secret_fingerprint_hex(&secret);
    assert_eq!(fp.len(), 64);
    assert!(!fp.contains("test-secret"));

    let mut doc = json!({ "slots": ["a", "b"] });
    let patch: json_patch::Patch = serde_json::from_value(json!([
        { "op": "replace", "path": "/slots/1", "value": "c" }
    ]))?;
    apply_json_patch(&mut doc, &patch)?;
    assert_eq!(doc, json!({ "slots": ["a", "c"] }));
    Ok(())
}

#[test]
fn mock_keyring_store_roundtrip() -> TestResult {
    let store = new_mock_credential_store()?;
    let entry = store.build(
        KEYCHAIN_SERVICE,
        AiProviderKind::Gemini.keychain_account(),
        None,
    )?;
    entry.set_password("fake-key-for-test")?;
    assert_eq!(entry.get_password()?, "fake-key-for-test");
    entry.delete_credential()?;
    Ok(())
}

#[tokio::test]
async fn cancellation_and_subagent_semaphore_smoke() -> TestResult {
    let sem = new_subagent_semaphore();
    assert_eq!(sem.available_permits(), MAX_SUBAGENT_CONCURRENCY);

    let token = CancellationToken::new();
    check_not_cancelled(&token).await?;
    token.cancel();
    assert!(check_not_cancelled(&token).await.is_err());
    Ok(())
}

#[cfg(feature = "otel")]
#[test]
fn otel_feature_links_cleanly() {
    assert!(opendj_ai::otel_exporter_layer_ready());
}
