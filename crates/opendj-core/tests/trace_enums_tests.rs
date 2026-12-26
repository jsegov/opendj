use std::error::Error;
use std::fmt::Display;
use std::str::FromStr;

use opendj_core::{
    AiFeedbackTag, AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus,
    CoreError,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

type TestResult = Result<(), Box<dyn Error>>;

fn assert_trace_enum_contract<T>(
    cases: &[(T, &str)],
    parse_fn: fn(&str) -> Result<T, CoreError>,
) -> TestResult
where
    T: Copy
        + PartialEq
        + std::fmt::Debug
        + Display
        + FromStr<Err = CoreError>
        + Serialize
        + DeserializeOwned,
{
    for &(variant, expected_wire) in cases {
        let json = serde_json::to_string(&variant)?;
        let expected_json = format!("\"{expected_wire}\"");
        assert_eq!(json, expected_json);

        let decoded: T = serde_json::from_str(&json)?;
        assert_eq!(decoded, variant);

        assert_eq!(variant.to_string(), expected_wire);
        assert_eq!(parse_fn(expected_wire)?, variant);
        assert_eq!(T::from_str(expected_wire)?, variant);
    }

    assert!(matches!(
        parse_fn("not_a_valid_variant"),
        Err(CoreError::InvalidTraceEnum { .. })
    ));
    assert!(matches!(
        T::from_str("not_a_valid_variant"),
        Err(CoreError::InvalidTraceEnum { .. })
    ));
    Ok(())
}

#[test]
fn ai_provider_kind_wire_and_keychain_contract() -> TestResult {
    let cases = [
        (AiProviderKind::Gemini, "gemini", "api_key:gemini"),
        (AiProviderKind::Anthropic, "anthropic", "api_key:anthropic"),
        (AiProviderKind::OpenAi, "openai", "api_key:openai"),
        (
            AiProviderKind::LocalOpenAiCompat,
            "local_openai_compat",
            "api_key:local_openai_compat",
        ),
        (AiProviderKind::Mock, "mock", "api_key:mock"),
    ];
    assert_eq!(AiProviderKind::ALL.len(), cases.len());
    assert_eq!(AiProviderKind::default(), AiProviderKind::Gemini);

    let wire_cases: Vec<(AiProviderKind, &str)> = cases.iter().map(|&(v, w, _)| (v, w)).collect();
    assert_trace_enum_contract(&wire_cases, AiProviderKind::parse_str)?;

    for (variant, wire, keychain_account) in cases {
        assert_eq!(variant.as_str(), wire);
        assert_eq!(variant.keychain_account(), keychain_account);
        assert_eq!(keychain_account, format!("api_key:{wire}"));
    }

    // Acronym/casing regression guards against naive snake_case drift ("open_ai" / "local_open_ai_compat").
    assert!(AiProviderKind::parse_str("open_ai").is_err());
    assert!(AiProviderKind::parse_str("local_open_ai_compat").is_err());
    assert!(serde_json::from_str::<AiProviderKind>("\"open_ai\"").is_err());
    Ok(())
}

#[test]
fn ai_trace_source_matches_sqlite_v3_check_constraint() -> TestResult {
    // SQLite V3 DDL: CHECK (source IN ('set_ide','voice','pivot','eval'))
    let sqlite_v3_allowed = ["set_ide", "voice", "pivot", "eval"];
    let cases = [
        (AiTraceSource::SetIde, "set_ide"),
        (AiTraceSource::Voice, "voice"),
        (AiTraceSource::Pivot, "pivot"),
        (AiTraceSource::Eval, "eval"),
    ];
    assert_eq!(AiTraceSource::ALL.len(), sqlite_v3_allowed.len());
    assert_eq!(AiTraceSource::default(), AiTraceSource::SetIde);
    assert_trace_enum_contract(&cases, AiTraceSource::parse_str)?;

    let emitted: Vec<&str> = AiTraceSource::ALL.iter().map(|v| v.as_str()).collect();
    assert_eq!(emitted.as_slice(), &sqlite_v3_allowed);
    Ok(())
}

#[test]
fn ai_trace_status_matches_sqlite_v3_check_constraint() -> TestResult {
    // SQLite V3 DDL: CHECK (status IN ('ok','error','cancelled'))
    let sqlite_v3_allowed = ["ok", "error", "cancelled"];
    let cases = [
        (AiTraceStatus::Ok, "ok"),
        (AiTraceStatus::Error, "error"),
        (AiTraceStatus::Cancelled, "cancelled"),
    ];
    assert_eq!(AiTraceStatus::ALL.len(), sqlite_v3_allowed.len());
    assert_eq!(AiTraceStatus::default(), AiTraceStatus::Ok);
    assert_trace_enum_contract(&cases, AiTraceStatus::parse_str)?;

    let emitted: Vec<&str> = AiTraceStatus::ALL.iter().map(|v| v.as_str()).collect();
    assert_eq!(emitted.as_slice(), &sqlite_v3_allowed);
    Ok(())
}

#[test]
fn ai_span_kind_matches_sqlite_v3_check_constraint() -> TestResult {
    // SQLite V3 DDL: CHECK (span_kind IN ('agent_turn','llm_call','tool_call','subagent','voice_turn','lint_check'))
    let sqlite_v3_allowed = [
        "agent_turn",
        "llm_call",
        "tool_call",
        "subagent",
        "voice_turn",
        "lint_check",
    ];
    let cases = [
        (AiSpanKind::AgentTurn, "agent_turn"),
        (AiSpanKind::LlmCall, "llm_call"),
        (AiSpanKind::ToolCall, "tool_call"),
        (AiSpanKind::Subagent, "subagent"),
        (AiSpanKind::VoiceTurn, "voice_turn"),
        (AiSpanKind::LintCheck, "lint_check"),
    ];
    assert_eq!(AiSpanKind::ALL.len(), sqlite_v3_allowed.len());
    assert_trace_enum_contract(&cases, AiSpanKind::parse_str)?;

    let emitted: Vec<&str> = AiSpanKind::ALL.iter().map(|v| v.as_str()).collect();
    assert_eq!(emitted.as_slice(), &sqlite_v3_allowed);
    Ok(())
}

#[test]
fn ai_span_status_matches_sqlite_v3_check_constraint() -> TestResult {
    // SQLite V3 DDL: CHECK (status IN ('ok','error','cancelled','skipped'))
    let sqlite_v3_allowed = ["ok", "error", "cancelled", "skipped"];
    let cases = [
        (AiSpanStatus::Ok, "ok"),
        (AiSpanStatus::Error, "error"),
        (AiSpanStatus::Cancelled, "cancelled"),
        (AiSpanStatus::Skipped, "skipped"),
    ];
    assert_eq!(AiSpanStatus::ALL.len(), sqlite_v3_allowed.len());
    assert_eq!(AiSpanStatus::default(), AiSpanStatus::Ok);
    assert_trace_enum_contract(&cases, AiSpanStatus::parse_str)?;

    let emitted: Vec<&str> = AiSpanStatus::ALL.iter().map(|v| v.as_str()).collect();
    assert_eq!(emitted.as_slice(), &sqlite_v3_allowed);
    Ok(())
}

#[test]
fn ai_feedback_tag_wire_contract_and_lossy_custom_fallback() -> TestResult {
    let cases = [
        (AiFeedbackTag::WrongVibe, "wrong_vibe"),
        (AiFeedbackTag::VocalClash, "vocal_clash"),
        (AiFeedbackTag::BadBridge, "bad_bridge"),
        (AiFeedbackTag::IgnoredConstraint, "ignored_constraint"),
        (AiFeedbackTag::GreatTransition, "great_transition"),
        (AiFeedbackTag::GoodPacing, "good_pacing"),
        (AiFeedbackTag::Other, "other"),
    ];
    assert_eq!(AiFeedbackTag::ALL.len(), cases.len());
    assert_trace_enum_contract(&cases, AiFeedbackTag::parse_str)?;

    assert!(AiFeedbackTag::GreatTransition.is_positive());
    assert!(AiFeedbackTag::GoodPacing.is_positive());
    assert!(!AiFeedbackTag::WrongVibe.is_positive());
    assert!(!AiFeedbackTag::VocalClash.is_positive());
    assert!(!AiFeedbackTag::BadBridge.is_positive());
    assert!(!AiFeedbackTag::IgnoredConstraint.is_positive());
    assert!(!AiFeedbackTag::Other.is_positive());

    assert_eq!(
        AiFeedbackTag::parse_str_lossy("vocal_clash"),
        AiFeedbackTag::VocalClash
    );
    assert_eq!(
        AiFeedbackTag::parse_str_lossy("custom_user_tag"),
        AiFeedbackTag::Other
    );

    // JSON array round-trip matching `ai_trace_feedback.tags_json`.
    let tags = vec![AiFeedbackTag::WrongVibe, AiFeedbackTag::VocalClash];
    let tags_json = serde_json::to_string(&tags)?;
    assert_eq!(tags_json, r#"["wrong_vibe","vocal_clash"]"#);
    let parsed: Vec<AiFeedbackTag> = serde_json::from_str(&tags_json)?;
    assert_eq!(parsed, tags);
    Ok(())
}
