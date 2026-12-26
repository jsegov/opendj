//! `LlmBackend` seam, production [`RigLlmBackend`] (Gemini BYOK first + Anthropic, `OpenAI`, and
//! local `OpenAI`-compatible Ollama/MLX drop-ins), and zero-network [`ScriptedMockBackend`] driving
//! real [`rig_agent::AgentBuilder`] + [`crate::telemetry::OpenDjTraceHook`] + real tool execution.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use opendj_core::AiProviderKind;
use rig_agent::AgentBuilder;
use rig_agent::handlers::Handlers;
use rig_core::completion::{
    CompletionRequest, CompletionResponse, FinishReason, GenerationOptions, ModelRef,
    OnUnsupported, ProviderCapabilities, Usage,
};
use rig_core::effect::{
    Answered, EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey, family,
};
use rig_core::error::{ErrorKind, ErrorReport};
use rig_core::message::{
    AssistantContent, CallId, Origin, Reasoning, Text, ToolCall, ToolFunction, ToolName,
};
use rig_core::providers::anthropic::AnthropicConfig;
use rig_core::providers::gemini::cached_content::{CacheExpiry, NewCachedContent};
use rig_core::providers::gemini::{AutoCache, CacheBook, Gemini, GeminiConfig, ThoughtReplay};
use rig_core::providers::ollama::OllamaConfig;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::serve::{Dispatch, Reply, Serve};
use rig_core::streaming::{Item, Part, PartKind, Relayed, StreamEvent};
use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::AiRuntimeConfig;
use crate::error::{AiError, Result};
use crate::secrets::{SecretRedactor, SecretStore};

/// Backend seam building configured [`rig_agent::AgentBuilder`] instances for both production
/// providers ([`RigLlmBackend`]) and deterministic zero-network tests ([`ScriptedMockBackend`]).
pub trait LlmBackend: Send + Sync + fmt::Debug {
    /// Active provider kind reported on traces and diagnostics.
    fn provider(&self) -> AiProviderKind;

    /// Primary model identifier for the root Set IDE orchestrator.
    fn primary_model(&self) -> &str;

    /// Fast model identifier for bounded parallel subagent fan-out.
    fn fast_model(&self) -> &str;

    /// Constructs a [`rig_agent::AgentBuilder`] bound to `model_name` and logical `owner`
    /// (`"root"`, `"critic:pacing"`, `"recipe:smooth_blend"`, etc.).
    ///
    /// # Errors
    /// Returns [`AiError::MissingApiKey`] or [`AiError::Provider`] if credentials or model
    /// configuration cannot be initialized.
    fn build_agent_builder(&self, model_name: &str, owner: &str) -> Result<AgentBuilder>;
}

/// Production multi-provider backend built directly on `rig-core 0.47.2` + `rig-agent 0.47.2`.
///
/// Defaults to **Gemini BYOK** with [`ThoughtReplay::All`] (preserving Gemini `thoughtSignature`
/// across multi-turn tool calls) and optional explicit context caching (`cachedContents` /
/// [`CacheBook`]), with drop-in support for Anthropic, `OpenAI`, and local `OpenAI`-compatible
/// servers (Ollama / MLX).
pub struct RigLlmBackend {
    config: AiRuntimeConfig,
    secrets: Arc<dyn SecretStore>,
    redactor: SecretRedactor,
    gemini_cache_book: CacheBook,
}

impl fmt::Debug for RigLlmBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RigLlmBackend")
            .field("provider", &self.config.provider)
            .field("primary_model", &self.config.primary_model)
            .field("fast_model", &self.config.fast_model)
            .field("enable_context_cache", &self.config.enable_context_cache)
            .finish_non_exhaustive()
    }
}

impl RigLlmBackend {
    /// Creates a new [`RigLlmBackend`] backed by `config`, `secrets`, and `redactor`.
    ///
    /// # Errors
    /// Returns [`AiError::Provider`] if `config` fails validation.
    pub fn new(
        config: AiRuntimeConfig,
        secrets: Arc<dyn SecretStore>,
        redactor: SecretRedactor,
    ) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            secrets,
            redactor,
            gemini_cache_book: CacheBook::new(AutoCache::default()),
        })
    }

    /// Returns the runtime configuration owned by this backend.
    #[must_use]
    pub const fn config(&self) -> &AiRuntimeConfig {
        &self.config
    }

    /// Returns the shared Gemini [`CacheBook`] tracking automatic explicit caches.
    #[must_use]
    pub const fn gemini_cache_book(&self) -> &CacheBook {
        &self.gemini_cache_book
    }

    fn require_api_key(&self, provider: AiProviderKind) -> Result<String> {
        let Some(secret) = self.secrets.get_api_key(provider)? else {
            return Err(AiError::MissingApiKey(provider));
        };
        self.redactor.register(&secret);
        Ok(secret.expose_secret().to_owned())
    }

    fn build_gemini_client(&self) -> Result<Gemini> {
        let api_key = self.require_api_key(AiProviderKind::Gemini)?;
        let mut cfg = GeminiConfig::new(api_key);
        if let Some(base_url) = &self.config.base_url {
            cfg = cfg.with_base_url(base_url.clone());
        }
        Ok(cfg.client())
    }

    /// Attempts to create an explicit Gemini `cachedContents/<id>` context cache for a large
    /// static library/set-prep prefix, falling back gracefully to `Ok(None)` when caching is
    /// disabled, unsupported by the model/tier, or fails at runtime.
    pub async fn try_create_gemini_context_cache(
        &self,
        model: &str,
        system_instruction: &str,
        context_corpus: &str,
        ttl: Duration,
    ) -> Option<String> {
        if self.config.provider != AiProviderKind::Gemini || !self.config.enable_context_cache {
            return None;
        }
        let client = match self.build_gemini_client() {
            Ok(client) => client,
            Err(err) => {
                tracing::warn!(
                    error = %self.redactor.redact_str(&err.to_string()),
                    "skipping Gemini explicit context cache creation (client unavailable)"
                );
                return None;
            }
        };

        let request = NewCachedContent::new(model)
            .system_instruction(system_instruction)
            .content(context_corpus)
            .display_name("opendj-set-ide-context")
            .expiry(CacheExpiry::ttl(ttl));

        match client.cached_contents().create(request).await {
            Ok(cached) => {
                tracing::info!(
                    cache_name = %cached.name,
                    model = %cached.model,
                    tokens = cached
                        .usage_metadata
                        .as_ref()
                        .map_or(0, |u| u.total_token_count),
                    "created Gemini explicit context cache"
                );
                Some(cached.name)
            }
            Err(err) => {
                tracing::warn!(
                    model,
                    error = %self.redactor.redact_str(&err.to_string()),
                    "Gemini explicit context cache creation failed; gracefully falling back inline"
                );
                None
            }
        }
    }

    /// Retires any explicit caches tracked by the Gemini [`CacheBook`] (best-effort cleanup).
    pub async fn close_gemini_caches(&self) {
        if self.config.provider != AiProviderKind::Gemini {
            return;
        }
        if let Ok(client) = self.build_gemini_client() {
            self.gemini_cache_book
                .close(&client.cached_contents())
                .await;
        }
    }
}

impl LlmBackend for RigLlmBackend {
    fn provider(&self) -> AiProviderKind {
        self.config.provider
    }

    fn primary_model(&self) -> &str {
        &self.config.primary_model
    }

    fn fast_model(&self) -> &str {
        &self.config.fast_model
    }

    fn build_agent_builder(&self, model_name: &str, owner: &str) -> Result<AgentBuilder> {
        let builder = match self.config.provider {
            AiProviderKind::Gemini => {
                let client = self.build_gemini_client()?;
                let base_model = client
                    .completion(model_name)
                    .thought_replay(ThoughtReplay::All);
                if self.config.enable_context_cache {
                    let cached_model = base_model.caching(&self.gemini_cache_book);
                    AgentBuilder::named_model(model_name, cached_model)
                } else {
                    AgentBuilder::named_model(model_name, base_model)
                }
            }
            AiProviderKind::Anthropic => {
                let api_key = self.require_api_key(AiProviderKind::Anthropic)?;
                let mut cfg = AnthropicConfig::new(api_key);
                if let Some(base_url) = &self.config.base_url {
                    cfg = cfg.with_base_url(base_url);
                }
                let model = cfg.client().completion(model_name);
                AgentBuilder::named_model(model_name, model)
            }
            AiProviderKind::OpenAi => {
                let api_key = self.require_api_key(AiProviderKind::OpenAi)?;
                let mut cfg = OpenAIConfig::new(api_key);
                if let Some(base_url) = &self.config.base_url {
                    cfg = cfg.with_base_url(base_url.clone());
                }
                let model = cfg.client().completion(model_name);
                AgentBuilder::named_model(model_name, model)
            }
            AiProviderKind::LocalOpenAiCompat => {
                let opt_key = self
                    .secrets
                    .get_api_key(AiProviderKind::LocalOpenAiCompat)?;
                if let Some(secret) = &opt_key {
                    self.redactor.register(secret);
                }
                let mut cfg = OllamaConfig::new();
                if let Some(base_url) = &self.config.base_url {
                    cfg = cfg.with_base_url(base_url);
                }
                if let Some(secret) = opt_key {
                    cfg = cfg.with_api_key(secret.expose_secret().to_owned());
                }
                let model = cfg.client().completion(model_name);
                AgentBuilder::named_model(model_name, model)
            }
            AiProviderKind::Mock => {
                return Err(AiError::Provider(
                    "AiProviderKind::Mock requires ScriptedMockBackend".to_owned(),
                ));
            }
        };

        let thinking_level = if owner == "root" {
            self.config.primary_thinking_level
        } else {
            self.config.fast_thinking_level
        };

        let mut configured = builder
            .owner(owner)
            .name(owner)
            .record_content_telemetry(self.config.record_content_telemetry);

        if let Some(effort) = thinking_level.to_rig_effort() {
            configured = configured.options(
                GenerationOptions::new()
                    .reasoning(effort)
                    .on_unsupported(OnUnsupported::Ignore),
            );
        }

        Ok(configured)
    }
}

// =============================================================================
// Zero-Network ScriptedMockBackend (Drives Real rig-agent + OpenDjTraceHook!)
// =============================================================================

/// Scripted tool invocation emitted by [`ScriptedMockBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MockToolCall {
    /// Registered tool name (e.g., `"solve_set_arc"`, `"apply_set_patch"`).
    pub name: String,
    /// JSON object arguments passed to the tool.
    pub arguments: Value,
    /// Optional explicit provider call ID (auto-generated when `None`).
    #[serde(default)]
    pub call_id: Option<String>,
    /// Optional Gemini `thoughtSignature` attached verbatim to this tool call's native item.
    #[serde(default)]
    pub thought_signature: Option<String>,
}

impl MockToolCall {
    /// Convenience constructor for a scripted tool call.
    #[must_use]
    pub fn new(name: impl Into<String>, arguments: Value) -> Self {
        Self {
            name: name.into(),
            arguments,
            call_id: None,
            thought_signature: None,
        }
    }

    /// Attaches a Gemini `thoughtSignature` to this tool call.
    #[must_use]
    pub fn with_thought_signature(mut self, sig: impl Into<String>) -> Self {
        self.thought_signature = Some(sig.into());
        self
    }
}

/// Scripted token usage reported for a single mock completion turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockUsage {
    /// Input prompt tokens.
    pub input_tokens: u64,
    /// Output completion tokens.
    pub output_tokens: u64,
    /// Cached input tokens read.
    #[serde(default)]
    pub cached_input_tokens: u64,
    /// Internal reasoning tokens.
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl Default for MockUsage {
    fn default() -> Self {
        Self {
            input_tokens: 320,
            output_tokens: 96,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        }
    }
}

impl From<MockUsage> for Usage {
    fn from(u: MockUsage) -> Self {
        let mut usage = Self::new()
            .input_tokens(u.input_tokens)
            .output_tokens(u.output_tokens)
            .total_tokens(u.input_tokens.saturating_add(u.output_tokens));
        if u.cached_input_tokens > 0 {
            usage.cached_input_tokens = Some(u.cached_input_tokens);
        }
        if u.reasoning_tokens > 0 {
            usage.reasoning_tokens = Some(u.reasoning_tokens);
        }
        usage
    }
}

/// Single deterministic completion turn served by [`ScriptedMockBackend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MockScriptedTurn {
    /// Optional reasoning/thinking text emitted before text or tool calls.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Optional assistant reply text (streamed in chunks when streaming is active).
    #[serde(default)]
    pub text: Option<String>,
    /// Tool calls emitted on this turn (executed live by Rig's tool server).
    #[serde(default)]
    pub tool_calls: Vec<MockToolCall>,
    /// Optional Gemini `thoughtSignature` embedded on the assistant turn and raw response.
    #[serde(default)]
    pub thought_signature: Option<String>,
    /// Simulated latency in milliseconds before yielding the reply (for cancellation/timeout tests).
    #[serde(default)]
    pub delay_ms: u64,
    /// If set, this turn fails with a provider error instead of returning a completion.
    #[serde(default)]
    pub error: Option<String>,
    /// Reported token usage for this turn.
    #[serde(default)]
    pub usage: MockUsage,
}

impl MockScriptedTurn {
    /// Creates a simple text-only completion turn.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            reasoning: None,
            text: Some(text.into()),
            tool_calls: Vec::new(),
            thought_signature: None,
            delay_ms: 0,
            error: None,
            usage: MockUsage::default(),
        }
    }

    /// Creates a completion turn that invokes one or more live tools.
    #[must_use]
    pub fn tool_calls(calls: Vec<MockToolCall>) -> Self {
        Self {
            reasoning: None,
            text: None,
            tool_calls: calls,
            thought_signature: None,
            delay_ms: 0,
            error: None,
            usage: MockUsage::default(),
        }
    }

    /// Creates a completion turn that injects a provider failure.
    #[must_use]
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            reasoning: None,
            text: None,
            tool_calls: Vec::new(),
            thought_signature: None,
            delay_ms: 0,
            error: Some(message.into()),
            usage: MockUsage::default(),
        }
    }

    /// Adds reasoning text to this scripted turn.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Attaches a Gemini `thoughtSignature` to this scripted turn.
    #[must_use]
    pub fn with_thought_signature(mut self, sig: impl Into<String>) -> Self {
        self.thought_signature = Some(sig.into());
        self
    }

    /// Sets artificial latency in milliseconds (for `<50 ms` cancellation or timeout tests).
    #[must_use]
    pub const fn with_delay_ms(mut self, delay_ms: u64) -> Self {
        self.delay_ms = delay_ms;
        self
    }

    /// Overrides reported token usage for this scripted turn.
    #[must_use]
    pub const fn with_usage(mut self, usage: MockUsage) -> Self {
        self.usage = usage;
        self
    }
}

/// Recorded completion request snapshot captured by [`ScriptedMockBackend`] for test assertions.
#[derive(Debug, Clone)]
pub struct RecordedMockRequest {
    /// Logical owner (`"root"`, `"critic:pacing"`, etc.) that issued this request.
    pub owner: String,
    /// Requested model name.
    pub model: String,
    /// Whether streaming mode was requested.
    pub stream: bool,
    /// Full Rig [`CompletionRequest`] received (including chat history with restored native parts).
    pub request: CompletionRequest,
}

#[derive(Debug)]
struct MockBackendState {
    default_queue: VecDeque<MockScriptedTurn>,
    owner_queues: HashMap<String, VecDeque<MockScriptedTurn>>,
    recorded_requests: Vec<RecordedMockRequest>,
    next_call_seq: u64,
}

/// Zero-network deterministic [`LlmBackend`] that runs REAL [`rig_agent::AgentBuilder`],
/// [`crate::telemetry::OpenDjTraceHook`], and REAL [`rig_core::tool::Tool`] execution through a
/// custom [`rig_core::serve::Serve`] completion handler.
#[derive(Clone)]
pub struct ScriptedMockBackend {
    provider: AiProviderKind,
    primary_model: String,
    fast_model: String,
    state: Arc<Mutex<MockBackendState>>,
}

impl fmt::Debug for ScriptedMockBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let queued = self
            .state
            .lock()
            .map_or(0, |guard| guard.default_queue.len());
        f.debug_struct("ScriptedMockBackend")
            .field("provider", &self.provider)
            .field("primary_model", &self.primary_model)
            .field("fast_model", &self.fast_model)
            .field("default_queued_turns", &queued)
            .finish()
    }
}

impl ScriptedMockBackend {
    /// Creates a [`ScriptedMockBackend`] queued with `turns` for the root/default agent.
    #[must_use]
    pub fn new(turns: impl IntoIterator<Item = MockScriptedTurn>) -> Self {
        Self {
            provider: AiProviderKind::Mock,
            primary_model: "mock-gemini-2.5-pro".to_owned(),
            fast_model: "mock-gemini-2.5-flash".to_owned(),
            state: Arc::new(Mutex::new(MockBackendState {
                default_queue: turns.into_iter().collect(),
                owner_queues: HashMap::new(),
                recorded_requests: Vec::new(),
                next_call_seq: 1,
            })),
        }
    }

    /// Overrides the reported [`AiProviderKind`] (e.g., [`AiProviderKind::Gemini`] in tests).
    #[must_use]
    pub const fn with_provider(mut self, provider: AiProviderKind) -> Self {
        self.provider = provider;
        self
    }

    /// Overrides the primary and fast model names.
    #[must_use]
    pub fn with_models(
        mut self,
        primary_model: impl Into<String>,
        fast_model: impl Into<String>,
    ) -> Self {
        self.primary_model = primary_model.into();
        self.fast_model = fast_model.into();
        self
    }

    /// Appends additional turns onto the default queue.
    pub fn push_turns(&self, turns: impl IntoIterator<Item = MockScriptedTurn>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.default_queue.extend(turns);
        }
    }

    /// Registers scripted turns scoped to a specific logical `owner` (such as `"root"`,
    /// `"recipe:0"`, `"recipe:1"`, `"critic:pacing"`, `"critic:cultural_coherence"`).
    pub fn set_owner_turns(
        &self,
        owner: impl Into<String>,
        turns: impl IntoIterator<Item = MockScriptedTurn>,
    ) {
        if let Ok(mut guard) = self.state.lock() {
            guard
                .owner_queues
                .insert(owner.into(), turns.into_iter().collect());
        }
    }

    /// Returns a snapshot of every [`CompletionRequest`] dispatched to this mock backend.
    #[must_use]
    pub fn recorded_requests(&self) -> Vec<RecordedMockRequest> {
        self.state
            .lock()
            .map(|guard| guard.recorded_requests.clone())
            .unwrap_or_default()
    }
}

impl LlmBackend for ScriptedMockBackend {
    fn provider(&self) -> AiProviderKind {
        self.provider
    }

    fn primary_model(&self) -> &str {
        &self.primary_model
    }

    fn fast_model(&self) -> &str {
        &self.fast_model
    }

    fn build_agent_builder(&self, model_name: &str, owner: &str) -> Result<AgentBuilder> {
        let handlers = Handlers::default();
        let model_key = HandlerKey::from(format!("{owner}/model:{model_name}"));
        let serve = ScriptedMockServe {
            owner: owner.to_owned(),
            model: model_name.to_owned(),
            provider_name: self.provider.as_str().to_owned(),
            state: self.state.clone(),
        };
        handlers
            .register(model_key.clone(), serve)
            .map_err(|err| AiError::Provider(err.to_string()))?;

        Ok(AgentBuilder::over_handlers(handlers, owner, model_key)
            .name(owner)
            .record_content_telemetry(false))
    }
}

struct ScriptedMockServe {
    owner: String,
    model: String,
    provider_name: String,
    state: Arc<Mutex<MockBackendState>>,
}

impl Serve for ScriptedMockServe {
    type Family = family::Completion;

    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: rig_core::effect::model_key(&self.model),
            family: FamilyDescriptor::Completion {
                model: ModelRef::from(self.model.clone()),
                capabilities: ProviderCapabilities::default(),
            },
            layers: Vec::new(),
        }
    }

    #[allow(clippy::too_many_lines)]
    async fn serve(&self, kind: EffectKind, _dispatch: Dispatch) -> Reply {
        let (request, stream) = match kind {
            EffectKind::Completion { request, stream } => (request, stream),
            other => {
                return Reply::Outcome(Err(ErrorReport::new(
                    ErrorKind::HandlerUnavailable,
                    format!(
                        "mock completion handler cannot serve {} effect",
                        other.name()
                    ),
                )));
            }
        };

        let (turn_opt, call_seq_base) = {
            let Ok(mut guard) = self.state.lock() else {
                return Reply::Outcome(Err(ErrorReport::new(
                    ErrorKind::Internal,
                    "mock backend state lock poisoned",
                )));
            };
            guard.recorded_requests.push(RecordedMockRequest {
                owner: self.owner.clone(),
                model: self.model.clone(),
                stream,
                request: (*request).clone(),
            });
            let next_turn = guard
                .owner_queues
                .get_mut(&self.owner)
                .and_then(VecDeque::pop_front)
                .or_else(|| guard.default_queue.pop_front());
            let seq = guard.next_call_seq;
            guard.next_call_seq = guard.next_call_seq.saturating_add(16);
            (next_turn, seq)
        };

        let Some(turn) = turn_opt else {
            return Reply::Outcome(Err(ErrorReport::new(
                ErrorKind::Provider,
                format!(
                    "ScriptedMockBackend exhausted all scripted turns for owner '{}'",
                    self.owner
                ),
            )));
        };

        if let Some(error_msg) = turn.error {
            let delay = Duration::from_millis(turn.delay_ms);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            return Reply::Outcome(Err(ErrorReport::new(ErrorKind::Provider, error_msg)));
        }

        let origin = Origin::new("gemini.generate_content", &self.provider_name, &self.model);
        let usage = Usage::from(turn.usage);

        let mut choice = Vec::new();
        let mut raw_parts = Vec::new();

        if let Some(reasoning_text) = &turn.reasoning {
            let mut block = AssistantContent::Reasoning(Reasoning::new(reasoning_text.clone()));
            if let Some(sig) = &turn.thought_signature {
                let native_part = json!({
                    "thought": true,
                    "text": reasoning_text,
                    "thoughtSignature": sig,
                });
                block = block.with_native(native_part.clone());
                raw_parts.push(native_part);
            }
            choice.push(block);
        }

        if let Some(text) = &turn.text {
            let mut block = AssistantContent::Text(Text::new(text.clone()));
            if let Some(sig) = &turn.thought_signature {
                let native_part = json!({
                    "text": text,
                    "thoughtSignature": sig,
                });
                block = block.with_native(native_part.clone());
                raw_parts.push(native_part);
            }
            choice.push(block);
        }

        for (idx, tc) in turn.tool_calls.iter().enumerate() {
            let Ok(tool_name) = ToolName::new(tc.name.clone()) else {
                return Reply::Outcome(Err(ErrorReport::new(
                    ErrorKind::Provider,
                    format!("invalid scripted tool name '{}'", tc.name),
                )));
            };
            let id_str = tc
                .call_id
                .clone()
                .unwrap_or_else(|| format!("mock_call_{}", call_seq_base + idx as u64));
            let call = ToolCall::new(
                CallId::from_wire(id_str),
                ToolFunction::new(tool_name, tc.arguments.clone()),
            );
            let sig_opt = tc
                .thought_signature
                .as_ref()
                .or(turn.thought_signature.as_ref());
            let mut block = AssistantContent::ToolCall(call);
            if let Some(sig) = sig_opt {
                let native_part = json!({
                    "functionCall": {
                        "name": tc.name,
                        "args": tc.arguments,
                    },
                    "thoughtSignature": sig,
                });
                block = block.with_native(native_part.clone());
                raw_parts.push(native_part);
            }
            choice.push(block);
        }

        let finish_reason = if turn.tool_calls.is_empty() {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        };

        let raw = if raw_parts.is_empty() {
            if let Some(sig) = &turn.thought_signature {
                json!({
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [{ "thoughtSignature": sig }]
                        }
                    }]
                })
            } else {
                Value::Null
            }
        } else {
            json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": raw_parts,
                    }
                }]
            })
        };

        let response = CompletionResponse::new(choice.clone(), usage, origin.clone(), raw)
            .with_finish_reason(finish_reason);

        let delay = Duration::from_millis(turn.delay_ms);

        if !stream {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            return Reply::Outcome(Ok(Answered::Completion(Arc::new(response))));
        }

        // Build full streaming event sequence so Rig fires on_reasoning_delta, on_text_delta,
        // and on_tool_call_delta identically to a live streaming provider!
        let mut items: Vec<std::result::Result<Relayed, ErrorReport>> = Vec::new();
        items.push(Ok(Relayed::Origin(origin)));

        for (idx, content) in choice.into_iter().enumerate() {
            let part = Part::new(u32::try_from(idx).unwrap_or(u32::MAX));
            match &content {
                AssistantContent::Reasoning(r) => {
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::Start {
                        part,
                        kind: PartKind::Reasoning,
                        name: None,
                    }))));
                    for chunk in split_delta_chunks(&r.text, 24) {
                        items.push(Ok(Relayed::Item(Item::Event(StreamEvent::Reasoning {
                            part,
                            text: chunk,
                        }))));
                    }
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::End {
                        part,
                        content,
                    }))));
                }
                AssistantContent::Text(t) => {
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::Start {
                        part,
                        kind: PartKind::Text,
                        name: None,
                    }))));
                    for chunk in split_delta_chunks(&t.text, 24) {
                        items.push(Ok(Relayed::Item(Item::Event(StreamEvent::Text {
                            part,
                            text: chunk,
                        }))));
                    }
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::End {
                        part,
                        content,
                    }))));
                }
                AssistantContent::ToolCall(tc) => {
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::Start {
                        part,
                        kind: PartKind::ToolCall,
                        name: Some(tc.function.name.clone()),
                    }))));
                    let raw_args = tc.function.raw_arguments();
                    if !raw_args.is_empty() {
                        items.push(Ok(Relayed::Item(Item::Event(StreamEvent::Arguments {
                            part,
                            json: raw_args,
                        }))));
                    }
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::End {
                        part,
                        content,
                    }))));
                }
                _ => {
                    items.push(Ok(Relayed::Item(Item::Event(StreamEvent::End {
                        part,
                        content,
                    }))));
                }
            }
        }

        items.push(Ok(Relayed::Usage(usage)));
        items.push(Ok(Relayed::Done(Arc::new(response))));

        let relayed_stream = futures::stream::once(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            futures::stream::iter(items)
        })
        .flatten();

        Reply::Stream(Box::pin(relayed_stream))
    }
}

fn split_delta_chunks(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut count = 0_usize;
    for ch in text.chars() {
        current.push(ch);
        count += 1;
        if count >= max_chars {
            chunks.push(std::mem::take(&mut current));
            count = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}
