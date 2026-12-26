import { Cpu, KeyRound, ShieldCheck, Sliders, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import type {
  AiProviderKindDto,
  AiSettingsStatusDto,
  AiThinkingLevelDto,
  EmbeddingProgressEventDto,
  EmbeddingStatusDto,
  PlaylistDto,
  UpdateAiSettingsRequest,
} from "../bindings";
import { AI_PROVIDER_META, THINKING_LEVEL_OPTIONS, providerDisplayName } from "../utils/setIde";

interface AiSettingsModalProps {
  readonly settings: AiSettingsStatusDto | null;
  readonly saving: boolean;
  readonly embeddingStatus: EmbeddingStatusDto | null;
  readonly embeddingProgress: EmbeddingProgressEventDto | null;
  readonly playlists: readonly PlaylistDto[];
  readonly onSave: (req: UpdateAiSettingsRequest) => void;
  readonly onDeleteApiKey: (provider: AiProviderKindDto) => void;
  readonly onTriggerBackfill: (priorityPlaylistId: number | null) => void;
  readonly onClose: () => void;
}

function flattenLeafPlaylists(nodes: readonly PlaylistDto[]): PlaylistDto[] {
  const out: PlaylistDto[] = [];
  for (const node of nodes) {
    if (!node.is_folder) {
      out.push(node);
    }
    if (node.children.length > 0) {
      out.push(...flattenLeafPlaylists(node.children));
    }
  }
  return out;
}

export function AiSettingsModal({
  settings,
  saving,
  embeddingStatus,
  embeddingProgress,
  playlists,
  onSave,
  onDeleteApiKey,
  onTriggerBackfill,
  onClose,
}: AiSettingsModalProps) {
  const [provider, setProvider] = useState<AiProviderKindDto>(settings?.provider ?? "gemini");
  const [primaryModel, setPrimaryModel] = useState<string>(
    settings?.primary_model ?? "gemini-4-neon",
  );
  const [primaryThinkingLevel, setPrimaryThinkingLevel] = useState<AiThinkingLevelDto>(
    settings?.primary_thinking_level ?? "medium",
  );
  const [fastModel, setFastModel] = useState<string>(settings?.fast_model ?? "gemini-helium");
  const [fastThinkingLevel, setFastThinkingLevel] = useState<AiThinkingLevelDto>(
    settings?.fast_thinking_level ?? "low",
  );
  const [voiceModel, setVoiceModel] = useState<string>(settings?.voice_model ?? "gemini-live-1");
  const [baseUrl, setBaseUrl] = useState<string>(settings?.base_url ?? "");
  const [enableContextCache, setEnableContextCache] = useState<boolean>(
    settings?.enable_context_cache ?? true,
  );
  const [otlpEndpoint, setOtlpEndpoint] = useState<string>(settings?.otlp_endpoint ?? "");
  // Strictly write-only password field — NEVER populated from backend status DTO!
  const [apiKeyDraft, setApiKeyDraft] = useState<string>("");
  const [priorityPlaylistId, setPriorityPlaylistId] = useState<string>("");

  useEffect(() => {
    if (settings === null) return;
    setProvider(settings.provider);
    setPrimaryModel(settings.primary_model);
    setPrimaryThinkingLevel(settings.primary_thinking_level);
    setFastModel(settings.fast_model);
    setFastThinkingLevel(settings.fast_thinking_level);
    setVoiceModel(settings.voice_model);
    setBaseUrl(settings.base_url ?? "");
    setEnableContextCache(settings.enable_context_cache);
    setOtlpEndpoint(settings.otlp_endpoint ?? "");
  }, [settings]);

  const leafPlaylists = flattenLeafPlaylists(playlists);
  const configuredProviders = settings?.configured_providers ?? [];
  const isProviderConfigured = configuredProviders.includes(provider);
  const activeMeta = AI_PROVIDER_META.find((m) => m.kind === provider);

  const handleProviderSelect = (next: AiProviderKindDto): void => {
    setProvider(next);
    setApiKeyDraft("");
    const meta = AI_PROVIDER_META.find((m) => m.kind === next);
    if (meta !== undefined && next !== settings?.provider) {
      setPrimaryModel(meta.defaultPrimary);
      setPrimaryThinkingLevel(meta.defaultPrimaryThinking);
      setFastModel(meta.defaultFast);
      setFastThinkingLevel(meta.defaultFastThinking);
      setVoiceModel(meta.defaultVoice);
    }
  };

  const handleSave = (): void => {
    const trimmedKey = apiKeyDraft.trim();
    const trimmedBase = baseUrl.trim();
    const trimmedOtlp = otlpEndpoint.trim();

    onSave({
      provider,
      primary_model: primaryModel.trim() || null,
      primary_thinking_level: primaryThinkingLevel,
      fast_model: fastModel.trim() || null,
      fast_thinking_level: fastThinkingLevel,
      voice_model: voiceModel.trim() || null,
      base_url: trimmedBase.length > 0 ? trimmedBase : null,
      clear_base_url: trimmedBase.length === 0,
      enable_context_cache: enableContextCache,
      otlp_endpoint: trimmedOtlp.length > 0 ? trimmedOtlp : null,
      clear_otlp_endpoint: trimmedOtlp.length === 0,
      api_key: trimmedKey.length > 0 ? trimmedKey : null,
    });
    // Immediately wipe draft secret from React memory after write-only handoff
    setApiKeyDraft("");
  };

  const embPct =
    embeddingStatus !== null && embeddingStatus.total_tracks > 0
      ? Math.round((embeddingStatus.embedded_tracks / embeddingStatus.total_tracks) * 100)
      : 0;

  return (
    <dialog
      open
      className="modal-backdrop"
      aria-modal="true"
      aria-label="AI Provider Settings & Stage-2 CLAP Embeddings"
      data-testid="ai-settings-modal"
    >
      <div className="modal-card modal-lg">
        <div className="modal-header">
          <div className="modal-title-group">
            <Sliders size={16} className="brand-icon" />
            <h2>AI Settings, macOS Keychain &amp; Stage-2 CLAP</h2>
            <span className="mono-chip">Write-Only Keychain Secrets</span>
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close AI Settings"
            onClick={onClose}
          >
            <X size={15} />
          </button>
        </div>

        <div className="modal-body">
          {/* Provider Selector */}
          <div className="sync-block">
            <div className="sync-block-head">
              <span className="section-tag">LLM PROVIDER BACKEND (RIG-CORE)</span>
              <span className="mono-tiny">
                Configured:{" "}
                {configuredProviders.length > 0 ? configuredProviders.join(", ") : "none"}
              </span>
            </div>
            <div className="provider-grid">
              {AI_PROVIDER_META.map((item) => {
                const selected = provider === item.kind;
                const hasKey = configuredProviders.includes(item.kind);
                return (
                  <button
                    key={item.kind}
                    type="button"
                    aria-pressed={selected}
                    className={`provider-card ${selected ? "selected" : ""}`}
                    data-testid={`ai-provider-${item.kind}`}
                    onClick={() => {
                      handleProviderSelect(item.kind);
                    }}
                  >
                    <span className="provider-name">{item.label}</span>
                    <span className={`badge ${hasKey ? "badge-green" : "badge-slate"}`}>
                      {hasKey ? "Key Stored" : item.requiresKey ? "No Key" : "Local/Mock"}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="sync-columns">
            {/* Left Column: Models & Write-Only Keychain API Key */}
            <div className="sync-col">
              <div className="sync-block">
                <div className="sync-block-head">
                  <span className="section-tag">MODEL CONFIGURATION</span>
                  <span className="mono-tiny">{providerDisplayName(provider)}</span>
                </div>
                <label className="policy-field">
                  <span>Primary Orchestrator Model</span>
                  <input
                    type="text"
                    className="studio-input mono"
                    value={primaryModel}
                    data-testid="ai-primary-model-input"
                    onChange={(e) => {
                      setPrimaryModel(e.target.value);
                    }}
                  />
                </label>
                <label className="policy-field">
                  <span>Primary Thinking Level</span>
                  <select
                    className="studio-input mono"
                    value={primaryThinkingLevel}
                    data-testid="ai-primary-thinking-select"
                    onChange={(e) => {
                      setPrimaryThinkingLevel(e.target.value as AiThinkingLevelDto);
                    }}
                  >
                    {THINKING_LEVEL_OPTIONS.map((opt) => (
                      <option key={opt.level} value={opt.level}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="policy-field">
                  <span>Fast Fan-Out Subagent Model</span>
                  <input
                    type="text"
                    className="studio-input mono"
                    value={fastModel}
                    data-testid="ai-fast-model-input"
                    onChange={(e) => {
                      setFastModel(e.target.value);
                    }}
                  />
                </label>
                <label className="policy-field">
                  <span>Fast Fan-Out Thinking Level</span>
                  <select
                    className="studio-input mono"
                    value={fastThinkingLevel}
                    data-testid="ai-fast-thinking-select"
                    onChange={(e) => {
                      setFastThinkingLevel(e.target.value as AiThinkingLevelDto);
                    }}
                  >
                    {THINKING_LEVEL_OPTIONS.map((opt) => (
                      <option key={opt.level} value={opt.level}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="policy-field">
                  <span>Voice Model (Reserved for Phase 3 Live)</span>
                  <input
                    type="text"
                    className="studio-input mono"
                    value={voiceModel}
                    data-testid="ai-voice-model-input"
                    onChange={(e) => {
                      setVoiceModel(e.target.value);
                    }}
                  />
                </label>
                <label className="policy-field">
                  <span>Custom Base URL (Optional — Ollama / MLX / Proxy)</span>
                  <input
                    type="text"
                    className="studio-input mono"
                    placeholder="e.g. http://localhost:11434/v1"
                    value={baseUrl}
                    data-testid="ai-base-url-input"
                    onChange={(e) => {
                      setBaseUrl(e.target.value);
                    }}
                  />
                </label>
              </div>

              <div className="sync-block">
                <div className="sync-block-head">
                  <span className="section-tag">
                    <KeyRound size={11} /> WRITE-ONLY KEYCHAIN API KEY
                  </span>
                  <span
                    className={`badge ${isProviderConfigured ? "badge-green" : "badge-amber"}`}
                    data-testid="api-key-status"
                  >
                    {isProviderConfigured
                      ? "Configured in Keychain"
                      : activeMeta?.requiresKey === false
                        ? "Key Optional"
                        : "Not Configured"}
                  </span>
                </div>
                <p className="hint-text">
                  Keys are written directly to OS Keychain (<code>dev.opendj.desktop</code>) and are{" "}
                  <strong>never</strong> echoed back to the WebView, stored in SQLite, or logged.
                </p>
                <div className="input-with-btn">
                  <input
                    type="password"
                    autoComplete="off"
                    className="studio-input mono"
                    placeholder={
                      isProviderConfigured
                        ? "Enter new key to rotate stored secret…"
                        : "Paste provider API key (write-only)…"
                    }
                    aria-label="Provider API Key"
                    value={apiKeyDraft}
                    data-testid="ai-api-key-input"
                    onChange={(e) => {
                      setApiKeyDraft(e.target.value);
                    }}
                  />
                  {isProviderConfigured && (
                    <button
                      type="button"
                      className="btn-danger btn-xs"
                      disabled={saving}
                      data-testid="delete-ai-key-btn"
                      onClick={() => {
                        onDeleteApiKey(provider);
                      }}
                    >
                      <Trash2 size={12} />
                      <span>Delete</span>
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Right Column: Context Cache, Opt-In OTLP, & Stage-2 LAION-CLAP */}
            <div className="sync-col">
              <div className="sync-block">
                <span className="section-tag">CONTEXT CACHING &amp; TELEMETRY</span>
                <label className="checkbox-inline-row">
                  <input
                    type="checkbox"
                    checked={enableContextCache}
                    data-testid="ai-context-cache-toggle"
                    onChange={(e) => {
                      setEnableContextCache(e.target.checked);
                    }}
                  />
                  <span>Enable Gemini Explicit Context Caching (cachedContents)</span>
                </label>
                <label className="policy-field">
                  <span>
                    Opt-In OpenTelemetry OTLP Endpoint (Arize Phoenix / Langfuse / Jaeger)
                  </span>
                  <input
                    type="text"
                    className="studio-input mono"
                    placeholder="e.g. http://localhost:4318/v1/traces"
                    value={otlpEndpoint}
                    data-testid="ai-otlp-endpoint-input"
                    onChange={(e) => {
                      setOtlpEndpoint(e.target.value);
                    }}
                  />
                </label>
              </div>

              <div className="sync-block" data-testid="clap-settings-section">
                <div className="sync-block-head">
                  <span className="section-tag">
                    <Cpu size={11} /> STAGE-2 LAION-CLAP EMBEDDINGS
                  </span>
                  <span
                    className={`badge ${
                      embeddingStatus?.models_installed ? "badge-green" : "badge-amber"
                    }`}
                    data-testid="clap-installed-badge"
                  >
                    {embeddingStatus?.models_installed ? "Weights Installed" : "Weights Missing"}
                  </span>
                </div>

                {embeddingStatus !== null && (
                  <>
                    <div className="progress-head mono-tiny">
                      <span>Model: {embeddingStatus.model_id}</span>
                      <span data-testid="clap-embedded-ratio">
                        {String(embeddingStatus.embedded_tracks)} /{" "}
                        {String(embeddingStatus.total_tracks)} tracks ({String(embPct)}%)
                      </span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${String(embPct)}%` }} />
                    </div>
                    {embeddingProgress?.message !== null &&
                      embeddingProgress?.message !== undefined && (
                        <div className="mono-tiny" data-testid="clap-progress-msg">
                          {embeddingProgress.message}
                        </div>
                      )}
                    {embeddingStatus.last_error !== null && (
                      <div className="banner banner-warning">{embeddingStatus.last_error}</div>
                    )}
                  </>
                )}

                <label className="policy-field">
                  <span>Crate Priority Playlist (Embedded First)</span>
                  <select
                    className="studio-select"
                    value={priorityPlaylistId}
                    data-testid="clap-priority-playlist-select"
                    onChange={(e) => {
                      setPriorityPlaylistId(e.target.value);
                    }}
                  >
                    <option value="">All Library Tracks (Default Order)</option>
                    {leafPlaylists.map((pl) => (
                      <option key={pl.id} value={String(pl.id)}>
                        {pl.name} ({String(pl.track_count)} tracks)
                      </option>
                    ))}
                  </select>
                </label>

                <button
                  type="button"
                  className="btn-ghost btn-xs btn-active-cyan"
                  disabled={embeddingStatus?.running === true}
                  data-testid="trigger-clap-backfill-btn"
                  onClick={() => {
                    const parsed =
                      priorityPlaylistId.length > 0
                        ? Number.parseInt(priorityPlaylistId, 10)
                        : null;
                    onTriggerBackfill(parsed !== null && !Number.isNaN(parsed) ? parsed : null);
                  }}
                >
                  <Cpu size={12} />
                  <span>
                    {embeddingStatus?.running
                      ? "Embedding Phrase Windows…"
                      : "Trigger Crate-Prioritized CLAP Backfill"}
                  </span>
                </button>
              </div>
            </div>
          </div>

          <div className="modal-footer-inline">
            <button type="button" className="btn-ghost" onClick={onClose}>
              Close
            </button>
            <button
              type="button"
              className="btn-primary"
              disabled={saving}
              data-testid="save-ai-settings-btn"
              onClick={handleSave}
            >
              <ShieldCheck size={14} />
              <span>{saving ? "Saving…" : "Save AI Settings"}</span>
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
