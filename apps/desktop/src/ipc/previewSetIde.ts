import type {
  AiFeedbackTagDto,
  AiProviderKindDto,
  AiSettingsStatusDto,
  AiTraceDetailDto,
  AiTraceFeedbackDto,
  AiTraceSpanDto,
  AiTraceSummaryDto,
  ApplySetProposalRequest,
  ArcActSpecDto,
  BridgeHopDto,
  BridgePathDto,
  BridgePathsDto,
  CancelSetIdeTurnRequest,
  ClarifyingQuestionBatchDto,
  CreateSetPlanRequest,
  EmbeddingProgressEventDto,
  EmbeddingStatusDto,
  ExportTraceEvalCaseRequest,
  ExportTraceEvalCaseResultDto,
  FindBridgeRequest,
  ListAiTracesRequest,
  ModeCompatDto,
  PendingSetProposalDto,
  PivotCandidateDto,
  PivotExploreRequest,
  PivotLaneDto,
  PivotLaneResultDto,
  PivotProposalsDto,
  PlannedTransitionDto,
  RevertSetRevisionRequest,
  RunSetIdeTurnRequest,
  RunSetIdeTurnResultDto,
  SetIdeAgentEventDto,
  SetLengthTargetDto,
  SetPlanAuthorDto,
  SetPlanDetailDto,
  SetPlanMessageDto,
  SetPlanRevisionSummaryDto,
  SetPlanSummaryDto,
  SetSlotDto,
  SolveSetArcRequest,
  StyleProfileSummaryDto,
  SubmitTraceFeedbackRequest,
  ToggleSetSlotPinRequest,
  TrackDto,
  TrackMirDetailDto,
  TransitionArchetypeDto,
  TransitionLintDto,
  TransitionRecipeDto,
  UpdateAiSettingsRequest,
} from "../bindings";

interface PreviewSetIdeHost {
  readonly tracks: readonly TrackDto[];
  ensureTrackMir(track: TrackDto): TrackMirDetailDto;
  evaluateCompat(
    trackA: TrackDto,
    trackB: TrackDto,
    targetBpm: number,
    keyLockEnabled: boolean,
  ): ModeCompatDto;
  buildRecipes(
    trackA: TrackDto,
    mirA: TrackMirDetailDto,
    trackB: TrackDto,
    mirB: TrackMirDetailDto,
    targetBpm: number,
    recommendedKeyLock: boolean,
  ): TransitionRecipeDto[];
  lintTransition(
    trackA: TrackDto,
    mirA: TrackMirDetailDto,
    trackB: TrackDto,
    mirB: TrackMirDetailDto,
    recipe: TransitionRecipeDto,
    compatOff: ModeCompatDto,
  ): TransitionLintDto[];
  markClapEmbeddingsReady(count: number): void;
}

interface StoredRevisionSnapshot {
  readonly summary: SetPlanRevisionSummaryDto;
  readonly styleProfileId: string;
  readonly lengthTarget: SetLengthTargetDto;
  readonly acts: ArcActSpecDto[];
  readonly slots: SetSlotDto[];
  readonly transitions: PlannedTransitionDto[];
  readonly totalDurationSec: number;
  readonly lintErrors: number;
  readonly lintWarnings: number;
  readonly artistCooldownSlots: number;
  readonly allowKeyLockOff: boolean;
  readonly maxBpmDriftPct: number;
}

interface StoredPlan {
  id: string;
  title: string;
  prompt: string;
  activeRevision: number;
  createdAt: number;
  updatedAt: number;
  revisions: StoredRevisionSnapshot[];
  messages: SetPlanMessageDto[];
}

interface StoredPendingOp {
  readonly kind: "replace_slot" | "repair_transition_recipe";
  readonly slotIndex?: number;
  readonly replacementSlot?: SetSlotDto;
  readonly transitionIndex?: number;
  readonly repairedRecipe?: TransitionRecipeDto;
  readonly patchJson: string;
  readonly description: string;
}

interface StoredPendingProposal {
  readonly planId: string;
  readonly proposal: PendingSetProposalDto;
  readonly ops: readonly StoredPendingOp[];
}

const DEFAULT_STYLE_PROFILE: StyleProfileSummaryDto = {
  id: "house_marathon",
  display_name: "House Marathon",
  phrase_unit_bars: 16,
  default_overlap_bars: 16,
  bpm_min: 122,
  bpm_max: 130,
  target_tracks_per_hour_min: 12,
  target_tracks_per_hour_max: 16,
  default_arc_shape: "rolling_waves",
  artist_cooldown_slots: 6,
  allow_key_lock_off_snap: true,
  max_beatmatch_pct: 0.065,
  allowed_modes: ["beatmatched_blend", "tempo_glide", "loop_bridge"],
  preferred_archetypes: ["bass_swap", "outro_active_loop", "vocal_mid_scoop", "hpf_washout"],
};

const BUILTIN_STYLE_PROFILES: readonly StyleProfileSummaryDto[] = [
  DEFAULT_STYLE_PROFILE,
  {
    id: "tech_house_club",
    display_name: "Tech House Club",
    phrase_unit_bars: 8,
    default_overlap_bars: 16,
    bpm_min: 124,
    bpm_max: 132,
    target_tracks_per_hour_min: 14,
    target_tracks_per_hour_max: 20,
    default_arc_shape: "slow_build_peak",
    artist_cooldown_slots: 5,
    allow_key_lock_off_snap: true,
    max_beatmatch_pct: 0.065,
    allowed_modes: ["beatmatched_blend", "loop_bridge", "tempo_glide"],
    preferred_archetypes: ["bass_swap", "hpf_washout", "outro_active_loop", "drop_swap"],
  },
  {
    id: "progressive_festival",
    display_name: "Progressive Festival",
    phrase_unit_bars: 16,
    default_overlap_bars: 24,
    bpm_min: 124,
    bpm_max: 130,
    target_tracks_per_hour_min: 10,
    target_tracks_per_hour_max: 14,
    default_arc_shape: "front_loaded_plateau",
    artist_cooldown_slots: 6,
    allow_key_lock_off_snap: true,
    max_beatmatch_pct: 0.06,
    allowed_modes: ["beatmatched_blend", "tempo_glide", "breakdown_hard_cut"],
    preferred_archetypes: ["lpf_reveal", "bass_swap", "vocal_mid_scoop", "tempo_glide_blend"],
  },
  {
    id: "open_format",
    display_name: "Open Format",
    phrase_unit_bars: 4,
    default_overlap_bars: 8,
    bpm_min: 95,
    bpm_max: 138,
    target_tracks_per_hour_min: 20,
    target_tracks_per_hour_max: 32,
    default_arc_shape: "genre_journey",
    artist_cooldown_slots: 4,
    allow_key_lock_off_snap: false,
    max_beatmatch_pct: 0.08,
    allowed_modes: [
      "quick_phrase_cut",
      "breakdown_hard_cut",
      "echo_out_cut",
      "backspin_cut",
      "wordplay_bridge",
      "half_double_time",
    ],
    preferred_archetypes: ["quick_cut", "drop_swap", "breakdown_cut", "bass_swap"],
  },
  {
    id: "hiphop_quickmix",
    display_name: "Hip-Hop Quickmix",
    phrase_unit_bars: 4,
    default_overlap_bars: 4,
    bpm_min: 82,
    bpm_max: 108,
    target_tracks_per_hour_min: 26,
    target_tracks_per_hour_max: 40,
    default_arc_shape: "genre_journey",
    artist_cooldown_slots: 4,
    allow_key_lock_off_snap: false,
    max_beatmatch_pct: 0.06,
    allowed_modes: ["quick_phrase_cut", "wordplay_bridge", "echo_out_cut", "half_double_time"],
    preferred_archetypes: ["quick_cut", "drop_swap", "breakdown_cut"],
  },
  {
    id: "dnb_roller",
    display_name: "DnB Roller",
    phrase_unit_bars: 16,
    default_overlap_bars: 16,
    bpm_min: 170,
    bpm_max: 178,
    target_tracks_per_hour_min: 24,
    target_tracks_per_hour_max: 34,
    default_arc_shape: "roller_plateau",
    artist_cooldown_slots: 6,
    allow_key_lock_off_snap: false,
    max_beatmatch_pct: 0.05,
    allowed_modes: ["double_drop", "beatmatched_blend", "loop_bridge"],
    preferred_archetypes: ["double_drop", "bass_swap", "drop_swap", "hpf_washout"],
  },
];

const PIVOT_LANE_LABELS: Record<PivotLaneDto, string> = {
  maintain: "Maintain Groove",
  pivot_soulful_deep: "Pivot → Soulful / Deep",
  pivot_techno_peak: "Pivot → Techno / Peak",
  energy_lift: "Energy Lift (+12)",
  breather_reset: "Breather / Reset (-15)",
};

const PIVOT_LANES_ORDER: readonly PivotLaneDto[] = [
  "maintain",
  "pivot_soulful_deep",
  "pivot_techno_peak",
  "energy_lift",
  "breather_reset",
];

export function redactSensitiveText(input: string): string {
  return input
    .replace(/AIza[0-9A-Za-z\-_]{12,}/g, "[REDACTED_API_KEY]")
    .replace(/sk-[0-9A-Za-z\-_]{10,}/g, "[REDACTED_API_KEY]")
    .replace(/Bearer\s+[0-9A-Za-z\-_.~+/]+=*/gi, "Bearer [REDACTED_TOKEN]")
    .replace(/(x-goog-api-key["':\s=]+)[^\s"',}]+/gi, "$1[REDACTED_API_KEY]");
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function deterministicSimilarity(idA: number, idB: number): number {
  const hash = Math.abs(Math.sin(idA * 12.9898 + idB * 78.233) * 43758.5453);
  const frac = hash - Math.floor(hash);
  return Number((0.64 + frac * 0.32).toFixed(3));
}

function buildDefaultActsForProfile(profile: StyleProfileSummaryDto): ArcActSpecDto[] {
  const minBpm = profile.bpm_min;
  const maxBpm = profile.bpm_max;
  const midBpm = Number(((minBpm + maxBpm) / 2).toFixed(1));

  switch (profile.default_arc_shape) {
    case "rolling_waves":
      return [
        {
          name: "Act 1: Warm-Up & Deep Grooves",
          fraction: 0.25,
          target_energy_start: 44,
          target_energy_end: 66,
          target_bpm_min: minBpm,
          target_bpm_max: midBpm,
          style_profile_id: null,
          vibe_tags: ["warm", "deep", "percussive"],
          vibe_prompt: "Hypnotic opening rollers setting the room pocket",
        },
        {
          name: "Act 2: Rolling Club Drive",
          fraction: 0.3,
          target_energy_start: 66,
          target_energy_end: 82,
          target_bpm_min: midBpm - 1,
          target_bpm_max: maxBpm - 1,
          style_profile_id: null,
          vibe_tags: ["rolling", "groove", "bassline"],
          vibe_prompt: "Relentless locked-groove dancefloor momentum",
        },
        {
          name: "Act 3: Peak Weapons & Lift",
          fraction: 0.25,
          target_energy_start: 78,
          target_energy_end: 94,
          target_bpm_min: midBpm,
          target_bpm_max: maxBpm,
          style_profile_id: null,
          vibe_tags: ["peak", "anthemic", "driving"],
          vibe_prompt: "High-impact peak hour weapons with vocal tension",
        },
        {
          name: "Act 4: Sunrise Cooldown",
          fraction: 0.2,
          target_energy_start: 84,
          target_energy_end: 58,
          target_bpm_min: minBpm + 1,
          target_bpm_max: midBpm,
          style_profile_id: null,
          vibe_tags: ["sunrise", "melodic", "soulful"],
          vibe_prompt: "Warm melodic sunrise release",
        },
      ];
    case "front_loaded_plateau":
      return [
        {
          name: "Act 1: Festival Intro Lift",
          fraction: 0.2,
          target_energy_start: 64,
          target_energy_end: 86,
          target_bpm_min: minBpm,
          target_bpm_max: midBpm,
          style_profile_id: null,
          vibe_tags: ["progressive", "euphoric"],
          vibe_prompt: "Immediate mainstage tension build",
        },
        {
          name: "Act 2: Mainstage Plateau",
          fraction: 0.55,
          target_energy_start: 86,
          target_energy_end: 95,
          target_bpm_min: midBpm,
          target_bpm_max: maxBpm,
          style_profile_id: null,
          vibe_tags: ["anthemic", "peak"],
          vibe_prompt: "Sustained festival euphoria",
        },
        {
          name: "Act 3: Encore & Closing",
          fraction: 0.25,
          target_energy_start: 92,
          target_energy_end: 78,
          target_bpm_min: midBpm,
          target_bpm_max: maxBpm,
          style_profile_id: null,
          vibe_tags: ["emotional", "closing"],
          vibe_prompt: "Memorable hands-in-the-air finale",
        },
      ];
    case "slow_build_peak":
    case "roller_plateau":
    case "genre_journey":
      return [
        {
          name: "Act 1: Foundation & Pocket",
          fraction: 0.3,
          target_energy_start: 52,
          target_energy_end: 72,
          target_bpm_min: minBpm,
          target_bpm_max: midBpm,
          style_profile_id: null,
          vibe_tags: ["groove", "tight"],
          vibe_prompt: "Establish groove identity and crowd trust",
        },
        {
          name: "Act 2: Escalation & Texture",
          fraction: 0.35,
          target_energy_start: 72,
          target_energy_end: 88,
          target_bpm_min: midBpm,
          target_bpm_max: maxBpm,
          style_profile_id: null,
          vibe_tags: ["driving", "percussive"],
          vibe_prompt: "Escalate tension with crisp phrase transitions",
        },
        {
          name: "Act 3: Peak & Resolution",
          fraction: 0.35,
          target_energy_start: 88,
          target_energy_end: 76,
          target_bpm_min: midBpm,
          target_bpm_max: maxBpm,
          style_profile_id: null,
          vibe_tags: ["peak", "release"],
          vibe_prompt: "Deliver peak energy then resolve cleanly",
        },
      ];
  }
}

function isAmbiguousPrompt(prompt: string): boolean {
  const trimmed = prompt.trim().toLowerCase();
  if (trimmed.length === 0) {
    return true;
  }
  const hasConcreteCue =
    /\b(\d+\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|track|tracks|slot|slots))\b/.test(
      trimmed,
    ) ||
    /\b(swap|replace|fix|repair|vocal|clash|darker|deeper|peak|sunrise|warm|roller|bridge|pivot|act\s*\d|house|techno|progressive|dnb|hip|open format|club space|energy|bpm)\b/.test(
      trimmed,
    );
  if (hasConcreteCue) {
    return false;
  }
  return (
    trimmed.length < 36 ||
    /^(build|make|create|plan|start|generate)\s+(a|me\s+a|new)?\s*(dj\s+)?set\b/.test(trimmed)
  );
}

/**
 * Deterministic, zero-network Phase-2 Set IDE, Vibe-Pivot, Bridge Pathfinder, Rig Trace Inspector,
 * Keychain-safe AI Settings, and Stage-2 CLAP Embedding parity engine for browser preview & E2E.
 */
export class PreviewSetIdeEngine {
  private readonly host: PreviewSetIdeHost;
  private readonly plans = new Map<string, StoredPlan>();
  private readonly pendingProposals = new Map<string, StoredPendingProposal>();
  private readonly traces = new Map<string, AiTraceDetailDto>();
  private readonly activeTurnCancels = new Map<string, { cancelled: boolean }>();
  private readonly agentListeners = new Set<(event: SetIdeAgentEventDto) => void>();
  private readonly embeddingListeners = new Set<(event: EmbeddingProgressEventDto) => void>();

  private nextPlanSeq = 1;
  private nextMsgId = 1;
  private nextTraceSeq = 1;
  private nextFeedbackId = 1;
  private nextProposalSeq = 1;

  // Non-secret settings + write-only secret map (NEVER echoed in AiSettingsStatusDto!)
  private aiProvider: AiProviderKindDto = "gemini";
  private primaryModel = "gemini-4-neon";
  private primaryThinkingLevel: AiSettingsStatusDto["primary_thinking_level"] = "medium";
  private fastModel = "gemini-helium";
  private fastThinkingLevel: AiSettingsStatusDto["fast_thinking_level"] = "low";
  private voiceModel = "gemini-live-1";
  private baseUrl: string | null = null;
  private enableContextCache = true;
  private otlpEndpoint: string | null = null;
  private readonly writeOnlySecrets = new Map<AiProviderKindDto, string>([
    ["mock", "internal-preview-mock"],
  ]);

  // Stage-2 CLAP embedding state
  private readonly embeddingModelId = "laion_clap_music_v1";
  private embeddingModelsInstalled = true;
  private embeddedTracks = 312;
  private embeddingRunning = false;
  private embeddingPriorityPlaylistId: number | null = null;
  private embeddingLastError: string | null = null;

  constructor(host: PreviewSetIdeHost) {
    this.host = host;
    this.seedInitialPlanAndTrace();
  }

  private getProfile(id: string | null | undefined): StyleProfileSummaryDto {
    const found = BUILTIN_STYLE_PROFILES.find((p) => p.id === id);
    return found ?? DEFAULT_STYLE_PROFILE;
  }

  private seedInitialPlanAndTrace(): void {
    const initial = this.createSetPlanSync({
      title: "Club Space Sunrise — 1h Warmup",
      prompt: "Rolling 1-hour house & melodic techno warmup building cleanly to peak",
      style_profile_id: "house_marathon",
      length_target: { kind: "duration_minutes", minutes: 60 },
      acts: null,
    });
    const solved = this.solveSetArcSync({
      plan_id: initial.id,
      style_profile_id: "house_marathon",
      length_target: { kind: "duration_minutes", minutes: 60 },
      acts: null,
      seed_track_uuids: null,
      pinned_slots: null,
      artist_cooldown_slots: null,
      allow_key_lock_off: null,
      max_bpm_drift_pct: null,
    });

    // Seed one historical trace so Trace Inspector is immediately rich even before a new agent turn
    const nowMs = Date.now() - 120_000;
    const traceId = `trace-seed-${String(this.nextTraceSeq++).padStart(4, "0")}`;
    const rootSpanId = `${traceId}-root`;
    const llmSpanId = `${traceId}-llm-1`;
    const toolSpanId = `${traceId}-tool-1`;
    const subPacingId = `${traceId}-sub-pacing`;
    const subCoherenceId = `${traceId}-sub-coherence`;
    const lintSpanId = `${traceId}-lint-1`;

    const spans: AiTraceSpanDto[] = [
      {
        span_id: rootSpanId,
        trace_id: traceId,
        parent_span_id: null,
        span_kind: "agent_turn",
        name: "set_ide_orchestrator",
        status: "ok",
        attributes_json: JSON.stringify({
          "gen_ai.system": "gemini",
          "gen_ai.request.model": "gemini-4-neon",
          "opendj.plan_id": solved.id,
          "opendj.style_profile": solved.style_profile_id,
        }),
        input_json: JSON.stringify({ prompt: solved.prompt, target_slots: solved.slots.length }),
        output_json: JSON.stringify({
          summary: `Solved ${String(solved.slots.length)}-slot arc with 0 blocking lints`,
        }),
        input_tokens: 1840,
        output_tokens: 612,
        latency_ms: 1420,
        started_at: nowMs,
        ended_at: nowMs + 1420,
      },
      {
        span_id: llmSpanId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        span_kind: "llm_call",
        name: "gemini-4-neon",
        status: "ok",
        attributes_json: JSON.stringify({
          "gen_ai.request.model": "gemini-4-neon",
          "gen_ai.usage.cached_tokens": 920,
          "gemini.thought_signature_present": true,
        }),
        input_json: JSON.stringify({ role: "user", prompt: solved.prompt }),
        output_json: JSON.stringify({
          tool_calls: ["solve_set_arc", "lint_set_plan"],
          reasoning_summary: "Selected rolling_waves 4-act contour matching House Marathon.",
        }),
        input_tokens: 1420,
        output_tokens: 340,
        latency_ms: 680,
        started_at: nowMs + 40,
        ended_at: nowMs + 720,
      },
      {
        span_id: toolSpanId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        span_kind: "tool_call",
        name: "solve_set_arc",
        status: "ok",
        attributes_json: JSON.stringify({ "opendj.solver.beam_width": 64 }),
        input_json: JSON.stringify({
          style_profile_id: "house_marathon",
          length_target: { kind: "duration_minutes", minutes: 60 },
        }),
        output_json: JSON.stringify({
          slots: solved.slots.length,
          duration_sec: solved.total_duration_sec,
        }),
        input_tokens: 0,
        output_tokens: 0,
        latency_ms: 184,
        started_at: nowMs + 730,
        ended_at: nowMs + 914,
      },
      {
        span_id: subPacingId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        span_kind: "subagent",
        name: "critic:pacing",
        status: "ok",
        attributes_json: JSON.stringify({
          "gen_ai.request.model": "gemini-helium",
          "opendj.fanout.semaphore_permits": 5,
        }),
        input_json: JSON.stringify({ acts: solved.acts.length, slots: solved.slots.length }),
        output_json: JSON.stringify({
          verdict: "smooth_contour",
          note: "Warm-up ramps cleanly into Act 2 without energy cliffs.",
        }),
        input_tokens: 210,
        output_tokens: 136,
        latency_ms: 290,
        started_at: nowMs + 920,
        ended_at: nowMs + 1210,
      },
      {
        span_id: subCoherenceId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        span_kind: "subagent",
        name: "critic:cultural_coherence",
        status: "ok",
        attributes_json: JSON.stringify({
          "gen_ai.request.model": "gemini-helium",
          "opendj.clap.embeddings_used": true,
        }),
        input_json: JSON.stringify({ style_profile_id: "house_marathon" }),
        output_json: JSON.stringify({
          verdict: "coherent",
          note: "Zero jarring genre jumps; percussion brightness transitions gradually.",
        }),
        input_tokens: 210,
        output_tokens: 136,
        latency_ms: 310,
        started_at: nowMs + 925,
        ended_at: nowMs + 1235,
      },
      {
        span_id: lintSpanId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        span_kind: "lint_check",
        name: "lint_set_plan",
        status: "ok",
        attributes_json: JSON.stringify({ "opendj.lint.rules": "E001-W007" }),
        input_json: JSON.stringify({ transitions: solved.transitions.length }),
        output_json: JSON.stringify({
          errors_before: 1,
          errors_after: 0,
          auto_repaired: ["e001_vocal_clash"],
        }),
        input_tokens: 0,
        output_tokens: 0,
        latency_ms: 4,
        started_at: nowMs + 1250,
        ended_at: nowMs + 1254,
      },
    ];

    this.traces.set(traceId, {
      trace: {
        trace_id: traceId,
        source: "set_ide",
        plan_id: solved.id,
        turn_id: "turn-seed-0001",
        provider: "gemini",
        model: "gemini-4-neon",
        status: "ok",
        prompt_summary: solved.prompt,
        context_hash: "a7c9e2f108b4d63e11209c44fa08931d",
        input_tokens: 1840,
        output_tokens: 612,
        cached_tokens: 920,
        latency_ms: 1420,
        lint_errors_before: 1,
        lint_errors_after: 0,
        error_message: null,
        started_at: nowMs,
        ended_at: nowMs + 1420,
        span_count: spans.length,
        feedback_count: 0,
        latest_rating: null,
      },
      spans,
      feedback: [],
    });
  }

  private emitAgentEvent(event: SetIdeAgentEventDto): void {
    for (const listener of this.agentListeners) {
      listener(event);
    }
  }

  private emitEmbeddingEvent(event: EmbeddingProgressEventDto): void {
    for (const listener of this.embeddingListeners) {
      listener(event);
    }
  }

  onSetIdeAgentEvent(handler: (event: SetIdeAgentEventDto) => void): () => void {
    this.agentListeners.add(handler);
    return () => {
      this.agentListeners.delete(handler);
    };
  }

  onEmbeddingProgress(handler: (event: EmbeddingProgressEventDto) => void): () => void {
    this.embeddingListeners.add(handler);
    return () => {
      this.embeddingListeners.delete(handler);
    };
  }

  listStyleProfiles(): StyleProfileSummaryDto[] {
    return BUILTIN_STYLE_PROFILES.map((p) => ({
      ...p,
      allowed_modes: [...p.allowed_modes],
      preferred_archetypes: [...p.preferred_archetypes],
    }));
  }

  private getActiveSnapshot(plan: StoredPlan): StoredRevisionSnapshot {
    const found =
      plan.revisions.find((r) => r.summary.revision_num === plan.activeRevision) ??
      plan.revisions[plan.revisions.length - 1];
    if (found === undefined) {
      throw new Error(`Set plan ${plan.id} has no revisions`);
    }
    return found;
  }

  private toPlanSummary(plan: StoredPlan): SetPlanSummaryDto {
    const snap = this.getActiveSnapshot(plan);
    const targetDurationSec =
      snap.lengthTarget.kind === "duration_minutes" ? snap.lengthTarget.minutes * 60 : null;
    const targetTrackCount =
      snap.lengthTarget.kind === "track_count" ? snap.lengthTarget.tracks : null;
    return {
      id: plan.id,
      title: plan.title,
      prompt: plan.prompt,
      style_profile_id: snap.styleProfileId,
      target_duration_sec: targetDurationSec,
      target_track_count: targetTrackCount,
      active_revision: plan.activeRevision,
      slot_count: snap.slots.length,
      total_duration_sec: snap.totalDurationSec,
      lint_errors: snap.lintErrors,
      lint_warnings: snap.lintWarnings,
      created_at: plan.createdAt,
      updated_at: plan.updatedAt,
    };
  }

  private toPlanDetail(plan: StoredPlan): SetPlanDetailDto {
    const snap = this.getActiveSnapshot(plan);
    return {
      id: plan.id,
      title: plan.title,
      prompt: plan.prompt,
      style_profile_id: snap.styleProfileId,
      length_target: { ...snap.lengthTarget },
      active_revision: plan.activeRevision,
      acts: snap.acts.map((a) => ({ ...a, vibe_tags: [...a.vibe_tags] })),
      slots: snap.slots.map((s) => ({ ...s })),
      transitions: snap.transitions.map((t) => ({
        ...t,
        recipe: { ...t.recipe, overrides: [...t.recipe.overrides] },
        diagnostics: t.diagnostics.map((d) => ({ ...d })),
      })),
      total_duration_sec: snap.totalDurationSec,
      lint_errors: snap.lintErrors,
      lint_warnings: snap.lintWarnings,
      artist_cooldown_slots: snap.artistCooldownSlots,
      allow_key_lock_off: snap.allowKeyLockOff,
      max_bpm_drift_pct: snap.maxBpmDriftPct,
      revisions: [...plan.revisions].reverse().map((r) => ({ ...r.summary })),
      messages: plan.messages.map((m) => ({ ...m })),
      created_at: plan.createdAt,
      updated_at: plan.updatedAt,
    };
  }

  private buildTransitionEdge(
    slotA: SetSlotDto,
    slotB: SetSlotDto,
    profile: StyleProfileSummaryDto,
    recipeOverride?: TransitionRecipeDto,
  ): PlannedTransitionDto {
    const trackA = this.host.tracks.find((t) => t.id === slotA.track_id) ?? this.host.tracks[0];
    const trackB = this.host.tracks.find((t) => t.id === slotB.track_id) ?? this.host.tracks[1];
    if (trackA === undefined || trackB === undefined) {
      throw new Error("Insufficient tracks in library for transition planning");
    }
    const mirA = this.host.ensureTrackMir(trackA);
    const mirB = this.host.ensureTrackMir(trackB);
    const targetBpm = slotB.target_bpm;
    const compatOn = this.host.evaluateCompat(trackA, trackB, targetBpm, true);
    const compatOff = this.host.evaluateCompat(trackA, trackB, targetBpm, false);
    const preferredArch: TransitionArchetypeDto =
      profile.preferred_archetypes[slotA.slot_index % profile.preferred_archetypes.length] ??
      "bass_swap";

    const recipes = this.host.buildRecipes(trackA, mirA, trackB, mirB, targetBpm, slotB.key_lock);
    const baseRecipe = recipeOverride ??
      recipes.find((r) => r.archetype === preferredArch) ??
      recipes[0] ?? {
        archetype: preferredArch,
        transition_mode: "beatmatched_blend",
        mix_out_bar_a: Math.max(8, slotA.exit_bar),
        mix_in_bar_b: slotB.entry_bar,
        blend_bars: profile.default_overlap_bars,
        bass_swap_offset_bars: Math.max(4, Math.floor(profile.default_overlap_bars / 2)),
        key_lock_b: slotB.key_lock,
        target_bpm: targetBpm,
        bpm_glide_bars: Math.abs(slotB.target_bpm - slotA.target_bpm) > 1.2 ? 8 : 0,
        outro_loop_a_bars: preferredArch === "outro_active_loop" ? 8 : null,
        eq_mid_scoop_b_db:
          mirA.vocal_class !== "instrumental" && mirB.vocal_class !== "instrumental" ? -12 : 0,
        filter_sweep_a: preferredArch === "hpf_washout" ? 0.55 : 0,
        filter_sweep_b: preferredArch === "lpf_reveal" ? -0.45 : 0,
        overrides: [],
        label: null,
        rationale: null,
      };

    // Ensure solved default transitions cleanly handle vocal masking when possible
    const cleanRecipe: TransitionRecipeDto =
      recipeOverride !== undefined
        ? recipeOverride
        : {
            ...baseRecipe,
            blend_bars: profile.default_overlap_bars,
            eq_mid_scoop_b_db:
              mirA.vocal_class !== "instrumental" && mirB.vocal_class !== "instrumental"
                ? -12
                : baseRecipe.eq_mid_scoop_b_db,
          };

    const diagnostics = this.host.lintTransition(
      trackA,
      mirA,
      trackB,
      mirB,
      cleanRecipe,
      compatOff,
    );
    const lintErrors = diagnostics.filter((d) => d.severity === "error").length;
    const lintWarnings = diagnostics.filter((d) => d.severity === "warning").length;
    const lintInfos = diagnostics.filter((d) => d.severity === "info").length;
    const bestScore = Math.max(
      compatOn.score_0_100,
      profile.allow_key_lock_off_snap && compatOff.feasible ? compatOff.score_0_100 : 0,
    );

    return {
      from_slot: slotA.slot_index,
      to_slot: slotB.slot_index,
      from_track_id: slotA.track_id,
      from_track_uuid: slotA.track_uuid,
      to_track_id: slotB.track_id,
      to_track_uuid: slotB.track_uuid,
      recipe: cleanRecipe,
      lint_errors: lintErrors,
      lint_warnings: lintWarnings,
      lint_infos: lintInfos,
      diagnostics,
      compat_score: Number((bestScore / 100).toFixed(2)),
      rationale:
        cleanRecipe.rationale ??
        `${String(cleanRecipe.blend_bars)}-bar ${cleanRecipe.archetype.replace(/_/g, " ")} bridging ${slotA.effective_camelot} → ${slotB.effective_camelot}.`,
    };
  }

  private recomputeTransitionsAndTotals(
    slots: readonly SetSlotDto[],
    profile: StyleProfileSummaryDto,
    existingTransitions?: readonly PlannedTransitionDto[],
  ): {
    transitions: PlannedTransitionDto[];
    totalDurationSec: number;
    lintErrors: number;
    lintWarnings: number;
  } {
    const transitions: PlannedTransitionDto[] = [];
    for (let i = 0; i < slots.length - 1; i += 1) {
      const a = slots[i];
      const b = slots[i + 1];
      if (a === undefined || b === undefined) continue;
      const existing = existingTransitions?.[i];
      const samePair =
        existing !== undefined &&
        existing.from_track_uuid === a.track_uuid &&
        existing.to_track_uuid === b.track_uuid;
      transitions.push(
        this.buildTransitionEdge(a, b, profile, samePair ? existing.recipe : undefined),
      );
    }
    const totalDurationSec = slots.reduce((sum, s) => sum + s.estimated_play_sec, 0);
    const lintErrors = transitions.reduce((sum, t) => sum + t.lint_errors, 0);
    const lintWarnings = transitions.reduce((sum, t) => sum + t.lint_warnings, 0);
    return { transitions, totalDurationSec, lintErrors, lintWarnings };
  }

  private createSetPlanSync(request: CreateSetPlanRequest): SetPlanDetailDto {
    const profile = this.getProfile(request.style_profile_id);
    const nowSec = Math.floor(Date.now() / 1000);
    const id = `plan-${String(this.nextPlanSeq++).padStart(4, "0")}`;
    const acts =
      request.acts !== null && request.acts.length > 0
        ? request.acts.map((a) => ({ ...a, vibe_tags: [...a.vibe_tags] }))
        : buildDefaultActsForProfile(profile);

    const initialRev: StoredRevisionSnapshot = {
      summary: {
        revision_num: 1,
        parent_revision: null,
        author: "user",
        summary: `Initialized ${profile.display_name} plan`,
        lint_errors: 0,
        lint_warnings: 0,
        has_patch: false,
        has_inverse_patch: false,
        created_at: nowSec,
      },
      styleProfileId: profile.id,
      lengthTarget: { ...request.length_target },
      acts,
      slots: [],
      transitions: [],
      totalDurationSec: 0,
      lintErrors: 0,
      lintWarnings: 0,
      artistCooldownSlots: profile.artist_cooldown_slots,
      allowKeyLockOff: profile.allow_key_lock_off_snap,
      maxBpmDriftPct: profile.max_beatmatch_pct,
    };

    const stored: StoredPlan = {
      id,
      title: request.title.trim() || `${profile.display_name} Set`,
      prompt: request.prompt.trim(),
      activeRevision: 1,
      createdAt: nowSec,
      updatedAt: nowSec,
      revisions: [initialRev],
      messages: [],
    };
    this.plans.set(id, stored);
    return this.toPlanDetail(stored);
  }

  createSetPlan(request: CreateSetPlanRequest): SetPlanDetailDto {
    return this.createSetPlanSync(request);
  }

  listSetPlans(): SetPlanSummaryDto[] {
    return Array.from(this.plans.values())
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .map((p) => this.toPlanSummary(p));
  }

  getSetPlanDetail(planId: string): SetPlanDetailDto {
    const plan = this.plans.get(planId);
    if (plan === undefined) {
      throw new Error(`Set plan ${planId} not found`);
    }
    return this.toPlanDetail(plan);
  }

  deleteSetPlan(planId: string): boolean {
    return this.plans.delete(planId);
  }

  private resolveTargetSlotCount(
    lengthTarget: SetLengthTargetDto,
    profile: StyleProfileSummaryDto,
  ): number {
    if (lengthTarget.kind === "track_count") {
      return clamp(Math.round(lengthTarget.tracks), 2, 240);
    }
    const midTph = (profile.target_tracks_per_hour_min + profile.target_tracks_per_hour_max) / 2;
    const raw = Math.round((lengthTarget.minutes / 60) * midTph);
    return clamp(raw, 4, 240);
  }

  private mapSlotToAct(
    slotIdx: number,
    totalSlots: number,
    acts: readonly ArcActSpecDto[],
  ): { actIndex: number; targetEnergy: number; targetBpm: number } {
    const fracSum = acts.reduce((acc, a) => acc + Math.max(0.01, a.fraction), 0);
    const pos = totalSlots <= 1 ? 0 : slotIdx / (totalSlots - 1);
    let cursor = 0;
    for (let i = 0; i < acts.length; i += 1) {
      const act = acts[i];
      if (act === undefined) continue;
      const span = Math.max(0.01, act.fraction) / fracSum;
      const end = i === acts.length - 1 ? 1.0001 : cursor + span;
      if (pos <= end) {
        const localT = clamp((pos - cursor) / Math.max(0.0001, span), 0, 1);
        const targetEnergy = Math.round(
          act.target_energy_start + (act.target_energy_end - act.target_energy_start) * localT,
        );
        const targetBpm = Number(
          (act.target_bpm_min + (act.target_bpm_max - act.target_bpm_min) * localT).toFixed(1),
        );
        return { actIndex: i, targetEnergy, targetBpm };
      }
      cursor = end;
    }
    return { actIndex: 0, targetEnergy: 70, targetBpm: 128 };
  }

  private makeHydratedSlot(
    slotIndex: number,
    track: TrackDto,
    actIndex: number,
    targetBpm: number,
    pinned: boolean,
    keyLock: boolean,
    estimatedPlaySec: number,
    notes: string,
  ): SetSlotDto {
    const mir = this.host.ensureTrackMir(track);
    return {
      slot_index: slotIndex,
      track_id: track.id,
      track_uuid: track.uuid,
      title: track.title,
      artist: track.artist,
      genre: track.genre,
      subgenre_primary: mir.subgenre_primary,
      original_bpm: track.bpm,
      key_camelot: track.key_camelot,
      energy_overall: mir.energy_overall,
      vocal_class: mir.vocal_class,
      duration_ms: track.duration_ms,
      act_index: actIndex,
      pinned,
      target_bpm: Number(targetBpm.toFixed(1)),
      key_lock: keyLock,
      effective_camelot: track.key_camelot ?? "8A",
      entry_bar: mir.intro_mix_start_bar,
      exit_bar: mir.outro_mix_start_bar,
      estimated_play_sec: estimatedPlaySec,
      notes,
    };
  }

  private solveSetArcSync(request: SolveSetArcRequest): SetPlanDetailDto {
    const plan = this.plans.get(request.plan_id);
    if (plan === undefined) {
      throw new Error(`Set plan ${request.plan_id} not found`);
    }
    const prev = this.getActiveSnapshot(plan);
    const profile = this.getProfile(request.style_profile_id ?? prev.styleProfileId);
    const lengthTarget = request.length_target ?? prev.lengthTarget;
    const acts =
      request.acts !== null && request.acts.length > 0
        ? request.acts.map((a) => ({ ...a, vibe_tags: [...a.vibe_tags] }))
        : request.style_profile_id !== null && request.style_profile_id !== prev.styleProfileId
          ? buildDefaultActsForProfile(profile)
          : prev.acts;
    const cooldown = request.artist_cooldown_slots ?? profile.artist_cooldown_slots;
    const allowKlOff = request.allow_key_lock_off ?? profile.allow_key_lock_off_snap;
    const maxDrift = request.max_bpm_drift_pct ?? profile.max_beatmatch_pct;

    const slotCount = this.resolveTargetSlotCount(lengthTarget, profile);
    const perSlotSec =
      lengthTarget.kind === "duration_minutes"
        ? Math.max(120, Math.round((lengthTarget.minutes * 60) / slotCount))
        : 240;

    // Collect pinned slots (from explicit request or preserved from previous revision)
    const pinnedBySlot = new Map<number, string>();
    if (request.pinned_slots !== null) {
      for (const p of request.pinned_slots) {
        pinnedBySlot.set(p.slot_index, p.track_uuid);
      }
    } else {
      for (const s of prev.slots) {
        if (s.pinned) {
          pinnedBySlot.set(s.slot_index, s.track_uuid);
        }
      }
    }

    const usedUuids = new Set<string>(pinnedBySlot.values());
    const recentArtists: string[] = [];
    const slots: SetSlotDto[] = [];

    // Deterministic pool slice offset by profile so different styles yield distinct musical sets
    const profileOffset = BUILTIN_STYLE_PROFILES.findIndex((p) => p.id === profile.id) * 19;

    for (let i = 0; i < slotCount; i += 1) {
      const { actIndex, targetEnergy, targetBpm } = this.mapSlotToAct(i, slotCount, acts);
      const pinnedUuid = pinnedBySlot.get(i);
      let chosen: TrackDto | undefined;

      if (pinnedUuid !== undefined) {
        chosen = this.host.tracks.find((t) => t.uuid === pinnedUuid);
      }

      if (chosen === undefined) {
        let bestScore = Number.NEGATIVE_INFINITY;
        const scanStart = (profileOffset + i * 7) % Math.max(1, this.host.tracks.length);
        const candidatesToScan = Math.min(this.host.tracks.length, 140);

        for (let offset = 0; offset < candidatesToScan; offset += 1) {
          const cand = this.host.tracks[(scanStart + offset) % this.host.tracks.length];
          if (cand === undefined || usedUuids.has(cand.uuid)) {
            continue;
          }
          const artistCooldownHit = recentArtists.slice(-cooldown).includes(cand.artist);
          const mir = this.host.ensureTrackMir(cand);
          const energyDiff = Math.abs(mir.energy_overall - targetEnergy);
          const bpmDiff = Math.abs((cand.bpm ?? 128) - targetBpm);
          const score = 100 - energyDiff * 1.3 - bpmDiff * 1.8 - (artistCooldownHit ? 50 : 0);
          if (score > bestScore) {
            bestScore = score;
            chosen = cand;
          }
        }
      }

      const finalTrack = chosen ?? this.host.tracks[i % this.host.tracks.length];
      if (finalTrack === undefined) {
        throw new Error("Library is empty — cannot solve set arc");
      }
      usedUuids.add(finalTrack.uuid);
      recentArtists.push(finalTrack.artist);

      let useKeyLockOff = false;
      if (allowKlOff && i % 5 === 3 && slots.length > 0) {
        const prevSlot = slots[slots.length - 1];
        const prevTrack =
          prevSlot !== undefined
            ? this.host.tracks.find((t) => t.id === prevSlot.track_id)
            : undefined;
        if (prevTrack !== undefined) {
          const compatOff = this.host.evaluateCompat(prevTrack, finalTrack, targetBpm, false);
          useKeyLockOff = compatOff.feasible && !compatOff.in_dead_zone;
        }
      }
      slots.push(
        this.makeHydratedSlot(
          i,
          finalTrack,
          actIndex,
          targetBpm,
          pinnedUuid !== undefined,
          !useKeyLockOff,
          perSlotSec,
          acts[actIndex]?.name ?? "",
        ),
      );
    }

    const { transitions, totalDurationSec, lintErrors, lintWarnings } =
      this.recomputeTransitionsAndTotals(slots, profile);

    const nextRevNum = (plan.revisions[plan.revisions.length - 1]?.summary.revision_num ?? 0) + 1;
    const nowSec = Math.floor(Date.now() / 1000);
    const lengthLabel =
      lengthTarget.kind === "duration_minutes"
        ? `${String(lengthTarget.minutes)}m`
        : `${String(lengthTarget.tracks)} tracks`;

    const snapshot: StoredRevisionSnapshot = {
      summary: {
        revision_num: nextRevNum,
        parent_revision: plan.activeRevision,
        author: "solver",
        summary: `Solved ${profile.display_name} (${lengthLabel}, ${String(slots.length)} slots)`,
        lint_errors: lintErrors,
        lint_warnings: lintWarnings,
        has_patch: false,
        has_inverse_patch: false,
        created_at: nowSec,
      },
      styleProfileId: profile.id,
      lengthTarget: { ...lengthTarget },
      acts,
      slots,
      transitions,
      totalDurationSec,
      lintErrors,
      lintWarnings,
      artistCooldownSlots: cooldown,
      allowKeyLockOff: allowKlOff,
      maxBpmDriftPct: maxDrift,
    };

    plan.revisions.push(snapshot);
    plan.activeRevision = nextRevNum;
    plan.updatedAt = nowSec;

    return this.toPlanDetail(plan);
  }

  solveSetArcPlan(request: SolveSetArcRequest): SetPlanDetailDto {
    return this.solveSetArcSync(request);
  }

  toggleSetSlotPin(request: ToggleSetSlotPinRequest): SetPlanDetailDto {
    const plan = this.plans.get(request.plan_id);
    if (plan === undefined) {
      throw new Error(`Set plan ${request.plan_id} not found`);
    }
    const prev = this.getActiveSnapshot(plan);
    const targetSlot = prev.slots[request.slot_index];
    if (targetSlot === undefined) {
      throw new Error(`Slot index ${String(request.slot_index)} out of range`);
    }
    const nextSlots = prev.slots.map((s) =>
      s.slot_index === request.slot_index ? { ...s, pinned: request.pinned } : { ...s },
    );
    const nextRevNum = (plan.revisions[plan.revisions.length - 1]?.summary.revision_num ?? 0) + 1;
    const nowSec = Math.floor(Date.now() / 1000);
    const actionLabel = request.pinned ? "Pinned" : "Unpinned";

    plan.revisions.push({
      ...prev,
      summary: {
        revision_num: nextRevNum,
        parent_revision: plan.activeRevision,
        author: "user",
        summary: `${actionLabel} slot #${String(request.slot_index + 1)} (${targetSlot.title})`,
        lint_errors: prev.lintErrors,
        lint_warnings: prev.lintWarnings,
        has_patch: true,
        has_inverse_patch: true,
        created_at: nowSec,
      },
      slots: nextSlots,
      transitions: prev.transitions.map((t) => ({ ...t })),
    });
    plan.activeRevision = nextRevNum;
    plan.updatedAt = nowSec;
    return this.toPlanDetail(plan);
  }

  revertSetPlanRevision(request: RevertSetRevisionRequest): SetPlanDetailDto {
    const plan = this.plans.get(request.plan_id);
    if (plan === undefined) {
      throw new Error(`Set plan ${request.plan_id} not found`);
    }
    const target = plan.revisions.find((r) => r.summary.revision_num === request.target_revision);
    if (target === undefined) {
      throw new Error(`Revision #${String(request.target_revision)} not found`);
    }
    plan.activeRevision = target.summary.revision_num;
    plan.updatedAt = Math.floor(Date.now() / 1000);
    return this.toPlanDetail(plan);
  }

  cancelSetIdeTurn(request: CancelSetIdeTurnRequest): boolean {
    if (request.turn_id !== null) {
      const entry = this.activeTurnCancels.get(request.turn_id);
      if (entry !== undefined) {
        entry.cancelled = true;
        return true;
      }
      return false;
    }
    let any = false;
    for (const entry of this.activeTurnCancels.values()) {
      entry.cancelled = true;
      any = true;
    }
    return any;
  }

  async runSetIdeTurn(request: RunSetIdeTurnRequest): Promise<RunSetIdeTurnResultDto> {
    const startedAt = Date.now();
    const traceId = `trace-${String(this.nextTraceSeq++).padStart(4, "0")}`;
    const turnId = request.turn_id ?? `turn-${String(this.nextTraceSeq).padStart(4, "0")}`;
    const cancelToken = { cancelled: false };
    this.activeTurnCancels.set(turnId, cancelToken);

    const plan =
      request.plan_id !== null
        ? (this.plans.get(request.plan_id) ?? null)
        : (Array.from(this.plans.values())[0] ?? null);
    const sanitizedPrompt = redactSensitiveText(request.prompt.trim());

    this.emitAgentEvent({
      kind: "turn_started",
      trace_id: traceId,
      turn_id: turnId,
      plan_id: plan?.id ?? null,
      provider: this.aiProvider,
      model: this.primaryModel,
    });

    const waitShort = (ms: number): Promise<void> =>
      new Promise((resolve) => {
        setTimeout(resolve, ms);
      });

    try {
      await waitShort(18);
      if (cancelToken.cancelled) {
        const latencyMs = Math.max(1, Date.now() - startedAt);
        this.emitAgentEvent({
          kind: "turn_cancelled",
          trace_id: traceId,
          turn_id: turnId,
          latency_ms: latencyMs,
        });
        return {
          trace_id: traceId,
          turn_id: turnId,
          status: "cancelled",
          assistant_text: "Agent turn cancelled.",
          clarifying_questions: null,
          proposal: null,
          plan: plan !== null ? this.toPlanDetail(plan) : null,
          input_tokens: 0,
          output_tokens: 0,
          cached_tokens: 0,
          latency_ms: latencyMs,
        };
      }

      const rootSpanId = `${traceId}-root`;
      const nowSec = Math.floor(Date.now() / 1000);

      if (plan !== null) {
        plan.messages.push({
          id: this.nextMsgId++,
          plan_id: plan.id,
          turn_id: turnId,
          role: "user",
          content_json: JSON.stringify({ text: sanitizedPrompt }),
          text_preview: sanitizedPrompt,
          has_thought_signature: false,
          created_at: nowSec,
        });
      }

      // Case 1: Ambiguous prompt -> Rung-0 Clarifying Interview Card
      if (isAmbiguousPrompt(sanitizedPrompt)) {
        const askSpanId = `${traceId}-tool-ask`;
        this.emitAgentEvent({
          kind: "tool_call_started",
          trace_id: traceId,
          span_id: askSpanId,
          tool_name: "ask_clarifying_questions",
          args_summary: "Collecting set duration, StyleProfile, and energy contour",
        });
        await waitShort(15);

        const batch: ClarifyingQuestionBatchDto = {
          intro_message:
            "Before solving your set arc, lock in a few quick parameters so the solver hits the right room energy:",
          questions: [
            {
              id: "duration",
              prompt: "Target set duration?",
              options: ["1h (Warmup)", "2h (Club Slot)", "4h (Marathon)", "8h (All Night)"],
              allow_custom: true,
              required: true,
            },
            {
              id: "style",
              prompt: "Primary StyleProfile?",
              options: ["House Marathon", "Tech House Club", "Progressive Festival", "Open Format"],
              allow_custom: false,
              required: true,
            },
            {
              id: "vibe_arc",
              prompt: "Desired vibe & energy trajectory?",
              options: [
                "Deep Warm-Up → Peak Weapons",
                "Rolling Sunrise Grooves",
                "Dark Warehouse Techno",
              ],
              allow_custom: true,
              required: false,
            },
          ],
        };

        this.emitAgentEvent({
          kind: "tool_call_finished",
          trace_id: traceId,
          span_id: askSpanId,
          tool_name: "ask_clarifying_questions",
          ok: true,
          latency_ms: 14,
          output_preview: `${String(batch.questions.length)} clarifying cards ready`,
        });

        this.emitAgentEvent({
          kind: "clarifying_questions",
          trace_id: traceId,
          batch,
        });

        const assistantText =
          "I need a couple of quick details (duration, style profile, and energy arc) before proposing set edits.";
        if (plan !== null) {
          plan.messages.push({
            id: this.nextMsgId++,
            plan_id: plan.id,
            turn_id: turnId,
            role: "assistant",
            content_json: JSON.stringify({ text: assistantText, clarifying_questions: batch }),
            text_preview: assistantText,
            has_thought_signature: true,
            created_at: nowSec,
          });
        }

        const endedAt = Date.now();
        const latencyMs = Math.max(30, endedAt - startedAt);
        const spans: AiTraceSpanDto[] = [
          {
            span_id: rootSpanId,
            trace_id: traceId,
            parent_span_id: null,
            span_kind: "agent_turn",
            name: "set_ide_orchestrator",
            status: "ok",
            attributes_json: JSON.stringify({
              "gen_ai.system": this.aiProvider,
              "gen_ai.request.model": this.primaryModel,
              "opendj.rung": "rung_0_clarify",
            }),
            input_json: JSON.stringify({ prompt: sanitizedPrompt }),
            output_json: JSON.stringify({ clarifying_questions: batch.questions.length }),
            input_tokens: 640,
            output_tokens: 185,
            latency_ms: latencyMs,
            started_at: startedAt,
            ended_at: endedAt,
          },
          {
            span_id: `${traceId}-llm-1`,
            trace_id: traceId,
            parent_span_id: rootSpanId,
            span_kind: "llm_call",
            name: this.primaryModel,
            status: "ok",
            attributes_json: JSON.stringify({
              "gen_ai.request.model": this.primaryModel,
              "gemini.thought_signature_present": true,
            }),
            input_json: JSON.stringify({ prompt: sanitizedPrompt }),
            output_json: JSON.stringify({ action: "ask_clarifying_questions" }),
            input_tokens: 640,
            output_tokens: 185,
            latency_ms: Math.max(12, Math.floor(latencyMs * 0.65)),
            started_at: startedAt + 4,
            ended_at: startedAt + 4 + Math.max(12, Math.floor(latencyMs * 0.65)),
          },
          {
            span_id: askSpanId,
            trace_id: traceId,
            parent_span_id: rootSpanId,
            span_kind: "tool_call",
            name: "ask_clarifying_questions",
            status: "ok",
            attributes_json: JSON.stringify({ "opendj.tool.cards": batch.questions.length }),
            input_json: JSON.stringify({ question_ids: batch.questions.map((q) => q.id) }),
            output_json: JSON.stringify({ emitted: true }),
            input_tokens: 0,
            output_tokens: 0,
            latency_ms: 10,
            started_at: endedAt - 12,
            ended_at: endedAt - 2,
          },
        ];

        this.traces.set(traceId, {
          trace: {
            trace_id: traceId,
            source: "set_ide",
            plan_id: plan?.id ?? null,
            turn_id: turnId,
            provider: this.aiProvider,
            model: this.primaryModel,
            status: "ok",
            prompt_summary: sanitizedPrompt,
            context_hash: "c1b04e98f32d110a7712e9045a8b6c31",
            input_tokens: 640,
            output_tokens: 185,
            cached_tokens: 310,
            latency_ms: latencyMs,
            lint_errors_before: 0,
            lint_errors_after: 0,
            error_message: null,
            started_at: startedAt,
            ended_at: endedAt,
            span_count: spans.length,
            feedback_count: 0,
            latest_rating: null,
          },
          spans,
          feedback: [],
        });

        this.emitAgentEvent({
          kind: "turn_completed",
          trace_id: traceId,
          turn_id: turnId,
          final_text: assistantText,
          input_tokens: 640,
          output_tokens: 185,
          cached_tokens: 310,
          latency_ms: latencyMs,
        });

        return {
          trace_id: traceId,
          turn_id: turnId,
          status: "ok",
          assistant_text: assistantText,
          clarifying_questions: batch,
          proposal: null,
          plan: plan !== null ? this.toPlanDetail(plan) : null,
          input_tokens: 640,
          output_tokens: 185,
          cached_tokens: 310,
          latency_ms: latencyMs,
        };
      }

      // Case 2: Concrete prompt -> tool calls + parallel critics + multi-op RFC 6902 proposal
      if (plan === null) {
        throw new Error("Create or select a set plan first");
      }
      let snap = this.getActiveSnapshot(plan);
      if (snap.slots.length < 3) {
        this.solveSetArcSync({
          plan_id: plan.id,
          style_profile_id: request.style_profile_id ?? snap.styleProfileId,
          length_target: snap.lengthTarget,
          acts: null,
          seed_track_uuids: null,
          pinned_slots: null,
          artist_cooldown_slots: null,
          allow_key_lock_off: null,
          max_bpm_drift_pct: null,
        });
        snap = this.getActiveSnapshot(plan);
      }

      const searchSpanId = `${traceId}-tool-search`;
      const criticPacingSpanId = `${traceId}-sub-pacing`;
      const criticCoherenceSpanId = `${traceId}-sub-coherence`;
      const lintSpanId = `${traceId}-lint`;
      const patchSpanId = `${traceId}-tool-patch`;

      this.emitAgentEvent({
        kind: "reasoning_delta",
        trace_id: traceId,
        turn: 1,
        delta: "Inspecting unpinned slots, harmonic paths, and vocal masking risk…",
      });

      this.emitAgentEvent({
        kind: "tool_call_started",
        trace_id: traceId,
        span_id: searchSpanId,
        tool_name: "search_library",
        args_summary: `Querying CLAP + MIR candidates for "${sanitizedPrompt.slice(0, 40)}"`,
      });
      await waitShort(16);
      this.emitAgentEvent({
        kind: "tool_call_finished",
        trace_id: traceId,
        span_id: searchSpanId,
        tool_name: "search_library",
        ok: true,
        latency_ms: 19,
        output_preview: "Found 24 high-compat unpinned replacements",
      });

      // Bounded parallel fan-out critics
      this.emitAgentEvent({
        kind: "subagent_started",
        trace_id: traceId,
        span_id: criticPacingSpanId,
        parent_span_id: rootSpanId,
        name: "critic:pacing",
        model: this.fastModel,
      });
      this.emitAgentEvent({
        kind: "subagent_started",
        trace_id: traceId,
        span_id: criticCoherenceSpanId,
        parent_span_id: rootSpanId,
        name: "critic:cultural_coherence",
        model: this.fastModel,
      });
      await waitShort(18);
      this.emitAgentEvent({
        kind: "subagent_finished",
        trace_id: traceId,
        span_id: criticPacingSpanId,
        parent_span_id: rootSpanId,
        name: "critic:pacing",
        status: "ok",
        latency_ms: 118,
      });
      this.emitAgentEvent({
        kind: "subagent_finished",
        trace_id: traceId,
        span_id: criticCoherenceSpanId,
        parent_span_id: rootSpanId,
        name: "critic:cultural_coherence",
        status: "ok",
        latency_ms: 124,
      });

      this.emitAgentEvent({
        kind: "tool_call_started",
        trace_id: traceId,
        span_id: patchSpanId,
        tool_name: "apply_set_patch",
        args_summary: "Building pin-guarded RFC 6902 diff + vocal clash auto-repair",
      });
      await waitShort(15);

      const profile = this.getProfile(snap.styleProfileId);
      const existingUuids = new Set(snap.slots.map((s) => s.track_uuid));
      // Pick up to 2 UNPINNED slot indices to propose replacing (strictly respecting pinned slots!)
      const unpinnedIndices = snap.slots.filter((s) => !s.pinned).map((s) => s.slot_index);
      const chosenIndices = unpinnedIndices.slice(0, 2);

      const ops: StoredPendingOp[] = [];
      const draftSlots = snap.slots.map((s) => ({ ...s }));

      let trackCursor = 47 + this.nextProposalSeq * 13;
      for (const slotIdx of chosenIndices) {
        const orig = draftSlots[slotIdx];
        if (orig === undefined) continue;
        let replacement: TrackDto | undefined;
        for (let tries = 0; tries < this.host.tracks.length; tries += 1) {
          const cand = this.host.tracks[(trackCursor + tries) % this.host.tracks.length];
          if (cand !== undefined && !existingUuids.has(cand.uuid)) {
            replacement = cand;
            trackCursor = (trackCursor + tries + 5) % this.host.tracks.length;
            break;
          }
        }
        if (replacement === undefined) continue;
        existingUuids.add(replacement.uuid);
        const newSlot = this.makeHydratedSlot(
          slotIdx,
          replacement,
          orig.act_index,
          orig.target_bpm,
          false,
          orig.key_lock,
          orig.estimated_play_sec,
          `Agent pick: ${sanitizedPrompt.slice(0, 48)}`,
        );
        draftSlots[slotIdx] = newSlot;
        ops.push({
          kind: "replace_slot",
          slotIndex: slotIdx,
          replacementSlot: newSlot,
          patchJson: JSON.stringify({
            op: "replace",
            path: `/slots/${String(slotIdx)}/track_uuid`,
            value: replacement.uuid,
          }),
          description: `Slot #${String(slotIdx + 1)}: Replace "${orig.title}" → "${replacement.title}" (${replacement.artist}, ${replacement.key_camelot ?? "8A"}, ${String(Math.round(replacement.bpm ?? 128))} BPM)`,
        });
      }

      // Op 3: Auto-repair a simulated vocal clash on an unpinned transition edge
      const repairTransIdx = Math.min(Math.max(0, draftSlots.length - 2), chosenIndices[0] ?? 0);
      const baseTransition = snap.transitions[repairTransIdx];
      if (baseTransition !== undefined) {
        const repairedRecipe: TransitionRecipeDto = {
          ...baseTransition.recipe,
          archetype: "vocal_mid_scoop",
          eq_mid_scoop_b_db: -12,
          filter_sweep_a: 0.45,
          label: "Vocal Mid-Scoop Auto-Repair",
          rationale: "Auto-repaired E001 vocal clash with -12 dB incoming mid scoop + HPF sweep.",
        };
        ops.push({
          kind: "repair_transition_recipe",
          transitionIndex: repairTransIdx,
          repairedRecipe,
          patchJson: JSON.stringify({
            op: "replace",
            path: `/transitions/${String(repairTransIdx)}/recipe`,
            value: { archetype: "vocal_mid_scoop", eq_mid_scoop_b_db: -12, filter_sweep_a: 0.45 },
          }),
          description: `Transition #${String(repairTransIdx + 1)}→#${String(repairTransIdx + 2)}: Apply -12 dB Vocal Mid-Scoop + HPF washout (auto-repairs E001 vocal clash)`,
        });
      }

      const recomputed = this.recomputeTransitionsAndTotals(
        draftSlots,
        profile,
        snap.transitions.map((t, idx) => {
          const repairOp = ops.find(
            (o) => o.kind === "repair_transition_recipe" && o.transitionIndex === idx,
          );
          if (repairOp?.repairedRecipe !== undefined) {
            return { ...t, recipe: repairOp.repairedRecipe };
          }
          return t;
        }),
      );

      const proposalId = `prop-${String(this.nextProposalSeq++).padStart(4, "0")}`;
      const baseDetail = this.toPlanDetail(plan);
      const resultingPlan: SetPlanDetailDto = {
        ...baseDetail,
        slots: draftSlots,
        transitions: recomputed.transitions,
        total_duration_sec: recomputed.totalDurationSec,
        lint_errors: recomputed.lintErrors,
        lint_warnings: recomputed.lintWarnings,
      };

      const proposal: PendingSetProposalDto = {
        proposal_id: proposalId,
        summary: `Proposed ${String(ops.length)} pin-safe edit(s) tailored to "${sanitizedPrompt.slice(0, 64)}"`,
        patch_ops_json: ops.map((o) => o.patchJson),
        op_descriptions: ops.map((o) => o.description),
        resulting_plan: resultingPlan,
        lint_errors_before: Math.max(1, snap.lintErrors + 1),
        lint_errors_after: recomputed.lintErrors,
        auto_repairs_applied: [
          `Auto-repaired simulated E001 vocal clash on Transition #${String(repairTransIdx + 1)}→#${String(repairTransIdx + 2)} (-12 dB Mid Scoop)`,
        ],
      };

      this.pendingProposals.set(proposalId, { planId: plan.id, proposal, ops });

      this.emitAgentEvent({
        kind: "tool_call_finished",
        trace_id: traceId,
        span_id: patchSpanId,
        tool_name: "apply_set_patch",
        ok: true,
        latency_ms: 16,
        output_preview: `${String(ops.length)} RFC 6902 ops prepared (0 pinned slots touched)`,
      });

      this.emitAgentEvent({
        kind: "proposal_ready",
        trace_id: traceId,
        proposal,
      });

      const assistantText = `Prepared ${String(ops.length)} pin-guarded edits (respecting all pinned slots) and auto-repaired a detected vocal overlap with a -12 dB mid scoop. Review, Accept All, or Cherry-Pick operations below.`;
      this.emitAgentEvent({
        kind: "text_delta",
        trace_id: traceId,
        turn: 1,
        delta: assistantText,
      });

      plan.messages.push({
        id: this.nextMsgId++,
        plan_id: plan.id,
        turn_id: turnId,
        role: "assistant",
        content_json: JSON.stringify({ text: assistantText, proposal_id: proposalId }),
        text_preview: assistantText,
        has_thought_signature: true,
        created_at: nowSec,
      });

      const endedAt = Date.now();
      const latencyMs = Math.max(95, endedAt - startedAt);
      const spans: AiTraceSpanDto[] = [
        {
          span_id: rootSpanId,
          trace_id: traceId,
          parent_span_id: null,
          span_kind: "agent_turn",
          name: "set_ide_orchestrator",
          status: "ok",
          attributes_json: JSON.stringify({
            "gen_ai.system": this.aiProvider,
            "gen_ai.request.model": this.primaryModel,
            "opendj.plan_id": plan.id,
            "opendj.pinned_slots_preserved": snap.slots.filter((s) => s.pinned).length,
          }),
          input_json: JSON.stringify({ prompt: sanitizedPrompt, plan_id: plan.id }),
          output_json: JSON.stringify({
            proposal_id: proposalId,
            ops_count: ops.length,
            lint_errors_after: proposal.lint_errors_after,
          }),
          input_tokens: 2150,
          output_tokens: 740,
          latency_ms: latencyMs,
          started_at: startedAt,
          ended_at: endedAt,
        },
        {
          span_id: `${traceId}-llm-1`,
          trace_id: traceId,
          parent_span_id: rootSpanId,
          span_kind: "llm_call",
          name: this.primaryModel,
          status: "ok",
          attributes_json: JSON.stringify({
            "gen_ai.request.model": this.primaryModel,
            "gen_ai.usage.cached_tokens": 1120,
            "gemini.thought_signature_present": true,
          }),
          input_json: JSON.stringify({ prompt: sanitizedPrompt, style: snap.styleProfileId }),
          output_json: JSON.stringify({
            tool_calls: ["search_library", "lint_set_plan", "apply_set_patch"],
          }),
          input_tokens: 1620,
          output_tokens: 420,
          latency_ms: Math.max(30, Math.floor(latencyMs * 0.42)),
          started_at: startedAt + 5,
          ended_at: startedAt + 5 + Math.max(30, Math.floor(latencyMs * 0.42)),
        },
        {
          span_id: searchSpanId,
          trace_id: traceId,
          parent_span_id: rootSpanId,
          span_kind: "tool_call",
          name: "search_library",
          status: "ok",
          attributes_json: JSON.stringify({ "opendj.clap.top_k": 24 }),
          input_json: JSON.stringify({ query: sanitizedPrompt, exclude_pinned: true }),
          output_json: JSON.stringify({ candidates_returned: 24 }),
          input_tokens: 0,
          output_tokens: 0,
          latency_ms: 19,
          started_at: startedAt + 20,
          ended_at: startedAt + 39,
        },
        {
          span_id: criticPacingSpanId,
          trace_id: traceId,
          parent_span_id: rootSpanId,
          span_kind: "subagent",
          name: "critic:pacing",
          status: "ok",
          attributes_json: JSON.stringify({
            "gen_ai.request.model": this.fastModel,
            "opendj.critic.role": "pacing",
          }),
          input_json: JSON.stringify({ slot_count: draftSlots.length }),
          output_json: JSON.stringify({
            verdict: "approved",
            energy_delta_max: 11,
            note: "Macro energy wave preserves smooth climb.",
          }),
          input_tokens: 265,
          output_tokens: 160,
          latency_ms: 118,
          started_at: startedAt + 40,
          ended_at: startedAt + 158,
        },
        {
          span_id: criticCoherenceSpanId,
          trace_id: traceId,
          parent_span_id: rootSpanId,
          span_kind: "subagent",
          name: "critic:cultural_coherence",
          status: "ok",
          attributes_json: JSON.stringify({
            "gen_ai.request.model": this.fastModel,
            "opendj.critic.role": "cultural_coherence",
          }),
          input_json: JSON.stringify({ style_profile_id: snap.styleProfileId }),
          output_json: JSON.stringify({
            verdict: "approved",
            note: "Harmonic & timbral continuity verified across proposed swaps.",
          }),
          input_tokens: 265,
          output_tokens: 160,
          latency_ms: 124,
          started_at: startedAt + 42,
          ended_at: startedAt + 166,
        },
        {
          span_id: lintSpanId,
          trace_id: traceId,
          parent_span_id: rootSpanId,
          span_kind: "lint_check",
          name: "lint_set_plan",
          status: "ok",
          attributes_json: JSON.stringify({ "opendj.lint.auto_repair": true }),
          input_json: JSON.stringify({ transitions: recomputed.transitions.length }),
          output_json: JSON.stringify({
            lint_errors_before: proposal.lint_errors_before,
            lint_errors_after: proposal.lint_errors_after,
            auto_repairs: proposal.auto_repairs_applied,
          }),
          input_tokens: 0,
          output_tokens: 0,
          latency_ms: 3,
          started_at: endedAt - 20,
          ended_at: endedAt - 17,
        },
        {
          span_id: patchSpanId,
          trace_id: traceId,
          parent_span_id: rootSpanId,
          span_kind: "tool_call",
          name: "apply_set_patch",
          status: "ok",
          attributes_json: JSON.stringify({ "opendj.patch.format": "rfc6902" }),
          input_json: JSON.stringify({ ops: proposal.patch_ops_json }),
          output_json: JSON.stringify({
            proposal_id: proposalId,
            pinned_guard_passed: true,
          }),
          input_tokens: 0,
          output_tokens: 0,
          latency_ms: 16,
          started_at: endedAt - 16,
          ended_at: endedAt,
        },
      ];

      this.traces.set(traceId, {
        trace: {
          trace_id: traceId,
          source: "set_ide",
          plan_id: plan.id,
          turn_id: turnId,
          provider: this.aiProvider,
          model: this.primaryModel,
          status: "ok",
          prompt_summary: sanitizedPrompt,
          context_hash: "e4f2a8910cd34712aa90e31bc678d012",
          input_tokens: 2150,
          output_tokens: 740,
          cached_tokens: 1120,
          latency_ms: latencyMs,
          lint_errors_before: proposal.lint_errors_before,
          lint_errors_after: proposal.lint_errors_after,
          error_message: null,
          started_at: startedAt,
          ended_at: endedAt,
          span_count: spans.length,
          feedback_count: 0,
          latest_rating: null,
        },
        spans,
        feedback: [],
      });

      this.emitAgentEvent({
        kind: "turn_completed",
        trace_id: traceId,
        turn_id: turnId,
        final_text: assistantText,
        input_tokens: 2150,
        output_tokens: 740,
        cached_tokens: 1120,
        latency_ms: latencyMs,
      });

      return {
        trace_id: traceId,
        turn_id: turnId,
        status: "ok",
        assistant_text: assistantText,
        clarifying_questions: null,
        proposal,
        plan: this.toPlanDetail(plan),
        input_tokens: 2150,
        output_tokens: 740,
        cached_tokens: 1120,
        latency_ms: latencyMs,
      };
    } finally {
      this.activeTurnCancels.delete(turnId);
    }
  }

  applySetProposal(request: ApplySetProposalRequest): SetPlanDetailDto {
    const stored = this.pendingProposals.get(request.proposal_id);
    if (stored === undefined || stored.planId !== request.plan_id) {
      throw new Error(`Proposal ${request.proposal_id} not found`);
    }
    const plan = this.plans.get(request.plan_id);
    if (plan === undefined) {
      throw new Error(`Set plan ${request.plan_id} not found`);
    }
    const prev = this.getActiveSnapshot(plan);
    const profile = this.getProfile(prev.styleProfileId);

    const indices =
      request.selected_op_indices !== null
        ? request.selected_op_indices
        : stored.ops.map((_, idx) => idx);
    if (indices.length === 0) {
      throw new Error("Select at least one RFC 6902 operation to apply");
    }

    const nextSlots = prev.slots.map((s) => ({ ...s }));
    const transitionOverrides = new Map<number, TransitionRecipeDto>();

    for (const idx of indices) {
      const op = stored.ops[idx];
      if (op === undefined) {
        throw new Error(`Operation index ${String(idx)} out of bounds`);
      }
      if (
        op.kind === "replace_slot" &&
        op.slotIndex !== undefined &&
        op.replacementSlot !== undefined
      ) {
        const currentSlot = nextSlots[op.slotIndex];
        if (currentSlot?.pinned) {
          throw new Error(`Pin guard blocked mutation on pinned slot #${String(op.slotIndex + 1)}`);
        }
        nextSlots[op.slotIndex] = { ...op.replacementSlot };
      } else if (
        op.kind === "repair_transition_recipe" &&
        op.transitionIndex !== undefined &&
        op.repairedRecipe !== undefined
      ) {
        transitionOverrides.set(op.transitionIndex, op.repairedRecipe);
      }
    }

    const baseTransitions = prev.transitions.map((t, idx) => {
      const ov = transitionOverrides.get(idx);
      return ov !== undefined ? { ...t, recipe: ov } : t;
    });
    const recomputed = this.recomputeTransitionsAndTotals(nextSlots, profile, baseTransitions);

    const nextRevNum = (plan.revisions[plan.revisions.length - 1]?.summary.revision_num ?? 0) + 1;
    const nowSec = Math.floor(Date.now() / 1000);
    const isPartial =
      request.selected_op_indices !== null &&
      request.selected_op_indices.length < stored.ops.length;
    const author: SetPlanAuthorDto = "agent";

    plan.revisions.push({
      ...prev,
      summary: {
        revision_num: nextRevNum,
        parent_revision: plan.activeRevision,
        author,
        summary: isPartial
          ? `Cherry-picked ${String(indices.length)}/${String(stored.ops.length)} agent ops`
          : `Accepted all ${String(stored.ops.length)} agent ops`,
        lint_errors: recomputed.lintErrors,
        lint_warnings: recomputed.lintWarnings,
        has_patch: true,
        has_inverse_patch: true,
        created_at: nowSec,
      },
      slots: nextSlots,
      transitions: recomputed.transitions,
      totalDurationSec: recomputed.totalDurationSec,
      lintErrors: recomputed.lintErrors,
      lintWarnings: recomputed.lintWarnings,
    });
    plan.activeRevision = nextRevNum;
    plan.updatedAt = nowSec;
    this.pendingProposals.delete(request.proposal_id);

    return this.toPlanDetail(plan);
  }

  proposeVibePivot(request: PivotExploreRequest): PivotProposalsDto {
    const startUs = performance.now();
    const anchor =
      (request.track_id !== null
        ? this.host.tracks.find((t) => t.id === request.track_id)
        : undefined) ??
      (request.track_uuid !== null
        ? this.host.tracks.find((t) => t.uuid === request.track_uuid)
        : undefined) ??
      this.host.tracks[0];
    if (anchor === undefined) {
      throw new Error("Reference track not found for Vibe-Pivot");
    }

    const profile = this.getProfile(request.style_profile_id);
    const anchorMir = this.host.ensureTrackMir(anchor);
    const activeBpm = request.active_bpm ?? anchor.bpm ?? 128;
    const playedSet = new Set(request.played_track_uuids ?? []);
    playedSet.add(anchor.uuid);
    const topN = clamp(request.top_n_per_lane ?? 5, 1, 12);
    const allowKlOff = request.allow_key_lock_off ?? profile.allow_key_lock_off_snap;

    const pool = this.host.tracks.filter((t) => !playedSet.has(t.uuid)).slice(0, 180);

    const lanes: PivotLaneResultDto[] = PIVOT_LANES_ORDER.map((lane) => {
      const scored: PivotCandidateDto[] = pool.map((cand) => {
        const candMir = this.host.ensureTrackMir(cand);
        const compatOn = this.host.evaluateCompat(anchor, cand, activeBpm, true);
        const compatOff = allowKlOff
          ? this.host.evaluateCompat(anchor, cand, activeBpm, false)
          : null;
        const recommendedKeyLock =
          compatOff === null ||
          !compatOff.feasible ||
          compatOn.score_0_100 >= compatOff.score_0_100;
        const bestCompat = recommendedKeyLock
          ? compatOn.score_0_100 / 100
          : compatOff.score_0_100 / 100;
        const semanticSim = deterministicSimilarity(anchor.id, cand.id);
        const energyDelta = candMir.energy_overall - anchorMir.energy_overall;

        let laneFit = 0.5;
        const tags: string[] = [];

        switch (lane) {
          case "maintain":
            laneFit = clamp(1 - Math.abs(energyDelta) / 28, 0.2, 1);
            tags.push("Locked Pocket", `${String(Math.round(semanticSim * 100))}% CLAP`);
            break;
          case "pivot_soulful_deep":
            laneFit = clamp(
              (candMir.vocal_class !== "instrumental" ? 0.88 : 0.52) -
                Math.max(0, energyDelta - 4) / 50,
              0.25,
              1,
            );
            tags.push("Warm / Soulful", candMir.vocal_class === "lead" ? "Lead Vocal" : "Melodic");
            break;
          case "pivot_techno_peak":
            laneFit = clamp(
              (cand.genre?.toLowerCase().includes("techno") ? 0.92 : 0.6) +
                clamp(energyDelta / 40, -0.2, 0.2),
              0.25,
              1,
            );
            tags.push("Dark Drive", "Hard Kick");
            break;
          case "energy_lift":
            laneFit = clamp(1 - Math.abs(energyDelta - 14) / 26, 0.2, 1);
            tags.push(`Energy ${energyDelta >= 0 ? "+" : ""}${String(energyDelta)}`, "Peak Lift");
            break;
          case "breather_reset":
            laneFit = clamp(1 - Math.abs(energyDelta + 16) / 26, 0.2, 1);
            tags.push(`Energy ${String(energyDelta)}`, "Breather Reset");
            break;
        }

        if (
          compatOn.harmonic_relation === "same_key" ||
          compatOn.harmonic_relation === "adjacent"
        ) {
          tags.push("Harmonic Lock");
        }

        const totalScore = Number(
          clamp(bestCompat * 0.45 + semanticSim * 0.25 + laneFit * 0.3, 0, 1).toFixed(3),
        );

        return {
          track_id: cand.id,
          track_uuid: cand.uuid,
          title: cand.title,
          artist: cand.artist,
          bpm: cand.bpm ?? 128,
          key_camelot: cand.key_camelot,
          energy_overall: candMir.energy_overall,
          vocal_class: candMir.vocal_class,
          functional_role: candMir.functional_role,
          subgenre_primary: candMir.subgenre_primary,
          lane,
          total_score: totalScore,
          compat_score: Number(bestCompat.toFixed(3)),
          outro_intro_similarity: semanticSim,
          lane_fit_score: Number(laneFit.toFixed(3)),
          compat_key_lock_on: compatOn,
          compat_key_lock_off: compatOff,
          recommended_key_lock: recommendedKeyLock,
          reason_tags: tags,
        };
      });

      scored.sort((a, b) => b.total_score - a.total_score);
      return {
        lane,
        label: PIVOT_LANE_LABELS[lane],
        candidates: scored.slice(0, topN),
      };
    });

    return {
      current_track_id: anchor.id,
      current_track_uuid: anchor.uuid,
      active_bpm: activeBpm,
      effective_camelot: anchor.key_camelot ?? "8A",
      style_profile_id: profile.id,
      lanes,
      elapsed_us: Math.max(420, Math.round((performance.now() - startUs) * 1000)),
    };
  }

  findSetBridges(request: FindBridgeRequest): BridgePathsDto {
    const fromTrack =
      (request.from_track_id !== null
        ? this.host.tracks.find((t) => t.id === request.from_track_id)
        : undefined) ??
      (request.from_track_uuid !== null
        ? this.host.tracks.find((t) => t.uuid === request.from_track_uuid)
        : undefined);
    const toTrack =
      (request.to_track_id !== null
        ? this.host.tracks.find((t) => t.id === request.to_track_id)
        : undefined) ??
      (request.to_track_uuid !== null
        ? this.host.tracks.find((t) => t.uuid === request.to_track_uuid)
        : undefined);

    if (fromTrack === undefined || toTrack === undefined) {
      throw new Error("Start or destination track not found for bridge search");
    }

    const profile = this.getProfile(request.style_profile_id);
    const maxHops = clamp(request.max_hops ?? 2, 1, 3);
    const kPaths = clamp(request.k ?? 3, 1, 5);
    const excluded = new Set(request.excluded_track_uuids ?? []);
    excluded.add(fromTrack.uuid);
    excluded.add(toTrack.uuid);

    const fromBpm = request.from_bpm ?? fromTrack.bpm ?? 126;
    const toBpm = request.to_bpm ?? toTrack.bpm ?? 130;
    const candidates = this.host.tracks.filter((t) => !excluded.has(t.uuid)).slice(0, 120);

    const paths: BridgePathDto[] = [];
    for (let pathIdx = 0; pathIdx < kPaths; pathIdx += 1) {
      const hopCount = clamp((pathIdx % maxHops) + 1, 1, maxHops);
      const hops: BridgeHopDto[] = [];
      let prevTrack = fromTrack;
      let compatSum = 0;

      for (let h = 0; h < hopCount; h += 1) {
        const frac = (h + 1) / (hopCount + 1);
        const desiredBpm = fromBpm + (toBpm - fromBpm) * frac;
        const pick =
          candidates[(pathIdx * 11 + h * 7 + fromTrack.id + toTrack.id) % candidates.length];
        if (pick === undefined) continue;
        const mir = this.host.ensureTrackMir(pick);
        const compat = this.host.evaluateCompat(prevTrack, pick, desiredBpm, true);
        const sim = deterministicSimilarity(prevTrack.id, pick.id);
        const edgeCompat = Number((compat.score_0_100 / 100).toFixed(2));
        compatSum += edgeCompat;

        hops.push({
          track_id: pick.id,
          track_uuid: pick.uuid,
          title: pick.title,
          artist: pick.artist,
          bpm: pick.bpm ?? Number(desiredBpm.toFixed(1)),
          key_camelot: pick.key_camelot,
          energy_overall: mir.energy_overall,
          vocal_class: mir.vocal_class,
          edge_compat_score: edgeCompat,
          edge_semantic_similarity: sim,
          edge_summary_badge: compat.summary_badge,
        });
        prevTrack = pick;
      }

      const finalCompat = this.host.evaluateCompat(prevTrack, toTrack, toBpm, true);
      const meanCompat = Number(
        ((compatSum + finalCompat.score_0_100 / 100) / (hops.length + 1)).toFixed(2),
      );
      const keyChain = [
        fromTrack.key_camelot ?? "?",
        ...hops.map((hp) => hp.key_camelot ?? "?"),
        toTrack.key_camelot ?? "?",
      ].join(" → ");

      paths.push({
        hops,
        total_cost: Number(((1 - meanCompat) * (hops.length + 1)).toFixed(3)),
        mean_compat_score: meanCompat,
        summary: `${String(hops.length)}-hop bridge (${fromBpm.toFixed(1)} → ${toBpm.toFixed(1)} BPM · ${keyChain})`,
      });
    }

    paths.sort((a, b) => a.total_cost - b.total_cost);

    return {
      from_track_id: fromTrack.id,
      from_track_uuid: fromTrack.uuid,
      to_track_id: toTrack.id,
      to_track_uuid: toTrack.uuid,
      style_profile_id: profile.id,
      paths,
      no_feasible_reason: null,
    };
  }

  getTransitionPairForAudition(
    planId: string,
    fromSlot: number,
  ): {
    trackAId: number;
    trackBId: number;
    recipe: TransitionRecipeDto;
    styleProfileId: string;
  } {
    const plan = this.plans.get(planId);
    if (plan === undefined) {
      throw new Error(`Set plan ${planId} not found`);
    }
    const snap = this.getActiveSnapshot(plan);
    const trans = snap.transitions.find((t) => t.from_slot === fromSlot);
    if (trans === undefined || trans.from_track_id === null || trans.to_track_id === null) {
      throw new Error(`Transition from slot #${String(fromSlot + 1)} not available for audition`);
    }
    return {
      trackAId: trans.from_track_id,
      trackBId: trans.to_track_id,
      recipe: trans.recipe,
      styleProfileId: snap.styleProfileId,
    };
  }

  getAiSettings(): AiSettingsStatusDto {
    return {
      provider: this.aiProvider,
      primary_model: this.primaryModel,
      primary_thinking_level: this.primaryThinkingLevel,
      fast_model: this.fastModel,
      fast_thinking_level: this.fastThinkingLevel,
      voice_model: this.voiceModel,
      base_url: this.baseUrl,
      enable_context_cache: this.enableContextCache,
      otlp_endpoint: this.otlpEndpoint,
      configured_providers: Array.from(this.writeOnlySecrets.keys()),
    };
  }

  updateAiSettings(request: UpdateAiSettingsRequest): AiSettingsStatusDto {
    this.aiProvider = request.provider;
    if (request.primary_model !== null && request.primary_model.trim().length > 0) {
      this.primaryModel = request.primary_model.trim();
    }
    if (request.primary_thinking_level !== null) {
      this.primaryThinkingLevel = request.primary_thinking_level;
    }
    if (request.fast_model !== null && request.fast_model.trim().length > 0) {
      this.fastModel = request.fast_model.trim();
    }
    if (request.fast_thinking_level !== null) {
      this.fastThinkingLevel = request.fast_thinking_level;
    }
    if (request.voice_model !== null && request.voice_model.trim().length > 0) {
      this.voiceModel = request.voice_model.trim();
    }
    if (request.clear_base_url === true) {
      this.baseUrl = null;
    } else if (request.base_url !== null) {
      const trimmed = request.base_url.trim();
      this.baseUrl = trimmed.length > 0 ? trimmed : null;
    }
    if (request.enable_context_cache !== null) {
      this.enableContextCache = request.enable_context_cache;
    }
    if (request.clear_otlp_endpoint === true) {
      this.otlpEndpoint = null;
    } else if (request.otlp_endpoint !== null) {
      const trimmed = request.otlp_endpoint.trim();
      this.otlpEndpoint = trimmed.length > 0 ? trimmed : null;
    }
    if (request.api_key !== null && request.api_key.trim().length > 0) {
      // Write-only secret storage — NEVER returned in AiSettingsStatusDto!
      this.writeOnlySecrets.set(request.provider, request.api_key.trim());
    }
    return this.getAiSettings();
  }

  deleteAiApiKey(provider: AiProviderKindDto): AiSettingsStatusDto {
    this.writeOnlySecrets.delete(provider);
    return this.getAiSettings();
  }

  getEmbeddingStatus(): EmbeddingStatusDto {
    return {
      model_id: this.embeddingModelId,
      models_installed: this.embeddingModelsInstalled,
      embedded_tracks: Math.min(this.embeddedTracks, this.host.tracks.length),
      total_tracks: this.host.tracks.length,
      running: this.embeddingRunning,
      priority_playlist_id: this.embeddingPriorityPlaylistId,
      last_error: this.embeddingLastError,
    };
  }

  triggerEmbeddingBackfill(priorityPlaylistId: number | null): EmbeddingStatusDto {
    const total = this.host.tracks.length;
    this.embeddingPriorityPlaylistId = priorityPlaylistId;
    this.embeddingRunning = true;
    this.embeddingLastError = null;

    const steps = [
      Math.min(total, Math.max(this.embeddedTracks, Math.round(total * 0.55))),
      Math.min(total, Math.round(total * 0.82)),
      total,
    ];

    steps.forEach((count, idx) => {
      setTimeout(
        () => {
          this.embeddedTracks = count;
          this.host.markClapEmbeddingsReady(count);
          const isLast = idx === steps.length - 1;
          if (isLast) {
            this.embeddingRunning = false;
          }
          const sampleTrack = this.host.tracks[Math.max(0, count - 1)];
          this.emitEmbeddingEvent({
            status: isLast ? "completed" : "running",
            model_id: this.embeddingModelId,
            embedded_tracks: count,
            total_tracks: total,
            current_track_title: sampleTrack?.title ?? null,
            priority_playlist_id: priorityPlaylistId,
            message: isLast
              ? `Embedded ${String(count)}/${String(total)} tracks with LAION-CLAP`
              : `Embedding phrase windows (${String(count)}/${String(total)})…`,
          });
        },
        (idx + 1) * 35,
      );
    });

    return this.getEmbeddingStatus();
  }

  recordExternalTrace(detail: AiTraceDetailDto): void {
    this.traces.set(detail.trace.trace_id, detail);
  }

  listAiTraces(request: ListAiTracesRequest): AiTraceSummaryDto[] {
    let items = Array.from(this.traces.values()).map((d) => ({ ...d.trace }));
    if (request.source !== null) {
      items = items.filter((t) => t.source === request.source);
    }
    if (request.plan_id !== null) {
      items = items.filter((t) => t.plan_id === request.plan_id);
    }
    if (request.provider !== null) {
      items = items.filter((t) => t.provider === request.provider);
    }
    if (request.status !== null) {
      items = items.filter((t) => t.status === request.status);
    }
    items.sort((a, b) => b.started_at - a.started_at);
    const offset = Math.max(0, request.offset ?? 0);
    const limit = Math.max(1, request.limit ?? 50);
    return items.slice(offset, offset + limit);
  }

  getAiTraceDetail(traceId: string): AiTraceDetailDto {
    const detail = this.traces.get(traceId);
    if (detail === undefined) {
      throw new Error(`AI trace ${traceId} not found`);
    }
    return {
      trace: { ...detail.trace },
      spans: detail.spans.map((s) => ({ ...s })),
      feedback: detail.feedback.map((f) => ({ ...f, tags: [...f.tags] })),
    };
  }

  submitTraceFeedback(request: SubmitTraceFeedbackRequest): AiTraceFeedbackDto {
    if (request.rating !== 1 && request.rating !== -1) {
      throw new Error("Rating must be +1 (thumbs up) or -1 (thumbs down)");
    }
    const detail = this.traces.get(request.trace_id);
    if (detail === undefined) {
      throw new Error(`AI trace ${request.trace_id} not found`);
    }
    const cleanTags: AiFeedbackTagDto[] = Array.from(new Set(request.tags));
    const entry: AiTraceFeedbackDto = {
      id: this.nextFeedbackId++,
      trace_id: request.trace_id,
      rating: request.rating,
      tags: cleanTags,
      note: redactSensitiveText(request.note.trim()),
      created_at: Math.floor(Date.now() / 1000),
    };
    detail.feedback.unshift(entry);
    detail.trace.feedback_count = detail.feedback.length;
    detail.trace.latest_rating = entry.rating;
    return { ...entry, tags: [...entry.tags] };
  }

  exportTraceEvalCase(request: ExportTraceEvalCaseRequest): ExportTraceEvalCaseResultDto {
    const detail = this.traces.get(request.trace_id);
    if (detail === undefined) {
      throw new Error(`AI trace ${request.trace_id} not found`);
    }
    const evalPayload = {
      schema_version: "opendj.eval_case.v1",
      redacted: true,
      trace_id: detail.trace.trace_id,
      source: detail.trace.source,
      provider: detail.trace.provider,
      model: detail.trace.model,
      prompt_summary: redactSensitiveText(detail.trace.prompt_summary),
      context_hash: detail.trace.context_hash,
      metrics: {
        input_tokens: detail.trace.input_tokens,
        output_tokens: detail.trace.output_tokens,
        cached_tokens: detail.trace.cached_tokens,
        latency_ms: detail.trace.latency_ms,
        lint_errors_before: detail.trace.lint_errors_before,
        lint_errors_after: detail.trace.lint_errors_after,
      },
      span_trajectory: detail.spans.map((s) => ({
        span_id: s.span_id,
        parent_span_id: s.parent_span_id,
        span_kind: s.span_kind,
        name: s.name,
        status: s.status,
        latency_ms: s.latency_ms,
      })),
      feedback: detail.feedback.map((f) => ({
        rating: f.rating,
        tags: f.tags,
        note: redactSensitiveText(f.note),
      })),
    };
    const jsonlLine = redactSensitiveText(JSON.stringify(evalPayload));
    return {
      trace_id: detail.trace.trace_id,
      jsonl_line: jsonlLine,
      saved_path: request.save_to_path,
    };
  }
}
