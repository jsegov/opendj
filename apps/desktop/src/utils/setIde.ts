import type {
  AiFeedbackTagDto,
  AiProviderKindDto,
  AiSpanKindDto,
  AiThinkingLevelDto,
  AiTraceSpanDto,
  SetLengthTargetDto,
  TransitionArchetypeDto,
} from "../bindings";

export type WorkspaceMode = "studio" | "set_ide";
export type SetIdeDrawerTab = "agent" | "traces" | "pivot";

export const DURATION_PRESETS: readonly { readonly minutes: number; readonly label: string }[] = [
  { minutes: 30, label: "30m" },
  { minutes: 60, label: "1h" },
  { minutes: 120, label: "2h" },
  { minutes: 240, label: "4h" },
  { minutes: 480, label: "8h" },
];

export const THINKING_LEVEL_OPTIONS: readonly {
  readonly level: AiThinkingLevelDto;
  readonly label: string;
}[] = [
  { level: "default", label: "Model Default" },
  { level: "minimal", label: "Minimal (Helium / Flash-Lite)" },
  { level: "low", label: "Low" },
  { level: "medium", label: "Medium" },
  { level: "high", label: "High" },
  { level: "xhigh", label: "Extra High (xhigh)" },
];

export const AI_PROVIDER_META: readonly {
  readonly kind: AiProviderKindDto;
  readonly label: string;
  readonly defaultPrimary: string;
  readonly defaultPrimaryThinking: AiThinkingLevelDto;
  readonly defaultFast: string;
  readonly defaultFastThinking: AiThinkingLevelDto;
  readonly defaultVoice: string;
  readonly requiresKey: boolean;
}[] = [
  {
    kind: "gemini",
    label: "Gemini (BYOK)",
    defaultPrimary: "gemini-4-neon",
    defaultPrimaryThinking: "medium",
    defaultFast: "gemini-helium",
    defaultFastThinking: "low",
    defaultVoice: "gemini-live-1",
    requiresKey: true,
  },
  {
    kind: "anthropic",
    label: "Anthropic",
    defaultPrimary: "claude-sonnet-4-5",
    defaultPrimaryThinking: "default",
    defaultFast: "claude-haiku-4-5",
    defaultFastThinking: "default",
    defaultVoice: "gemini-live-1",
    requiresKey: true,
  },
  {
    kind: "openai",
    label: "OpenAI",
    defaultPrimary: "gpt-4.1",
    defaultPrimaryThinking: "default",
    defaultFast: "gpt-4.1-mini",
    defaultFastThinking: "default",
    defaultVoice: "gpt-4o-realtime-preview",
    requiresKey: true,
  },
  {
    kind: "local_openai_compat",
    label: "Local OpenAI-Compat",
    defaultPrimary: "qwen2.5:14b",
    defaultPrimaryThinking: "default",
    defaultFast: "qwen2.5:7b",
    defaultFastThinking: "default",
    defaultVoice: "local-voice",
    requiresKey: false,
  },
  {
    kind: "mock",
    label: "Mock (Zero-Network)",
    defaultPrimary: "mock-set-ide-v1",
    defaultPrimaryThinking: "default",
    defaultFast: "mock-critic-v1",
    defaultFastThinking: "default",
    defaultVoice: "mock-voice-v1",
    requiresKey: false,
  },
];

export const FEEDBACK_TAG_OPTIONS: readonly {
  readonly tag: AiFeedbackTagDto;
  readonly label: string;
  readonly sentiment: "neg" | "pos";
}[] = [
  { tag: "wrong_vibe", label: "Wrong Vibe", sentiment: "neg" },
  { tag: "vocal_clash", label: "Vocal Clash", sentiment: "neg" },
  { tag: "bad_bridge", label: "Bad Bridge", sentiment: "neg" },
  { tag: "ignored_constraint", label: "Ignored Constraint", sentiment: "neg" },
  { tag: "great_transition", label: "Great Transition", sentiment: "pos" },
  { tag: "good_pacing", label: "Good Pacing", sentiment: "pos" },
];

export function providerDisplayName(provider: AiProviderKindDto): string {
  const found = AI_PROVIDER_META.find((p) => p.kind === provider);
  return found !== undefined ? found.label : provider;
}

export function formatSetDurationSec(totalSec: number): string {
  const safe = Math.max(0, Math.round(totalSec));
  const hours = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  if (hours > 0) {
    return `${String(hours)}h ${String(mins).padStart(2, "0")}m`;
  }
  return `${String(mins)}m`;
}

export function formatLengthTarget(target: SetLengthTargetDto): string {
  if (target.kind === "track_count") {
    return `${String(target.tracks)} tracks`;
  }
  if (target.minutes >= 60 && target.minutes % 60 === 0) {
    return `${String(target.minutes / 60)}h`;
  }
  return `${String(target.minutes)}m`;
}

export function shortArchetypeLabel(archetype: TransitionArchetypeDto): string {
  switch (archetype) {
    case "bass_swap":
      return "Bass Swap";
    case "vocal_mid_scoop":
      return "Vocal Scoop";
    case "outro_active_loop":
      return "Outro Loop";
    case "hpf_washout":
      return "HPF Wash";
    case "lpf_reveal":
      return "LPF Reveal";
    case "drop_swap":
      return "Drop Swap";
    case "tempo_glide_blend":
      return "BPM Glide";
    case "breakdown_cut":
      return "Break Cut";
    case "double_drop":
      return "Double Drop";
    case "quick_cut":
      return "Quick Cut";
    case "custom":
      return "Custom";
  }
}

export function spanKindLabel(kind: AiSpanKindDto): string {
  switch (kind) {
    case "agent_turn":
      return "AGENT";
    case "llm_call":
      return "LLM";
    case "tool_call":
      return "TOOL";
    case "subagent":
      return "SUBAGENT";
    case "voice_turn":
      return "VOICE";
    case "lint_check":
      return "LINT";
  }
}

export interface TraceSpanTreeNode {
  readonly span: AiTraceSpanDto;
  readonly depth: number;
  readonly children: readonly TraceSpanTreeNode[];
}

export function buildSpanTree(spans: readonly AiTraceSpanDto[]): readonly TraceSpanTreeNode[] {
  const byId = new Map<string, AiTraceSpanDto>();
  const childrenMap = new Map<string | null, AiTraceSpanDto[]>();

  for (const s of spans) {
    byId.set(s.span_id, s);
  }

  for (const s of spans) {
    const parentKey =
      s.parent_span_id !== null && byId.has(s.parent_span_id) ? s.parent_span_id : null;
    const bucket = childrenMap.get(parentKey) ?? [];
    bucket.push(s);
    childrenMap.set(parentKey, bucket);
  }

  const visited = new Set<string>();
  const buildLevel = (parentId: string | null, depth: number): TraceSpanTreeNode[] => {
    const list = childrenMap.get(parentId) ?? [];
    const nodes: TraceSpanTreeNode[] = [];
    for (const item of list) {
      if (visited.has(item.span_id)) continue;
      visited.add(item.span_id);
      nodes.push({
        span: item,
        depth,
        children: buildLevel(item.span_id, depth + 1),
      });
    }
    return nodes;
  };

  return buildLevel(null, 0);
}

export function prettyPrintJson(raw: string | null): string {
  if (raw === null || raw.trim().length === 0) {
    return "{}";
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    return JSON.stringify(parsed, null, 2);
  } catch {
    return raw;
  }
}
