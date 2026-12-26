import {
  KeyRound,
  MessageSquare,
  Mic,
  MicOff,
  OctagonX,
  Power,
  RotateCcw,
  Send,
  Undo2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { type SyntheticEvent, useEffect, useRef, useState } from "react";
import type { PttDuckPolicyDto, VoiceSessionStateDto } from "../bindings";
import type { VoiceStateHandle } from "../state/useVoiceState";

interface VoiceCopilotHudProps {
  readonly voice: VoiceStateHandle;
  readonly hasAuditionSession: boolean;
  readonly canAbortAutomation: boolean;
  readonly undoAvailable: boolean;
  readonly onReplayBlend: () => void;
  readonly onAbortAutomation: () => void;
  readonly onUndoAutomation: () => void;
  readonly onOpenAiSettings: () => void;
}

const STATE_LABELS: Record<VoiceSessionStateDto, string> = {
  idle: "IDLE",
  connecting: "CONNECTING",
  setup_pending: "SETUP",
  ready: "READY",
  listening: "LISTENING",
  processing: "PROCESSING",
  speaking: "SPEAKING",
  reconnecting: "RECONNECTING",
};

const QUICK_COMMANDS: readonly { readonly label: string; readonly prompt: string }[] = [
  { label: "Replay 4B", prompt: "Replay audition blend 4 bars" },
  { label: "Ramp Bass EQ", prompt: "Ramp Deck B bass EQ smoothly over 8 bars" },
  { label: "Filter Wash", prompt: "Ramp Deck A HPF filter washout" },
  { label: "Bake Cues", prompt: "Save blend and bake cues for CDJ" },
  { label: "Suggest Next", prompt: "Suggest next harmonic tracks" },
];

function isEditableTarget(target: EventTarget | null): boolean {
  if (target === null || typeof target !== "object") {
    return false;
  }
  const el = target as Partial<HTMLElement>;
  const tag = typeof el.tagName === "string" ? el.tagName.toUpperCase() : "";
  return (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    el.isContentEditable === true ||
    el.getAttribute?.("contenteditable") === "true"
  );
}

function shortToolName(name: string): string {
  switch (name) {
    case "schedule_mixer_ramps":
      return "ramp_eq";
    case "replay_audition_blend":
      return "replay_blend";
    case "save_blend_and_bake_cues":
      return "bake_cues";
    case "abort_pending_automation":
      return "abort_auto";
    case "undo_last_action":
      return "undo";
    case "suggest_next_tracks":
      return "suggest_next";
    default:
      return name;
  }
}

export function VoiceCopilotHud({
  voice,
  hasAuditionSession,
  canAbortAutomation,
  undoAvailable,
  onReplayBlend,
  onAbortAutomation,
  onUndoAutomation,
  onOpenAiSettings,
}: VoiceCopilotHudProps) {
  const [popoverOpen, setPopoverOpen] = useState<boolean>(false);
  const [commandDraft, setCommandDraft] = useState<string>("");
  const inputRef = useRef<HTMLInputElement | null>(null);
  const pointerHeldRef = useRef<boolean>(false);

  const pttDownRef = useRef(voice.pttDown);
  pttDownRef.current = voice.pttDown;
  const pttUpRef = useRef(voice.pttUp);
  pttUpRef.current = voice.pttUp;
  const pttHeldRef = useRef(voice.pttHeld);
  pttHeldRef.current = voice.pttHeld;

  // Focus text-turn input when popover opens
  useEffect(() => {
    if (popoverOpen) {
      inputRef.current?.focus();
    }
  }, [popoverOpen]);

  // Strict input-guarded Backquote PTT shortcut + window.blur / pointerup safety release
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (
        event.code !== "Backquote" ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey ||
        isEditableTarget(event.target)
      ) {
        return;
      }
      event.preventDefault();
      if (event.repeat) {
        return;
      }
      void pttDownRef.current();
    };

    const onKeyUp = (event: KeyboardEvent): void => {
      if (event.code !== "Backquote") {
        return;
      }
      if (pttHeldRef.current) {
        event.preventDefault();
        void pttUpRef.current();
      }
    };

    const onWindowBlur = (): void => {
      pointerHeldRef.current = false;
      if (pttHeldRef.current) {
        void pttUpRef.current();
      }
    };

    const onWindowPointerUp = (): void => {
      if (pointerHeldRef.current) {
        pointerHeldRef.current = false;
        void pttUpRef.current();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onWindowBlur);
    window.addEventListener("pointerup", onWindowPointerUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onWindowBlur);
      window.removeEventListener("pointerup", onWindowPointerUp);
    };
  }, []);

  const handleSubmitTextTurn = (event: SyntheticEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const trimmed = commandDraft.trim();
    if (trimmed.length === 0) {
      return;
    }
    setCommandDraft("");
    setPopoverOpen(false);
    void voice.sendTextTurn(trimmed);
  };

  const handleQuickPrompt = (prompt: string): void => {
    setPopoverOpen(false);
    void voice.sendTextTurn(prompt);
  };

  const micPct = Math.round(Math.max(0, Math.min(1, voice.micLevel)) * 100);
  const isListening = voice.pttHeld || voice.state === "listening";
  const displayTranscript =
    voice.outputTranscript.length > 0
      ? voice.outputTranscript
      : voice.inputTranscript.length > 0
        ? `“${voice.inputTranscript}”`
        : "Set-prep voice ready · hold ` or click Ask";

  return (
    <section
      className="voice-hud-bar"
      aria-label="Set-Prep Voice Copilot HUD"
      data-testid="voice-copilot-hud"
    >
      {/* Left: PTT Hold Button, 8-State Lifecycle Pill, Live Mic VU Meter */}
      <div className="voice-hud-left">
        <button
          type="button"
          className={`voice-ptt-btn ${isListening ? "is-listening" : ""} ${
            voice.running ? "is-armed" : ""
          }`}
          aria-label="Push to Talk (hold Backquote)"
          aria-pressed={isListening}
          data-testid="voice-ptt-btn"
          onPointerDown={(e) => {
            e.preventDefault();
            pointerHeldRef.current = true;
            void voice.pttDown();
          }}
          onPointerUp={() => {
            pointerHeldRef.current = false;
            void voice.pttUp();
          }}
          onPointerCancel={() => {
            pointerHeldRef.current = false;
            void voice.pttUp();
          }}
        >
          {isListening ? <Mic size={12} /> : <MicOff size={12} />}
          <span>{isListening ? "LIVE" : "PTT"}</span>
          <kbd className="voice-kbd">`</kbd>
        </button>

        <span
          className={`voice-state-pill state-${voice.state}`}
          data-testid="voice-state-pill"
          data-voice-state={voice.state}
        >
          <span className="voice-state-dot" aria-hidden="true" />
          <span>{STATE_LABELS[voice.state]}</span>
        </span>

        <div
          className="voice-mic-meter"
          role="meter"
          aria-label="Microphone level"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={micPct}
          data-testid="voice-mic-meter"
        >
          <div
            className={`voice-mic-meter-fill ${micPct > 70 ? "meter-hot" : ""}`}
            style={{ width: `${String(micPct)}%` }}
          />
        </div>
      </div>

      {/* Center: Missing-Key CTA / Error / Live Transcript + NON_BLOCKING Tool Chips + Text Turn Popover */}
      <div className="voice-hud-center">
        {voice.missingApiKey ? (
          <div className="voice-missing-key-cta" data-testid="voice-missing-key-cta">
            <KeyRound size={12} className="voice-warn-icon" />
            <span className="voice-cta-text">Gemini API key missing</span>
            <button
              type="button"
              className="voice-cta-btn"
              data-testid="voice-open-ai-settings-btn"
              onClick={onOpenAiSettings}
            >
              Open AI Settings
            </button>
          </div>
        ) : voice.lastError !== null ? (
          <div className="voice-error-inline" role="alert" data-testid="voice-error-banner">
            <span className="voice-error-text" title={voice.lastError}>
              {voice.lastError}
            </span>
            <button
              type="button"
              className="voice-icon-xs"
              aria-label="Dismiss voice error"
              onClick={voice.clearError}
            >
              <X size={11} />
            </button>
          </div>
        ) : (
          <div className="voice-transcript-zone">
            <span
              className={`voice-transcript-text ${
                voice.outputTranscript.length === 0 && voice.inputTranscript.length === 0
                  ? "is-placeholder"
                  : ""
              }`}
              data-testid="voice-transcript"
              title={displayTranscript}
            >
              {displayTranscript}
            </span>

            {voice.toolChips.length > 0 && (
              <div className="voice-tool-chips" data-testid="voice-tool-chips">
                {voice.toolChips.slice(-3).map((chip) => (
                  <span
                    key={chip.callId}
                    className={`voice-tool-chip ${chip.ok ? "chip-ok" : "chip-err"}`}
                    data-testid={`voice-tool-chip-${chip.name}`}
                    title={chip.summary}
                  >
                    {shortToolName(chip.name)}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="voice-text-turn-anchor">
          <button
            type="button"
            className={`voice-chip-btn ${popoverOpen ? "active-cyan" : ""}`}
            aria-label="Send typed voice copilot command"
            aria-expanded={popoverOpen}
            disabled={voice.textTurnBusy}
            data-testid="voice-text-turn-toggle"
            onClick={() => {
              setPopoverOpen((prev) => !prev);
            }}
          >
            <MessageSquare size={11} />
            <span>Ask</span>
          </button>

          {popoverOpen && (
            <dialog
              open
              className="voice-text-popover"
              aria-label="Send Voice Copilot Command"
              data-testid="voice-text-turn-popover"
            >
              <form className="voice-text-form" onSubmit={handleSubmitTextTurn}>
                <input
                  ref={inputRef}
                  type="text"
                  className="voice-text-input"
                  placeholder="Replay 4 bars, ramp bass EQ, or bake cues…"
                  aria-label="Voice copilot command"
                  value={commandDraft}
                  data-testid="voice-text-turn-input"
                  onChange={(e) => {
                    setCommandDraft(e.target.value);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") {
                      e.stopPropagation();
                      setPopoverOpen(false);
                    }
                  }}
                />
                <button
                  type="submit"
                  className="btn-primary btn-xs"
                  disabled={commandDraft.trim().length === 0 || voice.textTurnBusy}
                  data-testid="voice-text-turn-submit"
                >
                  <Send size={11} />
                  <span>Send</span>
                </button>
              </form>

              <div className="voice-quick-prompts">
                {QUICK_COMMANDS.map((cmd) => (
                  <button
                    key={cmd.label}
                    type="button"
                    className="micro-btn"
                    onClick={() => {
                      handleQuickPrompt(cmd.prompt);
                    }}
                  >
                    {cmd.label}
                  </button>
                ))}
              </div>
            </dialog>
          )}
        </div>
      </div>

      {/* Right: Safety Controls (Replay / Abort / Undo), Mode, Reply Mode, Duck Policy, Power */}
      <div className="voice-hud-right">
        <div className="voice-safety-group">
          <button
            type="button"
            className="voice-chip-btn"
            aria-label="Replay audition blend"
            title="Replay active audition blend (R)"
            disabled={!hasAuditionSession}
            data-testid="voice-quick-replay"
            onClick={onReplayBlend}
          >
            <RotateCcw size={11} />
            <span>Replay</span>
          </button>

          <button
            type="button"
            className="voice-chip-btn voice-chip-danger"
            aria-label="Abort active automation"
            title="Abort active automation (Esc)"
            disabled={!canAbortAutomation}
            data-testid="voice-quick-abort"
            onClick={onAbortAutomation}
          >
            <OctagonX size={11} />
            <span>Abort</span>
          </button>

          <button
            type="button"
            className="voice-chip-btn"
            aria-label="Undo last automation"
            title="Undo last automation (⌘Z)"
            disabled={!undoAvailable}
            data-testid="voice-quick-undo"
            onClick={onUndoAutomation}
          >
            <Undo2 size={11} />
            <span>Undo</span>
          </button>
        </div>

        <fieldset
          className="voice-seg-group fieldset-reset"
          aria-label="Voice activation mode"
          data-testid="voice-mode-toggle"
        >
          <button
            type="button"
            className={`voice-seg-btn ${voice.mode === "ptt" ? "active" : ""}`}
            aria-pressed={voice.mode === "ptt"}
            data-testid="voice-mode-ptt"
            onClick={() => {
              void voice.setMode("ptt");
            }}
          >
            PTT
          </button>
          <button
            type="button"
            className={`voice-seg-btn ${voice.mode === "hands_free" ? "active" : ""}`}
            aria-pressed={voice.mode === "hands_free"}
            data-testid="voice-mode-hands-free"
            onClick={() => {
              void voice.setMode("hands_free");
            }}
          >
            Hands-Free
          </button>
        </fieldset>

        <fieldset
          className="voice-seg-group fieldset-reset"
          aria-label="Voice reply mode"
          data-testid="voice-reply-mode-toggle"
        >
          <button
            type="button"
            className={`voice-seg-btn ${voice.replyMode === "spoken" ? "active" : ""}`}
            aria-pressed={voice.replyMode === "spoken"}
            data-testid="voice-reply-spoken"
            title="Spoken 24 kHz audio replies into monitor mix"
            onClick={() => {
              void voice.setReplyMode("spoken");
            }}
          >
            <Volume2 size={10} />
            <span>Spoken</span>
          </button>
          <button
            type="button"
            className={`voice-seg-btn ${voice.replyMode === "silent_visual" ? "active active-silent" : ""}`}
            aria-pressed={voice.replyMode === "silent_visual"}
            data-testid="voice-reply-silent"
            title="SILENT visual-only replies (zero WebSocket reconnect)"
            onClick={() => {
              void voice.setReplyMode("silent_visual");
            }}
          >
            <VolumeX size={10} />
            <span>SILENT</span>
          </button>
        </fieldset>

        <select
          className="voice-duck-select"
          aria-label="Voice monitor duck policy"
          value={voice.duckPolicy}
          data-testid="voice-duck-policy-select"
          onChange={(e) => {
            void voice.setDuckPolicy(e.target.value as PttDuckPolicyDto);
          }}
        >
          <option value="duck_15db">Duck -15dB</option>
          <option value="pause_decks">Pause</option>
          <option value="off_headphones">Headphones</option>
        </select>

        <button
          type="button"
          className={`voice-power-btn ${voice.running ? "is-on" : ""}`}
          aria-label={voice.running ? "Stop voice session" : "Start voice session"}
          aria-pressed={voice.running}
          title={
            voice.running
              ? "Stop voice session and close microphone"
              : "Start set-prep voice copilot session"
          }
          disabled={voice.sessionBusy}
          data-testid="voice-power-btn"
          onClick={() => {
            if (voice.running) {
              void voice.stopSession();
            } else {
              void voice.startSession();
            }
          }}
        >
          <Power size={12} />
        </button>
      </div>
    </section>
  );
}
