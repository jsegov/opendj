import {
  AlertTriangle,
  CheckCircle2,
  Disc3,
  LogOut,
  OctagonX,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Undo2,
} from "lucide-react";
import type { AuditionSessionDto, TransitionPreviewDto, TransitionRecipeDto } from "../bindings";
import { describeArchetype } from "../ipc/previewAdapter";

interface AuditionBannerProps {
  readonly session: AuditionSessionDto;
  readonly preview: TransitionPreviewDto | null;
  readonly isDeckPlaying: boolean;
  readonly hasActiveAutomation: boolean;
  readonly undoAvailable: boolean;
  readonly busy: boolean;
  readonly recipePopoverOpen: boolean;
  readonly onSelectPreset: (preset: TransitionRecipeDto) => void;
  readonly onTogglePlay: () => void;
  readonly onRewind: () => void;
  readonly onToggleTuneRecipe: () => void;
  readonly onOpenBakeCues: () => void;
  readonly onUndo: () => void;
  readonly onAbort: () => void;
  readonly onExitRestore: () => void;
}

export function AuditionBanner({
  session,
  preview,
  isDeckPlaying,
  hasActiveAutomation,
  undoAvailable,
  busy,
  recipePopoverOpen,
  onSelectPreset,
  onTogglePlay,
  onRewind,
  onToggleTuneRecipe,
  onOpenBakeCues,
  onUndo,
  onAbort,
  onExitRestore,
}: AuditionBannerProps) {
  const activeCompat = session.recipe.key_lock_b
    ? session.compat_key_lock_on
    : session.compat_key_lock_off;

  const errorCount = session.diagnostics.filter((d) => d.severity === "error").length;
  const warnCount = session.diagnostics.filter((d) => d.severity === "warning").length;
  const presets = preview?.recipes ?? [session.recipe];

  const isPlayingNow = session.status === "playing" && isDeckPlaying;

  return (
    <section
      className="audition-banner"
      aria-label="Audition Blend Sandbox"
      data-testid="audition-banner"
    >
      <div className="audition-banner-left">
        <span
          className={`audition-status-pill status-${session.status}`}
          data-testid="audition-status"
        >
          AUDITION · {session.status.toUpperCase()}
        </span>

        {/* Recipe Preset Switcher */}
        <fieldset
          className="audition-presets fieldset-reset"
          aria-label="Transition Recipe Presets"
        >
          {presets.map((preset) => {
            const isActive = preset.archetype === session.recipe.archetype;
            return (
              <button
                key={preset.archetype}
                type="button"
                className={`audition-preset-pill ${isActive ? "active" : ""}`}
                disabled={busy}
                data-testid={`audition-preset-${preset.archetype}`}
                onClick={() => {
                  onSelectPreset(preset);
                }}
              >
                {describeArchetype(preset.archetype)}
              </button>
            );
          })}
        </fieldset>

        {/* Dual-Mode Key Lock Compatibility Badge */}
        <span
          className={`compat-pill ${
            !session.recipe.key_lock_b && activeCompat.in_dead_zone
              ? "compat-pill-amber"
              : "compat-pill-cyan"
          }`}
          data-testid="audition-compat-badge"
          title={activeCompat.summary_badge}
        >
          {activeCompat.summary_badge} · {String(activeCompat.score_0_100)}
        </span>

        {/* Inline Lint Count Badge */}
        <button
          type="button"
          className={`lint-count-badge ${
            errorCount > 0 ? "lint-error" : warnCount > 0 ? "lint-warn" : "lint-clean"
          }`}
          data-testid="audition-lint-badge"
          onClick={onToggleTuneRecipe}
        >
          {errorCount > 0 || warnCount > 0 ? (
            <AlertTriangle size={11} />
          ) : (
            <CheckCircle2 size={11} />
          )}
          <span>
            {errorCount > 0
              ? `${String(errorCount)} ERR${warnCount > 0 ? ` · ${String(warnCount)} WARN` : ""}`
              : warnCount > 0
                ? `${String(warnCount)} WARN`
                : "0 LINTS"}
          </span>
        </button>
      </div>

      <div className="audition-banner-actions">
        <button
          type="button"
          className={`btn-primary btn-xs ${isPlayingNow ? "btn-audition-playing" : ""}`}
          disabled={busy}
          data-testid="audition-play-btn"
          onClick={onTogglePlay}
        >
          {isPlayingNow ? <Pause size={12} /> : <Play size={12} />}
          <span>{isPlayingNow ? "Pause" : "Play"}</span>
        </button>

        <button
          type="button"
          className="btn-ghost btn-xs"
          disabled={busy}
          data-testid="audition-replay-btn"
          title="Rewind to pre-roll and replay blend (R)"
          onClick={onRewind}
        >
          <RotateCcw size={12} />
          <span>Replay (R)</span>
        </button>

        <button
          type="button"
          className={`btn-ghost btn-xs ${recipePopoverOpen ? "btn-active-cyan" : ""}`}
          data-testid="audition-tune-btn"
          aria-expanded={recipePopoverOpen}
          onClick={onToggleTuneRecipe}
        >
          <SlidersHorizontal size={12} />
          <span>Tune Recipe</span>
        </button>

        <button
          type="button"
          className="btn-ghost btn-xs btn-bake-trigger"
          data-testid="audition-bake-btn"
          onClick={onOpenBakeCues}
        >
          <Disc3 size={12} />
          <span>Bake Cues for CDJ</span>
        </button>

        <button
          type="button"
          className="btn-ghost btn-xs"
          disabled={!undoAvailable}
          data-testid="audition-undo-btn"
          title="Undo last automation group (⌘Z)"
          onClick={onUndo}
        >
          <Undo2 size={12} />
          <span>Undo (⌘Z)</span>
        </button>

        <button
          type="button"
          className="btn-danger btn-xs"
          disabled={!hasActiveAutomation && session.status !== "playing"}
          data-testid="audition-abort-btn"
          title="Immediately abort active automation (Esc)"
          onClick={onAbort}
        >
          <OctagonX size={12} />
          <span>Abort (Esc)</span>
        </button>

        <button
          type="button"
          className="btn-ghost btn-xs"
          disabled={busy}
          data-testid="audition-exit-btn"
          title={
            session.can_restore_previous
              ? "Exit sandbox and restore pre-audition decks & mixer"
              : "Exit Audition Blend sandbox"
          }
          onClick={onExitRestore}
        >
          <LogOut size={12} />
          <span>Exit &amp; Restore</span>
        </button>
      </div>
    </section>
  );
}
