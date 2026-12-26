import { AlertTriangle, CheckCircle2, GitBranch, Sparkles } from "lucide-react";
import type { PlannedTransitionDto } from "../bindings";
import { shortArchetypeLabel } from "../utils/setIde";

interface TransitionNodePillProps {
  readonly transition: PlannedTransitionDto;
  readonly isSelected: boolean;
  readonly busy: boolean;
  readonly onSelect: () => void;
  readonly onAuditionBlend: () => void;
  readonly onFindBridge: () => void;
}

export function TransitionNodePill({
  transition,
  isSelected,
  busy,
  onSelect,
  onAuditionBlend,
  onFindBridge,
}: TransitionNodePillProps) {
  const compatPct = Math.round(transition.compat_score * 100);
  const hasError = transition.lint_errors > 0;
  const hasWarning = transition.lint_warnings > 0;

  return (
    <div
      className={`transition-node-pill ${isSelected ? "selected" : ""} ${
        hasError ? "lint-error" : hasWarning ? "lint-warning" : "lint-clean"
      }`}
      data-testid={`transition-pill-${String(transition.from_slot)}`}
    >
      <button
        type="button"
        className="transition-pill-summary"
        title={transition.rationale}
        onClick={onSelect}
      >
        <span className="transition-arch">{shortArchetypeLabel(transition.recipe.archetype)}</span>
        <div className="transition-meta-row mono-tiny">
          <span>{String(transition.recipe.blend_bars)}B</span>
          <span>·</span>
          <span className={compatPct >= 80 ? "compat-good" : "compat-mid"}>
            {String(compatPct)}%
          </span>
        </div>
        <span
          className={`transition-lint-chip ${
            hasError ? "chip-err" : hasWarning ? "chip-warn" : "chip-ok"
          }`}
        >
          {hasError ? (
            <>
              <AlertTriangle size={10} />
              {String(transition.lint_errors)} ERR
            </>
          ) : hasWarning ? (
            <>
              <AlertTriangle size={10} />
              {String(transition.lint_warnings)} WARN
            </>
          ) : (
            <>
              <CheckCircle2 size={10} />
              CLEAN
            </>
          )}
        </span>
      </button>

      <div className="transition-pill-actions">
        <button
          type="button"
          className="micro-btn transition-audition-btn"
          disabled={busy || transition.from_track_id === null || transition.to_track_id === null}
          data-testid={`transition-audition-btn-${String(transition.from_slot)}`}
          title="Load transition tracks onto Decks A/B & launch Studio Audition Blend"
          onClick={onAuditionBlend}
        >
          <Sparkles size={10} />
          <span>Audition Blend</span>
        </button>
        <button
          type="button"
          className="micro-btn transition-bridge-btn"
          disabled={busy}
          data-testid={`transition-bridge-btn-${String(transition.from_slot)}`}
          title="Find 1..3-hop harmonic/BPM bridge tracks between these slots"
          onClick={onFindBridge}
        >
          <GitBranch size={10} />
          <span>Find Bridge</span>
        </button>
      </div>
    </div>
  );
}
