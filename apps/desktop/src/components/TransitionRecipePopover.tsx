import { AlertTriangle, CheckCircle2, Sparkles, Wand2, X } from "lucide-react";
import type {
  AuditionSessionDto,
  TransitionArchetypeDto,
  TransitionModeDto,
  TransitionRecipeDto,
} from "../bindings";
import { describeArchetype } from "../ipc/previewAdapter";

interface TransitionRecipePopoverProps {
  readonly session: AuditionSessionDto;
  readonly busy: boolean;
  readonly onUpdateRecipe: (next: TransitionRecipeDto) => void;
  readonly onClose: () => void;
}

const ARCHETYPE_OPTIONS: readonly TransitionArchetypeDto[] = [
  "bass_swap",
  "vocal_mid_scoop",
  "outro_active_loop",
  "hpf_washout",
  "lpf_reveal",
  "drop_swap",
  "tempo_glide_blend",
  "breakdown_cut",
  "double_drop",
  "quick_cut",
  "custom",
];

const BLEND_BAR_OPTIONS = [8, 16, 32, 64] as const;
const OUTRO_LOOP_OPTIONS: readonly (number | null)[] = [null, 4, 8, 16];
const BPM_GLIDE_OPTIONS = [0, 8, 16, 32] as const;

function modeForArchetype(archetype: TransitionArchetypeDto): TransitionModeDto {
  switch (archetype) {
    case "outro_active_loop":
      return "loop_bridge";
    case "tempo_glide_blend":
      return "tempo_glide";
    case "drop_swap":
    case "breakdown_cut":
      return "breakdown_hard_cut";
    case "double_drop":
      return "double_drop";
    case "quick_cut":
      return "quick_phrase_cut";
    default:
      return "beatmatched_blend";
  }
}

export function TransitionRecipePopover({
  session,
  busy,
  onUpdateRecipe,
  onClose,
}: TransitionRecipePopoverProps) {
  const { recipe, compat_key_lock_on: compatOn, compat_key_lock_off: compatOff } = session;

  const patchRecipe = (partial: Partial<TransitionRecipeDto>): void => {
    onUpdateRecipe({
      ...recipe,
      ...partial,
    });
  };

  const handleArchetypeChange = (nextArch: TransitionArchetypeDto): void => {
    const partial: Partial<TransitionRecipeDto> = {
      archetype: nextArch,
      transition_mode: modeForArchetype(nextArch),
    };
    if (nextArch === "outro_active_loop" && recipe.outro_loop_a_bars === null) {
      onUpdateRecipe({ ...recipe, ...partial, outro_loop_a_bars: 8 });
      return;
    }
    if (nextArch === "vocal_mid_scoop" && recipe.eq_mid_scoop_b_db > -6) {
      onUpdateRecipe({ ...recipe, ...partial, eq_mid_scoop_b_db: -12 });
      return;
    }
    if (nextArch === "hpf_washout" && recipe.filter_sweep_a < 0.2) {
      onUpdateRecipe({ ...recipe, ...partial, filter_sweep_a: 0.65 });
      return;
    }
    if (nextArch === "lpf_reveal" && recipe.filter_sweep_b > -0.2) {
      onUpdateRecipe({ ...recipe, ...partial, filter_sweep_b: -0.65 });
      return;
    }
    if (nextArch === "tempo_glide_blend" && recipe.bpm_glide_bars === 0) {
      onUpdateRecipe({ ...recipe, ...partial, bpm_glide_bars: 16 });
      return;
    }
    patchRecipe(partial);
  };

  return (
    <section
      className="recipe-popover"
      aria-label="Transition Recipe Controls"
      data-testid="recipe-popover"
    >
      <div className="recipe-popover-head">
        <div className="recipe-head-title">
          <Sparkles size={13} className="brand-icon" />
          <span>TRANSITION RECIPE CONTROLS</span>
          <span className="mono-chip">{recipe.target_bpm.toFixed(1)} BPM</span>
        </div>
        <button
          type="button"
          className="icon-btn"
          aria-label="Close Recipe Controls"
          onClick={onClose}
        >
          <X size={13} />
        </button>
      </div>

      <div className="recipe-popover-grid">
        {/* Column 1: Archetype & Bar-Snapped Steppers */}
        <div className="recipe-col">
          <div className="recipe-field">
            <label className="field-label" htmlFor="recipe-archetype-select">
              Recipe Archetype
            </label>
            <select
              id="recipe-archetype-select"
              className="studio-select"
              value={recipe.archetype}
              disabled={busy}
              onChange={(e) => {
                handleArchetypeChange(e.target.value as TransitionArchetypeDto);
              }}
            >
              {ARCHETYPE_OPTIONS.map((arch) => (
                <option key={arch} value={arch}>
                  {describeArchetype(arch)}
                </option>
              ))}
            </select>
          </div>

          <div className="stepper-grid">
            <div className="stepper-box">
              <span className="micro-label">MIX OUT (A)</span>
              <div className="stepper-controls">
                <button
                  type="button"
                  className="micro-btn"
                  disabled={busy || recipe.mix_out_bar_a === 0}
                  onClick={() => {
                    patchRecipe({ mix_out_bar_a: Math.max(0, recipe.mix_out_bar_a - 4) });
                  }}
                >
                  -4
                </button>
                <span className="mono-chip" data-testid="recipe-mix-out-bar">
                  Bar {String(recipe.mix_out_bar_a + 1)}
                </span>
                <button
                  type="button"
                  className="micro-btn"
                  disabled={busy}
                  onClick={() => {
                    patchRecipe({ mix_out_bar_a: recipe.mix_out_bar_a + 4 });
                  }}
                >
                  +4
                </button>
              </div>
            </div>

            <div className="stepper-box">
              <span className="micro-label">MIX IN (B)</span>
              <div className="stepper-controls">
                <button
                  type="button"
                  className="micro-btn"
                  disabled={busy || recipe.mix_in_bar_b === 0}
                  onClick={() => {
                    patchRecipe({ mix_in_bar_b: Math.max(0, recipe.mix_in_bar_b - 4) });
                  }}
                >
                  -4
                </button>
                <span className="mono-chip" data-testid="recipe-mix-in-bar">
                  Bar {String(recipe.mix_in_bar_b + 1)}
                </span>
                <button
                  type="button"
                  className="micro-btn"
                  disabled={busy}
                  onClick={() => {
                    patchRecipe({ mix_in_bar_b: recipe.mix_in_bar_b + 4 });
                  }}
                >
                  +4
                </button>
              </div>
            </div>
          </div>

          <div className="recipe-field">
            <span className="micro-label">BLEND LENGTH (BARS)</span>
            <div className="pill-row">
              {BLEND_BAR_OPTIONS.map((bars) => (
                <button
                  key={bars}
                  type="button"
                  className={`micro-btn ${recipe.blend_bars === bars ? "active-cyan" : ""}`}
                  disabled={busy}
                  data-testid={`recipe-blend-bars-${String(bars)}`}
                  onClick={() => {
                    const nextSwap =
                      recipe.bass_swap_offset_bars !== null
                        ? Math.min(bars - 1, Math.max(2, Math.floor(bars / 2)))
                        : null;
                    patchRecipe({ blend_bars: bars, bass_swap_offset_bars: nextSwap });
                  }}
                >
                  {String(bars)}
                </button>
              ))}
            </div>
          </div>

          <div className="recipe-field">
            <span className="micro-label">BASS SWAP PIVOT</span>
            <div className="pill-row">
              <button
                type="button"
                className={`micro-btn ${recipe.bass_swap_offset_bars === null ? "active-amber" : ""}`}
                disabled={busy}
                onClick={() => {
                  patchRecipe({ bass_swap_offset_bars: null });
                }}
              >
                Off
              </button>
              {[4, 8, 16, 32]
                .filter((b) => b < recipe.blend_bars)
                .map((barOffset) => (
                  <button
                    key={barOffset}
                    type="button"
                    className={`micro-btn ${recipe.bass_swap_offset_bars === barOffset ? "active-cyan" : ""}`}
                    disabled={busy}
                    onClick={() => {
                      patchRecipe({ bass_swap_offset_bars: barOffset });
                    }}
                  >
                    Bar +{String(barOffset)}
                  </button>
                ))}
            </div>
          </div>

          <div className="stepper-grid">
            <div className="recipe-field">
              <span className="micro-label">OUTRO LOOP (A)</span>
              <div className="pill-row">
                {OUTRO_LOOP_OPTIONS.map((bars) => (
                  <button
                    key={bars === null ? "off" : String(bars)}
                    type="button"
                    className={`micro-btn ${recipe.outro_loop_a_bars === bars ? "active-pioneer-red" : ""}`}
                    disabled={busy}
                    data-testid={`recipe-outro-loop-${bars === null ? "off" : String(bars)}`}
                    onClick={() => {
                      patchRecipe({ outro_loop_a_bars: bars });
                    }}
                  >
                    {bars === null ? "Off" : `${String(bars)}B`}
                  </button>
                ))}
              </div>
            </div>

            <div className="recipe-field">
              <span className="micro-label">BPM GLIDE</span>
              <div className="pill-row">
                {BPM_GLIDE_OPTIONS.map((bars) => (
                  <button
                    key={bars}
                    type="button"
                    className={`micro-btn ${recipe.bpm_glide_bars === bars ? "active-cyan" : ""}`}
                    disabled={busy}
                    onClick={() => {
                      patchRecipe({ bpm_glide_bars: bars });
                    }}
                  >
                    {bars === 0 ? "Off" : `${String(bars)}B`}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Column 2: Dual-Mode Key Lock Comparison + EQ/Filter Sliders */}
        <div className="recipe-col">
          <div className="recipe-field">
            <span className="micro-label">DUAL-MODE KEY LOCK COMPARISON (DECK B)</span>
            <div className="keylock-compare-grid">
              <button
                type="button"
                className={`keylock-card ${recipe.key_lock_b ? "selected" : ""}`}
                disabled={busy}
                data-testid="recipe-keylock-on"
                onClick={() => {
                  patchRecipe({ key_lock_b: true });
                }}
              >
                <div className="keylock-card-head">
                  <span>Key Lock ON</span>
                  <span className="mono-chip">{String(compatOn.score_0_100)}</span>
                </div>
                <div className="keylock-card-sub">{compatOn.summary_badge}</div>
              </button>

              <button
                type="button"
                className={`keylock-card ${!recipe.key_lock_b ? "selected" : ""} ${
                  compatOff.in_dead_zone ? "dead-zone" : ""
                }`}
                disabled={busy}
                data-testid="recipe-keylock-off"
                onClick={() => {
                  patchRecipe({ key_lock_b: false });
                }}
              >
                <div className="keylock-card-head">
                  <span>Key Lock OFF</span>
                  <span className="mono-chip">{String(compatOff.score_0_100)}</span>
                </div>
                <div className="keylock-card-sub">{compatOff.summary_badge}</div>
              </button>
            </div>
          </div>

          <div className="recipe-sliders">
            <label className="recipe-slider-row">
              <span className="micro-label">MID SCOOP B</span>
              <input
                type="range"
                min={-26}
                max={0}
                step={1}
                value={recipe.eq_mid_scoop_b_db}
                disabled={busy}
                aria-label="Mid Scoop Deck B dB"
                data-testid="recipe-mid-scoop-slider"
                onChange={(e) => {
                  patchRecipe({ eq_mid_scoop_b_db: Number(e.target.value) });
                }}
              />
              <span className="mono-tiny">{recipe.eq_mid_scoop_b_db.toFixed(0)} dB</span>
            </label>

            <label className="recipe-slider-row">
              <span className="micro-label">FILTER A</span>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={recipe.filter_sweep_a}
                disabled={busy}
                aria-label="Filter Sweep Deck A"
                data-testid="recipe-filter-a-slider"
                onChange={(e) => {
                  patchRecipe({ filter_sweep_a: Number(e.target.value) });
                }}
              />
              <span className="mono-tiny">
                {recipe.filter_sweep_a >= 0
                  ? `+${recipe.filter_sweep_a.toFixed(2)}`
                  : recipe.filter_sweep_a.toFixed(2)}
              </span>
            </label>

            <label className="recipe-slider-row">
              <span className="micro-label">FILTER B</span>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={recipe.filter_sweep_b}
                disabled={busy}
                aria-label="Filter Sweep Deck B"
                data-testid="recipe-filter-b-slider"
                onChange={(e) => {
                  patchRecipe({ filter_sweep_b: Number(e.target.value) });
                }}
              />
              <span className="mono-tiny">
                {recipe.filter_sweep_b >= 0
                  ? `+${recipe.filter_sweep_b.toFixed(2)}`
                  : recipe.filter_sweep_b.toFixed(2)}
              </span>
            </label>
          </div>
        </div>

        {/* Column 3: Deterministic Lint Diagnostics + 1-Click Auto-Fix */}
        <div className="recipe-col recipe-lints-col">
          <span className="micro-label">
            TRANSITION LINTS ({String(session.diagnostics.length)})
          </span>
          {session.diagnostics.length === 0 ? (
            <div className="lint-clean-card" data-testid="recipe-lints-clean">
              <CheckCircle2 size={14} />
              <span>All acoustic &amp; harmonic transition checks pass cleanly.</span>
            </div>
          ) : (
            <div className="lint-diag-list" data-testid="recipe-lints-list">
              {session.diagnostics.map((diag) => (
                <div
                  key={`${diag.code}-${diag.message}`}
                  className={`lint-diag-card sev-${diag.severity}`}
                >
                  <div className="lint-diag-top">
                    <span className="lint-code-chip mono">
                      <AlertTriangle size={10} /> {diag.code.toUpperCase()}
                    </span>
                    {diag.auto_fix_recipe !== null && (
                      <button
                        type="button"
                        className="micro-btn active-cyan"
                        disabled={busy}
                        data-testid={`lint-autofix-${diag.code}`}
                        onClick={() => {
                          if (diag.auto_fix_recipe !== null) {
                            onUpdateRecipe(diag.auto_fix_recipe);
                          }
                        }}
                      >
                        <Wand2 size={10} />
                        <span>{diag.auto_fix_label ?? "Auto-Fix"}</span>
                      </button>
                    )}
                  </div>
                  <div className="lint-diag-msg">{diag.message}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
