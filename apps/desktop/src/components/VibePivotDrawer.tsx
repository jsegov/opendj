import { Compass, Disc3, GitBranch, RefreshCw, Sparkles } from "lucide-react";
import { useState } from "react";
import type {
  BridgePathsDto,
  PivotLaneDto,
  PivotProposalsDto,
  SetSlotDto,
  TrackDto,
} from "../bindings";
import { getKeyAccentColor } from "../utils/music";

interface VibePivotDrawerProps {
  readonly anchorSlot: SetSlotDto | null;
  readonly deckATrack: TrackDto | null;
  readonly pivotData: PivotProposalsDto | null;
  readonly pivotLoading: boolean;
  readonly bridgeData: BridgePathsDto | null;
  readonly bridgeLoading: boolean;
  readonly onExploreFromAnchor: (
    trackId: number | null,
    trackUuid: string | null,
    bpm: number | null,
  ) => void;
  readonly onLoadDeckB: (trackId: number) => void;
  readonly onStageCandidateAudition: (anchorTrackId: number, candidateTrackId: number) => void;
  readonly onRerunBridgeWithHops: (maxHops: number) => void;
}

export function VibePivotDrawer({
  anchorSlot,
  deckATrack,
  pivotData,
  pivotLoading,
  bridgeData,
  bridgeLoading,
  onExploreFromAnchor,
  onLoadDeckB,
  onStageCandidateAudition,
  onRerunBridgeWithHops,
}: VibePivotDrawerProps) {
  const [activeLaneFilter, setActiveLaneFilter] = useState<PivotLaneDto | "all">("all");
  const [bridgeMaxHops, setBridgeMaxHops] = useState<number>(2);

  const effectiveAnchorId =
    anchorSlot?.track_id ?? deckATrack?.id ?? pivotData?.current_track_id ?? null;
  const effectiveAnchorUuid =
    anchorSlot?.track_uuid ?? deckATrack?.uuid ?? pivotData?.current_track_uuid ?? null;
  const effectiveAnchorLabel =
    anchorSlot !== null
      ? `Slot #${String(anchorSlot.slot_index + 1)}: ${anchorSlot.artist} — ${anchorSlot.title}`
      : deckATrack !== null
        ? `Deck A: ${deckATrack.artist} — ${deckATrack.title}`
        : "Select a slot or load Deck A";
  const effectiveAnchorBpm = anchorSlot?.target_bpm ?? deckATrack?.bpm ?? null;

  const visibleLanes =
    pivotData !== null
      ? activeLaneFilter === "all"
        ? pivotData.lanes
        : pivotData.lanes.filter((l) => l.lane === activeLaneFilter)
      : [];

  return (
    <div className="drawer-body" data-testid="vibe-pivot-drawer">
      {/* Anchor Control Bar */}
      <div className="pivot-anchor-bar">
        <div className="pivot-anchor-info">
          <span className="section-tag">5-LANE NEXT-TRACK EXPLORER</span>
          <div className="pivot-anchor-title" title={effectiveAnchorLabel}>
            {effectiveAnchorLabel}
          </div>
          {pivotData !== null && (
            <div className="mono-tiny">
              {pivotData.active_bpm.toFixed(1)} BPM · {pivotData.effective_camelot} ·{" "}
              {String(Math.max(1, Math.round(pivotData.elapsed_us / 1000)))} ms
            </div>
          )}
        </div>
        <button
          type="button"
          className="btn-primary btn-xs"
          disabled={pivotLoading || (effectiveAnchorId === null && effectiveAnchorUuid === null)}
          data-testid="explore-vibe-pivot-btn"
          onClick={() => {
            onExploreFromAnchor(effectiveAnchorId, effectiveAnchorUuid, effectiveAnchorBpm);
          }}
        >
          <RefreshCw size={11} />
          <span>{pivotLoading ? "Scoring…" : "Explore 5 Lanes"}</span>
        </button>
      </div>

      {/* Lane Filter Pills */}
      {pivotData !== null && (
        <div className="pivot-lane-filter-row">
          <button
            type="button"
            className={`micro-btn ${activeLaneFilter === "all" ? "active-cyan" : ""}`}
            data-testid="pivot-filter-all"
            onClick={() => {
              setActiveLaneFilter("all");
            }}
          >
            All 5 Lanes
          </button>
          {pivotData.lanes.map((lane) => (
            <button
              key={lane.lane}
              type="button"
              className={`micro-btn ${activeLaneFilter === lane.lane ? "active-cyan" : ""}`}
              data-testid={`pivot-filter-${lane.lane}`}
              onClick={() => {
                setActiveLaneFilter(lane.lane);
              }}
            >
              {lane.label.split(" ")[0]}
            </button>
          ))}
        </div>
      )}

      {/* 1..=3 Hop Bridge Pathfinder Results */}
      {(bridgeLoading || bridgeData !== null) && (
        <div className="bridge-section" data-testid="bridge-results-section">
          <div className="bridge-header">
            <div className="bridge-title-row">
              <GitBranch size={13} className="brand-icon" />
              <span className="section-tag">1..=3 HOP BRIDGE PATHFINDER</span>
            </div>
            <div className="bridge-hop-controls">
              {[1, 2, 3].map((hops) => (
                <button
                  key={hops}
                  type="button"
                  className={`micro-btn ${bridgeMaxHops === hops ? "active-cyan" : ""}`}
                  disabled={bridgeLoading}
                  data-testid={`bridge-hops-${String(hops)}`}
                  onClick={() => {
                    setBridgeMaxHops(hops);
                    onRerunBridgeWithHops(hops);
                  }}
                >
                  ≤{String(hops)}H
                </button>
              ))}
            </div>
          </div>

          {bridgeLoading && (
            <div className="inspector-empty-small">
              Running A* + Yen&apos;s k-shortest bridge search…
            </div>
          )}

          {!bridgeLoading &&
            bridgeData !== null &&
            (bridgeData.no_feasible_reason !== null ? (
              <div className="banner banner-warning">{bridgeData.no_feasible_reason}</div>
            ) : (
              <div className="bridge-path-list">
                {bridgeData.paths.map((path, pathIdx) => (
                  <div
                    key={`${path.summary}-${String(pathIdx)}`}
                    className="bridge-path-card"
                    data-testid={`bridge-path-${String(pathIdx)}`}
                  >
                    <div className="bridge-path-head">
                      <span className="bridge-path-summary">{path.summary}</span>
                      <span className="mono-chip">
                        {String(Math.round(path.mean_compat_score * 100))}% fit
                      </span>
                    </div>
                    <div className="bridge-hop-list">
                      {path.hops.map((hop, hopIdx) => (
                        <div key={`${hop.track_uuid}-${String(hopIdx)}`} className="bridge-hop-row">
                          <span className="mono-tiny">Hop {String(hopIdx + 1)}</span>
                          <div className="bridge-hop-main">
                            <div className="bridge-hop-title">
                              {hop.artist} — {hop.title}
                            </div>
                            <div className="mono-tiny">
                              {hop.bpm.toFixed(1)} BPM · {hop.key_camelot ?? "--"} ·{" "}
                              {String(Math.round(hop.edge_compat_score * 100))}% compat
                              {hop.edge_semantic_similarity !== null
                                ? ` · ${String(Math.round(hop.edge_semantic_similarity * 100))}% CLAP`
                                : ""}
                            </div>
                          </div>
                          {hop.track_id !== null && (
                            <button
                              type="button"
                              className="micro-btn"
                              onClick={() => {
                                if (hop.track_id !== null) {
                                  onLoadDeckB(hop.track_id);
                                }
                              }}
                            >
                              Deck B
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ))}
        </div>
      )}

      {/* 5-Lane Candidate Cards */}
      {pivotData === null && !pivotLoading && (
        <div className="inspector-empty-small">
          <Compass size={20} className="brand-icon" />
          <div>
            Click <strong>Explore 5 Lanes</strong> or pick a slot&apos;s compass button to inspect
            Maintain, Soulful/Deep, Techno/Peak, Energy Lift, and Breather candidates.
          </div>
        </div>
      )}

      <div className="pivot-lanes-stack">
        {visibleLanes.map((lane) => (
          <section
            key={lane.lane}
            className="pivot-lane-block"
            data-testid={`pivot-lane-${lane.lane}`}
          >
            <div className="pivot-lane-head">
              <span className="pivot-lane-title">{lane.label}</span>
              <span className="mono-tiny">{String(lane.candidates.length)} picks</span>
            </div>
            <div className="pivot-candidate-list">
              {lane.candidates.map((cand, idx) => {
                const keyColor = getKeyAccentColor(cand.key_camelot);
                const anchorForAudition = pivotData?.current_track_id ?? effectiveAnchorId;
                return (
                  <div
                    key={`${lane.lane}-${cand.track_uuid}`}
                    className="pivot-candidate-card"
                    data-testid={`pivot-cand-${lane.lane}-${String(idx)}`}
                  >
                    <div className="pivot-cand-top">
                      <div className="pivot-cand-meta">
                        <div className="pivot-cand-title" title={cand.title}>
                          {cand.title}
                        </div>
                        <div className="pivot-cand-artist" title={cand.artist}>
                          {cand.artist}
                        </div>
                      </div>
                      <div className="pivot-cand-scores mono-tiny">
                        <span className="score-total">
                          {String(Math.round(cand.total_score * 100))}%
                        </span>
                        {cand.outro_intro_similarity !== null && (
                          <span className="clap-sim-pill">
                            {String(Math.round(cand.outro_intro_similarity * 100))}% CLAP
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="pivot-cand-dual-row mono-tiny">
                      <span style={{ color: keyColor }}>{cand.key_camelot ?? "--"}</span>
                      <span>·</span>
                      <span>{cand.bpm.toFixed(1)} BPM</span>
                      <span>·</span>
                      <span>E{String(cand.energy_overall)}</span>
                    </div>

                    <div className="pivot-compat-badges mono-tiny">
                      <span
                        className={`compat-mode-chip ${cand.recommended_key_lock ? "rec-mode" : ""}`}
                      >
                        {cand.compat_key_lock_on.summary_badge}
                      </span>
                      {cand.compat_key_lock_off !== null && (
                        <span
                          className={`compat-mode-chip ${!cand.recommended_key_lock ? "rec-mode" : ""}`}
                        >
                          {cand.compat_key_lock_off.summary_badge}
                        </span>
                      )}
                    </div>

                    {cand.reason_tags.length > 0 && (
                      <div className="pivot-reason-tags">
                        {cand.reason_tags.map((tag) => (
                          <span key={tag} className="reason-chip">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="pivot-cand-actions">
                      <button
                        type="button"
                        className="micro-btn"
                        disabled={cand.track_id === null}
                        data-testid={`pivot-load-b-${lane.lane}-${String(idx)}`}
                        onClick={() => {
                          if (cand.track_id !== null) {
                            onLoadDeckB(cand.track_id);
                          }
                        }}
                      >
                        <Disc3 size={10} />
                        <span>Load Deck B</span>
                      </button>
                      <button
                        type="button"
                        className="micro-btn active-cyan"
                        disabled={cand.track_id === null || anchorForAudition === null}
                        data-testid={`pivot-audition-${lane.lane}-${String(idx)}`}
                        onClick={() => {
                          if (cand.track_id !== null && anchorForAudition !== null) {
                            onStageCandidateAudition(anchorForAudition, cand.track_id);
                          }
                        }}
                      >
                        <Sparkles size={10} />
                        <span>Stage Audition</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
