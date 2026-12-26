import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AuditionSessionDto,
  AutomationCurveSegmentDto,
  BakeCuesPreviewDto,
  BakeCuesResultDto,
  ConfirmBakeCuesRequestDto,
  HardwareTargetProfileDto,
  TransitionPreviewDto,
  TransitionRecipeDto,
} from "../bindings";
import type { TelemetryFrame } from "../ipc/binary";
import type { OpenDjClient } from "../ipc/client";

export interface AuditionStateHandle {
  readonly session: AuditionSessionDto | null;
  readonly preview: TransitionPreviewDto | null;
  readonly busy: boolean;
  readonly showRecipePopover: boolean;
  readonly setShowRecipePopover: (open: boolean | ((prev: boolean) => boolean)) => void;
  readonly showBakeModal: boolean;
  readonly bakeProfile: HardwareTargetProfileDto;
  readonly bakePreview: BakeCuesPreviewDto | null;
  readonly bakeResult: BakeCuesResultDto | null;
  readonly bakeLoading: boolean;
  readonly bakeError: string | null;
  readonly startAuditionBlend: (
    trackAId: number,
    trackBId: number,
    preRollBars?: number,
  ) => Promise<void>;
  readonly adoptStagedAuditionSession: (staged: AuditionSessionDto) => Promise<void>;
  readonly togglePlayAudition: (telemetry: TelemetryFrame) => Promise<void>;
  readonly rewindAudition: (preRollBars?: number) => Promise<void>;
  readonly updateRecipe: (recipe: TransitionRecipeDto) => Promise<void>;
  readonly selectPreset: (preset: TransitionRecipeDto) => Promise<void>;
  readonly exitAudition: (restoreDecks: boolean) => Promise<void>;
  readonly openBakeModal: (profile?: HardwareTargetProfileDto) => Promise<void>;
  readonly adoptExternalBakePreview: (externalPreview: BakeCuesPreviewDto) => void;
  readonly changeBakeProfile: (profile: HardwareTargetProfileDto) => Promise<void>;
  readonly confirmBake: (req: ConfirmBakeCuesRequestDto) => Promise<void>;
  readonly closeBakeModal: () => void;
  readonly abortActiveAutomation: () => Promise<void>;
  readonly undoAutomation: () => Promise<void>;
}

interface UseAuditionStateOptions {
  readonly client: OpenDjClient;
  readonly reportError: (context: string, err: unknown) => void;
  readonly setNotice: (message: string) => void;
  readonly refreshTelemetryNow: () => Promise<void>;
  readonly syncTrackDetailEverywhere: (trackId: number) => Promise<void>;
  readonly onDecksSynchronized: (trackAId: number | null, trackBId: number | null) => Promise<void>;
}

function mapCurveStates(
  curves: readonly AutomationCurveSegmentDto[],
  fromStates: readonly AutomationCurveSegmentDto["visual_state"][],
  nextState: AutomationCurveSegmentDto["visual_state"],
): AutomationCurveSegmentDto[] {
  return curves.map((seg) =>
    fromStates.includes(seg.visual_state) ? { ...seg, visual_state: nextState } : seg,
  );
}

export function useAuditionState({
  client,
  reportError,
  setNotice,
  refreshTelemetryNow,
  syncTrackDetailEverywhere,
  onDecksSynchronized,
}: UseAuditionStateOptions): AuditionStateHandle {
  const [session, setSession] = useState<AuditionSessionDto | null>(null);
  const sessionRef = useRef<AuditionSessionDto | null>(null);
  sessionRef.current = session;

  const [preview, setPreview] = useState<TransitionPreviewDto | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [showRecipePopover, setShowRecipePopover] = useState<boolean>(false);

  const [showBakeModal, setShowBakeModal] = useState<boolean>(false);
  const [bakeProfile, setBakeProfile] = useState<HardwareTargetProfileDto>("cdj3000");
  const [bakePreview, setBakePreview] = useState<BakeCuesPreviewDto | null>(null);
  const [bakeResult, setBakeResult] = useState<BakeCuesResultDto | null>(null);
  const [bakeLoading, setBakeLoading] = useState<boolean>(false);
  const [bakeError, setBakeError] = useState<string | null>(null);

  // Subscribe to RT audition state events (manual slider Take Over, blend completion, abort, undo)
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;

    void client
      .onAuditionState((event) => {
        if (!active) return;
        switch (event.kind) {
          case "param_taken_over":
            setSession((prev) => {
              if (prev === null) return null;
              const patch = (
                list: readonly AutomationCurveSegmentDto[],
              ): AutomationCurveSegmentDto[] =>
                list.map((seg) =>
                  seg.deck === event.deck &&
                  seg.param === event.param &&
                  (seg.visual_state === "active" || seg.visual_state === "ghost_pending")
                    ? { ...seg, visual_state: "preempted_manual" as const }
                    : seg,
                );
              return {
                ...prev,
                curves_a: patch(prev.curves_a),
                curves_b: patch(prev.curves_b),
              };
            });
            setNotice(`Manual Take Over: Deck ${event.deck} ${event.param.replace("_", " ")}`);
            break;
          case "blend_completed":
            setSession((prev) => {
              if (prev === null || prev.session_id !== event.session_id) return prev;
              return {
                ...prev,
                status: "completed",
                curves_a: mapCurveStates(prev.curves_a, ["active", "ghost_pending"], "completed"),
                curves_b: mapCurveStates(prev.curves_b, ["active", "ghost_pending"], "completed"),
              };
            });
            void refreshTelemetryNow();
            break;
          case "automation_aborted":
            setSession((prev) => {
              if (prev === null) return null;
              return {
                ...prev,
                status: "aborted",
                curves_a: mapCurveStates(prev.curves_a, ["active", "ghost_pending"], "aborted"),
                curves_b: mapCurveStates(prev.curves_b, ["active", "ghost_pending"], "aborted"),
              };
            });
            void refreshTelemetryNow();
            break;
          case "automation_undone":
            setSession((prev) => {
              if (prev === null) return null;
              return {
                ...prev,
                status: "staged",
                automation_group_id: 0,
                curves_a: mapCurveStates(
                  prev.curves_a,
                  ["active", "completed", "aborted", "preempted_manual"],
                  "ghost_pending",
                ),
                curves_b: mapCurveStates(
                  prev.curves_b,
                  ["active", "completed", "aborted", "preempted_manual"],
                  "ghost_pending",
                ),
              };
            });
            setNotice(
              event.label !== null ? `Undid ${event.label}` : "Undid last automation action",
            );
            void refreshTelemetryNow();
            break;
          case "session_updated":
            setSession(event.session);
            setPreview((prev) =>
              prev !== null ? { ...prev, active_recipe: event.session.recipe } : prev,
            );
            void onDecksSynchronized(event.session.track_a_id, event.session.track_b_id);
            void refreshTelemetryNow();
            break;
        }
      })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {
        // Ignore event subscription errors in isolated environments.
      });

    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [client, onDecksSynchronized, refreshTelemetryNow, setNotice]);

  const startAuditionBlend = useCallback(
    async (trackAId: number, trackBId: number, preRollBars = 2): Promise<void> => {
      setBusy(true);
      try {
        const nextPreview = await client.computeTransitionPreview({
          track_a_id: trackAId,
          track_b_id: trackBId,
          target_bpm: null,
          style_profile_id: null,
          recipe_override: null,
        });
        const staged = await client.stageAuditionBlend({
          track_a_id: trackAId,
          track_b_id: trackBId,
          recipe: nextPreview.active_recipe,
          pre_roll_bars: preRollBars,
          style_profile_id: nextPreview.style_profile_id,
        });
        setPreview(nextPreview);
        setSession(staged);
        await onDecksSynchronized(trackAId, trackBId);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError("Audition Blend staging failed", err);
      } finally {
        setBusy(false);
      }
    },
    [client, onDecksSynchronized, refreshTelemetryNow, reportError],
  );

  const adoptStagedAuditionSession = useCallback(
    async (staged: AuditionSessionDto): Promise<void> => {
      setBusy(true);
      try {
        const nextPreview = await client.computeTransitionPreview({
          track_a_id: staged.track_a_id,
          track_b_id: staged.track_b_id,
          target_bpm: staged.recipe.target_bpm,
          style_profile_id: staged.style_profile_id,
          recipe_override: staged.recipe,
        });
        setPreview(nextPreview);
        setSession(staged);
        await onDecksSynchronized(staged.track_a_id, staged.track_b_id);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError("Audition Blend adoption failed", err);
      } finally {
        setBusy(false);
      }
    },
    [client, onDecksSynchronized, refreshTelemetryNow, reportError],
  );

  const togglePlayAudition = useCallback(
    async (telemetry: TelemetryFrame): Promise<void> => {
      const current = sessionRef.current;
      if (current === null) {
        return;
      }
      setBusy(true);
      try {
        if (current.status !== "playing") {
          const playing = await client.playAuditionBlend();
          setSession(playing);
        } else if (telemetry.deckA.playing || telemetry.deckB.playing) {
          if (telemetry.deckA.playing) {
            await client.deckPlayPause("A");
          }
          if (telemetry.deckB.playing) {
            await client.deckPlayPause("B");
          }
        } else {
          await client.deckPlayPause("A");
          if (telemetry.deckA.samplePos >= current.deck_a_mix_out_frame) {
            await client.deckPlayPause("B");
          }
        }
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError("Audition Play/Pause failed", err);
      } finally {
        setBusy(false);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const rewindAudition = useCallback(
    async (preRollBars?: number): Promise<void> => {
      if (sessionRef.current === null) {
        return;
      }
      setBusy(true);
      try {
        const replayed = await client.rewindAuditionBlend(preRollBars ?? null);
        setSession(replayed);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError("Audition Replay failed", err);
      } finally {
        setBusy(false);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const updateRecipe = useCallback(
    async (recipe: TransitionRecipeDto): Promise<void> => {
      if (sessionRef.current === null) {
        return;
      }
      setBusy(true);
      try {
        const updated = await client.updateAuditionRecipe(recipe);
        setSession(updated);
        setPreview((prev) => (prev !== null ? { ...prev, active_recipe: recipe } : prev));
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError("Recipe update failed", err);
      } finally {
        setBusy(false);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const selectPreset = useCallback(
    async (preset: TransitionRecipeDto): Promise<void> => {
      await updateRecipe(preset);
    },
    [updateRecipe],
  );

  const exitAudition = useCallback(
    async (restoreDecks: boolean): Promise<void> => {
      setBusy(true);
      try {
        await client.exitAuditionBlend(restoreDecks);
        setSession(null);
        setPreview(null);
        setShowRecipePopover(false);
        setShowBakeModal(false);
        setBakePreview(null);
        setBakeResult(null);
        await onDecksSynchronized(null, null);
        await refreshTelemetryNow();
        setNotice(
          restoreDecks
            ? "Exited Audition Blend and restored pre-audition decks"
            : "Exited Audition Blend",
        );
      } catch (err: unknown) {
        reportError("Exit Audition Blend failed", err);
      } finally {
        setBusy(false);
      }
    },
    [client, onDecksSynchronized, refreshTelemetryNow, reportError, setNotice],
  );

  const fetchBakePreview = useCallback(
    async (profile: HardwareTargetProfileDto): Promise<void> => {
      setBakeLoading(true);
      setBakeError(null);
      setBakeResult(null);
      try {
        const next = await client.previewBakeCues({
          target: { kind: "audition_current" },
          hardware_profile: profile,
        });
        setBakePreview(next);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setBakeError(msg);
      } finally {
        setBakeLoading(false);
      }
    },
    [client],
  );

  const openBakeModal = useCallback(
    async (profile: HardwareTargetProfileDto = "cdj3000"): Promise<void> => {
      if (sessionRef.current === null) {
        return;
      }
      setBakeProfile(profile);
      setShowBakeModal(true);
      await fetchBakePreview(profile);
    },
    [fetchBakePreview],
  );

  const adoptExternalBakePreview = useCallback((externalPreview: BakeCuesPreviewDto): void => {
    setBakeProfile(externalPreview.hardware_profile);
    setBakePreview(externalPreview);
    setBakeResult(null);
    setBakeError(null);
    setBakeLoading(false);
    setShowBakeModal(true);
  }, []);

  const changeBakeProfile = useCallback(
    async (profile: HardwareTargetProfileDto): Promise<void> => {
      setBakeProfile(profile);
      if (sessionRef.current === null) {
        return;
      }
      await fetchBakePreview(profile);
    },
    [fetchBakePreview],
  );

  const confirmBake = useCallback(
    async (req: ConfirmBakeCuesRequestDto): Promise<void> => {
      setBakeLoading(true);
      setBakeError(null);
      try {
        const res = await client.confirmBakeCues(req);
        setBakeResult(res);
        for (const tid of res.updated_track_ids) {
          await syncTrackDetailEverywhere(tid);
        }
        setNotice(
          `Baked ${String(res.cues_written)} cue(s) for CDJ (${String(res.cues_replaced)} replaced, ${String(res.cues_downgraded)} downgraded, ${String(res.cues_skipped)} skipped)`,
        );
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setBakeError(msg);
      } finally {
        setBakeLoading(false);
      }
    },
    [client, setNotice, syncTrackDetailEverywhere],
  );

  const closeBakeModal = useCallback((): void => {
    setShowBakeModal(false);
    setBakeError(null);
  }, []);

  const abortActiveAutomation = useCallback(async (): Promise<void> => {
    try {
      const cancelled = await client.abortAutomation(null);
      setSession((prev) =>
        prev !== null && prev.status === "playing"
          ? {
              ...prev,
              status: "aborted",
              curves_a: mapCurveStates(prev.curves_a, ["active", "ghost_pending"], "aborted"),
              curves_b: mapCurveStates(prev.curves_b, ["active", "ghost_pending"], "aborted"),
            }
          : prev,
      );
      if (cancelled > 0) {
        setNotice(`Aborted ${String(cancelled)} active automation action(s)`);
      }
      await refreshTelemetryNow();
    } catch (err: unknown) {
      reportError("Abort automation failed", err);
    }
  }, [client, refreshTelemetryNow, reportError, setNotice]);

  const undoAutomation = useCallback(async (): Promise<void> => {
    try {
      const res = await client.undoLastAutomation();
      if (res.undone) {
        setNotice(res.label !== null ? `Undid ${res.label}` : "Undid last automation");
        await refreshTelemetryNow();
      }
    } catch (err: unknown) {
      reportError("Undo automation failed", err);
    }
  }, [client, refreshTelemetryNow, reportError, setNotice]);

  return {
    session,
    preview,
    busy,
    showRecipePopover,
    setShowRecipePopover,
    showBakeModal,
    bakeProfile,
    bakePreview,
    bakeResult,
    bakeLoading,
    bakeError,
    startAuditionBlend,
    adoptStagedAuditionSession,
    togglePlayAudition,
    rewindAudition,
    updateRecipe,
    selectPreset,
    exitAudition,
    openBakeModal,
    adoptExternalBakePreview,
    changeBakeProfile,
    confirmBake,
    closeBakeModal,
    abortActiveAutomation,
    undoAutomation,
  };
}
