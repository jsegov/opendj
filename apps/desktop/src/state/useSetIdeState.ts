import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AiFeedbackTagDto,
  AiProviderKindDto,
  AiSettingsStatusDto,
  AiTraceDetailDto,
  AiTraceSourceDto,
  AiTraceSummaryDto,
  AuditionSessionDto,
  BridgePathsDto,
  ClarifyingQuestionBatchDto,
  CreateSetPlanRequest,
  EmbeddingProgressEventDto,
  EmbeddingStatusDto,
  ExportTraceEvalCaseResultDto,
  PendingSetProposalDto,
  PivotProposalsDto,
  SetIdeAgentEventDto,
  SetLengthTargetDto,
  SetPlanDetailDto,
  SetPlanSummaryDto,
  StyleProfileSummaryDto,
  UpdateAiSettingsRequest,
} from "../bindings";
import type { OpenDjClient } from "../ipc/client";
import type { SetIdeDrawerTab, WorkspaceMode } from "../utils/setIde";

interface UseSetIdeStateOptions {
  readonly client: OpenDjClient;
  readonly reportError: (context: string, err: unknown) => void;
  readonly setNotice: (message: string) => void;
  readonly onAuditionStaged: (session: AuditionSessionDto) => Promise<void>;
}

export interface SetIdeStateHandle {
  readonly workspaceMode: WorkspaceMode;
  readonly setWorkspaceMode: (mode: WorkspaceMode) => void;
  readonly drawerTab: SetIdeDrawerTab;
  readonly setDrawerTab: (tab: SetIdeDrawerTab) => void;
  readonly showAiSettings: boolean;
  readonly setShowAiSettings: (open: boolean) => void;

  readonly styleProfiles: readonly StyleProfileSummaryDto[];
  readonly plans: readonly SetPlanSummaryDto[];
  readonly activePlan: SetPlanDetailDto | null;
  readonly selectedSlotIndex: number | null;
  readonly setSelectedSlotIndex: (index: number | null) => void;
  readonly selectedTransitionIndex: number | null;
  readonly setSelectedTransitionIndex: (index: number | null) => void;
  readonly loadingPlan: boolean;
  readonly solving: boolean;
  readonly busyPlanOp: boolean;

  readonly agentRunning: boolean;
  readonly activeTurnId: string | null;
  readonly agentEvents: readonly SetIdeAgentEventDto[];
  readonly clarifyingBatch: ClarifyingQuestionBatchDto | null;
  readonly pendingProposal: PendingSetProposalDto | null;
  readonly lastAssistantText: string | null;
  readonly applyingProposal: boolean;

  readonly pivotData: PivotProposalsDto | null;
  readonly pivotLoading: boolean;
  readonly bridgeData: BridgePathsDto | null;
  readonly bridgeLoading: boolean;

  readonly traces: readonly AiTraceSummaryDto[];
  readonly traceSourceFilter: AiTraceSourceDto | null;
  readonly setTraceSourceFilter: (source: AiTraceSourceDto | null) => void;
  readonly selectedTraceId: string | null;
  readonly selectedTraceDetail: AiTraceDetailDto | null;
  readonly tracesLoading: boolean;
  readonly traceDetailLoading: boolean;
  readonly submittingFeedback: boolean;
  readonly exportedEval: ExportTraceEvalCaseResultDto | null;

  readonly aiSettings: AiSettingsStatusDto | null;
  readonly savingSettings: boolean;
  readonly embeddingStatus: EmbeddingStatusDto | null;
  readonly embeddingProgress: EmbeddingProgressEventDto | null;

  readonly createPlan: (req: CreateSetPlanRequest) => Promise<SetPlanDetailDto | null>;
  readonly selectPlan: (planId: string) => Promise<void>;
  readonly deletePlan: (planId: string) => Promise<void>;
  readonly solveArc: (styleProfileId: string, lengthTarget: SetLengthTargetDto) => Promise<void>;
  readonly toggleSlotPin: (slotIndex: number, pinned: boolean) => Promise<void>;
  readonly revertRevision: (targetRevision: number) => Promise<void>;

  readonly runAgentTurn: (prompt: string) => Promise<void>;
  readonly cancelAgentTurn: () => Promise<void>;
  readonly submitClarifyingAnswers: (answersSummary: string) => Promise<void>;
  readonly applyProposal: (selectedOpIndices: number[] | null) => Promise<void>;
  readonly discardProposal: () => void;

  readonly exploreVibePivot: (
    trackId: number | null,
    trackUuid: string | null,
    activeBpm?: number | null,
  ) => Promise<void>;
  readonly findBridges: (
    fromTrackId: number | null,
    fromTrackUuid: string | null,
    toTrackId: number | null,
    toTrackUuid: string | null,
    maxHops?: number,
  ) => Promise<void>;
  readonly stageTransitionAudition: (fromSlot: number) => Promise<void>;

  readonly refreshTraces: () => Promise<void>;
  readonly selectTrace: (traceId: string) => Promise<void>;
  readonly submitFeedback: (
    traceId: string,
    rating: number,
    tags: AiFeedbackTagDto[],
    note: string,
  ) => Promise<void>;
  readonly exportEvalCase: (traceId: string) => Promise<void>;
  readonly clearExportedEval: () => void;

  readonly saveAiSettings: (req: UpdateAiSettingsRequest) => Promise<void>;
  readonly removeAiApiKey: (provider: AiProviderKindDto) => Promise<void>;
  readonly startEmbeddingBackfill: (priorityPlaylistId: number | null) => Promise<void>;
}

export function useSetIdeState({
  client,
  reportError,
  setNotice,
  onAuditionStaged,
}: UseSetIdeStateOptions): SetIdeStateHandle {
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>("studio");
  const [drawerTab, setDrawerTab] = useState<SetIdeDrawerTab>("agent");
  const [showAiSettings, setShowAiSettings] = useState<boolean>(false);

  const [styleProfiles, setStyleProfiles] = useState<readonly StyleProfileSummaryDto[]>([]);
  const [plans, setPlans] = useState<readonly SetPlanSummaryDto[]>([]);
  const [activePlan, setActivePlan] = useState<SetPlanDetailDto | null>(null);
  const activePlanRef = useRef<SetPlanDetailDto | null>(null);
  activePlanRef.current = activePlan;

  const [selectedSlotIndex, setSelectedSlotIndex] = useState<number | null>(null);
  const [selectedTransitionIndex, setSelectedTransitionIndex] = useState<number | null>(null);
  const [loadingPlan, setLoadingPlan] = useState<boolean>(false);
  const [solving, setSolving] = useState<boolean>(false);
  const [busyPlanOp, setBusyPlanOp] = useState<boolean>(false);

  const [agentRunning, setAgentRunning] = useState<boolean>(false);
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [agentEvents, setAgentEvents] = useState<readonly SetIdeAgentEventDto[]>([]);
  const [clarifyingBatch, setClarifyingBatch] = useState<ClarifyingQuestionBatchDto | null>(null);
  const [pendingProposal, setPendingProposal] = useState<PendingSetProposalDto | null>(null);
  const [lastAssistantText, setLastAssistantText] = useState<string | null>(null);
  const [applyingProposal, setApplyingProposal] = useState<boolean>(false);

  const [pivotData, setPivotData] = useState<PivotProposalsDto | null>(null);
  const [pivotLoading, setPivotLoading] = useState<boolean>(false);
  const [bridgeData, setBridgeData] = useState<BridgePathsDto | null>(null);
  const [bridgeLoading, setBridgeLoading] = useState<boolean>(false);

  const [traces, setTraces] = useState<readonly AiTraceSummaryDto[]>([]);
  const [traceSourceFilter, setTraceSourceFilter] = useState<AiTraceSourceDto | null>(null);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [selectedTraceDetail, setSelectedTraceDetail] = useState<AiTraceDetailDto | null>(null);
  const [tracesLoading, setTracesLoading] = useState<boolean>(false);
  const [traceDetailLoading, setTraceDetailLoading] = useState<boolean>(false);
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false);
  const [exportedEval, setExportedEval] = useState<ExportTraceEvalCaseResultDto | null>(null);

  const [aiSettings, setAiSettings] = useState<AiSettingsStatusDto | null>(null);
  const [savingSettings, setSavingSettings] = useState<boolean>(false);
  const [embeddingStatus, setEmbeddingStatus] = useState<EmbeddingStatusDto | null>(null);
  const [embeddingProgress, setEmbeddingProgress] = useState<EmbeddingProgressEventDto | null>(
    null,
  );

  const refreshPlanList = useCallback(async (): Promise<SetPlanSummaryDto[]> => {
    const list = await client.listSetPlans();
    setPlans(list);
    return list;
  }, [client]);

  const selectTrace = useCallback(
    async (traceId: string): Promise<void> => {
      setSelectedTraceId(traceId);
      setExportedEval(null);
      setTraceDetailLoading(true);
      try {
        const detail = await client.getAiTraceDetail(traceId);
        setSelectedTraceDetail(detail);
      } catch (err: unknown) {
        reportError("Failed to load AI trace detail", err);
      } finally {
        setTraceDetailLoading(false);
      }
    },
    [client, reportError],
  );

  const refreshTraces = useCallback(async (): Promise<void> => {
    setTracesLoading(true);
    try {
      const list = await client.listAiTraces({
        source: traceSourceFilter,
        plan_id: null,
        provider: null,
        status: null,
        limit: 50,
        offset: 0,
      });
      setTraces(list);
      if (list.length > 0) {
        const first = list[0];
        if (first !== undefined && !list.some((item) => item.trace_id === selectedTraceId)) {
          await selectTrace(first.trace_id);
        }
      } else {
        setSelectedTraceId(null);
        setSelectedTraceDetail(null);
      }
    } catch (err: unknown) {
      reportError("Failed to list AI traces", err);
    } finally {
      setTracesLoading(false);
    }
  }, [client, reportError, selectTrace, selectedTraceId, traceSourceFilter]);

  // Bootstrap Phase-2 profiles, plans, settings, CLAP status, and traces once on mount
  useEffect(() => {
    const controller = new AbortController();
    const isAlive = (): boolean => !controller.signal.aborted;
    const bootstrap = async (): Promise<void> => {
      try {
        const [profiles, planSummaries, settings, embStatus, initialTraces] = await Promise.all([
          client.listStyleProfiles(),
          client.listSetPlans(),
          client.getAiSettings(),
          client.getEmbeddingStatus(),
          client.listAiTraces({
            source: null,
            plan_id: null,
            provider: null,
            status: null,
            limit: 50,
            offset: 0,
          }),
        ]);
        if (!isAlive()) return;
        setStyleProfiles(profiles);
        setPlans(planSummaries);
        setAiSettings(settings);
        setEmbeddingStatus(embStatus);
        setTraces(initialTraces);

        const firstPlan = planSummaries[0];
        if (firstPlan !== undefined) {
          const detail = await client.getSetPlanDetail(firstPlan.id);
          if (isAlive()) {
            setActivePlan(detail);
            if (detail.slots.length > 0) {
              setSelectedSlotIndex(0);
            }
          }
        }

        const firstTrace = initialTraces[0];
        if (firstTrace !== undefined) {
          const traceDetail = await client.getAiTraceDetail(firstTrace.trace_id);
          if (isAlive()) {
            setSelectedTraceId(firstTrace.trace_id);
            setSelectedTraceDetail(traceDetail);
          }
        }
      } catch (err: unknown) {
        if (isAlive()) {
          reportError("Set IDE bootstrap failed", err);
        }
      }
    };
    void bootstrap();
    return () => {
      controller.abort();
    };
  }, [client, reportError]);

  // Subscribe to Set IDE streaming agent events
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;
    void client
      .onSetIdeAgentEvent((event) => {
        if (!active) return;
        setAgentEvents((prev) => [...prev.slice(-60), event]);
        if (event.kind === "clarifying_questions") {
          setClarifyingBatch(event.batch);
        } else if (event.kind === "proposal_ready") {
          setPendingProposal(event.proposal);
        } else if (event.kind === "turn_completed") {
          setLastAssistantText(event.final_text);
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
        // Ignore in isolated environments
      });
    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [client]);

  // Subscribe to Stage-2 CLAP embedding progress events
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;
    void client
      .onEmbeddingProgress((event) => {
        if (!active) return;
        setEmbeddingProgress(event);
        setEmbeddingStatus((prev) => ({
          model_id: event.model_id,
          models_installed:
            event.status !== "models_not_installed" && (prev?.models_installed ?? true),
          embedded_tracks: event.embedded_tracks,
          total_tracks: event.total_tracks,
          running: event.status === "running",
          priority_playlist_id: event.priority_playlist_id,
          last_error: event.status === "failed" ? event.message : null,
        }));
      })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {
        // Ignore in isolated environments
      });
    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [client]);

  // Reload traces when traceSourceFilter changes (refreshTraces closes over traceSourceFilter)
  useEffect(() => {
    if (drawerTab === "traces") {
      void refreshTraces();
    }
  }, [drawerTab, refreshTraces]);

  const selectPlan = useCallback(
    async (planId: string): Promise<void> => {
      setLoadingPlan(true);
      try {
        const detail = await client.getSetPlanDetail(planId);
        setActivePlan(detail);
        setPendingProposal(null);
        setClarifyingBatch(null);
        setSelectedSlotIndex(detail.slots.length > 0 ? 0 : null);
        setSelectedTransitionIndex(null);
      } catch (err: unknown) {
        reportError("Failed to open set plan", err);
      } finally {
        setLoadingPlan(false);
      }
    },
    [client, reportError],
  );

  const createPlan = useCallback(
    async (req: CreateSetPlanRequest): Promise<SetPlanDetailDto | null> => {
      setBusyPlanOp(true);
      try {
        const created = await client.createSetPlan(req);
        await refreshPlanList();
        setActivePlan(created);
        setPendingProposal(null);
        setClarifyingBatch(null);
        setSelectedSlotIndex(created.slots.length > 0 ? 0 : null);
        setNotice(`Created set plan "${created.title}"`);
        return created;
      } catch (err: unknown) {
        reportError("Failed to create set plan", err);
        return null;
      } finally {
        setBusyPlanOp(false);
      }
    },
    [client, refreshPlanList, reportError, setNotice],
  );

  const deletePlan = useCallback(
    async (planId: string): Promise<void> => {
      setBusyPlanOp(true);
      try {
        await client.deleteSetPlan(planId);
        const remaining = await refreshPlanList();
        if (activePlanRef.current?.id === planId) {
          const next = remaining[0];
          if (next !== undefined) {
            await selectPlan(next.id);
          } else {
            setActivePlan(null);
            setSelectedSlotIndex(null);
          }
        }
        setNotice("Deleted set plan");
      } catch (err: unknown) {
        reportError("Failed to delete set plan", err);
      } finally {
        setBusyPlanOp(false);
      }
    },
    [client, refreshPlanList, reportError, selectPlan, setNotice],
  );

  const solveArc = useCallback(
    async (styleProfileId: string, lengthTarget: SetLengthTargetDto): Promise<void> => {
      const current = activePlanRef.current;
      if (current === null) {
        return;
      }
      setSolving(true);
      try {
        const solved = await client.solveSetArcPlan({
          plan_id: current.id,
          style_profile_id: styleProfileId,
          length_target: lengthTarget,
          acts: null,
          seed_track_uuids: null,
          pinned_slots: null,
          artist_cooldown_slots: null,
          allow_key_lock_off: null,
          max_bpm_drift_pct: null,
        });
        setActivePlan(solved);
        setPendingProposal(null);
        if (solved.slots.length > 0 && selectedSlotIndex === null) {
          setSelectedSlotIndex(0);
        }
        await refreshPlanList();
        setNotice(
          `Solved ${String(solved.slots.length)} slots (${String(solved.lint_errors)} blocking lints)`,
        );
      } catch (err: unknown) {
        reportError("Set arc solve failed", err);
      } finally {
        setSolving(false);
      }
    },
    [client, refreshPlanList, reportError, selectedSlotIndex, setNotice],
  );

  const toggleSlotPin = useCallback(
    async (slotIndex: number, pinned: boolean): Promise<void> => {
      const current = activePlanRef.current;
      if (current === null) return;
      setBusyPlanOp(true);
      try {
        const updated = await client.toggleSetSlotPin({
          plan_id: current.id,
          slot_index: slotIndex,
          pinned,
        });
        setActivePlan(updated);
        await refreshPlanList();
        setNotice(`${pinned ? "Pinned" : "Unpinned"} Slot #${String(slotIndex + 1)}`);
      } catch (err: unknown) {
        reportError("Toggle slot pin failed", err);
      } finally {
        setBusyPlanOp(false);
      }
    },
    [client, refreshPlanList, reportError, setNotice],
  );

  const revertRevision = useCallback(
    async (targetRevision: number): Promise<void> => {
      const current = activePlanRef.current;
      if (current === null) return;
      setBusyPlanOp(true);
      try {
        const reverted = await client.revertSetPlanRevision({
          plan_id: current.id,
          target_revision: targetRevision,
        });
        setActivePlan(reverted);
        setPendingProposal(null);
        await refreshPlanList();
        setNotice(`Reverted plan to Rev #${String(targetRevision)}`);
      } catch (err: unknown) {
        reportError("Revert revision failed", err);
      } finally {
        setBusyPlanOp(false);
      }
    },
    [client, refreshPlanList, reportError, setNotice],
  );

  const runAgentTurn = useCallback(
    async (prompt: string): Promise<void> => {
      const trimmed = prompt.trim();
      if (trimmed.length === 0) return;
      const current = activePlanRef.current;
      const turnId = `turn-${String(Date.now())}`;
      setAgentRunning(true);
      setActiveTurnId(turnId);
      setAgentEvents([]);
      setClarifyingBatch(null);
      setPendingProposal(null);
      setLastAssistantText(null);
      setDrawerTab("agent");

      try {
        const result = await client.runSetIdeTurn({
          plan_id: current?.id ?? null,
          turn_id: turnId,
          prompt: trimmed,
          style_profile_id: current?.style_profile_id ?? null,
          max_turns: null,
        });
        setLastAssistantText(result.assistant_text);
        if (result.clarifying_questions !== null) {
          setClarifyingBatch(result.clarifying_questions);
        }
        if (result.proposal !== null) {
          setPendingProposal(result.proposal);
        }
        if (result.plan !== null) {
          setActivePlan(result.plan);
        }
        await refreshPlanList();
        // Refresh traces so the newly persisted Rig trace is immediately selectable
        const traceList = await client.listAiTraces({
          source: traceSourceFilter,
          plan_id: null,
          provider: null,
          status: null,
          limit: 50,
          offset: 0,
        });
        setTraces(traceList);
        if (result.trace_id.length > 0) {
          const detail = await client.getAiTraceDetail(result.trace_id);
          setSelectedTraceId(result.trace_id);
          setSelectedTraceDetail(detail);
        }
      } catch (err: unknown) {
        reportError("Agent turn failed", err);
      } finally {
        setAgentRunning(false);
        setActiveTurnId(null);
      }
    },
    [client, refreshPlanList, reportError, traceSourceFilter],
  );

  const cancelAgentTurn = useCallback(async (): Promise<void> => {
    try {
      await client.cancelSetIdeTurn({ turn_id: activeTurnId });
      setNotice("Requested cancellation of active Set IDE turn");
    } catch (err: unknown) {
      reportError("Cancel agent turn failed", err);
    }
  }, [activeTurnId, client, reportError, setNotice]);

  const submitClarifyingAnswers = useCallback(
    async (answersSummary: string): Promise<void> => {
      setClarifyingBatch(null);
      await runAgentTurn(answersSummary);
    },
    [runAgentTurn],
  );

  const applyProposal = useCallback(
    async (selectedOpIndices: number[] | null): Promise<void> => {
      const current = activePlanRef.current;
      if (current === null || pendingProposal === null) return;
      setApplyingProposal(true);
      try {
        const updated = await client.applySetProposal({
          plan_id: current.id,
          proposal_id: pendingProposal.proposal_id,
          selected_op_indices: selectedOpIndices,
        });
        setActivePlan(updated);
        setPendingProposal(null);
        await refreshPlanList();
        setNotice(
          selectedOpIndices === null
            ? `Accepted proposal (Rev #${String(updated.active_revision)})`
            : `Cherry-picked ${String(selectedOpIndices.length)} op(s) (Rev #${String(updated.active_revision)})`,
        );
      } catch (err: unknown) {
        reportError("Apply proposal failed", err);
      } finally {
        setApplyingProposal(false);
      }
    },
    [client, pendingProposal, refreshPlanList, reportError, setNotice],
  );

  const discardProposal = useCallback((): void => {
    setPendingProposal(null);
    setNotice("Discarded pending agent proposal");
  }, [setNotice]);

  const exploreVibePivot = useCallback(
    async (
      trackId: number | null,
      trackUuid: string | null,
      activeBpm: number | null = null,
    ): Promise<void> => {
      setPivotLoading(true);
      setDrawerTab("pivot");
      try {
        const current = activePlanRef.current;
        const played = current !== null ? current.slots.map((s) => s.track_uuid) : null;
        const result = await client.proposeVibePivot({
          track_id: trackId,
          track_uuid: trackUuid,
          active_bpm: activeBpm,
          current_key_lock: true,
          style_profile_id: current?.style_profile_id ?? null,
          played_track_uuids: played,
          top_n_per_lane: 4,
          allow_key_lock_off: current?.allow_key_lock_off ?? true,
        });
        setPivotData(result);
      } catch (err: unknown) {
        reportError("Vibe-Pivot exploration failed", err);
      } finally {
        setPivotLoading(false);
      }
    },
    [client, reportError],
  );

  const findBridges = useCallback(
    async (
      fromTrackId: number | null,
      fromTrackUuid: string | null,
      toTrackId: number | null,
      toTrackUuid: string | null,
      maxHops = 2,
    ): Promise<void> => {
      setBridgeLoading(true);
      setDrawerTab("pivot");
      try {
        const current = activePlanRef.current;
        const result = await client.findSetBridges({
          from_track_id: fromTrackId,
          from_track_uuid: fromTrackUuid,
          to_track_id: toTrackId,
          to_track_uuid: toTrackUuid,
          from_bpm: null,
          to_bpm: null,
          max_hops: maxHops,
          k: 3,
          style_profile_id: current?.style_profile_id ?? null,
          excluded_track_uuids: null,
          allow_key_lock_off: current?.allow_key_lock_off ?? true,
        });
        setBridgeData(result);
      } catch (err: unknown) {
        reportError("Bridge pathfinder failed", err);
      } finally {
        setBridgeLoading(false);
      }
    },
    [client, reportError],
  );

  const stageTransitionAudition = useCallback(
    async (fromSlot: number): Promise<void> => {
      const current = activePlanRef.current;
      if (current === null) return;
      setBusyPlanOp(true);
      try {
        const session = await client.stageSetTransitionAudition({
          plan_id: current.id,
          from_slot: fromSlot,
          pre_roll_bars: 4,
        });
        await onAuditionStaged(session);
        setWorkspaceMode("studio");
        setNotice(
          `Staged Transition #${String(fromSlot + 1)}→#${String(fromSlot + 2)} in Studio Audition Blend`,
        );
      } catch (err: unknown) {
        reportError("Stage transition audition failed", err);
      } finally {
        setBusyPlanOp(false);
      }
    },
    [client, onAuditionStaged, reportError, setNotice],
  );

  const submitFeedback = useCallback(
    async (
      traceId: string,
      rating: number,
      tags: AiFeedbackTagDto[],
      note: string,
    ): Promise<void> => {
      setSubmittingFeedback(true);
      try {
        await client.submitTraceFeedback({ trace_id: traceId, rating, tags, note });
        const [updatedDetail, updatedList] = await Promise.all([
          client.getAiTraceDetail(traceId),
          client.listAiTraces({
            source: traceSourceFilter,
            plan_id: null,
            provider: null,
            status: null,
            limit: 50,
            offset: 0,
          }),
        ]);
        setSelectedTraceDetail(updatedDetail);
        setTraces(updatedList);
        setNotice(`Saved ${rating > 0 ? "👍" : "👎"} triage feedback on trace`);
      } catch (err: unknown) {
        reportError("Submit trace feedback failed", err);
      } finally {
        setSubmittingFeedback(false);
      }
    },
    [client, reportError, setNotice, traceSourceFilter],
  );

  const exportEvalCase = useCallback(
    async (traceId: string): Promise<void> => {
      try {
        const exported = await client.exportTraceEvalCase({
          trace_id: traceId,
          save_to_path: null,
        });
        setExportedEval(exported);
        setNotice("Exported redacted JSONL eval case");
      } catch (err: unknown) {
        reportError("Export eval case failed", err);
      }
    },
    [client, reportError, setNotice],
  );

  const clearExportedEval = useCallback((): void => {
    setExportedEval(null);
  }, []);

  const saveAiSettings = useCallback(
    async (req: UpdateAiSettingsRequest): Promise<void> => {
      setSavingSettings(true);
      try {
        const updated = await client.updateAiSettings(req);
        setAiSettings(updated);
        setNotice(
          req.api_key !== null && req.api_key.trim().length > 0
            ? `Saved ${updated.provider} settings & stored API key in Keychain`
            : `Updated AI settings (${updated.provider} · ${updated.primary_model})`,
        );
      } catch (err: unknown) {
        reportError("Save AI settings failed", err);
      } finally {
        setSavingSettings(false);
      }
    },
    [client, reportError, setNotice],
  );

  const removeAiApiKey = useCallback(
    async (provider: AiProviderKindDto): Promise<void> => {
      setSavingSettings(true);
      try {
        const updated = await client.deleteAiApiKey(provider);
        setAiSettings(updated);
        setNotice(`Removed ${provider} API key from Keychain`);
      } catch (err: unknown) {
        reportError("Delete API key failed", err);
      } finally {
        setSavingSettings(false);
      }
    },
    [client, reportError, setNotice],
  );

  const startEmbeddingBackfill = useCallback(
    async (priorityPlaylistId: number | null): Promise<void> => {
      try {
        const status = await client.triggerEmbeddingBackfill(priorityPlaylistId);
        setEmbeddingStatus(status);
        setNotice("Started Stage-2 LAION-CLAP embedding backfill");
      } catch (err: unknown) {
        reportError("CLAP embedding backfill failed", err);
      }
    },
    [client, reportError, setNotice],
  );

  return {
    workspaceMode,
    setWorkspaceMode,
    drawerTab,
    setDrawerTab,
    showAiSettings,
    setShowAiSettings,
    styleProfiles,
    plans,
    activePlan,
    selectedSlotIndex,
    setSelectedSlotIndex,
    selectedTransitionIndex,
    setSelectedTransitionIndex,
    loadingPlan,
    solving,
    busyPlanOp,
    agentRunning,
    activeTurnId,
    agentEvents,
    clarifyingBatch,
    pendingProposal,
    lastAssistantText,
    applyingProposal,
    pivotData,
    pivotLoading,
    bridgeData,
    bridgeLoading,
    traces,
    traceSourceFilter,
    setTraceSourceFilter,
    selectedTraceId,
    selectedTraceDetail,
    tracesLoading,
    traceDetailLoading,
    submittingFeedback,
    exportedEval,
    aiSettings,
    savingSettings,
    embeddingStatus,
    embeddingProgress,
    createPlan,
    selectPlan,
    deletePlan,
    solveArc,
    toggleSlotPin,
    revertRevision,
    runAgentTurn,
    cancelAgentTurn,
    submitClarifyingAnswers,
    applyProposal,
    discardProposal,
    exploreVibePivot,
    findBridges,
    stageTransitionAudition,
    refreshTraces,
    selectTrace,
    submitFeedback,
    exportEvalCase,
    clearExportedEval,
    saveAiSettings,
    removeAiApiKey,
    startEmbeddingBackfill,
  };
}
