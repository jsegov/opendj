import { Channel } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  events,
  type AiProviderKindDto,
  type AiSettingsStatusDto,
  type AiTraceDetailDto,
  type AiTraceFeedbackDto,
  type AiTraceSummaryDto,
  type AnalysisProgressEvent,
  type ApplySetProposalRequest,
  type AuditionSessionDto,
  type AuditionStateEvent,
  type BakeCuesPreviewDto,
  type BakeCuesRequestDto,
  type BakeCuesResultDto,
  type BarOneReanchorResultDto,
  type BeatAnalysisModeDto,
  type BeatGridDto,
  type BeatGridEditOp,
  type BridgePathsDto,
  type CancelSetIdeTurnRequest,
  type ConfirmBakeCuesRequestDto,
  type CreateSetPlanRequest,
  type CueInputDto,
  type CueRecordDto,
  type DeckIdDto,
  type EmbeddingProgressEventDto,
  type EmbeddingStatusDto,
  type ExportPreviewDto,
  type ExportProgressEvent,
  type ExportRequestDto,
  type ExportSummaryDto,
  type ExportTraceEvalCaseRequest,
  type ExportTraceEvalCaseResultDto,
  type FindBridgeRequest,
  type FolderImportStartDto,
  type ImportSummaryDto,
  type ListAiTracesRequest,
  type LoadedDeckInfoDto,
  type PivotExploreRequest,
  type PivotProposalsDto,
  type PlaylistDto,
  type PlaylistTrackDto,
  type QuantizeResolutionDto,
  type Result,
  type RevertSetRevisionRequest,
  type RunSetIdeTurnRequest,
  type RunSetIdeTurnResultDto,
  type SendVoiceTextTurnRequest,
  type SetIdeAgentEventDto,
  type SetPlanDetailDto,
  type SetPlanSummaryDto,
  type SetVoiceDuckPolicyRequest,
  type SetVoiceModeRequest,
  type SetVoiceReplyModeRequest,
  type SolveSetArcRequest,
  type StageAuditionRequestDto,
  type StageSetTransitionAuditionRequest,
  type StartVoiceSessionRequest,
  type StyleProfileSummaryDto,
  type SubmitTraceFeedbackRequest,
  type ToggleSetSlotPinRequest,
  type TrackDetailDto,
  type TrackMirDetailDto,
  type TrackPageDto,
  type TrackQueryDto,
  type TransitionPreviewDto,
  type TransitionPreviewRequestDto,
  type TransitionRecipeDto,
  type UndoAutomationResultDto,
  type UpdateAiSettingsRequest,
  type VoiceHudEventDto,
  type VoiceStatusDto,
  type VolumeInfoDto,
  commands,
} from "../bindings";
import {
  type ParsedWaveformFrame,
  type TelemetryFrame,
  parseOdjwFrame,
  parseTelemetryFrame,
  telemetryDtoToFrame,
} from "./binary";
import { PreviewBackendAdapter } from "./previewAdapter";

export type FileDropEvent =
  | { readonly type: "enter" }
  | { readonly type: "over" }
  | { readonly type: "leave" }
  | { readonly type: "drop"; readonly paths: readonly string[] };

export interface OpenDjClient {
  readonly isNativeTauri: boolean;
  listTracks(query: TrackQueryDto): Promise<TrackPageDto>;
  getTrackDetail(trackId: number): Promise<TrackDetailDto>;
  listPlaylists(): Promise<PlaylistDto[]>;
  getPlaylistTracks(playlistId: number): Promise<PlaylistTrackDto[]>;
  createPlaylist(parentId: number | null, name: string, isFolder: boolean): Promise<number>;
  deletePlaylist(playlistId: number): Promise<boolean>;
  addTracksToPlaylist(playlistId: number, trackIds: number[]): Promise<number>;
  removeTrackFromPlaylist(playlistId: number, trackId: number): Promise<number>;
  importFolder(path: string, mode: BeatAnalysisModeDto): Promise<FolderImportStartDto>;
  importPaths(paths: string[], mode: BeatAnalysisModeDto): Promise<FolderImportStartDto>;
  cancelAnalysis(): Promise<boolean>;
  importRekordboxXml(path: string): Promise<ImportSummaryDto>;
  getTrackWaveforms(trackId: number): Promise<ParsedWaveformFrame>;
  loadDeck(deck: DeckIdDto, trackId: number): Promise<LoadedDeckInfoDto>;
  deckPlayPause(deck: DeckIdDto): Promise<void>;
  deckCue(deck: DeckIdDto, pressed: boolean): Promise<void>;
  deckSeek(deck: DeckIdDto, frame: number): Promise<void>;
  deckSetPitch(deck: DeckIdDto, rate: number): Promise<void>;
  deckSetKeyLock(deck: DeckIdDto, enabled: boolean): Promise<void>;
  deckSync(deck: DeckIdDto): Promise<void>;
  deckSyncPhase(deck: DeckIdDto): Promise<void>;
  deckBeatJump(deck: DeckIdDto, beats: number): Promise<void>;
  deckTriggerHotCue(deck: DeckIdDto, slot: number): Promise<void>;
  deckSetHotCue(deck: DeckIdDto, slot: number): Promise<void>;
  deckDeleteHotCue(deck: DeckIdDto, slot: number): Promise<void>;
  deckSetBeatLoop(deck: DeckIdDto, numerator: number, denominator: number): Promise<void>;
  deckExitLoop(deck: DeckIdDto): Promise<void>;
  deckSetQuantize(
    deck: DeckIdDto,
    enabled: boolean,
    resolution: QuantizeResolutionDto,
  ): Promise<void>;
  mixerSetEq(deck: DeckIdDto, low: number, mid: number, high: number): Promise<void>;
  mixerSetFilter(deck: DeckIdDto, value: number): Promise<void>;
  mixerSetFader(deck: DeckIdDto, value: number): Promise<void>;
  mixerSetCrossfader(value: number): Promise<void>;
  mixerSetMaster(value: number): Promise<void>;
  getTelemetrySnapshot(): Promise<TelemetryFrame>;
  subscribePlayhead(onFrame: (frame: TelemetryFrame) => void): Promise<() => void>;
  upsertCue(trackId: number, cue: CueInputDto): Promise<CueRecordDto>;
  deleteCue(trackId: number, cueId: number): Promise<boolean>;
  updateBeatGrid(trackId: number, op: BeatGridEditOp): Promise<BeatGridDto>;
  // Phase-1 MIR, Bar-1 Reanchor, Audition Blend & CDJ Cue Bake commands
  getTrackMir(trackId: number): Promise<TrackMirDetailDto>;
  setTrackBarOne(trackId: number, timeMs: number, timeUs: number): Promise<BarOneReanchorResultDto>;
  computeTransitionPreview(req: TransitionPreviewRequestDto): Promise<TransitionPreviewDto>;
  stageAuditionBlend(req: StageAuditionRequestDto): Promise<AuditionSessionDto>;
  playAuditionBlend(): Promise<AuditionSessionDto>;
  rewindAuditionBlend(preRollBars: number | null): Promise<AuditionSessionDto>;
  updateAuditionRecipe(recipe: TransitionRecipeDto): Promise<AuditionSessionDto>;
  exitAuditionBlend(restoreDecks: boolean): Promise<void>;
  previewBakeCues(req: BakeCuesRequestDto): Promise<BakeCuesPreviewDto>;
  confirmBakeCues(req: ConfirmBakeCuesRequestDto): Promise<BakeCuesResultDto>;
  abortAutomation(groupId: number | null): Promise<number>;
  undoLastAutomation(): Promise<UndoAutomationResultDto>;
  onAuditionState(handler: (event: AuditionStateEvent) => void): Promise<() => void>;
  // Phase-2 Set IDE, Vibe-Pivot, Bridges, AI Settings, Stage-2 CLAP & Rig Trace Inspector
  listStyleProfiles(): Promise<StyleProfileSummaryDto[]>;
  listSetPlans(): Promise<SetPlanSummaryDto[]>;
  getSetPlanDetail(planId: string): Promise<SetPlanDetailDto>;
  createSetPlan(request: CreateSetPlanRequest): Promise<SetPlanDetailDto>;
  deleteSetPlan(planId: string): Promise<boolean>;
  solveSetArcPlan(request: SolveSetArcRequest): Promise<SetPlanDetailDto>;
  runSetIdeTurn(request: RunSetIdeTurnRequest): Promise<RunSetIdeTurnResultDto>;
  cancelSetIdeTurn(request: CancelSetIdeTurnRequest): Promise<boolean>;
  applySetProposal(request: ApplySetProposalRequest): Promise<SetPlanDetailDto>;
  revertSetPlanRevision(request: RevertSetRevisionRequest): Promise<SetPlanDetailDto>;
  toggleSetSlotPin(request: ToggleSetSlotPinRequest): Promise<SetPlanDetailDto>;
  proposeVibePivot(request: PivotExploreRequest): Promise<PivotProposalsDto>;
  findSetBridges(request: FindBridgeRequest): Promise<BridgePathsDto>;
  stageSetTransitionAudition(
    request: StageSetTransitionAuditionRequest,
  ): Promise<AuditionSessionDto>;
  getAiSettings(): Promise<AiSettingsStatusDto>;
  updateAiSettings(request: UpdateAiSettingsRequest): Promise<AiSettingsStatusDto>;
  deleteAiApiKey(provider: AiProviderKindDto): Promise<AiSettingsStatusDto>;
  getEmbeddingStatus(): Promise<EmbeddingStatusDto>;
  triggerEmbeddingBackfill(priorityPlaylistId: number | null): Promise<EmbeddingStatusDto>;
  listAiTraces(request: ListAiTracesRequest): Promise<AiTraceSummaryDto[]>;
  getAiTraceDetail(traceId: string): Promise<AiTraceDetailDto>;
  submitTraceFeedback(request: SubmitTraceFeedbackRequest): Promise<AiTraceFeedbackDto>;
  exportTraceEvalCase(request: ExportTraceEvalCaseRequest): Promise<ExportTraceEvalCaseResultDto>;
  onSetIdeAgentEvent(handler: (event: SetIdeAgentEventDto) => void): Promise<() => void>;
  onEmbeddingProgress(handler: (event: EmbeddingProgressEventDto) => void): Promise<() => void>;
  // Phase-3 Set-Prep Voice Copilot
  getVoiceStatus(): Promise<VoiceStatusDto>;
  startVoiceSession(request: StartVoiceSessionRequest): Promise<VoiceStatusDto>;
  stopVoiceSession(): Promise<VoiceStatusDto>;
  voicePttDown(): Promise<void>;
  voicePttUp(): Promise<void>;
  setVoiceMode(request: SetVoiceModeRequest): Promise<VoiceStatusDto>;
  setVoiceDuckPolicy(request: SetVoiceDuckPolicyRequest): Promise<VoiceStatusDto>;
  setVoiceReplyMode(request: SetVoiceReplyModeRequest): Promise<VoiceStatusDto>;
  sendVoiceTextTurn(request: SendVoiceTextTurnRequest): Promise<void>;
  onVoiceHudEvent(handler: (event: VoiceHudEventDto) => void): Promise<() => void>;
  // USB Sync & dialogs
  listMountedVolumes(): Promise<VolumeInfoDto[]>;
  previewUsbExport(request: ExportRequestDto): Promise<ExportPreviewDto>;
  runUsbExport(
    request: ExportRequestDto,
    onProgress: (event: ExportProgressEvent) => void,
  ): Promise<ExportSummaryDto>;
  onAnalysisProgress(handler: (event: AnalysisProgressEvent) => void): Promise<() => void>;
  onFileDrop(handler: (event: FileDropEvent) => void): Promise<() => void>;
  pickDirectory(title: string): Promise<string | null>;
  pickAudioFiles(): Promise<string[] | null>;
  pickXmlFile(): Promise<string | null>;
}

function unwrapResult<T>(result: Result<T, string>): T {
  if (result.status === "error") {
    throw new Error(result.error);
  }
  return result.data;
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

class TauriBackendClient implements OpenDjClient {
  readonly isNativeTauri = true;

  async listTracks(query: TrackQueryDto): Promise<TrackPageDto> {
    return unwrapResult(await commands.listTracks(query));
  }

  async getTrackDetail(trackId: number): Promise<TrackDetailDto> {
    return unwrapResult(await commands.getTrackDetail(trackId));
  }

  async listPlaylists(): Promise<PlaylistDto[]> {
    return unwrapResult(await commands.listPlaylists());
  }

  async getPlaylistTracks(playlistId: number): Promise<PlaylistTrackDto[]> {
    return unwrapResult(await commands.getPlaylistTracks(playlistId));
  }

  async createPlaylist(parentId: number | null, name: string, isFolder: boolean): Promise<number> {
    return unwrapResult(await commands.createPlaylist(parentId, name, isFolder));
  }

  async deletePlaylist(playlistId: number): Promise<boolean> {
    return unwrapResult(await commands.deletePlaylist(playlistId));
  }

  async addTracksToPlaylist(playlistId: number, trackIds: number[]): Promise<number> {
    return unwrapResult(await commands.addTracksToPlaylist(playlistId, trackIds));
  }

  async removeTrackFromPlaylist(playlistId: number, trackId: number): Promise<number> {
    return unwrapResult(await commands.removeTrackFromPlaylist(playlistId, trackId));
  }

  async importFolder(path: string, mode: BeatAnalysisModeDto): Promise<FolderImportStartDto> {
    return unwrapResult(await commands.importFolder(path, mode));
  }

  async importPaths(paths: string[], mode: BeatAnalysisModeDto): Promise<FolderImportStartDto> {
    return unwrapResult(await commands.importPaths(paths, mode));
  }

  async cancelAnalysis(): Promise<boolean> {
    return unwrapResult(await commands.cancelAnalysis());
  }

  async importRekordboxXml(path: string): Promise<ImportSummaryDto> {
    return unwrapResult(await commands.importRekordboxXml(path));
  }

  async getTrackWaveforms(trackId: number): Promise<ParsedWaveformFrame> {
    const raw = unwrapResult(await commands.getTrackWaveforms(trackId));
    return parseOdjwFrame(raw);
  }

  async loadDeck(deck: DeckIdDto, trackId: number): Promise<LoadedDeckInfoDto> {
    return unwrapResult(await commands.loadDeck(deck, trackId));
  }

  async deckPlayPause(deck: DeckIdDto): Promise<void> {
    unwrapResult(await commands.deckPlayPause(deck));
  }

  async deckCue(deck: DeckIdDto, pressed: boolean): Promise<void> {
    unwrapResult(await commands.deckCue(deck, pressed));
  }

  async deckSeek(deck: DeckIdDto, frame: number): Promise<void> {
    unwrapResult(await commands.deckSeek(deck, frame));
  }

  async deckSetPitch(deck: DeckIdDto, rate: number): Promise<void> {
    unwrapResult(await commands.deckSetPitch(deck, rate));
  }

  async deckSetKeyLock(deck: DeckIdDto, enabled: boolean): Promise<void> {
    unwrapResult(await commands.deckSetKeyLock(deck, enabled));
  }

  async deckSync(deck: DeckIdDto): Promise<void> {
    unwrapResult(await commands.deckSync(deck));
  }

  async deckSyncPhase(deck: DeckIdDto): Promise<void> {
    unwrapResult(await commands.deckSyncPhase(deck));
  }

  async deckBeatJump(deck: DeckIdDto, beats: number): Promise<void> {
    unwrapResult(await commands.deckBeatJump(deck, beats));
  }

  async deckTriggerHotCue(deck: DeckIdDto, slot: number): Promise<void> {
    unwrapResult(await commands.deckTriggerHotCue(deck, slot));
  }

  async deckSetHotCue(deck: DeckIdDto, slot: number): Promise<void> {
    unwrapResult(await commands.deckSetHotCue(deck, slot));
  }

  async deckDeleteHotCue(deck: DeckIdDto, slot: number): Promise<void> {
    unwrapResult(await commands.deckDeleteHotCue(deck, slot));
  }

  async deckSetBeatLoop(deck: DeckIdDto, numerator: number, denominator: number): Promise<void> {
    unwrapResult(await commands.deckSetBeatLoop(deck, numerator, denominator));
  }

  async deckExitLoop(deck: DeckIdDto): Promise<void> {
    unwrapResult(await commands.deckExitLoop(deck));
  }

  async deckSetQuantize(
    deck: DeckIdDto,
    enabled: boolean,
    resolution: QuantizeResolutionDto,
  ): Promise<void> {
    unwrapResult(await commands.deckSetQuantize(deck, enabled, resolution));
  }

  async mixerSetEq(deck: DeckIdDto, low: number, mid: number, high: number): Promise<void> {
    unwrapResult(await commands.mixerSetEq(deck, low, mid, high));
  }

  async mixerSetFilter(deck: DeckIdDto, value: number): Promise<void> {
    unwrapResult(await commands.mixerSetFilter(deck, value));
  }

  async mixerSetFader(deck: DeckIdDto, value: number): Promise<void> {
    unwrapResult(await commands.mixerSetFader(deck, value));
  }

  async mixerSetCrossfader(value: number): Promise<void> {
    unwrapResult(await commands.mixerSetCrossfader(value));
  }

  async mixerSetMaster(value: number): Promise<void> {
    unwrapResult(await commands.mixerSetMaster(value));
  }

  async getTelemetrySnapshot(): Promise<TelemetryFrame> {
    const dto = unwrapResult(await commands.getTelemetrySnapshot());
    return telemetryDtoToFrame(dto);
  }

  async subscribePlayhead(onFrame: (frame: TelemetryFrame) => void): Promise<() => void> {
    let active = true;
    const channel = new Channel<ArrayBuffer>();
    channel.onmessage = (raw: ArrayBuffer): void => {
      if (!active) {
        return;
      }
      if (raw instanceof ArrayBuffer) {
        onFrame(parseTelemetryFrame(raw));
      } else if (ArrayBuffer.isView(raw)) {
        onFrame(parseTelemetryFrame(raw));
      } else if (Array.isArray(raw)) {
        onFrame(parseTelemetryFrame(new Uint8Array(raw)));
      }
    };
    unwrapResult(await commands.subscribePlayhead(channel));
    return () => {
      active = false;
    };
  }

  async upsertCue(trackId: number, cue: CueInputDto): Promise<CueRecordDto> {
    return unwrapResult(await commands.upsertCue(trackId, cue));
  }

  async deleteCue(trackId: number, cueId: number): Promise<boolean> {
    return unwrapResult(await commands.deleteCue(trackId, cueId));
  }

  async updateBeatGrid(trackId: number, op: BeatGridEditOp): Promise<BeatGridDto> {
    return unwrapResult(await commands.updateBeatGrid(trackId, op));
  }

  async getTrackMir(trackId: number): Promise<TrackMirDetailDto> {
    return unwrapResult(await commands.getTrackMir(trackId));
  }

  async setTrackBarOne(
    trackId: number,
    timeMs: number,
    timeUs: number,
  ): Promise<BarOneReanchorResultDto> {
    return unwrapResult(await commands.setTrackBarOne(trackId, timeMs, timeUs));
  }

  async computeTransitionPreview(req: TransitionPreviewRequestDto): Promise<TransitionPreviewDto> {
    return unwrapResult(await commands.computeTransitionPreview(req));
  }

  async stageAuditionBlend(req: StageAuditionRequestDto): Promise<AuditionSessionDto> {
    return unwrapResult(await commands.stageAuditionBlend(req));
  }

  async playAuditionBlend(): Promise<AuditionSessionDto> {
    return unwrapResult(await commands.playAuditionBlend());
  }

  async rewindAuditionBlend(preRollBars: number | null): Promise<AuditionSessionDto> {
    return unwrapResult(await commands.rewindAuditionBlend(preRollBars));
  }

  async updateAuditionRecipe(recipe: TransitionRecipeDto): Promise<AuditionSessionDto> {
    return unwrapResult(await commands.updateAuditionRecipe(recipe));
  }

  async exitAuditionBlend(restoreDecks: boolean): Promise<void> {
    unwrapResult(await commands.exitAuditionBlend(restoreDecks));
  }

  async previewBakeCues(req: BakeCuesRequestDto): Promise<BakeCuesPreviewDto> {
    return unwrapResult(await commands.previewBakeCues(req));
  }

  async confirmBakeCues(req: ConfirmBakeCuesRequestDto): Promise<BakeCuesResultDto> {
    return unwrapResult(await commands.confirmBakeCues(req));
  }

  async abortAutomation(groupId: number | null): Promise<number> {
    return unwrapResult(await commands.abortAutomation(groupId));
  }

  async undoLastAutomation(): Promise<UndoAutomationResultDto> {
    return unwrapResult(await commands.undoLastAutomation());
  }

  async onAuditionState(handler: (event: AuditionStateEvent) => void): Promise<() => void> {
    const unlisten = await events.auditionStateEvent.listen((event) => {
      handler(event.payload);
    });
    return unlisten;
  }

  async listStyleProfiles(): Promise<StyleProfileSummaryDto[]> {
    return unwrapResult(await commands.listStyleProfiles());
  }

  async listSetPlans(): Promise<SetPlanSummaryDto[]> {
    return unwrapResult(await commands.listSetPlans());
  }

  async getSetPlanDetail(planId: string): Promise<SetPlanDetailDto> {
    return unwrapResult(await commands.getSetPlanDetail(planId));
  }

  async createSetPlan(request: CreateSetPlanRequest): Promise<SetPlanDetailDto> {
    return unwrapResult(await commands.createSetPlan(request));
  }

  async deleteSetPlan(planId: string): Promise<boolean> {
    return unwrapResult(await commands.deleteSetPlan(planId));
  }

  async solveSetArcPlan(request: SolveSetArcRequest): Promise<SetPlanDetailDto> {
    return unwrapResult(await commands.solveSetArcPlan(request));
  }

  async runSetIdeTurn(request: RunSetIdeTurnRequest): Promise<RunSetIdeTurnResultDto> {
    return unwrapResult(await commands.runSetIdeTurn(request));
  }

  async cancelSetIdeTurn(request: CancelSetIdeTurnRequest): Promise<boolean> {
    return unwrapResult(await commands.cancelSetIdeTurn(request));
  }

  async applySetProposal(request: ApplySetProposalRequest): Promise<SetPlanDetailDto> {
    return unwrapResult(await commands.applySetProposal(request));
  }

  async revertSetPlanRevision(request: RevertSetRevisionRequest): Promise<SetPlanDetailDto> {
    return unwrapResult(await commands.revertSetPlanRevision(request));
  }

  async toggleSetSlotPin(request: ToggleSetSlotPinRequest): Promise<SetPlanDetailDto> {
    return unwrapResult(await commands.toggleSetSlotPin(request));
  }

  async proposeVibePivot(request: PivotExploreRequest): Promise<PivotProposalsDto> {
    return unwrapResult(await commands.proposeVibePivot(request));
  }

  async findSetBridges(request: FindBridgeRequest): Promise<BridgePathsDto> {
    return unwrapResult(await commands.findSetBridges(request));
  }

  async stageSetTransitionAudition(
    request: StageSetTransitionAuditionRequest,
  ): Promise<AuditionSessionDto> {
    return unwrapResult(await commands.stageSetTransitionAudition(request));
  }

  async getAiSettings(): Promise<AiSettingsStatusDto> {
    return unwrapResult(await commands.getAiSettings());
  }

  async updateAiSettings(request: UpdateAiSettingsRequest): Promise<AiSettingsStatusDto> {
    return unwrapResult(await commands.updateAiSettings(request));
  }

  async deleteAiApiKey(provider: AiProviderKindDto): Promise<AiSettingsStatusDto> {
    return unwrapResult(await commands.deleteAiApiKey(provider));
  }

  async getEmbeddingStatus(): Promise<EmbeddingStatusDto> {
    return unwrapResult(await commands.getEmbeddingStatus());
  }

  async triggerEmbeddingBackfill(priorityPlaylistId: number | null): Promise<EmbeddingStatusDto> {
    return unwrapResult(await commands.triggerEmbeddingBackfill(priorityPlaylistId));
  }

  async listAiTraces(request: ListAiTracesRequest): Promise<AiTraceSummaryDto[]> {
    return unwrapResult(await commands.listAiTraces(request));
  }

  async getAiTraceDetail(traceId: string): Promise<AiTraceDetailDto> {
    return unwrapResult(await commands.getAiTraceDetail(traceId));
  }

  async submitTraceFeedback(request: SubmitTraceFeedbackRequest): Promise<AiTraceFeedbackDto> {
    return unwrapResult(await commands.submitTraceFeedback(request));
  }

  async exportTraceEvalCase(
    request: ExportTraceEvalCaseRequest,
  ): Promise<ExportTraceEvalCaseResultDto> {
    return unwrapResult(await commands.exportTraceEvalCase(request));
  }

  async onSetIdeAgentEvent(handler: (event: SetIdeAgentEventDto) => void): Promise<() => void> {
    const unlisten = await events.setIdeAgentEventDto.listen((event) => {
      handler(event.payload);
    });
    return unlisten;
  }

  async onEmbeddingProgress(
    handler: (event: EmbeddingProgressEventDto) => void,
  ): Promise<() => void> {
    const unlisten = await events.embeddingProgressEventDto.listen((event) => {
      handler(event.payload);
    });
    return unlisten;
  }

  async getVoiceStatus(): Promise<VoiceStatusDto> {
    return unwrapResult(await commands.getVoiceStatus());
  }

  async startVoiceSession(request: StartVoiceSessionRequest): Promise<VoiceStatusDto> {
    return unwrapResult(await commands.startVoiceSession(request));
  }

  async stopVoiceSession(): Promise<VoiceStatusDto> {
    return unwrapResult(await commands.stopVoiceSession());
  }

  async voicePttDown(): Promise<void> {
    unwrapResult(await commands.voicePttDown());
  }

  async voicePttUp(): Promise<void> {
    unwrapResult(await commands.voicePttUp());
  }

  async setVoiceMode(request: SetVoiceModeRequest): Promise<VoiceStatusDto> {
    return unwrapResult(await commands.setVoiceMode(request));
  }

  async setVoiceDuckPolicy(request: SetVoiceDuckPolicyRequest): Promise<VoiceStatusDto> {
    return unwrapResult(await commands.setVoiceDuckPolicy(request));
  }

  async setVoiceReplyMode(request: SetVoiceReplyModeRequest): Promise<VoiceStatusDto> {
    return unwrapResult(await commands.setVoiceReplyMode(request));
  }

  async sendVoiceTextTurn(request: SendVoiceTextTurnRequest): Promise<void> {
    unwrapResult(await commands.sendVoiceTextTurn(request));
  }

  async onVoiceHudEvent(handler: (event: VoiceHudEventDto) => void): Promise<() => void> {
    const unlisten = await events.voiceHudEventDto.listen((event) => {
      handler(event.payload);
    });
    return unlisten;
  }

  async listMountedVolumes(): Promise<VolumeInfoDto[]> {
    return unwrapResult(await commands.listMountedVolumes());
  }

  async previewUsbExport(request: ExportRequestDto): Promise<ExportPreviewDto> {
    return unwrapResult(await commands.previewUsbExport(request));
  }

  async runUsbExport(
    request: ExportRequestDto,
    onProgress: (event: ExportProgressEvent) => void,
  ): Promise<ExportSummaryDto> {
    const channel = new Channel<ExportProgressEvent>();
    channel.onmessage = onProgress;
    return unwrapResult(await commands.runUsbExport(request, channel));
  }

  async onAnalysisProgress(handler: (event: AnalysisProgressEvent) => void): Promise<() => void> {
    const unlisten = await events.analysisProgressEvent.listen((event) => {
      handler(event.payload);
    });
    return unlisten;
  }

  async onFileDrop(handler: (event: FileDropEvent) => void): Promise<() => void> {
    const unlisten = await getCurrentWebview().onDragDropEvent((event) => {
      const payload = event.payload;
      if (payload.type === "enter") {
        handler({ type: "enter" });
      } else if (payload.type === "over") {
        handler({ type: "over" });
      } else if (payload.type === "leave") {
        handler({ type: "leave" });
      } else {
        handler({ type: "drop", paths: payload.paths });
      }
    });
    return unlisten;
  }

  async pickDirectory(title: string): Promise<string | null> {
    const selected = await openDialog({
      directory: true,
      multiple: false,
      title,
    });
    return typeof selected === "string" ? selected : null;
  }

  async pickAudioFiles(): Promise<string[] | null> {
    const selected = await openDialog({
      directory: false,
      multiple: true,
      title: "Select Audio Files to Import & Analyze",
      filters: [
        {
          name: "Audio Files",
          extensions: ["mp3", "flac", "wav", "aif", "aiff", "m4a", "aac", "ogg", "opus"],
        },
      ],
    });
    if (Array.isArray(selected)) {
      return selected.length > 0 ? selected : null;
    }
    if (typeof selected === "string") {
      return [selected];
    }
    return null;
  }

  async pickXmlFile(): Promise<string | null> {
    const selected = await openDialog({
      directory: false,
      multiple: false,
      title: "Select rekordbox.xml",
      filters: [{ name: "rekordbox XML", extensions: ["xml"] }],
    });
    return typeof selected === "string" ? selected : null;
  }
}

export function createOpenDjClient(): OpenDjClient {
  return isTauriRuntime() ? new TauriBackendClient() : new PreviewBackendAdapter();
}
