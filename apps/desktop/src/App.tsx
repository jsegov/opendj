import { Disc3, FolderInput, PanelRight, Sparkles, Upload, Usb, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { AnalysisProgressEvent } from "./bindings";
import { AuditionBanner } from "./components/AuditionBanner";
import { BakeCuesModal } from "./components/BakeCuesModal";
import { CueInspector } from "./components/CueInspector";
import { DeckPanel } from "./components/DeckPanel";
import { ImportModal } from "./components/ImportModal";
import { LibraryTable } from "./components/LibraryTable";
import { MixerStrip } from "./components/MixerStrip";
import { PlaylistSidebar } from "./components/PlaylistSidebar";
import { StackedWaveforms } from "./components/StackedWaveforms";
import { SyncManagerModal } from "./components/SyncManagerModal";
import { TransitionRecipePopover } from "./components/TransitionRecipePopover";
import { type OpenDjClient, createOpenDjClient } from "./ipc/client";
import { useStudioState } from "./state/useStudioState";
import type { KeyNotationMode } from "./utils/music";

interface AppProps {
  readonly client?: OpenDjClient;
}

const KEY_MODES: readonly { readonly value: KeyNotationMode; readonly label: string }[] = [
  { value: "camelot", label: "Camelot" },
  { value: "classic", label: "Classic" },
  { value: "openkey", label: "OpenKey" },
];

export function App({ client: injectedClient }: AppProps) {
  const client = useMemo(() => injectedClient ?? createOpenDjClient(), [injectedClient]);
  const studio = useStudioState(client);

  const [showImport, setShowImport] = useState<boolean>(false);
  const [showSync, setShowSync] = useState<boolean>(false);
  const [showInspector, setShowInspector] = useState<boolean>(true);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [dropNotice, setDropNotice] = useState<string | null>(null);
  const [dropProgress, setDropProgress] = useState<AnalysisProgressEvent | null>(null);

  const trackAId = studio.decks.A.detail?.track.id ?? null;
  const trackBId = studio.decks.B.detail?.track.id ?? null;
  const canStartAudition = trackAId !== null && trackBId !== null;

  const handleStartAudition = useCallback((): void => {
    if (trackAId !== null && trackBId !== null) {
      void studio.audition.startAuditionBlend(trackAId, trackBId);
    }
  }, [studio.audition, trackAId, trackBId]);

  const handleDroppedPaths = useCallback(
    async (droppedPaths: readonly string[]): Promise<void> => {
      if (droppedPaths.length === 0) {
        return;
      }

      const xmlPaths: string[] = [];
      const mediaPaths: string[] = [];
      for (const rawPath of droppedPaths) {
        if (rawPath.toLowerCase().endsWith(".xml")) {
          xmlPaths.push(rawPath);
        } else {
          mediaPaths.push(rawPath);
        }
      }

      const messages: string[] = [];

      for (const xmlPath of xmlPaths) {
        try {
          const summary = await client.importRekordboxXml(xmlPath);
          messages.push(
            `Imported ${String(summary.tracks_imported)} tracks (${String(summary.cues_imported)} cues, ${String(summary.playlists_created)} playlists) from XML`,
          );
          await studio.refreshLibrary();
        } catch (err: unknown) {
          const msg = err instanceof Error ? err.message : String(err);
          messages.push(`XML import failed: ${msg}`);
        }
      }

      if (mediaPaths.length > 0) {
        try {
          const started = await client.importPaths(mediaPaths, "normal");
          const totalQueued = started.queued_new + started.queued_modified;
          if (totalQueued === 0) {
            if (started.skipped_unchanged > 0) {
              messages.push(
                `${String(started.skipped_unchanged)} dropped track(s) already in library`,
              );
            } else {
              messages.push("No new supported audio files found in dropped selection");
            }
          } else {
            messages.push(`Analyzing ${String(totalQueued)} dropped track(s)…`);
          }
        } catch (err: unknown) {
          const msg = err instanceof Error ? err.message : String(err);
          messages.push(`Import failed: ${msg}`);
        }
      }

      if (messages.length > 0) {
        setDropNotice(messages.join(" · "));
      }
    },
    [client, studio],
  );

  // Native Tauri v2 OS file drag-and-drop listener
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;

    void client
      .onFileDrop((event) => {
        if (!active) return;
        if (event.type === "enter" || event.type === "over") {
          setDragActive(true);
        } else if (event.type === "leave") {
          setDragActive(false);
        } else {
          setDragActive(false);
          void handleDroppedPaths(event.paths);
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
        // Ignore in headless/non-webview environments
      });

    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [client, handleDroppedPaths]);

  // Global background analysis progress listener (for drag-and-drop imports outside ImportModal)
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;

    void client
      .onAnalysisProgress((event) => {
        if (!active) return;
        setDropProgress(event);
        if (event.status === "completed") {
          void studio.refreshLibrary();
          if (event.total > 0) {
            const failSuffix = event.failed > 0 ? ` (${String(event.failed)} failed)` : "";
            setDropNotice(
              `Analyzed ${String(event.succeeded)}/${String(event.total)} track(s)${failSuffix}`,
            );
          }
        } else if (event.status === "cancelled" || event.status === "failed") {
          setDropNotice(event.message ?? `Analysis ${event.status}`);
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
        // Ignore in headless environments
      });

    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [client, studio]);

  // Global Pro DJ & Phase-1 Audition Keyboard Shortcuts
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        const hasActiveAuto =
          studio.telemetryRef.current.activeAutomationGroup !== 0 ||
          studio.audition.session?.status === "playing";
        if (hasActiveAuto) {
          event.preventDefault();
          void studio.audition.abortActiveAutomation();
          return;
        }
        if (studio.audition.showBakeModal) {
          studio.audition.closeBakeModal();
          return;
        }
        if (studio.audition.showRecipePopover) {
          studio.audition.setShowRecipePopover(false);
          return;
        }
        if (showImport || showSync) {
          setShowImport(false);
          setShowSync(false);
        }
        return;
      }

      const target = event.target as HTMLElement | null;
      if (
        target !== null &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }

      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        void studio.audition.undoAutomation();
        return;
      }

      if (showImport || showSync || studio.audition.showBakeModal) {
        return;
      }

      if (
        (event.key === "r" || event.key === "R") &&
        !event.metaKey &&
        !event.ctrlKey &&
        studio.audition.session !== null
      ) {
        event.preventDefault();
        void studio.audition.rewindAudition();
        return;
      }

      if (event.code === "Space") {
        event.preventDefault();
        void studio.togglePlayPause(studio.activeDeck);
      } else if (event.key === "q" || event.key === "Q") {
        event.preventDefault();
        void studio.togglePlayPause("A");
      } else if (event.key === "w" || event.key === "W") {
        event.preventDefault();
        void studio.togglePlayPause("B");
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        studio.setZoomScaleIdx((prev) => Math.min(3500, prev + 250));
      } else if (event.key === "-" || event.key === "_") {
        event.preventDefault();
        studio.setZoomScaleIdx((prev) => Math.max(-1500, prev - 250));
      } else if (event.key >= "1" && event.key <= "8") {
        event.preventDefault();
        const slot = Number.parseInt(event.key, 10) - 1;
        if (event.shiftKey) {
          void studio.deleteHotCue(studio.activeDeck, slot);
        } else {
          void studio.triggerHotCue(studio.activeDeck, slot);
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [showImport, showSync, studio]);

  return (
    <div className="studio-shell">
      {/* Top Studio Header Bar */}
      <header className="studio-topbar">
        <div className="topbar-left">
          <div className="brand-lockup">
            <Disc3 size={18} className="brand-icon" />
            <span className="brand-name">OPENDJ</span>
            <span className="brand-sub">STUDIO</span>
          </div>
          <span
            className={`runtime-badge ${client.isNativeTauri ? "runtime-native" : "runtime-preview"}`}
          >
            {client.isNativeTauri ? "COREAUDIO LIVE" : "PREVIEW BRIDGE"}
          </span>
        </div>

        <div className="topbar-right">
          <fieldset className="segmented-group fieldset-reset" aria-label="Musical Key Notation">
            {KEY_MODES.map((km) => (
              <button
                key={km.value}
                type="button"
                className={`seg-btn ${studio.keyNotation === km.value ? "active" : ""}`}
                onClick={() => {
                  studio.setKeyNotation(km.value);
                }}
              >
                {km.label}
              </button>
            ))}
          </fieldset>

          <button
            type="button"
            className={`btn-ghost btn-sm ${studio.audition.session !== null ? "btn-active-cyan" : ""}`}
            data-testid="open-audition-btn"
            disabled={!canStartAudition || studio.audition.busy}
            onClick={handleStartAudition}
          >
            <Sparkles size={14} />
            <span>Audition Blend</span>
          </button>

          <button
            type="button"
            className="btn-ghost btn-sm"
            data-testid="open-import-btn"
            onClick={() => {
              setShowImport(true);
            }}
          >
            <FolderInput size={14} />
            <span>Import</span>
          </button>

          <button
            type="button"
            className="btn-primary btn-sm"
            data-testid="open-sync-btn"
            onClick={() => {
              setShowSync(true);
            }}
          >
            <Usb size={14} />
            <span>USB Sync</span>
          </button>

          <button
            type="button"
            className={`icon-btn ${showInspector ? "active-icon" : ""}`}
            aria-label="Toggle Cue Inspector"
            aria-pressed={showInspector}
            onClick={() => {
              setShowInspector((prev) => !prev);
            }}
          >
            <PanelRight size={15} />
          </button>
        </div>
      </header>

      {(studio.statusMessage !== null || dropNotice !== null) && (
        <div className="status-toast" role="alert" data-testid="status-toast">
          <span>{studio.statusMessage ?? dropNotice}</span>
          {dropProgress !== null &&
            (dropProgress.status === "scanning" || dropProgress.status === "analyzing") &&
            dropProgress.total > 0 && (
              <span className="mono-chip" data-testid="global-analysis-progress">
                {String(dropProgress.completed)}/{String(dropProgress.total)}
              </span>
            )}
          <button
            type="button"
            className="icon-btn"
            aria-label="Dismiss message"
            onClick={() => {
              studio.clearStatus();
              setDropNotice(null);
            }}
          >
            <X size={13} />
          </button>
        </div>
      )}

      {dragActive && (
        <div className="file-drop-overlay" data-testid="file-drop-overlay">
          <div className="file-drop-card">
            <Upload size={32} className="file-drop-icon" />
            <div className="file-drop-title">Drop Music to Import &amp; Analyze</div>
            <div className="file-drop-sub">
              Audio files (MP3, FLAC, WAV, AIFF, M4A, OGG, Opus), folders, or rekordbox.xml
            </div>
          </div>
        </div>
      )}

      {/* Docked Phase-1 Audition Blend Banner & Recipe Popover */}
      {studio.audition.session !== null && (
        <AuditionBanner
          session={studio.audition.session}
          preview={studio.audition.preview}
          isDeckPlaying={studio.telemetryUi.deckA.playing || studio.telemetryUi.deckB.playing}
          hasActiveAutomation={studio.telemetryUi.activeAutomationGroup !== 0}
          undoAvailable={studio.telemetryUi.undoAvailable}
          busy={studio.audition.busy}
          recipePopoverOpen={studio.audition.showRecipePopover}
          onSelectPreset={(preset) => {
            void studio.audition.selectPreset(preset);
          }}
          onTogglePlay={() => {
            void studio.audition.togglePlayAudition(studio.telemetryRef.current);
          }}
          onRewind={() => {
            void studio.audition.rewindAudition();
          }}
          onToggleTuneRecipe={() => {
            studio.audition.setShowRecipePopover((prev) => !prev);
          }}
          onOpenBakeCues={() => {
            void studio.audition.openBakeModal();
          }}
          onUndo={() => {
            void studio.audition.undoAutomation();
          }}
          onAbort={() => {
            void studio.audition.abortActiveAutomation();
          }}
          onExitRestore={() => {
            void studio.audition.exitAudition(true);
          }}
        />
      )}

      {studio.audition.session !== null && studio.audition.showRecipePopover && (
        <TransitionRecipePopover
          session={studio.audition.session}
          busy={studio.audition.busy}
          onUpdateRecipe={(next) => {
            void studio.audition.updateRecipe(next);
          }}
          onClose={() => {
            studio.audition.setShowRecipePopover(false);
          }}
        />
      )}

      {/* Dual-Deck Stacked 120 fps WebGL2 Waveforms */}
      <StackedWaveforms
        decks={studio.decks}
        telemetryRef={studio.telemetryRef}
        waveformMode={studio.waveformMode}
        onChangeMode={studio.setWaveformMode}
        zoomScaleIdx={studio.zoomScaleIdx}
        onChangeZoom={studio.setZoomScaleIdx}
        onSeek={(deck, frame) => {
          void studio.seekDeckFrame(deck, frame);
        }}
        activeDeck={studio.activeDeck}
        onSelectDeck={studio.setActiveDeck}
        curvesA={studio.audition.session?.curves_a ?? []}
        curvesB={studio.audition.session?.curves_b ?? []}
      />

      {/* Performance Deck A | Center Isolator Mixer | Deck B */}
      <div className="performance-row">
        <DeckPanel
          deckId="A"
          isActive={studio.activeDeck === "A"}
          deckState={studio.decks.A}
          telemetry={studio.telemetryUi.deckA}
          keyNotation={studio.keyNotation}
          canAuditionBlend={canStartAudition}
          onStartAuditionBlend={handleStartAudition}
          onFocus={() => {
            studio.setActiveDeck("A");
          }}
          onPlayPause={() => {
            void studio.togglePlayPause("A");
          }}
          onCue={(pressed) => {
            void studio.triggerDeckCue("A", pressed);
          }}
          onSync={() => {
            void studio.syncDeck("A");
          }}
          onSyncPhase={() => {
            void studio.syncDeckPhase("A");
          }}
          onToggleKeyLock={(enabled) => {
            void studio.setDeckKeyLock("A", enabled);
          }}
          onSetQuantize={(enabled, res) => {
            void studio.setQuantize("A", enabled, res);
          }}
          onSetPitchRate={(rate) => {
            void studio.setDeckPitchRate("A", rate);
          }}
          onSetPitchRange={(range) => {
            studio.setDeckPitchRange("A", range);
          }}
          onBeatJump={(beats) => {
            void studio.beatJump("A", beats);
          }}
          onSetBeatLoop={(num, den) => {
            void studio.setBeatLoop("A", num, den);
          }}
          onExitLoop={() => {
            void studio.exitLoop("A");
          }}
          onTriggerHotCue={(slot) => {
            void studio.triggerHotCue("A", slot);
          }}
          onDeleteHotCue={(slot) => {
            void studio.deleteHotCue("A", slot);
          }}
        />

        <MixerStrip
          deckA={studio.decks.A}
          deckB={studio.decks.B}
          telemetryRef={studio.telemetryRef}
          telemetry={studio.telemetryUi}
          crossfader={studio.crossfader}
          masterGainDb={studio.masterGainDb}
          onSetEq={(deck, band, val) => {
            void studio.setDeckEq(deck, band, val);
          }}
          onToggleEqKill={(deck, band) => {
            void studio.toggleDeckEqKill(deck, band);
          }}
          onSetFilter={(deck, val) => {
            void studio.setDeckFilter(deck, val);
          }}
          onSetFader={(deck, val) => {
            void studio.setDeckFader(deck, val);
          }}
          onSetCrossfader={(val) => {
            void studio.setCrossfaderValue(val);
          }}
          onSetMasterGain={(val) => {
            void studio.setMasterGainValue(val);
          }}
        />

        <DeckPanel
          deckId="B"
          isActive={studio.activeDeck === "B"}
          deckState={studio.decks.B}
          telemetry={studio.telemetryUi.deckB}
          keyNotation={studio.keyNotation}
          onFocus={() => {
            studio.setActiveDeck("B");
          }}
          onPlayPause={() => {
            void studio.togglePlayPause("B");
          }}
          onCue={(pressed) => {
            void studio.triggerDeckCue("B", pressed);
          }}
          onSync={() => {
            void studio.syncDeck("B");
          }}
          onSyncPhase={() => {
            void studio.syncDeckPhase("B");
          }}
          onToggleKeyLock={(enabled) => {
            void studio.setDeckKeyLock("B", enabled);
          }}
          onSetQuantize={(enabled, res) => {
            void studio.setQuantize("B", enabled, res);
          }}
          onSetPitchRate={(rate) => {
            void studio.setDeckPitchRate("B", rate);
          }}
          onSetPitchRange={(range) => {
            studio.setDeckPitchRange("B", range);
          }}
          onBeatJump={(beats) => {
            void studio.beatJump("B", beats);
          }}
          onSetBeatLoop={(num, den) => {
            void studio.setBeatLoop("B", num, den);
          }}
          onExitLoop={() => {
            void studio.exitLoop("B");
          }}
          onTriggerHotCue={(slot) => {
            void studio.triggerHotCue("B", slot);
          }}
          onDeleteHotCue={(slot) => {
            void studio.deleteHotCue("B", slot);
          }}
        />
      </div>

      {/* Bottom Collection Workspace: Playlist Tree | Virtualized Library | Cue/Grid Inspector */}
      <main className={`workspace-row ${showInspector ? "with-inspector" : "no-inspector"}`}>
        <PlaylistSidebar
          playlists={studio.playlists}
          totalTrackCount={studio.totalTrackCount}
          selectedPlaylistId={studio.selectedPlaylistId}
          selectedTrackId={studio.selectedTrackDetail?.track.id ?? null}
          onSelectPlaylist={studio.setSelectedPlaylistId}
          onCreatePlaylist={studio.createPlaylistNode}
          onDeletePlaylist={studio.deletePlaylistNode}
          onAddTrackToPlaylist={studio.addTrackToPlaylist}
        />

        <LibraryTable
          tracks={studio.tracks}
          totalCount={studio.totalTrackCount}
          loading={studio.libraryLoading}
          searchQuery={studio.searchQuery}
          onSearchChange={studio.setSearchQuery}
          sortSpecs={studio.sortSpecs}
          onToggleSort={studio.toggleSortColumn}
          keyNotation={studio.keyNotation}
          selectedTrackId={studio.selectedTrackDetail?.track.id ?? null}
          isPlaylistView={studio.selectedPlaylistId !== null}
          onSelectTrack={(trackId) => {
            void studio.selectTrackById(trackId);
          }}
          onLoadDeck={(deck, trackId) => {
            void studio.loadTrackToDeck(deck, trackId);
          }}
          onRemoveFromPlaylist={(trackId) => {
            void studio.removeTrackFromSelectedPlaylist(trackId);
          }}
        />

        {showInspector && (
          <CueInspector
            selectedDetail={studio.selectedTrackDetail}
            selectedMir={studio.selectedTrackMir}
            deckADetail={studio.decks.A.detail}
            deckAMir={studio.decks.A.mir}
            deckBDetail={studio.decks.B.detail}
            deckBMir={studio.decks.B.mir}
            telemetry={studio.telemetryUi}
            onUpsertCue={studio.upsertTrackCue}
            onDeleteCue={studio.deleteTrackCue}
            onEditBeatGrid={studio.editTrackBeatGrid}
            onSetTrackBarOne={studio.reanchorTrackBarOne}
            onSeekDeck={studio.seekDeckFrame}
          />
        )}
      </main>

      {studio.audition.showBakeModal && (
        <BakeCuesModal
          profile={studio.audition.bakeProfile}
          preview={studio.audition.bakePreview}
          result={studio.audition.bakeResult}
          loading={studio.audition.bakeLoading}
          error={studio.audition.bakeError}
          onChangeProfile={(prof) => {
            void studio.audition.changeBakeProfile(prof);
          }}
          onConfirm={(req) => {
            void studio.audition.confirmBake(req);
          }}
          onClose={studio.audition.closeBakeModal}
        />
      )}

      {showImport && (
        <ImportModal
          client={client}
          onClose={() => {
            setShowImport(false);
          }}
          onImported={studio.refreshLibrary}
        />
      )}

      {showSync && (
        <SyncManagerModal
          client={client}
          playlists={studio.playlists}
          onClose={() => {
            setShowSync(false);
          }}
        />
      )}
    </div>
  );
}
