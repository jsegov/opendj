import { Disc3, FolderInput, PanelRight, Usb, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { CueInspector } from "./components/CueInspector";
import { DeckPanel } from "./components/DeckPanel";
import { ImportModal } from "./components/ImportModal";
import { LibraryTable } from "./components/LibraryTable";
import { MixerStrip } from "./components/MixerStrip";
import { PlaylistSidebar } from "./components/PlaylistSidebar";
import { StackedWaveforms } from "./components/StackedWaveforms";
import { SyncManagerModal } from "./components/SyncManagerModal";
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

  // Global Pro DJ Keyboard Shortcuts (Space / Q / W / 1–8 hot cues / Zoom +/-)
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (showImport || showSync) {
        if (event.key === "Escape") {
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

      {studio.statusMessage !== null && (
        <div className="status-toast" role="alert">
          <span>{studio.statusMessage}</span>
          <button
            type="button"
            className="icon-btn"
            aria-label="Dismiss message"
            onClick={studio.clearStatus}
          >
            <X size={13} />
          </button>
        </div>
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
      />

      {/* Performance Deck A | Center Isolator Mixer | Deck B */}
      <div className="performance-row">
        <DeckPanel
          deckId="A"
          isActive={studio.activeDeck === "A"}
          deckState={studio.decks.A}
          telemetry={studio.telemetryUi.deckA}
          keyNotation={studio.keyNotation}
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
          telemetry={studio.telemetryUi}
          crossfader={studio.crossfader}
          masterGainDb={studio.masterGainDb}
          onSetEq={(deck, band, val) => {
            void studio.setDeckEq(deck, band, val);
          }}
          onToggleEqKill={(deck, band) => {
            void studio.toggleDeckEqKill(deck, band);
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
            deckADetail={studio.decks.A.detail}
            deckBDetail={studio.decks.B.detail}
            telemetry={studio.telemetryUi}
            onUpsertCue={studio.upsertTrackCue}
            onDeleteCue={studio.deleteTrackCue}
            onEditBeatGrid={studio.editTrackBeatGrid}
          />
        )}
      </main>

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
