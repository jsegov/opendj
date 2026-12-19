import { FileCode2, FolderInput, FolderOpen, X } from "lucide-react";
import { useEffect, useState } from "react";
import type {
  AnalysisProgressEvent,
  BeatAnalysisModeDto,
  FolderImportStartDto,
  ImportSummaryDto,
} from "../bindings";
import type { OpenDjClient } from "../ipc/client";

interface ImportModalProps {
  readonly client: OpenDjClient;
  readonly onClose: () => void;
  readonly onImported: () => Promise<void>;
}

export function ImportModal({ client, onClose, onImported }: ImportModalProps) {
  const [tab, setTab] = useState<"folder" | "xml">("folder");
  const [folderPath, setFolderPath] = useState<string>(
    client.isNativeTauri ? "" : "/Music/OpenDJ/Incoming_Promos",
  );
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [beatMode, setBeatMode] = useState<BeatAnalysisModeDto>("normal");
  const [xmlPath, setXmlPath] = useState<string>(
    client.isNativeTauri ? "" : "/Music/OpenDJ/rekordbox.xml",
  );

  const [folderStart, setFolderStart] = useState<FolderImportStartDto | null>(null);
  const [progress, setProgress] = useState<AnalysisProgressEvent | null>(null);
  const [xmlSummary, setXmlSummary] = useState<ImportSummaryDto | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;

    void client
      .onAnalysisProgress((event) => {
        if (!active) return;
        setProgress(event);
        if (
          event.status === "completed" ||
          event.status === "cancelled" ||
          event.status === "failed"
        ) {
          setBusy(false);
          if (event.status === "completed") {
            void onImported();
          }
        }
      })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      });

    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [client, onImported]);

  const handleBrowseFolder = async (): Promise<void> => {
    const picked = await client.pickDirectory("Select Audio Folder to Analyze");
    if (picked !== null) {
      setSelectedFiles([]);
      setFolderPath(picked);
    }
  };

  const handleBrowseFiles = async (): Promise<void> => {
    const picked = await client.pickAudioFiles();
    if (picked !== null && picked.length > 0) {
      setSelectedFiles(picked);
      setFolderPath(
        picked.length === 1 ? (picked[0] ?? "") : `${String(picked.length)} audio files selected`,
      );
    }
  };

  const handleStartFolderImport = async (): Promise<void> => {
    const trimmed = folderPath.trim();
    if (selectedFiles.length === 0 && trimmed.length === 0) {
      setError("Please select audio files, a folder, or drop music onto the OpenDJ window.");
      return;
    }
    setError(null);
    setBusy(true);
    setProgress(null);
    try {
      const started =
        selectedFiles.length > 0
          ? await client.importPaths(selectedFiles, beatMode)
          : await client.importFolder(trimmed, beatMode);
      setFolderStart(started);
      if (started.queued_new === 0 && started.queued_modified === 0) {
        setBusy(false);
      }
    } catch (err: unknown) {
      setBusy(false);
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCancelAnalysis = async (): Promise<void> => {
    try {
      await client.cancelAnalysis();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleBrowseXml = async (): Promise<void> => {
    const picked = await client.pickXmlFile();
    if (picked !== null) {
      setXmlPath(picked);
    }
  };

  const handleImportXml = async (): Promise<void> => {
    const trimmed = xmlPath.trim();
    if (trimmed.length === 0) {
      setError("Please specify a rekordbox.xml file path.");
      return;
    }
    setError(null);
    setBusy(true);
    setXmlSummary(null);
    try {
      const summary = await client.importRekordboxXml(trimmed);
      setXmlSummary(summary);
      await onImported();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const pct =
    progress !== null && progress.total > 0
      ? Math.min(100, Math.round((progress.completed / progress.total) * 100))
      : 0;

  return (
    <dialog open className="modal-backdrop" aria-modal="true" aria-label="Import Music Library">
      <div className="modal-card modal-md" data-testid="import-modal">
        <div className="modal-header">
          <div className="modal-title-group">
            <FolderInput size={17} />
            <h2>Import Music &amp; Analysis</h2>
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close Import Modal"
            onClick={onClose}
          >
            <X size={16} />
          </button>
        </div>

        <div className="modal-tabs">
          <button
            type="button"
            className={`modal-tab ${tab === "folder" ? "active" : ""}`}
            onClick={() => {
              setTab("folder");
              setError(null);
            }}
          >
            <FolderOpen size={14} />
            <span>Folder / Audio Analysis</span>
          </button>
          <button
            type="button"
            className={`modal-tab ${tab === "xml" ? "active" : ""}`}
            onClick={() => {
              setTab("xml");
              setError(null);
            }}
          >
            <FileCode2 size={14} />
            <span>rekordbox.xml Migration</span>
          </button>
        </div>

        <div className="modal-body">
          {error !== null && <div className="banner banner-error">{error}</div>}

          {tab === "folder" ? (
            <div className="import-section">
              <label className="field-label" htmlFor="import-folder-input">
                Source Folder or Audio Files (or drag &amp; drop anywhere on the window)
              </label>
              <div className="input-with-btn">
                <input
                  id="import-folder-input"
                  type="text"
                  className="studio-input"
                  placeholder="/Users/you/Music/DJ Tracks"
                  value={folderPath}
                  onChange={(e) => {
                    setSelectedFiles([]);
                    setFolderPath(e.target.value);
                  }}
                />
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    void handleBrowseFiles();
                  }}
                >
                  Files…
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    void handleBrowseFolder();
                  }}
                >
                  Folder…
                </button>
              </div>

              <div className="field-row">
                <span className="field-label">Beatgrid Analysis Mode</span>
                <div className="segmented-group">
                  <button
                    type="button"
                    className={`seg-btn ${beatMode === "normal" ? "active" : ""}`}
                    onClick={() => {
                      setBeatMode("normal");
                    }}
                  >
                    Normal (Constant BPM)
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${beatMode === "dynamic" ? "active" : ""}`}
                    onClick={() => {
                      setBeatMode("dynamic");
                    }}
                  >
                    Dynamic (Variable Tempo)
                  </button>
                </div>
              </div>

              {folderStart !== null && (
                <div className="metric-grid">
                  <div className="metric-card">
                    <span className="metric-label">New</span>
                    <span className="metric-val">{String(folderStart.queued_new)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Modified</span>
                    <span className="metric-val">{String(folderStart.queued_modified)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Unchanged</span>
                    <span className="metric-val">{String(folderStart.skipped_unchanged)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Ignored</span>
                    <span className="metric-val">{String(folderStart.ignored_files)}</span>
                  </div>
                </div>
              )}

              {progress !== null && (
                <div className="progress-panel" data-testid="analysis-progress-panel">
                  <div className="progress-head">
                    <span className="status-pill">{progress.status.toUpperCase()}</span>
                    <span className="mono-chip">
                      {String(progress.completed)} / {String(progress.total)} ({String(pct)}%)
                    </span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${String(pct)}%` }} />
                  </div>
                  <div className="progress-detail">
                    <span>
                      {progress.current_file ?? progress.message ?? "Processing audio stream..."}
                    </span>
                    <span className="mono">
                      ✓ {String(progress.succeeded)} · ✕ {String(progress.failed)}
                    </span>
                  </div>
                </div>
              )}

              <div className="modal-footer-inline">
                {busy ? (
                  <button
                    type="button"
                    className="btn-danger"
                    onClick={() => {
                      void handleCancelAnalysis();
                    }}
                  >
                    Cancel Analysis
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => {
                      void handleStartFolderImport();
                    }}
                  >
                    Scan &amp; Analyze Folder
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="import-section">
              <label className="field-label" htmlFor="import-xml-input">
                rekordbox.xml Collection Export File
              </label>
              <div className="input-with-btn">
                <input
                  id="import-xml-input"
                  type="text"
                  className="studio-input"
                  placeholder="/Users/you/Documents/rekordbox.xml"
                  value={xmlPath}
                  onChange={(e) => {
                    setXmlPath(e.target.value);
                  }}
                />
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    void handleBrowseXml();
                  }}
                >
                  Browse XML…
                </button>
              </div>

              {xmlSummary !== null && (
                <div className="metric-grid" data-testid="xml-import-summary">
                  <div className="metric-card">
                    <span className="metric-label">Imported</span>
                    <span className="metric-val">{String(xmlSummary.tracks_imported)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Updated</span>
                    <span className="metric-val">{String(xmlSummary.tracks_updated)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Beatgrids</span>
                    <span className="metric-val">{String(xmlSummary.beat_grids_imported)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Cues &amp; Loops</span>
                    <span className="metric-val">{String(xmlSummary.cues_imported)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Playlists</span>
                    <span className="metric-val">{String(xmlSummary.playlists_created)}</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Linked Entries</span>
                    <span className="metric-val">{String(xmlSummary.playlist_entries_linked)}</span>
                  </div>
                </div>
              )}

              <div className="modal-footer-inline">
                <button
                  type="button"
                  className="btn-primary"
                  disabled={busy}
                  onClick={() => {
                    void handleImportXml();
                  }}
                >
                  {busy ? "Importing XML..." : "Import rekordbox.xml"}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </dialog>
  );
}
