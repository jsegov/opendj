import { AlertTriangle, CheckCircle2, HardDrive, RefreshCw, Usb, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  ExportPhaseDto,
  ExportPreviewDto,
  ExportProgressEvent,
  ExportRequestDto,
  ExportSummaryDto,
  FlashProfileDto,
  PlaylistDto,
  PlaylistLimitPolicyDto,
  ReconcilePolicyDto,
  VolumeInfoDto,
} from "../bindings";
import type { OpenDjClient } from "../ipc/client";
import { formatBytes } from "../utils/music";

interface SyncManagerModalProps {
  readonly client: OpenDjClient;
  readonly playlists: readonly PlaylistDto[];
  readonly onClose: () => void;
}

interface FlatPlaylist {
  readonly id: number;
  readonly name: string;
  readonly trackCount: number;
  readonly pathLabel: string;
}

function flattenLeafPlaylists(nodes: readonly PlaylistDto[], prefix = ""): FlatPlaylist[] {
  const result: FlatPlaylist[] = [];
  for (const node of nodes) {
    const label = prefix.length > 0 ? `${prefix} / ${node.name}` : node.name;
    if (node.is_folder) {
      result.push(...flattenLeafPlaylists(node.children, label));
    } else {
      result.push({
        id: node.id,
        name: node.name,
        trackCount: node.track_count,
        pathLabel: label,
      });
    }
  }
  return result;
}

const EXPORT_PHASES: readonly { readonly id: ExportPhaseDto; readonly label: string }[] = [
  { id: "scanning_and_diffing", label: "Prep" },
  { id: "copying_audio", label: "Audio" },
  { id: "writing_anlz", label: "ANLZ" },
  { id: "writing_artwork", label: "Artwork" },
  { id: "writing_databases", label: "DB" },
  { id: "final_sync", label: "Sync" },
];

function phaseRank(phase: ExportPhaseDto): number {
  switch (phase) {
    case "scanning_and_diffing":
    case "deleting_orphans":
      return 0;
    case "copying_audio":
      return 1;
    case "writing_anlz":
      return 2;
    case "writing_artwork":
      return 3;
    case "writing_databases":
      return 4;
    case "final_sync":
      return 5;
    case "completed":
      return 6;
  }
}

export function SyncManagerModal({ client, playlists, onClose }: SyncManagerModalProps) {
  const leafPlaylists = useMemo(() => flattenLeafPlaylists(playlists), [playlists]);

  const [volumes, setVolumes] = useState<readonly VolumeInfoDto[]>([]);
  const knownVolumePathsRef = useRef<ReadonlySet<string>>(new Set());
  const [selectedRoot, setSelectedRoot] = useState<string>("");
  const [selectedPlaylistNames, setSelectedPlaylistNames] = useState<ReadonlySet<string>>(
    () => new Set(leafPlaylists.map((p) => p.name)),
  );
  const [limitPolicy, setLimitPolicy] = useState<PlaylistLimitPolicyDto>("auto_split");
  const [reconcilePolicy, setReconcilePolicy] = useState<ReconcilePolicyDto>("merge_existing");
  const [flashProfile, setFlashProfile] = useState<FlashProfileDto>("usb3_fat32");

  const [preview, setPreview] = useState<ExportPreviewDto | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [progress, setProgress] = useState<ExportProgressEvent | null>(null);
  const [summary, setSummary] = useState<ExportSummaryDto | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadVolumes = useCallback(async (): Promise<void> => {
    try {
      const list = await client.listMountedVolumes();
      const nextPaths = new Set(list.map((v) => v.mount_path));
      const prevAutoPaths = knownVolumePathsRef.current;
      knownVolumePathsRef.current = nextPaths;
      setVolumes(list);
      setSelectedRoot((prev) => {
        if (prev.length === 0) {
          return list[0]?.mount_path ?? "";
        }
        // If a previously auto-detected USB was unplugged, switch to the next mounted drive or clear.
        if (prevAutoPaths.has(prev) && !nextPaths.has(prev)) {
          return list[0]?.mount_path ?? "";
        }
        return prev;
      });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [client]);

  useEffect(() => {
    void loadVolumes();
  }, [loadVolumes]);

  const buildRequest = useCallback((): ExportRequestDto => {
    const names = Array.from(selectedPlaylistNames);
    return {
      target_root: selectedRoot,
      playlist_names: names,
      playlist_limit_policy: limitPolicy,
      reconcile_policy: reconcilePolicy,
      flash_profile: flashProfile,
      device_name: "OPENDJ",
      dj_username: "OpenDJ",
    };
  }, [flashProfile, limitPolicy, reconcilePolicy, selectedPlaylistNames, selectedRoot]);

  // Live non-destructive manifest diff preview whenever drive, playlists, or policies change
  useEffect(() => {
    if (selectedRoot.trim().length === 0) {
      setPreview(null);
      return;
    }
    let active = true;
    setPreviewLoading(true);
    setError(null);

    void client
      .previewUsbExport(buildRequest())
      .then((res) => {
        if (active) {
          setPreview(res);
          setPreviewLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setPreviewLoading(false);
          setError(err instanceof Error ? err.message : String(err));
        }
      });

    return () => {
      active = false;
    };
  }, [buildRequest, client, selectedRoot]);

  const togglePlaylist = (name: string): void => {
    setSelectedPlaylistNames((prev) => {
      const next = new Set(prev);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      return next;
    });
  };

  const handleRunExport = async (): Promise<void> => {
    if (selectedRoot.trim().length === 0) {
      setError("Select a target USB drive or folder before syncing.");
      return;
    }
    setExporting(true);
    setSummary(null);
    setError(null);
    setProgress(null);

    try {
      const result = await client.runUsbExport(buildRequest(), (ev) => {
        setProgress(ev);
      });
      setSummary(result);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const progressPct =
    progress !== null && progress.bytes_total > 0
      ? Math.min(100, Math.round((progress.bytes_written / progress.bytes_total) * 100))
      : progress?.phase === "completed"
        ? 100
        : 0;

  const activeRank = progress !== null ? phaseRank(progress.phase) : -1;

  return (
    <dialog open className="modal-backdrop" aria-modal="true" aria-label="USB Sync Manager">
      <div className="modal-card modal-lg" data-testid="sync-manager-modal">
        <div className="modal-header">
          <div className="modal-title-group">
            <Usb size={18} />
            <h2>USB Sync Manager · 10× DeviceSQL Exporter</h2>
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close USB Sync Manager"
            onClick={onClose}
          >
            <X size={16} />
          </button>
        </div>

        <div className="modal-body sync-layout">
          {error !== null && <div className="banner banner-error">{error}</div>}

          <div className="sync-columns">
            {/* Left Column: Volumes + Playlists */}
            <div className="sync-col">
              <div className="sync-block">
                <div className="sync-block-head">
                  <span className="section-tag">1. TARGET USB VOLUME</span>
                  <button
                    type="button"
                    className="icon-btn"
                    title="Rescan mounted drives"
                    aria-label="Rescan mounted drives"
                    onClick={() => {
                      void loadVolumes();
                    }}
                  >
                    <RefreshCw size={13} />
                  </button>
                </div>

                <div className="volume-list">
                  {volumes.map((vol) => {
                    const isSelected = selectedRoot === vol.mount_path;
                    const usedPct =
                      vol.total_bytes > 0
                        ? Math.round(((vol.total_bytes - vol.free_bytes) / vol.total_bytes) * 100)
                        : 0;
                    return (
                      <button
                        key={vol.mount_path}
                        type="button"
                        className={`volume-card ${isSelected ? "selected" : ""}`}
                        data-testid={`volume-card-${vol.name}`}
                        onClick={() => {
                          setSelectedRoot(vol.mount_path);
                        }}
                      >
                        <div className="volume-top">
                          <span className="volume-name">
                            <HardDrive size={14} /> {vol.name}
                          </span>
                          <span className="mono-tiny">
                            {formatBytes(vol.free_bytes)} free / {formatBytes(vol.total_bytes)}
                          </span>
                        </div>
                        <div className="volume-bar">
                          <div
                            className="volume-bar-used"
                            style={{ width: `${String(usedPct)}%` }}
                          />
                        </div>
                        <div className="volume-badges">
                          {vol.has_opendsync_manifest ? (
                            <span className="badge badge-green">
                              opendsync.manifest ({String(vol.manifest_track_count ?? 0)} tracks)
                            </span>
                          ) : vol.has_export_pdb ? (
                            <span className="badge badge-amber">
                              Existing export.pdb (Reconcile)
                            </span>
                          ) : (
                            <span className="badge badge-slate">Fresh USB Drive</span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                  {volumes.length === 0 && (
                    <div className="inspector-empty-small">
                      No external USB drives mounted. Enter or browse a custom destination path
                      below.
                    </div>
                  )}
                </div>

                <div className="input-with-btn">
                  <input
                    type="text"
                    className="studio-input mono"
                    aria-label="Custom USB Target Path"
                    placeholder="/Volumes/PIONEER_USB"
                    value={selectedRoot}
                    onChange={(e) => {
                      setSelectedRoot(e.target.value);
                    }}
                  />
                  <button
                    type="button"
                    className="btn-ghost btn-xs"
                    onClick={() => {
                      void client.pickDirectory("Select USB Export Root").then((picked) => {
                        if (picked !== null) setSelectedRoot(picked);
                      });
                    }}
                  >
                    Browse…
                  </button>
                </div>
              </div>

              <div className="sync-block">
                <div className="sync-block-head">
                  <span className="section-tag">2. PLAYLISTS TO SYNC</span>
                  <div className="header-actions">
                    <button
                      type="button"
                      className="btn-ghost btn-xs"
                      onClick={() => {
                        setSelectedPlaylistNames(new Set(leafPlaylists.map((p) => p.name)));
                      }}
                    >
                      All
                    </button>
                    <button
                      type="button"
                      className="btn-ghost btn-xs"
                      onClick={() => {
                        setSelectedPlaylistNames(new Set());
                      }}
                    >
                      None
                    </button>
                  </div>
                </div>

                <div className="playlist-check-list">
                  {leafPlaylists.map((pl) => {
                    const checked = selectedPlaylistNames.has(pl.name);
                    const oversized = pl.trackCount > 1000;
                    return (
                      <label key={pl.id} className="playlist-check-row">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => {
                            togglePlaylist(pl.name);
                          }}
                        />
                        <span className="playlist-check-name">{pl.pathLabel}</span>
                        <span className={`tree-count ${oversized ? "oversized" : ""}`}>
                          {pl.trackCount.toLocaleString()}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Right Column: Options + Manifest Diff Preview + Phased Progress */}
            <div className="sync-col">
              <div className="sync-block">
                <span className="section-tag">3. SYNC POLICIES</span>
                <div className="policy-grid">
                  <label className="policy-field">
                    <span>Flash Profile</span>
                    <select
                      className="studio-select"
                      aria-label="Flash Profile"
                      value={flashProfile}
                      onChange={(e) => {
                        setFlashProfile(e.target.value as FlashProfileDto);
                      }}
                    >
                      <option value="usb3_fat32">USB 3.0 FAT32 (Sequential Q=1)</option>
                      <option value="high_speed_ssd">High-Speed SSD (Parallel Q=4)</option>
                    </select>
                  </label>

                  <label className="policy-field">
                    <span>&gt;1,000-Track Playlist Policy</span>
                    <select
                      className="studio-select"
                      aria-label="Playlist Limit Policy"
                      value={limitPolicy}
                      onChange={(e) => {
                        setLimitPolicy(e.target.value as PlaylistLimitPolicyDto);
                      }}
                    >
                      <option value="auto_split">Auto-Split (Part 1, Part 2…)</option>
                      <option value="block">Block Export (&gt;1,000 tracks)</option>
                    </select>
                  </label>

                  <label className="policy-field">
                    <span>Existing export.pdb Policy</span>
                    <select
                      className="studio-select"
                      aria-label="Reconcile Policy"
                      value={reconcilePolicy}
                      onChange={(e) => {
                        setReconcilePolicy(e.target.value as ReconcilePolicyDto);
                      }}
                    >
                      <option value="merge_existing">Merge &amp; Preserve Existing Tracks</option>
                      <option value="clean_sync">Clean Sync (Replace Stale Files)</option>
                    </select>
                  </label>
                </div>
              </div>

              {/* Manifest Diff Preview & >1,000-track Warnings */}
              <div className="sync-block">
                <div className="sync-block-head">
                  <span className="section-tag">4. MANIFEST DIFF PREVIEW</span>
                  {preview !== null && (
                    <span className="mono-chip">Diff {String(preview.diff_elapsed_ms)} ms</span>
                  )}
                </div>

                {previewLoading && (
                  <div className="inspector-empty-small">Computing manifest diff…</div>
                )}

                {preview !== null && (
                  <>
                    {preview.warnings.map((warn, idx) => {
                      if (warn.kind === "playlist_split") {
                        return (
                          <div
                            key={`split-${String(idx)}`}
                            className="banner banner-warning"
                            data-testid="playlist-split-warning"
                          >
                            <AlertTriangle size={15} />
                            <div>
                              <strong>
                                Playlist &ldquo;{warn.original_name}&rdquo; has{" "}
                                {warn.track_count.toLocaleString()} tracks (&gt;1,000 CDJ DeviceSQL
                                cap)
                              </strong>
                              <div className="banner-sub">
                                Auto-split into: {warn.parts.join(" · ")}
                              </div>
                            </div>
                          </div>
                        );
                      }
                      if (warn.kind === "existing_pdb_reconciled") {
                        return (
                          <div key={`pdb-${String(idx)}`} className="banner banner-info">
                            <AlertTriangle size={15} />
                            <div>
                              Existing <code>export.pdb</code> detected (
                              {String(warn.existing_tracks)} tracks) — policy:{" "}
                              <strong>{warn.policy}</strong> (preserving{" "}
                              {String(warn.preserved_tracks)}).
                            </div>
                          </div>
                        );
                      }
                      return null;
                    })}

                    <div className="metric-grid" data-testid="export-diff-metrics">
                      <div className="metric-card">
                        <span className="metric-label">Copy Audio</span>
                        <span className="metric-val">{String(preview.audio_to_copy)}</span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Unchanged (0 B)</span>
                        <span className="metric-val val-green">
                          {String(preview.unchanged_tracks)}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">ANLZ / Art</span>
                        <span className="metric-val">
                          {String(preview.anlz_to_write)} / {String(preview.artwork_to_write)}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Orphans Del</span>
                        <span className="metric-val val-amber">
                          {String(preview.files_to_delete)}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Write Delta</span>
                        <span className="metric-val">
                          {formatBytes(preview.estimated_bytes_to_write)}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Playlists Out</span>
                        <span className="metric-val">{String(preview.exported_playlists)}</span>
                      </div>
                    </div>
                  </>
                )}
              </div>

              {/* Phased Progress Bar */}
              {(progress !== null || summary !== null) && (
                <div className="progress-panel" data-testid="usb-export-progress">
                  <div className="phase-stepper">
                    {EXPORT_PHASES.map((step, idx) => {
                      const stateClass =
                        activeRank > idx
                          ? "phase-done"
                          : activeRank === idx
                            ? "phase-active"
                            : "phase-pending";
                      return (
                        <span key={step.id} className={`phase-pill ${stateClass}`}>
                          {step.label}
                        </span>
                      );
                    })}
                  </div>

                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${String(summary !== null ? 100 : progressPct)}%` }}
                    />
                  </div>

                  {progress !== null && (
                    <div className="progress-detail">
                      <span>{progress.phase_label}</span>
                      <span className="mono" data-testid="export-throughput">
                        {progress.throughput_mb_per_sec.toFixed(1)} MB/s ·{" "}
                        {formatBytes(progress.bytes_written)} / {formatBytes(progress.bytes_total)}
                      </span>
                    </div>
                  )}

                  {summary !== null && (
                    <div className="banner banner-success" data-testid="usb-export-complete">
                      <CheckCircle2 size={15} />
                      <div>
                        Synced {summary.total_tracks.toLocaleString()} tracks (
                        {String(summary.exported_playlists)} playlists) in{" "}
                        {String(summary.total_elapsed_ms)} ms · PDB in{" "}
                        {String(summary.pdb_build_elapsed_ms)} ms ·{" "}
                        {summary.throughput_mb_per_sec.toFixed(1)} MB/s avg.
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="modal-footer-inline">
                <button type="button" className="btn-ghost" onClick={onClose}>
                  Close
                </button>
                <button
                  type="button"
                  className="btn-primary"
                  data-testid="start-usb-export-btn"
                  disabled={exporting || selectedRoot.trim().length === 0}
                  onClick={() => {
                    void handleRunExport();
                  }}
                >
                  <Usb size={14} />
                  <span>{exporting ? "Syncing USB…" : "Sync to USB"}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </dialog>
  );
}
