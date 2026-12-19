import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDown, ArrowUp, Search, Trash2, X } from "lucide-react";
import { useRef } from "react";
import type { DeckIdDto, SortSpecDto, TrackDto, TrackSortColumnDto } from "../bindings";
import {
  type KeyNotationMode,
  formatBpm,
  formatDurationMs,
  formatLufs,
  formatMusicalKey,
  getKeyAccentColor,
} from "../utils/music";

interface LibraryTableProps {
  readonly tracks: readonly TrackDto[];
  readonly totalCount: number;
  readonly loading: boolean;
  readonly searchQuery: string;
  readonly onSearchChange: (value: string) => void;
  readonly sortSpecs: readonly SortSpecDto[];
  readonly onToggleSort: (column: TrackSortColumnDto, multi: boolean) => void;
  readonly keyNotation: KeyNotationMode;
  readonly selectedTrackId: number | null;
  readonly isPlaylistView: boolean;
  readonly onSelectTrack: (trackId: number) => void;
  readonly onLoadDeck: (deck: DeckIdDto, trackId: number) => void;
  readonly onRemoveFromPlaylist: (trackId: number) => void;
}

interface ColumnDef {
  readonly key: TrackSortColumnDto | "lufs" | "actions";
  readonly label: string;
  readonly sortable: boolean;
  readonly sortCol?: TrackSortColumnDto;
  readonly className: string;
}

const COLUMNS: readonly ColumnDef[] = [
  { key: "title", label: "Title", sortable: true, sortCol: "title", className: "col-title" },
  { key: "artist", label: "Artist", sortable: true, sortCol: "artist", className: "col-artist" },
  { key: "album", label: "Album", sortable: true, sortCol: "album", className: "col-album" },
  { key: "bpm", label: "BPM", sortable: true, sortCol: "bpm", className: "col-bpm" },
  { key: "key", label: "Key", sortable: true, sortCol: "key", className: "col-key" },
  { key: "rating", label: "Rating", sortable: true, sortCol: "rating", className: "col-rating" },
  {
    key: "duration",
    label: "Time",
    sortable: true,
    sortCol: "duration",
    className: "col-duration",
  },
  { key: "lufs", label: "Loudness", sortable: false, className: "col-lufs" },
  { key: "actions", label: "Load", sortable: false, className: "col-actions" },
];

const ROW_HEIGHT = 32;

export function LibraryTable({
  tracks,
  totalCount,
  loading,
  searchQuery,
  onSearchChange,
  sortSpecs,
  onToggleSort,
  keyNotation,
  selectedTrackId,
  isPlaylistView,
  onSelectTrack,
  onLoadDeck,
  onRemoveFromPlaylist,
}: LibraryTableProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const virtualizer = useVirtualizer({
    count: tracks.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 10,
    initialRect: { width: 960, height: 420 },
  });

  const virtualItems = virtualizer.getVirtualItems();

  const getSortInfo = (
    col: TrackSortColumnDto,
  ): { direction: "asc" | "desc"; rank: number } | null => {
    const idx = sortSpecs.findIndex((s) => s.column === col);
    if (idx < 0) {
      return null;
    }
    const spec = sortSpecs[idx];
    if (spec === undefined) {
      return null;
    }
    return { direction: spec.direction, rank: idx + 1 };
  };

  return (
    <section className="library-pane" aria-label="Track Library">
      <div className="library-toolbar">
        <div className="search-box">
          <Search size={14} className="search-icon" />
          <input
            type="search"
            className="search-input"
            aria-label="Search library tracks"
            placeholder="Instant FTS5 search: title, artist, album, genre, key..."
            value={searchQuery}
            onChange={(e) => {
              onSearchChange(e.target.value);
            }}
          />
          {searchQuery.length > 0 && (
            <button
              type="button"
              className="search-clear"
              aria-label="Clear search"
              onClick={() => {
                onSearchChange("");
              }}
            >
              <X size={13} />
            </button>
          )}
        </div>

        <div className="library-meta">
          <span className="mono-chip" data-testid="library-track-count">
            {loading ? "Loading..." : `${totalCount.toLocaleString()} tracks`}
          </span>
          <span className="hint-text">Shift+Click header for multi-sort</span>
        </div>
      </div>

      {/* Table Header */}
      <div className="library-header-row">
        {COLUMNS.map((col) => {
          const sortInfo =
            col.sortable && col.sortCol !== undefined ? getSortInfo(col.sortCol) : null;
          return (
            <div key={col.key} className={`lib-th ${col.className}`}>
              {col.sortable && col.sortCol !== undefined ? (
                <button
                  type="button"
                  className={`sort-header-btn ${sortInfo !== null ? "is-sorted" : ""}`}
                  onClick={(e) => {
                    if (col.sortCol !== undefined) {
                      onToggleSort(col.sortCol, e.shiftKey);
                    }
                  }}
                >
                  <span>{col.label}</span>
                  {sortInfo !== null && (
                    <span className="sort-indicator">
                      {sortInfo.direction === "asc" ? (
                        <ArrowUp size={11} />
                      ) : (
                        <ArrowDown size={11} />
                      )}
                      {sortSpecs.length > 1 && (
                        <span className="sort-rank">{String(sortInfo.rank)}</span>
                      )}
                    </span>
                  )}
                </button>
              ) : (
                <span>{col.label}</span>
              )}
            </div>
          );
        })}
      </div>

      {/* Virtualized Rows Container */}
      <div
        ref={scrollRef}
        className="library-scroll-container"
        data-testid="library-virtual-scroll"
      >
        {tracks.length === 0 && !loading ? (
          <div className="library-empty">
            {searchQuery.trim().length === 0 && !isPlaylistView
              ? "No tracks yet — drag & drop audio files, folders, or rekordbox.xml anywhere on this window, or click Import."
              : "No tracks match the current filter."}
          </div>
        ) : (
          <div
            className="library-virtual-canvas"
            style={{
              height: `${String(virtualizer.getTotalSize())}px`,
              position: "relative",
              width: "100%",
            }}
          >
            {virtualItems.map((vItem) => {
              const track = tracks[vItem.index];
              if (track === undefined) {
                return null;
              }
              const isSelected = selectedTrackId === track.id;
              const keyLabel = formatMusicalKey(track.key_camelot, track.key_classic, keyNotation);
              const keyAccent = getKeyAccentColor(track.key_camelot);

              return (
                <div
                  key={track.id}
                  data-testid="library-row"
                  className={`library-row ${isSelected ? "selected" : ""} ${vItem.index % 2 === 1 ? "striped" : ""}`}
                  style={{
                    position: "absolute",
                    top: 0,
                    left: 0,
                    width: "100%",
                    height: `${String(vItem.size)}px`,
                    transform: `translateY(${String(vItem.start)}px)`,
                  }}
                  onClick={() => {
                    onSelectTrack(track.id);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      onSelectTrack(track.id);
                    }
                  }}
                  onDoubleClick={() => {
                    onLoadDeck("A", track.id);
                  }}
                >
                  <div className="lib-td col-title" title={track.title}>
                    {track.title}
                  </div>
                  <div className="lib-td col-artist" title={track.artist}>
                    {track.artist}
                  </div>
                  <div className="lib-td col-album" title={track.album ?? ""}>
                    {track.album ?? "—"}
                  </div>
                  <div className="lib-td col-bpm mono">{formatBpm(track.bpm)}</div>
                  <div className="lib-td col-key">
                    <span className="table-key-pill" style={{ color: keyAccent }}>
                      {keyLabel}
                    </span>
                  </div>
                  <div className="lib-td col-rating" aria-label={`${String(track.rating)} stars`}>
                    {"★".repeat(Math.max(0, Math.min(5, track.rating)))}
                    <span className="star-dim">
                      {"★".repeat(Math.max(0, 5 - Math.min(5, track.rating)))}
                    </span>
                  </div>
                  <div className="lib-td col-duration mono">
                    {formatDurationMs(track.duration_ms)}
                  </div>
                  <div className="lib-td col-lufs mono">{formatLufs(track.lufs)}</div>
                  <div className="lib-td col-actions">
                    <button
                      type="button"
                      className="load-btn load-a"
                      aria-label={`Load ${track.title} to Deck A`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onLoadDeck("A", track.id);
                      }}
                    >
                      A
                    </button>
                    <button
                      type="button"
                      className="load-btn load-b"
                      aria-label={`Load ${track.title} to Deck B`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onLoadDeck("B", track.id);
                      }}
                    >
                      B
                    </button>
                    {isPlaylistView && (
                      <button
                        type="button"
                        className="icon-btn danger"
                        title="Remove from playlist"
                        aria-label={`Remove ${track.title} from playlist`}
                        onClick={(e) => {
                          e.stopPropagation();
                          onRemoveFromPlaylist(track.id);
                        }}
                      >
                        <Trash2 size={11} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
