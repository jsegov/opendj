import {
  ChevronDown,
  ChevronRight,
  Folder,
  FolderPlus,
  Library,
  ListMusic,
  Plus,
  Trash2,
} from "lucide-react";
import { type SyntheticEvent, useState } from "react";
import type { PlaylistDto } from "../bindings";

interface PlaylistSidebarProps {
  readonly playlists: readonly PlaylistDto[];
  readonly totalTrackCount: number;
  readonly selectedPlaylistId: number | null;
  readonly selectedTrackId: number | null;
  readonly onSelectPlaylist: (id: number | null) => void;
  readonly onCreatePlaylist: (
    parentId: number | null,
    name: string,
    isFolder: boolean,
  ) => Promise<void>;
  readonly onDeletePlaylist: (playlistId: number) => Promise<void>;
  readonly onAddTrackToPlaylist: (playlistId: number, trackId: number) => Promise<void>;
}

export function PlaylistSidebar({
  playlists,
  totalTrackCount,
  selectedPlaylistId,
  selectedTrackId,
  onSelectPlaylist,
  onCreatePlaylist,
  onDeletePlaylist,
  onAddTrackToPlaylist,
}: PlaylistSidebarProps) {
  const [expandedIds, setExpandedIds] = useState<ReadonlySet<number>>(() => new Set([1]));
  const [creatingKind, setCreatingKind] = useState<"playlist" | "folder" | null>(null);
  const [newName, setNewName] = useState<string>("");

  const toggleExpand = (id: number): void => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const handleCreateSubmit = async (event: SyntheticEvent): Promise<void> => {
    event.preventDefault();
    const trimmed = newName.trim();
    if (trimmed.length === 0 || creatingKind === null) {
      return;
    }
    await onCreatePlaylist(null, trimmed, creatingKind === "folder");
    setNewName("");
    setCreatingKind(null);
  };

  const renderNode = (node: PlaylistDto, depth: number) => {
    const isExpanded = expandedIds.has(node.id);
    const isSelected = selectedPlaylistId === node.id;
    const isOversized = !node.is_folder && node.track_count > 1000;

    return (
      <div key={node.id} className="tree-branch">
        <div
          className={`tree-row ${isSelected ? "selected" : ""}`}
          style={{ paddingLeft: `${String(10 + depth * 14)}px` }}
        >
          {node.is_folder ? (
            <button
              type="button"
              className="tree-chevron"
              aria-label={isExpanded ? `Collapse ${node.name}` : `Expand ${node.name}`}
              onClick={() => {
                toggleExpand(node.id);
              }}
            >
              {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            </button>
          ) : (
            <span className="tree-chevron-spacer" />
          )}

          <button
            type="button"
            className="tree-label-btn"
            onClick={() => {
              if (node.is_folder) {
                toggleExpand(node.id);
              } else {
                onSelectPlaylist(node.id);
              }
            }}
          >
            {node.is_folder ? <Folder size={13} /> : <ListMusic size={13} />}
            <span className="tree-name" title={node.name}>
              {node.name}
            </span>
          </button>

          <span
            className={`tree-count ${isOversized ? "oversized" : ""}`}
            title={
              isOversized
                ? "Exceeds 1,000 tracks — auto-split on DeviceSQL USB export"
                : `${String(node.track_count)} tracks`
            }
          >
            {String(node.track_count)}
          </span>

          {!node.is_folder && selectedTrackId !== null && (
            <button
              type="button"
              className="tree-action-btn"
              title={`Add selected track to ${node.name}`}
              aria-label={`Add selected track to ${node.name}`}
              onClick={() => {
                void onAddTrackToPlaylist(node.id, selectedTrackId);
              }}
            >
              <Plus size={12} />
            </button>
          )}

          <button
            type="button"
            className="tree-action-btn danger"
            title={`Delete ${node.name}`}
            aria-label={`Delete ${node.name}`}
            onClick={() => {
              void onDeletePlaylist(node.id);
            }}
          >
            <Trash2 size={11} />
          </button>
        </div>

        {node.is_folder && isExpanded && node.children.length > 0 && (
          <div className="tree-children">
            {node.children.map((child) => renderNode(child, depth + 1))}
          </div>
        )}
      </div>
    );
  };

  return (
    <aside className="playlist-sidebar" aria-label="Playlists and Folders">
      <div className="panel-header">
        <span className="section-tag">COLLECTION</span>
        <div className="header-actions">
          <button
            type="button"
            className="icon-btn"
            title="New Playlist"
            aria-label="New Playlist"
            onClick={() => {
              setCreatingKind("playlist");
            }}
          >
            <Plus size={13} />
          </button>
          <button
            type="button"
            className="icon-btn"
            title="New Folder"
            aria-label="New Folder"
            onClick={() => {
              setCreatingKind("folder");
            }}
          >
            <FolderPlus size={13} />
          </button>
        </div>
      </div>

      {creatingKind !== null && (
        <form
          className="inline-create-form"
          onSubmit={(e) => {
            void handleCreateSubmit(e);
          }}
        >
          <input
            type="text"
            className="studio-input"
            placeholder={creatingKind === "folder" ? "Folder name..." : "Playlist name..."}
            value={newName}
            onChange={(e) => {
              setNewName(e.target.value);
            }}
          />
          <div className="inline-create-btns">
            <button type="submit" className="btn-primary btn-xs">
              Create
            </button>
            <button
              type="button"
              className="btn-ghost btn-xs"
              onClick={() => {
                setCreatingKind(null);
                setNewName("");
              }}
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      <div className="tree-list">
        <div className={`tree-row ${selectedPlaylistId === null ? "selected" : ""}`}>
          <span className="tree-chevron-spacer" />
          <button
            type="button"
            className="tree-label-btn"
            onClick={() => {
              onSelectPlaylist(null);
            }}
          >
            <Library size={13} />
            <span className="tree-name">All Tracks</span>
          </button>
          <span className="tree-count">{String(totalTrackCount)}</span>
        </div>

        <div className="tree-divider">PLAYLISTS</div>
        {playlists.map((node) => renderNode(node, 0))}
      </div>
    </aside>
  );
}
