//! Hierarchical playlist tree domain types (`PlaylistNode`).

use serde::{Deserialize, Serialize};

use crate::TrackId;

/// Maximum tracks per playlist supported by legacy `DeviceSQL` (`export.pdb`).
///
/// Playlists exceeding this limit require warning and auto-splitting on USB export.
pub const LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS: usize = 1_000;

/// Node in a hierarchical DJ playlist tree (nested folders and ordered track playlists).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlaylistNode {
    /// Container folder holding child folders and/or playlists.
    Folder {
        /// Unique folder identifier.
        id: u32,
        /// Folder display name.
        name: String,
        /// Ordered child nodes.
        children: Vec<Self>,
    },
    /// Leaf playlist containing an ordered list of track IDs.
    Playlist {
        /// Unique playlist identifier.
        id: u32,
        /// Playlist display name.
        name: String,
        /// Ordered track identifiers.
        track_ids: Vec<TrackId>,
    },
}

impl PlaylistNode {
    /// Returns this node's numeric identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self {
            Self::Folder { id, .. } | Self::Playlist { id, .. } => *id,
        }
    }

    /// Returns this node's display name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Folder { name, .. } | Self::Playlist { name, .. } => name,
        }
    }

    /// Returns `true` if this node is a [`Self::Folder`].
    #[must_use]
    pub const fn is_folder(&self) -> bool {
        matches!(self, Self::Folder { .. })
    }

    /// Returns the total track reference count under this node (recursively for folders).
    #[must_use]
    pub fn track_count(&self) -> usize {
        match self {
            Self::Playlist { track_ids, .. } => track_ids.len(),
            Self::Folder { children, .. } => children.iter().map(Self::track_count).sum(),
        }
    }

    /// Returns `true` if this node is a leaf playlist exceeding [`LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS`].
    #[must_use]
    pub fn exceeds_devicesql_limit(&self) -> bool {
        match self {
            Self::Playlist { track_ids, .. } => {
                track_ids.len() > LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS
            }
            Self::Folder { .. } => false,
        }
    }

    /// Collects `(id, name, track_count)` for every leaf playlist in this subtree that exceeds
    /// [`LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS`].
    #[must_use]
    pub fn find_oversized_playlists(&self) -> Vec<(u32, &str, usize)> {
        let mut out = Vec::new();
        self.collect_oversized(&mut out);
        out
    }

    fn collect_oversized<'a>(&'a self, out: &mut Vec<(u32, &'a str, usize)>) {
        match self {
            Self::Playlist {
                id,
                name,
                track_ids,
            } => {
                if track_ids.len() > LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS {
                    out.push((*id, name.as_str(), track_ids.len()));
                }
            }
            Self::Folder { children, .. } => {
                for child in children {
                    child.collect_oversized(out);
                }
            }
        }
    }
}
