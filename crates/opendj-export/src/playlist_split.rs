//! Playlist >1,000-track auto-splitter for legacy `DeviceSQL` (`export.pdb`).
//!
//! Legacy Pioneer CDJ/XDJ `export.pdb` enforces a hard maximum of `1,000` tracks per playlist
//! (`LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS`). Under the default [`PlaylistLimitPolicy::AutoSplit`],
//! oversized playlists are deterministically split into `"<Name> (Part 1)"`, `"<Name> (Part 2)"`,
//! ... while preserving folder hierarchy and emitting [`ExportWarning::PlaylistSplit`].

use opendj_core::{LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS, PlaylistNode};

use crate::error::{ExportError, ExportWarning, PlaylistLimitPolicy, Result};

/// Result of validating and splitting a playlist tree against the legacy `DeviceSQL` track cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPlaylistResult {
    /// Transformed playlist tree where every leaf playlist satisfies `track_ids.len() <= limit`.
    pub nodes: Vec<PlaylistNode>,
    /// Structured [`ExportWarning::PlaylistSplit`] warnings emitted for each split playlist.
    pub warnings: Vec<ExportWarning>,
}

/// Validates and optionally auto-splits every leaf playlist in `nodes` exceeding `max_tracks`
/// (normally [`LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS`] = `1,000`).
///
/// # Errors
/// Returns [`ExportError::InvalidConfig`] if `max_tracks == 0`, or
/// [`ExportError::PlaylistLimitExceeded`] if `policy == PlaylistLimitPolicy::Block` and any
/// playlist exceeds `max_tracks`.
pub fn split_oversized_playlists(
    nodes: &[PlaylistNode],
    policy: PlaylistLimitPolicy,
    max_tracks: usize,
) -> Result<SplitPlaylistResult> {
    if max_tracks == 0 {
        return Err(ExportError::InvalidConfig(
            "max_tracks_per_playlist must be >= 1".to_owned(),
        ));
    }

    let mut next_id = find_max_node_id(nodes).saturating_add(1).max(1);
    let mut warnings = Vec::new();
    let transformed = process_nodes(nodes, policy, max_tracks, &mut next_id, &mut warnings)?;

    Ok(SplitPlaylistResult {
        nodes: transformed,
        warnings,
    })
}

/// Convenience wrapper using [`LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS`] (`1,000`).
///
/// # Errors
/// Returns [`ExportError::PlaylistLimitExceeded`] under [`PlaylistLimitPolicy::Block`].
pub fn split_for_legacy_devicesql(
    nodes: &[PlaylistNode],
    policy: PlaylistLimitPolicy,
) -> Result<SplitPlaylistResult> {
    split_oversized_playlists(nodes, policy, LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS)
}

fn find_max_node_id(nodes: &[PlaylistNode]) -> u32 {
    let mut max_id = 0_u32;
    for node in nodes {
        max_id = max_id.max(node.id());
        if let PlaylistNode::Folder { children, .. } = node {
            max_id = max_id.max(find_max_node_id(children));
        }
    }
    max_id
}

fn process_nodes(
    nodes: &[PlaylistNode],
    policy: PlaylistLimitPolicy,
    max_tracks: usize,
    next_id: &mut u32,
    warnings: &mut Vec<ExportWarning>,
) -> Result<Vec<PlaylistNode>> {
    let mut out = Vec::with_capacity(nodes.len());

    for node in nodes {
        match node {
            PlaylistNode::Folder { id, name, children } => {
                let processed_children =
                    process_nodes(children, policy, max_tracks, next_id, warnings)?;
                out.push(PlaylistNode::Folder {
                    id: *id,
                    name: name.clone(),
                    children: processed_children,
                });
            }
            PlaylistNode::Playlist {
                id,
                name,
                track_ids,
            } => {
                if track_ids.len() <= max_tracks {
                    out.push(node.clone());
                    continue;
                }

                match policy {
                    PlaylistLimitPolicy::Block => {
                        return Err(ExportError::PlaylistLimitExceeded {
                            playlist_name: name.clone(),
                            track_count: track_ids.len(),
                            limit: max_tracks,
                        });
                    }
                    PlaylistLimitPolicy::AutoSplit => {
                        let mut part_names = Vec::new();
                        for (chunk_idx, chunk) in track_ids.chunks(max_tracks).enumerate() {
                            let part_num = chunk_idx + 1;
                            let part_name = format!("{name} (Part {part_num})");
                            let part_id = if chunk_idx == 0 {
                                *id
                            } else {
                                let allocated = *next_id;
                                *next_id = next_id.saturating_add(1);
                                allocated
                            };
                            part_names.push(part_name.clone());
                            out.push(PlaylistNode::Playlist {
                                id: part_id,
                                name: part_name,
                                track_ids: chunk.to_vec(),
                            });
                        }
                        warnings.push(ExportWarning::PlaylistSplit {
                            original_name: name.clone(),
                            track_count: track_ids.len(),
                            parts: part_names,
                        });
                    }
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use opendj_core::TrackId;

    use super::*;

    fn make_track_ids(count: usize) -> Vec<TrackId> {
        (1..=count)
            .map(|i| TrackId::from_u64(u64::try_from(i).unwrap_or(0)))
            .collect()
    }

    #[test]
    fn playlists_within_limit_pass_through_unchanged() {
        let tree = vec![PlaylistNode::Playlist {
            id: 10,
            name: "Warmup".to_owned(),
            track_ids: make_track_ids(1_000),
        }];

        let res = split_for_legacy_devicesql(&tree, PlaylistLimitPolicy::AutoSplit);
        assert!(res.is_ok());
        if let Ok(split) = res {
            assert_eq!(split.nodes, tree);
            assert_eq!(split.warnings.len(), 0);
        }
    }

    #[test]
    fn oversized_playlist_auto_splits_with_warning_and_unique_ids() {
        let tree = vec![PlaylistNode::Folder {
            id: 1,
            name: "Festivals".to_owned(),
            children: vec![
                PlaylistNode::Playlist {
                    id: 2,
                    name: "Mega Crate".to_owned(),
                    track_ids: make_track_ids(2_250),
                },
                PlaylistNode::Playlist {
                    id: 3,
                    name: "Small Set".to_owned(),
                    track_ids: make_track_ids(25),
                },
            ],
        }];

        let res = split_for_legacy_devicesql(&tree, PlaylistLimitPolicy::AutoSplit);
        assert!(res.is_ok());
        if let Ok(split) = res {
            assert_eq!(split.warnings.len(), 1);
            assert_eq!(
                split.warnings[0],
                ExportWarning::PlaylistSplit {
                    original_name: "Mega Crate".to_owned(),
                    track_count: 2_250,
                    parts: vec![
                        "Mega Crate (Part 1)".to_owned(),
                        "Mega Crate (Part 2)".to_owned(),
                        "Mega Crate (Part 3)".to_owned(),
                    ],
                }
            );

            assert_eq!(split.nodes.len(), 1);
            if let PlaylistNode::Folder { children, .. } = &split.nodes[0] {
                assert_eq!(children.len(), 4);
                assert_eq!(children[0].name(), "Mega Crate (Part 1)");
                assert_eq!(children[0].track_count(), 1_000);
                assert_eq!(children[1].name(), "Mega Crate (Part 2)");
                assert_eq!(children[1].track_count(), 1_000);
                assert_eq!(children[2].name(), "Mega Crate (Part 3)");
                assert_eq!(children[2].track_count(), 250);
                assert_eq!(children[3].name(), "Small Set");
                assert_eq!(children[3].track_count(), 25);

                // Verify all generated node IDs across the tree are distinct.
                let mut ids = HashSet::new();
                assert!(ids.insert(split.nodes[0].id()));
                for child in children {
                    assert!(ids.insert(child.id()));
                }
            } else {
                unreachable!("expected Folder");
            }
        }
    }

    #[test]
    fn block_policy_rejects_oversized_playlist() {
        let tree = vec![PlaylistNode::Playlist {
            id: 1,
            name: "Too Big".to_owned(),
            track_ids: make_track_ids(1_001),
        }];

        let res = split_for_legacy_devicesql(&tree, PlaylistLimitPolicy::Block);
        assert!(matches!(
            res,
            Err(ExportError::PlaylistLimitExceeded {
                ref playlist_name,
                track_count: 1_001,
                limit: 1_000,
            }) if playlist_name == "Too Big"
        ));
    }

    #[test]
    fn zero_limit_returns_invalid_config() {
        let res = split_oversized_playlists(&[], PlaylistLimitPolicy::AutoSplit, 0);
        assert!(matches!(res, Err(ExportError::InvalidConfig(_))));
    }
}
