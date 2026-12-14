//! Criterion performance benchmarks verifying Phase 3 speedup budgets:
//! - 10,000-track `opendsync.manifest` serialize + deserialize + diff **< 35 ms**
//! - 10,000-track full in-RAM `export.pdb` + `exportExt.pdb` build + serialize **< 150 ms**

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use opendj_core::{KeyNotation, MusicalKey, PlaylistNode, TrackFileFormat, TrackId, TrackMetadata};
use opendj_export::{
    ANLZ_FLAG_DAT, ANLZ_FLAG_EX2, ANLZ_FLAG_EXT, ManifestTrackEntry, PdbBuildInput, PdbTrackInput,
    SyncManifest, build_device_databases, diff_manifest,
};

fn build_10k_manifest_entries(count: u32) -> Vec<ManifestTrackEntry> {
    (1..=count)
        .map(|i| ManifestTrackEntry {
            track_uuid: TrackId::from_u64(u64::from(i)),
            audio_xxhash64: 0xAA00_0000_0000_0000 + u64::from(i),
            meta_hash: 0xBB00_0000_0000_0000 + u64::from(i),
            cue_hash: 0xCC00_0000_0000_0000 + u64::from(i),
            anlz_hash: 0xDD00_0000_0000_0000 + u64::from(i),
            art_hash: 0xEE00_0000_0000_0000 + u64::from((i - 1) / 4 + 1),
            exported_audio_path: format!(
                "/Contents/Artist {:04}/Album {:04}/Track_{i:05}.mp3",
                (i - 1) % 800 + 1,
                (i - 1) % 2_000 + 1
            ),
            exported_anlz_dir: format!("/PIONEER/USBANLZ/P{:03X}/{:08X}", i % 128, i % 200_003),
            artwork_id: (i - 1) / 4 + 1,
            pdb_track_id: i,
            anlz_slot_index: 0,
            anlz_flags: ANLZ_FLAG_DAT | ANLZ_FLAG_EXT | ANLZ_FLAG_EX2,
        })
        .collect()
}

struct OwnedPdbTrackFixture {
    meta: TrackMetadata,
    filename: String,
    audio_path: String,
    analyze_dat_path: String,
    pdb_track_id: u32,
    artwork_id: u32,
}

fn build_10k_pdb_fixtures(count: u32) -> (Vec<OwnedPdbTrackFixture>, Vec<PlaylistNode>) {
    let mut fixtures = Vec::with_capacity(count as usize);
    for i in 1..=count {
        let artist_idx = (i - 1) % 800 + 1;
        let album_idx = (i - 1) % 2_000 + 1;
        let genre_idx = (i - 1) % 24 + 1;
        let label_idx = (i - 1) % 250 + 1;
        let art_id = (i - 1) / 4 + 1;
        let key_idx = u8::try_from((i - 1) % 24).unwrap_or(0);
        let key = MusicalKey::from_index(key_idx).ok();

        let filename = format!("track_{i:05}.mp3");
        let audio_path =
            format!("/Contents/Artist {artist_idx:04}/Album {album_idx:04}/{filename}");
        let analyze_dat_path = format!(
            "/PIONEER/USBANLZ/P{:03X}/{:08X}/ANLZ0000.DAT",
            i % 128,
            i % 200_003
        );

        let meta = TrackMetadata {
            id: TrackId::from_u64(u64::from(i)),
            numeric_id: Some(u64::from(i)),
            audio_hash: None,
            file_path: audio_path.clone(),
            file_format: if i % 5 == 0 {
                TrackFileFormat::Flac
            } else {
                TrackFileFormat::Mp3
            },
            file_size_bytes: 10_485_760,
            title: if i % 40 == 0 {
                format!("Caf\u{00e9} del Sol #{i:05}")
            } else {
                format!("Club Track {i:05}")
            },
            artist: format!("Artist {artist_idx:04}"),
            album: Some(format!("Album {album_idx:04}")),
            album_artist: None,
            remixer: None,
            composer: None,
            genre: Some(format!("Genre {genre_idx:02}")),
            label: Some(format!("Label {label_idx:03}")),
            comment: if i % 10 == 0 {
                Some("Peak hour".to_owned())
            } else {
                None
            },
            isrc: if i % 2 == 0 {
                Some(format!("GBOPD26{i:05}"))
            } else {
                None
            },
            track_number: Some(u16::try_from((i - 1) % 12 + 1).unwrap_or(1)),
            disc_number: Some(1),
            year: Some(2025),
            duration_ms: 330_000,
            sample_rate_hz: 44_100,
            channels: 2,
            bitrate_kbps: Some(320),
            bpm_x100: Some(12_000 + u16::try_from((i % 20) * 100).unwrap_or(0)),
            key,
            rating: u8::try_from(i % 6).unwrap_or(0),
            color_id: Some(u8::try_from(i % 9).unwrap_or(0)),
            play_count: i % 30,
            date_added: Some("2026-04-28".to_owned()),
            artwork_id: Some(art_id),
            disable_quantize: false,
            hot_cue_auto_load: true,
            analysis_data_path: Some(analyze_dat_path.clone()),
        };

        fixtures.push(OwnedPdbTrackFixture {
            meta,
            filename,
            audio_path,
            analyze_dat_path,
            pdb_track_id: i,
            artwork_id: art_id,
        });
    }

    // 20 playlists × 500 tracks = 10,000 playlist entries inside a folder.
    let mut children = Vec::with_capacity(20);
    for p in 0_u32..20 {
        let start = (p * 500) as usize;
        let end = ((p + 1) * 500).min(count) as usize;
        let track_ids = fixtures[start..end].iter().map(|f| f.meta.id).collect();
        children.push(PlaylistNode::Playlist {
            id: p + 2,
            name: format!("Set List {:02}", p + 1),
            track_ids,
        });
    }
    let playlists = vec![PlaylistNode::Folder {
        id: 1,
        name: "Tour 2026".to_owned(),
        children,
    }];

    (fixtures, playlists)
}

fn bench_manifest_10k_serialize_and_diff(c: &mut Criterion) {
    let prev_entries = build_10k_manifest_entries(10_000);
    let prev_manifest = SyncManifest::new(12, 1_750_000_000, 0x1122_3344, prev_entries.clone());

    // Realistic incremental delta: 50 cue edits, 20 deletions, 100 newly added tracks.
    let mut desired = prev_entries[20..].to_vec();
    for item in desired.iter_mut().take(50) {
        item.cue_hash ^= 0xDEAD_BEEF;
    }
    for extra in 10_001_u32..=10_100 {
        desired.push(ManifestTrackEntry {
            track_uuid: TrackId::from_u64(u64::from(extra)),
            audio_xxhash64: u64::from(extra),
            meta_hash: u64::from(extra),
            cue_hash: u64::from(extra),
            anlz_hash: u64::from(extra),
            art_hash: u64::from(extra),
            exported_audio_path: format!("/Contents/NewArtist/NewAlbum/Track_{extra}.mp3"),
            exported_anlz_dir: format!("/PIONEER/USBANLZ/P010/{extra:08X}"),
            artwork_id: 2_500 + (extra - 10_000),
            pdb_track_id: extra,
            anlz_slot_index: 0,
            anlz_flags: ANLZ_FLAG_DAT | ANLZ_FLAG_EXT | ANLZ_FLAG_EX2,
        });
    }

    // Pre-flight sanity verification outside timed loop.
    let sanity_bytes = prev_manifest.to_bytes();
    assert!(sanity_bytes.is_ok(), "10k manifest serialize failed");
    if let Ok(ref raw) = sanity_bytes {
        let reparsed = SyncManifest::from_bytes(raw);
        assert!(reparsed.is_ok(), "10k manifest deserialize failed");
        if let Ok(ref m) = reparsed {
            let sanity_diff = diff_manifest(Some(m), &desired, 0x5566_7788);
            assert_eq!(sanity_diff.unchanged_count, 9_930);
            assert_eq!(sanity_diff.anlz_to_write.len(), 150);
            assert_eq!(sanity_diff.audio_to_copy.len(), 100);
        }
    }

    let mut group = c.benchmark_group("manifest_10k");
    group.sample_size(20);

    group.bench_function("serialize_deserialize_and_diff_10k", |b| {
        b.iter(|| {
            let bytes = prev_manifest.to_bytes();
            let parsed = bytes.as_deref().map(SyncManifest::from_bytes);
            if let Ok(Ok(ref m)) = parsed {
                let diff = diff_manifest(Some(m), black_box(&desired), 0x5566_7788);
                black_box(diff);
            }
        });
    });

    group.bench_function("diff_only_10k", |b| {
        b.iter(|| {
            let diff = diff_manifest(
                Some(black_box(&prev_manifest)),
                black_box(&desired),
                0x5566_7788,
            );
            black_box(diff);
        });
    });

    group.finish();
}

fn bench_pdb_10k_build(c: &mut Criterion) {
    let (fixtures, playlists) = build_10k_pdb_fixtures(10_000);
    let track_inputs: Vec<PdbTrackInput<'_>> = fixtures
        .iter()
        .map(|f| PdbTrackInput {
            track_uuid: f.meta.id,
            pdb_track_id: f.pdb_track_id,
            metadata: &f.meta,
            exported_filename: &f.filename,
            exported_audio_path: &f.audio_path,
            analyze_dat_path: &f.analyze_dat_path,
            artwork_id: f.artwork_id,
            file_size_bytes: f.meta.file_size_bytes,
        })
        .collect();

    // Pre-flight sanity verification outside timed loop: confirm full 10,000-track PDB assembly succeeds.
    let sanity_dbs = build_device_databases(&PdbBuildInput {
        tracks: &track_inputs,
        playlists: &playlists,
        sequence: 42,
        device_name: "OPENDJ-10K",
        date_created: "2026-04-28",
        key_notation: KeyNotation::Classic,
        merge_base: None,
        merge_ext_base: None,
    });
    assert!(sanity_dbs.is_ok(), "10k PDB build failed: {sanity_dbs:?}");
    if let Ok(ref dbs) = sanity_dbs {
        assert_eq!(dbs.export_pdb.tracks.len(), 10_000);
        assert_eq!(dbs.export_pdb.playlist_entries.len(), 10_000);
        assert!(
            dbs.export_pdb_bytes.len() > 2_000_000,
            "unexpectedly small 10k export.pdb: {} bytes",
            dbs.export_pdb_bytes.len()
        );
    }

    let mut group = c.benchmark_group("pdb_10k");
    group.sample_size(15);

    group.bench_function("build_export_pdb_and_ext_10k", |b| {
        b.iter(|| {
            let built = build_device_databases(&PdbBuildInput {
                tracks: black_box(&track_inputs),
                playlists: black_box(&playlists),
                sequence: 42,
                device_name: "OPENDJ-10K",
                date_created: "2026-04-28",
                key_notation: KeyNotation::Classic,
                merge_base: None,
                merge_ext_base: None,
            });
            let _ = black_box(built);
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_manifest_10k_serialize_and_diff,
    bench_pdb_10k_build
);
criterion_main!(benches);
