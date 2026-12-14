//! Criterion benchmark for high-speed in-RAM `DeviceSQL` `export.pdb` assembly and parsing.
//!
//! Target budget: 10,000-track `export.pdb` assembly in **< 150 ms**.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use opendj_formats::paths::{build_contents_path, legacy_artwork_path, usbanlz_dat_path};
use opendj_formats::pdb::{
    AlbumRow, ArtistRow, ArtworkRow, ColumnRow, ExportPdb, GenreRow, KeyRow, LabelRow,
    PlaylistEntryRow, PlaylistTreeRow, PropertyRow, TrackRow,
};

struct SyntheticLookups {
    genres: Vec<GenreRow>,
    artists: Vec<ArtistRow>,
    albums: Vec<AlbumRow>,
    labels: Vec<LabelRow>,
    keys: Vec<KeyRow>,
    artwork: Vec<ArtworkRow>,
}

fn build_synthetic_lookups(track_count: u32) -> SyntheticLookups {
    let artist_count = (track_count / 10).max(1);
    let album_count = (track_count / 12).max(1);
    let artwork_count = (track_count / 8).max(1);

    let genres = (1..=32_u32)
        .map(|id| GenreRow {
            id,
            name: format!("Electronic Genre {id:02}"),
        })
        .collect();

    let artists = (1..=artist_count)
        .map(|id| ArtistRow {
            id,
            name: if id % 17 == 0 {
                format!("Artiste \u{00c9}lectronique {id:04}")
            } else {
                format!("Artist Name {id:04}")
            },
        })
        .collect();

    let albums = (1..=album_count)
        .map(|id| AlbumRow {
            id,
            artist_id: (id % artist_count) + 1,
            unknown1: 0,
            unknown2: 0,
            name: format!("Club Release Vol. {id:04}"),
        })
        .collect();

    let labels = (1..=128_u32)
        .map(|id| LabelRow {
            id,
            name: format!("Imprint Records {id:03}"),
        })
        .collect();

    let keys = (1..=24_u32)
        .map(|id| KeyRow {
            id,
            id2: id,
            name: format!(
                "{:02}{}",
                ((id - 1) / 2) + 1,
                if id % 2 == 1 { 'A' } else { 'B' }
            ),
        })
        .collect();

    let artwork = (1..=artwork_count)
        .map(|id| ArtworkRow {
            id,
            path: legacy_artwork_path(id),
        })
        .collect();

    SyntheticLookups {
        genres,
        artists,
        albums,
        labels,
        keys,
        artwork,
    }
}

fn build_synthetic_tracks(track_count: u32, lookups: &SyntheticLookups) -> Vec<TrackRow> {
    let artist_count = u32::try_from(lookups.artists.len()).unwrap_or(1);
    let album_count = u32::try_from(lookups.albums.len()).unwrap_or(1);
    let genre_count = u32::try_from(lookups.genres.len()).unwrap_or(1);
    let label_count = u32::try_from(lookups.labels.len()).unwrap_or(1);
    let key_count = u32::try_from(lookups.keys.len()).unwrap_or(1);
    let artwork_count = u32::try_from(lookups.artwork.len()).unwrap_or(1);

    let mut tracks = Vec::with_capacity(track_count as usize);
    for id in 1..=track_count {
        let artist_id = (id % artist_count) + 1;
        let album_id = (id % album_count) + 1;
        let artist_name = &lookups.artists[(artist_id - 1) as usize].name;
        let album_name = &lookups.albums[(album_id - 1) as usize].name;
        let filename = format!("Track_{id:05}_Extended_Mix.aiff");
        let file_path = build_contents_path(Some(artist_name), Some(album_name), &filename);
        let analyze_path = usbanlz_dat_path(&file_path);

        tracks.push(TrackRow {
            id,
            artist_id,
            album_id,
            genre_id: (id % genre_count) + 1,
            label_id: (id % label_count) + 1,
            key_id: (id % key_count) + 1,
            artwork_id: (id % artwork_count) + 1,
            tempo: 12_000 + (id % 1_600),
            duration: 300 + u16::try_from(id % 240).unwrap_or(0),
            bitrate: 1411,
            sample_rate: 44_100,
            sample_depth: 16,
            file_size: 45_000_000 + id * 128,
            track_number: (id % 12) + 1,
            year: 2026,
            rating: u8::try_from(id % 6).unwrap_or(0),
            color_id: u8::try_from(id % 9).unwrap_or(0),
            file_type: 12,
            isrc: if id % 3 == 0 {
                format!("USOPD26{id:05}")
            } else {
                String::new()
            },
            unknown_string_2: "2".to_owned(),
            unknown_string_3: "2".to_owned(),
            date_added: "2026-04-28".to_owned(),
            release_date: "2026-03-15".to_owned(),
            analyze_date: "2026-04-28".to_owned(),
            analyze_path,
            title: format!("Synthetic Track #{id:05} (Extended Mix)"),
            filename,
            file_path,
            ..TrackRow::default()
        });
    }
    tracks
}

fn build_synthetic_playlists(track_count: u32) -> (Vec<PlaylistTreeRow>, Vec<PlaylistEntryRow>) {
    // 10 playlists × 1,000 tracks (max legacy DeviceSQL cap) = 10,000 playlist entries.
    let playlist_count = track_count.div_ceil(1_000);
    let playlist_tree = (1..=playlist_count)
        .map(|p| PlaylistTreeRow {
            parent_id: 0,
            unknown: 0,
            sort_order: p - 1,
            id: p,
            is_folder: false,
            name: format!("Set Playlist {p:02}"),
        })
        .collect();

    let playlist_entries = (1..=track_count)
        .map(|id| PlaylistEntryRow {
            entry_index: ((id - 1) % 1_000) + 1,
            track_id: id,
            playlist_id: ((id - 1) / 1_000) + 1,
        })
        .collect();

    (playlist_tree, playlist_entries)
}

fn default_bench_columns() -> Vec<ColumnRow> {
    vec![
        ColumnRow {
            id: 1,
            sort_key: 0x0080,
            name: "\u{FFFA}GENRE\u{FFFB}".to_owned(),
        },
        ColumnRow {
            id: 2,
            sort_key: 0x0081,
            name: "\u{FFFA}ARTIST\u{FFFB}".to_owned(),
        },
        ColumnRow {
            id: 3,
            sort_key: 0x0082,
            name: "\u{FFFA}ALBUM\u{FFFB}".to_owned(),
        },
        ColumnRow {
            id: 4,
            sort_key: 0x0083,
            name: "\u{FFFA}TRACK\u{FFFB}".to_owned(),
        },
    ]
}

fn build_synthetic_library(track_count: u32) -> ExportPdb {
    let lookups = build_synthetic_lookups(track_count);
    let tracks = build_synthetic_tracks(track_count, &lookups);
    let (playlist_tree, playlist_entries) = build_synthetic_playlists(track_count);

    ExportPdb {
        sequence: 1,
        tracks,
        genres: lookups.genres,
        artists: lookups.artists,
        albums: lookups.albums,
        labels: lookups.labels,
        keys: lookups.keys,
        colors: ExportPdb::default_colors(),
        playlist_tree,
        playlist_entries,
        artwork: lookups.artwork,
        columns: default_bench_columns(),
        properties: vec![PropertyRow {
            number_of_contents: track_count,
            background_color: 0,
            date_created: "2026-04-28".to_owned(),
            db_version: "1000".to_owned(),
            device_name: "OPENDJ-BENCH".to_owned(),
        }],
        ..ExportPdb::default()
    }
}

fn bench_export_pdb_10k(c: &mut Criterion) {
    let library = build_synthetic_library(10_000);
    let encoded_once = library.to_bytes().ok();

    let mut group = c.benchmark_group("devicesql_pdb_10k");
    group.sample_size(20);
    group.throughput(Throughput::Elements(10_000));

    group.bench_function("build_in_ram_10k_tracks", |b| {
        b.iter(|| {
            let res = black_box(&library).to_bytes();
            black_box(res)
        });
    });

    if let Some(ref bytes) = encoded_once {
        group.bench_function("parse_10k_tracks", |b| {
            b.iter(|| {
                let res = ExportPdb::from_bytes(black_box(bytes.as_slice()));
                black_box(res)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_export_pdb_10k);
criterion_main!(benches);
