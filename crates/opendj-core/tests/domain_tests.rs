//! Comprehensive unit & round-trip tests for `opendj-core` domain types.

use std::error::Error;
use std::str::FromStr;

use opendj_core::{
    AnalysisBundle, AudioHash, BeatAnalysisMode, BeatEntry, BeatGrid, CoreError, Cue, CueColor,
    CueKind, CueMpegInfo, CueSeekInfo, CueSlot, DEFAULT_PWVC, FlacSeekPoint,
    HOT_CUE_DEFAULT_COLOR_INDEX, HOT_CUE_EXTENDED_DEFAULT_COLOR_INDEX, KeyNotation,
    LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS, LOOP_DEFAULT_COLOR_INDEX, LoopFraction, LoudnessInfo,
    MemoryCueColor, MusicalKey, PVBR_ENTRY_COUNT, PWAV_COLUMNS, PWV2_COLUMNS, PWV4_COLUMNS,
    PWV6_COLUMNS, PhraseEntry, PhraseMood, PlaylistNode, REKORDBOX_KIND_UNSET, SeekTable,
    SongStructure, TrackFileFormat, TrackId, TrackMetadata, VocalPresence, WaveformSet,
};

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn musical_key_all_24_entries_match_rekordbox_table_and_roundtrip() -> TestResult {
    // Exact table from MusicKey::keyNameStr (rekordbox 7.2.14.0323)
    #[allow(clippy::type_complexity)]
    let expected: [(u8, &str, &str, &str, Option<&str>, &str); 24] = [
        (0, "1A", "01A", "Abm", Some("G#m"), "6m"),
        (1, "1B", "01B", "B", Some("Cb"), "6d"),
        (2, "2A", "02A", "Ebm", Some("D#m"), "7m"),
        (3, "2B", "02B", "F#", Some("Gb"), "7d"),
        (4, "3A", "03A", "Bbm", Some("A#m"), "8m"),
        (5, "3B", "03B", "Db", Some("C#"), "8d"),
        (6, "4A", "04A", "Fm", None, "9m"),
        (7, "4B", "04B", "Ab", Some("G#"), "9d"),
        (8, "5A", "05A", "Cm", None, "10m"),
        (9, "5B", "05B", "Eb", Some("D#"), "10d"),
        (10, "6A", "06A", "Gm", None, "11m"),
        (11, "6B", "06B", "Bb", Some("A#"), "11d"),
        (12, "7A", "07A", "Dm", None, "12m"),
        (13, "7B", "07B", "F", None, "12d"),
        (14, "8A", "08A", "Am", None, "1m"),
        (15, "8B", "08B", "C", None, "1d"),
        (16, "9A", "09A", "Em", None, "2m"),
        (17, "9B", "09B", "G", None, "2d"),
        (18, "10A", "10A", "Bm", None, "3m"),
        (19, "10B", "10B", "D", None, "3d"),
        (20, "11A", "11A", "F#m", Some("Gbm"), "4m"),
        (21, "11B", "11B", "A", None, "4d"),
        (22, "12A", "12A", "Dbm", Some("C#m"), "5m"),
        (23, "12B", "12B", "E", None, "5d"),
    ];

    assert_eq!(MusicalKey::ALL.len(), 24);

    for (idx, camelot, padded, classic, enharmonic, open_key) in expected {
        let key = MusicalKey::from_index(idx)?;
        assert_eq!(key, MusicalKey::ALL[usize::from(idx)]);
        assert_eq!(key.index(), idx);
        assert_eq!(u8::from(key), idx);
        assert_eq!(MusicalKey::try_from(idx)?, key);

        assert_eq!(key.camelot(), camelot);
        assert_eq!(key.camelot_padded(), padded);
        assert_eq!(key.classic(), classic);
        assert_eq!(key.enharmonic(), enharmonic);
        assert_eq!(key.open_key(), open_key);

        assert_eq!(key.format(KeyNotation::Camelot), camelot);
        assert_eq!(key.format(KeyNotation::CamelotPadded), padded);
        assert_eq!(key.format(KeyNotation::Classic), classic);
        assert_eq!(key.format(KeyNotation::OpenKey), open_key);
        assert_eq!(key.to_string(), camelot);

        // Round-trip parsing from every notation + lowercase + padded whitespace
        assert_eq!(MusicalKey::parse(camelot)?, key);
        assert_eq!(MusicalKey::from_str(&camelot.to_lowercase())?, key);
        assert_eq!(MusicalKey::parse(padded)?, key);
        assert_eq!(MusicalKey::parse(&format!("  {classic}  "))?, key);
        assert_eq!(MusicalKey::parse(open_key)?, key);
        if let Some(alt) = enharmonic {
            assert_eq!(MusicalKey::parse(alt)?, key);
            assert_eq!(MusicalKey::parse(&alt.to_lowercase())?, key);
        }

        // Minor / major parity & relative key involution
        assert_eq!(key.is_minor(), idx.is_multiple_of(2));
        assert_eq!(key.is_major(), !key.is_minor());
        assert_eq!(key.camelot_number(), idx / 2 + 1);
        assert_eq!(key.relative().relative(), key);
        assert_eq!(key.relative().camelot_number(), key.camelot_number());
        assert_ne!(key.relative().is_minor(), key.is_minor());
    }

    // Unicode accidental normalization & padded OpenKey
    assert_eq!(MusicalKey::parse("A♭m")?, MusicalKey::Abm);
    assert_eq!(MusicalKey::parse("F♯")?, MusicalKey::Fs);
    assert_eq!(MusicalKey::parse("C♯m")?, MusicalKey::Dbm);
    assert_eq!(MusicalKey::parse("01m")?, MusicalKey::Am);
    assert_eq!(MusicalKey::parse("06d")?, MusicalKey::B);

    // Invalid inputs
    assert_eq!(
        MusicalKey::from_index(24),
        Err(CoreError::InvalidKeyIndex(24))
    );
    assert_eq!(
        MusicalKey::from_index(255),
        Err(CoreError::InvalidKeyIndex(255))
    );
    assert!(matches!(
        MusicalKey::parse(""),
        Err(CoreError::UnknownMusicalKey(_))
    ));
    assert!(matches!(
        MusicalKey::parse("13A"),
        Err(CoreError::UnknownMusicalKey(_))
    ));
    assert!(matches!(
        MusicalKey::parse("H#m"),
        Err(CoreError::UnknownMusicalKey(_))
    ));

    Ok(())
}

#[test]
fn musical_key_camelot_harmonic_compatibility() {
    // Same key, relative, and ±1 wrap-around (12A <-> 1A)
    assert!(MusicalKey::Dbm.is_harmonic_compatible(MusicalKey::Dbm)); // 12A == 12A
    assert!(MusicalKey::Dbm.is_harmonic_compatible(MusicalKey::E)); // 12A <-> 12B
    assert!(MusicalKey::Dbm.is_harmonic_compatible(MusicalKey::Fsm)); // 12A <-> 11A
    assert!(MusicalKey::Dbm.is_harmonic_compatible(MusicalKey::Abm)); // 12A <-> 1A
    assert!(!MusicalKey::Dbm.is_harmonic_compatible(MusicalKey::B)); // 12A vs 1B
    assert!(!MusicalKey::Dbm.is_harmonic_compatible(MusicalKey::Ebm)); // 12A vs 2A
}

#[test]
fn cue_kind_preserves_rekordbox_active_loop_gap_at_kind_4() -> TestResult {
    // Memory cues: Kind 0 and legacy -1
    assert_eq!(CueKind::from_rekordbox_kind(0)?, CueKind::MemoryCue);
    assert_eq!(CueKind::from_rekordbox_kind(-1)?, CueKind::MemoryCue);
    assert_eq!(CueKind::MemoryCue.to_rekordbox_kind(), 0);
    assert_eq!(CueKind::MemoryCue.anlz_hot_cue_number(), 0);
    assert_eq!(CueKind::MemoryCue.pcpt_status(), 0);
    assert_eq!(CueKind::MemoryCue.slot(), CueSlot::Memory);
    assert!(!CueKind::MemoryCue.is_active_loop());
    assert!(!CueKind::MemoryCue.is_dat_hot_cue());

    // Active Loop occupies Kind == 4!
    let active = CueKind::from_rekordbox_kind(4)?;
    assert_eq!(active, CueKind::MemoryActiveLoop);
    assert_eq!(active.to_rekordbox_kind(), 4);
    assert_eq!(active.anlz_hot_cue_number(), 0);
    assert_eq!(active.pcpt_status(), 4);
    assert_eq!(active.slot(), CueSlot::Memory);
    assert!(active.is_active_loop());
    assert_eq!(CueKind::from_pcpt(0, 4)?, CueKind::MemoryActiveLoop);
    assert_eq!(CueKind::from_pcpt(0, 0)?, CueKind::MemoryCue);

    // Hot Cues A..C -> Kind 1..3 -> anlz hot_cue 1..3 (.DAT PCOB)
    for idx in 0_u8..=2 {
        let kind = i32::from(idx) + 1;
        let parsed = CueKind::from_rekordbox_kind(kind)?;
        assert_eq!(parsed, CueKind::HotCue(idx));
        assert_eq!(parsed.to_rekordbox_kind(), kind);
        assert_eq!(parsed.anlz_hot_cue_number(), u32::from(idx) + 1);
        assert_eq!(parsed.pcpt_status(), 0);
        assert!(parsed.is_dat_hot_cue());
        assert_eq!(CueKind::from_pcpt(u32::from(idx) + 1, 0)?, parsed);
    }

    // Hot Cue D -> Kind == 5 (NOT 4!), hot_cue == 4 (.EXT PCOB)
    let hot_d = CueKind::from_rekordbox_kind(5)?;
    assert_eq!(hot_d, CueKind::HotCue(3));
    assert_eq!(hot_d.to_rekordbox_kind(), 5);
    assert_eq!(hot_d.anlz_hot_cue_number(), 4);
    assert_eq!(hot_d.slot().letter(), Some('D'));
    assert!(!hot_d.is_dat_hot_cue());

    // Hot Cues D..P -> Kind 5..=17 -> anlz hot_cue 4..=16
    for idx in 3_u8..=15 {
        let kind = i32::from(idx) + 2;
        let parsed = CueKind::from_rekordbox_kind(kind)?;
        assert_eq!(parsed, CueKind::HotCue(idx));
        assert_eq!(parsed.to_rekordbox_kind(), kind);
        assert_eq!(parsed.anlz_hot_cue_number(), u32::from(idx) + 1);
        assert_eq!(parsed.pcpt_status(), 0);
        assert!(!parsed.is_dat_hot_cue());
        assert_eq!(CueKind::from_pcpt(u32::from(idx) + 1, 0)?, parsed);
    }

    // Sentinel and out-of-range kinds rejected
    assert_eq!(
        CueKind::from_rekordbox_kind(REKORDBOX_KIND_UNSET),
        Err(CoreError::InvalidCueKind(101))
    );
    assert_eq!(
        CueKind::from_rekordbox_kind(18),
        Err(CoreError::InvalidCueKind(18))
    );
    assert_eq!(
        CueKind::from_rekordbox_kind(-2),
        Err(CoreError::InvalidCueKind(-2))
    );
    assert_eq!(CueKind::hot_cue(16), Err(CoreError::InvalidHotCueSlot(16)));
    assert_eq!(
        CueKind::from_pcpt(17, 0),
        Err(CoreError::InvalidAnlzHotCueNumber(17))
    );

    Ok(())
}

#[test]
fn cue_slots_and_color_palettes() -> TestResult {
    // A..P letter round-trip
    for (idx, letter) in ('A'..='P').enumerate() {
        let idx_u8 = u8::try_from(idx)?;
        let slot = CueSlot::from_letter(letter)?;
        assert_eq!(slot, CueSlot::hot(idx_u8)?);
        assert_eq!(slot.letter(), Some(letter));
        assert_eq!(CueSlot::from_letter(letter.to_ascii_lowercase())?, slot);
        let wire = slot.anlz_hot_cue_number();
        assert_eq!(wire, u32::from(idx_u8) + 1);
        assert_eq!(CueSlot::from_anlz_hot_cue_number(wire)?, slot);
    }
    assert_eq!(
        CueSlot::from_letter('Q'),
        Err(CoreError::InvalidHotCueLetter('Q'))
    );
    assert_eq!(CueSlot::hot(16), Err(CoreError::InvalidHotCueSlot(16)));

    // 8 memory cue colors
    assert_eq!(MemoryCueColor::ALL.len(), 8);
    assert_eq!(CueColor::MEMORY_PALETTE.len(), 8);
    for (i, color) in MemoryCueColor::ALL.iter().enumerate() {
        let id = u8::try_from(i + 1)?;
        assert_eq!(color.color_id(), id);
        assert_eq!(MemoryCueColor::from_color_id(id)?, *color);
        let cc = CueColor::from_memory(*color);
        assert_eq!(cc, CueColor::MEMORY_PALETTE[i]);
        assert_eq!(cc.validate(), Ok(()));
    }
    assert_eq!(
        MemoryCueColor::from_color_id(0),
        Err(CoreError::InvalidMemoryColorId(0))
    );
    assert_eq!(
        MemoryCueColor::from_color_id(9),
        Err(CoreError::InvalidMemoryColorId(9))
    );

    // Hot cue color defaults
    assert_eq!(
        CueColor::default_for_hot_cue(0, false).color_table_index,
        Some(HOT_CUE_DEFAULT_COLOR_INDEX)
    );
    assert_eq!(
        CueColor::default_for_hot_cue(8, false).color_table_index,
        Some(HOT_CUE_EXTENDED_DEFAULT_COLOR_INDEX)
    );
    assert_eq!(
        CueColor::default_for_hot_cue(0, true).color_table_index,
        Some(LOOP_DEFAULT_COLOR_INDEX)
    );
    assert_eq!(
        CueColor::from_hot_cue(0, 1, 2, 3),
        Err(CoreError::InvalidColorTableIndex(0))
    );
    assert_eq!(
        CueColor::from_hot_cue(65, 1, 2, 3),
        Err(CoreError::InvalidColorTableIndex(65))
    );

    Ok(())
}

#[test]
fn cue_loops_seek_info_and_validation() -> TestResult {
    // LoopFraction & CueSeekInfo CSV round-trip
    assert_eq!(
        LoopFraction::new(4, 0),
        Err(CoreError::InvalidLoopFraction {
            numerator: 4,
            denominator: 0,
        })
    );
    assert!((LoopFraction::QUARTER.beats() - 0.25).abs() < f64::EPSILON);
    assert!((LoopFraction::EIGHT.beats() - 8.0).abs() < f64::EPSILON);

    let seek = CueSeekInfo {
        decoding_start_frame: 44_100,
        file_offset_in_block: 1_048_576,
        samples_in_block: 1_152,
    };
    assert_eq!(seek.to_csv(), "44100,1048576,1152");
    assert_eq!(CueSeekInfo::from_csv("44100,1048576,1152")?, seek);
    assert!(CueSeekInfo::from_csv("44100,1048576").is_err());

    // Active loop cue validation
    let valid_active_loop = Cue {
        slot: CueSlot::Memory,
        is_active_loop: true,
        in_time_ms: 32_000,
        in_time_us: 250,
        out_time_ms: Some(40_000),
        out_time_us: 500,
        color: Some(CueColor::from_memory(MemoryCueColor::Orange)),
        comment: String::from("Outro Loop"),
        loop_fraction: Some(LoopFraction::SIXTEEN),
        in_seek_info: Some(seek),
        out_seek_info: Some(seek),
        mpeg_info: Some(CueMpegInfo::default()),
    };
    valid_active_loop.validate()?;
    assert_eq!(valid_active_loop.kind(), CueKind::MemoryActiveLoop);
    assert!(valid_active_loop.is_loop());
    assert_eq!(valid_active_loop.anlz_type(), 2);
    assert_eq!(valid_active_loop.in_timestamp_us(), 32_000_250);
    assert_eq!(valid_active_loop.out_timestamp_us(), Some(40_000_500));

    // Invalid cue cases
    let mut bad_active_point = valid_active_loop.clone();
    bad_active_point.out_time_ms = None;
    assert_eq!(
        bad_active_point.validate(),
        Err(CoreError::InvalidActiveLoop)
    );

    let mut bad_active_hot = valid_active_loop.clone();
    bad_active_hot.slot = CueSlot::Hot(0);
    assert_eq!(bad_active_hot.validate(), Err(CoreError::InvalidActiveLoop));

    let mut bad_bounds = valid_active_loop.clone();
    bad_bounds.out_time_ms = Some(31_000);
    assert!(matches!(
        bad_bounds.validate(),
        Err(CoreError::InvalidLoopBounds { .. })
    ));

    let mut bad_us = valid_active_loop;
    bad_us.in_time_us = 1_000;
    assert_eq!(bad_us.validate(), Err(CoreError::InvalidMicrosecond(1_000)));

    Ok(())
}

#[test]
fn beatgrid_checksum_and_invariants() -> TestResult {
    let e0 = BeatEntry::new(1, 12_800, 1_000, 125)?;
    let e1 = BeatEntry::new(2, 12_800, 1_468, 875)?;
    let e2 = BeatEntry::new(3, 12_800, 1_937, 625)?;
    let e3 = BeatEntry::from_timestamp_us(4, 12_800, 2_406_375)?;
    assert_eq!(e3.time_ms, 2_406);
    assert_eq!(e3.time_us, 375);
    assert!(e0.is_downbeat());
    assert!(!e1.is_downbeat());
    assert!((e0.bpm() - 128.0).abs() < f64::EPSILON);

    let grid = BeatGrid::new(BeatAnalysisMode::Normal, vec![e0, e1, e2, e3])?;
    assert_eq!(grid.len(), 4);
    assert!(!grid.is_empty());
    assert_eq!(grid.first_beat(), Some(&e0));
    assert_eq!(grid.last_beat(), Some(&e3));
    assert_eq!(grid.average_bpm_x100(), Some(12_800));

    // Exact PQT2 checksum: sum(beat_num + bpm_x100 + time_ms) mod 2^32
    let expected_checksum =
        (1 + 12_800 + 1_000) + (2 + 12_800 + 1_468) + (3 + 12_800 + 1_937) + (4 + 12_800 + 2_406);
    assert_eq!(grid.pqtz_checksum(), expected_checksum);

    // 32-bit wrapping checksum check
    let overflow_grid = BeatGrid::new(
        BeatAnalysisMode::Dynamic,
        vec![
            BeatEntry::new(1, 12_000, u32::MAX - 5_000, 0)?,
            BeatEntry::new(2, 12_000, u32::MAX - 1_000, 0)?,
        ],
    )?;
    let expected_wrap = 1_u32
        .wrapping_add(12_000)
        .wrapping_add(u32::MAX - 5_000)
        .wrapping_add(2)
        .wrapping_add(12_000)
        .wrapping_add(u32::MAX - 1_000);
    assert_eq!(overflow_grid.pqtz_checksum(), expected_wrap);

    // Nearest beat search
    assert_eq!(grid.nearest_beat_at_us(0), Some((0, &e0)));
    assert_eq!(grid.nearest_beat_at_us(1_468_875), Some((1, &e1)));
    assert_eq!(grid.nearest_beat_at_us(1_700_000), Some((1, &e1)));
    assert_eq!(grid.nearest_beat_at_us(1_800_000), Some((2, &e2)));
    assert_eq!(grid.nearest_beat_at_us(9_999_999), Some((3, &e3)));

    // Reject invalid beat numbers, microseconds, and out-of-order timestamps
    assert_eq!(
        BeatEntry::new(0, 12_800, 0, 0),
        Err(CoreError::InvalidBeatNumber(0))
    );
    assert_eq!(
        BeatEntry::new(5, 12_800, 0, 0),
        Err(CoreError::InvalidBeatNumber(5))
    );
    assert_eq!(
        BeatEntry::new(1, 12_800, 0, 1_000),
        Err(CoreError::InvalidMicrosecond(1_000))
    );
    assert!(matches!(
        BeatGrid::new(BeatAnalysisMode::Normal, vec![e1, e0]),
        Err(CoreError::BeatGridOutOfOrder { index: 1, .. })
    ));

    Ok(())
}

fn sample_waveforms() -> WaveformSet {
    WaveformSet {
        pwav: vec![0x2A; PWAV_COLUMNS],
        pwv2: vec![0x08; PWV2_COLUMNS],
        pwv3: vec![0x4F; 150],
        pwv4: vec![[90, -85, 64, 40, 55, 30]; PWV4_COLUMNS],
        pwv5: vec![0xFC00; 150],
        pwv6: vec![[50, 60, 40]; PWV6_COLUMNS],
        pwv7: vec![[80, 90, 70]; 150],
        pwvc: DEFAULT_PWVC,
    }
}

#[test]
fn waveforms_ids_and_playlist_limits() -> TestResult {
    // Waveform column math & validation
    assert_eq!(WaveformSet::expected_detailed_columns(44_100, 44_100), 150);
    assert_eq!(WaveformSet::expected_detailed_columns(44_101, 44_100), 151);
    assert_eq!(
        WaveformSet::expected_detailed_columns(48_000 * 60, 48_000),
        9_000
    );
    assert_eq!(WaveformSet::expected_detailed_columns(0, 44_100), 0);

    let waveforms = sample_waveforms();
    waveforms.validate()?;

    let mut bad_pwav = waveforms.clone();
    bad_pwav.pwav.pop();
    assert_eq!(
        bad_pwav.validate(),
        Err(CoreError::InvalidWaveformLength {
            tag: "PWAV",
            expected: PWAV_COLUMNS,
            actual: PWAV_COLUMNS - 1,
        })
    );

    let mut bad_detailed = waveforms;
    bad_detailed.pwv7.push([1, 2, 3]);
    assert_eq!(
        bad_detailed.validate(),
        Err(CoreError::WaveformCountMismatch {
            pwv3: 150,
            pwv5: 150,
            pwv7: 151,
        })
    );

    // TrackId, AudioHash & TrackFileFormat
    let numeric_id = TrackId::from_u64(42);
    assert_eq!(numeric_id.as_u64(), Some(42));
    let uuid_id = TrackId::from_str("0023a47c-1111-4222-8333-444455556666")?;
    assert_eq!(
        uuid_id.local_anlz_shard(),
        (
            String::from("002"),
            String::from("3a47c-1111-4222-8333-444455556666"),
        )
    );

    let hash = AudioHash::from_hex("0123456789abcdef")?;
    assert_eq!(hash.to_hex(), "0123456789abcdef");
    assert_eq!(hash.as_u64(), 0x0123_4567_89ab_cdef);
    assert!(AudioHash::from_hex("short").is_err());

    assert_eq!(
        TrackFileFormat::from_extension(".FLAC"),
        Some(TrackFileFormat::Flac)
    );
    assert_eq!(TrackFileFormat::Flac.devicesql_file_type(), 5);
    assert_eq!(
        TrackFileFormat::from_devicesql_file_type(11),
        Some(TrackFileFormat::Wav)
    );

    // Playlist tree & 1,000-track legacy DeviceSQL limit detection
    let oversized = PlaylistNode::Playlist {
        id: 2,
        name: String::from("Festival Crate"),
        track_ids: vec![uuid_id; LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS + 1],
    };
    let root = PlaylistNode::Folder {
        id: 1,
        name: String::from("Root"),
        children: vec![
            oversized,
            PlaylistNode::Playlist {
                id: 3,
                name: String::from("Warmup"),
                track_ids: vec![numeric_id],
            },
        ],
    };
    assert!(root.is_folder());
    assert_eq!(root.track_count(), LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS + 2);
    assert_eq!(
        root.find_oversized_playlists(),
        vec![(
            2,
            "Festival Crate",
            LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS + 1
        )]
    );

    Ok(())
}

#[test]
fn track_metadata_and_analysis_bundle_serde_roundtrip() -> TestResult {
    let uuid_id = TrackId::from_str("0023a47c-1111-4222-8333-444455556666")?;
    let hash = AudioHash::from_hex("0123456789abcdef")?;

    let track = TrackMetadata {
        id: uuid_id,
        numeric_id: Some(42),
        audio_hash: Some(hash),
        file_path: String::from("/Music/Artist/Track.flac"),
        file_format: TrackFileFormat::Flac,
        file_size_bytes: 35_000_000,
        title: String::from("Sunrise"),
        artist: String::from("OpenDJ"),
        album: Some(String::from("Phase One")),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some(String::from("House")),
        label: Some(String::from("Open Records")),
        comment: None,
        isrc: Some(String::from("DEEC33501382")),
        track_number: Some(1),
        disc_number: Some(1),
        year: Some(2026),
        duration_ms: 1_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(950),
        bpm_x100: Some(12_800),
        key: Some(MusicalKey::Am),
        rating: 5,
        color_id: Some(3),
        play_count: 10,
        date_added: Some(String::from("2026-12-14")),
        artwork_id: Some(1),
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(String::from("/PIONEER/USBANLZ/P001/00001234/ANLZ0000.DAT")),
    };
    track.validate()?;
    let track_json = serde_json::to_string(&track)?;
    let track_decoded: TrackMetadata = serde_json::from_str(&track_json)?;
    assert_eq!(track_decoded, track);

    let bundle = AnalysisBundle {
        track_id: uuid_id,
        audio_hash: Some(hash),
        audio_path: String::from("?/Track.flac"),
        total_samples: 44_100,
        sample_rate_hz: 44_100,
        beat_grid: Some(BeatGrid::new(
            BeatAnalysisMode::Normal,
            vec![BeatEntry::new(1, 12_800, 100, 0)?],
        )?),
        key: Some(MusicalKey::Am),
        loudness: Some(LoudnessInfo {
            integrated_lufs: -8.4,
            true_peak_dbtp: -0.2,
            auto_gain_db: -0.6,
            loudness_range_lu: Some(4.2),
        }),
        waveforms: sample_waveforms(),
        cues: vec![],
        seek_table: Some(SeekTable::Flac(vec![FlacSeekPoint {
            sample_number: 0,
            stream_offset: 0,
            frame_samples: 4_096,
        }])),
        song_structure: Some(SongStructure {
            mood: PhraseMood::High,
            end_beat: 256,
            bank: 1,
            phrases: vec![PhraseEntry {
                index: 1,
                beat: 1,
                kind: 1,
                ..PhraseEntry::default()
            }],
        }),
        vocal_presence: Some(VocalPresence {
            hop_samples: 1_024,
            sample_rate_hz: 22_050,
            levels: vec![0, 1, 2, 3, 4],
        }),
        mir_features: None,
        phrases: Vec::new(),
    };
    bundle.validate()?;
    assert_eq!(PVBR_ENTRY_COUNT, 401);
    assert_eq!(PhraseMood::from_u16(1)?, PhraseMood::High);
    assert_eq!(PhraseMood::High.labels().len(), 10);
    assert_eq!(PhraseMood::Mid.labels().len(), 10);
    assert_eq!(PhraseMood::Low.labels().len(), 6);

    let bundle_json = serde_json::to_string(&bundle)?;
    let bundle_decoded: AnalysisBundle = serde_json::from_str(&bundle_json)?;
    assert_eq!(bundle_decoded, bundle);

    Ok(())
}

#[test]
fn track_format_and_id_roundtrips() -> TestResult {
    // TrackId & AudioHash Display/From/Default/FromStr
    let generated = TrackId::default();
    assert_eq!(generated.as_u64(), None);
    let parsed_id = TrackId::from_str(&generated.to_string())?;
    assert_eq!(parsed_id, generated);
    assert_eq!(TrackId::from(generated.as_uuid()), generated);
    assert_eq!(TrackId::from(99_u64).as_u64(), Some(99));

    let hash = AudioHash::from(0xdead_beef_cafe_babe_u64);
    assert_eq!(hash, AudioHash::new(0xdead_beef_cafe_babe));
    assert_eq!(AudioHash::from_str(&hash.to_string())?, hash);
    assert!(AudioHash::from_hex("zzzzzzzzzzzzzzzz").is_err());

    // All TrackFileFormat variants
    let formats = [
        (TrackFileFormat::Mp3, "mp3", 1),
        (TrackFileFormat::Flac, "flac", 5),
        (TrackFileFormat::Wav, "wav", 11),
        (TrackFileFormat::Aiff, "aiff", 12),
        (TrackFileFormat::M4aAac, "m4a", 4),
        (TrackFileFormat::M4aAlac, "m4a", 4),
        (TrackFileFormat::Ogg, "ogg", 0),
    ];
    for (fmt, ext, dsql) in formats {
        assert_eq!(fmt.extension(), ext);
        assert_eq!(fmt.devicesql_file_type(), dsql);
        assert!(TrackFileFormat::from_extension(ext).is_some());
    }
    assert_eq!(
        TrackFileFormat::from_extension("aif"),
        Some(TrackFileFormat::Aiff)
    );
    assert_eq!(
        TrackFileFormat::from_extension("fla"),
        Some(TrackFileFormat::Flac)
    );
    assert_eq!(
        TrackFileFormat::from_extension("mp4"),
        Some(TrackFileFormat::M4aAac)
    );
    assert_eq!(TrackFileFormat::from_extension("txt"), None);
    assert_eq!(
        TrackFileFormat::from_devicesql_file_type(1),
        Some(TrackFileFormat::Mp3)
    );
    assert_eq!(
        TrackFileFormat::from_devicesql_file_type(3),
        Some(TrackFileFormat::M4aAac)
    );
    assert_eq!(
        TrackFileFormat::from_devicesql_file_type(5),
        Some(TrackFileFormat::Flac)
    );
    assert_eq!(
        TrackFileFormat::from_devicesql_file_type(12),
        Some(TrackFileFormat::Aiff)
    );
    assert_eq!(TrackFileFormat::from_devicesql_file_type(99), None);

    Ok(())
}

#[test]
fn waveform_analysis_and_playlist_edge_cases() -> TestResult {
    // BeatAnalysisMode PQT2 bytes & BeatGrid empty behavior
    assert_eq!(
        BeatAnalysisMode::from_pqt2_byte(BeatAnalysisMode::Normal.to_pqt2_byte()),
        BeatAnalysisMode::Normal
    );
    assert_eq!(
        BeatAnalysisMode::from_pqt2_byte(BeatAnalysisMode::Dynamic.to_pqt2_byte()),
        BeatAnalysisMode::Dynamic
    );
    let empty_grid = BeatGrid::default();
    assert!(empty_grid.is_empty());
    assert_eq!(empty_grid.average_bpm_x100(), None);
    assert_eq!(empty_grid.nearest_beat_at_us(0), None);

    // WaveformSet remaining fixed-length validation & Default
    assert_eq!(WaveformSet::default().validate(), Ok(()));
    let mut bad_pwv2 = sample_waveforms();
    bad_pwv2.pwv2.pop();
    assert!(matches!(
        bad_pwv2.validate(),
        Err(CoreError::InvalidWaveformLength { tag: "PWV2", .. })
    ));
    let mut bad_pwv4 = sample_waveforms();
    bad_pwv4.pwv4.pop();
    assert!(matches!(
        bad_pwv4.validate(),
        Err(CoreError::InvalidWaveformLength { tag: "PWV4", .. })
    ));
    let mut bad_pwv6 = sample_waveforms();
    bad_pwv6.pwv6.pop();
    assert!(matches!(
        bad_pwv6.validate(),
        Err(CoreError::InvalidWaveformLength { tag: "PWV6", .. })
    ));

    // PhraseMood, VocalPresence, MemoryCueColor names & PlaylistNode helpers
    assert_eq!(PhraseMood::from_u16(2)?, PhraseMood::Mid);
    assert_eq!(PhraseMood::from_u16(3)?, PhraseMood::Low);
    assert_eq!(PhraseMood::Low.to_u16(), 3);
    assert_eq!(
        PhraseMood::from_u16(9),
        Err(CoreError::InvalidPhraseMood(9))
    );
    assert_eq!(MemoryCueColor::Pink.name(), "Pink");
    assert_eq!(MemoryCueColor::Purple.name(), "Purple");

    let bad_vocal = VocalPresence {
        levels: vec![0, 5],
        ..VocalPresence::default()
    };
    assert_eq!(bad_vocal.validate(), Err(CoreError::InvalidVocalLevel(5)));

    let leaf = PlaylistNode::Playlist {
        id: 7,
        name: String::from("Club"),
        track_ids: vec![TrackId::new()],
    };
    assert_eq!(leaf.id(), 7);
    assert_eq!(leaf.name(), "Club");
    assert!(!leaf.is_folder());
    assert!(!leaf.exceeds_devicesql_limit());

    Ok(())
}
