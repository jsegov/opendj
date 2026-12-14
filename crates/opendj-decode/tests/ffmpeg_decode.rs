//! Integration tests for `opendj-decode` (`FfmpegDecoder` + inline `xxHash64` + `PVBR`/`PVB2` +
//! gapless priming + metadata/artwork + accurate seeking + malformed-input resilience).

#![cfg(feature = "ffmpeg")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use opendj_core::{PVBR_ENTRY_COUNT, SeekTable, TrackFileFormat};
use opendj_decode::{
    AudioDecoder, DECODED_CHUNK_FRAMES, DecodeError, DecodeOptions, DecodedChunk, FfmpegDecoder,
    compute_file_xxhash64, compute_xxhash64, decode_all_stereo_f32,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn run_ffmpeg(args: &[&str]) -> TestResult {
    let output = Command::new("ffmpeg").args(args).output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg failed ({args:?}): {stderr}").into());
    }
    Ok(())
}

fn generate_cover_jpeg(dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let cover = dir.join("cover.jpg");
    let cover_str = cover.to_string_lossy().into_owned();
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x0055E1:s=64x64:d=0.1",
        "-frames:v",
        "1",
        "-q:v",
        "4",
        &cover_str,
    ])?;
    Ok(cover)
}

/// Estimates sine frequency (Hz) from positive-going zero crossings over a slice.
fn estimate_frequency_hz(samples: &[f32], sample_rate_hz: u32) -> f64 {
    let mut crossings = Vec::new();
    for (idx, pair) in samples.windows(2).enumerate() {
        if pair[0] <= 0.0 && pair[1] > 0.0 {
            let denom = f64::from(pair[1] - pair[0]);
            let frac = if denom > 0.0 {
                f64::from(-pair[0]) / denom
            } else {
                0.0
            };
            #[allow(clippy::cast_precision_loss)]
            let pos = (idx as f64) + frac;
            crossings.push(pos);
        }
    }
    if crossings.len() < 2 {
        return 0.0;
    }
    let Some(&first) = crossings.first() else {
        return 0.0;
    };
    let Some(&last) = crossings.last() else {
        return 0.0;
    };
    #[allow(clippy::cast_precision_loss)]
    let cycles = (crossings.len() - 1) as f64;
    let span_samples = last - first;
    if span_samples <= 0.0 {
        return 0.0;
    }
    (cycles * f64::from(sample_rate_hz)) / span_samples
}

fn rms_and_peak(samples: &[f32]) -> (f64, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f32;
    for &s in samples {
        let abs = s.abs();
        if abs > peak {
            peak = abs;
        }
        let d = f64::from(s);
        sum_sq += d * d;
    }
    #[allow(clippy::cast_precision_loss)]
    let rms = (sum_sq / (samples.len() as f64)).sqrt();
    (rms, peak)
}

fn assert_sine_properties(
    left: &[f32],
    right: &[f32],
    sample_rate_hz: u32,
    expected_hz: f64,
    expected_peak: f32,
    peak_tol: f32,
    label: &str,
) {
    assert_eq!(
        left.len(),
        right.len(),
        "{label}: stereo plane len mismatch"
    );
    assert!(
        left.len() > 20_000,
        "{label}: expected >20k frames, got {}",
        left.len()
    );
    // Measure over steady-state interior away from any codec frame boundaries.
    let start = 4_410_usize.min(left.len() / 4);
    let end = (start + 44_100).min(left.len());
    let l_seg = &left[start..end];
    let r_seg = &right[start..end];

    let freq_l = estimate_frequency_hz(l_seg, sample_rate_hz);
    let freq_r = estimate_frequency_hz(r_seg, sample_rate_hz);
    assert!(
        (freq_l - expected_hz).abs() < 2.0,
        "{label}: left freq {freq_l:.2} Hz != {expected_hz} Hz"
    );
    assert!(
        (freq_r - expected_hz).abs() < 2.0,
        "{label}: right freq {freq_r:.2} Hz != {expected_hz} Hz"
    );

    let (rms_l, peak_l) = rms_and_peak(l_seg);
    let (rms_r, peak_r) = rms_and_peak(r_seg);
    let expected_rms = f64::from(expected_peak) / std::f64::consts::SQRT_2;
    assert!(
        (rms_l - expected_rms).abs() < 0.04,
        "{label}: left RMS {rms_l:.4} != {expected_rms:.4}"
    );
    assert!(
        (rms_r - expected_rms).abs() < 0.04,
        "{label}: right RMS {rms_r:.4} != {expected_rms:.4}"
    );
    assert!(
        (peak_l - expected_peak).abs() <= peak_tol,
        "{label}: left peak {peak_l:.4} != {expected_peak:.4} (tol {peak_tol})"
    );
    assert!(
        (peak_r - expected_peak).abs() <= peak_tol,
        "{label}: right peak {peak_r:.4} != {expected_peak:.4} (tol {peak_tol})"
    );
}

#[allow(clippy::too_many_lines)]
#[test]
fn decode_all_five_formats_sine_wave_frames_and_inline_hash() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let wav_path = dir.path().join("tone.wav");
    let aiff_path = dir.path().join("tone.aiff");
    let flac_path = dir.path().join("tone.flac");
    let mp3_vbr_path = dir.path().join("tone_vbr.mp3");
    let mp3_cbr_path = dir.path().join("tone_cbr.mp3");
    let m4a_path = dir.path().join("tone.m4a");

    // Exact 0.5-amplitude 440 Hz stereo sine wave (RMS = 0.5 / sqrt(2) = 0.3536).
    let sine = "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=44100:d=2";

    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        sine,
        "-c:a",
        "pcm_s16le",
        &wav_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        sine,
        "-c:a",
        "pcm_s16be",
        &aiff_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        sine,
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        &flac_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        sine,
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        &mp3_vbr_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        sine,
        "-c:a",
        "libmp3lame",
        "-b:a",
        "192k",
        &mp3_cbr_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        sine,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        &m4a_path.to_string_lossy(),
    ])?;

    let cases: &[(&Path, TrackFileFormat, f32, usize, usize, &str)] = &[
        (
            &wav_path,
            TrackFileFormat::Wav,
            0.005,
            88_200,
            88_200,
            "WAV",
        ),
        (
            &aiff_path,
            TrackFileFormat::Aiff,
            0.005,
            88_200,
            88_200,
            "AIFF",
        ),
        (
            &flac_path,
            TrackFileFormat::Flac,
            0.005,
            88_200,
            88_200,
            "FLAC",
        ),
        (
            &mp3_vbr_path,
            TrackFileFormat::Mp3,
            0.08,
            88_200,
            88_200,
            "MP3-VBR",
        ),
        (
            &mp3_cbr_path,
            TrackFileFormat::Mp3,
            0.08,
            88_200,
            88_200,
            "MP3-CBR",
        ),
        (
            &m4a_path,
            TrackFileFormat::M4aAac,
            0.08,
            88_200,
            89_300,
            "M4A-AAC",
        ),
    ];

    for &(path, expected_fmt, peak_tol, min_frames, max_frames, label) in cases {
        let mut decoder = FfmpegDecoder::open(path)?;
        assert_eq!(decoder.metadata().format, expected_fmt, "{label}: format");
        assert_eq!(decoder.metadata().sample_rate_hz, 44_100, "{label}: sr");
        assert_eq!(decoder.metadata().channels, 2, "{label}: channels");

        let mut chunk = DecodedChunk::new_default();
        let left_ptr_before = chunk.left.as_ptr();
        let right_ptr_before = chunk.right.as_ptr();
        let left_cap_before = chunk.left.capacity();
        let right_cap_before = chunk.right.capacity();

        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut expected_start = 0_u64;

        loop {
            let n = decoder.read_chunk(&mut chunk)?;
            // Zero per-chunk heap allocation invariant.
            assert_eq!(
                chunk.left.as_ptr(),
                left_ptr_before,
                "{label}: left realloc"
            );
            assert_eq!(
                chunk.right.as_ptr(),
                right_ptr_before,
                "{label}: right realloc"
            );
            assert_eq!(chunk.left.capacity(), left_cap_before);
            assert_eq!(chunk.right.capacity(), right_cap_before);

            if n == 0 {
                break;
            }
            assert!(n <= DECODED_CHUNK_FRAMES);
            assert_eq!(chunk.frames(), n);
            assert_eq!(chunk.start_frame, expected_start);
            assert_eq!(chunk.sample_rate_hz, 44_100);
            expected_start += n as u64;

            let (l, r) = chunk.stereo_planes();
            left.extend_from_slice(l);
            right.extend_from_slice(r);
        }

        assert!(
            (min_frames..=max_frames).contains(&left.len()),
            "{label}: decoded {} frames, expected {min_frames}..={max_frames}",
            left.len()
        );
        assert_sine_properties(&left, &right, 44_100, 440.0, 0.5, peak_tol, label);

        // Inline xxHash64 must match standalone raw file hash byte-for-byte.
        let file_bytes = fs::read(path)?;
        let expected_hash = compute_xxhash64(&file_bytes);
        assert_eq!(compute_file_xxhash64(path)?, expected_hash);

        let idx = decoder.inline_seek_index();
        assert_eq!(idx.audio_hash, Some(expected_hash), "{label}: inline hash");
        assert_eq!(idx.total_decoded_frames, left.len() as u64);
        assert!(idx.total_bytes_read > 0);

        match expected_fmt {
            TrackFileFormat::Mp3 => {
                assert!(
                    decoder.metadata().encoder_delay_frames > 0,
                    "{label}: expected LAME encoder delay > 0"
                );
                assert!(
                    decoder.metadata().encoder_padding_frames > 0,
                    "{label}: expected LAME encoder padding > 0 after full decode"
                );
                assert!(
                    matches!(idx.seek_table, Some(SeekTable::Mp3Vbr(_))),
                    "{label}: expected PVBR seek table"
                );
                if let Some(SeekTable::Mp3Vbr(entries)) = idx.seek_table {
                    assert_eq!(entries.len(), PVBR_ENTRY_COUNT);
                    assert!(entries[0] > 0, "{label}: first MP3 offset past header");
                    assert!(
                        entries[399] > entries[0],
                        "{label}: PVBR offsets must advance"
                    );
                    assert!(
                        entries.windows(2).all(|w| w[0] <= w[1]),
                        "{label}: PVBR must be monotonically non-decreasing"
                    );
                    assert_eq!(
                        u64::from(entries[400]),
                        decoder.metadata().file_size_bytes,
                        "{label}: PVBR[400] must equal file byte size"
                    );
                }
            }
            TrackFileFormat::Flac => {
                assert_eq!(decoder.metadata().sample_depth, Some(16));
                assert_eq!(decoder.metadata().encoder_delay_frames, 0);
                assert_ne!(idx.flac_seek_points.len(), 0);
                assert!(
                    matches!(idx.seek_table, Some(SeekTable::Flac(_))),
                    "FLAC: expected PVB2 seek table"
                );
                if let Some(SeekTable::Flac(points)) = idx.seek_table {
                    assert_ne!(points.len(), 0);
                    assert_eq!(points[0].sample_number, 0);
                    assert_eq!(points[0].stream_offset, 0);
                    assert!(points.iter().all(|p| p.frame_samples > 0));
                    assert!(
                        points
                            .windows(2)
                            .all(|w| w[0].sample_number < w[1].sample_number
                                && w[0].stream_offset < w[1].stream_offset),
                        "FLAC PVB2 seek points must be strictly ascending"
                    );
                }
            }
            TrackFileFormat::M4aAac => {
                assert!(
                    decoder.metadata().encoder_delay_frames >= 1_024,
                    "M4A: expected AAC priming delay >= 1024, got {}",
                    decoder.metadata().encoder_delay_frames
                );
                // Frame 0 must already contain signal (priming trimmed, not 1024 samples of dead zero).
                let first_64_peak = left
                    .iter()
                    .take(64)
                    .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
                assert!(
                    first_64_peak > 0.1,
                    "M4A: expected gapless frame 0 audio, got peak {first_64_peak}"
                );
            }
            TrackFileFormat::Wav | TrackFileFormat::Aiff => {
                assert_eq!(decoder.metadata().sample_depth, Some(16));
                assert_eq!(decoder.metadata().encoder_delay_frames, 0);
                assert!(idx.seek_table.is_none());
            }
            _ => {}
        }
    }

    Ok(())
}

#[test]
fn large_multi_block_files_verify_inline_hash_with_id3v1_and_non_faststart_moov() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    // > 256 KB MP3 CBR with ID3v1 + ID3v2 tags (exercises open-time EOF seek + multi-block streaming + ID3v1 tail catch-up).
    let big_mp3 = dir.path().join("large_320k.mp3");
    // > 256 KB non-faststart M4A (`moov` atom at end of file after `mdat`!).
    let big_m4a = dir.path().join("large_non_faststart.m4a");
    // > 512 KB WAV (pure sequential multi-block read).
    let big_wav = dir.path().join("large.wav");

    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=9",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "320k",
        "-write_id3v1",
        "1",
        "-metadata",
        "title=MultiBlock MP3",
        &big_mp3.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=14",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        &big_m4a.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=4",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        &big_wav.to_string_lossy(),
    ])?;

    for (path, label) in [
        (&big_mp3, "large-mp3-id3v1"),
        (&big_m4a, "large-m4a-moov-at-end"),
        (&big_wav, "large-wav"),
    ] {
        let size = fs::metadata(path)?.len();
        assert!(
            size > 262_144,
            "{label}: fixture must exceed 256 KB IO buffer (got {size} bytes)"
        );

        let expected_hash = compute_xxhash64(&fs::read(path)?);
        let decoded = decode_all_stereo_f32(path, None)?;
        assert_eq!(
            decoded.seek_index.audio_hash,
            Some(expected_hash),
            "{label}: inline xxHash64 mismatch on >256KB file"
        );
        assert!(decoded.frames() > 150_000, "{label}: decoded frames");
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn metadata_tags_and_embedded_artwork_extracted_in_single_open() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cover_path = generate_cover_jpeg(dir.path())?;
    let expected_jpeg = fs::read(&cover_path)?;
    assert!(expected_jpeg.len() > 100);

    let mp3_path = dir.path().join("tagged.mp3");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1",
        "-i",
        &cover_path.to_string_lossy(),
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        "-c:v",
        "copy",
        "-id3v2_version",
        "3",
        "-disposition:v:0",
        "attached_pic",
        "-metadata",
        "title=Midnight City",
        "-metadata",
        "artist=M83",
        "-metadata",
        "album=Hurry Up, We're Dreaming",
        "-metadata",
        "album_artist=M83",
        "-metadata",
        "genre=Synthpop",
        "-metadata",
        "comment=Peak hour opener",
        "-metadata",
        "date=2011",
        "-metadata",
        "track=2/22",
        "-metadata",
        "TBPM=105.00",
        "-metadata",
        "TKEY=10A",
        "-metadata",
        "TSRC=FR9W11112345",
        "-metadata",
        "TPUB=Naive",
        &mp3_path.to_string_lossy(),
    ])?;

    let dec = FfmpegDecoder::open(&mp3_path)?;
    let tags = &dec.metadata().tags;
    assert_eq!(tags.title.as_deref(), Some("Midnight City"));
    assert_eq!(tags.artist.as_deref(), Some("M83"));
    assert_eq!(tags.album.as_deref(), Some("Hurry Up, We're Dreaming"));
    assert_eq!(tags.album_artist.as_deref(), Some("M83"));
    assert_eq!(tags.genre.as_deref(), Some("Synthpop"));
    assert_eq!(tags.comment.as_deref(), Some("Peak hour opener"));
    assert_eq!(tags.year, Some(2011));
    assert_eq!(tags.track_number, Some(2));
    assert_eq!(tags.bpm_x100, Some(10_500));
    assert_eq!(tags.initial_key.as_deref(), Some("10A"));
    assert_eq!(tags.isrc.as_deref(), Some("FR9W11112345"));
    assert_eq!(tags.label.as_deref(), Some("Naive"));

    let art = tags
        .artwork
        .as_ref()
        .ok_or("expected embedded JPEG artwork in MP3")?;
    assert_eq!(art.mime_type, "image/jpeg");
    assert_eq!(art.data, expected_jpeg);

    // Also verify FLAC Vorbis comments + attached picture extraction.
    let flac_path = dir.path().join("tagged.flac");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1",
        "-i",
        &cover_path.to_string_lossy(),
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-ac",
        "2",
        "-c:a",
        "flac",
        "-c:v",
        "copy",
        "-disposition:v:0",
        "attached_pic",
        "-metadata",
        "TITLE=Strobe",
        "-metadata",
        "ARTIST=deadmau5",
        "-metadata",
        "ALBUM=For Lack of a Better Name",
        "-metadata",
        "GENRE=Progressive House",
        "-metadata",
        "DATE=2009",
        "-metadata",
        "TRACKNUMBER=10",
        "-metadata",
        "BPM=128",
        "-metadata",
        "INITIALKEY=10A",
        "-metadata",
        "ISRC=USUS10900123",
        &flac_path.to_string_lossy(),
    ])?;

    let flac_dec = FfmpegDecoder::open(&flac_path)?;
    let ftags = &flac_dec.metadata().tags;
    assert_eq!(ftags.title.as_deref(), Some("Strobe"));
    assert_eq!(ftags.artist.as_deref(), Some("deadmau5"));
    assert_eq!(ftags.album.as_deref(), Some("For Lack of a Better Name"));
    assert_eq!(ftags.genre.as_deref(), Some("Progressive House"));
    assert_eq!(ftags.year, Some(2009));
    assert_eq!(ftags.track_number, Some(10));
    assert_eq!(ftags.bpm_x100, Some(12_800));
    assert_eq!(ftags.initial_key.as_deref(), Some("10A"));
    assert_eq!(ftags.isrc.as_deref(), Some("USUS10900123"));
    let fart = ftags
        .artwork
        .as_ref()
        .ok_or("expected embedded JPEG artwork in FLAC")?;
    assert_eq!(fart.mime_type, "image/jpeg");
    assert_eq!(fart.data, expected_jpeg);

    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn accurate_seek_frame_matches_sequential_decode_across_all_formats() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    // Use a frequency-swept chirp (not a periodic constant sine!) so any off-by-N frame error
    // immediately produces a huge sample difference!
    let expr = "aevalsrc=0.45*sin(2*PI*(220+180*t)*t)|0.45*cos(2*PI*(330+140*t)*t):s=44100:d=3";

    let wav_path = dir.path().join("chirp.wav");
    let aiff_path = dir.path().join("chirp.aiff");
    let flac_path = dir.path().join("chirp.flac");
    let mp3_path = dir.path().join("chirp.mp3");
    let m4a_path = dir.path().join("chirp.m4a");

    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        expr,
        "-c:a",
        "pcm_s16le",
        &wav_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        expr,
        "-c:a",
        "pcm_s16be",
        &aiff_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        expr,
        "-c:a",
        "flac",
        &flac_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        expr,
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        &mp3_path.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        expr,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        &m4a_path.to_string_lossy(),
    ])?;

    let formats: &[(&Path, f32, &str)] = &[
        (&wav_path, 1e-6, "WAV"),
        (&aiff_path, 1e-6, "AIFF"),
        (&flac_path, 1e-6, "FLAC"),
        (&mp3_path, 1e-3, "MP3"),
        (&m4a_path, 1e-3, "M4A"),
    ];

    let targets = [44_100_u64, 12_345_u64, 88_200_u64, 0_u64];

    for &(path, max_tol, label) in formats {
        let seq = decode_all_stereo_f32(path, None)?;
        let mut dec = FfmpegDecoder::open(path)?;
        let mut chunk = DecodedChunk::new_default();

        for &target in &targets {
            let landed = dec.seek_frame(target)?;
            assert_eq!(landed, target, "{label}: seek landed frame mismatch");

            let n = dec.read_chunk(&mut chunk)?;
            assert_eq!(n, DECODED_CHUNK_FRAMES, "{label}: chunk size after seek");
            assert_eq!(chunk.start_frame, target, "{label}: chunk start_frame");

            let start = usize::try_from(target)?;
            let mut max_diff = 0.0_f32;
            for i in 0..n {
                let dl = (chunk.left[i] - seq.left[start + i]).abs();
                let dr = (chunk.right[i] - seq.right[start + i]).abs();
                max_diff = max_diff.max(dl).max(dr);
            }
            assert!(
                max_diff <= max_tol,
                "{label} seek({target}): max sample diff {max_diff:.6} > tol {max_tol}"
            );
        }

        // Seeking past EOF must land cleanly at or near EOF and return Ok(0) on next read.
        let past_eof = dec.seek_frame(999_999)?;
        assert!(
            past_eof <= (seq.frames() as u64) + 16,
            "{label}: past-EOF seek landed at {past_eof} vs {}",
            seq.frames()
        );
        assert_eq!(dec.read_chunk(&mut chunk)?, 0);
    }

    Ok(())
}

#[test]
fn resampling_mono_upmix_and_decode_options_flags() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let wav_48k_mono = dir.path().join("mono_48k.wav");

    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.5*sin(2*PI*440*t):s=48000:d=2",
        "-c:a",
        "pcm_s24le",
        &wav_48k_mono.to_string_lossy(),
    ])?;

    // 1. Native rate (48 kHz) + mono-to-stereo upmix + 24-bit depth.
    let native = decode_all_stereo_f32(&wav_48k_mono, None)?;
    assert_eq!(native.metadata.sample_rate_hz, 48_000);
    assert_eq!(native.metadata.channels, 1);
    assert_eq!(native.metadata.sample_depth, Some(24));
    assert_eq!(native.frames(), 96_000);
    assert_sine_properties(
        &native.left,
        &native.right,
        48_000,
        440.0,
        0.5,
        0.01,
        "48k-mono",
    );
    // Mono upmix should yield identical left & right planes.
    assert!(
        native
            .left
            .iter()
            .zip(&native.right)
            .all(|(&l, &r)| (l - r).abs() < 1e-6)
    );

    // 2. Resampled to 44.1 kHz (analyzer parity mode) with hash & seek index disabled.
    let mut resampled = FfmpegDecoder::open_with_options(
        &wav_48k_mono,
        DecodeOptions {
            target_sample_rate: Some(44_100),
            compute_hash: false,
            capture_seek_index: false,
        },
    )?;
    assert_eq!(resampled.source_sample_rate_hz(), 48_000);
    assert_eq!(resampled.metadata().sample_rate_hz, 44_100);

    let mut chunk = DecodedChunk::new_default();
    let mut left = Vec::new();
    let mut right = Vec::new();
    loop {
        let n = resampled.read_chunk(&mut chunk)?;
        if n == 0 {
            break;
        }
        assert_eq!(chunk.sample_rate_hz, 44_100);
        let (l, r) = chunk.stereo_planes();
        left.extend_from_slice(l);
        right.extend_from_slice(r);
    }

    assert!(
        (88_136..=88_264).contains(&left.len()),
        "48k->44.1k resampled frame count {} out of expected window",
        left.len()
    );
    assert_sine_properties(&left, &right, 44_100, 440.0, 0.5, 0.02, "48k->44.1k");
    let idx = resampled.inline_seek_index();
    assert!(idx.audio_hash.is_none());
    assert!(idx.seek_table.is_none());

    // 3. Invalid target_sample_rate == Some(0) is rejected cleanly.
    let zero_sr = FfmpegDecoder::open_with_options(
        &wav_48k_mono,
        DecodeOptions {
            target_sample_rate: Some(0),
            ..DecodeOptions::default()
        },
    );
    assert!(matches!(zero_sr, Err(DecodeError::InvalidState(_))));

    Ok(())
}

#[test]
fn malformed_and_corrupt_files_return_clean_errors_without_panics() -> TestResult {
    let dir = tempfile::tempdir()?;

    // 1. Missing file -> DecodeError::Io
    let missing = dir.path().join("does_not_exist.mp3");
    assert!(matches!(
        FfmpegDecoder::open(&missing),
        Err(DecodeError::Io(_))
    ));

    // 2. Empty 0-byte file
    let empty = dir.path().join("empty.mp3");
    fs::write(&empty, b"")?;
    assert!(FfmpegDecoder::open(&empty).is_err());

    // 3. Random/garbage bytes across extensions
    let garbage: Vec<u8> = (0..4_096_u32)
        .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(13)) & 0xFF).unwrap_or(0))
        .collect();
    for ext in ["mp3", "flac", "wav", "aiff", "m4a"] {
        let bad_path = dir.path().join(format!("garbage.{ext}"));
        fs::write(&bad_path, &garbage)?;
        assert!(
            FfmpegDecoder::open(&bad_path).is_err(),
            "garbage.{ext} should fail to open"
        );
    }

    // 4. Truncated RIFF/WAVE header
    let trunc_wav = dir.path().join("truncated.wav");
    fs::write(&trunc_wav, b"RIFF\x24\x00\x00\x00WAVEfmt ")?;
    assert!(FfmpegDecoder::open(&trunc_wav).is_err());

    // 5. Image-only file (no audio stream) -> error
    if ffmpeg_available() {
        let cover = generate_cover_jpeg(dir.path())?;
        let res = FfmpegDecoder::open(&cover);
        assert!(
            matches!(
                res,
                Err(DecodeError::UnsupportedFormat(_) | DecodeError::OpenFailed { .. })
            ),
            "JPEG without audio stream must return clean error"
        );

        // 6. Valid MP3 heavily corrupted mid-stream: must never panic or hang!
        let valid_mp3 = dir.path().join("valid_src.mp3");
        run_ffmpeg(&[
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2",
            "-ac",
            "2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            &valid_mp3.to_string_lossy(),
        ])?;
        let mut corrupt_bytes = fs::read(&valid_mp3)?;
        let mid = corrupt_bytes.len() / 2;
        for b in &mut corrupt_bytes[mid..] {
            *b ^= 0xA5;
        }
        let corrupt_mp3 = dir.path().join("corrupt_mid.mp3");
        fs::write(&corrupt_mp3, &corrupt_bytes)?;
        if let Ok(mut dec) = FfmpegDecoder::open(&corrupt_mp3) {
            let mut chunk = DecodedChunk::new_default();
            for _ in 0..10_000 {
                match dec.read_chunk(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        }
    }

    Ok(())
}

#[test]
fn alac_m4a_tags_and_embedded_artwork() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let cover_path = generate_cover_jpeg(dir.path())?;
    let expected_jpeg = fs::read(&cover_path)?;

    let alac_path = dir.path().join("lossless.m4a");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=44100:d=2",
        "-i",
        &cover_path.to_string_lossy(),
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:a",
        "alac",
        "-sample_fmt",
        "s16p",
        "-c:v",
        "copy",
        "-disposition:v:0",
        "attached_pic",
        "-metadata",
        "title=ALAC Reference",
        "-metadata",
        "artist=OpenDJ Lab",
        "-metadata",
        "album=Lossless Suite",
        "-metadata",
        "genre=Techno",
        "-metadata",
        "date=2025",
        "-metadata",
        "track=7/10",
        &alac_path.to_string_lossy(),
    ])?;

    let expected_hash = compute_xxhash64(&fs::read(&alac_path)?);
    let alac = decode_all_stereo_f32(&alac_path, None)?;
    assert_eq!(alac.metadata.format, TrackFileFormat::M4aAlac);
    assert_eq!(alac.metadata.sample_rate_hz, 44_100);
    assert_eq!(alac.metadata.sample_depth, Some(16));
    assert_eq!(alac.frames(), 88_200);
    assert_eq!(alac.seek_index.audio_hash, Some(expected_hash));
    assert_eq!(alac.metadata.tags.title.as_deref(), Some("ALAC Reference"));
    assert_eq!(alac.metadata.tags.artist.as_deref(), Some("OpenDJ Lab"));
    assert_eq!(alac.metadata.tags.album.as_deref(), Some("Lossless Suite"));
    assert_eq!(alac.metadata.tags.genre.as_deref(), Some("Techno"));
    assert_eq!(alac.metadata.tags.year, Some(2025));
    assert_eq!(alac.metadata.tags.track_number, Some(7));
    let art = alac
        .metadata
        .tags
        .artwork
        .as_ref()
        .ok_or("expected embedded JPEG artwork in M4A ALAC")?;
    assert_eq!(art.mime_type, "image/jpeg");
    assert_eq!(art.data, expected_jpeg);
    assert_sine_properties(&alac.left, &alac.right, 44_100, 440.0, 0.5, 0.005, "ALAC");

    Ok(())
}

#[test]
fn flac_pvb2_caps_at_400_entries_for_many_frames() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let many_frame_flac = dir.path().join("many_frames.flac");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=44100:d=6",
        "-c:a",
        "flac",
        "-frame_size",
        "512",
        &many_frame_flac.to_string_lossy(),
    ])?;

    let flac_res = decode_all_stereo_f32(&many_frame_flac, None)?;
    assert_eq!(flac_res.metadata.format, TrackFileFormat::Flac);
    assert_eq!(flac_res.metadata.sample_depth, Some(24));
    assert!(
        flac_res.seek_index.flac_seek_points.len() > 400,
        "expected >400 raw FLAC frames, got {}",
        flac_res.seek_index.flac_seek_points.len()
    );
    assert!(matches!(
        flac_res.seek_index.seek_table,
        Some(SeekTable::Flac(_))
    ));
    if let Some(SeekTable::Flac(points)) = flac_res.seek_index.seek_table {
        assert_eq!(points.len(), opendj_decode::PVB2_MAX_SAMPLED_ENTRIES);
        assert_eq!(points[0].sample_number, 0);
        assert_eq!(points[0].stream_offset, 0);
        assert!(
            points
                .windows(2)
                .all(|w| w[0].sample_number < w[1].sample_number
                    && w[0].stream_offset < w[1].stream_offset)
        );
    }

    Ok(())
}

#[test]
fn chunk_size_invariance_and_multithreaded_send() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let flac_48k = dir.path().join("mt_48k.flac");
    let mp3_path = dir.path().join("chunk_test.mp3");

    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=48000:d=2",
        "-c:a",
        "flac",
        &flac_48k.to_string_lossy(),
    ])?;
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=44100:d=2",
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        &mp3_path.to_string_lossy(),
    ])?;

    let decode_with_chunk_cap = |path: &Path, cap: usize| -> Result<Vec<f32>, DecodeError> {
        let mut dec = FfmpegDecoder::open(path)?;
        let mut chunk = DecodedChunk::with_capacity(cap);
        let mut out = Vec::new();
        loop {
            let n = dec.read_chunk(&mut chunk)?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk.left);
        }
        Ok(out)
    };
    let pcm_512 = decode_with_chunk_cap(&mp3_path, 512)?;
    let pcm_4096 = decode_with_chunk_cap(&mp3_path, 4_096)?;
    let pcm_8192 = decode_with_chunk_cap(&mp3_path, 8_192)?;
    assert_eq!(pcm_512, pcm_4096);
    assert_eq!(pcm_4096, pcm_8192);

    let expected_flac_hash = compute_xxhash64(&fs::read(&flac_48k)?);
    let expected_mp3_hash = compute_xxhash64(&fs::read(&mp3_path)?);
    let mut handles = Vec::new();
    for i in 0..4_usize {
        let path = if i % 2 == 0 {
            flac_48k.clone()
        } else {
            mp3_path.clone()
        };
        let expected_hash = if i % 2 == 0 {
            expected_flac_hash
        } else {
            expected_mp3_hash
        };
        handles.push(std::thread::spawn(move || -> Result<(), DecodeError> {
            let decoded = decode_all_stereo_f32(&path, Some(44_100))?;
            assert_eq!(decoded.seek_index.audio_hash, Some(expected_hash));
            assert!(decoded.frames() >= 88_000);
            Ok(())
        }));
    }
    for handle in handles {
        let res = handle
            .join()
            .map_err(|_| "worker thread panicked during parallel decode")?;
        res?;
    }

    Ok(())
}

#[test]
fn resampled_seek_matches_sequential_decode() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let chirp_48k = dir.path().join("chirp_48k.flac");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.45*sin(2*PI*(220+160*t)*t)|0.45*cos(2*PI*(330+120*t)*t):s=48000:d=2",
        "-c:a",
        "flac",
        &chirp_48k.to_string_lossy(),
    ])?;

    let seq_44k = decode_all_stereo_f32(&chirp_48k, Some(44_100))?;
    let mut dec_44k = FfmpegDecoder::open_with_options(
        &chirp_48k,
        DecodeOptions {
            target_sample_rate: Some(44_100),
            ..DecodeOptions::default()
        },
    )?;
    let landed = dec_44k.seek_frame(22_050)?;
    assert_eq!(landed, 22_050);
    let mut chunk = DecodedChunk::new_default();
    let n = dec_44k.read_chunk(&mut chunk)?;
    assert_eq!(n, DECODED_CHUNK_FRAMES);

    let mut max_diff = 0.0_f32;
    for i in 0..n {
        let dl = (chunk.left[i] - seq_44k.left[22_050 + i]).abs();
        let dr = (chunk.right[i] - seq_44k.right[22_050 + i]).abs();
        max_diff = max_diff.max(dl).max(dr);
    }
    assert!(
        max_diff < 0.05,
        "resampled seek(22050) max diff {max_diff:.5} too large"
    );

    Ok(())
}
