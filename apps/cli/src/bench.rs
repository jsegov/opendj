//! `opendj bench` — headless synthetic multi-core analysis benchmark validating single-pass
//! SIMD DSP, atomic ANLZ serialization/writes, and batched `SQLite` WAL persistence throughput.

use std::f32::consts::TAU;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use opendj_analyzer::{AnalysisConfig, AnalyzerError, BatchAnalyzer, BatchJob, write_anlz_cache};
use opendj_core::{BeatAnalysisMode, TrackFileFormat, TrackId, TrackMetadata};
use opendj_db::{LibraryDb, TrackAnalysisUpdate, TrackSelector, TrackUpsert, f32_to_x100};
use opendj_decode::{AudioDecoder, MemoryPcmDecoder};
use serde::Serialize;

use crate::CliError;

const BENCH_SAMPLE_RATE: u32 = 44_100;

/// Benchmark configuration passed from the CLI.
#[derive(Debug, Clone, Copy)]
pub struct BenchArgs {
    pub tracks: usize,
    pub duration_secs: f64,
    pub workers: usize,
    pub beat_mode: BeatAnalysisMode,
}

/// Structured throughput telemetry reported by `opendj bench`.
#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub tracks: usize,
    pub duration_secs: f64,
    pub sample_rate_hz: u32,
    pub workers: usize,
    pub total_audio_secs: f64,
    pub dsp_elapsed_ms: u64,
    pub persist_elapsed_ms: u64,
    pub total_elapsed_ms: u64,
    pub ms_per_track: f64,
    pub tracks_per_sec: f64,
    pub realtime_factor: f64,
    pub anlz_bytes_written: u64,
    pub db_batches_committed: u64,
    pub projected_10k_minutes: f64,
}

/// Executes the end-to-end synthetic multi-core benchmark inside a temporary directory.
///
/// # Errors
/// Returns [`CliError`] on invalid arguments or pipeline/IO failure.
#[allow(clippy::too_many_lines)]
pub fn run_bench(args: BenchArgs) -> Result<BenchReport, CliError> {
    if args.tracks == 0 {
        return Err(CliError::InvalidArgument(
            "--tracks must be at least 1".to_owned(),
        ));
    }
    if !args.duration_secs.is_finite() || args.duration_secs <= 0.0 {
        return Err(CliError::InvalidArgument(
            "--duration-secs must be a positive finite number".to_owned(),
        ));
    }

    let tmp_dir = tempfile::tempdir()?;
    let db_path = tmp_dir.path().join("bench.db");
    let cache_dir = tmp_dir.path().join("anlz");
    fs::create_dir_all(&cache_dir)?;

    let (base_left, base_right) = synthesize_dance_track(BENCH_SAMPLE_RATE, args.duration_secs);
    let shared_left = Arc::new(base_left);
    let shared_right = Arc::new(base_right);

    let cfg = AnalysisConfig {
        beat_mode: args.beat_mode,
        dsp_workers: args.workers,
        ..AnalysisConfig::default()
    };
    let analyzer = BatchAnalyzer::new(cfg)?;
    let workers = analyzer.worker_count();

    let mut track_ids = Vec::with_capacity(args.tracks);
    let mut jobs = Vec::with_capacity(args.tracks);
    for idx in 0..args.tracks {
        let track_id = TrackId::new();
        track_ids.push(track_id);
        let l = Arc::clone(&shared_left);
        let r = Arc::clone(&shared_right);
        jobs.push(BatchJob::new(
            track_id,
            format!("?/bench_{idx:05}.wav"),
            move || {
                let dec = MemoryPcmDecoder::new(BENCH_SAMPLE_RATE, (*l).clone(), (*r).clone())
                    .map_err(AnalyzerError::from)?;
                let boxed: Box<dyn AudioDecoder> = Box::new(dec);
                Ok(boxed)
            },
        ));
    }

    let total_started = Instant::now();
    let dsp_started = Instant::now();
    let results = analyzer.analyze_batch(jobs, |_| {});
    let dsp_elapsed_ms = elapsed_ms_u64(dsp_started);

    let persist_started = Instant::now();
    let db = LibraryDb::open(&db_path)?;
    let writer = db.writer();
    let mut anlz_bytes_written = 0_u64;

    for (idx, (track_id, bundle_res)) in track_ids.into_iter().zip(results).enumerate() {
        let bundle = bundle_res?;
        let paths = write_anlz_cache(&cache_dir, track_id, &bundle)?;
        anlz_bytes_written = anlz_bytes_written
            .saturating_add(fs::metadata(&paths.dat)?.len())
            .saturating_add(fs::metadata(&paths.ext)?.len())
            .saturating_add(fs::metadata(&paths.ex2)?.len());

        let file_path = format!("/bench/track_{idx:05}.wav");
        let bpm_x100 = bundle
            .beat_grid
            .as_ref()
            .and_then(opendj_core::BeatGrid::average_bpm_x100);
        let duration_ms = u32::try_from(
            bundle
                .total_samples
                .saturating_mul(1_000)
                .checked_div(u64::from(BENCH_SAMPLE_RATE))
                .unwrap_or(0),
        )
        .unwrap_or(u32::MAX);

        let meta = TrackMetadata {
            id: track_id,
            numeric_id: None,
            audio_hash: bundle.audio_hash,
            file_path: file_path.clone(),
            file_format: TrackFileFormat::Wav,
            file_size_bytes: bundle.total_samples.saturating_mul(8),
            title: format!("Bench Track {idx:05}"),
            artist: "OpenDJ Bench".to_owned(),
            album: Some("Synthetic Suite".to_owned()),
            album_artist: None,
            remixer: None,
            composer: None,
            genre: Some("House".to_owned()),
            label: None,
            comment: None,
            isrc: None,
            track_number: u16::try_from(idx + 1).ok(),
            disc_number: None,
            year: Some(2026),
            duration_ms,
            sample_rate_hz: BENCH_SAMPLE_RATE,
            channels: 2,
            bitrate_kbps: Some(1_411),
            bpm_x100,
            key: bundle.key,
            rating: 0,
            color_id: None,
            play_count: 0,
            date_added: None,
            artwork_id: None,
            disable_quantize: false,
            hot_cue_auto_load: true,
            analysis_data_path: Some(paths.dir.to_string_lossy().into_owned()),
        };

        let mut upsert = TrackUpsert::from_metadata(meta);
        upsert.anlz_dir = Some(paths.dir.to_string_lossy().into_owned());
        upsert.anlz_version = Some(1);
        if let Some(loudness) = bundle.loudness {
            upsert = upsert.with_loudness(loudness);
        }

        let phrases = (!bundle.phrases.is_empty()).then_some(bundle.phrases);
        writer.upsert_track(upsert)?;
        writer.update_analysis(TrackAnalysisUpdate {
            target: TrackSelector::FilePath(file_path),
            audio_hash: bundle.audio_hash,
            duration_ms: Some(duration_ms),
            sample_rate_hz: Some(BENCH_SAMPLE_RATE),
            channels: Some(2),
            bitrate_kbps: Some(1_411),
            bpm_x100,
            key: bundle.key,
            lufs_x100: bundle.loudness.and_then(|l| f32_to_x100(l.integrated_lufs)),
            true_peak_x100: bundle.loudness.and_then(|l| f32_to_x100(l.true_peak_dbtp)),
            auto_gain_x100: bundle.loudness.and_then(|l| f32_to_x100(l.auto_gain_db)),
            anlz_dir: Some(paths.dir.to_string_lossy().into_owned()),
            anlz_version: Some(opendj_analyzer::LOCAL_ANLZ_VERSION),
            analyzed_at: None,
            beat_grid: bundle.beat_grid,
            mir_features: bundle.mir_features,
            phrases,
        })?;
    }
    db.flush()?;

    let persist_elapsed_ms = elapsed_ms_u64(persist_started);
    let total_secs = total_started.elapsed().as_secs_f64();
    let total_elapsed_ms = elapsed_ms_u64(total_started);

    #[allow(clippy::cast_precision_loss)]
    let tracks_f = args.tracks as f64;
    let total_audio_secs = tracks_f * args.duration_secs;
    let ms_per_track = (total_secs * 1_000.0) / tracks_f;
    let tracks_per_sec = if total_secs > 0.0 {
        tracks_f / total_secs
    } else {
        0.0
    };
    let realtime_factor = if total_secs > 0.0 {
        total_audio_secs / total_secs
    } else {
        0.0
    };
    let projected_10k_minutes = if tracks_per_sec > 0.0 {
        (10_000.0 / tracks_per_sec) / 60.0
    } else {
        0.0
    };

    Ok(BenchReport {
        tracks: args.tracks,
        duration_secs: args.duration_secs,
        sample_rate_hz: BENCH_SAMPLE_RATE,
        workers,
        total_audio_secs,
        dsp_elapsed_ms,
        persist_elapsed_ms,
        total_elapsed_ms,
        ms_per_track,
        tracks_per_sec,
        realtime_factor,
        anlz_bytes_written,
        db_batches_committed: db.writer_metrics().batches_committed,
        projected_10k_minutes,
    })
}

/// Generates a deterministic 128 BPM 4-on-the-floor kick + Am triad stereo track for benchmarking.
fn synthesize_dance_track(sample_rate_hz: u32, duration_secs: f64) -> (Vec<f32>, Vec<f32>) {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total_frames = ((f64::from(sample_rate_hz) * duration_secs).round() as usize).max(4_096);
    #[allow(clippy::cast_precision_loss)]
    let sr_f = sample_rate_hz as f32;
    let beat_period = (sr_f * 60.0) / 128.0;

    let mut left = Vec::with_capacity(total_frames);
    let mut right = Vec::with_capacity(total_frames);

    for i in 0..total_frames {
        #[allow(clippy::cast_precision_loss)]
        let fi = i as f32;
        let t = fi / sr_f;
        let beat_phase = (fi % beat_period) / sr_f;

        // 4-on-the-floor kick envelope + Am chord (A3=220, C4=261.63, E4=329.63 Hz) + offbeat shimmer
        let kick = (-beat_phase * 28.0).exp() * (TAU * 58.0 * beat_phase).sin() * 0.55;
        let chord = 0.12 * (TAU * 220.0 * t).sin()
            + 0.10 * (TAU * 261.63 * t).sin()
            + 0.08 * (TAU * 329.63 * t).sin();
        let hi_shimmer = 0.04 * (TAU * 6_200.0 * t).sin() * ((-beat_phase * 18.0).exp());

        let l = (kick + chord + hi_shimmer).clamp(-0.98, 0.98);
        let r = (kick + chord - hi_shimmer).clamp(-0.98, 0.98);
        left.push(l);
        right.push(r);
    }

    (left, right)
}

fn elapsed_ms_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}
