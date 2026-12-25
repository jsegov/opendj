//! `opendj analyze` — single-pass incremental folder/file scanner, `FFmpeg` decoder,
//! `BatchAnalyzer` DSP/ML pipeline, atomic ANLZ cache writer, and batched `SQLite` WAL persistence.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use indicatif::{ProgressBar, ProgressStyle};
use opendj_analyzer::{
    AnalysisConfig, AnalyzerError, BatchAnalyzer, BatchJob, LOCAL_ANLZ_VERSION, OnnxBeatConfig,
    write_anlz_cache,
};
use opendj_core::{AnalysisBundle, BeatAnalysisMode, MusicalKey, TrackId, TrackMetadata};
use opendj_db::{
    ArtworkInput, FileStatEntry, FolderScanResult, LibraryDb, ScannedFile, TrackAnalysisUpdate,
    TrackSelector, TrackUpsert, detect_audio_format, f32_to_x100,
};
use opendj_decode::{AudioDecoder, DecodeOptions, FfmpegDecoder, StreamMetadata, compute_xxhash64};
use opendj_export::{artwork_cache_dir_for_anlz, cache_artwork_thumbnail};
use serde::Serialize;

use crate::CliError;

/// Arguments for running `opendj analyze`.
#[derive(Debug, Clone)]
pub struct AnalyzeArgs {
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub target: PathBuf,
    pub beat_mode: BeatAnalysisMode,
    pub model_path: Option<PathBuf>,
    pub workers: usize,
    pub quiet: bool,
}

/// Summary report emitted by `opendj analyze`.
#[derive(Debug, Clone, Serialize)]
pub struct AnalyzeSummary {
    pub db_path: String,
    pub cache_dir: String,
    pub target: String,
    pub workers: usize,
    pub scanned_new: usize,
    pub scanned_modified: usize,
    pub skipped_unchanged: usize,
    pub ignored_files: usize,
    pub analyzed: usize,
    pub failed: usize,
    pub db_batches_committed: u64,
    pub elapsed_ms: u64,
    pub tracks_per_sec: f64,
    pub errors: Vec<String>,
}

struct PendingTrackJob {
    scanned: ScannedFile,
    track_id: TrackId,
    probed_meta: Arc<Mutex<Option<StreamMetadata>>>,
}

/// Runs incremental scanning, single-pass analysis, atomic ANLZ writing, and batched DB commits.
///
/// # Errors
/// Returns [`CliError`] if opening the DB, scanning the target, or initializing the analyzer fails.
pub fn run_analyze(args: &AnalyzeArgs) -> Result<AnalyzeSummary, CliError> {
    let started = Instant::now();
    let db = LibraryDb::open(&args.db_path)?;
    fs::create_dir_all(&args.cache_dir)?;

    let existing_stats = db.file_stats_map()?;
    let scan = scan_target(&db, &args.target, &existing_stats)?;

    let mut work: Vec<ScannedFile> =
        Vec::with_capacity(scan.new_files.len() + scan.modified_files.len());
    work.extend(scan.new_files.iter().cloned());
    work.extend(scan.modified_files.iter().cloned());

    let mut cfg = AnalysisConfig {
        beat_mode: args.beat_mode,
        dsp_workers: args.workers,
        ..AnalysisConfig::default()
    };
    if let Some(model_path) = &args.model_path {
        cfg.onnx_beat = Some(OnnxBeatConfig::new(model_path));
    }

    let effective_workers = cfg.effective_workers();
    if work.is_empty() {
        let elapsed_ms = elapsed_ms_u64(started);
        return Ok(AnalyzeSummary {
            db_path: args.db_path.display().to_string(),
            cache_dir: args.cache_dir.display().to_string(),
            target: args.target.display().to_string(),
            workers: effective_workers,
            scanned_new: scan.new_files.len(),
            scanned_modified: scan.modified_files.len(),
            skipped_unchanged: scan.unchanged_count,
            ignored_files: scan.ignored_count,
            analyzed: 0,
            failed: 0,
            db_batches_committed: db.writer_metrics().batches_committed,
            elapsed_ms,
            tracks_per_sec: 0.0,
            errors: Vec::new(),
        });
    }

    let batch_analyzer = BatchAnalyzer::new(cfg)?;
    let progress = build_progress_bar(work.len() as u64, args.quiet);
    let writer = db.writer();

    let mut analyzed = 0_usize;
    let mut failed = 0_usize;
    let mut errors = Vec::new();
    let chunk_size = (effective_workers.saturating_mul(4)).max(32);

    for slice in work.chunks(chunk_size) {
        let (pending, jobs) = prepare_batch_jobs(slice, &existing_stats);
        let pb = progress.clone();
        let results = batch_analyzer.analyze_batch(jobs, move |_| {
            pb.inc(1);
        });

        for (job_info, res) in pending.into_iter().zip(results) {
            match res {
                Ok(bundle) => {
                    if let Err(err) =
                        persist_analyzed_track(&db, &writer, &args.cache_dir, &job_info, bundle)
                    {
                        failed += 1;
                        errors.push(format!("{}: {err}", job_info.scanned.file_path));
                    } else {
                        analyzed += 1;
                    }
                }
                Err(err) => {
                    failed += 1;
                    errors.push(format!("{}: {err}", job_info.scanned.file_path));
                }
            }
        }
    }

    db.flush()?;
    progress.finish_and_clear();

    let elapsed_secs = started.elapsed().as_secs_f64();
    let elapsed_ms = elapsed_ms_u64(started);
    #[allow(clippy::cast_precision_loss)]
    let tracks_per_sec = if elapsed_secs > 0.0 {
        (analyzed as f64) / elapsed_secs
    } else {
        0.0
    };

    Ok(AnalyzeSummary {
        db_path: args.db_path.display().to_string(),
        cache_dir: args.cache_dir.display().to_string(),
        target: args.target.display().to_string(),
        workers: batch_analyzer.worker_count(),
        scanned_new: scan.new_files.len(),
        scanned_modified: scan.modified_files.len(),
        skipped_unchanged: scan.unchanged_count,
        ignored_files: scan.ignored_count,
        analyzed,
        failed,
        db_batches_committed: db.writer_metrics().batches_committed,
        elapsed_ms,
        tracks_per_sec,
        errors,
    })
}

fn scan_target(
    db: &LibraryDb,
    target: &Path,
    existing: &HashMap<String, FileStatEntry>,
) -> Result<FolderScanResult, CliError> {
    let meta = fs::metadata(target)?;
    if meta.is_dir() {
        return Ok(db.scan_audio_folder(target)?);
    }

    let Some(format) = detect_audio_format(target) else {
        return Err(CliError::UnsupportedFile(format!(
            "'{}' does not have a supported audio file extension",
            target.display()
        )));
    };

    let file_size = meta.len();
    let mtime_ns = metadata_mtime_ns(&meta);
    let file_path = target.to_string_lossy().into_owned();
    let mut scan = FolderScanResult::default();

    match existing.get(&file_path) {
        None => scan.new_files.push(ScannedFile {
            path: target.to_path_buf(),
            file_path,
            format,
            file_size,
            mtime_ns,
        }),
        Some(stat) if stat.file_size == file_size && stat.mtime_ns == mtime_ns => {
            scan.unchanged_count = 1;
        }
        Some(_) => scan.modified_files.push(ScannedFile {
            path: target.to_path_buf(),
            file_path,
            format,
            file_size,
            mtime_ns,
        }),
    }
    Ok(scan)
}

fn prepare_batch_jobs(
    files: &[ScannedFile],
    existing: &HashMap<String, FileStatEntry>,
) -> (Vec<PendingTrackJob>, Vec<BatchJob>) {
    let mut pending = Vec::with_capacity(files.len());
    let mut jobs = Vec::with_capacity(files.len());

    for scanned in files {
        let track_id = existing
            .get(&scanned.file_path)
            .map_or_else(TrackId::new, |stat| stat.uuid);
        let file_name = scanned
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("track");
        let ppth = format!("?/{file_name}");
        let probed_meta: Arc<Mutex<Option<StreamMetadata>>> = Arc::new(Mutex::new(None));
        let probed_slot = Arc::clone(&probed_meta);
        let path_clone = scanned.path.clone();

        let job = BatchJob::new(track_id, ppth, move || {
            let decoder = FfmpegDecoder::open_with_options(
                &path_clone,
                DecodeOptions {
                    target_sample_rate: Some(44_100),
                    compute_hash: true,
                    capture_seek_index: true,
                },
            )
            .map_err(AnalyzerError::from)?;
            if let Ok(mut guard) = probed_slot.lock() {
                *guard = Some(decoder.metadata().clone());
            }
            let boxed: Box<dyn AudioDecoder> = Box::new(decoder);
            Ok(boxed)
        });

        pending.push(PendingTrackJob {
            scanned: scanned.clone(),
            track_id,
            probed_meta,
        });
        jobs.push(job);
    }

    (pending, jobs)
}

fn persist_analyzed_track(
    db: &LibraryDb,
    writer: &opendj_db::DbWriterHandle,
    cache_dir: &Path,
    job: &PendingTrackJob,
    bundle: AnalysisBundle,
) -> Result<(), CliError> {
    let anlz_paths = write_anlz_cache(cache_dir, job.track_id, &bundle)?;
    let anlz_dir = anlz_paths.dir.to_string_lossy().into_owned();
    let probed = job.probed_meta.lock().ok().and_then(|mut g| g.take());

    let artwork_cache_dir = artwork_cache_dir_for_anlz(cache_dir);
    let artwork_id = if let Some(art) = probed.as_ref().and_then(|m| m.tags.artwork.as_ref()) {
        let art_hash = compute_xxhash64(&art.data).to_hex();
        match cache_artwork_thumbnail(&artwork_cache_dir, &art_hash, &art.data, &art.mime_type) {
            Ok(cached) => {
                let id = db.upsert_artwork(ArtworkInput {
                    hash: cached.hash,
                    mime_type: cached.mime_type,
                    bytes: None,
                    local_path: Some(cached.local_path.to_string_lossy().into_owned()),
                    width: cached.width,
                    height: cached.height,
                })?;
                Some(id)
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    file = %job.scanned.file_path,
                    "failed to cache external artwork thumbnail; skipping cover art"
                );
                None
            }
        }
    } else {
        None
    };

    let now_secs = now_unix_secs();
    let detected_bpm_x100 = bundle
        .beat_grid
        .as_ref()
        .and_then(opendj_core::BeatGrid::average_bpm_x100);
    let detected_key = bundle.key;

    let metadata = build_track_metadata(
        job,
        probed.as_ref(),
        &bundle,
        &anlz_dir,
        detected_bpm_x100,
        detected_key,
    );

    let mut upsert = TrackUpsert::from_metadata(metadata);
    upsert.mtime_ns = job.scanned.mtime_ns;
    upsert.artwork_id = artwork_id;
    upsert.anlz_dir = Some(anlz_dir.clone());
    upsert.anlz_version = Some(LOCAL_ANLZ_VERSION);
    upsert.analyzed_at = Some(now_secs);
    if let Some(loudness) = bundle.loudness {
        upsert = upsert.with_loudness(loudness);
    }

    let duration_ms = upsert.metadata.duration_ms;
    let sample_rate_hz = upsert.metadata.sample_rate_hz;
    let channels = upsert.metadata.channels;
    let bitrate_kbps = upsert.metadata.bitrate_kbps;
    let lufs_x100 = bundle.loudness.and_then(|l| f32_to_x100(l.integrated_lufs));
    let true_peak_x100 = bundle.loudness.and_then(|l| f32_to_x100(l.true_peak_dbtp));
    let auto_gain_x100 = bundle.loudness.and_then(|l| f32_to_x100(l.auto_gain_db));

    let phrases = (!bundle.phrases.is_empty()).then_some(bundle.phrases);
    writer.upsert_track(upsert)?;
    writer.update_analysis(TrackAnalysisUpdate {
        target: TrackSelector::FilePath(job.scanned.file_path.clone()),
        audio_hash: bundle.audio_hash,
        duration_ms: Some(duration_ms),
        sample_rate_hz: Some(sample_rate_hz),
        channels: Some(channels),
        bitrate_kbps,
        bpm_x100: detected_bpm_x100,
        key: detected_key,
        lufs_x100,
        true_peak_x100,
        auto_gain_x100,
        anlz_dir: Some(anlz_dir),
        anlz_version: Some(LOCAL_ANLZ_VERSION),
        analyzed_at: Some(now_secs),
        beat_grid: bundle.beat_grid,
        mir_features: bundle.mir_features,
        phrases,
    })?;

    Ok(())
}

fn build_track_metadata(
    job: &PendingTrackJob,
    probed: Option<&StreamMetadata>,
    bundle: &AnalysisBundle,
    anlz_dir: &str,
    detected_bpm_x100: Option<u16>,
    detected_key: Option<MusicalKey>,
) -> TrackMetadata {
    let fallback_title = job
        .scanned
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Untitled")
        .to_owned();

    let tags = probed.map(|m| &m.tags);
    let title = tags
        .and_then(|t| t.title.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_title);
    let artist = tags
        .and_then(|t| t.artist.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Unknown Artist".to_owned());

    let computed_duration_ms = u32::try_from(
        bundle
            .total_samples
            .saturating_mul(1_000)
            .checked_div(u64::from(bundle.sample_rate_hz))
            .unwrap_or(0),
    )
    .unwrap_or(u32::MAX);

    let key = detected_key.or_else(|| {
        tags.and_then(|t| t.initial_key.as_deref())
            .and_then(|s| MusicalKey::parse(s).ok())
    });

    TrackMetadata {
        id: job.track_id,
        numeric_id: None,
        audio_hash: bundle.audio_hash,
        file_path: job.scanned.file_path.clone(),
        file_format: probed.map_or(job.scanned.format, |m| m.format),
        file_size_bytes: job.scanned.file_size,
        title,
        artist,
        album: tags.and_then(|t| t.album.clone()),
        album_artist: tags.and_then(|t| t.album_artist.clone()),
        remixer: tags.and_then(|t| t.remixer.clone()),
        composer: tags.and_then(|t| t.composer.clone()),
        genre: tags.and_then(|t| t.genre.clone()),
        label: tags.and_then(|t| t.label.clone()),
        comment: tags.and_then(|t| t.comment.clone()),
        isrc: tags.and_then(|t| t.isrc.clone()),
        track_number: tags.and_then(|t| t.track_number),
        disc_number: tags.and_then(|t| t.disc_number),
        year: tags.and_then(|t| t.year),
        duration_ms: probed
            .and_then(|m| m.duration_ms)
            .unwrap_or(computed_duration_ms),
        sample_rate_hz: probed.map_or(bundle.sample_rate_hz, |m| m.sample_rate_hz),
        channels: probed.map_or(2, |m| m.channels),
        bitrate_kbps: probed.and_then(|m| m.bitrate_kbps),
        bpm_x100: detected_bpm_x100.or_else(|| tags.and_then(|t| t.bpm_x100)),
        key,
        rating: 0,
        color_id: None,
        play_count: 0,
        date_added: None,
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(anlz_dir.to_owned()),
    }
}

fn build_progress_bar(len: u64, quiet: bool) -> ProgressBar {
    if quiet {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(len);
    if let Ok(style) = ProgressStyle::with_template(
        "[{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} tracks ({per_sec}, ETA {eta})",
    ) {
        pb.set_style(style.progress_chars("#>-"));
    }
    pb
}

fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    let Ok(modified) = meta.modified() else {
        return 0;
    };
    match modified.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => {
            let neg = i64::try_from(err.duration().as_nanos()).unwrap_or(i64::MAX);
            neg.saturating_neg()
        }
    }
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

fn elapsed_ms_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}
