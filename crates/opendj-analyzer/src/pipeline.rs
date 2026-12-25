//! Single-pass streaming track analyzer, atomic zero-`_fsync` ANLZ cache writer, and bounded
//! `P`-worker [`BatchAnalyzer`] pipeline (ADR 0004).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use opendj_core::{AnalysisBundle, AudioHash, TrackId};
use opendj_decode::{AudioDecoder, DecodedChunk};
use opendj_formats::anlz::AnlzFile;
use xxhash_rust::xxh64::Xxh64;

use crate::beat::{BeatTracker, BpmRange, DspBeatTracker, OnnxBeatBatcher};
use crate::loudness::LoudnessAnalyzer;
use crate::stft::StreamingStft;
use crate::waveforms::WaveformEngine;
use crate::{AnalysisConfig, AnalyzerError, Result};

static TMP_FILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Filesystem paths written by [`write_anlz_cache`] for one analyzed track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnlzCachePaths {
    /// Sharded track ANLZ directory (`<cache_root>/<uuid[0..3]>/<uuid[3..]>`).
    pub dir: PathBuf,
    /// Path to `ANLZ0000.DAT`.
    pub dat: PathBuf,
    /// Path to `ANLZ0000.EXT`.
    pub ext: PathBuf,
    /// Path to `ANLZ0000.2EX`.
    pub ex2: PathBuf,
}

/// Analyzes an audio stream in a **single streaming pass** of `4,096`-frame L1D-resident stereo
/// `f32` chunks, fusing SIMD waveforms, BS.1770-4 loudness, shared STFT/24-key detection,
/// beatgrid tracking, inline seek table capture, and `xxHash64` digesting.
///
/// Uses the offline clean-room [`DspBeatTracker`]. To share a persistent [`OnnxBeatBatcher`] or
/// custom [`BeatTracker`] across tracks, call [`analyze_decoder_with_tracker`] or [`BatchAnalyzer`].
///
/// # Errors
/// Returns [`AnalyzerError`] on decode failure, zero-length/invalid stream, or validation error.
pub fn analyze_decoder(
    decoder: &mut dyn AudioDecoder,
    config: &AnalysisConfig,
) -> Result<AnalysisBundle> {
    analyze_decoder_with_tracker(decoder, config, &DspBeatTracker)
}

/// Runs the single-pass streaming track analysis using a caller-supplied [`BeatTracker`]
/// (e.g. a shared persistent [`OnnxBeatBatcher`], [`crate::beat::OnnxBeatEngine`], or
/// [`DspBeatTracker`]).
///
/// # Errors
/// Returns [`AnalyzerError`] on decode failure, invalid configuration/stream, ML failure, or
/// domain invariant violation.
pub fn analyze_decoder_with_tracker(
    decoder: &mut dyn AudioDecoder,
    config: &AnalysisConfig,
    tracker: &dyn BeatTracker,
) -> Result<AnalysisBundle> {
    let bpm_range = BpmRange::new(config.min_bpm, config.max_bpm)?;
    let meta = decoder.metadata().clone();
    if meta.sample_rate_hz == 0 {
        return Err(AnalyzerError::InvalidInput(
            "sample_rate_hz must be non-zero",
        ));
    }

    let sr = meta.sample_rate_hz;
    let est_frames = meta.total_frames;

    let mut chunk = DecodedChunk::new_default();
    let mut waveform_engine = WaveformEngine::new(sr, est_frames);
    let mut loudness_analyzer = LoudnessAnalyzer::new(sr, config.target_lufs, est_frames);
    let mut stft = StreamingStft::with_defaults(sr, config.stft_fps, est_frames);
    let mut fallback_hasher = Xxh64::new(0);
    let mut total_samples = 0_u64;

    loop {
        let frames_read = decoder.read_chunk(&mut chunk)?;
        if frames_read == 0 {
            break;
        }
        let (left, right) = chunk.stereo_planes();
        let n = left.len();
        if n == 0 {
            break;
        }

        waveform_engine.process_chunk(left, right);
        loudness_analyzer.process_chunk(left, right);
        stft.process_chunk(left, right);

        for &s in left {
            fallback_hasher.update(&s.to_le_bytes());
        }
        for &s in right {
            fallback_hasher.update(&s.to_le_bytes());
        }
        total_samples = total_samples.saturating_add(n as u64);
    }

    if total_samples == 0 {
        return Err(AnalyzerError::InvalidInput(
            "audio stream produced zero decoded frames",
        ));
    }

    let waveforms = waveform_engine.finish();
    let loudness = loudness_analyzer.finish();
    let (mel, key_estimate) = stft.finish();
    let beat_grid = tracker.track_beats(&mel, sr, config.beat_mode, bpm_range)?;

    let inline = decoder.inline_seek_index();
    let audio_hash = inline
        .audio_hash
        .or_else(|| Some(AudioHash::new(fallback_hasher.digest())));

    let track_id = config.track_id.unwrap_or_default();
    let audio_path = config
        .audio_path
        .clone()
        .unwrap_or_else(|| format!("?/{track_id}.{}", meta.format.extension()));

    let bundle = AnalysisBundle {
        track_id,
        audio_hash,
        audio_path,
        total_samples,
        sample_rate_hz: sr,
        beat_grid: Some(beat_grid),
        key: key_estimate.map(|est| est.key),
        loudness: Some(loudness),
        waveforms,
        cues: Vec::new(),
        seek_table: inline.seek_table,
        song_structure: None,
        vocal_presence: None,
        mir_features: None,
        phrases: Vec::new(),
    };
    bundle.validate()?;
    Ok(bundle)
}

/// Serializes complete `.DAT`, `.EXT`, and `.2EX` ANLZ containers in RAM via `opendj-formats`
/// and writes each file **once** atomically under
/// `<cache_root>/<uuid[0..3]>/<uuid[3..]>/ANLZ0000.{DAT,EXT,2EX}` with zero per-file `_fsync()`.
///
/// # Errors
/// Returns [`AnalyzerError::Format`] if ANLZ serialization fails or [`AnalyzerError::Io`] on
/// filesystem errors.
pub fn write_anlz_cache(
    cache_root: &Path,
    track_uuid: TrackId,
    bundle: &AnalysisBundle,
) -> Result<AnlzCachePaths> {
    let dat_bytes = AnlzFile::build_dat(bundle)?.to_bytes()?;
    let ext_bytes = AnlzFile::build_ext(bundle, false)?.to_bytes()?;
    let bands3_bytes = AnlzFile::build_ex2(bundle)?.to_bytes()?;

    let (prefix, rest) = track_uuid.local_anlz_shard();
    let dir = cache_root.join(prefix).join(rest);
    fs::create_dir_all(&dir)?;

    let dat = dir.join("ANLZ0000.DAT");
    let ext = dir.join("ANLZ0000.EXT");
    let ex2 = dir.join("ANLZ0000.2EX");

    write_atomic_no_fsync(&dat, &dat_bytes)?;
    write_atomic_no_fsync(&ext, &ext_bytes)?;
    write_atomic_no_fsync(&ex2, &bands3_bytes)?;

    Ok(AnlzCachePaths { dir, dat, ext, ex2 })
}

/// Atomically writes `bytes` to `target` via a same-directory temporary file + `rename` with
/// **zero** per-file `_fsync()` (matching ADR 0004 zero write-amplification local persistence).
fn write_atomic_no_fsync(target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ANLZ0000");
    let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
    let tmp_path = target.with_file_name(tmp_name);

    {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
    }

    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Progress update emitted after each track finishes inside [`BatchAnalyzer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchProgress {
    /// Number of tracks completed so far (`1..=total`).
    pub completed: usize,
    /// Total number of tracks submitted to this batch run.
    pub total: usize,
    /// Identifier of the track that just finished.
    pub track_id: TrackId,
    /// `true` if analysis succeeded, `false` if it returned an error.
    pub succeeded: bool,
}

/// Single track job submitted to [`BatchAnalyzer::analyze_batch`].
pub struct BatchJob {
    /// Track identifier embedded into the resulting [`AnalysisBundle`].
    pub track_id: TrackId,
    /// Audio path recorded in ANLZ `PPTH` (e.g. `"?/track.flac"`).
    pub audio_path: String,
    /// Lazy decoder constructor invoked inside a bounded DSP worker thread so file handles and
    /// decode buffers stay bounded to `P` concurrent tracks.
    pub open_decoder: Box<dyn FnOnce() -> Result<Box<dyn AudioDecoder>> + Send>,
}

impl std::fmt::Debug for BatchJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchJob")
            .field("track_id", &self.track_id)
            .field("audio_path", &self.audio_path)
            .finish_non_exhaustive()
    }
}

impl BatchJob {
    /// Creates a [`BatchJob`] with a lazy decoder factory.
    #[must_use]
    pub fn new<F>(track_id: TrackId, audio_path: impl Into<String>, open_decoder: F) -> Self
    where
        F: FnOnce() -> Result<Box<dyn AudioDecoder>> + Send + 'static,
    {
        Self {
            track_id,
            audio_path: audio_path.into(),
            open_decoder: Box::new(open_decoder),
        }
    }
}

/// Bounded `P`-worker (`P = available_parallelism`, zero nested thread pools!) batch analysis
/// orchestrator coordinating single-pass CPU DSP workers with an optional persistent
/// [`OnnxBeatBatcher`] and progress reporting.
pub struct BatchAnalyzer {
    config: AnalysisConfig,
    tracker: Arc<dyn BeatTracker>,
}

impl std::fmt::Debug for BatchAnalyzer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchAnalyzer")
            .field("config", &self.config)
            .field("workers", &self.config.effective_workers())
            .finish_non_exhaustive()
    }
}

impl BatchAnalyzer {
    /// Constructs a [`BatchAnalyzer`] from `config`.
    ///
    /// When `config.onnx_beat` is `Some(...)`, loads the ONNX model **once** into a persistent
    /// cross-track [`OnnxBeatBatcher`]. When `None`, uses the offline clean-room [`DspBeatTracker`].
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if `config` has an invalid BPM range or ONNX initialization fails.
    pub fn new(config: AnalysisConfig) -> Result<Self> {
        let _ = BpmRange::new(config.min_bpm, config.max_bpm)?;
        let tracker: Arc<dyn BeatTracker> = if let Some(onnx_cfg) = config.onnx_beat.clone() {
            Arc::new(OnnxBeatBatcher::from_config(onnx_cfg)?)
        } else {
            Arc::new(DspBeatTracker)
        };
        Ok(Self { config, tracker })
    }

    /// Constructs a [`BatchAnalyzer`] with an explicit shared [`BeatTracker`] (e.g. a pre-spawned
    /// [`OnnxBeatBatcher`] or custom test tracker).
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if `config` has an invalid BPM range.
    pub fn with_tracker(config: AnalysisConfig, tracker: Arc<dyn BeatTracker>) -> Result<Self> {
        let _ = BpmRange::new(config.min_bpm, config.max_bpm)?;
        Ok(Self { config, tracker })
    }

    /// Returns the number of bounded DSP worker threads used by this pipeline.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.config.effective_workers()
    }

    /// Analyzes `jobs` across at most `P = effective_workers()` bounded worker threads (zero
    /// nested thread pools), preserving input order in the returned `Vec<Result<AnalysisBundle>>`
    /// and invoking `on_progress` after each track completes.
    pub fn analyze_batch<P>(
        &self,
        jobs: Vec<BatchJob>,
        on_progress: P,
    ) -> Vec<Result<AnalysisBundle>>
    where
        P: Fn(BatchProgress) + Send + Sync,
    {
        let total = jobs.len();
        if total == 0 {
            return Vec::new();
        }

        let workers = self.config.effective_workers().min(total).max(1);
        let (job_tx, job_rx) = crossbeam_channel::bounded::<(usize, BatchJob)>(workers * 2);
        let (res_tx, res_rx) = crossbeam_channel::bounded::<(usize, Result<AnalysisBundle>)>(total);
        let completed = AtomicUsize::new(0);

        thread::scope(|scope| {
            let mut spawned = 0_usize;

            // Spawn bounded P worker threads (each strictly single-threaded inside its DSP pass).
            for worker_idx in 0..workers {
                let rx = job_rx.clone();
                let tx = res_tx.clone();
                let base_cfg = self.config.clone();
                let tracker = Arc::clone(&self.tracker);
                let completed_ref = &completed;
                let progress_ref = &on_progress;

                let builder = thread::Builder::new().name(format!("opendj-dsp-{worker_idx}"));
                let spawn_res = builder.spawn_scoped(scope, move || {
                    while let Ok((idx, job)) = rx.recv() {
                        let track_id = job.track_id;
                        let mut track_cfg = base_cfg.clone();
                        track_cfg.track_id = Some(track_id);
                        track_cfg.audio_path = Some(job.audio_path);

                        let outcome = (job.open_decoder)().and_then(|mut dec| {
                            analyze_decoder_with_tracker(dec.as_mut(), &track_cfg, tracker.as_ref())
                        });
                        let succeeded = outcome.is_ok();
                        let done_count = completed_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        progress_ref(BatchProgress {
                            completed: done_count,
                            total,
                            track_id,
                            succeeded,
                        });
                        let _ = tx.send((idx, outcome));
                    }
                });

                if spawn_res.is_ok() {
                    spawned += 1;
                }
            }

            if spawned == 0 {
                // Fallback if OS denied all thread spawns: execute inline without blocking.
                for (idx, job) in jobs.into_iter().enumerate() {
                    let track_id = job.track_id;
                    let mut track_cfg = self.config.clone();
                    track_cfg.track_id = Some(track_id);
                    track_cfg.audio_path = Some(job.audio_path);
                    let outcome = (job.open_decoder)().and_then(|mut dec| {
                        analyze_decoder_with_tracker(
                            dec.as_mut(),
                            &track_cfg,
                            self.tracker.as_ref(),
                        )
                    });
                    let succeeded = outcome.is_ok();
                    let done_count = completed.fetch_add(1, Ordering::Relaxed) + 1;
                    on_progress(BatchProgress {
                        completed: done_count,
                        total,
                        track_id,
                        succeeded,
                    });
                    let _ = res_tx.send((idx, outcome));
                }
                drop(job_rx);
                drop(job_tx);
                drop(res_tx);
                return;
            }

            // Drop extra clones so workers see channel closure once all jobs are queued.
            drop(job_rx);
            drop(res_tx);

            for (idx, job) in jobs.into_iter().enumerate() {
                let _ = job_tx.send((idx, job));
            }
            drop(job_tx);
        });

        let mut ordered: Vec<Option<Result<AnalysisBundle>>> = (0..total).map(|_| None).collect();
        for (idx, res) in res_rx {
            if idx < total {
                ordered[idx] = Some(res);
            }
        }

        ordered
            .into_iter()
            .map(|slot| {
                slot.unwrap_or(Err(AnalyzerError::InvalidInput(
                    "batch worker did not produce a track result",
                )))
            })
            .collect()
    }
}
