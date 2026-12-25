//! Single-pass streaming track analyzer, bounded `P`-worker [`BatchAnalyzer`] pipeline, and
//! beatgrid-preserving MIR backfill runner (ADR 0004).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use opendj_core::{
    AnalysisBundle, AudioHash, BeatGrid, SongStructure, TrackId, TrackMirFeatures, TrackPhrase,
    VocalPresence, VocalSource,
};
use opendj_decode::{AudioDecoder, DecodedChunk};
use xxhash_rust::xxh64::Xxh64;

use crate::beat::{BeatTracker, BpmRange, DspBeatTracker, OnnxBeatBatcher};
pub use crate::cache::{
    AnlzCachePaths, LOCAL_ANLZ_VERSION, patch_anlz_cache_mir, read_anlz_cache_triplet,
    write_anlz_cache,
};
use crate::loudness::LoudnessAnalyzer;
use crate::mir::{MirExtractionInput, extract_mir_and_phrases};
use crate::phrases::{FourOnTheFloorSegmenter, PhraseSegmenter};
use crate::stft::StreamingStft;
use crate::vocal::{DspVocalFallback, OnnxVocalBatcher, VocalDetector, VocalInferenceInput};
use crate::waveforms::WaveformEngine;
use crate::{AnalysisConfig, AnalyzerError, Result};

/// Output produced by [`analyze_decoder_for_mir_backfill`] when backfilling MIR, phrases, `PSSI`,
/// and optional neural `PVDI` on an already-analyzed track without overwriting a manual beatgrid.
#[derive(Debug, Clone, PartialEq)]
pub struct MirBackfillOutput {
    /// Track-level MIR acoustic descriptors + packed `beat_features_blob`.
    pub mir_features: TrackMirFeatures,
    /// Contiguous 0-indexed musical phrases.
    pub phrases: Vec<TrackPhrase>,
    /// Hardware-ready ANLZ `.EXT` `PSSI` song structure (when non-empty).
    pub song_structure: Option<SongStructure>,
    /// Hardware-safe ANLZ `.2EX` `PVDI` payload (`None` when `DspVocalFallback` ran).
    pub vocal_presence: Option<VocalPresence>,
}

/// Analyzes an audio stream in a **single streaming pass** of `4,096`-frame L1D-resident stereo
/// `f32` chunks, fusing SIMD waveforms, BS.1770-4 loudness, shared STFT/24-key detection,
/// beatgrid tracking, vocal detection, Pass-1 MIR descriptors, DP phrase segmentation, inline seek
/// table capture, and `xxHash64` digesting.
///
/// Uses offline [`DspBeatTracker`], [`DspVocalFallback`], and [`FourOnTheFloorSegmenter`]. To
/// share persistent ONNX batchers or custom engines across tracks, call
/// [`analyze_decoder_with_engines`] or [`BatchAnalyzer`].
///
/// # Errors
/// Returns [`AnalyzerError`] on decode failure, zero-length/invalid stream, or validation error.
pub fn analyze_decoder(
    decoder: &mut dyn AudioDecoder,
    config: &AnalysisConfig,
) -> Result<AnalysisBundle> {
    analyze_decoder_with_engines(
        decoder,
        config,
        &DspBeatTracker,
        &DspVocalFallback,
        &FourOnTheFloorSegmenter,
    )
}

/// Runs the single-pass streaming track analysis using a caller-supplied [`BeatTracker`] with
/// default [`DspVocalFallback`] and [`FourOnTheFloorSegmenter`].
///
/// # Errors
/// Returns [`AnalyzerError`] on decode failure, invalid configuration/stream, ML failure, or
/// domain invariant violation.
pub fn analyze_decoder_with_tracker(
    decoder: &mut dyn AudioDecoder,
    config: &AnalysisConfig,
    tracker: &dyn BeatTracker,
) -> Result<AnalysisBundle> {
    analyze_decoder_with_engines(
        decoder,
        config,
        tracker,
        &DspVocalFallback,
        &FourOnTheFloorSegmenter,
    )
}

/// Runs the full single-pass streaming track analysis using explicit [`BeatTracker`],
/// [`VocalDetector`], and [`PhraseSegmenter`] engines.
///
/// **ANLZ Hardware Safety Rule:** `AnalysisBundle.vocal_presence` (`PVDI` in `.2EX`) is populated
/// **only** when `vocal_detector.source()` is neural/imported (`OnnxYamnet`, `OnnxSvd`,
/// `ImportedPvdi`) and is strictly `None` when [`DspVocalFallback`] runs.
///
/// # Errors
/// Returns [`AnalyzerError`] on decode failure, invalid configuration/stream, ML failure, or
/// domain invariant violation.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn analyze_decoder_with_engines(
    decoder: &mut dyn AudioDecoder,
    config: &AnalysisConfig,
    tracker: &dyn BeatTracker,
    vocal_detector: &dyn VocalDetector,
    segmenter: &dyn PhraseSegmenter,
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
    let want_yamnet = vocal_detector.source() == VocalSource::OnnxYamnet;

    let mut chunk = DecodedChunk::new_default();
    let mut waveform_engine = WaveformEngine::new(sr, est_frames);
    let mut loudness_analyzer = LoudnessAnalyzer::new(sr, config.target_lufs, est_frames);
    let mut stft =
        StreamingStft::with_defaults(sr, config.stft_fps, est_frames).with_yamnet_mel(want_yamnet);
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
    let (loudness, loudness_curves) = loudness_analyzer.finish_with_curves();
    let (mel, key_estimate, stft_extras) = stft.finish_with_extras();
    let beat_grid = tracker.track_beats(&mel, sr, config.beat_mode, bpm_range)?;

    let mir_started = Instant::now();
    let duration_sec = (total_samples as f64) / f64::from(sr);
    let vocal_input = VocalInferenceInput {
        mel_128: &mel,
        yamnet_mel_64: stft_extras.yamnet_mel_64.as_ref(),
        band_frames: &stft_extras.band_frames,
        tonal_10fps: &stft_extras.tonal_10fps,
        extras_fps: stft_extras.extras_fps,
        duration_sec,
    };
    let vocal_output = vocal_detector.detect_vocals(&vocal_input)?;
    let anlz_vocal_presence = vocal_output.anlz_pvdi().cloned();

    let mir_out = extract_mir_and_phrases(&MirExtractionInput {
        beat_grid: &beat_grid,
        mel: &mel,
        key_estimate: key_estimate.as_ref(),
        loudness: &loudness,
        loudness_curves: &loudness_curves,
        stft_extras: &stft_extras,
        vocal: &vocal_output,
        segmenter,
        phrase_config: &config.phrase_config,
    })?;

    let mir_elapsed_ms = mir_started.elapsed().as_secs_f64() * 1_000.0;
    tracing::info!(
        elapsed_ms = format_args!("{mir_elapsed_ms:.2}"),
        phrases = mir_out.phrases.len(),
        confidence = mir_out.mir_features.phrase_confidence_x1000,
        vocal_source = mir_out.mir_features.vocal_source.as_str(),
        energy = mir_out.mir_features.energy_overall,
        breakdown_depth_db_x100 = mir_out.mir_features.breakdown_depth_db_x100,
        "computed Pass-1 MIR descriptors and phrase structure"
    );

    let inline = decoder.inline_seek_index();
    let audio_hash = inline
        .audio_hash
        .or_else(|| Some(AudioHash::new(fallback_hasher.digest())));

    let track_id = config.track_id.unwrap_or_default();
    let audio_path = config
        .audio_path
        .clone()
        .unwrap_or_else(|| format!("?/{track_id}.{}", meta.format.extension()));

    let song_structure =
        (!mir_out.song_structure.phrases.is_empty()).then_some(mir_out.song_structure);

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
        song_structure,
        vocal_presence: anlz_vocal_presence,
        mir_features: Some(mir_out.mir_features),
        phrases: mir_out.phrases,
    };
    bundle.validate()?;
    Ok(bundle)
}

/// Runs a streamlined audio-pass MIR + SVD + DP-phrase backfill pass without recomputing waveforms
/// and **strictly preserving `existing_beat_grid`** (manual beatgrids / Bar-1 anchors) when
/// provided.
///
/// # Errors
/// Returns [`AnalyzerError`] on decode failure, invalid stream, or MIR/phrase validation failure.
#[allow(clippy::cast_precision_loss)]
pub fn analyze_decoder_for_mir_backfill(
    decoder: &mut dyn AudioDecoder,
    config: &AnalysisConfig,
    existing_beat_grid: Option<&BeatGrid>,
    tracker: &dyn BeatTracker,
    vocal_detector: &dyn VocalDetector,
    segmenter: &dyn PhraseSegmenter,
) -> Result<MirBackfillOutput> {
    let bpm_range = BpmRange::new(config.min_bpm, config.max_bpm)?;
    let meta = decoder.metadata().clone();
    if meta.sample_rate_hz == 0 {
        return Err(AnalyzerError::InvalidInput(
            "sample_rate_hz must be non-zero",
        ));
    }

    let sr = meta.sample_rate_hz;
    let est_frames = meta.total_frames;
    let want_yamnet = vocal_detector.source() == VocalSource::OnnxYamnet;

    let mut chunk = DecodedChunk::new_default();
    let mut loudness_analyzer = LoudnessAnalyzer::new(sr, config.target_lufs, est_frames);
    let mut stft =
        StreamingStft::with_defaults(sr, config.stft_fps, est_frames).with_yamnet_mel(want_yamnet);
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
        loudness_analyzer.process_chunk(left, right);
        stft.process_chunk(left, right);
        total_samples = total_samples.saturating_add(n as u64);
    }

    if total_samples == 0 {
        return Err(AnalyzerError::InvalidInput(
            "audio stream produced zero decoded frames",
        ));
    }

    let (loudness, loudness_curves) = loudness_analyzer.finish_with_curves();
    let (mel, key_estimate, stft_extras) = stft.finish_with_extras();

    let owned_grid;
    let beat_grid: &BeatGrid = if let Some(existing) = existing_beat_grid {
        existing
    } else {
        owned_grid = tracker.track_beats(&mel, sr, config.beat_mode, bpm_range)?;
        &owned_grid
    };

    let mir_started = Instant::now();
    let duration_sec = (total_samples as f64) / f64::from(sr);
    let vocal_input = VocalInferenceInput {
        mel_128: &mel,
        yamnet_mel_64: stft_extras.yamnet_mel_64.as_ref(),
        band_frames: &stft_extras.band_frames,
        tonal_10fps: &stft_extras.tonal_10fps,
        extras_fps: stft_extras.extras_fps,
        duration_sec,
    };
    let vocal_output = vocal_detector.detect_vocals(&vocal_input)?;
    let anlz_vocal_presence = vocal_output.anlz_pvdi().cloned();

    let mir_out = extract_mir_and_phrases(&MirExtractionInput {
        beat_grid,
        mel: &mel,
        key_estimate: key_estimate.as_ref(),
        loudness: &loudness,
        loudness_curves: &loudness_curves,
        stft_extras: &stft_extras,
        vocal: &vocal_output,
        segmenter,
        phrase_config: &config.phrase_config,
    })?;

    let elapsed_ms = mir_started.elapsed().as_secs_f64() * 1_000.0;
    tracing::debug!(
        elapsed_ms = format_args!("{elapsed_ms:.2}"),
        preserved_grid = existing_beat_grid.is_some(),
        phrases = mir_out.phrases.len(),
        confidence = mir_out.mir_features.phrase_confidence_x1000,
        vocal_source = mir_out.mir_features.vocal_source.as_str(),
        energy = mir_out.mir_features.energy_overall,
        "completed MIR backfill analysis pass"
    );

    let song_structure =
        (!mir_out.song_structure.phrases.is_empty()).then_some(mir_out.song_structure);

    Ok(MirBackfillOutput {
        mir_features: mir_out.mir_features,
        phrases: mir_out.phrases,
        song_structure,
        vocal_presence: anlz_vocal_presence,
    })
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
/// orchestrator coordinating single-pass CPU DSP workers with optional persistent
/// [`OnnxBeatBatcher`] and [`OnnxVocalBatcher`] threads and progress reporting.
pub struct BatchAnalyzer {
    config: AnalysisConfig,
    tracker: Arc<dyn BeatTracker>,
    vocal_detector: Arc<dyn VocalDetector>,
    segmenter: Arc<dyn PhraseSegmenter>,
}

impl std::fmt::Debug for BatchAnalyzer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchAnalyzer")
            .field("config", &self.config)
            .field("workers", &self.config.effective_workers())
            .field("vocal_source", &self.vocal_detector.source())
            .field("segmenter", &self.segmenter.id())
            .finish_non_exhaustive()
    }
}

impl BatchAnalyzer {
    /// Constructs a [`BatchAnalyzer`] from `config`.
    ///
    /// - When `config.onnx_beat` is `Some(...)`, loads the beat ONNX model **once** into a
    ///   persistent [`OnnxBeatBatcher`].
    /// - When `config.onnx_vocal` is `Some(...)` and the model file exists on disk, loads it
    ///   **once** into a persistent [`OnnxVocalBatcher`]; otherwise seamlessly falls back to
    ///   [`DspVocalFallback`] without failing.
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if `config` has an invalid BPM range or beat ONNX initialization
    /// fails.
    pub fn new(config: AnalysisConfig) -> Result<Self> {
        let _ = BpmRange::new(config.min_bpm, config.max_bpm)?;
        let tracker: Arc<dyn BeatTracker> = if let Some(onnx_cfg) = config.onnx_beat.clone() {
            Arc::new(OnnxBeatBatcher::from_config(onnx_cfg)?)
        } else {
            Arc::new(DspBeatTracker)
        };

        let vocal_detector: Arc<dyn VocalDetector> = if let Some(vocal_cfg) =
            config.onnx_vocal.clone()
        {
            if vocal_cfg.model_path.exists() {
                Arc::new(OnnxVocalBatcher::from_config(vocal_cfg)?)
            } else {
                tracing::info!(
                    model = %vocal_cfg.model_path.display(),
                    "ONNX vocal model weights absent; falling back to pure-Rust DspVocalFallback"
                );
                Arc::new(DspVocalFallback)
            }
        } else {
            Arc::new(DspVocalFallback)
        };

        Ok(Self {
            config,
            tracker,
            vocal_detector,
            segmenter: Arc::new(FourOnTheFloorSegmenter),
        })
    }

    /// Constructs a [`BatchAnalyzer`] with an explicit shared [`BeatTracker`] and default
    /// [`DspVocalFallback`] + [`FourOnTheFloorSegmenter`].
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if `config` has an invalid BPM range.
    pub fn with_tracker(config: AnalysisConfig, tracker: Arc<dyn BeatTracker>) -> Result<Self> {
        Self::with_engines(
            config,
            tracker,
            Arc::new(DspVocalFallback),
            Arc::new(FourOnTheFloorSegmenter),
        )
    }

    /// Constructs a [`BatchAnalyzer`] with explicit shared [`BeatTracker`], [`VocalDetector`],
    /// and [`PhraseSegmenter`] engines (useful for persistent mock/custom neural batchers).
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if `config` has an invalid BPM range.
    pub fn with_engines(
        config: AnalysisConfig,
        tracker: Arc<dyn BeatTracker>,
        vocal_detector: Arc<dyn VocalDetector>,
        segmenter: Arc<dyn PhraseSegmenter>,
    ) -> Result<Self> {
        let _ = BpmRange::new(config.min_bpm, config.max_bpm)?;
        Ok(Self {
            config,
            tracker,
            vocal_detector,
            segmenter,
        })
    }

    /// Returns the number of bounded DSP worker threads used by this pipeline.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.config.effective_workers()
    }

    /// Analyzes `jobs` across at most `P = effective_workers()` bounded worker threads (zero
    /// nested thread pools), preserving input order in the returned `Vec<Result<AnalysisBundle>>`
    /// and invoking `on_progress` after each track completes.
    #[allow(clippy::too_many_lines)]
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

            for worker_idx in 0..workers {
                let rx = job_rx.clone();
                let tx = res_tx.clone();
                let base_cfg = self.config.clone();
                let tracker = Arc::clone(&self.tracker);
                let vocal = Arc::clone(&self.vocal_detector);
                let segmenter = Arc::clone(&self.segmenter);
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
                            analyze_decoder_with_engines(
                                dec.as_mut(),
                                &track_cfg,
                                tracker.as_ref(),
                                vocal.as_ref(),
                                segmenter.as_ref(),
                            )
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
                for (idx, job) in jobs.into_iter().enumerate() {
                    let track_id = job.track_id;
                    let mut track_cfg = self.config.clone();
                    track_cfg.track_id = Some(track_id);
                    track_cfg.audio_path = Some(job.audio_path);
                    let outcome = (job.open_decoder)().and_then(|mut dec| {
                        analyze_decoder_with_engines(
                            dec.as_mut(),
                            &track_cfg,
                            self.tracker.as_ref(),
                            self.vocal_detector.as_ref(),
                            self.segmenter.as_ref(),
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
