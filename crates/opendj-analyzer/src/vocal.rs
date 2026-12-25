//! Singing Voice Detection (`PVDI`, `0..=4` @ `21.53 fps`) with persistent `CoreML`/ONNX
//! cross-track micro-batching (Apache-2.0 `YAMNet` backbone + MIT `SVD CRNN`) and a pure-Rust
//! [`DspVocalFallback`] estimator when ONNX weights are not installed.
//!
//! **ANLZ Hardware Safety Invariant:** Heuristic [`VocalSource::DspFallback`] results are used
//! strictly for internal MIR/planner vocal density and are **never** written to hardware `PVDI`
//! `.2EX` sections (only [`VocalSource::OnnxYamnet`], [`VocalSource::OnnxSvd`], or
//! [`VocalSource::ImportedPvdi`] qualify via [`vocal_source_writes_anlz_pvdi`]).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use opendj_core::{VocalClass, VocalPresence, VocalSource};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::stft::{FrameBandEnergy, MelSpectrogram, YAMNET_N_MELS};
use crate::{AnalyzerError, Result};

/// Standard rekordbox `PVDI` sample rate (`22_050 Hz`).
pub const PVDI_SAMPLE_RATE_HZ: u16 = 22_050;

/// Standard rekordbox `PVDI` hop size (`1_024` samples -> `21.533203 fps`).
pub const PVDI_HOP_SAMPLES: u16 = 1_024;

/// Exact `PVDI` frame rate in Hz (`22_050 / 1_024 = 21.533203125`).
pub const PVDI_FRAME_RATE_HZ: f32 = 22_050.0 / 1_024.0;

/// Verified `yamnet_class_map.csv` vocal class indices aggregated by `max(...)`.
pub const YAMNET_VOCAL_CLASS_INDICES: [usize; 9] = [24, 25, 27, 29, 30, 31, 32, 249, 250];

/// Verified `yamnet_class_map.csv` speech class index (`0 = Speech`, weighted `0.65`).
pub const YAMNET_SPEECH_CLASS_INDEX: usize = 0;

/// `YAMNet` patch window length in 100 fps frames (`0.96 s`).
const YAMNET_PATCH_FRAMES: usize = 96;

/// `YAMNet` patch hop in 100 fps frames (`0.48 s`).
const YAMNET_PATCH_HOP: usize = 48;

/// Returns `true` iff `source` is allowed to populate ANLZ `.2EX` `PVDI` hardware sections.
///
/// Strictly returns `false` for [`VocalSource::DspFallback`] and [`VocalSource::None`].
#[must_use]
pub const fn vocal_source_writes_anlz_pvdi(source: VocalSource) -> bool {
    matches!(
        source,
        VocalSource::OnnxYamnet | VocalSource::OnnxSvd | VocalSource::ImportedPvdi
    )
}

/// Supported permissive-license ONNX vocal inference architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VocalModelKind {
    /// Apache-2.0 Google `YAMNet` `MobileNetV1` backbone (`[B_p, 1, 96, 64] -> [B_p, 521]`).
    YamnetBackbone,
    /// MIT Singing Voice Detection 2D-CNN + `BiGRU` (`[B, T, 128] -> [B, T, 1]`).
    SvdCrnn,
}

impl VocalModelKind {
    /// Returns the corresponding [`VocalSource`] provenance tag.
    #[must_use]
    pub const fn vocal_source(self) -> VocalSource {
        match self {
            Self::YamnetBackbone => VocalSource::OnnxYamnet,
            Self::SvdCrnn => VocalSource::OnnxSvd,
        }
    }
}

/// Configuration for persistent `CoreML`/ONNX singing voice detection.
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxVocalConfig {
    /// Path to the FP16 ONNX model file (`yamnet_backbone_fp16.onnx` or `svd_crnn_fp16.onnx`).
    pub model_path: PathBuf,
    /// Model architecture determining input tensor layout and vocal class aggregation.
    pub kind: VocalModelKind,
    /// Optional explicit path to `libonnxruntime` dynamic library.
    pub ort_dylib_path: Option<PathBuf>,
    /// Optional `CoreML` compiled model cache directory on macOS.
    pub coreml_cache_dir: Option<PathBuf>,
    /// Intra-op CPU threads (`1` default to avoid oversubscription alongside DSP workers).
    pub intra_threads: usize,
    /// Inter-op CPU threads (`1` default).
    pub inter_threads: usize,
    /// Maximum cross-track micro-batch size (`16` default).
    pub batch_size: usize,
    /// Maximum micro-batch collection wait in milliseconds (`8` default).
    pub batch_wait_ms: u64,
    /// Target input frame rate (`100.0` for `YAMNet`, `50.0` for SVD CRNN).
    pub model_fps: f32,
}

impl OnnxVocalConfig {
    /// Builds a default Apache-2.0 `YAMNet` backbone vocal config (`100 fps`, `64`-Mel, `batch=16`).
    #[must_use]
    pub fn yamnet(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            kind: VocalModelKind::YamnetBackbone,
            ort_dylib_path: None,
            coreml_cache_dir: None,
            intra_threads: 1,
            inter_threads: 1,
            batch_size: 16,
            batch_wait_ms: 8,
            model_fps: 100.0,
        }
    }

    /// Builds a default MIT `SVD CRNN` vocal config (`50 fps`, `128`-Mel, `batch=16`).
    #[must_use]
    pub fn svd_crnn(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            kind: VocalModelKind::SvdCrnn,
            ort_dylib_path: None,
            coreml_cache_dir: None,
            intra_threads: 1,
            inter_threads: 1,
            batch_size: 16,
            batch_wait_ms: 8,
            model_fps: 50.0,
        }
    }
}

/// Borrowed Pass-1 STFT features supplied to a [`VocalDetector`] or [`BatchVocalModel`].
#[derive(Debug, Clone, Copy)]
pub struct VocalInferenceInput<'a> {
    /// Pass-1 128-bin log-Mel spectrogram (`30..11,000 Hz`).
    pub mel_128: &'a MelSpectrogram,
    /// Optional Pass-1 zero-resample 64-bin `YAMNet` log-Mel spectrogram (`125..7,500 Hz`).
    pub yamnet_mel_64: Option<&'a MelSpectrogram>,
    /// Per-STFT-frame 4-band Parseval linear energy & centroid series.
    pub band_frames: &'a [FrameBandEnergy],
    /// Decimated (~10 fps) tonal strength series (`[0.0, 1.0]`).
    pub tonal_10fps: &'a [f32],
    /// Exact frame rate of `tonal_10fps` in Hz.
    pub extras_fps: f32,
    /// Full decoded track duration in seconds.
    pub duration_sec: f64,
}

/// Completed per-track vocal presence detection output.
#[derive(Debug, Clone, PartialEq)]
pub struct VocalDetectionOutput {
    /// Provenance of the detection (determines whether `.2EX` `PVDI` may be written).
    pub source: VocalSource,
    /// Quantized `0..=4` vocal levels at `22_050 Hz / 1_024` (`21.5332 fps`).
    pub pvdi: VocalPresence,
    /// Smoothed continuous vocal probabilities `[0.0, 1.0]` aligned 1:1 with `pvdi.levels`.
    pub frame_probs: Vec<f32>,
    /// Track-level fraction of frames with `level >= 2` (`0..=1000`).
    pub track_vocal_ratio_x1000: u16,
    /// Coarse track-level vocal class (`Instrumental`, `Chops`, `Lead`).
    pub track_vocal_class: VocalClass,
}

impl VocalDetectionOutput {
    /// Returns `Some(&self.pvdi)` iff [`Self::source`] is permitted to write hardware ANLZ `.2EX`
    /// `PVDI` sections (returns `None` for [`VocalSource::DspFallback`] and [`VocalSource::None`]).
    #[must_use]
    pub const fn anlz_pvdi(&self) -> Option<&VocalPresence> {
        if vocal_source_writes_anlz_pvdi(self.source) {
            Some(&self.pvdi)
        } else {
            None
        }
    }
}

/// Pluggable thread-safe singing voice detector contract implemented by [`DspVocalFallback`],
/// [`OnnxVocalEngine`], and [`OnnxVocalBatcher`].
pub trait VocalDetector: Send + Sync {
    /// Returns the provenance tag produced by this detector.
    fn source(&self) -> VocalSource;

    /// Runs singing voice detection over Pass-1 STFT features.
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] on inference or validation failure.
    fn detect_vocals(&self, input: &VocalInferenceInput<'_>) -> Result<VocalDetectionOutput>;
}

/// Batched neural vocal probability inference model consumed by [`OnnxVocalBatcher`].
pub trait BatchVocalModel: Send {
    /// Returns the [`VocalSource`] tag for probabilities emitted by this model.
    fn source(&self) -> VocalSource;

    /// Runs batched vocal probability inference over `batch`, returning one continuous
    /// `[0.0, 1.0]` frame probability vector per track in identical order.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if inference or tensor extraction fails.
    fn infer_batch(&mut self, batch: &[&VocalInferenceInput<'_>]) -> Result<Vec<Vec<f32>>>;
}

/// Persistent `CoreML`/ONNX singing voice detection engine supporting both Apache-2.0 `YAMNet`
/// backbone and MIT `SVD CRNN` models.
pub struct OnnxVocalEngine {
    session: Mutex<Session>,
    config: OnnxVocalConfig,
}

impl std::fmt::Debug for OnnxVocalEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxVocalEngine")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OnnxVocalEngine {
    /// Loads the ONNX vocal model once into a persistent `ort::session::Session`.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if the model path is missing or ONNX Runtime
    /// initialization fails.
    pub fn load(config: OnnxVocalConfig) -> Result<Self> {
        if !config.model_path.exists() {
            return Err(AnalyzerError::MlRuntime(format!(
                "ONNX vocal model not found at '{}'",
                config.model_path.display()
            )));
        }

        if let Some(dylib_path) = &config.ort_dylib_path {
            let env_builder = ort::init_from(dylib_path)
                .map_err(|e| AnalyzerError::MlRuntime(format!("failed to load ort dylib: {e}")))?;
            let _ = env_builder.with_name("opendj-analyzer").commit();
        }

        let mut builder = Session::builder()
            .map_err(|e| AnalyzerError::MlRuntime(format!("session builder failed: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| AnalyzerError::MlRuntime(format!("opt level failed: {e}")))?
            .with_intra_threads(config.intra_threads.max(1))
            .map_err(|e| AnalyzerError::MlRuntime(format!("intra_threads failed: {e}")))?
            .with_inter_threads(config.inter_threads.max(1))
            .map_err(|e| AnalyzerError::MlRuntime(format!("inter_threads failed: {e}")))?;

        #[cfg(target_os = "macos")]
        {
            let mut coreml = ort::ep::CoreML::default()
                .with_compute_units(ort::ep::coreml::ComputeUnits::All)
                .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
                .with_specialization_strategy(
                    ort::ep::coreml::SpecializationStrategy::FastPrediction,
                )
                .with_low_precision_accumulation_on_gpu(true);
            if let Some(cache_dir) = &config.coreml_cache_dir {
                let cache_str = cache_dir.to_string_lossy();
                coreml = coreml.with_model_cache_dir(cache_str.as_ref());
            }
            builder = builder
                .with_execution_providers([coreml.build(), ort::ep::CPU::default().build()])
                .map_err(|e| {
                    AnalyzerError::MlRuntime(format!("CoreML/CPU EP registration failed: {e}"))
                })?;
        }

        #[cfg(not(target_os = "macos"))]
        {
            builder = builder
                .with_execution_providers([ort::ep::CPU::default().build()])
                .map_err(|e| {
                    AnalyzerError::MlRuntime(format!("CPU EP registration failed: {e}"))
                })?;
        }

        let session = builder.commit_from_file(&config.model_path).map_err(|e| {
            AnalyzerError::MlRuntime(format!(
                "failed to load ONNX vocal model '{}': {e}",
                config.model_path.display()
            ))
        })?;

        tracing::info!(
            model = %config.model_path.display(),
            kind = ?config.kind,
            provider = crate::preferred_ml_provider(),
            batch_size = config.batch_size,
            "loaded persistent ONNX vocal detection model"
        );

        Ok(Self {
            session: Mutex::new(session),
            config,
        })
    }

    /// Returns the active [`OnnxVocalConfig`].
    #[must_use]
    pub const fn config(&self) -> &OnnxVocalConfig {
        &self.config
    }

    /// Runs a batched vocal inference pass across `batch`.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] on tensor shape mismatch or session failure.
    pub fn infer_batch_locked(&self, batch: &[&VocalInferenceInput<'_>]) -> Result<Vec<Vec<f32>>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        match self.config.kind {
            VocalModelKind::YamnetBackbone => self.infer_yamnet_batch(batch),
            VocalModelKind::SvdCrnn => self.infer_svd_crnn_batch(batch),
        }
    }

    fn infer_yamnet_batch(&self, batch: &[&VocalInferenceInput<'_>]) -> Result<Vec<Vec<f32>>> {
        let mut patch_counts = Vec::with_capacity(batch.len());
        let mut flat_patches: Vec<f32> = Vec::new();
        let patch_stride = YAMNET_PATCH_FRAMES * YAMNET_N_MELS;

        for input in batch {
            let owned_fallback;
            let mel64: &MelSpectrogram = if let Some(m64) = input.yamnet_mel_64 {
                m64
            } else {
                owned_fallback = project_mel128_to_yamnet64(input.mel_128);
                &owned_fallback
            };
            let resampled = mel64.resample_time(self.config.model_fps);
            if resampled.frames == 0 || resampled.n_mels != YAMNET_N_MELS {
                patch_counts.push(0);
                continue;
            }
            let n_patches = if resampled.frames <= YAMNET_PATCH_FRAMES {
                1
            } else {
                (resampled.frames - YAMNET_PATCH_FRAMES).div_ceil(YAMNET_PATCH_HOP) + 1
            };
            patch_counts.push(n_patches);
            flat_patches.reserve(n_patches * patch_stride);

            for p_idx in 0..n_patches {
                let start_frame = p_idx * YAMNET_PATCH_HOP;
                for rel_f in 0..YAMNET_PATCH_FRAMES {
                    if let Some(frame) = resampled.frame(start_frame + rel_f) {
                        flat_patches.extend_from_slice(frame);
                    } else {
                        flat_patches.extend(std::iter::repeat_n(-6.907_755_4_f32, YAMNET_N_MELS));
                    }
                }
            }
        }

        let total_patches: usize = patch_counts.iter().sum();
        if total_patches == 0 {
            return Ok(vec![Vec::new(); batch.len()]);
        }

        let input_tensor = Tensor::from_array((
            [total_patches, 1, YAMNET_PATCH_FRAMES, YAMNET_N_MELS],
            flat_patches,
        ))
        .map_err(|e| AnalyzerError::MlRuntime(format!("YAMNet tensor creation failed: {e}")))?;

        let mut session = self.session.lock().map_err(|_| {
            AnalyzerError::MlRuntime("ONNX vocal session mutex poisoned".to_owned())
        })?;
        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| AnalyzerError::MlRuntime(format!("YAMNet session run failed: {e}")))?;
        if outputs.len() == 0 {
            return Err(AnalyzerError::MlRuntime(
                "YAMNet model produced zero output tensors".to_owned(),
            ));
        }

        let (out_shape, out_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| AnalyzerError::MlRuntime(format!("failed to extract YAMNet f32: {e}")))?;
        let dims = out_shape.as_ref();
        if dims.len() != 2 || usize::try_from(dims[0]).unwrap_or(0) != total_patches {
            return Err(AnalyzerError::MlRuntime(format!(
                "expected YAMNet output [B_p, 521], got {dims:?}"
            )));
        }
        let n_classes = usize::try_from(dims[1]).unwrap_or(0);
        if n_classes < 251 || out_slice.len() < total_patches * n_classes {
            return Err(AnalyzerError::MlRuntime(format!(
                "YAMNet output has insufficient classes: {n_classes}"
            )));
        }

        let mut per_track = Vec::with_capacity(batch.len());
        let mut cursor = 0_usize;
        for count in patch_counts {
            let mut probs = Vec::with_capacity(count);
            for p in 0..count {
                let row = &out_slice[(cursor + p) * n_classes..(cursor + p + 1) * n_classes];
                probs.push(aggregate_yamnet_vocal_score(row));
            }
            cursor += count;
            per_track.push(probs);
        }
        Ok(per_track)
    }

    fn infer_svd_crnn_batch(&self, batch: &[&VocalInferenceInput<'_>]) -> Result<Vec<Vec<f32>>> {
        let target_fps = self.config.model_fps;
        let resampled: Vec<MelSpectrogram> = batch
            .iter()
            .map(|input| input.mel_128.resample_time(target_fps))
            .collect();
        let mels = 128_usize;
        for mel in &resampled {
            if mel.n_mels != mels {
                return Err(AnalyzerError::MlRuntime(format!(
                    "SVD CRNN mel dimension mismatch: expected {mels}, got {}",
                    mel.n_mels
                )));
            }
        }
        let max_t = resampled.iter().map(|m| m.frames).max().unwrap_or(0);
        if max_t == 0 {
            return Ok(vec![Vec::new(); batch.len()]);
        }

        let b = resampled.len();
        let mut flat_input = vec![0.0_f32; b * max_t * mels];
        for (idx, mel) in resampled.iter().enumerate() {
            let dst_base = idx * max_t * mels;
            let copy_len = mel.frames * mels;
            flat_input[dst_base..dst_base + copy_len].copy_from_slice(&mel.data[..copy_len]);
        }

        let input_tensor = Tensor::from_array(([b, max_t, mels], flat_input))
            .map_err(|e| AnalyzerError::MlRuntime(format!("SVD tensor creation failed: {e}")))?;

        let mut session = self.session.lock().map_err(|_| {
            AnalyzerError::MlRuntime("ONNX vocal session mutex poisoned".to_owned())
        })?;
        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| AnalyzerError::MlRuntime(format!("SVD session run failed: {e}")))?;
        if outputs.len() == 0 {
            return Err(AnalyzerError::MlRuntime(
                "SVD CRNN model produced zero output tensors".to_owned(),
            ));
        }

        let (out_shape, out_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| AnalyzerError::MlRuntime(format!("failed to extract SVD f32: {e}")))?;
        let dims = out_shape.as_ref();
        let (out_b, out_t, out_c) = match dims {
            [d0, d1, d2] => (
                usize::try_from(*d0).unwrap_or(0),
                usize::try_from(*d1).unwrap_or(0),
                usize::try_from(*d2).unwrap_or(0),
            ),
            [d0, d1] => (
                usize::try_from(*d0).unwrap_or(0),
                usize::try_from(*d1).unwrap_or(0),
                1_usize,
            ),
            _ => {
                return Err(AnalyzerError::MlRuntime(format!(
                    "expected SVD output [B, T, 1] or [B, T], got {dims:?}"
                )));
            }
        };
        if out_b != b || out_c == 0 || out_slice.len() < out_b * out_t * out_c {
            return Err(AnalyzerError::MlRuntime(format!(
                "SVD output shape mismatch for B={b}: {dims:?}"
            )));
        }

        let needs_sigmoid = out_slice.iter().any(|&v| !(0.0..=1.0).contains(&v));
        let mut results = Vec::with_capacity(b);
        for (idx, mel) in resampled.iter().enumerate() {
            let valid_t = mel.frames.min(out_t);
            let mut probs = Vec::with_capacity(valid_t);
            let base = idx * out_t * out_c;
            for t in 0..valid_t {
                let raw = out_slice[base + t * out_c];
                let p = if needs_sigmoid { sigmoid(raw) } else { raw };
                probs.push(p.clamp(0.0, 1.0));
            }
            results.push(probs);
        }
        Ok(results)
    }
}

impl BatchVocalModel for OnnxVocalEngine {
    fn source(&self) -> VocalSource {
        self.config.kind.vocal_source()
    }

    fn infer_batch(&mut self, batch: &[&VocalInferenceInput<'_>]) -> Result<Vec<Vec<f32>>> {
        self.infer_batch_locked(batch)
    }
}

impl VocalDetector for OnnxVocalEngine {
    fn source(&self) -> VocalSource {
        self.config.kind.vocal_source()
    }

    fn detect_vocals(&self, input: &VocalInferenceInput<'_>) -> Result<VocalDetectionOutput> {
        let mut batch_out = self.infer_batch_locked(&[input])?;
        let probs = batch_out.pop().unwrap_or_default();
        Ok(build_vocal_detection_output(
            self.config.kind.vocal_source(),
            &probs,
            input.duration_sec,
        ))
    }
}

struct OwnedVocalRequest {
    mel_128: MelSpectrogram,
    yamnet_mel_64: Option<MelSpectrogram>,
    band_frames: Vec<FrameBandEnergy>,
    tonal_10fps: Vec<f32>,
    extras_fps: f32,
    duration_sec: f64,
    reply_tx: Sender<Result<VocalDetectionOutput>>,
}

struct VocalBatcherWorker {
    handle: Mutex<Option<JoinHandle<()>>>,
    batches_executed: AtomicUsize,
    tracks_processed: AtomicUsize,
}

/// Persistent cross-track neural vocal detection micro-batcher (`batch_size = 16` over
/// `crossbeam-channel`), mirroring [`crate::beat::OnnxBeatBatcher`].
#[derive(Clone)]
pub struct OnnxVocalBatcher {
    tx: Option<Sender<OwnedVocalRequest>>,
    source: VocalSource,
    worker: Arc<VocalBatcherWorker>,
    batch_size: usize,
}

impl std::fmt::Debug for OnnxVocalBatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxVocalBatcher")
            .field("source", &self.source)
            .field("batch_size", &self.batch_size)
            .field("batches_executed", &self.batches_executed())
            .field("tracks_processed", &self.tracks_processed())
            .finish_non_exhaustive()
    }
}

impl OnnxVocalBatcher {
    /// Spawns a persistent cross-track vocal micro-batching thread owning `model`.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if the batcher thread cannot be spawned.
    pub fn spawn<M: BatchVocalModel + 'static>(
        mut model: M,
        batch_size: usize,
        batch_wait_ms: u64,
    ) -> Result<Self> {
        let effective_batch = batch_size.clamp(1, 32);
        let queue_cap = (effective_batch * 4).max(16);
        let (tx, rx) = crossbeam_channel::bounded::<OwnedVocalRequest>(queue_cap);
        let wait_dur = Duration::from_millis(batch_wait_ms.max(1));
        let source = model.source();

        let worker = Arc::new(VocalBatcherWorker {
            handle: Mutex::new(None),
            batches_executed: AtomicUsize::new(0),
            tracks_processed: AtomicUsize::new(0),
        });
        let worker_bg = Arc::clone(&worker);

        let handle = thread::Builder::new()
            .name("opendj-vocal-batcher".to_owned())
            .spawn(move || {
                vocal_batcher_loop(&mut model, &rx, effective_batch, wait_dur, &worker_bg);
            })
            .map_err(|e| {
                AnalyzerError::MlRuntime(format!("failed to spawn opendj-vocal-batcher: {e}"))
            })?;

        if let Ok(mut guard) = worker.handle.lock() {
            *guard = Some(handle);
        }

        Ok(Self {
            tx: Some(tx),
            source,
            worker,
            batch_size: effective_batch,
        })
    }

    /// Loads an [`OnnxVocalEngine`] from `config` and wraps it in a persistent [`OnnxVocalBatcher`].
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if loading the model or spawning the batcher fails.
    pub fn from_config(config: OnnxVocalConfig) -> Result<Self> {
        let batch_size = config.batch_size;
        let batch_wait_ms = config.batch_wait_ms;
        let engine = OnnxVocalEngine::load(config)?;
        Self::spawn(engine, batch_size, batch_wait_ms)
    }

    /// Total number of micro-batches executed by the background worker.
    #[must_use]
    pub fn batches_executed(&self) -> usize {
        self.worker.batches_executed.load(Ordering::Relaxed)
    }

    /// Total number of individual tracks processed by the background worker.
    #[must_use]
    pub fn tracks_processed(&self) -> usize {
        self.worker.tracks_processed.load(Ordering::Relaxed)
    }
}

impl Drop for OnnxVocalBatcher {
    fn drop(&mut self) {
        self.tx = None;
        if Arc::strong_count(&self.worker) == 1
            && let Ok(mut guard) = self.worker.handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

impl VocalDetector for OnnxVocalBatcher {
    fn source(&self) -> VocalSource {
        self.source
    }

    fn detect_vocals(&self, input: &VocalInferenceInput<'_>) -> Result<VocalDetectionOutput> {
        let Some(ref tx) = self.tx else {
            return Err(AnalyzerError::MlRuntime(
                "vocal batcher channel is closed".to_owned(),
            ));
        };
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        let req = OwnedVocalRequest {
            mel_128: input.mel_128.clone(),
            yamnet_mel_64: input.yamnet_mel_64.cloned(),
            band_frames: input.band_frames.to_vec(),
            tonal_10fps: input.tonal_10fps.to_vec(),
            extras_fps: input.extras_fps,
            duration_sec: input.duration_sec,
            reply_tx,
        };
        tx.send(req).map_err(|_| {
            AnalyzerError::MlRuntime("vocal batcher worker disconnected".to_owned())
        })?;
        reply_rx.recv().map_err(|_| {
            AnalyzerError::MlRuntime("vocal batcher dropped reply channel".to_owned())
        })?
    }
}

fn vocal_batcher_loop<M: BatchVocalModel>(
    model: &mut M,
    rx: &Receiver<OwnedVocalRequest>,
    batch_size: usize,
    wait_dur: Duration,
    worker: &VocalBatcherWorker,
) {
    let mut batch: Vec<OwnedVocalRequest> = Vec::with_capacity(batch_size);
    let source = model.source();

    while let Ok(first) = rx.recv() {
        batch.clear();
        batch.push(first);
        let deadline = Instant::now() + wait_dur;

        while batch.len() < batch_size {
            match rx.try_recv() {
                Ok(req) => batch.push(req),
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    match rx.recv_timeout(rem) {
                        Ok(req) => batch.push(req),
                        Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
        }

        let inputs: Vec<VocalInferenceInput<'_>> = batch
            .iter()
            .map(|req| VocalInferenceInput {
                mel_128: &req.mel_128,
                yamnet_mel_64: req.yamnet_mel_64.as_ref(),
                band_frames: &req.band_frames,
                tonal_10fps: &req.tonal_10fps,
                extras_fps: req.extras_fps,
                duration_sec: req.duration_sec,
            })
            .collect();
        let input_refs: Vec<&VocalInferenceInput<'_>> = inputs.iter().collect();

        let outcome = model.infer_batch(&input_refs);
        worker.batches_executed.fetch_add(1, Ordering::Relaxed);
        worker
            .tracks_processed
            .fetch_add(batch.len(), Ordering::Relaxed);

        match outcome {
            Ok(prob_curves) => {
                if prob_curves.len() != batch.len() {
                    let msg = format!(
                        "vocal batch model returned {} outputs for {} inputs",
                        prob_curves.len(),
                        batch.len()
                    );
                    for req in batch.drain(..) {
                        let _ = req
                            .reply_tx
                            .send(Err(AnalyzerError::MlRuntime(msg.clone())));
                    }
                    continue;
                }
                for (req, probs) in batch.drain(..).zip(prob_curves) {
                    let out = build_vocal_detection_output(source, &probs, req.duration_sec);
                    let _ = req.reply_tx.send(Ok(out));
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for req in batch.drain(..) {
                    let _ = req
                        .reply_tx
                        .send(Err(AnalyzerError::MlRuntime(msg.clone())));
                }
            }
        }
    }
}

/// Pure-Rust zero-weight fallback vocal estimator (`<0.5 ms`/track) combining `300..3,500 Hz`
/// mid-band energy ratio, `3–8 Hz` syllabic amplitude modulation power, and chroma harmonicity
/// gating (`tonal > 0.30`).
///
/// Output is tagged [`VocalSource::DspFallback`] and is strictly **never** written to `.2EX` `PVDI`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DspVocalFallback;

impl VocalDetector for DspVocalFallback {
    fn source(&self) -> VocalSource {
        VocalSource::DspFallback
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn detect_vocals(&self, input: &VocalInferenceInput<'_>) -> Result<VocalDetectionOutput> {
        let frames = input.band_frames;
        if frames.is_empty() || input.duration_sec <= 0.0 {
            return Ok(build_vocal_detection_output(
                VocalSource::DspFallback,
                &[],
                input.duration_sec,
            ));
        }

        let fps = f64::from(input.mel_128.frame_rate_hz.max(1.0));
        let n_pvdi = ((input.duration_sec * f64::from(PVDI_SAMPLE_RATE_HZ))
            / f64::from(PVDI_HOP_SAMPLES))
        .ceil()
        .max(1.0) as usize;

        // First pool per-PVDI-frame mid-band RMS & total-band energy (O(T), zero exp_m1).
        let mut mid_env = vec![0.0_f32; n_pvdi];
        let mut mid_ratio = vec![0.0_f32; n_pvdi];
        let mut tonal_at = vec![0.0_f32; n_pvdi];

        let pvdi_dt = f64::from(PVDI_HOP_SAMPLES) / f64::from(PVDI_SAMPLE_RATE_HZ);
        let extras_fps = f64::from(input.extras_fps.max(1.0));

        for p_idx in 0..n_pvdi {
            let t0 = (p_idx as f64) * pvdi_dt;
            let t1 = t0 + pvdi_dt;
            let f0 = ((t0 * fps).floor() as usize).min(frames.len().saturating_sub(1));
            let f1 = ((t1 * fps).ceil() as usize).max(f0 + 1).min(frames.len());

            let mut sum_mid = 0.0_f64;
            let mut sum_total = 0.0_f64;
            let count = (f1 - f0).max(1) as f64;
            for f in &frames[f0..f1] {
                sum_mid += f64::from(f.mid_vocal);
                sum_total += f64::from(f.total());
            }
            let mean_mid = sum_mid / count;
            let mean_total = sum_total / count;
            mid_env[p_idx] = mean_mid.sqrt() as f32;
            mid_ratio[p_idx] = if mean_total > 1e-10 {
                (mean_mid / mean_total).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };

            if !input.tonal_10fps.is_empty() {
                let t_mid = f64::midpoint(t0, t1);
                let e_idx = ((t_mid * extras_fps).floor() as usize)
                    .min(input.tonal_10fps.len().saturating_sub(1));
                tonal_at[p_idx] = input.tonal_10fps[e_idx];
            }
        }

        // Compute 3-8 Hz syllabic modulation index over a ~0.5 s sliding window (~11 PVDI frames)
        // using a fast difference-of-means high-pass envelope + RMS modulation ratio.
        let mut raw_probs = vec![0.0_f32; n_pvdi];
        let half_win = 5_usize; // 11 frames @ 21.53 fps ≈ 0.51 s
        for i in 0..n_pvdi {
            let lo = i.saturating_sub(half_win);
            let hi = (i + half_win + 1).min(n_pvdi);
            let len = (hi - lo).max(1) as f32;
            let mean_e: f32 = mid_env[lo..hi].iter().sum::<f32>() / len;
            let mod_score = if mean_e > 1e-5 {
                let mut diff_energy = 0.0_f32;
                for k in (lo + 1)..hi {
                    let d = mid_env[k] - mid_env[k - 1];
                    diff_energy += d * d;
                }
                let mod_rms = (diff_energy / (len - 1.0).max(1.0)).sqrt();
                ((mod_rms / mean_e) / 0.35).clamp(0.0, 1.0)
            } else {
                0.0
            };

            // Harmonicity gate rejects broadband unpitched percussion/claps/hi-hats.
            let tonal_gate = ((tonal_at[i] - 0.25) / 0.30).clamp(0.0, 1.0);
            let ratio_score = ((mid_ratio[i] - 0.22) / 0.48).clamp(0.0, 1.0);
            // Presence gate ensures silence never scores positive.
            let presence = ((mid_env[i] / 0.015).clamp(0.0, 1.0)).sqrt();

            // Conservative fusion so pure instrumental grooves stay low while tonal modulated
            // vocal-band lines cleanly register as Chops/Lead.
            let combined =
                presence * tonal_gate * ratio_score.mul_add(0.65, 0.35 * mod_score * ratio_score);
            raw_probs[i] = combined.clamp(0.0, 1.0);
        }

        Ok(build_vocal_detection_output(
            VocalSource::DspFallback,
            &raw_probs,
            input.duration_sec,
        ))
    }
}

/// Aggregates a 521-class `YAMNet` output score row into a single vocal probability using the
/// verified `yamnet_class_map.csv` vocal & speech indices.
#[must_use]
pub fn aggregate_yamnet_vocal_score(scores_521: &[f32]) -> f32 {
    let mut best = scores_521
        .get(YAMNET_SPEECH_CLASS_INDEX)
        .copied()
        .unwrap_or(0.0)
        * 0.65;
    for idx in YAMNET_VOCAL_CLASS_INDICES {
        if let Some(&v) = scores_521.get(idx) {
            best = best.max(v);
        }
    }
    best.clamp(0.0, 1.0)
}

/// Resamples a continuous vocal probability curve to the canonical `PVDI` timeline
/// (`22_050 Hz / 1_024` = `21.5332 fps`), applies a 5-frame median filter and hysteresis
/// quantization into `0..=4`, and computes the track-level vocal ratio & [`VocalClass`].
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn build_vocal_detection_output(
    source: VocalSource,
    raw_probs: &[f32],
    duration_sec: f64,
) -> VocalDetectionOutput {
    if raw_probs.is_empty() || duration_sec <= 0.0 {
        return VocalDetectionOutput {
            source,
            pvdi: VocalPresence {
                hop_samples: PVDI_HOP_SAMPLES,
                sample_rate_hz: PVDI_SAMPLE_RATE_HZ,
                levels: Vec::new(),
            },
            frame_probs: Vec::new(),
            track_vocal_ratio_x1000: 0,
            track_vocal_class: VocalClass::Instrumental,
        };
    }

    let n_pvdi = ((duration_sec * f64::from(PVDI_SAMPLE_RATE_HZ)) / f64::from(PVDI_HOP_SAMPLES))
        .ceil()
        .max(1.0) as usize;
    let resampled = resample_probs_linear(raw_probs, n_pvdi);
    let smoothed = median_filter_5(&resampled);
    let levels = quantize_probs_with_hysteresis(&smoothed);
    let (track_vocal_ratio_x1000, track_vocal_class) =
        rollup_vocal_levels(&levels, PVDI_FRAME_RATE_HZ);

    VocalDetectionOutput {
        source,
        pvdi: VocalPresence {
            hop_samples: PVDI_HOP_SAMPLES,
            sample_rate_hz: PVDI_SAMPLE_RATE_HZ,
            levels,
        },
        frame_probs: smoothed,
        track_vocal_ratio_x1000,
        track_vocal_class,
    }
}

/// Computes `(vocal_ratio_x1000, VocalClass)` over a slice of quantized `0..=4` `PVDI` levels
/// sampled at `frame_rate_hz`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn rollup_vocal_levels(levels: &[u8], frame_rate_hz: f32) -> (u16, VocalClass) {
    if levels.is_empty() {
        return (0, VocalClass::Instrumental);
    }
    let fps = f64::from(frame_rate_hz.max(1.0));
    let mut ge2_count = 0_usize;
    let mut cur_run2 = 0_usize;
    let mut max_run2 = 0_usize;
    let mut cur_run3 = 0_usize;
    let mut max_run3 = 0_usize;

    for &lvl in levels {
        if lvl >= 2 {
            ge2_count += 1;
            cur_run2 += 1;
            max_run2 = max_run2.max(cur_run2);
        } else {
            cur_run2 = 0;
        }
        if lvl >= 3 {
            cur_run3 += 1;
            max_run3 = max_run3.max(cur_run3);
        } else {
            cur_run3 = 0;
        }
    }

    let ratio_x1000 = (((ge2_count as f64) * 1_000.0) / (levels.len() as f64))
        .round()
        .clamp(0.0, 1_000.0) as u16;
    let max_run3_sec = (max_run3 as f64) / fps;
    let max_run2_sec = (max_run2 as f64) / fps;

    let class = if ratio_x1000 >= 350 || max_run3_sec >= 2.0 {
        VocalClass::Lead
    } else if ratio_x1000 >= 80 || max_run2_sec >= 0.4 {
        VocalClass::Chops
    } else {
        VocalClass::Instrumental
    };
    (ratio_x1000, class)
}

/// Quantizes continuous `[0.0, 1.0]` probabilities to `PVDI` levels `0..=4` using a `±0.02`
/// (`0.04` band) Schmitt-trigger hysteresis around thresholds `[0.15, 0.35, 0.55, 0.78]`.
#[must_use]
pub fn quantize_probs_with_hysteresis(probs: &[f32]) -> Vec<u8> {
    const THRESH: [f32; 4] = [0.15, 0.35, 0.55, 0.78];
    const HYST: f32 = 0.02;

    if probs.is_empty() {
        return Vec::new();
    }

    let raw_level = |p: f32| -> u8 {
        if p >= THRESH[3] {
            4
        } else if p >= THRESH[2] {
            3
        } else if p >= THRESH[1] {
            2
        } else {
            u8::from(p >= THRESH[0])
        }
    };

    let mut out = Vec::with_capacity(probs.len());
    let mut current = raw_level(probs[0]);
    out.push(current);

    for &p in &probs[1..] {
        let clamped = p.clamp(0.0, 1.0);
        while current < 4 && clamped >= THRESH[usize::from(current)] + HYST {
            current += 1;
        }
        while current > 0 && clamped < THRESH[usize::from(current - 1)] - HYST {
            current -= 1;
        }
        out.push(current);
    }
    out
}

/// Applies a 5-frame (~230 ms @ 21.53 fps) median filter with edge clamping.
#[must_use]
fn median_filter_5(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    if n <= 2 {
        return input.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut win = [
            input[i.saturating_sub(2)],
            input[i.saturating_sub(1)],
            input[i],
            input[(i + 1).min(n - 1)],
            input[(i + 2).min(n - 1)],
        ];
        win.sort_by(f32::total_cmp);
        out.push(win[2]);
    }
    out
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn resample_probs_linear(src: &[f32], target_len: usize) -> Vec<f32> {
    if src.is_empty() || target_len == 0 {
        return Vec::new();
    }
    if src.len() == target_len {
        return src.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    }
    if src.len() == 1 {
        return vec![src[0].clamp(0.0, 1.0); target_len];
    }

    let mut out = Vec::with_capacity(target_len);
    let max_src = src.len() - 1;
    let scale = (max_src as f64) / ((target_len.saturating_sub(1)).max(1) as f64);
    for i in 0..target_len {
        let pos = (i as f64) * scale;
        let i0 = (pos.floor() as usize).min(max_src);
        let i1 = (i0 + 1).min(max_src);
        let alpha = (pos - (i0 as f64)) as f32;
        let val = src[i0].mul_add(1.0 - alpha, src[i1] * alpha);
        out.push(val.clamp(0.0, 1.0));
    }
    out
}

/// Lightweight fallback projection from Pass-1 128-Mel (`30..11k Hz`) to 64-Mel (`125..7.5k Hz`)
/// when a caller invokes `OnnxVocalEngine` (`YamnetBackbone`) without precomputed `yamnet_mel_64`.
fn project_mel128_to_yamnet64(mel_128: &MelSpectrogram) -> MelSpectrogram {
    let mut data = Vec::with_capacity(mel_128.frames * YAMNET_N_MELS);
    let src_m = mel_128.n_mels.max(1);
    for t in 0..mel_128.frames {
        let frame = &mel_128.data[t * src_m..(t + 1) * src_m];
        for k in 0..YAMNET_N_MELS {
            // Approximate mapping covering bins 5..112 (125..7500 Hz) inside 128-Mel.
            let src_idx = (5 + (k * 107) / YAMNET_N_MELS).min(src_m - 1);
            let lin = frame[src_idx].exp_m1().max(0.0) / 1_000.0;
            data.push((lin + 0.001).ln());
        }
    }
    MelSpectrogram {
        data,
        frames: mel_128.frames,
        n_mels: YAMNET_N_MELS,
        frame_rate_hz: mel_128.frame_rate_hz,
        sample_rate_hz: mel_128.sample_rate_hz,
        total_samples: mel_128.total_samples,
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pvdi_thresholds_hysteresis_and_rollup_match_spec() {
        let probs = vec![
            0.05, 0.05, 0.05, 0.05, 0.05, // level 0
            0.25, 0.25, 0.25, 0.25, 0.25, // level 1
            0.45, 0.45, 0.45, 0.45, 0.45, // level 2
            0.65, 0.65, 0.65, 0.65, 0.65, // level 3
            0.90, 0.90, 0.90, 0.90, 0.90, // level 4
        ];
        let levels = quantize_probs_with_hysteresis(&probs);
        assert_eq!(levels[0], 0);
        assert_eq!(levels[7], 1);
        assert_eq!(levels[12], 2);
        assert_eq!(levels[17], 3);
        assert_eq!(levels[22], 4);

        let (ratio, class) = rollup_vocal_levels(&levels, PVDI_FRAME_RATE_HZ);
        assert_eq!(ratio, 600);
        assert_eq!(class, VocalClass::Lead);

        assert!(!vocal_source_writes_anlz_pvdi(VocalSource::DspFallback));
        assert!(!vocal_source_writes_anlz_pvdi(VocalSource::None));
        assert!(vocal_source_writes_anlz_pvdi(VocalSource::OnnxYamnet));
        assert!(vocal_source_writes_anlz_pvdi(VocalSource::OnnxSvd));
        assert!(vocal_source_writes_anlz_pvdi(VocalSource::ImportedPvdi));
    }

    #[test]
    fn yamnet_vocal_aggregation_uses_verified_class_indices() {
        let mut scores = vec![0.0_f32; 521];
        scores[0] = 0.80; // Speech -> weighted 0.65 => 0.52
        assert!((aggregate_yamnet_vocal_score(&scores) - 0.52).abs() < 1e-5);
        scores[24] = 0.91; // Singing
        assert!((aggregate_yamnet_vocal_score(&scores) - 0.91).abs() < 1e-5);
    }
}
