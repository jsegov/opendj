//! Beat & downbeat tracking engine supporting both persistent `CoreML`/ONNX neural inference
//! (with cross-track micro-batching) and a clean-room spectral-flux DSP tracker, unified behind
//! shared Normal (weighted RANSAC + WLS + onset snap) and Dynamic (Bar-Pointer Viterbi/DBN)
//! post-processors.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use opendj_core::{BeatAnalysisMode, BeatEntry, BeatGrid};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::stft::MelSpectrogram;
use crate::{AnalyzerError, Result};

/// BPM search range matching rekordbox presets (`58–115`, `68–135`, `78–155`, `88–175`, `98–195`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpmRange {
    /// Minimum tempo in BPM (`>= 30`).
    pub min_bpm: u16,
    /// Maximum tempo in BPM (`> min_bpm`).
    pub max_bpm: u16,
}

impl BpmRange {
    /// rekordbox preset `58–115 BPM`.
    pub const PRESET_58_115: Self = Self {
        min_bpm: 58,
        max_bpm: 115,
    };
    /// rekordbox preset `68–135 BPM` (default).
    pub const PRESET_68_135: Self = Self {
        min_bpm: 68,
        max_bpm: 135,
    };
    /// rekordbox preset `78–155 BPM`.
    pub const PRESET_78_155: Self = Self {
        min_bpm: 78,
        max_bpm: 155,
    };
    /// rekordbox preset `88–175 BPM`.
    pub const PRESET_88_175: Self = Self {
        min_bpm: 88,
        max_bpm: 175,
    };
    /// rekordbox preset `98–195 BPM`.
    pub const PRESET_98_195: Self = Self {
        min_bpm: 98,
        max_bpm: 195,
    };

    /// Creates a validated [`BpmRange`].
    ///
    /// # Errors
    /// Returns [`AnalyzerError::InvalidInput`] if `min_bpm < 30` or `max_bpm <= min_bpm`.
    pub const fn new(min_bpm: u16, max_bpm: u16) -> Result<Self> {
        if min_bpm < 30 || max_bpm <= min_bpm {
            return Err(AnalyzerError::InvalidInput(
                "BPM range must satisfy 30 <= min_bpm < max_bpm",
            ));
        }
        Ok(Self { min_bpm, max_bpm })
    }
}

impl Default for BpmRange {
    fn default() -> Self {
        Self::PRESET_68_135
    }
}

/// Frame-level beat & downbeat activation probabilities (`[0.0, 1.0]`) produced by either the
/// persistent ONNX neural model or the clean-room spectral-flux DSP frontend.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatActivations {
    /// Per-frame beat probability in `[0.0, 1.0]`.
    pub beat: Vec<f32>,
    /// Per-frame downbeat (`Beat 1`) probability in `[0.0, 1.0]`.
    pub downbeat: Vec<f32>,
    /// Frame rate in Hz matching `beat` / `downbeat`.
    pub frame_rate_hz: f32,
    /// Full source track duration in seconds.
    pub duration_sec: f64,
}

/// Pluggable beat & downbeat tracker contract implemented by [`DspBeatTracker`],
/// [`OnnxBeatEngine`], and [`OnnxBeatBatcher`].
pub trait BeatTracker: Send + Sync {
    /// Tracks beats and downbeats from a log-Mel spectrogram into a validated [`BeatGrid`].
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] on invalid inputs, ML runtime failures, or grid validation errors.
    fn track_beats(
        &self,
        mel: &MelSpectrogram,
        sample_rate_hz: u32,
        mode: BeatAnalysisMode,
        bpm_range: BpmRange,
    ) -> Result<BeatGrid>;
}

/// Batched neural beat activation inference backend consumed by [`OnnxBeatBatcher`].
pub trait BatchBeatModel: Send {
    /// Runs batched inference over `batch` (`len >= 1`), returning one [`BeatActivations`] per
    /// spectrogram in identical order.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if inference or tensor conversion fails.
    fn infer_batch(&mut self, batch: &[&MelSpectrogram]) -> Result<Vec<BeatActivations>>;
}

/// Configuration for the persistent `CoreML`/ONNX beat & downbeat engine and batcher.
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxBeatConfig {
    /// Path to the FP16 ONNX beat/downbeat model (e.g. `models/beat_this_fp16.onnx`).
    pub model_path: PathBuf,
    /// Optional explicit path to `libonnxruntime` dynamic library (`load-dynamic`).
    pub ort_dylib_path: Option<PathBuf>,
    /// Optional `CoreML` compiled model cache directory on macOS.
    pub coreml_cache_dir: Option<PathBuf>,
    /// Intra-op CPU threads (`1` avoids $O(N^2)$ oversubscription alongside DSP workers).
    pub intra_threads: usize,
    /// Inter-op CPU threads (`1` default).
    pub inter_threads: usize,
    /// Maximum cross-track batch size (`16..=32` recommended for ANE/GPU saturation).
    pub batch_size: usize,
    /// Maximum micro-batch collection wait in milliseconds before flushing a partial batch.
    pub batch_wait_ms: u64,
    /// Expected Mel band dimension (`128` for Beat This! contract).
    pub expected_mels: usize,
    /// Target model input frame rate in Hz (`50.0` for Beat This! contract).
    pub model_fps: f32,
}

impl OnnxBeatConfig {
    /// Creates a default configuration pointing at `model_path` (`batch_size = 16`, `50 fps`,
    /// `128` Mel bins, `1` intra/inter CPU thread).
    #[must_use]
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            ort_dylib_path: None,
            coreml_cache_dir: None,
            intra_threads: 1,
            inter_threads: 1,
            batch_size: 16,
            batch_wait_ms: 8,
            expected_mels: 128,
            model_fps: 50.0,
        }
    }
}

/// Persistent ONNX Runtime / `CoreML` beat & downbeat inference engine.
///
/// Loads the ONNX model **once** at startup with `CoreML` execution provider on macOS (targeting
/// Apple Neural Engine + GPU via `MLProgram` + `ComputeUnits::All`) and portable CPU fallback
/// elsewhere.
pub struct OnnxBeatEngine {
    session: Mutex<Session>,
    config: OnnxBeatConfig,
}

impl std::fmt::Debug for OnnxBeatEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxBeatEngine")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OnnxBeatEngine {
    /// Loads the ONNX beat/downbeat model once into a persistent `ort::session::Session`.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if the ONNX Runtime dylib, model file, or execution
    /// provider initialization fails.
    pub fn load(config: OnnxBeatConfig) -> Result<Self> {
        if !config.model_path.exists() {
            return Err(AnalyzerError::MlRuntime(format!(
                "ONNX beat model not found at '{}'",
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
                "failed to load ONNX model '{}': {e}",
                config.model_path.display()
            ))
        })?;

        tracing::info!(
            model = %config.model_path.display(),
            provider = crate::preferred_ml_provider(),
            batch_size = config.batch_size,
            "loaded persistent ONNX beat/downbeat model"
        );

        Ok(Self {
            session: Mutex::new(session),
            config,
        })
    }

    /// Returns the active [`OnnxBeatConfig`].
    #[must_use]
    pub const fn config(&self) -> &OnnxBeatConfig {
        &self.config
    }

    /// Runs a batched `[B, max_T, M] -> [B, max_T, 2]` inference pass over the persistent session.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] on shape mismatch or inference error.
    pub fn infer_batch_locked(&self, batch: &[&MelSpectrogram]) -> Result<Vec<BeatActivations>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }

        let mels = self.config.expected_mels;
        let target_fps = self.config.model_fps;

        // Resample each track to the model's frame rate and determine padded batch max_T.
        let resampled: Vec<MelSpectrogram> = batch
            .iter()
            .map(|mel| mel.resample_time(target_fps))
            .collect();
        for mel in &resampled {
            if mel.n_mels != mels {
                return Err(AnalyzerError::MlRuntime(format!(
                    "mel dimension mismatch: model expects {mels}, got {}",
                    mel.n_mels
                )));
            }
        }

        let max_t = resampled.iter().map(|m| m.frames).max().unwrap_or(0);
        if max_t == 0 {
            return Ok(resampled
                .iter()
                .map(|m| BeatActivations {
                    beat: Vec::new(),
                    downbeat: Vec::new(),
                    frame_rate_hz: m.frame_rate_hz,
                    duration_sec: m.duration_sec(),
                })
                .collect());
        }

        let b = resampled.len();
        let mut flat_input = vec![0.0_f32; b * max_t * mels];
        for (idx, mel) in resampled.iter().enumerate() {
            let dst_base = idx * max_t * mels;
            let copy_len = mel.frames * mels;
            flat_input[dst_base..dst_base + copy_len].copy_from_slice(&mel.data[..copy_len]);
        }

        let input_tensor = Tensor::from_array(([b, max_t, mels], flat_input))
            .map_err(|e| AnalyzerError::MlRuntime(format!("tensor creation failed: {e}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| AnalyzerError::MlRuntime("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| AnalyzerError::MlRuntime(format!("ONNX session run failed: {e}")))?;

        if outputs.len() == 0 {
            return Err(AnalyzerError::MlRuntime(
                "ONNX beat model produced zero output tensors".to_owned(),
            ));
        }

        let (out_shape, out_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| AnalyzerError::MlRuntime(format!("failed to extract f32 output: {e}")))?;

        let dims = out_shape.as_ref();
        if dims.len() != 3 || dims[2] < 2 {
            return Err(AnalyzerError::MlRuntime(format!(
                "expected output tensor shape [B, T, >=2], got {dims:?}"
            )));
        }
        let out_b = usize::try_from(dims[0]).unwrap_or(0);
        let out_t = usize::try_from(dims[1]).unwrap_or(0);
        let out_c = usize::try_from(dims[2]).unwrap_or(2);
        if out_b != b || out_slice.len() < out_b * out_t * out_c {
            return Err(AnalyzerError::MlRuntime(format!(
                "output tensor batch/size mismatch: expected B={b}, got {dims:?}"
            )));
        }

        // Detect whether model outputs raw logits (values outside [0, 1]) vs probabilities.
        let needs_sigmoid = out_slice.iter().any(|&v| !(0.0..=1.0).contains(&v));

        let mut results = Vec::with_capacity(b);
        for (idx, mel) in resampled.iter().enumerate() {
            let valid_t = mel.frames.min(out_t);
            let mut beat = Vec::with_capacity(valid_t);
            let mut downbeat = Vec::with_capacity(valid_t);
            let batch_base = idx * out_t * out_c;
            for t in 0..valid_t {
                let off = batch_base + t * out_c;
                let mut b_val = out_slice[off];
                let mut d_val = out_slice[off + 1];
                if needs_sigmoid {
                    b_val = sigmoid(b_val);
                    d_val = sigmoid(d_val);
                }
                beat.push(b_val.clamp(0.0, 1.0));
                downbeat.push(d_val.clamp(0.0, 1.0));
            }
            results.push(BeatActivations {
                beat,
                downbeat,
                frame_rate_hz: mel.frame_rate_hz,
                duration_sec: mel.duration_sec(),
            });
        }

        Ok(results)
    }
}

impl BatchBeatModel for OnnxBeatEngine {
    fn infer_batch(&mut self, batch: &[&MelSpectrogram]) -> Result<Vec<BeatActivations>> {
        self.infer_batch_locked(batch)
    }
}

impl BeatTracker for OnnxBeatEngine {
    fn track_beats(
        &self,
        mel: &MelSpectrogram,
        _sample_rate_hz: u32,
        mode: BeatAnalysisMode,
        bpm_range: BpmRange,
    ) -> Result<BeatGrid> {
        let mut acts = self.infer_batch_locked(&[mel])?;
        let Some(act) = acts.pop() else {
            return Ok(BeatGrid::new(mode, Vec::new())?);
        };
        postprocess_activations(&act, mode, bpm_range)
    }
}

struct BatchRequest {
    mel: MelSpectrogram,
    mode: BeatAnalysisMode,
    bpm_range: BpmRange,
    reply_tx: Sender<Result<BeatGrid>>,
}

struct BatcherWorker {
    handle: Mutex<Option<JoinHandle<()>>>,
    batches_executed: AtomicUsize,
    tracks_processed: AtomicUsize,
}

/// Persistent cross-track ML micro-batcher (`batch_size = 16..=32` over `crossbeam-channel`).
///
/// Multiple CPU DSP worker threads submit [`MelSpectrogram`]s concurrently via [`BeatTracker`];
/// one dedicated ML batcher thread packs in-flight tracks into `[B, T, M]` batches and runs a
/// single inference call on the persistent [`BatchBeatModel`] (e.g. [`OnnxBeatEngine`]).
#[derive(Clone)]
pub struct OnnxBeatBatcher {
    tx: Option<Sender<BatchRequest>>,
    worker: Arc<BatcherWorker>,
    batch_size: usize,
}

impl std::fmt::Debug for OnnxBeatBatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxBeatBatcher")
            .field("batch_size", &self.batch_size)
            .field("batches_executed", &self.batches_executed())
            .field("tracks_processed", &self.tracks_processed())
            .finish_non_exhaustive()
    }
}

impl OnnxBeatBatcher {
    /// Spawns a persistent cross-track ML batching worker owning `model`.
    ///
    /// `batch_size` is clamped to `1..=32`; `batch_wait_ms` caps the micro-batching collection
    /// window so low-concurrency calls still complete with low latency.
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] if the background batcher thread cannot be spawned.
    pub fn spawn<M: BatchBeatModel + 'static>(
        model: M,
        batch_size: usize,
        batch_wait_ms: u64,
    ) -> Result<Self> {
        let effective_batch = batch_size.clamp(1, 32);
        let queue_cap = (effective_batch * 4).max(16);
        let (tx, rx) = crossbeam_channel::bounded::<BatchRequest>(queue_cap);
        let wait_dur = Duration::from_millis(batch_wait_ms.max(1));

        let worker = Arc::new(BatcherWorker {
            handle: Mutex::new(None),
            batches_executed: AtomicUsize::new(0),
            tracks_processed: AtomicUsize::new(0),
        });
        let worker_bg = Arc::clone(&worker);

        let join = thread::Builder::new()
            .name("opendj-ml-batcher".to_owned())
            .spawn(move || {
                run_batcher_loop(model, &rx, effective_batch, wait_dur, &worker_bg);
            })
            .map_err(|e| AnalyzerError::MlRuntime(format!("failed to spawn ML batcher: {e}")))?;

        if let Ok(mut guard) = worker.handle.lock() {
            *guard = Some(join);
        }

        Ok(Self {
            tx: Some(tx),
            worker,
            batch_size: effective_batch,
        })
    }

    /// Loads an [`OnnxBeatEngine`] from `config` and immediately wraps it in a persistent
    /// [`OnnxBeatBatcher`].
    ///
    /// # Errors
    /// Returns [`AnalyzerError::MlRuntime`] on model load or thread spawn failure.
    pub fn from_config(config: OnnxBeatConfig) -> Result<Self> {
        let batch_size = config.batch_size;
        let wait_ms = config.batch_wait_ms;
        let engine = OnnxBeatEngine::load(config)?;
        Self::spawn(engine, batch_size, wait_ms)
    }

    /// Number of batched inference calls executed so far.
    #[must_use]
    pub fn batches_executed(&self) -> usize {
        self.worker.batches_executed.load(Ordering::Relaxed)
    }

    /// Total tracks processed by this batcher so far.
    #[must_use]
    pub fn tracks_processed(&self) -> usize {
        self.worker.tracks_processed.load(Ordering::Relaxed)
    }

    /// Configured maximum cross-track batch size.
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Submits a spectrogram for batched inference and blocks until its [`BeatGrid`] is ready.
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if the batcher has shut down or inference/post-processing fails.
    pub fn submit(
        &self,
        mel: MelSpectrogram,
        mode: BeatAnalysisMode,
        bpm_range: BpmRange,
    ) -> Result<BeatGrid> {
        let Some(tx) = &self.tx else {
            return Err(AnalyzerError::MlRuntime(
                "ML batcher is already shut down".to_owned(),
            ));
        };
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        tx.send(BatchRequest {
            mel,
            mode,
            bpm_range,
            reply_tx,
        })
        .map_err(|_| AnalyzerError::MlRuntime("ML batcher channel closed".to_owned()))?;

        reply_rx
            .recv()
            .map_err(|_| AnalyzerError::MlRuntime("ML batcher dropped reply channel".to_owned()))?
    }
}

impl Drop for OnnxBeatBatcher {
    fn drop(&mut self) {
        // Drop our sender first so the background thread exits once the last clone drops.
        self.tx.take();
        if Arc::strong_count(&self.worker) == 1
            && let Ok(mut guard) = self.worker.handle.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

impl BeatTracker for OnnxBeatBatcher {
    fn track_beats(
        &self,
        mel: &MelSpectrogram,
        _sample_rate_hz: u32,
        mode: BeatAnalysisMode,
        bpm_range: BpmRange,
    ) -> Result<BeatGrid> {
        self.submit(mel.clone(), mode, bpm_range)
    }
}

fn run_batcher_loop<M: BatchBeatModel>(
    mut model: M,
    rx: &Receiver<BatchRequest>,
    batch_size: usize,
    wait_dur: Duration,
    stats: &BatcherWorker,
) {
    let mut batch: Vec<BatchRequest> = Vec::with_capacity(batch_size);

    while let Ok(first) = rx.recv() {
        batch.clear();
        batch.push(first);

        let deadline = Instant::now() + wait_dur;
        while batch.len() < batch_size {
            match rx.try_recv() {
                Ok(req) => batch.push(req),
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    match rx.recv_timeout(deadline - now) {
                        Ok(req) => batch.push(req),
                        Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
        }

        let mel_refs: Vec<&MelSpectrogram> = batch.iter().map(|r| &r.mel).collect();
        let inference_result = model.infer_batch(&mel_refs);
        stats.batches_executed.fetch_add(1, Ordering::Relaxed);
        stats
            .tracks_processed
            .fetch_add(batch.len(), Ordering::Relaxed);

        match inference_result {
            Ok(activations) if activations.len() == batch.len() => {
                for (req, act) in batch.drain(..).zip(activations) {
                    let res = postprocess_activations(&act, req.mode, req.bpm_range);
                    let _ = req.reply_tx.send(res);
                }
            }
            Ok(activations) => {
                let msg = format!(
                    "batch model output count mismatch: sent {}, received {}",
                    batch.len(),
                    activations.len()
                );
                for req in batch.drain(..) {
                    let _ = req
                        .reply_tx
                        .send(Err(AnalyzerError::MlRuntime(msg.clone())));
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

/// Clean-room multi-band spectral-flux beat & downbeat tracker (100% offline, zero ML weights
/// required). Feeds the exact same Normal (RANSAC + WLS + onset snap) and Dynamic (Viterbi/DBN)
/// post-processors as [`OnnxBeatEngine`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DspBeatTracker;

impl DspBeatTracker {
    /// Extracts multi-band half-wave-rectified spectral-flux beat & downbeat activations directly
    /// from a log-Mel spectrogram.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn extract_activations(mel: &MelSpectrogram) -> BeatActivations {
        let t_len = mel.frames;
        let m = mel.n_mels;
        let fps = mel.frame_rate_hz.max(1.0);
        let duration_sec = mel.duration_sec();

        if t_len < 2 || m == 0 {
            return BeatActivations {
                beat: vec![0.0; t_len],
                downbeat: vec![0.0; t_len],
                frame_rate_hz: fps,
                duration_sec,
            };
        }

        // Split Mel bands into Low (kick/sub), Mid (snare/body), High (hats/transients).
        let low_end = (m / 5).max(1).min(m);
        let mid_end = ((m * 3) / 5).max(low_end).min(m);

        let mut flux_low = vec![0.0_f32; t_len];
        let mut flux_mid = vec![0.0_f32; t_len];
        let mut flux_high = vec![0.0_f32; t_len];
        let mut beat_raw = vec![0.0_f32; t_len];
        let mut frame_energy = vec![0.0_f32; t_len];

        let inv_low = 1.0 / (low_end.max(1) as f32);
        let inv_mid = 1.0 / ((mid_end - low_end).max(1) as f32);
        let inv_high = 1.0 / ((m - mid_end).max(1) as f32);
        let inv_m = 1.0 / (m as f32);

        for t in 0..t_len {
            let cur = &mel.data[t * m..(t + 1) * m];
            frame_energy[t] = cur.iter().sum::<f32>() * inv_m;
            if t == 0 {
                continue;
            }
            let prev = &mel.data[(t - 1) * m..t * m];

            let mut fl = 0.0_f32;
            for k in 0..low_end {
                fl += (cur[k] - prev[k]).max(0.0);
            }
            let mut fm = 0.0_f32;
            for k in low_end..mid_end {
                fm += (cur[k] - prev[k]).max(0.0);
            }
            let mut fh = 0.0_f32;
            for k in mid_end..m {
                fh += (cur[k] - prev[k]).max(0.0);
            }

            let nl = fl * inv_low;
            let nm = fm * inv_mid;
            let nh = fh * inv_high;
            flux_low[t] = nl;
            flux_mid[t] = nm;
            flux_high[t] = nh;
            beat_raw[t] = 1.6 * nl + 1.0 * nm + 0.5 * nh;
        }

        // Subtract local moving average (~+/- 120 ms) to isolate sharp rhythmic onsets.
        let half_win = ((fps * 0.12).round() as usize).max(2);
        let beat_odf = subtract_local_mean_rectified(&beat_raw, half_win);
        let beat = normalize_activations(&beat_odf);

        // Downbeat activation: combines onset prominence, total multi-band accent (bar-1
        // crash/bass/chord emphasis), and forward/backward spectral profile novelty.
        let nov_win = ((fps * 0.35).round() as usize).max(4);
        let mut downbeat_raw = vec![0.0_f32; t_len];
        let mut prefix_e = vec![0.0_f64; t_len + 1];
        for (i, &e) in frame_energy.iter().enumerate() {
            prefix_e[i + 1] = prefix_e[i] + f64::from(e);
        }

        let bar_win = ((fps * 1.0).round() as usize).max(8);
        let mut prefix_raw = vec![0.0_f64; t_len + 1];
        for (i, &v) in beat_raw.iter().enumerate() {
            prefix_raw[i + 1] = prefix_raw[i] + f64::from(v);
        }

        for t in 0..t_len {
            let b_prev_s = t.saturating_sub(nov_win);
            let b_next_e = (t + nov_win).min(t_len);
            let prev_len = (t - b_prev_s).max(1) as f64;
            let next_len = (b_next_e - t).max(1) as f64;
            let mean_prev = (prefix_e[t] - prefix_e[b_prev_s]) / prev_len;
            let mean_next = (prefix_e[b_next_e] - prefix_e[t]) / next_len;
            let energy_step = (mean_next - mean_prev).max(0.0) as f32;

            let w_s = t.saturating_sub(bar_win);
            let w_e = (t + bar_win).min(t_len);
            let local_avg_flux =
                ((prefix_raw[w_e] - prefix_raw[w_s]) / ((w_e - w_s).max(1) as f64)) as f32;

            // Excess multi-band transient accent (prominent on bar-1 downbeats).
            let excess_accent = (beat_raw[t] - local_avg_flux).max(0.0);
            let full_accent = flux_low[t] + 0.8 * flux_mid[t] + 1.2 * flux_high[t];
            downbeat_raw[t] = beat[t] * (0.5 * full_accent + excess_accent + 2.0 * energy_step);
        }

        let downbeat = normalize_activations(&downbeat_raw);

        BeatActivations {
            beat,
            downbeat,
            frame_rate_hz: fps,
            duration_sec,
        }
    }
}

impl BeatTracker for DspBeatTracker {
    fn track_beats(
        &self,
        mel: &MelSpectrogram,
        _sample_rate_hz: u32,
        mode: BeatAnalysisMode,
        bpm_range: BpmRange,
    ) -> Result<BeatGrid> {
        let activations = Self::extract_activations(mel);
        postprocess_activations(&activations, mode, bpm_range)
    }
}

/// Dispatches beat/downbeat activations to the Normal (constant-BPM RANSAC + WLS + snap) or
/// Dynamic (Bar-Pointer Viterbi/DBN) post-processor.
///
/// # Errors
/// Returns [`AnalyzerError`] if `bpm_range` is invalid or [`BeatGrid`] construction fails.
pub fn postprocess_activations(
    activations: &BeatActivations,
    mode: BeatAnalysisMode,
    bpm_range: BpmRange,
) -> Result<BeatGrid> {
    let _ = BpmRange::new(bpm_range.min_bpm, bpm_range.max_bpm)?;
    match mode {
        BeatAnalysisMode::Normal => postprocess_normal(activations, bpm_range),
        BeatAnalysisMode::Dynamic => postprocess_dynamic(activations, bpm_range),
    }
}

/// Weighted peak extracted with 3-point parabolic sub-frame timing precision.
#[derive(Debug, Clone, Copy)]
struct SubFramePeak {
    time_sec: f64,
    weight: f64,
}

/// Normal Mode (constant-BPM) beatgrid post-processor:
/// 1. Harmonic comb autocorrelation candidate extraction over `bpm_range`.
/// 2. Weighted RANSAC consensus scoring with closed-form circular-mean phase estimation.
/// 3. Weighted Linear Least Squares (WLS) tempo & phase fit across inlier beats.
/// 4. Downbeat (`Beat 1`) alignment across the 4 bar phases using `activations.downbeat`.
/// 5. Constant sub-ms onset snap + exact `BeatEntry` (`time_ms`, `time_us` 0..=999) generation.
///
/// # Errors
/// Returns [`AnalyzerError`] if `BeatGrid` validation fails.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn postprocess_normal(activations: &BeatActivations, bpm_range: BpmRange) -> Result<BeatGrid> {
    let fps = f64::from(activations.frame_rate_hz.max(1.0));
    let n = activations.beat.len();
    if n < 4 {
        return Ok(BeatGrid::new(BeatAnalysisMode::Normal, Vec::new())?);
    }

    let max_act = activations.beat.iter().copied().fold(0.0_f32, f32::max);
    if max_act <= 1e-6 {
        return Ok(BeatGrid::new(BeatAnalysisMode::Normal, Vec::new())?);
    }

    let min_period_sec = 60.0 / f64::from(bpm_range.max_bpm);
    let max_period_sec = 60.0 / f64::from(bpm_range.min_bpm);
    let min_lag = ((min_period_sec * fps).floor() as usize).max(2);
    let max_lag = ((max_period_sec * fps).ceil() as usize).min(n.saturating_sub(2));
    if max_lag <= min_lag {
        return Ok(BeatGrid::new(BeatAnalysisMode::Normal, Vec::new())?);
    }

    // 1. Sub-frame onset peak picking (3-point parabolic interpolation).
    let min_peak_gap = ((0.35 * min_period_sec * fps).round() as usize).max(2);
    let peaks = extract_subframe_peaks(&activations.beat, fps, max_act * 0.15, min_peak_gap);
    if peaks.len() < 2 {
        return Ok(BeatGrid::new(BeatAnalysisMode::Normal, Vec::new())?);
    }

    // 2. Normalized autocorrelation + harmonic comb candidates.
    let acf_max_lag = (max_lag.saturating_mul(3)).min(n.saturating_sub(1));
    let mut acf = vec![0.0_f64; acf_max_lag + 1];
    let mean_a = activations.beat.iter().map(|&v| f64::from(v)).sum::<f64>() / (n as f64);
    let centered: Vec<f64> = activations
        .beat
        .iter()
        .map(|&v| (f64::from(v) - mean_a).max(0.0))
        .collect();

    for lag in (min_lag / 2).max(1)..=acf_max_lag {
        let len = n - lag;
        if len == 0 {
            continue;
        }
        let mut acc = 0.0_f64;
        for t in 0..len {
            acc += centered[t] * centered[t + lag];
        }
        acf[lag] = acc / (len as f64);
    }

    let mut comb_candidates: Vec<(usize, f64)> = Vec::with_capacity(max_lag - min_lag + 1);
    for lag in min_lag..=max_lag {
        let mut score = acf[lag];
        if lag * 2 <= acf_max_lag {
            score += 0.50 * acf[lag * 2];
        }
        if lag * 3 <= acf_max_lag {
            score += 0.25 * acf[lag * 3];
        }
        if lag / 2 >= 1 {
            score += 0.20 * acf[lag / 2];
        }
        comb_candidates.push((lag, score));
    }
    comb_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Build continuous period hypotheses from top comb lags + pairwise peak intervals (RANSAC).
    let mut period_hypotheses: Vec<f64> = Vec::with_capacity(256);
    let mut selected_lags: Vec<usize> = Vec::new();
    for &(lag, _) in &comb_candidates {
        if selected_lags.iter().all(|&prev| prev.abs_diff(lag) >= 2) {
            selected_lags.push(lag);
            // Sweep lag +/- 1.0 frame at 0.05-frame resolution.
            for step in -20_i32..=20 {
                let p = ((lag as f64) + f64::from(step) * 0.05) / fps;
                if (min_period_sec..=max_period_sec).contains(&p) {
                    period_hypotheses.push(p);
                }
            }
            if selected_lags.len() >= 5 {
                break;
            }
        }
    }

    // Add RANSAC pairwise peak-interval hypotheses over strongest 32 peaks.
    let mut strong_peaks = peaks.clone();
    strong_peaks.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    strong_peaks.truncate(32);
    strong_peaks.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    for i in 0..strong_peaks.len() {
        for j in (i + 1)..strong_peaks.len().min(i + 9) {
            let dt = strong_peaks[j].time_sec - strong_peaks[i].time_sec;
            for div in [1.0_f64, 2.0, 4.0, 8.0] {
                let p = dt / div;
                if (min_period_sec..=max_period_sec).contains(&p) {
                    period_hypotheses.push(p);
                }
            }
        }
    }

    // 3. Weighted RANSAC consensus scoring with closed-form circular-mean phase.
    let mut best_period = 0.5_f64.clamp(min_period_sec, max_period_sec);
    let mut best_phase = 0.0_f64;
    let mut best_score = f64::NEG_INFINITY;

    for &p in &period_hypotheses {
        let phase = circular_mean_phase(&peaks, p);
        let score = score_grid_consensus(&peaks, p, phase);
        if score > best_score {
            best_score = score;
            best_period = p;
            best_phase = phase;
        }
    }

    // 4. Two rounds of Weighted Linear Least Squares (WLS) tempo + phase refinement on inliers.
    let mut period = best_period;
    let mut phase = best_phase;
    for _ in 0..2 {
        let tol = 0.12 * period;
        let mut sum_w = 0.0_f64;
        let mut sum_weighted_idx = 0.0_f64;
        let mut sum_weighted_time = 0.0_f64;
        let mut inliers: Vec<(f64, f64, f64)> = Vec::new();

        for pk in &peaks {
            let k = ((pk.time_sec - phase) / period).round();
            let err = pk.time_sec - (phase + k * period);
            if err.abs() <= tol {
                sum_w += pk.weight;
                sum_weighted_idx += pk.weight * k;
                sum_weighted_time += pk.weight * pk.time_sec;
                inliers.push((k, pk.time_sec, pk.weight));
            }
        }

        if inliers.len() >= 2 && sum_w > 1e-9 {
            let mean_k = sum_weighted_idx / sum_w;
            let mean_t = sum_weighted_time / sum_w;
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for &(k, t, w) in &inliers {
                let dk = k - mean_k;
                num += w * dk * (t - mean_t);
                den += w * dk * dk;
            }
            if den > 1e-9 {
                let fitted_p = num / den;
                if (min_period_sec..=max_period_sec).contains(&fitted_p) {
                    period = fitted_p;
                    phase = (mean_t - fitted_p * mean_k).rem_euclid(fitted_p);
                }
            }
        }
    }

    // 5. Sub-ms constant onset snap (weighted median residual across matched peaks).
    let snap_tol = 0.06 * period;
    let mut residuals: Vec<(f64, f64)> = Vec::new();
    for pk in &peaks {
        let k = ((pk.time_sec - phase) / period).round();
        let resid = pk.time_sec - (phase + k * period);
        if resid.abs() <= snap_tol {
            residuals.push((resid, pk.weight));
        }
    }
    if !residuals.is_empty() {
        let delta = weighted_median(&mut residuals);
        phase = (phase + delta).rem_euclid(period);
    }

    // 6. Generate beat timestamps across track duration & align Beat 1 via downbeat activations.
    let duration_sec = activations.duration_sec.max((n as f64) / fps);
    let mut beat_times: Vec<f64> = Vec::new();
    let mut t = phase;
    while t <= duration_sec + 1e-4 {
        beat_times.push(t);
        t += period;
    }
    if beat_times.is_empty() {
        return Ok(BeatGrid::new(BeatAnalysisMode::Normal, Vec::new())?);
    }

    let downbeat_phase = choose_downbeat_phase(&beat_times, &activations.downbeat, fps);
    let bpm_x100 = ((6_000.0 / period).round().clamp(1.0, 65_535.0)) as u16;

    let mut entries = Vec::with_capacity(beat_times.len());
    let mut last_us = 0_u64;
    for (idx, &bt) in beat_times.iter().enumerate() {
        let beat_num = (((idx + 4 - downbeat_phase) % 4) + 1) as u16;
        let ts_us = ((bt.max(0.0) * 1_000_000.0).round() as u64).max(last_us);
        last_us = ts_us;
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }

    Ok(BeatGrid::new(BeatAnalysisMode::Normal, entries)?)
}

/// Dynamic Mode (variable-BPM) beatgrid post-processor implementing a clean-room Bar-Pointer
/// Viterbi / DBN state-space decoder that tracks live tempo drift and 4/4 downbeats.
///
/// # Errors
/// Returns [`AnalyzerError`] if `BeatGrid` validation fails.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn postprocess_dynamic(activations: &BeatActivations, bpm_range: BpmRange) -> Result<BeatGrid> {
    let orig_fps = f64::from(activations.frame_rate_hz.max(1.0));
    if activations.beat.len() < 4 {
        return Ok(BeatGrid::new(BeatAnalysisMode::Dynamic, Vec::new())?);
    }
    let max_act = activations.beat.iter().copied().fold(0.0_f32, f32::max);
    if max_act <= 1e-6 {
        return Ok(BeatGrid::new(BeatAnalysisMode::Dynamic, Vec::new())?);
    }

    // Run Bar-Pointer DBN at ~50 Hz for O(T) speed (~3,000 states), then refine to sub-ms on
    // full-rate activations.
    let dbn_fps = if orig_fps > 60.0 { 50.0_f64 } else { orig_fps };
    let beat_50 = resample_curve_max(&activations.beat, orig_fps, dbn_fps);
    let downbeat_50 = resample_curve_max(&activations.downbeat, orig_fps, dbn_fps);
    let n_frames = beat_50.len();
    if n_frames < 4 {
        return Ok(BeatGrid::new(BeatAnalysisMode::Dynamic, Vec::new())?);
    }

    let min_interval = ((60.0 * dbn_fps / f64::from(bpm_range.max_bpm)).floor() as usize).max(6);
    let max_interval =
        ((60.0 * dbn_fps / f64::from(bpm_range.min_bpm)).ceil() as usize).max(min_interval + 1);
    let num_tempos = max_interval - min_interval + 1;

    // Flat state layout: for each tempo v (interval T_v), 4 beats × T_v phases.
    let mut tempo_offsets = Vec::with_capacity(num_tempos);
    let mut tempo_intervals = Vec::with_capacity(num_tempos);
    let mut total_states = 0_usize;
    for v in 0..num_tempos {
        let tv = min_interval + v;
        tempo_offsets.push(total_states);
        tempo_intervals.push(tv);
        total_states += 4 * tv;
    }

    // Precompute transition-target metadata for the `4 * num_tempos` beat-boundary states.
    let mut prev_scores = vec![0.0_f32; total_states];
    let mut curr_scores = vec![f32::NEG_INFINITY; total_states];
    // Store backpointers ONLY for the `4 * num_tempos` beat-boundary states per frame (tiny!).
    let num_boundaries = 4 * num_tempos;
    let mut boundary_backptr = vec![0_u16; n_frames * num_boundaries];

    let obs_lambda = 16.0_f32;
    let inv_lambda_minus_1 = 1.0 / (obs_lambda - 1.0);
    let tempo_inertia = 2.5_f32;

    for t in 0..n_frames {
        let pb = beat_50[t].clamp(1e-4, 1.0 - 1e-4);
        let pd = downbeat_50[t].clamp(1e-4, 1.0 - 1e-4);

        let ll_non_beat = ((1.0 - pb) * inv_lambda_minus_1).ln();
        let ll_beat = pb.ln() + (1.0 - pd * 0.5).ln();
        let ll_downbeat = pb.ln() + (0.25 + 0.75 * pd).ln();

        let bp_row = &mut boundary_backptr[t * num_boundaries..(t + 1) * num_boundaries];

        for v in 0..num_tempos {
            let tv = tempo_intervals[v];
            let base = tempo_offsets[v];

            for b in 0..4_usize {
                let beat_base = base + b * tv;

                // 1. Interior states (p = 1..tv): deterministic predecessor s - 1!
                for p in 1..tv {
                    curr_scores[beat_base + p] = prev_scores[beat_base + p - 1] + ll_non_beat;
                }

                // 2. Beat boundary state (p == 0): transition from prev_beat end across +/- 2 tempos.
                let prev_b = (b + 3) & 3;
                let v_lo = v.saturating_sub(2);
                let v_hi = (v + 2).min(num_tempos - 1);

                let mut best_prev_score = f32::NEG_INFINITY;
                let mut best_prev_v = v;
                for pv in v_lo..=v_hi {
                    let prev_tv = tempo_intervals[pv];
                    let prev_state = tempo_offsets[pv] + prev_b * prev_tv + (prev_tv - 1);
                    let diff = (v as f32) - (pv as f32);
                    let cand = prev_scores[prev_state] - tempo_inertia * diff * diff;
                    if cand > best_prev_score {
                        best_prev_score = cand;
                        best_prev_v = pv;
                    }
                }

                let obs = if b == 0 { ll_downbeat } else { ll_beat };
                curr_scores[beat_base] = best_prev_score + obs;
                bp_row[v * 4 + b] = best_prev_v as u16;
            }
        }

        // Normalize scores by subtracting max every frame to prevent float underflow on long tracks.
        let max_s = curr_scores
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if max_s.is_finite() {
            for s in &mut curr_scores {
                *s -= max_s;
            }
        }
        std::mem::swap(&mut prev_scores, &mut curr_scores);
    }

    // Find best terminal state and backtrack.
    let mut best_state = 0_usize;
    let mut best_final = f32::NEG_INFINITY;
    for (s, &score) in prev_scores.iter().enumerate() {
        if score > best_final {
            best_final = score;
            best_state = s;
        }
    }

    let (mut cur_v, mut cur_b, mut cur_p) =
        decode_state(best_state, &tempo_offsets, &tempo_intervals);
    let mut raw_beats: Vec<(usize, u16, usize)> = Vec::new();

    for t in (0..n_frames).rev() {
        if cur_p == 0 {
            raw_beats.push((t, (cur_b + 1) as u16, tempo_intervals[cur_v]));
            let prev_v = usize::from(boundary_backptr[t * num_boundaries + cur_v * 4 + cur_b]);
            cur_b = (cur_b + 3) & 3;
            cur_v = prev_v.min(num_tempos - 1);
            cur_p = tempo_intervals[cur_v] - 1;
        } else {
            cur_p -= 1;
        }
    }
    raw_beats.reverse();

    if raw_beats.is_empty() {
        return Ok(BeatGrid::new(BeatAnalysisMode::Dynamic, Vec::new())?);
    }

    // Refine decoded beat frames to sub-ms timestamps on the full-rate beat activation curve.
    let snap_radius_frames = ((0.030 * orig_fps).round() as usize).max(1);
    let mut refined_times: Vec<(u64, u16)> = Vec::with_capacity(raw_beats.len());
    let mut last_us = 0_u64;

    for &(t_50, beat_num, _) in &raw_beats {
        let coarse_sec = (t_50 as f64) / dbn_fps;
        let refined_sec =
            snap_to_local_peak(&activations.beat, orig_fps, coarse_sec, snap_radius_frames);
        let ts_us = ((refined_sec.max(0.0) * 1_000_000.0).round() as u64).max(last_us);
        last_us = ts_us;
        refined_times.push((ts_us, beat_num));
    }

    // Compute instantaneous BPM per beat from consecutive intervals (clamped to bpm_range).
    let min_x100 = u32::from(bpm_range.min_bpm) * 100;
    let max_x100 = u32::from(bpm_range.max_bpm) * 100;
    let mut entries = Vec::with_capacity(refined_times.len());

    for i in 0..refined_times.len() {
        let (ts_us, beat_num) = refined_times[i];
        let interval_us = if i + 1 < refined_times.len() {
            refined_times[i + 1].0.saturating_sub(ts_us)
        } else if i > 0 {
            ts_us.saturating_sub(refined_times[i - 1].0)
        } else {
            let tv = raw_beats[i].2;
            (((tv as f64) / dbn_fps) * 1_000_000.0).round() as u64
        };

        let bpm_u32 = if interval_us > 1_000 {
            let raw = (6_000_000_000.0 / (interval_us as f64)).round() as u32;
            raw.clamp(min_x100, max_x100)
        } else {
            min_x100
        };
        let bpm_x100 = u16::try_from(bpm_u32).unwrap_or(u16::MAX);
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }

    Ok(BeatGrid::new(BeatAnalysisMode::Dynamic, entries)?)
}

fn decode_state(state: usize, offsets: &[usize], intervals: &[usize]) -> (usize, usize, usize) {
    let v = offsets
        .partition_point(|&off| off <= state)
        .saturating_sub(1);
    let rem = state.saturating_sub(offsets[v]);
    let tv = intervals[v];
    let b = (rem / tv).min(3);
    let p = rem % tv;
    (v, b, p)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn subtract_local_mean_rectified(signal: &[f32], half_win: usize) -> Vec<f32> {
    let n = signal.len();
    let mut prefix = vec![0.0_f64; n + 1];
    for (i, &v) in signal.iter().enumerate() {
        prefix[i + 1] = prefix[i] + f64::from(v);
    }
    let mut out = Vec::with_capacity(n);
    for (i, &val) in signal.iter().enumerate() {
        let s = i.saturating_sub(half_win);
        let e = (i + half_win + 1).min(n);
        let mean = ((prefix[e] - prefix[s]) / ((e - s).max(1) as f64)) as f32;
        out.push((val - mean).max(0.0));
    }
    out
}

fn normalize_activations(values: &[f32]) -> Vec<f32> {
    let max_val = values.iter().copied().fold(0.0_f32, f32::max);
    if max_val <= 1e-9 {
        return vec![0.0; values.len()];
    }
    let inv = 1.0 / max_val;
    values.iter().map(|&v| (v * inv).clamp(0.0, 1.0)).collect()
}

#[allow(clippy::cast_precision_loss)]
fn extract_subframe_peaks(
    curve: &[f32],
    fps: f64,
    threshold: f32,
    min_gap: usize,
) -> Vec<SubFramePeak> {
    let n = curve.len();
    if n < 3 {
        return Vec::new();
    }

    let mut raw_peaks: Vec<(usize, f32)> = Vec::new();
    for i in 1..(n - 1) {
        let v = curve[i];
        if v >= threshold && v >= curve[i - 1] && v > curve[i + 1] {
            if let Some(last) = raw_peaks.last_mut()
                && i - last.0 < min_gap
            {
                if v > last.1 {
                    *last = (i, v);
                }
                continue;
            }
            raw_peaks.push((i, v));
        }
    }

    let mut peaks = Vec::with_capacity(raw_peaks.len());
    for (i, v) in raw_peaks {
        let a = f64::from(curve[i - 1]);
        let b = f64::from(v);
        let c = f64::from(curve[i + 1]);
        let denom = a - 2.0 * b + c;
        let delta = if denom.abs() > 1e-12 {
            (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        peaks.push(SubFramePeak {
            time_sec: ((i as f64) + delta) / fps,
            weight: b,
        });
    }
    peaks
}

fn circular_mean_phase(peaks: &[SubFramePeak], period: f64) -> f64 {
    let two_pi_over_p = std::f64::consts::TAU / period;
    let mut sin_sum = 0.0_f64;
    let mut cos_sum = 0.0_f64;
    for pk in peaks {
        let angle = pk.time_sec * two_pi_over_p;
        let (s, c) = angle.sin_cos();
        sin_sum += pk.weight * s;
        cos_sum += pk.weight * c;
    }
    let mean_angle = sin_sum.atan2(cos_sum);
    (mean_angle / two_pi_over_p).rem_euclid(period)
}

fn score_grid_consensus(peaks: &[SubFramePeak], period: f64, phase: f64) -> f64 {
    let sigma = 0.045 * period;
    let inv_two_sigma2 = 0.5 / (sigma * sigma);
    let mut score = 0.0_f64;
    for pk in peaks {
        let rem = (pk.time_sec - phase).rem_euclid(period);
        let dist = rem.min(period - rem);
        score += pk.weight * (-dist * dist * inv_two_sigma2).exp();
    }
    score
}

fn weighted_median(items: &mut [(f64, f64)]) -> f64 {
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = items.iter().map(|x| x.1).sum();
    if total_w <= 1e-12 {
        return 0.0;
    }
    let half = 0.5 * total_w;
    let mut acc = 0.0_f64;
    for &(val, w) in items.iter() {
        acc += w;
        if acc >= half {
            return val;
        }
    }
    items.last().map_or(0.0, |x| x.0)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn choose_downbeat_phase(beat_times: &[f64], downbeat: &[f32], fps: f64) -> usize {
    if downbeat.is_empty() {
        return 0;
    }
    let win = ((0.025 * fps).round() as usize).max(1);
    let mut phase_scores = [0.0_f64; 4];
    for (idx, &t) in beat_times.iter().enumerate() {
        let center = (t * fps).round() as usize;
        if center >= downbeat.len() {
            continue;
        }
        let s = center.saturating_sub(win);
        let e = (center + win + 1).min(downbeat.len());
        let peak = downbeat[s..e].iter().copied().fold(0.0_f32, f32::max);
        phase_scores[idx % 4] += f64::from(peak);
    }

    let mut best_phase = 0_usize;
    let mut best_score = phase_scores[0];
    for (p, &score) in phase_scores.iter().enumerate().skip(1) {
        if score > best_score {
            best_score = score;
            best_phase = p;
        }
    }
    best_phase
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn resample_curve_max(src: &[f32], src_fps: f64, dst_fps: f64) -> Vec<f32> {
    if src.is_empty() || (src_fps - dst_fps).abs() < 0.25 {
        return src.to_vec();
    }
    let ratio = src_fps / dst_fps;
    let out_len = (((src.len() as f64) / ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let s = ((i as f64) * ratio).floor() as usize;
        let e = ((((i + 1) as f64) * ratio).floor() as usize)
            .max(s + 1)
            .min(src.len());
        let peak = src[s.min(src.len() - 1)..e]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        out.push(peak);
    }
    out
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn snap_to_local_peak(curve: &[f32], fps: f64, coarse_sec: f64, radius: usize) -> f64 {
    if curve.len() < 3 {
        return coarse_sec;
    }
    let center = ((coarse_sec * fps).round() as usize).min(curve.len() - 1);
    let lo = center.saturating_sub(radius).max(1);
    let hi = (center + radius).min(curve.len() - 2);
    if lo > hi {
        return coarse_sec;
    }

    let mut best_i = center.clamp(lo, hi);
    let mut best_v = curve[best_i];
    for (offset, &v) in curve[lo..=hi].iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = lo + offset;
        }
    }
    if best_v <= 1e-4 {
        return coarse_sec;
    }

    let a = f64::from(curve[best_i - 1]);
    let b = f64::from(best_v);
    let c = f64::from(curve[best_i + 1]);
    let denom = a - 2.0 * b + c;
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    ((best_i as f64) + delta) / fps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stft::StreamingStft;
    use opendj_formats::anlz::Pqt2Section;
    use std::f64::consts::PI;

    /// Synthesizes a 4-on-the-floor kick/snare/bar-1 accent track at `bpm`.
    fn synth_four_on_the_floor(sr: u32, bpm: f64, duration_sec: f64) -> Vec<f32> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (f64::from(sr) * duration_sec).round() as usize;
        let beat_period = 60.0 / bpm;
        let mut out = vec![0.0_f32; n];

        let mut beat_idx = 0_usize;
        loop {
            #[allow(clippy::cast_precision_loss)]
            let onset_sec = 0.05 + (beat_idx as f64) * beat_period;
            if onset_sec >= duration_sec {
                break;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let start = (onset_sec * f64::from(sr)).round() as usize;
            let hit_len = (sr as usize / 8).min(n.saturating_sub(start));
            let in_bar = beat_idx % 4;

            for k in 0..hit_len {
                #[allow(clippy::cast_precision_loss)]
                let t = k as f64 / f64::from(sr);
                // Pitch-dropping 808-style kick on every beat.
                let kick_env = (-t * 28.0).exp();
                let kick_freq = 52.0 + 120.0 * (-t * 45.0).exp();
                let mut sample = 0.70 * kick_env * (2.0 * PI * kick_freq * t).sin();

                // Crisp snare body on beats 2 & 4.
                if in_bar == 1 || in_bar == 3 {
                    let snare_env = (-t * 35.0).exp();
                    sample += 0.25 * snare_env * (2.0 * PI * 210.0 * t).sin();
                }

                // Bright bar-1 accent chord/crash on beat 1.
                if in_bar == 0 {
                    let accent_env = (-t * 14.0).exp();
                    sample += 0.40
                        * accent_env
                        * ((2.0 * PI * 440.0 * t).sin()
                            + (2.0 * PI * 880.0 * t).sin()
                            + (2.0 * PI * 3_520.0 * t).sin())
                        / 3.0;
                }

                #[allow(clippy::cast_possible_truncation)]
                {
                    out[start + k] = (out[start + k] + sample as f32).clamp(-1.0, 1.0);
                }
            }
            beat_idx += 1;
        }
        out
    }

    #[test]
    fn dsp_beat_tracker_normal_mode_locks_128_bpm_within_tenth_bpm() {
        let sr = 44_100_u32;
        let pcm = synth_four_on_the_floor(sr, 128.0, 16.0);
        let mut stft = StreamingStft::with_defaults(sr, 100, Some(pcm.len() as u64));
        for chunk in pcm.chunks(opendj_decode::DECODED_CHUNK_FRAMES) {
            stft.process_chunk(chunk, chunk);
        }
        let (mel, _) = stft.finish();

        let tracker = DspBeatTracker;
        let grid = tracker.track_beats(&mel, sr, BeatAnalysisMode::Normal, BpmRange::PRESET_68_135);
        assert!(grid.is_ok(), "track_beats failed: {grid:?}");
        if let Ok(grid) = grid {
            assert!(grid.len() >= 30, "expected >= 30 beats, got {}", grid.len());
            let avg_bpm = f64::from(grid.average_bpm_x100().unwrap_or(0)) / 100.0;
            assert!(
                (avg_bpm - 128.0).abs() <= 0.1,
                "expected 128.00 +/- 0.1 BPM, got {avg_bpm:.2}"
            );
            assert!(grid.validate().is_ok());

            // Verify PQT2 checksum round-trip validity.
            let pqt2 = Pqt2Section::from_beat_grid(&grid);
            assert!(pqt2.is_ok());
            if let Ok(pqt2) = pqt2 {
                assert_eq!(pqt2.pqtz_checksum, grid.pqtz_checksum());
                assert_eq!(pqt2.time_us.len(), grid.len());
            }
        }
    }

    #[test]
    fn dynamic_viterbi_dbn_tracks_tempo_drift() {
        // Synthetic beat activation curve ramping smoothly from 118 BPM to 126 BPM over 16 s.
        let fps = 100.0_f64;
        let duration = 16.0_f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (fps * duration) as usize;
        let mut beat = vec![0.02_f32; n];
        let mut downbeat = vec![0.01_f32; n];

        let mut t = 0.25_f64;
        let mut beat_idx = 0_usize;
        while t < duration - 0.2 {
            let bpm = 118.0 + 8.0 * (t / duration);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let center = (t * fps).round() as usize;
            for d in -2_i32..=2 {
                let idx = center.saturating_add_signed(d as isize);
                if idx < n {
                    let g = (-0.5 * f64::from(d * d) / 0.8).exp();
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        beat[idx] = beat[idx].max((0.95 * g) as f32);
                        if beat_idx.is_multiple_of(4) {
                            downbeat[idx] = downbeat[idx].max((0.92 * g) as f32);
                        }
                    }
                }
            }
            t += 60.0 / bpm;
            beat_idx += 1;
        }

        let acts = BeatActivations {
            beat,
            downbeat,
            frame_rate_hz: 100.0,
            duration_sec: duration,
        };
        let grid = postprocess_dynamic(&acts, BpmRange::PRESET_68_135);
        assert!(grid.is_ok(), "dynamic postprocess failed: {grid:?}");
        if let Ok(grid) = grid {
            assert_eq!(grid.mode, BeatAnalysisMode::Dynamic);
            assert!(grid.len() >= 28, "expected >= 28 beats, got {}", grid.len());
            let early_bpm = grid.entries[2].bpm();
            let late_bpm = grid.entries[grid.len() - 3].bpm();
            assert!(
                late_bpm > early_bpm + 2.0,
                "Dynamic DBN should track upward tempo ramp: early={early_bpm:.2}, late={late_bpm:.2}"
            );
            assert!(grid.validate().is_ok());
        }
    }

    /// Mock batch model to test cross-track micro-batching in [`OnnxBeatBatcher`] 100% offline.
    struct MockBatchModel {
        max_seen_batch: Arc<AtomicUsize>,
    }

    impl BatchBeatModel for MockBatchModel {
        fn infer_batch(&mut self, batch: &[&MelSpectrogram]) -> Result<Vec<BeatActivations>> {
            self.max_seen_batch
                .fetch_max(batch.len(), Ordering::Relaxed);
            Ok(batch
                .iter()
                .map(|mel| DspBeatTracker::extract_activations(mel))
                .collect())
        }
    }

    #[test]
    fn onnx_beat_batcher_packs_concurrent_tracks_into_cross_track_batches() {
        let sr = 44_100_u32;
        let pcm = synth_four_on_the_floor(sr, 128.0, 6.0);
        let mut stft = StreamingStft::with_defaults(sr, 100, Some(pcm.len() as u64));
        for chunk in pcm.chunks(opendj_decode::DECODED_CHUNK_FRAMES) {
            stft.process_chunk(chunk, chunk);
        }
        let (mel, _) = stft.finish();

        let max_seen = Arc::new(AtomicUsize::new(0));
        let batcher = OnnxBeatBatcher::spawn(
            MockBatchModel {
                max_seen_batch: Arc::clone(&max_seen),
            },
            16,
            25,
        );
        assert!(batcher.is_ok());
        if let Ok(batcher) = batcher {
            let mut handles = Vec::new();
            for _ in 0..16 {
                let b = batcher.clone();
                let m = mel.clone();
                handles.push(thread::spawn(move || {
                    b.track_beats(&m, sr, BeatAnalysisMode::Normal, BpmRange::PRESET_68_135)
                }));
            }
            for h in handles {
                let joined = h.join();
                assert!(joined.is_ok());
                if let Ok(res) = joined {
                    assert!(res.is_ok());
                    if let Ok(grid) = res {
                        let bpm = f64::from(grid.average_bpm_x100().unwrap_or(0)) / 100.0;
                        assert!((bpm - 128.0).abs() <= 0.25, "unexpected bpm {bpm}");
                    }
                }
            }
            assert_eq!(batcher.tracks_processed(), 16);
            assert!(
                batcher.batches_executed() < 16,
                "expected cross-track batching (< 16 batches), ran {}",
                batcher.batches_executed()
            );
            assert!(max_seen.load(Ordering::Relaxed) >= 2);
        }
    }
}
