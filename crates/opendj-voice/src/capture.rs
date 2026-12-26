//! Lazy microphone input capture (`VoiceInputOwner`) and pluggable [`VoiceAudioSource`].
//!
//! Architecture & Privacy Invariants:
//! - On live hardware (`#[cfg(feature = "audio-input")]`), `cpal::Stream` lives exclusively on a
//!   dedicated OS thread (`opendj-voice-input`) so `VoiceInputOwner` stays `Send` across async
//!   tasks even though `cpal::Stream` is `!Send`.
//! - The microphone is opened **lazily** ONLY when a voice session activates (with explicit
//!   `stream.play()`), and dropped immediately when the session deactivates or stops so the macOS
//!   orange microphone indicator LED turns OFF whenever idle.
//! - Zero-hardware CI tests plug in [`MockVoiceAudioSource`] via [`VoiceInputOwner::from_source`].

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[cfg(feature = "audio-input")]
use ringbuf::HeapProd;
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapRb};

use crate::config::GEMINI_INPUT_SAMPLE_RATE_HZ;
use crate::error::{Result, VoiceError};

/// Pluggable mono `f32` voice audio source (implemented by [`MockVoiceAudioSource`] for CI tests
/// and custom capture backends).
pub trait VoiceAudioSource: Send + fmt::Debug {
    /// Returns the source's native sample rate in Hz (e.g., `16_000`, `44_100`, `48_000`).
    fn sample_rate_hz(&self) -> u32;

    /// Lazily opens and starts capturing audio.
    ///
    /// # Errors
    /// Returns [`VoiceError::AudioInput`] if the capture source cannot start.
    fn start(&mut self) -> Result<()>;

    /// Stops capture and releases underlying hardware resources.
    fn stop(&mut self);

    /// Returns `true` while audio capture is actively running.
    fn is_running(&self) -> bool;

    /// Drains up to `max_samples` mono `f32` samples into `dst`, returning the count appended.
    fn read_samples(&mut self, dst: &mut Vec<f32>, max_samples: usize) -> usize;
}

#[derive(Debug)]
struct MockSourceState {
    sample_rate_hz: u32,
    running: bool,
    start_count: usize,
    stop_count: usize,
    queue: VecDeque<f32>,
}

/// Thread-safe handle allowing tests to push synthetic microphone samples into a
/// [`MockVoiceAudioSource`] and inspect lazy `start` / `stop` lifecycle counts.
#[derive(Debug, Clone)]
pub struct MockVoiceAudioFeeder {
    state: Arc<Mutex<MockSourceState>>,
}

impl MockVoiceAudioFeeder {
    /// Enqueues mono `f32` samples at the mock source's configured sample rate.
    pub fn push_samples(&self, samples: &[f32]) {
        if let Ok(mut guard) = self.state.lock() {
            guard.queue.extend(samples);
        }
    }

    /// Enqueues `count` silent (`0.0`) mono samples.
    pub fn push_silence(&self, count: usize) {
        if let Ok(mut guard) = self.state.lock() {
            guard.queue.extend(std::iter::repeat_n(0.0_f32, count));
        }
    }

    /// Returns whether the mock microphone source is currently running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.state.lock().is_ok_and(|guard| guard.running)
    }

    /// Returns the number of times [`VoiceAudioSource::start`] was invoked.
    #[must_use]
    pub fn start_count(&self) -> usize {
        self.state.lock().map_or(0, |guard| guard.start_count)
    }

    /// Returns the number of times [`VoiceAudioSource::stop`] was invoked.
    #[must_use]
    pub fn stop_count(&self) -> usize {
        self.state.lock().map_or(0, |guard| guard.stop_count)
    }

    /// Returns currently queued unread sample count.
    #[must_use]
    pub fn queued_samples(&self) -> usize {
        self.state.lock().map_or(0, |guard| guard.queue.len())
    }
}

/// Deterministic zero-hardware [`VoiceAudioSource`] for unit and CI integration tests (`T1`-`T8`).
#[derive(Debug)]
pub struct MockVoiceAudioSource {
    state: Arc<Mutex<MockSourceState>>,
}

impl MockVoiceAudioSource {
    /// Creates a new [`MockVoiceAudioSource`] and its paired [`MockVoiceAudioFeeder`].
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> (Self, MockVoiceAudioFeeder) {
        let state = Arc::new(Mutex::new(MockSourceState {
            sample_rate_hz: sample_rate_hz.max(8_000),
            running: false,
            start_count: 0,
            stop_count: 0,
            queue: VecDeque::new(),
        }));
        (
            Self {
                state: Arc::clone(&state),
            },
            MockVoiceAudioFeeder { state },
        )
    }
}

impl VoiceAudioSource for MockVoiceAudioSource {
    fn sample_rate_hz(&self) -> u32 {
        self.state
            .lock()
            .map_or(GEMINI_INPUT_SAMPLE_RATE_HZ, |guard| guard.sample_rate_hz)
    }

    fn start(&mut self) -> Result<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::AudioInput("mock audio source lock poisoned".to_owned()))?;
        if !guard.running {
            guard.running = true;
            guard.start_count = guard.start_count.saturating_add(1);
        }
        Ok(())
    }

    fn stop(&mut self) {
        if let Ok(mut guard) = self.state.lock()
            && guard.running
        {
            guard.running = false;
            guard.stop_count = guard.stop_count.saturating_add(1);
        }
    }

    fn is_running(&self) -> bool {
        self.state.lock().is_ok_and(|guard| guard.running)
    }

    fn read_samples(&mut self, dst: &mut Vec<f32>, max_samples: usize) -> usize {
        let Ok(mut guard) = self.state.lock() else {
            return 0;
        };
        if !guard.running || max_samples == 0 {
            return 0;
        }
        let n = guard.queue.len().min(max_samples);
        dst.reserve(n);
        for _ in 0..n {
            if let Some(s) = guard.queue.pop_front() {
                dst.push(s);
            }
        }
        n
    }
}

/// Metadata describing an available host audio input device (available with `audio-input` feature).
#[cfg(feature = "audio-input")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputDeviceInfo {
    /// Human-readable device name reported by the platform audio host.
    pub name: String,
    /// Default input sample rate in Hz.
    pub default_sample_rate_hz: u32,
    /// Default input channel count.
    pub channels: u16,
    /// Whether this device is the system default input device.
    pub is_default: bool,
}

/// Enumerates all available host microphone input devices.
///
/// # Errors
/// Returns [`VoiceError::AudioInput`] if the platform audio host fails to enumerate devices.
#[cfg(feature = "audio-input")]
pub fn list_input_devices() -> Result<Vec<InputDeviceInfo>> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_owned()));
    let devices = host
        .input_devices()
        .map_err(|err| VoiceError::AudioInput(format!("failed to list input devices: {err}")))?;

    let mut out = Vec::new();
    for device in devices {
        let name = device.description().map_or_else(
            |_| "Unknown Input Device".to_owned(),
            |d| d.name().to_owned(),
        );
        if let Ok(cfg) = device.default_input_config() {
            let is_default = default_name.as_deref() == Some(name.as_str());
            out.push(InputDeviceInfo {
                name,
                default_sample_rate_hz: cfg.sample_rate(),
                channels: cfg.channels(),
                is_default,
            });
        }
    }
    Ok(out)
}

enum InputOwnerCommand {
    Activate {
        reply: mpsc::SyncSender<Result<u32>>,
    },
    Deactivate {
        reply: mpsc::SyncSender<()>,
    },
    Shutdown,
}

/// Owns a lazy microphone input backend on a dedicated OS thread (`opendj-voice-input`), exposing
/// a `Send` lock-free consumer ring for the async Gemini Live session loop.
///
/// The underlying `cpal::Stream` (or [`VoiceAudioSource`]) is ONLY opened on [`Self::activate`]
/// and is immediately stopped & dropped on [`Self::deactivate`] or [`Drop`], ensuring the macOS
/// microphone indicator LED stays off when idle.
pub struct VoiceInputOwner {
    cmd_tx: mpsc::Sender<InputOwnerCommand>,
    cons: HeapCons<f32>,
    sample_rate_hz: Arc<AtomicU32>,
    active: Arc<AtomicBool>,
    dropped_samples: Arc<AtomicUsize>,
    worker: Option<JoinHandle<()>>,
}

impl fmt::Debug for VoiceInputOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoiceInputOwner")
            .field("sample_rate_hz", &self.sample_rate_hz())
            .field("active", &self.is_active())
            .field("available_samples", &self.available_samples())
            .field("dropped_samples", &self.dropped_samples())
            .finish_non_exhaustive()
    }
}

impl VoiceInputOwner {
    /// Creates a [`VoiceInputOwner`] driven by a custom or mock [`VoiceAudioSource`] on a
    /// dedicated worker thread (zero platform audio hardware required).
    ///
    /// # Errors
    /// Returns [`VoiceError::AudioInput`] if the worker thread fails to spawn.
    pub fn from_source(mut source: Box<dyn VoiceAudioSource>) -> Result<Self> {
        let initial_sr = source.sample_rate_hz().max(8_000);
        let ring_capacity = (initial_sr as usize).max(48_000) * 2;
        let rb = HeapRb::<f32>::new(ring_capacity);
        let (mut prod, cons) = rb.split();
        let (cmd_tx, cmd_rx) = mpsc::channel::<InputOwnerCommand>();
        let sample_rate_hz = Arc::new(AtomicU32::new(initial_sr));
        let active = Arc::new(AtomicBool::new(false));
        let dropped_samples = Arc::new(AtomicUsize::new(0));

        let sr_clone = Arc::clone(&sample_rate_hz);
        let active_clone = Arc::clone(&active);
        let dropped_clone = Arc::clone(&dropped_samples);

        let worker = thread::Builder::new()
            .name("opendj-voice-input-mock".to_owned())
            .spawn(move || {
                let mut scratch = Vec::with_capacity(2_048);
                loop {
                    match cmd_rx.recv_timeout(Duration::from_millis(5)) {
                        Ok(InputOwnerCommand::Activate { reply }) => {
                            let res = source.start().map(|()| {
                                let sr = source.sample_rate_hz().max(8_000);
                                sr_clone.store(sr, Ordering::Release);
                                active_clone.store(true, Ordering::Release);
                                sr
                            });
                            let _ = reply.send(res);
                        }
                        Ok(InputOwnerCommand::Deactivate { reply }) => {
                            source.stop();
                            active_clone.store(false, Ordering::Release);
                            let _ = reply.send(());
                        }
                        Ok(InputOwnerCommand::Shutdown)
                        | Err(mpsc::RecvTimeoutError::Disconnected) => {
                            source.stop();
                            active_clone.store(false, Ordering::Release);
                            break;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }

                    if active_clone.load(Ordering::Acquire) {
                        scratch.clear();
                        let read = source.read_samples(&mut scratch, 2_048);
                        if read > 0 {
                            let pushed = prod.push_slice(&scratch[..read]);
                            let dropped = read.saturating_sub(pushed);
                            if dropped > 0 {
                                dropped_clone.fetch_add(dropped, Ordering::Relaxed);
                            }
                        }
                    }
                }
            })
            .map_err(|err| {
                VoiceError::AudioInput(format!("failed to spawn input thread: {err}"))
            })?;

        Ok(Self {
            cmd_tx,
            cons,
            sample_rate_hz,
            active,
            dropped_samples,
            worker: Some(worker),
        })
    }

    /// Creates a lazy `cpal 0.18` host microphone [`VoiceInputOwner`] on a dedicated OS thread.
    ///
    /// Does NOT open the microphone stream until [`Self::activate`] is called!
    ///
    /// # Errors
    /// Returns [`VoiceError::AudioInput`] if the worker thread fails to spawn.
    #[cfg(feature = "audio-input")]
    pub fn new_cpal(device_name: Option<String>) -> Result<Self> {
        let rb = HeapRb::<f32>::new(96_000 * 2);
        let (prod, cons) = rb.split();
        let (cmd_tx, cmd_rx) = mpsc::channel::<InputOwnerCommand>();
        let sample_rate_hz = Arc::new(AtomicU32::new(48_000));
        let active = Arc::new(AtomicBool::new(false));
        let dropped_samples = Arc::new(AtomicUsize::new(0));

        let sr_clone = Arc::clone(&sample_rate_hz);
        let active_clone = Arc::clone(&active);
        let dropped_clone = Arc::clone(&dropped_samples);

        let worker = thread::Builder::new()
            .name("opendj-voice-input-cpal".to_owned())
            .spawn(move || {
                run_cpal_input_thread(
                    device_name.as_deref(),
                    &cmd_rx,
                    prod,
                    &sr_clone,
                    &active_clone,
                    &dropped_clone,
                );
            })
            .map_err(|err| {
                VoiceError::AudioInput(format!("failed to spawn cpal input thread: {err}"))
            })?;

        Ok(Self {
            cmd_tx,
            cons,
            sample_rate_hz,
            active,
            dropped_samples,
            worker: Some(worker),
        })
    }

    /// Lazily opens and starts capturing microphone audio, returning the active sample rate in Hz.
    ///
    /// # Errors
    /// Returns [`VoiceError::AudioInput`] if opening or starting the input stream fails.
    pub fn activate(&mut self) -> Result<u32> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(InputOwnerCommand::Activate { reply: reply_tx })
            .map_err(|_| VoiceError::AudioInput("voice input thread stopped".to_owned()))?;
        reply_rx.recv().map_err(|_| {
            VoiceError::AudioInput("voice input activation channel closed".to_owned())
        })?
    }

    /// Stops capturing and immediately drops the underlying `cpal::Stream` so the OS mic LED
    /// turns off while idle.
    pub fn deactivate(&mut self) {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if self
            .cmd_tx
            .send(InputOwnerCommand::Deactivate { reply: reply_tx })
            .is_ok()
        {
            let _ = reply_rx.recv_timeout(Duration::from_secs(2));
        }
        self.flush();
    }

    /// Returns the active capture sample rate in Hz.
    #[must_use]
    pub fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz.load(Ordering::Acquire)
    }

    /// Returns `true` if microphone capture is currently active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Returns currently buffered unread mono samples.
    #[must_use]
    pub fn available_samples(&self) -> usize {
        self.cons.occupied_len()
    }

    /// Returns cumulative mono samples dropped due to ring overflow.
    #[must_use]
    pub fn dropped_samples(&self) -> usize {
        self.dropped_samples.load(Ordering::Relaxed)
    }

    /// Drains all currently queued samples without processing them.
    pub fn flush(&mut self) {
        let n = self.cons.occupied_len();
        if n > 0 {
            let _ = self.cons.skip(n);
        }
    }

    /// Reads up to `dst.len()` mono `f32` samples from the lock-free capture ring.
    pub fn read_into(&mut self, dst: &mut [f32]) -> usize {
        self.cons.pop_slice(dst)
    }

    /// Drains up to `max_samples` mono `f32` samples into `dst`, returning the count appended.
    pub fn drain_into_vec(&mut self, dst: &mut Vec<f32>, max_samples: usize) -> usize {
        let avail = self.cons.occupied_len().min(max_samples);
        if avail == 0 {
            return 0;
        }
        let old_len = dst.len();
        dst.resize(old_len + avail, 0.0);
        let popped = self.cons.pop_slice(&mut dst[old_len..]);
        dst.truncate(old_len + popped);
        popped
    }
}

impl Drop for VoiceInputOwner {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(InputOwnerCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(feature = "audio-input")]
fn run_cpal_input_thread(
    device_name: Option<&str>,
    cmd_rx: &mpsc::Receiver<InputOwnerCommand>,
    prod: HeapProd<f32>,
    sample_rate_hz: &Arc<AtomicU32>,
    active: &Arc<AtomicBool>,
    dropped_samples: &Arc<AtomicUsize>,
) {
    let prod_slot = Arc::new(Mutex::new(Some(prod)));
    let mut active_stream: Option<cpal::Stream> = None;

    for cmd in cmd_rx {
        match cmd {
            InputOwnerCommand::Activate { reply } => {
                if active_stream.is_some() {
                    let _ = reply.send(Ok(sample_rate_hz.load(Ordering::Acquire)));
                    continue;
                }
                match open_and_play_cpal_input(device_name, &prod_slot, dropped_samples) {
                    Ok((stream, sr)) => {
                        sample_rate_hz.store(sr, Ordering::Release);
                        active.store(true, Ordering::Release);
                        active_stream = Some(stream);
                        let _ = reply.send(Ok(sr));
                    }
                    Err(err) => {
                        let _ = reply.send(Err(err));
                    }
                }
            }
            InputOwnerCommand::Deactivate { reply } => {
                // Dropping `cpal::Stream` shuts down the platform audio input and turns off the
                // macOS microphone LED immediately.
                drop(active_stream.take());
                active.store(false, Ordering::Release);
                let _ = reply.send(());
            }
            InputOwnerCommand::Shutdown => {
                drop(active_stream.take());
                active.store(false, Ordering::Release);
                break;
            }
        }
    }
}

#[cfg(feature = "audio-input")]
#[allow(clippy::too_many_lines)]
fn open_and_play_cpal_input(
    device_name: Option<&str>,
    prod_slot: &Arc<Mutex<Option<HeapProd<f32>>>>,
    dropped_samples: &Arc<AtomicUsize>,
) -> Result<(cpal::Stream, u32)> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{BufferSize, SampleFormat, StreamConfig};

    let host = cpal::default_host();
    let device = if let Some(target_name) = device_name {
        let devices = host.input_devices().map_err(|err| {
            VoiceError::AudioInput(format!("failed to enumerate input devices: {err}"))
        })?;
        let mut found = None;
        for dev in devices {
            if let Ok(desc) = dev.description()
                && desc.name() == target_name
            {
                found = Some(dev);
                break;
            }
        }
        found.ok_or_else(|| {
            VoiceError::AudioInput(format!("input device '{target_name}' not found"))
        })?
    } else {
        host.default_input_device().ok_or_else(|| {
            VoiceError::AudioInput("no default microphone input device".to_owned())
        })?
    };

    let supported = device.default_input_config().map_err(|err| {
        VoiceError::AudioInput(format!("default input config query failed: {err}"))
    })?;
    let sr = supported.sample_rate();
    let channels = supported.channels();
    let channels_usize = usize::from(channels).max(1);
    let sample_format = supported.sample_format();
    let config = StreamConfig {
        channels,
        sample_rate: sr,
        buffer_size: BufferSize::Default,
    };

    let err_fn = |err| {
        tracing::warn!(%err, "cpal voice input stream error");
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let prod_ref = Arc::clone(prod_slot);
            let drop_ref = Arc::clone(dropped_samples);
            device
                .build_input_stream(
                    config,
                    move |data: &[f32], _| {
                        push_interleaved_to_ring(data, channels_usize, &prod_ref, &drop_ref, |s| s);
                    },
                    err_fn,
                    None,
                )
                .map_err(|err| {
                    VoiceError::AudioInput(format!("failed to build f32 input stream: {err}"))
                })?
        }
        SampleFormat::I16 => {
            let prod_ref = Arc::clone(prod_slot);
            let drop_ref = Arc::clone(dropped_samples);
            device
                .build_input_stream(
                    config,
                    move |data: &[i16], _| {
                        push_interleaved_to_ring(data, channels_usize, &prod_ref, &drop_ref, |s| {
                            f32::from(s) / 32_768.0
                        });
                    },
                    err_fn,
                    None,
                )
                .map_err(|err| {
                    VoiceError::AudioInput(format!("failed to build i16 input stream: {err}"))
                })?
        }
        SampleFormat::U16 => {
            let prod_ref = Arc::clone(prod_slot);
            let drop_ref = Arc::clone(dropped_samples);
            device
                .build_input_stream(
                    config,
                    move |data: &[u16], _| {
                        push_interleaved_to_ring(data, channels_usize, &prod_ref, &drop_ref, |s| {
                            (f32::from(s) - 32_768.0) / 32_768.0
                        });
                    },
                    err_fn,
                    None,
                )
                .map_err(|err| {
                    VoiceError::AudioInput(format!("failed to build u16 input stream: {err}"))
                })?
        }
        other => {
            return Err(VoiceError::AudioInput(format!(
                "unsupported microphone sample format: {other:?}"
            )));
        }
    };

    // Explicitly invoke `stream.play()` per cpal 0.18 contract.
    stream
        .play()
        .map_err(|err| VoiceError::AudioInput(format!("failed to start input stream: {err}")))?;

    Ok((stream, sr))
}

#[cfg(feature = "audio-input")]
fn push_interleaved_to_ring<T: Copy>(
    data: &[T],
    channels: usize,
    prod_slot: &Arc<Mutex<Option<HeapProd<f32>>>>,
    dropped_samples: &Arc<AtomicUsize>,
    to_f32: impl Fn(T) -> f32,
) {
    let Ok(mut guard) = prod_slot.try_lock() else {
        return;
    };
    let Some(prod) = guard.as_mut() else {
        return;
    };
    #[allow(clippy::cast_precision_loss)]
    let inv_ch = 1.0 / (channels as f32);
    for frame in data.chunks_exact(channels) {
        let mut sum = 0.0_f32;
        for &s in frame {
            sum += to_f32(s);
        }
        if prod.try_push(sum * inv_ch).is_err() {
            dropped_samples.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_voice_input_owner_lazy_start_and_stop() -> Result<()> {
        let (src, feeder) = MockVoiceAudioSource::new(48_000);
        let mut owner = VoiceInputOwner::from_source(Box::new(src))?;

        // Mic MUST stay closed until activated!
        assert!(!owner.is_active());
        assert!(!feeder.is_running());
        assert_eq!(feeder.start_count(), 0);

        let sr = owner.activate()?;
        assert_eq!(sr, 48_000);
        assert!(owner.is_active());
        assert!(feeder.is_running());
        assert_eq!(feeder.start_count(), 1);

        feeder.push_samples(&[0.25, -0.25, 0.5, -0.5]);
        let mut out = Vec::new();
        for _ in 0..20 {
            let _ = owner.drain_into_vec(&mut out, 64);
            if out.len() >= 4 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(out, vec![0.25, -0.25, 0.5, -0.5]);

        owner.deactivate();
        assert!(!owner.is_active());
        assert!(!feeder.is_running());
        assert_eq!(feeder.stop_count(), 1);
        Ok(())
    }
}
