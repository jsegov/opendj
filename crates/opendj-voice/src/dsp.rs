//! Zero-`unsafe` voice DSP pipeline for `opendj-voice`:
//!
//! - [`BiquadHpf100Hz`]: 2nd-order `100 Hz` Butterworth HPF at arbitrary sample rate.
//! - [`AntiAliasedDownsampler`]: 4th-order Butterworth anti-aliasing LPF (`< 7.2 kHz`) +
//!   cubic-Hermite resampler (`44.1 / 48 kHz -> 16 kHz`) framing exact `20 ms` (`320` samples =
//!   `640 B`) PCM16LE chunks.
//! - [`CubicHermiteUpsampler`]: upsamples Gemini's `24_000 Hz` PCM16LE replies cleanly to
//!   `44.1 / 48 kHz` mono `f32` for [`opendj_audio::AuxMonitorWriter`].
//! - [`BandpassEnergyZcrVad`]: zero-ML `300-3,400 Hz` bandpass RMS + ZCR VAD with `150 ms`
//!   pre-roll buffer and `600 ms` hangover for `HandsFree` (headphones) mode.
//! - [`PreConnectPcmRing`]: `2.0 s` (`100 x 20 ms`) ring buffer preventing clipped initial speech
//!   while `WebSockets` connect or reconnect.
//! - [`VoiceEchoCanceller`]: wraps `#[cfg(feature = "aec")] sonora_aec3` (`16 kHz` mono near-end +
//!   stereo->mono far-end `MasterLoopbackReader` with a `50 ppm` clock-drift guard via adaptive
//!   fractional resampling buffer), cleanly bypassed in `OffHeadphones` mode or when `aec` feature
//!   is disabled.

use std::collections::VecDeque;
use std::f32::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::fmt;

use crate::config::{
    GEMINI_INPUT_SAMPLE_RATE_HZ, GEMINI_OUTPUT_SAMPLE_RATE_HZ, VOICE_FRAME_BYTES_16K,
    VOICE_FRAME_MS, VOICE_FRAME_SAMPLES_16K,
};
use crate::error::{Result, VoiceError};

/// Denormal flush threshold matching `opendj-audio`.
const DENORMAL_FLUSH: f32 = 1.0e-20;

/// 4th-order Butterworth cascade stage Q factors (`1 / (2 * cos(pi/8))`, `1 / (2 * cos(3*pi/8))`).
const BUTTERWORTH_4TH_Q1: f32 = 0.541_196_1;
const BUTTERWORTH_4TH_Q2: f32 = 1.306_563;

/// Anti-aliasing cutoff frequency (`6,800 Hz < 7.2 kHz`) protecting `16 kHz` Nyquist (`8 kHz`).
const ANTI_ALIAS_CUTOFF_HZ: f32 = 6_800.0;

/// Scale factor converting normalized `[-1.0, 1.0]` `f32` samples to WebRTC AEC3 S16 float scale.
#[cfg(feature = "aec")]
const AEC3_SAMPLE_SCALE: f32 = 32_768.0;

/// WebRTC AEC3 processing block size at `16 kHz` (`64` samples = `4 ms`; `5` blocks = `20 ms`).
#[cfg(feature = "aec")]
const AEC3_BLOCK_SIZE: usize = sonora_aec3::common::BLOCK_SIZE;

#[inline]
fn flush_denormal(x: f32) -> f32 {
    if x.abs() < DENORMAL_FLUSH { 0.0 } else { x }
}

/// 4-point Catmull-Rom cubic Hermite interpolation at fractional offset `frac` in `[0.0, 1.0]`.
#[inline]
#[must_use]
pub fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, frac: f32) -> f32 {
    let t2 = frac * frac;
    let t3 = t2 * frac;
    let c3 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c1 = -0.5 * y0 + 0.5 * y2;
    c3 * t3 + c2 * t2 + c1 * frac + y1
}

/// Direct Form II Transposed 2nd-order biquad filter (zero-`unsafe`, denormal-safe).
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn highpass(sample_rate_hz: u32, cutoff_hz: f32, q: f32) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let sr = (sample_rate_hz.max(8_000)) as f32;
        let fc = cutoff_hz.clamp(10.0, sr * 0.45);
        let w0 = TAU * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b0 = f32::midpoint(1.0, cos_w0) * inv_a0;
        let b1 = -(1.0 + cos_w0) * inv_a0;
        let b2 = f32::midpoint(1.0, cos_w0) * inv_a0;
        let a1 = (-2.0 * cos_w0) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn lowpass(sample_rate_hz: u32, cutoff_hz: f32, q: f32) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let sr = (sample_rate_hz.max(8_000)) as f32;
        let fc = cutoff_hz.clamp(10.0, sr * 0.45);
        let w0 = TAU * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b0 = ((1.0 - cos_w0) * 0.5) * inv_a0;
        let b1 = (1.0 - cos_w0) * inv_a0;
        let b2 = ((1.0 - cos_w0) * 0.5) * inv_a0;
        let a1 = (-2.0 * cos_w0) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal(self.b2 * x - self.a2 * y);
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 2nd-order `100 Hz` Butterworth high-pass filter removing desk rumble, plosives, and sub-bass
/// bleed prior to downsampling and AEC3.
#[derive(Debug, Clone, Copy)]
pub struct BiquadHpf100Hz {
    sample_rate_hz: u32,
    biquad: Biquad,
}

impl BiquadHpf100Hz {
    /// Creates a `100 Hz` 2nd-order Butterworth HPF configured for `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> Self {
        Self {
            sample_rate_hz: sample_rate_hz.max(8_000),
            biquad: Biquad::highpass(sample_rate_hz.max(8_000), 100.0, FRAC_1_SQRT_2),
        }
    }

    /// Returns the sample rate in Hz this filter was constructed for.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Processes a single mono sample.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        self.biquad.process(x)
    }

    /// Filters `samples` in place.
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for sample in samples {
            *sample = self.biquad.process(*sample);
        }
    }

    /// Clears internal filter delay registers.
    pub fn reset(&mut self) {
        self.biquad.reset();
    }
}

/// 4th-order Butterworth anti-aliasing LPF (`6.8 kHz < 7.2 kHz`) + cubic-Hermite resampler
/// converting `44.1 / 48 kHz` (or any rate `>= 8 kHz`) mono audio to `16_000 Hz` and framing
/// exact `20 ms` (`320` samples = `640 B`) PCM16LE chunks.
#[derive(Debug, Clone)]
pub struct AntiAliasedDownsampler {
    input_sample_rate_hz: u32,
    enable_lpf: bool,
    lpf_stage1: Biquad,
    lpf_stage2: Biquad,
    step: f64,
    phase: f64,
    history: Vec<f32>,
    pending_16k: VecDeque<f32>,
}

impl AntiAliasedDownsampler {
    /// Creates a new [`AntiAliasedDownsampler`] targeting `16_000 Hz`.
    ///
    /// # Errors
    /// Returns [`VoiceError::Dsp`] if `input_sample_rate_hz < 8_000`.
    pub fn new(input_sample_rate_hz: u32) -> Result<Self> {
        if input_sample_rate_hz < 8_000 {
            return Err(VoiceError::Dsp(format!(
                "unsupported input sample rate {input_sample_rate_hz} Hz (must be >= 8000 Hz)"
            )));
        }
        let enable_lpf = input_sample_rate_hz > GEMINI_INPUT_SAMPLE_RATE_HZ;
        let step = f64::from(input_sample_rate_hz) / f64::from(GEMINI_INPUT_SAMPLE_RATE_HZ);
        Ok(Self {
            input_sample_rate_hz,
            enable_lpf,
            lpf_stage1: Biquad::lowpass(
                input_sample_rate_hz,
                ANTI_ALIAS_CUTOFF_HZ,
                BUTTERWORTH_4TH_Q1,
            ),
            lpf_stage2: Biquad::lowpass(
                input_sample_rate_hz,
                ANTI_ALIAS_CUTOFF_HZ,
                BUTTERWORTH_4TH_Q2,
            ),
            step,
            phase: 1.0,
            history: vec![0.0, 0.0],
            pending_16k: VecDeque::with_capacity(VOICE_FRAME_SAMPLES_16K * 4),
        })
    }

    /// Returns the input sample rate in Hz.
    #[must_use]
    pub const fn input_sample_rate_hz(&self) -> u32 {
        self.input_sample_rate_hz
    }

    /// Resets filter states, resampler phase, and queued output samples.
    pub fn reset(&mut self) {
        self.lpf_stage1.reset();
        self.lpf_stage2.reset();
        self.phase = 1.0;
        self.history.clear();
        self.history.extend_from_slice(&[0.0, 0.0]);
        self.pending_16k.clear();
    }

    /// Filters and resamples `input` mono samples at [`Self::input_sample_rate_hz`], appending
    /// `16_000 Hz` mono `f32` samples into `out_16k`.
    pub fn process_f32(&mut self, input: &[f32], out_16k: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if self.input_sample_rate_hz == GEMINI_INPUT_SAMPLE_RATE_HZ {
            out_16k.extend_from_slice(input);
            return;
        }

        self.history.reserve(input.len());
        if self.enable_lpf {
            for &sample in input {
                let s1 = self.lpf_stage1.process(sample);
                let s2 = self.lpf_stage2.process(s1);
                self.history.push(s2);
            }
        } else {
            self.history.extend_from_slice(input);
        }

        loop {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = self.phase.floor() as usize;
            if idx + 2 >= self.history.len() {
                break;
            }
            #[allow(clippy::cast_possible_truncation)]
            let frac = (self.phase - self.phase.floor()) as f32;
            let sample = catmull_rom(
                self.history[idx - 1],
                self.history[idx],
                self.history[idx + 1],
                self.history[idx + 2],
                frac,
            );
            out_16k.push(sample);
            self.phase += self.step;
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let consumed = (self.phase.floor() as usize).saturating_sub(1);
        if consumed > 0 && consumed <= self.history.len() {
            let _ = self.history.drain(..consumed);
            #[allow(clippy::cast_precision_loss)]
            {
                self.phase -= consumed as f64;
            }
        }
    }

    /// Pushes mono input samples and drains all complete `20 ms` (`320`-sample) `16 kHz` frames.
    pub fn push_and_drain_frames_f32(
        &mut self,
        input: &[f32],
    ) -> Vec<[f32; VOICE_FRAME_SAMPLES_16K]> {
        let mut scratch = Vec::new();
        self.process_f32(input, &mut scratch);
        self.pending_16k.extend(scratch);

        let mut frames = Vec::with_capacity(self.pending_16k.len() / VOICE_FRAME_SAMPLES_16K);
        while self.pending_16k.len() >= VOICE_FRAME_SAMPLES_16K {
            let mut frame = [0.0_f32; VOICE_FRAME_SAMPLES_16K];
            for slot in &mut frame {
                if let Some(s) = self.pending_16k.pop_front() {
                    *slot = s;
                }
            }
            frames.push(frame);
        }
        frames
    }

    /// Pushes mono input samples and drains all complete `20 ms` (`640 B`) PCM16LE frames.
    pub fn push_and_drain_pcm16_frames(
        &mut self,
        input: &[f32],
    ) -> Vec<[u8; VOICE_FRAME_BYTES_16K]> {
        let f32_frames = self.push_and_drain_frames_f32(input);
        let mut out = Vec::with_capacity(f32_frames.len());
        for frame in &f32_frames {
            let mut bytes = [0_u8; VOICE_FRAME_BYTES_16K];
            f32_frame_to_pcm16le(frame, &mut bytes);
            out.push(bytes);
        }
        out
    }
}

/// Converts a normalized `[-1.0, 1.0]` `f32` frame into little-endian signed 16-bit PCM bytes.
pub fn f32_frame_to_pcm16le(samples: &[f32], dst_bytes: &mut [u8]) {
    let count = samples.len().min(dst_bytes.len() / 2);
    for i in 0..count {
        let clamped = samples[i].clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let pcm = (clamped * 32_767.0).round() as i16;
        let le = pcm.to_le_bytes();
        dst_bytes[i * 2] = le[0];
        dst_bytes[i * 2 + 1] = le[1];
    }
}

/// Converts little-endian signed 16-bit PCM bytes into normalized `[-1.0, 1.0]` `f32` samples.
pub fn pcm16le_to_f32(pcm_bytes: &[u8], dst: &mut Vec<f32>) {
    let count = pcm_bytes.len() / 2;
    dst.reserve(count);
    for chunk in pcm_bytes.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes(*chunk);
        dst.push(f32::from(sample) / 32_768.0);
    }
}

/// Streaming Catmull-Rom cubic Hermite upsampler converting Gemini Live's `24_000 Hz` mono
/// replies into `44.1 / 48 / 96 kHz` mono `f32` for [`opendj_audio::AuxMonitorWriter`].
#[derive(Debug, Clone)]
pub struct CubicHermiteUpsampler {
    output_sample_rate_hz: u32,
    step: f64,
    phase: f64,
    history: Vec<f32>,
}

impl CubicHermiteUpsampler {
    /// Creates a new upsampler from `24_000 Hz` to `output_sample_rate_hz`.
    ///
    /// # Errors
    /// Returns [`VoiceError::Dsp`] if `output_sample_rate_hz < 8_000`.
    pub fn new(output_sample_rate_hz: u32) -> Result<Self> {
        if output_sample_rate_hz < 8_000 {
            return Err(VoiceError::Dsp(format!(
                "unsupported output sample rate {output_sample_rate_hz} Hz (must be >= 8000 Hz)"
            )));
        }
        let step = f64::from(GEMINI_OUTPUT_SAMPLE_RATE_HZ) / f64::from(output_sample_rate_hz);
        Ok(Self {
            output_sample_rate_hz,
            step,
            phase: 1.0,
            history: vec![0.0, 0.0],
        })
    }

    /// Returns the target audio engine output sample rate in Hz.
    #[must_use]
    pub const fn output_sample_rate_hz(&self) -> u32 {
        self.output_sample_rate_hz
    }

    /// Resets resampler phase and interpolation history (call after barge-in flush).
    pub fn reset(&mut self) {
        self.phase = 1.0;
        self.history.clear();
        self.history.extend_from_slice(&[0.0, 0.0]);
    }

    /// Upsamples normalized `24_000 Hz` mono `f32` samples and appends them to `out`.
    pub fn process_f32(&mut self, input_24k: &[f32], out: &mut Vec<f32>) {
        if input_24k.is_empty() {
            return;
        }
        if self.output_sample_rate_hz == GEMINI_OUTPUT_SAMPLE_RATE_HZ {
            out.extend_from_slice(input_24k);
            return;
        }

        self.history.extend_from_slice(input_24k);
        loop {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = self.phase.floor() as usize;
            if idx + 2 >= self.history.len() {
                break;
            }
            #[allow(clippy::cast_possible_truncation)]
            let frac = (self.phase - self.phase.floor()) as f32;
            let sample = catmull_rom(
                self.history[idx - 1],
                self.history[idx],
                self.history[idx + 1],
                self.history[idx + 2],
                frac,
            );
            out.push(sample.clamp(-1.0, 1.0));
            self.phase += self.step;
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let consumed = (self.phase.floor() as usize).saturating_sub(1);
        if consumed > 0 && consumed <= self.history.len() {
            let _ = self.history.drain(..consumed);
            #[allow(clippy::cast_precision_loss)]
            {
                self.phase -= consumed as f64;
            }
        }
    }

    /// Decodes `24_000 Hz` PCM16LE bytes and upsamples them to [`Self::output_sample_rate_hz`].
    pub fn process_pcm16le(&mut self, pcm16le_24k: &[u8], out: &mut Vec<f32>) {
        let mut decoded = Vec::with_capacity(pcm16le_24k.len() / 2);
        pcm16le_to_f32(pcm16le_24k, &mut decoded);
        self.process_f32(&decoded, out);
    }
}

/// Output transition event emitted by [`BandpassEnergyZcrVad`] on each `20 ms` frame.
#[derive(Debug, Clone, PartialEq)]
pub enum VadEvent {
    /// No active speech detected.
    Silence,
    /// Speech onset detected; carries buffered pre-roll frames (in chronological order) so the
    /// initial syllable is never clipped.
    SpeechStarted {
        /// Pre-roll frames captured immediately preceding onset.
        preroll_frames: Vec<[f32; VOICE_FRAME_SAMPLES_16K]>,
    },
    /// Speech remains active (including during hangover period).
    SpeechActive,
    /// Hangover expired after continuous silence; turn may emit `activityEnd`.
    SpeechEnded,
}

/// Zero-ML `300-3,400 Hz` speech bandpass RMS + Zero-Crossing Rate (ZCR) Voice Activity Detector
/// with configurable pre-roll (`150 ms` default) and hangover (`600 ms` default) for `HandsFree`
/// headphones mode.
#[derive(Debug, Clone)]
pub struct BandpassEnergyZcrVad {
    bp_hpf: Biquad,
    bp_lpf: Biquad,
    energy_threshold_rms: f32,
    min_zcr: f32,
    max_zcr: f32,
    preroll_capacity_frames: usize,
    hangover_target_frames: usize,
    preroll: VecDeque<[f32; VOICE_FRAME_SAMPLES_16K]>,
    in_speech: bool,
    silent_frames_since_speech: usize,
    noise_floor_rms: f32,
}

impl BandpassEnergyZcrVad {
    /// Creates a new `16 kHz` bandpass RMS + ZCR VAD with `preroll_ms` (`150 ms` default) and
    /// `hangover_ms` (`600 ms` default).
    #[must_use]
    pub fn new(preroll_ms: u32, hangover_ms: u32) -> Self {
        let preroll_frames = usize::try_from(preroll_ms.div_ceil(VOICE_FRAME_MS)).unwrap_or(8);
        let hangover_frames = usize::try_from(hangover_ms.div_ceil(VOICE_FRAME_MS))
            .unwrap_or(30)
            .max(1);
        Self {
            bp_hpf: Biquad::highpass(GEMINI_INPUT_SAMPLE_RATE_HZ, 300.0, FRAC_1_SQRT_2),
            bp_lpf: Biquad::lowpass(GEMINI_INPUT_SAMPLE_RATE_HZ, 3_400.0, FRAC_1_SQRT_2),
            energy_threshold_rms: 0.015, // ~ -36.5 dBFS speech floor
            min_zcr: 0.015,
            max_zcr: 0.45,
            preroll_capacity_frames: preroll_frames,
            hangover_target_frames: hangover_frames,
            preroll: VecDeque::with_capacity(preroll_frames + 1),
            in_speech: false,
            silent_frames_since_speech: 0,
            noise_floor_rms: 0.002,
        }
    }

    /// Configures a custom minimum RMS threshold (e.g., for louder/quieter studio rooms).
    #[must_use]
    pub fn with_energy_threshold(mut self, rms_threshold: f32) -> Self {
        self.energy_threshold_rms = rms_threshold.clamp(0.001, 0.5);
        self
    }

    /// Returns the configured pre-roll frame capacity (`ceil(preroll_ms / 20)`).
    #[must_use]
    pub const fn preroll_capacity_frames(&self) -> usize {
        self.preroll_capacity_frames
    }

    /// Returns the configured hangover duration in `20 ms` frames (`ceil(hangover_ms / 20)`).
    #[must_use]
    pub const fn hangover_target_frames(&self) -> usize {
        self.hangover_target_frames
    }

    /// Returns `true` if speech is currently active (including during hangover).
    #[must_use]
    pub const fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// Resets all filter, pre-roll, and hangover state.
    pub fn reset(&mut self) {
        self.bp_hpf.reset();
        self.bp_lpf.reset();
        self.preroll.clear();
        self.in_speech = false;
        self.silent_frames_since_speech = 0;
        self.noise_floor_rms = 0.002;
    }

    /// Evaluates one `20 ms` (`320`-sample) `16 kHz` frame without mutating the input audio.
    pub fn process_frame(&mut self, frame: &[f32; VOICE_FRAME_SAMPLES_16K]) -> VadEvent {
        let mut energy_sum = 0.0_f32;
        let mut zero_crossings = 0_usize;
        let mut prev_filtered = 0.0_f32;

        for (i, &sample) in frame.iter().enumerate() {
            let hp = self.bp_hpf.process(sample);
            let bp = self.bp_lpf.process(hp);
            energy_sum += bp * bp;
            if i > 0 && ((prev_filtered >= 0.0) != (bp >= 0.0)) {
                zero_crossings += 1;
            }
            prev_filtered = bp;
        }

        #[allow(clippy::cast_precision_loss)]
        let rms = (energy_sum / (VOICE_FRAME_SAMPLES_16K as f32)).sqrt();
        #[allow(clippy::cast_precision_loss)]
        let zcr = (zero_crossings as f32) / ((VOICE_FRAME_SAMPLES_16K - 1) as f32);

        let dynamic_thresh = self.energy_threshold_rms.max(self.noise_floor_rms * 2.5);
        let is_voiced = rms >= dynamic_thresh && zcr >= self.min_zcr && zcr <= self.max_zcr;

        if !self.in_speech {
            if is_voiced {
                self.in_speech = true;
                self.silent_frames_since_speech = 0;
                let preroll_frames: Vec<[f32; VOICE_FRAME_SAMPLES_16K]> =
                    self.preroll.drain(..).collect();
                return VadEvent::SpeechStarted { preroll_frames };
            }
            // Gently track ambient room noise floor during silence.
            self.noise_floor_rms = (self.noise_floor_rms * 0.96 + rms * 0.04).clamp(0.0005, 0.03);
            if self.preroll_capacity_frames > 0 {
                if self.preroll.len() >= self.preroll_capacity_frames {
                    let _ = self.preroll.pop_front();
                }
                self.preroll.push_back(*frame);
            }
            return VadEvent::Silence;
        }

        if is_voiced {
            self.silent_frames_since_speech = 0;
            VadEvent::SpeechActive
        } else {
            self.silent_frames_since_speech += 1;
            if self.silent_frames_since_speech >= self.hangover_target_frames {
                self.in_speech = false;
                self.silent_frames_since_speech = 0;
                self.preroll.clear();
                VadEvent::SpeechEnded
            } else {
                VadEvent::SpeechActive
            }
        }
    }
}

/// Bounded FIFO ring buffer storing `20 ms` (`640 B`) PCM16LE frames captured after PTT-down
/// while the Gemini Live WebSocket is connecting or reconnecting (`2.0 s` = `100` frames default).
#[derive(Debug, Clone)]
pub struct PreConnectPcmRing {
    capacity_frames: usize,
    frames: VecDeque<[u8; VOICE_FRAME_BYTES_16K]>,
    dropped_frames: u64,
}

impl PreConnectPcmRing {
    /// Creates a new [`PreConnectPcmRing`] holding at most `capacity_frames` `20 ms` frames.
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        let cap = capacity_frames.max(1);
        Self {
            capacity_frames: cap,
            frames: VecDeque::with_capacity(cap),
            dropped_frames: 0,
        }
    }

    /// Creates a ring sized for `seconds` of `20 ms` frames (`2 s` = `100` frames).
    #[must_use]
    pub fn for_seconds(seconds: u64) -> Self {
        let cap = usize::try_from(seconds.max(1).saturating_mul(50)).unwrap_or(100);
        Self::new(cap)
    }

    /// Pushes one `640 B` PCM16LE frame, evicting the oldest frame if at capacity.
    pub fn push(&mut self, frame: [u8; VOICE_FRAME_BYTES_16K]) {
        if self.frames.len() >= self.capacity_frames {
            let _ = self.frames.pop_front();
            self.dropped_frames = self.dropped_frames.saturating_add(1);
        }
        self.frames.push_back(frame);
    }

    /// Drains all buffered frames in chronological FIFO order.
    pub fn drain_all(&mut self) -> Vec<[u8; VOICE_FRAME_BYTES_16K]> {
        self.frames.drain(..).collect()
    }

    /// Clears all buffered frames without returning them.
    pub fn clear(&mut self) {
        self.frames.clear();
    }

    /// Returns the number of currently buffered `20 ms` frames.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` if no frames are buffered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Returns maximum capacity in `20 ms` frames.
    #[must_use]
    pub const fn capacity_frames(&self) -> usize {
        self.capacity_frames
    }

    /// Returns cumulative frames overwritten due to capacity overflow.
    #[must_use]
    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }
}

/// Adaptive fractional clock-drift guard for the far-end loopback reference stream.
///
/// Tracks the occupancy of the `16 kHz` far-end loopback FIFO relative to a nominal `10 ms`
/// cushion and softly servos the resampling step within `±250 ppm` (cleanly absorbing `±50 ppm`
/// crystal drift between `CoreAudio` output and USB/built-in mic input clocks without jarring frame
/// drops or underruns that would shock AEC3's adaptive filter).
#[derive(Debug, Clone)]
struct FarEndDriftGuard {
    fifo: VecDeque<f32>,
    phase: f64,
    rate_ratio: f64,
    nominal_cushion_samples: usize,
    integral_err: f64,
}

impl FarEndDriftGuard {
    const MAX_PPM: f64 = 250.0e-6;
    const NOMINAL_CUSHION: usize = 160; // 10 ms @ 16 kHz
    const MAX_FIFO_SAMPLES: usize = 3_200; // 200 ms safety cap

    fn new() -> Self {
        Self {
            fifo: VecDeque::with_capacity(Self::MAX_FIFO_SAMPLES),
            phase: 0.0,
            rate_ratio: 1.0,
            nominal_cushion_samples: Self::NOMINAL_CUSHION,
            integral_err: 0.0,
        }
    }

    fn reset(&mut self) {
        self.fifo.clear();
        self.phase = 0.0;
        self.rate_ratio = 1.0;
        self.integral_err = 0.0;
    }

    fn push_16k(&mut self, samples: &[f32]) {
        self.fifo.extend(samples);
        if self.fifo.len() > Self::MAX_FIFO_SAMPLES {
            let excess = self.fifo.len() - Self::MAX_FIFO_SAMPLES;
            let _ = self.fifo.drain(..excess);
            self.phase = 0.0;
        }
    }

    fn available_samples(&self) -> usize {
        self.fifo.len()
    }

    fn current_drift_ppm(&self) -> f64 {
        (self.rate_ratio - 1.0) * 1.0e6
    }

    /// Extracts `out.len()` (`320`) smoothly drift-compensated `16 kHz` reference samples.
    fn pull_frame(&mut self, out: &mut [f32; VOICE_FRAME_SAMPLES_16K]) -> bool {
        if self.fifo.len() < VOICE_FRAME_SAMPLES_16K + 2 {
            out.fill(0.0);
            return false;
        }

        // Smooth PI servo over FIFO occupancy relative to nominal cushion (tracks ±50..250 ppm
        // crystal mismatch smoothly without frame slips that would shock AEC3's adaptive filter).
        #[allow(clippy::cast_precision_loss)]
        let remaining_after =
            (self.fifo.len() as f64) - self.phase - (VOICE_FRAME_SAMPLES_16K as f64);
        #[allow(clippy::cast_precision_loss)]
        let target = self.nominal_cushion_samples as f64;
        let err_samples = remaining_after - target;

        let kp = 1.2e-5;
        let ki = 1.5e-6;
        self.integral_err = (self.integral_err + err_samples).clamp(-200.0, 200.0);
        let delta =
            (kp * err_samples + ki * self.integral_err).clamp(-Self::MAX_PPM, Self::MAX_PPM);
        self.rate_ratio = 1.0 + delta;

        for slot in out.iter_mut() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = self.phase.floor() as usize;
            if idx + 1 >= self.fifo.len() {
                *slot = self.fifo.back().copied().unwrap_or(0.0);
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            let frac = (self.phase - self.phase.floor()) as f32;
            let s0 = self.fifo[idx];
            let s1 = self.fifo[idx + 1];
            *slot = s0 + (s1 - s0) * frac;
            self.phase += self.rate_ratio;
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let consumed = self.phase.floor() as usize;
        let to_drop = consumed.min(self.fifo.len());
        if to_drop > 0 {
            let _ = self.fifo.drain(..to_drop);
            #[allow(clippy::cast_precision_loss)]
            {
                self.phase -= to_drop as f64;
            }
        }
        true
    }
}

/// Acoustic Echo Canceller wrapping `sonora-aec3` (`#[cfg(feature = "aec")]`) with a `50 ppm`
/// far-end clock-drift guard and clean headphones/no-AEC bypass.
pub struct VoiceEchoCanceller {
    #[cfg(feature = "aec")]
    processor: sonora_aec3::block_processor::BlockProcessor,
    #[cfg(feature = "aec")]
    render_block: sonora_aec3::block::Block,
    #[cfg(feature = "aec")]
    capture_block: sonora_aec3::block::Block,
    far_end_downsampler: Option<AntiAliasedDownsampler>,
    drift_guard: FarEndDriftGuard,
    bypassed: bool,
}

impl fmt::Debug for VoiceEchoCanceller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoiceEchoCanceller")
            .field("aec_compiled", &cfg!(feature = "aec"))
            .field("bypassed", &self.bypassed)
            .field(
                "far_end_buffered_16k",
                &self.drift_guard.available_samples(),
            )
            .field("drift_ppm_estimate", &self.drift_guard.current_drift_ppm())
            .finish_non_exhaustive()
    }
}

impl VoiceEchoCanceller {
    /// Creates a new `16 kHz` mono [`VoiceEchoCanceller`].
    ///
    /// Pass `far_end_sample_rate_hz` matching `MasterLoopbackReader::sample_rate_hz()` (e.g.,
    /// `44_100` or `48_000`, or `16_000` when feeding `16 kHz` reference directly).
    ///
    /// # Errors
    /// Returns [`VoiceError::Dsp`] if `far_end_sample_rate_hz < 8_000`.
    pub fn new(far_end_sample_rate_hz: u32, bypassed: bool) -> Result<Self> {
        let far_end_downsampler = if far_end_sample_rate_hz == GEMINI_INPUT_SAMPLE_RATE_HZ {
            None
        } else {
            Some(AntiAliasedDownsampler::new(far_end_sample_rate_hz)?)
        };

        #[cfg(feature = "aec")]
        let (processor, render_block, capture_block) = {
            let mut config = sonora_aec3::config::EchoCanceller3Config::default();
            let _ = config.validate();
            let mut bp = sonora_aec3::block_processor::BlockProcessor::new(
                &config,
                GEMINI_INPUT_SAMPLE_RATE_HZ as usize,
                1,
                1,
            );
            bp.set_capture_output_usage(true);
            let render_blk = sonora_aec3::block::Block::new(1, 1);
            let capture_blk = sonora_aec3::block::Block::new(1, 1);
            (bp, render_blk, capture_blk)
        };

        Ok(Self {
            #[cfg(feature = "aec")]
            processor,
            #[cfg(feature = "aec")]
            render_block,
            #[cfg(feature = "aec")]
            capture_block,
            far_end_downsampler,
            drift_guard: FarEndDriftGuard::new(),
            bypassed,
        })
    }

    /// Enables or disables bypass mode (set `true` in `PttDuckPolicy::OffHeadphones`).
    pub fn set_bypassed(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }

    /// Returns `true` when echo cancellation is bypassed (or compiled without `aec`).
    #[must_use]
    pub const fn is_bypassed(&self) -> bool {
        self.bypassed || !cfg!(feature = "aec")
    }

    /// Returns current adaptive far-end clock-drift correction in parts-per-million (`ppm`).
    #[must_use]
    pub fn drift_ppm_estimate(&self) -> f64 {
        self.drift_guard.current_drift_ppm()
    }

    /// Returns AEC3's internally estimated acoustic delay in milliseconds (`0` if `aec` disabled).
    #[must_use]
    pub fn estimated_delay_ms(&self) -> i32 {
        #[cfg(feature = "aec")]
        {
            self.processor.get_metrics().delay_ms
        }
        #[cfg(not(feature = "aec"))]
        {
            0
        }
    }

    /// Returns AEC3's internally reported ERLE metric in dB (`0.0` if `aec` disabled).
    #[must_use]
    pub fn reported_erle_db(&self) -> f64 {
        #[cfg(feature = "aec")]
        {
            self.processor.get_metrics().echo_return_loss_enhancement
        }
        #[cfg(not(feature = "aec"))]
        {
            0.0
        }
    }

    /// Feeds interleaved stereo master loopback frames (from `MasterLoopbackReader`) into the
    /// far-end reference pipeline (stereo -> mono downmix -> `16 kHz` anti-aliased downsampler ->
    /// clock-drift guard FIFO).
    pub fn push_far_end_stereo_interleaved(&mut self, interleaved_stereo: &[f32]) {
        if interleaved_stereo.len() < 2 {
            return;
        }
        let mut mono = Vec::with_capacity(interleaved_stereo.len() / 2);
        for pair in interleaved_stereo.as_chunks::<2>().0 {
            mono.push(f32::midpoint(pair[0], pair[1]));
        }
        self.push_far_end_mono(&mono);
    }

    /// Feeds mono far-end reference samples at the configured `far_end_sample_rate_hz`.
    pub fn push_far_end_mono(&mut self, mono_samples: &[f32]) {
        if mono_samples.is_empty() {
            return;
        }
        if let Some(ds) = &mut self.far_end_downsampler {
            let mut down = Vec::with_capacity(mono_samples.len() / 2 + 8);
            ds.process_f32(mono_samples, &mut down);
            self.drift_guard.push_16k(&down);
        } else {
            self.drift_guard.push_16k(mono_samples);
        }
    }

    /// Feeds pre-downsampled `16_000 Hz` mono far-end reference samples directly into the
    /// clock-drift guard FIFO.
    pub fn push_far_end_16k(&mut self, samples_16k: &[f32]) {
        self.drift_guard.push_16k(samples_16k);
    }

    /// Clears queued far-end loopback audio and resets the clock-drift servo.
    pub fn reset_far_end(&mut self) {
        if let Some(ds) = &mut self.far_end_downsampler {
            ds.reset();
        }
        self.drift_guard.reset();
    }

    /// Processes a single `20 ms` (`320`-sample) `16 kHz` near-end frame in place using the
    /// clock-drift-guarded far-end loopback FIFO.
    pub fn process_frame_from_fifo(&mut self, near_end_320: &mut [f32; VOICE_FRAME_SAMPLES_16K]) {
        let mut far_frame = [0.0_f32; VOICE_FRAME_SAMPLES_16K];
        let has_far = self.drift_guard.pull_frame(&mut far_frame);
        if self.bypassed || !has_far {
            return;
        }
        self.process_pair_16k(&far_frame, near_end_320);
    }

    /// Processes a matched pair of `20 ms` (`320`-sample) `16 kHz` far-end render and near-end
    /// mic capture frames in place through `sonora-aec3` (`5 x 64`-sample blocks).
    pub fn process_pair_16k(
        &mut self,
        far_end_320: &[f32; VOICE_FRAME_SAMPLES_16K],
        near_end_320: &mut [f32; VOICE_FRAME_SAMPLES_16K],
    ) {
        if self.bypassed {
            return;
        }

        #[cfg(feature = "aec")]
        {
            for block_idx in 0..(VOICE_FRAME_SAMPLES_16K / AEC3_BLOCK_SIZE) {
                let offset = block_idx * AEC3_BLOCK_SIZE;
                let render_view = self.render_block.view_mut(0, 0);
                for i in 0..AEC3_BLOCK_SIZE {
                    render_view[i] = far_end_320[offset + i] * AEC3_SAMPLE_SCALE;
                }
                self.processor.buffer_render(&self.render_block);

                let capture_view = self.capture_block.view_mut(0, 0);
                for i in 0..AEC3_BLOCK_SIZE {
                    capture_view[i] = near_end_320[offset + i] * AEC3_SAMPLE_SCALE;
                }
                self.processor
                    .process_capture(false, false, None, &mut self.capture_block);
                self.processor.update_echo_leakage_status(false);

                let cleaned = self.capture_block.view(0, 0);
                for i in 0..AEC3_BLOCK_SIZE {
                    near_end_320[offset + i] = (cleaned[i] / AEC3_SAMPLE_SCALE).clamp(-1.0, 1.0);
                }
            }
        }

        #[cfg(not(feature = "aec"))]
        {
            let _ = (far_end_320, near_end_320);
        }
    }
}

/// Computes Echo Return Loss Enhancement (ERLE) in decibels (`10 * log10(P_before / P_after)`).
#[must_use]
pub fn compute_erle_db(near_end_before: &[f32], near_end_after: &[f32]) -> f32 {
    let n = near_end_before.len().min(near_end_after.len());
    if n == 0 {
        return 0.0;
    }
    let p_before: f64 = near_end_before[..n]
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    let p_after: f64 = near_end_after[..n]
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    if p_before <= 1e-18 {
        return 0.0;
    }
    let ratio = p_before / p_after.max(1e-18);
    #[allow(clippy::cast_possible_truncation)]
    let db = (10.0 * ratio.log10()) as f32;
    db
}

/// Computes root-mean-square amplitude of a slice.
#[must_use]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let rms = (sum_sq / (samples.len() as f64)).sqrt() as f32;
    rms
}

/// Generates a deterministic sine wave helper for DSP verification.
#[must_use]
pub fn sine_wave(
    sample_rate_hz: u32,
    freq_hz: f32,
    amplitude: f32,
    num_samples: usize,
) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let sr = sample_rate_hz as f32;
    let mut out = Vec::with_capacity(num_samples);
    for i in 0..num_samples {
        #[allow(clippy::cast_precision_loss)]
        let phase = 2.0 * PI * freq_hz * (i as f32) / sr;
        out.push(phase.sin() * amplitude);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpf_100hz_attenuates_30hz_and_passes_1khz() {
        let sr = 48_000_u32;
        let mut hpf = BiquadHpf100Hz::new(sr);
        let mut low = sine_wave(sr, 30.0, 0.5, 4_800);
        hpf.process_in_place(&mut low);
        let low_rms = compute_rms(&low[2_400..]);
        let expected_in_rms = 0.5 * FRAC_1_SQRT_2;
        assert!(
            low_rms < expected_in_rms * 0.12,
            "expected >= 18 dB attenuation at 30 Hz, got rms={low_rms} vs in={expected_in_rms}"
        );

        hpf.reset();
        let mut mid = sine_wave(sr, 1_000.0, 0.5, 4_800);
        hpf.process_in_place(&mut mid);
        let mid_rms = compute_rms(&mid[2_400..]);
        assert!(
            (mid_rms - expected_in_rms).abs() < 0.02,
            "expected unity pass at 1 kHz, got rms={mid_rms} vs {expected_in_rms}"
        );
    }

    #[test]
    fn anti_aliased_downsampler_48k_and_44k1_frame_exact_640_bytes() {
        for sr in [44_100_u32, 48_000_u32] {
            let mut ds = AntiAliasedDownsampler::new(sr).ok();
            assert!(ds.is_some());
            if let Some(ref mut ds) = ds {
                // 200 ms of 1 kHz tone -> ~10 frames of 20 ms each.
                let samples = sine_wave(sr, 1_000.0, 0.5, (sr as usize) / 5);
                let frames = ds.push_and_drain_pcm16_frames(&samples);
                assert!(
                    frames.len() >= 9 && frames.len() <= 10,
                    "sr={sr} produced {} frames",
                    frames.len()
                );
                for f in &frames {
                    assert_eq!(f.len(), VOICE_FRAME_BYTES_16K);
                }

                // Verify high-frequency alias tone (12 kHz) is heavily suppressed by 4th-order LPF.
                ds.reset();
                let alias_tone = sine_wave(sr, 12_000.0, 0.5, (sr as usize) / 2);
                let mut out_16k = Vec::new();
                ds.process_f32(&alias_tone, &mut out_16k);
                let tail_rms = compute_rms(&out_16k[out_16k.len() / 2..]);
                assert!(
                    tail_rms < 0.03,
                    "expected strong anti-aliasing at 12 kHz for sr={sr}, got tail_rms={tail_rms}"
                );
            }
        }
    }

    #[test]
    fn cubic_hermite_upsampler_24k_to_48k_and_44k1_preserves_tone() {
        let in_24k = sine_wave(GEMINI_OUTPUT_SAMPLE_RATE_HZ, 1_000.0, 0.5, 4_800);
        let mut pcm_bytes = vec![0_u8; in_24k.len() * 2];
        f32_frame_to_pcm16le(&in_24k, &mut pcm_bytes);

        for out_sr in [44_100_u32, 48_000_u32] {
            let mut up = CubicHermiteUpsampler::new(out_sr).ok();
            assert!(up.is_some());
            if let Some(ref mut up) = up {
                let mut out = Vec::new();
                up.process_pcm16le(&pcm_bytes, &mut out);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let expected_len = ((out_sr as usize) / 5).saturating_sub(8);
                assert!(
                    out.len() >= expected_len,
                    "out_sr={out_sr}: got {} samples, expected >= {expected_len}",
                    out.len()
                );
                let rms = compute_rms(&out[out.len() / 4..]);
                let expected_rms = 0.5 * FRAC_1_SQRT_2;
                assert!(
                    (rms - expected_rms).abs() < 0.03,
                    "out_sr={out_sr}: rms={rms} expected~{expected_rms}"
                );
            }
        }
    }

    #[test]
    fn preconnect_pcm_ring_preserves_order_and_evicts_oldest() {
        let mut ring = PreConnectPcmRing::new(3);
        for i in 0_u8..5 {
            let mut frame = [0_u8; VOICE_FRAME_BYTES_16K];
            frame[0] = i;
            ring.push(frame);
        }
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.dropped_frames(), 2);
        let drained = ring.drain_all();
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0][0], 2);
        assert_eq!(drained[1][0], 3);
        assert_eq!(drained[2][0], 4);
        assert!(ring.is_empty());
    }

    #[test]
    fn vad_emits_preroll_and_honors_600ms_hangover() {
        let mut vad = BandpassEnergyZcrVad::new(150, 600);
        assert_eq!(vad.preroll_capacity_frames(), 8);
        assert_eq!(vad.hangover_target_frames(), 30);

        let silent = [0.0_f32; VOICE_FRAME_SAMPLES_16K];
        // Feed 10 silent frames to populate the 8-frame (150ms) pre-roll buffer.
        for _ in 0..10 {
            assert_eq!(vad.process_frame(&silent), VadEvent::Silence);
        }

        // Feed speech-like 800 Hz tone -> SpeechStarted with 8 pre-roll frames.
        let speech_vec = sine_wave(16_000, 800.0, 0.2, VOICE_FRAME_SAMPLES_16K);
        let mut speech = [0.0_f32; VOICE_FRAME_SAMPLES_16K];
        speech.copy_from_slice(&speech_vec);

        let onset = vad.process_frame(&speech);
        assert!(
            matches!(onset, VadEvent::SpeechStarted { ref preroll_frames } if preroll_frames.len() == 8),
            "expected SpeechStarted with 8 pre-roll frames, got {onset:?}"
        );

        // 29 silent frames must remain SpeechActive; 30th (600 ms) must emit SpeechEnded.
        for _ in 0..29 {
            assert_eq!(vad.process_frame(&silent), VadEvent::SpeechActive);
        }
        assert_eq!(vad.process_frame(&silent), VadEvent::SpeechEnded);
        assert!(!vad.is_in_speech());
    }
}
