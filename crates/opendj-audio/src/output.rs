//! Platform real-time audio output via `cpal` (`CoreAudio` on macOS, portable backends elsewhere).
//!
//! Feature-gated behind `audio-output` so headless Linux CI without ALSA headers can build and
//! test `opendj-audio --no-default-features` cleanly while macOS compiles and links `CoreAudio`.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, Device, OutputCallbackInfo, SampleFormat, Stream, StreamConfig};

use crate::engine::{AudioEngineHandle, AudioRenderer, EngineConfig, create_engine};
use crate::error::{AudioError, Result};

/// Metadata describing an available host audio output device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputDeviceInfo {
    /// Human-readable device name reported by the platform audio host.
    pub name: String,
    /// Default output sample rate in Hz.
    pub default_sample_rate_hz: u32,
    /// Default output channel count.
    pub channels: u16,
    /// Whether this device is the system default output device.
    pub is_default: bool,
}

/// Configuration for opening a host [`AudioOutputStream`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AudioOutputConfig {
    /// Optional target output device name (`None` selects the host default output device).
    pub device_name: Option<String>,
    /// Optional requested buffer size in frames (`None` uses the platform default low-latency size).
    pub buffer_frames: Option<u32>,
}

/// Enumerates all available host audio output devices.
///
/// # Errors
/// Returns [`AudioError::OutputStream`] if the platform audio host fails to enumerate devices.
pub fn list_output_devices() -> Result<Vec<OutputDeviceInfo>> {
    let host = cpal::default_host();
    let default_name = host
        .default_output_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_owned()));

    let devices = host
        .output_devices()
        .map_err(|err| AudioError::OutputStream(format!("failed to list output devices: {err}")))?;

    let mut out = Vec::new();
    for device in devices {
        let name = device.description().map_or_else(
            |_| "Unknown Output Device".to_owned(),
            |d| d.name().to_owned(),
        );
        if let Ok(cfg) = device.default_output_config() {
            let is_default = default_name.as_deref() == Some(name.as_str());
            out.push(OutputDeviceInfo {
                name,
                default_sample_rate_hz: cfg.sample_rate(),
                channels: cfg.channels(),
                is_default,
            });
        }
    }
    Ok(out)
}

/// Active `cpal` real-time audio output stream driving an [`AudioRenderer`].
pub struct AudioOutputStream {
    stream: Stream,
    device_name: String,
    sample_rate_hz: u32,
    channels: u16,
    callback_errors: Arc<AtomicU64>,
}

impl fmt::Debug for AudioOutputStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioOutputStream")
            .field("device_name", &self.device_name)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("channels", &self.channels)
            .field(
                "callback_errors",
                &self.callback_errors.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl AudioOutputStream {
    /// Opens the requested (or default) host audio output device, matches [`EngineConfig`] to the
    /// device's native sample rate, starts playback, and returns `(AudioEngineHandle, Self)`.
    ///
    /// # Errors
    /// Returns [`AudioError::NoOutputDevice`] or [`AudioError::OutputStream`] on host failure.
    pub fn start_engine(
        mut engine_config: EngineConfig,
        output_config: &AudioOutputConfig,
    ) -> Result<(AudioEngineHandle, Self)> {
        let (device, device_name) = select_output_device(output_config.device_name.as_deref())?;
        let supported = device.default_output_config().map_err(|err| {
            AudioError::OutputStream(format!("default output config query failed: {err}"))
        })?;

        let sample_rate_hz = supported.sample_rate();
        let channels = supported.channels();
        let sample_format = supported.sample_format();
        let stream_config = StreamConfig {
            channels,
            sample_rate: sample_rate_hz,
            buffer_size: output_config
                .buffer_frames
                .map_or(BufferSize::Default, BufferSize::Fixed),
        };

        engine_config.output_sample_rate_hz = sample_rate_hz;
        let (handle, renderer) = create_engine(engine_config)?;
        let output =
            Self::build_and_start(&device, device_name, stream_config, sample_format, renderer)?;
        Ok((handle, output))
    }

    /// Attaches a pre-constructed [`AudioRenderer`] to the host audio output device and starts
    /// playback.
    ///
    /// # Errors
    /// Returns [`AudioError::NoOutputDevice`] or [`AudioError::OutputStream`] on host failure.
    pub fn start_with_renderer(
        renderer: AudioRenderer,
        output_config: &AudioOutputConfig,
    ) -> Result<Self> {
        let (device, device_name) = select_output_device(output_config.device_name.as_deref())?;
        let supported = device.default_output_config().map_err(|err| {
            AudioError::OutputStream(format!("default output config query failed: {err}"))
        })?;

        let stream_config = StreamConfig {
            channels: supported.channels(),
            sample_rate: renderer.output_sample_rate_hz(),
            buffer_size: output_config
                .buffer_frames
                .map_or(BufferSize::Default, BufferSize::Fixed),
        };
        Self::build_and_start(
            &device,
            device_name,
            stream_config,
            supported.sample_format(),
            renderer,
        )
    }

    fn build_and_start(
        device: &Device,
        device_name: String,
        stream_config: StreamConfig,
        sample_format: SampleFormat,
        mut renderer: AudioRenderer,
    ) -> Result<Self> {
        let channels = stream_config.channels;
        let channels_usize = usize::from(channels).max(1);
        let sample_rate_hz = stream_config.sample_rate;
        let callback_errors = Arc::new(AtomicU64::new(0));
        let err_counter = Arc::clone(&callback_errors);

        let err_fn = move |err| {
            err_counter.fetch_add(1, Ordering::Relaxed);
            tracing::error!(%err, "audio output stream error");
        };

        let stream = match sample_format {
            SampleFormat::F32 => device
                .build_output_stream(
                    stream_config,
                    move |data: &mut [f32], info: &OutputCallbackInfo| {
                        let ts_ns = callback_timestamp_ns(info);
                        renderer.render_block_channels(data, channels_usize, ts_ns);
                    },
                    err_fn,
                    None,
                )
                .map_err(|err| {
                    AudioError::OutputStream(format!("failed to build f32 output stream: {err}"))
                })?,
            SampleFormat::I16 => build_converted_stream(
                device,
                stream_config,
                renderer,
                channels_usize,
                err_fn,
                f32_to_i16,
            )?,
            SampleFormat::U16 => build_converted_stream(
                device,
                stream_config,
                renderer,
                channels_usize,
                err_fn,
                f32_to_u16,
            )?,
            other => {
                return Err(AudioError::OutputStream(format!(
                    "unsupported host sample format: {other:?}"
                )));
            }
        };

        stream
            .play()
            .map_err(|err| AudioError::OutputStream(format!("failed to start stream: {err}")))?;

        Ok(Self {
            stream,
            device_name,
            sample_rate_hz,
            channels,
            callback_errors,
        })
    }

    /// Returns the name of the active audio output device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Returns the active stream sample rate in Hz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Returns the active stream channel count.
    #[must_use]
    pub const fn channels(&self) -> u16 {
        self.channels
    }

    /// Returns the number of host audio stream callback errors observed since start.
    #[must_use]
    pub fn callback_error_count(&self) -> u64 {
        self.callback_errors.load(Ordering::Relaxed)
    }

    /// Pauses the underlying platform audio output stream.
    ///
    /// # Errors
    /// Returns [`AudioError::OutputStream`] if pausing fails.
    pub fn pause(&self) -> Result<()> {
        self.stream
            .pause()
            .map_err(|err| AudioError::OutputStream(format!("failed to pause stream: {err}")))
    }

    /// Resumes the underlying platform audio output stream.
    ///
    /// # Errors
    /// Returns [`AudioError::OutputStream`] if resuming fails.
    pub fn play(&self) -> Result<()> {
        self.stream
            .play()
            .map_err(|err| AudioError::OutputStream(format!("failed to resume stream: {err}")))
    }
}

fn select_output_device(preferred_name: Option<&str>) -> Result<(Device, String)> {
    let host = cpal::default_host();
    if let Some(target_name) = preferred_name {
        let devices = host.output_devices().map_err(|err| {
            AudioError::OutputStream(format!("failed to enumerate output devices: {err}"))
        })?;
        for device in devices {
            if let Ok(desc) = device.description()
                && desc.name() == target_name
            {
                return Ok((device, target_name.to_owned()));
            }
        }
        return Err(AudioError::OutputStream(format!(
            "output device '{target_name}' not found"
        )));
    }

    let device = host
        .default_output_device()
        .ok_or(AudioError::NoOutputDevice)?;
    let name = device
        .description()
        .map_or_else(|_| "Default Output".to_owned(), |d| d.name().to_owned());
    Ok((device, name))
}

#[inline]
fn callback_timestamp_ns(info: &OutputCallbackInfo) -> u64 {
    u64::try_from(info.timestamp().playback.as_nanos()).unwrap_or(u64::MAX)
}

#[inline]
fn render_chunked_converted<S, F>(
    renderer: &mut AudioRenderer,
    scratch: &mut [f32],
    out: &mut [S],
    channels: usize,
    ts_ns: u64,
    convert: F,
) where
    F: Fn(f32) -> S,
{
    let step = (scratch.len() / channels).max(1) * channels;
    let mut offset = 0_usize;
    while offset < out.len() {
        let count = (out.len() - offset).min(step);
        let sub = &mut scratch[..count];
        renderer.render_block_channels(sub, channels, ts_ns);
        for (dst, &src) in out[offset..offset + count].iter_mut().zip(sub.iter()) {
            *dst = convert(src);
        }
        offset += count;
    }
}

#[inline]
fn f32_to_i16(sample: f32) -> i16 {
    let clamped = sample.clamp(-1.0, 1.0);
    #[allow(clippy::cast_possible_truncation)]
    {
        (clamped * f32::from(i16::MAX)).round() as i16
    }
}

#[inline]
fn f32_to_u16(sample: f32) -> u16 {
    let normalized = f32::midpoint(sample.clamp(-1.0, 1.0), 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (normalized * f32::from(u16::MAX)).round() as u16
    }
}

fn build_converted_stream<S, E, F>(
    device: &Device,
    stream_config: StreamConfig,
    mut renderer: AudioRenderer,
    channels: usize,
    err_fn: E,
    convert: F,
) -> Result<Stream>
where
    S: cpal::SizedSample,
    E: FnMut(cpal::Error) + Send + 'static,
    F: Fn(f32) -> S + Send + 'static,
{
    let scratch_samples = renderer.max_block_frames().saturating_mul(channels);
    let mut scratch = vec![0.0_f32; scratch_samples.max(channels)];
    device
        .build_output_stream(
            stream_config,
            move |data: &mut [S], info: &OutputCallbackInfo| {
                let ts_ns = callback_timestamp_ns(info);
                render_chunked_converted(
                    &mut renderer,
                    &mut scratch,
                    data,
                    channels,
                    ts_ns,
                    &convert,
                );
            },
            err_fn,
            None,
        )
        .map_err(|err| AudioError::OutputStream(format!("failed to build output stream: {err}")))
}

#[cfg(test)]
mod tests {
    use cpal::{OutputStreamTimestamp, StreamInstant};

    use super::*;

    #[test]
    fn sample_format_converters_and_chunked_renderer_work() {
        assert_eq!(f32_to_i16(0.0), 0);
        assert_eq!(f32_to_i16(1.5), i16::MAX);
        assert_eq!(f32_to_i16(-1.5), -i16::MAX);

        assert_eq!(f32_to_u16(-1.0), 0);
        assert_eq!(f32_to_u16(1.0), u16::MAX);
        assert!((i32::from(f32_to_u16(0.0)) - 32_768).abs() <= 1);

        let ts = OutputStreamTimestamp {
            callback: StreamInstant::from_nanos(1_000),
            playback: StreamInstant::from_nanos(2_500_000),
        };
        let info = OutputCallbackInfo::new(ts);
        assert_eq!(callback_timestamp_ns(&info), 2_500_000);

        let Ok((_handle, mut renderer)) = create_engine(EngineConfig {
            output_sample_rate_hz: 44_100,
            max_block_frames: 64,
            ..EngineConfig::default()
        }) else {
            return;
        };
        let mut scratch = vec![0.0_f32; 32 * 2];
        let mut signed_pcm = vec![123_i16; 96 * 2];
        render_chunked_converted(
            &mut renderer,
            &mut scratch,
            &mut signed_pcm,
            2,
            999,
            f32_to_i16,
        );
        assert!(signed_pcm.iter().all(|&s| s == 0));

        let mut unsigned_pcm = vec![0_u16; 96 * 2];
        render_chunked_converted(
            &mut renderer,
            &mut scratch,
            &mut unsigned_pcm,
            2,
            1_000,
            f32_to_u16,
        );
        assert!(
            unsigned_pcm
                .iter()
                .all(|&s| (i32::from(s) - 32_768).abs() <= 1)
        );
    }

    #[test]
    fn silent_host_output_stream_lifecycle_smoke() {
        let devices = list_output_devices();
        assert!(devices.is_ok());

        // Start a silent engine on the host default output device (gracefully skips if headless).
        match AudioOutputStream::start_engine(
            EngineConfig::default(),
            &AudioOutputConfig::default(),
        ) {
            Ok((handle, stream)) => {
                assert!(stream.sample_rate_hz() > 0);
                assert!(stream.channels() > 0);
                assert_ne!(stream.device_name(), "");
                assert_eq!(stream.callback_error_count(), 0);
                let dbg = format!("{stream:?}");
                assert!(dbg.contains("AudioOutputStream"));
                assert!(stream.pause().is_ok());
                assert!(stream.play().is_ok());
                drop(stream);
                drop(handle);
            }
            Err(AudioError::NoOutputDevice | AudioError::OutputStream(_)) => {}
            Err(other) => {
                assert!(matches!(other, AudioError::NoOutputDevice));
            }
        }

        // Also test `start_with_renderer` with silent renderer if default device exists.
        if let Ok((_handle, renderer)) = create_engine(EngineConfig {
            output_sample_rate_hz: 48_000,
            ..EngineConfig::default()
        }) {
            let res =
                AudioOutputStream::start_with_renderer(renderer, &AudioOutputConfig::default());
            if let Ok(stream) = res {
                assert_eq!(stream.sample_rate_hz(), 48_000);
                assert!(stream.pause().is_ok());
            }
        }
    }
}
