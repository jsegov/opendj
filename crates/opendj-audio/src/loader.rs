//! Asynchronous full-track RAM PCM deck loader.
//!
//! Decodes tracks off the real-time audio thread (via `opendj_decode::decode_all_stereo_f32` when
//! the `ffmpeg` feature is enabled, or any [`opendj_decode::AudioDecoder`]), computes the
//! `1/150s`-aligned Auto Cue frame, packages an immutable [`Arc<DeckTrackData>`], and returns a
//! [`DeckLoadEvent`] ready to dispatch into [`AudioEngineHandle::load_deck`].

use std::fmt;
#[cfg(feature = "ffmpeg")]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use opendj_core::{BeatGrid, Cue, LoudnessInfo, TrackId};
use opendj_decode::{AudioDecoder, DecodedTrackPcm, decode_all_from_decoder};

use crate::auto_cue::AutoCueMode;
use crate::engine::AudioEngineHandle;
use crate::error::{AudioError, Result};
use crate::transport::{DeckId, DeckTrackData};

/// Audio source accepted by [`DeckLoadRequest`].
pub enum DeckLoadSource {
    /// Decode an audio file on disk using `FFmpeg` (`opendj_decode::decode_all_stereo_f32`).
    #[cfg(feature = "ffmpeg")]
    FilePath {
        /// Path to the audio file on disk.
        path: PathBuf,
        /// Optional target sample rate (`None` keeps native sample rate).
        target_sample_rate: Option<u32>,
    },
    /// Decode from any custom [`AudioDecoder`] implementation (e.g. `MemoryPcmDecoder`).
    Decoder(Box<dyn AudioDecoder>),
    /// Wrap an already-decoded [`DecodedTrackPcm`] buffer directly.
    Pcm(Arc<DecodedTrackPcm>),
}

impl fmt::Debug for DeckLoadSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "ffmpeg")]
            Self::FilePath {
                path,
                target_sample_rate,
            } => f
                .debug_struct("FilePath")
                .field("path", path)
                .field("target_sample_rate", target_sample_rate)
                .finish(),
            Self::Decoder(_) => f.write_str("Decoder(<dyn AudioDecoder>)"),
            Self::Pcm(pcm) => f
                .debug_struct("Pcm")
                .field("frames", &pcm.frames())
                .field("sample_rate_hz", &pcm.sample_rate_hz())
                .finish(),
        }
    }
}

/// Request submitted to [`DeckLoader`] to decode a track into RAM and prepare [`DeckTrackData`].
#[derive(Debug)]
pub struct DeckLoadRequest {
    /// Destination deck (`A` or `B`).
    pub deck: DeckId,
    /// Library track identifier.
    pub track_id: TrackId,
    /// Audio input source.
    pub source: DeckLoadSource,
    /// Optional beatgrid (`PQTZ`/`PQT2`).
    pub beat_grid: Option<BeatGrid>,
    /// Track cues (hot cues A–P, memory cues, active loops).
    pub cues: Vec<Cue>,
    /// Optional ITU-R BS.1770-4 loudness & `AutoGain` metadata.
    pub loudness: Option<LoudnessInfo>,
    /// Optional nominal BPM (`bpm * 100`).
    pub original_bpm_x100: Option<u16>,
    /// Per-track quantize override (`djmdContent.DisableQuantize`).
    pub disable_quantize: bool,
    /// Auto Cue threshold/mode evaluated on the decoded PCM.
    pub auto_cue_mode: AutoCueMode,
}

/// Result emitted asynchronously by [`DeckLoader`] when a load job completes.
#[derive(Debug)]
pub enum DeckLoadEvent {
    /// Track decoded and prepared for lock-free handoff into the audio renderer.
    Loaded {
        /// Destination deck.
        deck: DeckId,
        /// Track identifier.
        track_id: TrackId,
        /// Immutable RAM PCM + beatgrid + cues + Auto Cue snapshot.
        data: Arc<DeckTrackData>,
    },
    /// Decoding failed on the background worker thread.
    Failed {
        /// Destination deck.
        deck: DeckId,
        /// Track identifier.
        track_id: TrackId,
        /// Human-readable error message.
        error: String,
    },
}

/// Synchronously decodes a [`DeckLoadRequest`] and computes its [`DeckTrackData`] snapshot.
///
/// # Errors
/// Returns [`AudioError::Decode`] if opening or decoding the audio stream fails.
pub fn load_track_sync(request: DeckLoadRequest) -> Result<Arc<DeckTrackData>> {
    let pcm = match request.source {
        #[cfg(feature = "ffmpeg")]
        DeckLoadSource::FilePath {
            path,
            target_sample_rate,
        } => Arc::new(opendj_decode::decode_all_stereo_f32(
            path,
            target_sample_rate,
        )?),
        DeckLoadSource::Decoder(mut decoder) => {
            Arc::new(decode_all_from_decoder(decoder.as_mut())?)
        }
        DeckLoadSource::Pcm(pcm) => pcm,
    };

    let data = DeckTrackData::from_pcm(
        request.track_id,
        pcm,
        crate::transport::DeckTrackOptions {
            beat_grid: request.beat_grid,
            cues: request.cues,
            loudness: request.loudness,
            original_bpm_x100: request.original_bpm_x100,
            disable_quantize: request.disable_quantize,
            auto_cue_mode: request.auto_cue_mode,
        },
    );
    Ok(Arc::new(data))
}

/// Background worker thread that decodes tracks into RAM PCM without blocking the UI or audio
/// render threads.
pub struct DeckLoader {
    req_tx: Option<Sender<DeckLoadRequest>>,
    event_rx: Receiver<DeckLoadEvent>,
    worker: Option<JoinHandle<()>>,
}

impl fmt::Debug for DeckLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeckLoader")
            .field("active", &self.req_tx.is_some())
            .finish_non_exhaustive()
    }
}

impl DeckLoader {
    /// Spawns a dedicated background deck-loader worker thread.
    ///
    /// # Errors
    /// Returns [`AudioError::OutputStream`] if spawning the OS thread fails.
    pub fn spawn() -> Result<Self> {
        let (req_tx, req_rx) = mpsc::channel::<DeckLoadRequest>();
        let (event_tx, event_rx) = mpsc::channel::<DeckLoadEvent>();

        let worker = thread::Builder::new()
            .name("opendj-deck-loader".to_owned())
            .spawn(move || {
                for req in req_rx {
                    let deck = req.deck;
                    let track_id = req.track_id;
                    let event = match load_track_sync(req) {
                        Ok(data) => {
                            tracing::debug!(
                                ?deck,
                                frames = data.duration_frames(),
                                sample_rate_hz = data.sample_rate_hz(),
                                auto_cue_frame = data.auto_cue_frame,
                                "decoded track PCM into RAM for deck"
                            );
                            DeckLoadEvent::Loaded {
                                deck,
                                track_id,
                                data,
                            }
                        }
                        Err(err) => {
                            tracing::warn!(?deck, %err, "background deck load failed");
                            DeckLoadEvent::Failed {
                                deck,
                                track_id,
                                error: err.to_string(),
                            }
                        }
                    };
                    if event_tx.send(event).is_err() {
                        break;
                    }
                }
            })
            .map_err(|err| {
                AudioError::OutputStream(format!("failed to spawn deck loader: {err}"))
            })?;

        Ok(Self {
            req_tx: Some(req_tx),
            event_rx,
            worker: Some(worker),
        })
    }

    /// Submits an asynchronous deck load request to the background worker thread.
    ///
    /// # Errors
    /// Returns [`AudioError::LoaderClosed`] if the background worker has stopped.
    pub fn submit(&self, request: DeckLoadRequest) -> Result<()> {
        let Some(tx) = &self.req_tx else {
            return Err(AudioError::LoaderClosed);
        };
        tx.send(request).map_err(|_| AudioError::LoaderClosed)
    }

    /// Non-blocking poll for the next completed [`DeckLoadEvent`].
    #[must_use]
    pub fn try_recv(&self) -> Option<DeckLoadEvent> {
        self.event_rx.try_recv().ok()
    }

    /// Waits up to `timeout` for the next completed [`DeckLoadEvent`].
    ///
    /// # Errors
    /// Returns [`AudioError::LoaderClosed`] if the channel closes, or `Ok(None)` on timeout.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<DeckLoadEvent>> {
        match self.event_rx.recv_timeout(timeout) {
            Ok(ev) => Ok(Some(ev)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(AudioError::LoaderClosed),
        }
    }

    /// Polls all ready [`DeckLoadEvent`]s and dispatches every [`DeckLoadEvent::Loaded`] payload
    /// into `handle` via [`AudioEngineHandle::load_deck`], returning the number of decks loaded.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the audio engine command queue is full.
    pub fn poll_into_engine(&self, handle: &mut AudioEngineHandle) -> Result<usize> {
        let mut loaded = 0_usize;
        while let Some(ev) = self.try_recv() {
            if let DeckLoadEvent::Loaded { deck, data, .. } = ev {
                handle.load_deck(deck, data)?;
                loaded += 1;
            }
        }
        Ok(loaded)
    }

    /// Waits up to `timeout` for one load event and, if `Loaded`, immediately dispatches
    /// `EngineCommand::LoadDeck` to `handle`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if the loader closes, decoding failed, or the command queue is full.
    pub fn wait_and_load_into(
        &self,
        handle: &mut AudioEngineHandle,
        timeout: Duration,
    ) -> Result<Option<Arc<DeckTrackData>>> {
        match self.recv_timeout(timeout)? {
            Some(DeckLoadEvent::Loaded { deck, data, .. }) => {
                handle.load_deck(deck, Arc::clone(&data))?;
                Ok(Some(data))
            }
            Some(DeckLoadEvent::Failed { error, .. }) => Err(AudioError::OutputStream(error)),
            None => Ok(None),
        }
    }
}

impl Drop for DeckLoader {
    fn drop(&mut self) {
        // Close request channel first so the worker loop exits cleanly.
        drop(self.req_tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
