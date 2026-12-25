//! Zero-weight deterministic tests for Singing Voice Detection (`vocal.rs`):
//! - Mock [`BatchVocalModel`] wrapped in [`OnnxVocalBatcher`] verifying cross-track micro-batching
//!   (`batches_executed < tracks`), `PVDI` `0..=4` quantization thresholds, per-phrase vocal
//!   rollup, and `.2EX` `PVDI` round-trip via `write_anlz_cache`.
//! - [`DspVocalFallback`] graceful degradation when `onnx_vocal` is `None` or weights are absent,
//!   strictly verifying that heuristic vocal guesses NEVER write `PVDI` to `.2EX`!

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use opendj_analyzer::{
    AnalysisConfig, BatchAnalyzer, BatchJob, BatchVocalModel, DspBeatTracker,
    FourOnTheFloorSegmenter, OnnxVocalBatcher, OnnxVocalConfig, VocalInferenceInput,
    analyze_decoder, read_anlz_cache_triplet, write_anlz_cache,
};
use opendj_core::{TrackId, VocalClass, VocalSource};
use opendj_decode::{AudioDecoder, MemoryPcmDecoder};
use opendj_formats::anlz::AnlzFile;
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn Error>>;

const SR: u32 = 44_100;

struct MockBatchVocalModel {
    source: VocalSource,
    delay_ms: u64,
}

impl BatchVocalModel for MockBatchVocalModel {
    fn source(&self) -> VocalSource {
        self.source
    }

    fn infer_batch(
        &mut self,
        batch: &[&VocalInferenceInput<'_>],
    ) -> opendj_analyzer::Result<Vec<Vec<f32>>> {
        if self.delay_ms > 0 {
            thread::sleep(Duration::from_millis(self.delay_ms));
        }
        // Return a clean 5-zone probability staircase across each track:
        // [0.05 (lvl 0), 0.25 (lvl 1), 0.45 (lvl 2), 0.65 (lvl 3), 0.90 (lvl 4)].
        let mut out = Vec::with_capacity(batch.len());
        for input in batch {
            // Confirm YAMNet mode passes the inline zero-resample 64-Mel spectrogram!
            if self.source == VocalSource::OnnxYamnet {
                assert!(
                    input.yamnet_mel_64.is_some(),
                    "YAMNet vocal source must activate inline 64-bin Mel projection in StreamingStft"
                );
            }
            let total_steps = 200_usize;
            let mut probs = Vec::with_capacity(total_steps);
            for i in 0..total_steps {
                let p = match i / 40 {
                    0 => 0.05_f32,
                    1 => 0.25_f32,
                    2 => 0.45_f32,
                    3 => 0.65_f32,
                    _ => 0.90_f32,
                };
                probs.push(p);
            }
            out.push(probs);
        }
        Ok(out)
    }
}

fn synth_simple_track(duration_sec: f64) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(SR) * duration_sec).round() as usize;
    let beat_period = 60.0 / 128.0;
    let mut pcm = vec![0.0_f32; n];
    for (i, sample) in pcm.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f64) / f64::from(SR);
        let beat_phase = t % beat_period;
        let kick = 0.50 * (-beat_phase * 28.0).exp() * (2.0 * PI * 60.0 * beat_phase).sin();
        let pad = 0.15 * (2.0 * PI * 220.0 * t).sin() + 0.12 * (2.0 * PI * 329.63 * t).sin();
        #[allow(clippy::cast_possible_truncation)]
        {
            *sample = (kick + pad).clamp(-0.98, 0.98) as f32;
        }
    }
    pcm
}

#[test]
fn mock_batch_vocal_model_micro_batches_and_roundtrips_pvdi_ex2() -> TestResult {
    let batcher = OnnxVocalBatcher::spawn(
        MockBatchVocalModel {
            source: VocalSource::OnnxYamnet,
            delay_ms: 15,
        },
        8,
        40,
    )?;

    let cfg = AnalysisConfig {
        dsp_workers: 4,
        ..AnalysisConfig::default()
    };
    let analyzer = BatchAnalyzer::with_engines(
        cfg,
        Arc::new(DspBeatTracker),
        Arc::new(batcher.clone()),
        Arc::new(FourOnTheFloorSegmenter),
    )?;

    let pcm = Arc::new(synth_simple_track(12.0));
    let n_tracks = 8_usize;
    let mut jobs = Vec::with_capacity(n_tracks);
    for idx in 0..n_tracks {
        let track_id = TrackId::new();
        let buf = Arc::clone(&pcm);
        jobs.push(BatchJob::new(
            track_id,
            format!("?/v_{idx}.wav"),
            move || {
                let dec = MemoryPcmDecoder::new(SR, (*buf).clone(), (*buf).clone())?;
                let boxed: Box<dyn AudioDecoder> = Box::new(dec);
                Ok(boxed)
            },
        ));
    }

    let results = analyzer.analyze_batch(jobs, |_| {});
    assert_eq!(results.len(), n_tracks);
    assert_eq!(batcher.tracks_processed(), n_tracks);
    assert!(
        batcher.batches_executed() < n_tracks,
        "expected cross-track micro-batching (batches={} < tracks={n_tracks})",
        batcher.batches_executed()
    );

    let first = results.into_iter().next().ok_or("missing batch result")??;
    let mir = first.mir_features.as_ref().ok_or("missing mir_features")?;
    assert_eq!(mir.vocal_source, VocalSource::OnnxYamnet);
    assert_eq!(mir.vocal_class, VocalClass::Lead);
    assert!(
        mir.vocal_ratio_x1000 >= 550 && mir.vocal_ratio_x1000 <= 650,
        "expected ~600 vocal_ratio_x1000 from 3/5 staircase zones >=2, got {}",
        mir.vocal_ratio_x1000
    );

    let pvdi = first
        .vocal_presence
        .as_ref()
        .ok_or("neural ONNX vocal detector must populate AnalysisBundle.vocal_presence")?;
    assert_eq!(pvdi.sample_rate_hz, 22_050);
    assert_eq!(pvdi.hop_samples, 1_024);
    assert!(pvdi.levels.contains(&0));
    assert!(pvdi.levels.contains(&1));
    assert!(pvdi.levels.contains(&2));
    assert!(pvdi.levels.contains(&3));
    assert!(pvdi.levels.contains(&4));

    // Verify .2EX PVDI round-trip through write_anlz_cache + read_anlz_cache_triplet!
    let dir = tempdir()?;
    let paths = write_anlz_cache(dir.path(), first.track_id, &first)?;
    let ex2_parsed = AnlzFile::parse(&std::fs::read(&paths.ex2)?)?;
    assert!(
        ex2_parsed.pvdi().is_some(),
        "expected PVDI section written to .2EX for neural vocal model"
    );
    let triplet = read_anlz_cache_triplet(&paths.dir)?;
    assert_eq!(triplet.vocal_presence.as_ref(), Some(pvdi));
    Ok(())
}

#[test]
fn dsp_vocal_fallback_never_writes_pvdi_to_ex2_even_when_weights_missing() -> TestResult {
    let pcm = synth_simple_track(8.0);

    // Path 1: single-track analyze_decoder (no ONNX vocal config).
    let mut dec = MemoryPcmDecoder::new(SR, pcm.clone(), pcm.clone())?;
    let bundle = analyze_decoder(&mut dec, &AnalysisConfig::default())?;
    let mir = bundle.mir_features.as_ref().ok_or("missing mir_features")?;
    assert_eq!(mir.vocal_source, VocalSource::DspFallback);
    assert!(
        bundle.vocal_presence.is_none(),
        "DspVocalFallback must NEVER populate AnalysisBundle.vocal_presence!"
    );

    let dir = tempdir()?;
    let paths = write_anlz_cache(dir.path(), bundle.track_id, &bundle)?;
    let ex2_parsed = AnlzFile::parse(&std::fs::read(&paths.ex2)?)?;
    assert!(
        ex2_parsed.pvdi().is_none(),
        "DspVocalFallback must NEVER write heuristic PVDI into .2EX!"
    );

    // Path 2: BatchAnalyzer configured with a non-existent model path gracefully falls back to DspVocalFallback!
    let cfg = AnalysisConfig {
        dsp_workers: 2,
        onnx_vocal: Some(OnnxVocalConfig::svd_crnn(PathBuf::from(
            "/nonexistent/models/svd_crnn_fp16.onnx",
        ))),
        ..AnalysisConfig::default()
    };
    let analyzer = BatchAnalyzer::new(cfg)?;
    let tid = TrackId::new();
    let results = analyzer.analyze_batch(
        vec![BatchJob::new(tid, "?/fallback.wav", move || {
            let d = MemoryPcmDecoder::new(SR, pcm.clone(), pcm)?;
            let boxed: Box<dyn AudioDecoder> = Box::new(d);
            Ok(boxed)
        })],
        |_| {},
    );
    let b2 = results.into_iter().next().ok_or("missing result")??;
    assert_eq!(
        b2.mir_features.as_ref().map(|m| m.vocal_source),
        Some(VocalSource::DspFallback)
    );
    assert!(b2.vocal_presence.is_none());
    Ok(())
}
