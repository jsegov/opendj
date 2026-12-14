//! Criterion benchmarks for single-pass L1-resident SIMD waveform generation, BS.1770-4 loudness,
//! and shared FP32 STFT / chromagram analysis.
//!
//! Target budget (ADR 0004): 5-minute 44.1 kHz stereo SIMD waveform generation in **< 20 ms**
//! on 1 core.

#![allow(unused_crate_dependencies)]

use std::f64::consts::PI;
use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use opendj_analyzer::{
    DEFAULT_STFT_FPS, DEFAULT_TARGET_LUFS, LoudnessAnalyzer, StreamingStft, WaveformEngine,
    compute_waveforms_stereo,
};
use opendj_decode::DECODED_CHUNK_FRAMES;

const SAMPLE_RATE_HZ: u32 = 44_100;
const FIVE_MIN_FRAMES: usize = 300 * SAMPLE_RATE_HZ as usize;

/// Synthesizes a 5-minute multi-band stereo test buffer (bass + mid + treble) once outside the
/// benchmark loop.
fn build_five_minute_stereo() -> (Vec<f32>, Vec<f32>) {
    // Repeat a 1-second multi-band pattern 300 times for fast fixture generation.
    let one_sec = SAMPLE_RATE_HZ as usize;
    let mut base_l = Vec::with_capacity(one_sec);
    let mut base_r = Vec::with_capacity(one_sec);
    for i in 0..one_sec {
        #[allow(clippy::cast_precision_loss)]
        let t = i as f64 / f64::from(SAMPLE_RATE_HZ);
        let low = 0.45 * (2.0 * PI * 80.0 * t).sin();
        let mid = 0.30 * (2.0 * PI * 700.0 * t).sin();
        let high = 0.20 * (2.0 * PI * 5_000.0 * t).sin();
        #[allow(clippy::cast_possible_truncation)]
        {
            base_l.push((low + mid + high) as f32);
            base_r.push((low + 0.9 * mid + 1.1 * high) as f32);
        }
    }

    let mut left = Vec::with_capacity(FIVE_MIN_FRAMES);
    let mut right = Vec::with_capacity(FIVE_MIN_FRAMES);
    for _ in 0..300 {
        left.extend_from_slice(&base_l);
        right.extend_from_slice(&base_r);
    }
    (left, right)
}

fn bench_five_minute_simd_waveforms(c: &mut Criterion) {
    let (left, right) = build_five_minute_stereo();
    let mut group = c.benchmark_group("simd_waveforms_5min_44k1_stereo");
    group.sample_size(20);
    group.throughput(Throughput::Elements(FIVE_MIN_FRAMES as u64));

    group.bench_function("all_8_anlz_waveforms", |b| {
        b.iter(|| {
            let wf = compute_waveforms_stereo(SAMPLE_RATE_HZ, black_box(&left), black_box(&right));
            black_box(wf)
        });
    });

    group.finish();
}

fn bench_five_minute_fused_dsp(c: &mut Criterion) {
    let (left, right) = build_five_minute_stereo();
    let mut group = c.benchmark_group("fused_single_pass_dsp_5min_44k1");
    group.sample_size(10);
    group.throughput(Throughput::Elements(FIVE_MIN_FRAMES as u64));

    group.bench_function("waveforms_plus_loudness_plus_stft", |b| {
        b.iter(|| {
            let mut wf = WaveformEngine::new(SAMPLE_RATE_HZ, Some(FIVE_MIN_FRAMES as u64));
            let mut loud = LoudnessAnalyzer::new(
                SAMPLE_RATE_HZ,
                DEFAULT_TARGET_LUFS,
                Some(FIVE_MIN_FRAMES as u64),
            );
            let mut stft = StreamingStft::with_defaults(
                SAMPLE_RATE_HZ,
                DEFAULT_STFT_FPS,
                Some(FIVE_MIN_FRAMES as u64),
            );
            let mut offset = 0_usize;
            while offset < FIVE_MIN_FRAMES {
                let end = (offset + DECODED_CHUNK_FRAMES).min(FIVE_MIN_FRAMES);
                let l = &left[offset..end];
                let r = &right[offset..end];
                wf.process_chunk(l, r);
                loud.process_chunk(l, r);
                stft.process_chunk(l, r);
                offset = end;
            }
            black_box((wf.finish(), loud.finish(), stft.finish()))
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_five_minute_simd_waveforms,
    bench_five_minute_fused_dsp
);
criterion_main!(benches);
