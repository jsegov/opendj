//! Integration tests for Stage-2 `LAION-CLAP` (`opendj-analyzer/src/clap.rs`):
//! - Exact `64`-bin Slaney Mel spectrogram math (`48 kHz`, `n_fft = 1024`, `hop = 480`, `50–14 kHz`)
//! - `repeatpad` window tiling & truncation
//! - Causal Stage-1 phrase-window selection (`Intro` / `Body` / optional `Breakdown` / `Outro`)
//!   + graceful duration fallback
//! - SHA-256 `models/manifest.json` verification (valid + missing weights + tampered file + path traversal)
//! - Pure-Rust `RobertaBpeTokenizer` (`vocab.json` + `merges.txt`, built-in fallback, BOS/EOS/PAD, `max_len = 77`)
//! - Lazy text session loading & `120 s` idle eviction
//! - `Stage2Embedder` multi-scope `f16` output (`embed_track_pcm_windows`, `embed_track_from_decoder`, `embed_text_query`)

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::f32::consts::TAU;
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

use opendj_analyzer::{
    CLAP_AUDIO_MODEL_FILENAME, CLAP_EMBEDDING_DIMS, CLAP_MANIFEST_FILENAME, CLAP_MAX_TEXT_TOKENS,
    CLAP_MEL_FRAMES, CLAP_MODEL_ID, CLAP_N_MELS, CLAP_SAMPLE_RATE_HZ, CLAP_TEXT_IDLE_EVICT_SECS,
    CLAP_TEXT_MODEL_FILENAME, CLAP_WINDOW_SAMPLES, ClapError, ClapMelExtractor, ClapModelArtifact,
    ClapModelManifest, ClapPhraseWindow, MockClapBackend, OnnxClapBackend, OnnxClapConfig,
    ROBERTA_BOS_TOKEN_ID, ROBERTA_EOS_TOKEN_ID, ROBERTA_PAD_TOKEN_ID, RobertaBpeTokenizer,
    Stage2Embedder, compute_file_sha256_hex, repeatpad_window, select_clap_phrase_windows,
    verify_model_file,
};
use opendj_core::{EmbeddingScope, PhraseLabel, TrackPhrase, VocalClass};
use opendj_decode::MemoryPcmDecoder;
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn Error>>;

fn make_sine(freq_hz: f32, sr: u32, len: usize, amp: f32) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let sr_f = sr as f32;
    (0..len)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = (i as f32) / sr_f;
            (TAU * freq_hz * t).sin() * amp
        })
        .collect()
}

fn make_phrase(
    phrase_index: u16,
    start_ms: u32,
    end_ms: u32,
    label: PhraseLabel,
    energy: u8,
) -> TrackPhrase {
    let start_bar = u32::from(phrase_index) * 16;
    let end_bar = start_bar + 16;
    TrackPhrase {
        phrase_index,
        start_bar,
        end_bar,
        start_beat: start_bar * 4,
        end_beat: end_bar * 4,
        start_ms,
        end_ms,
        label,
        pssi_kind: 1,
        energy,
        lufs_x100: -900,
        bass_energy: 60,
        mid_energy: 50,
        high_energy: 55,
        kick_presence: 75,
        vocal_ratio_x1000: 100,
        vocal_class: VocalClass::Instrumental,
        tonal_strength_x1000: 500,
        chroma: None,
        is_mix_in_ok: label == PhraseLabel::Intro,
        is_mix_out_ok: label == PhraseLabel::Outro,
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum::<f32>()
}

#[test]
fn clap_constants_repeatpad_and_64bin_mel_math() -> TestResult {
    assert_eq!(CLAP_MODEL_ID, "laion_clap_music_v1");
    assert_eq!(CLAP_SAMPLE_RATE_HZ, 48_000);
    assert_eq!(CLAP_WINDOW_SAMPLES, 480_000);
    assert_eq!(CLAP_EMBEDDING_DIMS, 512);
    assert_eq!(CLAP_TEXT_IDLE_EVICT_SECS, 120);

    // repeatpad tiling: 3 whole copies of 150k + 30k trailing zeros = 480k.
    let short: Vec<f32> = (0..150_000_u32)
        .map(|i| f32::from(u16::try_from(i % 100).unwrap_or(0)) * 0.01)
        .collect();
    let padded = repeatpad_window(&short, CLAP_WINDOW_SAMPLES);
    assert_eq!(padded.len(), CLAP_WINDOW_SAMPLES);
    assert_eq!(&padded[0..150_000], short.as_slice());
    assert_eq!(&padded[150_000..300_000], short.as_slice());
    assert_eq!(&padded[300_000..450_000], short.as_slice());
    assert!(padded[450_000..].iter().all(|&s| s == 0.0));

    // Oversized window truncates cleanly.
    let long = vec![0.25_f32; 520_000];
    let trunc = repeatpad_window(&long, CLAP_WINDOW_SAMPLES);
    assert_eq!(trunc.len(), CLAP_WINDOW_SAMPLES);
    assert!(trunc.iter().all(|&s| (s - 0.25).abs() < f32::EPSILON));

    // Mel spectrogram shape & frequency bin discrimination (440 Hz vs 8,000 Hz vs silence).
    let extractor = ClapMelExtractor::new();
    let centers = ClapMelExtractor::mel_center_frequencies_hz();
    assert_eq!(centers.len(), CLAP_N_MELS);
    assert!(centers[0] > 50.0 && centers[CLAP_N_MELS - 1] < 14_000.0);

    let silence = vec![0.0_f32; 48_000];
    let mel_silence = extractor.extract(&silence)?;
    assert_eq!(mel_silence.frames, CLAP_MEL_FRAMES);
    assert_eq!(mel_silence.n_mels, CLAP_N_MELS);
    assert_eq!(mel_silence.sample_rate_hz, CLAP_SAMPLE_RATE_HZ);
    assert!(
        mel_silence
            .data
            .iter()
            .all(|&v| (v - (-100.0_f32)).abs() < 1e-4),
        "silence must map to 10*log10(1e-10) = -100 dB"
    );

    // 2-second pure tones tiled via repeatpad.
    let sine_440 = make_sine(440.0, CLAP_SAMPLE_RATE_HZ, 96_000, 0.5);
    let sine_8k = make_sine(8_000.0, CLAP_SAMPLE_RATE_HZ, 96_000, 0.5);
    let mel_440 = extractor.extract(&sine_440)?;
    let mel_8k = extractor.extract(&sine_8k)?;
    assert_eq!(mel_440.frames, CLAP_MEL_FRAMES);
    assert_eq!(mel_8k.frames, CLAP_MEL_FRAMES);

    let mid_440 = mel_440.frame(100).ok_or("missing frame 100")?;
    let mid_8k = mel_8k.frame(100).ok_or("missing frame 100")?;

    let peak_bin_440 = mid_440
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .ok_or("empty frame")?;
    let peak_bin_8k = mid_8k
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .ok_or("empty frame")?;

    assert!(
        (centers[peak_bin_440] - 440.0).abs() < 90.0,
        "440 Hz peak landed at bin {peak_bin_440} ({:.1} Hz)",
        centers[peak_bin_440]
    );
    assert!(
        (centers[peak_bin_8k] - 8_000.0).abs() < 800.0,
        "8,000 Hz peak landed at bin {peak_bin_8k} ({:.1} Hz)",
        centers[peak_bin_8k]
    );
    assert!(peak_bin_8k > peak_bin_440 + 30);
    Ok(())
}

#[test]
fn phrase_window_selection_uses_stage1_phrases_and_falls_back_gracefully() {
    let phrases_with_breakdown = vec![
        make_phrase(0, 0, 30_000, PhraseLabel::Intro, 32),
        make_phrase(1, 30_000, 90_000, PhraseLabel::Groove, 74),
        make_phrase(2, 90_000, 125_000, PhraseLabel::Breakdown, 28),
        make_phrase(3, 125_000, 195_000, PhraseLabel::Drop, 92),
        make_phrase(4, 195_000, 240_000, PhraseLabel::Outro, 36),
    ];

    let windows = select_clap_phrase_windows(&phrases_with_breakdown, 240_000);
    assert_eq!(windows.len(), 4);
    assert_eq!(windows[0].scope, EmbeddingScope::Intro);
    assert_eq!(windows[1].scope, EmbeddingScope::Body);
    assert_eq!(windows[2].scope, EmbeddingScope::Breakdown);
    assert_eq!(windows[3].scope, EmbeddingScope::Outro);

    // Every selected window is <= 10s and resides inside its corresponding Stage-1 phrase.
    assert!(windows[0].start_ms < 30_000 && windows[0].end_ms <= 30_000);
    assert!(windows[1].start_ms >= 125_000 && windows[1].end_ms <= 195_000);
    assert!(windows[2].start_ms >= 90_000 && windows[2].end_ms <= 125_000);
    assert!(windows[3].start_ms >= 195_000 && windows[3].end_ms <= 240_000);
    for w in &windows {
        assert_eq!(w.end_ms - w.start_ms, 10_000);
        assert_eq!(w.length_frames_48k, CLAP_WINDOW_SAMPLES);
        assert_eq!(w.start_frame_48k, w.start_ms * 48);
    }

    // Track without breakdown yields exactly 3 windows (Intro, Body, Outro).
    let no_bd = vec![
        make_phrase(0, 0, 20_000, PhraseLabel::Intro, 30),
        make_phrase(1, 20_000, 100_000, PhraseLabel::Groove, 82),
        make_phrase(2, 100_000, 130_000, PhraseLabel::Outro, 35),
    ];
    let w3 = select_clap_phrase_windows(&no_bd, 130_000);
    assert_eq!(w3.len(), 3);
    assert_eq!(
        w3.iter().map(|w| w.scope).collect::<Vec<_>>(),
        vec![
            EmbeddingScope::Intro,
            EmbeddingScope::Body,
            EmbeddingScope::Outro
        ]
    );

    // Empty phrases fallback uses proportional duration slices.
    let fallback = select_clap_phrase_windows(&[], 180_000);
    assert_eq!(fallback.len(), 3);
    assert_eq!(fallback[0].start_ms, 0);
    assert_eq!(fallback[0].end_ms, 10_000);
    assert_eq!(fallback[1].start_ms, 85_000);
    assert_eq!(fallback[1].end_ms, 95_000);
    assert_eq!(fallback[2].start_ms, 170_000);
    assert_eq!(fallback[2].end_ms, 180_000);

    // Zero duration yields empty list cleanly.
    assert_eq!(select_clap_phrase_windows(&[], 0), Vec::new());
}

#[test]
fn sha256_manifest_verification_passes_valid_and_rejects_missing_or_tampered() -> TestResult {
    let dir = tempdir()?;
    let audio_path = dir.path().join(CLAP_AUDIO_MODEL_FILENAME);
    let text_path = dir.path().join(CLAP_TEXT_MODEL_FILENAME);

    // Loading OnnxClapBackend before weights exist returns graceful ModelsNotInstalled!
    let missing_err = OnnxClapBackend::load(OnnxClapConfig::from_models_dir(dir.path()))
        .err()
        .ok_or("expected ModelsNotInstalled")?;
    assert!(matches!(missing_err, ClapError::ModelsNotInstalled { .. }));

    fs::write(&audio_path, b"synthetic-clap-audio-fp16-onnx-payload")?;
    fs::write(&text_path, b"synthetic-clap-text-fp16-onnx-payload")?;
    let audio_sha = compute_file_sha256_hex(&audio_path)?;
    let text_sha = compute_file_sha256_hex(&text_path)?;

    let manifest = ClapModelManifest {
        schema_version: 1,
        model_id: CLAP_MODEL_ID.to_owned(),
        license: "Apache-2.0".to_owned(),
        embedding_dims: CLAP_EMBEDDING_DIMS,
        audio_encoder: ClapModelArtifact {
            filename: CLAP_AUDIO_MODEL_FILENAME.to_owned(),
            sha256: audio_sha.clone(),
            size_bytes: Some(38),
            url: None,
        },
        text_encoder: ClapModelArtifact {
            filename: CLAP_TEXT_MODEL_FILENAME.to_owned(),
            sha256: text_sha,
            size_bytes: Some(37),
            url: None,
        },
        tokenizer_vocab: None,
        tokenizer_merges: None,
    };

    let manifest_path = dir.path().join(CLAP_MANIFEST_FILENAME);
    fs::write(&manifest_path, manifest.to_json_pretty()?)?;
    let reloaded = ClapModelManifest::load_from_file(&manifest_path)?;
    let verified = reloaded.verify_directory(dir.path())?;
    assert_eq!(verified.audio_model, audio_path);
    assert_eq!(verified.text_model, text_path);

    // Direct verify_model_file passes (case-insensitive hex).
    verify_model_file(&audio_path, &audio_sha.to_ascii_uppercase())?;

    // Tamper 1 byte -> verify_model_file & verify_directory reject with ChecksumMismatch!
    fs::write(&audio_path, b"synthetic-clap-audio-fp16-onnx-TAMPER!")?;
    let mismatch = verify_model_file(&audio_path, &audio_sha)
        .err()
        .ok_or("expected checksum mismatch")?;
    assert!(matches!(mismatch, ClapError::ChecksumMismatch { .. }));
    assert!(matches!(
        reloaded.verify_directory(dir.path()),
        Err(ClapError::ChecksumMismatch { .. })
    ));

    // Path traversal filename in manifest is rejected immediately.
    let mut bad_manifest = manifest;
    bad_manifest.audio_encoder.filename = "../escape.onnx".to_owned();
    assert!(matches!(
        bad_manifest.validate(),
        Err(ClapError::ManifestInvalid(_))
    ));
    Ok(())
}

#[test]
fn roberta_bpe_tokenizer_handles_builtin_and_custom_vocab_merges() -> TestResult {
    let builtin = RobertaBpeTokenizer::builtin_minimal();
    assert_eq!(builtin.max_len(), CLAP_MAX_TEXT_TOKENS);

    let tok = builtin.encode("deep house sunrise groove");
    assert_eq!(tok.input_ids.len(), CLAP_MAX_TEXT_TOKENS);
    assert_eq!(tok.attention_mask.len(), CLAP_MAX_TEXT_TOKENS);
    assert_eq!(tok.input_ids[0], ROBERTA_BOS_TOKEN_ID);
    assert_eq!(tok.input_ids[tok.token_count - 1], ROBERTA_EOS_TOKEN_ID);
    assert!(
        tok.attention_mask[..tok.token_count]
            .iter()
            .all(|&m| m == 1)
    );
    assert!(
        tok.attention_mask[tok.token_count..]
            .iter()
            .all(|&m| m == 0)
    );
    assert!(
        tok.input_ids[tok.token_count..]
            .iter()
            .all(|&id| id == ROBERTA_PAD_TOKEN_ID)
    );
    // "deep house sunrise groove" has 25 bytes, but merged DJ words compress to 4 content tokens + BOS/EOS = 6!
    assert_eq!(tok.token_count, 6);

    // Long text truncates cleanly to exact max_len preserving BOS at 0 and EOS at max_len-1.
    let long_prompt = "hypnotic rolling tech house groove ".repeat(40);
    let long_tok = builtin.encode(&long_prompt);
    assert_eq!(long_tok.token_count, CLAP_MAX_TEXT_TOKENS);
    assert_eq!(long_tok.input_ids[0], ROBERTA_BOS_TOKEN_ID);
    assert_eq!(
        long_tok.input_ids[CLAP_MAX_TEXT_TOKENS - 1],
        ROBERTA_EOS_TOKEN_ID
    );
    assert!(long_tok.attention_mask.iter().all(|&m| m == 1));

    // Custom vocab.json + merges.txt round-trip from disk.
    let dir = tempdir()?;
    let vocab_path = dir.path().join("vocab.json");
    let merges_path = dir.path().join("merges.txt");
    fs::write(
        &vocab_path,
        r#"{"<s>":0,"<pad>":1,"</s>":2,"<unk>":3,"a":4,"c":5,"i":6,"d":7,"ac":8,"id":9,"acid":10}"#,
    )?;
    fs::write(&merges_path, "#version: 0.2\na c\ni d\nac id\n")?;

    let custom = RobertaBpeTokenizer::from_files(&vocab_path, &merges_path)?;
    let enc = custom.encode("acid");
    assert_eq!(enc.token_count, 3);
    assert_eq!(&enc.input_ids[..4], &[0, 10, 2, 1]);
    Ok(())
}

#[test]
fn lazy_text_encoder_loads_on_demand_and_evicts_after_120s_idle() -> TestResult {
    let backend = MockClapBackend::with_idle_evict(Duration::from_secs(CLAP_TEXT_IDLE_EVICT_SECS));
    let tokenizer = RobertaBpeTokenizer::builtin_minimal();
    let tok = tokenizer.encode("warm melodic sunrise house");

    assert!(!backend.is_text_session_loaded());
    assert_eq!(backend.text_load_count(), 0);

    let t0 = Instant::now();
    let emb1 = backend.encode_text_tokens_at(&tok.input_ids, &tok.attention_mask, t0)?;
    assert!(backend.is_text_session_loaded());
    assert_eq!(backend.text_load_count(), 1);
    assert!((l2_norm(&emb1) - 1.0).abs() < 1e-5);

    // Not idle yet at +119s -> remains loaded.
    assert!(!backend.evict_text_if_idle(t0 + Duration::from_secs(119)));
    assert!(backend.is_text_session_loaded());

    // At +120s -> evicted cleanly.
    assert!(backend.evict_text_if_idle(t0 + Duration::from_secs(120)));
    assert!(!backend.is_text_session_loaded());
    // Repeated eviction call is a no-op returning false.
    assert!(!backend.evict_text_if_idle(t0 + Duration::from_secs(125)));

    // Subsequent query lazily reloads and yields identical normalized embedding.
    let emb2 = backend.encode_text_tokens_at(
        &tok.input_ids,
        &tok.attention_mask,
        t0 + Duration::from_secs(130),
    )?;
    assert!(backend.is_text_session_loaded());
    assert_eq!(backend.text_load_count(), 2);
    assert_eq!(emb1, emb2);
    Ok(())
}

#[test]
fn stage2_embedder_produces_normalized_multiscope_f16_and_mean_pooled_track() -> TestResult {
    let backend = Arc::new(MockClapBackend::new());
    let embedder = Stage2Embedder::with_builtin_tokenizer(backend);

    // 1. Direct slice-based embed_track_pcm_windows (fast CI entry point).
    let pcm_intro = make_sine(180.0, CLAP_SAMPLE_RATE_HZ, 48_000, 0.4);
    let pcm_body = make_sine(1_200.0, CLAP_SAMPLE_RATE_HZ, 48_000, 0.7);
    let pcm_breakdown = make_sine(440.0, CLAP_SAMPLE_RATE_HZ, 48_000, 0.25);
    let pcm_outro = make_sine(6_500.0, CLAP_SAMPLE_RATE_HZ, 48_000, 0.35);

    let w_intro = ClapPhraseWindow::from_ms(EmbeddingScope::Intro, 0, 10_000);
    let w_body = ClapPhraseWindow::from_ms(EmbeddingScope::Body, 40_000, 50_000);
    let w_bd = ClapPhraseWindow::from_ms(EmbeddingScope::Breakdown, 80_000, 90_000);
    let w_outro = ClapPhraseWindow::from_ms(EmbeddingScope::Outro, 110_000, 120_000);

    let out = embedder.embed_track_pcm_windows(&[
        (w_intro, pcm_intro.as_slice()),
        (w_body, pcm_body.as_slice()),
        (w_bd, pcm_breakdown.as_slice()),
        (w_outro, pcm_outro.as_slice()),
    ])?;

    assert_eq!(out.model_id, CLAP_MODEL_ID);
    assert_eq!(out.windows.len(), 4);
    assert_eq!(out.scope_vectors_f32.len(), 5);
    assert_eq!(out.scope_vectors_f16_le.len(), 5);

    for scope in [
        EmbeddingScope::Intro,
        EmbeddingScope::Body,
        EmbeddingScope::Breakdown,
        EmbeddingScope::Outro,
        EmbeddingScope::Track,
    ] {
        let vec_f32 = out.vector_f32(scope).ok_or("missing scope f32")?;
        let vec_f16 = out.vector_f16_le(scope).ok_or("missing scope f16")?;
        assert!((l2_norm(vec_f32) - 1.0).abs() < 1e-5);
        assert_eq!(vec_f16.len(), CLAP_EMBEDDING_DIMS * 2);
    }

    // Track vector must equal the exact L2-renormalized mean of the 4 phrase scope vectors.
    let vec_intro = out
        .vector_f32(EmbeddingScope::Intro)
        .ok_or("missing intro")?;
    let vec_body = out.vector_f32(EmbeddingScope::Body).ok_or("missing body")?;
    let vec_breakdown = out
        .vector_f32(EmbeddingScope::Breakdown)
        .ok_or("missing breakdown")?;
    let vec_outro = out
        .vector_f32(EmbeddingScope::Outro)
        .ok_or("missing outro")?;
    let vec_track = out
        .vector_f32(EmbeddingScope::Track)
        .ok_or("missing track")?;

    let mut expected_mean = [0.0_f32; CLAP_EMBEDDING_DIMS];
    for i in 0..CLAP_EMBEDDING_DIMS {
        expected_mean[i] = (vec_intro[i] + vec_body[i] + vec_breakdown[i] + vec_outro[i]) * 0.25;
    }
    let norm = l2_norm(&expected_mean);
    for x in &mut expected_mean {
        *x /= norm;
    }
    assert!(
        cosine(vec_track, &expected_mean) > 0.999_999,
        "Track scope must be exact L2-renormalized mean of phrase scopes"
    );

    // 2. Seeking decoder path (48 kHz MemoryPcmDecoder with 40 s duration & 3 distinct regions).
    let total_frames = 40 * CLAP_SAMPLE_RATE_HZ as usize;
    let mut stereo = Vec::with_capacity(total_frames);
    stereo.extend(make_sine(200.0, CLAP_SAMPLE_RATE_HZ, 10 * 48_000, 0.5));
    stereo.extend(make_sine(1_500.0, CLAP_SAMPLE_RATE_HZ, 20 * 48_000, 0.6));
    stereo.extend(make_sine(6_000.0, CLAP_SAMPLE_RATE_HZ, 10 * 48_000, 0.5));

    let mut dec = MemoryPcmDecoder::new(CLAP_SAMPLE_RATE_HZ, stereo.clone(), stereo)?;
    let phrases = vec![
        make_phrase(0, 0, 10_000, PhraseLabel::Intro, 30),
        make_phrase(1, 10_000, 30_000, PhraseLabel::Drop, 88),
        make_phrase(2, 30_000, 40_000, PhraseLabel::Outro, 32),
    ];
    let dec_out = embedder.embed_track_from_decoder(&mut dec, &phrases, 40_000)?;
    assert_eq!(dec_out.scope_vectors_f32.len(), 4);
    let d_in = dec_out.vector_f32(EmbeddingScope::Intro).ok_or("intro")?;
    let d_ou = dec_out.vector_f32(EmbeddingScope::Outro).ok_or("outro")?;
    assert!(
        cosine(d_in, d_ou) < 0.99,
        "distinct intro and outro audio regions should yield distinct embeddings"
    );

    // Non-48kHz decoder is rejected cleanly.
    let mut dec_44k = MemoryPcmDecoder::new(44_100, vec![0.1; 4_410], vec![0.1; 4_410])?;
    assert!(matches!(
        embedder.embed_track_from_decoder(&mut dec_44k, &[], 100),
        Err(ClapError::InvalidInput(_))
    ));

    // 3. Text query embedding determinism & semantic overlap sensitivity.
    let q_a = embedder.embed_text_query("deep house sunrise groove")?;
    let q_b = embedder.embed_text_query("deep house sunrise bass")?;
    let q_c = embedder.embed_text_query("dark acid techno percussion")?;
    assert!((l2_norm(&q_a) - 1.0).abs() < 1e-5);
    assert!(
        cosine(&q_a, &q_b) > cosine(&q_a, &q_c),
        "overlapping text queries should score higher than disjoint queries"
    );
    Ok(())
}
