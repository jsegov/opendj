//! Zero-`unsafe` SIMD in-RAM vector embedding index (`EmbeddingIndex` & `MultiScopeEmbeddingIndex`)
//! with a branchless 256 KB IEEE-754 `f16 -> f32` lookup table and 4-way unrolled `wide::f32x4`
//! exact cosine similarity scanning.
//!
//! Designed for sub-50 ms hydration of 50,000 × 512d `f16` embeddings from `SQLite` `track_embeddings`
//! into contiguous 64-byte-stride L2-normalized rows and `~0.4–1.0 ms` full-library cosine scans
//! (`<0.05 ms` pre-filtered) plus $O(1)$ cross-scope similarity (`outro(A) ↔ intro(B)`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::num::NonZeroUsize;
use std::str::FromStr;
use std::sync::{OnceLock, mpsc};
use std::thread;
use std::time::Instant;

use opendj_core::{EmbeddingQuant, EmbeddingScope, TrackId};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use wide::f32x4;

use crate::reader::corrupt_int;
use crate::{DbError, LibraryDb, Result};

/// SIMD row stride granularity in `f32` elements (`16 * 4 B = 64 B` cache line = 4 × `f32x4`).
const SIMD_ROW_STRIDE_ALIGN: usize = 16;

/// Number of distinct [`EmbeddingScope`] variants (`Track`, `Intro`, `Body`, `Breakdown`, `Outro`).
const EMBEDDING_SCOPE_COUNT: usize = 5;

/// Branchless 256 KB `f16 -> f32` lookup table initialized once on first use with zero `unsafe`.
static F16_TO_F32_LUT: OnceLock<Box<[f32; 65_536]>> = OnceLock::new();

/// Fast non-cryptographic hasher for internal `i64` / `TrackId` -> row-index lookup tables.
///
/// Uses a single 64-bit multiply-xorshift mix (`FxHash` constant), reducing 50k-entry map
/// construction during hydration to `<1 ms` while preserving $O(1)$ lookups.
#[derive(Debug, Clone, Copy, Default)]
struct FastKeyBuildHasher;

#[derive(Debug, Default)]
struct FastKeyHasher {
    state: u64,
}

const FX_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

impl FastKeyHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(FX_HASH_K);
    }
}

impl Hasher for FastKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // SplitMix64 bijective finalizer: full avalanche from high bytes (e.g. big-endian UUID
        // low counter bytes) into low bucket bits so HashMap inserts never cluster.
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            self.mix(u64::from_le_bytes(c));
        }
        if !rem.is_empty() {
            let mut tail = [0_u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i.cast_unsigned());
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        #[allow(clippy::cast_possible_truncation)]
        let lo = i as u64;
        let hi = (i >> 64) as u64;
        self.mix(lo);
        self.mix(hi);
    }
}

impl BuildHasher for FastKeyBuildHasher {
    type Hasher = FastKeyHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastKeyHasher::default()
    }
}

/// Converts a single IEEE-754 binary16 bit pattern into an exact `f32` value (used to populate
/// the 256 KB lookup table).
fn f16_bits_to_f32_exact(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x001F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal binary16: (-1)^sign * 2^-14 * (mant / 1024) = (-1)^sign * mant * 2^-24.
        let mut m = mant;
        let mut e: u32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let frac = (m & 0x03FF) << 13;
        return f32::from_bits(sign | (e << 23) | frac);
    }
    if exp == 31 {
        if mant == 0 {
            // +/- Infinity.
            return f32::from_bits(sign | 0x7F80_0000);
        }
        // Quiet NaN preserving payload bits.
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    // Normal binary16: bias shift 127 - 15 = 112.
    let f32_exp = (exp + 112) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

#[cold]
#[allow(clippy::large_stack_arrays)]
fn zero_f16_lut_fallback() -> Box<[f32; 65_536]> {
    Box::new([0.0_f32; 65_536])
}

/// Returns a static reference to the branchless 256 KB IEEE-754 `f16 -> f32` lookup table.
///
/// Built lazily once on first access directly on the heap with zero `unsafe`.
#[must_use]
pub fn f16_to_f32_lut() -> &'static [f32; 65_536] {
    F16_TO_F32_LUT.get_or_init(|| {
        let mut vec = Vec::with_capacity(65_536);
        for bits in 0_u32..65_536_u32 {
            #[allow(clippy::cast_possible_truncation)]
            vec.push(f16_bits_to_f32_exact(bits as u16));
        }
        vec.into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| zero_f16_lut_fallback())
    })
}

/// Decodes a single IEEE-754 binary16 bit pattern to `f32` via the branchless 256 KB lookup table.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    f16_to_f32_lut()[usize::from(bits)]
}

/// Encodes an `f32` value into an IEEE-754 binary16 bit pattern using round-to-nearest-even.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0x00FF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            // +/- Infinity.
            return sign | 0x7C00;
        }
        // Quiet NaN (ensure mantissa non-zero).
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let half_exp = exp - 112;
    if half_exp >= 31 {
        // Overflow to +/- Infinity.
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            // Underflow to signed zero.
            return sign;
        }
        // Subnormal binary16 with round-to-nearest-even.
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - half_exp).cast_unsigned();
        let half_mant = full_mant >> shift;
        let remainder = full_mant & ((1_u32 << shift) - 1);
        let halfway = 1_u32 << (shift - 1);
        let rounded = if remainder > halfway || (remainder == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    // Normal binary16 with round-to-nearest-even.
    let half_mant = mant >> 13;
    let remainder = mant & 0x1FFF;
    let rounded_mant = if remainder > 0x1000 || (remainder == 0x1000 && (half_mant & 1) != 0) {
        half_mant + 1
    } else {
        half_mant
    };

    if rounded_mant >= 0x0400 {
        // Mantissa overflow increments exponent (possibly into +/- Inf at exp == 31).
        let next_exp = (half_exp + 1).cast_unsigned() as u16;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | (next_exp << 10);
    }

    sign | ((half_exp.cast_unsigned() as u16) << 10) | (rounded_mant as u16)
}

/// Encodes a slice of `f32` floats into little-endian IEEE-754 `f16` bytes (`2 * values.len()`).
#[must_use]
pub fn encode_f16_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(2));
    for &v in values {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

/// Encodes a slice of `f32` floats into little-endian IEEE-754 `f32` bytes (`4 * values.len()`).
#[must_use]
pub fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(4));
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Symmetrically quantizes a slice of `f32` values into signed 8-bit bytes and returns
/// `(quantized_bytes, norm_scale)` where `decoded[i] ≈ (bytes[i] as i8 as f32) * (norm_scale / 127.0)`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn encode_i8(values: &[f32]) -> (Vec<u8>, f32) {
    let max_abs = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if max_abs <= f32::EPSILON {
        return (vec![0_u8; values.len()], 1.0);
    }
    let inv = 127.0 / max_abs;
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        out.push(q.to_le_bytes()[0]);
    }
    (out, max_abs)
}

/// Decodes little-endian IEEE-754 `f16` bytes into `dst` using the branchless 256 KB LUT.
///
/// # Errors
/// Returns [`DbError::InvalidArgument`] if `bytes.len() != dst.len() * 2`.
pub fn decode_f16_le_into(bytes: &[u8], dst: &mut [f32]) -> Result<()> {
    let expected = dst.len().saturating_mul(2);
    if bytes.len() != expected {
        return Err(DbError::InvalidArgument(format!(
            "f16 byte length mismatch: expected {expected} bytes for {} dims, got {}",
            dst.len(),
            bytes.len()
        )));
    }
    let lut = f16_to_f32_lut();
    decode_f16_le_lut_unchecked_len(bytes, dst, lut);
    Ok(())
}

/// Decodes little-endian IEEE-754 `f16` bytes into a newly allocated `Vec<f32>`.
///
/// # Errors
/// Returns [`DbError::InvalidArgument`] if `bytes.len()` is odd.
pub fn decode_f16_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(DbError::InvalidArgument(format!(
            "f16 byte buffer length {} must be even",
            bytes.len()
        )));
    }
    let dims = bytes.len() / 2;
    let mut out = vec![0.0_f32; dims];
    decode_f16_le_into(bytes, &mut out)?;
    Ok(out)
}

/// Decodes quantized little-endian embedding bytes (`f16`, `f32`, or `i8`) into `dst` (`len == dims`).
///
/// # Errors
/// Returns [`DbError::InvalidArgument`] on byte-width mismatch or invalid `norm_scale`.
pub fn decode_embedding_bytes_into(
    quant: EmbeddingQuant,
    bytes: &[u8],
    norm_scale: f32,
    dst: &mut [f32],
) -> Result<()> {
    if !norm_scale.is_finite() || norm_scale <= 0.0 {
        return Err(DbError::InvalidArgument(
            "embedding norm_scale must be finite and positive".to_owned(),
        ));
    }
    match quant {
        EmbeddingQuant::F16 => {
            decode_f16_le_into(bytes, dst)?;
            if (norm_scale - 1.0).abs() > f32::EPSILON {
                for v in dst.iter_mut() {
                    *v *= norm_scale;
                }
            }
            Ok(())
        }
        EmbeddingQuant::F32 => {
            let expected = dst.len().saturating_mul(4);
            if bytes.len() != expected {
                return Err(DbError::InvalidArgument(format!(
                    "f32 byte length mismatch: expected {expected} bytes for {} dims, got {}",
                    dst.len(),
                    bytes.len()
                )));
            }
            let (chunks, _) = bytes.as_chunks::<4>();
            for (d, &c) in dst.iter_mut().zip(chunks) {
                *d = f32::from_le_bytes(c) * norm_scale;
            }
            Ok(())
        }
        EmbeddingQuant::I8 => {
            if bytes.len() != dst.len() {
                return Err(DbError::InvalidArgument(format!(
                    "i8 byte length mismatch: expected {} bytes for {} dims, got {}",
                    dst.len(),
                    dst.len(),
                    bytes.len()
                )));
            }
            let scale = norm_scale / 127.0;
            for (d, &b) in dst.iter_mut().zip(bytes) {
                *d = f32::from(i8::from_le_bytes([b])) * scale;
            }
            Ok(())
        }
    }
}

#[inline]
fn decode_f16_le_lut_unchecked_len(bytes: &[u8], dst: &mut [f32], lut: &[f32; 65_536]) {
    let (byte_chunks, byte_rem) = bytes.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    for (bc, dc) in byte_chunks.iter().zip(dst_chunks.iter_mut()) {
        dc[0] = lut[usize::from(u16::from_le_bytes([bc[0], bc[1]]))];
        dc[1] = lut[usize::from(u16::from_le_bytes([bc[2], bc[3]]))];
        dc[2] = lut[usize::from(u16::from_le_bytes([bc[4], bc[5]]))];
        dc[3] = lut[usize::from(u16::from_le_bytes([bc[6], bc[7]]))];
    }
    let (rem_pairs, _) = byte_rem.as_chunks::<2>();
    for (d, &pair) in dst_rem.iter_mut().zip(rem_pairs) {
        *d = lut[usize::from(u16::from_le_bytes(pair))];
    }
}

/// Normalizes a `stride`-padded row slice in-place using 4-way unrolled `wide::f32x4`.
///
/// Tail padding `[dims..stride]` is zeroed before normalization so SIMD dot products never need
/// remainder handling. Non-finite elements are sanitized to `0.0` before computing the L2 norm.
#[inline]
fn normalize_padded_row_in_place(row: &mut [f32], dims: usize) {
    for v in &mut row[dims..] {
        *v = 0.0;
    }

    let (chunks, _) = row.as_chunks::<16>();
    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;
    for c in chunks {
        let v0 = f32x4::from([c[0], c[1], c[2], c[3]]);
        let v1 = f32x4::from([c[4], c[5], c[6], c[7]]);
        let v2 = f32x4::from([c[8], c[9], c[10], c[11]]);
        let v3 = f32x4::from([c[12], c[13], c[14], c[15]]);
        acc0 = v0.mul_add(v0, acc0);
        acc1 = v1.mul_add(v1, acc1);
        acc2 = v2.mul_add(v2, acc2);
        acc3 = v3.mul_add(v3, acc3);
    }
    let norm_sq = ((acc0 + acc1) + (acc2 + acc3)).reduce_add();

    if !norm_sq.is_finite() {
        // Rare path: sanitize NaN/Inf lanes and recompute norm cleanly.
        let mut clean_sq = 0.0_f64;
        for v in &mut row[..dims] {
            if !v.is_finite() {
                *v = 0.0;
            }
            clean_sq += f64::from(*v) * f64::from(*v);
        }
        if clean_sq <= 1e-24 {
            for v in &mut row[..dims] {
                *v = 0.0;
            }
            return;
        }
        #[allow(clippy::cast_possible_truncation)]
        let inv = (1.0 / clean_sq.sqrt()) as f32;
        for v in &mut row[..dims] {
            *v *= inv;
        }
        return;
    }

    if norm_sq <= 1e-24 {
        for v in &mut row[..dims] {
            *v = 0.0;
        }
        return;
    }

    let inv = f32x4::splat(1.0 / norm_sq.sqrt());
    let (mut_chunks, _) = row.as_chunks_mut::<16>();
    for c in mut_chunks {
        let v0 = (f32x4::from([c[0], c[1], c[2], c[3]]) * inv).to_array();
        let v1 = (f32x4::from([c[4], c[5], c[6], c[7]]) * inv).to_array();
        let v2 = (f32x4::from([c[8], c[9], c[10], c[11]]) * inv).to_array();
        let v3 = (f32x4::from([c[12], c[13], c[14], c[15]]) * inv).to_array();
        c[0..4].copy_from_slice(&v0);
        c[4..8].copy_from_slice(&v1);
        c[8..12].copy_from_slice(&v2);
        c[12..16].copy_from_slice(&v3);
    }
}

/// Decodes `f16` little-endian bytes via the 256 KB LUT directly into a `stride`-padded row
/// buffer while fusing L2 norm accumulation and normalization in a single cache-hot pass.
#[inline]
fn decode_f16_and_normalize_padded(
    bytes: &[u8],
    row_buf: &mut [f32],
    dims: usize,
    lut: &[f32; 65_536],
) {
    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    let (byte_chunks16, byte_tail) = bytes.as_chunks::<32>();
    let (dst_chunks16, dst_tail) = row_buf[..dims].as_chunks_mut::<16>();
    for (bc, dc) in byte_chunks16.iter().zip(dst_chunks16.iter_mut()) {
        let f0 = [
            lut[usize::from(u16::from_le_bytes([bc[0], bc[1]]))],
            lut[usize::from(u16::from_le_bytes([bc[2], bc[3]]))],
            lut[usize::from(u16::from_le_bytes([bc[4], bc[5]]))],
            lut[usize::from(u16::from_le_bytes([bc[6], bc[7]]))],
        ];
        let f1 = [
            lut[usize::from(u16::from_le_bytes([bc[8], bc[9]]))],
            lut[usize::from(u16::from_le_bytes([bc[10], bc[11]]))],
            lut[usize::from(u16::from_le_bytes([bc[12], bc[13]]))],
            lut[usize::from(u16::from_le_bytes([bc[14], bc[15]]))],
        ];
        let f2 = [
            lut[usize::from(u16::from_le_bytes([bc[16], bc[17]]))],
            lut[usize::from(u16::from_le_bytes([bc[18], bc[19]]))],
            lut[usize::from(u16::from_le_bytes([bc[20], bc[21]]))],
            lut[usize::from(u16::from_le_bytes([bc[22], bc[23]]))],
        ];
        let f3 = [
            lut[usize::from(u16::from_le_bytes([bc[24], bc[25]]))],
            lut[usize::from(u16::from_le_bytes([bc[26], bc[27]]))],
            lut[usize::from(u16::from_le_bytes([bc[28], bc[29]]))],
            lut[usize::from(u16::from_le_bytes([bc[30], bc[31]]))],
        ];

        dc[0..4].copy_from_slice(&f0);
        dc[4..8].copy_from_slice(&f1);
        dc[8..12].copy_from_slice(&f2);
        dc[12..16].copy_from_slice(&f3);

        let v0 = f32x4::from(f0);
        let v1 = f32x4::from(f1);
        let v2 = f32x4::from(f2);
        let v3 = f32x4::from(f3);
        acc0 = v0.mul_add(v0, acc0);
        acc1 = v1.mul_add(v1, acc1);
        acc2 = v2.mul_add(v2, acc2);
        acc3 = v3.mul_add(v3, acc3);
    }

    let mut tail_sq = 0.0_f32;
    let (rem_pairs, _) = byte_tail.as_chunks::<2>();
    for (d, &pair) in dst_tail.iter_mut().zip(rem_pairs) {
        let v = lut[usize::from(u16::from_le_bytes(pair))];
        *d = v;
        tail_sq = v.mul_add(v, tail_sq);
    }
    for z in &mut row_buf[dims..] {
        *z = 0.0;
    }

    let norm_sq = ((acc0 + acc1) + (acc2 + acc3)).reduce_add() + tail_sq;
    if !norm_sq.is_finite() {
        normalize_padded_row_in_place(row_buf, dims);
        return;
    }
    if norm_sq <= 1e-24 {
        for v in &mut row_buf[..dims] {
            *v = 0.0;
        }
        return;
    }
    if (norm_sq - 1.0).abs() <= 1e-6 {
        return;
    }

    let inv = f32x4::splat(1.0 / norm_sq.sqrt());
    let (mut_chunks, _) = row_buf.as_chunks_mut::<16>();
    for c in mut_chunks {
        let v0 = (f32x4::from([c[0], c[1], c[2], c[3]]) * inv).to_array();
        let v1 = (f32x4::from([c[4], c[5], c[6], c[7]]) * inv).to_array();
        let v2 = (f32x4::from([c[8], c[9], c[10], c[11]]) * inv).to_array();
        let v3 = (f32x4::from([c[12], c[13], c[14], c[15]]) * inv).to_array();
        c[0..4].copy_from_slice(&v0);
        c[4..8].copy_from_slice(&v1);
        c[8..12].copy_from_slice(&v2);
        c[12..16].copy_from_slice(&v3);
    }
}

/// Minimum row count to engage scoped multi-core SIMD scan across P-cores (`8,192` rows).
const PARALLEL_SCAN_THRESHOLD_ROWS: usize = 8_192;

/// Minimum row count to pipeline SQLite hydration decode across scoped worker threads.
const PARALLEL_HYDRATE_THRESHOLD_ROWS: usize = 4_096;

/// Rows batched per pipelined hydration decode chunk (`512` × 1 KB = 512 KB, staying below the
/// macOS 1 MB `mmap` threshold and recycled across workers with zero per-batch reallocations).
const HYDRATE_PIPELINE_BATCH_ROWS: usize = 512;

#[inline]
fn parallel_worker_count(max_workers: usize) -> usize {
    thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .clamp(1, max_workers.max(1))
}

/// Computes the exact dot product between two equal-length 16-aligned (`64 B`) normalized slices
/// using a 4-way unrolled `wide::f32x4` FMA accumulator with zero `unsafe` and zero tail branches.
#[inline]
fn dot_product_simd_aligned(a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, _) = a.as_chunks::<16>();
    let (b_chunks, _) = b.as_chunks::<16>();

    let mut acc0 = f32x4::ZERO;
    let mut acc1 = f32x4::ZERO;
    let mut acc2 = f32x4::ZERO;
    let mut acc3 = f32x4::ZERO;

    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        let a0 = f32x4::from([ac[0], ac[1], ac[2], ac[3]]);
        let b0 = f32x4::from([bc[0], bc[1], bc[2], bc[3]]);
        acc0 = a0.mul_add(b0, acc0);

        let a1 = f32x4::from([ac[4], ac[5], ac[6], ac[7]]);
        let b1 = f32x4::from([bc[4], bc[5], bc[6], bc[7]]);
        acc1 = a1.mul_add(b1, acc1);

        let a2 = f32x4::from([ac[8], ac[9], ac[10], ac[11]]);
        let b2 = f32x4::from([bc[8], bc[9], bc[10], bc[11]]);
        acc2 = a2.mul_add(b2, acc2);

        let a3 = f32x4::from([ac[12], ac[13], ac[14], ac[15]]);
        let b3 = f32x4::from([bc[12], bc[13], bc[14], bc[15]]);
        acc3 = a3.mul_add(b3, acc3);
    }

    ((acc0 + acc1) + (acc2 + acc3)).reduce_add()
}

/// Ranked similarity match returned by [`EmbeddingIndex`] search APIs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimilarityHit {
    /// Local `SQLite` `tracks.id`.
    pub track_id: i64,
    /// Portable `tracks.uuid`.
    pub track_uuid: TrackId,
    /// Exact cosine similarity in `[-1.0, 1.0]` (higher is more similar).
    pub score: f32,
}

/// In-memory row payload for constructing an [`EmbeddingIndex`] via [`EmbeddingIndex::from_records`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingRowInput {
    /// Local `SQLite` `tracks.id`.
    pub track_id: i64,
    /// Portable `tracks.uuid`.
    pub track_uuid: TrackId,
    /// Quantization format of `vector`.
    pub quant: EmbeddingQuant,
    /// Raw little-endian quantized bytes.
    pub vector: Vec<u8>,
    /// Positive finite dequantization scale factor (typically `1.0`).
    pub norm_scale: f32,
}

/// Entry stored inside a fixed-size top-K min-heap (smallest score / largest `track_id` pops first).
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    score: f32,
    row_idx: usize,
    track_id: i64,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.track_id == other.track_id
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed ordering for BinaryHeap (max-heap -> min-heap):
        // lower score pops first; tie-break higher track_id popping first so lower track_id wins.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.track_id.cmp(&other.track_id))
    }
}

#[inline]
fn compare_hits_desc(a: &SimilarityHit, b: &SimilarityHit) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.track_id.cmp(&b.track_id))
}

#[inline]
const fn scope_slot(scope: EmbeddingScope) -> usize {
    match scope {
        EmbeddingScope::Track => 0,
        EmbeddingScope::Intro => 1,
        EmbeddingScope::Body => 2,
        EmbeddingScope::Breakdown => 3,
        EmbeddingScope::Outro => 4,
    }
}

/// Contiguous L2-normalized in-RAM embedding matrix for a single `(model_id, EmbeddingScope)`.
///
/// Each row is zero-padded to a 16-`f32` (`64 B`) stride so all cosine similarity scans run as
/// branchless 4-way unrolled `wide::f32x4` FMA loops with zero `unsafe`.
#[derive(Debug, Clone)]
pub struct EmbeddingIndex {
    model_id: String,
    scope: EmbeddingScope,
    dims: usize,
    stride: usize,
    track_ids: Vec<i64>,
    track_uuids: Vec<TrackId>,
    id_to_row: HashMap<i64, usize, FastKeyBuildHasher>,
    uuid_to_row: HashMap<TrackId, usize, FastKeyBuildHasher>,
    data: Vec<f32>,
}

impl EmbeddingIndex {
    /// Creates an empty [`EmbeddingIndex`] for `(model_id, scope, dims)`.
    #[must_use]
    pub fn empty(model_id: impl Into<String>, scope: EmbeddingScope, dims: usize) -> Self {
        let stride = dims.next_multiple_of(SIMD_ROW_STRIDE_ALIGN);
        Self {
            model_id: model_id.into(),
            scope,
            dims,
            stride,
            track_ids: Vec::new(),
            track_uuids: Vec::new(),
            id_to_row: HashMap::with_hasher(FastKeyBuildHasher),
            uuid_to_row: HashMap::with_hasher(FastKeyBuildHasher),
            data: Vec::new(),
        }
    }

    /// Hydrates all embeddings for `(model_id, scope)` from a pooled [`LibraryDb`] reader.
    ///
    /// # Errors
    /// Returns [`DbError`] if querying or decoding persisted rows fails.
    pub fn hydrate_from_db(db: &LibraryDb, model_id: &str, scope: EmbeddingScope) -> Result<Self> {
        db.with_reader(|conn| Self::hydrate_from_conn(conn, model_id, scope))
    }

    /// Hydrates all embeddings for `(model_id, scope)` directly from a `rusqlite::Connection`.
    ///
    /// Uses zero-copy `row.get_ref(...)?.as_blob()?` borrows and the branchless 256 KB `f16 -> f32`
    /// LUT so 50,000 × 512d `f16` rows hydrate in `<50 ms`.
    ///
    /// # Errors
    /// Returns [`DbError`] if querying or decoding persisted rows fails.
    #[allow(clippy::too_many_lines)]
    pub fn hydrate_from_conn(
        conn: &Connection,
        model_id: &str,
        scope: EmbeddingScope,
    ) -> Result<Self> {
        let started = Instant::now();
        let scope_str = scope.as_str();
        let lut = f16_to_f32_lut();

        // Covering-index pre-count (never touches table/BLOB pages!) + O(1) LIMIT 1 dims probe.
        let row_count_raw: i64 = conn.query_row(
            "SELECT COUNT(*) FROM track_embeddings WHERE model_id = ?1 AND scope = ?2",
            params![model_id, scope_str],
            |row| row.get(0),
        )?;
        let expected_rows = usize::try_from(row_count_raw)
            .map_err(|_| corrupt_int("track_embeddings.count", row_count_raw))?;
        let first_dims_raw: Option<i64> = if expected_rows == 0 {
            None
        } else {
            conn.query_row(
                "SELECT dims FROM track_embeddings WHERE model_id = ?1 AND scope = ?2 LIMIT 1",
                params![model_id, scope_str],
                |row| row.get(0),
            )
            .optional()?
        };
        let Some(first_dims_i64) = first_dims_raw else {
            let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
            tracing::info!(
                model_id,
                scope = scope_str,
                rows = 0_usize,
                dims = 0_usize,
                elapsed_ms = format_args!("{elapsed_ms:.2}"),
                "hydrated empty EmbeddingIndex"
            );
            return Ok(Self::empty(model_id, scope, 0));
        };
        let dims = usize::try_from(first_dims_i64)
            .ok()
            .filter(|&d| d > 0)
            .ok_or_else(|| corrupt_int("track_embeddings.dims", first_dims_i64))?;
        let stride = dims.next_multiple_of(SIMD_ROW_STRIDE_ALIGN);

        let mut track_ids = Vec::with_capacity(expected_rows);
        let mut track_uuids = Vec::with_capacity(expected_rows);
        let mut id_to_row = HashMap::with_capacity_and_hasher(expected_rows, FastKeyBuildHasher);
        let mut uuid_to_row = HashMap::with_capacity_and_hasher(expected_rows, FastKeyBuildHasher);
        let mut data = vec![0.0_f32; expected_rows.saturating_mul(stride)];

        let row_idx =
            if expected_rows >= PARALLEL_HYDRATE_THRESHOLD_ROWS && parallel_worker_count(6) > 1 {
                // Fast two-scan path eliminating nested-loop JOIN B-tree lookups:
                // 1) Sequential `tracks(id, uuid)` scan (~2 ms for 50k rows, already PK-sorted).
                // 2) Sequential `track_embeddings` PK scan (when this scope is >=50% of the table)
                //    or index scan (when many scopes exist), pipelined across recycled 512 KB buffers.
                let total_emb_raw: i64 =
                    conn.query_row("SELECT COUNT(*) FROM track_embeddings", [], |row| {
                        row.get(0)
                    })?;
                let use_pk_scan = usize::try_from(total_emb_raw)
                    .is_ok_and(|total| total <= expected_rows.saturating_mul(2));
                let emb_sql = if use_pk_scan {
                    "SELECT track_id, dims, quant, vector, norm_scale \
                 FROM track_embeddings \
                 WHERE +model_id = ?1 AND +scope = ?2"
                } else {
                    "SELECT track_id, dims, quant, vector, norm_scale \
                 FROM track_embeddings \
                 WHERE model_id = ?1 AND scope = ?2"
                };
                let track_uuid_table = load_sorted_track_uuid_table(conn, expected_rows)?;
                let mut stmt = conn.prepare(emb_sql)?;
                let mut rows = stmt.query(params![model_id, scope_str])?;
                hydrate_rows_pipelined(
                    &mut rows,
                    &track_uuid_table,
                    model_id,
                    scope_str,
                    dims,
                    stride,
                    lut,
                    &mut track_ids,
                    &mut track_uuids,
                    &mut id_to_row,
                    &mut uuid_to_row,
                    &mut data,
                )?
            } else {
                let mut stmt = conn.prepare(
                    "SELECT e.track_id, t.uuid, e.dims, e.quant, e.vector, e.norm_scale \
                 FROM track_embeddings e \
                 JOIN tracks t ON t.id = e.track_id \
                 WHERE e.model_id = ?1 AND e.scope = ?2",
                )?;
                let mut rows = stmt.query(params![model_id, scope_str])?;
                hydrate_rows_serial(
                    &mut rows,
                    model_id,
                    scope_str,
                    dims,
                    stride,
                    lut,
                    &mut track_ids,
                    &mut track_uuids,
                    &mut id_to_row,
                    &mut uuid_to_row,
                    &mut data,
                )?
            };

        data.truncate(row_idx.saturating_mul(stride));

        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        tracing::info!(
            model_id,
            scope = scope_str,
            rows = row_idx,
            dims,
            elapsed_ms = format_args!("{elapsed_ms:.2}"),
            "hydrated EmbeddingIndex from SQLite"
        );

        Ok(Self {
            model_id: model_id.to_owned(),
            scope,
            dims,
            stride,
            track_ids,
            track_uuids,
            id_to_row,
            uuid_to_row,
            data,
        })
    }

    /// Builds an [`EmbeddingIndex`] directly from quantized [`EmbeddingRowInput`] records.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `dims == 0` with non-empty records, if any row fails
    /// decoding, or if duplicate `track_id`s are supplied.
    pub fn from_records(
        model_id: impl Into<String>,
        scope: EmbeddingScope,
        dims: usize,
        records: &[EmbeddingRowInput],
    ) -> Result<Self> {
        let model_id = model_id.into();
        let started = Instant::now();
        if records.is_empty() {
            return Ok(Self::empty(model_id, scope, dims));
        }
        if dims == 0 {
            return Err(DbError::InvalidArgument(
                "EmbeddingIndex dims must be > 0 when records are non-empty".to_owned(),
            ));
        }

        let stride = dims.next_multiple_of(SIMD_ROW_STRIDE_ALIGN);
        let n = records.len();
        let lut = f16_to_f32_lut();
        let mut track_ids = Vec::with_capacity(n);
        let mut track_uuids = Vec::with_capacity(n);
        let mut id_to_row = HashMap::with_capacity_and_hasher(n, FastKeyBuildHasher);
        let mut uuid_to_row = HashMap::with_capacity_and_hasher(n, FastKeyBuildHasher);
        let mut data = vec![0.0_f32; n.saturating_mul(stride)];

        for (row_idx, rec) in records.iter().enumerate() {
            if id_to_row.contains_key(&rec.track_id) {
                return Err(DbError::InvalidArgument(format!(
                    "duplicate track_id {} in EmbeddingIndex::from_records",
                    rec.track_id
                )));
            }
            let offset = row_idx * stride;
            let row_buf = &mut data[offset..offset + stride];
            if rec.quant == EmbeddingQuant::F16 {
                let expected = dims.saturating_mul(2);
                if rec.vector.len() != expected {
                    return Err(DbError::InvalidArgument(format!(
                        "f16 byte length mismatch for track {}: expected {expected}, got {}",
                        rec.track_id,
                        rec.vector.len()
                    )));
                }
                decode_f16_and_normalize_padded(&rec.vector, row_buf, dims, lut);
            } else {
                decode_embedding_bytes_into(
                    rec.quant,
                    &rec.vector,
                    rec.norm_scale,
                    &mut row_buf[..dims],
                )?;
                normalize_padded_row_in_place(row_buf, dims);
            }

            track_ids.push(rec.track_id);
            track_uuids.push(rec.track_uuid);
            id_to_row.insert(rec.track_id, row_idx);
            uuid_to_row.insert(rec.track_uuid, row_idx);
        }

        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        tracing::info!(
            model_id = %model_id,
            scope = scope.as_str(),
            rows = n,
            dims,
            elapsed_ms = format_args!("{elapsed_ms:.2}"),
            "hydrated EmbeddingIndex from in-memory records"
        );

        Ok(Self {
            model_id,
            scope,
            dims,
            stride,
            track_ids,
            track_uuids,
            id_to_row,
            uuid_to_row,
            data,
        })
    }

    /// Builds an [`EmbeddingIndex`] directly from `f32` vectors (convenience for planners & tests).
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] on dimension mismatch or duplicate `track_id`.
    pub fn from_f32_vectors<'a>(
        model_id: impl Into<String>,
        scope: EmbeddingScope,
        dims: usize,
        rows: impl IntoIterator<Item = (i64, TrackId, &'a [f32])>,
    ) -> Result<Self> {
        let mut index = Self::empty(model_id, scope, dims);
        for (track_id, track_uuid, vec) in rows {
            if index.id_to_row.contains_key(&track_id) {
                return Err(DbError::InvalidArgument(format!(
                    "duplicate track_id {track_id} in EmbeddingIndex::from_f32_vectors"
                )));
            }
            index.upsert_vector(track_id, track_uuid, vec)?;
        }
        Ok(index)
    }

    /// Inserts or replaces an L2-normalized vector for `(track_id, track_uuid)`.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `vector.len() != self.dims()` (or `vector.is_empty()`).
    pub fn upsert_vector(
        &mut self,
        track_id: i64,
        track_uuid: TrackId,
        vector: &[f32],
    ) -> Result<()> {
        if vector.is_empty() {
            return Err(DbError::InvalidArgument(
                "embedding vector must not be empty".to_owned(),
            ));
        }
        if self.dims == 0 {
            self.dims = vector.len();
            self.stride = self.dims.next_multiple_of(SIMD_ROW_STRIDE_ALIGN);
        } else if vector.len() != self.dims {
            return Err(DbError::InvalidArgument(format!(
                "embedding dimension mismatch: index expects {}, got {}",
                self.dims,
                vector.len()
            )));
        }

        if let Some(&row_idx) = self.id_to_row.get(&track_id) {
            let old_uuid = self.track_uuids[row_idx];
            if old_uuid != track_uuid {
                self.uuid_to_row.remove(&old_uuid);
                self.track_uuids[row_idx] = track_uuid;
                self.uuid_to_row.insert(track_uuid, row_idx);
            }
            let offset = row_idx * self.stride;
            let row_buf = &mut self.data[offset..offset + self.stride];
            row_buf[..self.dims].copy_from_slice(vector);
            normalize_padded_row_in_place(row_buf, self.dims);
            return Ok(());
        }

        let row_idx = self.track_ids.len();
        let offset = self.data.len();
        self.data.resize(offset + self.stride, 0.0);
        let row_buf = &mut self.data[offset..offset + self.stride];
        row_buf[..self.dims].copy_from_slice(vector);
        normalize_padded_row_in_place(row_buf, self.dims);

        self.track_ids.push(track_id);
        self.track_uuids.push(track_uuid);
        self.id_to_row.insert(track_id, row_idx);
        self.uuid_to_row.insert(track_uuid, row_idx);
        Ok(())
    }

    /// Decodes a quantized vector (`f16`, `f32`, or `i8`) and upserts it into the index.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if decoding or dimension validation fails.
    pub fn upsert_quantized(
        &mut self,
        track_id: i64,
        track_uuid: TrackId,
        quant: EmbeddingQuant,
        bytes: &[u8],
        norm_scale: f32,
    ) -> Result<()> {
        let elem_bytes = match quant {
            EmbeddingQuant::I8 => 1_usize,
            EmbeddingQuant::F16 => 2_usize,
            EmbeddingQuant::F32 => 4_usize,
        };
        if bytes.is_empty() || !bytes.len().is_multiple_of(elem_bytes) {
            return Err(DbError::InvalidArgument(format!(
                "invalid quantized byte length {} for {quant}",
                bytes.len()
            )));
        }
        let dims = bytes.len() / elem_bytes;
        let mut decoded = vec![0.0_f32; dims];
        decode_embedding_bytes_into(quant, bytes, norm_scale, &mut decoded)?;
        self.upsert_vector(track_id, track_uuid, &decoded)
    }

    /// Removes `track_id` from the index in $O(1)$ time (via swap-remove), returning `true` if
    /// present.
    pub fn remove_track(&mut self, track_id: i64) -> bool {
        let Some(row_idx) = self.id_to_row.remove(&track_id) else {
            return false;
        };
        let removed_uuid = self.track_uuids[row_idx];
        self.uuid_to_row.remove(&removed_uuid);

        let last_idx = self.track_ids.len() - 1;
        if row_idx != last_idx {
            let moved_id = self.track_ids[last_idx];
            let moved_uuid = self.track_uuids[last_idx];
            self.track_ids[row_idx] = moved_id;
            self.track_uuids[row_idx] = moved_uuid;
            self.id_to_row.insert(moved_id, row_idx);
            self.uuid_to_row.insert(moved_uuid, row_idx);

            let dst_off = row_idx * self.stride;
            let src_off = last_idx * self.stride;
            self.data
                .copy_within(src_off..src_off + self.stride, dst_off);
        }

        self.track_ids.pop();
        self.track_uuids.pop();
        self.data.truncate(last_idx * self.stride);
        true
    }

    /// Returns the embedding model identifier (e.g. `"laion_clap_music_v1"`).
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Returns the structural [`EmbeddingScope`] represented by this matrix.
    #[must_use]
    pub const fn scope(&self) -> EmbeddingScope {
        self.scope
    }

    /// Returns the logical dimensionality (`D`, e.g. `512`).
    #[must_use]
    pub const fn dims(&self) -> usize {
        self.dims
    }

    /// Returns the number of indexed tracks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.track_ids.len()
    }

    /// Returns `true` if no tracks are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.track_ids.is_empty()
    }

    /// Returns `true` if `track_id` exists in this index.
    #[must_use]
    pub fn contains_track(&self, track_id: i64) -> bool {
        self.id_to_row.contains_key(&track_id)
    }

    /// Returns the L2-normalized embedding slice (`len == self.dims()`) for `track_id`.
    #[must_use]
    pub fn vector_for_track(&self, track_id: i64) -> Option<&[f32]> {
        let &row_idx = self.id_to_row.get(&track_id)?;
        let offset = row_idx * self.stride;
        Some(&self.data[offset..offset + self.dims])
    }

    /// Returns the L2-normalized embedding slice (`len == self.dims()`) for `track_uuid`.
    #[must_use]
    pub fn vector_for_uuid(&self, track_uuid: TrackId) -> Option<&[f32]> {
        let &row_idx = self.uuid_to_row.get(&track_uuid)?;
        let offset = row_idx * self.stride;
        Some(&self.data[offset..offset + self.dims])
    }

    /// Returns the 16-aligned padded row slice for internal $O(1)$ SIMD dot products.
    #[inline]
    fn padded_row_for_track(&self, track_id: i64) -> Option<&[f32]> {
        let &row_idx = self.id_to_row.get(&track_id)?;
        let offset = row_idx * self.stride;
        Some(&self.data[offset..offset + self.stride])
    }

    #[inline]
    fn padded_row_for_uuid(&self, track_uuid: TrackId) -> Option<&[f32]> {
        let &row_idx = self.uuid_to_row.get(&track_uuid)?;
        let offset = row_idx * self.stride;
        Some(&self.data[offset..offset + self.stride])
    }

    /// Computes $O(1)$ exact SIMD cosine similarity between `track_a` and `track_b` within this
    /// index's scope.
    #[must_use]
    pub fn cosine_between_tracks(&self, track_a: i64, track_b: i64) -> Option<f32> {
        let a = self.padded_row_for_track(track_a)?;
        let b = self.padded_row_for_track(track_b)?;
        Some(dot_product_simd_aligned(a, b))
    }

    /// Searches the entire index for the `top_k` tracks with highest exact cosine similarity to
    /// `query` (automatically L2-normalizing `query`).
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `query.len() != self.dims()` (when index is non-empty).
    pub fn search_by_vector(&self, query: &[f32], top_k: usize) -> Result<Vec<SimilarityHit>> {
        self.search_filtered(query, None, top_k)
    }

    /// Returns the `top_k` nearest neighbors of `seed_track_id` (excluding `seed_track_id` itself).
    ///
    /// # Errors
    /// Returns [`DbError::NotFound`] if `seed_track_id` is not present in this index.
    pub fn top_k_similar(&self, seed_track_id: i64, top_k: usize) -> Result<Vec<SimilarityHit>> {
        self.top_k_similar_filtered(seed_track_id, None, top_k)
    }

    /// Searches either the full index (`candidate_track_ids == None`) or strictly within the
    /// supplied `candidate_track_ids` allowlist (`Some(ids)`), returning up to `top_k` tracks
    /// sorted by descending cosine similarity (tie-broken by ascending `track_id`).
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `query.len() != self.dims()` when the index is non-empty.
    pub fn search_filtered(
        &self,
        query: &[f32],
        candidate_track_ids: Option<&[i64]>,
        top_k: usize,
    ) -> Result<Vec<SimilarityHit>> {
        if self.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        if query.len() != self.dims {
            return Err(DbError::InvalidArgument(format!(
                "query vector dimension mismatch: index expects {}, got {}",
                self.dims,
                query.len()
            )));
        }

        let mut normalized_query = vec![0.0_f32; self.stride];
        normalized_query[..self.dims].copy_from_slice(query);
        normalize_padded_row_in_place(&mut normalized_query, self.dims);

        Ok(self.scan_normalized_query(&normalized_query, candidate_track_ids, None, top_k))
    }

    /// Returns the `top_k` nearest neighbors of `seed_track_id` (excluding itself), optionally
    /// restricted to `candidate_track_ids`.
    ///
    /// # Errors
    /// Returns [`DbError::NotFound`] if `seed_track_id` is not present in this index.
    pub fn top_k_similar_filtered(
        &self,
        seed_track_id: i64,
        candidate_track_ids: Option<&[i64]>,
        top_k: usize,
    ) -> Result<Vec<SimilarityHit>> {
        let Some(seed_row) = self.padded_row_for_track(seed_track_id) else {
            return Err(DbError::NotFound(format!(
                "track {seed_track_id} has no '{}' embedding in model '{}'",
                self.scope, self.model_id
            )));
        };
        if top_k == 0 || self.len() <= 1 {
            return Ok(Vec::new());
        }
        Ok(self.scan_normalized_query(seed_row, candidate_track_ids, Some(seed_track_id), top_k))
    }

    #[allow(clippy::too_many_lines)]
    fn scan_normalized_query(
        &self,
        query_padded: &[f32],
        candidate_track_ids: Option<&[i64]>,
        exclude_track_id: Option<i64>,
        top_k: usize,
    ) -> Vec<SimilarityHit> {
        let started = Instant::now();
        let stride = self.stride;
        let k = top_k.min(self.track_ids.len());
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k.saturating_add(1));
        let mut threshold = f32::NEG_INFINITY;

        if let Some(candidates) = candidate_track_ids {
            // Pre-filtered fast path: score ONLY allowlisted tracks via O(1) id_to_row lookup.
            let mut seen_rows: Vec<usize> = Vec::with_capacity(candidates.len());
            for &tid in candidates {
                if exclude_track_id == Some(tid) {
                    continue;
                }
                if let Some(&row_idx) = self.id_to_row.get(&tid) {
                    seen_rows.push(row_idx);
                }
            }
            if seen_rows.len() > 1 {
                seen_rows.sort_unstable();
                seen_rows.dedup();
            }
            for row_idx in seen_rows {
                let offset = row_idx * stride;
                let score =
                    dot_product_simd_aligned(query_padded, &self.data[offset..offset + stride]);
                push_top_k(
                    &mut heap,
                    &mut threshold,
                    k,
                    score,
                    row_idx,
                    self.track_ids[row_idx],
                );
            }
        } else {
            // Full contiguous SIMD scan over all normalized rows.
            let exclude_row = exclude_track_id.and_then(|id| self.id_to_row.get(&id).copied());
            let n_rows = self.track_ids.len();
            let workers = if n_rows >= PARALLEL_SCAN_THRESHOLD_ROWS {
                parallel_worker_count(6)
            } else {
                1
            };

            if workers <= 1 {
                scan_slice_top_k(
                    query_padded,
                    &self.data,
                    &self.track_ids,
                    0,
                    stride,
                    exclude_row,
                    k,
                    &mut heap,
                    &mut threshold,
                );
            } else {
                let chunk_rows = n_rows.div_ceil(workers);
                let chunk_floats = chunk_rows * stride;
                let partial_heaps: Vec<BinaryHeap<HeapEntry>> = thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                    let mut iter = self.data.chunks(chunk_floats).enumerate();
                    let first_chunk = iter.next();

                    for (chunk_idx, slice) in iter {
                        let base_row = chunk_idx * chunk_rows;
                        let rows_in_chunk = slice.len() / stride;
                        let ids_slice = &self.track_ids[base_row..base_row + rows_in_chunk];
                        handles.push(scope.spawn(move || {
                            let mut local_heap = BinaryHeap::with_capacity(k.saturating_add(1));
                            let mut local_thresh = f32::NEG_INFINITY;
                            scan_slice_top_k(
                                query_padded,
                                slice,
                                ids_slice,
                                base_row,
                                stride,
                                exclude_row,
                                k,
                                &mut local_heap,
                                &mut local_thresh,
                            );
                            local_heap
                        }));
                    }

                    let mut results = Vec::with_capacity(workers);
                    if let Some((_, first_slice)) = first_chunk {
                        let rows_in_chunk = first_slice.len() / stride;
                        let ids_slice = &self.track_ids[..rows_in_chunk];
                        let mut local_heap = BinaryHeap::with_capacity(k.saturating_add(1));
                        let mut local_thresh = f32::NEG_INFINITY;
                        scan_slice_top_k(
                            query_padded,
                            first_slice,
                            ids_slice,
                            0,
                            stride,
                            exclude_row,
                            k,
                            &mut local_heap,
                            &mut local_thresh,
                        );
                        results.push(local_heap);
                    }
                    for handle in handles {
                        if let Ok(local_heap) = handle.join() {
                            results.push(local_heap);
                        }
                    }
                    results
                });

                for local_heap in partial_heaps {
                    for entry in local_heap {
                        push_top_k(
                            &mut heap,
                            &mut threshold,
                            k,
                            entry.score,
                            entry.row_idx,
                            entry.track_id,
                        );
                    }
                }
            }
        }

        let mut hits: Vec<SimilarityHit> = heap
            .into_iter()
            .map(|e| SimilarityHit {
                track_id: e.track_id,
                track_uuid: self.track_uuids[e.row_idx],
                score: e.score,
            })
            .collect();
        hits.sort_unstable_by(compare_hits_desc);

        tracing::debug!(
            model_id = %self.model_id,
            scope = self.scope.as_str(),
            indexed_rows = self.track_ids.len(),
            filtered = candidate_track_ids.is_some(),
            returned = hits.len(),
            elapsed_us = started.elapsed().as_micros(),
            "completed SIMD EmbeddingIndex cosine scan"
        );
        hits
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_slice_top_k(
    query_padded: &[f32],
    data_slice: &[f32],
    track_ids_slice: &[i64],
    base_row: usize,
    stride: usize,
    exclude_row: Option<usize>,
    k: usize,
    heap: &mut BinaryHeap<HeapEntry>,
    threshold: &mut f32,
) {
    for (local_idx, row_slice) in data_slice.chunks_exact(stride).enumerate() {
        let score = dot_product_simd_aligned(query_padded, row_slice);
        if heap.len() < k || score >= *threshold {
            let global_row = base_row + local_idx;
            if exclude_row != Some(global_row) {
                push_top_k(
                    heap,
                    threshold,
                    k,
                    score,
                    global_row,
                    track_ids_slice[local_idx],
                );
            }
        }
    }
}

type MixedDecodeItem = (i64, EmbeddingQuant, Vec<u8>, f32);

enum RawDecodePayload {
    F16Flat(Vec<u8>),
    Mixed(Vec<MixedDecodeItem>),
}

/// Compact `tracks.id -> raw UUID bytes` lookup table built via a single sequential PK scan of
/// `tracks` (~2 ms for 50k tracks) with zero per-row `String` allocations.
struct SortedTrackUuidTable {
    ids: Vec<i64>,
    fixed_uuids: Vec<[u8; 36]>,
    fallback: HashMap<i64, String, FastKeyBuildHasher>,
}

impl SortedTrackUuidTable {
    /// Looks up raw UUID bytes for `track_id` in $O(1)$ amortized time when scanning in ascending
    /// `track_id` order (via advancing `hint`), falling back to $O(\log N)$ binary search.
    fn lookup_into(
        &self,
        track_id: i64,
        hint: &mut usize,
        out_fixed: &mut Vec<[u8; 36]>,
        out_fallback: &mut Vec<(usize, String)>,
        local_idx: usize,
    ) -> Result<()> {
        let pos = if let Some(&hint_id) = self.ids.get(*hint)
            && hint_id == track_id
        {
            let p = *hint;
            *hint += 1;
            p
        } else {
            match self.ids.binary_search(&track_id) {
                Ok(p) => {
                    *hint = p + 1;
                    p
                }
                Err(_) => {
                    return Err(DbError::DataCorruption(format!(
                        "track_embeddings references missing tracks.id {track_id}"
                    )));
                }
            }
        };

        let fixed = self.fixed_uuids[pos];
        if fixed[0] != 0 {
            out_fixed.push(fixed);
        } else if let Some(fb) = self.fallback.get(&track_id) {
            out_fixed.push([0_u8; 36]);
            out_fallback.push((local_idx, fb.clone()));
        } else {
            return Err(DbError::DataCorruption(format!(
                "missing UUID bytes for track {track_id}"
            )));
        }
        Ok(())
    }
}

fn load_sorted_track_uuid_table(
    conn: &Connection,
    expected_rows: usize,
) -> Result<SortedTrackUuidTable> {
    let mut ids = Vec::with_capacity(expected_rows);
    let mut fixed_uuids = Vec::with_capacity(expected_rows);
    let mut fallback = HashMap::with_hasher(FastKeyBuildHasher);

    // `id` is `INTEGER PRIMARY KEY`, so SQLite scans `tracks` in strictly ascending `id` order.
    let mut stmt = conn.prepare("SELECT id, uuid FROM tracks")?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let uuid_str = row
            .get_ref(1)?
            .as_str()
            .map_err(|err| DbError::DataCorruption(format!("invalid tracks.uuid column: {err}")))?;
        ids.push(id);
        if let Ok(fixed) = <[u8; 36]>::try_from(uuid_str.as_bytes())
            && fixed[0] != 0
        {
            fixed_uuids.push(fixed);
        } else {
            fixed_uuids.push([0_u8; 36]);
            fallback.insert(id, uuid_str.to_owned());
        }
    }
    Ok(SortedTrackUuidTable {
        ids,
        fixed_uuids,
        fallback,
    })
}

struct HydrateWorkBatch<'a> {
    payload: RawDecodePayload,
    /// Packed fixed-size 36-byte ASCII hyphenated UUIDs (recycled across batches).
    raw_uuid_fixed: Vec<[u8; 36]>,
    /// Rare fallback for non-36-byte UUID text representations.
    raw_uuid_fallback: Vec<(usize, String)>,
    dst_f32: &'a mut [f32],
    row_count: usize,
    base_row: usize,
}

struct RecycledBatchBuffers {
    f16_flat: Vec<u8>,
    raw_uuid_fixed: Vec<[u8; 36]>,
}

#[allow(clippy::too_many_arguments)]
fn hydrate_rows_serial(
    rows: &mut rusqlite::Rows<'_>,
    model_id: &str,
    scope_str: &str,
    dims: usize,
    stride: usize,
    lut: &[f32; 65_536],
    track_ids: &mut Vec<i64>,
    track_uuids: &mut Vec<TrackId>,
    id_to_row: &mut HashMap<i64, usize, FastKeyBuildHasher>,
    uuid_to_row: &mut HashMap<TrackId, usize, FastKeyBuildHasher>,
    data: &mut Vec<f32>,
) -> Result<usize> {
    let mut row_idx = 0_usize;
    while let Some(row) = rows.next()? {
        let track_id: i64 = row.get(0)?;
        let uuid_str = row
            .get_ref(1)?
            .as_str()
            .map_err(|err| DbError::DataCorruption(format!("invalid tracks.uuid column: {err}")))?;
        let track_uuid = TrackId::from_str(uuid_str).map_err(|err| {
            DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
        })?;
        let row_dims_raw: i64 = row.get(2)?;
        let row_dims = usize::try_from(row_dims_raw)
            .map_err(|_| corrupt_int("track_embeddings.dims", row_dims_raw))?;
        if row_dims != dims {
            return Err(DbError::DataCorruption(format!(
                "inconsistent embedding dims for model '{model_id}' scope '{scope_str}': \
                 expected {dims}, got {row_dims} on track {track_id}"
            )));
        }

        let quant_str = row.get_ref(3)?.as_str().map_err(|err| {
            DbError::DataCorruption(format!("invalid track_embeddings.quant column: {err}"))
        })?;
        let blob = row.get_ref(4)?.as_blob().map_err(|err| {
            DbError::DataCorruption(format!("invalid track_embeddings.vector column: {err}"))
        })?;
        let norm_scale_f64: f64 = row.get(5)?;
        #[allow(clippy::cast_possible_truncation)]
        let norm_scale = norm_scale_f64 as f32;

        let offset = row_idx.saturating_mul(stride);
        if offset + stride > data.len() {
            data.resize(offset + stride, 0.0);
        }
        let row_buf = &mut data[offset..offset + stride];

        if quant_str == "f16" {
            let expected_bytes = dims.saturating_mul(2);
            if blob.len() != expected_bytes {
                return Err(DbError::DataCorruption(format!(
                    "track {track_id} f16 vector byte length mismatch: expected {expected_bytes}, got {}",
                    blob.len()
                )));
            }
            decode_f16_and_normalize_padded(blob, row_buf, dims, lut);
        } else {
            let quant = EmbeddingQuant::from_str(quant_str)?;
            decode_embedding_bytes_into(quant, blob, norm_scale, &mut row_buf[..dims])?;
            normalize_padded_row_in_place(row_buf, dims);
        }

        track_ids.push(track_id);
        track_uuids.push(track_uuid);
        id_to_row.insert(track_id, row_idx);
        uuid_to_row.insert(track_uuid, row_idx);
        row_idx += 1;
    }
    Ok(row_idx)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn hydrate_rows_pipelined(
    rows: &mut rusqlite::Rows<'_>,
    uuid_table: &SortedTrackUuidTable,
    model_id: &str,
    scope_str: &str,
    dims: usize,
    stride: usize,
    lut: &[f32; 65_536],
    track_ids: &mut Vec<i64>,
    track_uuids: &mut Vec<TrackId>,
    id_to_row: &mut HashMap<i64, usize, FastKeyBuildHasher>,
    uuid_to_row: &mut HashMap<TrackId, usize, FastKeyBuildHasher>,
    data: &mut [f32],
) -> Result<usize> {
    let f16_row_bytes = dims.saturating_mul(2);
    let max_rows = data.len() / stride;
    let workers = parallel_worker_count(6);
    let batch_floats = HYDRATE_PIPELINE_BATCH_ROWS * stride;
    let pool_size = workers.saturating_mul(2).max(4);

    // Pre-allocate recycled staging buffers (<1 MB each to stay off macOS mmap/munmap path!).
    let (recycle_tx, recycle_rx) = mpsc::sync_channel::<RecycledBatchBuffers>(pool_size);
    for _ in 0..pool_size {
        let _ = recycle_tx.send(RecycledBatchBuffers {
            f16_flat: Vec::with_capacity(HYDRATE_PIPELINE_BATCH_ROWS * f16_row_bytes),
            raw_uuid_fixed: Vec::with_capacity(HYDRATE_PIPELINE_BATCH_ROWS),
        });
    }

    let mut worker_errors: Vec<DbError> = Vec::new();
    let mut parsed_uuid_batches: Vec<(usize, Vec<TrackId>)> = Vec::new();
    let mut total_rows = 0_usize;

    thread::scope(|scope| -> Result<()> {
        let mut senders = Vec::with_capacity(workers);
        let mut handles = Vec::with_capacity(workers);

        for _ in 0..workers {
            let (tx, rx) = mpsc::sync_channel::<HydrateWorkBatch<'_>>(2);
            let r_tx = recycle_tx.clone();
            senders.push(tx);
            handles.push(scope.spawn(move || -> Result<Vec<(usize, Vec<TrackId>)>> {
                let mut local_uuids = Vec::new();
                while let Ok(batch) = rx.recv() {
                    let recycled_f16 = match batch.payload {
                        RawDecodePayload::F16Flat(bytes) => {
                            for i in 0..batch.row_count {
                                let b_off = i * f16_row_bytes;
                                let d_off = i * stride;
                                decode_f16_and_normalize_padded(
                                    &bytes[b_off..b_off + f16_row_bytes],
                                    &mut batch.dst_f32[d_off..d_off + stride],
                                    dims,
                                    lut,
                                );
                            }
                            bytes
                        }
                        RawDecodePayload::Mixed(items) => {
                            for (i, (_, quant, bytes, norm_scale)) in items.into_iter().enumerate()
                            {
                                let d_off = i * stride;
                                let row_buf = &mut batch.dst_f32[d_off..d_off + stride];
                                if quant == EmbeddingQuant::F16 {
                                    decode_f16_and_normalize_padded(&bytes, row_buf, dims, lut);
                                } else {
                                    decode_embedding_bytes_into(
                                        quant,
                                        &bytes,
                                        norm_scale,
                                        &mut row_buf[..dims],
                                    )?;
                                    normalize_padded_row_in_place(row_buf, dims);
                                }
                            }
                            Vec::with_capacity(HYDRATE_PIPELINE_BATCH_ROWS * f16_row_bytes)
                        }
                    };

                    let mut uuids = Vec::with_capacity(batch.row_count);
                    let mut fallback_cursor = 0_usize;
                    for (local_i, fixed) in batch.raw_uuid_fixed.iter().enumerate() {
                        let parsed = if let Some((fb_idx, fb_str)) =
                            batch.raw_uuid_fallback.get(fallback_cursor)
                            && *fb_idx == local_i
                        {
                            fallback_cursor += 1;
                            TrackId::from_str(fb_str).map_err(|err| {
                                DbError::DataCorruption(format!(
                                    "invalid track UUID '{fb_str}': {err}"
                                ))
                            })?
                        } else {
                            let s = std::str::from_utf8(fixed).map_err(|err| {
                                DbError::DataCorruption(format!("non-UTF-8 track UUID: {err}"))
                            })?;
                            TrackId::from_str(s).map_err(|err| {
                                DbError::DataCorruption(format!("invalid track UUID '{s}': {err}"))
                            })?
                        };
                        uuids.push(parsed);
                    }
                    local_uuids.push((batch.base_row, uuids));

                    let _ = r_tx.try_send(RecycledBatchBuffers {
                        f16_flat: recycled_f16,
                        raw_uuid_fixed: batch.raw_uuid_fixed,
                    });
                }
                Ok(local_uuids)
            }));
        }
        drop(recycle_tx);

        let mut data_chunks = data.chunks_mut(batch_floats);
        let mut next_worker = 0_usize;
        let mut uuid_hint = 0_usize;
        let mut read_err: Option<DbError> = None;

        'outer: while total_rows < max_rows {
            let Some(dst_chunk) = data_chunks.next() else {
                break;
            };
            let cap_rows = (dst_chunk.len() / stride).min(HYDRATE_PIPELINE_BATCH_ROWS);
            let base_row = total_rows;
            let mut bufs = recycle_rx.recv().unwrap_or_else(|_| RecycledBatchBuffers {
                f16_flat: Vec::with_capacity(cap_rows * f16_row_bytes),
                raw_uuid_fixed: Vec::with_capacity(cap_rows),
            });
            bufs.f16_flat.clear();
            bufs.raw_uuid_fixed.clear();
            let mut raw_uuid_fallback: Vec<(usize, String)> = Vec::new();
            let mut mixed: Option<Vec<MixedDecodeItem>> = None;
            let mut batch_count = 0_usize;

            while batch_count < cap_rows {
                let row_opt = match rows.next() {
                    Ok(r) => r,
                    Err(e) => {
                        read_err = Some(DbError::from(e));
                        break 'outer;
                    }
                };
                let Some(row) = row_opt else {
                    break;
                };

                let parse_res: Result<()> = (|| {
                    let track_id: i64 = row.get(0)?;
                    let row_dims_raw: i64 = row.get(1)?;
                    let row_dims = usize::try_from(row_dims_raw)
                        .map_err(|_| corrupt_int("track_embeddings.dims", row_dims_raw))?;
                    if row_dims != dims {
                        return Err(DbError::DataCorruption(format!(
                            "inconsistent embedding dims for model '{model_id}' scope '{scope_str}': \
                             expected {dims}, got {row_dims} on track {track_id}"
                        )));
                    }
                    let quant_str = row.get_ref(2)?.as_str().map_err(|err| {
                        DbError::DataCorruption(format!(
                            "invalid track_embeddings.quant column: {err}"
                        ))
                    })?;
                    let blob = row.get_ref(3)?.as_blob().map_err(|err| {
                        DbError::DataCorruption(format!(
                            "invalid track_embeddings.vector column: {err}"
                        ))
                    })?;

                    if mixed.is_none() && quant_str == "f16" {
                        if blob.len() != f16_row_bytes {
                            return Err(DbError::DataCorruption(format!(
                                "track {track_id} f16 vector byte length mismatch: expected {f16_row_bytes}, got {}",
                                blob.len()
                            )));
                        }
                        bufs.f16_flat.extend_from_slice(blob);
                    } else {
                        let list = mixed.get_or_insert_with(|| {
                            let mut upgraded = Vec::with_capacity(cap_rows);
                            for prev_i in 0..batch_count {
                                let off = prev_i * f16_row_bytes;
                                upgraded.push((
                                    track_ids[base_row + prev_i],
                                    EmbeddingQuant::F16,
                                    bufs.f16_flat[off..off + f16_row_bytes].to_vec(),
                                    1.0_f32,
                                ));
                            }
                            bufs.f16_flat.clear();
                            upgraded
                        });
                        let quant = EmbeddingQuant::from_str(quant_str)?;
                        let norm_scale_f64: f64 = row.get(4)?;
                        #[allow(clippy::cast_possible_truncation)]
                        let norm_scale = norm_scale_f64 as f32;
                        list.push((track_id, quant, blob.to_vec(), norm_scale));
                    }

                    uuid_table.lookup_into(
                        track_id,
                        &mut uuid_hint,
                        &mut bufs.raw_uuid_fixed,
                        &mut raw_uuid_fallback,
                        batch_count,
                    )?;
                    let row_idx = base_row + batch_count;
                    track_ids.push(track_id);
                    id_to_row.insert(track_id, row_idx);
                    batch_count += 1;
                    Ok(())
                })();

                if let Err(err) = parse_res {
                    read_err = Some(err);
                    break 'outer;
                }
            }

            if batch_count == 0 {
                break;
            }
            total_rows += batch_count;
            let payload = match mixed {
                Some(items) => RawDecodePayload::Mixed(items),
                None => RawDecodePayload::F16Flat(bufs.f16_flat),
            };
            let work = HydrateWorkBatch {
                payload,
                raw_uuid_fixed: bufs.raw_uuid_fixed,
                raw_uuid_fallback,
                dst_f32: &mut dst_chunk[..batch_count * stride],
                row_count: batch_count,
                base_row,
            };
            let _ = senders[next_worker].send(work);
            next_worker = (next_worker + 1) % workers;
        }

        drop(senders);

        for handle in handles {
            match handle.join() {
                Ok(Ok(batches)) => parsed_uuid_batches.extend(batches),
                Ok(Err(e)) => worker_errors.push(e),
                Err(_) => worker_errors.push(DbError::WriterUnavailable(
                    "hydration worker thread panicked".to_owned(),
                )),
            }
        }

        if let Some(err) = read_err {
            return Err(err);
        }
        Ok(())
    })?;

    if let Some(err) = worker_errors.into_iter().next() {
        return Err(err);
    }

    parsed_uuid_batches.sort_unstable_by_key(|(base_row, _)| *base_row);
    for (_, batch_uuids) in parsed_uuid_batches {
        for uuid in batch_uuids {
            let idx = track_uuids.len();
            track_uuids.push(uuid);
            uuid_to_row.insert(uuid, idx);
        }
    }

    Ok(total_rows)
}

#[inline]
fn push_top_k(
    heap: &mut BinaryHeap<HeapEntry>,
    threshold: &mut f32,
    k: usize,
    score: f32,
    row_idx: usize,
    track_id: i64,
) {
    if heap.len() < k {
        heap.push(HeapEntry {
            score,
            row_idx,
            track_id,
        });
        if heap.len() == k
            && let Some(min_entry) = heap.peek()
        {
            *threshold = min_entry.score;
        }
    } else if score >= *threshold {
        let candidate = HeapEntry {
            score,
            row_idx,
            track_id,
        };
        if let Some(min_entry) = heap.peek()
            && candidate < *min_entry
        {
            let _ = heap.pop();
            heap.push(candidate);
            if let Some(next_min) = heap.peek() {
                *threshold = next_min.score;
            }
        }
    }
}

/// Multi-scope in-RAM vector embedding store holding [`EmbeddingIndex`] matrices across
/// [`EmbeddingScope`]s (`Track`, `Intro`, `Body`, `Breakdown`, `Outro`) for a single model.
///
/// Supports $O(1)$ [`Self::cross_scope_similarity`] (e.g. `outro(A) ↔ intro(B)` for DJ transition
/// scoring and Vibe-Pivot candidate ranking).
#[derive(Debug, Clone)]
pub struct MultiScopeEmbeddingIndex {
    model_id: String,
    scopes: [Option<EmbeddingIndex>; EMBEDDING_SCOPE_COUNT],
}

impl MultiScopeEmbeddingIndex {
    /// All canonical [`EmbeddingScope`] variants in slot order.
    pub const ALL_SCOPES: [EmbeddingScope; EMBEDDING_SCOPE_COUNT] = [
        EmbeddingScope::Track,
        EmbeddingScope::Intro,
        EmbeddingScope::Body,
        EmbeddingScope::Breakdown,
        EmbeddingScope::Outro,
    ];

    /// Creates an empty multi-scope store for `model_id`.
    #[must_use]
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            scopes: [None, None, None, None, None],
        }
    }

    /// Hydrates all five scopes (`Track`, `Intro`, `Body`, `Breakdown`, `Outro`) for `model_id`
    /// from [`LibraryDb`]. Scopes with zero rows are stored as empty indices.
    ///
    /// # Errors
    /// Returns [`DbError`] if hydration of any scope fails.
    pub fn hydrate_all_from_db(db: &LibraryDb, model_id: &str) -> Result<Self> {
        Self::hydrate_scopes_from_db(db, model_id, &Self::ALL_SCOPES)
    }

    /// Hydrates the requested `scopes` for `model_id` from [`LibraryDb`].
    ///
    /// # Errors
    /// Returns [`DbError`] if hydration of any scope fails.
    pub fn hydrate_scopes_from_db(
        db: &LibraryDb,
        model_id: &str,
        scopes: &[EmbeddingScope],
    ) -> Result<Self> {
        db.with_reader(|conn| Self::hydrate_scopes_from_conn(conn, model_id, scopes))
    }

    /// Hydrates the requested `scopes` for `model_id` directly from a `rusqlite::Connection`.
    ///
    /// # Errors
    /// Returns [`DbError`] if hydration of any scope fails.
    pub fn hydrate_scopes_from_conn(
        conn: &Connection,
        model_id: &str,
        scopes: &[EmbeddingScope],
    ) -> Result<Self> {
        let mut store = Self::new(model_id);
        for &scope in scopes {
            let idx = EmbeddingIndex::hydrate_from_conn(conn, model_id, scope)?;
            store.scopes[scope_slot(scope)] = Some(idx);
        }
        Ok(store)
    }

    /// Inserts or replaces the [`EmbeddingIndex`] for its scope.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `index.model_id() != self.model_id()`.
    pub fn insert_scope(&mut self, index: EmbeddingIndex) -> Result<()> {
        if index.model_id() != self.model_id {
            return Err(DbError::InvalidArgument(format!(
                "MultiScopeEmbeddingIndex model mismatch: expected '{}', got '{}'",
                self.model_id,
                index.model_id()
            )));
        }
        let slot = scope_slot(index.scope());
        self.scopes[slot] = Some(index);
        Ok(())
    }

    /// Returns the model identifier owned by this multi-scope store.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Borrows the [`EmbeddingIndex`] for `scope`, if hydrated/inserted.
    #[must_use]
    pub fn scope(&self, scope: EmbeddingScope) -> Option<&EmbeddingIndex> {
        self.scopes[scope_slot(scope)].as_ref()
    }

    /// Mutably borrows the [`EmbeddingIndex`] for `scope`, if hydrated/inserted.
    #[must_use]
    pub fn scope_mut(&mut self, scope: EmbeddingScope) -> Option<&mut EmbeddingIndex> {
        self.scopes[scope_slot(scope)].as_mut()
    }

    /// Computes $O(1)$ exact SIMD cosine similarity between `(track_a, scope_a)` and
    /// `(track_b, scope_b)` (e.g., `EmbeddingScope::Outro` of outgoing track A vs.
    /// `EmbeddingScope::Intro` of incoming track B).
    ///
    /// Returns `None` if either scope or track is missing or if dimensionalities differ.
    #[must_use]
    pub fn cross_scope_similarity(
        &self,
        track_a: i64,
        scope_a: EmbeddingScope,
        track_b: i64,
        scope_b: EmbeddingScope,
    ) -> Option<f32> {
        let idx_a = self.scope(scope_a)?;
        let idx_b = self.scope(scope_b)?;
        if idx_a.dims() == 0 || idx_a.dims() != idx_b.dims() {
            return None;
        }
        let row_a = idx_a.padded_row_for_track(track_a)?;
        let row_b = idx_b.padded_row_for_track(track_b)?;
        Some(dot_product_simd_aligned(row_a, row_b))
    }

    /// Computes $O(1)$ exact SIMD cross-scope similarity keyed by portable [`TrackId`] UUIDs.
    #[must_use]
    pub fn cross_scope_similarity_by_uuid(
        &self,
        track_a: TrackId,
        scope_a: EmbeddingScope,
        track_b: TrackId,
        scope_b: EmbeddingScope,
    ) -> Option<f32> {
        let idx_a = self.scope(scope_a)?;
        let idx_b = self.scope(scope_b)?;
        if idx_a.dims() == 0 || idx_a.dims() != idx_b.dims() {
            return None;
        }
        let row_a = idx_a.padded_row_for_uuid(track_a)?;
        let row_b = idx_b.padded_row_for_uuid(track_b)?;
        Some(dot_product_simd_aligned(row_a, row_b))
    }

    /// Convenience helper computing $O(1)$ `outro(track_a) ↔ intro(track_b)` transition similarity.
    #[must_use]
    pub fn outro_to_intro_similarity(&self, track_a: i64, track_b: i64) -> Option<f32> {
        self.cross_scope_similarity(
            track_a,
            EmbeddingScope::Outro,
            track_b,
            EmbeddingScope::Intro,
        )
    }
}
