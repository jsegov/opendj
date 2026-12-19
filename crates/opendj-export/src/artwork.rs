//! Fast in-RAM artwork decoding and resizing for Pioneer CDJ/XDJ USB export.
//!
//! Legacy `DeviceSQL` (`export.pdb` `DJDBIMAGE`) expects two RGB JPEG thumbnails per unique
//! artwork ID mapped to `/PIONEER/Artwork/%05d/` where `bucket = (id / 20) + 1`:
//! - `a<id>.jpg`: `80×80` small thumbnail
//! - `a<id>_m.jpg`: `240×240` medium thumbnail
//!
//! Redundant `b<id>` Device Library Plus duplicates are intentionally skipped.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::imageops::{FilterType, resize};
use image::{ExtendedColorType, ImageReader};
use opendj_db::ArtworkRecord;
use opendj_formats::paths::{legacy_artwork_medium_path, legacy_artwork_path};
use xxhash_rust::xxh64::xxh64;

use crate::error::{ExportError, Result};
use crate::writer::write_bytes_atomic;

/// Small CDJ thumbnail dimension (`80×80`, written as `a<id>.jpg`).
pub const ARTWORK_SMALL_DIM: u32 = 80;

/// Medium CDJ thumbnail dimension (`240×240`, written as `a<id>_m.jpg`).
pub const ARTWORK_MEDIUM_DIM: u32 = 240;

/// Maximum pixel dimension (width or height) stored in the local `artwork_cache/` JPEG cache.
///
/// `480 px` is 2× Pioneer's `240×240` USB export medium thumbnail (and crisp at 2× Retina in the
/// desktop UI) while reducing typical 1.5–4 MiB raw Beatport/AIFF covers to ~15–35 KiB.
pub const ARTWORK_CACHE_MAX_DIM: u32 = 480;

/// Directory name used for externalized artwork thumbnails alongside `anlz_cache/`.
pub const ARTWORK_CACHE_DIR_NAME: &str = "artwork_cache";

/// JPEG compression quality (`1..=100`) balancing visual sharpness and compact FAT32 writes.
pub const ARTWORK_JPEG_QUALITY: u8 = 85;

/// Metadata describing an externalized artwork thumbnail stored in `artwork_cache/`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedArtwork {
    /// Stable hex content hash matching `artwork.hash`.
    pub hash: String,
    /// MIME type of the cached file (`"image/jpeg"` for transcoded thumbnails, or original MIME on
    /// decode fallback).
    pub mime_type: String,
    /// On-disk path to the cached thumbnail file.
    pub local_path: PathBuf,
    /// Cached thumbnail width in pixels (`0` if decoding failed and raw bytes were preserved).
    pub width: u32,
    /// Cached thumbnail height in pixels (`0` if decoding failed and raw bytes were preserved).
    pub height: u32,
    /// File size on disk in bytes.
    pub file_bytes: u64,
}

/// Returns the default `artwork_cache` directory adjacent to a local ANLZ cache directory.
#[must_use]
pub fn artwork_cache_dir_for_anlz(anlz_cache_dir: &Path) -> PathBuf {
    anlz_cache_dir
        .parent()
        .unwrap_or(anlz_cache_dir)
        .join(ARTWORK_CACHE_DIR_NAME)
}

/// Decodes embedded cover artwork, downscales it to at most [`ARTWORK_CACHE_MAX_DIM`] on its
/// longest edge (preserving aspect ratio), encodes it as baseline RGB JPEG (`quality = 85`), and
/// stores it at `<artwork_cache_dir>/<hash[0..2]>/<hash>.jpg`.
///
/// If the sharded JPEG already exists on disk, its dimensions are read from the header without
/// re-decoding or rewriting (O(1) deduplication across album tracks). If the input bytes cannot be
/// decoded as an image, the raw bytes are written to `<hash>.bin` so track ingestion never fails
/// and `SQLite` stays free of multi-megabyte blobs.
///
/// # Errors
/// Returns [`ExportError::Io`] if creating cache directories or writing the file fails, or
/// [`ExportError::Image`] if JPEG encoding fails.
pub fn cache_artwork_thumbnail(
    artwork_cache_dir: &Path,
    hash: &str,
    raw_bytes: &[u8],
    raw_mime: &str,
) -> Result<CachedArtwork> {
    let safe_hash = sanitize_artwork_hash(hash, raw_bytes);
    let shard = &safe_hash[..safe_hash.len().min(2)];
    let shard_dir = artwork_cache_dir.join(shard);
    fs::create_dir_all(&shard_dir)?;

    let jpeg_path = shard_dir.join(format!("{safe_hash}.jpg"));
    if jpeg_path.is_file()
        && let Ok(meta) = fs::metadata(&jpeg_path)
        && meta.len() > 0
        && let Ok(reader) = ImageReader::open(&jpeg_path)
        && let Ok(reader) = reader.with_guessed_format()
        && let Ok((width, height)) = reader.into_dimensions()
    {
        return Ok(CachedArtwork {
            hash: safe_hash,
            mime_type: "image/jpeg".to_owned(),
            local_path: jpeg_path,
            width,
            height,
            file_bytes: meta.len(),
        });
    }

    let decoded = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .ok()
        .and_then(|reader| reader.decode().ok());

    if let Some(img) = decoded {
        let rgb = img.to_rgb8();
        let (src_w, src_h) = (rgb.width(), rgb.height());
        let (dst_w, dst_h) = bounded_dimensions(src_w, src_h, ARTWORK_CACHE_MAX_DIM);
        let resized = if dst_w == src_w && dst_h == src_h {
            rgb
        } else {
            resize(&rgb, dst_w, dst_h, FilterType::Triangle)
        };
        let jpeg_bytes = encode_rgb8_jpeg(resized.as_raw(), dst_w, dst_h)?;
        let file_bytes = write_bytes_atomic(&jpeg_path, &jpeg_bytes)?;
        return Ok(CachedArtwork {
            hash: safe_hash,
            mime_type: "image/jpeg".to_owned(),
            local_path: jpeg_path,
            width: dst_w,
            height: dst_h,
            file_bytes,
        });
    }

    // Fallback for unreadable/exotic embedded image payloads: still keep bytes out of SQLite.
    let bin_path = shard_dir.join(format!("{safe_hash}.bin"));
    let file_bytes = if let Ok(meta) = fs::metadata(&bin_path)
        && meta.len() > 0
    {
        meta.len()
    } else {
        write_bytes_atomic(&bin_path, raw_bytes)?
    };
    let mime_type = if raw_mime.trim().is_empty() {
        "application/octet-stream".to_owned()
    } else {
        raw_mime.to_owned()
    };

    Ok(CachedArtwork {
        hash: safe_hash,
        mime_type,
        local_path: bin_path,
        width: 0,
        height: 0,
        file_bytes,
    })
}

#[must_use]
fn sanitize_artwork_hash(hash: &str, raw_bytes: &[u8]) -> String {
    let trimmed = hash.trim();
    if !trimmed.is_empty()
        && trimmed.len() <= 64
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        trimmed.to_ascii_lowercase()
    } else {
        format!("{:016x}", xxh64(raw_bytes, 0))
    }
}

#[must_use]
fn bounded_dimensions(src_w: u32, src_h: u32, max_dim: u32) -> (u32, u32) {
    let w = src_w.max(1);
    let h = src_h.max(1);
    let limit = max_dim.max(1);
    if w <= limit && h <= limit {
        return (w, h);
    }
    if w >= h {
        let scaled_h = u64::from(h)
            .saturating_mul(u64::from(limit))
            .saturating_add(u64::from(w) / 2)
            / u64::from(w);
        let dst_h = u32::try_from(scaled_h).unwrap_or(limit).clamp(1, limit);
        (limit, dst_h)
    } else {
        let scaled_w = u64::from(w)
            .saturating_mul(u64::from(limit))
            .saturating_add(u64::from(h) / 2)
            / u64::from(h);
        let dst_w = u32::try_from(scaled_w).unwrap_or(limit).clamp(1, limit);
        (dst_w, limit)
    }
}

/// Ready-to-write JPEG thumbnail pair for a single deduplicated artwork ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedArtwork {
    /// Assigned 1-based `DJDBIMAGE.id`.
    pub artwork_id: u32,
    /// Drive-relative small path `"/PIONEER/Artwork/%05d/a<id>.jpg"`.
    pub small_path: String,
    /// Drive-relative medium path `"/PIONEER/Artwork/%05d/a<id>_m.jpg"`.
    pub medium_path: String,
    /// Encoded `80×80` baseline RGB JPEG bytes.
    pub small_jpeg: Vec<u8>,
    /// Encoded `240×240` baseline RGB JPEG bytes.
    pub medium_jpeg: Vec<u8>,
}

/// Loads raw image bytes from an [`ArtworkRecord`] (preferring inline SQLite bytes, falling back
/// to `local_path` on disk).
///
/// # Errors
/// Returns [`ExportError::Image`] if neither inline bytes nor a readable file path is available.
pub fn load_artwork_bytes(record: &ArtworkRecord) -> Result<Vec<u8>> {
    if let Some(bytes) = &record.bytes
        && !bytes.is_empty()
    {
        return Ok(bytes.clone());
    }
    if let Some(path) = &record.local_path {
        return fs::read(path).map_err(|err| {
            ExportError::Image(format!("failed to read artwork file '{path}': {err}"))
        });
    }
    Err(ExportError::Image(format!(
        "artwork record {} has neither inline bytes nor local_path",
        record.id
    )))
}

/// Decodes raw JPEG/PNG image bytes in RAM and produces Pioneer-compliant `80×80` and `240×240`
/// baseline RGB JPEGs.
///
/// # Errors
/// Returns [`ExportError::Image`] if decoding or JPEG encoding fails.
pub fn resize_artwork_pair(raw_bytes: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let reader = ImageReader::new(Cursor::new(raw_bytes))
        .with_guessed_format()
        .map_err(|err| ExportError::Image(format!("failed to inspect image header: {err}")))?;

    let decoded = reader
        .decode()
        .map_err(|err| ExportError::Image(format!("failed to decode artwork image: {err}")))?;
    let rgb = decoded.to_rgb8();

    // Compute 240×240 first, then downsample 240×240 -> 80×80 (exact 3:1 integer box/triangle ratio)
    // to reduce work on large (e.g. 1500×1500) cover images.
    let medium_img = if rgb.width() == ARTWORK_MEDIUM_DIM && rgb.height() == ARTWORK_MEDIUM_DIM {
        rgb
    } else {
        resize(
            &rgb,
            ARTWORK_MEDIUM_DIM,
            ARTWORK_MEDIUM_DIM,
            FilterType::Triangle,
        )
    };

    let small_img = resize(
        &medium_img,
        ARTWORK_SMALL_DIM,
        ARTWORK_SMALL_DIM,
        FilterType::Triangle,
    );

    let small_jpeg = encode_rgb8_jpeg(small_img.as_raw(), ARTWORK_SMALL_DIM, ARTWORK_SMALL_DIM)?;
    let medium_jpeg =
        encode_rgb8_jpeg(medium_img.as_raw(), ARTWORK_MEDIUM_DIM, ARTWORK_MEDIUM_DIM)?;

    Ok((small_jpeg, medium_jpeg))
}

/// Prepares a [`PreparedArtwork`] payload (paths + `80×80` & `240×240` JPEGs) for `artwork_id`.
///
/// # Errors
/// Returns [`ExportError::Image`] if loading, decoding, or JPEG encoding fails.
pub fn prepare_artwork(artwork_id: u32, record: &ArtworkRecord) -> Result<PreparedArtwork> {
    let raw = load_artwork_bytes(record)?;
    let (small_jpeg, medium_jpeg) = resize_artwork_pair(&raw)?;
    Ok(PreparedArtwork {
        artwork_id,
        small_path: legacy_artwork_path(artwork_id),
        medium_path: legacy_artwork_medium_path(artwork_id),
        small_jpeg,
        medium_jpeg,
    })
}

fn encode_rgb8_jpeg(pixels: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let est_cap = usize::try_from(width.saturating_mul(height)).unwrap_or(8_192) / 3 + 512;
    let mut out = Vec::with_capacity(est_cap);
    let mut encoder = JpegEncoder::new_with_quality(&mut out, ARTWORK_JPEG_QUALITY);
    encoder
        .encode(pixels, width, height, ExtendedColorType::Rgb8)
        .map_err(|err| ExportError::Image(format!("JPEG encode failed: {err}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use image::{ImageFormat, Rgb, RgbImage};

    use super::*;

    fn synthetic_png_bytes(w: u32, h: u32) -> Vec<u8> {
        let mut img = RgbImage::new(w, h);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *pixel = Rgb([(x % 256) as u8, (y % 256) as u8, 0x88]);
            }
        }
        let mut buf = Cursor::new(Vec::new());
        let res = img.write_to(&mut buf, ImageFormat::Png);
        assert!(res.is_ok());
        buf.into_inner()
    }

    #[test]
    fn resize_artwork_pair_produces_exact_80_and_240_jpegs() {
        let png = synthetic_png_bytes(600, 400);
        let pair = resize_artwork_pair(&png);
        assert!(pair.is_ok());
        if let Ok((small, medium)) = pair {
            // Verify JPEG SOI marker (0xFF 0xD8).
            assert!(small.starts_with(&[0xFF, 0xD8]));
            assert!(medium.starts_with(&[0xFF, 0xD8]));

            let dec_small = ImageReader::new(Cursor::new(&small))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.decode().ok());
            assert!(dec_small.is_some());
            if let Some(img) = dec_small {
                assert_eq!(img.width(), ARTWORK_SMALL_DIM);
                assert_eq!(img.height(), ARTWORK_SMALL_DIM);
            }

            let dec_med = ImageReader::new(Cursor::new(&medium))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.decode().ok());
            assert!(dec_med.is_some());
            if let Some(img) = dec_med {
                assert_eq!(img.width(), ARTWORK_MEDIUM_DIM);
                assert_eq!(img.height(), ARTWORK_MEDIUM_DIM);
            }
        }
    }

    #[test]
    fn prepare_artwork_maps_bucket_paths_correctly() {
        let png = synthetic_png_bytes(240, 240);
        let rec = ArtworkRecord {
            id: 7,
            hash: "deadbeef".to_owned(),
            mime_type: "image/png".to_owned(),
            bytes: Some(png),
            local_path: None,
            width: 240,
            height: 240,
            created_at: 0,
        };

        let prep = prepare_artwork(20, &rec);
        assert!(prep.is_ok());
        if let Ok(art) = prep {
            assert_eq!(art.artwork_id, 20);
            assert_eq!(art.small_path, "/PIONEER/Artwork/00002/a20.jpg");
            assert_eq!(art.medium_path, "/PIONEER/Artwork/00002/a20_m.jpg");
            assert!(art.small_jpeg.starts_with(&[0xFF, 0xD8]));
            assert!(art.medium_jpeg.starts_with(&[0xFF, 0xD8]));
        }
    }

    #[test]
    fn invalid_image_bytes_return_image_error() {
        let err = resize_artwork_pair(b"not a valid image");
        assert!(matches!(err, Err(ExportError::Image(_))));
    }

    #[test]
    fn cache_artwork_thumbnail_resizes_deduplicates_and_feeds_export() {
        let dir = tempfile::tempdir();
        assert!(dir.is_ok());
        let Ok(dir) = dir else {
            return;
        };

        let large_png = synthetic_png_bytes(1200, 800);
        let cached =
            cache_artwork_thumbnail(dir.path(), "a1b2c3d4e5f60708", &large_png, "image/png");
        assert!(cached.is_ok());
        let Ok(cached) = cached else {
            return;
        };

        assert_eq!(cached.hash, "a1b2c3d4e5f60708");
        assert_eq!(cached.mime_type, "image/jpeg");
        assert_eq!(cached.width, ARTWORK_CACHE_MAX_DIM);
        assert_eq!(cached.height, 320);
        assert!(cached.local_path.is_file());
        assert!(
            cached
                .local_path
                .ends_with(Path::new("a1").join("a1b2c3d4e5f60708.jpg"))
        );
        assert!(cached.file_bytes > 0 && cached.file_bytes < 64_000);

        // Second call with the same hash hits the fast-path deduplication without re-decoding.
        let cached_again =
            cache_artwork_thumbnail(dir.path(), "A1B2C3D4E5F60708", b"ignored", "image/png");
        assert!(cached_again.is_ok());
        if let Ok(again) = cached_again {
            assert_eq!(again, cached);
        }

        // Export pipeline reads directly from local_path when SQLite bytes are None.
        let rec = ArtworkRecord {
            id: 9,
            hash: cached.hash.clone(),
            mime_type: cached.mime_type.clone(),
            bytes: None,
            local_path: Some(cached.local_path.to_string_lossy().into_owned()),
            width: cached.width,
            height: cached.height,
            created_at: 0,
        };
        let prepared = prepare_artwork(1, &rec);
        assert!(prepared.is_ok());
        if let Ok(art) = prepared {
            assert!(art.small_jpeg.starts_with(&[0xFF, 0xD8]));
            assert!(art.medium_jpeg.starts_with(&[0xFF, 0xD8]));
        }
    }

    #[test]
    fn cache_artwork_thumbnail_falls_back_to_bin_on_unreadable_bytes() {
        let dir = tempfile::tempdir();
        assert!(dir.is_ok());
        let Ok(dir) = dir else {
            return;
        };

        let cached =
            cache_artwork_thumbnail(dir.path(), "deadbeef01", b"corrupt-art", "image/webp");
        assert!(cached.is_ok());
        if let Ok(cached) = cached {
            assert_eq!(cached.mime_type, "image/webp");
            assert_eq!(cached.width, 0);
            assert_eq!(cached.height, 0);
            assert!(
                cached
                    .local_path
                    .ends_with(Path::new("de").join("deadbeef01.bin"))
            );
            assert_eq!(cached.file_bytes, 11);
        }
    }
}
