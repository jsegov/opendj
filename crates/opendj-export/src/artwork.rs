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

use image::codecs::jpeg::JpegEncoder;
use image::imageops::{FilterType, resize};
use image::{ExtendedColorType, ImageReader};
use opendj_db::ArtworkRecord;
use opendj_formats::paths::{legacy_artwork_medium_path, legacy_artwork_path};

use crate::error::{ExportError, Result};

/// Small CDJ thumbnail dimension (`80×80`, written as `a<id>.jpg`).
pub const ARTWORK_SMALL_DIM: u32 = 80;

/// Medium CDJ thumbnail dimension (`240×240`, written as `a<id>_m.jpg`).
pub const ARTWORK_MEDIUM_DIM: u32 = 240;

/// JPEG compression quality (`1..=100`) balancing visual sharpness and compact FAT32 writes.
pub const ARTWORK_JPEG_QUALITY: u8 = 85;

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
}
