#![no_main]

use libfuzzer_sys::fuzz_target;
use opendj_formats::anlz::{AnlzFile, AnlzFileKind, patch_anlz_for_usb_export};

fuzz_target!(|data: &[u8]| {
    if let Ok(parsed) = AnlzFile::parse(data) {
        let _ = parsed.to_bytes();
    }
    let _ = patch_anlz_for_usb_export(
        data,
        AnlzFileKind::Dat,
        Some("/Contents/Artist/Album/Track.mp3"),
        &[],
    );
    let _ = patch_anlz_for_usb_export(
        data,
        AnlzFileKind::Ext,
        Some("/Contents/Artist/Album/Track.mp3"),
        &[],
    );
    let _ = patch_anlz_for_usb_export(data, AnlzFileKind::Ex2, None, &[]);
});
