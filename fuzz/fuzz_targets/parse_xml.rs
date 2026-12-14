#![no_main]

use libfuzzer_sys::fuzz_target;
use opendj_formats::xml::{parse_rekordbox_xml, parse_rekordbox_xml_bytes, write_rekordbox_xml};

fuzz_target!(|data: &[u8]| {
    if let Ok(doc) = parse_rekordbox_xml_bytes(data) {
        let _ = write_rekordbox_xml(&doc);
    }
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = parse_rekordbox_xml(text);
    }
});
