#![no_main]

use libfuzzer_sys::fuzz_target;
use opendj_formats::pdb::{ExportExtPdb, ExportPdb};

fuzz_target!(|data: &[u8]| {
    if let Ok(pdb) = ExportPdb::from_bytes(data) {
        let _ = pdb.to_bytes();
    }
    if let Ok(ext) = ExportExtPdb::from_bytes(data) {
        let _ = ext.to_bytes();
    }
});
