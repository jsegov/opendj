#![no_main]

use libfuzzer_sys::fuzz_target;
use opendj_formats::settings::{
    DevSetting, DjProfile, DjmMySetting, MySetting, MySetting2, RbFltr,
};

fuzz_target!(|data: &[u8]| {
    if let Ok(v) = DevSetting::from_bytes(data) {
        let _ = v.to_bytes();
    }
    if let Ok(v) = MySetting::from_bytes(data) {
        let _ = v.to_bytes();
    }
    if let Ok(v) = MySetting2::from_bytes(data) {
        let _ = v.to_bytes();
    }
    if let Ok(v) = DjmMySetting::from_bytes(data) {
        let _ = v.to_bytes();
    }
    if let Ok(v) = RbFltr::from_bytes(data) {
        let _ = v.to_bytes();
    }
    if let Ok(v) = DjProfile::from_bytes(data) {
        let _ = v.to_bytes();
    }
});
