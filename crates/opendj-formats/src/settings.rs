//! `*SETTING*.DAT` (CRC-16-XMODEM), `RBFLTR.DAT`, and `djprofile.nxs` binary codecs.
//!
//! Supported formats (verified against real rekordbox 7.2.14 FAT32 USB exports):
//! - `DEVSETTING.DAT` (140 B, payload `0x20`, CRC-16-XMODEM over `[0x68..0x88]`)
//! - `MYSETTING.DAT` (148 B, payload `0x28`, CRC-16-XMODEM over `[0x68..0x90]`)
//! - `MYSETTING2.DAT` (148 B, payload `0x28`, CRC-16-XMODEM over `[0x68..0x90]`, no magic)
//! - `DJMMYSETTING.DAT` (160 B, payload `0x34`, CRC-16-XMODEM over full prefix `[0x00..0x9c]`)
//! - `RBFLTR.DAT` (big-endian `FMAI` header + `FCND` filter conditions)
//! - `djprofile.nxs` (160 B: 32-byte binary prefix + 128-byte NUL-padded DJ username)

use crate::{FormatError, Result};

/// Fixed 96-byte (`0x60`) header body size (`3 × 32`-byte strings) in `*SETTING*.DAT`.
pub const SETTING_HEADER_BODY_LEN: u32 = 0x60;

/// Total prefix bytes before the payload in `*SETTING*.DAT` (`4 + 96 + 4 = 104 = 0x68`).
pub const SETTING_PAYLOAD_OFFSET: usize = 0x68;

/// Payload magic (`0x1234_5678`) used by `DEVSETTING.DAT`, `MYSETTING.DAT`, and `DJMMYSETTING.DAT`.
pub const SETTING_PAYLOAD_MAGIC: u32 = 0x1234_5678;

/// Exact file size of `DEVSETTING.DAT` in bytes.
pub const DEVSETTING_FILE_LEN: usize = 140;
/// Exact payload size of `DEVSETTING.DAT` in bytes (`0x20`).
pub const DEVSETTING_PAYLOAD_LEN: usize = 32;

/// Exact file size of `MYSETTING.DAT` in bytes.
pub const MYSETTING_FILE_LEN: usize = 148;
/// Exact payload size of `MYSETTING.DAT` in bytes (`0x28`).
pub const MYSETTING_PAYLOAD_LEN: usize = 40;

/// Exact file size of `MYSETTING2.DAT` in bytes.
pub const MYSETTING2_FILE_LEN: usize = 148;
/// Exact payload size of `MYSETTING2.DAT` in bytes (`0x28`).
pub const MYSETTING2_PAYLOAD_LEN: usize = 40;

/// Exact file size of `DJMMYSETTING.DAT` in bytes.
pub const DJMMYSETTING_FILE_LEN: usize = 160;
/// Exact payload size of `DJMMYSETTING.DAT` in bytes (`0x34`).
pub const DJMMYSETTING_PAYLOAD_LEN: usize = 52;

/// Standard `FMAI` header length in `RBFLTR.DAT` (`0x74` = 116 bytes).
pub const RBFLTR_FMAI_HEADER_LEN: u32 = 0x74;
/// Standard `FCND` chunk header length in `RBFLTR.DAT` (`0x14` = 20 bytes).
pub const RBFLTR_FCND_HEADER_LEN: u32 = 0x14;

/// Exact file size of `djprofile.nxs` in bytes.
pub const DJPROFILE_FILE_LEN: usize = 160;
/// Maximum byte length of the NUL-padded username field in `djprofile.nxs`.
pub const DJPROFILE_USERNAME_MAX_LEN: usize = 128;

const CRC16_XMODEM_TABLE: [u16; 256] = {
    let mut table = [0_u16; 256];
    let mut i = 0_usize;
    while i < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes the exact **CRC-16-XMODEM** (`poly = 0x1021`, `init = 0x0000`, unreflected,
/// `xorout = 0x0000`) used by Pioneer/AlphaTheta `*SETTING*.DAT` files.
#[must_use]
pub fn crc16_xmodem(data: &[u8]) -> u16 {
    let mut crc: u16 = 0x0000;
    for &byte in data {
        let idx = usize::from(((crc >> 8) as u8) ^ byte);
        crc = (crc << 8) ^ CRC16_XMODEM_TABLE[idx];
    }
    crc
}

/// Common 96-byte (`0x60`) metadata header shared by all `*SETTING*.DAT` files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingHeader {
    /// Brand string (`32` bytes NUL-padded, e.g. `"PIONEER DJ"`, `"PIONEER"`, `"PioneerDJ"`).
    pub brand: String,
    /// Software identifier (`32` bytes NUL-padded, e.g. `"rekordbox"`).
    pub software: String,
    /// Version string (`32` bytes NUL-padded, e.g. `"7.2.14"`, `"0.001"`, `"1.000"`).
    pub version: String,
}

impl SettingHeader {
    /// Creates a new [`SettingHeader`].
    #[must_use]
    pub fn new(
        brand: impl Into<String>,
        software: impl Into<String>,
        version: impl Into<String>,
    ) -> Self {
        Self {
            brand: brand.into(),
            software: software.into(),
            version: version.into(),
        }
    }

    fn parse(bytes: &[u8], context: &'static str) -> Result<Self> {
        if bytes.len() < SETTING_PAYLOAD_OFFSET {
            return Err(FormatError::UnexpectedEof {
                context,
                expected: SETTING_PAYLOAD_OFFSET,
                actual: bytes.len(),
            });
        }
        let header_len = read_u32_le(bytes, 0x00, context)?;
        if header_len != SETTING_HEADER_BODY_LEN {
            return Err(FormatError::InvalidLength {
                tag: context,
                length: header_len,
            });
        }
        let brand = read_nul_padded_str(&bytes[0x04..0x24])?;
        let software = read_nul_padded_str(&bytes[0x24..0x44])?;
        let version = read_nul_padded_str(&bytes[0x44..0x64])?;
        Ok(Self {
            brand,
            software,
            version,
        })
    }

    fn write_into(&self, out: &mut Vec<u8>, payload_len: u32, context: &'static str) -> Result<()> {
        out.extend_from_slice(&SETTING_HEADER_BODY_LEN.to_le_bytes());
        write_nul_padded_str(out, &self.brand, 32, context)?;
        write_nul_padded_str(out, &self.software, 32, context)?;
        write_nul_padded_str(out, &self.version, 32, context)?;
        out.extend_from_slice(&payload_len.to_le_bytes());
        Ok(())
    }
}

/// Parsed `DEVSETTING.DAT` (140 bytes, CDJ display/waveform preferences).
///
/// CRC-16-XMODEM covers payload bytes `[0x68..0x88]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevSetting {
    /// Common 96-byte settings header.
    pub header: SettingHeader,
    /// Payload structure version (`1` observed).
    pub version: u32,
    /// Preserved byte at payload `+0x08` (file `0x70`, observed `0x01`).
    pub unknown_08: u8,
    /// Waveform display style (`+0x09` / file `0x71`).
    pub wave_disp_style: u8,
    /// Waveform color scheme (`+0x0a` / file `0x72`).
    pub wave_form_color: u8,
    /// Preserved byte at payload `+0x0b` (file `0x73`, observed `0x01`).
    pub unknown_0b: u8,
    /// Key category display style (`+0x0c` / file `0x74`).
    pub key_category_disp_style_normal: u8,
    /// Current waveform position indicator (`+0x0d` / file `0x75`).
    pub wave_current_pos: u8,
    /// Waveform beat divisions (`+0x0e` / file `0x76`).
    pub wave_form_divisions: u8,
    /// Artwork image on jog display (`+0x0f` / file `0x77`).
    pub image_on_jog_display: u8,
    /// Display DJ username on screen (`+0x10` / file `0x78`).
    pub disp_usrname_on_screen: u8,
    /// Trailing reserved bytes (`+0x11..+0x20`).
    pub reserved: [u8; 15],
}

impl Default for DevSetting {
    fn default() -> Self {
        Self {
            header: SettingHeader::new("PIONEER DJ", "rekordbox", "7.2.14"),
            version: 1,
            unknown_08: 1,
            wave_disp_style: 1,
            wave_form_color: 1,
            unknown_0b: 1,
            key_category_disp_style_normal: 1,
            wave_current_pos: 1,
            wave_form_divisions: 0,
            image_on_jog_display: 0,
            disp_usrname_on_screen: 0,
            reserved: [0; 15],
        }
    }
}

impl DevSetting {
    /// Parses and CRC-verifies a `DEVSETTING.DAT` buffer (must be 140 bytes).
    ///
    /// # Errors
    /// Returns [`FormatError`] on truncation, invalid header/payload length, bad magic, or CRC mismatch.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const CTX: &str = "DEVSETTING.DAT";
        let (header, payload) = parse_setting_frame(bytes, DEVSETTING_PAYLOAD_LEN, false, CTX)?;
        verify_payload_magic(payload, CTX)?;
        let version = read_u32_le(payload, 0x04, CTX)?;
        let mut reserved = [0_u8; 15];
        reserved.copy_from_slice(&payload[0x11..0x20]);

        Ok(Self {
            header,
            version,
            unknown_08: payload[0x08],
            wave_disp_style: payload[0x09],
            wave_form_color: payload[0x0a],
            unknown_0b: payload[0x0b],
            key_category_disp_style_normal: payload[0x0c],
            wave_current_pos: payload[0x0d],
            wave_form_divisions: payload[0x0e],
            image_on_jog_display: payload[0x0f],
            disp_usrname_on_screen: payload[0x10],
            reserved,
        })
    }

    /// Serializes this `DEVSETTING.DAT` with freshly computed CRC-16-XMODEM over `[0x68..0x88]`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if any header string exceeds 32 UTF-8 bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        const CTX: &str = "DEVSETTING.DAT";
        let mut payload = [0_u8; DEVSETTING_PAYLOAD_LEN];
        payload[0x00..0x04].copy_from_slice(&SETTING_PAYLOAD_MAGIC.to_le_bytes());
        payload[0x04..0x08].copy_from_slice(&self.version.to_le_bytes());
        payload[0x08] = self.unknown_08;
        payload[0x09] = self.wave_disp_style;
        payload[0x0a] = self.wave_form_color;
        payload[0x0b] = self.unknown_0b;
        payload[0x0c] = self.key_category_disp_style_normal;
        payload[0x0d] = self.wave_current_pos;
        payload[0x0e] = self.wave_form_divisions;
        payload[0x0f] = self.image_on_jog_display;
        payload[0x10] = self.disp_usrname_on_screen;
        payload[0x11..0x20].copy_from_slice(&self.reserved);

        encode_setting_frame(&self.header, &payload, false, CTX)
    }
}

/// Parsed `MYSETTING.DAT` (148 bytes, CDJ/XDJ core My Settings).
///
/// CRC-16-XMODEM covers payload bytes `[0x68..0x90]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MySetting {
    /// Common 96-byte settings header.
    pub header: SettingHeader,
    /// Payload structure version (`2` observed).
    pub version: u32,
    /// On-Air display (`+0x08` / file `0x70`).
    pub on_air_function: u8,
    /// LCD brightness (`+0x09` / file `0x71`).
    pub lcd_brightness: u8,
    /// Quantize enabled (`+0x0a` / file `0x72`).
    pub quantize_on: u8,
    /// Auto-cue threshold level (`+0x0b` / file `0x73`).
    pub auto_cue_level: u8,
    /// UI language code (`+0x0c` / file `0x74`).
    pub language_no: u8,
    /// Preserved byte at payload `+0x0d` (file `0x75`).
    pub unknown_0d: u8,
    /// Jog ring brightness (`+0x0e` / file `0x76`).
    pub jog_ring_brightness: u8,
    /// Jog ring flashing indicator (`+0x0f` / file `0x77`).
    pub jog_ring_flashing_on: u8,
    /// Slip mode flashing (`+0x10` / file `0x78`).
    pub slip_blink_on: u8,
    /// Preserved bytes at payload `+0x11..+0x14` (file `0x79..0x7c`).
    pub unknown_11: [u8; 3],
    /// Disc slot illumination (`+0x14` / file `0x7c`).
    pub disc_slot_brightness: u8,
    /// Eject/load lock (`+0x15` / file `0x7d`).
    pub eject_load_lock_on: u8,
    /// Sync enabled (`+0x16` / file `0x7e`).
    pub sync_on: u8,
    /// Play mode (Continue/Single, `+0x17` / file `0x7f`).
    pub file_play_mode: u8,
    /// Quantize beat value (`+0x18` / file `0x80`).
    pub quantize_beat: u8,
    /// Hot cue auto-load (`+0x19` / file `0x81`).
    pub hot_cue_auto_load: u8,
    /// Hot cue color display (`+0x1a` / file `0x82`).
    pub hot_cue_color_on: u8,
    /// Preserved bytes at payload `+0x1b..+0x1d` (file `0x83..0x85`).
    pub unknown_1b: [u8; 2],
    /// Needle lock (`+0x1d` / file `0x85`).
    pub needle_lock_on: u8,
    /// Preserved bytes at payload `+0x1e..+0x20` (file `0x86..0x88`).
    pub unknown_1e: [u8; 2],
    /// Time mode remain/elapsed (`+0x20` / file `0x88`).
    pub time_mode_remain: u8,
    /// Jog mode vinyl/CDJ (`+0x21` / file `0x89`).
    pub jog_mode_vinyl: u8,
    /// Auto-cue enabled (`+0x22` / file `0x8a`).
    pub auto_cue_on: u8,
    /// Master tempo enabled (`+0x23` / file `0x8b`).
    pub master_tempo_on: u8,
    /// Tempo slider range (`+0x24` / file `0x8c`).
    pub tempo_range: u8,
    /// Phase meter display style (`+0x25` / file `0x8d`).
    pub phase_meter_style: u8,
    /// Trailing reserved bytes (`+0x26..+0x28`).
    pub reserved: [u8; 2],
}

impl Default for MySetting {
    fn default() -> Self {
        Self {
            header: SettingHeader::new("PIONEER", "rekordbox", "0.001"),
            version: 2,
            on_air_function: 0x81,
            lcd_brightness: 0x83,
            quantize_on: 0x81,
            auto_cue_level: 0x88,
            language_no: 0x81,
            unknown_0d: 0x01,
            jog_ring_brightness: 0x82,
            jog_ring_flashing_on: 0x81,
            slip_blink_on: 0x81,
            unknown_11: [0x01, 0x01, 0x01],
            disc_slot_brightness: 0x82,
            eject_load_lock_on: 0x80,
            sync_on: 0x80,
            file_play_mode: 0x81,
            quantize_beat: 0x80,
            hot_cue_auto_load: 0x81,
            hot_cue_color_on: 0x80,
            unknown_1b: [0x00, 0x00],
            needle_lock_on: 0x81,
            unknown_1e: [0x00, 0x00],
            time_mode_remain: 0x81,
            jog_mode_vinyl: 0x81,
            auto_cue_on: 0x81,
            master_tempo_on: 0x80,
            tempo_range: 0x81,
            phase_meter_style: 0x80,
            reserved: [0x00, 0x00],
        }
    }
}

impl MySetting {
    /// Parses and CRC-verifies a `MYSETTING.DAT` buffer (must be 148 bytes).
    ///
    /// # Errors
    /// Returns [`FormatError`] on truncation, invalid header/payload length, bad magic, or CRC mismatch.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const CTX: &str = "MYSETTING.DAT";
        let (header, payload) = parse_setting_frame(bytes, MYSETTING_PAYLOAD_LEN, false, CTX)?;
        verify_payload_magic(payload, CTX)?;
        let version = read_u32_le(payload, 0x04, CTX)?;

        Ok(Self {
            header,
            version,
            on_air_function: payload[0x08],
            lcd_brightness: payload[0x09],
            quantize_on: payload[0x0a],
            auto_cue_level: payload[0x0b],
            language_no: payload[0x0c],
            unknown_0d: payload[0x0d],
            jog_ring_brightness: payload[0x0e],
            jog_ring_flashing_on: payload[0x0f],
            slip_blink_on: payload[0x10],
            unknown_11: [payload[0x11], payload[0x12], payload[0x13]],
            disc_slot_brightness: payload[0x14],
            eject_load_lock_on: payload[0x15],
            sync_on: payload[0x16],
            file_play_mode: payload[0x17],
            quantize_beat: payload[0x18],
            hot_cue_auto_load: payload[0x19],
            hot_cue_color_on: payload[0x1a],
            unknown_1b: [payload[0x1b], payload[0x1c]],
            needle_lock_on: payload[0x1d],
            unknown_1e: [payload[0x1e], payload[0x1f]],
            time_mode_remain: payload[0x20],
            jog_mode_vinyl: payload[0x21],
            auto_cue_on: payload[0x22],
            master_tempo_on: payload[0x23],
            tempo_range: payload[0x24],
            phase_meter_style: payload[0x25],
            reserved: [payload[0x26], payload[0x27]],
        })
    }

    /// Serializes this `MYSETTING.DAT` with freshly computed CRC-16-XMODEM over `[0x68..0x90]`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if any header string exceeds 32 UTF-8 bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        const CTX: &str = "MYSETTING.DAT";
        let mut payload = [0_u8; MYSETTING_PAYLOAD_LEN];
        payload[0x00..0x04].copy_from_slice(&SETTING_PAYLOAD_MAGIC.to_le_bytes());
        payload[0x04..0x08].copy_from_slice(&self.version.to_le_bytes());
        payload[0x08] = self.on_air_function;
        payload[0x09] = self.lcd_brightness;
        payload[0x0a] = self.quantize_on;
        payload[0x0b] = self.auto_cue_level;
        payload[0x0c] = self.language_no;
        payload[0x0d] = self.unknown_0d;
        payload[0x0e] = self.jog_ring_brightness;
        payload[0x0f] = self.jog_ring_flashing_on;
        payload[0x10] = self.slip_blink_on;
        payload[0x11..0x14].copy_from_slice(&self.unknown_11);
        payload[0x14] = self.disc_slot_brightness;
        payload[0x15] = self.eject_load_lock_on;
        payload[0x16] = self.sync_on;
        payload[0x17] = self.file_play_mode;
        payload[0x18] = self.quantize_beat;
        payload[0x19] = self.hot_cue_auto_load;
        payload[0x1a] = self.hot_cue_color_on;
        payload[0x1b..0x1d].copy_from_slice(&self.unknown_1b);
        payload[0x1d] = self.needle_lock_on;
        payload[0x1e..0x20].copy_from_slice(&self.unknown_1e);
        payload[0x20] = self.time_mode_remain;
        payload[0x21] = self.jog_mode_vinyl;
        payload[0x22] = self.auto_cue_on;
        payload[0x23] = self.master_tempo_on;
        payload[0x24] = self.tempo_range;
        payload[0x25] = self.phase_meter_style;
        payload[0x26..0x28].copy_from_slice(&self.reserved);

        encode_setting_frame(&self.header, &payload, false, CTX)
    }
}

/// Parsed `MYSETTING2.DAT` (148 bytes, CDJ-3000/NXS2+ extended My Settings, no magic prefix).
///
/// CRC-16-XMODEM covers payload bytes `[0x68..0x90]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MySetting2 {
    /// Common 96-byte settings header.
    pub header: SettingHeader,
    /// Vinyl speed adjust mode (`+0x00` / file `0x68`).
    pub vinyl_speed_adjust: u8,
    /// Jog display mode (`+0x01` / file `0x69`).
    pub jog_display_mode: u8,
    /// Performance pad button brightness (`+0x02` / file `0x6a`).
    pub pad_button_brightness: u8,
    /// Jog LCD brightness (`+0x03` / file `0x6b`).
    pub jog_lcd_brightness: u8,
    /// Waveform beat divisions (`+0x04` / file `0x6c`).
    pub waveform_divisions: u8,
    /// Gate cue (`+0x05` / file `0x6d`).
    pub gate_cue: u8,
    /// Overwrite current cue with hot cue (`+0x06` / file `0x6e`).
    pub overwrite_current_cue_with_hot_cue: u8,
    /// Preserved bytes at payload `+0x07..+0x0a` (file `0x6f..0x72`).
    pub unknown_07: [u8; 3],
    /// Waveform phase meter (`+0x0a` / file `0x72`).
    pub waveform_phase_meter: u8,
    /// Preserved byte at payload `+0x0b` (file `0x73`, observed `0x81`).
    pub unknown_0b: u8,
    /// Beat jump beat value (`+0x0c` / file `0x74`).
    pub beat_jump_beat_value: u8,
    /// Trailing reserved bytes (`+0x0d..+0x28`).
    pub reserved: [u8; 27],
}

impl Default for MySetting2 {
    fn default() -> Self {
        Self {
            header: SettingHeader::new("PIONEER", "rekordbox", "0.001"),
            vinyl_speed_adjust: 0x81,
            jog_display_mode: 0x80,
            pad_button_brightness: 0x83,
            jog_lcd_brightness: 0x83,
            waveform_divisions: 0x81,
            gate_cue: 0x80,
            overwrite_current_cue_with_hot_cue: 0x80,
            unknown_07: [0x00, 0x00, 0x00],
            waveform_phase_meter: 0x80,
            unknown_0b: 0x81,
            beat_jump_beat_value: 0x85,
            reserved: [0x00; 27],
        }
    }
}

impl MySetting2 {
    /// Parses and CRC-verifies a `MYSETTING2.DAT` buffer (must be 148 bytes).
    ///
    /// # Errors
    /// Returns [`FormatError`] on truncation, invalid header/payload length, or CRC mismatch.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const CTX: &str = "MYSETTING2.DAT";
        let (header, payload) = parse_setting_frame(bytes, MYSETTING2_PAYLOAD_LEN, false, CTX)?;
        let mut reserved = [0_u8; 27];
        reserved.copy_from_slice(&payload[0x0d..0x28]);

        Ok(Self {
            header,
            vinyl_speed_adjust: payload[0x00],
            jog_display_mode: payload[0x01],
            pad_button_brightness: payload[0x02],
            jog_lcd_brightness: payload[0x03],
            waveform_divisions: payload[0x04],
            gate_cue: payload[0x05],
            overwrite_current_cue_with_hot_cue: payload[0x06],
            unknown_07: [payload[0x07], payload[0x08], payload[0x09]],
            waveform_phase_meter: payload[0x0a],
            unknown_0b: payload[0x0b],
            beat_jump_beat_value: payload[0x0c],
            reserved,
        })
    }

    /// Serializes this `MYSETTING2.DAT` with freshly computed CRC-16-XMODEM over `[0x68..0x90]`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if any header string exceeds 32 UTF-8 bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        const CTX: &str = "MYSETTING2.DAT";
        let mut payload = [0_u8; MYSETTING2_PAYLOAD_LEN];
        payload[0x00] = self.vinyl_speed_adjust;
        payload[0x01] = self.jog_display_mode;
        payload[0x02] = self.pad_button_brightness;
        payload[0x03] = self.jog_lcd_brightness;
        payload[0x04] = self.waveform_divisions;
        payload[0x05] = self.gate_cue;
        payload[0x06] = self.overwrite_current_cue_with_hot_cue;
        payload[0x07..0x0a].copy_from_slice(&self.unknown_07);
        payload[0x0a] = self.waveform_phase_meter;
        payload[0x0b] = self.unknown_0b;
        payload[0x0c] = self.beat_jump_beat_value;
        payload[0x0d..0x28].copy_from_slice(&self.reserved);

        encode_setting_frame(&self.header, &payload, false, CTX)
    }
}

/// Parsed `DJMMYSETTING.DAT` (160 bytes, DJM mixer My Settings).
///
/// Unlike the CDJ settings files, its CRC-16-XMODEM covers the **entire prefix `[0x00..0x9c]`**.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DjmMySetting {
    /// Common 96-byte settings header.
    pub header: SettingHeader,
    /// Payload structure version (`1` observed).
    pub version: u32,
    /// Inner mixer data length field at payload `+0x08` (`0x20` = 32 observed).
    pub inner_len: u32,
    /// 40-byte inner mixer settings buffer (`32` bytes settings + `8` bytes trailing pad).
    pub data: [u8; 40],
}

impl Default for DjmMySetting {
    fn default() -> Self {
        Self {
            header: SettingHeader::new("PioneerDJ", "rekordbox", "1.000"),
            version: 1,
            inner_len: 0x20,
            data: [0; 40],
        }
    }
}

impl DjmMySetting {
    /// Parses and CRC-verifies a `DJMMYSETTING.DAT` buffer (must be 160 bytes).
    ///
    /// # Errors
    /// Returns [`FormatError`] on truncation, invalid header/payload length, bad magic, or CRC mismatch.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const CTX: &str = "DJMMYSETTING.DAT";
        let (header, payload) = parse_setting_frame(bytes, DJMMYSETTING_PAYLOAD_LEN, true, CTX)?;
        verify_payload_magic(payload, CTX)?;
        let version = read_u32_le(payload, 0x04, CTX)?;
        let inner_len = read_u32_le(payload, 0x08, CTX)?;
        let mut data = [0_u8; 40];
        data.copy_from_slice(&payload[0x0c..0x34]);

        Ok(Self {
            header,
            version,
            inner_len,
            data,
        })
    }

    /// Serializes this `DJMMYSETTING.DAT` with freshly computed CRC-16-XMODEM over `[0x00..0x9c]`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if any header string exceeds 32 UTF-8 bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        const CTX: &str = "DJMMYSETTING.DAT";
        let mut payload = [0_u8; DJMMYSETTING_PAYLOAD_LEN];
        payload[0x00..0x04].copy_from_slice(&SETTING_PAYLOAD_MAGIC.to_le_bytes());
        payload[0x04..0x08].copy_from_slice(&self.version.to_le_bytes());
        payload[0x08..0x0c].copy_from_slice(&self.inner_len.to_le_bytes());
        payload[0x0c..0x34].copy_from_slice(&self.data);

        encode_setting_frame(&self.header, &payload, true, CTX)
    }
}

/// Single `FCND` filter condition chunk inside `RBFLTR.DAT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterCondition {
    /// Filter category/condition kind (`u32 BE` at `+0x0c`, e.g., `6`=BPM, `12`=Key, `7`=Rating).
    pub condition_type: u32,
    /// Condition operator/flags (`u16 BE` at `+0x10`).
    pub flags: u16,
    /// Declared value count (`u16 BE` at `+0x12`).
    pub value_count: u16,
    /// Forward-compatibility extra header bytes if `header_len > 20`.
    pub extra_header: Vec<u8>,
    /// Big-endian `u32` condition values in the chunk body.
    pub values: Vec<u32>,
    /// Trailing odd bytes (< 4 bytes) if chunk payload is not 4-byte aligned.
    pub trailing_bytes: Vec<u8>,
}

/// Parsed `RBFLTR.DAT` hardware track filter settings (`FMAI` + `FCND` big-endian chunks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RbFltr {
    /// Reserved/unknown `u32 BE` at `+0x0c` (observed `0`).
    pub unknown: u32,
    /// Brand string (`32` bytes NUL-padded, e.g. `"PIONNER DJ"` *(sic)*).
    pub brand: String,
    /// Device model string (`32` bytes NUL-padded, e.g. `"XDJ-RX2"`).
    pub device: String,
    /// Version string (`32` bytes NUL-padded, e.g. `"--.--"`).
    pub version: String,
    /// Forward-compatibility extra bytes in `FMAI` header if `header_len > 0x74`.
    pub extra_header: Vec<u8>,
    /// Filter condition chunks (`FCND`).
    pub conditions: Vec<FilterCondition>,
}

impl Default for RbFltr {
    fn default() -> Self {
        Self {
            unknown: 0,
            brand: "PIONNER DJ".to_owned(),
            device: "XDJ-RX2".to_owned(),
            version: "--.--".to_owned(),
            extra_header: Vec::new(),
            conditions: Vec::new(),
        }
    }
}

impl RbFltr {
    /// Parses a big-endian `RBFLTR.DAT` (`FMAI`/`FCND`) file.
    ///
    /// # Errors
    /// Returns [`FormatError`] on bad magic, invalid header/chunk bounds, or unexpected EOF.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const CTX: &str = "RBFLTR.DAT";
        let min_hdr = RBFLTR_FMAI_HEADER_LEN as usize;
        if bytes.len() < min_hdr {
            return Err(FormatError::UnexpectedEof {
                context: CTX,
                expected: min_hdr,
                actual: bytes.len(),
            });
        }
        let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if &magic != b"FMAI" {
            return Err(FormatError::InvalidMagic {
                expected: "FMAI",
                actual: magic,
            });
        }
        let header_len = read_u32_be(bytes, 0x04, CTX)?;
        let total_len = read_u32_be(bytes, 0x08, CTX)?;
        if header_len < RBFLTR_FMAI_HEADER_LEN {
            return Err(FormatError::InvalidLength {
                tag: "FMAI",
                length: header_len,
            });
        }
        let header_len_usize = header_len as usize;
        let total_len_usize = total_len as usize;
        if total_len_usize < header_len_usize || total_len_usize > bytes.len() {
            return Err(FormatError::InvalidLength {
                tag: "FMAI",
                length: total_len,
            });
        }

        let unknown = read_u32_be(bytes, 0x0c, CTX)?;
        let brand = read_nul_padded_str(&bytes[0x10..0x30])?;
        let device = read_nul_padded_str(&bytes[0x30..0x50])?;
        let version = read_nul_padded_str(&bytes[0x50..0x70])?;
        let num_conditions = read_u32_be(bytes, 0x70, CTX)?;
        let extra_header = bytes[min_hdr..header_len_usize].to_vec();

        let mut offset = header_len_usize;
        let max_possible_chunks =
            (total_len_usize - header_len_usize) / (RBFLTR_FCND_HEADER_LEN as usize);
        if (num_conditions as usize) > max_possible_chunks {
            return Err(FormatError::InvalidLength {
                tag: "FCND",
                length: num_conditions,
            });
        }

        let mut conditions = Vec::with_capacity(num_conditions as usize);
        for _ in 0..num_conditions {
            let (cond, chunk_end) = parse_fcnd_chunk(bytes, offset, total_len_usize)?;
            conditions.push(cond);
            offset = chunk_end;
        }

        Ok(Self {
            unknown,
            brand,
            device,
            version,
            extra_header,
            conditions,
        })
    }

    /// Serializes this `RBFLTR.DAT` (`FMAI` + `FCND`) into big-endian bytes.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if string fields exceed 32 bytes or total length overflows `u32`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        const CTX: &str = "RBFLTR.DAT";
        let fmai_hdr_len_usize = (RBFLTR_FMAI_HEADER_LEN as usize)
            .checked_add(self.extra_header.len())
            .ok_or(FormatError::InvalidLength {
                tag: "FMAI",
                length: u32::MAX,
            })?;
        let fmai_hdr_len =
            u32::try_from(fmai_hdr_len_usize).map_err(|_| FormatError::InvalidLength {
                tag: "FMAI",
                length: u32::MAX,
            })?;
        let num_conditions =
            u32::try_from(self.conditions.len()).map_err(|_| FormatError::InvalidLength {
                tag: "FMAI",
                length: u32::MAX,
            })?;

        let mut out = Vec::with_capacity(fmai_hdr_len_usize + self.conditions.len() * 32);
        out.extend_from_slice(b"FMAI");
        out.extend_from_slice(&fmai_hdr_len.to_be_bytes());
        out.extend_from_slice(&0_u32.to_be_bytes()); // total_len patched after writing chunks
        out.extend_from_slice(&self.unknown.to_be_bytes());
        write_nul_padded_str(&mut out, &self.brand, 32, CTX)?;
        write_nul_padded_str(&mut out, &self.device, 32, CTX)?;
        write_nul_padded_str(&mut out, &self.version, 32, CTX)?;
        out.extend_from_slice(&num_conditions.to_be_bytes());
        out.extend_from_slice(&self.extra_header);

        for cond in &self.conditions {
            let c_hdr_len =
                u32::try_from((RBFLTR_FCND_HEADER_LEN as usize) + cond.extra_header.len())
                    .map_err(|_| FormatError::InvalidLength {
                        tag: "FCND",
                        length: u32::MAX,
                    })?;
            let c_body_len = cond
                .values
                .len()
                .saturating_mul(4)
                .saturating_add(cond.trailing_bytes.len());
            let c_total_len = u32::try_from((c_hdr_len as usize).saturating_add(c_body_len))
                .map_err(|_| FormatError::InvalidLength {
                    tag: "FCND",
                    length: u32::MAX,
                })?;

            out.extend_from_slice(b"FCND");
            out.extend_from_slice(&c_hdr_len.to_be_bytes());
            out.extend_from_slice(&c_total_len.to_be_bytes());
            out.extend_from_slice(&cond.condition_type.to_be_bytes());
            out.extend_from_slice(&cond.flags.to_be_bytes());
            out.extend_from_slice(&cond.value_count.to_be_bytes());
            out.extend_from_slice(&cond.extra_header);
            for &val in &cond.values {
                out.extend_from_slice(&val.to_be_bytes());
            }
            out.extend_from_slice(&cond.trailing_bytes);
        }

        let total_len = u32::try_from(out.len()).map_err(|_| FormatError::InvalidLength {
            tag: "FMAI",
            length: u32::MAX,
        })?;
        out[0x08..0x0c].copy_from_slice(&total_len.to_be_bytes());
        Ok(out)
    }
}

/// Parsed `djprofile.nxs` (160 bytes: 32-byte binary prefix + 128-byte NUL-padded DJ username).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DjProfile {
    /// 32-byte binary prefix (ID / timestamps / profile hash).
    pub prefix: [u8; 32],
    /// DJ username (up to 128 UTF-8 bytes, NUL-padded in file).
    pub username: String,
}

fn parse_fcnd_chunk(
    bytes: &[u8],
    offset: usize,
    total_len_usize: usize,
) -> Result<(FilterCondition, usize)> {
    let chunk_min = offset.saturating_add(RBFLTR_FCND_HEADER_LEN as usize);
    if chunk_min > total_len_usize {
        return Err(FormatError::UnexpectedEof {
            context: "FCND",
            expected: chunk_min,
            actual: total_len_usize,
        });
    }
    let cmagic = [
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ];
    if &cmagic != b"FCND" {
        return Err(FormatError::InvalidMagic {
            expected: "FCND",
            actual: cmagic,
        });
    }
    let c_hdr_len = read_u32_be(bytes, offset + 0x04, "FCND")?;
    let c_total_len = read_u32_be(bytes, offset + 0x08, "FCND")?;
    if c_hdr_len < RBFLTR_FCND_HEADER_LEN || c_total_len < c_hdr_len {
        return Err(FormatError::InvalidLength {
            tag: "FCND",
            length: c_total_len,
        });
    }
    let chunk_end = offset
        .checked_add(c_total_len as usize)
        .ok_or(FormatError::InvalidLength {
            tag: "FCND",
            length: c_total_len,
        })?;
    if chunk_end > total_len_usize {
        return Err(FormatError::UnexpectedEof {
            context: "FCND",
            expected: chunk_end,
            actual: total_len_usize,
        });
    }

    let condition_type = read_u32_be(bytes, offset + 0x0c, "FCND")?;
    let flags = read_u16_be(bytes, offset + 0x10, "FCND")?;
    let value_count = read_u16_be(bytes, offset + 0x12, "FCND")?;

    let body_start = offset + (c_hdr_len as usize);
    let extra_header = bytes[offset + 0x14..body_start].to_vec();
    let body = &bytes[body_start..chunk_end];

    let (chunks, rem) = body.as_chunks::<4>();
    let values = chunks.iter().map(|&c| u32::from_be_bytes(c)).collect();
    let trailing_bytes = rem.to_vec();

    Ok((
        FilterCondition {
            condition_type,
            flags,
            value_count,
            extra_header,
            values,
            trailing_bytes,
        },
        chunk_end,
    ))
}

impl DjProfile {
    /// Parses a 160-byte `djprofile.nxs` buffer.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `bytes.len() != 160` or the username contains invalid UTF-8.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const CTX: &str = "djprofile.nxs";
        if bytes.len() < DJPROFILE_FILE_LEN {
            return Err(FormatError::UnexpectedEof {
                context: CTX,
                expected: DJPROFILE_FILE_LEN,
                actual: bytes.len(),
            });
        }
        if bytes.len() > DJPROFILE_FILE_LEN {
            return Err(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
            });
        }
        let mut prefix = [0_u8; 32];
        prefix.copy_from_slice(&bytes[0x00..0x20]);
        let username = read_nul_padded_str(&bytes[0x20..0xa0])?;
        Ok(Self { prefix, username })
    }

    /// Serializes this `djprofile.nxs` into a fixed 160-byte buffer.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if `username.len() > 128`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        const CTX: &str = "djprofile.nxs";
        let mut out = Vec::with_capacity(DJPROFILE_FILE_LEN);
        out.extend_from_slice(&self.prefix);
        write_nul_padded_str(&mut out, &self.username, DJPROFILE_USERNAME_MAX_LEN, CTX)?;
        Ok(out)
    }
}

fn parse_setting_frame<'a>(
    bytes: &'a [u8],
    expected_payload_len: usize,
    crc_full_prefix: bool,
    context: &'static str,
) -> Result<(SettingHeader, &'a [u8])> {
    let expected_total = SETTING_PAYLOAD_OFFSET + expected_payload_len + 4;
    if bytes.len() < expected_total {
        return Err(FormatError::UnexpectedEof {
            context,
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if bytes.len() > expected_total {
        return Err(FormatError::InvalidLength {
            tag: context,
            length: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        });
    }

    let header = SettingHeader::parse(bytes, context)?;
    let declared_payload_len = read_u32_le(bytes, 0x64, context)?;
    if (declared_payload_len as usize) != expected_payload_len {
        return Err(FormatError::InvalidLength {
            tag: context,
            length: declared_payload_len,
        });
    }

    let payload_end = SETTING_PAYLOAD_OFFSET + expected_payload_len;
    let payload = &bytes[SETTING_PAYLOAD_OFFSET..payload_end];
    let stored_crc = read_u16_le(bytes, payload_end, context)?;
    let crc_region = if crc_full_prefix {
        &bytes[0x00..payload_end]
    } else {
        payload
    };
    let computed_crc = crc16_xmodem(crc_region);
    if stored_crc != computed_crc {
        return Err(FormatError::ChecksumMismatch {
            context,
            expected: u32::from(stored_crc),
            actual: u32::from(computed_crc),
        });
    }

    Ok((header, payload))
}

fn encode_setting_frame(
    header: &SettingHeader,
    payload: &[u8],
    crc_full_prefix: bool,
    context: &'static str,
) -> Result<Vec<u8>> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| FormatError::InvalidLength {
        tag: context,
        length: u32::MAX,
    })?;
    let mut out = Vec::with_capacity(SETTING_PAYLOAD_OFFSET + payload.len() + 4);
    header.write_into(&mut out, payload_len, context)?;
    out.extend_from_slice(payload);

    let crc_region = if crc_full_prefix {
        out.as_slice()
    } else {
        &out[SETTING_PAYLOAD_OFFSET..]
    };
    let crc = crc16_xmodem(crc_region);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    Ok(out)
}

fn verify_payload_magic(payload: &[u8], context: &'static str) -> Result<()> {
    let magic = read_u32_le(payload, 0x00, context)?;
    if magic != SETTING_PAYLOAD_MAGIC {
        return Err(FormatError::InvalidMagic {
            expected: "0x12345678",
            actual: [payload[0], payload[1], payload[2], payload[3]],
        });
    }
    Ok(())
}

fn read_nul_padded_str(slice: &[u8]) -> Result<String> {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let s = std::str::from_utf8(&slice[..end])?;
    Ok(s.to_owned())
}

fn write_nul_padded_str(
    out: &mut Vec<u8>,
    value: &str,
    field_len: usize,
    tag: &'static str,
) -> Result<()> {
    let bytes = value.as_bytes();
    if bytes.len() > field_len {
        return Err(FormatError::InvalidLength {
            tag,
            length: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        });
    }
    out.extend_from_slice(bytes);
    out.resize(out.len() + (field_len - bytes.len()), 0);
    Ok(())
}

fn read_u16_le(buf: &[u8], offset: usize, context: &'static str) -> Result<u16> {
    let end = offset.saturating_add(2);
    let slice = buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize, context: &'static str) -> Result<u32> {
    let end = offset.saturating_add(4);
    let slice = buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u16_be(buf: &[u8], offset: usize, context: &'static str) -> Result<u16> {
    let end = offset.saturating_add(2);
    let slice = buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_u32_be(buf: &[u8], offset: usize, context: &'static str) -> Result<u32> {
    let end = offset.saturating_add(4);
    let slice = buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc16_xmodem_standard_vector() {
        assert_eq!(crc16_xmodem(b"123456789"), 0x31C3);
        assert_eq!(crc16_xmodem(b""), 0x0000);
    }

    #[test]
    fn devsetting_default_roundtrip_and_crc_tamper_detection() {
        let setting = DevSetting::default();
        let encoded = setting.to_bytes();
        assert!(encoded.is_ok());
        if let Ok(mut bytes) = encoded {
            assert_eq!(bytes.len(), DEVSETTING_FILE_LEN);
            let decoded = DevSetting::from_bytes(&bytes);
            assert!(decoded.is_ok());
            assert_eq!(decoded.ok(), Some(setting));

            // Flip a payload byte -> must trigger ChecksumMismatch
            bytes[0x71] ^= 0xFF;
            let err = DevSetting::from_bytes(&bytes);
            assert!(matches!(err, Err(FormatError::ChecksumMismatch { .. })));
        }
    }

    #[test]
    fn mysetting_and_mysetting2_roundtrip() {
        let m1 = MySetting::default();
        let b1 = m1.to_bytes();
        assert!(b1.is_ok());
        if let Ok(bytes) = b1 {
            assert_eq!(bytes.len(), MYSETTING_FILE_LEN);
            assert_eq!(MySetting::from_bytes(&bytes).ok(), Some(m1));
        }

        let m2 = MySetting2::default();
        let b2 = m2.to_bytes();
        assert!(b2.is_ok());
        if let Ok(bytes) = b2 {
            assert_eq!(bytes.len(), MYSETTING2_FILE_LEN);
            assert_eq!(MySetting2::from_bytes(&bytes).ok(), Some(m2));
        }
    }

    #[test]
    fn djmmysetting_full_prefix_crc_detects_header_tamper() {
        let djm = DjmMySetting::default();
        let encoded = djm.to_bytes();
        assert!(encoded.is_ok());
        if let Ok(mut bytes) = encoded {
            assert_eq!(bytes.len(), DJMMYSETTING_FILE_LEN);
            assert_eq!(DjmMySetting::from_bytes(&bytes).ok(), Some(djm));

            // Mutating a header byte MUST break DJMMYSETTING CRC (unlike DEV/MY/MY2)
            bytes[0x04] ^= 0x01;
            let err = DjmMySetting::from_bytes(&bytes);
            assert!(matches!(err, Err(FormatError::ChecksumMismatch { .. })));
        }
    }

    #[test]
    fn rbfltr_and_djprofile_roundtrip() {
        let fltr = RbFltr {
            conditions: vec![FilterCondition {
                condition_type: 6,
                flags: 6,
                value_count: 2,
                extra_header: Vec::new(),
                values: vec![11_280, 12_720],
                trailing_bytes: Vec::new(),
            }],
            ..RbFltr::default()
        };
        let encoded = fltr.to_bytes();
        assert!(encoded.is_ok());
        if let Ok(bytes) = encoded {
            assert_eq!(RbFltr::from_bytes(&bytes).ok(), Some(fltr));
        }

        let profile = DjProfile {
            prefix: [0xAB; 32],
            username: "OpenDJ".to_owned(),
        };
        let pbytes = profile.to_bytes();
        assert!(pbytes.is_ok());
        if let Ok(bytes) = pbytes {
            assert_eq!(bytes.len(), DJPROFILE_FILE_LEN);
            assert_eq!(DjProfile::from_bytes(&bytes).ok(), Some(profile));
        }
    }
}
