//! CRC-16/X.25 as used by AX.25 and HDLC.
//!
//! Parameters (a.k.a. CRC-16/IBM-SDLC, CRC-16/X-25):
//!   polynomial 0x1021 (reflected 0x8408), init 0xFFFF, refin/refout=true,
//!   xorout 0xFFFF.
//!
//! An AX.25 frame carries the one's complement of the CRC, least significant
//! byte first.  Equivalently, running this function over a complete frame
//! (data + FCS) yields the constant `CRC_RESIDUE` (raw register 0xF0B8 after
//! the final inversion).

/// The residual value obtained when a correct AX.25 frame (including its
/// little-endian FCS) is run through [`crc16_x25`].
pub const CRC_RESIDUE: u16 = 0x0F47;

/// Compute the CRC-16/X.25 of `data`.
#[inline]
pub fn crc16_x25(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0x8408;
            } else {
                crc >>= 1;
            }
        }
    }
    crc ^ 0xFFFF
}

/// Continue a CRC computation from a previous raw register state.
///
/// Useful for the soft-decision corrector, which evaluates many single-bit
/// flips of the same buffer.  The returned value is still the raw (not yet
/// xor'ed) register.  Callers normally only need the final equality check.
#[inline]
pub fn crc16_x25_raw_update(mut crc: u16, data: &[u8]) -> u16 {
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0x8408;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

/// Check a full AX.25 frame (data bytes followed by 2 FCS bytes, little endian
/// FCS) without recomputing the CRC from scratch for both alternatives.
#[inline]
pub fn frame_crc_ok(frame_with_fcs: &[u8]) -> bool {
    frame_with_fcs.len() >= 3 && crc16_x25(frame_with_fcs) == CRC_RESIDUE
}

/// Incrementally computes the CRC of a frame whose bytes may be mutated.
///
/// This is a small helper for the FEC search: we compute the CRC once, then
/// for each candidate bit flip patch the affected bytes and recompute only
/// the tail.  All operations are on the unchecked (raw) register.
#[derive(Clone, Copy, Debug)]
pub struct CrcState {
    raw: u16,
}

impl CrcState {
    #[inline]
    pub fn new() -> Self {
        Self { raw: 0xFFFF }
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        self.raw = crc16_x25_raw_update(self.raw, bytes);
    }

    /// Final value using the reflected CRC convention used by AX.25.
    #[inline]
    pub fn finalize(self) -> u16 {
        self.raw ^ 0xFFFF
    }

    /// The raw register; a correct full frame has raw residue 0xF0B8.
    #[inline]
    pub fn raw_residue(self) -> u16 {
        self.raw
    }
}

impl Default for CrcState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_vector_123456789() {
        assert_eq!(crc16_x25(b"123456789"), 0x906E);
    }

    #[test]
    fn frame_residue() {
        // Build a minimal UI frame: APRS-0 > N0CALL with "hi".
        let mut frame = Vec::new();
        for c in *b"APRS  " {
            frame.push(c << 1);
        }
        frame.push(0xE0); // dest SSID 0, last address
        for c in *b"N0CALL" {
            frame.push(c << 1);
        }
        frame.push(0x61); // src SSID 0, last address
        frame.extend_from_slice(&[0x03, 0xF0]);
        frame.extend_from_slice(b"hi");
        let fcs = crc16_x25(&frame);
        frame.push((fcs & 0xFF) as u8);
        frame.push((fcs >> 8) as u8);
        assert_eq!(crc16_x25(&frame), CRC_RESIDUE);
        assert!(frame_crc_ok(&frame));
    }

    #[test]
    fn corrupted_frame_fails() {
        let mut frame = vec![0u8; 20];
        for (i, b) in frame.iter_mut().enumerate() {
            *b = i as u8;
        }
        let fcs = crc16_x25(&frame);
        frame.push((fcs & 0xFF) as u8);
        frame.push((fcs >> 8) as u8);
        assert!(frame_crc_ok(&frame));
        frame[3] ^= 0x01;
        assert!(!frame_crc_ok(&frame));
    }

    #[test]
    fn incremental_matches() {
        let data: Vec<u8> = (0..=255u8).cycle().take(777).collect();
        let mut st = CrcState::new();
        for chunk in data.chunks(13) {
            st.update(chunk);
        }
        assert_eq!(st.finalize(), crc16_x25(&data));
    }
}
