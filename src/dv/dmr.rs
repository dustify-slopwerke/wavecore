//! DMR Tier II decoder (2-slot TDMA, 4FSK, 4800 symbols/s).
//!
//! A DMR burst is 264 bits: 108 bits, a 48-bit sync word, and another 108
//! bits.  Sync distinguishes base-station from mobile and voice from data.
//! Link-control information (source, destination and talkgroup) is protected
//! by a BPTC(196,96) block code over the burst, followed by a Reed-Solomon
//! (12,9) check.  Voice itself is AMBE+2 and is exposed as coded bytes.
//!
//! The decoder recovers the sync classification and, when the burst carries a
//! voice LC header or terminator, the source/destination IDs and talkgroup.
//! Data bursts also carry a 20-bit slot type protected by a Golay(20,8) code;
//! its first four bits are the colour code.  TDMA slot numbering still needs
//! the CACH clock and is not reported.

use crate::bits::{BitReader, pack_bits_msb};
use crate::dv::demod::{bits_at, dibits_from_4fsk, pack_bit_words};
use crate::dv::fec::{hamming_decode_13_9, hamming_decode_15_11};
use crate::dv::{DvFrame, DvMode};

const SYNC_BITS: usize = 48;
const BURST_BITS: usize = 264;
const BURST_BYTES: usize = 33;
/// Distance from the start of the burst to the sync word.
const SYNC_OFFSET_BITS: usize = 108;
/// The slot type is split around the sync: ten bits before, ten after.
const SLOT_TYPE_LEFT: std::ops::Range<usize> = 98..108;
const SLOT_TYPE_RIGHT: std::ops::Range<usize> = 156..166;

const BS_DATA_SYNC: u64 = 0x00DF_F57D_75DF_5D;
const BS_VOICE_SYNC: u64 = 0x0075_5FD7_DF75_F7;
const MS_DATA_SYNC: u64 = 0x00D5_D7F7_7FD7_57;
const MS_VOICE_SYNC: u64 = 0x007F_7D5D_D57D_FD;

const MASK_48: u64 = 0x0000_FFFF_FFFF_FFFF;

const VOICE_LC_HEADER_CRC_MASK: [u8; 3] = [0x96, 0x96, 0x96];
const TERMINATOR_LC_CRC_MASK: [u8; 3] = [0x99, 0x99, 0x99];

/// Extract the three 72-bit AMBE+2 codewords carried by a voice burst.
///
/// Each 30 ms slot carries three frames: the first 72 payload bits, the 36
/// bits before the sync plus the 36 after it, and the final 72 bits.  Data
/// bursts and payloads without a voice sync return `None`.
pub fn voice_codewords(payload: &[u8]) -> Option<[[bool; 72]; 3]> {
    let burst: &[u8; BURST_BYTES] = payload.get(..BURST_BYTES)?.try_into().ok()?;
    let sync = (SYNC_OFFSET_BITS..SYNC_OFFSET_BITS + SYNC_BITS)
        .fold(0u64, |acc, i| (acc << 1) | u64::from(bit_at(burst, i)));
    let (_, voice, exact, middle_errors) = classify(sync)?;
    if !voice {
        return None;
    }
    if !exact {
        if middle_errors > 4 {
            return None;
        }
        qr1676_decode([(sync >> 40) as u8, sync as u8])?;
    }
    let mut out = [[false; 72]; 3];
    for i in 0..72 {
        out[0][i] = bit_at(burst, i);
    }
    for i in 0..36 {
        out[1][i] = bit_at(burst, 72 + i);
        out[1][36 + i] = bit_at(burst, 156 + i);
    }
    for i in 0..72 {
        out[2][i] = bit_at(burst, 192 + i);
    }
    Some(out)
}

/// State retained between streaming decode windows.
#[derive(Clone, Debug)]
pub struct DmrState {
    /// LCN -> (downlink, uplink) learned from MBC absolute channel
    /// parameters, so grants in a later window resolve frequencies.
    lcn_map: Vec<Option<(u64, u64)>>,
    /// Colour code learned from exact syncs, data bursts or valid EMB words.
    known_color_code: Option<u8>,
    /// Multi-block control bits accumulated so far.
    mbc_accum: Option<Vec<u8>>,
    /// Header opcode awaiting an absolute-channel continuation.
    mbc_abs: Option<u8>,
}

impl Default for DmrState {
    fn default() -> Self {
        Self {
            lcn_map: vec![None; 4096],
            known_color_code: None,
            mbc_accum: None,
            mbc_abs: None,
        }
    }
}

/// Decode DMR from 4800-symbol/s 4FSK symbols.
pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    let mut state = DmrState::default();
    decode_with_state(symbols, symbol_rate, &mut state)
}

/// Decode with caller-owned state so the LCN table and multi-block control
/// accumulation survive across streaming windows.
pub fn decode_with_state(symbols: &[f32], symbol_rate: f64, state: &mut DmrState) -> Vec<DvFrame> {
    if symbols.len() < 60 {
        return Vec::new();
    }
    let base = dibits_from_4fsk(symbols);
    let inverted_dibits: Vec<u8> = base.iter().map(|d| d ^ 2).collect();
    decode_with_dibits(&base, &inverted_dibits, symbol_rate, state)
}

/// Decode from pre-fitted 4FSK dibits (normal and inverted) so callers that
/// try several modes on the same symbol stream only run the level fit once.
pub(crate) fn decode_with_dibits(
    dibits: &[u8],
    inverted_dibits: &[u8],
    symbol_rate: f64,
    state: &mut DmrState,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_dibits(dibits, symbol_rate, false, &mut out, state);
    decode_dibits(inverted_dibits, symbol_rate, true, &mut out, state);
    out
}

fn dibit_bits(dibits: &[u8]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(dibits.len() * 2);
    for &d in dibits {
        bits.push((d >> 1) & 1 != 0);
        bits.push(d & 1 != 0);
    }
    bits
}

fn pack_bits(bits: &[bool]) -> [u8; BURST_BYTES] {
    let mut out = [0u8; BURST_BYTES];
    for (i, &b) in bits.iter().take(BURST_BYTES * 8).enumerate() {
        if b {
            out[i / 8] |= 1 << (7 - i % 8);
        }
    }
    out
}

/// Classify a 48-bit sync word.
///
/// The first and last sync bytes carry embedded signalling (colour code, PI
/// and LCSS), so they differ between transmissions.  Classification compares
/// the fixed middle 32 bits; the caller decides how many middle-bit errors to
/// tolerate.  `exact` records a full 48-bit match against the nominal
/// pattern, which keeps the original behaviour for transmitters that send
/// the bare sync word.
fn classify(sync: u64) -> Option<(&'static str, bool, bool, u32)> {
    let middle = ((sync >> 8) & 0xFFFF_FFFF) as u32;
    let mut best: Option<(&'static str, bool, bool, u32)> = None;
    for (pattern, name, voice) in [
        (BS_DATA_SYNC, "BS data", false),
        (BS_VOICE_SYNC, "BS voice", true),
        (MS_DATA_SYNC, "MS data", false),
        (MS_VOICE_SYNC, "MS voice", true),
    ] {
        let expected = ((pattern >> 8) & 0xFFFF_FFFF) as u32;
        let distance = (middle ^ expected).count_ones();
        if distance <= 6 && best.is_none_or(|(_, _, _, best)| distance < best) {
            best = Some((name, voice, sync == pattern, distance));
        }
    }
    best
}

/// The 128 systematic codewords of the quadratic-residue (16,7) code used by
/// DMR embedded signalling (MMDVM's `ENCODING_TABLE_1676`).
const QR1676_ENCODE: [u16; 128] = [
    0x0000, 0x0273, 0x04E5, 0x0696, 0x09C9, 0x0BBA, 0x0D2C, 0x0F5F, 0x11E2, 0x1391, 0x1507, 0x1774,
    0x182B, 0x1A58, 0x1CCE, 0x1EBD, 0x21B7, 0x23C4, 0x2552, 0x2721, 0x287E, 0x2A0D, 0x2C9B, 0x2EE8,
    0x3055, 0x3226, 0x34B0, 0x36C3, 0x399C, 0x3BEF, 0x3D79, 0x3F0A, 0x411E, 0x436D, 0x45FB, 0x4788,
    0x48D7, 0x4AA4, 0x4C32, 0x4E41, 0x50FC, 0x528F, 0x5419, 0x566A, 0x5935, 0x5B46, 0x5DD0, 0x5FA3,
    0x60A9, 0x62DA, 0x644C, 0x663F, 0x6960, 0x6B13, 0x6D85, 0x6FF6, 0x714B, 0x7338, 0x75AE, 0x77DD,
    0x7882, 0x7AF1, 0x7C67, 0x7E14, 0x804F, 0x823C, 0x84AA, 0x86D9, 0x8986, 0x8BF5, 0x8D63, 0x8F10,
    0x91AD, 0x93DE, 0x9548, 0x973B, 0x9864, 0x9A17, 0x9C81, 0x9EF2, 0xA1F8, 0xA38B, 0xA51D, 0xA76E,
    0xA831, 0xAA42, 0xACD4, 0xAEA7, 0xB01A, 0xB269, 0xB4FF, 0xB68C, 0xB9D3, 0xBBA0, 0xBD36, 0xBF45,
    0xC151, 0xC322, 0xC5B4, 0xC7C7, 0xC898, 0xCAEB, 0xCC7D, 0xCE0E, 0xD0B3, 0xD2C0, 0xD456, 0xD625,
    0xD97A, 0xDB09, 0xDD9F, 0xDFEC, 0xE0E6, 0xE295, 0xE403, 0xE670, 0xE92F, 0xEB5C, 0xEDCA, 0xEFB9,
    0xF104, 0xF377, 0xF5E1, 0xF792, 0xF8CD, 0xFABE, 0xFC28, 0xFE5B,
];

/// Decode the 16-bit embedded-signalling word, correcting up to two bit
/// errors.  Returns the embedded byte (colour code, PI and LCSS) and the
/// correction count.
/// Nearest-neighbour table for the shortened QR(16,7) code: each 16-bit
/// received word maps to (value << 1, distance) when unique within 2 errors.
fn qr1676_table() -> &'static [Option<(u8, u32)>; 65536] {
    static TABLE: std::sync::OnceLock<Box<[Option<(u8, u32)>; 65536]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut best: Box<[Option<(u8, u32)>; 65536]> = Box::new([None; 65536]);
        let mut ties = vec![false; 65536];
        let mut patterns: Vec<(u32, u32)> = Vec::with_capacity(137);
        patterns.push((0, 0));
        for i in 0..16 {
            patterns.push((1u32 << i, 1));
            for j in (i + 1)..16 {
                patterns.push(((1u32 << i) | (1u32 << j), 2));
            }
        }
        for (value, &codeword) in QR1676_ENCODE.iter().enumerate() {
            let codeword = u32::from(codeword);
            for &(pattern, distance) in &patterns {
                let word = (codeword ^ pattern) as usize;
                let slot = &mut best[word];
                match *slot {
                    None => *slot = Some((value as u8, distance)),
                    Some((_, best_distance)) if distance < best_distance => {
                        *slot = Some((value as u8, distance));
                        ties[word] = false;
                    }
                    Some((_, best_distance)) if distance == best_distance => {
                        ties[word] = true;
                    }
                    _ => {}
                }
            }
        }
        for (i, tie) in ties.into_iter().enumerate() {
            if tie {
                best[i] = None;
            }
        }
        best
    })
}

fn qr1676_decode(data: [u8; 2]) -> Option<(u8, u32)> {
    let code = ((u32::from(data[0]) << 8) | u32::from(data[1])) as usize;
    qr1676_table()[code].map(|(value, distance)| (value << 1, distance))
}

/// Check bits for data-bit weights 1, 2, 4, ... 128 of the systematic
/// Golay(20,8) slot-type code (OP25's `golay2087`).  The code is linear, so
/// XORing these covers any data byte.
const GOLAY2087_CHECK: [u16; 8] = [0xD71, 0x7C9, 0xE95, 0x63B, 0xE6C, 0xB36, 0x99B, 0x5BC];

#[cfg(test)]
fn golay2087_encode(data: u8) -> u32 {
    let mut check = 0u16;
    for (bit, &basis) in GOLAY2087_CHECK.iter().enumerate() {
        if data & (1 << bit) != 0 {
            check ^= basis;
        }
    }
    (u32::from(data) << 12) | u32::from(check)
}

#[inline]
fn golay2087_expected_check(data: u8) -> u32 {
    let mut check = 0u16;
    for (bit, &basis) in GOLAY2087_CHECK.iter().enumerate() {
        if data & (1 << bit) != 0 {
            check ^= basis;
        }
    }
    u32::from(check)
}

/// Syndrome table for the systematic 20-bit Golay(20,8) code: the low 12
/// bits must equal `golay2087_expected_check(high 8 bits)` for a codeword.
fn golay2087_table() -> &'static [(u32, u8); 4096] {
    static TABLE: std::sync::OnceLock<Box<[(u32, u8); 4096]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([(0u32, 0xFFu8); 4096]);
        table[0] = (0, 0);
        for i in 0..20 {
            let e = 1u32 << i;
            let syn = (e & 0xFFF) ^ golay2087_expected_check((e >> 12) as u8);
            table[syn as usize] = (e, 1);
        }
        for i in 0..20 {
            for j in (i + 1)..20 {
                let e = (1u32 << i) | (1u32 << j);
                let syn = (e & 0xFFF) ^ golay2087_expected_check((e >> 12) as u8);
                table[syn as usize] = (e, 2);
            }
        }
        table
    })
}

/// Decode the 20-bit slot type, correcting up to two bit errors.
fn golay2087_decode(word: u32) -> Option<(u8, u8)> {
    let word = word & 0x000F_FFFF;
    let syndrome = ((word & 0xFFF) ^ golay2087_expected_check((word >> 12) as u8)) & 0xFFF;
    if syndrome == 0 {
        return Some(((word >> 12) as u8, 0));
    }
    let &(error, weight) = &golay2087_table()[syndrome as usize];
    if weight > 2 {
        return None;
    }
    let corrected = word ^ error;
    if ((corrected & 0xFFF) ^ golay2087_expected_check((corrected >> 12) as u8)) & 0xFFF != 0 {
        return None;
    }
    Some(((corrected >> 12) as u8, weight))
}

/// CACH is 24 bits; the 7-bit TACT field is interleaved through it.
const CACH_TACT_BITS: [usize; 7] = [0, 4, 8, 12, 14, 18, 22];

/// Nearest-neighbour decode table for the CACH Hamming(7,4) code.
const HAMMING_7_4_DECODE: [u8; 128] = [
    0, 0, 0, 1, 0, 8, 2, 4, 0, 1, 1, 1, 5, 3, 9, 1, 0, 6, 2, 10, 2, 3, 2, 2, 11, 3, 7, 1, 3, 3, 2,
    3, 0, 6, 12, 4, 5, 4, 4, 4, 5, 13, 7, 1, 5, 5, 5, 4, 6, 6, 7, 6, 14, 6, 2, 4, 7, 6, 7, 7, 5, 3,
    7, 15, 0, 8, 12, 10, 8, 8, 9, 8, 11, 13, 9, 1, 9, 8, 9, 9, 11, 10, 10, 10, 14, 8, 2, 10, 11,
    11, 11, 10, 11, 3, 9, 15, 12, 13, 12, 12, 14, 8, 12, 4, 13, 13, 12, 13, 5, 13, 9, 15, 14, 6,
    12, 10, 14, 14, 14, 15, 11, 13, 7, 15, 14, 15, 15, 15,
];

/// The 16 canonical Hamming(7,4) codewords, indexed by data value.
const HAMMING_7_4_CODEWORDS: [u8; 16] = [
    0, 11, 22, 29, 39, 44, 49, 58, 69, 78, 83, 88, 98, 105, 116, 127,
];

/// Decode the CACH preceding a burst and return the TDMA slot (1 or 2).
///
/// Only an error-free TACT codeword is trusted: the field has no stronger
/// check, and a wrong slot is worse than a missing one.
fn cach_slot(cach: &[bool]) -> Option<u8> {
    if cach.len() < 24 {
        return None;
    }
    let mut index = 0usize;
    for &position in &CACH_TACT_BITS {
        index = (index << 1) | usize::from(cach[position]);
    }
    if !HAMMING_7_4_CODEWORDS.contains(&(index as u8)) {
        return None;
    }
    let tact = HAMMING_7_4_DECODE[index];
    // TACT bit 2 is the TDMA channel; bits 1..0 are the LC start/stop code.
    Some(((tact >> 2) & 1) + 1)
}

/// Adjacent-symbol duplication over a long window, ignoring pairs inside
/// constant runs of eight or more symbols (silence and idle fill).  A
/// 2400-symbol/s stream sampled at 4800 still repeats its symbols; a real
/// 4FSK stream does not.
fn clean_dup_rate(bits: &[bool], start: usize, symbols: usize) -> f64 {
    let symbol = |i: usize| -> u8 {
        (u8::from(bits[start + 2 * i]) << 1) | u8::from(bits[start + 2 * i + 1])
    };
    let available = bits.len().saturating_sub(start) / 2;
    let n = symbols.min(available);
    if n < 2 {
        return 0.0;
    }
    let values: Vec<u8> = (0..n).map(symbol).collect();
    let mut equal = 0usize;
    let mut total = 0usize;
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        while j + 1 < n && values[j + 1] == values[i] {
            j += 1;
        }
        let run = j - i + 1;
        if run < 8 {
            equal += run - 1;
            total += run - 1;
        }
        if j + 1 < n {
            total += 1;
        }
        i = j + 1;
    }
    if total == 0 {
        0.0
    } else {
        equal as f64 / total as f64
    }
}

fn bit_at(burst: &[u8; BURST_BYTES], position: usize) -> bool {
    burst[position / 8] & (1 << (7 - position % 8)) != 0
}

#[cfg(test)]
fn set_bit_at(burst: &mut [u8; BURST_BYTES], position: usize, value: bool) {
    let mask = 1 << (7 - position % 8);
    if value {
        burst[position / 8] |= mask;
    } else {
        burst[position / 8] &= !mask;
    }
}

/// Decode the Golay(20,8) slot type: (colour code, data type).
fn slot_type(burst: &[u8; BURST_BYTES]) -> Option<(u8, u8)> {
    let mut word = 0u32;
    for position in SLOT_TYPE_LEFT.chain(SLOT_TYPE_RIGHT) {
        word = (word << 1) | u32::from(bit_at(burst, position));
    }
    let (data, _) = golay2087_decode(word)?;
    Some(((data >> 4) & 0x0F, data & 0x0F))
}

fn decode_dibits(
    dibits: &[u8],
    symbol_rate: f64,
    inverted: bool,
    out: &mut Vec<DvFrame>,
    state: &mut DmrState,
) {
    let bits = dibit_bits(dibits);
    let packed = pack_bit_words(&bits);
    let mut pos = 0usize;

    while pos + SYNC_BITS <= bits.len() {
        let sync = bits_at(&packed, pos, SYNC_BITS) & MASK_48;
        let Some((name, voice, exact, middle_errors)) = classify(sync) else {
            pos += 1;
            continue;
        };
        if pos < SYNC_OFFSET_BITS {
            pos += 1;
            continue;
        }
        let start = pos - SYNC_OFFSET_BITS;
        if start + BURST_BITS > bits.len() {
            break;
        }
        let burst = pack_bits(&bits[start..start + BURST_BITS]);
        let emb = qr1676_decode([(sync >> 40) as u8, sync as u8]);
        if !exact {
            // A near-sync needs independent confirmation: voice bursts must
            // carry a decodable EMB word (and agree with a learned colour
            // code), data bursts must carry a decodable slot type.
            if voice {
                if middle_errors > 4 {
                    pos += 1;
                    continue;
                }
                let Some((value, emb_errors)) = emb else {
                    pos += 1;
                    continue;
                };
                let color_code = (value >> 4) & 0x0F;
                let needs_trust_check = state
                    .known_color_code
                    .is_none_or(|known| known != color_code);
                if needs_trust_check {
                    // Before a colour code is established — or when a new
                    // colour code appears — the embedded word cannot be
                    // cross-checked.  A random near-sync passes the QR(16,7)
                    // decoder often enough that dPMR audio (the other
                    // 2400-symbol/s mode) produced DMR voice bursts.  Trust
                    // only an almost pristine sync, or one that is one or
                    // two symbols from a 2400-baud stream (its adjacent
                    // symbols repeat, unlike independent 4FSK data).
                    let long_start = start.saturating_sub(2000);
                    let duplicate = clean_dup_rate(&bits, long_start, 4000);
                    let trusted = middle_errors == 0
                        || (middle_errors <= 2 && duplicate <= 0.45)
                        || (middle_errors == 3 && emb_errors == 0);
                    if !trusted {
                        pos += 1;
                        continue;
                    }
                }
            } else {
                if middle_errors > 2 {
                    pos += 1;
                    continue;
                }
                if slot_type(&burst).is_none() {
                    pos += 1;
                    continue;
                }
            }
        }

        // `start` counts bits; each 4FSK symbol carries two of them.
        let mut frame = DvFrame::new(
            DvMode::Dmr,
            start as f64 / (2.0 * symbol_rate),
            format!("{name} burst"),
        );
        frame.inverted = inverted;
        frame.payload = burst.to_vec();

        let mut data_type = None;
        if !voice {
            if let Some((color_code, kind)) = slot_type(&burst) {
                frame.metadata.color_code = Some(color_code);
                state.known_color_code = Some(color_code);
                data_type = Some(kind);
            }
        } else if let Some((value, _)) = emb {
            let color_code = (value >> 4) & 0x0F;
            state.known_color_code = Some(color_code);
            frame.metadata.color_code = Some(color_code);
        }
        if start >= 24 {
            if let Some(slot) = cach_slot(&bits[start - 24..start]) {
                frame.metadata.slot = Some(slot);
            }
        }

        // Try the two link-control masks.  A successful RS(12,9) check is a
        // very strong indication that this burst carries a full LC.
        if let Some(lc) = bptc_decode(&burst) {
            if let Some((kind, flco, src, dst)) = decode_lc(&lc) {
                frame.metadata.source_id = Some(src);
                frame.metadata.destination_id = Some(dst);
                if flco == 0 {
                    frame.metadata.talkgroup = Some(dst);
                }
                frame.frame_type = match (voice, kind) {
                    (true, _) => format!("{name} voice LC"),
                    (false, LcKind::Header) => format!("{name} LC"),
                    (false, LcKind::Terminator) => format!("{name} terminator LC"),
                };
            } else if !voice {
                let mut decoded = false;
                if data_type == Some(0)
                    && let Some(pi) = decode_pi_header(&lc)
                {
                    frame.metadata.encrypted = Some(true);
                    frame.metadata.destination_id = Some(pi.destination);
                    frame.frame_type = format!(
                        "{name} PI header algid=0x{:02X} keyid=0x{:02X}",
                        pi.algid, pi.keyid
                    );
                    decoded = true;
                }
                if !decoded
                    && data_type == Some(4)
                    && let Some(header) = decode_mbc_header(&lc)
                {
                    let bits = lc_bits(&lc);
                    state.mbc_accum = Some(bits[..80].to_vec());
                    state.mbc_abs = (header.fid == 0
                        && (csbk_grant_name(header.opcode, header.fid).is_some()
                            || header.opcode == 0x28))
                        .then_some(header.opcode);
                    frame.frame_type = format!(
                        "{name} MBC header opcode=0x{:02X} fid=0x{:02X} lb={} pf={}",
                        header.opcode,
                        header.fid,
                        u8::from(header.last),
                        u8::from(header.pf)
                    );
                    decoded = true;
                }
                if !decoded && data_type == Some(5) {
                    if let Some(accumulated) = state.mbc_accum.as_mut() {
                        let block = lc_bits(&lc);
                        // Each continuation block has its own 16-bit CRC over
                        // its 96 bits; append only the 80 protected data bits
                        // so intermediate CRCs never pollute the payload or
                        // the next block's CRC check.
                        if csbk_crc16(&block) != 0 {
                            frame.frame_type = format!("{name} MBC data CRC error");
                            frame.valid = false;
                            state.mbc_accum = None;
                            state.mbc_abs = None;
                        } else {
                            // Bits 0..8 are the continuation control byte;
                            // bits 8..80 are the 72 payload bits.
                            accumulated.extend_from_slice(&block[8..80]);
                            if block[0] != 0 {
                                let payload_bits: Vec<bool> =
                                    accumulated[80..].iter().map(|&bit| bit != 0).collect();
                                let payload = pack_bits_msb(&payload_bits);
                                frame.frame_type = format!(
                                    "{name} MBC data {} bytes={}",
                                    payload.len(),
                                    hex_bytes(&payload)
                                );
                                frame.payload = payload;
                                if state.mbc_abs.take().is_some()
                                    && let Some(abs) = decode_absolute_channel(&block)
                                {
                                    let index = usize::from(abs.lcn) & 0x0FFF;
                                    state.lcn_map[index] = Some((abs.downlink_hz, abs.uplink_hz));
                                    frame.metadata.channel = Some(abs.lcn);
                                    frame.metadata.frequency_hz = Some(abs.downlink_hz);
                                    frame.metadata.uplink_hz = Some(abs.uplink_hz);
                                    frame.frame_type.push_str(&format!(
                                        " ABS_CHAN lcn={} freq={} uplink={}",
                                        abs.lcn, abs.downlink_hz, abs.uplink_hz
                                    ));
                                }
                                state.mbc_abs = None;
                                state.mbc_accum = None;
                            } else {
                                frame.frame_type = format!("{name} MBC data (more)");
                            }
                        }
                    } else {
                        frame.frame_type = format!("{name} MBC data without header");
                    }
                    decoded = true;
                }
                if !decoded && let Some(csbk) = decode_csbk(&lc) {
                    if let Some(source) = csbk.source {
                        frame.metadata.source_id = Some(source);
                    }
                    if let Some(group) = csbk.group {
                        frame.metadata.destination_id = Some(group);
                        frame.metadata.talkgroup = Some(group);
                    } else if let Some(destination) = csbk.destination {
                        frame.metadata.destination_id = Some(destination);
                    }
                    if let Some(channel) = csbk.channel {
                        frame.metadata.channel = Some(channel);
                    }
                    if let Some(slot) = csbk.slot {
                        frame.metadata.slot = Some(slot);
                    }
                    if let Some(emergency) = csbk.emergency {
                        frame.metadata.emergency = Some(emergency);
                    }
                    frame.frame_type = format!(
                        "{name} CSBK opcode=0x{:02X} fid=0x{:02X}",
                        csbk.opcode, csbk.fid
                    );
                    if let Some(label) = csbk.label {
                        frame.frame_type.push_str(&format!(" {label}"));
                    }
                    if csbk_grant_name(csbk.opcode, csbk.fid).is_some() {
                        if let Some(channel) = csbk.channel {
                            frame.frame_type.push_str(&format!(" ch={channel}"));
                        }
                        if let Some(slot) = csbk.slot {
                            frame.frame_type.push_str(&format!(" slot={slot}"));
                        }
                        if let Some(group) = csbk.group {
                            frame.frame_type.push_str(&format!(" tg={group}"));
                        } else if let Some(destination) = csbk.destination {
                            frame.frame_type.push_str(&format!(" target={destination}"));
                        }
                        if let Some(source) = csbk.source {
                            frame.frame_type.push_str(&format!(" src={source}"));
                        }
                        if csbk.emergency == Some(true) {
                            frame.frame_type.push_str(" emergency");
                        }
                        if let Some(channel) = csbk.channel
                            && let Some(Some((downlink, uplink))) =
                                state.lcn_map.get(usize::from(channel)).copied()
                        {
                            frame.metadata.frequency_hz = Some(downlink);
                            frame.metadata.uplink_hz = Some(uplink);
                            frame
                                .frame_type
                                .push_str(&format!(" freq_hz={downlink} uplink_hz={uplink}"));
                        }
                    }
                    if let Some(detail) = &csbk.detail {
                        frame.frame_type.push_str(&format!(" {detail}"));
                    }
                }
            }
        }

        out.push(frame);
        pos = start + BURST_BITS - SYNC_BITS;
    }
}

// ---------------------------------------------------------------------------
// BPTC(196,96) block code
// ---------------------------------------------------------------------------

fn bptc_decode(burst: &[u8; BURST_BYTES]) -> Option<[u8; 12]> {
    let mut raw = [false; 196];
    let mut reader = BitReader::new(burst, true);

    // First thirteen bytes.
    for i in 0..104 {
        raw[i] = reader.bit();
    }
    // Two bits from byte 20 replace raw[98], raw[99].
    let mut r20 = BitReader::new(&burst[20..21], true);
    let bits20: Vec<bool> = (0..8).map(|_| r20.bit()).collect();
    raw[98] = bits20[6];
    raw[99] = bits20[7];
    // Bytes 21..33.
    let mut tail = BitReader::new(&burst[21..], true);
    for i in 100..196 {
        raw[i] = tail.bit();
    }

    let mut de = [false; 196];
    for a in 0..196 {
        de[a] = raw[(a * 181) % 196];
    }

    let mut fixing = true;
    let mut rounds = 0;
    while fixing && rounds < 5 {
        fixing = false;
        for c in 0..15 {
            let mut col = [false; 13];
            let mut pos = c + 1;
            for item in &mut col {
                *item = de[pos];
                pos += 15;
            }
            if hamming_decode_13_9(&mut col) {
                let mut pos = c + 1;
                for item in col {
                    de[pos] = item;
                    pos += 15;
                }
                fixing = true;
            }
        }
        for r in 0..9 {
            let pos = r * 15 + 1;
            let mut row = [false; 15];
            row.copy_from_slice(&de[pos..pos + 15]);
            if hamming_decode_15_11(&mut row) {
                de[pos..pos + 15].copy_from_slice(&row);
                fixing = true;
            }
        }
        rounds += 1;
    }

    let mut data = Vec::with_capacity(96);
    for range in [
        4..=11,
        16..=26,
        31..=41,
        46..=56,
        61..=71,
        76..=86,
        91..=101,
        106..=116,
        121..=131,
    ] {
        for a in range {
            data.push(de[a]);
        }
    }
    let bytes = crate::bits::pack_bits_msb(&data);
    if bytes.len() < 12 {
        return None;
    }
    let mut out = [0u8; 12];
    out.copy_from_slice(&bytes[..12]);
    Some(out)
}

// ---------------------------------------------------------------------------
// CSBK (control signalling block)
// ---------------------------------------------------------------------------

/// The last 16 CSBK bits are XORed with this mask before the CRC check.
const CSBK_CRC_MASK: [u8; 16] = [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1];

struct Csbk {
    opcode: u8,
    fid: u8,
    source: Option<u32>,
    group: Option<u32>,
    /// Tier III standard grant destination (talkgroup or radio).
    destination: Option<u32>,
    /// Tier III standard channel grant: 12-bit channel number.
    channel: Option<u16>,
    /// Tier III standard channel grant: 1-based timeslot.
    slot: Option<u8>,
    /// Tier III voice grant emergency flag.
    emergency: Option<bool>,
    /// Human-readable standard CSBK name.
    label: Option<&'static str>,
    /// Extra decoded fields for non-grant standard messages.
    detail: Option<String>,
}

/// Name a Motorola Connect Plus (FID 6) CSBK message.
fn csbk_connect_plus_name(opcode: u8) -> Option<&'static str> {
    match opcode {
        0x01 => Some("CONPLUS_NEIGHBOR_REPORT"),
        0x03 => Some("CONPLUS_VOICE_CHANNEL_USER"),
        0x06 => Some("CONPLUS_DATA_CHANNEL_GRANT"),
        0x0A => Some("CONPLUS_OTA_ANNOUNCEMENT"),
        0x0C => Some("CONPLUS_TERMINATE_CHANNEL_GRANT"),
        0x10 => Some("CONPLUS_CSBKO_16"),
        0x11 => Some("CONPLUS_REGISTRATION_REQUEST"),
        0x12 => Some("CONPLUS_REGISTRATION_RESPONSE"),
        0x18 => Some("CONPLUS_TALKGROUP_AFFILIATION"),
        0x1C => Some("CONPLUS_DATA_WINDOW_ANNOUNCEMENT"),
        0x1D => Some("CONPLUS_DATA_WINDOW_GRANT"),
        _ => None,
    }
}

/// Name a Motorola Capacity Plus / Capacity Max (FID 16) CSBK message.
fn csbk_capacity_name(opcode: u8) -> Option<&'static str> {
    match opcode {
        0x19 => Some("CAPMAX_ALOHA"),
        0x1F => Some("CAPLUS_CALL_ALERT"),
        0x20 => Some("CAPLUS_CALL_ALERT_ACK"),
        0x21 => Some("CAPMAX_CHANNEL_UPDATE_OPEN"),
        0x22 => Some("CAPMAX_CHANNEL_UPDATE_ADVANTAGE"),
        0x29 => Some("CAPLUS_DATA_WINDOW_ANNOUNCEMENT"),
        0x2A => Some("CAPLUS_DATA_WINDOW_GRANT"),
        0x3B => Some("CAPLUS_NEIGHBOR_REPORT"),
        0x3C => Some("CAPLUS_CSBKO_60"),
        0x3D => Some("CAPLUS_PREAMBLE"),
        0x3E => Some("CAPLUS_SITE_STATUS"),
        _ => None,
    }
}

/// Name a standard (FID 0) CSBK message.
fn csbk_standard_name(opcode: u8, fid: u8) -> Option<&'static str> {
    if fid != 0 {
        return None;
    }
    match opcode {
        0x03 => Some("FEATURE_NOT_SUPPORTED"),
        0x04 => Some("UU_V_SERVICE_REQ"),
        0x05 => Some("UU_V_SERVICE_RESP"),
        0x07 => Some("CHANNEL_TIMING"),
        0x19 => Some("ALOHA"),
        0x1A => Some("UDT_OUT_HEADER"),
        0x1B => Some("UDT_IN_HEADER"),
        0x1C => Some("AHOY"),
        0x1E => Some("ACTIVATION"),
        0x1F => Some("RANDOM_ACCESS_REQ"),
        0x20 => Some("ACK_RESP_OUT_TSCC"),
        0x21 => Some("ACK_RESP_IN_TSCC"),
        0x22 => Some("ACK_RESP_OUT_PAYLOAD"),
        0x23 => Some("ACK_RESP_IN_PAYLOAD"),
        0x24 => Some("UDT_OUT_DGNA"),
        0x25 => Some("UDT_IN_DGNA"),
        0x26 => Some("NACK_RESP"),
        0x28 => Some("ANNOUNCEMENT"),
        0x2A => Some("MAINTENANCE"),
        0x2E => Some("CLEAR"),
        0x2F => Some("PROTECT"),
        0x39 => Some("MOVE_TSCC"),
        0x3D => Some("PREAMBLE"),
        _ => csbk_grant_name(opcode, fid),
    }
}

/// Name a standard Tier III CSBK channel grant (vendor standard, FID 0).
fn csbk_grant_name(opcode: u8, fid: u8) -> Option<&'static str> {
    if fid != 0 {
        return None;
    }
    match opcode {
        0x30 => Some("PRIVATE_VOICE_CHANNEL_GRANT"),
        0x31 => Some("TALKGROUP_VOICE_CHANNEL_GRANT"),
        0x32 => Some("BROADCAST_TALKGROUP_VOICE_CHANNEL_GRANT"),
        0x33 => Some("PRIVATE_DATA_CHANNEL_GRANT"),
        0x34 => Some("TALKGROUP_DATA_CHANNEL_GRANT"),
        0x35 => Some("DUPLEX_PRIVATE_VOICE_CHANNEL_GRANT"),
        0x36 => Some("DUPLEX_PRIVATE_DATA_CHANNEL_GRANT"),
        0x37 => Some("PRIVATE_DATA_CHANNEL_GRANT_MULTI"),
        0x38 => Some("TALKGROUP_DATA_CHANNEL_GRANT_MULTI"),
        _ => None,
    }
}

/// True for the grant opcodes whose destination is a talkgroup.
fn csbk_is_talkgroup_grant(opcode: u8) -> bool {
    matches!(opcode, 0x31 | 0x32 | 0x34 | 0x38)
}

/// The last 16 PI-header bits are XORed with this mask before the CRC check.
const PI_HEADER_CRC_MASK: [u8; 16] = [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1];

/// The last 16 multi-block-control header bits are XORed with this mask
/// before the CRC check (OP25's `MBC_HEADER_CRC_MASK`).
const MBC_HEADER_CRC_MASK: [u8; 16] = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];

struct MbcHeader {
    /// Last-block indicator.
    last: bool,
    /// Protect flag.
    pf: bool,
    /// CSBKO opcode.
    opcode: u8,
    /// Feature ID.
    fid: u8,
}

struct PiHeader {
    algid: u8,
    keyid: u8,
    destination: u32,
}

fn decode_pi_header(lc: &[u8; 12]) -> Option<PiHeader> {
    let mut bits = lc_bits(lc);
    for (bit, &mask) in bits[80..].iter_mut().zip(PI_HEADER_CRC_MASK.iter()) {
        *bit ^= mask;
    }
    if csbk_crc16(&bits) != 0 {
        return None;
    }
    let pack = |start: usize, end: usize| -> u32 {
        bits[start..end]
            .iter()
            .fold(0u32, |acc, &bit| (acc << 1) | u32::from(bit))
    };
    let algid = pack(0, 8) as u8;
    let keyid = pack(16, 24) as u8;
    let destination = pack(56, 80);
    Some(PiHeader {
        algid,
        keyid,
        destination,
    })
}

/// DMR CRC-16 over a bit array (poly 0x1021, init 0, final XOR 0xFFFF).
fn csbk_crc16(bits: &[u8]) -> u16 {
    let poly: u32 = (1 << 12) | (1 << 5) | 1;
    let mut crc: u32 = 0;
    for &bit in bits {
        crc = ((crc << 1) | u32::from(bit & 1)) & 0x1FFFF;
        if crc & 0x10000 != 0 {
            crc = (crc & 0xFFFF) ^ poly;
        }
    }
    ((crc ^ 0xFFFF) & 0xFFFF) as u16
}

fn decode_csbk(lc: &[u8; 12]) -> Option<Csbk> {
    let mut bits = lc_bits(lc);
    for (bit, &mask) in bits[80..].iter_mut().zip(CSBK_CRC_MASK.iter()) {
        *bit ^= mask;
    }
    if csbk_crc16(&bits) != 0 {
        return None;
    }
    let field = |start: usize, end: usize| -> u32 {
        bits[start..end]
            .iter()
            .fold(0u32, |acc, &bit| (acc << 1) | u32::from(bit))
    };
    let opcode = field(2, 8) as u8;
    let fid = field(8, 16) as u8;
    let mut csbk = Csbk {
        opcode,
        fid,
        source: None,
        group: None,
        destination: None,
        channel: None,
        slot: None,
        emergency: None,
        label: if fid == 0x06 {
            csbk_connect_plus_name(opcode)
        } else if fid == 0x10 {
            csbk_capacity_name(opcode)
        } else {
            csbk_standard_name(opcode, fid)
        },
        detail: None,
    };
    if fid == 0x10 {
        csbk.detail = match opcode {
            0x19 => Some(format!(
                "ts_sync={} ver={} active={} mask=0x{:02X} svc={} wait={}",
                u8::from(bits[18] != 0),
                field(19, 22),
                u8::from(bits[23] != 0),
                field(24, 29),
                field(29, 31),
                field(31, 35)
            )),
            0x21 => Some(format!(
                "ch={} tg1={} tg2={}",
                field(16, 28),
                field(32, 56),
                field(56, 80)
            )),
            0x22 => Some(format!(
                "ch1={} tg1a={} tg1b={} ch2={} tg2a={} tg2b={}",
                field(16, 28),
                field(28, 38),
                field(38, 48),
                field(48, 60),
                field(60, 70),
                field(70, 80)
            )),
            0x29 | 0x2A => Some(format!(
                "target={} window={} superframe={}",
                field(24, 40),
                field(40, 48),
                field(48, 56)
            )),
            0x3D => Some(format!(
                "radio={} blocks={} target={} src={}",
                u8::from(bits[17] != 0),
                field(18, 23),
                field(40, 56),
                field(64, 80)
            )),
            0x3E => Some(format!(
                "segment={} rest_lsn={} bitmap=0x{:04X}",
                field(16, 18),
                field(19, 24),
                field(24, 40)
            )),
            _ => None,
        };
    } else if fid == 0x06 {
        // Motorola Connect Plus: 16-bit radio/talkgroup fields.
        match opcode {
            0x03 => {
                csbk.source = Some(field(16, 32));
                csbk.group = Some(field(40, 56));
                csbk.detail = Some(format!("logical_slot={}", field(64, 69)));
            }
            0x06 => {
                csbk.destination = Some(field(16, 32));
                csbk.detail = Some(format!("logical_slot={}", field(40, 45)));
            }
            0x0C => {
                csbk.destination = Some(field(16, 32));
            }
            0x11 | 0x12 => {
                csbk.source = Some(field(16, 32));
                csbk.destination = Some(field(40, 56));
            }
            0x18 => {
                csbk.source = Some(field(16, 32));
                csbk.group = Some(field(40, 56));
            }
            0x1C => {
                csbk.detail = Some(format!(
                    "window={} superframe={} repeater={} target={}",
                    field(16, 23),
                    field(24, 28),
                    field(28, 32),
                    field(32, 48)
                ));
            }
            0x1D => {
                csbk.destination = Some(field(16, 32));
                csbk.detail = Some(format!(
                    "superframe={} window={}",
                    field(48, 52),
                    field(70, 75)
                ));
            }
            _ => {}
        }
    } else if csbk_grant_name(opcode, fid).is_some() {
        // Tier III channel grant: channel 16..27, timeslot bit 28,
        // emergency bit 30, destination 32..55, source 56..79.
        let destination = field(32, 56);
        csbk.source = Some(field(56, 80));
        csbk.destination = Some(destination);
        csbk.channel = Some(field(16, 28) as u16);
        csbk.slot = Some((bits[28] + 1) as u8);
        if matches!(opcode, 0x30 | 0x31 | 0x32 | 0x35) {
            csbk.emergency = Some(bits[30] != 0);
        }
        if csbk_is_talkgroup_grant(opcode) {
            csbk.group = Some(destination);
        }
    } else if fid == 0 {
        csbk.detail = match opcode {
            0x19 => Some(format!(
                "ts_sync={} ver={} active={} mask=0x{:02X} svc={} wait={}",
                u8::from(bits[18] != 0),
                field(19, 22),
                u8::from(bits[23] != 0),
                field(24, 29),
                field(29, 31),
                field(31, 35)
            )),
            0x28 => Some(format!(
                "announce={} reg={} backoff={}",
                field(16, 21),
                u8::from(bits[35] != 0),
                field(36, 40)
            )),
            0x2E => {
                let channel = field(16, 28) as u16;
                csbk.channel = Some(channel);
                Some(format!("ch={channel} tg={}", u8::from(bits[31] != 0)))
            }
            0x2F => Some(format!(
                "kind=0x{:X} tg={}",
                field(28, 31),
                u8::from(bits[31] != 0)
            )),
            0x39 => {
                let channel = field(44, 56) as u16;
                csbk.channel = Some(channel);
                Some(format!(
                    "ch={channel} radio={} reg={} backoff={}",
                    field(56, 80),
                    u8::from(bits[35] != 0),
                    field(36, 40)
                ))
            }
            0x3D => {
                let destination = field(32, 56);
                let source = field(56, 80);
                csbk.destination = Some(destination);
                csbk.source = Some(source);
                Some(format!(
                    "data={} radio={} blocks={} target={destination} src={source}",
                    u8::from(bits[16] != 0),
                    u8::from(bits[17] != 0),
                    field(24, 32)
                ))
            }
            _ => None,
        };
    }
    Some(csbk)
}

fn lc_bits(lc: &[u8; 12]) -> [u8; 96] {
    let mut bits = [0u8; 96];
    for (index, bit) in bits.iter_mut().enumerate() {
        *bit = (lc[index / 8] >> (7 - index % 8)) & 1;
    }
    bits
}

fn decode_mbc_header(lc: &[u8; 12]) -> Option<MbcHeader> {
    let mut bits = lc_bits(lc);
    for (bit, &mask) in bits[80..].iter_mut().zip(MBC_HEADER_CRC_MASK.iter()) {
        *bit ^= mask;
    }
    if csbk_crc16(&bits) != 0 {
        return None;
    }
    let field = |start: usize, end: usize| -> u32 {
        bits[start..end]
            .iter()
            .fold(0u32, |acc, &bit| (acc << 1) | u32::from(bit))
    };
    Some(MbcHeader {
        // CSBK/MBC bit 0 is the last-block flag and bit 1 the protect flag.
        last: bits[0] != 0,
        pf: bits[1] != 0,
        opcode: field(2, 8) as u8,
        fid: field(8, 16) as u8,
    })
}

/// Absolute channel parameters carried by an MBC continuation block.
struct AbsChannel {
    lcn: u16,
    downlink_hz: u64,
    uplink_hz: u64,
}

/// Decode the 80-bit Absolute Channel Parameters structure: LCN (bits
/// 22..33), uplink MHz (34..43) and 125 Hz units (44..56), downlink MHz
/// (57..66) and 125 Hz units (67..79).
fn decode_absolute_channel(bits: &[u8; 96]) -> Option<AbsChannel> {
    let field = |start: usize, end: usize| -> u64 {
        bits[start..end]
            .iter()
            .fold(0u64, |acc, &bit| (acc << 1) | u64::from(bit))
    };
    let lcn = field(22, 34) as u16;
    let uplink_hz = field(34, 44) * 1_000_000 + field(44, 57) * 125;
    let downlink_hz = field(57, 67) * 1_000_000 + field(67, 80) * 125;
    (downlink_hz > 0).then_some(AbsChannel {
        lcn,
        downlink_hz,
        uplink_hz,
    })
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02X}")).collect()
}

// ---------------------------------------------------------------------------
// Reed-Solomon (12,9) over GF(2^8)
// ---------------------------------------------------------------------------

fn gf_exp() -> &'static [u8; 512] {
    use std::sync::OnceLock;
    static EXP: OnceLock<[u8; 512]> = OnceLock::new();
    EXP.get_or_init(|| {
        let mut exp = [0u8; 512];
        let mut x: u16 = 1;
        for i in 0..255 {
            exp[i] = x as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        exp
    })
}

fn gf_log() -> &'static [u8; 256] {
    use std::sync::OnceLock;
    static LOG: OnceLock<[u8; 256]> = OnceLock::new();
    LOG.get_or_init(|| {
        let mut log = [0u8; 256];
        for i in 0..255 {
            log[gf_exp()[i] as usize] = i as u8;
        }
        log
    })
}

fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let i = gf_log()[a as usize] as usize;
    let j = gf_log()[b as usize] as usize;
    gf_exp()[i + j]
}

const RS_POLY: [u8; 4] = [64, 56, 14, 1];

fn rs129_parity(data: &[u8; 12]) -> [u8; 3] {
    let mut parity = [0u8; 4];
    for &byte in &data[..9] {
        let d = byte ^ parity[2];
        for j in (1..3).rev() {
            parity[j] = parity[j - 1] ^ gf_mul(RS_POLY[j], d);
        }
        parity[0] = gf_mul(RS_POLY[0], d);
    }
    [parity[2], parity[1], parity[0]]
}

fn rs129_check(data: &[u8; 12]) -> bool {
    let parity = rs129_parity(data);
    data[9] == parity[0] && data[10] == parity[1] && data[11] == parity[2]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LcKind {
    Header,
    Terminator,
}

fn decode_lc(lc: &[u8; 12]) -> Option<(LcKind, u8, u32, u32)> {
    // Voice LC header or terminator mask, whichever validates.
    for (kind, mask) in [
        (LcKind::Header, VOICE_LC_HEADER_CRC_MASK),
        (LcKind::Terminator, TERMINATOR_LC_CRC_MASK),
    ] {
        let mut candidate = *lc;
        for i in 0..3 {
            candidate[9 + i] ^= mask[i];
        }
        if rs129_check(&candidate) {
            let flco = candidate[0] & 0x3F;
            let dst = (u32::from(candidate[3]) << 16)
                | (u32::from(candidate[4]) << 8)
                | u32::from(candidate[5]);
            let src = (u32::from(candidate[6]) << 16)
                | (u32::from(candidate[7]) << 8)
                | u32::from(candidate[8]);
            return Some((kind, flco, src, dst));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

fn hamming_encode_15_11(d: &mut [bool]) {
    crate::dv::fec::hamming_encode_15_11(d);
}

fn hamming_encode_13_9(d: &mut [bool]) {
    crate::dv::fec::hamming_encode_13_9(d);
}

fn bptc_encode(data: &[u8; 12]) -> [u8; BURST_BYTES] {
    let bits = crate::dv::demod::bytes_to_bits_msb(data);
    let mut de = [false; 196];
    let mut pos = 0;
    for range in [
        4..=11,
        16..=26,
        31..=41,
        46..=56,
        61..=71,
        76..=86,
        91..=101,
        106..=116,
        121..=131,
    ] {
        for a in range {
            de[a] = bits[pos];
            pos += 1;
        }
    }

    for r in 0..9 {
        let pos = r * 15 + 1;
        let mut row = [false; 15];
        row.copy_from_slice(&de[pos..pos + 15]);
        hamming_encode_15_11(&mut row);
        de[pos..pos + 15].copy_from_slice(&row);
    }
    for c in 0..15 {
        let mut col = [false; 13];
        let mut pos = c + 1;
        for item in &mut col {
            *item = de[pos];
            pos += 15;
        }
        hamming_encode_13_9(&mut col);
        let mut pos = c + 1;
        for item in col {
            de[pos] = item;
            pos += 15;
        }
    }

    let mut raw = [false; 196];
    for a in 0..196 {
        raw[(a * 181) % 196] = de[a];
    }

    let mut out = [0u8; BURST_BYTES];
    let first = crate::bits::pack_bits_msb(&raw[..104]);
    out[..13].copy_from_slice(&first);
    let byte = crate::bits::pack_bits_msb(&raw[96..104]);
    out[12] = (out[12] & 0x3F) | (byte[0] & 0xC0);
    out[20] = (out[20] & 0xFC) | ((byte[0] >> 4) & 0x03);
    let second = crate::bits::pack_bits_msb(&raw[100..196]);
    out[21..33].copy_from_slice(&second);
    out
}

fn build_lc(flco: u8, src: u32, dst: u32, mask: [u8; 3]) -> [u8; 12] {
    let mut lc = [0u8; 12];
    lc[0] = flco & 0x3F;
    lc[3] = (dst >> 16) as u8;
    lc[4] = (dst >> 8) as u8;
    lc[5] = dst as u8;
    lc[6] = (src >> 16) as u8;
    lc[7] = (src >> 8) as u8;
    lc[8] = src as u8;
    let parity = rs129_parity(&lc);
    lc[9] = parity[0] ^ mask[0];
    lc[10] = parity[1] ^ mask[1];
    lc[11] = parity[2] ^ mask[2];
    lc
}

fn insert_sync(burst: &mut [u8; BURST_BYTES], sync: u64) {
    for i in 0..SYNC_BITS {
        let bit = (sync >> (SYNC_BITS - 1 - i)) & 1 != 0;
        let pos = SYNC_OFFSET_BITS + i;
        let byte = pos / 8;
        let shift = 7 - pos % 8;
        if bit {
            burst[byte] |= 1 << shift;
        } else {
            burst[byte] &= !(1 << shift);
        }
    }
}

fn burst_to_symbols(burst: &[u8; BURST_BYTES]) -> Vec<f32> {
    let mut bits = Vec::with_capacity(BURST_BITS);
    for byte in burst {
        for i in (0..8).rev() {
            bits.push((byte >> i) & 1 != 0);
        }
    }
    bits.chunks(2)
        .map(|pair| {
            let mut d = u8::from(pair[0]) << 1;
            if pair.len() > 1 {
                d |= u8::from(pair[1]);
            }
            match d {
                1 => 3.0,
                0 => 1.0,
                2 => -1.0,
                _ => -3.0,
            }
        })
        .collect()
}

/// Build a DMR voice LC header burst for the given IDs.  Returns symbols.
pub fn encode_voice_lc_burst(src: u32, dst: u32, talkgroup: bool) -> Vec<f32> {
    let flco = if talkgroup { 0 } else { 3 };
    let lc = build_lc(flco, src, dst, VOICE_LC_HEADER_CRC_MASK);
    let mut burst = bptc_encode(&lc);
    insert_sync(&mut burst, BS_VOICE_SYNC);
    burst_to_symbols(&burst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rs129_roundtrip() {
        let lc = build_lc(0, 0x654321, 0x123456, VOICE_LC_HEADER_CRC_MASK);
        let mut check = lc;
        for i in 0..3 {
            check[9 + i] ^= VOICE_LC_HEADER_CRC_MASK[i];
        }
        assert!(rs129_check(&check));
    }

    #[test]
    fn bptc_roundtrip() {
        let lc = build_lc(0, 0x654321, 0x123456, VOICE_LC_HEADER_CRC_MASK);
        let burst = bptc_encode(&lc);
        let decoded = bptc_decode(&burst).expect("BPTC decode failed");
        assert_eq!(decoded, lc);
    }

    fn data_burst_with_slot_type(color_code: u8, flips: &[usize]) -> Vec<f32> {
        let mut burst = [0u8; BURST_BYTES];
        insert_sync(&mut burst, BS_DATA_SYNC);
        // Slot-type data: colour code in the high nibble, type 1 in the low.
        let slot = golay2087_encode((color_code << 4) | 0x1);
        let positions: Vec<usize> = SLOT_TYPE_LEFT.chain(SLOT_TYPE_RIGHT).collect();
        for (i, &position) in positions.iter().enumerate() {
            let mut bit = (slot >> (19 - i)) & 1 != 0;
            if flips.contains(&i) {
                bit = !bit;
            }
            set_bit_at(&mut burst, position, bit);
        }
        burst_to_symbols(&burst)
    }

    fn bits_to_symbols(bits: &[u8]) -> Vec<f32> {
        bits.chunks(2)
            .map(
                |pair| match (pair[0] << 1) | pair.get(1).copied().unwrap_or(0) {
                    1 => 3.0,
                    0 => 1.0,
                    2 => -1.0,
                    _ => -3.0,
                },
            )
            .collect()
    }

    fn frame_with_cach(color_code: u8, channel: u8, corrupt_cach: bool) -> Vec<f32> {
        let mut burst = [0u8; BURST_BYTES];
        insert_sync(&mut burst, BS_DATA_SYNC);
        let slot = golay2087_encode((color_code << 4) | 0x1);
        for (i, position) in SLOT_TYPE_LEFT.chain(SLOT_TYPE_RIGHT).enumerate() {
            set_bit_at(&mut burst, position, (slot >> (19 - i)) & 1 != 0);
        }

        let mut bits = vec![0u8; 24];
        let tact = (channel & 1) << 2;
        let code = HAMMING_7_4_CODEWORDS[tact as usize];
        for (i, &position) in CACH_TACT_BITS.iter().enumerate() {
            bits[position] = (code >> (6 - i)) & 1;
        }
        if corrupt_cach {
            let position = CACH_TACT_BITS[2];
            bits[position] ^= 1;
        }
        for byte in burst {
            for i in (0..8).rev() {
                bits.push((byte >> i) & 1);
            }
        }
        bits_to_symbols(&bits)
    }

    #[test]
    fn hamming_7_4_canonical_words_are_error_free() {
        for (data, &code) in HAMMING_7_4_CODEWORDS.iter().enumerate() {
            assert_eq!(HAMMING_7_4_DECODE[code as usize], data as u8);
        }
    }

    #[test]
    fn cach_reports_the_tdma_slot() {
        for (channel, slot) in [(0u8, 1u8), (1, 2)] {
            let out = decode(&frame_with_cach(5, channel, false), 4800.0);
            let frame = out
                .iter()
                .find(|f| f.metadata.color_code == Some(5))
                .expect("data burst not decoded");
            assert_eq!(frame.metadata.slot, Some(slot), "channel {channel}");
        }
    }

    #[test]
    fn corrupt_cach_does_not_invent_a_slot() {
        let out = decode(&frame_with_cach(5, 1, true), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.color_code == Some(5))
            .expect("data burst not decoded");
        assert_eq!(frame.metadata.slot, None);
    }

    fn sync_with_embedded(color: u8, pi: bool, lcss: u8) -> u64 {
        let value = (color << 4) | (if pi { 0x08 } else { 0 }) | ((lcss & 3) << 1);
        let codeword = QR1676_ENCODE[usize::from(value >> 1)];
        let middle = (BS_VOICE_SYNC >> 8) & 0xFFFF_FFFF;
        (u64::from(codeword >> 8) << 40) | (middle << 8) | u64::from(codeword & 0xFF)
    }

    fn embedded_voice_burst(color: u8) -> [u8; BURST_BYTES] {
        let mut burst = [0u8; BURST_BYTES];
        insert_sync(&mut burst, sync_with_embedded(color, false, 0));
        for i in 0..72 {
            set_bit_at(&mut burst, i, i % 2 == 0);
        }
        burst
    }

    #[test]
    fn qr1676_decodes_reference_codewords() {
        for value in [0usize, 8, 0x18, 0x30, 0x7F] {
            let codeword = QR1676_ENCODE[value];
            let data = [(codeword >> 8) as u8, (codeword & 0xFF) as u8];
            assert_eq!(qr1676_decode(data), Some(((value as u8) << 1, 0)));
            // All sixteen bits belong to the QR(16,7) codeword.
            for bit in 0..16 {
                let mut damaged = data;
                damaged[bit / 8] ^= 1 << (7 - bit % 8);
                let (decoded, errors) = qr1676_decode(damaged).expect("one bit corrected");
                assert_eq!(decoded, (value as u8) << 1);
                assert_eq!(errors, 1);
            }
        }
    }

    #[test]
    fn qr1676_uses_low_bit_and_rejects_three_bit_damage() {
        // Value 1 is codeword 0x0273; flip only its LSB.
        assert_eq!(qr1676_decode([0x02, 0x72]), Some((2, 1)));
        // Bits 0, 1 and 2 of 0x0273 flipped: distance 3 from every
        // valid codeword (minimum distance 6), so it must be rejected.
        assert_eq!(qr1676_decode([0x02, 0x74]), None);
    }

    #[test]
    fn voice_burst_reports_embedded_colour_code() {
        let out = decode(&burst_to_symbols(&embedded_voice_burst(3)), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("voice"))
            .expect("voice burst not decoded");
        assert_eq!(frame.metadata.color_code, Some(3));
    }

    #[test]
    fn voice_burst_survives_middle_sync_errors() {
        let mut burst = embedded_voice_burst(5);
        for position in [120, 130, 140] {
            let flipped = !bit_at(&burst, position);
            set_bit_at(&mut burst, position, flipped);
        }
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("voice"))
            .expect("voice burst with damaged sync not decoded");
        assert_eq!(frame.metadata.color_code, Some(5));
    }

    fn damage_sync(burst: &mut [u8; BURST_BYTES], middle: &[usize], embedded: bool) {
        for &position in middle {
            let flipped = !bit_at(burst, position);
            set_bit_at(burst, position, flipped);
        }
        if embedded {
            // Sync byte 0 of the embedded word starts at burst bit 108.
            let flipped = !bit_at(burst, 110);
            set_bit_at(burst, 110, flipped);
        }
    }

    #[test]
    fn weak_sync_without_a_known_colour_code_is_rejected() {
        // Four middle-sync errors and one embedded-word error before any
        // checked burst has established a colour code: this is the
        // signature of a random near-sync (dPMR audio produced these), not
        // a weak voice burst.
        let mut burst = embedded_voice_burst(5);
        damage_sync(&mut burst, &[120, 124, 128, 132], true);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        assert!(
            !out.iter().any(|frame| frame.frame_type.contains("voice")),
            "damaged sync with a damaged EMB produced {:?}",
            out.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );
    }

    #[test]
    fn weak_voice_sync_after_a_known_colour_code_is_kept() {
        // The same weak burst, but a data burst first teaches the colour
        // code, so the embedded word can be cross-checked.
        let mut symbols = data_burst_with_slot_type(5, &[]);
        let mut burst = embedded_voice_burst(5);
        damage_sync(&mut burst, &[120, 124, 128, 132], true);
        symbols.extend(burst_to_symbols(&burst));
        let out = decode(&symbols, 4800.0);
        assert!(
            out.iter().any(|frame| frame.frame_type.contains("voice")),
            "weak voice burst after a known colour code was dropped: {:?}",
            out.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );
    }

    #[test]
    fn noise_produces_no_dmr_frames() {
        let mut state = 0x1234_5678u32;
        let symbols: Vec<f32> = (0..4_800)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((state >> 16) as i16 as f32) / 32768.0 * 3.0
            })
            .collect();
        let frames = decode(&symbols, 4800.0);
        assert!(
            frames.is_empty(),
            "noise produced {} DMR frames",
            frames.len()
        );
    }

    #[test]
    fn voice_burst_carries_three_ambe_codewords() {
        let mut burst = [0u8; BURST_BYTES];
        insert_sync(&mut burst, BS_VOICE_SYNC);
        let mut expected = [[false; 72]; 3];
        for i in 0..72 {
            let bit = i % 3 == 0;
            set_bit_at(&mut burst, i, bit);
            expected[0][i] = bit;
        }
        for i in 0..36 {
            let a = i % 2 == 0;
            let b = i % 5 == 0;
            set_bit_at(&mut burst, 72 + i, a);
            set_bit_at(&mut burst, 156 + i, b);
            expected[1][i] = a;
            expected[1][36 + i] = b;
        }
        for i in 0..72 {
            let bit = i % 7 == 0;
            set_bit_at(&mut burst, 192 + i, bit);
            expected[2][i] = bit;
        }
        assert_eq!(voice_codewords(&burst), Some(expected));
    }

    #[test]
    fn data_burst_has_no_voice_codewords() {
        let mut burst = [0u8; BURST_BYTES];
        insert_sync(&mut burst, BS_DATA_SYNC);
        assert_eq!(voice_codewords(&burst), None);
    }

    fn csbk_burst(source: u32, group: u32, opcode: u8, fid: u8, valid_crc: bool) -> [u8; 33] {
        let mut bits = [0u8; 96];
        for i in 0..6 {
            bits[2 + i] = ((opcode >> (5 - i)) & 1) as u8;
        }
        for i in 0..8 {
            bits[8 + i] = ((fid >> (7 - i)) & 1) as u8;
        }
        // Connect Plus uses 16-bit radio/talkgroup fields.
        for i in 0..16 {
            bits[16 + i] = ((source >> (15 - i)) & 1) as u8;
            bits[40 + i] = ((group >> (15 - i)) & 1) as u8;
        }
        let mut suffix = 0u16;
        loop {
            for i in 0..16 {
                bits[80 + i] = ((suffix >> (15 - i)) & 1) as u8;
            }
            if csbk_crc16(&bits) == 0 {
                break;
            }
            suffix = suffix.wrapping_add(1);
            assert!(suffix != 0, "no CRC suffix found");
        }
        if !valid_crc {
            bits[84] ^= 1;
        }
        for (bit, &mask) in bits[80..].iter_mut().zip(CSBK_CRC_MASK.iter()) {
            *bit ^= mask;
        }
        let mut lc = [0u8; 12];
        for (index, &bit) in bits.iter().enumerate() {
            lc[index / 8] |= bit << (7 - index % 8);
        }
        let mut burst = bptc_encode(&lc);
        insert_sync(&mut burst, BS_DATA_SYNC);
        burst
    }

    fn csbk_standard_grant_burst(
        opcode: u8,
        channel: u16,
        slot_bit: u8,
        emergency: bool,
        destination: u32,
        source: u32,
    ) -> [u8; 33] {
        let mut bits = [0u8; 96];
        for i in 0..6 {
            bits[2 + i] = ((opcode >> (5 - i)) & 1) as u8;
        }
        // FID 0 (standard).
        for i in 0..12 {
            bits[16 + i] = ((channel >> (11 - i)) & 1) as u8;
        }
        bits[28] = slot_bit & 1;
        bits[30] = u8::from(emergency);
        for i in 0..24 {
            bits[32 + i] = ((destination >> (23 - i)) & 1) as u8;
            bits[56 + i] = ((source >> (23 - i)) & 1) as u8;
        }
        let mut suffix = 0u16;
        loop {
            for i in 0..16 {
                bits[80 + i] = ((suffix >> (15 - i)) & 1) as u8;
            }
            if csbk_crc16(&bits) == 0 {
                break;
            }
            suffix = suffix.wrapping_add(1);
            assert!(suffix != 0, "no CRC suffix found");
        }
        for (bit, &mask) in bits[80..].iter_mut().zip(CSBK_CRC_MASK.iter()) {
            *bit ^= mask;
        }
        let mut lc = [0u8; 12];
        for (index, &bit) in bits.iter().enumerate() {
            lc[index / 8] |= bit << (7 - index % 8);
        }
        let mut burst = bptc_encode(&lc);
        insert_sync(&mut burst, BS_DATA_SYNC);
        burst
    }

    #[test]
    fn standard_talkgroup_voice_grant_is_decoded() {
        let burst = csbk_standard_grant_burst(0x31, 123, 1, false, 0x123456, 0x654321);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("TALKGROUP_VOICE_CHANNEL_GRANT"))
            .expect("standard talkgroup grant not decoded");
        assert!(frame.frame_type.contains("ch=123"), "{}", frame.frame_type);
        assert!(frame.frame_type.contains("slot=2"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("tg=1193046"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("src=6636321"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.channel, Some(123));
        assert_eq!(frame.metadata.slot, Some(2));
        assert_eq!(frame.metadata.talkgroup, Some(0x123456));
        assert_eq!(frame.metadata.source_id, Some(0x654321));
        assert_eq!(frame.metadata.emergency, Some(false));
    }

    #[test]
    fn standard_private_voice_grant_reports_target_and_emergency() {
        let burst = csbk_standard_grant_burst(0x30, 456, 0, true, 0xABCDEF, 0x111111);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("PRIVATE_VOICE_CHANNEL_GRANT"))
            .expect("standard private grant not decoded");
        assert!(frame.frame_type.contains("ch=456"), "{}", frame.frame_type);
        assert!(frame.frame_type.contains("slot=1"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("target=11259375"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("emergency"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.channel, Some(456));
        assert_eq!(frame.metadata.slot, Some(1));
        assert_eq!(frame.metadata.destination_id, Some(0xABCDEF));
        assert_eq!(frame.metadata.talkgroup, None);
        assert_eq!(frame.metadata.emergency, Some(true));
    }

    fn solve_mbc_crc(bits: &mut [u8; 96]) {
        let mut suffix = 0u16;
        loop {
            for i in 0..16 {
                bits[80 + i] = ((suffix >> (15 - i)) & 1) as u8;
            }
            if csbk_crc16(bits) == 0 {
                break;
            }
            suffix = suffix.wrapping_add(1);
            assert!(suffix != 0, "no CRC suffix found");
        }
    }

    fn burst_with_type(kind: u8, bits: &[u8; 96]) -> [u8; 33] {
        let mut lc = [0u8; 12];
        for (index, &bit) in bits.iter().enumerate() {
            lc[index / 8] |= bit << (7 - index % 8);
        }
        let mut burst = bptc_encode(&lc);
        insert_sync(&mut burst, BS_DATA_SYNC);
        let slot = golay2087_encode((5 << 4) | kind);
        for (i, position) in SLOT_TYPE_LEFT.chain(SLOT_TYPE_RIGHT).enumerate() {
            set_bit_at(&mut burst, position, (slot >> (19 - i)) & 1 != 0);
        }
        burst
    }

    fn mbc_header_burst(opcode: u8, fid: u8) -> [u8; 33] {
        let mut bits = [0u8; 96];
        for i in 0..6 {
            bits[2 + i] = (opcode >> (5 - i)) & 1;
        }
        for i in 0..8 {
            bits[8 + i] = (fid >> (7 - i)) & 1;
        }
        solve_mbc_crc(&mut bits);
        for (bit, &mask) in bits[80..].iter_mut().zip(MBC_HEADER_CRC_MASK.iter()) {
            *bit ^= mask;
        }
        burst_with_type(4, &bits)
    }

    fn mbc_continuation_burst(payload: &[u8; 9], last: bool, corrupt: bool) -> [u8; 33] {
        let mut bits = [0u8; 96];
        bits[0] = u8::from(last);
        for i in 0..72 {
            bits[8 + i] = (payload[i / 8] >> (7 - i % 8)) & 1;
        }
        solve_mbc_crc(&mut bits);
        if corrupt {
            bits[80] ^= 1;
        }
        burst_with_type(5, &bits)
    }

    fn csbk_std_burst(mut bits: [u8; 96]) -> [u8; 33] {
        solve_mbc_crc(&mut bits);
        for (bit, &mask) in bits[80..].iter_mut().zip(CSBK_CRC_MASK.iter()) {
            *bit ^= mask;
        }
        let mut lc = [0u8; 12];
        for (index, &bit) in bits.iter().enumerate() {
            lc[index / 8] |= bit << (7 - index % 8);
        }
        let mut burst = bptc_encode(&lc);
        insert_sync(&mut burst, BS_DATA_SYNC);
        burst
    }

    #[test]
    fn capacity_plus_messages_are_classified() {
        let mut site = [0u8; 96];
        for i in 0..6 {
            site[2 + i] = (0x3Eu8 >> (5 - i)) & 1;
        }
        for i in 0..8 {
            site[8 + i] = (0x10u8 >> (7 - i)) & 1;
        }
        for i in 0..2 {
            site[16 + i] = ((1u32 >> (1 - i)) & 1) as u8;
        }
        for i in 0..5 {
            site[19 + i] = ((5u32 >> (4 - i)) & 1) as u8;
        }
        for i in 0..16 {
            site[24 + i] = ((0xABCDu32 >> (15 - i)) & 1) as u8;
        }
        let out = decode(&burst_to_symbols(&csbk_std_burst(site)), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("CAPLUS_SITE_STATUS"))
            .expect("site status not decoded");
        assert!(
            frame.frame_type.contains("segment=1"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("rest_lsn=5"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("bitmap=0xABCD"),
            "{}",
            frame.frame_type
        );

        let mut update = [0u8; 96];
        for i in 0..6 {
            update[2 + i] = (0x21u8 >> (5 - i)) & 1;
        }
        for i in 0..8 {
            update[8 + i] = (0x10u8 >> (7 - i)) & 1;
        }
        for i in 0..12 {
            update[16 + i] = ((123u32 >> (11 - i)) & 1) as u8;
        }
        for i in 0..24 {
            update[32 + i] = ((0x1111u32 >> (23 - i)) & 1) as u8;
            update[56 + i] = ((0x2222u32 >> (23 - i)) & 1) as u8;
        }
        let out = decode(&burst_to_symbols(&csbk_std_burst(update)), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("CAPMAX_CHANNEL_UPDATE_OPEN"))
            .expect("channel update not decoded");
        assert!(frame.frame_type.contains("ch=123"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("tg1=4369"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("tg2=8738"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn standard_clear_and_preamble_are_classified() {
        let mut clear = [0u8; 96];
        for i in 0..6 {
            clear[2 + i] = (0x2Eu8 >> (5 - i)) & 1;
        }
        for i in 0..12 {
            clear[16 + i] = ((123u16 >> (11 - i)) & 1) as u8;
        }
        clear[31] = 1; // talkgroup
        let out = decode(&burst_to_symbols(&csbk_std_burst(clear)), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("CLEAR"))
            .expect("CLEAR CSBK not decoded");
        assert!(frame.frame_type.contains("ch=123"), "{}", frame.frame_type);
        assert!(frame.frame_type.contains("tg=1"), "{}", frame.frame_type);
        assert_eq!(frame.metadata.channel, Some(123));

        let mut preamble = [0u8; 96];
        for i in 0..6 {
            preamble[2 + i] = (0x3Du8 >> (5 - i)) & 1;
        }
        for i in 0..8 {
            preamble[24 + i] = ((3u32 >> (7 - i)) & 1) as u8;
        }
        for i in 0..24 {
            preamble[32 + i] = ((0x123456u32 >> (23 - i)) & 1) as u8;
            preamble[56 + i] = ((0x654321u32 >> (23 - i)) & 1) as u8;
        }
        let out = decode(&burst_to_symbols(&csbk_std_burst(preamble)), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("PREAMBLE"))
            .expect("PREAMBLE CSBK not decoded");
        assert!(
            frame.frame_type.contains("blocks=3"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("target=1193046"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("src=6636321"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.destination_id, Some(0x123456));
        assert_eq!(frame.metadata.source_id, Some(0x654321));
    }

    fn mbc_abs_burst(
        lcn: u16,
        uplink_mhz: u16,
        uplink_units: u16,
        downlink_mhz: u16,
        downlink_units: u16,
        last: bool,
    ) -> [u8; 33] {
        let mut bits = [0u8; 96];
        bits[0] = u8::from(last);
        for i in 0..12 {
            bits[22 + i] = ((lcn >> (11 - i)) & 1) as u8;
        }
        for i in 0..10 {
            bits[34 + i] = ((uplink_mhz >> (9 - i)) & 1) as u8;
        }
        for i in 0..13 {
            bits[44 + i] = ((uplink_units >> (12 - i)) & 1) as u8;
        }
        for i in 0..10 {
            bits[57 + i] = ((downlink_mhz >> (9 - i)) & 1) as u8;
        }
        for i in 0..13 {
            bits[67 + i] = ((downlink_units >> (12 - i)) & 1) as u8;
        }
        solve_mbc_crc(&mut bits);
        burst_with_type(5, &bits)
    }

    #[test]
    fn mbc_absolute_channel_parameters_feed_later_grants() {
        let mut symbols = burst_to_symbols(&mbc_header_burst(0x31, 0x00));
        symbols.extend(burst_to_symbols(&mbc_abs_burst(
            123, 806, 500, 851, 500, true,
        )));
        symbols.extend(burst_to_symbols(&csbk_standard_grant_burst(
            0x31, 123, 0, false, 0x123456, 0x654321,
        )));
        let out = decode(&symbols, 4800.0);

        let abs = out
            .iter()
            .find(|f| f.frame_type.contains("ABS_CHAN"))
            .expect("absolute channel parameters not decoded");
        assert_eq!(abs.metadata.channel, Some(123));
        assert_eq!(abs.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(abs.metadata.uplink_hz, Some(806_062_500));

        let grant = out
            .iter()
            .find(|f| f.frame_type.contains("TALKGROUP_VOICE_CHANNEL_GRANT"))
            .expect("grant with frequency not decoded");
        assert_eq!(grant.metadata.channel, Some(123));
        assert_eq!(grant.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(grant.metadata.uplink_hz, Some(806_062_500));
        assert!(
            grant.frame_type.contains("freq_hz=851062500"),
            "{}",
            grant.frame_type
        );
    }

    fn pi_burst(algid: u8, keyid: u8, destination: u32) -> [u8; 33] {
        let mut bits = [0u8; 96];
        for i in 0..8 {
            bits[i] = ((algid >> (7 - i)) & 1) as u8;
            bits[16 + i] = ((keyid >> (7 - i)) & 1) as u8;
        }
        for i in 0..24 {
            bits[56 + i] = ((destination >> (23 - i)) & 1) as u8;
        }
        let mut suffix = 0u16;
        loop {
            for i in 0..16 {
                bits[80 + i] = ((suffix >> (15 - i)) & 1) as u8;
            }
            if csbk_crc16(&bits) == 0 {
                break;
            }
            suffix = suffix.wrapping_add(1);
            assert!(suffix != 0, "no CRC suffix found");
        }
        for (bit, &mask) in bits[80..].iter_mut().zip(PI_HEADER_CRC_MASK.iter()) {
            *bit ^= mask;
        }
        let mut lc = [0u8; 12];
        for (index, &bit) in bits.iter().enumerate() {
            lc[index / 8] |= bit << (7 - index % 8);
        }
        let mut burst = bptc_encode(&lc);
        insert_sync(&mut burst, BS_DATA_SYNC);
        let slot = golay2087_encode((5 << 4) | 0x0);
        for (i, position) in SLOT_TYPE_LEFT.chain(SLOT_TYPE_RIGHT).enumerate() {
            set_bit_at(&mut burst, position, (slot >> (19 - i)) & 1 != 0);
        }
        burst
    }

    #[test]
    fn terminator_lc_is_labelled() {
        let lc = build_lc(3, 0x654321, 0x123456, TERMINATOR_LC_CRC_MASK);
        let mut burst = bptc_encode(&lc);
        insert_sync(&mut burst, BS_DATA_SYNC);
        let slot = golay2087_encode((5 << 4) | 0x2);
        for (i, position) in SLOT_TYPE_LEFT.chain(SLOT_TYPE_RIGHT).enumerate() {
            set_bit_at(&mut burst, position, (slot >> (19 - i)) & 1 != 0);
        }
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.contains("terminator LC"))
            .expect("terminator LC not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x654321));
        assert_eq!(frame.metadata.destination_id, Some(0x123456));
    }

    #[test]
    fn pi_header_marks_encryption_and_destination() {
        let burst = pi_burst(0x84, 0x12, 0xABCDEF);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.contains("PI header"))
            .expect("PI header not decoded");
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.destination_id, Some(0xABCDEF));
        assert_eq!(frame.metadata.color_code, Some(5));
        assert!(frame.frame_type.contains("algid=0x84"));
        assert!(frame.frame_type.contains("keyid=0x12"));
    }

    #[test]
    fn mbc_header_and_continuation_are_decoded() {
        let payload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99];
        let mut symbols = burst_to_symbols(&mbc_header_burst(0x39, 0x00));
        symbols.extend(burst_to_symbols(&mbc_continuation_burst(
            &payload, true, false,
        )));
        let out = decode(&symbols, 4800.0);

        let header = out
            .iter()
            .find(|f| f.frame_type.contains("MBC header"))
            .expect("MBC header not decoded");
        assert!(header.frame_type.contains("opcode=0x39"));
        assert!(header.frame_type.contains("fid=0x00"));

        let data = out
            .iter()
            .find(|f| f.frame_type.contains("MBC data"))
            .expect("MBC data not decoded");
        assert!(data.frame_type.contains("MBC data 9 bytes"));
        assert_eq!(data.payload.len(), 9);
        assert_eq!(&data.payload, &payload);
    }

    #[test]
    fn mbc_multiple_continuation_blocks_reassemble_without_crc_bytes() {
        let p1 = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99];
        let p2 = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01, 0x02, 0x03, 0x04];
        let mut symbols = burst_to_symbols(&mbc_header_burst(0x39, 0x00));
        symbols.extend(burst_to_symbols(&mbc_continuation_burst(&p1, false, false)));
        symbols.extend(burst_to_symbols(&mbc_continuation_burst(&p2, true, false)));
        let out = decode(&symbols, 4800.0);
        assert!(
            out.iter()
                .all(|f| !f.frame_type.contains("MBC data CRC error")),
            "{:?}",
            out.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );
        let data = out
            .iter()
            .find(|f| f.frame_type.contains("MBC data") && !f.frame_type.contains("(more)"))
            .expect("MBC data not decoded");
        assert!(data.frame_type.contains("18 bytes"), "{}", data.frame_type);
        assert_eq!(data.payload.len(), 18);
        assert_eq!(&data.payload[..9], &p1);
        assert_eq!(&data.payload[9..18], &p2);
    }

    #[test]
    fn learned_color_code_refreshes_for_new_transmission() {
        let mut state = DmrState::default();
        let first = decode_with_state(
            &burst_to_symbols(&embedded_voice_burst(3)),
            4800.0,
            &mut state,
        );
        assert!(first.iter().any(|f| f.metadata.color_code == Some(3)));
        let second = decode_with_state(
            &burst_to_symbols(&embedded_voice_burst(5)),
            4800.0,
            &mut state,
        );
        assert!(
            second.iter().any(|f| f.metadata.color_code == Some(5)),
            "new colour code rejected: {:?}",
            second.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );
        assert_eq!(state.known_color_code, Some(5));
    }

    #[test]
    fn mbc_with_a_bad_crc_is_rejected() {
        let payload = [0u8; 9];
        let mut symbols = burst_to_symbols(&mbc_header_burst(0x39, 0x00));
        symbols.extend(burst_to_symbols(&mbc_continuation_burst(
            &payload, true, true,
        )));
        let out = decode(&symbols, 4800.0);
        assert!(
            out.iter()
                .any(|f| f.frame_type.contains("MBC data CRC error")),
            "bad MBC CRC was not reported"
        );
        assert!(
            out.iter()
                .all(|f| !f.frame_type.contains("MBC data 9 bytes")),
            "bad MBC CRC produced payload"
        );
    }

    #[test]
    fn csbk_channel_grant_is_decoded() {
        let burst = csbk_burst(0x6543, 0x1234, 0x03, 0x06, true);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.contains("CSBK"))
            .expect("CSBK not decoded");
        assert!(frame.frame_type.contains("opcode=0x03"));
        assert!(frame.frame_type.contains("fid=0x06"));
        assert!(
            frame.frame_type.contains("CONPLUS_VOICE_CHANNEL_USER"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_id, Some(0x6543));
        assert_eq!(frame.metadata.talkgroup, Some(0x1234));
    }

    #[test]
    fn connect_plus_registration_and_affiliation_decode() {
        let burst = csbk_burst(0x1234, 0x5678, 0x11, 0x06, true);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("CONPLUS_REGISTRATION_REQUEST"))
            .expect("registration request not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x1234));
        assert_eq!(frame.metadata.destination_id, Some(0x5678));

        let burst = csbk_burst(0x00AA, 0x0BBB, 0x18, 0x06, true);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("CONPLUS_TALKGROUP_AFFILIATION"))
            .expect("talkgroup affiliation not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x00AA));
        assert_eq!(frame.metadata.talkgroup, Some(0x0BBB));
    }

    #[test]
    fn csbk_with_a_bad_crc_is_rejected() {
        let burst = csbk_burst(0x111111, 0x222222, 0x03, 0x06, false);
        let out = decode(&burst_to_symbols(&burst), 4800.0);
        assert!(
            out.iter().all(|frame| !frame.frame_type.contains("CSBK")),
            "{:?}",
            out.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );
    }

    #[test]
    fn golay2087_matches_the_reference_and_corrects_errors() {
        // Codewords derived from OP25's golay2087 encoding table.
        assert_eq!(golay2087_encode(0), 0);
        assert_eq!(golay2087_encode(0x2A), 0x2AAC4);
        assert_eq!(golay2087_encode(0xFF), 0xFFB6B);
        let cw = golay2087_encode(0x5A);
        assert_eq!(golay2087_decode(cw), Some((0x5A, 0)));
        for bit in 0..20 {
            assert_eq!(golay2087_decode(cw ^ (1 << bit)), Some((0x5A, 1)));
        }
        let two = cw ^ (1 << 3) ^ (1 << 17);
        assert_eq!(golay2087_decode(two), Some((0x5A, 2)));
    }

    #[test]
    fn data_burst_reports_color_code() {
        let out = decode(&data_burst_with_slot_type(7, &[]), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.color_code == Some(7))
            .expect("colour code not decoded");
        assert!(frame.frame_type.contains("BS data"));
    }

    #[test]
    fn color_code_survives_two_slot_type_errors() {
        let out = decode(&data_burst_with_slot_type(0xB, &[2, 15]), 4800.0);
        assert!(out.iter().any(|f| f.metadata.color_code == Some(0xB)));
    }

    #[test]
    fn voice_burst_does_not_invent_a_color_code() {
        let symbols = encode_voice_lc_burst(0x654321, 0x123456, true);
        let out = decode(&symbols, 4800.0);
        assert!(out.iter().all(|f| f.metadata.color_code.is_none()));
    }

    #[test]
    fn voice_lc_metadata() {
        let symbols = encode_voice_lc_burst(0x654321, 0x123456, true);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.source_id == Some(0x654321))
            .expect("voice LC not decoded");
        assert_eq!(frame.metadata.destination_id, Some(0x123456));
        assert_eq!(frame.metadata.talkgroup, Some(0x123456));
        assert!(frame.frame_type.contains("voice LC"));
    }
    #[test]
    fn lcn_state_carries_across_decodes() {
        let mut state = DmrState::default();
        let header = burst_to_symbols(&mbc_header_burst(0x31, 0x00));
        let absolute = burst_to_symbols(&mbc_abs_burst(123, 806, 500, 851, 500, true));
        let grant_audio = burst_to_symbols(&csbk_standard_grant_burst(
            0x31, 123, 0, false, 0x123456, 0x654321,
        ));

        decode_with_state(&header, 4800.0, &mut state);
        let decoded = decode_with_state(&absolute, 4800.0, &mut state);
        assert!(
            decoded.iter().any(|f| f.frame_type.contains("ABS_CHAN")),
            "absolute channel parameters not decoded across calls: {decoded:?}"
        );

        let fresh = decode(&grant_audio, 4800.0);
        let fresh_grant = fresh
            .iter()
            .find(|f| f.frame_type.contains("TALKGROUP_VOICE_CHANNEL_GRANT"))
            .expect("grant not decoded");
        assert_eq!(
            fresh_grant.metadata.frequency_hz, None,
            "a fresh decode has no LCN table"
        );

        let carried = decode_with_state(&grant_audio, 4800.0, &mut state);
        let carried_grant = carried
            .iter()
            .find(|f| f.frame_type.contains("TALKGROUP_VOICE_CHANNEL_GRANT"))
            .expect("grant not decoded with carried state");
        assert_eq!(carried_grant.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(carried_grant.metadata.uplink_hz, Some(806_062_500));
    }
}
