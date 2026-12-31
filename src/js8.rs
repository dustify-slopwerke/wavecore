// SPDX-License-Identifier: GPL-3.0-or-later
// JS8Call physical-layer decoder; follows JS8Call's 8-FSK/LDPC/CRC design
// and uses its JSC text-compression dictionary (js8_jsc_map.bin.gz).
// See THIRD_PARTY_NOTICES.md.

//! JS8Call physical-layer decoder (15 s slots, 8-FSK, LDPC(174,87), CRC-12).
//!
//! JS8Call shares the FT8 symbol timing (0.16 s symbols, 6.25 Hz tone
//! spacing, 79 symbols per frame) but uses three identical 7-tone Costas
//! sync blocks, 58 data symbols carrying 174 LDPC-coded bits, and a 12-bit
//! CRC over a 72-bit (12 character) message plus a 3-bit frame-class field.
//! This module decodes and reports the 12-character radio frame and its
//! 3-bit header; higher-level JS8Call message compression is separate.

#[path = "js8_tables.rs"]
mod js8_tables;

use js8_tables::{JS8_ALPHABET, JS8_COLORDER, JS8_GEN, JS8_NM, JS8_NRW};

use crate::ft8::{fft, resample_to, slot_message_snr_db};

pub const JS8_FS: f64 = 12_800.0;
const WIN: usize = 4096;
const HOP: usize = 512;
const NFFT: usize = 8192;
const BIN_HZ: f64 = JS8_FS / NFFT as f64;
const TONE_BINS: usize = 4;
const JS8_COSTAS: [u8; 7] = [4, 2, 5, 6, 1, 3, 0];
const DATA_SYMBOLS: usize = 58;
const CODE_BITS: usize = 174;
const MSG_BITS: usize = 87;

#[derive(Clone, Debug, PartialEq)]
pub struct Js8Message {
    /// Estimated start of the transmission in the supplied audio.
    pub time_s: f64,
    /// Audio frequency of the lowest tone (tone 0), Hz.
    pub freq_hz: f64,
    /// The 12-character JS8 radio frame (64-character alphabet).
    pub frame: String,
    pub message: String,
    /// The 3-bit JS8 frame-class field (bits 72..74 of the message).
    pub i3bit: u8,
    /// The twelve 6-bit character symbols.
    pub symbols: [u8; 12],
    pub sync_score: f32,
    /// Per-message SNR in a 2500 Hz noise bandwidth (WSJT-X convention).
    pub snr_db: f32,
}

fn crc12_boost(data: &[u8; 11]) -> u16 {
    let mut r: u16 = 0;
    for &byte in data {
        for i in (0..8).rev() {
            let bit = ((byte >> i) & 1) as u16;
            let quotient = r & 0x800;
            r = ((r << 1) | bit) & 0xfff;
            if quotient != 0 {
                r ^= 0x0c06;
            }
            r &= 0xfff;
        }
    }
    r
}

fn encode174(message: &[u8; MSG_BITS]) -> [u8; CODE_BITS] {
    let mut parity = [0u8; 87];
    for (row_index, hex) in JS8_GEN.iter().enumerate() {
        let bytes = hex.as_bytes();
        let mut p = 0u8;
        for col in 0..87usize {
            let ch = bytes[col / 4] as char;
            let nibble = ch.to_digit(16).unwrap_or(0) as u8;
            let bit = (nibble >> (3 - (col % 4))) & 1;
            if bit != 0 {
                p ^= message[col];
            }
        }
        parity[row_index] = p;
    }
    let mut itmp = [0u8; CODE_BITS];
    itmp[..87].copy_from_slice(&parity);
    itmp[87..].copy_from_slice(message);
    let mut codeword = [0u8; CODE_BITS];
    for j in 0..CODE_BITS {
        codeword[JS8_COLORDER[j] as usize] = itmp[j];
    }
    codeword
}

fn message_bits_from_frame(frame: &str, i3bit: u8) -> Option<([u8; MSG_BITS], [u8; 12])> {
    let bytes = frame.as_bytes();
    if bytes.len() != 12 {
        return None;
    }
    let mut symbols = [0u8; 12];
    for (i, &ch) in bytes.iter().enumerate() {
        let idx = JS8_ALPHABET.iter().position(|&c| c == ch)?;
        symbols[i] = idx as u8;
    }
    let mut msg_bytes = [0u8; 11];
    let mut bitpos = 0usize;
    for &sym in &symbols {
        for bit in (0..6).rev() {
            if (sym >> bit) & 1 != 0 {
                msg_bytes[bitpos / 8] |= 0x80 >> (bitpos % 8);
            }
            bitpos += 1;
        }
    }
    // Top three bits of byte 9 hold the 3-bit frame class.
    msg_bytes[9] = (i3bit & 7) << 5;
    let crc = crc12_boost(&msg_bytes) ^ 0x2a;
    let mut bits = [0u8; MSG_BITS];
    for i in 0..75 {
        bits[i] = (msg_bytes[i / 8] >> (7 - i % 8)) & 1;
    }
    for i in 0..12 {
        bits[75 + i] = ((crc >> (11 - i)) & 1) as u8;
    }
    Some((bits, symbols))
}

/// Encode a 12-character JS8 frame into its 79 channel tones (0..7).
pub fn encode_js8_tones(frame: &str, i3bit: u8) -> Option<Vec<u8>> {
    let (bits, _) = message_bits_from_frame(frame, i3bit)?;
    let cw = encode174(&bits);
    let mut tones = vec![0u8; 79];
    for (block, base) in [0usize, 36, 72].iter().enumerate() {
        let _ = block;
        for k in 0..7usize {
            tones[base + k] = JS8_COSTAS[k];
        }
    }
    for k in 0..DATA_SYMBOLS {
        let sym_idx = k + if k < 29 { 7 } else { 14 };
        let i = 3 * k;
        tones[sym_idx] = cw[i] * 4 + cw[i + 1] * 2 + cw[i + 2];
    }
    Some(tones)
}

const JS8_ALPHANUM: &[u8; 39] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ /@";
const NBASECALL: u32 = 262_177_560;
const NBASEGRID: u16 = 32_400;
const NUSERGRID: u16 = 32_410;
const NMAXGRID: u16 = 32_767;

const DIRECTED_CMDS: [&str; 32] = [
    " SNR?",
    " DIT DIT",
    " NACK",
    " HEARING?",
    " GRID?",
    ">",
    " STATUS?",
    " STATUS",
    " HEARING",
    " MSG",
    " MSG TO:",
    " QUERY",
    " QUERY MSGS",
    " QUERY CALL",
    " ",
    " GRID",
    " INFO?",
    " INFO",
    " FB",
    " HW CPY?",
    " SK",
    " RR",
    " QSL?",
    " QSL",
    " CMD",
    " SNR",
    " NO",
    " YES",
    " 73",
    " HEARTBEAT SNR",
    " AGN?",
    "  ",
];

const BASECALLS: [(u32, &str); 54] = [
    (NBASECALL + 1, "<....>"),
    (NBASECALL + 2, "@ALLCALL"),
    (NBASECALL + 3, "@JS8NET"),
    (NBASECALL + 4, "@DX/NA"),
    (NBASECALL + 5, "@DX/SA"),
    (NBASECALL + 6, "@DX/EU"),
    (NBASECALL + 7, "@DX/AS"),
    (NBASECALL + 8, "@DX/AF"),
    (NBASECALL + 9, "@DX/OC"),
    (NBASECALL + 10, "@DX/AN"),
    (NBASECALL + 11, "@REGION/1"),
    (NBASECALL + 12, "@REGION/2"),
    (NBASECALL + 13, "@REGION/3"),
    (NBASECALL + 14, "@GROUP/0"),
    (NBASECALL + 15, "@GROUP/1"),
    (NBASECALL + 16, "@GROUP/2"),
    (NBASECALL + 17, "@GROUP/3"),
    (NBASECALL + 18, "@GROUP/4"),
    (NBASECALL + 19, "@GROUP/5"),
    (NBASECALL + 20, "@GROUP/6"),
    (NBASECALL + 21, "@GROUP/7"),
    (NBASECALL + 22, "@GROUP/8"),
    (NBASECALL + 23, "@GROUP/9"),
    (NBASECALL + 24, "@COMMAND"),
    (NBASECALL + 25, "@CONTROL"),
    (NBASECALL + 26, "@NET"),
    (NBASECALL + 27, "@NTS"),
    (NBASECALL + 28, "@RESERVE/0"),
    (NBASECALL + 29, "@RESERVE/1"),
    (NBASECALL + 30, "@RESERVE/2"),
    (NBASECALL + 31, "@RESERVE/3"),
    (NBASECALL + 32, "@RESERVE/4"),
    (NBASECALL + 33, "@APRSIS"),
    (NBASECALL + 34, "@RAGCHEW"),
    (NBASECALL + 35, "@JS8"),
    (NBASECALL + 36, "@EMCOMM"),
    (NBASECALL + 37, "@ARES"),
    (NBASECALL + 38, "@MARS"),
    (NBASECALL + 39, "@AMRRON"),
    (NBASECALL + 40, "@RACES"),
    (NBASECALL + 41, "@RAYNET"),
    (NBASECALL + 42, "@RADAR"),
    (NBASECALL + 43, "@SKYWARN"),
    (NBASECALL + 44, "@CQ"),
    (NBASECALL + 45, "@HB"),
    (NBASECALL + 46, "@QSO"),
    (NBASECALL + 47, "@QSOPARTY"),
    (NBASECALL + 48, "@CONTEST"),
    (NBASECALL + 49, "@FIELDDAY"),
    (NBASECALL + 50, "@SOTA"),
    (NBASECALL + 51, "@IOTA"),
    (NBASECALL + 52, "@POTA"),
    (NBASECALL + 53, "@QRP"),
    (NBASECALL + 54, "@QRO"),
];

fn alphabet_index(c: u8) -> Option<u8> {
    JS8_ALPHABET.iter().position(|&b| b == c).map(|v| v as u8)
}

fn unpack72bits(frame: &str) -> Option<(u64, u8)> {
    let bytes = frame.as_bytes();
    if bytes.len() != 12 {
        return None;
    }
    let mut value = 0u64;
    for i in 0..10 {
        let idx = alphabet_index(bytes[i])? as u64;
        value |= idx << (58 - 6 * i);
    }
    let rem_high = alphabet_index(bytes[10])?;
    let rem_low = alphabet_index(bytes[11])?;
    value |= (rem_high as u64) >> 2;
    let rem = ((rem_high & 3) << 6) | rem_low;
    Some((value, rem))
}

#[cfg(test)]
fn pack72bits(value: u64, rem: u8) -> String {
    let mut packed = [b'0'; 12];
    let rem_high = (((value & 0x0f) as u8) << 2) | (rem >> 6);
    let rem_low = rem & 0x3f;
    let mut v = value >> 4;
    packed[11] = JS8_ALPHABET[(rem_low & 0x3f) as usize];
    packed[10] = JS8_ALPHABET[(rem_high & 0x3f) as usize];
    for i in 0..10 {
        packed[9 - i] = JS8_ALPHABET[(v & 0x3f) as usize];
        v >>= 6;
    }
    String::from_utf8_lossy(&packed).to_string()
}

fn unpack_alpha_numeric50(mut packed: u64) -> String {
    let mut word = [b' '; 11];
    word[10] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[9] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[8] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[7] = if packed % 2 != 0 { b'/' } else { b' ' };
    packed /= 2;
    word[6] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[5] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[4] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[3] = if packed % 2 != 0 { b'/' } else { b' ' };
    packed /= 2;
    word[2] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[1] = JS8_ALPHANUM[(packed % 38) as usize];
    packed /= 38;
    word[0] = JS8_ALPHANUM[(packed % 39) as usize];
    let text = String::from_utf8_lossy(&word);
    text.replace(' ', "")
}

#[cfg(test)]
fn pack_alpha_numeric50(value: &str) -> u64 {
    let mut word: Vec<u8> = value
        .bytes()
        .filter(|b| {
            b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b' ' || *b == b'/' || *b == b'@'
        })
        .collect();
    if word.len() > 3 && word[3] != b'/' {
        word.insert(3, b' ');
    }
    if word.len() > 7 && word[7] != b'/' {
        word.insert(7, b' ');
    }
    while word.len() < 11 {
        word.push(b' ');
    }
    let idx =
        |i: usize| -> u64 { JS8_ALPHANUM.iter().position(|&c| c == word[i]).unwrap_or(0) as u64 };
    let mut v = 0u64;
    let radices: [u64; 11] = [39, 38, 38, 2, 38, 38, 38, 2, 38, 38, 38];
    for i in 0..11 {
        let digit = if i == 3 || i == 7 {
            if word[i] == b'/' { 1 } else { 0 }
        } else {
            idx(i)
        };
        v = if i == 0 {
            digit
        } else {
            v * radices[i] + digit
        };
    }
    v
}

#[cfg(test)]
fn pack_callsign_js8(callsign: &str, portable: &mut bool) -> u32 {
    let mut callsign = callsign.to_uppercase();
    if callsign.ends_with("/P") {
        callsign.truncate(callsign.len() - 2);
        *portable = true;
    }
    let mut c6 = [b' '; 6];
    let bytes = callsign.as_bytes();
    let mut perms: Vec<Vec<u8>> = vec![bytes.to_vec()];
    match bytes.len() {
        2 => perms.push([b' ', bytes[0], bytes[1], b' ', b' ', b' '].to_vec()),
        3 => {
            perms.push([b' ', bytes[0], bytes[1], bytes[2], b' ', b' '].to_vec());
            perms.push([bytes[0], bytes[1], bytes[2], b' ', b' ', b' '].to_vec());
        }
        4 => {
            perms.push([b' ', bytes[0], bytes[1], bytes[2], bytes[3], b' '].to_vec());
            perms.push([bytes[0], bytes[1], bytes[2], bytes[3], b' ', b' '].to_vec());
        }
        5 => {
            perms.push([b' ', bytes[0], bytes[1], bytes[2], bytes[3], bytes[4]].to_vec());
            perms.push([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], b' '].to_vec());
        }
        _ => {}
    }
    for p in perms {
        if p.len() != 6 {
            continue;
        }
        let ok = (p[2].is_ascii_digit())
            && (p[3] == b' ' || p[3].is_ascii_uppercase())
            && (p[4] == b' ' || p[4].is_ascii_uppercase())
            && (p[5] == b' ' || p[5].is_ascii_uppercase())
            && (p[0] == b' ' || p[0].is_ascii_uppercase() || p[0].is_ascii_digit())
            && (p[1].is_ascii_uppercase() || p[1].is_ascii_digit());
        if ok {
            c6.copy_from_slice(&p);
            break;
        }
    }
    let code = |c: u8| JS8_ALPHANUM.iter().position(|&v| v == c).unwrap_or(0) as u32;
    let mut packed = code(c6[0]);
    packed = 36 * packed + code(c6[1]);
    packed = 10 * packed + code(c6[2]);
    packed = 27 * packed + code(c6[3]).saturating_sub(10);
    packed = 27 * packed + code(c6[4]).saturating_sub(10);
    packed = 27 * packed + code(c6[5]).saturating_sub(10);
    packed
}

fn unpack_callsign_js8(value: u32, portable: bool) -> String {
    if value > NBASECALL {
        if let Some((_, group)) = BASECALLS.iter().find(|(v, _)| *v == value) {
            return (*group).to_string();
        }
        return String::new();
    }
    let mut n = value;
    let mut word = [b' '; 6];
    word[5] = JS8_ALPHANUM[(n % 27 + 10) as usize];
    n /= 27;
    word[4] = JS8_ALPHANUM[(n % 27 + 10) as usize];
    n /= 27;
    word[3] = JS8_ALPHANUM[(n % 27 + 10) as usize];
    n /= 27;
    word[2] = JS8_ALPHANUM[(n % 10) as usize];
    n /= 10;
    word[1] = JS8_ALPHANUM[(n % 36) as usize];
    n /= 36;
    word[0] = JS8_ALPHANUM[(n as usize).min(38)];
    let mut callsign = String::from_utf8_lossy(&word).to_string();
    if callsign.starts_with("3D0") {
        callsign = format!("3DA0{}", &callsign[3..]);
    }
    if callsign.starts_with('Q')
        && callsign
            .as_bytes()
            .get(1)
            .is_some_and(|b| b.is_ascii_uppercase())
    {
        callsign = format!("3X{}", &callsign[1..]);
    }
    let mut out = callsign.trim().to_string();
    if portable {
        out.push_str("/P");
    }
    out
}

fn unpack_grid_js8(value: u16) -> String {
    if value >= NBASEGRID {
        return String::new();
    }
    let dlat = (value % 180) as i32 - 90;
    let dlong = (value / 180) as i32 * 2 - 180 + 2;
    let nlong = (60 * (180 - dlong) / 5) as i32;
    let n1 = nlong / 240;
    let n2 = (nlong - 240 * n1) / 24;
    let nlat = (60 * (dlat + 90) * 2 / 5) as i32;
    let m1 = nlat / 240;
    let m2 = (nlat - 240 * m1) / 24;
    let grid = [
        (b'A' + n1 as u8) as char,
        (b'A' + m1 as u8) as char,
        (b'0' + n2 as u8) as char,
        (b'0' + m2 as u8) as char,
    ];
    grid.iter().collect()
}

fn directed_cmd_name(idx: u8) -> String {
    DIRECTED_CMDS[(idx as usize) & 31].trim().to_string()
}

fn format_snr(snr: i32) -> String {
    format!("{snr:+03}")
}

fn is_snr_cmd(cmd: &str) -> bool {
    cmd == "SNR?" || cmd == "SNR" || cmd == "HEARTBEAT SNR"
}

fn unpack_compound_frame(frame: &str) -> Option<(u8, String, u16, u8)> {
    let (value, rem) = unpack72bits(frame)?;
    let flag = ((value >> 61) & 7) as u8;
    let packed_call = (value >> 11) & ((1u64 << 50) - 1);
    let packed_11 = (value & 0x7ff) as u16;
    let packed_5 = rem >> 3;
    let bits3 = rem & 7;
    let callsign = unpack_alpha_numeric50(packed_call);
    let num = (packed_11 << 5) | packed_5 as u16;
    Some((flag, callsign, num, bits3))
}

const JS8_HUFF: [(&str, char); 43] = [
    ("01", ' '),
    ("100", 'E'),
    ("1101", 'T'),
    ("0011", 'A'),
    ("11111", 'O'),
    ("11100", 'I'),
    ("10111", 'N'),
    ("10100", 'S'),
    ("00011", 'H'),
    ("00000", 'R'),
    ("111011", 'D'),
    ("110011", 'L'),
    ("110001", 'C'),
    ("101101", 'U'),
    ("101011", 'M'),
    ("001011", 'W'),
    ("001001", 'F'),
    ("000101", 'G'),
    ("000011", 'Y'),
    ("1111011", 'P'),
    ("1111001", 'B'),
    ("1110100", '.'),
    ("1100101", 'V'),
    ("1100100", 'K'),
    ("1100001", '-'),
    ("1100000", '+'),
    ("1011001", '?'),
    ("1011000", '!'),
    ("1010100", 'X'),
    ("0010101", '0'),
    ("0010100", 'J'),
    ("0010001", '1'),
    ("0010000", 'Q'),
    ("0001001", '2'),
    ("0001000", 'Z'),
    ("0000101", '3'),
    ("0000100", '5'),
    ("11110101", '4'),
    ("11110100", '9'),
    ("11110001", '8'),
    ("11110000", '6'),
    ("11101011", '7'),
    ("11101010", '/'),
];

fn huffman_decode(bits: &[u8]) -> Option<String> {
    let mut out = String::new();
    let mut pos = 0usize;
    while pos < bits.len() {
        let mut matched = None;
        for &(code, ch) in &JS8_HUFF {
            let cb = code.as_bytes();
            if pos + cb.len() <= bits.len()
                && cb
                    .iter()
                    .enumerate()
                    .all(|(k, &b)| (b == b'1') == (bits[pos + k] != 0))
            {
                matched = Some((cb.len(), ch));
                break;
            }
        }
        if let Some((len, ch)) = matched {
            out.push(ch);
            pos += len;
        } else {
            break;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

static JS8_JSC_MAP: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();

fn jsc_map() -> &'static [u8] {
    JS8_JSC_MAP.get_or_init(|| {
        use std::io::Read;
        // JS8Call JSC text-compression dictionary (GPL-3.0-or-later);
        // see THIRD_PARTY_NOTICES.md.
        let compressed: &[u8] = include_bytes!("js8_jsc_map.bin.gz");
        let mut decoder = flate2::read::GzDecoder::new(compressed);
        let mut out = Vec::new();
        let _ = decoder.read_to_end(&mut out);
        out
    })
}

fn jsc_word(index: usize, map: &[u8]) -> Option<&[u8]> {
    if index >= 262_144 || map.len() < 4 * 262_144 {
        return None;
    }
    let off = u32::from_le_bytes(map[index * 4..index * 4 + 4].try_into().ok()?) as usize;
    if off >= map.len() {
        return None;
    }
    let rest = &map[off..];
    let end = rest.iter().position(|&b| b == 0)?;
    Some(&rest[..end])
}

fn jsc_decompress(bits: &[u8]) -> Option<String> {
    const S: u64 = 7;
    const C: u64 = 9;
    const SIZE: u64 = 262_144;
    let mut base = [0u64; 8];
    let mut acc = 0u64;
    for k in 1..8 {
        acc += S * C.pow((k - 1) as u32);
        base[k] = acc;
    }
    let mut bytes: Vec<u8> = Vec::new();
    let mut separators: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i + 4 <= bits.len() {
        let mut byte = 0u8;
        for k in 0..4 {
            byte = (byte << 1) | (bits[i + k] & 1);
        }
        bytes.push(byte);
        i += 4;
        if (byte as u64) < S {
            if i < bits.len() && bits[i] != 0 {
                separators.push(bytes.len() - 1);
            }
            i += 1;
        }
    }
    if bytes.is_empty() {
        return None;
    }
    let map = jsc_map();
    let mut out = String::new();
    let mut start = 0usize;
    let mut sep_idx = 0usize;
    while start < bytes.len() {
        let mut k = 0usize;
        let mut j: u64 = 0;
        while start + k < bytes.len() && (bytes[start + k] as u64) >= S {
            j = j * C + (bytes[start + k] as u64 - S);
            k += 1;
        }
        if j >= SIZE || start + k >= bytes.len() || k >= 8 {
            break;
        }
        j = j * S + bytes[start + k] as u64 + base[k];
        if j >= SIZE {
            break;
        }
        if let Some(word) = jsc_word(j as usize, map) {
            for &ch in word {
                out.push(ch as char);
            }
        }
        if sep_idx < separators.len() && separators[sep_idx] == start + k {
            out.push(' ');
            sep_idx += 1;
        }
        start += k + 1;
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Decode a JS8Call 12-character radio frame into human-readable text for
/// heartbeat, compound, heartbeat-grid and directed-command frames.  Free
/// text data frames use JS8Call's JSC/Huffman compression and return None
/// (the raw frame should be shown instead).
pub fn decode_text(frame: &str, i3bit: u8) -> Option<String> {
    let (value, rem) = unpack72bits(frame)?;
    if i3bit & 4 != 0 {
        // Fast-data frame: 72 bits carrying dense-JSC compressed text.
        let mut bits = [0u8; 72];
        for i in 0..64 {
            bits[i] = ((value >> (63 - i)) & 1) as u8;
        }
        for i in 0..8 {
            bits[64 + i] = ((rem >> (7 - i)) & 1) as u8;
        }
        let last_zero = bits.iter().rposition(|&b| b == 0)?;
        return jsc_decompress(&bits[..last_zero]);
    }
    let top_flag = ((value >> 61) & 7) as u8;
    match top_flag {
        0 => {
            // Heartbeat frame.
            let (_flag, callsign, num, bits3) = unpack_compound_frame(frame)?;
            if callsign.is_empty() {
                return None;
            }
            let is_alt = (num & (1 << 15)) != 0;
            let grid = unpack_grid_js8(num & ((1 << 15) - 1));
            let text = if is_alt {
                let cq = match bits3 & 7 {
                    0 => "CQ CQ CQ",
                    1 => "CQ DX",
                    2 => "CQ QRP",
                    3 => "CQ CONTEST",
                    4 => "CQ FIELD",
                    5 => "CQ FD",
                    6 => "CQ CQ",
                    _ => "CQ",
                };
                format!("{callsign}: @ALLCALL {cq}")
            } else {
                format!("{callsign}: @HB HEARTBEAT")
            };
            if grid.is_empty() {
                Some(text)
            } else {
                Some(format!("{text} {grid}"))
            }
        }
        1 | 2 => {
            let (flag, callsign, extra, _bits3) = unpack_compound_frame(frame)?;
            if callsign.is_empty() {
                return None;
            }
            if flag == 1 {
                let mut parts = vec![format!("{callsign}:")];
                if extra < NBASEGRID {
                    let grid = unpack_grid_js8(extra);
                    if !grid.is_empty() {
                        parts.push(grid);
                    }
                } else if extra >= NUSERGRID && extra < NMAXGRID {
                    let packed = (extra - NUSERGRID) as u8;
                    if packed & 0x80 != 0 {
                        let num = (packed & 0x3f) as i32;
                        let snr = format_snr(num - 31);
                        parts.push(format!("SNR? {snr}"));
                    } else {
                        let cmd = directed_cmd_name(packed & 0x1f);
                        if !cmd.is_empty() {
                            parts.push(cmd);
                        }
                    }
                }
                Some(parts.join(" "))
            } else {
                let packed = (extra.saturating_sub(NUSERGRID)) as u8;
                let mut text = format!("{callsign}:");
                if extra >= NUSERGRID && extra < NMAXGRID {
                    if packed & 0x80 != 0 {
                        let num = (packed & 0x3f) as i32;
                        let cmd = if packed & 0x40 != 0 {
                            "HEARTBEAT SNR"
                        } else {
                            "SNR"
                        };
                        text.push_str(&format!(" {cmd} {}", format_snr(num - 31)));
                    } else {
                        let cmd = directed_cmd_name(packed & 0x1f);
                        if !cmd.is_empty() {
                            text.push_str(&format!(" {cmd}"));
                        }
                    }
                }
                Some(text)
            }
        }
        3 => {
            let flag = top_flag;
            if flag != 3 {
                return None;
            }
            let from = ((value >> 33) & ((1 << 28) - 1)) as u32;
            let to = ((value >> 5) & ((1 << 28) - 1)) as u32;
            let cmd_idx = (value & 0x1f) as u8;
            let portable_from = ((rem >> 7) & 1) != 0;
            let portable_to = ((rem >> 6) & 1) != 0;
            let extra = rem & 0x3f;
            let from_s = unpack_callsign_js8(from, portable_from);
            let to_s = unpack_callsign_js8(to, portable_to);
            if from_s.is_empty() || to_s.is_empty() {
                return None;
            }
            let cmd = directed_cmd_name(cmd_idx % 32);
            let mut text = format!("{from_s}: {to_s}");
            if !cmd.is_empty() {
                text.push(' ');
                text.push_str(&cmd);
            }
            if extra != 0 {
                let value = extra as i32 - 31;
                if is_snr_cmd(&cmd) {
                    text.push(' ');
                    text.push_str(&format_snr(value));
                } else {
                    text.push(' ');
                    text.push_str(&value.to_string());
                }
            }
            Some(text)
        }
        _ => {
            // Data frame: first bit is the data flag, second bit selects
            // Huffman (0) vs JSC dense compression (1).
            let mut bits = [0u8; 72];
            for i in 0..64 {
                bits[i] = ((value >> (63 - i)) & 1) as u8;
            }
            for i in 0..8 {
                bits[64 + i] = ((rem >> (7 - i)) & 1) as u8;
            }
            if bits[0] == 0 {
                return None;
            }
            let last_zero = (1..72).rev().find(|&i| bits[i] == 0)?;
            if bits[1] == 0 {
                huffman_decode(&bits[2..last_zero])
            } else {
                jsc_decompress(&bits[2..last_zero])
            }
        }
    }
}

fn bp_decode_js8(llr_in: &[f32; CODE_BITS], max_iters: usize) -> Option<[u8; CODE_BITS]> {
    let mut checks: Vec<Vec<usize>> = Vec::with_capacity(87);
    for ci in 0..87usize {
        let mut cols = Vec::with_capacity(JS8_NM[ci].len());
        let deg = JS8_NRW[ci] as usize;
        for &v in &JS8_NM[ci][..deg.min(7)] {
            if v >= 1 && (v as usize) <= CODE_BITS {
                cols.push(v as usize - 1);
            }
        }
        checks.push(cols);
    }
    let mut bit_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); CODE_BITS];
    for (ci, cols) in checks.iter().enumerate() {
        for (ei, &col) in cols.iter().enumerate() {
            bit_edges[col].push((ci, ei));
        }
    }
    let mut llr = [0.0f64; CODE_BITS];
    for i in 0..CODE_BITS {
        llr[i] = llr_in[i] as f64;
    }
    let mut v2c: Vec<Vec<f64>> = checks.iter().map(|c| vec![0.0; c.len()]).collect();
    let mut c2v: Vec<Vec<f64>> = checks.iter().map(|c| vec![0.0; c.len()]).collect();
    for ci in 0..checks.len() {
        for ei in 0..checks[ci].len() {
            v2c[ci][ei] = llr[checks[ci][ei]];
        }
    }

    let hard_from = |c2v: &[Vec<f64>]| -> [u8; CODE_BITS] {
        let mut zn = llr;
        for bit in 0..CODE_BITS {
            for &(ci, ei) in &bit_edges[bit] {
                zn[bit] += c2v[ci][ei];
            }
        }
        let mut hard = [0u8; CODE_BITS];
        for i in 0..CODE_BITS {
            hard[i] = if zn[i] > 0.0 { 1 } else { 0 };
        }
        hard
    };
    let syndrome_ok = |hard: &[u8; CODE_BITS]| -> bool {
        for cols in &checks {
            let mut p = 0u8;
            for &c in cols {
                p ^= hard[c];
            }
            if p != 0 {
                return false;
            }
        }
        true
    };

    for _iter in 0..max_iters {
        let hard = hard_from(&c2v);
        if syndrome_ok(&hard) {
            return Some(hard);
        }
        for ci in 0..checks.len() {
            let d = checks[ci].len();
            for ei in 0..d {
                let col = checks[ci][ei];
                let mut val = llr[col];
                for &(cj, ej) in &bit_edges[col] {
                    if cj != ci {
                        val += c2v[cj][ej];
                    }
                }
                v2c[ci][ei] = val;
            }
        }
        for ci in 0..checks.len() {
            let d = v2c[ci].len();
            let t: Vec<f64> = v2c[ci]
                .iter()
                .map(|&x| (-x / 2.0).tanh().clamp(-0.999999, 0.999999))
                .collect();
            for ei in 0..d {
                let mut prod = 1.0;
                for ej in 0..d {
                    if ej != ei {
                        prod *= t[ej];
                    }
                }
                let y = (-prod).clamp(-0.999999, 0.999999).atanh();
                c2v[ci][ei] = (2.0 * y).clamp(-16.0, 16.0);
            }
        }
    }
    let hard = hard_from(&c2v);
    if syndrome_ok(&hard) { Some(hard) } else { None }
}

fn decode_cw(cw: &[u8; CODE_BITS]) -> Option<(String, u8, [u8; 12])> {
    if cw.iter().all(|&b| b == 0) {
        return None;
    }
    let mut decoded = [0u8; MSG_BITS];
    for j in 0..MSG_BITS {
        decoded[j] = cw[JS8_COLORDER[87 + j] as usize];
    }
    // CRC-12 check.
    let mut msg_bytes = [0u8; 11];
    for i in 0..75 {
        if decoded[i] & 1 != 0 {
            msg_bytes[i / 8] |= 0x80 >> (i % 8);
        }
    }
    let expected = crc12_boost(&msg_bytes) ^ 0x2a;
    let mut got = 0u16;
    for i in 0..12 {
        got = (got << 1) | (decoded[75 + i] & 1) as u16;
    }
    if got != expected {
        return None;
    }
    let i3bit = (decoded[72] << 2) | (decoded[73] << 1) | decoded[74];
    let mut symbols = [0u8; 12];
    let mut frame = String::with_capacity(12);
    for i in 0..12 {
        let mut v = 0u8;
        for k in 0..6 {
            v = (v << 1) | (decoded[i * 6 + k] & 1);
        }
        symbols[i] = v;
        frame.push(JS8_ALPHABET[v as usize] as char);
    }
    Some((frame, i3bit, symbols))
}

/// Decode JS8Call frames in a 15 s (or longer) mono audio buffer.
pub fn decode_js8(samples: &[f32], sample_rate: f64) -> Vec<Js8Message> {
    decode_js8_passes(samples, sample_rate, 1)
}

/// Decode JS8Call with multi-pass sensitivity: additional passes lower the
/// sync threshold and expand the candidate pool.
pub fn decode_js8_passes(samples: &[f32], sample_rate: f64, passes: usize) -> Vec<Js8Message> {
    let passes = passes.clamp(1, 4);
    let min_score = [0.15f32, 0.12, 0.09, 0.06][passes - 1];
    let max_candidates = 120 * passes;
    let candidate_cap = 160 * passes;
    if samples.is_empty() || sample_rate < 8000.0 {
        return Vec::new();
    }
    let audio = resample_to(samples, sample_rate, JS8_FS, 5_800.0);
    let max_rows = 400usize;
    let rows = if audio.len() >= WIN {
        ((audio.len() - WIN) / HOP + 1).min(max_rows)
    } else {
        0
    };
    if rows < 4 * 78 + 2 {
        return Vec::new();
    }
    let cols = 2048usize;
    let window: Vec<f32> = (0..WIN)
        .map(|i| {
            let x = (std::f32::consts::PI * i as f32 / WIN as f32).sin();
            x * x
        })
        .collect();
    let mut mags = vec![0.0f32; rows * cols];
    let mut re = vec![0.0f32; NFFT];
    let mut im = vec![0.0f32; NFFT];
    for row in 0..rows {
        re.fill(0.0);
        im.fill(0.0);
        let start = row * HOP;
        for i in 0..WIN {
            let sample = audio.get(start + i).copied().unwrap_or(0.0);
            re[i] = sample * window[i];
        }
        fft(&mut re, &mut im);
        let dst = &mut mags[row * cols..(row + 1) * cols];
        for bin in 0..cols {
            dst[bin] = (re[bin] * re[bin] + im[bin] * im[bin]).sqrt();
        }
    }
    let mut bin_power = vec![0.0f32; cols];
    for row in 0..rows {
        let base = row * cols;
        for col in 0..cols {
            let v = mags[base + col];
            bin_power[col] += v * v;
        }
    }
    if rows > 0 {
        for v in &mut bin_power {
            *v /= rows as f32;
        }
    }
    let max_r0 = rows - 1 - 4 * 78;
    let max_fb = cols - 1 - TONE_BINS * 7;
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    let sync_symbols: Vec<(usize, u8)> = {
        let mut v = Vec::with_capacity(21);
        for block in 0..3usize {
            for k in 0..7usize {
                v.push((36 * block + k, JS8_COSTAS[k]));
            }
        }
        v
    };
    for r0 in 0..=max_r0 {
        for fb in 0..=max_fb.min(1960) {
            let mut score = 0.0f32;
            for &(sym, expected) in &sync_symbols {
                let row = r0 + 4 * sym;
                if row >= rows {
                    continue;
                }
                let base = row * cols + fb;
                let mut sum = 0.0f32;
                let mut exp = 0.0f32;
                for tone in 0..8usize {
                    let m = mags[base + tone * TONE_BINS];
                    sum += m;
                    if tone == expected as usize {
                        exp = m;
                    }
                }
                let other = (sum - exp) / 7.0;
                score += (exp - other) / (exp + other + 1e-9);
            }
            score /= sync_symbols.len() as f32;
            if score > min_score {
                if candidates.len() < candidate_cap {
                    candidates.push((score, r0, fb));
                } else if let Some((min_index, _)) = candidates
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
                    && score > candidates[min_index].0
                {
                    candidates[min_index] = (score, r0, fb);
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out: Vec<Js8Message> = Vec::new();
    for &(score, r0, fb) in candidates.iter().take(max_candidates) {
        let mut llr = [0.0f32; CODE_BITS];
        for k in 0..DATA_SYMBOLS {
            let sym_idx = k + if k < 29 { 7 } else { 14 };
            let row = r0 + 4 * sym_idx;
            let bit_idx = 3 * k;
            if row >= rows {
                continue;
            }
            let base = row * cols + fb;
            let mut s2 = [0.0f32; 8];
            for j in 0..8usize {
                s2[j] = mags[base + j * TONE_BINS];
            }
            let max4 = |a: f32, b: f32, c: f32, d: f32| a.max(b).max(c).max(d);
            llr[bit_idx] = max4(s2[4], s2[5], s2[6], s2[7]) - max4(s2[0], s2[1], s2[2], s2[3]);
            llr[bit_idx + 1] = max4(s2[2], s2[3], s2[6], s2[7]) - max4(s2[0], s2[1], s2[4], s2[5]);
            llr[bit_idx + 2] = max4(s2[1], s2[3], s2[5], s2[7]) - max4(s2[0], s2[2], s2[4], s2[6]);
        }
        let mut sum = 0.0f32;
        let mut sum2 = 0.0f32;
        for &value in &llr {
            sum += value;
            sum2 += value * value;
        }
        let inv_n = 1.0 / CODE_BITS as f32;
        let variance = (sum2 - sum * sum * inv_n) * inv_n;
        if variance > 1e-12 {
            let norm = (24.0 / variance).sqrt();
            for value in &mut llr {
                *value *= norm;
            }
        }
        let Some(cw) = bp_decode_js8(&llr, 30) else {
            continue;
        };
        let Some((frame, i3bit, symbols)) = decode_cw(&cw) else {
            continue;
        };
        if out.iter().any(|m| m.frame == frame && m.i3bit == i3bit) {
            continue;
        }
        let start_time = r0 as f64 * HOP as f64 / JS8_FS + 0.08;
        let message = decode_text(&frame, i3bit).unwrap_or_else(|| frame.clone());
        let mut active_symbols: Vec<(usize, u8)> = Vec::with_capacity(79);
        for k in 0..DATA_SYMBOLS {
            let sym_idx = k + if k < 29 { 7 } else { 14 };
            let i = 3 * k;
            active_symbols.push((sym_idx, cw[i] * 4 + cw[i + 1] * 2 + cw[i + 2]));
        }
        active_symbols.extend_from_slice(&sync_symbols);
        active_symbols.sort_by_key(|&(pos, _)| pos);
        let snr_db = slot_message_snr_db(
            &audio,
            JS8_FS,
            start_time * JS8_FS,
            fb as f64 * BIN_HZ,
            0.16,
            6.25,
            &active_symbols,
            &sync_symbols,
            &bin_power,
            cols,
            fb,
            TONE_BINS,
            8,
            WIN,
            HOP as f64,
            2.0,
            0.5,
        );
        out.push(Js8Message {
            time_s: start_time,
            freq_hz: fb as f64 * BIN_HZ,
            message,
            frame,
            i3bit,
            symbols,
            sync_score: score,
            snr_db,
        });
    }
    out.sort_by(|a, b| b.sync_score.total_cmp(&a.sync_score));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(tones: &[u8], fs: f64, f0: f64, lead_s: f64) -> Vec<f32> {
        let total = (15.0 * fs) as usize;
        let mut out = vec![0.0f32; total];
        let start = (lead_s * fs) as usize;
        let sps = (0.16 * fs).round() as usize;
        let mut phase = 0.0f64;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = f0 + tone as f64 * 6.25;
            let w = 2.0 * std::f64::consts::PI * freq / fs;
            for i in 0..sps {
                phase += w;
                let idx = start + k * sps + i;
                if idx < out.len() {
                    out[idx] = (phase.sin() * 0.4) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn ldpc_codeword_satisfies_sparse_checks_and_crc() {
        let frame = "K1ABC-W9XYZ+";
        let (bits, _) = message_bits_from_frame(frame, 3).unwrap();
        let cw = encode174(&bits);
        for ci in 0..87usize {
            let mut p = 0u8;
            for &v in &JS8_NM[ci][..JS8_NRW[ci] as usize] {
                p ^= cw[v as usize - 1];
            }
            assert_eq!(p, 0, "check {ci}");
        }
        let (got, i3, _) = decode_cw(&cw).unwrap();
        assert_eq!(got, frame);
        assert_eq!(i3, 3);
    }

    #[test]
    fn decodes_synthetic_js8_frame() {
        let frame = "K1ABC-W9XYZ+";
        let tones = encode_js8_tones(frame, 5).unwrap();
        let audio = synth(&tones, 12_000.0, 1000.0, 0.5);
        let msgs = decode_js8(&audio, 12_000.0);
        let multi = decode_js8_passes(&audio, 12_000.0, 2);
        assert!(
            multi.iter().any(|m| m.frame == frame && m.i3bit == 5),
            "multi-pass: {multi:?}"
        );
        assert!(
            msgs.iter().any(|m| m.frame == frame && m.i3bit == 5),
            "{msgs:?}"
        );
        let m = msgs.iter().find(|m| m.frame == frame).unwrap();
        assert!((m.freq_hz - 1000.0).abs() < 8.0, "{}", m.freq_hz);
    }

    #[test]
    fn decodes_synthetic_js8_at_48k() {
        let frame = "HELLO1234567";
        let tones = encode_js8_tones(frame, 1).unwrap();
        let audio = synth(&tones, 48_000.0, 1500.0, 0.5);
        let msgs = decode_js8(&audio, 48_000.0);
        assert!(
            msgs.iter().any(|m| m.frame == frame && m.i3bit == 1),
            "{msgs:?}"
        );
    }

    #[test]
    fn decodes_heartbeat_and_directed_text() {
        let call = pack_alpha_numeric50("K1ABC");
        // Heartbeat frame: flag 0, callsign, extra = NMAXGRID (blank grid), bits3 = 0.
        let num = NMAXGRID;
        let packed_11 = ((num >> 5) & 0x7ff) as u64;
        let packed_5 = (num & 0x1f) as u8;
        let value = (packed_11 << 0) | (call << 11);
        let frame = pack72bits(value, packed_5 << 3);
        assert_eq!(
            decode_text(&frame, 0).as_deref(),
            Some("K1ABC: @HB HEARTBEAT")
        );

        let from = pack_callsign_js8("K1ABC", &mut false) as u64;
        let to = pack_callsign_js8("W9XYZ", &mut false) as u64;
        let value = (3u64 << 61) | (from << 33) | (to << 5) | 0u64;
        let frame = pack72bits(value, 0);
        assert_eq!(decode_text(&frame, 0).as_deref(), Some("K1ABC: W9XYZ SNR?"));
    }

    #[test]
    fn decodes_huffman_data_frame() {
        let mut bits = vec![1u8, 0u8];
        for ch in "HELLO".chars() {
            let (code, _) = JS8_HUFF.iter().find(|(_, c)| *c == ch).unwrap();
            for b in code.bytes() {
                bits.push(if b == b'1' { 1 } else { 0 });
            }
        }
        assert!(bits.len() < 72);
        bits.push(0);
        while bits.len() < 72 {
            bits.push(1);
        }
        let mut value = 0u64;
        for &b in &bits[..64] {
            value = (value << 1) | b as u64;
        }
        let mut rem = 0u8;
        for &b in &bits[64..] {
            rem = (rem << 1) | b;
        }
        let frame = pack72bits(value, rem);
        assert_eq!(decode_text(&frame, 0).as_deref(), Some("HELLO"));
    }

    #[test]
    fn decodes_jsc_dense_frame() {
        // JSC codeword for index 0 ("E") is 00000.
        assert_eq!(jsc_decompress(&[0, 0, 0, 0, 0]).as_deref(), Some("E"));
        // Index 1 ("T") is 00010.
        assert_eq!(jsc_decompress(&[0, 0, 0, 1, 0]).as_deref(), Some("T"));
        // Concatenated E + T codewords.
        assert_eq!(
            jsc_decompress(&[0, 0, 0, 0, 0, 0, 0, 0, 1, 0]).as_deref(),
            Some("ET")
        );
        // Standard compressed data frame: prefix [1,1] + E codeword + pad.
        let mut bits = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
        while bits.len() < 72 {
            bits.push(1);
        }
        let mut value = 0u64;
        for &b in &bits[..64] {
            value = (value << 1) | b as u64;
        }
        let mut rem = 0u8;
        for &b in &bits[64..] {
            rem = (rem << 1) | b;
        }
        let frame = pack72bits(value, rem);
        assert_eq!(decode_text(&frame, 0).as_deref(), Some("E"));
        // Fast-data frame with i3bit bit 2 set: T codeword + pad.
        let mut bits = vec![0u8, 0, 0, 1, 0, 0];
        while bits.len() < 72 {
            bits.push(1);
        }
        let mut value = 0u64;
        for &b in &bits[..64] {
            value = (value << 1) | b as u64;
        }
        let mut rem = 0u8;
        for &b in &bits[64..] {
            rem = (rem << 1) | b;
        }
        let frame = pack72bits(value, rem);
        assert_eq!(decode_text(&frame, 4).as_deref(), Some("T"));
    }

    #[test]
    fn base_grid_boundary_is_exclusive() {
        assert_eq!(unpack_grid_js8(NBASEGRID - 1), "AR09");
        assert!(unpack_grid_js8(NBASEGRID).is_empty());
        assert!(unpack_grid_js8(NBASEGRID + 1).is_empty());
    }
}
