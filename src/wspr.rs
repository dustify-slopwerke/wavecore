//! WSPR (Weak Signal Propagation Reporter) decoder and encoder.
//!
//! WSPR transmits a 50-bit message in a 162-symbol, 4-FSK burst at
//! 12000/8192 = 1.46484375 baud (1.4648 Hz tone spacing, ~6 Hz bandwidth).
//! The 50 message bits are extended with 31 zero tail bits, convolutionally
//! encoded with a rate-1/2, constraint-length-32 code (polynomials
//! 0xF2D05351 / 0xE4613C47), bit-reversal interleaved, and each coded bit is
//! combined with a fixed 162-bit sync vector into a 4-FSK tone index
//! `2*data_bit + sync_bit`. A burst lasts 110.6 s and starts near the
//! beginning of an even UTC minute.
//!
//! This implementation follows the wsprd reference signal chain: audio is
//! converted to a 6 kHz complex baseband, a 2-symbol/8192-point STFT finds
//! spectral candidates, a sync-vector correlation locates the time/frequency/
//! drift of each candidate, per-symbol 4-tone noncoherent correlations produce
//! soft bits, and a soft-decision Fano sequential decoder recovers the
//! K=32 convolutional code. Message types 1 (callsign/grid/power) and 2
//! (compound callsign) are unpacked; type 3 (hashed callsign) is reported
//! with the hash and 6-character grid.

use crate::ft8::fft;

pub const WSPR_SYMBOL_RATE: f64 = 12_000.0 / 8192.0;
pub const WSPR_SYMBOLS: usize = 162;
pub const WSPR_SYNC: [u8; 162] = [
    1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0,
    0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0,
    0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1,
    0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0,
    0, 0,
];

const POLY1: u32 = 0xf2d0_5351;
const POLY2: u32 = 0xe461_3c47;
const NBITS: usize = 81; // 50 message bits + 31 tail bits

// Signal-chain constants. Audio is resampled to 48 kHz, mixed to a complex
// baseband centred on 1500 Hz and decimated to 6000 Hz. At 6000 Hz one WSPR
// symbol is exactly 4096 samples and the tone spacing is 6000/4096 Hz.
const AUDIO_RATE: f64 = 48_000.0;
const BB_RATE: f64 = 6_000.0;
const BB_MIX_HZ: f64 = 1_500.0;
const DEC_FACTOR: usize = 16;
const DEC_RATE: f64 = BB_RATE / DEC_FACTOR as f64; // 375 Hz
const DEC_SYMBOL: usize = 256;
const SPEC_FFT: usize = 512;
const SPEC_HOP: usize = 128;
const BIN_HZ: f64 = DEC_RATE / SPEC_FFT as f64; // 0.732421875 Hz

#[derive(Clone, Debug)]
pub struct WsprConfig {
    /// Lowest audio frequency examined (Hz relative to channel centre).
    pub freq_min_hz: f64,
    /// Highest audio frequency examined.
    pub freq_max_hz: f64,
    /// Maximum number of spectral candidates to evaluate.
    pub max_candidates: usize,
    /// Earliest allowed burst start within the supplied buffer (seconds).
    pub search_start_s: f64,
    /// Latest allowed burst start within the supplied buffer (seconds).
    pub search_end_s: f64,
}

impl Default for WsprConfig {
    fn default() -> Self {
        Self {
            freq_min_hz: 1350.0,
            freq_max_hz: 1650.0,
            max_candidates: 64,
            search_start_s: 0.0,
            search_end_s: 8.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WsprSpot {
    /// Start of the transmission relative to the supplied audio buffer (s).
    pub time_s: f64,
    /// Audio frequency of the centre of the four WSPR tones (Hz).
    pub freq_hz: f64,
    /// Rough SNR estimate in a 2500 Hz reference bandwidth (dB).
    pub snr_db: f32,
    /// Estimated linear frequency drift over the transmission (Hz).
    pub drift_hz: f32,
    /// Sync-vector correlation metric (0..1).
    pub sync: f32,
    /// Formatted message, e.g. "K1ABC FN42 33".
    pub message: String,
    pub callsign: String,
    pub grid: String,
    pub power_dbm: i32,
    /// 50-bit source-coded payload (7 bytes, 6 padding bits).
    pub payload: [u8; 7],
}

#[derive(Clone, Debug, PartialEq)]
pub struct WsprMessage {
    pub callsign: String,
    pub grid: String,
    pub power_dbm: i32,
    pub payload: [u8; 7],
}

impl WsprMessage {
    pub fn message_text(&self) -> String {
        if self.grid.is_empty() {
            format!("{} {}", self.callsign, self.power_dbm)
        } else {
            format!("{} {} {}", self.callsign, self.grid, self.power_dbm)
        }
    }
}

fn char_code_call(ch: u8) -> Option<u32> {
    match ch {
        b'0'..=b'9' => Some((ch - b'0') as u32),
        b' ' => Some(36),
        b'A'..=b'Z' => Some((ch - b'A') as u32 + 10),
        _ => None,
    }
}

fn char_code_grid(ch: u8) -> Option<u32> {
    match ch {
        b'0'..=b'9' => Some((ch - b'0') as u32),
        b' ' => Some(36),
        b'A'..=b'R' => Some((ch - b'A') as u32),
        _ => None,
    }
}

fn pack_call(callsign: &str) -> Option<u32> {
    let bytes = callsign.as_bytes();
    if bytes.len() > 6 {
        return None;
    }
    let mut call6 = [b' '; 6];
    if bytes.len() >= 3 && bytes[2].is_ascii_digit() {
        call6[..bytes.len()].copy_from_slice(bytes);
    } else if bytes.len() >= 2 && bytes[1].is_ascii_digit() {
        if bytes.len() + 1 > 6 {
            return None;
        }
        call6[1..1 + bytes.len()].copy_from_slice(bytes);
    } else {
        // Type-1 callsign packing requires a digit in the third position;
        // inputs without one are not representable without Type-2 encoding.
        return None;
    }
    let mut codes = [0u32; 6];
    for (i, &b) in call6.iter().enumerate() {
        codes[i] = char_code_call(b)?;
    }
    let mut n = codes[0];
    n = n * 36 + codes[1];
    n = n * 10 + codes[2];
    n = n * 27 + codes[3].checked_sub(10)?;
    n = n * 27 + codes[4].checked_sub(10)?;
    n = n * 27 + codes[5].checked_sub(10)?;
    Some(n)
}

fn pack_grid_power(grid: &str, power_dbm: i32) -> Option<u32> {
    let g = grid.as_bytes();
    if g.len() != 4 {
        return None;
    }
    let g0 = char_code_grid(g[0])?;
    let g1 = char_code_grid(g[1])?;
    let g2 = char_code_grid(g[2])?;
    let g3 = char_code_grid(g[3])?;
    if g0 > 17 || g1 > 17 || g2 > 9 || g3 > 9 {
        return None;
    }
    let grid_num = (179 - 10 * g0 - g2) * 180 + 10 * g1 + g3;
    let m = grid_num * 128 + (power_dbm + 64) as u32;
    Some(m)
}

/// Pack a standard Type-1 WSPR message ("callsign grid power_dBm") into the
/// 50-bit source-coded payload bytes used by the convolutional encoder.
pub fn pack_wspr(callsign: &str, grid: &str, power_dbm: i32) -> Option<[u8; 7]> {
    let n = pack_call(callsign)?;
    let m = pack_grid_power(grid, power_dbm)?;
    if n >= (1 << 28) || m >= (1 << 22) {
        return None;
    }
    let mut data = [0u8; 7];
    data[0] = ((n >> 20) & 0xFF) as u8;
    data[1] = ((n >> 12) & 0xFF) as u8;
    data[2] = ((n >> 4) & 0xFF) as u8;
    data[3] = (((n & 0x0F) << 4) | ((m >> 18) & 0x0F)) as u8;
    data[4] = ((m >> 10) & 0xFF) as u8;
    data[5] = ((m >> 2) & 0xFF) as u8;
    data[6] = ((m & 0x03) << 6) as u8;
    Some(data)
}

fn encode_pair(state: u32) -> u8 {
    let b1 = ((state & POLY1).count_ones() & 1) as u8;
    let b2 = ((state & POLY2).count_ones() & 1) as u8;
    (b1 << 1) | b2
}

fn convolutional_encode(data: &[u8; 7]) -> [u8; WSPR_SYMBOLS] {
    // 81 input bits: bytes 0..6 provide 50 meaningful bits (padded with
    // zeros to bit 55), then zero tail bits complete 81 bits. Each input bit
    // is read MSB-first.
    let mut bits = [0u8; NBITS];
    for (byte_idx, &byte) in data.iter().enumerate() {
        for bit in 0..8 {
            let pos = byte_idx * 8 + bit;
            if pos < 50 {
                bits[pos] = (byte >> (7 - bit)) & 1;
            }
        }
    }
    let mut coded = [0u8; WSPR_SYMBOLS];
    let mut state = 0u32;
    for pos in 0..NBITS {
        state = (state << 1) | bits[pos] as u32;
        let sym = encode_pair(state);
        coded[2 * pos] = sym >> 1;
        coded[2 * pos + 1] = sym & 1;
    }
    coded
}

fn interleave_indices() -> [usize; WSPR_SYMBOLS] {
    // Returns, for each coded bit p, the channel position j = bitrev8(i)
    // where j < 162 in ascending i order.
    let mut out = [0usize; WSPR_SYMBOLS];
    let mut p = 0usize;
    let mut i = 0usize;
    while p < WSPR_SYMBOLS {
        let j = (i as u8).reverse_bits() as usize;
        if j < WSPR_SYMBOLS {
            out[p] = j;
            p += 1;
        }
        i += 1;
    }
    out
}

/// Encode the 50-bit payload into 162 WSPR channel symbols (0..3), i.e.
/// `channel_symbol = 2*data_bit + sync_bit`.
pub fn encode_wspr_symbols(payload: &[u8; 7]) -> [u8; WSPR_SYMBOLS] {
    let coded = convolutional_encode(payload);
    let map = interleave_indices();
    let mut interleaved = [0u8; WSPR_SYMBOLS];
    for p in 0..WSPR_SYMBOLS {
        interleaved[map[p]] = coded[p];
    }
    let mut symbols = [0u8; WSPR_SYMBOLS];
    for i in 0..WSPR_SYMBOLS {
        symbols[i] = 2 * interleaved[i] + WSPR_SYNC[i];
    }
    symbols
}

fn lookup3_rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

fn lookup3_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    let (mut av, mut bv, mut cv) = (*a, *b, *c);
    av = av.wrapping_sub(cv);
    av ^= lookup3_rot(cv, 4);
    cv = cv.wrapping_add(bv);
    bv = bv.wrapping_sub(av);
    bv ^= lookup3_rot(av, 6);
    av = av.wrapping_add(cv);
    cv = cv.wrapping_sub(bv);
    cv ^= lookup3_rot(bv, 8);
    bv = bv.wrapping_add(av);
    av = av.wrapping_sub(cv);
    av ^= lookup3_rot(cv, 16);
    cv = cv.wrapping_add(bv);
    bv = bv.wrapping_sub(av);
    bv ^= lookup3_rot(av, 19);
    av = av.wrapping_add(cv);
    cv = cv.wrapping_sub(bv);
    cv ^= lookup3_rot(bv, 4);
    bv = bv.wrapping_add(av);
    *a = av;
    *b = bv;
    *c = cv;
}

fn lookup3_final(a: &mut u32, b: &mut u32, c: &mut u32) {
    let (mut av, mut bv, mut cv) = (*a, *b, *c);
    cv ^= bv;
    cv = cv.wrapping_sub(lookup3_rot(bv, 14));
    av ^= cv;
    av = av.wrapping_sub(lookup3_rot(cv, 11));
    bv ^= av;
    bv = bv.wrapping_sub(lookup3_rot(av, 25));
    cv ^= bv;
    cv = cv.wrapping_sub(lookup3_rot(bv, 16));
    av ^= cv;
    av = av.wrapping_sub(lookup3_rot(cv, 4));
    bv ^= av;
    bv = bv.wrapping_sub(lookup3_rot(av, 14));
    cv ^= bv;
    cv = cv.wrapping_sub(lookup3_rot(bv, 24));
    *a = av;
    *b = bv;
    *c = cv;
}

/// WSPR's 15-bit callsign hash (Bob Jenkins lookup3 `hashlittle`, seed 146,
/// masked to 15 bits), used to resolve Type-3 hashed callsigns.
pub fn callsign_hash(callsign: &str) -> u16 {
    const SEED: u32 = 146;
    let bytes = callsign.as_bytes();
    let mut length = bytes.len();
    let seed = 0xdead_beefu32
        .wrapping_add(length as u32)
        .wrapping_add(SEED);
    let (mut a, mut b, mut c) = (seed, seed, seed);
    if length == 0 {
        return (c & 0x7fff) as u16;
    }
    let mut i = 0usize;
    while length > 12 {
        for j in 0..4 {
            a = a.wrapping_add((bytes[i + j] as u32) << (8 * j));
            b = b.wrapping_add((bytes[i + 4 + j] as u32) << (8 * j));
            c = c.wrapping_add((bytes[i + 8 + j] as u32) << (8 * j));
        }
        lookup3_mix(&mut a, &mut b, &mut c);
        length -= 12;
        i += 12;
    }
    for j in 0..length {
        let byte = (bytes[i + j] as u32) << (8 * (j % 4));
        match j / 4 {
            0 => a = a.wrapping_add(byte),
            1 => b = b.wrapping_add(byte),
            _ => c = c.wrapping_add(byte),
        }
    }
    lookup3_final(&mut a, &mut b, &mut c);
    (c & 0x7fff) as u16
}

/// Raw six-character field carried by the 28-bit callsign word.
fn unpack_call_raw(ncall: u32) -> Option<[u8; 6]> {
    if ncall >= 262_177_560 {
        return None;
    }
    const CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
    let mut n = ncall;
    let mut raw = [b' '; 6];
    raw[5] = CHARS[((n % 27) + 10) as usize];
    n /= 27;
    raw[4] = CHARS[((n % 27) + 10) as usize];
    n /= 27;
    raw[3] = CHARS[((n % 27) + 10) as usize];
    n /= 27;
    raw[2] = CHARS[(n % 10) as usize];
    n /= 10;
    raw[1] = CHARS[(n % 36) as usize];
    n /= 36;
    if n > 36 {
        return None;
    }
    raw[0] = CHARS[n as usize];
    Some(raw)
}

/// Text form of the callsign word: strip leading padding and stop at the
/// first space, as wsprd does.  A Type-1 base callsign must contain both a
/// letter and a digit; otherwise malformed noise decodes would be reported as
/// plausible-looking callsigns.
fn unpack_call(ncall: u32) -> Option<String> {
    let raw = unpack_call_raw(ncall)?;
    let start = raw.iter().position(|&c| c != b' ')?;
    let end = raw[start..]
        .iter()
        .position(|&c| c == b' ')
        .map_or(6, |i| start + i);
    if end - start < 2 {
        return None;
    }
    let bytes = &raw[start..end];
    if !bytes.iter().any(|c| c.is_ascii_digit()) || !bytes.iter().any(|c| c.is_ascii_uppercase()) {
        return None;
    }
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

fn unpack_grid(ngrid: u32) -> Option<String> {
    let ngrid = ngrid >> 7;
    if ngrid >= 32_400 {
        return None;
    }
    const CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
    let dlat = (ngrid % 180) as i32 - 90;
    let mut dlong = (ngrid / 180) as i32 * 2 - 180 + 2;
    if dlong < -180 {
        dlong += 360;
    }
    if dlong > 180 {
        dlong += 360;
    }
    let nlong = (60.0 * (180.0 - dlong as f64) / 5.0) as i32;
    let n1 = nlong / 240;
    let n2 = (nlong - 240 * n1) / 24;
    let nlat = (60.0 * (dlat + 90) as f64 / 2.5) as i32;
    let n3 = nlat / 240;
    let n4 = (nlat - 240 * n3) / 24;
    if !(0..18).contains(&n1)
        || !(0..10).contains(&n2)
        || !(0..18).contains(&n3)
        || !(0..10).contains(&n4)
    {
        return None;
    }
    let grid = [
        CHARS[(10 + n1) as usize],
        CHARS[(10 + n3) as usize],
        CHARS[n2 as usize],
        CHARS[n4 as usize],
    ];
    Some(String::from_utf8_lossy(&grid).to_string())
}

fn unpack_prefix(nprefix: u32, base: &str) -> Option<String> {
    if nprefix < 60_000 {
        let mut n = nprefix;
        let mut pfx = [b' '; 3];
        for i in (0..3).rev() {
            let nc = n % 37;
            pfx[i] = match nc {
                0..=9 => b'0' + nc as u8,
                10..=35 => b'A' + (nc - 10) as u8,
                _ => b' ',
            };
            n /= 37;
        }
        // Leading pad spaces are trimmed; any embedded space from a corrupt
        // prefix ends the prefix, matching wsprd's `strrchr` handling.
        let start = pfx.iter().rposition(|&c| c == b' ').map_or(0, |i| i + 1);
        let prefix = &pfx[start..];
        if prefix.is_empty() || !prefix.iter().any(|c| c.is_ascii_uppercase()) {
            return None;
        }
        let s = std::str::from_utf8(prefix).ok()?;
        Some(format!("{s}/{base}"))
    } else {
        let nc = nprefix - 60_000;
        match nc {
            0..=9 => Some(format!("{base}/{}", (nc as u8 + b'0') as char)),
            10..=35 => Some(format!("{base}/{}", (nc as u8 - 10 + b'A') as char)),
            36..=125 => {
                let v = nc - 26;
                Some(format!(
                    "{base}/{}{}",
                    ((v / 10) as u8 + b'0') as char,
                    ((v % 10) as u8 + b'0') as char
                ))
            }
            _ => None,
        }
    }
}

fn unpack50(data: &[u8]) -> (u32, u32) {
    let d = |i: usize| data[i] as u32;
    let n1 = (d(0) << 20) | (d(1) << 12) | (d(2) << 4) | (d(3) >> 4);
    let n2 = ((d(3) & 0x0F) << 18) | (d(4) << 10) | (d(5) << 2) | (d(6) >> 6);
    (n1, n2)
}

/// Unpack a decoded 50-bit WSPR payload into callsign, grid and power.
pub fn unpack_wspr(payload: &[u8; 7]) -> Option<WsprMessage> {
    let (n1, n2) = unpack50(payload);
    let raw_call = unpack_call_raw(n1)?;
    let grid = unpack_grid(n2)?;
    let ntype = (n2 & 127) as i32 - 64;
    if (0..=62).contains(&ntype) {
        let call = unpack_call(n1)?;
        let nu = ntype % 10;
        if nu == 0 || nu == 3 || nu == 7 {
            let power = ntype;
            Some(WsprMessage {
                callsign: call,
                grid,
                power_dbm: power,
                payload: *payload,
            })
        } else {
            // Type 2: compound callsign (prefix/suffix).
            let mut nadd = nu;
            if nu > 3 {
                nadd = nu - 3;
            }
            if nu > 7 {
                nadd = nu - 7;
            }
            let n3 = n2 / 128 + 32_768 * (nadd as u32 - 1);
            let full = unpack_prefix(n3, &call)?;
            let power = ntype - nadd;
            let nu2 = power % 10;
            if nu2 == 0 || nu2 == 3 || nu2 == 7 || nu2 == 10 {
                Some(WsprMessage {
                    callsign: full,
                    grid: String::new(),
                    power_dbm: power,
                    payload: *payload,
                })
            } else {
                None
            }
        }
    } else if ntype < 0 {
        let power = -(ntype + 1);
        if ntype == -64 {
            return None;
        }
        let nu = power % 10;
        if !(nu == 0 || nu == 3 || nu == 7 || nu == 10) {
            return None;
        }
        // Type 3 stores the six-character locator in the callsign word with
        // the last locator character rotated to the front for pack_call().
        let mut grid6 = [b' '; 6];
        grid6[0] = raw_call[5];
        grid6[1..].copy_from_slice(&raw_call[..5]);
        let len = grid6.iter().rposition(|&c| c != b' ').map_or(0, |i| i + 1);
        if len != 4 && len != 6 {
            return None;
        }
        let g = &grid6[..len];
        if !(b'A'..=b'R').contains(&g[0])
            || !(b'A'..=b'R').contains(&g[1])
            || !g[2].is_ascii_digit()
            || !g[3].is_ascii_digit()
            || (len == 6 && (!(b'A'..=b'X').contains(&g[4]) || !(b'A'..=b'X').contains(&g[5])))
        {
            return None;
        }
        let grid_txt = std::str::from_utf8(g).ok()?.to_owned();
        let ihash = n2 / 128;
        Some(WsprMessage {
            callsign: format!("<{ihash:05}>"),
            grid: grid_txt,
            power_dbm: power,
            payload: *payload,
        })
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Soft-decision Fano sequential decoder for the K=32, rate-1/2 code.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct FanoNode {
    encstate: u32,
    gamma: i32,
    metrics: [i32; 4],
    tm: [i32; 2],
    branch: u8,
}

const WSPR_METTAB0: [i32; 256] = [
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1,
    1, 1, 1, 0, 0, 0, -1, -1, -1, -2, -2, -3, -3, -4, -4, -4,
    -5, -6, -6, -7, -7, -8, -9, -9, -10, -10, -11, -12, -13, -13, -14, -15,
    -16, -16, -17, -18, -19, -20, -20, -21, -22, -23, -24, -25, -26, -27, -28, -28,
    -29, -30, -31, -32, -33, -34, -35, -36, -37, -38, -39, -40, -41, -42, -43, -44,
    -45, -46, -47, -48, -49, -50, -51, -52, -53, -54, -55, -56, -57, -58, -59, -60,
    -61, -62, -63, -64, -65, -66, -67, -68, -69, -70, -71, -72, -73, -74, -75, -76,
    -77, -78, -79, -80, -81, -83, -83, -84, -85, -87, -87, -89, -90, -91, -92, -93,
    -94, -95, -96, -97, -97, -99, -100, -101, -102, -103, -104, -105, -106, -108, -107, -110,
    -110, -112, -112, -114, -115, -115, -116, -117, -118, -119, -120, -121, -124, -123, -126, -137,
];
const WSPR_METTAB1: [i32; 256] = [
    -137, -126, -123, -124, -121, -120, -119, -118, -117, -116, -115, -115, -114, -112, -112, -110,
    -110, -107, -108, -106, -105, -104, -103, -102, -101, -100, -99, -97, -97, -96, -95, -94,
    -93, -92, -91, -90, -89, -87, -87, -85, -84, -83, -83, -81, -80, -79, -78, -77,
    -76, -75, -74, -73, -72, -71, -70, -69, -68, -67, -66, -65, -64, -63, -62, -61,
    -60, -59, -58, -57, -56, -55, -54, -53, -52, -51, -50, -49, -48, -47, -46, -45,
    -44, -43, -42, -41, -40, -39, -38, -37, -36, -35, -34, -33, -32, -31, -30, -29,
    -28, -28, -27, -26, -25, -24, -23, -22, -21, -20, -20, -19, -18, -17, -16, -16,
    -15, -14, -13, -13, -12, -11, -10, -10, -9, -9, -8, -7, -7, -6, -6, -5,
    -4, -4, -4, -3, -3, -2, -2, -1, -1, -1, 0, 0, 0, 1, 1, 1,
    1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
];

/// Fano branch metric matching wsprd's Es/No=6 dB simulated table (bias 0.45).
fn symbol_metric(soft: i32, sent: u8) -> i32 {
    let idx = (soft + 128).clamp(0, 255) as usize;
    if sent == 0 {
        WSPR_METTAB0[idx]
    } else {
        WSPR_METTAB1[idx]
    }
}

fn fano_decode(soft_interleaved: &[i32; WSPR_SYMBOLS]) -> Option<[u8; 7]> {
    // Deinterleave into coded order.
    let map = interleave_indices();
    let mut soft = [0i32; WSPR_SYMBOLS];
    for p in 0..WSPR_SYMBOLS {
        soft[p] = soft_interleaved[map[p]];
    }
    let mut nodes = vec![FanoNode::default(); NBITS + 1];
    for pos in 0..NBITS {
        let s0 = soft[2 * pos];
        let s1 = soft[2 * pos + 1];
        let m0_0 = symbol_metric(s0, 0);
        let m0_1 = symbol_metric(s0, 1);
        let m1_0 = symbol_metric(s1, 0);
        let m1_1 = symbol_metric(s1, 1);
        nodes[pos].metrics = [m0_0 + m1_0, m0_0 + m1_1, m0_1 + m1_0, m0_1 + m1_1];
    }
    let tail = NBITS - 31;
    let delta = 60i32;
    let maxcycles = 10_000usize * NBITS;

    let mut np = 0usize;
    nodes[0].encstate = 0;
    let lsym = encode_pair(0);
    let m0 = nodes[0].metrics[lsym as usize];
    let m1 = nodes[0].metrics[(3 ^ lsym) as usize];
    if m0 > m1 {
        nodes[0].tm = [m0, m1];
    } else {
        nodes[0].tm = [m1, m0];
        nodes[0].encstate = nodes[0].encstate.wrapping_add(1);
    }
    nodes[0].branch = 0;
    nodes[0].gamma = 0;
    let mut t = 0i32;
    let mut cycles = 0usize;
    let mut done = false;
    while cycles < maxcycles {
        cycles += 1;
        let ngamma = nodes[np].gamma + nodes[np].tm[nodes[np].branch as usize];
        if ngamma >= t {
            if nodes[np].gamma < t + delta {
                while ngamma >= t + delta {
                    t += delta;
                }
            }
            let next_state = nodes[np].encstate << 1;
            np += 1;
            nodes[np].gamma = ngamma;
            nodes[np].encstate = next_state;
            if np == NBITS {
                done = true;
                break;
            }
            let lsym = encode_pair(nodes[np].encstate);
            if np >= tail {
                nodes[np].tm[0] = nodes[np].metrics[lsym as usize];
            } else {
                let m0 = nodes[np].metrics[lsym as usize];
                let m1 = nodes[np].metrics[(3 ^ lsym) as usize];
                if m0 > m1 {
                    nodes[np].tm = [m0, m1];
                } else {
                    nodes[np].tm = [m1, m0];
                    nodes[np].encstate = nodes[np].encstate.wrapping_add(1);
                }
            }
            nodes[np].branch = 0;
            continue;
        }
        // Threshold violated: back up and search the next branch.
        loop {
            if np == 0 || nodes[np - 1].gamma < t {
                t -= delta;
                if nodes[np].branch != 0 {
                    nodes[np].branch = 0;
                    nodes[np].encstate ^= 1;
                }
                break;
            }
            np -= 1;
            if np < tail && nodes[np].branch != 1 {
                nodes[np].branch += 1;
                nodes[np].encstate ^= 1;
                break;
            }
        }
    }
    if !done {
        return None;
    }
    let mut payload = [0u8; 7];
    for (byte_idx, slot) in payload.iter_mut().enumerate() {
        let node_idx = byte_idx * 8 + 7;
        *slot = (nodes[node_idx].encstate & 0xFF) as u8;
    }
    Some(payload)
}

// ---------------------------------------------------------------------------
// Audio front end and noncoherent demodulator.
// ---------------------------------------------------------------------------

fn resample_to_48k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - AUDIO_RATE).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = AUDIO_RATE / sample_rate;
    let out_len = (input.len() as f64 * ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    let n = input.len() as isize;
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let idx = pos.floor() as isize;
        let frac = pos - idx as f64;
        let get = |k: isize| -> f32 {
            if n == 0 {
                0.0
            } else if k < 0 {
                input[0]
            } else if k >= n {
                input[(n - 1) as usize]
            } else {
                input[k as usize]
            }
        };
        let p0 = get(idx - 1) as f64;
        let p1 = get(idx) as f64;
        let p2 = get(idx + 1) as f64;
        let p3 = get(idx + 2) as f64;
        let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
        let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let c = -0.5 * p0 + 0.5 * p2;
        out.push((((a * frac + b) * frac + c) * frac + p1) as f32);
    }
    out
}

fn design_lowpass(fs: f64, cutoff: f64, taps: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; taps];
    let m = (taps - 1) as f64;
    let fc = cutoff / fs;
    let mut sum = 0.0f64;
    for (i, v) in h.iter_mut().enumerate() {
        let x = i as f64 - m / 2.0;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
        };
        // Hamming window.
        let w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / m).cos();
        let val = sinc * w;
        *v = val as f32;
        sum += val;
    }
    for v in h.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
    h
}

/// Resample to 48 kHz, mix audio around 1500 Hz to complex baseband, low-pass
/// and decimate to the 6 kHz complex stream used by the detector.
fn to_baseband_6000(audio: &[f32]) -> Vec<(f32, f32)> {
    let taps = 97usize;
    let h = design_lowpass(AUDIO_RATE, 1700.0, taps);
    let mut h_rev = vec![0.0f32; taps];
    for (i, _) in h.iter().enumerate() {
        h_rev[i] = h[taps - 1 - i];
    }
    let mut hist = vec![(0.0f32, 0.0f32); 2 * taps];
    let mut w = 0usize;
    let mut c = 1.0f32;
    let mut s = 0.0f32;
    let step = -2.0 * std::f32::consts::PI * (BB_MIX_HZ as f32) / (AUDIO_RATE as f32);
    let cs = step.cos();
    let ss = step.sin();
    let mut out = Vec::with_capacity(audio.len() / 8);
    for (n, &x) in audio.iter().enumerate() {
        let re = x * c;
        let im = x * s;
        hist[w] = (re, im);
        hist[w + taps] = (re, im);
        w += 1;
        if w == taps {
            w = 0;
        }
        let nc = c * cs - s * ss;
        let ns = s * cs + c * ss;
        c = nc;
        s = ns;
        if n % 4096 == 0 {
            let norm = (c * c + s * s).sqrt();
            if norm > 0.0 {
                c /= norm;
                s /= norm;
            }
        }
        if n + 1 >= taps && (n + 1 - taps) % (AUDIO_RATE as usize / BB_RATE as usize) == 0 {
            let mut ar = 0.0f32;
            let mut ai = 0.0f32;
            let slice = &hist[w..w + taps];
            for j in 0..taps {
                ar += h_rev[j] * slice[j].0;
                ai += h_rev[j] * slice[j].1;
            }
            out.push((ar / 16.0, ai / 16.0));
        }
    }
    out
}

struct Candidate {
    /// Signed baseband bin relative to BB_MIX_HZ.
    bin: i32,
    sm_peak: f64,
}

struct Spectrum {
    /// Power spectra in bin-major layout: `data[bin * nframes + frame]`.
    data: Vec<f32>,
    nframes: usize,
    noise: f64,
    /// Average spectrum indexed by signed bin + 256.
    avg: Vec<f64>,
    /// 7-bin smoothed average spectrum indexed by signed bin + 256.
    smooth: Vec<f64>,
}

impl Spectrum {
    fn lookup(&self, bin: i32, frame: usize) -> f32 {
        if frame >= self.nframes {
            return 0.0;
        }
        let b = bin.rem_euclid(SPEC_FFT as i32) as usize;
        self.data[b * self.nframes + frame]
    }
}

/// Average spectrum of the 375 Hz complex baseband with a 7-bin (5 Hz) boxcar,
/// matching wsprd's candidate search resolution.
fn compute_spectrum(base: &[(f32, f32)]) -> Option<Spectrum> {
    if base.len() < SPEC_FFT {
        return None;
    }
    let nframes = (base.len() - SPEC_FFT) / SPEC_HOP + 1;
    let mut data = vec![0.0f32; SPEC_FFT * nframes];
    let window: Vec<f32> = (0..SPEC_FFT)
        .map(|i| (std::f64::consts::PI * i as f64 / (SPEC_FFT - 1) as f64).sin() as f32)
        .collect();
    let mut re = vec![0.0f32; SPEC_FFT];
    let mut im = vec![0.0f32; SPEC_FFT];
    for frame in 0..nframes {
        let start = frame * SPEC_HOP;
        for j in 0..SPEC_FFT {
            let (zr, zi) = base[start + j];
            re[j] = zr * window[j];
            im[j] = zi * window[j];
        }
        fft(&mut re, &mut im);
        for bin in 0..SPEC_FFT {
            data[bin * nframes + frame] = re[bin] * re[bin] + im[bin] * im[bin];
        }
    }
    let mut avg = vec![0.0f64; SPEC_FFT];
    for bin in 0..SPEC_FFT {
        let row = &data[bin * nframes..(bin + 1) * nframes];
        let mut sum = 0.0f64;
        for &v in row {
            sum += v as f64;
        }
        avg[bin] = sum / nframes as f64;
    }
    let mut smooth = vec![0.0f64; SPEC_FFT];
    for p in 0..SPEC_FFT {
        let signed = p as i32 - (SPEC_FFT / 2) as i32;
        let mut acc = 0.0f64;
        for d in -3i32..=3 {
            let b = (signed + d).rem_euclid(SPEC_FFT as i32) as usize;
            acc += avg[b];
        }
        smooth[p] = acc;
    }
    // Noise is the 30th percentile of the ±150 Hz WSPR window (bins 51..=461).
    let mut sorted = smooth[51..=461].to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise = sorted[sorted.len() * 30 / 100].max(1e-12);
    Some(Spectrum {
        data,
        nframes,
        noise,
        avg,
        smooth,
    })
}

fn extract_candidates(spec: &Spectrum, config: &WsprConfig) -> Vec<Candidate> {
    let bin_for_freq =
        |f: f64| -> i32 { (((f - BB_MIX_HZ) / BIN_HZ).round() as i32).clamp(-250, 250) };
    let b_min = bin_for_freq(config.freq_min_hz);
    let b_max = bin_for_freq(config.freq_max_hz);
    if b_max <= b_min {
        return Vec::new();
    }
    // wsprd's threshold is -8 dB in the WSPR bandwidth above the noise floor.
    let threshold = spec.noise * (1.0 + 10f64.powf(-8.0 / 10.0));
    let mut peaks: Vec<(i32, f64)> = Vec::new();
    for bin in b_min..=b_max {
        let p = (bin + (SPEC_FFT / 2) as i32) as usize;
        let v = spec.smooth[p];
        if v > threshold && v > spec.smooth[p - 1] && v > spec.smooth[p + 1] {
            peaks.push((bin, v));
        }
    }
    peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    peaks.truncate(config.max_candidates.max(1));
    peaks
        .into_iter()
        .map(|(bin, sm_peak)| Candidate { bin, sm_peak })
        .collect()
}

/// Coarse time/frequency/drift search on the averaged spectrum.  Returns
/// `(sync, centre_bin, k0_frame, total_drift_hz)`.
fn coarse_sync(
    spec: &Spectrum,
    cand_bin: i32,
    k0_min: i32,
    k0_max: i32,
) -> Option<(f64, i32, i32, i32)> {
    let mut best = (0.0f64, 0i32, 0i32, 0i32);
    let nframes = spec.nframes as i32;
    for ifr in (cand_bin - 3)..=(cand_bin + 3) {
        for k0 in k0_min..=k0_max {
            for drift in -4..=4 {
                let mut ss = 0.0f64;
                let mut pow = 0.0f64;
                let mut count = 0usize;
                for k in 0..WSPR_SYMBOLS {
                    let frame = k0 + 2 * k as i32;
                    if !(0..nframes).contains(&frame) {
                        continue;
                    }
                    let fr = frame as usize;
                    let ifd = (ifr as f64
                        + ((k as f64 - 81.0) / 81.0) * (drift as f64) / (2.0 * BIN_HZ))
                        .round() as i32;
                    let a0 = spec.lookup(ifd - 3, fr).max(0.0).sqrt() as f64;
                    let a1 = spec.lookup(ifd - 1, fr).max(0.0).sqrt() as f64;
                    let a2 = spec.lookup(ifd + 1, fr).max(0.0).sqrt() as f64;
                    let a3 = spec.lookup(ifd + 3, fr).max(0.0).sqrt() as f64;
                    let sign = if WSPR_SYNC[k] == 1 { 1.0 } else { -1.0 };
                    ss += sign * ((a1 + a3) - (a0 + a2));
                    pow += a0 + a1 + a2 + a3;
                    count += 1;
                }
                if count < 150 || pow <= 0.0 {
                    continue;
                }
                let sync = ss / pow;
                if sync > best.0 {
                    best = (sync, ifr, k0, drift);
                }
            }
        }
    }
    (best.0 > 0.0).then_some(best)
}

#[inline]
fn fir_complex_scalar(hist: &[f32], start: usize, coefs: &[f32], taps: usize) -> (f32, f32) {
    let mut ar = 0.0f32;
    let mut ai = 0.0f32;
    for j in 0..taps {
        let c = coefs[j];
        let base = (start + j) * 2;
        ar += c * hist[base];
        ai += c * hist[base + 1];
    }
    (ar, ai)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_complex_avx2(
    hist: &[f32],
    start: usize,
    coefs_dup: &[f32],
    taps: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let hp = hist.as_ptr();
    let cp = coefs_dup.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    unsafe {
        while k + 8 <= taps {
            let h0 = _mm256_loadu_ps(hp.add((start + k) * 2));
            let c0 = _mm256_loadu_ps(cp.add(k * 2));
            let h1 = _mm256_loadu_ps(hp.add((start + k + 4) * 2));
            let c1 = _mm256_loadu_ps(cp.add((k + 4) * 2));
            acc0 = _mm256_fmadd_ps(h0, c0, acc0);
            acc1 = _mm256_fmadd_ps(h1, c1, acc1);
            k += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s = _mm_add_ps(lo, hi);
        let sum = _mm_add_ps(s, _mm_shuffle_ps(s, s, 0x4E));
        let mut re = _mm_cvtss_f32(sum);
        let mut im = _mm_cvtss_f32(_mm_shuffle_ps(sum, sum, 1));
        for j in k..taps {
            let c = coefs_dup[j * 2];
            let base = (start + j) * 2;
            re += c * hist[base];
            im += c * hist[base + 1];
        }
        (re, im)
    }
}

/// Mix the candidate to DC, low-pass and decimate from 6 kHz to 375 Hz.
fn decimate_candidate(z: &[(f32, f32)], mix_hz: f64) -> Vec<(f32, f32)> {
    let taps = 129usize;
    let h = design_lowpass(BB_RATE, 160.0, taps);
    let mut coefs = vec![0.0f32; taps];
    for (i, &v) in h.iter().rev().enumerate() {
        coefs[i] = v;
    }
    let mut coefs_dup = Vec::with_capacity(taps * 2);
    for &c in &coefs {
        coefs_dup.push(c);
        coefs_dup.push(c);
    }
    let avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    // Interleaved (re, im) history duplicated so the latest `taps` complex
    // samples are contiguous for SIMD loads.
    let mut hist = vec![0.0f32; 4 * taps];
    let mut w = 0usize;
    let step = -2.0 * std::f32::consts::PI * (mix_hz as f32) / (BB_RATE as f32);
    let (ss, cs) = step.sin_cos();
    let mut c = 1.0f32;
    let mut s = 0.0f32;
    let mut out = Vec::with_capacity(z.len() / DEC_FACTOR + 1);
    for (n, &(re, im)) in z.iter().enumerate() {
        let mr = re * c - im * s;
        let mi = re * s + im * c;
        hist[w * 2] = mr;
        hist[w * 2 + 1] = mi;
        hist[(w + taps) * 2] = mr;
        hist[(w + taps) * 2 + 1] = mi;
        w += 1;
        if w == taps {
            w = 0;
        }
        let nc = c * cs - s * ss;
        let ns = s * cs + c * ss;
        c = nc;
        s = ns;
        if n % 4096 == 0 {
            let norm = (c * c + s * s).sqrt();
            if norm > 0.0 {
                c /= norm;
                s /= norm;
            }
        }
        if n + 1 >= taps && (n + 1 - taps) % DEC_FACTOR == 0 {
            let y = if avx2 {
                #[cfg(target_arch = "x86_64")]
                {
                    unsafe { fir_complex_avx2(&hist, w, &coefs_dup, taps) }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    fir_complex_scalar(&hist, w, &coefs, taps)
                }
            } else {
                fir_complex_scalar(&hist, w, &coefs, taps)
            };
            out.push(y);
        }
    }
    out
}

fn sync_and_soft(
    dec: &[(f32, f32)],
    lag: i64,
    delta_hz: f64,
    drift_hz: f64,
    mut soft: Option<&mut [f32; WSPR_SYMBOLS]>,
) -> Option<f64> {
    if lag < 0 {
        return None;
    }
    let end = lag as usize + WSPR_SYMBOLS * DEC_SYMBOL;
    if end > dec.len() {
        return None;
    }
    let mut ss = 0.0f64;
    let mut pow = 0.0f64;
    // The tone frequency for symbol k is linear in k (constant drift), so the
    // four tone phasors advance by fixed rotations each symbol instead of
    // recomputing sin_cos 4x per symbol per hypothesis.
    let two_pi = 2.0 * std::f64::consts::PI;
    let base0 = two_pi * ((delta_hz - 0.5 * drift_hz) / WSPR_SYMBOL_RATE - 1.5) / DEC_SYMBOL as f64;
    let drift_step = two_pi * (0.5 * drift_hz / 81.0 / WSPR_SYMBOL_RATE) / DEC_SYMBOL as f64;
    let tone_step = two_pi / DEC_SYMBOL as f64;
    let (mut sb, mut cb) = {
        let s = base0.sin() as f32;
        let c = base0.cos() as f32;
        (s, c)
    };
    let (step_sin, step_cos) = (drift_step.sin() as f32, drift_step.cos() as f32);
    let (tone_sin, tone_cos) = (tone_step.sin() as f32, tone_step.cos() as f32);
    for k in 0..WSPR_SYMBOLS {
        let start = lag as usize + k * DEC_SYMBOL;
        let symbols = &dec[start..start + DEC_SYMBOL];
        let mut amps = [0.0f64; 4];
        let mut cw = cb;
        let mut sw = sb;
        for (tone, amp) in amps.iter_mut().enumerate() {
            let mut c = 1.0f32;
            let mut s = 0.0f32;
            let mut acc_re = 0.0f32;
            let mut acc_im = 0.0f32;
            for &(re, im) in symbols {
                acc_re += re * c + im * s;
                acc_im += im * c - re * s;
                let nc = c * cw - s * sw;
                let ns = s * cw + c * sw;
                c = nc;
                s = ns;
            }
            *amp = ((acc_re * acc_re + acc_im * acc_im) as f64).sqrt();
            if tone < 3 {
                let nc = cw * tone_cos - sw * tone_sin;
                let ns = sw * tone_cos + cw * tone_sin;
                cw = nc;
                sw = ns;
            }
        }
        let nc = cb * step_cos - sb * step_sin;
        let ns = sb * step_cos + cb * step_sin;
        cb = nc;
        sb = ns;
        let sign = if WSPR_SYNC[k] == 1 { 1.0 } else { -1.0 };
        ss += sign * ((amps[1] + amps[3]) - (amps[0] + amps[2]));
        pow += amps[0] + amps[1] + amps[2] + amps[3];
        if let Some(ref mut out) = soft {
            out[k] = if WSPR_SYNC[k] == 1 {
                (amps[3] - amps[1]) as f32
            } else {
                (amps[2] - amps[0]) as f32
            };
        }
    }
    if pow <= 0.0 {
        return None;
    }
    Some(ss / pow)
}

/// Local noise estimate for the time-compressed WSPR-15 signal chain.  The
/// boxcar pre-filter used by `wspr15::compress_slot` colours the noise by
/// sinc^2(f/64 Hz) in the compressed spectrum; compensate that shape and
/// return the noise power on the same 7-bin-summed scale as `smooth`.
fn local_noise_smooth(spec: &Spectrum, cand_bin: i32) -> Option<f64> {
    let half = (SPEC_FFT / 2) as i32;
    let boxcar_gain = |bin_signed: i32| -> f64 {
        let f_hz = bin_signed as f64 * BIN_HZ;
        let x = std::f64::consts::PI * f_hz / 64.0;
        let sinc = if x.abs() < 1e-6 { 1.0 } else { x.sin() / x };
        sinc * sinc
    };
    let gain_c = boxcar_gain(cand_bin);
    if gain_c <= 0.05 {
        return None;
    }
    let mut vals: Vec<f64> = Vec::new();
    for d in -60i32..=60 {
        if d.abs() < 10 {
            continue;
        }
        let bin_signed = cand_bin + d;
        if bin_signed <= -half + 2 || bin_signed >= half - 2 {
            continue;
        }
        let gain = boxcar_gain(bin_signed);
        if gain > 0.05 {
            let idx = bin_signed.rem_euclid(SPEC_FFT as i32) as usize;
            vals.push(spec.avg[idx] / gain);
        }
    }
    if vals.len() < 8 {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(7.0 * vals[vals.len() / 2] * gain_c)
}

struct RefineResult {
    spot: WsprSpot,
    lag: i64,
    delta_hz: f64,
    drift_hz: f64,
}

fn refine_and_decode(
    base: &[(f32, f32)],
    cand: &Candidate,
    coarse_ifr: i32,
    coarse_k0: i32,
    coarse_drift: i32,
    noise: f64,
    min_sync: f64,
    snr_scaling_db: f32,
) -> Option<RefineResult> {
    let max_lag = base.len() as i64 - (WSPR_SYMBOLS * DEC_SYMBOL) as i64;
    if max_lag < 0 {
        return None;
    }
    let mut best_lag = ((coarse_k0 as i64 + 1) * SPEC_HOP as i64).clamp(0, max_lag);
    let mut best_delta = coarse_ifr as f64 * BIN_HZ;
    let mut best_drift = coarse_drift as f64;
    let eval = |lag: i64, delta: f64, drift: f64| -> f64 {
        if lag < 0 || lag > max_lag {
            return f64::NEG_INFINITY;
        }
        sync_and_soft(base, lag, delta, drift, None).unwrap_or(f64::NEG_INFINITY)
    };
    let mut best_sync = eval(best_lag, best_delta, best_drift);

    // Stage A: time alignment on a half-symbol grid around the coarse k0.
    for i in -5..=5 {
        let lag = (best_lag + i * 32).clamp(0, max_lag);
        let sync = eval(lag, best_delta, best_drift);
        if sync > best_sync {
            best_sync = sync;
            best_lag = lag;
        }
    }
    // Stage B: frequency search around the coarse bin (±0.75 Hz at 0.125 Hz).
    let base_delta = best_delta;
    for i in -6..=6 {
        let delta = base_delta + i as f64 * 0.125;
        let sync = eval(best_lag, delta, best_drift);
        if sync > best_sync {
            best_sync = sync;
            best_delta = delta;
        }
    }
    // Stage C: drift refinement around the coarse integer drift.
    let base_drift = best_drift;
    for i in -4..=4 {
        let drift = base_drift + i as f64 * 0.125;
        let sync = eval(best_lag, best_delta, drift);
        if sync > best_sync {
            best_sync = sync;
            best_drift = drift;
        }
    }
    // Stage D: fine time alignment.
    let base_lag = best_lag;
    for i in -3..=3 {
        let lag = (base_lag + i * 8).clamp(0, max_lag);
        let sync = eval(lag, best_delta, best_drift);
        if sync > best_sync {
            best_sync = sync;
            best_lag = lag;
        }
    }
    // Stage E: fine frequency.
    let base_delta = best_delta;
    for i in -4..=4 {
        let delta = base_delta + i as f64 * 0.05;
        let sync = eval(best_lag, delta, best_drift);
        if sync > best_sync {
            best_sync = sync;
            best_delta = delta;
        }
    }
    // Stage F: fine drift.
    let base_drift = best_drift;
    for i in -5..=5 {
        let drift = base_drift + i as f64 * 0.05;
        let sync = eval(best_lag, best_delta, drift);
        if sync > best_sync {
            best_sync = sync;
            best_drift = drift;
        }
    }
    if best_sync < min_sync {
        return None;
    }
    let mut soft = [0.0f32; WSPR_SYMBOLS];
    let sync = sync_and_soft(base, best_lag, best_delta, best_drift, Some(&mut soft))?;
    // Normalize soft symbols to rms 50 as in wsprd.
    let mut fsum = 0.0f64;
    let mut f2sum = 0.0f64;
    for &v in &soft {
        let x = v as f64;
        fsum += x / 162.0;
        f2sum += x * x / 162.0;
    }
    let var = f2sum - fsum * fsum;
    if var <= 1e-12 {
        return None;
    }
    let fac = var.sqrt();
    let mut soft_i = [0i32; WSPR_SYMBOLS];
    let mut soft_signed = [0f32; WSPR_SYMBOLS];
    for k in 0..WSPR_SYMBOLS {
        let v = (50.0 * soft[k] as f64 / fac).clamp(-128.0, 127.0);
        soft_signed[k] = v as f32;
        soft_i[k] = v.round() as i32;
    }
    let payload = fano_decode(&soft_i)?;
    let msg = unpack_wspr(&payload)?;
    // Reject random decodes that disagree strongly with the soft symbols.
    let syms = encode_wspr_symbols(&payload);
    let mut agree = 0usize;
    for k in 0..WSPR_SYMBOLS {
        let bit_one = syms[k] / 2 == 1;
        if (soft_signed[k] >= 0.0) == bit_one {
            agree += 1;
        }
    }
    if agree < 112 {
        return None;
    }
    let message = if msg.grid.is_empty() {
        format!("{} {}", msg.callsign, msg.power_dbm)
    } else {
        format!("{} {} {}", msg.callsign, msg.grid, msg.power_dbm)
    };
    let snr_db =
        (10.0 * (cand.sm_peak / noise - 1.0).max(1e-4).log10() - snr_scaling_db as f64) as f32;
    let spot = WsprSpot {
        // Compensate the linear-phase decimation FIRs: 97 taps at 48 kHz
        // (48 input samples) and 129 taps at 6 kHz (64 zero-rate samples).
        time_s: best_lag as f64 / DEC_RATE + 48.0 / AUDIO_RATE + 64.0 / BB_RATE,
        freq_hz: BB_MIX_HZ + best_delta,
        snr_db,
        drift_hz: best_drift as f32,
        sync: sync as f32,
        message,
        callsign: msg.callsign,
        grid: msg.grid,
        power_dbm: msg.power_dbm,
        payload,
    };
    Some(RefineResult {
        spot,
        lag: best_lag,
        delta_hz: best_delta,
        drift_hz: best_drift,
    })
}

/// Remove a decoded WSPR signal from the 375 Hz complex baseband so weaker
/// signals sharing the passband can be recovered on later passes.
fn subtract_signal(
    base: &mut [(f32, f32)],
    lag: i64,
    delta_hz: f64,
    drift_hz: f64,
    symbols: &[u8; WSPR_SYMBOLS],
) {
    if lag < 0 {
        return;
    }
    let two_pi = 2.0 * std::f64::consts::PI;
    let lag = lag as usize;
    for i in 0..WSPR_SYMBOLS {
        let start = lag + i * DEC_SYMBOL;
        if start + DEC_SYMBOL > base.len() {
            break;
        }
        let fp = delta_hz + 0.5 * drift_hz * ((i as f64 - 81.0) / 81.0);
        let dphi = two_pi / DEC_RATE * (fp + (symbols[i] as f64 - 1.5) * WSPR_SYMBOL_RATE);
        let (sd, cd) = dphi.sin_cos();
        let mut sn = 0.0f64;
        let mut cn = 1.0f64;
        let mut ci = 0.0f64;
        let mut cq = 0.0f64;
        for j in 0..DEC_SYMBOL {
            let (re, im) = base[start + j];
            let (re, im) = (re as f64, im as f64);
            ci += re * cn + im * sn;
            cq += im * cn - re * sn;
            let next_s = sn * cd + cn * sd;
            let next_c = cn * cd - sn * sd;
            sn = next_s;
            cn = next_c;
        }
        ci /= DEC_SYMBOL as f64;
        cq /= DEC_SYMBOL as f64;
        sn = 0.0;
        cn = 1.0;
        for j in 0..DEC_SYMBOL {
            let sr = (ci * cn - cq * sn) as f32;
            let si = (cq * cn + ci * sn) as f32;
            let sample = &mut base[start + j];
            sample.0 -= sr;
            sample.1 -= si;
            let next_s = sn * cd + cn * sd;
            let next_c = cn * cd - sn * sd;
            sn = next_s;
            cn = next_c;
        }
    }
}

/// Decode all WSPR transmissions in the supplied audio buffer.
///
/// `samples` is mono audio at `sample_rate` Hz; the standard 2-minute WSPR
/// window is 120 s with the burst starting a second or two into the buffer.
pub fn decode_wspr(samples: &[f32], sample_rate: f64, config: &WsprConfig) -> Vec<WsprSpot> {
    decode_wspr_with_snr(samples, sample_rate, config, false, 26.3)
}

/// Internal entry point used by WSPR-15, which needs a local noise estimate
/// and a different SNR scaling constant after time compression.
pub(crate) fn decode_wspr_with_snr(
    samples: &[f32],
    sample_rate: f64,
    config: &WsprConfig,
    local_noise: bool,
    snr_scaling_db: f32,
) -> Vec<WsprSpot> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_48k(samples, sample_rate);
    let z = to_baseband_6000(&audio);
    let mut base = decimate_candidate(&z, 0.0);
    if base.len() < WSPR_SYMBOLS * DEC_SYMBOL {
        return Vec::new();
    }
    let frame_s = SPEC_HOP as f64 / DEC_RATE;
    let k0_min = ((config.search_start_s / frame_s).floor() as i32 - 1).max(-2);
    let k0_max = (config.search_end_s / frame_s).ceil() as i32 + 1;
    let mut spots: Vec<WsprSpot> = Vec::new();
    let mut decoded: Vec<(String, f64)> = Vec::new();
    let mut previous_pass_new = true;
    for pass in 0..3 {
        if pass > 0 && !previous_pass_new {
            break;
        }
        let Some(spec) = compute_spectrum(&base) else {
            break;
        };
        let candidates = extract_candidates(&spec, config);
        let min_sync = if pass == 0 { 0.12 } else { 0.10 };
        let mut new_this_pass = 0usize;
        for cand in &candidates {
            let Some((_sync, ifr, k0, drift)) = coarse_sync(&spec, cand.bin, k0_min, k0_max) else {
                continue;
            };
            let noise = if local_noise {
                local_noise_smooth(&spec, cand.bin).unwrap_or(spec.noise)
            } else {
                spec.noise
            };
            let Some(result) = refine_and_decode(
                &base,
                cand,
                ifr,
                k0,
                drift,
                noise,
                min_sync,
                snr_scaling_db,
            ) else {
                continue;
            };
            let duplicate = decoded.iter().any(|(callsign, freq)| {
                *callsign == result.spot.callsign && (freq - result.spot.freq_hz).abs() < 4.0
            });
            if duplicate {
                continue;
            }
            let symbols = encode_wspr_symbols(&result.spot.payload);
            subtract_signal(
                &mut base,
                result.lag,
                result.delta_hz,
                result.drift_hz,
                &symbols,
            );
            decoded.push((result.spot.callsign.clone(), result.spot.freq_hz));
            spots.push(result.spot);
            new_this_pass += 1;
        }
        previous_pass_new = new_this_pass > 0;
    }
    spots.sort_by(|a, b| {
        a.freq_hz
            .partial_cmp(&b.freq_hz)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    spots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_and_unpacks_type1_message() {
        let payload = pack_wspr("K1ABC", "FN42", 33).expect("pack");
        let msg = unpack_wspr(&payload).expect("unpack");
        assert_eq!(msg.callsign, "K1ABC");
        assert_eq!(msg.grid, "FN42");
        assert_eq!(msg.power_dbm, 33);
        // Known 50-bit message bytes for "K1ABC FN42 33" can be cross-checked
        // via the round trip and the fixed sync/convolution structure.
        let symbols = encode_wspr_symbols(&payload);
        assert_eq!(symbols.len(), 162);
        for (i, s) in symbols.iter().enumerate() {
            assert_eq!(s & 1, WSPR_SYNC[i]);
            assert!(*s < 4);
        }
    }

    #[test]
    fn rejects_type1_callsign_without_digit() {
        assert!(pack_wspr("ABCD", "FN42", 33).is_none());
    }

    #[test]
    fn fano_decodes_clean_soft_symbols() {
        let payload = pack_wspr("K1ABC", "FN42", 33).unwrap();
        let symbols = encode_wspr_symbols(&payload);
        let mut soft = [0i32; WSPR_SYMBOLS];
        for (k, &sym) in symbols.iter().enumerate() {
            let bit = (sym / 2) as i32;
            soft[k] = if bit == 1 { 50 } else { -50 };
        }
        let decoded = fano_decode(&soft).expect("fano decode");
        assert_eq!(decoded, payload);
        let msg = unpack_wspr(&decoded).unwrap();
        assert_eq!(msg.message_text(), "K1ABC FN42 33");
    }

    fn payload_from_words(n1: u32, n2: u32) -> [u8; 7] {
        let mut data = [0u8; 7];
        data[0] = ((n1 >> 20) & 0xFF) as u8;
        data[1] = ((n1 >> 12) & 0xFF) as u8;
        data[2] = ((n1 >> 4) & 0xFF) as u8;
        data[3] = (((n1 & 0x0F) << 4) | ((n2 >> 18) & 0x0F)) as u8;
        data[4] = ((n2 >> 10) & 0xFF) as u8;
        data[5] = ((n2 >> 2) & 0xFF) as u8;
        data[6] = ((n2 & 0x03) << 6) as u8;
        data
    }

    #[test]
    fn callsign_hash_is_stable_15_bit_lookup3() {
        assert_eq!(callsign_hash("K1ABC"), 6521);
        assert_eq!(callsign_hash("W1AW"), 5970);
        assert_ne!(callsign_hash("K1ABC"), callsign_hash("K1ABD"));
        for call in ["K1ABC", "PJ4/K1ABC", "GW4ABC/P", "<not-a-hash>"] {
            assert!(callsign_hash(call) < 32_768);
        }
    }

    #[test]
    fn unpacks_type3_hashed_locators_and_rejects_bad_grids() {
        // Power 33 -> ntype = -34; low seven bits of n2 = ntype + 64 = 30.
        let n2 = 128 * 12_345 + 30;
        // Six-character locator "IO82AB" rotated for pack_call().
        let n1 = pack_call("O82ABI").expect("pack locator");
        let msg = unpack_wspr(&payload_from_words(n1, n2)).expect("valid type 3");
        assert_eq!(msg.callsign, "<12345>");
        assert_eq!(msg.grid, "IO82AB");
        assert_eq!(msg.power_dbm, 33);

        // Four-character locator "JO01  " padded with two spaces.
        let n1 = pack_call("O01  J").expect("pack 4-char locator");
        let msg = unpack_wspr(&payload_from_words(n1, n2)).expect("4-char type 3");
        assert_eq!(msg.grid, "JO01");

        // Garbled locators must not be shown as spots: an out-of-range grid
        // field letter ("NX97UC"), and a digit where a letter belongs
        // ("TQR4HQ").
        for raw in ["X97UCN", "QR4HQT"] {
            let n1 = pack_call(raw).expect("pack bad locator");
            assert!(
                unpack_wspr(&payload_from_words(n1, n2)).is_none(),
                "accepted invalid type-3 grid from {raw}"
            );
        }
    }

    #[test]
    fn type2_prefix_handling_matches_wsprd() {
        // "KH6" = ((20 * 37 + 17) * 37 + 6).
        assert_eq!(unpack_prefix(28_015, "K1ABC").as_deref(), Some("KH6/K1ABC"));
        // "  A" (one-character prefix A).
        assert_eq!(
            unpack_prefix((36 * 37 + 36) * 37 + 10, "K1ABC").as_deref(),
            Some("A/K1ABC")
        );
        // Corrupt prefix "4 6": only the text after the last space is used,
        // and a purely numeric prefix is rejected.
        let pfx_4_space_6 = (4 * 37 + 36) * 37 + 6;
        assert_eq!(unpack_prefix(pfx_4_space_6, "K1ABC"), None);
        // Single-character suffix /P is code 60000 + 25.
        assert_eq!(unpack_prefix(60_025, "K1ABC").as_deref(), Some("K1ABC/P"));
        // Two-digit suffix /12: 60000 + 26 + 12.
        assert_eq!(unpack_prefix(60_038, "K1ABC").as_deref(), Some("K1ABC/12"));
    }

    #[test]
    fn noise_only_slot_yields_no_false_spots() {
        let mut s = 0x1234_5678u32;
        let mut audio = vec![0.0f32; 120 * 48_000];
        for v in &mut audio {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = ((s as f32 / u32::MAX as f32) - 0.5) * 0.1;
        }
        let spots = decode_wspr(&audio, 48_000.0, &WsprConfig::default());
        assert!(
            spots.is_empty(),
            "noise produced {} WSPR spots: {:?}",
            spots.len(),
            spots.iter().map(|s| &s.message).collect::<Vec<_>>()
        );
    }

    #[test]
    fn decodes_late_drifted_wspr_burst() {
        let payload = pack_wspr("DL2NL", "JO31", 37).expect("pack");
        let symbols = encode_wspr_symbols(&payload);
        let fs = 48_000.0f64;
        let center_hz = 1435.0f64;
        let drift_hz = 1.5f64;
        let start_s = 5.5f64;
        let total = (120.0 * fs) as usize;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let samples_per_symbol = fs / WSPR_SYMBOL_RATE;
        let start_sample = (start_s * fs) as usize;
        for (k, &sym) in symbols.iter().enumerate() {
            let frac = (k as f64 - 81.0) / 81.0;
            let freq =
                center_hz + 0.5 * drift_hz * frac + (sym as f64 - 1.5) * WSPR_SYMBOL_RATE;
            let sym_start = start_sample + (k as f64 * samples_per_symbol).round() as usize;
            let sym_end =
                (start_sample + ((k + 1) as f64 * samples_per_symbol).round() as usize)
                    .min(total);
            for sample in &mut audio[sym_start..sym_end] {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                if phase > 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
                *sample = (phase.sin() * 0.15) as f32;
            }
        }
        let mut state = 0x1234_5678u32;
        for sample in &mut audio {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *sample += ((state as f32 / u32::MAX as f32) - 0.5) * 0.04;
        }
        let spots = decode_wspr(&audio, fs, &WsprConfig::default());
        let spot = spots
            .iter()
            .find(|s| s.callsign == "DL2NL")
            .unwrap_or_else(|| panic!("late drifted burst missed: {spots:?}"));
        assert_eq!(spot.grid, "JO31");
        assert!((spot.freq_hz - center_hz).abs() < 0.8, "freq {}", spot.freq_hz);
        assert!((spot.time_s - start_s).abs() < 0.2, "dt {}", spot.time_s);
    }

    #[test]
    fn decodes_synthetic_wspr_burst() {
        let payload = pack_wspr("K1ABC", "FN42", 33).expect("pack");
        let symbols = encode_wspr_symbols(&payload);
        let fs = 48_000.0f64;
        let center_hz = 1500.0f64;
        let start_s = 1.0f64;
        let duration_s = 120.0f64;
        let burst_s = WSPR_SYMBOLS as f64 / WSPR_SYMBOL_RATE;
        let total = (duration_s * fs) as usize;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let samples_per_symbol = fs / WSPR_SYMBOL_RATE;
        let start_sample = (start_s * fs) as usize;
        for (k, &sym) in symbols.iter().enumerate() {
            let freq = center_hz + (sym as f64 - 1.5) * WSPR_SYMBOL_RATE;
            let sym_start = start_sample + (k as f64 * samples_per_symbol).round() as usize;
            let sym_end =
                (start_sample + ((k + 1) as f64 * samples_per_symbol).round() as usize).min(total);
            for sample in &mut audio[sym_start..sym_end] {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                if phase > 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
                *sample += (phase.sin() * 0.25) as f32;
            }
        }
        assert!(start_s + burst_s < duration_s);
        let config = WsprConfig::default();
        let spots = decode_wspr(&audio, fs, &config);
        assert_eq!(spots.len(), 1, "spots: {spots:?}");
        let spot = &spots[0];
        assert_eq!(spot.callsign, "K1ABC");
        assert_eq!(spot.grid, "FN42");
        assert_eq!(spot.power_dbm, 33);
        assert!(
            (spot.freq_hz - center_hz).abs() < 0.8,
            "freq {}",
            spot.freq_hz
        );
        assert!((spot.time_s - start_s).abs() < 0.03, "dt {}", spot.time_s);
    }
}
