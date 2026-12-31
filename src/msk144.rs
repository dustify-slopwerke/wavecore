//! MSK144 meteor-scatter decoder.
//!
//! MSK144 transmits 72 ms pings of continuous-phase MSK at 2000 baud with
//! tones 1000 Hz apart.  Each frame carries 144 channel symbols:
//!
//! ```text
//! 8-bit sync + 48 codeword bits + 8-bit sync + 80 codeword bits
//! ```
//!
//! The 128 codeword bits are an LDPC(128,90) codeword over a 77-bit FT8-style
//! message plus a 13-bit CRC.  This module implements the CRC, the LDPC
//! encoder/decoder, the sync/tone mapping and an offline decoder.

use crate::ft8::decode_payload;
use crate::jt9::resample_to_12k;

const FS: f64 = 12_000.0;
const SYMBOL_SAMPLES: usize = 6;
const FRAME_SYMBOLS: usize = 144;
const SYNC_BITS: [i8; 8] = [-1, 1, 1, 1, -1, -1, 1, -1];

/// Generator rows of the systematic LDPC(128,90) parity part.  Each string
/// has 90 message-column bits (23 hex digits, of which the last only uses its
/// top two bits).
const GEN_HEX: [&str; 38] = [
    "a08ea80879050a5e94da994",
    "59f3b48040ca089c81ee880",
    "e4070262802e31b7b17d3dc",
    "95cbcbaf032dc3d960bacc8",
    "c4d79b5dcc21161a254ffbc",
    "93fde9cdbf2622a70868424",
    "e73b888bb1b01167379ba28",
    "45a0d0a0f39a7ad2439949c",
    "759acef19444bcad79c4964",
    "71eb4dddf4f5ed9e2ea17e0",
    "80f0ad76fb247d6b4ca8d38",
    "184fff3aa1b82dc66640104",
    "ca4e320bb382ed14cbb1094",
    "52514447b90e25b9e459e28",
    "dd10c1666e071956bd0df38",
    "99c332a0b792a2da8ef1ba8",
    "7bd9f688e7ed402e231aaac",
    "00fcad76eb647d6a0ca8c38",
    "6ac8d0499c43b02eed78d70",
    "2c2c764baf795b4788db010",
    "0e907bf9e280d2624823dd0",
    "b857a6e315afd8c1c925e64",
    "8deb58e22d73a141cae3778",
    "22d3cb80d92d6ac132dfe08",
    "754763877b28c187746855c",
    "1d1bb7cf6953732e04ebca4",
    "2c65e0ea4466ab9f5e1deec",
    "6dc530ca37fc916d1f84870",
    "49bccbbee152355be7ac984",
    "e8387f3f4367cf45a150448",
    "8ce25e03d67d51091c81884",
    "b798012ffa40a93852752c8",
    "2e43307933adfca37adc3c8",
    "ca06e0a42ca1ec782d6c06c",
    "c02b762927556a7039e638c",
    "4a3e9b7d08b6807f8619fac",
    "45e8030f68997bb68544424",
    "7e79362c16773efc6482e30",
];

/// A decoded MSK144 message.
#[derive(Debug, Clone)]
pub struct Msk144Message {
    pub message: String,
    pub freq_hz: f32,
    pub start_sample: usize,
    pub sync_errors: u8,
}

pub(crate) fn generator_rows() -> Vec<Vec<usize>> {
    let mut rows = Vec::with_capacity(GEN_HEX.len());
    for line in GEN_HEX {
        let mut cols = Vec::new();
        for (j, ch) in line.bytes().enumerate() {
            let v = (ch as char).to_digit(16).unwrap_or(0);
            let ibmax = if j == 22 { 2 } else { 4 };
            for jj in 0..ibmax {
                if (v >> (3 - jj)) & 1 != 0 {
                    cols.push(j * 4 + jj);
                }
            }
        }
        rows.push(cols);
    }
    rows
}

/// CRC-13 used by MSK144.  Matches `boost::augmented_crc<13, 0x15d7>` over
/// the 12-byte buffer cleared to zero except for the leading 77 message bits.
fn crc13_bytes(data: &[u8; 12]) -> u16 {
    let mut r: u16 = 0;
    for &byte in data {
        for bit_index in (0..8).rev() {
            let bit = ((byte >> bit_index) & 1) as u16;
            let quotient = r & 0x1000;
            r = ((r << 1) | bit) & 0x1fff;
            if quotient != 0 {
                r ^= 0x15d7;
            }
            r &= 0x1fff;
        }
    }
    r
}

fn message77_bytes(message: &[u8; 77]) -> [u8; 12] {
    let mut bytes = [0u8; 12];
    for (i, &bit) in message.iter().enumerate() {
        if bit & 1 != 0 {
            bytes[i / 8] |= 0x80 >> (i % 8);
        }
    }
    bytes
}

fn crc13_message(message: &[u8; 77]) -> u16 {
    crc13_bytes(&message77_bytes(message))
}

fn crc13_ok(codeword: &[u8; 128]) -> bool {
    let mut message = [0u8; 77];
    message.copy_from_slice(&codeword[..77]);
    let expected = crc13_message(&message);
    let mut got = 0u16;
    for i in 0..13 {
        got = (got << 1) | (codeword[77 + i] & 1) as u16;
    }
    got == expected
}

#[cfg(test)]
pub(crate) fn encode_codeword(message: &[u8; 77], rows: &[Vec<usize>]) -> [u8; 128] {
    let crc = crc13_message(message);
    let mut msg90 = [0u8; 90];
    msg90[..77].copy_from_slice(message);
    for i in 0..13 {
        msg90[77 + i] = ((crc >> (12 - i)) & 1) as u8;
    }
    let mut cw = [0u8; 128];
    cw[..90].copy_from_slice(&msg90);
    for (row_index, cols) in rows.iter().enumerate() {
        let mut parity = 0u8;
        for &c in cols {
            parity ^= msg90[c];
        }
        cw[90 + row_index] = parity;
    }
    cw
}

fn syndrome_ok(cw: &[u8; 128], rows: &[Vec<usize>]) -> bool {
    for (row_index, cols) in rows.iter().enumerate() {
        let mut parity = cw[90 + row_index];
        for &c in cols {
            parity ^= cw[c];
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

/// Sum-product belief propagation over the 38 systematic parity checks.
pub(crate) fn ldpc_decode(
    mut llr: [f64; 128],
    rows: &[Vec<usize>],
    max_iters: usize,
) -> Option<[u8; 128]> {
    let checks = rows.len();
    // Variable-to-check and check-to-variable messages, indexed per check.
    let mut v2c: Vec<Vec<f64>> = rows.iter().map(|r| vec![0.0; r.len() + 1]).collect();
    let mut c2v: Vec<Vec<f64>> = rows.iter().map(|r| vec![0.0; r.len() + 1]).collect();
    // Per-bit list of (check, edge).
    let mut bit_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 128];
    for (ci, cols) in rows.iter().enumerate() {
        for (ei, &col) in cols.iter().enumerate() {
            bit_edges[col].push((ci, ei));
        }
        // The parity bit is the last edge of each check.
        bit_edges[90 + ci].push((ci, cols.len()));
    }
    for x in llr.iter_mut() {
        if x.abs() < 1e-6 {
            *x = 1e-6 * x.signum().max(-1.0);
        }
    }
    for ci in 0..checks {
        for ei in 0..v2c[ci].len() {
            let col = if ei < rows[ci].len() {
                rows[ci][ei]
            } else {
                90 + ci
            };
            v2c[ci][ei] = llr[col];
            c2v[ci][ei] = 0.0;
        }
    }

    for _iter in 0..max_iters {
        let mut zn = llr;
        for bit in 0..128 {
            for &(ci, ei) in &bit_edges[bit] {
                zn[bit] += c2v[ci][ei];
            }
        }
        let mut hard = [0u8; 128];
        for i in 0..128 {
            hard[i] = if zn[i] > 0.0 { 1 } else { 0 };
        }
        if syndrome_ok(&hard, rows) && crc13_ok(&hard) {
            return Some(hard);
        }

        // Variable to check.
        for ci in 0..checks {
            let d = v2c[ci].len();
            for ei in 0..d {
                let col = if ei < rows[ci].len() {
                    rows[ci][ei]
                } else {
                    90 + ci
                };
                let mut val = llr[col];
                for &(cj, ej) in &bit_edges[col] {
                    if cj != ci {
                        val += c2v[cj][ej];
                    }
                }
                v2c[ci][ei] = val;
            }
        }
        // Check to variable.
        for ci in 0..checks {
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
    let mut zn = llr;
    for bit in 0..128 {
        for &(ci, ei) in &bit_edges[bit] {
            zn[bit] += c2v[ci][ei];
        }
    }
    let mut hard = [0u8; 128];
    for i in 0..128 {
        hard[i] = if zn[i] > 0.0 { 1 } else { 0 };
    }
    if syndrome_ok(&hard, rows) && crc13_ok(&hard) {
        Some(hard)
    } else {
        None
    }
}

/// Recover the per-symbol tone bits and approximate carrier from real audio
/// sampled at 12 kHz.  For a constant-amplitude sinusoid
/// `x[n] = A cos(phi[n])`, three consecutive samples inside a symbol satisfy
/// `x[n-1] + x[n+1] = 2 cos(omega) x[n]`.  Picking the largest-magnitude
/// interior sample of each six-sample symbol avoids the zero crossings and
/// the non-causal smearing a Hilbert transform produces at tone changes.
fn extract_tones(audio: &[f32], phase: usize) -> Option<(Vec<u8>, f32)> {
    let peak = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if peak < 1e-5 {
        return None;
    }
    let mut freqs: Vec<Option<f32>> = Vec::new();
    let mut idx = phase;
    while idx + 5 < audio.len() {
        let mut best_off = 1usize;
        let mut best_mag = 0.0f32;
        for off in 1..=4 {
            let mag = audio[idx + off].abs();
            if mag > best_mag {
                best_mag = mag;
                best_off = off;
            }
        }
        if best_mag > peak * 0.08 {
            let xm = audio[idx + best_off];
            let xp = audio[idx + best_off - 1];
            let xn = audio[idx + best_off + 1];
            let cosw = ((xp + xn) / (2.0 * xm)).clamp(-1.0, 1.0);
            let freq = cosw.acos() as f32 * (FS as f32) / (2.0 * std::f32::consts::PI);
            freqs.push(Some(freq));
        } else {
            freqs.push(None);
        }
        idx += SYMBOL_SAMPLES;
    }
    let valid: Vec<f32> = freqs.iter().flatten().copied().collect();
    if valid.is_empty() {
        return None;
    }
    // Two-means threshold separates the low and high tone frequencies.
    let mean = valid.iter().sum::<f32>() / valid.len() as f32;
    let mut threshold = mean;
    for _ in 0..6 {
        let (mut sl, mut cl, mut sh, mut ch) = (0.0f32, 0usize, 0.0f32, 0usize);
        for &f in &valid {
            if f < threshold {
                sl += f;
                cl += 1;
            } else {
                sh += f;
                ch += 1;
            }
        }
        if cl == 0 || ch == 0 {
            break;
        }
        let low = sl / cl as f32;
        let high = sh / ch as f32;
        threshold = (low + high) / 2.0;
    }
    let tones: Vec<u8> = freqs
        .iter()
        .map(|f| match f {
            Some(f) if *f > threshold => 1,
            _ => 0,
        })
        .collect();
    Some((tones, threshold))
}

/// Recover the differentially mapped ±1 channel bits from 144 tones.
fn tone_to_bitseq(tones: &[u8]) -> [i8; 144] {
    let mut b = [0i8; 144];
    b[0] = 1;
    for k in 1..144 {
        let j = k - 1;
        let prod = match (j % 2 == 0, tones[j] != 0) {
            (true, false) => 1,
            (true, true) => -1,
            (false, true) => 1,
            (false, false) => -1,
        };
        b[k] = b[k - 1] * prod;
    }
    b
}

fn score_and_extract(tones: &[u8]) -> (u8, [u8; 128]) {
    let b = tone_to_bitseq(tones);
    let mut plus = 0u8;
    for (i, &pos) in [0usize, 1, 2, 3, 4, 5, 6, 7, 56, 57, 58, 59, 60, 61, 62, 63]
        .iter()
        .enumerate()
    {
        let bit = if b[pos] > 0 { 1i8 } else { -1i8 };
        if bit == SYNC_BITS[i % 8] {
            plus += 1;
        }
    }
    let sign = if plus >= 8 { 1i8 } else { -1i8 };
    let errors = if sign > 0 { 16 - plus } else { plus };
    let mut cw = [0u8; 128];
    for i in 0..48 {
        cw[i] = if b[8 + i] * sign > 0 { 1 } else { 0 };
    }
    for i in 0..80 {
        cw[48 + i] = if b[64 + i] * sign > 0 { 1 } else { 0 };
    }
    (errors, cw)
}

fn decode_cw(cw: &[u8; 128], rows: &[Vec<usize>]) -> Option<String> {
    let mut llr = [0.0f64; 128];
    for i in 0..128 {
        llr[i] = if cw[i] != 0 { 1.0 } else { -1.0 };
    }
    let hard = ldpc_decode(llr, rows, 10)?;
    let mut payload = [0u8; 10];
    for i in 0..77 {
        if hard[i] & 1 != 0 {
            payload[i / 8] |= 0x80 >> (i % 8);
        }
    }
    Some(decode_payload(&payload))
}

/// Decode MSK144 pings from mono 12 kHz-or-higher audio.
pub fn decode_msk144(samples: &[f32], sample_rate: f64) -> Vec<Msk144Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_12k(samples, sample_rate);
    let rows = generator_rows();
    let mut results: Vec<Msk144Message> = Vec::new();
    let mut per_phase: Vec<(Vec<u8>, f32)> = Vec::new();
    for phase in 0..SYMBOL_SAMPLES {
        if let Some(extracted) = extract_tones(&audio, phase) {
            per_phase.push(extracted);
        }
    }

    // Collect phase/offset candidates ranked by sync matches summed over the
    // repeated frames present in the buffer.
    let mut candidates: Vec<(u32, usize, usize)> = Vec::new();
    for (phase, (tones, _)) in per_phase.iter().enumerate() {
        if tones.len() < FRAME_SYMBOLS {
            continue;
        }
        for start in 0..FRAME_SYMBOLS {
            if start + FRAME_SYMBOLS > tones.len() {
                break;
            }
            let mut total = 0u32;
            let mut m = start;
            while m + FRAME_SYMBOLS <= tones.len() {
                let (errors, _) = score_and_extract(&tones[m..m + FRAME_SYMBOLS]);
                total += (16 - errors) as u32;
                m += FRAME_SYMBOLS;
            }
            candidates.push((total, phase, start));
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    candidates.truncate(24);

    for &(_, phase, start) in &candidates {
        let (tones, carrier) = &per_phase[phase];
        let mut m = start;
        while m + FRAME_SYMBOLS <= tones.len() {
            let (errors, cw) = score_and_extract(&tones[m..m + FRAME_SYMBOLS]);
            let mut decoded_msg = if errors <= 4 {
                decode_cw(&cw, &rows).map(|m| (m, errors))
            } else {
                None
            };
            // Fall back to the coherent matched-filter decoder when the hard
            // discriminator path does not produce a valid message.
            if decoded_msg.is_none() && errors <= 4 {
                let approx_start = (phase + m * SYMBOL_SAMPLES) as isize;
                if let Some((msg, sync_errors)) =
                    decode_frame_coherent_search(&audio, approx_start, *carrier, &rows)
                {
                    decoded_msg = Some((msg, sync_errors));
                }
            }
            if let Some((message, sync_errors)) = decoded_msg {
                let sample_index = (phase + m * SYMBOL_SAMPLES) as f64;
                if !results.iter().any(|r| r.message == message) {
                    results.push(Msk144Message {
                        message,
                        freq_hz: *carrier,
                        start_sample: (sample_index * sample_rate / FS) as usize,
                        sync_errors,
                    });
                }
            }
            m += FRAME_SYMBOLS;
        }
    }
    results
}

/// WSJT-X 12-bit callsign-pair hash used by MSK40 shorthand reports.
pub fn msk40_hash_pair(call1: &str, call2: &str) -> u16 {
    let text = format!(
        "{} {}",
        call1.trim().to_ascii_uppercase(),
        call2.trim().to_ascii_uppercase()
    );
    let mut key = [b' '; 37];
    for (i, b) in text.bytes().take(37).enumerate() {
        key[i] = b;
    }
    (lookup3_hash(&key, 146) & 0x0fff) as u16
}

/// Human-readable report string for an MSK40 report index.
pub fn msk40_report(index: u8) -> &'static str {
    MSK40_REPORTS[(index as usize) & 15]
}

fn lookup3_hash(key: &[u8], initval: u32) -> u32 {
    let mut a = 0xdead_beefu32
        .wrapping_add(key.len() as u32)
        .wrapping_add(initval);
    let mut b = a;
    let mut c = a;
    let mut off = 0usize;
    let mut remaining = key.len();
    while remaining > 12 {
        let w = |i: usize| -> u32 {
            u32::from_le_bytes([
                key[off + i],
                key[off + i + 1],
                key[off + i + 2],
                key[off + i + 3],
            ])
        };
        a = a.wrapping_add(w(0));
        b = b.wrapping_add(w(4));
        c = c.wrapping_add(w(8));
        lookup3_mix(&mut a, &mut b, &mut c);
        off += 12;
        remaining -= 12;
    }
    let k = &key[off..];
    if remaining >= 1 {
        a = a.wrapping_add(k[0] as u32);
    }
    if remaining >= 2 {
        a = a.wrapping_add((k[1] as u32) << 8);
    }
    if remaining >= 3 {
        a = a.wrapping_add((k[2] as u32) << 16);
    }
    if remaining >= 4 {
        a = a.wrapping_add((k[3] as u32) << 24);
    }
    if remaining >= 5 {
        b = b.wrapping_add(k[4] as u32);
    }
    if remaining >= 6 {
        b = b.wrapping_add((k[5] as u32) << 8);
    }
    if remaining >= 7 {
        b = b.wrapping_add((k[6] as u32) << 16);
    }
    if remaining >= 8 {
        b = b.wrapping_add((k[7] as u32) << 24);
    }
    if remaining >= 9 {
        c = c.wrapping_add(k[8] as u32);
    }
    if remaining >= 10 {
        c = c.wrapping_add((k[9] as u32) << 8);
    }
    if remaining >= 11 {
        c = c.wrapping_add((k[10] as u32) << 16);
    }
    if remaining >= 12 {
        c = c.wrapping_add((k[11] as u32) << 24);
    }
    lookup3_final(&mut a, &mut b, &mut c);
    c & 0x7fff
}

fn lookup3_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= c.rotate_left(4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= a.rotate_left(6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= b.rotate_left(8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= c.rotate_left(16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= a.rotate_left(19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= b.rotate_left(4);
    *b = b.wrapping_add(*a);
}

fn lookup3_final(a: &mut u32, b: &mut u32, c: &mut u32) {
    *c ^= *b;
    *c = c.wrapping_sub(b.rotate_left(14));
    *a ^= *c;
    *a = a.wrapping_sub(c.rotate_left(11));
    *b ^= *a;
    *b = b.wrapping_sub(a.rotate_left(25));
    *c ^= *b;
    *c = c.wrapping_sub(b.rotate_left(16));
    *a ^= *c;
    *a = a.wrapping_sub(c.rotate_left(4));
    *b ^= *a;
    *b = b.wrapping_sub(a.rotate_left(14));
    *c ^= *b;
    *c = c.wrapping_sub(b.rotate_left(24));
}

/// Coherent MSK144 matched-filter decoder for one frame starting at
/// `start_sample` with carrier `carrier_hz`, ported from WSJT-X's
/// `msk144decodeframe`.  Returns the decoded message and sync error count.
fn decode_frame_coherent(
    audio: &[f32],
    start_sample: isize,
    carrier_hz: f32,
    rows: &[Vec<usize>],
) -> Option<(String, u8)> {
    const PP: [f64; 12] = [
        0.0,
        0.25881904510252074,
        0.5,
        0.7071067811865475,
        0.8660254037844386,
        0.9659258262890683,
        1.0,
        0.9659258262890683,
        0.8660254037844386,
        0.7071067811865475,
        0.5,
        0.25881904510252074,
    ];
    // Locate the frame's energy and create a complex baseband slice by
    // mixing with the carrier and low-pass filtering away the negative image.
    let taps = 65usize;
    let delay = (taps - 1) as isize / 2;
    let audio_len = audio.len() as isize;
    let fc = carrier_hz as f64;
    let w = -2.0 * std::f64::consts::PI * fc / FS;
    let (sw, cw) = w.sin_cos();
    // Low-pass windowed sinc, cutoff 1.4 kHz.
    let mut h = vec![0.0f64; taps];
    let mut hsum = 0.0f64;
    let fc_cut = 1400.0 / FS;
    for (i, v) in h.iter_mut().enumerate() {
        let x = i as f64 - (taps - 1) as f64 / 2.0;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc_cut
        } else {
            (2.0 * std::f64::consts::PI * fc_cut * x).sin() / (std::f64::consts::PI * x)
        };
        let win = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / (taps - 1) as f64).cos();
        *v = sinc * win;
        hsum += *v;
    }
    for v in h.iter_mut() {
        *v /= hsum;
    }
    // Mixed samples needed around the frame.
    let mix_len = 864 + 2 * taps as usize;
    let mix_start = start_sample - delay - (taps as isize / 2);
    let mut mix_re = vec![0.0f64; mix_len];
    let mut mix_im = vec![0.0f64; mix_len];
    for i in 0..mix_len {
        let n = mix_start + i as isize;
        let x = if n >= 0 && n < audio_len {
            audio[n as usize] as f64
        } else {
            0.0
        };
        let phase = w * n as f64;
        let (sn, cn) = phase.sin_cos();
        let _ = (sw, cw);
        mix_re[i] = x * cn;
        mix_im[i] = x * sn;
    }
    let mut c_re = vec![0.0f64; 864];
    let mut c_im = vec![0.0f64; 864];
    let out_offset = (delay + taps as isize / 2) as usize;
    for t in 0..864usize {
        let center = out_offset + t + delay as usize;
        let mut ar = 0.0f64;
        let mut ai = 0.0f64;
        for (k, &hk) in h.iter().enumerate() {
            ar += hk * mix_re[center - k];
            ai += hk * mix_im[center - k];
        }
        c_re[t] = ar;
        c_im[t] = ai;
    }
    // Sync waveform.
    let s8 = [-1.0f64, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0];
    let mut cb_re = [0.0f64; 42];
    let mut cb_im = [0.0f64; 42];
    for i in 0..6 {
        cb_im[i] = PP[6 + i] * s8[0];
    }
    for block in 0..3 {
        for i in 0..12 {
            cb_im[6 + block * 12 + i] = PP[i] * s8[2 + 2 * block];
        }
    }
    for block in 0..3 {
        for i in 0..12 {
            cb_re[block * 12 + i] = PP[i] * s8[1 + 2 * block];
        }
    }
    for i in 0..6 {
        cb_re[36 + i] = PP[i] * s8[7];
    }
    // Estimate carrier phase from both sync words.
    let mut cca = (0.0f64, 0.0f64);
    let mut ccb = (0.0f64, 0.0f64);
    for i in 0..42 {
        let cr = c_re[i] * cb_re[i] + c_im[i] * cb_im[i];
        let ci = c_im[i] * cb_re[i] - c_re[i] * cb_im[i];
        cca.0 += cr;
        cca.1 += ci;
        let j = 336 + i;
        let cr2 = c_re[j] * cb_re[i] + c_im[j] * cb_im[i];
        let ci2 = c_im[j] * cb_re[i] - c_re[j] * cb_im[i];
        ccb.0 += cr2;
        ccb.1 += ci2;
    }
    let phase0 = (cca.1 + ccb.1).atan2(cca.0 + ccb.0);
    let (sin_p, cos_p) = phase0.sin_cos();
    for i in 0..864 {
        let r = c_re[i] * cos_p + c_im[i] * sin_p;
        let m = c_im[i] * cos_p - c_re[i] * sin_p;
        c_re[i] = r;
        c_im[i] = m;
    }
    // Matched filter with half-sine pulses.
    let mut soft = [0.0f64; 144];
    for i in 0..6 {
        soft[0] += c_im[i] * PP[6 + i] + c_im[858 + i] * PP[i];
    }
    for i in 0..12 {
        soft[1] += c_re[i] * PP[i];
    }
    for i in 2..=72usize {
        let start_q = (i - 1) * 12 - 6;
        let start_i = (i - 1) * 12;
        let mut sq = 0.0f64;
        let mut si = 0.0f64;
        for k in 0..12 {
            sq += c_im[start_q + k] * PP[k];
            si += c_re[start_i + k] * PP[k];
        }
        soft[2 * i - 2] = sq;
        soft[2 * i - 1] = si;
    }
    let mut hard = [0u8; 144];
    for i in 0..144 {
        hard[i] = if soft[i] >= 0.0 { 1 } else { 0 };
    }
    let mut nbadsync = 0u8;
    for i in 0..8 {
        let h = if hard[i] != 0 { 1.0f64 } else { -1.0 };
        if h != s8[i] {
            nbadsync += 1;
        }
        let h2 = if hard[56 + i] != 0 { 1.0f64 } else { -1.0 };
        if h2 != s8[i] {
            nbadsync += 1;
        }
    }
    if nbadsync > 4 {
        return None;
    }
    let mean = soft.iter().sum::<f64>() / 144.0;
    let var = soft.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 144.0;
    let stddev = var.max(1e-18).sqrt();
    let mut llr = [0.0f64; 128];
    for i in 0..48 {
        llr[i] = 2.0 * ((soft[8 + i] - mean) / stddev) / (0.60 * 0.60);
    }
    for i in 0..80 {
        llr[48 + i] = 2.0 * ((soft[64 + i] - mean) / stddev) / (0.60 * 0.60);
    }
    let cw = ldpc_decode(llr, rows, 10)?;
    let mut payload = [0u8; 10];
    for i in 0..77 {
        if cw[i] & 1 != 0 {
            payload[i / 8] |= 0x80 >> (i % 8);
        }
    }
    Some((decode_payload(&payload), nbadsync))
}

/// Search a small carrier-frequency/timing neighborhood around a candidate
/// frame with the coherent matched-filter decoder.
fn decode_frame_coherent_search(
    audio: &[f32],
    approx_start: isize,
    carrier_hz: f32,
    rows: &[Vec<usize>],
) -> Option<(String, u8)> {
    for df in [0.0f32, 4.0, -4.0, 8.0, -8.0, 12.0, -12.0] {
        for back in 0..6isize {
            if let Some(res) =
                decode_frame_coherent(audio, approx_start - back, carrier_hz + df, rows)
            {
                return Some(res);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// MSK40 shorthand frames (40 symbols, 16-bit hash/report payload).
// ---------------------------------------------------------------------------

const S8R_I8: [i8; 8] = [1, -1, 1, 1, -1, -1, -1, 1];
const MSK40_COLORDER: [u8; 32] = [
    4, 1, 2, 3, 0, 8, 6, 10, 13, 28, 20, 23, 17, 15, 27, 25, 16, 12, 18, 19, 7, 21, 22, 11, 24, 5,
    26, 14, 9, 29, 30, 31,
];
const MSK40_GEN: [u16; 16] = [
    0x4428, 0x5a6b, 0x1b04, 0x2c12, 0x60c4, 0x1071, 0xbe6a, 0x36dd, 0xc580, 0xad9a, 0xeca2, 0x7843,
    0x332e, 0xa685, 0x5906, 0x1efe,
];
const MSK40_REPORTS: [&str; 16] = [
    "-03", "+00", "+03", "+06", "+10", "+13", "+16", "R-03", "R+00", "R+03", "R+06", "R+10",
    "R+13", "R+16", "RRR", "73",
];

/// A decoded MSK40 shorthand message (12-bit callsign-pair hash + report).
#[derive(Debug, Clone)]
pub struct Msk40Message {
    pub message: String,
    pub hash: u16,
    pub report: u8,
    pub freq_hz: f32,
    pub start_sample: usize,
    pub sync_errors: u8,
}

/// Encode a 16-bit MSK40 hash/report word into 40 tones.
pub fn encode_msk40_ig(ig: u16) -> Vec<u8> {
    let mut message = [0u8; 16];
    for i in 0..16 {
        message[i] = ((ig >> i) & 1) as u8;
    }
    let mut parity = [0u8; 16];
    for row in 0..16 {
        let mut p = 0u8;
        for j in 0..16 {
            if (MSK40_GEN[row] >> (15 - j)) & 1 != 0 {
                p ^= message[j];
            }
        }
        parity[row] = p;
    }
    let mut itmp = [0u8; 32];
    itmp[..16].copy_from_slice(&parity);
    itmp[16..].copy_from_slice(&message);
    let mut codeword = [0u8; 32];
    for j in 0..32 {
        codeword[MSK40_COLORDER[j] as usize] = itmp[j];
    }
    let mut bitseq = [0i8; 40];
    bitseq[..8].copy_from_slice(&S8R_I8);
    for i in 0..32 {
        bitseq[8 + i] = if codeword[i] != 0 { 1 } else { -1 };
    }
    let mut tones = [0u8; 40];
    for j in 0..40 {
        let prod = bitseq[j] * bitseq[(j + 1) % 40];
        tones[j] = if j % 2 == 0 {
            (prod == -1) as u8
        } else {
            (prod == 1) as u8
        };
    }
    tones.to_vec()
}

fn decode_msk40_window(tones: &[u8]) -> Option<(u16, u8, u8)> {
    if tones.len() != 40 {
        return None;
    }
    let mut b = [0i8; 40];
    b[0] = 1;
    for k in 1..40 {
        let j = k - 1;
        let prod = match (j % 2 == 0, tones[j] != 0) {
            (true, false) => 1,
            (true, true) => -1,
            (false, true) => 1,
            (false, false) => -1,
        };
        b[k] = b[k - 1] * prod;
    }
    let mut plus = 0u8;
    for i in 0..8 {
        let bit = if b[i] > 0 { 1i8 } else { -1i8 };
        if bit == S8R_I8[i] {
            plus += 1;
        }
    }
    let sign = if plus >= 4 { 1i8 } else { -1i8 };
    let sync_errors = if sign > 0 { 8 - plus } else { plus };
    if sync_errors > 3 {
        return None;
    }
    let mut codeword = [0u8; 32];
    for i in 0..32 {
        codeword[i] = if b[8 + i] * sign > 0 { 1 } else { 0 };
    }
    let mut itmp = [0u8; 32];
    for j in 0..32 {
        itmp[j] = codeword[MSK40_COLORDER[j] as usize];
    }
    let message = &itmp[16..32];
    let parity = &itmp[..16];
    for row in 0..16 {
        let mut p = 0u8;
        for j in 0..16 {
            if (MSK40_GEN[row] >> (15 - j)) & 1 != 0 {
                p ^= message[j];
            }
        }
        if p != parity[row] {
            return None;
        }
    }
    let mut ig = 0u16;
    for i in 0..16 {
        if message[i] & 1 != 0 {
            ig |= 1 << i;
        }
    }
    Some((ig >> 4, (ig & 0x0f) as u8, sync_errors))
}

/// Decode MSK40 shorthand pings from mono audio (returns raw hash + report).
pub fn decode_msk40(samples: &[f32], sample_rate: f64) -> Vec<Msk40Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_12k(samples, sample_rate);
    let mut out: Vec<Msk40Message> = Vec::new();
    for phase in 0..SYMBOL_SAMPLES {
        let Some((tones, carrier)) = extract_tones(&audio, phase) else {
            continue;
        };
        if tones.len() < 40 {
            continue;
        }
        for start in 0..=tones.len() - 40 {
            if let Some((hash, report, sync_errors)) =
                decode_msk40_window(&tones[start..start + 40])
            {
                let message = format!("<{:04}> {}", hash, MSK40_REPORTS[report as usize]);
                if out.iter().any(|m| m.message == message) {
                    continue;
                }
                out.push(Msk40Message {
                    message,
                    hash,
                    report,
                    freq_hz: carrier,
                    start_sample: ((phase + start * SYMBOL_SAMPLES) as f64 * sample_rate / FS)
                        as usize,
                    sync_errors,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ft8::encode_standard;

    fn standard_bits(text: &[u8]) -> [u8; 77] {
        let mut bits = [0u8; 77];
        for i in 0..77 {
            bits[i] = (text[i / 8] >> (7 - i % 8)) & 1;
        }
        bits
    }

    #[test]
    fn crc13_matches_boost_reference() {
        let mut d = [0u8; 12];
        d[0] = 0x80;
        assert_eq!(crc13_bytes(&d), 0x12d6);
        let mut msg = [0u8; 12];
        msg[0] = 0xAA;
        msg[1] = 0x55;
        msg[9] = 0x10;
        assert_eq!(crc13_bytes(&msg), 0x0ae0);
    }

    #[test]
    fn ldpc_codeword_parity_and_crc() {
        let rows = generator_rows();
        let payload = encode_standard("KA1ABC", "WB9XYZ", "EN37");
        let msg = standard_bits(&payload);
        let cw = encode_codeword(&msg, &rows);
        assert!(syndrome_ok(&cw, &rows));
        assert!(crc13_ok(&cw));
    }

    fn synth_ping(payload: &[u8; 10], lead: usize, carrier: f32, fs: f64) -> Vec<f32> {
        let rows = generator_rows();
        let msg = standard_bits(payload);
        let cw = encode_codeword(&msg, &rows);
        let mut bitseq = [0i8; 144];
        bitseq[..8].copy_from_slice(&SYNC_BITS);
        for i in 0..48 {
            bitseq[8 + i] = if cw[i] != 0 { 1 } else { -1 };
        }
        bitseq[56..64].copy_from_slice(&SYNC_BITS);
        for i in 0..80 {
            bitseq[64 + i] = if cw[48 + i] != 0 { 1 } else { -1 };
        }
        let mut tones = [0u8; 144];
        for j in 0..144 {
            let prod = bitseq[j] * bitseq[(j + 1) % 144];
            tones[j] = if j % 2 == 0 {
                (prod == -1) as u8
            } else {
                (prod == 1) as u8
            };
        }
        let sym = (fs / 2000.0).round() as usize;
        let mut audio = vec![0.0f32; lead + 144 * sym + 128];
        let mut phase = 0.0f64;
        for k in 0..144 {
            let freq = carrier + if tones[k] == 0 { -500.0 } else { 500.0 };
            let w = 2.0 * std::f64::consts::PI * freq as f64 / fs;
            for s in 0..sym {
                phase += w;
                audio[lead + k * sym + s] = (0.5 * phase.cos()) as f32;
            }
        }
        audio
    }

    #[test]
    fn decodes_synthetic_msk144_ping() {
        let payload = encode_standard("KA1ABC", "WB9XYZ", "EN37");
        let audio = synth_ping(&payload, 37, 1500.0, FS);
        let msgs = decode_msk144(&audio, 12_000.0);
        assert!(
            msgs.iter().any(|m| m.message == "KA1ABC WB9XYZ EN37"),
            "{msgs:?}"
        );
        let m = msgs
            .iter()
            .find(|m| m.message == "KA1ABC WB9XYZ EN37")
            .unwrap();
        assert!((m.freq_hz - 1500.0).abs() < 40.0, "{}", m.freq_hz);
        assert!(
            (m.start_sample as i64 - 37).abs() <= 1,
            "{}",
            m.start_sample
        );
    }

    #[test]
    fn decodes_synthetic_msk144_at_48k() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let audio = synth_ping(&payload, 137, 1200.0, 48_000.0);
        let msgs = decode_msk144(&audio, 48_000.0);
        assert!(
            msgs.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "{msgs:?}"
        );
    }

    #[test]
    fn decodes_synthetic_msk40_shorthand() {
        let ig = (0xABCu16 << 4) | 7;
        let tones = encode_msk40_ig(ig);
        let fs = 12_000.0;
        let lead = 53usize;
        let carrier = 1400.0f32;
        let mut audio = vec![0.0f32; lead + 40 * SYMBOL_SAMPLES + 64];
        let mut phase = 0.0f64;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = carrier + if tone == 0 { -500.0 } else { 500.0 };
            let w = 2.0 * std::f64::consts::PI * freq as f64 / FS;
            for j in 0..SYMBOL_SAMPLES {
                phase += w;
                audio[lead + k * SYMBOL_SAMPLES + j] = (0.5 * phase.cos()) as f32;
            }
        }
        let msgs = decode_msk40(&audio, fs);
        assert!(msgs.iter().any(|m| m.message == "<2748> R-03"), "{msgs:?}");
    }

    #[test]
    fn msk40_hash_is_stable_and_distinct() {
        let a = msk40_hash_pair("K1ABC", "W9XYZ");
        let b = msk40_hash_pair("K1ABC", "W9XYZ");
        let c = msk40_hash_pair("W9XYZ", "K1ABC");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a < 4096 && c < 4096);
        assert_eq!(msk40_report(7), "R-03");
    }

    #[test]
    fn coherent_decoder_recovers_frame_at_known_start() {
        use crate::ft8::encode_standard;
        let payload = encode_standard("K1ABC", "WB9XYZ", "EN37");
        let audio = synth_ping(&payload, 37, 1500.0, FS);
        let rows = generator_rows();
        let res = decode_frame_coherent(&audio, 37, 1500.0, &rows);
        assert!(res.is_some(), "coherent decode failed");
        assert_eq!(res.unwrap().0, "K1ABC WB9XYZ EN37");
    }

    #[test]
    fn coherent_search_tolerates_carrier_and_timing_offset() {
        use crate::ft8::encode_standard;
        let payload = encode_standard("K1ABC", "WB9XYZ", "EN37");
        let audio = synth_ping(&payload, 37, 1500.0, FS);
        let rows = generator_rows();
        let res = decode_frame_coherent_search(&audio, 40, 1507.0, &rows);
        assert!(res.is_some(), "offset coherent decode failed");
        assert_eq!(res.unwrap().0, "K1ABC WB9XYZ EN37");
    }
}
