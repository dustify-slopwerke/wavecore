//! LoRa CSS (chirp spread spectrum) physical-layer decoder and modulator.
//!
//! Supports explicit-header LoRa frames with spreading factors 7–12 and
//! coding rates 4/5–4/8.  The receiver detects the repeated upchirp preamble,
//! estimates carrier frequency offset, dechirps header/payload symbols with an
//! FFT, and reverses Gray mapping, diagonal interleaving, Hamming FEC,
//! whitening and (optional) CRC-16.

use crate::ft8::fft;

const WHITENING: [u8; 255] = [
    0xff, 0xfe, 0xfc, 0xf8, 0xf0, 0xe1, 0xc2, 0x85, 0x0b, 0x17, 0x2f, 0x5e, 0xbc, 0x78, 0xf1, 0xe3,
    0xc6, 0x8d, 0x1a, 0x34, 0x68, 0xd0, 0xa0, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x11, 0x23, 0x47,
    0x8e, 0x1c, 0x38, 0x71, 0xe2, 0xc4, 0x89, 0x12, 0x25, 0x4b, 0x97, 0x2e, 0x5c, 0xb8, 0x70, 0xe0,
    0xc0, 0x81, 0x03, 0x06, 0x0c, 0x19, 0x32, 0x64, 0xc9, 0x92, 0x24, 0x49, 0x93, 0x26, 0x4d, 0x9b,
    0x37, 0x6e, 0xdc, 0xb9, 0x72, 0xe4, 0xc8, 0x90, 0x20, 0x41, 0x82, 0x05, 0x0a, 0x15, 0x2b, 0x56,
    0xad, 0x5b, 0xb6, 0x6d, 0xda, 0xb5, 0x6b, 0xd6, 0xac, 0x59, 0xb2, 0x65, 0xcb, 0x96, 0x2c, 0x58,
    0xb0, 0x61, 0xc3, 0x87, 0x0f, 0x1f, 0x3e, 0x7d, 0xfb, 0xf6, 0xed, 0xdb, 0xb7, 0x6f, 0xde, 0xbd,
    0x7a, 0xf5, 0xeb, 0xd7, 0xae, 0x5d, 0xba, 0x74, 0xe8, 0xd1, 0xa2, 0x44, 0x88, 0x10, 0x21, 0x43,
    0x86, 0x0d, 0x1b, 0x36, 0x6c, 0xd8, 0xb1, 0x63, 0xc7, 0x8f, 0x1e, 0x3c, 0x79, 0xf3, 0xe7, 0xce,
    0x9c, 0x39, 0x73, 0xe6, 0xcc, 0x98, 0x31, 0x62, 0xc5, 0x8b, 0x16, 0x2d, 0x5a, 0xb4, 0x69, 0xd2,
    0xa4, 0x48, 0x91, 0x22, 0x45, 0x8a, 0x14, 0x29, 0x52, 0xa5, 0x4a, 0x95, 0x2a, 0x54, 0xa9, 0x53,
    0xa7, 0x4e, 0x9d, 0x3b, 0x77, 0xee, 0xdd, 0xbb, 0x76, 0xec, 0xd9, 0xb3, 0x67, 0xcf, 0x9e, 0x3d,
    0x7b, 0xf7, 0xef, 0xdf, 0xbf, 0x7e, 0xfd, 0xfa, 0xf4, 0xe9, 0xd3, 0xa6, 0x4c, 0x99, 0x33, 0x66,
    0xcd, 0x9a, 0x35, 0x6a, 0xd4, 0xa8, 0x51, 0xa3, 0x46, 0x8c, 0x18, 0x30, 0x60, 0xc1, 0x83, 0x07,
    0x0e, 0x1d, 0x3a, 0x75, 0xea, 0xd5, 0xaa, 0x55, 0xab, 0x57, 0xaf, 0x5f, 0xbe, 0x7c, 0xf9, 0xf2,
    0xe5, 0xca, 0x94, 0x28, 0x50, 0xa1, 0x42, 0x84, 0x09, 0x13, 0x27, 0x4f, 0x9f, 0x3f, 0x7f,
];

#[derive(Clone, Debug)]
pub struct LoraConfig {
    /// Channel bandwidth in Hz (e.g. 125_000, 250_000, 500_000).
    pub bandwidth_hz: f64,
    /// Spreading factor 7..=12.
    pub sf: u8,
    /// LoRa sync word (default 0x12 private; 0x34 public LoRaWAN). TX only:
    /// the receiver accepts any sync word.
    pub sync_word: u8,
    /// Number of preamble upchirps (default 8).
    pub preamble_len: usize,
    /// Payload coding rate field: 1=4/5, 2=4/6, 3=4/7, 4=4/8 (TX only).
    pub coding_rate: u8,
    /// Append/validate a 2-byte payload CRC.
    pub has_crc: bool,
    /// Omit the explicit PHY header; `implicit_payload_len` provides length.
    pub implicit_header: bool,
    /// Payload length used by the decoder in implicit-header mode.
    pub implicit_payload_len: usize,
    /// Low-data-rate optimisation: all symbols carry SF-2 bits plus parity.
    pub ldro: bool,
    /// Include frames whose payload CRC failed.  When false (default), a
    /// frame with a present-but-invalid CRC is dropped.
    pub include_invalid: bool,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            bandwidth_hz: 125_000.0,
            sf: 7,
            sync_word: 0x12,
            preamble_len: 8,
            coding_rate: 1,
            has_crc: true,
            implicit_header: false,
            implicit_payload_len: 0,
            ldro: false,
            include_invalid: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraFrame {
    pub time_s: f64,
    pub cfo_hz: f64,
    pub payload: Vec<u8>,
    pub coding_rate: u8,
    pub crc_present: bool,
    pub crc_valid: bool,
    pub sf: u8,
    pub bandwidth_hz: f64,
    pub implicit_header: bool,
    pub ldro: bool,
    /// Estimated symbol clock offset relative to the nominal sample rate,
    /// in parts per million (positive = received symbols are longer than nominal).
    pub clock_ppm: f64,
}

fn build_upchirp(id: usize, n_bins: usize, os: f64, out: &mut [(f32, f32)]) {
    let n_f = n_bins as f64;
    let fold = (n_f - id as f64) * os;
    let two_pi = 2.0 * std::f64::consts::PI;
    for (n, slot) in out.iter_mut().enumerate() {
        let x = n as f64;
        let base = x * x / (2.0 * n_f * os * os);
        let lin = if x < fold {
            (id as f64 / n_f - 0.5) * x / os
        } else {
            (id as f64 / n_f - 1.5) * x / os
        };
        let ph = two_pi * (base + lin);
        *slot = (ph.cos() as f32, ph.sin() as f32);
    }
}

fn build_downchirp(n_bins: usize, os: f64, out: &mut [(f32, f32)]) {
    build_upchirp(0, n_bins, os, out);
    for slot in out.iter_mut() {
        slot.1 = -slot.1;
    }
}

fn inv_gray(mut x: u32) -> u32 {
    let mut out = x;
    x >>= 1;
    while x != 0 {
        out ^= x;
        x >>= 1;
    }
    out
}

fn gray(x: u32) -> u32 {
    x ^ (x >> 1)
}

/// Hamming encode one nibble.  `cr` is 1..=4 (rates 4/5..4/8).
fn hamming_encode(nibble: u8, cr: u8) -> u8 {
    let b0 = nibble & 1;
    let b1 = (nibble >> 1) & 1;
    let b2 = (nibble >> 2) & 1;
    let b3 = (nibble >> 3) & 1;
    if cr == 1 {
        let p = b0 ^ b1 ^ b2 ^ b3;
        (b0 << 4) | (b1 << 3) | (b2 << 2) | (b3 << 1) | p
    } else {
        let p0 = b0 ^ b1 ^ b2;
        let p1 = b1 ^ b2 ^ b3;
        let p2 = b0 ^ b1 ^ b3;
        let p3 = b0 ^ b2 ^ b3;
        let word =
            (b0 << 7) | (b1 << 6) | (b2 << 5) | (b3 << 4) | (p0 << 3) | (p1 << 2) | (p2 << 1) | p3;
        word >> (4 - cr)
    }
}

#[cfg(test)]
fn hamming_decode(word: u8, cr: u8) -> u8 {
    let mut best = 0u8;
    let mut best_dist = u8::MAX;
    for n in 0..16u8 {
        let cw = hamming_encode(n, cr);
        let d = (cw ^ word).count_ones() as u8;
        if d < best_dist {
            best_dist = d;
            best = n;
        }
    }
    best
}

fn crc16_xmodem(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        let mut b = byte;
        for _ in 0..8 {
            let mix = ((crc & 0x8000) != 0) ^ ((b & 0x80) != 0);
            crc <<= 1;
            if mix {
                crc ^= 0x1021;
            }
            b <<= 1;
        }
    }
    crc
}

/// Build the nibble stream (header + payload [+ CRC]) and symbol ids.
fn encode_symbols(payload: &[u8], config: &LoraConfig) -> Option<Vec<usize>> {
    let sf = config.sf;
    if !(7..=12).contains(&sf) || payload.is_empty() || payload.len() > 255 {
        return None;
    }
    let cr = config.coding_rate;
    if !(1..=4).contains(&cr) {
        return None;
    }
    if config.implicit_header
        && config.implicit_payload_len != 0
        && config.implicit_payload_len != payload.len()
    {
        return None;
    }
    let sf = sf as usize;
    let n_bins = 1usize << sf;
    let crc_present = config.has_crc;
    let mut data = payload.to_vec();
    if crc_present {
        let crc = crc16_xmodem(payload);
        data.push((crc & 0xFF) as u8);
        data.push((crc >> 8) as u8);
    }
    let mut nibbles: Vec<u8> = Vec::with_capacity(5 + data.len() * 2);
    if !config.implicit_header {
        let len = payload.len() as u8;
        let h0 = len >> 4;
        let h1 = len & 0x0F;
        let h2 = (cr << 1) | u8::from(crc_present);
        let bit = |x: u8, i: u8| (x >> i) & 1;
        let c4 = bit(h0, 3) ^ bit(h0, 2) ^ bit(h0, 1) ^ bit(h0, 0);
        let c3 = bit(h0, 3) ^ bit(h1, 3) ^ bit(h1, 2) ^ bit(h1, 1) ^ bit(h2, 0);
        let c2 = bit(h0, 2) ^ bit(h1, 3) ^ bit(h1, 0) ^ bit(h2, 3) ^ bit(h2, 1);
        let c1 = bit(h0, 1) ^ bit(h1, 2) ^ bit(h1, 0) ^ bit(h2, 2) ^ bit(h2, 1) ^ bit(h2, 0);
        let c0 = bit(h0, 0) ^ bit(h1, 1) ^ bit(h2, 3) ^ bit(h2, 2) ^ bit(h2, 1) ^ bit(h2, 0);
        let h3 = c4;
        let h4 = (c3 << 3) | (c2 << 2) | (c1 << 1) | c0;
        nibbles.extend_from_slice(&[h0, h1, h2, h3, h4]);
    }
    // Whitening covers the payload and the appended CRC bytes.
    for (i, &byte) in data.iter().enumerate() {
        let b = byte ^ WHITENING[i % WHITENING.len()];
        nibbles.push(b & 0x0F);
        nibbles.push((b >> 4) & 0x0F);
    }
    let mut symbols: Vec<usize> = Vec::new();
    // First block (PHY header or first payload nibbles in implicit mode): always
    // 8 reduced-rate symbols carrying SF-2 bits plus parity.
    let hdr_n = sf - 2;
    let mut cw_hdr = [0u8; 12];
    for r in 0..hdr_n {
        let nib = nibbles.get(r).copied().unwrap_or(0);
        cw_hdr[r] = hamming_encode(nib, 4);
    }
    for i in 0..8usize {
        let mut d = 0u32;
        let mut parity = 0u32;
        for j in 0..hdr_n {
            let row = (i as isize - j as isize - 1).rem_euclid(hdr_n as isize) as usize;
            let bitval = (u32::from(cw_hdr[row]) >> (7 - i)) & 1;
            d = (d << 1) | bitval;
            parity ^= bitval;
        }
        let y = (d << 2) | (parity << 1);
        let id = ((inv_gray(y) + 1) & (n_bins as u32 - 1)) as usize;
        symbols.push(id);
    }
    // Payload blocks (sf_app bits per symbol, reduced by 2 in LDRO mode).
    let sf_app = if config.ldro { sf - 2 } else { sf };
    let cw_len = 4 + cr as usize;
    let mut offset = hdr_n;
    while offset < nibbles.len() {
        let mut cw = [0u8; 12];
        for r in 0..sf_app {
            let nib = nibbles.get(offset + r).copied().unwrap_or(0);
            cw[r] = hamming_encode(nib, cr);
        }
        for i in 0..cw_len {
            let mut d = 0u32;
            for j in 0..sf_app {
                let row = (i as isize - j as isize - 1).rem_euclid(sf_app as isize) as usize;
                let bitval = (u32::from(cw[row]) >> (cw_len - 1 - i)) & 1;
                d = (d << 1) | bitval;
            }
            let id = if config.ldro {
                let parity = d.count_ones() & 1;
                let y = (d << 2) | (parity << 1);
                ((inv_gray(y) + 1) & (n_bins as u32 - 1)) as usize
            } else {
                ((inv_gray(d) + 1) & (n_bins as u32 - 1)) as usize
            };
            symbols.push(id);
        }
        offset += sf_app;
    }
    Some(symbols)
}

/// Modulate a LoRa frame into complex baseband IQ samples.
pub fn encode_lora(payload: &[u8], sample_rate: f64, config: &LoraConfig) -> Vec<(f32, f32)> {
    if sample_rate <= 0.0 || config.bandwidth_hz <= 0.0 {
        return Vec::new();
    }
    let symbols = match encode_symbols(payload, config) {
        Some(s) => s,
        None => return Vec::new(),
    };
    let sf = config.sf as usize;
    let n_bins = 1usize << sf;
    let os = sample_rate / config.bandwidth_hz;
    let s = (n_bins as f64 * os).round() as usize;
    if s == 0 {
        return Vec::new();
    }
    let scale = 0.5f32;
    let mut out = Vec::new();
    let mut up0 = vec![(0.0f32, 0.0f32); s];
    build_upchirp(0, n_bins, os, &mut up0);
    let mut down = up0.clone();
    for x in down.iter_mut() {
        x.1 = -x.1;
    }
    let push_chirp = |out: &mut Vec<(f32, f32)>, id: usize| {
        let mut c = vec![(0.0f32, 0.0f32); s];
        build_upchirp(id, n_bins, os, &mut c);
        for (re, im) in c {
            out.push((re * scale, im * scale));
        }
    };
    for _ in 0..config.preamble_len.max(4) {
        for &(re, im) in &up0 {
            out.push((re * scale, im * scale));
        }
    }
    let sync0 = (((config.sync_word >> 4) & 0x0F) as usize) << 3;
    let sync1 = ((config.sync_word & 0x0F) as usize) << 3;
    push_chirp(&mut out, sync0 % n_bins);
    push_chirp(&mut out, sync1 % n_bins);
    for _ in 0..2 {
        for &(re, im) in &down {
            out.push((re * scale, im * scale));
        }
    }
    let quarter = (s / 4).max(1);
    for &(re, im) in &down[..quarter] {
        out.push((re * scale, im * scale));
    }
    for id in symbols {
        push_chirp(&mut out, id);
    }
    out
}

/// Dechirp one symbol window (decimating the oversampled input to one sample
/// per chirp bin) and return the N-point FFT power spectrum.
fn dechirp_power(
    iq: &[(f32, f32)],
    start: usize,
    down: &[(f32, f32)],
    n_bins: usize,
    s: usize,
) -> Option<Vec<f32>> {
    let step = s as f64 / n_bins as f64;
    let last = (n_bins as f64 * step).ceil() as usize;
    if start + last > iq.len() {
        return None;
    }
    let mut re = vec![0.0f32; n_bins];
    let mut im = vec![0.0f32; n_bins];
    for m in 0..n_bins {
        let idx = start + (m as f64 * step).round() as usize;
        let (xr, xi) = iq[idx];
        let (dr, di) = down[m];
        re[m] = xr * dr - xi * di;
        im[m] = xr * di + xi * dr;
    }
    fft(&mut re, &mut im);
    Some(
        re.iter()
            .zip(im.iter())
            .map(|(a, b)| a * a + b * b)
            .collect(),
    )
}

/// Soft bit LLRs (MSB-first) for one dechirped symbol from its FFT power
/// spectrum.  `factor` is 4 for reduced-rate (header/LDRO) symbols and 1 for
/// normal payload symbols.  Each LLR is normalised to the symbol peak power.
fn symbol_soft_bits(power: &[f32], n_bins: usize, factor: u32, sf_app: usize) -> Vec<f32> {
    let mask = (1u32 << sf_app) - 1;
    let mut max1 = vec![f32::NEG_INFINITY; sf_app];
    let mut max0 = vec![f32::NEG_INFINITY; sf_app];
    let mut peak = 0.0f32;
    for (n, &p) in power.iter().enumerate() {
        if p > peak {
            peak = p;
        }
        let raw = (n + n_bins - 1) % n_bins;
        let word = if factor == 4 {
            gray((raw >> 2) as u32) & mask
        } else {
            gray(raw as u32) & mask
        };
        for b in 0..sf_app {
            let bitpos = sf_app - 1 - b;
            if (word >> bitpos) & 1 != 0 {
                if p > max1[b] {
                    max1[b] = p;
                }
            } else if p > max0[b] {
                max0[b] = p;
            }
        }
    }
    let scale = if peak > 1e-20 { 1.0 / peak } else { 1.0 };
    let mut llrs = vec![0.0f32; sf_app];
    for b in 0..sf_app {
        let p1 = if max1[b].is_finite() { max1[b] } else { 0.0 };
        let p0 = if max0[b].is_finite() { max0[b] } else { 0.0 };
        llrs[b] = (p1 - p0) * scale;
    }
    llrs
}

/// Soft-decision Hamming decode one nibble from MSB-first bit LLRs.
fn hamming_decode_soft(llrs: &[f32], cr: u8) -> u8 {
    let cw_len = 4 + cr as usize;
    let mut best = 0u8;
    let mut best_score = f32::NEG_INFINITY;
    for n in 0..16u8 {
        let cw = hamming_encode(n, cr);
        let mut score = 0.0f32;
        for b in 0..cw_len.min(llrs.len()) {
            let bit = (cw >> (cw_len - 1 - b)) & 1 != 0;
            score += if bit { llrs[b] } else { -llrs[b] };
        }
        if score > best_score {
            best_score = score;
            best = n;
        }
    }
    best
}

/// Inverse diagonal interleaver for soft (LLR) symbol words.
fn deinterleave_soft(symbols: &[Vec<f32>], cw_len: usize, sf_app: usize) -> Vec<Vec<f32>> {
    let mut bits = vec![vec![0.0f32; cw_len]; sf_app];
    for (i, sym) in symbols.iter().enumerate() {
        for j in 0..sf_app {
            let bit = sym.get(j).copied().unwrap_or(0.0);
            let row = (i as isize - j as isize - 1).rem_euclid(sf_app as isize) as usize;
            if i < cw_len {
                bits[row][i] = bit;
            }
        }
    }
    bits
}

struct PreambleHit {
    start: usize,
    coherence: f32,
    cfo_hz: f64,
}

fn find_preamble(
    samples: &[(f32, f32)],
    s: usize,
    n_bins: usize,
    preamble_len: usize,
    sample_rate: f64,
) -> Option<PreambleHit> {
    let p = preamble_len.max(4);
    let w = (p - 1) * s;
    let m = samples.len();
    if m < w + s + 1 {
        return None;
    }
    let rlen = m - s;
    let mut r_re = vec![0.0f64; rlen + 1];
    let mut r_im = vec![0.0f64; rlen + 1];
    let mut e = vec![0.0f64; m + 1];
    for i in 0..m {
        let (x, y) = samples[i];
        e[i + 1] = e[i] + (x as f64) * (x as f64) + (y as f64) * (y as f64);
    }
    for i in 0..rlen {
        let (ar, ai) = samples[i];
        let (br, bi) = samples[i + s];
        r_re[i + 1] = r_re[i] + (ar as f64) * (br as f64) + (ai as f64) * (bi as f64);
        r_im[i + 1] = r_im[i] + (ai as f64) * (br as f64) - (ar as f64) * (bi as f64);
    }
    let max_start = m - s - w;
    let mut best_idx = 0usize;
    let mut best_coh = 0.0f64;
    for n in 0..=max_start {
        let sr = r_re[n + w] - r_re[n];
        let si = r_im[n + w] - r_im[n];
        let e1 = e[n + w] - e[n];
        let e2 = e[n + s + w] - e[n + s];
        let denom = (e1 * e2).sqrt();
        if denom <= 1e-9 {
            continue;
        }
        let coh = (sr * sr + si * si).sqrt() / denom;
        if coh > best_coh {
            best_coh = coh;
            best_idx = n;
        }
    }
    if best_coh < 0.5 {
        return None;
    }
    let t0 = best_idx;
    let mut down = vec![(0.0f32, 0.0f32); n_bins];
    build_downchirp(n_bins, 1.0, &mut down);
    // Coarse integer-bin CFO from the first dechirped preamble symbol.
    let power = dechirp_power(samples, t0, &down, n_bins, s)?;
    let mut peak_bin = 0usize;
    let mut peak = f32::NEG_INFINITY;
    for (i, &v) in power.iter().enumerate() {
        if v > peak {
            peak = v;
            peak_bin = i;
        }
    }
    let n = n_bins as isize;
    let signed_bin = if (peak_bin as isize) > n / 2 {
        peak_bin as isize - n
    } else {
        peak_bin as isize
    };
    let bin_hz = sample_rate / s as f64;
    let k = signed_bin as f64;
    // Fractional part of one bin spacing from the period-to-period product.
    let mut pr = 0.0f64;
    let mut pi = 0.0f64;
    for n in t0..t0 + w {
        let (ar, ai) = samples[n];
        let (br, bi) = samples[n + s];
        pr += (ar as f64) * (br as f64) + (ai as f64) * (bi as f64);
        pi += (ai as f64) * (br as f64) - (ar as f64) * (bi as f64);
    }
    // x[n] * conj(x[n+S]) carries exp(-j 2*pi*cfo*S/fs).
    let frac = -pi.atan2(pr) / (2.0 * std::f64::consts::PI);
    let cfo_hz = (k + frac) * bin_hz;
    Some(PreambleHit {
        start: t0,
        coherence: best_coh as f32,
        cfo_hz,
    })
}

/// Normalized complex coherence between the preamble and itself at a
/// fractional sample lag.  The repeated up-chirps have a coherence peak at
/// exactly one symbol period; evaluating at fractional lags lets us resolve
/// the symbol period far below one sample.
fn preamble_lag_coherence(
    samples: &[(f32, f32)],
    t0: usize,
    lag: f64,
    window: usize,
    stride: usize,
) -> f64 {
    if lag <= 0.0 {
        return 0.0;
    }
    let base = lag.floor() as usize;
    let frac = (lag - base as f64) as f32;
    let mut num_re = 0.0f64;
    let mut num_im = 0.0f64;
    let mut ea = 0.0f64;
    let mut eb = 0.0f64;
    let mut n = 0usize;
    while n < window {
        let idx = t0 + n;
        let j = idx + base;
        if j + 1 >= samples.len() {
            break;
        }
        let (ar, ai) = samples[idx];
        let mut br = 0.0f64;
        let mut bi = 0.0f64;
        let t = frac as f64;
        let mut wsum = 0.0f64;
        for k in -3..=4isize {
            let p = j as isize + k;
            if p < 0 || p as usize >= samples.len() {
                continue;
            }
            let x = t - k as f64;
            let w = if x.abs() < 1e-9 {
                1.0
            } else {
                let pp = std::f64::consts::PI * x;
                let s1 = pp.sin() / pp;
                let q = pp / 4.0;
                s1 * (q.sin() / q)
            };
            let (sr, si) = samples[p as usize];
            br += sr as f64 * w;
            bi += si as f64 * w;
            wsum += w;
        }
        if wsum.abs() > 1e-9 {
            br /= wsum;
            bi /= wsum;
        } else {
            br = samples[j].0 as f64;
            bi = samples[j].1 as f64;
        }
        let br = br as f32;
        let bi = bi as f32;
        // a * conj(b)
        num_re += ar as f64 * br as f64 + ai as f64 * bi as f64;
        num_im += ai as f64 * br as f64 - ar as f64 * bi as f64;
        ea += ar as f64 * ar as f64 + ai as f64 * ai as f64;
        eb += br as f64 * br as f64 + bi as f64 * bi as f64;
        n += stride;
    }
    let denom = (ea * eb).sqrt();
    if denom <= 1e-12 {
        return 0.0;
    }
    (num_re * num_re + num_im * num_im).sqrt() / denom
}

/// Estimate the received preamble symbol period (in samples) by searching
/// fractional lags around the nominal period `s`.  Returns the nominal `s`
/// when the preamble is too short or no clear peak is found.
fn estimate_symbol_period(
    samples: &[(f32, f32)],
    t0: usize,
    s: usize,
    n_bins: usize,
    preamble_len: usize,
) -> f64 {
    let p = preamble_len.max(4);
    let w = (p - 1) * s;
    if w == 0 || t0 + w + s + 2 >= samples.len() {
        return s as f64;
    }
    // Keep the evaluation cost bounded while retaining plenty of samples for
    // good noise immunity.  The chirp coherence lobe is about one
    // oversampling interval (s / n_bins) wide; sample it at eight points.
    let stride = (w / 2048).max(1);
    let max_ppm = 5000.0f64;
    let span = s as f64 * max_ppm * 1e-6;
    let lobe = (s as f64 / n_bins as f64).max(0.25);
    let step = (lobe / 8.0).max(1e-3);
    let mut best_lag = s as f64;
    let mut best_coh = preamble_lag_coherence(samples, t0, best_lag, w, stride);
    let mut lag = (s as f64 - span).max(1.0);
    let upper = s as f64 + span;
    while lag <= upper + 1e-9 {
        let coh = preamble_lag_coherence(samples, t0, lag, w, stride);
        if coh > best_coh {
            best_coh = coh;
            best_lag = lag;
        }
        lag += step;
    }
    if best_coh < 0.3 {
        return s as f64;
    }
    // Refine with a least-squares quadratic fit over the smooth coherence
    // lobe.  Picking a single noisy maximum (or golden-section search on
    // individual noisy samples) biases the period by a small fraction of a
    // sample, which accumulates into symbol misalignment over long frames;
    // fitting many points averages that noise away.
    let half = (lobe * 0.5).max(0.25);
    let dense_step = (lobe / 16.0).max(1e-3);
    let n_half = ((half / dense_step).round() as isize).max(2);
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut s4 = 0.0f64;
    let mut sy = 0.0f64;
    let mut sy1 = 0.0f64;
    let mut sy2 = 0.0f64;
    let mut count = 0usize;
    for k in -n_half..=n_half {
        let x = k as f64 * dense_step;
        let lag = best_lag + x;
        if lag <= 0.0 {
            continue;
        }
        let y = preamble_lag_coherence(samples, t0, lag, w, stride);
        let x2 = x * x;
        s0 += 1.0;
        s1 += x;
        s2 += x2;
        s3 += x2 * x;
        s4 += x2 * x2;
        sy += y;
        sy1 += x * y;
        sy2 += x2 * y;
        count += 1;
    }
    if count < 5 {
        return best_lag;
    }
    // Solve the 3x3 normal equations for y = a + b*x + c*x^2.
    let m = [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]];
    let rhs = [sy, sy1, sy2];
    let det3 = |a: [[f64; 3]; 3]| -> f64 {
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    let det = det3(m);
    if det.abs() < 1e-12 {
        return best_lag;
    }
    let mut mb = m;
    let mut mc = m;
    for r in 0..3 {
        mb[r][1] = rhs[r];
        mc[r][2] = rhs[r];
    }
    let b = det3(mb) / det;
    let c = det3(mc) / det;
    if c >= -1e-9 {
        return best_lag;
    }
    let vertex = -b / (2.0 * c);
    if vertex.abs() <= half * 1.5 {
        (best_lag + vertex).max(s as f64 * 0.9)
    } else {
        best_lag
    }
}

fn interp_cubic(samples: &[(f32, f32)], pos: f64) -> (f32, f32) {
    if pos < 0.0 {
        return (0.0, 0.0);
    }
    let idx = pos.floor() as usize;
    let frac = (pos - idx as f64) as f32;
    if idx >= samples.len() {
        return (0.0, 0.0);
    }
    if frac <= 0.0 {
        return samples[idx];
    }
    let get = |j: isize| -> (f32, f32) {
        if j < 0 || j as usize >= samples.len() {
            (0.0, 0.0)
        } else {
            samples[j as usize]
        }
    };
    let p0 = get(idx as isize - 1);
    let p1 = samples[idx];
    let p2 = get(idx as isize + 1);
    let p3 = get(idx as isize + 2);
    let t = frac;
    let t2 = t * t;
    let t3 = t2 * t;
    let i0 = -0.5 * t3 + t2 - 0.5 * t;
    let i1 = 1.5 * t3 - 2.5 * t2 + 1.0;
    let i2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
    let i3 = 0.5 * t3 - 0.5 * t2;
    (
        p0.0 * i0 + p1.0 * i1 + p2.0 * i2 + p3.0 * i3,
        p0.1 * i0 + p1.1 * i1 + p2.1 * i2 + p3.1 * i3,
    )
}

/// Coherence between a candidate preamble window starting at integer sample
/// `start` and the section one period later.  Windows that begin before the
/// preamble (leading noise/silence) or that straddle the onset lose coherence
/// linearly with the overlap, which we use to locate the true preamble start.
fn start_coherence(samples: &[(f32, f32)], start: isize, period: f64, window: usize) -> f64 {
    let mut num_re = 0.0f64;
    let mut num_im = 0.0f64;
    let mut ea = 0.0f64;
    let mut eb = 0.0f64;
    for i in 0..window {
        let a = if start + i as isize >= 0 && (start + i as isize) < samples.len() as isize {
            samples[(start + i as isize) as usize]
        } else {
            (0.0, 0.0)
        };
        let b = interp_cubic(samples, start as f64 + i as f64 + period);
        num_re += a.0 as f64 * b.0 as f64 + a.1 as f64 * b.1 as f64;
        num_im += a.1 as f64 * b.0 as f64 - a.0 as f64 * b.1 as f64;
        ea += a.0 as f64 * a.0 as f64 + a.1 as f64 * a.1 as f64;
        eb += b.0 as f64 * b.0 as f64 + b.1 as f64 * b.1 as f64;
    }
    let denom = (ea * eb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (num_re * num_re + num_im * num_im).sqrt() / denom
    }
}

/// Refine the preamble start backwards from find_preamble's hit using the
/// periodic preamble as a reference.  find_preamble's fixed lag can place the
/// hit several samples inside a clock-drifting preamble; aligning it cuts the
/// inter-symbol interference on the payload.
fn refine_preamble_start(
    samples: &[(f32, f32)],
    hit_start: usize,
    period: f64,
    s: usize,
    preamble_len: usize,
) -> usize {
    if hit_start == 0 {
        return 0;
    }
    let p = preamble_len.max(4);
    let lobe = (s as f64 / 32.0).max(2.0);
    let window = 64usize.max((lobe * 4.0) as usize).min((s / 4).max(16));
    let max_back = hit_start
        .min(((p as f64 * (period - s as f64).abs() + 128.0).ceil() as usize).max(window + 32));
    if hit_start + window + period as usize >= samples.len() {
        return hit_start;
    }
    let lo = hit_start - max_back;
    // Ensure the second (delayed) window fits inside available samples.
    let safe_hi = hit_start.min(
        samples
            .len()
            .saturating_sub(window + (period.ceil() as usize) + 1),
    );
    if safe_hi < lo {
        return hit_start;
    }
    let ref_coh = start_coherence(samples, safe_hi as isize, period, window);
    if ref_coh < 0.2 {
        return hit_start;
    }
    let mut max_coh = ref_coh;
    let mut stop: Option<(usize, f64)> = None;
    for n in (lo..=safe_hi).rev() {
        let c = start_coherence(samples, n as isize, period, window);
        if c > max_coh {
            max_coh = c;
        }
        if c < max_coh * 0.9 {
            stop = Some((n, c));
            break;
        }
    }
    match stop {
        Some((n, c)) => {
            // Coherence over a partially overlapping window is
            // Cmax * sqrt((L - d) / L), so invert the square root.
            let r = (c / max_coh.max(1e-9)).clamp(0.0, 1.0);
            let frac = (1.0 - r * r).clamp(0.0, 1.0);
            let est = n as f64 + window as f64 * frac;
            est.round().clamp(0.0, safe_hi as f64) as usize
        }
        None => lo,
    }
}

/// Polyphase Lanczos-4 interpolation weight table (8 taps per fractional
/// phase), normalised to unity DC gain.  Replaces 8 sin calls per resampled
/// sample in the LoRa payload resampler.
fn lanczos_table() -> &'static [[f32; 8]] {
    const PHASES: usize = 4096;
    static TABLE: std::sync::OnceLock<Vec<[f32; 8]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![[0.0f32; 8]; PHASES];
        for (p, row) in table.iter_mut().enumerate() {
            let t = p as f64 / PHASES as f64;
            let mut weights = [0.0f64; 8];
            let mut sum = 0.0f64;
            for (idx, k) in (-3..=4isize).enumerate() {
                let x = t - k as f64;
                let w = if x.abs() < 1e-9 {
                    1.0
                } else {
                    let pi = std::f64::consts::PI * x;
                    let sinc = pi.sin() / pi;
                    let q = pi / 4.0;
                    sinc * (q.sin() / q)
                };
                weights[idx] = w;
                sum += w;
            }
            if sum.abs() > 1e-12 {
                for (slot, w) in row.iter_mut().zip(weights) {
                    *slot = (w / sum) as f32;
                }
            }
        }
        table
    })
}

fn decode_frame(
    samples: &[(f32, f32)],
    sample_rate: f64,
    config: &LoraConfig,
    hit: &PreambleHit,
) -> Option<(LoraFrame, usize)> {
    let sf = config.sf as usize;
    let n_bins = 1usize << sf;
    let os = sample_rate / config.bandwidth_hz;
    let s = (n_bins as f64 * os).round() as usize;
    if s < 4 || hit.start >= samples.len() {
        return None;
    }
    let p = config.preamble_len.max(4);
    let payload_off = (p + 4) * s + s / 4;
    let t0 = hit.start;
    let header_end = payload_off + 8 * s;
    // Track symbol-clock offset from the repeated preamble chirps.  Slower or
    // faster clocks lengthen or shorten the symbols; resampling the corrected
    // stream back onto the nominal grid keeps long payloads aligned.
    let period = estimate_symbol_period(samples, t0, s, n_bins, p);
    let alpha = (period / s as f64).clamp(0.99, 1.01);
    let clock_ppm = (alpha - 1.0) * 1e6;
    let t0 = refine_preamble_start(samples, t0, period, s, p);
    if t0 + ((header_end as f64 - 1.0) * alpha).ceil() as usize >= samples.len() {
        return None;
    }
    let mut down = vec![(0.0f32, 0.0f32); n_bins];
    build_downchirp(n_bins, 1.0, &mut down);
    let sample_resampled = |pos: f64| -> (f32, f32) {
        let src = pos * alpha;
        let idx = t0 + src.floor() as usize;
        let frac = (src - src.floor()) as f32;
        if idx >= samples.len() {
            return (0.0f32, 0.0f32);
        }
        if frac <= 0.0 {
            return samples[idx];
        }
        // 8-tap Lanczos interpolation keeps the wide LoRa chirp phase and
        // amplitude accurate enough for the weakest Hamming codes.  Interior
        // samples use the precomputed polyphase weight table; the four-edge
        // boundary samples fall back to exact on-the-fly weights.
        let base = idx as isize;
        let t = frac as f64;
        if base >= 3 && (base + 4) < samples.len() as isize {
            let table = lanczos_table();
            let phase = ((t * table.len() as f64).round() as usize).min(table.len() - 1);
            let w = &table[phase];
            let start = (base - 3) as usize;
            let mut ar = 0.0f64;
            let mut ai = 0.0f64;
            for k in 0..8 {
                let (sr, si) = samples[start + k];
                let wk = w[k] as f64;
                ar += sr as f64 * wk;
                ai += si as f64 * wk;
            }
            return (ar as f32, ai as f32);
        }
        let mut ar = 0.0f64;
        let mut ai = 0.0f64;
        let mut wsum = 0.0f64;
        for k in -3..=4isize {
            let j = base + k;
            if j < 0 || j as usize >= samples.len() {
                continue;
            }
            let x = t - k as f64;
            let w = if x.abs() < 1e-9 {
                1.0
            } else {
                let p = std::f64::consts::PI * x;
                let s = p.sin() / p;
                let q = p / 4.0;
                s * (q.sin() / q)
            };
            let (sr, si) = samples[j as usize];
            ar += sr as f64 * w;
            ai += si as f64 * w;
            wsum += w;
        }
        if wsum.abs() > 1e-9 {
            ((ar / wsum) as f32, (ai / wsum) as f32)
        } else {
            samples[idx]
        }
    };
    // Re-estimate CFO on the resampled grid.  The initial estimate from the
    // raw stream used the nominal symbol period, so any clock offset biases
    // it; measuring on the corrected preamble keeps the residual frequency
    // error small across long payloads.
    let w_pairs = (p - 1) * s;
    let prefix_len = w_pairs + s + 1;
    let mut prefix = Vec::with_capacity(prefix_len);
    for i in 0..prefix_len {
        prefix.push(sample_resampled(i as f64));
    }
    let cfo_eff = if let Some(power) = dechirp_power(&prefix, 0, &down, n_bins, s) {
        let mut peak_bin = 0usize;
        let mut peak = f32::NEG_INFINITY;
        for (i, &v) in power.iter().enumerate() {
            if v > peak {
                peak = v;
                peak_bin = i;
            }
        }
        let n = n_bins as isize;
        let signed_bin = if (peak_bin as isize) > n / 2 {
            peak_bin as isize - n
        } else {
            peak_bin as isize
        };
        // Estimate the fractional bin offset of the dechirped preamble tone
        // from the phase rotation between the two halves of the symbol.
        let step = s as f64 / n_bins as f64;
        let half = n_bins / 2;
        let rot_step = -2.0 * std::f64::consts::PI * peak_bin as f64 / n_bins as f64;
        let (r_s, r_c) = rot_step.sin_cos();
        let mut c1r = 0.0f64;
        let mut c1i = 0.0f64;
        let mut c2r = 0.0f64;
        let mut c2i = 0.0f64;
        let mut cr = 1.0f64;
        let mut ci = 0.0f64;
        for m in 0..n_bins {
            let idx = (m as f64 * step).round() as usize;
            if idx >= prefix.len() || m >= down.len() {
                break;
            }
            let (xr, xi) = prefix[idx];
            let (dr, di) = down[m];
            let zr = xr as f64 * dr as f64 - xi as f64 * di as f64;
            let zi = xr as f64 * di as f64 + xi as f64 * dr as f64;
            // Mix by exp(-j 2 pi peak_bin m / n_bins)
            let mr = zr * cr - zi * ci;
            let mi = zr * ci + zi * cr;
            if m < half {
                c1r += mr;
                c1i += mi;
            } else {
                c2r += mr;
                c2i += mi;
            }
            let nc = cr * r_c - ci * r_s;
            let ns = cr * r_s + ci * r_c;
            cr = nc;
            ci = ns;
        }
        // c2 * conj(c1)
        let pr = c2r * c1r + c2i * c1i;
        let pi = c2i * c1r - c2r * c1i;
        let frac = pi.atan2(pr) / std::f64::consts::PI;
        let mut total_bins = signed_bin as f64 + frac;
        if total_bins > n_bins as f64 / 2.0 {
            total_bins -= n_bins as f64;
        } else if total_bins < -(n_bins as f64) / 2.0 {
            total_bins += n_bins as f64;
        }
        total_bins * (sample_rate / s as f64)
    } else {
        hit.cfo_hz
    };
    let make_corr = |needed: usize| -> Option<Vec<(f32, f32)>> {
        if needed == 0 {
            return Some(Vec::new());
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let w = -two_pi * cfo_eff / sample_rate;
        let (sw, cw) = w.sin_cos();
        let mut c = 1.0f64;
        let mut ss = 0.0f64;
        let mut out = Vec::with_capacity(needed);
        for i in 0..needed {
            let (xr, xi) = sample_resampled(i as f64);
            let yr = xr as f64 * c - xi as f64 * ss;
            let yi = xr as f64 * ss + xi as f64 * c;
            out.push((yr as f32, yi as f32));
            let nc = c * cw - ss * sw;
            let ns = ss * cw + c * sw;
            c = nc;
            ss = ns;
            if i % 8192 == 0 {
                let norm = (c * c + ss * ss).sqrt();
                if norm > 0.0 {
                    c /= norm;
                    ss /= norm;
                }
            }
        }
        Some(out)
    };
    let corr = make_corr(header_end)?;
    // First block: 8 reduced-rate symbols (SF-2 bits each), soft decoded.
    let sf_app_hdr = sf - 2;
    let mut hdr_llrs: Vec<Vec<f32>> = Vec::with_capacity(8);
    for i in 0..8usize {
        let power = dechirp_power(&corr, payload_off + i * s, &down, n_bins, s)?;
        hdr_llrs.push(symbol_soft_bits(&power, n_bins, 4, sf_app_hdr));
    }
    let header_cw = deinterleave_soft(&hdr_llrs, 8, sf_app_hdr);
    let header_nibs: Vec<u8> = header_cw
        .iter()
        .map(|llrs| hamming_decode_soft(llrs, 4))
        .collect();
    let (payload_len, cr, crc_present, mut nibbles) = if config.implicit_header {
        let len = config.implicit_payload_len;
        if len == 0 || len > 255 || !(1..=4).contains(&config.coding_rate) {
            return None;
        }
        (len, config.coding_rate, config.has_crc, header_nibs.clone())
    } else {
        if header_nibs.len() < 5 {
            return None;
        }
        let h0 = header_nibs[0];
        let h1 = header_nibs[1];
        let h2 = header_nibs[2];
        let len = ((h0 as usize) << 4) | h1 as usize;
        if len == 0 || len > 255 {
            return None;
        }
        let cr_field = (h2 >> 1) & 0x07;
        if !(1..=4).contains(&cr_field) {
            return None;
        }
        let crc = (h2 & 1) != 0;
        let bit = |x: u8, i: u8| (x >> i) & 1;
        let c4 = bit(h0, 3) ^ bit(h0, 2) ^ bit(h0, 1) ^ bit(h0, 0);
        let c3 = bit(h0, 3) ^ bit(h1, 3) ^ bit(h1, 2) ^ bit(h1, 1) ^ bit(h2, 0);
        let c2 = bit(h0, 2) ^ bit(h1, 3) ^ bit(h1, 0) ^ bit(h2, 3) ^ bit(h2, 1);
        let c1 = bit(h0, 1) ^ bit(h1, 2) ^ bit(h1, 0) ^ bit(h2, 2) ^ bit(h2, 1) ^ bit(h2, 0);
        let c0 = bit(h0, 0) ^ bit(h1, 1) ^ bit(h2, 3) ^ bit(h2, 2) ^ bit(h2, 1) ^ bit(h2, 0);
        let checksum = (c4 << 4) | (c3 << 3) | (c2 << 2) | (c1 << 1) | c0;
        let header_chk = ((header_nibs[3] & 1) << 4) | (header_nibs[4] & 0x0F);
        if checksum != header_chk {
            return None;
        }
        (len, cr_field, crc, header_nibs[5..].to_vec())
    };
    let total_nibbles = 2 * payload_len + if crc_present { 4 } else { 0 };
    let sf_app = if config.ldro { sf - 2 } else { sf };
    let remaining = total_nibbles.saturating_sub(nibbles.len());
    let blocks = remaining.div_ceil(sf_app);
    let cw_len = 4 + cr as usize;
    let total_symbols = 8 + blocks * cw_len;
    let needed = payload_off + total_symbols * s;
    let corr = make_corr(needed)?;
    let factor = if config.ldro { 4u32 } else { 1u32 };
    for block in 0..blocks {
        let mut syms_llr: Vec<Vec<f32>> = Vec::with_capacity(cw_len);
        for i in 0..cw_len {
            let sym_idx = 8 + block * cw_len + i;
            let power = dechirp_power(&corr, payload_off + sym_idx * s, &down, n_bins, s)?;
            syms_llr.push(symbol_soft_bits(&power, n_bins, factor, sf_app));
        }
        let cw_words = deinterleave_soft(&syms_llr, cw_len, sf_app);
        for llrs in cw_words {
            nibbles.push(hamming_decode_soft(&llrs, cr));
        }
    }
    nibbles.truncate(total_nibbles);
    if nibbles.len() < total_nibbles {
        return None;
    }
    let mut bytes = vec![0u8; payload_len + if crc_present { 2 } else { 0 }];
    for j in 0..bytes.len() {
        let lo = nibbles[2 * j] & 0x0F;
        let hi = nibbles[2 * j + 1] & 0x0F;
        let mut b = (hi << 4) | lo;
        b ^= WHITENING[j % WHITENING.len()];
        bytes[j] = b;
    }
    let crc_valid = if crc_present {
        let rx = bytes[payload_len] as u16 | ((bytes[payload_len + 1] as u16) << 8);
        let calc = crc16_xmodem(&bytes[..payload_len]);
        if rx == calc {
            true
        } else if payload_len >= 2 {
            let quirk = crc16_xmodem(&bytes[..payload_len - 2])
                ^ bytes[payload_len - 1] as u16
                ^ ((bytes[payload_len - 2] as u16) << 8);
            rx == quirk
        } else {
            false
        }
    } else {
        true
    };
    let frame = LoraFrame {
        time_s: t0 as f64 / sample_rate,
        cfo_hz: cfo_eff,
        payload: bytes[..payload_len].to_vec(),
        coding_rate: cr,
        crc_present,
        crc_valid,
        sf: config.sf,
        bandwidth_hz: config.bandwidth_hz,
        implicit_header: config.implicit_header,
        ldro: config.ldro,
        clock_ppm,
    };
    let consumed = t0 + (needed as f64 * alpha).ceil() as usize;
    Some((frame, consumed.min(samples.len())))
}

/// Decode all LoRa frames in a block of complex baseband IQ samples.
pub fn decode_lora(
    samples: &[(f32, f32)],
    sample_rate: f64,
    config: &LoraConfig,
) -> Vec<LoraFrame> {
    let mut out = Vec::new();
    if samples.is_empty() || sample_rate <= 0.0 || config.bandwidth_hz <= 0.0 {
        return out;
    }
    let sf = config.sf as usize;
    if !(7..=12).contains(&sf) {
        return out;
    }
    let n_bins = 1usize << sf;
    let os = sample_rate / config.bandwidth_hz;
    let s = (n_bins as f64 * os).round() as usize;
    if s == 0 {
        return out;
    }
    let mut cursor = 0usize;
    let max_frames = 64;
    while out.len() < max_frames && cursor + s * 4 < samples.len() {
        let slice = &samples[cursor..];
        let hit = match find_preamble(slice, s, n_bins, config.preamble_len, sample_rate) {
            Some(h) => h,
            None => break,
        };
        let abs_hit = PreambleHit {
            start: cursor + hit.start,
            coherence: hit.coherence,
            cfo_hz: hit.cfo_hz,
        };
        if let Some((frame, end)) = decode_frame(samples, sample_rate, config, &abs_hit) {
            if frame_accepted(&frame, config) {
                out.push(frame);
            }
            cursor = end.max(abs_hit.start + s);
        } else {
            cursor = abs_hit.start + s;
        }
    }
    out
}

/// Whether a decoded frame passes the configured CRC policy.  A frame
/// without a CRC is always accepted; a failed CRC is only retained when
/// `include_invalid` is set.
fn frame_accepted(frame: &LoraFrame, config: &LoraConfig) -> bool {
    config.include_invalid || !frame.crc_present || frame.crc_valid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamming_roundtrip_all_rates() {
        for cr in 1..=4u8 {
            for n in 0..16u8 {
                let cw = hamming_encode(n, cr);
                assert_eq!(hamming_decode(cw, cr), n, "cr {cr} n {n}");
            }
        }
    }

    #[test]
    fn decodes_synthetic_lora_frame() {
        let config = LoraConfig::default();
        let fs = 500_000.0;
        let payload = b"hello lora";
        let mut iq = vec![(0.0f32, 0.0f32); 256];
        iq.extend(encode_lora(payload, fs, &config));
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert_eq!(frames[0].coding_rate, 1);
        assert!(frames[0].crc_present);
        assert!(frames[0].crc_valid);
        assert!(frames[0].time_s > 0.0);
        assert!(frames[0].cfo_hz.abs() < 20.0, "cfo {}", frames[0].cfo_hz);
    }

    #[test]
    fn maximum_payload_with_crc_round_trips() {
        let config = LoraConfig {
            sf: 7,
            coding_rate: 1,
            has_crc: true,
            ..LoraConfig::default()
        };
        let fs = 500_000.0;
        let payload: Vec<u8> = (0..255u16).map(|i| (i * 7 + 3) as u8).collect();
        let mut iq = vec![(0.0f32, 0.0f32); 256];
        iq.extend(encode_lora(&payload, fs, &config));
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(frames[0].crc_present);
        assert!(frames[0].crc_valid);
    }

    #[test]
    fn decodes_lora_without_crc_and_other_rate() {
        let config = LoraConfig {
            sf: 8,
            coding_rate: 4,
            has_crc: false,
            ..LoraConfig::default()
        };
        let fs = 500_000.0;
        let payload = b"LoRa APRS";
        let iq = encode_lora(payload, fs, &config);
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert_eq!(frames[0].coding_rate, 4);
        assert!(!frames[0].crc_present);
        assert!(frames[0].crc_valid);
    }

    #[test]
    fn decodes_implicit_header_and_ldro() {
        let fs = 500_000.0;
        let base = LoraConfig::default();
        // Implicit header with SF8, CR 4/7.
        let mut cfg = LoraConfig {
            sf: 8,
            coding_rate: 3,
            has_crc: true,
            implicit_header: true,
            implicit_payload_len: 12,
            ldro: false,
            ..base.clone()
        };
        let payload = b"implicit hdr";
        let iq = encode_lora(payload, fs, &cfg);
        let frames = decode_lora(&iq, fs, &cfg);
        assert_eq!(frames.len(), 1, "implicit: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(frames[0].crc_valid);
        assert!(frames[0].implicit_header);
        // LDRO explicit header.
        cfg = LoraConfig {
            sf: 9,
            coding_rate: 2,
            ldro: true,
            ..base.clone()
        };
        let payload = b"ldro payload";
        let iq = encode_lora(payload, fs, &cfg);
        let frames = decode_lora(&iq, fs, &cfg);
        assert_eq!(frames.len(), 1, "ldro: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(frames[0].ldro);
        // LDRO + implicit.
        cfg = LoraConfig {
            sf: 10,
            coding_rate: 1,
            has_crc: false,
            implicit_header: true,
            implicit_payload_len: 7,
            ldro: true,
            ..base
        };
        let payload = b"lo ldro";
        let mut iq = encode_lora(payload, fs, &cfg);
        iq.extend(vec![(0.0f32, 0.0f32); 4096]);
        let frames = decode_lora(&iq, fs, &cfg);
        assert_eq!(frames.len(), 1, "ldro implicit: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(!frames[0].crc_present);
    }

    #[test]
    fn decodes_lora_with_awgn() {
        let config = LoraConfig {
            coding_rate: 4,
            ..LoraConfig::default()
        };
        let fs = 500_000.0;
        let payload = b"noisy lora frame";
        let mut iq = encode_lora(payload, fs, &config);
        let sigma = 0.12f64;
        let mut seed = 0x9E37_79B9u32;
        let mut next_u = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f64 + 0.5) / 16_777_216.0
        };
        for sample in iq.iter_mut() {
            let u1 = next_u().clamp(1e-12, 1.0);
            let u2 = next_u();
            let mag = (-2.0 * u1.ln()).sqrt() * sigma;
            sample.0 += (mag * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
            sample.1 += (mag * (2.0 * std::f64::consts::PI * u2).sin()) as f32;
        }
        iq.extend(vec![(0.0f32, 0.0f32); 4096]);
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "noisy frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(frames[0].crc_valid);
    }

    #[test]
    fn decodes_fractional_oversampling() {
        let config = LoraConfig::default();
        let fs = 512_000.0;
        let payload = b"frac os";
        let iq = encode_lora(payload, fs, &config);
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
    }

    #[test]
    fn decodes_at_high_iq_sample_rate() {
        let config = LoraConfig::default();
        let fs = 2_048_000.0;
        let payload = b"high rate";
        let iq = encode_lora(payload, fs, &config);
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
    }

    #[test]
    fn decodes_lora_with_carrier_offset() {
        let config = LoraConfig::default();
        let fs = 500_000.0;
        let payload = b"offset test";
        let mut iq = encode_lora(payload, fs, &config);
        let cfo = 12_345.0f64;
        for (n, (re, im)) in iq.iter_mut().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * cfo * n as f64 / fs;
            let (s, c) = ph.sin_cos();
            let xr = *re as f64;
            let xi = *im as f64;
            *re = (xr * c - xi * s) as f32;
            *im = (xr * s + xi * c) as f32;
        }
        let frames = decode_lora(&iq, fs, &config);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(
            (frames[0].cfo_hz - cfo).abs() < 50.0,
            "cfo {}",
            frames[0].cfo_hz
        );
    }
}

#[cfg(test)]
mod clock_drift_tests {
    use super::*;

    fn resample(iq: &[(f32, f32)], alpha: f64) -> Vec<(f32, f32)> {
        let out_len = ((iq.len() as f64) / alpha).floor() as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = i as f64 * alpha;
            let idx = pos.floor() as usize;
            let frac = (pos - pos.floor()) as f32;
            if idx + 1 >= iq.len() {
                break;
            }
            let base = idx as isize;
            let t = frac as f64;
            let mut ar = 0.0f64;
            let mut ai = 0.0f64;
            let mut wsum = 0.0f64;
            for k in -3..=4isize {
                let j = base + k;
                if j < 0 || j as usize >= iq.len() {
                    continue;
                }
                let x = t - k as f64;
                let w = if x.abs() < 1e-9 {
                    1.0
                } else {
                    let p = std::f64::consts::PI * x;
                    let s = p.sin() / p;
                    let q = p / 4.0;
                    s * (q.sin() / q)
                };
                let (sr, si) = iq[j as usize];
                ar += sr as f64 * w;
                ai += si as f64 * w;
                wsum += w;
            }
            out.push(((ar / wsum) as f32, (ai / wsum) as f32));
        }
        out
    }

    #[test]
    fn decodes_lora_with_clock_drift() {
        let cfg = LoraConfig::default();
        let payload = b"clock drift test";
        // Emulating a transmitter sample clock offset using encode at a
        // shifted sample rate (the encoder rounds its symbol length, so the
        // effective drift is ±~1950 ppm here).
        for (ppm, sign) in [
            (10.0f64, 1.0),
            (100.0, 1.0),
            (500.0, 1.0),
            (1000.0, 1.0),
            (-1000.0, -1.0),
        ] {
            let fs_tx = 500_000.0 * (1.0 + ppm * 1e-6);
            let iq = encode_lora(payload, fs_tx, &cfg);
            let frames = decode_lora(&iq, 500_000.0, &cfg);
            assert_eq!(frames.len(), 1, "ppm {ppm}: {frames:?}");
            assert_eq!(frames[0].payload, payload, "ppm {ppm}");
            assert!(frames[0].crc_valid, "ppm {ppm}");
            if sign > 0.0 && ppm >= 1000.0 {
                assert!(
                    frames[0].clock_ppm > 500.0,
                    "ppm {ppm} est {}",
                    frames[0].clock_ppm
                );
            }
            if sign < 0.0 {
                assert!(
                    frames[0].clock_ppm < -500.0,
                    "ppm {ppm} est {}",
                    frames[0].clock_ppm
                );
            }
        }
    }

    #[test]
    fn decodes_lora_with_fractional_clock_drift() {
        let cfg = LoraConfig {
            sf: 8,
            coding_rate: 1,
            ..LoraConfig::default()
        };
        let fs = 500_000.0;
        let payload = b"fractional drift payload 12345";
        let base = encode_lora(payload, fs, &cfg);
        for ppm in [400.0f64, -700.0, 1500.0, -1500.0] {
            // Positive ppm = receiver sees shorter symbols (the resampling
            // factor alpha > 1 advances through the source faster).
            let alpha = 1.0 + ppm * 1e-6;
            let iq = resample(&base, alpha);
            let frames = decode_lora(&iq, fs, &cfg);
            assert_eq!(frames.len(), 1, "ppm {ppm}: {frames:?}");
            assert_eq!(frames[0].payload, payload, "ppm {ppm}");
            assert!(frames[0].crc_valid, "ppm {ppm}");
            assert!(
                (frames[0].clock_ppm + ppm).abs() < 250.0,
                "ppm {ppm} est {}",
                frames[0].clock_ppm
            );
        }
    }

    #[test]
    fn decodes_lora_with_leading_silence_and_drift() {
        let cfg = LoraConfig {
            sf: 8,
            coding_rate: 1,
            ..LoraConfig::default()
        };
        let fs = 500_000.0;
        let payload = b"leading silence drift";
        let base = encode_lora(payload, fs, &cfg);
        let iq_core = resample(&base, 1.0008);
        let lead = 200usize;
        let mut iq = vec![(0.0f32, 0.0f32); lead];
        iq.extend_from_slice(&iq_core);
        let frames = decode_lora(&iq, fs, &cfg);
        assert_eq!(frames.len(), 1, "frames: {frames:?}");
        assert_eq!(frames[0].payload, payload);
        assert!(frames[0].crc_valid);
        assert!(
            (frames[0].time_s - lead as f64 / fs).abs() < 2.0 / fs,
            "start time {} vs {}",
            frames[0].time_s,
            lead as f64 / fs
        );
        assert!((frames[0].clock_ppm + 800.0).abs() < 250.0);
    }
}

#[cfg(test)]
mod crc_policy_tests {
    use super::*;

    fn frame(crc_present: bool, crc_valid: bool) -> LoraFrame {
        LoraFrame {
            time_s: 0.0,
            cfo_hz: 0.0,
            payload: Vec::new(),
            coding_rate: 1,
            crc_present,
            crc_valid,
            sf: 7,
            bandwidth_hz: 125_000.0,
            implicit_header: false,
            ldro: false,
            clock_ppm: 0.0,
        }
    }

    #[test]
    fn failed_crc_is_dropped_unless_included() {
        let strict = LoraConfig::default();
        assert!(frame_accepted(&frame(true, true), &strict));
        assert!(!frame_accepted(&frame(true, false), &strict));
        // No CRC present means the frame was never CRC-checked.
        assert!(frame_accepted(&frame(false, false), &strict));

        let relaxed = LoraConfig {
            include_invalid: true,
            ..LoraConfig::default()
        };
        assert!(frame_accepted(&frame(true, false), &relaxed));
    }
}
