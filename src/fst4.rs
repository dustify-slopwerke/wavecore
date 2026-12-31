//! FST4 and FST4W 4-FSK decoder.
//!
//! FST4 transmits 160 channel symbols (40 sync symbols in five 8-symbol
//! blocks interleaved with four blocks of 30 data symbols) with 4-GFSK.
//! The 120 data symbols carry an LDPC(240,101) codeword over 77 FT8-style
//! message bits (XORed with a fixed scrambling vector) plus a 24-bit CRC.
//! FST4W carries a 50-bit WSPR-style propagation beacon payload instead,
//! protected by CRC-24 and LDPC(240,74).  Symbol lengths follow the selected
//! T/R period (15, 30, 60, 120 or 300 s).

#[path = "fst4_tables.rs"]
mod fst4_tables;

use crate::ft8::{decode_payload, fft};
use crate::wspr::unpack_wspr;
#[cfg(test)]
use fst4_tables::{FST4_GEN, FST4W_GEN};
use fst4_tables::{FST4_NM, FST4_NRW, FST4_RVEC, FST4W_NM, FST4W_NRW};

const FS: f64 = 12_000.0;
const NSYM: usize = 160;
const SYNC1: [u8; 8] = [0, 1, 3, 2, 1, 0, 2, 3];
const SYNC2: [u8; 8] = [2, 3, 1, 0, 3, 2, 0, 1];
const DATA_POSITIONS: [[usize; 30]; 4] = [
    [
        8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        31, 32, 33, 34, 35, 36, 37,
    ],
    [
        46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
        69, 70, 71, 72, 73, 74, 75,
    ],
    [
        84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104,
        105, 106, 107, 108, 109, 110, 111, 112, 113,
    ],
    [
        122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
        140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151,
    ],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fst4Period {
    T15,
    T30,
    T60,
    T120,
    T300,
    T900,
    T1800,
}

impl Fst4Period {
    pub fn seconds(self) -> f64 {
        match self {
            Self::T15 => 15.0,
            Self::T30 => 30.0,
            Self::T60 => 60.0,
            Self::T120 => 120.0,
            Self::T300 => 300.0,
            Self::T900 => 900.0,
            Self::T1800 => 1800.0,
        }
    }
    pub fn nsps(self) -> usize {
        match self {
            Self::T15 => 720,
            Self::T30 => 1680,
            Self::T60 => 3888,
            Self::T120 => 8200,
            Self::T300 => 21504,
            Self::T900 => 66560,
            Self::T1800 => 134400,
        }
    }
    pub fn baud(self) -> f64 {
        FS / self.nsps() as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fst4Mode {
    Standard,
    Fst4w,
}

#[derive(Clone, Debug)]
pub struct Fst4Config {
    pub period: Fst4Period,
    pub mode: Fst4Mode,
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub search_start_s: f64,
    pub search_end_s: f64,
}

impl Default for Fst4Config {
    fn default() -> Self {
        Self {
            period: Fst4Period::T15,
            mode: Fst4Mode::Standard,
            freq_min_hz: 200.0,
            freq_max_hz: 2800.0,
            search_start_s: 0.0,
            search_end_s: 3.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Fst4Message {
    pub time_s: f64,
    pub freq_hz: f64,
    pub message: String,
    pub payload: [u8; 10],
    pub sync_score: f32,
    /// Per-message SNR estimate in a 2500 Hz noise bandwidth (dB).
    pub snr_db: f32,
}

fn crc24(bits: &[u8]) -> u32 {
    const P: [u8; 25] = [
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1,
    ];
    if bits.len() < 25 {
        return 0;
    }
    let mut r = [0u8; 25];
    r.copy_from_slice(&bits[..25]);
    for i in 0..=bits.len() - 25 {
        r[24] = bits[i + 24] & 1;
        let first = r[0];
        for j in 0..25 {
            r[j] ^= first & P[j];
        }
        let head = r[0];
        r.copy_within(1..25, 0);
        r[24] = head;
    }
    let mut val = 0u32;
    for &b in &r[..24] {
        val = (val << 1) | (b & 1) as u32;
    }
    val
}

#[cfg(test)]
fn fst4_rows() -> Vec<Vec<usize>> {
    let mut rows = Vec::with_capacity(139);
    for line in FST4_GEN {
        let mut cols = Vec::new();
        for (j, ch) in line.bytes().enumerate() {
            let v = (ch as char).to_digit(16).unwrap_or(0);
            let ibmax = if j == 25 { 1 } else { 4 };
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

#[cfg(test)]
fn encode240_101(message: &[u8; 101], rows: &[Vec<usize>]) -> [u8; 240] {
    let mut cw = [0u8; 240];
    cw[..101].copy_from_slice(message);
    for (i, cols) in rows.iter().enumerate() {
        let mut p = 0u8;
        for &c in cols {
            if c < 101 {
                p ^= message[c];
            }
        }
        cw[101 + i] = p;
    }
    cw
}

#[cfg(test)]
fn fst4w_rows() -> Vec<Vec<usize>> {
    let mut rows = Vec::with_capacity(166);
    for line in FST4W_GEN {
        let mut cols = Vec::new();
        for (j, ch) in line.bytes().enumerate() {
            let v = (ch as char).to_digit(16).unwrap_or(0);
            let ibmax = if j == 18 { 2 } else { 4 };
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

#[cfg(test)]
fn encode240_74(message: &[u8; 74], rows: &[Vec<usize>]) -> [u8; 240] {
    let mut cw = [0u8; 240];
    cw[..74].copy_from_slice(message);
    for (i, cols) in rows.iter().enumerate() {
        let mut p = 0u8;
        for &c in cols {
            if c < 74 {
                p ^= message[c];
            }
        }
        cw[74 + i] = p;
    }
    cw
}

fn bp_checks() -> Vec<Vec<usize>> {
    let mut checks = Vec::with_capacity(139);
    for j in 0..139 {
        let deg = FST4_NRW[j] as usize;
        let mut cols = Vec::with_capacity(deg);
        for i in 0..deg.min(6) {
            let v = FST4_NM[j][i];
            if v >= 1 && (v as usize) <= 240 {
                cols.push(v as usize - 1);
            }
        }
        checks.push(cols);
    }
    checks
}

fn bp_checks_fst4w() -> Vec<Vec<usize>> {
    let mut checks = Vec::with_capacity(166);
    for j in 0..166 {
        let deg = FST4W_NRW[j] as usize;
        let mut cols = Vec::with_capacity(deg);
        for i in 0..deg.min(5) {
            let v = FST4W_NM[j][i];
            if v >= 1 && (v as usize) <= 240 {
                cols.push(v as usize - 1);
            }
        }
        checks.push(cols);
    }
    checks
}

fn syndrome_ok(cw: &[u8; 240], checks: &[Vec<usize>]) -> bool {
    for cols in checks {
        let mut p = 0u8;
        for &c in cols {
            p ^= cw[c];
        }
        if p != 0 {
            return false;
        }
    }
    true
}

fn ldpc_decode(
    llr: [f64; 240],
    checks: &[Vec<usize>],
    max_iters: usize,
    info_len: usize,
) -> Option<[u8; 240]> {
    let mut bit_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 240];
    for (ci, cols) in checks.iter().enumerate() {
        for (ei, &col) in cols.iter().enumerate() {
            bit_edges[col].push((ci, ei));
        }
    }
    let mut v2c: Vec<Vec<f64>> = checks.iter().map(|c| vec![0.0; c.len()]).collect();
    let mut c2v: Vec<Vec<f64>> = checks.iter().map(|c| vec![0.0; c.len()]).collect();
    for ci in 0..checks.len() {
        for ei in 0..checks[ci].len() {
            v2c[ci][ei] = llr[checks[ci][ei]];
        }
    }
    let hard_from = |c2v: &[Vec<f64>]| -> [u8; 240] {
        let mut zn = llr;
        for bit in 0..240 {
            for &(ci, ei) in &bit_edges[bit] {
                zn[bit] += c2v[ci][ei];
            }
        }
        let mut h = [0u8; 240];
        for i in 0..240 {
            h[i] = if zn[i] > 0.0 { 1 } else { 0 };
        }
        h
    };
    for _ in 0..max_iters {
        let hard = hard_from(&c2v);
        if syndrome_ok(&hard, checks) && crc24(&hard[..info_len]) == 0 {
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
    if syndrome_ok(&hard, checks) && crc24(&hard[..info_len]) == 0 {
        Some(hard)
    } else {
        None
    }
}

fn resample_to_12k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    crate::ft8::resample_to(input, sample_rate, FS, 5_500.0)
}

fn find_candidates(audio: &[f32], config: &Fst4Config, baud: f64) -> Vec<f64> {
    let slice_len = audio.len().min((120.0 * FS) as usize);
    if slice_len < 4096 {
        return Vec::new();
    }
    let chunk_start = (audio.len() - slice_len) / 2;
    let n = slice_len.next_power_of_two();
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    for i in 0..slice_len {
        let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / slice_len as f32).cos();
        re[i] = audio[chunk_start + i] * w;
    }
    fft(&mut re, &mut im);
    let df = FS / n as f64;
    let bmin = ((config.freq_min_hz.max(50.0) / df).floor() as usize).max(2);
    let bmax = (((config.freq_max_hz + 3.0 * baud) / df).ceil() as usize).min(n / 2 - 2);
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for k in bmin..=bmax {
        let p = (re[k] as f64).powi(2) + (im[k] as f64).powi(2);
        let l = (re[k - 1] as f64).powi(2) + (im[k - 1] as f64).powi(2);
        let r = (re[k + 1] as f64).powi(2) + (im[k + 1] as f64).powi(2);
        if p >= l && p >= r {
            peaks.push((k as f64 * df, p));
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut sel: Vec<f64> = Vec::new();
    for (f, _) in peaks {
        if sel.iter().any(|&g| (f - g).abs() < 8.0) {
            continue;
        }
        sel.push(f);
        if sel.len() >= 3 {
            break;
        }
    }
    let mut out = Vec::new();
    for p in sel {
        for k in 0..4 {
            let f0 = p - k as f64 * baud;
            if f0 < config.freq_min_hz - 1.0 || f0 > config.freq_max_hz + 1.0 {
                continue;
            }
            if !out.iter().any(|&g: &f64| (g - f0).abs() < 2.0) {
                out.push(f0);
            }
        }
    }
    out.truncate(12);
    out
}

struct FourTonePrefix {
    data: Vec<[f32; 8]>,
    stride: usize,
    samples_len: usize,
}

impl FourTonePrefix {
    fn new(audio: &[f32], f0: f64, baud: f64, stride: usize) -> Self {
        let n = audio.len();
        let stride = stride.max(1);
        let mut data = Vec::with_capacity(n / stride + 2);
        let mut acc = [0.0f64; 8];
        let mut phases = [(0.0f64, 0.0f64); 4];
        for t in 0..4 {
            let w = 2.0 * std::f64::consts::PI * (f0 + t as f64 * baud) / FS;
            phases[t] = w.sin_cos();
        }
        let mut rot = [(1.0f64, 0.0f64); 4];
        let push = |acc: &[f64; 8], data: &mut Vec<[f32; 8]>| {
            data.push([
                acc[0] as f32,
                acc[1] as f32,
                acc[2] as f32,
                acc[3] as f32,
                acc[4] as f32,
                acc[5] as f32,
                acc[6] as f32,
                acc[7] as f32,
            ]);
        };
        push(&acc, &mut data);
        for i in 0..n {
            let x = audio[i] as f64;
            for t in 0..4 {
                let (sw, cw) = phases[t];
                let (c, s) = rot[t];
                acc[t * 2] += x * c;
                acc[t * 2 + 1] -= x * s;
                let nc = c * cw - s * sw;
                let ns = s * cw + c * sw;
                rot[t] = (nc, ns);
            }
            if (i + 1) % stride == 0 {
                push(&acc, &mut data);
            }
        }
        Self {
            data,
            stride,
            samples_len: n,
        }
    }

    #[inline]
    fn idx(&self, sample: usize) -> usize {
        let rounded = (sample + self.stride / 2) / self.stride;
        rounded.min(self.data.len() - 1)
    }

    #[inline]
    fn energies(&self, start: usize, len: usize) -> [f64; 4] {
        let a = &self.data[self.idx(start)];
        let b = &self.data[self.idx(start + len)];
        let mut e = [0.0f64; 4];
        for t in 0..4 {
            let dr = (b[t * 2] - a[t * 2]) as f64;
            let di = (b[t * 2 + 1] - a[t * 2 + 1]) as f64;
            e[t] = dr * dr + di * di;
        }
        e
    }
}

fn sync_positions() -> [(usize, u8); 40] {
    let mut out = [(0usize, 0u8); 40];
    let mut idx = 0usize;
    for (base, seq) in [
        (0usize, &SYNC1),
        (38, &SYNC2),
        (76, &SYNC1),
        (114, &SYNC2),
        (152, &SYNC1),
    ] {
        for k in 0..8 {
            out[idx] = (base + k, seq[k]);
            idx += 1;
        }
    }
    out
}

fn timing_score(pref: &FourTonePrefix, t0: usize, sync: &[(usize, u8)], nsps: usize) -> f64 {
    let mut score = 0.0f64;
    for &(pos, expected) in sync {
        let a = t0 + pos * nsps;
        if a + nsps > pref.samples_len {
            return f64::NEG_INFINITY;
        }
        let e = pref.energies(a, nsps);
        let exp = e[expected as usize];
        let rest = (e.iter().sum::<f64>() - exp) / 3.0;
        score += (exp - rest) / (exp + rest + 1e-12);
    }
    score
}

fn decode_at(
    pref: &FourTonePrefix,
    t0: usize,
    nsps: usize,
    mode: Fst4Mode,
    checks: &[Vec<usize>],
) -> Option<(String, [u8; 10], Vec<u8>)> {
    let mut soft = [0.0f64; 240];
    let mut k = 0usize;
    for block in &DATA_POSITIONS {
        for &pos in block {
            let a = t0 + pos * nsps;
            if a + nsps > pref.samples_len {
                return None;
            }
            let e = pref.energies(a, nsps);
            // first bit = high bit of inverse Gray code (tones 2/3);
            // second bit = low bit (tones 1/2).
            soft[k] = e[2].max(e[3]) - e[0].max(e[1]);
            soft[k + 1] = e[1].max(e[2]) - e[0].max(e[3]);
            k += 2;
        }
    }
    let mean = soft.iter().sum::<f64>() / 240.0;
    let var = soft.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 240.0;
    let sig = var.max(1e-18).sqrt();
    let mut llr = [0.0f64; 240];
    for i in 0..240 {
        llr[i] = 2.0 * ((soft[i] - mean) / sig);
    }
    let info_len = match mode {
        Fst4Mode::Standard => 101,
        Fst4Mode::Fst4w => 74,
    };
    let cw = ldpc_decode(llr, checks, 30, info_len)?;
    let mut payload = [0u8; 10];
    let mut tones = vec![0u8; NSYM];
    let sync_val = |pos: usize| -> Option<u8> {
        if pos < 8 {
            Some(SYNC1[pos])
        } else if (38..46).contains(&pos) {
            Some(SYNC2[pos - 38])
        } else if (76..84).contains(&pos) {
            Some(SYNC1[pos - 76])
        } else if (114..122).contains(&pos) {
            Some(SYNC2[pos - 114])
        } else if pos >= 152 {
            Some(SYNC1[pos - 152])
        } else {
            None
        }
    };
    let mut di = 0usize;
    for pos in 0..NSYM {
        if let Some(v) = sync_val(pos) {
            tones[pos] = v;
        } else {
            let first = cw[2 * di] & 1;
            let second = cw[2 * di + 1] & 1;
            let binary = 2 * first + second;
            tones[pos] = binary ^ (binary >> 1);
            di += 1;
        }
    }
    let message = match mode {
        Fst4Mode::Standard => {
            // Extract the 77 message bits, undo rvec XOR, and unpack.
            for i in 0..77 {
                let bit = cw[i] ^ FST4_RVEC[i];
                if bit != 0 {
                    payload[i / 8] |= 0x80 >> (i % 8);
                }
            }
            decode_payload(&payload)
        }
        Fst4Mode::Fst4w => {
            // 50-bit WSPR-style payload followed by 24 CRC bits.
            for i in 0..50 {
                if cw[i] != 0 {
                    payload[i / 8] |= 0x80 >> (i % 8);
                }
            }
            let mut p7 = [0u8; 7];
            p7.copy_from_slice(&payload[..7]);
            let msg = unpack_wspr(&p7)?;
            msg.message_text()
        }
    };
    Some((message, payload, tones))
}

/// Decode FST4 or FST4W transmissions in an audio slot.
pub fn decode_fst4(samples: &[f32], sample_rate: f64, config: &Fst4Config) -> Vec<Fst4Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio_storage;
    let audio: &[f32] = if (sample_rate - FS).abs() < 1.0 {
        samples
    } else {
        audio_storage = resample_to_12k(samples, sample_rate);
        &audio_storage
    };
    let nsps = config.period.nsps();
    let baud = config.period.baud();
    let frame_len = NSYM * nsps;
    if audio.len() <= frame_len {
        return Vec::new();
    }
    let candidates = find_candidates(audio, config, baud);
    if candidates.is_empty() {
        return Vec::new();
    }
    let sync = sync_positions();
    let prefix_stride = (nsps / 512).max(1);
    let checks = match config.mode {
        Fst4Mode::Standard => bp_checks(),
        Fst4Mode::Fst4w => bp_checks_fst4w(),
    };
    let start_min = (config.search_start_s.max(0.0) * FS) as usize;
    let max_t0 = audio.len() - frame_len;
    let start_max = ((config.search_end_s.max(0.0) * FS) as usize).min(max_t0);
    if start_max < start_min {
        return Vec::new();
    }
    let mut out: Vec<Fst4Message> = Vec::new();
    for f0 in candidates {
        let pref = FourTonePrefix::new(audio, f0, baud, prefix_stride);
        let mut best_score = f64::NEG_INFINITY;
        let mut best_t0 = start_min;
        let step = 32usize;
        let mut t0 = start_min;
        while t0 <= start_max {
            let s = timing_score(&pref, t0, &sync, nsps);
            if s > best_score {
                best_score = s;
                best_t0 = t0;
            }
            t0 += step;
        }
        let lo = best_t0.saturating_sub(step);
        let hi = (best_t0 + step).min(start_max);
        let mut fine = lo;
        while fine <= hi {
            let s = timing_score(&pref, fine, &sync, nsps);
            if s > best_score {
                best_score = s;
                best_t0 = fine;
            }
            fine += 4;
        }
        let lo2 = best_t0.saturating_sub(4);
        let hi2 = (best_t0 + 4).min(start_max);
        for t in lo2..=hi2 {
            let s = timing_score(&pref, t, &sync, nsps);
            if s > best_score {
                best_score = s;
                best_t0 = t;
            }
        }
        if best_score < 8.0 {
            continue;
        }
        if let Some((message, payload, tones)) =
            decode_at(&pref, best_t0, nsps, config.mode, &checks)
        {
            let mut sig_energy = 0.0f64;
            let mut noise_energy = 0.0f64;
            for (pos, &expected) in tones.iter().enumerate() {
                let a = best_t0 + pos * nsps;
                if a + nsps > pref.samples_len {
                    break;
                }
                let e = pref.energies(a, nsps);
                let exp = e[expected as usize];
                let rest = (e.iter().sum::<f64>() - exp) / 3.0;
                sig_energy += (exp - rest).max(0.0);
                noise_energy += rest;
            }
            let noise_energy = noise_energy.max(1e-18);
            let ratio = (sig_energy / noise_energy) * (baud / 2500.0);
            let snr_db = (10.0 * ratio.max(1e-6).log10()) as f32;

            if !out.iter().any(|m| m.message == message) {
                out.push(Fst4Message {
                    time_s: best_t0 as f64 / FS,
                    freq_hz: f0,
                    message,
                    payload,
                    sync_score: best_score as f32,
                    snr_db,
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

    fn encode_tones(payload: &[u8; 10]) -> Vec<u8> {
        let rows = fst4_rows();
        let mut msg = [0u8; 101];
        for i in 0..77 {
            let bit = (payload[i / 8] >> (7 - i % 8)) & 1;
            msg[i] = bit ^ FST4_RVEC[i];
        }
        let crc = crc24(&msg);
        for i in 0..24 {
            msg[77 + i] = ((crc >> (23 - i)) & 1) as u8;
        }
        let cw = encode240_101(&msg, &rows);
        let mut data_tones = Vec::with_capacity(120);
        for i in 0..120 {
            let first = cw[2 * i];
            let second = cw[2 * i + 1];
            let binary = 2 * first + second;
            data_tones.push(binary ^ (binary >> 1));
        }
        let mut tones = vec![0u8; NSYM];
        let mut di = 0usize;
        for pos in 0..NSYM {
            let sync_val = if pos < 8 {
                Some(SYNC1[pos])
            } else if (38..46).contains(&pos) {
                Some(SYNC2[pos - 38])
            } else if (76..84).contains(&pos) {
                Some(SYNC1[pos - 76])
            } else if (114..122).contains(&pos) {
                Some(SYNC2[pos - 114])
            } else if pos >= 152 {
                Some(SYNC1[pos - 152])
            } else {
                None
            };
            if let Some(s) = sync_val {
                tones[pos] = s;
            } else {
                tones[pos] = data_tones[di];
                di += 1;
            }
        }
        tones
    }

    fn synth(
        tones: &[u8],
        fs: f64,
        f0: f64,
        lead_s: f64,
        period: Fst4Period,
        slot_s: f64,
    ) -> Vec<f32> {
        let total = (slot_s * fs) as usize;
        let mut out = vec![0.0f32; total];
        let baud = period.baud();
        let sps = ((period.nsps() as f64) * fs / FS).round() as usize;
        let start = (lead_s * fs) as usize;
        let mut phase = 0.0f64;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = f0 + tone as f64 * baud;
            let w = 2.0 * std::f64::consts::PI * freq / fs;
            for i in 0..sps {
                phase += w;
                let idx = start + k * sps + i;
                if idx < out.len() {
                    out[idx] = (phase.sin() * 0.35) as f32;
                }
            }
        }
        out
    }

    fn encode_fst4w_tones(payload: &[u8; 7]) -> Vec<u8> {
        let rows = fst4w_rows();
        let mut msg = [0u8; 74];
        for i in 0..50 {
            msg[i] = (payload[i / 8] >> (7 - i % 8)) & 1;
        }
        let crc = crc24(&msg);
        for i in 0..24 {
            msg[50 + i] = ((crc >> (23 - i)) & 1) as u8;
        }
        let cw = encode240_74(&msg, &rows);
        let mut data_tones = Vec::with_capacity(120);
        for i in 0..120 {
            let first = cw[2 * i];
            let second = cw[2 * i + 1];
            let binary = 2 * first + second;
            data_tones.push(binary ^ (binary >> 1));
        }
        let mut tones = vec![0u8; NSYM];
        let mut di = 0usize;
        for pos in 0..NSYM {
            let sync_val = if pos < 8 {
                Some(SYNC1[pos])
            } else if (38..46).contains(&pos) {
                Some(SYNC2[pos - 38])
            } else if (76..84).contains(&pos) {
                Some(SYNC1[pos - 76])
            } else if (114..122).contains(&pos) {
                Some(SYNC2[pos - 114])
            } else if pos >= 152 {
                Some(SYNC1[pos - 152])
            } else {
                None
            };
            if let Some(s) = sync_val {
                tones[pos] = s;
            } else {
                tones[pos] = data_tones[di];
                di += 1;
            }
        }
        tones
    }

    #[test]
    fn codeword_satisfies_parity_and_crc() {
        let rows = fst4_rows();
        let checks = bp_checks();
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let mut msg = [0u8; 101];
        for i in 0..77 {
            msg[i] = ((payload[i / 8] >> (7 - i % 8)) & 1) ^ FST4_RVEC[i];
        }
        let crc = crc24(&msg);
        for i in 0..24 {
            msg[77 + i] = ((crc >> (23 - i)) & 1) as u8;
        }
        let cw = encode240_101(&msg, &rows);
        assert!(syndrome_ok(&cw, &checks));
        assert_eq!(crc24(&cw[..101]), 0);
    }

    #[test]
    fn decodes_synthetic_fst4_15_burst() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let audio = synth(&tones, 12_000.0, 1000.0, 0.5, Fst4Period::T15, 15.0);
        let msgs = decode_fst4(&audio, 12_000.0, &Fst4Config::default());
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "{msgs:?}"
        );
        let m = msgs
            .iter()
            .find(|m| m.message == "K1ABC W9XYZ EN37")
            .unwrap();
        assert!((m.freq_hz - 1000.0).abs() < 2.0, "freq {}", m.freq_hz);
    }

    #[test]
    fn decodes_synthetic_fst4_15_at_48k() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let tones = encode_tones(&payload);
        let audio = synth(&tones, 48_000.0, 1500.0, 0.5, Fst4Period::T15, 15.0);
        let msgs = decode_fst4(&audio, 48_000.0, &Fst4Config::default());
        assert!(
            msgs.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "{msgs:?}"
        );
    }

    #[test]
    fn decodes_synthetic_fst4_30_burst() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let audio = synth(&tones, 12_000.0, 900.0, 0.5, Fst4Period::T30, 30.0);
        let cfg = Fst4Config {
            period: Fst4Period::T30,
            ..Fst4Config::default()
        };
        let msgs = decode_fst4(&audio, 12_000.0, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "{msgs:?}"
        );
    }

    #[test]
    fn decodes_synthetic_fst4_900_burst() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let audio = synth(&tones, 12_000.0, 1000.0, 0.5, Fst4Period::T900, 900.0);
        let cfg = Fst4Config {
            period: Fst4Period::T900,
            ..Fst4Config::default()
        };
        let msgs = decode_fst4(&audio, 12_000.0, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "{msgs:?}"
        );
    }

    #[test]
    fn decodes_synthetic_fst4w_burst() {
        let payload = crate::wspr::pack_wspr("K1ABC", "FN42", 33).expect("pack wspr");
        let rows = fst4w_rows();
        let checks = bp_checks_fst4w();
        let mut msg = [0u8; 74];
        for i in 0..50 {
            msg[i] = (payload[i / 8] >> (7 - i % 8)) & 1;
        }
        let crc = crc24(&msg);
        for i in 0..24 {
            msg[50 + i] = ((crc >> (23 - i)) & 1) as u8;
        }
        let cw = encode240_74(&msg, &rows);
        assert!(syndrome_ok(&cw, &checks));
        assert_eq!(crc24(&cw[..74]), 0);

        let tones = encode_fst4w_tones(&payload);
        let audio = synth(&tones, 12_000.0, 1100.0, 0.5, Fst4Period::T30, 30.0);
        let cfg = Fst4Config {
            period: Fst4Period::T30,
            mode: Fst4Mode::Fst4w,
            ..Fst4Config::default()
        };
        let msgs = decode_fst4(&audio, 12_000.0, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC FN42 33"),
            "{msgs:?}"
        );
    }

    #[test]
    fn resampler_rejects_out_of_band_aliases() {
        let fs = 48_000.0;
        let audio: Vec<f32> = (0..48_000)
            .map(|i| (2.0 * std::f32::consts::PI * 10_000.0 * i as f32 / fs as f32).sin())
            .collect();
        let out = resample_to_12k(&audio, fs);
        let rms = (out.iter().map(|x| x * x).sum::<f32>() / out.len() as f32).sqrt();
        assert!(rms < 0.15, "out-of-band tone aliased with rms {rms}");
    }
}
