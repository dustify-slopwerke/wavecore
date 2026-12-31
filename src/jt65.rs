//! JT65 decoder and tone encoder (65-tone, 126-symbol weak-signal mode).
//!
//! JT65 uses 126 channel symbols at 11025/4096 = 2.692 baud: 63 sync symbols
//! at tone 0 according to a fixed pseudo-random pattern and 63 data symbols
//! carrying tones 2..65.  The 63 data symbols are the Reed-Solomon RS(63,12)
//! codeword over GF(64), interleaved in a 7x9 array and Gray coded.

use crate::ft8::fft;
use crate::jt9_msg::{pack_jt9_message, unpack_jt9_words};
use crate::rs_gf::RsGf;

const FS: f64 = 11_025.0;
const NSYM: usize = 126;
const NDATA: usize = 63;
#[cfg(test)]
const TONE_SPACING: f64 = FS / 4096.0;

const NPRC: [u8; NSYM] = [
    1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1,
    1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1,
    0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0,
    1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jt65Submode {
    A,
    B,
    C,
}

impl Jt65Submode {
    pub fn nsps(self) -> usize {
        match self {
            Self::A => 4096,
            Self::B => 2048,
            Self::C => 1024,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Jt65Config {
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub search_start_s: f64,
    pub search_end_s: f64,
    pub submode: Jt65Submode,
}

impl Default for Jt65Config {
    fn default() -> Self {
        Self {
            freq_min_hz: 200.0,
            freq_max_hz: 2800.0,
            search_start_s: 0.0,
            search_end_s: 3.0,
            submode: Jt65Submode::A,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Jt65Message {
    /// Start time of the transmission relative to the supplied audio.
    pub time_s: f64,
    /// Frequency of the sync tone (tone 0), Hz.
    pub freq_hz: f64,
    pub message: String,
    pub sync: f32,
    /// The 12 packed 6-bit message symbols.
    pub payload: [u8; 12],
}

fn rs_jt65() -> RsGf {
    // GF(64), primitive polynomial x^6 + x + 1 (0x43), roots alpha^3..alpha^53.
    RsGf::new(6, 0x43, 3, 51)
}

fn gray_encode(n: u8) -> u8 {
    (n ^ (n >> 1)) & 0x3f
}

fn gray_decode(mut n: u8) -> u8 {
    n &= 0x3f;
    let mut sh = 1u32;
    loop {
        let nn = (n as u32) >> sh;
        if nn == 0 {
            break;
        }
        n ^= nn as u8;
        sh <<= 1;
        if sh >= 8 {
            break;
        }
    }
    n
}

fn interleave63(d: &[u8; NDATA]) -> [u8; NDATA] {
    let mut out = [0u8; NDATA];
    for p in 0..NDATA {
        let i = p % 7;
        let j = p / 7;
        let q = j + 9 * i;
        out[q] = d[p];
    }
    out
}

fn deinterleave63(d: &[u8; NDATA]) -> [u8; NDATA] {
    let mut out = [0u8; NDATA];
    for p in 0..NDATA {
        let i = p % 7;
        let j = p / 7;
        let q = j + 9 * i;
        out[p] = d[q];
    }
    out
}

fn rs_encode_jt65(dgen: &[u8; 12], rs: &RsGf) -> [u8; NDATA] {
    let mut data_rev = [0u8; 12];
    for i in 0..12 {
        data_rev[i] = dgen[11 - i];
    }
    let parity = rs.encode(&data_rev);
    let mut sent = [0u8; NDATA];
    for j in 0..51 {
        sent[j] = parity[50 - j];
    }
    sent[51..63].copy_from_slice(dgen);
    sent
}

fn rs_decode_jt65(sent: &[u8; NDATA], rs: &RsGf) -> Option<[u8; 12]> {
    let mut block = [0u8; NDATA];
    for i in 0..12 {
        block[i] = sent[62 - i];
    }
    for j in 0..51 {
        block[12 + j] = sent[50 - j];
    }
    rs.decode(&mut block)?;
    let mut dgen = [0u8; 12];
    for i in 0..12 {
        dgen[i] = block[11 - i];
    }
    Some(dgen)
}

/// Encode a JT65 message to its 126 channel tones (0 sync, 2..65 data).
pub fn encode_jt65_tones(message: &str) -> Option<Vec<u8>> {
    encode_jt65_tones_internal(message, false)
}

fn encode_jt65_tones_internal(message: &str, inverted: bool) -> Option<Vec<u8>> {
    let dgen = pack_jt9_message(message)?;
    let rs = rs_jt65();
    let sent = rs_encode_jt65(&dgen, &rs);
    let inter = interleave63(&sent);
    let gray: [u8; NDATA] = inter.map(gray_encode);
    let mut tones = vec![0u8; NSYM];
    let data_code = if inverted { 1u8 } else { 0u8 };
    let mut k = 0usize;
    for j in 0..NSYM {
        if NPRC[j] == data_code {
            tones[j] = gray[k] + 2;
            k += 1;
        } else {
            tones[j] = 0;
        }
    }
    if k != NDATA {
        return None;
    }
    Some(tones)
}

fn resample_to_11025(input: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - FS).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = FS / sample_rate;
    let out_len = (input.len() as f64 * ratio).floor() as usize;
    let n = input.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let idx = pos.floor() as isize;
        let frac = pos - idx as f64;
        let get = |k: isize| -> f64 {
            if n == 0 {
                0.0
            } else if k < 0 {
                input[0] as f64
            } else if k >= n {
                input[(n - 1) as usize] as f64
            } else {
                input[k as usize] as f64
            }
        };
        let p0 = get(idx - 1);
        let p1 = get(idx);
        let p2 = get(idx + 1);
        let p3 = get(idx + 2);
        let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
        let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let c = -0.5 * p0 + 0.5 * p2;
        out.push((((a * frac + b) * frac + c) * frac + p1) as f32);
    }
    out
}

/// Find the strongest narrowband tone (the sync tone at f0) in the slot.
fn find_sync_frequency(audio: &[f32], config: &Jt65Config) -> Option<f64> {
    let cap = (24.5 * FS) as usize;
    let slice_len = audio.len().min(cap);
    if slice_len < 4096 {
        return None;
    }
    let n = slice_len.next_power_of_two();
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    re[..slice_len].copy_from_slice(&audio[..slice_len]);
    fft(&mut re, &mut im);
    let df = FS / n as f64;
    let bmin = ((config.freq_min_hz.max(50.0) / df).floor() as usize).max(1);
    let bmax = ((config.freq_max_hz / df).ceil() as usize).min(n / 2 - 1);
    if bmax <= bmin {
        return None;
    }
    let power =
        |k: usize| -> f64 { (re[k] as f64) * (re[k] as f64) + (im[k] as f64) * (im[k] as f64) };
    let mut best_bin = bmin;
    let mut best_pow = -1.0f64;
    for k in bmin..=bmax {
        let p = power(k);
        if p > best_pow {
            best_pow = p;
            best_bin = k;
        }
    }
    if best_pow <= 0.0 {
        return None;
    }
    let mut delta = 0.0f64;
    if best_bin > bmin && best_bin < bmax {
        let y0 = power(best_bin - 1).sqrt();
        let y1 = power(best_bin).sqrt();
        let y2 = power(best_bin + 1).sqrt();
        let den = y0 - 2.0 * y1 + y2;
        if den.abs() > 1e-12 {
            delta = (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5);
        }
    }
    Some((best_bin as f64 + delta) * df)
}

fn find_shorthand_pair(audio: &[f32], config: &Jt65Config) -> Option<(f64, u8)> {
    let slice_len = audio.len().min((20.0 * FS) as usize);
    if slice_len < 4096 {
        return None;
    }
    let n = slice_len.next_power_of_two();
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    for i in 0..slice_len {
        let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / slice_len as f32).cos();
        re[i] = audio[i] * w;
    }
    fft(&mut re, &mut im);
    let df = FS / n as f64;
    let bmin = ((config.freq_min_hz.max(50.0) / df).floor() as usize).max(1);
    let bmax = (((config.freq_max_hz + 120.0) / df).ceil() as usize).min(n / 2 - 2);
    if bmax <= bmin {
        return None;
    }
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
        if sel.iter().any(|&g| (g - f).abs() < 1.5) {
            continue;
        }
        sel.push(f);
        if sel.len() >= 16 {
            break;
        }
    }
    let mut best: Option<(f64, u8, f64)> = None;
    for &p in &sel {
        for nspecial in 2..=4u8 {
            let spacing = FS / config.submode.nsps() as f64;
            let delta = 10.0 * nspecial as f64 * spacing;
            if let Some(&q) = sel
                .iter()
                .find(|&&q| (q - p - delta).abs() < 1.5 || (q - p + delta).abs() < 1.5)
            {
                let low = p.min(q);
                let score = (q - p).abs();
                if best.as_ref().is_none_or(|(_, _, s)| score < *s) {
                    best = Some((low, nspecial, score));
                }
            }
        }
    }
    best.map(|(f, n, _)| (f, n))
}

fn prefix_single_tone(audio: &[f32], freq: f64) -> Vec<[f32; 2]> {
    let n = audio.len();
    let mut out = vec![[0.0f32; 2]; n + 1];
    let w = 2.0 * std::f64::consts::PI * freq / FS;
    let (sw, cw) = w.sin_cos();
    let mut c = 1.0f64;
    let mut s = 0.0f64;
    let mut ar = 0.0f64;
    let mut ai = 0.0f64;
    for i in 0..n {
        let x = audio[i] as f64;
        ar += x * c;
        ai -= x * s;
        out[i + 1] = [ar as f32, ai as f32];
        let nc = c * cw - s * sw;
        let ns = s * cw + c * sw;
        c = nc;
        s = ns;
    }
    out
}

fn window_energy(pre: &[[f32; 2]], a: usize, len: usize) -> f64 {
    let dr = (pre[a + len][0] - pre[a][0]) as f64;
    let di = (pre[a + len][1] - pre[a][1]) as f64;
    dr * dr + di * di
}

fn shorthand_score(pre_lo: &[[f32; 2]], pre_hi: &[[f32; 2]], t0: usize, nsps: usize) -> f64 {
    const BLOCKS: usize = 31;
    let block_len = 4 * nsps;
    let mut score = 0.0f64;
    for g in 0..BLOCKS {
        let a = t0 + g * block_len;
        if a + block_len >= pre_lo.len() || a + block_len >= pre_hi.len() {
            return f64::NEG_INFINITY;
        }
        let elo = window_energy(pre_lo, a, block_len);
        let ehi = window_energy(pre_hi, a, block_len);
        let norm = elo + ehi + 1e-12;
        let diff = (elo - ehi) / norm;
        score += if g % 2 == 0 { diff } else { -diff };
    }
    score
}

fn detect_jt65_shorthand(
    audio: &[f32],
    config: &Jt65Config,
    start_min: usize,
    start_max: usize,
) -> Option<Jt65Message> {
    let (f_low, nspecial) = find_shorthand_pair(audio, config)?;
    let nsps = config.submode.nsps();
    let spacing = FS / nsps as f64;
    let f_high = f_low + 10.0 * nspecial as f64 * spacing;
    let pre_lo = prefix_single_tone(audio, f_low);
    let pre_hi = prefix_single_tone(audio, f_high);
    let block_len = 4 * nsps;
    let blocks_len = 31 * block_len;
    if audio.len() <= blocks_len {
        return None;
    }
    let max_t0 = audio.len() - blocks_len;
    let start_max = start_max.min(max_t0);
    if start_max < start_min {
        return None;
    }
    let mut best_score = f64::NEG_INFINITY;
    let mut best_t0 = start_min;
    let step = 128usize;
    let mut t0 = start_min;
    while t0 <= start_max {
        let s = shorthand_score(&pre_lo, &pre_hi, t0, nsps);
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
        let s = shorthand_score(&pre_lo, &pre_hi, fine, nsps);
        if s > best_score {
            best_score = s;
            best_t0 = fine;
        }
        fine += 8;
    }
    let lo2 = best_t0.saturating_sub(8);
    let hi2 = (best_t0 + 8).min(start_max);
    for t in lo2..=hi2 {
        let s = shorthand_score(&pre_lo, &pre_hi, t, nsps);
        if s > best_score {
            best_score = s;
            best_t0 = t;
        }
    }
    if best_score < 18.0 {
        return None;
    }
    let message = match nspecial {
        2 => "RO",
        3 => "RRR",
        _ => "73",
    };
    Some(Jt65Message {
        time_s: best_t0 as f64 / FS,
        freq_hz: f_low,
        message: message.to_string(),
        sync: best_score as f32,
        payload: [0u8; 12],
    })
}

/// Decode JT65 transmissions in an audio buffer (typically one 60 s slot).
fn decode_jt65_normal(samples: &[f32], sample_rate: f64, config: &Jt65Config) -> Vec<Jt65Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_11025(samples, sample_rate);
    let nsps = config.submode.nsps();
    let frame_len = NSYM * nsps;
    if audio.len() <= frame_len {
        return Vec::new();
    }
    let Some(f0) = find_sync_frequency(&audio, config) else {
        return Vec::new();
    };

    // Mix down to baseband at f0.
    let w = 2.0 * std::f64::consts::PI * f0 / FS;
    let (sw, cw) = w.sin_cos();
    let mut c = 1.0f64;
    let mut s = 0.0f64;
    let n = audio.len();
    let mut zr = vec![0.0f32; n];
    let mut zi = vec![0.0f32; n];
    for i in 0..n {
        let x = audio[i] as f64;
        zr[i] = (x * c) as f32;
        zi[i] = (-x * s) as f32;
        let nc = c * cw - s * sw;
        let ns = s * cw + c * sw;
        c = nc;
        s = ns;
    }
    // Prefix sums for O(1) rectangular window integrals of the sync tone.
    let mut pre_r = vec![0.0f64; n + 1];
    let mut pre_i = vec![0.0f64; n + 1];
    let mut sr = 0.0f64;
    let mut si = 0.0f64;
    for i in 0..n {
        sr += zr[i] as f64;
        si += zi[i] as f64;
        pre_r[i + 1] = sr;
        pre_i[i + 1] = si;
    }

    let start_min = ((config.search_start_s.max(0.0) * FS) as usize).min(n);
    let max_t0 = n.saturating_sub(frame_len);
    let start_max = ((config.search_end_s.max(0.0) * FS) as usize).min(max_t0);
    if start_max < start_min {
        return Vec::new();
    }
    let mut best_t0 = start_min;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_inv_t0 = start_min;
    let mut best_inv_score = f64::NEG_INFINITY;
    for t0 in start_min..=start_max {
        let mut score = 0.0f64;
        let mut inv_score = 0.0f64;
        for (j, &p) in NPRC.iter().enumerate() {
            let a = t0 + j * nsps;
            let b = a + nsps;
            if b > n {
                break;
            }
            let wr = pre_r[b] - pre_r[a];
            let wi = pre_i[b] - pre_i[a];
            let energy = wr * wr + wi * wi;
            if p == 1 {
                score += energy;
            } else {
                inv_score += energy;
            }
        }
        if score > best_score {
            best_score = score;
            best_t0 = t0;
        }
        if inv_score > best_inv_score {
            best_inv_score = inv_score;
            best_inv_t0 = t0;
        }
    }
    let inverted = best_inv_score > best_score;
    if inverted {
        best_score = best_inv_score;
        best_t0 = best_inv_t0;
    }
    if !best_score.is_finite() || best_score <= 0.0 {
        return Vec::new();
    }

    // Demodulate the 63 data symbols by nsps-point FFT (bins are tone indices).
    let mut sent_gray = [0u8; NDATA];
    let mut k = 0usize;
    let mut re = vec![0.0f32; nsps];
    let mut im = vec![0.0f32; nsps];
    let data_code = if inverted { 1u8 } else { 0u8 };
    for (j, &p) in NPRC.iter().enumerate() {
        if p != data_code {
            continue;
        }
        let a = best_t0 + j * nsps;
        if a + nsps > n {
            return Vec::new();
        }
        re.copy_from_slice(&zr[a..a + nsps]);
        im.copy_from_slice(&zi[a..a + nsps]);
        fft(&mut re, &mut im);
        let mut best_tone = 2usize;
        let mut best_pow = -1.0f32;
        for tone in 2..=65 {
            let p = re[tone] * re[tone] + im[tone] * im[tone];
            if p > best_pow {
                best_pow = p;
                best_tone = tone;
            }
        }
        sent_gray[k] = (best_tone - 2) as u8;
        k += 1;
    }
    if k != NDATA {
        return Vec::new();
    }
    let sent: [u8; NDATA] = sent_gray.map(gray_decode);
    let inter = deinterleave63(&sent);
    let rs = rs_jt65();
    let Some(dgen) = rs_decode_jt65(&inter, &rs) else {
        return Vec::new();
    };
    let Some(message) = unpack_jt9_words(&dgen) else {
        return Vec::new();
    };
    if message.is_empty() {
        return Vec::new();
    }
    let message = if inverted {
        format!("{message} OOO")
    } else {
        message
    };
    let total_power: f64 = zr.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
        + zi.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
    let sync = if total_power > 0.0 {
        (best_score / total_power).sqrt() as f32
    } else {
        0.0
    };
    vec![Jt65Message {
        time_s: best_t0 as f64 / FS,
        freq_hz: f0,
        message,
        sync,
        payload: dgen,
    }]
}

pub fn decode_jt65(samples: &[f32], sample_rate: f64, config: &Jt65Config) -> Vec<Jt65Message> {
    let mut out = decode_jt65_normal(samples, sample_rate, config);
    if !out.is_empty() {
        return out;
    }
    if samples.is_empty() || sample_rate <= 0.0 {
        return out;
    }
    let audio = resample_to_11025(samples, sample_rate);
    let start_min = ((config.search_start_s.max(0.0) * FS) as usize).min(audio.len());
    let start_max = ((config.search_end_s.max(0.0) * FS) as usize).min(audio.len());
    if let Some(sh) = detect_jt65_shorthand(&audio, config, start_min, start_max) {
        out.push(sh);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(tones: &[u8], fs: f64, f0: f64, lead_s: f64) -> Vec<f32> {
        synth_multi(tones, fs, f0, lead_s, 1)
    }

    fn synth_multi(tones: &[u8], fs: f64, f0: f64, lead_s: f64, mult: usize) -> Vec<f32> {
        let baud = TONE_SPACING * mult as f64;
        let sps = fs / baud;
        let total = (60.0 * fs) as usize;
        let mut audio = vec![0.0f32; total];
        let start = (lead_s * fs) as usize;
        let mut phase = 0.0f64;
        for i in 0..total.saturating_sub(start) {
            let isym = (i as f64 / sps).floor() as usize;
            if isym >= NSYM {
                break;
            }
            let freq = f0 + tones[isym] as f64 * baud;
            phase += 2.0 * std::f64::consts::PI * freq / fs;
            if phase > 2.0 * std::f64::consts::PI {
                phase -= 2.0 * std::f64::consts::PI;
            }
            audio[start + i] = (phase.sin() * 0.3) as f32;
        }
        audio
    }

    #[test]
    fn rs_roundtrip_and_correction() {
        let rs = rs_jt65();
        let dgen = pack_jt9_message("K1ABC W9XYZ EN37").unwrap();
        let sent = rs_encode_jt65(&dgen, &rs);
        let decoded = rs_decode_jt65(&sent, &rs).unwrap();
        assert_eq!(decoded, dgen);
        // Corrupt several symbol errors; RS(63,12) corrects up to 25.
        let mut bad = sent;
        for &p in &[0usize, 7, 20, 40, 62] {
            bad[p] ^= 0x15;
        }
        let decoded = rs_decode_jt65(&bad, &rs).unwrap();
        assert_eq!(decoded, dgen);
    }

    #[test]
    fn interleave_roundtrip() {
        let mut x = [0u8; NDATA];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i * 7 + 3) as u8 % 64;
        }
        let y = interleave63(&x);
        let z = deinterleave63(&y);
        assert_eq!(x, z);
        assert_ne!(x, y);
    }

    #[test]
    fn gray_roundtrip() {
        for v in 0u8..64 {
            assert_eq!(gray_decode(gray_encode(v)), v);
        }
    }

    #[test]
    fn decodes_synthetic_jt65_frame() {
        let tones = encode_jt65_tones("K1ABC W9XYZ EN37").expect("encode");
        let fs = 12_000.0;
        let audio = synth(&tones, fs, 1400.0, 1.0);
        let config = Jt65Config::default();
        let msgs = decode_jt65(&audio, fs, &config);
        assert_eq!(msgs.len(), 1, "decoded: {msgs:?}");
        assert_eq!(msgs[0].message, "K1ABC W9XYZ EN37");
        assert!(
            (msgs[0].freq_hz - 1400.0).abs() < 1.0,
            "freq {}",
            msgs[0].freq_hz
        );
        assert!(
            (msgs[0].time_s - 1.0).abs() < 0.05,
            "time {}",
            msgs[0].time_s
        );
    }

    #[test]
    fn decodes_synthetic_jt65_at_48k() {
        let tones = encode_jt65_tones("CQ K1ABC FN20").expect("encode");
        let fs = 48_000.0;
        let audio = synth(&tones, fs, 1200.0, 1.0);
        let config = Jt65Config::default();
        let msgs = decode_jt65(&audio, fs, &config);
        assert_eq!(msgs.len(), 1, "decoded: {msgs:?}");
        assert_eq!(msgs[0].message, "CQ K1ABC FN20");
        assert!(
            (msgs[0].freq_hz - 1200.0).abs() < 1.0,
            "freq {}",
            msgs[0].freq_hz
        );
    }

    #[test]
    fn decodes_synthetic_jt65_ooo() {
        let tones = encode_jt65_tones_internal("K1ABC W9XYZ OOO", true).expect("encode");
        let fs = 12_000.0;
        let audio = synth(&tones, fs, 1400.0, 1.0);
        let config = Jt65Config::default();
        let msgs = decode_jt65(&audio, fs, &config);
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ OOO"),
            "decoded: {msgs:?}"
        );
    }

    #[test]
    fn decodes_synthetic_jt65_shorthand() {
        let fs = 12_000.0;
        for (nspecial, msg) in [(2u8, "RO"), (3, "RRR"), (4, "73")] {
            let mut tones = vec![0u8; NSYM];
            for i in (0..NSYM).step_by(4) {
                let block = i / 4;
                let tone = if block % 2 == 0 { 0 } else { 10 * nspecial };
                for j in i..(i + 4).min(NSYM) {
                    tones[j] = tone;
                }
            }
            let audio = synth(&tones, fs, 1400.0, 1.0);
            let config = Jt65Config::default();
            let msgs = decode_jt65(&audio, fs, &config);
            assert!(msgs.iter().any(|m| m.message == msg), "{msg}: {msgs:?}");
        }
    }

    #[test]
    fn decodes_jt65b_and_jt65c_submodes() {
        let tones = encode_jt65_tones("K1ABC W9XYZ EN37").expect("encode");
        for (submode, mult) in [(Jt65Submode::B, 2usize), (Jt65Submode::C, 4)] {
            let audio = synth_multi(&tones, 11_025.0, 1000.0, 0.5, mult);
            let config = Jt65Config {
                submode,
                ..Jt65Config::default()
            };
            let msgs = decode_jt65(&audio, 11_025.0, &config);
            assert!(
                msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
                "{submode:?}: {msgs:?}"
            );
        }
    }
}
