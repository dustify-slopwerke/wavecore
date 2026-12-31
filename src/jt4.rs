//! JT4A decoder and encoder (4-FSK, 4.375 baud, K=32 convolutional FEC).
//!
//! JT4 uses 206 channel symbols at 4.375 baud; each symbol carries one
//! convolutional-coded bit on one of four tones (tone spacing 4.375 Hz for
//! submode A).  The K=32 rate-1/2 code uses the same Layland-Lushbaugh
//! polynomials as JT9, with 72-bit legacy message packing and a fixed
//! pseudo-random parity pattern selecting which tone pair is active.

use crate::ft8::fft;
use crate::jt9::fano_decode_206;
use crate::jt9_msg::{pack_jt9_message, unpack_jt9_words};

const FS: f64 = 8960.0; // 2048 samples per 4.375-baud symbol
const SYMBOL_SAMPLES: usize = 2048;
const NSYM: usize = 206;
const BAUD: f64 = FS / SYMBOL_SAMPLES as f64; // 4.375 Hz
const POLY1: u32 = 0xf2d0_5351;
const POLY2: u32 = 0xe461_3c47;

const MET4_XX0: [f32; 256] = [
    1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000,
    1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000,
    1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000,
    1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 0.988, 1.000, 0.991, 0.993,
    1.000, 0.995, 1.000, 0.991, 1.000, 0.991, 0.992, 0.991, 0.990, 0.990, 0.992, 0.996, 0.990,
    0.994, 0.993, 0.991, 0.992, 0.989, 0.991, 0.987, 0.985, 0.989, 0.984, 0.983, 0.979, 0.977,
    0.971, 0.975, 0.974, 0.970, 0.970, 0.970, 0.967, 0.962, 0.960, 0.957, 0.956, 0.953, 0.942,
    0.946, 0.937, 0.933, 0.929, 0.920, 0.917, 0.911, 0.903, 0.895, 0.884, 0.877, 0.869, 0.858,
    0.846, 0.834, 0.821, 0.806, 0.790, 0.775, 0.755, 0.737, 0.713, 0.691, 0.667, 0.640, 0.612,
    0.581, 0.548, 0.510, 0.472, 0.425, 0.378, 0.328, 0.274, 0.212, 0.146, 0.075, 0.000, -0.079,
    -0.163, -0.249, -0.338, -0.425, -0.514, -0.606, -0.706, -0.796, -0.895, -0.987, -1.084, -1.181,
    -1.280, -1.376, -1.473, -1.587, -1.678, -1.790, -1.882, -1.992, -2.096, -2.201, -2.301, -2.411,
    -2.531, -2.608, -2.690, -2.829, -2.939, -3.058, -3.164, -3.212, -3.377, -3.463, -3.550, -3.768,
    -3.677, -3.975, -4.062, -4.098, -4.186, -4.261, -4.472, -4.621, -4.623, -4.608, -4.822, -4.870,
    -4.652, -4.954, -5.108, -5.377, -5.544, -5.995, -5.632, -5.826, -6.304, -6.002, -6.559, -6.369,
    -6.658, -7.016, -6.184, -7.332, -6.534, -6.152, -6.113, -6.288, -6.426, -6.313, -9.966, -6.371,
    -9.966, -7.055, -9.966, -6.629, -6.313, -9.966, -5.858, -9.966, -9.966, -9.966, -9.966, -9.966,
    -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966,
    -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966,
    -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966, -9.966,
    -9.966, -9.966, -9.966, -9.966, -9.966, -9.966,
];

const NPR: [u8; 207] = [
    0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1,
    0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0,
    1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0,
    1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0,
    1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0,
    0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1,
];

#[derive(Clone, Debug)]
pub struct Jt4Config {
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub search_start_s: f64,
    pub search_end_s: f64,
    /// JT4 submode tone-spacing multiplier: A=1, B=2, C=4, D=9, E=18.
    pub mode: u8,
}

impl Default for Jt4Config {
    fn default() -> Self {
        Self {
            freq_min_hz: 200.0,
            freq_max_hz: 2800.0,
            search_start_s: 0.0,
            search_end_s: 3.0,
            mode: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Jt4Message {
    pub time_s: f64,
    pub freq_hz: f64,
    pub message: String,
    pub sync: f32,
    pub payload: [u8; 9],
    /// Per-message SNR estimate in a 2500 Hz noise bandwidth (dB).
    pub snr_db: f32,
}

fn parity(v: u32) -> u8 {
    (v.count_ones() & 1) as u8
}

fn interleave4_indices() -> [usize; NSYM] {
    let mut out = [0usize; NSYM];
    let mut k = 0usize;
    for i in 0..256usize {
        let n = (i as u8).reverse_bits() as usize;
        if n <= 205 {
            out[k] = n;
            k += 1;
        }
    }
    out
}

fn encode_bytes(message: &[u8; 9]) -> [u8; 206] {
    let mut state = 0u32;
    let mut out = [0u8; 206];
    let mut k = 0usize;
    'outer: for byte_index in 0..13usize {
        let byte = if byte_index < 9 {
            message[byte_index]
        } else {
            0
        };
        for bit in (0..8).rev() {
            state = (state << 1) | (((byte >> bit) & 1) as u32);
            let p1 = parity(state & POLY1);
            let p2 = parity(state & POLY2);
            if k < NSYM {
                out[k] = p1;
                k += 1;
            }
            if k < NSYM {
                out[k] = p2;
                k += 1;
            }
            if k >= NSYM {
                break 'outer;
            }
        }
    }
    out
}

/// Encode a JT4A message into 206 tones (values 0..3).
pub fn encode_jt4_tones(message: &str) -> Option<Vec<u8>> {
    encode_jt4_tones_internal(message, false)
}

fn encode_jt4_tones_internal(message: &str, inverted_sync: bool) -> Option<Vec<u8>> {
    let words = pack_jt9_message(message)?;
    let mut msg_bytes = [0u8; 9];
    let mut bitpos = 0usize;
    for &w in &words {
        for bit in (0..6).rev() {
            if (w >> bit) & 1 != 0 {
                msg_bytes[bitpos / 8] |= 0x80 >> (bitpos % 8);
            }
            bitpos += 1;
        }
    }
    let encoded = encode_bytes(&msg_bytes);
    let j0 = interleave4_indices();
    let mut inter = [0u8; NSYM];
    for i in 0..NSYM {
        inter[j0[i]] = encoded[i];
    }
    let mut tones = vec![0u8; NSYM];
    for i in 0..NSYM {
        let sync = if inverted_sync {
            1 - NPR[i + 1]
        } else {
            NPR[i + 1]
        };
        tones[i] = 2 * inter[i] + sync;
    }
    Some(tones)
}

fn resample_to_jt4(input: &[f32], sample_rate: f64) -> Vec<f32> {
    crate::ft8::resample_to(input, sample_rate, FS, 4_000.0)
}

fn find_candidate_freqs(audio: &[f32], config: &Jt4Config) -> Vec<f64> {
    let slice_len = audio.len().min((20.0 * FS) as usize);
    if slice_len < 4096 {
        return Vec::new();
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
    let bmax = (((config.freq_max_hz + 16.0) / df).ceil() as usize).min(n / 2 - 2);
    if bmax <= bmin {
        return Vec::new();
    }
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for k in bmin..=bmax {
        let p = (re[k] as f64).powi(2) + (im[k] as f64).powi(2);
        let left = (re[k - 1] as f64).powi(2) + (im[k - 1] as f64).powi(2);
        let right = (re[k + 1] as f64).powi(2) + (im[k + 1] as f64).powi(2);
        if p >= left && p >= right {
            peaks.push((k as f64 * df, p));
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut selected: Vec<(f64, f64)> = Vec::new();
    let sep = (BAUD * config.mode.max(1) as f64 * 0.8).max(2.5);
    for (f, p) in peaks {
        if selected.iter().any(|(g, _)| (f - g).abs() < sep) {
            continue;
        }
        selected.push((f, p));
        if selected.len() >= 6 {
            break;
        }
    }
    let mut out: Vec<f64> = Vec::new();
    let mode = config.mode.max(1) as f64;
    for (fpeak, _) in selected {
        for tone in 0..4 {
            let f0 = fpeak - tone as f64 * mode * BAUD;
            if f0 < config.freq_min_hz - 1.0 || f0 > config.freq_max_hz + 1.0 {
                continue;
            }
            if out.iter().any(|&g| (g - f0).abs() < 0.8) {
                continue;
            }
            out.push(f0);
        }
    }
    out.truncate(10);
    out
}

struct TonePrefix {
    data: Vec<[f32; 8]>,
}

impl TonePrefix {
    fn new(audio: &[f32], f0: f64, mode: u8) -> Self {
        let n = audio.len();
        let mut data = vec![[0.0f32; 8]; n + 1];
        let mut acc = [0.0f64; 8];
        let mut phases = [(0.0f64, 0.0f64); 4];
        let mode = mode.max(1) as f64;
        for t in 0..4 {
            let w = 2.0 * std::f64::consts::PI * (f0 + t as f64 * mode * BAUD) / FS;
            phases[t] = w.sin_cos(); // (sin, cos)
        }
        let mut rot = [(1.0f64, 0.0f64); 4];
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
            let mut row = [0.0f32; 8];
            for k in 0..8 {
                row[k] = acc[k] as f32;
            }
            data[i + 1] = row;
        }
        Self { data }
    }

    #[inline]
    fn energies(&self, start: usize, len: usize) -> [f64; 4] {
        let a = &self.data[start];
        let b = &self.data[start + len];
        let mut e = [0.0f64; 4];
        for t in 0..4 {
            let dr = (b[t * 2] - a[t * 2]) as f64;
            let di = (b[t * 2 + 1] - a[t * 2 + 1]) as f64;
            e[t] = dr * dr + di * di;
        }
        e
    }
}

fn timing_score(pref: &TonePrefix, t0: usize, inverted: bool) -> f64 {
    let mut score = 0.0f64;
    for i in 0..NSYM {
        let a = t0 + i * SYMBOL_SAMPLES;
        if a + SYMBOL_SAMPLES > pref.data.len() - 1 {
            return f64::NEG_INFINITY;
        }
        let e = pref.energies(a, SYMBOL_SAMPLES);
        let base = NPR[i + 1] as usize;
        let sync = if inverted { 1 - base } else { base };
        score += e[sync] + e[2 + sync] - e[1 - sync] - e[3 - sync];
    }
    score
}

fn decode_at(pref: &TonePrefix, t0: usize, inverted: bool) -> Option<(String, [u8; 9], f32)> {
    let mut soft_raw = [0.0f64; NSYM];
    for i in 0..NSYM {
        let a = t0 + i * SYMBOL_SAMPLES;
        if a + SYMBOL_SAMPLES > pref.data.len() - 1 {
            return None;
        }
        let e = pref.energies(a, SYMBOL_SAMPLES);
        let base = NPR[i + 1] as usize;
        let sync = if inverted { 1 - base } else { base };
        soft_raw[i] = e[2 + sync] - e[sync];
    }
    let mean = soft_raw.iter().sum::<f64>() / NSYM as f64;
    let var = soft_raw
        .iter()
        .map(|&v| (v - mean) * (v - mean))
        .sum::<f64>()
        / (NSYM - 1) as f64;
    let rms = var.max(1e-18).sqrt();
    let j0 = interleave4_indices();
    let mut soft = [0i32; NSYM];
    for i in 0..NSYM {
        let v = 30.0 * (soft_raw[j0[i]] - mean) / rms;
        soft[i] = v.round().clamp(-127.0, 127.0) as i32;
    }
    let mut met = [0i32; 256];
    for i in 0..256usize {
        let xx = if i >= 160 {
            MET4_XX0[160] - (i - 160) as f32 * 6.822 / 65.3
        } else {
            MET4_XX0[i]
        };
        met[i] = (50.0 * (xx - 0.5)).round() as i32;
    }
    let metric = |s: i32, sent: u8| -> i32 {
        let sc = s.clamp(-127, 127);
        if sent == 0 {
            met[(sc + 128) as usize]
        } else {
            met[(-sc + 128) as usize]
        }
    };
    let bytes = fano_decode_206(&soft, metric)?;
    let mut words = [0u8; 12];
    let mut bit_idx = 0usize;
    for &byte in &bytes {
        for bit in 0..8 {
            if bit_idx >= 72 {
                break;
            }
            let b = (byte >> (7 - bit)) & 1;
            words[bit_idx / 6] = (words[bit_idx / 6] << 1) | b;
            bit_idx += 1;
        }
    }
    let message = unpack_jt9_words(&words)?;
    if message.is_empty() {
        return None;
    }
    Some((message, bytes, 0.0))
}

/// Decode JT4A transmissions in a 60 s audio buffer.
pub fn decode_jt4(samples: &[f32], sample_rate: f64, config: &Jt4Config) -> Vec<Jt4Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_jt4(samples, sample_rate);
    let frame_len = NSYM * SYMBOL_SAMPLES;
    if audio.len() <= frame_len {
        return Vec::new();
    }
    let candidates = find_candidate_freqs(&audio, config);
    if candidates.is_empty() {
        return Vec::new();
    }
    let start_min = (config.search_start_s.max(0.0) * FS) as usize;
    let max_t0 = audio.len().saturating_sub(frame_len);
    let start_max = ((config.search_end_s.max(0.0) * FS) as usize).min(max_t0);
    if start_max < start_min {
        return Vec::new();
    }
    let coarse_step = 96usize;
    let mut decoded: Vec<Jt4Message> = Vec::new();
    for f0 in candidates {
        let pref = TonePrefix::new(&audio, f0, config.mode);
        let mut best_norm = f64::NEG_INFINITY;
        let mut best_norm_t0 = start_min;
        let mut best_inv = f64::NEG_INFINITY;
        let mut best_inv_t0 = start_min;
        let mut t0 = start_min;
        while t0 <= start_max {
            let s = timing_score(&pref, t0, false);
            if s > best_norm {
                best_norm = s;
                best_norm_t0 = t0;
            }
            let si = -s;
            if si > best_inv {
                best_inv = si;
                best_inv_t0 = t0;
            }
            t0 += coarse_step;
        }
        let (inverted, mut best_score, mut best_t0) = if best_inv > best_norm {
            (true, best_inv, best_inv_t0)
        } else {
            (false, best_norm, best_norm_t0)
        };
        // Refine timing around the coarse peak.
        let lo = best_t0.saturating_sub(coarse_step);
        let hi = (best_t0 + coarse_step).min(start_max);
        let mut fine = lo;
        while fine <= hi {
            let s = timing_score(&pref, fine, inverted);
            if s > best_score {
                best_score = s;
                best_t0 = fine;
            }
            fine += 8;
        }
        let lo2 = best_t0.saturating_sub(8);
        let hi2 = (best_t0 + 8).min(start_max);
        for t in lo2..=hi2 {
            let s = timing_score(&pref, t, inverted);
            if s > best_score {
                best_score = s;
                best_t0 = t;
            }
        }
        if let Some((message, payload, _)) = decode_at(&pref, best_t0, inverted) {
            let channel_tones = encode_jt4_tones(&message);
            let mut sig_energy = 0.0f64;
            let mut noise_energy = 0.0f64;
            let mut count = 0usize;
            for i in 0..NSYM {
                let a = best_t0 + i * SYMBOL_SAMPLES;
                if a + SYMBOL_SAMPLES > pref.data.len() - 1 {
                    break;
                }
                let e = pref.energies(a, SYMBOL_SAMPLES);
                let base = NPR[i + 1] as usize;
                let sync = if inverted { 1 - base } else { base };
                let actual = if let Some(tones) = &channel_tones {
                    let inter = (tones.get(i).copied().unwrap_or(0) as usize) / 2;
                    (2 * inter + sync) & 3
                } else {
                    // Fall back to the active tone pair if the decoded text
                    // cannot be re-encoded for this unusual message form.
                    sync
                };
                let rest = (e.iter().sum::<f64>() - e[actual]) / 3.0;
                sig_energy += (e[actual] - rest).max(0.0);
                noise_energy += rest;
                count += 1;
            }
            let noise_energy = noise_energy.max(1e-18);
            let sig_energy = sig_energy.max(0.0);
            let _ = count;
            let ratio = (sig_energy / noise_energy) * (BAUD / 2500.0);
            let snr_db = (10.0 * ratio.max(1e-6).log10()) as f32;
            if !decoded.iter().any(|m| m.message == message) {
                decoded.push(Jt4Message {
                    time_s: best_t0 as f64 / FS,
                    freq_hz: f0,
                    message,
                    sync: best_score.max(0.0).sqrt() as f32,
                    payload,
                    snr_db,
                });
            }
        }
    }
    decoded
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_mode(tones: &[u8], fs: f64, f0: f64, lead_s: f64, mode: u8) -> Vec<f32> {
        let total = (60.0 * fs) as usize;
        let mut audio = vec![0.0f32; total];
        let start = (lead_s * fs) as usize;
        let sps = fs / BAUD;
        let mut phase = 0.0f64;
        for i in 0..total.saturating_sub(start) {
            let isym = (i as f64 / sps).floor() as usize;
            if isym >= NSYM {
                break;
            }
            let freq = f0 + tones[isym] as f64 * BAUD * mode as f64;
            phase += 2.0 * std::f64::consts::PI * freq / fs;
            if phase > 2.0 * std::f64::consts::PI {
                phase -= 2.0 * std::f64::consts::PI;
            }
            audio[start + i] = (phase.sin() * 0.3) as f32;
        }
        audio
    }

    fn synth(tones: &[u8], fs: f64, f0: f64, lead_s: f64) -> Vec<f32> {
        synth_mode(tones, fs, f0, lead_s, 1)
    }

    #[test]
    fn interleave_and_encode_roundtrip() {
        let j0 = interleave4_indices();
        let mut seen = [false; NSYM];
        for &v in &j0 {
            assert!(!seen[v]);
            seen[v] = true;
        }
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn decodes_synthetic_jt4a_frame() {
        let tones = encode_jt4_tones("K1ABC W9XYZ EN37").expect("encode");
        let audio = synth(&tones, 12_000.0, 1000.0, 1.0);
        let config = Jt4Config::default();
        let msgs = decode_jt4(&audio, 12_000.0, &config);
        assert!(!msgs.is_empty(), "no decode");
        let m = msgs.iter().find(|m| m.message == "K1ABC W9XYZ EN37");
        assert!(m.is_some(), "decoded: {msgs:?}");
        let m = m.unwrap();
        assert!((m.freq_hz - 1000.0).abs() < 2.0, "freq {}", m.freq_hz);
        assert!((m.time_s - 1.0).abs() < 0.05, "time {}", m.time_s);
    }

    #[test]
    fn decodes_synthetic_jt4a_at_48k() {
        let tones = encode_jt4_tones("CQ K1ABC FN20").expect("encode");
        let audio = synth(&tones, 48_000.0, 1500.0, 1.0);
        let config = Jt4Config::default();
        let msgs = decode_jt4(&audio, 48_000.0, &config);
        assert!(
            msgs.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "decoded: {msgs:?}"
        );
    }

    #[test]
    fn decodes_inverted_sync_and_submode_b() {
        let tones = encode_jt4_tones_internal("K1ABC W9XYZ EN37", true).unwrap();
        let audio = synth(&tones, 12_000.0, 1000.0, 1.0);
        let msgs = decode_jt4(&audio, 12_000.0, &Jt4Config::default());
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "inverted: {msgs:?}"
        );

        let tones = encode_jt4_tones("CQ K1ABC FN20").unwrap();
        let audio = synth_mode(&tones, 12_000.0, 1200.0, 1.0, 2);
        let cfg = Jt4Config {
            mode: 2,
            ..Jt4Config::default()
        };
        let msgs = decode_jt4(&audio, 12_000.0, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "mode B: {msgs:?}"
        );
    }

    #[test]
    fn resampler_rejects_out_of_band_aliases() {
        let fs = 48_000.0;
        let audio: Vec<f32> = (0..48_000)
            .map(|i| (2.0 * std::f32::consts::PI * 10_000.0 * i as f32 / fs as f32).sin())
            .collect();
        let out = resample_to_jt4(&audio, fs);
        let rms = (out.iter().map(|x| x * x).sum::<f32>() / out.len() as f32).sqrt();
        assert!(rms < 0.15, "out-of-band tone aliased with rms {rms}");
    }
}
