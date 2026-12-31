//! FSK441 meteor-scatter decoder and encoder.
//!
//! FSK441 is a 4-tone continuous-phase FSK mode at 441 baud with tones at
//! 882, 1323, 1764 and 2205 Hz (25 samples per dit at 11025 Hz).  Characters
//! are encoded as three base-4 dits from a 48-character alphabet; tone 3 is
//! absent at character-boundary positions, which provides framing sync.
//! Reception detects short meteor pings by comb energy across the four tones,
//! refines the frequency offset, recovers symbol timing from the envelope
//! cycle and decodes the captured ping text.

use crate::ft8::fft;

pub const SAMPLE_RATE: f64 = 11_025.0;
pub const BAUD: f64 = 441.0;
pub const NSPD: usize = 25;
pub const TONE_BASE: f64 = 882.0;
pub const TONE_STEP: f64 = 441.0;
pub const TONES: [f64; 4] = [882.0, 1323.0, 1764.0, 2205.0];
pub const CHARSET: &[u8; 48] = b" 123456789.,?/# $ABCD FGHIJKLMNOPQRSTUVWXY 0EZ*!";
const RING_LEN: usize = 22_050;
const SCAN_LEN: usize = 5_512;
const MAX_NDITS: usize = 441;
const MAX_MSG_CHARS: usize = 46;

#[derive(Clone, Debug)]
pub struct Fsk441Config {
    /// Ping detection threshold: comb peak / local median spectrum.
    pub threshold: f32,
    /// Frequency-offset search tolerance in Hz.
    pub df_tol_hz: f32,
}

impl Default for Fsk441Config {
    fn default() -> Self {
        Self {
            threshold: 2.1,
            df_tol_hz: 200.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Fsk441Message {
    pub time_s: f64,
    pub text: String,
    pub df_hz: f32,
    pub ccf_ratio: f32,
}

pub fn dits_to_char(d0: u8, d1: u8, d2: u8) -> Option<char> {
    let nc = 16 * (d0 as usize & 3) + 4 * (d1 as usize & 3) + (d2 as usize & 3);
    CHARSET.get(nc).map(|&b| b as char)
}

/// Encode a message to tone indices (3 per character; unknown characters map
/// to space).
pub fn encode_fsk441_tones(text: &str) -> Vec<u8> {
    let mut tones = Vec::with_capacity(text.len() * 3);
    for ch in text.chars() {
        let up = ch.to_ascii_uppercase();
        if let Some(pos) = CHARSET.iter().position(|&b| b as char == up) {
            tones.push((pos / 16) as u8);
            tones.push(((pos / 4) % 4) as u8);
            tones.push((pos % 4) as u8);
        } else {
            tones.extend_from_slice(&[0, 0, 0]);
        }
    }
    tones
}

/// Generate continuous-phase FSK441 audio at `sample_rate`.
pub fn encode_fsk441(text: &str, sample_rate: f64) -> Vec<f32> {
    if sample_rate <= 0.0 {
        return Vec::new();
    }
    let tones = encode_fsk441_tones(text);
    let nsps = ((sample_rate / BAUD).round() as usize).max(1);
    let mut out = Vec::with_capacity(tones.len() * nsps);
    let mut phase = 0.0f64;
    let two_pi = 2.0 * std::f64::consts::PI;
    for tone in tones {
        let freq = TONE_BASE + tone as f64 * TONE_STEP;
        let inc = two_pi * freq / sample_rate;
        for _ in 0..nsps {
            out.push(phase.sin() as f32);
            phase += inc;
            if phase >= two_pi {
                phase -= two_pi;
            }
        }
    }
    out
}

struct StreamResampler {
    ratio: f64,
    raw: Vec<f32>,
    raw_base: u64,
    next_pos: f64,
}

impl StreamResampler {
    fn new(input_rate: f64) -> Self {
        Self {
            ratio: input_rate / SAMPLE_RATE,
            raw: Vec::new(),
            raw_base: 0,
            next_pos: 0.0,
        }
    }

    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if (self.ratio - 1.0).abs() < 1e-9 {
            return samples.to_vec();
        }
        self.raw.extend_from_slice(samples);
        let raw_end = self.raw_base + self.raw.len() as u64;
        let mut out = Vec::new();
        while (self.next_pos.floor() as u64).saturating_add(2) < raw_end {
            let idx = self.next_pos.floor() as i64;
            let frac = self.next_pos - idx as f64;
            let get = |k: i64| -> f64 {
                if k < 0 {
                    return self.raw.first().copied().unwrap_or(0.0) as f64;
                }
                let g = k as u64;
                if g < self.raw_base {
                    self.raw.first().copied().unwrap_or(0.0) as f64
                } else if g >= raw_end {
                    self.raw.last().copied().unwrap_or(0.0) as f64
                } else {
                    self.raw[(g - self.raw_base) as usize] as f64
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
            self.next_pos += self.ratio;
        }
        let keep_from = ((self.next_pos.floor() as i64 - 1).max(0) as u64).min(raw_end);
        if keep_from > self.raw_base {
            let drop = (keep_from - self.raw_base) as usize;
            if drop >= self.raw.len() {
                self.raw.clear();
            } else {
                self.raw.drain(..drop);
            }
            self.raw_base = keep_from;
        }
        out
    }
}

fn refine_frequency(data: &[f32], df_hint: f32, dftol: f32) -> f32 {
    const NFFT: usize = 256;
    const NH: usize = NFFT / 2;
    let df_bin = SAMPLE_RATE / NFFT as f64;
    let n_windows = data.len() / NFFT;
    if n_windows == 0 {
        return df_hint;
    }
    let mut spectrum = [0.0f64; NH];
    let mut re = vec![0.0f32; NFFT];
    let mut im = vec![0.0f32; NFFT];
    for w in 0..n_windows {
        re.fill(0.0);
        im.fill(0.0);
        for k in 0..NFFT {
            re[k] = data[w * NFFT + k];
        }
        fft(&mut re, &mut im);
        for i in 0..NH {
            spectrum[i] += (re[i] * re[i] + im[i] * im[i]) as f64;
        }
    }
    for v in spectrum.iter_mut() {
        *v /= (NFFT * n_windows) as f64;
    }
    // Interpolate the averaged periodogram at fractional bins so the comb
    // can sit on the exact tone frequencies (882/1323/1764/2205 Hz are not
    // an integer number of 256-point FFT bins apart).
    let sample = |bin: f64| -> f64 {
        if bin < 0.0 || bin > (NH - 1) as f64 {
            return 0.0;
        }
        let lo = bin.floor() as usize;
        let hi = (lo + 1).min(NH - 1);
        let frac = bin - lo as f64;
        spectrum[lo] * (1.0 - frac) + spectrum[hi] * frac
    };
    let wgt = [1.0, 4.0, 6.0, 4.0, 1.0];
    let hint = if df_hint.is_finite() {
        df_hint as f64
    } else {
        0.0
    };
    let tol = if dftol.is_finite() {
        dftol.max(0.0) as f64
    } else {
        0.0
    };
    let step = df_bin / 16.0;
    let steps = ((2.0 * tol) / step).ceil() as i64;
    let mut smax = 0.0f64;
    let mut best_df = hint as f32;
    for i in 0..=steps {
        let offset = hint - tol + i as f64 * step;
        if TONES[0] + offset <= 0.0 {
            continue;
        }
        let mut sum = 0.0f64;
        for &tone in &TONES {
            let centre = (tone + offset) / df_bin;
            for (k, &w) in wgt.iter().enumerate() {
                sum += w * sample(centre - 2.0 + k as f64);
            }
        }
        if sum > smax {
            smax = sum;
            best_df = offset as f32;
        }
    }
    best_df
}

fn detect_tone(data: &[f32], freq: f64) -> Vec<f32> {
    let npts = data.len();
    if npts < NSPD {
        return Vec::new();
    }
    let w = -2.0 * std::f64::consts::PI * freq / SAMPLE_RATE;
    let (sw, cw) = w.sin_cos();
    let mut c = 1.0f64;
    let mut s = 0.0f64;
    let mut mixed = Vec::with_capacity(npts);
    for &x in data {
        mixed.push((x as f64 * c, x as f64 * s));
        let nc = c * cw - s * sw;
        let ns = s * cw + c * sw;
        c = nc;
        s = ns;
    }
    let mut sum = (0.0f64, 0.0f64);
    for &(x, y) in &mixed[..NSPD] {
        sum.0 += x;
        sum.1 += y;
    }
    let mut out = Vec::with_capacity(npts - NSPD + 1);
    out.push((sum.0 * sum.0 + sum.1 * sum.1) as f32);
    for i in 1..npts - NSPD + 1 {
        let (ox, oy) = mixed[i - 1];
        let (nx, ny) = mixed[i + NSPD - 1];
        sum.0 += nx - ox;
        sum.1 += ny - oy;
        out.push((sum.0 * sum.0 + sum.1 * sum.1) as f32);
    }
    out
}

fn find_sync_phase(y: &[[f32; 4]]) -> usize {
    let mut zf = [0.0f64; NSPD];
    for (i, e) in y.iter().enumerate() {
        let mut best = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for &v in e {
            if v > best {
                second = best;
                best = v;
            } else if v > second {
                second = v;
            }
        }
        let diff = (best - second.max(0.0)).max(0.0) as f64;
        zf[i % NSPD] += 1e-6 * diff;
    }
    let mut csum = (0.0f64, 0.0f64);
    for (j, &z) in zf.iter().enumerate() {
        let a = -2.0 * std::f64::consts::PI * j as f64 / NSPD as f64;
        let (s, c) = a.sin_cos();
        csum.0 += z * c;
        csum.1 += z * s;
    }
    let phase = -csum.1.atan2(csum.0);
    ((NSPD as f64 * phase / (2.0 * std::f64::consts::PI)).round() as i32).rem_euclid(NSPD as i32)
        as usize
}

fn dedup_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch == ' ' {
            if !prev_space {
                out.push(ch);
            }
            prev_space = true;
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

/// Decode one captured ping or short audio segment.
pub fn decode_fsk441_ping(data: &[f32], df_hint: f32, df_tol_hz: f32) -> Option<(String, f32)> {
    let npts = data.len().min(SAMPLE_RATE as usize);
    if npts < NSPD * 6 {
        return None;
    }
    let data = &data[..npts];
    let df_hz = refine_frequency(data, df_hint, df_tol_hz);
    let mut raw: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (t, slot) in raw.iter_mut().enumerate() {
        *slot = detect_tone(data, TONES[t] + df_hz as f64);
    }
    let n = raw.iter().map(|v| v.len()).min().unwrap_or(0);
    if n < NSPD * 3 {
        return None;
    }
    let energy: Vec<[f32; 4]> = (0..n)
        .map(|i| [raw[0][i], raw[1][i], raw[2][i], raw[3][i]])
        .collect();
    let jpk = find_sync_phase(&energy);
    let n_dits = ((n - jpk) / NSPD).min(MAX_NDITS);
    if n_dits < 3 {
        return None;
    }
    let dits: Vec<[f32; 4]> = (0..n_dits).map(|i| energy[jpk + i * NSPD]).collect();
    let hard = |e: &[f32; 4]| -> u8 {
        let mut best = 0usize;
        let mut val = f32::NEG_INFINITY;
        for (i, &v) in e.iter().enumerate() {
            if v > val {
                val = v;
                best = i;
            }
        }
        best as u8
    };
    let mut n4 = [0u32; 3];
    for (i, e) in dits.iter().enumerate() {
        let best = e.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if (e[3] - best).abs() < 1e-30 {
            n4[i % 3] += 1;
        }
    }
    let jsync = n4
        .iter()
        .enumerate()
        .min_by_key(|pair| pair.1)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let n_chars = ((n_dits.saturating_sub(jsync)) / 3).min(MAX_MSG_CHARS);
    let mut text = String::with_capacity(n_chars);
    for i in 0..n_chars {
        let j = jsync + i * 3;
        if j + 2 >= dits.len() {
            break;
        }
        let d0 = hard(&dits[j]);
        let d1 = hard(&dits[j + 1]);
        let d2 = hard(&dits[j + 2]);
        text.push(dits_to_char(d0, d1, d2).unwrap_or(' '));
    }
    let text = dedup_spaces(text.trim());
    if text.is_empty() {
        None
    } else {
        Some((text, df_hz))
    }
}

/// Decode all FSK441 transmissions in a recording (resamples to 11025 Hz).
pub fn decode_fsk441(
    samples: &[f32],
    sample_rate: f64,
    config: &Fsk441Config,
) -> Vec<Fsk441Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let mut decoder = Fsk441Decoder::new(sample_rate, config);
    decoder.push(samples)
}

/// Streaming FSK441 ping detector and decoder.
pub struct Fsk441Decoder {
    config: Fsk441Config,
    resampler: StreamResampler,
    ring: Vec<f32>,
    total: u64,
    cooldown: usize,
    since_scan: usize,
}

impl Fsk441Decoder {
    pub fn new(sample_rate: f64, config: &Fsk441Config) -> Self {
        Self {
            config: config.clone(),
            resampler: StreamResampler::new(sample_rate.max(8_000.0)),
            ring: Vec::with_capacity(RING_LEN),
            total: 0,
            cooldown: 0,
            since_scan: 0,
        }
    }

    fn scan(&mut self, data: &[f32], data_start: f64) -> Option<Fsk441Message> {
        let npts = data.len();
        let nfft = npts.next_power_of_two().max(4096);
        let df1 = SAMPLE_RATE / nfft as f64;
        let mut re = vec![0.0f32; nfft];
        let mut im = vec![0.0f32; nfft];
        let fac = 2.0 / nfft as f64;
        for (i, &x) in data.iter().enumerate() {
            re[i] = (x as f64 * fac) as f32;
        }
        fft(&mut re, &mut im);
        let nh = nfft / 2;
        let spectrum: Vec<f64> = (0..nh)
            .map(|i| re[i] as f64 * re[i] as f64 + im[i] as f64 * im[i] as f64)
            .collect();
        let tol_bins = (self.config.df_tol_hz as f64 / df1).round() as i32;
        let mut ccf_max = 0.0f64;
        let mut best_offset = 0i32;
        for offset in -tol_bins..=tol_bins {
            let mut sum = 0.0f64;
            for &tone in &TONES {
                let bin = ((tone + offset as f64 * df1) / df1).round() as i64;
                if bin >= 0 && (bin as usize) < spectrum.len() {
                    sum += spectrum[bin as usize];
                }
            }
            if sum > ccf_max {
                ccf_max = sum;
                best_offset = offset;
            }
        }
        let peak_bin = ((TONES[0] + best_offset as f64 * df1) / df1).round() as i32;
        let ic = (220.0 / df1).round() as i32;
        let lo = (peak_bin - ic).max(0) as usize;
        let hi = ((peak_bin + ic + 1) as usize).min(spectrum.len());
        if lo >= hi {
            return None;
        }
        let mut vals = spectrum[lo..hi].to_vec();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let baseline = vals[vals.len() / 2];
        if baseline <= 0.0 {
            return None;
        }
        let ccf_ratio = (ccf_max / baseline) as f32;
        if ccf_ratio < self.config.threshold {
            return None;
        }
        // Ping bounds from 10 ms energy blocks.
        let block = (SAMPLE_RATE * 0.010) as usize;
        if npts < block * 4 {
            return None;
        }
        let n_blocks = npts / block;
        let energies: Vec<f64> = (0..n_blocks)
            .map(|b| {
                let mut sum = 0.0;
                for &x in &data[b * block..(b + 1) * block] {
                    sum += (x as f64) * (x as f64);
                }
                sum
            })
            .collect();
        let mut sorted = energies.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thresh = sorted[sorted.len() / 2] * 3.0;
        let start_blk = energies.iter().position(|&e| e > thresh).unwrap_or(0);
        let end_blk = energies
            .iter()
            .rposition(|&e| e > thresh)
            .map(|i| i + 1)
            .unwrap_or(n_blocks);
        let start = start_blk.saturating_sub(1) * block;
        let end = ((end_blk + 2) * block).min(npts);
        if end <= start || end - start < NSPD * 3 {
            return None;
        }
        let ping = &data[start..end];
        let df_hz = best_offset as f32 * df1 as f32;
        let (text, refined_df) = decode_fsk441_ping(ping, df_hz, self.config.df_tol_hz)?;
        let time_s = (data_start + start as f64 / SAMPLE_RATE).max(0.0);
        Some(Fsk441Message {
            time_s,
            text,
            df_hz: refined_df,
            ccf_ratio,
        })
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Fsk441Message> {
        let mut out = Vec::new();
        let converted = self.resampler.push(samples);
        if converted.is_empty() {
            return out;
        }
        let scan_every = SAMPLE_RATE as usize / 20; // 50 ms
        let mut idx = 0usize;
        while idx < converted.len() {
            let step = (converted.len() - idx).min(scan_every.max(1));
            let chunk = &converted[idx..idx + step];
            idx += step;
            self.total += chunk.len() as u64;
            self.ring.extend_from_slice(chunk);
            if self.ring.len() > RING_LEN {
                let drop = self.ring.len() - RING_LEN;
                self.ring.drain(..drop);
            }
            if self.cooldown > 0 {
                self.cooldown = self.cooldown.saturating_sub(chunk.len());
                continue;
            }
            self.since_scan += chunk.len();
            if self.since_scan < scan_every {
                continue;
            }
            self.since_scan = 0;
            if self.ring.len() < SCAN_LEN {
                continue;
            }
            let scan_data = self.ring[self.ring.len() - SCAN_LEN..].to_vec();
            let scan_start_samples = self.total.saturating_sub(SCAN_LEN as u64);
            let data_start = scan_start_samples as f64 / SAMPLE_RATE;
            if let Some(msg) = self.scan(&scan_data, data_start) {
                self.cooldown = (SAMPLE_RATE * 0.30) as usize;
                out.push(msg);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charset_and_encoding_roundtrip() {
        let tones = encode_fsk441_tones("GW4WND IO82");
        assert_eq!(&tones[..3], &[1, 1, 3]);
        let mut out = String::new();
        for chunk in tones.chunks(3) {
            out.push(dits_to_char(chunk[0], chunk[1], chunk[2]).unwrap_or('?'));
        }
        assert_eq!(out, "GW4WND IO82");
    }

    #[test]
    fn decodes_synthetic_fsk441_ping() {
        let text = "GW4WND GW4WND IO82";
        let mut audio = vec![0.0f32; 6000];
        audio.extend(encode_fsk441(text, SAMPLE_RATE));
        audio.extend(vec![0.0f32; 6000]);
        let frames = decode_fsk441(&audio, SAMPLE_RATE, &Fsk441Config::default());
        assert!(!frames.is_empty(), "no FSK441 message decoded");
        assert!(
            frames.iter().any(|m| m.text.contains(text)),
            "decoded: {:?}",
            frames.iter().map(|m| &m.text).collect::<Vec<_>>()
        );
    }

    #[test]
    fn decodes_synthetic_fsk441_at_48k() {
        let text = "CQ K1ABC FN42";
        let mut audio = vec![0.0f32; 24000];
        audio.extend(encode_fsk441(text, 48_000.0));
        audio.extend(vec![0.0f32; 24000]);
        let frames = decode_fsk441(&audio, 48_000.0, &Fsk441Config::default());
        assert!(!frames.is_empty(), "no FSK441 message decoded at 48 kHz");
        assert!(
            frames.iter().any(|m| m.text.contains(text)),
            "decoded: {:?}",
            frames.iter().map(|m| &m.text).collect::<Vec<_>>()
        );
    }

    #[test]
    fn refine_frequency_tracks_sub_bin_offset() {
        let offset = 123.4f64;
        let tones = encode_fsk441_tones("GW4WND GW4WND IO82");
        let mut audio = Vec::new();
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        for tone in tones {
            let inc = two_pi * (TONES[tone as usize] + offset) / SAMPLE_RATE;
            for _ in 0..NSPD {
                audio.push(phase.sin() as f32);
                phase += inc;
                if phase >= two_pi {
                    phase -= two_pi;
                }
            }
        }
        let got = refine_frequency(&audio, 100.0, 200.0);
        assert!(
            (got as f64 - offset).abs() < 8.0,
            "refined offset {got} Hz vs true {offset} Hz"
        );
    }
}
