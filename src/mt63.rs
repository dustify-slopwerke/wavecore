//! MT63 multi-carrier differential BPSK decoder.
//!
//! MT63 transmits 64 differential-BPSK carriers over 500, 1000 or 2000 Hz
//! bandwidths.  Each character is expanded to a 64-chip Walsh codeword,
//! diagonally interleaved over 32 (short) or 64 (long) symbols, and sent as
//! one differential bit per carrier per symbol.  Symbols are pulse-shaped
//! with a 512-sample Nyquist shape and staggered by half a symbol between
//! even and odd carriers.  This implementation resamples to 8 kHz, searches
//! timing phase and frequency offset using matched-shape FFTs, differentially
//! demodulates the carriers, deinterleaves with the per-carrier latency and
//! performs Walsh decoding plus confidence-based timing selection.

use crate::ft8::fft;

#[path = "mt63_tables.rs"]
mod mt63_tables;
use mt63_tables::{MT63_LONG_INTLV, MT63_SHORT_INTLV, MT63_SYMBOL_SHAPE};

const FS: f64 = 8_000.0;
const SLICES_PER_SYMBOL: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mt63Bandwidth {
    Bw500,
    Bw1000,
    Bw2000,
}

impl Mt63Bandwidth {
    pub fn hz(self) -> f64 {
        match self {
            Self::Bw500 => 500.0,
            Self::Bw1000 => 1000.0,
            Self::Bw2000 => 2000.0,
        }
    }
    pub fn fft_len(self) -> usize {
        match self {
            Self::Bw500 => 4096,
            Self::Bw1000 => 2048,
            Self::Bw2000 => 1024,
        }
    }
    pub fn hop(self) -> usize {
        match self {
            Self::Bw500 => 1600,
            Self::Bw1000 => 800,
            Self::Bw2000 => 400,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mt63Config {
    pub bandwidth: Mt63Bandwidth,
    pub long_interleave: bool,
    /// Expected centre of the 64-carrier band in Hz.
    pub center_hz: f64,
    /// Integer FFT-bin search margin around the expected carrier grid.
    pub freq_margin_bins: i32,
    /// Automatically locate the 64-carrier comb before decoding.
    pub auto_center: bool,
}

impl Default for Mt63Config {
    fn default() -> Self {
        Self {
            bandwidth: Mt63Bandwidth::Bw1000,
            long_interleave: false,
            center_hz: 1500.0,
            freq_margin_bins: 8,
            auto_center: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mt63Message {
    pub time_s: f64,
    pub freq_hz: f64,
    pub text: String,
    pub confidence: f32,
}

fn resample_to_8k(input: &[f32], sample_rate: f64) -> Vec<f32> {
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

fn resample_shape(len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    if len == 1 {
        out[0] = MT63_SYMBOL_SHAPE[0];
        return out;
    }
    let scale = 511.0 / (len - 1) as f64;
    for (m, slot) in out.iter_mut().enumerate() {
        let pos = m as f64 * scale;
        let idx = pos.floor() as usize;
        let frac = pos - idx as f64;
        let a = MT63_SYMBOL_SHAPE[idx.min(511)] as f64;
        let b = MT63_SYMBOL_SHAPE[(idx + 1).min(511)] as f64;
        *slot = (a + (b - a) * frac) as f32;
    }
    out
}

fn walsh_forward(data: &mut [f32; 64]) {
    let mut step = 1usize;
    while step < 64 {
        let mut ptr = 0usize;
        while ptr < 64 {
            for k in ptr..ptr + step {
                let a = data[k];
                let b = data[k + step];
                data[k] = a + b;
                data[k + step] = b - a;
            }
            ptr += 2 * step;
        }
        step *= 2;
    }
}

fn carrier_latencies(long: bool) -> (usize, [usize; 64]) {
    let l = if long { 64usize } else { 32usize };
    let pattern: &[u8; 64] = if long {
        &MT63_LONG_INTLV
    } else {
        &MT63_SHORT_INTLV
    };
    let mut p = 0usize;
    let mut lat = [0usize; 64];
    for i in 0..64 {
        lat[i] = if p == 0 { 0 } else { l - p };
        p += pattern[i] as usize;
        if p >= l {
            p -= l;
        }
    }
    (l, lat)
}

/// Estimate the centre of the 64-carrier MT63 comb from the audio spectrum.
/// Returns `None` if no strong periodic comb is present.
fn estimate_center(audio: &[f32], bw: Mt63Bandwidth) -> Option<f64> {
    let n = bw.fft_len();
    let half = n / 2;
    if audio.len() < n / 2 || half <= 260 {
        return None;
    }
    let hop = n / 2;
    let mut power = vec![0.0f64; half];
    let mut frames = 0usize;
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let mut pos = 0usize;
    while pos + n <= audio.len() && frames < 256 {
        for i in 0..n {
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos();
            re[i] = audio[pos + i] * w;
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        for b in 0..half {
            power[b] += (re[b] as f64).powi(2) + (im[b] as f64).powi(2);
        }
        frames += 1;
        pos += hop;
    }
    if frames == 0 {
        return None;
    }
    let max_start = half.saturating_sub(253);
    if max_start == 0 {
        return None;
    }
    let mut best_s = 0usize;
    let mut best_score = 0.0f64;
    for s in 0..=max_start {
        let mut sum = 0.0f64;
        for i in 0..64 {
            sum += power[s + 4 * i];
        }
        if sum > best_score {
            best_score = sum;
            best_s = s;
        }
    }
    let mean = power.iter().sum::<f64>() / half as f64;
    if mean <= 0.0 || best_score < mean * 64.0 * 1.5 {
        return None;
    }
    let bin_hz = FS / n as f64;
    Some(best_s as f64 * bin_hz + bw.hz() / 2.0)
}

/// Decode MT63 text from an audio buffer.
pub fn decode_mt63(samples: &[f32], sample_rate: f64, config: &Mt63Config) -> Vec<Mt63Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_8k(samples, sample_rate);
    let bw = config.bandwidth;
    let n = bw.fft_len();
    let hop = bw.hop();
    let bin_hz = FS / n as f64;
    let spacing_bins = 4usize;
    let resolved_center = if config.auto_center {
        estimate_center(&audio, bw).unwrap_or(config.center_hz)
    } else {
        config.center_hz
    };
    let first_bin = ((resolved_center - bw.hz() / 2.0) / bin_hz).round() as i32;
    let last_carrier_bin = first_bin + 63 * spacing_bins as i32;
    let margin = config.freq_margin_bins.clamp(0, 32);
    let max_bin = (n / 2 - 1) as i32;
    let k_min = (-margin).max(-first_bin);
    let k_max = margin.min(max_bin - last_carrier_bin);
    if k_max < k_min {
        return Vec::new();
    }
    let start_bin = first_bin + k_min;
    let end_bin = last_carrier_bin + k_max;
    if start_bin < 0 || end_bin as usize >= n / 2 {
        return Vec::new();
    }
    let bin_count = (end_bin - start_bin + 1) as usize;
    let (long_l, lat) = carrier_latencies(config.long_interleave);
    let max_lat = *lat.iter().max().unwrap_or(&0);
    let l = long_l;
    let shape = resample_shape(n);
    let step = hop / SLICES_PER_SYMBOL;

    let mut best_score = f64::NEG_INFINITY;
    let mut best_text = String::new();
    let mut best_phase = 0usize;
    let mut best_k = 0i32;

    for phase in 0..SLICES_PER_SYMBOL {
        let off = phase * step;
        if audio.len() < off + hop / 2 + n + hop {
            continue;
        }
        let nsym = (audio.len() - off - hop / 2 - n) / hop + 1;
        if nsym < l + 2 {
            continue;
        }
        // Complex spectra of the selected bin range for even and odd slices.
        let mut xe_re = vec![0.0f32; nsym * bin_count];
        let mut xe_im = vec![0.0f32; nsym * bin_count];
        let mut xo_re = vec![0.0f32; nsym * bin_count];
        let mut xo_im = vec![0.0f32; nsym * bin_count];
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        for sym in 0..nsym {
            let st = off + sym * hop;
            for m in 0..n {
                re[m] = audio[st + m] * shape[m];
                im[m] = 0.0;
            }
            fft(&mut re, &mut im);
            let base = sym * bin_count;
            for b in 0..bin_count {
                let bin = start_bin as usize + b;
                xe_re[base + b] = re[bin];
                xe_im[base + b] = im[bin];
            }
            let st2 = st + hop / 2;
            for m in 0..n {
                re[m] = audio[st2 + m] * shape[m];
                im[m] = 0.0;
            }
            fft(&mut re, &mut im);
            for b in 0..bin_count {
                let bin = start_bin as usize + b;
                xo_re[base + b] = re[bin];
                xo_im[base + b] = im[bin];
            }
        }
        let tmax = nsym - 1 - max_lat;
        if tmax < 1 {
            continue;
        }
        for k in k_min..=k_max {
            let k_off = (k - k_min) as usize;
            let mut ysoft = vec![0.0f32; nsym * 64];
            for sym in 1..nsym {
                let prev = (sym - 1) * bin_count;
                let cur = sym * bin_count;
                for i in 0..64 {
                    let b = 4 * i + k_off;
                    let (xr, xi) = if i % 2 == 0 {
                        (
                            (xe_re[cur + b], xe_im[cur + b]),
                            (xe_re[prev + b], xe_im[prev + b]),
                        )
                    } else {
                        (
                            (xo_re[cur + b], xo_im[cur + b]),
                            (xo_re[prev + b], xo_im[prev + b]),
                        )
                    };
                    let (cr, ci, pr, pi) = (xr.0, xr.1, xi.0, xi.1);
                    let dr = cr * pr + ci * pi;
                    let di = ci * pr - cr * pi;
                    let bin_freq = (start_bin as usize + b) as f64 * bin_hz;
                    let ang = -2.0 * std::f64::consts::PI * bin_freq * hop as f64 / FS;
                    let (sr, si) = (ang.cos() as f32, ang.sin() as f32);
                    let rr = dr * sr - di * si;
                    let ri = dr * si + di * sr;
                    let mag = (rr * rr + ri * ri).sqrt() + 1e-12;
                    ysoft[sym * 64 + i] = -rr / mag;
                }
            }
            let mut score = 0.0f64;
            let mut text = String::with_capacity(tmax);
            for t in 1..=tmax {
                let mut vec = [0.0f32; 64];
                for i in 0..64 {
                    let sym = t + lat[i];
                    vec[i] = ysoft[sym * 64 + i];
                }
                walsh_forward(&mut vec);
                let mut max_v = f32::NEG_INFINITY;
                let mut min_v = f32::INFINITY;
                let mut max_i = 0usize;
                let mut min_i = 0usize;
                let mut norm2 = 0.0f64;
                for (i, &v) in vec.iter().enumerate() {
                    if v > max_v {
                        max_v = v;
                        max_i = i;
                    }
                    if v < min_v {
                        min_v = v;
                        min_i = i;
                    }
                    norm2 += (v as f64) * (v as f64);
                }
                let (code, peak) = if max_v >= -min_v {
                    (max_i, max_v as f64)
                } else {
                    (min_i + 64, -(min_v as f64))
                };
                let conf = peak / (norm2.sqrt() + 1e-9);
                let valid = (32..127).contains(&code) || code == 10 || code == 13;
                if valid {
                    score += conf;
                    text.push(char::from(code as u8));
                } else {
                    text.push(' ');
                }
            }
            let avg = score / tmax as f64;
            if avg > best_score {
                best_score = avg;
                best_text = text;
                best_phase = phase;
                best_k = k;
            }
        }
    }
    if best_score < 0.5 {
        return Vec::new();
    }
    let trimmed = best_text.trim_matches(|c: char| c == ' ' || c == '\r' || c == '\n' || c == '\t');
    if trimmed.is_empty() {
        return Vec::new();
    }
    vec![Mt63Message {
        time_s: (best_phase * step) as f64 / FS,
        freq_hz: resolved_center + best_k as f64 * bin_hz,
        text: trimmed.to_string(),
        confidence: best_score as f32,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walsh_inverse(data: &mut [f32; 64]) {
        let mut step = 32usize;
        while step > 0 {
            let mut ptr = 0usize;
            while ptr < 64 {
                for k in ptr..ptr + step {
                    let a = data[k];
                    let b = data[k + step];
                    data[k] = a - b;
                    data[k + step] = a + b;
                }
                ptr += 2 * step;
            }
            step /= 2;
        }
    }

    fn encode_symbols(text: &str, long: bool) -> Vec<[u8; 64]> {
        let l = if long { 64usize } else { 32usize };
        let pattern: &[u8; 64] = if long {
            &MT63_LONG_INTLV
        } else {
            &MT63_SHORT_INTLV
        };
        let mut pat = [0usize; 64];
        let mut p = 0usize;
        for i in 0..64 {
            pat[i] = p * 64;
            p += pattern[i] as usize;
            if p >= l {
                p -= l;
            }
        }
        let size = l * 64;
        let mut pipe = vec![0u8; size];
        let mut ptr = 0usize;
        let mut out = Vec::with_capacity(text.len());
        for ch in text.bytes() {
            let code = (ch & 127) as usize;
            let mut w = [0.0f32; 64];
            if code < 64 {
                w[code] = 1.0;
            } else {
                w[code - 64] = -1.0;
            }
            walsh_inverse(&mut w);
            for i in 0..64 {
                pipe[ptr + i] = if w[i] < 0.0 { 1 } else { 0 };
            }
            let mut sym = [0u8; 64];
            for i in 0..64 {
                let mut k = ptr + pat[i];
                if k >= size {
                    k -= size;
                }
                sym[i] = pipe[k + i];
            }
            out.push(sym);
            ptr += 64;
            if ptr >= size {
                ptr -= size;
            }
        }
        out
    }

    fn synth(text: &str, bw: Mt63Bandwidth, long: bool, center_hz: f64, delta_hz: f64) -> Vec<f32> {
        let n = bw.fft_len();
        let hop = bw.hop();
        let bin_hz = FS / n as f64;
        let first_bin = ((center_hz - bw.hz() / 2.0) / bin_hz).round() as i64;
        let freqs: Vec<f64> = (0..64)
            .map(|i| (first_bin + 4 * i as i64) as f64 * bin_hz + delta_hz)
            .collect();
        let shape = resample_shape(n);
        let syms = encode_symbols(text, long);
        let nsym = syms.len();
        let total = (nsym + 2) * hop + n + 1000;
        let mut audio = vec![0.0f32; total];
        let mut flips = [0.0f64; 64];
        for (sn, sym) in syms.iter().enumerate() {
            for i in 0..64 {
                if sym[i] == 0 {
                    flips[i] += std::f64::consts::PI;
                }
            }
            for i in 0..64 {
                let shift = (i & 1) * (hop / 2);
                let start = sn * hop + shift;
                if start + n > audio.len() {
                    continue;
                }
                let w = 2.0 * std::f64::consts::PI * freqs[i] / FS;
                let phase0 = w * start as f64 + flips[i];
                let (mut sinp, mut cosp) = phase0.sin_cos();
                let (sinc, cosc) = w.sin_cos();
                for m in 0..n {
                    let v = cosp * shape[m] as f64;
                    audio[start + m] = (audio[start + m] as f64 + v / 64.0) as f32;
                    let nc = cosp * cosc - sinp * sinc;
                    let ns = sinp * cosc + cosp * sinc;
                    cosp = nc;
                    sinp = ns;
                }
            }
        }
        audio
    }

    #[test]
    fn decodes_short_interleave_1000() {
        let mut text = String::from("  HELLO MT63 TEST 12345 ABCDEF");
        while text.len() < 80 {
            text.push(' ');
        }
        let audio = synth(&text, Mt63Bandwidth::Bw1000, false, 1500.0, 0.0);
        let config = Mt63Config::default();
        let msgs = decode_mt63(&audio, FS, &config);
        assert!(
            msgs.iter()
                .any(|m| m.text.contains("HELLO MT63 TEST 12345 ABCDEF")),
            "{msgs:?}"
        );
        assert!(msgs[0].confidence > 0.8, "conf {}", msgs[0].confidence);
        // Auto-centre should also find a signal well away from the expected 1500 Hz.
        let offset_audio = synth(&text, Mt63Bandwidth::Bw1000, false, 1670.0, 0.0);
        let msgs = decode_mt63(&offset_audio, FS, &config);
        assert!(
            msgs.iter()
                .any(|m| m.text.contains("HELLO MT63 TEST 12345 ABCDEF")),
            "auto centre: {msgs:?}"
        );
    }

    #[test]
    fn decodes_500_hz_and_2000_hz_and_offset() {
        let mut text = String::from("  CQ MT63 WIDE BAND TEST");
        while text.len() < 70 {
            text.push(' ');
        }
        for (bw, center, delta) in [
            (Mt63Bandwidth::Bw500, 1500.0, 0.0),
            (Mt63Bandwidth::Bw2000, 1500.0, 0.0),
            (Mt63Bandwidth::Bw1000, 1500.0, 7.3),
        ] {
            let audio = synth(&text, bw, false, center, delta);
            let config = Mt63Config {
                bandwidth: bw,
                ..Mt63Config::default()
            };
            let msgs = decode_mt63(&audio, FS, &config);
            assert!(
                msgs.iter()
                    .any(|m| m.text.contains("CQ MT63 WIDE BAND TEST")),
                "{bw:?} delta {delta}: {msgs:?}"
            );
        }
    }

    #[test]
    fn decodes_long_interleave() {
        let mut text = String::from("  LONG INTERLEAVE MT63 TEST");
        while text.len() < 110 {
            text.push(' ');
        }
        let audio = synth(&text, Mt63Bandwidth::Bw1000, true, 1500.0, 0.0);
        let config = Mt63Config {
            long_interleave: true,
            ..Mt63Config::default()
        };
        let msgs = decode_mt63(&audio, FS, &config);
        assert!(
            msgs.iter()
                .any(|m| m.text.contains("LONG INTERLEAVE MT63 TEST")),
            "{msgs:?}"
        );
    }
}
