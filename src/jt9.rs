//! JT9 decoder and encoder (9-FSK narrowband weak-signal mode).
//!
//! JT9 transmits 85 symbols at 1.736 baud (tone spacing 1.736 Hz, ~16 Hz
//! occupied bandwidth) in a 60 s slot starting about one second after the
//! minute. Tone 0 is a sync symbol at 16 fixed positions; the remaining 69
//! symbols carry 3 data bits each (Gray coded, tones 1..8) after a K=32
//! rate-1/2 convolutional code with bit-reversal interleaving. Message
//! payloads use the 72-bit WSJT call/call/grid format.

use crate::ft8::fft;

const FS_DEC: f64 = 12_000.0;
const SYMBOL_RATE: f64 = 12_000.0 / 6912.0; // 1.736111...
const NSYM: usize = 85;
const NDATA: usize = 69;
const NCODED: usize = 207;

const POLY1: u32 = 0xf2d0_5351;
const POLY2: u32 = 0xe461_3c47;

const ISYNC: [u8; NSYM] = [
    1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1,
];

#[derive(Clone, Debug)]
pub struct Jt9Config {
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub max_candidates: usize,
    pub search_start_s: f64,
    pub search_end_s: f64,
    pub freq_margin_hz: f64,
    /// JT9 submode A–H (0–7): tone spacing is multiplied by `1 << submode`,
    /// widening occupied bandwidth from ~16 Hz (A) to ~2 kHz (H).
    pub submode: u8,
}

impl Default for Jt9Config {
    fn default() -> Self {
        Self {
            freq_min_hz: 200.0,
            freq_max_hz: 2800.0,
            max_candidates: 4,
            search_start_s: 0.0,
            search_end_s: 3.0,
            freq_margin_hz: 4.0,
            submode: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Jt9Message {
    /// Start time of the transmission relative to the supplied audio.
    pub time_s: f64,
    /// Audio frequency of the lowest (sync) tone, Hz.
    pub freq_hz: f64,
    pub message: String,
    pub sync: f32,
    /// The 12 packed 6-bit words (72-bit payload).
    pub payload: [u8; 9],
    /// Per-message SNR estimate in a 2500 Hz noise bandwidth (dB).
    pub snr_db: f32,
}

fn parity(v: u32) -> u8 {
    (v.count_ones() & 1) as u8
}

fn gray_decode3(mut v: u8) -> u8 {
    v ^= v >> 1;
    v ^= v >> 2;
    v & 7
}

pub use crate::jt9_msg::{pack_jt9_message, unpack_jt9_words};

// ---------------------------------------------------------------------------
// JT9 tone encoding (for tests and future transmit).
// ---------------------------------------------------------------------------

fn interleave_indices() -> [usize; 206] {
    let mut out = [0usize; 206];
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

/// Encode a standard message into 85 JT9 tone indices (0..8).
pub fn encode_jt9_symbols(text: &str) -> Option<Vec<u8>> {
    let words = pack_jt9_message(text)?;
    Some(encode_jt9_tones_from_words(&words))
}

fn encode_jt9_tones_from_words(words: &[u8; 12]) -> Vec<u8> {
    let mut bytes = [0u8; 13];
    let mut bitpos = 0usize;
    for &word in words {
        for j in 0..6 {
            let bit = (word >> (5 - j)) & 1;
            let byte_idx = bitpos / 8;
            bytes[byte_idx] = (bytes[byte_idx] << 1) | bit;
            bitpos += 1;
        }
    }
    // Convolutionally encode 103 input bits (72 payload + 31 zero tail).
    let mut encoded = [0u8; 206];
    let mut state = 0u32;
    let mut out_idx = 0usize;
    for byte in &bytes {
        for bit in 0..8 {
            if out_idx >= 206 {
                break;
            }
            state = (state << 1) | (((byte >> (7 - bit)) & 1) as u32);
            let p1 = parity(state & POLY1);
            let p2 = parity(state & POLY2);
            if out_idx < 206 {
                encoded[out_idx] = p1;
                out_idx += 1;
            }
            if out_idx < 206 {
                encoded[out_idx] = p2;
                out_idx += 1;
            }
        }
        if out_idx >= 206 {
            break;
        }
    }
    let map = interleave_indices();
    let mut scrambled = [0u8; NCODED];
    for i in 0..206 {
        scrambled[map[i]] = encoded[i];
    }
    scrambled[206] = 0;
    let mut tones = Vec::with_capacity(NSYM);
    let mut data_idx = 0usize;
    for k in 0..NSYM {
        if ISYNC[k] == 1 {
            tones.push(0);
        } else {
            let mut sym = 0u8;
            for j in 0..3 {
                sym = (sym << 1) | scrambled[data_idx * 3 + j];
            }
            let gray = sym ^ (sym >> 1);
            tones.push(gray + 1);
            data_idx += 1;
        }
    }
    let _ = NDATA;
    tones
}

// ---------------------------------------------------------------------------
// Offline decoder.
// ---------------------------------------------------------------------------

pub(crate) fn resample_to_12k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - FS_DEC).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = FS_DEC / sample_rate;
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

fn design_lowpass(fs: f64, cutoff: f64, taps: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; taps];
    let m = (taps - 1) as f64;
    let fc = cutoff / fs;
    let mut sum = 0.0f64;
    for (i, slot) in h.iter_mut().enumerate() {
        let x = i as f64 - m / 2.0;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
        };
        let w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / m).cos();
        let val = sinc * w;
        *slot = val as f32;
        sum += val;
    }
    for slot in h.iter_mut() {
        *slot = (*slot as f64 / sum) as f32;
    }
    h
}

fn fir_decimate(
    input: &[(f32, f32)],
    taps: &[f32],
    step: usize,
    out_rate: usize,
) -> Vec<(f32, f32)> {
    let len = taps.len();
    let available = input.len().saturating_sub(len);
    if available == 0 {
        return Vec::new();
    }
    let count = available / step + 1;
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let base = k * step;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (t, &h) in taps.iter().enumerate() {
            let (xr, xi) = input[base + t];
            re += h * xr;
            im += h * xi;
        }
        out.push((re, im));
    }
    let _ = out_rate;
    out
}

/// Mix to baseband and decimate to `93.75 * mult` Hz, returning the complex
/// stream and the total filter delay in 12 kHz input samples.
fn decimate_candidate(audio: &[f32], mix_hz: f64, mult: usize) -> (Vec<(f32, f32)>, usize) {
    let mut mixed = Vec::with_capacity(audio.len());
    let step = -2.0 * std::f64::consts::PI * mix_hz / FS_DEC;
    let (ss, cs) = step.sin_cos();
    let mut c = 1.0f64;
    let mut s = 0.0f64;
    for &x in audio {
        mixed.push((x * c as f32, x * s as f32));
        let nc = c * cs - s * ss;
        let ns = s * cs + c * ss;
        c = nc;
        s = ns;
        if mixed.len() % 8192 == 0 {
            let norm = (c * c + s * s).sqrt();
            c /= norm;
            s /= norm;
        }
    }
    let (stage1, d1, delay1) = if mult <= 8 {
        let d1 = 8 / mult;
        let h1 = design_lowpass(FS_DEC, 500.0 * mult as f64, 33);
        let out = fir_decimate(&mixed, &h1, d1, 1500 * mult);
        (out, d1, 16usize)
    } else {
        (mixed, 1usize, 0usize)
    };
    let d2 = if mult <= 8 { 16 } else { 128 / mult };
    if d2 <= 1 {
        return (stage1, delay1);
    }
    let in_rate = FS_DEC as f64 / d1 as f64;
    let h2 = design_lowpass(in_rate, 22.0 * mult as f64, 193);
    let out = fir_decimate(&stage1, &h2, d2, 94 * mult);
    (out, delay1 + 96 * d1)
}

fn find_candidates(audio: &[f32], config: &Jt9Config) -> Vec<(f64, f64)> {
    // Returns (center_freq_hz, peak_power) candidates.
    let n = audio.len();
    if n == 0 {
        return Vec::new();
    }
    let nfft = n.next_power_of_two();
    let mut re = vec![0.0f32; nfft];
    let mut im = vec![0.0f32; nfft];
    re[..n].copy_from_slice(audio);
    fft(&mut re, &mut im);
    let half = nfft / 2 + 1;
    let mut power = vec![0.0f32; half];
    for i in 0..half {
        power[i] = re[i] * re[i] + im[i] * im[i];
    }
    let mult = 1usize << config.submode.min(7);
    let bin_hz = FS_DEC / nfft as f64;
    // For the narrow submodes A-D, smooth over an amount that scales with
    // the occupied bandwidth so the spectral peak tracks the energy
    // centroid.  For the wide submodes E-H the tone lines are well
    // separated, so find individual lines and resolve the tone grid later.
    let smooth_hz = if mult <= 8 { 16.0 * mult as f64 } else { 4.0 };
    let width = ((smooth_hz / bin_hz).round() as usize).max(4);
    let lo_bin = ((config.freq_min_hz / bin_hz).floor() as usize).max(width);
    let hi_bin = ((config.freq_max_hz / bin_hz).ceil() as usize).min(half - width - 1);
    if hi_bin <= lo_bin + width {
        return Vec::new();
    }
    let mut prefix = vec![0.0f64; half + 1];
    for i in 0..half {
        prefix[i + 1] = prefix[i] + power[i] as f64;
    }
    let smooth_at = |idx: usize| -> f64 { prefix[idx + width] - prefix[idx - width] };
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    let mut prev = smooth_at(lo_bin);
    let mut prev2 = prev;
    for idx in lo_bin + 1..hi_bin {
        let cur = smooth_at(idx);
        if prev > prev2 && prev >= cur {
            peaks.push((idx as f64 * bin_hz, prev));
        }
        prev2 = prev;
        prev = cur;
    }
    peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut selected: Vec<(f64, f64)> = Vec::new();
    for (f, p) in peaks {
        let min_sep = if mult <= 8 {
            40.0 * mult as f64
        } else {
            (0.5 * SYMBOL_RATE * mult as f64).max(4.0)
        };
        if selected.iter().any(|(g, _)| (f - g).abs() < min_sep) {
            continue;
        }
        selected.push((f, p));
        if selected.len() >= config.max_candidates.max(1) {
            break;
        }
    }
    selected
}

struct FanoNode {
    encstate: u32,
    gamma: i32,
    metrics: [i32; 4],
    tm: [i32; 2],
    branch: u8,
}

fn symbol_metric(soft: i32, sent: u8) -> i32 {
    let matches = (soft >= 0) == (sent == 1);
    let a = soft.abs() as f64;
    if matches {
        (a * 0.10).round() as i32
    } else {
        -((a * 0.35).round() as i32)
    }
}

fn encode_pair(state: u32) -> u8 {
    let b1 = parity(state & POLY1);
    let b2 = parity(state & POLY2);
    (b1 << 1) | b2
}

pub(crate) fn fano_decode_jt9(soft: &[i32; 206]) -> Option<[u8; 9]> {
    fano_decode_206(soft, symbol_metric)
}

pub(crate) fn fano_decode_206<F: Fn(i32, u8) -> i32>(
    soft: &[i32; 206],
    metric: F,
) -> Option<[u8; 9]> {
    const NBITS: usize = 103;
    const PAYLOAD: usize = 9;
    let mut nodes: Vec<FanoNode> = (0..=NBITS)
        .map(|_| FanoNode {
            encstate: 0,
            gamma: 0,
            metrics: [0; 4],
            tm: [0; 2],
            branch: 0,
        })
        .collect();
    for pos in 0..NBITS {
        let s0 = soft.get(2 * pos).copied().unwrap_or(0);
        let s1 = soft.get(2 * pos + 1).copied().unwrap_or(0);
        let m0_0 = metric(s0, 0);
        let m0_1 = metric(s0, 1);
        let m1_0 = metric(s1, 0);
        let m1_1 = metric(s1, 1);
        nodes[pos].metrics = [m0_0 + m1_0, m0_0 + m1_1, m0_1 + m1_0, m0_1 + m1_1];
    }
    let delta = 60i32;
    let maxcycles = 20_000usize * NBITS;
    let tail = NBITS - 31;
    let mut np = 0usize;
    let lsym = encode_pair(0);
    let m0 = nodes[0].metrics[lsym as usize];
    let m1 = nodes[0].metrics[(3 ^ lsym) as usize];
    if m0 > m1 {
        nodes[0].tm = [m0, m1];
    } else {
        nodes[0].tm = [m1, m0];
        nodes[0].encstate = 1;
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
                    nodes[np].encstate ^= 1;
                }
            }
            nodes[np].branch = 0;
            continue;
        }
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
    let mut out = [0u8; PAYLOAD];
    for j in 0..PAYLOAD {
        let node_idx = j * 8 + 7;
        out[j] = (nodes[node_idx].encstate & 0xFF) as u8;
    }
    Some(out)
}

#[derive(Clone, Copy)]
struct CandidateResult {
    time_s: f64,
    freq_hz: f64,
    sync: f32,
    snr_db: f32,
}

fn symbol_corr_energy(
    mixed: &[(f64, f64)],
    start: usize,
    len: usize,
    cycles_per_sample: f64,
) -> f64 {
    if start + len > mixed.len() {
        return 0.0;
    }
    let w = 2.0 * std::f64::consts::PI * cycles_per_sample;
    let (sw, cw) = w.sin_cos();
    let mut cr = 1.0f64;
    let mut ci = 0.0f64;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for &(xr, xi) in &mixed[start..start + len] {
        re += xr * cr + xi * ci;
        im += xi * cr - xr * ci;
        let nr = cr * cw - ci * sw;
        let ni = cr * sw + ci * cw;
        cr = nr;
        ci = ni;
    }
    re * re + im * im
}

fn decode_candidate(
    audio12k: &[f32],
    center_hz: f64,
    config: &Jt9Config,
) -> Option<(CandidateResult, String, [u8; 9])> {
    let mult = 1usize << config.submode.min(7);
    let dec_sym = 54 * mult;
    let dec_rate = 93.75 * mult as f64;
    let dec_factor = 128 / mult;
    // Weighted average of the 9 tone positions is near +3.65 tone spacings
    // above tone0; residual search below covers the text-dependent skew.
    let mix_hz = center_hz - 6.34 * mult as f64;
    let (z, delay_in) = decimate_candidate(audio12k, mix_hz, mult);
    if z.len() < NSYM * dec_sym + 2 {
        return None;
    }
    // Prefix sums for a given demodulation window are rebuilt per residual.
    let max_start = z.len() - NSYM * dec_sym;
    let start_lo = ((config.search_start_s.max(0.0) * dec_rate) as usize).min(max_start);
    let start_hi = (((config.search_end_s.max(0.0) * dec_rate) as usize) + 4).min(max_start);
    if start_hi <= start_lo {
        return None;
    }
    let stride = mult;
    let step_hz = 0.25f64;
    let margin_hz = if mult > 8 {
        config.freq_margin_hz.min(1.0)
    } else {
        config.freq_margin_hz
    };
    let steps = (margin_hz / step_hz).round() as i32;
    let r_scale = 1.0 / dec_rate; // cycles/sample per Hz
    let mut best_sync = f64::NEG_INFINITY;
    let mut best_delta = 0.0f64;
    let mut best_start = 0usize;
    for si in -steps..=steps {
        let delta = si as f64 * step_hz;
        let omega = 2.0 * std::f64::consts::PI * delta * r_scale;
        let (sw, cw) = omega.sin_cos();
        let mut c = 1.0f64;
        let mut s = 0.0f64;
        let mut prefix = vec![(0.0f64, 0.0f64); z.len() + 1];
        let mut sum_re = 0.0f64;
        let mut sum_im = 0.0f64;
        for (n, &(xr, xi)) in z.iter().enumerate() {
            let tr = xr as f64 * c + xi as f64 * s;
            let ti = xi as f64 * c - xr as f64 * s;
            sum_re += tr;
            sum_im += ti;
            prefix[n + 1] = (sum_re, sum_im);
            let nc = c * cw - s * sw;
            let ns = s * cw + c * sw;
            c = nc;
            s = ns;
        }
        for t_start in (start_lo..=start_hi).step_by(stride) {
            let mut sync_pow = 0.0f64;
            let mut data_pow = 0.0f64;
            for k in 0..NSYM {
                let a = t_start + k * dec_sym;
                let b = a + dec_sym;
                if b >= prefix.len() {
                    break;
                }
                let dr = prefix[b].0 - prefix[a].0;
                let di = prefix[b].1 - prefix[a].1;
                let p = dr * dr + di * di;
                if ISYNC[k] == 1 {
                    sync_pow += p;
                } else {
                    data_pow += p;
                }
            }
            let score = sync_pow / 16.0 - data_pow / 69.0;
            if score > best_sync {
                best_sync = score;
                best_delta = delta;
                best_start = t_start;
            }
        }
    }
    if !best_sync.is_finite() || best_sync < 0.02 {
        // A negative or tiny sync score means this is not a JT9 sync tone
        // at the expected grid position; skip the expensive demodulation.
        return None;
    }
    // Demodulate the 69 data symbols at the selected timing/frequency.
    let omega = 2.0 * std::f64::consts::PI * best_delta * r_scale;
    let (sw, cw) = omega.sin_cos();
    let mut c = 1.0f64;
    let mut s = 0.0f64;
    let mut mixed = Vec::with_capacity(z.len());
    for &(xr, xi) in &z {
        let tr = xr as f64 * c + xi as f64 * s;
        let ti = xi as f64 * c - xr as f64 * s;
        mixed.push((tr, ti));
        let nc = c * cw - s * sw;
        let ns = s * cw + c * sw;
        c = nc;
        s = ns;
    }
    let mut soft_raw = Vec::with_capacity(NCODED);
    let mut data_pos = 0usize;
    for k in 0..NSYM {
        if ISYNC[k] == 1 {
            continue;
        }
        let start = best_start + k * dec_sym;
        let mut mags = [0.0f64; 9];
        for tone in 1..=8usize {
            let bin = (tone * mult) as f64;
            let w = 2.0 * std::f64::consts::PI * bin / dec_sym as f64;
            let (sw, cw) = w.sin_cos();
            let mut cc = 1.0f64;
            let mut ss = 0.0f64;
            let mut acc_re = 0.0f64;
            let mut acc_im = 0.0f64;
            for n in 0..dec_sym {
                let (mr, mi) = mixed[start + n];
                acc_re += mr * cc + mi * ss;
                acc_im += mi * cc - mr * ss;
                let nc = cc * cw - ss * sw;
                let ns = ss * cw + cc * sw;
                cc = nc;
                ss = ns;
            }
            mags[tone] = (acc_re * acc_re + acc_im * acc_im).sqrt();
        }
        let _ = data_pos;
        data_pos += 1;
        // Gray decode tone levels 1..8 back to 3-bit values 0..7, and form
        // soft decisions for bits MSB-first.
        let mut bit_soft = [0.0f64; 3];
        for tone in 1..=8usize {
            let value = gray_decode3((tone - 1) as u8);
            let mag = mags[tone];
            for (b, slot) in bit_soft.iter_mut().enumerate() {
                if (value >> (2 - b)) & 1 != 0 {
                    *slot += mag;
                } else {
                    *slot -= mag;
                }
            }
        }
        for &v in &bit_soft {
            soft_raw.push(v);
        }
    }
    if soft_raw.len() < NCODED - 1 {
        return None;
    }
    // Normalize soft symbols to rms 50.
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for &v in &soft_raw {
        sum += v / soft_raw.len() as f64;
        sum2 += v * v / soft_raw.len() as f64;
    }
    let var = (sum2 - sum * sum).max(1e-18).sqrt();
    let mut soft_scrambled = [0i32; NCODED];
    for (i, &v) in soft_raw.iter().enumerate() {
        let scaled = (50.0 * v / var).clamp(-128.0, 127.0);
        soft_scrambled[i] = scaled.round() as i32;
    }
    let map = interleave_indices();
    let mut soft_encoded = [0i32; 206];
    for i in 0..206 {
        soft_encoded[i] = soft_scrambled[map[i]];
    }
    let bytes = fano_decode_jt9(&soft_encoded)?;
    // Convert 9 bytes (72 bits MSB-first) into twelve 6-bit words.
    let mut words = [0u8; 12];
    let mut bit_idx = 0usize;
    for byte in &bytes {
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
    // Convert decimated sample start to input-time after FIR delays.
    let time_s = (best_start * dec_factor + delay_in) as f64 / FS_DEC;
    let freq_hz = mix_hz + best_delta;

    // Measure SNR from the decimated stream using one-symbol DFTs at the
    // decoded tones.  Each data/sync tone is an integer number of cycles per
    // symbol, so the other eight tone bins are orthogonal noise bins.
    // Refine timing by a few decimated samples, then refine the residual
    // frequency so the expected tone stays centred in its bin.
    let channel_tones = encode_jt9_tones_from_words(&words);
    let all_tones: Vec<(usize, u8)> = channel_tones
        .iter()
        .enumerate()
        .map(|(k, &tone)| (k, tone))
        .collect();
    let sync_tones: Vec<(usize, u8)> = all_tones
        .iter()
        .copied()
        .filter(|&(k, _)| ISYNC[k] == 1)
        .collect();
    let energy_at = |start: usize, residual_cycles: f64, symbols: &[(usize, u8)]| -> f64 {
        let mut e = 0.0f64;
        for &(k, tone) in symbols {
            let a = start + k * dec_sym;
            if a + dec_sym > mixed.len() {
                return -1.0;
            }
            e += symbol_corr_energy(&mixed, a, dec_sym, tone as f64 / 54.0 + residual_cycles);
        }
        e
    };
    let mut snr_start = best_start;
    let mut best_residual = 0.0f64;
    let timing_radius = (8usize.saturating_mul(mult)).max(8);
    let coarse_timing_step = mult.max(1);
    // Coarse timing search over all decoded tones.
    let center_start = snr_start as i64;
    let mut best_timing_e = f64::NEG_INFINITY;
    for off in -(timing_radius as i64)..=(timing_radius as i64) {
        if off.rem_euclid(coarse_timing_step as i64) != 0 {
            continue;
        }
        let cand = center_start + off;
        if cand < 0 {
            continue;
        }
        let e = energy_at(cand as usize, best_residual, &all_tones);
        if e > best_timing_e {
            best_timing_e = e;
            snr_start = cand as usize;
        }
    }
    // Coarse residual-frequency search using the sync tones.
    let coarse_res = 0.25 / dec_rate;
    let mut best_freq_e = f64::NEG_INFINITY;
    for i in -12..=12 {
        let residual = i as f64 * coarse_res;
        let e = energy_at(snr_start, residual, &sync_tones);
        if e > best_freq_e {
            best_freq_e = e;
            best_residual = residual;
        }
    }
    // Fine timing search around the new frequency estimate.
    let fine_timing_step = (mult / 8).max(1);
    let center_start = snr_start as i64;
    best_timing_e = f64::NEG_INFINITY;
    for off in -(coarse_timing_step as i64)..=(coarse_timing_step as i64) {
        if off.rem_euclid(fine_timing_step as i64) != 0 {
            continue;
        }
        let cand = center_start + off;
        if cand < 0 {
            continue;
        }
        let e = energy_at(cand as usize, best_residual, &all_tones);
        if e > best_timing_e {
            best_timing_e = e;
            snr_start = cand as usize;
        }
    }
    // Fine residual-frequency search.
    let fine_res = 0.025 / dec_rate;
    let coarse_best = best_residual;
    best_freq_e = f64::NEG_INFINITY;
    for i in -10..=10 {
        let residual = coarse_best + i as f64 * fine_res;
        let e = energy_at(snr_start, residual, &sync_tones);
        if e > best_freq_e {
            best_freq_e = e;
            best_residual = residual;
        }
    }
    let mut signal_sum = 0.0f64;
    let mut noise_sum = 0.0f64;
    for (k, &tone) in channel_tones.iter().enumerate() {
        let a = snr_start + k * dec_sym;
        let mut energies = [0.0f64; 9];
        for (t, slot) in energies.iter_mut().enumerate() {
            *slot = symbol_corr_energy(&mixed, a, dec_sym, t as f64 / 54.0 + best_residual);
        }
        let expected = energies[tone as usize];
        let total: f64 = energies.iter().sum();
        signal_sum += expected;
        noise_sum += (total - expected) / 8.0;
    }
    let noise_avg = (noise_sum / NSYM as f64).max(1e-18);
    let sig_avg = signal_sum / NSYM as f64;
    let ratio = ((sig_avg - noise_avg).max(0.0) / noise_avg) * (SYMBOL_RATE / 2500.0);
    let snr_db = (10.0 * ratio.max(1e-6).log10()) as f32;
    Some((
        CandidateResult {
            time_s,
            freq_hz,
            sync: best_sync as f32,
            snr_db,
        },
        message,
        bytes,
    ))
}

/// Decode all JT9 transmissions in a 60 s audio buffer.
pub fn decode_jt9(samples: &[f32], sample_rate: f64, config: &Jt9Config) -> Vec<Jt9Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let max_samples = (60.0 * sample_rate) as usize;
    let slice = if samples.len() > max_samples {
        &samples[..max_samples]
    } else {
        samples
    };
    let audio = resample_to_12k(slice, sample_rate);
    let mult = 1usize << config.submode.min(7);
    let peaks = find_candidates(&audio, config);
    let mut hypotheses: Vec<f64> = Vec::new();
    if mult <= 8 {
        for (center, _peak) in peaks {
            hypotheses.push(center);
        }
    } else {
        let spacing = SYMBOL_RATE * mult as f64;
        for (peak_hz, _power) in peaks {
            for tone in 0..=8usize {
                let tone0 = peak_hz - tone as f64 * spacing;
                if tone0 < config.freq_min_hz - spacing || tone0 > config.freq_max_hz + spacing {
                    continue;
                }
                if hypotheses.iter().any(|&h| (h - tone0).abs() < 2.0) {
                    continue;
                }
                hypotheses.push(tone0);
            }
        }
        // Try the lowest grid candidate first: tone 0 is the lowest tone of
        // the comb, with lower grid points generally just noise.
        hypotheses.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    let mut out = Vec::new();
    for h in hypotheses {
        // decode_candidate subtracts the 3.65-tone centroid offset.
        let center = if mult <= 8 { h } else { h + 6.34 * mult as f64 };
        if let Some((res, message, payload)) = decode_candidate(&audio, center, config) {
            if out.iter().any(|m: &Jt9Message| {
                m.message == message && (m.freq_hz - res.freq_hz).abs() < 10.0
            }) {
                continue;
            }
            out.push(Jt9Message {
                time_s: res.time_s,
                freq_hz: res.freq_hz,
                message,
                sync: res.sync,
                payload,
                snr_db: res.snr_db,
            });
        }
    }
    if mult > 8 && out.len() > 1 {
        // Wide submodes generate many alias grid hypotheses; only the true
        // sync tone produces a strongly coherent Fano decode.  Discard
        // alias hypotheses whose sync score is far below the best one.
        let max_sync = out.iter().map(|m| m.sync).fold(0.0f32, f32::max);
        out.retain(|m| m.sync >= 0.25 * max_sync);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(text: &str, fs: f64, f0: f64, lead_s: f64) -> Vec<f32> {
        synth_sub(text, fs, f0, lead_s, 0)
    }

    fn synth_sub(text: &str, fs: f64, f0: f64, lead_s: f64, submode: u8) -> Vec<f32> {
        let tones = encode_jt9_symbols(text).expect("encode");
        let nsps = (fs / SYMBOL_RATE).round() as usize;
        let total = (60.0 * fs) as usize;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let baud = (fs / nsps as f64) * ((1u32 << submode) as f64);
        for (k, &tone) in tones.iter().enumerate() {
            let freq = f0 + tone as f64 * baud;
            let start = (lead_s * fs) as usize + k * nsps;
            for i in 0..nsps {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                if phase > 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
                if start + i < total {
                    audio[start + i] = (phase.sin() * 0.3) as f32;
                }
            }
        }
        audio
    }

    #[test]
    fn message_pack_roundtrip() {
        for case in [
            "K1ABC W9XYZ EN37",
            "CQ K1ABC FN20",
            "K1ABC W9XYZ -15",
            "K1ABC W9XYZ R-10",
            "K1ABC W9XYZ RO",
            "K1ABC W9XYZ RRR",
            "K1ABC W9XYZ 73",
            "K1ABC W9XYZ -45",
            "K1ABC W9XYZ +12",
            "K1ABC W9XYZ R+12",
            "CQ DL/K1ABC",
            "CQ W9XYZ/QRP",
            "CQ XYZ/K1ABC JO31",
            "CQ DX K1ABC",
            "HELLO WORLD",
            "TEST 123",
        ] {
            let words = pack_jt9_message(case).unwrap_or_else(|| panic!("pack {case}"));
            let got = unpack_jt9_words(&words).unwrap_or_else(|| panic!("unpack {case}"));
            assert_eq!(got, case, "roundtrip {case}");
        }
    }

    #[test]
    fn decodes_synthetic_jt9_frame() {
        let fs = 12_000.0;
        let audio = synth("K1ABC W9XYZ EN37", fs, 1400.0, 1.0);
        let config = Jt9Config::default();
        let msgs = decode_jt9(&audio, fs, &config);
        assert_eq!(msgs.len(), 1, "decoded: {msgs:?}");
        assert_eq!(msgs[0].message, "K1ABC W9XYZ EN37");
        assert!(
            (msgs[0].freq_hz - 1400.0).abs() < 1.0,
            "freq {}",
            msgs[0].freq_hz
        );
        assert!(
            (msgs[0].time_s - 1.0).abs() < 0.1,
            "time {}",
            msgs[0].time_s
        );
    }

    #[test]
    fn decodes_synthetic_jt9_free_text_and_compound() {
        let fs = 12_000.0;
        let config = Jt9Config::default();
        for text in ["HELLO WORLD", "CQ DL/K1ABC", "K1ABC W9XYZ -45"] {
            let audio = synth(text, fs, 1400.0, 1.0);
            let msgs = decode_jt9(&audio, fs, &config);
            assert!(msgs.iter().any(|m| m.message == text), "{text}: {msgs:?}");
        }
    }

    #[test]
    fn search_window_honours_start_and_end() {
        let fs = 12_000.0;
        let audio = synth("K1ABC W9XYZ EN37", fs, 1400.0, 1.0);
        // The 49 s transmission starting at 1 s cannot fit in a window
        // starting at 12 s of the 60 s buffer.
        let late = Jt9Config {
            search_start_s: 12.0,
            search_end_s: 20.0,
            ..Jt9Config::default()
        };
        let early = decode_jt9(&audio, fs, &late);
        assert!(
            early.is_empty(),
            "decoded a transmission before search_start_s: {early:?}"
        );
        let okay = Jt9Config {
            search_start_s: 0.5,
            search_end_s: 2.0,
            ..Jt9Config::default()
        };
        assert_eq!(decode_jt9(&audio, fs, &okay).len(), 1);
    }

    #[test]
    fn decodes_synthetic_jt9_submodes() {
        let fs = 12_000.0;
        for submode in [1u8, 2, 3, 4, 7] {
            let audio = synth_sub("K1ABC W9XYZ EN37", fs, 1000.0, 1.0, submode);
            let config = Jt9Config {
                submode,
                ..Jt9Config::default()
            };
            let msgs = decode_jt9(&audio, fs, &config);
            assert_eq!(msgs.len(), 1, "submode {submode}: {msgs:?}");
            assert_eq!(msgs[0].message, "K1ABC W9XYZ EN37");
            assert!(
                (msgs[0].freq_hz - 1000.0).abs() < 1.0,
                "submode {submode} freq {}",
                msgs[0].freq_hz
            );
        }
    }
}
