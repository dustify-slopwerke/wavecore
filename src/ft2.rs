//! FT2 fast 2-FSK decoder (75 baud, 144 symbols, 1.92 s burst).
//!
//! FT2 uses 16 fixed sync symbols (`s16`) followed by an LDPC(128,90)
//! codeword from the same 77-bit message + CRC-13 encoder as MSK144.  The
//! modulation is 2-GFSK with modulation index 0.8 (tones at ±30 Hz around
//! the audio centre frequency).

use crate::ft8::{decode_payload, fft};
use crate::msk144::{generator_rows, ldpc_decode};

const FS: f64 = 12_000.0;
const SYMBOL_SAMPLES: usize = 160;
const NSYM: usize = 144;
const SYNC_SYMBOLS: usize = 16;
const BAUD: f64 = FS / SYMBOL_SAMPLES as f64; // 75 baud
const DEVIATION_HZ: f64 = 0.4 * BAUD; // h = 0.8 -> ±30 Hz
const S16: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0];

#[derive(Clone, Debug)]
pub struct Ft2Config {
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub search_start_s: f64,
    pub search_end_s: f64,
}

impl Default for Ft2Config {
    fn default() -> Self {
        Self {
            freq_min_hz: 200.0,
            freq_max_hz: 2800.0,
            search_start_s: 0.0,
            search_end_s: 1.2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Ft2Message {
    pub time_s: f64,
    pub freq_hz: f64,
    pub message: String,
    pub payload: [u8; 10],
    pub sync_score: f32,
    /// Per-message SNR estimate in a 2500 Hz noise bandwidth (dB).
    pub snr_db: f32,
}

fn resample_to_12k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    crate::ft8::resample_to(input, sample_rate, FS, 5_500.0)
}

fn find_candidates(audio: &[f32], config: &Ft2Config) -> Vec<f64> {
    let slice_len = audio.len().min((2.5 * FS) as usize);
    if slice_len < 2048 {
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
    let bmin = ((config.freq_min_hz.max(50.0) - DEVIATION_HZ) / df).floor() as usize;
    let bmax = (((config.freq_max_hz + DEVIATION_HZ) / df).ceil() as usize).min(n / 2 - 2);
    let bmin = bmin.max(1);
    if bmax <= bmin {
        return Vec::new();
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
    let mut top: Vec<(f64, f64)> = Vec::new();
    for (f, p) in peaks {
        if top.iter().any(|&(g, _)| (f - g).abs() < 4.0) {
            continue;
        }
        top.push((f, p));
        if top.len() >= 24 {
            break;
        }
    }
    let mut out: Vec<f64> = Vec::new();
    // Prefer the midpoint of a high-power tone pair separated near 2*deviation.
    let mut best_pair: Option<(f64, f64)> = None;
    for i in 0..top.len() {
        for j in i + 1..top.len() {
            let sep = (top[i].0 - top[j].0).abs();
            let penalty = ((sep - 2.0 * DEVIATION_HZ as f64) / 12.0).powi(2);
            let score = (top[i].1 + top[j].1) / (1.0 + penalty);
            if sep > 20.0 && sep < 140.0 && best_pair.as_ref().is_none_or(|&(_, bs)| score > bs) {
                best_pair = Some(((top[i].0 + top[j].0) / 2.0, score));
            }
        }
    }
    if let Some((mid, _)) = best_pair {
        let fc = mid.clamp(config.freq_min_hz, config.freq_max_hz);
        out.push(fc);
    }
    for &(p, _) in top.iter().take(3) {
        for off in [-DEVIATION_HZ, DEVIATION_HZ, 0.0] {
            let fc = p - off;
            if fc < config.freq_min_hz - 1.0 || fc > config.freq_max_hz + 1.0 {
                continue;
            }
            if out.iter().any(|&g| (g - fc).abs() < 1.5) {
                continue;
            }
            out.push(fc);
        }
    }
    out.truncate(8);
    out
}

struct TwoTonePrefix {
    data: Vec<[f32; 4]>,
}

impl TwoTonePrefix {
    fn new(audio: &[f32], fc: f64) -> Self {
        let n = audio.len();
        let mut data = vec![[0.0f32; 4]; n + 1];
        let mut acc = [0.0f64; 4];
        let freqs = [fc - DEVIATION_HZ, fc + DEVIATION_HZ];
        let mut rot = [(1.0f64, 0.0f64); 2];
        let mut phases = [(0.0f64, 0.0f64); 2];
        for t in 0..2 {
            let w = 2.0 * std::f64::consts::PI * freqs[t] / FS;
            phases[t] = w.sin_cos();
        }
        for i in 0..n {
            let x = audio[i] as f64;
            for t in 0..2 {
                let (sw, cw) = phases[t];
                let (c, s) = rot[t];
                acc[t * 2] += x * c;
                acc[t * 2 + 1] -= x * s;
                let nc = c * cw - s * sw;
                let ns = s * cw + c * sw;
                rot[t] = (nc, ns);
            }
            data[i + 1] = [acc[0] as f32, acc[1] as f32, acc[2] as f32, acc[3] as f32];
        }
        Self { data }
    }

    #[inline]
    fn amps(&self, start: usize, len: usize) -> (f64, f64) {
        let a = &self.data[start];
        let b = &self.data[start + len];
        let dr0 = (b[0] - a[0]) as f64;
        let di0 = (b[1] - a[1]) as f64;
        let dr1 = (b[2] - a[2]) as f64;
        let di1 = (b[3] - a[3]) as f64;
        (
            (dr0 * dr0 + di0 * di0).sqrt(),
            (dr1 * dr1 + di1 * di1).sqrt(),
        )
    }
}

fn timing_score(pref: &TwoTonePrefix, t0: usize) -> f64 {
    let mut score = 0.0f64;
    for k in 0..SYNC_SYMBOLS {
        let a = t0 + k * SYMBOL_SAMPLES;
        if a + SYMBOL_SAMPLES > pref.data.len() - 1 {
            return f64::NEG_INFINITY;
        }
        let (lo, hi) = pref.amps(a, SYMBOL_SAMPLES);
        let diff = (hi - lo) / (hi + lo + 1e-12);
        score += if S16[k] == 1 { diff } else { -diff };
    }
    score
}

fn decode_at(
    pref: &TwoTonePrefix,
    t0: usize,
    rows: &[Vec<usize>],
) -> Option<(String, [u8; 10], Vec<u8>)> {
    let mut soft = [0.0f64; NSYM];
    for k in 0..NSYM {
        let a = t0 + k * SYMBOL_SAMPLES;
        if a + SYMBOL_SAMPLES > pref.data.len() - 1 {
            return None;
        }
        let (lo, hi) = pref.amps(a, SYMBOL_SAMPLES);
        soft[k] = hi - lo;
    }
    let mut nbadsync = 0u8;
    for k in 0..SYNC_SYMBOLS {
        let bit = if soft[k] >= 0.0 { 1u8 } else { 0u8 };
        if bit != S16[k] {
            nbadsync += 1;
        }
    }
    if nbadsync > 6 {
        return None;
    }
    let mut data = [0.0f64; 128];
    data.copy_from_slice(&soft[16..144]);
    let mean = data.iter().sum::<f64>() / 128.0;
    let var = data.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 128.0;
    let sig = var.max(1e-18).sqrt();
    let mut llr = [0.0f64; 128];
    for i in 0..128 {
        llr[i] = 2.0 * ((data[i] - mean) / sig) / (0.80 * 0.80);
    }
    let cw = ldpc_decode(llr, rows, 40)?;
    let mut payload = [0u8; 10];
    for i in 0..77 {
        if cw[i] & 1 != 0 {
            payload[i / 8] |= 0x80 >> (i % 8);
        }
    }
    let mut tones = vec![0u8; NSYM];
    tones[..SYNC_SYMBOLS].copy_from_slice(&S16);
    tones[SYNC_SYMBOLS..].copy_from_slice(&cw);
    Some((decode_payload(&payload), payload, tones))
}

fn ft2_corr_energy(audio: &[f32], start: usize, len: usize, freq: f64) -> f64 {
    if start + len > audio.len() {
        return 0.0;
    }
    let w = 2.0 * std::f64::consts::PI * freq / FS;
    let (sw, cw) = w.sin_cos();
    let mut cr = 1.0f64;
    let mut ci = 0.0f64;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for &x in &audio[start..start + len] {
        let xf = x as f64;
        re += xf * cr;
        im -= xf * ci;
        let nr = cr * cw - ci * sw;
        let ni = cr * sw + ci * cw;
        cr = nr;
        ci = ni;
    }
    re * re + im * im
}

fn ft2_snr_db(audio: &[f32], t0: usize, fc: f64, tones: &[u8]) -> f32 {
    let tone_freq = |tone: u8| -> f64 {
        if tone == 0 {
            fc - DEVIATION_HZ as f64
        } else {
            fc + DEVIATION_HZ as f64
        }
    };
    // Refine timing around the decoder result using the expected tone
    // energies of all active symbols (skip the first ramped symbol).
    let mut best_t0 = t0;
    let mut best_e = f64::NEG_INFINITY;
    let center = t0 as i64;
    for off in -16i64..=16 {
        let cand = center + off;
        if cand < 0 {
            continue;
        }
        let cand = cand as usize;
        let mut e = 0.0f64;
        let mut ok = true;
        for k in 1..NSYM {
            let a = cand + k * SYMBOL_SAMPLES;
            if a + SYMBOL_SAMPLES > audio.len() {
                ok = false;
                break;
            }
            e += ft2_corr_energy(audio, a, SYMBOL_SAMPLES, tone_freq(tones[k]));
        }
        if ok && e > best_e {
            best_e = e;
            best_t0 = cand;
        }
    }
    let mut signal_sum = 0.0f64;
    for k in 1..NSYM {
        let a = best_t0 + k * SYMBOL_SAMPLES;
        signal_sum += ft2_corr_energy(audio, a, SYMBOL_SAMPLES, tone_freq(tones[k]));
    }
    let signal_avg = signal_sum / (NSYM - 1) as f64;

    // Estimate noise at frequencies well outside the ~150 Hz GFSK
    // occupancy, using the same per-symbol correlation window.
    let mut probe_freqs: Vec<f64> = Vec::new();
    for &off in &[1000.0, -1000.0, 1200.0, -1200.0, 1400.0, -1400.0, 1600.0, -1600.0] {
        let f = fc + off;
        if (300.0..=2750.0).contains(&f) {
            probe_freqs.push(f);
            if probe_freqs.len() == 4 {
                break;
            }
        }
    }
    if probe_freqs.len() < 2 {
        probe_freqs.clear();
        for &off in &[1000.0, -1000.0, 1200.0, -1200.0, 1400.0, -1400.0, 1600.0, -1600.0] {
            let f = fc + off;
            if (100.0..=FS * 0.49).contains(&f) {
                probe_freqs.push(f);
                if probe_freqs.len() == 4 {
                    break;
                }
            }
        }
    }
    let mut noise_sum = 0.0f64;
    let mut count = 0usize;
    for &f in &probe_freqs {
        for k in 0..NSYM {
            let a = best_t0 + k * SYMBOL_SAMPLES;
            if a + SYMBOL_SAMPLES > audio.len() {
                continue;
            }
            noise_sum += ft2_corr_energy(audio, a, SYMBOL_SAMPLES, f);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let noise_avg = (noise_sum / count as f64).max(1e-18);
    let ratio = ((signal_avg - noise_avg).max(0.0) / noise_avg) * (BAUD / 2500.0);
    (10.0 * ratio.max(1e-6).log10()) as f32
}

/// Decode FT2 fast 2-FSK bursts in an audio buffer (about 2.5 s).
pub fn decode_ft2(samples: &[f32], sample_rate: f64, config: &Ft2Config) -> Vec<Ft2Message> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_12k(samples, sample_rate);
    let frame_len = NSYM * SYMBOL_SAMPLES;
    if audio.len() <= frame_len {
        return Vec::new();
    }
    let candidates = find_candidates(&audio, config);
    if candidates.is_empty() {
        return Vec::new();
    }
    let start_min = (config.search_start_s.max(0.0) * FS) as usize;
    let max_t0 = audio.len() - frame_len;
    let start_max = ((config.search_end_s.max(0.0) * FS) as usize).min(max_t0);
    if start_max < start_min {
        return Vec::new();
    }
    let rows = generator_rows();
    let mut out: Vec<Ft2Message> = Vec::new();
    for fc in candidates {
        let pref = TwoTonePrefix::new(&audio, fc);
        let mut best_score = f64::NEG_INFINITY;
        let mut best_t0 = start_min;
        for t0 in start_min..=start_max {
            let s = timing_score(&pref, t0);
            if s > best_score {
                best_score = s;
                best_t0 = t0;
            }
        }
        if best_score < 4.0 {
            continue;
        }
        if let Some((message, payload, tones)) = decode_at(&pref, best_t0, &rows) {
            let snr_db = ft2_snr_db(&audio, best_t0, fc, &tones);
            if !out.iter().any(|m| m.message == message) {
                out.push(Ft2Message {
                    time_s: best_t0 as f64 / FS,
                    freq_hz: fc,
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
    use crate::msk144::encode_codeword;

    fn encode_tones(payload: &[u8; 10]) -> Vec<u8> {
        let mut bits77 = [0u8; 77];
        for i in 0..77 {
            bits77[i] = (payload[i / 8] >> (7 - i % 8)) & 1;
        }
        let rows = generator_rows();
        let cw = encode_codeword(&bits77, &rows);
        let mut tones = vec![0u8; NSYM];
        tones[..16].copy_from_slice(&S16);
        tones[16..].copy_from_slice(&cw);
        tones
    }

    fn synth(tones: &[u8], fs: f64, fc: f64, lead_s: f64) -> Vec<f32> {
        let total = (2.5 * fs) as usize;
        let mut out = vec![0.0f32; total];
        let sps = (fs / BAUD).round() as usize;
        let mut phase = 0.0f64;
        let start = (lead_s * fs) as usize;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = fc
                + if tone == 0 {
                    -DEVIATION_HZ
                } else {
                    DEVIATION_HZ
                };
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

    #[test]
    fn decodes_synthetic_ft2_burst() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let audio = synth(&tones, 12_000.0, 1000.0, 0.30);
        let msgs = decode_ft2(&audio, 12_000.0, &Ft2Config::default());
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "{msgs:?}"
        );
        let m = msgs
            .iter()
            .find(|m| m.message == "K1ABC W9XYZ EN37")
            .unwrap();
        assert!((m.freq_hz - 1000.0).abs() < 4.0, "freq {}", m.freq_hz);
        assert!((m.time_s - 0.30).abs() < 0.02, "time {}", m.time_s);
    }

    #[test]
    fn decodes_synthetic_ft2_at_48k() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let tones = encode_tones(&payload);
        let audio = synth(&tones, 48_000.0, 1500.0, 0.25);
        let msgs = decode_ft2(&audio, 48_000.0, &Ft2Config::default());
        assert!(
            msgs.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "{msgs:?}"
        );
    }

    fn erf_approx(x: f64) -> f64 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t)
                * (-ax * ax).exp();
        sign * y
    }

    fn synth_gfsk(tones: &[u8], fc: f64, lead_s: f64) -> Vec<f32> {
        let nwave = (NSYM + 2) * SYMBOL_SAMPLES;
        let mut dphi = vec![0.0f64; nwave];
        let c = std::f64::consts::PI * (2.0f64 / std::f64::consts::LN_2).sqrt();
        let pulse: Vec<f64> = (0..480usize)
            .map(|i| {
                let tt = (i as f64 - 239.5) / 160.0;
                0.5 * (erf_approx(c * (tt + 0.5)) - erf_approx(c * (tt - 0.5)))
            })
            .collect();
        let dphi_peak = 2.0 * std::f64::consts::PI * 0.4 / SYMBOL_SAMPLES as f64;
        for (j, &tone) in tones.iter().enumerate() {
            let sign = if tone == 0 { -1.0 } else { 1.0 };
            let ib = j * SYMBOL_SAMPLES;
            for i in 0..480usize {
                if ib + i < nwave {
                    dphi[ib + i] += dphi_peak * pulse[i] * sign;
                }
            }
        }
        let carrier = 2.0 * std::f64::consts::PI * fc / FS;
        let total = (2.5 * FS) as usize;
        let lead = (lead_s * FS) as usize;
        let mut out = vec![0.0f32; total];
        let mut phi = 0.0f64;
        for n in 0..nwave {
            let idx = lead + n;
            if idx >= total {
                break;
            }
            let w = dphi[n] + carrier;
            let mut env = 1.0;
            if n < 160 {
                env = 0.5 * (1.0 - (std::f64::consts::PI * n as f64 / 160.0).cos());
            } else if n >= (NSYM + 1) * 160 && n < (NSYM + 2) * 160 {
                let k = n - (NSYM + 1) * 160;
                env = 0.5 * (1.0 + (std::f64::consts::PI * k as f64 / 160.0).cos());
            }
            out[idx] = (env * (2.0f64).sqrt() * 0.25 * phi.sin()) as f32;
            phi += w;
        }
        out
    }

    #[test]
    fn decodes_gfsk_shaped_ft2_burst() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let audio = synth_gfsk(&tones, 1000.0, 0.30);
        let msgs = decode_ft2(&audio, 12_000.0, &Ft2Config::default());
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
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
