//! WSPR-15 decoder: the 8x slower, 15-minute variant of WSPR.
//!
//! WSPR-15 uses the same 162-symbol, 4-FSK, K=32 convolutional/Fano message
//! structure and sync vector as standard WSPR, with symbol duration 8x
//! longer (65536 samples/symbol at 12 kHz, ~0.183 Hz tone spacing, 884.7 s
//! transmission).  This module downconverts, filters the negative image,
//! time-compresses the slot by 8 (mapping the signal to standard WSPR
//! dimensions) and reuses [`crate::wspr::decode_wspr`].

use crate::wspr::{self, WsprConfig, WsprSpot};

const FS_OUT: f64 = 12_000.0;
const TARGET_HZ: f64 = 1500.0;
const COMPRESS: f64 = 8.0;

#[derive(Clone, Debug)]
pub struct Wspr15Config {
    /// Nominal audio centre frequency of the WSPR-15 signal (Hz).
    pub center_hz: f64,
    /// Half-width of the search range around `center_hz` (Hz, original).
    pub freq_margin_hz: f64,
    /// Earliest burst start in the original 15-minute buffer (s).
    pub search_start_s: f64,
    /// Latest burst start in the original buffer (s).
    pub search_end_s: f64,
    pub max_candidates: usize,
    /// Estimate the signal centre from the slot spectrum instead of using
    /// `center_hz` directly.
    pub auto_center: bool,
}

impl Default for Wspr15Config {
    fn default() -> Self {
        Self {
            center_hz: 1500.0,
            freq_margin_hz: 100.0,
            search_start_s: 0.0,
            search_end_s: 10.0,
            max_candidates: 24,
            auto_center: true,
        }
    }
}

fn resample_chunk_to_12k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - FS_OUT).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = FS_OUT / sample_rate;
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

fn estimate_center(audio: &[f32], sample_rate: f64) -> Option<f64> {
    let take = (60.0 * sample_rate) as usize;
    if audio.len() < (20.0 * sample_rate) as usize || take < 1024 {
        return None;
    }
    let take = take.min(audio.len());
    let chunk_count = if audio.len() >= take * 3 { 3 } else { 1 };
    let nfft = ((take as f64 * FS_OUT / sample_rate).floor() as usize).next_power_of_two();
    if nfft < 4096 {
        return None;
    }
    let mut power_sum = vec![0.0f64; nfft / 2];
    let mut re = vec![0.0f32; nfft];
    let mut im = vec![0.0f32; nfft];
    let mut used = 0usize;
    for ci in 0..chunk_count {
        let frac = if chunk_count == 1 {
            0.5
        } else {
            0.2 + 0.3 * ci as f64
        };
        let start = ((audio.len() as f64 * frac).round() as usize)
            .saturating_sub(take / 2)
            .min(audio.len() - take);
        let audio12 = resample_chunk_to_12k(&audio[start..start + take], sample_rate);
        if audio12.len() < 4096 {
            continue;
        }
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..audio12.len().min(nfft) {
            let w =
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / audio12.len() as f32).cos();
            re[i] = audio12[i] * w;
        }
        crate::ft8::fft(&mut re, &mut im);
        for k in 0..nfft / 2 {
            power_sum[k] += (re[k] as f64).powi(2) + (im[k] as f64).powi(2);
        }
        used += 1;
    }
    if used == 0 {
        return None;
    }
    let df = FS_OUT / nfft as f64;
    let spacing = crate::wspr::WSPR_SYMBOL_RATE / COMPRESS;
    let smooth_bins = ((spacing * 4.0 / df).round() as usize).max(3);
    let bmin = ((100.0 / df).floor() as usize).max(smooth_bins);
    let bmax = (((3000.0 + spacing * 2.0) / df).ceil() as usize).min(nfft / 2 - smooth_bins - 1);
    if bmax <= bmin {
        return None;
    }
    let power = |k: usize| -> f64 { power_sum.get(k).copied().unwrap_or(0.0) };
    let half = smooth_bins / 2;
    let mut best_sum = 0.0f64;
    let mut best_bin = bmin + half;
    let mut cur_sum = 0.0f64;
    for k in (bmin).saturating_sub(half)..=(bmin + half).min(nfft / 2 - 1) {
        cur_sum += power(k);
    }
    for center in bmin..=bmax {
        if center > bmin {
            let add = center + half;
            let rem = center.saturating_sub(half + 1);
            if add < nfft / 2 {
                cur_sum += power(add);
            }
            if center > half {
                cur_sum -= power(rem);
            }
        }
        if cur_sum > best_sum {
            best_sum = cur_sum;
            best_bin = center;
        }
    }
    if best_sum <= 0.0 {
        return None;
    }
    Some(best_bin as f64 * df)
}
fn compress_slot(samples: &[f32], sample_rate: f64, center_hz: f64) -> Vec<f32> {
    let n = samples.len();
    if n == 0 || sample_rate <= 0.0 {
        return Vec::new();
    }
    let lp_len = ((sample_rate / 8.0).round() as usize).max(3);
    let duration = n as f64 / sample_rate;
    let out_len = ((duration / COMPRESS) * FS_OUT).floor() as usize;
    if out_len == 0 {
        return Vec::new();
    }
    let pos_scale = COMPRESS * sample_rate / FS_OUT;
    let w_mix = 2.0 * std::f64::consts::PI * center_hz / sample_rate;
    let (sw_m, cw_m) = w_mix.sin_cos();
    let mut c = 1.0f64;
    let mut s = 0.0f64;
    // Ring buffer of complex downconverted input for the boxcar low-pass.
    let mut zring_re = vec![0.0f64; lp_len];
    let mut zring_im = vec![0.0f64; lp_len];
    let mut zsum_r = 0.0f64;
    let mut zsum_i = 0.0f64;
    // Ring buffer of filtered baseband samples (enough for cubic interpolation
    // between output sample positions).
    const RING: usize = 8;
    let mut f_ring = [(0.0f64, 0.0f64); RING];
    let w_out = 2.0 * std::f64::consts::PI * TARGET_HZ / FS_OUT;
    let (sw_o, cw_o) = w_out.sin_cos();
    let mut oc = 1.0f64;
    let mut os = 0.0f64;
    let mut out = vec![0.0f32; out_len];
    let mut next_m = 0usize;
    let get_f = |ring: &[(f64, f64); RING], idx: isize, cur: isize| -> (f64, f64) {
        let k = idx.clamp(cur - (RING as isize - 1), cur);
        ring[(k.rem_euclid(RING as isize)) as usize]
    };
    for i in 0..n {
        let x = samples[i] as f64;
        let zr = x * c;
        let zi = -x * s;
        let slot = i % lp_len;
        zsum_r += zr - zring_re[slot];
        zsum_i += zi - zring_im[slot];
        zring_re[slot] = zr;
        zring_im[slot] = zi;
        let nc = c * cw_m - s * sw_m;
        let ns = s * cw_m + c * sw_m;
        c = nc;
        s = ns;
        let norm = (zsum_r, zsum_i);
        let len_used = (i + 1).min(lp_len) as f64;
        f_ring[i % RING] = (norm.0 / len_used, norm.1 / len_used);
        let cur = i as isize;
        while next_m < out_len {
            let pos = next_m as f64 * pos_scale;
            let idx = pos.floor() as isize;
            if cur < idx + 2 {
                break;
            }
            let frac = pos - idx as f64;
            let p0 = get_f(&f_ring, idx - 1, cur);
            let p1 = get_f(&f_ring, idx, cur);
            let p2 = get_f(&f_ring, idx + 1, cur);
            let p3 = get_f(&f_ring, idx + 2, cur);
            let interp = |a0: f64, a1: f64, a2: f64, a3: f64| -> f64 {
                let a = -0.5 * a0 + 1.5 * a1 - 1.5 * a2 + 0.5 * a3;
                let b = a0 - 2.5 * a1 + 2.0 * a2 - 0.5 * a3;
                let cc = -0.5 * a0 + 0.5 * a2;
                ((a * frac + b) * frac + cc) * frac + a1
            };
            let zr_i = interp(p0.0, p1.0, p2.0, p3.0);
            let zi_i = interp(p0.1, p1.1, p2.1, p3.1);
            out[next_m] = ((zr_i * oc - zi_i * os) * 4.0) as f32;
            let nc = oc * cw_o - os * sw_o;
            let ns = os * cw_o + oc * sw_o;
            oc = nc;
            os = ns;
            next_m += 1;
        }
    }
    out
}

/// Decode WSPR-15 transmissions in a 15-minute mono audio buffer.
pub fn decode_wspr15(samples: &[f32], sample_rate: f64, config: &Wspr15Config) -> Vec<WsprSpot> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let center = if config.auto_center {
        estimate_center(samples, sample_rate).unwrap_or(config.center_hz)
    } else {
        config.center_hz
    };
    let compressed = compress_slot(samples, sample_rate, center);
    if compressed.is_empty() {
        return Vec::new();
    }
    let margin = config.freq_margin_hz.max(0.0) * COMPRESS;
    let sub_config = WsprConfig {
        freq_min_hz: (TARGET_HZ - margin).max(200.0),
        freq_max_hz: (TARGET_HZ + margin).min(2800.0),
        max_candidates: config.max_candidates,
        search_start_s: config.search_start_s / COMPRESS,
        search_end_s: config.search_end_s / COMPRESS,
    };
    let mut spots = wspr::decode_wspr_with_snr(&compressed, FS_OUT, &sub_config, true, 35.3);
    for spot in &mut spots {
        spot.time_s *= COMPRESS;
        spot.freq_hz = center + (spot.freq_hz - TARGET_HZ) / COMPRESS;
        spot.drift_hz /= COMPRESS as f32;
    }
    spots
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_synthetic_wspr15_burst() {
        let payload = wspr::pack_wspr("K1ABC", "FN42", 33).expect("pack");
        let symbols = wspr::encode_wspr_symbols(&payload);
        let fs = 3000.0f64;
        let center = 1200.0f64;
        let start_s = 1.0f64;
        let total = (900.0 * fs) as usize;
        let mut audio = vec![0.0f32; total];
        let rate = wspr::WSPR_SYMBOL_RATE / COMPRESS;
        let sps = fs / rate;
        let start = (start_s * fs) as usize;
        let mut phase = 0.0f64;
        for (k, &sym) in symbols.iter().enumerate() {
            let freq = center + (sym as f64 - 1.5) * rate;
            let w = 2.0 * std::f64::consts::PI * freq / fs;
            let a = start + (k as f64 * sps).round() as usize;
            let b = (start + ((k + 1) as f64 * sps).round() as usize).min(total);
            for sample in &mut audio[a..b] {
                phase += w;
                *sample = (phase.sin() * 0.25) as f32;
            }
        }
        let config = Wspr15Config::default();
        let spots = decode_wspr15(&audio, fs, &config);
        assert_eq!(spots.len(), 1, "spots: {spots:?}");
        let spot = &spots[0];
        assert_eq!(spot.callsign, "K1ABC");
        assert_eq!(spot.grid, "FN42");
        assert_eq!(spot.power_dbm, 33);
        assert!((spot.freq_hz - center).abs() < 0.5, "freq {}", spot.freq_hz);
        assert!((spot.time_s - start_s).abs() < 1.0, "dt {}", spot.time_s);
    }
}
