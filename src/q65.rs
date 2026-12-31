//! Q65 65-tone MFSK decoder.
//!
//! Q65 uses 85 channel symbols: 22 sync symbols at tone 0 and 63 data symbols
//! carrying a shortened q-ary RA code (15,65) over GF(64) with a punctured
//! 12-bit CRC.  Supported T/R periods are 15, 30, 60, 120 and 300 s; submodes
//! A..E scale the tone spacing by 1, 2, 4, 8 and 16.

use crate::ft8::{decode_payload, fft};

#[path = "q65_tables.rs"]
mod q65_tables;
use q65_tables::*;

const FS: f64 = 12_000.0;
const NSYM: usize = 85;
const NDATA: usize = 63;
const M: usize = 64;
const V: usize = 65;
const C: usize = 116;
const MAXITERS: usize = 40;
const SYNC_POS: [usize; 22] = [
    0, 8, 11, 12, 14, 21, 22, 25, 26, 32, 34, 37, 45, 49, 54, 59, 61, 65, 68, 73, 75, 84,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q65Period {
    T15,
    T30,
    T60,
    T120,
    T300,
}

impl Q65Period {
    pub fn seconds(self) -> f64 {
        match self {
            Self::T15 => 15.0,
            Self::T30 => 30.0,
            Self::T60 => 60.0,
            Self::T120 => 120.0,
            Self::T300 => 300.0,
        }
    }
    pub fn nsps(self) -> usize {
        match self {
            Self::T15 => 1800,
            Self::T30 => 3600,
            Self::T60 => 7200,
            Self::T120 => 16000,
            Self::T300 => 41472,
        }
    }
    pub fn baud(self) -> f64 {
        FS / self.nsps() as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q65Submode {
    A,
    B,
    C,
    D,
    E,
}

impl Q65Submode {
    pub fn spacing_mult(self) -> f64 {
        match self {
            Self::A => 1.0,
            Self::B => 2.0,
            Self::C => 4.0,
            Self::D => 8.0,
            Self::E => 16.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Q65Config {
    pub period: Q65Period,
    pub submode: Q65Submode,
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub search_start_s: f64,
    pub search_end_s: f64,
}

impl Default for Q65Config {
    fn default() -> Self {
        Self {
            period: Q65Period::T15,
            submode: Q65Submode::A,
            freq_min_hz: 200.0,
            freq_max_hz: 2800.0,
            search_start_s: 0.0,
            search_end_s: 2.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Q65Message {
    pub time_s: f64,
    pub freq_hz: f64,
    pub message: String,
    pub payload: [u8; 10],
    pub sync_score: f32,
    pub iterations: usize,
    /// Per-message SNR estimate in a 2500 Hz noise bandwidth (dB).
    pub snr_db: f32,
}

fn qra_encode(input: &[u8; 15]) -> [u8; 65] {
    let mut out = [0u8; 65];
    out[..15].copy_from_slice(input);
    let mut chk = 0u8;
    for k in 0..50 {
        let t = input[Q65_ACC_IDX[k]];
        if t != 0 {
            let l = Q65_LOG[t as usize] as usize + Q65_ACC_WLOG[k];
            chk ^= Q65_EXP[l % 63];
        }
        out[15 + k] = chk;
    }
    out
}

fn crc12(message: &[u8; 13]) -> (u8, u8) {
    let mut sr: u32 = 0;
    for &x in message {
        let mut t = x as u32;
        for _ in 0..6 {
            if (t ^ sr) & 1 != 0 {
                sr = (sr >> 1) ^ 0xF01;
            } else {
                sr >>= 1;
            }
            t >>= 1;
        }
    }
    ((sr & 0x3F) as u8, ((sr >> 6) & 0x3F) as u8)
}

/// Encode a 77-bit FT8-style payload to the 85 Q65 channel tones.
pub fn encode_tones(payload: &[u8; 10]) -> [u8; 85] {
    let mut msg = [0u8; 13];
    for i in 0..13 {
        let mut v = 0u8;
        for b in 0..6 {
            let bit_idx = i * 6 + b;
            let bit = if bit_idx < 77 {
                (payload[bit_idx / 8] >> (7 - bit_idx % 8)) & 1
            } else {
                0
            };
            v = (v << 1) | bit;
        }
        msg[i] = v;
    }
    let (c0, c1) = crc12(&msg);
    let mut full = [0u8; 15];
    full[..13].copy_from_slice(&msg);
    full[13] = c0;
    full[14] = c1;
    let cw = qra_encode(&full);
    let mut short = [0u8; NDATA];
    short[..13].copy_from_slice(&cw[..13]);
    short[13..].copy_from_slice(&cw[15..65]);
    let mut tones = [0u8; NSYM];
    let mut si = 0usize;
    for (i, tone) in tones.iter_mut().enumerate() {
        if SYNC_POS.contains(&i) {
            *tone = 0;
        } else {
            *tone = short[si] + 1;
            si += 1;
        }
    }
    tones
}

fn resample_to_12k(input: &[f32], sample_rate: f64) -> Vec<f32> {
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

fn fwht(x: &mut [f32; M]) {
    let mut len = 1usize;
    while len < M {
        let step = len * 2;
        let mut i = 0;
        while i < M {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
}

fn permute_forward(src: &[f32; M], w: usize) -> [f32; M] {
    let mut dst = [0.0f32; M];
    let base = w * M;
    for i in 0..M {
        dst[i] = src[Q65_PMAT[base + i] as usize];
    }
    dst
}

fn permute_backward(src: &[f32; M], w: usize) -> [f32; M] {
    let mut dst = [0.0f32; M];
    let base = w * M;
    for i in 0..M {
        dst[Q65_PMAT[base + i] as usize] = src[i];
    }
    dst
}

fn pd_max(p: &[f32; M]) -> f32 {
    let mut m = 0.0f32;
    for &v in p {
        if v >= m {
            m = v;
        }
    }
    m
}

fn pd_argmax(p: &[f32; M]) -> usize {
    let mut m = 0.0f32;
    let mut idx = 0usize;
    for i in (0..M).rev() {
        if p[i] >= m {
            m = p[i];
            idx = i;
        }
    }
    idx
}

fn normalize(p: &mut [f32; M]) {
    let sum: f32 = p.iter().sum();
    if sum <= 0.0 {
        p.fill(1.0 / M as f32);
    } else {
        let inv = 1.0 / sum;
        for v in p.iter_mut() {
            *v *= inv;
        }
    }
}

fn qra_extrinsic(pix: &[[f32; M]; V], maxiter: usize) -> (bool, usize, Vec<[f32; M]>) {
    let mut v2c = vec![[0.0f32; M]; 216];
    let mut c2v = vec![[0.0f32; M]; 216];
    // First V c->v messages are the variable intrinsic copies.
    for nv in 0..V {
        c2v[nv] = pix[nv];
    }
    for nv in 0..V {
        let deg = Q65_VDEG[nv];
        let base = nv * 5;
        for k in 1..deg {
            let imsg = Q65_V2CMIDX[base + k] as usize;
            v2c[imsg] = pix[nv];
        }
    }
    let mut converged = false;
    let mut used = 0usize;
    for nit in 0..maxiter {
        // check -> variable
        for nc in V..C {
            let deg = Q65_CDEG[nc];
            let base = nc * 3;
            for k in 0..deg {
                let imsg = Q65_C2VMIDX[base + k] as usize;
                fwht(&mut v2c[imsg]);
            }
            for k in 0..deg {
                let mut msgout = [1.0f32 / M as f32; M];
                for kk in 0..deg {
                    if kk != k {
                        let imsg = Q65_C2VMIDX[base + kk] as usize;
                        let src = v2c[imsg];
                        for i in 0..M {
                            msgout[i] *= src[i];
                        }
                    }
                }
                msgout[0] += 1e-7;
                fwht(&mut msgout);
                let imsg = Q65_C2VMIDX[base + k] as usize;
                let w = Q65_MSGW[imsg];
                c2v[imsg] = if w == 0 {
                    msgout
                } else {
                    permute_backward(&msgout, w)
                };
            }
        }
        // variable -> check
        for nv in 0..V {
            let deg = Q65_VDEG[nv];
            let base = nv * 5;
            for k in 0..deg {
                let mut msgout = [1.0f32 / M as f32; M];
                for kk in 0..deg {
                    if kk != k {
                        let imsg = Q65_V2CMIDX[base + kk] as usize;
                        let src = c2v[imsg];
                        for i in 0..M {
                            msgout[i] *= src[i];
                        }
                    }
                }
                normalize(&mut msgout);
                let imsg = Q65_V2CMIDX[base + k] as usize;
                let w = Q65_MSGW[imsg];
                v2c[imsg] = if w == 0 {
                    msgout
                } else {
                    permute_forward(&msgout, w)
                };
            }
        }
        let mut totex = 0.0f32;
        for nv in 0..V {
            totex += pd_max(&v2c[nv]);
        }
        used = nit + 1;
        if totex > V as f32 - 0.01 {
            converged = true;
            break;
        }
    }
    (converged, used, v2c)
}

fn bessel_intrinsics(energies: &[[f32; M]; NDATA]) -> [[f32; M]; NDATA] {
    let esno_metric: f32 = 6.0 * (13.0 / 63.0) * 10f32.powf(2.8 / 10.0);
    let mut amps = [[0.0f32; M]; NDATA];
    let mut rsum = 0.0f64;
    for s in 0..NDATA {
        for t in 0..M {
            let a = energies[s][t].max(0.0).sqrt();
            amps[s][t] = a;
            rsum += a as f64;
        }
    }
    let avg = (rsum / (NDATA * M) as f64) as f32;
    let sigma = (avg / (1.0 + esno_metric / M as f32) / 2.0)
        .max(1e-12)
        .sqrt();
    let cmetric = (2.0 * esno_metric).sqrt() / sigma;
    let mut out = amps;
    for s in 0..NDATA {
        for t in 0..M {
            let v = out[s][t] * cmetric;
            let vsq = v * v;
            let mut logio = vsq * (v + 0.039) / (vsq * 0.9931 + v * 2.6936 + 0.5185);
            if logio > 80.0 {
                logio = 80.0;
            }
            out[s][t] = logio.exp();
        }
        normalize(&mut out[s]);
    }
    out
}

fn build_prefix(audio: &[f32], f0: f64) -> Vec<[f64; 2]> {
    let n = audio.len();
    let mut out = Vec::with_capacity(n + 1);
    let w = 2.0 * std::f64::consts::PI * f0 / FS;
    let cw = w.cos();
    let sw = w.sin();
    let mut cr = 1.0f64;
    let mut ci = 0.0f64;
    let mut accr = 0.0f64;
    let mut acci = 0.0f64;
    out.push([0.0, 0.0]);
    for &x in audio {
        let xf = x as f64;
        accr += xf * cr;
        acci -= xf * ci;
        let nr = cr * cw - ci * sw;
        let ni = cr * sw + ci * cw;
        cr = nr;
        ci = ni;
        out.push([accr, acci]);
    }
    out
}

#[inline]
fn prefix_energy(p: &[[f64; 2]], start: usize, len: usize) -> f64 {
    let a = p[start];
    let b = p[start + len];
    let dr = b[0] - a[0];
    let di = b[1] - a[1];
    dr * dr + di * di
}

fn sync_score_at(prefix: &[[f64; 2]], t0: usize, nsps: usize) -> f64 {
    let mut s = 0.0f64;
    for &pos in &SYNC_POS {
        s += prefix_energy(prefix, t0 + pos * nsps, nsps);
    }
    s
}

fn tone_energy(audio: &[f32], start: usize, len: usize, freq: f64) -> f32 {
    let w = 2.0 * std::f64::consts::PI * freq / FS;
    let cw = w.cos();
    let sw = w.sin();
    let phase = w * start as f64;
    let mut cr = phase.cos();
    let mut ci = phase.sin();
    let mut ar = 0.0f64;
    let mut ai = 0.0f64;
    for i in 0..len {
        let x = audio[start + i] as f64;
        ar += x * cr;
        ai -= x * ci;
        let nr = cr * cw - ci * sw;
        let ni = cr * sw + ci * cw;
        cr = nr;
        ci = ni;
    }
    (ar * ar + ai * ai) as f32
}

fn find_candidates(audio: &[f32], config: &Q65Config, spacing: f64) -> Vec<f64> {
    let n = audio.len();
    if n < 4096 {
        return Vec::new();
    }
    let nfft = n.next_power_of_two();
    let mut re = vec![0.0f32; nfft];
    let mut im = vec![0.0f32; nfft];
    let mut total = 0.0f64;
    for i in 0..n {
        let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos();
        let x = audio[i] as f64;
        total += x * x;
        re[i] = audio[i] * w;
    }
    if total < 1e-12 {
        return Vec::new();
    }
    fft(&mut re, &mut im);
    let df = FS / nfft as f64;
    let bmin = ((config.freq_min_hz.max(20.0) / df).floor() as usize).max(2);
    let bmax = (((config.freq_max_hz + 64.0 * spacing) / df).ceil() as usize).min(nfft / 2 - 2);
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
    let min_sep = (spacing * 1.5).max(0.5);
    for (f, _) in peaks {
        if sel.iter().any(|&g| (f - g).abs() < min_sep) {
            continue;
        }
        sel.push(f);
        if sel.len() >= 4 {
            break;
        }
    }
    sel
}

fn decode_energies(energies: &[[f32; M]; NDATA]) -> Option<([u8; 10], String, usize)> {
    let probs = bessel_intrinsics(energies);
    let mut pix = [[1.0f32 / M as f32; M]; V];
    for i in 0..13 {
        pix[i] = probs[i];
    }
    for i in 15..65 {
        pix[i] = probs[i - 2];
    }
    let (ok, iters, v2c) = qra_extrinsic(&pix, MAXITERS);
    if !ok {
        return None;
    }
    let mut msg = [0u8; 15];
    for k in 0..15 {
        let mut post = [0.0f32; M];
        for i in 0..M {
            post[i] = v2c[k][i] * pix[k][i];
        }
        msg[k] = pd_argmax(&post) as u8;
    }
    let mut first13 = [0u8; 13];
    first13.copy_from_slice(&msg[..13]);
    let (c0, c1) = crc12(&first13);
    if c0 != msg[13] || c1 != msg[14] {
        return None;
    }
    let mut payload = [0u8; 10];
    for i in 0..77 {
        let bit = (msg[i / 6] >> (5 - i % 6)) & 1;
        if bit != 0 {
            payload[i / 8] |= 0x80 >> (i % 8);
        }
    }
    let text = decode_payload(&payload);
    Some((payload, text, iters))
}

/// Decode Q65 transmissions in an audio slot.
pub fn decode_q65(samples: &[f32], sample_rate: f64, config: &Q65Config) -> Vec<Q65Message> {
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
    let frame_len = NSYM * nsps;
    if audio.len() <= frame_len {
        return Vec::new();
    }
    let spacing = config.period.baud() * config.submode.spacing_mult();
    let candidates = find_candidates(audio, config, spacing);
    if candidates.is_empty() {
        return Vec::new();
    }
    let data_pos: Vec<usize> = (0..NSYM).filter(|p| !SYNC_POS.contains(p)).collect();
    let start_min = (config.search_start_s.max(0.0) * FS) as usize;
    let max_t0 = audio.len() - frame_len;
    let start_max = ((config.search_end_s.max(0.0) * FS) as usize).min(max_t0);
    if start_max < start_min {
        return Vec::new();
    }
    let mut out: Vec<Q65Message> = Vec::new();
    for f0 in candidates {
        let prefix = build_prefix(audio, f0);
        let mut best_score = f64::NEG_INFINITY;
        let mut best_t0 = start_min;
        let coarse = 32usize;
        let mut t0 = start_min;
        while t0 <= start_max {
            let s = sync_score_at(&prefix, t0, nsps);
            if s > best_score {
                best_score = s;
                best_t0 = t0;
            }
            t0 += coarse;
        }
        let lo = best_t0.saturating_sub(coarse).max(start_min);
        let hi = (best_t0 + coarse).min(start_max);
        for t in lo..=hi {
            let s = sync_score_at(&prefix, t, nsps);
            if s > best_score {
                best_score = s;
                best_t0 = t;
            }
        }
        // Extract the 64 data-tone energies for each of the 63 data symbols.
        let mut energies = [[0.0f32; M]; NDATA];
        for (s_idx, &pos) in data_pos.iter().enumerate() {
            let st = best_t0 + pos * nsps;
            for t in 0..M {
                let freq = f0 + (t as f64 + 1.0) * spacing;
                if freq >= FS / 2.0 - 20.0 {
                    energies[s_idx][t] = 0.0;
                } else {
                    energies[s_idx][t] = tone_energy(audio, st, nsps, freq);
                }
            }
        }
        let data_sum: f64 = energies
            .iter()
            .flat_map(|r| r.iter())
            .map(|&v| v as f64)
            .sum();
        let avg_data = (data_sum / (NDATA * M) as f64).max(1e-18);
        let avg_sync = (best_score / SYNC_POS.len() as f64).max(0.0);
        let sync_ratio = (avg_sync / avg_data) as f32;
        if sync_ratio < 2.0 {
            continue;
        }
        if let Some((payload, text, iterations)) = decode_energies(&energies) {
            let m = M as f64;
            let es = ((avg_sync - avg_data).max(0.0) / (1.0 - 1.0 / m)).max(0.0);
            let en = (avg_data - es / m).max(1e-18);
            let ratio = (es / en) * (config.period.baud() / 2500.0);
            let snr_db = (10.0 * ratio.max(1e-6).log10()) as f32;
            if !out.iter().any(|m| m.message == text) {
                out.push(Q65Message {
                    time_s: best_t0 as f64 / FS,
                    freq_hz: f0,
                    message: text,
                    payload,
                    sync_score: sync_ratio,
                    iterations,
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

    fn synth(
        tones: &[u8; NSYM],
        fs: f64,
        f0: f64,
        spacing: f64,
        lead_s: f64,
        slot_s: f64,
        nsps: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; (slot_s * fs) as usize];
        let sps = ((nsps as f64) * fs / FS).round() as usize;
        let start = (lead_s * fs) as usize;
        let mut phase = 0.0f64;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = f0 + tone as f64 * spacing;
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
    fn encode_decode_hard_symbols_roundtrip() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        // Build perfect one-hot energies from the encoded tones' data symbols.
        let mut energies = [[0.0f32; M]; NDATA];
        let mut si = 0usize;
        for (i, &tone) in tones.iter().enumerate() {
            if SYNC_POS.contains(&i) {
                continue;
            }
            energies[si][tone as usize - 1] = 100.0;
            si += 1;
        }
        let (p, text, _) = decode_energies(&energies).expect("decode hard symbols");
        assert_eq!(p, payload);
        assert_eq!(text, "K1ABC W9XYZ EN37");
        assert_eq!(SYNC_POS.len() + NDATA, NSYM);
    }

    #[test]
    fn corrects_ten_symbol_errors() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let tones = encode_tones(&payload);
        let mut energies = [[0.0f32; M]; NDATA];
        let mut data_tones = Vec::new();
        for (i, &tone) in tones.iter().enumerate() {
            if !SYNC_POS.contains(&i) {
                data_tones.push(tone as usize - 1);
            }
        }
        for (s, &t) in data_tones.iter().enumerate() {
            energies[s].fill(1.0);
            energies[s][t] = 50.0;
        }
        for &(s, wrong) in &[
            (0usize, 3usize),
            (7, 11),
            (15, 0),
            (23, 63),
            (31, 42),
            (40, 20),
            (48, 5),
            (55, 60),
            (59, 17),
            (62, 30),
        ] {
            let real = data_tones[s];
            energies[s][real] = 1.0;
            energies[s][wrong] = 50.0;
        }
        let (p, text, _) = decode_energies(&energies).expect("decode with errors");
        assert_eq!(p, payload);
        assert_eq!(text, "CQ K1ABC FN20");
    }

    #[test]
    fn decodes_synthetic_q65_15a() {
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let nsps = Q65Period::T15.nsps();
        let spacing = Q65Period::T15.baud();
        // synth() assumes T15 symbol length.
        let audio = synth(&tones, FS, 1000.0, spacing, 0.5, 15.0, nsps);
        let cfg = Q65Config::default();
        let msgs = decode_q65(&audio, FS, &cfg);
        let m = msgs
            .iter()
            .find(|m| m.message == "K1ABC W9XYZ EN37")
            .unwrap_or_else(|| panic!("no decode: {msgs:?} nsps {nsps}"));
        assert!(
            (m.freq_hz - 1000.0).abs() < spacing / 2.0,
            "freq {}",
            m.freq_hz
        );
        assert!((m.time_s - 0.5).abs() < 0.1, "time {}", m.time_s);
        assert!(m.sync_score > 2.0);
    }

    #[test]
    fn decodes_synthetic_q65_15a_at_48k() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let tones = encode_tones(&payload);
        let spacing = Q65Period::T15.baud();
        let audio = synth(
            &tones,
            48_000.0,
            1400.0,
            spacing,
            0.5,
            15.0,
            Q65Period::T15.nsps(),
        );
        let cfg = Q65Config::default();
        let msgs = decode_q65(&audio, 48_000.0, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "{msgs:?}"
        );
    }

    #[test]
    fn decodes_synthetic_q65_30a_and_15b() {
        // 30 s period, submode A
        let payload = encode_standard("K1ABC", "W9XYZ", "EN37");
        let tones = encode_tones(&payload);
        let nsps = Q65Period::T30.nsps();
        let spacing = Q65Period::T30.baud();
        let audio = synth(&tones, FS, 800.0, spacing, 0.5, 30.0, nsps);
        let cfg = Q65Config {
            period: Q65Period::T30,
            submode: Q65Submode::A,
            search_end_s: 2.0,
            ..Q65Config::default()
        };
        let msgs = decode_q65(&audio, FS, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "30A: {msgs:?}"
        );

        // 15 s period, submode B (wider tone spacing)
        let nsps = Q65Period::T15.nsps();
        let spacing = Q65Period::T15.baud() * Q65Submode::B.spacing_mult();
        let audio = synth(&tones, FS, 1000.0, spacing, 0.5, 15.0, nsps);
        let cfg = Q65Config {
            period: Q65Period::T15,
            submode: Q65Submode::B,
            search_end_s: 2.0,
            ..Q65Config::default()
        };
        let msgs = decode_q65(&audio, FS, &cfg);
        assert!(
            msgs.iter().any(|m| m.message == "K1ABC W9XYZ EN37"),
            "15B: {msgs:?}"
        );
    }
}
