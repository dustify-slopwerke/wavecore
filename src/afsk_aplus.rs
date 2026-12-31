// SPDX-License-Identifier: GPL-2.0-or-later
// Close port of Dire Wolf's "A+" detector. Dire Wolf is Copyright (C)
// John Langner (WB2OSZ) and contributors, licensed GPL-2.0-or-later.
// See THIRD_PARTY_NOTICES.md.

//! A close port of Dire Wolf's "A+" 1200-baud detector.
//!
//! Reference architecture (Dire Wolf 1.8.2, profile A):
//!   real band-pass pre-filter 1014-2386 Hz (383 taps, rectangular window)
//!   -> independent mark/space complex mixers
//!   -> root-raised-cosine low-pass (alpha 0.20, 2.8 symbols)
//!   -> envelope magnitudes
//!   -> nine space gains from -6 dB to +12 dB
//!   -> one DPLL + HDLC deframer per gain
//!
//! The port is in the default ensemble as `aplus_rrc` with RRC enabled
//! (alpha 0.1, span 2.5 symbols, decimation 2).  The IIR fallback is much
//! less sensitive on de-emphasized audio; with the RRC path the detector
//! decodes every Dire Wolf A+ event on the WA8LMF test tracks, including the
//! weakest one that the other detectors miss.

use crate::afsk_mag::{EnvFilter, Fir, bandpass_taps, biquads_lowpass, rrc_taps};
use crate::hdlc::{DecodedFrame, HdlcConfig, HdlcDeframer, SoftBit};

#[derive(Clone, Debug)]
pub struct APlusConfig {
    pub sample_rate: f64,
    pub baud: f64,
    pub mark_hz: f64,
    pub space_hz: f64,
    pub decimation: u32,
    /// Band-pass pre-filter edges.
    pub pre_filter_low_hz: f64,
    pub pre_filter_high_hz: f64,
    /// Pre-filter taps (at the input rate).
    pub pre_filter_taps: usize,
    /// RRC roll-off and span in symbols.
    pub rrc_alpha: f32,
    pub rrc_span: f32,
    /// Space gains in linear units (not dB).
    pub gains: Vec<f32>,
    /// Initial DPLL phases per gain (fraction of a bit period).
    pub initial_phases: usize,
    /// DPLL gain per transition.
    pub pll_mu: f64,
    /// Integrate the demodulator output over each bit instead of sampling
    /// instantaneously at mid-bit.  Integration is a matched filter and is
    /// more robust on weak signals.
    pub integrate: bool,
    /// Use the RRC envelope filter (Dire Wolf) or a 6th-order Butterworth.
    pub use_rrc: bool,
    pub hdlc: HdlcConfig,
}

impl APlusConfig {
    pub fn direwolf(sample_rate: f64) -> Self {
        let gains = (0..9).map(|j| 0.5 * 8f32.powf(j as f32 / 8.0)).collect();
        Self {
            sample_rate,
            baud: 1200.0,
            mark_hz: 1200.0,
            space_hz: 2200.0,
            decimation: 4,
            pre_filter_low_hz: 1014.0,
            pre_filter_high_hz: 2386.0,
            pre_filter_taps: 383,
            rrc_alpha: 0.2,
            rrc_span: 2.8,
            gains,
            initial_phases: 32,
            pll_mu: 0.1,
            integrate: false,
            use_rrc: false,
            hdlc: HdlcConfig::default(),
        }
    }
}

struct Stream {
    gain: f32,
    gain_index: usize,
    clock: f64,
    acc: f32,
    prev_v: Option<bool>,
    emitted_prev_sign: Option<bool>,
    prev_mag: f32,
    deframer: HdlcDeframer,
    phase_index: usize,
}

#[inline]
fn fir_dot_scalar(hist: &[f32], start: usize, coef: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (k, &c) in coef.iter().enumerate() {
        acc += c * hist[start + k];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_dot_avx2(hist: &[f32], start: usize, coef: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let hp = unsafe { hist.as_ptr().add(start) };
    let cp = coef.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 16 <= n {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(hp.add(k)), _mm256_loadu_ps(cp.add(k)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(hp.add(k + 8)),
                _mm256_loadu_ps(cp.add(k + 8)),
                acc1,
            );
        }
        k += 16;
    }
    while k + 8 <= n {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(hp.add(k)), _mm256_loadu_ps(cp.add(k)), acc0);
        }
        k += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s = _mm_add_ps(lo, hi);
    let sum = _mm_add_ps(s, _mm_shuffle_ps(s, s, 0x4E));
    let mut acc = _mm_cvtss_f32(sum) + _mm_cvtss_f32(_mm_shuffle_ps(sum, sum, 1));
    for j in k..n {
        acc += unsafe { *hp.add(j) } * coef[j];
    }
    acc
}

/// Full-rate FIR followed by integer decimation.
struct FirDecimator {
    coef: Vec<f32>,
    hist: Vec<f32>,
    pos: usize,
    decim: u32,
    count: u32,
    avx2: bool,
}

impl FirDecimator {
    fn new(taps: Vec<f32>, decim: u32) -> Self {
        let n = taps.len();
        let coef: Vec<f32> = taps.iter().rev().copied().collect();
        #[cfg(target_arch = "x86_64")]
        let avx2 = n >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        Self {
            coef,
            hist: vec![0.0; n * 2],
            pos: 0,
            decim,
            count: 0,
            avx2,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> Option<f32> {
        let n = self.coef.len();
        if n == 0 {
            return None;
        }
        let p = self.pos;
        self.hist[p] = x;
        self.hist[p + n] = x;
        self.pos = if p + 1 == n { 0 } else { p + 1 };
        self.count += 1;
        if self.count % self.decim != 0 {
            return None;
        }
        let start = self.pos;
        let acc = if self.avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { fir_dot_avx2(&self.hist, start, &self.coef, n) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                fir_dot_scalar(&self.hist, start, &self.coef)
            }
        } else {
            fir_dot_scalar(&self.hist, start, &self.coef)
        };
        Some(acc)
    }
}

#[derive(Clone, Debug)]
pub struct APlusFrame {
    pub frame: DecodedFrame,
    pub gain_index: usize,
    pub phase: usize,
    pub time_s: f64,
}

pub struct APlusDemod {
    cfg: APlusConfig,
    #[allow(dead_code)]
    fs_dec: f64,
    period: f64,
    pre: FirDecimator,
    #[allow(dead_code)]
    decim_counter: u32,
    osc_m_re: f32,
    osc_m_im: f32,
    osc_s_re: f32,
    osc_s_im: f32,
    step_m_re: f32,
    step_m_im: f32,
    step_s_re: f32,
    step_s_im: f32,
    osc_phase: u32,
    mf_i: EnvFilter,
    mf_q: EnvFilter,
    sf_i: EnvFilter,
    sf_q: EnvFilter,
    streams: Vec<Stream>,
    total_samples: u64,
    pub debug: bool,
    pub debug_bits: Vec<bool>,
    pub debug_all: Vec<Vec<bool>>,
    pub debug_m: Vec<f32>,
    pub debug_s: Vec<f32>,
}

impl APlusDemod {
    pub fn new(cfg: APlusConfig) -> Self {
        let fs = cfg.sample_rate;
        let fs_dec = fs / cfg.decimation as f64;
        let period = fs_dec / cfg.baud;
        // Dire Wolf filters at the audio rate before mixing; a polyphase
        // decimator is mathematically equivalent because the band-pass output
        // is limited to 2386 Hz.
        let pre = FirDecimator::new(
            bandpass_taps(
                fs as f32,
                cfg.pre_filter_low_hz as f32,
                cfg.pre_filter_high_hz as f32,
                cfg.pre_filter_taps,
                0.0, // rectangular window, as in Dire Wolf
            ),
            cfg.decimation,
        );
        let sps = fs_dec as f32 / cfg.baud as f32;
        let rrc = rrc_taps(cfg.rrc_alpha, cfg.rrc_span, sps);
        let use_rrc = cfg.use_rrc;
        let mk = || {
            if use_rrc {
                EnvFilter::Rrc(Fir::new(rrc.clone()))
            } else {
                let env = biquads_lowpass(fs_dec, 600.0, 6);
                let mut b = [crate::afsk::Biquad::identity(); 3];
                b.copy_from_slice(&env);
                EnvFilter::Iir(b)
            }
        };
        let wm = 2.0 * std::f64::consts::PI * cfg.mark_hz / fs_dec;
        let ws = 2.0 * std::f64::consts::PI * cfg.space_hz / fs_dec;

        let mut streams = Vec::new();
        for (gi, &gain) in cfg.gains.iter().enumerate() {
            for p in 0..cfg.initial_phases {
                let offset = period * p as f64 / cfg.initial_phases as f64;
                streams.push(Stream {
                    gain,
                    gain_index: gi,
                    clock: offset,
                    acc: 0.0,
                    prev_v: None,
                    emitted_prev_sign: None,
                    prev_mag: 0.0,
                    deframer: HdlcDeframer::new(cfg.hdlc.clone()),
                    phase_index: p,
                });
                let _ = gi;
            }
        }

        Self {
            cfg,
            fs_dec,
            period,
            pre,
            decim_counter: 0,
            osc_m_re: 1.0,
            osc_m_im: 0.0,
            osc_s_re: 1.0,
            osc_s_im: 0.0,
            step_m_re: wm.cos() as f32,
            step_m_im: (-wm.sin()) as f32,
            step_s_re: ws.cos() as f32,
            step_s_im: (-ws.sin()) as f32,
            osc_phase: 0,
            mf_i: mk(),
            mf_q: mk(),
            sf_i: mk(),
            sf_q: mk(),
            streams,
            total_samples: 0,
            debug: false,
            debug_bits: Vec::new(),
            debug_all: Vec::new(),
            debug_m: Vec::new(),
            debug_s: Vec::new(),
        }
    }

    pub fn process(&mut self, samples: &[f32]) -> Vec<APlusFrame> {
        let mut out = Vec::new();
        for &x0 in samples {
            self.total_samples += 1;
            let Some(x) = self.pre.process(x0) else {
                continue;
            };

            let mi = x * self.osc_m_re;
            let mq = x * self.osc_m_im;
            let nr = self.osc_m_re * self.step_m_re - self.osc_m_im * self.step_m_im;
            let ni = self.osc_m_re * self.step_m_im + self.osc_m_im * self.step_m_re;
            self.osc_m_re = nr;
            self.osc_m_im = ni;
            let si = x * self.osc_s_re;
            let sq = x * self.osc_s_im;
            let nr = self.osc_s_re * self.step_s_re - self.osc_s_im * self.step_s_im;
            let ni = self.osc_s_re * self.step_s_im + self.osc_s_im * self.step_s_re;
            self.osc_s_re = nr;
            self.osc_s_im = ni;
            self.osc_phase += 1;
            if self.osc_phase >= 4096 {
                self.osc_phase = 0;
                for (re, im) in [
                    (&mut self.osc_m_re, &mut self.osc_m_im),
                    (&mut self.osc_s_re, &mut self.osc_s_im),
                ] {
                    let m = (*re * *re + *im * *im).sqrt();
                    if m > 1e-12 {
                        *re /= m;
                        *im /= m;
                    }
                }
            }

            let m_i = self.mf_i.process(mi);
            let m_q = self.mf_q.process(mq);
            let s_i = self.sf_i.process(si);
            let s_q = self.sf_q.process(sq);
            let m_amp = (m_i * m_i + m_q * m_q).sqrt();
            let s_amp = (s_i * s_i + s_q * s_q).sqrt();

            let sample_index = self.total_samples - 1;
            let half = self.period * 0.5;
            // Debug capture is off in normal use; avoid building the
            // per-stream accumulator array (288 empty Vecs) on every sample.
            let mut dbg_bits = if self.debug {
                std::mem::take(&mut self.debug_bits)
            } else {
                Vec::new()
            };
            let mut dbg_all = if self.debug {
                let mut all = std::mem::take(&mut self.debug_all);
                if all.is_empty() {
                    all = vec![Vec::new(); self.streams.len()];
                }
                all
            } else {
                Vec::new()
            };
            if self.debug {
                self.debug_m.push(m_amp);
                self.debug_s.push(s_amp);
            }
            for (sti, st) in self.streams.iter_mut().enumerate() {
                let v = m_amp - st.gain * s_amp;
                st.clock += 1.0;
                if let Some(prev) = st.prev_v {
                    if prev != (v >= 0.0) {
                        // Pull the bit boundary toward the transition: phase
                        // zero is the boundary, the bit is sampled at half a
                        // cycle after it.
                        let err = if st.clock < half {
                            st.clock
                        } else {
                            st.clock - self.period
                        };
                        st.clock -= self.cfg.pll_mu * err;
                    }
                }
                st.prev_v = Some(v >= 0.0);
                st.acc += v;
                let sample_now = if self.cfg.integrate {
                    st.clock >= self.period
                } else {
                    st.clock >= half && st.clock - 1.0 < half
                };
                if sample_now {
                    let (bit_v, mag) = if self.cfg.integrate {
                        let a = st.acc;
                        st.acc = 0.0;
                        (a, a.abs())
                    } else {
                        (v, v.abs())
                    };
                    let sign = bit_v >= 0.0;
                    if let Some(prev) = st.emitted_prev_sign {
                        let bit = sign == prev;
                        if self.debug {
                            if sti == 0 {
                                dbg_bits.push(bit);
                            }
                            dbg_all[sti].push(bit);
                        }
                        let conf = mag.min(st.prev_mag);
                        if let Some(f) = st.deframer.push(SoftBit {
                            value: bit,
                            confidence: conf,
                            sample_index,
                        }) {
                            out.push(APlusFrame {
                                frame: f,
                                gain_index: st.gain_index,
                                phase: st.phase_index,
                                time_s: sample_index as f64 / self.cfg.sample_rate,
                            });
                        }
                    }
                    st.emitted_prev_sign = Some(sign);
                    st.prev_mag = mag;
                }
                if st.clock >= self.period {
                    st.clock -= self.period;
                }
            }
            if self.debug {
                self.debug_bits = dbg_bits;
                self.debug_all = dbg_all;
            }
        }
        out
    }
}

pub fn decode_aplus(samples: &[f32], cfg: &APlusConfig) -> Vec<APlusFrame> {
    let mut d = APlusDemod::new(cfg.clone());
    d.process(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};

    fn enc(f: &[u8]) -> Vec<bool> {
        let mut b = Vec::new();
        for i in 0..8 {
            b.push((0x7Eu8 >> i) & 1 != 0);
        }
        let mut ones = 0;
        for &byte in f {
            for i in 0..8 {
                let x = (byte >> i) & 1 != 0;
                b.push(x);
                if x {
                    ones += 1;
                    if ones == 5 {
                        b.push(false);
                        ones = 0;
                    }
                } else {
                    ones = 0;
                }
            }
        }
        for i in 0..8 {
            b.push((0x7Eu8 >> i) & 1 != 0);
        }
        b
    }

    fn modu(bits: &[bool], am: f64, asp: f64) -> Vec<f32> {
        let fs = 44100.0;
        let spb = fs / 1200.0;
        let mut out = Vec::new();
        let mut ph = 0.0f64;
        let mut mark = true;
        for (i, &bit) in bits.iter().enumerate() {
            if !bit {
                mark = !mark;
            }
            let (f, a) = if mark { (1200.0, am) } else { (2200.0, asp) };
            let s = (i as f64 * spb).round() as usize;
            let e = (((i + 1) as f64) * spb).round() as usize;
            for _ in s..e {
                out.push((a * ph.sin()) as f32);
                ph += 2.0 * std::f64::consts::PI * f / fs;
            }
        }
        out
    }

    #[test]
    fn decodes_imbalanced() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">aplus loopback");
        let mut b = vec![true; 32];
        b.extend(enc(&with_fcs(&raw)));
        b.extend(vec![true; 32]);
        let audio = modu(&b, 0.5, 0.16);
        let frames = decode_aplus(&audio, &APlusConfig::direwolf(44100.0));
        assert!(
            frames.iter().any(|f| f.frame.crc_ok && f.frame.data == raw),
            "got {} frames",
            frames.len()
        );
        assert!(frames.iter().all(|f| f.gain_index < 9));
        assert!(
            frames.iter().any(|f| f.gain_index > 0),
            "gain index was not propagated"
        );
    }
}
