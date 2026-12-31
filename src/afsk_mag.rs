//! Non-coherent two-tone AFSK demodulator with a space-gain bank.
//!
//! This is the classic Bell 202 detector: band-pass the audio, mix each tone
//! to baseband, low-pass, take the envelope, and compare mark against space.
//! Its vulnerability is the per-signal amplitude imbalance caused by
//! pre-emphasis/de-emphasis mismatch.  Rather than a single AGC, we run a bank
//! of space gains (as Dire Wolf's "A+" does) *and* an adaptive per-tone peak
//! normaliser, and additionally sweep the baseband filter cutoff.  All
//! branches run over all timing phases, so one recording yields many
//! independent chances at each frame.

use crate::afsk::Biquad;
use crate::hdlc::{DecodedFrame, HdlcConfig, HdlcDeframer, SoftBit};

#[derive(Clone, Debug)]
pub struct MagConfig {
    pub sample_rate: f64,
    pub baud: f64,
    pub mark_hz: f64,
    pub space_hz: f64,
    /// Common frequency offset applied to both tones, Hz.
    pub freq_offset_hz: f64,
    /// Decimation after the real pre-filter.
    pub decimation: u32,
    /// Baseband envelope filter cutoff, Hz.
    pub envelope_cutoff_hz: f64,
    /// Use a root-raised-cosine FIR envelope filter instead of the IIR
    /// Butterworth.  `(alpha, span_symbols)`.
    pub rrc: Option<(f32, f32)>,
    /// Enable the real band-pass pre-filter (strongly recommended).
    pub prefilter: bool,
    /// Real pre-filter lower and upper edges, Hz.
    pub prefilter_low_hz: f64,
    pub prefilter_high_hz: f64,
    /// Butterworth orders of the real pre-filter sections.
    pub prefilter_hp_order: usize,
    pub prefilter_lp_order: usize,
    /// Number of inverse high-shelf stages applied before the pre-filter.
    /// Track 2 of the WA8LMF CD was de-emphasized twice as steeply as the
    /// nominal 6 dB/octave, so a compensating shelf recovers the higher
    /// tone's sidebands.
    pub shelf_stages: usize,
    pub shelf_corner_hz: f64,
    pub shelf_gain_db: f32,
    /// Fraction of a bit period integrated at each decision.
    pub window_fraction: f32,
    pub timing_phases: usize,
    /// Space gains in dB, applied as `mark - 10^(g/20) * space`.
    pub gains_db: Vec<f32>,
    /// Also run a branch whose gain is estimated from the two envelope peaks.
    pub adaptive_gain: bool,
    /// Per bit, pick the space gain with the largest decision margin.  This
    /// uses the complementary information in the gain bank instead of
    /// discarding every branch but the winner.
    pub combine_gains: bool,
    /// Track bit timing with a Dire Wolf-style DPLL instead of a fixed grid.
    pub dpll: bool,
    /// Give every gain stream its own DPLL.  Each slicer sees transitions at
    /// a slightly different instant, so the per-gain loops add back some of
    /// the timing diversity that a single shared loop collapses.
    pub dpll_per_gain: bool,
    /// Number of extra consecutive samples a new slicer sign must persist
    /// before it nudges the DPLL (0 = react to the first changed sample).
    pub pll_debounce: usize,
    /// DPLL inertia once the loop is locked / while acquiring.
    pub pll_locked_inertia: f64,
    pub pll_searching_inertia: f64,
    pub hdlc: HdlcConfig,
}

impl MagConfig {
    pub fn bell202(sample_rate: f64, baud: f64) -> Self {
        Self {
            sample_rate,
            baud,
            mark_hz: 1200.0,
            space_hz: 2200.0,
            freq_offset_hz: 0.0,
            decimation: 4,
            envelope_cutoff_hz: 600.0,
            rrc: None,
            prefilter: true,
            prefilter_low_hz: 1000.0,
            prefilter_high_hz: 2600.0,
            prefilter_hp_order: 12,
            prefilter_lp_order: 8,
            shelf_stages: 0,
            shelf_corner_hz: 900.0,
            shelf_gain_db: 9.0,
            window_fraction: 1.0,
            timing_phases: 8,
            gains_db: vec![-6.0, -3.8, -1.5, 0.8, 3.0, 5.3, 7.5, 9.8, 12.0],
            adaptive_gain: true,
            combine_gains: true,
            dpll: false,
            dpll_per_gain: false,
            pll_debounce: 0,
            pll_locked_inertia: 0.74,
            pll_searching_inertia: 0.50,
            hdlc: HdlcConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum StreamKind {
    Fixed(usize),
    Adaptive,
    Combined,
}

/// Per-(gain, timing-phase) NRZI + HDLC stream.
struct Stream {
    kind: StreamKind,
    gain_db: Option<f32>,
    prev_sign: Option<bool>,
    prev_mag: f32,
    deframer: HdlcDeframer,
    debug: bool,
    bits_out: Vec<bool>,
    conf_out: Vec<f32>,
    /// Per-stream DPLL timing (used when `dpll && dpll_per_gain`).
    pll: i32,
    pll_step: i32,
    pll_prev_sign: Option<bool>,
    pll_transitions: u32,
    pll_pending: u32,
    /// Phase at the first sample of a not-yet-confirmed transition, so a
    /// debounced nudge can be applied retroactively at the crossing.
    pll_saved: Option<i32>,
    decide_in: Option<f64>,
}

struct Phase {
    clock: f64,
    period: f64,
    window: usize,
    hist_m: Vec<f32>,
    hist_s: Vec<f32>,
    hist_pos: usize,
    phase_index: usize,
    streams: Vec<Stream>,
    /// DPLL timing state (see `afsk.rs` for the algorithm).
    dpll: bool,
    pll: i32,
    pll_step: i32,
    pll_prev_sign: Option<bool>,
    pll_transitions: u32,
    pll_pending: u32,
    pll_saved: Option<i32>,
    pll_locked_inertia: f64,
    pll_searching_inertia: f64,
    /// Samples remaining until the decision centred on the last wrap.  A
    /// DPLL samples at mid-bit, so the integration window must be delayed by
    /// half a bit; deciding at the wrap would span two adjacent bits.
    decide_in: Option<f64>,
}

impl Stream {
    /// Advance this stream's own timing loop by one decimated sample and
    /// report whether it is time for a bit decision.  The algorithm mirrors
    /// the shared loop: a slicer sign change marks a bit boundary, nudge the
    /// 32-bit phase toward zero there, and sample half a bit later.
    #[inline]
    fn advance_timing(
        &mut self,
        sign: bool,
        debounce: usize,
        period: f64,
        locked_inertia: f64,
        searching_inertia: f64,
    ) -> bool {
        let prev = self.pll;
        self.pll = self.pll.wrapping_add(self.pll_step);
        match self.pll_prev_sign {
            None => self.pll_prev_sign = Some(sign),
            Some(p) if sign != p => {
                let inertia = if self.pll_transitions < 32 {
                    searching_inertia
                } else {
                    locked_inertia
                };
                if debounce == 0 {
                    self.pll = (self.pll as f64 * inertia) as i32;
                    self.pll_transitions = self.pll_transitions.saturating_add(1);
                    self.pll_prev_sign = Some(sign);
                    self.pll_pending = 0;
                    self.pll_saved = None;
                } else {
                    if self.pll_pending == 0 {
                        // Save the post-step phase at the first differing
                        // sample, matching the non-debounced crossing.
                        self.pll_saved = Some(self.pll);
                    }
                    self.pll_pending = self.pll_pending.saturating_add(1);
                    if self.pll_pending as usize > debounce {
                        // Confirm the edge, but nudge the phase it actually
                        // crossed at, not the phase N samples later.
                        let saved = self.pll_saved.take().unwrap_or(self.pll);
                        let elapsed = self.pll.wrapping_sub(saved);
                        self.pll = ((saved as f64 * inertia) as i32).wrapping_add(elapsed);
                        self.pll_transitions = self.pll_transitions.saturating_add(1);
                        self.pll_prev_sign = Some(sign);
                        self.pll_pending = 0;
                    }
                }
            }
            Some(_) => {
                self.pll_pending = 0;
                self.pll_saved = None;
            }
        }
        if prev > 0 && self.pll <= 0 {
            self.decide_in = Some(period * 0.5);
        }
        match self.decide_in.as_mut() {
            Some(remaining) => {
                *remaining -= 1.0;
                if *remaining <= 0.0 {
                    self.decide_in = None;
                    true
                } else {
                    false
                }
            }
            None => false,
        }
    }
}

/// Integrate the most recent decision window of the two envelope histories.
#[inline]
fn integrate_window(ph: &Phase, cap: usize) -> (f32, f32) {
    let mut ma = 0.0f32;
    let mut sa = 0.0f32;
    let mut idx = if ph.hist_pos == 0 {
        cap - 1
    } else {
        ph.hist_pos - 1
    };
    for _ in 0..ph.window.min(cap) {
        ma += ph.hist_m[idx];
        sa += ph.hist_s[idx];
        idx = if idx == 0 { cap - 1 } else { idx - 1 };
    }
    (ma, sa)
}

/// The fixed-gain decision with the largest margin.
#[inline]
fn best_fixed_v(ma: f32, sa: f32, gain_lin: &[f32]) -> f32 {
    let mut best_v = 0.0f32;
    let mut best_abs = -1.0f32;
    for &g in gain_lin {
        let v = ma - g * sa;
        let a = v.abs();
        if a > best_abs {
            best_abs = a;
            best_v = v;
        }
    }
    best_v
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decide_bit(
    st: &mut Stream,
    ma: f32,
    sa: f32,
    gain_lin: &[f32],
    g_adapt: f32,
    best_v: f32,
    phase: usize,
    time_s: f64,
    sample_index: u64,
    out: &mut Vec<MagFrame>,
) {
    let v = match st.kind {
        StreamKind::Fixed(i) => ma - gain_lin[i] * sa,
        StreamKind::Adaptive => ma - g_adapt * sa,
        StreamKind::Combined => best_v,
    };
    let mag = v.abs();
    let sign = v >= 0.0;
    if let Some(prev) = st.prev_sign {
        let bit = sign == prev;
        let conf = mag.min(st.prev_mag);
        if st.debug {
            st.bits_out.push(bit);
            st.conf_out.push(conf);
        }
        if let Some(f) = st.deframer.push(SoftBit {
            value: bit,
            confidence: conf,
            sample_index,
        }) {
            out.push(MagFrame {
                frame: f,
                phase,
                gain_db: st.gain_db,
                combined: matches!(st.kind, StreamKind::Combined),
                time_s,
            });
        }
    }
    st.prev_sign = Some(sign);
    st.prev_mag = mag;
}

#[derive(Clone, Debug)]
pub struct MagFrame {
    pub frame: DecodedFrame,
    pub phase: usize,
    pub gain_db: Option<f32>,
    pub combined: bool,
    pub time_s: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Fir {
    coef: Vec<f32>,
    /// Duplicated contiguous history: latest `n` samples are always a slice.
    hist: Vec<f32>,
    pos: usize,
    avx2: bool,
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

impl Fir {
    pub(crate) fn new(taps: Vec<f32>) -> Self {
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
            avx2,
        }
    }

    #[inline]
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        let n = self.coef.len();
        if n == 0 {
            return 0.0;
        }
        let p = self.pos;
        self.hist[p] = x;
        self.hist[p + n] = x;
        self.pos = if p + 1 == n { 0 } else { p + 1 };
        let start = self.pos;
        if self.avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                return unsafe { fir_dot_avx2(&self.hist, start, &self.coef, n) };
            }
        }
        fir_dot_scalar(&self.hist, start, &self.coef)
    }
}

/// Root-raised-cosine low-pass, normalised to unity DC gain.
pub(crate) fn rrc_taps(alpha: f32, span: f32, samples_per_symbol: f32) -> Vec<f32> {
    let half = (span * samples_per_symbol / 2.0).ceil() as isize;
    let n = (2 * half + 1) as usize;
    let mid = (n - 1) as f32 / 2.0;
    let a = alpha;
    let mut taps = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f32 - mid) / samples_per_symbol; // t/T
        let h = if x.abs() < 1e-6 {
            1.0 - a + 4.0 * a / std::f32::consts::PI
        } else if (x.abs() - 1.0 / (4.0 * a)).abs() < 1e-4 {
            // Removable singularity at t = T/(4 alpha).
            let s = std::f32::consts::PI / (4.0 * a);
            a / std::f32::consts::SQRT_2
                * ((1.0 + 2.0 / std::f32::consts::PI) * s.sin()
                    + (1.0 - 2.0 / std::f32::consts::PI) * s.cos())
        } else {
            let pix = std::f32::consts::PI * x;
            (pix * (1.0 - a)).sin() + 4.0 * a * x * (pix * (1.0 + a)).cos()
        };
        let h = if x.abs() < 1e-6 {
            h
        } else if (x.abs() - 1.0 / (4.0 * a)).abs() < 1e-4 {
            h
        } else {
            h / (std::f32::consts::PI * x * (1.0 - (4.0 * a * x) * (4.0 * a * x)))
        };
        taps.push(h);
    }
    let sum: f32 = taps.iter().sum();
    if sum.abs() > 1e-9 {
        for t in &mut taps {
            *t /= sum;
        }
    }
    taps
}

#[derive(Clone, Debug)]
pub(crate) enum EnvFilter {
    Iir([Biquad; 3]),
    Rrc(Fir),
}

impl EnvFilter {
    #[inline]
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        match self {
            EnvFilter::Iir(b) => {
                let mut y = x;
                for s in b.iter_mut() {
                    y = s.process(y);
                }
                y
            }
            EnvFilter::Rrc(f) => f.process(x),
        }
    }
}

pub struct AfskMagDemod {
    cfg: MagConfig,
    decim_lp: Vec<Biquad>,
    pre_fir: Option<Fir>,
    shelf_lp: [f32; 2],
    shelf_a: f32,
    shelf_k: f32,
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
    decim_counter: u32,
    dec_sample: u64,
    phases: Vec<Phase>,
    peak_m: f32,
    peak_s: f32,
    peak_attack: f32,
    peak_decay: f32,
    total_samples: u64,
    gain_lin: Vec<f32>,
}

pub(crate) fn butter_qs(order: usize) -> Vec<f64> {
    let order = order.max(2) & !1;
    (1..=order / 2)
        .map(|k| {
            let theta = std::f64::consts::PI * (2 * k - 1) as f64 / (2 * order) as f64;
            1.0 / (2.0 * theta.cos())
        })
        .collect()
}

pub(crate) fn biquads_lowpass(fs: f64, fc: f64, order: usize) -> Vec<Biquad> {
    butter_qs(order)
        .into_iter()
        .map(|q| Biquad::lowpass(fs, fc, q))
        .collect()
}

#[allow(dead_code)]
pub(crate) fn biquads_highpass(fs: f64, fc: f64, order: usize) -> Vec<Biquad> {
    butter_qs(order)
        .into_iter()
        .map(|q| Biquad::highpass(fs, fc, q))
        .collect()
}

impl AfskMagDemod {
    pub fn new(cfg: MagConfig) -> Self {
        let fs = cfg.sample_rate;
        let fs_dec = fs / cfg.decimation as f64;
        let period = fs_dec / cfg.baud;

        // Anti-alias low-pass before decimation (short, phase distortion far
        // outside the tone band), then a linear-phase FIR band-pass at the
        // decimated rate.  A linear-phase filter is essential: high-order IIR
        // pre-filters smear the FSK transitions and lose marginal frames.
        let decim_lp = if cfg.prefilter {
            biquads_lowpass(fs, 3300.0, 4)
        } else {
            Vec::new()
        };
        let pre_fir = if cfg.prefilter {
            Some(Fir::new(bandpass_taps(
                fs_dec as f32,
                cfg.prefilter_low_hz as f32,
                cfg.prefilter_high_hz as f32,
                257,
                6.0,
            )))
        } else {
            None
        };

        let shelf_a = if cfg.shelf_stages > 0 {
            (-2.0 * std::f64::consts::PI * cfg.shelf_corner_hz / fs).exp() as f32
        } else {
            0.0
        };
        let shelf_k = 10f32.powf(cfg.shelf_gain_db / 20.0);

        let wm = 2.0 * std::f64::consts::PI * (cfg.mark_hz + cfg.freq_offset_hz) / fs_dec;
        let ws = 2.0 * std::f64::consts::PI * (cfg.space_hz + cfg.freq_offset_hz) / fs_dec;

        let make_filter = || match cfg.rrc {
            Some((alpha, span)) => EnvFilter::Rrc(Fir::new(rrc_taps(
                alpha,
                span,
                fs_dec as f32 / cfg.baud as f32,
            ))),
            None => {
                let env = biquads_lowpass(fs_dec, cfg.envelope_cutoff_hz, 6);
                let mut b = [Biquad::identity(); 3];
                b.copy_from_slice(&env);
                EnvFilter::Iir(b)
            }
        };
        let mf_i = make_filter();
        let mf_q = make_filter();
        let sf_i = make_filter();
        let sf_q = make_filter();

        let mut phases = Vec::with_capacity(cfg.timing_phases);
        for p in 0..cfg.timing_phases {
            // Dire Wolf scales its PLL to a full 32-bit cycle per bit.
            let pll_step = (4_294_967_296.0 / period).round() as i64 as i32;
            let pll_start =
                -((p as f64 / cfg.timing_phases as f64) * 4_294_967_296.0) as i64 as i32;
            let mk_stream = |kind: StreamKind, gain_db: Option<f32>| Stream {
                kind,
                gain_db,
                prev_sign: None,
                prev_mag: 0.0,
                deframer: HdlcDeframer::new(cfg.hdlc.clone()),
                debug: false,
                bits_out: Vec::new(),
                conf_out: Vec::new(),
                pll: pll_start,
                pll_step,
                pll_prev_sign: None,
                pll_transitions: 0,
                pll_pending: 0,
                pll_saved: None,
                decide_in: None,
            };
            let mut streams = Vec::new();
            for (gi, &g) in cfg.gains_db.iter().enumerate() {
                streams.push(mk_stream(StreamKind::Fixed(gi), Some(g)));
            }
            if cfg.adaptive_gain {
                streams.push(mk_stream(StreamKind::Adaptive, None));
            }
            if cfg.combine_gains {
                streams.push(mk_stream(StreamKind::Combined, None));
            }
            let offset = period * (p as f64) / (cfg.timing_phases as f64);
            let window = ((cfg.window_fraction as f64 * period) as usize).max(1);
            let cap = window + 2;
            phases.push(Phase {
                clock: -offset,
                period,
                window,
                hist_m: vec![0.0; cap],
                hist_s: vec![0.0; cap],
                hist_pos: 0,
                phase_index: p,
                streams,
                dpll: cfg.dpll,
                pll: pll_start,
                pll_step,
                pll_prev_sign: None,
                pll_transitions: 0,
                pll_pending: 0,
                pll_saved: None,
                pll_locked_inertia: cfg.pll_locked_inertia,
                pll_searching_inertia: cfg.pll_searching_inertia,
                decide_in: None,
            });
        }

        let peak_attack = 0.2f32;
        let peak_decay = (1.0 / (0.25 * fs_dec)) as f32;
        let gain_lin = cfg
            .gains_db
            .iter()
            .map(|&db| 10f32.powf(db / 20.0))
            .collect();

        Self {
            cfg,
            decim_lp,
            pre_fir,
            shelf_lp: [0.0; 2],
            shelf_a,
            shelf_k,
            osc_m_re: 1.0,
            osc_m_im: 0.0,
            osc_s_re: 1.0,
            osc_s_im: 0.0,
            step_m_re: wm.cos() as f32,
            step_m_im: (-wm.sin()) as f32,
            step_s_re: ws.cos() as f32,
            step_s_im: (-ws.sin()) as f32,
            osc_phase: 0,
            mf_i,
            mf_q,
            sf_i,
            sf_q,
            decim_counter: 0,
            dec_sample: 0,
            phases,
            peak_m: 1e-4,
            peak_s: 1e-4,
            peak_attack,
            peak_decay,
            total_samples: 0,
            gain_lin,
        }
    }

    pub fn debug_flag_counts(&self) -> Vec<(usize, usize, usize, Option<f32>, usize)> {
        let mut rows = Vec::new();
        for (pi, p) in self.phases.iter().enumerate() {
            for (si, st) in p.streams.iter().enumerate() {
                let mut h = 0u16;
                let mut f = 0usize;
                for &b in &st.bits_out {
                    h = (h << 1) | b as u16;
                    if h & 0xff == 0x7e {
                        f += 1;
                    }
                }
                rows.push((f, pi, si, st.gain_db, st.bits_out.len()));
            }
        }
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        rows
    }

    pub fn debug_layout(&self) -> Vec<(usize, usize, Option<f32>)> {
        let mut v = Vec::new();
        for (pi, p) in self.phases.iter().enumerate() {
            for (si, st) in p.streams.iter().enumerate() {
                v.push((pi, si, st.gain_db));
            }
        }
        v
    }

    pub fn debug_bits(&self, phase: usize, stream: usize) -> &[bool] {
        &self.phases[phase].streams[stream].bits_out
    }

    pub fn debug_conf(&self, phase: usize, stream: usize) -> &[f32] {
        &self.phases[phase].streams[stream].conf_out
    }

    pub fn set_debug(&mut self, on: bool) {
        for ph in &mut self.phases {
            for st in &mut ph.streams {
                st.debug = on;
            }
        }
    }

    pub fn process(&mut self, samples: &[f32]) -> Vec<MagFrame> {
        let mut out = Vec::new();
        for &x0 in samples {
            let mut x = x0;
            // Inverse high-shelf equalisation (de-emphasis compensation).
            for si in 0..self.cfg.shelf_stages.min(2) {
                let a = self.shelf_a;
                self.shelf_lp[si] = (1.0 - a) * x + a * self.shelf_lp[si];
                x = self.shelf_lp[si] + self.shelf_k * (x - self.shelf_lp[si]);
            }
            // Anti-alias low-pass before decimation.
            for b in &mut self.decim_lp {
                x = b.process(x);
            }

            self.decim_counter += 1;
            self.total_samples += 1;
            if self.decim_counter < self.cfg.decimation {
                continue;
            }
            self.decim_counter = 0;
            // Linear-phase band-pass at the decimated rate.
            if let Some(f) = &mut self.pre_fir {
                x = f.process(x);
            }

            // Mix both tones to baseband at the decimated rate.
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
                let m = (self.osc_m_re * self.osc_m_re + self.osc_m_im * self.osc_m_im).sqrt();
                if m > 1e-12 {
                    self.osc_m_re /= m;
                    self.osc_m_im /= m;
                }
                let m = (self.osc_s_re * self.osc_s_re + self.osc_s_im * self.osc_s_im).sqrt();
                if m > 1e-12 {
                    self.osc_s_re /= m;
                    self.osc_s_im /= m;
                }
            }

            // Complex envelope filters for each tone.
            let di = self.mf_i.process(mi);
            let dq = self.mf_q.process(mq);
            let ei = self.sf_i.process(si);
            let eq = self.sf_q.process(sq);
            let m_amp = (di * di + dq * dq).sqrt();
            let s_amp = (ei * ei + eq * eq).sqrt();

            // Peak trackers for the adaptive-gain branch.
            if m_amp >= self.peak_m {
                self.peak_m += self.peak_attack * (m_amp - self.peak_m);
            } else {
                self.peak_m += self.peak_decay * (m_amp - self.peak_m);
            }
            if s_amp >= self.peak_s {
                self.peak_s += self.peak_attack * (s_amp - self.peak_s);
            } else {
                self.peak_s += self.peak_decay * (s_amp - self.peak_s);
            }
            let g_adapt = (self.peak_m / self.peak_s.max(1e-9)).clamp(0.2, 8.0);

            let sample_index = self.dec_sample * self.cfg.decimation as u64;
            let time_s = self.total_samples as f64 / self.cfg.sample_rate;

            let gain_lin = &self.gain_lin;
            let per_gain_dpll = self.cfg.dpll && self.cfg.dpll_per_gain;
            let debounce = self.cfg.pll_debounce;
            for ph in &mut self.phases {
                // Ring history of the two envelopes so that a decision can
                // integrate the last `window` samples.
                let cap = ph.hist_m.len();
                ph.hist_m[ph.hist_pos] = m_amp;
                ph.hist_s[ph.hist_pos] = s_amp;
                ph.hist_pos = if ph.hist_pos + 1 == cap {
                    0
                } else {
                    ph.hist_pos + 1
                };
                let shared_decide = if ph.dpll && !per_gain_dpll {
                    let prev = ph.pll;
                    ph.pll = ph.pll.wrapping_add(ph.pll_step);
                    // The adaptive gain is the most stable slicer for timing:
                    // it does not flip between fixed gains sample to sample.
                    let sign = m_amp - g_adapt * s_amp >= 0.0;
                    match ph.pll_prev_sign {
                        None => ph.pll_prev_sign = Some(sign),
                        Some(p) if sign != p => {
                            let inertia = if ph.pll_transitions < 32 {
                                ph.pll_searching_inertia
                            } else {
                                ph.pll_locked_inertia
                            };
                            if debounce == 0 {
                                ph.pll = (ph.pll as f64 * inertia) as i32;
                                ph.pll_transitions = ph.pll_transitions.saturating_add(1);
                                ph.pll_prev_sign = Some(sign);
                                ph.pll_pending = 0;
                                ph.pll_saved = None;
                            } else {
                                if ph.pll_pending == 0 {
                                    ph.pll_saved = Some(ph.pll);
                                }
                                ph.pll_pending = ph.pll_pending.saturating_add(1);
                                if ph.pll_pending as usize > debounce {
                                    // Nudge at the crossing, not N samples on.
                                    let saved = ph.pll_saved.take().unwrap_or(ph.pll);
                                    let elapsed = ph.pll.wrapping_sub(saved);
                                    ph.pll =
                                        ((saved as f64 * inertia) as i32).wrapping_add(elapsed);
                                    ph.pll_transitions = ph.pll_transitions.saturating_add(1);
                                    ph.pll_prev_sign = Some(sign);
                                    ph.pll_pending = 0;
                                }
                            }
                        }
                        Some(_) => {
                            ph.pll_pending = 0;
                            ph.pll_saved = None;
                        }
                    }
                    if prev > 0 && ph.pll <= 0 {
                        // Sample point is mid-bit; wait half a bit so the
                        // integration window is centred on it.
                        ph.decide_in = Some(ph.period * 0.5);
                    }
                    match ph.decide_in.as_mut() {
                        Some(remaining) => {
                            *remaining -= 1.0;
                            if *remaining <= 0.0 {
                                ph.decide_in = None;
                                true
                            } else {
                                false
                            }
                        }
                        None => false,
                    }
                } else if !ph.dpll {
                    ph.clock += 1.0;
                    ph.clock >= ph.period
                } else {
                    // Every gain stream drives its own timing loop below.
                    false
                };
                if shared_decide {
                    if !ph.dpll {
                        ph.clock -= ph.period;
                    }
                    let (ma, sa) = integrate_window(ph, cap);
                    let best_v = best_fixed_v(ma, sa, gain_lin);
                    for st in &mut ph.streams {
                        decide_bit(
                            st,
                            ma,
                            sa,
                            gain_lin,
                            g_adapt,
                            best_v,
                            ph.phase_index,
                            time_s,
                            sample_index,
                            &mut out,
                        );
                    }
                } else if per_gain_dpll {
                    // A slicer's zero crossing is its own timing reference:
                    // different space gains move the crossing, so each stream
                    // recovers timing independently.
                    let inst_best_v = best_fixed_v(m_amp, s_amp, gain_lin);
                    let period = ph.period;
                    let locked = ph.pll_locked_inertia;
                    let searching = ph.pll_searching_inertia;
                    for si in 0..ph.streams.len() {
                        let sign = {
                            let st = &ph.streams[si];
                            match st.kind {
                                StreamKind::Fixed(i) => m_amp - gain_lin[i] * s_amp >= 0.0,
                                StreamKind::Adaptive => m_amp - g_adapt * s_amp >= 0.0,
                                StreamKind::Combined => inst_best_v >= 0.0,
                            }
                        };
                        if !ph.streams[si].advance_timing(sign, debounce, period, locked, searching)
                        {
                            continue;
                        }
                        let (ma, sa) = integrate_window(ph, cap);
                        let best_v = best_fixed_v(ma, sa, gain_lin);
                        decide_bit(
                            &mut ph.streams[si],
                            ma,
                            sa,
                            gain_lin,
                            g_adapt,
                            best_v,
                            ph.phase_index,
                            time_s,
                            sample_index,
                            &mut out,
                        );
                    }
                }
            }
            self.dec_sample += 1;
        }
        out
    }
}

/// One-shot decode over a complete mono buffer.
/// Linear-phase windowed-sinc band-pass.
pub(crate) fn bandpass_taps(fs: f32, f_low: f32, f_high: f32, taps: usize, beta: f32) -> Vec<f32> {
    let n = taps | 1;
    let mid = (n - 1) as f32 / 2.0;
    let mut h = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 - mid;
        let lp = |f: f32| {
            if t.abs() < 1e-6 {
                2.0 * f / fs
            } else {
                (2.0 * std::f32::consts::PI * f * t / fs).sin() / (std::f32::consts::PI * t)
            }
        };
        let sinc = lp(f_high) - lp(f_low);
        // Kaiser window.
        let r = 2.0 * i as f32 / (n - 1) as f32 - 1.0;
        let w = kaiser(r, beta);
        h.push(sinc * w);
    }
    // Normalise the response at the band centre.
    let fc = 0.5 * (f_low + f_high);
    let mut gain = 0.0f32;
    for (i, &v) in h.iter().enumerate() {
        gain += v * (2.0 * std::f32::consts::PI * fc * (i as f32 - mid) / fs).cos();
    }
    if gain.abs() > 1e-9 {
        for v in &mut h {
            *v /= gain;
        }
    }
    h
}

fn kaiser(x: f32, beta: f32) -> f32 {
    let arg = 1.0 - x * x;
    if arg <= 0.0 {
        0.0
    } else {
        bessel_i0(beta * arg.sqrt()) / bessel_i0(beta)
    }
}

fn bessel_i0(x: f32) -> f32 {
    let mut sum = 1.0f32;
    let mut term = 1.0f32;
    for k in 1..12 {
        term *= (x / (2.0 * k as f32)) * (x / (2.0 * k as f32));
        sum += term;
    }
    sum
}

pub fn decode_afsk_mag(samples: &[f32], cfg: &MagConfig) -> Vec<MagFrame> {
    let mut d = AfskMagDemod::new(cfg.clone());
    d.process(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};

    fn encode_hdlc(frame_with_fcs: &[u8]) -> Vec<bool> {
        let mut bits = Vec::new();
        for i in 0..8 {
            bits.push((0x7Eu8 >> i) & 1 != 0);
        }
        let mut ones = 0;
        for &byte in frame_with_fcs {
            for i in 0..8 {
                let b = (byte >> i) & 1 != 0;
                bits.push(b);
                if b {
                    ones += 1;
                    if ones == 5 {
                        bits.push(false);
                        ones = 0;
                    }
                } else {
                    ones = 0;
                }
            }
        }
        for i in 0..8 {
            bits.push((0x7Eu8 >> i) & 1 != 0);
        }
        bits
    }

    /// Phase-continuous AFSK with independent tone amplitudes, to model the
    /// pre-emphasis mismatch that breaks a plain comparator.
    fn modulate_asym(
        bits: &[bool],
        fs: f64,
        baud: f64,
        mark_hz: f64,
        space_hz: f64,
        amp_mark: f64,
        amp_space: f64,
    ) -> Vec<f32> {
        let spb = fs / baud;
        let mut out = Vec::new();
        let mut ph = 0.0f64;
        let mut mark = true;
        for (i, &bit) in bits.iter().enumerate() {
            if !bit {
                mark = !mark;
            }
            let f = if mark { mark_hz } else { space_hz };
            let a = if mark { amp_mark } else { amp_space };
            let start = (i as f64 * spb).round() as usize;
            let end = (((i + 1) as f64) * spb).round() as usize;
            for _ in start..end {
                out.push((a * ph.sin()) as f32);
                ph += 2.0 * std::f64::consts::PI * f / fs;
                if ph > std::f64::consts::TAU {
                    ph -= std::f64::consts::TAU;
                }
            }
        }
        out
    }

    fn with_idle(mut bits: Vec<bool>) -> Vec<bool> {
        let mut out = vec![true; 32];
        out.append(&mut bits);
        out.extend(std::iter::repeat(true).take(32));
        out
    }

    fn de_emphasis(x: &[f32], fs: f64, fc: f64) -> Vec<f32> {
        let a = (-2.0 * std::f64::consts::PI * fc / fs).exp() as f32;
        let mut y = 0.0f32;
        x.iter()
            .map(|&v| {
                y = (1.0 - a) * v + a * y;
                y
            })
            .collect()
    }

    fn add_noise(x: &[f32], amplitude: f32, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(x.len());
        for &v in x {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = ((s as f32 / u32::MAX as f32) - 0.5) * 2.0;
            out.push(v + n * amplitude);
        }
        out
    }

    fn decode_good(samples: &[f32], cfg: &MagConfig) -> Vec<Vec<u8>> {
        decode_afsk_mag(samples, cfg)
            .into_iter()
            .filter(|f| f.frame.crc_ok)
            .map(|f| f.frame.data)
            .collect()
    }

    #[test]
    fn decodes_balanced_signal() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">balanced");
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        let audio = modulate_asym(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.5, 0.5);
        let got = decode_good(&audio, &MagConfig::bell202(44100.0, 1200.0));
        assert!(got.iter().any(|d| d == &raw), "got {} frames", got.len());
    }

    #[test]
    fn decodes_severely_imbalanced_signal() {
        // Space tone 10 dB weaker and de-emphasized, as on Track 2.
        let raw = build_ui_frame(("WA6YLB", 4), ("APRS", 0), &[], b">imbalance test");
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        let audio = modulate_asym(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.5, 0.35);
        let audio = de_emphasis(&audio, 44100.0, 300.0);
        let got = decode_good(&audio, &MagConfig::bell202(44100.0, 1200.0));
        assert!(got.iter().any(|d| d == &raw), "got {} frames", got.len());
    }

    #[test]
    fn decodes_off_nominal_baud() {
        // Several transmitters on the WA8LMF CD run about 0.5-1 % slow.  The
        // demoder must be told the actual rate; a fixed 1200 grid drifts by
        // several bits over a long frame.
        for baud in [1191.0, 1193.0, 1195.0] {
            let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">off nominal baud");
            let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
            let audio = modulate_asym(&bits, 44100.0, baud, 1200.0, 2200.0, 0.5, 0.5);
            let mut cfg = MagConfig::bell202(44100.0, baud);
            cfg.envelope_cutoff_hz = 600.0;
            let got = decode_good(&audio, &cfg);
            assert!(
                got.iter().any(|d| d == &raw),
                "baud {baud} got {} frames",
                got.len()
            );
        }
    }

    #[test]
    fn dpll_tracks_off_nominal_baud() {
        // Rates outside the 1190-1195 bank: a fixed 1200 grid drifts many
        // bits over a long frame, while the DPLL follows the signal.
        let info: Vec<u8> = (0..200).map(|i| 0x41 + (i % 26) as u8).collect();
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], &info);
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        for baud in [1185.0, 1215.0] {
            let audio = modulate_asym(&bits, 44100.0, baud, 1200.0, 2200.0, 0.5, 0.5);
            let mut cfg = MagConfig::bell202(44100.0, 1200.0);
            cfg.dpll = true;
            let got = decode_good(&audio, &cfg);
            assert!(
                got.iter().any(|d| d == &raw),
                "DPLL failed at {baud} baud; got {} frames",
                got.len()
            );
            let fixed = decode_good(&audio, &MagConfig::bell202(44100.0, 1200.0));
            assert!(
                !fixed.iter().any(|d| d == &raw),
                "fixed grid unexpectedly decoded {baud} baud"
            );
        }
    }

    #[test]
    fn per_gain_dpll_with_debounce_tracks_off_nominal_baud() {
        // Same off-nominal transmitters, but every gain stream has its own
        // debounced loop.  The retroactive nudge must still acquire and hold
        // lock; a nudge delayed to the confirmation sample would shift the
        // equilibrium phase and fail.
        let info: Vec<u8> = (0..200).map(|i| 0x41 + (i % 26) as u8).collect();
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], &info);
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        for baud in [1185.0, 1215.0] {
            let audio = modulate_asym(&bits, 44100.0, baud, 1200.0, 2200.0, 0.5, 0.5);
            let mut cfg = MagConfig::bell202(44100.0, 1200.0);
            cfg.dpll = true;
            cfg.dpll_per_gain = true;
            cfg.pll_debounce = 1;
            let got = decode_good(&audio, &cfg);
            assert!(
                got.iter().any(|d| d == &raw),
                "per-gain debounced DPLL failed at {baud} baud; got {} frames",
                got.len()
            );
        }
    }

    #[test]
    fn debounced_dpll_saves_post_step_crossing_phase() {
        let mut st = Stream {
            kind: StreamKind::Fixed(0),
            gain_db: Some(0.0),
            prev_sign: None,
            prev_mag: 0.0,
            deframer: HdlcDeframer::new(HdlcConfig::default()),
            debug: false,
            bits_out: Vec::new(),
            conf_out: Vec::new(),
            pll: 1_000_000,
            pll_step: 100,
            pll_prev_sign: Some(true),
            pll_transitions: 20,
            pll_pending: 0,
            pll_saved: None,
            decide_in: None,
        };
        assert!(!st.advance_timing(false, 1, 36.0, 0.5, 0.5));
        assert!(!st.advance_timing(false, 1, 36.0, 0.5, 0.5));
        // First differing sample had phase 1_000_100; nudging that by 0.5
        // plus the one following step gives 500_150.
        assert_eq!(st.pll, 500_150);
    }

    #[test]
    fn survives_noise() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">noise");
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        let audio = modulate_asym(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.3, 0.12);
        let audio = add_noise(&audio, 0.03, 0xABCD_1234);
        let got = decode_good(&audio, &MagConfig::bell202(44100.0, 1200.0));
        assert!(got.iter().any(|d| d == &raw), "got {} frames", got.len());
    }
}

#[cfg(test)]
mod timestamp_test {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};

    #[test]
    fn timestamp_is_end_of_frame() {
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
        let raw = build_ui_frame(
            ("N0CALL", 0),
            ("APRS", 0),
            &[],
            b"timestamp test payload of decent length",
        );
        let bits = enc(&with_fcs(&raw));
        // 1 s silence, then the packet, then 1 s silence.
        let sr = 44100.0;
        let mut audio = vec![0.0f32; sr as usize];
        let spb = sr / 1200.0;
        let mut ph = 0.0f64;
        let mut mark = true;
        for (i, &bit) in bits.iter().enumerate() {
            if !bit {
                mark = !mark;
            }
            let f = if mark { 1200.0 } else { 2200.0 };
            let s = (i as f64 * spb).round() as usize;
            let e = (((i + 1) as f64) * spb).round() as usize;
            for _ in s..e {
                audio.push((0.5 * ph.sin()) as f32);
                ph += 2.0 * std::f64::consts::PI * f / sr;
            }
        }
        audio.extend(std::iter::repeat(0.0).take(sr as usize));
        let frames = decode_afsk_mag(&audio, &MagConfig::bell202(sr, 1200.0));
        let f = frames.iter().find(|f| f.frame.crc_ok).expect("decode");
        let audio_len = audio.len() as f64 / sr;
        println!(
            "packet bits {} ~{:.3}s, audio {:.3}s, frame time {:.3}s",
            bits.len(),
            bits.len() as f64 / 1200.0,
            audio_len,
            f.time_s
        );
        assert!(
            f.time_s > 1.0,
            "timestamp {} is before the packet start",
            f.time_s
        );
        assert!(f.time_s < audio_len - 0.5);
    }
}

#[cfg(test)]
mod prefilter_config_tests {
    use super::*;

    #[test]
    fn bell202_prefilter_edges_are_in_natural_order() {
        let cfg = MagConfig::bell202(48_000.0, 1200.0);
        assert_eq!(cfg.prefilter_low_hz, 1000.0);
        assert_eq!(cfg.prefilter_high_hz, 2600.0);
        assert!(cfg.prefilter_low_hz < cfg.prefilter_high_hz);
    }

    #[test]
    fn custom_prefilter_band_is_passed_low_then_high() {
        // Passband taps are symmetric; check the response at the configured
        // band edges is high while an out-of-band tone is rejected.
        let fs = 48_000.0f32;
        let h = bandpass_taps(fs, 1_000.0, 2_600.0, 257, 6.0);
        let gain = |f: f32| -> f32 {
            let w = 2.0 * std::f32::consts::PI * f / fs;
            h.iter()
                .enumerate()
                .map(|(i, tap)| tap * (w * i as f32).cos())
                .sum::<f32>()
                .abs()
        };
        assert!(gain(1_500.0) > gain(300.0) * 4.0);
        assert!(gain(1_500.0) > gain(5_000.0) * 4.0);
    }
}
