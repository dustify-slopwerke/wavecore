//! AFSK (Bell 202, 1200 baud) demodulator.
//!
//! Design: the received audio is a frequency-modulated tone pair.  We mix the
//! real audio down to complex baseband around the centre of the two tones,
//! low-pass it and decimate.  A phase-difference discriminator then recovers
//! the instantaneous frequency deviation.  Because the detector uses phase
//! rather than tone energy, it is insensitive to the amplitude imbalance
//! caused by transmit pre-emphasis / receive de-emphasis, which is the main
//! source of lost frames on the WA8LMF test CD.
//!
//! Bit timing is obtained by running several integrate-and-dump windows per
//! bit period ("timing phases") in parallel.  AX.25 packets are short and
//! transmitters are accurate, so a fixed phase grid is sufficient; a wrong
//! phase produces garbage which the HDLC FCS rejects.  This avoids the lock
//! time and cycle slips of a PLL while giving excellent marginal-signal
//! performance when combined with several front-end hypotheses.

use crate::afsk_mag::{Fir, bandpass_taps};
use crate::hdlc::{DecodedFrame, HdlcConfig, HdlcDeframer, SoftBit};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn mul(self, o: Complex) -> Complex {
        Complex {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

/// Second-order section, transposed direct form II.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub(crate) fn identity() -> Self {
        Self {
            b0: 1.0,
            ..Default::default()
        }
    }

    pub(crate) fn lowpass(fs: f64, fc: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - cosw) / 2.0;
        let b1 = 1.0 - cosw;
        let b2 = b0;
        let a1 = -2.0 * cosw;
        let a2 = 1.0 - alpha;
        Self {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn highpass(fs: f64, fc: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + cosw) / 2.0;
        let b1 = -(1.0 + cosw);
        let b2 = (1.0 + cosw) / 2.0;
        let a1 = -2.0 * cosw;
        let a2 = 1.0 - alpha;
        Self {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// A bank of bit-timing phases sharing one demodulated baseband stream.
#[allow(dead_code)]
struct TimingBank {
    cfg: HdlcConfig,
    period: f64,
    trackers: Vec<Tracker>,
}

#[allow(dead_code)]
struct Tracker {
    acc: f32,
    clock: f64,
    period: f64,
    prev_sign: Option<bool>,
    prev_mag: f32,
    deframer: HdlcDeframer,
    phase_index: usize,
    sample_rate: f64,
    decimation: u32,
    /// Dire Wolf-style DPLL timing loop.  When `dpll` is set, `clock` is
    /// unused and `pll` (a signed accumulator in 1/2^32 bit units) decides
    /// when bits are sampled.
    dpll: bool,
    /// Signed 32-bit accumulator, advanced with wrapping arithmetic exactly
    /// like Dire Wolf: a positive-to-negative overflow marks the sample point.
    pll: i32,
    pll_step: i32,
    pll_prev_sample_sign: Option<bool>,
    pll_transitions: u32,
    pll_locked_inertia: f64,
    pll_searching_inertia: f64,
}

/// Dire Wolf scales its PLL accumulator to a full 32-bit cycle per bit.
const PLL_TICKS_PER_BIT: f64 = 4_294_967_296.0;
/// Transitions needed before the loop switches from searching to locked.
const PLL_LOCK_TRANSITIONS: u32 = 32;

impl Tracker {
    #[allow(clippy::too_many_arguments)]
    fn new(
        phase_index: usize,
        phases: usize,
        period: f64,
        cfg: &HdlcConfig,
        sample_rate: f64,
        decimation: u32,
        dpll: bool,
        locked_inertia: f64,
        searching_inertia: f64,
    ) -> Self {
        // Stagger the integration windows uniformly across one bit period.
        let offset = period * (phase_index as f64) / (phases as f64);
        let step = (PLL_TICKS_PER_BIT / period).round() as i64 as i32;
        // Stagger the starting phase across the bit so the phases do not all
        // acquire identically; the loop converges from wherever it starts.
        let start = -((phase_index as f64 / phases as f64) * PLL_TICKS_PER_BIT) as i64 as i32;
        Self {
            acc: 0.0,
            clock: -offset,
            period,
            prev_sign: None,
            prev_mag: 0.0,
            deframer: HdlcDeframer::new(cfg.clone()),
            phase_index,
            sample_rate,
            decimation,
            dpll,
            pll: start,
            pll_step: step,
            pll_prev_sample_sign: None,
            pll_transitions: 0,
            pll_locked_inertia: locked_inertia,
            pll_searching_inertia: searching_inertia,
        }
    }

    #[inline]
    fn push_soft(&mut self, soft: f32, dec_sample: u64) -> Option<DecodedFrame> {
        if self.dpll {
            return self.push_soft_dpll(soft, dec_sample);
        }
        self.acc += soft;
        self.clock += 1.0;
        if self.clock < self.period {
            return None;
        }
        self.clock -= self.period;
        let v = std::mem::take(&mut self.acc);
        self.emit(v, dec_sample)
    }

    /// Integrate the discriminator output and let sign transitions steer the
    /// bit clock.  A transition marks a bit boundary; the accumulator is
    /// nudged toward zero (the boundary) by an inertia factor, and a bit is
    /// sampled when the accumulator wraps from positive to negative, half a
    /// bit later -- i.e. at the centre of the bit.  This is the same loop as
    /// Dire Wolf's `nudge_pll`, which follows transmitters a percent or two
    /// off nominal and slow drift that a fixed grid cannot.
    #[inline]
    fn push_soft_dpll(&mut self, soft: f32, dec_sample: u64) -> Option<DecodedFrame> {
        let prev_pll = self.pll;
        self.pll = self.pll.wrapping_add(self.pll_step);

        let sign = soft >= 0.0;
        if let Some(prev) = self.pll_prev_sample_sign
            && sign != prev
        {
            let inertia = if self.pll_transitions < PLL_LOCK_TRANSITIONS {
                self.pll_searching_inertia
            } else {
                self.pll_locked_inertia
            };
            self.pll = (self.pll as f64 * inertia) as i32;
            self.pll_transitions = self.pll_transitions.saturating_add(1);
        }
        self.pll_prev_sample_sign = Some(sign);

        if prev_pll > 0 && self.pll <= 0 {
            // The loop samples instantaneously at mid-bit, as Dire Wolf's
            // A+ demodulator does; integrating across the wrap would mix
            // the two adjacent bits.
            return self.emit(soft, dec_sample);
        }
        None
    }

    #[inline]
    fn emit(&mut self, v: f32, dec_sample: u64) -> Option<DecodedFrame> {
        let mag = v.abs();
        let sign = v >= 0.0;
        let mut frame = None;
        if let Some(prev) = self.prev_sign {
            // NRZI: no transition means a 1 bit; a transition means a 0 bit.
            let bit = sign == prev;
            let conf = mag.min(self.prev_mag);
            let sample_index = dec_sample * self.decimation as u64;
            if let Some(f) = self.deframer.push(SoftBit {
                value: bit,
                confidence: conf,
                sample_index,
            }) {
                frame = Some(f);
            }
        }
        self.prev_sign = Some(sign);
        self.prev_mag = mag;
        frame
    }
}

/// Tunable demodulator hypothesis.
#[derive(Clone, Debug)]
pub struct AfskConfig {
    /// Audio sample rate.
    pub sample_rate: f64,
    pub baud: f64,
    /// Mark tone (usually 1200 Hz).
    pub mark_hz: f64,
    /// Space tone (usually 2200 Hz).
    pub space_hz: f64,
    /// Low-pass cutoff of the complex baseband filter, in Hz.  Should exceed
    /// half the tone spacing by enough to pass the modulation sidebands.
    pub baseband_cutoff_hz: f64,
    /// Decimation factor after the baseband filter.
    pub decimation: u32,
    /// Number of timing phases per bit period.
    pub timing_phases: usize,
    /// Time constant (seconds) of the DC/tuning-offset tracker.  Set to 0 to
    /// disable.
    pub dc_tau_s: f64,
    /// Add this fraction of the tracked signal amplitude as a slicing bias.
    pub slicer_bias: f32,
    /// Linear-phase real band-pass pre-filter (essential in a busy channel:
    /// voice energy otherwise leaks into the phase discriminator).
    pub prefilter: bool,
    pub prefilter_low_hz: f64,
    pub prefilter_high_hz: f64,
    /// Track bit timing with a DPLL instead of a fixed phase grid.
    pub dpll: bool,
    /// DPLL inertia (fraction of the phase error removed per transition)
    /// once the loop has seen enough transitions to be considered locked.
    pub pll_locked_inertia: f64,
    /// DPLL inertia while acquiring lock.
    pub pll_searching_inertia: f64,
    pub hdlc: HdlcConfig,
}

impl AfskConfig {
    pub fn bell202(sample_rate: f64) -> Self {
        Self {
            sample_rate,
            baud: 1200.0,
            mark_hz: 1200.0,
            space_hz: 2200.0,
            baseband_cutoff_hz: 1200.0,
            decimation: 4,
            timing_phases: 8,
            dc_tau_s: 0.0,
            slicer_bias: 0.0,
            // The discriminator needs the full FSK sidebands; a narrow real
            // pre-filter distorts the phase trajectory.  Leave it available
            // but off by default.
            prefilter: false,
            prefilter_low_hz: 700.0,
            prefilter_high_hz: 3000.0,
            dpll: false,
            pll_locked_inertia: 0.74,
            pll_searching_inertia: 0.50,
            hdlc: HdlcConfig::default(),
        }
    }

    fn center_hz(&self) -> f64 {
        (self.mark_hz + self.space_hz) / 2.0
    }
}

/// Streaming AFSK demodulator.  Feed arbitrary blocks of mono samples; frames
/// are returned as they complete.
/// Key for the part of the discriminator front-end that depends only on the
/// input rate, tone centre, decimation and pre-filter settings -- not on the
/// baseband cutoff or timing mode.  Hypotheses with the same key can share
/// one [`AfskFront`] (anti-alias filter, pre-filter, mixer and oscillator).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AfskFrontKey {
    sample_rate: u64,
    center_hz: u64,
    decimation: u32,
    prefilter: bool,
    prefilter_low_hz: u64,
    prefilter_high_hz: u64,
}

pub(crate) fn front_key(cfg: &AfskConfig) -> AfskFrontKey {
    AfskFrontKey {
        sample_rate: cfg.sample_rate.to_bits(),
        center_hz: cfg.center_hz().to_bits(),
        decimation: cfg.decimation,
        prefilter: cfg.prefilter,
        prefilter_low_hz: cfg.prefilter_low_hz.to_bits(),
        prefilter_high_hz: cfg.prefilter_high_hz.to_bits(),
    }
}

/// Shared front-end: anti-alias low-pass at the input rate, optional
/// linear-phase pre-filter, and complex mixing to baseband at the decimated
/// rate.  Emits `(mixed complex baseband sample, input samples seen)` for
/// every decimated sample.  Several discriminator hypotheses with different
/// baseband cutoffs can consume the same stream.
pub(crate) struct AfskFront {
    // Oscillator: e^{-j w n}.
    osc_re: f32,
    osc_im: f32,
    step_re: f32,
    step_im: f32,
    osc_phase: u32,
    decim_lp: [Biquad; 2],
    pre_fir: Option<Fir>,
    decim_counter: u32,
    decimation: u32,
    total_samples: u64,
}

impl AfskFront {
    pub(crate) fn new(cfg: &AfskConfig) -> Self {
        let fs = cfg.sample_rate;
        let fs_dec = fs / cfg.decimation as f64;
        let w = 2.0 * std::f64::consts::PI * cfg.center_hz() / fs_dec;
        let decim_lp = [
            Biquad::lowpass(fs, 3300.0, 0.541_196_1),
            Biquad::lowpass(fs, 3300.0, 1.306_562_9),
        ];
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
        Self {
            osc_re: 1.0,
            osc_im: 0.0,
            step_re: w.cos() as f32,
            step_im: (-w.sin()) as f32,
            osc_phase: 0,
            decim_lp,
            pre_fir,
            decim_counter: 0,
            decimation: cfg.decimation,
            total_samples: 0,
        }
    }

    pub(crate) fn process(&mut self, samples: &[f32], out: &mut Vec<(Complex, u64)>) {
        out.clear();
        for &x0 in samples {
            let mut x = x0;
            for s in &mut self.decim_lp {
                x = s.process(x);
            }
            self.decim_counter += 1;
            self.total_samples += 1;
            if self.decim_counter >= self.decimation {
                self.decim_counter = 0;
                if let Some(f) = &mut self.pre_fir {
                    x = f.process(x);
                }
                // Mix to complex baseband at the decimated rate.
                let re = x * self.osc_re;
                let im = x * self.osc_im;
                let nr = self.osc_re * self.step_re - self.osc_im * self.step_im;
                let ni = self.osc_re * self.step_im + self.osc_im * self.step_re;
                self.osc_re = nr;
                self.osc_im = ni;
                self.osc_phase += 1;
                if self.osc_phase >= 4096 {
                    self.osc_phase = 0;
                    let m = (self.osc_re * self.osc_re + self.osc_im * self.osc_im).sqrt();
                    if m > 1e-12 {
                        self.osc_re /= m;
                        self.osc_im /= m;
                    }
                }
                out.push((Complex { re, im }, self.total_samples));
            }
        }
    }
}

pub struct AfskDemod {
    cfg: AfskConfig,
    /// Own front-end for standalone use; `None` when driven by a shared
    /// [`AfskFront`] through [`AfskDemod::process_mixed`].
    front: Option<AfskFront>,
    // Complex baseband low-pass filters (I and Q) at the decimated rate.
    lpf_i: [Biquad; 2],
    lpf_q: [Biquad; 2],
    dec_sample: u64,
    prev: Option<Complex>,
    // Slow mean tracker for tuning offset.
    dc: f32,
    dc_alpha: f32,
    // Smoothed amplitude for the optional slicer bias.
    amp: f32,
    amp_alpha: f32,
    bank: TimingBank,
}

impl AfskDemod {
    pub fn new(cfg: AfskConfig) -> Self {
        Self::with_front(cfg, true)
    }

    /// Demodulator that leaves the shared front-end to the caller: feed
    /// [`AfskDemod::process_mixed`] with samples produced by one [`AfskFront`].
    pub(crate) fn new_shared(cfg: AfskConfig) -> Self {
        Self::with_front(cfg, false)
    }

    fn with_front(cfg: AfskConfig, own_front: bool) -> Self {
        let fs = cfg.sample_rate;
        let fs_dec = fs / cfg.decimation as f64;
        let period = fs_dec / cfg.baud;
        let dc_alpha = if cfg.dc_tau_s > 0.0 {
            1.0 / (cfg.dc_tau_s * fs_dec)
        } else {
            0.0
        };
        let amp_alpha = 1.0 / (0.05 * fs_dec);
        let fc = cfg.baseband_cutoff_hz;
        let lpf_i = [
            Biquad::lowpass(fs_dec, fc, 0.541_196_1),
            Biquad::lowpass(fs_dec, fc, 1.306_563),
        ];
        let lpf_q = lpf_i;
        let front = own_front.then(|| AfskFront::new(&cfg));
        let bank = TimingBank {
            cfg: cfg.hdlc.clone(),
            period,
            trackers: (0..cfg.timing_phases)
                .map(|i| {
                    Tracker::new(
                        i,
                        cfg.timing_phases,
                        period,
                        &cfg.hdlc,
                        cfg.sample_rate,
                        cfg.decimation,
                        cfg.dpll,
                        cfg.pll_locked_inertia,
                        cfg.pll_searching_inertia,
                    )
                })
                .collect(),
        };
        Self {
            cfg,
            front,
            lpf_i,
            lpf_q,
            dec_sample: 0,
            prev: None,
            dc: 0.0,
            dc_alpha: dc_alpha as f32,
            amp: 0.0,
            amp_alpha: amp_alpha as f32,
            bank,
        }
    }

    pub fn sample_rate(&self) -> f64 {
        self.cfg.sample_rate
    }

    /// Process a block of mono samples.
    pub fn process(&mut self, samples: &[f32]) -> Vec<AfskFrame> {
        let mut mixed = Vec::new();
        let front = self
            .front
            .as_mut()
            .expect("standalone demod has a front-end");
        front.process(samples, &mut mixed);
        self.process_mixed(&mixed)
    }

    /// Process mixed complex baseband samples from a shared [`AfskFront`].
    pub(crate) fn process_mixed(&mut self, mixed: &[(Complex, u64)]) -> Vec<AfskFrame> {
        let mut out = Vec::new();
        for &(mixed_sample, total_samples) in mixed {
            let mixed_sample = mixed_sample;
            let mut fi = mixed_sample.re;
            for s in &mut self.lpf_i {
                fi = s.process(fi);
            }
            let mut fq = mixed_sample.im;
            for s in &mut self.lpf_q {
                fq = s.process(fq);
            }
            let z = Complex { re: fi, im: fq };
            if let Some(p) = self.prev {
                // imag(z * conj(p)) = |z||p| sin(dphi)
                let soft = z.im * p.re - z.re * p.im;

                // Slow tuning-offset tracker.
                if self.dc_alpha > 0.0 {
                    self.dc += self.dc_alpha * (soft - self.dc);
                }
                let centred = soft - self.dc;

                // Amplitude tracker, used only for an optional deliberate
                // slicer bias.
                self.amp += self.amp_alpha * (centred.abs() - self.amp);
                let biased = centred + self.cfg.slicer_bias * self.amp;

                let n = self.dec_sample;
                for tr in &mut self.bank.trackers {
                    if let Some(f) = tr.push_soft(biased, n) {
                        out.push(AfskFrame {
                            frame: f,
                            phase: tr.phase_index,
                            time_s: total_samples as f64 / self.cfg.sample_rate,
                        });
                    }
                }
            }
            self.prev = Some(z);
            self.dec_sample += 1;
        }
        out
    }

    pub fn finish(&mut self) -> Vec<AfskFrame> {
        Vec::new()
    }
}

#[derive(Clone, Debug)]
pub struct AfskFrame {
    pub frame: DecodedFrame,
    pub phase: usize,
    pub time_s: f64,
}

/// One-shot decode of a complete mono buffer.
pub fn decode_afsk(samples: &[f32], cfg: &AfskConfig) -> Vec<AfskFrame> {
    let mut d = AfskDemod::new(cfg.clone());
    let mut out = d.process(samples);
    out.extend(d.finish());
    out
}

/// Recover the frequency-discriminator baseband of an AFSK signal for
/// diagnostic displays such as an eye diagram.
///
/// Returns `(samples, rate)` where the samples are the phase-difference
/// discriminator output at `cfg.sample_rate / cfg.decimation as f64`.  The
/// sign follows the demodulator's soft symbol convention (positive on the
/// space-tone side of the centre frequency); any tuning offset appears as DC
/// and is left for the caller to remove.
pub fn afsk_discriminator_baseband(samples: &[f32], cfg: &AfskConfig) -> (Vec<f32>, f64) {
    let fs_dec = cfg.sample_rate / cfg.decimation as f64;
    let fc = cfg.baseband_cutoff_hz;
    let mut front = AfskFront::new(cfg);
    let mut mixed = Vec::new();
    front.process(samples, &mut mixed);
    let mut lpf_i = [
        Biquad::lowpass(fs_dec, fc, 0.541_196_1),
        Biquad::lowpass(fs_dec, fc, 1.306_563),
    ];
    let mut lpf_q = lpf_i;
    let mut prev: Option<Complex> = None;
    let mut out = Vec::with_capacity(mixed.len());
    for &(sample, _) in &mixed {
        let mut re = sample.re;
        for section in &mut lpf_i {
            re = section.process(re);
        }
        let mut im = sample.im;
        for section in &mut lpf_q {
            im = section.process(im);
        }
        let z = Complex { re, im };
        if let Some(p) = prev {
            // Same phase-difference discriminator as `AfskDemod`.
            out.push(z.im * p.re - z.re * p.im);
        }
        prev = Some(z);
    }
    (out, fs_dec)
}

/// Generate a phase-continuous Bell 202 AFSK signal from HDLC bits (with
/// flags).  Used by tests and signal-level benchmarks.
pub fn modulate_afsk(
    hdlc_bits: &[bool],
    sample_rate: f64,
    baud: f64,
    mark_hz: f64,
    space_hz: f64,
    amplitude: f32,
    phase: f64,
) -> Vec<f32> {
    let spb = sample_rate / baud;
    let total = (hdlc_bits.len() as f64 * spb).ceil() as usize;
    let mut out = Vec::with_capacity(total);
    let mut ph = phase;
    // NRZI: 1 = keep tone, 0 = toggle.  Start on mark.
    let mut mark = true;
    for (i, &bit) in hdlc_bits.iter().enumerate() {
        if !bit {
            mark = !mark;
        }
        let f = if mark { mark_hz } else { space_hz };
        let start = (i as f64 * spb).round() as usize;
        let end = (((i + 1) as f64) * spb).round() as usize;
        for _ in start..end {
            out.push(amplitude * ph.sin() as f32);
            ph += 2.0 * std::f64::consts::PI * f / sample_rate;
            if ph > std::f64::consts::TAU {
                ph -= std::f64::consts::TAU;
            }
        }
    }
    out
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

    fn decode_first_good(samples: &[f32], cfg: &AfskConfig) -> Vec<Vec<u8>> {
        decode_afsk(samples, cfg)
            .into_iter()
            .filter(|f| f.frame.crc_ok)
            .map(|f| f.frame.data)
            .collect()
    }

    #[test]
    fn clean_loopback() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">clean loopback");
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        let audio = modulate_afsk(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.5, 0.3);
        let got = decode_first_good(&audio, &AfskConfig::bell202(44100.0));
        assert!(
            got.iter().any(|d| d == &raw),
            "clean signal not decoded; got {} frames",
            got.len()
        );
    }

    #[test]
    fn discriminator_baseband_is_usable_for_eye_diagrams() {
        let mut bits = Vec::new();
        let mut lfsr = 0xACE1u16;
        for _ in 0..160 {
            lfsr = (lfsr >> 1) ^ if lfsr & 1 != 0 { 0xB400 } else { 0 };
            bits.push(lfsr & 1 != 0);
        }
        let audio = modulate_afsk(&bits, 48_000.0, 1200.0, 1200.0, 2200.0, 0.5, 0.3);
        let cfg = AfskConfig::bell202(48_000.0);
        let (baseband, rate) = afsk_discriminator_baseband(&audio, &cfg);
        assert!((rate - 12_000.0).abs() < 1e-6);

        // Reconstruct which tone each bit used (NRZI, starting on mark).
        let mut mark = true;
        let mut tones = Vec::with_capacity(bits.len());
        for &bit in &bits {
            if !bit {
                mark = !mark;
            }
            tones.push(mark);
        }
        // Find the filter/discriminator delay that best aligns symbol centres
        // with the discriminator sign: mark is below the 1700 Hz centre and
        // therefore negative; space is positive.
        let mut best = (0usize, 0.0f64);
        for delay in 0..40usize {
            let mut ok = 0usize;
            let mut total = 0usize;
            for (i, &is_mark) in tones.iter().enumerate().skip(12).take(136) {
                let centre = (i as f64 + 0.5) * 40.0;
                let Some(&v) = baseband.get((centre / 4.0) as usize + delay) else {
                    continue;
                };
                if (v >= 0.0) == !is_mark {
                    ok += 1;
                }
                total += 1;
            }
            let acc = ok as f64 / total.max(1) as f64;
            if acc > best.1 {
                best = (delay, acc);
            }
        }
        assert!(
            best.1 > 0.95,
            "baseband should follow the tones at symbol centres, best {:.2} at delay {}",
            best.1,
            best.0
        );

        // Unlike the constant-envelope AFSK audio, the discriminated baseband
        // has distinct levels and transition regions.
        let max = baseband
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1e-9);
        let near_zero = baseband.iter().filter(|&&v| v.abs() < 0.2 * max).count();
        assert!(
            near_zero * 50 > baseband.len(),
            "baseband should transition between levels (got {near_zero}/{} near zero)",
            baseband.len()
        );
    }

    #[test]
    fn de_emphasized_loopback() {
        let raw = build_ui_frame(
            ("WA6YLB", 4),
            ("APRS", 0),
            &[("N6EX", 5, true)],
            b">de-emphasis should not matter",
        );
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        let audio = modulate_afsk(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.5, 0.0);
        // 6 dB/octave low pass at 300 Hz: strong high-frequency attenuation.
        let audio = de_emphasis(&audio, 44100.0, 300.0);
        let got = decode_first_good(&audio, &AfskConfig::bell202(44100.0));
        assert!(
            got.iter().any(|d| d == &raw),
            "de-emphasized signal not decoded; got {} frames",
            got.len()
        );
    }

    #[test]
    fn noisy_loopback() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">noisy channel test 123");
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        let audio = modulate_afsk(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.2, 0.0);
        let audio = add_noise(&audio, 0.05, 0x1234_5678);
        let got = decode_first_good(&audio, &AfskConfig::bell202(44100.0));
        assert!(
            got.iter().any(|d| d == &raw),
            "noisy signal not decoded; got {} frames",
            got.len()
        );
    }

    #[test]
    fn dpll_tracks_off_nominal_baud() {
        // A transmitter more than a percent off nominal, outside the baud
        // bank: a fixed 1200-baud grid drifts many bits over a long frame,
        // while the DPLL follows the signal.
        let info: Vec<u8> = (0..200).map(|i| 0x41 + (i % 26) as u8).collect();
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], &info);
        let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
        for baud in [1185.0, 1215.0] {
            let audio = modulate_afsk(&bits, 44100.0, baud, 1200.0, 2200.0, 0.5, 0.3);
            let mut cfg = AfskConfig::bell202(44100.0);
            cfg.dpll = true;
            let got = decode_first_good(&audio, &cfg);
            assert!(
                got.iter().any(|d| d == &raw),
                "DPLL failed at {baud} baud; got {} frames",
                got.len()
            );
            let fixed = decode_first_good(&audio, &AfskConfig::bell202(44100.0));
            assert!(
                !fixed.iter().any(|d| d == &raw),
                "fixed grid unexpectedly decoded {baud} baud"
            );
        }
    }

    #[test]
    fn every_frame_bit_length_works() {
        // Frames of several lengths exercise bit stuffing and timing across
        // many bit periods.
        for len in [1usize, 7, 40, 200] {
            let info: Vec<u8> = (0..len).map(|i| 0x41 + (i % 26) as u8).collect();
            let raw = build_ui_frame(("N0CALL", 1), ("APRS", 0), &[], &info);
            let bits = with_idle(encode_hdlc(&with_fcs(&raw)));
            let audio = modulate_afsk(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.3, 0.0);
            let got = decode_first_good(&audio, &AfskConfig::bell202(44100.0));
            assert!(
                got.iter().any(|d| d == &raw),
                "length {len} not decoded; got {} frames",
                got.len()
            );
        }
    }
}
