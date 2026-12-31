//! VOR (VHF Omnidirectional Range) analogue navigation receiver.
//!
//! A VOR station transmits an AM carrier carrying a 30 Hz reference tone and
//! a 9960 Hz subcarrier that is frequency-modulated at 30 Hz (deviation
//! ±480 Hz).  The phase of the 30 Hz modulation on the subcarrier relative to
//! the 30 Hz reference tone gives the aircraft's magnetic radial from the
//! station.  This decoder works on channel IQ (carrier centred near DC),
//! recovers the AM envelope, extracts the reference phasor and the FM
//! subcarrier's 30 Hz modulation phasor, and reports the phase difference.
//!
//! The station's Morse identifier and voice are ignored; only the steady
//! radial information is emitted at roughly one reading per second.

pub const AUDIO_RATE: f64 = 32_000.0;
const REF_HZ: f64 = 30.0;
const SUBCARRIER_HZ: f64 = 9_960.0;
const FM_DEVIATION_PER_30HZ: f64 = 480.0 / 30.0;

/// One VOR radial reading.
#[derive(Clone, Debug, PartialEq)]
pub struct VorReading {
    /// Seconds from the start of the stream to this reading.
    pub time_s: f64,
    /// Magnetic radial in degrees (0..360) from the station.
    pub radial_deg: f64,
    /// Amplitude of the recovered 30 Hz reference component.
    pub ref_level: f32,
    /// Amplitude of the recovered subcarrier 30 Hz variable component.
    pub var_level: f32,
    /// Mean AM carrier envelope level.
    pub signal: f32,
}

#[derive(Clone, Copy, Default)]
struct Cf {
    re: f32,
    im: f32,
}
impl Cf {
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    fn mul(self, o: Cf) -> Cf {
        Cf::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn conj(self) -> Cf {
        Cf::new(self.re, -self.im)
    }
    fn norm(self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
    fn angle(self) -> f32 {
        self.im.atan2(self.re)
    }
}

#[derive(Clone, Copy)]
struct OnePole {
    re: f32,
    im: f32,
    a: f32,
}
impl OnePole {
    fn new(fs: f64, fc: f64) -> Self {
        let a = 1.0 - (-2.0 * std::f64::consts::PI * fc / fs).exp();
        Self {
            re: 0.0,
            im: 0.0,
            a: a as f32,
        }
    }
    fn process(&mut self, x: Cf) -> Cf {
        self.re += self.a * (x.re - self.re);
        self.im += self.a * (x.im - self.im);
        Cf::new(self.re, self.im)
    }
}

#[derive(Clone, Copy)]
struct Nco {
    phase: f64,
    step: f64,
}
impl Nco {
    fn new(fs: f64, hz: f64) -> Self {
        Self {
            phase: 0.0,
            step: 2.0 * std::f64::consts::PI * hz / fs,
        }
    }
    fn next(&mut self) -> Cf {
        let (s, c) = self.phase.sin_cos();
        self.phase += self.step;
        if self.phase > 2.0 * std::f64::consts::PI {
            self.phase -= 2.0 * std::f64::consts::PI;
        }
        Cf::new(c as f32, s as f32)
    }
}

struct ComplexFir {
    taps: Vec<f32>,
    ring: Vec<Cf>,
    pos: usize,
    delay: usize,
}
impl ComplexFir {
    fn new(fs: f64, cutoff_hz: f64, taps: usize) -> Self {
        let taps = taps | 1;
        let m = (taps - 1) as f64;
        let fc = cutoff_hz / fs;
        let mut h = vec![0.0f32; taps];
        let mut sum = 0.0f64;
        for (n, tap) in h.iter_mut().enumerate() {
            let x = n as f64 - m / 2.0;
            let sinc = if x.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
            };
            let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / m).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * n as f64 / m).cos();
            *tap = (sinc * w) as f32;
            sum += *tap as f64;
        }
        for tap in &mut h {
            *tap = (*tap as f64 / sum) as f32;
        }
        let delay = (taps - 1) / 2;
        Self {
            taps: h,
            ring: vec![Cf::default(); taps],
            pos: 0,
            delay,
        }
    }
    fn process(&mut self, x: Cf) -> Cf {
        self.ring[self.pos] = x;
        self.pos = (self.pos + 1) % self.taps.len();
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        let n = self.taps.len();
        let mut idx = self.pos; // oldest sample
        for &t in &self.taps {
            let v = self.ring[idx];
            re += v.re * t;
            im += v.im * t;
            idx += 1;
            if idx >= n {
                idx = 0;
            }
        }
        Cf::new(re, im)
    }
}

/// Streaming VOR decoder for complex channel IQ.
pub struct VorDecoder {
    in_rate: f64,
    resample_step: f64,
    resample_next: f64,
    input_index: u64,
    resample_prev: Cf,
    have_prev: bool,
    last_sample: Cf,
    nco_ref: Nco,
    nco_sub: Nco,
    nco_var: Nco,
    lp_ref: OnePole,
    lp_ref2: OnePole,
    sub_fir: ComplexFir,
    lp_var: OnePole,
    lp_var2: OnePole,
    lp_dc: OnePole,
    prev_sub: Cf,
    have_prev_sub: bool,
    ref_delay: Vec<f32>,
    ref_pos: usize,
    samples: u64,
    since_emit: u64,
    env_dc: OnePole,
    warm: bool,
}

impl VorDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs = AUDIO_RATE;
        let sub_fir = ComplexFir::new(fs, 1800.0, 65);
        let ref_delay_len = sub_fir.delay.max(1);
        Self {
            in_rate: if sample_rate.is_finite() && sample_rate > 20_000.0 {
                sample_rate
            } else {
                25_000.0
            },
            resample_step: if sample_rate.is_finite() && sample_rate > 20_000.0 {
                sample_rate
            } else {
                25_000.0
            } / 32000.0,
            resample_next: 0.0,
            input_index: 0,
            resample_prev: Cf::default(),
            have_prev: false,
            last_sample: Cf::default(),
            nco_ref: Nco::new(fs, REF_HZ),
            nco_sub: Nco::new(fs, SUBCARRIER_HZ),
            nco_var: Nco::new(fs, REF_HZ),
            lp_ref: OnePole::new(fs, 5.0),
            lp_ref2: OnePole::new(fs, 5.0),
            sub_fir,
            lp_var: OnePole::new(fs, 5.0),
            lp_var2: OnePole::new(fs, 5.0),
            lp_dc: OnePole::new(fs, 0.5),
            prev_sub: Cf::default(),
            have_prev_sub: false,
            ref_delay: vec![0.0; ref_delay_len],
            ref_pos: 0,
            samples: 0,
            since_emit: 0,
            env_dc: OnePole::new(fs, 1.0),
            warm: false,
        }
    }

    pub fn reset(&mut self) {
        let rate = self.in_rate;
        *self = Self::new(rate);
    }

    fn process_sample(&mut self, s: Cf, out: &mut Vec<VorReading>) {
        let fs = AUDIO_RATE;
        let env = s.norm();
        let env_smooth = self.env_dc.process(Cf::new(env, 0.0)).re;

        // Reference 30 Hz AM path, delayed by the subcarrier FIR group delay
        // so the two recovered 30 Hz phasors are time-aligned.
        let delayed_env = self.ref_delay[self.ref_pos];
        self.ref_delay[self.ref_pos] = env;
        self.ref_pos = (self.ref_pos + 1) % self.ref_delay.len();
        let ref_in = delayed_env - env_smooth;
        let nref = self.nco_ref.next();
        let ref_mix = Cf::new(ref_in * nref.re, -ref_in * nref.im);
        let ref_phasor = self.lp_ref2.process(self.lp_ref.process(ref_mix));

        // 9960 Hz FM subcarrier: downmix, linear-phase low-pass (preserves FM
        // sideband phase), then phase-difference frequency demodulation.
        let nsub = self.nco_sub.next();
        let sub_mix = Cf::new(env * nsub.re, -env * nsub.im);
        let sub_lp = self.sub_fir.process(sub_mix);
        let var_phasor = if self.have_prev_sub {
            let prod = sub_lp.mul(self.prev_sub.conj());
            let dphase = prod.angle() as f64;
            let inst_hz = dphase * fs / (2.0 * std::f64::consts::PI);
            let dc = self.lp_dc.process(Cf::new(inst_hz as f32, 0.0)).re as f64;
            let dev = (inst_hz - dc) / FM_DEVIATION_PER_30HZ;
            let nvar = self.nco_var.next();
            let var_mix = Cf::new(dev as f32 * nvar.re, -(dev as f32) * nvar.im);
            self.lp_var2.process(self.lp_var.process(var_mix))
        } else {
            Cf::default()
        };
        self.prev_sub = sub_lp;
        self.have_prev_sub = true;

        self.samples += 1;
        if self.samples < (fs * 0.8) as u64 {
            return;
        }
        self.warm = true;
        self.since_emit += 1;
        if self.warm && self.since_emit >= (fs * 0.5) as u64 {
            self.since_emit = 0;
            let ref_l = ref_phasor.norm();
            let var_l = var_phasor.norm();
            if env_smooth > 1e-5 && ref_l > 1e-5 && var_l > 1e-5 {
                let mut radial = (var_phasor.angle() - ref_phasor.angle()).to_degrees();
                if radial < 0.0 {
                    radial += 360.0;
                }
                out.push(VorReading {
                    time_s: self.samples as f64 / fs,
                    radial_deg: radial as f64,
                    ref_level: ref_l,
                    var_level: var_l,
                    signal: env_smooth,
                });
            }
        }
    }

    /// Feed complex channel IQ samples; returns radial readings.
    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<VorReading> {
        let mut out = Vec::new();
        for &(re, im) in samples {
            let cur = Cf::new(re, im);
            if !self.have_prev {
                self.resample_prev = cur;
                self.last_sample = cur;
                self.have_prev = true;
                self.input_index = 0;
                self.resample_next = 0.0;
                continue;
            }
            let idx = self.input_index + 1;
            self.input_index = idx;
            while self.resample_next <= idx as f64 {
                let frac = (self.resample_next - (idx as f64 - 1.0)).clamp(0.0, 1.0) as f32;
                let s = Cf::new(
                    self.resample_prev.re + (cur.re - self.resample_prev.re) * frac,
                    self.resample_prev.im + (cur.im - self.resample_prev.im) * frac,
                );
                self.process_sample(s, &mut out);
                self.resample_next += self.resample_step;
            }
            self.resample_prev = cur;
            self.last_sample = cur;
        }
        out
    }
}

/// Convenience one-shot decode.
pub fn decode_vor(samples: &[(f32, f32)], sample_rate: f64) -> Vec<VorReading> {
    let mut d = VorDecoder::new(sample_rate);
    d.push(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_vor(seconds: f64, radial_deg: f64, fs: f64) -> Vec<(f32, f32)> {
        let n = (seconds * fs) as usize;
        let mut out = Vec::with_capacity(n);
        let phi = radial_deg.to_radians();
        for i in 0..n {
            let t = i as f64 / fs;
            let ref_tone = 1.0 + 0.3 * (2.0 * std::f64::consts::PI * REF_HZ * t).cos();
            let beta = 480.0 / REF_HZ; // 16
            let phase = 2.0 * std::f64::consts::PI * SUBCARRIER_HZ * t
                + beta * (2.0 * std::f64::consts::PI * REF_HZ * t + phi).sin();
            let sub = 0.3 * phase.cos();
            let env = ref_tone + sub;
            out.push((env as f32, 0.0));
        }
        out
    }

    #[test]
    fn decodes_synthetic_vor_radials() {
        for (radial, rate) in [
            (0.0f64, 25_000.0f64),
            (45.0, 32_000.0),
            (180.0, 48_000.0),
            (317.0, 25_000.0),
        ] {
            let iq = synth_vor(3.0, radial, rate);
            let readings = decode_vor(&iq, rate);
            assert!(!readings.is_empty(), "no readings at rate {rate}");
            let last = readings.last().unwrap();
            let mut diff = (last.radial_deg - radial).abs();
            if diff > 180.0 {
                diff = 360.0 - diff;
            }
            assert!(
                diff < 8.0,
                "radial {radial} got {} (diff {diff})",
                last.radial_deg
            );
            assert!(last.ref_level > 0.01 && last.var_level > 0.01);
        }
    }

    #[test]
    fn silence_emits_nothing() {
        let iq = vec![(0.0f32, 0.0f32); 40_000];
        assert!(decode_vor(&iq, 25_000.0).is_empty());
    }
}
