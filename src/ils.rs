//! ILS (Instrument Landing System) localizer / glide-slope analogue decoder.
//!
//! ILS localizer and glide-slope carriers are amplitude-modulated by 90 Hz
//! and 150 Hz tones.  The difference in depth of modulation (DDM),
//! `(m150 - m90) / (m150 + m90)`, indicates angular deviation from the
//! runway centreline or glide path.  This decoder works on channel IQ
//! (carrier centred near DC), recovers the AM envelope, extracts the two
//! tone amplitudes and reports DDM, deviation and tone levels.

pub const AUDIO_RATE: f64 = 32_000.0;
const TONE_90_HZ: f64 = 90.0;
const TONE_150_HZ: f64 = 150.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IlsKind {
    /// Localizer: full-scale DDM 0.155 corresponds to ±2.5°.
    Localizer,
    /// Glide slope: full-scale DDM 0.175 corresponds to ±0.8°.
    Glideslope,
}

impl IlsKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Localizer => "ILS localizer",
            Self::Glideslope => "ILS glide slope",
        }
    }
    pub fn full_scale_ddm(self) -> f32 {
        match self {
            Self::Localizer => 0.155,
            Self::Glideslope => 0.175,
        }
    }
    pub fn full_scale_deg(self) -> f32 {
        match self {
            Self::Localizer => 2.5,
            Self::Glideslope => 0.8,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IlsReading {
    pub time_s: f64,
    pub kind: IlsKind,
    /// `(m150 - m90) / (m150 + m90)`.
    pub ddm: f32,
    /// Angular deviation implied by the DDM and the ILS full-scale scaling.
    pub deviation_deg: f32,
    pub tone90: f32,
    pub tone150: f32,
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
    fn norm(self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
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

/// Streaming ILS localizer/glide-slope decoder for complex channel IQ.
pub struct IlsDecoder {
    in_rate: f64,
    kind: IlsKind,
    resample_step: f64,
    resample_next: f64,
    input_index: u64,
    resample_prev: Cf,
    have_prev: bool,
    nco90: Nco,
    nco150: Nco,
    lp90_a: OnePole,
    lp90_b: OnePole,
    lp150_a: OnePole,
    lp150_b: OnePole,
    env_dc: OnePole,
    samples: u64,
    since_emit: u64,
}

impl IlsDecoder {
    pub fn new(sample_rate: f64, kind: IlsKind) -> Self {
        let fs = AUDIO_RATE;
        let in_rate = if sample_rate.is_finite() && sample_rate > 20_000.0 {
            sample_rate
        } else {
            25_000.0
        };
        Self {
            in_rate,
            kind,
            resample_step: in_rate / AUDIO_RATE,
            resample_next: 0.0,
            input_index: 0,
            resample_prev: Cf::default(),
            have_prev: false,
            nco90: Nco::new(fs, TONE_90_HZ),
            nco150: Nco::new(fs, TONE_150_HZ),
            lp90_a: OnePole::new(fs, 4.0),
            lp90_b: OnePole::new(fs, 4.0),
            lp150_a: OnePole::new(fs, 4.0),
            lp150_b: OnePole::new(fs, 4.0),
            env_dc: OnePole::new(fs, 1.0),
            samples: 0,
            since_emit: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.in_rate, self.kind);
    }

    fn process_sample(&mut self, s: Cf, out: &mut Vec<IlsReading>) {
        let fs = AUDIO_RATE;
        let env = s.norm();
        let env_smooth = self.env_dc.process(Cf::new(env, 0.0)).re;
        let ac = env - env_smooth;

        let n90 = self.nco90.next();
        let p90 = self
            .lp90_b
            .process(self.lp90_a.process(Cf::new(ac * n90.re, -ac * n90.im)));
        let n150 = self.nco150.next();
        let p150 = self
            .lp150_b
            .process(self.lp150_a.process(Cf::new(ac * n150.re, -ac * n150.im)));

        self.samples += 1;
        if self.samples < (fs * 0.8) as u64 {
            return;
        }
        self.since_emit += 1;
        if self.since_emit >= (fs * 0.5) as u64 {
            self.since_emit = 0;
            // The complex mixer halves the tone amplitude; restore relative
            // AM tone depth (a 100 % modulated tone gives m=1).
            let m90 = 2.0 * p90.norm();
            let m150 = 2.0 * p150.norm();
            if env_smooth > 1e-5 && (m90 + m150) > 1e-4 {
                let ddm = (m150 - m90) / (m150 + m90);
                let deviation_deg = ddm / self.kind.full_scale_ddm() * self.kind.full_scale_deg();
                out.push(IlsReading {
                    time_s: self.samples as f64 / fs,
                    kind: self.kind,
                    ddm,
                    deviation_deg,
                    tone90: m90,
                    tone150: m150,
                    signal: env_smooth,
                });
            }
        }
    }

    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<IlsReading> {
        let mut out = Vec::new();
        for &(re, im) in samples {
            let cur = Cf::new(re, im);
            if !self.have_prev {
                self.resample_prev = cur;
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
        }
        out
    }
}

/// Convenience one-shot decode.
pub fn decode_ils(samples: &[(f32, f32)], sample_rate: f64, kind: IlsKind) -> Vec<IlsReading> {
    let mut d = IlsDecoder::new(sample_rate, kind);
    d.push(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_ils(seconds: f64, m90: f64, m150: f64, fs: f64) -> Vec<(f32, f32)> {
        let n = (seconds * fs) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / fs;
            let env = 1.0
                + m90 * (2.0 * std::f64::consts::PI * TONE_90_HZ * t).cos()
                + m150 * (2.0 * std::f64::consts::PI * TONE_150_HZ * t).cos();
            out.push((env as f32, 0.0));
        }
        out
    }

    #[test]
    fn decodes_synthetic_ils_ddm() {
        for &(m90, m150, rate) in &[
            (0.3f64, 0.1f64, 25_000.0f64),
            (0.1, 0.3, 32_000.0),
            (0.2, 0.2, 48_000.0),
            (0.05, 0.45, 25_000.0),
        ] {
            let iq = synth_ils(2.5, m90, m150, rate);
            let readings = decode_ils(&iq, rate, IlsKind::Localizer);
            assert!(!readings.is_empty(), "no readings at rate {rate}");
            let r = readings.last().unwrap();
            let want = (m150 - m90) / (m150 + m90);
            assert!(
                (r.ddm as f64 - want).abs() < 0.04,
                "m90={m90} m150={m150} got ddm {} want {want}",
                r.ddm
            );
            assert!((r.tone90 as f64 - m90).abs() < 0.04);
            assert!((r.tone150 as f64 - m150).abs() < 0.04);
            assert_eq!(r.kind, IlsKind::Localizer);
        }
    }

    #[test]
    fn glide_slope_scaling_and_silence() {
        let iq = synth_ils(2.5, 0.1, 0.3, 25_000.0);
        let r = decode_ils(&iq, 25_000.0, IlsKind::Glideslope)
            .pop()
            .expect("reading");
        assert_eq!(r.kind, IlsKind::Glideslope);
        assert!(r.ddm > 0.4 && r.ddm < 0.6, "ddm {}", r.ddm);
        assert!((r.deviation_deg - r.ddm / 0.175 * 0.8).abs() < 1e-4);
        let silence = vec![(0.0f32, 0.0f32); 40_000];
        assert!(decode_ils(&silence, 25_000.0, IlsKind::Localizer).is_empty());
    }
}
