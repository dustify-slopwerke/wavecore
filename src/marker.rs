//! ILS marker-beacon (75 MHz) analogue decoder.
//!
//! Outer, middle and inner marker beacons are AM carriers modulated by a
//! keyed audio tone: 400 Hz (outer, 2 dashes/s), 1300 Hz (middle, dot-dash
//! alternation) or 3000 Hz (inner, 6 dots/s).  This decoder measures the AM
//! envelope of the channel IQ, tracks the three tone phasors and classifies
//! the beacon from the active tone frequency.

pub const AUDIO_RATE: f64 = 32_000.0;
const OUTER_HZ: f64 = 400.0;
const MIDDLE_HZ: f64 = 1_300.0;
const INNER_HZ: f64 = 3_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerKind {
    Outer,
    Middle,
    Inner,
}

impl MarkerKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Outer => "Outer marker",
            Self::Middle => "Middle marker",
            Self::Inner => "Inner marker",
        }
    }
    pub fn tone_hz(self) -> f32 {
        match self {
            Self::Outer => OUTER_HZ as f32,
            Self::Middle => MIDDLE_HZ as f32,
            Self::Inner => INNER_HZ as f32,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkerReading {
    pub time_s: f64,
    pub kind: MarkerKind,
    /// Measured tone frequency (Hz).
    pub tone_hz: f32,
    /// Peak AM tone depth relative to the carrier level.
    pub depth: f32,
    /// Carrier/envelope level.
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
        Self {
            re: 0.0,
            im: 0.0,
            a: (1.0 - (-2.0 * std::f64::consts::PI * fc / fs).exp()) as f32,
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

pub struct MarkerDecoder {
    in_rate: f64,
    resample_step: f64,
    resample_next: f64,
    input_index: u64,
    resample_prev: Cf,
    have_prev: bool,
    nco: [Nco; 3],
    lp_a: [OnePole; 3],
    lp_b: [OnePole; 3],
    peak: [f32; 3],
    env_dc: OnePole,
    samples: u64,
    since_emit: u64,
    peak_env: f32,
}

impl MarkerDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let fs = AUDIO_RATE;
        let in_rate = if sample_rate.is_finite() && sample_rate > 20_000.0 {
            sample_rate
        } else {
            25_000.0
        };
        Self {
            in_rate,
            resample_step: in_rate / AUDIO_RATE,
            resample_next: 0.0,
            input_index: 0,
            resample_prev: Cf::default(),
            have_prev: false,
            nco: [
                Nco::new(fs, OUTER_HZ),
                Nco::new(fs, MIDDLE_HZ),
                Nco::new(fs, INNER_HZ),
            ],
            lp_a: [
                OnePole::new(fs, 40.0),
                OnePole::new(fs, 40.0),
                OnePole::new(fs, 40.0),
            ],
            lp_b: [
                OnePole::new(fs, 40.0),
                OnePole::new(fs, 40.0),
                OnePole::new(fs, 40.0),
            ],
            peak: [0.0; 3],
            env_dc: OnePole::new(fs, 1.0),
            samples: 0,
            since_emit: 0,
            peak_env: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.in_rate);
    }

    fn process_sample(&mut self, s: Cf, out: &mut Vec<MarkerReading>) {
        let fs = AUDIO_RATE;
        let env = s.norm();
        let env_smooth = self.env_dc.process(Cf::new(env, 0.0)).re;
        let ac = env - env_smooth;
        for t in 0..3 {
            let n = self.nco[t].next();
            let mix = Cf::new(ac * n.re, -ac * n.im);
            let y = self.lp_b[t].process(self.lp_a[t].process(mix));
            let depth = 2.0 * y.norm();
            if depth > self.peak[t] {
                self.peak[t] = depth;
            }
        }
        if env_smooth > self.peak_env {
            self.peak_env = env_smooth;
        }
        self.samples += 1;
        if self.samples < (fs * 0.5) as u64 {
            return;
        }
        self.since_emit += 1;
        if self.since_emit >= (fs * 0.25) as u64 {
            self.since_emit = 0;
            let signal = self.peak_env.max(1e-6);
            let mut best = 0usize;
            for t in 1..3 {
                if self.peak[t] > self.peak[best] {
                    best = t;
                }
            }
            let depth = self.peak[best] / signal;
            if signal > 1e-4 && self.peak[best] > 0.02 && depth > 0.05 {
                let kind = match best {
                    0 => MarkerKind::Outer,
                    1 => MarkerKind::Middle,
                    _ => MarkerKind::Inner,
                };
                out.push(MarkerReading {
                    time_s: self.samples as f64 / fs,
                    kind,
                    tone_hz: kind.tone_hz(),
                    depth,
                    signal,
                });
            }
            self.peak = [0.0; 3];
            self.peak_env = 0.0;
        }
    }

    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<MarkerReading> {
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

pub fn decode_marker(samples: &[(f32, f32)], sample_rate: f64) -> Vec<MarkerReading> {
    let mut d = MarkerDecoder::new(sample_rate);
    d.push(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_marker(seconds: f64, tone_hz: f64, key_hz: f64, fs: f64) -> Vec<(f32, f32)> {
        let n = (seconds * fs) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / fs;
            let on = if key_hz > 0.0 {
                (2.0 * std::f64::consts::PI * key_hz * t).sin() > 0.0
            } else {
                true
            };
            let env = 1.0
                + if on {
                    0.9 * (2.0 * std::f64::consts::PI * tone_hz * t).cos()
                } else {
                    0.0
                };
            out.push((env as f32, 0.0));
        }
        out
    }

    #[test]
    fn classifies_marker_beacons() {
        for (hz, key, rate, want) in [
            (400.0, 2.0, 25_000.0, MarkerKind::Outer),
            (1300.0, 2.0, 32_000.0, MarkerKind::Middle),
            (3000.0, 6.0, 48_000.0, MarkerKind::Inner),
        ] {
            let iq = synth_marker(2.5, hz, key, rate);
            let readings = decode_marker(&iq, rate);
            assert!(!readings.is_empty(), "no marker reading at {hz} Hz");
            assert!(
                readings.iter().any(|r| r.kind == want),
                "hz {hz} got {:?}",
                readings.iter().map(|r| r.kind).collect::<Vec<_>>()
            );
            let r = readings.iter().find(|r| r.kind == want).unwrap();
            assert!((r.tone_hz - hz as f32).abs() < 1.0);
            assert!(r.depth > 0.05);
        }
    }

    #[test]
    fn silence_emits_nothing() {
        let iq = vec![(0.0f32, 0.0f32); 40_000];
        assert!(decode_marker(&iq, 25_000.0).is_empty());
    }
}
