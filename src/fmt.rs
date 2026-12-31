//! FMT / frequency-calibration tone analyzer.
//!
//! Measures the precise frequency and coherence of a steady audio tone near
//! an expected frequency (default 1000 Hz) using a complex mixer and
//! block-averaged phase increments.  This is the analog counterpart to
//! fldigi's FMT/WWV frequency-monitoring tools: it reports measured frequency,
//! offset from the expected tone and parts-per-million error.

use crate::afsk::Biquad;

#[derive(Clone, Debug)]
pub struct FmtConfig {
    /// Nominal expected audio frequency of the reference tone (Hz).
    pub expected_hz: f64,
    /// Measurement averaging block duration (seconds).
    pub window_s: f64,
    /// Minimum phase coherence (0..1) required to report a measurement.
    pub min_coherence: f64,
    /// Maximum absolute offset (Hz) accepted as the expected tone.
    pub max_offset_hz: f64,
}

impl Default for FmtConfig {
    fn default() -> Self {
        Self {
            expected_hz: 1000.0,
            window_s: 2.0,
            min_coherence: 0.5,
            max_offset_hz: 50.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FmtMeasurement {
    pub time_s: f64,
    pub expected_hz: f64,
    pub measured_hz: f64,
    pub offset_hz: f64,
    pub ppm: f64,
    pub coherence: f64,
}

pub struct FmtDecoder {
    sample_rate: f64,
    config: FmtConfig,
    rot: (f64, f64),
    osc: (f64, f64),
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    prev: Option<(f64, f64)>,
    corr: (f64, f64),
    power: f64,
    block_len: usize,
    block_count: usize,
    total_samples: u64,
}

impl FmtDecoder {
    pub fn new(sample_rate: f64, config: &FmtConfig) -> Self {
        let sample_rate = sample_rate.max(1_000.0);
        let expected = config.expected_hz.clamp(20.0, sample_rate * 0.45);
        let omega = -2.0 * std::f64::consts::PI * expected / sample_rate;
        let (omega_s, omega_c) = omega.sin_cos();
        let cutoff = (config.max_offset_hz.max(5.0) * 1.3).clamp(5.0, sample_rate * 0.2);
        let window_s = config.window_s.clamp(0.1, 30.0);
        Self {
            sample_rate,
            config: FmtConfig {
                expected_hz: expected,
                window_s,
                min_coherence: config.min_coherence.clamp(0.0, 1.0),
                max_offset_hz: config.max_offset_hz.max(0.0),
            },
            rot: (omega_c, omega_s),
            osc: (1.0, 0.0),
            lp_i: [
                Biquad::lowpass(sample_rate, cutoff, 0.707),
                Biquad::lowpass(sample_rate, cutoff, 0.707),
            ],
            lp_q: [
                Biquad::lowpass(sample_rate, cutoff, 0.707),
                Biquad::lowpass(sample_rate, cutoff, 0.707),
            ],
            prev: None,
            corr: (0.0, 0.0),
            power: 0.0,
            block_len: (window_s * sample_rate).round().max(16.0) as usize,
            block_count: 0,
            total_samples: 0,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<FmtMeasurement> {
        let mut out = Vec::new();
        for &sample in samples {
            let x = sample as f64;
            let (c, s) = self.osc;
            let mut zi = x * c;
            let mut zq = x * s;
            for stage in &mut self.lp_i {
                zi = stage.process(zi as f32) as f64;
            }
            for stage in &mut self.lp_q {
                zq = stage.process(zq as f32) as f64;
            }
            let z = (zi, zq);
            self.power += z.0 * z.0 + z.1 * z.1;
            if let Some((pr, pi)) = self.prev {
                self.corr.0 += z.0 * pr + z.1 * pi;
                self.corr.1 += z.1 * pr - z.0 * pi;
            }
            self.prev = Some(z);
            let nc = c * self.rot.0 - s * self.rot.1;
            let ns = c * self.rot.1 + s * self.rot.0;
            self.osc = (nc, ns);
            if self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1 > 4.0 {
                let norm = (self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1).sqrt();
                self.osc.0 /= norm;
                self.osc.1 /= norm;
            }
            self.total_samples += 1;
            self.block_count += 1;
            if self.block_count >= self.block_len {
                self.finish_block(&mut out, self.block_len);
            }
        }
        out
    }

    /// Report the final partial averaging window at end of stream.
    pub fn flush(&mut self) -> Vec<FmtMeasurement> {
        let mut out = Vec::new();
        let minimum = (self.block_len / 4).max(16);
        if self.block_count >= minimum {
            self.finish_block(&mut out, minimum);
        }
        self.corr = (0.0, 0.0);
        self.power = 0.0;
        self.block_count = 0;
        out
    }

    fn finish_block(&mut self, out: &mut Vec<FmtMeasurement>, _minimum: usize) {
        let two_pi = 2.0 * std::f64::consts::PI;
        // Coherence: |sum z[n] conj(z[n-1])| / sum |z[n]|^2.
        let normalized = if self.power > 1e-18 {
            (self.corr.0 * self.corr.0 + self.corr.1 * self.corr.1).sqrt() / self.power
        } else {
            0.0
        };
        let mut offset = self.corr.1.atan2(self.corr.0) * self.sample_rate / two_pi;
        // Phase is wrapped to (-0.5, 0.5] cycles/sample; with typical
        // sample rates this is far wider than the expected offset.
        if normalized >= self.config.min_coherence && offset.abs() <= self.config.max_offset_hz {
            if offset.abs() > self.sample_rate / 2.0 {
                offset = 0.0;
            }
            let measured = self.config.expected_hz + offset;
            let ppm = offset / self.config.expected_hz * 1e6;
            let time_s =
                (self.total_samples.saturating_sub(self.block_count as u64)) as f64
                    / self.sample_rate;
            out.push(FmtMeasurement {
                time_s,
                expected_hz: self.config.expected_hz,
                measured_hz: measured,
                offset_hz: offset,
                ppm,
                coherence: normalized,
            });
        }
        self.corr = (0.0, 0.0);
        self.power = 0.0;
        self.block_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_tone_frequency_offset() {
        let fs = 48_000.0;
        let expected = 1000.0;
        let actual = 1000.37;
        let mut audio = Vec::new();
        for i in 0..(fs as usize * 4) {
            let phase = 2.0 * std::f64::consts::PI * actual * i as f64 / fs;
            audio.push((phase.sin() * 0.5) as f32);
        }
        let config = FmtConfig {
            expected_hz: expected,
            ..FmtConfig::default()
        };
        let mut decoder = FmtDecoder::new(fs, &config);
        let mut results = Vec::new();
        for block in audio.chunks(1024) {
            results.extend(decoder.push(block));
        }
        assert!(!results.is_empty());
        for m in &results {
            assert!((m.measured_hz - actual).abs() < 0.01, "{m:?}");
            assert!((m.offset_hz - 0.37).abs() < 0.01, "{m:?}");
            assert!((m.ppm - 370.0).abs() < 10.0, "{m:?}");
            assert!(m.coherence > 0.9, "{m:?}");
        }
    }

    #[test]
    fn flush_reports_final_partial_window() {
        let fs = 48_000.0;
        let actual = 1000.25;
        let mut audio = Vec::new();
        for i in 0..(fs as usize * 3 / 2) {
            let phase = 2.0 * std::f64::consts::PI * actual * i as f64 / fs;
            audio.push((phase.sin() * 0.5) as f32);
        }
        let mut decoder = FmtDecoder::new(fs, &FmtConfig::default());
        assert!(decoder.push(&audio).is_empty(), "2 s window should not complete");
        let out = decoder.flush();
        assert_eq!(out.len(), 1, "{out:?}");
        assert!((out[0].measured_hz - actual).abs() < 0.05, "{out:?}");
    }
}
