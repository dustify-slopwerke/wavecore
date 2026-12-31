//! HF weather facsimile (WEFAX / radiofax) decoder.
//!
//! WEFAX transmits grayscale charts over SSB using frequency modulation of an
//! audio subcarrier: black = 1500 Hz, white = 2300 Hz, centre = 1900 Hz
//! (standard shift 800 Hz; DWD uses 850 Hz). A standard 120 LPM IOC-576 chart
//! has 0.5 s lines and about 1809 pixels per line (~3618 px/s).
//!
//! Broadcasts begin with a 300 Hz start tone, followed by phasing lines that
//! are black with a ~5%-wide white pulse centred on each line boundary, then
//! the image (often after a black end-phasing line), and finish with a 450 Hz
//! stop tone. This decoder FM-demodulates the subcarrier with a complex
//! mixer/low-pass/phase-difference discriminator, detects the phasing pulses
//! to lock line timing and the end of phasing, and emits grayscale strips.
//! If no phasing is found (e.g. tuned mid-image), it falls back to a
//! free-running line grid so the image still builds, wrapped horizontally.

use crate::afsk::Biquad;

pub const WEFAX_DEFAULT_WIDTH: usize = 1809;

#[derive(Clone, Debug)]
pub struct WeFaxConfig {
    /// Line rate in lines per minute (standard 120).
    pub line_rate_lpm: f64,
    /// Pixels per line (IOC 576 gives ~1809).
    pub width: usize,
    /// Subcarrier centre frequency (Hz), default 1900.
    pub center_hz: f64,
    /// Frequency shift between black and white (Hz), default 800.
    pub shift_hz: f64,
    /// Number of decoded lines per emitted image strip.
    pub lines_per_image: usize,
    /// Consecutive valid phasing pulses required before locking.
    pub phasing_pulses: usize,
    /// Seconds to wait for phasing before emitting free-running fallback rows.
    pub fallback_delay_s: f64,
    /// Suppress demodulator output below this filtered magnitude.
    pub min_magnitude: f32,
}

impl Default for WeFaxConfig {
    fn default() -> Self {
        Self {
            line_rate_lpm: 120.0,
            width: WEFAX_DEFAULT_WIDTH,
            center_hz: 1900.0,
            shift_hz: 800.0,
            lines_per_image: 64,
            phasing_pulses: 4,
            fallback_delay_s: 3.0,
            min_magnitude: 0.002,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WeFaxImage {
    /// Seconds from stream start to the first line of the strip.
    pub time_s: f64,
    pub width: usize,
    pub height: usize,
    /// Grayscale pixels, row-major (0 = black, 255 = white).
    pub gray: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SyncState {
    Search,
    Phasing { next_boundary: f64 },
    Image { start_sample: u64 },
}

pub struct WeFaxDecoder {
    sample_rate: f64,
    config: WeFaxConfig,
    line_samples: f64,
    pixel_rate: f64,
    // Complex downconverter and low-pass filter.
    nco_c: f64,
    nco_s: f64,
    nco_step_c: f64,
    nco_step_s: f64,
    nco_count: u32,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    prev_re: f32,
    prev_im: f32,
    have_prev: bool,
    // Pixel clock and row assembly.
    pixel_phase: f64,
    pixel_accum: f32,
    pixel_count: u32,
    total_samples: u64,
    row: Vec<f32>,
    row_start_sample: u64,
    rows: Vec<Vec<f32>>,
    strip_start_sample: Option<u64>,
    // Phasing detector (raw demodulated sample stream).
    state: SyncState,
    was_high: bool,
    rise_sample: Option<f64>,
    last_pulse_center: Option<f64>,
    phasing_count: usize,
}

impl WeFaxDecoder {
    pub fn new(sample_rate: f64, config: &WeFaxConfig) -> Self {
        let sample_rate = sample_rate.max(4000.0);
        let config = WeFaxConfig {
            line_rate_lpm: config.line_rate_lpm.clamp(30.0, 360.0),
            width: config.width.clamp(200, 4096),
            center_hz: config.center_hz.clamp(300.0, sample_rate * 0.45),
            shift_hz: config.shift_hz.clamp(200.0, 2000.0),
            lines_per_image: config.lines_per_image.max(1),
            phasing_pulses: config.phasing_pulses.clamp(2, 20),
            fallback_delay_s: config.fallback_delay_s.clamp(0.0, 60.0),
            min_magnitude: config.min_magnitude.max(0.0),
        };
        let line_samples = sample_rate * 60.0 / config.line_rate_lpm;
        let pixel_rate = config.width as f64 * config.line_rate_lpm / 60.0;
        let cutoff = (config.shift_hz * 1.25).clamp(300.0, sample_rate * 0.3);
        let lp = || {
            [
                Biquad::lowpass(sample_rate, cutoff, 0.707),
                Biquad::lowpass(sample_rate, cutoff, 0.707),
            ]
        };
        let w = 2.0 * std::f64::consts::PI * config.center_hz / sample_rate;
        let width = config.width;
        Self {
            sample_rate,
            config,
            line_samples,
            pixel_rate,
            nco_c: 1.0,
            nco_s: 0.0,
            nco_step_c: w.cos(),
            nco_step_s: w.sin(),
            nco_count: 0,
            lp_i: lp(),
            lp_q: lp(),
            prev_re: 0.0,
            prev_im: 0.0,
            have_prev: false,
            pixel_phase: 0.0,
            pixel_accum: 0.0,
            pixel_count: 0,
            total_samples: 0,
            row: Vec::with_capacity(width),
            row_start_sample: 0,
            rows: Vec::new(),
            strip_start_sample: None,
            state: SyncState::Search,
            was_high: false,
            rise_sample: None,
            last_pulse_center: None,
            phasing_count: 0,
        }
    }

    fn handle_pulse(&mut self, width: f64, center: f64) {
        let line = self.line_samples;
        if width < 0.03 * line || width > 0.09 * line {
            if self.state == SyncState::Search {
                self.phasing_count = 0;
                self.last_pulse_center = None;
            }
            return;
        }
        match self.state {
            SyncState::Search => {
                let consecutive = match self.last_pulse_center {
                    Some(prev) => (center - prev - line).abs() <= 0.15 * line,
                    None => false,
                };
                if consecutive {
                    self.phasing_count += 1;
                } else {
                    self.phasing_count = 1;
                }
                self.last_pulse_center = Some(center);
                if self.phasing_count >= self.config.phasing_pulses {
                    // Phasing locked: discard any free-running fallback rows
                    // and wait for the last phasing pulse to pass.
                    self.rows.clear();
                    self.row.clear();
                    self.strip_start_sample = None;
                    self.state = SyncState::Phasing {
                        next_boundary: center + line,
                    };
                }
            }
            SyncState::Phasing { next_boundary } => {
                if (center - next_boundary).abs() <= 0.12 * line {
                    self.state = SyncState::Phasing {
                        next_boundary: center + line,
                    };
                }
            }
            SyncState::Image { .. } => {}
        }
    }

    fn finish_image(&mut self) -> WeFaxImage {
        let height = self.rows.len();
        let width = self.config.width;
        let mut gray = vec![0u8; width * height];
        for (r, row) in self.rows.iter().enumerate() {
            for c in 0..width {
                let v = row.get(c).copied().unwrap_or(0.0);
                gray[r * width + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        let time_s = self.strip_start_sample.take().unwrap_or(0) as f64 / self.sample_rate;
        self.rows.clear();
        WeFaxImage {
            time_s,
            width,
            height,
            gray,
        }
    }

    fn push_row(&mut self, out: &mut Vec<WeFaxImage>) {
        if matches!(self.state, SyncState::Search) {
            let elapsed_s = self.total_samples as f64 / self.sample_rate;
            let fallback_delay = self
                .config
                .fallback_delay_s
                .max(5.0 * self.line_samples / self.sample_rate);
            if elapsed_s < fallback_delay {
                // Still waiting for phasing: do not accumulate rows yet, so
                // the first free-running fallback strip has exactly
                // `lines_per_image` rows.
                return;
            }
        }
        if self.rows.is_empty() {
            self.strip_start_sample = Some(self.row_start_sample);
        }
        let row = std::mem::replace(&mut self.row, Vec::with_capacity(self.config.width));
        self.rows.push(row);
        if self.rows.len() >= self.config.lines_per_image {
            out.push(self.finish_image());
        }
    }

    /// Process one FM-demodulated pixel/sample value, updating phasing state,
    /// phasing detection and image rows.
    fn on_sample(&mut self, value: f32, sample_idx: u64, out: &mut Vec<WeFaxImage>) {
        let line = self.line_samples;
        // Hysteresis classification for the phasing pulse detector.
        const HIGH_TH: f32 = 170.0;
        const LOW_TH: f32 = 80.0;
        let high = if value > HIGH_TH {
            true
        } else if value < LOW_TH {
            false
        } else {
            self.was_high
        };
        if high && !self.was_high {
            self.rise_sample = Some(sample_idx as f64);
        } else if !high && self.was_high {
            if let Some(rise) = self.rise_sample.take() {
                let fall = sample_idx as f64;
                let width = fall - rise;
                self.handle_pulse(width, rise + width * 0.5);
            }
        }
        self.was_high = high;

        // In phasing-lock mode, a missing pulse at the expected boundary
        // signals the end of phasing: start the image after one skipped line.
        if let SyncState::Phasing { next_boundary } = self.state {
            // Allow the full 0.12-line center tolerance plus half of the
            // widest accepted pulse (0.09 line) before declaring phasing over.
            if sample_idx as f64 > next_boundary + 0.20 * line {
                let start = (next_boundary + line).round().max(0.0) as u64;
                self.rows.clear();
                self.row.clear();
                self.strip_start_sample = None;
                self.state = SyncState::Image {
                    start_sample: start,
                };
                self.phasing_count = 0;
                self.last_pulse_center = None;
            } else {
                return;
            }
        }

        if let SyncState::Image { start_sample } = self.state {
            if sample_idx < start_sample {
                return;
            }
            if sample_idx == start_sample {
                self.pixel_phase = 0.0;
                self.pixel_accum = 0.0;
                self.pixel_count = 0;
                self.row.clear();
                self.row_start_sample = start_sample;
            }
        }
        if matches!(self.state, SyncState::Phasing { .. }) {
            return;
        }

        // Pixel-clock resampling/averaging.  When the pixel rate exceeds the
        // input sample rate (large width / fast line rate), emit multiple
        // pixels per sample instead of letting the phase grow unbounded.
        self.pixel_phase += self.pixel_rate / self.sample_rate;
        self.pixel_accum += value;
        self.pixel_count += 1;
        while self.pixel_phase >= 1.0 {
            self.pixel_phase -= 1.0;
            let pixel = if self.pixel_count > 0 {
                self.pixel_accum / self.pixel_count as f32
            } else {
                value
            };
            self.pixel_accum = 0.0;
            self.pixel_count = 0;
            if self.row.is_empty() {
                self.row_start_sample = sample_idx;
            }
            self.row.push(pixel);
            if self.row.len() >= self.config.width {
                self.push_row(out);
            }
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<WeFaxImage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let two_pi = 2.0 * std::f64::consts::PI;
        for &sample in samples {
            let idx = self.total_samples;
            self.total_samples += 1;
            // Downconvert to complex baseband around the subcarrier centre.
            let xr = sample * self.nco_c as f32;
            let xi = -sample * self.nco_s as f32;
            let nc = self.nco_c * self.nco_step_c - self.nco_s * self.nco_step_s;
            let ns = self.nco_s * self.nco_step_c + self.nco_c * self.nco_step_s;
            self.nco_c = nc;
            self.nco_s = ns;
            self.nco_count += 1;
            if self.nco_count >= 4096 {
                self.nco_count = 0;
                let norm = (self.nco_c * self.nco_c + self.nco_s * self.nco_s).sqrt();
                if norm > 1e-12 {
                    self.nco_c /= norm;
                    self.nco_s /= norm;
                }
            }
            let mut re = xr;
            let mut im = xi;
            for stage in &mut self.lp_i {
                re = stage.process(re);
            }
            for stage in &mut self.lp_q {
                im = stage.process(im);
            }
            let mag = (re * re + im * im).sqrt();
            let value = if self.have_prev && mag >= self.config.min_magnitude {
                let cross_re = self.prev_re * re + self.prev_im * im;
                let cross_im = self.prev_re * im - self.prev_im * re;
                let arg = (cross_im as f64).atan2(cross_re as f64);
                let freq_off = arg * fs / two_pi;
                let v = (freq_off / self.config.shift_hz + 0.5) * 255.0;
                v.clamp(0.0, 255.0) as f32
            } else {
                128.0
            };
            self.prev_re = re;
            self.prev_im = im;
            self.have_prev = true;
            self.on_sample(value, idx, &mut out);
        }
        out
    }

    pub fn flush(&mut self) -> Vec<WeFaxImage> {
        if self.rows.is_empty() {
            Vec::new()
        } else {
            vec![self.finish_image()]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(config: &WeFaxConfig, fs: f64, phasing_lines: usize, row_values: &[f32]) -> Vec<f32> {
        let line_samples = (fs * 60.0 / config.line_rate_lpm).round() as usize;
        let mut audio = Vec::new();
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let push_sample = |freq: f64, audio: &mut Vec<f32>, phase: &mut f64| {
            *phase += two_pi * freq / fs;
            if *phase > two_pi {
                *phase -= two_pi;
            }
            audio.push((phase.sin() * 0.3) as f32);
        };
        // Start tone: 300 Hz for 0.5 s.
        for _ in 0..(fs * 0.5) as usize {
            push_sample(300.0, &mut audio, &mut phase);
        }
        // Phasing lines: white pulse (5% of line) around each line boundary.
        for _ in 0..phasing_lines {
            for j in 0..line_samples {
                let pos = j as f64 / line_samples as f64;
                let white = pos < 0.025 || pos >= 0.975;
                let freq = config.center_hz + if white { 0.5 } else { -0.5 } * config.shift_hz;
                push_sample(freq, &mut audio, &mut phase);
            }
        }
        // Image rows (constant brightness per row).
        for &bright in row_values {
            let freq = config.center_hz + (bright as f64 - 0.5) * config.shift_hz;
            for _ in 0..line_samples {
                push_sample(freq, &mut audio, &mut phase);
            }
        }
        // Stop tone: 450 Hz for 0.5 s.
        for _ in 0..(fs * 0.5) as usize {
            push_sample(450.0, &mut audio, &mut phase);
        }
        audio
    }

    #[test]
    fn pixel_clock_runs_faster_than_sample_rate() {
        let fs = 8_000.0;
        let config = WeFaxConfig {
            width: 4096,
            line_rate_lpm: 120.0,
            lines_per_image: 1,
            ..WeFaxConfig::default()
        };
        let mut decoder = WeFaxDecoder::new(fs, &config);
        decoder.state = SyncState::Image { start_sample: 0 };
        let mut out = Vec::new();
        for idx in 0..4000u64 {
            decoder.on_sample(128.0, idx, &mut out);
        }
        assert_eq!(out.len(), 1, "expected one 4096-px row after 4000 samples");
        assert_eq!(out[0].width, 4096);
        assert_eq!(out[0].height, 1);
    }

    #[test]
    fn fallback_first_strip_has_configured_height() {
        let fs = 8_000.0;
        let config = WeFaxConfig {
            width: 320,
            line_rate_lpm: 120.0,
            lines_per_image: 4,
            fallback_delay_s: 0.0,
            ..WeFaxConfig::default()
        };
        let mut decoder = WeFaxDecoder::new(fs, &config);
        let mut images = Vec::new();
        // 5 s of unmodulated centre tone: fallback starts after 5 lines
        // (2.5 s); no phasing is present.
        let five_s = (fs * 5.0) as usize;
        let tone: Vec<f32> = (0..five_s)
            .map(|i| (2.0 * std::f64::consts::PI * 1900.0 * i as f64 / fs).sin() as f32 * 0.5)
            .collect();
        for chunk in tone.chunks(512) {
            images.extend(decoder.push(chunk));
        }
        let first = images.first().expect("fallback image");
        assert_eq!(first.height, 4, "first fallback strip height");
    }

    #[test]
    fn decodes_synthetic_wefax_image() {
        let config = WeFaxConfig {
            lines_per_image: 4,
            ..WeFaxConfig::default()
        };
        let fs = 8_000.0;
        // Row brightness values chosen to be distinct grayscale steps.
        let rows = [0.15f32, 0.30, 0.45, 0.60, 0.75, 0.90, 0.25, 0.50];
        let audio = synth(&config, fs, 8, &rows);
        let mut decoder = WeFaxDecoder::new(fs, &config);
        let mut images = Vec::new();
        for chunk in audio.chunks(512) {
            images.extend(decoder.push(chunk));
        }
        images.extend(decoder.flush());
        let all: Vec<&WeFaxImage> = images.iter().filter(|img| img.height > 0).collect();
        assert!(!all.is_empty(), "expected decoded image strips");
        let total_rows: usize = all.iter().map(|i| i.height).sum();
        assert!(
            total_rows >= 5,
            "only {total_rows} rows decoded: {images:?}"
        );
        let mut means = Vec::new();
        for img in &all {
            for r in 0..img.height {
                let mean: f64 = (0..img.width)
                    .map(|c| img.gray[r * img.width + c] as f64)
                    .sum::<f64>()
                    / img.width as f64;
                means.push(mean);
            }
        }
        // The decoder skips the first image line after phasing; the remaining
        // rows should match rows[1..] in order within a few gray levels.
        let expected: Vec<f64> = rows[1..].iter().map(|&v| v as f64 * 255.0).collect();
        assert!(
            means.len() >= expected.len(),
            "means {means:?} expected {expected:?}"
        );
        for (got, want) in means.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 25.0,
                "row brightness {got:.1} vs {want:.1} in {means:?}"
            );
        }
    }

    #[test]
    fn decodes_synthetic_wefax_ioc288_60lpm() {
        let config = WeFaxConfig {
            line_rate_lpm: 60.0,
            width: 904,
            lines_per_image: 3,
            ..WeFaxConfig::default()
        };
        let fs = 8_000.0;
        let rows = [0.2f32, 0.5, 0.8, 0.35, 0.65];
        let audio = synth(&config, fs, 6, &rows);
        let mut decoder = WeFaxDecoder::new(fs, &config);
        let mut images = Vec::new();
        for chunk in audio.chunks(512) {
            images.extend(decoder.push(chunk));
        }
        images.extend(decoder.flush());
        let heights: Vec<usize> = images.iter().map(|i| i.height).collect();
        assert!(heights.iter().sum::<usize>() >= 3, "images {heights:?}");
        let first = images
            .iter()
            .find(|img| img.height > 0)
            .expect("image strip");
        assert_eq!(first.width, 904);
        let mean: f64 = first
            .gray
            .iter()
            .take(first.width)
            .map(|&v| v as f64)
            .sum::<f64>()
            / first.width as f64;
        assert!((mean - 0.5 * 255.0).abs() < 30.0, "first row mean {mean}");
    }

    #[test]
    fn decodes_dwd_850hz_shift_variant() {
        let config = WeFaxConfig {
            line_rate_lpm: 120.0,
            width: 1809,
            shift_hz: 850.0,
            lines_per_image: 3,
            ..WeFaxConfig::default()
        };
        let fs = 8_000.0;
        let rows = [0.25f32, 0.55, 0.8, 0.4];
        let audio = synth(&config, fs, 5, &rows);
        let mut decoder = WeFaxDecoder::new(fs, &config);
        let mut images = Vec::new();
        for chunk in audio.chunks(512) {
            images.extend(decoder.push(chunk));
        }
        images.extend(decoder.flush());
        let heights: Vec<usize> = images.iter().map(|i| i.height).collect();
        assert!(heights.iter().sum::<usize>() >= 3, "images {heights:?}");
        let first = images
            .iter()
            .find(|img| img.height > 0)
            .expect("image strip");
        assert_eq!(first.width, 1809);
        let mean: f64 = first
            .gray
            .iter()
            .take(first.width)
            .map(|&v| v as f64)
            .sum::<f64>()
            / first.width as f64;
        assert!(
            (mean - rows[1] as f64 * 255.0).abs() < 30.0,
            "first row mean {mean}"
        );
    }

    #[test]
    fn decodes_synthetic_wefax_90_and_240_lpm() {
        let fs = 12_000.0;
        for (lpm, rows) in [
            (90.0f32, [0.2f32, 0.5, 0.8, 0.35, 0.65, 0.45]),
            (240.0f32, [0.3f32, 0.7, 0.5, 0.2, 0.8, 0.6]),
        ] {
            let config = WeFaxConfig {
                line_rate_lpm: lpm as f64,
                width: 1809,
                lines_per_image: 3,
                ..WeFaxConfig::default()
            };
            let audio = synth(&config, fs, 6, &rows);
            let mut decoder = WeFaxDecoder::new(fs, &config);
            let mut images = Vec::new();
            for chunk in audio.chunks(512) {
                images.extend(decoder.push(chunk));
            }
            images.extend(decoder.flush());
            let total_rows: usize = images.iter().map(|i| i.height).sum();
            assert!(total_rows >= 3, "lpm {lpm}: images {images:?}");
            let first = images
                .iter()
                .find(|img| img.height > 0)
                .expect("image strip");
            assert_eq!(first.width, 1809);
            let mean: f64 = first
                .gray
                .iter()
                .take(first.width)
                .map(|&v| v as f64)
                .sum::<f64>()
                / first.width as f64;
            assert!(
                (mean - rows[1] as f64 * 255.0).abs() < 35.0,
                "lpm {lpm}: first row mean {mean}"
            );
        }
    }
}
