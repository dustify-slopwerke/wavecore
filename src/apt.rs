//! NOAA APT (Automatic Picture Transmission) satellite image decoder.
//!
//! APT is an analog image mode used by NOAA polar satellites on ~137 MHz:
//! a 2400 Hz subcarrier is amplitude-modulated by a 2 line/s video signal
//! containing a 1040 Hz sync burst (sync A), 47-pixel space, a 909-pixel
//! image (channel A), 45-pixel telemetry, an 832 Hz sync burst (sync B),
//! space, channel B and telemetry — 2080 pixels per line at 4160 pixels/s.
//! This decoder recovers the subcarrier envelope with a carrier PLL, samples
//! at the pixel rate, detects sync A by normalised correlation with the
//! standard 32-pixel template and assembles grayscale strips.

use crate::afsk::Biquad;

pub const APT_WIDTH: usize = 2080;
pub const PIXEL_RATE: f64 = 4160.0;
pub const CARRIER_HZ: f64 = 2400.0;
const CH_A_OFFSET: usize = 39 + 47;
const CH_A_WIDTH: usize = 909;
const CH_B_OFFSET: usize = 39 + 47 + 909 + 45 + 39 + 47;
const CH_B_WIDTH: usize = 909;

/// Standard sync-A correlation template (1040 Hz burst over 32 pixels).
const SYNC_TEMPLATE: [f32; 32] = [
    18.0, -14.0, -14.0, 18.0, 18.0, -14.0, -14.0, 18.0, 18.0, -14.0, -14.0, 18.0, 18.0, -14.0,
    -14.0, 18.0, 18.0, -14.0, -14.0, 18.0, 18.0, -14.0, -14.0, 18.0, 18.0, -14.0, -14.0, 18.0,
    18.0, -14.0, -14.0, 18.0,
];

#[derive(Clone, Debug)]
pub struct AptConfig {
    /// Lines collected before emitting an image strip (default 64 = 32 s).
    pub lines_per_image: usize,
}

impl Default for AptConfig {
    fn default() -> Self {
        Self {
            lines_per_image: 64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AptImage {
    /// Seconds from stream start to the first line of the strip.
    pub time_s: f64,
    pub width: usize,
    pub height: usize,
    /// Grayscale, row-major (0 = black, 255 = white).
    pub gray: Vec<u8>,
}

pub struct AptDecoder {
    sample_rate: f64,
    config: AptConfig,
    phase: f64,
    osc_freq: f64,
    alpha: f64,
    beta: f64,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    pixel_phase: f64,
    pixel_accum: f32,
    pixel_count: u32,
    total_pixels: u64,
    // Sync detection and row assembly.
    ring: [f32; 32],
    ring_pos: usize,
    ring_filled: usize,
    template_mean: f32,
    template_norm: f32,
    stream: Vec<f32>,
    stream_base: u64,
    last_sync: Option<u64>,
    rows: Vec<Vec<f32>>,
    image_start_pixel: Option<u64>,
}

impl AptDecoder {
    pub fn new(sample_rate: f64, config: &AptConfig) -> Self {
        let sample_rate = sample_rate.max(16_000.0);
        let lp = || {
            [
                Biquad::lowpass(sample_rate, 3_000.0, 0.707),
                Biquad::lowpass(sample_rate, 3_000.0, 0.707),
            ]
        };
        let alpha = 50.0 / sample_rate;
        let beta = alpha * alpha / 2.0;
        let mean = SYNC_TEMPLATE.iter().sum::<f32>() / SYNC_TEMPLATE.len() as f32;
        let norm: f32 = SYNC_TEMPLATE
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f32>()
            .sqrt();
        Self {
            sample_rate,
            config: AptConfig {
                lines_per_image: config.lines_per_image.max(1),
            },
            phase: 0.0,
            osc_freq: CARRIER_HZ / sample_rate,
            alpha,
            beta,
            lp_i: lp(),
            lp_q: lp(),
            pixel_phase: 0.0,
            pixel_accum: 0.0,
            pixel_count: 0,
            total_pixels: 0,
            ring: [0.0; 32],
            ring_pos: 0,
            ring_filled: 0,
            template_mean: mean,
            template_norm: norm,
            stream: Vec::new(),
            stream_base: 0,
            last_sync: None,
            rows: Vec::new(),
            image_start_pixel: None,
        }
    }

    fn push_pixel(&mut self, value: f32, out: &mut Vec<AptImage>) {
        self.total_pixels += 1;
        self.stream.push(value);
        self.ring[self.ring_pos] = value;
        self.ring_pos = (self.ring_pos + 1) % 32;
        if self.ring_filled < 32 {
            self.ring_filled += 1;
        }
        if self.ring_filled < 32 {
            return;
        }
        // Zero-mean normalised correlation of the last 32 pixels with the
        // sync-A template (evaluated oldest -> newest).
        let mut sum = 0.0f32;
        let mut win = [0.0f32; 32];
        for i in 0..32 {
            let v = self.ring[(self.ring_pos + i) % 32];
            win[i] = v;
            sum += v;
        }
        let mean = sum / 32.0;
        let mut dot = 0.0f32;
        let mut energy = 0.0f32;
        for i in 0..32 {
            let d = win[i] - mean;
            dot += d * (SYNC_TEMPLATE[i] - self.template_mean);
            energy += d * d;
        }
        let score = dot / (self.template_norm * energy.sqrt() + 1e-9);
        if score < 0.62 {
            return;
        }
        // Sync detected; window begins at this absolute pixel index.
        let start = self.total_pixels.saturating_sub(32);
        if let Some(previous) = self.last_sync {
            let gap = start.saturating_sub(previous);
            if gap < 1500 {
                return;
            }
            let row_len = gap as usize;
            if row_len > 2300 {
                // Missed at least one line: re-anchor to this sync and drop
                // the stale buffered pixels.
                self.commit_sync(start);
                return;
            }
            if !(1900..=2300).contains(&row_len) {
                // Implausibly short gap: a spurious correlation inside a
                // line; ignore it without moving the anchor or discarding
                // buffered pixels.
                return;
            }
            if previous >= self.stream_base && start >= self.stream_base {
                let a = (previous - self.stream_base) as usize;
                let b = (start - self.stream_base) as usize;
                let available = b.min(self.stream.len());
                let mut row: Vec<f32> = self.stream[a..available].to_vec();
                row.resize(APT_WIDTH, mean);
                if row.len() > APT_WIDTH {
                    row.truncate(APT_WIDTH);
                }
                if self.image_start_pixel.is_none() {
                    self.image_start_pixel = Some(previous);
                }
                self.rows.push(row);
                if self.rows.len() >= self.config.lines_per_image {
                    out.push(self.finish_image());
                }
            }
        }
        self.commit_sync(start);
    }

    fn commit_sync(&mut self, start: u64) {
        self.last_sync = Some(start);
        if start >= self.stream_base {
            let drain = (start - self.stream_base) as usize;
            let drain = drain.min(self.stream.len());
            self.stream.drain(..drain);
            self.stream_base = start;
        }
    }

    fn finish_image(&mut self) -> AptImage {
        let height = self.rows.len();
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for row in &self.rows {
            for &v in row.iter().skip(CH_A_OFFSET).take(CH_A_WIDTH) {
                min = min.min(v);
                max = max.max(v);
            }
            for &v in row.iter().skip(CH_B_OFFSET).take(CH_B_WIDTH) {
                min = min.min(v);
                max = max.max(v);
            }
        }
        if !min.is_finite() || !max.is_finite() || max - min < 1e-6 {
            min = 0.0;
            max = 1.0;
        }
        let scale = 255.0 / (max - min);
        let mut gray = vec![0u8; APT_WIDTH * height];
        for (r, row) in self.rows.iter().enumerate() {
            for c in 0..APT_WIDTH {
                let v = row.get(c).copied().unwrap_or(min);
                gray[r * APT_WIDTH + c] = ((v - min) * scale).round().clamp(0.0, 255.0) as u8;
            }
        }
        let time_s = self
            .image_start_pixel
            .take()
            .map(|p| p as f64 / PIXEL_RATE)
            .unwrap_or(0.0);
        self.rows.clear();
        AptImage {
            time_s,
            width: APT_WIDTH,
            height,
            gray,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<AptImage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        for &sample in samples {
            let c = self.phase.cos() as f32;
            let s = self.phase.sin() as f32;
            let mut re = sample * c;
            let mut im = -sample * s;
            for stage in &mut self.lp_i {
                re = stage.process(re);
            }
            for stage in &mut self.lp_q {
                im = stage.process(im);
            }
            let error = (im as f64).atan2(re as f64);
            if error.is_finite() {
                self.osc_freq += self.beta * error;
                let min_f = (CARRIER_HZ - 20.0) / fs;
                let max_f = (CARRIER_HZ + 20.0) / fs;
                self.osc_freq = self.osc_freq.clamp(min_f, max_f);
                self.phase += 2.0 * std::f64::consts::PI * (self.alpha * error + self.osc_freq);
                if self.phase > std::f64::consts::PI {
                    self.phase -= 2.0 * std::f64::consts::PI;
                } else if self.phase < -std::f64::consts::PI {
                    self.phase += 2.0 * std::f64::consts::PI;
                }
            }
            self.pixel_phase += PIXEL_RATE / fs;
            self.pixel_accum += re;
            self.pixel_count += 1;
            if self.pixel_phase >= 1.0 {
                self.pixel_phase -= 1.0;
                let value = self.pixel_accum / self.pixel_count.max(1) as f32;
                self.pixel_accum = 0.0;
                self.pixel_count = 0;
                self.push_pixel(value, &mut out);
            }
        }
        out
    }

    pub fn flush(&mut self) -> Vec<AptImage> {
        if self.rows.is_empty() {
            return Vec::new();
        }
        vec![self.finish_image()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthesize_apt(lines: &[Vec<f32>], sample_rate: f64) -> Vec<f32> {
        let mut pixels = Vec::new();
        for line in lines {
            let row = line;
            // sync A (39 pixels): template over the first 32, then flat
            for i in 0..39 {
                if i < 32 {
                    pixels.push(0.5 + 0.02 * SYNC_TEMPLATE[i]);
                } else {
                    pixels.push(0.5);
                }
            }
            // space 47
            pixels.extend(std::iter::repeat_n(0.5f32, 47));
            // channel A 909
            pixels.extend_from_slice(&vec![row[0]; 909]);
            // telemetry 45, sync B 39, space 47
            pixels.extend(std::iter::repeat_n(0.5f32, 45 + 39 + 47));
            // channel B 909
            pixels.extend(std::iter::repeat_n(row[1], 909));
            // telemetry 45
            pixels.extend(std::iter::repeat_n(0.5f32, 45));
        }
        assert_eq!(pixels.len() % APT_WIDTH, 0);
        let mut audio = Vec::new();
        let mut n = 0usize;
        let mut phase = 0.0f64;
        for (pi, &amp) in pixels.iter().enumerate() {
            let end = (((pi + 1) as f64 * sample_rate / PIXEL_RATE).ceil() as usize).max(n + 1);
            for _ in n..end {
                phase += 2.0 * std::f64::consts::PI * CARRIER_HZ / sample_rate;
                audio.push(((amp as f64) * phase.sin()) as f32);
            }
            n = end;
        }
        audio
    }

    #[test]
    fn sync_template_is_a_coherent_8_cycle_1040hz_burst() {
        // 4160 px/s / 1040 Hz = 4 px/cycle; the 32-px template must repeat
        // every four samples and have zero mean (16 highs, 16 lows).
        for i in 0..32 {
            assert_eq!(
                SYNC_TEMPLATE[i],
                SYNC_TEMPLATE[(i + 4) % 32],
                "template breaks periodicity at {i}"
            );
        }
        let mean: f32 = SYNC_TEMPLATE.iter().sum::<f32>() / 32.0;
        let centered: Vec<f32> = SYNC_TEMPLATE.iter().map(|v| v - mean).collect();
        let pos = centered.iter().filter(|&&v| v > 0.0).count();
        assert_eq!(pos, 16, "expected 16 high / 16 low samples");
        let max = centered.iter().cloned().fold(f32::MIN, f32::max);
        let min = centered.iter().cloned().fold(f32::MAX, f32::min);
        assert!((max + min).abs() < 1e-5, "asymmetric levels {min}..{max}");
    }

    #[test]
    fn ignores_short_false_sync_without_reanchoring() {
        let fs = 48_000.0;
        let mut decoder = AptDecoder::new(fs, &AptConfig { lines_per_image: 1 });
        let mut out = Vec::new();
        let sync = |out_px: &mut Vec<f32>| {
            for &t in &SYNC_TEMPLATE {
                out_px.push(0.5 + 0.02 * t);
            }
        };
        let mut pixels = Vec::new();
        // First real sync at pixel 0.
        sync(&mut pixels);
        pixels.resize(32 + 1568, 0.5);
        // False sync completing at pixel 1600 (gap 1568 < 1900).
        sync(&mut pixels);
        pixels.resize(1600 + 480, 0.5);
        // Next real sync starts at pixel 2080.
        let real_sync_start = pixels.len();
        assert_eq!(real_sync_start, 2080);
        sync(&mut pixels);
        for &v in &pixels {
            decoder.push_pixel(v, &mut out);
        }
        assert_eq!(out.len(), 1, "real line should still be emitted");
        assert_eq!(out[0].time_s, 0.0);
    }

    #[test]
    fn decodes_synthetic_apt_lines() {
        let fs = 48_000.0;
        let line0 = vec![0.75f32, 0.4f32]; // channel A bright, channel B mid
        let line1 = vec![0.25f32, 0.8f32]; // channel A dark, channel B bright
        let audio = synthesize_apt(&[line0.clone(), line1, line0], fs);
        let mut decoder = AptDecoder::new(fs, &AptConfig { lines_per_image: 2 });
        let mut images = Vec::new();
        for block in audio.chunks(1024) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert!(!images.is_empty(), "expected an image strip");
        let image = &images[0];
        assert_eq!(image.width, APT_WIDTH);
        assert!(image.height >= 2, "height {}", image.height);
        let mean = |row: usize, offset: usize, width: usize| -> f64 {
            (0..width)
                .map(|c| image.gray[row * APT_WIDTH + offset + c] as f64)
                .sum::<f64>()
                / width as f64
        };
        let a0 = mean(0, CH_A_OFFSET, CH_A_WIDTH);
        let a1 = mean(1, CH_A_OFFSET, CH_A_WIDTH);
        assert!(a0 > a1 + 20.0, "channel A rows {a0} vs {a1}");
        let b0 = mean(0, CH_B_OFFSET, CH_B_WIDTH);
        let b1 = mean(1, CH_B_OFFSET, CH_B_WIDTH);
        assert!(b1 > b0 + 20.0, "channel B rows {b0} vs {b1}");
    }
}
