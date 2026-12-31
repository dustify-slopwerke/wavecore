//! Feld-Hell (Hellschreiber) raster decoder.
//!
//! Feld-Hell is an on/off-keyed audio tone scanned as 14-pixel columns at
//! 17.5 columns per second (245 pixels/s).  Characters are 5 columns wide,
//! scanned bottom-to-top per column and left to right.  There is no
//! synchronisation or error correction; the receiver simply detects the tone
//! envelope, samples it at the pixel rate and stacks columns into a
//! 14-pixel-high grayscale strip that is emitted every `columns_per_image`
//! columns for saving/display.

use crate::afsk::Biquad;

#[derive(Clone, Debug)]
pub struct HellConfig {
    /// Audio tone carrying the on/off keying.
    pub tone_hz: f64,
    /// Column rate in Hz (Feld-Hell standard 17.5, Slow Hell 2.1875,
    /// Feld-Hell X5 87.5, X9 157.5).
    pub column_rate_hz: f64,
    /// Pixels per column (14 for Feld-Hell).
    pub column_len: usize,
    /// Columns collected before emitting an image strip.
    pub columns_per_image: usize,
    /// Optional FM-Hell bandwidth in Hz (FSKH245 122.5, FSKH105 55,
    /// HELL80 300).  `None` selects conventional amplitude-keyed Hell.
    pub fm_bandwidth_hz: Option<f64>,
}

impl Default for HellConfig {
    fn default() -> Self {
        Self {
            tone_hz: 1000.0,
            column_rate_hz: 17.5,
            column_len: 14,
            columns_per_image: 350,
            fm_bandwidth_hz: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HellImage {
    /// Seconds from stream start to the first column of this strip.
    pub time_s: f64,
    pub width: usize,
    pub height: usize,
    /// Grayscale pixels, row-major, 0 = black (tone off), 255 = white.
    pub gray: Vec<u8>,
}

pub struct HellDecoder {
    sample_rate: f64,
    config: HellConfig,
    osc: (f32, f32),
    rot: (f32, f32),
    osc_count: u32,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    fm_lp: Biquad,
    fm_last: (f32, f32),
    fm_have_last: bool,
    peak: f32,
    pixel_phase: f64,
    pixel_rate: f64,
    column: Vec<u8>,
    columns: Vec<Vec<u8>>,
    image_start_time: f64,
    total_samples: u64,
}

impl HellDecoder {
    pub fn new(sample_rate: f64, config: &HellConfig) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let tone_hz = config.tone_hz.clamp(100.0, sample_rate * 0.45);
        let column_rate = config.column_rate_hz.max(0.5);
        let column_len = config.column_len.clamp(4, 32);
        let pixel_rate = column_rate * column_len as f64;
        let cutoff = (pixel_rate * 0.5).clamp(20.0, 400.0);
        let lp = || {
            [
                Biquad::lowpass(sample_rate, cutoff, 0.707),
                Biquad::lowpass(sample_rate, cutoff, 0.707),
            ]
        };
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        Self {
            sample_rate,
            config: HellConfig {
                tone_hz,
                column_rate_hz: column_rate,
                column_len,
                columns_per_image: config.columns_per_image.max(1),
                fm_bandwidth_hz: config
                    .fm_bandwidth_hz
                    .map(|bw| bw.clamp(20.0, sample_rate * 0.4)),
            },
            osc: (1.0, 0.0),
            rot: (w.cos() as f32, w.sin() as f32),
            osc_count: 0,
            lp_i: lp(),
            lp_q: lp(),
            fm_lp: Biquad::lowpass(
                sample_rate,
                config
                    .fm_bandwidth_hz
                    .map(|bw| bw * 0.5)
                    .unwrap_or(100.0)
                    .clamp(10.0, 400.0),
                0.707,
            ),
            fm_last: (0.0, 0.0),
            fm_have_last: false,
            peak: 0.0,
            pixel_phase: 0.0,
            pixel_rate,
            column: Vec::with_capacity(column_len),
            columns: Vec::new(),
            image_start_time: 0.0,
            total_samples: 0,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<HellImage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let decay = 1.0 / (fs * 1.0);
        for &sample in samples {
            let n = self.total_samples;
            self.total_samples += 1;
            let base_re = sample * self.osc.0;
            let base_im = -sample * self.osc.1;
            let next = (
                self.osc.0 * self.rot.0 - self.osc.1 * self.rot.1,
                self.osc.0 * self.rot.1 + self.osc.1 * self.rot.0,
            );
            self.osc = next;
            self.osc_count += 1;
            if self.osc_count >= 4096 {
                self.osc_count = 0;
                let norm = (self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1).sqrt();
                if norm > 1e-12 {
                    self.osc.0 /= norm;
                    self.osc.1 /= norm;
                }
            }
            let mut yi = base_re;
            let mut yq = base_im;
            for stage in &mut self.lp_i {
                yi = stage.process(yi);
            }
            for stage in &mut self.lp_q {
                yq = stage.process(yq);
            }
            let normalized = if let Some(bw) = self.config.fm_bandwidth_hz {
                let raw = if self.fm_have_last {
                    let pr = yi * self.fm_last.0 + yq * self.fm_last.1;
                    let pi = yq * self.fm_last.0 - yi * self.fm_last.1;
                    let angle = pi.atan2(pr);
                    let df = angle * fs as f32 / (2.0 * std::f32::consts::PI);
                    // fldigi FM-Hell mapping: frequency offset +/-bw/4.. maps
                    // to 0..1 video; +/-bw/2 saturates at 0/255.
                    0.5 * (df * 4.0 / bw as f32 + 1.0)
                } else {
                    0.0
                };
                self.fm_last = (yi, yq);
                self.fm_have_last = true;
                self.fm_lp.process(raw).clamp(0.0, 1.0)
            } else {
                let env = (yi * yi + yq * yq).sqrt();
                if env > self.peak {
                    self.peak = env;
                } else {
                    self.peak = (self.peak - self.peak * decay as f32).max(env);
                }
                if self.peak > 1e-9 {
                    (env / self.peak).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            };
            self.pixel_phase += self.pixel_rate / fs;
            while self.pixel_phase >= 1.0 {
                self.pixel_phase -= 1.0;
                let value = (normalized * 255.0).round() as u8;
                if self.column.is_empty() && self.columns.is_empty() {
                    self.image_start_time = n as f64 / fs;
                }
                self.column.push(value);
                if self.column.len() == self.config.column_len {
                    let column = std::mem::replace(
                        &mut self.column,
                        Vec::with_capacity(self.config.column_len),
                    );
                    self.columns.push(column);
                    if self.columns.len() >= self.config.columns_per_image {
                        out.push(self.finish_image());
                    }
                }
            }
        }
        out
    }

    fn finish_image(&mut self) -> HellImage {
        let width = self.columns.len();
        let height = self.config.column_len;
        let mut gray = vec![0u8; width * height];
        for (col, column) in self.columns.iter().enumerate() {
            for (row, &value) in column.iter().enumerate() {
                if row < height {
                    // Columns are scanned bottom-to-top, while the output
                    // buffer is top-to-bottom row-major.
                    gray[(height - 1 - row) * width + col] = value;
                }
            }
        }
        let image = HellImage {
            time_s: self.image_start_time,
            width,
            height,
            gray,
        };
        self.columns.clear();
        image
    }

    /// Flush a partial image strip at end of stream, including a partial
    /// final column.
    pub fn flush(&mut self) -> Vec<HellImage> {
        if !self.column.is_empty() {
            let column = std::mem::take(&mut self.column);
            self.columns.push(column);
        }
        if self.columns.is_empty() {
            return Vec::new();
        }
        vec![self.finish_image()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_column_pattern() {
        let fs = 48_000.0;
        let config = HellConfig {
            columns_per_image: 16,
            ..HellConfig::default()
        };
        let pixel_rate = config.column_rate_hz * config.column_len as f64;
        let tone_hz = config.tone_hz;
        // Alternating all-on / all-off columns, timed on the exact pixel grid.
        let mut audio = Vec::new();
        let mut phase = 0.0f64;
        let total_pixels = 16 * config.column_len;
        let mut produced = 0usize;
        for pixel in 0..total_pixels {
            let on = (pixel / config.column_len) % 2 == 0;
            let end = (((pixel + 1) as f64 * fs / pixel_rate).ceil() as usize).max(produced + 1);
            for _ in produced..end {
                phase += 2.0 * std::f64::consts::PI * tone_hz / fs;
                let value = if on { (phase.sin() as f32) * 0.5 } else { 0.0 };
                audio.push(value);
            }
            produced = end;
        }
        let mut decoder = HellDecoder::new(fs, &config);
        let images = decoder.push(&audio);
        assert_eq!(images.len(), 1, "expected one strip");
        let image = &images[0];
        assert_eq!(image.height, 14);
        assert_eq!(image.width, 16);
        let mut column_means = Vec::new();
        for col in 0..image.width {
            let mean: u32 = (0..image.height)
                .map(|row| image.gray[row * image.width + col] as u32)
                .sum::<u32>()
                / image.height as u32;
            column_means.push(mean);
        }
        let max = *column_means.iter().max().unwrap();
        let min = *column_means.iter().min().unwrap();
        assert!(max > 170, "bright columns {column_means:?}");
        assert!(min < 80, "dark columns {column_means:?}");
    }

    #[test]
    fn columns_are_stored_bottom_to_top() {
        let fs = 48_000.0;
        let mut decoder = HellDecoder::new(fs, &HellConfig::default());
        // Arrival order is bottom row first: only the first received pixel
        // is bright, so it must land in the bottom row of the output image.
        let mut column = vec![0u8; 14];
        column[0] = 255;
        decoder.columns.push(column);
        let image = decoder.finish_image();
        assert_eq!(image.height, 14);
        assert_eq!(image.gray[13], 255, "first pixel should be bottom row");
        assert_eq!(image.gray[0], 0, "top row should stay dark");
    }

    #[test]
    fn decodes_fm_hell_column_pattern() {
        let fs = 48_000.0;
        let config = HellConfig {
            columns_per_image: 16,
            fm_bandwidth_hz: Some(122.5),
            ..HellConfig::default()
        };
        let pixel_rate = config.column_rate_hz * config.column_len as f64;
        let center = config.tone_hz;
        let deviation = config.fm_bandwidth_hz.unwrap() / 2.0;
        let mut audio = Vec::new();
        let mut phase = 0.0f64;
        let total_pixels = 16 * config.column_len;
        let mut produced = 0usize;
        for pixel in 0..total_pixels {
            let high = (pixel / config.column_len) % 2 == 0;
            let freq = center + if high { deviation } else { -deviation };
            let end = (((pixel + 1) as f64 * fs / pixel_rate).ceil() as usize).max(produced + 1);
            for _ in produced..end {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                audio.push((phase.sin() * 0.5) as f32);
            }
            produced = end;
        }
        let mut decoder = HellDecoder::new(fs, &config);
        let mut images = Vec::new();
        for block in audio.chunks(512) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1, "{images:?}");
        let image = &images[0];
        let means: Vec<f64> = (0..image.width)
            .map(|c| {
                (0..image.height)
                    .map(|r| image.gray[r * image.width + c] as f64)
                    .sum::<f64>()
                    / image.height as f64
            })
            .collect();
        // First column is high; verify alternating contrast.
        let max = means.iter().cloned().fold(f64::MIN, f64::max);
        let min = means.iter().cloned().fold(f64::MAX, f64::min);
        assert!(max - min > 100.0, "means {means:?}");
    }
}
