//! FSQ (Fast Simple QSO) decoder and encoder.
//!
//! FSQ is a 33-tone incremental-FSK chat mode used on HF:
//! 33 tones spaced 3 FFT bins (8.789 Hz at 12 kHz / 4096-sample symbols,
//! ~281 Hz wide), with a symbol sent as tone step `(prev + symbol + 1) % 33`.
//! Characters use the FSQ single/double nibble varicode (lowercase letters
//! and space are one nibble; uppercase, digits and punctuation use a second
//! continuation nibble 29..31).

#[path = "fsq_tables.rs"]
mod tables;
use std::collections::VecDeque;

use crate::afsk::Biquad;
use crate::ft8::fft;
use tables::{FSQ_VARICODE, FSQ_VARIDECODE};

pub const FSQ_AUDIO_RATE: f64 = 12_000.0;
const NUMTONES: usize = 33;
const SLICES_PER_SYMBOL: usize = 32;
const ACQ_SYMBOLS: usize = 10;
const TONE_SPACING_BINS: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsqVariant {
    Fsq1_5,
    Fsq2,
    Fsq3,
    Fsq4_5,
    Fsq6,
}

impl FsqVariant {
    pub fn symbol_len(self) -> usize {
        match self {
            Self::Fsq1_5 => 8192,
            Self::Fsq2 => 6144,
            Self::Fsq3 => 4096,
            Self::Fsq4_5 => 3072,
            Self::Fsq6 => 2048,
        }
    }

    pub fn symbol_rate(self) -> f64 {
        FSQ_AUDIO_RATE / self.symbol_len() as f64
    }

    pub fn tone_spacing_hz(self) -> f64 {
        TONE_SPACING_BINS * FSQ_AUDIO_RATE / self.symbol_len() as f64
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fsq1_5 => "FSQ-1.5",
            Self::Fsq2 => "FSQ-2",
            Self::Fsq3 => "FSQ-3",
            Self::Fsq4_5 => "FSQ-4.5",
            Self::Fsq6 => "FSQ-6",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FsqConfig {
    pub center_hz: f64,
    pub freq_margin_bins: i32,
    pub variant: FsqVariant,
}

impl Default for FsqConfig {
    fn default() -> Self {
        Self {
            center_hz: 1500.0,
            freq_margin_bins: 16,
            variant: FsqVariant::Fsq3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FsqMessage {
    pub time_s: f64,
    pub text: String,
}

/// A decoded FSQ still image (160x120/320x240/640x480/240x300/120x150 colour
/// or greyscale).
#[derive(Clone, Debug)]
pub struct FsqImage {
    pub time_s: f64,
    pub mode: char,
    pub width: usize,
    pub height: usize,
    pub color: bool,
    pub rgb: Vec<u8>,
    /// True once all rows have been received; false for a live preview snapshot.
    pub complete: bool,
    /// Number of transmitted image rows received so far.
    pub rows_done: usize,
}

/// Emit a live preview snapshot every this many transmitted rows.
const PREVIEW_EVERY_ROWS: usize = 4;

fn fsq_image_spec(mode: char) -> Option<(usize, usize, bool)> {
    match mode {
        'L' => Some((320, 240, true)),
        'S' => Some((160, 120, true)),
        'F' => Some((640, 480, false)),
        'V' => Some((640, 480, true)),
        'P' => Some((240, 300, true)),
        'p' => Some((240, 300, false)),
        'M' => Some((120, 150, true)),
        'm' => Some((120, 150, false)),
        _ => None,
    }
}

struct FsqImageRx {
    mode: char,
    width: usize,
    height: usize,
    color: bool,
    time_s: f64,
    rgb: Vec<u8>,
    total_pixels: usize,
    pixel_index: usize,
    nco_phase: f64,
    nco_step: f64,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    prev: (f32, f32),
    have_prev: bool,
    phase_acc: f64,
    samples_in_pixel: usize,
    last_preview_row: usize,
}

impl FsqImageRx {
    fn new(
        mode: char,
        width: usize,
        height: usize,
        color: bool,
        time_s: f64,
        center_hz: f64,
    ) -> Self {
        let total_pixels = width * height * if color { 3 } else { 1 };
        let nco_step = -2.0 * std::f64::consts::PI * center_hz / FSQ_AUDIO_RATE;
        let lp = || {
            [
                Biquad::lowpass(FSQ_AUDIO_RATE, 500.0, 0.707),
                Biquad::lowpass(FSQ_AUDIO_RATE, 500.0, 0.707),
            ]
        };
        Self {
            mode,
            width,
            height,
            color,
            time_s,
            rgb: vec![0u8; width * height * 3],
            total_pixels,
            pixel_index: 0,
            nco_phase: 0.0,
            nco_step,
            lp_i: lp(),
            lp_q: lp(),
            prev: (0.0, 0.0),
            have_prev: false,
            phase_acc: 0.0,
            samples_in_pixel: 0,
            last_preview_row: 0,
        }
    }

    fn write_pixel(&mut self, value: u8) {
        if self.color {
            let row = self.pixel_index / (3 * self.width);
            let rem = self.pixel_index % (3 * self.width);
            let plane = rem / self.width;
            let col = rem % self.width;
            let channel = match plane {
                0 => 2, // BGR transmission order
                1 => 1,
                _ => 0,
            };
            if row < self.height {
                let idx = (row * self.width + col) * 3 + channel;
                if idx < self.rgb.len() {
                    self.rgb[idx] = value;
                }
            }
        } else {
            let row = self.pixel_index / self.width;
            let col = self.pixel_index % self.width;
            if row < self.height {
                let idx = (row * self.width + col) * 3;
                if idx + 2 < self.rgb.len() {
                    self.rgb[idx] = value;
                    self.rgb[idx + 1] = value;
                    self.rgb[idx + 2] = value;
                }
            }
        }
        self.pixel_index += 1;
    }

    /// Demodulate samples of continuous FM video; returns number consumed
    /// (all samples unless the picture completes mid-buffer).
    fn process(&mut self, samples: &[f32]) -> usize {
        let fs = FSQ_AUDIO_RATE;
        let two_pi = 2.0 * std::f64::consts::PI;
        for (i, &sample) in samples.iter().enumerate() {
            let (s, c) = self.nco_phase.sin_cos();
            self.nco_phase += self.nco_step;
            if self.nco_phase < -two_pi {
                self.nco_phase += two_pi;
            }
            let yi = sample as f64 * c;
            let yq = sample as f64 * s;
            let mut yir = yi as f32;
            let mut yqr = yq as f32;
            for stage in &mut self.lp_i {
                yir = stage.process(yir);
            }
            for stage in &mut self.lp_q {
                yqr = stage.process(yqr);
            }
            let cur = (yir, yqr);
            if self.have_prev {
                let pr = cur.0 * self.prev.0 + cur.1 * self.prev.1;
                let pi = cur.1 * self.prev.0 - cur.0 * self.prev.1;
                self.phase_acc += pi.atan2(pr) as f64;
            }
            self.prev = cur;
            self.have_prev = true;
            self.samples_in_pixel += 1;
            if self.samples_in_pixel >= 10 {
                let avg_df = self.phase_acc / 10.0 * fs / two_pi;
                let byte = (avg_df / 1.5 + 128.0).round().clamp(0.0, 255.0) as u8;
                self.write_pixel(byte);
                self.phase_acc = 0.0;
                self.samples_in_pixel = 0;
                if self.pixel_index >= self.total_pixels {
                    return i + 1;
                }
            }
        }
        samples.len()
    }
}

/// Encode text into FSQ tone indices (0..32), appending a space to delimit
/// the final decoded character.
pub fn encode_fsq_symbols(text: &[u8], variant: FsqVariant) -> Vec<u8> {
    let _ = variant;
    let mut tones = Vec::new();
    let mut prev_tone = 0usize;
    let mut send_symbol = |sym: u8| {
        let tone = (prev_tone + sym as usize + 1) % NUMTONES;
        prev_tone = tone;
        tones.push(tone as u8);
    };
    for &byte in text {
        let code = FSQ_VARICODE[byte as usize];
        send_symbol(code[0]);
        if code[1] > 28 {
            send_symbol(code[1]);
        }
    }
    // Space delimits the final character and is harmless for idle text.
    send_symbol(FSQ_VARICODE[b' ' as usize][0]);
    tones
}

struct StreamResampler {
    ratio: f64,
    raw: Vec<f32>,
    raw_base: u64,
    next_pos: f64,
}

impl StreamResampler {
    fn new(input_rate: f64) -> Self {
        Self {
            ratio: input_rate / FSQ_AUDIO_RATE,
            raw: Vec::new(),
            raw_base: 0,
            next_pos: 0.0,
        }
    }

    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if (self.ratio - 1.0).abs() < 1e-9 {
            return samples.to_vec();
        }
        self.raw.extend_from_slice(samples);
        let raw_end = self.raw_base + self.raw.len() as u64;
        let mut out = Vec::new();
        while (self.next_pos.floor() as u64).saturating_add(2) < raw_end {
            let idx = self.next_pos.floor() as i64;
            let frac = self.next_pos - idx as f64;
            let get = |k: i64| -> f64 {
                if k < 0 {
                    return self.raw.first().copied().unwrap_or(0.0) as f64;
                }
                let g = k as u64;
                if g < self.raw_base {
                    self.raw.first().copied().unwrap_or(0.0) as f64
                } else if g >= raw_end {
                    self.raw.last().copied().unwrap_or(0.0) as f64
                } else {
                    self.raw[(g - self.raw_base) as usize] as f64
                }
            };
            let p0 = get(idx - 1);
            let p1 = get(idx);
            let p2 = get(idx + 1);
            let p3 = get(idx + 2);
            let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
            let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
            let c = -0.5 * p0 + 0.5 * p2;
            out.push((((a * frac + b) * frac + c) * frac + p1) as f32);
            self.next_pos += self.ratio;
        }
        let keep_from = ((self.next_pos.floor() as i64 - 1).max(0) as u64).min(raw_end);
        if keep_from > self.raw_base {
            let drop = (keep_from - self.raw_base) as usize;
            if drop >= self.raw.len() {
                self.raw.clear();
            } else {
                self.raw.drain(..drop);
            }
            self.raw_base = keep_from;
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Lock {
    tone_base_f: f64,
    spacing_bins_f: f64,
}

pub struct FsqDecoder {
    config: FsqConfig,
    resampler: StreamResampler,
    buf: Vec<f32>,
    buf_base: u64,
    lock: Option<Lock>,
    next_symbol: u64,
    prev_tone: usize,
    prev_nibble: u8,
    line: String,
    line_start: Option<f64>,
    last_char_time: f64,
    recent: String,
    pending_image: Option<char>,
    image_start_at: Option<(u64, char)>,
    image: Option<FsqImageRx>,
    image_queue: VecDeque<FsqImage>,
    preview: Option<FsqImage>,
    total_resampled: u64,
}

impl FsqDecoder {
    pub fn new(sample_rate: f64, config: &FsqConfig) -> Self {
        Self {
            config: config.clone(),
            resampler: StreamResampler::new(sample_rate.max(8000.0)),
            buf: Vec::new(),
            buf_base: 0,
            lock: None,
            next_symbol: 0,
            prev_tone: 0,
            prev_nibble: 0,
            line: String::new(),
            line_start: None,
            last_char_time: 0.0,
            recent: String::new(),
            pending_image: None,
            image_start_at: None,
            image: None,
            image_queue: VecDeque::new(),
            preview: None,
            total_resampled: 0,
        }
    }

    fn try_acquire(&mut self) -> bool {
        let symlen = self.config.variant.symbol_len();
        let fft_len = (symlen * 2).next_power_of_two();
        let slice_step = symlen / SLICES_PER_SYMBOL;
        let acq_len = ACQ_SYMBOLS * symlen;
        if self.buf.len() < acq_len {
            return false;
        }
        let n_slices = (acq_len - symlen) / slice_step + 1;
        let bin_hz = FSQ_AUDIO_RATE / fft_len as f64;
        let spacing_bins_f = self.config.variant.tone_spacing_hz() / bin_hz;
        let center_bin_f = self.config.center_hz / bin_hz;
        let base0_f = center_bin_f - 16.0 * spacing_bins_f;
        let margin = self.config.freq_margin_bins.max(0);
        let mut spectra: Vec<Vec<(f32, f32)>> = Vec::with_capacity(n_slices);
        let mut re = vec![0.0f32; fft_len];
        let mut im = vec![0.0f32; fft_len];
        for s in 0..n_slices {
            let base = s * slice_step;
            for j in 0..symlen {
                re[j] = self.buf[base + j];
                im[j] = 0.0;
            }
            for j in symlen..fft_len {
                re[j] = 0.0;
                im[j] = 0.0;
            }
            fft(&mut re, &mut im);
            spectra.push((0..fft_len / 2 + 1).map(|b| (re[b], im[b])).collect());
        }
        let max_k = ((n_slices - 1) / SLICES_PER_SYMBOL).min(ACQ_SYMBOLS);
        let mut q_scores = vec![(0.0f32, 0usize); (2 * margin + 1) as usize];
        let mut max_score = 0.0f32;
        for q in -margin..=margin {
            let base_f = base0_f + q as f64;
            for r in 0..SLICES_PER_SYMBOL {
                let mut score = 0.0f32;
                let mut count = 0usize;
                for k in 0..max_k {
                    let slice = r + k * SLICES_PER_SYMBOL;
                    if slice >= n_slices {
                        break;
                    }
                    let row = &spectra[slice];
                    let mut peak = 0.0f32;
                    let mut sum = 0.0f32;
                    for tone in 0..NUMTONES {
                        let bin = (base_f + spacing_bins_f * tone as f64).round() as i32;
                        if bin < 0 || bin as usize >= row.len() {
                            continue;
                        }
                        let (re, im) = row[bin as usize];
                        let mag = (re * re + im * im).sqrt();
                        peak = peak.max(mag);
                        sum += mag;
                    }
                    if sum > 1e-9 {
                        score += peak / sum;
                        count += 1;
                    }
                }
                if count > 0 {
                    score /= count as f32;
                    let slot = &mut q_scores[(q + margin) as usize];
                    if score > slot.0 {
                        slot.0 = score;
                        slot.1 = r * slice_step;
                    }
                    if score > max_score {
                        max_score = score;
                    }
                }
            }
        }
        if max_score < 0.34 {
            let drop = (4 * symlen).min(self.buf.len());
            self.buf.drain(..drop);
            self.buf_base += drop as u64;
            return false;
        }
        let threshold = max_score * 0.97;
        let mut order: Vec<i32> = (-margin..=margin).collect();
        order.sort_by_key(|q| q.abs());
        let mut chosen = None;
        for q in order {
            let (score, phase) = q_scores[(q + margin) as usize];
            if score >= threshold {
                chosen = Some((q, phase));
                break;
            }
        }
        let Some((best_q, best_phase)) = chosen else {
            return false;
        };
        self.lock = Some(Lock {
            tone_base_f: base0_f + best_q as f64,
            spacing_bins_f,
        });
        self.next_symbol = self.buf_base + best_phase as u64;
        true
    }

    fn emit_char(
        &mut self,
        c: u8,
        time_s: f64,
        sample_start: u64,
        symlen: usize,
        out: &mut Vec<FsqMessage>,
    ) {
        // Watch the raw character stream (including controls) for the FSQ
        // image command ("...% S" etc.) and the EOT/EOL terminator that
        // immediately precedes the continuous image tone.
        if c < 128 {
            self.recent.push(c as char);
            if self.recent.len() > 24 {
                let cut = self.recent.len() - 24;
                self.recent.drain(..cut);
            }
            let bytes = self.recent.as_bytes();
            if bytes.len() >= 3 {
                let n = bytes.len();
                let mode = bytes[n - 1] as char;
                if bytes[n - 2] == b' ' && bytes[n - 3] == b'%' && fsq_image_spec(mode).is_some() {
                    self.pending_image = Some(mode);
                    self.recent.clear();
                }
            }
            if self.pending_image.is_some()
                && self.image_start_at.is_none()
                && (self.recent.ends_with("\n ") || self.recent.ends_with("  \u{8}  "))
            {
                if let Some(mode) = self.pending_image.take() {
                    // Single-nibble FSQ characters are emitted when the next
                    // symbol is decoded, so `sample_start` is exactly the
                    // first sample after the final EOL/EOT symbol.
                    let _ = symlen;
                    self.image_start_at = Some((sample_start, mode));
                    self.recent.clear();
                    self.line.clear();
                    self.line_start = None;
                }
            }
        }
        match c {
            10 | 13 => {
                if !self.line.is_empty() {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    if !text.trim().is_empty() {
                        out.push(FsqMessage {
                            time_s: start,
                            text,
                        });
                    }
                }
            }
            8 => {
                self.line.pop();
            }
            32..=126 => {
                if self.line.is_empty() {
                    self.line_start = Some(time_s);
                }
                self.line.push(c as char);
                self.last_char_time = time_s;
                if self.line.len() >= 72 {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    out.push(FsqMessage {
                        time_s: start,
                        text,
                    });
                }
            }
            _ => {}
        }
    }

    fn schedule_image_after_pending_space(&mut self, next_sample_start: u64) {
        if self.pending_image.is_none()
            || self.image_start_at.is_some()
            || self.prev_nibble != FSQ_VARICODE[b' ' as usize][0]
        {
            return;
        }
        let ready = self.recent.ends_with('\n') || self.recent.ends_with("  \u{8} ");
        if !ready {
            return;
        }
        if let Some(mode) = self.pending_image.take() {
            // The single-nibble space symbol is decoded only when the next
            // symbol arrives, so use the symbol boundary after it instead of
            // depending on the arbitrary FM video tone that follows.
            self.image_start_at = Some((next_sample_start, mode));
            self.recent.clear();
            self.line.clear();
            self.line_start = None;
        }
    }

    fn process_symbol(&mut self, window: &[f32], sample_start: u64, out: &mut Vec<FsqMessage>) {
        let Some(lock) = self.lock else {
            return;
        };
        let symlen = self.config.variant.symbol_len();
        let fft_len = (symlen * 2).next_power_of_two();
        let mut re = vec![0.0f32; fft_len];
        let mut im = vec![0.0f32; fft_len];
        for j in 0..symlen {
            re[j] = window[j];
        }
        fft(&mut re, &mut im);
        let mut best_tone = 0usize;
        let mut best_mag = -1.0f32;
        for tone in 0..NUMTONES {
            let bin = (lock.tone_base_f + lock.spacing_bins_f * tone as f64).round() as i32;
            if bin >= 0 && (bin as usize) < fft_len / 2 + 1 {
                let b = bin as usize;
                let mag = (re[b] * re[b] + im[b] * im[b]).sqrt();
                if mag > best_mag {
                    best_mag = mag;
                    best_tone = tone;
                }
            }
        }
        let tone = best_tone;
        let prev = self.prev_tone;
        self.prev_tone = tone;
        let delta = (tone + NUMTONES - prev) % NUMTONES;
        let time_s = sample_start as f64 / FSQ_AUDIO_RATE;
        if delta >= 1 {
            let nibble = (delta - 1) as u8;
            let prev_nibble = self.prev_nibble;
            let ch: i16 = if prev_nibble < 29 {
                if nibble < 29 {
                    FSQ_VARIDECODE[prev_nibble as usize]
                } else if nibble < 32 {
                    FSQ_VARIDECODE[(prev_nibble as usize) * 32 + nibble as usize]
                } else {
                    -1
                }
            } else {
                -1
            };
            if ch > 0 {
                self.emit_char(ch as u8, time_s, sample_start, symlen, out);
            }
            self.prev_nibble = nibble;
        }
        self.schedule_image_after_pending_space(sample_start + symlen as u64);
        let idle_timeout = (15.0 * symlen as f64 / FSQ_AUDIO_RATE).max(1.5);
        if !self.line.is_empty() && time_s - self.last_char_time > idle_timeout {
            let text = std::mem::take(&mut self.line);
            let start = self.line_start.take().unwrap_or(time_s);
            if !text.trim().is_empty() {
                out.push(FsqMessage {
                    time_s: start,
                    text,
                });
            }
        }
    }

    /// Return any FSQ images completed since the last call.
    pub fn take_images(&mut self) -> Vec<FsqImage> {
        self.image_queue.drain(..).collect()
    }

    /// Return the latest partial FSQ image snapshot during reception.
    pub fn take_preview(&mut self) -> Option<FsqImage> {
        self.preview.take()
    }

    fn finish_image(&mut self) {
        if let Some(rx) = self.image.take() {
            self.image_queue.push_back(FsqImage {
                time_s: rx.time_s,
                mode: rx.mode,
                width: rx.width,
                height: rx.height,
                color: rx.color,
                rgb: rx.rgb,
                complete: true,
                rows_done: rx.height,
            });
            self.image = None;
            self.lock = None;
            self.next_symbol = 0;
            self.prev_tone = 0;
            self.prev_nibble = 0;
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<FsqMessage> {
        let mut out = Vec::new();
        let converted = self.resampler.push(samples);
        let block_base = self.total_resampled;
        self.total_resampled += converted.len() as u64;
        if self.image.is_some() {
            let mut preview = None;
            let consumed = if let Some(rx) = self.image.as_mut() {
                let consumed = rx.process(&converted);
                if rx.pixel_index < rx.total_pixels {
                    let row_span = rx.width * if rx.color { 3 } else { 1 };
                    let rows_done = (rx.pixel_index / row_span).min(rx.height);
                    if rows_done >= rx.last_preview_row + PREVIEW_EVERY_ROWS {
                        rx.last_preview_row = rows_done;
                        preview = Some(FsqImage {
                            time_s: rx.time_s,
                            mode: rx.mode,
                            width: rx.width,
                            height: rx.height,
                            color: rx.color,
                            rgb: rx.rgb.clone(),
                            complete: false,
                            rows_done,
                        });
                    }
                }
                consumed
            } else {
                0
            };
            if let Some(preview) = preview {
                self.preview = Some(preview);
            }
            if self
                .image
                .as_ref()
                .is_some_and(|rx| rx.pixel_index >= rx.total_pixels)
            {
                self.finish_image();
            }
            if consumed < converted.len() && self.image.is_none() {
                // Keep samples after the completed image for text reacquisition
                // in this same push.
                let left = &converted[consumed..];
                self.buf.extend_from_slice(left);
                self.buf_base = block_base + consumed as u64;
            } else {
                return out;
            }
        } else {
            self.buf.extend_from_slice(&converted);
        }
        let symlen = self.config.variant.symbol_len();
        let acq_len = ACQ_SYMBOLS * symlen;
        loop {
            if self.lock.is_none() {
                while self.buf.len() >= acq_len {
                    if self.try_acquire() {
                        break;
                    }
                }
            }
            if self.lock.is_none() {
                break;
            }
            let mut restart_after_image = false;
            loop {
                let end = self.next_symbol + symlen as u64;
                let have = self.buf_base + self.buf.len() as u64;
                if end > have {
                    break;
                }
                let off = (self.next_symbol - self.buf_base) as usize;
                let window = self.buf[off..off + symlen].to_vec();
                let start = self.next_symbol;
                self.next_symbol += symlen as u64;
                self.process_symbol(&window, start, &mut out);
                if let Some((img_start, mode)) = self.image_start_at.take() {
                    if let Some((width, height, color)) = fsq_image_spec(mode) {
                        let time_s = img_start as f64 / FSQ_AUDIO_RATE;
                        let mut rx = FsqImageRx::new(
                            mode,
                            width,
                            height,
                            color,
                            time_s,
                            self.config.center_hz,
                        );
                        let off = img_start.saturating_sub(self.buf_base) as usize;
                        let consumed = if off <= self.buf.len() {
                            rx.process(&self.buf[off..])
                        } else {
                            0
                        };
                        let end_base = self.buf_base + consumed as u64 + off as u64;
                        if rx.pixel_index >= rx.total_pixels {
                            self.image_queue.push_back(FsqImage {
                                time_s: rx.time_s,
                                mode: rx.mode,
                                width: rx.width,
                                height: rx.height,
                                color: rx.color,
                                rgb: rx.rgb,
                                complete: true,
                                rows_done: rx.height,
                            });
                            self.lock = None;
                            self.next_symbol = 0;
                            self.prev_tone = 0;
                            self.prev_nibble = 0;
                        } else {
                            self.image = Some(rx);
                        }
                        let total_end = self.buf_base + self.buf.len() as u64;
                        if end_base < total_end && self.image.is_none() {
                            let keep_from = (end_base - self.buf_base) as usize;
                            let left = self.buf[keep_from..].to_vec();
                            self.buf = left;
                            self.buf_base = end_base;
                            restart_after_image = !self.buf.is_empty();
                        } else {
                            self.buf.clear();
                            self.buf_base = total_end;
                        }
                    }
                    break;
                }
            }
            let drop_to = self.next_symbol.saturating_sub(self.buf_base);
            if drop_to > 0 {
                let drop = (drop_to as usize).min(self.buf.len());
                self.buf.drain(..drop);
                self.buf_base += drop as u64;
            }
            if restart_after_image && self.image.is_none() {
                continue;
            }
            break;
        }
        out
    }

    pub fn flush(&mut self) -> Vec<FsqMessage> {
        let mut out = Vec::new();
        if !self.line.is_empty() && !self.line.trim().is_empty() {
            let text = std::mem::take(&mut self.line);
            let time_s = self.line_start.take().unwrap_or(0.0);
            out.push(FsqMessage { time_s, text });
        }
        if let Some(rx) = self.image.take() {
            let row_span = rx.width * if rx.color { 3 } else { 1 };
            let rows_done = (rx.pixel_index / row_span).min(rx.height);
            if rows_done > 0 {
                self.image_queue.push_back(FsqImage {
                    time_s: rx.time_s,
                    mode: rx.mode,
                    width: rx.width,
                    height: rx.height,
                    color: rx.color,
                    rgb: rx.rgb,
                    complete: false,
                    rows_done,
                });
            }
            self.preview = None;
            self.lock = None;
            self.next_symbol = 0;
            self.prev_tone = 0;
            self.prev_nibble = 0;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(text: &[u8], config: &FsqConfig, fs: f64, lead_samples: usize) -> Vec<f32> {
        let tones = encode_fsq_symbols(text, config.variant);
        let sep = config.variant.symbol_len();
        let scale = fs / FSQ_AUDIO_RATE;
        let sep = (sep as f64 * scale).round() as usize;
        let total = lead_samples + tones.len() * sep + 2048;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let spacing = config.variant.tone_spacing_hz();
        for (k, &tone) in tones.iter().enumerate() {
            let freq = config.center_hz + (tone as f64 - 16.0) * spacing;
            let start = lead_samples + k * sep;
            for i in 0..sep {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio[start + i] = (phase.sin() * 0.3) as f32;
            }
        }
        audio
    }

    #[test]
    fn decodes_synthetic_fsq_text() {
        for variant in [
            FsqVariant::Fsq1_5,
            FsqVariant::Fsq2,
            FsqVariant::Fsq3,
            FsqVariant::Fsq4_5,
            FsqVariant::Fsq6,
        ] {
            let config = FsqConfig {
                variant,
                ..FsqConfig::default()
            };
            let fs = FSQ_AUDIO_RATE;
            let audio = synth(b"cq de k1abc\n", &config, fs, 123);
            let mut decoder = FsqDecoder::new(fs, &config);
            let mut messages = Vec::new();
            for chunk in audio.chunks(1024) {
                messages.extend(decoder.push(chunk));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("cq de k1abc"),
                "{variant:?} decoded: {messages:?}"
            );
        }
    }

    fn encode_raw_fsq(bytes: &[u8], variant: FsqVariant) -> Vec<u8> {
        let mut tones = Vec::new();
        let mut prev = 0usize;
        for &byte in bytes {
            let code = tables::FSQ_VARICODE[byte as usize];
            for &nib in &code {
                if nib > 28 && std::ptr::eq(&nib, &code[1]) && code[1] == 0 {
                    continue;
                }
            }
            let mut send = |sym: u8| {
                let tone = (prev + sym as usize + 1) % NUMTONES;
                prev = tone;
                tones.push(tone as u8);
            };
            send(code[0]);
            if code[1] > 28 {
                send(code[1]);
            }
        }
        let _ = variant;
        tones
    }

    #[test]
    fn decodes_fsq_image_mode() {
        let config = FsqConfig::default();
        let fs = FSQ_AUDIO_RATE;
        let variant = config.variant;
        let modes = (120usize, 150usize); // 'm' greyscale
        let header = b"cq de test % m\n ";
        let tones = encode_raw_fsq(header, variant);
        let sep = variant.symbol_len();
        let spacing = variant.tone_spacing_hz();
        let mut audio = Vec::new();
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        for &tone in &tones {
            let freq = config.center_hz + (tone as f64 - 16.0) * spacing;
            for _ in 0..sep {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        }
        let (w, h) = modes;
        let value_at = |row: usize, col: usize| -> u8 {
            match (row < h / 2, col < w / 2) {
                (true, true) => 50,
                (true, false) => 100,
                (false, true) => 160,
                (false, false) => 210,
            }
        };
        for row in 0..h {
            for col in 0..w {
                let v = value_at(row, col);
                let freq = config.center_hz + (v as f64 - 128.0) * 1.5;
                for _ in 0..10 {
                    phase += two_pi * freq / fs;
                    if phase > two_pi {
                        phase -= two_pi;
                    }
                    audio.push((phase.sin() * 0.3) as f32);
                }
            }
        }
        for &tone in &encode_fsq_symbols(b"prefix after image", variant) {
            let freq = config.center_hz + (tone as f64 - 16.0) * spacing;
            for _ in 0..sep {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        }
        audio.extend(std::iter::repeat_n(0.0f32, 2048));
        let mut decoder = FsqDecoder::new(fs, &config);
        let mut images = Vec::new();
        let mut previews = 0usize;
        for chunk in audio.chunks(512) {
            let _ = decoder.push(chunk);
            images.extend(decoder.take_images());
            if let Some(p) = decoder.take_preview() {
                assert!(!p.complete);
                assert!(p.rows_done > 0 && p.rows_done < h);
                assert_eq!(p.rgb.len(), w * h * 3);
                previews += 1;
            }
        }
        let _ = decoder.flush();
        images.extend(decoder.take_images());
        assert!(previews >= 2, "expected FSQ live previews, got {previews}");
        assert_eq!(images.len(), 1, "images {}", images.len());
        let img = &images[0];
        assert!(img.complete);
        assert_eq!(img.rows_done, h);
        assert_eq!(
            (img.mode, img.width, img.height, img.color),
            ('m', w, h, false)
        );
        for &(row, col, expect) in &[
            (h / 4, w / 4, 50u8),
            (h / 4, 3 * w / 4, 100),
            (3 * h / 4, w / 4, 160),
            (3 * h / 4, 3 * w / 4, 210),
        ] {
            let idx = (row * w + col) * 3;
            let got = img.rgb[idx];
            assert!(
                (got as i32 - expect as i32).abs() < 20,
                "({row},{col}) got {got} expect {expect}"
            );
        }

        // Text immediately after the image must decode from the same push.
        let mut one = FsqDecoder::new(fs, &config);
        let mut messages = one.push(&audio);
        messages.extend(one.flush());
        let joined: String = messages.iter().map(|m| m.text.as_str()).collect();
        assert!(
            joined.contains("prefix after image"),
            "trailing text after image lost: {messages:?}"
        );
    }

    #[test]
    fn fsq_image_rx_uses_configured_center_frequency() {
        let mut rx = FsqImageRx::new('m', 100, 100, false, 0.0, 1000.0);
        let fs = FSQ_AUDIO_RATE;
        let freq = 1000.0 + (180.0 - 128.0) * 1.5;
        let mut phase = 0.0f64;
        let samples: Vec<f32> = (0..2000)
            .map(|_| {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                (phase.sin() * 0.4) as f32
            })
            .collect();
        rx.process(&samples);
        assert!(rx.pixel_index >= 150);
        let idx = (100 + 50) * 3;
        assert!(
            (i32::from(rx.rgb[idx]) - 180).abs() <= 1,
            "pixel got {}",
            rx.rgb[idx]
        );
    }

    #[test]
    fn fsq_image_starts_even_when_first_video_tone_matches_header() {
        let config = FsqConfig::default();
        let fs = FSQ_AUDIO_RATE;
        let variant = config.variant;
        let tones = encode_raw_fsq(b"% m\n ", variant);
        let last_tone = *tones.last().expect("header tones");
        let sep = variant.symbol_len();
        let spacing = variant.tone_spacing_hz();
        let image_freq = config.center_hz + (last_tone as f64 - 16.0) * spacing;
        let mut audio = Vec::new();
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        for &tone in &tones {
            let freq = config.center_hz + (tone as f64 - 16.0) * spacing;
            for _ in 0..sep {
                phase += two_pi * freq / fs;
                audio.push((phase.sin() * 0.3) as f32);
            }
        }
        for _ in 0..(8 * sep) {
            phase += two_pi * image_freq / fs;
            audio.push((phase.sin() * 0.3) as f32);
        }
        let mut decoder = FsqDecoder::new(fs, &config);
        for chunk in audio.chunks(512) {
            let _ = decoder.push(chunk);
        }
        let image = decoder.image.as_ref().expect("image receiver must start");
        assert_eq!(image.mode, 'm');
    }

    #[test]
    fn fsq_image_color_order_is_bgr() {
        let mut rx = FsqImageRx::new('M', 120, 150, true, 0.0, 1500.0);
        // One row of B (10), G (20) and R (30) planes.
        for _ in 0..120 {
            rx.write_pixel(10);
        }
        for _ in 0..120 {
            rx.write_pixel(20);
        }
        for _ in 0..120 {
            rx.write_pixel(30);
        }
        assert_eq!(&rx.rgb[..3], &[30, 20, 10]);
        assert_eq!(&rx.rgb[3..6], &[30, 20, 10]);
    }
}
