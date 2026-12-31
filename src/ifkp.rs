//! IFKP (Incremental Frequency Keying Plus) decoder and encoder.
//!
//! IFKP is a 33-tone incremental-FSK chat mode derived from FSQ:
//! 33 tones spaced 11.71875 Hz (386 Hz wide) with a 3.90625 baud symbol
//! rate, and tone step `(prev + symbol + 1) % 33`.  Characters use the
//! IFKP.V1 single/double nibble varicode (lowercase letters and space are
//! one nibble; uppercase, digits and punctuation use a continuation nibble
//! 29..31).

#[path = "ifkp_tables.rs"]
mod tables;
use crate::ft8::fft;
use tables::{IFKP_VARICODE, IFKP_VARIDECODE};

pub const IFKP_AUDIO_RATE: f64 = 12_000.0;
const NUMTONES: usize = 33;
const SLICES_PER_SYMBOL: usize = 32;
const ACQ_SYMBOLS: usize = 10;

const SYMBOL_LEN: usize = 3072; // 4096 samples at 16 kHz => 0.256 s
const TONE_SPACING_HZ: f64 = 3.0 * IFKP_AUDIO_RATE / SYMBOL_LEN as f64;

#[derive(Clone, Debug)]
pub struct IfkpConfig {
    pub center_hz: f64,
    pub freq_margin_bins: i32,
}

impl Default for IfkpConfig {
    fn default() -> Self {
        Self {
            center_hz: 1500.0,
            freq_margin_bins: 16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct IfkpMessage {
    pub time_s: f64,
    pub text: String,
}

/// A decoded IFKP still image (avatar / colour / greyscale).
#[derive(Clone, Debug)]
pub struct IfkpImage {
    pub time_s: f64,
    /// Header mode character ('A','T','S','L','V','F','P','M' and lowercase).
    pub mode: char,
    pub width: usize,
    pub height: usize,
    pub color: bool,
    /// RGB888 pixels, row-major.
    pub rgb: Vec<u8>,
    /// True once all rows have been received; false for a live preview snapshot.
    pub complete: bool,
    /// Number of image rows received so far.
    pub rows_done: usize,
}

/// Emit a live preview snapshot every this many received rows.
const PREVIEW_EVERY_ROWS: usize = 8;

struct ImageRx {
    mode: char,
    width: usize,
    height: usize,
    color: bool,
    time_s: f64,
    next_sample: u64,
    anchor: u64,
    aligned: bool,
    sync_hz: f64,
    center_hz: f64,
    pixel_samples: Vec<f64>,
    pixel_len: usize,
    width_bw: f64,
    rgb: Vec<u8>,
    pixel_index: usize,
    finished: bool,
    last_preview_row: usize,
}

impl ImageRx {
    fn new(
        mode: char,
        width: usize,
        height: usize,
        color: bool,
        time_s: f64,
        start_sample: u64,
        center_hz: f64,
    ) -> Self {
        let width_bw = NUMTONES as f64 * TONE_SPACING_HZ;
        Self {
            mode,
            width,
            height,
            color,
            time_s,
            next_sample: start_sample,
            anchor: start_sample,
            aligned: false,
            sync_hz: center_hz - 0.6 * width_bw,
            center_hz,
            pixel_samples: Vec::with_capacity(6),
            pixel_len: (IFKP_AUDIO_RATE / 2000.0).round().max(1.0) as usize,
            width_bw: NUMTONES as f64 * TONE_SPACING_HZ,
            rgb: vec![0u8; width * height * 3],
            pixel_index: 0,
            finished: false,
            last_preview_row: 0,
        }
    }

    fn find_alignment(&self, buf: &[f32], buf_start: u64) -> u64 {
        const EDGE_SEARCH: usize = 192usize;
        const ALIGN_PIXELS: usize = 12usize;
        let fs = IFKP_AUDIO_RATE;
        let anchor_off = self.anchor.saturating_sub(buf_start) as usize;
        let search_start = anchor_off.saturating_sub(EDGE_SEARCH);
        let search_end = (anchor_off + EDGE_SEARCH).min(buf.len().saturating_sub(2));
        if search_end <= search_start + 8 {
            return self.anchor;
        }
        // Estimate sync-tone amplitude from the pure-sync region before the edge.
        let amp_start = search_start.saturating_sub(128);
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for &x in &buf[amp_start..search_start] {
            sum_sq += (x as f64) * (x as f64);
            count += 1;
        }
        let amp = if count > 0 {
            (sum_sq / count as f64).sqrt().max(1e-6)
        } else {
            1e-3
        };
        let w = 2.0 * std::f64::consts::PI * self.sync_hz / fs;
        let c_sync = w.cos();
        let thresh = amp * 0.008;
        // First sample where the 3-sample sinusoid recurrence deviates from
        // the constant sync tone marks the sync/pixel boundary.
        let mut edge = anchor_off;
        for n in search_start + 1..search_end {
            let pred = 2.0 * c_sync * buf[n] as f64 - buf[n - 1] as f64;
            let err = (buf[n + 1] as f64 - pred).abs();
            if err > thresh {
                edge = n + 1;
                break;
            }
        }
        if edge + ALIGN_PIXELS * 6 + 1 >= buf.len() {
            return buf_start + edge as u64;
        }
        // Refine to the exact sample grid (pixels are 6 samples at 12 kHz)
        // by minimising the sinusoid recurrence residual over the first few
        // pixels.
        let mut best_off = 0isize;
        let mut best_score = f64::INFINITY;
        for off in -6isize..=6 {
            let s = (edge as isize + off).max(1) as usize;
            if s + ALIGN_PIXELS * 6 + 1 >= buf.len() {
                continue;
            }
            let mut score = 0.0f64;
            for p in 0..ALIGN_PIXELS {
                let x = &buf[s + p * 6..s + p * 6 + 6];
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for n in 1..5 {
                    let xc = x[n] as f64;
                    num += xc * (x[n - 1] as f64 + x[n + 1] as f64);
                    den += xc * xc;
                }
                if den > 1e-12 {
                    let c = num / (2.0 * den);
                    for n in 1..5 {
                        let pred = 2.0 * c * x[n] as f64 - x[n - 1] as f64;
                        let e = x[n + 1] as f64 - pred;
                        score += e * e / den;
                    }
                }
            }
            if score < best_score - 1e-9
                || ((score - best_score).abs() <= 1e-9 && off.abs() < best_off.abs())
            {
                best_score = score;
                best_off = off;
            }
        }
        let grid = (edge as isize + best_off).max(1) as u64;
        buf_start + grid
    }

    fn process_sample(&mut self, sample: f32) {
        self.pixel_samples.push(sample as f64);
        if self.pixel_samples.len() < self.pixel_len {
            return;
        }
        let x = &self.pixel_samples;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        if x.len() >= 6 {
            for n in 1..x.len() - 1 {
                num += x[n] * (x[n - 1] + x[n + 1]);
                den += x[n] * x[n];
            }
        }
        let freq_offset = if den > 1e-12 {
            let c = (num / (2.0 * den)).clamp(-1.0, 1.0);
            let w = c.acos();
            let freq = w * IFKP_AUDIO_RATE / (2.0 * std::f64::consts::PI);
            freq - self.center_hz
        } else {
            0.0
        };
        self.pixel_samples.clear();
        let byte = ((freq_offset * 256.0 / self.width_bw + 128.0).round()).clamp(0.0, 255.0) as u8;
        if self.color {
            let idx = self.pixel_index;
            if idx < self.width * self.height * 3 {
                let row = idx / (self.width * 3);
                let rem = idx % (self.width * 3);
                let plane = rem / self.width;
                let col = rem % self.width;
                let dst = 3 * (col + row * self.width) + plane;
                if dst < self.rgb.len() {
                    self.rgb[dst] = byte;
                }
            }
        } else {
            let idx = self.pixel_index;
            if idx < self.width * self.height {
                let dst = idx * 3;
                if dst + 2 < self.rgb.len() {
                    self.rgb[dst] = byte;
                    self.rgb[dst + 1] = byte;
                    self.rgb[dst + 2] = byte;
                }
            }
        }
        self.pixel_index += 1;
        let total = self.width * self.height * if self.color { 3 } else { 1 };
        if self.pixel_index >= total {
            self.finished = true;
        }
    }
}
fn ifkp_image_spec(ch: char) -> Option<(usize, usize, bool)> {
    match ch {
        'A' | 'T' => Some((59, 74, true)),
        't' => Some((59, 74, false)),
        'S' => Some((160, 120, true)),
        's' => Some((160, 120, false)),
        'L' => Some((320, 240, true)),
        'l' => Some((320, 240, false)),
        'V' => Some((640, 480, true)),
        'v' => Some((640, 480, false)),
        'F' => Some((640, 480, false)),
        'P' => Some((240, 300, true)),
        'p' => Some((240, 300, false)),
        'M' => Some((120, 150, true)),
        'm' => Some((120, 150, false)),
        _ => None,
    }
}

/// Encode text into IFKP tone indices (0..32), appending a space to delimit
/// the final decoded character.
pub fn encode_ifkp_symbols(text: &[u8]) -> Vec<u8> {
    let mut tones = Vec::new();
    let mut prev_tone = 0usize;
    let mut send_symbol = |sym: u8| {
        let tone = (prev_tone + sym as usize + 1) % NUMTONES;
        prev_tone = tone;
        tones.push(tone as u8);
    };
    for &byte in text {
        let code = IFKP_VARICODE[byte as usize];
        send_symbol(code[0]);
        if code[1] > 28 {
            send_symbol(code[1]);
        }
    }
    // Space delimits the final character and is harmless for idle text.
    send_symbol(IFKP_VARICODE[b' ' as usize][0]);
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
            ratio: input_rate / IFKP_AUDIO_RATE,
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

pub struct IfkpDecoder {
    config: IfkpConfig,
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
    pic_hist: String,
    image: Option<ImageRx>,
    image_queue: Vec<IfkpImage>,
    preview: Option<IfkpImage>,
}

impl IfkpDecoder {
    pub fn new(sample_rate: f64, config: &IfkpConfig) -> Self {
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
            pic_hist: String::new(),
            image: None,
            image_queue: Vec::new(),
            preview: None,
        }
    }

    fn try_acquire(&mut self) -> bool {
        let symlen = SYMBOL_LEN;
        let fft_len = (symlen * 2).next_power_of_two();
        let slice_step = symlen / SLICES_PER_SYMBOL;
        let acq_len = ACQ_SYMBOLS * symlen;
        if self.buf.len() < acq_len {
            return false;
        }
        let n_slices = (acq_len - symlen) / slice_step + 1;
        let bin_hz = IFKP_AUDIO_RATE / fft_len as f64;
        let spacing_bins_f = TONE_SPACING_HZ / bin_hz;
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

    fn emit_char(&mut self, c: u8, time_s: f64, out: &mut Vec<IfkpMessage>) {
        match c {
            10 | 13 => {
                if !self.line.is_empty() {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    if !text.trim().is_empty() {
                        out.push(IfkpMessage {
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
                    out.push(IfkpMessage {
                        time_s: start,
                        text,
                    });
                }
            }
            _ => {}
        }
    }

    /// Return any IFKP images completed since the last call.
    pub fn take_images(&mut self) -> Vec<IfkpImage> {
        std::mem::take(&mut self.image_queue)
    }

    /// Return the latest partial image snapshot while an IFKP picture is
    /// being received (live preview), if a new preview threshold was crossed.
    pub fn take_preview(&mut self) -> Option<IfkpImage> {
        self.preview.take()
    }

    fn feed_pic_char(&mut self, ch: char, sample_start: u64) {
        if !ch.is_ascii() {
            return;
        }
        self.pic_hist.push(ch);
        if self.pic_hist.len() > 5 {
            let cut = self.pic_hist.len() - 5;
            self.pic_hist.drain(..cut);
        }
        if self.pic_hist.len() == 5 && self.pic_hist.starts_with("pic%") {
            let mode = self.pic_hist.chars().nth(4).unwrap_or(' ');
            if let Some((width, height, color)) = ifkp_image_spec(mode) {
                let symlen = SYMBOL_LEN as u64;
                // The image begins after the header's final symbol, one idle
                // symbol, and the 7 half-symbol sync tone (3.5 symbols).
                let anchor = sample_start + 11 * symlen / 2;
                let time_s = anchor as f64 / IFKP_AUDIO_RATE;
                self.image = Some(ImageRx::new(
                    mode,
                    width,
                    height,
                    color,
                    time_s,
                    anchor,
                    self.config.center_hz,
                ));
                self.pic_hist.clear();
                // The image command is protocol framing, not message text.
                self.line.clear();
                self.line_start = None;
            }
        }
    }

    fn process_symbol(&mut self, window: &[f32], sample_start: u64, out: &mut Vec<IfkpMessage>) {
        let Some(lock) = self.lock else {
            return;
        };
        let symlen = SYMBOL_LEN;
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
        let time_s = sample_start as f64 / IFKP_AUDIO_RATE;
        if delta >= 1 {
            let nibble = (delta - 1) as u8;
            let prev_nibble = self.prev_nibble;
            let ch: i16 = if prev_nibble < 29 {
                if nibble < 29 {
                    IFKP_VARIDECODE[prev_nibble as usize]
                } else if nibble < 32 {
                    IFKP_VARIDECODE[(prev_nibble as usize) * 32 + nibble as usize]
                } else {
                    -1
                }
            } else {
                -1
            };
            if ch > 0 {
                // Single-nibble characters are only emitted once the next
                // symbol supplies a nibble; their own symbol was the previous
                // one, so image anchoring must not use the current sample.
                let char_start = if prev_nibble < 29 && nibble < 29 {
                    sample_start.saturating_sub(symlen as u64)
                } else {
                    sample_start
                };
                self.emit_char(ch as u8, time_s, out);
                self.feed_pic_char(ch as u8 as char, char_start);
            }
            self.prev_nibble = nibble;
        }
        let idle_timeout = (15.0 * symlen as f64 / IFKP_AUDIO_RATE).max(1.5);
        if !self.line.is_empty() && time_s - self.last_char_time > idle_timeout {
            let text = std::mem::take(&mut self.line);
            let start = self.line_start.take().unwrap_or(time_s);
            if !text.trim().is_empty() {
                out.push(IfkpMessage {
                    time_s: start,
                    text,
                });
            }
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<IfkpMessage> {
        let mut out = Vec::new();
        let converted = self.resampler.push(samples);
        self.buf.extend_from_slice(&converted);
        let symlen = SYMBOL_LEN;
        let acq_len = ACQ_SYMBOLS * symlen;
        // A completed image can be followed immediately by text in the same
        // buffer, so loop back and let the text receiver use the remaining
        // samples instead of discarding them with the image.
        'outer: loop {
            if self.image.is_none() {
                if self.lock.is_none() {
                    while self.buf.len() >= acq_len {
                        if self.try_acquire() {
                            break;
                        }
                    }
                }
                if self.lock.is_some() {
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
                        if self.image.is_some() {
                            break;
                        }
                    }
                    let drop_to = self.next_symbol.saturating_sub(self.buf_base);
                    if drop_to > 0 {
                        let drop = (drop_to as usize).min(self.buf.len());
                        self.buf.drain(..drop);
                        self.buf_base += drop as u64;
                    }
                }
            }
            // Image receiver: process raw 12 kHz samples on the known pixel grid.
            let Some(img) = self.image.as_mut() else {
                break 'outer;
            };
            if !img.aligned {
                const EDGE_SEARCH: u64 = 192;
                let needed = img.anchor + EDGE_SEARCH + (12 * 6) as u64 + 2;
                let have = self.buf_base + self.buf.len() as u64;
                if have < needed {
                    break 'outer;
                }
                let start_abs = img.anchor.saturating_sub(EDGE_SEARCH + 128);
                let a = start_abs.saturating_sub(self.buf_base) as usize;
                let b = (needed - self.buf_base) as usize;
                if b <= self.buf.len() && a < b {
                    let grid = img.find_alignment(&self.buf[a..b], self.buf_base + a as u64);
                    img.next_sample = grid;
                    img.time_s = grid as f64 / IFKP_AUDIO_RATE;
                    img.aligned = true;
                } else {
                    break 'outer;
                }
            }
            loop {
                if img.finished {
                    break;
                }
                let have = self.buf_base + self.buf.len() as u64;
                if img.next_sample >= have {
                    break;
                }
                if img.next_sample < self.buf_base {
                    // Should not happen, but skip lost samples.
                    img.next_sample = self.buf_base;
                    break;
                }
                let off = (img.next_sample - self.buf_base) as usize;
                let sample = self.buf[off];
                img.next_sample += 1;
                img.process_sample(sample);
            }
            let finished = img.finished;
            let consumed = img
                .next_sample
                .saturating_sub(self.buf_base)
                .min(self.buf.len() as u64);
            let drop = consumed as usize;
            if drop > 0 {
                self.buf.drain(..drop);
                self.buf_base += drop as u64;
            }
            let mut preview = None;
            if !finished {
                let row_span = img.width * if img.color { 3 } else { 1 };
                let rows_done = (img.pixel_index / row_span).min(img.height);
                if rows_done >= img.last_preview_row + PREVIEW_EVERY_ROWS {
                    img.last_preview_row = rows_done;
                    preview = Some(IfkpImage {
                        time_s: img.time_s,
                        mode: img.mode,
                        width: img.width,
                        height: img.height,
                        color: img.color,
                        rgb: img.rgb.clone(),
                        complete: false,
                        rows_done,
                    });
                }
            }
            if finished {
                let img = self.image.take().unwrap();
                let rows_done = img.height;
                self.image_queue.push(IfkpImage {
                    time_s: img.time_s,
                    mode: img.mode,
                    width: img.width,
                    height: img.height,
                    color: img.color,
                    rgb: img.rgb,
                    complete: true,
                    rows_done,
                });
                self.lock = None;
                self.pic_hist.clear();
                // Text that follows an image starts a fresh incremental
                // stream, so do not carry the pre-image tone/nibble state.
                self.prev_tone = 0;
                self.prev_nibble = 0;
                continue 'outer;
            }
            if let Some(preview) = preview {
                self.preview = Some(preview);
            }
            break 'outer;
        }
        out
    }

    pub fn flush(&mut self) -> Vec<IfkpMessage> {
        let mut out = Vec::new();
        if !self.line.is_empty() && !self.line.trim().is_empty() {
            let text = std::mem::take(&mut self.line);
            let time_s = self.line_start.take().unwrap_or(0.0);
            out.push(IfkpMessage { time_s, text });
        }
        if let Some(img) = self.image.take() {
            let row_span = img.width * if img.color { 3 } else { 1 };
            let rows_done = (img.pixel_index / row_span).min(img.height);
            if rows_done > 0 {
                self.image_queue.push(IfkpImage {
                    time_s: img.time_s,
                    mode: img.mode,
                    width: img.width,
                    height: img.height,
                    color: img.color,
                    rgb: img.rgb,
                    complete: false,
                    rows_done,
                });
            }
            self.preview = None;
            self.lock = None;
            self.pic_hist.clear();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(text: &[u8], config: &IfkpConfig, fs: f64, lead_samples: usize) -> Vec<f32> {
        let tones = encode_ifkp_symbols(text);
        let sep = SYMBOL_LEN;
        let scale = fs / IFKP_AUDIO_RATE;
        let sep = (sep as f64 * scale).round() as usize;
        let total = lead_samples + tones.len() * sep + 2048;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = config.center_hz + (tone as f64 - 16.0) * TONE_SPACING_HZ;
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
    fn decodes_synthetic_ifkp_colour_image() {
        let fs = IFKP_AUDIO_RATE;
        let (width, height) = (59usize, 74usize);
        let mut expected = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let base = 3 * (col + row * width);
                expected[base] = ((row * 3 + col) % 256) as u8;
                expected[base + 1] = ((col * 4 + 17) % 256) as u8;
                expected[base + 2] = ((row * 2 + col * 2 + 90) % 256) as u8;
            }
        }
        let bw = NUMTONES as f64 * TONE_SPACING_HZ;
        let center = IfkpConfig::default().center_hz;
        let mut audio: Vec<f32> = Vec::new();
        let mut phase = 0.0f64;
        let mut prev_tone = 0usize;
        let mut send_sym = |audio: &mut Vec<f32>, sym: u8| {
            let tone = (prev_tone + sym as usize + 1) % NUMTONES;
            prev_tone = tone;
            let freq = center + (tone as f64 - 16.0) * TONE_SPACING_HZ;
            for _ in 0..SYMBOL_LEN {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                if phase > 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        };
        for _ in 0..30 {
            send_sym(&mut audio, 0);
        }
        for byte in b"pic%T" {
            let code = super::tables::IFKP_VARICODE[*byte as usize];
            send_sym(&mut audio, code[0]);
            if code[1] > 28 {
                send_sym(&mut audio, code[1]);
            }
        }
        send_sym(&mut audio, 0); // idle flush character
        let sync_freq = center - 0.6 * bw;
        for _ in 0..(7 * SYMBOL_LEN / 2 + 7) {
            phase += 2.0 * std::f64::consts::PI * sync_freq / fs;
            if phase > 2.0 * std::f64::consts::PI {
                phase -= 2.0 * std::f64::consts::PI;
            }
            audio.push((phase.sin() * 0.3) as f32);
        }
        let pixel_samples = (fs / 2000.0).round() as usize;
        // Transmission order: row, colour plane, column.
        for row in 0..height {
            for plane in 0..3 {
                for col in 0..width {
                    let byte = expected[3 * (col + row * width) + plane];
                    let freq = center + (byte as f64 - 128.0) * bw / 256.0;
                    for _ in 0..pixel_samples {
                        phase += 2.0 * std::f64::consts::PI * freq / fs;
                        if phase > 2.0 * std::f64::consts::PI {
                            phase -= 2.0 * std::f64::consts::PI;
                        }
                        audio.push((phase.sin() * 0.3) as f32);
                    }
                }
            }
        }
        // Text immediately after the image must not be dropped with the
        // image's buffered samples and must decode with fresh tone state.
        let mut tail_prev = 0usize;
        let mut send_tail = |audio: &mut Vec<f32>, sym: u8| {
            let tone = (tail_prev + sym as usize + 1) % NUMTONES;
            tail_prev = tone;
            let freq = center + (tone as f64 - 16.0) * TONE_SPACING_HZ;
            for _ in 0..SYMBOL_LEN {
                phase += 2.0 * std::f64::consts::PI * freq / fs;
                if phase > 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        };
        for byte in b"trailing text after image" {
            let code = super::tables::IFKP_VARICODE[*byte as usize];
            send_tail(&mut audio, code[0]);
            if code[1] > 28 {
                send_tail(&mut audio, code[1]);
            }
        }
        send_tail(&mut audio, 0);
        audio.extend(std::iter::repeat_n(0.0f32, 512));
        let config = IfkpConfig::default();
        let mut decoder = IfkpDecoder::new(fs, &config);
        let mut messages = Vec::new();
        let mut previews = 0usize;
        for chunk in audio.chunks(512) {
            messages.extend(decoder.push(chunk));
            if let Some(p) = decoder.take_preview() {
                assert!(!p.complete);
                assert!(p.rows_done > 0 && p.rows_done < height);
                assert_eq!(p.rgb.len(), width * height * 3);
                previews += 1;
            }
        }
        messages.extend(decoder.flush());
        let trailing: String = messages
            .iter()
            .map(|m| m.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            trailing.contains("trailing text after image"),
            "post-image text lost: {messages:?}"
        );
        assert!(
            previews >= 2,
            "expected live preview snapshots, got {previews}"
        );
        let images = decoder.take_images();
        assert_eq!(
            images.len(),
            1,
            "decoded images: {} messages: {}",
            images.len(),
            messages.len()
        );
        let img = &images[0];
        assert!(img.complete);
        assert_eq!(img.rows_done, height);
        assert_eq!(img.mode, 'T');
        assert_eq!((img.width, img.height), (width, height));
        assert!(img.color);
        let errs = img
            .rgb
            .iter()
            .zip(expected.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            errs * 100 < img.rgb.len(),
            "image pixel mismatches {errs}/{}",
            img.rgb.len()
        );
    }

    #[test]
    fn decodes_lowercase_ifkp_image_and_strips_header() {
        let fs = IFKP_AUDIO_RATE;
        let config = IfkpConfig::default();
        let center = config.center_hz;
        let (width, height, _) = ifkp_image_spec('t').expect("mode spec");
        let bw = NUMTONES as f64 * TONE_SPACING_HZ;
        let mut audio: Vec<f32> = Vec::new();
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut prev_tone = 0usize;
        let mut send_sym = |audio: &mut Vec<f32>, sym: u8| {
            let tone = (prev_tone + sym as usize + 1) % NUMTONES;
            prev_tone = tone;
            let freq = center + (tone as f64 - 16.0) * TONE_SPACING_HZ;
            for _ in 0..SYMBOL_LEN {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        };
        for _ in 0..30 {
            send_sym(&mut audio, 0);
        }
        for byte in b"pic%t" {
            let code = super::tables::IFKP_VARICODE[*byte as usize];
            send_sym(&mut audio, code[0]);
            if code[1] > 28 {
                send_sym(&mut audio, code[1]);
            }
        }
        send_sym(&mut audio, 0);
        let sync_freq = center - 0.6 * bw;
        for _ in 0..(7 * SYMBOL_LEN / 2 + 7) {
            phase += two_pi * sync_freq / fs;
            if phase > two_pi {
                phase -= two_pi;
            }
            audio.push((phase.sin() * 0.3) as f32);
        }
        let pixel_samples = (fs / 2000.0).round() as usize;
        for _ in 0..(width * height) {
            let freq = center + (180.0 - 128.0) * bw / 256.0;
            for _ in 0..pixel_samples {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        }
        let mut tail_prev = 0usize;
        let mut send_tail = |audio: &mut Vec<f32>, sym: u8| {
            let tone = (tail_prev + sym as usize + 1) % NUMTONES;
            tail_prev = tone;
            let freq = center + (tone as f64 - 16.0) * TONE_SPACING_HZ;
            for _ in 0..SYMBOL_LEN {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio.push((phase.sin() * 0.3) as f32);
            }
        };
        for byte in b"tail after image" {
            let code = super::tables::IFKP_VARICODE[*byte as usize];
            send_tail(&mut audio, code[0]);
            if code[1] > 28 {
                send_tail(&mut audio, code[1]);
            }
        }
        send_tail(&mut audio, 0);
        audio.extend(std::iter::repeat_n(0.0f32, 512));
        let mut decoder = IfkpDecoder::new(fs, &config);
        let mut messages = Vec::new();
        for chunk in audio.chunks(512) {
            messages.extend(decoder.push(chunk));
        }
        messages.extend(decoder.flush());
        let images = decoder.take_images();
        assert_eq!(images.len(), 1, "messages: {messages:?}");
        let img = &images[0];
        assert!(img.complete);
        assert_eq!(img.mode, 't');
        assert_eq!((img.width, img.height, img.color), (width, height, false));
        let mid = ((height / 2) * width + width / 2) * 3;
        assert!(
            (i32::from(img.rgb[mid]) - 180).abs() <= 12,
            "pixel got {}",
            img.rgb[mid]
        );
        let joined: String = messages
            .iter()
            .map(|m| m.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains("tail after image"),
            "tail text lost: {messages:?}"
        );
        assert!(
            !joined.contains("pic%"),
            "image header leaked: {messages:?}"
        );
    }

    #[test]
    fn decodes_synthetic_ifkp_text() {
        for (center, fs) in [(1500.0f64, IFKP_AUDIO_RATE), (1500.0, 48_000.0)] {
            let config = IfkpConfig {
                center_hz: center,
                ..IfkpConfig::default()
            };
            let audio = synth(b"cq de k1abc\n", &config, fs, 2048);
            let mut decoder = IfkpDecoder::new(fs, &config);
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
                "center {center} fs {fs} decoded: {messages:?}"
            );
        }
    }
}
