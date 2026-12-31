//! DominoEX (incremental frequency keying, no-FEC) decoder and encoder.
//!
//! DominoEX uses 18 tones spaced 15.625 Hz (~281 Hz wide). Each symbol is
//! transmitted as a tone step of `2 + nibble` (modulo 18) from the previous
//! tone, so the modulation is differential/incremental. Characters are coded
//! with the DominoEX primary varicode (one to three 4-bit nibbles, where
//! continuation nibbles have the 0x8 bit set). DominoEX16 uses 512-sample
//! symbols at 8 kHz (15.625 baud); DominoEX8 uses 1024-sample symbols
//! (7.8125 baud, tone spacing two bins of the native symbol FFT).

#[path = "dominoex_tables.rs"]
mod tables;
use crate::ft8::fft;
use tables::{DOMINO_VARICODE, DOMINO_VARIDECODE};

pub const DOMINOEX_AUDIO_RATE: f64 = 8_000.0;
const NUMTONES: usize = 18;
const SLICES_PER_SYMBOL: usize = 8;
const ACQ_SYMBOLS: usize = 16;
const MAX_VARICODE_LEN: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DominoexVariant {
    Dominoex16,
    Dominoex5,
    Dominoex8,
    Dominoex4,
    Dominoex11,
    Dominoex22,
    Dominoex44,
    Dominoex88,
    DominoexMicro,
}

impl DominoexVariant {
    pub fn symbol_len(self) -> usize {
        match self {
            Self::Dominoex16 => 512,
            Self::Dominoex5 => 2048,
            Self::Dominoex8 | Self::Dominoex11 => 1024,
            Self::Dominoex4 => 2048,
            Self::Dominoex22 => 512,
            Self::Dominoex44 => 256,
            Self::Dominoex88 => 128,
            Self::DominoexMicro => 4000,
        }
    }

    pub fn double_spaced(self) -> usize {
        match self {
            Self::Dominoex8 | Self::Dominoex4 | Self::Dominoex5 | Self::Dominoex44 => 2,
            _ => 1,
        }
    }

    pub fn audio_rate(self) -> f64 {
        match self {
            Self::Dominoex5
            | Self::Dominoex11
            | Self::Dominoex22
            | Self::Dominoex44
            | Self::Dominoex88 => 11_025.0,
            _ => DOMINOEX_AUDIO_RATE,
        }
    }

    pub fn symbol_rate(self) -> f64 {
        self.audio_rate() / self.symbol_len() as f64
    }

    pub fn tone_spacing_hz(self) -> f64 {
        self.audio_rate() * self.double_spaced() as f64 / self.symbol_len() as f64
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dominoex16 => "DominoEX16",
            Self::Dominoex5 => "DominoEX5",
            Self::Dominoex8 => "DominoEX8",
            Self::Dominoex4 => "DominoEX4",
            Self::Dominoex11 => "DominoEX11",
            Self::Dominoex22 => "DominoEX22",
            Self::Dominoex44 => "DominoEX44",
            Self::Dominoex88 => "DominoEX88",
            Self::DominoexMicro => "DominoEX Micro",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DominoexConfig {
    /// Audio frequency of the centre of the 18-tone grid (Hz).
    pub center_hz: f64,
    /// Frequency acquisition search half-width in half-tone bins.
    pub freq_margin_bins: i32,
    pub variant: DominoexVariant,
}

impl Default for DominoexConfig {
    fn default() -> Self {
        Self {
            center_hz: 1000.0,
            freq_margin_bins: 16,
            variant: DominoexVariant::Dominoex16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DominoexMessage {
    pub time_s: f64,
    pub text: String,
}

/// Encode text into DominoEX tone indices (0..17), appending idle NUL
/// characters to delimit the final character.
pub fn encode_dominoex_symbols(text: &[u8], variant: DominoexVariant) -> Vec<u8> {
    let _ = variant;
    let mut tones = Vec::new();
    let mut prev_tone = 0usize;
    let mut send_symbol = |sym: u8| {
        let tone = (prev_tone + 2 + sym as usize) % NUMTONES;
        prev_tone = tone;
        tones.push(tone as u8);
    };
    let mut send_char = |byte: u8| {
        let code = DOMINO_VARICODE[byte as usize];
        send_symbol(code[0]);
        for &c in &code[1..] {
            if c & 0x8 != 0 {
                send_symbol(c);
            } else {
                break;
            }
        }
    };
    for &byte in text {
        send_char(byte);
    }
    for _ in 0..8 {
        send_char(0);
    }
    tones
}

struct StreamResampler {
    ratio: f64,
    raw: Vec<f32>,
    raw_base: u64,
    next_pos: f64,
}

impl StreamResampler {
    fn new(input_rate: f64, audio_rate: f64) -> Self {
        Self {
            ratio: input_rate / audio_rate,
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

pub struct DominoexDecoder {
    config: DominoexConfig,
    resampler: StreamResampler,
    buf: Vec<f32>,
    buf_base: u64,
    lock: Option<Lock>,
    next_symbol: u64,
    prev_tone: usize,
    symbolbuf: [u8; MAX_VARICODE_LEN],
    symcounter: usize,
    line: String,
    line_start: Option<f64>,
    last_char_time: f64,
}

impl DominoexDecoder {
    pub fn new(sample_rate: f64, config: &DominoexConfig) -> Self {
        Self {
            config: config.clone(),
            resampler: StreamResampler::new(sample_rate.max(4000.0), config.variant.audio_rate()),
            buf: Vec::new(),
            buf_base: 0,
            lock: None,
            next_symbol: 0,
            prev_tone: 0,
            symbolbuf: [0; MAX_VARICODE_LEN],
            symcounter: 0,
            line: String::new(),
            line_start: None,
            last_char_time: 0.0,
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
        let audio_rate = self.config.variant.audio_rate();
        let bin_hz = audio_rate / fft_len as f64;
        let spacing_bins_f = self.config.variant.tone_spacing_hz() / bin_hz;
        let center_bin_f = self.config.center_hz / bin_hz;
        let base0_f = center_bin_f - 8.5 * spacing_bins_f;
        let margin = self.config.freq_margin_bins.max(0);
        // Precompute a slice's spectra on demand for each timing phase.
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

    fn process_symbol(
        &mut self,
        window: &[f32],
        sample_start: u64,
        out: &mut Vec<DominoexMessage>,
    ) {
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
        let time_s = sample_start as f64 / self.config.variant.audio_rate();
        let idle_timeout = (15.0 * self.config.variant.symbol_len() as f64
            / self.config.variant.audio_rate())
        .max(1.5);
        if !self.line.is_empty() && time_s - self.last_char_time > idle_timeout {
            let text = std::mem::take(&mut self.line);
            let start = self.line_start.take().unwrap_or(time_s);
            if !text.trim().is_empty() {
                out.push(DominoexMessage {
                    time_s: start,
                    text,
                });
            }
        }
        let prev = self.prev_tone;
        self.prev_tone = tone;
        let delta = (tone + NUMTONES - prev) % NUMTONES;
        if delta < 2 {
            return;
        }
        let symbol = delta - 2;
        if symbol >= 16 {
            return;
        }
        let c = symbol as u8;
        if c & 0x8 == 0 {
            if self.symcounter > 0 && self.symcounter <= MAX_VARICODE_LEN {
                let mut sym = 0u32;
                for i in 0..self.symcounter {
                    sym |= (self.symbolbuf[i] as u32) << (4 * i);
                }
                let ch = DOMINO_VARIDECODE[(sym & 0xFFF) as usize];
                let time_s = sample_start as f64 / self.config.variant.audio_rate();
                if ch > 0 {
                    self.emit_char(ch as u8, time_s, out);
                }
            }
            self.symcounter = 0;
        }
        for i in (1..MAX_VARICODE_LEN).rev() {
            self.symbolbuf[i] = self.symbolbuf[i - 1];
        }
        self.symbolbuf[0] = c;
        self.symcounter = (self.symcounter + 1).min(MAX_VARICODE_LEN + 1);
    }

    fn emit_char(&mut self, c: u8, time_s: f64, out: &mut Vec<DominoexMessage>) {
        match c {
            b'\r' | b'\n' => {
                if !self.line.is_empty() {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    if !text.trim().is_empty() {
                        out.push(DominoexMessage {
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
                    out.push(DominoexMessage {
                        time_s: start,
                        text,
                    });
                }
            }
            _ => {}
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<DominoexMessage> {
        let mut out = Vec::new();
        let converted = self.resampler.push(samples);
        self.buf.extend_from_slice(&converted);
        let symlen = self.config.variant.symbol_len();
        let acq_len = ACQ_SYMBOLS * symlen;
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
            }
            let drop_to = self.next_symbol.saturating_sub(self.buf_base);
            if drop_to > 0 {
                let drop = (drop_to as usize).min(self.buf.len());
                self.buf.drain(..drop);
                self.buf_base += drop as u64;
            }
        }
        out
    }

    pub fn flush(&mut self) -> Vec<DominoexMessage> {
        let mut out = Vec::new();
        if !self.line.is_empty() && !self.line.trim().is_empty() {
            let text = std::mem::take(&mut self.line);
            let time_s = self.line_start.take().unwrap_or(0.0);
            out.push(DominoexMessage { time_s, text });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(text: &[u8], config: &DominoexConfig, fs: f64, lead_samples: usize) -> Vec<f32> {
        let tones = encode_dominoex_symbols(text, config.variant);
        let rate = config.variant.symbol_rate();
        let sep = (fs / rate).round() as usize;
        let total = lead_samples + tones.len() * sep + 1024;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let spacing = config.variant.tone_spacing_hz();
        for (k, &tone) in tones.iter().enumerate() {
            let freq = config.center_hz + (tone as f64 - 8.5) * spacing;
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
    fn idle_timeout_flushes_on_constant_idle_symbols() {
        let config = DominoexConfig::default();
        let fs = config.variant.audio_rate();
        let mut audio = synth(b"HELLO", &config, fs, 37);
        audio.extend(std::iter::repeat_n(0.0f32, (fs * 2.5) as usize));
        let mut decoder = DominoexDecoder::new(fs, &config);
        let mut messages = Vec::new();
        for chunk in audio.chunks(512) {
            messages.extend(decoder.push(chunk));
        }
        let joined: String = messages.iter().map(|m| m.text.as_str()).collect();
        assert!(
            joined.contains("HELLO"),
            "idle timeout did not flush before EOF: {messages:?}"
        );
    }

    #[test]
    fn decodes_synthetic_dominoex() {
        for variant in [
            DominoexVariant::Dominoex16,
            DominoexVariant::Dominoex5,
            DominoexVariant::Dominoex8,
            DominoexVariant::Dominoex4,
            DominoexVariant::Dominoex11,
            DominoexVariant::Dominoex22,
            DominoexVariant::Dominoex44,
            DominoexVariant::Dominoex88,
            DominoexVariant::DominoexMicro,
        ] {
            let config = DominoexConfig {
                variant,
                ..DominoexConfig::default()
            };
            let fs = variant.audio_rate();
            let audio = synth(b"CQ DE K1ABC\r", &config, fs, 37);
            let mut decoder = DominoexDecoder::new(fs, &config);
            let mut messages = Vec::new();
            for chunk in audio.chunks(512) {
                messages.extend(decoder.push(chunk));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("CQ DE K1ABC"),
                "{variant:?} decoded: {messages:?}"
            );
        }
    }
}
