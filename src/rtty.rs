//! Streaming RTTY (ITA2) decoder for audio from an SSB receiver.
//!
//! RTTY is asynchronous 5-bit Baudot/ITA2 FSK: a space start bit, five data
//! bits (least significant first), and a mark stop bit, with the mark and
//! space audio tones 170 Hz apart (2125 Hz and 2295 Hz by default).  Two
//! quadrature tone detectors feed an adaptive slicer; each character is
//! re-synchronised on the mark-to-space start edge, so clock drift does not
//! accumulate beyond a single character.

use crate::afsk::Biquad;

#[derive(Clone, Debug)]
pub struct RttyConfig {
    /// Mark (binary 1, idle/stop) audio frequency in Hz.
    pub mark_hz: f64,
    /// Space (binary 0, start) audio frequency in Hz.
    pub space_hz: f64,
    /// Symbol rate in baud.
    pub baud: f64,
    /// Decode 7-bit ASCII characters (LSB first) instead of 5-bit ITA2.
    pub ascii: bool,
}

impl Default for RttyConfig {
    fn default() -> Self {
        Self {
            mark_hz: 2125.0,
            space_hz: 2295.0,
            baud: 45.45,
            ascii: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RttyMessage {
    /// Seconds from the start of the stream to where the line began.
    pub time_s: f64,
    pub text: String,
}

/// ITA2 letters table (shift state 0) indexed by 5-bit code.
const ITA2_LETTERS: [char; 32] = [
    '\0', 'E', '\n', 'A', ' ', 'S', 'I', 'U', '\r', 'D', 'R', 'J', 'N', 'F', 'C', 'K', 'T', 'Z',
    'L', 'W', 'H', 'Y', 'P', 'Q', 'O', 'B', 'G', '\0', 'M', 'X', 'V', '\0',
];

/// ITA2 figures table (shift state 1).
const ITA2_FIGURES: [char; 32] = [
    '\0', '3', '\n', '-', ' ', '\'', '8', '7', '\r', '$', '4', '\0', ',', '!', ':', '(', '5', '"',
    ')', '2', '#', '6', '0', '1', '9', '?', '&', '\0', '.', '/', ';', '\0',
];

const ITA2_FIGS: u8 = 0x1B;
const ITA2_LTRS: u8 = 0x1F;

struct ToneDetector {
    osc: (f32, f32),
    rot: (f32, f32),
    count: u32,
    i: [Biquad; 2],
    q: [Biquad; 2],
}

impl ToneDetector {
    fn new(sample_rate: f64, hz: f64, cutoff_hz: f64) -> Self {
        let w = -2.0 * std::f64::consts::PI * hz / sample_rate;
        let lp = || {
            [
                Biquad::lowpass(sample_rate, cutoff_hz, 0.707),
                Biquad::lowpass(sample_rate, cutoff_hz, 0.707),
            ]
        };
        Self {
            osc: (1.0, 0.0),
            rot: (w.cos() as f32, w.sin() as f32),
            count: 0,
            i: lp(),
            q: lp(),
        }
    }

    #[inline]
    fn power(&mut self, sample: f32) -> f32 {
        let i = sample * self.osc.0;
        let q = sample * self.osc.1;
        let next = (
            self.osc.0 * self.rot.0 - self.osc.1 * self.rot.1,
            self.osc.0 * self.rot.1 + self.osc.1 * self.rot.0,
        );
        self.osc = next;
        self.count += 1;
        if self.count >= 4096 {
            self.count = 0;
            let norm = (self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1).sqrt();
            if norm > 1e-12 {
                self.osc.0 /= norm;
                self.osc.1 /= norm;
            }
        }
        let mut yi = i;
        let mut yq = q;
        for stage in &mut self.i {
            yi = stage.process(yi);
        }
        for stage in &mut self.q {
            yq = stage.process(yq);
        }
        yi * yi + yq * yq
    }
}

struct RxChar {
    start: f64,
    next_k: usize,
    bits: u8,
}

pub struct RttyDecoder {
    sample_rate: f64,
    config: RttyConfig,
    mark: ToneDetector,
    space: ToneDetector,
    peak: f32,
    level: bool,
    armed: bool,
    pending_start: Option<f64>,
    rx: Option<RxChar>,
    total_samples: u64,
    figures: bool,
    line: String,
    line_start: Option<f64>,
    last_char_sample: u64,
    chars_decoded: u64,
    framing_errors: u64,
}

impl RttyDecoder {
    pub fn new(sample_rate: f64, config: &RttyConfig) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let baud = config.baud.max(10.0);
        let cutoff = (baud * 1.6).clamp(40.0, sample_rate * 0.2);
        Self {
            sample_rate,
            config: config.clone(),
            mark: ToneDetector::new(sample_rate, config.mark_hz, cutoff),
            space: ToneDetector::new(sample_rate, config.space_hz, cutoff),
            peak: 0.0,
            level: true,
            armed: true,
            pending_start: None,
            rx: None,
            total_samples: 0,
            figures: false,
            line: String::new(),
            line_start: None,
            last_char_sample: 0,
            chars_decoded: 0,
            framing_errors: 0,
        }
    }

    pub fn framing_errors(&self) -> u64 {
        self.framing_errors
    }

    /// Feed audio at the decoder's sample rate; returns any completed lines.
    pub fn push(&mut self, samples: &[f32]) -> Vec<RttyMessage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let bit_samples = fs / self.config.baud.max(10.0);
        let idle_gap = (fs * 1.5) as u64;
        let start_confirm = (bit_samples * 0.5).max(1.0);
        let data_bits = if self.config.ascii { 7usize } else { 5usize };
        for &sample in samples {
            let pm = self.mark.power(sample);
            let ps = self.space.power(sample);
            let soft = pm - ps;
            let magnitude = soft.abs();
            if magnitude > self.peak {
                self.peak += (magnitude - self.peak) * 0.05;
            } else {
                self.peak += (magnitude - self.peak) * (1.0 / (fs * 0.5)) as f32;
            }
            let threshold = self.peak * 0.2;
            let previous_level = self.level;
            if soft > threshold {
                self.level = true;
            } else if soft < -threshold {
                self.level = false;
            }
            let n = self.total_samples;
            self.total_samples += 1;

            if let Some(rx) = self.rx.as_mut() {
                let k = rx.next_k;
                let center = rx.start + (1.5 + k as f64) * bit_samples;
                if n as f64 >= center {
                    if k < data_bits {
                        if self.level {
                            rx.bits |= 1 << k;
                        }
                        rx.next_k += 1;
                    } else if self.config.ascii && k == data_bits {
                        // Standard ASCII RTTY is 7E2: one even-parity bit
                        // follows the seven data bits.  Skip it (accepting
                        // 7N2 too) and check the stop bit one bit later.
                        rx.next_k += 1;
                    } else {
                        // Stop bit: must be mark.
                        let stop_ok = self.level;
                        let bits = rx.bits;
                        let start_sample = rx.start;
                        self.rx = None;
                        if stop_ok {
                            self.armed = true;
                            self.handle_char(bits, start_sample, &mut out);
                        } else {
                            self.framing_errors += 1;
                            self.armed = false;
                        }
                    }
                }
            } else if let Some(start) = self.pending_start {
                if self.level {
                    // The line returned to mark before the start bit was
                    // confirmed: this was an onset/filter transient.
                    self.pending_start = None;
                    self.armed = true;
                } else if n as f64 - start >= start_confirm {
                    self.pending_start = None;
                    self.armed = false;
                    self.rx = Some(RxChar {
                        start,
                        next_k: 0,
                        bits: 0,
                    });
                }
            } else {
                if !self.armed && self.level {
                    self.armed = true;
                }
                if self.armed && previous_level && !self.level {
                    // Mark-to-space transition; qualify it as a real start
                    // bit before starting character timing.
                    self.armed = false;
                    self.pending_start = Some(n as f64);
                }
            }

            // Flush a line after a long idle so a transmission without a
            // trailing newline is still reported.
            if !self.line.is_empty() && n.saturating_sub(self.last_char_sample) >= idle_gap {
                self.flush_line(&mut out);
            }
        }
        out
    }

    fn handle_char(&mut self, bits: u8, start_sample: f64, out: &mut Vec<RttyMessage>) {
        self.chars_decoded += 1;
        self.last_char_sample = self.total_samples;
        if self.config.ascii {
            let code = bits & 0x7F;
            if code == 0 {
                return;
            }
            let ch = code as char;
            if ch == '\r' || ch == '\n' {
                if !self.line.is_empty() {
                    self.flush_line(out);
                }
                return;
            }
            if !(' '..='~').contains(&ch) {
                return;
            }
            if self.line_start.is_none() {
                self.line_start = Some(start_sample / self.sample_rate);
            }
            self.line.push(ch);
            return;
        }
        let code = bits & 0x1F;
        if code == ITA2_FIGS {
            self.figures = true;
            return;
        }
        if code == ITA2_LTRS {
            self.figures = false;
            return;
        }
        let ch = if self.figures {
            ITA2_FIGURES[code as usize]
        } else {
            ITA2_LETTERS[code as usize]
        };
        if ch == '\0' {
            return;
        }
        if ch == '\r' || ch == '\n' {
            if !self.line.is_empty() {
                self.flush_line(out);
            }
            return;
        }
        if self.line_start.is_none() {
            self.line_start = Some(start_sample / self.sample_rate);
        }
        self.line.push(ch);
    }

    fn flush_line(&mut self, out: &mut Vec<RttyMessage>) {
        let text = self.line.trim().to_owned();
        let time_s = self
            .line_start
            .take()
            .unwrap_or(self.total_samples as f64 / self.sample_rate);
        self.line.clear();
        if !text.is_empty() {
            out.push(RttyMessage { time_s, text });
        }
    }

    /// Flush any pending line at the end of a stream.
    pub fn flush(&mut self) -> Vec<RttyMessage> {
        let mut out = Vec::new();
        self.flush_line(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_ita2(text: &str) -> Vec<(bool, u8)> {
        // Returns (is_start_stop_marker? no: (true means data word)) — each
        // entry is a 5-bit character code; shifts are inserted as needed.
        let mut out = Vec::new();
        let mut figures = false;
        for ch in text.chars() {
            let upper = ch.to_ascii_uppercase();
            if let Some(index) = ITA2_LETTERS.iter().position(|&c| c == upper) {
                if figures {
                    out.push((true, ITA2_LTRS));
                    figures = false;
                }
                out.push((true, index as u8));
                continue;
            }
            if let Some(index) = ITA2_FIGURES.iter().position(|&c| c == ch) {
                if !figures {
                    out.push((true, ITA2_FIGS));
                    figures = true;
                }
                out.push((true, index as u8));
                continue;
            }
            if ch == '\n' {
                if figures {
                    out.push((true, ITA2_LTRS));
                    figures = false;
                }
                out.push((true, 2));
            }
        }
        out
    }

    fn encode_rtty(text: &str, sample_rate: f64, config: &RttyConfig) -> Vec<f32> {
        let bit_samples = sample_rate / config.baud;
        // Use fractional accumulator for exact baud timing.
        let mut bits: Vec<bool> = Vec::new();
        let chars = encode_ita2(text);
        for (index, (_, code)) in chars.iter().enumerate() {
            // Idle mark before each character.
            bits.push(true);
            // Start bit (space).
            bits.push(false);
            for bit in 0..5 {
                bits.push((code >> bit) & 1 != 0);
            }
            // 1.5 stop bits (mark).
            bits.push(true);
            if index + 1 < chars.len() {
                bits.push(true);
            }
        }
        bits.push(true);
        let total_samples = ((bits.len() as f64) * bit_samples).ceil() as usize;
        let mut out = Vec::with_capacity(total_samples + (sample_rate * 0.1) as usize);
        let mut phase = 0.0f64;
        let wm = 2.0 * std::f64::consts::PI * config.mark_hz / sample_rate;
        let ws = 2.0 * std::f64::consts::PI * config.space_hz / sample_rate;
        for n in 0..total_samples {
            let bit_index = ((n as f64) / bit_samples).floor() as usize;
            let mark = bits.get(bit_index).copied().unwrap_or(true);
            phase += if mark { wm } else { ws };
            out.push((phase.sin() * 0.5) as f32);
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.1) as usize));
        out
    }

    #[test]
    fn decodes_rtty_line() {
        let fs = 48_000.0;
        let cfg = RttyConfig::default();
        let audio = encode_rtty("CQ DE N0CALL\n", fs, &cfg);
        let mut decoder = RttyDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let text: Vec<_> = messages.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(text, ["CQ DE N0CALL"], "{messages:?}");
        assert_eq!(decoder.framing_errors(), 0);
    }

    #[test]
    fn line_timestamp_is_start_bit_time() {
        let fs = 48_000.0;
        let cfg = RttyConfig::default();
        let lead = 0.5f64;
        let mut audio = vec![0.0f32; (fs * lead) as usize];
        audio.extend(encode_rtty("TEST\n", fs, &cfg));
        let mut decoder = RttyDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].text, "TEST", "{messages:?}");
        let expected = lead + 1.0 / cfg.baud;
        assert!(
            (messages[0].time_s - expected).abs() < 0.08,
            "line time {} should be near {expected}: {messages:?}",
            messages[0].time_s
        );
    }

    #[test]
    fn decodes_rtty_baud_variants() {
        let fs = 48_000.0;
        for baud in [50.0, 75.0, 100.0] {
            let cfg = RttyConfig {
                mark_hz: 2125.0,
                space_hz: 2295.0,
                baud,
                ascii: false,
            };
            let audio = encode_rtty("CQ DE N0CALL\n", fs, &cfg);
            let mut decoder = RttyDecoder::new(fs, &cfg);
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join("|");
            assert!(joined.contains("CQ DE N0CALL"), "baud {baud}: {joined:?}");
        }
    }

    #[test]
    fn decodes_figures_and_numbers() {
        let fs = 48_000.0;
        let cfg = RttyConfig {
            mark_hz: 2125.0,
            space_hz: 2295.0,
            baud: 45.45,
            ascii: false,
        };
        let audio = encode_rtty("RST 599\n", fs, &cfg);
        let mut decoder = RttyDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(900) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join("|");
        assert!(joined.contains("RST 599"), "{joined:?}");
    }

    #[test]
    fn decodes_ascii_110_mode() {
        let fs = 48_000.0;
        let cfg = RttyConfig {
            baud: 110.0,
            ascii: true,
            ..RttyConfig::default()
        };
        let bit_samples = fs / cfg.baud;
        let text = "Hello ASCII 123\n";
        let mut bits: Vec<bool> = Vec::new();
        for ch in text.bytes() {
            bits.push(false); // start bit
            for bit in 0..7 {
                bits.push((ch >> bit) & 1 != 0);
            }
            bits.push(true); // stop bit
            bits.push(true);
        }
        bits.push(true);
        let total_samples = ((bits.len() as f64) * bit_samples).ceil() as usize;
        let mut audio = Vec::with_capacity(total_samples + 4800);
        let mut phase = 0.0f64;
        let wm = 2.0 * std::f64::consts::PI * cfg.mark_hz / fs;
        let ws = 2.0 * std::f64::consts::PI * cfg.space_hz / fs;
        for n in 0..total_samples {
            let bit_index = ((n as f64) / bit_samples).floor() as usize;
            let mark = bits.get(bit_index).copied().unwrap_or(true);
            phase += if mark { wm } else { ws };
            audio.push((phase.sin() * 0.5) as f32);
        }
        audio.extend(std::iter::repeat_n(0.0f32, 4800));
        let mut decoder = RttyDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join("|");
        assert!(joined.contains("Hello ASCII 123"), "{joined:?}");
    }

    #[test]
    fn decodes_ascii_300_mode() {
        let fs = 48_000.0;
        let cfg = RttyConfig {
            baud: 300.0,
            ascii: true,
            ..RttyConfig::default()
        };
        let bit_samples = fs / cfg.baud;
        let text = "ASCII300 TEST\n";
        let mut bits: Vec<bool> = Vec::new();
        for ch in text.bytes() {
            bits.push(false);
            for bit in 0..7 {
                bits.push((ch >> bit) & 1 != 0);
            }
            bits.push(true);
            bits.push(true);
        }
        bits.push(true);
        let total_samples = ((bits.len() as f64) * bit_samples).ceil() as usize;
        let mut audio = Vec::with_capacity(total_samples + 4800);
        let mut phase = 0.0f64;
        let wm = 2.0 * std::f64::consts::PI * cfg.mark_hz / fs;
        let ws = 2.0 * std::f64::consts::PI * cfg.space_hz / fs;
        for n in 0..total_samples {
            let bit_index = ((n as f64) / bit_samples).floor() as usize;
            let mark = bits.get(bit_index).copied().unwrap_or(true);
            phase += if mark { wm } else { ws };
            audio.push((phase.sin() * 0.5) as f32);
        }
        audio.extend(std::iter::repeat_n(0.0f32, 4800));
        let mut decoder = RttyDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join("|");
        assert!(joined.contains("ASCII300 TEST"), "{joined:?}");
    }

    #[test]
    fn decodes_standard_7e2_ascii_rtty() {
        let fs = 48_000.0;
        let cfg = RttyConfig {
            baud: 110.0,
            ascii: true,
            ..RttyConfig::default()
        };
        let bit_samples = fs / cfg.baud;
        let text = "7E2 ASCII\n";
        let mut bits: Vec<bool> = Vec::new();
        for ch in text.bytes() {
            bits.push(false); // start
            let mut ones = 0;
            for bit in 0..7 {
                let b = (ch >> bit) & 1 != 0;
                bits.push(b);
                ones += usize::from(b);
            }
            bits.push(ones % 2 == 1); // even parity
            bits.push(true); // two stop bits
            bits.push(true);
        }
        bits.push(true);
        let total_samples = ((bits.len() as f64) * bit_samples).ceil() as usize;
        let mut audio = Vec::with_capacity(total_samples + 4800);
        let mut phase = 0.0f64;
        let wm = 2.0 * std::f64::consts::PI * cfg.mark_hz / fs;
        let ws = 2.0 * std::f64::consts::PI * cfg.space_hz / fs;
        for n in 0..total_samples {
            let bit_index = ((n as f64) / bit_samples).floor() as usize;
            let mark = bits.get(bit_index).copied().unwrap_or(true);
            phase += if mark { wm } else { ws };
            audio.push((phase.sin() * 0.5) as f32);
        }
        audio.extend(std::iter::repeat_n(0.0f32, 4800));
        let mut decoder = RttyDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join("|");
        assert!(joined.contains("7E2 ASCII"), "{joined:?}");
    }
}
