//! Streaming Morse (CW) decoder.
//!
//! The receiver mixes the audio down at the configured beat frequency, finds
//! the keyed envelope with a narrow low-pass and adaptive peak/floor
//! thresholds, then measures mark and space durations against an adaptive dot
//! length.  Text is emitted a line at a time after an end-of-transmission
//! pause or on [`CwDecoder::flush`].

use crate::afsk::Biquad;

#[derive(Clone, Debug)]
pub struct CwConfig {
    /// Beat-note frequency expected in the audio, in Hz.
    pub tone_hz: f64,
    /// Known speed in words per minute; `None` estimates it adaptively.
    pub wpm: Option<f32>,
}

impl Default for CwConfig {
    fn default() -> Self {
        Self {
            tone_hz: 700.0,
            wpm: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CwMessage {
    /// Seconds from the start of the stream to where the line began.
    pub time_s: f64,
    /// Decoded uppercase text.
    pub text: String,
    /// Estimated speed.
    pub wpm: f32,
}

const MORSE: &[(&str, char)] = &[
    (".-", 'A'),
    ("-...", 'B'),
    ("-.-.", 'C'),
    ("-..", 'D'),
    (".", 'E'),
    ("..-.", 'F'),
    ("--.", 'G'),
    ("....", 'H'),
    ("..", 'I'),
    (".---", 'J'),
    ("-.-", 'K'),
    (".-..", 'L'),
    ("--", 'M'),
    ("-.", 'N'),
    ("---", 'O'),
    (".--.", 'P'),
    ("--.-", 'Q'),
    (".-.", 'R'),
    ("...", 'S'),
    ("-", 'T'),
    ("..-", 'U'),
    ("...-", 'V'),
    (".--", 'W'),
    ("-..-", 'X'),
    ("-.--", 'Y'),
    ("--..", 'Z'),
    ("-----", '0'),
    (".----", '1'),
    ("..---", '2'),
    ("...--", '3'),
    ("....-", '4'),
    (".....", '5'),
    ("-....", '6'),
    ("--...", '7'),
    ("---..", '8'),
    ("----.", '9'),
    (".-.-.-", '.'),
    ("--..--", ','),
    ("..--..", '?'),
    (".----.", '\''),
    ("-.-.--", '!'),
    ("-..-.", '/'),
    ("-.--.", '('),
    ("-.--.-", ')'),
    (".-...", '&'),
    ("---...", ':'),
    ("-.-.-.", ';'),
    ("-...-", '='),
    (".-.-.", '+'),
    ("-....-", '-'),
    ("..--.-", '_'),
    (".-..-.", '"'),
    ("...-..-", '$'),
    (".--.-.", '@'),
];

/// Look up a Morse code string.
pub fn morse_to_char(code: &str) -> Option<char> {
    MORSE
        .iter()
        .find(|(pattern, _)| *pattern == code)
        .map(|(_, ch)| *ch)
}

/// Map a character to its Morse code (used for tests and loopback).
pub fn char_to_morse(ch: char) -> Option<&'static str> {
    let upper = ch.to_ascii_uppercase();
    MORSE
        .iter()
        .find(|(_, c)| *c == upper)
        .map(|(pattern, _)| *pattern)
}

pub struct CwDecoder {
    sample_rate: f64,
    tone_hz: f64,
    osc: (f32, f32),
    rot: (f32, f32),
    osc_samples: u32,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    peak: f32,
    floor: f32,
    keyed: bool,
    total_samples: u64,
    mark_start: u64,
    unit: f32,
    fixed_wpm: Option<f32>,
    code: String,
    line: String,
    line_start: Option<f64>,
    gap_samples: u64,
    letter_emitted: bool,
    space_emitted: bool,
    wpm: f32,
    samples_since_flush: u64,
}

impl CwDecoder {
    pub fn new(sample_rate: f64, cfg: &CwConfig) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let tone_hz = cfg.tone_hz.clamp(50.0, sample_rate * 0.45);
        let w = -2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let rot = (w.cos() as f32, w.sin() as f32);
        let unit = match cfg.wpm {
            Some(wpm) if wpm > 0.0 => (sample_rate * 1.2 / wpm as f64) as f32,
            _ => (sample_rate * 0.06) as f32,
        };
        // 100 Hz keying envelope bandwidth; two cascaded sections.
        let lp = || {
            [
                Biquad::lowpass(sample_rate, 100.0, 0.707),
                Biquad::lowpass(sample_rate, 100.0, 0.707),
            ]
        };
        Self {
            sample_rate,
            tone_hz,
            osc: (1.0, 0.0),
            rot,
            osc_samples: 0,
            lp_i: lp(),
            lp_q: lp(),
            peak: 0.0,
            floor: 0.0,
            keyed: false,
            total_samples: 0,
            mark_start: 0,
            unit,
            fixed_wpm: cfg.wpm.filter(|wpm| *wpm > 0.0),
            code: String::new(),
            line: String::new(),
            line_start: None,
            gap_samples: 0,
            letter_emitted: false,
            space_emitted: false,
            wpm: cfg.wpm.filter(|wpm| *wpm > 0.0).unwrap_or(20.0),
            samples_since_flush: 0,
        }
    }

    pub fn tone_hz(&self) -> f64 {
        self.tone_hz
    }

    /// Feed audio at the decoder's sample rate; returns any completed lines.
    pub fn push(&mut self, samples: &[f32]) -> Vec<CwMessage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let dt = 1.0 / fs;
        let min_unit = (fs * 0.015) as f32;
        let max_unit = (fs * 0.25) as f32;
        for &sample in samples {
            // Mix down at the beat frequency.
            let i = sample * self.osc.0;
            let q = sample * self.osc.1;
            let next = (
                self.osc.0 * self.rot.0 - self.osc.1 * self.rot.1,
                self.osc.0 * self.rot.1 + self.osc.1 * self.rot.0,
            );
            self.osc = next;
            self.osc_samples += 1;
            if self.osc_samples >= 4096 {
                self.osc_samples = 0;
                let norm = (self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1).sqrt();
                if norm > 1e-12 {
                    self.osc.0 /= norm;
                    self.osc.1 /= norm;
                }
            }
            let mut yi = i;
            let mut yq = q;
            for stage in &mut self.lp_i {
                yi = stage.process(yi);
            }
            for stage in &mut self.lp_q {
                yq = stage.process(yq);
            }
            let env = (yi * yi + yq * yq).sqrt();
            // Adaptive peak (fast attack, ~0.4 s decay) and floor (~4 s rise).
            if env > self.peak {
                self.peak += (env - self.peak) * 0.05;
            } else {
                self.peak += (env - self.peak) * (dt / 0.4).min(1.0) as f32;
            }
            if env < self.floor {
                self.floor += (env - self.floor) * 0.05;
            } else {
                self.floor += (env - self.floor) * (dt / 4.0).min(1.0) as f32;
            }
            let dynamic = self.peak - self.floor;
            let high = self.floor + dynamic * 0.55;
            let low = self.floor + dynamic * 0.30;
            let keyed = if dynamic < 1e-5 {
                false
            } else if self.keyed {
                env > low
            } else {
                env > high
            };
            let n = self.total_samples;
            self.total_samples += 1;
            if keyed && !self.keyed {
                self.mark_start = n;
                self.gap_samples = 0;
                self.letter_emitted = false;
                self.space_emitted = false;
            } else if !keyed && self.keyed {
                // Mark ended: classify dot or dash.
                let dur = (n - self.mark_start) as f32;
                let ratio = dur / self.unit.max(1.0);
                // Ignore keying glitches much shorter than a dot; everything
                // else is a dot below the 1.7-unit boundary and a dash above.
                if dur > self.unit * 0.35 {
                    if self.line_start.is_none() {
                        self.line_start = Some(self.mark_start as f64 / fs);
                    }
                    let symbol = if ratio >= 1.7 { '-' } else { '.' };
                    self.code.push(symbol);
                    if self.fixed_wpm.is_none() {
                        let target = if symbol == '.' { dur } else { dur / 3.0 };
                        self.unit =
                            (self.unit + 0.12 * (target - self.unit)).clamp(min_unit, max_unit);
                    }
                    self.wpm = 1.2 * fs as f32 / self.unit.max(1.0);
                }
                self.gap_samples = 0;
            } else if !keyed && !self.keyed {
                self.gap_samples += 1;
                let gap = self.gap_samples as f32;
                if !self.letter_emitted && gap >= self.unit * 2.0 {
                    self.finish_letter();
                }
                if self.letter_emitted && !self.space_emitted && gap >= self.unit * 5.0 {
                    if !self.line.is_empty() && !self.line.ends_with(' ') {
                        self.line.push(' ');
                    }
                    self.space_emitted = true;
                }
                let line_gap = (self.unit * 10.0).max((fs * 0.7) as f32);
                if gap >= line_gap {
                    if let Some(message) = self.finish_line() {
                        out.push(message);
                    }
                }
            }
            self.keyed = keyed;
            if self.line_start.is_some() {
                self.samples_since_flush += 1;
            }
        }
        out
    }

    fn finish_letter(&mut self) {
        self.letter_emitted = true;
        if self.code.is_empty() {
            return;
        }
        let code = std::mem::take(&mut self.code);
        if let Some(ch) = morse_to_char(&code) {
            self.line.push(ch);
        }
    }

    fn finish_line(&mut self) -> Option<CwMessage> {
        self.finish_letter();
        let text = self.line.trim().to_owned();
        let time_s = self
            .line_start
            .take()
            .unwrap_or(self.total_samples as f64 / self.sample_rate);
        self.line.clear();
        self.samples_since_flush = 0;
        if text.is_empty() {
            None
        } else {
            Some(CwMessage {
                time_s,
                text,
                wpm: self.wpm,
            })
        }
    }

    /// Flush any pending character and line at the end of a stream.
    pub fn flush(&mut self) -> Vec<CwMessage> {
        self.finish_line().into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_cw(text: &str, sample_rate: f64, tone_hz: f64, wpm: f32) -> Vec<f32> {
        let unit = (sample_rate * 1.2 / wpm as f64) as usize;
        let mut level = Vec::new();
        let mut push_tone = |on: bool, samples: usize| {
            for _ in 0..samples {
                level.push(if on { 0.5f32 } else { 0.0f32 });
            }
        };
        for (word_index, word) in text.split(' ').enumerate() {
            if word_index > 0 {
                push_tone(false, unit * 7);
            }
            for (char_index, ch) in word.chars().enumerate() {
                if char_index > 0 {
                    push_tone(false, unit * 3);
                }
                if let Some(code) = char_to_morse(ch) {
                    for (element_index, element) in code.chars().enumerate() {
                        if element_index > 0 {
                            push_tone(false, unit);
                        }
                        push_tone(true, if element == '.' { unit } else { unit * 3 });
                    }
                }
            }
        }
        push_tone(false, (sample_rate * 1.5) as usize);
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let mut out = Vec::with_capacity(level.len());
        let mut phase = 0.0f64;
        for &amplitude in &level {
            phase += w;
            out.push((phase.sin() * amplitude as f64) as f32);
        }
        out
    }

    #[test]
    fn decodes_standard_cw() {
        let fs = 48_000.0;
        let audio = encode_cw("CQ DE TEST", fs, 700.0, 18.0);
        let mut decoder = CwDecoder::new(fs, &CwConfig::default());
        let mut messages = Vec::new();
        for block in audio.chunks(1024) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let text: Vec<_> = messages.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(text, ["CQ DE TEST"], "{messages:?}");
        assert!(
            (messages[0].wpm - 18.0).abs() < 3.0,
            "wpm {}",
            messages[0].wpm
        );
    }

    #[test]
    fn message_timestamp_is_first_mark_time() {
        let fs = 48_000.0;
        let lead = 0.5f64;
        let mut audio = vec![0.0f32; (fs * lead) as usize];
        audio.extend(encode_cw("TEST", fs, 700.0, 18.0));
        let cfg = CwConfig {
            tone_hz: 700.0,
            wpm: Some(18.0),
        };
        let mut decoder = CwDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(1024) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert!(
            (messages[0].time_s - lead).abs() < 0.15,
            "line timestamp {} should start near {lead}",
            messages[0].time_s
        );
    }

    #[test]
    fn fixed_wpm_ignores_short_keying_glitches() {
        let fs = 48_000.0;
        let unit = fs * 1.2 / 18.0;
        let mut audio = Vec::new();
        audio.extend(std::iter::repeat_n(0.0f32, (unit * 4.0) as usize));
        // 2 ms (well under 0.35 unit) transient tone.
        let w = 2.0 * std::f64::consts::PI * 700.0 / fs;
        for i in 0..(fs * 0.002) as usize {
            audio.push((i as f64 * w).sin() as f32 * 0.5);
        }
        audio.extend(std::iter::repeat_n(0.0f32, (unit * 5.0) as usize));
        audio.extend(encode_cw("CQ DE TEST", fs, 700.0, 18.0));
        let cfg = CwConfig {
            tone_hz: 700.0,
            wpm: Some(18.0),
        };
        let mut decoder = CwDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(1024) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let text: Vec<_> = messages.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(text, ["CQ DE TEST"], "{messages:?}");
    }

    #[test]
    fn decodes_with_known_speed_and_slower_tone() {
        let fs = 48_000.0;
        let audio = encode_cw("TEST 73", fs, 600.0, 12.0);
        let cfg = CwConfig {
            tone_hz: 600.0,
            wpm: Some(12.0),
        };
        let mut decoder = CwDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(640) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(joined.contains("TEST 73"), "{joined:?}");
    }

    #[test]
    fn char_table_roundtrips() {
        for &(code, ch) in MORSE {
            assert_eq!(morse_to_char(code), Some(ch));
            assert_eq!(char_to_morse(ch), Some(code));
        }
    }

    #[test]
    fn decodes_qrss_slow_cw() {
        let fs = 8_000.0;
        let audio = encode_cw("SOS", fs, 700.0, 0.4);
        let cfg = CwConfig {
            tone_hz: 700.0,
            wpm: Some(0.4),
        };
        let mut decoder = CwDecoder::new(fs, &cfg);
        let mut messages = Vec::new();
        for block in audio.chunks(1024) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].text, "SOS");
        assert!((messages[0].wpm - 0.4).abs() < 0.05);
    }
}
