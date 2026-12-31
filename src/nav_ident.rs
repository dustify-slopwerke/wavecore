//! VOR / ILS station Morse identifier decoder.
//!
//! VOR and ILS carriers carry a 1020 Hz AM tone keyed in Morse code for the
//! station identifier (typically 2–3 letters, ~6–10 WPM).  This decoder
//! extracts the AM envelope, isolates the 1020 Hz tone, tracks its keying and
//! converts the dot/dash timing into letters and words.

pub const AUDIO_RATE: f64 = 32_000.0;
const IDENT_HZ: f64 = 1_020.0;

#[derive(Clone, Debug, PartialEq)]
pub struct NavIdent {
    pub time_s: f64,
    pub text: String,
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

fn morse_char(code: &str) -> Option<char> {
    Some(match code {
        ".-" => 'A',
        "-..." => 'B',
        "-.-." => 'C',
        "-.." => 'D',
        "." => 'E',
        "..-." => 'F',
        "--." => 'G',
        "...." => 'H',
        ".." => 'I',
        ".---" => 'J',
        "-.-" => 'K',
        ".-.." => 'L',
        "--" => 'M',
        "-." => 'N',
        "---" => 'O',
        ".--." => 'P',
        "--.-" => 'Q',
        ".-." => 'R',
        "..." => 'S',
        "-" => 'T',
        "..-" => 'U',
        "...-" => 'V',
        ".--" => 'W',
        "-..-" => 'X',
        "-.--" => 'Y',
        "--.." => 'Z',
        "-----" => '0',
        ".----" => '1',
        "..---" => '2',
        "...--" => '3',
        "....-" => '4',
        "....." => '5',
        "-...." => '6',
        "--..." => '7',
        "---.." => '8',
        "----." => '9',
        "-..-." => '/',
        _ => return None,
    })
}

pub struct NavIdentDecoder {
    in_rate: f64,
    resample_step: f64,
    resample_next: f64,
    input_index: u64,
    resample_prev: Cf,
    have_prev: bool,
    nco: Nco,
    lp_a: OnePole,
    lp_b: OnePole,
    env_dc: OnePole,
    sample_count: u64,
    peak: f32,
    keyed: bool,
    on_start: f64,
    off_start: f64,
    code: String,
    word: String,
    found_any: bool,
    unit_s: f64,
    last_activity_s: f64,
    started: bool,
}

impl NavIdentDecoder {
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
            nco: Nco::new(fs, IDENT_HZ),
            lp_a: OnePole::new(fs, 30.0),
            lp_b: OnePole::new(fs, 30.0),
            env_dc: OnePole::new(fs, 1.0),
            sample_count: 0,
            peak: 0.0,
            keyed: false,
            on_start: 0.0,
            off_start: 0.0,
            code: String::new(),
            word: String::new(),
            found_any: false,
            unit_s: 0.12,
            last_activity_s: 0.0,
            started: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.in_rate);
    }

    fn finish_letter(&mut self) {
        if !self.code.is_empty() {
            if let Some(ch) = morse_char(&self.code) {
                self.word.push(ch);
                self.found_any = true;
            }
            self.code.clear();
        }
    }

    fn finish_word(&mut self, t: f64, out: &mut Vec<NavIdent>) {
        self.finish_letter();
        if !self.word.is_empty() {
            let start = (t - 0.3).max(0.0);
            out.push(NavIdent {
                time_s: start,
                text: std::mem::take(&mut self.word),
            });
        }
    }

    fn process_sample(&mut self, s: Cf, out: &mut Vec<NavIdent>) {
        let fs = AUDIO_RATE;
        let env = s.norm();
        if self.sample_count == 0 {
            self.env_dc.re = env;
        }
        let env_dc = self.env_dc.process(Cf::new(env, 0.0)).re;
        let ac = env - env_dc;
        let n = self.nco.next();
        let mix = Cf::new(ac * n.re, -ac * n.im);
        let amp = 2.0 * self.lp_b.process(self.lp_a.process(mix)).norm();
        self.sample_count += 1;
        let t = self.sample_count as f64 / fs;
        if self.sample_count < (fs * 0.03) as u64 {
            return;
        }
        if amp > self.peak {
            self.peak += (amp - self.peak) * 0.2;
        } else {
            self.peak *= 1.0 - 0.15 / fs as f32;
        }
        let threshold = (self.peak * 0.35).max(0.006);
        let now_keyed = amp > threshold;
        if now_keyed && !self.keyed {
            // Rising edge: process the preceding gap if any.
            if self.started {
                let gap = t - self.off_start;
                if gap > self.unit_s * 2.0 && !self.code.is_empty() {
                    self.finish_letter();
                }
                if gap > self.unit_s * 5.0 {
                    self.finish_word(t, out);
                }
            }
            self.started = true;
            self.keyed = true;
            self.on_start = t;
            self.last_activity_s = t;
        } else if !now_keyed && self.keyed {
            self.keyed = false;
            self.off_start = t;
            let dur = t - self.on_start;
            self.last_activity_s = t;
            if dur > self.unit_s * 2.0 {
                self.code.push('-');
            } else if dur > self.unit_s * 0.35 {
                self.code.push('.');
                if dur < self.unit_s * 1.8 {
                    self.unit_s = (self.unit_s * 0.85 + dur * 0.15).clamp(0.04, 0.35);
                }
            }
        }
        if !self.keyed
            && self.started
            && (!self.word.is_empty() || !self.code.is_empty())
            && t - self.last_activity_s > self.unit_s * 7.0
        {
            // Flush both multi-letter idents and a lone pending letter after
            // a long silence (finish_word also finishes the pending letter).
            self.finish_word(t, out);
        }
    }

    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<NavIdent> {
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

    pub fn flush(&mut self) -> Vec<NavIdent> {
        let t = self.sample_count as f64 / AUDIO_RATE;
        let mut out = Vec::new();
        self.finish_word(t, &mut out);
        out
    }
}

/// Convenience one-shot decode (flushes the final word).
pub fn decode_nav_ident(samples: &[(f32, f32)], sample_rate: f64) -> Vec<NavIdent> {
    let mut d = NavIdentDecoder::new(sample_rate);
    let mut out = d.push(samples);
    out.extend(d.flush());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dotdash(ch: char) -> &'static str {
        match ch {
            'T' => "-",
            'E' => ".",
            'S' => "...",
            'V' => "...-",
            'O' => "---",
            'R' => ".-.",
            _ => ".",
        }
    }

    fn synth_ident(text: &str, wpm: f64, rate: f64) -> Vec<(f32, f32)> {
        let unit = 1.2 / wpm; // 60 / (50 * wpm)
        let mut key = Vec::new();
        let silent_len = |d: f64| (d * rate) as usize;
        for (ci, ch) in text.chars().enumerate() {
            if ch == ' ' {
                key.extend(std::iter::repeat_n(false, silent_len(unit * 4.0)));
                continue;
            }
            let pattern = dotdash(ch);
            for (i, sym) in pattern.chars().enumerate() {
                let dur = if sym == '-' { unit * 3.0 } else { unit };
                key.extend(std::iter::repeat_n(true, silent_len(dur)));
                if i + 1 < pattern.len() {
                    key.extend(std::iter::repeat_n(false, silent_len(unit)));
                }
            }
            let gap = if ci + 1 < text.len() { 3.0 } else { 7.0 };
            key.extend(std::iter::repeat_n(false, silent_len(unit * gap)));
        }
        let mut out = Vec::with_capacity(key.len());
        for (i, &on) in key.iter().enumerate() {
            let t = i as f64 / rate;
            let env = 1.0
                + if on {
                    0.3 * (2.0 * std::f64::consts::PI * IDENT_HZ * t).cos()
                } else {
                    0.0
                };
            out.push((env as f32, 0.0));
        }
        out
    }

    #[test]
    fn decodes_morse_station_identifiers() {
        for (text, wpm, rate) in [
            ("TEST", 8.0, 25_000.0),
            ("VOR", 6.0, 32_000.0),
            ("SVO", 10.0, 48_000.0),
        ] {
            let iq = synth_ident(text, wpm, rate);
            let ids = decode_nav_ident(&iq, rate);
            let joined: String = ids.iter().map(|i| i.text.as_str()).collect();
            assert!(joined.contains(text), "wpm {wpm}: got {joined:?} ({ids:?})");
        }
    }

    #[test]
    fn lone_letter_flushes_after_trailing_silence_without_explicit_flush() {
        let rate = 25_000.0;
        // "T" is a single dash; append silence longer than the word timeout.
        let mut iq = synth_ident("T", 8.0, rate);
        let unit = 0.12;
        iq.extend(std::iter::repeat_n(
            (1.0f32, 0.0f32),
            (unit * 10.0 * rate) as usize,
        ));
        let mut dec = NavIdentDecoder::new(rate);
        let ids = dec.push(&iq);
        assert!(
            ids.iter().any(|i| i.text.contains('T')),
            "lone ident not flushed by silence: {ids:?}"
        );
    }

    #[test]
    fn silence_emits_nothing() {
        let iq = vec![(0.0f32, 0.0f32); 40_000];
        assert!(decode_nav_ident(&iq, 25_000.0).is_empty());
    }
}
