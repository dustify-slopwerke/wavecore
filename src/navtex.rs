//! Streaming NAVTEX / SITOR-B decoder.
//!
//! NAVTEX is 100 baud FSK (170 Hz shift; audio mark/space at
//! centre+85 Hz / centre−85 Hz, default centre 1000 Hz) carrying 7-bit
//! CCIR 476 characters (constant weight: four ones and three zeroes,
//! transmitted least significant bit first).  SITOR-B forward error
//! correction sends every character twice: a repeat copy five character
//! slots before its alpha copy, interleaved so that alternate 7-bit slots
//! are alpha copies and the others repeats.  The decoder tracks the bit
//! clock, finds the bit/slot alignment from the constant-weight code and FEC
//! pairs, combines the two copies, and assembles NAVTEX messages from
//! `ZCZC` through `NNNN`.

pub const BAUD: f64 = 100.0;
pub const CENTER_HZ: f64 = 1000.0;
pub const SHIFT_HZ: f64 = 85.0;

#[derive(Clone, Debug)]
pub struct NavtexConfig {
    pub center_hz: f64,
    pub shift_hz: f64,
}

impl Default for NavtexConfig {
    fn default() -> Self {
        Self {
            center_hz: CENTER_HZ,
            shift_hz: SHIFT_HZ,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NavtexMessage {
    /// Seconds from stream start when the `ZCZC` header began.
    pub time_s: f64,
    /// B1 station identifier letter.
    pub station: char,
    /// B2 subject indicator.
    pub subject: char,
    /// B3B4 serial number (two digits).
    pub serial: String,
    /// Message text between the header line and `NNNN`.
    pub text: String,
    /// Complete decoded frame text (including header and NNNN).
    pub raw: String,
    /// False when emitted from `flush` before the closing `NNNN`.
    pub complete: bool,
}

impl NavtexMessage {
    pub fn subject_name(&self) -> &'static str {
        match self.subject {
            'A' => "Navigational warning",
            'B' => "Meteorological warning",
            'C' => "Ice report",
            'D' => "Search & rescue information",
            'E' => "Meteorological forecast",
            'F' => "Pilot service message",
            'G' => "AIS message",
            'H' => "LORAN message",
            'J' => "SATNAV message",
            'K' => "Other electronic navaid message",
            'L' => "Navigational warning",
            'T' => "Test transmission",
            'V' => "Notice to fishermen",
            'W' => "Environmental",
            'X' | 'Y' => "Special service",
            'Z' => "No message on hand",
            _ => "Unknown",
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "{}{}{} · {}",
            self.station,
            self.subject,
            self.serial,
            self.subject_name()
        )
    }
}

pub(crate) fn code_to_char(code: u8, figures: bool) -> Option<char> {
    // CCIR 476 tables (from the SITOR-B/NAVTEX specification).
    let letters = match code {
        0x17 => 'J',
        0x1B => 'F',
        0x1D => 'C',
        0x1E => 'K',
        0x27 => 'W',
        0x2B => 'Y',
        0x2D => 'P',
        0x2E => 'Q',
        0x35 => 'G',
        0x39 => 'M',
        0x3A => 'X',
        0x3C => 'V',
        0x47 => 'A',
        0x4B => 'S',
        0x4D => 'I',
        0x4E => 'U',
        0x53 => 'D',
        0x55 => 'R',
        0x56 => 'E',
        0x59 => 'N',
        0x5C => ' ',
        0x63 => 'Z',
        0x65 => 'L',
        0x69 => 'H',
        0x6C => '\n',
        0x71 => 'O',
        0x72 => 'B',
        0x74 => 'T',
        0x78 => '\r',
        _ => return None,
    };
    if !figures {
        return Some(letters);
    }
    let figures_char = match code {
        0x17 => '\'',
        0x1B => '!',
        0x1D => ':',
        0x1E => '(',
        0x27 => '2',
        0x2B => '6',
        0x2D => '0',
        0x2E => '1',
        0x35 => '&',
        0x39 => '.',
        0x3A => '/',
        0x3C => ';',
        0x47 => '-',
        0x4B => '\u{0007}',
        0x4D => '8',
        0x4E => '7',
        0x53 => '$',
        0x55 => '4',
        0x56 => '3',
        0x59 => ',',
        0x5C => ' ',
        0x63 => '"',
        0x65 => ')',
        0x69 => '#',
        0x6C => '\n',
        0x71 => '9',
        0x72 => '?',
        0x74 => '5',
        0x78 => '\r',
        _ => return None,
    };
    Some(figures_char)
}

#[cfg(test)]
fn char_to_codes(ch: char) -> Vec<u8> {
    if ch == ' ' {
        return vec![0x5C];
    }
    if ch == '\n' {
        return vec![0x6C];
    }
    if ch == '\r' {
        return vec![0x78];
    }
    // Search letters first; if not present, switch to figures and search.
    for code in 0u8..128 {
        if code.count_ones() == 4 && code_to_char(code, false) == Some(ch) {
            return vec![code];
        }
    }
    for code in 0u8..128 {
        if code.count_ones() == 4 && code_to_char(code, true) == Some(ch) {
            return vec![0x36, code];
        }
    }
    Vec::new()
}

#[derive(Clone, Copy)]
struct BitSample {
    index: u64,
    soft: f32,
}

struct Alignment {
    alpha_parity: u8,
    next_slot_bit: u64,
    slot_index: u64,
    figures: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SitorText {
    pub time_s: f64,
    pub text: String,
    /// False when emitted from `flush` before a newline.
    pub complete: bool,
}

pub struct NavtexDecoder {
    sample_rate: f64,
    center_hz: f64,
    shift_hz: f64,
    total_samples: u64,
    audio: std::collections::VecDeque<f32>,
    next_center: f64,
    bit_count: u64,
    bits: std::collections::VecDeque<BitSample>,
    alignment: Option<Alignment>,
    slots: std::collections::VecDeque<(u64, [f32; 7])>,
    current: String,
    message_start_time: Option<f64>,
    zc_prefix: u8,
    zc_start_time: Option<f64>,
    collect_sitor: bool,
    sitor_line: String,
    sitor_line_start: Option<f64>,
    sitor_out: Vec<SitorText>,
}

impl NavtexDecoder {
    pub fn new(sample_rate: f64, config: &NavtexConfig) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let center = config.center_hz.clamp(200.0, sample_rate * 0.4);
        let shift = config.shift_hz.abs().clamp(10.0, 200.0);
        Self {
            sample_rate,
            center_hz: center,
            shift_hz: shift,
            total_samples: 0,
            audio: std::collections::VecDeque::new(),
            next_center: (sample_rate / BAUD) * 0.5,
            bit_count: 0,
            bits: std::collections::VecDeque::new(),
            alignment: None,
            slots: std::collections::VecDeque::new(),
            current: String::new(),
            message_start_time: None,
            zc_prefix: 0,
            zc_start_time: None,
            collect_sitor: false,
            sitor_line: String::new(),
            sitor_line_start: None,
            sitor_out: Vec::new(),
        }
    }

    /// Tone-power correlation over a window centred on an absolute sample
    /// position; returns (mark−space)/(mark+space).
    fn correlate(&self, center: f64) -> f32 {
        let sps = self.sample_rate / BAUD;
        let start = (center - sps * 0.42).round() as i64;
        let end = (center + sps * 0.42).round() as i64;
        let front = self.total_samples as i64 - self.audio.len() as i64;
        let first = start.max(front).max(0);
        let last = end.min(self.total_samples as i64);
        if last <= first {
            return 0.0;
        }
        let mut sum_m = (0.0f64, 0.0f64);
        let mut sum_s = (0.0f64, 0.0f64);
        let wm = 2.0 * std::f64::consts::PI * (self.center_hz + self.shift_hz) / self.sample_rate;
        let ws = 2.0 * std::f64::consts::PI * (self.center_hz - self.shift_hz) / self.sample_rate;
        let angle_m = -wm * first as f64;
        let angle_s = -ws * first as f64;
        let (mut cm, mut sm) = (angle_m.cos(), angle_m.sin());
        let (mut cs, mut ss) = (angle_s.cos(), angle_s.sin());
        let (step_cm, step_sm) = (wm.cos(), wm.sin());
        let (step_cs, step_ss) = (ws.cos(), ws.sin());
        for abs in first..last {
            let x = self.audio[(abs - front) as usize] as f64;
            sum_m.0 += x * cm;
            sum_m.1 += x * sm;
            sum_s.0 += x * cs;
            sum_s.1 += x * ss;
            let next_cm = cm * step_cm - sm * step_sm;
            let next_sm = sm * step_cm + cm * step_sm;
            cm = next_cm;
            sm = next_sm;
            let next_cs = cs * step_cs - ss * step_ss;
            let next_ss = ss * step_cs + cs * step_ss;
            cs = next_cs;
            ss = next_ss;
        }
        let pm = sum_m.0 * sum_m.0 + sum_m.1 * sum_m.1;
        let ps = sum_s.0 * sum_s.0 + sum_s.1 * sum_s.1;
        if pm + ps < 1e-12 {
            0.0
        } else {
            ((pm - ps) / (pm + ps)) as f32
        }
    }

    /// Feed audio; returns complete NAVTEX messages.
    pub fn push(&mut self, samples: &[f32]) -> Vec<NavtexMessage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let sps = fs / BAUD;
        let keep = (sps * 2.5) as usize + 8;
        for &sample in samples {
            self.audio.push_back(sample);
            while self.audio.len() > keep {
                self.audio.pop_front();
            }
            let n = self.total_samples;
            self.total_samples += 1;
            if n as f64 >= self.next_center + sps * 0.42 {
                let soft = self.correlate(self.next_center);
                self.bits.push_back(BitSample {
                    index: self.bit_count,
                    soft,
                });
                self.bit_count += 1;
                self.next_center += sps;
                while self.bits.len() > 420 {
                    self.bits.pop_front();
                }
                self.step(&mut out);
            }
        }
        out
    }

    /// Feed audio and return decoded SITOR-B / AMTOR-B free-text lines.
    pub fn push_sitor(&mut self, samples: &[f32]) -> Vec<SitorText> {
        self.collect_sitor = true;
        let _ = self.push(samples);
        self.sitor_out.drain(..).collect()
    }

    fn step(&mut self, out: &mut Vec<NavtexMessage>) {
        if self.alignment.is_none() {
            if self.bit_count % 4 == 0 {
                self.try_lock();
            }
            if self.alignment.is_none() {
                return;
            }
        }
        loop {
            let Some(align) = self.alignment.as_mut() else {
                return;
            };
            let slot_start = align.next_slot_bit;
            let Some(last) = self.bits.back() else {
                return;
            };
            if last.index + 1 < slot_start + 7 {
                return;
            }
            let mut soft = [0.0f32; 7];
            for (i, value) in soft.iter_mut().enumerate() {
                let want = slot_start + i as u64;
                match self.bits.iter().find(|b| b.index == want) {
                    Some(bit) => *value = bit.soft,
                    None => return,
                }
            }
            let slot_index = align.slot_index;
            align.next_slot_bit += 7;
            align.slot_index += 1;
            self.slots.push_back((slot_index, soft));
            while self.slots.len() > 16 {
                self.slots.pop_front();
            }
            let alpha_parity = align.alpha_parity;
            let next_slot_bit = align.next_slot_bit;
            while let Some(front) = self.bits.front() {
                if front.index < next_slot_bit {
                    self.bits.pop_front();
                } else {
                    break;
                }
            }
            if slot_index % 2 == alpha_parity as u64 {
                let repeat = self
                    .slots
                    .iter()
                    .find(|(idx, _)| *idx + 5 == slot_index)
                    .map(|(_, s)| *s);
                if let Some(raw) = combine_soft(&soft, repeat.as_ref()) {
                    self.handle_char(raw, out);
                }
            }
        }
    }

    fn try_lock(&mut self) {
        if self.bit_count < 91 {
            return;
        }
        // Use the newest 140 bits.
        let window: Vec<BitSample> = self
            .bits
            .iter()
            .rev()
            .take(140)
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if window.len() < 98 {
            return;
        }
        let first_idx = window[0].index;
        let last_idx = window.last().map(|b| b.index + 1).unwrap_or(first_idx);
        let mut best: Option<(i32, Alignment)> = None;
        for offset in 0..7u64 {
            for alpha_parity in 0..2u64 {
                let mut score = 0i32;
                let mut prev_slots: Vec<[f32; 7]> = Vec::new();
                let mut slot_index = 0u64;
                let mut pos = first_idx + offset;
                while pos + 7 <= last_idx {
                    let base = (pos - first_idx) as usize;
                    if base + 7 > window.len() {
                        break;
                    }
                    let mut soft = [0.0f32; 7];
                    for i in 0..7 {
                        soft[i] = window[base + i].soft;
                    }
                    let weight = soft.iter().filter(|&&s| s > 0.0).count();
                    let valid = weight == 4;
                    if slot_index % 2 == alpha_parity {
                        if valid {
                            score += 1;
                        }
                        if let Some(rep) = prev_slots.first().copied() {
                            let rw = rep.iter().filter(|&&s| s > 0.0).count();
                            if rw == 4 && valid && same_bits(&soft, &rep) {
                                score += 3;
                            }
                        }
                    }
                    prev_slots.push(soft);
                    if prev_slots.len() > 5 {
                        prev_slots.remove(0);
                    }
                    pos += 7;
                    slot_index += 1;
                }
                if score >= 10 && best.as_ref().is_none_or(|(b, _)| score > *b) {
                    best = Some((
                        score,
                        Alignment {
                            alpha_parity: alpha_parity as u8,
                            next_slot_bit: first_idx + offset,
                            slot_index: 0,
                            figures: false,
                        },
                    ));
                }
            }
        }
        if let Some((_, alignment)) = best {
            self.alignment = Some(alignment);
            self.slots.clear();
        }
    }

    fn handle_char(&mut self, code: u8, out: &mut Vec<NavtexMessage>) {
        let figures = self
            .alignment
            .as_ref()
            .is_some_and(|alignment| alignment.figures);
        let ch = if code == 0x5A {
            if let Some(alignment) = self.alignment.as_mut() {
                alignment.figures = false;
            }
            return;
        } else if code == 0x36 {
            if let Some(alignment) = self.alignment.as_mut() {
                alignment.figures = true;
            }
            return;
        } else {
            code_to_char(code, figures).unwrap_or('\0')
        };
        if ch == '\0' {
            return;
        }
        if self.collect_sitor {
            if ch == '\r' {
                return;
            }
            if ch == '\n' {
                self.flush_sitor_line(true);
                return;
            } else {
                if self.sitor_line_start.is_none() {
                    self.sitor_line_start = Some(self.total_samples as f64 / self.sample_rate);
                }
                if self.sitor_line.len() > 16_000 {
                    let keep = self.sitor_line.len() - 8_000;
                    self.sitor_line.drain(..keep);
                    self.sitor_line_start = Some(self.total_samples as f64 / self.sample_rate);
                }
                self.sitor_line.push(ch);
            }
        }
        if ch == '\r' {
            return;
        }
        if self.current.len() > 16_000 {
            let keep = self.current.len() - 8_000;
            self.current.drain(..keep);
        }
        // Latch the message start when the full ZCZC header completes so a
        // stray Z before the header cannot set an early timestamp.
        let char_time = self.total_samples as f64 / self.sample_rate;
        const ZCZC: [char; 4] = ['Z', 'C', 'Z', 'C'];
        let expected = ZCZC[self.zc_prefix as usize];
        if ch == expected {
            if self.zc_prefix == 0 {
                self.zc_start_time = Some(char_time);
            }
            self.zc_prefix += 1;
            if self.zc_prefix == 4 {
                if self.message_start_time.is_none() {
                    self.message_start_time = self.zc_start_time;
                }
                self.zc_prefix = 0;
                self.zc_start_time = None;
            }
        } else if ch == 'Z' {
            self.zc_prefix = 1;
            self.zc_start_time = Some(char_time);
        } else {
            self.zc_prefix = 0;
            self.zc_start_time = None;
        }
        self.current.push(ch);
        if self.current.ends_with("NNNN") {
            self.flush_message(true, out);
        }
    }

    fn flush_sitor_line(&mut self, complete: bool) {
        let line = self.sitor_line.trim_end().to_string();
        if !line.is_empty() {
            if let Some(time_s) = self.sitor_line_start {
                self.sitor_out.push(SitorText {
                    time_s,
                    text: line,
                    complete,
                });
            }
        }
        self.sitor_line.clear();
        self.sitor_line_start = None;
    }

    fn flush_message(&mut self, complete: bool, out: &mut Vec<NavtexMessage>) {
        if let Some(start) = self.current.rfind("ZCZC") {
            let raw = self.current[start..].to_owned();
            let time_s = self
                .message_start_time
                .unwrap_or(self.total_samples as f64 / self.sample_rate);
            let header_end = raw.find('\n').map(|i| i + 1).unwrap_or(raw.len());
            let header = &raw[..header_end];
            let header_chars: Vec<char> = header.trim().chars().collect();
            let station = header_chars.get(5).copied().unwrap_or('?');
            let subject = header_chars.get(6).copied().unwrap_or('?');
            let serial: String = header_chars.iter().skip(7).take(2).collect();
            let body_end = if complete {
                raw.len().saturating_sub(4)
            } else {
                raw.len()
            };
            let body = raw[header_end..body_end.max(header_end)]
                .trim_matches(|c| c == '\r' || c == '\n')
                .to_owned();
            if complete || !body.is_empty() {
                out.push(NavtexMessage {
                    time_s,
                    station,
                    subject,
                    serial,
                    text: body,
                    raw,
                    complete,
                });
            }
        }
        self.current.clear();
        self.message_start_time = None;
        self.zc_prefix = 0;
        self.zc_start_time = None;
    }

    /// Flush an unterminated NAVTEX frame or SITOR line at end of stream.
    pub fn flush(&mut self) -> Vec<NavtexMessage> {
        let mut out = Vec::new();
        if self.collect_sitor {
            self.flush_sitor_line(false);
        }
        self.flush_message(false, &mut out);
        out
    }

    /// Drain SITOR text lines produced since the last call.
    pub fn take_sitor_text(&mut self) -> Vec<SitorText> {
        self.sitor_out.drain(..).collect()
    }
}

fn same_bits(a: &[f32; 7], b: &[f32; 7]) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| (*x > 0.0) == (*y > 0.0))
}

fn bits_to_code(soft: &[f32; 7]) -> u8 {
    let mut code = 0u8;
    for (i, &value) in soft.iter().enumerate() {
        if value > 0.0 {
            code |= 1 << i;
        }
    }
    code
}

/// Combine an alpha slot with its repeat (if present) using constant-weight
/// code checks and soft-bit confidence.
pub(crate) fn combine_soft(alpha: &[f32; 7], repeat: Option<&[f32; 7]>) -> Option<u8> {
    let a_code = bits_to_code(alpha);
    let a_valid = a_code.count_ones() == 4;
    let r_code = repeat.map(bits_to_code);
    let r_valid = r_code.is_some_and(|c| c.count_ones() == 4);
    match (a_valid, r_valid, r_code) {
        (true, true, Some(rc)) if a_code == rc => Some(a_code),
        (true, true, Some(_)) => Some(a_code),
        (false, true, Some(rc)) => Some(rc),
        (true, false, _) => Some(a_code),
        _ => {
            // Combine soft values by confidence, then correct a single-bit
            // error if the weight is one away from four.
            let mut combined = [0.0f32; 7];
            for i in 0..7 {
                combined[i] = match repeat {
                    Some(rep) => alpha[i] + rep[i],
                    None => alpha[i],
                };
            }
            let mut weight = combined.iter().filter(|&&s| s > 0.0).count();
            if weight == 4 {
                return Some(bits_to_code(&combined));
            }
            if weight == 3 || weight == 5 {
                // Flip the least-confident bit towards the target weight.
                let want_one = weight == 3;
                let mut best_index = None;
                let mut best_conf = f32::INFINITY;
                for i in 0..7 {
                    let is_one = combined[i] > 0.0;
                    if is_one == want_one {
                        continue;
                    }
                    if combined[i].abs() < best_conf {
                        best_conf = combined[i].abs();
                        best_index = Some(i);
                    }
                }
                if let Some(index) = best_index {
                    combined[index] = if want_one { 1.0 } else { -1.0 };
                    weight = 4;
                }
            }
            if weight == 4 {
                Some(bits_to_code(&combined))
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_fec_slots(text: &str) -> Vec<u8> {
        let mut alpha: Vec<u8> = Vec::new();
        let mut figures = false;
        for ch in text.chars() {
            if ch == ' ' || ch == '\r' || ch == '\n' {
                alpha.extend(char_to_codes(ch));
                continue;
            }
            // Letters first, otherwise switch to figures.
            let mut found = None;
            for code in 0u8..128 {
                if code.count_ones() == 4 && code_to_char(code, false) == Some(ch) {
                    found = Some((false, code));
                    break;
                }
            }
            if found.is_none() {
                for code in 0u8..128 {
                    if code.count_ones() == 4 && code_to_char(code, true) == Some(ch) {
                        found = Some((true, code));
                        break;
                    }
                }
            }
            let Some((needs_figures, code)) = found else {
                continue;
            };
            if needs_figures != figures {
                alpha.push(if needs_figures { 0x36 } else { 0x5A });
                figures = needs_figures;
            }
            alpha.push(code);
        }
        // Interleaved alpha/repeat slots: even slot 2k = alpha[k]; odd slot
        // 2k+1 repeats alpha[k+3] (five slots before its alpha copy).
        let mut slots = Vec::new();
        for k in 0..alpha.len() {
            slots.push(alpha[k]);
            slots.push(alpha.get(k + 3).copied().unwrap_or(0x5C));
        }
        slots
    }

    fn modulate(slots: &[u8], sample_rate: f64) -> Vec<f32> {
        let mut bits: Vec<bool> = Vec::new();
        for &code in slots {
            for i in 0..7 {
                bits.push((code >> i) & 1 != 0);
            }
        }
        let mark_hz = CENTER_HZ + SHIFT_HZ;
        let space_hz = CENTER_HZ - SHIFT_HZ;
        let mut out = Vec::new();
        let mut phase = 0.0f64;
        // Phasing tone at centre.
        let phasing = (sample_rate * 0.5) as usize;
        let wc = 2.0 * std::f64::consts::PI * CENTER_HZ / sample_rate;
        for _ in 0..phasing {
            phase += wc;
            out.push((phase.sin() * 0.3) as f32);
        }
        let sps = sample_rate / BAUD;
        for (index, &bit) in bits.iter().enumerate() {
            let freq = if bit { mark_hz } else { space_hz };
            let w = 2.0 * std::f64::consts::PI * freq / sample_rate;
            let start = (index as f64 * sps).round() as usize + phasing;
            let end = (((index + 1) as f64) * sps).round() as usize + phasing;
            for _ in start..end {
                phase += w;
                out.push((phase.sin() * 0.5) as f32);
            }
        }
        for _ in 0..phasing {
            phase += wc;
            out.push((phase.sin() * 0.3) as f32);
        }
        out
    }

    #[test]
    fn message_start_time_anchors_to_zczc_not_stray_z() {
        let mut dec = NavtexDecoder::new(8_000.0, &NavtexConfig::default());
        dec.alignment = Some(Alignment {
            alpha_parity: 0,
            next_slot_bit: 0,
            slot_index: 0,
            figures: false,
        });
        let mut out = Vec::new();
        // A stray Z at t=1 s, separated from the real header at t=5 s.
        dec.total_samples = 8_000;
        dec.handle_char(char_to_codes('Z')[0], &mut out);
        dec.total_samples = 40_000;
        for ch in "ZCZC AXY BODY\r\nNNNN".chars() {
            for code in char_to_codes(ch) {
                dec.handle_char(code, &mut out);
                dec.total_samples += 80;
            }
        }
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(
            (out[0].time_s - 5.0).abs() < 0.05,
            "message time {} should be the ZCZC time (5 s), not the stray Z",
            out[0].time_s
        );
    }

    #[test]
    fn decodes_navtex_message() {
        let fs = 48_000.0;
        let text = "ZCZC A142\r\nTEST NAVTEX MESSAGE 42\r\nNNNN\r\n";
        let slots = encode_fec_slots(text);
        let audio = modulate(&slots, fs);
        let mut decoder = NavtexDecoder::new(fs, &NavtexConfig::default());
        let mut messages = Vec::new();
        for block in audio.chunks(256) {
            messages.extend(decoder.push(block));
        }
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert_eq!(message.station, 'A');
        assert_eq!(message.subject, '1');
        assert_eq!(message.serial, "42");
        assert!(
            message.text.contains("TEST NAVTEX MESSAGE 42"),
            "{:?}",
            message.text
        );
        assert!(message.summary().contains("A142"));
        assert!(message.complete);
    }

    #[test]
    fn flush_emits_unterminated_navtex_message() {
        let mut decoder = NavtexDecoder::new(8_000.0, &NavtexConfig::default());
        decoder.current = "ZCZC A142\r\nPARTIAL BODY".into();
        decoder.message_start_time = Some(1.5);
        let out = decoder.flush();
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(out[0].station, 'A');
        assert_eq!(out[0].subject, '1');
        assert_eq!(out[0].serial, "42");
        assert_eq!(out[0].text, "PARTIAL BODY");
        assert!(!out[0].complete);
        assert!(decoder.flush().is_empty());
    }
}
