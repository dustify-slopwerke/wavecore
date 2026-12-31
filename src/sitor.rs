//! Streaming SITOR-B / AMTOR-B (FEC) text decoder.
//!
//! Thin wrapper over the shared 100 baud 170 Hz FSK, CCIR 476 constant-weight
//! and repeat-copy FEC machinery in [`crate::navtex`], emitting free-form text
//! lines inside the alignment lock.  `SitorText` is re-exported from the
//! NAVTEX module.

use crate::navtex::{NavtexConfig, NavtexDecoder};

pub use crate::navtex::SitorText;

pub struct SitorBDecoder {
    inner: NavtexDecoder,
}

impl SitorBDecoder {
    pub fn new(sample_rate: f64, config: &NavtexConfig) -> Self {
        Self {
            inner: NavtexDecoder::new(sample_rate, config),
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<SitorText> {
        self.inner.push_sitor(samples)
    }

    /// Emit an unterminated SITOR line at end of stream.
    pub fn flush(&mut self) -> Vec<SitorText> {
        let _ = self.inner.flush();
        self.inner.take_sitor_text()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::navtex::code_to_char;

    fn char_codes(ch: char) -> Vec<u8> {
        if ch == ' ' {
            return vec![0x5C];
        }
        if ch == '\n' {
            return vec![0x6C];
        }
        if ch == '\r' {
            return vec![0x78];
        }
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

    fn encode_slots(text: &str) -> Vec<u8> {
        let mut alpha: Vec<u8> = Vec::new();
        let mut figures = false;
        for ch in text.chars() {
            if ch == ' ' || ch == '\r' || ch == '\n' {
                alpha.extend(char_codes(ch));
                continue;
            }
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
        let mark_hz = crate::navtex::CENTER_HZ + crate::navtex::SHIFT_HZ;
        let space_hz = crate::navtex::CENTER_HZ - crate::navtex::SHIFT_HZ;
        let mut out = Vec::new();
        let mut phase = 0.0f64;
        let phasing = (sample_rate * 0.5) as usize;
        let wc = 2.0 * std::f64::consts::PI * crate::navtex::CENTER_HZ / sample_rate;
        for _ in 0..phasing {
            phase += wc;
            out.push((phase.sin() * 0.3) as f32);
        }
        let sps = sample_rate / crate::navtex::BAUD;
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
    fn decodes_sitor_b_text_lines() {
        let fs = 16_000.0;
        let text = "ZCZC A142\r\nHELLO SITOR-B 12345\r\nSECOND LINE TEST\r\nNNNN\r\n";
        let slots = encode_slots(text);
        let audio = modulate(&slots, fs);
        let mut decoder = SitorBDecoder::new(fs, &NavtexConfig::default());
        let mut lines = Vec::new();
        for block in audio.chunks(512) {
            lines.extend(decoder.push(block));
        }
        let joined: Vec<String> = lines.iter().map(|l| l.text.clone()).collect();
        assert!(
            joined.iter().any(|l| l == "HELLO SITOR-B 12345"),
            "{joined:?}"
        );
        assert!(joined.iter().any(|l| l == "SECOND LINE TEST"), "{joined:?}");
    }
}

// ---------------------------------------------------------------------------
// AMTOR / SITOR-A ARQ passive monitor
// ---------------------------------------------------------------------------

use crate::navtex::{BAUD, CENTER_HZ, SHIFT_HZ, code_to_char};

/// The 35 CCIR 476 symbols used by AMTOR (indices follow the AMTOR alphabet
/// order used in the reference implementation: 0=LCS, 1..31 letters/figures,
/// 32=BETA idle, 33=ALPHA, 34=RQ).
const AMTOR_ENCODE: [u8; 35] = [
    0x6a, 0x56, 0x6c, 0x47, 0x5c, 0x4b, 0x4d, 0x4e, 0x78, 0x53, 0x55, 0x17, 0x59, 0x1b, 0x1d, 0x1e,
    0x74, 0x63, 0x65, 0x27, 0x69, 0x2b, 0x2d, 0x2e, 0x71, 0x72, 0x35, 0x36, 0x39, 0x3a, 0x3c, 0x5a,
    0x33, 0x0f, 0x66,
];
const IDX_LCS: u8 = 0;
const IDX_FIGS: u8 = 27;
const IDX_LTRS: u8 = 31;
const IDX_BETA: u8 = 32;
const IDX_ALPHA: u8 = 33;
const IDX_RQ: u8 = 34;

fn amtor_index(code: u8) -> Option<u8> {
    AMTOR_ENCODE
        .iter()
        .position(|&c| c == code)
        .map(|i| i as u8)
}

/// One decoded AMTOR ARQ event: text characters from a triple and/or a
/// control signal observed in the companion 70 ms slot.
#[derive(Clone, Debug, PartialEq)]
pub struct AmtorArqEvent {
    pub time_s: f64,
    pub text: String,
    pub control: Option<&'static str>,
}

#[derive(Clone, Copy)]
struct ArqBit {
    index: u64,
    sample: u64,
    soft: f32,
}

pub struct AmtorArqDecoder {
    sample_rate: f64,
    center_hz: f64,
    shift_hz: f64,
    total_samples: u64,
    audio: std::collections::VecDeque<f32>,
    next_center: f64,
    bit_count: u64,
    bits: std::collections::VecDeque<ArqBit>,
    cand_last: [Option<u64>; 45],
    cand_hits: [u32; 45],
    locked_phase: Option<u64>,
    next_cycle: u64,
    misses: u32,
    figures: bool,
    lowercase: bool,
}

impl AmtorArqDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        Self {
            sample_rate,
            center_hz: CENTER_HZ,
            shift_hz: SHIFT_HZ,
            total_samples: 0,
            audio: std::collections::VecDeque::new(),
            next_center: (sample_rate / BAUD) * 0.5,
            bit_count: 0,
            bits: std::collections::VecDeque::new(),
            cand_last: [None; 45],
            cand_hits: [0; 45],
            locked_phase: None,
            next_cycle: 0,
            misses: 0,
            figures: false,
            lowercase: false,
        }
    }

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

    fn bit(&self, index: u64) -> Option<ArqBit> {
        if let Some(first) = self.bits.front()
            && index < first.index
        {
            return None;
        }
        let offset = (index - self.bits.front()?.index) as usize;
        self.bits.get(offset).copied()
    }

    /// Decode a 7-bit CCIR 476 symbol starting at `start`; returns its AMTOR
    /// alphabet index if all bits are present and the code has weight four.
    fn symbol(&self, start: u64) -> Option<(u8, u64)> {
        let mut code = 0u8;
        let mut weight = 0;
        let mut sample = 0;
        for i in 0..7u64 {
            let b = self.bit(start + i)?;
            if i == 0 {
                sample = b.sample;
            }
            if b.soft > 0.0 {
                code |= 1 << i;
                weight += 1;
            }
        }
        if weight != 4 {
            return None;
        }
        amtor_index(code).map(|idx| (idx, sample))
    }

    fn handle_triple(&mut self, idxs: [u8; 3], out: &mut Vec<AmtorArqEvent>, time_s: f64) {
        if idxs == [IDX_ALPHA, IDX_ALPHA, IDX_ALPHA] {
            out.push(AmtorArqEvent {
                time_s,
                text: String::new(),
                control: Some("ALPHA_ALPHA_ALPHA"),
            });
            return;
        }
        if idxs == [IDX_BETA, IDX_ALPHA, IDX_BETA] {
            out.push(AmtorArqEvent {
                time_s,
                text: String::new(),
                control: Some("BETA_ALPHA_BETA"),
            });
            return;
        }
        if idxs == [IDX_RQ, IDX_RQ, IDX_RQ] {
            out.push(AmtorArqEvent {
                time_s,
                text: String::new(),
                control: Some("RQ_RQ_RQ"),
            });
            return;
        }
        let mut text = String::new();
        for idx in idxs {
            match idx {
                IDX_LTRS => {
                    self.figures = false;
                    self.lowercase = false;
                }
                IDX_FIGS => {
                    self.figures = true;
                    self.lowercase = false;
                }
                IDX_LCS => self.lowercase = !self.lowercase,
                IDX_BETA | IDX_ALPHA | IDX_RQ => {}
                _ => {
                    let code = AMTOR_ENCODE[idx as usize];
                    if let Some(mut ch) = code_to_char(code, self.figures) {
                        if self.lowercase && ch.is_ascii_uppercase() {
                            ch = ch.to_ascii_lowercase();
                        }
                        if ch != '\0' && ch != '\u{0007}' {
                            text.push(ch);
                        }
                    }
                }
            }
        }
        if !text.is_empty() {
            out.push(AmtorArqEvent {
                time_s,
                text,
                control: None,
            });
        }
    }

    fn step(&mut self, out: &mut Vec<AmtorArqEvent>) {
        // Process newly completed bit windows for acquisition and locked cycles.
        let latest = self.bit_count;
        if let Some(start) = latest.checked_sub(21)
            && self.locked_phase.is_none()
        {
            let triple = [
                self.symbol(start),
                self.symbol(start + 7),
                self.symbol(start + 14),
            ];
            if triple.iter().all(|s| s.is_some()) {
                let p = (start % 45) as usize;
                if self.cand_last[p] == Some(start.saturating_sub(45)) {
                    self.cand_hits[p] += 1;
                } else {
                    self.cand_hits[p] = 1;
                }
                self.cand_last[p] = Some(start);
                if self.cand_hits[p] >= 2 && self.locked_phase != Some(p as u64) {
                    self.locked_phase = Some(p as u64);
                    self.next_cycle = start.saturating_sub(45);
                    self.misses = 0;
                    self.figures = false;
                    self.lowercase = false;
                }
            }
        }
        // Decode complete locked cycles.
        loop {
            let Some(phase) = self.locked_phase else {
                break;
            };
            let s = self.next_cycle;
            if s % 45 != phase || latest < s + 28 {
                break;
            }
            let t1 = self.symbol(s);
            let t2 = self.symbol(s + 7);
            let t3 = self.symbol(s + 14);
            let ctrl = self.symbol(s + 21);
            let sample = match (t1, t2, t3) {
                (Some((_, sm)), _, _) => sm,
                _ => ctrl.map(|(_, sm)| sm).unwrap_or(0),
            };
            let time_s = sample as f64 / self.sample_rate;
            let mut got_any = false;
            if let (Some((a, _)), Some((b, _)), Some((c, _))) = (t1, t2, t3) {
                got_any = true;
                self.handle_triple([a, b, c], out, time_s);
            }
            if let Some((ci, _)) = ctrl {
                let name = match ci {
                    18 => Some("CS1"),
                    0 => Some("CS2"),
                    12 => Some("CS3"),
                    26 => Some("CS4"), // CCIR 476 0x35 (G)
                    20 => Some("CS5"), // CCIR 476 0x69 (H)
                    IDX_RQ => Some("RQ"),
                    _ => None,
                };
                if let Some(name) = name {
                    got_any = true;
                    out.push(AmtorArqEvent {
                        time_s,
                        text: String::new(),
                        control: Some(name),
                    });
                }
            }
            if got_any {
                self.misses = 0;
            } else {
                self.misses += 1;
                if self.misses >= 2 {
                    self.locked_phase = None;
                    self.cand_last = [None; 45];
                    self.cand_hits = [0; 45];
                    break;
                }
            }
            self.next_cycle = s + 45;
        }
        // Trim old bits.
        while let Some(front) = self.bits.front() {
            if latest.saturating_sub(front.index) > 400 {
                self.bits.pop_front();
            } else {
                break;
            }
        }
    }

    /// Feed FSK audio; returns decoded AMTOR ARQ text/control events.
    pub fn push(&mut self, samples: &[f32]) -> Vec<AmtorArqEvent> {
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
                self.bits.push_back(ArqBit {
                    index: self.bit_count,
                    sample: self.next_center.round() as u64,
                    soft,
                });
                self.bit_count += 1;
                self.next_center += sps;
                if self.bit_count >= 21 {
                    self.step(&mut out);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod amtor_arq_tests {
    use super::*;

    fn char_index(ch: char, figures: bool) -> Option<u8> {
        for (i, &code) in AMTOR_ENCODE.iter().enumerate() {
            if let Some(c) = code_to_char(code, figures) {
                if c == ch {
                    return Some(i as u8);
                }
            }
        }
        None
    }

    fn encode_text(text: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let mut figures = false;
        for ch in text.chars() {
            if let Some(idx) = char_index(ch, figures) {
                out.push(idx);
                continue;
            }
            let other = !figures;
            if let Some(idx) = char_index(ch, other) {
                out.push(if other { IDX_FIGS } else { IDX_LTRS });
                figures = other;
                out.push(idx);
            }
        }
        while out.len() % 3 != 0 {
            out.push(IDX_BETA);
        }
        out
    }

    fn modulate_cycles(triples: &[[u8; 3]], sample_rate: f64, start_delay: f64) -> Vec<f32> {
        let mut bits = Vec::new();
        bits.extend(std::iter::repeat_n(false, (start_delay * BAUD) as usize));
        for (cycle, triple) in triples.iter().enumerate() {
            for &idx in triple {
                let code = AMTOR_ENCODE[idx as usize];
                for i in 0..7 {
                    bits.push((code >> i) & 1 != 0);
                }
            }
            // Companion IRS control signal slot: cycle CS1/CS2/CS4/CS5.
            let cs_idx = [18usize, 0, 26, 20][cycle % 4];
            let cs = AMTOR_ENCODE[cs_idx];
            for i in 0..7 {
                bits.push((cs >> i) & 1 != 0);
            }
            bits.extend(std::iter::repeat_n(false, 17));
        }
        bits.extend(std::iter::repeat_n(false, 10));
        modulate_bits(&bits, sample_rate)
    }

    fn modulate_bits(bits: &[bool], sample_rate: f64) -> Vec<f32> {
        let mark_hz = CENTER_HZ + SHIFT_HZ;
        let space_hz = CENTER_HZ - SHIFT_HZ;
        let sps = sample_rate / BAUD;
        let mut out = Vec::new();
        let mut phase = 0.0f64;
        for (index, &bit) in bits.iter().enumerate() {
            let freq = if bit { mark_hz } else { space_hz };
            let w = 2.0 * std::f64::consts::PI * freq / sample_rate;
            let start = (index as f64 * sps).round() as usize;
            let end = (((index + 1) as f64) * sps).round() as usize;
            for _ in start..end {
                phase += w;
                out.push((phase.sin() * 0.5) as f32);
            }
        }
        out
    }

    #[test]
    fn decodes_amtor_arq_triples_and_controls() {
        let fs = 16_000.0;
        let text = "CQ DE AMTOR ARQ 123";
        let encoded = encode_text(text);
        let triples: Vec<[u8; 3]> = encoded
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let audio = modulate_cycles(&triples, fs, 0.0);
        let mut decoder = AmtorArqDecoder::new(fs);
        let mut events = Vec::new();
        for block in audio.chunks(512) {
            events.extend(decoder.push(block));
        }
        let joined: String = events.iter().map(|e| e.text.clone()).collect();
        assert!(joined.contains("CQ DE AMTOR ARQ 123"), "decoded {joined:?}");
        assert!(events.iter().any(|e| e.control == Some("CS1")));
        assert!(events.iter().any(|e| e.control == Some("CS2")));
        assert!(events.iter().any(|e| e.control == Some("CS4")));
        assert!(events.iter().any(|e| e.control == Some("CS5")));
    }

    #[test]
    fn reacquires_after_leading_offset() {
        let fs = 16_000.0;
        let encoded = encode_text("TEST ARQ");
        let triples: Vec<[u8; 3]> = encoded
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let audio = modulate_cycles(&triples, fs, 0.07);
        let mut decoder = AmtorArqDecoder::new(fs);
        let mut events = Vec::new();
        for block in audio.chunks(4096) {
            events.extend(decoder.push(block));
        }
        let joined: String = events.iter().map(|e| e.text.clone()).collect();
        assert!(joined.contains("TEST"), "decoded {joined:?}");
    }
}
