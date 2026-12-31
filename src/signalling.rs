//! In-band signalling detectors for analog FM channels: DTMF and CTCSS.
//!
//! DTMF is detected with a Goertzel bank over 30 ms sliding windows, with
//! twist/margin checks and a two-hop debounce; digit bursts are emitted when
//! the audio goes quiet.  CTCSS tones are detected from a low-passed,
//! decimated stream over 0.5 s windows, comparing 50 standard subaudible
//! tones and requiring the same tone for two consecutive windows.

use crate::afsk::Biquad;

/// The 50 standard CTCSS tones in Hz.
pub const CTCSS_TONES: [f32; 50] = [
    67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2,
    110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 151.4, 156.7, 159.8, 162.2,
    165.5, 167.9, 171.3, 173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5,
    206.5, 210.7, 218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1,
];

const DTMF_LOW: [f32; 4] = [697.0, 770.0, 852.0, 941.0];
const DTMF_HIGH: [f32; 4] = [1209.0, 1336.0, 1477.0, 1633.0];
const DTMF_KEYS: [[char; 4]; 4] = [
    ['1', '2', '3', 'A'],
    ['4', '5', '6', 'B'],
    ['7', '8', '9', 'C'],
    ['*', '0', '#', 'D'],
];

const SELCALL_TONES: [f32; 16] = [
    2400.0, 1060.0, 1160.0, 1270.0, 1400.0, 1530.0, 1670.0, 1830.0, 2000.0, 2200.0, 2800.0, 810.0,
    970.0, 885.0, 2600.0, 680.0,
];

/// 104 standard DCS 9-bit codes (stored as binary values; display in octal).
const DCS_CODES: [u16; 104] = [
    19, 21, 22, 25, 26, 30, 35, 39, 41, 43, 44, 53, 57, 58, 59, 60, 76, 77, 78, 82, 85, 89, 90, 92,
    99, 101, 106, 109, 110, 114, 117, 122, 124, 133, 138, 147, 149, 150, 163, 164, 165, 166, 169,
    170, 173, 177, 179, 181, 182, 185, 188, 198, 201, 205, 213, 217, 218, 227, 230, 233, 238, 244,
    245, 249, 265, 266, 267, 275, 281, 282, 293, 294, 298, 300, 301, 306, 308, 309, 310, 323, 326,
    334, 339, 342, 346, 358, 373, 390, 394, 404, 407, 409, 410, 428, 434, 436, 451, 458, 467, 473,
    474, 476, 483, 492,
];

#[derive(Clone, Debug, PartialEq)]
pub enum SignallingKind {
    Dtmf { digits: String },
    Ctcss { tone_hz: f32 },
    Selcall { digits: String },
    Dcs { code: String, inverted: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SignallingEvent {
    pub time_s: f64,
    pub kind: SignallingKind,
    pub summary: String,
    pub fields: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct SignallingConfig {
    pub dtmf: bool,
    pub ctcss: bool,
    pub selcall: bool,
    pub dcs: bool,
}

impl Default for SignallingConfig {
    fn default() -> Self {
        Self {
            dtmf: true,
            ctcss: true,
            selcall: true,
            dcs: true,
        }
    }
}

/// Goertzel power at frequency `hz` for a real window; normalised so a pure
/// sine of amplitude A yields about (A*N/2)^2.
fn dcs_extract(shift: u32) -> Option<(u16, bool)> {
    let sr = shift & 0x7FFFFF;
    let data12 = (sr >> 11) as u16;
    if (data12 & 0xE00) == 0x800 {
        let code = data12 & 0x1FF;
        if dcs_golay_ok(sr) && DCS_CODES.contains(&code) {
            return Some((code, false));
        }
    }
    let comp = sr ^ 0x7FFFFF;
    let data12 = (comp >> 11) as u16;
    if (data12 & 0xE00) == 0x800 {
        let code = data12 & 0x1FF;
        if dcs_golay_ok(comp) && DCS_CODES.contains(&code) {
            return Some((code, true));
        }
    }
    None
}

fn dcs_golay_ok(codeword: u32) -> bool {
    let mut remainder = codeword & 0x7FFFFF;
    for i in (0..12).rev() {
        if remainder & (1u32 << (i + 11)) != 0 {
            remainder ^= 0xC75u32 << i;
        }
    }
    remainder == 0
}

#[cfg(test)]
fn dcs_golay_encode(data12: u16) -> u32 {
    let mut codeword = (data12 as u32 & 0xFFF) << 11;
    let mut remainder = codeword;
    for i in (0..12).rev() {
        if remainder & (1u32 << (i + 11)) != 0 {
            remainder ^= 0xC75u32 << i;
        }
    }
    codeword |= remainder & 0x7FF;
    codeword
}

fn goertzel(samples: &[f32], sample_rate: f64, hz: f64) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    for &x in samples {
        let s0 = x as f64 + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0)
}

pub struct SignallingDecoder {
    sample_rate: f64,
    config: SignallingConfig,
    total_samples: u64,
    // DTMF sliding window.
    dtmf_window: Vec<f32>,
    dtmf_window_len: usize,
    dtmf_hop: usize,
    dtmf_since_hop: usize,
    dtmf_candidate: Option<(char, u8)>,
    dtmf_current: Option<char>,
    dtmf_sequence: String,
    dtmf_seq_start: Option<f64>,
    dtmf_silence_hops: usize,
    dtmf_ring_pos: usize,
    // CTCSS decimated stream.
    ctcss_lp: [Biquad; 2],
    ctcss_decim: usize,
    ctcss_phase: usize,
    ctcss_buf: Vec<f32>,
    ctcss_window: usize,
    ctcss_hop: usize,
    ctcss_since_eval: usize,
    ctcss_candidate: Option<(usize, u8)>,
    ctcss_active: Option<usize>,
    ctcss_missing: u8,
    // Five-tone selcall detection over 40 ms sliding windows.
    selcall_window: Vec<f32>,
    selcall_ring_pos: usize,
    selcall_window_len: usize,
    selcall_hop: usize,
    selcall_since_hop: usize,
    selcall_last_tone: Option<usize>,
    selcall_sequence: String,
    selcall_seq_start: Option<f64>,
    selcall_silence: usize,
    // DCS: 134.4 bps NRZ Golay(23,12) codewords.
    dcs_dc_x1: f32,
    dcs_dc_y1: f32,
    dcs_lp: Biquad,
    dcs_env: f32,
    dcs_last_bit: bool,
    dcs_phase: f64,
    dcs_prev_input: bool,
    dcs_shift: u32,
    dcs_total_bits: u64,
    dcs_match: Option<(u16, bool)>,
    dcs_match_count: u8,
    dcs_bits_since_match: i32,
    dcs_confirmed: Option<(u16, bool)>,
    dcs_reported: Option<(u16, bool)>,
    dcs_last_match_sample: u64,
}

impl SignallingDecoder {
    pub fn new(sample_rate: f64, config: &SignallingConfig) -> Self {
        // Use the caller's actual rate: silently substituting a higher rate
        // would scale every filter, window and reported timestamp wrong.
        let sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            8_000.0
        };
        let dtmf_window_len = (sample_rate * 0.030).round() as usize;
        let dtmf_hop = (sample_rate * 0.010).round().max(1.0) as usize;
        let ctcss_decim = ((sample_rate / 2000.0).round() as usize).max(1);
        let ctcss_rate = sample_rate / ctcss_decim as f64;
        let ctcss_window = (ctcss_rate * 0.5).round().max(64.0) as usize;
        let ctcss_hop = (ctcss_window / 2).max(1);
        let lp = || {
            [
                Biquad::lowpass(sample_rate, 320.0, 0.707),
                Biquad::lowpass(sample_rate, 320.0, 0.707),
            ]
        };
        let selcall_window_len = (sample_rate * 0.040).round() as usize;
        let selcall_hop = (sample_rate * 0.010).round().max(1.0) as usize;
        Self {
            sample_rate,
            config: config.clone(),
            total_samples: 0,
            dtmf_window: vec![0.0; dtmf_window_len],
            dtmf_window_len,
            dtmf_hop,
            dtmf_since_hop: 0,
            dtmf_candidate: None,
            dtmf_current: None,
            dtmf_sequence: String::new(),
            dtmf_seq_start: None,
            dtmf_silence_hops: 0,
            dtmf_ring_pos: 0,
            ctcss_lp: lp(),
            ctcss_decim,
            ctcss_phase: 0,
            ctcss_buf: Vec::with_capacity(ctcss_window * 2),
            ctcss_window,
            ctcss_hop,
            ctcss_since_eval: 0,
            ctcss_candidate: None,
            ctcss_active: None,
            ctcss_missing: 0,
            selcall_window: vec![0.0; selcall_window_len],
            selcall_ring_pos: 0,
            selcall_window_len,
            selcall_hop,
            selcall_since_hop: 0,
            selcall_last_tone: None,
            selcall_sequence: String::new(),
            selcall_seq_start: None,
            selcall_silence: 0,
            dcs_dc_x1: 0.0,
            dcs_dc_y1: 0.0,
            dcs_lp: Biquad::lowpass(sample_rate, 300.0, 0.707),
            dcs_env: 0.0,
            dcs_last_bit: false,
            dcs_phase: 0.0,
            dcs_prev_input: false,
            dcs_shift: 0,
            dcs_total_bits: 0,
            dcs_match: None,
            dcs_match_count: 0,
            dcs_bits_since_match: -1,
            dcs_confirmed: None,
            dcs_reported: None,
            dcs_last_match_sample: 0,
        }
    }

    /// Effective sample rate used for filters and timestamps.
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<SignallingEvent> {
        let mut out = Vec::new();
        for &sample in samples {
            let n = self.total_samples;
            self.total_samples += 1;
            if self.config.dtmf {
                self.push_dtmf(sample, n, &mut out);
            }
            if self.config.ctcss {
                self.push_ctcss(sample, &mut out);
            }
            if self.config.selcall {
                self.push_selcall(sample, n, &mut out);
            }
            if self.config.dcs {
                self.push_dcs(sample, n, &mut out);
            }
        }
        out
    }

    fn push_dcs(&mut self, sample: f32, n: u64, out: &mut Vec<SignallingEvent>) {
        let alpha = (1.0 - 2.0 * std::f64::consts::PI * 5.0 / self.sample_rate) as f32;
        let y = sample - self.dcs_dc_x1 + alpha * self.dcs_dc_y1;
        self.dcs_dc_x1 = sample;
        self.dcs_dc_y1 = y;
        let filtered = self.dcs_lp.process(y);
        let magnitude = filtered.abs();
        if magnitude > self.dcs_env {
            self.dcs_env += (magnitude - self.dcs_env) * 0.02;
        } else {
            self.dcs_env += (magnitude - self.dcs_env) * 1e-5;
        }
        let threshold = (0.2 * self.dcs_env).max(1e-5);
        if filtered > threshold {
            self.dcs_last_bit = true;
        } else if filtered < -threshold {
            self.dcs_last_bit = false;
        }
        let bit = self.dcs_last_bit;
        let period = self.sample_rate / 134.4;
        if bit != self.dcs_prev_input {
            let mut error = self.dcs_phase;
            if error >= 0.5 {
                error -= 1.0;
            }
            self.dcs_phase -= error * 0.25;
        }
        self.dcs_prev_input = bit;
        let previous_phase = self.dcs_phase;
        self.dcs_phase += 1.0 / period;
        if self.dcs_phase >= 1.0 {
            self.dcs_phase -= 1.0;
        }
        if previous_phase < 0.5 && self.dcs_phase >= 0.5 {
            self.dcs_shift = ((self.dcs_shift >> 1) | (u32::from(bit) << 22)) & 0x7FFFFF;
            self.dcs_total_bits += 1;
        } else {
            return;
        }
        if self.dcs_total_bits < 23 {
            return;
        }
        if self.dcs_bits_since_match >= 0 {
            self.dcs_bits_since_match += 1;
            if self.dcs_bits_since_match < 23 {
                return;
            }
        }
        if let Some(found) = dcs_extract(self.dcs_shift) {
            if self.dcs_bits_since_match == 23 && self.dcs_match == Some(found) {
                self.dcs_match_count = self.dcs_match_count.saturating_add(1);
            } else {
                self.dcs_match = Some(found);
                self.dcs_match_count = 1;
            }
            self.dcs_bits_since_match = 0;
            self.dcs_last_match_sample = n;
            if self.dcs_match_count >= 3 {
                self.dcs_confirmed = Some(found);
                if self.dcs_reported != Some(found) {
                    self.dcs_reported = Some(found);
                    let (code, inverted) = found;
                    let label = format!("{:03o}", code);
                    out.push(SignallingEvent {
                        time_s: n as f64 / self.sample_rate,
                        kind: SignallingKind::Dcs {
                            code: label.clone(),
                            inverted,
                        },
                        summary: format!(
                            "DCS {label}{}",
                            if inverted { " (inverted)" } else { "" }
                        ),
                        fields: vec![
                            ("Code".to_owned(), label),
                            (
                                "Polarity".to_owned(),
                                if inverted { "inverted" } else { "normal" }.to_owned(),
                            ),
                        ],
                    });
                }
            }
        } else if self.dcs_bits_since_match >= 23 {
            self.dcs_match = None;
            self.dcs_match_count = 0;
            self.dcs_bits_since_match = -1;
        }
        if self.dcs_reported.is_some()
            && n.saturating_sub(self.dcs_last_match_sample) > self.sample_rate as u64
        {
            self.dcs_reported = None;
            self.dcs_confirmed = None;
            self.dcs_match_count = 0;
            self.dcs_bits_since_match = -1;
        }
    }

    fn push_selcall(&mut self, sample: f32, n: u64, out: &mut Vec<SignallingEvent>) {
        self.selcall_window[self.selcall_ring_pos] = sample;
        self.selcall_ring_pos += 1;
        if self.selcall_ring_pos == self.selcall_window_len {
            self.selcall_ring_pos = 0;
        }
        self.selcall_since_hop += 1;
        if self.selcall_since_hop < self.selcall_hop || n as usize + 1 < self.selcall_window_len {
            return;
        }
        self.selcall_since_hop = 0;
        let mut window = Vec::with_capacity(self.selcall_window_len);
        window.extend_from_slice(&self.selcall_window[self.selcall_ring_pos..]);
        window.extend_from_slice(&self.selcall_window[..self.selcall_ring_pos]);
        let energy: f64 = window.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let mut tone = None;
        if energy > 1e-8 {
            let nf = window.len() as f64;
            let mut powers = [0.0f64; 16];
            for (i, &hz) in SELCALL_TONES.iter().enumerate() {
                powers[i] = goertzel(&window, self.sample_rate, hz as f64) / (nf * energy);
            }
            let mut best = 0usize;
            for i in 1..16 {
                if powers[i] > powers[best] {
                    best = i;
                }
            }
            let power = powers[best];
            let second = powers
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != best)
                .map(|(_, &p)| p)
                .fold(0.0f64, f64::max);
            if power >= 0.35 && power >= 10.0 * second {
                tone = Some(best);
            }
        }
        match tone {
            Some(index) => {
                self.selcall_silence = 0;
                if self.selcall_last_tone != Some(index) {
                    self.selcall_last_tone = Some(index);
                    if self.selcall_seq_start.is_none() {
                        self.selcall_seq_start = Some(n as f64 / self.sample_rate);
                    }
                    let ch = char::from_digit(index as u32, 16)
                        .map(|c| c.to_ascii_uppercase())
                        .unwrap_or('?');
                    self.selcall_sequence.push(ch);
                }
            }
            None => {
                self.selcall_last_tone = None;
                if self.selcall_seq_start.is_some() {
                    self.selcall_silence += 1;
                    if self.selcall_silence >= 6 && !self.selcall_sequence.is_empty() {
                        let digits = std::mem::take(&mut self.selcall_sequence);
                        let time_s = self
                            .selcall_seq_start
                            .take()
                            .unwrap_or(self.total_samples as f64 / self.sample_rate);
                        let fields = vec![
                            ("System".to_owned(), "ZVEI (5-tone)".to_owned()),
                            ("Digits".to_owned(), digits.clone()),
                            ("Length".to_owned(), digits.len().to_string()),
                        ];
                        out.push(SignallingEvent {
                            time_s,
                            summary: format!("SELCALL {digits}"),
                            kind: SignallingKind::Selcall {
                                digits: digits.clone(),
                            },
                            fields,
                        });
                        self.selcall_silence = 0;
                    }
                }
            }
        }
    }

    fn push_dtmf(&mut self, sample: f32, n: u64, out: &mut Vec<SignallingEvent>) {
        self.dtmf_window[self.dtmf_ring_pos] = sample;
        self.dtmf_ring_pos += 1;
        if self.dtmf_ring_pos == self.dtmf_window_len {
            self.dtmf_ring_pos = 0;
        }
        self.dtmf_since_hop += 1;
        if self.dtmf_since_hop < self.dtmf_hop {
            return;
        }
        self.dtmf_since_hop = 0;
        if n as usize + 1 < self.dtmf_window_len {
            return;
        }
        // Unwrap the ring into chronological order for Goertzel.
        let mut window = Vec::with_capacity(self.dtmf_window_len);
        window.extend_from_slice(&self.dtmf_window[self.dtmf_ring_pos..]);
        window.extend_from_slice(&self.dtmf_window[..self.dtmf_ring_pos]);
        let energy: f64 = window.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if energy < 1e-9 {
            self.dtmf_no_digit(out);
            return;
        }
        let nf = window.len() as f64;
        let mut low_power = [0.0f64; 4];
        let mut high_power = [0.0f64; 4];
        for (i, &hz) in DTMF_LOW.iter().enumerate() {
            low_power[i] = goertzel(&window, self.sample_rate, hz as f64) / (nf * energy);
        }
        for (i, &hz) in DTMF_HIGH.iter().enumerate() {
            high_power[i] = goertzel(&window, self.sample_rate, hz as f64) / (nf * energy);
        }
        let mut low_best = 0usize;
        let mut high_best = 0usize;
        let mut low_second = 0.0f64;
        let mut high_second = 0.0f64;
        for i in 0..4 {
            if low_power[i] > low_power[low_best] {
                low_best = i;
            }
            if high_power[i] > high_power[high_best] {
                high_best = i;
            }
        }
        for i in 0..4 {
            if i != low_best {
                low_second = low_second.max(low_power[i]);
            }
            if i != high_best {
                high_second = high_second.max(high_power[i]);
            }
        }
        let pl = low_power[low_best];
        let ph = high_power[high_best];
        let valid = pl >= 0.06
            && ph >= 0.06
            && pl + ph >= 0.25
            && pl >= 2.0 * low_second
            && ph >= 2.0 * high_second;
        if valid {
            let digit = DTMF_KEYS[low_best][high_best];
            self.dtmf_silence_hops = 0;
            match self.dtmf_candidate {
                Some((candidate, count)) if candidate == digit => {
                    let count = count + 1;
                    if count >= 2 {
                        self.dtmf_candidate = None;
                        if self.dtmf_current != Some(digit) {
                            self.dtmf_current = Some(digit);
                            if self.dtmf_sequence.is_empty() {
                                self.dtmf_seq_start = Some(n as f64 / self.sample_rate);
                            }
                            self.dtmf_sequence.push(digit);
                        }
                    } else {
                        self.dtmf_candidate = Some((digit, count));
                    }
                }
                _ => {
                    self.dtmf_candidate = Some((digit, 1));
                }
            }
        } else {
            self.dtmf_no_digit(out);
        }
    }

    fn dtmf_no_digit(&mut self, out: &mut Vec<SignallingEvent>) {
        self.dtmf_candidate = None;
        self.dtmf_current = None;
        self.dtmf_silence_hops += 1;
        if self.dtmf_silence_hops >= 10 && !self.dtmf_sequence.is_empty() {
            let digits = std::mem::take(&mut self.dtmf_sequence);
            let time_s = self
                .dtmf_seq_start
                .take()
                .unwrap_or(self.total_samples as f64 / self.sample_rate);
            let fields = vec![
                ("Digits".to_owned(), digits.clone()),
                ("Length".to_owned(), digits.len().to_string()),
            ];
            out.push(SignallingEvent {
                time_s,
                summary: format!("DTMF {digits}"),
                kind: SignallingKind::Dtmf {
                    digits: digits.clone(),
                },
                fields,
            });
        }
    }

    fn push_ctcss(&mut self, sample: f32, out: &mut Vec<SignallingEvent>) {
        let mut y = sample;
        y = self.ctcss_lp[0].process(y);
        y = self.ctcss_lp[1].process(y);
        self.ctcss_phase += 1;
        if self.ctcss_phase < self.ctcss_decim {
            return;
        }
        self.ctcss_phase = 0;
        self.ctcss_buf.push(y);
        if self.ctcss_buf.len() < self.ctcss_window {
            return;
        }
        self.ctcss_since_eval += 1;
        if self.ctcss_since_eval < self.ctcss_hop {
            // Pop the oldest so the buffer stays at window length; sliding
            // evaluation happens once per hop.
            self.ctcss_buf.remove(0);
            return;
        }
        self.ctcss_since_eval = 0;
        let rate = self.sample_rate / self.ctcss_decim as f64;
        let energy: f64 = self
            .ctcss_buf
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum();
        let mut best: Option<(usize, f64)> = None;
        let mut second = 0.0f64;
        if energy > 1e-8 {
            let nf = self.ctcss_buf.len() as f64;
            for (i, &tone) in CTCSS_TONES.iter().enumerate() {
                let power = goertzel(&self.ctcss_buf, rate, tone as f64) / (nf * energy);
                if best.is_none_or(|(_, b)| power > b) {
                    if let Some((_, previous)) = best {
                        second = second.max(previous);
                    }
                    best = Some((i, power));
                } else {
                    second = second.max(power);
                }
            }
        }
        let detected = best
            .and_then(|(index, power)| (power >= 0.16 && power >= 2.0 * second).then_some(index));
        match (detected, self.ctcss_candidate) {
            (Some(index), Some((candidate, count))) if candidate == index => {
                if count + 1 >= 2 {
                    self.ctcss_candidate = None;
                    self.ctcss_missing = 0;
                    if self.ctcss_active != Some(index) {
                        self.ctcss_active = Some(index);
                        let tone = CTCSS_TONES[index];
                        out.push(SignallingEvent {
                            time_s: self.total_samples as f64 / self.sample_rate,
                            kind: SignallingKind::Ctcss { tone_hz: tone },
                            summary: format!("CTCSS {tone:.1} Hz"),
                            fields: vec![
                                ("Tone".to_owned(), format!("{tone:.1} Hz")),
                                ("Standard index".to_owned(), (index + 1).to_string()),
                            ],
                        });
                    }
                } else {
                    self.ctcss_candidate = Some((index, count + 1));
                }
            }
            (Some(index), _) => {
                self.ctcss_candidate = Some((index, 1));
            }
            (None, _) => {
                self.ctcss_candidate = None;
                if self.ctcss_active.is_some() {
                    self.ctcss_missing += 1;
                    if self.ctcss_missing >= 2 {
                        self.ctcss_active = None;
                        self.ctcss_missing = 0;
                    }
                }
            }
        }
        // Keep a sliding window for the next evaluation.
        let drop = self.ctcss_hop.min(self.ctcss_buf.len());
        self.ctcss_buf.drain(..drop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_dtmf(digits: &str, sample_rate: f64) -> Vec<f32> {
        let mut out = Vec::new();
        let tone_ms = 60.0;
        let gap_ms = 40.0;
        let row_col = |ch: char| -> Option<(usize, usize)> {
            for (r, row) in DTMF_KEYS.iter().enumerate() {
                for (c, &key) in row.iter().enumerate() {
                    if key == ch {
                        return Some((r, c));
                    }
                }
            }
            None
        };
        let push_tone = |out: &mut Vec<f32>, r: Option<usize>, c: Option<usize>, ms: f64| {
            let count = (sample_rate * ms / 1000.0) as usize;
            for i in 0..count {
                let t = i as f64 / sample_rate;
                let sample = match (r, c) {
                    (Some(r), Some(c)) => {
                        let a = 2.0 * std::f64::consts::PI * DTMF_LOW[r] as f64 * t;
                        let b = 2.0 * std::f64::consts::PI * DTMF_HIGH[c] as f64 * t;
                        0.25 * (a.sin() + b.sin())
                    }
                    _ => 0.0,
                };
                out.push(sample as f32);
            }
        };
        push_tone(&mut out, None, None, 100.0);
        for ch in digits.chars() {
            let (r, c) = row_col(ch).expect("digit");
            push_tone(&mut out, Some(r), Some(c), tone_ms);
            push_tone(&mut out, None, None, gap_ms);
        }
        push_tone(&mut out, None, None, 150.0);
        out
    }

    #[test]
    fn decodes_dtmf_burst() {
        let fs = 48_000.0;
        let audio = encode_dtmf("123#", fs);
        let mut decoder = SignallingDecoder::new(fs, &SignallingConfig::default());
        let mut events = Vec::new();
        for block in audio.chunks(512) {
            events.extend(decoder.push(block));
        }
        let dtmf: Vec<&str> = events
            .iter()
            .filter_map(|event| match &event.kind {
                SignallingKind::Dtmf { digits } => Some(digits.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(dtmf, ["123#"], "{events:?}");
    }

    #[test]
    fn decodes_ctcss_tone() {
        let fs = 48_000.0;
        // 1.5 s of a 100 Hz subaudible tone with a little noise.
        let mut audio = Vec::new();
        let mut noise = 0x1234_5678u32;
        for i in 0..(fs * 1.5) as usize {
            noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (noise >> 8) as f32 / (1 << 24) as f32 - 0.5;
            let tone = 0.25 * (2.0 * std::f32::consts::PI * 100.0 * i as f32 / fs as f32).sin();
            audio.push(tone + n * 0.02);
        }
        let mut decoder = SignallingDecoder::new(fs, &SignallingConfig::default());
        let mut events = Vec::new();
        for block in audio.chunks(1024) {
            events.extend(decoder.push(block));
        }
        let ctcss: Vec<f32> = events
            .iter()
            .filter_map(|event| match event.kind {
                SignallingKind::Ctcss { tone_hz } => Some(tone_hz),
                _ => None,
            })
            .collect();
        assert_eq!(ctcss, [100.0], "{events:?}");
    }

    #[test]
    fn ignores_noise_and_silence() {
        let fs = 48_000.0;
        let mut audio = Vec::new();
        let mut noise = 0xDEAD_BEEFu32;
        for _ in 0..(fs * 1.0) as usize {
            noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
            audio.push(((noise >> 8) as f32 / (1 << 24) as f32 - 0.5) * 0.1);
        }
        let mut decoder = SignallingDecoder::new(fs, &SignallingConfig::default());
        let mut events = Vec::new();
        for block in audio.chunks(1024) {
            events.extend(decoder.push(block));
        }
        assert!(events.is_empty(), "{events:?}");
    }

    #[test]
    fn decodes_zvei_selcall_sequence() {
        let fs = 48_000.0;
        let mut audio = Vec::new();
        let digits = "12345";
        let tone_ms = 70.0;
        for ch in digits.chars() {
            let index = ch.to_digit(16).unwrap() as usize;
            let freq = SELCALL_TONES[index];
            let count = (fs * tone_ms / 1000.0) as usize;
            for i in 0..count {
                let t = i as f64 / fs;
                audio.push((0.4 * (2.0 * std::f64::consts::PI * freq as f64 * t).sin()) as f32);
            }
        }
        audio.extend(std::iter::repeat_n(0.0f32, (fs * 0.25) as usize));
        let mut decoder = SignallingDecoder::new(fs, &SignallingConfig::default());
        let mut events = Vec::new();
        for block in audio.chunks(512) {
            events.extend(decoder.push(block));
        }
        let selcall: Vec<&str> = events
            .iter()
            .filter_map(|event| match &event.kind {
                SignallingKind::Selcall { digits } => Some(digits.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(selcall, [digits], "{events:?}");
    }

    #[test]
    fn decodes_dcs_code() {
        let fs = 48_000.0;
        let code9: u16 = 0o023;
        let cw = dcs_golay_encode(0x800 | code9);
        let mut audio = Vec::new();
        let period = fs / 134.4;
        let mut phase = 0.0f64;
        let mut bit_index = 0usize;
        for _ in 0..(fs as usize * 2) {
            let bit = (cw >> bit_index) & 1 != 0;
            audio.push(if bit { 0.25f32 } else { -0.25f32 });
            phase += 1.0;
            if phase >= period {
                phase -= period;
                bit_index = (bit_index + 1) % 23;
            }
        }
        let mut decoder = SignallingDecoder::new(fs, &SignallingConfig::default());
        let mut events = Vec::new();
        for block in audio.chunks(1024) {
            events.extend(decoder.push(block));
        }
        let dcs: Vec<(&str, bool)> = events
            .iter()
            .filter_map(|event| match &event.kind {
                SignallingKind::Dcs { code, inverted } => Some((code.as_str(), *inverted)),
                _ => None,
            })
            .collect();
        assert_eq!(dcs, [("023", false)], "{events:?}");
    }

    #[test]
    fn low_sample_rate_is_preserved_not_clamped() {
        let decoder = SignallingDecoder::new(4_000.0, &SignallingConfig::default());
        assert_eq!(decoder.sample_rate(), 4_000.0);
        let audio = encode_dtmf("5", 4_000.0);
        let mut decoder = SignallingDecoder::new(4_000.0, &SignallingConfig::default());
        let mut events = Vec::new();
        for block in audio.chunks(128) {
            events.extend(decoder.push(block));
        }
        let dtmf: Vec<&str> = events
            .iter()
            .filter_map(|event| match &event.kind {
                SignallingKind::Dtmf { digits } => Some(digits.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(dtmf, ["5"], "{events:?}");
    }
}
