//! Streaming BPSK31 decoder.
//!
//! PSK31 is differential BPSK at 31.25 symbols/s on an SSB audio carrier.
//! A 180° phase reversal carries a binary zero and no change carries a one;
//! the bit stream is Varicode encoded (characters separated by `00`).  This
//! decoder mixes the audio down at the expected carrier, recovers symbol
//! timing with a Gardner error detector, decodes bits differentially (so
//! there is no absolute carrier-phase ambiguity) and tracks carrier frequency
//! from the squared consecutive-symbol product.

use crate::afsk::Biquad;

#[path = "mfsk16_tables.rs"]
mod mfsk_tables;
#[cfg(test)]
use mfsk_tables::MFSK_VARICODE;
use mfsk_tables::MFSK_VARIDECODE;

pub const BAUD: f64 = 31.25;

/// PSK31 Varicode table (ASCII 0..=127), from the G3PLX specification.
const VARICODE: [&str; 128] = [
    "1010101011",
    "1011011011",
    "1011101101",
    "1101110111",
    "1011101011",
    "1101011111",
    "1011101111",
    "1011111101",
    "1011111111",
    "11101111",
    "11101",
    "1101101111",
    "1011011101",
    "11111",
    "1101110101",
    "1110101011",
    "1011110111",
    "1011110101",
    "1110101101",
    "1110101111",
    "1101011011",
    "1101101011",
    "1101101101",
    "1101010111",
    "1101111011",
    "1101111101",
    "1110110111",
    "1101010101",
    "1101011101",
    "1110111011",
    "1011111011",
    "1101111111",
    "1",
    "111111111",
    "101011111",
    "111110101",
    "111011011",
    "1011010101",
    "1010111011",
    "101111111",
    "11111011",
    "11110111",
    "101101111",
    "111011111",
    "1110101",
    "110101",
    "1010111",
    "110101111",
    "10110111",
    "10111101",
    "11101101",
    "11111111",
    "101110111",
    "101011011",
    "101101011",
    "110101101",
    "110101011",
    "110110111",
    "11110101",
    "110111101",
    "111101101",
    "1010101",
    "111010111",
    "1010101111",
    "1010111101",
    "1111101",
    "11101011",
    "10101101",
    "10110101",
    "1110111",
    "11011011",
    "11111101",
    "101010101",
    "1111111",
    "111111101",
    "101111101",
    "11010111",
    "10111011",
    "11011101",
    "10101011",
    "11010101",
    "111011101",
    "10101111",
    "1101111",
    "1101101",
    "101010111",
    "110110101",
    "101011101",
    "101110101",
    "101111011",
    "1010101101",
    "111110111",
    "111101111",
    "111111011",
    "1010111111",
    "101101101",
    "1011011111",
    "1011",
    "1011111",
    "101111",
    "101101",
    "11",
    "111101",
    "1011011",
    "101011",
    "1101",
    "111101011",
    "10111111",
    "11011",
    "111011",
    "1111",
    "111",
    "111111",
    "110111111",
    "10101",
    "10111",
    "101",
    "110111",
    "1111011",
    "1101011",
    "11011111",
    "1011101",
    "111010101",
    "1010110111",
    "110111011",
    "1010110101",
    "1011010111",
    "1110110101",
];

pub fn varicode_char(code: &str) -> Option<char> {
    VARICODE
        .iter()
        .position(|entry| *entry == code)
        .map(|index| index as u8 as char)
}

pub fn char_varicode(ch: char) -> Option<&'static str> {
    let code = ch as u32;
    if code < 128 {
        Some(VARICODE[code as usize])
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub struct Psk31Config {
    /// Expected audio carrier frequency in Hz (the user tunes the signal to
    /// this pitch; small offsets within roughly ±baud/4 Hz are tracked).
    pub tone_hz: f64,
    /// Symbol rate: 31.25 for PSK31, 62.5 for PSK63, 125 for PSK125.
    pub baud: f64,
}

impl Default for Psk31Config {
    fn default() -> Self {
        Self {
            tone_hz: 1000.0,
            baud: BAUD,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Psk31Message {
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
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }
    fn dot(self, other: Self) -> f32 {
        self.re * other.re + self.im * other.im
    }
}

pub struct Psk31Decoder {
    sample_rate: f64,
    baud: f64,
    qpsk: bool,
    viterbi: Option<QpskViterbi>,
    pskr: Option<Box<PskrState>>,
    psk8: bool,
    psk8_shreg: u32,
    psk8_fec: Option<Box<PskrState>>,
    sps: f64,
    /// Nominal carrier plus tracked frequency correction in Hz.
    tone_hz: f64,
    corr_hz: f64,
    osc: Cf,
    rot: Cf,
    osc_count: u32,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    ring: Vec<Cf>,
    ring_mask: usize,
    total_samples: u64,
    next_symbol: f64,
    prev_symbol: Option<Cf>,
    peak: f32,
    afc_acc: Cf,
    code: String,
    zeros: u8,
    line: String,
    line_start: Option<f64>,
    last_char_sample: u64,
}

impl Psk31Decoder {
    pub fn new(sample_rate: f64, config: &Psk31Config) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let baud = config.baud.clamp(10.0, 2000.0);
        let tone_hz = config.tone_hz.clamp(100.0, sample_rate * 0.45);
        let sps = sample_rate / baud;
        let ring_len = ((sps * 4.0).ceil() as usize).next_power_of_two().max(1024);
        let cutoff = (baud * 1.6).clamp(20.0, (sample_rate * 0.35).min(2500.0));
        let lp = || {
            [
                Biquad::lowpass(sample_rate, cutoff, 0.707),
                Biquad::lowpass(sample_rate, cutoff, 0.707),
            ]
        };
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        Self {
            sample_rate,
            baud,
            qpsk: false,
            viterbi: None,
            pskr: None,
            psk8: false,
            psk8_shreg: 1,
            psk8_fec: None,
            sps,
            tone_hz,
            corr_hz: 0.0,
            osc: Cf::new(1.0, 0.0),
            rot: Cf::new(w.cos() as f32, w.sin() as f32),
            osc_count: 0,
            lp_i: lp(),
            lp_q: lp(),
            ring: vec![Cf::default(); ring_len],
            ring_mask: ring_len - 1,
            total_samples: 0,
            next_symbol: sps * 0.5,
            prev_symbol: None,
            peak: 0.0,
            afc_acc: Cf::default(),
            code: String::new(),
            zeros: 0,
            line: String::new(),
            line_start: None,
            last_char_sample: 0,
        }
    }

    /// Construct a QPSK31 decoder (rate-1/2 convolutional FEC, K=5).
    pub fn new_qpsk(sample_rate: f64, config: &Psk31Config) -> Self {
        let mut decoder = Self::new(sample_rate, config);
        decoder.qpsk = true;
        decoder.viterbi = Some(QpskViterbi::new());
        decoder
    }

    /// Construct a PSK63F decoder (BPSK63 + K=7 rate-1/2 FEC + MFSK varicode).
    pub fn new_psk63f(sample_rate: f64, config: &Psk31Config) -> Self {
        Self::new_psk_r(sample_rate, 62.5, config)
    }

    /// Construct a PSK-R decoder (BPSK at `baud` with K=7 rate-1/2 FEC,
    /// 2x2xN interleaver for PSK125R and faster, and MFSK varicode).
    pub fn new_psk_r(sample_rate: f64, baud: f64, config: &Psk31Config) -> Self {
        let mut config = config.clone();
        config.baud = baud;
        let mut decoder = Self::new(sample_rate, &config);
        decoder.pskr = Some(Box::new(PskrState::new(baud)));
        decoder
    }

    /// Construct an 8PSK (non-FEC) decoder using differential Gray-less
    /// 8-phase mapping and IZ8BLY MFSK varicode.
    pub fn new_8psk(sample_rate: f64, baud: f64, config: &Psk31Config) -> Self {
        let mut config = config.clone();
        config.baud = baud;
        let mut decoder = Self::new(sample_rate, &config);
        let cutoff = (baud * 1.2).clamp(50.0, (decoder.sample_rate * 0.35).min(2500.0));
        decoder.lp_i = [
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
        ];
        decoder.lp_q = [
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
        ];
        let delay =
            std::f64::consts::SQRT_2 * decoder.sample_rate / (std::f64::consts::PI * cutoff);
        decoder.next_symbol = ((decoder.next_symbol + delay).round() - 1.0).max(0.0);
        decoder.psk8 = true;
        decoder.psk8_shreg = 1;
        decoder
    }

    /// Construct a punctured FEC 8PSK decoder (8PSK1000F / 8PSK1200F:
    /// K=7 rate-1/2 convolutional code with 2/3 puncturing, Gray-mapped
    /// differential 8PSK, 2x2x512 interleaver and IZ8BLY MFSK varicode).
    pub fn new_8psk_f(sample_rate: f64, baud: f64, config: &Psk31Config) -> Self {
        let mut config = config.clone();
        config.baud = baud;
        let mut decoder = Self::new(sample_rate, &config);
        let cutoff = (baud * 1.2).clamp(50.0, (decoder.sample_rate * 0.35).min(2500.0));
        decoder.lp_i = [
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
        ];
        decoder.lp_q = [
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
        ];
        let delay =
            std::f64::consts::SQRT_2 * decoder.sample_rate / (std::f64::consts::PI * cutoff);
        decoder.next_symbol = ((decoder.next_symbol + delay).round() - 1.0).max(0.0);
        decoder.psk8_fec = Some(Box::new(if baud <= 150.0 {
            PskrState::new_k16(384)
        } else if baud <= 300.0 {
            PskrState::new_k16(512)
        } else if baud <= 600.0 {
            PskrState::new_single_k13(640)
        } else {
            PskrState::new_single(Some(512))
        }));
        decoder
    }

    /// Construct an 8PSK-FL decoder (8PSK125FL / 8PSK250FL: K=13
    /// rate-1/2 non-punctured convolutional code, Gray-mapped differential
    /// 8PSK and IZ8BLY MFSK varicode).
    pub fn new_8psk_fl(sample_rate: f64, baud: f64, config: &Psk31Config) -> Self {
        let mut config = config.clone();
        config.baud = baud;
        let mut decoder = Self::new(sample_rate, &config);
        let cutoff = (baud * 1.2).clamp(50.0, (decoder.sample_rate * 0.35).min(2500.0));
        decoder.lp_i = [
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
        ];
        decoder.lp_q = [
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
            Biquad::lowpass(decoder.sample_rate, cutoff, 0.707),
        ];
        let delay =
            std::f64::consts::SQRT_2 * decoder.sample_rate / (std::f64::consts::PI * cutoff);
        decoder.next_symbol = ((decoder.next_symbol + delay).round() - 1.0).max(0.0);
        decoder.psk8_fec = Some(Box::new(if baud <= 150.0 {
            PskrState::new_k13_nonpunctured(384)
        } else {
            PskrState::new_k13_nonpunctured(512)
        }));
        decoder
    }

    fn set_step(&mut self) {
        let w = 2.0 * std::f64::consts::PI * (self.tone_hz + self.corr_hz) / self.sample_rate;
        self.rot = Cf::new(w.cos() as f32, w.sin() as f32);
    }

    fn sample_at(&self, pos: f64) -> Cf {
        if pos < 0.0 {
            return Cf::default();
        }
        let i = pos.floor() as u64;
        if i >= self.total_samples {
            return Cf::default();
        }
        let frac = (pos - i as f64) as f32;
        let a = self.ring[(i as usize) & self.ring_mask];
        if i + 1 >= self.total_samples || frac == 0.0 {
            return a;
        }
        let b = self.ring[((i + 1) as usize) & self.ring_mask];
        Cf::new(a.re + (b.re - a.re) * frac, a.im + (b.im - a.im) * frac)
    }

    /// Feed audio at the decoder's sample rate; returns any completed lines.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Psk31Message> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let idle_gap = (fs * 2.0) as u64;
        for &sample in samples {
            // Mix down to baseband.
            let base = Cf::new(sample * self.osc.re, -sample * self.osc.im);
            let next_osc = self.osc.mul(self.rot);
            self.osc = next_osc;
            self.osc_count += 1;
            if self.osc_count >= 4096 {
                self.osc_count = 0;
                let norm = (self.osc.re * self.osc.re + self.osc.im * self.osc.im).sqrt();
                if norm > 1e-12 {
                    self.osc.re /= norm;
                    self.osc.im /= norm;
                }
            }
            let mut yi = base.re;
            let mut yq = base.im;
            for stage in &mut self.lp_i {
                yi = stage.process(yi);
            }
            for stage in &mut self.lp_q {
                yq = stage.process(yq);
            }
            let y = Cf::new(yi, yq);
            let idx = (self.total_samples as usize) & self.ring_mask;
            self.ring[idx] = y;
            let magnitude = (yi * yi + yq * yq).sqrt();
            if magnitude > self.peak {
                self.peak += (magnitude - self.peak) * 0.01;
            } else {
                self.peak += (magnitude - self.peak) * (1.0 / (fs * 0.5)) as f32;
            }
            self.total_samples += 1;

            if (self.total_samples - 1) as f64 >= self.next_symbol && self.next_symbol >= 0.0 {
                let pos = self.next_symbol;
                let curr = self.sample_at(pos);
                let mid = self.sample_at(pos - self.sps * 0.5);
                if let Some(prev) = self.prev_symbol {
                    let norm = (self.peak * self.peak).max(1e-9);
                    let p = curr.mul(prev.conj());
                    let mag2 = p.dot(p);
                    if self.qpsk {
                        // Differential QPSK: recovered phase change encodes
                        // one of four 2-bit convolutional outputs.
                        let angle = p.im.atan2(p.re) as f32;
                        let ideal = [
                            std::f32::consts::PI,
                            std::f32::consts::FRAC_PI_2,
                            0.0,
                            -std::f32::consts::FRAC_PI_2,
                        ];
                        let metrics = [
                            ((angle - ideal[0]).cos() * 1000.0) as i32,
                            ((angle - ideal[1]).cos() * 1000.0) as i32,
                            ((angle - ideal[2]).cos() * 1000.0) as i32,
                            ((angle - ideal[3]).cos() * 1000.0) as i32,
                        ];
                        if let Some(viterbi) = self.viterbi.as_mut()
                            && let Some(bits) = viterbi.push(metrics)
                        {
                            for bit in bits {
                                self.feed_bit(bit, &mut out);
                            }
                        }
                        // AFC: p^4 removes the four QPSK phase states.
                        if mag2 > norm * 0.05 && self.peak * self.peak > 1e-8 {
                            let p2 = Cf::new(
                                (p.re * p.re - p.im * p.im) / mag2,
                                (2.0 * p.re * p.im) / mag2,
                            );
                            let p4 = p2.mul(p2);
                            if self.afc_acc.re == 0.0 && self.afc_acc.im == 0.0 {
                                self.afc_acc = p4;
                            } else {
                                self.afc_acc.re = self.afc_acc.re * 0.97 + p4.re * 0.03;
                                self.afc_acc.im = self.afc_acc.im * 0.97 + p4.im * 0.03;
                            }
                            let angle = self.afc_acc.im.atan2(self.afc_acc.re);
                            let symbol_time = self.sps / fs;
                            let residual_hz =
                                angle as f64 / (8.0 * std::f64::consts::PI * symbol_time);
                            if residual_hz.abs() < self.baud * 0.2 {
                                self.corr_hz =
                                    (self.corr_hz + 0.08 * residual_hz).clamp(-40.0, 40.0);
                                self.set_step();
                            }
                        }
                    } else {
                        // Differential BPSK decision: no phase change = 1,
                        // reversal = 0.
                        if let Some(pskr8) = self.psk8_fec.as_mut() {
                            let angle = p.im.atan2(p.re);
                            // Phase difference in 45-degree steps gives the
                            // received Gray constellation row.
                            let k = (angle / (std::f32::consts::PI / 4.0)).round() as i32 & 7;
                            const SOFT: [[u8; 3]; 8] = [
                                [25, 0, 25],
                                [0, 25, 230],
                                [0, 230, 230],
                                [25, 255, 25],
                                [230, 255, 25],
                                [255, 230, 230],
                                [255, 25, 230],
                                [230, 0, 25],
                            ];
                            let row = SOFT[k as usize];
                            // Feed bit-order bit0, bit1, bit2 then the
                            // punctured erasure slot.
                            let mut chars: Vec<char> = Vec::new();
                            for idx in [2usize, 1, 0] {
                                let soft = (row[idx] as i32 - 128) * 16;
                                chars.extend(pskr8.push(soft));
                            }
                            if pskr8.erase_last {
                                chars.extend(pskr8.push(0));
                            }
                            for ch in chars {
                                self.handle_char(ch, &mut out);
                            }
                        } else if self.psk8 {
                            let angle = p.im.atan2(p.re);
                            let mut phase = angle - std::f32::consts::PI;
                            if phase < 0.0 {
                                phase += 2.0 * std::f32::consts::PI;
                            }
                            let sym = (((phase / (std::f32::consts::PI / 4.0) + 0.5).floor()
                                as i32)
                                & 7) as u32;
                            for i in 0..3 {
                                let bit = (sym >> i) & 1 != 0;
                                self.psk8_shreg = (self.psk8_shreg << 1) | u32::from(bit);
                                if (self.psk8_shreg & 7) == 1 {
                                    let symbol = self.psk8_shreg >> 1;
                                    self.psk8_shreg = 1;
                                    if let Some(ch) = mfsk_varicode_decode(symbol) {
                                        self.handle_char(ch, &mut out);
                                    }
                                }
                            }
                        } else if let Some(pskr) = self.pskr.as_mut() {
                            let soft =
                                (p.re / norm.max(1e-9) * 1000.0).clamp(-3000.0, 3000.0) as i32;
                            for ch in pskr.push(soft) {
                                self.handle_char(ch, &mut out);
                            }
                        } else {
                            let bit = curr.dot(prev) >= 0.0;
                            self.feed_bit(bit, &mut out);
                        }
                        // AFC: p^2 removes the 0/π data phase (BPSK/PSKR only;
                        // 8PSK uses the p^8 AFC above).
                        if !self.psk8 && self.psk8_fec.is_none() && mag2 > norm * 0.05 {
                            let p2 = Cf::new(
                                (p.re * p.re - p.im * p.im) / mag2,
                                (2.0 * p.re * p.im) / mag2,
                            );
                            if self.peak * self.peak > 1e-8 {
                                if self.afc_acc.re == 0.0 && self.afc_acc.im == 0.0 {
                                    self.afc_acc = p2;
                                } else {
                                    self.afc_acc.re = self.afc_acc.re * 0.97 + p2.re * 0.03;
                                    self.afc_acc.im = self.afc_acc.im * 0.97 + p2.im * 0.03;
                                }
                                let angle = self.afc_acc.im.atan2(self.afc_acc.re);
                                let symbol_time = self.sps / fs;
                                let residual_hz =
                                    angle as f64 / (4.0 * std::f64::consts::PI * symbol_time);
                                if residual_hz.abs() < self.baud * 0.45 {
                                    self.corr_hz =
                                        (self.corr_hz + 0.08 * residual_hz).clamp(-40.0, 40.0);
                                    self.set_step();
                                }
                            }
                        }
                    }
                    // Gardner timing error on the complex baseband (BPSK/QPSK;
                    // 8PSK uses fixed symbol timing as its transitions are not
                    // restricted to phase reversals).
                    if self.psk8 || self.psk8_fec.is_some() {
                        self.next_symbol += self.sps;
                    } else {
                        let diff = curr.sub(prev);
                        let error = mid.dot(diff) / norm;
                        let adjustment = (-0.03 * self.sps * error as f64)
                            .clamp(-0.25 * self.sps, 0.25 * self.sps);
                        self.next_symbol += self.sps + adjustment;
                    }
                } else {
                    self.next_symbol += self.sps;
                }
                self.prev_symbol = Some(curr);
            }
            if !self.line.is_empty()
                && self.total_samples.saturating_sub(self.last_char_sample) >= idle_gap
            {
                self.flush_line(&mut out);
            }
        }
        out
    }

    fn feed_bit(&mut self, bit: bool, out: &mut Vec<Psk31Message>) {
        if bit {
            self.zeros = 0;
            self.code.push('1');
        } else if self.zeros == 0 {
            self.zeros = 1;
            self.code.push('0');
        } else {
            // "00" delimiters end the character; the first zero we appended
            // belongs to the delimiter, not the code.
            self.zeros = 0;
            if self.code.ends_with('0') {
                self.code.pop();
            }
            let code = std::mem::take(&mut self.code);
            if let Some(ch) = varicode_char(&code) {
                self.handle_char(ch, out);
            }
        }
    }

    fn handle_char(&mut self, ch: char, out: &mut Vec<Psk31Message>) {
        if ch == '\0' || ch == '\x07' || ch == '\x7f' {
            return;
        }
        if ch == '\r' || ch == '\n' {
            if !self.line.is_empty() {
                self.flush_line(out);
            }
            return;
        }
        if (ch as u32) < 0x20 {
            return;
        }
        self.last_char_sample = self.total_samples;
        if self.line_start.is_none() {
            self.line_start = Some(self.total_samples as f64 / self.sample_rate);
        }
        self.line.push(ch);
    }

    fn flush_line(&mut self, out: &mut Vec<Psk31Message>) {
        let text = self.line.trim().to_owned();
        let time_s = self
            .line_start
            .take()
            .unwrap_or(self.total_samples as f64 / self.sample_rate);
        self.line.clear();
        if !text.is_empty() {
            out.push(Psk31Message { time_s, text });
        }
    }

    /// Flush any pending line at the end of a stream.
    pub fn flush(&mut self) -> Vec<Psk31Message> {
        let mut out = Vec::new();
        self.flush_line(&mut out);
        out
    }
}

/// Multi-carrier PSK-R decoder (e.g. 4X-PSK63R, 4X-PSK125R, 2X-PSK250R).
///
/// Each carrier carries a successive symbol of the interleaved BPSK+FEC
/// stream; carriers are spaced 1.4x the baud rate around the tuned audio
/// centre frequency.  A shared symbol clock is recovered from the Gardner
/// error summed across carriers, and a common carrier-frequency offset is
/// estimated from the squared differential products.
pub struct MultiPskDecoder {
    sample_rate: f64,
    baud: f64,
    carriers: usize,
    sps: f64,
    freqs: Vec<f64>,
    oscs: Vec<Cf>,
    rots: Vec<Cf>,
    lp_i: Vec<[Biquad; 2]>,
    lp_q: Vec<[Biquad; 2]>,
    rings: Vec<Vec<Cf>>,
    ring_mask: usize,
    peaks: Vec<f32>,
    prev_symbols: Vec<Option<Cf>>,
    pskr: Box<PskrState>,
    next_symbol: f64,
    total_samples: u64,
    corr_hz: f64,
    afc_acc: Cf,
    fec: bool,
    psk8: bool,
    xpsk: bool,
    vestigial: bool,
    pilot_hz: f64,
    pilot_osc: Cf,
    pilot_rot: Cf,
    pilot_lp_i: Biquad,
    pilot_lp_q: Biquad,
    psk8_shreg: u32,
    code: String,
    zeros: u8,
    line: String,
    line_start: Option<f64>,
    last_char_sample: u64,
}

impl MultiPskDecoder {
    pub fn new(
        sample_rate: f64,
        baud: f64,
        carriers: usize,
        depth: Option<usize>,
        config: &Psk31Config,
    ) -> Self {
        Self::build(
            sample_rate,
            baud,
            carriers,
            depth,
            true,
            false,
            false,
            1.4,
            config,
        )
    }

    fn build(
        sample_rate: f64,
        baud: f64,
        carriers: usize,
        depth: Option<usize>,
        fec: bool,
        psk8: bool,
        xpsk: bool,
        spacing_factor: f64,
        config: &Psk31Config,
    ) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let baud = baud.clamp(20.0, 2000.0);
        let carriers = carriers.max(1);
        let center_hz = config.tone_hz.clamp(100.0, sample_rate * 0.45);
        let sps = sample_rate / baud;
        let spacing = spacing_factor * baud;
        let freqs: Vec<f64> = (0..carriers)
            .map(|c| center_hz + (c as f64 - (carriers - 1) as f64 / 2.0) * spacing)
            .collect();
        let cutoff = (baud * 0.65).clamp(20.0, (sample_rate * 0.32).min(2500.0));
        let mut oscs = Vec::with_capacity(carriers);
        let mut rots = Vec::with_capacity(carriers);
        let mut lp_i = Vec::with_capacity(carriers);
        let mut lp_q = Vec::with_capacity(carriers);
        for &f in &freqs {
            let w = 2.0 * std::f64::consts::PI * f / sample_rate;
            oscs.push(Cf::new(1.0, 0.0));
            rots.push(Cf::new(w.cos() as f32, w.sin() as f32));
            let lp = || {
                [
                    Biquad::lowpass(sample_rate, cutoff, 0.707),
                    Biquad::lowpass(sample_rate, cutoff, 0.707),
                ]
            };
            lp_i.push(lp());
            lp_q.push(lp());
        }
        let ring_len = ((sps * 4.0).ceil() as usize).next_power_of_two().max(1024);
        let rings = vec![vec![Cf::default(); ring_len]; carriers];
        let next_symbol = if psk8 || xpsk {
            let delay = std::f64::consts::SQRT_2 * sample_rate / (std::f64::consts::PI * cutoff);
            ((sps * 0.5 + delay).round() - 1.0).max(0.0)
        } else {
            sps * 0.5
        };
        Self {
            sample_rate,
            baud,
            carriers,
            sps,
            freqs,
            oscs,
            rots,
            lp_i,
            lp_q,
            rings,
            ring_mask: ring_len - 1,
            peaks: vec![0.0; carriers],
            prev_symbols: vec![None; carriers],
            pskr: Box::new(PskrState::new_with_depth(depth, false)),
            next_symbol,
            total_samples: 0,
            corr_hz: 0.0,
            afc_acc: Cf::default(),
            fec,
            psk8,
            xpsk,
            vestigial: false,
            pilot_hz: 0.0,
            pilot_osc: Cf::new(1.0, 0.0),
            pilot_rot: Cf::new(1.0, 0.0),
            pilot_lp_i: Biquad::identity(),
            pilot_lp_q: Biquad::identity(),
            psk8_shreg: 1,
            code: String::new(),
            zeros: 0,
            line: String::new(),
            line_start: None,
            last_char_sample: 0,
        }
    }

    /// Construct a non-FEC multi-carrier BPSK decoder using the classic
    /// PSK31 Varicode (e.g. 6X-PSK250 or 2X-PSK500).
    pub fn new_varicode(
        sample_rate: f64,
        baud: f64,
        carriers: usize,
        config: &Psk31Config,
    ) -> Self {
        let mut decoder = Self::new(sample_rate, baud, carriers, None, config);
        decoder.fec = false;
        decoder
    }

    /// Construct a non-FEC differential 8PSK multi-carrier decoder
    /// (fldigi OFDM2000 / OFDM3500), with 2x carrier spacing and 3 bits per
    /// symbol per carrier using the MFSK Varicode.
    pub fn new_multi_8psk(
        sample_rate: f64,
        baud: f64,
        carriers: usize,
        spacing_factor: f64,
        config: &Psk31Config,
    ) -> Self {
        let mut decoder = Self::build(
            sample_rate,
            baud,
            carriers,
            None,
            false,
            true,
            false,
            spacing_factor,
            config,
        );
        decoder.enable_vestigial();
        decoder
    }

    /// OFDM500F: 4 carriers x 62.5 baud Gray xPSK, K=15 rate-1/2 FEC,
    /// depth-2000 interleaver, centred at 1000 Hz audio.
    pub fn new_ofdm500f(sample_rate: f64, config: &Psk31Config) -> Self {
        let mut decoder = Self::build(
            sample_rate,
            62.5,
            4,
            Some(2000),
            true,
            false,
            true,
            2.0,
            config,
        );
        decoder.enable_vestigial();
        decoder.pskr = Box::new(PskrState::new_k15_single(2000));
        decoder
    }

    /// OFDM750F: 3 carriers x 125 baud Gray 8PSK, K=13 rate-1/2 FEC,
    /// depth-3600 interleaver, centred at 1000 Hz audio.
    pub fn new_ofdm750f(sample_rate: f64, config: &Psk31Config) -> Self {
        let mut decoder = Self::build(
            sample_rate,
            125.0,
            3,
            Some(3600),
            true,
            true,
            false,
            2.0,
            config,
        );
        decoder.enable_vestigial();
        decoder.pskr = Box::new(PskrState::new_k13_nonpunctured(3600));
        decoder
    }

    /// OFDM2000F: 8 carriers x 125 baud Gray 8PSK, punctured (2/3) K=11
    /// FEC, depth-4800 interleaver, centred at 1325 Hz audio.
    pub fn new_ofdm2000f(sample_rate: f64, config: &Psk31Config) -> Self {
        let mut decoder = Self::build(
            sample_rate,
            125.0,
            8,
            Some(4800),
            true,
            true,
            false,
            2.0,
            config,
        );
        decoder.enable_vestigial();
        decoder.pskr = Box::new(PskrState::new_k11_punctured(4800));
        decoder
    }

    fn feed_mfsk_bit(&mut self, bit: bool, out: &mut Vec<Psk31Message>) {
        self.psk8_shreg = (self.psk8_shreg << 1) | u32::from(bit);
        if (self.psk8_shreg & 7) == 1 {
            let symbol = self.psk8_shreg >> 1;
            self.psk8_shreg = 1;
            if let Some(ch) = mfsk_varicode_decode(symbol) {
                self.handle_char(ch, out);
            }
        }
    }

    fn enable_vestigial(&mut self) {
        self.vestigial = true;
        self.pilot_hz = self.freqs[0] - self.baud;
        self.pilot_osc = Cf::new(1.0, 0.0);
        let w = 2.0 * std::f64::consts::PI * self.pilot_hz / self.sample_rate;
        self.pilot_rot = Cf::new(w.cos() as f32, w.sin() as f32);
        let cutoff = (self.baud * 0.08).clamp(2.0, 10.0);
        self.pilot_lp_i = Biquad::lowpass(self.sample_rate, cutoff, 0.707);
        self.pilot_lp_q = Biquad::lowpass(self.sample_rate, cutoff, 0.707);
    }

    fn set_rots(&mut self) {
        for (rot, &f) in self.rots.iter_mut().zip(self.freqs.iter()) {
            let w = 2.0 * std::f64::consts::PI * (f + self.corr_hz) / self.sample_rate;
            *rot = Cf::new(w.cos() as f32, w.sin() as f32);
        }
        if self.vestigial {
            let w = 2.0 * std::f64::consts::PI * (self.pilot_hz + self.corr_hz) / self.sample_rate;
            self.pilot_rot = Cf::new(w.cos() as f32, w.sin() as f32);
        }
    }

    fn sample_at(&self, car: usize, pos: f64) -> Cf {
        if pos < 0.0 {
            return Cf::default();
        }
        let i = pos.floor() as u64;
        let frac = (pos - i as f64) as f32;
        let a = self.rings[car][(i as usize) & self.ring_mask];
        if frac <= 0.0 {
            return a;
        }
        let b = self.rings[car][((i + 1) as usize) & self.ring_mask];
        Cf::new(a.re + (b.re - a.re) * frac, a.im + (b.im - a.im) * frac)
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Psk31Message> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let idle_gap = (fs * 2.0) as u64;
        let n_car = self.carriers;
        for &sample in samples {
            let mut sample_in = sample;
            if self.vestigial {
                let p_osc = self.pilot_osc;
                let pbase = Cf::new(sample * p_osc.re, -sample * p_osc.im);
                let pnext = p_osc.mul(self.pilot_rot);
                self.pilot_osc = pnext;
                if (self.total_samples as usize + 1) % 4096 == 0 {
                    let n = (self.pilot_osc.re * self.pilot_osc.re
                        + self.pilot_osc.im * self.pilot_osc.im)
                        .sqrt();
                    if n > 1e-12 {
                        self.pilot_osc.re /= n;
                        self.pilot_osc.im /= n;
                    }
                }
                let est_i = self.pilot_lp_i.process(pbase.re);
                let est_q = self.pilot_lp_q.process(pbase.im);
                let rec = 2.0 * (est_i * p_osc.re - est_q * p_osc.im);
                sample_in -= rec;
            }
            let mut inc_norms = Vec::with_capacity(n_car);
            for c in 0..n_car {
                let base = Cf::new(sample_in * self.oscs[c].re, -sample_in * self.oscs[c].im);
                self.oscs[c] = self.oscs[c].mul(self.rots[c]);
                let mut yi = base.re;
                let mut yq = base.im;
                for stage in &mut self.lp_i[c] {
                    yi = stage.process(yi);
                }
                for stage in &mut self.lp_q[c] {
                    yq = stage.process(yq);
                }
                let y = Cf::new(yi, yq);
                let idx = (self.total_samples as usize) & self.ring_mask;
                self.rings[c][idx] = y;
                let mag = (yi * yi + yq * yq).sqrt();
                if mag > self.peaks[c] {
                    self.peaks[c] += (mag - self.peaks[c]) * 0.01;
                } else {
                    self.peaks[c] += (mag - self.peaks[c]) * (1.0 / (fs * 0.5)) as f32;
                }
                inc_norms.push(self.peaks[c] * self.peaks[c]);
            }
            self.total_samples += 1;
            if self.total_samples % 4096 == 0 {
                for osc in &mut self.oscs {
                    let norm = (osc.re * osc.re + osc.im * osc.im).sqrt();
                    if norm > 1e-12 {
                        osc.re /= norm;
                        osc.im /= norm;
                    }
                }
            }
            if (self.total_samples - 1) as f64 >= self.next_symbol && self.next_symbol >= 0.0 {
                let pos = self.next_symbol;
                let mut err_num = 0.0f32;
                let mut err_den = 0.0f32;
                let mut p2_sum = Cf::default();
                let mut p2_count = 0usize;
                for c in 0..n_car {
                    let curr = self.sample_at(c, pos);
                    let mid = self.sample_at(c, pos - self.sps * 0.5);
                    let norm = inc_norms[c].max(1e-9);
                    if let Some(prev) = self.prev_symbols[c] {
                        let p = curr.mul(prev.conj());
                        let mag2 = p.dot(p);
                        if self.psk8 && self.fec {
                            let angle = p.im.atan2(p.re);
                            let k = (angle / (std::f32::consts::PI / 4.0)).round() as i32 & 7;
                            const SOFT: [[u8; 3]; 8] = [
                                [25, 0, 25],
                                [0, 25, 230],
                                [0, 230, 230],
                                [25, 255, 25],
                                [230, 255, 25],
                                [255, 230, 230],
                                [255, 25, 230],
                                [230, 0, 25],
                            ];
                            let row = SOFT[k as usize];
                            let mut chars: Vec<char> = Vec::new();
                            for idx in [2usize, 1, 0] {
                                let soft = (row[idx] as i32 - 128) * 16;
                                chars.extend(self.pskr.push(soft));
                            }
                            if self.pskr.erase_last {
                                chars.extend(self.pskr.push(0));
                            }
                            for ch in chars {
                                self.handle_char(ch, &mut out);
                            }
                        } else if self.xpsk && self.fec {
                            let mut phase = p.im.atan2(p.re);
                            if phase < 0.0 {
                                phase += 2.0 * std::f32::consts::PI;
                            }
                            let k = ((phase / std::f32::consts::FRAC_PI_2).floor() as i32) & 3;
                            const XSOFT: [[u8; 2]; 4] = [[0, 0], [0, 255], [255, 255], [255, 0]];
                            let row = XSOFT[k as usize];
                            let mut chars: Vec<char> = Vec::new();
                            for idx in [1usize, 0] {
                                let soft = (row[idx] as i32 - 128) * 16;
                                chars.extend(self.pskr.push(soft));
                            }
                            for ch in chars {
                                self.handle_char(ch, &mut out);
                            }
                        } else if self.psk8 {
                            let angle = p.im.atan2(p.re);
                            let mut phase = angle - std::f32::consts::PI;
                            if phase < 0.0 {
                                phase += 2.0 * std::f32::consts::PI;
                            }
                            let sym = (((phase / (std::f32::consts::PI / 4.0) + 0.5).floor()
                                as i32)
                                & 7) as u32;
                            for i in 0..3 {
                                self.feed_mfsk_bit((sym >> i) & 1 != 0, &mut out);
                            }
                        } else if self.fec {
                            let soft = (p.re / norm * 1000.0).clamp(-3000.0, 3000.0) as i32;
                            let chars = self.pskr.push(soft);
                            for ch in chars {
                                self.handle_char(ch, &mut out);
                            }
                        } else {
                            self.feed_bit(p.re >= 0.0, &mut out);
                        }
                        if mag2 > norm * 0.05 && inc_norms[c] > 1e-8 {
                            let p2 = Cf::new(
                                (p.re * p.re - p.im * p.im) / mag2,
                                (2.0 * p.re * p.im) / mag2,
                            );
                            let rot = if self.psk8 {
                                let p4 = p2.mul(p2);
                                p4.mul(p4)
                            } else if self.xpsk {
                                p2.mul(p2)
                            } else {
                                p2
                            };
                            p2_sum.re += rot.re;
                            p2_sum.im += rot.im;
                            p2_count += 1;
                        }
                        let diff = curr.sub(prev);
                        err_num += mid.dot(diff);
                        err_den += norm;
                    }
                    self.prev_symbols[c] = Some(curr);
                }
                if p2_count > 0 {
                    let avg = Cf::new(p2_sum.re / p2_count as f32, p2_sum.im / p2_count as f32);
                    if self.afc_acc.re == 0.0 && self.afc_acc.im == 0.0 {
                        self.afc_acc = avg;
                    } else {
                        self.afc_acc.re = self.afc_acc.re * 0.97 + avg.re * 0.03;
                        self.afc_acc.im = self.afc_acc.im * 0.97 + avg.im * 0.03;
                    }
                    let angle = self.afc_acc.im.atan2(self.afc_acc.re);
                    let symbol_time = self.sps / fs;
                    let power = if self.psk8 {
                        8.0
                    } else if self.xpsk {
                        4.0
                    } else {
                        2.0
                    };
                    let residual_hz =
                        angle as f64 / (2.0 * power * std::f64::consts::PI * symbol_time);
                    if residual_hz.abs() < self.baud * 0.45 {
                        self.corr_hz = (self.corr_hz + 0.08 * residual_hz).clamp(-40.0, 40.0);
                        self.set_rots();
                    }
                }
                if self.psk8 || self.xpsk {
                    self.next_symbol += self.sps;
                } else if err_den > 1e-9 {
                    let error = err_num / err_den;
                    let adjustment =
                        (-0.03 * self.sps * error as f64).clamp(-0.25 * self.sps, 0.25 * self.sps);
                    self.next_symbol += self.sps + adjustment;
                } else {
                    self.next_symbol += self.sps;
                }
            }
            if !self.line.is_empty()
                && self.total_samples.saturating_sub(self.last_char_sample) >= idle_gap
            {
                self.flush_line(&mut out);
            }
        }
        out
    }

    fn feed_bit(&mut self, bit: bool, out: &mut Vec<Psk31Message>) {
        if bit {
            self.zeros = 0;
            self.code.push('1');
        } else if self.zeros == 0 {
            self.zeros = 1;
            self.code.push('0');
        } else {
            self.zeros = 0;
            if self.code.ends_with('0') {
                self.code.pop();
            }
            let code = std::mem::take(&mut self.code);
            if let Some(ch) = varicode_char(&code) {
                self.handle_char(ch, out);
            }
        }
    }

    fn handle_char(&mut self, ch: char, out: &mut Vec<Psk31Message>) {
        if ch == '\0' || ch == '\x07' || ch == '\x7f' {
            return;
        }
        if ch == '\r' || ch == '\n' {
            if !self.line.is_empty() {
                self.flush_line(out);
            }
            return;
        }
        if (ch as u32) < 0x20 {
            return;
        }
        self.last_char_sample = self.total_samples;
        if self.line_start.is_none() {
            self.line_start = Some(self.total_samples as f64 / self.sample_rate);
        }
        self.line.push(ch);
    }

    fn flush_line(&mut self, out: &mut Vec<Psk31Message>) {
        let text = self.line.trim().to_owned();
        let time_s = self
            .line_start
            .take()
            .unwrap_or(self.total_samples as f64 / self.sample_rate);
        self.line.clear();
        if !text.is_empty() {
            out.push(Psk31Message { time_s, text });
        }
    }

    pub fn flush(&mut self) -> Vec<Psk31Message> {
        let mut out = Vec::new();
        self.flush_line(&mut out);
        out
    }
}

const QPSK_VITERBI_LEN: usize = 128;
const QPSK_TRACEBACK: usize = 64;

struct QpskViterbi {
    metrics: Vec<[i32; 16]>,
    history: Vec<[u8; 16]>,
    ptr: usize,
    count: u64,
}

impl QpskViterbi {
    fn new() -> Self {
        Self {
            metrics: vec![[0i32; 16]; QPSK_VITERBI_LEN],
            history: vec![[0u8; 16]; QPSK_VITERBI_LEN],
            ptr: 0,
            count: 0,
        }
    }

    fn push(&mut self, symbol: [i32; 4]) -> Option<Vec<bool>> {
        let prev = self.ptr;
        let cur = (prev + 1) % QPSK_VITERBI_LEN;
        for n in 0..16usize {
            let b = (n & 1) as u32;
            let base = n >> 1;
            let mut best_metric = i32::MIN;
            let mut best_prev = 0u8;
            for high in [0usize, 8usize] {
                let p = base | high;
                let reg = (p as u32) << 1 | b;
                let o0 = (reg & 0x17).count_ones() & 1;
                let o1 = (reg & 0x19).count_ones() & 1;
                let enc = (o0 | (o1 << 1)) as usize;
                let metric = self.metrics[prev][p] + symbol[enc];
                if metric > best_metric {
                    best_metric = metric;
                    best_prev = p as u8;
                }
            }
            self.metrics[cur][n] = best_metric;
            self.history[cur][n] = best_prev;
        }
        // Keep path metrics bounded on continuous streams.  A uniform offset
        // does not change which state wins or the traceback history.
        let row_best = self.metrics[cur].iter().copied().max().unwrap_or(0);
        if row_best.abs() > (1 << 20) {
            for m in &mut self.metrics[cur] {
                *m -= row_best;
            }
        }
        self.ptr = cur;
        self.count += 1;
        if self.count % 8 != 0 || self.count < QPSK_TRACEBACK as u64 {
            return None;
        }
        let mut best_state = 0usize;
        let mut best_metric = i32::MIN;
        for s in 0..16 {
            if self.metrics[cur][s] > best_metric {
                best_metric = self.metrics[cur][s];
                best_state = s;
            }
        }
        let mut states = Vec::with_capacity(QPSK_TRACEBACK + 1);
        let mut slot = cur;
        let mut state = best_state;
        states.push(state as u8);
        for _ in 0..QPSK_TRACEBACK {
            let previous = (slot + QPSK_VITERBI_LEN - 1) % QPSK_VITERBI_LEN;
            state = self.history[slot][state] as usize;
            slot = previous;
            states.push(state as u8);
        }
        let mut bits = Vec::with_capacity(8);
        for j in 0..8usize {
            let index = QPSK_TRACEBACK - j;
            bits.push(states[index] & 1 != 0);
        }
        Some(bits)
    }
}

const PSKR_K: usize = 7;
const PSKR_POLY1: u32 = 0x6d;
const PSKR_POLY2: u32 = 0x4f;
const PSKR_TRACEBACK: usize = 42;

struct PskrViterbi {
    states: usize,
    poly1: u32,
    poly2: u32,
    traceback: usize,
    metrics: Vec<i32>,
    history: Vec<Vec<u16>>,
    history_inc: Vec<Vec<i16>>,
    ptr: usize,
    count: u64,
    best: i32,
}

impl PskrViterbi {
    fn new(k: usize, poly1: u32, poly2: u32, traceback: usize) -> Self {
        let states = 1usize << (k - 1);
        let ring = traceback + 2;
        Self {
            states,
            poly1,
            poly2,
            traceback,
            metrics: vec![0; states],
            history: vec![vec![0u16; states]; ring],
            history_inc: vec![vec![0i16; states]; ring],
            ptr: 0,
            count: 0,
            best: 0,
        }
    }

    fn ring_len(&self) -> usize {
        self.history.len()
    }

    fn output_bits(&self, reg: u32) -> usize {
        let o0 = (reg & self.poly1).count_ones() & 1;
        let o1 = (reg & self.poly2).count_ones() & 1;
        (o0 | (o1 << 1)) as usize
    }

    /// Feed one rate-1/2 symbol pair (soft LLRs, positive => bit 1).
    /// Returns the delayed decoded data bit and the path-metric sum over the
    /// traceback window once traceback has filled; the local metric is used
    /// for voting between the two possible bit alignments.
    fn push(&mut self, pair: [i32; 2]) -> Option<(bool, i32)> {
        let prev_ptr = self.ptr;
        let ring_len = self.ring_len();
        let cur_ptr = (prev_ptr + 1) % ring_len;
        let scores = [
            -pair[0] - pair[1],
            pair[0] - pair[1],
            -pair[0] + pair[1],
            pair[0] + pair[1],
        ];
        let states = self.states;
        let half = states / 2;
        let mut next = vec![i32::MIN; states];
        let mut hist = vec![0u16; states];
        let mut hist_inc = vec![0i16; states];
        for n in 0..states {
            let b = (n & 1) as u32;
            let low = (n >> 1) as u32;
            let mut best_metric = i32::MIN;
            let mut best_prev = 0u16;
            let mut best_inc = 0i16;
            for high in [0u32, half as u32] {
                let p = low | high;
                let reg = (p << 1) | b;
                let enc = self.output_bits(reg);
                let inc = scores[enc];
                let m = self.metrics[p as usize] + inc;
                if m > best_metric {
                    best_metric = m;
                    best_prev = p as u16;
                    best_inc = inc.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                }
            }
            next[n] = best_metric;
            hist[n] = best_prev;
            hist_inc[n] = best_inc;
        }
        let mut best = *next.iter().max().unwrap_or(&0);
        if best.abs() > (1 << 20) {
            for m in &mut next {
                *m -= best;
            }
            best = *next.iter().max().unwrap_or(&0);
        }
        self.metrics = next;
        self.history[cur_ptr] = hist;
        self.history_inc[cur_ptr] = hist_inc;
        self.ptr = cur_ptr;
        self.count += 1;
        self.best = best;
        if self.count <= self.traceback as u64 {
            return None;
        }
        let mut state = 0usize;
        let mut best_metric = i32::MIN;
        for (s, &m) in self.metrics.iter().enumerate() {
            if m > best_metric {
                best_metric = m;
                state = s;
            }
        }
        let mut slot = cur_ptr;
        let mut path_metric = 0i32;
        for _ in 0..self.traceback {
            path_metric += self.history_inc[slot][state] as i32;
            state = self.history[slot][state] as usize;
            slot = (slot + ring_len - 1) % ring_len;
        }
        Some(((state & 1) != 0, path_metric))
    }
}

fn mfsk_varicode_decode(symbol: u32) -> Option<char> {
    MFSK_VARIDECODE
        .iter()
        .position(|&v| v == symbol)
        .filter(|&i| i > 0 && i < 256)
        .map(|i| i as u8 as char)
}

struct PskrInterleaver {
    depth: usize,
    fwd: bool,
    table: Vec<i32>,
}

impl PskrInterleaver {
    fn new(depth: usize, fwd: bool) -> Self {
        let fill = if fwd { 0 } else { 0 };
        Self {
            depth,
            fwd,
            table: vec![fill; depth * 4],
        }
    }

    fn symbols(&mut self, psyms: &mut [i32; 2]) {
        for k in 0..self.depth {
            let base = k * 4;
            for i in 0..2 {
                self.table[base + i * 2] = self.table[base + i * 2 + 1];
                self.table[base + i * 2 + 1] = psyms[i];
            }
            for i in 0..2 {
                let col = if self.fwd { 1 - i } else { i };
                psyms[i] = self.table[base + i * 2 + col];
            }
        }
    }
}

fn pskr_interleave_depth(baud: f64) -> Option<usize> {
    if baud < 100.0 {
        None
    } else if baud < 200.0 {
        Some(40)
    } else if baud < 400.0 {
        Some(80)
    } else {
        Some(160)
    }
}

struct PskrState {
    viterbi_a: PskrViterbi,
    viterbi_b: PskrViterbi,
    metric_a: f32,
    metric_b: f32,
    prev_soft: Option<i32>,
    phase: bool,
    shreg_a: u32,
    shreg_b: u32,
    inlv_a: Option<PskrInterleaver>,
    inlv_b: Option<PskrInterleaver>,
    single: bool,
    erase_last: bool,
}

impl PskrState {
    fn new(baud: f64) -> Self {
        let depth = pskr_interleave_depth(baud);
        Self::new_with_depth(depth, false)
    }

    fn new_single(depth: Option<usize>) -> Self {
        let mut state = Self::new_with_depth(depth, true);
        state.erase_last = true;
        state
    }

    fn new_single_k13(depth: usize) -> Self {
        let mut state = Self::new_with_depth(Some(depth), true);
        state.viterbi_a = PskrViterbi::new(13, 0o16461, 0o12767, 208);
        state.erase_last = true;
        state
    }

    fn new_k16(depth: usize) -> Self {
        let mut state = Self::new_with_depth(Some(depth), false);
        state.viterbi_a = PskrViterbi::new(16, 0o152711, 0o126723, 128);
        state.viterbi_b = PskrViterbi::new(16, 0o152711, 0o126723, 128);
        state
    }

    fn new_k15_single(depth: usize) -> Self {
        let mut state = Self::new_with_depth(Some(depth), true);
        state.viterbi_a = PskrViterbi::new(15, 0o44735, 0o63057, 150);
        state.erase_last = false;
        state
    }

    fn new_k13_nonpunctured(depth: usize) -> Self {
        let mut state = Self::new_with_depth(Some(depth), false);
        state.viterbi_a = PskrViterbi::new(13, 0o16461, 0o12767, 130);
        state.viterbi_b = PskrViterbi::new(13, 0o16461, 0o12767, 130);
        state
    }

    fn new_k11_punctured(depth: usize) -> Self {
        let mut state = Self::new_with_depth(Some(depth), true);
        state.viterbi_a = PskrViterbi::new(11, 0o3073, 0o2365, 154);
        state.erase_last = true;
        state
    }

    fn new_with_depth(depth: Option<usize>, single: bool) -> Self {
        let inlv_a = depth.map(|d| PskrInterleaver::new(d, false));
        let inlv_b = depth.map(|d| PskrInterleaver::new(d, false));
        let vt = || PskrViterbi::new(PSKR_K, PSKR_POLY1, PSKR_POLY2, PSKR_TRACEBACK);
        Self {
            viterbi_a: vt(),
            viterbi_b: vt(),
            metric_a: 0.0,
            metric_b: 0.0,
            prev_soft: None,
            phase: false,
            shreg_a: 1,
            shreg_b: 1,
            inlv_a,
            inlv_b,
            single,
            erase_last: false,
        }
    }

    fn feed_bit(&mut self, from_a: bool, bit: bool, out: &mut Vec<char>) {
        let shreg = if from_a {
            &mut self.shreg_a
        } else {
            &mut self.shreg_b
        };
        *shreg = (*shreg << 1) | u32::from(bit);
        if (*shreg & 7) != 1 {
            return;
        }
        let symbol = *shreg >> 1;
        *shreg = 1;
        let use_it = if self.single {
            true
        } else if from_a {
            self.metric_a >= self.metric_b
        } else {
            self.metric_b >= self.metric_a
        };
        if !use_it {
            return;
        }
        if let Some(ch) = mfsk_varicode_decode(symbol) {
            out.push(ch);
        }
    }

    fn push(&mut self, soft: i32) -> Vec<char> {
        let mut out = Vec::new();
        if self.single {
            if let Some(prev) = self.prev_soft.take() {
                let mut deint = [soft, prev];
                if let Some(inlv) = self.inlv_a.as_mut() {
                    inlv.symbols(&mut deint);
                }
                let pair = [deint[1], deint[0]];
                if let Some((bit, met)) = self.viterbi_a.push(pair) {
                    self.metric_a += (met as f32 - self.metric_a) / 20.0;
                    self.feed_bit(true, bit, &mut out);
                }
            } else {
                self.prev_soft = Some(soft);
            }
            return out;
        }
        if let Some(prev) = self.prev_soft {
            let mut deint = [soft, prev];
            if !self.phase {
                if let Some(inlv) = self.inlv_b.as_mut() {
                    inlv.symbols(&mut deint);
                }
                let pair = [deint[1], deint[0]];
                if let Some((bit, met)) = self.viterbi_b.push(pair) {
                    self.metric_b += (met as f32 - self.metric_b) / 20.0;
                    self.feed_bit(false, bit, &mut out);
                }
            } else {
                if let Some(inlv) = self.inlv_a.as_mut() {
                    inlv.symbols(&mut deint);
                }
                let pair = [deint[1], deint[0]];
                if let Some((bit, met)) = self.viterbi_a.push(pair) {
                    self.metric_a += (met as f32 - self.metric_a) / 20.0;
                    self.feed_bit(true, bit, &mut out);
                }
            }
            self.phase = !self.phase;
        }
        self.prev_soft = Some(soft);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_psk31(text: &str, sample_rate: f64, tone_hz: f64, baud: f64) -> Vec<f32> {
        let mut bits: Vec<bool> = Vec::new();
        // Idle zeros give the receiver transitions to lock on.  The decoder
        // skips the first symbol (no previous symbol to compare), so provide
        // an odd count to leave an even number of idle bits in its stream.
        bits.extend(std::iter::repeat_n(false, 41));
        for ch in text.chars() {
            if let Some(code) = char_varicode(ch) {
                for c in code.chars() {
                    bits.push(c == '1');
                }
                bits.push(false);
                bits.push(false);
            }
        }
        bits.extend(std::iter::repeat_n(false, 40));
        let sps = sample_rate / baud;
        let total = ((bits.len() as f64) * sps).ceil() as usize;
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let mut out = Vec::with_capacity(total + (sample_rate * 0.2) as usize);
        let mut phase = 0.0f64;
        let mut sign = 1.0f64;
        for (index, &bit) in bits.iter().enumerate() {
            if !bit {
                sign = -sign;
            }
            let start = (index as f64 * sps) as usize;
            let end = (((index + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                // Raised-cosine pulse that nulls at symbol boundaries.
                let envelope = (std::f64::consts::PI * u).sin();
                phase += w;
                out.push((phase.sin() * sign * envelope * 0.5) as f32);
            }
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        let _ = total;
        out
    }

    fn encode_psk63f(text: &str, sample_rate: f64, tone_hz: f64) -> Vec<f32> {
        encode_pskr(text, sample_rate, tone_hz, 62.5)
    }

    fn encode_pskr(text: &str, sample_rate: f64, tone_hz: f64, baud: f64) -> Vec<f32> {
        let depth = pskr_interleave_depth(baud);
        let mut tx_inlv = depth.map(|d| PskrInterleaver::new(d, true));
        let mut source: Vec<bool> = Vec::new();
        // Leading NUL characters flush the Viterbi/varicode state.
        for _ in 0..6 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            let code = MFSK_VARICODE[ch as u32 as usize];
            for c in code.chars() {
                source.push(c == '1');
            }
        }
        for _ in 0..60 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        // K=7 rate-1/2 convolutional encoder (0x6d, 0x4f).
        let mut state = 0u32;
        let mut symbols: Vec<bool> = Vec::new();
        for &bit in &source {
            state = ((state << 1) | u32::from(bit)) & 0x7F;
            let o0 = ((state & 0x6d).count_ones() & 1) as i32;
            let o1 = ((state & 0x4f).count_ones() & 1) as i32;
            if let Some(inlv) = tx_inlv.as_mut() {
                let mut syms = [o1, o0];
                inlv.symbols(&mut syms);
                symbols.push(syms[1] != 0);
                symbols.push(syms[0] != 0);
            } else {
                symbols.push(o0 != 0);
                symbols.push(o1 != 0);
            }
        }
        let sps = sample_rate / baud;
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let mut out = Vec::new();
        let mut phase = 0.0f64;
        let mut sign = 1.0f64;
        for (index, &bit) in symbols.iter().enumerate() {
            if !bit {
                sign = -sign;
            }
            let start = (index as f64 * sps) as usize;
            let end = (((index + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                let envelope = (std::f64::consts::PI * u).sin();
                phase += w;
                out.push((phase.sin() * sign * envelope * 0.5) as f32);
            }
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_psk63f_with_fec_and_mfsk_varicode() {
        let fs = 48_000.0;
        let text = "PSK63F TEST";
        let audio = encode_psk63f(text, fs, 1000.0);
        let mut decoder = Psk31Decoder::new_psk63f(fs, &Psk31Config::default());
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains(text),
            "decoded {joined:?} corr {}",
            decoder.corr_hz
        );
    }

    #[test]
    fn decodes_pskr_interleaved_variants() {
        let fs = 48_000.0;
        for baud in [125.0, 250.0, 500.0, 1000.0] {
            let text = "PSKR TEST";
            let audio = encode_pskr(text, fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new_psk_r(
                fs,
                baud,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains(text),
                "baud {baud} decoded {joined:?} corr {}",
                decoder.corr_hz
            );
        }
    }

    fn encode_8psk(text: &str, sample_rate: f64, tone_hz: f64, baud: f64) -> Vec<f32> {
        let mut source: Vec<bool> = Vec::new();
        for _ in 0..8 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            for c in MFSK_VARICODE[ch as u32 as usize].chars() {
                source.push(c == '1');
            }
        }
        for _ in 0..12 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        let mut idx = 0usize;
        let sps = sample_rate / baud;
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let mut out = Vec::new();
        let mut symbol_phase = 0.0f64;
        let mut symbol = 0usize;
        while symbol * (sps.ceil() as usize) < (source.len() / 3 + 1) * (sps.ceil() as usize) + 1
            && idx < source.len()
        {
            let b0 = source.get(idx).copied().unwrap_or(false) as u32;
            let b1 = source.get(idx + 1).copied().unwrap_or(false) as u32;
            let b2 = source.get(idx + 2).copied().unwrap_or(false) as u32;
            idx += 3;
            let sym = b0 | (b1 << 1) | (b2 << 2);
            let inc = std::f64::consts::PI + sym as f64 * std::f64::consts::FRAC_PI_4;
            symbol_phase += inc;
            let start = (symbol as f64 * sps) as usize;
            let end = (((symbol + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                let envelope = (std::f64::consts::PI * u).sin();
                let n = start + k;
                out.push(((w * n as f64 + symbol_phase).sin() * envelope * 0.5) as f32);
            }
            symbol += 1;
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_8psk_modes() {
        let fs = 48_000.0;
        for baud in [125.0, 250.0, 500.0, 1000.0] {
            let audio = encode_8psk("8PSK TEST", fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new_8psk(
                fs,
                baud,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("8PSK TEST"),
                "baud {baud} decoded {joined:?} corr {}",
                decoder.corr_hz
            );
        }
    }

    fn encode_8psk_f(text: &str, sample_rate: f64, tone_hz: f64, baud: f64) -> Vec<f32> {
        let (k, poly1, poly2, depth, punctured) = if baud <= 150.0 {
            (16usize, 0o152711u32, 0o126723u32, 384usize, false)
        } else if baud <= 300.0 {
            (16usize, 0o152711u32, 0o126723u32, 512usize, false)
        } else if baud <= 600.0 {
            (13usize, 0o16461u32, 0o12767u32, 640usize, true)
        } else {
            (7usize, 0x6du32, 0x4fu32, 512usize, true)
        };
        let state_mask = (1u32 << k) - 1;
        let mut source: Vec<bool> = Vec::new();
        for _ in 0..6 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            for c in MFSK_VARICODE[ch as u32 as usize].chars() {
                source.push(c == '1');
            }
        }
        let tail_nuls = if punctured { 300 } else { 70 };
        for _ in 0..tail_nuls {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        let mut inlv = PskrInterleaver::new(depth, true);
        let mut state = 0u32;
        let mut xpsk_sym = 0u32;
        let mut bitcount = 0i32;
        let mut symbols: Vec<u8> = Vec::new();
        for &bit in &source {
            state = ((state << 1) | u32::from(bit)) & state_mask;
            let o0 = ((state & poly1).count_ones() & 1) as i32;
            let o1 = ((state & poly2).count_ones() & 1) as i32;
            let mut syms = [o1, o0];
            inlv.symbols(&mut syms);
            let fec = (syms[1] & 1) | ((syms[0] & 1) << 1);
            if punctured {
                if bitcount == 0 {
                    xpsk_sym = fec as u32;
                    bitcount = 2;
                } else {
                    xpsk_sym |= ((fec & 1) as u32) << 2;
                    symbols.push((xpsk_sym & 7) as u8);
                    xpsk_sym = 0;
                    bitcount = 0;
                }
            } else if bitcount == 0 {
                xpsk_sym = fec as u32;
                bitcount = 2;
            } else if bitcount == 2 {
                xpsk_sym |= ((fec & 1) as u32) << 2;
                symbols.push((xpsk_sym & 7) as u8);
                xpsk_sym = ((fec & 2) as u32) >> 1;
                bitcount = 1;
            } else {
                xpsk_sym |= ((fec & 1) as u32) << 1;
                xpsk_sym |= ((fec & 2) as u32) << 1;
                symbols.push((xpsk_sym & 7) as u8);
                xpsk_sym = 0;
                bitcount = 0;
            }
        }
        const ANGLES: [f64; 8] = [0.0, 45.0, 135.0, 90.0, 315.0, 270.0, 180.0, 225.0];
        let sps = sample_rate / baud;
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let mut out = Vec::new();
        let mut symbol_phase = 0.0f64;
        for (index, &sym) in symbols.iter().enumerate() {
            symbol_phase += ANGLES[sym as usize].to_radians();
            let start = (index as f64 * sps) as usize;
            let end = (((index + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                let envelope = (std::f64::consts::PI * u).sin();
                let n = start + k;
                out.push(((w * n as f64 + symbol_phase).sin() * envelope * 0.5) as f32);
            }
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    fn encode_8psk_fl(text: &str, sample_rate: f64, tone_hz: f64, baud: f64) -> Vec<f32> {
        let depth = if baud <= 150.0 { 384usize } else { 512usize };
        let (k, poly1, poly2) = (13usize, 0o16461u32, 0o12767u32);
        let state_mask = (1u32 << k) - 1;
        let mut source: Vec<bool> = Vec::new();
        for _ in 0..6 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            for c in MFSK_VARICODE[ch as u32 as usize].chars() {
                source.push(c == '1');
            }
        }
        for _ in 0..70 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        let mut inlv = PskrInterleaver::new(depth, true);
        let mut state = 0u32;
        let mut xpsk_sym = 0u32;
        let mut bitcount = 0i32;
        let mut symbols: Vec<u8> = Vec::new();
        for &bit in &source {
            state = ((state << 1) | u32::from(bit)) & state_mask;
            let o0 = ((state & poly1).count_ones() & 1) as i32;
            let o1 = ((state & poly2).count_ones() & 1) as i32;
            let mut syms = [o1, o0];
            inlv.symbols(&mut syms);
            let fec = (syms[1] & 1) | ((syms[0] & 1) << 1);
            if bitcount == 0 {
                xpsk_sym = fec as u32;
                bitcount = 2;
            } else if bitcount == 2 {
                xpsk_sym |= ((fec & 1) as u32) << 2;
                symbols.push((xpsk_sym & 7) as u8);
                xpsk_sym = ((fec & 2) as u32) >> 1;
                bitcount = 1;
            } else {
                xpsk_sym |= ((fec & 1) as u32) << 1;
                xpsk_sym |= ((fec & 2) as u32) << 1;
                symbols.push((xpsk_sym & 7) as u8);
                xpsk_sym = 0;
                bitcount = 0;
            }
        }
        const ANGLES: [f64; 8] = [0.0, 45.0, 135.0, 90.0, 315.0, 270.0, 180.0, 225.0];
        let sps = sample_rate / baud;
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let mut out = Vec::new();
        let mut symbol_phase = 0.0f64;
        for (index, &sym) in symbols.iter().enumerate() {
            symbol_phase += ANGLES[sym as usize].to_radians();
            let start = (index as f64 * sps) as usize;
            let end = (((index + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                let envelope = (std::f64::consts::PI * u).sin();
                let n = start + k;
                out.push(((w * n as f64 + symbol_phase).sin() * envelope * 0.5) as f32);
            }
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_8psk_fl_k13_modes() {
        let fs = 48_000.0;
        for baud in [125.0, 250.0] {
            let audio = encode_8psk_fl("8PSK FL TEST", fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new_8psk_fl(
                fs,
                baud,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("8PSK FL TEST"),
                "baud {baud}: got {joined:?}"
            );
        }
    }

    #[test]
    fn decodes_8psk_fec_k7_modes() {
        let fs = 48_000.0;
        for baud in [125.0, 250.0, 500.0, 1000.0, 16_000.0 / 13.0] {
            let audio = encode_8psk_f("8PSK FEC TEST", fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new_8psk_f(
                fs,
                baud,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("8PSK FEC TEST"),
                "baud {baud} decoded {joined:?} corr {}",
                decoder.corr_hz
            );
        }
    }

    #[test]
    fn decodes_varicode_roundtrip() {
        for (index, code) in VARICODE.iter().enumerate() {
            assert_eq!(varicode_char(code), Some(index as u8 as char));
            assert_eq!(char_varicode(index as u8 as char), Some(*code));
        }
    }

    #[test]
    fn decodes_psk31_line() {
        let fs = 48_000.0;
        let text = "CQ DE N0CALL";
        let audio = encode_psk31(text, fs, 1000.0, BAUD);
        let mut decoder = Psk31Decoder::new(fs, &Psk31Config::default());
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains(text),
            "decoded {joined:?} corr {}",
            decoder.corr_hz
        );
    }

    #[test]
    fn tracks_small_carrier_frequency_offset() {
        let fs = 48_000.0;
        let text = "TEST 123";
        // Signal is 3 Hz above the receiver's nominal 1000 Hz pitch.
        let audio = encode_psk31(text, fs, 1003.0, BAUD);
        let mut decoder = Psk31Decoder::new(fs, &Psk31Config::default());
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains(text),
            "decoded {joined:?} corr {}",
            decoder.corr_hz
        );
        assert!(
            (decoder.corr_hz - 3.0).abs() < 1.0,
            "corr {}",
            decoder.corr_hz
        );
    }

    #[test]
    fn decodes_psk63_and_psk125() {
        let fs = 48_000.0;
        for baud in [62.5, 125.0] {
            let audio = encode_psk31("TEST DE N0CALL", fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new(
                fs,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("TEST DE N0CALL"),
                "baud {baud} decoded {joined:?}"
            );
        }
    }

    fn encode_qpsk31(text: &str, sample_rate: f64, tone_hz: f64, baud: f64) -> Vec<f32> {
        let mut source: Vec<bool> = Vec::new();
        // Long idle so Viterbi traceback settles before the text.
        source.extend(std::iter::repeat_n(false, 220));
        for ch in text.chars() {
            if let Some(code) = char_varicode(ch) {
                for c in code.chars() {
                    source.push(c == '1');
                }
                source.push(false);
                source.push(false);
            }
        }
        source.extend(std::iter::repeat_n(false, 120));
        let mut state = 0u32;
        let mut phase = 0.0f64;
        let sps = sample_rate / baud;
        let w = 2.0 * std::f64::consts::PI * tone_hz / sample_rate;
        let symbols: Vec<f64> = source
            .iter()
            .map(|&bit| {
                state = ((state << 1) | u32::from(bit)) & 0x1F;
                let o0 = (state & 0x17).count_ones() & 1;
                let o1 = (state & 0x19).count_ones() & 1;
                let enc = o0 | (o1 << 1);
                phase += std::f64::consts::PI - enc as f64 * std::f64::consts::FRAC_PI_2;
                phase
            })
            .collect();
        let mut out = Vec::new();
        let mut end_phase = 0.0f64;
        for (index, &symbol_phase) in symbols.iter().enumerate() {
            let start = (index as f64 * sps).round() as usize;
            let end = (((index + 1) as f64) * sps).round() as usize;
            for n in start..end {
                let u = (n as f64 + 0.5 - index as f64 * sps) / sps;
                let envelope = (std::f64::consts::PI * u.clamp(0.0, 1.0)).sin();
                let carrier = w * n as f64;
                out.push(((carrier + symbol_phase).cos() * envelope * 0.5) as f32);
            }
            end_phase = symbol_phase;
        }
        let _ = end_phase;
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_qpsk31_line() {
        let fs = 48_000.0;
        let text = "CQ DE N0CALL";
        for (baud, name) in [(BAUD, "QPSK31"), (62.5, "QPSK63"), (125.0, "QPSK125")] {
            let audio = encode_qpsk31(text, fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new_qpsk(
                fs,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(joined.contains(text), "{name} decoded {joined:?}");
        }
    }

    #[test]
    fn decodes_high_rate_psk_modes() {
        let fs = 48_000.0;
        for baud in [250.0, 500.0, 1000.0] {
            let audio = encode_psk31("TEST DE N0CALL", fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new(
                fs,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("TEST DE N0CALL"),
                "baud {baud} decoded {joined:?}"
            );
        }
        for baud in [250.0, 500.0, 1000.0] {
            let audio = encode_qpsk31("CQ DE N0CALL", fs, 1000.0, baud);
            let mut decoder = Psk31Decoder::new_qpsk(
                fs,
                &Psk31Config {
                    tone_hz: 1000.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("CQ DE N0CALL"),
                "QPSK baud {baud} decoded {joined:?}"
            );
        }
    }
    fn encode_multi_pskr(
        text: &str,
        sample_rate: f64,
        center_hz: f64,
        baud: f64,
        carriers: usize,
        depth: usize,
    ) -> Vec<f32> {
        let mut tx_inlv = PskrInterleaver::new(depth, true);
        let mut source: Vec<bool> = Vec::new();
        for _ in 0..10 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            for c in MFSK_VARICODE[ch as u32 as usize].chars() {
                source.push(c == '1');
            }
        }
        for _ in 0..80 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        let mut state = 0u32;
        let mut symbols: Vec<bool> = Vec::new();
        for &bit in &source {
            state = ((state << 1) | u32::from(bit)) & 0x7F;
            let o0 = ((state & 0x6d).count_ones() & 1) as i32;
            let o1 = ((state & 0x4f).count_ones() & 1) as i32;
            let mut syms = [o1, o0];
            tx_inlv.symbols(&mut syms);
            symbols.push(syms[1] != 0);
            symbols.push(syms[0] != 0);
        }
        let slots = symbols.len().div_ceil(carriers);
        let sps = sample_rate / baud;
        let spacing = 1.4 * baud;
        let freqs: Vec<f64> = (0..carriers)
            .map(|c| center_hz + (c as f64 - (carriers - 1) as f64 / 2.0) * spacing)
            .collect();
        let mut signs = vec![1.0f64; carriers];
        let mut slot_signs = Vec::with_capacity(slots * carriers);
        for slot in 0..slots {
            for c in 0..carriers {
                let idx = slot * carriers + c;
                let bit = symbols.get(idx).copied().unwrap_or(false);
                if !bit {
                    signs[c] = -signs[c];
                }
                slot_signs.push(signs[c]);
            }
        }
        let total = (slots as f64 * sps).ceil() as usize;
        let ws: Vec<f64> = freqs
            .iter()
            .map(|f| 2.0 * std::f64::consts::PI * f / sample_rate)
            .collect();
        let mut phases = vec![0.0f64; carriers];
        let mut out = Vec::with_capacity(total + (sample_rate * 0.2) as usize);
        let amp = 0.5 / (carriers as f64).sqrt();
        for n in 0..total {
            let slot = (n as f64 / sps).floor() as usize;
            let u = n as f64 / sps - slot as f64;
            let env = (std::f64::consts::PI * u).sin();
            let mut sum = 0.0f64;
            for c in 0..carriers {
                phases[c] += ws[c];
                if phases[c] > 2.0 * std::f64::consts::PI {
                    phases[c] -= 2.0 * std::f64::consts::PI;
                }
                let sgn = slot_signs.get(slot * carriers + c).copied().unwrap_or(1.0);
                sum += sgn * phases[c].sin();
            }
            out.push((sum * amp * env) as f32);
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_multi_carrier_pskr_modes() {
        let fs = 48_000.0;
        let text = "MULTI PSKR TEST";
        for (baud, carriers, depth) in [
            (62.5f64, 4usize, 80usize),
            (62.5, 5, 260),
            (62.5, 10, 160),
            (125.0, 4, 80),
            (125.0, 5, 160),
            (125.0, 10, 160),
            (250.0, 2, 160),
            (250.0, 3, 160),
            (250.0, 5, 160),
            (500.0, 2, 160),
            (500.0, 3, 160),
            (800.0, 2, 160),
            (250.0, 6, 160),
            (62.5, 20, 160),
            (125.0, 12, 160),
            (1000.0, 2, 160),
            (62.5, 32, 160),
            (125.0, 16, 160),
            (250.0, 7, 160),
            (500.0, 4, 160),
        ] {
            let audio = encode_multi_pskr(text, fs, 1500.0, baud, carriers, depth);
            let mut decoder = MultiPskDecoder::new(
                fs,
                baud,
                carriers,
                Some(depth),
                &Psk31Config {
                    tone_hz: 1500.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains(text),
                "baud {baud} carriers {carriers} depth {depth} decoded {joined:?} corr {}",
                decoder.corr_hz
            );
        }
    }

    fn encode_multi_psk_varicode(
        text: &str,
        sample_rate: f64,
        center_hz: f64,
        baud: f64,
        carriers: usize,
    ) -> Vec<f32> {
        let mut source: Vec<bool> = Vec::new();
        source.extend(std::iter::repeat_n(false, 48 * carriers));
        for ch in text.chars() {
            if let Some(code) = char_varicode(ch) {
                for c in code.chars() {
                    source.push(c == '1');
                }
                source.push(false);
                source.push(false);
            }
        }
        source.extend(std::iter::repeat_n(false, 64 * carriers));
        let slots = source.len().div_ceil(carriers);
        let sps = sample_rate / baud;
        let spacing = 1.4 * baud;
        let freqs: Vec<f64> = (0..carriers)
            .map(|c| center_hz + (c as f64 - (carriers - 1) as f64 / 2.0) * spacing)
            .collect();
        let mut signs = vec![1.0f64; carriers];
        let mut slot_signs = Vec::with_capacity(slots * carriers);
        for slot in 0..slots {
            for c in 0..carriers {
                let bit = source.get(slot * carriers + c).copied().unwrap_or(false);
                if !bit {
                    signs[c] = -signs[c];
                }
                slot_signs.push(signs[c]);
            }
        }
        let total = (slots as f64 * sps).ceil() as usize;
        let ws: Vec<f64> = freqs
            .iter()
            .map(|f| 2.0 * std::f64::consts::PI * f / sample_rate)
            .collect();
        let mut phases = vec![0.0f64; carriers];
        let mut out = Vec::with_capacity(total + (sample_rate * 0.2) as usize);
        let amp = 0.5 / (carriers as f64).sqrt();
        for n in 0..total {
            let slot = (n as f64 / sps).floor() as usize;
            let u = n as f64 / sps - slot as f64;
            let env = (std::f64::consts::PI * u).sin().powi(2);
            let mut sum = 0.0f64;
            for c in 0..carriers {
                phases[c] += ws[c];
                if phases[c] > 2.0 * std::f64::consts::PI {
                    phases[c] -= 2.0 * std::f64::consts::PI;
                }
                let sgn = slot_signs.get(slot * carriers + c).copied().unwrap_or(1.0);
                sum += sgn * phases[c].sin();
            }
            out.push((sum * amp * env) as f32);
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_non_fec_multi_carrier_psk() {
        let fs = 48_000.0;
        let text = "MULTI BPSK TEST";
        for (baud, carriers) in [
            (250.0f64, 6usize),
            (500.0, 2),
            (800.0, 2),
            (125.0, 12),
            (500.0, 4),
            (1000.0, 2),
        ] {
            let audio = encode_multi_psk_varicode(text, fs, 1500.0, baud, carriers);
            let mut decoder = MultiPskDecoder::new_varicode(
                fs,
                baud,
                carriers,
                &Psk31Config {
                    tone_hz: 1500.0,
                    baud,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains(text),
                "baud {baud} carriers {carriers} decoded {joined:?} corr {}",
                decoder.corr_hz
            );
        }
    }

    fn encode_multi_8psk(
        text: &str,
        sample_rate: f64,
        center_hz: f64,
        baud: f64,
        carriers: usize,
    ) -> Vec<f32> {
        let mut source: Vec<bool> = Vec::new();
        for _ in 0..8 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            for c in MFSK_VARICODE[ch as u32 as usize].chars() {
                source.push(c == '1');
            }
        }
        for _ in 0..80 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        let mut symbols: Vec<u8> = Vec::new();
        let mut idx = 0usize;
        while idx < source.len() {
            let b0 = source.get(idx).copied().unwrap_or(false) as u8;
            let b1 = source.get(idx + 1).copied().unwrap_or(false) as u8;
            let b2 = source.get(idx + 2).copied().unwrap_or(false) as u8;
            idx += 3;
            symbols.push(b0 | (b1 << 1) | (b2 << 2));
        }
        let slots = symbols.len().div_ceil(carriers);
        let sps = sample_rate / baud;
        let spacing = 2.0 * baud;
        let freqs: Vec<f64> = (0..carriers)
            .map(|c| center_hz + (c as f64 - (carriers - 1) as f64 / 2.0) * spacing)
            .collect();
        let ws: Vec<f64> = freqs
            .iter()
            .map(|f| 2.0 * std::f64::consts::PI * f / sample_rate)
            .collect();
        let mut osc_phase = vec![0.0f64; carriers];
        let mut sym_phase = vec![0.0f64; carriers];
        let total = (slots as f64 * sps).ceil() as usize + (sample_rate * 0.1) as usize;
        let mut out = Vec::with_capacity(total);
        let amp = 0.5 / (carriers as f64).sqrt();
        for slot in 0..slots {
            for c in 0..carriers {
                let sym = symbols.get(slot * carriers + c).copied().unwrap_or(0);
                sym_phase[c] += std::f64::consts::PI + sym as f64 * std::f64::consts::FRAC_PI_4;
            }
            let start = (slot as f64 * sps) as usize;
            let end = (((slot + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                let env = (std::f64::consts::PI * u).sin();
                let mut sum = 0.0f64;
                for c in 0..carriers {
                    osc_phase[c] += ws[c];
                    sum += (osc_phase[c] + sym_phase[c]).sin();
                }
                out.push((sum * amp * env) as f32);
            }
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    #[test]
    fn decodes_non_fec_multi_carrier_8psk_ofdm() {
        let fs = 48_000.0;
        let text = "OFDM TEST";
        for (center, carriers) in [(1325.0f64, 4usize), (2250.0, 7)] {
            let audio = encode_multi_8psk(text, fs, center, 250.0, carriers);
            let mut decoder = MultiPskDecoder::new_multi_8psk(
                fs,
                250.0,
                carriers,
                2.0,
                &Psk31Config {
                    tone_hz: center,
                    baud: 250.0,
                },
            );
            let mut messages = Vec::new();
            for block in audio.chunks(512) {
                messages.extend(decoder.push(block));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.clone())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains(text),
                "center {center} carriers {carriers} decoded {joined:?} corr {}",
                decoder.corr_hz
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ofdm_fec(
        text: &str,
        sample_rate: f64,
        baud: f64,
        carriers: usize,
        center_hz: f64,
        k: usize,
        poly1: u32,
        poly2: u32,
        depth: usize,
        punctured: bool,
        xpsk: bool,
        tail_nuls: usize,
    ) -> Vec<f32> {
        let state_mask = (1u32 << k) - 1;
        let mut source: Vec<bool> = Vec::new();
        for _ in 0..6 {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        for ch in text.chars() {
            for c in MFSK_VARICODE[ch as u32 as usize].chars() {
                source.push(c == '1');
            }
        }
        for _ in 0..tail_nuls {
            for c in MFSK_VARICODE[0].chars() {
                source.push(c == '1');
            }
        }
        let mut inlv = PskrInterleaver::new(depth, true);
        let mut state = 0u32;
        let mut symbols: Vec<u8> = Vec::new();
        let mut xpsk_sym = 0u32;
        let mut bitcount = 0i32;
        for &bit in &source {
            state = ((state << 1) | u32::from(bit)) & state_mask;
            let o0 = ((state & poly1).count_ones() & 1) as i32;
            let o1 = ((state & poly2).count_ones() & 1) as i32;
            let mut syms = [o1, o0];
            inlv.symbols(&mut syms);
            let fec = (syms[1] & 1) | ((syms[0] & 1) << 1);
            if xpsk {
                symbols.push(fec as u8);
            } else if punctured {
                if bitcount == 0 {
                    xpsk_sym = fec as u32;
                    bitcount = 2;
                } else {
                    xpsk_sym |= ((fec & 1) as u32) << 2;
                    symbols.push((xpsk_sym & 7) as u8);
                    xpsk_sym = 0;
                    bitcount = 0;
                }
            } else if bitcount == 0 {
                xpsk_sym = fec as u32;
                bitcount = 2;
            } else if bitcount == 2 {
                xpsk_sym |= ((fec & 1) as u32) << 2;
                symbols.push((xpsk_sym & 7) as u8);
                xpsk_sym = ((fec & 2) as u32) >> 1;
                bitcount = 1;
            } else {
                xpsk_sym |= ((fec & 1) as u32) << 1;
                xpsk_sym |= ((fec & 2) as u32) << 1;
                symbols.push((xpsk_sym & 7) as u8);
                xpsk_sym = 0;
                bitcount = 0;
            }
        }
        const ANGLES8: [f64; 8] = [0.0, 45.0, 135.0, 90.0, 315.0, 270.0, 180.0, 225.0];
        const ANGLESX: [f64; 4] = [45.0, 135.0, 315.0, 225.0];
        let slots = symbols.len().div_ceil(carriers);
        let sps = sample_rate / baud;
        let spacing = 2.0 * baud;
        let freqs: Vec<f64> = (0..carriers)
            .map(|c| center_hz + (c as f64 - (carriers - 1) as f64 / 2.0) * spacing)
            .collect();
        let ws: Vec<f64> = freqs
            .iter()
            .map(|f| 2.0 * std::f64::consts::PI * f / sample_rate)
            .collect();
        let mut osc_phase = vec![0.0f64; carriers];
        let mut sym_phase = vec![0.0f64; carriers];
        let mut out =
            Vec::with_capacity((slots as f64 * sps) as usize + (sample_rate * 0.2) as usize);
        let amp = 0.5 / (carriers as f64).sqrt();
        for slot in 0..slots {
            for c in 0..carriers {
                let sym = symbols.get(slot * carriers + c).copied().unwrap_or(0) as usize;
                let deg = if xpsk {
                    ANGLESX[sym & 3]
                } else {
                    ANGLES8[sym & 7]
                };
                sym_phase[c] += deg.to_radians();
            }
            let start = (slot as f64 * sps) as usize;
            let end = (((slot + 1) as f64) * sps).ceil() as usize;
            let len = end.saturating_sub(start).max(1);
            for k in 0..len {
                let u = (k as f64 + 0.5) / len as f64;
                let env = (std::f64::consts::PI * u).sin();
                let mut sum = 0.0f64;
                for c in 0..carriers {
                    osc_phase[c] += ws[c];
                    sum += (osc_phase[c] + sym_phase[c]).sin();
                }
                out.push((sum * amp * env) as f32);
            }
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.2) as usize));
        out
    }

    fn run_multi_decoder(mut decoder: MultiPskDecoder, audio: &[f32]) -> String {
        let mut messages = Vec::new();
        for block in audio.chunks(512) {
            messages.extend(decoder.push(block));
        }
        messages.extend(decoder.flush());
        messages
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn decodes_ofdm_fec_modes() {
        let fs = 48_000.0;
        let text = "OFDM FEC TEST";
        // OFDM500F: 4 x 62.5 baud xPSK, K=15, depth 2000.
        let audio = encode_ofdm_fec(
            text, fs, 62.5, 4, 1500.0, 15, 0o44735, 0o63057, 2000, false, true, 200,
        );
        let decoder = MultiPskDecoder::new_ofdm500f(
            fs,
            &Psk31Config {
                tone_hz: 1500.0,
                baud: 62.5,
            },
        );
        let joined = run_multi_decoder(decoder, &audio);
        assert!(joined.contains(text), "OFDM500F decoded {joined:?}");
        // OFDM750F: 3 x 125 baud 8PSK, K=13, depth 3600.
        let audio = encode_ofdm_fec(
            text, fs, 125.0, 3, 1500.0, 13, 0o16461, 0o12767, 3600, false, false, 360,
        );
        let decoder = MultiPskDecoder::new_ofdm750f(
            fs,
            &Psk31Config {
                tone_hz: 1500.0,
                baud: 125.0,
            },
        );
        let joined = run_multi_decoder(decoder, &audio);
        assert!(joined.contains(text), "OFDM750F decoded {joined:?}");
        // OFDM2000F: 8 x 125 baud 8PSK, punctured K=11, depth 4800.
        let audio = encode_ofdm_fec(
            text, fs, 125.0, 8, 1325.0, 11, 0o3073, 0o2365, 4800, true, false, 480,
        );
        let decoder = MultiPskDecoder::new_ofdm2000f(
            fs,
            &Psk31Config {
                tone_hz: 1325.0,
                baud: 125.0,
            },
        );
        let joined = run_multi_decoder(decoder, &audio);
        assert!(joined.contains(text), "OFDM2000F decoded {joined:?}");
    }

    #[test]
    fn decodes_ofdm_with_vestigial_pilot() {
        let fs = 48_000.0;
        let text = "OFDM TEST";
        // OFDM2000 (4 carriers x 250 baud, centre 1325 Hz): lowest carrier
        // 575 Hz, vestigial pilot one baud below at 325 Hz.
        let base = encode_multi_8psk(text, fs, 1325.0, 250.0, 4);
        for pilot_amp in [0.05f64, 0.15, 0.3, 0.5] {
            let mut audio = base.clone();
            let w = 2.0 * std::f64::consts::PI * 325.0 / fs;
            for (i, v) in audio.iter_mut().enumerate() {
                *v += ((w * i as f64).sin() * pilot_amp) as f32;
            }
            let decoder = MultiPskDecoder::new_multi_8psk(
                fs,
                250.0,
                4,
                2.0,
                &Psk31Config {
                    tone_hz: 1325.0,
                    baud: 250.0,
                },
            );
            let joined = run_multi_decoder(decoder, &audio);
            assert!(
                joined.contains(text),
                "pilot amp {pilot_amp}: decoded {joined:?}"
            );
        }
    }

    #[test]
    fn viterbi_metrics_are_normalised() {
        let mut q = QpskViterbi::new();
        q.metrics[q.ptr] = [1_900_000; 16];
        let _ = q.push([1000, 1000, 1000, 1000]);
        let row_max = q.metrics[q.ptr].iter().copied().max().unwrap();
        assert_eq!(row_max, 0, "QPSK metric row should be shifted to zero max");
        assert!(q.metrics[q.ptr].iter().all(|m| m.abs() < (1 << 22)));

        let mut p = PskrViterbi::new(PSKR_K, PSKR_POLY1, PSKR_POLY2, PSKR_TRACEBACK);
        p.metrics = vec![1_900_000; p.states];
        let _ = p.push([3000, 3000]);
        let max = p.metrics.iter().copied().max().unwrap();
        assert_eq!(max, 0, "PSK-R metric row should be shifted to zero max");
        assert!(p.metrics.iter().all(|m| m.abs() < (1 << 22)));
    }
}
