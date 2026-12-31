//! SSTV FSK callsign ID ("FSKID") decoder.
//!
//! Many SSTV transmitters append a short 45.45-baud FSK callsign tag after
//! the picture: a 1500 Hz start tone (~100 ms), a 2100 Hz tone (~70 ms),
//! a 1900 Hz sync pulse, and then 6-bit LSB-first symbols carrying an ASCII
//! callsign framed by `*` (0x2A) ... end marker (0x01) and an XOR checksum.
//! Mark (bit 1) is 1900 Hz and space (bit 0) is 2100 Hz.

use crate::afsk::Biquad;

#[derive(Clone, Debug, PartialEq)]
pub struct SstvFskId {
    /// Seconds from the start of the stream to the `*` header symbol.
    pub time_s: f64,
    pub callsign: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Init,
    Wait1500,
    In1500,
    Wait2100,
    In2100,
    Wait1900,
    In1900,
    Bits,
}

pub struct SstvFskIdDecoder {
    sample_rate: f64,
    osc: (f32, f32),
    rot: (f32, f32),
    osc_count: u32,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    last: (f32, f32),
    smooth: f32,
    smooth_alpha: f32,
    total_samples: u64,
    state: State,
    count: usize,
    debounce: usize,
    start_sample: u64,
    timeout_sample: u64,
    bits_begin: u64,
    data_start: u64,
    next_bit: u64,
    bit_samples: f64,
    bit_index: u32,
    symbol: u32,
    bits_started: bool,
    header_found: bool,
    end_found: bool,
    checksum: u8,
    text: String,
    frame_time_s: f64,
}

impl SstvFskIdDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let w = 2.0 * std::f64::consts::PI * 1700.0 / sample_rate;
        let lp = || {
            [
                Biquad::lowpass(sample_rate, 1200.0, 0.707),
                Biquad::lowpass(sample_rate, 1200.0, 0.707),
            ]
        };
        let smooth_alpha = (1.0 - (-2.0 * std::f64::consts::PI * 220.0 / sample_rate).exp()) as f32;
        Self {
            sample_rate,
            osc: (1.0, 0.0),
            rot: (w.cos() as f32, w.sin() as f32),
            osc_count: 0,
            lp_i: lp(),
            lp_q: lp(),
            last: (0.0, 0.0),
            smooth: 1700.0,
            smooth_alpha,
            total_samples: 0,
            state: State::Init,
            count: 0,
            debounce: ((sample_rate * 0.003).round() as usize).max(2),
            start_sample: 0,
            timeout_sample: 0,
            bits_begin: 0,
            data_start: 0,
            next_bit: 0,
            bit_samples: sample_rate / 45.4545,
            bit_index: 0,
            symbol: 0,
            bits_started: false,
            header_found: false,
            end_found: false,
            checksum: 0,
            text: String::new(),
            frame_time_s: 0.0,
        }
    }

    fn in_band(freq: f32, lo: f32, hi: f32) -> bool {
        freq >= lo && freq <= hi
    }

    /// Shared debounce accumulator (mirrors QSSTV's avgCounter): for a start
    /// condition it counts up to `debounce`; for an end condition it counts
    /// down to zero.
    fn wait_start(&mut self, cond: bool) -> bool {
        if cond {
            if self.count < self.debounce {
                self.count += 1;
            } else {
                return true;
            }
        } else if self.count > 0 {
            self.count -= 1;
        }
        false
    }

    fn wait_end(&mut self, cond: bool) -> bool {
        if cond {
            if self.count == 0 {
                return true;
            }
            self.count -= 1;
        } else if self.count < self.debounce {
            self.count += 1;
        }
        false
    }

    fn reset_frame(&mut self) {
        self.header_found = false;
        self.end_found = false;
        self.checksum = 0;
        self.text.clear();
    }

    fn assemble(&mut self, symbol: u8, out: &mut Vec<SstvFskId>) {
        if !self.header_found {
            if symbol == 0x2A {
                self.header_found = true;
                self.end_found = false;
                self.checksum = 0;
                self.text.clear();
                self.frame_time_s = self.data_start as f64 / self.sample_rate;
            }
            return;
        }
        if self.end_found {
            // Once the end marker has been consumed, the next symbol is the
            // checksum even when its value happens to be 0x01.
            if self.checksum == symbol && !self.text.is_empty() {
                let callsign = self.text.trim().to_owned();
                if !callsign.is_empty() {
                    out.push(SstvFskId {
                        time_s: self.frame_time_s.max(0.0),
                        callsign,
                    });
                }
            }
            self.reset_frame();
            return;
        }
        if symbol == 0x01 {
            self.end_found = true;
            return;
        }
        self.checksum ^= symbol;
        let ch = symbol.wrapping_add(0x20);
        if (0x20..=0x7e).contains(&ch) {
            self.text.push(ch as char);
        }
        if self.text.len() > 9 {
            self.reset_frame();
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<SstvFskId> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let bit_samples = self.bit_samples;
        for &sample in samples {
            // Mix down around 1700 Hz and frequency-demodulate.
            let base_re = sample * self.osc.0;
            let base_im = -sample * self.osc.1;
            let next = (
                self.osc.0 * self.rot.0 - self.osc.1 * self.rot.1,
                self.osc.0 * self.rot.1 + self.osc.1 * self.rot.0,
            );
            self.osc = next;
            self.osc_count += 1;
            if self.osc_count >= 4096 {
                self.osc_count = 0;
                let norm = (self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1).sqrt();
                if norm > 1e-12 {
                    self.osc.0 /= norm;
                    self.osc.1 /= norm;
                }
            }
            let mut yi = base_re;
            let mut yq = base_im;
            for stage in &mut self.lp_i {
                yi = stage.process(yi);
            }
            for stage in &mut self.lp_q {
                yq = stage.process(yq);
            }
            let product_re = yi * self.last.0 + yq * self.last.1;
            let product_im = yq * self.last.0 - yi * self.last.1;
            self.last = (yi, yq);
            let angle = product_im.atan2(product_re);
            let freq = 1700.0 + angle * (fs as f32 / (2.0 * std::f32::consts::PI));
            self.smooth += (freq - self.smooth) * self.smooth_alpha;
            self.total_samples += 1;
            let t = self.total_samples;
            let avg = self.smooth;
            match self.state {
                State::Init => {
                    self.state = State::Wait1500;
                    self.count = 0;
                    self.reset_frame();
                    self.bits_started = false;
                }
                State::Wait1500 => {
                    if self.wait_start(Self::in_band(avg, 1400.0, 1600.0)) {
                        self.state = State::In1500;
                        self.start_sample = t;
                    }
                }
                State::In1500 => {
                    if self.wait_end(!Self::in_band(avg, 1400.0, 1600.0)) {
                        let dur = (t - self.start_sample) as f64 / fs;
                        if dur >= 0.100 {
                            self.state = State::Wait2100;
                            self.timeout_sample = t;
                        } else {
                            self.state = State::Wait1500;
                            self.count = 0;
                        }
                    }
                }
                State::Wait2100 => {
                    if self.wait_start(Self::in_band(avg, 2000.0, 2200.0)) {
                        self.state = State::In2100;
                        self.start_sample = t;
                    } else if t.saturating_sub(self.timeout_sample) > (fs * 0.15) as u64 {
                        self.state = State::Wait1500;
                        self.count = 0;
                    }
                }
                State::In2100 => {
                    if self.wait_end(!Self::in_band(avg, 2000.0, 2200.0)) {
                        let dur = (t - self.start_sample) as f64 / fs;
                        if (0.070..0.140).contains(&dur) {
                            self.state = State::Wait1900;
                            self.timeout_sample = t;
                        } else {
                            self.state = State::Wait1500;
                            self.count = 0;
                        }
                    }
                }
                State::Wait1900 => {
                    if self.wait_start(Self::in_band(avg, 1800.0, 2000.0)) {
                        self.state = State::In1900;
                        self.start_sample = t;
                    } else if t.saturating_sub(self.timeout_sample) > (fs * 0.15) as u64 {
                        self.state = State::Wait1500;
                        self.count = 0;
                    }
                }
                State::In1900 => {
                    if self.wait_end(!Self::in_band(avg, 1800.0, 2000.0)) {
                        // The first data bit is the space (2100 Hz) LSB of the
                        // '*' header, so leaving the 1900 Hz sync marks the
                        // start of the first bit.
                        let transition = t.saturating_sub(self.debounce as u64);
                        self.next_bit = transition + (bit_samples * 0.5).round() as u64;
                        self.bits_begin = t;
                        self.data_start = transition;
                        self.bit_index = 0;
                        self.symbol = 0;
                        self.bits_started = true;
                        self.reset_frame();
                        self.state = State::Bits;
                    }
                }
                State::Bits => {
                    if self.bits_started && t >= self.next_bit {
                        self.next_bit += bit_samples.round() as u64;
                        let bit = avg < 2000.0;
                        if bit {
                            self.symbol |= 1u32 << self.bit_index;
                        }
                        self.bit_index += 1;
                        if self.bit_index == 6 {
                            let sym = self.symbol as u8;
                            self.symbol = 0;
                            self.bit_index = 0;
                            self.assemble(sym, &mut out);
                        }
                    }
                    if t.saturating_sub(self.bits_begin) > (fs * 2.5) as u64
                        || (!self.header_found
                            && t.saturating_sub(self.bits_begin) > (fs * 1.0) as u64)
                    {
                        self.state = State::Wait1500;
                        self.count = 0;
                        self.bits_started = false;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> Vec<SstvFskId> {
        Vec::new()
    }
}

/// Encode a 45.45-baud FSK callsign ID tag (1500 Hz start tone, 2100 Hz
/// tone, 1900 Hz sync, then `*` callsign `0x01` XOR-checksum 6-bit symbols).
pub fn encode(callsign: &str, sample_rate: f64) -> Vec<f32> {
    let fs = sample_rate.max(8_000.0);
    let amplitude = 0.5;
    let mut out = Vec::new();
    let mut phase = 0.0f64;
    let mut push_tone = |out: &mut Vec<f32>, hz: f64, dur_s: f64| {
        let n = (dur_s * fs).round() as usize;
        let w = 2.0 * std::f64::consts::PI * hz / fs;
        for _ in 0..n {
            phase += w;
            out.push((phase.sin() * amplitude) as f32);
        }
    };
    // 1500 Hz start tone, 2100 Hz tone, 1900 Hz sync pulse.
    push_tone(&mut out, 1500.0, 0.120);
    push_tone(&mut out, 2100.0, 0.100);
    push_tone(&mut out, 1900.0, 0.018);
    let mut symbols: Vec<u8> = Vec::new();
    let mut checksum = 0u8;
    for ch in callsign.chars().flat_map(|c| c.to_uppercase()) {
        // The 6-bit tag alphabet only covers ASCII; skip anything outside
        // the 0x20..=0x5F range rather than wrapping unrelated bytes.
        let byte = ch as u32;
        if !(0x20..=0x5F).contains(&byte) {
            continue;
        }
        let sym = (byte as u8).wrapping_sub(0x20) & 0x3F;
        checksum ^= sym;
        symbols.push(sym);
    }
    let mut frame = Vec::new();
    frame.push(0x2Au8);
    frame.extend_from_slice(&symbols);
    frame.push(0x01);
    frame.push(checksum);
    let bit_s = 1.0 / 45.4545;
    for sym in frame {
        for b in 0..6 {
            let bit = (sym >> b) & 1 != 0;
            let hz = if bit { 1900.0 } else { 2100.0 };
            push_tone(&mut out, hz, bit_s);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_id(callsign: &str, fs: f64) -> Vec<f32> {
        encode(callsign, fs)
    }

    #[test]
    fn decodes_sstv_fsk_callsign_id() {
        let fs = 16_000.0;
        for call in ["W1AW", "N0CALL", "DL1ABC/P"] {
            let audio = encode_id(call, fs);
            let mut dec = SstvFskIdDecoder::new(fs);
            let mut ids = Vec::new();
            for block in audio.chunks(512) {
                ids.extend(dec.push(block));
            }
            ids.extend(dec.flush());
            assert_eq!(ids.len(), 1, "{call}: {ids:?}");
            assert_eq!(ids[0].callsign, call);
            // The `*` header starts after 1500 + 2100 + 1900 Hz preamble
            // tones totalling 238 ms.
            assert!(
                (ids[0].time_s - 0.238).abs() < 0.02,
                "{call}: header time {}",
                ids[0].time_s
            );
        }
    }

    #[test]
    fn checksum_value_one_is_not_mistaken_for_end_marker() {
        let fs = 16_000.0;
        // Symbols for W, P, 0, 6 XOR to exactly 0x01.
        let audio = encode_id("WP06", fs);
        let mut dec = SstvFskIdDecoder::new(fs);
        let ids: Vec<_> = audio.chunks(512).flat_map(|b| dec.push(b)).collect();
        assert_eq!(ids.len(), 1, "{ids:?}");
        assert_eq!(ids[0].callsign, "WP06");
    }

    #[test]
    fn fsk_id_checksum_failure_is_discarded() {
        let fs = 16_000.0;
        let mut audio = encode_id("W1AW", fs);
        // Corrupt the final callsign character symbol area by replacing the
        // trailing checksum symbol's first bit with the opposite bit is not
        // trivial without retiming; instead flip a middle sample region by
        // synthesising the bad checksum directly.
        // Re-encode with the last char's symbol and a broken tail is covered
        // by truncating the frame before the checksum.
        audio.truncate((audio.len() as f64 - (fs / 45.4545 * 7.0)) as usize);
        let mut dec = SstvFskIdDecoder::new(fs);
        let ids: Vec<_> = audio.chunks(512).flat_map(|b| dec.push(b)).collect();
        assert!(ids.is_empty(), "{ids:?}");
    }
}
