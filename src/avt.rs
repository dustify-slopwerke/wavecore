//! AVT SSTV digital header / trailer detector.
//!
//! AVT SSTV transmits a 16-bit digital word framed by a ~10 ms 1900 Hz burst:
//! the high byte carries a 3-bit mode index and 5-bit position, and the low
//! byte is its bitwise complement.  The position gives the delay from the end
//! of the header to the start of the image:
//! `(31 - position) * WORDTIME + BITTIME/2`, where
//! `WORDTIME = 5.3108 / 32 s` covers one digital word and
//! `BITTIME = WORDTIME / 17` is the bit period (~9.76 ms).
//! Bits are FSK-keyed around 1900 Hz: a frequency above 1900 Hz is 1 and
//! below 1900 Hz is 0.

use crate::afsk::Biquad;

pub const WORDTIME_S: f64 = 5.3108 / 32.0;
pub const BITTIME_S: f64 = WORDTIME_S / 17.0;

#[derive(Clone, Debug, PartialEq)]
pub struct AvtHeader {
    /// Seconds from the start of the stream to the start of the 1900 Hz burst.
    pub time_s: f64,
    /// Raw 16-bit code word (high byte plus complemented low byte).
    pub code: u16,
    /// 3-bit mode field from the high byte (bits 5..7).
    pub mode: u8,
    /// 5-bit position field from the high byte (bits 0..4).
    pub position: u8,
    /// Calculated delay from header end to image start, in seconds.
    pub delay_s: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Search,
    InBurst,
    Bits,
}

pub struct AvtHeaderDecoder {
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
    near_count: usize,
    far_count: usize,
    burst_start: u64,
    bit_start_sample: u64,
    next_bit: f64,
    bit_samples: f64,
    bit_index: u32,
    code: u16,
}

impl AvtHeaderDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let w = 2.0 * std::f64::consts::PI * 1700.0 / sample_rate;
        let lp = || {
            [
                Biquad::lowpass(sample_rate, 1200.0, 0.707),
                Biquad::lowpass(sample_rate, 1200.0, 0.707),
            ]
        };
        let smooth_alpha = (1.0 - (-2.0 * std::f64::consts::PI * 350.0 / sample_rate).exp()) as f32;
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
            state: State::Search,
            near_count: 0,
            far_count: 0,
            burst_start: 0,
            bit_start_sample: 0,
            next_bit: 0.0,
            bit_samples: sample_rate * BITTIME_S,
            bit_index: 0,
            code: 0,
        }
    }

    fn near_1900(freq: f32) -> bool {
        (freq - 1900.0).abs() <= 60.0
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<AvtHeader> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let debounce = ((fs * 0.0008).round() as usize).max(2);
        let min_burst = fs * 0.0070;
        let max_burst = fs * 0.0140;
        for &sample in samples {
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
            let near = Self::near_1900(self.smooth);
            match self.state {
                State::Search => {
                    if near {
                        if self.near_count == 0 {
                            self.burst_start = t;
                        }
                        self.near_count += 1;
                        self.far_count = 0;
                        // Once the burst is at least ~2 ms long we start
                        // watching for its falling edge; the debounce delay
                        // makes the eventual duration estimate unbiased.
                        if (self.near_count as f64) >= debounce as f64
                            && (t - self.burst_start) as f64 >= fs * 0.004
                        {
                            self.state = State::InBurst;
                            self.far_count = 0;
                        }
                    } else {
                        self.near_count = 0;
                    }
                }
                State::InBurst => {
                    if near {
                        self.far_count = 0;
                    } else {
                        self.far_count += 1;
                        if self.far_count >= debounce {
                            let burst_end = t.saturating_sub(debounce as u64);
                            let dur = burst_end.saturating_sub(self.burst_start) as f64;
                            if dur >= min_burst && dur <= max_burst {
                                self.bit_start_sample = burst_end;
                                self.next_bit = burst_end as f64 + self.bit_samples * 0.5;
                                self.bit_index = 0;
                                self.code = 0;
                                self.state = State::Bits;
                            } else {
                                self.state = State::Search;
                                self.near_count = 0;
                                self.far_count = 0;
                            }
                        }
                    }
                }
                State::Bits => {
                    if t as f64 >= self.next_bit {
                        self.next_bit += self.bit_samples;
                        let bit = u16::from(self.smooth > 1900.0);
                        self.code = (self.code << 1) | bit;
                        self.bit_index += 1;
                        if self.bit_index == 16 {
                            let hi = ((self.code >> 8) & 0xFF) as u8;
                            let lo = (self.code & 0xFF) as u8;
                            if hi == (lo ^ 0xFF) {
                                let mode = (hi >> 5) & 0x07;
                                let position = hi & 0x1F;
                                let delay_s =
                                    ((31 - position) as f64 * WORDTIME_S) + BITTIME_S * 0.5;
                                out.push(AvtHeader {
                                    time_s: self.burst_start as f64 / fs,
                                    code: self.code,
                                    mode,
                                    position,
                                    delay_s,
                                });
                            }
                            self.state = State::Search;
                            self.near_count = 0;
                            self.far_count = 0;
                        }
                    }
                    // A header cannot stretch much beyond 16 bit periods;
                    // abandon if the burst restarts/timeout occurs without
                    // reaching a complete word.
                    if t.saturating_sub(self.bit_start_sample) > (fs * (BITTIME_S * 18.5)) as u64 {
                        self.state = State::Search;
                        self.near_count = 0;
                        self.far_count = 0;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> Vec<AvtHeader> {
        Vec::new()
    }
}

/// Encode an AVT 16-bit digital header word (10 ms 1900 Hz burst, 16 FSK
/// bits MSB-first at 2000/1800 Hz).
pub fn encode_header(code: u16, fs: f64) -> Vec<f32> {
    let mut out = Vec::new();
    let mut phase = 0.0f64;
    let mut tone = |out: &mut Vec<f32>, hz: f64, dur_s: f64| {
        let n = (dur_s * fs).round() as usize;
        let w = 2.0 * std::f64::consts::PI * hz / fs;
        for _ in 0..n {
            phase += w;
            out.push((phase.sin() * 0.5) as f32);
        }
    };
    tone(&mut out, 1900.0, 0.010);
    for shift in (0..16).rev() {
        let bit = (code >> shift) & 1 != 0;
        tone(&mut out, if bit { 2000.0 } else { 1800.0 }, BITTIME_S);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_avt_header_fields() {
        let fs = 16_000.0;
        // High byte 0xA3 = mode 5, position 3; low byte complement 0x5C.
        let code = 0xA35Cu16;
        let audio = encode_header(code, fs);
        let mut dec = AvtHeaderDecoder::new(fs);
        let mut headers = Vec::new();
        for block in audio.chunks(512) {
            headers.extend(dec.push(block));
        }
        headers.extend(dec.flush());
        assert_eq!(headers.len(), 1, "{headers:?}");
        let h = &headers[0];
        assert_eq!(h.code, code);
        assert_eq!(h.mode, 5);
        assert_eq!(h.position, 3);
        let expected = 28.0 * WORDTIME_S + BITTIME_S * 0.5;
        assert!((h.delay_s - expected).abs() < 1e-9);
        assert!(h.time_s < 0.01, "time {}", h.time_s);
    }

    #[test]
    fn rejects_bad_complement_and_line_sync() {
        let fs = 16_000.0;
        // 5 ms 1900 Hz line sync should be ignored.
        let mut line_sync = Vec::new();
        let n = (0.005 * fs) as usize;
        for i in 0..n {
            let ph = 2.0 * std::f64::consts::PI * 1900.0 * i as f64 / fs;
            line_sync.push((ph.sin() * 0.5) as f32);
        }
        let mut dec = AvtHeaderDecoder::new(fs);
        assert!(dec.push(&line_sync).is_empty());
        let bad = encode_header(0x1234, fs);
        let mut dec = AvtHeaderDecoder::new(fs);
        assert!(dec.push(&bad).is_empty());
    }
}
