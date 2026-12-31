//! DCF77 77.5 kHz amplitude-modulated time-signal decoder.
//!
//! Works on an audio-level envelope of the 77.5 kHz carrier (for example an
//! AM-demodulated recording or a front-end envelope output).  Each second has
//! a 100 ms (bit 0) or 200 ms (bit 1) carrier reduction at 15 % amplitude;
//! second 59 has no reduction and marks the minute boundary.  The decoder
//! measures pulse widths, synchronises on the missing pulse (a ~2 s gap
//! between falling edges), collects 59 coded seconds, checks the three even
//! parity bits and BCD ranges, and reports the decoded UTC/local CET/CEST time.

use crate::afsk::Biquad;

#[derive(Clone, Debug, PartialEq)]
pub struct Dcf77Time {
    pub time_s: f64,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    /// ISO weekday: 1 = Monday .. 7 = Sunday.
    pub weekday: u8,
    pub hour: u8,
    pub minute: u8,
    pub summer_time: bool,
    pub leap_second: bool,
    pub bits: [u8; 59],
}

impl Dcf77Time {
    pub fn weekday_name(&self) -> &'static str {
        match self.weekday {
            1 => "Mon",
            2 => "Tue",
            3 => "Wed",
            4 => "Thu",
            5 => "Fri",
            6 => "Sat",
            7 => "Sun",
            _ => "?",
        }
    }
    pub fn text(&self) -> String {
        let zone = if self.summer_time { "CEST" } else { "CET" };
        let leap = if self.leap_second { " LEAP" } else { "" };
        format!(
            "{:04}-{:02}-{:02} {} {:02}:{:02} {}{}",
            self.year,
            self.month,
            self.day,
            self.weekday_name(),
            self.hour,
            self.minute,
            zone,
            leap
        )
    }
}

pub struct Dcf77Decoder {
    sample_rate: f64,
    lp: [Biquad; 2],
    peak: f32,
    decay: f32,
    low: bool,
    low_start: u64,
    sample_index: u64,
    last_fall_s: Option<f64>,
    frame_active: bool,
    frame_start_s: f64,
    frame_bits: Vec<u8>,
}

impl Dcf77Decoder {
    pub fn new(sample_rate: f64) -> Self {
        let sample_rate = sample_rate.max(1_000.0);
        Self {
            sample_rate,
            lp: [
                Biquad::lowpass(sample_rate, 12.0, 0.707),
                Biquad::lowpass(sample_rate, 12.0, 0.707),
            ],
            peak: 0.0,
            decay: (-1.0 / (5.0 * sample_rate)).exp() as f32,
            low: false,
            low_start: 0,
            sample_index: 0,
            last_fall_s: None,
            frame_active: false,
            frame_start_s: 0.0,
            frame_bits: Vec::new(),
        }
    }

    /// Feed audio samples; returns completed DCF77 frames.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Dcf77Time> {
        let mut out = Vec::new();
        for &sample in samples {
            let mut env = sample.abs();
            for stage in &mut self.lp {
                env = stage.process(env);
            }
            if env > self.peak {
                self.peak = env;
            } else {
                self.peak *= self.decay;
            }
            let n = self.sample_index;
            self.sample_index += 1;
            if self.peak < 1e-7 {
                continue;
            }
            let threshold = self.peak * 0.42;
            if !self.low && env < threshold {
                self.low = true;
                self.low_start = n;
            } else if self.low && env > threshold {
                self.low = false;
                let dur = (n - self.low_start) as f64 / self.sample_rate;
                if (0.04..=0.30).contains(&dur) {
                    self.handle_pulse(self.low_start as f64 / self.sample_rate, dur, &mut out);
                }
            }
        }
        out
    }

    fn handle_pulse(&mut self, fall_s: f64, dur_s: f64, out: &mut Vec<Dcf77Time>) {
        let bit = if (0.05..0.15).contains(&dur_s) {
            0u8
        } else if (0.15..0.28).contains(&dur_s) {
            1u8
        } else {
            return;
        };
        if let Some(prev) = self.last_fall_s {
            let gap = fall_s - prev;
            if (1.5..3.0).contains(&gap) {
                self.frame_active = true;
                self.frame_start_s = fall_s;
                self.frame_bits.clear();
            } else if gap > 3.0 || gap < 0.5 {
                self.frame_active = false;
                self.frame_bits.clear();
            }
        }
        self.last_fall_s = Some(fall_s);
        if self.frame_active {
            self.frame_bits.push(bit);
            if self.frame_bits.len() == 59 {
                if let Some(frame) = decode_frame(self.frame_start_s, &self.frame_bits) {
                    out.push(frame);
                }
                self.frame_active = false;
                self.frame_bits.clear();
            }
        }
    }
}

fn bcd(bits: &[u8], weights: &[u8]) -> Option<u8> {
    if bits.len() != weights.len() {
        return None;
    }
    let mut value = 0u16;
    let mut units = 0u16;
    let mut tens_digit = 0u16;
    for (&b, &w) in bits.iter().zip(weights.iter()) {
        if b != 0 {
            value += u16::from(w);
            if w < 10 {
                units += u16::from(w);
            } else {
                tens_digit += u16::from(w / 10);
            }
        }
    }
    // Each BCD nibble must itself be a decimal digit.
    if units > 9 || tens_digit > 9 {
        return None;
    }
    u8::try_from(value).ok()
}

fn even_parity(bits: &[u8], data: std::ops::RangeInclusive<usize>, parity: usize) -> bool {
    let ones: u32 = data.filter(|&i| bits[i] != 0).count() as u32 + bits[parity] as u32;
    ones % 2 == 0
}

fn decode_frame(time_s: f64, frame: &[u8]) -> Option<Dcf77Time> {
    if frame.len() != 59 {
        return None;
    }
    let mut bits = [0u8; 59];
    bits.copy_from_slice(frame);
    if bits[0] != 0 || bits[20] != 1 {
        return None;
    }
    if !even_parity(&bits, 21..=27, 28)
        || !even_parity(&bits, 29..=34, 35)
        || !even_parity(&bits, 36..=57, 58)
    {
        return None;
    }
    let minute = bcd(&bits[21..=27], &[1, 2, 4, 8, 10, 20, 40])?;
    let hour = bcd(&bits[29..=34], &[1, 2, 4, 8, 10, 20])?;
    let day = bcd(&bits[36..=41], &[1, 2, 4, 8, 10, 20])?;
    let weekday = bcd(&bits[42..=44], &[1, 2, 4])?;
    let month = bcd(&bits[45..=49], &[1, 2, 4, 8, 10])?;
    let year = bcd(&bits[50..=57], &[1, 2, 4, 8, 10, 20, 40, 80])?;
    if minute > 59
        || hour > 23
        || !crate::time_date::valid_civil_date(2000 + year as u32, month as u32, day as u32)
        || !(1..=7).contains(&weekday)
    {
        return None;
    }
    Some(Dcf77Time {
        time_s,
        year: 2000 + year as u32,
        month,
        day,
        weekday,
        hour,
        minute,
        // Z1 (bit 17) is 1 during Central European Summer Time; bit 16 is
        // the A1 changeover announcement and bit 19 (A2) warns of a leap
        // second at the end of the current hour.
        summer_time: bits[17] != 0,
        leap_second: bits[19] != 0,
        bits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_bits(year: u8, month: u8, day: u8, weekday: u8, hour: u8, minute: u8) -> [u8; 59] {
        let mut bits = [0u8; 59];
        bits[0] = 0;
        bits[20] = 1;
        let put_bcd = |bits: &mut [u8; 59], start: usize, count: usize, value: u8| {
            let units = value % 10;
            let tens = value / 10;
            for i in 0..4.min(count) {
                if (units >> i) & 1 != 0 {
                    bits[start + i] = 1;
                }
            }
            if count > 4 {
                for i in 0..(count - 4) {
                    if (tens >> i) & 1 != 0 {
                        bits[start + 4 + i] = 1;
                    }
                }
            }
        };
        put_bcd(&mut bits, 21, 7, minute);
        bits[28] = (bits[21..=27].iter().sum::<u8>()) % 2;
        put_bcd(&mut bits, 29, 6, hour);
        bits[35] = (bits[29..=34].iter().sum::<u8>()) % 2;
        put_bcd(&mut bits, 36, 6, day);
        put_bcd(&mut bits, 42, 3, weekday);
        put_bcd(&mut bits, 45, 5, month);
        put_bcd(&mut bits, 50, 8, year);
        bits[58] = (bits[36..=57].iter().sum::<u8>()) % 2;
        bits
    }

    fn synth_frame(bits: &[u8; 59], start_s: f64, fs: f64, out: &mut Vec<f32>) {
        let total = out.len();
        for (sec, &bit) in bits.iter().enumerate() {
            let sec_start = ((start_s + sec as f64) * fs).round() as usize;
            let low_len = if bit != 0 {
                (0.2 * fs).round() as usize
            } else {
                (0.1 * fs).round() as usize
            };
            for i in 0..fs as usize {
                let idx = sec_start + i;
                if idx >= total {
                    break;
                }
                let amp = if i < low_len { 0.15f64 } else { 1.0f64 };
                let phase = 2.0 * std::f64::consts::PI * 1000.0 * idx as f64 / fs;
                out[idx] = (phase.sin() * amp * 0.5) as f32;
            }
        }
    }

    #[test]
    fn summer_time_uses_z1_not_announcement_bits() {
        let mut bits = frame_bits(26, 7, 15, 3, 12, 30);
        // A1 only (changeover announcement): standard time still in effect.
        bits[16] = 1;
        let f = decode_frame(0.0, &bits).expect("frame");
        assert!(!f.summer_time);
        assert!(!f.leap_second);
        // Z1 set: CEST in effect; A2 set: leap-second warning.
        bits[17] = 1;
        bits[19] = 1;
        let f = decode_frame(0.0, &bits).expect("frame");
        assert!(f.summer_time);
        assert!(f.leap_second);
        assert!(f.text().contains("12:30 CEST LEAP"), "{}", f.text());
    }

    #[test]
    fn rejects_invalid_bcd_digits_even_with_valid_parity() {
        let mut bits = frame_bits(26, 12, 17, 4, 20, 35);
        // Set minute units to BCD 0xA (weights 2 + 8): numeric value 10 is
        // in range, but the nibble itself is not a decimal digit.
        bits[21..=24].fill(0);
        bits[22] = 1;
        bits[24] = 1;
        bits[28] = bits[21..=27].iter().sum::<u8>() % 2;
        assert!(decode_frame(0.0, &bits).is_none());
    }

    #[test]
    fn decodes_synthetic_dcf77_frame() {
        let fs = 8_000.0;
        let total_s = 126.0;
        let mut audio = vec![0.0f32; (total_s * fs) as usize];
        // Continuous carrier outside pulse frames keeps the envelope active.
        for (i, slot) in audio.iter_mut().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / fs;
            *slot = (phase.sin() * 0.5) as f32;
        }
        let frame1 = frame_bits(26, 12, 17, 4, 20, 35);
        let frame2 = frame_bits(26, 12, 17, 4, 20, 36);
        synth_frame(&frame1, 1.0, fs, &mut audio);
        synth_frame(&frame2, 61.0, fs, &mut audio);
        let mut decoder = Dcf77Decoder::new(fs);
        let mut frames = Vec::new();
        for block in audio.chunks(2048) {
            frames.extend(decoder.push(block));
        }
        assert!(
            frames.iter().any(|f| f.year == 2026
                && f.month == 12
                && f.day == 17
                && f.hour == 20
                && f.minute == 36),
            "{frames:?}"
        );
        let f = frames.last().unwrap();
        assert_eq!(f.weekday_name(), "Thu");
        assert!(f.text().contains("2026-12-17 Thu 20:36 CET"));
    }
}
