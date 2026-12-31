//! WWVB 60 kHz amplitude-modulated time-signal decoder.
//!
//! Works on an audio-level envelope of the 60 kHz carrier (AM-demodulated
//! signal or IQ magnitude).  Each UTC second starts with a 17 dB carrier
//! reduction: 0.2 s = binary 0, 0.5 s = binary 1, 0.8 s = position marker.
//! Markers occur at seconds 0, 9, 19, 29, 39, 49 and 59; the frame is
//! synchronised on the unique 9-second spacing between the second-0 and
//! second-9 markers (other marker spacings are 10 s except 59→0 at 1 s).
//! Fields are BCD minute/hour/day-of-year/year plus DUT1, leap-year,
//! leap-second and DST indicator bits.

use crate::afsk::Biquad;

#[derive(Clone, Debug, PartialEq)]
pub struct WwvbTime {
    pub time_s: f64,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub day_of_year: u16,
    /// DUT1 in tenths of a second (signed).
    pub dut1_tenths: i8,
    pub leap_year_indicator: bool,
    pub leap_second: bool,
    /// 0 = not in effect, 1 = ends today, 2 = begins today, 3 = in effect.
    pub dst_status: u8,
    pub symbols: [u8; 60],
}

impl WwvbTime {
    pub fn weekday_name(&self) -> &'static str {
        // Day of week from a civil date using Sakamoto's algorithm.
        const T: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
        let mut y = self.year as i32;
        let m = self.month as i32;
        let d = self.day as i32;
        if m < 3 {
            y -= 1;
        }
        let w = (y + y / 4 - y / 100 + y / 400 + T[(m - 1) as usize] + d) % 7;
        match w {
            0 => "Sun",
            1 => "Mon",
            2 => "Tue",
            3 => "Wed",
            4 => "Thu",
            5 => "Fri",
            _ => "Sat",
        }
    }

    pub fn text(&self) -> String {
        let sign = if self.dut1_tenths < 0 { '-' } else { '+' };
        let mag = self.dut1_tenths.unsigned_abs();
        format!(
            "{:04}-{:02}-{:02} {} {:02}:{:02} UTC DUT1 {}{}.{} DST {}",
            self.year,
            self.month,
            self.day,
            self.weekday_name(),
            self.hour,
            self.minute,
            sign,
            mag / 10,
            mag % 10,
            self.dst_status
        )
    }
}

pub struct WwvbDecoder {
    sample_rate: f64,
    lp: [Biquad; 2],
    peak: f32,
    decay: f32,
    low: bool,
    low_start: u64,
    sample_index: u64,
    recent: std::collections::VecDeque<(f64, u8)>,
    last_decoded_start: Option<f64>,
}

impl WwvbDecoder {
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
            recent: std::collections::VecDeque::new(),
            last_decoded_start: None,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<WwvbTime> {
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
                let symbol = if (0.12..0.35).contains(&dur) {
                    0u8
                } else if (0.35..0.65).contains(&dur) {
                    1u8
                } else if (0.65..0.95).contains(&dur) {
                    2u8
                } else {
                    continue;
                };
                let fall_s = self.low_start as f64 / self.sample_rate;
                self.handle_pulse(fall_s, symbol, &mut out);
            }
        }
        out
    }

    fn handle_pulse(&mut self, fall_s: f64, symbol: u8, out: &mut Vec<WwvbTime>) {
        self.recent.push_back((fall_s, symbol));
        while self.recent.len() > 80 {
            self.recent.pop_front();
        }
        if self.recent.len() < 60 {
            return;
        }
        // Look for a synchronous frame start: marker at index i, marker at
        // i+9 (~9 s later), and markers at 0/9/19/29/39/49/59.
        let len = self.recent.len();
        for start_idx in 0..=len.saturating_sub(60) {
            let start_time = self.recent[start_idx].0;
            if self.recent[start_idx].1 != 2 {
                continue;
            }
            if let Some(last) = self.last_decoded_start {
                if (start_time - last).abs() < 30.0 {
                    continue;
                }
            }
            let markers = [0usize, 9, 19, 29, 39, 49, 59];
            let mut ok = true;
            for &pos in &markers {
                if self.recent[start_idx + pos].1 != 2 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // Check spacing between marker 0 and 9 is roughly 9 s (not 10 s).
            let dt9 = self.recent[start_idx + 9].0 - start_time;
            if !(8.4..9.6).contains(&dt9) {
                continue;
            }
            let mut symbols = [0u8; 60];
            for pos in 0..60 {
                symbols[pos] = self.recent[start_idx + pos].1;
            }
            if let Some(frame) = decode_frame(start_time, &symbols) {
                out.push(frame);
                self.last_decoded_start = Some(start_time);
            }
        }
    }
}

fn field_value(symbols: &[u8; 60], positions: &[(usize, u32)]) -> u32 {
    let mut value = 0u32;
    for &(pos, weight) in positions {
        if symbols[pos] == 1 {
            value += weight;
        }
    }
    value
}

fn is_leap_year(year: u32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn bcd_value(symbols: &[u8; 60], units: &[(usize, u32)], tens: &[(usize, u32)]) -> Option<u32> {
    let units = field_value(symbols, units);
    let tens = field_value(symbols, tens);
    if units > 9 || tens > 90 || tens % 10 != 0 {
        return None;
    }
    Some(tens + units)
}

fn decode_frame(time_s: f64, symbols: &[u8; 60]) -> Option<WwvbTime> {
    let markers = [0usize, 9, 19, 29, 39, 49, 59];
    if markers.iter().any(|&p| symbols[p] != 2)
        || symbols
            .iter()
            .enumerate()
            .any(|(i, &s)| !markers.contains(&i) && s == 2)
    {
        return None;
    }
    let minute = bcd_value(
        symbols,
        &[(5, 8), (6, 4), (7, 2), (8, 1)],
        &[(1, 40), (2, 20), (3, 10)],
    )?;
    let hour = bcd_value(
        symbols,
        &[(15, 8), (16, 4), (17, 2), (18, 1)],
        &[(12, 20), (13, 10)],
    )?;
    let doy_tens_units = bcd_value(
        symbols,
        &[(30, 8), (31, 4), (32, 2), (33, 1)],
        &[(25, 80), (26, 40), (27, 20), (28, 10)],
    )?;
    let doy = doy_tens_units
        + if symbols[22] == 1 { 200 } else { 0 }
        + if symbols[23] == 1 { 100 } else { 0 };
    let year2 = bcd_value(
        symbols,
        &[(50, 8), (51, 4), (52, 2), (53, 1)],
        &[(45, 80), (46, 40), (47, 20), (48, 10)],
    )?;
    if minute > 59 || hour > 23 || year2 > 99 {
        return None;
    }
    let year = 2000 + year2;
    let max_doy = if is_leap_year(year) { 366 } else { 365 };
    if doy == 0 || doy > max_doy {
        return None;
    }
    let mut remaining = doy as u32;
    let mut month = 1u8;
    loop {
        let dim = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => {
                if is_leap_year(year) {
                    29
                } else {
                    28
                }
            }
            _ => return None,
        };
        if remaining <= dim {
            break;
        }
        remaining -= dim;
        month += 1;
        if month > 12 {
            return None;
        }
    }
    let day = remaining as u8;
    let dut1_mag = [0.8, 0.4, 0.2, 0.1]
        .iter()
        .enumerate()
        .filter(|(i, _)| symbols[40 + i] == 1)
        .map(|(_, &w)| w)
        .sum::<f64>();
    // The standard DUT1 range is 0.0-0.9 s; all four magnitude bits would
    // encode an impossible 1.5 s, so reject the frame.
    if (dut1_mag * 10.0).round() > 9.0 {
        return None;
    }
    // Sign: positive sets bits 36 and 38, negative sets bit 37.
    let dut1_tenths = ((dut1_mag * 10.0).round() as i8)
        * if symbols[37] == 1 {
            -1
        } else if symbols[36] == 1 || symbols[38] == 1 {
            1
        } else {
            0
        };
    let dst_status = ((symbols[57] == 1) as u8) << 1 | (symbols[58] == 1) as u8;
    Some(WwvbTime {
        time_s,
        year,
        month,
        day,
        hour: hour as u8,
        minute: minute as u8,
        day_of_year: doy as u16,
        dut1_tenths,
        leap_year_indicator: symbols[55] == 1,
        leap_second: symbols[56] == 1,
        dst_status,
        symbols: *symbols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_symbols(year: u8, doy: u16, hour: u8, minute: u8, dut1_tenths: i8) -> [u8; 60] {
        let mut symbols = [0u8; 60];
        for &p in &[0usize, 9, 19, 29, 39, 49, 59] {
            symbols[p] = 2;
        }
        let put = |symbols: &mut [u8; 60], positions: &[(usize, u32)], mut value: u32| {
            for &(pos, w) in positions {
                if value >= w {
                    symbols[pos] = 1;
                    value -= w;
                }
            }
        };
        put(
            &mut symbols,
            &[(1, 40), (2, 20), (3, 10), (5, 8), (6, 4), (7, 2), (8, 1)],
            minute as u32,
        );
        put(
            &mut symbols,
            &[(12, 20), (13, 10), (15, 8), (16, 4), (17, 2), (18, 1)],
            hour as u32,
        );
        put(
            &mut symbols,
            &[
                (22, 200),
                (23, 100),
                (25, 80),
                (26, 40),
                (27, 20),
                (28, 10),
                (30, 8),
                (31, 4),
                (32, 2),
                (33, 1),
            ],
            doy as u32,
        );
        put(
            &mut symbols,
            &[
                (45, 80),
                (46, 40),
                (47, 20),
                (48, 10),
                (50, 8),
                (51, 4),
                (52, 2),
                (53, 1),
            ],
            year as u32,
        );
        let mut tenths = dut1_tenths.unsigned_abs();
        if dut1_tenths < 0 {
            symbols[37] = 1;
        } else if dut1_tenths > 0 {
            symbols[36] = 1;
            symbols[38] = 1;
        }
        for (i, &w) in [8u8, 4, 2, 1].iter().enumerate() {
            if tenths >= w {
                symbols[40 + i] = 1;
                tenths -= w;
            }
        }
        if year % 4 == 0 {
            symbols[55] = 1;
        }
        symbols
    }

    fn synthesise(symbols: &[u8; 60], start_s: f64, fs: f64, out: &mut Vec<f32>) {
        let total = out.len();
        for (sec, &sym) in symbols.iter().enumerate() {
            let low_len = match sym {
                0 => 0.2,
                1 => 0.5,
                _ => 0.8,
            };
            let start = ((start_s + sec as f64) * fs).round() as usize;
            let low_samples = (low_len * fs).round() as usize;
            for i in 0..fs as usize {
                let idx = start + i;
                if idx >= total {
                    break;
                }
                let amp = if i < low_samples { 0.15f64 } else { 1.0f64 };
                let phase = 2.0 * std::f64::consts::PI * 1000.0 * idx as f64 / fs;
                out[idx] = (phase.sin() * amp * 0.5) as f32;
            }
        }
    }

    #[test]
    fn dut1_bits_weights_and_range() {
        // 2026-12-17 (DOY 351), 20:35 UTC with DUT1 = +0.5 s:
        // positive sets sign bits 36 and 38; 0.5 = 0.4 (bit 41) + 0.1 (bit 43).
        let symbols = build_symbols(26, 351, 20, 35, 5);
        assert_eq!((symbols[36], symbols[37], symbols[38]), (1, 0, 1));
        assert_eq!(
            (symbols[40], symbols[41], symbols[42], symbols[43]),
            (0, 1, 0, 1)
        );
        assert_eq!(decode_frame(0.0, &symbols).unwrap().dut1_tenths, 5);

        // Negative DUT1 sets only bit 37 for the sign.
        let symbols = build_symbols(26, 351, 20, 35, -8);
        assert_eq!((symbols[36], symbols[37], symbols[38]), (0, 1, 0));
        assert_eq!(
            (symbols[40], symbols[41], symbols[42], symbols[43]),
            (1, 0, 0, 0)
        );
        assert_eq!(decode_frame(0.0, &symbols).unwrap().dut1_tenths, -8);

        // Every valid tenths value round-trips.
        for tenths in [-9i8, -7, -4, -1, 0, 1, 3, 6, 9] {
            let symbols = build_symbols(26, 351, 20, 35, tenths);
            assert_eq!(
                decode_frame(0.0, &symbols).unwrap().dut1_tenths,
                tenths,
                "tenths {tenths}"
            );
        }

        // All four magnitude bits encode 1.5 s, outside the 0-0.9 s range.
        let mut symbols = build_symbols(26, 351, 20, 35, 0);
        for pos in 40..=43 {
            symbols[pos] = 1;
        }
        assert!(decode_frame(0.0, &symbols).is_none());
    }

    #[test]
    fn rejects_invalid_bcd_digits_with_valid_ranges() {
        let mut symbols = build_symbols(26, 351, 20, 35, 0);
        // Minute tens 10 + units 10 (weights 8+2) gives numeric 20 (in
        // range), but the units nibble is not a decimal digit.
        for p in 1..=3 {
            symbols[p] = 0;
        }
        for p in 5..=8 {
            symbols[p] = 0;
        }
        symbols[3] = 1; // tens 10
        symbols[5] = 1; // units 8
        symbols[7] = 1; // units 2
        assert!(decode_frame(0.0, &symbols).is_none());
    }

    #[test]
    fn decodes_synthetic_wwvb_frames() {
        let fs = 8_000.0;
        let total_s = 125.0;
        let mut audio = vec![0.0f32; (total_s * fs) as usize];
        for (i, slot) in audio.iter_mut().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / fs;
            *slot = (phase.sin() * 0.5) as f32;
        }
        // 2026-12-17 = day-of-year 351, 20:35 UTC, DUT1 = -0.3 s.
        let frame = build_symbols(26, 351, 20, 35, -3);
        synthesise(&frame, 1.0, fs, &mut audio);
        synthesise(&frame, 61.0, fs, &mut audio);
        let mut decoder = WwvbDecoder::new(fs);
        let mut frames = Vec::new();
        for block in audio.chunks(2048) {
            frames.extend(decoder.push(block));
        }
        assert!(!frames.is_empty(), "no WWVB frame decoded");
        let f = frames.last().unwrap();
        assert_eq!((f.year, f.month, f.day), (2026, 12, 17));
        assert_eq!((f.hour, f.minute), (20, 35));
        assert_eq!(f.dut1_tenths, -3);
        assert_eq!(f.weekday_name(), "Thu");
        assert!(f.text().contains("2026-12-17 Thu 20:35 UTC DUT1 -0.3"));
    }
}
