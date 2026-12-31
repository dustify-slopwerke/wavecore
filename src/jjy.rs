//! JJY (Japan, 40/60 kHz) amplitude-modulated time-signal decoder.
//!
//! Works on an audio-level envelope of the carrier.  Each second starts at
//! full power and ends with a reduced-power (10 %) interval: 0.2 s = binary
//! 0, 0.5 s = binary 1, 0.8 s = position marker.  Markers occur at seconds
//! 0, 9, 19, 29, 39, 49 and 59.  The decoder synchronises on the unique
//! 9-second spacing between markers 0 and 9, verifies all markers, and
//! decodes the BCD minute/hour/day-of-year/year fields, day-of-week,
//! even-parity bits PA1/PA2, leap-second and summer-time flag bits.

use crate::afsk::Biquad;

#[derive(Clone, Debug, PartialEq)]
pub struct JjyTime {
    pub time_s: f64,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    /// 0 = Sunday .. 6 = Saturday.
    pub weekday: u8,
    pub hour: u8,
    pub minute: u8,
    pub day_of_year: u16,
    pub leap_second_flag1: bool,
    pub leap_second_flag2: bool,
    pub summer_time_flag1: bool,
    pub summer_time_flag2: bool,
    pub symbols: [u8; 60],
}

impl JjyTime {
    pub fn weekday_name(&self) -> &'static str {
        match self.weekday {
            0 => "Sun",
            1 => "Mon",
            2 => "Tue",
            3 => "Wed",
            4 => "Thu",
            5 => "Fri",
            6 => "Sat",
            _ => "?",
        }
    }

    pub fn text(&self) -> String {
        format!(
            "{:04}-{:02}-{:02} {} {:02}:{:02} JST",
            self.year,
            self.month,
            self.day,
            self.weekday_name(),
            self.hour,
            self.minute
        )
    }
}

pub struct JjyDecoder {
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

impl JjyDecoder {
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

    pub fn push(&mut self, samples: &[f32]) -> Vec<JjyTime> {
        let mut out = Vec::new();
        let rate = self.sample_rate;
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
            let is_low = env < threshold;
            if !self.low && is_low {
                self.low = true;
                self.low_start = n;
            } else if self.low && !is_low {
                self.low = false;
                let dur = (n - self.low_start) as f64 / rate;
                let symbol = if (0.12..0.35).contains(&dur) {
                    0u8
                } else if (0.35..0.65).contains(&dur) {
                    1u8
                } else if (0.65..0.95).contains(&dur) {
                    2u8
                } else {
                    continue;
                };
                // The rising edge ends the second; pulse start is 1 s earlier.
                let second_start = (n as f64 / rate) - 1.0;
                self.handle_pulse(second_start, symbol, &mut out);
            }
        }
        out
    }

    fn handle_pulse(&mut self, second_start: f64, symbol: u8, out: &mut Vec<JjyTime>) {
        self.recent.push_back((second_start, symbol));
        while self.recent.len() > 80 {
            self.recent.pop_front();
        }
        if self.recent.len() < 60 {
            return;
        }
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
            if markers.iter().any(|&p| self.recent[start_idx + p].1 != 2) {
                continue;
            }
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

fn field(symbols: &[u8; 60], positions: &[(usize, u32)]) -> u32 {
    let mut value = 0u32;
    for &(pos, weight) in positions {
        if symbols[pos] == 1 {
            value += weight;
        }
    }
    value
}

fn bcd_field(
    symbols: &[u8; 60],
    unit_pos: &[(usize, u8)],
    tens_pos: &[(usize, u8)],
) -> Option<u32> {
    let mut units = 0u8;
    for &(pos, w) in unit_pos {
        if symbols[pos] == 1 {
            units += w;
        }
    }
    let mut tens = 0u8;
    for &(pos, w) in tens_pos {
        if symbols[pos] == 1 {
            tens += w;
        }
    }
    if units > 9 || tens > 90 || tens % 10 != 0 {
        return None;
    }
    Some(tens as u32 + units as u32)
}

fn is_leap_year(year: u32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn decode_frame(time_s: f64, symbols: &[u8; 60]) -> Option<JjyTime> {
    let markers = [0usize, 9, 19, 29, 39, 49, 59];
    if markers.iter().any(|&p| symbols[p] != 2) {
        return None;
    }
    // Markers are only legal in the seven marker positions; a data bit
    // misclassified as a marker must not silently act as a zero bit.
    if symbols
        .iter()
        .enumerate()
        .any(|(i, &s)| !markers.contains(&i) && s == 2)
    {
        return None;
    }
    let minute = bcd_field(
        symbols,
        &[(8, 1), (7, 2), (6, 4), (5, 8)],
        &[(3, 10), (2, 20), (1, 40)],
    )?;
    let hour = bcd_field(
        symbols,
        &[(18, 1), (17, 2), (16, 4), (15, 8)],
        &[(13, 10), (12, 20)],
    )?;
    let doy = bcd_field(
        symbols,
        &[(33, 1), (32, 2), (31, 4), (30, 8)],
        &[(28, 10), (27, 20), (26, 40), (25, 80)],
    )?;
    // add hundreds bits
    let mut doy = doy;
    if symbols[23] == 1 {
        doy += 100;
    }
    if symbols[22] == 1 {
        doy += 200;
    }
    let year2 = bcd_field(
        symbols,
        &[(48, 1), (47, 2), (46, 4), (45, 8)],
        &[(44, 10), (43, 20), (42, 40), (41, 80)],
    )?;
    let weekday = field(symbols, &[(52, 1), (51, 2), (50, 4)]) as u8;
    // PA1 at :36 even parity of hours :12-:18.
    let hour_ones: u32 = symbols[12..=18].iter().map(|&b| b as u32).sum();
    let minute_ones: u32 = symbols[1..=8].iter().map(|&b| b as u32).sum();
    if (hour_ones + symbols[36] as u32) % 2 != 0 || (minute_ones + symbols[37] as u32) % 2 != 0 {
        return None;
    }
    if minute > 59 || hour > 23 || year2 > 99 || weekday > 6 {
        return None;
    }
    let year = 2000 + year2;
    let max_doy = if is_leap_year(year) { 366 } else { 365 };
    if doy == 0 || doy > max_doy {
        return None;
    }
    let mut remaining = doy;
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
    Some(JjyTime {
        time_s,
        year,
        month,
        day: remaining as u8,
        weekday,
        hour: hour as u8,
        minute: minute as u8,
        day_of_year: doy as u16,
        leap_second_flag1: symbols[53] == 1,
        leap_second_flag2: symbols[54] == 1,
        summer_time_flag1: symbols[38] == 1,
        summer_time_flag2: symbols[40] == 1,
        symbols: *symbols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_symbols(year: u8, doy: u16, weekday: u8, hour: u8, minute: u8) -> [u8; 60] {
        let mut symbols = [0u8; 60];
        for &p in &[0usize, 9, 19, 29, 39, 49, 59] {
            symbols[p] = 2;
        }
        let put = |symbols: &mut [u8; 60], pos: usize, value: u32| {
            if value > 0 {
                symbols[pos] = 1;
            }
        };
        let set_minute = |symbols: &mut [u8; 60], minute: u8| {
            let t = minute / 10;
            let u = minute % 10;
            put(symbols, 1, if t & 4 != 0 { 1 } else { 0 });
            put(symbols, 2, if t & 2 != 0 { 1 } else { 0 });
            put(symbols, 3, if t & 1 != 0 { 1 } else { 0 });
            put(symbols, 5, if u & 8 != 0 { 1 } else { 0 });
            put(symbols, 6, if u & 4 != 0 { 1 } else { 0 });
            put(symbols, 7, if u & 2 != 0 { 1 } else { 0 });
            put(symbols, 8, if u & 1 != 0 { 1 } else { 0 });
        };
        let set_hour = |symbols: &mut [u8; 60], hour: u8| {
            let t = hour / 10;
            let u = hour % 10;
            put(symbols, 12, if t & 2 != 0 { 1 } else { 0 });
            put(symbols, 13, if t & 1 != 0 { 1 } else { 0 });
            put(symbols, 15, if u & 8 != 0 { 1 } else { 0 });
            put(symbols, 16, if u & 4 != 0 { 1 } else { 0 });
            put(symbols, 17, if u & 2 != 0 { 1 } else { 0 });
            put(symbols, 18, if u & 1 != 0 { 1 } else { 0 });
        };
        let set_doy = |symbols: &mut [u8; 60], doy: u16| {
            if doy >= 200 {
                symbols[22] = 1;
            }
            if doy % 200 >= 100 {
                symbols[23] = 1;
            }
            let rest = (doy % 100) as u8;
            let t = rest / 10;
            let u = rest % 10;
            put(symbols, 25, if t & 8 != 0 { 1 } else { 0 });
            put(symbols, 26, if t & 4 != 0 { 1 } else { 0 });
            put(symbols, 27, if t & 2 != 0 { 1 } else { 0 });
            put(symbols, 28, if t & 1 != 0 { 1 } else { 0 });
            put(symbols, 30, if u & 8 != 0 { 1 } else { 0 });
            put(symbols, 31, if u & 4 != 0 { 1 } else { 0 });
            put(symbols, 32, if u & 2 != 0 { 1 } else { 0 });
            put(symbols, 33, if u & 1 != 0 { 1 } else { 0 });
        };
        let set_year = |symbols: &mut [u8; 60], year: u8| {
            let t = year / 10;
            let u = year % 10;
            put(symbols, 41, if t & 8 != 0 { 1 } else { 0 });
            put(symbols, 42, if t & 4 != 0 { 1 } else { 0 });
            put(symbols, 43, if t & 2 != 0 { 1 } else { 0 });
            put(symbols, 44, if t & 1 != 0 { 1 } else { 0 });
            put(symbols, 45, if u & 8 != 0 { 1 } else { 0 });
            put(symbols, 46, if u & 4 != 0 { 1 } else { 0 });
            put(symbols, 47, if u & 2 != 0 { 1 } else { 0 });
            put(symbols, 48, if u & 1 != 0 { 1 } else { 0 });
        };
        set_minute(&mut symbols, minute);
        set_hour(&mut symbols, hour);
        set_doy(&mut symbols, doy);
        set_year(&mut symbols, year);
        put(&mut symbols, 50, if weekday & 4 != 0 { 1 } else { 0 });
        put(&mut symbols, 51, if weekday & 2 != 0 { 1 } else { 0 });
        put(&mut symbols, 52, if weekday & 1 != 0 { 1 } else { 0 });
        let hour_ones: u32 = symbols[12..=18].iter().map(|&b| b as u32).sum();
        let minute_ones: u32 = symbols[1..=8].iter().map(|&b| b as u32).sum();
        if hour_ones % 2 != 0 {
            symbols[36] = 1;
        }
        if minute_ones % 2 != 0 {
            symbols[37] = 1;
        }
        symbols
    }

    fn synthesise(symbols: &[u8; 60], start_s: f64, fs: f64, out: &mut Vec<f32>) {
        let total = out.len();
        for (sec, &sym) in symbols.iter().enumerate() {
            let full_len = match sym {
                0 => 0.8,
                1 => 0.5,
                _ => 0.2,
            };
            let sec_start = ((start_s + sec as f64) * fs).round() as usize;
            let full_samples = (full_len * fs).round() as usize;
            for i in 0..fs as usize {
                let idx = sec_start + i;
                if idx >= total {
                    break;
                }
                let amp = if i < full_samples { 1.0f64 } else { 0.15f64 };
                let phase = 2.0 * std::f64::consts::PI * 1000.0 * idx as f64 / fs;
                out[idx] = (phase.sin() * amp * 0.5) as f32;
            }
        }
    }

    #[test]
    fn decodes_synthetic_jjy_frames() {
        let fs = 8_000.0;
        let total_s = 125.0;
        let mut audio = vec![0.0f32; (total_s * fs) as usize];
        for (i, slot) in audio.iter_mut().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / fs;
            *slot = (phase.sin() * 0.5) as f32;
        }
        // 2026-12-17 is day-of-year 351, Thursday (4), 20:36.
        let symbols = build_symbols(26, 351, 4, 20, 36);
        synthesise(&symbols, 1.0, fs, &mut audio);
        synthesise(&symbols, 61.0, fs, &mut audio);
        let mut decoder = JjyDecoder::new(fs);
        let mut frames = Vec::new();
        for block in audio.chunks(2048) {
            frames.extend(decoder.push(block));
        }
        assert!(!frames.is_empty(), "no JJY frame decoded");
        let f = frames.last().unwrap();
        assert_eq!((f.year, f.month, f.day), (2026, 12, 17));
        assert_eq!((f.hour, f.minute), (20, 36));
        assert_eq!(f.weekday_name(), "Thu");
        assert!(f.text().contains("2026-12-17 Thu 20:36 JST"));
    }

    #[test]
    fn rejects_marker_inside_a_data_position() {
        let mut symbols = build_symbols(26, 351, 4, 20, 36);
        assert!(decode_frame(0.0, &symbols).is_some());
        // Position 14 is an unused/data minute bit; a 0.8 s marker pulse
        // there must reject the frame rather than act as a zero bit.
        symbols[14] = 2;
        assert!(decode_frame(0.0, &symbols).is_none());
    }
}
