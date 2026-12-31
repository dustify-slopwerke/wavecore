//! WWV / WWVH HF time-code decoder.
//!
//! Operates on the amplitude envelope of the received AM signal (for example
//! the magnitude of the channel IQ samples after decimation to 4 kHz).  The
//! stations broadcast a 100 Hz subcarrier that starts 30 ms into every second
//! at high level (-15 dBc) and drops by 15 dB at 200 ms (binary 0), 500 ms
//! (binary 1) or 800 ms (position marker).  Second 0 carries no time code but
//! a 0.8 s minute marker tone (1000 Hz WWV, 1200 Hz WWVH, 1500 Hz on the
//! hour), which also identifies the station.  The 60-second frame carries
//! BCD year/day-of-year/hour/minute, DST bits, leap-second warning and DUT1,
//! with markers at seconds 9, 19, 29, 39, 49 and 59.

use std::collections::VecDeque;
use std::f64::consts::PI;

#[derive(Clone, Debug, PartialEq)]
pub struct WwvTime {
    /// Start of the minute marker (second 0), in seconds from the beginning
    /// of the input stream passed to the decoder.
    pub time_s: f64,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    pub day_of_year: u16,
    pub hour: u8,
    pub minute: u8,
    /// Daylight-saving status at 00:00 UTC today (second 2).
    pub dst1: bool,
    /// Leap-second warning for the end of the month (second 3).
    pub leap_second_warning: bool,
    /// Daylight-saving status at 24:00 UTC today (second 55).
    pub dst2: bool,
    /// DUT1 in tenths of a second (signed, -7..=+7).
    pub dut1_tenths: i8,
    /// Decoded minute-marker tone frequency, when detected.
    pub minute_tone_hz: Option<u16>,
    /// Symbols by UTC second: 0/1 data, 2 marker (second 0 is also a marker).
    pub symbols: [u8; 60],
}

impl WwvTime {
    pub fn station_name(&self) -> &'static str {
        match self.minute_tone_hz {
            Some(1000) => "WWV",
            Some(1200) => "WWVH",
            Some(1500) => "WWV/WWVH (hourly)",
            _ => "unknown",
        }
    }

    pub fn weekday_name(&self) -> &'static str {
        const T: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
        let mut y = self.year as i32;
        let m = self.month as i32;
        let d = self.day as i32;
        if m < 3 {
            y -= 1;
        }
        let w = (y + y / 4 - y / 100 + y / 400 + T[(m - 1) as usize] + d).rem_euclid(7);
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
            "{} {:04}-{:02}-{:02} {} {:02}:{:02} UTC DUT1 {}{}.{} DST {}/{}",
            self.station_name(),
            self.year,
            self.month,
            self.day,
            self.weekday_name(),
            self.hour,
            self.minute,
            sign,
            mag / 10,
            mag % 10,
            self.dst1 as u8,
            self.dst2 as u8
        )
    }
}

#[derive(Clone, Copy)]
struct Pulse {
    second_start: f64,
    symbol: u8,
}

pub struct WwvDecoder {
    sample_rate: f64,
    block_len: usize,
    block: Vec<f32>,
    block_start_index: u64,
    sample_index: u64,
    history: VecDeque<f32>,
    history_start_index: u64,
    amps: VecDeque<f32>,
    high: bool,
    pending_state: Option<(bool, f64)>,
    rise_s: Option<f64>,
    last_pulse_start: Option<f64>,
    candidate: Vec<Pulse>,
    candidate_tone_hz: Option<u16>,
    last_decoded_start: Option<f64>,
}

impl WwvDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let sample_rate = sample_rate.max(2_000.0);
        let block_len = ((sample_rate * 0.01).round() as usize).max(1);
        Self {
            sample_rate,
            block_len,
            block: Vec::with_capacity(block_len),
            block_start_index: 0,
            sample_index: 0,
            history: VecDeque::new(),
            history_start_index: 0,
            amps: VecDeque::new(),
            high: false,
            pending_state: None,
            rise_s: None,
            last_pulse_start: None,
            candidate: Vec::new(),
            candidate_tone_hz: None,
            last_decoded_start: None,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<WwvTime> {
        let mut out = Vec::new();
        let history_cap = (self.sample_rate * 2.2) as usize + 16;
        for &sample in samples {
            let idx = self.sample_index;
            self.sample_index += 1;
            self.history.push_back(sample);
            if self.history.len() > history_cap {
                self.history.pop_front();
                self.history_start_index += 1;
            }
            if self.block.is_empty() {
                self.block_start_index = idx;
            }
            self.block.push(sample);
            if self.block.len() >= self.block_len {
                self.process_block(&mut out);
                self.block.clear();
            }
        }
        out
    }

    fn process_block(&mut self, out: &mut Vec<WwvTime>) {
        let n = self.block.len();
        let mean = self.block.iter().sum::<f32>() / n as f32;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &x) in self.block.iter().enumerate() {
            let t = (self.block_start_index + i as u64) as f64 / self.sample_rate;
            let phase = 2.0 * PI * 100.0 * t;
            let d = (x - mean) as f64;
            re += d * phase.cos();
            im += d * phase.sin();
        }
        let amp = (2.0 * (re * re + im * im).sqrt() / n as f64) as f32;
        self.amps.push_back(amp);
        while self.amps.len() > 300 {
            self.amps.pop_front();
        }
        if self.amps.len() < 5 {
            return;
        }
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &a in &self.amps {
            mn = mn.min(a);
            mx = mx.max(a);
        }
        if mx - mn < 1e-5 {
            return;
        }
        let threshold = mn + (mx - mn) * 0.42;
        let raw_high = amp > threshold;
        let block_start_s = self.block_start_index as f64 / self.sample_rate;

        if raw_high != self.high {
            match self.pending_state {
                Some((state, first_s)) if state == raw_high => {
                    self.pending_state = None;
                    self.high = raw_high;
                    if raw_high {
                        self.rise_s = Some(first_s);
                    } else if let Some(rise) = self.rise_s.take() {
                        let fall = first_s;
                        self.on_fall(rise, fall, out);
                    }
                }
                _ => self.pending_state = Some((raw_high, block_start_s)),
            }
        } else {
            self.pending_state = None;
        }
    }

    fn on_fall(&mut self, rise_s: f64, fall_s: f64, out: &mut Vec<WwvTime>) {
        let duration = fall_s - rise_s;
        let symbol = if (0.08..0.32).contains(&duration) {
            0u8
        } else if (0.32..0.62).contains(&duration) {
            1u8
        } else if (0.62..0.95).contains(&duration) {
            2u8
        } else {
            return;
        };
        let second_start = rise_s - 0.03;
        let pulse = Pulse {
            second_start,
            symbol,
        };

        if let Some(prev) = self.last_pulse_start {
            let delta = second_start - prev;
            if (1.6..2.4).contains(&delta) {
                // Missing second 0 between the previous marker and this pulse:
                // this pulse is second 1 of a new frame.
                self.candidate.clear();
                self.candidate.push(pulse);
                self.candidate_tone_hz = self.classify_minute_tone(second_start);
            } else if (0.7..1.3).contains(&delta) {
                if !self.candidate.is_empty() {
                    self.candidate.push(pulse);
                    if self.candidate.len() == 59 {
                        let candidate = std::mem::take(&mut self.candidate);
                        let tone = self.candidate_tone_hz.take();
                        self.finish_frame(&candidate, tone, out);
                    }
                }
            } else {
                self.candidate.clear();
                self.candidate_tone_hz = None;
            }
        }
        self.last_pulse_start = Some(second_start);
    }

    fn finish_frame(&mut self, candidate: &[Pulse], tone_hz: Option<u16>, out: &mut Vec<WwvTime>) {
        if candidate.len() != 59 {
            return;
        }
        let mut symbols = [0u8; 60];
        symbols[0] = 2;
        for (i, pulse) in candidate.iter().enumerate() {
            symbols[i + 1] = pulse.symbol;
        }
        let time_s = candidate[0].second_start - 1.0;
        if let Some(last) = self.last_decoded_start {
            if (time_s - last).abs() < 30.0 {
                return;
            }
        }
        if let Some(frame) = decode_frame(time_s, &symbols, tone_hz) {
            out.push(frame);
            self.last_decoded_start = Some(time_s);
        }
    }

    fn classify_minute_tone(&self, second1_start: f64) -> Option<u16> {
        let second0_start = second1_start - 1.0;
        let start_s = second0_start + 0.1;
        let end_s = second0_start + 0.7;
        let first = (start_s * self.sample_rate).ceil().max(0.0) as u64;
        let last = (end_s * self.sample_rate).floor().max(0.0) as u64;
        let first = first.max(self.history_start_index);
        let hist_end = self.history_start_index + self.history.len() as u64;
        let last = last.min(hist_end.saturating_sub(1));
        if last <= first + 16 {
            return None;
        }
        let count = (last - first + 1) as usize;
        let mut mean = 0.0f64;
        for idx in first..=last {
            mean += self.history[(idx - self.history_start_index) as usize] as f64;
        }
        mean /= count as f64;
        let mut mean_abs = 0.0f64;
        for idx in first..=last {
            mean_abs +=
                (self.history[(idx - self.history_start_index) as usize] as f64 - mean).abs();
        }
        mean_abs /= count as f64;
        if mean_abs < 1e-9 {
            return None;
        }
        let mut best = (0.0f64, 0u16);
        for freq in [1000.0f64, 1200.0, 1500.0] {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for idx in first..=last {
                let t = idx as f64 / self.sample_rate;
                let phase = 2.0 * PI * freq * t;
                let d = self.history[(idx - self.history_start_index) as usize] as f64 - mean;
                re += d * phase.cos();
                im += d * phase.sin();
            }
            let amp = 2.0 * (re * re + im * im).sqrt() / count as f64;
            if amp > best.0 {
                best = (amp, freq as u16);
            }
        }
        if best.0 < mean_abs * 0.02 {
            None
        } else {
            Some(best.1)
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

fn bcd_value(symbols: &[u8; 60], units: &[(usize, u32)], tens: &[(usize, u32)]) -> Option<u32> {
    let units = field_value(symbols, units);
    let tens = field_value(symbols, tens);
    if units > 9 || tens > 90 || tens % 10 != 0 {
        return None;
    }
    Some(tens + units)
}

fn is_leap_year(year: u32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn decode_frame(time_s: f64, symbols: &[u8; 60], minute_tone_hz: Option<u16>) -> Option<WwvTime> {
    let markers = [0usize, 9, 19, 29, 39, 49, 59];
    if markers.iter().any(|&p| symbols[p] != 2) {
        return None;
    }
    if symbols
        .iter()
        .enumerate()
        .any(|(i, &s)| !markers.contains(&i) && s == 2)
    {
        return None;
    }
    let year2 = bcd_value(
        symbols,
        &[(4, 1), (5, 2), (6, 4), (7, 8)],
        &[(51, 10), (52, 20), (53, 40), (54, 80)],
    )?;
    if year2 > 99 {
        return None;
    }
    let year = 2000 + year2;
    let minute = bcd_value(
        symbols,
        &[(10, 1), (11, 2), (12, 4), (13, 8)],
        &[(15, 10), (16, 20), (17, 40)],
    )?;
    let hour = bcd_value(
        symbols,
        &[(20, 1), (21, 2), (22, 4), (23, 8)],
        &[(25, 10), (26, 20)],
    )?;
    let doy_tens_units = bcd_value(
        symbols,
        &[(30, 1), (31, 2), (32, 4), (33, 8)],
        &[(35, 10), (36, 20), (37, 40), (38, 80)],
    )?;
    let doy = doy_tens_units
        + if symbols[40] == 1 { 100 } else { 0 }
        + if symbols[41] == 1 { 200 } else { 0 };
    if minute > 59 || hour > 23 {
        return None;
    }
    let max_doy = if is_leap_year(year) { 366 } else { 365 };
    if doy == 0 || doy > max_doy {
        return None;
    }
    let (month, day) = month_day_from_doy(year, doy)?;
    let sign = symbols[50] == 1;
    let mag = field_value(symbols, &[(56, 1), (57, 2), (58, 4)]) as i8;
    let dut1_tenths = if mag == 0 {
        0
    } else if sign {
        mag
    } else {
        -mag
    };
    Some(WwvTime {
        time_s,
        year,
        month,
        day,
        day_of_year: doy as u16,
        hour: hour as u8,
        minute: minute as u8,
        dst1: symbols[2] == 1,
        leap_second_warning: symbols[3] == 1,
        dst2: symbols[55] == 1,
        dut1_tenths,
        minute_tone_hz,
        symbols: *symbols,
    })
}

fn month_day_from_doy(year: u32, doy: u32) -> Option<(u8, u8)> {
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
            return Some((month, remaining as u8));
        }
        remaining -= dim;
        month += 1;
        if month > 12 {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_symbols(
        year2: u32,
        doy: u32,
        hour: u32,
        minute: u32,
        dut1_tenths: i8,
        dst1: bool,
        dst2: bool,
        lsw: bool,
    ) -> [u8; 60] {
        let mut symbols = [0u8; 60];
        for &p in &[0usize, 9, 19, 29, 39, 49, 59] {
            symbols[p] = 2;
        }
        symbols[2] = dst1 as u8;
        symbols[3] = lsw as u8;
        symbols[55] = dst2 as u8;
        let put = |symbols: &mut [u8; 60], positions: &[(usize, u32)], mut value: u32| {
            for &(pos, w) in positions.iter().rev() {
                if value >= w {
                    symbols[pos] = 1;
                    value -= w;
                }
            }
        };
        // Year units and tens.
        put(&mut symbols, &[(4, 1), (5, 2), (6, 4), (7, 8)], year2 % 10);
        put(
            &mut symbols,
            &[(51, 10), (52, 20), (53, 40), (54, 80)],
            (year2 / 10) * 10,
        );
        put(
            &mut symbols,
            &[(10, 1), (11, 2), (12, 4), (13, 8)],
            minute % 10,
        );
        put(
            &mut symbols,
            &[(15, 10), (16, 20), (17, 40)],
            (minute / 10) * 10,
        );
        put(
            &mut symbols,
            &[(20, 1), (21, 2), (22, 4), (23, 8)],
            hour % 10,
        );
        put(&mut symbols, &[(25, 10), (26, 20)], (hour / 10) * 10);
        put(
            &mut symbols,
            &[(30, 1), (31, 2), (32, 4), (33, 8)],
            doy % 10,
        );
        put(
            &mut symbols,
            &[(35, 10), (36, 20), (37, 40), (38, 80)],
            ((doy / 10) % 10) * 10,
        );
        put(&mut symbols, &[(40, 100), (41, 200)], (doy / 100) * 100);
        symbols[50] = (dut1_tenths >= 0) as u8;
        let mag = dut1_tenths.unsigned_abs() as u32;
        put(&mut symbols, &[(56, 1), (57, 2), (58, 4)], mag);
        symbols
    }

    /// Render the amplitude envelope of a WWV signal whose minute marker
    /// (second 0) starts at `marker_start_s`.  A previous second-59 marker is
    /// also emitted one second before the minute marker so the decoder can
    /// lock on the missing second 0.
    fn synth_frame(
        symbols: &[u8; 60],
        marker_start_s: f64,
        sample_rate: f64,
        end_s: f64,
        minute_tone_hz: f64,
    ) -> Vec<f32> {
        let total = (end_s * sample_rate) as usize;
        let mut out = Vec::with_capacity(total);
        let low = 0.03f32;
        let high = 0.18f32;
        for i in 0..total {
            let t = i as f64 / sample_rate;
            let mut amp = low;
            let mut tone = 0.0f64;
            // Previous minute's second 59 marker (symbol 2) at t=0.
            if t < marker_start_s {
                let rel = t;
                if (0.03..0.8).contains(&rel) {
                    amp = high;
                }
            } else if t < marker_start_s + 1.0 {
                // Second 0: no 100 Hz subcarrier, 0.8 s minute tone.
                let rel = t - marker_start_s;
                amp = 0.0;
                if (0.0..0.8).contains(&rel) {
                    tone = 0.5 * (2.0 * PI * minute_tone_hz * rel).sin();
                }
            } else {
                let rel_total = t - (marker_start_s + 1.0);
                let second = (rel_total.floor() as usize) + 1;
                let rel = rel_total - rel_total.floor();
                if second <= 59 {
                    let drop = match symbols[second] {
                        0 => 0.2,
                        1 => 0.5,
                        _ => 0.8,
                    };
                    if rel >= 0.03 && rel < drop {
                        amp = high;
                    }
                }
            }
            let value = 1.0 + amp as f64 * (2.0 * PI * 100.0 * t).sin() + tone;
            out.push(value as f32);
        }
        out
    }

    #[test]
    fn rejects_invalid_bcd_minute_nibble() {
        let mut symbols = encode_symbols(26, 352, 9, 30, 0, false, false, false);
        // Minute tens 10 + units 10 (weights 2+8) gives numeric 20 but an
        // illegal units BCD nibble.
        for p in 10..=13 {
            symbols[p] = 0;
        }
        for p in 15..=17 {
            symbols[p] = 0;
        }
        symbols[15] = 1; // tens 10
        symbols[11] = 1; // unit 2
        symbols[13] = 1; // unit 8
        symbols[28] = symbols[21..=27].iter().sum::<u8>() % 2;
        assert!(decode_frame(0.0, &symbols, Some(1000)).is_none());
    }

    #[test]
    fn decodes_wwv_frame_and_station() {
        let symbols = encode_symbols(26, 352, 9, 30, 1, true, false, false);
        let marker_start = 1.0;
        let samples = synth_frame(&symbols, marker_start, 4000.0, 62.0, 1000.0);
        let mut dec = WwvDecoder::new(4000.0);
        let mut frames = Vec::new();
        for chunk in samples.chunks(377) {
            frames.extend(dec.push(chunk));
        }
        assert_eq!(frames.len(), 1, "frames {frames:?}");
        let f = &frames[0];
        assert!((f.time_s - marker_start).abs() < 0.05, "time {}", f.time_s);
        assert_eq!(f.year, 2026);
        assert_eq!(f.month, 12);
        assert_eq!(f.day, 18);
        assert_eq!(f.day_of_year, 352);
        assert_eq!(f.hour, 9);
        assert_eq!(f.minute, 30);
        assert!(f.dst1);
        assert!(!f.dst2);
        assert!(!f.leap_second_warning);
        assert_eq!(f.dut1_tenths, 1);
        assert_eq!(f.minute_tone_hz, Some(1000));
        assert_eq!(f.station_name(), "WWV");
        assert_eq!(f.weekday_name(), "Fri");
        assert!(f.text().starts_with("WWV 2026-12-18 Fri 09:30 UTC"));
        assert_eq!(f.symbols[0], 2);
        assert_eq!(f.symbols[9], 2);
    }

    #[test]
    fn decodes_wwvh_and_negative_dut1() {
        let symbols = encode_symbols(26, 1, 0, 0, -3, false, false, true);
        let samples = synth_frame(&symbols, 1.0, 4000.0, 62.0, 1200.0);
        let mut dec = WwvDecoder::new(4000.0);
        let frames = dec.push(&samples);
        assert_eq!(frames.len(), 1, "frames {frames:?}");
        let f = &frames[0];
        assert_eq!(f.year, 2026);
        assert_eq!((f.month, f.day), (1, 1));
        assert_eq!(f.hour, 0);
        assert_eq!(f.minute, 0);
        assert_eq!(f.dut1_tenths, -3);
        assert!(f.leap_second_warning);
        assert_eq!(f.minute_tone_hz, Some(1200));
        assert_eq!(f.station_name(), "WWVH");
    }

    #[test]
    fn rejects_bad_markers_and_ranges() {
        let mut symbols = encode_symbols(26, 352, 9, 30, 0, false, false, false);
        assert!(decode_frame(0.0, &symbols, Some(1000)).is_some());
        symbols[19] = 1;
        assert!(decode_frame(0.0, &symbols, Some(1000)).is_none());
        let mut invalid = encode_symbols(26, 367, 9, 30, 0, false, false, false);
        assert!(decode_frame(0.0, &invalid, None).is_none());
        invalid = encode_symbols(26, 352, 24, 30, 0, false, false, false);
        assert!(decode_frame(0.0, &invalid, None).is_none());
    }
}
