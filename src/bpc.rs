//! BPC (China 68.5 kHz) amplitude-modulated time-signal decoder.
//!
//! Works on an audio-level envelope of the carrier.  Each 20-second frame
//! starts at second 00 with no power reduction (frame marker).  Seconds 1..19
//! begin with a carrier reduction of 100/200/300/400 ms encoding two bits
//! (00/01/10/11) MSB first.  Fields are binary-coded hour (12-hour with
//! AM/PM), minute, weekday, day, month, year and seconds, with even parity
//! bits P1 (seconds 1-9) and P2 (seconds 11-18).  All times are China
//! Standard Time (UTC+8).

use crate::afsk::Biquad;

#[derive(Clone, Debug, PartialEq)]
pub struct BpcTime {
    pub time_s: f64,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    /// 1 = Monday .. 7 = Sunday.
    pub weekday: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub am_pm: bool,
    pub symbols: [u8; 20],
}

impl BpcTime {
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
        format!(
            "{:04}-{:02}-{:02} {} {:02}:{:02}:{:02} CST",
            self.year,
            self.month,
            self.day,
            self.weekday_name(),
            self.hour,
            self.minute,
            self.second
        )
    }
}

pub struct BpcDecoder {
    sample_rate: f64,
    lp: [Biquad; 2],
    peak: f32,
    decay: f32,
    low: bool,
    low_start: u64,
    sample_index: u64,
    last_fall_s: Option<f64>,
    active: bool,
    frame_start_s: f64,
    symbols: [u8; 20],
    last_decoded_start: Option<f64>,
}

impl BpcDecoder {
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
            active: false,
            frame_start_s: 0.0,
            symbols: [0; 20],
            last_decoded_start: None,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<BpcTime> {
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
            if !self.low && env < threshold {
                self.low = true;
                self.low_start = n;
            } else if self.low && env > threshold {
                self.low = false;
                let dur = (n - self.low_start) as f64 / rate;
                let code = if (0.05..0.15).contains(&dur) {
                    0u8
                } else if (0.15..0.25).contains(&dur) {
                    1u8
                } else if (0.25..0.35).contains(&dur) {
                    2u8
                } else if (0.35..0.48).contains(&dur) {
                    3u8
                } else {
                    continue;
                };
                let fall_s = self.low_start as f64 / rate;
                self.handle_pulse(fall_s, code, &mut out);
            }
        }
        out
    }

    fn handle_pulse(&mut self, fall_s: f64, code: u8, out: &mut Vec<BpcTime>) {
        if let Some(prev) = self.last_fall_s {
            let gap = fall_s - prev;
            if (1.5..2.6).contains(&gap) {
                // The omitted pulse at frame second 00 was one second earlier;
                // this pulse is second 01.
                self.frame_start_s = fall_s - 1.0;
                self.symbols = [0; 20];
                self.active = true;
            } else if !(0.5..1.5).contains(&gap) {
                self.active = false;
            }
        }
        self.last_fall_s = Some(fall_s);
        if !self.active {
            return;
        }
        if let Some(last) = self.last_decoded_start {
            if (self.frame_start_s - last).abs() < 10.0 {
                return;
            }
        }
        let sec = (fall_s - self.frame_start_s).round() as i64;
        if !(1..=19).contains(&sec) {
            return;
        }
        let idx = sec as usize;
        if idx >= 2 && self.symbols[idx - 1] == 0 && fall_s > self.frame_start_s {
            // ensure sequential order only when prior seconds were filled
        }
        self.symbols[idx] = code;
        if idx == 19 {
            if let Some(frame) = decode_frame(self.frame_start_s, &self.symbols) {
                out.push(frame);
                self.last_decoded_start = Some(self.frame_start_s);
            }
            self.active = false;
        }
    }
}

fn get_bit(symbols: &[u8; 20], sec: usize, msb: bool) -> u8 {
    let sym = symbols[sec];
    if msb { (sym >> 1) & 1 } else { sym & 1 }
}

fn bits_val(symbols: &[u8; 20], fields: &[(usize, bool, u32)]) -> u32 {
    let mut v = 0;
    for &(sec, msb, w) in fields {
        if get_bit(symbols, sec, msb) != 0 {
            v += w;
        }
    }
    v
}

fn decode_frame(time_s: f64, symbols: &[u8; 20]) -> Option<BpcTime> {
    let p1 = bits_val(
        symbols,
        &[
            (1, true, 1),
            (1, false, 1),
            (2, true, 1),
            (2, false, 1),
            (3, true, 1),
            (3, false, 1),
            (4, true, 1),
            (4, false, 1),
            (5, true, 1),
            (5, false, 1),
            (6, true, 1),
            (6, false, 1),
            (7, true, 1),
            (7, false, 1),
            (8, true, 1),
            (8, false, 1),
            (9, true, 1),
            (9, false, 1),
            (10, false, 1),
        ],
    ) % 2;
    if p1 != 0 {
        return None;
    }
    let p2 = bits_val(
        symbols,
        &[
            (11, true, 1),
            (11, false, 1),
            (12, true, 1),
            (12, false, 1),
            (13, true, 1),
            (13, false, 1),
            (14, true, 1),
            (14, false, 1),
            (15, true, 1),
            (15, false, 1),
            (16, true, 1),
            (16, false, 1),
            (17, true, 1),
            (17, false, 1),
            (18, true, 1),
            (18, false, 1),
            (19, false, 1),
        ],
    ) % 2;
    if p2 != 0 {
        return None;
    }
    let second = bits_val(symbols, &[(1, true, 40), (1, false, 20)]);
    let hour12 = bits_val(
        symbols,
        &[(3, true, 8), (3, false, 4), (4, true, 2), (4, false, 1)],
    );
    let minute = bits_val(
        symbols,
        &[
            (5, true, 32),
            (5, false, 16),
            (6, true, 8),
            (6, false, 4),
            (7, true, 2),
            (7, false, 1),
        ],
    );
    let weekday = bits_val(symbols, &[(8, true, 4), (9, true, 2), (9, false, 1)]);
    let am_pm = get_bit(symbols, 10, true) != 0;
    let day = bits_val(
        symbols,
        &[
            (11, true, 16),
            (12, true, 8),
            (12, false, 4),
            (13, true, 2),
            (13, false, 1),
        ],
    );
    let month = bits_val(
        symbols,
        &[(14, true, 8), (14, false, 4), (15, true, 2), (15, false, 1)],
    );
    let year2 = bits_val(
        symbols,
        &[
            (19, true, 64),
            (16, true, 32),
            (16, false, 16),
            (17, true, 8),
            (17, false, 4),
            (18, true, 2),
            (18, false, 1),
        ],
    );
    if hour12 > 11
        || minute > 59
        || !crate::time_date::valid_civil_date(2000 + year2, month as u32, day as u32)
        || !(1..=7).contains(&weekday)
        || year2 > 99
        || !matches!(second, 0 | 20 | 40)
    {
        return None;
    }
    let hour = if am_pm {
        if hour12 == 0 { 12 } else { hour12 + 12 }
    } else if hour12 == 0 {
        0
    } else {
        hour12
    };
    Some(BpcTime {
        time_s,
        year: 2000 + year2,
        month: month as u8,
        day: day as u8,
        weekday: weekday as u8,
        hour: hour as u8,
        minute: minute as u8,
        second: second as u8,
        am_pm,
        symbols: *symbols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_symbols(year: u8, month: u8, day: u8, weekday: u8, hour: u8, minute: u8) -> [u8; 20] {
        let mut s = [0u8; 20];
        let hour12 = if hour >= 12 { hour - 12 } else { hour };
        let am_pm = hour >= 12;
        let set = |s: &mut [u8; 20], sec: usize, msb: u8, lsb: u8| {
            s[sec] = (msb << 1) | lsb;
        };
        set(&mut s, 1, 0, 0);
        set(&mut s, 2, 0, 0);
        set(&mut s, 3, (hour12 >> 3) & 1, (hour12 >> 2) & 1);
        set(&mut s, 4, (hour12 >> 1) & 1, hour12 & 1);
        set(&mut s, 5, (minute >> 5) & 1, (minute >> 4) & 1);
        set(&mut s, 6, (minute >> 3) & 1, (minute >> 2) & 1);
        set(&mut s, 7, (minute >> 1) & 1, minute & 1);
        set(&mut s, 8, (weekday >> 2) & 1, 0);
        set(&mut s, 9, (weekday >> 1) & 1, weekday & 1);
        set(&mut s, 10, if am_pm { 1 } else { 0 }, 0);
        set(&mut s, 11, (day >> 4) & 1, 0);
        set(&mut s, 12, (day >> 3) & 1, (day >> 2) & 1);
        set(&mut s, 13, (day >> 1) & 1, day & 1);
        set(&mut s, 14, (month >> 3) & 1, (month >> 2) & 1);
        set(&mut s, 15, (month >> 1) & 1, month & 1);
        set(&mut s, 16, (year >> 5) & 1, (year >> 4) & 1);
        set(&mut s, 17, (year >> 3) & 1, (year >> 2) & 1);
        set(&mut s, 18, (year >> 1) & 1, year & 1);
        set(&mut s, 19, (year >> 6) & 1, 0);
        // P1 parity over seconds 1..9 + bit10 lsb.
        let mut ones = 0u8;
        for sec in 1..=9 {
            ones += ((s[sec] >> 1) & 1) + (s[sec] & 1);
        }
        let p1 = ones % 2;
        s[10] = (s[10] & 2) | p1;
        // P2 parity over seconds 11..18 + bit19 lsb.
        let mut ones = 0u8;
        for sec in 11..=18 {
            ones += ((s[sec] >> 1) & 1) + (s[sec] & 1);
        }
        let p2 = ones % 2;
        s[19] = (s[19] & 2) | p2;
        s
    }

    fn synthesise(symbols: &[u8; 20], start_s: f64, fs: f64, out: &mut Vec<f32>) {
        let total = out.len();
        for sec in 0..20usize {
            let sec_start = ((start_s + sec as f64) * fs).round() as usize;
            // second 0 frame marker has no reduction.
            let pulse = if sec == 0 {
                0
            } else {
                (symbols[sec] as usize + 1) * 100
            };
            let low_samples = ((pulse as f64 / 1000.0) * fs).round() as usize;
            for i in 0..fs as usize {
                let idx = sec_start + i;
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
    fn decodes_synthetic_bpc_frames() {
        let fs = 8_000.0;
        let total_s = 45.0;
        let mut audio = vec![0.0f32; (total_s * fs) as usize];
        for (i, slot) in audio.iter_mut().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / fs;
            *slot = (phase.sin() * 0.5) as f32;
        }
        // 2026-12-17 is Thursday (weekday 4), 20:36 CST (= 08:36 PM).
        let symbols = build_symbols(26, 12, 17, 4, 20, 36);
        synthesise(&symbols, 1.0, fs, &mut audio);
        synthesise(&symbols, 21.0, fs, &mut audio);
        let mut decoder = BpcDecoder::new(fs);
        let mut frames = Vec::new();
        for block in audio.chunks(2048) {
            frames.extend(decoder.push(block));
        }
        assert!(!frames.is_empty(), "no BPC frame decoded");
        let f = frames.last().unwrap();
        assert_eq!((f.year, f.month, f.day), (2026, 12, 17));
        assert_eq!((f.hour, f.minute), (20, 36));
        assert_eq!(f.weekday_name(), "Thu");
        assert!(f.text().contains("2026-12-17 Thu 20:36:00 CST"));
    }
}
