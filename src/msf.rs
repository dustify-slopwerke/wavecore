//! MSF (Rugby, 60 kHz) on-off-keyed time-signal decoder.
//!
//! Works on an audio-level envelope of the 60 kHz carrier.  Every second is
//! divided into 100 ms slots: slot 0 is carrier off (marker), slot 1 carries
//! bit A, slot 2 bit B, and the rest of the second carrier is on.  Carrier
//! off = 1, on = 0.  Second 00 begins with a 500 ms off period (slot 3 is
//! also off); the following frame carries BCD year/month/day/weekday/hour/
//! minute in A bits 17..51, odd parity in B bits 54..57, DUT1 in B bits
//! 1..16, DST warning/status in B bits 53/58, and the unique A-bit pattern
//! 01111110 at seconds 52..59.

use crate::afsk::Biquad;

#[derive(Clone, Debug, PartialEq)]
pub struct MsfTime {
    /// Time of the second-00 minute marker.
    pub time_s: f64,
    pub year: u32,
    pub month: u8,
    pub day: u8,
    /// 0 = Sunday .. 6 = Saturday.
    pub weekday: u8,
    pub hour: u8,
    pub minute: u8,
    pub dut1_tenths: i8,
    pub summer_time: bool,
    pub dst_warning: bool,
    pub a_bits: [u8; 52],
    pub b_bits: [u8; 60],
}

impl MsfTime {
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
            if self.summer_time { 1 } else { 0 }
        )
    }
}

#[derive(Clone, Copy)]
struct Pending {
    fall_index: u64,
    due_a: u64,
    due_b: u64,
    due_m: u64,
    a: Option<u8>,
    b: Option<u8>,
    m: Option<u8>,
}

#[derive(Clone, Copy)]
struct SecondBits {
    start_s: f64,
    a: u8,
    b: u8,
    marker: bool,
}

pub struct MsfDecoder {
    sample_rate: f64,
    lp: [Biquad; 2],
    peak: f32,
    decay: f32,
    on: bool,
    sample_index: u64,
    pending: Option<Pending>,
    last_start_index: Option<u64>,
    active: bool,
    frame_start_s: f64,
    last_second_s: f64,
    next_index: usize,
    a_bits: [u8; 60],
    b_bits: [u8; 60],
}

impl MsfDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let sample_rate = sample_rate.max(1_000.0);
        Self {
            sample_rate,
            lp: [
                Biquad::lowpass(sample_rate, 20.0, 0.707),
                Biquad::lowpass(sample_rate, 20.0, 0.707),
            ],
            peak: 0.0,
            decay: (-1.0 / (5.0 * sample_rate)).exp() as f32,
            on: false,
            sample_index: 0,
            pending: None,
            last_start_index: None,
            active: false,
            frame_start_s: 0.0,
            last_second_s: 0.0,
            next_index: 1,
            a_bits: [0; 60],
            b_bits: [0; 60],
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<MsfTime> {
        let mut out = Vec::new();
        let rate = self.sample_rate;
        let off_a = (0.15 * rate).round() as u64;
        let off_b = (0.25 * rate).round() as u64;
        let off_m = (0.40 * rate).round() as u64;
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
            let is_on = env > threshold;
            if self.on && !is_on {
                // Falling edge: start of a second unless it is an intra-second
                // data-bit falling edge (seconds are ~1 s apart).
                let new_second = self
                    .last_start_index
                    .is_none_or(|prev| n.saturating_sub(prev) >= (0.6 * rate) as u64);
                if new_second {
                    self.last_start_index = Some(n);
                    self.pending = Some(Pending {
                        fall_index: n,
                        due_a: n + off_a,
                        due_b: n + off_b,
                        due_m: n + off_m,
                        a: None,
                        b: None,
                        m: None,
                    });
                }
            }
            self.on = is_on;

            let mut completed: Option<SecondBits> = None;
            if let Some(p) = self.pending.as_mut() {
                if p.a.is_none() && n >= p.due_a {
                    p.a = Some(if is_on { 0 } else { 1 });
                }
                if p.b.is_none() && n >= p.due_b {
                    p.b = Some(if is_on { 0 } else { 1 });
                }
                if p.m.is_none() && n >= p.due_m {
                    p.m = Some(if is_on { 0 } else { 1 });
                }
                if p.a.is_some() && p.b.is_some() && p.m.is_some() {
                    completed = Some(SecondBits {
                        start_s: p.fall_index as f64 / rate,
                        a: p.a.unwrap(),
                        b: p.b.unwrap(),
                        marker: p.m.unwrap() != 0,
                    });
                    self.pending = None;
                }
            }
            if let Some(sec) = completed {
                if let Some(frame) = self.handle_second(sec) {
                    out.push(frame);
                }
            }
        }
        out
    }

    fn handle_second(&mut self, sec: SecondBits) -> Option<MsfTime> {
        if sec.marker {
            // Second 00 minute marker.
            self.active = true;
            self.frame_start_s = sec.start_s;
            self.last_second_s = sec.start_s;
            self.next_index = 1;
            self.a_bits = [0; 60];
            self.b_bits = [0; 60];
            // Store marker second's sampled A/B for completeness.
            self.a_bits[0] = sec.a;
            self.b_bits[0] = sec.b;
            return None;
        }
        if !self.active {
            return None;
        }
        let gap = sec.start_s - self.last_second_s;
        if !(0.5..1.5).contains(&gap) || self.next_index >= 60 {
            self.active = false;
            return None;
        }
        self.last_second_s = sec.start_s;
        let idx = self.next_index;
        self.a_bits[idx] = sec.a;
        self.b_bits[idx] = sec.b;
        self.next_index += 1;
        if self.next_index == 60 {
            self.active = false;
            return decode_frame(self.frame_start_s, &self.a_bits, &self.b_bits);
        }
        None
    }
}

fn bits_u8(bits: &[u8]) -> u8 {
    let mut v = 0u8;
    for &b in bits {
        v = (v << 1) | (b & 1);
    }
    v
}

fn odd_parity_ok(data: &[u8], parity: u8) -> bool {
    (data.iter().filter(|&&b| b != 0).count() + parity as usize) % 2 == 1
}

fn decode_frame(time_s: f64, a: &[u8; 60], b: &[u8; 60]) -> Option<MsfTime> {
    // Unique A-bit pattern at seconds 52..59.
    let sync = [0u8, 1, 1, 1, 1, 1, 1, 0];
    for (i, &want) in sync.iter().enumerate() {
        if a[52 + i] != want {
            return None;
        }
    }
    let year_tens = bits_u8(&a[17..=20]);
    let year_units = bits_u8(&a[21..=24]);
    let month_tens = bits_u8(&a[25..=25]);
    let month_units = bits_u8(&a[26..=29]);
    let day_tens = bits_u8(&a[30..=31]);
    let day_units = bits_u8(&a[32..=35]);
    let weekday = bits_u8(&a[36..=38]);
    let hour_tens = bits_u8(&a[39..=40]);
    let hour_units = bits_u8(&a[41..=44]);
    let minute_tens = bits_u8(&a[45..=47]);
    let minute_units = bits_u8(&a[48..=51]);
    if !odd_parity_ok(&a[17..=24], b[54])
        || !odd_parity_ok(&a[25..=35], b[55])
        || !odd_parity_ok(&a[36..=38], b[56])
        || !odd_parity_ok(&a[39..=51], b[57])
    {
        return None;
    }
    // Reject non-decimal BCD nibbles (e.g. unit value 10..15) even when the
    // resulting decimal-looking range check would pass.
    if year_tens > 9
        || year_units > 9
        || month_tens > 9
        || month_units > 9
        || day_tens > 9
        || day_units > 9
        || hour_tens > 9
        || hour_units > 9
        || minute_tens > 9
        || minute_units > 9
    {
        return None;
    }
    let year2 = (year_tens * 10 + year_units) as u32;
    let month = month_tens * 10 + month_units;
    let day = day_tens * 10 + day_units;
    let hour = hour_tens * 10 + hour_units;
    let minute = minute_tens * 10 + minute_units;
    if year2 > 99
        || !crate::time_date::valid_civil_date(2000 + year2, month as u32, day as u32)
        || weekday > 6
        || hour > 23
        || minute > 59
    {
        return None;
    }
    let pos = b[1..=8].iter().filter(|&&x| x != 0).count() as i8;
    let neg = b[9..=16].iter().filter(|&&x| x != 0).count() as i8;
    let dut1_tenths = if pos > 0 && neg == 0 {
        pos
    } else if neg > 0 && pos == 0 {
        -neg
    } else {
        0
    };
    let mut abits = [0u8; 52];
    abits.copy_from_slice(&a[..52]);
    Some(MsfTime {
        time_s,
        year: 2000 + year2,
        month,
        day,
        weekday,
        hour,
        minute,
        dut1_tenths,
        summer_time: b[58] != 0,
        dst_warning: b[53] != 0,
        a_bits: abits,
        b_bits: *b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_frame(
        year: u8,
        month: u8,
        day: u8,
        weekday: u8,
        hour: u8,
        minute: u8,
        dut1_tenths: i8,
    ) -> ([u8; 60], [u8; 60]) {
        let mut a = [0u8; 60];
        let mut b = [0u8; 60];
        let put = |arr: &mut [u8], start: usize, count: usize, value: u8| {
            for i in 0..count {
                if (value >> (count - 1 - i)) & 1 != 0 {
                    arr[start + i] = 1;
                }
            }
        };
        put(&mut a, 17, 4, year / 10);
        put(&mut a, 21, 4, year % 10);
        put(&mut a, 25, 1, month / 10);
        put(&mut a, 26, 4, month % 10);
        put(&mut a, 30, 2, day / 10);
        put(&mut a, 32, 4, day % 10);
        put(&mut a, 36, 3, weekday);
        put(&mut a, 39, 2, hour / 10);
        put(&mut a, 41, 4, hour % 10);
        put(&mut a, 45, 3, minute / 10);
        put(&mut a, 48, 4, minute % 10);
        for (i, &v) in [0u8, 1, 1, 1, 1, 1, 1, 0].iter().enumerate() {
            a[52 + i] = v;
        }
        // Odd parity in B bits 54..57.
        let parity = |data: &[u8]| -> u8 {
            if data.iter().filter(|&&x| x != 0).count() % 2 == 0 {
                1
            } else {
                0
            }
        };
        b[54] = parity(&a[17..=24]);
        b[55] = parity(&a[25..=35]);
        b[56] = parity(&a[36..=38]);
        b[57] = parity(&a[39..=51]);
        let mag = dut1_tenths.unsigned_abs() as usize;
        if dut1_tenths > 0 {
            for i in 0..mag.min(8) {
                b[1 + i] = 1;
            }
        } else if dut1_tenths < 0 {
            for i in 0..mag.min(8) {
                b[9 + i] = 1;
            }
        }
        (a, b)
    }

    fn synthesise(a: &[u8; 60], b: &[u8; 60], start_s: f64, fs: f64, out: &mut Vec<f32>) {
        let total = out.len();
        let slot_len = (0.1 * fs).round() as usize;
        for sec in 0..60usize {
            let slots = if sec == 0 {
                // Minute marker: 1111100000
                [1u8, 1, 1, 1, 1, 0, 0, 0, 0, 0]
            } else {
                [1u8, a[sec], b[sec], 0, 0, 0, 0, 0, 0, 0]
            };
            for (slot, &bit) in slots.iter().enumerate() {
                let slot_start = ((start_s + sec as f64) * fs).round() as usize + slot * slot_len;
                for i in 0..slot_len {
                    let idx = slot_start + i;
                    if idx >= total {
                        break;
                    }
                    let amp = if bit != 0 { 0.15f64 } else { 1.0f64 };
                    let phase = 2.0 * std::f64::consts::PI * 1000.0 * idx as f64 / fs;
                    out[idx] = (phase.sin() * amp * 0.5) as f32;
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_bcd_digits_with_valid_parity() {
        let (mut a, mut b) = build_frame(26, 12, 17, 4, 20, 36, -3);
        // Put 0b1010 (=10) in the day-units nibble; 10 + 10 gives decimal 20
        // which is in range, but the BCD nibble is invalid.
        for bit in &mut a[32..=35] {
            *bit = 0;
        }
        a[32] = 1;
        a[34] = 1;
        b[55] = if a[25..=35].iter().filter(|&&x| x != 0).count() % 2 == 0 {
            1
        } else {
            0
        };
        assert!(decode_frame(0.0, &a, &b).is_none());
    }

    #[test]
    fn decodes_synthetic_msf_frame() {
        let fs = 8_000.0;
        let total_s = 63.0;
        let mut audio = vec![0.0f32; (total_s * fs) as usize];
        for (i, slot) in audio.iter_mut().enumerate() {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / fs;
            *slot = (phase.sin() * 0.5) as f32;
        }
        let (a, b) = build_frame(26, 12, 17, 4, 20, 36, -3);
        synthesise(&a, &b, 1.0, fs, &mut audio);
        let mut decoder = MsfDecoder::new(fs);
        let mut frames = Vec::new();
        for block in audio.chunks(2048) {
            frames.extend(decoder.push(block));
        }
        assert!(!frames.is_empty(), "no MSF frame decoded");
        let f = frames.last().unwrap();
        assert_eq!((f.year, f.month, f.day), (2026, 12, 17));
        assert_eq!((f.hour, f.minute), (20, 36));
        assert_eq!(f.dut1_tenths, -3);
        assert_eq!(f.weekday_name(), "Thu");
        assert!(f.text().contains("2026-12-17 Thu 20:36 UTC DUT1 -0.3"));
    }
}
