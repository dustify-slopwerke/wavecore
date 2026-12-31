//! AIS (Automatic Identification System) decoder for discriminator audio.
//!
//! AIS stations transmit 9600 bit/s GMSK on the marine VHF channels
//! 161.975 MHz (A) and 162.025 MHz (B).  The bit stream is NRZI-encoded
//! HDLC with bit stuffing, a 24-bit training sequence, `0x7E` flags and a
//! CRC-16/X.25 FCS.  This module slices discriminator audio with a small
//! bank of timing phases and baud scales, recovers HDLC frames and parses
//! the common ITU-R M.1371 message types into position, static/voyage,
//! base-station, safety-text and aid-to-navigation fields.

use crate::crc::CRC_RESIDUE;

pub const BAUD: f64 = 9600.0;

/// One decoded AIS message.
#[derive(Clone, Debug, Default)]
pub struct AisMessage {
    /// Seconds from the start of the supplied audio to the burst.
    pub time_s: f64,
    pub msg_type: u8,
    pub repeat: u8,
    pub mmsi: u32,
    /// One-line description for the feed.
    pub summary: String,
    /// Decoded position when the message carries one.
    pub position: Option<(f64, f64)>,
    /// Human-readable fields for the detail pane.
    pub fields: Vec<(String, String)>,
    /// Message payload bits (first transmitted bit first, excluding FCS).
    pub payload: Vec<bool>,
    /// Message payload packed LSB-first into bytes (for fingerprints).
    pub raw: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct AisConfig {
    /// Timing phases over one symbol (default 8).
    pub phases: usize,
}

impl Default for AisConfig {
    fn default() -> Self {
        Self { phases: 8 }
    }
}

/// Decode AIS messages from a window of discriminator audio.
pub fn decode_ais(samples: &[f32], sample_rate: f64, cfg: &AisConfig) -> Vec<AisMessage> {
    if samples.is_empty() || sample_rate <= BAUD * 2.0 {
        return Vec::new();
    }
    let filtered = lowpass(samples, sample_rate, 6_000.0);
    let phases = cfg.phases.clamp(1, 32);
    // Sample-clock offsets of up to ±0.5 % in 0.1 % steps.
    const SCALES: [f64; 11] = [
        0.995, 0.996, 0.997, 0.998, 0.999, 1.0, 1.001, 1.002, 1.003, 1.004, 1.005,
    ];
    let mut out: Vec<AisMessage> = Vec::new();
    for &scale in &SCALES {
        let sps = sample_rate / (BAUD * scale);
        for phase_index in 0..phases {
            let phase = (phase_index as f64 + 0.5) / phases as f64 - 0.5;
            let bits = slice_nrzi(&filtered, sps, phase);
            for (start_bit, content) in hdlc_frames_bits(&bits) {
                if content.len() < 16 + 40 || crc16_x25_bits(&content) != CRC_RESIDUE {
                    continue;
                }
                let payload_bits = &content[..content.len() - 16];
                let Some(mut message) = parse_payload(payload_bits) else {
                    continue;
                };
                // `start_bit` is the first content bit after the opening flag
                // in an array whose bit 0 was sampled one symbol after origin.
                let time_s = ((start_bit as f64) - 6.5 + phase) * sps / sample_rate;
                message.time_s = time_s;
                message.raw = pack_lsb(payload_bits);
                if out.iter().any(|existing| {
                    existing.payload == message.payload
                        && (existing.time_s - message.time_s).abs() < 0.02
                }) {
                    continue;
                }
                out.push(message);
            }
        }
    }
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

/// Low-pass FIR (windowed sinc) with a modest length; discriminator audio
/// above the GMSK occupied band is mostly noise.
fn lowpass(samples: &[f32], sample_rate: f64, cutoff_hz: f64) -> Vec<f32> {
    let taps = 33usize;
    let m = (taps - 1) as f64;
    let fc = (cutoff_hz / sample_rate).clamp(0.001, 0.49);
    let mut h = vec![0.0f64; taps];
    let mut sum = 0.0;
    for (n, tap) in h.iter_mut().enumerate() {
        let x = n as f64 - m / 2.0;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
        };
        let w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / m).cos();
        *tap = sinc * w;
        sum += *tap;
    }
    if sum.abs() > 1e-12 {
        for tap in &mut h {
            *tap /= sum;
        }
    }
    let mut out = Vec::with_capacity(samples.len());
    let mut state = vec![0.0f32; taps];
    let mut pos = 0usize;
    for &s in samples {
        state[pos] = s;
        pos = if pos + 1 == taps { 0 } else { pos + 1 };
        let mut acc = 0.0f64;
        let mut idx = if pos == 0 { taps - 1 } else { pos - 1 };
        for &tap in &h {
            acc += state[idx] as f64 * tap;
            idx = if idx == 0 { taps - 1 } else { idx - 1 };
        }
        out.push(acc as f32);
    }
    out
}

/// Slice the receiver's NRZI line state at symbol centres and decode NRZI.
fn slice_nrzi(samples: &[f32], sps: f64, phase: f64) -> Vec<bool> {
    let max_pos = (samples.len() - 1) as f64;
    let mut bits = Vec::new();
    let mut previous: Option<bool> = None;
    let mut k = 0usize;
    loop {
        let pos = (k as f64 + 0.5 + phase) * sps;
        if pos < 0.0 || pos > max_pos {
            break;
        }
        let i = pos.floor() as usize;
        let frac = (pos - i as f64) as f32;
        let value = if i + 1 < samples.len() {
            samples[i] * (1.0 - frac) + samples[i + 1] * frac
        } else {
            samples[i]
        };
        let level = value > 0.0;
        if let Some(prev) = previous {
            // NRZI: no transition is a 1, a transition is a 0.
            bits.push(level == prev);
        }
        previous = Some(level);
        k += 1;
    }
    bits
}

fn is_flag(bits: &[bool]) -> bool {
    if bits.len() != 8 {
        return false;
    }
    // 0 1 1 1 1 1 1 0
    !bits[0] && bits[1..7].iter().all(|&b| b) && !bits[7]
}

/// Find HDLC frames between flags, removing bit stuffing.  Returns the
/// frame's starting bit index and the bytes packed LSB-first.
pub fn hdlc_frames(bits: &[bool]) -> Vec<(usize, Vec<u8>)> {
    hdlc_frames_bits(bits)
        .into_iter()
        .map(|(start, content)| (start, pack_lsb(&content)))
        .collect()
}

fn hdlc_frames_bits(bits: &[bool]) -> Vec<(usize, Vec<bool>)> {
    let mut flags: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i + 8 <= bits.len() {
        if is_flag(&bits[i..i + 8]) {
            flags.push(i);
            i += 8;
        } else {
            i += 1;
        }
    }
    let mut frames = Vec::new();
    for pair in flags.windows(2) {
        let start = pair[0] + 8;
        let end = pair[1];
        if end <= start {
            continue;
        }
        let mut content: Vec<bool> = Vec::with_capacity(end - start);
        let mut ones = 0u32;
        let mut aborted = false;
        for &bit in &bits[start..end] {
            if ones == 5 {
                if !bit {
                    // Stuffed zero: drop it and continue.
                    ones = 0;
                    continue;
                }
                // Six or more ones inside a frame is an abort.
                aborted = true;
                break;
            }
            content.push(bit);
            if bit {
                ones += 1;
            } else {
                ones = 0;
            }
        }
        if aborted || content.is_empty() {
            continue;
        }
        frames.push((start, content));
    }
    frames
}

/// CRC-16/X.25 over an exact (possibly non-byte-aligned) bit sequence on
/// air, LSB-first within each byte.
fn crc16_x25_bits(bits: &[bool]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &bit in bits {
        let feedback = (crc & 1 != 0) ^ bit;
        crc >>= 1;
        if feedback {
            crc ^= 0x8408;
        }
    }
    crc ^ 0xFFFF
}

fn pack_lsb(bits: &[bool]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len().div_ceil(8));
    for chunk in bits.chunks(8) {
        let mut byte = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            if bit {
                byte |= 1 << i;
            }
        }
        out.push(byte);
    }
    out
}

fn get_uint(bits: &[bool], start: usize, len: usize) -> Option<u32> {
    if len == 0 || len > 32 || start + len > bits.len() {
        return None;
    }
    let mut v = 0u32;
    for &bit in &bits[start..start + len] {
        v = (v << 1) | u32::from(bit);
    }
    Some(v)
}

fn get_int(bits: &[bool], start: usize, len: usize) -> Option<i32> {
    let raw = get_uint(bits, start, len)? as i64;
    let sign = 1i64 << (len - 1);
    let value = if raw & sign != 0 {
        raw - (1i64 << len)
    } else {
        raw
    };
    Some(value as i32)
}

fn sixbit_char(value: u32) -> char {
    match value {
        0..=31 => (b'@' + value as u8) as char,
        32..=63 => value as u8 as char,
        _ => '?',
    }
}

fn get_text(bits: &[bool], start: usize, chars: usize) -> String {
    let mut text = String::new();
    for i in 0..chars {
        match get_uint(bits, start + i * 6, 6) {
            Some(v) => text.push(sixbit_char(v)),
            None => break,
        }
    }
    text.trim_matches(|c: char| c == '@' || c == ' ').to_owned()
}

fn nav_status_text(status: u32) -> &'static str {
    match status {
        0 => "under way using engine",
        1 => "at anchor",
        2 => "not under command",
        3 => "restricted manoeuvrability",
        4 => "constrained by draught",
        5 => "moored",
        6 => "aground",
        7 => "engaged in fishing",
        8 => "under way sailing",
        9..=13 => "reserved",
        14 => "AIS-SART/MOB/EPIRB",
        15 => "undefined",
        _ => "unknown",
    }
}

fn parse_position(raw_lon: Option<i32>, raw_lat: Option<i32>, scale: f64) -> Option<(f64, f64)> {
    let lon_raw = raw_lon?;
    let lat_raw = raw_lat?;
    if lon_raw == (181.0 * scale) as i32
        || lat_raw == (91.0 * scale) as i32
        || (lon_raw as f64).abs() > 180.0 * scale
        || (lat_raw as f64).abs() > 90.0 * scale
    {
        return None;
    }
    Some((lat_raw as f64 / scale, lon_raw as f64 / scale))
}

fn format_coord(lat: f64, lon: f64) -> String {
    format!(
        "{:.5}{} {:.5}{}",
        lat.abs(),
        if lat >= 0.0 { 'N' } else { 'S' },
        lon.abs(),
        if lon >= 0.0 { 'E' } else { 'W' }
    )
}

fn ship_type_text(code: u32) -> &'static str {
    match code {
        0 => "not available",
        20..=29 => "wing in ground",
        30 => "fishing",
        31 | 32 => "towing",
        33 => "dredging",
        34 => "diving",
        35 => "military",
        36 => "sailing",
        37 => "pleasure craft",
        40..=49 => "high-speed craft",
        50 => "pilot vessel",
        51 => "search and rescue",
        52 => "tug",
        53 => "port tender",
        55 => "law enforcement",
        58 => "medical transport",
        60..=69 => "passenger",
        70..=79 => "cargo",
        80..=89 => "tanker",
        90..=99 => "other",
        _ => "unknown",
    }
}

fn bits_hex(bits: &[bool], start: usize, bit_len: usize, max_bytes: usize) -> String {
    if start >= bits.len() {
        return String::new();
    }
    let end = (start + bit_len.min(max_bytes * 8)).min(bits.len());
    let mut out = String::new();
    let mut i = start;
    while i < end {
        let mut v = 0u8;
        for j in 0..8 {
            v = (v << 1) | u8::from(bits.get(i + j).copied().unwrap_or(false));
        }
        out.push_str(&format!("{v:02X}"));
        i += 8;
    }
    out
}

fn decode_binary_app(
    bits: &[bool],
    data_start: usize,
    dac: u32,
    fi: u32,
    fields: &mut Vec<(String, String)>,
) -> Option<(Option<String>, Option<(f64, f64)>)> {
    let b = data_start;
    if dac == 200 && fi == 10 {
        // Inland AIS ship static and voyage-related data (ECE/TRANS/SC.3/176).
        if bits.len() < b + 112 {
            return None;
        }
        let eri = get_text(bits, b, 8);
        let length = get_uint(bits, b + 48, 13)? as f64 / 10.0;
        let beam = get_uint(bits, b + 61, 10)? as f64 / 10.0;
        let shiptype = get_uint(bits, b + 71, 14)?;
        let hazard = get_uint(bits, b + 85, 3)?;
        let draught = get_uint(bits, b + 88, 11)? as f64 / 100.0;
        let loaded = get_uint(bits, b + 99, 2)?;
        let speed_q = get_uint(bits, b + 101, 1)?;
        let course_q = get_uint(bits, b + 102, 1)?;
        let heading_q = get_uint(bits, b + 103, 1)?;
        fields.push(("ERI number".to_owned(), eri.clone()));
        fields.push(("Length".to_owned(), format!("{length:.1} m")));
        fields.push(("Beam".to_owned(), format!("{beam:.1} m")));
        fields.push(("Inland ship type".to_owned(), shiptype.to_string()));
        fields.push(("Hazard".to_owned(), hazard.to_string()));
        fields.push(("Draught".to_owned(), format!("{draught:.2} m")));
        fields.push((
            "Loaded".to_owned(),
            match loaded {
                1 => "loaded",
                2 => "unloaded",
                _ => "not available",
            }
            .to_owned(),
        ));
        fields.push((
            "Quality flags".to_owned(),
            format!("speed {speed_q}, course {course_q}, heading {heading_q}"),
        ));
        return Some((
            Some(format!(
                "inland ERI {eri} · {length:.1} x {beam:.1} m · draught {draught:.2} m"
            )),
            None,
        ));
    }
    if dac != 1 {
        return None;
    }
    match fi {
        0 => {
            if bits.len() < b + 12 {
                return None;
            }
            let ack = get_uint(bits, b, 1)?;
            let seq = get_uint(bits, b + 1, 11)?;
            let text_start = b + 12;
            let chars = ((bits.len() - text_start) / 6).min(74);
            let text = get_text(bits, text_start, chars);
            fields.push(("Ack required".to_owned(), ack.to_string()));
            fields.push(("Message sequence".to_owned(), seq.to_string()));
            fields.push(("Text".to_owned(), text.clone()));
            Some((Some(format!("text: {text}")), None))
        }
        11 if bits.len() >= b + 296 => {
            let lat_raw = get_int(bits, b, 24);
            let lon_raw = get_int(bits, b + 24, 25);
            let position = parse_position(lon_raw, lat_raw, 60_000.0);
            if let Some((lat, lon)) = position {
                fields.push(("Position".to_owned(), format_coord(lat, lon)));
            }
            let day = get_uint(bits, b + 49, 5)?;
            let hour = get_uint(bits, b + 54, 5)?;
            let minute = get_uint(bits, b + 59, 6)?;
            let wind_ave = get_uint(bits, b + 65, 7)?;
            let wind_gust = get_uint(bits, b + 72, 7)?;
            let wind_dir = get_uint(bits, b + 79, 9)?;
            let wind_gust_dir = get_uint(bits, b + 88, 9)?;
            let air_temp = get_uint(bits, b + 97, 11)? as f64 / 10.0 - 60.0;
            let humidity = get_uint(bits, b + 108, 7)?;
            let dew_point = get_uint(bits, b + 115, 10)? as f64 / 10.0 - 20.0;
            let pressure = get_uint(bits, b + 125, 9)? + 800;
            let pressure_trend = get_uint(bits, b + 134, 2)?;
            let visibility = get_uint(bits, b + 136, 8)? as f64 / 10.0;
            let water_level = get_uint(bits, b + 144, 9)? as f64 / 10.0 - 10.0;
            let water_level_trend = get_uint(bits, b + 153, 2)?;
            let surf_cur_speed = get_uint(bits, b + 155, 8)? as f64 / 10.0;
            let surf_cur_dir = get_uint(bits, b + 163, 9)?;
            let cur_speed_2 = get_uint(bits, b + 172, 8)? as f64 / 10.0;
            let cur_dir_2 = get_uint(bits, b + 180, 9)?;
            let cur_depth_2 = get_uint(bits, b + 189, 5)?;
            let cur_speed_3 = get_uint(bits, b + 194, 8)? as f64 / 10.0;
            let cur_dir_3 = get_uint(bits, b + 202, 9)?;
            let cur_depth_3 = get_uint(bits, b + 211, 5)?;
            let wave_height = get_uint(bits, b + 216, 8)? as f64 / 10.0;
            let wave_period = get_uint(bits, b + 224, 6)?;
            let wave_dir = get_uint(bits, b + 230, 9)?;
            let swell_height = get_uint(bits, b + 239, 8)? as f64 / 10.0;
            let swell_period = get_uint(bits, b + 247, 6)?;
            let swell_dir = get_uint(bits, b + 253, 9)?;
            let sea_state = get_uint(bits, b + 262, 4)?;
            let water_temp = get_uint(bits, b + 266, 10)? as f64 / 10.0 - 10.0;
            let precip_type = get_uint(bits, b + 276, 3)?;
            let salinity = get_uint(bits, b + 279, 9)? as f64 / 10.0;
            let ice = get_uint(bits, b + 288, 2)?;
            fields.push((
                "UTC".to_owned(),
                format!("day {day} {hour:02}:{minute:02} UTC"),
            ));
            fields.push((
                "Wind".to_owned(),
                format!(
                    "{wind_ave} kn avg, {wind_gust} kn gust, {wind_dir}° (gust {wind_gust_dir}°)"
                ),
            ));
            fields.push(("Air temp".to_owned(), format!("{air_temp:.1} °C")));
            fields.push(("Humidity".to_owned(), format!("{humidity} %")));
            fields.push(("Dew point".to_owned(), format!("{dew_point:.1} °C")));
            fields.push((
                "Pressure".to_owned(),
                format!("{pressure} hPa (trend {pressure_trend})"),
            ));
            fields.push(("Visibility".to_owned(), format!("{visibility:.1} nm")));
            fields.push((
                "Water level".to_owned(),
                format!("{water_level:.1} m (trend {water_level_trend})"),
            ));
            fields.push((
                "Surface current".to_owned(),
                format!("{surf_cur_speed:.1} kn {surf_cur_dir}°"),
            ));
            fields.push((
                "Current 2".to_owned(),
                format!(
                    "{cur_speed_2:.1} kn {cur_dir_2}° depth {:.1} m",
                    cur_depth_2 as f64 / 10.0
                ),
            ));
            fields.push((
                "Current 3".to_owned(),
                format!(
                    "{cur_speed_3:.1} kn {cur_dir_3}° depth {:.1} m",
                    cur_depth_3 as f64 / 10.0
                ),
            ));
            fields.push((
                "Wave".to_owned(),
                format!("{wave_height:.1} m / {wave_period} s {wave_dir}°"),
            ));
            fields.push((
                "Swell".to_owned(),
                format!("{swell_height:.1} m / {swell_period} s {swell_dir}°"),
            ));
            fields.push(("Sea state".to_owned(), sea_state.to_string()));
            fields.push(("Water temp".to_owned(), format!("{water_temp:.1} °C")));
            fields.push(("Precipitation".to_owned(), precip_type.to_string()));
            fields.push(("Salinity".to_owned(), format!("{salinity:.1} ‰")));
            fields.push(("Ice".to_owned(), ice.to_string()));
            Some((
                Some(format!(
                    "met/hydro: wind {wind_ave} kn, air {air_temp:.1}°C, water {water_temp:.1}°C"
                )),
                position,
            ))
        }
        13 if bits.len() == b + 416 => {
            let reason = get_text(bits, b, 20);
            let from = get_text(bits, b + 120, 20);
            let to = get_text(bits, b + 240, 20);
            let radius = get_uint(bits, b + 360, 10)?;
            let units = get_uint(bits, b + 370, 2)?;
            let day_from = get_uint(bits, b + 372, 5)?;
            let month_from = get_uint(bits, b + 377, 4)?;
            let hour_from = get_uint(bits, b + 381, 5)?;
            let min_from = get_uint(bits, b + 386, 6)?;
            let day_to = get_uint(bits, b + 392, 5)?;
            let month_to = get_uint(bits, b + 397, 4)?;
            let hour_to = get_uint(bits, b + 401, 5)?;
            let min_to = get_uint(bits, b + 406, 6)?;
            fields.push(("Reason".to_owned(), reason.clone()));
            fields.push(("From".to_owned(), from.clone()));
            fields.push(("To".to_owned(), to.clone()));
            fields.push(("Radius".to_owned(), format!("{radius} (units {units})")));
            fields.push((
                "Closed from".to_owned(),
                format!("{day_from:02}-{month_from:02} {hour_from:02}:{min_from:02}"),
            ));
            fields.push((
                "Closed to".to_owned(),
                format!("{day_to:02}-{month_to:02} {hour_to:02}:{min_to:02}"),
            ));
            Some((
                Some(format!("fairway closed: {reason} ({from} → {to})")),
                None,
            ))
        }
        15 if bits.len() >= b + 11 => {
            let draught = get_uint(bits, b, 11)? as f64 / 10.0;
            fields.push(("Air draught".to_owned(), format!("{draught:.1} m")));
            Some((Some(format!("air draught {draught:.1} m")), None))
        }
        16 if bits.len() >= b + 13 => {
            let persons = get_uint(bits, b, 13)?;
            fields.push(("Persons on board".to_owned(), persons.to_string()));
            Some((Some(format!("persons on board {persons}")), None))
        }
        17 if bits.len() >= b + 120
            && (bits.len() - b) % 120 == 0
            && (bits.len() - b) / 120 <= 4 =>
        {
            let count = (bits.len() - b) / 120;
            let mut first_pos = None;
            for n in 0..count {
                let start = b + n * 120;
                let ttype = get_uint(bits, start, 2)?;
                let id = get_text(bits, start + 2, 7);
                let lat = get_int(bits, start + 48, 24);
                let lon = get_int(bits, start + 72, 25);
                let cog = get_uint(bits, start + 97, 9)?;
                let timestamp = get_uint(bits, start + 106, 6)?;
                let sog = get_uint(bits, start + 112, 8)?;
                let pos = parse_position(lon, lat, 60_000.0);
                if first_pos.is_none() {
                    first_pos = pos;
                }
                fields.push((
                    format!("Target {}", n + 1),
                    format!(
                        "type {ttype}, id {id}, {}, COG {cog}°, SOG {sog} kn, t {timestamp}",
                        pos.map(|(la, lo)| format_coord(la, lo))
                            .unwrap_or_else(|| "no pos".to_owned())
                    ),
                ));
            }
            Some((Some(format!("VTS synthetic targets: {count}")), first_pos))
        }
        19 if bits.len() >= b + 202 => {
            let link_id = get_uint(bits, b, 10)?;
            let name = get_text(bits, b + 10, 20);
            let lon = get_int(bits, b + 130, 25);
            let lat = get_int(bits, b + 155, 24);
            let status = get_uint(bits, b + 179, 2)?;
            let signal = get_uint(bits, b + 181, 5)?;
            let hour = get_uint(bits, b + 186, 5)?;
            let minute = get_uint(bits, b + 191, 6)?;
            let next_signal = get_uint(bits, b + 197, 5)?;
            let position = parse_position(lon, lat, 60_000.0);
            fields.push(("Link ID".to_owned(), link_id.to_string()));
            fields.push(("Name".to_owned(), name.clone()));
            fields.push(("Status".to_owned(), status.to_string()));
            fields.push(("Signal".to_owned(), signal.to_string()));
            fields.push(("Next UTC".to_owned(), format!("{hour:02}:{minute:02}")));
            fields.push(("Next signal".to_owned(), next_signal.to_string()));
            if let Some((la, lo)) = position {
                fields.push(("Position".to_owned(), format_coord(la, lo)));
            }
            Some((
                Some(format!(
                    "marine traffic signal {name} · {hour:02}:{minute:02} UTC"
                )),
                position,
            ))
        }
        21 if bits.len() == b + 304 => {
            let wx_type = get_uint(bits, b, 1)?;
            if wx_type == 0 {
                let location = get_text(bits, b + 1, 20);
                let lon = get_int(bits, b + 121, 25);
                let lat = get_int(bits, b + 146, 24);
                let position = parse_position(lon, lat, 60_000.0);
                let day = get_uint(bits, b + 170, 5)?;
                let hour = get_uint(bits, b + 175, 5)?;
                let min = get_uint(bits, b + 180, 6)?;
                let wx = get_uint(bits, b + 186, 4)?;
                let vis_limit = get_uint(bits, b + 190, 1)? != 0;
                let vis = get_uint(bits, b + 191, 7)? as f64 / 10.0;
                let humidity = get_uint(bits, b + 198, 7)?;
                let wind = get_uint(bits, b + 205, 7)?;
                let wind_dir = get_uint(bits, b + 212, 9)?;
                let pressure = get_uint(bits, b + 221, 9)? + 800;
                let pressure_trend = get_uint(bits, b + 230, 4)?;
                let air_temp = get_int(bits, b + 234, 11)? as f64 / 10.0;
                let water_temp = get_uint(bits, b + 245, 10)? as f64 / 10.0 - 10.0;
                let wave_p = get_uint(bits, b + 255, 6)?;
                let wave_h = get_uint(bits, b + 261, 8)? as f64 / 10.0;
                let wave_dir = get_uint(bits, b + 269, 9)?;
                let swell_h = get_uint(bits, b + 278, 8)? as f64 / 10.0;
                let swell_dir = get_uint(bits, b + 286, 9)?;
                let swell_p = get_uint(bits, b + 295, 6)?;
                fields.push(("Report".to_owned(), "ship weather observation".to_owned()));
                fields.push(("Location".to_owned(), location.clone()));
                fields.push(("UTC".to_owned(), format!("day {day} {hour:02}:{min:02}")));
                fields.push(("Weather".to_owned(), format!("code {wx}")));
                fields.push((
                    "Visibility".to_owned(),
                    format!("{}{vis:.1} nm", if vis_limit { ">" } else { "" }),
                ));
                fields.push(("Humidity".to_owned(), format!("{humidity} %")));
                fields.push(("Wind".to_owned(), format!("{wind} kn {wind_dir}°")));
                fields.push((
                    "Pressure".to_owned(),
                    format!("{pressure} hPa (trend {pressure_trend})"),
                ));
                fields.push(("Air temp".to_owned(), format!("{air_temp:.1} °C")));
                fields.push(("Water temp".to_owned(), format!("{water_temp:.1} °C")));
                fields.push((
                    "Wave".to_owned(),
                    format!("{wave_h:.1} m / {wave_p} s {wave_dir}°"),
                ));
                fields.push((
                    "Swell".to_owned(),
                    format!("{swell_h:.1} m / {swell_p} s {swell_dir}°"),
                ));
                if let Some((lat_d, lon_d)) = position {
                    fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                }
                Some((Some(format!("weather report from {location}")), position))
            } else {
                let x = get_uint(bits, b + 1, 16)? as f64 / 100.0 - 180.0;
                let y = get_uint(bits, b + 17, 15)? as f64 / 100.0 - 90.0;
                let position = parse_position(
                    Some((x * 600_000.0) as i32),
                    Some((y * 600_000.0) as i32),
                    600_000.0,
                );
                let month = get_uint(bits, b + 32, 4)?;
                let day = get_uint(bits, b + 36, 6)?;
                let hour = get_uint(bits, b + 42, 5)?;
                let min = get_uint(bits, b + 47, 3)? * 10;
                let cog = get_uint(bits, b + 50, 7)? * 5;
                let sog = get_uint(bits, b + 57, 5)? as f64 * 0.5;
                let heading = get_uint(bits, b + 62, 7)? * 5;
                let pressure = get_uint(bits, b + 69, 11)? as f64 / 10.0 + 900.0;
                let rel_pressure = get_uint(bits, b + 80, 10)? as f64 / 10.0 - 50.0;
                let pressure_trend = get_uint(bits, b + 90, 4)?;
                let wind_dir = get_uint(bits, b + 94, 7)? * 5;
                let wind_ms = get_uint(bits, b + 101, 8)? as f64 * 0.5;
                let wind_dir_rel = get_uint(bits, b + 109, 7)? * 5;
                let wind_rel = get_uint(bits, b + 116, 8)? as f64 * 0.5;
                let wind_gust = get_uint(bits, b + 124, 8)? as f64 * 0.5;
                let wind_gust_dir = get_uint(bits, b + 132, 7)? * 5;
                let air_raw = get_uint(bits, b + 139, 10)? as f64 / 10.0 + 223.0 - 273.15;
                let humidity = get_uint(bits, b + 149, 7)?;
                let water_raw = get_uint(bits, b + 156, 9)? as f64 / 10.0 + 268.0 - 273.15;
                let vis_m = (get_uint(bits, b + 165, 6)? as f64).powi(2) * 13.073;
                let wx_now = get_uint(bits, b + 171, 9)?;
                let wx_past1 = get_uint(bits, b + 180, 5)?;
                let wx_past2 = get_uint(bits, b + 185, 5)?;
                let cloud_total = get_uint(bits, b + 190, 4)? * 10;
                let cloud_low = get_uint(bits, b + 194, 4)?;
                let cloud_low_type = get_uint(bits, b + 198, 6)?;
                let cloud_mid_type = get_uint(bits, b + 204, 6)?;
                let cloud_high_type = get_uint(bits, b + 210, 6)?;
                let cloud_base_m = (get_uint(bits, b + 216, 7)? as f64).powi(2) * 0.16;
                let wave_period = get_uint(bits, b + 223, 5)?;
                let wave_height = get_uint(bits, b + 228, 6)? as f64 * 0.5;
                let swell_dir = get_uint(bits, b + 234, 6)? * 10;
                let swell_period = get_uint(bits, b + 240, 5)?;
                let swell_height = get_uint(bits, b + 245, 6)? as f64 * 0.5;
                let swell_dir2 = get_uint(bits, b + 251, 6)? * 10;
                let swell_period2 = get_uint(bits, b + 257, 5)?;
                let swell_height2 = get_uint(bits, b + 262, 6)? as f64 * 0.5;
                let ice_thickness = get_uint(bits, b + 268, 7)? as f64 / 100.0;
                let ice_accretion = get_uint(bits, b + 275, 3)?;
                let ice_cause = get_uint(bits, b + 278, 3)?;
                let sea_ice_conc = get_uint(bits, b + 281, 5)?;
                let ice_type = get_uint(bits, b + 286, 4)?;
                let ice_situation = get_uint(bits, b + 290, 5)?;
                let ice_devel = get_uint(bits, b + 295, 5)?;
                let bearing_ice = get_uint(bits, b + 300, 4)? * 45;
                fields.push(("Report".to_owned(), "WMO weather observation".to_owned()));
                fields.push((
                    "UTC".to_owned(),
                    format!("{month:02}-{day:02} {hour:02}:{min:02}"),
                ));
                fields.push(("COG".to_owned(), format!("{cog}°")));
                fields.push(("SOG".to_owned(), format!("{sog:.1} kn")));
                fields.push(("Heading".to_owned(), format!("{heading}°")));
                fields.push((
                    "Pressure".to_owned(),
                    format!("{pressure:.1} hPa (rel {rel_pressure:.1}, trend {pressure_trend})"),
                ));
                fields.push((
                    "Wind".to_owned(),
                    format!(
                        "{wind_ms:.1} m/s {wind_dir}° (rel {wind_rel:.1} m/s {wind_dir_rel}°, gust {wind_gust:.1} m/s {wind_gust_dir}°)"
                    ),
                ));
                fields.push(("Air temp".to_owned(), format!("{air_raw:.1} °C")));
                fields.push(("Humidity".to_owned(), format!("{humidity} %")));
                fields.push(("Water temp".to_owned(), format!("{water_raw:.1} °C")));
                fields.push((
                    "Visibility".to_owned(),
                    format!("{:.1} nm ({vis_m:.0} m)", vis_m / 1852.0),
                ));
                fields.push((
                    "Weather".to_owned(),
                    format!("now {wx_now}, past {wx_past1}/{wx_past2}"),
                ));
                fields.push((
                    "Cloud".to_owned(),
                    format!(
                        "total {cloud_total}%, low {cloud_low}, types {cloud_low_type}/{cloud_mid_type}/{cloud_high_type}, base {cloud_base_m:.0} m"
                    ),
                ));
                fields.push((
                    "Wave".to_owned(),
                    format!("{wave_height:.1} m / {wave_period} s"),
                ));
                fields.push((
                    "Swell".to_owned(),
                    format!(
                        "{swell_height:.1} m / {swell_period} s {swell_dir}°; 2nd {swell_height2:.1} m / {swell_period2} s {swell_dir2}°"
                    ),
                ));
                fields.push((
                    "Ice".to_owned(),
                    format!(
                        "thickness {ice_thickness:.2} m, accretion {ice_accretion} cause {ice_cause}, conc {sea_ice_conc}, type {ice_type}, situation {ice_situation}, devel {ice_devel}, edge {bearing_ice}°"
                    ),
                ));
                Some((Some("WMO weather observation".to_owned()), position))
            }
        }
        24 if bits.len() == b + 304 => {
            let link_id = get_uint(bits, b, 10)?;
            let air_draught = get_uint(bits, b + 10, 13)? as f64 / 10.0;
            let last_port = get_text(bits, b + 23, 5);
            let next1 = get_text(bits, b + 53, 5);
            let next2 = get_text(bits, b + 83, 5);
            let mut solas = String::with_capacity(26);
            for i in 0..26 {
                let status = get_uint(bits, b + 113 + i * 2, 2)?;
                solas.push(char::from_digit(status, 10).unwrap_or('?'));
            }
            let ice_class = get_uint(bits, b + 165, 4)?;
            let shaft_power = get_uint(bits, b + 169, 18)?;
            let vhf = get_uint(bits, b + 187, 12)?;
            let ship_type = get_text(bits, b + 199, 7);
            let gross_tonnage = get_uint(bits, b + 241, 18)?;
            let laden_ballast = get_uint(bits, b + 259, 2)?;
            let heavy_oil = get_uint(bits, b + 261, 2)?;
            let light_oil = get_uint(bits, b + 263, 2)?;
            let diesel = get_uint(bits, b + 265, 2)?;
            let bunker_oil = get_uint(bits, b + 267, 14)?;
            let persons = get_uint(bits, b + 281, 13)?;
            fields.push(("Link ID".to_owned(), link_id.to_string()));
            fields.push(("Air draught".to_owned(), format!("{air_draught:.1} m")));
            fields.push(("Last port".to_owned(), last_port.clone()));
            fields.push(("Next ports".to_owned(), format!("{next1}, {next2}")));
            fields.push(("SOLAS status".to_owned(), solas));
            fields.push(("Ice class".to_owned(), ice_class.to_string()));
            fields.push(("Shaft power".to_owned(), format!("{shaft_power} hp")));
            fields.push(("VHF".to_owned(), vhf.to_string()));
            fields.push(("Ship type".to_owned(), ship_type.clone()));
            fields.push(("Gross tonnage".to_owned(), gross_tonnage.to_string()));
            fields.push(("Cargo status".to_owned(), laden_ballast.to_string()));
            fields.push((
                "Fuel".to_owned(),
                format!("heavy {heavy_oil}, light {light_oil}, diesel {diesel}"),
            ));
            fields.push(("Bunker oil".to_owned(), format!("{bunker_oil} t")));
            fields.push(("Persons".to_owned(), persons.to_string()));
            Some((
                Some(format!("extended ship data {ship_type} ({last_port})")),
                None,
            ))
        }
        27 if bits.len() >= b + 61
            && (bits.len() - b - 61) % 55 == 0
            && (bits.len() - b - 61) / 55 <= 16 =>
        {
            let count = (bits.len() - b - 61) / 55;
            let link_id = get_uint(bits, b, 10)?;
            let sender_type = get_uint(bits, b + 10, 3)?;
            let route_type = get_uint(bits, b + 13, 5)?;
            let month = get_uint(bits, b + 18, 4)?;
            let day = get_uint(bits, b + 22, 5)?;
            let hour = get_uint(bits, b + 27, 5)?;
            let min = get_uint(bits, b + 32, 6)?;
            let duration = get_uint(bits, b + 38, 18)?;
            fields.push(("Link ID".to_owned(), link_id.to_string()));
            fields.push(("Sender type".to_owned(), sender_type.to_string()));
            fields.push(("Route type".to_owned(), route_type.to_string()));
            fields.push((
                "UTC".to_owned(),
                format!("{month:02}-{day:02} {hour:02}:{min:02}"),
            ));
            fields.push(("Duration".to_owned(), duration.to_string()));
            let mut first = None;
            for n in 0..count {
                let start = b + 61 + n * 55;
                let lon = get_int(bits, start, 28);
                let lat = get_int(bits, start + 28, 27);
                if let Some((la, lo)) = parse_position(lon, lat, 600_000.0) {
                    if first.is_none() {
                        first = Some((la, lo));
                    }
                    fields.push((format!("Waypoint {}", n + 1), format_coord(la, lo)));
                }
            }
            Some((Some(format!("route information, {count} waypoints")), first))
        }
        29 if bits.len() >= b + 16 => {
            let link_id = get_uint(bits, b, 10)?;
            let chars = ((bits.len() - b - 10) / 6).min(161);
            let text = get_text(bits, b + 10, chars);
            fields.push(("Link ID".to_owned(), link_id.to_string()));
            fields.push(("Text".to_owned(), text.clone()));
            Some((Some(format!("text description: {text}")), None))
        }
        31 if bits.len() == b + 304 => {
            let lon = get_int(bits, b, 25);
            let lat = get_int(bits, b + 25, 24);
            let position = parse_position(lon, lat, 60_000.0);
            let pos_accuracy = get_uint(bits, b + 49, 1)?;
            let day = get_uint(bits, b + 50, 5)?;
            let hour = get_uint(bits, b + 55, 5)?;
            let min = get_uint(bits, b + 60, 6)?;
            let wind_ave = get_uint(bits, b + 66, 7)?;
            let wind_gust = get_uint(bits, b + 73, 7)?;
            let wind_dir = get_uint(bits, b + 80, 9)?;
            let wind_gust_dir = get_uint(bits, b + 89, 9)?;
            let air_temp = get_int(bits, b + 98, 11)? as f64 / 10.0;
            let humidity = get_uint(bits, b + 109, 7)?;
            let dew_point = get_int(bits, b + 116, 10)? as f64 / 10.0;
            let pressure = get_uint(bits, b + 126, 9)? as f64 + 800.0;
            let pressure_trend = get_uint(bits, b + 135, 2)?;
            let visibility_greater = get_uint(bits, b + 137, 1)? != 0;
            let visibility = get_uint(bits, b + 138, 7)? as f64 / 10.0;
            let water_level = get_uint(bits, b + 145, 12)? as f64 / 100.0 - 10.0;
            let water_level_trend = get_uint(bits, b + 157, 2)?;
            let surf_cur_speed = get_uint(bits, b + 159, 8)? as f64 / 10.0;
            let surf_cur_dir = get_uint(bits, b + 167, 9)?;
            let cur_speed_2 = get_uint(bits, b + 176, 8)? as f64 / 10.0;
            let cur_dir_2 = get_uint(bits, b + 184, 9)?;
            let cur_depth_2 = get_uint(bits, b + 193, 5)?;
            let cur_speed_3 = get_uint(bits, b + 198, 8)? as f64 / 10.0;
            let cur_dir_3 = get_uint(bits, b + 206, 9)?;
            let cur_depth_3 = get_uint(bits, b + 215, 5)?;
            let wave_height = get_uint(bits, b + 220, 8)? as f64 / 10.0;
            let wave_period = get_uint(bits, b + 228, 6)?;
            let wave_dir = get_uint(bits, b + 234, 9)?;
            let swell_height = get_uint(bits, b + 243, 8)? as f64 / 10.0;
            let swell_dir = get_uint(bits, b + 257, 9)?;
            let water_temp = get_int(bits, b + 270, 10)? as f64 / 10.0;
            let precip_type = get_uint(bits, b + 280, 3)?;
            let salinity = get_uint(bits, b + 283, 9)? as f64 / 10.0;
            fields.push(("UTC".to_owned(), format!("day {day} {hour:02}:{min:02}")));
            fields.push((
                "Wind".to_owned(),
                format!(
                    "{wind_ave} kn avg, {wind_gust} kn gust, {wind_dir}° (gust {wind_gust_dir}°)"
                ),
            ));
            fields.push(("Air temp".to_owned(), format!("{air_temp:.1} °C")));
            fields.push(("Humidity".to_owned(), format!("{humidity} %")));
            fields.push(("Dew point".to_owned(), format!("{dew_point:.1} °C")));
            fields.push((
                "Pressure".to_owned(),
                format!("{pressure:.2} hPa (trend {pressure_trend})"),
            ));
            fields.push((
                "Visibility".to_owned(),
                format!(
                    "{}{visibility:.1} nm",
                    if visibility_greater { ">" } else { "" }
                ),
            ));
            fields.push((
                "Water level".to_owned(),
                format!("{water_level:.2} m (trend {water_level_trend})"),
            ));
            fields.push((
                "Surface current".to_owned(),
                format!("{surf_cur_speed:.1} kn {surf_cur_dir}°"),
            ));
            fields.push((
                "Current 2".to_owned(),
                format!(
                    "{cur_speed_2:.1} kn {cur_dir_2}° depth {:.1} m",
                    cur_depth_2 as f64 / 10.0
                ),
            ));
            fields.push((
                "Current 3".to_owned(),
                format!(
                    "{cur_speed_3:.1} kn {cur_dir_3}° depth {:.1} m",
                    cur_depth_3 as f64 / 10.0
                ),
            ));
            fields.push((
                "Wave".to_owned(),
                format!("{wave_height:.1} m / {wave_period} s {wave_dir}°"),
            ));
            fields.push((
                "Swell".to_owned(),
                format!("{swell_height:.1} m {swell_dir}°"),
            ));
            fields.push(("Water temp".to_owned(), format!("{water_temp:.1} °C")));
            fields.push(("Precipitation".to_owned(), precip_type.to_string()));
            fields.push(("Salinity".to_owned(), format!("{salinity:.1} ‰")));
            fields.push(("Position accuracy".to_owned(), pos_accuracy.to_string()));
            if let Some((la, lo)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(la, lo)));
            }
            Some((Some("met/hydro report".to_owned()), position))
        }
        _ => None,
    }
}

/// Parse an AIS payload bit vector (first transmitted bit first).
pub fn parse_payload(bits: &[bool]) -> Option<AisMessage> {
    if bits.len() < 38 {
        return None;
    }
    let msg_type = get_uint(bits, 0, 6)? as u8;
    let repeat = get_uint(bits, 6, 2)? as u8;
    let mmsi = get_uint(bits, 8, 30)?;
    let mut fields = vec![
        ("Message type".to_owned(), format!("{msg_type}")),
        ("MMSI".to_owned(), format!("{mmsi:09}")),
    ];
    let mut position = None;
    let summary;
    match msg_type {
        1 | 2 | 3 if bits.len() >= 168 => {
            let nav = get_uint(bits, 38, 4)?;
            let rot = get_int(bits, 42, 8)?;
            let sog = get_uint(bits, 50, 10)?;
            let accuracy = get_uint(bits, 60, 1)?;
            let lon = get_int(bits, 61, 28);
            let lat = get_int(bits, 89, 27);
            let cog = get_uint(bits, 116, 12)?;
            let heading = get_uint(bits, 128, 9)?;
            let utc = get_uint(bits, 137, 6)?;
            let maneuver = get_uint(bits, 143, 2)?;
            let raim = get_uint(bits, 148, 1)?;
            let radio = get_uint(bits, 149, 19)?;
            position = parse_position(lon, lat, 600_000.0);
            fields.push(("Class".to_owned(), "A position report".to_owned()));
            fields.push((
                "Nav status".to_owned(),
                format!("{nav} ({})", nav_status_text(nav)),
            ));
            fields.push((
                "ROT".to_owned(),
                if rot == -128 {
                    "n/a".to_owned()
                } else {
                    format!("{rot}")
                },
            ));
            fields.push((
                "SOG".to_owned(),
                if sog == 1023 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1} kn", sog as f64 / 10.0)
                },
            ));
            fields.push((
                "COG".to_owned(),
                if cog == 3600 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1}°", cog as f64 / 10.0)
                },
            ));
            fields.push((
                "Heading".to_owned(),
                if heading == 511 {
                    "n/a".to_owned()
                } else {
                    format!("{heading}°")
                },
            ));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push(("Timestamp".to_owned(), utc.to_string()));
            fields.push(("Manoeuvre".to_owned(), maneuver.to_string()));
            fields.push(("RAIM".to_owned(), raim.to_string()));
            fields.push(("Radio status".to_owned(), radio.to_string()));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
            }
            summary = match position {
                Some((lat_d, lon_d)) => format!(
                    "{} · {} kn · {}",
                    format_coord(lat_d, lon_d),
                    if sog == 1023 { 0.0 } else { sog as f64 / 10.0 },
                    nav_status_text(nav)
                ),
                None => format!("{} position report", nav_status_text(nav)),
            };
        }
        4 | 11 if bits.len() >= 168 => {
            let year = get_uint(bits, 38, 14)?;
            let month = get_uint(bits, 52, 4)?;
            let day = get_uint(bits, 56, 5)?;
            let hour = get_uint(bits, 61, 5)?;
            let minute = get_uint(bits, 66, 6)?;
            let second = get_uint(bits, 72, 6)?;
            let accuracy = get_uint(bits, 78, 1)?;
            let lon = get_int(bits, 79, 28);
            let lat = get_int(bits, 107, 27);
            let epfd = get_uint(bits, 134, 4)?;
            // Bits 138-147 are spare; RAIM is bit 148 and the SOTDMA radio
            // status occupies bits 149-167.
            let raim = get_uint(bits, 148, 1)?;
            let radio = get_uint(bits, 149, 19)?;
            position = parse_position(lon, lat, 600_000.0);
            fields.push(("Class".to_owned(), "Base station report".to_owned()));
            fields.push((
                "UTC".to_owned(),
                if year == 0 || month == 0 || day == 0 || hour == 24 || minute == 60 || second == 60
                {
                    "n/a".to_owned()
                } else {
                    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}")
                },
            ));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push(("EPFD".to_owned(), epfd.to_string()));
            fields.push(("Flags".to_owned(), format!("RAIM={raim}")));
            fields.push(("Radio status".to_owned(), radio.to_string()));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                summary = format!("base station · {}", format_coord(lat_d, lon_d));
            } else {
                summary = "base station report".to_owned();
            }
        }
        5 if bits.len() >= 424 => {
            let imo = get_uint(bits, 40, 30)?;
            let callsign = get_text(bits, 70, 7);
            let ship_name = get_text(bits, 112, 20);
            let ship_type = get_uint(bits, 232, 8)?;
            let to_bow = get_uint(bits, 240, 9)?;
            let to_stern = get_uint(bits, 249, 9)?;
            let to_port = get_uint(bits, 258, 6)?;
            let to_stbd = get_uint(bits, 264, 6)?;
            let epfd = get_uint(bits, 270, 4)?;
            let month = get_uint(bits, 274, 4)?;
            let day = get_uint(bits, 278, 5)?;
            let hour = get_uint(bits, 283, 5)?;
            let minute = get_uint(bits, 288, 6)?;
            let draught = get_uint(bits, 294, 8)?;
            let destination = get_text(bits, 302, 20);
            let dte = get_uint(bits, 422, 1)?;
            fields.push(("Class".to_owned(), "Static and voyage data".to_owned()));
            fields.push(("IMO".to_owned(), format!("{imo:07}")));
            fields.push(("Callsign".to_owned(), callsign.clone()));
            fields.push(("Ship name".to_owned(), ship_name.clone()));
            fields.push((
                "Ship type".to_owned(),
                format!("{ship_type} ({})", ship_type_text(ship_type)),
            ));
            fields.push((
                "Dimensions".to_owned(),
                format!(
                    "{to_bow} m bow, {to_stern} m stern, {to_port} m port, {to_stbd} m starboard"
                ),
            ));
            fields.push((
                "ETA".to_owned(),
                if month == 0 || day == 0 || hour == 24 || minute == 60 {
                    "n/a".to_owned()
                } else {
                    format!("{month:02}-{day:02} {hour:02}:{minute:02} UTC")
                },
            ));
            fields.push((
                "Draught".to_owned(),
                format!("{:.1} m", draught as f64 / 10.0),
            ));
            fields.push(("Destination".to_owned(), destination.clone()));
            fields.push(("EPFD".to_owned(), epfd.to_string()));
            fields.push(("DTE".to_owned(), dte.to_string()));
            let name = if ship_name.is_empty() {
                callsign.clone()
            } else {
                ship_name.clone()
            };
            summary = if destination.is_empty() {
                format!("{name} ({})", ship_type_text(ship_type))
            } else {
                format!("{name} → {destination}")
            };
        }
        6 if bits.len() >= 88 => {
            let seq = get_uint(bits, 38, 2)?;
            let dest = get_uint(bits, 40, 30)?;
            let retransmit = get_uint(bits, 70, 1)?;
            let dac = get_uint(bits, 72, 10)?;
            let fi = get_uint(bits, 82, 6)?;
            let data_bits = (bits.len() - 88).min(920);
            fields.push(("Class".to_owned(), "Addressed binary message".to_owned()));
            fields.push(("Destination".to_owned(), format!("{dest:09}")));
            fields.push(("Sequence".to_owned(), seq.to_string()));
            fields.push(("Retransmit".to_owned(), retransmit.to_string()));
            fields.push(("DAC".to_owned(), dac.to_string()));
            fields.push(("FI".to_owned(), fi.to_string()));
            fields.push(("Data bits".to_owned(), data_bits.to_string()));
            fields.push(("Data (hex)".to_owned(), bits_hex(bits, 88, data_bits, 48)));
            let app = decode_binary_app(bits, 88, dac, fi, &mut fields);
            if let Some((lat, lon)) = app.as_ref().and_then(|(_, p)| *p) {
                position = Some((lat, lon));
            }
            summary = match app.and_then(|(s, _)| s) {
                Some(extra) => format!("binary {dac}/{fi} → {dest:09}: {extra}"),
                None => format!("binary {dac}/{fi} → {dest:09}"),
            };
        }
        7 | 13 if bits.len() >= 72 => {
            let safety = msg_type == 13;
            fields.push((
                "Class".to_owned(),
                if safety {
                    "Safety acknowledgement"
                } else {
                    "Binary acknowledgement"
                }
                .to_owned(),
            ));
            let pairs = ((bits.len() - 40) / 32).min(4);
            let mut acks = Vec::new();
            for i in 0..pairs {
                let dest = get_uint(bits, 40 + i * 32, 30)?;
                let seq = get_uint(bits, 70 + i * 32, 2)?;
                fields.push((format!("Destination {}", i + 1), format!("{dest:09}")));
                fields.push((format!("Ack sequence {}", i + 1), seq.to_string()));
                acks.push(format!("{dest:09} ({seq})"));
            }
            summary = if safety {
                format!("Safety ACK → {}", acks.join(", "))
            } else {
                format!("binary ACK → {}", acks.join(", "))
            };
        }
        8 if bits.len() >= 56 => {
            let dac = get_uint(bits, 40, 10)?;
            let fi = get_uint(bits, 50, 6)?;
            let data_bits = (bits.len() - 56).min(952);
            fields.push(("Class".to_owned(), "Broadcast binary message".to_owned()));
            fields.push(("DAC".to_owned(), dac.to_string()));
            fields.push(("FI".to_owned(), fi.to_string()));
            fields.push(("Data bits".to_owned(), data_bits.to_string()));
            fields.push(("Data (hex)".to_owned(), bits_hex(bits, 56, data_bits, 48)));
            let app = decode_binary_app(bits, 56, dac, fi, &mut fields);
            if let Some((lat, lon)) = app.as_ref().and_then(|(_, p)| *p) {
                position = Some((lat, lon));
            }
            summary = match app.and_then(|(s, _)| s) {
                Some(extra) => format!("broadcast binary {dac}/{fi}: {extra}"),
                None => format!("broadcast binary {dac}/{fi} · {data_bits} bits"),
            };
        }
        9 if bits.len() >= 168 => {
            let altitude = get_uint(bits, 38, 12)?;
            let sog = get_uint(bits, 50, 10)?;
            let accuracy = get_uint(bits, 60, 1)?;
            let lon = get_int(bits, 61, 28);
            let lat = get_int(bits, 89, 27);
            let cog = get_uint(bits, 116, 12)?;
            let utc = get_uint(bits, 128, 6)?;
            let reserved = get_uint(bits, 134, 8)?;
            let dte = get_uint(bits, 142, 1)?;
            let assigned = get_uint(bits, 146, 1)?;
            let raim = get_uint(bits, 147, 1)?;
            let radio = get_uint(bits, 148, 20)?;
            position = parse_position(lon, lat, 600_000.0);
            fields.push(("Class".to_owned(), "SAR aircraft position".to_owned()));
            fields.push((
                "Altitude".to_owned(),
                if altitude == 0 {
                    "n/a".to_owned()
                } else if altitude == 4095 {
                    ">=4095 m".to_owned()
                } else {
                    format!("{altitude} m")
                },
            ));
            fields.push((
                "SOG".to_owned(),
                if sog == 1023 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1} kn", sog as f64 / 10.0)
                },
            ));
            fields.push((
                "COG".to_owned(),
                if cog == 3600 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1}°", cog as f64 / 10.0)
                },
            ));
            fields.push(("Timestamp".to_owned(), utc.to_string()));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push(("Reserved".to_owned(), reserved.to_string()));
            fields.push(("DTE".to_owned(), dte.to_string()));
            fields.push(("Assigned".to_owned(), assigned.to_string()));
            fields.push(("RAIM".to_owned(), raim.to_string()));
            fields.push(("Radio status".to_owned(), radio.to_string()));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
            }
            summary = match position {
                Some((lat_d, lon_d)) => format!(
                    "SAR aircraft · {} · {}",
                    format_coord(lat_d, lon_d),
                    if altitude == 0 {
                        "alt n/a".to_owned()
                    } else if altitude == 4095 {
                        "alt >=4095 m".to_owned()
                    } else {
                        format!("{altitude} m")
                    }
                ),
                None => "SAR aircraft position".to_owned(),
            };
        }
        10 if bits.len() >= 70 => {
            let dest = get_uint(bits, 40, 30)?;
            fields.push(("Class".to_owned(), "UTC/date inquiry".to_owned()));
            fields.push(("Destination".to_owned(), format!("{dest:09}")));
            summary = format!("UTC/date inquiry → {dest:09}");
        }
        12 if bits.len() >= 72 => {
            let seq = get_uint(bits, 38, 2)?;
            let dest = get_uint(bits, 40, 30)?;
            let retransmit = get_uint(bits, 70, 1)?;
            let chars = ((bits.len() - 72) / 6).min(156);
            let text = get_text(bits, 72, chars);
            fields.push(("Class".to_owned(), "Addressed safety message".to_owned()));
            fields.push(("Destination".to_owned(), format!("{dest:09}")));
            fields.push(("Sequence".to_owned(), seq.to_string()));
            fields.push(("Retransmit".to_owned(), retransmit.to_string()));
            fields.push(("Text".to_owned(), text.clone()));
            summary = format!("Safety → {dest:09}: {text}");
        }
        15 if bits.len() >= 88 => {
            let dest1 = get_uint(bits, 40, 30)?;
            let req1 = get_uint(bits, 70, 6)?;
            let off1 = get_uint(bits, 76, 12)?;
            fields.push(("Class".to_owned(), "Interrogation".to_owned()));
            fields.push(("Destination 1".to_owned(), format!("{dest1:09}")));
            fields.push(("Requested type 1".to_owned(), req1.to_string()));
            fields.push(("Slot offset 1".to_owned(), off1.to_string()));
            let mut summary_text = format!("interrogate {dest1:09} type {req1}");
            if bits.len() >= 108 {
                let req1b = get_uint(bits, 90, 6)?;
                let off1b = get_uint(bits, 96, 12)?;
                fields.push(("Requested type 1b".to_owned(), req1b.to_string()));
                fields.push(("Slot offset 1b".to_owned(), off1b.to_string()));
            }
            if bits.len() >= 158 {
                let dest2 = get_uint(bits, 110, 30)?;
                let req2 = get_uint(bits, 140, 6)?;
                let off2 = get_uint(bits, 146, 12)?;
                fields.push(("Destination 2".to_owned(), format!("{dest2:09}")));
                fields.push(("Requested type 2".to_owned(), req2.to_string()));
                fields.push(("Slot offset 2".to_owned(), off2.to_string()));
                summary_text.push_str(&format!(", {dest2:09} type {req2}"));
            }
            summary = summary_text;
        }
        16 if bits.len() >= 92 => {
            let dest_a = get_uint(bits, 40, 30)?;
            let offset_a = get_uint(bits, 70, 12)?;
            let increment_a = get_uint(bits, 82, 10)?;
            fields.push(("Class".to_owned(), "Assigned mode command".to_owned()));
            fields.push(("Destination A".to_owned(), format!("{dest_a:09}")));
            fields.push(("Offset A".to_owned(), offset_a.to_string()));
            fields.push(("Increment A".to_owned(), increment_a.to_string()));
            let mut summary_text = format!("assign {dest_a:09}");
            if bits.len() >= 144 {
                let dest_b = get_uint(bits, 92, 30)?;
                let offset_b = get_uint(bits, 122, 12)?;
                let increment_b = get_uint(bits, 134, 10)?;
                fields.push(("Destination B".to_owned(), format!("{dest_b:09}")));
                fields.push(("Offset B".to_owned(), offset_b.to_string()));
                fields.push(("Increment B".to_owned(), increment_b.to_string()));
                summary_text.push_str(&format!(", {dest_b:09}"));
            }
            summary = summary_text;
        }
        17 if bits.len() >= 80 => {
            let lon = get_int(bits, 40, 18);
            let lat = get_int(bits, 58, 17);
            position = parse_position(lon, lat, 600.0);
            let data_bits = (bits.len() - 80).min(736);
            fields.push(("Class".to_owned(), "DGNSS broadcast".to_owned()));
            fields.push(("Data bits".to_owned(), data_bits.to_string()));
            fields.push(("Data (hex)".to_owned(), bits_hex(bits, 80, data_bits, 48)));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                summary = format!("DGNSS · {}", format_coord(lat_d, lon_d));
            } else {
                summary = format!("DGNSS broadcast · {data_bits} bits");
            }
        }
        20 if bits.len() >= 70 => {
            fields.push(("Class".to_owned(), "Data link management".to_owned()));
            let mut slots = Vec::new();
            for i in 0..4 {
                let base = 40 + i * 30;
                if base + 30 > bits.len() {
                    break;
                }
                let offset = get_uint(bits, base, 12)?;
                let num = get_uint(bits, base + 12, 4)?;
                let timeout = get_uint(bits, base + 16, 3)?;
                let increment = get_uint(bits, base + 19, 11)?;
                fields.push((
                    format!("Slot group {}", i + 1),
                    format!(
                        "offset {offset}, slots {num}, timeout {timeout}, increment {increment}"
                    ),
                ));
                slots.push(format!("{num}@{offset}"));
            }
            summary = format!("data link management: {}", slots.join(", "));
        }
        14 if bits.len() >= 46 => {
            let chars = ((bits.len() - 40) / 6).min(161);
            let text = get_text(bits, 40, chars);
            fields.push(("Class".to_owned(), "Safety-related broadcast".to_owned()));
            fields.push(("Text".to_owned(), text.clone()));
            summary = format!("Safety: {text}");
        }
        18 if bits.len() >= 168 => {
            let sog = get_uint(bits, 46, 10)?;
            let accuracy = get_uint(bits, 56, 1)?;
            let lon = get_int(bits, 57, 28);
            let lat = get_int(bits, 85, 27);
            let cog = get_uint(bits, 112, 12)?;
            let heading = get_uint(bits, 124, 9)?;
            let timestamp = get_uint(bits, 133, 6)?;
            let regional = get_uint(bits, 139, 2)?;
            let cs_unit = get_uint(bits, 141, 1)?;
            let display = get_uint(bits, 142, 1)?;
            let dsc = get_uint(bits, 143, 1)?;
            let band = get_uint(bits, 144, 1)?;
            let msg22 = get_uint(bits, 145, 1)?;
            let assigned = get_uint(bits, 146, 1)?;
            let raim = get_uint(bits, 147, 1)?;
            let radio = get_uint(bits, 148, 20)?;
            position = parse_position(lon, lat, 600_000.0);
            fields.push(("Class".to_owned(), "B position report".to_owned()));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push(("Timestamp".to_owned(), timestamp.to_string()));
            fields.push(("Regional".to_owned(), regional.to_string()));
            fields.push((
                "Flags".to_owned(),
                format!(
                    "CS={cs_unit} display={display} DSC={dsc} band={band} msg22={msg22} assigned={assigned} RAIM={raim}"
                ),
            ));
            fields.push(("Radio status".to_owned(), radio.to_string()));
            fields.push((
                "SOG".to_owned(),
                if sog == 1023 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1} kn", sog as f64 / 10.0)
                },
            ));
            fields.push((
                "COG".to_owned(),
                if cog == 3600 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1}°", cog as f64 / 10.0)
                },
            ));
            fields.push((
                "Heading".to_owned(),
                if heading == 511 {
                    "n/a".to_owned()
                } else {
                    format!("{heading}°")
                },
            ));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                summary = format!(
                    "{} · {} kn",
                    format_coord(lat_d, lon_d),
                    if sog == 1023 { 0.0 } else { sog as f64 / 10.0 }
                );
            } else {
                summary = "Class B position report".to_owned();
            }
        }
        19 if bits.len() >= 312 => {
            let sog = get_uint(bits, 46, 10)?;
            let accuracy = get_uint(bits, 56, 1)?;
            let lon = get_int(bits, 57, 28);
            let lat = get_int(bits, 85, 27);
            let cog = get_uint(bits, 112, 12)?;
            let heading = get_uint(bits, 124, 9)?;
            let timestamp = get_uint(bits, 133, 6)?;
            let regional = get_uint(bits, 139, 4)?;
            let ship_name = get_text(bits, 143, 20);
            let ship_type = get_uint(bits, 263, 8)?;
            let dim_a = get_uint(bits, 271, 9)?;
            let dim_b = get_uint(bits, 280, 9)?;
            let dim_c = get_uint(bits, 289, 6)?;
            let dim_d = get_uint(bits, 295, 6)?;
            let epfd = get_uint(bits, 301, 4)?;
            let raim = get_uint(bits, 305, 1)?;
            let dte = get_uint(bits, 306, 1)?;
            let assigned = get_uint(bits, 307, 1)?;
            position = parse_position(lon, lat, 600_000.0);
            fields.push(("Class".to_owned(), "Extended Class B".to_owned()));
            fields.push(("Ship name".to_owned(), ship_name.clone()));
            fields.push((
                "Ship type".to_owned(),
                format!("{ship_type} ({})", ship_type_text(ship_type)),
            ));
            fields.push((
                "SOG".to_owned(),
                if sog == 1023 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1} kn", sog as f64 / 10.0)
                },
            ));
            fields.push((
                "COG".to_owned(),
                if cog == 3600 {
                    "n/a".to_owned()
                } else {
                    format!("{:.1}°", cog as f64 / 10.0)
                },
            ));
            fields.push((
                "Heading".to_owned(),
                if heading == 511 {
                    "n/a".to_owned()
                } else {
                    format!("{heading}°")
                },
            ));
            fields.push(("Timestamp".to_owned(), timestamp.to_string()));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push(("Regional".to_owned(), regional.to_string()));
            fields.push((
                "Dimensions".to_owned(),
                format!("{dim_a}+{dim_b} x {dim_c}+{dim_d} m"),
            ));
            fields.push(("EPFD".to_owned(), epfd.to_string()));
            fields.push((
                "Flags".to_owned(),
                format!("RAIM={raim} DTE={dte} assigned={assigned}"),
            ));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                summary = if ship_name.is_empty() {
                    format_coord(lat_d, lon_d)
                } else {
                    format!("{ship_name} · {}", format_coord(lat_d, lon_d))
                };
            } else {
                summary = "Extended Class B".to_owned();
            }
        }
        21 if bits.len() >= 272 => {
            let aid_type = get_uint(bits, 38, 5)?;
            let name = get_text(bits, 43, 20);
            let accuracy = get_uint(bits, 163, 1)?;
            let lon = get_int(bits, 164, 28);
            let lat = get_int(bits, 192, 27);
            let dim_a = get_uint(bits, 219, 9)?;
            let dim_b = get_uint(bits, 228, 9)?;
            let dim_c = get_uint(bits, 237, 6)?;
            let dim_d = get_uint(bits, 243, 6)?;
            let epfd = get_uint(bits, 249, 4)?;
            let second = get_uint(bits, 253, 6)?;
            let off_position = get_uint(bits, 259, 1)?;
            let regional = get_uint(bits, 260, 8)?;
            let raim = get_uint(bits, 268, 1)?;
            let virtual_flag = get_uint(bits, 269, 1)?;
            let assigned = get_uint(bits, 270, 1)?;
            position = parse_position(lon, lat, 600_000.0);
            let mut full_name = name.clone();
            if bits.len() > 272 {
                let extension = get_text(bits, 272, ((bits.len() - 272).min(84)) / 6);
                if !extension.is_empty() {
                    full_name.push_str(&extension);
                }
            }
            fields.push(("Class".to_owned(), "Aid-to-navigation".to_owned()));
            fields.push(("Aid type".to_owned(), aid_type.to_string()));
            fields.push(("Name".to_owned(), full_name.clone()));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push((
                "Dimensions".to_owned(),
                format!("{dim_a}+{dim_b} x {dim_c}+{dim_d} m"),
            ));
            fields.push(("EPFD".to_owned(), epfd.to_string()));
            fields.push(("Timestamp".to_owned(), second.to_string()));
            fields.push((
                "Flags".to_owned(),
                format!(
                    "off_position={off_position} RAIM={raim} virtual={virtual_flag} assigned={assigned}"
                ),
            ));
            fields.push(("Regional".to_owned(), regional.to_string()));
            fields.push(("Virtual".to_owned(), virtual_flag.to_string()));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                summary = format!("{full_name} · {}", format_coord(lat_d, lon_d));
            } else {
                summary = format!("AtoN {full_name}");
            }
        }
        22 if bits.len() >= 168 => {
            let chan_a = get_uint(bits, 40, 12)?;
            let chan_b = get_uint(bits, 52, 12)?;
            let txrx = get_uint(bits, 64, 4)?;
            let power_high = get_uint(bits, 68, 1)?;
            let addressed = get_uint(bits, 139, 1)?;
            fields.push(("Class".to_owned(), "Channel management".to_owned()));
            fields.push(("Channel A".to_owned(), format!("{chan_a}")));
            fields.push(("Channel B".to_owned(), format!("{chan_b}")));
            fields.push(("Tx/Rx mode".to_owned(), txrx.to_string()));
            fields.push((
                "Power".to_owned(),
                if power_high != 0 { "high" } else { "low" }.to_owned(),
            ));
            if addressed != 0 {
                let d1 = get_uint(bits, 69, 30)?;
                let d2 = get_uint(bits, 104, 30)?;
                fields.push(("Destination 1".to_owned(), format!("{d1:09}")));
                fields.push(("Destination 2".to_owned(), format!("{d2:09}")));
                summary = format!("channel management → {d1:09}/{d2:09}");
            } else {
                let ne_lon = get_int(bits, 69, 18);
                let ne_lat = get_int(bits, 87, 17);
                let sw_lon = get_int(bits, 104, 18);
                let sw_lat = get_int(bits, 122, 17);
                let ne = parse_position(ne_lon, ne_lat, 600.0);
                let sw = parse_position(sw_lon, sw_lat, 600.0);
                if let Some((lat, lon)) = ne {
                    fields.push(("NE corner".to_owned(), format_coord(lat, lon)));
                    position = Some((lat, lon));
                }
                if let Some((lat, lon)) = sw {
                    fields.push(("SW corner".to_owned(), format_coord(lat, lon)));
                }
                summary = match ne {
                    Some((lat, lon)) => {
                        format!("channel management area around {}", format_coord(lat, lon))
                    }
                    None => "channel management".to_owned(),
                };
            }
            let bw_a = get_uint(bits, 140, 1)?;
            let bw_b = get_uint(bits, 141, 1)?;
            let zone = get_uint(bits, 142, 3)?;
            fields.push((
                "Bandwidth A".to_owned(),
                if bw_a != 0 { "12.5 kHz" } else { "25 kHz" }.to_owned(),
            ));
            fields.push((
                "Bandwidth B".to_owned(),
                if bw_b != 0 { "12.5 kHz" } else { "25 kHz" }.to_owned(),
            ));
            fields.push(("Zone size".to_owned(), zone.to_string()));
        }
        23 if bits.len() >= 144 => {
            let ne_lon = get_int(bits, 40, 18);
            let ne_lat = get_int(bits, 58, 17);
            let sw_lon = get_int(bits, 75, 18);
            let sw_lat = get_int(bits, 93, 17);
            let station_type = get_uint(bits, 110, 4)?;
            let ship_type = get_uint(bits, 114, 8)?;
            let txrx = get_uint(bits, 144, 2)?;
            let interval = get_uint(bits, 146, 4)?;
            let quiet = get_uint(bits, 150, 4)?;
            let ne = parse_position(ne_lon, ne_lat, 600.0);
            let sw = parse_position(sw_lon, sw_lat, 600.0);
            fields.push(("Class".to_owned(), "Group assignment command".to_owned()));
            if let Some((lat, lon)) = ne {
                fields.push(("NE corner".to_owned(), format_coord(lat, lon)));
            }
            if let Some((lat, lon)) = sw {
                fields.push(("SW corner".to_owned(), format_coord(lat, lon)));
            }
            fields.push(("Station type".to_owned(), station_type.to_string()));
            fields.push((
                "Ship type".to_owned(),
                format!("{ship_type} ({})", ship_type_text(ship_type)),
            ));
            fields.push(("Tx/Rx mode".to_owned(), txrx.to_string()));
            fields.push(("Reporting interval".to_owned(), interval.to_string()));
            fields.push(("Quiet time".to_owned(), quiet.to_string()));
            summary = match (ne, sw) {
                (Some((lat1, lon1)), Some((lat2, lon2))) => format!(
                    "group assignment {} to {}",
                    format_coord(lat2, lon2),
                    format_coord(lat1, lon1)
                ),
                _ => format!("group assignment ({})", ship_type_text(ship_type)),
            };
        }
        24 if bits.len() >= 160 => {
            let part = get_uint(bits, 38, 2)?;
            if part > 1 {
                // Part numbers 2 and 3 are reserved/not allowed.
                return None;
            }
            fields.push(("Class".to_owned(), "Static data report".to_owned()));
            if part == 0 {
                let ship_name = get_text(bits, 40, 20);
                fields.push(("Part".to_owned(), "A (name)".to_owned()));
                fields.push(("Ship name".to_owned(), ship_name.clone()));
                summary = if ship_name.is_empty() {
                    "static data (name)".to_owned()
                } else {
                    ship_name
                };
            } else {
                let ship_type = get_uint(bits, 40, 8)?;
                let vendor = get_text(bits, 48, 3);
                let model = get_uint(bits, 66, 4)?;
                let serial = get_uint(bits, 70, 20)?;
                let callsign = get_text(bits, 90, 7);
                fields.push(("Part".to_owned(), "B (type/callsign)".to_owned()));
                fields.push((
                    "Ship type".to_owned(),
                    format!("{ship_type} ({})", ship_type_text(ship_type)),
                ));
                fields.push(("Vendor".to_owned(), vendor));
                fields.push(("Model".to_owned(), model.to_string()));
                fields.push(("Serial".to_owned(), serial.to_string()));
                fields.push(("Callsign".to_owned(), callsign.clone()));
                if (980_000_000..=989_999_999).contains(&mmsi) {
                    // Auxiliary craft: bits 132-161 are the mothership MMSI
                    // instead of the 30-bit dimension field.
                    let mothership = get_uint(bits, 132, 30)?;
                    fields.push(("Mothership MMSI".to_owned(), format!("{mothership:09}")));
                } else {
                    let to_bow = get_uint(bits, 132, 9)?;
                    let to_stern = get_uint(bits, 141, 9)?;
                    let to_port = get_uint(bits, 150, 6)?;
                    let to_stbd = get_uint(bits, 156, 6)?;
                    fields.push((
                        "Dimensions".to_owned(),
                        format!("{to_bow}+{to_stern} x {to_port}+{to_stbd} m"),
                    ));
                }
                summary = if callsign.is_empty() {
                    format!("static data ({})", ship_type_text(ship_type))
                } else {
                    format!("{callsign} ({})", ship_type_text(ship_type))
                };
            }
        }
        25 if bits.len() >= 40 => {
            let addressed = get_uint(bits, 38, 1)?;
            let use_app = get_uint(bits, 39, 1)?;
            fields.push(("Class".to_owned(), "Single slot binary message".to_owned()));
            let mut data_start;
            if addressed != 0 {
                let dest = get_uint(bits, 40, 30)?;
                fields.push(("Destination".to_owned(), format!("{dest:09}")));
                data_start = 70;
            } else {
                data_start = 40;
            }
            let mut header = format!("single slot binary");
            let mut app_id = None;
            if use_app != 0 {
                let dac = get_uint(bits, data_start, 10)?;
                let fi = get_uint(bits, data_start + 10, 6)?;
                fields.push(("DAC".to_owned(), dac.to_string()));
                fields.push(("FI".to_owned(), fi.to_string()));
                data_start += 16;
                header.push_str(&format!(" {dac}/{fi}"));
                app_id = Some((dac, fi));
            }
            let data_bits = bits.len().saturating_sub(data_start);
            fields.push(("Data bits".to_owned(), data_bits.to_string()));
            fields.push((
                "Data (hex)".to_owned(),
                bits_hex(bits, data_start, data_bits, 48),
            ));
            let app = app_id
                .and_then(|(dac, fi)| decode_binary_app(bits, data_start, dac, fi, &mut fields));
            if let Some((lat, lon)) = app.as_ref().and_then(|(_, p)| *p) {
                position = Some((lat, lon));
            }
            summary = match app.and_then(|(s, _)| s) {
                Some(extra) => format!("{header} · {data_bits} bits: {extra}"),
                None => format!("{header} · {data_bits} bits"),
            };
        }
        26 if bits.len() >= 52 => {
            let addressed = get_uint(bits, 38, 1)?;
            let use_app = get_uint(bits, 39, 1)?;
            fields.push(("Class".to_owned(), "Multi slot binary message".to_owned()));
            let data_start;
            if addressed != 0 {
                let dest = get_uint(bits, 40, 30)?;
                fields.push(("Destination".to_owned(), format!("{dest:09}")));
                data_start = 70;
            } else {
                data_start = 40;
            }
            let mut payload_start = data_start;
            let mut app_id = None;
            if use_app != 0 {
                let dac = get_uint(bits, data_start, 10)?;
                let fi = get_uint(bits, data_start + 10, 6)?;
                fields.push(("DAC".to_owned(), dac.to_string()));
                fields.push(("FI".to_owned(), fi.to_string()));
                payload_start += 16;
                app_id = Some((dac, fi));
            }
            let comm_off = bits.len() - 20;
            let comm_flag = get_uint(bits, comm_off, 1)?;
            let sync = get_uint(bits, comm_off + 1, 2)?;
            fields.push((
                "Comm state".to_owned(),
                if comm_flag != 0 { "ITDMA" } else { "SOTDMA" }.to_owned(),
            ));
            fields.push(("Sync state".to_owned(), sync.to_string()));
            if comm_flag == 0 {
                let timeout = get_uint(bits, comm_off + 3, 3)?;
                fields.push(("Slot timeout".to_owned(), timeout.to_string()));
                match timeout {
                    0 => {
                        let off = get_uint(bits, comm_off + 6, 14)?;
                        fields.push(("Slot offset".to_owned(), off.to_string()));
                    }
                    1 => {
                        let h = get_uint(bits, comm_off + 6, 5)?;
                        let m = get_uint(bits, comm_off + 11, 7)?;
                        fields.push(("UTC".to_owned(), format!("{h:02}:{m:02}")));
                    }
                    2 | 4 | 6 => {
                        let slot = get_uint(bits, comm_off + 6, 14)?;
                        fields.push(("Slot number".to_owned(), slot.to_string()));
                    }
                    _ => {
                        let rx = get_uint(bits, comm_off + 6, 14)?;
                        fields.push(("Received stations".to_owned(), rx.to_string()));
                    }
                }
            } else {
                let inc = get_uint(bits, comm_off + 3, 13)?;
                let alloc = get_uint(bits, comm_off + 16, 3)?;
                let keep = get_uint(bits, comm_off + 19, 1)?;
                fields.push(("Slot increment".to_owned(), inc.to_string()));
                fields.push(("Slots to allocate".to_owned(), alloc.to_string()));
                fields.push(("Keep flag".to_owned(), keep.to_string()));
            }
            let data_bits = comm_off.saturating_sub(payload_start);
            fields.push(("Data bits".to_owned(), data_bits.to_string()));
            fields.push((
                "Data (hex)".to_owned(),
                bits_hex(bits, payload_start, data_bits, 48),
            ));
            let app = if comm_off > payload_start {
                app_id.and_then(|(dac, fi)| {
                    decode_binary_app(&bits[..comm_off], payload_start, dac, fi, &mut fields)
                })
            } else {
                None
            };
            if let Some((lat, lon)) = app.as_ref().and_then(|(_, p)| *p) {
                position = Some((lat, lon));
            }
            summary = match app.and_then(|(s, _)| s) {
                Some(extra) => format!("multi slot binary · {data_bits} bits: {extra}"),
                None => format!("multi slot binary · {data_bits} bits"),
            };
        }
        27 if bits.len() >= 96 => {
            let accuracy = get_uint(bits, 38, 1)?;
            let raim = get_uint(bits, 39, 1)?;
            let nav = get_uint(bits, 40, 4)?;
            let lon = get_int(bits, 44, 18);
            let lat = get_int(bits, 62, 17);
            let sog = get_uint(bits, 79, 6)?;
            let cog = get_uint(bits, 85, 9)?;
            let gnss = get_uint(bits, 94, 1)?;
            position = parse_position(lon, lat, 600.0);
            fields.push(("Class".to_owned(), "Long-range position".to_owned()));
            fields.push(("Position accuracy".to_owned(), accuracy.to_string()));
            fields.push(("RAIM".to_owned(), raim.to_string()));
            fields.push(("Nav status".to_owned(), nav_status_text(nav).to_owned()));
            fields.push((
                "SOG".to_owned(),
                if sog == 63 {
                    "n/a".to_owned()
                } else {
                    format!("{sog} kn")
                },
            ));
            fields.push((
                "COG".to_owned(),
                if cog == 511 {
                    "n/a".to_owned()
                } else {
                    format!("{cog}°")
                },
            ));
            fields.push((
                "GNSS position".to_owned(),
                if gnss == 0 {
                    "current GNSS"
                } else {
                    "not GNSS"
                }
                .to_owned(),
            ));
            if let Some((lat_d, lon_d)) = position {
                fields.insert(2, ("Position".to_owned(), format_coord(lat_d, lon_d)));
                summary = match sog {
                    63 => format_coord(lat_d, lon_d),
                    _ => format!("{} · {} kn", format_coord(lat_d, lon_d), sog),
                };
            } else {
                summary = "Long-range position".to_owned();
            }
        }
        _ => {
            fields.push(("Payload".to_owned(), format!("{} bits", bits.len())));
            summary = format!("type {msg_type} · MMSI {mmsi:09}");
        }
    }
    Some(AisMessage {
        time_s: 0.0,
        msg_type,
        repeat,
        mmsi,
        summary,
        position,
        fields,
        payload: bits.to_vec(),
        raw: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bits: Vec<bool>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }
        fn push_u(&mut self, value: u32, len: usize) {
            for i in (0..len).rev() {
                let bit = if i >= 32 {
                    false
                } else {
                    (value >> i) & 1 != 0
                };
                self.bits.push(bit);
            }
        }
        fn push_i(&mut self, value: i32, len: usize) {
            let mask = if len >= 32 {
                u32::MAX
            } else {
                (1u32 << len) - 1
            };
            self.push_u((value as u32) & mask, len);
        }
        fn push_text(&mut self, text: &str, chars: usize) {
            let bytes = text.as_bytes();
            for i in 0..chars {
                let ch = bytes.get(i).copied().unwrap_or(b'@');
                let value = if ch == b' ' {
                    32
                } else if (b'@'..=b'_').contains(&ch) {
                    ch - b'@'
                } else if (b' '..=b'?').contains(&ch) {
                    ch
                } else {
                    0
                };
                self.push_u(value as u32, 6);
            }
        }
    }

    fn frame_bits(payload: &[bool]) -> Vec<bool> {
        let fcs = crc16_x25_bits(payload);
        let mut raw_bits = payload.to_vec();
        for i in 0..16 {
            raw_bits.push((fcs >> i) & 1 != 0);
        }
        // HDLC flags, bit stuffing and NRZI levels rendered as discriminator
        // audio levels.
        let mut wire = Vec::new();
        wire.extend_from_slice(&[false, true, true, true, true, true, true, false]);
        let mut ones = 0;
        for &bit in &raw_bits {
            wire.push(bit);
            if bit {
                ones += 1;
                if ones == 5 {
                    wire.push(false);
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
        wire.extend_from_slice(&[false, true, true, true, true, true, true, false]);
        wire
    }

    fn modulate(frame: &[bool], sample_rate: f64) -> Vec<f32> {
        // NRZI line levels, then smoothed into discriminator-audio-like levels.
        let mut wire = vec![false; 32];
        wire.extend_from_slice(frame);
        let sps = sample_rate / BAUD;
        let mut level = false;
        let mut levels = Vec::new();
        let mut sample_acc = 0.0f64;
        let mut bit_index = 0usize;
        let mut prev_raw = true;
        for &bit in &wire {
            // HDLC bits (0 = transition, 1 = no transition).
            if !bit {
                level = !level;
            }
            let _ = prev_raw;
            prev_raw = bit;
            sample_acc += sps;
            while sample_acc >= 1.0 {
                sample_acc -= 1.0;
                levels.push(if level { 0.4f32 } else { -0.4f32 });
                bit_index += 1;
            }
        }
        let _ = bit_index;
        let mut out = vec![0.0f32; (sample_rate * 0.05) as usize];
        // Simple 3-tap smoothing mimics the FM discriminator's band limiting.
        let mut prev = 0.0f32;
        for value in levels {
            let smooth = 0.25 * prev + 0.5 * value + 0.25 * value;
            prev = value;
            out.push(smooth);
        }
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.05) as usize));
        out
    }

    #[test]
    fn decodes_class_a_position() {
        let mut w = BitWriter::new();
        w.push_u(1, 6); // type 1
        w.push_u(0, 2);
        w.push_u(211_000_001, 30); // MMSI
        w.push_u(0, 4); // nav status
        w.push_i(0, 8); // ROT
        w.push_u(123, 10); // SOG 12.3 kn
        w.push_u(0, 1);
        w.push_i((9.99 * 600_000.0) as i32, 28); // 9.99 E
        w.push_i((53.55 * 600_000.0) as i32, 27); // 53.55 N
        w.push_u(450, 12); // COG 45.0
        w.push_u(45, 9);
        w.push_u(30, 6);
        w.push_u(0, 2);
        w.push_u(0, 3);
        w.push_u(0, 1);
        w.push_u(0, 19);
        assert_eq!(w.bits.len(), 168);
        let audio = modulate(&frame_bits(&w.bits), 48_000.0);
        let messages = decode_ais(&audio, 48_000.0, &AisConfig::default());
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert_eq!(message.msg_type, 1);
        assert_eq!(message.mmsi, 211_000_001);
        let (lat, lon) = message.position.expect("position");
        assert!((lat - 53.55).abs() < 1e-4, "lat {lat}");
        assert!((lon - 9.99).abs() < 1e-4, "lon {lon}");
        assert!(message.summary.contains("12.3 kn"), "{}", message.summary);
    }

    #[test]
    fn decodes_static_and_voyage_and_safety_text() {
        let mut w = BitWriter::new();
        w.push_u(5, 6);
        w.push_u(0, 2);
        w.push_u(211_000_002, 30);
        w.push_u(0, 2); // AIS version
        w.push_u(9_123_456, 30); // IMO
        w.push_text("DA2ABC", 7);
        w.push_text("TEST VESSEL", 20);
        w.push_u(70, 8); // cargo
        w.push_u(50, 9);
        w.push_u(20, 9);
        w.push_u(5, 6);
        w.push_u(5, 6);
        w.push_u(1, 4);
        w.push_u(6, 4); // ETA month
        w.push_u(15, 5);
        w.push_u(12, 5);
        w.push_u(30, 6);
        w.push_u(55, 8); // draught 5.5 m
        w.push_text("HAM BURG", 20);
        w.push_u(0, 1);
        w.push_u(0, 1);
        assert_eq!(w.bits.len(), 424);
        let audio = modulate(&frame_bits(&w.bits), 48_000.0);
        let messages = decode_ais(&audio, 48_000.0, &AisConfig::default());
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert_eq!(message.msg_type, 5);
        assert!(
            message.summary.contains("TEST VESSEL"),
            "{}",
            message.summary
        );
        assert!(message.summary.contains("HAM BURG"), "{}", message.summary);
        let fields: std::collections::HashMap<_, _> = message.fields.iter().cloned().collect();
        assert_eq!(fields.get("Callsign").map(String::as_str), Some("DA2ABC"));

        let mut w = BitWriter::new();
        w.push_u(14, 6);
        w.push_u(0, 2);
        w.push_u(211_000_003, 30);
        w.push_u(0, 2);
        w.push_text("SEAGULL ALERT", 13);
        let audio = modulate(&frame_bits(&w.bits), 48_000.0);
        let messages = decode_ais(&audio, 48_000.0, &AisConfig::default());
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert!(messages[0].summary.contains("SEAGULL ALERT"));
    }

    #[test]
    fn parses_type_19_extended_class_b() {
        let mut w = BitWriter::new();
        w.push_u(19, 6);
        w.push_u(0, 2);
        w.push_u(211_000_019, 30);
        w.push_u(0, 8); // regional reserved
        w.push_u(123, 10); // SOG 12.3 kn
        w.push_u(1, 1); // position accuracy
        w.push_i((10.0 * 600_000.0) as i32, 28);
        w.push_i((55.0 * 600_000.0) as i32, 27);
        w.push_u(900, 12); // COG 90.0
        w.push_u(90, 9);
        w.push_u(30, 6);
        w.push_u(0, 4); // regional reserved
        w.push_text("EXTENDED B", 20);
        w.push_u(70, 8); // ship type
        w.push_u(10, 9);
        w.push_u(20, 9);
        w.push_u(4, 6);
        w.push_u(5, 6);
        w.push_u(1, 4); // EPFD
        w.push_u(1, 1); // RAIM
        w.push_u(0, 1); // DTE
        w.push_u(1, 1); // assigned mode
        w.push_u(0, 4); // spare
        assert_eq!(w.bits.len(), 312);
        let m = parse_payload(&w.bits).expect("type 19");
        assert_eq!(m.msg_type, 19);
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Flags").map(String::as_str),
            Some("RAIM=1 DTE=0 assigned=1")
        );
    }

    #[test]
    fn parses_extended_message_types() {
        // Type 6 addressed binary message.
        let mut w = BitWriter::new();
        w.push_u(6, 6);
        w.push_u(0, 2);
        w.push_u(211_111_111, 30);
        w.push_u(1, 2);
        w.push_u(211_222_222, 30);
        w.push_u(0, 1);
        w.push_u(0, 1);
        w.push_u(1, 10); // DAC
        w.push_u(2, 6); // FI
        w.push_u(0xA55A, 16);
        let m = parse_payload(&w.bits).unwrap();
        assert_eq!(m.msg_type, 6);
        assert!(m.summary.contains("211222222"));
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("DAC").map(String::as_str), Some("1"));
        assert_eq!(fields.get("Data (hex)").map(String::as_str), Some("A55A"));

        // Type 8 broadcast binary.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_111_112, 30);
        w.push_u(0, 2);
        w.push_u(3, 10);
        w.push_u(4, 6);
        w.push_u(0x1234, 16);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("broadcast binary 3/4"));
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Data (hex)").map(String::as_str), Some("1234"));

        // Type 8 DAC=1 FI=0 addressed text telegram.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_111_113, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(0, 6);
        w.push_u(1, 1); // ack required
        w.push_u(42, 11); // sequence
        w.push_text("HI MARINERS", 11);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("text: HI MARINERS"), "{}", m.summary);

        // Type 8 DAC=1 FI=11 met/hydro report (352 bits).
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_111_114, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(11, 6);
        w.push_i((53.5 * 60_000.0) as i32, 24);
        w.push_i((10.0 * 60_000.0) as i32, 25);
        w.push_u(15, 5); // day
        w.push_u(12, 5); // hour
        w.push_u(30, 6); // minute
        w.push_u(12, 7); // wind ave
        w.push_u(18, 7); // gust
        w.push_u(270, 9); // dir
        w.push_u(270, 9); // gust dir
        w.push_u(800, 11); // 20 C
        w.push_u(70, 7); // humidity
        w.push_u(500, 10); // dew 30C
        w.push_u(1013 - 800, 9); // pressure 1013
        w.push_u(0, 2); // trend
        w.push_u(100, 8); // vis 10nm
        w.push_u(200, 9); // water level 10m
        w.push_u(0, 2); // trend
        w.push_u(15, 8); // current
        w.push_u(90, 9);
        w.push_u(0, 8);
        w.push_u(0, 9);
        w.push_u(0, 5);
        w.push_u(0, 8);
        w.push_u(0, 9);
        w.push_u(0, 5);
        w.push_u(15, 8); // wave 1.5m
        w.push_u(6, 6);
        w.push_u(180, 9);
        w.push_u(10, 8); // swell 1.0m
        w.push_u(8, 6);
        w.push_u(200, 9);
        w.push_u(3, 4); // sea state
        w.push_u(180, 10); // water temp 8C
        w.push_u(0, 3); // precip
        w.push_u(350, 9); // salinity 35
        w.push_u(0, 2); // ice
        w.push_u(0, 6);
        assert_eq!(w.bits.len(), 352);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("met/hydro"), "{}", m.summary);
        assert!(m.summary.contains("wind 12 kn"));
        let (lat, lon) = m.position.expect("met position");
        assert!((lat - 53.5).abs() < 1e-2 && (lon - 10.0).abs() < 1e-2);

        // Type 8 DAC=1 FI=19 marine traffic signal.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_111_115, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(19, 6);
        w.push_u(42, 10); // link id
        w.push_text("HARBOR SIGNAL", 20);
        w.push_i((10.25 * 60_000.0) as i32, 25);
        w.push_i((53.0 * 60_000.0) as i32, 24);
        w.push_u(1, 2);
        w.push_u(12, 5);
        w.push_u(14, 5);
        w.push_u(30, 6);
        w.push_u(8, 5);
        assert_eq!(w.bits.len(), 258);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("marine traffic signal"), "{}", m.summary);
        assert!(m.summary.contains("HARBOR SIGNAL"));
        assert!(m.position.is_some());

        // Type 8 DAC=1 FI=16 persons on board.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_111_116, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(16, 6);
        w.push_u(123, 13);
        w.push_u(0, 3);
        assert_eq!(w.bits.len(), 72);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("persons on board 123"), "{}", m.summary);

        // Type 8 DAC=1 FI=29 text description.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_111_117, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(29, 6);
        w.push_u(7, 10);
        w.push_text("ICE WARNING", 11);
        let m = parse_payload(&w.bits).unwrap();
        assert!(
            m.summary.contains("text description: ICE WARNING"),
            "{}",
            m.summary
        );

        // Type 9 SAR aircraft position.
        let mut w = BitWriter::new();
        w.push_u(9, 6);
        w.push_u(0, 2);
        w.push_u(111_222_333, 30);
        w.push_u(1000, 12);
        w.push_u(123, 10);
        w.push_u(0, 1);
        w.push_i((10.25 * 600_000.0) as i32, 28);
        w.push_i((54.5 * 600_000.0) as i32, 27);
        w.push_u(900, 12);
        w.push_u(30, 6);
        w.push_u(0, 1);
        w.push_u(0, 1);
        w.push_u(0, 1);
        w.push_u(0, 31);
        let m = parse_payload(&w.bits).unwrap();
        let (lat, lon) = m.position.expect("SAR position");
        assert!((lat - 54.5).abs() < 1e-3 && (lon - 10.25).abs() < 1e-3);
        assert!(m.summary.contains("SAR aircraft"));
        assert!(m.summary.contains("1000 m"));

        // Type 10 inquiry.
        let mut w = BitWriter::new();
        w.push_u(10, 6);
        w.push_u(0, 2);
        w.push_u(211_000_010, 30);
        w.push_u(0, 2);
        w.push_u(211_999_999, 30);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("UTC/date inquiry"));
        assert!(m.summary.contains("211999999"));

        // Type 12 addressed safety text.
        let mut w = BitWriter::new();
        w.push_u(12, 6);
        w.push_u(0, 2);
        w.push_u(211_000_012, 30);
        w.push_u(0, 2);
        w.push_u(211_222_222, 30);
        w.push_u(0, 1);
        w.push_u(0, 1);
        w.push_text("HELP US", 7);
        let m = parse_payload(&w.bits).unwrap();
        assert!(
            m.summary.contains("Safety → 211222222: HELP US"),
            "{}",
            m.summary
        );

        // Type 13 safety acknowledgement with two acknowledgement pairs.
        let mut w = BitWriter::new();
        w.push_u(13, 6);
        w.push_u(0, 2);
        w.push_u(211_000_013, 30);
        w.push_u(0, 2);
        w.push_u(211_222_222, 30);
        w.push_u(2, 2); // ack sequence 1
        w.push_u(211_333_333, 30);
        w.push_u(3, 2); // ack sequence 2
        let m = parse_payload(&w.bits).unwrap();
        assert!(
            m.summary
                .contains("Safety ACK → 211222222 (2), 211333333 (3)"),
            "{}",
            m.summary
        );
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Destination 2").map(String::as_str),
            Some("211333333")
        );
        assert_eq!(fields.get("Ack sequence 2").map(String::as_str), Some("3"));

        // Type 15 interrogation (two requests).
        let mut w = BitWriter::new();
        w.push_u(15, 6);
        w.push_u(0, 2);
        w.push_u(211_000_015, 30);
        w.push_u(0, 2);
        w.push_u(211_333_333, 30);
        w.push_u(5, 6);
        w.push_u(223, 12);
        w.push_u(0, 2); // spare
        w.push_u(0, 6); // second request type for destination 1
        w.push_u(0, 12);
        w.push_u(0, 2); // spare
        w.push_u(211_444_444, 30);
        w.push_u(18, 6);
        w.push_u(0, 12);
        w.push_u(0, 2); // spare
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("211333333 type 5"));
        assert!(m.summary.contains("211444444 type 18"));

        // Type 16 assigned mode command.
        let mut w = BitWriter::new();
        w.push_u(16, 6);
        w.push_u(0, 2);
        w.push_u(211_000_016, 30);
        w.push_u(0, 2);
        w.push_u(211_555_555, 30);
        w.push_u(123, 12);
        w.push_u(15, 10); // increment 1
        w.push_u(211_666_666, 30);
        w.push_u(456, 12);
        w.push_u(25, 10); // increment 2
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("211555555"));
        assert!(m.summary.contains("211666666"));

        // Type 17 DGNSS broadcast.
        let mut w = BitWriter::new();
        w.push_u(17, 6);
        w.push_u(0, 2);
        w.push_u(211_000_017, 30);
        w.push_u(0, 2);
        w.push_i((10.5 * 600.0) as i32, 18);
        w.push_i((52.1 * 600.0) as i32, 17);
        w.push_u(0, 5);
        w.push_u(0xBEEF, 16);
        let m = parse_payload(&w.bits).unwrap();
        let (lat, lon) = m.position.expect("DGNSS position");
        assert!((lat - 52.1).abs() < 1e-3 && (lon - 10.5).abs() < 1e-3);
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Data (hex)").map(String::as_str), Some("BEEF"));

        // Type 20 data link management.
        let mut w = BitWriter::new();
        w.push_u(20, 6);
        w.push_u(0, 2);
        w.push_u(211_000_020, 30);
        w.push_u(0, 2);
        w.push_u(10, 12);
        w.push_u(3, 4);
        w.push_u(2, 3);
        w.push_u(5, 11);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("3@10"), "{}", m.summary);

        // Type 22 channel management (geographic and addressed).
        let mut w = BitWriter::new();
        w.push_u(22, 6);
        w.push_u(0, 2);
        w.push_u(211_000_022, 30);
        w.push_u(0, 2);
        w.push_u(2087, 12);
        w.push_u(2088, 12);
        w.push_u(1, 4);
        w.push_u(0, 1);
        w.push_i((12.0 * 600.0) as i32, 18);
        w.push_i((56.0 * 600.0) as i32, 17);
        w.push_i((11.0 * 600.0) as i32, 18);
        w.push_i((55.0 * 600.0) as i32, 17);
        w.push_u(0, 1); // geographic
        w.push_u(1, 1); // 12.5 kHz A
        w.push_u(0, 1); // 25 kHz B
        w.push_u(3, 3);
        w.push_u(0, 23);
        assert_eq!(w.bits.len(), 168);
        let m = parse_payload(&w.bits).unwrap();
        assert!(
            m.summary.contains("channel management area"),
            "{}",
            m.summary
        );
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Channel A").map(String::as_str), Some("2087"));
        assert_eq!(fields.get("Power").map(String::as_str), Some("low"));
        assert_eq!(
            fields.get("Bandwidth A").map(String::as_str),
            Some("12.5 kHz")
        );
        assert_eq!(
            fields.get("Bandwidth B").map(String::as_str),
            Some("25 kHz")
        );
        assert_eq!(fields.get("Zone size").map(String::as_str), Some("3"));
        // Addressed variant with two destination MMSIs.
        let mut w = BitWriter::new();
        w.push_u(22, 6);
        w.push_u(0, 2);
        w.push_u(211_000_022, 30);
        w.push_u(0, 2);
        w.push_u(2087, 12);
        w.push_u(2088, 12);
        w.push_u(1, 4);
        w.push_u(0, 1);
        w.push_u(211_111_111, 30);
        w.push_u(0, 5);
        w.push_u(211_222_222, 30);
        w.push_u(0, 5);
        w.push_u(1, 1); // addressed
        w.push_u(0, 1);
        w.push_u(0, 1);
        w.push_u(0, 3);
        w.push_u(0, 23);
        assert_eq!(w.bits.len(), 168);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("211111111/211222222"), "{}", m.summary);

        // Type 25 single-slot binary broadcast with application id.
        let mut w = BitWriter::new();
        w.push_u(25, 6);
        w.push_u(0, 2);
        w.push_u(211_000_025, 30);
        w.push_u(0, 1); // broadcast
        w.push_u(1, 1); // app id
        w.push_u(1, 10);
        w.push_u(0, 6);
        w.push_u(0xCAFE, 16);
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("single slot binary 1/0"));
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Data (hex)").map(String::as_str), Some("CAFE"));

        // Type 26 multi-slot binary with SOTDMA time-out + UTC.
        let mut w = BitWriter::new();
        w.push_u(26, 6);
        w.push_u(0, 2);
        w.push_u(211_000_026, 30);
        w.push_u(1, 1); // addressed
        w.push_u(0, 1); // no app id
        w.push_u(211_777_777, 30);
        w.push_u(0xABCD, 16); // payload
        w.push_u(0, 1); // comm state SOTDMA
        w.push_u(0, 2); // sync
        w.push_u(1, 3); // timeout=1 (UTC)
        w.push_u(14, 5);
        w.push_u(25, 7);
        w.push_u(0, 2);
        assert_eq!(w.bits.len(), 106);
        let m = parse_payload(&w.bits).unwrap();
        assert_eq!(m.msg_type, 26);
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("UTC").map(String::as_str), Some("14:25"));
        assert_eq!(fields.get("Data (hex)").map(String::as_str), Some("ABCD"));

        // Type 23 group assignment.
        let mut w = BitWriter::new();
        w.push_u(23, 6);
        w.push_u(0, 2);
        w.push_u(211_000_023, 30);
        w.push_u(0, 2);
        w.push_i((12.0 * 600.0) as i32, 18);
        w.push_i((56.0 * 600.0) as i32, 17);
        w.push_i((11.0 * 600.0) as i32, 18);
        w.push_i((55.0 * 600.0) as i32, 17);
        w.push_u(2, 4);
        w.push_u(70, 8);
        w.push_u(0, 22); // spare
        w.push_u(1, 2); // Tx/Rx mode
        w.push_u(5, 4); // reporting interval
        w.push_u(0, 4); // quiet time
        w.push_u(0, 6); // spare
        let m = parse_payload(&w.bits).unwrap();
        assert!(m.summary.contains("group assignment"));
        assert!(m.summary.contains("56.0000"));
    }

    #[test]
    fn parses_ais_meteo_and_route_fis() {
        let make = |fi: u32, total: usize| {
            let mut w = BitWriter::new();
            w.push_u(8, 6);
            w.push_u(0, 2);
            w.push_u(123_456_789, 30);
            w.push_u(0, 2);
            w.push_u(1, 10);
            w.push_u(fi, 6);
            while w.bits.len() < total {
                w.push_u(0, 1);
            }
            w
        };
        let m = parse_payload(&make(21, 360).bits).unwrap();
        assert!(m.summary.contains("weather report"), "{}", m.summary);
        let m = parse_payload(&make(24, 360).bits).unwrap();
        assert!(m.summary.contains("extended ship data"), "{}", m.summary);
        let fields24: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields24.get("SOLAS status").map(String::as_str),
            Some("00000000000000000000000000")
        );
        let m = parse_payload(&make(27, 172).bits).unwrap();
        assert!(
            m.summary.contains("route information, 1 waypoints"),
            "{}",
            m.summary
        );
        let m = parse_payload(&make(31, 360).bits).unwrap();
        assert!(m.summary.contains("met/hydro report"), "{}", m.summary);
        let fields31: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert!(fields31.contains_key("Surface current"));
        assert!(fields31.contains_key("Dew point"));
        assert!(fields31.contains_key("Precipitation"));

        let m11 = parse_payload(&make(11, 352).bits).unwrap();
        assert!(m11.summary.contains("met/hydro: wind"), "{}", m11.summary);
        let fields11: std::collections::HashMap<_, _> = m11.fields.iter().cloned().collect();
        assert!(fields11.contains_key("Surface current"));
        assert!(fields11.contains_key("Current 2"));
        assert!(fields11.contains_key("Current 3"));
        assert!(fields11.contains_key("Precipitation"));
        assert!(fields11.contains_key("Ice"));

        // FI=21 WMO sub-type (type bit set at bit 56, remaining fields zero).
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(123_456_789, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(21, 6);
        w.push_u(1, 1);
        while w.bits.len() < 360 {
            w.push_u(0, 1);
        }
        let wmo = parse_payload(&w.bits).unwrap();
        assert!(wmo.summary.contains("WMO weather observation"));
        let wmo_fields: std::collections::HashMap<_, _> = wmo.fields.iter().cloned().collect();
        assert!(wmo_fields.contains_key("Cloud"));
        assert!(wmo_fields.contains_key("Swell"));
        assert!(wmo_fields.contains_key("Ice"));
        assert!(wmo_fields.contains_key("Visibility"));
    }

    #[test]
    fn decodes_fi21_and_fi31_weather_field_values() {
        // FI=21 non-WMO variant.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_000_021, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(21, 6);
        w.push_u(0, 1); // non-WMO
        w.push_text("SHIP WEATHER", 20);
        w.push_i((10.0 * 60_000.0) as i32, 25); // 10 E
        w.push_i((55.0 * 60_000.0) as i32, 24); // 55 N
        w.push_u(18, 5);
        w.push_u(12, 5);
        w.push_u(34, 6);
        w.push_u(2, 4); // weather
        w.push_u(1, 1); // visibility greater than
        w.push_u(123, 7); // 12.3 nm
        w.push_u(65, 7);
        w.push_u(12, 7);
        w.push_u(270, 9);
        w.push_u(213, 9); // 1013 hPa
        w.push_u(1, 4);
        w.push_i(250, 11); // 25.0 C
        w.push_u(250, 10); // (250/10)-10 = 15.0 C
        w.push_u(8, 6);
        w.push_u(15, 8); // 1.5 m
        w.push_u(180, 9);
        w.push_u(20, 8); // 2.0 m
        w.push_u(200, 9);
        w.push_u(10, 6);
        w.push_u(0, 3);
        assert_eq!(w.bits.len(), 360);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Visibility").map(String::as_str),
            Some(">12.3 nm")
        );
        assert_eq!(
            fields.get("Pressure").map(String::as_str),
            Some("1013 hPa (trend 1)")
        );
        assert_eq!(fields.get("Air temp").map(String::as_str), Some("25.0 °C"));
        assert_eq!(
            fields.get("Water temp").map(String::as_str),
            Some("15.0 °C")
        );
        assert_eq!(
            fields.get("Wave").map(String::as_str),
            Some("1.5 m / 8 s 180°")
        );
        assert_eq!(
            fields.get("Swell").map(String::as_str),
            Some("2.0 m / 10 s 200°")
        );
        let (lat, lon) = m.position.expect("non-WMO position");
        assert!((lat - 55.0).abs() < 1e-4 && (lon - 10.0).abs() < 1e-4);

        // FI=21 WMO variant.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_000_021, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(21, 6);
        w.push_u(1, 1); // WMO
        w.push_u(19000, 16); // (19000/100)-180 = 10 E
        w.push_u(14500, 15); // (14500/100)-90 = 55 N
        w.push_u(12, 4); // month
        w.push_u(18, 6); // day
        w.push_u(9, 5); // hour
        w.push_u(3, 3); // minute 30
        w.push_u(0, 7); // COG
        w.push_u(0, 5); // SOG
        w.push_u(0, 7); // heading
        w.push_u(10130, 11); // 1013.0 hPa
        w.push_u(500, 10); // rel pressure 0
        w.push_u(0, 4); // trend
        w.push_u(0, 7); // wind dir
        w.push_u(0, 8); // wind speed
        w.push_u(0, 7); // rel dir
        w.push_u(0, 8); // rel speed
        w.push_u(0, 8); // gust
        w.push_u(0, 7); // gust dir
        w.push_u(1000, 10); // 223 + 100 K = 50 C? -> 100.0 + 223 - 273.15 = 49.85 C
        w.push_u(50, 7); // humidity
        w.push_u(500, 9); // 50.0 + 268 - 273.15 = 44.85 C
        w.push_u(0, 6); // visibility
        w.push_u(0, 9); // weather
        w.push_u(0, 5);
        w.push_u(0, 5);
        w.push_u(0, 4);
        w.push_u(0, 4);
        w.push_u(0, 6);
        w.push_u(0, 6);
        w.push_u(0, 6);
        w.push_u(0, 7);
        w.push_u(0, 5);
        w.push_u(0, 6);
        w.push_u(0, 6);
        w.push_u(0, 5);
        w.push_u(0, 6);
        w.push_u(0, 6);
        w.push_u(0, 5);
        w.push_u(0, 6);
        w.push_u(0, 7);
        w.push_u(0, 3);
        w.push_u(0, 3);
        w.push_u(0, 5);
        w.push_u(0, 4);
        w.push_u(0, 5);
        w.push_u(0, 5);
        w.push_u(0, 4);
        assert_eq!(w.bits.len(), 360);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        let (lat, lon) = m.position.expect("WMO position");
        assert!((lat - 55.0).abs() < 1e-4, "lat {lat}");
        assert!((lon - 10.0).abs() < 1e-4, "lon {lon}");
        assert_eq!(fields.get("UTC").map(String::as_str), Some("12-18 09:30"));
        assert_eq!(fields.get("Air temp").map(String::as_str), Some("49.9 °C"));
        assert_eq!(
            fields.get("Water temp").map(String::as_str),
            Some("44.9 °C")
        );

        // FI=31 met/hydro values and offsets.
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_000_031, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(31, 6);
        w.push_i((10.0 * 60_000.0) as i32, 25);
        w.push_i((55.0 * 60_000.0) as i32, 24);
        w.push_u(1, 1); // accuracy
        w.push_u(18, 5);
        w.push_u(12, 5);
        w.push_u(30, 6);
        w.push_u(12, 7);
        w.push_u(20, 7);
        w.push_u(270, 9);
        w.push_u(280, 9);
        w.push_i(250, 11); // 25.0 C
        w.push_u(65, 7);
        w.push_i(150, 10); // 15.0 C
        w.push_u(1013 - 800, 9); // 1013 hPa
        w.push_u(1, 2);
        w.push_u(1, 1); // visibility greater
        w.push_u(123, 7); // 12.3 nm
        w.push_u(1000, 12); // water level 0.00 m
        w.push_u(0, 2);
        w.push_u(100, 8); // 10.0 kn
        w.push_u(90, 9);
        w.push_u(0, 8);
        w.push_u(0, 9);
        w.push_u(0, 5);
        w.push_u(0, 8);
        w.push_u(0, 9);
        w.push_u(0, 5);
        w.push_u(15, 8); // wave 1.5 m
        w.push_u(8, 6); // period
        w.push_u(180, 9); // direction
        w.push_u(20, 8); // swell 2.0 m
        w.push_u(10, 6); // swell period
        w.push_u(200, 9); // swell direction
        w.push_u(2, 4); // sea state
        w.push_i(150, 10); // 15.0 C
        w.push_u(1, 3); // precipitation
        w.push_u(350, 9); // 35.0 ‰
        w.push_u(1, 2); // ice
        w.push_u(0, 10);
        assert_eq!(w.bits.len(), 360);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Pressure").map(String::as_str),
            Some("1013.00 hPa (trend 1)")
        );
        assert_eq!(
            fields.get("Visibility").map(String::as_str),
            Some(">12.3 nm")
        );
        assert_eq!(
            fields.get("Wave").map(String::as_str),
            Some("1.5 m / 8 s 180°")
        );
        assert_eq!(fields.get("Swell").map(String::as_str), Some("2.0 m 200°"));
    }

    #[test]
    fn decodes_fi11_met_hydro_values() {
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_000_011, 30);
        w.push_u(0, 2);
        w.push_u(1, 10);
        w.push_u(11, 6);
        w.push_i((55.0 * 60_000.0) as i32, 24);
        w.push_i((10.0 * 60_000.0) as i32, 25);
        w.push_u(18, 5);
        w.push_u(12, 5);
        w.push_u(30, 6);
        w.push_u(15, 7);
        w.push_u(25, 7);
        w.push_u(270, 9);
        w.push_u(280, 9);
        w.push_u(850, 11); // (850/10)-60 = 25.0 C
        w.push_u(60, 7);
        w.push_u(300, 10); // (300/10)-20 = 10.0 C
        w.push_u(213, 9); // 1013 hPa
        w.push_u(1, 2);
        w.push_u(125, 8); // 12.5 nm
        w.push_u(115, 9); // 1.5 m
        w.push_u(0, 2);
        w.push_u(100, 8); // 10.0 kn
        w.push_u(90, 9);
        w.push_u(50, 8); // 5.0 kn
        w.push_u(180, 9);
        w.push_u(12, 5); // 1.2 m depth
        w.push_u(25, 8); // 2.5 kn
        w.push_u(270, 9);
        w.push_u(8, 5); // 0.8 m depth
        w.push_u(15, 8); // wave 1.5 m
        w.push_u(8, 6);
        w.push_u(200, 9);
        w.push_u(20, 8); // swell 2.0 m
        w.push_u(10, 6);
        w.push_u(210, 9);
        w.push_u(3, 4);
        w.push_u(250, 10); // (250/10)-10 = 15.0 C
        w.push_u(1, 3);
        w.push_u(350, 9); // 35.0 permille
        w.push_u(0, 2);
        w.push_u(0, 6);
        assert_eq!(w.bits.len(), 352);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Pressure").map(String::as_str),
            Some("1013 hPa (trend 1)")
        );
        assert_eq!(
            fields.get("Visibility").map(String::as_str),
            Some("12.5 nm")
        );
        assert_eq!(
            fields.get("Water level").map(String::as_str),
            Some("1.5 m (trend 0)")
        );
        assert_eq!(
            fields.get("Current 2").map(String::as_str),
            Some("5.0 kn 180° depth 1.2 m")
        );
        assert_eq!(
            fields.get("Current 3").map(String::as_str),
            Some("2.5 kn 270° depth 0.8 m")
        );
        assert_eq!(fields.get("Air temp").map(String::as_str), Some("25.0 °C"));
        assert_eq!(fields.get("Dew point").map(String::as_str), Some("10.0 °C"));
        assert_eq!(
            fields.get("Water temp").map(String::as_str),
            Some("15.0 °C")
        );
        assert_eq!(fields.get("Salinity").map(String::as_str), Some("35.0 ‰"));
    }

    #[test]
    fn parses_binary_app_fis_in_types_25_and_26() {
        // Type 25 single-slot with DAC=1 FI=15 air draught 42.5 m.
        let mut w = BitWriter::new();
        w.push_u(25, 6);
        w.push_u(0, 2);
        w.push_u(211_000_025, 30);
        w.push_u(0, 1); // broadcast
        w.push_u(1, 1); // app id present
        w.push_u(1, 10); // DAC 1
        w.push_u(15, 6); // FI 15 air draught
        w.push_u(425, 11);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Air draught").map(String::as_str),
            Some("42.5 m")
        );
        assert!(m.summary.contains("air draught 42.5 m"), "{}", m.summary);

        // Type 26 multi-slot with addressed DAC=1 FI=16 persons on board.
        let mut w = BitWriter::new();
        w.push_u(26, 6);
        w.push_u(0, 2);
        w.push_u(211_000_026, 30);
        w.push_u(1, 1); // addressed
        w.push_u(1, 1); // app id present
        w.push_u(211_777_777, 30);
        w.push_u(1, 10);
        w.push_u(16, 6);
        w.push_u(1234, 13);
        w.push_u(0, 1); // SOTDMA
        w.push_u(0, 2); // sync
        w.push_u(1, 3); // UTC timeout
        w.push_u(10, 5);
        w.push_u(30, 7);
        w.push_u(0, 2);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Persons on board").map(String::as_str),
            Some("1234")
        );
        assert!(m.summary.contains("persons on board 1234"), "{}", m.summary);
        assert_eq!(fields.get("UTC").map(String::as_str), Some("10:30"));

        // Type 6 addressed binary application: FI fields start after the
        // 88-bit header (addressed destination), not at bit 56.
        let mut w = BitWriter::new();
        w.push_u(6, 6);
        w.push_u(0, 2);
        w.push_u(211_000_006, 30);
        w.push_u(1, 2); // sequence
        w.push_u(211_777_777, 30); // destination
        w.push_u(1, 1); // retransmit
        w.push_u(0, 1); // spare
        w.push_u(1, 10); // DAC 1
        w.push_u(15, 6); // FI 15 air draught
        w.push_u(252, 11); // 25.2 m
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Air draught").map(String::as_str),
            Some("25.2 m")
        );
        assert!(m.summary.contains("air draught 25.2 m"), "{}", m.summary);
    }

    #[test]
    fn parses_inland_ais_dac200_fi10() {
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_000_008, 30);
        w.push_u(0, 2);
        w.push_u(200, 10);
        w.push_u(10, 6);
        // ERI number 8 six-bit characters "TEST1234".
        for ch in b"TEST1234" {
            let code = match *ch {
                b'A'..=b'Z' => (*ch - b'@') as u32,
                b'0'..=b'9' => *ch as u32,
                b' ' => 32,
                _ => 63,
            };
            w.push_u(code, 6);
        }
        w.push_u(1350, 13); // 135.0 m
        w.push_u(115, 10); // 11.5 m
        w.push_u(70, 14); // inland ship type
        w.push_u(2, 3); // hazard
        w.push_u(285, 11); // 2.85 m draught
        w.push_u(1, 2); // loaded
        w.push_u(1, 1); // speed quality
        w.push_u(0, 1); // course quality
        w.push_u(1, 1); // heading quality
        w.push_u(0, 8); // spare
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("ERI number").map(String::as_str),
            Some("TEST1234")
        );
        assert_eq!(fields.get("Length").map(String::as_str), Some("135.0 m"));
        assert_eq!(fields.get("Beam").map(String::as_str), Some("11.5 m"));
        assert_eq!(fields.get("Draught").map(String::as_str), Some("2.85 m"));
        assert_eq!(fields.get("Loaded").map(String::as_str), Some("loaded"));
        assert!(m.summary.contains("inland ERI TEST1234"), "{}", m.summary);
    }

    #[test]
    fn parses_class_b_extended_position_fields() {
        let mut w = BitWriter::new();
        w.push_u(19, 6);
        w.push_u(0, 2);
        w.push_u(211_000_019, 30);
        w.push_u(0, 8); // regional reserved
        w.push_u(120, 10); // SOG 12.0 kn
        w.push_u(1, 1); // accuracy
        w.push_i((12.0 * 600_000.0) as i32, 28);
        w.push_i((56.0 * 600_000.0) as i32, 27);
        w.push_u(900, 12); // COG 90.0
        w.push_u(135, 9); // heading
        w.push_u(42, 6); // timestamp
        w.push_u(3, 4); // regional
        // Ship name 20 chars "CLASS B TEST SHIP" padded.
        let name = b"CLASS B TEST SHIP   ";
        for &ch in name {
            let code = if ch == b' ' { 32 } else { (ch - b'@') as u32 };
            w.push_u(code, 6);
        }
        w.push_u(70, 8); // ship type cargo
        w.push_u(100, 9); // to bow
        w.push_u(20, 9); // to stern
        w.push_u(8, 6); // to port
        w.push_u(7, 6); // to starboard
        w.push_u(1, 4); // EPFD GPS
        w.push_u(1, 1); // RAIM
        w.push_u(1, 1); // DTE
        w.push_u(0, 1); // assigned
        w.push_u(0, 4); // spare
        assert_eq!(w.bits.len(), 312);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Ship name").map(String::as_str),
            Some("CLASS B TEST SHIP")
        );
        assert_eq!(fields.get("Heading").map(String::as_str), Some("135°"));
        assert_eq!(fields.get("Timestamp").map(String::as_str), Some("42"));
        assert_eq!(
            fields.get("Dimensions").map(String::as_str),
            Some("100+20 x 8+7 m")
        );
        assert_eq!(fields.get("EPFD").map(String::as_str), Some("1"));
        assert!(m.summary.contains("CLASS B TEST SHIP"));
    }

    #[test]
    fn parses_aton_fields_and_name_extension() {
        let mut w = BitWriter::new();
        w.push_u(21, 6);
        w.push_u(0, 2);
        w.push_u(992_000_021, 30);
        w.push_u(14, 5); // beacon cardinal
        // Full 20-character name followed by a 4-character name extension.
        w.push_text("ABCDEFGHIJKLMNOPQRST", 20);
        w.push_u(1, 1); // accuracy
        w.push_i((5.0 * 600_000.0) as i32, 28);
        w.push_i((52.0 * 600_000.0) as i32, 27);
        w.push_u(10, 9);
        w.push_u(20, 9);
        w.push_u(3, 6);
        w.push_u(4, 6);
        w.push_u(1, 4); // EPFD
        w.push_u(17, 6); // second
        w.push_u(1, 1); // off-position
        w.push_u(0x5A, 8); // regional
        w.push_u(1, 1); // RAIM
        w.push_u(1, 1); // virtual
        w.push_u(0, 1); // assigned
        w.push_u(0, 1); // spare
        w.push_text("UVWX", 4); // 24 bits extension
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Name").map(String::as_str),
            Some("ABCDEFGHIJKLMNOPQRSTUVWX")
        );
        assert_eq!(
            fields.get("Dimensions").map(String::as_str),
            Some("10+20 x 3+4 m")
        );
        assert_eq!(fields.get("EPFD").map(String::as_str), Some("1"));
        assert_eq!(fields.get("Timestamp").map(String::as_str), Some("17"));
        assert_eq!(fields.get("Virtual").map(String::as_str), Some("1"));
        assert!(fields.get("Flags").unwrap().contains("virtual=1"));
        assert!(
            m.summary.contains("ABCDEFGHIJKLMNOPQRSTUVWX"),
            "{}",
            m.summary
        );
    }

    #[test]
    fn parses_long_range_type_27_fields_and_sentinels() {
        let mut w = BitWriter::new();
        w.push_u(27, 6);
        w.push_u(0, 2);
        w.push_u(211_000_027, 30);
        w.push_u(1, 1); // accuracy
        w.push_u(1, 1); // RAIM
        w.push_u(0, 4); // nav status under way
        w.push_i((10.0 * 600.0) as i32, 18);
        w.push_i((55.0 * 600.0) as i32, 17);
        w.push_u(15, 6); // 15 kn
        w.push_u(90, 9); // COG 90
        w.push_u(1, 1); // not GNSS position
        w.push_u(0, 1); // spare
        assert_eq!(w.bits.len(), 96);
        let m = parse_payload(&w.bits).expect("type 27");
        assert_eq!(m.msg_type, 27);
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Position accuracy").map(String::as_str),
            Some("1")
        );
        assert_eq!(fields.get("RAIM").map(String::as_str), Some("1"));
        assert_eq!(fields.get("SOG").map(String::as_str), Some("15 kn"));
        assert_eq!(fields.get("COG").map(String::as_str), Some("90°"));
        assert_eq!(
            fields.get("GNSS position").map(String::as_str),
            Some("not GNSS")
        );
        let (lat, lon) = m.position.expect("position");
        assert!((lat - 55.0).abs() < 1e-3 && (lon - 10.0).abs() < 1e-3);

        // 63/511 are the not-available sentinels.
        let mut w = BitWriter::new();
        w.push_u(27, 6);
        w.push_u(0, 2);
        w.push_u(211_000_027, 30);
        w.push_u(0, 1);
        w.push_u(0, 1);
        w.push_u(0, 4);
        w.push_i((10.0 * 600.0) as i32, 18);
        w.push_i((55.0 * 600.0) as i32, 17);
        w.push_u(63, 6);
        w.push_u(511, 9);
        w.push_u(0, 1);
        w.push_u(0, 1);
        let m = parse_payload(&w.bits).expect("type 27 sentinels");
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("SOG").map(String::as_str), Some("n/a"));
        assert_eq!(fields.get("COG").map(String::as_str), Some("n/a"));
    }

    #[test]
    fn parses_base_station_raim_and_radio_bits() {
        let mut w = BitWriter::new();
        w.push_u(4, 6);
        w.push_u(0, 2);
        w.push_u(211_000_004, 30);
        w.push_u(2026, 14);
        w.push_u(12, 4);
        w.push_u(18, 5);
        w.push_u(12, 5);
        w.push_u(34, 6);
        w.push_u(56, 6);
        w.push_u(1, 1); // accuracy
        w.push_i((10.0 * 600_000.0) as i32, 28);
        w.push_i((55.0 * 600_000.0) as i32, 27);
        w.push_u(1, 4); // EPFD
        w.push_u(0x3FF, 10); // spare must be ignored
        w.push_u(1, 1); // RAIM
        w.push_u(0x12345, 19); // SOTDMA radio status
        assert_eq!(w.bits.len(), 168);
        let m = parse_payload(&w.bits).expect("type 4");
        assert_eq!(m.msg_type, 4);
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Flags").map(String::as_str), Some("RAIM=1"));
        assert_eq!(
            fields.get("Radio status").map(String::as_str),
            Some("74565")
        );
        assert!(
            fields
                .get("UTC")
                .unwrap()
                .starts_with("2026-12-18 12:34:56")
        );

        // Zero/not-available date/time fields display as n/a.
        let mut w = BitWriter::new();
        w.push_u(4, 6);
        w.push_u(0, 2);
        w.push_u(211_000_004, 30);
        w.push_u(0, 14);
        w.push_u(0, 4);
        w.push_u(0, 5);
        w.push_u(0, 5);
        w.push_u(0, 6);
        w.push_u(0, 6);
        w.push_u(0, 1);
        w.push_i(0, 28);
        w.push_i(0, 27);
        w.push_u(0, 4);
        w.push_u(0, 10);
        w.push_u(0, 1);
        w.push_u(0, 19);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("UTC").map(String::as_str), Some("n/a"));
    }

    #[test]
    fn parses_type_24_auxiliary_craft_mothership_mmsi() {
        let mut w = BitWriter::new();
        w.push_u(24, 6);
        w.push_u(0, 2);
        w.push_u(981_234_567, 30); // auxiliary craft MMSI
        w.push_u(1, 2); // part B
        w.push_u(37, 8);
        w.push_text("ABC", 3);
        w.push_u(1, 4);
        w.push_u(0x1234, 20);
        w.push_text("AUX1234", 7);
        w.push_u(123_456_789, 30); // mothership MMSI
        w.push_u(0, 6);
        assert_eq!(w.bits.len(), 168);
        let m = parse_payload(&w.bits).expect("type 24 auxiliary");
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Mothership MMSI").map(String::as_str),
            Some("123456789")
        );
        assert!(!fields.contains_key("Dimensions"));
    }

    #[test]
    fn parses_interrogation_and_assignment_layouts() {
        // Type 15 with two destinations (160 bits).
        let mut w = BitWriter::new();
        w.push_u(15, 6);
        w.push_u(0, 2);
        w.push_u(211_000_015, 30);
        w.push_u(0, 2); // spare
        w.push_u(111_111_111, 30);
        w.push_u(5, 6);
        w.push_u(100, 12);
        w.push_u(0, 2); // spare
        w.push_u(18, 6); // second type for destination 1
        w.push_u(200, 12);
        w.push_u(0, 2); // spare
        w.push_u(222_222_222, 30);
        w.push_u(14, 6);
        w.push_u(300, 12);
        w.push_u(0, 2); // spare
        assert_eq!(w.bits.len(), 160);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Destination 1").map(String::as_str),
            Some("111111111")
        );
        assert_eq!(
            fields.get("Requested type 1").map(String::as_str),
            Some("5")
        );
        assert_eq!(
            fields.get("Requested type 1b").map(String::as_str),
            Some("18")
        );
        assert_eq!(
            fields.get("Slot offset 1b").map(String::as_str),
            Some("200")
        );
        assert_eq!(
            fields.get("Destination 2").map(String::as_str),
            Some("222222222")
        );
        assert_eq!(
            fields.get("Requested type 2").map(String::as_str),
            Some("14")
        );
        assert_eq!(fields.get("Slot offset 2").map(String::as_str), Some("300"));

        // Type 16 two-station assignment (144 bits).
        let mut w = BitWriter::new();
        w.push_u(16, 6);
        w.push_u(0, 2);
        w.push_u(211_000_016, 30);
        w.push_u(0, 2);
        w.push_u(111_111_111, 30);
        w.push_u(120, 12);
        w.push_u(15, 10);
        w.push_u(222_222_222, 30);
        w.push_u(240, 12);
        w.push_u(25, 10);
        assert_eq!(w.bits.len(), 144);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Destination A").map(String::as_str),
            Some("111111111")
        );
        assert_eq!(fields.get("Offset A").map(String::as_str), Some("120"));
        assert_eq!(fields.get("Increment A").map(String::as_str), Some("15"));
        assert_eq!(
            fields.get("Destination B").map(String::as_str),
            Some("222222222")
        );
        assert_eq!(fields.get("Offset B").map(String::as_str), Some("240"));
        assert_eq!(fields.get("Increment B").map(String::as_str), Some("25"));
    }

    #[test]
    fn parses_group_assignment_and_static_data_b() {
        // Type 23 group assignment (160 bits).
        let mut w = BitWriter::new();
        w.push_u(23, 6);
        w.push_u(0, 2);
        w.push_u(211_000_023, 30);
        w.push_u(0, 2);
        w.push_i((12.0 * 600.0) as i32, 18);
        w.push_i((56.0 * 600.0) as i32, 17);
        w.push_i((11.0 * 600.0) as i32, 18);
        w.push_i((55.0 * 600.0) as i32, 17);
        w.push_u(2, 4); // station type
        w.push_u(70, 8); // ship type
        w.push_u(0, 22); // spare
        w.push_u(1, 2); // Tx/Rx mode
        w.push_u(9, 4); // reporting interval
        w.push_u(5, 4); // quiet time
        w.push_u(0, 6); // spare
        assert_eq!(w.bits.len(), 160);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Tx/Rx mode").map(String::as_str), Some("1"));
        assert_eq!(
            fields.get("Reporting interval").map(String::as_str),
            Some("9")
        );
        assert_eq!(fields.get("Quiet time").map(String::as_str), Some("5"));

        // Type 24 Part B with dimensions.
        let mut w = BitWriter::new();
        w.push_u(24, 6);
        w.push_u(0, 2);
        w.push_u(211_000_024, 30);
        w.push_u(1, 2); // part B
        w.push_u(70, 8); // ship type
        w.push_text("ABC", 3); // vendor
        w.push_u(9, 4); // model
        w.push_u(0x12345, 20); // serial
        w.push_text("CALL123", 7);
        w.push_u(25, 9);
        w.push_u(10, 9);
        w.push_u(4, 6);
        w.push_u(5, 6);
        w.push_u(0, 6); // spare
        assert_eq!(w.bits.len(), 168);
        let m = parse_payload(&w.bits).unwrap();
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Vendor").map(String::as_str), Some("ABC"));
        assert_eq!(fields.get("Model").map(String::as_str), Some("9"));
        assert_eq!(fields.get("Serial").map(String::as_str), Some("74565"));
        assert_eq!(fields.get("Callsign").map(String::as_str), Some("CALL123"));
        assert_eq!(
            fields.get("Dimensions").map(String::as_str),
            Some("25+10 x 4+5 m")
        );

        // Part numbers 2 and 3 are not valid and are rejected.
        let mut w = BitWriter::new();
        w.push_u(24, 6);
        w.push_u(0, 2);
        w.push_u(211_000_024, 30);
        w.push_u(2, 2);
        while w.bits.len() < 168 {
            w.push_u(0, 1);
        }
        assert!(parse_payload(&w.bits).is_none());
    }

    #[test]
    fn decodes_non_byte_aligned_frame_and_repeated_bursts() {
        // Type 8 payload of 179 bits (not a byte multiple).
        let mut w = BitWriter::new();
        w.push_u(8, 6);
        w.push_u(0, 2);
        w.push_u(211_000_008, 30);
        w.push_u(0, 2);
        w.push_u(0, 10); // DAC
        w.push_u(1, 6); // FI
        for i in 0..123 {
            w.push_u(u32::from(i % 3 == 0), 1);
        }
        assert_eq!(w.bits.len(), 179);
        let audio = modulate(&frame_bits(&w.bits), 48_000.0);
        let messages = decode_ais(&audio, 48_000.0, &AisConfig::default());
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].msg_type, 8);
        assert_eq!(messages[0].payload.len(), 179);

        // Same byte-aligned message twice, 2 s apart: both must be kept.
        let mut w = BitWriter::new();
        w.push_u(14, 6);
        w.push_u(0, 2);
        w.push_u(211_000_014, 30);
        w.push_u(0, 2);
        w.push_text("REPEATED AIS", 12);
        let one = modulate(&frame_bits(&w.bits), 48_000.0);
        let mut both = one.clone();
        both.extend(std::iter::repeat_n(0.0f32, 96_000));
        both.extend_from_slice(&one);
        let messages = decode_ais(&both, 48_000.0, &AisConfig::default());
        assert_eq!(messages.len(), 2, "{messages:?}");
        assert!(messages[1].time_s - messages[0].time_s > 1.5);
    }

    #[test]
    fn type9_altitude_4095_is_not_unknown() {
        let mut w = BitWriter::new();
        w.push_u(9, 6);
        w.push_u(0, 2);
        w.push_u(211_000_009, 30);
        w.push_u(4095, 12);
        while w.bits.len() < 168 {
            w.push_u(0, 1);
        }
        let m = parse_payload(&w.bits).expect("type 9");
        let fields: std::collections::HashMap<_, _> = m.fields.iter().cloned().collect();
        assert_eq!(fields.get("Altitude").map(String::as_str), Some(">=4095 m"));
        assert!(m.summary.contains(">=4095 m"), "{}", m.summary);
    }

    #[test]
    fn bitwise_crc_matches_byte_crc_on_aligned_frames() {
        let data = b"0123456789ABCDEF";
        let mut bits = Vec::new();
        for &byte in data {
            for i in 0..8 {
                bits.push((byte >> i) & 1 != 0);
            }
        }
        let fcs = crate::crc::crc16_x25(data);
        assert_eq!(crc16_x25_bits(&bits), fcs);
        for i in 0..16 {
            bits.push((fcs >> i) & 1 != 0);
        }
        assert_eq!(crc16_x25_bits(&bits), CRC_RESIDUE);
    }

    #[test]
    fn rejects_bad_crc() {
        let mut w = BitWriter::new();
        w.push_u(1, 6);
        w.push_u(0, 2);
        w.push_u(123_456_789, 30);
        w.push_u(0, 130);
        let mut bits = w.bits.clone();
        bits[50] = !bits[50];
        let audio = modulate(&frame_bits(&bits), 48_000.0);
        // frame_bits computed the CRC after flipping, so corrupt it again
        // after framing by flipping one payload bit in the wire stream.
        let mut framed = frame_bits(&w.bits);
        framed[80] = !framed[80];
        let corrupted = modulate(&framed, 48_000.0);
        assert!(decode_ais(&corrupted, 48_000.0, &AisConfig::default()).is_empty());
        let _ = audio;
    }

    #[test]
    fn default_config_uses_phase_bank() {
        assert_eq!(AisConfig::default().phases, 8);
    }
}
