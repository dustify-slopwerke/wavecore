//! ADS-B / Mode S extended squitter decoder for complex baseband IQ.
//!
//! Mode S at 1090 MHz is 1 Mbit/s pulse-position modulation: a preamble of
//! four 0.5 µs pulses at 0, 1, 3.5 and 4.5 µs precedes 56- or 112-bit frames
//! (each bit is a high/low or low/high chip pair).  Extended squitter frames
//! (DF17/DF18, 112 bits) carry the ICAO address, a 56-bit ME field and a
//! CRC-24 (polynomial 0x1FFF409) that reduces to zero over the full frame.
//! This module detects preambles from the IQ envelope, slices PPM bits,
//! validates the CRC and parses identification, airborne/surface CPR
//! position (even/odd global decode), velocity and status fields.

use std::collections::HashMap;

pub const ICAO_CHARSET: &[u8; 64] =
    b"#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######";

#[derive(Clone, Debug, Default)]
pub struct AdsbMessage {
    pub time_s: f64,
    pub df: u8,
    pub icao: u32,
    pub callsign: Option<String>,
    pub position: Option<(f64, f64)>,
    pub altitude_ft: Option<i32>,
    pub ground_speed_kt: Option<f64>,
    pub track_deg: Option<f64>,
    pub vertical_rate_fpm: Option<i32>,
    pub type_code: Option<u8>,
    pub summary: String,
    pub fields: Vec<(String, String)>,
    pub raw: Vec<u8>,
}

#[derive(Clone, Copy)]
struct CprRecord {
    lat_cpr: u32,
    lon_cpr: u32,
    time_s: f64,
    surface: bool,
}

#[derive(Clone, Default)]
struct CprPair {
    even: Option<CprRecord>,
    odd: Option<CprRecord>,
}

/// Cross-message ADS-B state: per-aircraft CPR even/odd pairs and callsigns.
#[derive(Clone, Default)]
pub struct AdsbState {
    cpr: HashMap<u32, CprPair>,
    callsigns: HashMap<u32, String>,
    reference: Option<(f64, f64)>,
}

impl AdsbState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the receiver/reference location used to resolve the ambiguous
    /// surface-CPR latitude hemisphere and longitude quadrant.
    pub fn set_reference(&mut self, lat: f64, lon: f64) {
        if lat.is_finite() && lon.is_finite() && (-90.0..=90.0).contains(&lat) {
            self.reference = Some((lat, lon));
        }
    }

    /// Create fresh state with a reference location for surface CPR decoding.
    pub fn with_reference(lat: f64, lon: f64) -> Self {
        let mut state = Self::new();
        state.set_reference(lat, lon);
        state
    }
}

fn cpr_nl(lat: f64) -> i32 {
    let lat = lat.abs();
    if lat >= 87.0 {
        return 1;
    }
    let cos_lat = (lat.to_radians()).cos();
    let a = 1.0 - (1.0 - (std::f64::consts::PI / 30.0).cos()) / (cos_lat * cos_lat);
    if a <= -1.0 || a >= 1.0 || !a.is_finite() {
        return 1;
    }
    let value = (2.0 * std::f64::consts::PI / a.acos()).floor() as i32;
    value.clamp(1, 59)
}

fn cpr_mod(value: i64, modulus: i64) -> i64 {
    ((value % modulus) + modulus) % modulus
}

/// Resolve a surface-CPR latitude (0..90) to the hemisphere nearest the
/// reference latitude, per dump1090's `decodeCPRsurface` (DO-260B A.1.7.4).
fn cpr_surface_lat(rlat: f64, reflat: f64) -> f64 {
    if rlat == 0.0 {
        if reflat < -45.0 {
            -90.0
        } else if reflat > 45.0 {
            90.0
        } else {
            0.0
        }
    } else if rlat - reflat > 45.0 {
        rlat - 90.0
    } else {
        rlat
    }
}

/// Global CPR decode for airborne or surface position.
///
/// Surface CPR encodes latitude modulo 90 and longitude modulo 90, so a
/// reference location is needed to choose the hemisphere and the correct
/// 90-degree longitude quadrant. Without a reference the northern/0..90
/// solution is returned (legacy ambiguous fallback).
fn cpr_global(
    even: CprRecord,
    odd: CprRecord,
    latest_odd: bool,
    reference: Option<(f64, f64)>,
) -> Option<(f64, f64)> {
    if even.surface != odd.surface {
        return None;
    }
    let surface = even.surface;
    let dlat_even = if surface { 90.0 / 60.0 } else { 360.0 / 60.0 };
    let dlat_odd = if surface { 90.0 / 59.0 } else { 360.0 / 59.0 };
    let lat_even = even.lat_cpr as f64 / 131072.0;
    let lat_odd = odd.lat_cpr as f64 / 131072.0;
    let j = (59.0 * lat_even - 60.0 * lat_odd + 0.5).floor() as i64;
    let mut rlat_even = dlat_even * (cpr_mod(j, 60) as f64 + lat_even);
    let mut rlat_odd = dlat_odd * (cpr_mod(j, 59) as f64 + lat_odd);
    let mut surface_quadrant_ref = None;
    if surface {
        if let Some((reflat, reflon)) = reference {
            rlat_even = cpr_surface_lat(rlat_even, reflat);
            rlat_odd = cpr_surface_lat(rlat_odd, reflat);
            surface_quadrant_ref = Some(reflon);
        } else {
            rlat_even = rlat_even.rem_euclid(90.0);
            rlat_odd = rlat_odd.rem_euclid(90.0);
        }
    } else {
        if rlat_even >= 270.0 {
            rlat_even -= 360.0;
        }
        if rlat_odd >= 270.0 {
            rlat_odd -= 360.0;
        }
    }
    if !(-90.0..=90.0).contains(&rlat_even) || !(-90.0..=90.0).contains(&rlat_odd) {
        return None;
    }
    let lat = if latest_odd { rlat_odd } else { rlat_even };
    // Reject pairs that straddle a CPR latitude zone boundary.
    if cpr_nl(rlat_even) != cpr_nl(rlat_odd) {
        return None;
    }
    let nl = cpr_nl(lat);
    let ni = (nl - i32::from(latest_odd)).max(1);
    let dlon = if surface { 90.0 } else { 360.0 } / ni as f64;
    let lon_even = even.lon_cpr as f64 / 131072.0;
    let lon_odd = odd.lon_cpr as f64 / 131072.0;
    let m = ((lon_even * (nl - 1) as f64 - lon_odd * nl as f64) + 0.5).floor() as i64;
    let lon_part = if latest_odd { lon_odd } else { lon_even };
    let mut lon = dlon * (cpr_mod(m, ni as i64) as f64 + lon_part);
    if surface {
        if let Some(reflon) = surface_quadrant_ref {
            // Pick the 90-degree quadrant nearest the reference longitude.
            lon += ((reflon - lon + 45.0) / 90.0).floor() * 90.0;
            lon = (lon + 180.0).rem_euclid(360.0) - 180.0;
        } else {
            lon = lon.rem_euclid(90.0);
        }
    } else if lon > 180.0 {
        lon -= 360.0;
    }
    Some((lat, lon))
}

/// Mode S CRC-24 over a full frame; returns true when the remainder is zero.
pub fn modes_crc_ok(bits: &[bool]) -> bool {
    let mut crc: u32 = 0;
    for &bit in bits {
        crc = (crc << 1) | u32::from(bit);
        if crc & 0x100_0000 != 0 {
            crc ^= 0x1FF_F409;
        }
    }
    crc & 0xFF_FFFF == 0
}

fn bits_to_bytes(bits: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &bit) in bits.iter().enumerate() {
        if bit {
            out[i / 8] |= 0x80 >> (i % 8);
        }
    }
    out
}

fn bytes_to_bits(bytes: &[u8], len_bits: usize) -> Vec<bool> {
    let mut bits = Vec::with_capacity(len_bits);
    for i in 0..len_bits {
        let byte = bytes.get(i / 8).copied().unwrap_or(0);
        bits.push((byte >> (7 - (i % 8))) & 1 != 0);
    }
    bits
}

fn bits_u32(bits: &[bool], start: usize, len: usize) -> u32 {
    let mut value = 0u32;
    for &bit in bits.iter().skip(start).take(len) {
        value = (value << 1) | u32::from(bit);
    }
    value
}

fn decode_callsign(bits: &[bool], start: usize) -> String {
    let mut out = String::new();
    for i in 0..8 {
        let value = bits_u32(bits, start + i * 6, 6) as usize;
        out.push(ICAO_CHARSET[value] as char);
    }
    out.trim().to_owned()
}

fn decode_altitude(code: u32) -> Option<i32> {
    if code == 0 {
        return None;
    }
    if code & 0x10 != 0 {
        // Q=1: 25 ft increments.
        let n = ((code & 0x0FE0) >> 1) | (code & 0x000F);
        Some(n as i32 * 25 - 1000)
    } else {
        None
    }
}

fn decode_movement(movement: u32) -> f64 {
    match movement {
        0 | 125..=127 => 0.0,
        1 => 0.0,
        2 => 0.0625,
        3..=8 => 0.125 + (movement as f64 - 3.0 + 0.5) * 0.875 / 6.0,
        9..=12 => 1.0 + (movement as f64 - 9.0 + 0.5) * 0.25,
        13..=38 => 2.0 + (movement as f64 - 13.0 + 0.5) * 0.5,
        39..=93 => 15.0 + (movement as f64 - 39.0 + 0.5),
        94..=108 => 70.0 + (movement as f64 - 94.0 + 0.5) * 2.0,
        109..=123 => 100.0 + (movement as f64 - 109.0 + 0.5) * 5.0,
        124 => 180.0,
        _ => 0.0,
    }
}

fn decode_id13(id: u32) -> u16 {
    let mut g: u16 = 0;
    if id & 0x1000 != 0 {
        g |= 0x0010;
    }
    if id & 0x0800 != 0 {
        g |= 0x1000;
    }
    if id & 0x0400 != 0 {
        g |= 0x0020;
    }
    if id & 0x0200 != 0 {
        g |= 0x2000;
    }
    if id & 0x0100 != 0 {
        g |= 0x0040;
    }
    if id & 0x0080 != 0 {
        g |= 0x4000;
    }
    if id & 0x0020 != 0 {
        g |= 0x0100;
    }
    if id & 0x0010 != 0 {
        g |= 0x0001;
    }
    if id & 0x0008 != 0 {
        g |= 0x0200;
    }
    if id & 0x0004 != 0 {
        g |= 0x0002;
    }
    if id & 0x0002 != 0 {
        g |= 0x0400;
    }
    if id & 0x0001 != 0 {
        g |= 0x0004;
    }
    g
}

/// Parse a DF17/DF18 extended squitter frame (14 bytes) into a message.
pub fn parse_frame(bytes: &[u8], state: &mut AdsbState, time_s: f64) -> Option<AdsbMessage> {
    if bytes.len() < 14 {
        return None;
    }
    let bits = bytes_to_bits(bytes, 112);
    let df = bits_u32(&bits, 0, 5) as u8;
    if !matches!(df, 17 | 18) {
        return None;
    }
    if !modes_crc_ok(&bits) {
        return None;
    }
    let icao = bits_u32(&bits, 8, 24);
    let me = &bits[32..88];
    let tc = bits_u32(me, 0, 5) as u8;
    let mut message = AdsbMessage {
        time_s,
        df,
        icao,
        type_code: Some(tc),
        raw: bytes[..14].to_vec(),
        ..Default::default()
    };
    message.fields.push(("DF".to_owned(), format!("{df}")));
    message
        .fields
        .push(("ICAO".to_owned(), format!("{icao:06X}")));
    message
        .fields
        .push(("Type code".to_owned(), format!("{tc}")));

    match tc {
        1..=4 => {
            let category = bits_u32(me, 5, 3);
            let callsign = decode_callsign(me, 8);
            message.callsign = Some(callsign.clone());
            if !callsign.is_empty() {
                state.callsigns.insert(icao, callsign.clone());
            }
            message
                .fields
                .push(("Callsign".to_owned(), callsign.clone()));
            message
                .fields
                .push(("Category".to_owned(), format!("{category}")));
            message.summary = if callsign.is_empty() {
                format!("{icao:06X} identification")
            } else {
                format!("{callsign} ({icao:06X})")
            };
        }
        5..=8 => {
            let movement = bits_u32(me, 5, 7);
            if movement > 0 && movement < 125 {
                let speed = decode_movement(movement);
                message.ground_speed_kt = Some(speed);
                message
                    .fields
                    .push(("Movement code".to_owned(), movement.to_string()));
                message
                    .fields
                    .push(("Ground speed".to_owned(), format!("{speed:.1} kt")));
            }
            if me[12] {
                let track = bits_u32(me, 13, 7) as f64 * 360.0 / 128.0;
                message.track_deg = Some(track);
                message
                    .fields
                    .push(("Track".to_owned(), format!("{track:.1}°")));
            }
            let odd = me[21];
            let lat_cpr = bits_u32(me, 22, 17);
            let lon_cpr = bits_u32(me, 39, 17);
            let record = CprRecord {
                lat_cpr,
                lon_cpr,
                time_s,
                surface: true,
            };
            let pair = state.cpr.entry(icao).or_default();
            if odd {
                pair.odd = Some(record);
            } else {
                pair.even = Some(record);
            }
            let pair = pair.clone();
            if let (Some(even), Some(odd_rec)) = (pair.even, pair.odd) {
                let latest_odd = odd_rec.time_s >= even.time_s;
                if (even.time_s - odd_rec.time_s).abs() <= 10.0 {
                    message.position = cpr_global(even, odd_rec, latest_odd, state.reference);
                }
            }
            message.callsign = state.callsigns.get(&icao).cloned();
            let mut motion = String::new();
            if let Some(s) = message.ground_speed_kt {
                motion.push_str(&format!(" · {s:.1} kt"));
            }
            if let Some(t) = message.track_deg {
                motion.push_str(&format!(" · {t:.0}°"));
            }
            if let Some((lat, lon)) = message.position {
                message.summary = format!(
                    "{}surface {lat:.5}, {lon:.5}{motion}",
                    message
                        .callsign
                        .as_deref()
                        .map(|c| format!("{c} "))
                        .unwrap_or_default()
                );
                message
                    .fields
                    .push(("Position".to_owned(), format!("{lat:.5}, {lon:.5}")));
            } else {
                message.summary = format!("surface position (CPR waiting for pair){motion}");
            }
            message.fields.push((
                "CPR".to_owned(),
                if odd { "odd" } else { "even" }.to_owned(),
            ));
        }
        tc @ (9..=18 | 20..=22) => {
            let altitude_code = bits_u32(me, 8, 12);
            let altitude = if tc >= 20 {
                // TC 20-22 carry GNSS height above ellipsoid in 1 m units
                // (BDS 0,5) rather than a barometric Q-bit altitude code.
                if altitude_code == 0 {
                    None
                } else {
                    Some((altitude_code as f64 * 3.28084).round() as i32)
                }
            } else {
                decode_altitude(altitude_code)
            };
            message.altitude_ft = altitude;
            let odd = me[21];
            let lat_cpr = bits_u32(me, 22, 17);
            let lon_cpr = bits_u32(me, 39, 17);
            let record = CprRecord {
                lat_cpr,
                lon_cpr,
                time_s,
                surface: false,
            };
            let pair = state.cpr.entry(icao).or_default();
            if odd {
                pair.odd = Some(record);
            } else {
                pair.even = Some(record);
            }
            let pair = pair.clone();
            if let (Some(even), Some(odd_rec)) = (pair.even, pair.odd)
                && (even.time_s - odd_rec.time_s).abs() <= 10.0
            {
                let latest_odd = odd_rec.time_s >= even.time_s;
                message.position = cpr_global(even, odd_rec, latest_odd, state.reference);
            }
            message.callsign = state.callsigns.get(&icao).cloned();
            if let Some(altitude) = altitude {
                message
                    .fields
                    .push(("Altitude".to_owned(), format!("{altitude} ft")));
            }
            if let Some((lat, lon)) = message.position {
                message
                    .fields
                    .push(("Position".to_owned(), format!("{lat:.5}, {lon:.5}")));
            }
            let mut parts = vec![format!("{icao:06X}")];
            if let Some(callsign) = &message.callsign {
                parts.push(callsign.clone());
            }
            if let Some((lat, lon)) = message.position {
                parts.push(format!("{lat:.5}, {lon:.5}"));
            } else {
                parts.push("position (CPR waiting for pair)".to_owned());
            }
            if let Some(altitude) = altitude {
                parts.push(format!("{altitude} ft"));
            }
            message.summary = parts.join(" · ");
        }
        19 => {
            let subtype = bits_u32(me, 5, 3);
            let unit = if subtype == 2 { 4.0 } else { 1.0 };
            let ew_raw = bits_u32(me, 14, 10);
            let ns_raw = bits_u32(me, 25, 10);
            if ew_raw != 0 && ns_raw != 0 && (subtype == 1 || subtype == 2) {
                let ew = (ew_raw as f64 - 1.0) * unit * if me[13] { -1.0 } else { 1.0 };
                let ns = (ns_raw as f64 - 1.0) * unit * if me[24] { -1.0 } else { 1.0 };
                let speed = (ew * ew + ns * ns).sqrt();
                let mut track = ew.atan2(ns).to_degrees();
                if track < 0.0 {
                    track += 360.0;
                }
                message.ground_speed_kt = Some(speed);
                message.track_deg = Some(track);
                message
                    .fields
                    .push(("Ground speed".to_owned(), format!("{speed:.0} kt")));
                message
                    .fields
                    .push(("Track".to_owned(), format!("{track:.1}°")));
            }
            if subtype == 3 || subtype == 4 {
                let heading_status = me[13];
                let heading_raw = bits_u32(me, 14, 10);
                if heading_status {
                    let heading = heading_raw as f64 * 360.0 / 1024.0;
                    message.track_deg = Some(heading);
                    message
                        .fields
                        .push(("Heading".to_owned(), format!("{heading:.1}°")));
                }
                let airspeed_type = me[24];
                let airspeed_raw = bits_u32(me, 25, 10);
                if airspeed_raw != 0 {
                    let airspeed = (airspeed_raw - 1) as f64 * if subtype == 4 { 4.0 } else { 1.0 };
                    message.ground_speed_kt = Some(airspeed);
                    message.fields.push((
                        "Airspeed".to_owned(),
                        format!(
                            "{airspeed:.0} kt ({})",
                            if airspeed_type { "TAS" } else { "IAS" }
                        ),
                    ));
                }
            }
            let vr_raw = bits_u32(me, 37, 9);
            if vr_raw != 0 {
                let rate = (vr_raw as i32 - 1) * 64 * if me[36] { -1 } else { 1 };
                message.vertical_rate_fpm = Some(rate);
                message
                    .fields
                    .push(("Vertical rate".to_owned(), format!("{rate} ft/min")));
            }
            let diff_raw = bits_u32(me, 49, 7);
            if diff_raw != 0 {
                let diff = (diff_raw as i32 - 1) * 25 * if me[48] { -1 } else { 1 };
                message
                    .fields
                    .push(("Geo/baro diff".to_owned(), format!("{diff} ft")));
            }
            message.callsign = state.callsigns.get(&icao).cloned();
            let mut parts = vec![format!("{icao:06X}")];
            if let Some(speed) = message.ground_speed_kt {
                parts.push(format!("{speed:.0} kt"));
            }
            if let Some(track) = message.track_deg {
                parts.push(format!("{track:.0}°"));
            }
            if let Some(rate) = message.vertical_rate_fpm {
                parts.push(format!("{rate:+} fpm"));
            }
            message.summary = parts.join(" · ");
        }
        29 => {
            let subtype = bits_u32(me, 5, 2);
            message
                .fields
                .push(("Subtype".to_owned(), subtype.to_string()));
            if subtype == 0 && !me[10] {
                let vsrc = bits_u32(me, 7, 2);
                let alt_src = match vsrc {
                    1 => "MCP/FCU",
                    2 => "aircraft",
                    3 => "FMS",
                    _ => "unknown",
                };
                let vmode = bits_u32(me, 13, 2);
                let alt_raw = bits_u32(me, 15, 10);
                let target_alt = -1000 + 100 * alt_raw as i32;
                let hsrc = bits_u32(me, 25, 2);
                let heading_raw = bits_u32(me, 27, 9);
                let heading = heading_raw as f64 * 180.0 / 256.0;
                let heading_track = me[36];
                let hmode = bits_u32(me, 37, 2);
                let nacp = bits_u32(me, 39, 4);
                let nicbaro = me[43];
                let sil = bits_u32(me, 44, 2);
                let tcas = bits_u32(me, 51, 2);
                let emergency = bits_u32(me, 53, 3);
                message.fields.extend([
                    (
                        "Altitude source".to_owned(),
                        format!("{alt_src} (vsrc {vsrc}, vmode {vmode})"),
                    ),
                    ("Selected altitude".to_owned(), format!("{target_alt} ft")),
                    (
                        "Heading".to_owned(),
                        format!(
                            "{heading:.1}° ({})",
                            if heading_track { "track" } else { "heading" }
                        ),
                    ),
                    ("Heading source".to_owned(), hsrc.to_string()),
                    ("Horizontal mode".to_owned(), hmode.to_string()),
                    ("NACp".to_owned(), nacp.to_string()),
                    ("NICbaro".to_owned(), nicbaro.to_string()),
                    ("SIL".to_owned(), sil.to_string()),
                    ("TCAS".to_owned(), tcas.to_string()),
                    ("Emergency state".to_owned(), emergency.to_string()),
                ]);
                message.callsign = state.callsigns.get(&icao).cloned();
                message.summary = format!(
                    "{icao:06X} target state: {target_alt} ft {alt_src} · {heading:.0}° NACp {nacp}"
                );
            } else if subtype == 1 {
                let sil_flag = me[7];
                let is_fms = me[8];
                let alt_raw = bits_u32(me, 9, 11);
                let baro_raw = bits_u32(me, 20, 9);
                let heading_valid = me[29];
                let heading_raw = bits_u32(me, 30, 9);
                let nacp = bits_u32(me, 39, 4);
                let nicbaro = me[43];
                let sil = bits_u32(me, 44, 2);
                message.fields.push((
                    "Selected altitude source".to_owned(),
                    if is_fms { "FMS" } else { "MCP/FCU" }.to_owned(),
                ));
                if alt_raw != 0 {
                    let alt = (alt_raw as i32 - 1) * 32;
                    message
                        .fields
                        .push(("Selected altitude".to_owned(), format!("{alt} ft")));
                }
                if baro_raw != 0 {
                    let qnh = 800.0 + (baro_raw as f64 - 1.0) * 0.8;
                    message
                        .fields
                        .push(("QNH".to_owned(), format!("{qnh:.1} hPa")));
                }
                let mut heading = None;
                if heading_valid {
                    let h = heading_raw as f64 * 180.0 / 256.0;
                    heading = Some(h);
                    message
                        .fields
                        .push(("Heading".to_owned(), format!("{h:.1}°")));
                }
                message.fields.extend([
                    ("SIL flag".to_owned(), sil_flag.to_string()),
                    ("NACp".to_owned(), nacp.to_string()),
                    ("NICbaro".to_owned(), nicbaro.to_string()),
                    ("SIL".to_owned(), sil.to_string()),
                    ("IMF".to_owned(), me[50].to_string()),
                    ("Mode bits valid".to_owned(), me[46].to_string()),
                ]);
                if me[46] {
                    message.fields.push((
                        "Mode bits".to_owned(),
                        format!(
                            "AP={} VNAV={} ALT={} APP={} TCAS={} LNAV={}",
                            me[47], me[48], me[49], me[51], me[52], me[53]
                        ),
                    ));
                }
                message.callsign = state.callsigns.get(&icao).cloned();
                let sel = if alt_raw != 0 {
                    format!("{} ft", (alt_raw as i32 - 1) * 32)
                } else {
                    "no selected alt".to_owned()
                };
                message.summary = match heading {
                    Some(h) => format!("{icao:06X} target state: {sel} · {h:.0}°"),
                    None => format!("{icao:06X} target state: {sel}"),
                };
            } else {
                message.callsign = state.callsigns.get(&icao).cloned();
                message.summary = format!("{icao:06X} target state subtype {subtype}");
            }
        }
        31 => {
            let subtype = bits_u32(me, 5, 3);
            let version = bits_u32(me, 40, 3);
            message
                .fields
                .push(("Subtype".to_owned(), subtype.to_string()));
            message
                .fields
                .push(("ADS-B version".to_owned(), version.to_string()));
            let airborne = subtype == 0;
            if version >= 1 && (subtype == 0 || subtype == 1) {
                let nic_a = me[43];
                let nacp = bits_u32(me, 44, 4);
                let sil = bits_u32(me, 50, 2);
                let nicbaro = me[52];
                let hrd = me[53];
                message.fields.extend([
                    ("NIC-A".to_owned(), nic_a.to_string()),
                    ("NACp".to_owned(), nacp.to_string()),
                    ("SIL".to_owned(), sil.to_string()),
                    (
                        if airborne { "NICbaro" } else { "TAH" }.to_owned(),
                        nicbaro.to_string(),
                    ),
                    (
                        "Heading reference".to_owned(),
                        if hrd { "magnetic" } else { "true" }.to_owned(),
                    ),
                ]);
                if airborne {
                    if version == 1 {
                        message
                            .fields
                            .push(("ACAS".to_owned(), (!me[10]).to_string()));
                        message.fields.push(("CDTI".to_owned(), me[11].to_string()));
                    } else {
                        // Version 2 uses non-inverted ACAS and reports
                        // 1090ES IN capability in the second bit.
                        message.fields.push(("ACAS".to_owned(), me[10].to_string()));
                        message
                            .fields
                            .push(("1090ES IN".to_owned(), me[11].to_string()));
                    }
                    message
                        .fields
                        .push(("TCAS".to_owned(), bits_u32(me, 16, 2).to_string()));
                }
                message.callsign = state.callsigns.get(&icao).cloned();
                message.summary = format!(
                    "{icao:06X} operational status v{version} {} NACp {nacp} SIL {sil}",
                    if airborne { "airborne" } else { "surface" }
                );
            } else {
                message.callsign = state.callsigns.get(&icao).cloned();
                message.summary =
                    format!("{icao:06X} operational status v{version} subtype {subtype}");
            }
        }
        28 => {
            let subtype = bits_u32(me, 5, 3);
            let emergency = bits_u32(me, 8, 3);
            let emergency_name = match emergency {
                0 => "none",
                1 => "general emergency",
                2 => "lifeguard/medical",
                3 => "minimum fuel",
                4 => "no communications",
                5 => "unlawful interference",
                6 => "downed aircraft",
                _ => "reserved",
            };
            message
                .fields
                .push(("Subtype".to_owned(), subtype.to_string()));
            message.fields.push((
                "Emergency state".to_owned(),
                format!("{emergency} ({emergency_name})"),
            ));
            if subtype == 1 {
                let id13 = bits_u32(me, 11, 13);
                if id13 != 0 {
                    let squawk = decode_id13(id13);
                    message
                        .fields
                        .push(("Mode A / ID13".to_owned(), format!("0x{id13:04X}")));
                    message
                        .fields
                        .push(("Squawk".to_owned(), format!("{squawk:04X}")));
                }
            }
            message.callsign = state.callsigns.get(&icao).cloned();
            message.summary = format!("{icao:06X} status: {emergency_name}");
        }
        _ => {
            message.callsign = state.callsigns.get(&icao).cloned();
            message.summary = format!("{icao:06X} ADS-B type {tc}");
        }
    }
    Some(message)
}

/// Decode ADS-B messages from complex baseband IQ at `sample_rate`.
pub fn decode_adsb_with_state(
    samples: &[(f32, f32)],
    sample_rate: f64,
    time_base_s: f64,
    state: &mut AdsbState,
) -> Vec<AdsbMessage> {
    if samples.is_empty() || sample_rate < 1_200_000.0 {
        return Vec::new();
    }
    let n = samples.len();
    let mut prefix = vec![0.0f64; n + 1];
    for (i, &(re, im)) in samples.iter().enumerate() {
        prefix[i + 1] = prefix[i] + (re * re + im * im) as f64;
    }
    let mean = prefix[n] / n as f64;
    let mut out = Vec::new();
    // Work in integer sample indices rather than converting every sample to
    // microseconds and back.  All pulse windows are fixed offsets in samples
    // derived once from the sample rate.
    let spp = sample_rate / 1_000_000.0;
    let sample_off = |us: f64| -> i64 { (us * spp).round() as i64 };
    let sample_len = |us: f64| -> i64 { (us * spp).round().max(1.0) as i64 };
    let half = sample_len(0.5);
    let len2 = sample_len(2.0);
    let len3 = sample_len(3.0);
    let d_p1 = sample_off(1.0);
    let d_p2 = sample_off(3.5);
    let d_p3 = sample_off(4.5);
    let d_g0 = sample_off(0.5);
    let d_g1 = sample_off(1.5);
    let d_g2 = sample_off(4.0);
    let d_g3 = sample_off(5.0);
    let mut bit_first = [(0i64, 0i64); 112];
    for (bit, slot) in bit_first.iter_mut().enumerate() {
        let base = (8.0 + bit as f64) * spp;
        *slot = (base.round() as i64, (base + 0.5 * spp).round() as i64);
    }
    let frame_samples = (120.0 * spp).ceil().max(1.0) as usize;
    let limit_end = n as f64;
    let threshold = mean.max(1e-12) * 4.0;
    let max_idx = n as i64;
    let span = |prefix: &[f64], start: i64, len: i64| -> f64 {
        let a = start.clamp(0, max_idx);
        let b = (start + len).clamp(0, max_idx);
        if b <= a {
            0.0
        } else {
            prefix[b as usize] - prefix[a as usize]
        }
    };
    let mut s = 0usize;
    while s < n {
        let si = s as i64;
        // Quick gate on the first preamble pulse.
        let pulse0 = span(&prefix, si, half);
        if pulse0 < threshold {
            s += 1;
            continue;
        }
        let p = pulse0
            + span(&prefix, si + d_p1, half)
            + span(&prefix, si + d_p2, half)
            + span(&prefix, si + d_p3, half);
        let g = span(&prefix, si + d_g0, half)
            + span(&prefix, si + d_g1, len2)
            + span(&prefix, si + d_g2, half)
            + span(&prefix, si + d_g3, len3);
        if p / 2.0 <= 3.0 * g / 6.0 || p <= 0.0 {
            s += 1;
            continue;
        }
        if (s as f64) + 120.0 * spp > limit_end {
            break;
        }
        let mut bits = Vec::with_capacity(112);
        for bit_index in 0..112usize {
            let (first_off, second_off) = bit_first[bit_index];
            let first = span(&prefix, si + first_off, half);
            let second = span(&prefix, si + second_off, half);
            bits.push(first >= second);
        }
        let bytes = bits_to_bytes(&bits);
        if matches!(bits_u32(&bits, 0, 5), 17 | 18)
            && modes_crc_ok(&bits)
            && let Some(message) = parse_frame(&bytes, state, time_base_s + s as f64 / sample_rate)
        {
            if !out.iter().any(|existing: &AdsbMessage| {
                existing.raw == message.raw && (existing.time_s - message.time_s).abs() < 0.1
            }) {
                out.push(message);
            }
            s += frame_samples;
            continue;
        }
        s += 1;
    }
    out
}

/// Decode ADS-B messages from complex baseband IQ (fresh CPR state).
pub fn decode_adsb(samples: &[(f32, f32)], sample_rate: f64) -> Vec<AdsbMessage> {
    let mut state = AdsbState::new();
    decode_adsb_with_state(samples, sample_rate, 0.0, &mut state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_bytes(hex: &str) -> [u8; 14] {
        let mut out = [0u8; 14];
        for i in 0..14 {
            out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
        }
        out
    }

    #[test]
    fn parses_known_callsign_and_position_vectors() {
        let mut state = AdsbState::new();
        let callsign = parse_frame(&hex_bytes("8D4840D6202CC371C32CE0576098"), &mut state, 0.0)
            .expect("callsign frame");
        assert_eq!(callsign.icao, 0x4840D6);
        assert_eq!(callsign.callsign.as_deref(), Some("KLM1023"));
        assert_eq!(callsign.type_code, Some(4));
        let mut state = AdsbState::new();
        let even = parse_frame(&hex_bytes("8D40621D58C382D690C8AC2863A7"), &mut state, 0.0)
            .expect("even frame");
        assert_eq!(even.altitude_ft, Some(38000));
        assert!(even.position.is_none());
        let odd = parse_frame(&hex_bytes("8D40621D58C386435CC412692AD6"), &mut state, 0.5)
            .expect("odd frame");
        let (lat, lon) = odd.position.expect("global CPR position");
        assert!((lat - 52.2658).abs() < 0.01, "lat {lat}");
        assert!((lon - 3.9389).abs() < 0.01, "lon {lon}");
    }

    fn frame_from_me(icao: u32, me_bits: &[bool; 56]) -> [u8; 14] {
        let mut bits = vec![false; 112];
        for i in 0..5 {
            bits[i] = (17u32 >> (4 - i)) & 1 != 0;
        }
        for i in 0..3 {
            bits[5 + i] = (5u32 >> (2 - i)) & 1 != 0;
        }
        for i in 0..24 {
            bits[8 + i] = (icao >> (23 - i)) & 1 != 0;
        }
        bits[32..88].copy_from_slice(me_bits);
        let mut crc: u32 = 0;
        for &bit in &bits[..88] {
            crc = (crc << 1) | u32::from(bit);
            if crc & 0x100_0000 != 0 {
                crc ^= 0x1FF_F409;
            }
        }
        for _ in 0..24 {
            crc <<= 1;
            if crc & 0x100_0000 != 0 {
                crc ^= 0x1FF_F409;
            }
        }
        for i in 0..24 {
            bits[88 + i] = (crc >> (23 - i)) & 1 != 0;
        }
        let mut out = [0u8; 14];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                out[i / 8] |= 1 << (7 - i % 8);
            }
        }
        out
    }

    fn set_me(bits: &mut [bool; 56], start: usize, len: usize, value: u32) {
        for i in 0..len {
            bits[start + i] = (value >> (len - 1 - i)) & 1 != 0;
        }
    }

    #[test]
    fn parses_airspeed_heading_and_emergency_status() {
        let mut state = AdsbState::new();
        // Type 19 subtype 3: heading 90°, IAS 150 kt.
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 19);
        set_me(&mut me, 5, 3, 3);
        me[13] = true;
        set_me(&mut me, 14, 10, 256); // 256/1024*360 = 90 deg
        me[24] = false; // IAS
        set_me(&mut me, 25, 10, 151); // 150 kt
        let frame = frame_from_me(0xABC123, &me);
        let msg = parse_frame(&frame, &mut state, 0.0).expect("velocity subtype 3");
        assert_eq!(msg.type_code, Some(19));
        assert_eq!(msg.ground_speed_kt, Some(150.0));
        let fields: std::collections::HashMap<_, _> = msg.fields.iter().cloned().collect();
        assert!(
            fields
                .get("Heading")
                .map(|s| s.starts_with("90.0"))
                .unwrap_or(false)
        );
        assert!(
            fields
                .get("Airspeed")
                .map(|s| s.contains("IAS"))
                .unwrap_or(false)
        );

        // Type 19 subtype 4: supersonic airspeed uses a 4 kt LSB, and the
        // GNSS-minus-baro difference is signed at bit 48 with magnitude in
        // bits 49-55 (LSB 25 ft, bias 1).
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 19);
        set_me(&mut me, 5, 3, 4);
        me[13] = true;
        set_me(&mut me, 14, 10, 256);
        me[24] = false;
        set_me(&mut me, 25, 10, 51); // (51 - 1) * 4 = 200 kt
        me[48] = true; // negative difference
        set_me(&mut me, 49, 7, 3); // -(3 - 1) * 25 = -50 ft
        let frame = frame_from_me(0xABC005, &me);
        let msg = parse_frame(&frame, &mut state, 0.0).expect("velocity subtype 4");
        assert_eq!(msg.ground_speed_kt, Some(200.0));
        let fields: std::collections::HashMap<_, _> = msg.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Geo/baro diff").map(String::as_str),
            Some("-50 ft")
        );

        // Type 20 GNSS height: 12-bit metres converted to feet (1040 m).
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 20);
        set_me(&mut me, 8, 12, 1040);
        set_me(&mut me, 22, 17, 1);
        let frame = frame_from_me(0xABC006, &me);
        let msg = parse_frame(&frame, &mut state, 2.0).expect("GNSS altitude");
        assert_eq!(msg.type_code, Some(20));
        assert_eq!(msg.altitude_ft, Some(3412));

        // Type 28 subtype 1: general emergency.
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 28);
        set_me(&mut me, 5, 3, 1);
        set_me(&mut me, 8, 3, 1);
        let frame = frame_from_me(0xDEF456, &me);
        let msg = parse_frame(&frame, &mut state, 1.0).expect("status frame");
        assert_eq!(msg.type_code, Some(28));
        assert!(msg.summary.contains("general emergency"), "{}", msg.summary);
    }

    #[test]
    fn parses_target_state_and_operational_status() {
        let mut state = AdsbState::new();
        // Type 29 subtype 1: FMS selected altitude 10000 ft, QNH 1013.2,
        // heading 90°, NACp 8.
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 29);
        set_me(&mut me, 5, 2, 1);
        me[8] = true; // FMS
        set_me(&mut me, 9, 11, 1 + 10000 / 32);
        set_me(
            &mut me,
            20,
            9,
            1 + ((1013.2f64 - 800.0) / 0.8).round() as u32,
        );
        me[29] = true;
        set_me(&mut me, 30, 9, 128); // 128*180/256 = 90 deg
        set_me(&mut me, 39, 4, 8);
        let frame = frame_from_me(0xABC001, &me);
        let msg = parse_frame(&frame, &mut state, 0.0).expect("target state");
        assert_eq!(msg.type_code, Some(29));
        let fields: std::collections::HashMap<_, _> = msg.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Selected altitude").map(String::as_str),
            Some("9984 ft")
        );
        assert_eq!(
            fields.get("Selected altitude source").map(String::as_str),
            Some("FMS")
        );
        assert!(
            fields
                .get("Heading")
                .map(|s| s.starts_with("90.0"))
                .unwrap_or(false)
        );
        assert!(
            fields
                .get("QNH")
                .map(|s| s.starts_with("1013.6"))
                .unwrap_or(false)
        );

        // Type 29 subtype 0: MCP selected altitude 5000 ft.
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 29);
        set_me(&mut me, 5, 2, 0);
        set_me(&mut me, 7, 2, 1); // MCP/FCU
        set_me(&mut me, 15, 10, (5000 + 1000) / 100);
        set_me(&mut me, 39, 4, 9);
        let frame = frame_from_me(0xABC002, &me);
        let msg = parse_frame(&frame, &mut state, 1.0).expect("target state v1");
        let fields: std::collections::HashMap<_, _> = msg.fields.iter().cloned().collect();
        assert_eq!(
            fields.get("Selected altitude").map(String::as_str),
            Some("5000 ft")
        );

        // Type 31 subtype 0 version 2 airborne status.
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 31);
        set_me(&mut me, 5, 3, 0);
        set_me(&mut me, 40, 3, 2);
        me[43] = true;
        set_me(&mut me, 44, 4, 9);
        set_me(&mut me, 50, 2, 3);
        me[52] = true;
        me[10] = true; // v2 ACAS operational (non-inverted)
        me[11] = true; // v2 1090ES IN capability
        let frame = frame_from_me(0xABC003, &me);
        let msg = parse_frame(&frame, &mut state, 2.0).expect("op status");
        assert_eq!(msg.type_code, Some(31));
        assert!(
            msg.summary.contains("v2 airborne NACp 9 SIL 3"),
            "{}",
            msg.summary
        );
        let fields: std::collections::HashMap<_, _> = msg.fields.iter().cloned().collect();
        assert_eq!(fields.get("NICbaro").map(String::as_str), Some("true"));
        assert_eq!(fields.get("ACAS").map(String::as_str), Some("true"));
        assert_eq!(fields.get("1090ES IN").map(String::as_str), Some("true"));
        assert!(!fields.contains_key("CDTI"));
    }

    #[test]
    fn parses_known_surface_cpr_pair_with_reference() {
        // 1090MHz Riddle surface position example (even then odd, odd newer).
        let mut state = AdsbState::with_reference(51.990, 4.375);
        let even = parse_frame(&hex_bytes("8C4841753AAB238733C8CD4020B1"), &mut state, 0.0)
            .expect("surface even");
        assert!(even.position.is_none());
        let odd = parse_frame(&hex_bytes("8C4841753A8A35323FAEBDAC702D"), &mut state, 2.0)
            .expect("surface odd");
        let (lat, lon) = odd.position.expect("surface position");
        assert!((lat - 52.320607).abs() < 1e-5, "lat {lat}");
        assert!((lon - 4.734735).abs() < 1e-5, "lon {lon}");
    }

    fn cpr_encode_surface(lat: f64, lon: f64, odd: bool) -> CprRecord {
        let dlat = 90.0 / if odd { 59.0 } else { 60.0 };
        let lat_cpr = ((131072.0 * lat.rem_euclid(dlat) / dlat).floor() as u32) % 131072;
        let ni = (cpr_nl(lat) - i32::from(odd)).max(1);
        let dlon = 90.0 / ni as f64;
        let lon_cpr = ((131072.0 * lon.rem_euclid(dlon) / dlon).floor() as u32) % 131072;
        CprRecord {
            lat_cpr,
            lon_cpr,
            time_s: if odd { 0.5 } else { 0.0 },
            surface: true,
        }
    }

    #[test]
    fn surface_cpr_resolves_hemisphere_quadrant_dateline_and_pole() {
        let cases = [
            // Southern hemisphere, eastern longitude.
            (-33.946, 151.177),
            // Date-line west, northern hemisphere.
            (10.0, 179.8),
            // Date-line east, southern hemisphere.
            (-10.0, -179.8),
            // Near the pole where NL == 1 and 90-degree zones are large.
            (88.5, -45.0),
        ];
        for (lat, lon) in cases {
            let even = cpr_encode_surface(lat, lon, false);
            let odd = cpr_encode_surface(lat, lon, true);
            let (got_lat, got_lon) =
                cpr_global(even, odd, true, Some((lat, lon))).expect("surface decode");
            assert!((got_lat - lat).abs() < 1e-3, "lat {lat} -> {got_lat}");
            let lon_delta = (got_lon - lon + 180.0).rem_euclid(360.0) - 180.0;
            assert!(lon_delta.abs() < 1e-3, "lon {lon} -> {got_lon}");
        }
    }

    #[test]
    fn parses_surface_movement_and_track() {
        let mut state = AdsbState::new();
        let mut me = [false; 56];
        set_me(&mut me, 0, 5, 7); // surface position
        set_me(&mut me, 5, 7, 39); // movement code -> 15.5 kt midpoint
        me[12] = true; // track valid
        set_me(&mut me, 13, 7, 32); // 32*360/128 = 90 deg
        let frame = frame_from_me(0xABC004, &me);
        let msg = parse_frame(&frame, &mut state, 0.0).expect("surface frame");
        assert_eq!(msg.type_code, Some(7));
        assert!((msg.ground_speed_kt.unwrap() - 15.5).abs() < 0.01);
        assert!((msg.track_deg.unwrap() - 90.0).abs() < 0.01);
        assert!(msg.summary.contains("15.5 kt"), "{}", msg.summary);
        assert!(msg.summary.contains("90°"), "{}", msg.summary);
        let fields: std::collections::HashMap<_, _> = msg.fields.iter().cloned().collect();
        assert_eq!(fields.get("Movement code").map(String::as_str), Some("39"));
    }

    fn synthesize(iq: &[(f32, f32)], frame: &[u8; 14], sample_rate: f64) -> Vec<(f32, f32)> {
        let mut out = vec![(0.0f32, 0.0f32); iq.len()];
        let start = (0.0001 * sample_rate) as usize; // 100 µs into the slice
        let bits = bytes_to_bits(frame, 112);
        // Preamble pulses at 0, 1, 3.5, 4.5 µs, each 0.5 µs.
        for pulse_us in [0.0f64, 1.0, 3.5, 4.5] {
            let a = start + (pulse_us * sample_rate / 1e6).round() as usize;
            let len = (0.5 * sample_rate / 1e6).round().max(1.0) as usize;
            for item in out.iter_mut().skip(a).take(len) {
                *item = (1.0, 0.0);
            }
        }
        let data_start = start + 8usize * sample_rate as usize / 1_000_000;
        let us = (sample_rate / 1e6).round() as usize;
        for (i, &bit) in bits.iter().enumerate() {
            let base = data_start + i * us;
            let half = us / 2;
            if bit {
                for item in out.iter_mut().skip(base).take(half) {
                    *item = (1.0, 0.0);
                }
            } else {
                for item in out.iter_mut().skip(base + half).take(half) {
                    *item = (1.0, 0.0);
                }
            }
        }
        let _ = iq;
        out
    }

    #[test]
    fn decodes_synthetic_iq_frame() {
        let fs = 4_000_000.0;
        let frame = hex_bytes("8D4840D6202CC371C32CE0576098");
        let empty = vec![(0.0f32, 0.0f32); (fs * 0.002) as usize];
        let iq = synthesize(&empty, &frame, fs);
        let messages = decode_adsb(&iq, fs);
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].callsign.as_deref(), Some("KLM1023"));
    }
}
