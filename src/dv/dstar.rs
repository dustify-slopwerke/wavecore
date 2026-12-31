//! D-STAR decoder (GMSK, 4800 bit/s).
//!
//! D-STAR transmits a 24-bit frame sync, a 660-bit convolutionally coded
//! header section, then 24-bit data syncs interleaved with 96-bit voice/data
//! frames.  The header is scrambled, interleaved and protected by a rate-1/2,
//! 4-state convolutional code.  It carries the destination, repeater and
//! source callsigns plus a local suffix.
//!
//! This decoder recovers the header callsigns and exposes the coded DV frame
//! payloads.  AMBE voice decoding is not included.

use crate::bits::pack_bits_msb;
use crate::dv::demod::{bits_at, bits_from_2fsk, pack_bit_words};
use crate::dv::fec::{crc16_x25, viterbi_k3};
use crate::dv::{DvFrame, DvMetadata, DvMode};

/// 24-bit frame sync (bit-order representation used by D-STAR receivers).
const FRAME_SYNC: u32 = 0x0055_7650;
const DATA_SYNC: u32 = 0x00AA_B468;
const SYNC_BITS: usize = 24;

const HEADER_FEC_BITS: usize = 660;
const HEADER_INFO_BITS: usize = 330;
const HEADER_BYTES: usize = 41;
const DV_PAYLOAD_BITS: usize = 96;

/// Header scrambler sequence (first 83 bytes are used).
const SCRAMBLE: [u8; 91] = [
    0x70, 0x4F, 0x93, 0x40, 0x64, 0x74, 0x6D, 0x30, 0x2B, 0xE7, 0x2D, 0x54, 0x5F, 0x8A, 0x1D, 0x7F,
    0xB8, 0xA7, 0x49, 0x20, 0x32, 0xBA, 0x36, 0x98, 0x95, 0xF3, 0x16, 0xAA, 0x2F, 0xC5, 0x8E, 0x3F,
    0xDC, 0xD3, 0x24, 0x10, 0x19, 0x5D, 0x1B, 0xCC, 0xCA, 0x79, 0x0B, 0xD5, 0x97, 0x62, 0xC7, 0x1F,
    0xEE, 0x69, 0x12, 0x88, 0x8C, 0xAE, 0x0D, 0x66, 0xE5, 0xBC, 0x85, 0xEA, 0x4B, 0xB1, 0xE3, 0x0F,
    0xF7, 0x34, 0x09, 0x44, 0x46, 0xD7, 0x06, 0xB3, 0x72, 0xDE, 0x42, 0xF5, 0xA5, 0xD8, 0xF1, 0x87,
    0x7B, 0x9A, 0x04, 0x22, 0xA3, 0x6B, 0x83, 0x59, 0x39, 0x6F, 0x00,
];

/// Decode D-STAR from a 4800-symbol/s 2-level symbol stream.
/// State retained between streaming decode windows.
#[derive(Clone, Debug, Default)]
pub struct DStarState {
    /// Metadata from the most recent valid header.  Carrying it lets a later
    /// window report DV data even though the header was transmitted in an
    /// earlier window.
    pub metadata: Option<DvMetadata>,
}

pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    let mut state = DStarState::default();
    decode_with_state(symbols, symbol_rate, &mut state)
}

/// Decode with caller-owned state so header metadata survives across windows.
pub fn decode_with_state(
    symbols: &[f32],
    symbol_rate: f64,
    state: &mut DStarState,
) -> Vec<DvFrame> {
    if symbols.len() < SYNC_BITS + 32 {
        return Vec::new();
    }
    let base = bits_from_2fsk(symbols);
    let inverted_bits: Vec<bool> = base.iter().map(|b| !b).collect();
    decode_with_bits(&base, &inverted_bits, symbol_rate, state)
}

/// Decode from pre-fitted 2FSK bits (normal and inverted).
pub(crate) fn decode_with_bits(
    bits: &[bool],
    inverted_bits: &[bool],
    symbol_rate: f64,
    state: &mut DStarState,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_bits(bits, symbol_rate, false, &mut out, state);
    decode_bits(inverted_bits, symbol_rate, true, &mut out, state);
    out
}

fn decode_bits(
    bits: &[bool],
    symbol_rate: f64,
    inverted: bool,
    out: &mut Vec<DvFrame>,
    state: &mut DStarState,
) {
    let mut last_metadata = state.metadata.clone().unwrap_or_default();
    let mut have_header = state.metadata.is_some();
    let mut slow = Vec::new();
    let mut slow_text = SlowText::default();
    let mut slow_header = SlowHeader::default();
    let mut slow_half: Option<[u8; 3]> = None;
    let packed = pack_bit_words(bits);
    let mut pos = 0usize;

    while pos + SYNC_BITS <= bits.len() {
        if (bits_at(&packed, pos, SYNC_BITS) as u32 ^ FRAME_SYNC).count_ones() <= 2
            && pos + SYNC_BITS + HEADER_FEC_BITS <= bits.len()
        {
            let section = &bits[pos + SYNC_BITS..pos + SYNC_BITS + HEADER_FEC_BITS];
            if let Some((mut frame, metadata)) = decode_header(section, pos as f64 / symbol_rate) {
                frame.inverted = inverted;
                if frame.valid {
                    last_metadata = metadata.clone();
                    have_header = true;
                    state.metadata = Some(metadata);
                    // A new transmission starts fresh slow-data buffers and
                    // alignment; stale partial headers/NMEA must not stitch.
                    slow.clear();
                    slow_header = SlowHeader::default();
                    slow_half = None;
                    slow_text.seen = 0;
                }
                out.push(frame);
            }
            pos += SYNC_BITS + HEADER_FEC_BITS;
            continue;
        }

        if (bits_at(&packed, pos, SYNC_BITS) as u32 ^ DATA_SYNC).count_ones() == 0
            && pos + SYNC_BITS + DV_PAYLOAD_BITS <= bits.len()
        {
            let payload = pack_bits_msb(&bits[pos + SYNC_BITS..pos + SYNC_BITS + DV_PAYLOAD_BITS]);
            // DV data is only reported once a header is known, but its slow
            // data is always processed: a repeated slow-data header lets a
            // late-joining receiver recover the callsigns.
            if have_header {
                let mut frame = DvFrame::new(DvMode::DStar, pos as f64 / symbol_rate, "DV data");
                frame.metadata = last_metadata.clone();
                frame.payload = payload.clone();
                frame.inverted = inverted;
                out.push(frame);
            }

            // The last 24 bits of a DV frame are slow data, scrambled with a
            // fixed three-byte sequence.  Assemble printable bytes and emit a
            // frame for each complete NMEA sentence whose checksum validates.
            if payload.len() >= 12 {
                let mut raw_group = [0u8; 3];
                for (index, &byte) in payload[9..12].iter().enumerate() {
                    let byte = byte ^ SLOW_SCRAMBLE[index];
                    raw_group[index] = byte;
                    if byte.is_ascii_graphic() || matches!(byte, b' ' | b'\r' | b'\n') {
                        slow.push(byte);
                    }
                }
                if slow.len() > 512 {
                    slow.drain(..slow.len() - 512);
                }
                while let Some(sentence) = take_nmea_sentence(&mut slow) {
                    let mut gps =
                        DvFrame::new(DvMode::DStar, pos as f64 / symbol_rate, "GPS sentence");
                    gps.metadata = last_metadata.clone();
                    if let Some(fix) = parse_nmea_gps(&sentence) {
                        if fix.latitude.is_some() {
                            gps.metadata.latitude = fix.latitude;
                        }
                        if fix.longitude.is_some() {
                            gps.metadata.longitude = fix.longitude;
                        }
                        if fix.altitude_m.is_some() {
                            gps.metadata.altitude_m = fix.altitude_m;
                        }
                        if fix.speed_kmh.is_some() {
                            gps.metadata.speed_kmh = fix.speed_kmh;
                        }
                        if fix.bearing_deg.is_some() {
                            gps.metadata.bearing_deg = fix.bearing_deg;
                        }
                    }
                    gps.metadata.slow_data = Some(sentence.clone());
                    gps.payload = sentence.into_bytes();
                    gps.inverted = inverted;
                    out.push(gps);
                }
                let (text, element) = match slow_half.take() {
                    None => {
                        slow_half = Some(raw_group);
                        (None, None)
                    }
                    Some(first) => {
                        let mut element = [0u8; 6];
                        element[..3].copy_from_slice(&first);
                        element[3..].copy_from_slice(&raw_group);
                        (slow_text.group(&element), Some(element))
                    }
                };
                if let Some(element) = element
                    && let Some((bytes, metadata)) = slow_header.push(&element)
                {
                    let mut header = DvFrame::new(
                        DvMode::DStar,
                        pos as f64 / symbol_rate,
                        "header from slow data",
                    );
                    header.metadata = metadata.clone();
                    header.payload = bytes.to_vec();
                    header.valid = true;
                    header.inverted = inverted;
                    out.push(header);
                    state.metadata = Some(metadata.clone());
                    last_metadata = metadata;
                    have_header = true;
                }
                if let Some(text) = text {
                    let mut message =
                        DvFrame::new(DvMode::DStar, pos as f64 / symbol_rate, "text message");
                    message.metadata = last_metadata.clone();
                    message.metadata.text_message = Some(text.clone());
                    message.payload = text.into_bytes();
                    message.inverted = inverted;
                    out.push(message);
                }
            }
            pos += SYNC_BITS + DV_PAYLOAD_BITS;
            continue;
        }

        pos += 1;
    }
}

/// Fixed slow-data scrambler applied to each three-byte group.
const SLOW_SCRAMBLE: [u8; 3] = [0x70, 0x4F, 0x93];

/// D-STAR slow-data type byte for a 20-character text message, ORed with the
/// fragment index 0..3.
const SLOW_TEXT_TYPE: u8 = 0x40;

/// Reassembles a 20-character D-STAR text message from four slow-data
/// fragments (type 0x40..0x43, five 7-bit characters each).  Slow data is
/// carried three bytes per DV frame, so two frames form one six-byte group;
/// the caller supplies those groups in order.
#[derive(Default)]
struct SlowText {
    chars: [u8; 20],
    seen: u8,
}

impl SlowText {
    fn group(&mut self, group: &[u8; 6]) -> Option<String> {
        let kind = group[0];
        let fragment = usize::from(kind & 0x0F);
        if kind & 0xF0 != SLOW_TEXT_TYPE || fragment >= 4 {
            return None;
        }
        let chars: Vec<u8> = group[1..].iter().map(|byte| byte & 0x7F).collect();
        if !chars
            .iter()
            .all(|&byte| byte == b' ' || byte.is_ascii_graphic())
        {
            return None;
        }
        self.chars[fragment * 5..fragment * 5 + 5].copy_from_slice(&chars);
        self.seen |= 1 << fragment;
        if self.seen == 0x0F {
            self.seen = 0;
            return Some(String::from_utf8_lossy(&self.chars).trim_end().to_string());
        }
        None
    }
}

/// Pull one complete, checksum-valid NMEA sentence out of the slow-data
/// stream, discarding anything before it and any sentence that fails its
/// `*HH` checksum.
fn take_nmea_sentence(slow: &mut Vec<u8>) -> Option<String> {
    loop {
        let start = slow.iter().position(|&byte| byte == b'$')?;
        if start > 0 {
            slow.drain(..start);
        }
        let end = slow
            .iter()
            .position(|&byte| byte == b'\r' || byte == b'\n')?;
        // A second '$' before the terminator means the first line was noise.
        if let Some(next) = slow[1..end].iter().position(|&byte| byte == b'$') {
            slow.drain(..next + 1);
            continue;
        }
        let sentence = String::from_utf8(slow[..end].to_vec()).ok();
        let mut consume = end;
        while consume < slow.len() && matches!(slow[consume], b'\r' | b'\n') {
            consume += 1;
        }
        slow.drain(..consume);
        if let Some(sentence) = sentence
            && nmea_checksum_ok(&sentence)
        {
            return Some(sentence);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct NmeaGps {
    latitude: Option<f64>,
    longitude: Option<f64>,
    altitude_m: Option<f64>,
    speed_kmh: Option<f64>,
    bearing_deg: Option<u16>,
}

/// Parse latitude/longitude from an NMEA `ddmm.mmmH` / `dddmm.mmmH` field.
fn parse_nmea_coord(text: &str, hemisphere: &str, latitude: bool) -> Option<f64> {
    let text = text.trim();
    let hemisphere = hemisphere.trim();
    if text.is_empty() || hemisphere.len() != 1 {
        return None;
    }
    let (whole, frac) = text.split_once('.').unwrap_or((text, "0"));
    if whole.len() < 3 || !whole.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (degrees_text, minutes_text) = whole.split_at(whole.len() - 2);
    let degrees: f64 = degrees_text.parse().ok()?;
    let minutes: f64 = format!("{minutes_text}.{frac}").parse().ok()?;
    if !minutes.is_finite() || !(0.0..60.0).contains(&minutes) {
        return None;
    }
    let upper = hemisphere.as_bytes()[0].to_ascii_uppercase();
    let (negative, max_deg) = match (upper, latitude) {
        (b'N', true) => (false, 90.0),
        (b'S', true) => (true, 90.0),
        (b'E', false) => (false, 180.0),
        (b'W', false) => (true, 180.0),
        _ => return None,
    };
    if degrees > max_deg || (degrees == max_deg && minutes > 0.0) {
        return None;
    }
    let value = degrees + minutes / 60.0;
    Some(if negative { -value } else { value })
}

fn heading_deg(text: &str) -> Option<u16> {
    let value = text.trim().parse::<f64>().ok()?;
    if !value.is_finite() {
        return None;
    }
    Some(value.round().rem_euclid(360.0) as u16)
}

fn parse_nmea_gps(sentence: &str) -> Option<NmeaGps> {
    let body = sentence.split('*').next()?;
    let fields: Vec<&str> = body.split(',').collect();
    let sentence_type = fields.first()?.trim_start_matches('$');
    match sentence_type {
        "GPRMC" | "GNRMC" => {
            if fields.get(2)?.trim() != "A" {
                return None;
            }
            let latitude = parse_nmea_coord(fields.get(3)?, fields.get(4)?, true)?;
            let longitude = parse_nmea_coord(fields.get(5)?, fields.get(6)?, false)?;
            let speed_kmh = fields
                .get(7)
                .and_then(|text| text.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map(|knots| knots * 1.852);
            let bearing_deg = fields.get(8).copied().and_then(heading_deg);
            Some(NmeaGps {
                latitude: Some(latitude),
                longitude: Some(longitude),
                altitude_m: None,
                speed_kmh,
                bearing_deg,
            })
        }
        "GPGLL" | "GNGLL" => {
            let status = fields.get(6).map(|text| text.trim()).unwrap_or("");
            if !status.is_empty() && status != "A" {
                return None;
            }
            let latitude = parse_nmea_coord(fields.get(1)?, fields.get(2)?, true)?;
            let longitude = parse_nmea_coord(fields.get(3)?, fields.get(4)?, false)?;
            Some(NmeaGps {
                latitude: Some(latitude),
                longitude: Some(longitude),
                altitude_m: None,
                speed_kmh: None,
                bearing_deg: None,
            })
        }
        "GPVTG" | "GNVTG" => {
            let bearing_deg = fields.get(1).copied().and_then(heading_deg);
            let speed_kmh = match (fields.get(5), fields.get(6)) {
                (Some(value), Some(unit)) if unit.trim() == "N" => value
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .map(|knots| knots * 1.852),
                _ => None,
            }
            .or_else(|| match (fields.get(7), fields.get(8)) {
                (Some(value), Some(unit)) if unit.trim() == "K" => {
                    value.trim().parse::<f64>().ok().filter(|v| v.is_finite())
                }
                _ => None,
            });
            if bearing_deg.is_none() && speed_kmh.is_none() {
                return None;
            }
            Some(NmeaGps {
                latitude: None,
                longitude: None,
                altitude_m: None,
                speed_kmh,
                bearing_deg,
            })
        }
        "GPGGA" | "GNGGA" => {
            let quality: u8 = fields.get(6)?.trim().parse().ok()?;
            if quality == 0 {
                return None;
            }
            let latitude = parse_nmea_coord(fields.get(2)?, fields.get(3)?, true)?;
            let longitude = parse_nmea_coord(fields.get(4)?, fields.get(5)?, false)?;
            let altitude_m = fields
                .get(9)
                .and_then(|text| text.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite());
            Some(NmeaGps {
                latitude: Some(latitude),
                longitude: Some(longitude),
                altitude_m,
                speed_kmh: None,
                bearing_deg: None,
            })
        }
        _ => None,
    }
}

fn nmea_checksum_ok(sentence: &str) -> bool {
    let Some((body, checksum)) = sentence.rsplit_once('*') else {
        return false;
    };
    if checksum.len() < 2 {
        return false;
    }
    let Ok(expected) = u8::from_str_radix(&checksum[..2], 16) else {
        return false;
    };
    let mut crc = 0u8;
    for byte in body.bytes().skip(1) {
        crc ^= byte;
    }
    crc == expected
}

fn scramble_bit(i: usize) -> bool {
    let byte = SCRAMBLE[(i / 8).min(SCRAMBLE.len() - 1)];
    // The table bytes are stored bit-reversed relative to the MSB-first bit
    // stream: bit 0 of each byte is the first scrambler bit.
    (byte >> (i % 8)) & 1 != 0
}

fn decode_header(section: &[bool], time_s: f64) -> Option<(DvFrame, DvMetadata)> {
    // Descramble.
    let mut bits: Vec<bool> = section
        .iter()
        .enumerate()
        .map(|(i, &b)| b ^ scramble_bit(i))
        .collect();

    // Deinterleave: the receiver walks input bits into the position sequence
    // 0, 24, 48, ... with the wrap rules used by D-STAR.
    let mut de = vec![false; HEADER_FEC_BITS];
    let mut k = 0usize;
    for loop_index in 0..HEADER_FEC_BITS {
        de[k] = bits[loop_index];
        k += 24;
        if k >= 672 {
            k -= 671;
        } else if k >= 660 {
            k -= 647;
        }
    }
    bits = de;

    let decoded = viterbi_k3(&bits, HEADER_INFO_BITS, 0x07, 0x05);
    if decoded.len() < 328 {
        return None;
    }

    // The 328 information bits are packed least-significant-bit first.
    let mut header = [0u8; HEADER_BYTES];
    for (i, &bit) in decoded[..328].iter().enumerate() {
        if bit {
            header[i / 8] |= 1 << (i % 8);
        }
    }

    let crc = crc16_x25(&header[..39]);
    let crc_ok = header[39] == (crc & 0xFF) as u8 && header[40] == (crc >> 8) as u8;

    let (metadata, mut frame_type) = header_fields(&header);
    if !crc_ok {
        frame_type = "header".to_string();
    }

    let mut frame = DvFrame::new(DvMode::DStar, time_s, frame_type);
    frame.metadata = metadata.clone();
    frame.valid = crc_ok;
    frame.payload = header.to_vec();
    Some((frame, metadata))
}

/// Extract destination, source and repeater callsigns from a 41-byte header.
fn header_fields(header: &[u8; 41]) -> (DvMetadata, String) {
    let rpt2 = callsign(&header[3..11]);
    let rpt1 = callsign(&header[11..19]);
    let dst = callsign(&header[19..27]);
    let my = callsign(&header[27..35]);
    let suffix = callsign(&header[35..39]);

    let source = if suffix.is_empty() {
        my.clone()
    } else {
        format!("{my}/{suffix}")
    };

    let metadata = DvMetadata {
        source: (!source.is_empty()).then_some(source),
        destination: (!dst.is_empty()).then_some(dst),
        repeater1: (!rpt1.is_empty()).then_some(rpt1.clone()),
        repeater2: (!rpt2.is_empty()).then_some(rpt2.clone()),
        ..DvMetadata::default()
    };
    let frame_type = if rpt1.is_empty() && rpt2.is_empty() {
        "header".to_string()
    } else {
        format!("header via {rpt2} > {rpt1}")
    };
    (metadata, frame_type)
}

/// Reassembles the 41-byte D-STAR header that is repeated in slow-data
/// elements with type nibble 0x50, for late-join reception.
struct SlowHeader {
    buf: [u8; 45],
    len: usize,
    emitted: Option<[u8; 41]>,
}

impl Default for SlowHeader {
    fn default() -> Self {
        Self {
            buf: [0; 45],
            len: 0,
            emitted: None,
        }
    }
}

impl SlowHeader {
    fn push(&mut self, element: &[u8; 6]) -> Option<([u8; 41], DvMetadata)> {
        if element[0] & 0xF0 != 0x50 || self.len + 5 > self.buf.len() {
            return None;
        }
        self.buf[self.len..self.len + 5].copy_from_slice(&element[1..6]);
        self.len += 5;
        if self.len < 41 {
            return None;
        }
        self.len = 0;
        let header: [u8; 41] = self.buf[..41].try_into().ok()?;
        let crc = crc16_x25(&header[..39]);
        if header[39] != (crc & 0xFF) as u8 || header[40] != (crc >> 8) as u8 {
            return None;
        }
        if self.emitted == Some(header) {
            return None;
        }
        self.emitted = Some(header);
        let (metadata, _) = header_fields(&header);
        Some((header, metadata))
    }
}

fn callsign(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

fn conv_k3_encode(info: &[bool]) -> Vec<bool> {
    let mut prev1 = 0u32;
    let mut prev2 = 0u32;
    let mut out = Vec::with_capacity(info.len() * 2);
    for &bit in info {
        let d = u32::from(bit);
        out.push((d ^ prev1 ^ prev2) != 0);
        out.push((d ^ prev2) != 0);
        prev2 = prev1;
        prev1 = d;
    }
    out
}

/// Build a D-STAR header frame for the given callsigns.  Returns 4800-baud
/// symbols (one sample per symbol).
fn header_bytes(dst: &str, rpt1: &str, rpt2: &str, my: &str) -> [u8; HEADER_BYTES] {
    let mut header = [0u8; HEADER_BYTES];
    write_field(&mut header[3..11], rpt2);
    write_field(&mut header[11..19], rpt1);
    write_field(&mut header[19..27], dst);
    write_field(&mut header[27..35], my);
    for b in &mut header[35..39] {
        *b = b' ';
    }
    let crc = crc16_x25(&header[..39]);
    header[39] = (crc & 0xFF) as u8;
    header[40] = (crc >> 8) as u8;
    header
}

pub fn encode_header_frame(dst: &str, rpt1: &str, rpt2: &str, my: &str) -> Vec<f32> {
    let header = header_bytes(dst, rpt1, rpt2, my);

    let mut info = vec![false; HEADER_INFO_BITS];
    for i in 0..328 {
        info[i] = (header[i / 8] >> (i % 8)) & 1 != 0;
    }
    let encoded = conv_k3_encode(&info);

    // Interleave and scramble into the on-air 660-bit section.
    let mut section = vec![false; HEADER_FEC_BITS];
    let mut k = 0usize;
    for loop_index in 0..HEADER_FEC_BITS {
        section[loop_index] = encoded[k];
        k += 24;
        if k >= 672 {
            k -= 671;
        } else if k >= 660 {
            k -= 647;
        }
    }
    for (i, bit) in section.iter_mut().enumerate() {
        *bit ^= scramble_bit(i);
    }

    let mut bits = Vec::with_capacity(SYNC_BITS + HEADER_FEC_BITS);
    for i in (0..SYNC_BITS).rev() {
        bits.push((FRAME_SYNC >> i) & 1 != 0);
    }
    bits.extend_from_slice(&section);
    bits.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect()
}

/// Build a D-STAR DV data frame carrying 96 bits: 72 AMBE voice bits and
/// 24 slow-data bits.  Returns 4800-baud symbols.
pub fn encode_dv_frame(payload: &[u8; 12]) -> Vec<f32> {
    let mut bits = Vec::with_capacity(SYNC_BITS + DV_PAYLOAD_BITS);
    for i in (0..SYNC_BITS).rev() {
        bits.push((DATA_SYNC >> i) & 1 != 0);
    }
    for &byte in payload {
        for i in (0..8).rev() {
            bits.push((byte >> i) & 1 != 0);
        }
    }
    bits.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect()
}

fn write_field(field: &mut [u8], text: &str) {
    for b in field.iter_mut() {
        *b = b' ';
    }
    for (i, b) in text.as_bytes().iter().take(field.len()).enumerate() {
        field[i] = *b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dv_frame_with_slow(group: [u8; 3]) -> Vec<f32> {
        let mut payload = [0u8; 12];
        for (index, byte) in group.iter().enumerate() {
            payload[9 + index] = byte ^ SLOW_SCRAMBLE[index];
        }
        encode_dv_frame(&payload)
    }

    fn nmea(sentence: &str) -> String {
        let mut crc = 0u8;
        for byte in sentence.bytes().skip(1) {
            crc ^= byte;
        }
        format!("{sentence}*{crc:02X}\r\n")
    }

    fn slow_symbols(sentence: &str) -> Vec<f32> {
        let mut symbols = encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
        let bytes = sentence.as_bytes();
        for chunk in bytes.chunks(3) {
            let mut group = [0u8; 3];
            group[..chunk.len()].copy_from_slice(chunk);
            symbols.extend(dv_frame_with_slow(group));
        }
        symbols
    }

    #[test]
    fn slow_data_nmea_sentence_is_decoded() {
        let body = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W";
        let sentence = nmea(body);
        let frames = decode(&slow_symbols(&sentence), 4800.0);
        let gps = frames
            .iter()
            .find(|frame| frame.frame_type == "GPS sentence")
            .expect("GPS sentence not decoded");
        assert_eq!(
            gps.metadata.slow_data.as_deref(),
            Some(sentence.trim_end_matches(['\r', '\n']))
        );
        assert_eq!(gps.metadata.source.as_deref(), Some("N0CALL"));
        assert_eq!(gps.metadata.repeater1.as_deref(), Some("K6RPT"));
        assert_eq!(gps.metadata.repeater2.as_deref(), Some("N6RPT"));
        let lat = gps.metadata.latitude.expect("latitude");
        let lon = gps.metadata.longitude.expect("longitude");
        assert!((lat - 48.117_3).abs() < 0.0001, "latitude {lat}");
        assert!((lon - 11.516_667).abs() < 0.0001, "longitude {lon}");
        assert!(
            (gps.metadata.speed_kmh.unwrap() - 22.4 * 1.852).abs() < 0.01,
            "speed {:?}",
            gps.metadata.speed_kmh
        );
        assert_eq!(gps.metadata.bearing_deg, Some(84));

        let gga = nmea("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,");
        let frames = decode(&slow_symbols(&gga), 4800.0);
        let fix = frames
            .iter()
            .find(|frame| frame.frame_type == "GPS sentence")
            .expect("GGA sentence not decoded");
        assert!((fix.metadata.latitude.unwrap() - 48.117_3).abs() < 0.0001);
        assert!((fix.metadata.longitude.unwrap() - 11.516_667).abs() < 0.0001);
        assert!((fix.metadata.altitude_m.unwrap() - 545.4).abs() < 0.01);

        let gll = nmea("$GPGLL,2554.459,N,08020.187,W,154027.281,A");
        let frames = decode(&slow_symbols(&gll), 4800.0);
        let gll_fix = frames
            .iter()
            .find(|frame| frame.frame_type == "GPS sentence")
            .expect("GLL sentence not decoded");
        assert!((gll_fix.metadata.latitude.unwrap() - 25.907_65).abs() < 0.0001);
        assert!((gll_fix.metadata.longitude.unwrap() + 80.336_45).abs() < 0.0001);

        let vtg = nmea("$GPVTG,318.7,T,,M,35.1,N,65.0,K");
        let frames = decode(&slow_symbols(&vtg), 4800.0);
        let vtg_fix = frames
            .iter()
            .find(|frame| frame.frame_type == "GPS sentence")
            .expect("VTG sentence not decoded");
        assert_eq!(vtg_fix.metadata.bearing_deg, Some(319));
        assert!((vtg_fix.metadata.speed_kmh.unwrap() - 35.1 * 1.852).abs() < 0.01);
        assert!(vtg_fix.metadata.latitude.is_none());
    }

    fn slow_bytes_symbols(bytes: &[u8]) -> Vec<f32> {
        let mut symbols = encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
        for chunk in bytes.chunks(3) {
            let mut group = [0u8; 3];
            group[..chunk.len()].copy_from_slice(chunk);
            symbols.extend(dv_frame_with_slow(group));
        }
        symbols
    }

    fn text_symbols(text: &str) -> Vec<f32> {
        let mut bytes = Vec::new();
        for (fragment, chunk) in text.as_bytes().chunks(5).take(4).enumerate() {
            bytes.push(0x40 | fragment as u8);
            for i in 0..5 {
                bytes.push(*chunk.get(i).unwrap_or(&b' '));
            }
        }
        slow_bytes_symbols(&bytes)
    }

    #[test]
    fn slow_data_text_message_is_decoded() {
        let frames = decode(&text_symbols("HELLO FROM D-STAR 73"), 4800.0);
        let message = frames
            .iter()
            .find(|frame| frame.frame_type == "text message")
            .expect("text message not decoded");
        assert_eq!(
            message.metadata.text_message.as_deref(),
            Some("HELLO FROM D-STAR 73")
        );
        assert_eq!(message.metadata.source.as_deref(), Some("N0CALL"));
    }

    #[test]
    fn text_fragments_with_control_characters_are_ignored() {
        let mut bytes = Vec::new();
        for fragment in 0..4u8 {
            bytes.push(0x40 | fragment);
            bytes.extend_from_slice(&[b'A'; 5]);
        }
        bytes[1] = 0x01; // control character in the first fragment
        let frames = decode(&slow_bytes_symbols(&bytes), 4800.0);
        assert!(
            frames
                .iter()
                .all(|frame| frame.frame_type != "text message")
        );
    }

    #[test]
    fn slow_data_with_a_bad_checksum_is_ignored() {
        let sentence = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*00\r\n";
        let frames = decode(&slow_symbols(sentence), 4800.0);
        assert!(
            frames
                .iter()
                .all(|frame| frame.frame_type != "GPS sentence")
        );
    }

    #[test]
    fn header_roundtrip() {
        let symbols = encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("no header");
        assert!(frame.valid, "header CRC failed");
        assert_eq!(frame.metadata.destination.as_deref(), Some("W1AW"));
        assert_eq!(frame.metadata.source.as_deref(), Some("N0CALL"));
        assert_eq!(frame.metadata.repeater1.as_deref(), Some("K6RPT"));
        assert_eq!(frame.metadata.repeater2.as_deref(), Some("N6RPT"));
        assert!(frame.frame_type.contains("K6RPT"));
    }

    #[test]
    fn slow_data_header_recovers_a_late_join() {
        let header = header_bytes("W1AW", "K6RPT", "N6RPT", "N0CALL");
        let mut bytes = Vec::new();
        for chunk in header.chunks(5) {
            let mut group = [b' '; 5];
            group[..chunk.len()].copy_from_slice(chunk);
            bytes.push(0x50);
            bytes.extend_from_slice(&group);
        }
        let mut symbols = Vec::new();
        for chunk in bytes.chunks(3) {
            let mut group = [0u8; 3];
            group[..chunk.len()].copy_from_slice(chunk);
            symbols.extend(dv_frame_with_slow(group));
        }
        // One more DV frame: once the header is recovered, DV data is reported.
        symbols.extend(dv_frame_with_slow([b' ', b' ', b' ']));

        let frames = decode(&symbols, 4800.0);
        let recovered = frames
            .iter()
            .find(|frame| frame.frame_type == "header from slow data")
            .expect("header not recovered from slow data");
        assert_eq!(recovered.metadata.source.as_deref(), Some("N0CALL"));
        assert_eq!(recovered.metadata.destination.as_deref(), Some("W1AW"));
        assert_eq!(recovered.metadata.repeater1.as_deref(), Some("K6RPT"));
        assert_eq!(recovered.metadata.repeater2.as_deref(), Some("N6RPT"));
        assert!(
            frames.iter().any(|frame| frame.frame_type == "DV data"),
            "DV data not reported after late-join header recovery"
        );
    }

    #[test]
    fn scrambler_bits_match_reference_order() {
        // DSD reference: first byte 0x70 yields 00001110 (LSB first).
        let expected = [false, false, false, false, true, true, true, false];
        for (i, &want) in expected.iter().enumerate() {
            assert_eq!(scramble_bit(i), want, "scramble bit {i}");
        }
    }

    #[test]
    fn slow_data_header_persists_in_state() {
        let header = header_bytes("W1AW", "K6RPT", "N6RPT", "N0CALL");
        let mut bytes = Vec::new();
        for chunk in header.chunks(5) {
            let mut group = [b' '; 5];
            group[..chunk.len()].copy_from_slice(chunk);
            bytes.push(0x50);
            bytes.extend_from_slice(&group);
        }
        let mut symbols = Vec::new();
        for chunk in bytes.chunks(3) {
            let mut group = [0u8; 3];
            group[..chunk.len()].copy_from_slice(chunk);
            symbols.extend(dv_frame_with_slow(group));
        }
        let mut state = DStarState::default();
        let _ = decode_with_state(&symbols, 4800.0, &mut state);
        assert_eq!(
            state.metadata.as_ref().and_then(|m| m.source.as_deref()),
            Some("N0CALL")
        );
        let carried = decode_with_state(&encode_dv_frame(&[1u8; 12]), 4800.0, &mut state);
        assert!(carried.iter().any(|f| f.frame_type == "DV data"));
    }

    #[test]
    fn nmea_coordinates_are_axis_and_range_validated() {
        assert!(parse_nmea_coord("9500.0", "N", true).is_none());
        assert!(parse_nmea_coord("20000.0", "E", false).is_none());
        assert!(parse_nmea_coord("4860.0", "N", true).is_none());
        assert!(parse_nmea_coord("4807.038", "E", true).is_none());
        assert!(parse_nmea_coord("01131.000", "N", false).is_none());
        assert!(parse_nmea_coord("9000.0", "N", true).is_some());
        assert!(parse_nmea_coord("9000.1", "N", true).is_none());
        assert!(parse_nmea_coord("18000.0", "W", false).is_some());
        assert!(parse_nmea_coord("18000.1", "W", false).is_none());
    }

    #[test]
    fn bearings_wrap_360_to_zero() {
        let rmc = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,359.7,230394,003.1,W";
        assert_eq!(parse_nmea_gps(rmc).and_then(|g| g.bearing_deg), Some(0));
        let vtg = "$GPVTG,359.7,T,,M,00.0,N,00.0,K";
        assert_eq!(parse_nmea_gps(vtg).and_then(|g| g.bearing_deg), Some(0));
    }

    #[test]
    fn slow_data_header_does_not_stitch_partial_header_across_transmissions() {
        let partial_header = header_bytes("W1AW", "K6RPT", "N6RPT", "N0CALL");
        let partial_groups: Vec<u8> = partial_header[..10]
            .chunks(5)
            .flat_map(|chunk| {
                let mut element = [b' '; 6];
                element[0] = 0x50;
                element[1..1 + chunk.len()].copy_from_slice(chunk);
                element
            })
            .collect();
        let mut symbols = encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
        for chunk in partial_groups.chunks(3) {
            let mut group = [0u8; 3];
            group[..chunk.len()].copy_from_slice(chunk);
            symbols.extend(dv_frame_with_slow(group));
        }

        // New transmission with a complete slow-data header for different
        // callsigns.
        let new_header = header_bytes("DL1ABC", "DB0XYZ", "DB0ABC", "DL9XYZ");
        let mut bytes = Vec::new();
        for chunk in new_header.chunks(5) {
            let mut group = [b' '; 5];
            group[..chunk.len()].copy_from_slice(chunk);
            bytes.push(0x50);
            bytes.extend_from_slice(&group);
        }
        symbols.extend(encode_header_frame("DL1ABC", "DB0XYZ", "DB0ABC", "DL9XYZ"));
        for chunk in bytes.chunks(3) {
            let mut group = [0u8; 3];
            group[..chunk.len()].copy_from_slice(chunk);
            symbols.extend(dv_frame_with_slow(group));
        }
        let frames = decode(&symbols, 4800.0);
        let recovered = frames
            .iter()
            .find(|f| f.frame_type == "header from slow data")
            .expect("new slow-data header not recovered after new fast header");
        assert_eq!(recovered.metadata.source.as_deref(), Some("DL9XYZ"));
        assert_eq!(recovered.metadata.destination.as_deref(), Some("DL1ABC"));
    }

    #[test]
    fn gps_non_finite_numeric_fields_are_ignored() {
        let rmc = "$GPRMC,123519,A,4807.038,N,01131.000,E,NaN,084.4,230394,003.1,W";
        let fix = parse_nmea_gps(rmc).expect("RMC coordinates still valid");
        assert_eq!(fix.speed_kmh, None);
        assert_eq!(fix.bearing_deg, Some(84));

        let gga = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,inf,M,46.9,M,,";
        let fix = parse_nmea_gps(gga).expect("GGA coordinates still valid");
        assert_eq!(fix.altitude_m, None);

        let vtg = "$GPVTG,359.7,T,,M,inf,N,NaN,K";
        let fix = parse_nmea_gps(vtg).expect("bearing still valid");
        assert_eq!(fix.speed_kmh, None);
        assert_eq!(fix.bearing_deg, Some(0));
    }

    #[test]
    fn callsign_trim() {
        assert_eq!(callsign(b"N0CALL  \0\0"), "N0CALL");
        assert_eq!(callsign(b"        "), "");
    }
    #[test]
    fn state_carries_header_into_later_frames() {
        let mut state = DStarState::default();
        let header = encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
        let decoded = decode_with_state(&header, 4800.0, &mut state);
        assert!(
            decoded
                .iter()
                .any(|frame| frame.valid && frame.frame_type.starts_with("header"))
        );
        assert_eq!(
            state.metadata.as_ref().and_then(|m| m.source.as_deref()),
            Some("N0CALL")
        );

        let data = encode_dv_frame(&[1u8; 12]);
        let fresh = decode(&data, 4800.0);
        assert!(
            fresh.iter().all(|frame| frame.frame_type != "DV data"),
            "DV data must stay gated without a header"
        );

        let carried = decode_with_state(&data, 4800.0, &mut state);
        let frame = carried
            .iter()
            .find(|frame| frame.frame_type == "DV data")
            .expect("DV data not reported with carried header");
        assert_eq!(frame.metadata.source.as_deref(), Some("N0CALL"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("W1AW"));
    }
}
