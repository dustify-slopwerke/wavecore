//! APRS 1.0.1 information-field decoding.
//!
//! The entry point is [`parse_ax25`], which takes an already-validated
//! [`crate::ax25::Ax25Frame`] and decodes its APRS information field.
//!
//! The decoder is deliberately permissive: malformed fields produce an
//! [`AprsKind::Invalid`] (or [`AprsKind::Raw`]) packet with a human-readable
//! [`AprsPacket::error`] rather than panicking.  It is dependency-free and
//! treats the information field as bytes, only converting to UTF-8 for the
//! display fields.

use serde::Serialize;

use crate::ax25::{Address, Ax25Frame};

/// Maximum recursion depth for `}` third-party packets.
const MAX_THIRD_PARTY_DEPTH: usize = 8;

// ---------------------------------------------------------------------------
// Public data model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AprsKind {
    Position,
    PositionTimestamped,
    MicE,
    Weather,
    Object,
    Item,
    Message,
    Status,
    Telemetry,
    Query,
    UserDefined,
    ThirdParty,
    Raw,
    Invalid,
}

impl Default for AprsKind {
    fn default() -> Self {
        AprsKind::Invalid
    }
}

impl AprsKind {
    /// Human-readable kind name used in summaries and JSON output.
    pub fn name(self) -> &'static str {
        match self {
            AprsKind::Position => "Position",
            AprsKind::PositionTimestamped => "PositionTimestamped",
            AprsKind::MicE => "MicE",
            AprsKind::Weather => "Weather",
            AprsKind::Object => "Object",
            AprsKind::Item => "Item",
            AprsKind::Message => "Message",
            AprsKind::Status => "Status",
            AprsKind::Telemetry => "Telemetry",
            AprsKind::Query => "Query",
            AprsKind::UserDefined => "UserDefined",
            AprsKind::ThirdParty => "ThirdParty",
            AprsKind::Raw => "Raw",
            AprsKind::Invalid => "Invalid",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TimestampKind {
    /// `DDHHMMz` (or `/` for local time).
    Dhm,
    /// `HHMMSSh`.
    Hms,
    /// `MMDDHHMM` (positionless weather).
    Mdhm,
}

impl Default for TimestampKind {
    fn default() -> Self {
        TimestampKind::Dhm
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AprsPacket {
    pub kind: AprsKind,
    pub source: String,
    pub dest: String,
    pub path: Vec<AprsDigi>,
    /// Information field as display text (lossy UTF-8, controls escaped).
    pub payload: String,
    pub raw_info: Vec<u8>,
    pub position: Option<Position>,
    pub symbol: Option<Symbol>,
    pub weather: Option<Weather>,
    pub comment: Option<String>,
    pub message: Option<AprsMessage>,
    pub object: Option<ObjectItem>,
    pub status: Option<String>,
    pub telemetry: Option<Telemetry>,
    pub telemetry_definition: Option<TelemetryDefinition>,
    pub timestamp: Option<AprsTimestamp>,
    pub third_party: Option<Box<AprsPacket>>,
    /// One-line human summary for a packet list.  Never empty for a parsed
    /// packet and always contains the source callsign.
    pub summary: String,
    pub error: Option<String>,
}

impl AprsPacket {
    /// Convenience accessor for the decoded position, if any.
    pub fn position(&self) -> Option<&Position> {
        self.position.as_ref()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AprsDigi {
    pub call: String,
    /// True when the digipeater's H bit ("has been repeated") is set.
    pub used: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Position {
    /// Decimal degrees, positive north.
    pub lat: f64,
    /// Decimal degrees, positive east.
    pub lon: f64,
    /// Number of ambiguous (space-filled) least-significant digits, 0..=4.
    pub ambiguity: u8,
    pub course_deg: Option<f32>,
    pub speed_kt: Option<f32>,
    pub altitude_ft: Option<i32>,
    pub symbol_table: char,
    pub symbol_code: char,
    pub phg: Option<Phg>,
    /// Precomputed radio range in miles (`RNGxxxx` extension or compressed
    /// position range form).
    pub range_miles: Option<f64>,
    /// Direction-finding station data (`DFS` extension).
    pub dfs: Option<Dfs>,
    /// Standard-format voice frequency in the comment, e.g. `146.520MHz`.
    pub frequency_mhz: Option<f64>,
    /// CTCSS tone in the comment (`T100`), in Hz.
    pub tone_hz: Option<f32>,
    /// Explicit `Toff`/`Coff` in the comment.
    pub tone_off: bool,
    /// DCS code in the comment (`D023`, octal digits).
    pub dcs_code: Option<u16>,
    /// Repeater transmit offset in the comment (`+060`), in kHz.
    pub offset_khz: Option<i32>,
    pub dao: Option<Dao>,
    pub compressed: bool,
    pub mice: bool,
    pub comment: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Phg {
    pub power_w: u32,
    pub height_ft: u32,
    pub gain_db: f32,
    /// 0 = omni (reported as `None`), otherwise clockwise from north.
    pub directivity_deg: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Dfs {
    /// Signal strength/quality digit (0-9).
    pub strength: u8,
    pub height_ft: u32,
    pub gain_db: f32,
    /// 0 = omni (reported as `None`), otherwise clockwise from north.
    pub directivity_deg: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Dao {
    pub latitude_offset_deg: f64,
    pub longitude_offset_deg: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Symbol {
    pub table: char,
    pub code: char,
    pub description: &'static str,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Weather {
    pub wind_dir_deg: Option<u16>,
    pub wind_speed_mph: Option<f32>,
    pub wind_gust_mph: Option<f32>,
    pub temperature_f: Option<f32>,
    pub rain_1h_in: Option<f32>,
    pub rain_24h_in: Option<f32>,
    pub rain_midnight_in: Option<f32>,
    pub humidity_pct: Option<f32>,
    pub pressure_hpa: Option<f32>,
    pub luminosity: Option<u32>,
    pub snow_in: Option<f32>,
    pub raw: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AprsMessage {
    pub addressee: String,
    pub text: String,
    pub msg_id: Option<String>,
    pub ack: Option<String>,
    pub rej: Option<String>,
    pub bulletin: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ObjectItem {
    pub name: String,
    pub live: bool,
    pub position: Option<Position>,
    pub symbol: Option<Symbol>,
    pub comment: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Telemetry {
    pub seq: Option<u32>,
    pub values: Vec<f32>,
    pub bits: Option<String>,
    pub comment: Option<String>,
}

/// APRS telemetry definition message (`PARM.`, `UNIT.`, `EQNS.` or `BITS.`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TelemetryDefinition {
    /// Message prefix without the dot: `PARM`, `UNIT`, `EQNS` or `BITS`.
    pub kind: String,
    /// Comma-separated parameter names (`PARM`) or unit labels (`UNIT`).
    pub fields: Vec<String>,
    /// Analog scaling coefficients `(a, b, c)` from `EQNS` (value = a·raw² + b·raw + c).
    pub coefficients: Vec<(f32, f32, f32)>,
    /// Digital active-state sense string (`BITS`).
    pub bit_sense: Option<String>,
    /// Project title or trailing comment (`BITS`).
    pub comment: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AprsTimestamp {
    pub kind: TimestampKind,
    pub text: String,
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Decode the APRS information field of an AX.25 frame.
pub fn parse_ax25(frame: &Ax25Frame) -> AprsPacket {
    parse_info(frame, 0)
}

/// Kind name and one-line summary for an APRS UI frame.
///
/// Returns `None` for non-UI frames, non-APRS PIDs, and frames whose
/// information field parsed only as raw or invalid APRS.
pub fn decode_summary(frame: &Ax25Frame) -> Option<(String, String)> {
    let detail = decode_detail(frame)?;
    Some((detail.kind, detail.summary))
}

/// Structured APRS detail for JSON/API consumers (no link-layer addresses or
/// raw bytes, which the enclosing frame already provides).
#[derive(Clone, Debug, Serialize)]
pub struct AprsDetail {
    pub kind: String,
    pub summary: String,
    pub payload: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<Position>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<Symbol>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weather: Option<Weather>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<AprsMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object: Option<ObjectItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<Telemetry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry_definition: Option<TelemetryDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<AprsTimestamp>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub third_party: Option<Box<AprsDetail>>,
}

/// Decode an APRS UI frame into structured detail, or `None` for non-APRS
/// frames and frames that parsed only as raw/invalid APRS.
pub fn decode_detail(frame: &Ax25Frame) -> Option<AprsDetail> {
    if !(frame.is_ui() && frame.pid == Some(0xF0)) {
        return None;
    }
    packet_detail(parse_ax25(frame))
}

fn packet_detail(packet: AprsPacket) -> Option<AprsDetail> {
    if matches!(packet.kind, AprsKind::Raw | AprsKind::Invalid) {
        return None;
    }
    let third_party = packet
        .third_party
        .and_then(|inner| packet_detail(*inner))
        .map(Box::new);
    Some(AprsDetail {
        kind: packet.kind.name().to_string(),
        summary: packet.summary,
        payload: packet.payload,
        position: packet.position,
        symbol: packet.symbol,
        weather: packet.weather,
        comment: packet.comment,
        message: packet.message,
        object: packet.object,
        status: packet.status,
        telemetry: packet.telemetry,
        telemetry_definition: packet.telemetry_definition,
        timestamp: packet.timestamp,
        third_party,
    })
}

fn parse_info(frame: &Ax25Frame, depth: usize) -> AprsPacket {
    let mut p = AprsPacket {
        source: frame.src.display(),
        dest: frame.dest.display(),
        path: frame
            .digipeaters
            .iter()
            .map(|d| AprsDigi {
                call: d.display(),
                used: d.c_bit,
            })
            .collect(),
        payload: escape_payload(&frame.info),
        raw_info: frame.info.clone(),
        ..Default::default()
    };

    if depth > MAX_THIRD_PARTY_DEPTH {
        return invalid(p, "third-party nesting limit exceeded");
    }

    let data = frame.info.as_slice();
    let Some(&dti) = data.first() else {
        return invalid(p, "empty APRS information field");
    };

    match dti {
        b'!' | b'=' => parse_plain_position(&mut p, data, false),
        b'/' | b'@' => parse_plain_position(&mut p, data, true),
        b'\'' | b'`' => parse_mic_e(&mut p, frame, data),
        b'_' => parse_positionless_weather(&mut p, data),
        b';' => parse_object(&mut p, data),
        b')' => parse_item(&mut p, data),
        b':' => parse_message(&mut p, data),
        b'>' => parse_status(&mut p, data),
        b'T' if data.get(1) == Some(&b'#') => parse_telemetry(&mut p, data),
        b'?' => parse_query(&mut p, data),
        b'{' => parse_user_defined(&mut p, data),
        b'}' => parse_third_party(&mut p, data, depth),
        b'#' | b'*' => parse_raw_weather(&mut p, data),
        b'$' => parse_nmea(&mut p, data),
        b'[' | b']' => {
            p.kind = AprsKind::Raw;
            p.summary = format!("{}: raw APRS data: {}", p.source, p.payload);
        }
        other => {
            p.kind = AprsKind::Raw;
            p.error = Some(format!("unrecognized APRS data type 0x{other:02x}"));
            p.summary = format!("{}: unrecognized APRS data type 0x{other:02x}", p.source);
        }
    }

    if p.summary.is_empty() {
        p.summary = format!("{}: {:?} APRS packet", p.source, p.kind);
    }
    p
}

fn invalid(mut p: AprsPacket, message: impl Into<String>) -> AprsPacket {
    let error = message.into();
    p.kind = AprsKind::Invalid;
    p.summary = format!("{}: invalid APRS packet: {}", p.source, error);
    p.error = Some(error);
    p
}

// ---------------------------------------------------------------------------
// Position reports
// ---------------------------------------------------------------------------

struct ParsedPosition {
    position: Position,
    symbol: Symbol,
    comment: Option<String>,
    weather: Option<Weather>,
    telemetry: Option<Telemetry>,
}

fn parse_plain_position(p: &mut AprsPacket, data: &[u8], timestamped: bool) {
    let mut offset = 1usize;

    if timestamped {
        let Some((ts, len)) = parse_timestamp_at(&data[offset..], true) else {
            invalid_in_place(p, "timestamped position has no valid 7/8-byte timestamp");
            return;
        };
        p.timestamp = Some(ts);
        offset += len;
    }

    match parse_position_at(&data[offset..]) {
        Ok(parsed) => {
            p.kind = if timestamped {
                AprsKind::PositionTimestamped
            } else {
                AprsKind::Position
            };
            p.summary = format!(
                "{}: {}",
                p.source,
                position_desc(&parsed.position, parsed.comment.as_deref())
            );
            p.comment = parsed.comment;
            p.weather = parsed.weather;
            p.telemetry = parsed.telemetry;
            p.symbol = Some(parsed.symbol);
            p.position = Some(parsed.position);
        }
        Err(e) => invalid_in_place(p, e),
    }
}

fn invalid_in_place(p: &mut AprsPacket, message: impl Into<String>) {
    let error = message.into();
    p.kind = AprsKind::Invalid;
    p.summary = format!("{}: invalid APRS packet: {}", p.source, error);
    p.error = Some(error);
}

fn parse_position_at(data: &[u8]) -> Result<ParsedPosition, String> {
    let Some(&first) = data.first() else {
        return Err("position report is empty".to_string());
    };
    // Compressed positions begin with a symbol table identifier; ordinary
    // latitude fields begin with a digit or a space (ambiguity).
    if first.is_ascii_digit() || first == b' ' {
        parse_uncompressed_position(data)
    } else {
        parse_compressed_position(data)
    }
}

fn parse_uncompressed_position(data: &[u8]) -> Result<ParsedPosition, String> {
    if data.len() < 19 {
        return Err(format!(
            "uncompressed position needs 19 bytes, only {} present",
            data.len()
        ));
    }

    let (lat, lat_amb) = parse_coord(&data[0..8], 2)?;
    let table = data[8] as char;
    let (lon, lon_amb) = parse_coord(&data[9..18], 3)?;
    let code = data[18] as char;

    let mut position = Position {
        lat,
        lon,
        ambiguity: lat_amb.max(lon_amb).min(4),
        symbol_table: if table.is_ascii() { table } else { '/' },
        symbol_code: code,
        compressed: false,
        mice: false,
        ..Default::default()
    };
    let symbol = make_symbol(position.symbol_table, code);
    let (comment, weather, telemetry) = apply_extensions(&mut position, &symbol, &data[19..]);
    position.comment = comment.clone();

    Ok(ParsedPosition {
        position,
        symbol,
        comment,
        weather,
        telemetry,
    })
}

fn parse_compressed_position(data: &[u8]) -> Result<ParsedPosition, String> {
    if data.len() < 13 {
        return Err(format!(
            "compressed position needs 13 bytes, only {} present",
            data.len()
        ));
    }

    let table = normalize_compressed_table(data[0]);
    let y = decode_base91(&data[1..5])?;
    let x = decode_base91(&data[5..9])?;
    let code = data[9] as char;
    let c = data[10];
    let s = data[11];
    let t = data[12];
    let mut compressed_wind: Option<(u16, f32)> = None;

    let lat = 90.0 - y as f64 / 380_926.0;
    let lon = -180.0 + x as f64 / 190_463.0;
    if !(-90.0..=90.0).contains(&lat) {
        return Err(format!("compressed latitude {lat} out of range"));
    }
    if !(-180.0..=180.0).contains(&lon) {
        return Err(format!("compressed longitude {lon} out of range"));
    }

    let mut position = Position {
        lat,
        lon,
        ambiguity: 0,
        symbol_table: table,
        symbol_code: code,
        compressed: true,
        mice: false,
        ..Default::default()
    };

    if c != b' ' {
        let ci = c as i32 - 33;
        let si = s as i32 - 33;
        let ti = t as i32 - 33;
        if (ti & 0x18) == 0x10 {
            // Radio-range / altitude form: altitude in feet.
            let alt = 1.002f64.powi(ci * 91 + si);
            position.altitude_ft = Some(alt.round() as i32);
        } else if c == b'{' {
            // Pre-computed radio range: 2 * 1.08^(s - 33) miles.
            position.range_miles = Some(2.0 * 1.08f64.powf(f64::from(s) - 33.0));
        } else if (b'!'..=b'z').contains(&c) {
            let speed = (1.08f64.powi(si) - 1.0).max(0.0);
            if code == '_' {
                // Weather-station symbol: C/S carry wind direction and
                // speed (knots) instead of course/ground speed.
                compressed_wind = Some(((ci * 4) as u16, (speed * 1.150_779_448) as f32));
            } else {
                position.course_deg = Some((ci * 4) as f32);
                position.speed_kt = Some(speed as f32);
            }
        }
    }

    let symbol = make_symbol(table, code);
    let (comment, mut weather, telemetry) = apply_extensions(&mut position, &symbol, &data[13..]);
    if let Some((dir, mph)) = compressed_wind {
        let w = weather.get_or_insert_with(Weather::default);
        w.wind_dir_deg = Some(dir);
        w.wind_speed_mph = Some(mph);
    }
    position.comment = comment.clone();

    Ok(ParsedPosition {
        position,
        symbol,
        comment,
        weather,
        telemetry,
    })
}

/// Parse a fixed-width `DDMM.mmH` / `DDDMM.mmH` group.
fn parse_coord(group: &[u8], deg_len: usize) -> Result<(f64, u8), String> {
    let expected = deg_len + 6;
    if group.len() != expected {
        return Err(format!(
            "coordinate group has {} bytes, expected {expected}",
            group.len()
        ));
    }

    let mut spaces = 0u8;
    let mut deg = 0u32;
    for &c in &group[..deg_len] {
        match c {
            b'0'..=b'9' => deg = deg * 10 + u32::from(c - b'0'),
            _ => return Err(format!("invalid latitude/longitude digit 0x{c:02x}")),
        }
    }

    let mut minutes = 0u32;
    let mut space_seen = false;
    for &c in &group[deg_len..deg_len + 2] {
        match c {
            b'0'..=b'9' => {
                if space_seen {
                    return Err("coordinate digit after ambiguity space".to_string());
                }
                minutes = minutes * 10 + u32::from(c - b'0');
            }
            b' ' => {
                space_seen = true;
                spaces += 1;
                minutes *= 10;
            }
            _ => return Err(format!("invalid minutes digit 0x{c:02x}")),
        }
    }

    if group[deg_len + 2] != b'.' {
        return Err("coordinate is missing the decimal point".to_string());
    }

    let mut hundredths = 0u32;
    for &c in &group[deg_len + 3..deg_len + 5] {
        match c {
            b'0'..=b'9' => {
                if space_seen {
                    return Err("coordinate digit after ambiguity space".to_string());
                }
                hundredths = hundredths * 10 + u32::from(c - b'0');
            }
            b' ' => {
                space_seen = true;
                spaces += 1;
                hundredths *= 10;
            }
            _ => return Err(format!("invalid hundredths digit 0x{c:02x}")),
        }
    }

    let hemisphere = group[deg_len + 5].to_ascii_uppercase();
    // Latitude takes N/S; longitude takes E/W.
    let negative = match (deg_len, hemisphere) {
        (2, b'N') | (3, b'E') => false,
        (2, b'S') | (3, b'W') => true,
        _ => {
            return Err(format!(
                "invalid hemisphere '{}'",
                char::from(group[deg_len + 5])
            ));
        }
    };

    // 2 degree digits = latitude (max 90), 3 = longitude (max 180).
    let max_deg = if deg_len == 2 { 90 } else { 180 };
    if deg > max_deg || minutes >= 60 {
        return Err(format!(
            "coordinate out of range ({deg} degrees {minutes} minutes)"
        ));
    }
    if deg == max_deg && (minutes != 0 || hundredths != 0) {
        return Err("coordinate exceeds the pole / date line".to_string());
    }

    let value = f64::from(deg) + (f64::from(minutes) + f64::from(hundredths) / 100.0) / 60.0;
    Ok((if negative { -value } else { value }, spaces.min(4)))
}

fn decode_base91(group: &[u8]) -> Result<i64, String> {
    let mut value = 0i64;
    for &c in group {
        if !(b'!'..=b'{').contains(&c) {
            return Err(format!("invalid base-91 character 0x{c:02x}"));
        }
        value = value * 91 + i64::from(c - 33);
    }
    Ok(value)
}

fn normalize_compressed_table(b: u8) -> char {
    match b {
        b'/' | b'\\' => b as char,
        b'A'..=b'Z' => b as char,
        // Lower-case a-j represent overlays 0-9 because a digit here would
        // mean an uncompressed position.
        b'a'..=b'j' => (b - b'a' + b'0') as char,
        _ => '/',
    }
}

// ---------------------------------------------------------------------------
// Position extensions: course/speed, altitude, PHG, DAO, weather
// ---------------------------------------------------------------------------

fn apply_extensions(
    position: &mut Position,
    symbol: &Symbol,
    raw: &[u8],
) -> (Option<String>, Option<Weather>, Option<Telemetry>) {
    let mut work = raw.to_vec();

    // Course/speed data extension on uncompressed positions: CCC/SSS.
    // Weather stations use the same leading DDD/SSS field for wind, not
    // course and ground speed.
    if symbol.code != '_'
        && !position.compressed
        && work.len() >= 7
        && work[..3].iter().all(u8::is_ascii_digit)
        && work[3] == b'/'
        && work[4..7].iter().all(u8::is_ascii_digit)
    {
        position.course_deg = Some(parse_three_digits(&work[..3]) as f32);
        position.speed_kt = Some(parse_three_digits(&work[4..7]) as f32);
        work.drain(..7);
    }

    // /A=NNNNNN altitude in feet.
    if let Some(i) = find_subslice(&work, b"/A=") {
        if i + 9 <= work.len() {
            let field = &work[i + 3..i + 9];
            let valid = field
                .iter()
                .enumerate()
                .all(|(n, c)| c.is_ascii_digit() || (n == 0 && *c == b'-'));
            if valid {
                if let Ok(alt) = lossy(field).parse::<i32>() {
                    position.altitude_ft = Some(alt);
                    work.drain(i..i + 9);
                }
            }
        }
    }

    // PHGxxxx antenna data.
    if let Some(i) = find_subslice(&work, b"PHG") {
        if i + 7 <= work.len() {
            let field = &work[i + 3..i + 7];
            if field.iter().all(u8::is_ascii_digit) {
                let power = u32::from(field[0] - b'0');
                let height = u32::from(field[1] - b'0');
                let gain = u32::from(field[2] - b'0');
                let directivity = u32::from(field[3] - b'0');
                position.phg = Some(Phg {
                    power_w: power * power,
                    height_ft: (1u32 << height) * 10,
                    gain_db: gain as f32,
                    directivity_deg: if (1..=8).contains(&directivity) {
                        Some(directivity * 45)
                    } else {
                        None
                    },
                });
                work.drain(i..i + 7);
            }
        }
    }

    // Precomputed radio range: RNGd ddd (four decimal digits, miles).
    if let Some(i) = find_subslice(&work, b"RNG") {
        if i + 7 <= work.len() {
            let field = &work[i + 3..i + 7];
            if field.iter().all(u8::is_ascii_digit) {
                position.range_miles = Some(
                    parse_three_digits(&field[..3]) as f64 * 10.0 + f64::from(field[3] - b'0'),
                );
                work.drain(i..i + 7);
            }
        }
    }

    // Direction-finding station data: DFSshgd (strength, height, gain,
    // directivity), using the same height/gain encoding as PHG.
    if let Some(i) = find_subslice(&work, b"DFS") {
        if i + 7 <= work.len() {
            let field = &work[i + 3..i + 7];
            if field.iter().all(u8::is_ascii_digit) {
                let strength = field[0] - b'0';
                let height = u32::from(field[1] - b'0');
                let gain = field[2] - b'0';
                let directivity = u32::from(field[3] - b'0');
                if directivity <= 8 {
                    position.dfs = Some(Dfs {
                        strength,
                        height_ft: (1u32 << height) * 10,
                        gain_db: f32::from(gain),
                        directivity_deg: if (1..=8).contains(&directivity) {
                            Some(directivity * 45)
                        } else {
                            None
                        },
                    });
                    work.drain(i..i + 7);
                }
            }
        }
    }

    // !DAO! precision / datum extension.
    if let Some((i, dao)) = find_dao(&work, position.lat, position.lon) {
        position.lat += dao.latitude_offset_deg;
        position.lon += dao.longitude_offset_deg;
        position.dao = Some(dao);
        work.drain(i..i + 5);
    }

    // Weather may be appended to a position report.  A weather-station
    // symbol or a leading underscore marks the start; otherwise look for an
    // underscore that is followed by recognisable weather fields.
    let mut weather = None;
    let candidate = if symbol.code == '_' || work.first() == Some(&b'_') {
        let start = if work.first() == Some(&b'_') { 1 } else { 0 };
        parse_weather_fields(&work[start..]).map(|(w, end)| (start, end, w))
    } else {
        work.iter().position(|&b| b == b'_').and_then(|idx| {
            parse_weather_fields(&work[idx + 1..]).map(|(w, end)| (idx + 1, end, w))
        })
    };

    if let Some((start, end, w)) = candidate {
        weather = Some(w);
        let drain_end = (start + end).min(work.len());
        let drain_start = if start > 0 && work.get(start - 1) == Some(&b'_') {
            start - 1
        } else {
            start
        };
        work.drain(drain_start..drain_end);
    }

    parse_standard_comment(&mut work, position);
    let telemetry = extract_base91_telemetry(&mut work);

    let start = work
        .iter()
        .position(|c| !c.is_ascii_whitespace() && *c != 0)
        .unwrap_or(work.len());
    let end = work
        .iter()
        .rposition(|c| !c.is_ascii_whitespace() && *c != 0)
        .map(|i| i + 1)
        .unwrap_or(start);
    let comment = if end > start {
        Some(lossy(&work[start..end]))
    } else {
        None
    };

    (comment, weather, telemetry)
}

/// Extract base-91 compressed comment telemetry (`|ss1122...|`, 2-7 pairs:
/// sequence, up to 5 analog values, optional 8-bit digital byte).
fn extract_base91_telemetry(work: &mut Vec<u8>) -> Option<Telemetry> {
    let mut search = 0usize;
    while search < work.len() {
        let Some(rel) = work[search..].iter().position(|&b| b == b'|') else {
            return None;
        };
        let start = search + rel;
        let Some(rel_end) = work[start + 1..].iter().position(|&b| b == b'|') else {
            return None;
        };
        let end = start + 1 + rel_end;
        let inner = &work[start + 1..end];
        let valid = (4..=14).contains(&inner.len())
            && inner.len().is_multiple_of(2)
            && inner.iter().all(|b| (0x21..=0x7b).contains(b));
        if valid {
            let pair = |index: usize| -> u16 {
                u16::from(inner[index] - 33) * 91 + u16::from(inner[index + 1] - 33)
            };
            let pairs = inner.len() / 2;
            let seq = u32::from(pair(0));
            let analog_count = if pairs == 7 { 5 } else { pairs - 1 };
            let mut values = Vec::with_capacity(analog_count);
            for p in 1..=analog_count {
                values.push(pair(p * 2) as f32);
            }
            let bits = (pairs == 7).then(|| {
                let byte = pair(12);
                (0..8)
                    .map(|k| if (byte >> k) & 1 != 0 { '1' } else { '0' })
                    .collect::<String>()
            });
            work.drain(start..=end);
            return Some(Telemetry {
                seq: Some(seq),
                values,
                bits,
                comment: None,
            });
        }
        search = end + 1;
    }
    None
}

/// Parse APRS standard-format voice/repeater fields at the start of the
/// comment: optional leading `/` or space then frequency, tone (`Tddd`,
/// `Toff`), DCS (`Dddd` octal), offset (`+ddd`, tens of kHz) and range
/// (`Rddm`/`Rddk`).  Recognised tokens are removed from `work`.
fn parse_standard_comment(work: &mut Vec<u8>, position: &mut Position) {
    let prefix = usize::from(matches!(work.first(), Some(b'/' | b' ')));
    if let Some((mhz, len)) = parse_std_frequency(&work[prefix..]) {
        position.frequency_mhz = Some(mhz);
        work.drain(..prefix + len);
    }
    loop {
        let prefix = usize::from(matches!(work.first(), Some(b'/' | b' ')));
        let rest = &work[prefix..];
        if let Some((tone, off, len)) = parse_std_tone(rest) {
            position.tone_hz = tone;
            position.tone_off = off;
            work.drain(..prefix + len);
        } else if let Some((dcs, len)) = parse_std_dcs(rest) {
            position.dcs_code = Some(dcs);
            work.drain(..prefix + len);
        } else if let Some((offset, len)) = parse_std_offset(rest) {
            position.offset_khz = Some(offset);
            work.drain(..prefix + len);
        } else if let Some((range, len)) = parse_std_range(rest) {
            position.range_miles = Some(range);
            work.drain(..prefix + len);
        } else {
            break;
        }
    }
}

fn parse_std_frequency(bytes: &[u8]) -> Option<(f64, usize)> {
    if bytes.len() < 10 {
        return None;
    }
    let first = bytes[0];
    let letter_band = first.is_ascii_uppercase() && (b'A'..=b'O').contains(&first);
    if !first.is_ascii_digit() && !letter_band {
        return None;
    }
    if !bytes[1].is_ascii_digit()
        || !bytes[2].is_ascii_digit()
        || bytes[3] != b'.'
        || !bytes[4].is_ascii_digit()
        || !bytes[5].is_ascii_digit()
        || !(bytes[6].is_ascii_digit() || bytes[6] == b' ')
        || !bytes[7..10].eq_ignore_ascii_case(b"mhz")
    {
        return None;
    }
    let value: f64 = if letter_band {
        lossy(&bytes[1..7]).trim().parse().ok()?
    } else {
        lossy(&bytes[..7]).trim().parse().ok()?
    };
    let mhz = if letter_band {
        let base = match first {
            b'A' => 1200.0,
            b'B' => 2300.0,
            b'C' => 2400.0,
            b'D' => 3400.0,
            b'E' => 5600.0,
            b'F' => 5700.0,
            b'G' => 5800.0,
            b'H' => 10100.0,
            b'I' => 10200.0,
            b'J' => 10300.0,
            b'K' => 10400.0,
            b'L' => 10500.0,
            b'M' => 24000.0,
            b'N' => 24100.0,
            b'O' => 24200.0,
            _ => return None,
        };
        base + value
    } else {
        value
    };
    Some((mhz, 10))
}

const CTCSS_TONES: [(u16, f32); 50] = [
    (67, 67.0),
    (69, 69.3),
    (71, 71.9),
    (74, 74.4),
    (77, 77.0),
    (79, 79.7),
    (82, 82.5),
    (85, 85.4),
    (88, 88.5),
    (91, 91.5),
    (94, 94.8),
    (97, 97.4),
    (100, 100.0),
    (103, 103.5),
    (107, 107.2),
    (110, 110.9),
    (114, 114.8),
    (118, 118.8),
    (123, 123.0),
    (127, 127.3),
    (131, 131.8),
    (136, 136.5),
    (141, 141.3),
    (146, 146.2),
    (151, 151.4),
    (156, 156.7),
    (159, 159.8),
    (162, 162.2),
    (165, 165.5),
    (167, 167.9),
    (171, 171.3),
    (173, 173.8),
    (177, 177.3),
    (179, 179.9),
    (183, 183.5),
    (186, 186.2),
    (189, 189.9),
    (192, 192.8),
    (196, 196.6),
    (199, 199.5),
    (203, 203.5),
    (206, 206.5),
    (210, 210.7),
    (218, 218.1),
    (225, 225.7),
    (229, 229.1),
    (233, 233.6),
    (241, 241.8),
    (250, 250.3),
    (254, 254.1),
];

fn parse_std_tone(bytes: &[u8]) -> Option<(Option<f32>, bool, usize)> {
    if bytes.len() < 4 || !matches!(bytes[0], b'T' | b't' | b'C' | b'c') {
        return None;
    }
    if bytes[1..4].eq_ignore_ascii_case(b"off") {
        return Some((None, true, 4));
    }
    if matches!(bytes[1], b'0'..=b'2') && bytes[2].is_ascii_digit() && bytes[3].is_ascii_digit() {
        let value = parse_three_digits(&bytes[1..4]);
        let hz = CTCSS_TONES
            .iter()
            .find(|(code, _)| *code == value)
            .map(|(_, hz)| *hz)
            .unwrap_or(value as f32);
        return Some((Some(hz), false, 4));
    }
    None
}

fn parse_std_dcs(bytes: &[u8]) -> Option<(u16, usize)> {
    if bytes.len() < 4
        || !matches!(bytes[0], b'D' | b'd')
        || !(b'0'..=b'7').contains(&bytes[1])
        || !(b'0'..=b'7').contains(&bytes[2])
        || !(b'0'..=b'7').contains(&bytes[3])
    {
        return None;
    }
    let code = u16::from(bytes[1] - b'0') * 64
        + u16::from(bytes[2] - b'0') * 8
        + u16::from(bytes[3] - b'0');
    Some((code, 4))
}

fn parse_std_offset(bytes: &[u8]) -> Option<(i32, usize)> {
    if bytes.len() < 4 || !matches!(bytes[0], b'+' | b'-') {
        return None;
    }
    if !bytes[1].is_ascii_digit() || !bytes[2].is_ascii_digit() || !bytes[3].is_ascii_digit() {
        return None;
    }
    let value = i32::from(parse_three_digits(&bytes[1..4]));
    let signed = if bytes[0] == b'-' { -value } else { value };
    Some((signed * 10, 4))
}

fn parse_std_range(bytes: &[u8]) -> Option<(f64, usize)> {
    if bytes.len() < 4 || !matches!(bytes[0], b'R' | b'r') {
        return None;
    }
    if !bytes[1].is_ascii_digit() || !bytes[2].is_ascii_digit() {
        return None;
    }
    let value = f64::from(parse_three_digits(&bytes[1..3]));
    match bytes[3] {
        b'm' | b'M' => Some((value, 4)),
        b'k' | b'K' => Some((value * 0.621_371, 4)),
        _ => None,
    }
}

fn parse_three_digits(b: &[u8]) -> u16 {
    let mut v = 0u16;
    for &c in b {
        v = v * 10 + u16::from(c.saturating_sub(b'0'));
    }
    v
}

fn find_dao(work: &[u8], lat: f64, lon: f64) -> Option<(usize, Dao)> {
    let mut i = 0usize;
    while i + 5 <= work.len() {
        if work[i] == b'!' && work[i + 4] == b'!' {
            let kind = work[i + 1];
            let a = work[i + 2];
            let o = work[i + 3];
            if kind.is_ascii_uppercase() && kind != b'T' && a.is_ascii_digit() && o.is_ascii_digit()
            {
                let lat_offset = f64::from(a - b'0') / 60_000.0 * hemisphere_sign(lat);
                let lon_offset = f64::from(o - b'0') / 60_000.0 * hemisphere_sign(lon);
                return Some((
                    i,
                    Dao {
                        latitude_offset_deg: lat_offset,
                        longitude_offset_deg: lon_offset,
                    },
                ));
            }
            if kind.is_ascii_lowercase() && (b'!'..=b'{').contains(&a) && (b'!'..=b'{').contains(&o)
            {
                let lat_offset = f64::from(a - 33) * 1.1 / 600_000.0 * hemisphere_sign(lat);
                let lon_offset = f64::from(o - 33) * 1.1 / 600_000.0 * hemisphere_sign(lon);
                return Some((
                    i,
                    Dao {
                        latitude_offset_deg: lat_offset,
                        longitude_offset_deg: lon_offset,
                    },
                ));
            }
        }
        i += 1;
    }
    None
}

fn hemisphere_sign(v: f64) -> f64 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

// ---------------------------------------------------------------------------
// Weather
// ---------------------------------------------------------------------------

fn parse_positionless_weather(p: &mut AprsPacket, data: &[u8]) {
    p.kind = AprsKind::Weather;

    let mut offset = 1usize;
    if let Some((ts, len)) = parse_timestamp_at(&data[offset..], true) {
        // Positionless weather uses the 8-byte MDHM form, but accept the
        // 7-byte forms that some implementations emit as well.
        p.timestamp = Some(ts);
        offset += len;
    }

    let rest = &data[offset..];
    let (weather, comment, telemetry) = match parse_weather_fields(rest) {
        Some((w, end)) => {
            let (comment, telemetry) = weather_comment(&rest[end..]);
            (w, comment, telemetry)
        }
        None => (
            Weather {
                raw: lossy(rest),
                ..Default::default()
            },
            None,
            None,
        ),
    };
    p.summary = format!("{}: weather {}", p.source, weather_desc(&weather));
    p.weather = Some(weather);
    p.comment = comment;
    p.telemetry = telemetry;
}

fn parse_raw_weather(p: &mut AprsPacket, data: &[u8]) {
    p.kind = AprsKind::Weather;
    let rest = &data[1..];
    let (weather, comment, telemetry) = match parse_weather_fields(rest) {
        Some((mut w, end)) => {
            if w.raw.is_empty() {
                w.raw = lossy(rest);
            }
            let (comment, telemetry) = weather_comment(&rest[end..]);
            (w, comment, telemetry)
        }
        None => (
            Weather {
                raw: lossy(rest),
                ..Default::default()
            },
            None,
            None,
        ),
    };
    p.summary = format!("{}: raw weather: {}", p.source, weather_desc(&weather));
    p.weather = Some(weather);
    p.comment = comment;
    p.telemetry = telemetry;
}

/// Trailing weather-report comment plus any base-91 comment telemetry.
fn weather_comment(rest: &[u8]) -> (Option<String>, Option<Telemetry>) {
    let mut bytes = rest.to_vec();
    let telemetry = extract_base91_telemetry(&mut bytes);
    let start = bytes
        .iter()
        .position(|c| !c.is_ascii_whitespace() && *c != 0)
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|c| !c.is_ascii_whitespace() && *c != 0)
        .map(|i| i + 1)
        .unwrap_or(start);
    let comment = if end > start {
        Some(lossy(&bytes[start..end]))
    } else {
        None
    };
    (comment, telemetry)
}

/// Scan a weather data string (without the leading `_`, `#` or `*`).
///
/// Returns the decoded fields together with the byte offset just past the
/// last recognised field, which the caller uses to trim the human comment.
fn parse_weather_fields(b: &[u8]) -> Option<(Weather, usize)> {
    if b.is_empty() {
        return None;
    }

    let mut w = Weather::default();
    let mut found = false;
    let mut last_end = 0usize;
    let mut i = 0usize;

    // Wind is either DDD/SSS at the start or cDDDsSSS.
    if b.len() >= 7
        && b[..3].iter().all(u8::is_ascii_digit)
        && b[3] == b'/'
        && b[4..7].iter().all(u8::is_ascii_digit)
    {
        w.wind_dir_deg = Some(parse_three_digits(&b[..3]));
        w.wind_speed_mph = Some(parse_three_digits(&b[4..7]) as f32);
        i = 7;
        found = true;
        last_end = i;
    } else if b.len() >= 4 && b[0] == b'c' && b[1..4].iter().all(u8::is_ascii_digit) {
        w.wind_dir_deg = Some(parse_three_digits(&b[1..4]));
        i = 4;
        found = true;
        last_end = i;
        if b.len() >= i + 4 && b[i] == b's' && b[i + 1..i + 4].iter().all(u8::is_ascii_digit) {
            w.wind_speed_mph = Some(parse_three_digits(&b[i + 1..i + 4]) as f32);
            i += 4;
            last_end = i;
        }
    }

    while i < b.len() {
        let mut advance = None;
        match b[i] {
            b'g' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.wind_gust_mph = Some(v);
                    advance = Some(1 + n);
                }
            }
            b't' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.temperature_f = Some(v);
                    advance = Some(1 + n);
                }
            }
            b'r' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.rain_1h_in = Some(v / 100.0);
                    advance = Some(1 + n);
                }
            }
            b'p' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.rain_24h_in = Some(v / 100.0);
                    advance = Some(1 + n);
                }
            }
            b'P' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.rain_midnight_in = Some(v / 100.0);
                    advance = Some(1 + n);
                }
            }
            b'h' => {
                if let Some((v, n)) = num_field(b, i + 1, 2) {
                    w.humidity_pct = Some(if v == 0.0 { 100.0 } else { v });
                    advance = Some(1 + n);
                }
            }
            b'b' => {
                if let Some((v, n)) = num_field(b, i + 1, 5) {
                    w.pressure_hpa = Some(v / 10.0);
                    advance = Some(1 + n);
                }
            }
            b'L' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.luminosity = Some(v.max(0.0) as u32);
                    advance = Some(1 + n);
                }
            }
            b'l' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.luminosity = Some(v.max(0.0) as u32 + 1000);
                    advance = Some(1 + n);
                }
            }
            b's' => {
                if let Some((v, n)) = num_field(b, i + 1, 3) {
                    w.snow_in = Some(v);
                    advance = Some(1 + n);
                }
            }
            _ => {}
        }

        match advance {
            Some(step) => {
                found = true;
                i += step;
                last_end = i;
            }
            None => i += 1,
        }
    }

    if !found {
        return None;
    }
    w.raw = lossy(&b[..last_end.min(b.len())]);
    Some((w, last_end.min(b.len())))
}

/// Parse a signed decimal field of at most `max_len` characters.
fn num_field(b: &[u8], start: usize, max_len: usize) -> Option<(f32, usize)> {
    if start >= b.len() {
        return None;
    }
    let end = (start + max_len).min(b.len());
    let mut i = start;
    if i < end && b[i] == b'-' {
        i += 1;
    }
    let mut seen_digit = false;
    let mut seen_dot = false;
    while i < end {
        match b[i] {
            b'0'..=b'9' => {
                seen_digit = true;
                i += 1;
            }
            b'.' if !seen_dot => {
                seen_dot = true;
                i += 1;
            }
            _ => break,
        }
    }
    if !seen_digit {
        return None;
    }
    let text = std::str::from_utf8(&b[start..i]).ok()?;
    let value = text.parse::<f32>().ok()?;
    Some((value, i - start))
}

fn weather_desc(w: &Weather) -> String {
    let mut parts = Vec::new();
    if let Some(dir) = w.wind_dir_deg {
        if let Some(speed) = w.wind_speed_mph {
            parts.push(format!("wind {dir:03}/{speed:03.0} mph"));
        } else {
            parts.push(format!("wind dir {dir:03}"));
        }
    } else if let Some(speed) = w.wind_speed_mph {
        parts.push(format!("wind {speed:.0} mph"));
    }
    if let Some(g) = w.wind_gust_mph {
        parts.push(format!("gust {g:.0} mph"));
    }
    if let Some(t) = w.temperature_f {
        parts.push(format!("temp {t:.0} F"));
    }
    if let Some(r) = w.rain_1h_in {
        parts.push(format!("rain 1h {r:.2} in"));
    }
    if let Some(r) = w.rain_24h_in {
        parts.push(format!("rain 24h {r:.2} in"));
    }
    if let Some(r) = w.rain_midnight_in {
        parts.push(format!("rain midnight {r:.2} in"));
    }
    if let Some(h) = w.humidity_pct {
        parts.push(format!("humidity {h:.0}%"));
    }
    if let Some(p) = w.pressure_hpa {
        parts.push(format!("pressure {p:.1} hPa"));
    }
    if let Some(l) = w.luminosity {
        parts.push(format!("luminosity {l}"));
    }
    if let Some(s) = w.snow_in {
        parts.push(format!("snow {s:.1} in"));
    }

    if parts.is_empty() {
        if w.raw.is_empty() {
            "no data".to_string()
        } else {
            w.raw.clone()
        }
    } else {
        parts.join(", ")
    }
}

// ---------------------------------------------------------------------------
// Mic-E
// ---------------------------------------------------------------------------

fn parse_mic_e(p: &mut AprsPacket, frame: &Ax25Frame, data: &[u8]) {
    if data.len() < 9 {
        invalid_in_place(p, "Mic-E information field is shorter than 9 bytes");
        return;
    }

    let mut dest = [b' '; 6];
    for (slot, b) in dest.iter_mut().zip(frame.dest.call.bytes().take(6)) {
        *slot = b.to_ascii_uppercase();
    }

    let mut std_msg = 0u8;
    let mut cust_msg = 0u8;

    let mut digits = [0u8; 6];
    for (i, slot) in digits.iter_mut().enumerate() {
        // The three message-type bits live in destination characters 1-3;
        // characters 4-6 only carry latitude digits.
        let mask = if i < 3 { 1 << (2 - i) } else { 0 };
        let Some(d) = mic_e_digit(dest[i], mask, &mut std_msg, &mut cust_msg) else {
            invalid_in_place(
                p,
                format!(
                    "invalid Mic-E latitude character '{}' in destination",
                    char::from(dest[i])
                ),
            );
            return;
        };
        *slot = d;
    }

    let south = match dest[3] {
        b'0'..=b'9' | b'L' => true,
        b'P'..=b'Z' => false,
        c => {
            invalid_in_place(
                p,
                format!("invalid Mic-E north/south character '{}'", char::from(c)),
            );
            return;
        }
    };

    let lon_offset = match dest[4] {
        b'0'..=b'9' | b'L' => 0,
        b'P'..=b'Z' => 1,
        c => {
            invalid_in_place(
                p,
                format!(
                    "invalid Mic-E longitude offset character '{}'",
                    char::from(c)
                ),
            );
            return;
        }
    };

    if u16::from(digits[2]) * 10 + u16::from(digits[3]) >= 60 {
        invalid_in_place(
            p,
            format!(
                "Mic-E latitude minutes {}{} out of range",
                digits[2], digits[3]
            ),
        );
        return;
    }
    let mut lat = f64::from(digits[0]) * 10.0
        + f64::from(digits[1])
        + (f64::from(digits[2]) * 1000.0
            + f64::from(digits[3]) * 100.0
            + f64::from(digits[4]) * 10.0
            + f64::from(digits[5]))
            / 6000.0;
    if south {
        lat = -lat;
    }
    if !(-90.0..=90.0).contains(&lat) {
        invalid_in_place(p, format!("Mic-E latitude {lat} out of range"));
        return;
    }

    // Longitude is spread across the first three information bytes.
    let lon_deg = match data[1] {
        ch @ 118..=127 if lon_offset == 1 => Some(i32::from(ch - 118)),
        ch @ 38..=127 if lon_offset == 0 => Some(i32::from(ch - 38) + 10),
        ch @ 108..=117 if lon_offset == 1 => Some(i32::from(ch - 108) + 100),
        ch @ 38..=107 if lon_offset == 1 => Some(i32::from(ch - 38) + 110),
        _ => None,
    };
    let Some(deg) = lon_deg else {
        invalid_in_place(p, "invalid Mic-E longitude degrees byte");
        return;
    };
    let minutes = match data[2] {
        ch @ 88..=97 => Some(i32::from(ch - 88)),
        ch @ 38..=87 => Some(i32::from(ch - 38) + 10),
        _ => None,
    };
    let Some(min) = minutes else {
        invalid_in_place(p, "invalid Mic-E longitude minutes byte");
        return;
    };
    if !(28..=127).contains(&data[3]) {
        invalid_in_place(p, "invalid Mic-E longitude hundredths byte");
        return;
    }
    let hundredths = i32::from(data[3] - 28);

    let mut lon = f64::from(deg) + f64::from(min) / 60.0 + f64::from(hundredths) / 6000.0;
    let west = match dest[5] {
        b'0'..=b'9' | b'L' => false,
        b'P'..=b'Z' => true,
        c => {
            invalid_in_place(
                p,
                format!("invalid Mic-E east/west character '{}'", char::from(c)),
            );
            return;
        }
    };
    if west {
        lon = -lon;
    }
    if !(-180.0..=180.0).contains(&lon) {
        invalid_in_place(p, format!("Mic-E longitude {lon} out of range"));
        return;
    }

    let sc0 = i32::from(data[4]);
    let sc1 = i32::from(data[5]);
    let sc2 = i32::from(data[6]);
    let mut speed = (sc0 - 28) * 10 + (sc1 - 28) / 10;
    if speed >= 800 {
        speed -= 800;
    }
    let mut course = ((sc1 - 28) % 10) * 100 + (sc2 - 28);
    if course >= 400 {
        course -= 400;
    }

    let table = data[8] as char;
    let code = data[7] as char;
    let mut position = Position {
        lat,
        lon,
        ambiguity: 0,
        course_deg: if (1..=360).contains(&course) {
            Some((course % 360) as f32)
        } else {
            None
        },
        speed_kt: Some(speed.max(0) as f32),
        symbol_table: if table == '/' || table == '\\' || table.is_ascii_alphanumeric() {
            table
        } else {
            '/'
        },
        symbol_code: code,
        compressed: false,
        mice: true,
        ..Default::default()
    };

    // The remainder is a comment; the first three base-91 characters
    // followed by `}` encode altitude in metres above 10 km below sea level.
    let raw_comment = &data[9..];
    let mut comment = raw_comment;
    if raw_comment.len() >= 4
        && raw_comment[3] == b'}'
        && (b'!'..=b'{').contains(&raw_comment[0])
        && (b'!'..=b'{').contains(&raw_comment[1])
        && (b'!'..=b'{').contains(&raw_comment[2])
    {
        let meters = (i64::from(raw_comment[0] - 33) * 91 * 91
            + i64::from(raw_comment[1] - 33) * 91
            + i64::from(raw_comment[2] - 33))
            - 10_000;
        position.altitude_ft = Some((meters as f64 * 3.280_84).round() as i32);
        comment = &raw_comment[4..];
    }

    let symbol = make_symbol(position.symbol_table, code);
    let (comment, weather, telemetry) = apply_extensions(&mut position, &symbol, comment);
    position.comment = comment.clone();

    p.kind = AprsKind::MicE;
    p.summary = format!(
        "{}: Mic-E {}",
        p.source,
        position_desc(&position, comment.as_deref())
    );
    p.position = Some(position);
    p.symbol = Some(symbol);
    p.comment = comment;
    p.weather = weather;
    p.telemetry = telemetry;
}

fn mic_e_digit(c: u8, mask: u8, std_msg: &mut u8, cust_msg: &mut u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'A'..=b'J' => {
            *cust_msg |= mask;
            Some(c - b'A')
        }
        b'P'..=b'Y' => {
            *std_msg |= mask;
            Some(c - b'P')
        }
        b'K' => {
            *cust_msg |= mask;
            Some(0)
        }
        b'L' => Some(0),
        b'Z' => {
            *std_msg |= mask;
            Some(0)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Objects and items
// ---------------------------------------------------------------------------

fn parse_object(p: &mut AprsPacket, data: &[u8]) {
    if data.len() < 11 {
        invalid_in_place(p, "object report is too short");
        return;
    }

    if data[1..10].iter().any(|b| !(0x20..=0x7e).contains(b)) {
        invalid_in_place(p, "object name contains non-printable characters");
        return;
    }
    let name = trimmed_lossy(&data[1..10]);
    if name.is_empty() {
        invalid_in_place(p, "object name is empty");
        return;
    }
    let live = match data[10] {
        b'*' => true,
        b'_' => false,
        c => {
            invalid_in_place(
                p,
                format!("object live/killed indicator is 0x{c:02x}, expected '*' or '_'"),
            );
            return;
        }
    };

    let Some((ts, ts_len)) = parse_timestamp_at(&data[11..], true) else {
        invalid_in_place(p, "object report has no valid timestamp");
        return;
    };
    let pos_offset = 11 + ts_len;
    if pos_offset >= data.len() {
        invalid_in_place(p, "object report has no position");
        return;
    }

    let mut parsed = match parse_position_at(&data[pos_offset..]) {
        Ok(parsed) => parsed,
        Err(e) => {
            invalid_in_place(p, format!("object position: {e}"));
            return;
        }
    };
    if parsed.position.frequency_mhz.is_none()
        && let Some(freq) = frequency_from_name(&name)
    {
        parsed.position.frequency_mhz = Some(freq);
    }

    p.kind = AprsKind::Object;
    p.summary = format!(
        "{}: object {}{}: {}",
        p.source,
        name,
        if live { "" } else { " (killed)" },
        position_desc(&parsed.position, parsed.comment.as_deref())
    );
    p.timestamp = Some(ts);
    p.object = Some(ObjectItem {
        name,
        live,
        position: Some(parsed.position.clone()),
        symbol: Some(parsed.symbol.clone()),
        comment: parsed.comment.clone(),
    });
    p.position = Some(parsed.position);
    p.symbol = Some(parsed.symbol);
    p.comment = parsed.comment;
    p.weather = parsed.weather;
    p.telemetry = parsed.telemetry;
}

/// Object/item names that begin with a frequency in a ham band (Dire Wolf's
/// heuristic) supply a voice frequency when the comment has none.
fn frequency_from_name(name: &str) -> Option<f64> {
    let name = name.trim_start();
    let end = name
        .bytes()
        .take_while(|b| b.is_ascii_digit() || *b == b'.')
        .count();
    if end == 0 {
        return None;
    }
    let value: f64 = name[..end].parse().ok()?;
    let in_band = (144.0..=148.0).contains(&value)
        || (222.0..=225.0).contains(&value)
        || (420.0..=450.0).contains(&value)
        || (902.0..=928.0).contains(&value);
    in_band.then_some(value)
}

fn parse_item(p: &mut AprsPacket, data: &[u8]) {
    let body = &data[1..];
    // An item name is 1..=9 characters, so its terminator may be at index 9.
    let limit = body.len().min(10);
    let Some(marker) = body[..limit].iter().position(|&b| b == b'!' || b == b'_') else {
        invalid_in_place(p, "item name is not terminated by '!' or '_'");
        return;
    };
    if marker == 0 {
        invalid_in_place(p, "item name is empty");
        return;
    }
    if body[..marker].iter().any(|b| !(0x20..=0x7e).contains(b)) {
        invalid_in_place(p, "item name contains non-printable characters");
        return;
    }
    let name = trimmed_lossy(&body[..marker]);
    if name.is_empty() {
        invalid_in_place(p, "item name is empty");
        return;
    }
    let live = body[marker] == b'!';
    let pos_offset = marker + 1;
    if pos_offset >= body.len() {
        invalid_in_place(p, "item report has no position");
        return;
    }

    let mut parsed = match parse_position_at(&body[pos_offset..]) {
        Ok(parsed) => parsed,
        Err(e) => {
            invalid_in_place(p, format!("item position: {e}"));
            return;
        }
    };
    if parsed.position.frequency_mhz.is_none()
        && let Some(freq) = frequency_from_name(&name)
    {
        parsed.position.frequency_mhz = Some(freq);
    }

    p.kind = AprsKind::Item;
    p.summary = format!(
        "{}: item {}{}: {}",
        p.source,
        name,
        if live { "" } else { " (killed)" },
        position_desc(&parsed.position, parsed.comment.as_deref())
    );
    p.object = Some(ObjectItem {
        name,
        live,
        position: Some(parsed.position.clone()),
        symbol: Some(parsed.symbol.clone()),
        comment: parsed.comment.clone(),
    });
    p.position = Some(parsed.position);
    p.symbol = Some(parsed.symbol);
    p.comment = parsed.comment;
    p.weather = parsed.weather;
    p.telemetry = parsed.telemetry;
}

// ---------------------------------------------------------------------------
// Messages, status, queries
// ---------------------------------------------------------------------------

fn parse_message(p: &mut AprsPacket, data: &[u8]) {
    if data.len() < 11 {
        invalid_in_place(p, "APRS message is shorter than 11 bytes");
        return;
    }
    if data[10] != b':' {
        invalid_in_place(p, "APRS message is missing the colon after the addressee");
        return;
    }

    let addressee = trimmed_lossy(&data[1..10]);
    let mut text_bytes = &data[11..];
    let mut msg_id = None;
    if let Some(brace) = text_bytes.iter().position(|&b| b == b'{') {
        let id = trimmed_lossy(&text_bytes[brace + 1..]);
        if !id.is_empty() {
            msg_id = Some(id);
        }
        text_bytes = &text_bytes[..brace];
    }
    let mut text = trimmed_lossy(text_bytes);
    if text.is_empty() && msg_id.is_some() {
        // Keep an empty message text as an empty string, not a failure.
    }

    let mut ack = None;
    let mut rej = None;
    if let Some(rest) = text.strip_prefix("ack") {
        let id = rest.trim_end_matches('}').trim().to_string();
        if !id.is_empty() {
            ack = Some(id);
        }
    } else if let Some(rest) = text.strip_prefix("rej") {
        let id = rest.trim_end_matches('}').trim().to_string();
        if !id.is_empty() {
            rej = Some(id);
        }
    }

    let upper = addressee.to_ascii_uppercase();
    let bulletin = ["BLN", "NWS", "SKY", "CWA", "BOM"]
        .iter()
        .any(|prefix| upper.starts_with(prefix));

    p.kind = AprsKind::Message;
    p.summary = if ack.is_some() {
        format!(
            "{}: ack {} to {}",
            p.source,
            ack.as_deref().unwrap_or(""),
            addressee
        )
    } else if rej.is_some() {
        format!(
            "{}: rej {} to {}",
            p.source,
            rej.as_deref().unwrap_or(""),
            addressee
        )
    } else if bulletin {
        format!("{}: bulletin {}: {}", p.source, addressee, text)
    } else {
        format!("{}: message to {}: {}", p.source, addressee, text)
    };
    let message = AprsMessage {
        addressee,
        text: std::mem::take(&mut text),
        msg_id,
        ack,
        rej,
        bulletin,
    };
    p.telemetry_definition = parse_telemetry_definition(&message.text);
    p.message = Some(message);
}

/// Parse an APRS telemetry definition message body (`PARM.`, `UNIT.`, `EQNS.`
/// or `BITS.`), returning None for other message text.
fn parse_telemetry_definition(text: &str) -> Option<TelemetryDefinition> {
    let text = text.trim();
    let (kind, rest) = text.split_once('.')?;
    let kind_upper = kind.to_ascii_uppercase();
    match kind_upper.as_str() {
        "PARM" | "UNIT" => {
            let fields = rest
                .split(',')
                .map(str::trim)
                .filter(|field| !field.is_empty() && *field != "-")
                .map(str::to_owned)
                .collect::<Vec<_>>();
            if fields.is_empty() {
                return None;
            }
            Some(TelemetryDefinition {
                kind: kind_upper,
                fields,
                ..Default::default()
            })
        }
        "EQNS" => {
            let values: Vec<f32> = rest
                .split(',')
                .map(|field| field.trim().parse::<f32>().ok())
                .collect::<Option<_>>()?;
            if values.len() < 3 || values.len() % 3 != 0 {
                return None;
            }
            let coefficients = values
                .chunks_exact(3)
                .take(5)
                .map(|chunk| (chunk[0], chunk[1], chunk[2]))
                .collect();
            Some(TelemetryDefinition {
                kind: kind_upper,
                coefficients,
                ..Default::default()
            })
        }
        "BITS" => {
            let rest = rest.trim_start_matches(',');
            let sense: String = rest
                .chars()
                .take_while(|c| *c == '0' || *c == '1')
                .collect();
            if sense.len() != 8 {
                return None;
            }
            let after = &rest[sense.len()..];
            if !after.is_empty() && !after.starts_with(',') {
                return None;
            }
            let trailing = after.trim_start_matches([',', ' ']).trim();
            Some(TelemetryDefinition {
                kind: kind_upper,
                bit_sense: Some(sense),
                comment: (!trailing.is_empty()).then(|| trailing.to_owned()),
                ..Default::default()
            })
        }
        _ => None,
    }
}

fn parse_status(p: &mut AprsPacket, data: &[u8]) {
    let text = trimmed_lossy(&data[1..]);
    p.kind = AprsKind::Status;
    p.summary = format!("{}: status: {}", p.source, text);
    p.status = Some(text.clone());
    p.comment = if text.is_empty() { None } else { Some(text) };
}

fn parse_query(p: &mut AprsPacket, data: &[u8]) {
    let text = trimmed_lossy(&data[1..]);
    p.kind = AprsKind::Query;
    p.summary = format!("{}: query: {}", p.source, text);
}

fn parse_user_defined(p: &mut AprsPacket, data: &[u8]) {
    let text = trimmed_lossy(&data[1..]);
    p.kind = AprsKind::UserDefined;
    p.summary = format!("{}: user-defined: {}", p.source, text);
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

fn parse_telemetry(p: &mut AprsPacket, data: &[u8]) {
    // data starts with "T#".
    let body = &data[2..];
    let mut fields = body.split(|&b| b == b',');
    let Some(seq_field) = fields.next() else {
        invalid_in_place(p, "telemetry packet has no sequence number");
        return;
    };

    let mut telemetry = Telemetry::default();
    let seq_text = trimmed_lossy(seq_field);
    if !seq_text.is_empty() {
        telemetry.seq = seq_text.parse::<u32>().ok();
    }

    let mut bits_seen = false;
    let mut analog_slots = 0usize;
    let mut comment_parts: Vec<String> = Vec::new();
    for field in fields {
        // The original telemetry format has exactly five analog slots,
        // either of which may be empty when the value is unknown.
        if analog_slots < 5 && !bits_seen {
            analog_slots += 1;
            match parse_telemetry_value(field) {
                Some(value) => telemetry.values.push(value),
                // Preserve channel alignment when an analog slot is empty or
                // unparseable; NaN is the unknown value placeholder.
                None => telemetry.values.push(f32::NAN),
            }
            continue;
        }

        if !bits_seen {
            let text = trimmed_lossy(field);
            if text.is_empty() {
                bits_seen = true;
                continue;
            }
            if text.len() >= 8 && text.as_bytes()[..8].iter().all(|&c| c == b'0' || c == b'1') {
                telemetry.bits = Some(text[..8].to_string());
                let rest = text[8..].trim();
                if !rest.is_empty() {
                    comment_parts.push(rest.to_string());
                }
            } else {
                telemetry.bits = Some(text);
            }
            bits_seen = true;
        } else {
            comment_parts.push(trimmed_lossy(field));
        }
    }

    if !comment_parts.is_empty() {
        let comment = comment_parts.join(",");
        if !comment.is_empty() {
            telemetry.comment = Some(comment);
        }
    }

    p.kind = AprsKind::Telemetry;
    let mut summary = format!("{}: telemetry", p.source);
    if let Some(seq) = telemetry.seq {
        summary.push_str(&format!(" seq {seq}"));
    }
    if !telemetry.values.is_empty() {
        let values: Vec<String> = telemetry
            .values
            .iter()
            .map(|v| {
                if v.is_finite() {
                    format!("{v:.1}")
                } else {
                    "?".to_string()
                }
            })
            .collect();
        summary.push_str(&format!(": {}", values.join(", ")));
    }
    if let Some(bits) = &telemetry.bits {
        summary.push_str(&format!(" bits {bits}"));
    }
    p.summary = summary;
    p.telemetry = Some(telemetry);
}

fn parse_telemetry_value(field: &[u8]) -> Option<f32> {
    let text = trimmed_lossy(field);
    if text.is_empty() {
        return None;
    }
    if let Ok(v) = text.parse::<f32>() {
        return Some(v);
    }
    // Some trackers prefix values with a unit letter.
    let mut chars = text.char_indices();
    if let Some((_, first)) = chars.next() {
        if first.is_ascii_alphabetic() {
            let rest = &text[first.len_utf8()..];
            if let Ok(v) = rest.trim().parse::<f32>() {
                return Some(v);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// NMEA / raw GPS
// ---------------------------------------------------------------------------

fn parse_nmea(p: &mut AprsPacket, data: &[u8]) {
    let text = lossy(data);
    let text = match text.find('*') {
        Some(i) => &text[..i],
        None => &text[..],
    };
    let fields: Vec<&str> = text.split(',').collect();

    let mut lat = None;
    let mut lon = None;
    let mut altitude_m = None;
    let mut speed = None;
    let mut course = None;

    if text.starts_with("$GPGGA") || text.starts_with("$GNGGA") {
        if fields.len() >= 10 {
            let fix_quality = fields[6].trim().parse::<u8>().unwrap_or(0);
            if fix_quality > 0 {
                lat = parse_nmea_coord(fields[2], fields[3], true);
                lon = parse_nmea_coord(fields[4], fields[5], false);
                altitude_m = fields[9].parse::<f64>().ok();
            }
        }
    } else if text.starts_with("$GPRMC") || text.starts_with("$GNRMC") {
        if fields.len() >= 9 && fields[2].trim().eq_ignore_ascii_case("A") {
            lat = parse_nmea_coord(fields[3], fields[4], true);
            lon = parse_nmea_coord(fields[5], fields[6], false);
            speed = fields[7].parse::<f32>().ok();
            course = fields[8].parse::<f32>().ok();
        }
    } else if text.starts_with("$GPGLL") || text.starts_with("$GNGLL") {
        if fields.len() >= 5 {
            let status_ok = fields
                .get(6)
                .is_none_or(|status| status.trim().is_empty() || status.trim() == "A");
            if status_ok {
                lat = parse_nmea_coord(fields[1], fields[2], true);
                lon = parse_nmea_coord(fields[3], fields[4], false);
            }
        }
    }

    if let (Some(lat), Some(lon)) = (lat, lon) {
        let position = Position {
            lat,
            lon,
            symbol_table: '/',
            symbol_code: '/',
            altitude_ft: altitude_m.map(|m| (m * 3.280_84).round() as i32),
            course_deg: course,
            speed_kt: speed,
            compressed: false,
            mice: false,
            ..Default::default()
        };
        p.summary = format!("{}: GPS {:.4},{:.4}", p.source, lat, lon);
        p.position = Some(position);
    } else {
        p.summary = format!("{}: raw GPS: {}", p.source, text);
    }
    p.kind = AprsKind::Raw;
}

fn parse_nmea_coord(value: &str, hemisphere: &str, latitude: bool) -> Option<f64> {
    let raw = value.parse::<f64>().ok()?;
    if !raw.is_finite() || raw < 0.0 {
        return None;
    }
    let degrees = (raw / 100.0).trunc();
    let minutes = raw - degrees * 100.0;
    if !(0.0..60.0).contains(&minutes) {
        return None;
    }
    let upper = hemisphere.to_ascii_uppercase();
    let (negative, max_deg) = match (upper.as_str(), latitude) {
        ("N", true) => (false, 90.0),
        ("S", true) => (true, 90.0),
        ("E", false) => (false, 180.0),
        ("W", false) => (true, 180.0),
        _ => return None,
    };
    if degrees > max_deg || (degrees == max_deg && minutes > 0.0) {
        return None;
    }
    let v = degrees + minutes / 60.0;
    Some(if negative { -v } else { v })
}

// ---------------------------------------------------------------------------
// Third-party packets
// ---------------------------------------------------------------------------

fn parse_third_party(p: &mut AprsPacket, data: &[u8], depth: usize) {
    p.kind = AprsKind::ThirdParty;
    match build_inner_packet(&data[1..], depth) {
        Ok(inner) => {
            p.summary = format!("{}: third-party: {}", p.source, inner.summary);
            p.third_party = Some(Box::new(inner));
        }
        Err(e) => {
            invalid_in_place(p, format!("malformed third-party packet: {e}"));
        }
    }
}

fn build_inner_packet(inner: &[u8], depth: usize) -> Result<AprsPacket, String> {
    let colon = inner
        .iter()
        .position(|&b| b == b':')
        .ok_or_else(|| "missing ':'".to_string())?;
    let header = &inner[..colon];
    let body = &inner[colon + 1..];

    let gt = header
        .iter()
        .position(|&b| b == b'>')
        .ok_or_else(|| "missing '>'".to_string())?;
    let src_raw = &header[..gt];
    let rest = &header[gt + 1..];

    let mut parts = rest.split(|&b| b == b',');
    let dest_raw = parts
        .next()
        .ok_or_else(|| "missing destination".to_string())?;
    let digi_raw: Vec<&[u8]> = parts.collect();

    let mut src = parse_text_address(src_raw)?;
    let mut dest = parse_text_address(dest_raw)?;
    let mut digis = Vec::with_capacity(digi_raw.len());
    for (i, raw) in digi_raw.iter().enumerate() {
        let mut address = parse_text_address(raw)?;
        address.last = i + 1 == digi_raw.len();
        digis.push(address);
    }

    dest.last = false;
    src.last = digis.is_empty();

    let frame = Ax25Frame {
        dest,
        src,
        digipeaters: digis,
        control: 0x03,
        pid: Some(0xF0),
        info: body.to_vec(),
        raw: inner.to_vec(),
    };
    Ok(parse_info(&frame, depth + 1))
}

fn parse_text_address(raw: &[u8]) -> Result<Address, String> {
    let mut text = trimmed_lossy(raw);
    if text.is_empty() {
        return Err("empty callsign".to_string());
    }
    let mut used = false;
    if let Some(stripped) = text.strip_suffix('*') {
        used = true;
        text = stripped.to_string();
    }
    if text.is_empty() {
        return Err("empty callsign".to_string());
    }

    let (call, ssid) = split_call_ssid(&text);
    if call.is_empty() {
        return Err("empty callsign".to_string());
    }
    Ok(Address {
        call: call.to_ascii_uppercase(),
        ssid,
        last: false,
        c_bit: used,
    })
}

fn split_call_ssid(text: &str) -> (String, u8) {
    if let Some(pos) = text.rfind('-') {
        let (call, tail) = text.split_at(pos);
        let ssid_text = &tail[1..];
        if !ssid_text.is_empty()
            && ssid_text.len() <= 2
            && ssid_text.chars().all(|c| c.is_ascii_digit())
        {
            if let Ok(ssid) = ssid_text.parse::<u8>() {
                if ssid <= 15 {
                    return (call.to_string(), ssid);
                }
            }
        }
    }
    (text.to_string(), 0)
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn parse_timestamp_at(b: &[u8], allow_mdhm: bool) -> Option<(AprsTimestamp, usize)> {
    let two = |i: usize| -> u32 { u32::from(b[i] - b'0') * 10 + u32::from(b[i + 1] - b'0') };
    if b.len() >= 7 && b[..6].iter().all(u8::is_ascii_digit) {
        match b[6] {
            b'z' | b'/' => {
                let (day, hour, minute) = (two(0), two(2), two(4));
                if (1..=31).contains(&day) && hour <= 23 && minute <= 59 {
                    return Some((
                        AprsTimestamp {
                            kind: TimestampKind::Dhm,
                            text: lossy(&b[..7]),
                        },
                        7,
                    ));
                }
            }
            b'h' => {
                let (hour, minute, second) = (two(0), two(2), two(4));
                if hour <= 23 && minute <= 59 && second <= 59 {
                    return Some((
                        AprsTimestamp {
                            kind: TimestampKind::Hms,
                            text: lossy(&b[..7]),
                        },
                        7,
                    ));
                }
            }
            _ => {}
        }
    }
    if allow_mdhm && b.len() >= 8 && b[..8].iter().all(u8::is_ascii_digit) {
        let (month, day, hour, minute) = (two(0), two(2), two(4), two(6));
        let month_days = match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 => 29, // no year in MDHM: allow leap day
            _ => 0,
        };
        if day >= 1 && day <= month_days && hour <= 23 && minute <= 59 {
            return Some((
                AprsTimestamp {
                    kind: TimestampKind::Mdhm,
                    text: lossy(&b[..8]),
                },
                8,
            ));
        }
    }
    None
}

fn make_symbol(table: char, code: char) -> Symbol {
    Symbol {
        table,
        code,
        description: symbol_description(code),
    }
}

fn symbol_description(code: char) -> &'static str {
    match code {
        '-' => "house",
        '>' => "car",
        'k' => "truck",
        'v' => "van",
        'j' => "jeep",
        'b' => "bicycle",
        'U' => "bus",
        'p' => "pedestrian",
        'h' => "station",
        '#' => "digipeater",
        '_' => "weather station",
        'W' => "weather",
        '/' => "dot",
        'a' => "ambulance",
        'f' => "fire truck",
        'r' => "repeater",
        'D' => "D-Star",
        'S' => "satellite",
        'Y' => "yacht",
        'T' => "SSTV",
        'y' => "console",
        _ => "symbol",
    }
}

fn position_desc(pos: &Position, comment: Option<&str>) -> String {
    let mut s = format!("{:.4},{:.4}", pos.lat, pos.lon);
    if let Some(course) = pos.course_deg {
        if let Some(speed) = pos.speed_kt {
            s.push_str(&format!(" {course:03.0}/{speed:03.0}"));
        }
    }
    if let Some(alt) = pos.altitude_ft {
        s.push_str(&format!(" alt {alt} ft"));
    }
    if let Some(range) = pos.range_miles {
        s.push_str(&format!(" rng {range:.1} mi"));
    }
    if let Some(dfs) = &pos.dfs {
        s.push_str(&format!(
            " dfs {}/{} ft/{:.0} dB{}",
            dfs.strength,
            dfs.height_ft,
            dfs.gain_db,
            dfs.directivity_deg
                .map(|deg| format!("/{deg}°"))
                .unwrap_or_default()
        ));
    }
    if let Some(freq) = pos.frequency_mhz {
        s.push_str(&format!(" {freq:.3} MHz"));
    }
    if let Some(tone) = pos.tone_hz {
        s.push_str(&format!(" T{tone:.1}"));
    } else if pos.tone_off {
        s.push_str(" Toff");
    }
    if let Some(dcs) = pos.dcs_code {
        s.push_str(&format!(" D{dcs:03o}"));
    }
    if let Some(offset) = pos.offset_khz {
        s.push_str(&format!(" {offset:+} kHz"));
    }
    if pos.ambiguity > 0 {
        s.push_str(&format!(" amb {}", pos.ambiguity));
    }
    if let Some(comment) = comment {
        if !comment.is_empty() {
            s.push_str(&format!(" ({comment})"));
        }
    }
    s
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Lossy UTF-8 with trailing spaces, CR, LF and NUL removed.
fn trimmed_lossy(bytes: &[u8]) -> String {
    lossy(bytes)
        .trim_end_matches(|c| c == ' ' || c == '\r' || c == '\n' || c == '\0')
        .to_string()
}

/// Display text for the information field: lossy UTF-8 with control
/// characters rendered as `<0xNN>`.
fn escape_payload(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let code = ch as u32;
        if code < 0x20 || code == 0x7f {
            out.push_str(&format!("<0x{code:02x}>"));
        } else {
            out.push(ch);
        }
    }
    out
}
