//! APRS beacon frame builder.
//!
//! Produces either the uncompressed APRS position report described in APRS
//! Protocol Reference 1.0.1:
//!
//! ```text
//! !DDMM.hhN/DDDMM.hhW>comment
//! ```
//!
//! where the symbol table character sits between latitude and longitude and
//! the symbol code follows longitude, an APRS status report (`>comment`), or
//! an APRS object report (`;NAME9*live` + `DDHHMMz` timestamp + position).
//! The report is wrapped as an AX.25 UI frame (PID 0xF0) with an optional
//! digipeater path, ready for the normal transmit path (which appends the
//! FCS and modulates it).

use std::time::Duration;

use crate::ax25::build_ui_frame;
use crate::link::Callsign;

/// Maximum digipeater addresses in an AX.25 frame.
const MAX_PATH: usize = 8;

/// Which APRS report a beacon transmits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BeaconKind {
    /// Uncompressed position report (`!lat/tablelon>comment`).
    #[default]
    Position,
    /// Status report (`>comment`).
    Status,
    /// Object report (`;NAME     *DDHHMMz` + position).
    Object,
}

/// Settings for a periodic APRS beacon.
#[derive(Clone, Debug, PartialEq)]
pub struct BeaconConfig {
    /// Position report, status report or object report.
    pub kind: BeaconKind,
    /// Transmitting station callsign.
    pub source: Callsign,
    /// Destination callsign (usually `APRS`).
    pub destination: Callsign,
    /// Optional digipeater path, without the H bit.
    pub path: Vec<Callsign>,
    /// Latitude in decimal degrees, north positive (position beacons).
    pub latitude: f64,
    /// Longitude in decimal degrees, east positive (position beacons).
    pub longitude: f64,
    /// Two bytes: symbol table (`/` or `\`) followed by the symbol code
    /// (position beacons).
    pub symbol: String,
    /// Free-form comment (position), status text (status) or object comment.
    pub comment: String,
    /// APRS object name (1-9 printable ASCII characters) for object beacons.
    pub object_name: String,
    /// True for a live object (`*`), false for a killed object (`_`).
    pub object_live: bool,
    /// Interval between beacons.
    pub interval: Duration,
}

impl BeaconConfig {
    /// Check the kind-specific fields, comment and path.
    pub fn validate(&self) -> Result<(), String> {
        match self.kind {
            BeaconKind::Position | BeaconKind::Object => {
                if !self.latitude.is_finite() || !(-90.0..=90.0).contains(&self.latitude) {
                    return Err(format!(
                        "latitude {} is outside -90..=90 degrees",
                        self.latitude
                    ));
                }
                if !self.longitude.is_finite() || !(-180.0..=180.0).contains(&self.longitude) {
                    return Err(format!(
                        "longitude {} is outside -180..=180 degrees",
                        self.longitude
                    ));
                }
                let symbol = self.symbol.as_bytes();
                if symbol.len() != 2 || symbol.iter().any(|b| !(0x20..=0x7e).contains(b)) {
                    return Err(format!(
                        "symbol {:?} must be two printable ASCII characters (table + code)",
                        self.symbol
                    ));
                }
            }
            BeaconKind::Status => {
                if self.comment.is_empty() {
                    return Err("status beacon requires a non-empty comment".into());
                }
            }
        }
        if self.kind == BeaconKind::Object {
            let name = self.object_name.as_bytes();
            if name.is_empty()
                || name.len() > 9
                || self.object_name.trim().is_empty()
                || name.iter().any(|b| !(0x20..=0x7e).contains(b))
            {
                return Err(format!(
                    "object name {:?} must be 1-9 printable ASCII characters",
                    self.object_name
                ));
            }
        }
        if self.path.len() > MAX_PATH {
            return Err(format!(
                "digipeater path has {} entries; AX.25 allows at most {MAX_PATH}",
                self.path.len()
            ));
        }
        if self.interval.is_zero() {
            return Err("beacon interval must be positive".into());
        }
        if self.info_field().len() > 2048 {
            return Err("beacon information field exceeds 2048 bytes".into());
        }
        Ok(())
    }

    /// The APRS information field, e.g. `!4304.63N/07904.54W>hello`,
    /// `>status text` or an object report.
    pub fn info_field(&self) -> Vec<u8> {
        let timestamp = aprs_timestamp_now();
        self.info_field_with_timestamp(&timestamp)
    }

    fn position_body(&self) -> String {
        format!(
            "{}{}{}{}",
            format_latitude(self.latitude),
            self.symbol.as_bytes().first().copied().unwrap_or(b'/') as char,
            format_longitude(self.longitude),
            self.symbol.as_bytes().get(1).copied().unwrap_or(b'>') as char,
        )
    }

    fn info_field_with_timestamp(&self, timestamp: &str) -> Vec<u8> {
        match self.kind {
            BeaconKind::Status => {
                let mut out = vec![b'>'];
                out.extend_from_slice(self.comment.as_bytes());
                out
            }
            BeaconKind::Position => {
                let mut out = format!("!{}", self.position_body()).into_bytes();
                out.extend_from_slice(self.comment.as_bytes());
                out
            }
            BeaconKind::Object => {
                let name = format!("{:<9}", self.object_name);
                let mut out = format!(
                    ";{}{}{}{}",
                    name,
                    if self.object_live { '*' } else { '_' },
                    timestamp,
                    self.position_body()
                )
                .into_bytes();
                out.extend_from_slice(self.comment.as_bytes());
                out
            }
        }
    }

    /// Build the complete AX.25 UI frame bytes (without FCS).
    pub fn frame(&self) -> Vec<u8> {
        let digis: Vec<(&str, u8, bool)> = self
            .path
            .iter()
            .map(|c| (c.call.as_str(), c.ssid, false))
            .collect();
        build_ui_frame(
            (&self.source.call, self.source.ssid),
            (&self.destination.call, self.destination.ssid),
            &digis,
            &self.info_field(),
        )
    }
}

fn aprs_timestamp_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    aprs_timestamp(secs)
}

/// Format seconds since the Unix epoch as `DDHHMMz` (UTC).
fn aprs_timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let second_of_day = (secs % 86_400) as u32;
    let hour = second_of_day / 3_600;
    let minute = (second_of_day % 3_600) / 60;
    // Civil day-of-month from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    format!("{day:02}{hour:02}{minute:02}z")
}

/// Format latitude as `DDMM.hhN` (7 characters plus hemisphere is 8 total).
fn format_latitude(lat: f64) -> String {
    format_coord(lat, 2, 'N', 'S')
}

/// Format longitude as `DDDMM.hhE` (8 characters plus hemisphere is 9 total).
fn format_longitude(lon: f64) -> String {
    format_coord(lon, 3, 'E', 'W')
}

fn format_coord(value: f64, deg_width: usize, positive: char, negative: char) -> String {
    let abs = value.abs();
    // Round to hundredths of a minute first so 59.996' carries into degrees.
    let total = (abs * 6000.0).round() as u64;
    let deg = total / 6000;
    let rem = total % 6000;
    let minutes = rem / 100;
    let frac = rem % 100;
    let hemisphere = if value < 0.0 { negative } else { positive };
    format!(
        "{:0width$}{:02}.{:02}{}",
        deg,
        minutes,
        frac,
        hemisphere,
        width = deg_width
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::Ax25Frame;

    fn beacon(lat: f64, lon: f64) -> BeaconConfig {
        BeaconConfig {
            kind: BeaconKind::Position,
            source: Callsign::parse("N0CALL-9").unwrap(),
            destination: Callsign::parse("APRS").unwrap(),
            path: vec![
                Callsign::parse("WIDE1-1").unwrap(),
                Callsign::parse("WIDE2-1").unwrap(),
            ],
            latitude: lat,
            longitude: lon,
            symbol: "/>".into(),
            comment: "test beacon".into(),
            object_name: String::new(),
            object_live: true,
            interval: Duration::from_secs(600),
        }
    }

    #[test]
    fn coordinates_format_uncompressed_aprs() {
        let b = beacon(43.0771, -79.0757);
        assert_eq!(
            String::from_utf8(b.info_field()).unwrap(),
            "!4304.63N/07904.54W>test beacon"
        );
    }

    #[test]
    fn hemispheres_and_zero_padding() {
        let b = beacon(-33.8688, 151.2093);
        assert_eq!(
            String::from_utf8(b.info_field()).unwrap(),
            "!3352.13S/15112.56E>test beacon"
        );
        assert_eq!(format_latitude(0.0), "0000.00N");
        assert_eq!(format_longitude(0.0), "00000.00E");
        assert_eq!(format_latitude(5.5), "0530.00N");
        assert_eq!(format_longitude(-5.5), "00530.00W");
    }

    #[test]
    fn rounding_carries_into_degrees() {
        // 89.99999 degrees rounds to 90 00.00, not 89 60.00.
        assert_eq!(format_latitude(89.99999), "9000.00N");
        assert_eq!(format_longitude(179.99999), "18000.00E");
        assert_eq!(format_latitude(-89.99999), "9000.00S");
    }

    #[test]
    fn frame_is_a_ui_aprs_position_report() {
        let b = beacon(43.0771, -79.0757);
        let raw = b.frame();
        let parsed = Ax25Frame::parse(&raw).unwrap();
        assert_eq!(parsed.src.display(), "N0CALL-9");
        assert_eq!(parsed.dest.call, "APRS");
        assert_eq!(parsed.control, 0x03);
        assert_eq!(parsed.pid, Some(0xF0));
        assert_eq!(
            parsed
                .digipeaters
                .iter()
                .map(|d| d.display())
                .collect::<Vec<_>>(),
            vec!["WIDE1-1", "WIDE2-1"]
        );
        assert_eq!(
            String::from_utf8(parsed.info).unwrap(),
            "!4304.63N/07904.54W>test beacon"
        );
    }

    #[test]
    fn validation_rejects_bad_fields() {
        for (lat, lon) in [
            (90.0001, 0.0),
            (-90.1, 0.0),
            (0.0, 180.0001),
            (0.0, -181.0),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
        ] {
            let b = beacon(lat, lon);
            assert!(b.validate().is_err(), "{lat}, {lon} should fail");
        }
        for symbol in ["", "/", "/>>", "\u{7f}>", "\n>"] {
            let mut b = beacon(0.0, 0.0);
            b.symbol = symbol.into();
            assert!(b.validate().is_err(), "{symbol:?} should fail");
        }
        let mut b = beacon(0.0, 0.0);
        b.interval = Duration::ZERO;
        assert!(b.validate().is_err());

        let mut b = beacon(0.0, 0.0);
        b.path = (0..9)
            .map(|_| Callsign::parse("WIDE2-1").unwrap())
            .collect();
        assert!(b.validate().is_err());
    }

    #[test]
    fn status_beacon_builds_status_frame() {
        let mut b = beacon(0.0, 0.0);
        b.kind = BeaconKind::Status;
        b.latitude = f64::NAN; // not used by status reports
        b.longitude = 999.0;
        b.symbol = "bad".into();
        b.comment = "Monitoring 144.390 FM".into();
        b.validate().expect("status beacon validates");
        assert_eq!(b.info_field(), b">Monitoring 144.390 FM");
        let parsed = Ax25Frame::parse(&b.frame()).unwrap();
        assert_eq!(parsed.control, 0x03);
        assert_eq!(parsed.pid, Some(0xF0));
        assert_eq!(parsed.info, b">Monitoring 144.390 FM");

        b.comment.clear();
        assert!(b.validate().is_err());
    }

    #[test]
    fn object_beacon_formats_live_and_killed_reports() {
        let mut b = beacon(43.0771, -79.0757);
        b.kind = BeaconKind::Object;
        b.object_name = "TEST OBJ".into();
        b.comment = "Test object".into();
        b.validate().expect("object beacon validates");
        assert_eq!(
            String::from_utf8(b.info_field_with_timestamp("092345z")).unwrap(),
            ";TEST OBJ *092345z4304.63N/07904.54W>Test object"
        );
        b.object_live = false;
        assert_eq!(
            String::from_utf8(b.info_field_with_timestamp("092345z")).unwrap(),
            ";TEST OBJ _092345z4304.63N/07904.54W>Test object"
        );
        let parsed = Ax25Frame::parse(&b.frame()).unwrap();
        assert_eq!(parsed.pid, Some(0xF0));
        assert!(parsed.info.starts_with(b";TEST OBJ _"));
    }

    #[test]
    fn object_name_validation_and_nine_char_padding() {
        for bad in ["", "   ", "TOO LONG NAME", "bad\nname", "caf\u{e9}"] {
            let mut b = beacon(0.0, 0.0);
            b.kind = BeaconKind::Object;
            b.object_name = bad.into();
            assert!(b.validate().is_err(), "{bad:?} should fail");
        }
        let mut b = beacon(0.0, 0.0);
        b.kind = BeaconKind::Object;
        b.object_name = "NINECHARS".into();
        b.comment.clear();
        assert!(b.validate().is_ok());
        assert_eq!(
            String::from_utf8(b.info_field_with_timestamp("092345z")).unwrap(),
            ";NINECHARS*092345z0000.00N/00000.00E>"
        );
    }

    #[test]
    fn aprs_timestamp_formats_utc_ddhhmmz() {
        assert_eq!(aprs_timestamp(0), "010000z");
        assert_eq!(aprs_timestamp(86_400), "020000z");
        assert_eq!(aprs_timestamp(1_700_000_000), "142213z");
    }

    #[test]
    fn validation_accepts_typical_config() {
        assert!(beacon(43.0771, -79.0757).validate().is_ok());
        let mut b = beacon(-90.0, 180.0);
        b.path.clear();
        b.symbol = "\\#".into();
        b.comment.clear();
        assert!(b.validate().is_ok());
    }
}
