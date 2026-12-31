//! Integration tests for the APRS 1.0.1 information-field parser.

use wavecore::aprs::{AprsKind, AprsPacket, Position, TimestampKind, parse_ax25};
use wavecore::ax25::{Ax25Frame, build_ui_frame};

fn parse_with(
    src: (&str, u8),
    dest: (&str, u8),
    digis: &[(&str, u8, bool)],
    info: &[u8],
) -> AprsPacket {
    let raw = build_ui_frame(src, dest, digis, info);
    let frame = Ax25Frame::parse(&raw).expect("constructed frame must parse");
    parse_ax25(&frame)
}

fn parse_info(info: &[u8]) -> AprsPacket {
    parse_with(("N0CALL", 9), ("APRS", 0), &[], info)
}

fn position(packet: &AprsPacket) -> &Position {
    packet
        .position
        .as_ref()
        .unwrap_or_else(|| panic!("expected a position, got {:?}", packet))
}

fn approx(actual: f64, expected: f64, epsilon: f64) {
    assert!(
        (actual - expected).abs() <= epsilon,
        "expected {expected} +/- {epsilon}, got {actual}"
    );
}

#[test]
fn uncompressed_position_with_extensions() {
    let packet = parse_with(
        ("N0CALL", 9),
        ("APRS", 0),
        &[("WIDE1", 1, true), ("WIDE2", 2, false)],
        b"!4903.50N/07201.75W>088/036/A=001234PHG7220Test",
    );

    assert_eq!(packet.kind, AprsKind::Position);
    assert_eq!(packet.source, "N0CALL-9");
    assert_eq!(packet.dest, "APRS");
    assert_eq!(packet.path.len(), 2);
    assert_eq!(packet.path[0].call, "WIDE1-1");
    assert!(packet.path[0].used);
    assert_eq!(packet.path[1].call, "WIDE2-2");
    assert!(!packet.path[1].used);

    let pos = position(&packet);
    approx(pos.lat, 49.058_333, 0.000_01);
    approx(pos.lon, -72.029_167, 0.000_01);
    assert_eq!(pos.ambiguity, 0);
    assert_eq!(pos.symbol_table, '/');
    assert_eq!(pos.symbol_code, '>');
    assert!(!pos.compressed);
    assert!(!pos.mice);
    assert!((pos.course_deg.unwrap() - 88.0).abs() < 0.01);
    assert!((pos.speed_kt.unwrap() - 36.0).abs() < 0.01);
    assert_eq!(pos.altitude_ft, Some(1234));

    let phg = pos.phg.as_ref().expect("PHG data should be decoded");
    assert_eq!(phg.power_w, 49);
    assert_eq!(phg.height_ft, 40);
    assert!((phg.gain_db - 2.0).abs() < 0.01);
    assert_eq!(phg.directivity_deg, None);

    assert_eq!(pos.comment.as_deref(), Some("Test"));
    assert_eq!(packet.comment.as_deref(), Some("Test"));
    assert!(packet.summary.contains("N0CALL-9"));
    assert!(packet.summary.contains("alt 1234 ft"));
    assert_eq!(packet.error, None);
}

#[test]
fn radio_range_and_dfs_extensions() {
    let packet = parse_info(b"!4903.50N/07201.75W>RNG0050DFS3225Field day");
    let pos = position(&packet);
    assert_eq!(pos.range_miles, Some(50.0));
    let dfs = pos.dfs.as_ref().expect("DFS data");
    assert_eq!(dfs.strength, 3);
    assert_eq!(dfs.height_ft, 40);
    assert!((dfs.gain_db - 2.0).abs() < 0.01);
    assert_eq!(dfs.directivity_deg, Some(225));
    assert_eq!(pos.comment.as_deref(), Some("Field day"));
    assert!(packet.summary.contains("rng 50.0 mi"));
    assert!(packet.summary.contains("dfs 3/40 ft/2 dB/225°"));

    // Compressed-position precomputed range form (`c == '{'`).
    let packet = parse_info(b"=/5L!!<*e7>{P[");
    let pos = position(&packet);
    let expected = 2.0 * 1.08f64.powf(b'P' as f64 - 33.0);
    approx(pos.range_miles.expect("compressed range"), expected, 1e-9);
    assert!(pos.dfs.is_none());
}

#[test]
fn standard_comment_frequency_tone_offset_and_range() {
    let packet = parse_info(b"!4903.50N/07201.75W>146.520MHz T100 +060 R25m Repeater");
    let pos = position(&packet);
    approx(pos.frequency_mhz.unwrap(), 146.52, 1e-6);
    assert!((pos.tone_hz.unwrap() - 100.0).abs() < 0.01);
    assert!(!pos.tone_off);
    assert_eq!(pos.dcs_code, None);
    assert_eq!(pos.offset_khz, Some(600));
    approx(pos.range_miles.unwrap(), 25.0, 1e-6);
    assert_eq!(pos.comment.as_deref(), Some("Repeater"));
    assert!(packet.summary.contains("146.520 MHz"));
    assert!(packet.summary.contains("T100.0"));
    assert!(packet.summary.contains("+600 kHz"));

    // Band-prefixed frequency, explicit no tone, DCS and km range.
    let packet = parse_info(b"!4903.50N/07201.75W>A46.520MHz Coff D023 -060 R10k test");
    let pos = position(&packet);
    approx(pos.frequency_mhz.unwrap(), 1246.52, 1e-6);
    assert!(pos.tone_hz.is_none());
    assert!(pos.tone_off);
    assert_eq!(pos.dcs_code, Some(0o23));
    assert_eq!(pos.offset_khz, Some(-600));
    approx(pos.range_miles.unwrap(), 10.0 * 0.621_371, 1e-6);
    assert_eq!(pos.comment.as_deref(), Some("test"));
}

#[test]
fn ambiguous_and_hemisphere_coordinates() {
    // Two ambiguous digits in each coordinate: 49 03.xx'N and 72 01.xx'W.
    let packet = parse_info(b"!4903.  N/07201.  W>ambiguous");
    assert_eq!(packet.kind, AprsKind::Position);
    let pos = position(&packet);
    approx(pos.lat, 49.05, 0.000_01);
    approx(pos.lon, -72.016_667, 0.000_01);
    assert_eq!(pos.ambiguity, 2);
    assert_eq!(packet.comment.as_deref(), Some("ambiguous"));

    // Southern and eastern hemispheres, fully unambiguous.
    let packet = parse_info(b"!3350.00S/15112.00E>hemispheres");
    let pos = position(&packet);
    approx(pos.lat, -33.833_333, 0.000_01);
    approx(pos.lon, 151.2, 0.000_01);
    assert_eq!(pos.ambiguity, 0);

    // An ambiguity space cannot be followed by a hundredths digit.
    let bad = parse_info(b"!490 .63N/07201.75W>gap");
    assert!(bad.position.is_none(), "accepted {:?}", bad.summary);
    assert!(bad.error.is_some());
}

#[test]
fn timestamped_positions_all_formats() {
    // Day/Hour/Minute zulu.
    let packet = parse_info(b"@092345z4903.50N/07201.75W>dhm");
    assert_eq!(packet.kind, AprsKind::PositionTimestamped);
    let ts = packet.timestamp.as_ref().expect("timestamp");
    assert_eq!(ts.kind, TimestampKind::Dhm);
    assert_eq!(ts.text, "092345z");
    approx(position(&packet).lat, 49.058_333, 0.000_01);

    // Hour/Minute/Second.
    let packet = parse_info(b"@234517h4903.50N/07201.75W>hms");
    assert_eq!(packet.kind, AprsKind::PositionTimestamped);
    let ts = packet.timestamp.as_ref().expect("timestamp");
    assert_eq!(ts.kind, TimestampKind::Hms);
    assert_eq!(ts.text, "234517h");

    // Month/Day/Hour/Minute (the 8-byte form used by positionless weather).
    let packet = parse_info(b"@100923454903.50N/07201.75W>mdhm");
    assert_eq!(packet.kind, AprsKind::PositionTimestamped);
    let ts = packet.timestamp.as_ref().expect("timestamp");
    assert_eq!(ts.kind, TimestampKind::Mdhm);
    assert_eq!(ts.text, "10092345");
    approx(position(&packet).lon, -72.029_167, 0.000_01);
}

#[test]
fn compressed_position_base91() {
    // The 13-byte block from the APRS protocol specification encodes
    // 49 deg 30.00' N, 72 deg 45.00' W.
    let packet = parse_info(b"=/5L!!<*e7>7P[");
    assert_eq!(packet.kind, AprsKind::Position);

    let pos = position(&packet);
    assert!(pos.compressed);
    assert!(!pos.mice);
    approx(pos.lat, 49.5, 0.01);
    approx(pos.lon, -72.75, 0.01);
    assert_eq!(pos.symbol_table, '/');
    assert_eq!(pos.symbol_code, '>');
    assert!((pos.course_deg.unwrap() - 88.0).abs() < 0.01);
    assert!(pos.speed_kt.unwrap() > 30.0);
    assert!(packet.summary.contains("N0CALL-9"));
}

#[test]
fn positionless_weather_fields() {
    let packet = parse_info(b"_220/004g005t077r000p000P000h50b09900");
    assert_eq!(packet.kind, AprsKind::Weather);

    let w = packet.weather.as_ref().expect("weather");
    assert_eq!(w.wind_dir_deg, Some(220));
    assert!((w.wind_speed_mph.unwrap() - 4.0).abs() < 0.01);
    assert!((w.wind_gust_mph.unwrap() - 5.0).abs() < 0.01);
    assert!((w.temperature_f.unwrap() - 77.0).abs() < 0.01);
    assert!((w.rain_1h_in.unwrap() - 0.0).abs() < 0.001);
    assert!((w.rain_24h_in.unwrap() - 0.0).abs() < 0.001);
    assert!((w.rain_midnight_in.unwrap() - 0.0).abs() < 0.001);
    assert!((w.humidity_pct.unwrap() - 50.0).abs() < 0.01);
    assert!((w.pressure_hpa.unwrap() - 990.0).abs() < 0.01);
    assert!(packet.summary.contains("N0CALL-9"));
    assert!(packet.summary.contains("temp 77 F"));

    // MDHM timestamp plus the cDDDsSSS wind form.
    let packet = parse_info(b"_10090556c220s004g005t077r000p000P000h50b09900");
    assert_eq!(packet.kind, AprsKind::Weather);
    let ts = packet.timestamp.as_ref().expect("MDHM timestamp");
    assert_eq!(ts.kind, TimestampKind::Mdhm);
    assert_eq!(ts.text, "10090556");
    let w = packet.weather.as_ref().expect("weather");
    assert_eq!(w.wind_dir_deg, Some(220));
    assert!((w.wind_speed_mph.unwrap() - 4.0).abs() < 0.01);

    // Trailing weather comment and base-91 telemetry are decoded too.
    let packet = parse_info(b"_220/004g005t077r000p000P000h50b09900|!!11|Station note");
    assert_eq!(packet.comment.as_deref(), Some("Station note"));
    let t = packet.telemetry.as_ref().expect("weather base91 telemetry");
    assert_eq!(t.seq, Some(0));
    assert_eq!(t.values, vec![1472.0]);

    let packet = parse_info(b"#220/004g005t077r000p000P000h50b09900Clear skies");
    assert_eq!(packet.kind, AprsKind::Weather);
    assert_eq!(packet.comment.as_deref(), Some("Clear skies"));
}

#[test]
fn message_with_id_ack_and_bulletin() {
    let packet = parse_info(b":N0CALL-9 :Hello there{42");
    assert_eq!(packet.kind, AprsKind::Message);
    let msg = packet.message.as_ref().expect("message");
    assert_eq!(msg.addressee, "N0CALL-9");
    assert_eq!(msg.text, "Hello there");
    assert_eq!(msg.msg_id.as_deref(), Some("42"));
    assert_eq!(msg.ack, None);
    assert!(!msg.bulletin);
    assert!(packet.summary.contains("message to N0CALL-9"));

    let packet = parse_info(b":N0CALL-9 :ack42");
    let msg = packet.message.as_ref().expect("message");
    assert_eq!(msg.ack.as_deref(), Some("42"));
    assert_eq!(msg.addressee, "N0CALL-9");

    let packet = parse_info(b":BLN1     :Test bulletin");
    let msg = packet.message.as_ref().expect("message");
    assert!(msg.bulletin);
    assert_eq!(msg.addressee, "BLN1");
    assert_eq!(msg.text, "Test bulletin");
    assert_eq!(packet.kind, AprsKind::Message);
    assert!(packet.summary.contains("bulletin"));
}

#[test]
fn object_and_item_reports() {
    let packet = parse_info(b";TEST OBJ *092345z4903.50N/07201.75W>Test object");
    assert_eq!(packet.kind, AprsKind::Object);
    let object = packet.object.as_ref().expect("object");
    assert_eq!(object.name, "TEST OBJ");
    assert!(object.live);
    let pos = object.position.as_ref().expect("object position");
    approx(pos.lat, 49.058_333, 0.000_01);
    approx(pos.lon, -72.029_167, 0.000_01);
    assert_eq!(object.symbol.as_ref().unwrap().code, '>');
    assert_eq!(object.comment.as_deref(), Some("Test object"));
    assert_eq!(packet.timestamp.as_ref().unwrap().kind, TimestampKind::Dhm);
    assert!(packet.summary.contains("object TEST OBJ"));
    assert_eq!(position(&packet).frequency_mhz, None);

    // Object/item names that start with a ham-band frequency supply one when
    // the comment has no explicit frequency.
    let packet = parse_info(b";146.52   *092345z4903.50N/07201.75W>Repeater");
    approx(position(&packet).frequency_mhz.unwrap(), 146.52, 1e-6);
    assert!(packet.summary.contains("146.520 MHz"));
    let packet = parse_info(b")445.000  !4903.50N/07201.75W>UHF");
    approx(position(&packet).frequency_mhz.unwrap(), 445.0, 1e-6);

    // Empty or non-printable object names are rejected.
    let bad = parse_info(b";         *092345z4903.50N/07201.75W>Empty");
    assert!(bad.object.is_none(), "{:?}", bad.summary);
    let bad = parse_info(b";BAD\x01NAME *092345z4903.50N/07201.75W>Ctrl");
    assert!(bad.object.is_none(), "{:?}", bad.summary);

    let packet = parse_info(b")TEST ITEM!4903.50N/07201.75W>Test item");
    assert_eq!(packet.kind, AprsKind::Item);
    let item = packet.object.as_ref().expect("item");
    assert_eq!(item.name, "TEST ITEM");
    assert!(item.live);
    let pos = item.position.as_ref().expect("item position");
    approx(pos.lat, 49.058_333, 0.000_01);
    assert_eq!(item.comment.as_deref(), Some("Test item"));
    assert!(packet.summary.contains("item TEST ITEM"));

    // Items get the same printable/non-empty name validation as objects.
    for info in [
        b")   !4903.50N/07201.75W>empty".as_slice(),
        b")\x01!4903.50N/07201.75W>ctrl".as_slice(),
    ] {
        let bad = parse_info(info);
        assert!(bad.object.is_none(), "accepted item {:?}", bad.summary);
    }
}

#[test]
fn telemetry_definition_messages() {
    let parm = parse_info(b":M0XER-3  :PARM.Vbat,Vsolar,Temp,Sat");
    let def = parm.telemetry_definition.as_ref().expect("PARM definition");
    assert_eq!(def.kind, "PARM");
    assert_eq!(def.fields, vec!["Vbat", "Vsolar", "Temp", "Sat"]);
    assert_eq!(parm.message.as_ref().unwrap().addressee, "M0XER-3");

    let unit = parse_info(b":M0XER-3  :UNIT.V,V,C,,m");
    let def = unit.telemetry_definition.as_ref().expect("UNIT definition");
    assert_eq!(def.kind, "UNIT");
    assert_eq!(def.fields, vec!["V", "V", "C", "m"]);

    let eqns = parse_info(b":M0XER-3  :EQNS.0,0.001,0,0,0.001,0,0,0.1,-273.2,0,1,0,0,1,0");
    let def = eqns.telemetry_definition.as_ref().expect("EQNS definition");
    assert_eq!(def.kind, "EQNS");
    assert_eq!(def.coefficients.len(), 5);
    assert_eq!(def.coefficients[0], (0.0, 0.001, 0.0));
    assert!((def.coefficients[2].2 + 273.2).abs() < 0.01);
    assert_eq!(def.coefficients[3], (0.0, 1.0, 0.0));

    let bits = parse_info(b":M0XER-3  :BITS.11111111,10mW research balloon");
    let def = bits.telemetry_definition.as_ref().expect("BITS definition");
    assert_eq!(def.kind, "BITS");
    assert_eq!(def.bit_sense.as_deref(), Some("11111111"));
    assert_eq!(def.comment.as_deref(), Some("10mW research balloon"));

    // Ordinary messages do not look like definitions.
    let ordinary = parse_info(b":M0XER-3  :Hello there");
    assert!(ordinary.telemetry_definition.is_none());

    // Malformed EQNS (non-numeric or incomplete triple) are rejected.
    let bad = parse_info(b":M0XER-3  :EQNS.1,x,3");
    assert!(bad.telemetry_definition.is_none());
    let incomplete = parse_info(b":M0XER-3  :EQNS.1,2,3,4");
    assert!(incomplete.telemetry_definition.is_none());

    // BITS requires eight sense bits and a comma before a comment.
    assert!(
        parse_info(b":M0XER-3  :BITS.1111")
            .telemetry_definition
            .is_none()
    );
    assert!(
        parse_info(b":M0XER-3  :BITS.11111111No comma")
            .telemetry_definition
            .is_none()
    );
    assert!(
        parse_info(b":M0XER-3  :BITS.11111111,text")
            .telemetry_definition
            .is_some()
    );
}

#[test]
fn status_report() {
    let packet = parse_info(b">Net tonight at 8pm");
    assert_eq!(packet.kind, AprsKind::Status);
    assert_eq!(packet.status.as_deref(), Some("Net tonight at 8pm"));
    assert!(packet.summary.contains("N0CALL-9"));
    assert!(packet.summary.contains("Net tonight"));
}

#[test]
fn telemetry() {
    let packet = parse_info(b"T#005,199,000,255,073,123,01101001");
    assert_eq!(packet.kind, AprsKind::Telemetry);
    let t = packet.telemetry.as_ref().expect("telemetry");
    assert_eq!(t.seq, Some(5));
    assert_eq!(t.values, vec![199.0, 0.0, 255.0, 73.0, 123.0]);
    assert_eq!(t.bits.as_deref(), Some("01101001"));
    assert_eq!(t.comment, None);
    assert!(packet.summary.contains("telemetry"));
    assert!(packet.summary.contains("seq 5"));

    let packet = parse_info(b"T#006,199,000,255,073,123,01101001Hello");
    let t = packet.telemetry.as_ref().expect("telemetry");
    assert_eq!(t.seq, Some(6));
    assert_eq!(t.bits.as_deref(), Some("01101001"));
    assert_eq!(t.comment.as_deref(), Some("Hello"));

    // Base-91 compressed comment telemetry from the spec example.
    let packet = parse_info(b"!4903.50N/07201.75W>|ss11223344{{!\"|Station");
    let t = packet.telemetry.as_ref().expect("base91 telemetry");
    assert_eq!(t.seq, Some(7544));
    assert_eq!(t.values, vec![1472.0, 1564.0, 1656.0, 1748.0, 8280.0]);
    assert_eq!(t.bits.as_deref(), Some("10000000"));
    assert_eq!(packet.comment.as_deref(), Some("Station"));
    assert_eq!(position(&packet).comment.as_deref(), Some("Station"));

    // Short base-91 telemetry has analog values only; malformed is ignored.
    let packet = parse_info(b"!4903.50N/07201.75W>|ss11|two");
    let t = packet.telemetry.as_ref().expect("base91 telemetry 2");
    assert_eq!(t.seq, Some(7544));
    assert_eq!(t.values, vec![1472.0]);
    assert_eq!(t.bits, None);
    assert_eq!(packet.comment.as_deref(), Some("two"));
    let packet = parse_info(b"!4903.50N/07201.75W>|ss1|not telemetry");
    assert!(packet.telemetry.is_none());
    assert_eq!(packet.comment.as_deref(), Some("|ss1|not telemetry"));
}

#[test]
fn third_party_recursion() {
    let packet = parse_info(b"}N0CALL-9>APRS,WIDE1-1*:!4903.50N/07201.75W>Inner");
    assert_eq!(packet.kind, AprsKind::ThirdParty);
    assert_eq!(packet.source, "N0CALL-9");

    let inner = packet.third_party.as_ref().expect("inner packet");
    assert_eq!(inner.kind, AprsKind::Position);
    assert_eq!(inner.source, "N0CALL-9");
    assert_eq!(inner.dest, "APRS");
    assert_eq!(inner.path.len(), 1);
    assert_eq!(inner.path[0].call, "WIDE1-1");
    assert!(inner.path[0].used);
    approx(inner.position.as_ref().unwrap().lat, 49.058_333, 0.000_01);
    assert_eq!(
        inner.comment.as_deref(),
        Some("Inner"),
        "comment should be decoded inside the third-party payload"
    );
    assert!(packet.summary.contains("third-party"));
}

#[test]
fn mic_e_destination_encoding() {
    // A standard MIC-E example: N 42 30.07', W 71 07.58', 12 knots,
    // course 276, truck symbol.
    let packet = parse_with(
        ("N1ZZN", 9),
        ("T2SP0W", 0),
        &[],
        b"`c_Vm6hk/`\"49}Jeff Mobile_%",
    );
    assert_eq!(packet.kind, AprsKind::MicE);
    assert_eq!(packet.source, "N1ZZN-9");

    let pos = position(&packet);
    assert!(pos.mice);
    assert!(!pos.compressed);
    approx(pos.lat, 42.501_167, 0.000_1);
    approx(pos.lon, -71.126_333, 0.000_1);
    assert!((pos.speed_kt.unwrap() - 12.0).abs() < 0.01);
    assert!((pos.course_deg.unwrap() - 276.0).abs() < 0.01);
    assert_eq!(pos.symbol_table, '/');
    assert_eq!(pos.symbol_code, 'k');
    assert_eq!(packet.symbol.as_ref().unwrap().description, "truck");
    assert!(pos.comment.as_deref().unwrap_or("").contains("Jeff Mobile"));

    // Mic-E comments also carry standard frequency/tone and PHG fields.
    let packet = parse_with(
        ("N1ZZN", 9),
        ("T2SP0W", 0),
        &[],
        b"`c_Vm6hk/146.520MHz T100 PHG7220 Mobile",
    );
    assert_eq!(packet.kind, AprsKind::MicE);
    let pos = position(&packet);
    approx(pos.frequency_mhz.unwrap(), 146.52, 1e-6);
    assert!((pos.tone_hz.unwrap() - 100.0).abs() < 0.01);
    let phg = pos.phg.as_ref().expect("Mic-E PHG");
    assert_eq!(phg.power_w, 49);
    assert_eq!(phg.height_ft, 40);
    assert_eq!(pos.comment.as_deref(), Some("Mobile"));
}

#[test]
fn raw_nmea_gps_position() {
    let packet =
        parse_info(b"$GPRMC,063909,A,3349.4302,N,11700.3721,W,43.022,89.3,291099,13.6,E*52");
    assert_eq!(packet.kind, AprsKind::Raw);
    assert_eq!(packet.error, None);
    let pos = position(&packet);
    approx(pos.lat, 33.823_837, 0.000_01);
    approx(pos.lon, -117.006_202, 0.000_01);
    assert!((pos.speed_kt.unwrap() - 43.022).abs() < 0.01);
    assert!((pos.course_deg.unwrap() - 89.3).abs() < 0.01);
    assert!(packet.summary.contains("N0CALL-9"));

    let gll = parse_info(b"$GPGLL,2554.459,N,08020.187,W,154027.281,A");
    assert_eq!(gll.kind, AprsKind::Raw);
    approx(position(&gll).lat, 25.907_65, 0.000_01);
    approx(position(&gll).lon, -80.336_45, 0.000_01);
    assert!(gll.summary.contains(": GPS "), "{}", gll.summary);

    // A void GLL fix (status V) carries no position.
    let void = parse_info(b"$GPGLL,2554.459,N,08020.187,W,154027.281,V");
    assert!(void.position.is_none());
    assert!(void.summary.contains("raw GPS"));

    // RMC status V and GGA fix quality 0 also carry no position.
    let void_rmc =
        parse_info(b"$GPRMC,063909,V,3349.4302,N,11700.3721,W,43.022,89.3,291099,13.6,E*52");
    assert!(void_rmc.position.is_none());
    let void_gga = parse_info(b"$GPGGA,102705,5157.9762,N,00029.3256,W,0,04,2.0,75.7,M,47.6,M,,");
    assert!(void_gga.position.is_none());
    let good_gga = parse_info(b"$GPGGA,102705,5157.9762,N,00029.3256,W,1,04,2.0,75.7,M,47.6,M,,");
    let pos = position(&good_gga);
    approx(pos.lat, 51.966_27, 0.000_01);
    approx(pos.lon, -0.488_76, 0.000_01);
    assert_eq!(pos.altitude_ft, Some(248));
}

#[test]
fn truncated_and_malformed_input_never_panics() {
    let valid = b"!4903.50N/07201.75W>Test";
    for len in 0..=valid.len() {
        let packet = parse_info(&valid[..len]);
        assert!(
            !packet.summary.is_empty() && packet.summary.contains("N0CALL-9"),
            "summary must be populated for truncated length {len}"
        );
    }

    let malformed: &[&[u8]] = &[
        b"",
        b"`",
        b"'",
        b"`abc",
        b":",
        b":short",
        b";",
        b")",
        b")!",
        b"T#",
        b"T#abc",
        b"T#005,1,2",
        b"}",
        b"}NOCOLON",
        b"}A>B",
        b"_",
        b"__",
        b"!",
        b"!4903.",
        b"=0000",
        b"@",
        b"@12345",
        b"$GPGGA",
        b"$GPRMC,",
        b"#",
        b"*",
        b"{",
        b"?",
        b">",
        &[0xff, 0x00, 0x41],
    ];
    for info in malformed {
        let packet = parse_info(info);
        assert!(
            !packet.summary.is_empty() && packet.summary.contains("N0CALL-9"),
            "summary must be populated for {info:?}"
        );
    }
}

#[test]
fn malformed_third_party_packet_is_invalid() {
    let raw = build_ui_frame(("N0CALL", 9), ("APRS", 0), &[], b"}NOCOLON");
    let frame = Ax25Frame::parse(&raw).unwrap();
    assert!(
        wavecore::aprs::decode_summary(&frame).is_none(),
        "malformed third-party must not be uploadable/decoded"
    );
    let packet = wavecore::aprs::parse_ax25(&frame);
    assert_eq!(packet.kind, AprsKind::Invalid);
    assert!(packet.error.is_some());
}

#[test]
fn mic_e_rejects_bad_latitude_minutes_and_destination_offsets() {
    let info = b"`c_Vm6hk/";
    // 49 degrees 99 minutes: minutes must be < 60.
    let packet = parse_with(("N0CALL", 9), ("499Y90", 0), &[], info);
    assert_eq!(packet.kind, AprsKind::Invalid, "{:?}", packet.error);
    assert!(packet.position.is_none());
    // 'A' in destination[4] is not a legal longitude-offset character.
    let packet = parse_with(("N0CALL", 9), ("490YA0", 0), &[], info);
    assert_eq!(packet.kind, AprsKind::Invalid, "{:?}", packet.error);
    assert!(packet.position.is_none());
    // 'A' in destination[5] is not a legal east/west character.
    let packet = parse_with(("N0CALL", 9), ("490Y0A", 0), &[], info);
    assert_eq!(packet.kind, AprsKind::Invalid, "{:?}", packet.error);
    assert!(packet.position.is_none());
}

#[test]
fn telemetry_empty_analog_slot_preserves_channel_alignment() {
    let packet = parse_info(b"T#005,,199,000,255,073,01101001");
    let t = packet.telemetry.as_ref().expect("telemetry");
    assert_eq!(t.values.len(), 5, "{:?}", t.values);
    assert!(t.values[0].is_nan());
    assert_eq!(&t.values[1..], &[199.0, 0.0, 255.0, 73.0]);
    assert_eq!(t.bits.as_deref(), Some("01101001"));
}

#[test]
fn dao_offset_uses_remaining_precision_digits() {
    // Uppercase DAO adds one digit below the 0.01' position resolution:
    // each step is 0.001 minute (1/60000 degree).
    let packet = parse_info(b"!4903.50N/07201.75W>!G50!");
    let pos = position(&packet);
    approx(pos.lat, 49.0 + 3.50 / 60.0 + 5.0 / 60_000.0, 1e-7);
    approx(pos.lon, -(72.0 + 1.75 / 60.0 + 0.0 / 60_000.0), 1e-7);
    // Lowercase base-91 step is 1.1/600000 degree; '0' is 15 units above
    // base-91 '!' (33), so each offset is 15 * 1.1 / 600000 degree.
    let packet = parse_info(b"!4903.50N/07201.75W>!w00!");
    let pos = position(&packet);
    let step = 15.0 * 1.1 / 600_000.0;
    approx(pos.lat, 49.0 + 3.50 / 60.0 + step, 1e-9);
    approx(pos.lon, -(72.0 + 1.75 / 60.0 + step), 1e-9);
}

#[test]
fn decode_summary_reports_aprs_kind_and_skips_raw() {
    let position = parse_with(
        ("N0CALL", 9),
        ("APRS", 0),
        &[],
        b"!4903.50N/07201.75W>summary test",
    );
    let raw = build_ui_frame(
        ("N0CALL", 9),
        ("APRS", 0),
        &[],
        b"!4903.50N/07201.75W>summary test",
    );
    let frame = Ax25Frame::parse(&raw).unwrap();
    let (kind, summary) = wavecore::aprs::decode_summary(&frame).expect("position summary");
    assert_eq!(kind, "Position");
    assert_eq!(summary, position.summary);

    let raw = build_ui_frame(("N0CALL", 9), ("NODE", 0), &[], b"\x01opaque");
    let frame = Ax25Frame::parse(&raw).unwrap();
    assert!(wavecore::aprs::decode_summary(&frame).is_none());

    let raw = build_ui_frame(("N0CALL", 9), ("APRS", 0), &[], b"\x01opaque");
    let frame = Ax25Frame::parse(&raw).unwrap();
    assert!(wavecore::aprs::decode_summary(&frame).is_none());
}

#[test]
fn decode_detail_exposes_structured_fields() {
    let raw = build_ui_frame(
        ("N0CALL", 9),
        ("APRS", 0),
        &[],
        b"!4903.50N/07201.75W>088/036/A=001234PHG7220Test",
    );
    let frame = Ax25Frame::parse(&raw).unwrap();
    let detail = wavecore::aprs::decode_detail(&frame).expect("structured detail");
    assert_eq!(detail.kind, "Position");
    let pos = detail.position.as_ref().expect("position");
    assert!((pos.lat - 49.058_333).abs() < 0.000_01);
    assert!((pos.lon + 72.029_167).abs() < 0.000_01);
    assert_eq!(pos.altitude_ft, Some(1234));
    assert_eq!(pos.symbol_code, '>');
    assert!(detail.summary.contains("N0CALL-9"));

    let json = serde_json::to_value(&detail).unwrap();
    assert_eq!(json["kind"], "Position");
    assert!((json["position"]["lat"].as_f64().unwrap() - 49.058_333).abs() < 0.000_01);

    let message = parse_info(b":N0CALL-9 :Hello there{42}");
    let raw = build_ui_frame(("W1ABC", 0), ("APRS", 0), &[], message.raw_info.as_slice());
    let frame = Ax25Frame::parse(&raw).unwrap();
    let detail = wavecore::aprs::decode_detail(&frame).unwrap();
    assert_eq!(detail.kind, "Message");
    assert_eq!(detail.message.as_ref().unwrap().text, "Hello there");
}

#[test]
fn decode_detail_includes_nested_third_party_packet() {
    let raw = build_ui_frame(
        ("W2XYZ", 0),
        ("APRS", 0),
        &[],
        b"}N0CALL-9>APRS,WIDE1-1*:!4903.50N/07201.75W>Inner",
    );
    let frame = Ax25Frame::parse(&raw).unwrap();
    let detail = wavecore::aprs::decode_detail(&frame).expect("third-party detail");
    assert_eq!(detail.kind, "ThirdParty");
    let inner = detail.third_party.as_ref().expect("nested detail");
    assert_eq!(inner.kind, "Position");
    let pos = inner.position.as_ref().expect("inner position");
    assert!((pos.lat - 49.058_333).abs() < 0.000_01);
    assert_eq!(inner.comment.as_deref(), Some("Inner"));
    let json = serde_json::to_value(&detail).unwrap();
    assert_eq!(json["third_party"]["kind"], "Position");
    assert_eq!(json["third_party"]["comment"], "Inner");
}

#[test]
fn weather_station_wind_is_not_course_speed() {
    let packet = parse_info(b"!4903.50N/07201.75W_124/000g000t036r000p000P000h50b10132");
    let pos = position(&packet);
    assert!(pos.course_deg.is_none(), "course {:?}", pos.course_deg);
    assert!(pos.speed_kt.is_none(), "speed {:?}", pos.speed_kt);
    let w = packet.weather.as_ref().expect("weather");
    assert_eq!(w.wind_dir_deg, Some(124));
    assert!((w.wind_speed_mph.unwrap() - 0.0).abs() < 0.01);
    assert!((w.temperature_f.unwrap() - 36.0).abs() < 0.01);
}

#[test]
fn mic_e_due_north_course_360() {
    // Destination T2SP0W; speed/course bytes sc0=29, sc1=')' (13 -> 3),
    // sc2='X' (60) encode course 360 (due north) and speed 11 kt.
    let info: &[u8] = b"`c_V\x1d)Xk/";
    let packet = parse_with(("N1ZZN", 9), ("T2SP0W", 0), &[], info);
    assert_eq!(packet.kind, AprsKind::MicE, "{:?}", packet.error);
    let pos = position(&packet);
    assert_eq!(pos.course_deg, Some(0.0));
    assert!((pos.speed_kt.unwrap() - 11.0).abs() < 0.01);
}

#[test]
fn rejects_invalid_coordinates_timestamps_and_nmea_ranges() {
    for info in [
        b"!4807.00E/07201.75W-".as_slice(),
        b"!4 07.00N/07201.75W-".as_slice(),
    ] {
        let p = parse_info(info);
        assert!(
            p.position.is_none(),
            "accepted {:?}",
            String::from_utf8_lossy(info)
        );
        assert!(p.error.is_some());
    }
    // Invalid DHM/MDHM timestamp ranges.
    for info in [
        b"/000000z4903.50N/07201.75W-".as_slice(),
        b"/092500z4903.50N/07201.75W-".as_slice(),
        b"/100925004903.50N/07201.75W-".as_slice(),
        b"@023010004903.50N/07201.75W-".as_slice(),
    ] {
        let p = parse_info(info);
        assert!(
            p.position.is_none(),
            "accepted {:?}",
            String::from_utf8_lossy(info)
        );
        assert!(p.error.is_some());
    }
    // Out-of-range NMEA coordinates.
    for info in [
        b"$GPGGA,123519,9500.00,N,07201.75,W,1,08,0.9,545.4,M,46.9,M,,".as_slice(),
        b"$GPGLL,2554.459,N,18500.00,E,154027.281,A".as_slice(),
        b"$GPGLL,2554.459,N,08020.187,N,154027.281,A".as_slice(),
    ] {
        let p = parse_info(info);
        assert!(
            p.position.is_none(),
            "accepted {:?}",
            String::from_utf8_lossy(info)
        );
    }
}
