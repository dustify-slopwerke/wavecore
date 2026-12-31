//! Smoke test for the stable `decode` CLI: build one AX.25 frame, write a
//! mono 16-bit WAV, run the real binary, and check the JSON contract.

use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

use wavecore::afsk::modulate_afsk;
use wavecore::ax25::{build_ui_frame, with_fcs};
use wavecore::hdlc::encode_bits;

const SR: f64 = 44100.0;

fn write_wav(path: &PathBuf, samples: &[f32]) {
    let data_len = samples.len() * 2;
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(b"RIFF").unwrap();
    f.write_all(&((36 + data_len) as u32).to_le_bytes())
        .unwrap();
    f.write_all(b"WAVEfmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap(); // fmt chunk size
    f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
    f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
    f.write_all(&(SR as u32).to_le_bytes()).unwrap();
    f.write_all(&(SR as u32 * 2).to_le_bytes()).unwrap(); // byte rate
    f.write_all(&2u16.to_le_bytes()).unwrap(); // block align
    f.write_all(&16u16.to_le_bytes()).unwrap(); // bits per sample
    f.write_all(b"data").unwrap();
    f.write_all(&(data_len as u32).to_le_bytes()).unwrap();
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

#[test]
fn decode_cli_emits_json() {
    let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">cli json test");
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(&raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let mut audio = vec![0.0f32; (0.1 * SR) as usize];
    audio.extend(modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0));
    audio.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));

    let path = std::env::temp_dir().join(format!("ax25_cli_{}.wav", std::process::id()));
    write_wav(&path, &audio);

    let output = Command::new(env!("CARGO_BIN_EXE_decode"))
        .arg(&path)
        .args(["--format", "json", "--quiet"])
        .output()
        .expect("running decode");
    let _ = std::fs::remove_file(&path);

    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("\"frames\":["),
        "no frames array in {stdout}"
    );
    assert!(stdout.contains("\"source\":\"N0CALL\""), "{stdout}");
    assert!(stdout.contains("\"destination\":\"APRS\""), "{stdout}");
    assert!(
        stdout.contains("\"info_text\":\">cli json test\""),
        "{stdout}"
    );
    assert_eq!(stdout.matches("\"source\":").count(), 1, "{stdout}");
    assert!(stdout.contains("\"crc_ok\":true"), "{stdout}");
}

#[test]
fn decode_cli_handles_g3ruh_9600() {
    let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">g3ruh cli json");
    let mut audio = vec![0.0f32; (0.1 * SR) as usize];
    audio.extend(wavecore::g3ruh::modulate(&with_fcs(&raw), SR, 0.7));
    audio.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));

    let path = std::env::temp_dir().join(format!("ax25_cli_9600_{}.wav", std::process::id()));
    write_wav(&path, &audio);

    let output = Command::new(env!("CARGO_BIN_EXE_decode"))
        .arg(&path)
        .args(["--baud", "9600", "--format", "json", "--quiet"])
        .output()
        .expect("running decode");
    let _ = std::fs::remove_file(&path);

    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"source\":\"N0CALL\""), "{stdout}");
    assert!(
        stdout.contains("\"info_text\":\">g3ruh cli json\""),
        "{stdout}"
    );
    assert!(stdout.contains("\"hypothesis\":\"g3ruh\""), "{stdout}");
    assert!(stdout.contains("\"crc_ok\":true"), "{stdout}");
}

#[test]
fn decode_cli_streams_g3ruh_stdin() {
    use std::process::Stdio;

    let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">decode g3ruh stdin");
    let samples = wavecore::g3ruh::modulate(&with_fcs(&raw), SR, 0.7);
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        pcm.extend_from_slice(&(((sample * 32767.0) as i16).to_le_bytes()));
    }

    let mut child = Command::new(env!("CARGO_BIN_EXE_decode"))
        .args(["--stdin", "--sample-rate", "44100", "--baud", "9600"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawning decode");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&pcm)
        .expect("writing PCM");
    let output = child.wait_with_output().expect("decode output");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(
        stdout.contains("N0CALL>APRS:>decode g3ruh stdin"),
        "{stdout}"
    );
}

#[test]
fn g3ruh_cli_streams_stdin() {
    use std::process::Stdio;

    let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">g3ruh stdin");
    let samples = wavecore::g3ruh::modulate(&with_fcs(&raw), SR, 0.7);
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        pcm.extend_from_slice(&(((sample * 32767.0) as i16).to_le_bytes()));
    }

    let mut child = Command::new(env!("CARGO_BIN_EXE_g3ruh"))
        .args(["decode", "--stdin", "--sample-rate", "44100"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawning g3ruh");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&pcm)
        .expect("writing PCM");
    let output = child.wait_with_output().expect("g3ruh output");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("N0CALL>APRS:>g3ruh stdin"), "{stdout}");
}

#[test]
fn live_send_transmits_g3ruh_silently() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "send",
            "--output-device",
            "null",
            "--no-csma",
            "--baud",
            "9600",
            "--source",
            "N0CALL-1",
            "--dest",
            "APRS",
            "--info",
            ">9600 live tx",
        ])
        .output()
        .expect("running live send");
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        // No ALSA null PCM (or no audio subsystem at all): the modulation
        // path is already covered by the g3ruh tests.
        eprintln!("skipping: live send could not open the null output: {stderr}");
        return;
    }
    assert!(stderr.contains("N0CALL-1>APRS:>9600 live tx"), "{stderr}");
}

#[test]
fn decode_cli_suppresses_bad_nmea_checksum() {
    // A CRC-valid frame whose NMEA sentence has a wrong checksum is treated
    // as a CRC collision by default.  --allow-bad-checksums overrides this.
    let info = b"$GPRMC,014602,A,3347.6444,N,11805.4981,W,000.0,108.2,231105,013.4,E*65\r\n";
    let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], info);
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(&raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let mut audio = vec![0.0f32; (0.1 * SR) as usize];
    audio.extend(modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0));
    audio.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));

    let path = std::env::temp_dir().join(format!("ax25_cli_nmea_{}.wav", std::process::id()));
    write_wav(&path, &audio);

    let run = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_decode"))
            .arg(&path)
            .args(["--format", "json", "--quiet"])
            .args(extra)
            .output()
            .expect("running decode");
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let strict = run(&[]);
    let lenient = run(&["--allow-bad-checksums"]);
    let _ = std::fs::remove_file(&path);

    assert!(!strict.contains("\"source\""), "{strict}");
    assert!(lenient.contains("\"source\":\"N0CALL\""), "{lenient}");
    assert!(lenient.contains("$GPRMC"), "{lenient}");
}

#[test]
fn decode_cli_emits_aprs_summary() {
    let raw = build_ui_frame(
        ("N0CALL", 9),
        ("APRS", 0),
        &[],
        b"!4903.50N/07201.75W>cli aprs position",
    );
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(&raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let mut audio = vec![0.0f32; (0.1 * SR) as usize];
    audio.extend(modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0));
    audio.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));

    let path = std::env::temp_dir().join(format!("ax25_cli_aprs_{}.wav", std::process::id()));
    write_wav(&path, &audio);
    let output = Command::new(env!("CARGO_BIN_EXE_decode"))
        .arg(&path)
        .args(["--format", "json", "--quiet"])
        .output()
        .expect("running decode");
    let _ = std::fs::remove_file(&path);
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"aprs_kind\":\"Position\""), "{stdout}");
    assert!(stdout.contains("\"aprs_summary\":\"N0CALL-9:"), "{stdout}");
    assert!(stdout.contains("cli aprs position"), "{stdout}");
    let doc: serde_json::Value = serde_json::from_str(&stdout).expect("valid JSON");
    let aprs = &doc["frames"][0]["aprs"];
    assert_eq!(aprs["kind"], "Position");
    assert_eq!(aprs["position"]["symbol_code"], ">");
    let lat = aprs["position"]["lat"].as_f64().expect("latitude");
    assert!((lat - 49.058_333).abs() < 0.001, "latitude {lat}");
    assert_eq!(aprs["comment"], "cli aprs position");
}

#[test]
fn decode_cli_aprs_flag_annotates_text() {
    let raw = build_ui_frame(
        ("N0CALL", 9),
        ("APRS", 0),
        &[],
        b"!4903.50N/07201.75W>text aprs",
    );
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(&raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let mut audio = vec![0.0f32; (0.1 * SR) as usize];
    audio.extend(modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0));
    audio.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));
    let path = std::env::temp_dir().join(format!("ax25_cli_aprs_txt_{}.wav", std::process::id()));
    write_wav(&path, &audio);
    let run = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_decode"))
            .arg(&path)
            .args(["--quiet"])
            .args(extra)
            .output()
            .expect("running decode");
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let plain = run(&[]);
    let annotated = run(&["--aprs"]);
    let _ = std::fs::remove_file(&path);
    assert!(
        plain.contains("N0CALL-9>APRS:!4903.50N/07201.75W>text aprs"),
        "{plain}"
    );
    assert!(!plain.contains("\t# "), "{plain}");
    assert!(
        annotated.contains("N0CALL-9>APRS:!4903.50N/07201.75W>text aprs"),
        "{annotated}"
    );
    assert!(annotated.contains("\t# N0CALL-9:"), "{annotated}");
    assert!(annotated.contains("text aprs"), "{annotated}");
}

#[test]
fn modulate_accepts_tnc2_monitor_line() {
    let path = std::env::temp_dir().join(format!("ax25_tnc2_{}.wav", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_modulate"))
        .args([
            "--tnc2",
            "N0CALL-9>APRS,WIDE1-1*:>tnc2 cli test",
            "--sample-rate",
            "44100",
            "--output",
            path.to_str().unwrap(),
            "--quiet",
        ])
        .output()
        .expect("running modulate --tnc2");
    assert!(
        output.status.success(),
        "modulate failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let decoded = Command::new(env!("CARGO_BIN_EXE_decode"))
        .args([path.to_str().unwrap(), "--format", "json", "--quiet"])
        .output()
        .expect("running decode");
    let _ = std::fs::remove_file(&path);
    assert!(
        decoded.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    let json = String::from_utf8_lossy(&decoded.stdout);
    assert!(json.contains("\"source\":\"N0CALL-9\""), "{json}");
    assert!(json.contains("\"destination\":\"APRS\""), "{json}");
    assert!(json.contains("\"info_text\":\">tnc2 cli test\""), "{json}");
    assert!(
        json.contains("\"call\":\"WIDE1\",\"ssid\":1,\"repeated\":true"),
        "{json}"
    );
    assert!(json.contains("\"crc_ok\":true"), "{json}");
}

#[test]
fn decode_cli_filters_from_and_to_callsigns() {
    fn frame_audio(src: (&str, u8), info: &[u8]) -> Vec<f32> {
        let raw = build_ui_frame(src, ("APRS", 0), &[], info);
        let mut bits = vec![true; 32];
        bits.extend(encode_bits(&with_fcs(&raw)));
        bits.extend(std::iter::repeat(true).take(32));
        let mut audio = vec![0.0f32; (0.15 * SR) as usize];
        audio.extend(modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0));
        audio.extend(std::iter::repeat(0.0).take((0.15 * SR) as usize));
        audio
    }
    let mut audio = frame_audio(("N0CALL", 0), b">first station");
    audio.extend(frame_audio(("W1ABC", 0), b">second station"));
    let path = std::env::temp_dir().join(format!("ax25_cli_filter_{}.wav", std::process::id()));
    write_wav(&path, &audio);
    let run = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_decode"))
            .arg(&path)
            .args(["--format", "json", "--quiet"])
            .args(extra)
            .output()
            .expect("running decode");
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let all = run(&[]);
    let bad = Command::new(env!("CARGO_BIN_EXE_decode"))
        .arg(&path)
        .args(["--from", "bad call"])
        .output()
        .expect("running decode with bad filter");
    assert!(!bad.status.success());
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("not a valid callsign"),
        "{}",
        String::from_utf8_lossy(&bad.stderr)
    );
    let from = run(&["--from", "W1ABC"]);
    let to = run(&["--to", "APRS"]);
    let none = run(&["--from", "N0CALL", "--to", "NODE"]);
    let from_ssid = run(&["--from", "W1ABC-0"]);
    let from_wrong_ssid = run(&["--from", "W1ABC-1"]);
    let _ = std::fs::remove_file(&path);
    assert_eq!(all.matches("\"source\":").count(), 2, "{all}");
    assert_eq!(from.matches("\"source\":").count(), 1, "{from}");
    assert!(from.contains("\"source\":\"W1ABC\""), "{from}");
    assert!(!from.contains("\"source\":\"N0CALL\""), "{from}");
    assert_eq!(to.matches("\"source\":").count(), 2, "{to}");
    assert!(!none.contains("\"source\""), "{none}");
    assert_eq!(from_ssid.matches("\"source\":").count(), 1, "{from_ssid}");
    assert!(!from_wrong_ssid.contains("\"source\""), "{from_wrong_ssid}");
}

#[test]
fn decode_cli_filters_via_digipeater() {
    fn frame_audio(digis: &[(&str, u8, bool)], info: &[u8]) -> Vec<f32> {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), digis, info);
        let mut bits = vec![true; 32];
        bits.extend(encode_bits(&with_fcs(&raw)));
        bits.extend(std::iter::repeat(true).take(32));
        let mut audio = vec![0.0f32; (0.15 * SR) as usize];
        audio.extend(modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0));
        audio.extend(std::iter::repeat(0.0).take((0.15 * SR) as usize));
        audio
    }
    let mut audio = frame_audio(&[("WIDE1", 1, true)], b">via one");
    audio.extend(frame_audio(&[], b">direct"));
    let path = std::env::temp_dir().join(format!("ax25_cli_via_{}.wav", std::process::id()));
    write_wav(&path, &audio);
    let run = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_decode"))
            .arg(&path)
            .args(["--format", "json", "--quiet"])
            .args(extra)
            .output()
            .expect("running decode");
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let all = run(&[]);
    let via = run(&["--via", "WIDE1"]);
    let via_ssid = run(&["--via", "WIDE1-1"]);
    let wrong_ssid = run(&["--via", "WIDE1-2"]);
    let _ = std::fs::remove_file(&path);
    assert_eq!(all.matches("\"source\":").count(), 2, "{all}");
    assert_eq!(via.matches("\"source\":").count(), 1, "{via}");
    assert!(via.contains(">via one"), "{via}");
    assert!(!via.contains(">direct"), "{via}");
    assert_eq!(via_ssid.matches("\"source\":").count(), 1, "{via_ssid}");
    assert!(!wrong_ssid.contains("\"source\""), "{wrong_ssid}");
}
