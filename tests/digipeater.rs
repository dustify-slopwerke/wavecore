//! Digipeater path rewriting through the real modulator and streaming decoder.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use wavecore::afsk::modulate_afsk;
use wavecore::ax25::{Ax25Frame, build_ui_frame, with_fcs};
use wavecore::digipeater::{Digipeater, DigipeaterConfig};
use wavecore::hdlc::encode_bits;
use wavecore::link::Callsign;

const SR: f64 = 44100.0;

fn transmit(raw: &[u8]) -> Vec<f32> {
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let audio = modulate_afsk(&bits, SR, 1200.0, 1200.0, 2200.0, 0.5, 0.0);
    let mut padded = vec![0.0f32; (0.1 * SR) as usize];
    padded.extend(audio);
    padded.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));
    padded
}

fn stream_decode(audio: &[f32]) -> String {
    let mut pcm = Vec::with_capacity(audio.len() * 2);
    for &s in audio {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    let mut child = Command::new(env!("CARGO_BIN_EXE_decode"))
        .args([
            "--stdin",
            "--sample-rate",
            "44100",
            "--input-format",
            "s16le",
            "--format",
            "json",
            "--quiet",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawning decode --stdin");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&pcm)
        .expect("writing PCM");
    let output = child.wait_with_output().expect("waiting for decode");
    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn wide2_2_rewrite_survives_audio_round_trip() {
    let raw = build_ui_frame(
        ("W1ABC", 0),
        ("APRS", 0),
        &[("WIDE2", 2, false)],
        b">digipeater loopback",
    );
    let frame = Ax25Frame::parse(&raw).expect("input parses");
    let mut cfg = DigipeaterConfig::new(Callsign::parse("N0CALL-1").unwrap());
    cfg.wide_prefixes = vec!["WIDE".into()];
    let mut digi = Digipeater::new(cfg).unwrap();
    let repeated = digi
        .process(&frame, Instant::now())
        .expect("WIDE2-2 repeats");

    let json = stream_decode(&transmit(&repeated));
    assert_eq!(json.lines().count(), 1, "{json}");
    assert!(json.contains("\"source\":\"W1ABC\""), "{json}");
    assert!(json.contains("\"destination\":\"APRS\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">digipeater loopback\""),
        "{json}"
    );
    assert!(
        json.contains("\"call\":\"N0CALL\",\"ssid\":1,\"repeated\":true"),
        "{json}"
    );
    assert!(
        json.contains("\"call\":\"WIDE2\",\"ssid\":1,\"repeated\":false"),
        "{json}"
    );
    assert!(json.contains("\"crc_ok\":true"), "{json}");
}
