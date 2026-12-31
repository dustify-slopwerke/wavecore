//! Streaming decode from raw PCM on stdin, through the real binary.

use std::io::Write;
use std::process::{Command, Stdio};

use wavecore::afsk::modulate_afsk;
use wavecore::ax25::{build_ui_frame, with_fcs};
use wavecore::hdlc::encode_bits;

const SR: f64 = 44100.0;

fn transmit(info: &[u8], baud: f64) -> Vec<f32> {
    let raw = build_ui_frame(("N0CALL", 1), ("APRS", 0), &[], info);
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(&raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let audio = modulate_afsk(&bits, SR, baud, 1200.0, 2200.0, 0.5, 0.0);
    let mut padded = vec![0.0f32; (0.1 * SR) as usize];
    padded.extend(audio);
    padded.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));
    padded
}

/// Pipe 16-bit mono PCM to `decode --stdin` and return its JSON Lines.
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
fn stream_decodes_nominal() {
    let json = stream_decode(&transmit(b">streaming loopback test", 1200.0));
    assert_eq!(json.lines().count(), 1, "{json}");
    assert!(json.contains("\"source\":\"N0CALL-1\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">streaming loopback test\""),
        "{json}"
    );
    assert!(json.contains("\"crc_ok\":true"), "{json}");
}

#[test]
fn stream_tracks_off_nominal_baud() {
    // 1185 baud is outside the receiver's fixed baud bank; only the DPLL
    // discriminator branches can follow it, and streaming includes them.
    let info: Vec<u8> = (0..80).map(|i| b'A' + (i % 26) as u8).collect();
    let json = stream_decode(&transmit(&info, 1185.0));
    assert_eq!(json.lines().count(), 1, "{json}");
    assert!(json.contains("\"source\":\"N0CALL-1\""), "{json}");
    assert!(json.contains("\"hypothesis\":\"discdpll"), "{json}");
}
