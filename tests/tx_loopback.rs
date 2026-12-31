//! Transmit-to-receive loopback through the real CLIs: `modulate` writes an
//! AFSK WAV and `decode` recovers the frame.

use std::path::PathBuf;
use std::process::Command;

use wavecore::ax25::build_ui_frame;

fn temp_wav(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ax25_tx_{tag}_{}.wav", std::process::id()))
}

fn decode_json(path: &PathBuf) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_decode"))
        .arg(path)
        .args(["--format", "json", "--quiet"])
        .output()
        .expect("running decode");
    let _ = std::fs::remove_file(path);
    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn modulate(args: &[&str], path: &PathBuf) {
    let output = Command::new(env!("CARGO_BIN_EXE_modulate"))
        .args(args)
        .arg("--output")
        .arg(path)
        .arg("--quiet")
        .output()
        .expect("running modulate");
    assert!(
        output.status.success(),
        "modulate failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn cli_loopback_nominal() {
    let wav = temp_wav("nominal");
    modulate(
        &[
            "--source",
            "N0CALL-1",
            "--dest",
            "APRS",
            "--path",
            "N6EX-5,WIDE1-1",
            "--info",
            ">transmit loopback test",
        ],
        &wav,
    );
    let json = decode_json(&wav);
    assert!(json.contains("\"source\":\"N0CALL-1\""), "{json}");
    assert!(json.contains("\"destination\":\"APRS\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">transmit loopback test\""),
        "{json}"
    );
    assert!(json.contains("\"crc_ok\":true"), "{json}");
}

#[test]
fn cli_loopback_off_nominal_baud() {
    // The receiver's default ensemble includes the 1190-1195 baud bank, so a
    // slightly slow transmitter must still be decoded without being told the
    // rate.
    let wav = temp_wav("slow");
    modulate(
        &[
            "--source",
            "WA6YLB-4",
            "--dest",
            "APRS",
            "--baud",
            "1191",
            "--info",
            ">one percent slow",
        ],
        &wav,
    );
    let json = decode_json(&wav);
    assert!(json.contains("\"source\":\"WA6YLB-4\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">one percent slow\""),
        "{json}"
    );
}

#[test]
fn cli_loopback_raw_frame() {
    let frame = build_ui_frame(("K7ACS", 0), ("APU25N", 0), &[], b">raw frame input");
    let hex: String = frame.iter().map(|b| format!("{b:02x}")).collect();
    let wav = temp_wav("raw");
    modulate(&["--raw-hex", &hex], &wav);
    let json = decode_json(&wav);
    assert!(json.contains("\"source\":\"K7ACS\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">raw frame input\""),
        "{json}"
    );
}

#[test]
fn streaming_decoder_accepts_modulo_128_control_fields() {
    use wavecore::ax25::build_frame;
    use wavecore::live::LiveDecoder;
    use wavecore::tx::{AfskParams, TxTiming, build_transmission};

    // A modulo-128 I frame: one-byte N(S), then N(R) with P/F in bit 0,
    // then the PID and information.  An AX.25 v2.2 connected link produces
    // these, and the live receiver must not discard them.
    let control = [0u8, 0u8]; // N(S)=0, N(R)=0, P/F=0
    let frame = build_frame(
        ("N0CALL", 1),
        ("N0CALL", 2),
        &[],
        &control,
        Some(0xF0),
        b"extended control",
        true,
    );
    let params = AfskParams {
        sample_rate: 48_000.0,
        ..Default::default()
    };
    let samples = build_transmission(&frame, &params, &TxTiming::default());
    let mut decoder = LiveDecoder::new(48_000.0, 0, false);
    let decoded = decoder.process(&samples);
    assert_eq!(decoded.len(), 1, "modulo-128 frame was dropped");
    assert_eq!(decoded[0].data, frame);
}
