//! 300-baud HF AFSK (1600/1800 Hz) through the `decode` CLI, file and stdin.

use std::io::Write;
use std::process::{Command, Stdio};

use wavecore::afsk::modulate_afsk;
use wavecore::ax25::{build_ui_frame, with_fcs};
use wavecore::hdlc::encode_bits;

const SR: f64 = 44_100.0;

fn transmit(info: &[u8]) -> Vec<f32> {
    let raw = build_ui_frame(("N0CALL", 1), ("APRS", 0), &[("WIDE2", 1, false)], info);
    let mut bits = vec![true; 32];
    bits.extend(encode_bits(&with_fcs(&raw)));
    bits.extend(std::iter::repeat(true).take(32));
    let audio = modulate_afsk(&bits, SR, 300.0, 1600.0, 1800.0, 0.5, 0.0);
    let mut padded = vec![0.0f32; (0.1 * SR) as usize];
    padded.extend(audio);
    padded.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));
    padded
}

fn pcm16(audio: &[f32]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(audio.len() * 2);
    for &s in audio {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    pcm
}

fn write_wav(path: &std::path::Path, audio: &[f32]) {
    let pcm = pcm16(audio);
    let mut f = std::fs::File::create(path).unwrap();
    let data_len = pcm.len() as u32;
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(36 + data_len).to_le_bytes()).unwrap();
    f.write_all(b"WAVEfmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap();
    f.write_all(&1u16.to_le_bytes()).unwrap();
    f.write_all(&(SR as u32).to_le_bytes()).unwrap();
    f.write_all(&((SR as u32) * 2).to_le_bytes()).unwrap();
    f.write_all(&2u16.to_le_bytes()).unwrap();
    f.write_all(&16u16.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&data_len.to_le_bytes()).unwrap();
    f.write_all(&pcm).unwrap();
}

#[test]
fn hf300_file_decode() {
    let audio = transmit(b">hf300 file test");
    let path = std::env::temp_dir().join(format!("wavecore_hf300_{}.wav", std::process::id()));
    write_wav(&path, &audio);
    let output = Command::new(env!("CARGO_BIN_EXE_decode"))
        .args([
            path.to_str().unwrap(),
            "--baud",
            "300",
            "--format",
            "json",
            "--quiet",
        ])
        .output()
        .expect("running decode on HF300 WAV");
    let _ = std::fs::remove_file(&path);
    assert!(
        output.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json = String::from_utf8_lossy(&output.stdout);
    assert!(json.contains("\"source\":\"N0CALL-1\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">hf300 file test\""),
        "{json}"
    );
    assert!(json.contains("\"crc_ok\":true"), "{json}");
}

#[test]
fn hf300_stdin_stream_decode() {
    let audio = transmit(b">hf300 stream test");
    let pcm = pcm16(&audio);
    let mut child = Command::new(env!("CARGO_BIN_EXE_decode"))
        .args([
            "--stdin",
            "--sample-rate",
            "44100",
            "--input-format",
            "s16le",
            "--baud",
            "300",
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
    let json = String::from_utf8_lossy(&output.stdout);
    assert!(json.contains("\"source\":\"N0CALL-1\""), "{json}");
    assert!(
        json.contains("\"info_text\":\">hf300 stream test\""),
        "{json}"
    );
    assert!(json.contains("hf300_disc"), "{json}");
}

#[test]
fn hf300_modulate_defaults_to_hf_tones() {
    let path = std::env::temp_dir().join(format!("wavecore_hf300_mod_{}.wav", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_modulate"))
        .args([
            "--source",
            "N0CALL",
            "--dest",
            "APRS",
            "--info",
            ">hf default tones",
            "--baud",
            "300",
            "--sample-rate",
            "44100",
            "--output",
            path.to_str().unwrap(),
            "--quiet",
        ])
        .output()
        .expect("running modulate");
    assert!(
        output.status.success(),
        "modulate failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let decoded = Command::new(env!("CARGO_BIN_EXE_decode"))
        .args([
            path.to_str().unwrap(),
            "--baud",
            "300",
            "--format",
            "json",
            "--quiet",
        ])
        .output()
        .expect("running decode");
    let _ = std::fs::remove_file(&path);
    assert!(
        decoded.status.success(),
        "decode failed: {}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    let json = String::from_utf8_lossy(&decoded.stdout);
    assert!(
        json.contains("\"info_text\":\">hf default tones\""),
        "{json}"
    );
    assert!(json.contains("\"crc_ok\":true"), "{json}");
}
