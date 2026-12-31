//! Shared helper for the golden real-audio tests.

use std::path::{Path, PathBuf};

use wavecore::audio::read_audio;
use wavecore::modem::{DecodeOptions, decode, default_bell202_hypotheses};

/// Decode `tests/data/<file>` with the full default ensemble and compare the
/// exact monitor strings against `expected` (order-insensitive).
pub fn assert_golden(file: &str, expected: &[&str]) {
    let dir = std::env::var_os("WAVECORE_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"));
    let path = dir.join(file);
    if !path.exists() {
        eprintln!(
            "skipping golden slice {file}: not present (see tests/data/README.md; set WAVECORE_GOLDEN_DIR)"
        );
        return;
    }
    let audio = read_audio(&path).expect("reading golden slice");
    let mono = audio.to_mono(None).expect("mono conversion");
    let sr = audio.sample_rate as f64;

    let opts = DecodeOptions {
        hypotheses: default_bell202_hypotheses(sr, 1200.0),
        correction: None,
        min_correction_phases: 1,
        dedupe_window_s: 0.25,
    };
    let frames = decode(&mono, sr, &opts);

    let mut got: Vec<String> = frames.iter().map(|f| f.ax25.to_monitor_string()).collect();
    got.sort();

    let mut want: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
    want.sort();

    assert_eq!(got, want, "golden mismatch for {file}");
}
