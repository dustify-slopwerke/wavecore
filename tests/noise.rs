//! The decoder must not manufacture frames from noise, even with CRC-aided
//! repair enabled.  Deterministic input, so a failure is reproducible.

use wavecore::fec::CorrectionConfig;
use wavecore::modem::{DecodeOptions, decode, default_bell202_hypotheses};

const SR: f64 = 44100.0;

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn white_noise(seconds: f64, amplitude: f32, seed: u32) -> Vec<f32> {
    let n = (seconds * SR) as usize;
    let mut state = seed | 1;
    (0..n)
        .map(|_| ((xorshift(&mut state) as f32 / u32::MAX as f32) - 0.5) * 2.0 * amplitude)
        .collect()
}

/// Randomly keyed 1200/2200 Hz tones with phase-continuous transitions: the
/// most flag-like non-data signal a simple tone detector will ever see.
fn random_fsk(seconds: f64, seed: u32) -> Vec<f32> {
    let n = (seconds * SR) as usize;
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0f64;
    let mut mark = true;
    while out.len() < n {
        let unit = xorshift(&mut state) as f64 / u32::MAX as f64;
        let hold = ((0.0003 + 0.0022 * unit) * SR) as usize;
        let freq = if mark { 1200.0 } else { 2200.0 };
        for _ in 0..hold.min(n - out.len()) {
            out.push((0.5 * phase.sin()) as f32);
            phase += 2.0 * std::f64::consts::PI * freq / SR;
        }
        mark = !mark;
    }
    out
}

fn assert_no_frames(audio: &[f32], label: &str) {
    let opts = DecodeOptions {
        hypotheses: default_bell202_hypotheses(SR, 1200.0),
        correction: Some(CorrectionConfig {
            max_flips: 4,
            candidate_bits: 20,
            require_ax25: true,
            max_flip_energy: 1.2,
        }),
        min_correction_phases: 1,
        dedupe_window_s: 0.25,
    };
    let frames = decode(audio, SR, &opts);
    assert!(
        frames.is_empty(),
        "{label}: manufactured {} frame(s), first: {:?}",
        frames.len(),
        frames.first().map(|f| f.ax25.to_monitor_string())
    );
}

#[test]
fn white_noise_produces_no_frames() {
    assert_no_frames(&white_noise(10.0, 0.3, 0x5EED_0001), "white noise");
}

#[test]
fn random_fsk_produces_no_frames() {
    assert_no_frames(&random_fsk(10.0, 0x5EED_0002), "random FSK");
}
