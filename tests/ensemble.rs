//! End-to-end test: build AX.25 frames, modulate them as AFSK (one at nominal
//! 1200 baud, one from a slow 1191-baud transmitter), add deterministic noise
//! and de-emphasis, and decode with the multi-hypothesis receiver.

use wavecore::afsk::{AfskConfig, modulate_afsk};
use wavecore::afsk_mag::MagConfig;
use wavecore::ax25::{build_ui_frame, with_fcs};
use wavecore::hdlc::encode_bits;
use wavecore::modem::{DecodeOptions, Detector, Hypothesis, decode};

const SR: f64 = 44100.0;

fn idle(mut bits: Vec<bool>) -> Vec<bool> {
    let mut out = vec![true; 32];
    out.append(&mut bits);
    out.extend(std::iter::repeat(true).take(32));
    out
}

fn de_emphasis(x: &[f32], fc: f64) -> Vec<f32> {
    let a = (-2.0 * std::f64::consts::PI * fc / SR).exp() as f32;
    let mut y = 0.0f32;
    x.iter()
        .map(|&v| {
            y = (1.0 - a) * v + a * y;
            y
        })
        .collect()
}

fn add_noise(x: &[f32], amplitude: f32, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    x.iter()
        .map(|&v| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = ((s as f32 / u32::MAX as f32) - 0.5) * 2.0;
            v + n * amplitude
        })
        .collect()
}

fn disc(cutoff: f64, dpll: bool) -> AfskConfig {
    let mut cfg = AfskConfig::bell202(SR);
    cfg.baseband_cutoff_hz = cutoff;
    cfg.dpll = dpll;
    cfg
}

fn mag(cutoff: f64, dpll: bool) -> MagConfig {
    let mut cfg = MagConfig::bell202(SR, 1200.0);
    cfg.envelope_cutoff_hz = cutoff;
    cfg.dpll = dpll;
    cfg
}

#[test]
fn decodes_nominal_and_off_rate_frames() {
    let nominal = build_ui_frame(
        ("N0CALL", 0),
        ("APRS", 0),
        &[],
        b">end to end test, nominal 1200 baud transmitter",
    );
    let slow = build_ui_frame(
        ("WA6YLB", 4),
        ("APRS", 0),
        &[("N6EX", 5, true)],
        b">a transmitter about one percent slow, 1191 baud",
    );

    let mut audio = vec![0.0f32; (0.1 * SR) as usize];
    audio.extend(modulate_afsk(
        &idle(encode_bits(&with_fcs(&nominal))),
        SR,
        1200.0,
        1200.0,
        2200.0,
        0.5,
        0.0,
    ));
    audio.extend(std::iter::repeat(0.0).take((0.2 * SR) as usize));
    audio.extend(modulate_afsk(
        &idle(encode_bits(&with_fcs(&slow))),
        SR,
        1191.0,
        1200.0,
        2200.0,
        0.4,
        0.0,
    ));
    audio.extend(std::iter::repeat(0.0).take((0.1 * SR) as usize));
    let audio = de_emphasis(&add_noise(&audio, 0.008, 0x5EED_1234), 400.0);

    let hypotheses = vec![
        Hypothesis {
            name: "disc".into(),
            detector: Detector::Discriminator(disc(600.0, false)),
        },
        Hypothesis {
            name: "disc_dpll".into(),
            detector: Detector::Discriminator(disc(600.0, true)),
        },
        Hypothesis {
            name: "mag".into(),
            detector: Detector::Magnitude(mag(600.0, false)),
        },
        Hypothesis {
            name: "mag_dpll".into(),
            detector: Detector::Magnitude(mag(600.0, true)),
        },
    ];
    let opts = DecodeOptions {
        hypotheses,
        correction: None,
        min_correction_phases: 1,
        dedupe_window_s: 0.25,
    };
    let frames = decode(&audio, SR, &opts);

    assert!(
        frames.iter().any(|f| f.raw == nominal),
        "nominal frame not decoded; got {} frames",
        frames.len()
    );
    assert!(
        frames.iter().any(|f| f.raw == slow),
        "1191-baud frame not decoded; got {} frames",
        frames.len()
    );
    // Both should be unique transmissions, not one frame decoded twice.
    assert_eq!(frames.len(), 2, "expected exactly two frames");
}
