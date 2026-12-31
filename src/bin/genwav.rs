use anyhow::Result;
use clap::Parser;
use wavecore::afsk::modulate_afsk;
use wavecore::audio::write_wav_mono;
use wavecore::ax25::{build_ui_frame, with_fcs};

#[derive(Parser)]
struct Args {
    out: std::path::PathBuf,
    #[arg(long, default_value_t = 1.0)]
    start: f64,
    #[arg(long, default_value = ">calibration packet")]
    text: String,
}

fn enc(f: &[u8]) -> Vec<bool> {
    let mut b = Vec::new();
    for i in 0..8 {
        b.push((0x7Eu8 >> i) & 1 != 0);
    }
    let mut ones = 0;
    for &byte in f {
        for i in 0..8 {
            let x = (byte >> i) & 1 != 0;
            b.push(x);
            if x {
                ones += 1;
                if ones == 5 {
                    b.push(false);
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }
    for i in 0..8 {
        b.push((0x7Eu8 >> i) & 1 != 0);
    }
    let mut idle = vec![true; 32];
    idle.extend(b);
    idle.extend(vec![true; 32]);
    idle
}

fn main() -> Result<()> {
    let a = Args::parse();
    let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], a.text.as_bytes());
    let bits = enc(&with_fcs(&raw));
    let audio = modulate_afsk(&bits, 44100.0, 1200.0, 1200.0, 2200.0, 0.5, 0.0);
    let sr = 44100usize;
    let mut out = vec![0.0f32; (a.start * sr as f64) as usize];
    out.extend(audio);
    out.extend(std::iter::repeat(0.0).take(sr));
    write_wav_mono(&a.out, 44100, &out)?;
    let dur = (bits.len() as f64) / 1200.0;
    println!(
        "packet start {:.3}s end {:.3}s bits {} file {:.3}s",
        a.start,
        a.start + dur,
        bits.len(),
        out.len() as f64 / sr as f64
    );
    Ok(())
}
