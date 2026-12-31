//! Diagnostic: compare raw demodulated bits with a known-good frame.
use anyhow::Result;
use clap::Parser;
use wavecore::afsk_mag::{MagConfig, decode_afsk_mag};
use wavecore::audio::read_audio;

#[derive(Parser)]
struct Args {
    file: std::path::PathBuf,
    start: f64,
    duration: f64,
    #[arg(long, default_value_t = 450.0)]
    cutoff: f64,
    target: String,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let audio = read_audio(&a.file)?;
    let sr = audio.sample_rate as f64;
    let mono = audio.to_mono(None)?;
    let lo = (a.start * sr) as usize;
    let hi = ((a.start + a.duration) * sr) as usize;
    let target = (0..a.target.len() / 2)
        .map(|i| u8::from_str_radix(&a.target[2 * i..2 * i + 2], 16).unwrap())
        .collect::<Vec<u8>>();
    let mut cfg = MagConfig::bell202(sr, 1200.0);
    cfg.envelope_cutoff_hz = a.cutoff;
    let hits = decode_afsk_mag(&mono[lo..hi], &cfg);
    let nb = target.len() * 8;
    println!("target {} bytes, {} bits", target.len(), nb);
    let mut shown = 0;
    for h in &hits {
        if h.frame.data.len() != target.len() {
            continue;
        }
        let mut dist = 0;
        let mut diffs = Vec::new();
        for (i, (&x, &y)) in h.frame.data.iter().zip(target.iter()).enumerate() {
            let d = x ^ y;
            dist += d.count_ones() as usize;
            for k in 0..8 {
                if d & (1 << k) != 0 {
                    diffs.push(i * 8 + k);
                }
            }
        }
        if dist <= 10 {
            let mut confs: Vec<f32> = h.frame.bits.iter().map(|b| b.confidence).collect();
            confs.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let med = confs[confs.len() / 2];
            println!(
                "dist={} t={:.3} ph={} gain={:?} mean={:.4} med={:.4} diffs={:?}",
                dist,
                h.time_s,
                h.phase,
                h.gain_db,
                h.frame.mean_confidence(),
                med,
                diffs
            );
            for &p in &diffs {
                println!(
                    "   bit {p}: conf {:.5} ratio {:.3}",
                    h.frame.bits[p].confidence,
                    h.frame.bits[p].confidence / med.max(1e-9)
                );
            }
            let rep = wavecore::fec::syndrome_correct_ax25(&h.frame, 2);
            match rep {
                Some(c) => println!(
                    "   repair: flips={:?} matches_target={}",
                    c.flips,
                    c.data == target
                ),
                None => println!("   repair: none"),
            }
            shown += 1;
            if shown > 6 {
                return Ok(());
            }
        }
    }
    println!("no close hits ({shown})");
    Ok(())
}
