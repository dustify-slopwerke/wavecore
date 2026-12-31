//! Development probe: decode a slice of an audio file with one demodulator
//! hypothesis and print statistics.  Not part of the stable CLI.

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use wavecore::afsk::{AfskConfig, decode_afsk};
use wavecore::audio::read_audio;
use wavecore::ax25::Ax25Frame;

#[derive(Parser, Debug)]
struct Args {
    file: PathBuf,
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    #[arg(long, default_value_t = 60.0)]
    duration: f64,
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    #[arg(long, default_value_t = 1200.0)]
    mark: f64,
    #[arg(long, default_value_t = 2200.0)]
    space: f64,
    #[arg(long, default_value_t = 1200.0)]
    cutoff: f64,
    #[arg(long, default_value_t = 4)]
    decim: u32,
    #[arg(long, default_value_t = 8)]
    phases: usize,
    #[arg(long, default_value_t = 0.5)]
    dc_tau: f64,
    #[arg(long, default_value_t = 0.0)]
    bias: f32,
    #[arg(long)]
    channel: Option<usize>,
    #[arg(long, default_value_t = 20)]
    show: usize,
    #[arg(long)]
    verbose: bool,
    #[arg(long)]
    dpll: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let audio = read_audio(&args.file)?;
    let mono = audio.to_mono(args.channel)?;
    let sr = audio.sample_rate as f64;
    let a = (args.start * sr) as usize;
    let b = (((args.start + args.duration) * sr) as usize).min(mono.len());
    let slice = &mono[a..b];

    let cfg = AfskConfig {
        sample_rate: sr,
        baud: args.baud,
        mark_hz: args.mark,
        space_hz: args.space,
        baseband_cutoff_hz: args.cutoff,
        decimation: args.decim,
        timing_phases: args.phases,
        dc_tau_s: args.dc_tau,
        slicer_bias: args.bias,
        prefilter: false,
        prefilter_low_hz: 700.0,
        prefilter_high_hz: 3000.0,
        dpll: args.dpll,
        pll_locked_inertia: 0.74,
        pll_searching_inertia: 0.50,
        hdlc: Default::default(),
    };
    let t0 = std::time::Instant::now();
    let hits = decode_afsk(slice, &cfg);
    let elapsed = t0.elapsed();

    let mut good = 0usize;
    let mut plausible = 0usize;
    let mut unique: HashSet<Vec<u8>> = HashSet::new();
    let mut shown = 0usize;
    for h in &hits {
        if h.frame.crc_ok {
            good += 1;
            unique.insert(h.frame.data.clone());
            if let Ok(f) = Ax25Frame::parse(&h.frame.data) {
                if f.is_plausible_corrected() {
                    plausible += 1;
                }
                if shown < args.show {
                    println!(
                        "{:9.3}s p{} {}",
                        args.start + h.time_s,
                        h.phase,
                        f.to_monitor_string()
                    );
                    shown += 1;
                }
            } else if args.verbose {
                println!("{:9.3}s p{} parse error", args.start + h.time_s, h.phase);
            }
        } else if args.verbose {
            println!(
                "{:9.3}s p{} bad crc len={}",
                args.start + h.time_s,
                h.phase,
                h.frame.bytes.len()
            );
        }
    }
    println!(
        "slice {:.1}s @ {:.0} Hz: raw_hits={} crc_ok={} plausible={} unique={} in {:.2?} ({:.1}x realtime)",
        args.duration,
        sr,
        hits.len(),
        good,
        plausible,
        unique.len(),
        elapsed,
        args.duration / elapsed.as_secs_f64()
    );
    Ok(())
}
