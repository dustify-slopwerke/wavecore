//! Benchmark / bulk decode utility used during development.
//!
//! Decodes a file (or slice) with an ensemble of hypotheses, optionally
//! applies soft-decision CRC repair, and prints a summary.  With --dump it
//! writes one line per merged frame: time<TAB>hex<TAB>flags.

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use wavecore::afsk::AfskConfig;
use wavecore::afsk_mag::MagConfig;
use wavecore::audio::read_audio;
use wavecore::fec::CorrectionConfig;
use wavecore::modem::{DecodeOptions, Detector, Hypothesis, decode};

#[derive(Parser, Debug)]
struct Args {
    file: PathBuf,
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    #[arg(long, default_value_t = 1e9)]
    duration: f64,
    #[arg(long, default_value = "400,500,600,700,800,1000")]
    cutoffs: String,
    #[arg(long, default_value = "450,600,800")]
    mag_cutoffs: String,
    #[arg(long)]
    no_mag: bool,
    #[arg(long)]
    no_disc: bool,
    #[arg(long, default_value = "-6,-3.8,-1.5,0.8,3.0,5.3,7.5,9.8,12.0")]
    gains_db: String,
    #[arg(long)]
    no_adaptive_gain: bool,
    #[arg(long)]
    no_combine_gains: bool,
    #[arg(long, default_value = "1190,1191,1192,1193,1194,1195")]
    baud_bank: String,
    #[arg(long)]
    no_baud_bank: bool,
    #[arg(long)]
    rrc: bool,
    #[arg(long, default_value_t = 0.2)]
    rrc_alpha: f32,
    #[arg(long, default_value_t = 2.8)]
    rrc_span: f32,
    #[arg(long, default_value_t = 0)]
    shelf_stages: usize,
    #[arg(long, default_value_t = 900.0)]
    shelf_corner: f64,
    #[arg(long, default_value_t = 9.0)]
    shelf_gain: f32,
    #[arg(long, default_value_t = 12)]
    pre_hp_order: usize,
    #[arg(long, default_value_t = 8)]
    pre_lp_order: usize,
    #[arg(long, default_value_t = 1000.0)]
    pre_high: f64,
    #[arg(long, default_value_t = 2600.0)]
    pre_low: f64,
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    #[arg(long, default_value_t = 8)]
    phases: usize,
    #[arg(long, default_value_t = 1.0)]
    window: f32,
    #[arg(long, default_value_t = 4)]
    decim: u32,
    #[arg(long, default_value_t = 0.0)]
    freq_offset: f64,
    /// Track bit timing with a Dire Wolf-style DPLL instead of fixed timing.
    #[arg(long)]
    dpll: bool,
    /// Add DPLL magnitude-detector branches alongside the fixed ones.
    #[arg(long)]
    dpll_extra: bool,
    /// Give every magnitude gain stream its own DPLL.
    #[arg(long)]
    dpll_per_gain: bool,
    /// Extra samples a slicer sign change must persist before nudging the
    /// DPLL (0 = react to the first changed sample).
    #[arg(long, default_value_t = 0)]
    pll_debounce: usize,
    /// 0 = off, 1 = one bit, 2 = two bits, 3 = three bits.
    #[arg(long, default_value_t = 0)]
    fix: usize,
    #[arg(long, default_value_t = 20)]
    candidate_bits: usize,
    #[arg(long)]
    fuzzy: bool,
    #[arg(long)]
    dump: Option<PathBuf>,
    #[arg(long)]
    dump_raw: Option<PathBuf>,
    /// Write one line per merged frame: time<TAB>monitor-string.
    #[arg(long)]
    dump_text: Option<PathBuf>,
    #[arg(long)]
    channel: Option<usize>,
    #[arg(long)]
    quiet: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let audio = read_audio(&args.file)?;
    let mono = audio.to_mono(args.channel)?;
    let sr = audio.sample_rate as f64;
    let a = (args.start * sr) as usize;
    let b = (((args.start + args.duration) * sr) as usize).min(mono.len());
    let slice = &mono[a.min(mono.len())..b];

    let mut hdlc = wavecore::hdlc::HdlcConfig::default();
    hdlc.fuzzy_flags = args.fuzzy;
    let mut hypotheses = Vec::new();
    if !args.no_disc {
        for (i, c) in args.cutoffs.split(',').enumerate() {
            let cutoff: f64 = c.trim().parse()?;
            hypotheses.push(Hypothesis {
                name: format!("disc{i}_c{cutoff:.0}"),
                detector: Detector::Discriminator(AfskConfig {
                    sample_rate: sr,
                    baud: args.baud,
                    mark_hz: 1200.0,
                    space_hz: 2200.0,
                    baseband_cutoff_hz: cutoff,
                    decimation: args.decim,
                    timing_phases: args.phases,
                    dc_tau_s: 0.0,
                    slicer_bias: 0.0,
                    prefilter: false,
                    prefilter_low_hz: 700.0,
                    prefilter_high_hz: 3000.0,
                    dpll: args.dpll,
                    pll_locked_inertia: 0.74,
                    pll_searching_inertia: 0.50,
                    hdlc: hdlc.clone(),
                }),
            });
        }
    }
    if !args.no_mag {
        let gains: Vec<f32> = args
            .gains_db
            .split(',')
            .map(|g| g.trim().parse::<f32>())
            .collect::<Result<_, _>>()?;
        for (i, c) in args.mag_cutoffs.split(',').enumerate() {
            let cutoff: f64 = c.trim().parse()?;
            hypotheses.push(Hypothesis {
                name: format!("mag{i}_c{cutoff:.0}"),
                detector: Detector::Magnitude(MagConfig {
                    sample_rate: sr,
                    baud: args.baud,
                    mark_hz: 1200.0,
                    space_hz: 2200.0,
                    freq_offset_hz: args.freq_offset,
                    decimation: args.decim,
                    envelope_cutoff_hz: cutoff,
                    rrc: if args.rrc {
                        Some((args.rrc_alpha, args.rrc_span))
                    } else {
                        None
                    },
                    prefilter: true,
                    prefilter_low_hz: args.pre_low,
                    prefilter_high_hz: args.pre_high,
                    prefilter_hp_order: args.pre_hp_order,
                    prefilter_lp_order: args.pre_lp_order,
                    shelf_stages: args.shelf_stages,
                    shelf_corner_hz: args.shelf_corner,
                    shelf_gain_db: args.shelf_gain,
                    window_fraction: args.window,
                    timing_phases: args.phases,
                    gains_db: gains.clone(),
                    adaptive_gain: !args.no_adaptive_gain,
                    combine_gains: !args.no_combine_gains,
                    dpll: args.dpll,
                    dpll_per_gain: args.dpll_per_gain,
                    pll_debounce: args.pll_debounce,
                    pll_locked_inertia: 0.74,
                    pll_searching_inertia: 0.50,
                    hdlc: hdlc.clone(),
                }),
            });
        }
    }
    if !args.no_baud_bank {
        let gains: Vec<f32> = args
            .gains_db
            .split(',')
            .map(|g| g.trim().parse::<f32>())
            .collect::<Result<_, _>>()?;
        for (bi, b) in args.baud_bank.split(',').enumerate() {
            let baud_off: f64 = b.trim().parse()?;
            for (j, cutoff) in [600.0f64, 800.0].into_iter().enumerate() {
                hypotheses.push(Hypothesis {
                    name: format!("baud{bi}_{j}"),
                    detector: Detector::Magnitude(MagConfig {
                        sample_rate: sr,
                        baud: baud_off,
                        mark_hz: 1200.0,
                        space_hz: 2200.0,
                        freq_offset_hz: 0.0,
                        decimation: args.decim,
                        envelope_cutoff_hz: cutoff,
                        rrc: None,
                        prefilter: true,
                        prefilter_low_hz: args.pre_low,
                        prefilter_high_hz: args.pre_high,
                        prefilter_hp_order: args.pre_hp_order,
                        prefilter_lp_order: args.pre_lp_order,
                        shelf_stages: args.shelf_stages,
                        shelf_corner_hz: args.shelf_corner,
                        shelf_gain_db: args.shelf_gain,
                        window_fraction: args.window,
                        timing_phases: args.phases,
                        gains_db: gains.clone(),
                        adaptive_gain: !args.no_adaptive_gain,
                        combine_gains: !args.no_combine_gains,
                        dpll: args.dpll,
                        dpll_per_gain: args.dpll_per_gain,
                        pll_debounce: args.pll_debounce,
                        pll_locked_inertia: 0.74,
                        pll_searching_inertia: 0.50,
                        hdlc: hdlc.clone(),
                    }),
                });
            }
        }
    }
    if args.dpll_extra {
        let gains: Vec<f32> = args
            .gains_db
            .split(',')
            .map(|g| g.trim().parse::<f32>())
            .collect::<Result<_, _>>()?;
        for (j, cutoff) in [600.0f64, 800.0].into_iter().enumerate() {
            hypotheses.push(Hypothesis {
                name: format!("magdpll{j}_c{cutoff:.0}"),
                detector: Detector::Magnitude(MagConfig {
                    sample_rate: sr,
                    baud: args.baud,
                    mark_hz: 1200.0,
                    space_hz: 2200.0,
                    freq_offset_hz: 0.0,
                    decimation: args.decim,
                    envelope_cutoff_hz: cutoff,
                    rrc: None,
                    prefilter: true,
                    prefilter_low_hz: args.pre_low,
                    prefilter_high_hz: args.pre_high,
                    prefilter_hp_order: args.pre_hp_order,
                    prefilter_lp_order: args.pre_lp_order,
                    shelf_stages: args.shelf_stages,
                    shelf_corner_hz: args.shelf_corner,
                    shelf_gain_db: args.shelf_gain,
                    window_fraction: args.window,
                    timing_phases: args.phases,
                    gains_db: gains.clone(),
                    adaptive_gain: !args.no_adaptive_gain,
                    combine_gains: !args.no_combine_gains,
                    dpll: true,
                    dpll_per_gain: args.dpll_per_gain,
                    pll_debounce: args.pll_debounce,
                    pll_locked_inertia: 0.74,
                    pll_searching_inertia: 0.50,
                    hdlc: hdlc.clone(),
                }),
            });
        }
    }
    let opts = DecodeOptions {
        hypotheses,
        min_correction_phases: 1,
        correction: if args.fix > 0 {
            Some(CorrectionConfig {
                max_flips: args.fix,
                candidate_bits: args.candidate_bits,
                require_ax25: true,
                max_flip_energy: 1.2,
            })
        } else {
            None
        },
        dedupe_window_s: 0.25,
    };
    if let Some(path) = &args.dump_raw {
        let raw = wavecore::modem::decode_raw(slice, &opts);
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        for h in &raw {
            writeln!(
                w,
                "{:.4}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}",
                h.time_s,
                h.data
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
                h.full
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
                if h.crc_ok { 1 } else { 0 },
                h.phase,
                h.family,
                h.confidence,
                h.hypothesis
            )?;
        }
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    let frames = decode(slice, sr, &opts);
    let elapsed = t0.elapsed();

    if let Some(path) = &args.dump {
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        for f in &frames {
            writeln!(
                w,
                "{:.3}\t{}\t{}{}\tagr={}\tph={}\tfam={}\tconf={:.4}\tminc={:.4}\tfe={:.3}",
                f.time_s,
                f.raw.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                if f.crc_ok { "crc" } else { "fix" },
                if f.corrected { "C" } else { "" },
                f.agreement,
                f.phases,
                f.families,
                f.mean_confidence,
                f.min_confidence,
                f.flip_energy
            )?;
        }
    }
    if let Some(path) = &args.dump_text {
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        for f in &frames {
            writeln!(w, "{:.3}\t{}", f.time_s, f.ax25.to_monitor_string())?;
        }
    }
    if !args.quiet {
        let corrected = frames.iter().filter(|f| f.corrected).count();
        let weak = frames.iter().filter(|f| f.agreement == 1).count();
        println!(
            "frames={} (corrected={} single_hypothesis={}) of {:.1}s in {:.2?} ({:.0}x realtime)",
            frames.len(),
            corrected,
            weak,
            slice.len() as f64 / sr,
            elapsed,
            (slice.len() as f64 / sr) / elapsed.as_secs_f64()
        );
        for f in frames.iter().take(0) {
            println!("{}", f.ax25.to_monitor_string());
        }
    }
    Ok(())
}
