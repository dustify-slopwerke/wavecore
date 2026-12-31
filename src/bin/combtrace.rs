//! Research probe for soft-combining across hypothesis branches.
//!
//! Runs the full receiver bank, keeps the frames that failed CRC (with their
//! soft bits), clusters frames that describe the same transmission, and
//! reports how many clusters combine into a CRC-clean frame.  It also compares
//! the combined payloads against a normal decode so we can tell whether
//! combining adds packets or merely re-proves ones already decoded.
//!
//! This is a development tool; its output format may change.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use wavecore::audio::read_audio;
use wavecore::ax25::Ax25Frame;
use wavecore::combine::{
    CombineConfig, SelectConfig, cluster_frames, combine_frames, select_inputs,
};
use wavecore::modem::{
    DecodeOptions, Hypothesis, decode, decode_hypothesis_frames, default_bell202_hypotheses,
};

#[derive(Parser, Debug)]
#[command(about = "Measure soft-combining gains across demodulator branches")]
struct Args {
    /// Audio file (WAV or FLAC).
    file: PathBuf,
    /// Start offset in seconds.
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    /// Duration to process in seconds (default: to end).
    #[arg(long, default_value_t = 1e9)]
    duration: f64,
    /// Baud rate of the recording.
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    /// Bucket width used only to bound probe memory.
    #[arg(long, default_value_t = 0.5)]
    bucket_s: f64,
    /// Keep at most this many failed frames per bucket (one per
    /// family+phase slot, strongest confidence wins).
    #[arg(long, default_value_t = 24)]
    bucket_cap: usize,
    /// Frames kept per (family, phase) slot, preferring distinct hypothesis
    /// names.  More than one preserves branch diversity at low SNR.
    #[arg(long, default_value_t = 1)]
    per_slot: usize,
    /// Add white Gaussian noise at this SNR (dB relative to the slice RMS)
    /// before decoding.  Used to make the baseline miss frames and test
    /// whether soft-combining recovers them.
    #[arg(long)]
    noise_snr: Option<f64>,
    /// Deterministic noise seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Print every combined payload that a normal decode did not find.
    #[arg(long)]
    show_novel: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let audio =
        read_audio(&args.file).with_context(|| format!("reading {}", args.file.display()))?;
    let sr = audio.sample_rate as f64;
    let mono = audio.to_mono(None)?;
    let start = (args.start * sr).max(0.0) as usize;
    let end = ((args.start + args.duration) * sr).min(mono.len() as f64) as usize;
    let clean_audio = &mono[start.min(mono.len())..end.max(start).min(mono.len())];
    let noisy;
    let slice = match args.noise_snr {
        Some(snr) => {
            noisy = add_noise(clean_audio, snr, args.seed);
            eprintln!(
                "added white noise at {snr:.1} dB SNR (seed {}), {:.1}s at {:.0} Hz",
                args.seed,
                noisy.len() as f64 / sr,
                sr
            );
            &noisy[..]
        }
        None => clean_audio,
    };
    eprintln!(
        "{:.1}s of audio at {:.0} Hz; {} hypotheses",
        slice.len() as f64 / sr,
        sr,
        default_bell202_hypotheses(sr, args.baud).len()
    );

    let hypotheses: Vec<Hypothesis> = default_bell202_hypotheses(sr, args.baud);
    let t0 = Instant::now();
    let per_hyp = run_all(slice, &hypotheses);
    eprintln!("demodulated in {:.2}s", t0.elapsed().as_secs_f64());

    // Bound memory: keep a few frames per (family, phase) slot per time
    // bucket, preferring distinct hypothesis names.  The shared selector is
    // also usable by a decoder integration, so probe and decoder agree on
    // which failed frames are eligible.
    let sel = SelectConfig {
        bucket_s: args.bucket_s,
        bucket_cap: args.bucket_cap,
        per_slot: args.per_slot,
    };
    let mut total_hits = 0usize;
    let mut failed_hits = 0usize;
    for hits in &per_hyp {
        total_hits += hits.len();
        failed_hits += hits.iter().filter(|h| !h.frame.crc_ok).count();
    }
    let inputs = select_inputs(
        per_hyp.iter().enumerate().flat_map(|(hi, hits)| {
            let name = hypotheses[hi].name.as_str();
            hits.iter()
                .filter(|h| !h.frame.crc_ok)
                .map(move |h| (&h.frame, h.family, h.phase, name))
        }),
        sr,
        &sel,
    );
    eprintln!(
        "{total_hits} raw hits ({failed_hits} CRC failures), {} kept for combining",
        inputs.len()
    );

    let cfg = CombineConfig {
        bit_period_samples: sr / args.baud,
        ..CombineConfig::default()
    };
    let clusters = cluster_frames(&inputs, &cfg);
    let mut size_hist: HashMap<usize, usize> = HashMap::new();
    for c in &clusters {
        *size_hist.entry(c.len()).or_default() += 1;
    }
    let mut sizes: Vec<_> = size_hist.into_iter().collect();
    sizes.sort();
    eprintln!("clusters by member count: {sizes:?}");

    let mut combined_ok: Vec<(f64, Vec<u8>)> = Vec::new();
    let mut combined_fixed: Vec<(f64, Vec<u8>, usize)> = Vec::new();
    let mut attempted = 0usize;
    for cluster in &clusters {
        if cluster.len() < cfg.min_frames.max(1) {
            continue;
        }
        attempted += 1;
        let refs: Vec<&_> = cluster.iter().map(|&i| &inputs[i].frame).collect();
        if let Some(out) = combine_frames(&refs, &cfg) {
            let t = out.start_sample as f64 / sr;
            if out.crc_ok {
                combined_ok.push((t, out.data));
            } else if let Some(c) = wavecore::fec::syndrome_correct_ax25_scaled(&out, 4, 1.0) {
                // The consensus stream can still need a few flips; its
                // combined confidences make the search more reliable than
                // any single branch's.
                combined_fixed.push((t, c.data, c.flips.len()));
            }
        }
    }
    eprintln!(
        "{attempted} clusters combined -> {} clean + {} repaired frames",
        combined_ok.len(),
        combined_fixed.len()
    );

    // Baseline: what does the ordinary receiver find on the same slice,
    // with and without CRC-aided repair?
    let make_opts = |fix: Option<usize>| DecodeOptions {
        hypotheses: default_bell202_hypotheses(sr, args.baud),
        correction: fix.map(|n| wavecore::fec::CorrectionConfig {
            max_flips: n,
            candidate_bits: 20,
            require_ax25: true,
            max_flip_energy: 1.2,
        }),
        min_correction_phases: 3,
        dedupe_window_s: 0.25,
    };
    let baseline = decode(slice, sr, &make_opts(None));
    let clean: HashSet<Vec<u8>> = baseline.iter().map(|f| f.raw.clone()).collect();
    let repaired = decode(slice, sr, &make_opts(Some(4)));
    let all: HashSet<Vec<u8>> = repaired.iter().map(|f| f.raw.clone()).collect();
    // Ground truth is whatever the same pipeline decodes from the clean
    // slice.  Without added noise this is just the repair baseline.
    let truth: HashSet<Vec<u8>> = if args.noise_snr.is_some() {
        decode(clean_audio, sr, &make_opts(Some(4)))
            .into_iter()
            .map(|f| f.raw.clone())
            .collect()
    } else {
        all.clone()
    };

    let mut unique: HashSet<Vec<u8>> = HashSet::new();
    let mut novel: Vec<(f64, Vec<u8>)> = Vec::new();
    let mut promoted: Vec<(f64, Vec<u8>)> = Vec::new();
    let combined_iter = combined_ok
        .iter()
        .map(|(t, d)| (t, d))
        .chain(combined_fixed.iter().map(|(t, d, _)| (t, d)));
    for (t, data) in combined_iter {
        if !unique.insert(data.clone()) {
            continue;
        }
        if !truth.contains(data) {
            novel.push((*t, data.clone()));
        } else if !clean.contains(data) && all.contains(data) {
            // The ordinary pipeline needed a CRC repair for this packet;
            // the combined soft decision passed the FCS directly.
            promoted.push((*t, data.clone()));
        }
    }
    let hits = |set: &HashSet<Vec<u8>>| set.intersection(&truth).count();
    let union: HashSet<Vec<u8>> = all.union(&unique).cloned().collect();
    eprintln!(
        "baseline clean decode: {} frames / {} unique payloads ({}/{} truth)",
        baseline.len(),
        clean.len(),
        hits(&clean),
        truth.len()
    );
    eprintln!(
        "baseline with --fix 4: {} frames / {} unique payloads ({}/{} truth, {} extras)",
        repaired.len(),
        all.len(),
        hits(&all),
        truth.len(),
        all.difference(&truth).count()
    );
    eprintln!(
        "combined: {} unique payloads ({}/{} truth), {} repair-free, {} unknown",
        unique.len(),
        hits(&unique),
        truth.len(),
        promoted.len(),
        novel.len()
    );
    eprintln!(
        "  consensus frames: {} CRC-clean, {} repaired (up to 4 flips)",
        combined_ok.len(),
        combined_fixed.len()
    );
    eprintln!(
        "union (repair baseline + combined): {}/{} truth",
        hits(&union),
        truth.len()
    );
    let plausible = novel
        .iter()
        .filter(|(_, d)| {
            Ax25Frame::parse(d)
                .map(|f| f.is_plausible_corrected())
                .unwrap_or(false)
        })
        .count();
    eprintln!("of the novel ones, {plausible} parse as plausible AX.25");
    if args.show_novel {
        for (t, data) in &novel {
            let text = Ax25Frame::parse(data)
                .map(|f| f.to_monitor_string())
                .unwrap_or_else(|e| format!("<parse: {e}>"));
            let hex: String = data.iter().map(|b| format!("{b:02x}")).collect();
            println!("{t:.3}\t{text}\t{hex}");
        }
    }
    Ok(())
}

/// Add deterministic white Gaussian noise at a target SNR relative to the
/// slice RMS.  SNR is defined over the whole slice, including inter-packet
/// silence, so it is a relative rather than absolute difficulty scale.
fn add_noise(samples: &[f32], snr_db: f64, seed: u64) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let signal_power =
        samples.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / samples.len() as f64;
    let sigma = (signal_power / 10f64.powf(snr_db / 10.0)).sqrt();
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uniform = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(samples.len());
    while out.len() < samples.len() {
        let u1 = uniform().max(1e-12);
        let u2 = uniform();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        let i = out.len();
        out.push(samples[i] + (sigma * radius * angle.cos()) as f32);
        if out.len() < samples.len() {
            let i = out.len();
            out.push(samples[i] + (sigma * radius * angle.sin()) as f32);
        }
    }
    out
}

/// Run every hypothesis, in parallel, and keep all frames with soft bits.
fn run_all(samples: &[f32], hypotheses: &[Hypothesis]) -> Vec<Vec<wavecore::modem::Hit>> {
    let n = hypotheses.len();
    if n == 0 {
        return Vec::new();
    }
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(n);
    if threads <= 1 {
        return hypotheses
            .iter()
            .map(|h| decode_hypothesis_frames(samples, h))
            .collect();
    }
    let mut groups: Vec<Vec<usize>> = (0..threads).map(|_| Vec::new()).collect();
    for i in 0..n {
        groups[i % threads].push(i);
    }
    let parts: Vec<Vec<(usize, Vec<wavecore::modem::Hit>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = groups
            .into_iter()
            .map(|group| {
                scope.spawn(move || {
                    group
                        .into_iter()
                        .map(|i| (i, decode_hypothesis_frames(samples, &hypotheses[i])))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("demod thread panicked"))
            .collect()
    });
    let mut out: Vec<Vec<wavecore::modem::Hit>> = (0..n).map(|_| Vec::new()).collect();
    for part in parts {
        for (i, v) in part {
            out[i] = v;
        }
    }
    out
}
