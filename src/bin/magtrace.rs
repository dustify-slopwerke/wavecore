use anyhow::Result;
use clap::Parser;
use wavecore::afsk_mag::{AfskMagDemod, MagConfig};
use wavecore::audio::read_audio;
use wavecore::ax25::with_fcs;

#[derive(Parser)]
struct Args {
    file: std::path::PathBuf,
    start: f64,
    duration: f64,
    #[arg(long, default_value_t = 600.0)]
    cutoff: f64,
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    #[arg(long, default_value_t = 8)]
    phases: usize,
    #[arg(long)]
    target: Option<String>,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let audio = read_audio(&a.file)?;
    let sr = audio.sample_rate as f64;
    let mono = audio.to_mono(None)?;
    let lo = (a.start * sr) as usize;
    let hi = ((a.start + a.duration) * sr).min(mono.len() as f64) as usize;
    let mut cfg = MagConfig::bell202(sr, a.baud);
    cfg.envelope_cutoff_hz = a.cutoff;
    cfg.timing_phases = a.phases;
    let mut d = AfskMagDemod::new(cfg);
    d.set_debug(true);
    let frames = d.process(&mono[lo..hi]);
    println!("frames {}", frames.len());
    let rows = d.debug_flag_counts();
    println!("top (flags,phase,stream,gain,bits): {:?}", &rows[..10]);
    let (_, pi, si, g, _) = rows[0];
    let bits = d.debug_bits(pi, si);
    let soft: Vec<wavecore::hdlc::SoftBit> = bits
        .iter()
        .map(|&v| wavecore::hdlc::SoftBit::hard(v))
        .collect();
    let fr = wavecore::hdlc::decode_bits(&soft, &Default::default());
    println!(
        "top stream phase {pi} gain {g:?}: frames {} crc_ok {}",
        fr.len(),
        fr.iter().filter(|f| f.crc_ok).count()
    );
    for f in &frames {
        println!(
            "  demod frame t={:.3} len {} crc {} bytes {}",
            f.time_s,
            f.frame.bytes.len(),
            f.frame.crc_ok,
            f.frame
                .data
                .iter()
                .take(16)
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
    }
    if let Some(hex) = &a.target {
        let data: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let want = wavecore::hdlc::encode_bits(&with_fcs(&data));
        println!("target bits {}", want.len());
        let mut best: Vec<(usize, usize, usize, Option<f32>, usize)> = Vec::new();
        for (pi, si, gain) in d.debug_layout() {
            {
                let bits = d.debug_bits(pi, si);
                let mut bd = usize::MAX;
                let mut bshift = 0;
                if bits.len() >= want.len() {
                    for shift in 0..=(bits.len() - want.len()) {
                        let d: usize = (0..want.len())
                            .map(|k| (bits[shift + k] != want[k]) as usize)
                            .sum();
                        if d < bd {
                            bd = d;
                            bshift = shift;
                        }
                    }
                }
                best.push((bd, pi, si, gain, bshift));
            }
        }
        best.sort_by_key(|b| b.0);
        for b in best.iter().take(8) {
            println!(
                "  best dist {} phase {} stream {} gain {:?} shift {}",
                b.0, b.1, b.2, b.3, b.4
            );
        }
        if let Some(b) = best.first() {
            let (_, pi, si, _, shift) = *b;
            let bits = d.debug_bits(pi, si);
            let conf = d.debug_conf(pi, si);
            let mut med: Vec<f32> = conf.to_vec();
            med.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let median = med.get(med.len() / 2).copied().unwrap_or(1.0);
            let mut ratios = Vec::new();
            for k in 0..want.len() {
                if bits[shift + k] != want[k] {
                    ratios.push((k, conf[shift + k] / median.max(1e-9), conf[shift + k]));
                }
            }
            println!(
                "  diffs ({}): {:?}",
                ratios.len(),
                ratios.iter().map(|r| r.0).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}
