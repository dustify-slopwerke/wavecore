use anyhow::Result;
use clap::Parser;
use wavecore::afsk_aplus::{APlusConfig, APlusDemod};
use wavecore::audio::read_audio;

#[derive(Parser)]
struct Args {
    file: std::path::PathBuf,
    start: f64,
    duration: f64,
    #[arg(long, default_value_t = 0)]
    phases: usize,
    #[arg(long, default_value_t = 0)]
    stream: usize,
    #[arg(long)]
    iir: bool,
    #[arg(long)]
    rrc: bool,
    #[arg(long, default_value_t = 0.2)]
    rrc_alpha: f32,
    #[arg(long, default_value_t = 2.8)]
    rrc_span: f32,
    #[arg(long, default_value_t = 4)]
    decim: u32,
    /// Target frame data (hex, without FCS) for distance reporting.
    #[arg(long)]
    target: Option<String>,
    #[arg(long)]
    no_pre: bool,
    #[arg(long)]
    integrate: bool,
    #[arg(long)]
    dump_bits: Option<std::path::PathBuf>,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let audio = read_audio(&a.file)?;
    let sr = audio.sample_rate as f64;
    let mono = audio.to_mono(None)?;
    let lo = (a.start * sr) as usize;
    let hi = ((a.start + a.duration) * sr) as usize;
    let mut cfg = APlusConfig::direwolf(sr);
    if a.phases > 0 {
        cfg.initial_phases = a.phases;
    }
    cfg.rrc_alpha = a.rrc_alpha;
    cfg.rrc_span = a.rrc_span;
    cfg.decimation = a.decim;
    if a.rrc {
        cfg.use_rrc = true;
    }
    if a.iir {
        cfg.use_rrc = false;
    }
    if a.no_pre {
        cfg.pre_filter_taps = 1;
    }
    if a.integrate {
        cfg.integrate = true;
    }
    let mut d = APlusDemod::new(cfg);
    d.debug = true;
    let frames = d.process(&mono[lo..hi]);
    println!(
        "frames {} bits {} m_samples {}",
        frames.len(),
        d.debug_bits.len(),
        d.debug_m.len()
    );
    let target: Option<Vec<u8>> = a.target.as_ref().map(|hex| {
        (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    });
    for f in frames.iter().filter(|f| f.frame.data.len() >= 30).take(20) {
        let rep = if f.frame.crc_ok {
            None
        } else {
            wavecore::fec::syndrome_correct_ax25(&f.frame, 4)
        };
        let dist = target
            .as_ref()
            .filter(|t| t.len() == f.frame.data.len())
            .map(|t| {
                f.frame
                    .data
                    .iter()
                    .zip(t)
                    .map(|(a, b)| (a ^ b).count_ones() as usize)
                    .sum::<usize>()
            });
        println!(
            "  frame len={} crc={} phase={} dist={:?} repair={:?} data={}",
            f.frame.bytes.len(),
            f.frame.crc_ok,
            f.phase,
            dist,
            rep.as_ref()
                .map(|c| (c.flips.clone(), c.data == f.frame.data)),
            f.frame
                .data
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
    }
    if let Some(path) = &a.dump_bits {
        if let Some(bits) = d.debug_all.get(a.stream) {
            let s: String = bits.iter().map(|&b| if b { '1' } else { '0' }).collect();
            std::fs::write(path, s)?;
            println!(
                "wrote {} bits of stream {} to {}",
                bits.len(),
                a.stream,
                path.display()
            );
        }
    }
    let bits = &d.debug_bits;
    let mut hist = 0u16;
    let mut flags = 0;
    for &b in bits {
        hist = (hist << 1) | b as u16;
        if hist & 0xff == 0x7e {
            flags += 1;
        }
    }
    println!("flags {}", flags);
    if !d.debug_all.is_empty() {
        let mut counts: Vec<(usize, usize, usize)> = d
            .debug_all
            .iter()
            .enumerate()
            .map(|(i, bits)| {
                let mut h = 0u16;
                let mut f = 0usize;
                for &b in bits {
                    h = (h << 1) | b as u16;
                    if h & 0xff == 0x7e {
                        f += 1;
                    }
                }
                (f, i, bits.len())
            })
            .collect();
        counts.sort_by(|a, b| b.0.cmp(&a.0));
        println!("top streams (flags,index,bits): {:?}", &counts[..8]);
        let top = counts[0].1;
        let soft: Vec<wavecore::hdlc::SoftBit> = d.debug_all[top]
            .iter()
            .map(|&v| wavecore::hdlc::SoftBit::hard(v))
            .collect();
        let frames = wavecore::hdlc::decode_bits(&soft, &Default::default());
        println!(
            "top stream {top}: frames {} crc_ok {}",
            frames.len(),
            frames.iter().filter(|f| f.crc_ok).count()
        );
        for f in frames.iter().take(3) {
            println!(
                "  len {} crc {} data {}",
                f.bytes.len(),
                f.crc_ok,
                f.data[..f.data.len().min(20)]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
        }
    }
    let n = bits.len().min(120);
    println!("bits {:?}", &bits[..n]);
    if !d.debug_m.is_empty() {
        let mm: f32 = d.debug_m.iter().sum::<f32>() / d.debug_m.len() as f32;
        let ss: f32 = d.debug_s.iter().sum::<f32>() / d.debug_s.len() as f32;
        let mx = d.debug_m.iter().cloned().fold(0.0f32, f32::max);
        let sx = d.debug_s.iter().cloned().fold(0.0f32, f32::max);
        println!("m mean {mm:.5} max {mx:.5}; s mean {ss:.5} max {sx:.5}");
    }
    Ok(())
}
