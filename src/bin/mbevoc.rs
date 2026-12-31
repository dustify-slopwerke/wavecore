//! Synthesize audio from raw MBE information bits using the system `mbelib`.
//!
//! This is a thin front end for [`wavecore::vocoder`].  It does **not** ship
//! `mbelib`; the shared library must already be installed or pointed to with
//! `WAVECORE_MBELIB` (`AX25MODEM_MBELIB` is still accepted).

use std::io::Read;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use wavecore::vocoder::{MbeCodec, MbelibVocoder, PATENT_NOTICE, SAMPLE_RATE};

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Synthesize voice from raw MBE frames using system mbelib"
)]
struct Args {
    /// Codec variant.
    #[arg(long, value_enum)]
    codec: CodecArg,
    /// Input file: packed frames, or ASCII 0/1 bits with --format bits.
    #[arg(long)]
    input: PathBuf,
    /// Output WAV (8 kHz mono 16-bit).
    #[arg(long)]
    output: PathBuf,
    /// Input representation.
    #[arg(long, value_enum, default_value_t = InputFormat::Packed)]
    format: InputFormat,
    /// Suppress the version and patent notice on stderr.
    #[arg(long)]
    quiet: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CodecArg {
    Ambe2400,
    Ambe2450,
    Imbe4400,
    Imbe7100,
}

impl From<CodecArg> for MbeCodec {
    fn from(value: CodecArg) -> Self {
        match value {
            CodecArg::Ambe2400 => MbeCodec::Ambe3600x2400,
            CodecArg::Ambe2450 => MbeCodec::Ambe3600x2450,
            CodecArg::Imbe4400 => MbeCodec::Imbe4400,
            CodecArg::Imbe7100 => MbeCodec::Imbe7100x4400,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum InputFormat {
    /// Consecutive packed frames, MSB first.
    Packed,
    /// ASCII '0'/'1' characters; whitespace is ignored.
    Bits,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let codec: MbeCodec = args.codec.into();

    let mut vocoder =
        MbelibVocoder::load().with_context(|| format!("loading mbelib\n\n{PATENT_NOTICE}"))?;

    if args.quiet {
        // Even in script mode the patent provenance is stated once.
        eprintln!("mbelib patent notice: mbelib is not bundled; see THIRD_PARTY_NOTICES.md");
    } else {
        eprintln!("mbelib: {}", vocoder.version());
        eprintln!("{PATENT_NOTICE}");
    }

    let mut input = Vec::new();
    std::fs::File::open(&args.input)
        .with_context(|| format!("opening {}", args.input.display()))?
        .read_to_end(&mut input)
        .with_context(|| format!("reading {}", args.input.display()))?;

    let mut samples: Vec<i16> = Vec::new();
    let mut frames = 0usize;
    let mut total_errors = 0u32;

    match args.format {
        InputFormat::Packed => {
            let width = codec.packed_bytes();
            for frame in input.chunks_exact(width) {
                let decoded = vocoder
                    .decode_packed(codec, frame)
                    .with_context(|| format!("decoding frame {frames}"))?;
                total_errors += decoded.errors;
                samples.extend_from_slice(&decoded.samples);
                frames += 1;
            }
            if input.len() % width != 0 {
                bail!(
                    "{} has {} trailing bytes that do not complete a {width}-byte {codec:?} frame",
                    args.input.display(),
                    input.len() % width
                );
            }
        }
        InputFormat::Bits => {
            let bits: Vec<bool> = input
                .iter()
                .filter_map(|&b| match b {
                    b'0' => Some(false),
                    b'1' => Some(true),
                    _ => None,
                })
                .collect();
            let needed = codec.data_bits();
            if bits.len() % needed != 0 {
                bail!(
                    "{} contains {} bits, not a multiple of {needed} for {codec:?}",
                    args.input.display(),
                    bits.len()
                );
            }
            for frame in bits.chunks_exact(needed) {
                let decoded = vocoder
                    .decode_bits(codec, frame)
                    .with_context(|| format!("decoding frame {frames}"))?;
                total_errors += decoded.errors;
                samples.extend_from_slice(&decoded.samples);
                frames += 1;
            }
        }
    }

    if frames == 0 {
        bail!(
            "no complete {codec:?} frames found in {}",
            args.input.display()
        );
    }

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&args.output, spec)
        .with_context(|| format!("creating {}", args.output.display()))?;
    for sample in &samples {
        writer.write_sample(*sample)?;
    }
    writer.finalize()?;

    if !args.quiet {
        eprintln!(
            "wrote {} frames, {:.2}s, {} reported errors to {}",
            frames,
            samples.len() as f64 / f64::from(SAMPLE_RATE),
            total_errors,
            args.output.display()
        );
    }
    Ok(())
}
