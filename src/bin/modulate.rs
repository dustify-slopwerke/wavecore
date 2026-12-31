//! Offline AX.25 AFSK transmitter.
//!
//! Builds a UI frame (or accepts a raw frame), adds the FCS, HDLC bit
//! stuffing and flags, and writes a mono 16-bit WAV of Bell 202 AFSK.  This
//! is the transmit half of the modem; PTT and live audio output are not
//! implemented yet.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use wavecore::ax25::{build_ui_frame, parse_tnc2};
use wavecore::g3ruh;
use wavecore::tx::{
    AfskParams, TxTiming, build_transmission, build_transmission_baud, default_tones, parse_call,
    parse_hex, parse_path,
};

#[derive(Parser, Debug)]
#[command(version, about = "Generate an AX.25 AFSK WAV transmission")]
struct Args {
    /// Source callsign with optional SSID (e.g. N0CALL-1).
    #[arg(long, required_unless_present_any = ["raw_hex", "tnc2"])]
    source: Option<String>,
    /// Destination callsign with optional SSID.
    #[arg(long, required_unless_present_any = ["raw_hex", "tnc2"])]
    dest: Option<String>,
    /// Comma-separated digipeater path; a trailing '*' sets the H bit.
    #[arg(long, default_value = "")]
    path: String,
    /// Information field as text.
    #[arg(long, default_value = "")]
    info: String,
    /// Information field as hex (mutually exclusive with --info).
    #[arg(long, conflicts_with = "info")]
    info_hex: Option<String>,
    /// Complete AX.25 frame as hex, without the FCS.
    #[arg(long, conflicts_with_all = ["source", "dest", "path", "info", "info_hex", "tnc2"])]
    raw_hex: Option<String>,
    /// TNC2 monitor line (SRC>DEST[,PATH]:info) to transmit as a UI frame.
    #[arg(long, conflicts_with_all = ["source", "dest", "path", "info", "info_hex", "raw_hex"])]
    tnc2: Option<String>,
    /// Output WAV file.
    #[arg(long)]
    output: PathBuf,
    /// Modulation: Bell 202 AFSK or G3RUH 9600-baud baseband.
    #[arg(long, value_enum, default_value_t = Mode::Afsk)]
    mode: Mode,
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    /// Mark tone, Hz (default: 1600 at 300 baud, otherwise 1200).
    #[arg(long)]
    mark: Option<f64>,
    /// Space tone, Hz (default: 1800 at 300 baud, otherwise 2200).
    #[arg(long)]
    space: Option<f64>,
    #[arg(long, default_value_t = 44100)]
    sample_rate: u32,
    /// Peak amplitude, 0..1.
    #[arg(long, default_value_t = 0.5)]
    amplitude: f32,
    /// Leading flag time (TXDELAY), milliseconds.
    #[arg(long, default_value_t = 300)]
    txdelay_ms: u32,
    /// Trailing flag time (TXtail), milliseconds.
    #[arg(long, default_value_t = 50)]
    txtail_ms: u32,
    #[arg(long)]
    quiet: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    Afsk,
    G3ruh,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let frame = if let Some(line) = &args.tnc2 {
        parse_tnc2(line).map_err(anyhow::Error::msg)?.raw
    } else if let Some(hex) = &args.raw_hex {
        parse_hex(hex)?
    } else {
        let (src, src_ssid) = parse_call(args.source.as_deref().unwrap_or_default())?;
        let (dest, dest_ssid) = parse_call(args.dest.as_deref().unwrap_or_default())?;
        let digis = parse_path(&args.path)?;
        let digi_refs: Vec<(&str, u8, bool)> =
            digis.iter().map(|(c, s, r)| (c.as_str(), *s, *r)).collect();
        let info = match &args.info_hex {
            Some(hex) => parse_hex(hex)?,
            None => args.info.as_bytes().to_vec(),
        };
        build_ui_frame((&src, src_ssid), (&dest, dest_ssid), &digi_refs, &info)
    };

    let timing = TxTiming {
        tx_delay: Duration::from_millis(args.txdelay_ms as u64),
        tx_tail: Duration::from_millis(args.txtail_ms as u64),
    };
    let baud = match args.mode {
        Mode::Afsk => args.baud,
        Mode::G3ruh => g3ruh::BAUD,
    };
    let (default_mark, default_space) = default_tones(baud);
    let params = AfskParams {
        sample_rate: args.sample_rate as f64,
        baud,
        mark_hz: args.mark.unwrap_or(default_mark),
        space_hz: args.space.unwrap_or(default_space),
        amplitude: args.amplitude,
    };
    let samples = match args.mode {
        Mode::Afsk => build_transmission(&frame, &params, &timing),
        Mode::G3ruh => build_transmission_baud(&frame, &params, &timing),
    };

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: args.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&args.output, spec)
        .with_context(|| format!("creating {}", args.output.display()))?;
    for sample in &samples {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        writer.write_sample(value)?;
    }
    writer.finalize()?;

    if !args.quiet {
        let baud = match args.mode {
            Mode::Afsk => args.baud,
            Mode::G3ruh => g3ruh::BAUD,
        };
        eprintln!(
            "wrote {} ({:.3} s, {} frame bytes, {} baud, {:.0}/{:.0} Hz tones, {:.0} Hz rate)",
            args.output.display(),
            samples.len() as f64 / args.sample_rate as f64,
            frame.len(),
            baud,
            params.mark_hz,
            params.space_hz,
            args.sample_rate as f64,
        );
    }
    Ok(())
}
