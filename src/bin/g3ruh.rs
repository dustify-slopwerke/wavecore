//! G3RUH 9600-baud baseband modem: decode recordings or generate test WAVs.

use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use wavecore::audio::read_audio;
use wavecore::ax25::{Ax25Frame, build_ui_frame, with_fcs};
use wavecore::g3ruh::{G3ruhStreamDemod, demodulate, modulate};
use wavecore::hdlc::{DecodedFrame, HdlcConfig};

#[derive(Parser, Debug)]
#[command(version, about = "G3RUH 9600-baud baseband FSK modem")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Decode a G3RUH 9600-baud WAV/FLAC recording or raw PCM stdin.
    Decode {
        /// Audio file (WAV or FLAC).
        #[arg(value_name = "FILE", required_unless_present = "stdin")]
        file: Option<PathBuf>,
        /// Read raw PCM from stdin instead of a file.
        #[arg(long, conflicts_with = "file")]
        stdin: bool,
        /// Raw PCM format for --stdin.
        #[arg(long, value_enum, default_value_t = InputFormat::S16le)]
        input_format: InputFormat,
        /// Raw PCM sample rate for --stdin (at least 19200).
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        /// Audio channel to decode for multi-channel input.
        #[arg(long)]
        channel: Option<usize>,
        /// Output format.
        #[arg(long, value_enum, default_value_t = Format::Text)]
        format: Format,
    },
    /// Write a G3RUH 9600-baud WAV carrying one AX.25 UI frame.
    Modulate {
        /// Source callsign.
        #[arg(long)]
        source: String,
        /// Destination callsign.
        #[arg(long)]
        dest: String,
        /// Information field text.
        #[arg(long, default_value = "")]
        info: String,
        /// Output WAV path.
        #[arg(long)]
        output: PathBuf,
        /// Output sample rate (at least 19200).
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Format {
    Text,
    Json,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum InputFormat {
    S16le,
    S16be,
    F32le,
}

#[derive(Serialize)]
struct JsonFrame {
    time_s: f64,
    bytes: usize,
    data_hex: String,
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Decode {
            file,
            stdin,
            input_format,
            sample_rate,
            channel,
            format,
        } => {
            if stdin {
                decode_stdin(format, sample_rate, input_format)
            } else {
                decode_file(
                    file.as_ref().expect("clap requires FILE or --stdin"),
                    channel,
                    format,
                )
            }
        }
        Command::Modulate {
            source,
            dest,
            info,
            output,
            sample_rate,
        } => modulate_file(&source, &dest, &info, &output, sample_rate),
    }
}

fn decode_file(path: &PathBuf, channel: Option<usize>, format: Format) -> Result<()> {
    let audio = read_audio(path)?;
    if audio.sample_rate < 19_200 {
        bail!(
            "G3RUH needs at least 19200 Hz audio, got {} Hz",
            audio.sample_rate
        );
    }
    let mono = audio.to_mono(channel)?;
    let frames = demodulate(&mono, f64::from(audio.sample_rate), &HdlcConfig::default());
    let stdout = std::io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    emit(&mut writer, &frames, format, f64::from(audio.sample_rate))?;
    writer.flush()?;
    eprintln!("{} frames from {} samples", frames.len(), mono.len());
    Ok(())
}

fn decode_stdin(format: Format, sample_rate: u32, input_format: InputFormat) -> Result<()> {
    if sample_rate < 19_200 {
        bail!("G3RUH needs a sample rate of at least 19200, got {sample_rate}");
    }
    let sample_rate = f64::from(sample_rate);
    let mut demod = G3ruhStreamDemod::new(sample_rate, HdlcConfig::default());
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let stdout = std::io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let mut pending = Vec::new();
    let mut block = [0u8; 8192];
    loop {
        let read = input.read(&mut block)?;
        if read == 0 {
            break;
        }
        pending.extend_from_slice(&block[..read]);
        let sample_bytes = match input_format {
            InputFormat::S16le | InputFormat::S16be => 2,
            InputFormat::F32le => 4,
        };
        let usable = pending.len() - pending.len() % sample_bytes;
        if usable == 0 {
            continue;
        }
        let samples = pcm_samples(&pending[..usable], input_format);
        pending.drain(..usable);
        let frames = demod.process(&samples);
        emit(&mut writer, &frames, format, sample_rate)?;
        writer.flush()?;
    }
    let frames = demod.flush();
    emit(&mut writer, &frames, format, sample_rate)?;
    writer.flush()?;
    Ok(())
}

fn pcm_samples(bytes: &[u8], format: InputFormat) -> Vec<f32> {
    match format {
        InputFormat::S16le => bytes
            .chunks_exact(2)
            .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
            .collect(),
        InputFormat::S16be => bytes
            .chunks_exact(2)
            .map(|pair| f32::from(i16::from_be_bytes([pair[0], pair[1]])) / 32768.0)
            .collect(),
        InputFormat::F32le => bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect(),
    }
}

fn emit(
    writer: &mut dyn Write,
    frames: &[DecodedFrame],
    format: Format,
    sample_rate: f64,
) -> Result<()> {
    for frame in frames {
        if !frame.crc_ok {
            continue;
        }
        let time_s = frame.start_sample as f64 / sample_rate;
        match format {
            Format::Text => {
                let text = Ax25Frame::parse(&frame.data)
                    .map(|parsed| parsed.to_monitor_string())
                    .unwrap_or_else(|_| hex(&frame.data));
                writeln!(writer, "{time_s:.3}\t{text}")?;
            }
            Format::Json => {
                let record = JsonFrame {
                    time_s,
                    bytes: frame.data.len(),
                    data_hex: hex(&frame.data),
                };
                serde_json::to_writer(&mut *writer, &record)?;
                writeln!(writer)?;
            }
        }
    }
    Ok(())
}

fn modulate_file(
    source: &str,
    dest: &str,
    info: &str,
    output: &PathBuf,
    sample_rate: u32,
) -> Result<()> {
    if sample_rate < 19_200 {
        bail!("G3RUH needs a sample rate of at least 19200, got {sample_rate}");
    }
    let raw = build_ui_frame((source, 0), (dest, 0), &[], info.as_bytes());
    let samples = modulate(&with_fcs(&raw), f64::from(sample_rate), 0.7);
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(output, spec)
        .with_context(|| format!("creating {}", output.display()))?;
    for sample in samples {
        writer.write_sample((sample * 32767.0) as i16)?;
    }
    writer.finalize()?;
    eprintln!("wrote {} at {sample_rate} Hz", output.display());
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02X}")).collect()
}
