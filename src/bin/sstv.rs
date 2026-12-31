//! SSTV decode/encode CLI.
//!
//! Decodes SSTV audio (WAV) into PNG pictures with diagnostics, encodes an
//! RGB PNG into SSTV audio (standard/extended/narrow VIS, optional AVT
//! digital header and trailing FSK callsign ID), and lists supported modes.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use wavecore::audio::read_audio;
use wavecore::avt::AvtHeaderDecoder;
use wavecore::sstv::{
    ALL_MODES, SstvDecodeSummary, SstvDecoder, SstvEncodeOptions, SstvEncoder, SstvImage,
    SstvOptions, mode_from_name,
};
use wavecore::sstv_fskid::SstvFskIdDecoder;

#[derive(Parser, Debug)]
#[command(version, about = "Decode and encode SSTV pictures")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Decode SSTV audio from a WAV file into PNG image(s).
    Decode {
        /// Input WAV file (mono 16-bit or float).
        input: PathBuf,
        /// Write the decoded picture to this PNG path (multiple images get
        /// a numbered suffix).
        #[arg(long)]
        png: Option<PathBuf>,
        /// Print a JSON summary instead of text.
        #[arg(long)]
        json: bool,
        /// Decode as this mode without waiting for a VIS header.
        #[arg(long)]
        mode: Option<String>,
        /// Manual frequency offset in Hz (positive = tones are high).
        #[arg(long, default_value_t = 0.0)]
        offset_hz: f32,
        /// Disable automatic frequency calibration from the VIS leader.
        #[arg(long)]
        no_calibrate: bool,
        /// Disable slant/clock correction from the measured sync period.
        #[arg(long)]
        no_slant: bool,
    },
    /// Encode a PNG image as SSTV audio into a WAV file.
    Encode {
        /// Input RGB/RGBA/grayscale PNG.
        input: PathBuf,
        /// Output WAV file (mono 16-bit).
        output: PathBuf,
        /// SSTV mode name (e.g. "Martin M1", "martin-m1", "PD120").
        #[arg(long)]
        mode: String,
        /// Audio sample rate in Hz.
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        /// Append a 45.45-baud FSK callsign ID tag.
        #[arg(long)]
        callsign: Option<String>,
        /// Peak tone amplitude, 0..1.
        #[arg(long, default_value_t = 0.5)]
        amplitude: f32,
        /// Prepend an AVT digital header word (hex or decimal, AVT modes).
        #[arg(long)]
        avt_header: Option<String>,
        /// Leading silence appended before the VIS leader, ms.
        #[arg(long, default_value_t = 0.0)]
        lead_silence_ms: f64,
        /// Trailing silence appended after the picture/ID, ms.
        #[arg(long, default_value_t = 0.0)]
        trail_silence_ms: f64,
    },
    /// List supported SSTV modes with VIS codes and durations.
    Modes {
        /// Print JSON instead of a text table.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        Command::Decode {
            input,
            png,
            json,
            mode,
            offset_hz,
            no_calibrate,
            no_slant,
        } => decode_cmd(
            &input,
            png.as_deref(),
            json,
            mode.as_deref(),
            offset_hz,
            !no_calibrate,
            !no_slant,
        ),
        Command::Encode {
            input,
            output,
            mode,
            sample_rate,
            callsign,
            amplitude,
            avt_header,
            lead_silence_ms,
            trail_silence_ms,
        } => encode_cmd(
            &input,
            &output,
            &mode,
            sample_rate,
            callsign,
            amplitude,
            avt_header.as_deref(),
            lead_silence_ms,
            trail_silence_ms,
        ),
        Command::Modes { json } => modes_cmd(json),
    }
}

fn decode_cmd(
    input: &Path,
    png: Option<&Path>,
    json: bool,
    mode_name: Option<&str>,
    offset_hz: f32,
    auto_calibrate: bool,
    slant_correction: bool,
) -> Result<()> {
    let audio = read_audio(input)?;
    let sample_rate = audio.sample_rate;
    let samples = audio.to_mono(None)?;
    let mode = match mode_name {
        Some(name) => Some(
            mode_from_name(name)
                .with_context(|| format!("unknown SSTV mode '{name}' (see `sstv modes`)"))?,
        ),
        None => None,
    };
    let options = SstvOptions {
        mode,
        auto_calibrate,
        frequency_offset_hz: offset_hz,
        slant_correction,
        ..SstvOptions::default()
    };
    let mut decoder = SstvDecoder::with_options(sample_rate as f64, options);
    let mut id_decoder = SstvFskIdDecoder::new(sample_rate as f64);
    let mut avt_decoder = AvtHeaderDecoder::new(sample_rate as f64);
    let mut images = Vec::new();
    let mut ids = Vec::new();
    let mut avt_headers = Vec::new();
    for block in samples.chunks(4096) {
        images.extend(decoder.push(block));
        ids.extend(id_decoder.push(block));
        avt_headers.extend(avt_decoder.push(block));
    }
    images.extend(decoder.flush());
    ids.extend(id_decoder.flush());
    avt_headers.extend(avt_decoder.flush());
    for image in &mut images {
        if image.callsign.is_some() {
            continue;
        }
        let end = image.time_s + image.mode.image_duration_ms() / 1000.0;
        if let Some(id) = ids
            .iter()
            .find(|id| id.time_s >= image.time_s && id.time_s <= end + 2.5)
        {
            image.callsign = Some(id.callsign.clone());
        }
    }
    if images.is_empty() {
        bail!("no SSTV picture decoded");
    }
    if let Some(base) = png {
        for (index, image) in images.iter().enumerate() {
            let path = if images.len() == 1 {
                base.to_path_buf()
            } else {
                let stem = base
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sstv");
                let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("png");
                base.with_file_name(format!("{stem}-{}.{ext}", index + 1))
            };
            write_png(&path, image)?;
            if !json {
                println!("wrote {}", path.display());
            }
        }
    }
    if json {
        let summaries: Vec<SstvDecodeSummary> = images.iter().map(SstvDecodeSummary::from).collect();
        println!("{}", serde_json::to_string_pretty(&summaries)?);
    } else {
        for image in &images {
            let d = &image.diagnostics;
            let call = image
                .callsign
                .as_deref()
                .map(|c| format!(", callsign {c}"))
                .unwrap_or_default();
            println!(
                "{} {}x{} at {:.3} s ({}), leader {:.1} Hz, offset {:+.1} Hz, \
                 line {:.2}/{:.2} ms, slant {:.4}, jitter {:.2} ms, missed {}, lines {}{}",
                image.mode.name(),
                image.width,
                image.height,
                image.time_s,
                if image.complete { "complete" } else { "partial" },
                d.leader_hz,
                d.frequency_offset_hz,
                d.line_period_ms,
                d.nominal_line_period_ms,
                d.slant_ratio,
                d.sync_jitter_ms,
                d.missed_syncs,
                d.line_quality.len(),
                call,
            );
        }
        for header in &avt_headers {
            println!(
                "AVT header at {:.3} s: code 0x{:04X}, mode {}, position {}, delay {:.2} s",
                header.time_s, header.code, header.mode, header.position, header.delay_s
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_cmd(
    input: &Path,
    output: &Path,
    mode_name: &str,
    sample_rate: u32,
    callsign: Option<String>,
    amplitude: f32,
    avt_header: Option<&str>,
    lead_silence_ms: f64,
    trail_silence_ms: f64,
) -> Result<()> {
    let mode = mode_from_name(mode_name)
        .with_context(|| format!("unknown SSTV mode '{mode_name}' (see `sstv modes`)"))?;
    let (width, height, rgb) = read_png(input)?;
    if width != mode.width() || height != mode.height() {
        bail!(
            "image is {width}x{height} but {} needs {}x{}",
            mode.name(),
            mode.width(),
            mode.height()
        );
    }
    let image = SstvImage::from_rgb(mode, rgb).map_err(|e| anyhow::anyhow!(e))?;
    let avt_header = match avt_header {
        Some(text) => Some(parse_u16(text)?),
        None => None,
    };
    let options = SstvEncodeOptions {
        callsign,
        avt_header,
        amplitude,
        lead_silence_ms,
        trail_silence_ms,
    };
    let encoder = SstvEncoder::new(sample_rate as f64);
    let audio = encoder
        .encode(&image, &options)
        .map_err(|e| anyhow::anyhow!(e))?;
    write_wav(output, &audio, sample_rate)?;
    println!(
        "wrote {} ({:.2} s, {} samples @ {} Hz)",
        output.display(),
        audio.len() as f64 / sample_rate as f64,
        audio.len(),
        sample_rate
    );
    Ok(())
}

fn modes_cmd(json: bool) -> Result<()> {
    if json {
        let modes: Vec<serde_json::Value> = ALL_MODES
            .iter()
            .map(|mode| {
                let vis = if let Some(code) = mode.narrow_vis_code() {
                    format!("0x{code:06X} (narrow)")
                } else if mode.is_extended_vis() {
                    format!("0x{:04X} (extended)", mode.vis_code16())
                } else {
                    format!("0x{:02X}", mode.vis_code())
                };
                serde_json::json!({
                    "name": mode.name(),
                    "vis": vis,
                    "width": mode.width(),
                    "height": mode.height(),
                    "line_ms": mode.line_duration_ms(),
                    "image_s": mode.image_duration_ms() / 1000.0,
                    "color": if mode.is_gray() { "gray" } else if mode.is_ycbcr() { "ycbcr" } else { "rgb" },
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&modes)?);
    } else {
        for mode in ALL_MODES {
            let vis = if let Some(code) = mode.narrow_vis_code() {
                format!("0x{code:06X} narrow")
            } else if mode.is_extended_vis() {
                format!("0x{:04X} ext", mode.vis_code16())
            } else {
                format!("0x{:02X}", mode.vis_code())
            };
            println!(
                "{:<16} {:<16} {:>3}x{:<3} line {:>7.2} ms  image {:>6.1} s",
                mode.name(),
                vis,
                mode.width(),
                mode.height(),
                mode.line_duration_ms(),
                mode.image_duration_ms() / 1000.0,
            );
        }
    }
    Ok(())
}

fn parse_u16(text: &str) -> Result<u16> {
    let trimmed = text.trim();
    let value = if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16)?
    } else {
        trimmed.parse::<u16>()?
    };
    Ok(value)
}

fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("create WAV {}", path.display()))?;
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(value)?;
    }
    writer.finalize()?;
    Ok(())
}

fn read_png(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
    let file = File::open(path).with_context(|| format!("open PNG {}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let data = &buf[..info.buffer_size()];
    let (w, h) = (info.width as usize, info.height as usize);
    let mut rgb = Vec::with_capacity(w * h * 3);
    match info.color_type {
        png::ColorType::Rgb => rgb.extend_from_slice(data),
        png::ColorType::Rgba => {
            for px in data.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in data {
                rgb.extend_from_slice(&[g, g, g]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in data.chunks_exact(2) {
                rgb.extend_from_slice(&[px[0], px[0], px[0]]);
            }
        }
        other => bail!("unsupported PNG color type {other:?}"),
    }
    if rgb.len() != w * h * 3 {
        bail!("unexpected decoded PNG buffer size");
    }
    Ok((w, h, rgb))
}

fn write_png(path: &Path, image: &SstvImage) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path).with_context(|| format!("create PNG {}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width as u32, image.height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&image.rgb)?;
    writer.finish()?;
    Ok(())
}
