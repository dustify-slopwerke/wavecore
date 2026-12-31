//! Decode DAB/DAB+ audio from an IQ recording.
//!
//! Reads interleaved little-endian 16-bit IQ at 2.048 MS/s (the format written
//! by SDR Studio's raw IQ recorder) and prints the ensemble/services and, when
//! a service is selected, decodes MPEG Layer II or HE-AAC audio to a stereo
//! 48 kHz WAV file.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

use wavecore::dab::{DabAudioCodec, DabDecoder};

#[derive(Parser, Debug)]
#[command(about = "Decode DAB Mode I ensemble and audio from an IQ recording")]
struct Args {
    /// Raw IQ file (i16le interleaved) or SDR Studio recording directory.
    input: PathBuf,
    /// Sample rate of the IQ file, Hz (read from the .json sidecar if present).
    #[arg(long)]
    rate: Option<f64>,
    /// Select a service by label substring, decimal/hex service id, or "auto".
    #[arg(long, default_value = "auto")]
    service: String,
    /// Write decoded audio to this 16-bit stereo WAV file at 48 kHz.
    #[arg(long)]
    wav: Option<PathBuf>,
    /// Maximum seconds of audio to decode (0 = whole file).
    #[arg(long, default_value_t = 0.0)]
    seconds: f64,
    /// List services and decode metadata without producing audio.
    #[arg(long)]
    list: bool,
}

fn find_sidecar(path: &PathBuf) -> Option<PathBuf> {
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                return Some(p);
            }
        }
    }
    let mut side = path.clone();
    side.set_extension("json");
    side.exists().then_some(side)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (iq_path, meta_rate) = if args.input.is_dir() {
        let mut iq = None;
        let mut json = None;
        for entry in std::fs::read_dir(&args.input)?.flatten() {
            let p = entry.path();
            match p.extension().and_then(|e| e.to_str()) {
                Some("iq") => iq = Some(p),
                Some("json") => json = Some(p),
                _ => {}
            }
        }
        let iq = iq.ok_or_else(|| anyhow::anyhow!("no .iq file in {}", args.input.display()))?;
        let rate = json
            .and_then(|j| std::fs::read_to_string(j).ok())
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("sample_rate_hz").and_then(|r| r.as_f64()));
        (iq, rate)
    } else {
        let rate = find_sidecar(&args.input)
            .and_then(|j| std::fs::read_to_string(j).ok())
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("sample_rate_hz").and_then(|r| r.as_f64()));
        (args.input.clone(), rate)
    };
    let rate = args.rate.or(meta_rate).unwrap_or(2_048_000.0);
    eprintln!("input: {} ({:.0} Hz)", iq_path.display(), rate);

    let file = File::open(&iq_path).context("opening IQ file")?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut decoder = DabDecoder::new(rate);
    let want_audio = !args.list && args.wav.is_some();
    let mut service_selected = false;
    if want_audio {
        if args.service.eq_ignore_ascii_case("auto") {
            decoder.set_auto_service(true);
        } else if let Some(id) = parse_service_id(&args.service) {
            decoder.select_service(Some(id));
            service_selected = true;
        } else {
            // Label selection is resolved once the FIC has been seen; keep
            // audio off until then so the wrong service is not decoded.
            decoder.select_service(None);
        }
    }
    let mut wav: Option<hound::WavWriter<BufWriter<File>>> = None;
    let mut total_samples = 0u64;
    let mut samples_seen_after_start = 0usize;
    let mut buf = vec![0u8; 1 << 20];

    loop {
        use std::io::Read;
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut samples = Vec::with_capacity(n / 4);
        for chunk in buf[..n].chunks_exact(4) {
            let re = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0;
            let im = i16::from_le_bytes([chunk[2], chunk[3]]) as f32 / 32768.0;
            samples.push((re, im));
        }
        let frames = decoder.push(&samples);
        for frame in &frames {
            print_frame(frame, args.list);
            if want_audio && !service_selected {
                let target = match args.service.as_str() {
                    s if s.eq_ignore_ascii_case("auto") => frame
                        .services
                        .iter()
                        .find(|s| s.codec.is_some())
                        .map(|s| s.service_id),
                    label => frame
                        .services
                        .iter()
                        .find(|s| s.label.to_lowercase().contains(&label.to_lowercase()))
                        .map(|s| s.service_id),
                };
                if let Some(id) = target {
                    decoder.select_service(Some(id));
                    service_selected = true;
                    let label = frame
                        .services
                        .iter()
                        .find(|s| s.service_id == id)
                        .map(|s| s.label.clone())
                        .unwrap_or_default();
                    eprintln!("decoding audio service {label} (SId 0x{id:X})");
                } else if !args.service.eq_ignore_ascii_case("auto") {
                    if let Some(id) = parse_service_id(&args.service) {
                        decoder.select_service(Some(id));
                        service_selected = true;
                    }
                }
            }
        }
        let mut audio = decoder.drain_audio();
        if !audio.is_empty() {
            if let Some(error) = decoder.take_audio_error() {
                eprintln!("audio error: {error}");
            }
            for chunk in audio.drain(..) {
                if wav.is_none() && args.wav.is_some() {
                    let path = args.wav.as_ref().unwrap();
                    let spec = hound::WavSpec {
                        channels: 2,
                        sample_rate: chunk.sample_rate,
                        bits_per_sample: 16,
                        sample_format: hound::SampleFormat::Int,
                    };
                    wav = Some(hound::WavWriter::create(path, spec)?);
                    eprintln!(
                        "writing {} audio ({:?}, {} Hz)",
                        "WAV", chunk.codec, chunk.sample_rate
                    );
                }
                if let Some(w) = wav.as_mut() {
                    for s in &chunk.samples {
                        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        w.write_sample(v)?;
                    }
                    total_samples += chunk.samples.len() as u64 / 2;
                }
            }
        } else if let Some(error) = decoder.take_audio_error() {
            eprintln!("audio error: {error}");
        }
        samples_seen_after_start += samples.len();
        if args.seconds > 0.0 && samples_seen_after_start as f64 / rate >= args.seconds {
            break;
        }
    }
    if let Some(w) = wav {
        w.finalize()?;
        eprintln!(
            "wrote {} ({:.1} s) to {}",
            "WAV",
            total_samples as f64 / 48_000.0,
            args.wav.as_ref().unwrap().display()
        );
    } else if args.wav.is_some() {
        eprintln!("no audio decoded");
    }
    Ok(())
}

fn parse_service_id(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Ok(v) = t.parse::<u32>() {
        Some(v)
    } else {
        None
    }
}

fn print_frame(frame: &wavecore::dab::DabFrame, list: bool) {
    println!(
        "[{:.3}s] ensemble {:?} (0x{:04X}), {} services, FIB {}/{}",
        frame.time_s,
        frame.ensemble,
        frame.ensemble_id,
        frame.services.len(),
        frame.fib_total.saturating_sub(frame.fib_errors),
        frame.fib_total
    );
    if list {
        for s in &frame.services {
            let codec = match s.codec {
                Some(DabAudioCodec::Dab) => "DAB MP2",
                Some(DabAudioCodec::DabPlus) => "DAB+ AAC",
                None => "data/other",
            };
            println!(
                "  SId 0x{:X} {:<20} {:<9} {:>3} kbps {} subch {:?}",
                s.service_id, s.label, codec, s.bitrate_kbps, "", s.subchannel
            );
        }
    }
}
