//! Probe/decode a DVB-T IQ recording with the wavecore receiver.
//!
//! Reads a raw little-endian i16 IQ file (and its `.json` sidecar when
//! present) through `wavecore::dvbt`, printing acquisition/TPS status and
//! optionally writing the decoded MPEG-TS stream.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;

use wavecore::dvbt::DvbTDecoder;

#[derive(Parser, Debug)]
#[command(about = "Decode a DVB-T IQ recording (i16le) to MPEG-TS")]
struct Args {
    /// Raw IQ file (i16le interleaved) or SDR Studio recording directory.
    input: PathBuf,
    /// Input sample rate in Hz (read from the .json sidecar if present).
    #[arg(long)]
    rate: Option<f64>,
    /// Write decoded MPEG-TS packets to this file.
    #[arg(long)]
    ts: Option<PathBuf>,
    /// Maximum seconds to process (0 = whole recording).
    #[arg(long, default_value_t = 0.0)]
    seconds: f64,
    /// Select an audio service by programme number/name, or "auto" (implies
    /// audio decoding).
    #[arg(long)]
    service: Option<String>,
    /// Write decoded audio of the selected service to a 48 kHz stereo WAV.
    #[arg(long)]
    wav: Option<PathBuf>,
}

fn find_iq_and_rate(input: &Path) -> Result<(PathBuf, Option<f64>)> {
    if input.is_dir() {
        let mut iq = None;
        let mut rate = None;
        for entry in std::fs::read_dir(input)?.flatten() {
            let p = entry.path();
            match p.extension().and_then(|e| e.to_str()) {
                Some("iq") => iq = Some(p),
                Some("json") => {
                    if let Ok(s) = std::fs::read_to_string(&p) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                            rate = v.get("sample_rate_hz").and_then(|x| x.as_f64());
                        }
                    }
                }
                _ => {}
            }
        }
        let iq = iq.ok_or_else(|| anyhow::anyhow!("no .iq file in {}", input.display()))?;
        return Ok((iq, rate));
    }
    let mut side = input.to_path_buf();
    side.set_extension("json");
    let rate = if side.is_file() {
        let s = std::fs::read_to_string(&side).unwrap_or_default();
        serde_json::from_str::<serde_json::Value>(&s)
            .ok()
            .and_then(|v| v.get("sample_rate_hz").and_then(|x| x.as_f64()))
    } else {
        None
    };
    Ok((input.to_path_buf(), rate))
}

fn parse_service_id(s: &str) -> Option<u16> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else if let Ok(v) = t.parse::<u16>() {
        Some(v)
    } else {
        None
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (iq_path, meta_rate) = find_iq_and_rate(&args.input)?;
    let rate = args
        .rate
        .or(meta_rate)
        .ok_or_else(|| anyhow::anyhow!("sample rate unknown; pass --rate"))?;
    eprintln!("input {} at {:.3} MS/s", iq_path.display(), rate / 1e6);

    let file = File::open(&iq_path).context("open IQ")?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut ts: Option<BufWriter<File>> = match args.ts.as_ref() {
        Some(p) => Some(BufWriter::with_capacity(
            1 << 20,
            File::create(p).with_context(|| format!("create {}", p.display()))?,
        )),
        None => None,
    };
    let mut decoder = DvbTDecoder::new(rate);
    let want_audio = args.wav.is_some() || args.service.is_some();
    let service_target = args.service.clone().unwrap_or_else(|| "auto".to_string());
    let mut service_selected = false;
    if want_audio {
        if service_target.eq_ignore_ascii_case("auto") {
            decoder.set_auto_service(true);
            service_selected = true;
        } else if let Some(id) = parse_service_id(&service_target) {
            decoder.select_service(Some(id));
            service_selected = true;
        } else {
            // Resolve a name substring once the SDT has been parsed.
            decoder.select_service(None);
        }
    }
    let mut wav_file: Option<hound::WavWriter<BufWriter<File>>> = None;
    let mut wav_samples: u64 = 0;
    let max_samples = if args.seconds > 0.0 {
        (args.seconds * rate) as u64
    } else {
        u64::MAX
    };
    let mut raw = vec![0u8; 1 << 18];
    let mut pairs: Vec<(f32, f32)> = Vec::with_capacity(raw.len() / 4);
    let mut total = 0u64;
    let mut packets = 0u64;
    let mut last_tps = None;
    let mut last_printed_syms = 0u64;
    while total < max_samples {
        let n = reader.read(&mut raw).context("read IQ")?;
        if n == 0 {
            break;
        }
        pairs.clear();
        let bytes = &raw[..n - (n % 4)];
        for b in bytes.chunks_exact(4) {
            let i = i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0;
            let q = i16::from_le_bytes([b[2], b[3]]) as f32 / 32768.0;
            pairs.push((i, q));
        }
        let produced = decoder.push(&pairs);
        packets += produced.len() as u64;
        if let Some(w) = ts.as_mut() {
            for pkt in &produced {
                w.write_all(pkt)?;
            }
        }
        if want_audio && !service_selected {
            if let Some(svc) = decoder.services().into_iter().find(|s| {
                s.name
                    .as_deref()
                    .is_some_and(|n| n.to_lowercase().contains(&service_target.to_lowercase()))
            }) {
                decoder.select_service(Some(svc.program_number));
                service_selected = true;
                eprintln!(
                    "audio service {:?} (program {})",
                    svc.name.as_deref().unwrap_or("?"),
                    svc.program_number
                );
            }
        }
        if want_audio {
            if let Some(sel) = decoder.selected_service() {
                if !service_selected {
                    service_selected = true;
                }
                let _ = sel;
            }
            let audio = decoder.drain_audio();
            for chunk in audio {
                if wav_file.is_none() {
                    if let Some(path) = args.wav.as_ref() {
                        let spec = hound::WavSpec {
                            channels: 2,
                            sample_rate: chunk.sample_rate,
                            bits_per_sample: 16,
                            sample_format: hound::SampleFormat::Int,
                        };
                        wav_file = Some(hound::WavWriter::create(path, spec)?);
                        eprintln!(
                            "writing WAV: service {} {:?} {} Hz -> {}",
                            chunk.service_id,
                            chunk.codec,
                            chunk.sample_rate,
                            path.display()
                        );
                    }
                }
                if let Some(w) = wav_file.as_mut() {
                    for s in &chunk.samples {
                        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        w.write_sample(v)?;
                    }
                    wav_samples += chunk.samples.len() as u64 / 2;
                }
            }
            if let Some(err) = decoder.take_audio_error() {
                eprintln!("audio error: {err}");
            }
        }
        total += pairs.len() as u64;
        if decoder.tps() != last_tps {
            last_tps = decoder.tps();
            if let Some(t) = last_tps {
                eprintln!(
                    "TPS: {:?} {:?} GI {} {:?} QPSK/rate HP {} LP {} cell {:?} frame {} len {}",
                    t.mode,
                    t.constellation,
                    t.guard.label(),
                    t.hierarchy,
                    t.code_rate_hp.label(),
                    t.code_rate_lp.label(),
                    t.cell_id,
                    t.frame_number,
                    t.length_bits
                );
            }
        }
        if decoder.symbols_processed() >= last_printed_syms + 4000 {
            last_printed_syms = decoder.symbols_processed();
            let link = decoder.link_info();
            eprintln!(
                "progress: {:.3} s, {} symbols, link={:?}, ts_packets={}, services={}",
                total as f64 / rate,
                decoder.symbols_processed(),
                link,
                decoder.ts_packet_count(),
                decoder.services().len()
            );
        }
    }
    if let Some(mut w) = ts {
        w.flush()?;
    }
    if let Some(w) = wav_file {
        w.finalize()?;
        eprintln!(
            "wrote {:.2} s audio ({} samples) to {}",
            wav_samples as f64 / 48_000.0,
            wav_samples,
            args.wav
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        );
    } else if args.wav.is_some() && want_audio {
        eprintln!("no audio decoded");
    }
    eprintln!(
        "done: {:.3} s, {} symbols, {} TS packets, rs_fail={}, tps={:?}",
        total as f64 / rate,
        decoder.symbols_processed(),
        packets,
        decoder.rs_failure_count(),
        decoder.tps()
    );
    let programs = decoder.current_programs();
    let events = decoder.epg_events();
    for svc in decoder.services() {
        let name = svc.name.as_deref().unwrap_or("?");
        let prov = svc.provider.as_deref().unwrap_or("");
        let streams: Vec<String> = svc
            .streams
            .iter()
            .map(|s| format!("{:?}:{:#x}({:?})", s.kind, s.pid, s.language))
            .collect();
        let now_playing = programs
            .get(&svc.program_number)
            .map(|p| format!(" · now: {p}"))
            .unwrap_or_default();
        eprintln!(
            "service {:5} PMT {:#06x} {:?} [{}] {}{}",
            svc.program_number,
            svc.pmt_pid,
            name,
            prov,
            streams.join(" "),
            now_playing
        );
    }
    if !events.is_empty() {
        eprintln!(
            "EIT: {} event(s), {} service(s) with a current programme at unix {}",
            events.len(),
            programs.len(),
            decoder.epg_now()
        );
    }
    Ok(())
}
