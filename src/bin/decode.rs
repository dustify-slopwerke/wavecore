//! Stable decode CLI.
//!
//! Reads an audio file (WAV/FLAC) or raw PCM on stdin, runs the
//! multi-hypothesis receiver, and writes the decoded AX.25 frames as monitor
//! text or JSON.  This is the supported entry point; `bench`, `probe`,
//! `magtrace` and friends are development tools whose flags may change.

use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use wavecore::audio::read_audio;
use wavecore::ax25::{Address, Ax25Frame};
use wavecore::fec::CorrectionConfig;
use wavecore::g3ruh;
use wavecore::hdlc::{DecodedFrame, HdlcConfig};
use wavecore::live::{LiveDecoder, LiveFrame};
use wavecore::modem::{
    DecodeOptions, DetectedFrame, decode, default_bell202_hypotheses, default_hf300_hypotheses,
};

#[derive(Parser, Debug)]
#[command(version, about = "Decode AX.25 AFSK packet audio")]
struct Args {
    /// Audio file (WAV or FLAC).
    #[arg(value_name = "FILE", required_unless_present = "stdin")]
    file: Option<PathBuf>,
    /// Read raw PCM from stdin instead of a file (e.g. `rtl_fm | decode`).
    #[arg(long, conflicts_with = "file")]
    stdin: bool,
    /// Raw PCM sample format for --stdin.
    #[arg(long, value_enum, default_value_t = InputFormat::S16le)]
    input_format: InputFormat,
    /// Sample rate of raw PCM for --stdin.
    #[arg(long, default_value_t = 44100)]
    sample_rate: u32,
    /// Interleaved channel count of raw PCM for --stdin.
    #[arg(long, default_value_t = 1)]
    channels: usize,
    /// Audio channel to decode for multi-channel input.
    #[arg(long)]
    channel: Option<usize>,
    /// Start offset in seconds.
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    /// Duration to decode in seconds (default: to end of input).
    #[arg(long, default_value_t = 1e9)]
    duration: f64,
    /// Symbol rate: 300 for HF AFSK (1600/1800 Hz), 1200 for Bell 202 AFSK,
    /// 9600 for G3RUH baseband.
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    /// CRC-aided repair level: 0 disables, 1-4 enables.  In streaming mode
    /// repairs are best-effort (no multi-phase confirmation); G3RUH ignores it.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=4))]
    fix: u8,
    /// A repaired frame must be reproduced by at least this many timing
    /// phases (or by two detector families).  Repair candidates seen by only
    /// one or two phases are usually CRC-aided false positives.
    #[arg(long, default_value_t = 3)]
    min_phases: usize,
    /// Emit CRC-valid frames even when an explicit NMEA checksum is wrong.
    /// By default such frames are treated as CRC collisions and suppressed.
    #[arg(long)]
    allow_bad_checksums: bool,
    /// Append decoded APRS summaries to text monitor lines.
    #[arg(long)]
    aprs: bool,
    /// Only output frames sourced from this callsign (SSID optional).
    #[arg(long, value_name = "CALL")]
    from: Option<String>,
    /// Only output frames addressed to this callsign (SSID optional).
    #[arg(long, value_name = "CALL")]
    to: Option<String>,
    /// Only output frames whose digipeater path contains this callsign
    /// (SSID optional).
    #[arg(long, value_name = "CALL")]
    via: Option<String>,
    /// Output format.  Streaming JSON is JSON Lines (one object per frame).
    #[arg(long, value_enum, default_value_t = Format::Text)]
    format: Format,
    /// Pretty-print JSON (file mode only).
    #[arg(long)]
    pretty: bool,
    /// Write output here instead of stdout.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Suppress the summary written to stderr.
    #[arg(long)]
    quiet: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    Text,
    Json,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum InputFormat {
    S16le,
    S16be,
    F32le,
}

fn validate_filters(args: &Args) -> Result<()> {
    for (name, value) in [
        ("from", args.from.as_deref()),
        ("to", args.to.as_deref()),
        ("via", args.via.as_deref()),
    ] {
        if let Some(value) = value {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                bail!("--{name} requires a callsign");
            }
            wavecore::link::Callsign::parse(trimmed)
                .with_context(|| format!("--{name} {value:?} is not a valid callsign"))?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_filters(&args)?;
    let mut writer: Box<dyn Write> = match &args.output {
        Some(path) => Box::new(BufWriter::new(
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
        )),
        None => Box::new(BufWriter::new(std::io::stdout().lock())),
    };

    if args.stdin {
        run_stream(&args, &mut writer)
    } else {
        run_file(&args, &mut writer)
    }
}

fn correction_config(level: u8) -> Option<CorrectionConfig> {
    (level > 0).then_some(CorrectionConfig {
        max_flips: level as usize,
        candidate_bits: 20,
        require_ax25: true,
        max_flip_energy: 1.2,
    })
}

/// Convert a G3RUH HDLC frame into the common detector record.
fn g3ruh_frame(frame: &DecodedFrame, sample_rate: f64) -> Option<DetectedFrame> {
    let ax25 = Ax25Frame::parse(&frame.data).ok()?;
    Some(DetectedFrame {
        raw: frame.data.clone(),
        ax25,
        time_s: frame.start_sample as f64 / sample_rate,
        crc_ok: true,
        corrected: false,
        flips: 0,
        hypothesis: "g3ruh".to_string(),
        agreement: 1,
        phases: 24,
        families: 1,
        mean_confidence: frame.mean_confidence(),
        min_confidence: frame.min_confidence(),
        flip_energy: 0.0,
    })
}

fn run_file(args: &Args, writer: &mut dyn Write) -> Result<()> {
    let path = args.file.as_ref().expect("clap requires FILE or --stdin");
    let audio = read_audio(path)?;
    let mono = audio.to_mono(args.channel)?;
    let sr = audio.sample_rate as f64;
    let a = ((args.start * sr) as usize).min(mono.len());
    let b = (((args.start + args.duration) * sr) as usize).min(mono.len());
    let slice = &mono[a..b.max(a)];

    let frames: Vec<DetectedFrame> = if (args.baud - 9600.0).abs() < 0.5 {
        g3ruh::demodulate(slice, sr, &HdlcConfig::default())
            .iter()
            .filter_map(|frame| g3ruh_frame(frame, sr))
            .filter(|f| args.allow_bad_checksums || f.ax25.nmea_checksum_ok() != Some(false))
            .filter(|f| frame_matches_filters(args, &f.ax25))
            .collect()
    } else {
        let hypotheses = if (args.baud - 300.0).abs() < 0.5 {
            default_hf300_hypotheses(sr)
        } else if (args.baud - 1200.0).abs() < 0.5 {
            default_bell202_hypotheses(sr, 1200.0)
        } else {
            bail!("supported baud rates are 300 (HF AFSK), 1200 (Bell 202 AFSK) and 9600 (G3RUH)");
        };
        let opts = DecodeOptions {
            hypotheses,
            correction: correction_config(args.fix),
            min_correction_phases: args.min_phases,
            dedupe_window_s: 0.25,
        };
        decode(slice, sr, &opts)
            .into_iter()
            .filter(|f| args.allow_bad_checksums || f.ax25.nmea_checksum_ok() != Some(false))
            .filter(|f| frame_matches_filters(args, &f.ax25))
            .collect()
    };

    match args.format {
        Format::Text => {
            for f in &frames {
                writeln!(
                    writer,
                    "{}",
                    text_line(f.time_s + args.start, &f.ax25, args.aprs)
                )?;
            }
        }
        Format::Json => {
            let doc = JsonDoc {
                file: path.display().to_string(),
                sample_rate: sr,
                start_s: args.start,
                frames: frames.iter().map(JsonFrame::from).collect(),
            };
            if args.pretty {
                serde_json::to_writer_pretty(&mut *writer, &doc)?;
            } else {
                serde_json::to_writer(&mut *writer, &doc)?;
            }
            writeln!(writer)?;
        }
    }
    writer.flush()?;

    if !args.quiet {
        let corrected = frames.iter().filter(|f| f.corrected).count();
        eprintln!(
            "{} frames ({} repaired) from {:.1}s of audio",
            frames.len(),
            corrected,
            slice.len() as f64 / sr
        );
    }
    Ok(())
}

/// One streaming demodulator with its display name.
fn run_stream(args: &Args, writer: &mut dyn Write) -> Result<()> {
    let g3ruh_stream = (args.baud - 9600.0).abs() < 0.5;
    let hf300_stream = (args.baud - 300.0).abs() < 0.5;
    if !g3ruh_stream && !hf300_stream && (args.baud - 1200.0).abs() > 0.5 {
        bail!("supported baud rates are 300 (HF AFSK), 1200 (Bell 202 AFSK) and 9600 (G3RUH)");
    }
    let sr = args.sample_rate as f64;
    if args.channels == 0 {
        bail!("--channels must be at least 1");
    }
    let channel = args.channel.unwrap_or(0);
    if channel >= args.channels {
        bail!(
            "--channel {channel} out of range for {} channels",
            args.channels
        );
    }

    // Use the same streaming receiver/arbitration as the live modem: one
    // selected decode per burst (clean CRC preferred, then fewest flips),
    // burst-start timestamps, and repair safety gates.
    let mut decoder = LiveDecoder::with_baud(sr, args.fix, false, args.baud);
    decoder.set_allow_bad_checksums(args.allow_bad_checksums);
    if !args.quiet {
        eprintln!(
            "streaming decoder: {} hypotheses at {sr} Hz",
            decoder.hypotheses().count()
        );
    }

    let mut pcm = PcmDecoder {
        format: args.input_format,
        channels: args.channels,
        channel,
        leftover: Vec::new(),
    };
    let start_samples = (args.start * sr).max(0.0) as u64;
    let max_samples = (args.duration * sr).max(0.0) as u64;
    let mut skipped = 0u64;
    let mut consumed = 0u64;
    let mut emitted = 0usize;
    let mut repaired = 0usize;

    let mut stdin = std::io::stdin().lock();
    let mut buf = [0u8; 16 * 1024];
    'read: loop {
        let n = stdin.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut samples = pcm.push(&buf[..n]);

        if skipped < start_samples {
            let take = ((start_samples - skipped) as usize).min(samples.len());
            samples.drain(..take);
            skipped += take as u64;
        }
        let remaining = max_samples.saturating_sub(consumed);
        if (samples.len() as u64) > remaining {
            samples.truncate(remaining as usize);
        }
        if samples.is_empty() {
            if consumed >= max_samples {
                break 'read;
            }
            continue;
        }
        consumed += samples.len() as u64;

        let frames = decoder.process(&samples);
        emit_stream_frames(frames, args, writer, &mut emitted, &mut repaired)?;
    }
    let frames = decoder.flush();
    emit_stream_frames(frames, args, writer, &mut emitted, &mut repaired)?;

    if !args.quiet {
        eprintln!(
            "{emitted} frames ({repaired} repaired) from {:.1}s of streamed audio",
            consumed as f64 / sr
        );
    }
    Ok(())
}

/// Filter and print frames emitted by the streaming receiver.
fn emit_stream_frames(
    frames: Vec<LiveFrame>,
    args: &Args,
    writer: &mut dyn Write,
    emitted: &mut usize,
    repaired: &mut usize,
) -> Result<()> {
    for frame in frames {
        if !args.allow_bad_checksums && frame.ax25.nmea_checksum_ok() == Some(false) {
            continue;
        }
        if !frame_matches_filters(args, &frame.ax25) {
            continue;
        }
        let t = frame.time_s + args.start;
        match args.format {
            Format::Text => writeln!(writer, "{}", text_line(t, &frame.ax25, args.aprs))?,
            Format::Json => {
                let json = JsonFrame::build(
                    t,
                    &frame.ax25,
                    &frame.data,
                    true,
                    frame.corrected,
                    frame.flips,
                    &frame.hypothesis,
                    1,
                    1,
                    1,
                    frame.mean_confidence,
                    frame.min_confidence,
                );
                serde_json::to_writer(&mut *writer, &json)?;
                writeln!(writer)?;
            }
        }
        writer.flush()?;
        *emitted += 1;
        if frame.corrected {
            *repaired += 1;
        }
    }
    Ok(())
}

/// Raw PCM to mono f32, carrying a partial sample across reads.
struct PcmDecoder {
    format: InputFormat,
    channels: usize,
    channel: usize,
    leftover: Vec<u8>,
}

impl PcmDecoder {
    fn push(&mut self, bytes: &[u8]) -> Vec<f32> {
        self.leftover.extend_from_slice(bytes);
        let bytes_per_sample = match self.format {
            InputFormat::S16le | InputFormat::S16be => 2,
            InputFormat::F32le => 4,
        };
        let frame_bytes = bytes_per_sample * self.channels;
        let usable = self.leftover.len() / frame_bytes * frame_bytes;
        let mut out = Vec::with_capacity(usable / frame_bytes);
        let offset = self.channel * bytes_per_sample;
        for chunk in self.leftover[..usable].chunks_exact(frame_bytes) {
            let sample = &chunk[offset..offset + bytes_per_sample];
            let value = match self.format {
                InputFormat::S16le => i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32768.0,
                InputFormat::S16be => i16::from_be_bytes([sample[0], sample[1]]) as f32 / 32768.0,
                InputFormat::F32le => {
                    f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]])
                }
            };
            out.push(value);
        }
        self.leftover.drain(..usable);
        out
    }
}

#[derive(Serialize)]
struct JsonDoc {
    file: String,
    sample_rate: f64,
    start_s: f64,
    frames: Vec<JsonFrame>,
}

#[derive(Serialize)]
struct JsonFrame {
    /// Position in the input, seconds.
    time_s: f64,
    source: String,
    destination: String,
    path: Vec<JsonAddr>,
    control: u8,
    pid: Option<u8>,
    info_text: String,
    info_hex: String,
    raw_hex: String,
    crc_ok: bool,
    corrected: bool,
    flips: usize,
    hypothesis: String,
    agreement: usize,
    phases: usize,
    families: usize,
    mean_confidence: f32,
    min_confidence: f32,
    /// Decoded APRS packet kind (`Position`, `Message`, ...), when the frame
    /// is an APRS UI frame that parsed beyond raw/invalid.
    aprs_kind: Option<String>,
    /// One-line APRS summary (source callsign plus decoded fields).
    aprs_summary: Option<String>,
    /// Structured decoded APRS fields (position, weather, message, ...).
    aprs: Option<wavecore::aprs::AprsDetail>,
}

#[derive(Serialize)]
struct JsonAddr {
    call: String,
    ssid: u8,
    repeated: bool,
}

impl JsonFrame {
    #[allow(clippy::too_many_arguments)]
    fn build(
        time_s: f64,
        frame: &Ax25Frame,
        raw: &[u8],
        crc_ok: bool,
        corrected: bool,
        flips: usize,
        hypothesis: &str,
        agreement: usize,
        phases: usize,
        families: usize,
        mean_confidence: f32,
        min_confidence: f32,
    ) -> Self {
        let repeated = frame.digipeaters.iter().rposition(|d| d.c_bit);
        let aprs_detail = wavecore::aprs::decode_detail(frame);
        let (aprs_kind, aprs_summary) = match &aprs_detail {
            Some(detail) => (Some(detail.kind.clone()), Some(detail.summary.clone())),
            None => (None, None),
        };
        JsonFrame {
            time_s,
            source: frame.src.display(),
            destination: frame.dest.display(),
            path: frame
                .digipeaters
                .iter()
                .enumerate()
                .map(|(i, d): (usize, &Address)| JsonAddr {
                    call: d.call.clone(),
                    ssid: d.ssid,
                    repeated: Some(i) == repeated,
                })
                .collect(),
            control: frame.control,
            pid: frame.pid,
            info_text: escape_info(&frame.info),
            info_hex: hex(&frame.info),
            raw_hex: hex(raw),
            crc_ok,
            corrected,
            flips,
            hypothesis: hypothesis.to_string(),
            agreement,
            phases,
            families,
            mean_confidence,
            min_confidence,
            aprs_kind,
            aprs_summary,
            aprs: aprs_detail,
        }
    }
}

impl From<&DetectedFrame> for JsonFrame {
    fn from(f: &DetectedFrame) -> Self {
        JsonFrame::build(
            f.time_s,
            &f.ax25,
            &f.raw,
            f.crc_ok,
            f.corrected,
            f.flips,
            &f.hypothesis,
            f.agreement,
            f.phases,
            f.families,
            f.mean_confidence,
            f.min_confidence,
        )
    }
}

/// Match a callsign filter (`CALL` or `CALL-SSID`) against an address.
fn call_filter_matches(filter: &str, addr: &Address) -> bool {
    let filter = filter.trim();
    if let Some((call, ssid)) = filter.split_once('-') {
        addr.call.eq_ignore_ascii_case(call) && ssid.parse::<u8>().ok() == Some(addr.ssid)
    } else {
        addr.call.eq_ignore_ascii_case(filter)
    }
}

fn frame_matches_filters(args: &Args, frame: &Ax25Frame) -> bool {
    if let Some(from) = &args.from
        && !call_filter_matches(from, &frame.src)
    {
        return false;
    }
    if let Some(to) = &args.to
        && !call_filter_matches(to, &frame.dest)
    {
        return false;
    }
    if let Some(via) = &args.via
        && !frame
            .digipeaters
            .iter()
            .any(|digi| call_filter_matches(via, digi))
    {
        return false;
    }
    true
}

/// Format one text-mode output line, optionally appending a decoded APRS
/// summary after `\t# `.
fn text_line(time_s: f64, frame: &Ax25Frame, aprs: bool) -> String {
    let monitor = frame.to_monitor_string();
    if aprs && let Some(detail) = wavecore::aprs::decode_detail(frame) {
        format!("{time_s:.3}\t{monitor}\t# {}", detail.summary)
    } else {
        format!("{time_s:.3}\t{monitor}")
    }
}

/// Printable ASCII passes through; everything else becomes `<0xNN>`, the
/// same convention TNC monitors and Dire Wolf use.
fn escape_info(info: &[u8]) -> String {
    let mut s = String::with_capacity(info.len());
    for &b in info {
        match b {
            0x20..=0x7E => s.push(b as char),
            _ => s.push_str(&format!("<0x{b:02x}>")),
        }
    }
    s
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}
