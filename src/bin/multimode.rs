//! Decode pager, ACARS and digital-voice signals from audio.
//!
//! This is the receive-only companion to the AX.25 `decode` tool.  It accepts
//! the same kind of discriminator audio (WAV/FLAC or raw PCM on stdin) and
//! runs the selected protocol decoders.

use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{ArgGroup, Parser, ValueEnum};
use wavecore::audio::read_audio;
use wavecore::dv::DvMode;
use wavecore::live::{Capture, install_signal_handlers, stop_requested, to_mono};
use wavecore::multimode::{
    MultimodeConfig, MultimodeEvent as Event, Squelch, StreamConfig, StreamDecoder, TimedEvent,
    VoiceWriter, decode_multimode,
};
use wavecore::pocsag::PocsagBaud;

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Decode POCSAG, FLEX, ACARS and digital-voice audio",
    group = ArgGroup::new("streaming").args(["live", "stream"]).multiple(false)
)]
struct Args {
    /// Audio file (WAV or FLAC).
    #[arg(value_name = "FILE", required_unless_present_any = ["stdin", "live"])]
    file: Option<PathBuf>,
    /// Read raw PCM from stdin.
    #[arg(long, conflicts_with = "file")]
    stdin: bool,
    /// Capture and decode live audio instead of a file.
    #[arg(long, conflicts_with_all = ["file", "stdin"])]
    live: bool,
    /// Decode a file or stdin as a live-style sliding-window stream.
    #[arg(long, conflicts_with = "live")]
    stream: bool,
    /// Capture input device for --live (default: system default).
    #[arg(long, value_name = "DEVICE", requires = "live")]
    input_device: Option<String>,
    /// Capture sample rate for --live (default: the device default).
    #[arg(long, value_name = "HZ", requires = "live")]
    capture_rate: Option<u32>,
    /// Streaming decode window in seconds for --live/--stream.
    #[arg(long, default_value_t = 3.0, requires = "streaming")]
    window: f64,
    /// Seconds between streaming decode windows for --live/--stream.
    #[arg(long, default_value_t = 1.0, requires = "streaming")]
    hop: f64,
    /// Suppress an identical streaming event seen again within this many seconds.
    #[arg(long, default_value_t = 6.0, requires = "streaming")]
    dedupe: f64,
    /// Hold ACARS fragments this many seconds to join blocks split across decode
    /// windows in --live/--stream mode (0 emits them immediately).
    #[arg(long, default_value_t = 8.0, requires = "streaming")]
    acars_hold: f64,
    /// Skip streaming decode windows below this RMS level in dBFS, or `auto`
    /// to track the recent signal peak.
    #[arg(
        long,
        value_name = "DBFS|auto",
        requires = "streaming",
        allow_hyphen_values = true
    )]
    squelch: Option<String>,
    /// Record the mono audio fed to the decoder as 16-bit WAV (--live/--stream).
    #[arg(long, value_name = "FILE", requires = "streaming")]
    record: Option<PathBuf>,
    /// Print absolute UTC timestamps instead of seconds since start
    /// (--live/--stream; values are relative to the process start).
    #[arg(long, requires = "streaming")]
    utc: bool,
    /// Print a per-protocol/per-mode event breakdown on shutdown.
    #[arg(long, requires = "streaming")]
    stats: bool,
    /// Raw PCM sample format for --stdin.
    #[arg(long, value_enum, default_value_t = InputFormat::S16le)]
    input_format: InputFormat,
    /// Sample rate of raw PCM (or informational for files).
    #[arg(long, default_value_t = 48_000)]
    sample_rate: u32,
    /// Interleaved channels in raw PCM.
    #[arg(long, default_value_t = 1)]
    channels: usize,
    /// Audio channel for multi-channel input.
    #[arg(long)]
    channel: Option<usize>,
    /// Start offset in seconds.
    #[arg(long, default_value_t = 0.0)]
    start: f64,
    /// Duration in seconds (default: to end).
    #[arg(long, default_value_t = 1e9)]
    duration: f64,
    /// Which protocol family to decode.
    #[arg(long, value_enum, default_value_t = Mode::Auto)]
    mode: Mode,
    /// Comma-separated DV modes: dmr,p25,p25p2,nxdn,dstar,fusion,m17,dpmr.
    #[arg(long, value_delimiter = ',')]
    dv_mode: Vec<DvModeArg>,
    /// P25 Phase 2 scrambler seed as WACN:SYSID:NAC (decimal or 0x hex).
    /// With a seed and a decodable superframe position, P25 Phase 2 window
    /// payloads are descrambled.
    #[arg(long, value_parser = wavecore::dv::p25p2::parse_seed)]
    p25_seed: Option<wavecore::dv::p25p2::P25p2Seed>,
    /// Symbol-timing phases per baud (higher helps weak recordings, costs CPU).
    #[arg(long, default_value_t = 8)]
    phases: usize,
    /// POCSAG bit rates to try (comma-separated; default all three).
    #[arg(long, value_delimiter = ',', value_enum, value_name = "BAUD")]
    pocsag_baud: Option<Vec<PocsagBaudArg>>,
    /// Output format: text lines or JSON Lines.
    #[arg(long, value_enum, default_value_t = Format::Text)]
    format: Format,
    /// Suppress the summary written to stderr.
    #[arg(long)]
    quiet: bool,
    /// Write DMR/NXDN/Fusion/M17 voice to this 8 kHz WAV (mbelib / libcodec2).
    #[arg(long, value_name = "FILE")]
    voice_out: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum InputFormat {
    S16le,
    F32le,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Mode {
    Auto,
    Pocsag,
    Flex,
    Acars,
    Dv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PocsagBaudArg {
    #[value(name = "512")]
    B512,
    #[value(name = "1200")]
    B1200,
    #[value(name = "2400")]
    B2400,
}

impl From<PocsagBaudArg> for PocsagBaud {
    fn from(value: PocsagBaudArg) -> Self {
        match value {
            PocsagBaudArg::B512 => PocsagBaud::B512,
            PocsagBaudArg::B1200 => PocsagBaud::B1200,
            PocsagBaudArg::B2400 => PocsagBaud::B2400,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DvModeArg {
    Dmr,
    P25,
    #[value(name = "p25p2")]
    P25p2,
    Nxdn,
    Dstar,
    Fusion,
    M17,
    Dpmr,
}

impl From<DvModeArg> for DvMode {
    fn from(value: DvModeArg) -> Self {
        match value {
            DvModeArg::Dmr => DvMode::Dmr,
            DvModeArg::P25 => DvMode::P25Phase1,
            DvModeArg::P25p2 => DvMode::P25Phase2,
            DvModeArg::Nxdn => DvMode::Nxdn,
            DvModeArg::Dstar => DvMode::DStar,
            DvModeArg::Fusion => DvMode::Fusion,
            DvModeArg::M17 => DvMode::M17,
            DvModeArg::Dpmr => DvMode::Dpmr,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    Text,
    Json,
}

impl Args {
    fn multimode_config(&self) -> MultimodeConfig {
        MultimodeConfig {
            phases: self.phases.clamp(1, 256),
            pocsag_bauds: match &self.pocsag_baud {
                Some(bauds) => bauds.iter().copied().map(PocsagBaud::from).collect(),
                None => vec![PocsagBaud::B512, PocsagBaud::B1200, PocsagBaud::B2400],
            },
            pocsag: matches!(self.mode, Mode::Auto | Mode::Pocsag),
            flex: matches!(self.mode, Mode::Auto | Mode::Flex),
            acars: matches!(self.mode, Mode::Auto | Mode::Acars),
            dv: matches!(self.mode, Mode::Auto | Mode::Dv),
            dv_modes: self.dv_mode.iter().copied().map(DvMode::from).collect(),
            include_invalid: false,
            p25p2_seed: self.p25_seed,
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.live {
        return run_live(&args);
    }
    if args.stream {
        return run_stream(&args);
    }

    let mut writer: Box<dyn Write> = Box::new(BufWriter::new(std::io::stdout().lock()));
    let (mono, sample_rate) = load_audio(&args)?;

    let a = ((args.start * sample_rate) as usize).min(mono.len());
    let b = (((args.start + args.duration) * sample_rate) as usize).min(mono.len());
    let slice = &mono[a..b.max(a)];

    let events = decode_multimode(slice, sample_rate, &args.multimode_config());

    match args.format {
        Format::Text => {
            for event in &events {
                write_text(&mut *writer, event, args.start, None)?;
            }
        }
        Format::Json => {
            for event in &events {
                serde_json::to_writer(&mut *writer, event)?;
                writeln!(writer)?;
            }
        }
    }
    writer.flush()?;

    if let Some(path) = &args.voice_out {
        write_voice(path, &events, args.quiet)?;
    }

    if !args.quiet {
        eprintln!(
            "{} events from {:.1}s of audio ({} Hz)",
            events.len(),
            slice.len() as f64 / sample_rate,
            sample_rate
        );
    }
    Ok(())
}

/// Capture live audio and decode sliding windows until stopped, `--duration`
/// expires, or the input stream ends.
fn run_live(args: &Args) -> Result<()> {
    if args.start != 0.0 {
        bail!("--start is not supported with --live");
    }
    if args.channels == 0 {
        bail!("--channels must be at least 1");
    }
    let channels: u16 = args
        .channels
        .try_into()
        .context("--channels exceeds the ALSA channel limit")?;

    install_signal_handlers()?;
    let capture = Capture::open(
        args.input_device.as_deref(),
        args.capture_rate,
        Some(channels),
    )?;
    let rate = capture.sample_rate as f64;
    if let Some(channel) = args.channel
        && channel >= capture.channels as usize
    {
        bail!(
            "--channel {channel} out of range for {} captured channels",
            capture.channels
        );
    }

    let mut decoder = StreamDecoder::new(rate, stream_config(args)?);

    if !args.quiet {
        eprintln!(
            "live multimode: {} at {} Hz, {} ch (window {:.1}s, hop {:.1}s, dedupe {:.1}s, acars-hold {:.1}s)",
            capture.device_name,
            capture.sample_rate,
            capture.channels,
            if args.window > 0.0 { args.window } else { 3.0 },
            if args.hop > 0.0 { args.hop } else { 1.0 },
            if args.dedupe >= 0.0 { args.dedupe } else { 0.0 },
            if args.acars_hold >= 0.0 {
                args.acars_hold
            } else {
                0.0
            },
        );
    }

    let mut sink = EventSink::new(args)?;
    let mut recorder = match &args.record {
        Some(path) => Some(AudioRecorder::create(path, rate)?),
        None => None,
    };
    let started = Instant::now();
    let mut blocks = 0usize;

    while started.elapsed().as_secs_f64() < args.duration {
        if stop_requested() {
            break;
        }
        match capture.rx.recv_timeout(Duration::from_millis(200)) {
            Ok(block) => {
                blocks += 1;
                let mono = to_mono(&block, capture.channels, args.channel);
                if let Some(recorder) = recorder.as_mut() {
                    recorder.write(&mono)?;
                }
                for timed in decoder.push(&mono) {
                    sink.emit(timed)?;
                }
                sink.flush()?;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    for timed in decoder.flush() {
        sink.emit(timed)?;
    }
    let printed = sink.finish(args.quiet)?;
    if let Some(recorder) = recorder {
        recorder.finish(rate, args.quiet)?;
    }

    if !args.quiet {
        eprintln!(
            "{} events from {:.1}s of audio ({} blocks, {} windows, {} skipped, {} dropped)",
            printed,
            started.elapsed().as_secs_f64(),
            blocks,
            decoder.windows_decoded(),
            decoder.windows_skipped(),
            capture.dropped_blocks(),
        );
    }
    Ok(())
}

/// Records the mono audio fed to the decoder as 16-bit WAV.
struct AudioRecorder {
    path: PathBuf,
    writer: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    samples: usize,
}

impl AudioRecorder {
    fn create(path: &std::path::Path, sample_rate: f64) -> Result<Self> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sample_rate.round().max(1.0) as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        Ok(Self {
            path: path.to_path_buf(),
            writer: hound::WavWriter::create(path, spec)?,
            samples: 0,
        })
    }

    fn write(&mut self, samples: &[f32]) -> Result<()> {
        for &sample in samples {
            let value = (f64::from(sample).clamp(-1.0, 1.0) * 32767.0) as i16;
            self.writer.write_sample(value)?;
        }
        self.samples += samples.len();
        Ok(())
    }

    fn finish(self, sample_rate: f64, quiet: bool) -> Result<()> {
        let path = self.path;
        self.writer.finalize()?;
        if !quiet {
            eprintln!(
                "recorded {} samples ({:.1}s) to {}",
                self.samples,
                self.samples as f64 / sample_rate,
                path.display()
            );
        }
        Ok(())
    }
}

/// Incremental output target shared by `--live` and `--stream`.
#[derive(Default)]
struct EventCounts {
    pocsag: usize,
    flex: usize,
    acars: usize,
    dv: std::collections::BTreeMap<&'static str, usize>,
}

struct EventSink {
    writer: Box<dyn Write>,
    voice: Option<VoiceWriter>,
    format: Format,
    utc_base: Option<std::time::SystemTime>,
    counts: EventCounts,
    stats: bool,
    printed: usize,
}

impl EventSink {
    fn new(args: &Args) -> Result<Self> {
        Ok(Self {
            writer: Box::new(BufWriter::new(std::io::stdout().lock())),
            voice: match &args.voice_out {
                Some(path) => Some(VoiceWriter::create(path)?),
                None => None,
            },
            format: args.format,
            utc_base: args.utc.then(std::time::SystemTime::now),
            counts: EventCounts::default(),
            stats: args.stats,
            printed: 0,
        })
    }

    fn emit(&mut self, timed: TimedEvent) -> Result<()> {
        let TimedEvent { time_s, event } = timed;
        if let Some(voice) = self.voice.as_mut() {
            voice.push(&event)?;
        }
        let utc = self.utc_base.map(|base| {
            wavecore::live::utc_datetime(base + std::time::Duration::from_secs_f64(time_s.max(0.0)))
        });
        match &event {
            Event::POCSAG(_) => self.counts.pocsag += 1,
            Event::FLEX(_) => self.counts.flex += 1,
            Event::ACARS(_) => self.counts.acars += 1,
            Event::DV(frame) => {
                *self.counts.dv.entry(frame.mode.as_str()).or_default() += 1;
            }
        }
        emit(
            &mut *self.writer,
            event,
            time_s,
            self.format,
            utc.as_deref(),
        )?;
        self.printed += 1;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }

    fn finish(mut self, quiet: bool) -> Result<usize> {
        self.writer.flush()?;
        if let Some(voice) = self.voice.take() {
            voice.finish(quiet)?;
        }
        if self.stats {
            let dv_total: usize = self.counts.dv.values().sum();
            eprintln!(
                "stats: POCSAG {} FLEX {} ACARS {} DV {}",
                self.counts.pocsag, self.counts.flex, self.counts.acars, dv_total
            );
            if !self.counts.dv.is_empty() {
                let breakdown: Vec<String> = self
                    .counts
                    .dv
                    .iter()
                    .map(|(mode, count)| format!("{mode} {count}"))
                    .collect();
                eprintln!("stats: DV {}", breakdown.join(", "));
            }
        }
        Ok(self.printed)
    }
}

fn stream_config(args: &Args) -> Result<StreamConfig> {
    Ok(StreamConfig {
        decode: args.multimode_config(),
        window_s: args.window,
        hop_s: args.hop,
        dedupe_s: args.dedupe,
        acars_hold_s: args.acars_hold,
        squelch: squelch_from_arg(args.squelch.as_deref())?,
    })
}

fn squelch_from_arg(value: Option<&str>) -> Result<Squelch> {
    match value {
        None => Ok(Squelch::Off),
        Some(value) if value.eq_ignore_ascii_case("auto") => Ok(Squelch::Auto { margin_db: 10.0 }),
        Some(value) => value
            .parse::<f64>()
            .map(Squelch::Fixed)
            .map_err(|_| anyhow::anyhow!("invalid --squelch {value:?}: expected dBFS or auto")),
    }
}

fn stream_duration_samples(duration: f64, rate: f64) -> usize {
    if !duration.is_finite() || duration <= 0.0 {
        0
    } else {
        (duration * rate).round().min(usize::MAX as f64) as usize
    }
}

fn feed_stream(
    decoder: &mut StreamDecoder,
    sink: &mut EventSink,
    recorder: &mut Option<AudioRecorder>,
    mono: &[f32],
    skip: &mut usize,
    remaining: &mut usize,
) -> Result<()> {
    let mut samples = mono;
    if *skip > 0 {
        let taken = (*skip).min(samples.len());
        samples = &samples[taken..];
        *skip -= taken;
    }
    if samples.len() > *remaining {
        samples = &samples[..*remaining];
    }
    *remaining -= samples.len();
    if let Some(recorder) = recorder.as_mut() {
        recorder.write(samples)?;
    }
    for timed in decoder.push(samples) {
        sink.emit(timed)?;
    }
    sink.flush()
}

fn decode_pcm(bytes: &[u8], args: &Args, channel: usize) -> Vec<f32> {
    match args.input_format {
        InputFormat::S16le => bytes
            .chunks_exact(2 * args.channels)
            .map(|frame| {
                let offset = 2 * channel;
                f32::from(i16::from_le_bytes([frame[offset], frame[offset + 1]])) / 32768.0
            })
            .collect(),
        InputFormat::F32le => bytes
            .chunks_exact(4 * args.channels)
            .map(|frame| {
                let offset = 4 * channel;
                f32::from_le_bytes([
                    frame[offset],
                    frame[offset + 1],
                    frame[offset + 2],
                    frame[offset + 3],
                ])
            })
            .collect(),
    }
}

/// Decode a file or stdin as a live-style sliding-window stream, so piped
/// scanner/SDR audio is processed as it arrives instead of being buffered to
/// EOF.
fn run_stream(args: &Args) -> Result<()> {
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

    let mut sink = EventSink::new(args)?;
    let mut blocks = 0usize;
    let mut decoder;
    let rate: f64;
    let mut recorder: Option<AudioRecorder>;

    if args.stdin {
        rate = f64::from(args.sample_rate);
        if !args.quiet {
            stream_banner(args, "stdin", rate);
        }
        recorder = match &args.record {
            Some(path) => Some(AudioRecorder::create(path, rate)?),
            None => None,
        };
        decoder = StreamDecoder::new(rate, stream_config(args)?);
        let frame_bytes = args.channels
            * match args.input_format {
                InputFormat::S16le => 2,
                InputFormat::F32le => 4,
            };
        let mut skip = (args.start.max(0.0) * rate) as usize;
        let mut remaining = stream_duration_samples(args.duration, rate);
        let mut stdin = std::io::stdin().lock();
        let mut buffer = vec![0u8; frame_bytes * 4096];
        let mut carry: Vec<u8> = Vec::new();
        while remaining > 0 {
            let read = stdin.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            carry.extend_from_slice(&buffer[..read]);
            let usable = carry.len() / frame_bytes * frame_bytes;
            if usable == 0 {
                continue;
            }
            let mono = decode_pcm(&carry[..usable], args, channel);
            blocks += 1;
            feed_stream(
                &mut decoder,
                &mut sink,
                &mut recorder,
                &mono,
                &mut skip,
                &mut remaining,
            )?;
            carry.drain(..usable);
        }
    } else {
        let path = args.file.as_ref().expect("clap requires FILE or --stdin");
        let audio = read_audio(path)?;
        rate = f64::from(audio.sample_rate);
        let mono = audio.to_mono(args.channel)?;
        if !args.quiet {
            stream_banner(args, &path.display().to_string(), rate);
        }
        recorder = match &args.record {
            Some(path) => Some(AudioRecorder::create(path, rate)?),
            None => None,
        };
        decoder = StreamDecoder::new(rate, stream_config(args)?);
        let mut skip = (args.start.max(0.0) * rate) as usize;
        let mut remaining = stream_duration_samples(args.duration, rate);
        for chunk in mono.chunks(4096) {
            if remaining == 0 {
                break;
            }
            blocks += 1;
            feed_stream(
                &mut decoder,
                &mut sink,
                &mut recorder,
                chunk,
                &mut skip,
                &mut remaining,
            )?;
        }
    }

    for timed in decoder.flush() {
        sink.emit(timed)?;
    }
    let windows = decoder.windows_decoded();
    let skipped = decoder.windows_skipped();
    let printed = sink.finish(args.quiet)?;
    if let Some(recorder) = recorder {
        recorder.finish(rate, args.quiet)?;
    }

    if !args.quiet {
        eprintln!(
            "{} events from streaming audio ({} blocks, {} windows, {} skipped)",
            printed, blocks, windows, skipped
        );
    }
    Ok(())
}

fn stream_banner(args: &Args, source: &str, rate: f64) {
    eprintln!(
        "streaming {source} at {rate:.0} Hz (window {:.1}s, hop {:.1}s, dedupe {:.1}s, acars-hold {:.1}s)",
        if args.window > 0.0 { args.window } else { 3.0 },
        if args.hop > 0.0 { args.hop } else { 1.0 },
        if args.dedupe >= 0.0 { args.dedupe } else { 0.0 },
        if args.acars_hold >= 0.0 {
            args.acars_hold
        } else {
            0.0
        },
    );
}

/// Print one event, placing it on the absolute stream timeline.
fn emit(
    writer: &mut dyn Write,
    mut event: Event,
    time_s: f64,
    format: Format,
    utc: Option<&str>,
) -> Result<()> {
    event.set_time_s(time_s);
    match format {
        Format::Text => write_text(writer, &event, 0.0, utc)?,
        Format::Json => {
            let mut value = serde_json::to_value(&event)?;
            if let Some(utc) = utc
                && let Some(object) = value.as_object_mut()
            {
                object.insert(
                    "utc".to_string(),
                    serde_json::Value::String(utc.to_string()),
                );
            }
            serde_json::to_writer(&mut *writer, &value)?;
            writeln!(writer)?;
        }
    }
    Ok(())
}

fn write_voice(path: &std::path::Path, events: &[Event], quiet: bool) -> Result<()> {
    let mut voice = VoiceWriter::create(path)?;
    for event in events {
        voice.push(event)?;
    }
    voice.finish(quiet)
}

fn load_audio(args: &Args) -> Result<(Vec<f32>, f64)> {
    if args.stdin {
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
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes)?;
        let mut mono = Vec::new();
        match args.input_format {
            InputFormat::S16le => {
                for frame in bytes.chunks_exact(2 * args.channels) {
                    let off = 2 * channel;
                    let sample = i16::from_le_bytes([frame[off], frame[off + 1]]);
                    mono.push(f32::from(sample) / 32768.0);
                }
            }
            InputFormat::F32le => {
                for frame in bytes.chunks_exact(4 * args.channels) {
                    let off = 4 * channel;
                    let sample = f32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]);
                    mono.push(sample);
                }
            }
        }
        Ok((mono, f64::from(args.sample_rate)))
    } else {
        let path = args.file.as_ref().expect("clap requires FILE or --stdin");
        let audio = read_audio(path)?;
        let mono = audio.to_mono(args.channel)?;
        Ok((mono, f64::from(audio.sample_rate)))
    }
}

fn write_text(writer: &mut dyn Write, event: &Event, start: f64, utc: Option<&str>) -> Result<()> {
    let timestamp = match utc {
        Some(label) => label.to_string(),
        None => format!("{:.3}", event.time_s() + start),
    };
    writeln!(
        writer,
        "{}",
        wavecore::multimode::format_text(event, &timestamp)
    )?;
    Ok(())
}
