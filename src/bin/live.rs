//! Live AX.25 audio: capture, decode, record, and transmit with PTT + CSMA.
//!
//! Subcommands:
//!
//! * `devices`  — list ALSA/PipeWire devices with supported rates/channels.
//! * `capture`  — decode (and optionally record) live discriminator audio.
//! * `send`     — transmit one frame, waiting for a clear channel.
//! * `serve`    — decode continuously and transmit lines from stdin.
//! * `kiss`     — KISS TNC over TCP (transparent; the host runs AX.25).
//! * `agw`      — AGWPE TNC over TCP with the connected-mode link layer.
//! * `daemon`   — one TOML-configured process serving both KISS and AGWPE.
//! * `netrom`   — NET/ROM node and router with a local console.
//! * `ptt`      — exercise a serial RTS/DTR PTT line.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;
use wavecore::agw_service::{AgwService, AgwServiceConfig};
use wavecore::aprs_is::{AprsIsClient, MessageGate};
use wavecore::ax25::{Address, Ax25Frame, build_ui_frame, parse_address_field};
use wavecore::beacon::BeaconConfig;
use wavecore::csma::{Csma, CsmaConfig};
use wavecore::daemon::{
    AprsIsDaemonConfig, AudioConfig, BeaconDaemonConfig, BeaconKindConfig, DaemonConfig,
    DecodeConfig, DigipeaterDaemonConfig, EXAMPLE_CONFIG, MultimodeDaemonConfig, MultimodeDvMode,
    MultimodeMode, OutputFormat as DaemonFormat, PttLineConfig, TransmitConfig,
};
use wavecore::dv::DvMode;
use wavecore::kiss::{KissConfig, KissFrame};
use wavecore::link::Callsign;
use wavecore::live::{
    Capture, DcdConfig, DcdState, LiveDecoder, LiveFrame, Playback, TxOutcome, WavRecorder,
    install_signal_handlers, recording_path, stop_requested, to_mono, transmit, utc_clock,
    utc_stamp,
};
use wavecore::multimode::{
    MultimodeConfig as MmConfig, MultimodeEvent, Squelch as MmSquelch,
    StreamConfig as MmStreamConfig, StreamDecoder as MmStreamDecoder, TimedEvent as MmTimedEvent,
    VoiceWriter as MmVoiceWriter, format_text as mm_format_text,
};
use wavecore::net::{AgwServer, AgwServerEvent, KissServer, KissServerEvent};
use wavecore::netrom::{NETROM_PID, NR_DEFAULT_NEIGHBOUR_QUALITY};
use wavecore::netrom_circuit::CircuitConfig;
use wavecore::netrom_node::{NetRomNode, NetRomNodeConfig, NetRomNodeEvent};
use wavecore::pocsag::PocsagBaud;
use wavecore::ptt::{CommandPtt, Ptt, PttLine};
#[cfg(unix)]
use wavecore::ptt::{Cm108Ptt, SerialPtt};
use wavecore::station::StationConfig;
use wavecore::tx::{
    AfskParams, TxTiming, build_transmission_baud, parse_call, parse_hex, parse_path,
};

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Live AX.25 audio: capture, decode, record, and transmit with PTT and CSMA"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List audio devices and their supported configurations.
    Devices(DevicesCmd),
    /// Capture live audio, decode AX.25 frames, optionally record WAVs.
    Capture(CaptureCmd),
    /// Transmit one AX.25 frame with CSMA and PTT.
    Send(SendCmd),
    /// Capture/decode continuously and transmit lines read from stdin.
    Serve(ServeCmd),
    /// Run a KISS TNC over TCP on live audio (host implements AX.25).
    Kiss(KissCmd),
    /// Run an AGWPE TNC over TCP with connected-mode AX.25.
    Agw(AgwCmd),
    /// Run one TOML-configured daemon serving KISS and AGWPE together.
    Daemon(DaemonCmd),
    /// Run a standalone AX.25/APRS digipeater (no config file needed).
    Digipeat(DigipeatCmd),
    /// Transmit a periodic APRS position beacon (no config file needed).
    Beacon(BeaconCmd),
    /// Upload decoded APRS frames to APRS-IS (no config file needed).
    AprsIs(AprsIsCmd),
    /// Run a NET/ROM node and router with a line console.
    Netrom(NetRomCmd),
    /// Exercise or inspect a serial PTT line.
    Ptt(PttCmd),
    /// Compute the APRS-IS passcode for a callsign.
    AprsPasscode(AprsPasscodeCmd),
    /// Report audio, PTT, codec and test-asset availability.
    Doctor(DoctorCmd),
}

#[derive(Args, Debug)]
struct DoctorCmd {
    /// Emit JSON instead of a table.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct DevicesCmd {
    /// Emit JSON instead of a table.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug, Clone)]
struct InputArgs {
    /// Discriminator input device (id, name, or unique substring).
    #[arg(long, value_name = "DEVICE", default_value = "default")]
    device: String,
    /// Capture sample rate; default uses the device's native/default rate.
    #[arg(long)]
    rate: Option<u32>,
    /// Capture channel count; default uses the device's default.
    #[arg(long)]
    channels: Option<u16>,
    /// Channel to decode from multi-channel discriminator audio (default:
    /// average all channels).
    #[arg(long)]
    channel: Option<usize>,
    /// Second input (e.g. receiver speaker audio) recorded simultaneously.
    /// Requires --record-dir.
    #[arg(long, value_name = "DEVICE")]
    speaker_device: Option<String>,
    /// Record inputs to WAV files in this directory.
    #[arg(long, value_name = "DIR")]
    record_dir: Option<PathBuf>,
    /// DCD threshold in dBFS.  Omit for adaptive noise-floor tracking (+6 dB).
    #[arg(long, allow_hyphen_values = true)]
    dcd_threshold_db: Option<f32>,
    /// DCD hold time after the last loud audio, milliseconds.
    #[arg(long, default_value_t = 100)]
    dcd_hang_ms: u64,
    /// Stop after this many seconds (default: until Ctrl-C).
    #[arg(long)]
    duration: Option<f64>,
}

impl InputArgs {
    fn dcd_config(&self) -> DcdConfig {
        DcdConfig {
            threshold_dbfs: self.dcd_threshold_db,
            above_floor_db: 6.0,
            hang: Duration::from_millis(self.dcd_hang_ms),
        }
    }
}

#[derive(Args, Debug, Clone)]
struct DecodeArgs {
    /// CRC-aided repair level (0 disables).
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=4))]
    fix: u8,
    /// Add the expensive Dire Wolf A+ detector branch.
    #[arg(long)]
    aplus: bool,
    /// Accept CRC-valid frames whose explicit NMEA checksum is wrong.
    #[arg(long)]
    allow_bad_checksums: bool,
    /// Append decoded APRS summaries to text monitor lines.
    #[arg(long)]
    aprs: bool,
    /// Only print frames sourced from this callsign (SSID optional).
    #[arg(long, value_name = "CALL")]
    from: Option<String>,
    /// Only print frames addressed to this callsign (SSID optional).
    #[arg(long, value_name = "CALL")]
    to: Option<String>,
    /// Only print frames whose path contains this digipeater (SSID optional).
    #[arg(long, value_name = "CALL")]
    via: Option<String>,
    /// Output format for decoded frames.
    #[arg(long, value_enum, default_value_t = Format::Text)]
    format: Format,
    /// Suppress startup/summary messages on stderr and decoded-frame output.
    #[arg(long)]
    quiet: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Format {
    Text,
    Json,
}

#[derive(Args, Debug, Clone)]
struct TxArgs {
    /// Output (transmit) audio device.  Use `null` to discard audio, or
    /// `pulse` to route through the sound server.
    #[arg(long, value_name = "DEVICE", default_value = "default")]
    output_device: String,
    /// Route transmit audio to this PulseAudio/PipeWire sink (e.g.
    /// `alsa_output.usb-...analog-stereo`).  Implies `--output-device pulse`
    /// when the output device is left at its default, so audio does not go to
    /// whatever the desktop is currently using.
    #[arg(long, value_name = "SINK")]
    sink: Option<String>,
    /// Output sample rate; default uses the device's default.
    #[arg(long)]
    out_rate: Option<u32>,
    /// Output channel count; default uses the device's default.
    #[arg(long)]
    out_channels: Option<u16>,
    /// Serial port carrying PTT via RTS or DTR.
    #[arg(long, value_name = "PORT", conflicts_with = "ptt_hidraw")]
    ptt_port: Option<PathBuf>,
    /// CM108/CM119 hidraw device for GPIO PTT (e.g. /dev/hidraw0).
    #[arg(long, value_name = "DEVICE")]
    ptt_hidraw: Option<PathBuf>,
    /// CM108 GPIO number used for PTT (1-8; PTT is usually GPIO3).
    #[arg(long, default_value_t = 3)]
    ptt_gpio: u8,
    /// Serial modem-control line used for PTT.
    #[arg(long, value_enum, default_value_t = PttLineArg::Rts)]
    ptt_line: PttLineArg,
    /// Treat the PTT line as active-low.
    #[arg(long)]
    ptt_invert: bool,
    /// Shell command to key PTT (alternative to --ptt-port).
    #[arg(long, value_name = "CMD")]
    ptt_on_command: Option<String>,
    /// Shell command to unkey PTT.
    #[arg(long, value_name = "CMD")]
    ptt_off_command: Option<String>,
    /// TXDELAY: PTT key-up to first audio flag, milliseconds.
    #[arg(long, default_value_t = 300)]
    tx_delay_ms: u64,
    /// TXTAIL: last audio bit to PTT release, milliseconds.
    #[arg(long, default_value_t = 100)]
    tx_tail_ms: u64,
    /// KISS SLOTTIME, milliseconds.
    #[arg(long, default_value_t = 100)]
    slot_ms: u64,
    /// KISS PERSIST, 0..=255 (higher transmits sooner).
    #[arg(long, default_value_t = 63)]
    persist: u8,
    /// Skip carrier sense and transmit immediately.
    #[arg(long)]
    no_csma: bool,
    /// Give up waiting for a clear channel after this many seconds (0 = wait
    /// forever).
    #[arg(long, default_value_t = 30.0)]
    csma_timeout: f64,
    /// Symbol rate (1200 Bell 202, 9600 G3RUH, or 300 HF AFSK with
    /// --mark 1600 --space 1800).
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
    /// Mark tone, Hz (default: 1600 at 300 baud, otherwise 1200).
    #[arg(long)]
    mark: Option<f64>,
    /// Space tone, Hz (default: 1800 at 300 baud, otherwise 2200).
    #[arg(long)]
    space: Option<f64>,
    /// Peak amplitude, 0..1.
    #[arg(long, default_value_t = 0.5)]
    amplitude: f32,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PttLineArg {
    Rts,
    Dtr,
}

impl From<PttLineArg> for PttLine {
    fn from(v: PttLineArg) -> Self {
        match v {
            PttLineArg::Rts => PttLine::Rts,
            PttLineArg::Dtr => PttLine::Dtr,
        }
    }
}

/// The device selector actually passed to cpal for transmit audio.
fn output_selector(tx: &TxArgs) -> &str {
    if tx.sink.is_some() && tx.output_device == "default" {
        "pulse"
    } else {
        &tx.output_device
    }
}

/// Apply `--sink` by exporting `PULSE_SINK` before the audio backend opens a
/// connection.  The ALSA `pulse` PCM runs an in-process libpulse client, and
/// libpulse sends each new stream to `PULSE_SINK` when it is set.
fn apply_pulse_sink(tx: &TxArgs) -> Result<()> {
    let Some(sink) = &tx.sink else { return Ok(()) };
    let dev = tx.output_device.to_ascii_lowercase();
    if dev != "default" && dev != "pulse" {
        bail!(
            "--sink routes the PulseAudio/PipeWire output; use --output-device pulse \
             (or leave it default), not {:?}",
            tx.output_device
        );
    }
    #[cfg(unix)]
    {
        let key = std::ffi::CString::new("PULSE_SINK")?;
        let val = std::ffi::CString::new(sink.as_str()).context("--sink contains a NUL byte")?;
        let rc = unsafe { libc::setenv(key.as_ptr(), val.as_ptr(), 1) };
        if rc != 0 {
            bail!("failed to set PULSE_SINK");
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = sink;
        bail!("--sink selects a PulseAudio/PipeWire sink and is only supported on Unix")
    }
}

impl TxArgs {
    fn csma_config(&self) -> CsmaConfig {
        CsmaConfig {
            slot_time: Duration::from_millis(self.slot_ms.max(1)),
            persistence: self.persist,
            tx_delay: Duration::from_millis(self.tx_delay_ms),
            tx_tail: Duration::from_millis(self.tx_tail_ms),
            carrier_sense_delay: Duration::ZERO,
            seed: seed_from_clock(),
        }
    }

    fn timing(&self) -> TxTiming {
        TxTiming {
            tx_delay: Duration::from_millis(self.tx_delay_ms),
            tx_tail: Duration::from_millis(self.tx_tail_ms),
        }
    }

    fn afsk(&self, sample_rate: f64) -> AfskParams {
        let (default_mark, default_space) = wavecore::tx::default_tones(self.baud);
        AfskParams {
            sample_rate,
            baud: self.baud,
            mark_hz: self.mark.unwrap_or(default_mark),
            space_hz: self.space.unwrap_or(default_space),
            amplitude: self.amplitude,
        }
    }

    /// Render one frame with the configured modulation: Bell 202 AFSK, or
    /// G3RUH 9600-baud baseband when `--baud 9600` is selected.
    fn build_audio(&self, frame: &[u8], sample_rate: f64, timing: &TxTiming) -> Vec<f32> {
        build_transmission_baud(frame, &self.afsk(sample_rate), timing)
    }

    fn ptt(&self) -> Result<Ptt> {
        if let Some(device) = &self.ptt_hidraw {
            #[cfg(unix)]
            {
                return Ok(Ptt::Cm108(Cm108Ptt::open(
                    device.clone(),
                    self.ptt_gpio,
                    !self.ptt_invert,
                )?));
            }
            #[cfg(not(unix))]
            {
                let _ = device;
                bail!("CM108 PTT is only supported on Unix");
            }
        }
        if let Some(port) = &self.ptt_port {
            #[cfg(unix)]
            {
                return Ok(Ptt::Serial(SerialPtt::open(
                    port.clone(),
                    self.ptt_line.into(),
                    !self.ptt_invert,
                )?));
            }
            #[cfg(not(unix))]
            {
                let _ = port;
                bail!("serial PTT is only supported on Unix");
            }
        }
        match (&self.ptt_on_command, &self.ptt_off_command) {
            (Some(on), Some(off)) => Ok(Ptt::Command(CommandPtt::new(on.clone(), off.clone()))),
            (None, None) => Ok(Ptt::None),
            _ => bail!("--ptt-on-command and --ptt-off-command must be given together"),
        }
    }
}

fn seed_from_clock() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x5EED)
        ^ ((std::process::id() as u64) << 32)
        | 1
}

#[derive(Args, Debug, Clone)]
struct FrameArgs {
    /// Source callsign with optional SSID.
    #[arg(long, required_unless_present_any = ["raw_hex", "tnc2"])]
    source: Option<String>,
    /// Destination callsign with optional SSID.
    #[arg(long, required_unless_present_any = ["raw_hex", "tnc2"])]
    dest: Option<String>,
    /// Comma-separated digipeater path; trailing '*' sets the H bit.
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
}

fn build_frame(a: &FrameArgs) -> Result<Vec<u8>> {
    if let Some(line) = &a.tnc2 {
        return Ok(wavecore::ax25::parse_tnc2(line)
            .map_err(anyhow::Error::msg)?
            .raw);
    }
    if let Some(hex) = &a.raw_hex {
        return parse_hex(hex);
    }
    let src_text = a
        .source
        .as_deref()
        .context("--source is required unless --raw-hex is used")?;
    let dst_text = a
        .dest
        .as_deref()
        .context("--dest is required unless --raw-hex is used")?;
    frame_with_info(
        src_text,
        dst_text,
        &a.path,
        match &a.info_hex {
            Some(hex) => parse_hex(hex)?,
            None => a.info.as_bytes().to_vec(),
        },
    )
}

/// Turn one `live serve` stdin line into a frame: a full TNC2 monitor line
/// (`SRC>DEST[,PATH]:info`) is transmitted as parsed, otherwise the line is
/// the information field of a UI frame built from the configured addresses.
fn serve_line_frame(info: &str, source: &str, dest: &str, path: &str) -> Result<Vec<u8>> {
    if let Some((header, _)) = info.split_once(':')
        && header.contains('>')
        && let Ok(frame) = wavecore::ax25::parse_tnc2(info)
    {
        return Ok(frame.raw);
    }
    frame_with_info(source, dest, path, info.as_bytes().to_vec())
}

fn frame_with_info(src: &str, dst: &str, path: &str, info: Vec<u8>) -> Result<Vec<u8>> {
    let (src_call, src_ssid) = parse_call(src)?;
    let (dst_call, dst_ssid) = parse_call(dst)?;
    let digis = parse_path(path)?;
    let refs: Vec<(&str, u8, bool)> = digis.iter().map(|(c, s, r)| (c.as_str(), *s, *r)).collect();
    Ok(build_ui_frame(
        (&src_call, src_ssid),
        (&dst_call, dst_ssid),
        &refs,
        &info,
    ))
}

#[derive(Args, Debug, Clone)]
struct MessageArgs {
    /// Source callsign for stdin lines.
    #[arg(long)]
    source: String,
    /// Destination callsign for stdin lines.
    #[arg(long)]
    dest: String,
    /// Digipeater path for stdin lines.
    #[arg(long, default_value = "")]
    path: String,
}

#[derive(Args, Debug)]
struct CaptureCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    /// Symbol rate: 300 for HF AFSK, 1200 for Bell 202 AFSK, 9600 for G3RUH
    /// (decode only).
    #[arg(long, default_value_t = 1200.0)]
    baud: f64,
}

#[derive(Args, Debug)]
struct SendCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    tx: TxArgs,
    #[command(flatten)]
    frame: FrameArgs,
}

#[derive(Args, Debug)]
struct ServeCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    #[command(flatten)]
    message: MessageArgs,
    /// Exit when stdin reaches EOF instead of continuing to monitor.
    #[arg(long)]
    exit_on_eof: bool,
}

#[derive(Args, Debug)]
struct KissCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    /// TCP address for KISS clients.
    #[arg(long, default_value = "127.0.0.1:8001")]
    listen: String,
}

#[derive(Args, Debug)]
struct AgwCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    /// TCP address for AGWPE clients.
    #[arg(long, default_value = "127.0.0.1:8000")]
    listen: String,
    /// Window size (k / MAXFRAME): unacknowledged I frames per connection.
    #[arg(long, default_value_t = 4)]
    maxframe: usize,
    /// N1: maximum information field length in an I frame.
    #[arg(long, default_value_t = 256)]
    paclen: usize,
    /// N2: retries before a link is declared failed.
    #[arg(long, default_value_t = 10)]
    retry: u32,
    /// T1 (FRACK): acknowledgement timeout in seconds.
    #[arg(long, default_value_t = 3.0)]
    frack: f64,
    /// T2 (RESPTIME): delayed-acknowledgement time in seconds.
    #[arg(long, default_value_t = 1.0)]
    resp_time: f64,
    /// T3 (CHECK): inactivity poll time in seconds.
    #[arg(long, default_value_t = 300.0)]
    check_time: f64,
    /// Start connections in AX.25 v2.0 mode (SABM, modulo 8).
    #[arg(long)]
    v20: bool,
    /// Negotiate AX.25 v2.2 parameters with XID after connecting.
    #[arg(long)]
    xid: bool,
    /// Use multi-SREJ (selective reject with a list of missing frames).
    #[arg(long)]
    multi_srej: bool,
}

#[derive(Args, Debug)]
struct DaemonCmd {
    /// TOML configuration file (see wavecore.example.toml).
    #[arg(long, value_name = "FILE", required_unless_present = "example")]
    config: Option<PathBuf>,
    /// Print the example configuration and exit.
    #[arg(long)]
    example: bool,
    /// Parse and validate the configuration, print a summary, and exit
    /// without opening any audio device.
    #[arg(long, requires = "config")]
    check: bool,
}

#[derive(Args, Debug)]
struct DigipeatCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    /// Station callsign stamped into repeated frames (e.g. N0CALL-1).
    #[arg(long)]
    callsign: String,
    /// Exact aliases consumed in one hop (comma-separated, repeatable).
    #[arg(long = "alias", value_delimiter = ',', default_value = "WIDE1-1")]
    aliases: Vec<String>,
    /// WIDEn-N prefixes (comma-separated, repeatable).
    #[arg(long = "wide", value_delimiter = ',', default_value = "WIDE")]
    wide_prefixes: Vec<String>,
    /// Duplicate suppression window in seconds (0 disables).
    #[arg(long = "dedupe", default_value_t = 30.0)]
    dedupe_s: f64,
    /// Preemptive digipeating (scan later slots, drop unused prior slots).
    #[arg(long)]
    preempt: bool,
    /// Validate the settings, print a summary, and exit without opening audio.
    #[arg(long)]
    check: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BeaconKindArg {
    Position,
    Status,
    Object,
}

impl From<BeaconKindArg> for BeaconKindConfig {
    fn from(value: BeaconKindArg) -> Self {
        match value {
            BeaconKindArg::Position => BeaconKindConfig::Position,
            BeaconKindArg::Status => BeaconKindConfig::Status,
            BeaconKindArg::Object => BeaconKindConfig::Object,
        }
    }
}

#[derive(Args, Debug)]
struct BeaconCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    /// Report kind: position (default), status or object.
    #[arg(long, value_enum, default_value_t = BeaconKindArg::Position)]
    kind: BeaconKindArg,
    /// Beacon source callsign (e.g. N0CALL-9).
    #[arg(long)]
    source: String,
    /// APRS destination callsign.
    #[arg(long, default_value = "APRS")]
    destination: String,
    /// Digipeater path, comma-separated CALL[:SSID] entries.
    #[arg(long, default_value = "")]
    path: String,
    /// Latitude in decimal degrees, north positive (position beacons).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
    latitude: f64,
    /// Longitude in decimal degrees, east positive (position beacons).
    #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
    longitude: f64,
    /// Two characters: APRS symbol table then symbol code (position).
    #[arg(long, default_value = "/>")]
    symbol: String,
    /// Comment (position/object) or status text (status).
    #[arg(long, default_value = "")]
    comment: String,
    /// APRS object name (1-9 characters) for object beacons.
    #[arg(long, default_value = "")]
    object_name: String,
    /// Transmit a killed object (`_`) instead of a live object (`*`).
    #[arg(long)]
    object_killed: bool,
    /// Seconds between beacons.
    #[arg(long = "every", default_value_t = 600.0)]
    every_s: f64,
    /// Validate the settings, print a summary, and exit without opening audio.
    #[arg(long)]
    check: bool,
}

#[derive(Args, Debug)]
struct AprsIsCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    /// APRS-IS login callsign (e.g. N0CALL-9).
    #[arg(long)]
    callsign: String,
    /// APRS-IS server as HOST:PORT.
    #[arg(long, default_value = "rotate.aprs2.net:14580")]
    server: String,
    /// APRS-IS passcode (-1 for unverified/read-only); see live aprs-passcode.
    #[arg(long, default_value_t = -1)]
    passcode: i32,
    /// Optional server-side filter expression.
    #[arg(long, default_value = "")]
    filter: String,
    /// Duplicate suppression window in seconds (0 disables).
    #[arg(long = "dedupe", default_value_t = 30.0)]
    dedupe_s: f64,
    /// Relay IS messages addressed to stations recently heard on RF.
    #[arg(long)]
    gate_messages: bool,
    /// How long a station counts as recently heard, seconds.
    #[arg(long = "gate-heard", default_value_t = 1800.0)]
    gate_heard_s: f64,
    /// Validate the settings, print a summary, and exit without opening audio.
    #[arg(long)]
    check: bool,
}

#[derive(Args, Debug)]
struct NetRomCmd {
    #[command(flatten)]
    input: InputArgs,
    #[command(flatten)]
    decode: DecodeArgs,
    #[command(flatten)]
    tx: TxArgs,
    /// Callsign of this NET/ROM node.
    #[arg(long)]
    node_call: String,
    /// Node mnemonic/alias advertised in NODES broadcasts (max 6 chars).
    #[arg(long, default_value = "")]
    alias: String,
    /// Direct AX.25 neighbour, CALL[:QUALITY]; repeatable.
    #[arg(long = "neighbour", value_name = "CALL[:QUALITY]")]
    neighbours: Vec<String>,
    /// AX.25 digipeater path for NET/ROM traffic, CALL[:SSID][,...]; repeatable.
    #[arg(long = "digipeater", value_name = "PATH")]
    digipeaters: Vec<String>,
    /// Per-neighbour digipeater path, CALL=PATH; repeatable.  Overrides
    /// --digipeater for unicast traffic to that neighbour.
    #[arg(long = "neighbour-path", value_name = "CALL=PATH")]
    neighbour_paths: Vec<String>,
    /// Static route NODE:NEXT_HOP[:QUALITY]; repeatable.
    #[arg(long = "route", value_name = "NODE:NEXT_HOP[:QUALITY]")]
    routes: Vec<String>,
    /// NODES broadcast interval in minutes (0 disables).
    #[arg(long, default_value_t = 30.0)]
    nodes_interval: f64,
    /// TTL for locally originated packets.
    #[arg(long, default_value_t = 16)]
    ttl: u8,
    /// Refuse incoming circuits instead of accepting them.
    #[arg(long)]
    no_accept: bool,
    /// NET/ROM window size.
    #[arg(long, default_value_t = 4)]
    window: u8,
    /// Maximum information bytes per INFO packet.
    #[arg(long, default_value_t = 236)]
    paclen: usize,
    /// N2: retries before a circuit fails.
    #[arg(long, default_value_t = 3)]
    retry: u8,
    /// T1 (acknowledgement/retry) seconds.
    #[arg(long, default_value_t = 120.0)]
    t1: f64,
    /// T2 (delayed acknowledgement) seconds.
    #[arg(long, default_value_t = 5.0)]
    t2: f64,
    /// T4 (busy-peer recovery) seconds.
    #[arg(long, default_value_t = 180.0)]
    t4: f64,
    /// Request a BPQ "spy" connection when originating circuits.
    #[arg(long)]
    spy: bool,
    /// Offer and accept BPQ L4 (zlib) compression on circuits.
    #[arg(long)]
    compress: bool,
}

#[derive(Args, Debug)]
struct AprsPasscodeCmd {
    /// Callsign (SSID is ignored), e.g. N0CALL-9.
    callsign: String,
}

#[derive(Args, Debug)]
struct PttCmd {
    /// Serial port to exercise.
    #[arg(long, value_name = "PORT", required_unless_present = "hidraw")]
    port: Option<PathBuf>,
    /// CM108/CM119 hidraw device to exercise (e.g. /dev/hidraw0).
    #[arg(long, value_name = "DEVICE")]
    hidraw: Option<PathBuf>,
    /// CM108 GPIO number (1-8; PTT is usually GPIO3).
    #[arg(long, default_value_t = 3)]
    gpio: u8,
    #[arg(long, value_enum, default_value_t = PttLineArg::Rts)]
    line: PttLineArg,
    /// Treat the line as active-low.
    #[arg(long)]
    invert: bool,
    /// Only read back the current line state.
    #[arg(long)]
    check: bool,
    /// Seconds to hold the line asserted when toggling.
    #[arg(long, default_value_t = 1.0)]
    seconds: f64,
}

fn main() -> Result<()> {
    // alsa-lib prints plugin-probing failures (OSS, dmix, channel maps) to
    // stderr.  Redirect them into a thread-local buffer on the main thread so
    // `live devices` output stays readable.  Runtime stream errors still come
    // through cpal's error callback.
    #[cfg(target_os = "linux")]
    let _alsa_quiet = alsa::Output::local_error_handler().ok();
    let cli = Cli::parse();
    match cli.cmd {
        Command::Devices(c) => run_devices(c),
        Command::Capture(c) => run_capture(c),
        Command::Send(c) => run_send(c),
        Command::Serve(c) => run_serve(c),
        Command::Kiss(c) => run_kiss(c),
        Command::Agw(c) => run_agw(c),
        Command::Daemon(c) => run_daemon(c),
        Command::Digipeat(c) => run_digipeat(c),
        Command::Beacon(c) => run_beacon(c),
        Command::AprsIs(c) => run_aprs_is(c),
        Command::Netrom(c) => run_netrom(c),
        Command::Ptt(c) => run_ptt(c),
        Command::AprsPasscode(c) => run_aprs_passcode(c),
        Command::Doctor(c) => run_doctor(c),
    }
}

// ---------------------------------------------------------------------------
// devices
// ---------------------------------------------------------------------------

fn run_devices(cmd: DevicesCmd) -> Result<()> {
    let devices = wavecore::live::list_devices()?;
    if cmd.json {
        println!("{}", serde_json::to_string_pretty(&devices)?);
        return Ok(());
    }
    if devices.is_empty() {
        println!("No audio devices reported by the default host.");
        return Ok(());
    }
    for d in devices {
        let mut tags = Vec::new();
        if d.default_input {
            tags.push("default input");
        }
        if d.default_output {
            tags.push("default output");
        }
        println!(
            "{}\n  {}{}",
            d.id,
            d.name,
            if tags.is_empty() {
                String::new()
            } else {
                format!("  [{}]", tags.join(", "))
            }
        );
        if let Some(i) = &d.input {
            println!(
                "  in : {}ch  {}..{} Hz  {}",
                join_u16(&i.channels),
                i.min_rate,
                i.max_rate,
                i.formats.join("/")
            );
        }
        if let Some(o) = &d.output {
            println!(
                "  out: {}ch  {}..{} Hz  {}",
                join_u16(&o.channels),
                o.min_rate,
                o.max_rate,
                o.formats.join("/")
            );
        }
    }
    Ok(())
}

fn join_u16(v: &[u16]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

// ---------------------------------------------------------------------------
// capture plumbing shared by capture/send/serve
// ---------------------------------------------------------------------------

struct ConsumerReport {
    label: &'static str,
    device: String,
    sample_rate: u32,
    channels: u16,
    seconds: f64,
    recorded_frames: u64,
    dropped_blocks: u64,
    path: Option<PathBuf>,
    decoded_frames: usize,
}

/// Open the requested inputs, creating recorders when a record directory was
/// given.  Returns the captures, their recorders and the shared timestamp.
struct OpenInputs {
    disc: Capture,
    speaker: Option<Capture>,
    disc_recorder: Option<WavRecorder>,
    speaker_recorder: Option<WavRecorder>,
    stamp: String,
}

fn open_inputs(input: &InputArgs) -> Result<OpenInputs> {
    if input.speaker_device.is_some() && input.record_dir.is_none() {
        bail!("--speaker-device requires --record-dir");
    }
    let stamp = utc_stamp();
    let mut disc_recorder = None;
    let mut speaker_recorder = None;
    if let Some(dir) = &input.record_dir {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating record directory {}", dir.display()))?;
    }
    let disc = Capture::open(Some(&input.device), input.rate, input.channels)?;
    if let Some(dir) = &input.record_dir {
        let path = recording_path(dir, "disc", &stamp);
        disc_recorder = Some(WavRecorder::create(path, disc.sample_rate, disc.channels)?);
    }
    let speaker = match &input.speaker_device {
        Some(sel) => {
            let cap = Capture::open(Some(sel), input.rate, input.channels)?;
            if let Some(dir) = &input.record_dir {
                let path = recording_path(dir, "speaker", &stamp);
                speaker_recorder = Some(WavRecorder::create(path, cap.sample_rate, cap.channels)?);
            }
            Some(cap)
        }
        None => None,
    };
    Ok(OpenInputs {
        disc,
        speaker,
        disc_recorder,
        speaker_recorder,
        stamp,
    })
}

/// Streaming multimode decoder fed from the same capture as the AX.25
/// decoder.
struct MultimodeFeed {
    decoder: MmStreamDecoder,
    events: Sender<MmTimedEvent>,
}

fn multimode_decode_config(section: &MultimodeDaemonConfig) -> MmConfig {
    let dv = matches!(section.mode, MultimodeMode::Auto | MultimodeMode::Dv);
    let dv_modes = section
        .dv_modes
        .iter()
        .map(|mode| match mode {
            MultimodeDvMode::Dmr => DvMode::Dmr,
            MultimodeDvMode::P25 => DvMode::P25Phase1,
            MultimodeDvMode::P25p2 => DvMode::P25Phase2,
            MultimodeDvMode::Nxdn => DvMode::Nxdn,
            MultimodeDvMode::Dstar => DvMode::DStar,
            MultimodeDvMode::Fusion => DvMode::Fusion,
            MultimodeDvMode::M17 => DvMode::M17,
            MultimodeDvMode::Dpmr => DvMode::Dpmr,
        })
        .collect();
    let pocsag_bauds = section
        .pocsag_bauds
        .iter()
        .filter_map(|baud| match baud {
            512 => Some(PocsagBaud::B512),
            1200 => Some(PocsagBaud::B1200),
            2400 => Some(PocsagBaud::B2400),
            _ => None,
        })
        .collect();
    MmConfig {
        phases: section.phases,
        p25p2_seed: section
            .p25_seed
            .as_deref()
            .and_then(|text| wavecore::dv::p25p2::parse_seed(text).ok()),
        pocsag_bauds,
        pocsag: matches!(section.mode, MultimodeMode::Auto | MultimodeMode::Pocsag),
        flex: matches!(section.mode, MultimodeMode::Auto | MultimodeMode::Flex),
        acars: matches!(section.mode, MultimodeMode::Auto | MultimodeMode::Acars),
        dv,
        dv_modes,
        include_invalid: false,
    }
}

fn multimode_stream_config(section: &MultimodeDaemonConfig) -> MmStreamConfig {
    let squelch = if section.squelch_auto {
        MmSquelch::Auto { margin_db: 10.0 }
    } else if let Some(dbfs) = section.squelch_dbfs {
        MmSquelch::Fixed(dbfs)
    } else {
        MmSquelch::Off
    };
    MmStreamConfig {
        decode: multimode_decode_config(section),
        window_s: section.window_s,
        hop_s: section.hop_s,
        dedupe_s: section.dedupe_s,
        acars_hold_s: section.acars_hold_s,
        squelch,
    }
}

fn multimode_mode_name(mode: MultimodeMode) -> &'static str {
    match mode {
        MultimodeMode::Auto => "auto",
        MultimodeMode::Pocsag => "POCSAG",
        MultimodeMode::Flex => "FLEX",
        MultimodeMode::Acars => "ACARS",
        MultimodeMode::Dv => "DV",
    }
}

/// Formats and counts live multimode events from the daemon's shared capture.
struct MultimodePrinter {
    writer: Box<dyn Write>,
    format: DaemonFormat,
    utc_base: Option<SystemTime>,
    stats: bool,
    quiet: bool,
    voice: Option<MmVoiceWriter>,
    counts: BTreeMap<&'static str, usize>,
    dv_counts: BTreeMap<&'static str, usize>,
}

impl MultimodePrinter {
    fn new(section: &MultimodeDaemonConfig) -> Result<Self> {
        let writer: Box<dyn Write> = match &section.output {
            Some(path) => Box::new(BufWriter::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .with_context(|| format!("opening {}", path.display()))?,
            )),
            None => Box::new(BufWriter::new(std::io::stdout())),
        };
        Ok(Self {
            writer,
            format: section.format,
            utc_base: section.utc.then(SystemTime::now),
            stats: section.stats,
            quiet: section.quiet,
            voice: match &section.voice_out {
                Some(path) => Some(MmVoiceWriter::create(path)?),
                None => None,
            },
            counts: BTreeMap::new(),
            dv_counts: BTreeMap::new(),
        })
    }

    fn print(&mut self, timed: MmTimedEvent) -> Result<()> {
        if let Some(voice) = self.voice.as_mut() {
            voice.push(&timed.event)?;
        }
        let label = match self.utc_base {
            Some(base) => {
                wavecore::live::utc_datetime(base + Duration::from_secs_f64(timed.time_s.max(0.0)))
            }
            None => format!("{:.3}", timed.time_s),
        };
        if !self.quiet {
            match self.format {
                DaemonFormat::Text => {
                    writeln!(self.writer, "{}", mm_format_text(&timed.event, &label))?;
                }
                DaemonFormat::Json => {
                    let mut value = serde_json::to_value(&timed.event)?;
                    if self.utc_base.is_some()
                        && let Some(object) = value.as_object_mut()
                    {
                        object.insert("utc".to_string(), serde_json::Value::String(label.clone()));
                    }
                    serde_json::to_writer(&mut self.writer, &value)?;
                    writeln!(self.writer)?;
                }
            }
        }
        self.writer.flush()?;
        match &timed.event {
            MultimodeEvent::POCSAG(_) => *self.counts.entry("POCSAG").or_default() += 1,
            MultimodeEvent::FLEX(_) => *self.counts.entry("FLEX").or_default() += 1,
            MultimodeEvent::ACARS(_) => *self.counts.entry("ACARS").or_default() += 1,
            MultimodeEvent::DV(frame) => {
                *self.counts.entry("DV").or_default() += 1;
                *self.dv_counts.entry(frame.mode.as_str()).or_default() += 1;
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.writer.flush()?;
        if let Some(voice) = self.voice.take() {
            voice.finish(self.quiet)?;
        }
        if !self.stats {
            return Ok(());
        }
        let total: usize = self.counts.values().sum();
        if total == 0 {
            eprintln!("multimode stats: 0 events");
            return Ok(());
        }
        let parts: Vec<String> = self
            .counts
            .iter()
            .map(|(name, count)| format!("{name} {count}"))
            .collect();
        eprintln!("multimode stats: {total} events ({})", parts.join(", "));
        if !self.dv_counts.is_empty() {
            let dv: Vec<String> = self
                .dv_counts
                .iter()
                .map(|(mode, count)| format!("{mode} {count}"))
                .collect();
            eprintln!("multimode stats: DV {}", dv.join(", "));
        }
        Ok(())
    }
}

/// Spawn the consumer for one capture: optional recording, optional DCD, and
/// optional streaming decode.
#[allow(clippy::too_many_arguments)]
fn spawn_consumer(
    label: &'static str,
    capture: Capture,
    recorder: Option<WavRecorder>,
    dcd: Option<Arc<DcdState>>,
    decoder: Option<LiveDecoder>,
    channel: Option<usize>,
    stop: Arc<AtomicBool>,
    frames: Option<Sender<LiveFrame>>,
    quiet: bool,
) -> std::thread::JoinHandle<Result<ConsumerReport>> {
    spawn_consumer_impl(
        label, capture, recorder, dcd, decoder, channel, stop, frames, quiet, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_consumer_impl(
    label: &'static str,
    capture: Capture,
    recorder: Option<WavRecorder>,
    dcd: Option<Arc<DcdState>>,
    decoder: Option<LiveDecoder>,
    channel: Option<usize>,
    stop: Arc<AtomicBool>,
    frames: Option<Sender<LiveFrame>>,
    quiet: bool,
    multimode: Option<MultimodeFeed>,
) -> std::thread::JoinHandle<Result<ConsumerReport>> {
    std::thread::spawn(move || {
        let mut recorder = recorder;
        let mut dcd = dcd;
        let mut decoder = decoder;
        let mut multimode = multimode;
        let mut decoded = 0usize;
        let mut observed_frames = 0u64;
        let device = capture.device_name.clone();
        let rate = capture.sample_rate;
        let channels = capture.channels;
        let mode = if decoder.is_some() {
            "decode"
        } else if dcd.is_some() {
            "carrier sense"
        } else if multimode.is_some() {
            "multimode"
        } else {
            "record"
        };
        if !quiet {
            eprintln!("[{label}] {device}: {mode}, {rate} Hz, {channels}ch");
        }
        loop {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            match capture.rx.recv_timeout(Duration::from_millis(200)) {
                Ok(block) => {
                    observed_frames += (block.len() / channels.max(1) as usize) as u64;
                    if let Some(rec) = recorder.as_mut() {
                        rec.push(&block)?;
                    }
                    if dcd.is_some() || decoder.is_some() || multimode.is_some() {
                        let mono = to_mono(&block, channels, channel);
                        if let Some(d) = dcd.as_mut() {
                            d.observe(&mono);
                        }
                        if let Some(dec) = decoder.as_mut() {
                            for f in dec.process(&mono) {
                                decoded += 1;
                                if let Some(tx) = &frames {
                                    let _ = tx.send(f);
                                }
                            }
                        }
                        if let Some(mm) = multimode.as_mut() {
                            for timed in mm.decoder.push(&mono) {
                                let _ = mm.events.send(timed);
                            }
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        if let Some(dec) = decoder.as_mut() {
            for f in dec.flush() {
                decoded += 1;
                if let Some(tx) = &frames {
                    let _ = tx.send(f);
                }
            }
        }
        if let Some(mm) = multimode.as_mut() {
            for timed in mm.decoder.flush() {
                let _ = mm.events.send(timed);
            }
        }
        let recorded_frames = recorder.as_ref().map(|r| r.frames).unwrap_or(0);
        let seconds = observed_frames as f64 / rate as f64;
        let path = recorder.as_ref().map(|r| r.path.clone());
        if let Some(rec) = recorder.take() {
            rec.finish()?;
        }
        Ok(ConsumerReport {
            label,
            device,
            sample_rate: rate,
            channels,
            seconds,
            recorded_frames,
            dropped_blocks: capture.dropped_blocks(),
            path,
            decoded_frames: decoded,
        })
    })
}

fn join_report(handle: std::thread::JoinHandle<Result<ConsumerReport>>) -> Result<ConsumerReport> {
    match handle.join() {
        Ok(r) => r,
        Err(_) => bail!("audio consumer thread panicked"),
    }
}

#[derive(Serialize)]
struct SessionDoc {
    stamp: String,
    started_utc: String,
    stopped_utc: String,
    duration_s: f64,
    inputs: Vec<SessionInput>,
}

#[derive(Serialize)]
struct SessionInput {
    label: String,
    device: String,
    sample_rate: u32,
    channels: u16,
    recorded_frames: u64,
    dropped_blocks: u64,
    wav: Option<String>,
    decoded_frames: usize,
}

fn write_session(dir: &std::path::Path, doc: &SessionDoc) -> Result<()> {
    let path = dir.join(format!("session-{}.json", doc.stamp));
    std::fs::write(&path, serde_json::to_vec_pretty(doc)?)
        .with_context(|| format!("writing {}", path.display()))?;
    eprintln!("session metadata: {}", path.display());
    Ok(())
}

fn report_to_session(r: &ConsumerReport) -> SessionInput {
    SessionInput {
        label: r.label.to_string(),
        device: r.device.clone(),
        sample_rate: r.sample_rate,
        channels: r.channels,
        recorded_frames: r.recorded_frames,
        dropped_blocks: r.dropped_blocks,
        wav: r.path.as_ref().map(|p| p.display().to_string()),
        decoded_frames: r.decoded_frames,
    }
}

/// Warn when transmit audio would go to whatever the desktop is using.
fn warn_if_default_output(tx: &TxArgs, playback: &Playback) {
    if tx.sink.is_none() && tx.output_device.eq_ignore_ascii_case("default") {
        eprintln!(
            "warning: TX audio is routed to the desktop default output ({}) and will be \
             audible; use --output-device null for silent tests, or --output-device pulse \
             --sink <radio-sink> to feed a radio",
            playback.device_name
        );
    }
}

fn print_summaries(reports: &[ConsumerReport], quiet: bool) {
    if quiet {
        return;
    }
    for r in reports {
        eprintln!(
            "[{}] {} frames recorded ({:.1}s at {} Hz), {} decoded, {} blocks dropped",
            r.label,
            r.recorded_frames,
            r.seconds,
            r.sample_rate,
            r.decoded_frames,
            r.dropped_blocks
        );
    }
}

fn is_done(stop: &AtomicBool, started: Instant, duration: Option<f64>) -> bool {
    if stop_requested() {
        stop.store(true, Ordering::SeqCst);
    }
    if let Some(d) = duration
        && started.elapsed().as_secs_f64() >= d
    {
        stop.store(true, Ordering::SeqCst);
    }
    stop.load(Ordering::SeqCst)
}

// ---------------------------------------------------------------------------
// capture
// ---------------------------------------------------------------------------

fn run_capture(cmd: CaptureCmd) -> Result<()> {
    cmd.decode.validate_filters()?;
    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    let inputs = open_inputs(&cmd.input)?;
    let dcd = Arc::new(DcdState::new(cmd.input.dcd_config()));
    let (frame_tx, frame_rx) = mpsc::channel::<LiveFrame>();

    let disc_rate = inputs.disc.sample_rate;
    let mut decoder =
        LiveDecoder::with_baud(disc_rate as f64, cmd.decode.fix, cmd.decode.aplus, cmd.baud);
    decoder.set_allow_bad_checksums(cmd.decode.allow_bad_checksums);
    if !cmd.decode.quiet {
        eprintln!(
            "streaming decoder: {} hypotheses at {} Hz",
            decoder.hypotheses().count(),
            disc_rate
        );
    }

    let mut handles = Vec::new();
    handles.push(spawn_consumer(
        "disc",
        inputs.disc,
        inputs.disc_recorder,
        Some(dcd),
        Some(decoder),
        cmd.input.channel,
        stop.clone(),
        Some(frame_tx),
        cmd.decode.quiet,
    ));
    if let Some(speaker) = inputs.speaker {
        handles.push(spawn_consumer(
            "speaker",
            speaker,
            inputs.speaker_recorder,
            None,
            None,
            None,
            stop.clone(),
            None,
            cmd.decode.quiet,
        ));
    }

    let started = Instant::now();
    let start_utc = utc_clock();
    let mut printer = FramePrinter::with_filters(
        cmd.decode.format,
        cmd.decode.aprs,
        cmd.decode.from.clone(),
        cmd.decode.to.clone(),
        cmd.decode.via.clone(),
    );
    let mut stdout = BufWriter::new(std::io::stdout().lock());
    while !is_done(&stop, started, cmd.input.duration) {
        match frame_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(frame) => {
                if !cmd.decode.quiet {
                    printer.print(&mut stdout, &frame)?;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    stop.store(true, Ordering::SeqCst);
    stdout.flush()?;
    // Drain frames the consumers flush (and any still queued) before joining.
    loop {
        match frame_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(frame) => {
                if !cmd.decode.quiet {
                    printer.print(&mut stdout, &frame)?;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if handles.iter().all(|handle| handle.is_finished()) {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    stdout.flush()?;

    let mut reports = Vec::new();
    for h in handles {
        reports.push(join_report(h)?);
    }
    if let Some(dir) = &cmd.input.record_dir {
        let doc = SessionDoc {
            stamp: inputs.stamp,
            started_utc: start_utc,
            stopped_utc: utc_clock(),
            duration_s: started.elapsed().as_secs_f64(),
            inputs: reports.iter().map(report_to_session).collect(),
        };
        write_session(dir, &doc)?;
    }
    print_summaries(&reports, cmd.decode.quiet);
    Ok(())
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

struct FramePrinter {
    format: Format,
    aprs: bool,
    from: Option<String>,
    to: Option<String>,
    via: Option<String>,
}

impl FramePrinter {
    #[cfg(test)]
    fn with_aprs(format: Format, aprs: bool) -> Self {
        Self::with_filters(format, aprs, None, None, None)
    }

    fn with_filters(
        format: Format,
        aprs: bool,
        from: Option<String>,
        to: Option<String>,
        via: Option<String>,
    ) -> Self {
        Self {
            format,
            aprs,
            from,
            to,
            via,
        }
    }

    fn print(&mut self, out: &mut impl Write, f: &LiveFrame) -> Result<()> {
        if let Some(from) = &self.from
            && !call_filter_matches(from, &f.ax25.src)
        {
            return Ok(());
        }
        if let Some(to) = &self.to
            && !call_filter_matches(to, &f.ax25.dest)
        {
            return Ok(());
        }
        if let Some(via) = &self.via
            && !f
                .ax25
                .digipeaters
                .iter()
                .any(|digi| call_filter_matches(via, digi))
        {
            return Ok(());
        }
        match self.format {
            Format::Text => {
                let summary = if self.aprs {
                    wavecore::aprs::decode_detail(&f.ax25).map(|detail| detail.summary)
                } else {
                    None
                };
                match summary {
                    Some(summary) => writeln!(
                        out,
                        "{} +{:.3}\t{}\t# {}",
                        utc_clock(),
                        f.time_s,
                        f.ax25.to_monitor_string(),
                        summary
                    )?,
                    None => writeln!(
                        out,
                        "{} +{:.3}\t{}",
                        utc_clock(),
                        f.time_s,
                        f.ax25.to_monitor_string()
                    )?,
                }
            }
            Format::Json => {
                let doc = JsonFrame::from(f);
                serde_json::to_writer(&mut *out, &doc)?;
                writeln!(out)?;
            }
        }
        out.flush()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// send
// ---------------------------------------------------------------------------

fn run_send(cmd: SendCmd) -> Result<()> {
    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    let frame = build_frame(&cmd.frame)?;
    apply_pulse_sink(&cmd.tx)?;
    let playback = Playback::open(
        Some(output_selector(&cmd.tx)),
        cmd.tx.out_rate,
        cmd.tx.out_channels,
    )?;
    let mut ptt = cmd.tx.ptt()?;
    warn_if_default_output(&cmd.tx, &playback);
    eprintln!(
        "transmit device: {} ({} Hz, {}ch, PTT: {})",
        playback.device_name,
        playback.sample_rate,
        playback.channels,
        ptt.describe()
    );
    let samples = cmd
        .tx
        .build_audio(&frame, playback.sample_rate as f64, &cmd.tx.timing());

    let need_capture =
        !cmd.tx.no_csma || cmd.input.record_dir.is_some() || cmd.input.speaker_device.is_some();
    let mut handles = Vec::new();
    let mut stamp = None;
    let mut dcd = None;
    let mut reports = Vec::new();
    if need_capture {
        let inputs = open_inputs(&cmd.input)?;
        stamp = Some(inputs.stamp.clone());
        let state = Arc::new(DcdState::new(cmd.input.dcd_config()));
        dcd = Some(state.clone());
        handles.push(spawn_consumer(
            "disc",
            inputs.disc,
            inputs.disc_recorder,
            Some(state),
            None,
            cmd.input.channel,
            stop.clone(),
            None,
            false,
        ));
        if let Some(speaker) = inputs.speaker {
            handles.push(spawn_consumer(
                "speaker",
                speaker,
                inputs.speaker_recorder,
                None,
                None,
                None,
                stop.clone(),
                None,
                false,
            ));
        }
    }

    let mut csma = Csma::new(cmd.tx.csma_config());
    let timeout = Duration::from_secs_f64(cmd.tx.csma_timeout.max(0.0));
    let began = Instant::now();
    let start_utc = utc_clock();
    let outcome = transmit(
        &samples,
        &playback,
        &mut ptt,
        &mut csma,
        dcd.as_deref(),
        cmd.tx.no_csma,
        timeout,
        &stop,
    )?;
    stop.store(true, Ordering::SeqCst);
    for h in handles {
        reports.push(join_report(h)?);
    }
    if let (Some(dir), Some(stamp)) = (&cmd.input.record_dir, stamp) {
        let doc = SessionDoc {
            stamp: stamp.clone(),
            started_utc: start_utc,
            stopped_utc: utc_clock(),
            duration_s: began.elapsed().as_secs_f64(),
            inputs: reports.iter().map(report_to_session).collect(),
        };
        write_session(dir, &doc)?;
    }
    print_summaries(&reports, false);

    let ax25 = Ax25Frame::parse(&frame).context("parsing the frame that was sent")?;
    match outcome {
        TxOutcome::Sent => eprintln!(
            "sent after {:.1}s: {}",
            began.elapsed().as_secs_f64(),
            ax25.to_monitor_string()
        ),
        TxOutcome::TimedOut => eprintln!("channel stayed busy; frame not sent"),
        TxOutcome::Cancelled => eprintln!("transmission cancelled"),
    }
    if outcome != TxOutcome::Sent {
        std::process::exit(2);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// serve
// ---------------------------------------------------------------------------

fn run_serve(cmd: ServeCmd) -> Result<()> {
    cmd.decode.validate_filters()?;
    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    apply_pulse_sink(&cmd.tx)?;
    let playback = Playback::open(
        Some(output_selector(&cmd.tx)),
        cmd.tx.out_rate,
        cmd.tx.out_channels,
    )?;
    let mut ptt = cmd.tx.ptt()?;
    warn_if_default_output(&cmd.tx, &playback);
    eprintln!(
        "transmit device: {} ({} Hz, {}ch, PTT: {})",
        playback.device_name,
        playback.sample_rate,
        playback.channels,
        ptt.describe()
    );

    let OpenInputs {
        disc,
        speaker,
        disc_recorder,
        speaker_recorder,
        stamp,
    } = open_inputs(&cmd.input)?;
    let dcd = Arc::new(DcdState::new(cmd.input.dcd_config()));
    let (frame_tx, frame_rx) = mpsc::channel::<LiveFrame>();
    let mut decoder = LiveDecoder::with_baud(
        disc.sample_rate as f64,
        cmd.decode.fix,
        cmd.decode.aplus,
        cmd.tx.baud,
    );
    decoder.set_allow_bad_checksums(cmd.decode.allow_bad_checksums);
    if !cmd.decode.quiet {
        eprintln!(
            "streaming decoder: {} hypotheses at {} Hz",
            decoder.hypotheses().count(),
            disc.sample_rate
        );
    }
    let mut handles = Vec::new();
    handles.push(spawn_consumer(
        "disc",
        disc,
        disc_recorder,
        Some(dcd.clone()),
        Some(decoder),
        cmd.input.channel,
        stop.clone(),
        Some(frame_tx),
        cmd.decode.quiet,
    ));
    if let Some(speaker) = speaker {
        handles.push(spawn_consumer(
            "speaker",
            speaker,
            speaker_recorder,
            None,
            None,
            None,
            stop.clone(),
            None,
            cmd.decode.quiet,
        ));
    }

    // stdin lines become the information field of new UI frames.
    let (line_tx, line_rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if line_tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let mut csma = Csma::new(cmd.tx.csma_config());
    let mut printer = FramePrinter::with_filters(
        cmd.decode.format,
        cmd.decode.aprs,
        cmd.decode.from.clone(),
        cmd.decode.to.clone(),
        cmd.decode.via.clone(),
    );
    let mut stdout = BufWriter::new(std::io::stdout().lock());
    let started = Instant::now();
    let start_utc = utc_clock();
    let mut stdin_open = true;
    let mut sent = 0usize;

    while !is_done(&stop, started, cmd.input.duration) {
        match frame_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(frame) => {
                if !cmd.decode.quiet {
                    printer.print(&mut stdout, &frame)?;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        loop {
            match line_rx.try_recv() {
                Ok(line) => {
                    let info = line.trim_end_matches(['\r', '\n']);
                    if info.is_empty() || info.starts_with('#') {
                        continue;
                    }
                    let frame = serve_line_frame(
                        info,
                        &cmd.message.source,
                        &cmd.message.dest,
                        &cmd.message.path,
                    )?;
                    let samples =
                        cmd.tx
                            .build_audio(&frame, playback.sample_rate as f64, &cmd.tx.timing());
                    let ax25 = Ax25Frame::parse(&frame)?;
                    eprintln!("TX {} …", ax25.to_monitor_string());
                    let outcome = transmit(
                        &samples,
                        &playback,
                        &mut ptt,
                        &mut csma,
                        Some(dcd.as_ref()),
                        cmd.tx.no_csma,
                        Duration::from_secs_f64(cmd.tx.csma_timeout.max(0.0)),
                        &stop,
                    )?;
                    match outcome {
                        TxOutcome::Sent => {
                            sent += 1;
                            eprintln!("TX done ({})", ax25.to_monitor_string());
                        }
                        TxOutcome::TimedOut => eprintln!("TX skipped: channel busy"),
                        TxOutcome::Cancelled => {
                            eprintln!("TX cancelled");
                            stop.store(true, Ordering::SeqCst);
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    stdin_open = false;
                    break;
                }
            }
        }
        if !stdin_open && cmd.exit_on_eof {
            stop.store(true, Ordering::SeqCst);
        }
    }
    stop.store(true, Ordering::SeqCst);
    stdout.flush()?;

    let mut reports = Vec::new();
    for h in handles {
        reports.push(join_report(h)?);
    }
    if let Some(dir) = &cmd.input.record_dir {
        let doc = SessionDoc {
            stamp,
            started_utc: start_utc,
            stopped_utc: utc_clock(),
            duration_s: started.elapsed().as_secs_f64(),
            inputs: reports.iter().map(report_to_session).collect(),
        };
        write_session(dir, &doc)?;
    }
    print_summaries(&reports, cmd.decode.quiet);
    if !cmd.decode.quiet {
        eprintln!("{sent} frame(s) transmitted");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// KISS and AGWPE TCP servers
// ---------------------------------------------------------------------------

/// Join the capture threads, write the session document and print summaries.
fn finish_tnc_session(
    input: &InputArgs,
    stamp: String,
    handles: Vec<std::thread::JoinHandle<Result<ConsumerReport>>>,
    started: Instant,
    start_utc: String,
    quiet: bool,
) -> Result<()> {
    let mut reports = Vec::new();
    for h in handles {
        reports.push(join_report(h)?);
    }
    if let Some(dir) = &input.record_dir {
        let doc = SessionDoc {
            stamp,
            started_utc: start_utc,
            stopped_utc: utc_clock(),
            duration_s: started.elapsed().as_secs_f64(),
            inputs: reports.iter().map(report_to_session).collect(),
        };
        write_session(dir, &doc)?;
    }
    print_summaries(&reports, quiet);
    Ok(())
}

fn kiss_timing(cfg: &KissConfig) -> TxTiming {
    TxTiming {
        tx_delay: cfg.tx_delay,
        tx_tail: cfg.tx_tail,
    }
}

/// Remember a transmitted frame so that a receiver copy of our own signal is
/// not echoed back to KISS clients (which can cause host-side loops).
fn remember_tx(recent: &mut VecDeque<(Vec<u8>, Instant)>, frame: &[u8]) {
    let now = Instant::now();
    while let Some((_, at)) = recent.front() {
        if now.duration_since(*at) > Duration::from_secs(10) {
            recent.pop_front();
        } else {
            break;
        }
    }
    recent.push_back((frame.to_vec(), now));
}

fn is_recent_tx(recent: &VecDeque<(Vec<u8>, Instant)>, frame: &[u8]) -> bool {
    let now = Instant::now();
    recent
        .iter()
        .any(|(f, at)| f.as_slice() == frame && now.duration_since(*at) <= Duration::from_secs(10))
}

fn run_kiss(cmd: KissCmd) -> Result<()> {
    cmd.decode.validate_filters()?;
    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    apply_pulse_sink(&cmd.tx)?;
    let playback = Playback::open(
        Some(output_selector(&cmd.tx)),
        cmd.tx.out_rate,
        cmd.tx.out_channels,
    )?;
    let mut ptt = cmd.tx.ptt()?;
    warn_if_default_output(&cmd.tx, &playback);
    eprintln!(
        "transmit device: {} ({} Hz, {}ch, PTT: {})",
        playback.device_name,
        playback.sample_rate,
        playback.channels,
        ptt.describe()
    );

    let OpenInputs {
        disc,
        speaker,
        disc_recorder,
        speaker_recorder,
        stamp,
    } = open_inputs(&cmd.input)?;
    let dcd = Arc::new(DcdState::new(cmd.input.dcd_config()));
    let (frame_tx, frame_rx) = mpsc::channel::<LiveFrame>();
    let mut decoder = LiveDecoder::with_baud(
        disc.sample_rate as f64,
        cmd.decode.fix,
        cmd.decode.aplus,
        cmd.tx.baud,
    );
    decoder.set_allow_bad_checksums(cmd.decode.allow_bad_checksums);
    if !cmd.decode.quiet {
        eprintln!(
            "streaming decoder: {} hypotheses at {} Hz",
            decoder.hypotheses().count(),
            disc.sample_rate
        );
    }
    let mut handles = vec![spawn_consumer(
        "disc",
        disc,
        disc_recorder,
        Some(dcd.clone()),
        Some(decoder),
        cmd.input.channel,
        stop.clone(),
        Some(frame_tx),
        cmd.decode.quiet,
    )];
    if let Some(speaker) = speaker {
        handles.push(spawn_consumer(
            "speaker",
            speaker,
            speaker_recorder,
            None,
            None,
            None,
            stop.clone(),
            None,
            cmd.decode.quiet,
        ));
    }

    let mut server = KissServer::bind(cmd.listen.as_str())
        .with_context(|| format!("binding KISS TCP listener on {}", cmd.listen))?;
    if !cmd.decode.quiet {
        eprintln!("KISS TCP listening on {}", server.local_addr());
    }

    // KISS defaults come from the command line; the host may override
    // TXDELAY, PERSIST, SLOTTIME and TXTAIL at run time.
    let mut kiss = KissConfig {
        tx_delay: Duration::from_millis(cmd.tx.tx_delay_ms),
        persist: cmd.tx.persist,
        slot_time: Duration::from_millis(cmd.tx.slot_ms.max(1)),
        tx_tail: Duration::from_millis(cmd.tx.tx_tail_ms),
        full_duplex: false,
    };
    let mut csma = Csma::new(kiss.csma_config(seed_from_clock()));
    let timeout = Duration::from_secs_f64(cmd.tx.csma_timeout.max(0.0));

    let mut printer = FramePrinter::with_filters(
        cmd.decode.format,
        cmd.decode.aprs,
        cmd.decode.from.clone(),
        cmd.decode.to.clone(),
        cmd.decode.via.clone(),
    );
    let mut stdout = BufWriter::new(std::io::stdout().lock());
    let mut recent_tx: VecDeque<(Vec<u8>, Instant)> = VecDeque::new();
    let started = Instant::now();
    let start_utc = utc_clock();

    while !is_done(&stop, started, cmd.input.duration) {
        match frame_rx.recv_timeout(Duration::from_millis(30)) {
            Ok(frame) => {
                if is_recent_tx(&recent_tx, &frame.data) {
                    // Our own transmission heard on the receiver.
                    if !cmd.decode.quiet {
                        eprintln!("(own transmission echoed; not sent to KISS clients)");
                    }
                } else {
                    if !cmd.decode.quiet {
                        printer.print(&mut stdout, &frame)?;
                        stdout.flush()?;
                    }
                    // KISS data frames carry the AX.25 frame without FCS.
                    server.broadcast(&KissFrame::data(0, &frame.data));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        for event in server.poll() {
            match event {
                KissServerEvent::Connected(id) => {
                    if !cmd.decode.quiet {
                        eprintln!("KISS client {id} connected");
                    }
                }
                KissServerEvent::Disconnected(id) => {
                    if !cmd.decode.quiet {
                        eprintln!("KISS client {id} disconnected");
                    }
                }
                KissServerEvent::Frame { client, frame } => {
                    if !frame.is_data() {
                        // TXDELAY/PERSIST/SLOTTIME/TXTAIL etc.
                        if kiss.apply(&frame) {
                            csma = Csma::new(kiss.csma_config(seed_from_clock()));
                        }
                        continue;
                    }
                    if frame.port != 0 {
                        eprintln!(
                            "KISS client {client}: ignoring frame for port {}",
                            frame.port
                        );
                        continue;
                    }
                    if parse_address_field(&frame.data).is_err() {
                        eprintln!("KISS client {client}: malformed AX.25 frame dropped");
                        continue;
                    }
                    let samples = cmd.tx.build_audio(
                        &frame.data,
                        playback.sample_rate as f64,
                        &kiss_timing(&kiss),
                    );
                    let mon = Ax25Frame::parse(&frame.data)
                        .map(|f| f.to_monitor_string())
                        .unwrap_or_else(|_| hex(&frame.data));
                    if !cmd.decode.quiet {
                        eprintln!("TX {mon} …");
                    }
                    remember_tx(&mut recent_tx, &frame.data);
                    match transmit(
                        &samples,
                        &playback,
                        &mut ptt,
                        &mut csma,
                        Some(dcd.as_ref()),
                        cmd.tx.no_csma,
                        timeout,
                        &stop,
                    )? {
                        TxOutcome::Sent => {
                            if !cmd.decode.quiet {
                                eprintln!("TX done");
                            }
                        }
                        TxOutcome::TimedOut => eprintln!("TX skipped: channel busy"),
                        TxOutcome::Cancelled => stop.store(true, Ordering::SeqCst),
                    }
                }
            }
        }
    }

    stop.store(true, Ordering::SeqCst);
    stdout.flush()?;
    finish_tnc_session(
        &cmd.input,
        stamp,
        handles,
        started,
        start_utc,
        cmd.decode.quiet,
    )
}

fn run_agw(cmd: AgwCmd) -> Result<()> {
    cmd.decode.validate_filters()?;
    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    apply_pulse_sink(&cmd.tx)?;
    let playback = Playback::open(
        Some(output_selector(&cmd.tx)),
        cmd.tx.out_rate,
        cmd.tx.out_channels,
    )?;
    let mut ptt = cmd.tx.ptt()?;
    warn_if_default_output(&cmd.tx, &playback);
    eprintln!(
        "transmit device: {} ({} Hz, {}ch, PTT: {})",
        playback.device_name,
        playback.sample_rate,
        playback.channels,
        ptt.describe()
    );

    let OpenInputs {
        disc,
        speaker,
        disc_recorder,
        speaker_recorder,
        stamp,
    } = open_inputs(&cmd.input)?;
    let dcd = Arc::new(DcdState::new(cmd.input.dcd_config()));
    let (frame_tx, frame_rx) = mpsc::channel::<LiveFrame>();
    let mut decoder = LiveDecoder::with_baud(
        disc.sample_rate as f64,
        cmd.decode.fix,
        cmd.decode.aplus,
        cmd.tx.baud,
    );
    decoder.set_allow_bad_checksums(cmd.decode.allow_bad_checksums);
    if !cmd.decode.quiet {
        eprintln!(
            "streaming decoder: {} hypotheses at {} Hz",
            decoder.hypotheses().count(),
            disc.sample_rate
        );
    }
    let mut handles = vec![spawn_consumer(
        "disc",
        disc,
        disc_recorder,
        Some(dcd.clone()),
        Some(decoder),
        cmd.input.channel,
        stop.clone(),
        Some(frame_tx),
        cmd.decode.quiet,
    )];
    if let Some(speaker) = speaker {
        handles.push(spawn_consumer(
            "speaker",
            speaker,
            speaker_recorder,
            None,
            None,
            None,
            stop.clone(),
            None,
            cmd.decode.quiet,
        ));
    }

    let mut station = StationConfig::default();
    station.port = 0;
    station.link.modulo = if cmd.v20 { 8 } else { 128 };
    station.link.window = cmd.maxframe.clamp(1, if cmd.v20 { 7 } else { 127 });
    station.link.paclen = cmd.paclen.clamp(1, 2048);
    station.link.n2 = cmd.retry.clamp(1, 100);
    station.link.t1 = Duration::from_secs_f64(cmd.frack.max(0.1));
    station.link.t2 = Duration::from_secs_f64(cmd.resp_time.max(0.01));
    station.link.t3 = Duration::from_secs_f64(cmd.check_time.max(1.0));
    station.link.negotiate_xid = cmd.xid;
    station.link.multi_srej = cmd.multi_srej;

    let window = station.link.window;
    let paclen = station.link.paclen;
    let mut service = AgwService::new(AgwServiceConfig {
        station,
        tx_delay: Duration::from_millis(cmd.tx.tx_delay_ms),
        tx_tail: Duration::from_millis(cmd.tx.tx_tail_ms),
        persist: cmd.tx.persist,
        slot_time: Duration::from_millis(cmd.tx.slot_ms.max(1)),
    });
    let mut server = AgwServer::bind(cmd.listen.as_str())
        .with_context(|| format!("binding AGWPE TCP listener on {}", cmd.listen))?;
    if !cmd.decode.quiet {
        eprintln!(
            "AGWPE TCP listening on {} (v2.{}, window {}, paclen {})",
            server.local_addr(),
            if cmd.v20 { 0 } else { 2 },
            window,
            paclen
        );
    }

    let mut csma = Csma::new(cmd.tx.csma_config());
    let timeout = Duration::from_secs_f64(cmd.tx.csma_timeout.max(0.0));
    let mut printer = FramePrinter::with_filters(
        cmd.decode.format,
        cmd.decode.aprs,
        cmd.decode.from.clone(),
        cmd.decode.to.clone(),
        cmd.decode.via.clone(),
    );
    let mut stdout = BufWriter::new(std::io::stdout().lock());
    let started = Instant::now();
    let start_utc = utc_clock();

    while !is_done(&stop, started, cmd.input.duration) {
        let now = started.elapsed();

        match frame_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(frame) => {
                if !cmd.decode.quiet {
                    printer.print(&mut stdout, &frame)?;
                    stdout.flush()?;
                }
                service.receive_ax25(&frame.data, now);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        for event in server.poll() {
            match event {
                AgwServerEvent::Connected(id) => {
                    if !cmd.decode.quiet {
                        eprintln!("AGW client {id} connected");
                    }
                }
                AgwServerEvent::Disconnected(id) => {
                    if !cmd.decode.quiet {
                        eprintln!("AGW client {id} disconnected");
                    }
                    service.client_gone(id, now);
                }
                AgwServerEvent::Message { client, message } => {
                    service.handle(client, &message, now);
                }
            }
        }

        // A busy receiver means somebody else is transmitting; do not let T1
        // expire spuriously during a long shared-channel occupancy.
        service.set_channel_busy(dcd.busy(), now);

        // Link timers, AGW replies and queued transmissions.
        service.poll(now);
        for (client, message) in service.take_outbound() {
            if !server.send(client, &message) && !cmd.decode.quiet {
                eprintln!("AGW client {client} is gone; reply dropped");
            }
        }
        if !cmd.decode.quiet {
            for line in service.take_log() {
                eprintln!("agw: {line}");
            }
        } else {
            service.take_log();
        }
        for frame in service.take_tx() {
            let samples = cmd
                .tx
                .build_audio(&frame, playback.sample_rate as f64, &cmd.tx.timing());
            let mon = Ax25Frame::parse(&frame)
                .map(|f| f.to_monitor_string())
                .unwrap_or_else(|_| hex(&frame));
            if !cmd.decode.quiet {
                eprintln!("TX {mon} …");
            }
            match transmit(
                &samples,
                &playback,
                &mut ptt,
                &mut csma,
                Some(dcd.as_ref()),
                cmd.tx.no_csma,
                timeout,
                &stop,
            )? {
                TxOutcome::Sent => {
                    if !cmd.decode.quiet {
                        eprintln!("TX done");
                    }
                }
                TxOutcome::TimedOut => eprintln!("TX skipped: channel busy"),
                TxOutcome::Cancelled => stop.store(true, Ordering::SeqCst),
            }
        }
    }

    stop.store(true, Ordering::SeqCst);
    stdout.flush()?;
    finish_tnc_session(
        &cmd.input,
        stamp,
        handles,
        started,
        start_utc,
        cmd.decode.quiet,
    )
}

// ---------------------------------------------------------------------------
// Combined KISS + AGWPE daemon
// ---------------------------------------------------------------------------

impl From<DaemonFormat> for Format {
    fn from(value: DaemonFormat) -> Self {
        match value {
            DaemonFormat::Text => Format::Text,
            DaemonFormat::Json => Format::Json,
        }
    }
}

impl From<Format> for DaemonFormat {
    fn from(value: Format) -> Self {
        match value {
            Format::Text => DaemonFormat::Text,
            Format::Json => DaemonFormat::Json,
        }
    }
}

impl From<PttLineConfig> for PttLineArg {
    fn from(value: PttLineConfig) -> Self {
        match value {
            PttLineConfig::Rts => PttLineArg::Rts,
            PttLineConfig::Dtr => PttLineArg::Dtr,
        }
    }
}

impl From<PttLineArg> for PttLineConfig {
    fn from(value: PttLineArg) -> Self {
        match value {
            PttLineArg::Rts => PttLineConfig::Rts,
            PttLineArg::Dtr => PttLineConfig::Dtr,
        }
    }
}

impl InputArgs {
    fn to_config(&self) -> AudioConfig {
        AudioConfig {
            input_device: self.device.clone(),
            rate: self.rate,
            channels: self.channels,
            channel: self.channel,
            speaker_device: self.speaker_device.clone(),
            record_dir: self.record_dir.clone(),
            dcd_threshold_db: self.dcd_threshold_db,
            dcd_hang_ms: self.dcd_hang_ms,
            duration: self.duration,
        }
    }
}

impl DecodeArgs {
    fn validate_filters(&self) -> Result<()> {
        for (name, value) in [
            ("from", self.from.as_deref()),
            ("to", self.to.as_deref()),
            ("via", self.via.as_deref()),
        ] {
            if let Some(value) = value {
                let trimmed = value.trim();
                if trimmed.is_empty() {
                    bail!("--{name} requires a callsign");
                }
                Callsign::parse(trimmed)
                    .with_context(|| format!("--{name} {value:?} is not a valid callsign"))?;
            }
        }
        Ok(())
    }

    fn to_config(&self) -> DecodeConfig {
        DecodeConfig {
            fix: self.fix,
            aplus: self.aplus,
            allow_bad_checksums: self.allow_bad_checksums,
            aprs: self.aprs,
            from: self.from.clone(),
            to: self.to.clone(),
            via: self.via.clone(),
            format: self.format.into(),
            quiet: self.quiet,
        }
    }
}

impl TxArgs {
    fn to_config(&self) -> TransmitConfig {
        TransmitConfig {
            output_device: self.output_device.clone(),
            sink: self.sink.clone(),
            out_rate: self.out_rate,
            out_channels: self.out_channels,
            ptt_port: self.ptt_port.clone(),
            ptt_hidraw: self.ptt_hidraw.clone(),
            ptt_gpio: self.ptt_gpio,
            ptt_line: self.ptt_line.into(),
            ptt_invert: self.ptt_invert,
            ptt_on_command: self.ptt_on_command.clone(),
            ptt_off_command: self.ptt_off_command.clone(),
            tx_delay_ms: self.tx_delay_ms,
            tx_tail_ms: self.tx_tail_ms,
            slot_ms: self.slot_ms,
            persist: self.persist,
            no_csma: self.no_csma,
            csma_timeout: self.csma_timeout,
            baud: self.baud,
            mark: self.mark,
            space: self.space,
            amplitude: self.amplitude,
        }
    }
}

impl From<&AudioConfig> for InputArgs {
    fn from(cfg: &AudioConfig) -> Self {
        Self {
            device: cfg.input_device.clone(),
            rate: cfg.rate,
            channels: cfg.channels,
            channel: cfg.channel,
            speaker_device: cfg.speaker_device.clone(),
            record_dir: cfg.record_dir.clone(),
            dcd_threshold_db: cfg.dcd_threshold_db,
            dcd_hang_ms: cfg.dcd_hang_ms,
            duration: cfg.duration,
        }
    }
}

impl From<&DecodeConfig> for DecodeArgs {
    fn from(cfg: &DecodeConfig) -> Self {
        Self {
            fix: cfg.fix,
            aplus: cfg.aplus,
            allow_bad_checksums: cfg.allow_bad_checksums,
            aprs: cfg.aprs,
            from: cfg.from.clone(),
            to: cfg.to.clone(),
            via: cfg.via.clone(),
            format: cfg.format.into(),
            quiet: cfg.quiet,
        }
    }
}

impl From<&TransmitConfig> for TxArgs {
    fn from(cfg: &TransmitConfig) -> Self {
        Self {
            output_device: cfg.output_device.clone(),
            sink: cfg.sink.clone(),
            out_rate: cfg.out_rate,
            out_channels: cfg.out_channels,
            ptt_port: cfg.ptt_port.clone(),
            ptt_hidraw: cfg.ptt_hidraw.clone(),
            ptt_gpio: cfg.ptt_gpio,
            ptt_line: cfg.ptt_line.into(),
            ptt_invert: cfg.ptt_invert,
            ptt_on_command: cfg.ptt_on_command.clone(),
            ptt_off_command: cfg.ptt_off_command.clone(),
            tx_delay_ms: cfg.tx_delay_ms,
            tx_tail_ms: cfg.tx_tail_ms,
            slot_ms: cfg.slot_ms,
            persist: cfg.persist,
            no_csma: cfg.no_csma,
            csma_timeout: cfg.csma_timeout,
            baud: cfg.baud,
            mark: cfg.mark,
            space: cfg.space,
            amplitude: cfg.amplitude,
        }
    }
}

struct DaemonTx {
    frame: Vec<u8>,
    timing: TxTiming,
}

fn run_daemon(cmd: DaemonCmd) -> Result<()> {
    if cmd.example {
        print!("{EXAMPLE_CONFIG}");
        return Ok(());
    }
    let path = cmd
        .config
        .context("--config is required unless --example is used")?;
    let cfg = DaemonConfig::from_path(&path)?;
    if cmd.check {
        println!("configuration OK: {}", path.display());
        println!(
            "  KISS    {} ({})",
            cfg.kiss.listen,
            if cfg.kiss.enabled {
                "enabled"
            } else {
                "disabled"
            }
        );
        println!(
            "  AGWPE   {} ({})",
            cfg.agw.listen,
            if cfg.agw.enabled {
                "enabled"
            } else {
                "disabled"
            }
        );
        if cfg.netrom.enabled {
            println!(
                "  NET/ROM {} ({}, {} neighbour(s), {} route(s))",
                cfg.netrom.node_call.as_deref().unwrap_or("-"),
                "enabled",
                cfg.netrom.neighbours.len(),
                cfg.netrom.routes.len()
            );
        } else {
            println!("  NET/ROM disabled");
        }
        if cfg.digipeater.enabled {
            println!(
                "  DIGI    {} (enabled, {} alias(es), {} wide prefix(es), dedupe {:.0}s)",
                cfg.digipeater.callsign.as_deref().unwrap_or("-"),
                cfg.digipeater.aliases.len(),
                cfg.digipeater.wide_prefixes.len(),
                cfg.digipeater.dedupe_s
            );
        } else {
            println!("  DIGI    disabled");
        }
        let mut any_beacon = false;
        for beacon in std::iter::once(&cfg.beacon).chain(cfg.beacons.iter()) {
            if !beacon.enabled {
                continue;
            }
            any_beacon = true;
            println!(
                "  BEACON  {} -> {} (enabled, every {:.0}s, {:.4},{:.4})",
                beacon.source.as_deref().unwrap_or("-"),
                beacon.destination,
                beacon.every_s,
                beacon.latitude,
                beacon.longitude
            );
        }
        if !any_beacon {
            println!("  BEACON  disabled");
        }
        if cfg.aprs_is.enabled {
            println!(
                "  APRS-IS {} via {} (enabled, passcode {}, filter {:?}, gate messages {})",
                cfg.aprs_is.callsign.as_deref().unwrap_or("-"),
                cfg.aprs_is.server,
                cfg.aprs_is.passcode,
                cfg.aprs_is.filter,
                cfg.aprs_is.gate_messages
            );
        } else {
            println!("  APRS-IS disabled");
        }
        if cfg.multimode.enabled {
            println!(
                "  MULTIMODE {} ({}, {} phase(s), window {:.1}s/hop {:.1}s)",
                multimode_mode_name(cfg.multimode.mode),
                "enabled",
                cfg.multimode.phases,
                cfg.multimode.window_s,
                cfg.multimode.hop_s
            );
        } else {
            println!("  MULTIMODE disabled");
        }
        return Ok(());
    }
    run_daemon_config(cfg)
}

fn run_digipeat(cmd: DigipeatCmd) -> Result<()> {
    let digipeater = DigipeaterDaemonConfig {
        enabled: true,
        callsign: Some(cmd.callsign.clone()),
        aliases: cmd.aliases.clone(),
        wide_prefixes: cmd.wide_prefixes.clone(),
        dedupe_s: cmd.dedupe_s,
        preempt: cmd.preempt,
    };
    let runtime = digipeater
        .to_digipeater()
        .map_err(anyhow::Error::msg)
        .context("digipeater settings")?;
    if cmd.check {
        println!(
            "digipeater OK: {} ({} alias(es), {} wide prefix(es), dedupe {:.0}s, preempt {})",
            runtime.config().call.display(),
            runtime.config().aliases.len(),
            runtime.config().wide_prefixes.len(),
            runtime.config().dedupe.as_secs_f64(),
            runtime.config().preempt
        );
        return Ok(());
    }
    let mut cfg = DaemonConfig::default();
    cfg.audio = cmd.input.to_config();
    cfg.decode = cmd.decode.to_config();
    cfg.transmit = cmd.tx.to_config();
    cfg.kiss.enabled = false;
    cfg.agw.enabled = false;
    cfg.digipeater = digipeater;
    cfg.validate()?;
    run_daemon_config(cfg)
}

fn daemon_needs_transmit(cfg: &DaemonConfig) -> bool {
    cfg.kiss.enabled
        || cfg.agw.enabled
        || cfg.netrom.enabled
        || cfg.digipeater.enabled
        || cfg.beacon.enabled
        || cfg.beacons.iter().any(|beacon| beacon.enabled)
        || (cfg.aprs_is.enabled && cfg.aprs_is.gate_messages)
}

fn run_daemon_config(cfg: DaemonConfig) -> Result<()> {
    let started = Instant::now();
    let start_utc = utc_clock();
    let input = InputArgs::from(&cfg.audio);
    let decode = DecodeArgs::from(&cfg.decode);
    let tx = TxArgs::from(&cfg.transmit);

    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    let (playback, mut ptt) = if daemon_needs_transmit(&cfg) {
        apply_pulse_sink(&tx)?;
        let playback = Playback::open(Some(output_selector(&tx)), tx.out_rate, tx.out_channels)?;
        let ptt = tx.ptt()?;
        warn_if_default_output(&tx, &playback);
        eprintln!(
            "transmit device: {} ({} Hz, {}ch, PTT: {})",
            playback.device_name,
            playback.sample_rate,
            playback.channels,
            ptt.describe()
        );
        (Some(playback), Some(ptt))
    } else {
        (None, None)
    };

    let OpenInputs {
        disc,
        speaker,
        disc_recorder,
        speaker_recorder,
        stamp,
    } = open_inputs(&input)?;
    let (mm_rx, mm_feed) = if cfg.multimode.enabled {
        let (tx, rx) = mpsc::channel();
        let feed = MultimodeFeed {
            decoder: MmStreamDecoder::new(
                disc.sample_rate as f64,
                multimode_stream_config(&cfg.multimode),
            ),
            events: tx,
        };
        (Some(rx), Some(feed))
    } else {
        (None, None)
    };
    if cfg.multimode.enabled && !decode.quiet && !cfg.multimode.quiet {
        eprintln!(
            "multimode: {} decoding at {} Hz (window {:.1}s, hop {:.1}s)",
            multimode_mode_name(cfg.multimode.mode),
            disc.sample_rate,
            cfg.multimode.window_s,
            cfg.multimode.hop_s
        );
    }
    let dcd = Arc::new(DcdState::new(input.dcd_config()));
    // AX.25 decoding is only needed for the TNC interfaces.  A multimode-only
    // daemon skips it; the keepalive keeps the frame channel open for the
    // receive loop.
    let need_ax25 = cfg.kiss.enabled
        || cfg.agw.enabled
        || cfg.netrom.enabled
        || cfg.digipeater.enabled
        || cfg.aprs_is.enabled;
    let (frame_tx, frame_rx) = mpsc::channel::<LiveFrame>();
    let _frame_keepalive = frame_tx.clone();
    let decoder = if need_ax25 {
        let mut decoder =
            LiveDecoder::with_baud(disc.sample_rate as f64, decode.fix, decode.aplus, tx.baud);
        decoder.set_allow_bad_checksums(decode.allow_bad_checksums);
        if !decode.quiet {
            eprintln!(
                "streaming decoder: {} hypotheses at {} Hz",
                decoder.hypotheses().count(),
                disc.sample_rate
            );
        }
        Some(decoder)
    } else {
        None
    };
    let mut handles = vec![spawn_consumer_impl(
        "disc",
        disc,
        disc_recorder,
        Some(dcd.clone()),
        decoder,
        input.channel,
        stop.clone(),
        Some(frame_tx),
        decode.quiet,
        mm_feed,
    )];
    if let Some(speaker) = speaker {
        handles.push(spawn_consumer(
            "speaker",
            speaker,
            speaker_recorder,
            None,
            None,
            None,
            stop.clone(),
            None,
            decode.quiet,
        ));
    }

    let mut station = StationConfig::default();
    station.port = 0;
    station.link.modulo = if cfg.agw.v20 { 8 } else { 128 };
    station.link.window = cfg.agw.maxframe.clamp(1, if cfg.agw.v20 { 7 } else { 127 });
    station.link.paclen = cfg.agw.paclen.clamp(1, 2048);
    station.link.n2 = cfg.agw.retry.clamp(1, 100);
    station.link.t1 = Duration::from_secs_f64(cfg.agw.frack.max(0.1));
    station.link.t2 = Duration::from_secs_f64(cfg.agw.resp_time.max(0.01));
    station.link.t3 = Duration::from_secs_f64(cfg.agw.check_time.max(1.0));
    station.link.negotiate_xid = cfg.agw.xid;
    station.link.multi_srej = cfg.agw.multi_srej;
    let mut service = AgwService::new(AgwServiceConfig {
        station,
        tx_delay: Duration::from_millis(cfg.transmit.tx_delay_ms),
        tx_tail: Duration::from_millis(cfg.transmit.tx_tail_ms),
        persist: cfg.transmit.persist,
        slot_time: Duration::from_millis(cfg.transmit.slot_ms.max(1)),
    });

    let mut netrom = if cfg.netrom.enabled {
        let call = Callsign::parse(
            cfg.netrom
                .node_call
                .as_deref()
                .context("[netrom].node_call is required when enabled")?,
        )?;
        let mut node_cfg = NetRomNodeConfig::new(call.clone());
        node_cfg.alias = cfg.netrom.alias.clone();
        node_cfg.ttl = cfg.netrom.ttl;
        node_cfg.broadcast_interval = if cfg.netrom.nodes_interval_min > 0.0 {
            Duration::from_secs_f64(cfg.netrom.nodes_interval_min * 60.0)
        } else {
            Duration::ZERO
        };
        node_cfg.accept_incoming = cfg.netrom.accept;
        node_cfg.circuit = CircuitConfig {
            window: cfg.netrom.window,
            n2: cfg.netrom.retry,
            t1: Duration::from_secs_f64(cfg.netrom.t1),
            t2: Duration::from_secs_f64(cfg.netrom.t2),
            t4: Duration::from_secs_f64(cfg.netrom.t4),
            ttl: cfg.netrom.ttl,
            paclen: cfg.netrom.paclen.clamp(1, 236),
            spy: cfg.netrom.spy,
            compress: cfg.netrom.compress,
        };
        for neighbour in &cfg.netrom.neighbours {
            node_cfg.neighbours.push(parse_netrom_neighbour(neighbour)?);
        }
        for path in &cfg.netrom.digipeaters {
            node_cfg.digipeaters.extend(parse_path(path)?);
        }
        let mut node = NetRomNode::new(node_cfg);
        node.start(started.elapsed());
        for route in &cfg.netrom.routes {
            let (destination, next_hop, quality) = parse_netrom_route(route)?;
            node.routes_mut().add_static_route(
                destination,
                "",
                next_hop,
                quality,
                started.elapsed(),
            );
        }
        if !decode.quiet {
            eprintln!(
                "NET/ROM node {} ({}) with {} neighbour(s), {} static route(s)",
                call,
                if cfg.netrom.alias.is_empty() {
                    "-"
                } else {
                    cfg.netrom.alias.as_str()
                },
                cfg.netrom.neighbours.len(),
                cfg.netrom.routes.len()
            );
        }
        Some(node)
    } else {
        None
    };

    let mut digipeater = if cfg.digipeater.enabled {
        let digi = cfg
            .digipeater
            .to_digipeater()
            .map_err(anyhow::Error::msg)
            .context("building digipeater")?;
        if !decode.quiet {
            eprintln!(
                "digipeater {}: {} alias(es), {} WIDEn-N prefix(es), dedupe {:.0}s",
                digi.config().call.display(),
                digi.config().aliases.len(),
                digi.config().wide_prefixes.len(),
                digi.config().dedupe.as_secs_f64()
            );
        }
        Some(digi)
    } else {
        None
    };

    let mut beacons: Vec<(BeaconConfig, Instant)> = Vec::new();
    for entry in std::iter::once(&cfg.beacon).chain(cfg.beacons.iter()) {
        if !entry.enabled {
            continue;
        }
        let beacon = entry
            .to_beacon()
            .map_err(anyhow::Error::msg)
            .context("building beacon")?;
        if !decode.quiet {
            eprintln!(
                "beacon {} -> {} every {:.0}s ({} path entries)",
                beacon.source.display(),
                beacon.destination.display(),
                beacon.interval.as_secs_f64(),
                beacon.path.len()
            );
        }
        beacons.push((beacon, Instant::now()));
    }

    let aprs_is = if cfg.aprs_is.enabled {
        let config = cfg
            .aprs_is
            .to_config()
            .map_err(anyhow::Error::msg)
            .context("APRS-IS settings")?;
        if !decode.quiet {
            eprintln!(
                "APRS-IS upload as {} via {}",
                config.login.display(),
                config.server
            );
        }
        Some(AprsIsClient::start(config).map_err(anyhow::Error::msg)?)
    } else {
        None
    };
    let mut aprs_is_login_logged: Option<String> = None;
    let mut aprs_is_connected = false;
    let mut aprs_is_gated = 0usize;
    let mut message_gate = if cfg.aprs_is.enabled && cfg.aprs_is.gate_messages {
        Some(MessageGate::new(
            Duration::from_secs_f64(cfg.aprs_is.gate_heard_s),
            Duration::from_secs_f64(cfg.aprs_is.dedupe_s),
        ))
    } else {
        None
    };
    let gate_own_call = cfg
        .aprs_is
        .callsign
        .as_deref()
        .and_then(|call| Callsign::parse(call).ok());

    let mut kiss_server = if cfg.kiss.enabled {
        let server = KissServer::bind(cfg.kiss.listen.as_str())
            .with_context(|| format!("binding KISS TCP listener on {}", cfg.kiss.listen))?;
        if !decode.quiet {
            eprintln!("KISS TCP listening on {}", server.local_addr());
        }
        Some(server)
    } else {
        None
    };
    let mut agw_server = if cfg.agw.enabled {
        let server = AgwServer::bind(cfg.agw.listen.as_str())
            .with_context(|| format!("binding AGWPE TCP listener on {}", cfg.agw.listen))?;
        if !decode.quiet {
            eprintln!(
                "AGWPE TCP listening on {} (v2.{}, window {}, paclen {})",
                server.local_addr(),
                if cfg.agw.v20 { 0 } else { 2 },
                station_window(&cfg),
                cfg.agw.paclen
            );
        }
        Some(server)
    } else {
        None
    };

    // KISS defaults come from the file; the host may override TXDELAY,
    // PERSIST, SLOTTIME and TXTAIL at run time.
    let mut kiss = KissConfig {
        tx_delay: Duration::from_millis(cfg.transmit.tx_delay_ms),
        persist: cfg.transmit.persist,
        slot_time: Duration::from_millis(cfg.transmit.slot_ms.max(1)),
        tx_tail: Duration::from_millis(cfg.transmit.tx_tail_ms),
        full_duplex: false,
    };
    let mut csma = Csma::new(kiss.csma_config(seed_from_clock()));
    let timeout = Duration::from_secs_f64(cfg.transmit.csma_timeout.max(0.0));

    let mut printer = FramePrinter::with_filters(
        decode.format,
        decode.aprs,
        decode.from.clone(),
        decode.to.clone(),
        decode.via.clone(),
    );
    let mut mm_printer = if cfg.multimode.enabled {
        Some(MultimodePrinter::new(&cfg.multimode)?)
    } else {
        None
    };
    let mut stdout = BufWriter::new(std::io::stdout().lock());
    let mut recent_tx: VecDeque<(Vec<u8>, Instant)> = VecDeque::new();
    let mut tx_queue: VecDeque<DaemonTx> = VecDeque::new();
    while !is_done(&stop, started, input.duration) {
        let now = started.elapsed();

        if let Some(client) = &aprs_is {
            let connected = client.connected();
            if connected != aprs_is_connected {
                if !decode.quiet {
                    eprintln!(
                        "APRS-IS: {}",
                        if connected {
                            "connected"
                        } else {
                            "disconnected"
                        }
                    );
                }
                aprs_is_connected = connected;
            }
            if let Some(response) = client.login_response()
                && aprs_is_login_logged.as_deref() != Some(response.as_str())
            {
                if !decode.quiet {
                    eprintln!("APRS-IS: {response}");
                }
                aprs_is_login_logged = Some(response);
            }
        }

        if let (Some(printer), Some(rx)) = (mm_printer.as_mut(), mm_rx.as_ref()) {
            let mut wrote = false;
            while let Ok(timed) = rx.try_recv() {
                printer.print(timed)?;
                wrote = true;
            }
            if wrote {
                stdout.flush()?;
            }
        }

        match frame_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(frame) => {
                if !decode.quiet {
                    printer.print(&mut stdout, &frame)?;
                    stdout.flush()?;
                }
                if let Some(server) = &kiss_server {
                    if is_recent_tx(&recent_tx, &frame.data) {
                        if !decode.quiet {
                            eprintln!("(own transmission echoed; not sent to KISS clients)");
                        }
                    } else {
                        server.broadcast(&KissFrame::data(0, &frame.data));
                    }
                }
                if cfg.agw.enabled {
                    service.receive_ax25(&frame.data, now);
                }
                if let Some(node) = &mut netrom {
                    if frame.ax25.is_ui() && frame.ax25.pid == Some(NETROM_PID) {
                        node.receive_ax25(&frame.ax25, now);
                    }
                }
                if let Some(client) = &aprs_is {
                    if !is_recent_tx(&recent_tx, &frame.data) {
                        client.upload_frame(&frame.ax25);
                    }
                }
                if let Some(gate) = &mut message_gate
                    && !is_recent_tx(&recent_tx, &frame.data)
                {
                    gate.note_rf_frame(&frame.ax25, Instant::now());
                }
                if let Some(digi) = &mut digipeater {
                    // Ignore the receiver's echo of our own repeated frame;
                    // the duplicate window would catch it too, but the echo
                    // check avoids even recording it.
                    if !is_recent_tx(&recent_tx, &frame.data) {
                        if let Some(repeated) = digi.process(&frame.ax25, Instant::now()) {
                            let mon = Ax25Frame::parse(&repeated)
                                .map(|f| f.to_monitor_string())
                                .unwrap_or_else(|_| hex(&repeated));
                            if !decode.quiet {
                                eprintln!("DIGI {mon} …");
                            }
                            remember_tx(&mut recent_tx, &repeated);
                            tx_queue.push_front(DaemonTx {
                                frame: repeated,
                                timing: tx.timing(),
                            });
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        if let Some(server) = &mut kiss_server {
            for event in server.poll() {
                match event {
                    KissServerEvent::Connected(id) => {
                        if !decode.quiet {
                            eprintln!("KISS client {id} connected");
                        }
                    }
                    KissServerEvent::Disconnected(id) => {
                        if !decode.quiet {
                            eprintln!("KISS client {id} disconnected");
                        }
                    }
                    KissServerEvent::Frame { client, frame } => {
                        if !frame.is_data() {
                            // TXDELAY/PERSIST/SLOTTIME/TXTAIL etc.
                            if kiss.apply(&frame) {
                                csma = Csma::new(kiss.csma_config(seed_from_clock()));
                            }
                            continue;
                        }
                        if frame.port != 0 {
                            eprintln!(
                                "KISS client {client}: ignoring frame for port {}",
                                frame.port
                            );
                            continue;
                        }
                        if parse_address_field(&frame.data).is_err() {
                            eprintln!("KISS client {client}: malformed AX.25 frame dropped");
                            continue;
                        }
                        let mon = Ax25Frame::parse(&frame.data)
                            .map(|f| f.to_monitor_string())
                            .unwrap_or_else(|_| hex(&frame.data));
                        if !decode.quiet {
                            eprintln!("TX {mon} …");
                        }
                        remember_tx(&mut recent_tx, &frame.data);
                        if cfg.agw.enabled {
                            service.monitor_tx(&frame.data);
                        }
                        tx_queue.push_back(DaemonTx {
                            frame: frame.data,
                            timing: kiss_timing(&kiss),
                        });
                    }
                }
            }
        }

        if let Some(server) = &mut agw_server {
            for event in server.poll() {
                match event {
                    AgwServerEvent::Connected(id) => {
                        if !decode.quiet {
                            eprintln!("AGW client {id} connected");
                        }
                    }
                    AgwServerEvent::Disconnected(id) => {
                        if !decode.quiet {
                            eprintln!("AGW client {id} disconnected");
                        }
                        service.client_gone(id, now);
                    }
                    AgwServerEvent::Message { client, message } => {
                        service.handle(client, &message, now);
                    }
                }
            }
        }

        if cfg.agw.enabled {
            // A busy receiver means somebody else is transmitting; do not let
            // T1 expire spuriously during a long shared-channel occupancy.
            service.set_channel_busy(dcd.busy(), now);
            service.poll(now);

            let outbound = service.take_outbound();
            if let Some(server) = &agw_server {
                for (client, message) in outbound {
                    if !server.send(client, &message) && !decode.quiet {
                        eprintln!("AGW client {client} is gone; reply dropped");
                    }
                }
            }
            if !decode.quiet {
                for line in service.take_log() {
                    eprintln!("agw: {line}");
                }
            } else {
                service.take_log();
            }
            for frame in service.take_tx() {
                let mon = Ax25Frame::parse(&frame)
                    .map(|f| f.to_monitor_string())
                    .unwrap_or_else(|_| hex(&frame));
                if !decode.quiet {
                    eprintln!("TX {mon} …");
                }
                remember_tx(&mut recent_tx, &frame);
                tx_queue.push_back(DaemonTx {
                    frame,
                    timing: tx.timing(),
                });
            }
        }

        if let Some(node) = &mut netrom {
            node.poll(now);
            let events = node.take_events();
            if !decode.quiet {
                for event in events {
                    match event {
                        NetRomNodeEvent::CircuitConnected {
                            remote_node,
                            remote_user,
                            incoming,
                            ..
                        } => eprintln!(
                            "netrom: {} circuit {} <-> {}",
                            if incoming { "incoming" } else { "outgoing" },
                            remote_node,
                            remote_user
                        ),
                        NetRomNodeEvent::CircuitData {
                            remote_user, data, ..
                        } => {
                            eprintln!("netrom: {} bytes from {remote_user}", data.len());
                        }
                        NetRomNodeEvent::CircuitDisconnected { reason, .. } => {
                            eprintln!("netrom: circuit disconnected ({reason})");
                        }
                        NetRomNodeEvent::NodesHeard {
                            from,
                            mnemonic,
                            routes,
                        } => eprintln!("netrom: NODES from {from} ({mnemonic}), {routes} route(s)"),
                        NetRomNodeEvent::Forwarded {
                            destination,
                            next_hop,
                        } => eprintln!("netrom: forwarded to {destination} via {next_hop}"),
                        NetRomNodeEvent::Unreachable { destination } => {
                            eprintln!("netrom: no route to {destination}");
                        }
                        NetRomNodeEvent::Refused { from, user } => {
                            eprintln!("netrom: refused {user} from {from}");
                        }
                        NetRomNodeEvent::IpPacket { from, to, payload } => {
                            eprintln!("netrom: IP {} -> {} ({} bytes)", from, to, payload.len());
                        }
                        NetRomNodeEvent::LinkFailure { neighbour } => {
                            eprintln!("netrom: link failure to {neighbour}");
                        }
                        NetRomNodeEvent::ProtocolError(message) => {
                            eprintln!("netrom: {message}");
                        }
                    }
                }
            }
            let outgoing = node.take_tx();
            for outbound in outgoing {
                let raw = node.wrap_tx(&outbound);
                let mon = Ax25Frame::parse(&raw)
                    .map(|f| f.to_monitor_string())
                    .unwrap_or_else(|_| hex(&raw));
                if !decode.quiet {
                    eprintln!("TX {mon} …");
                }
                remember_tx(&mut recent_tx, &raw);
                tx_queue.push_back(DaemonTx {
                    frame: raw,
                    timing: tx.timing(),
                });
            }
        }

        if let (Some(client), Some(gate)) = (&aprs_is, &mut message_gate) {
            for line in client.take_incoming() {
                if let Some(raw) = gate.gate_line(&line, gate_own_call.as_ref(), Instant::now()) {
                    let mon = Ax25Frame::parse(&raw)
                        .map(|f| f.to_monitor_string())
                        .unwrap_or_else(|_| hex(&raw));
                    if !decode.quiet {
                        eprintln!("IGATE {mon} …");
                    }
                    aprs_is_gated += 1;
                    remember_tx(&mut recent_tx, &raw);
                    tx_queue.push_back(DaemonTx {
                        frame: raw,
                        timing: tx.timing(),
                    });
                }
            }
        }

        if !beacons.is_empty() {
            let now = Instant::now();
            for (beacon, deadline) in &mut beacons {
                if now < *deadline {
                    continue;
                }
                let frame = beacon.frame();
                let mon = Ax25Frame::parse(&frame)
                    .map(|f| f.to_monitor_string())
                    .unwrap_or_else(|_| hex(&frame));
                if !decode.quiet {
                    eprintln!("TX {mon} …");
                }
                if let Some(client) = &aprs_is
                    && let Ok(ax25) = Ax25Frame::parse(&frame)
                {
                    client.upload_own_frame(&ax25);
                }
                remember_tx(&mut recent_tx, &frame);
                tx_queue.push_back(DaemonTx {
                    frame,
                    timing: tx.timing(),
                });
                *deadline = now + beacon.interval;
            }
        }

        // One transmission per loop keeps link timers and KISS parameter
        // handling responsive even when both sources have frames queued.
        if let Some(job) = tx_queue.pop_front()
            && let (Some(playback), Some(ptt)) = (playback.as_ref(), ptt.as_mut())
        {
            let samples = tx.build_audio(&job.frame, playback.sample_rate as f64, &job.timing);
            match transmit(
                &samples,
                playback,
                ptt,
                &mut csma,
                Some(dcd.as_ref()),
                tx.no_csma,
                timeout,
                &stop,
            )? {
                TxOutcome::Sent => {
                    if !decode.quiet {
                        eprintln!("TX done");
                    }
                }
                TxOutcome::TimedOut => eprintln!("TX skipped: channel busy"),
                TxOutcome::Cancelled => stop.store(true, Ordering::SeqCst),
            }
        }
    }

    stop.store(true, Ordering::SeqCst);
    if let (Some(printer), Some(rx)) = (mm_printer.as_mut(), mm_rx.as_ref()) {
        loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(timed) => printer.print(timed)?,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if handles.iter().all(|handle| handle.is_finished()) {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        printer.finish()?;
    }
    stdout.flush()?;
    if let Some(client) = &aprs_is
        && !decode.quiet
    {
        eprintln!(
            "APRS-IS: {} frame(s) uploaded, {} duplicate(s), {} dropped, {} gated",
            client.uploaded(),
            client.duplicates(),
            client.dropped(),
            aprs_is_gated
        );
    }
    finish_tnc_session(&input, stamp, handles, started, start_utc, decode.quiet)
}

fn run_beacon(cmd: BeaconCmd) -> Result<()> {
    let path: Vec<String> = cmd
        .path
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(str::to_string)
        .collect();
    let beacon = BeaconDaemonConfig {
        enabled: true,
        kind: cmd.kind.into(),
        source: Some(cmd.source.clone()),
        destination: cmd.destination.clone(),
        path,
        latitude: cmd.latitude,
        longitude: cmd.longitude,
        symbol: cmd.symbol.clone(),
        comment: cmd.comment.clone(),
        object_name: cmd.object_name.clone(),
        object_live: !cmd.object_killed,
        every_s: cmd.every_s,
    };
    let runtime = beacon
        .to_beacon()
        .map_err(anyhow::Error::msg)
        .context("beacon settings")?;
    if cmd.check {
        println!(
            "beacon OK: {} -> {} at {:.4},{:.4} symbol={:?} every {:.0}s info={:?}",
            runtime.source.display(),
            runtime.destination.display(),
            runtime.latitude,
            runtime.longitude,
            runtime.symbol,
            runtime.interval.as_secs_f64(),
            String::from_utf8_lossy(&runtime.info_field())
        );
        return Ok(());
    }
    let mut cfg = DaemonConfig::default();
    cfg.audio = cmd.input.to_config();
    cfg.decode = cmd.decode.to_config();
    cfg.transmit = cmd.tx.to_config();
    cfg.kiss.enabled = false;
    cfg.agw.enabled = false;
    cfg.beacon = beacon;
    cfg.validate()?;
    run_daemon_config(cfg)
}

fn run_aprs_is(cmd: AprsIsCmd) -> Result<()> {
    let aprs_is = AprsIsDaemonConfig {
        enabled: true,
        server: cmd.server.clone(),
        callsign: Some(cmd.callsign.clone()),
        passcode: cmd.passcode,
        filter: cmd.filter.clone(),
        dedupe_s: cmd.dedupe_s,
        gate_messages: cmd.gate_messages,
        gate_heard_s: cmd.gate_heard_s,
    };
    let runtime = aprs_is
        .to_config()
        .map_err(anyhow::Error::msg)
        .context("APRS-IS settings")?;
    if cmd.check {
        println!(
            "aprs-is OK: {} via {} (passcode {}, dedupe {:.0}s, filter {:?}, gate messages {}, gate heard {:.0}s)",
            runtime.login.display(),
            runtime.server,
            runtime.passcode,
            runtime.dedupe.as_secs_f64(),
            runtime.filter,
            cmd.gate_messages,
            cmd.gate_heard_s
        );
        return Ok(());
    }
    let mut cfg = DaemonConfig::default();
    cfg.audio = cmd.input.to_config();
    cfg.decode = cmd.decode.to_config();
    cfg.transmit = cmd.tx.to_config();
    cfg.kiss.enabled = false;
    cfg.agw.enabled = false;
    cfg.aprs_is = aprs_is;
    cfg.validate()?;
    run_daemon_config(cfg)
}

fn run_aprs_passcode(cmd: AprsPasscodeCmd) -> Result<()> {
    let call = Callsign::parse(&cmd.callsign).context("callsign")?;
    let code = wavecore::aprs_is::passcode(&call.call)
        .with_context(|| format!("cannot compute a passcode for {call}"))?;
    println!("{code}");
    Ok(())
}

fn station_window(cfg: &DaemonConfig) -> usize {
    cfg.agw.maxframe.clamp(1, if cfg.agw.v20 { 7 } else { 127 })
}

// ---------------------------------------------------------------------------
// NET/ROM node console
// ---------------------------------------------------------------------------

fn parse_netrom_neighbour(text: &str) -> Result<(Callsign, u8)> {
    let (call, quality) = match text.split_once(':') {
        Some((call, quality)) => (
            call,
            quality
                .parse::<u8>()
                .with_context(|| format!("neighbour quality in {text:?}"))?,
        ),
        None => (text, NR_DEFAULT_NEIGHBOUR_QUALITY),
    };
    Ok((Callsign::parse(call)?, quality))
}

fn parse_netrom_route(text: &str) -> Result<(Callsign, Callsign, u8)> {
    let mut parts = text.split(':');
    let node = Callsign::parse(parts.next().context("route needs NODE:NEXT_HOP")?)?;
    let next = Callsign::parse(parts.next().context("route needs NODE:NEXT_HOP")?)?;
    let quality = match parts.next() {
        Some(q) => q
            .parse::<u8>()
            .with_context(|| format!("route quality in {text:?}"))?,
        None => NR_DEFAULT_NEIGHBOUR_QUALITY,
    };
    Ok((node, next, quality))
}

fn run_netrom(cmd: NetRomCmd) -> Result<()> {
    cmd.decode.validate_filters()?;
    install_signal_handlers()?;
    let stop = Arc::new(AtomicBool::new(false));
    apply_pulse_sink(&cmd.tx)?;
    let playback = Playback::open(
        Some(output_selector(&cmd.tx)),
        cmd.tx.out_rate,
        cmd.tx.out_channels,
    )?;
    let mut ptt = cmd.tx.ptt()?;
    warn_if_default_output(&cmd.tx, &playback);
    eprintln!(
        "transmit device: {} ({} Hz, {}ch, PTT: {})",
        playback.device_name,
        playback.sample_rate,
        playback.channels,
        ptt.describe()
    );

    let OpenInputs {
        disc,
        speaker,
        disc_recorder,
        speaker_recorder,
        stamp,
    } = open_inputs(&cmd.input)?;
    let dcd = Arc::new(DcdState::new(cmd.input.dcd_config()));
    let (frame_tx, frame_rx) = mpsc::channel::<LiveFrame>();
    let mut decoder = LiveDecoder::with_baud(
        disc.sample_rate as f64,
        cmd.decode.fix,
        cmd.decode.aplus,
        cmd.tx.baud,
    );
    decoder.set_allow_bad_checksums(cmd.decode.allow_bad_checksums);
    if !cmd.decode.quiet {
        eprintln!(
            "streaming decoder: {} hypotheses at {} Hz",
            decoder.hypotheses().count(),
            disc.sample_rate
        );
    }
    let mut handles = vec![spawn_consumer(
        "disc",
        disc,
        disc_recorder,
        Some(dcd.clone()),
        Some(decoder),
        cmd.input.channel,
        stop.clone(),
        Some(frame_tx),
        cmd.decode.quiet,
    )];
    if let Some(speaker) = speaker {
        handles.push(spawn_consumer(
            "speaker",
            speaker,
            speaker_recorder,
            None,
            None,
            None,
            stop.clone(),
            None,
            cmd.decode.quiet,
        ));
    }

    let node_call = Callsign::parse(&cmd.node_call).context("--node-call")?;
    let mut node_cfg = NetRomNodeConfig::new(node_call.clone());
    node_cfg.alias = cmd.alias.chars().take(6).collect();
    node_cfg.ttl = cmd.ttl;
    node_cfg.accept_incoming = !cmd.no_accept;
    node_cfg.broadcast_interval = if cmd.nodes_interval > 0.0 {
        Duration::from_secs_f64(cmd.nodes_interval * 60.0)
    } else {
        Duration::ZERO
    };
    node_cfg.circuit = CircuitConfig {
        window: cmd.window,
        n2: cmd.retry,
        t1: Duration::from_secs_f64(cmd.t1.max(0.1)),
        t2: Duration::from_secs_f64(cmd.t2.max(0.01)),
        t4: Duration::from_secs_f64(cmd.t4.max(0.1)),
        ttl: cmd.ttl,
        paclen: cmd.paclen.clamp(1, 236),
        spy: cmd.spy,
        compress: cmd.compress,
    };
    for neighbour in &cmd.neighbours {
        node_cfg.neighbours.push(parse_netrom_neighbour(neighbour)?);
    }
    for path in &cmd.digipeaters {
        node_cfg.digipeaters.extend(parse_path(path)?);
    }
    for spec in &cmd.neighbour_paths {
        let (call, path) = spec
            .split_once('=')
            .with_context(|| format!("--neighbour-path expects CALL=PATH, got {spec:?}"))?;
        let (call, ssid) = parse_call(call.trim())?;
        let call = Callsign::parse(&format!("{call}-{ssid}"))?;
        node_cfg
            .neighbour_digipeaters
            .insert(call.display(), parse_path(path)?);
    }
    let mut node = NetRomNode::new(node_cfg);

    let started = Instant::now();
    let start_utc = utc_clock();
    node.start(started.elapsed());
    for route in &cmd.routes {
        let (destination, next_hop, quality) = parse_netrom_route(route)?;
        node.routes_mut()
            .add_static_route(destination, "", next_hop, quality, started.elapsed());
    }

    if !cmd.decode.quiet {
        eprintln!(
            "NET/ROM node {} ({}) on {} neighbour(s), {} static route(s)",
            node_call,
            if cmd.alias.is_empty() {
                "-"
            } else {
                cmd.alias.as_str()
            },
            cmd.neighbours.len(),
            cmd.routes.len()
        );
    }

    let (line_tx, line_rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if line_tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let mut csma = Csma::new(cmd.tx.csma_config());
    let timeout = Duration::from_secs_f64(cmd.tx.csma_timeout.max(0.0));
    let mut printer = FramePrinter::with_filters(
        cmd.decode.format,
        cmd.decode.aprs,
        cmd.decode.from.clone(),
        cmd.decode.to.clone(),
        cmd.decode.via.clone(),
    );
    let mut stdout = BufWriter::new(std::io::stdout().lock());
    let mut current: Option<u16> = None;
    while !is_done(&stop, started, cmd.input.duration) {
        let now = started.elapsed();

        match frame_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(frame) => {
                if !cmd.decode.quiet {
                    printer.print(&mut stdout, &frame)?;
                    stdout.flush()?;
                }
                if frame.ax25.is_ui() && frame.ax25.pid == Some(NETROM_PID) {
                    node.receive_ax25(&frame.ax25, now);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        loop {
            match line_rx.try_recv() {
                Ok(line) => {
                    let line = line.trim_end_matches(['\r', '\n']);
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let (word, rest) = match line.split_once(char::is_whitespace) {
                        Some((w, r)) => (w, r.trim()),
                        None => (line, ""),
                    };
                    match word.to_ascii_lowercase().as_str() {
                        "c" | "connect" => {
                            if rest.is_empty() {
                                eprintln!("usage: connect CALL");
                                continue;
                            }
                            let remote = match Callsign::parse(rest) {
                                Ok(c) => c,
                                Err(e) => {
                                    eprintln!("connect: {e}");
                                    continue;
                                }
                            };
                            match node.connect(&node_call, &remote, now) {
                                Ok(key) => {
                                    current = Some(key);
                                    writeln!(
                                        stdout,
                                        "*** connecting to {remote} (circuit {key:04x})"
                                    )?;
                                    stdout.flush()?;
                                }
                                Err(e) => eprintln!("connect: {e}"),
                            }
                        }
                        "d" | "disconnect" => match current {
                            Some(key) => {
                                if let Err(e) = node.disconnect(key, now) {
                                    eprintln!("disconnect: {e}");
                                }
                            }
                            None => eprintln!("not connected"),
                        },
                        "ip" => {
                            let Some((destination, hex)) = rest.split_once(char::is_whitespace)
                            else {
                                eprintln!("usage: ip NODE HEX");
                                continue;
                            };
                            let destination = match Callsign::parse(destination.trim()) {
                                Ok(c) => c,
                                Err(e) => {
                                    eprintln!("ip: {e}");
                                    continue;
                                }
                            };
                            let payload = match parse_hex(hex) {
                                Ok(p) => p,
                                Err(e) => {
                                    eprintln!("ip: {e}");
                                    continue;
                                }
                            };
                            match node.send_ip(destination.clone(), payload) {
                                Ok(()) => {
                                    writeln!(stdout, "*** IP packet to {destination} queued")?;
                                    stdout.flush()?;
                                }
                                Err(e) => eprintln!("ip: {e}"),
                            }
                        }
                        "r" | "routes" => {
                            writeln!(stdout, "neighbours:")?;
                            for n in node.routes().neighbours() {
                                writeln!(
                                    stdout,
                                    "  {:<9} quality {} failures {}",
                                    n.call, n.quality, n.failures
                                )?;
                            }
                            writeln!(stdout, "nodes:")?;
                            for n in node.routes().nodes() {
                                let best = n
                                    .best()
                                    .map(|r| {
                                        if r.quality == r.base_quality {
                                            format!("via {} q{}", r.neighbour, r.quality)
                                        } else {
                                            format!(
                                                "via {} q{} (base {})",
                                                r.neighbour, r.quality, r.base_quality
                                            )
                                        }
                                    })
                                    .unwrap_or_default();
                                writeln!(stdout, "  {:<9} {:<6} {best}", n.node, n.mnemonic)?;
                            }
                            for (key, circuit) in node.circuits() {
                                writeln!(
                                    stdout,
                                    "circuit {key:04x}: {} state {:?}",
                                    circuit.remote_node(),
                                    circuit.state()
                                )?;
                            }
                            stdout.flush()?;
                        }
                        "q" | "quit" | "exit" => stop.store(true, Ordering::SeqCst),
                        "h" | "help" | "?" => {
                            writeln!(
                                stdout,
                                "commands: connect CALL, disconnect, routes, quit; \
                                 any other line sends data to the current circuit"
                            )?;
                            stdout.flush()?;
                        }
                        _ => match current {
                            Some(key) => {
                                let mut data = line.as_bytes().to_vec();
                                data.push(b'\r');
                                if let Err(e) = node.send_data(key, &data, now) {
                                    eprintln!("send: {e}");
                                }
                            }
                            None => eprintln!("not connected (use: connect CALL)"),
                        },
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }

        node.poll(now);

        for event in node.take_events() {
            match event {
                NetRomNodeEvent::CircuitConnected {
                    circuit,
                    local_user,
                    remote_node,
                    remote_user,
                    incoming,
                } => {
                    current = Some(circuit);
                    writeln!(
                        stdout,
                        "*** CONNECTED {} {remote_user} via {remote_node} to {local_user} \
                         (circuit {circuit:04x})",
                        if incoming { "from" } else { "to" }
                    )?;
                    stdout.flush()?;
                }
                NetRomNodeEvent::CircuitData { circuit, data, .. } => {
                    if current != Some(circuit) {
                        writeln!(stdout, "[circuit {circuit:04x}]")?;
                    }
                    stdout.write_all(&data)?;
                    if !data.ends_with(b"\n") && !data.ends_with(b"\r") {
                        stdout.write_all(b"\r\n")?;
                    }
                    stdout.flush()?;
                }
                NetRomNodeEvent::CircuitDisconnected {
                    circuit,
                    remote_node,
                    remote_user,
                    reason,
                } => {
                    if current == Some(circuit) {
                        current = None;
                    }
                    writeln!(
                        stdout,
                        "*** DISCONNECTED from {remote_user} via {remote_node}: {reason}"
                    )?;
                    stdout.flush()?;
                }
                NetRomNodeEvent::NodesHeard {
                    from,
                    mnemonic,
                    routes,
                } => {
                    if !cmd.decode.quiet {
                        eprintln!("NET/ROM: NODES from {from} ({mnemonic}) {routes} route(s)");
                    }
                }
                NetRomNodeEvent::Forwarded {
                    destination,
                    next_hop,
                } => {
                    if !cmd.decode.quiet {
                        eprintln!("NET/ROM: forwarded {destination} via {next_hop}");
                    }
                }
                NetRomNodeEvent::Unreachable { destination } => {
                    eprintln!("NET/ROM: no route to {destination}");
                }
                NetRomNodeEvent::Refused { from, user } => {
                    eprintln!("NET/ROM: refused circuit from {user} at {from}");
                }
                NetRomNodeEvent::IpPacket { from, to, payload } => {
                    if !cmd.decode.quiet {
                        eprintln!(
                            "NET/ROM: IP packet {from} -> {to} ({} bytes)",
                            payload.len()
                        );
                    }
                }
                NetRomNodeEvent::LinkFailure { neighbour } => {
                    eprintln!("NET/ROM: link to {neighbour} failed; routes updated");
                }
                NetRomNodeEvent::ProtocolError(message) => {
                    eprintln!("NET/ROM: {message}");
                }
            }
        }

        for tx in node.take_tx() {
            let raw = node.wrap_tx(&tx);
            let samples = cmd
                .tx
                .build_audio(&raw, playback.sample_rate as f64, &cmd.tx.timing());
            let mon = Ax25Frame::parse(&raw)
                .map(|f| f.to_monitor_string())
                .unwrap_or_else(|_| hex(&raw));
            if !cmd.decode.quiet {
                eprintln!("TX {mon} …");
            }
            match transmit(
                &samples,
                &playback,
                &mut ptt,
                &mut csma,
                Some(dcd.as_ref()),
                cmd.tx.no_csma,
                timeout,
                &stop,
            )? {
                TxOutcome::Sent => {}
                TxOutcome::TimedOut => eprintln!("TX skipped: channel busy"),
                TxOutcome::Cancelled => stop.store(true, Ordering::SeqCst),
            }
        }
    }

    stop.store(true, Ordering::SeqCst);
    stdout.flush()?;
    finish_tnc_session(
        &cmd.input,
        stamp,
        handles,
        started,
        start_utc,
        cmd.decode.quiet,
    )
}

// ---------------------------------------------------------------------------
// ptt diagnostic
// ---------------------------------------------------------------------------

fn run_doctor(cmd: DoctorCmd) -> Result<()> {
    use wavecore::codec2::Codec2Vocoder;
    use wavecore::vocoder::MbelibVocoder;

    let devices = wavecore::live::list_devices();
    let (default_input, default_output, audio_error) = match devices {
        Ok(devices) => (
            devices
                .iter()
                .find(|d| d.default_input)
                .map(|d| format!("{} ({})", d.name, d.id)),
            devices
                .iter()
                .find(|d| d.default_output)
                .map(|d| format!("{} ({})", d.name, d.id)),
            None,
        ),
        Err(error) => (None, None, Some(error.to_string())),
    };

    let device_nodes = |prefixes: &[&str]| -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/dev") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if prefixes.iter().any(|prefix| name.starts_with(prefix)) {
                    out.push(format!("/dev/{name}"));
                }
            }
        }
        out.sort();
        out
    };
    let serial = device_nodes(&["ttyUSB", "ttyACM"]);
    let hidraw = device_nodes(&["hidraw"]);

    let mbelib = match MbelibVocoder::library_version() {
        Ok(version) => format!("ok: {version}"),
        Err(error) => format!("unavailable: {error}"),
    };
    let codec2 = match Codec2Vocoder::load() {
        Ok(_) => "available".to_string(),
        Err(error) => format!("unavailable: {error}"),
    };
    let test_cd = std::path::Path::new("../tnc_test_2/Audio-Tracks").is_dir();
    let atest = std::path::Path::new("../direwolf/build/src/atest").exists();
    let offair_wavs = std::fs::read_dir("target/offair")
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "wav"))
                .count()
        })
        .unwrap_or(0);

    if cmd.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "audio": {
                    "default_input": default_input,
                    "default_output": default_output,
                    "error": audio_error,
                },
                "ptt": {"serial": serial, "hidraw": hidraw},
                "codecs": {"mbelib": mbelib, "libcodec2": codec2},
                "assets": {
                    "test_cd": test_cd,
                    "direwolf_atest": atest,
                    "offair_wavs": offair_wavs,
                },
            }))?
        );
        return Ok(());
    }

    let list = |items: &[String]| {
        if items.is_empty() {
            "none".to_string()
        } else {
            items.join(", ")
        }
    };
    println!("wavecore doctor");
    println!(
        "  audio input   : {}",
        default_input.as_deref().unwrap_or("none")
    );
    println!(
        "  audio output  : {}",
        default_output.as_deref().unwrap_or("none")
    );
    if let Some(error) = audio_error {
        println!("  audio error   : {error}");
    }
    println!("  serial PTT    : {}", list(&serial));
    println!("  CM108 PTT     : {}", list(&hidraw));
    println!("  mbelib        : {mbelib}");
    println!("  libcodec2     : {codec2}");
    println!(
        "  test CD       : {}",
        if test_cd {
            "ok (../tnc_test_2/Audio-Tracks)"
        } else {
            "missing"
        }
    );
    println!(
        "  direwolf atest: {}",
        if atest {
            "ok (../direwolf/build/src/atest)"
        } else {
            "missing"
        }
    );
    println!("  off-air WAVs  : {offair_wavs} in target/offair");
    Ok(())
}

fn run_ptt(cmd: PttCmd) -> Result<()> {
    #[cfg(unix)]
    {
        if let Some(device) = &cmd.hidraw {
            let mut ptt = Cm108Ptt::open(device.clone(), cmd.gpio, !cmd.invert)?;
            println!("device: {}", ptt.describe());
            if cmd.check {
                return Ok(());
            }
            println!("keying for {:.1}s (Ctrl-C to stop)", cmd.seconds);
            ptt.key()?;
            std::thread::sleep(Duration::from_secs_f64(cmd.seconds.max(0.0)));
            ptt.unkey()?;
            println!("released");
            return Ok(());
        }
        let port = cmd.port.clone().expect("clap requires --port or --hidraw");
        let mut ptt = SerialPtt::open(port, cmd.line.into(), !cmd.invert)?;
        println!("port: {}", ptt.describe());
        println!("line currently asserted: {}", ptt.is_asserted()?);
        if cmd.check {
            return Ok(());
        }
        println!("keying for {:.1}s (Ctrl-C to stop)", cmd.seconds);
        ptt.key()?;
        std::thread::sleep(Duration::from_secs_f64(cmd.seconds.max(0.0)));
        ptt.unkey()?;
        println!("released; line asserted: {}", ptt.is_asserted()?);
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = cmd;
        bail!("serial PTT is only supported on Unix");
    }
}

// ---------------------------------------------------------------------------
// JSON frame output
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct JsonFrame {
    time_s: f64,
    utc: String,
    source: String,
    destination: String,
    path: Vec<JsonAddr>,
    control: u8,
    pid: Option<u8>,
    info_text: String,
    info_hex: String,
    raw_hex: String,
    corrected: bool,
    flips: usize,
    hypothesis: String,
    mean_confidence: f32,
    min_confidence: f32,
    aprs_kind: Option<String>,
    aprs_summary: Option<String>,
    aprs: Option<wavecore::aprs::AprsDetail>,
}

#[derive(Serialize)]
struct JsonAddr {
    call: String,
    ssid: u8,
    repeated: bool,
}

impl From<&LiveFrame> for JsonFrame {
    fn from(f: &LiveFrame) -> Self {
        let repeated = f.ax25.digipeaters.iter().rposition(|d| d.c_bit);
        let aprs_detail = wavecore::aprs::decode_detail(&f.ax25);
        let (aprs_kind, aprs_summary) = match &aprs_detail {
            Some(detail) => (Some(detail.kind.clone()), Some(detail.summary.clone())),
            None => (None, None),
        };
        Self {
            time_s: f.time_s,
            utc: utc_clock(),
            source: f.ax25.src.display(),
            destination: f.ax25.dest.display(),
            path: f
                .ax25
                .digipeaters
                .iter()
                .enumerate()
                .map(|(i, d): (usize, &Address)| JsonAddr {
                    call: d.call.clone(),
                    ssid: d.ssid,
                    repeated: Some(i) == repeated,
                })
                .collect(),
            control: f.ax25.control,
            pid: f.ax25.pid,
            info_text: escape_info(&f.ax25.info),
            info_hex: hex(&f.ax25.info),
            raw_hex: hex(&f.data),
            corrected: f.corrected,
            flips: f.flips,
            hypothesis: f.hypothesis.clone(),
            mean_confidence: f.mean_confidence,
            min_confidence: f.min_confidence,
            aprs_kind,
            aprs_summary,
            aprs: aprs_detail,
        }
    }
}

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
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_printer_filters_by_source_and_destination() {
        let make = |src: (&str, u8), dst: (&str, u8), info: &[u8]| {
            let raw = build_ui_frame(src, dst, &[], info);
            let ax25 = Ax25Frame::parse(&raw).unwrap();
            LiveFrame {
                time_s: 1.0,
                ax25,
                data: raw,
                corrected: false,
                flips: 0,
                hypothesis: "test".into(),
                mean_confidence: 1.0,
                min_confidence: 1.0,
            }
        };
        let first = make(("N0CALL", 0), ("APRS", 0), b">one");
        let second = make(("W1ABC", 0), ("APRS", 0), b">two");
        let mut out = Vec::new();
        let mut printer =
            FramePrinter::with_filters(Format::Text, false, Some("W1ABC".into()), None, None);
        printer.print(&mut out, &first).unwrap();
        printer.print(&mut out, &second).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("N0CALL"), "{text}");
        assert!(text.contains("W1ABC>APRS:>two"), "{text}");

        let mut out = Vec::new();
        let mut printer =
            FramePrinter::with_filters(Format::Text, false, None, Some("NODE".into()), None);
        printer.print(&mut out, &second).unwrap();
        assert!(out.is_empty());

        let raw = build_ui_frame(("W1ABC", 0), ("APRS", 0), &[("WIDE1", 1, true)], b">via");
        let ax25 = Ax25Frame::parse(&raw).unwrap();
        let via_frame = LiveFrame {
            time_s: 2.0,
            ax25,
            data: raw,
            corrected: false,
            flips: 0,
            hypothesis: "test".into(),
            mean_confidence: 1.0,
            min_confidence: 1.0,
        };
        let mut out = Vec::new();
        let mut printer =
            FramePrinter::with_filters(Format::Text, false, None, None, Some("WIDE1-1".into()));
        printer.print(&mut out, &second).unwrap();
        printer.print(&mut out, &via_frame).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains(">two"), "{text}");
        assert!(
            text.contains("WIDE1-1*>APRS:>via") || text.contains("W1ABC>APRS,WIDE1-1*:>via"),
            "{text}"
        );
    }

    #[test]
    fn serve_line_accepts_tnc2_or_plain_info() {
        let tnc2 = serve_line_frame(
            "W1ABC>APRS,WIDE1-1*:>from tnc2",
            "N0CALL-1",
            "APRS",
            "WIDE2-1",
        )
        .expect("TNC2 line");
        let frame = Ax25Frame::parse(&tnc2).unwrap();
        assert_eq!(frame.src.display(), "W1ABC");
        assert_eq!(frame.dest.call, "APRS");
        assert_eq!(frame.digipeaters.len(), 1);
        assert_eq!(frame.digipeaters[0].display(), "WIDE1-1");
        assert!(frame.digipeaters[0].c_bit);
        assert_eq!(frame.info, b">from tnc2");

        let plain =
            serve_line_frame("hello: world", "N0CALL-1", "APRS", "WIDE2-1").expect("plain line");
        let frame = Ax25Frame::parse(&plain).unwrap();
        assert_eq!(frame.src.display(), "N0CALL-1");
        assert_eq!(frame.dest.call, "APRS");
        assert_eq!(frame.digipeaters[0].display(), "WIDE2-1");
        assert_eq!(frame.info, b"hello: world");
    }

    #[test]
    fn daemon_needs_transmit_tracks_active_transmit_sources() {
        let mut cfg = DaemonConfig::default();
        assert!(daemon_needs_transmit(&cfg));
        cfg.kiss.enabled = false;
        cfg.agw.enabled = false;
        assert!(!daemon_needs_transmit(&cfg));
        cfg.aprs_is.enabled = true;
        assert!(!daemon_needs_transmit(&cfg));
        cfg.aprs_is.gate_messages = true;
        assert!(daemon_needs_transmit(&cfg));
        cfg.aprs_is.enabled = false;
        cfg.aprs_is.gate_messages = false;
        cfg.beacon.enabled = true;
        assert!(daemon_needs_transmit(&cfg));
        cfg.beacon.enabled = false;
        cfg.beacons.push(wavecore::daemon::BeaconDaemonConfig {
            enabled: true,
            ..Default::default()
        });
        assert!(daemon_needs_transmit(&cfg));
    }

    #[test]
    fn frame_printer_appends_aprs_summary_only_when_enabled() {
        let raw = build_ui_frame(
            ("N0CALL", 9),
            ("APRS", 0),
            &[],
            b"!4903.50N/07201.75W>printer test",
        );
        let ax25 = Ax25Frame::parse(&raw).expect("frame parses");
        let frame = LiveFrame {
            time_s: 1.25,
            ax25,
            data: raw,
            corrected: false,
            flips: 0,
            hypothesis: "test".into(),
            mean_confidence: 1.0,
            min_confidence: 1.0,
        };
        let mut with_aprs = Vec::new();
        FramePrinter::with_aprs(Format::Text, true)
            .print(&mut with_aprs, &frame)
            .unwrap();
        let text = String::from_utf8(with_aprs).unwrap();
        assert!(
            text.contains("N0CALL-9>APRS:!4903.50N/07201.75W>printer test"),
            "{text}"
        );
        assert!(text.contains("\t# N0CALL-9:"), "{text}");

        let mut plain = Vec::new();
        FramePrinter::with_aprs(Format::Text, false)
            .print(&mut plain, &frame)
            .unwrap();
        let text = String::from_utf8(plain).unwrap();
        assert!(text.contains("N0CALL-9>APRS:"), "{text}");
        assert!(!text.contains("\t# "), "{text}");
    }

    #[test]
    fn recent_tx_suppression_expires() {
        let frame = vec![1u8, 2, 3, 4];
        let mut recent = VecDeque::new();
        recent.push_back((frame.clone(), Instant::now() - Duration::from_secs(20)));
        assert!(!is_recent_tx(&recent, &frame));
        remember_tx(&mut recent, &frame);
        assert_eq!(recent.len(), 1, "expired entry should be pruned");
        assert!(is_recent_tx(&recent, &frame));
    }
}
