//! TOML configuration for the combined KISS + AGWPE daemon.
//!
//! `live daemon --config FILE` reads one file and serves both a transparent
//! KISS TNC and an AGWPE TNC over the same audio device.  Keeping the
//! configuration in the library makes it testable without opening a sound
//! card; the `live` binary only maps these values onto its existing
//! `InputArgs`/`DecodeArgs`/`TxArgs` structures.
//!
//! Every section and field has a default, so a minimal file such as
//!
//! ```toml
//! [audio]
//! input_device = "sysdefault:CARD=YOURDEVICE"
//!
//! [transmit]
//! output_device = "null"
//! ```
//!
//! starts both TCP listeners on their loopback defaults.  Unknown keys are
//! rejected so a typo cannot silently fall back to a default.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

use crate::link::Callsign;

/// The example configuration shipped with the daemon.
pub const EXAMPLE_CONFIG: &str = include_str!("../wavecore.example.toml");

/// Errors from loading or validating a daemon configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// The configuration file could not be read.
    #[error("reading {path}: {source}")]
    Io {
        /// File that failed to load.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The file was not valid TOML or did not match the schema.
    #[error("parsing configuration: {0}")]
    Toml(#[from] toml::de::Error),
    /// The values parsed but cannot describe a usable daemon.
    #[error("invalid configuration: {0}")]
    Invalid(String),
}

/// Top-level daemon configuration.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DaemonConfig {
    /// Capture and recording settings.
    pub audio: AudioConfig,
    /// Streaming decoder settings.
    pub decode: DecodeConfig,
    /// Transmit, PTT and CSMA settings.
    pub transmit: TransmitConfig,
    /// Transparent KISS listener.
    pub kiss: KissDaemonConfig,
    /// Connected-mode AGWPE listener.
    pub agw: AgwDaemonConfig,
    /// NET/ROM node sharing the same audio channel.
    pub netrom: NetRomDaemonConfig,
    /// APRS/AX.25 digipeater on the same audio channel.
    pub digipeater: DigipeaterDaemonConfig,
    /// Periodic APRS position/status/object beacon.
    pub beacon: BeaconDaemonConfig,
    /// Additional periodic beacons (`[[beacons]]`), run alongside `[beacon]`.
    pub beacons: Vec<BeaconDaemonConfig>,
    /// APRS-IS upload of APRS frames heard on the radio.
    pub aprs_is: AprsIsDaemonConfig,
    /// Pager/ACARS/DV monitoring over the same capture.
    pub multimode: MultimodeDaemonConfig,
}

impl DaemonConfig {
    /// Parse and validate a configuration from a TOML string.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let cfg: Self = toml::from_str(text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read, parse and validate a configuration file.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// Check the values that TOML's types cannot constrain.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.kiss.enabled
            && !self.agw.enabled
            && !self.netrom.enabled
            && !self.digipeater.enabled
            && !self.beacon.enabled
            && !self.beacons.iter().any(|beacon| beacon.enabled)
            && !self.aprs_is.enabled
            && !self.multimode.enabled
        {
            return Err(ConfigError::Invalid(
                "at least one of [kiss], [agw], [netrom], [digipeater], [beacon], [aprs_is] or [multimode] must be enabled"
                    .into(),
            ));
        }
        if self.netrom.enabled {
            let Some(call) = self.netrom.node_call.as_deref() else {
                return Err(ConfigError::Invalid(
                    "[netrom].node_call is required when NET/ROM is enabled".into(),
                ));
            };
            if Callsign::parse(call).is_err() {
                return Err(ConfigError::Invalid(format!(
                    "[netrom].node_call {call:?} is not a valid callsign"
                )));
            }
            if !self.netrom.nodes_interval_min.is_finite() || self.netrom.nodes_interval_min < 0.0 {
                return Err(ConfigError::Invalid(
                    "[netrom].nodes_interval_min must be zero or positive".into(),
                ));
            }
            if !self.netrom.t1.is_finite()
                || !self.netrom.t2.is_finite()
                || !self.netrom.t4.is_finite()
                || self.netrom.t1 <= 0.0
                || self.netrom.t2 <= 0.0
                || self.netrom.t4 <= 0.0
            {
                return Err(ConfigError::Invalid(
                    "[netrom] T1/T2/T4 must be positive".into(),
                ));
            }
            if std::time::Duration::try_from_secs_f64(self.netrom.t1).is_err()
                || std::time::Duration::try_from_secs_f64(self.netrom.t2).is_err()
                || std::time::Duration::try_from_secs_f64(self.netrom.t4).is_err()
                || std::time::Duration::try_from_secs_f64(self.netrom.nodes_interval_min * 60.0)
                    .is_err()
            {
                return Err(ConfigError::Invalid(
                    "[netrom] timeout values are too large".into(),
                ));
            }
        }
        if self.digipeater.enabled {
            self.digipeater
                .to_digipeater()
                .map_err(ConfigError::Invalid)?;
        }
        if self.beacon.enabled {
            self.beacon.to_beacon().map_err(ConfigError::Invalid)?;
        }
        for beacon in &self.beacons {
            if beacon.enabled {
                beacon.to_beacon().map_err(ConfigError::Invalid)?;
            }
        }
        for (name, filter) in [
            ("from", self.decode.from.as_deref()),
            ("to", self.decode.to.as_deref()),
            ("via", self.decode.via.as_deref()),
        ] {
            if let Some(filter) = filter
                && !filter.trim().is_empty()
                && Callsign::parse(filter.trim()).is_err()
            {
                return Err(ConfigError::Invalid(format!(
                    "[decode].{name} {filter:?} is not a valid callsign"
                )));
            }
        }
        if self.aprs_is.gate_messages && !self.aprs_is.enabled {
            return Err(ConfigError::Invalid(
                "[aprs_is].gate_messages requires enabled = true".into(),
            ));
        }
        if self.aprs_is.enabled {
            self.aprs_is.to_config().map_err(ConfigError::Invalid)?;
        }
        if self.kiss.enabled && self.agw.enabled && self.kiss.listen == self.agw.listen {
            return Err(ConfigError::Invalid(format!(
                "KISS and AGWPE cannot share the listen address {}",
                self.kiss.listen
            )));
        }
        if self.kiss.enabled && self.kiss.listen.trim().is_empty() {
            return Err(ConfigError::Invalid(
                "[kiss].listen must not be empty".into(),
            ));
        }
        if self.agw.enabled && self.agw.listen.trim().is_empty() {
            return Err(ConfigError::Invalid(
                "[agw].listen must not be empty".into(),
            ));
        }

        let mm = &self.multimode;
        for (name, present) in [
            ("voice_out", mm.voice_out.is_some()),
            ("output", mm.output.is_some()),
        ] {
            if present && !mm.enabled {
                return Err(ConfigError::Invalid(format!(
                    "[multimode].{name} requires enabled = true"
                )));
            }
        }
        if mm.enabled {
            if !(1..=256).contains(&mm.phases) {
                return Err(ConfigError::Invalid(
                    "[multimode].phases must be between 1 and 256".into(),
                ));
            }
            for (name, value) in [
                ("window_s", mm.window_s),
                ("hop_s", mm.hop_s),
                ("dedupe_s", mm.dedupe_s),
                ("acars_hold_s", mm.acars_hold_s),
            ] {
                if !(value.is_finite() && value >= 0.0) {
                    return Err(ConfigError::Invalid(format!(
                        "[multimode].{name} must be zero or positive"
                    )));
                }
            }
            if !(mm.window_s > 0.0) || !(mm.hop_s > 0.0) {
                return Err(ConfigError::Invalid(
                    "[multimode].window_s and .hop_s must be positive".into(),
                ));
            }
            if [mm.window_s, mm.hop_s, mm.dedupe_s, mm.acars_hold_s]
                .iter()
                .any(|&v| std::time::Duration::try_from_secs_f64(v).is_err())
            {
                return Err(ConfigError::Invalid(
                    "[multimode] duration values are too large".into(),
                ));
            }
            for baud in &mm.pocsag_bauds {
                if !matches!(baud, 512 | 1200 | 2400) {
                    return Err(ConfigError::Invalid(format!(
                        "[multimode].pocsag_bauds contains unsupported rate {baud}"
                    )));
                }
            }
            if let Some(seed) = mm.p25_seed.as_deref() {
                if let Err(error) = crate::dv::p25p2::parse_seed(seed) {
                    return Err(ConfigError::Invalid(format!(
                        "[multimode].p25_seed: {error}"
                    )));
                }
            }
            if mm.squelch_auto && mm.squelch_dbfs.is_some() {
                return Err(ConfigError::Invalid(
                    "[multimode] squelch_auto and squelch_dbfs are mutually exclusive".into(),
                ));
            }
            if let Some(threshold) = mm.squelch_dbfs
                && !threshold.is_finite()
            {
                return Err(ConfigError::Invalid(
                    "[multimode].squelch_dbfs must be finite".into(),
                ));
            }
        }

        let audio = &self.audio;
        if audio.rate == Some(0) {
            return Err(ConfigError::Invalid("[audio].rate must be positive".into()));
        }
        if audio.channels == Some(0) {
            return Err(ConfigError::Invalid(
                "[audio].channels must be positive".into(),
            ));
        }
        if let Some(channels) = audio.channels
            && audio
                .channel
                .is_some_and(|channel| channel >= channels as usize)
        {
            return Err(ConfigError::Invalid(format!(
                "[audio].channel must be below channels ({channels})"
            )));
        }
        if let Some(threshold) = audio.dcd_threshold_db
            && !threshold.is_finite()
        {
            return Err(ConfigError::Invalid(
                "[audio].dcd_threshold_db must be finite".into(),
            ));
        }
        if let Some(duration) = audio.duration {
            if !duration.is_finite() || duration < 0.0 {
                return Err(ConfigError::Invalid(
                    "[audio].duration must be zero or positive".into(),
                ));
            }
        }

        let tx = &self.transmit;
        if tx.out_rate == Some(0) {
            return Err(ConfigError::Invalid(
                "[transmit].out_rate must be positive".into(),
            ));
        }
        if tx.out_channels == Some(0) {
            return Err(ConfigError::Invalid(
                "[transmit].out_channels must be positive".into(),
            ));
        }
        if !(tx.baud.is_finite() && tx.baud > 0.0) {
            return Err(ConfigError::Invalid(
                "[transmit].baud must be positive".into(),
            ));
        }
        for (name, value) in [("mark", tx.mark), ("space", tx.space)] {
            if let Some(value) = value
                && !(value.is_finite() && value > 0.0)
            {
                return Err(ConfigError::Invalid(format!(
                    "[transmit].{name} must be positive"
                )));
            }
        }
        if !(tx.amplitude.is_finite() && (0.0..=1.0).contains(&tx.amplitude)) {
            return Err(ConfigError::Invalid(
                "[transmit].amplitude must be between 0 and 1".into(),
            ));
        }
        if !(tx.csma_timeout.is_finite() && tx.csma_timeout >= 0.0) {
            return Err(ConfigError::Invalid(
                "[transmit].csma_timeout must be zero or positive".into(),
            ));
        }
        if std::time::Duration::try_from_secs_f64(tx.csma_timeout).is_err() {
            return Err(ConfigError::Invalid(
                "[transmit].csma_timeout is too large".into(),
            ));
        }
        if tx.ptt_on_command.is_some() != tx.ptt_off_command.is_some() {
            return Err(ConfigError::Invalid(
                "[transmit].ptt_on_command and .ptt_off_command must be given together".into(),
            ));
        }

        let agw = &self.agw;
        if agw.maxframe == 0 {
            return Err(ConfigError::Invalid(
                "[agw].maxframe must be at least 1".into(),
            ));
        }
        if agw.paclen == 0 {
            return Err(ConfigError::Invalid(
                "[agw].paclen must be at least 1".into(),
            ));
        }
        if agw.retry == 0 {
            return Err(ConfigError::Invalid(
                "[agw].retry must be at least 1".into(),
            ));
        }
        for (name, value) in [
            ("frack", agw.frack),
            ("resp_time", agw.resp_time),
            ("check_time", agw.check_time),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(ConfigError::Invalid(format!(
                    "[agw].{name} must be positive"
                )));
            }
            if std::time::Duration::try_from_secs_f64(value).is_err() {
                return Err(ConfigError::Invalid(format!("[agw].{name} is too large")));
            }
        }

        Ok(())
    }
}

/// Audio capture and recording settings (`[audio]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    /// Discriminator input device (id, name, or unique substring).
    pub input_device: String,
    /// Capture sample rate; omitted uses the device default.
    pub rate: Option<u32>,
    /// Capture channel count; omitted uses the device default.
    pub channels: Option<u16>,
    /// Channel to decode from multi-channel audio; omitted averages all.
    pub channel: Option<usize>,
    /// Second input (for example receiver speaker audio) recorded alongside.
    pub speaker_device: Option<String>,
    /// Directory for simultaneous WAV recordings.
    pub record_dir: Option<PathBuf>,
    /// Fixed DCD threshold in dBFS; omitted uses adaptive tracking.
    pub dcd_threshold_db: Option<f32>,
    /// DCD hold time after the last loud audio, milliseconds.
    pub dcd_hang_ms: u64,
    /// Stop after this many seconds; omitted runs until Ctrl-C.
    pub duration: Option<f64>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: "default".into(),
            rate: None,
            channels: None,
            channel: None,
            speaker_device: None,
            record_dir: None,
            dcd_threshold_db: None,
            dcd_hang_ms: 100,
            duration: None,
        }
    }
}

/// Streaming decoder settings (`[decode]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DecodeConfig {
    /// CRC-aided repair level (0 disables).
    pub fix: u8,
    /// Add the expensive Dire Wolf A+ detector branch.
    pub aplus: bool,
    /// Accept CRC-valid frames whose explicit NMEA checksum is wrong.
    pub allow_bad_checksums: bool,
    /// Append decoded APRS summaries to text monitor lines.
    #[serde(default)]
    pub aprs: bool,
    /// Only print frames sourced from this callsign (SSID optional).
    #[serde(default)]
    pub from: Option<String>,
    /// Only print frames addressed to this callsign (SSID optional).
    #[serde(default)]
    pub to: Option<String>,
    /// Only print frames whose path contains this digipeater (SSID optional).
    #[serde(default)]
    pub via: Option<String>,
    /// Output format for decoded frames.
    pub format: OutputFormat,
    /// Suppress startup/summary messages and decoded-frame output.
    pub quiet: bool,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            fix: 0,
            aplus: false,
            allow_bad_checksums: false,
            aprs: false,
            from: None,
            to: None,
            via: None,
            format: OutputFormat::Text,
            quiet: false,
        }
    }
}

/// Format for the decoded-frame stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputFormat {
    /// One human-readable monitor line per frame.
    #[default]
    Text,
    /// One JSON object per line.
    Json,
}

/// Transmit, PTT and CSMA settings (`[transmit]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TransmitConfig {
    /// Output audio device; `null` discards audio.
    pub output_device: String,
    /// PulseAudio/PipeWire sink for transmit audio.
    pub sink: Option<String>,
    /// Output sample rate; omitted uses the device default.
    pub out_rate: Option<u32>,
    /// Output channel count; omitted uses the device default.
    pub out_channels: Option<u16>,
    /// Serial port carrying PTT.
    pub ptt_port: Option<PathBuf>,
    /// CM108/CM119 hidraw device for GPIO PTT.
    pub ptt_hidraw: Option<PathBuf>,
    /// CM108 GPIO number used for PTT (1-8).
    pub ptt_gpio: u8,
    /// Serial modem-control line used for PTT.
    pub ptt_line: PttLineConfig,
    /// Treat the PTT line as active-low.
    pub ptt_invert: bool,
    /// Shell command to key PTT.
    pub ptt_on_command: Option<String>,
    /// Shell command to unkey PTT.
    pub ptt_off_command: Option<String>,
    /// TXDELAY: PTT key-up to first audio flag, milliseconds.
    pub tx_delay_ms: u64,
    /// TXTAIL: last audio bit to PTT release, milliseconds.
    pub tx_tail_ms: u64,
    /// CSMA slot time, milliseconds.
    pub slot_ms: u64,
    /// CSMA persistence, 0..=255.
    pub persist: u8,
    /// Skip carrier sense and transmit immediately.
    pub no_csma: bool,
    /// Give up waiting for a clear channel after this many seconds (0 waits).
    pub csma_timeout: f64,
    /// Symbol rate.
    pub baud: f64,
    /// Mark tone, Hz.  `None` selects 1600 Hz at 300 baud, else 1200 Hz.
    pub mark: Option<f64>,
    /// Space tone, Hz.  `None` selects 1800 Hz at 300 baud, else 2200 Hz.
    pub space: Option<f64>,
    /// Peak amplitude, 0..=1.
    pub amplitude: f32,
}

impl Default for TransmitConfig {
    fn default() -> Self {
        Self {
            output_device: "default".into(),
            sink: None,
            out_rate: None,
            out_channels: None,
            ptt_port: None,
            ptt_hidraw: None,
            ptt_gpio: 3,
            ptt_line: PttLineConfig::Rts,
            ptt_invert: false,
            ptt_on_command: None,
            ptt_off_command: None,
            tx_delay_ms: 300,
            tx_tail_ms: 100,
            slot_ms: 100,
            persist: 63,
            no_csma: false,
            csma_timeout: 30.0,
            baud: 1200.0,
            mark: None,
            space: None,
            amplitude: 0.5,
        }
    }
}

/// Serial modem-control line used for PTT.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PttLineConfig {
    /// Request-to-send.
    #[default]
    Rts,
    /// Data-terminal-ready.
    Dtr,
}

/// Transparent KISS listener settings (`[kiss]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KissDaemonConfig {
    /// Serve KISS clients.
    pub enabled: bool,
    /// TCP listen address.
    pub listen: String,
}

impl Default for KissDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            listen: "127.0.0.1:8001".into(),
        }
    }
}

/// Connected-mode AGWPE listener settings (`[agw]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgwDaemonConfig {
    /// Serve AGWPE clients and run the AX.25 link layer.
    pub enabled: bool,
    /// TCP listen address.
    pub listen: String,
    /// Window size (k / MAXFRAME).
    pub maxframe: usize,
    /// N1: maximum information field length.
    pub paclen: usize,
    /// N2: retries before a link is declared failed.
    pub retry: u32,
    /// T1 (FRACK): acknowledgement timeout, seconds.
    pub frack: f64,
    /// T2 (RESPTIME): delayed-acknowledgement time, seconds.
    pub resp_time: f64,
    /// T3 (CHECK): inactivity poll time, seconds.
    pub check_time: f64,
    /// Start connections in AX.25 v2.0 mode (SABM, modulo 8).
    pub v20: bool,
    /// Negotiate AX.25 v2.2 parameters with XID after connecting.
    pub xid: bool,
    /// Use multi-SREJ (selective reject with a list of missing frames).
    pub multi_srej: bool,
}

impl Default for AgwDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            listen: "127.0.0.1:8000".into(),
            maxframe: 4,
            paclen: 256,
            retry: 10,
            frack: 3.0,
            resp_time: 1.0,
            check_time: 300.0,
            v20: false,
            xid: false,
            multi_srej: false,
        }
    }
}

/// NET/ROM node settings (`[netrom]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NetRomDaemonConfig {
    /// Run a NET/ROM node alongside the other servers.
    pub enabled: bool,
    /// Node callsign, required when enabled.
    pub node_call: Option<String>,
    /// NODES mnemonic/alias advertised to neighbours (max 6 characters).
    pub alias: String,
    /// TTL for locally originated packets.
    pub ttl: u8,
    /// NODES broadcast interval in minutes (0 disables).
    pub nodes_interval_min: f64,
    /// Accept incoming circuits.
    pub accept: bool,
    /// Window size.
    pub window: u8,
    /// Maximum information bytes in one INFO packet.
    pub paclen: usize,
    /// N2 retries before a circuit fails.
    pub retry: u8,
    /// T1 acknowledgement/retry timeout, seconds.
    pub t1: f64,
    /// T2 delayed-acknowledgement time, seconds.
    pub t2: f64,
    /// T4 busy-peer recovery delay, seconds.
    pub t4: f64,
    /// Offer and accept BPQ L4 compression.
    pub compress: bool,
    /// Request a BPQ "spy" connection when originating.
    pub spy: bool,
    /// Direct AX.25 neighbours, `CALL[:QUALITY]` entries.
    pub neighbours: Vec<String>,
    /// Static routes, `NODE:NEXT_HOP[:QUALITY]` entries.
    pub routes: Vec<String>,
    /// AX.25 digipeater paths for NET/ROM traffic, `CALL[:SSID][,...]`.
    pub digipeaters: Vec<String>,
}

impl Default for NetRomDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            node_call: None,
            alias: String::new(),
            ttl: 16,
            nodes_interval_min: 30.0,
            accept: true,
            window: 4,
            paclen: 236,
            retry: 3,
            t1: 120.0,
            t2: 5.0,
            t4: 180.0,
            compress: false,
            spy: false,
            neighbours: Vec::new(),
            routes: Vec::new(),
            digipeaters: Vec::new(),
        }
    }
}

/// APRS/AX.25 digipeater settings (`[digipeater]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DigipeaterDaemonConfig {
    /// Repeat frames addressed through this station.
    pub enabled: bool,
    /// Callsign stamped into repeated frames and matched in the path.
    pub callsign: Option<String>,
    /// Exact aliases consumed in one hop (e.g. `WIDE1-1`).
    pub aliases: Vec<String>,
    /// WIDEn-N prefixes (e.g. `WIDE`); matches `PREFIXn-N`, n/N 1..=7.
    pub wide_prefixes: Vec<String>,
    /// Duplicate suppression window, seconds (0 disables).
    pub dedupe_s: f64,
    /// Preemptive digipeating (scan later slots, drop unused prior slots).
    pub preempt: bool,
}

impl Default for DigipeaterDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            callsign: None,
            aliases: vec!["WIDE1-1".into()],
            wide_prefixes: vec!["WIDE".into()],
            dedupe_s: 30.0,
            preempt: false,
        }
    }
}

/// APRS beacon kind selectable in `[beacon].kind`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BeaconKindConfig {
    /// Uncompressed position report.
    #[default]
    Position,
    /// Status report (`>text`).
    Status,
    /// Object report (`;NAME     *DDHHMMz` + position).
    Object,
}

impl From<BeaconKindConfig> for crate::beacon::BeaconKind {
    fn from(value: BeaconKindConfig) -> Self {
        match value {
            BeaconKindConfig::Position => crate::beacon::BeaconKind::Position,
            BeaconKindConfig::Status => crate::beacon::BeaconKind::Status,
            BeaconKindConfig::Object => crate::beacon::BeaconKind::Object,
        }
    }
}

/// Periodic APRS position/status beacon settings (`[beacon]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BeaconDaemonConfig {
    /// Transmit a beacon periodically.
    pub enabled: bool,
    /// Report kind: `position` (default), `status` or `object`.
    pub kind: BeaconKindConfig,
    /// Beacon source callsign (required when enabled).
    pub source: Option<String>,
    /// APRS destination callsign (usually `APRS`).
    pub destination: String,
    /// Digipeater path, `CALL[:SSID]` entries.
    pub path: Vec<String>,
    /// Latitude in decimal degrees, north positive (position beacons).
    pub latitude: f64,
    /// Longitude in decimal degrees, east positive (position beacons).
    pub longitude: f64,
    /// Two characters: APRS symbol table then symbol code (position).
    pub symbol: String,
    /// Comment (position/object) or status text (status).
    pub comment: String,
    /// APRS object name (1-9 printable ASCII characters) for object beacons.
    pub object_name: String,
    /// True for a live object (`*`), false for a killed object (`_`).
    pub object_live: bool,
    /// Seconds between beacons.
    pub every_s: f64,
}

impl Default for BeaconDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            kind: BeaconKindConfig::Position,
            source: None,
            destination: "APRS".into(),
            path: Vec::new(),
            latitude: 0.0,
            longitude: 0.0,
            symbol: "/>".into(),
            comment: String::new(),
            object_name: String::new(),
            object_live: true,
            every_s: 600.0,
        }
    }
}

impl BeaconDaemonConfig {
    /// Validate the settings and build the runtime beacon.
    pub fn to_beacon(&self) -> Result<crate::beacon::BeaconConfig, String> {
        let source_text = self
            .source
            .as_deref()
            .ok_or_else(|| "[beacon].source is required when enabled".to_string())?;
        let source = Callsign::parse(source_text)
            .map_err(|e| format!("[beacon].source {source_text:?}: {e}"))?;
        let destination = Callsign::parse(&self.destination)
            .map_err(|e| format!("[beacon].destination {:?}: {e}", self.destination))?;
        let mut path = Vec::new();
        for entry in &self.path {
            path.push(
                Callsign::parse(entry.trim())
                    .map_err(|e| format!("[beacon].path entry {entry:?}: {e}"))?,
            );
        }
        if !self.every_s.is_finite() || self.every_s <= 0.0 || self.every_s > 1e9 {
            return Err("[beacon].every_s must be positive seconds".into());
        }
        let config = crate::beacon::BeaconConfig {
            kind: self.kind.into(),
            source,
            destination,
            path,
            latitude: self.latitude,
            longitude: self.longitude,
            symbol: self.symbol.clone(),
            comment: self.comment.clone(),
            object_name: self.object_name.clone(),
            object_live: self.object_live,
            interval: std::time::Duration::from_secs_f64(self.every_s),
        };
        config.validate()?;
        Ok(config)
    }
}

/// APRS-IS upload settings (`[aprs_is]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AprsIsDaemonConfig {
    /// Upload APRS frames heard on the radio to APRS-IS.
    pub enabled: bool,
    /// APRS-IS server as `HOST:PORT`.
    pub server: String,
    /// Login callsign (required when enabled).
    pub callsign: Option<String>,
    /// APRS-IS passcode (-1 for unverified/read-only).
    pub passcode: i32,
    /// Optional server-side filter expression.
    pub filter: String,
    /// Duplicate suppression window in seconds (0 disables).
    pub dedupe_s: f64,
    /// Gate APRS-IS messages addressed to recently heard RF stations.
    pub gate_messages: bool,
    /// How long a station counts as recently heard for message gating, seconds.
    pub gate_heard_s: f64,
}

impl Default for AprsIsDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            server: crate::aprs_is::DEFAULT_SERVER.into(),
            callsign: None,
            passcode: -1,
            filter: String::new(),
            dedupe_s: 30.0,
            gate_messages: false,
            gate_heard_s: 1800.0,
        }
    }
}

impl AprsIsDaemonConfig {
    /// Validate the settings and build the runtime client configuration.
    pub fn to_config(&self) -> Result<crate::aprs_is::AprsIsConfig, String> {
        let call_text = self
            .callsign
            .as_deref()
            .ok_or_else(|| "[aprs_is].callsign is required when enabled".to_string())?;
        let login = Callsign::parse(call_text)
            .map_err(|e| format!("[aprs_is].callsign {call_text:?}: {e}"))?;
        if !self.dedupe_s.is_finite() || self.dedupe_s < 0.0 {
            return Err("[aprs_is].dedupe_s must be zero or positive".into());
        }
        if !self.gate_heard_s.is_finite() || self.gate_heard_s < 0.0 {
            return Err("[aprs_is].gate_heard_s must be zero or positive".into());
        }
        let dedupe = std::time::Duration::try_from_secs_f64(self.dedupe_s)
            .map_err(|e| format!("[aprs_is].dedupe_s: {e}"))?;
        std::time::Duration::try_from_secs_f64(self.gate_heard_s)
            .map_err(|e| format!("[aprs_is].gate_heard_s: {e}"))?;
        let config = crate::aprs_is::AprsIsConfig {
            server: self.server.clone(),
            login,
            passcode: self.passcode,
            filter: self.filter.clone(),
            dedupe,
        };
        config.validate()?;
        Ok(config)
    }
}

impl DigipeaterDaemonConfig {
    /// Validate the settings and build the runtime digipeater.
    pub fn to_digipeater(&self) -> Result<crate::digipeater::Digipeater, String> {
        let call_text = self
            .callsign
            .as_deref()
            .ok_or_else(|| "[digipeater].callsign is required when enabled".to_string())?;
        let call = Callsign::parse(call_text)
            .map_err(|e| format!("[digipeater].callsign {call_text:?}: {e}"))?;
        let mut aliases = Vec::new();
        for alias in &self.aliases {
            aliases.push(
                Callsign::parse(alias)
                    .map_err(|e| format!("[digipeater].aliases entry {alias:?}: {e}"))?,
            );
        }
        if !self.dedupe_s.is_finite() || self.dedupe_s < 0.0 {
            return Err("[digipeater].dedupe_s must be zero or positive".into());
        }
        let dedupe = std::time::Duration::try_from_secs_f64(self.dedupe_s)
            .map_err(|e| format!("[digipeater].dedupe_s: {e}"))?;
        let mut cfg = crate::digipeater::DigipeaterConfig::new(call);
        cfg.aliases = aliases;
        cfg.wide_prefixes = self.wide_prefixes.clone();
        cfg.dedupe = dedupe;
        cfg.preempt = self.preempt;
        crate::digipeater::Digipeater::new(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_config_serves_both_listeners() {
        let cfg = DaemonConfig::from_toml("").expect("empty config is valid");
        assert!(cfg.kiss.enabled);
        assert!(cfg.agw.enabled);
        assert_eq!(cfg.kiss.listen, "127.0.0.1:8001");
        assert_eq!(cfg.agw.listen, "127.0.0.1:8000");
        assert_eq!(cfg.transmit.baud, 1200.0);
    }

    #[test]
    fn example_config_parses() {
        let cfg = DaemonConfig::from_toml(EXAMPLE_CONFIG).expect("example config is valid");
        assert!(cfg.kiss.enabled);
        assert!(cfg.agw.enabled);
        assert_eq!(cfg.audio.dcd_hang_ms, 100);
    }

    #[test]
    fn multimode_p25_seed_is_validated() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [multimode]
            enabled = true
            p25_seed = "0xBEE00:0x1A5:0x293"
            "#,
        )
        .expect("valid P25 seed");
        assert_eq!(
            cfg.multimode.p25_seed.as_deref(),
            Some("0xBEE00:0x1A5:0x293")
        );

        let bad = DaemonConfig::from_toml(
            r#"
            [multimode]
            enabled = true
            p25_seed = "nonsense"
            "#,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn netrom_is_opt_in_and_validated() {
        let cfg = DaemonConfig::from_toml("").expect("empty config");
        assert!(!cfg.netrom.enabled);

        let cfg = DaemonConfig::from_toml(
            r#"
            [netrom]
            enabled = true
            node_call = "N0CALL-7"
            alias = "NODE"
            neighbours = ["W1AW:192"]
            routes = ["GB7AAA:W1AW:200"]
            digipeaters = ["WIDE2-2"]
            "#,
        )
        .expect("NET/ROM config");
        assert!(cfg.netrom.enabled);
        assert_eq!(cfg.netrom.node_call.as_deref(), Some("N0CALL-7"));
        assert_eq!(cfg.netrom.window, 4);

        let missing = DaemonConfig::from_toml(
            r#"
            [netrom]
            enabled = true
            "#,
        );
        assert!(missing.is_err());

        let bad_call = DaemonConfig::from_toml(
            r#"
            [netrom]
            enabled = true
            node_call = "not a call"
            "#,
        );
        assert!(bad_call.is_err());
    }

    #[test]
    fn partial_config_keeps_defaults() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [audio]
            input_device = "hw:1,0"
            rate = 48000

            [transmit]
            output_device = "null"
            "#,
        )
        .expect("partial config is valid");
        assert_eq!(cfg.audio.input_device, "hw:1,0");
        assert_eq!(cfg.audio.rate, Some(48_000));
        assert_eq!(cfg.transmit.output_device, "null");
        assert_eq!(cfg.agw.maxframe, 4);
        assert_eq!(cfg.decode.format, OutputFormat::Text);
    }

    #[test]
    fn only_one_listener_is_allowed() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            "#,
        )
        .expect("AGWPE alone is valid");
        assert!(!cfg.kiss.enabled);
        assert!(cfg.agw.enabled);
    }

    #[test]
    fn no_listener_is_rejected() {
        let error = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            [agw]
            enabled = false
            "#,
        )
        .expect_err("no listeners must fail");
        assert!(error.to_string().contains("at least one"));
    }

    #[test]
    fn duplicate_listen_address_is_rejected() {
        let error = DaemonConfig::from_toml(
            r#"
            [kiss]
            listen = "127.0.0.1:9000"
            [agw]
            listen = "127.0.0.1:9000"
            "#,
        )
        .expect_err("duplicate addresses must fail");
        assert!(error.to_string().contains("share the listen address"));
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let error = DaemonConfig::from_toml(
            r#"
            [audio]
            input_devices = "typo"
            "#,
        )
        .expect_err("unknown keys must fail");
        assert!(error.to_string().contains("unknown field"));
    }

    #[test]
    fn invalid_ranges_are_rejected() {
        for text in [
            "[audio]\nrate = 0\n",
            "[transmit]\namplitude = 2.0\n",
            "[transmit]\nbaud = 0.0\n",
            "[transmit]\nmark = 0.0\n",
            "[agw]\nmaxframe = 0\n",
            "[agw]\nfrack = 0.0\n",
            "[transmit]\nptt_on_command = \"key\"\n",
            "[audio]\nchannels = 1\nchannel = 1\n",
            "[audio]\ndcd_threshold_db = nan\n",
            "[audio]\ndcd_threshold_db = inf\n",
            "[multimode]\nenabled = true\nsquelch_dbfs = nan\n",
            "[multimode]\nenabled = true\nsquelch_dbfs = inf\n",
        ] {
            assert!(
                DaemonConfig::from_toml(text).is_err(),
                "config should be rejected: {text:?}"
            );
        }
    }

    #[test]
    fn digipeater_is_opt_in_and_validated() {
        let cfg = DaemonConfig::from_toml("").expect("empty config");
        assert!(!cfg.digipeater.enabled);
        assert_eq!(cfg.digipeater.aliases, vec!["WIDE1-1".to_string()]);

        let cfg = DaemonConfig::from_toml(
            r#"
            [digipeater]
            enabled = true
            callsign = "N0CALL-1"
            aliases = ["WIDE1-1", "RELAY"]
            wide_prefixes = ["WIDE"]
            dedupe_s = 15.0
            preempt = true
            "#,
        )
        .expect("digipeater config");
        assert!(cfg.digipeater.enabled);
        let runtime = cfg.digipeater.to_digipeater().expect("valid digipeater");
        assert_eq!(runtime.config().call.display(), "N0CALL-1");
        assert_eq!(runtime.config().aliases.len(), 2);
        assert_eq!(runtime.config().dedupe.as_secs(), 15);
        assert!(runtime.config().preempt);

        let missing = DaemonConfig::from_toml("[digipeater]\nenabled = true\n");
        assert!(missing.is_err());
        for text in [
            "[digipeater]\nenabled = true\ncallsign = \"not a call\"\n",
            "[digipeater]\nenabled = true\ncallsign = \"N0CALL-1\"\naliases = [\"bad call\"]\n",
            "[digipeater]\nenabled = true\ncallsign = \"N0CALL-1\"\nwide_prefixes = [\"TOOLONG\"]\n",
            "[digipeater]\nenabled = true\ncallsign = \"N0CALL-1\"\ndedupe_s = -1.0\n",
        ] {
            assert!(
                DaemonConfig::from_toml(text).is_err(),
                "digipeater config should be rejected: {text:?}"
            );
        }
    }

    #[test]
    fn beacon_is_opt_in_and_validated() {
        let cfg = DaemonConfig::from_toml("").expect("empty config");
        assert!(!cfg.beacon.enabled);
        assert_eq!(cfg.beacon.destination, "APRS");
        assert_eq!(cfg.beacon.every_s, 600.0);

        let cfg = DaemonConfig::from_toml(
            r#"
            [beacon]
            enabled = true
            source = "N0CALL-9"
            destination = "APRS"
            path = ["WIDE1-1", "WIDE2-1"]
            latitude = 43.0771
            longitude = -79.0757
            symbol = "/>"
            comment = "test"
            every_s = 300.0
            "#,
        )
        .expect("beacon config");
        assert!(cfg.beacon.enabled);
        let runtime = cfg.beacon.to_beacon().expect("valid beacon");
        assert_eq!(runtime.source.display(), "N0CALL-9");
        assert_eq!(runtime.path.len(), 2);
        assert_eq!(runtime.interval.as_secs(), 300);
        assert_eq!(
            String::from_utf8(runtime.info_field()).unwrap(),
            "!4304.63N/07904.54W>test"
        );

        let missing = DaemonConfig::from_toml("[beacon]\nenabled = true\n");
        assert!(missing.is_err());
        for text in [
            "[beacon]\nenabled = true\nsource = \"bad call\"\n",
            "[beacon]\nenabled = true\nsource = \"N0CALL-9\"\ndestination = \"\"\n",
            "[beacon]\nenabled = true\nsource = \"N0CALL-9\"\nlatitude = 91.0\n",
            "[beacon]\nenabled = true\nsource = \"N0CALL-9\"\nlongitude = -181.0\n",
            "[beacon]\nenabled = true\nsource = \"N0CALL-9\"\nsymbol = \"/\"\n",
            "[beacon]\nenabled = true\nsource = \"N0CALL-9\"\nevery_s = 0.0\n",
            "[beacon]\nenabled = true\nsource = \"N0CALL-9\"\npath = [\"bad path\"]\n",
        ] {
            assert!(
                DaemonConfig::from_toml(text).is_err(),
                "beacon config should be rejected: {text:?}"
            );
        }
    }

    #[test]
    fn aprs_is_is_opt_in_and_validated() {
        let cfg = DaemonConfig::from_toml("").expect("empty config");
        assert!(!cfg.aprs_is.enabled);
        assert_eq!(cfg.aprs_is.server, "rotate.aprs2.net:14580");
        assert_eq!(cfg.aprs_is.passcode, -1);

        let cfg = DaemonConfig::from_toml(
            r#"
            [aprs_is]
            enabled = true
            server = "127.0.0.1:14580"
            callsign = "N0CALL-9"
            passcode = 12345
            filter = "t/m/100"
            dedupe_s = 45.0
            gate_messages = true
            gate_heard_s = 900.0
            "#,
        )
        .expect("APRS-IS config");
        assert!(cfg.aprs_is.gate_messages);
        assert_eq!(cfg.aprs_is.gate_heard_s, 900.0);
        let runtime = cfg.aprs_is.to_config().expect("valid APRS-IS config");
        assert_eq!(runtime.server, "127.0.0.1:14580");
        assert_eq!(runtime.login.display(), "N0CALL-9");
        assert_eq!(runtime.passcode, 12345);
        assert_eq!(runtime.filter, "t/m/100");
        assert_eq!(runtime.dedupe.as_secs(), 45);

        let missing = DaemonConfig::from_toml("[aprs_is]\nenabled = true\n");
        assert!(missing.is_err());
        for text in [
            "[aprs_is]\nenabled = true\ncallsign = \"bad call\"\n",
            "[aprs_is]\nenabled = true\ncallsign = \"N0CALL-9\"\npasscode = 40000\n",
            "[aprs_is]\nenabled = true\ncallsign = \"N0CALL-9\"\nserver = \"nohost\"\n",
            "[aprs_is]\nenabled = true\ncallsign = \"N0CALL-9\"\nfilter = \"bad\\nfilter\"\n",
            "[aprs_is]\nenabled = true\ncallsign = \"N0CALL-9\"\ndedupe_s = -1.0\n",
            "[aprs_is]\nenabled = true\ncallsign = \"N0CALL-9\"\ngate_heard_s = -1.0\n",
            "[aprs_is]\ngate_messages = true\n",
        ] {
            assert!(
                DaemonConfig::from_toml(text).is_err(),
                "APRS-IS config should be rejected: {text:?}"
            );
        }
    }

    #[test]
    fn aprs_is_alone_is_a_valid_daemon() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            [agw]
            enabled = false
            [aprs_is]
            enabled = true
            callsign = "N0CALL-9"
            "#,
        )
        .expect("APRS-IS-only daemon");
        assert!(cfg.aprs_is.enabled);
    }

    #[test]
    fn beacon_kind_supports_status_reports() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [beacon]
            enabled = true
            kind = "status"
            source = "N0CALL-9"
            comment = "Monitoring 144.390 FM"
            "#,
        )
        .expect("status beacon config");
        let runtime = cfg.beacon.to_beacon().expect("valid status beacon");
        assert_eq!(runtime.kind, crate::beacon::BeaconKind::Status);
        assert_eq!(runtime.info_field(), b">Monitoring 144.390 FM");

        let empty = DaemonConfig::from_toml(
            r#"
            [beacon]
            enabled = true
            kind = "status"
            source = "N0CALL-9"
            "#,
        );
        assert!(empty.is_err(), "empty status text must be rejected");

        let unknown = DaemonConfig::from_toml(
            r#"
            [beacon]
            enabled = true
            kind = "weather"
            source = "N0CALL-9"
            "#,
        );
        assert!(unknown.is_err(), "unknown beacon kind must be rejected");
    }

    #[test]
    fn beacon_kind_supports_object_reports() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [beacon]
            enabled = true
            kind = "object"
            source = "N0CALL-9"
            object_name = "REPEATER"
            object_live = false
            latitude = 43.0771
            longitude = -79.0757
            comment = "Test object"
            "#,
        )
        .expect("object beacon config");
        let runtime = cfg.beacon.to_beacon().expect("valid object beacon");
        assert_eq!(runtime.kind, crate::beacon::BeaconKind::Object);
        assert!(!runtime.object_live);
        assert!(runtime.info_field().starts_with(b";REPEATER _"));
        assert!(
            DaemonConfig::from_toml(
                "[beacon]\nenabled = true\nkind = \"object\"\nsource = \"N0CALL-9\"\n"
            )
            .is_err(),
            "object beacon without a name must fail"
        );
    }

    #[test]
    fn multiple_beacons_are_parsed_and_validated() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [beacon]
            enabled = true
            source = "N0CALL-9"
            latitude = 43.0771
            longitude = -79.0757
            comment = "position"

            [[beacons]]
            enabled = true
            kind = "status"
            source = "N0CALL-9"
            comment = "monitoring"
            every_s = 1800.0

            [[beacons]]
            enabled = false
            kind = "object"
            source = "N0CALL-9"
            "#,
        )
        .expect("multiple beacons config");
        assert!(cfg.beacon.enabled);
        assert_eq!(cfg.beacons.len(), 2);
        assert_eq!(cfg.beacons[0].every_s, 1800.0);
        let runtime = cfg.beacons[0].to_beacon().expect("status beacon");
        assert_eq!(runtime.kind, crate::beacon::BeaconKind::Status);

        let bad = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            [agw]
            enabled = false
            [[beacons]]
            enabled = true
            kind = "status"
            source = "N0CALL-9"
            "#,
        );
        assert!(bad.is_err(), "empty status beacon in [[beacons]] must fail");

        let beacons_only = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            [agw]
            enabled = false
            [[beacons]]
            enabled = true
            source = "N0CALL-9"
            latitude = 0.0
            longitude = 0.0
            "#,
        )
        .expect("beacons-only daemon");
        assert_eq!(beacons_only.beacons.len(), 1);
    }

    #[test]
    fn beacon_alone_is_a_valid_daemon() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            [agw]
            enabled = false
            [beacon]
            enabled = true
            source = "N0CALL-9"
            "#,
        )
        .expect("beacon-only daemon");
        assert!(cfg.beacon.enabled);
    }

    #[test]
    fn digipeater_alone_is_a_valid_daemon() {
        let cfg = DaemonConfig::from_toml(
            r#"
            [kiss]
            enabled = false
            [agw]
            enabled = false
            [digipeater]
            enabled = true
            callsign = "N0CALL-1"
            "#,
        )
        .expect("digipeater-only daemon");
        assert!(cfg.digipeater.enabled);
    }

    #[test]
    fn decode_aprs_flag_defaults_off_and_parses() {
        let cfg = DaemonConfig::from_toml("").expect("empty config");
        assert!(!cfg.decode.aprs);
        assert!(cfg.decode.from.is_none());
        assert!(cfg.decode.to.is_none());
        let cfg = DaemonConfig::from_toml(
            "[decode]\naprs = true\nfrom = \"N0CALL\"\nto = \"APRS-0\"\nvia = \"WIDE1\"\n",
        )
        .expect("aprs decode flag");
        assert!(cfg.decode.aprs);
        assert_eq!(cfg.decode.from.as_deref(), Some("N0CALL"));
        assert_eq!(cfg.decode.to.as_deref(), Some("APRS-0"));
        assert_eq!(cfg.decode.via.as_deref(), Some("WIDE1"));
        assert!(DaemonConfig::from_toml("[decode]\nfrom = \"bad call\"\n").is_err());
        assert!(DaemonConfig::from_toml("[decode]\nvia = \"bad call\"\n").is_err());
    }

    #[test]
    fn transmit_tones_are_optional() {
        let cfg = DaemonConfig::from_toml("").expect("empty config");
        assert!(cfg.transmit.mark.is_none());
        assert!(cfg.transmit.space.is_none());
        let cfg = DaemonConfig::from_toml("[transmit]\nmark = 1600.0\nspace = 1800.0\n")
            .expect("explicit tones");
        assert_eq!(cfg.transmit.mark, Some(1600.0));
        assert_eq!(cfg.transmit.space, Some(1800.0));
    }

    #[test]
    fn pt_lines_parse_case_insensitively_via_lowercase_names() {
        let cfg = DaemonConfig::from_toml("[transmit]\nptt_line = \"dtr\"\n").unwrap();
        assert_eq!(cfg.transmit.ptt_line, PttLineConfig::Dtr);
    }

    #[test]
    fn enormous_durations_are_rejected_without_panicking() {
        let aprs = "[aprs_is]\nenabled = true\ncallsign = \"N0CALL\"\ndedupe_s = 1e300\n";
        assert!(DaemonConfig::from_toml(aprs).is_err());
        let aprs_gate = "[aprs_is]\nenabled = true\ncallsign = \"N0CALL\"\ngate_heard_s = 1e300\n";
        assert!(DaemonConfig::from_toml(aprs_gate).is_err());
        let digi = "[digipeater]\nenabled = true\ncallsign = \"N0CALL-1\"\ndedupe_s = 1e300\n";
        assert!(DaemonConfig::from_toml(digi).is_err());
        let netrom = "[netrom]\nenabled = true\nnode_call = \"GB7AAA\"\nt1 = 1e300\n";
        assert!(DaemonConfig::from_toml(netrom).is_err());
        let agw = "[kiss]\nenabled = false\n[agw]\nfrack = 1e300\n";
        assert!(DaemonConfig::from_toml(agw).is_err());
        let tx = "[transmit]\ncsma_timeout = 1e300\n";
        assert!(DaemonConfig::from_toml(tx).is_err());
        let mm = "[multimode]\nenabled = true\nwindow_s = 1e300\n";
        assert!(DaemonConfig::from_toml(mm).is_err());
    }
}

/// Which protocol families to decode from the shared capture (`[multimode]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MultimodeMode {
    /// Every family.
    #[default]
    Auto,
    /// POCSAG pager traffic.
    Pocsag,
    /// FLEX pager traffic.
    Flex,
    /// ACARS.
    Acars,
    /// Digital voice.
    Dv,
}

/// Digital-voice modes selectable in `[multimode].dv_modes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MultimodeDvMode {
    /// DMR.
    Dmr,
    /// P25 Phase 1.
    P25,
    /// P25 Phase 2.
    P25p2,
    /// NXDN.
    Nxdn,
    /// D-STAR.
    Dstar,
    /// System Fusion.
    Fusion,
    /// M17.
    M17,
    /// dPMR.
    Dpmr,
}

/// Pager/ACARS/digital-voice monitoring over the same capture (`[multimode]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MultimodeDaemonConfig {
    /// Run the streaming multimode decoder alongside the AX.25 decoder.
    pub enabled: bool,
    /// Protocol family selection.
    pub mode: MultimodeMode,
    /// DV modes to try; empty means all.
    pub dv_modes: Vec<MultimodeDvMode>,
    /// P25 Phase 2 scrambler seed as `WACN:SYSID:NAC` (decimal or 0x hex).
    /// With a seed, decoded Phase 2 window payloads are descrambled.
    pub p25_seed: Option<String>,
    /// Symbol-timing phases per baud.
    pub phases: usize,
    /// POCSAG rates to try.
    pub pocsag_bauds: Vec<u32>,
    /// Sliding decode window, seconds.
    pub window_s: f64,
    /// Seconds between decode windows.
    pub hop_s: f64,
    /// Suppress identical events within this many seconds.
    pub dedupe_s: f64,
    /// Hold ACARS fragments this long to join blocks across windows.
    pub acars_hold_s: f64,
    /// Fixed squelch threshold in dBFS.
    pub squelch_dbfs: Option<f64>,
    /// Track the recent signal peak instead of a fixed threshold.
    pub squelch_auto: bool,
    /// Event output format.
    pub format: OutputFormat,
    /// Print absolute UTC timestamps.
    pub utc: bool,
    /// Print per-protocol counts on shutdown.
    pub stats: bool,
    /// Suppress event output (stats still print).
    pub quiet: bool,
    /// Write synthesized DV speech to this 8 kHz WAV.
    pub voice_out: Option<PathBuf>,
    /// Write events to this file instead of stdout (appended).
    pub output: Option<PathBuf>,
}

impl Default for MultimodeDaemonConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: MultimodeMode::Auto,
            dv_modes: Vec::new(),
            p25_seed: None,
            phases: 8,
            pocsag_bauds: vec![512, 1200, 2400],
            window_s: 3.0,
            hop_s: 1.0,
            dedupe_s: 6.0,
            acars_hold_s: 8.0,
            squelch_dbfs: None,
            squelch_auto: false,
            format: OutputFormat::Text,
            utc: false,
            stats: false,
            quiet: false,
            voice_out: None,
            output: None,
        }
    }
}
