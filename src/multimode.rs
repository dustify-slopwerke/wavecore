//! Shared multimode (POCSAG/FLEX/ACARS/DV) decoding and a streaming window
//! scheduler for live audio.
//!
//! The offline decoders operate on a complete recording.  Live monitoring
//! instead feeds a continuous sample stream in small blocks; [`StreamDecoder`]
//! keeps a sliding window of recent audio, decodes it at a fixed hop, offsets
//! event timestamps into the absolute stream timeline, and suppresses the
//! duplicates that overlapping windows inevitably produce.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::acars::{AcarsConfig, AcarsMessage, decode_acars, group_key, reassemble};
use crate::dv::{DvConfig, DvFrame, DvMode, DvState, decode_dv_with_state};
use crate::flex::{FlexConfig, FlexMessage, FlexState, decode_flex_with_state};
use crate::pocsag::{PocsagBaud, PocsagConfig, PocsagMessage, decode_pocsag};

/// A decoded event from any supported protocol family.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "protocol")]
pub enum MultimodeEvent {
    POCSAG(PocsagMessage),
    FLEX(FlexMessage),
    ACARS(AcarsMessage),
    DV(DvFrame),
}

impl MultimodeEvent {
    /// Event time in seconds from the start of the decoded audio.
    pub fn time_s(&self) -> f64 {
        match self {
            Self::POCSAG(m) => m.time_s,
            Self::FLEX(m) => m.time_s,
            Self::ACARS(m) => m.time_s,
            Self::DV(f) => f.time_s,
        }
    }

    /// Overwrite the event time, used to place window-relative events on the
    /// absolute stream timeline.
    pub fn set_time_s(&mut self, time_s: f64) {
        match self {
            Self::POCSAG(m) => m.time_s = time_s,
            Self::FLEX(m) => m.time_s = time_s,
            Self::ACARS(m) => m.time_s = time_s,
            Self::DV(f) => f.time_s = time_s,
        }
    }
}

/// Protocol families and demodulator options for a multimode decode.
#[derive(Clone, Debug)]
pub struct MultimodeConfig {
    /// Symbol-timing phases per baud.
    pub phases: usize,
    /// POCSAG bit rates to try.
    pub pocsag_bauds: Vec<PocsagBaud>,
    pub pocsag: bool,
    pub flex: bool,
    pub acars: bool,
    pub dv: bool,
    /// DV modes to try (empty = all).
    pub dv_modes: Vec<DvMode>,
    /// Include DV frames whose FEC failed.
    pub include_invalid: bool,
    /// P25 Phase 2 scrambler seed (WACN/SYSID/NAC), when known.
    pub p25p2_seed: Option<crate::dv::p25p2::P25p2Seed>,
}

/// Protocol state retained between streaming windows.
#[derive(Clone, Debug, Default)]
pub struct MultimodeState {
    pub dv: DvState,
    pub flex: FlexState,
}

impl Default for MultimodeConfig {
    fn default() -> Self {
        Self {
            phases: 8,
            pocsag_bauds: vec![PocsagBaud::B512, PocsagBaud::B1200, PocsagBaud::B2400],
            pocsag: true,
            flex: true,
            acars: true,
            dv: true,
            dv_modes: Vec::new(),
            include_invalid: false,
            p25p2_seed: None,
        }
    }
}

/// Decode every enabled protocol family from `samples`.
pub fn decode_multimode(
    samples: &[f32],
    sample_rate: f64,
    cfg: &MultimodeConfig,
) -> Vec<MultimodeEvent> {
    let mut state = MultimodeState::default();
    decode_multimode_with_state(samples, sample_rate, cfg, &mut state)
}

/// Decode every enabled protocol family, carrying protocol state across calls
/// so metadata and group enrolment seen in an earlier streaming window remain
/// active.
pub fn decode_multimode_with_state(
    samples: &[f32],
    sample_rate: f64,
    cfg: &MultimodeConfig,
    state: &mut MultimodeState,
) -> Vec<MultimodeEvent> {
    let phases = cfg.phases.clamp(1, 256);
    let mut events = Vec::new();

    if cfg.pocsag {
        let messages = decode_pocsag(
            samples,
            sample_rate,
            &PocsagConfig {
                phases,
                bauds: cfg.pocsag_bauds.clone(),
                ..PocsagConfig::default()
            },
        );
        events.extend(messages.into_iter().map(MultimodeEvent::POCSAG));
    }
    if cfg.flex {
        let messages = decode_flex_with_state(
            samples,
            sample_rate,
            &FlexConfig {
                phases,
                ..FlexConfig::default()
            },
            &mut state.flex,
        );
        events.extend(messages.into_iter().map(MultimodeEvent::FLEX));
    }
    if cfg.acars {
        let messages = decode_acars(
            samples,
            sample_rate,
            &AcarsConfig {
                phases,
                ..AcarsConfig::default()
            },
        );
        events.extend(messages.into_iter().map(MultimodeEvent::ACARS));
    }
    if cfg.dv {
        let frames = decode_dv_with_state(
            samples,
            sample_rate,
            &DvConfig {
                phases,
                include_invalid: cfg.include_invalid,
                modes: cfg.dv_modes.clone(),
                p25p2_seed: cfg.p25p2_seed,
            },
            &mut state.dv,
        );
        events.extend(frames.into_iter().map(MultimodeEvent::DV));
    }

    events
}

/// A stable identity for an event, independent of its timestamp.
///
/// Overlapping streaming windows decode the same burst several times with the
/// same payload but a shifted `time_s`; this key lets the stream decoder keep
/// only the first report.
pub fn event_key(event: &MultimodeEvent) -> String {
    let mut value = serde_json::to_value(event).expect("multimode event serialises");
    if let Some(object) = value.as_object_mut() {
        // Correction counts and polarity differ between windows that slice
        // the same burst at different edges; they do not identify the event.
        for field in ["time_s", "corrected_errors", "inverted", "parity_errors"] {
            object.remove(field);
        }
    }
    value.to_string()
}

/// How quiet windows are skipped.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Squelch {
    /// Decode every window.
    #[default]
    Off,
    /// Skip windows below this absolute RMS level in dBFS.
    Fixed(f64),
    /// Skip windows more than `margin_db` below the recent signal peak.  The
    /// peak decays slowly, so a continuous carrier keeps decoding and the
    /// gate re-opens automatically after a pause.
    Auto {
        /// Margin below the recent peak, in dB.
        margin_db: f64,
    },
}

impl Squelch {
    /// Decay rate of the auto-squelch peak estimate, in dB per second.
    const PEAK_DECAY_DB_PER_S: f64 = 1.0;
}

/// Streaming decode parameters.
#[derive(Clone, Debug)]
pub struct StreamConfig {
    pub decode: MultimodeConfig,
    /// Audio window decoded on each step, in seconds.
    pub window_s: f64,
    /// Seconds between decode windows.
    pub hop_s: f64,
    /// Suppress an identical event seen again within this many seconds.
    pub dedupe_s: f64,
    /// Hold ACARS fragments this long (seconds) to join blocks that fall in
    /// different windows.  Zero emits fragments immediately.
    pub acars_hold_s: f64,
    /// Quiet-window gate.
    pub squelch: Squelch,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            decode: MultimodeConfig::default(),
            window_s: 3.0,
            hop_s: 1.0,
            dedupe_s: 6.0,
            acars_hold_s: 8.0,
            squelch: Squelch::Off,
        }
    }
}

/// An event placed on the absolute stream timeline.
#[derive(Clone, Debug, Serialize)]
pub struct TimedEvent {
    pub time_s: f64,
    pub event: MultimodeEvent,
}

/// Maximum sync-time difference for two DV reports of the same frame type to
/// be considered one burst.  Each value stays below the mode's frame spacing.
fn dv_merge_window(mode: DvMode) -> f64 {
    match mode {
        // DV frames are 20 ms apart.
        DvMode::DStar => 0.008,
        // Voice bursts recur every 30-60 ms.
        DvMode::Dmr => 0.020,
        // Stream frames are 40 ms apart.
        DvMode::M17 => 0.015,
        // Frames are 80 ms apart.
        DvMode::Nxdn => 0.035,
        // Fusion frames are about 100 ms apart.
        DvMode::Fusion => 0.040,
        // An LDU spans 180 ms.
        DvMode::P25Phase1 => 0.050,
        // dPMR frames are 160 ms apart.
        DvMode::Dpmr => 0.060,
        // Phase 2 syncs recur every 30 or 90 ms; a window is 120 ms.
        DvMode::P25Phase2 => 0.015,
    }
}

/// Window RMS in dBFS (`-inf` for digital silence).
fn rms_dbfs(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mean_square = samples
        .iter()
        .map(|sample| f64::from(*sample) * f64::from(*sample))
        .sum::<f64>()
        / samples.len() as f64;
    if mean_square <= 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * mean_square.log10()
    }
}

/// Format one event as a single text line (without a trailing newline).
///
/// `timestamp` is prepended verbatim, so callers can supply relative seconds,
/// an absolute UTC time, or anything else.  Shared by the `multimode` binary
/// and the combined daemon.
pub fn format_text(event: &MultimodeEvent, timestamp: &str) -> String {
    match event {
        MultimodeEvent::POCSAG(m) => format!(
            "{}\tPOCSAG {}\taddr={} func={}{}{}{}",
            timestamp,
            m.baud,
            m.address,
            m.function,
            m.alphanumeric
                .as_deref()
                .map(|s| format!(" alpha={s:?}"))
                .unwrap_or_default(),
            m.numeric
                .as_deref()
                .map(|s| format!(" numeric={s:?}"))
                .unwrap_or_default(),
            if m.tone_only { " tone" } else { "" },
        ),
        MultimodeEvent::FLEX(m) => format!(
            "{}\tFLEX {}/{}\tcapcode={} {}={:?}",
            timestamp,
            m.baud,
            m.levels,
            m.capcode,
            match m.kind {
                crate::flex::FlexPageKind::Numeric => "numeric",
                crate::flex::FlexPageKind::Alphanumeric => "alpha",
                crate::flex::FlexPageKind::Tone => "tone",
                _ => "page",
            },
            m.text,
        ),
        MultimodeEvent::ACARS(m) => {
            let mut fields = String::new();
            if let Some(station) = m.station.as_deref() {
                fields.push_str(&format!(" sta={station}"));
            }
            for (label, value) in [
                ("out", &m.out_time),
                ("off", &m.off_time),
                ("on", &m.on_time),
                ("in", &m.in_time),
                ("eta", &m.eta),
            ] {
                if let Some(value) = value.as_deref() {
                    fields.push_str(&format!(" {label}={value}"));
                }
            }
            format!(
                "{}\tACARS\tmode={} addr={} label={} id={} dir={} crc={}{}{}{}{}{} {:?}",
                timestamp,
                m.mode,
                m.address,
                m.label,
                m.block_id,
                if m.downlink { "down" } else { "up" },
                if m.crc_ok { "ok" } else { "bad" },
                m.message_number
                    .as_deref()
                    .map(|value| format!(" msgno={value}"))
                    .unwrap_or_default(),
                m.flight_id
                    .as_deref()
                    .map(|value| format!(" fid={value}"))
                    .unwrap_or_default(),
                if m.more_fragments { " more" } else { "" },
                if m.reassembled {
                    format!(" frags={}", m.fragments)
                } else {
                    String::new()
                },
                fields,
                m.text,
            )
        }
        MultimodeEvent::DV(f) => {
            let mut fields = String::new();
            if let (Some(lat), Some(lon)) = (f.metadata.latitude, f.metadata.longitude) {
                fields.push_str(&format!(" gnss={lat:.6},{lon:.6}"));
            }
            if let Some(altitude) = f.metadata.altitude_m {
                fields.push_str(&format!(" alt={altitude:.1}m"));
            }
            if let Some(speed) = f.metadata.speed_kmh {
                fields.push_str(&format!(" speed={speed:.1}km/h"));
            }
            if let Some(bearing) = f.metadata.bearing_deg {
                fields.push_str(&format!(" brg={bearing}"));
            }
            format!(
                "{}\t{}\t{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
                timestamp,
                f.mode.as_str(),
                f.frame_type,
                f.metadata
                    .source
                    .as_deref()
                    .map(|s| format!(" src={s}"))
                    .unwrap_or_default(),
                f.metadata
                    .destination
                    .as_deref()
                    .map(|s| format!(" dst={s}"))
                    .unwrap_or_default(),
                f.metadata
                    .repeater1
                    .as_deref()
                    .map(|s| format!(" rpt1={s}"))
                    .unwrap_or_default(),
                f.metadata
                    .repeater2
                    .as_deref()
                    .map(|s| format!(" rpt2={s}"))
                    .unwrap_or_default(),
                f.metadata
                    .source_id
                    .map(|v| format!(" src_id={v}"))
                    .unwrap_or_default(),
                f.metadata
                    .talkgroup
                    .map(|v| format!(" tg={v}"))
                    .unwrap_or_default(),
                f.metadata
                    .channel
                    .map(|v| format!(" ch=0x{v:04X}"))
                    .unwrap_or_default(),
                f.metadata
                    .wacn
                    .map(|v| format!(" wacn=0x{v:05X}"))
                    .unwrap_or_default(),
                f.metadata
                    .system_id
                    .map(|v| format!(" sysid=0x{v:03X}"))
                    .unwrap_or_default(),
                f.metadata
                    .rfss_id
                    .map(|v| format!(" rfss={v}"))
                    .unwrap_or_default(),
                f.metadata
                    .site_id
                    .map(|v| format!(" site={v}"))
                    .unwrap_or_default(),
                f.metadata
                    .lra
                    .map(|v| format!(" lra=0x{v:02X}"))
                    .unwrap_or_default(),
                f.metadata
                    .frequency_hz
                    .map(|v| format!(" freq={:.6}MHz", v as f64 / 1e6))
                    .unwrap_or_default(),
                f.metadata
                    .uplink_hz
                    .map(|v| format!(" uplink={:.6}MHz", v as f64 / 1e6))
                    .unwrap_or_default(),
                f.metadata
                    .message_indicator
                    .as_deref()
                    .map(|mi| format!(" mi={mi}"))
                    .unwrap_or_default(),
                f.metadata
                    .text_message
                    .as_deref()
                    .map(|text| format!(" text=\"{text}\""))
                    .unwrap_or_default(),
                f.metadata
                    .source_alias
                    .as_deref()
                    .map(|alias| format!(" alias=\"{alias}\""))
                    .unwrap_or_default(),
                fields,
                f.metadata
                    .slow_data
                    .as_deref()
                    .map(|s| format!("\t{s}"))
                    .unwrap_or_default(),
            )
        }
    }
}

/// A pending ACARS fragment, kept across windows until its group completes
/// or the hold time expires.
struct PendingAcars {
    key: String,
    group: Option<String>,
    message: AcarsMessage,
    first_seen: f64,
}

/// Joins ACARS fragments that fall in different streaming windows.
///
/// Complete groups are emitted as soon as the final block arrives; lone or
/// gapped fragments are emitted once their hold time expires, matching the
/// offline decoder's output apart from the added latency.
struct AcarsAssembler {
    hold_s: f64,
    pending: Vec<PendingAcars>,
}

impl AcarsAssembler {
    fn new(hold_s: f64) -> Self {
        Self {
            hold_s: hold_s.max(0.0),
            pending: Vec::new(),
        }
    }

    fn push(&mut self, message: AcarsMessage, absolute: f64, now: f64) -> Vec<AcarsMessage> {
        let mut out = Vec::new();
        if message.reassembled {
            // A window may already contain the whole group; drop any older
            // pending blocks from the same group so they cannot print twice.
            if let Some(group) = group_key(&message) {
                self.pending
                    .retain(|pending| pending.group.as_deref() != Some(group.as_str()));
            }
            out.push(message);
        } else {
            let key = event_key(&MultimodeEvent::ACARS(message.clone()));
            // A retransmitted block is not a new sequence element; keep the
            // first copy so the assembled order stays contiguous.
            if !self.pending.iter().any(|pending| pending.key == key) {
                self.pending.push(PendingAcars {
                    key,
                    group: group_key(&message),
                    message,
                    first_seen: absolute,
                });
            }
        }
        out.extend(self.assemble());
        out.extend(self.expire(now));
        out
    }

    fn assemble(&mut self) -> Vec<AcarsMessage> {
        if self.pending.len() < 2 {
            return Vec::new();
        }
        let inputs: Vec<AcarsMessage> = self
            .pending
            .iter()
            .map(|pending| pending.message.clone())
            .collect();
        let result = reassemble(inputs);
        let leftover: std::collections::HashSet<String> = result
            .iter()
            .filter(|message| !message.reassembled)
            .map(|message| event_key(&MultimodeEvent::ACARS(message.clone())))
            .collect();
        let mut assembled: Vec<AcarsMessage> = result
            .into_iter()
            .filter(|message| message.reassembled)
            .collect();
        if !assembled.is_empty() {
            self.pending
                .retain(|pending| leftover.contains(&pending.key));
        }
        assembled.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        assembled
    }

    fn expire(&mut self, now: f64) -> Vec<AcarsMessage> {
        let mut out = Vec::new();
        let mut index = 0;
        while index < self.pending.len() {
            if self.pending[index].first_seen + self.hold_s <= now {
                out.push(self.pending.remove(index).message);
            } else {
                index += 1;
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<AcarsMessage> {
        self.pending
            .drain(..)
            .map(|pending| pending.message)
            .collect()
    }
}

/// Sliding-window streaming decoder.
///
/// Feed mono samples in arbitrary block sizes with [`push`](Self::push).  A
/// window is decoded as soon as enough audio has arrived, so the returned
/// events normally lag the input by one window length.
pub struct StreamDecoder {
    cfg: StreamConfig,
    rate: f64,
    window_samples: usize,
    hop_samples: usize,
    buffer: Vec<f32>,
    /// Absolute stream position (samples) of `buffer[0]`.
    buffer_start: usize,
    /// Total samples received so far.
    received: usize,
    /// Absolute sample index at which the next window ends.
    next_window_end: usize,
    /// Absolute sample index at which the most recent window ended.
    last_window_end: usize,
    windows_decoded: usize,
    windows_skipped: usize,
    seen: HashMap<String, f64>,
    /// Protocol state carried between windows (D-STAR/P25/DMR metadata, FLEX
    /// group enrolment and fragments).
    state: MultimodeState,
    /// Recent absolute times per (mode, frame type) for DV proximity dedupe,
    /// which ignores payload differences caused by window edges.
    dv_seen: HashMap<(DvMode, String), Vec<f64>>,
    acars: AcarsAssembler,
    /// Recent signal peak for the auto squelch, in dBFS.
    peak_db: Option<f64>,
    /// Stream time at the end of the previous window.
    last_window_end_s: f64,
}

impl StreamDecoder {
    pub fn new(sample_rate: f64, cfg: StreamConfig) -> Self {
        let rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let window_s = if cfg.window_s.is_finite() && cfg.window_s > 0.0 {
            cfg.window_s
        } else {
            3.0
        };
        let hop_s = if cfg.hop_s.is_finite() && cfg.hop_s > 0.0 {
            cfg.hop_s.min(window_s)
        } else {
            window_s
        };
        let window_samples = ((window_s * rate).round() as usize).max(1);
        let hop_samples = ((hop_s * rate).round() as usize).clamp(1, window_samples);
        Self {
            cfg: StreamConfig {
                window_s,
                hop_s,
                ..cfg
            },
            rate,
            window_samples,
            hop_samples,
            buffer: Vec::new(),
            buffer_start: 0,
            received: 0,
            next_window_end: window_samples,
            last_window_end: 0,
            windows_decoded: 0,
            windows_skipped: 0,
            seen: HashMap::new(),
            state: MultimodeState::default(),
            dv_seen: HashMap::new(),
            acars: AcarsAssembler::new(cfg.acars_hold_s),
            peak_db: None,
            last_window_end_s: 0.0,
        }
    }

    /// Number of windows decoded so far.
    pub fn windows_decoded(&self) -> usize {
        self.windows_decoded
    }

    /// Number of windows skipped by the squelch.
    pub fn windows_skipped(&self) -> usize {
        self.windows_skipped
    }

    /// Seconds of audio buffered but not yet covered by a decoded window.
    pub fn buffered_seconds(&self) -> f64 {
        self.buffer.len() as f64 / self.rate
    }

    /// Add mono samples and return any events from windows that became ready.
    pub fn push(&mut self, samples: &[f32]) -> Vec<TimedEvent> {
        if samples.is_empty() {
            return Vec::new();
        }
        self.buffer.extend_from_slice(samples);
        self.received += samples.len();

        let mut out = Vec::new();
        while self.received >= self.next_window_end {
            let end = self.next_window_end;
            self.decode_ending_at(end, &mut out);
            self.next_window_end = self.next_window_end.saturating_add(self.hop_samples);
            self.trim();
        }

        if self.seen.len() > 4096 {
            let horizon = self.received as f64 / self.rate;
            self.seen
                .retain(|_, last| horizon - *last <= self.cfg.dedupe_s * 2.0);
        }

        out
    }

    /// Decode any audio received since the last window, even if it is shorter
    /// than a full window.  Call this when the input ends or capture stops so
    /// the final partial window is not lost.
    pub fn flush(&mut self) -> Vec<TimedEvent> {
        let mut out = Vec::new();
        if self.received > self.last_window_end {
            let end = self.received;
            self.decode_ending_at(end, &mut out);
        }
        for message in self.acars.finish() {
            out.push(TimedEvent {
                time_s: message.time_s,
                event: MultimodeEvent::ACARS(message),
            });
        }
        out
    }

    /// Overlapping windows decode the same DV burst with slightly different
    /// payload bytes and sync estimates (filter transients at the slice
    /// edges).  Treat the same mode and frame type as one burst when it lands
    /// within a mode-specific window that is shorter than that mode's frame
    /// spacing.
    fn duplicate_dv(&mut self, frame: &DvFrame, absolute: f64) -> bool {
        let key = (frame.mode, frame.frame_type.clone());
        let merge = dv_merge_window(frame.mode);
        let times = self.dv_seen.entry(key).or_default();
        // Keep a history at least as long as the window re-decodes: a past
        // burst is revisited in later windows while newer same-type bursts
        // are also being processed.
        let keep = self.cfg.window_s + self.cfg.hop_s + 1.0;
        times.retain(|seen| (absolute - *seen).abs() <= keep);
        if times.iter().any(|seen| (absolute - *seen).abs() < merge) {
            return true;
        }
        times.push(absolute);
        if self.dv_seen.len() > 4096 {
            let horizon = self.received as f64 / self.rate;
            self.dv_seen
                .retain(|_, times| times.iter().any(|seen| horizon - *seen <= 60.0));
        }
        false
    }

    fn decode_ending_at(&mut self, end: usize, out: &mut Vec<TimedEvent>) {
        let window_start = end.saturating_sub(self.window_samples);
        let from = window_start.saturating_sub(self.buffer_start);
        let to = end.saturating_sub(self.buffer_start);
        if to > self.buffer.len() {
            // The buffer was trimmed too aggressively; skip this window.
            self.last_window_end = end;
            return;
        }
        let window = &self.buffer[from.min(to)..to];
        let now = self.received as f64 / self.rate;
        let window_end_s = end as f64 / self.rate;
        let level_db = rms_dbfs(window);
        // Track the recent peak for the auto gate.  It falls at a fixed rate
        // so a long continuous carrier keeps decoding, while a pause lets the
        // gate close and later re-open.
        let elapsed = (window_end_s - self.last_window_end_s).max(0.0);
        self.peak_db = Some(match self.peak_db {
            Some(peak) => (peak - Squelch::PEAK_DECAY_DB_PER_S * elapsed).max(level_db),
            None => level_db,
        });
        self.last_window_end_s = window_end_s;
        let skip = match self.cfg.squelch {
            Squelch::Off => false,
            Squelch::Fixed(threshold) => level_db < threshold,
            Squelch::Auto { margin_db } => {
                self.peak_db.is_some_and(|peak| level_db < peak - margin_db)
            }
        };
        if skip {
            self.windows_skipped += 1;
            self.last_window_end = end;
            // Timeouts still advance while the channel is quiet.
            self.expire_acars(now, out);
            return;
        }
        let mut events =
            decode_multimode_with_state(window, self.rate, &self.cfg.decode, &mut self.state);
        // Demodulator phases can report events out of time order; sort so
        // dedupe sees duplicates of a burst next to each other and output
        // stays chronological.
        events.sort_by(|a, b| a.time_s().total_cmp(&b.time_s()));
        self.windows_decoded += 1;
        self.last_window_end = end;

        let start_s = window_start as f64 / self.rate;
        for mut event in events {
            let absolute = start_s + event.time_s();
            if let MultimodeEvent::DV(frame) = &event
                && self.duplicate_dv(frame, absolute)
            {
                continue;
            }
            let key = event_key(&event);
            if let Some(previous) = self.seen.get(&key)
                && absolute - *previous < self.cfg.dedupe_s
            {
                continue;
            }
            self.seen.insert(key, absolute);
            event.set_time_s(absolute);
            match event {
                MultimodeEvent::ACARS(message) if self.cfg.acars_hold_s > 0.0 => {
                    for message in self.acars.push(message, absolute, now) {
                        out.push(TimedEvent {
                            time_s: message.time_s,
                            event: MultimodeEvent::ACARS(message),
                        });
                    }
                }
                event => out.push(TimedEvent {
                    time_s: absolute,
                    event,
                }),
            }
        }
        self.expire_acars(now, out);
    }

    fn expire_acars(&mut self, now: f64, out: &mut Vec<TimedEvent>) {
        for message in self.acars.expire(now) {
            out.push(TimedEvent {
                time_s: message.time_s,
                event: MultimodeEvent::ACARS(message),
            });
        }
    }

    fn trim(&mut self) {
        // Keep one window plus one hop so the next decode has its full slice.
        let keep_from = self
            .received
            .saturating_sub(self.window_samples + self.hop_samples);
        if keep_from <= self.buffer_start {
            return;
        }
        let drop = keep_from - self.buffer_start;
        if drop >= self.buffer.len() {
            self.buffer.clear();
            self.buffer_start = keep_from;
        } else {
            self.buffer.drain(..drop);
            self.buffer_start = keep_from;
        }
    }
}

/// Decode DV voice frames into 8 kHz speech samples.
///
/// Shared by the WAV writer below and by live monitoring, which mixes the
/// samples into the sound-card output.  Codec libraries are loaded lazily on
/// the first frame of each kind; an absent library is an error, not a panic.
#[derive(Default)]
pub struct VoiceDecoder {
    mbelib: Option<crate::vocoder::MbelibVocoder>,
    codec2: Option<crate::codec2::Codec2Vocoder>,
    codec2_1600: Option<crate::codec2::Codec2Vocoder>,
}

impl VoiceDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    fn mbelib(&mut self) -> Result<&mut crate::vocoder::MbelibVocoder> {
        use crate::vocoder::{MbelibVocoder, PATENT_NOTICE};
        if self.mbelib.is_none() {
            self.mbelib = Some(MbelibVocoder::load().with_context(|| {
                format!("loading mbelib for voice decoding\n\n{PATENT_NOTICE}")
            })?);
        }
        Ok(self.mbelib.as_mut().expect("mbelib loaded"))
    }

    /// Decode the speech carried by one DV frame (empty when the frame has
    /// none, for example a data or encrypted burst).
    pub fn decode(&mut self, frame: &DvFrame) -> Result<Vec<i16>> {
        use crate::codec2::Codec2Vocoder;
        use crate::dv::{dmr, dpmr, fusion, m17, nxdn, p25, p25p2};
        use crate::vocoder::MbeCodec;

        let mut out = Vec::new();

        if frame.mode == DvMode::M17 {
            if frame.frame_type.contains("voice+data") {
                let Some((speech, _data)) = m17::voice_data_codewords(&frame.payload) else {
                    return Ok(out);
                };
                if self.codec2_1600.is_none() {
                    self.codec2_1600 = Some(
                        Codec2Vocoder::load_1600()
                            .context("loading libcodec2 (1600) for voice decoding")?,
                    );
                }
                out.extend(
                    self.codec2_1600
                        .as_mut()
                        .expect("codec2 1600 loaded")
                        .decode(&speech)?,
                );
                return Ok(out);
            }
            if !frame.frame_type.contains("voice") {
                return Ok(out);
            }
            let Some(pairs) = m17::voice_codewords(&frame.payload) else {
                return Ok(out);
            };
            if self.codec2.is_none() {
                self.codec2 =
                    Some(Codec2Vocoder::load().context("loading libcodec2 for voice decoding")?);
            }
            for pair in pairs {
                out.extend(self.codec2.as_mut().expect("codec2 loaded").decode(&pair)?);
            }
            return Ok(out);
        }

        if frame.mode == DvMode::P25Phase2 {
            if !frame.frame_type.contains("voice") {
                return Ok(out);
            }
            let Some(codewords) = p25p2::voice_codewords(&frame.payload) else {
                return Ok(out);
            };
            for codeword in codewords {
                out.extend(self.mbelib()?.decode_p25p2_voice(&codeword)?.samples);
            }
            return Ok(out);
        }

        if frame.mode == DvMode::DStar {
            if frame.frame_type != "DV data" || frame.payload.len() < 9 {
                return Ok(out);
            }
            let decoded = self.mbelib()?.decode_dstar_payload(&frame.payload)?;
            out = decoded.samples;
            return Ok(out);
        }

        if frame.mode == DvMode::P25Phase1 {
            if !frame.frame_type.contains("LDU") || frame.metadata.encrypted == Some(true) {
                return Ok(out);
            }
            let Some(codewords) = p25::voice_codewords(&frame.payload) else {
                return Ok(out);
            };
            for codeword in codewords {
                let decoded = self.mbelib()?.decode_p25_voice(&codeword)?;
                out.extend(decoded.samples);
            }
            return Ok(out);
        }

        // System Fusion V/D mode 2 carries 49-bit AMBE+2 frames directly.
        if frame.mode == DvMode::Fusion && frame.frame_type.contains("DT=2") {
            let Some(codewords) = fusion::voice_codewords_vd2(&frame.payload) else {
                return Ok(out);
            };
            for codeword in codewords {
                let decoded = self
                    .mbelib()?
                    .decode_bits(MbeCodec::Ambe3600x2450, &codeword)?;
                out.extend(decoded.samples);
            }
            return Ok(out);
        }

        let codewords: Vec<[bool; 72]> = match frame.mode {
            DvMode::Dmr => dmr::voice_codewords(&frame.payload)
                .map(|c| c.to_vec())
                .unwrap_or_default(),
            DvMode::Nxdn => nxdn::voice_codewords(&frame.payload)
                .map(|c| c.to_vec())
                .unwrap_or_default(),
            DvMode::Fusion if frame.frame_type.starts_with("communications") => {
                fusion::voice_codewords(&frame.payload)
                    .map(|c| c.to_vec())
                    .unwrap_or_default()
            }
            DvMode::Dpmr
                if frame.frame_type.starts_with("voice")
                    && frame.metadata.encrypted != Some(true) =>
            {
                dpmr::voice_codewords(&frame.payload)
                    .map(|c| c.to_vec())
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        for codeword in codewords {
            let decoded = match frame.mode {
                DvMode::Dmr => self.mbelib()?.decode_dmr_voice(&codeword)?,
                DvMode::Nxdn => self.mbelib()?.decode_nxdn_voice(&codeword)?,
                DvMode::Fusion => self.mbelib()?.decode_fusion_voice(&codeword)?,
                DvMode::Dpmr => self.mbelib()?.decode_dpmr_voice(&codeword)?,
                _ => continue,
            };
            out.extend(decoded.samples);
        }
        Ok(out)
    }
}

/// Incrementally synthesize decoded DV voice into an 8 kHz WAV.
///
/// Used for both offline files (push all events, then `finish`) and live
/// capture (push each deduped event as it arrives).
pub struct VoiceWriter {
    path: PathBuf,
    writer: hound::WavWriter<std::io::BufWriter<std::fs::File>>,
    decoder: VoiceDecoder,
    frames: usize,
    samples: usize,
}

impl VoiceWriter {
    /// Create the output WAV.
    pub fn create(path: &std::path::Path) -> Result<Self> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: crate::vocoder::SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        Ok(Self {
            path: path.to_path_buf(),
            writer: hound::WavWriter::create(path, spec)?,
            decoder: VoiceDecoder::new(),
            frames: 0,
            samples: 0,
        })
    }

    fn write_samples(&mut self, samples: &[i16]) -> Result<()> {
        for &sample in samples {
            self.writer.write_sample(sample)?;
        }
        self.samples += samples.len();
        Ok(())
    }

    /// Append externally synthesized 8 kHz speech samples directly to the file.
    pub fn push_samples(&mut self, samples: &[i16]) -> Result<()> {
        if !samples.is_empty() {
            self.write_samples(samples)?;
            self.frames += 1;
        }
        Ok(())
    }

    /// Append speech carried by one event, if any.
    pub fn push(&mut self, event: &MultimodeEvent) -> Result<()> {
        let MultimodeEvent::DV(frame) = event else {
            return Ok(());
        };
        let samples = self.decoder.decode(frame)?;
        if !samples.is_empty() {
            self.write_samples(&samples)?;
            self.frames += 1;
        }
        Ok(())
    }

    /// Finalize the WAV and report the number of voice frames written.
    pub fn finish(self, quiet: bool) -> Result<()> {
        let path = self.path;
        self.writer.finalize()?;
        if !quiet {
            eprintln!(
                "wrote {} voice frames ({} samples) to {}",
                self.frames,
                self.samples,
                path.display()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pocsag::{
        POCSAG_IDLE, batch_bits, encode_address_codeword, encode_message_codeword,
    };

    #[test]
    fn voice_writer_push_samples_writes_wav() {
        let path =
            std::env::temp_dir().join(format!("wavecore-freedv-voice-{}.wav", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut writer = VoiceWriter::create(&path).expect("create voice writer");
        writer
            .push_samples(&[100i16, -100, 200, -200])
            .expect("push samples");
        writer.finish(true).expect("finish wav");
        let bytes = std::fs::read(&path).expect("read wav");
        assert!(bytes.len() > 44);
        assert_eq!(&bytes[..4], b"RIFF");
        let _ = std::fs::remove_file(&path);
    }

    fn synth_pocsag(baud: f64, sample_rate: f64, bits: &[u8]) -> Vec<f32> {
        let sps = (sample_rate / baud).round() as usize;
        let mut out = Vec::new();
        for &bit in bits {
            let level = if bit != 0 { 1.0f32 } else { -1.0 };
            out.extend(std::iter::repeat_n(level, sps));
        }
        out
    }

    /// "TEST" + ETX in frame 2, capcode 1234, function 3.
    fn test_page_audio(sample_rate: f64) -> Vec<f32> {
        let payload_chars = [b'T', b'E', b'S', b'T', 0x03];
        let mut payload_bits = Vec::new();
        for ch in payload_chars {
            for i in 0..7 {
                payload_bits.push((ch >> i) & 1);
            }
        }
        while payload_bits.len() % 20 != 0 {
            payload_bits.push(0);
        }
        let mut words = [POCSAG_IDLE; 16];
        let addr_slot = (1234 & 7) as usize * 2;
        words[addr_slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
        for (i, chunk) in payload_bits.chunks(20).enumerate() {
            let mut v = 0u32;
            for &b in chunk {
                v = (v << 1) | u32::from(b);
            }
            words[addr_slot + 1 + i] = encode_message_codeword(v);
        }
        let mut bits = vec![0u8; 64];
        for (i, bit) in bits.iter_mut().enumerate() {
            *bit = (i % 2) as u8;
        }
        bits.extend(batch_bits(&words));
        synth_pocsag(1200.0, sample_rate, &bits)
    }

    #[test]
    fn event_key_ignores_time() {
        let page = PocsagMessage {
            time_s: 1.0,
            baud: 1200,
            address: 1234,
            function: 3,
            numeric: None,
            alphanumeric: Some("TEST".into()),
            data_bits: Vec::new(),
            corrected_errors: 0,
            inverted: false,
            tone_only: false,
        };
        let mut later = page.clone();
        later.time_s = 9.5;
        assert_eq!(
            event_key(&MultimodeEvent::POCSAG(page.clone())),
            event_key(&MultimodeEvent::POCSAG(later))
        );
        let mut repaired = page.clone();
        repaired.corrected_errors = 4;
        repaired.inverted = true;
        assert_eq!(
            event_key(&MultimodeEvent::POCSAG(page.clone())),
            event_key(&MultimodeEvent::POCSAG(repaired)),
            "correction counts and polarity must not split an event"
        );
        let mut other = page;
        other.address = 4321;
        assert_ne!(
            event_key(&MultimodeEvent::POCSAG(PocsagMessage {
                time_s: 1.0,
                baud: 1200,
                address: 1234,
                function: 3,
                numeric: None,
                alphanumeric: Some("TEST".into()),
                data_bits: Vec::new(),
                corrected_errors: 0,
                inverted: false,
                tone_only: false,
            })),
            event_key(&MultimodeEvent::POCSAG(other))
        );
    }

    #[test]
    fn stream_windows_follow_hop() {
        let cfg = StreamConfig {
            decode: MultimodeConfig {
                pocsag: false,
                flex: false,
                acars: false,
                dv: false,
                ..MultimodeConfig::default()
            },
            window_s: 1.0,
            hop_s: 0.5,
            dedupe_s: 6.0,
            acars_hold_s: 0.0,
            squelch: Squelch::Off,
        };
        let mut stream = StreamDecoder::new(8000.0, cfg);
        let block = vec![0.0f32; 2000]; // 0.25 s
        for _ in 0..12 {
            assert!(stream.push(&block).is_empty());
        }
        // Windows end at 1.0, 1.5, 2.0, 2.5 and 3.0 s.
        assert_eq!(stream.windows_decoded(), 5);
        assert!(stream.buffered_seconds() <= 1.5);
    }

    #[test]
    fn flush_decodes_short_tail() {
        let sample_rate = 48_000.0;
        let page = test_page_audio(sample_rate);
        let mut audio = vec![0.0f32; (0.2 * sample_rate) as usize];
        audio.extend_from_slice(&page);
        audio.resize((0.9 * sample_rate) as usize, 0.0);

        let cfg = StreamConfig {
            decode: MultimodeConfig {
                flex: false,
                acars: false,
                dv: false,
                phases: 8,
                ..MultimodeConfig::default()
            },
            window_s: 2.0,
            hop_s: 0.5,
            dedupe_s: 6.0,
            acars_hold_s: 0.0,
            squelch: Squelch::Off,
        };
        let mut stream = StreamDecoder::new(sample_rate, cfg);
        assert!(
            stream.push(&audio).is_empty(),
            "shorter than one window, so push decodes nothing"
        );
        let flushed = stream.flush();
        assert_eq!(
            flushed.len(),
            1,
            "flush should decode the tail: {flushed:?}"
        );
        assert!(
            (0.15..0.4).contains(&flushed[0].time_s),
            "page time {} not near 0.2 s",
            flushed[0].time_s
        );
        assert!(stream.flush().is_empty(), "second flush has nothing new");
    }

    #[test]
    fn stream_decodes_page_once() {
        let sample_rate = 48_000.0;
        let page = test_page_audio(sample_rate);
        // 0.5 s of quiet, the page (~0.5 s), then 2 s of quiet.
        let mut audio = vec![0.0f32; (0.5 * sample_rate) as usize];
        audio.extend_from_slice(&page);
        audio.resize((3.0 * sample_rate) as usize, 0.0);

        let cfg = StreamConfig {
            decode: MultimodeConfig {
                flex: false,
                acars: false,
                dv: false,
                phases: 8,
                ..MultimodeConfig::default()
            },
            window_s: 2.0,
            hop_s: 0.5,
            dedupe_s: 6.0,
            acars_hold_s: 0.0,
            squelch: Squelch::Off,
        };
        let mut stream = StreamDecoder::new(sample_rate, cfg);
        let mut events = Vec::new();
        let block = (0.25 * sample_rate) as usize;
        for chunk in audio.chunks(block) {
            events.extend(stream.push(chunk));
        }

        assert_eq!(events.len(), 1, "expected one deduped page: {events:?}");
        let TimedEvent { time_s, event } = &events[0];
        match event {
            MultimodeEvent::POCSAG(m) => {
                assert_eq!(m.address, 1234);
                assert_eq!(m.alphanumeric.as_deref(), Some("TEST"));
            }
            other => panic!("unexpected event: {other:?}"),
        }
        // The page begins at 0.5 s; the address codeword starts after the
        // 64-bit preamble, 32-bit sync and four earlier codeword slots.
        assert!(
            (0.60..0.75).contains(time_s),
            "page address time {time_s} not near 0.6867 s"
        );
    }
    fn acars_fragment(
        block: char,
        sequence: char,
        more: bool,
        text: &str,
        time_s: f64,
    ) -> AcarsMessage {
        AcarsMessage {
            time_s,
            mode: '2',
            address: "N12345".into(),
            ack: '\x15',
            label: "H1".into(),
            block_id: block,
            downlink: true,
            message_number: Some(format!("M01{sequence}")),
            flight_id: Some("UA1234".into()),
            more_fragments: more,
            reassembled: false,
            fragments: 0,
            station: None,
            out_time: None,
            off_time: None,
            on_time: None,
            in_time: None,
            eta: None,
            text: text.into(),
            crc_ok: true,
            parity_errors: 0,
            raw: Vec::new(),
        }
    }

    #[test]
    fn acars_assembler_joins_across_pushes() {
        let mut assembler = AcarsAssembler::new(8.0);
        let first = acars_fragment('1', 'A', true, "HELLO ", 1.0);
        let second = acars_fragment('2', 'B', false, "WORLD", 2.0);
        assert!(assembler.push(first, 1.0, 1.0).is_empty());
        let out = assembler.push(second, 2.0, 2.0);
        assert_eq!(out.len(), 1, "expected one reassembled message: {out:?}");
        assert!(out[0].reassembled);
        assert_eq!(out[0].text, "HELLO WORLD");
        assert_eq!(out[0].fragments, 2);
        assert!(assembler.finish().is_empty());
    }

    #[test]
    fn acars_assembler_expires_lone_fragment() {
        let mut assembler = AcarsAssembler::new(8.0);
        let first = acars_fragment('1', 'A', true, "HELLO ", 5.0);
        assert!(assembler.push(first, 5.0, 5.0).is_empty());
        assert!(assembler.expire(12.9).is_empty());
        let out = assembler.expire(13.0);
        assert_eq!(out.len(), 1);
        assert!(!out[0].reassembled);
        assert!(out[0].more_fragments);
    }

    #[test]
    fn acars_assembler_drops_pending_on_complete_group() {
        let mut assembler = AcarsAssembler::new(8.0);
        let first = acars_fragment('1', 'A', true, "HELLO ", 1.0);
        assert!(assembler.push(first, 1.0, 1.0).is_empty());

        let mut whole = acars_fragment('2', 'B', false, "HELLO WORLD", 2.0);
        whole.reassembled = true;
        whole.fragments = 2;
        let out = assembler.push(whole, 2.0, 2.0);
        assert_eq!(out.len(), 1);
        assert!(out[0].reassembled);
        assert!(
            assembler.finish().is_empty(),
            "pending fragment should have been dropped"
        );
    }

    #[test]
    fn acars_assembler_rejects_gapped_fragments() {
        let mut assembler = AcarsAssembler::new(8.0);
        // Sequence A then C: not contiguous, so both must time out separately.
        let first = acars_fragment('1', 'A', true, "ONE ", 1.0);
        let mut third = acars_fragment('3', 'C', false, "THREE", 2.0);
        third.message_number = Some("M01C".into());
        assert!(assembler.push(first, 1.0, 1.0).is_empty());
        assert!(assembler.push(third, 2.0, 2.0).is_empty());
        let out = assembler.expire(20.0);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|message| !message.reassembled));
    }

    #[test]
    fn dv_proximity_ignores_edge_payload_differences() {
        let cfg = StreamConfig {
            decode: MultimodeConfig {
                pocsag: false,
                flex: false,
                acars: false,
                dv: false,
                ..MultimodeConfig::default()
            },
            window_s: 3.0,
            hop_s: 1.0,
            dedupe_s: 6.0,
            acars_hold_s: 0.0,
            squelch: Squelch::Off,
        };
        let mut stream = StreamDecoder::new(8000.0, cfg);
        let mut first = DvFrame::new(DvMode::Dmr, 1.0, "MS voice burst");
        first.payload = vec![1, 2, 3];
        let mut shifted = first.clone();
        shifted.payload = vec![1, 9, 3];
        assert!(!stream.duplicate_dv(&first, 1.0));
        assert!(
            stream.duplicate_dv(&shifted, 1.0005),
            "same burst at the same time must merge despite payload drift"
        );
        let mut later = first.clone();
        later.time_s = 1.031;
        assert!(
            !stream.duplicate_dv(&later, 1.031),
            "a DMR burst 31 ms later is a distinct frame"
        );
        // Edge-shifted reports of one DMR burst can differ by ~13 ms; the
        // mode-specific window must still merge them.
        let mut shifted_later = first.clone();
        shifted_later.time_s = 1.013;
        assert!(
            stream.duplicate_dv(&shifted_later, 1.013),
            "a DMR report 13 ms later is the same burst"
        );
    }

    #[test]
    fn dv_proximity_respects_frame_spacing() {
        assert!(dv_merge_window(DvMode::DStar) < 0.020);
        assert!(dv_merge_window(DvMode::M17) < 0.040);
        assert!(dv_merge_window(DvMode::Dmr) < 0.060);
        assert!(dv_merge_window(DvMode::Nxdn) < 0.080);
        assert!(dv_merge_window(DvMode::Fusion) < 0.100);
        assert!(dv_merge_window(DvMode::P25Phase1) < 0.180);
    }

    #[test]
    fn squelch_skips_quiet_windows() {
        let sample_rate = 48_000.0;
        let page = test_page_audio(sample_rate);
        let mut audio = vec![0.0f32; sample_rate as usize];
        audio.extend_from_slice(&page);
        audio.resize((2.5 * sample_rate) as usize, 0.0);

        let cfg = StreamConfig {
            decode: MultimodeConfig {
                flex: false,
                acars: false,
                dv: false,
                phases: 8,
                ..MultimodeConfig::default()
            },
            window_s: 1.0,
            hop_s: 0.5,
            dedupe_s: 6.0,
            acars_hold_s: 0.0,
            squelch: Squelch::Fixed(-30.0),
        };
        let mut stream = StreamDecoder::new(sample_rate, cfg);
        let mut events = Vec::new();
        for chunk in audio.chunks((0.25 * sample_rate) as usize) {
            events.extend(stream.push(chunk));
        }
        events.extend(stream.flush());

        assert!(
            stream.windows_skipped() >= 1,
            "the leading silence window should be squelched"
        );
        assert!(
            events.iter().any(|timed| matches!(
                &timed.event,
                MultimodeEvent::POCSAG(message)
                    if message.alphanumeric.as_deref() == Some("TEST")
            )),
            "the page must still decode: {events:?}"
        );
    }

    #[test]
    fn auto_squelch_skips_after_a_signal() {
        let sample_rate = 48_000.0;
        let page = test_page_audio(sample_rate);
        let mut audio = vec![0.0f32; (0.5 * sample_rate) as usize];
        audio.extend_from_slice(&page);
        audio.resize((4.5 * sample_rate) as usize, 0.0);

        let cfg = StreamConfig {
            decode: MultimodeConfig {
                flex: false,
                acars: false,
                dv: false,
                phases: 8,
                ..MultimodeConfig::default()
            },
            window_s: 1.0,
            hop_s: 1.0,
            dedupe_s: 6.0,
            acars_hold_s: 0.0,
            squelch: Squelch::Auto { margin_db: 10.0 },
        };
        let mut stream = StreamDecoder::new(sample_rate, cfg);
        let mut events = Vec::new();
        for chunk in audio.chunks((0.25 * sample_rate) as usize) {
            events.extend(stream.push(chunk));
        }
        events.extend(stream.flush());

        assert!(
            events.iter().any(|timed| matches!(
                &timed.event,
                MultimodeEvent::POCSAG(message)
                    if message.alphanumeric.as_deref() == Some("TEST")
            )),
            "the page must decode before the gate closes: {events:?}"
        );
        assert!(
            stream.windows_skipped() >= 2,
            "quiet windows after the page should be skipped ({} skipped)",
            stream.windows_skipped()
        );
    }

    #[test]
    fn format_text_lays_out_a_page() {
        let page = PocsagMessage {
            time_s: 1.5,
            baud: 1200,
            address: 1234,
            function: 3,
            numeric: None,
            alphanumeric: Some("TEST".into()),
            data_bits: Vec::new(),
            corrected_errors: 0,
            inverted: false,
            tone_only: false,
        };
        let line = format_text(&MultimodeEvent::POCSAG(page), "1.500");
        assert_eq!(line, "1.500\tPOCSAG 1200\taddr=1234 func=3 alpha=\"TEST\"");
    }
}
