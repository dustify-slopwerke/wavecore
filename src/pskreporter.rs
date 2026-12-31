//! PSK Reporter reception-report uploader.
//!
//! PSK Reporter accepts reception records over UDP in a simplified IPFIX
//! format.  This module builds those datagrams and runs a background sender
//! that follows the service's rate rules: one datagram per five minutes
//! unless full, per-callsign deduplication, descriptors in the first three
//! datagrams and hourly thereafter, a constant UDP source port and a random
//! stream identifier for the session.
//!
//! The binary format is documented at `https://pskreporter.info/pskdev`.

use std::collections::{HashMap, VecDeque};
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TryRecvError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Production collection endpoint.
pub const DEFAULT_SERVER: &str = "report.pskreporter.info";
/// Production UDP port.
pub const DEFAULT_PORT: u16 = 4739;
/// Test listener host (same hostname as production, different port).
pub const TEST_SERVER: &str = DEFAULT_SERVER;
/// Test listener port.
pub const TEST_PORT: u16 = 14739;
/// Maximum string field length allowed by the record format.
pub const MAX_STRING_LEN: usize = 254;
/// Default minimum delay between non-full datagrams.
pub const DEFAULT_SEND_INTERVAL: Duration = Duration::from_secs(300);
/// Default minimum delay between reports for one callsign.
pub const DEFAULT_CALLSIGN_INTERVAL: Duration = Duration::from_secs(300);
/// Default window in which an unchanged callsign is not reported again.
pub const DEFAULT_UNCHANGED_INTERVAL: Duration = Duration::from_secs(3600);
/// Default maximum random delay added to timed sends so they do not align with
/// the system clock (slot decoders finish on UTC boundaries).
pub const DEFAULT_SEND_JITTER: Duration = Duration::from_secs(60);
/// Maximum records in one datagram.  The byte-size cap normally wins first.
const MAX_DATAGRAM_RECORDS: usize = 80;
/// Keep datagrams comfortably below a 1500-byte Ethernet MTU.
const MAX_DATAGRAM_BYTES: usize = 1400;

/// Receiver information included in every datagram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiverInfo {
    pub callsign: String,
    pub locator: String,
    pub software: String,
    /// Optional free-text antenna description; empty selects the 3-field
    /// receiver record descriptor.
    pub antenna: String,
}

/// One reception report for a transmitting station.
#[derive(Clone, Debug, PartialEq)]
pub struct ReceptionReport {
    pub sender_callsign: String,
    /// Optional Maidenhead locator; empty when unknown.
    pub sender_locator: String,
    /// Signal frequency in Hz (already includes the audio offset).
    pub frequency_hz: f64,
    /// Signal-to-noise ratio in dB (2500 Hz reference bandwidth).
    pub snr_db: f32,
    /// ADIF MODE or SUBMODE string.
    pub mode: String,
    /// Transmission start time in UTC Unix seconds.
    pub flow_start_unix: f64,
    /// `1` = automatically extracted (required for the report to count).
    pub information_source: u8,
}

impl ReceptionReport {
    /// Build an automatically extracted report.
    pub fn new(
        sender_callsign: impl Into<String>,
        sender_locator: impl Into<String>,
        frequency_hz: f64,
        snr_db: f32,
        mode: impl Into<String>,
        flow_start_unix: f64,
    ) -> Self {
        Self {
            sender_callsign: sender_callsign.into(),
            sender_locator: sender_locator.into(),
            frequency_hz,
            snr_db,
            mode: mode.into(),
            flow_start_unix,
            information_source: 1,
        }
    }
}

/// Settings for a running [`Reporter`].
#[derive(Clone, Debug, PartialEq)]
pub struct PskReporterConfig {
    pub server: String,
    pub port: u16,
    pub receiver_callsign: String,
    pub receiver_locator: String,
    pub decoder_software: String,
    pub antenna: String,
    /// Minimum delay between two datagrams unless a datagram is full.
    pub min_send_interval: Duration,
    /// Hard minimum interval between reports for one callsign.
    pub per_callsign_interval: Duration,
    /// Within this window an unchanged callsign/mode/band is suppressed.
    pub unchanged_interval: Duration,
    /// Upper bound of the random delay added to timed sends.
    pub send_jitter: Duration,
    /// Bounded channel capacity between submitter and sender thread.
    pub queue_capacity: usize,
}

impl Default for PskReporterConfig {
    fn default() -> Self {
        Self {
            server: DEFAULT_SERVER.into(),
            port: DEFAULT_PORT,
            receiver_callsign: String::new(),
            receiver_locator: String::new(),
            decoder_software: "wavecore".into(),
            antenna: String::new(),
            min_send_interval: DEFAULT_SEND_INTERVAL,
            per_callsign_interval: DEFAULT_CALLSIGN_INTERVAL,
            unchanged_interval: DEFAULT_UNCHANGED_INTERVAL,
            send_jitter: DEFAULT_SEND_JITTER,
            queue_capacity: 4096,
        }
    }
}

impl PskReporterConfig {
    /// Validate the settings before starting a reporter.
    pub fn validate(&self) -> Result<(), String> {
        let server = self.server.trim();
        if server.is_empty() || server.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err("pskreporter.server must be a hostname or address without spaces".into());
        }
        if self.port == 0 {
            return Err("pskreporter.port must be 1-65535".into());
        }
        let receiver = self.receiver_info();
        validate_receiver(&receiver).map_err(|e| format!("pskreporter: {e}"))?;
        if self.min_send_interval.is_zero() {
            return Err("pskreporter.min_send_interval must be positive".into());
        }
        if self.per_callsign_interval.is_zero() {
            return Err("pskreporter.per_callsign_interval must be positive".into());
        }
        if self.unchanged_interval < self.per_callsign_interval {
            return Err(
                "pskreporter.unchanged_interval must be at least per_callsign_interval".into(),
            );
        }
        if self.queue_capacity == 0 {
            return Err("pskreporter.queue_capacity must be positive".into());
        }
        Ok(())
    }

    pub fn receiver_info(&self) -> ReceiverInfo {
        ReceiverInfo {
            callsign: self.receiver_callsign.trim().to_owned(),
            locator: self.receiver_locator.trim().to_owned(),
            software: self.decoder_software.trim().to_owned(),
            antenna: self.antenna.trim().to_owned(),
        }
    }
}

/// Snapshot of a reporter's counters for status UI.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReporterStatus {
    pub stream_id: u32,
    /// Accepted reports waiting to be sent.
    pub pending: usize,
    /// Reports accepted into the sender queue since start.
    pub submitted: u64,
    /// Reception records successfully sent.
    pub sent: u64,
    /// Datagrams successfully sent.
    pub datagrams: u64,
    /// Reports suppressed by callsign/mode/band deduplication.
    pub dropped_dedupe: u64,
    /// Reports rejected because the queue was full.
    pub dropped_full: u64,
    /// Reports rejected as malformed.
    pub dropped_invalid: u64,
    /// Datagram send attempts that failed (records are retried).
    pub failed: u64,
    /// Last send error, cleared after a successful send.
    pub last_error: Option<String>,
    /// Unix time of the last successfully sent datagram.
    pub last_send_unix: Option<u64>,
    /// Unix time when the next timed datagram may be sent.
    pub next_send_unix: Option<u64>,
}

/// Background PSK Reporter sender.
pub struct Reporter {
    tx: Option<SyncSender<ReceptionReport>>,
    stop: Arc<AtomicBool>,
    stats: Arc<Stats>,
    handle: Option<JoinHandle<()>>,
}

impl Reporter {
    /// Validate the configuration and start the background sender thread.
    pub fn start(config: PskReporterConfig) -> Result<Self, String> {
        config.validate()?;
        let (tx, rx) = sync_channel::<ReceptionReport>(config.queue_capacity);
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Stats::default());
        let thread_stop = stop.clone();
        let thread_stats = stats.clone();
        let handle = thread::Builder::new()
            .name("psk-reporter".into())
            .spawn(move || worker(config, rx, thread_stop, thread_stats))
            .map_err(|e| format!("starting PSK Reporter thread: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            stop,
            stats,
            handle: Some(handle),
        })
    }

    /// Queue a reception report.  Returns false when the queue is full or the
    /// sender has stopped; the report is then counted as dropped.
    pub fn report(&self, report: ReceptionReport) -> bool {
        let Some(tx) = &self.tx else {
            return false;
        };
        match tx.try_send(report) {
            Ok(()) => {
                self.stats.submitted.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(_)) => {
                self.stats.dropped_full.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(TrySendError::Disconnected(_)) => {
                self.stats.dropped_full.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Current counters and status.
    pub fn status(&self) -> ReporterStatus {
        self.stats.snapshot()
    }
}

impl Drop for Reporter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct Stats {
    stream_id: AtomicU32,
    pending: AtomicUsize,
    submitted: AtomicU64,
    sent: AtomicU64,
    datagrams: AtomicU64,
    dropped_dedupe: AtomicU64,
    dropped_full: AtomicU64,
    dropped_invalid: AtomicU64,
    failed: AtomicU64,
    last_error: Mutex<Option<String>>,
    last_send_unix: AtomicU64,
    next_send_unix: AtomicU64,
}

impl Stats {
    fn snapshot(&self) -> ReporterStatus {
        let unix = |value: u64| (value != 0).then_some(value);
        ReporterStatus {
            stream_id: self.stream_id.load(Ordering::Relaxed),
            pending: self.pending.load(Ordering::Relaxed),
            submitted: self.submitted.load(Ordering::Relaxed),
            sent: self.sent.load(Ordering::Relaxed),
            datagrams: self.datagrams.load(Ordering::Relaxed),
            dropped_dedupe: self.dropped_dedupe.load(Ordering::Relaxed),
            dropped_full: self.dropped_full.load(Ordering::Relaxed),
            dropped_invalid: self.dropped_invalid.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            last_error: self.last_error.lock().ok().and_then(|e| e.clone()),
            last_send_unix: unix(self.last_send_unix.load(Ordering::Relaxed)),
            next_send_unix: unix(self.next_send_unix.load(Ordering::Relaxed)),
        }
    }
}

// ---------------------------------------------------------------------------
// Record-format descriptors (exact bytes from the PSK Reporter documentation)
// ---------------------------------------------------------------------------

/// Receiver descriptor: receiverCallsign, receiverLocator, decodingSoftware.
const RECEIVER_TEMPLATE_NO_ANTENNA: [u8; 36] = [
    0x00, 0x03, 0x00, 0x24, 0x99, 0x92, 0x00, 0x03, 0x00, 0x01, //
    0x80, 0x02, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x04, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x08, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x00, 0x00,
];

/// Receiver descriptor: receiverCallsign, receiverLocator, decodingSoftware,
/// antennaInformation.
const RECEIVER_TEMPLATE_ANTENNA: [u8; 44] = [
    0x00, 0x03, 0x00, 0x2C, 0x99, 0x92, 0x00, 0x04, 0x00, 0x01, //
    0x80, 0x02, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x04, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x08, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x09, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x00, 0x00,
];

/// Sender descriptor: callsign, 4-byte frequency, 1-byte SNR, 1-byte IMD,
/// mode, 1-byte informationSource, locator, 4-byte flowStartSeconds.
const SENDER_TEMPLATE: [u8; 68] = [
    0x00, 0x02, 0x00, 0x44, 0x99, 0x93, 0x00, 0x08, //
    0x80, 0x01, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x05, 0x00, 0x04, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x06, 0x00, 0x01, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x07, 0x00, 0x01, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x0A, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x0B, 0x00, 0x01, 0x00, 0x00, 0x76, 0x8F, //
    0x80, 0x03, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, //
    0x00, 0x96, 0x00, 0x04,
];

const RECEIVER_LINK: u16 = 0x9992;
const SENDER_LINK: u16 = 0x9993;

/// Validate a receiver information record.
pub fn validate_receiver(receiver: &ReceiverInfo) -> Result<(), String> {
    check_string("receiver callsign", &receiver.callsign, false)?;
    if receiver.callsign.chars().any(char::is_whitespace) {
        return Err("receiver callsign must not contain whitespace".into());
    }
    check_maidenhead("receiver locator", &receiver.locator, false)?;
    check_string("decoder software", &receiver.software, false)?;
    check_string("antenna information", &receiver.antenna, true)?;
    Ok(())
}

/// Validate one reception report before encoding or queuing it.
pub fn validate_report(report: &ReceptionReport) -> Result<(), String> {
    check_string("sender callsign", &report.sender_callsign, false)?;
    if report.sender_callsign.chars().any(char::is_whitespace) {
        return Err("sender callsign must not contain whitespace".into());
    }
    if report.sender_callsign.starts_with('<') && report.sender_callsign.ends_with('>') {
        return Err("sender callsign is an unresolved hash".into());
    }
    check_maidenhead("sender locator", &report.sender_locator, true)?;
    check_string("mode", &report.mode, false)?;
    if !report.frequency_hz.is_finite()
        || report.frequency_hz < 1.0
        || report.frequency_hz.round() > f64::from(u32::MAX)
    {
        return Err(format!(
            "frequency {} Hz is outside the 4-byte reporting range",
            report.frequency_hz
        ));
    }
    if !report.snr_db.is_finite() {
        return Err("SNR must be finite".into());
    }
    if !report.flow_start_unix.is_finite()
        || report.flow_start_unix < 0.0
        || report.flow_start_unix > f64::from(u32::MAX)
    {
        return Err("flowStartSeconds is outside the 4-byte Unix time range".into());
    }
    Ok(())
}

fn check_string(name: &str, value: &str, allow_empty: bool) -> Result<(), String> {
    if !allow_empty && value.trim().is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    if value.len() > MAX_STRING_LEN {
        return Err(format!("{name} exceeds {MAX_STRING_LEN} bytes"));
    }
    if value.chars().any(char::is_control) {
        return Err(format!("{name} contains control characters"));
    }
    Ok(())
}

fn check_maidenhead(name: &str, value: &str, allow_empty: bool) -> Result<(), String> {
    let v = value.trim();
    if v.is_empty() {
        return if allow_empty {
            Ok(())
        } else {
            Err(format!(
                "{name} must be a 4- or 6-character Maidenhead locator"
            ))
        };
    }
    let b = v.as_bytes();
    let ok_len = b.len() == 4 || b.len() == 6;
    let ok_field = b.len() >= 4
        && b[0].is_ascii_alphabetic()
        && b[1].is_ascii_alphabetic()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit();
    let ok_sub = b.len() != 6 || (b[4].is_ascii_alphabetic() && b[5].is_ascii_alphabetic());
    let in_range = b.len() >= 2
        && (b[0] | 0x20).is_ascii_lowercase()
        && (b[0] | 0x20) <= b'r'
        && (b[1] | 0x20) <= b'r'
        && (b.len() != 6 || ((b[4] | 0x20) <= b'x' && (b[5] | 0x20) <= b'x'));
    if !(ok_len && ok_field && ok_sub && in_range) {
        return Err(format!(
            "{name} {:?} is not a valid 4- or 6-character Maidenhead locator",
            value
        ));
    }
    Ok(())
}

/// Encode one datagram containing a receiver record and a block of sender
/// records.  When `include_templates` is true the two record-format
/// descriptors are prepended; the caller is responsible for the PSK Reporter
/// schedule (first three datagrams and hourly).
///
/// The sender template includes the 1-byte SNR and 1-byte IMD fields.  IMD is
/// not measured by the decoder and is sent as 0.
pub fn encode_datagram(
    export_unix: u64,
    sequence: u32,
    stream_id: u32,
    receiver: &ReceiverInfo,
    reports: &[ReceptionReport],
    include_templates: bool,
) -> Result<Vec<u8>, String> {
    if reports.is_empty() {
        return Err("datagram needs at least one reception report".into());
    }
    validate_receiver(receiver)?;
    for report in reports {
        validate_report(report)?;
    }
    let export_u32 = u32::try_from(export_unix)
        .map_err(|_| "export time is outside the 4-byte Unix time range".to_string())?;

    let mut body = Vec::new();
    let has_antenna = !receiver.antenna.trim().is_empty();
    if include_templates {
        body.extend_from_slice(if has_antenna {
            &RECEIVER_TEMPLATE_ANTENNA
        } else {
            &RECEIVER_TEMPLATE_NO_ANTENNA
        });
        body.extend_from_slice(&SENDER_TEMPLATE);
    }

    // Receiver record: link header + strings + zero padding to 4 bytes.
    let mut receiver_record = Vec::new();
    receiver_record.extend_from_slice(&RECEIVER_LINK.to_be_bytes());
    receiver_record.extend_from_slice(&0u16.to_be_bytes());
    write_string(&mut receiver_record, receiver.callsign.trim())?;
    write_string(&mut receiver_record, receiver.locator.trim())?;
    write_string(&mut receiver_record, receiver.software.trim())?;
    if has_antenna {
        write_string(&mut receiver_record, receiver.antenna.trim())?;
    }
    pad4(&mut receiver_record);
    set_record_len(&mut receiver_record)?;
    body.extend_from_slice(&receiver_record);

    // Sender block: link header + unpadded records + zero padding at the end.
    let mut sender_block = Vec::new();
    sender_block.extend_from_slice(&SENDER_LINK.to_be_bytes());
    sender_block.extend_from_slice(&0u16.to_be_bytes());
    for report in reports {
        write_string(&mut sender_block, report.sender_callsign.trim())?;
        let frequency = report.frequency_hz.round() as u32;
        sender_block.extend_from_slice(&frequency.to_be_bytes());
        let snr = report.snr_db.round().clamp(-128.0, 127.0) as i8;
        sender_block.push(snr as u8);
        sender_block.push(0); // IMD not measured
        write_string(&mut sender_block, report.mode.trim())?;
        sender_block.push(report.information_source);
        write_string(&mut sender_block, report.sender_locator.trim())?;
        let flow = report.flow_start_unix.round() as u32;
        sender_block.extend_from_slice(&flow.to_be_bytes());
    }
    pad4(&mut sender_block);
    set_record_len(&mut sender_block)?;
    body.extend_from_slice(&sender_block);

    let total = 16usize
        .checked_add(body.len())
        .filter(|total| *total <= usize::from(u16::MAX))
        .ok_or_else(|| "datagram exceeds the 65535-byte IPFIX limit".to_string())?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x000Au16.to_be_bytes());
    out.extend_from_slice(&(total as u16).to_be_bytes());
    out.extend_from_slice(&export_u32.to_be_bytes());
    out.extend_from_slice(&sequence.to_be_bytes());
    out.extend_from_slice(&stream_id.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

fn write_string(out: &mut Vec<u8>, value: &str) -> Result<(), String> {
    let bytes = value.as_bytes();
    if bytes.len() > MAX_STRING_LEN {
        return Err(format!("string field exceeds {MAX_STRING_LEN} bytes"));
    }
    out.push(bytes.len() as u8);
    out.extend_from_slice(bytes);
    Ok(())
}

fn pad4(out: &mut Vec<u8>) {
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

fn set_record_len(record: &mut [u8]) -> Result<(), String> {
    let len = u16::try_from(record.len())
        .map_err(|_| "record exceeds the 65535-byte length field".to_string())?;
    record[2..4].copy_from_slice(&len.to_be_bytes());
    Ok(())
}

/// Exact encoded length of one sender record under [`SENDER_TEMPLATE`].
fn sender_record_len(report: &ReceptionReport) -> usize {
    1 + report.sender_callsign.trim().len()
        + 4
        + 1
        + 1
        + 1
        + report.mode.trim().len()
        + 1
        + 1
        + report.sender_locator.trim().len()
        + 4
}

fn receiver_record_len(receiver: &ReceiverInfo) -> usize {
    let has_antenna = !receiver.antenna.trim().is_empty();
    let raw = 4
        + 1
        + receiver.callsign.trim().len()
        + 1
        + receiver.locator.trim().len()
        + 1
        + receiver.software.trim().len()
        + if has_antenna {
            1 + receiver.antenna.trim().len()
        } else {
            0
        };
    raw.div_ceil(4) * 4
}

fn datagram_len(receiver: &ReceiverInfo, reports: &[ReceptionReport], templates: bool) -> usize {
    let has_antenna = !receiver.antenna.trim().is_empty();
    let template_len = if templates {
        if has_antenna {
            RECEIVER_TEMPLATE_ANTENNA.len() + SENDER_TEMPLATE.len()
        } else {
            RECEIVER_TEMPLATE_NO_ANTENNA.len() + SENDER_TEMPLATE.len()
        }
    } else {
        0
    };
    let sender_raw = 4 + reports.iter().map(sender_record_len).sum::<usize>();
    let sender_len = sender_raw.div_ceil(4) * 4;
    16 + template_len + receiver_record_len(receiver) + sender_len
}

/// Choose how many pending reports fit in one MTU-safe datagram.
fn chunk_len(
    receiver: &ReceiverInfo,
    pending: &VecDeque<ReceptionReport>,
    templates: bool,
) -> usize {
    let max = pending.len().min(MAX_DATAGRAM_RECORDS);
    let mut slice = Vec::with_capacity(max);
    let mut best = 0;
    for report in pending.iter().take(max) {
        slice.push(report.clone());
        if datagram_len(receiver, &slice, templates) <= MAX_DATAGRAM_BYTES {
            best = slice.len();
        } else {
            break;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Deduplication and scheduling
// ---------------------------------------------------------------------------

struct DedupeEntry {
    last: Instant,
    frequency_hz: f64,
    mode: String,
}

/// Callsign-level rate limiter: never repeat within the hard interval, and
/// suppress unchanged callsign/mode/band until the hourly window expires.
struct Dedupe {
    entries: HashMap<String, DedupeEntry>,
    per_callsign: Duration,
    unchanged: Duration,
}

impl Dedupe {
    fn new(per_callsign: Duration, unchanged: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            per_callsign,
            unchanged,
        }
    }

    fn allow(&mut self, report: &ReceptionReport, now: Instant) -> bool {
        let key = report.sender_callsign.trim().to_ascii_uppercase();
        if let Some(entry) = self.entries.get(&key) {
            let elapsed = now.saturating_duration_since(entry.last);
            if elapsed < self.per_callsign {
                return false;
            }
            let same_band = (entry.frequency_hz - report.frequency_hz).abs() < 500_000.0;
            let same_mode = entry.mode.eq_ignore_ascii_case(report.mode.trim());
            if elapsed < self.unchanged && same_band && same_mode {
                return false;
            }
        }
        self.entries.insert(
            key,
            DedupeEntry {
                last: now,
                frequency_hz: report.frequency_hz,
                mode: report.mode.trim().to_owned(),
            },
        );
        // Keep the table bounded on long sessions.
        if self.entries.len() > 8192 {
            let cutoff = now.checked_sub(self.unchanged).unwrap_or(now);
            self.entries.retain(|_, entry| entry.last >= cutoff);
        }
        true
    }
}

/// Small non-cryptographic PRNG for stream IDs and send jitter.
struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fraction(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn jitter(&mut self, max: Duration) -> Duration {
        if max.is_zero() {
            return Duration::ZERO;
        }
        let nanos = max.as_nanos().min(u128::from(u64::MAX)) as u64;
        Duration::from_nanos((self.fraction() * nanos as f64) as u64)
    }
}

fn random_seed() -> u64 {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let pid = u64::from(std::process::id());
    let stack = &now as *const _ as u64;
    now ^ pid.rotate_left(17) ^ stack.rotate_left(31)
}

fn resolve(server: &str, port: u16) -> Result<(UdpSocket, Vec<SocketAddr>), String> {
    let addrs: Vec<SocketAddr> = (server.trim(), port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}:{}: {e}", server.trim(), port))?
        .collect();
    let Some(first) = addrs.first() else {
        return Err(format!(
            "{}:{} resolved to no addresses",
            server.trim(),
            port
        ));
    };
    let bind = if first.is_ipv6() {
        "[::]:0"
    } else {
        "0.0.0.0:0"
    };
    let socket = UdpSocket::bind(bind).map_err(|e| format!("bind UDP socket on {bind}: {e}"))?;
    Ok((socket, addrs))
}

fn send_datagram(socket: &UdpSocket, addrs: &[SocketAddr], bytes: &[u8]) -> Result<(), String> {
    let mut last_error = None;
    for addr in addrs {
        match socket.send_to(bytes, addr) {
            Ok(sent) if sent == bytes.len() => return Ok(()),
            Ok(sent) => {
                last_error = Some(format!(
                    "short UDP send to {addr}: {sent}/{} bytes",
                    bytes.len()
                ));
            }
            Err(e) => last_error = Some(format!("send to {addr}: {e}")),
        }
    }
    Err(last_error.unwrap_or_else(|| "no destination address".into()))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn worker(
    config: PskReporterConfig,
    rx: std::sync::mpsc::Receiver<ReceptionReport>,
    stop: Arc<AtomicBool>,
    stats: Arc<Stats>,
) {
    let receiver = config.receiver_info();
    let mut rng = XorShift::new(random_seed());
    let stream_id = (rng.next() as u32).max(1);
    stats.stream_id.store(stream_id, Ordering::Relaxed);
    let mut sequence: u32 = 0;
    let mut pending: VecDeque<ReceptionReport> = VecDeque::new();
    let mut dedupe = Dedupe::new(config.per_callsign_interval, config.unchanged_interval);
    let mut datagrams_sent: u64 = 0;
    let mut last_template_unix: Option<u64> = None;

    let mut endpoint = match resolve(&config.server, config.port) {
        Ok((socket, addrs)) => Some((socket, addrs)),
        Err(error) => {
            if let Ok(mut slot) = stats.last_error.lock() {
                *slot = Some(error);
            }
            None
        }
    };

    let started = Instant::now();
    // Always leave a short window so reports arriving in the same decode
    // batch share one datagram, then add randomized jitter so timed sends do
    // not align with the system clock (slot decoders finish on UTC bounds).
    let initial_delay = Duration::from_millis(100) + rng.jitter(config.send_jitter);
    let mut next_send = started + initial_delay;
    stats
        .next_send_unix
        .store(unix_now() + initial_delay.as_secs(), Ordering::Relaxed);
    let mut backoff_until: Option<Instant> = None;
    let mut resolve_retry_at: Option<Instant> = None;

    let mut accept =
        |report: ReceptionReport, pending: &mut VecDeque<ReceptionReport>, stats: &Stats| {
            let report = ReceptionReport {
                sender_callsign: report.sender_callsign.trim().to_owned(),
                sender_locator: report.sender_locator.trim().to_owned(),
                mode: report.mode.trim().to_owned(),
                ..report
            };
            if let Err(error) = validate_report(&report) {
                stats.dropped_invalid.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut slot) = stats.last_error.lock() {
                    *slot = Some(format!("dropped report: {error}"));
                }
                return;
            }
            if !dedupe.allow(&report, Instant::now()) {
                stats.dropped_dedupe.fetch_add(1, Ordering::Relaxed);
                return;
            }
            if pending.len() >= config.queue_capacity {
                stats.dropped_full.fetch_add(1, Ordering::Relaxed);
                return;
            }
            pending.push_back(report);
            stats.pending.store(pending.len(), Ordering::Relaxed);
        };

    let mut disconnected = false;
    while !stop.load(Ordering::Relaxed) {
        // Drain everything already queued without blocking.
        loop {
            match rx.try_recv() {
                Ok(report) => accept(report, &mut pending, &stats),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected && pending.is_empty() {
            break;
        }

        // Retry DNS/socket setup if it failed earlier.
        if endpoint.is_none() && resolve_retry_at.is_none_or(|at| Instant::now() >= at) {
            match resolve(&config.server, config.port) {
                Ok(pair) => {
                    endpoint = Some(pair);
                    resolve_retry_at = None;
                }
                Err(error) => {
                    if let Ok(mut slot) = stats.last_error.lock() {
                        *slot = Some(error);
                    }
                    resolve_retry_at = Some(Instant::now() + Duration::from_secs(30));
                }
            }
        }

        let now = Instant::now();
        let backoff_ok = backoff_until.is_none_or(|at| now >= at);
        let now_unix = unix_now();
        let include_templates =
            datagrams_sent < 3 || last_template_unix.is_none_or(|at| now_unix >= at + 3600);
        let count = if pending.is_empty() {
            0
        } else {
            chunk_len(&receiver, &pending, include_templates)
        };
        // A datagram is "full" when the pending queue no longer fits in one
        // MTU-safe datagram or the record cap is reached.
        let full = count > 0 && (count >= MAX_DATAGRAM_RECORDS || count < pending.len());
        let due = now >= next_send;
        if endpoint.is_some() && backoff_ok && count > 0 && (full || due) {
            let chunk: Vec<ReceptionReport> = pending.iter().take(count).cloned().collect();
            let next_seq = sequence.wrapping_add(count as u32);
            let encoded = encode_datagram(
                now_unix,
                next_seq,
                stream_id,
                &receiver,
                &chunk,
                include_templates,
            );
            match encoded {
                Ok(bytes) => {
                    let (socket, addrs) = endpoint.as_ref().expect("endpoint checked");
                    match send_datagram(socket, addrs, &bytes) {
                        Ok(()) => {
                            sequence = next_seq;
                            datagrams_sent += 1;
                            pending.drain(..count);
                            stats.pending.store(pending.len(), Ordering::Relaxed);
                            stats.sent.fetch_add(count as u64, Ordering::Relaxed);
                            stats.datagrams.fetch_add(1, Ordering::Relaxed);
                            stats.last_send_unix.store(now_unix, Ordering::Relaxed);
                            if include_templates {
                                last_template_unix = Some(now_unix);
                            }
                            if let Ok(mut slot) = stats.last_error.lock() {
                                *slot = None;
                            }
                            let jitter = rng.jitter(config.send_jitter);
                            next_send = Instant::now() + config.min_send_interval + jitter;
                            let next_unix =
                                unix_now() + config.min_send_interval.as_secs() + jitter.as_secs();
                            stats.next_send_unix.store(next_unix, Ordering::Relaxed);
                        }
                        Err(error) => {
                            stats.failed.fetch_add(1, Ordering::Relaxed);
                            if let Ok(mut slot) = stats.last_error.lock() {
                                *slot = Some(error);
                            }
                            backoff_until = Some(Instant::now() + Duration::from_secs(30));
                            next_send = next_send.max(Instant::now() + Duration::from_secs(30));
                        }
                    }
                }
                Err(error) => {
                    // Should not happen after per-report validation; drop
                    // the front report so a bad entry cannot wedge the queue.
                    stats.dropped_invalid.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut slot) = stats.last_error.lock() {
                        *slot = Some(error);
                    }
                    pending.pop_front();
                    stats.pending.store(pending.len(), Ordering::Relaxed);
                }
            }
            continue;
        }

        // Sleep until a report arrives, the send deadline passes, or the stop
        // flag is seen.  Keep the poll bounded so shutdown is prompt.
        let timeout = if pending.is_empty() || endpoint.is_none() {
            Duration::from_millis(200)
        } else if let Some(at) = backoff_until.filter(|at| *at > Instant::now()) {
            at.saturating_duration_since(Instant::now())
                .min(Duration::from_millis(200))
        } else {
            next_send
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(200))
        };
        if !timeout.is_zero() {
            match rx.recv_timeout(timeout) {
                Ok(report) => accept(report, &mut pending, &stats),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => disconnected = true,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_receiver(antenna: &str) -> ReceiverInfo {
        ReceiverInfo {
            callsign: "N1DQ".into(),
            locator: "FN42hn".into(),
            software: "Homebrew v5.6".into(),
            antenna: antenna.into(),
        }
    }

    fn sample_report(
        call: &str,
        locator: &str,
        freq: f64,
        snr: f32,
        mode: &str,
    ) -> ReceptionReport {
        ReceptionReport::new(call, locator, freq, snr, mode, 1_200_960_084.0)
    }

    /// Parse the datagram pieces needed by the tests.
    fn parse_header(datagram: &[u8]) -> (u16, usize, u32, u32, u32) {
        assert_eq!(&datagram[..2], &[0x00, 0x0A]);
        let len = u16::from_be_bytes([datagram[2], datagram[3]]) as usize;
        let export = u32::from_be_bytes(datagram[4..8].try_into().unwrap());
        let seq = u32::from_be_bytes(datagram[8..12].try_into().unwrap());
        let stream = u32::from_be_bytes(datagram[12..16].try_into().unwrap());
        assert_eq!(len, datagram.len());
        (0x000A, len, export, seq, stream)
    }

    fn read_string(bytes: &[u8], at: &mut usize) -> String {
        let len = bytes[*at] as usize;
        *at += 1;
        let s = String::from_utf8(bytes[*at..*at + len].to_vec()).unwrap();
        *at += len;
        s
    }

    fn parse_senders(
        datagram: &[u8],
        start: usize,
    ) -> Vec<(String, u32, i8, String, u8, String, u32)> {
        let mut at = start;
        assert_eq!(&datagram[at..at + 2], &[0x99, 0x93]);
        let block_len = u16::from_be_bytes([datagram[at + 2], datagram[at + 3]]) as usize;
        let end = at + block_len;
        at += 4;
        let mut out = Vec::new();
        while at < end && datagram[at] != 0 {
            let call = read_string(datagram, &mut at);
            let freq = u32::from_be_bytes(datagram[at..at + 4].try_into().unwrap());
            at += 4;
            let snr = datagram[at] as i8;
            at += 1;
            let _imd = datagram[at];
            at += 1;
            let mode = read_string(datagram, &mut at);
            let info = datagram[at];
            at += 1;
            let locator = read_string(datagram, &mut at);
            let flow = u32::from_be_bytes(datagram[at..at + 4].try_into().unwrap());
            at += 4;
            out.push((call, freq, snr, mode, info, locator, flow));
        }
        assert!(at <= end);
        out
    }

    #[test]
    fn receiver_templates_match_pskdev_bytes() {
        let no_antenna = [
            0x00, 0x03, 0x00, 0x24, 0x99, 0x92, 0x00, 0x03, 0x00, 0x01, 0x80, 0x02, 0xFF, 0xFF,
            0x00, 0x00, 0x76, 0x8F, 0x80, 0x04, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, 0x80, 0x08,
            0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, 0x00, 0x00,
        ];
        assert_eq!(RECEIVER_TEMPLATE_NO_ANTENNA, no_antenna);
        assert_eq!(RECEIVER_TEMPLATE_NO_ANTENNA.len(), 36);
        assert_eq!(RECEIVER_TEMPLATE_ANTENNA.len(), 44);
        assert_eq!(SENDER_TEMPLATE.len(), 68);
        assert_eq!(TEST_SERVER, DEFAULT_SERVER);
        assert_eq!((TEST_PORT, DEFAULT_PORT), (14739, 4739));
        assert_eq!(
            &SENDER_TEMPLATE[..8],
            &[0x00, 0x02, 0x00, 0x44, 0x99, 0x93, 0x00, 0x08]
        );
        assert_eq!(
            &SENDER_TEMPLATE[56..68],
            &[
                0x80, 0x03, 0xFF, 0xFF, 0x00, 0x00, 0x76, 0x8F, 0x00, 0x96, 0x00, 0x04
            ]
        );
    }

    #[test]
    fn encodes_documented_receiver_record_and_sender_fields() {
        let receiver = sample_receiver("");
        let report =
            ReceptionReport::new("KB1MBX", "FN42", 14_070_987.0, -7.6, "PSK", 1_200_960_104.0);
        let bytes = encode_datagram(1_200_960_114, 1, 0x1122_3344, &receiver, &[report], true)
            .expect("encode");
        let (_, len, export, seq, stream) = parse_header(&bytes);
        assert_eq!(len, bytes.len());
        assert_eq!(export, 1_200_960_114);
        assert_eq!(seq, 1);
        assert_eq!(stream, 0x1122_3344);
        // Header (16) + receiver template (36) + sender template (68) + receiver record (32).
        let mut at = 16 + 36 + 68;
        assert_eq!(&bytes[at..at + 4], &[0x99, 0x92, 0x00, 0x20]);
        at += 4;
        assert_eq!(read_string(&bytes, &mut at), "N1DQ");
        assert_eq!(read_string(&bytes, &mut at), "FN42hn");
        assert_eq!(read_string(&bytes, &mut at), "Homebrew v5.6");
        assert!(at <= 16 + 36 + 68 + 32);
        let senders_at = 16 + 36 + 68 + 32;
        let senders = parse_senders(&bytes, senders_at);
        assert_eq!(senders.len(), 1);
        assert_eq!(
            senders[0],
            (
                "KB1MBX".into(),
                14_070_987,
                -8,
                "PSK".into(),
                1,
                "FN42".into(),
                1_200_960_104
            )
        );
    }

    #[test]
    fn antenna_template_is_selected_and_round_trips() {
        let receiver = sample_receiver("Dipole 40m");
        let report = sample_report("K1ABC", "FN20", 14_074_000.0, 12.4, "FT8");
        let bytes = encode_datagram(1_700_000_000, 2, 7, &receiver, &[report], true).unwrap();
        assert_eq!(&bytes[16..20], &[0x00, 0x03, 0x00, 0x2C]);
        let rec_at = 16 + 44 + 68;
        assert_eq!(&bytes[rec_at..rec_at + 4], &[0x99, 0x92, 0x00, 0x2C]);
        let mut at = rec_at + 4;
        assert_eq!(read_string(&bytes, &mut at), "N1DQ");
        assert_eq!(read_string(&bytes, &mut at), "FN42hn");
        assert_eq!(read_string(&bytes, &mut at), "Homebrew v5.6");
        assert_eq!(read_string(&bytes, &mut at), "Dipole 40m");
        let senders = parse_senders(&bytes, rec_at + 0x2C);
        assert_eq!(senders[0].0, "K1ABC");
        assert_eq!(senders[0].2, 12);
    }

    #[test]
    fn datagram_without_templates_starts_with_receiver_record() {
        let receiver = sample_receiver("");
        let reports = vec![
            sample_report("K1ABC", "", 14_074_000.0, -10.0, "FT8"),
            sample_report("G4XYZ", "IO91", 14_075_500.0, 3.0, "FT8"),
        ];
        let bytes = encode_datagram(1_700_000_000, 5, 9, &receiver, &reports, false).unwrap();
        let (_, _, _, seq, stream) = parse_header(&bytes);
        assert_eq!(seq, 5);
        assert_eq!(stream, 9);
        assert_eq!(&bytes[16..18], &[0x99, 0x92]);
        let rec_len = u16::from_be_bytes([bytes[18], bytes[19]]) as usize;
        let senders = parse_senders(&bytes, 16 + rec_len);
        assert_eq!(senders.len(), 2);
        assert_eq!(senders[1].0, "G4XYZ");
        assert_eq!(senders[1].2, 3);
        assert_eq!(senders[1].5, "IO91");
    }

    #[test]
    fn rejects_invalid_strings_frequency_and_locators() {
        let receiver = sample_receiver("");
        let report = sample_report("K1ABC", "FN20", 14_074_000.0, 0.0, "FT8");
        assert!(encode_datagram(1, 1, 1, &receiver, &[], true).is_err());
        let long = ReceptionReport::new(
            "K".repeat(255),
            "",
            14_074_000.0,
            0.0,
            "FT8",
            1_700_000_000.0,
        );
        assert!(validate_report(&long).is_err());
        let freq = ReceptionReport::new("K1ABC", "", 5_000_000_000.0, 0.0, "FT8", 1_700_000_000.0);
        assert!(validate_report(&freq).is_err());
        let bad_grid =
            ReceptionReport::new("K1ABC", "ZZ99", 14_074_000.0, 0.0, "FT8", 1_700_000_000.0);
        assert!(validate_report(&bad_grid).is_err());
        let hash = ReceptionReport::new("<12345>", "", 14_074_000.0, 0.0, "WSPR", 1_700_000_000.0);
        assert!(validate_report(&hash).is_err());
        let mut bad_receiver = receiver.clone();
        bad_receiver.locator = "not-a-grid".into();
        assert!(validate_receiver(&bad_receiver).is_err());
        // Valid report still encodes; SNR is clamped to the signed byte.
        let hot =
            ReceptionReport::new("K1ABC", "FN20", 14_074_000.0, 999.0, "FT8", 1_700_000_000.0);
        let bytes = encode_datagram(1_700_000_000, 1, 1, &receiver, &[hot], false).unwrap();
        let rec_len = u16::from_be_bytes([bytes[18], bytes[19]]) as usize;
        let senders = parse_senders(&bytes, 16 + rec_len);
        assert_eq!(senders[0].2, 127);
        assert!(validate_report(&report).is_ok());
    }

    #[test]
    fn config_validation_checks_identity_and_intervals() {
        let mut config = PskReporterConfig {
            receiver_callsign: "N1DQ".into(),
            receiver_locator: "FN42hn".into(),
            decoder_software: "SDR Studio 0.1".into(),
            ..Default::default()
        };
        assert!(config.validate().is_ok());
        config.receiver_callsign = String::new();
        assert!(config.validate().is_err());
        config.receiver_callsign = "N1DQ".into();
        config.receiver_locator = "bad".into();
        assert!(config.validate().is_err());
        config.receiver_locator = "FN42hn".into();
        config.min_send_interval = Duration::ZERO;
        assert!(config.validate().is_err());
        config.min_send_interval = Duration::from_secs(1);
        config.port = 0;
        assert!(config.validate().is_err());
        config.port = DEFAULT_PORT;
        config.server = "bad host".into();
        assert!(config.validate().is_err());
    }

    #[test]
    fn dedupe_enforces_hard_interval_and_allows_band_or_hour_changes() {
        let mut dedupe = Dedupe::new(Duration::from_secs(300), Duration::from_secs(3600));
        let t0 = Instant::now();
        let report = ReceptionReport::new("K1ABC", "", 14_074_000.0, 0.0, "FT8", 1.0);
        assert!(dedupe.allow(&report, t0));
        // Same callsign within five minutes is always suppressed, even on a
        // new band.
        let same = report.clone();
        assert!(!dedupe.allow(&same, t0 + Duration::from_secs(299)));
        let other_band = ReceptionReport::new("K1ABC", "", 21_074_000.0, 0.0, "FT8", 2.0);
        assert!(!dedupe.allow(&other_band, t0 + Duration::from_secs(299)));
        // After five minutes a band change may be reported; unchanged stays
        // suppressed until the hourly window.
        assert!(!dedupe.allow(&same, t0 + Duration::from_secs(301)));
        assert!(dedupe.allow(&other_band, t0 + Duration::from_secs(301)));
        let other_mode = ReceptionReport::new("K1ABC", "", 21_074_000.0, 0.0, "WSPR", 3.0);
        assert!(!dedupe.allow(&other_mode, t0 + Duration::from_secs(302)));
        assert!(dedupe.allow(&other_mode, t0 + Duration::from_secs(601)));
        // After an hour an unchanged callsign is accepted again.
        let unchanged = ReceptionReport::new("K1ABC", "", 21_074_000.0, 0.0, "WSPR", 4.0);
        assert!(!dedupe.allow(&unchanged, t0 + Duration::from_secs(300 + 1800)));
        assert!(dedupe.allow(&unchanged, t0 + Duration::from_secs(601 + 3600)));
    }

    #[test]
    fn chunk_len_respects_byte_budget_and_record_cap() {
        let receiver = sample_receiver("A long antenna description for testing");
        let mut pending = VecDeque::new();
        for i in 0..200 {
            pending.push_back(sample_report(
                &format!("K{}ABC", i % 10),
                "FN42hn",
                14_074_000.0,
                -5.0,
                "FT8",
            ));
        }
        let n = chunk_len(&receiver, &pending, true);
        assert!(n > 1 && n < 80);
        let chunk: Vec<_> = pending.iter().take(n).cloned().collect();
        let bytes = encode_datagram(1, 1, 1, &receiver, &chunk, true).unwrap();
        assert!(bytes.len() <= MAX_DATAGRAM_BYTES);
        let next: Vec<_> = pending.iter().skip(n).take(1).cloned().collect();
        assert!(datagram_len(&receiver, &next, true) <= MAX_DATAGRAM_BYTES);
    }

    #[test]
    fn scheduler_sends_paced_datagrams_and_deduplicates() {
        let listener = UdpSocket::bind("127.0.0.1:0").expect("bind listener");
        listener
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let config = PskReporterConfig {
            server: "127.0.0.1".into(),
            port: addr.port(),
            receiver_callsign: "N1DQ".into(),
            receiver_locator: "FN42hn".into(),
            decoder_software: "wavecore test".into(),
            min_send_interval: Duration::from_secs(10),
            per_callsign_interval: Duration::from_millis(80),
            unchanged_interval: Duration::from_millis(500),
            send_jitter: Duration::ZERO,
            ..Default::default()
        };
        let reporter = Reporter::start(config).expect("start reporter");
        assert!(reporter.report(ReceptionReport::new(
            "K1ABC",
            "FN20",
            14_074_000.0,
            -4.0,
            "FT8",
            1_700_000_000.0
        )));
        // Immediate duplicate for the same callsign is suppressed.
        assert!(reporter.report(ReceptionReport::new(
            "K1ABC",
            "FN20",
            14_074_100.0,
            -2.0,
            "FT8",
            1_700_000_015.0
        )));
        assert!(reporter.report(ReceptionReport::new(
            "G4XYZ",
            "IO91",
            14_075_000.0,
            1.0,
            "FT8",
            1_700_000_015.0
        )));

        let mut buf = [0u8; 2048];
        let (n, _) = listener.recv_from(&mut buf).expect("first datagram");
        let first = &buf[..n];
        let (_, _, export, seq, stream) = parse_header(first);
        assert!(export >= 1_700_000_000);
        assert_eq!(seq, 2);
        assert_ne!(stream, 0);
        // Descriptors are present in the first datagram.
        assert_eq!(&first[16..18], &[0x00, 0x03]);
        let rec_len =
            u16::from_be_bytes([first[16 + 36 + 68 + 2], first[16 + 36 + 68 + 3]]) as usize;
        let senders = parse_senders(first, 16 + 36 + 68 + rec_len);
        let calls: Vec<&str> = senders.iter().map(|r| r.0.as_str()).collect();
        assert!(calls.contains(&"K1ABC"));
        assert!(calls.contains(&"G4XYZ"));
        assert_eq!(senders.len(), 2);

        // A second distinct report is held for the pacing interval rather
        // than sent back-to-back.
        assert!(reporter.report(ReceptionReport::new(
            "LA9GX",
            "JO59",
            14_076_000.0,
            -8.0,
            "FT8",
            1_700_000_030.0
        )));
        listener
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        assert!(
            listener.recv_from(&mut buf).is_err(),
            "second datagram must wait for the pacing interval"
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut status = reporter.status();
        while status.pending != 1 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            status = reporter.status();
        }
        assert_eq!(status.datagrams, 1);
        assert_eq!(status.sent, 2);
        assert_eq!(status.pending, 1);
        assert_eq!(status.dropped_dedupe, 1);
        drop(reporter);
    }

    #[test]
    fn scheduler_omits_descriptors_after_first_three_datagrams() {
        let listener = UdpSocket::bind("127.0.0.1:0").expect("bind listener");
        listener
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let config = PskReporterConfig {
            server: "127.0.0.1".into(),
            port: addr.port(),
            receiver_callsign: "N1DQ".into(),
            receiver_locator: "FN42hn".into(),
            decoder_software: "wavecore test".into(),
            min_send_interval: Duration::from_millis(40),
            per_callsign_interval: Duration::from_millis(1),
            unchanged_interval: Duration::from_secs(60),
            send_jitter: Duration::ZERO,
            ..Default::default()
        };
        let reporter = Reporter::start(config).expect("start reporter");
        let mut buf = [0u8; 2048];
        for i in 0..4 {
            assert!(reporter.report(ReceptionReport::new(
                format!("K{}ABC", i + 1),
                "FN20",
                14_074_000.0,
                -5.0,
                "FT8",
                1_700_000_000.0
            )));
            let (n, _) = listener.recv_from(&mut buf).expect("datagram");
            let datagram = &buf[..n];
            let (_, _, _, seq, _) = parse_header(datagram);
            assert_eq!(seq, i + 1);
            if i < 3 {
                assert_eq!(&datagram[16..18], &[0x00, 0x03], "datagram {i}");
            } else {
                assert_eq!(&datagram[16..18], &[0x99, 0x92], "datagram {i}");
            }
        }
        drop(reporter);
    }

    #[test]
    fn scheduler_sends_immediately_when_datagram_is_full() {
        let listener = UdpSocket::bind("127.0.0.1:0").expect("bind listener");
        listener
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let config = PskReporterConfig {
            server: "127.0.0.1".into(),
            port: addr.port(),
            receiver_callsign: "N1DQ".into(),
            receiver_locator: "FN42hn".into(),
            decoder_software: "wavecore test".into(),
            min_send_interval: Duration::from_secs(60),
            per_callsign_interval: Duration::from_secs(300),
            unchanged_interval: Duration::from_secs(3600),
            send_jitter: Duration::ZERO,
            queue_capacity: 128,
            ..Default::default()
        };
        let reporter = Reporter::start(config).expect("start reporter");
        for i in 0..60 {
            assert!(reporter.report(ReceptionReport::new(
                format!("K{}ABC", i + 1),
                "FN20",
                14_074_000.0 + i as f64 * 10.0,
                -5.0,
                "FT8",
                1_700_000_000.0
            )));
        }
        let mut buf = [0u8; 2048];
        let (n, _) = listener.recv_from(&mut buf).expect("full datagram");
        let datagram = &buf[..n];
        parse_header(datagram);
        let rec_len =
            u16::from_be_bytes([datagram[16 + 36 + 68 + 2], datagram[16 + 36 + 68 + 3]]) as usize;
        let senders = parse_senders(datagram, 16 + 36 + 68 + rec_len);
        let count = senders.len();
        assert!(count > 5 && count < 60, "{count}");
        assert!(n <= MAX_DATAGRAM_BYTES);
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut status = reporter.status();
        while status.sent as usize != count && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            status = reporter.status();
        }
        assert!(status.datagrams >= 1);
        assert_eq!(status.sent as usize, count);
        drop(reporter);
    }
}
