//! APRS-IS upload client.
//!
//! A small background TCP client for the configured APRS-IS server.  It logs
//! in with `user CALL pass PASS vers wavecore 0.1 [filter ...]`, forwards
//! TNC2 lines queued by the daemon, drains server text so the socket does not
//! stall, reconnects after failures, and sends a periodic comment keepalive.
//! Uploads are deliberately limited to APRS UI frames that decode beyond raw
//! or invalid APRS, and frames sourced from the login callsign are skipped.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TryRecvError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::aprs;
use crate::ax25::Ax25Frame;
use crate::link::Callsign;

/// Default public APRS-IS rotation server and port.
pub const DEFAULT_SERVER: &str = "rotate.aprs2.net:14580";

/// APRS-IS upload settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AprsIsConfig {
    /// Server as `HOST:PORT`.
    pub server: String,
    /// Login callsign.
    pub login: Callsign,
    /// APRS-IS passcode (-1 for read-only/unverified).
    pub passcode: i32,
    /// Optional server-side filter expression.
    pub filter: String,
    /// Suppress uploading the same packet body again within this window;
    /// zero disables duplicate suppression.
    pub dedupe: Duration,
}

/// Compute the standard APRS-IS passcode for a callsign (SSID ignored).
///
/// Returns `None` when the callsign part is empty, longer than six
/// characters, or contains non-alphanumeric characters.
pub fn passcode(callsign: &str) -> Option<i32> {
    let call = callsign.split('-').next()?.trim().to_ascii_uppercase();
    if call.is_empty() || call.len() > 6 || !call.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let bytes = call.as_bytes();
    let mut hash: i32 = 0x73e2;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= i32::from(bytes[i]) << 8;
        if i + 1 < bytes.len() {
            hash ^= i32::from(bytes[i + 1]);
        }
        i += 2;
    }
    Some(hash & 0x7fff)
}

impl AprsIsConfig {
    pub fn validate(&self) -> Result<(), String> {
        let server = self.server.trim();
        let Some((host, port)) = server.rsplit_once(':') else {
            return Err(format!(
                "aprs-is.server {server:?} must be HOST:PORT (e.g. {DEFAULT_SERVER})"
            ));
        };
        let port_ok = port.parse::<u16>().ok().is_some_and(|port| port != 0);
        if host.is_empty() || !port_ok {
            return Err(format!(
                "aprs-is.server {server:?} must be HOST:PORT with a 1-65535 port"
            ));
        }
        if !(-1..=32767).contains(&self.passcode) {
            return Err("aprs-is.passcode must be -1 or 0..=32767".into());
        }
        if Callsign::new(&self.login.call, self.login.ssid).is_err() {
            return Err(format!(
                "aprs-is.login {:?} is not a valid callsign/SSID",
                self.login.display()
            ));
        }
        if self.filter.bytes().any(|b| !(0x20..=0x7e).contains(&b)) {
            return Err("aprs-is.filter must be printable ASCII".into());
        }
        Ok(())
    }

    /// The CRLF-terminated APRS-IS login line.
    pub fn login_line(&self) -> String {
        let mut line = format!(
            "user {} pass {} vers wavecore 0.1",
            self.login.display(),
            self.passcode
        );
        let filter = self.filter.trim();
        if !filter.is_empty() {
            line.push_str(" filter ");
            line.push_str(filter);
        }
        line.push_str("\r\n");
        line
    }
}

/// Format an AX.25 frame as an APRS-IS TNC2 line, if it is uploadable.
///
/// Returns `None` for non-UI/non-APRS frames, frames whose information field
/// is not valid UTF-8 text, or frames containing control characters (which
/// would break the line-oriented APRS-IS protocol).
pub fn tnc2_line(frame: &Ax25Frame) -> Option<String> {
    if frame
        .digipeaters
        .iter()
        .any(|d| d.call.eq_ignore_ascii_case("TCPIP"))
    {
        return None;
    }
    if aprs::decode_summary(frame).is_none() {
        return None;
    }
    let text = std::str::from_utf8(&frame.info).ok()?;
    if text.chars().any(|c| c.is_control()) {
        return None;
    }
    let mut line = format!("{}>{}", frame.src.display(), frame.dest.display());
    let repeated = frame.digipeaters.iter().rposition(|d| d.c_bit);
    for (i, d) in frame.digipeaters.iter().enumerate() {
        line.push(',');
        line.push_str(&d.display());
        if repeated == Some(i) {
            line.push('*');
        }
    }
    line.push(':');
    line.push_str(text);
    line.push_str("\r\n");
    Some(line)
}

/// Handle to a running APRS-IS upload thread.
pub struct AprsIsClient {
    tx: SyncSender<String>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    dropped: Arc<AtomicUsize>,
    uploaded: Arc<AtomicUsize>,
    duplicates: Arc<AtomicUsize>,
    recent: Mutex<VecDeque<(u64, Instant)>>,
    dedupe: Duration,
    login: Callsign,
    connected: Arc<AtomicBool>,
    login_response: Arc<Mutex<Option<String>>>,
    incoming: Arc<Mutex<VecDeque<String>>>,
    incoming_dropped: Arc<AtomicUsize>,
    incoming_received: Arc<AtomicUsize>,
    last_error: Arc<Mutex<Option<String>>>,
}

impl AprsIsClient {
    /// Validate the settings and start the background connection thread.
    pub fn start(config: AprsIsConfig) -> Result<Self, String> {
        config.validate()?;
        let login = config.login.clone();
        let dedupe = config.dedupe;
        let (tx, rx) = sync_channel::<String>(256);
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicUsize::new(0));
        let uploaded = Arc::new(AtomicUsize::new(0));
        let duplicates = Arc::new(AtomicUsize::new(0));
        let connected = Arc::new(AtomicBool::new(false));
        let login_response = Arc::new(Mutex::new(None));
        let incoming = Arc::new(Mutex::new(VecDeque::new()));
        let incoming_dropped = Arc::new(AtomicUsize::new(0));
        let incoming_received = Arc::new(AtomicUsize::new(0));
        let last_error = Arc::new(Mutex::new(None));
        let thread_stop = stop.clone();
        let thread_dropped = dropped.clone();
        let thread_connected = connected.clone();
        let thread_login = login_response.clone();
        let thread_incoming = incoming.clone();
        let thread_incoming_dropped = incoming_dropped.clone();
        let thread_incoming_received = incoming_received.clone();
        let thread_error = last_error.clone();
        let handle = thread::Builder::new()
            .name("aprs-is".into())
            .spawn(move || {
                client_loop(
                    config,
                    rx,
                    thread_stop,
                    thread_dropped,
                    thread_connected,
                    thread_login,
                    thread_incoming,
                    thread_incoming_dropped,
                    thread_incoming_received,
                    thread_error,
                )
            })
            .map_err(|e| format!("starting APRS-IS thread: {e}"))?;
        Ok(Self {
            tx,
            stop,
            handle: Some(handle),
            dropped,
            uploaded,
            duplicates,
            recent: Mutex::new(VecDeque::new()),
            dedupe,
            login,
            connected,
            login_response,
            incoming,
            incoming_dropped,
            incoming_received,
            last_error,
        })
    }

    /// Upload an AX.25 frame if it is an uploadable APRS packet.  Never blocks.
    ///
    /// Frames sourced from the login callsign are skipped, since those are
    /// normally the station's own RF transmissions heard back on the air.
    pub fn upload_frame(&self, frame: &Ax25Frame) -> bool {
        self.upload_frame_at(frame, Instant::now())
    }

    /// Upload a frame that the station itself originates (for example its own
    /// position/status beacon), allowing the login callsign as the source.
    pub fn upload_own_frame(&self, frame: &Ax25Frame) -> bool {
        self.upload_at(frame, Instant::now(), true)
    }

    /// Upload at an explicit time (used by tests for the duplicate window).
    pub fn upload_frame_at(&self, frame: &Ax25Frame, now: Instant) -> bool {
        self.upload_at(frame, now, false)
    }

    fn upload_at(&self, frame: &Ax25Frame, now: Instant, allow_own_source: bool) -> bool {
        if !allow_own_source
            && frame.src.call.eq_ignore_ascii_case(&self.login.call)
            && frame.src.ssid == self.login.ssid
        {
            return false;
        }
        let Some(line) = tnc2_line(frame) else {
            return false;
        };
        let mut seen_guard = None;
        if !self.dedupe.is_zero() {
            let key = frame.body_key();
            let mut recent = self.recent.lock().unwrap_or_else(|e| e.into_inner());
            while let Some(&(_, seen)) = recent.front() {
                if now.saturating_duration_since(seen) > self.dedupe {
                    recent.pop_front();
                } else {
                    break;
                }
            }
            if recent.iter().any(|&(k, _)| k == key) {
                self.duplicates.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            // Only record this body once it has actually been queued; a
            // dropped upload (full queue / disconnected thread) must remain
            // eligible for retry within the duplicate window.
            seen_guard = Some((key, recent));
        }
        match self.tx.try_send(line) {
            Ok(()) => {
                if let Some((key, mut recent)) = seen_guard {
                    if recent.len() >= 4096 {
                        recent.pop_front();
                    }
                    recent.push_back((key, now));
                }
                self.uploaded.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Number of frames queued for upload.
    pub fn uploaded(&self) -> usize {
        self.uploaded.load(Ordering::Relaxed)
    }

    /// Number of frames dropped because the upload queue was full or the
    /// thread had exited.
    pub fn dropped(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Number of frames skipped as duplicates within the configured window.
    pub fn duplicates(&self) -> usize {
        self.duplicates.load(Ordering::Relaxed)
    }

    /// True while the background thread holds an open, logged-in connection.
    pub fn connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    /// The last server `# logresp ...` line received on the current or most
    /// recent connection.
    pub fn login_response(&self) -> Option<String> {
        self.login_response
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Take any unprocessed packet lines received from the server.
    pub fn take_incoming(&self) -> Vec<String> {
        let mut incoming = self.incoming.lock().unwrap_or_else(|e| e.into_inner());
        incoming.drain(..).collect()
    }

    /// Number of server lines currently queued for the caller.
    pub fn incoming_pending(&self) -> usize {
        self.incoming
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Number of server lines dropped because the 256-line queue was full.
    pub fn incoming_dropped(&self) -> usize {
        self.incoming_dropped.load(Ordering::Relaxed)
    }

    /// Total packet-bearing server lines accepted into the incoming queue.
    pub fn incoming_received(&self) -> usize {
        self.incoming_received.load(Ordering::Relaxed)
    }

    /// The most recent connection error, or `None` after a successful connect.
    pub fn last_error(&self) -> Option<String> {
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl Drop for AprsIsClient {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

const INITIAL_RETRY_DELAY: Duration = Duration::from_secs(2);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(60);

fn next_retry_delay(current: Duration) -> Duration {
    current.saturating_mul(2).min(MAX_RETRY_DELAY)
}

fn connect(server: &str) -> Result<TcpStream, String> {
    let addrs: Vec<_> = server
        .to_socket_addrs()
        .map_err(|e| format!("resolve {server}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("resolve {server}: no addresses"));
    }
    let mut last_error = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
            Ok(stream) => return Ok(stream),
            Err(error) => last_error = Some(format!("connect {addr}: {error}")),
        }
    }
    Err(last_error.unwrap_or_else(|| format!("connect {server}: failed")))
}

fn client_loop(
    config: AprsIsConfig,
    rx: std::sync::mpsc::Receiver<String>,
    stop: Arc<AtomicBool>,
    _dropped: Arc<AtomicUsize>,
    connected: Arc<AtomicBool>,
    login_response: Arc<Mutex<Option<String>>>,
    incoming: Arc<Mutex<VecDeque<String>>>,
    incoming_dropped: Arc<AtomicUsize>,
    incoming_received: Arc<AtomicUsize>,
    last_error: Arc<Mutex<Option<String>>>,
) {
    let mut stream: Option<TcpStream> = None;
    let mut next_attempt = Instant::now();
    let mut retry_delay = INITIAL_RETRY_DELAY;
    let mut last_keepalive = Instant::now();
    let mut buf = [0u8; 1024];
    let mut pending: Vec<u8> = Vec::new();
    let mut pending_uploads: VecDeque<String> = VecDeque::new();
    while !stop.load(Ordering::Relaxed) {
        if stream.is_none() && Instant::now() >= next_attempt {
            match connect(config.server.trim()) {
                Ok(mut s) => {
                    let _ = s.set_read_timeout(Some(Duration::from_millis(100)));
                    let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
                    if s.write_all(config.login_line().as_bytes()).is_ok() {
                        stream = Some(s);
                        last_keepalive = Instant::now();
                        pending.clear();
                        *login_response.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        *last_error.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        incoming.lock().unwrap_or_else(|e| e.into_inner()).clear();
                        connected.store(true, Ordering::SeqCst);
                        retry_delay = INITIAL_RETRY_DELAY;
                    } else {
                        *last_error.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some("sending login line failed".into());
                        next_attempt = Instant::now() + retry_delay;
                        retry_delay = next_retry_delay(retry_delay);
                    }
                }
                Err(error) => {
                    *last_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    next_attempt = Instant::now() + retry_delay;
                    retry_delay = next_retry_delay(retry_delay);
                }
            }
        }

        let Some(s) = stream.as_mut() else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };

        // Drain server responses.  A read timeout is normal (no traffic).
        match s.read(&mut buf) {
            Ok(0) => {
                drop_connection(
                    &mut stream,
                    &connected,
                    &mut pending,
                    &mut next_attempt,
                    &last_error,
                    "server closed the connection",
                    &mut retry_delay,
                );
                continue;
            }
            Ok(n) => {
                pending.extend_from_slice(&buf[..n]);
                while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = pending.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line).trim().to_string();
                    if line.to_ascii_lowercase().starts_with("# logresp") {
                        *login_response.lock().unwrap_or_else(|e| e.into_inner()) = Some(line);
                    } else if !line.starts_with('#') && line.contains('>') && line.contains(':') {
                        incoming_received.fetch_add(1, Ordering::Relaxed);
                        let mut queue = incoming.lock().unwrap_or_else(|e| e.into_inner());
                        if queue.len() >= 256 {
                            queue.pop_front();
                            incoming_dropped.fetch_add(1, Ordering::Relaxed);
                        }
                        queue.push_back(line);
                    }
                }
                if pending.len() > 8192 {
                    pending.clear();
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut => {}
            Err(error) => {
                drop_connection(
                    &mut stream,
                    &connected,
                    &mut pending,
                    &mut next_attempt,
                    &last_error,
                    format!("read failed: {error}"),
                    &mut retry_delay,
                );
                continue;
            }
        }

        let mut failed = false;
        // Retry frames whose write failed on a previous connection first.
        while let Some(line) = pending_uploads.front() {
            let Some(s) = stream.as_mut() else {
                break;
            };
            if s.write_all(line.as_bytes()).is_err() {
                failed = true;
                break;
            }
            pending_uploads.pop_front();
        }
        if !failed {
            loop {
                match rx.try_recv() {
                    Ok(line) => {
                        if let Some(s) = stream.as_mut() {
                            if s.write_all(line.as_bytes()).is_err() {
                                pending_uploads.push_back(line);
                                failed = true;
                                break;
                            }
                        } else {
                            pending_uploads.push_back(line);
                            break;
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
        }
        if failed {
            drop_connection(
                &mut stream,
                &connected,
                &mut pending,
                &mut next_attempt,
                &last_error,
                "upload write failed",
                &mut retry_delay,
            );
            continue;
        }
        if last_keepalive.elapsed() >= Duration::from_secs(60) {
            if let Some(s) = stream.as_mut() {
                if s.write_all(b"# wavecore\r\n").is_err() {
                    drop_connection(
                        &mut stream,
                        &connected,
                        &mut pending,
                        &mut next_attempt,
                        &last_error,
                        "keepalive write failed",
                        &mut retry_delay,
                    );
                    continue;
                }
            }
            last_keepalive = Instant::now();
        }
    }
    // Best-effort flush of frames queued just before shutdown.
    if let Some(stream) = stream.as_mut() {
        while let Some(line) = pending_uploads.pop_front() {
            if stream.write_all(line.as_bytes()).is_err() {
                break;
            }
        }
        while let Ok(line) = rx.try_recv() {
            if stream.write_all(line.as_bytes()).is_err() {
                break;
            }
        }
        let _ = stream.flush();
    }
    connected.store(false, Ordering::SeqCst);
}

fn drop_connection(
    stream: &mut Option<TcpStream>,
    connected: &AtomicBool,
    pending: &mut Vec<u8>,
    next_attempt: &mut Instant,
    last_error: &Mutex<Option<String>>,
    reason: impl Into<String>,
    retry_delay: &mut Duration,
) {
    *stream = None;
    connected.store(false, Ordering::SeqCst);
    pending.clear();
    *last_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.into());
    *next_attempt = Instant::now() + *retry_delay;
    *retry_delay = next_retry_delay(*retry_delay);
}

/// Gating state for relaying APRS-IS messages addressed to stations
/// recently heard on RF.
pub struct MessageGate {
    heard: HashMap<String, Instant>,
    recent: VecDeque<(u64, Instant)>,
    heard_window: Duration,
    dedupe: Duration,
}

impl MessageGate {
    pub fn new(heard_window: Duration, dedupe: Duration) -> Self {
        Self {
            heard: HashMap::new(),
            recent: VecDeque::new(),
            heard_window,
            dedupe,
        }
    }

    /// Record a station heard on RF at `now`, pruning entries older than the
    /// heard window so the table stays bounded on long-running daemons.
    pub fn note_heard(&mut self, source: &str, now: Instant) {
        let window = self.heard_window;
        self.heard
            .retain(|_, seen| now.saturating_duration_since(*seen) <= window);
        let key = source.trim().to_ascii_uppercase();
        if !key.is_empty() {
            self.heard.insert(key, now);
        }
    }

    /// Note an AX.25 frame heard on RF: records its source as heard and its
    /// body as recently seen so an APRS-IS copy of the same frame is not
    /// gated back onto RF (loop prevention).
    pub fn note_rf_frame(&mut self, frame: &Ax25Frame, now: Instant) {
        self.note_heard(&frame.src.display(), now);
        if self.dedupe.is_zero() {
            return;
        }
        let key = frame.body_key();
        self.prune_recent(now);
        if !self.recent.iter().any(|&(k, _)| k == key) {
            if self.recent.len() >= 2048 {
                self.recent.pop_front();
            }
            self.recent.push_back((key, now));
        }
    }

    fn prune_recent(&mut self, now: Instant) {
        while let Some(&(_, seen)) = self.recent.front() {
            if now.saturating_duration_since(seen) > self.dedupe {
                self.recent.pop_front();
            } else {
                break;
            }
        }
    }

    /// Decide whether an APRS-IS TNC2 line should be gated to RF, returning
    /// the on-air UI frame bytes (path `TCPIP*`) when it should.
    pub fn gate_line(
        &mut self,
        line: &str,
        own_call: Option<&Callsign>,
        now: Instant,
    ) -> Option<Vec<u8>> {
        let frame = crate::ax25::parse_tnc2(line).ok()?;
        if let Some(own) = own_call
            && frame.src.call.eq_ignore_ascii_case(&own.call)
            && frame.src.ssid == own.ssid
        {
            return None;
        }
        let packet = aprs::parse_ax25(&frame);
        let message = packet.message?;
        if message.bulletin {
            return None;
        }
        let addressee = message.addressee.trim().to_ascii_uppercase();
        let heard_at = self.heard.get(&addressee).copied()?;
        if now.saturating_duration_since(heard_at) > self.heard_window {
            return None;
        }
        if !self.dedupe.is_zero() {
            let key = frame.body_key();
            self.prune_recent(now);
            if self.recent.iter().any(|&(k, _)| k == key) {
                return None;
            }
            if self.recent.len() >= 2048 {
                self.recent.pop_front();
            }
            self.recent.push_back((key, now));
        }
        Some(crate::ax25::build_ui_frame(
            (&frame.src.call, frame.src.ssid),
            (&frame.dest.call, frame.dest.ssid),
            &[("TCPIP", 0, true)],
            &frame.info,
        ))
    }
}

/// Bind a local listener for tests without depending on a fixed port.
#[cfg(test)]
fn loopback_listener() -> (std::net::TcpListener, String) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("binding loopback listener");
    let addr = listener.local_addr().expect("listener address");
    (listener, addr.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::build_ui_frame;

    fn frame(info: &[u8]) -> Ax25Frame {
        frame_with_path(info, &[("WIDE1", 1, true), ("WIDE2", 1, false)])
    }

    fn frame_with_path(info: &[u8], path: &[(&str, u8, bool)]) -> Ax25Frame {
        let raw = build_ui_frame(("N0CALL", 9), ("APRS", 0), path, info);
        Ax25Frame::parse(&raw).unwrap()
    }

    #[test]
    fn login_line_includes_filter_when_present() {
        let cfg = AprsIsConfig {
            server: "rotate.aprs2.net:14580".into(),
            login: Callsign::parse("N0CALL-9").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        assert_eq!(
            cfg.login_line(),
            "user N0CALL-9 pass -1 vers wavecore 0.1\r\n"
        );
        let cfg = AprsIsConfig {
            filter: "t/m/100".into(),
            passcode: 12345,
            ..cfg
        };
        assert_eq!(
            cfg.login_line(),
            "user N0CALL-9 pass 12345 vers wavecore 0.1 filter t/m/100\r\n"
        );
    }

    #[test]
    fn config_validation_checks_server_passcode_and_filter() {
        let mut cfg = AprsIsConfig {
            server: DEFAULT_SERVER.into(),
            login: Callsign::parse("N0CALL-9").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        assert!(cfg.validate().is_ok());

        for bad in ["", "hostonly", "host:", "host:0", ":14580", "host:abc"] {
            cfg.server = bad.into();
            assert!(cfg.validate().is_err(), "server {bad:?} should fail");
        }
        cfg.server = "127.0.0.1:14580".into();
        for passcode in [-2, 32768] {
            cfg.passcode = passcode;
            assert!(cfg.validate().is_err(), "passcode {passcode} should fail");
        }
        cfg.passcode = 1;
        cfg.filter = "t/m\nuser evil".into();
        assert!(cfg.validate().is_err());
        cfg.filter.clear();
        cfg.login = Callsign {
            call: "N0CALL\r\n#evil".into(),
            ssid: 0,
        };
        assert!(cfg.validate().is_err());
        cfg.login = Callsign {
            call: "N0CALL".into(),
            ssid: 20,
        };
        assert!(cfg.validate().is_err());
        cfg.login = Callsign::parse("N0CALL-9").unwrap();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn tnc2_line_formats_aprs_distance_path_and_rejects_non_aprs() {
        let f = frame(b"!4903.50N/07201.75W>open");
        assert_eq!(
            tnc2_line(&f).as_deref(),
            Some("N0CALL-9>APRS,WIDE1-1*,WIDE2-1:!4903.50N/07201.75W>open\r\n")
        );

        let multi = frame_with_path(
            b"!4903.50N/07201.75W>multi",
            &[("DIGI1", 0, true), ("DIGI2", 0, true), ("WIDE2", 1, false)],
        );
        assert_eq!(
            tnc2_line(&multi).as_deref(),
            Some("N0CALL-9>APRS,DIGI1,DIGI2*,WIDE2-1:!4903.50N/07201.75W>multi\r\n")
        );

        let non_aprs = frame(b"\x01opaque");
        assert!(tnc2_line(&non_aprs).is_none());

        let with_cr = frame(b"!4903.50N/07201.75W>bad\r\n");
        assert!(tnc2_line(&with_cr).is_none());
    }

    #[test]
    fn client_logs_in_and_uploads_frames() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: 1234,
            filter: "t/m".into(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let login = read_line(&mut stream);
        assert_eq!(
            login,
            "user N0CALL-5 pass 1234 vers wavecore 0.1 filter t/m\r\n"
        );

        let f = frame(b"!4903.50N/07201.75W>via tcp");
        assert!(client.upload_frame(&f));
        let uploaded = read_line(&mut stream);
        assert_eq!(
            uploaded,
            "N0CALL-9>APRS,WIDE1-1*,WIDE2-1:!4903.50N/07201.75W>via tcp\r\n"
        );
        assert_eq!(client.dropped(), 0);
    }

    #[test]
    fn client_skips_frames_from_the_login_callsign() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-9").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        let own = frame(b"!4903.50N/07201.75W>own");
        assert!(!client.upload_frame(&own));
    }

    #[test]
    fn passcode_matches_known_aprs_is_vectors() {
        assert_eq!(passcode("N0CALL"), Some(13023));
        assert_eq!(passcode("N0CALL-9"), Some(13023));
        assert_eq!(passcode("n0call-1"), Some(13023));
        assert_eq!(passcode("W1AW"), passcode("W1AW-10"));
        assert!(passcode("").is_none());
        assert!(passcode("-1").is_none());
        assert!(passcode("TOOLONG1").is_none());
        assert!(passcode("N0 CALL").is_none());
    }

    #[test]
    fn dropped_upload_is_not_marked_as_seen() {
        let config = AprsIsConfig {
            server: "127.0.0.1:1".into(),
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let now = Instant::now();
        for i in 0..256 {
            let f = frame(format!("!4903.50N/07201.75W>fill{i}").as_bytes());
            assert!(client.upload_frame_at(&f, now), "upload {i} should queue");
        }
        let overflow = frame(b"!4903.50N/07201.75W>overflow");
        assert!(!client.upload_frame_at(&overflow, now));
        assert_eq!(client.dropped(), 1);
        assert!(!client.upload_frame_at(&overflow, now));
        assert_eq!(client.dropped(), 2, "dropped frame must be retryable");
        assert_eq!(client.duplicates(), 0);
    }

    #[test]
    fn duplicate_bodies_are_suppressed_within_the_window() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        let f = frame(b"!4903.50N/07201.75W>dedupe");
        let t0 = Instant::now();
        assert!(client.upload_frame_at(&f, t0));
        // Same body, different digipeater path, still inside the window.
        let raw = build_ui_frame(
            ("N0CALL", 9),
            ("APRS", 0),
            &[("OTHER", 0, true)],
            b"!4903.50N/07201.75W>dedupe",
        );
        let other_path = Ax25Frame::parse(&raw).unwrap();
        assert!(!client.upload_frame_at(&other_path, t0 + Duration::from_secs(5)));
        assert_eq!(client.duplicates(), 1);
        assert_eq!(client.uploaded(), 1);
        // After the window it may be uploaded again.
        assert!(client.upload_frame_at(&f, t0 + Duration::from_secs(31)));
        assert_eq!(client.uploaded(), 2);
    }

    #[test]
    fn client_reports_connection_and_login_response() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: 1234,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        stream
            .write_all(b"# logresp N0CALL-5 verified, server T2TEST\r\n")
            .unwrap();
        stream.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline
            && !(client.connected() && client.login_response().is_some())
        {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(client.connected());
        assert_eq!(
            client.login_response().as_deref(),
            Some("# logresp N0CALL-5 verified, server T2TEST")
        );
        drop(stream);
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && client.connected() {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!client.connected(), "disconnect must clear connected state");
        assert!(
            client
                .last_error()
                .is_some_and(|error| error.contains("closed")),
            "disconnect reason should be recorded: {:?}",
            client.last_error()
        );
    }

    #[test]
    fn own_source_upload_is_opt_in() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-9").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        let own = frame(b"!4903.50N/07201.75W>own beacon");
        assert!(!client.upload_frame(&own), "RF path skips own source");
        assert!(client.upload_own_frame(&own), "own beacon is uploaded");
        assert_eq!(client.uploaded(), 1);
    }

    #[test]
    fn incoming_server_lines_are_queued_and_tcpip_uploads_skipped() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        stream
            .write_all(b"# comment\r\nW1ABC>APRS::N0CALL-5 :hello{1\r\n")
            .unwrap();
        stream.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut lines = Vec::new();
        while Instant::now() < deadline && lines.is_empty() {
            lines = client.take_incoming();
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(lines, vec!["W1ABC>APRS::N0CALL-5 :hello{1".to_string()]);

        // Frames carrying TCPIP in their path are not uploaded back to IS.
        let raw = build_ui_frame(
            ("W1ABC", 0),
            ("APRS", 0),
            &[("TCPIP", 0, true)],
            b"!4903.50N/07201.75W>tcpip",
        );
        let frame = Ax25Frame::parse(&raw).unwrap();
        assert!(tnc2_line(&frame).is_none());
    }

    #[test]
    fn incoming_queue_caps_and_counts_dropped_lines() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        let mut batch = String::new();
        for i in 0..260 {
            batch.push_str(&format!("W1ABC>APRS::N0CALL-5 :m{i:03}\r\n"));
        }
        stream.write_all(batch.as_bytes()).unwrap();
        stream.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && client.incoming_pending() < 256 {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(client.incoming_pending(), 256);
        assert_eq!(client.incoming_dropped(), 4);
        assert_eq!(client.incoming_received(), 260);
        let lines = client.take_incoming();
        assert_eq!(lines.len(), 256);
        assert_eq!(lines.first().unwrap(), "W1ABC>APRS::N0CALL-5 :m004");
        assert_eq!(lines.last().unwrap(), "W1ABC>APRS::N0CALL-5 :m259");
        assert_eq!(client.incoming_pending(), 0);
    }

    #[test]
    fn reconnect_clears_stale_incoming_lines() {
        let (listener, addr) = loopback_listener();
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::from_secs(30),
        };
        let client = AprsIsClient::start(config).expect("start client");
        let (mut stream, _) = listener.accept().expect("client connects");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut stream);
        stream
            .write_all(b"W1ABC>APRS::N0CALL-5 :stale{1\r\n")
            .unwrap();
        stream.flush().unwrap();
        // Leave the line queued (do not call take_incoming yet), then drop
        // the server side so the client reconnects.
        thread::sleep(Duration::from_millis(100));
        drop(stream);
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && client.connected() {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!client.connected());

        // Wait for the reconnect (initial retry delay is 2 s).
        listener.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut second = None;
        while Instant::now() < deadline && second.is_none() {
            match listener.accept() {
                Ok((s, _)) => second = Some(s),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(20));
                }
                Err(e) => panic!("accept failed: {e}"),
            }
        }
        let mut second = second.expect("client reconnects");
        second.set_nonblocking(false).unwrap();
        second
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let _ = read_line(&mut second);
        assert!(
            client.take_incoming().is_empty(),
            "lines from the dropped connection must not leak into the new session"
        );

        second
            .write_all(b"W2XYZ>APRS::N0CALL-5 :fresh{2\r\n")
            .unwrap();
        second.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut lines = Vec::new();
        while Instant::now() < deadline && lines.is_empty() {
            lines = client.take_incoming();
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(lines, vec!["W2XYZ>APRS::N0CALL-5 :fresh{2".to_string()]);
    }

    #[test]
    fn message_gate_requires_recently_heard_non_bulletin_addressee() {
        let now = Instant::now();
        let mut gate = MessageGate::new(Duration::from_secs(1800), Duration::from_secs(30));
        gate.note_heard("M0ABC-9", now);
        let line = "W1AW>APRS::M0ABC-9  :hello{1";
        let raw = gate
            .gate_line(line, None, now + Duration::from_secs(5))
            .expect("gated");
        let frame = Ax25Frame::parse(&raw).unwrap();
        assert_eq!(frame.src.call, "W1AW");
        assert_eq!(frame.dest.call, "APRS");
        assert_eq!(frame.digipeaters.len(), 1);
        assert_eq!(frame.digipeaters[0].call, "TCPIP");
        assert!(frame.digipeaters[0].c_bit);
        assert_eq!(frame.info, b":M0ABC-9  :hello{1");

        // Duplicate body, unknown addressee, bulletin, expired hear, own
        // source, non-message and TCPIP-path lines are all refused.
        assert!(
            gate.gate_line(line, None, now + Duration::from_secs(6))
                .is_none()
        );
        assert!(
            gate.gate_line("W1AW>APRS::OTHER-1   :hello{2", None, now)
                .is_none()
        );
        assert!(
            gate.gate_line("W1AW>APRS::BLN1     :bulletin", None, now)
                .is_none()
        );
        assert!(
            gate.gate_line(
                "W1AW>APRS::M0ABC-9  :late{3",
                None,
                now + Duration::from_secs(1801)
            )
            .is_none()
        );
        let own = Callsign::parse("W1AW").unwrap();
        gate.note_heard("M0ABC-9", now);
        assert!(
            gate.gate_line("W1AW>APRS::M0ABC-9  :own{4", Some(&own), now)
                .is_none()
        );
        assert!(
            gate.gate_line("W1AW>APRS:!4903.50N/07201.75W>not a message", None, now)
                .is_none()
        );
        // Internet-origin messages carrying TCPIP* must still be gated; the
        // RF transmission uses TCPIP* and the uploader refuses TCPIP* paths.
        let looped = gate
            .gate_line("W1AW>APRS,TCPIP*::M0ABC-9  :loop{5", None, now)
            .expect("TCPIP-path IS message should still gate");
        let looped = Ax25Frame::parse(&looped).unwrap();
        assert_eq!(looped.digipeaters.len(), 1);
        assert_eq!(looped.digipeaters[0].call, "TCPIP");
        assert_eq!(looped.info, b":M0ABC-9  :loop{5");
    }

    #[test]
    fn message_gate_does_not_repeat_rf_heard_frames_from_is() {
        let now = Instant::now();
        let mut gate = MessageGate::new(Duration::from_secs(1800), Duration::from_secs(30));
        let line = "W1AW>APRS::M0ABC-9  :hello{1";
        let frame = crate::ax25::parse_tnc2(line).expect("TNC2");
        gate.note_heard("M0ABC-9", now);
        gate.note_rf_frame(&frame, now);
        // Same body arriving from APRS-IS must not be gated back to RF.
        assert!(
            gate.gate_line(line, None, now + Duration::from_secs(1))
                .is_none()
        );
        // A different message to the same station is still gated.
        let raw = gate
            .gate_line(
                "W1AW>APRS::M0ABC-9  :other{2",
                None,
                now + Duration::from_secs(2),
            )
            .expect("different message gated");
        assert_eq!(Ax25Frame::parse(&raw).unwrap().info, b":M0ABC-9  :other{2");
    }

    #[test]
    fn message_gate_prunes_expired_heard_entries() {
        let now = Instant::now();
        let mut gate = MessageGate::new(Duration::from_secs(60), Duration::ZERO);
        gate.note_heard("OLD-1", now);
        gate.note_heard("NEW-2", now + Duration::from_secs(61));
        assert_eq!(gate.heard.len(), 1);
        assert!(gate.heard.contains_key("NEW-2"));
        assert!(!gate.heard.contains_key("OLD-1"));
    }

    #[test]
    fn client_reports_connection_errors() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        let config = AprsIsConfig {
            server: addr,
            login: Callsign::parse("N0CALL-5").unwrap(),
            passcode: -1,
            filter: String::new(),
            dedupe: Duration::ZERO,
        };
        let client = AprsIsClient::start(config).expect("start client");
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && client.last_error().is_none() {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            client.last_error().is_some(),
            "connection error should be reported"
        );
        assert!(!client.connected());
    }

    #[test]
    fn reconnect_delay_doubles_and_caps() {
        let mut delay = INITIAL_RETRY_DELAY;
        assert_eq!(delay, Duration::from_secs(2));
        delay = next_retry_delay(delay);
        assert_eq!(delay, Duration::from_secs(4));
        delay = next_retry_delay(delay);
        assert_eq!(delay, Duration::from_secs(8));
        assert_eq!(
            next_retry_delay(Duration::from_secs(40)),
            Duration::from_secs(60)
        );
        assert_eq!(
            next_retry_delay(Duration::from_secs(60)),
            Duration::from_secs(60)
        );
    }

    fn read_line(stream: &mut TcpStream) -> String {
        let mut out = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            match stream.read(&mut byte) {
                Ok(0) => break,
                Ok(_) => {
                    out.push(byte[0]);
                    if byte[0] == b'\n' {
                        break;
                    }
                }
                Err(e) => panic!("reading from test server: {e}"),
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}
