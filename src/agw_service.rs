//! AGWPE protocol service: the bridge between AGW clients and [`Station`].
//!
//! Clients send AGW messages ('X' register, 'C' connect, 'D' data, 'M'/'V'
//! unproto, 'K' raw transmit, and the housekeeping requests).  This service
//! keeps per-client raw/monitor subscriptions, drives the connected-mode
//! [`Station`], queues outbound AGW messages addressed to the right client,
//! and produces AX.25 frames for the modulator.
//!
//! It is transport-independent and clock-free, which makes the whole AGW
//! server testable without sockets, audio hardware or a radio.

use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(unix)]
use std::time::UNIX_EPOCH;
use std::time::{Duration, SystemTime};

use crate::agw::{self, AgwMessage};
use crate::ax25::{Ax25Frame, build_frame};
use crate::link::{Callsign, DisconnectReason};
use crate::net::ClientId;
use crate::station::{Station, StationConfig, StationError, StationEvent};

#[derive(Clone, Debug)]
pub struct AgwServiceConfig {
    pub station: StationConfig,
    pub tx_delay: Duration,
    pub tx_tail: Duration,
    pub persist: u8,
    pub slot_time: Duration,
}

impl Default for AgwServiceConfig {
    fn default() -> Self {
        Self {
            station: StationConfig::default(),
            tx_delay: Duration::from_millis(300),
            tx_tail: Duration::from_millis(100),
            persist: 63,
            slot_time: Duration::from_millis(100),
        }
    }
}

#[derive(Clone, Debug)]
struct HeardEntry {
    first: SystemTime,
    last: SystemTime,
    count: u32,
}

/// The most stations retained for AGWPE 'H' heard-list replies.
const HEARD_CAPACITY: usize = 100;

pub struct AgwService {
    cfg: AgwServiceConfig,
    station: Station,
    raw_listeners: HashSet<ClientId>,
    monitor_listeners: HashSet<ClientId>,
    heard: HashMap<Callsign, HeardEntry>,
    started: SystemTime,
    outbound: VecDeque<(ClientId, AgwMessage)>,
    log: VecDeque<String>,
}

impl AgwService {
    pub fn new(cfg: AgwServiceConfig) -> Self {
        let station = Station::new(cfg.station.clone());
        Self {
            cfg,
            station,
            raw_listeners: HashSet::new(),
            monitor_listeners: HashSet::new(),
            heard: HashMap::new(),
            started: SystemTime::now(),
            outbound: VecDeque::new(),
            log: VecDeque::new(),
        }
    }

    pub fn station(&self) -> &Station {
        &self.station
    }

    pub fn port(&self) -> u8 {
        self.station.port()
    }

    pub fn take_tx(&mut self) -> Vec<Vec<u8>> {
        let frames = self.station.take_tx();
        for frame in &frames {
            self.monitor_tx(frame);
        }
        frames
    }

    /// Send a monitor 'T' copy of a frame this station is about to transmit.
    /// The daemon calls this for KISS-originated frames too, so monitor
    /// subscribers see every transmission on the port.
    pub fn monitor_tx(&mut self, raw: &[u8]) {
        if self.monitor_listeners.is_empty() {
            return;
        }
        let Ok(frame) = Ax25Frame::parse(raw) else {
            return;
        };
        let msg = agw::monitor_rx_kind(
            self.port(),
            b'T',
            &frame.src.display(),
            &frame.dest.display(),
            &monitor_text(&frame),
        );
        for client in &self.monitor_listeners {
            self.outbound.push_back((*client, msg.clone()));
        }
    }

    pub fn take_outbound(&mut self) -> Vec<(ClientId, AgwMessage)> {
        self.outbound.drain(..).collect()
    }

    /// Drain diagnostic lines (protocol errors, malformed client requests).
    pub fn take_log(&mut self) -> Vec<String> {
        self.log.drain(..).collect()
    }

    /// Handle one message from a client.
    pub fn handle(&mut self, client: ClientId, msg: &AgwMessage, now: Duration) {
        match msg.kind() {
            agw::AGW_VERSION_REQ => {
                self.send(client, agw::version_reply());
            }
            agw::AGW_PORT_REQ => {
                let info = format!("1;Port{} softmodem;", self.port() + 1);
                self.send(client, agw::ports_reply(&info));
            }
            agw::AGW_PORT_CAPS_REQ => {
                let caps = agw::port_caps_reply(
                    msg.header.port,
                    (self.cfg.tx_delay.as_millis() / 10).min(255) as u8,
                    (self.cfg.tx_tail.as_millis() / 10).min(255) as u8,
                    self.cfg.persist,
                    (self.cfg.slot_time.as_millis() / 10).min(255) as u8,
                    self.cfg.station.link.window.min(127) as u8,
                );
                self.send(client, caps);
            }
            agw::AGW_RAW_TOGGLE => {
                toggle(&mut self.raw_listeners, client);
            }
            agw::AGW_MONITOR_TOGGLE => {
                toggle(&mut self.monitor_listeners, client);
            }
            agw::AGW_REGISTER => self.register(client, msg),
            agw::AGW_UNREGISTER => {
                if let Ok(call) = Callsign::parse(msg.from_call()) {
                    self.station.unregister(client, &call);
                }
            }
            agw::AGW_CONNECT | agw::AGW_CONNECT_PID => {
                let pid = if msg.kind() == agw::AGW_CONNECT_PID {
                    msg.header.pid
                } else {
                    0xF0
                };
                self.connect(client, msg, Vec::new(), pid, now);
            }
            agw::AGW_CONNECT_VIA => {
                let via = match parse_via(&msg.data) {
                    Ok((v, _used)) => v,
                    Err(e) => {
                        self.log.push_back(e);
                        return;
                    }
                };
                self.connect(client, msg, via, 0xF0, now);
            }
            agw::AGW_SEND_CONNECTED => {
                let (Ok(local), Ok(remote)) = (
                    Callsign::parse(msg.from_call()),
                    Callsign::parse(msg.to_call()),
                ) else {
                    self.log
                        .push_back("connected data with invalid callsign".to_string());
                    return;
                };
                if let Err(e) =
                    self.station
                        .send_data(client, &local, &remote, msg.header.pid, &msg.data, now)
                {
                    self.log.push_back(format!("send data: {e}"));
                }
                self.drain_events();
            }
            agw::AGW_DISCONNECT => {
                let (Ok(local), Ok(remote)) = (
                    Callsign::parse(msg.from_call()),
                    Callsign::parse(msg.to_call()),
                ) else {
                    return;
                };
                if let Err(e) = self.station.disconnect(client, &local, &remote, now) {
                    self.log.push_back(format!("disconnect: {e}"));
                    self.send(
                        client,
                        agw::disconnected(
                            self.port(),
                            &remote.display(),
                            &local.display(),
                            &format!("*** DISCONNECTED From Station {} ({e})\r", remote),
                        ),
                    );
                }
                self.drain_events();
            }
            agw::AGW_UNPROTO_XMIT => {
                self.send_unproto(client, msg);
            }
            agw::AGW_VIA_XMIT => {
                let (via, info_offset) = match parse_via(&msg.data) {
                    Ok(parsed) => parsed,
                    Err(e) => {
                        self.log.push_back(e);
                        return;
                    }
                };
                self.send_unproto_with(info_offset, msg, &via);
            }
            agw::AGW_RAW_XMIT => {
                if msg.data.len() < 2 {
                    self.log
                        .push_back("raw transmit without port byte".to_string());
                    return;
                }
                self.station.push_raw_tx(msg.data[1..].to_vec());
            }
            agw::AGW_OUTSTANDING_PORT => {
                let count = self.station.total_outstanding() as u32;
                let mut reply = AgwMessage::new(
                    agw::AGW_OUTSTANDING_PORT,
                    msg.header.port,
                    "",
                    "",
                    0,
                    count.to_le_bytes().to_vec(),
                );
                reply.header.user = msg.header.user;
                self.send(client, reply);
            }
            agw::AGW_OUTSTANDING_CALL => {
                let (Ok(local), Ok(remote)) = (
                    Callsign::parse(msg.from_call()),
                    Callsign::parse(msg.to_call()),
                ) else {
                    return;
                };
                let count = self.station.outstanding(&local, &remote).unwrap_or(0) as u32;
                self.send(
                    client,
                    agw::outstanding_reply(self.port(), &local.display(), &remote.display(), count),
                );
            }
            agw::AGW_HEARD => self.send_heard(client),
            agw::AGW_LOGIN => {}
            _ => {
                self.log
                    .push_back(format!("unsupported AGW message '{}'", msg.kind() as char));
            }
        }
    }

    /// Feed one received AX.25 frame (without FCS).
    pub fn receive_ax25(&mut self, raw: &[u8], now: Duration) {
        if let Ok((addrs, _)) = crate::ax25::parse_address_field(raw) {
            let src = Callsign::from_address(&addrs[1]);
            // A receiver often hears its own transmitter.  Do not reflect
            // those frames back to clients as received data.
            if !self.station.is_local_call(&src) {
                self.note_heard(&src, now);
                self.deliver_received(raw);
            }
        }
        self.station.receive(raw, now);
        self.drain_events();
    }

    /// Pause T1 while the channel is busy (another station transmitting).
    pub fn set_channel_busy(&mut self, busy: bool, now: Duration) {
        self.station.set_channel_busy(busy, now);
    }

    /// Run link timers.
    pub fn poll(&mut self, now: Duration) {
        self.station.poll(now);
        self.drain_events();
    }

    /// Client closed its TCP connection: tear down its links and registry.
    pub fn client_gone(&mut self, client: ClientId, now: Duration) {
        self.raw_listeners.remove(&client);
        self.monitor_listeners.remove(&client);
        for (local, remote) in self.station.links_owned_by(client) {
            let _ = self.station.disconnect(client, &local, &remote, now);
        }
        let calls: Vec<String> = self
            .station
            .registered_callsigns()
            .filter(|(_, owner)| *owner == client)
            .map(|(call, _)| call.to_string())
            .collect();
        for call in calls {
            if let Ok(c) = Callsign::parse(&call) {
                self.station.unregister(client, &c);
            }
        }
        self.drain_events();
    }

    // -- internals ------------------------------------------------------------

    fn register(&mut self, client: ClientId, msg: &AgwMessage) {
        if msg.header.port != self.port() {
            self.send(
                client,
                agw::register_reply(msg.header.port, msg.from_call(), false),
            );
            return;
        }
        let ok = match Callsign::parse(msg.from_call()) {
            Ok(call) => self.station.register(client, &call),
            Err(_) => false,
        };
        self.send(
            client,
            agw::register_reply(msg.header.port, msg.from_call(), ok),
        );
    }

    fn connect(
        &mut self,
        client: ClientId,
        msg: &AgwMessage,
        via: Vec<(Callsign, bool)>,
        pid: u8,
        now: Duration,
    ) {
        if msg.header.port != self.port() {
            self.send(
                client,
                agw::disconnected(
                    self.port(),
                    msg.to_call(),
                    msg.from_call(),
                    "*** DISCONNECTED invalid port\r",
                ),
            );
            return;
        }
        let (Ok(local), Ok(remote)) = (
            Callsign::parse(msg.from_call()),
            Callsign::parse(msg.to_call()),
        ) else {
            self.send(
                client,
                agw::disconnected(
                    self.port(),
                    msg.to_call(),
                    msg.from_call(),
                    "*** DISCONNECTED invalid callsign\r",
                ),
            );
            return;
        };
        match self.station.connect(client, &local, &remote, via, pid, now) {
            Ok(()) => self.drain_events(),
            Err(e) => {
                self.log.push_back(format!("connect: {e}"));
                let text = match e {
                    StationError::NotRegistered(_) => {
                        format!("*** DISCONNECTED No such callsign {}\r", local)
                    }
                    _ => format!("*** DISCONNECTED From Station {remote} ({e})\r"),
                };
                self.send(
                    client,
                    agw::disconnected(self.port(), &remote.display(), &local.display(), &text),
                );
            }
        }
    }

    fn send_unproto(&mut self, _client: ClientId, msg: &AgwMessage) {
        // 'M' carries the information field directly.
        self.send_unproto_with(0, msg, &[]);
    }

    fn send_unproto_with(
        &mut self,
        info_offset: usize,
        msg: &AgwMessage,
        via: &[(Callsign, bool)],
    ) {
        let (Ok(local), Ok(remote)) = (
            Callsign::parse(msg.from_call()),
            Callsign::parse(msg.to_call()),
        ) else {
            self.log
                .push_back("unproto frame with invalid callsign".to_string());
            return;
        };
        if info_offset > msg.data.len() {
            self.log
                .push_back("unproto frame truncated before information field".to_string());
            return;
        }
        let info = &msg.data[info_offset..];
        let digis: Vec<(&str, u8, bool)> = via
            .iter()
            .map(|(c, h)| (c.call.as_str(), c.ssid, *h))
            .collect();
        let pid = if msg.header.pid == 0 {
            0xF0
        } else {
            msg.header.pid
        };
        let frame = build_frame(
            (&local.call, local.ssid),
            (&remote.call, remote.ssid),
            &digis,
            &[0x03],
            Some(pid),
            info,
            true,
        );
        self.station.push_raw_tx(frame);
    }

    fn drain_events(&mut self) {
        for event in self.station.take_events() {
            match event {
                // UI and connected frames were already delivered to raw and
                // monitor subscribers by receive_ax25().
                StationEvent::Ui { .. } => {}
                StationEvent::Connected {
                    owner,
                    local,
                    remote,
                    incoming,
                } => {
                    let text = if incoming {
                        format!("*** CONNECTED To Station {remote}\r")
                    } else {
                        format!("*** CONNECTED With Station {remote}\r")
                    };
                    self.send(
                        owner,
                        agw::connected(self.port(), &remote.display(), &local.display(), &text),
                    );
                }
                StationEvent::Reset { .. } => {}
                StationEvent::Disconnected {
                    owner,
                    local,
                    remote,
                    reason,
                } => {
                    let text = match reason {
                        DisconnectReason::Timeout => {
                            format!("*** DISCONNECTED RETRYOUT With {remote}\r")
                        }
                        _ => format!("*** DISCONNECTED From Station {remote}\r"),
                    };
                    self.send(
                        owner,
                        agw::disconnected(self.port(), &remote.display(), &local.display(), &text),
                    );
                }
                StationEvent::Data {
                    owner,
                    local,
                    remote,
                    pid,
                    data,
                } => {
                    self.send(
                        owner,
                        agw::rx_data(self.port(), &remote.display(), &local.display(), pid, &data),
                    );
                }
                StationEvent::ProtocolError {
                    owner,
                    local,
                    remote,
                    message,
                } => {
                    self.log.push_back(format!(
                        "link {} -> {}: {message}",
                        local.display(),
                        remote.display()
                    ));
                    let _ = owner;
                }
            }
        }
    }

    /// Send one received frame to the raw and monitor subscribers.
    fn deliver_received(&mut self, data: &[u8]) {
        let Ok(frame) = Ax25Frame::parse(data) else {
            return;
        };
        let from = frame.src.display();
        let to = frame.dest.display();
        if !self.raw_listeners.is_empty() {
            let msg = agw::raw_rx(self.port(), &from, &to, data);
            for client in &self.raw_listeners {
                self.outbound.push_back((*client, msg.clone()));
            }
        }
        if !self.monitor_listeners.is_empty() {
            // AGWPE monitor kinds: U = unnumbered, I = connected information,
            // S = supervisory, T = own transmission.
            let kind = match frame.kind() {
                crate::ax25::FrameKind::Information => b'I',
                crate::ax25::FrameKind::Supervisory => b'S',
                crate::ax25::FrameKind::Unnumbered => {
                    if frame.is_ui() {
                        b'U'
                    } else {
                        b'S'
                    }
                }
            };
            let msg = agw::monitor_rx_kind(self.port(), kind, &from, &to, &monitor_text(&frame));
            for client in &self.monitor_listeners {
                self.outbound.push_back((*client, msg.clone()));
            }
        }
    }

    fn note_heard(&mut self, call: &Callsign, now: Duration) {
        let at = self.started + now;
        if let Some(entry) = self.heard.get_mut(call) {
            entry.last = at;
            entry.count = entry.count.saturating_add(1);
            return;
        }
        if self.heard.len() >= HEARD_CAPACITY {
            if let Some(oldest) = self
                .heard
                .iter()
                .min_by_key(|(_, entry)| entry.last)
                .map(|(call, _)| call.clone())
            {
                self.heard.remove(&oldest);
            }
        }
        self.heard.insert(
            call.clone(),
            HeardEntry {
                first: at,
                last: at,
                count: 1,
            },
        );
    }

    /// Answer an AGWPE 'H' request with one frame per heard station.  Each
    /// frame carries a NUL-terminated text field followed by two 16-byte
    /// little-endian Windows SYSTEMTIME values (first and last heard).
    fn send_heard(&mut self, client: ClientId) {
        let mut entries: Vec<(Callsign, HeardEntry)> = self
            .heard
            .iter()
            .map(|(call, entry)| (call.clone(), entry.clone()))
            .collect();
        entries.sort_by_key(|(_, entry)| entry.last);
        for (call, entry) in entries {
            let mut data = format!("{} heard {} times", call.display(), entry.count).into_bytes();
            data.push(0);
            data.extend_from_slice(&systemtime_bytes(entry.first));
            data.extend_from_slice(&systemtime_bytes(entry.last));
            self.send(
                client,
                AgwMessage::new(agw::AGW_HEARD, self.port(), "", "", 0, data),
            );
        }
    }

    fn send(&mut self, client: ClientId, msg: AgwMessage) {
        self.outbound.push_back((client, msg));
    }
}

/// Monitor text with the control-frame type appended, so an AGWPE monitor
/// shows `... [SABM]`, `... [UA]`, `... [REJ]` and so on instead of only the
/// bare address field.
fn monitor_text(frame: &Ax25Frame) -> String {
    let mut text = frame.to_monitor_string();
    if !frame.is_ui() && frame.kind() != crate::ax25::FrameKind::Information {
        if let Some(label) = control_label(frame.control) {
            text.push_str(&format!(" [{label}]"));
        }
    }
    text
}

fn control_label(control: u8) -> Option<&'static str> {
    if control & 0x01 == 0 {
        return None; // I frame
    }
    if control & 0x03 == 0x01 {
        return Some(match control & 0x0F {
            0x01 => "RR",
            0x05 => "RNR",
            0x09 => "REJ",
            0x0D => "SREJ",
            _ => "S",
        });
    }
    Some(match control & 0xEF {
        0x2F => "SABM",
        0x6F => "SABME",
        0x43 => "DISC",
        0x0F => "DM",
        0x63 => "UA",
        0x87 => "FRMR",
        0xAF => "XID",
        0xE3 => "TEST",
        0x03 => "UI",
        _ => "U",
    })
}

/// Encode a `SystemTime` as a Windows `SYSTEMTIME` (16 bytes, little endian).
/// The fields are UTC on Unix; zeroes are returned if the conversion fails.
fn systemtime_bytes(time: SystemTime) -> [u8; 16] {
    #[allow(unused_mut)]
    let mut out = [0u8; 16];
    #[cfg(unix)]
    {
        let secs = time
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as libc::time_t)
            .unwrap_or(0);
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        let mut secs = secs;
        if unsafe { libc::gmtime_r(&mut secs, &mut tm) }.is_null() {
            return out;
        }
        let fields = [
            (tm.tm_year + 1900) as u16,
            (tm.tm_mon + 1) as u16,
            tm.tm_wday as u16,
            tm.tm_mday as u16,
            tm.tm_hour as u16,
            tm.tm_min as u16,
            tm.tm_sec as u16,
            0u16,
        ];
        for (i, value) in fields.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&value.to_le_bytes());
        }
    }
    #[cfg(not(unix))]
    let _ = time;
    out
}

fn toggle(set: &mut HashSet<ClientId>, client: ClientId) {
    if !set.remove(&client) {
        set.insert(client);
    }
}

/// Parse an AGW via list: `[count:u8][call:10 bytes]...`.  Returns the
/// parsed entries and the number of header bytes consumed (always
/// `1 + count * 10`, including any blank slots that were skipped).
fn parse_via(data: &[u8]) -> Result<(Vec<(Callsign, bool)>, usize), String> {
    let Some(&count) = data.first() else {
        return Ok((Vec::new(), 0));
    };
    let count = count as usize;
    if count > 8 {
        return Err(format!("AGW via list has {count} digipeaters (max 8)"));
    }
    if data.len() < 1 + count * 10 {
        return Err("AGW via list is truncated".to_string());
    }
    let mut via = Vec::with_capacity(count);
    for chunk in data[1..1 + count * 10].chunks_exact(10) {
        let text = String::from_utf8_lossy(chunk);
        let text = text.trim_matches(|c: char| c == '\0' || c == ' ');
        if text.is_empty() {
            continue;
        }
        let call = Callsign::parse(text).map_err(|e| format!("bad via callsign {text:?}: {e}"))?;
        via.push((call, false));
    }
    Ok((via, 1 + count * 10))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::link::LinkState;
    use crate::station::Station;

    fn service(port: u8) -> AgwService {
        let mut cfg = AgwServiceConfig::default();
        cfg.station.port = port;
        cfg.station.link.window = 4;
        cfg.station.link.paclen = 64;
        cfg.station.link.t2 = Duration::from_millis(20);
        cfg.station.link.t1 = Duration::from_millis(100);
        AgwService::new(cfg)
    }

    fn cs(s: &str) -> Callsign {
        Callsign::parse(s).unwrap()
    }

    fn peer_station() -> Station {
        let mut cfg = StationConfig::default();
        cfg.link.t2 = Duration::from_millis(20);
        cfg.link.t1 = Duration::from_millis(100);
        Station::new(cfg)
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn only_out(service: &mut AgwService) -> AgwMessage {
        let out = service.take_outbound();
        assert_eq!(out.len(), 1, "expected exactly one outbound message");
        out[0].1.clone()
    }

    #[test]
    fn version_and_port_requests() {
        let mut s = service(0);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_VERSION_REQ, 0, "", "", 0, vec![]),
            ms(0),
        );
        let reply = only_out(&mut s);
        assert_eq!(reply.kind(), b'R');
        assert_eq!(reply.data.len(), 8);

        s.handle(
            1,
            &AgwMessage::new(agw::AGW_PORT_REQ, 0, "", "", 0, vec![]),
            ms(0),
        );
        let reply = only_out(&mut s);
        assert_eq!(reply.kind(), b'G');
        assert!(reply.data.starts_with(b"1;Port1"));

        s.handle(
            1,
            &AgwMessage::new(agw::AGW_PORT_CAPS_REQ, 0, "", "", 0, vec![]),
            ms(0),
        );
        let reply = only_out(&mut s);
        assert_eq!(reply.kind(), b'g');
        assert_eq!(reply.data.len(), 12);
        assert_eq!(reply.data[6], 4, "maxframe from window");
    }

    #[test]
    fn registration_succeeds_once_and_replies() {
        let mut s = service(0);
        let x = AgwMessage::new(agw::AGW_REGISTER, 0, "N0CALL-1", "", 0, vec![]);
        s.handle(7, &x, ms(0));
        let reply = only_out(&mut s);
        assert_eq!(reply.kind(), b'X');
        assert_eq!(reply.data, vec![1]);

        s.handle(7, &x, ms(0));
        let reply = only_out(&mut s);
        assert_eq!(reply.data, vec![0], "duplicate registration fails");

        // Wrong port is rejected.
        let mut bad = x.clone();
        bad.header.port = 3;
        s.handle(7, &bad, ms(0));
        assert_eq!(only_out(&mut s).data, vec![0]);
    }

    #[test]
    fn connect_data_and_ack_between_service_and_peer() {
        let mut s = service(0);
        let mut peer = peer_station();
        peer.register(99, &cs("N0CALL-2"));

        let now = ms(1);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_REGISTER, 0, "N0CALL-1", "", 0, vec![]),
            now,
        );
        s.take_outbound();
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_CONNECT, 0, "N0CALL-1", "N0CALL-2", 0, vec![]),
            now,
        );

        // Pump SABME -> peer, UA -> service.
        for f in s.take_tx() {
            peer.receive(&f, now);
        }
        for f in peer.take_tx() {
            s.receive_ax25(&f, now);
        }
        let connected = only_out(&mut s);
        assert_eq!(connected.kind(), b'C');
        assert_eq!(connected.from_call(), "N0CALL-2");
        assert_eq!(connected.to_call(), "N0CALL-1");
        assert!(String::from_utf8_lossy(&connected.data).contains("CONNECTED With"));
        assert_eq!(
            s.station().link_state(&cs("N0CALL-1"), &cs("N0CALL-2")),
            Some(LinkState::Connected)
        );

        // Client data -> I frame -> peer -> ack.
        s.handle(
            1,
            &AgwMessage::new(
                agw::AGW_SEND_CONNECTED,
                0,
                "N0CALL-1",
                "N0CALL-2",
                0xF0,
                b"hello".to_vec(),
            ),
            now,
        );
        for f in s.take_tx() {
            peer.receive(&f, now);
        }
        let events = peer.take_events();
        assert!(events.iter().any(|e| matches!(
            e,
            StationEvent::Data { data, .. } if data == b"hello"
        )));
        peer.poll(now + Duration::from_millis(30));
        for f in peer.take_tx() {
            s.receive_ax25(&f, now + Duration::from_millis(30));
        }
        assert_eq!(
            s.station().total_outstanding(),
            0,
            "service seqs={:?} peer seqs={:?}",
            s.station().link_sequences(&cs("N0CALL-1"), &cs("N0CALL-2")),
            peer.link_sequences(&cs("N0CALL-2"), &cs("N0CALL-1"))
        );
    }

    #[test]
    fn received_connected_data_is_reported_to_client() {
        let mut s = service(0);
        let mut peer = peer_station();
        peer.register(99, &cs("N0CALL-2"));
        let now = ms(1);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_REGISTER, 0, "N0CALL-1", "", 0, vec![]),
            now,
        );
        s.take_outbound();
        // Also subscribe to raw and monitor copies.
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]),
            now,
        );
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_MONITOR_TOGGLE, 0, "", "", 0, vec![]),
            now,
        );
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_CONNECT, 0, "N0CALL-1", "N0CALL-2", 0, vec![]),
            now,
        );
        for f in s.take_tx() {
            peer.receive(&f, now);
        }
        for f in peer.take_tx() {
            s.receive_ax25(&f, now);
        }
        s.take_outbound();

        // Peer sends an I frame; the service must translate it to 'D' and
        // also expose the raw frame ('K') and monitor text ('I').
        peer.send_data(
            99,
            &cs("N0CALL-2"),
            &cs("N0CALL-1"),
            0xF0,
            b"from peer",
            now,
        )
        .unwrap();
        for f in peer.take_tx() {
            s.receive_ax25(&f, now);
        }
        let out = s.take_outbound();
        assert!(
            out.iter().any(|(client, m)| *client == 1
                && m.kind() == agw::AGW_RX_DATA
                && m.data == b"from peer"),
            "{out:?}"
        );
        assert!(
            out.iter()
                .any(|(client, m)| *client == 1 && m.kind() == agw::AGW_RAW_RX),
            "raw subscriber missed the I frame: {out:?}"
        );
        assert!(
            out.iter()
                .any(|(client, m)| *client == 1 && m.kind() == b'I'),
            "monitor subscriber missed the I frame: {out:?}"
        );
    }

    #[test]
    fn own_frames_are_not_reflected_to_clients() {
        let mut s = service(0);
        let now = ms(1);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_REGISTER, 0, "N0CALL-1", "", 0, vec![]),
            now,
        );
        s.take_outbound();
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]),
            now,
        );
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_MONITOR_TOGGLE, 0, "", "", 0, vec![]),
            now,
        );
        // A copy of one of our own UI frames, heard on the receiver.
        let own = crate::ax25::build_ui_frame(("N0CALL", 1), ("APRS", 0), &[], b">beacon");
        s.receive_ax25(&own, now);
        assert!(s.take_outbound().is_empty());
    }

    #[test]
    fn unproto_m_and_v_build_ui_frames() {
        let mut s = service(0);
        let m = AgwMessage::new(
            agw::AGW_UNPROTO_XMIT,
            0,
            "N0CALL-1",
            "APRS",
            0xF0,
            b">hello".to_vec(),
        );
        s.handle(1, &m, ms(0));
        let tx = s.take_tx();
        assert_eq!(tx.len(), 1);
        let f = Ax25Frame::parse(&tx[0]).unwrap();
        assert!(f.is_ui());
        assert_eq!(f.info, b">hello");
        assert_eq!(f.pid, Some(0xF0));

        let mut data = vec![2u8];
        push_call(&mut data, "WIDE1-1");
        push_call(&mut data, "WIDE2-1");
        data.extend_from_slice(b">via");
        let v = AgwMessage::new(agw::AGW_VIA_XMIT, 0, "N0CALL-1", "APRS", 0xF0, data);
        s.handle(1, &v, ms(0));
        let tx = s.take_tx();
        assert_eq!(tx.len(), 1);
        let f = Ax25Frame::parse(&tx[0]).unwrap();
        assert_eq!(f.digipeaters.len(), 2);
        assert_eq!(f.digipeaters[0].call, "WIDE1");
        assert_eq!(f.info, b">via");
    }

    #[test]
    fn via_xmit_with_blank_slot_keeps_info_offset() {
        let mut s = service(0);
        let mut data = vec![2u8];
        push_call(&mut data, "");
        push_call(&mut data, "WIDE2-1");
        data.extend_from_slice(b">via");
        let v = AgwMessage::new(agw::AGW_VIA_XMIT, 0, "N0CALL-1", "APRS", 0xF0, data);
        s.handle(1, &v, ms(0));
        let tx = s.take_tx();
        assert_eq!(tx.len(), 1);
        let f = Ax25Frame::parse(&tx[0]).unwrap();
        assert_eq!(f.digipeaters.len(), 1);
        assert_eq!(f.digipeaters[0].call, "WIDE2");
        assert_eq!(f.info, b">via");
    }

    #[test]
    fn raw_k_frame_is_transmitted_verbatim() {
        let mut s = service(0);
        let frame = build_frame(
            ("N0CALL-1", 0),
            ("APRS", 0),
            &[],
            &[0x03],
            Some(0xF0),
            b"raw",
            true,
        );
        let mut data = vec![0u8]; // TNC/port selector
        data.extend_from_slice(&frame);
        let m = AgwMessage::new(agw::AGW_RAW_XMIT, 0, "", "", 0, data);
        s.handle(1, &m, ms(0));
        let tx = s.take_tx();
        assert_eq!(tx, vec![frame]);
    }

    #[test]
    fn ui_frames_go_to_raw_and_monitor_subscribers() {
        let mut s = service(0);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]),
            ms(0),
        );
        s.handle(
            2,
            &AgwMessage::new(agw::AGW_MONITOR_TOGGLE, 0, "", "", 0, vec![]),
            ms(0),
        );
        assert!(s.take_outbound().is_empty());

        let ui = crate::ax25::build_ui_frame(("N0CALL", 5), ("APRS", 0), &[], b">hi");
        s.receive_ax25(&ui, ms(1));
        let out = s.take_outbound();
        assert_eq!(out.len(), 2);
        let raw = out.iter().find(|(c, _)| *c == 1).unwrap();
        assert_eq!(raw.1.kind(), b'K');
        assert_eq!(&raw.1.data[1..], &ui[..]);
        let mon = out.iter().find(|(c, _)| *c == 2).unwrap();
        assert_eq!(mon.1.kind(), b'U');
        let text = String::from_utf8_lossy(&mon.1.data[1..]).to_string();
        assert!(
            text.contains("N0CALL-5>APRS:>hi"),
            "monitor payload: {text:?}"
        );
    }

    #[test]
    fn heard_request_reports_stations_and_counts() {
        let mut s = service(0);
        let ui1 = crate::ax25::build_ui_frame(("N0CALL", 5), ("APRS", 0), &[], b">one");
        let ui2 = crate::ax25::build_ui_frame(("N0CALL", 6), ("APRS", 0), &[], b">two");
        s.receive_ax25(&ui1, ms(1));
        s.receive_ax25(&ui2, ms(2));
        s.receive_ax25(&ui1, ms(3));
        s.take_outbound();

        s.handle(
            1,
            &AgwMessage::new(agw::AGW_HEARD, 0, "", "", 0, vec![]),
            ms(4),
        );
        let replies: Vec<AgwMessage> = s
            .take_outbound()
            .into_iter()
            .filter(|(client, msg)| *client == 1 && msg.kind() == agw::AGW_HEARD)
            .map(|(_, msg)| msg)
            .collect();
        assert_eq!(replies.len(), 2, "one reply per heard station");
        let mut found_5 = false;
        for msg in replies {
            let nul = msg
                .data
                .iter()
                .position(|&b| b == 0)
                .expect("text terminator");
            let text = String::from_utf8_lossy(&msg.data[..nul]);
            let call = text.split_whitespace().next().unwrap();
            assert!(!text.is_empty());
            assert_eq!(msg.data.len() - nul - 1, 32, "first + last SYSTEMTIME");
            let year = u16::from_le_bytes([msg.data[nul + 1], msg.data[nul + 2]]);
            assert!(year >= 2000, "timestamp year {year}");
            if call == "N0CALL-5" {
                found_5 = true;
                assert!(text.contains("heard 2 times"), "{text}");
            }
        }
        assert!(found_5, "N0CALL-5 missing from heard list");
    }

    #[test]
    fn monitor_reports_control_types_and_own_transmissions() {
        let mut s = service(0);
        s.handle(
            2,
            &AgwMessage::new(agw::AGW_MONITOR_TOGGLE, 0, "", "", 0, vec![]),
            ms(0),
        );
        let sabm = build_frame(("N0CALL", 1), ("N0CALL", 5), &[], &[0x3F], None, &[], true);
        let rr = build_frame(("N0CALL", 1), ("N0CALL", 5), &[], &[0x11], None, &[], false);
        s.receive_ax25(&sabm, ms(1));
        s.receive_ax25(&rr, ms(2));
        s.monitor_tx(&sabm);
        let out = s.take_outbound();
        let monitored: Vec<AgwMessage> = out
            .into_iter()
            .filter(|(client, _)| *client == 2)
            .map(|(_, msg)| msg)
            .collect();
        assert_eq!(monitored.len(), 3, "{monitored:?}");
        // SABM is unnumbered (not UI): AGWPE monitor kind 'S'.
        assert_eq!(monitored[0].kind(), b'S');
        assert!(String::from_utf8_lossy(&monitored[0].data).contains("[SABM]"));
        assert_eq!(monitored[1].kind(), b'S');
        assert!(String::from_utf8_lossy(&monitored[1].data).contains("[RR]"));
        assert_eq!(monitored[2].kind(), b'T');
        assert!(String::from_utf8_lossy(&monitored[2].data).contains("[SABM]"));

        // A received UI frame is monitor kind 'U'.
        let ui = build_frame(
            ("N0CALL", 1),
            ("APRS", 0),
            &[],
            &[0x03],
            Some(0xF0),
            b">hello",
            true,
        );
        s.receive_ax25(&ui, ms(3));
        let out = s.take_outbound();
        let ui_monitor = out
            .into_iter()
            .filter(|(client, msg)| *client == 2 && msg.kind() == b'U')
            .map(|(_, msg)| msg)
            .next()
            .expect("UI monitor not emitted as U");
        assert!(String::from_utf8_lossy(&ui_monitor.data).contains(">hello"));
    }

    #[test]
    fn outstanding_requests_are_answered() {
        let mut s = service(0);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_OUTSTANDING_PORT, 0, "", "", 0, vec![]),
            ms(0),
        );
        let reply = only_out(&mut s);
        assert_eq!(reply.kind(), b'y');
        assert_eq!(u32::from_le_bytes(reply.data[0..4].try_into().unwrap()), 0);
    }

    #[test]
    fn invalid_connect_produces_disconnect_notice() {
        let mut s = service(0);
        s.handle(
            1,
            &AgwMessage::new(agw::AGW_CONNECT, 0, "N0CALL-1", "N0CALL-2", 0, vec![]),
            ms(0),
        );
        let reply = only_out(&mut s);
        assert_eq!(reply.kind(), b'd');
        assert!(String::from_utf8_lossy(&reply.data).contains("No such callsign"));
    }

    fn push_call(data: &mut Vec<u8>, call: &str) {
        let mut buf = [0u8; 10];
        for (d, s) in buf.iter_mut().zip(call.bytes()) {
            *d = s;
        }
        data.extend_from_slice(&buf);
    }
}
