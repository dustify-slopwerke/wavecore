//! Multi-link station routing for the AGWPE server.
//!
//! A [`Station`] owns a set of [`Link`]s, one per (local callsign, remote
//! callsign) pair, plus a registry of local callsigns that applications have
//! claimed.  It turns received AX.25 bytes into link events, accepts incoming
//! SABM(S) for registered callsigns, answers stray connected-mode frames with
//! DM, and exposes unconnected UI frames to the raw/monitor interfaces.
//!
//! Like the link layer, the station is deterministic and clock-free: callers
//! pass `now` and drain `take_tx()` / `take_events()`.

use std::collections::{HashMap, VecDeque};

use crate::ax25::{self, parse_address_field};
use crate::link::{
    Callsign, DisconnectReason, FrameType, Link, LinkConfig, LinkEvent, LinkState, ParsedFrame,
};

#[derive(Clone, Debug)]
pub struct StationConfig {
    /// Template for new links.  The local and remote callsigns are replaced
    /// per connection; all timers and sequence parameters are shared.
    pub link: LinkConfig,
    /// Accept incoming SABM/SABME addressed to a registered callsign.
    pub accept_incoming: bool,
    /// Port number reported to AGWPE clients.
    pub port: u8,
}

impl Default for StationConfig {
    fn default() -> Self {
        Self {
            link: LinkConfig::default(),
            accept_incoming: true,
            port: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LinkKey {
    local: Callsign,
    remote: Callsign,
}

#[derive(Clone, Debug)]
struct LinkEntry {
    owner: u64,
    link: Link,
    incoming: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StationEvent {
    /// An unconnected (UI) frame was received.  `data` is the AX.25 frame
    /// without FCS, for the raw/monitor interfaces.
    Ui { data: Vec<u8> },
    Connected {
        owner: u64,
        local: Callsign,
        remote: Callsign,
        incoming: bool,
    },
    Reset {
        owner: u64,
        local: Callsign,
        remote: Callsign,
    },
    Disconnected {
        owner: u64,
        local: Callsign,
        remote: Callsign,
        reason: DisconnectReason,
    },
    Data {
        owner: u64,
        local: Callsign,
        remote: Callsign,
        pid: u8,
        data: Vec<u8>,
    },
    ProtocolError {
        owner: u64,
        local: Callsign,
        remote: Callsign,
        message: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StationError {
    NotRegistered(String),
    WrongOwner,
    AlreadyConnected,
    NoSuchLink,
    Link(crate::link::LinkError),
}

impl std::fmt::Display for StationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StationError::NotRegistered(c) => write!(f, "callsign {c} is not registered"),
            StationError::WrongOwner => write!(f, "link belongs to another client"),
            StationError::AlreadyConnected => write!(f, "link already exists"),
            StationError::NoSuchLink => write!(f, "no such link"),
            StationError::Link(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for StationError {}

impl From<crate::link::LinkError> for StationError {
    fn from(e: crate::link::LinkError) -> Self {
        StationError::Link(e)
    }
}

pub struct Station {
    cfg: StationConfig,
    /// Display callsign -> (normalised callsign, owning client).
    registered: HashMap<String, (Callsign, u64)>,
    links: HashMap<LinkKey, LinkEntry>,
    tx: VecDeque<Vec<u8>>,
    events: VecDeque<StationEvent>,
}

impl Station {
    pub fn new(cfg: StationConfig) -> Self {
        Self {
            cfg,
            registered: HashMap::new(),
            links: HashMap::new(),
            tx: VecDeque::new(),
            events: VecDeque::new(),
        }
    }

    pub fn config(&self) -> &StationConfig {
        &self.cfg
    }

    pub fn port(&self) -> u8 {
        self.cfg.port
    }

    /// Claim a local callsign for a client.  Re-registering the same callsign
    /// (by the same or another client) fails.
    pub fn register(&mut self, owner: u64, call: &Callsign) -> bool {
        let key = call.display();
        if self.registered.contains_key(&key) {
            return false;
        }
        self.registered.insert(key, (call.clone(), owner));
        true
    }

    pub fn unregister(&mut self, owner: u64, call: &Callsign) -> bool {
        let key = call.display();
        match self.registered.get(&key) {
            Some((_, o)) if *o == owner => {
                self.registered.remove(&key);
                true
            }
            _ => false,
        }
    }

    pub fn is_registered(&self, call: &Callsign) -> bool {
        self.registered.contains_key(&call.display())
    }

    /// True when `call` is one of this station's local callsigns.  Used to
    /// drop copies of our own transmissions heard on the receiver.
    pub fn is_local_call(&self, call: &Callsign) -> bool {
        self.registered.contains_key(&call.display())
    }

    pub fn registered_callsigns(&self) -> impl Iterator<Item = (&str, u64)> {
        self.registered
            .iter()
            .map(|(k, (_, owner))| (k.as_str(), *owner))
    }

    /// Begin an outgoing connection from a registered callsign.
    pub fn connect(
        &mut self,
        owner: u64,
        local: &Callsign,
        remote: &Callsign,
        via: Vec<(Callsign, bool)>,
        pid: u8,
        now: std::time::Duration,
    ) -> Result<(), StationError> {
        self.check_owner(owner, local)?;
        let key = LinkKey {
            local: local.clone(),
            remote: remote.clone(),
        };
        if self.links.contains_key(&key) {
            return Err(StationError::AlreadyConnected);
        }
        let mut link = Link::new(self.cfg.link.clone(), local.clone(), remote.clone());
        link.set_via(via);
        if pid != 0 {
            link.set_pid(pid);
        }
        let events = link.connect(now)?;
        self.links.insert(
            key.clone(),
            LinkEntry {
                owner,
                link,
                incoming: false,
            },
        );
        self.map_events(&key, events);
        Ok(())
    }

    pub fn disconnect(
        &mut self,
        owner: u64,
        local: &Callsign,
        remote: &Callsign,
        now: std::time::Duration,
    ) -> Result<(), StationError> {
        let key = LinkKey {
            local: local.clone(),
            remote: remote.clone(),
        };
        let entry = self.links.get_mut(&key).ok_or(StationError::NoSuchLink)?;
        if entry.owner != owner {
            return Err(StationError::WrongOwner);
        }
        let events = entry.link.disconnect(now)?;
        self.map_events(&key, events);
        Ok(())
    }

    pub fn send_data(
        &mut self,
        owner: u64,
        local: &Callsign,
        remote: &Callsign,
        pid: u8,
        data: &[u8],
        now: std::time::Duration,
    ) -> Result<(), StationError> {
        let key = LinkKey {
            local: local.clone(),
            remote: remote.clone(),
        };
        let entry = self.links.get_mut(&key).ok_or(StationError::NoSuchLink)?;
        if entry.owner != owner {
            return Err(StationError::WrongOwner);
        }
        if pid != 0 {
            entry.link.set_pid(pid);
        }
        let events = entry.link.send_data(data, now)?;
        self.map_events(&key, events);
        Ok(())
    }

    /// Number of I frames sent but not yet acknowledged.
    pub fn outstanding(&self, local: &Callsign, remote: &Callsign) -> Option<usize> {
        self.links
            .get(&LinkKey {
                local: local.clone(),
                remote: remote.clone(),
            })
            .map(|e| e.link.outstanding())
    }

    /// `(va, vs, vr)` for diagnostics and tests.
    pub fn link_sequences(&self, local: &Callsign, remote: &Callsign) -> Option<(u8, u8, u8)> {
        self.links
            .get(&LinkKey {
                local: local.clone(),
                remote: remote.clone(),
            })
            .map(|e| e.link.sequences())
    }

    pub fn link_state(&self, local: &Callsign, remote: &Callsign) -> Option<LinkState> {
        self.links
            .get(&LinkKey {
                local: local.clone(),
                remote: remote.clone(),
            })
            .map(|e| e.link.state())
    }

    pub fn link_count(&self) -> usize {
        self.links.len()
    }

    pub fn total_outstanding(&self) -> usize {
        self.links.values().map(|e| e.link.outstanding()).sum()
    }

    /// Links (local, remote) owned by one client.
    pub fn links_owned_by(&self, owner: u64) -> Vec<(Callsign, Callsign)> {
        self.links
            .iter()
            .filter(|(_, e)| e.owner == owner)
            .map(|(k, _)| (k.local.clone(), k.remote.clone()))
            .collect()
    }

    /// Process one received AX.25 frame (without FCS).
    pub fn receive(&mut self, raw: &[u8], now: std::time::Duration) {
        let Ok((addrs, _)) = parse_address_field(raw) else {
            return;
        };
        let dest = Callsign::from_address(&addrs[0]);
        let src = Callsign::from_address(&addrs[1]);
        // Ignore our own transmissions when the receiver hears them (common
        // with a shared antenna or a loopback audio path).  Without this, a
        // decoded copy of an outgoing I frame would be answered with DM.
        if self.registered.contains_key(&src.display()) {
            return;
        }

        let key = LinkKey {
            local: dest.clone(),
            remote: src.clone(),
        };

        // A parse that only needs the first control byte is enough to
        // classify U frames and UI frames; for link traffic we re-parse using
        // the connection's negotiated modulus.
        let probe = match ParsedFrame::parse(raw, 8) {
            Ok(p) => p,
            Err(_) => return,
        };

        if probe.ftype == FrameType::Ui {
            // Unconnected data: expose to raw/monitor listeners regardless of
            // addressing.
            self.events
                .push_back(StationEvent::Ui { data: raw.to_vec() });
            return;
        }

        if let Some(entry) = self.links.get_mut(&key) {
            if entry.link.modulo() != 8 {
                if let Ok(p) = ParsedFrame::parse(raw, entry.link.modulo()) {
                    let events = entry.link.receive(&p, now);
                    self.map_events(&key, events);
                }
            } else {
                let events = entry.link.receive(&probe, now);
                self.map_events(&key, events);
            }
            self.remove_dead_links();
            return;
        }

        // No existing link.  Accept an incoming connect to a registered call.
        match probe.ftype {
            FrameType::Sabm | FrameType::Sabme => {
                let Some((local, owner)) = self.registered.get(&dest.display()).cloned() else {
                    return;
                };
                let mut link = Link::new(self.cfg.link.clone(), local, src.clone());
                link.set_via(
                    addrs[2..]
                        .iter()
                        .map(|a| (Callsign::from_address(a), a.c_bit))
                        .collect(),
                );
                if !self.cfg.accept_incoming {
                    // Answer the connect with DM so the peer stops retrying.
                    let dm = ax25::build_frame(
                        (&dest.call, dest.ssid),
                        (&src.call, src.ssid),
                        &[],
                        &[0x0F | if probe.pf { 0x10 } else { 0 }],
                        None,
                        &[],
                        false,
                    );
                    self.tx.push_back(dm);
                    return;
                }
                let events = link.receive(&probe, now);
                self.links.insert(
                    key.clone(),
                    LinkEntry {
                        owner,
                        link,
                        incoming: true,
                    },
                );
                self.map_events(&key, events);
            }
            FrameType::I
            | FrameType::Rr
            | FrameType::Rnr
            | FrameType::Rej
            | FrameType::Srej
            | FrameType::Disc => {
                // Connected-mode traffic for a link we do not have: tell the
                // peer we are disconnected.
                let dm = ax25::build_frame(
                    (&dest.call, dest.ssid),
                    (&src.call, src.ssid),
                    &[],
                    &[0x0F | if probe.pf { 0x10 } else { 0 }],
                    None,
                    &[],
                    false,
                );
                self.tx.push_back(dm);
            }
            _ => {}
        }
    }

    /// Pause/resume T1 on every link while the channel is busy with another
    /// station's transmission, then resume with the remaining time.
    pub fn set_channel_busy(&mut self, busy: bool, now: std::time::Duration) {
        for entry in self.links.values_mut() {
            entry.link.set_channel_busy(busy, now);
        }
    }

    /// Run all link timers.
    pub fn poll(&mut self, now: std::time::Duration) {
        let keys: Vec<LinkKey> = self.links.keys().cloned().collect();
        for key in keys {
            let Some(entry) = self.links.get_mut(&key) else {
                continue;
            };
            let events = entry.link.poll(now);
            self.map_events(&key, events);
        }
        self.remove_dead_links();
    }

    pub fn take_tx(&mut self) -> Vec<Vec<u8>> {
        self.tx.drain(..).collect()
    }

    pub fn take_events(&mut self) -> Vec<StationEvent> {
        self.events.drain(..).collect()
    }

    pub fn has_pending(&self) -> bool {
        !self.tx.is_empty()
    }

    /// Queue a raw AX.25 frame (without FCS) for transmission.  Used by the
    /// AGW raw/unproto paths, which bypass the connected-mode state machine.
    pub fn push_raw_tx(&mut self, frame: Vec<u8>) {
        self.tx.push_back(frame);
    }

    fn check_owner(&self, owner: u64, local: &Callsign) -> Result<(), StationError> {
        match self.registered.get(&local.display()) {
            Some((_, o)) if *o == owner => Ok(()),
            Some(_) => Err(StationError::WrongOwner),
            None => Err(StationError::NotRegistered(local.display())),
        }
    }

    fn remove_dead_links(&mut self) {
        self.links
            .retain(|_, e| e.link.state() != LinkState::Disconnected);
    }

    fn map_events(&mut self, key: &LinkKey, events: Vec<LinkEvent>) {
        let (owner, incoming) = match self.links.get(key) {
            Some(e) => (e.owner, e.incoming),
            None => return,
        };
        for event in events {
            match event {
                LinkEvent::Transmit(frame) => self.tx.push_back(frame),
                LinkEvent::Connected => self.events.push_back(StationEvent::Connected {
                    owner,
                    local: key.local.clone(),
                    remote: key.remote.clone(),
                    incoming,
                }),
                LinkEvent::Reset => self.events.push_back(StationEvent::Reset {
                    owner,
                    local: key.local.clone(),
                    remote: key.remote.clone(),
                }),
                LinkEvent::Disconnected(reason) => {
                    self.events.push_back(StationEvent::Disconnected {
                        owner,
                        local: key.local.clone(),
                        remote: key.remote.clone(),
                        reason,
                    })
                }
                LinkEvent::Data { pid, data } => self.events.push_back(StationEvent::Data {
                    owner,
                    local: key.local.clone(),
                    remote: key.remote.clone(),
                    pid,
                    data,
                }),
                LinkEvent::ProtocolError(message) => {
                    self.events.push_back(StationEvent::ProtocolError {
                        owner,
                        local: key.local.clone(),
                        remote: key.remote.clone(),
                        message,
                    })
                }
            }
        }
    }
}

/// Discover the remote/local callsigns in a raw frame (for logging and tests).
pub fn frame_callsigns(raw: &[u8]) -> Option<(Callsign, Callsign)> {
    let (addrs, _) = parse_address_field(raw).ok()?;
    Some((
        Callsign::from_address(&addrs[0]),
        Callsign::from_address(&addrs[1]),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn station(port: u8) -> Station {
        let mut cfg = StationConfig::default();
        cfg.port = port;
        cfg.link.window = 4;
        cfg.link.paclen = 64;
        cfg.link.n2 = 3;
        cfg.link.t1 = Duration::from_millis(100);
        cfg.link.t2 = Duration::from_millis(20);
        Station::new(cfg)
    }

    fn cs(s: &str) -> Callsign {
        Callsign::parse(s).unwrap()
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Pump all bytes from one station into the other until both are quiet.
    fn pump(a: &mut Station, b: &mut Station, now: Duration) {
        for _ in 0..16 {
            let frames = a.take_tx();
            if frames.is_empty() {
                break;
            }
            for f in frames {
                b.receive(&f, now);
            }
        }
        let frames = b.take_tx();
        for f in frames {
            a.receive(&f, now);
        }
    }

    #[test]
    fn registration_is_exclusive() {
        let mut s = station(0);
        assert!(s.register(1, &cs("N0CALL-1")));
        assert!(!s.register(2, &cs("N0CALL-1")));
        assert!(!s.register(1, &cs("N0CALL-1")));
        assert!(s.register(2, &cs("N0CALL-2")));
        assert!(s.is_registered(&cs("N0CALL-1")));
        assert!(s.unregister(1, &cs("N0CALL-1")));
        assert!(!s.unregister(1, &cs("N0CALL-1")));
    }

    #[test]
    fn outgoing_connection_and_data_round_trip() {
        let mut a = station(0);
        let mut b = station(0);
        a.register(10, &cs("N0CALL-1"));
        b.register(20, &cs("N0CALL-2"));

        let now = ms(1);
        a.connect(10, &cs("N0CALL-1"), &cs("N0CALL-2"), Vec::new(), 0xF0, now)
            .unwrap();
        pump(&mut a, &mut b, now);

        let eva = a.take_events();
        let evb = b.take_events();
        assert!(eva.iter().any(|e| matches!(
            e,
            StationEvent::Connected {
                owner: 10,
                incoming: false,
                ..
            }
        )));
        assert!(evb.iter().any(|e| matches!(
            e,
            StationEvent::Connected {
                owner: 20,
                incoming: true,
                ..
            }
        )));
        assert_eq!(
            a.link_state(&cs("N0CALL-1"), &cs("N0CALL-2")),
            Some(LinkState::Connected)
        );

        a.send_data(10, &cs("N0CALL-1"), &cs("N0CALL-2"), 0xF0, b"hi", now)
            .unwrap();
        pump(&mut a, &mut b, now);
        let evb = b.take_events();
        assert!(evb.iter().any(|e| matches!(
            e,
            StationEvent::Data { owner: 20, data, .. } if data == b"hi"
        )));
    }

    #[test]
    fn connect_requires_a_registered_local_call() {
        let mut a = station(0);
        let now = ms(1);
        let err = a
            .connect(1, &cs("N0CALL-1"), &cs("N0CALL-2"), Vec::new(), 0, now)
            .unwrap_err();
        assert_eq!(err, StationError::NotRegistered("N0CALL-1".to_string()));

        let mut s = station(0);
        s.register(1, &cs("N0CALL-1"));
        s.register(2, &cs("N0CALL-9"));
        let err = s
            .connect(2, &cs("N0CALL-1"), &cs("N0CALL-2"), Vec::new(), 0, now)
            .unwrap_err();
        assert_eq!(err, StationError::WrongOwner);
    }

    #[test]
    fn ui_frames_are_exposed_to_raw_listeners() {
        let mut s = station(0);
        let ui = ax25::build_ui_frame(("N0CALL-5", 0), ("APRS", 0), &[], b">hello");
        s.receive(&ui, ms(1));
        let ev = s.take_events();
        assert!(matches!(&ev[0], StationEvent::Ui { data } if data == &ui));
    }

    #[test]
    fn frames_from_our_own_callsign_are_ignored() {
        let mut s = station(0);
        s.register(1, &cs("N0CALL-1"));
        // A copy of our own outbound I frame heard on the receiver.
        let echo = ax25::build_frame(
            ("N0CALL", 1),
            ("N0CALL", 2),
            &[],
            &[0x00],
            Some(0xF0),
            b"our own data",
            true,
        );
        s.receive(&echo, ms(1));
        assert!(s.take_tx().is_empty(), "must not answer our own frame");
        assert!(s.take_events().is_empty());

        // Our own UI beacon heard back is not delivered as received data.
        let ui = ax25::build_ui_frame(("N0CALL", 1), ("APRS", 0), &[], b">beacon");
        s.receive(&ui, ms(2));
        assert!(s.take_events().is_empty());
    }

    #[test]
    fn stray_i_frame_gets_dm() {
        let mut s = station(0);
        let frame = ax25::build_frame(
            ("N0CALL", 5),
            ("N0CALL", 1),
            &[],
            &[0x00],
            Some(0xF0),
            b"data",
            true,
        );
        s.receive(&frame, ms(1));
        let tx = s.take_tx();
        assert_eq!(tx.len(), 1);
        let p = ParsedFrame::parse(&tx[0], 8).unwrap();
        assert_eq!(p.ftype, FrameType::Dm);
        assert_eq!(p.command, Some(false));
        // Response addresses are reversed: local station to the stray sender.
        assert_eq!(p.src.call, "N0CALL");
        assert_eq!(p.src.ssid, 1);
        assert_eq!(p.dest.call, "N0CALL");
        assert_eq!(p.dest.ssid, 5);
    }

    #[test]
    fn incoming_connect_to_unregistered_call_is_ignored() {
        let mut s = station(0);
        let sabm = ax25::build_frame(
            ("N0CALL-5", 0),
            ("N0CALL-1", 0),
            &[],
            &[0x2F],
            None,
            &[],
            true,
        );
        s.receive(&sabm, ms(1));
        assert!(s.take_tx().is_empty());
        assert_eq!(s.link_count(), 0);
    }

    #[test]
    fn disabled_accept_incoming_answers_dm() {
        let mut s = station(0);
        s.cfg.accept_incoming = false;
        s.register(1, &cs("N0CALL-1"));
        let sabm = ax25::build_frame(("N0CALL", 5), ("N0CALL", 1), &[], &[0x2F], None, &[], true);
        s.receive(&sabm, ms(1));
        let tx = s.take_tx();
        assert_eq!(tx.len(), 1);
        let dm = ParsedFrame::parse(&tx[0], 8).unwrap();
        assert_eq!(dm.ftype, FrameType::Dm);
        // DM is a response from the called station back to the caller.
        assert_eq!(dm.src.ssid, 1);
        assert_eq!(dm.dest.ssid, 5);
    }

    #[test]
    fn links_are_removed_after_disconnect() {
        let mut a = station(0);
        let mut b = station(0);
        a.register(10, &cs("N0CALL-1"));
        b.register(20, &cs("N0CALL-2"));
        let now = ms(1);
        a.connect(10, &cs("N0CALL-1"), &cs("N0CALL-2"), Vec::new(), 0, now)
            .unwrap();
        pump(&mut a, &mut b, now);
        assert_eq!(a.link_count(), 1);

        a.disconnect(10, &cs("N0CALL-1"), &cs("N0CALL-2"), now)
            .unwrap();
        pump(&mut a, &mut b, now);
        let eva = a.take_events();
        assert!(eva.iter().any(|e| matches!(
            e,
            StationEvent::Disconnected {
                reason: DisconnectReason::LocalRequest,
                ..
            }
        )));
        assert_eq!(a.link_count(), 0);
        assert_eq!(b.link_count(), 0);
    }

    #[test]
    fn outstanding_frame_count_is_visible() {
        let mut a = station(0);
        let mut b = station(0);
        a.register(10, &cs("N0CALL-1"));
        b.register(20, &cs("N0CALL-2"));
        let now = ms(1);
        a.connect(10, &cs("N0CALL-1"), &cs("N0CALL-2"), Vec::new(), 0, now)
            .unwrap();
        pump(&mut a, &mut b, now);
        a.send_data(10, &cs("N0CALL-1"), &cs("N0CALL-2"), 0, b"x", now)
            .unwrap();
        assert_eq!(a.outstanding(&cs("N0CALL-1"), &cs("N0CALL-2")), Some(1));
    }
}
