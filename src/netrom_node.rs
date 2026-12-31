//! A NET/ROM node: routing table, local circuits and NODES broadcasts.
//!
//! The node sits above the AX.25 link.  Received AX.25 UI frames with PID
//! 0xCF are either NODES broadcasts (learn routes), packets addressed to this
//! node (terminate on a local circuit), or packets for another node (forward
//! to the best neighbour after decrementing the TTL).
//!
//! Outgoing packets are returned as [`NetRomTx`] items carrying the AX.25
//! next hop; the caller wraps them with [`crate::netrom::wrap_ax25`] (or the
//! `NODES` special case) and transmits them.

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use crate::ax25::Ax25Frame;
use crate::link::Callsign;
use crate::netrom::{
    NETROM_PID, NR_CHOKE_FLAG, NR_CONNACK, NR_CONNREQ, NR_DEFAULT_TTL, NetRomFrame, NodesBroadcast,
    NodesRoute, RouteTable, wrap_ax25,
};
use crate::netrom_circuit::{Circuit, CircuitConfig, CircuitEvent, DisconnectReason};

#[derive(Clone, Debug)]
pub struct NetRomNodeConfig {
    /// This node's callsign (the NET/ROM node address).
    pub call: Callsign,
    /// Node mnemonic/alias advertised in NODES broadcasts (max 6 characters).
    pub alias: String,
    /// TTL for locally originated packets.
    pub ttl: u8,
    /// NODES broadcast interval; zero disables periodic broadcasts.
    pub broadcast_interval: Duration,
    /// Accept incoming circuits addressed to this node.
    pub accept_incoming: bool,
    pub circuit: CircuitConfig,
    /// Direct AX.25 neighbours and their link quality.
    pub neighbours: Vec<(Callsign, u8)>,
    /// AX.25 digipeater path applied to every transmitted NET/ROM frame and
    /// NODES broadcast.  Empty means direct.
    pub digipeaters: Vec<(String, u8, bool)>,
    /// Per-neighbour digipeater paths, keyed by the neighbour's callsign as
    /// returned by [`Callsign::display`].  These override `digipeaters` for
    /// unicast traffic to that neighbour; NODES broadcasts still use the
    /// global path.
    pub neighbour_digipeaters: HashMap<String, Vec<(String, u8, bool)>>,
}

impl NetRomNodeConfig {
    pub fn new(call: Callsign) -> Self {
        Self {
            call,
            alias: String::new(),
            ttl: NR_DEFAULT_TTL,
            broadcast_interval: Duration::from_secs(1800),
            accept_incoming: true,
            circuit: CircuitConfig::default(),
            neighbours: Vec::new(),
            digipeaters: Vec::new(),
            neighbour_digipeaters: HashMap::new(),
        }
    }
}

/// A circuit handle: the local circuit index and id.
pub type CircuitKey = u16;

pub fn circuit_key(index: u8, id: u8) -> CircuitKey {
    (u16::from(index) << 8) | u16::from(id)
}

#[derive(Clone, Debug)]
struct CircuitEntry {
    circuit: Circuit,
    next_hop: Callsign,
    incoming: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetRomNodeEvent {
    CircuitConnected {
        circuit: CircuitKey,
        local_user: Callsign,
        remote_node: Callsign,
        remote_user: Callsign,
        incoming: bool,
    },
    CircuitData {
        circuit: CircuitKey,
        remote_node: Callsign,
        remote_user: Callsign,
        data: Vec<u8>,
    },
    CircuitDisconnected {
        circuit: CircuitKey,
        remote_node: Callsign,
        remote_user: Callsign,
        reason: DisconnectReason,
    },
    NodesHeard {
        from: Callsign,
        mnemonic: String,
        routes: usize,
    },
    Forwarded {
        destination: Callsign,
        next_hop: Callsign,
    },
    Unreachable {
        destination: Callsign,
    },
    Refused {
        from: Callsign,
        user: Callsign,
    },
    /// A raw IP packet arrived in an IP-over-NET/ROM frame addressed to this
    /// node (protocol extension 0x0C).
    IpPacket {
        from: Callsign,
        to: Callsign,
        payload: Vec<u8>,
    },
    /// A transport circuit timed out through `neighbour`, which counts as a
    /// link failure for route selection.
    LinkFailure {
        neighbour: Callsign,
    },
    ProtocolError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetRomTx {
    /// A NODES broadcast info field and the AX.25 digipeater path for this
    /// copy; transmit as AX.25 UI to `NODES` with PID 0xCF.
    Nodes {
        info: Vec<u8>,
        digipeaters: Vec<(String, u8, bool)>,
    },
    /// A NET/ROM packet wrapped for transmission to `next_hop`.
    Frame {
        next_hop: Callsign,
        frame: NetRomFrame,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetRomNodeError {
    NoRoute(Callsign),
    CircuitNotFound(CircuitKey),
    Circuit(crate::netrom_circuit::CircuitError),
    AlreadyConnected,
}

impl std::fmt::Display for NetRomNodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetRomNodeError::NoRoute(c) => write!(f, "no route to {c}"),
            NetRomNodeError::CircuitNotFound(k) => write!(f, "no circuit {k}"),
            NetRomNodeError::Circuit(e) => write!(f, "{e}"),
            NetRomNodeError::AlreadyConnected => write!(f, "circuit already exists"),
        }
    }
}

impl std::error::Error for NetRomNodeError {}

impl From<crate::netrom_circuit::CircuitError> for NetRomNodeError {
    fn from(e: crate::netrom_circuit::CircuitError) -> Self {
        NetRomNodeError::Circuit(e)
    }
}

pub struct NetRomNode {
    cfg: NetRomNodeConfig,
    routes: RouteTable,
    circuits: HashMap<CircuitKey, CircuitEntry>,
    next_circuit: u32,
    tx: VecDeque<NetRomTx>,
    events: VecDeque<NetRomNodeEvent>,
    next_broadcast: Option<Duration>,
}

impl NetRomNode {
    pub fn new(cfg: NetRomNodeConfig) -> Self {
        let mut routes = RouteTable::new();
        for (call, quality) in &cfg.neighbours {
            routes.set_neighbour(call.clone(), *quality);
        }
        Self {
            cfg,
            routes,
            circuits: HashMap::new(),
            next_circuit: 1,
            tx: VecDeque::new(),
            events: VecDeque::new(),
            next_broadcast: None,
        }
    }

    pub fn call(&self) -> &Callsign {
        &self.cfg.call
    }

    pub fn alias(&self) -> &str {
        &self.cfg.alias
    }

    pub fn routes(&self) -> &RouteTable {
        &self.routes
    }

    pub fn routes_mut(&mut self) -> &mut RouteTable {
        &mut self.routes
    }

    pub fn circuits(&self) -> impl Iterator<Item = (CircuitKey, &Circuit)> {
        self.circuits
            .iter()
            .map(|(key, entry)| (*key, &entry.circuit))
    }

    pub fn circuit(&self, key: CircuitKey) -> Option<&Circuit> {
        self.circuits.get(&key).map(|e| &e.circuit)
    }

    pub fn take_tx(&mut self) -> Vec<NetRomTx> {
        self.tx.drain(..).collect()
    }

    pub fn take_events(&mut self) -> Vec<NetRomNodeEvent> {
        self.events.drain(..).collect()
    }

    /// Start periodic NODES broadcasts relative to `now`.
    pub fn start(&mut self, now: Duration) {
        if !self.cfg.broadcast_interval.is_zero() {
            self.next_broadcast = Some(now);
        }
    }

    /// Begin an outgoing circuit to `remote`.  `user` is the local L4 user
    /// address advertised in the CONNREQ.
    pub fn connect(
        &mut self,
        user: &Callsign,
        remote: &Callsign,
        now: Duration,
    ) -> Result<CircuitKey, NetRomNodeError> {
        if remote == &self.cfg.call {
            return Err(NetRomNodeError::NoRoute(remote.clone()));
        }
        let next_hop = self
            .next_hop_for(remote)
            .ok_or_else(|| NetRomNodeError::NoRoute(remote.clone()))?;
        let (index, id) = self.alloc_circuit();
        let mut circuit = Circuit::new(
            self.cfg.circuit.clone(),
            self.cfg.call.clone(),
            remote.clone(),
            user.clone(),
            self.cfg.call.clone(),
            index,
            id,
        );
        let key = circuit_key(index, id);
        let events = circuit.connect(now)?;
        self.circuits.insert(
            key,
            CircuitEntry {
                circuit,
                next_hop,
                incoming: false,
            },
        );
        self.handle_circuit_events(key, events);
        Ok(key)
    }

    pub fn send_data(
        &mut self,
        key: CircuitKey,
        data: &[u8],
        now: Duration,
    ) -> Result<(), NetRomNodeError> {
        let entry = self
            .circuits
            .get_mut(&key)
            .ok_or(NetRomNodeError::CircuitNotFound(key))?;
        let events = entry.circuit.send_data(data, now)?;
        self.handle_circuit_events(key, events);
        Ok(())
    }

    pub fn disconnect(&mut self, key: CircuitKey, now: Duration) -> Result<(), NetRomNodeError> {
        let entry = self
            .circuits
            .get_mut(&key)
            .ok_or(NetRomNodeError::CircuitNotFound(key))?;
        let events = entry.circuit.disconnect(now)?;
        self.handle_circuit_events(key, events);
        Ok(())
    }

    pub fn set_own_busy(&mut self, key: CircuitKey, busy: bool) -> bool {
        match self.circuits.get_mut(&key) {
            Some(entry) => {
                entry.circuit.set_own_busy(busy);
                true
            }
            None => false,
        }
    }

    /// Feed one AX.25 frame.  Non-NET/ROM frames are ignored.
    pub fn receive_ax25(&mut self, frame: &Ax25Frame, now: Duration) {
        if !frame.is_ui() || frame.pid != Some(NETROM_PID) {
            return;
        }
        let ax25_source = Callsign::from_address(&frame.src);
        // Ignore copies of our own transmissions heard on the receiver.
        if ax25_source == self.cfg.call {
            return;
        }

        // NODES broadcasts carry the route list directly, without a NET/ROM
        // header.
        if frame.dest.call.eq_ignore_ascii_case("NODES") {
            match NodesBroadcast::parse(&frame.info) {
                Ok(broadcast) => {
                    self.routes.learn_broadcast(&ax25_source, &broadcast, now);
                    self.events.push_back(NetRomNodeEvent::NodesHeard {
                        from: ax25_source,
                        mnemonic: broadcast.mnemonic.clone(),
                        routes: broadcast.routes.len(),
                    });
                }
                Err(e) => self
                    .events
                    .push_back(NetRomNodeEvent::ProtocolError(format!(
                        "bad NODES broadcast from {ax25_source}: {e}"
                    ))),
            }
            return;
        }

        // A non-NODES NET/ROM UI frame must be addressed to this node.
        if Callsign::from_address(&frame.dest) != self.cfg.call {
            return;
        }

        let packet = match NetRomFrame::parse(&frame.info) {
            Ok(p) => p,
            Err(e) => {
                self.events
                    .push_back(NetRomNodeEvent::ProtocolError(e.to_string()));
                return;
            }
        };

        if packet.destination == self.cfg.call {
            self.deliver_local(packet, ax25_source, now);
        } else {
            self.forward(packet);
        }
    }

    /// Record a failed AX.25/NET/ROM link to `next_hop`.  Three consecutive
    /// failures remove every learned route through that neighbour.
    pub fn note_link_failure(&mut self, next_hop: &Callsign) {
        self.routes.note_failure(next_hop);
        self.events.push_back(NetRomNodeEvent::LinkFailure {
            neighbour: next_hop.clone(),
        });
    }

    /// Record a successful exchange with `next_hop`, clearing its failure
    /// count.
    pub fn note_link_success(&mut self, next_hop: &Callsign) {
        self.routes.note_success(next_hop);
    }

    /// Encapsulate and route a raw IP packet through NET/ROM.  The packet is
    /// delivered to `destination` (this node emits an [`NetRomNodeEvent::IpPacket`])
    /// or queued for the next hop on the best route.
    pub fn send_ip(
        &mut self,
        destination: Callsign,
        payload: Vec<u8>,
    ) -> Result<(), NetRomNodeError> {
        let frame = NetRomFrame::ip(
            self.cfg.call.clone(),
            destination.clone(),
            self.cfg.ttl,
            payload,
        );
        if destination == self.cfg.call {
            self.events.push_back(NetRomNodeEvent::IpPacket {
                from: self.cfg.call.clone(),
                to: destination,
                payload: frame.payload.clone(),
            });
            return Ok(());
        }
        let routed = self.routes.forward(&frame).or_else(|| {
            if frame.ttl > 1 && self.routes.neighbour(&destination).is_some() {
                let mut forwarded = frame.clone();
                forwarded.ttl -= 1;
                Some((destination.clone(), forwarded))
            } else {
                None
            }
        });
        match routed {
            Some((next_hop, forwarded)) => {
                self.tx.push_back(NetRomTx::Frame {
                    next_hop,
                    frame: forwarded,
                });
                Ok(())
            }
            None => Err(NetRomNodeError::NoRoute(destination)),
        }
    }

    /// Run circuit timers and the periodic NODES broadcast.
    pub fn poll(&mut self, now: Duration) {
        if let Some(deadline) = self.next_broadcast {
            if now >= deadline {
                self.queue_broadcast();
                let interval = self.cfg.broadcast_interval;
                self.next_broadcast = if interval.is_zero() {
                    None
                } else {
                    Some(now + interval)
                };
            }
        }

        let keys: Vec<CircuitKey> = self.circuits.keys().copied().collect();
        for key in keys {
            let events = match self.circuits.get_mut(&key) {
                Some(entry) => entry.circuit.poll(now),
                None => continue,
            };
            self.handle_circuit_events(key, events);
        }
    }

    // -- internals ------------------------------------------------------------

    fn deliver_local(&mut self, packet: NetRomFrame, ax25_source: Callsign, now: Duration) {
        // IP-over-NET/ROM carries a raw IP packet with no transport circuit.
        if packet.is_ip() {
            self.events.push_back(NetRomNodeEvent::IpPacket {
                from: packet.source.clone(),
                to: packet.destination.clone(),
                payload: packet.payload,
            });
            return;
        }
        if packet.opcode() == NR_CONNREQ {
            // A retransmitted CONNREQ for an existing circuit: resend the
            // CONNACK rather than creating a second circuit.
            let existing = self.circuits.iter().find_map(|(key, entry)| {
                let c = &entry.circuit;
                (c.remote_node() == &packet.source
                    && c.peer_circuit() == (packet.circuit_index, packet.circuit_id))
                    .then_some(*key)
            });
            if let Some(key) = existing {
                let connack = self.make_connack_for(key);
                if let Some(connack) = connack {
                    self.queue_frame(key, connack);
                }
                return;
            }

            if !self.cfg.accept_incoming {
                self.refuse_connect(&packet, ax25_source);
                return;
            }

            let (index, id) = self.alloc_circuit();
            let key = circuit_key(index, id);
            let mut circuit = match Circuit::from_connreq(
                self.cfg.circuit.clone(),
                self.cfg.call.clone(),
                &packet,
                index,
                id,
            ) {
                Ok(c) => c,
                Err(e) => {
                    self.events
                        .push_back(NetRomNodeEvent::ProtocolError(e.to_string()));
                    return;
                }
            };
            let events = match circuit.accept(&packet, now) {
                Ok(e) => e,
                Err(e) => {
                    self.events
                        .push_back(NetRomNodeEvent::ProtocolError(e.to_string()));
                    return;
                }
            };
            self.circuits.insert(
                key,
                CircuitEntry {
                    circuit,
                    next_hop: ax25_source,
                    incoming: true,
                },
            );
            self.handle_circuit_events(key, events);
            return;
        }

        // Find the local circuit by the circuit index/id in the packet.
        let key = self.circuits.iter().find_map(|(key, entry)| {
            (entry.circuit.my_circuit() == (packet.circuit_index, packet.circuit_id)
                && entry.circuit.remote_node() == &packet.source)
                .then_some(*key)
        });
        let Some(key) = key else {
            self.events
                .push_back(NetRomNodeEvent::ProtocolError(format!(
                    "packet for unknown circuit {:02x}/{:02x} from {}",
                    packet.circuit_index, packet.circuit_id, ax25_source
                )));
            return;
        };
        let events = match self.circuits.get_mut(&key) {
            Some(entry) => entry.circuit.receive(&packet, now),
            None => return,
        };
        self.handle_circuit_events(key, events);
    }

    fn forward(&mut self, packet: NetRomFrame) {
        let routed = self.routes.forward(&packet).or_else(|| {
            // A configured neighbour is reachable directly even before it has
            // appeared in a NODES broadcast.
            if packet.ttl > 1 && self.routes.neighbour(&packet.destination).is_some() {
                let mut forwarded = packet.clone();
                forwarded.ttl -= 1;
                Some((packet.destination.clone(), forwarded))
            } else {
                None
            }
        });
        match routed {
            Some((next_hop, forwarded)) => {
                self.events.push_back(NetRomNodeEvent::Forwarded {
                    destination: packet.destination.clone(),
                    next_hop: next_hop.clone(),
                });
                self.tx.push_back(NetRomTx::Frame {
                    next_hop,
                    frame: forwarded,
                });
            }
            None => self.events.push_back(NetRomNodeEvent::Unreachable {
                destination: packet.destination,
            }),
        }
    }

    fn refuse_connect(&mut self, packet: &NetRomFrame, next_hop: Callsign) {
        let mut connack = NetRomFrame::base(
            self.cfg.call.clone(),
            packet.source.clone(),
            self.cfg.ttl,
            packet.circuit_index,
            packet.circuit_id,
            0,
            0,
            NR_CONNACK,
            NR_CHOKE_FLAG,
        );
        connack.payload = vec![self.cfg.circuit.window];
        self.events.push_back(NetRomNodeEvent::Refused {
            from: packet.source.clone(),
            user: packet.conn_user().unwrap_or_else(|| packet.source.clone()),
        });
        self.tx.push_back(NetRomTx::Frame {
            next_hop,
            frame: connack,
        });
    }

    fn make_connack_for(&self, key: CircuitKey) -> Option<NetRomFrame> {
        let entry = self.circuits.get(&key)?;
        let mut connack = NetRomFrame::base(
            self.cfg.call.clone(),
            entry.circuit.remote_node().clone(),
            self.cfg.ttl,
            entry.circuit.peer_circuit().0,
            entry.circuit.peer_circuit().1,
            entry.circuit.my_circuit().0,
            entry.circuit.my_circuit().1,
            NR_CONNACK,
            0,
        );
        connack.payload = vec![entry.circuit.window()];
        if entry.circuit.bpq_params().is_some() {
            connack.set_connack_bpq(self.cfg.ttl, entry.circuit.compression_negotiated());
        }
        Some(connack)
    }

    fn handle_circuit_events(&mut self, key: CircuitKey, events: Vec<CircuitEvent>) {
        for event in events {
            match event {
                CircuitEvent::Transmit(frame) => {
                    if self.circuits.contains_key(&key) {
                        self.queue_frame(key, frame);
                    }
                }
                CircuitEvent::Connected => {
                    if let Some(entry) = self.circuits.get(&key) {
                        self.routes.note_success(&entry.next_hop);
                        self.events.push_back(NetRomNodeEvent::CircuitConnected {
                            circuit: key,
                            local_user: entry.circuit.user().clone(),
                            remote_node: entry.circuit.remote_node().clone(),
                            remote_user: entry.circuit.origin().clone(),
                            incoming: entry.incoming,
                        });
                    }
                }
                CircuitEvent::Data(data) => {
                    if let Some(entry) = self.circuits.get(&key) {
                        self.events.push_back(NetRomNodeEvent::CircuitData {
                            circuit: key,
                            remote_node: entry.circuit.remote_node().clone(),
                            remote_user: entry.circuit.origin().clone(),
                            data,
                        });
                    }
                }
                CircuitEvent::Disconnected(reason) => {
                    if let Some(entry) = self.circuits.get(&key) {
                        if reason == DisconnectReason::Timeout {
                            self.routes.note_failure(&entry.next_hop);
                            self.events.push_back(NetRomNodeEvent::LinkFailure {
                                neighbour: entry.next_hop.clone(),
                            });
                        }
                        self.events.push_back(NetRomNodeEvent::CircuitDisconnected {
                            circuit: key,
                            remote_node: entry.circuit.remote_node().clone(),
                            remote_user: entry.circuit.origin().clone(),
                            reason,
                        });
                    }
                    self.circuits.remove(&key);
                }
                CircuitEvent::ProtocolError(message) => {
                    self.events
                        .push_back(NetRomNodeEvent::ProtocolError(message));
                }
            }
        }
    }

    fn queue_frame(&mut self, key: CircuitKey, frame: NetRomFrame) {
        let next_hop = self
            .circuits
            .get(&key)
            .map(|e| e.next_hop.clone())
            .or_else(|| self.next_hop_for(&frame.destination));
        if let Some(next_hop) = next_hop {
            self.tx.push_back(NetRomTx::Frame { next_hop, frame });
        } else {
            self.events.push_back(NetRomNodeEvent::Unreachable {
                destination: frame.destination,
            });
        }
    }

    fn next_hop_for(&self, destination: &Callsign) -> Option<Callsign> {
        if let Some(route) = self.routes.best_route(destination) {
            return Some(route.neighbour.clone());
        }
        // A configured neighbour is reachable directly even before any
        // NODES broadcast has been heard.
        if self.routes.neighbour(destination).is_some() {
            return Some(destination.clone());
        }
        None
    }

    fn alloc_circuit(&mut self) -> (u8, u8) {
        loop {
            let value = self.next_circuit;
            self.next_circuit = if value >= 0xFFFF { 1 } else { value + 1 };
            let index = (value >> 8) as u8;
            let id = (value & 0xFF) as u8;
            if index == 0 && id == 0 {
                continue;
            }
            let used = self
                .circuits
                .values()
                .any(|e| e.circuit.my_circuit() == (index, id));
            if !used {
                return (index, id);
            }
        }
    }

    fn broadcast_info(&self, exclude: Option<&Callsign>) -> Vec<u8> {
        let mut routes = Vec::new();
        let max_entries = 11;
        for neighbour in self.routes.neighbours() {
            if routes.len() >= max_entries {
                break;
            }
            routes.push(NodesRoute {
                node: neighbour.call.clone(),
                mnemonic: String::new(),
                neighbour: neighbour.call.clone(),
                quality: neighbour.quality,
            });
        }
        for route in self.routes.broadcast_routes(exclude) {
            if routes.len() >= max_entries {
                break;
            }
            if self.routes.neighbour(&route.node).is_some() {
                continue; // already advertised as a direct neighbour
            }
            routes.push(route);
        }
        NodesBroadcast {
            mnemonic: self.cfg.alias.clone(),
            routes,
        }
        .encode()
    }

    fn queue_broadcast(&mut self) {
        let neighbours: Vec<Callsign> = self
            .routes
            .neighbours()
            .map(|neighbour| neighbour.call.clone())
            .collect();
        let mut sent: Vec<(Vec<(String, u8, bool)>, Vec<u8>)> = Vec::new();
        if neighbours.is_empty() {
            let info = self.broadcast_info(None);
            for digipeaters in self.broadcast_paths() {
                if sent
                    .iter()
                    .any(|(path, old)| *path == digipeaters && *old == info)
                {
                    continue;
                }
                sent.push((digipeaters.clone(), info.clone()));
                self.tx.push_back(NetRomTx::Nodes {
                    info: info.clone(),
                    digipeaters,
                });
            }
            return;
        }
        for neighbour in &neighbours {
            // Split horizon: do not advertise routes back out through the
            // neighbour they point at.
            let info = self.broadcast_info(Some(neighbour));
            let digipeaters = self
                .cfg
                .neighbour_digipeaters
                .get(&neighbour.display())
                .cloned()
                .unwrap_or_else(|| self.cfg.digipeaters.clone());
            if sent
                .iter()
                .any(|(path, old)| *path == digipeaters && *old == info)
            {
                continue;
            }
            sent.push((digipeaters.clone(), info.clone()));
            self.tx.push_back(NetRomTx::Nodes { info, digipeaters });
        }
    }

    /// Distinct AX.25 paths that should each receive a NODES broadcast.
    ///
    /// Without per-neighbour overrides this is the single global path.  With
    /// overrides, each configured neighbour contributes its path; the global
    /// path is added when at least one neighbour (or no neighbour at all)
    /// uses it.  Identical paths are sent once.
    fn broadcast_paths(&self) -> Vec<Vec<(String, u8, bool)>> {
        if self.cfg.neighbour_digipeaters.is_empty() {
            return vec![self.cfg.digipeaters.clone()];
        }
        let mut paths: Vec<Vec<(String, u8, bool)>> = Vec::new();
        let mut need_global = self.cfg.neighbours.is_empty();
        for (call, _) in &self.cfg.neighbours {
            match self.cfg.neighbour_digipeaters.get(&call.display()) {
                Some(path) => {
                    if !paths.contains(path) {
                        paths.push(path.clone());
                    }
                }
                None => need_global = true,
            }
        }
        if need_global && !paths.contains(&self.cfg.digipeaters) {
            paths.push(self.cfg.digipeaters.clone());
        }
        if paths.is_empty() {
            paths.push(self.cfg.digipeaters.clone());
        }
        paths
    }

    /// Convenience for callers: wrap a [`NetRomTx`] into an AX.25 UI frame.
    pub fn wrap_tx(&self, tx: &NetRomTx) -> Vec<u8> {
        let _global: Vec<(&str, u8, bool)> = self
            .cfg
            .digipeaters
            .iter()
            .map(|(call, ssid, repeated)| (call.as_str(), *ssid, *repeated))
            .collect();
        match tx {
            NetRomTx::Nodes { info, digipeaters } => {
                let path: Vec<(&str, u8, bool)> = digipeaters
                    .iter()
                    .map(|(call, ssid, repeated)| (call.as_str(), *ssid, *repeated))
                    .collect();
                crate::ax25::build_frame(
                    (&self.cfg.call.call, self.cfg.call.ssid),
                    ("NODES", 0),
                    &path,
                    &[0x03],
                    Some(NETROM_PID),
                    info,
                    true,
                )
            }
            NetRomTx::Frame { next_hop, frame } => {
                let path: Vec<(&str, u8, bool)> = self
                    .cfg
                    .neighbour_digipeaters
                    .get(&next_hop.display())
                    .unwrap_or(&self.cfg.digipeaters)
                    .iter()
                    .map(|(call, ssid, repeated)| (call.as_str(), *ssid, *repeated))
                    .collect();
                wrap_ax25(&self.cfg.call, next_hop, frame, &path)
            }
        }
    }
}

impl std::fmt::Debug for NetRomNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetRomNode")
            .field("call", &self.cfg.call)
            .field("alias", &self.cfg.alias)
            .field("circuits", &self.circuits.len())
            .field("routes", &self.routes.route_count())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::netrom::{NR_INFO, NR_INFOACK, NodesBroadcast, NodesRoute};
    use crate::netrom_circuit::CircuitConfig;
    use crate::netrom_circuit::CircuitState;

    fn cs(s: &str) -> Callsign {
        Callsign::parse(s).unwrap()
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn node_cfg(call: &str) -> NetRomNodeConfig {
        let mut cfg = NetRomNodeConfig::new(cs(call));
        cfg.circuit = CircuitConfig {
            window: 4,
            n2: 3,
            t1: Duration::from_millis(200),
            t2: Duration::from_millis(20),
            t4: Duration::from_millis(200),
            ttl: 16,
            paclen: 64,
            spy: false,
            compress: false,
        };
        cfg
    }

    fn parse_wire(raw: &[u8]) -> Ax25Frame {
        Ax25Frame::parse(raw).unwrap()
    }

    #[test]
    fn accepts_an_incoming_circuit_and_data() {
        let mut node = NetRomNode::new(node_cfg("GB7BBB"));
        let mut peer = Circuit::new(
            CircuitConfig {
                t2: Duration::from_millis(20),
                ..Default::default()
            },
            cs("GB7AAA"),
            cs("GB7BBB"),
            cs("M0AAA"),
            cs("GB7AAA"),
            1,
            2,
        );
        let now = ms(1);
        let connreq = peer.connect(now).unwrap();
        let connreq = match &connreq[0] {
            CircuitEvent::Transmit(f) => f.clone(),
            _ => panic!("no CONNREQ"),
        };
        let raw = crate::netrom::wrap_ax25(&cs("GB7AAA"), &cs("GB7BBB"), &connreq, &[]);
        node.receive_ax25(&parse_wire(&raw), now);

        let events = node.take_events();
        assert!(events.iter().any(|e| matches!(
            e,
            NetRomNodeEvent::CircuitConnected { incoming: true, local_user, .. }
                if local_user == &cs("M0AAA")
        )));

        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        let connack = match &tx[0] {
            NetRomTx::Frame { next_hop, frame } => {
                assert_eq!(next_hop, &cs("GB7AAA"));
                frame.clone()
            }
            _ => panic!("expected a frame"),
        };
        let ev = peer.receive(&connack, now);
        assert!(ev.iter().any(|e| matches!(e, CircuitEvent::Connected)));

        // Peer sends data; node surfaces it.
        let info = peer.send_data(b"hello", now).unwrap();
        let info = match &info[0] {
            CircuitEvent::Transmit(f) => f.clone(),
            _ => panic!("no INFO"),
        };
        let raw = crate::netrom::wrap_ax25(&cs("GB7AAA"), &cs("GB7BBB"), &info, &[]);
        node.receive_ax25(&parse_wire(&raw), now);
        let events = node.take_events();
        assert!(events.iter().any(|e| matches!(
            e,
            NetRomNodeEvent::CircuitData { data, .. } if data == b"hello"
        )));
    }

    #[test]
    fn routes_and_forwards_after_learning_nodes_broadcast() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);

        let broadcast = NodesBroadcast {
            mnemonic: "NNN".to_string(),
            routes: vec![NodesRoute {
                node: cs("GB7DDD"),
                mnemonic: "DDD".to_string(),
                neighbour: cs("GB7NNN"),
                quality: 200,
            }],
        };
        let raw = crate::ax25::build_frame(
            ("GB7NNN", 0),
            ("NODES", 0),
            &[],
            &[0x03],
            Some(NETROM_PID),
            &broadcast.encode(),
            true,
        );
        node.receive_ax25(&parse_wire(&raw), ms(1));
        assert!(
            node.take_events()
                .iter()
                .any(|e| matches!(e, NetRomNodeEvent::NodesHeard { .. }))
        );
        assert_eq!(
            node.routes().best_route(&cs("GB7DDD")).unwrap().neighbour,
            cs("GB7NNN")
        );

        let packet = NetRomFrame::base(cs("GB7XXX"), cs("GB7DDD"), 8, 0, 0, 0, 0, NR_INFO, 0);
        let raw = crate::netrom::wrap_ax25(&cs("GB7XXX"), &cs("GB7RRR"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(2));
        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        match &tx[0] {
            NetRomTx::Frame { next_hop, frame } => {
                assert_eq!(next_hop, &cs("GB7NNN"));
                assert_eq!(frame.ttl, 7, "TTL decremented");
                assert_eq!(frame.destination, cs("GB7DDD"));
            }
            _ => panic!("expected forwarded frame"),
        }
    }

    #[test]
    fn sends_ip_packets_to_a_direct_neighbour() {
        let mut cfg = node_cfg("GB7AAA");
        cfg.neighbours = vec![(cs("GB7BBB"), 200)];
        let mut node = NetRomNode::new(cfg);
        node.send_ip(cs("GB7BBB"), b"\x45\x00ip payload".to_vec())
            .unwrap();
        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        match &tx[0] {
            NetRomTx::Frame { next_hop, frame } => {
                assert_eq!(next_hop, &cs("GB7BBB"));
                assert!(frame.is_ip());
                assert_eq!(frame.destination, cs("GB7BBB"));
                assert_eq!(frame.payload, b"\x45\x00ip payload");
                assert_eq!(frame.ttl, cfg_ttl(&node) - 1, "TTL decremented on send");
            }
            _ => panic!("expected an IP frame"),
        }
        assert_eq!(
            node.send_ip(cs("GB7ZZZ"), vec![]),
            Err(NetRomNodeError::NoRoute(cs("GB7ZZZ")))
        );
    }

    // The node does not expose its TTL, so recover it from a fresh frame.
    fn cfg_ttl(node: &NetRomNode) -> u8 {
        node.cfg.ttl
    }

    #[test]
    fn receives_ip_over_netrom_addressed_to_this_node() {
        let mut node = NetRomNode::new(node_cfg("GB7BBB"));
        let packet = NetRomFrame::ip(cs("GB7AAA"), cs("GB7BBB"), 16, b"\x45\x00hello ip".to_vec());
        let raw = crate::netrom::wrap_ax25(&cs("GB7AAA"), &cs("GB7BBB"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        let events = node.take_events();
        assert!(events.iter().any(|e| matches!(
            e,
            NetRomNodeEvent::IpPacket { from, to, payload }
                if from == &cs("GB7AAA") && to == &cs("GB7BBB")
                    && payload == b"\x45\x00hello ip"
        )));
    }

    #[test]
    fn sends_ip_packets_through_a_learned_route() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);
        let broadcast = NodesBroadcast {
            mnemonic: "NNN".to_string(),
            routes: vec![NodesRoute {
                node: cs("GB7DDD"),
                mnemonic: "DDD".to_string(),
                neighbour: cs("GB7NNN"),
                quality: 200,
            }],
        };
        let raw = crate::ax25::build_frame(
            ("GB7NNN", 0),
            ("NODES", 0),
            &[],
            &[0x03],
            Some(NETROM_PID),
            &broadcast.encode(),
            true,
        );
        node.receive_ax25(&parse_wire(&raw), ms(1));
        node.take_events();

        node.send_ip(cs("GB7DDD"), b"ip via route".to_vec())
            .unwrap();
        let tx = node.take_tx();
        match &tx[0] {
            NetRomTx::Frame { next_hop, frame } => {
                assert_eq!(next_hop, &cs("GB7NNN"));
                assert!(frame.is_ip());
                assert_eq!(frame.destination, cs("GB7DDD"));
                assert_eq!(frame.payload, b"ip via route");
            }
            _ => panic!("expected an IP frame via the learned next hop"),
        }
    }

    #[test]
    fn link_failures_remove_routes_through_the_neighbour() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);
        let broadcast = NodesBroadcast {
            mnemonic: "NNN".to_string(),
            routes: vec![NodesRoute {
                node: cs("GB7DDD"),
                mnemonic: "DDD".to_string(),
                neighbour: cs("GB7NNN"),
                quality: 200,
            }],
        };
        let raw = crate::ax25::build_frame(
            ("GB7NNN", 0),
            ("NODES", 0),
            &[],
            &[0x03],
            Some(NETROM_PID),
            &broadcast.encode(),
            true,
        );
        node.receive_ax25(&parse_wire(&raw), ms(1));
        assert!(node.routes().best_route(&cs("GB7DDD")).is_some());

        for _ in 0..3 {
            node.note_link_failure(&cs("GB7NNN"));
        }
        assert!(
            node.routes().best_route(&cs("GB7DDD")).is_none(),
            "three link failures must drop the route"
        );
        assert!(
            node.take_events()
                .iter()
                .any(|e| matches!(e, NetRomNodeEvent::LinkFailure { neighbour } if neighbour == &cs("GB7NNN")))
        );
        node.note_link_success(&cs("GB7NNN"));
    }

    #[test]
    fn link_failure_fails_over_to_backup_route_and_recovers() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.neighbours = vec![(cs("GB7NNN"), 200), (cs("GB7BBB"), 200)];
        let mut node = NetRomNode::new(cfg);
        let broadcasts = [
            (
                "GB7NNN",
                NodesBroadcast {
                    mnemonic: "NNN".to_string(),
                    routes: vec![NodesRoute {
                        node: cs("GB7DDD"),
                        mnemonic: "DDD".to_string(),
                        neighbour: cs("GB7NNN"),
                        quality: 200,
                    }],
                },
            ),
            (
                "GB7BBB",
                NodesBroadcast {
                    mnemonic: "BBB".to_string(),
                    routes: vec![NodesRoute {
                        node: cs("GB7DDD"),
                        mnemonic: "DDD".to_string(),
                        neighbour: cs("GB7BBB"),
                        quality: 180,
                    }],
                },
            ),
        ];
        for (from, broadcast) in &broadcasts {
            let raw = crate::ax25::build_frame(
                (from, 0),
                ("NODES", 0),
                &[],
                &[0x03],
                Some(NETROM_PID),
                &broadcast.encode(),
                true,
            );
            node.receive_ax25(&parse_wire(&raw), ms(1));
        }
        let send_next_hop = |node: &mut NetRomNode| -> Callsign {
            node.send_ip(cs("GB7DDD"), b"ping".to_vec()).unwrap();
            match node.take_tx().remove(0) {
                NetRomTx::Frame { next_hop, .. } => next_hop,
                _ => panic!("expected a routed frame"),
            }
        };
        assert_eq!(send_next_hop(&mut node), cs("GB7NNN"));
        node.note_link_failure(&cs("GB7NNN"));
        assert_eq!(send_next_hop(&mut node), cs("GB7BBB"));
        node.note_link_success(&cs("GB7NNN"));
        assert_eq!(send_next_hop(&mut node), cs("GB7NNN"));
        let _ = node.take_events();
    }

    #[test]
    fn nodes_broadcast_applies_split_horizon_per_neighbour() {
        let mut cfg = node_cfg("GB7AAA");
        cfg.neighbours = vec![(cs("GB7BBB"), 200), (cs("GB7CCC"), 200)];
        cfg.neighbour_digipeaters
            .insert("GB7BBB".to_string(), vec![("WIDE1".to_string(), 1, false)]);
        cfg.neighbour_digipeaters
            .insert("GB7CCC".to_string(), vec![("WIDE2".to_string(), 2, false)]);
        let mut node = NetRomNode::new(cfg);
        node.routes_mut()
            .add_static_route(cs("GB7DDD"), "DDD", cs("GB7BBB"), 200, ms(1));
        node.routes_mut()
            .add_static_route(cs("GB7EEE"), "EEE", cs("GB7CCC"), 200, ms(1));
        node.queue_broadcast();
        let tx = node.take_tx();
        assert_eq!(tx.len(), 2, "one NODES copy per neighbour path");
        for item in tx {
            let NetRomTx::Nodes { info, digipeaters } = item else {
                panic!("expected NODES")
            };
            let bc = NodesBroadcast::parse(&info).unwrap();
            if digipeaters[0].0 == "WIDE1" {
                assert!(bc.routes.iter().all(|r| r.node != cs("GB7DDD")));
                assert!(bc.routes.iter().any(|r| r.node == cs("GB7EEE")));
            } else {
                assert!(bc.routes.iter().all(|r| r.node != cs("GB7EEE")));
                assert!(bc.routes.iter().any(|r| r.node == cs("GB7DDD")));
            }
        }
    }

    #[test]
    fn local_nodes_broadcast_is_periodic() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.alias = "RRR".to_string();
        cfg.broadcast_interval = Duration::from_millis(100);
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);
        node.start(ms(10));
        assert!(node.take_tx().is_empty());
        node.poll(ms(111));
        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        let info = match &tx[0] {
            NetRomTx::Nodes { info, .. } => info.clone(),
            _ => panic!("expected a NODES broadcast"),
        };
        let bc = NodesBroadcast::parse(&info).unwrap();
        assert_eq!(bc.mnemonic, "RRR");
        assert!(bc.routes.iter().any(|r| r.node == cs("GB7NNN")));
        node.poll(ms(150));
        assert!(node.take_tx().is_empty(), "interval not elapsed");
        node.poll(ms(211));
        assert_eq!(node.take_tx().len(), 1);
    }

    #[test]
    fn originates_a_circuit_through_a_route() {
        let mut cfg = node_cfg("GB7AAA");
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);
        let mut route = NodesBroadcast {
            mnemonic: "NNN".to_string(),
            routes: vec![NodesRoute {
                node: cs("GB7DDD"),
                mnemonic: "DDD".to_string(),
                neighbour: cs("GB7NNN"),
                quality: 200,
            }],
        };
        // Learn the route from NNN.
        let raw = crate::ax25::build_frame(
            ("GB7NNN", 0),
            ("NODES", 0),
            &[],
            &[0x03],
            Some(NETROM_PID),
            &route.encode(),
            true,
        );
        node.receive_ax25(&parse_wire(&raw), ms(1));
        route.routes.clear();

        let key = node.connect(&cs("M0AAA"), &cs("GB7DDD"), ms(2)).unwrap();
        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        match &tx[0] {
            NetRomTx::Frame { next_hop, frame } => {
                assert_eq!(next_hop, &cs("GB7NNN"));
                assert_eq!(frame.destination, cs("GB7DDD"));
                assert_eq!(frame.opcode(), NR_CONNREQ);
                assert_eq!(frame.conn_user(), Some(cs("M0AAA")));
            }
            _ => panic!("expected CONNREQ"),
        }

        // A peer accepts and returns CONNACK.
        let connreq = match &tx[0] {
            NetRomTx::Frame { frame, .. } => frame.clone(),
            _ => unreachable!(),
        };
        let mut peer =
            Circuit::from_connreq(CircuitConfig::default(), cs("GB7DDD"), &connreq, 9, 8).unwrap();
        let events = peer.accept(&connreq, ms(3)).unwrap();
        let connack = match &events[0] {
            CircuitEvent::Transmit(f) => f.clone(),
            _ => panic!("no CONNACK"),
        };
        let raw = crate::netrom::wrap_ax25(&cs("GB7DDD"), &cs("GB7AAA"), &connack, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(3));
        assert!(node.take_events().iter().any(|e| matches!(
            e,
            NetRomNodeEvent::CircuitConnected {
                incoming: false,
                ..
            }
        )));
        assert_eq!(node.circuit(key).unwrap().state(), CircuitState::Connected);
    }

    #[test]
    fn refuses_incoming_when_disabled() {
        let mut cfg = node_cfg("GB7BBB");
        cfg.accept_incoming = false;
        let mut node = NetRomNode::new(cfg);
        let packet = NetRomFrame::connreq(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0AAA"),
            &cs("GB7AAA"),
            120,
        );
        let raw = crate::netrom::wrap_ax25(&cs("GB7AAA"), &cs("GB7BBB"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        match &tx[0] {
            NetRomTx::Frame { frame, .. } => {
                assert_eq!(frame.opcode(), NR_CONNACK);
                assert_ne!(frame.flags & NR_CHOKE_FLAG, 0);
            }
            _ => panic!("expected refusal"),
        }
        assert!(
            node.take_events()
                .iter()
                .any(|e| matches!(e, NetRomNodeEvent::Refused { .. }))
        );
        assert_eq!(node.circuits().count(), 0);
    }

    #[test]
    fn unreachable_packet_is_reported_not_forwarded() {
        let mut node = NetRomNode::new(node_cfg("GB7RRR"));
        let packet = NetRomFrame::base(cs("GB7XXX"), cs("GB7DDD"), 8, 0, 0, 0, 0, NR_INFO, 0);
        let raw = crate::netrom::wrap_ax25(&cs("GB7XXX"), &cs("GB7RRR"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        assert!(node.take_tx().is_empty());
        assert!(
            node.take_events()
                .iter()
                .any(|e| matches!(e, NetRomNodeEvent::Unreachable { .. }))
        );
    }

    #[test]
    fn direct_neighbour_is_forwarded_without_a_broadcast() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);
        let packet = NetRomFrame::base(cs("GB7XXX"), cs("GB7NNN"), 8, 0, 0, 0, 0, NR_INFO, 0);
        let raw = crate::netrom::wrap_ax25(&cs("GB7XXX"), &cs("GB7RRR"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        let tx = node.take_tx();
        assert_eq!(tx.len(), 1);
        match &tx[0] {
            NetRomTx::Frame { next_hop, frame } => {
                assert_eq!(next_hop, &cs("GB7NNN"));
                assert_eq!(frame.ttl, 7);
            }
            _ => panic!("expected forward"),
        }
    }

    #[test]
    fn own_transmissions_are_ignored() {
        let mut node = NetRomNode::new(node_cfg("GB7RRR"));
        let packet = NetRomFrame::base(cs("GB7RRR"), cs("GB7DDD"), 8, 0, 0, 0, 0, NR_INFO, 0);
        // A frame whose AX.25 source is our own call is our own echo.
        let raw = crate::netrom::wrap_ax25(&cs("GB7RRR"), &cs("GB7RRR"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        assert!(node.take_tx().is_empty());
        assert!(node.take_events().is_empty());
    }

    #[test]
    fn configured_digipeaters_are_applied() {
        let mut cfg = node_cfg("GB7BBB");
        cfg.digipeaters = vec![
            ("WIDE1".to_string(), 1, false),
            ("WIDE2".to_string(), 2, false),
        ];
        let node = NetRomNode::new(cfg);
        let packet = NetRomFrame::base(cs("GB7BBB"), cs("GB7AAA"), 16, 1, 2, 0, 0, NR_INFO, 0);
        let raw = node.wrap_tx(&NetRomTx::Frame {
            next_hop: cs("GB7AAA"),
            frame: packet,
        });
        let frame = Ax25Frame::parse(&raw).unwrap();
        let path: Vec<_> = frame
            .digipeaters
            .iter()
            .map(|address| (address.call.as_str(), address.ssid))
            .collect();
        assert_eq!(path, vec![("WIDE1", 1), ("WIDE2", 2)]);

        let nodes = node.wrap_tx(&NetRomTx::Nodes {
            info: vec![0xFF, b'A', b'B', b'C', b' ', b' ', b' '],
            digipeaters: vec![
                ("WIDE1".to_string(), 1, false),
                ("WIDE2".to_string(), 2, false),
            ],
        });
        let frame = Ax25Frame::parse(&nodes).unwrap();
        assert_eq!(frame.dest.call, "NODES");
        assert_eq!(frame.digipeaters.len(), 2);
        assert_eq!(frame.digipeaters[0].call, "WIDE1");
    }

    #[test]
    fn per_neighbour_paths_override_the_global_path() {
        let mut cfg = node_cfg("GB7BBB");
        cfg.digipeaters = vec![("WIDE1".to_string(), 1, false)];
        cfg.neighbour_digipeaters
            .insert("GB7AAA".to_string(), vec![("WIDE2".to_string(), 2, false)]);
        cfg.neighbours = vec![(cs("GB7AAA"), 200), (cs("GB7CCC"), 200)];
        cfg.broadcast_interval = Duration::from_millis(100);
        let mut node = NetRomNode::new(cfg);

        let packet = NetRomFrame::base(cs("GB7BBB"), cs("GB7AAA"), 16, 1, 2, 0, 0, NR_INFO, 0);
        let path_for = |next_hop: &Callsign| {
            let raw = node.wrap_tx(&NetRomTx::Frame {
                next_hop: next_hop.clone(),
                frame: packet.clone(),
            });
            let frame = Ax25Frame::parse(&raw).unwrap();
            frame
                .digipeaters
                .iter()
                .map(|a| (a.call.clone(), a.ssid))
                .collect::<Vec<_>>()
        };
        assert_eq!(path_for(&cs("GB7AAA")), vec![("WIDE2".to_string(), 2)]);
        assert_eq!(path_for(&cs("GB7CCC")), vec![("WIDE1".to_string(), 1)]);

        // One NODES copy per distinct neighbour path.
        node.start(ms(1));
        node.poll(ms(200));
        let broadcasts = node.take_tx();
        assert_eq!(broadcasts.len(), 2);
        let mut paths: Vec<Vec<(String, u8)>> = broadcasts
            .iter()
            .map(|tx| {
                let frame = Ax25Frame::parse(&node.wrap_tx(tx)).unwrap();
                frame
                    .digipeaters
                    .iter()
                    .map(|a| (a.call.clone(), a.ssid))
                    .collect()
            })
            .collect();
        paths.sort();
        assert_eq!(
            paths,
            vec![
                vec![("WIDE1".to_string(), 1)],
                vec![("WIDE2".to_string(), 2)],
            ]
        );
    }

    #[test]
    fn wrap_tx_produces_valid_ax25() {
        let node = NetRomNode::new(node_cfg("GB7BBB"));
        let packet = NetRomFrame::base(cs("GB7BBB"), cs("GB7AAA"), 16, 1, 2, 0, 0, NR_INFOACK, 0);
        let raw = node.wrap_tx(&NetRomTx::Frame {
            next_hop: cs("GB7AAA"),
            frame: packet.clone(),
        });
        let frame = Ax25Frame::parse(&raw).unwrap();
        assert_eq!(frame.dest.display(), "GB7AAA");
        assert_eq!(frame.src.display(), "GB7BBB");
        assert_eq!(frame.pid, Some(NETROM_PID));
        assert_eq!(NetRomFrame::parse(&frame.info).unwrap(), packet);

        let nodes = node.wrap_tx(&NetRomTx::Nodes {
            info: vec![0xFF, b'A', b'B', b'C', b' ', b' ', b' '],
            digipeaters: Vec::new(),
        });
        let frame = Ax25Frame::parse(&nodes).unwrap();
        assert_eq!(frame.dest.call, "NODES");
        assert_eq!(frame.pid, Some(NETROM_PID));
        assert_eq!(frame.info[0], 0xFF);
    }

    #[test]
    fn ignores_non_nodes_packet_addressed_to_another_ax25_station() {
        let mut node = NetRomNode::new(node_cfg("GB7BBB"));
        let packet = NetRomFrame::ip(cs("GB7AAA"), cs("GB7BBB"), 16, b"ip".to_vec());
        let raw = crate::netrom::wrap_ax25(&cs("GB7AAA"), &cs("GB7CCC"), &packet, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        assert!(node.take_events().is_empty());
        assert!(node.take_tx().is_empty());
    }

    #[test]
    fn direct_neighbour_route_uses_neighbour_as_next_hop() {
        let mut cfg = node_cfg("GB7RRR");
        cfg.neighbours = vec![(cs("GB7NNN"), 200)];
        let mut node = NetRomNode::new(cfg);
        let broadcast = NodesBroadcast {
            mnemonic: "NNN".to_string(),
            routes: vec![],
        };
        let raw = crate::ax25::build_frame(
            ("GB7NNN", 0),
            ("NODES", 0),
            &[],
            &[0x03],
            Some(NETROM_PID),
            &broadcast.encode(),
            true,
        );
        node.receive_ax25(&parse_wire(&raw), ms(1));
        let record = node.routes().node(&cs("GB7NNN")).unwrap();
        let direct = record
            .routes
            .iter()
            .find(|r| r.neighbour == cs("GB7NNN"))
            .expect("direct route uses the neighbour itself as next hop");
        assert_eq!(direct.obsolescence, crate::netrom::NR_DEFAULT_OBS);
        assert_eq!(node.take_events().len(), 1);
    }

    #[test]
    fn rebuilt_connack_reports_negotiated_compression() {
        let mut cfg = node_cfg("GB7BBB");
        cfg.circuit.compress = true;
        let mut node = NetRomNode::new(cfg);
        let req = NetRomFrame::connreq_ext(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0AAA"),
            &cs("GB7AAA"),
            0,
            true,
            false,
        );
        let raw = crate::netrom::wrap_ax25(&cs("GB7AAA"), &cs("GB7BBB"), &req, &[]);
        node.receive_ax25(&parse_wire(&raw), ms(1));
        let key = node
            .take_events()
            .into_iter()
            .find_map(|e| match e {
                NetRomNodeEvent::CircuitConnected { circuit, .. } => Some(circuit),
                _ => None,
            })
            .expect("incoming circuit connected");
        let connack = node.make_connack_for(key).expect("CONNACK rebuild");
        let bpq = connack.connack_bpq_params().expect("BPQ CONNACK extension");
        assert!(bpq.compress);
        assert_eq!(bpq.ttl, 16);
    }
}
