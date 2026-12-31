//! NET/ROM circuit (transport) state machine.
//!
//! NET/ROM's transport layer runs over the layer-3 packets in
//! [`crate::netrom`].  It has its own 8-bit sequence numbers, window, retry
//! count and timers, independent of the AX.25 link underneath.  This module
//! implements connection setup (`CONNREQ`/`CONNACK`), sequenced information
//! transfer (`INFO`/`INFOACK`, with `MORE` fragmentation), choke flow control
//! and disconnect.
//!
//! Like [`crate::link`], the circuit is deterministic and clock-free: callers
//! pass `now`, transmit the returned [`CircuitEvent::Transmit`] packets, and
//! feed received packets back through [`Circuit::receive`].

use std::collections::VecDeque;
use std::fmt;
use std::time::Duration;

use crate::link::Callsign;
use crate::netrom::{
    BpqConnReq, NR_BPQ_T1_MASK, NR_BPQ_T1_MAX, NR_CHOKE_FLAG, NR_COMP_FLAG, NR_CONNACK, NR_CONNREQ,
    NR_DISCACK, NR_DISCREQ, NR_INFO, NR_INFOACK, NR_MAX_PACKET_SIZE, NR_MORE_FLAG, NR_NAK_FLAG,
    NR_RESET, NetRomError, NetRomFrame,
};
use crate::netrom_compress::{
    CompressError, NR_MAX_COMPRESSED, NR_MAX_UNCOMPRESSED, compress, decompress,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CircuitConfig {
    /// Maximum unacknowledged INFO frames.
    pub window: u8,
    /// N2: retries before the circuit is declared failed.
    pub n2: u8,
    /// T1: acknowledgement/retry timeout.
    pub t1: Duration,
    /// T2: delayed acknowledgement.
    pub t2: Duration,
    /// T4: busy-peer recovery delay.
    pub t4: Duration,
    /// TTL placed in locally originated packets.
    pub ttl: u8,
    /// Maximum information bytes in one INFO packet.
    pub paclen: usize,
    /// Ask for a BPQ "spy" connection in an outgoing CONNREQ.  The flag is
    /// carried in the BPQ parameter extension; a node without an existing
    /// monitored session treats it as a normal connect.
    pub spy: bool,
    /// Offer and accept BPQ L4 (zlib) compression.  Compression is only
    /// used when both ends negotiate it.
    pub compress: bool,
}

impl Default for CircuitConfig {
    fn default() -> Self {
        Self {
            window: 4,
            n2: 3,
            t1: Duration::from_secs(120),
            t2: Duration::from_secs(5),
            t4: Duration::from_secs(180),
            ttl: 16,
            paclen: NR_MAX_PACKET_SIZE,
            spy: false,
            compress: false,
        }
    }
}

impl CircuitConfig {
    fn normalised(&self) -> Self {
        let mut c = self.clone();
        c.window = c.window.clamp(1, 127);
        c.n2 = c.n2.clamp(1, 32);
        c.t1 = c.t1.max(Duration::from_millis(1));
        c.t2 = c.t2.max(Duration::from_millis(1));
        c.t4 = c.t4.max(Duration::from_millis(1));
        c.paclen = c.paclen.clamp(1, NR_MAX_PACKET_SIZE);
        c
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CircuitState {
    Disconnected,
    AwaitingConnection,
    Connected,
    AwaitingRelease,
}

impl CircuitState {
    pub fn is_connected(self) -> bool {
        self == CircuitState::Connected
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisconnectReason {
    LocalRequest,
    PeerRequest,
    Refused,
    Timeout,
    Reset,
}

impl fmt::Display for DisconnectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            DisconnectReason::LocalRequest => "local request",
            DisconnectReason::PeerRequest => "peer request",
            DisconnectReason::Refused => "refused",
            DisconnectReason::Timeout => "timeout",
            DisconnectReason::Reset => "reset",
        };
        write!(f, "{s}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CircuitEvent {
    Transmit(NetRomFrame),
    Connected,
    Disconnected(DisconnectReason),
    Data(Vec<u8>),
    ProtocolError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CircuitError {
    NotConnected,
    AlreadyConnected,
    NoSuchCircuit,
    NetRom(NetRomError),
    Compression(CompressError),
}

impl fmt::Display for CircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CircuitError::NotConnected => write!(f, "circuit is not connected"),
            CircuitError::AlreadyConnected => write!(f, "circuit is already connected"),
            CircuitError::NoSuchCircuit => write!(f, "no such circuit"),
            CircuitError::NetRom(e) => write!(f, "{e}"),
            CircuitError::Compression(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CircuitError {}

impl From<NetRomError> for CircuitError {
    fn from(e: NetRomError) -> Self {
        CircuitError::NetRom(e)
    }
}

impl From<CompressError> for CircuitError {
    fn from(e: CompressError) -> Self {
        CircuitError::Compression(e)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SentFrame {
    seq: u8,
    payload: Vec<u8>,
    more: bool,
    compressed: bool,
}

/// One NET/ROM circuit endpoint.
#[derive(Clone, Debug)]
pub struct Circuit {
    cfg: CircuitConfig,
    local_node: Callsign,
    remote_node: Callsign,
    /// Local user (the L4 address this endpoint represents).
    user: Callsign,
    /// Remote user/origin from CONNREQ.
    origin: Callsign,

    my_index: u8,
    my_id: u8,
    your_index: u8,
    your_id: u8,

    state: CircuitState,
    vs: u8,
    va: u8,
    vr: u8,

    remote_busy: bool,
    own_busy: bool,

    /// Queued INFO payloads: (bytes, MORE follows, payload is compressed).
    tx_queue: VecDeque<(Vec<u8>, bool, bool)>,
    unacked: VecDeque<SentFrame>,
    reassembly: Vec<u8>,
    /// Compressed fragments received so far, expanded when MORE clears.
    compressed_rx: Vec<u8>,
    /// Both ends negotiated BPQ L4 compression.
    compress: bool,

    /// BPQ extended connect parameters requested by the peer (or by us, for
    /// an outgoing circuit).  `None` when no CONNREQ has been seen.
    bpq: Option<BpqConnReq>,
    /// Peer TTL learned from a BPQ extended CONNACK.
    peer_ttl: Option<u8>,
    /// Peer accepted BPQ L4 compression in its CONNACK.
    peer_compress: bool,

    ack_pending: bool,
    t1: Option<Duration>,
    t2: Option<Duration>,
    t4: Option<Duration>,
    retries: u8,
    t4_retries: u8,
}

impl Circuit {
    pub fn new(
        cfg: CircuitConfig,
        local_node: Callsign,
        remote_node: Callsign,
        user: Callsign,
        origin: Callsign,
        my_index: u8,
        my_id: u8,
    ) -> Self {
        Self {
            cfg: cfg.normalised(),
            local_node,
            remote_node,
            user,
            origin,
            my_index,
            my_id,
            your_index: 0,
            your_id: 0,
            state: CircuitState::Disconnected,
            vs: 0,
            va: 0,
            vr: 0,
            remote_busy: false,
            own_busy: false,
            tx_queue: VecDeque::new(),
            unacked: VecDeque::new(),
            reassembly: Vec::new(),
            compressed_rx: Vec::new(),
            compress: false,
            bpq: None,
            peer_ttl: None,
            peer_compress: false,
            ack_pending: false,
            t1: None,
            t2: None,
            t4: None,
            retries: 0,
            t4_retries: 0,
        }
    }

    /// Build an incoming endpoint from a CONNREQ.  The caller chooses the
    /// local circuit index/id (allocated by the node).
    pub fn from_connreq(
        cfg: CircuitConfig,
        local_node: Callsign,
        frame: &NetRomFrame,
        my_index: u8,
        my_id: u8,
    ) -> Result<Self, CircuitError> {
        if frame.opcode() != NR_CONNREQ {
            return Err(CircuitError::NoSuchCircuit);
        }
        let remote_node = frame.source.clone();
        let user = frame.conn_user().unwrap_or_else(|| remote_node.clone());
        let origin = frame.conn_origin().unwrap_or_else(|| remote_node.clone());
        let mut circuit = Self::new(cfg, local_node, remote_node, user, origin, my_index, my_id);
        circuit.your_index = frame.circuit_index;
        circuit.your_id = frame.circuit_id;
        if let Some(window) = frame.conn_window() {
            circuit.cfg.window = circuit.cfg.window.min(window.max(1));
        }
        if let Some(bpq) = frame.conn_bpq_params() {
            // A zero timeout means the peer's stack generated it from a
            // sub-second local T1; keep our default.  BPQ ignores values
            // above 300 s.
            if bpq.t1 > 0 && bpq.t1 <= NR_BPQ_T1_MAX {
                circuit.cfg.t1 = Duration::from_secs(u64::from(bpq.t1));
            }
            circuit.bpq = Some(bpq);
        }
        Ok(circuit)
    }

    pub fn local_node(&self) -> &Callsign {
        &self.local_node
    }

    pub fn remote_node(&self) -> &Callsign {
        &self.remote_node
    }

    pub fn user(&self) -> &Callsign {
        &self.user
    }

    pub fn origin(&self) -> &Callsign {
        &self.origin
    }

    pub fn state(&self) -> CircuitState {
        self.state
    }

    pub fn is_connected(&self) -> bool {
        self.state.is_connected()
    }

    pub fn my_circuit(&self) -> (u8, u8) {
        (self.my_index, self.my_id)
    }

    pub fn peer_circuit(&self) -> (u8, u8) {
        (self.your_index, self.your_id)
    }

    pub fn sequences(&self) -> (u8, u8, u8) {
        (self.va, self.vs, self.vr)
    }

    pub fn outstanding(&self) -> usize {
        self.unacked.len()
    }

    pub fn queued(&self) -> usize {
        self.tx_queue.len()
    }

    pub fn window(&self) -> u8 {
        self.cfg.window
    }

    /// BPQ extended connect parameters seen in the CONNREQ for this circuit
    /// (or the extension we sent on an outgoing circuit).
    pub fn bpq_params(&self) -> Option<BpqConnReq> {
        self.bpq
    }

    /// Peer TTL from a BPQ extended CONNACK, when one was received.
    pub fn peer_ttl(&self) -> Option<u8> {
        self.peer_ttl
    }

    /// True when the peer's CONNACK said it accepted BPQ L4 compression.
    pub fn peer_compress(&self) -> bool {
        self.peer_compress
    }

    /// True when a BPQ peer asked for a "spy" connection.
    pub fn spy_requested(&self) -> bool {
        self.bpq.is_some_and(|p| p.spy)
    }

    /// True when both ends negotiated BPQ L4 compression.
    pub fn compression_negotiated(&self) -> bool {
        self.compress
    }

    pub fn set_own_busy(&mut self, busy: bool) {
        self.own_busy = busy;
    }

    // -- application interface ------------------------------------------------

    pub fn connect(&mut self, now: Duration) -> Result<Vec<CircuitEvent>, CircuitError> {
        if self.state != CircuitState::Disconnected {
            return Err(CircuitError::AlreadyConnected);
        }
        self.state = CircuitState::AwaitingConnection;
        self.vs = 0;
        self.va = 0;
        self.vr = 0;
        self.retries = 0;
        self.remote_busy = false;
        self.ack_pending = false;
        self.unacked.clear();
        self.reassembly.clear();
        self.compressed_rx.clear();
        self.tx_queue.clear();
        self.compress = false;
        self.peer_ttl = None;
        self.peer_compress = false;
        self.stop_t2();
        self.stop_t4();
        let mut events = Vec::new();
        self.send_connreq(&mut events);
        self.t1 = Some(now + self.cfg.t1);
        Ok(events)
    }

    /// Accept an incoming CONNREQ and answer with CONNACK.
    pub fn accept(
        &mut self,
        frame: &NetRomFrame,
        now: Duration,
    ) -> Result<Vec<CircuitEvent>, CircuitError> {
        let _ = now;
        if frame.opcode() != NR_CONNREQ {
            return Err(CircuitError::NoSuchCircuit);
        }
        if self.state != CircuitState::Disconnected {
            return Err(CircuitError::AlreadyConnected);
        }
        let mut events = Vec::new();
        self.compress = self.cfg.compress && self.bpq.is_some_and(|p| p.compress);
        self.send_connack(&mut events);
        self.state = CircuitState::Connected;
        events.push(CircuitEvent::Connected);
        Ok(events)
    }

    pub fn send_data(
        &mut self,
        data: &[u8],
        now: Duration,
    ) -> Result<Vec<CircuitEvent>, CircuitError> {
        if !self.state.is_connected() {
            return Err(CircuitError::NotConnected);
        }
        let mut events = Vec::new();
        if data.is_empty() {
            return Ok(events);
        }
        if self.compress {
            for block in data.chunks(NR_MAX_UNCOMPRESSED) {
                match compress(block)? {
                    packed if packed.len() < block.len() => {
                        let chunks: Vec<&[u8]> = packed.chunks(self.cfg.paclen).collect();
                        let last = chunks.len().saturating_sub(1);
                        for (i, chunk) in chunks.into_iter().enumerate() {
                            self.tx_queue.push_back((chunk.to_vec(), i != last, true));
                        }
                    }
                    _ => self.queue_uncompressed(block),
                }
            }
        } else {
            self.queue_uncompressed(data);
        }
        self.fill_window(now, &mut events);
        Ok(events)
    }

    /// Split one uncompressed block into INFO payloads.
    fn queue_uncompressed(&mut self, data: &[u8]) {
        let chunks: Vec<&[u8]> = data.chunks(self.cfg.paclen).collect();
        let last = chunks.len().saturating_sub(1);
        for (i, chunk) in chunks.into_iter().enumerate() {
            self.tx_queue.push_back((chunk.to_vec(), i != last, false));
        }
    }

    pub fn disconnect(&mut self, now: Duration) -> Result<Vec<CircuitEvent>, CircuitError> {
        match self.state {
            CircuitState::Disconnected => Err(CircuitError::NotConnected),
            CircuitState::AwaitingRelease => Ok(Vec::new()),
            _ => {
                let mut events = Vec::new();
                self.send_disc(NR_DISCREQ, &mut events);
                self.state = CircuitState::AwaitingRelease;
                self.retries = 0;
                self.remote_busy = false;
                self.stop_t2();
                self.stop_t4();
                self.t1 = Some(now + self.cfg.t1);
                Ok(events)
            }
        }
    }

    /// Process one packet.  The caller routes it here by circuit index/id, or
    /// by node address for a CONNREQ that creates a new circuit.
    pub fn receive(&mut self, frame: &NetRomFrame, now: Duration) -> Vec<CircuitEvent> {
        let mut events = Vec::new();
        if frame.destination != self.local_node || frame.source != self.remote_node {
            events.push(CircuitEvent::ProtocolError(format!(
                "packet {} -> {} does not match circuit {} -> {}",
                frame.source.display(),
                frame.destination.display(),
                self.local_node.display(),
                self.remote_node.display()
            )));
            return events;
        }
        match self.state {
            CircuitState::Disconnected => {}
            CircuitState::AwaitingConnection => {
                self.receive_awaiting_connection(frame, now, &mut events)
            }
            CircuitState::Connected => self.receive_connected(frame, now, &mut events),
            CircuitState::AwaitingRelease => self.receive_awaiting_release(frame, now, &mut events),
        }
        events
    }

    pub fn poll(&mut self, now: Duration) -> Vec<CircuitEvent> {
        let mut events = Vec::new();
        if let Some(deadline) = self.t1 {
            if now >= deadline {
                self.on_t1(now, &mut events);
            }
        }
        if let Some(deadline) = self.t2 {
            if now >= deadline {
                self.ack_pending = false;
                self.t2 = None;
                self.send_infoack(false, &mut events);
            }
        }
        if let Some(deadline) = self.t4 {
            if now >= deadline {
                self.on_t4(now, &mut events);
            }
        }
        events
    }

    // -- state handlers -------------------------------------------------------

    fn receive_awaiting_connection(
        &mut self,
        frame: &NetRomFrame,
        now: Duration,
        events: &mut Vec<CircuitEvent>,
    ) {
        match frame.opcode() {
            NR_CONNACK => {
                if frame.circuit_index != self.my_index || frame.circuit_id != self.my_id {
                    events.push(CircuitEvent::ProtocolError(format!(
                        "CONNACK for circuit {:02x}/{:02x}, expected {:02x}/{:02x}",
                        frame.circuit_index, frame.circuit_id, self.my_index, self.my_id
                    )));
                    return;
                }
                if frame.flags & NR_CHOKE_FLAG != 0 {
                    self.fail(DisconnectReason::Refused, events);
                    return;
                }
                self.your_index = frame.peer_index;
                self.your_id = frame.peer_id;
                if let Some(w) = frame.conn_window() {
                    self.cfg.window = self.cfg.window.min(w.max(1));
                }
                if let Some(ext) = frame.connack_bpq_params() {
                    self.peer_ttl = Some(ext.ttl);
                    self.peer_compress = ext.compress;
                    self.compress = self.cfg.compress && ext.compress;
                }
                self.state = CircuitState::Connected;
                self.retries = 0;
                self.stop_t1();
                events.push(CircuitEvent::Connected);
            }
            NR_CONNREQ => {
                // Simultaneous connect: accept and answer with CONNACK.
                self.your_index = frame.circuit_index;
                self.your_id = frame.circuit_id;
                if let Some(bpq) = frame.conn_bpq_params() {
                    self.bpq = Some(bpq);
                }
                self.compress = self.cfg.compress && self.bpq.is_some_and(|p| p.compress);
                self.send_connack(events);
                self.state = CircuitState::Connected;
                self.retries = 0;
                self.remote_busy = false;
                self.ack_pending = false;
                self.stop_t1();
                self.stop_t2();
                self.stop_t4();
                events.push(CircuitEvent::Connected);
            }
            NR_DISCREQ => {
                self.send_disc(NR_DISCACK, events);
                self.fail(DisconnectReason::PeerRequest, events);
            }
            NR_RESET => self.fail(DisconnectReason::Reset, events),
            _ => {}
        }
        let _ = now;
    }

    fn receive_connected(
        &mut self,
        frame: &NetRomFrame,
        now: Duration,
        events: &mut Vec<CircuitEvent>,
    ) {
        if frame.circuit_index != self.my_index || frame.circuit_id != self.my_id {
            events.push(CircuitEvent::ProtocolError(format!(
                "circuit {:02x}/{:02x} does not match local {:02x}/{:02x}",
                frame.circuit_index, frame.circuit_id, self.my_index, self.my_id
            )));
            return;
        }

        match frame.opcode() {
            NR_INFO => {
                self.receive_info(frame, now, events);
            }
            NR_INFOACK => {
                if !self.nr_valid(frame.rx_seq) {
                    events.push(CircuitEvent::ProtocolError(format!(
                        "invalid N(R) {} in INFOACK",
                        frame.rx_seq
                    )));
                    return;
                }
                if frame.flags & NR_CHOKE_FLAG != 0 {
                    self.remote_busy = true;
                    self.start_t4(now);
                } else {
                    self.remote_busy = false;
                    self.stop_t4();
                }
                self.acknowledge(frame.rx_seq, now);
                if frame.flags & NR_NAK_FLAG != 0 {
                    if self.unacked.is_empty() {
                        self.fill_window(now, events);
                    } else {
                        self.retransmit_unacked(events);
                        self.restart_t1(now);
                    }
                } else {
                    self.fill_window(now, events);
                }
            }
            NR_CONNREQ => {
                // Peer reset/reconnected.
                self.your_index = frame.circuit_index;
                self.your_id = frame.circuit_id;
                if let Some(bpq) = frame.conn_bpq_params() {
                    self.bpq = Some(bpq);
                }
                self.compress = self.cfg.compress && self.bpq.is_some_and(|p| p.compress);
                self.send_connack(events);
                self.vs = 0;
                self.va = 0;
                self.vr = 0;
                self.unacked.clear();
                self.reassembly.clear();
                self.compressed_rx.clear();
                self.tx_queue.clear();
                self.remote_busy = false;
                self.ack_pending = false;
                self.retries = 0;
                self.stop_t1();
                self.stop_t2();
                self.stop_t4();
                events.push(CircuitEvent::Connected);
            }
            NR_DISCREQ => {
                self.send_disc(NR_DISCACK, events);
                self.fail(DisconnectReason::PeerRequest, events);
            }
            NR_DISCACK => {
                self.fail(DisconnectReason::LocalRequest, events);
            }
            NR_RESET => self.fail(DisconnectReason::Reset, events),
            _ => {
                events.push(CircuitEvent::ProtocolError(format!(
                    "unexpected NET/ROM opcode {}",
                    frame.opcode()
                )));
            }
        }
    }

    fn receive_awaiting_release(
        &mut self,
        frame: &NetRomFrame,
        now: Duration,
        events: &mut Vec<CircuitEvent>,
    ) {
        let _ = now;
        match frame.opcode() {
            NR_DISCACK => self.fail(DisconnectReason::LocalRequest, events),
            NR_DISCREQ => {
                self.send_disc(NR_DISCACK, events);
                self.fail(DisconnectReason::PeerRequest, events);
            }
            NR_RESET => self.fail(DisconnectReason::Reset, events),
            _ => {}
        }
    }

    fn receive_info(&mut self, frame: &NetRomFrame, now: Duration, events: &mut Vec<CircuitEvent>) {
        let ns = frame.tx_seq;
        let nr = frame.rx_seq;
        if !self.nr_valid(nr) {
            events.push(CircuitEvent::ProtocolError(format!(
                "invalid N(R) {nr} (va={}, vs={})",
                self.va, self.vs
            )));
            return;
        }
        self.acknowledge(nr, now);

        if frame.flags & NR_CHOKE_FLAG != 0 {
            self.remote_busy = true;
            self.start_t4(now);
        } else {
            self.remote_busy = false;
            self.stop_t4();
        }

        if frame.flags & NR_NAK_FLAG != 0 {
            // Peer reports a gap and asks for the missing frame.
            if self.unacked.is_empty() {
                self.fill_window(now, events);
            } else {
                self.retransmit_unacked(events);
                self.restart_t1(now);
            }
            return;
        }

        if ns == self.vr {
            if frame.flags & NR_COMP_FLAG != 0 {
                if self.compressed_rx.len() + frame.payload.len() > NR_MAX_COMPRESSED {
                    self.fail(DisconnectReason::Reset, events);
                    return;
                }
                self.compressed_rx.extend_from_slice(&frame.payload);
                if frame.flags & NR_MORE_FLAG == 0 {
                    let packed = std::mem::take(&mut self.compressed_rx);
                    match decompress(&packed, NR_MAX_UNCOMPRESSED) {
                        Ok(data) => events.push(CircuitEvent::Data(data)),
                        Err(e) => events.push(CircuitEvent::ProtocolError(format!(
                            "compressed INFO from {}: {e}",
                            self.remote_node.display()
                        ))),
                    }
                }
            } else {
                if !self.compressed_rx.is_empty() {
                    self.compressed_rx.clear();
                    events.push(CircuitEvent::ProtocolError(
                        "uncompressed INFO inside a compressed block".to_string(),
                    ));
                }
                if frame.flags & NR_MORE_FLAG != 0 {
                    if self.reassembly.len() + frame.payload.len() > 65_536 {
                        self.fail(DisconnectReason::Reset, events);
                        return;
                    }
                    self.reassembly.extend_from_slice(&frame.payload);
                } else if self.reassembly.is_empty() {
                    events.push(CircuitEvent::Data(frame.payload.clone()));
                } else {
                    self.reassembly.extend_from_slice(&frame.payload);
                    let data = std::mem::take(&mut self.reassembly);
                    events.push(CircuitEvent::Data(data));
                }
            }
            self.vr = self.vr.wrapping_add(1);
            self.ack_pending = true;
            self.t2 = Some(now + self.cfg.t2);
        } else if ns == self.vr.wrapping_sub(1) {
            // Duplicate; acknowledge again.
            self.ack_pending = true;
            self.t2 = Some(now + self.cfg.t2);
        } else {
            // Gap: send a negative acknowledgement.
            self.send_infoack(true, events);
            self.ack_pending = false;
        }

        self.fill_window(now, events);
    }

    // -- helpers --------------------------------------------------------------

    fn nr_valid(&self, nr: u8) -> bool {
        nr.wrapping_sub(self.va) <= self.vs.wrapping_sub(self.va)
    }

    fn acknowledge(&mut self, nr: u8, now: Duration) {
        if !self.nr_valid(nr) {
            return;
        }
        let count = nr.wrapping_sub(self.va) as usize;
        if count == 0 {
            // Duplicate acknowledgement: must not reset retries or extend T1.
            return;
        }
        for _ in 0..count {
            self.unacked.pop_front();
        }
        self.va = nr;
        self.retries = 0;
        if self.unacked.is_empty() {
            self.stop_t1();
        } else {
            self.restart_t1(now);
        }
    }

    fn fill_window(&mut self, now: Duration, events: &mut Vec<CircuitEvent>) {
        while self.state.is_connected()
            && !self.remote_busy
            && (self.unacked.len() as u8) < self.cfg.window
        {
            let Some((payload, more, compressed)) = self.tx_queue.pop_front() else {
                break;
            };
            let seq = self.vs;
            let mut flags = 0u8;
            if more {
                flags |= NR_MORE_FLAG;
            }
            if compressed {
                flags |= NR_COMP_FLAG;
            }
            if self.own_busy {
                flags |= NR_CHOKE_FLAG;
            }
            let frame = self.info_frame(seq, flags, &payload);
            events.push(CircuitEvent::Transmit(frame));
            self.unacked.push_back(SentFrame {
                seq,
                payload,
                more,
                compressed,
            });
            self.vs = self.vs.wrapping_add(1);
            // The outgoing INFO packet carries N(R).
            self.ack_pending = false;
            self.t2 = None;
            if self.t1.is_none() {
                self.t1 = Some(now + self.cfg.t1);
            }
        }
    }

    fn info_frame(&self, seq: u8, flags: u8, payload: &[u8]) -> NetRomFrame {
        let mut frame = NetRomFrame::base(
            self.local_node.clone(),
            self.remote_node.clone(),
            self.cfg.ttl,
            self.your_index,
            self.your_id,
            0,
            0,
            NR_INFO,
            flags,
        );
        frame.tx_seq = seq;
        frame.rx_seq = self.vr;
        frame.payload = payload.to_vec();
        frame
    }

    fn send_connreq(&mut self, events: &mut Vec<CircuitEvent>) {
        // BPQ reserves the top four bits of the timeout field; only the low
        // 12 bits are T1 seconds.
        let timeout = self.cfg.t1.as_secs().min(u64::from(NR_BPQ_T1_MASK)) as u16;
        let frame = NetRomFrame::connreq_ext(
            self.local_node.clone(),
            self.remote_node.clone(),
            self.cfg.ttl,
            self.my_index,
            self.my_id,
            self.cfg.window,
            &self.user,
            &self.origin,
            timeout,
            self.cfg.compress,
            self.cfg.spy,
        );
        self.bpq = Some(BpqConnReq {
            t1: timeout,
            compress: self.cfg.compress,
            spy: self.cfg.spy,
        });
        events.push(CircuitEvent::Transmit(frame));
    }

    fn send_connack(&mut self, events: &mut Vec<CircuitEvent>) {
        let mut frame = NetRomFrame::base(
            self.local_node.clone(),
            self.remote_node.clone(),
            self.cfg.ttl,
            self.your_index,
            self.your_id,
            self.my_index,
            self.my_id,
            NR_CONNACK,
            0,
        );
        frame.payload = vec![self.cfg.window];
        if self.bpq.is_some() {
            // The BPQ parameter extension appends our TTL and the
            // compression-accepted bit.
            frame.set_connack_bpq(self.cfg.ttl, self.compress);
        }
        events.push(CircuitEvent::Transmit(frame));
    }

    fn send_infoack(&mut self, nak: bool, events: &mut Vec<CircuitEvent>) {
        let mut flags = 0u8;
        if nak {
            flags |= NR_NAK_FLAG;
        }
        if self.own_busy {
            flags |= NR_CHOKE_FLAG;
        }
        let mut frame = NetRomFrame::base(
            self.local_node.clone(),
            self.remote_node.clone(),
            self.cfg.ttl,
            self.your_index,
            self.your_id,
            0,
            0,
            NR_INFOACK,
            flags,
        );
        frame.rx_seq = self.vr;
        events.push(CircuitEvent::Transmit(frame));
    }

    fn send_disc(&mut self, opcode: u8, events: &mut Vec<CircuitEvent>) {
        let frame = NetRomFrame::base(
            self.local_node.clone(),
            self.remote_node.clone(),
            self.cfg.ttl,
            self.your_index,
            self.your_id,
            0,
            0,
            opcode,
            0,
        );
        events.push(CircuitEvent::Transmit(frame));
    }

    fn retransmit_unacked(&mut self, events: &mut Vec<CircuitEvent>) {
        let frames: Vec<(u8, Vec<u8>, bool, bool)> = self
            .unacked
            .iter()
            .map(|f| (f.seq, f.payload.clone(), f.more, f.compressed))
            .collect();
        for (seq, payload, more, compressed) in frames {
            let mut flags = 0u8;
            if more {
                flags |= NR_MORE_FLAG;
            }
            if compressed {
                flags |= NR_COMP_FLAG;
            }
            if self.own_busy {
                flags |= NR_CHOKE_FLAG;
            }
            let frame = self.info_frame(seq, flags, &payload);
            events.push(CircuitEvent::Transmit(frame));
        }
    }

    fn fail(&mut self, reason: DisconnectReason, events: &mut Vec<CircuitEvent>) {
        self.state = CircuitState::Disconnected;
        self.stop_t1();
        self.stop_t2();
        self.stop_t4();
        self.unacked.clear();
        self.tx_queue.clear();
        self.reassembly.clear();
        self.compressed_rx.clear();
        self.compress = false;
        self.remote_busy = false;
        self.peer_ttl = None;
        self.peer_compress = false;
        self.ack_pending = false;
        self.retries = 0;
        events.push(CircuitEvent::Disconnected(reason));
    }

    fn on_t1(&mut self, now: Duration, events: &mut Vec<CircuitEvent>) {
        match self.state {
            CircuitState::Disconnected => self.stop_t1(),
            CircuitState::AwaitingConnection => {
                self.retries += 1;
                if self.retries > self.cfg.n2 {
                    self.fail(DisconnectReason::Timeout, events);
                } else {
                    self.send_connreq(events);
                    self.t1 = Some(now + self.cfg.t1);
                }
            }
            CircuitState::AwaitingRelease => {
                self.retries += 1;
                if self.retries > self.cfg.n2 {
                    self.fail(DisconnectReason::Timeout, events);
                } else {
                    self.send_disc(NR_DISCREQ, events);
                    self.t1 = Some(now + self.cfg.t1);
                }
            }
            CircuitState::Connected => {
                if self.remote_busy {
                    // Hold retransmissions while the peer is choked; T4 is
                    // the recovery timer for that condition.
                    self.t1 = Some(now + self.cfg.t1);
                    return;
                }
                self.retries += 1;
                if self.retries > self.cfg.n2 {
                    self.fail(DisconnectReason::Timeout, events);
                } else {
                    self.retransmit_unacked(events);
                    self.t1 = Some(now + self.cfg.t1);
                }
            }
        }
    }

    fn on_t4(&mut self, now: Duration, events: &mut Vec<CircuitEvent>) {
        if !self.state.is_connected() || !self.remote_busy {
            self.stop_t4();
            return;
        }
        self.t4_retries += 1;
        if self.t4_retries > self.cfg.n2 {
            self.fail(DisconnectReason::Timeout, events);
            return;
        }
        // Poll the busy peer with an information acknowledgement.
        self.send_infoack(false, events);
        self.t4 = Some(now + self.cfg.t4);
    }

    fn restart_t1(&mut self, now: Duration) {
        self.t1 = Some(now + self.cfg.t1);
    }

    fn stop_t1(&mut self) {
        self.t1 = None;
    }

    fn stop_t2(&mut self) {
        self.t2 = None;
    }

    fn start_t4(&mut self, now: Duration) {
        if self.t4.is_none() {
            self.t4 = Some(now + self.cfg.t4);
        }
    }

    fn stop_t4(&mut self) {
        self.t4 = None;
        self.t4_retries = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::netrom::{BpqConnAck, BpqConnReq, NR_HEADER_LEN};

    fn cs(s: &str) -> Callsign {
        Callsign::parse(s).unwrap()
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn cfg() -> CircuitConfig {
        CircuitConfig {
            window: 4,
            n2: 3,
            t1: Duration::from_millis(200),
            t2: Duration::from_millis(20),
            t4: Duration::from_millis(200),
            ttl: 16,
            paclen: 64,
            spy: false,
            compress: false,
        }
    }

    fn outgoing() -> Circuit {
        Circuit::new(
            cfg(),
            cs("GB7AAA"),
            cs("GB7BBB"),
            cs("M0AAA"),
            cs("GB7AAA"),
            1,
            2,
        )
    }

    fn transmits(events: &[CircuitEvent]) -> Vec<NetRomFrame> {
        events
            .iter()
            .filter_map(|e| match e {
                CircuitEvent::Transmit(f) => Some(f.clone()),
                _ => None,
            })
            .collect()
    }

    fn has(events: &[CircuitEvent], wanted: CircuitEvent) -> bool {
        events.iter().any(|e| e == &wanted)
    }

    fn connect_pair() -> (Circuit, Circuit, Duration) {
        let mut a = outgoing();
        let now = ms(1);
        let ev = a.connect(now).unwrap();
        let connreq = transmits(&ev).remove(0);
        assert_eq!(connreq.opcode(), NR_CONNREQ);
        // B learns its peer circuit from the request.
        let mut b = Circuit::from_connreq(cfg(), cs("GB7BBB"), &connreq, 9, 8).unwrap();
        let evb = b.accept(&connreq, now).unwrap();
        assert!(has(&evb, CircuitEvent::Connected));
        let connack = transmits(&evb).remove(0);
        assert_eq!(connack.opcode(), NR_CONNACK);
        let eva = a.receive(&connack, now);
        assert!(has(&eva, CircuitEvent::Connected));
        assert_eq!(a.state(), CircuitState::Connected);
        assert_eq!(b.state(), CircuitState::Connected);
        assert_eq!(a.peer_circuit(), (9, 8));
        assert_eq!(b.peer_circuit(), (1, 2));
        (a, b, now)
    }

    #[test]
    fn connect_exchanges_circuit_ids() {
        let (a, b, _now) = connect_pair();
        assert_eq!(a.my_circuit(), (1, 2));
        assert_eq!(a.peer_circuit(), (9, 8));
        assert_eq!(b.my_circuit(), (9, 8));
        assert_eq!(b.peer_circuit(), (1, 2));
        assert_eq!(a.user(), &cs("M0AAA"));
        assert_eq!(b.user(), &cs("M0AAA"));
        assert_eq!(b.remote_node(), &cs("GB7AAA"));
    }

    #[test]
    fn incoming_bpq_connreq_negotiates_t1_spy_and_answers_extended() {
        let now = ms(1);
        let req = NetRomFrame::connreq_ext(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0AAA"),
            &cs("GB7AAA"),
            42,
            true,
            true,
        );
        let mut b = Circuit::from_connreq(cfg(), cs("GB7BBB"), &req, 9, 8).unwrap();
        assert_eq!(
            b.bpq_params(),
            Some(BpqConnReq {
                t1: 42,
                compress: true,
                spy: true
            })
        );
        assert!(b.spy_requested());

        let ev = b.accept(&req, now).unwrap();
        let ack = transmits(&ev).remove(0);
        assert_eq!(
            ack.payload,
            vec![4, 16],
            "BPQ CONNACK carries the window then our TTL; compression refused"
        );
        assert_eq!(
            ack.connack_bpq_params(),
            Some(BpqConnAck {
                ttl: 16,
                compress: false
            })
        );

        // The peer's CONNREQ T1 (42 s) replaces our 200 ms local default.
        b.send_data(b"hello", now).unwrap();
        let early = transmits(&b.poll(now + Duration::from_secs(41)));
        assert!(
            early.iter().all(|f| f.opcode() != NR_INFO),
            "no retransmission before the peer T1"
        );
        let late = transmits(&b.poll(now + Duration::from_secs(42) + ms(1)));
        assert!(
            late.iter().any(|f| f.opcode() == NR_INFO),
            "INFO is retransmitted at the peer T1"
        );
    }

    #[test]
    fn outgoing_spy_connreq_and_extended_connack() {
        let now = ms(1);
        let mut a = Circuit::new(
            CircuitConfig { spy: true, ..cfg() },
            cs("GB7AAA"),
            cs("GB7BBB"),
            cs("M0AAA"),
            cs("GB7AAA"),
            1,
            2,
        );
        let ev = a.connect(now).unwrap();
        let req = transmits(&ev).remove(0);
        assert_eq!(req.payload.len(), 18, "spy byte appended");
        assert_eq!(
            req.conn_bpq_params(),
            Some(BpqConnReq {
                t1: 0,
                compress: false,
                spy: true
            })
        );
        assert!(a.spy_requested());

        let mut b = Circuit::from_connreq(cfg(), cs("GB7BBB"), &req, 9, 8).unwrap();
        let ack = transmits(&b.accept(&req, now).unwrap()).remove(0);
        assert_eq!(ack.connack_bpq_params().unwrap().ttl, 16);
        let ev = a.receive(&ack, now);
        assert!(has(&ev, CircuitEvent::Connected));
        assert_eq!(a.peer_ttl(), Some(16));
        assert!(!a.peer_compress());

        // A peer that also accepts compression is recorded.
        let mut a2 = Circuit::new(
            cfg(),
            cs("GB7AAA"),
            cs("GB7BBB"),
            cs("M0AAA"),
            cs("GB7AAA"),
            3,
            4,
        );
        let req2 = transmits(&a2.connect(now).unwrap()).remove(0);
        let mut b2 = Circuit::from_connreq(cfg(), cs("GB7BBB"), &req2, 9, 8).unwrap();
        let mut ack2 = transmits(&b2.accept(&req2, now).unwrap()).remove(0);
        ack2.set_connack_bpq(16, true);
        a2.receive(&ack2, now);
        assert!(a2.peer_compress());
    }

    fn compression_cfg() -> CircuitConfig {
        CircuitConfig {
            window: 32,
            paclen: 16,
            compress: true,
            ..cfg()
        }
    }

    fn connect_compressed(a_cfg: CircuitConfig, b_cfg: CircuitConfig) -> (Circuit, Circuit) {
        let now = ms(1);
        let mut a = Circuit::new(
            a_cfg,
            cs("GB7AAA"),
            cs("GB7BBB"),
            cs("M0AAA"),
            cs("GB7AAA"),
            1,
            2,
        );
        let req = transmits(&a.connect(now).unwrap()).remove(0);
        let mut b = Circuit::from_connreq(b_cfg, cs("GB7BBB"), &req, 9, 8).unwrap();
        let ack = transmits(&b.accept(&req, now).unwrap()).remove(0);
        a.receive(&ack, now);
        (a, b)
    }

    fn data_events(events: Vec<CircuitEvent>) -> Vec<Vec<u8>> {
        events
            .into_iter()
            .filter_map(|e| match e {
                CircuitEvent::Data(d) => Some(d),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn compression_is_negotiated_and_round_trips() {
        let now = ms(1);
        let (mut a, mut b) = connect_compressed(compression_cfg(), compression_cfg());
        assert!(a.compression_negotiated());
        assert!(b.compression_negotiated());

        let payload = b"The quick brown fox jumps over the lazy dog. ".repeat(10);
        let frames = transmits(&a.send_data(&payload, now).unwrap());
        assert!(frames.len() > 1, "compressed stream spans several frames");
        assert!(frames.iter().all(|f| f.is_compressed()));
        assert!(
            frames[..frames.len() - 1]
                .iter()
                .all(|f| f.flags() & NR_MORE_FLAG != 0),
            "every fragment but the last says MORE"
        );
        assert_eq!(frames.last().unwrap().flags() & NR_MORE_FLAG, 0);

        let mut received = Vec::new();
        for frame in &frames {
            received.extend(data_events(b.receive(frame, now)));
        }
        assert_eq!(received.concat(), payload);
    }

    #[test]
    fn compression_is_not_used_when_the_peer_declines() {
        let now = ms(1);
        // The originator offers compression, but the accepting circuit is
        // configured without it and answers with a plain CONNACK.
        let (mut a, mut b) = connect_compressed(compression_cfg(), cfg());
        assert!(!a.compression_negotiated());
        assert!(!b.compression_negotiated());

        let payload = b"uncompressed fallback data".to_vec();
        let frames = transmits(&a.send_data(&payload, now).unwrap());
        assert!(frames.iter().all(|f| !f.is_compressed()));
        let mut received = Vec::new();
        for frame in &frames {
            received.extend(data_events(b.receive(frame, now)));
        }
        assert_eq!(received.concat(), payload);
    }

    #[test]
    fn compression_falls_back_when_data_does_not_shrink() {
        let now = ms(1);
        let (mut a, mut b) = connect_compressed(compression_cfg(), compression_cfg());
        let payload = b"tiny".to_vec();
        let frames = transmits(&a.send_data(&payload, now).unwrap());
        assert_eq!(frames.len(), 1);
        assert!(
            !frames[0].is_compressed(),
            "a block that does not shrink is sent as-is"
        );
        let received = data_events(b.receive(&frames[0], now));
        assert_eq!(received.concat(), payload);
    }

    #[test]
    fn corrupt_compressed_info_is_reported() {
        let now = ms(1);
        let (mut a, mut b) = connect_compressed(compression_cfg(), compression_cfg());
        let mut frame =
            transmits(&a.send_data(&b"compress me ".repeat(20), now).unwrap()).remove(0);
        assert!(frame.is_compressed());
        frame.payload = b"definitely not zlib".to_vec();
        frame.flags &= !NR_MORE_FLAG;
        let events = b.receive(&frame, now);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CircuitEvent::ProtocolError(_))),
            "{events:?}"
        );
    }

    #[test]
    fn info_round_trip_with_delayed_ack() {
        let (mut a, mut b, now) = connect_pair();
        let ev = a.send_data(b"hello", now).unwrap();
        let info = transmits(&ev).remove(0);
        assert_eq!(info.opcode(), NR_INFO);
        assert_eq!(info.tx_seq, 0);
        assert_eq!(info.circuit_index, 9);
        let evb = b.receive(&info, now);
        assert!(has(&evb, CircuitEvent::Data(b"hello".to_vec())));

        let ack = b.poll(now + Duration::from_millis(30));
        let ack = transmits(&ack).remove(0);
        assert_eq!(ack.opcode(), NR_INFOACK);
        assert_eq!(ack.rx_seq, 1);
        let eva = a.receive(&ack, now + Duration::from_millis(30));
        assert_eq!(a.outstanding(), 0);
        assert!(transmits(&eva).is_empty());
    }

    #[test]
    fn fragmentation_reassembles() {
        let (mut a, mut b, now) = connect_pair();
        let data: Vec<u8> = (0..150u8).collect();
        let ev = a.send_data(&data, now).unwrap();
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 3, "paclen 64 -> 64+64+22");
        assert_ne!(frames[0].flags & NR_MORE_FLAG, 0);
        assert_ne!(frames[1].flags & NR_MORE_FLAG, 0);
        assert_eq!(frames[2].flags & NR_MORE_FLAG, 0);

        let mut delivered = Vec::new();
        for frame in frames {
            for event in b.receive(&frame, now) {
                if let CircuitEvent::Data(d) = event {
                    delivered.push(d);
                }
            }
        }
        assert_eq!(delivered.len(), 1);
        assert_eq!(delivered[0], data);
    }

    #[test]
    fn window_and_fragmentation_wrap() {
        let (mut a, mut b, now) = connect_pair();
        let data: Vec<u8> = (0..600u32).map(|i| (i % 251) as u8).collect();
        b.cfg.t2 = Duration::from_millis(1);
        let mut pending = transmits(&a.send_data(&data, now).unwrap());
        let mut delivered = Vec::new();
        let mut t = now;
        for _ in 0..10_000 {
            for frame in pending.drain(..) {
                for event in b.receive(&frame, t) {
                    if let CircuitEvent::Data(d) = event {
                        delivered.extend(d);
                    }
                }
            }
            let ack = b.poll(t + Duration::from_millis(1));
            for frame in transmits(&ack) {
                let events = a.receive(&frame, t + Duration::from_millis(1));
                pending.extend(transmits(&events));
            }
            t += Duration::from_millis(2);
            if delivered.len() >= data.len() {
                break;
            }
        }
        assert_eq!(delivered, data);
        assert_eq!(a.state(), CircuitState::Connected);
    }

    #[test]
    fn t1_retransmits_then_times_out() {
        let (mut a, _b, now) = connect_pair();
        let mut c = a.cfg.clone();
        c.t1 = Duration::from_millis(50);
        a.cfg = c;
        let ev = a.send_data(b"lost", now).unwrap();
        let first = transmits(&ev).remove(0);
        let retry = a.poll(now + Duration::from_millis(51));
        assert_eq!(transmits(&retry)[0], first);
        let _ = a.poll(now + Duration::from_millis(101));
        let _ = a.poll(now + Duration::from_millis(151));
        let end = a.poll(now + Duration::from_millis(201));
        assert!(has(
            &end,
            CircuitEvent::Disconnected(DisconnectReason::Timeout)
        ));
    }

    #[test]
    fn disconnect_exchange() {
        let (mut a, mut b, now) = connect_pair();
        let ev = a.disconnect(now).unwrap();
        let disc = transmits(&ev).remove(0);
        assert_eq!(disc.opcode(), NR_DISCREQ);
        let evb = b.receive(&disc, now);
        assert!(has(
            &evb,
            CircuitEvent::Disconnected(DisconnectReason::PeerRequest)
        ));
        let ack = transmits(&evb).remove(0);
        assert_eq!(ack.opcode(), NR_DISCACK);
        let eva = a.receive(&ack, now);
        assert!(has(
            &eva,
            CircuitEvent::Disconnected(DisconnectReason::LocalRequest)
        ));
    }

    #[test]
    fn choke_pauses_and_t4_recovers() {
        let (mut a, mut b, now) = connect_pair();
        // First frame goes out.
        let ev = a.send_data(b"one", now).unwrap();
        let info = transmits(&ev).remove(0);
        let _ = b.receive(&info, now);
        // Peer chokes.
        let mut ack = NetRomFrame::base(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            1,
            2,
            0,
            0,
            NR_INFOACK,
            NR_CHOKE_FLAG,
        );
        ack.rx_seq = 1;
        a.receive(&ack, now);
        let ev = a.send_data(b"two", now).unwrap();
        assert!(transmits(&ev).is_empty(), "choked peer stops transmission");

        // T4 expires: a poll is sent and the peer can unchoke.
        let poll = a.poll(now + Duration::from_millis(201));
        let frames = transmits(&poll);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].opcode(), NR_INFOACK);
    }

    #[test]
    fn out_of_order_info_gets_nak() {
        let (mut a, mut b, now) = connect_pair();
        let ev = a.send_data(b"one", now).unwrap();
        let first = transmits(&ev).remove(0);
        let ev = a.send_data(b"two", now).unwrap();
        let second = transmits(&ev).remove(0);
        // Deliver only the second frame.
        let evb = b.receive(&second, now);
        let nak = transmits(&evb);
        assert_eq!(nak.len(), 1);
        assert_eq!(nak[0].opcode(), NR_INFOACK);
        assert_ne!(nak[0].flags & NR_NAK_FLAG, 0);
        // Then the first restores order and is delivered.
        let evb = b.receive(&first, now);
        assert!(has(&evb, CircuitEvent::Data(b"one".to_vec())));
    }

    #[test]
    fn connack_choke_is_refused() {
        let mut a = outgoing();
        let now = ms(1);
        let _ = a.connect(now).unwrap();
        let mut connack = NetRomFrame::base(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            1,
            2,
            9,
            8,
            NR_CONNACK,
            NR_CHOKE_FLAG,
        );
        connack.payload = vec![4];
        let ev = a.receive(&connack, now);
        assert!(has(
            &ev,
            CircuitEvent::Disconnected(DisconnectReason::Refused)
        ));
    }

    #[test]
    fn connack_for_the_wrong_circuit_is_rejected() {
        let mut a = outgoing();
        let now = ms(1);
        let _ = a.connect(now).unwrap();
        let connack = NetRomFrame::base(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            7, // not our circuit
            2,
            9,
            8,
            NR_CONNACK,
            0,
        );
        let ev = a.receive(&connack, now);
        assert!(
            ev.iter()
                .any(|e| matches!(e, CircuitEvent::ProtocolError(_)))
        );
        assert_eq!(a.state(), CircuitState::AwaitingConnection);
    }

    #[test]
    fn packet_size_and_header_sanity() {
        let (mut a, _b, now) = connect_pair();
        let data = vec![0xAAu8; 500];
        let ev = a.send_data(&data, now).unwrap();
        for frame in transmits(&ev) {
            assert!(frame.len() <= NR_HEADER_LEN + NR_MAX_PACKET_SIZE);
        }
    }

    #[test]
    fn duplicate_infoack_does_not_reset_retries_or_restart_t1() {
        let (mut a, _b, now) = connect_pair();
        a.cfg.t1 = Duration::from_millis(50);
        let ev = a.send_data(b"x", now).unwrap();
        assert_eq!(transmits(&ev).len(), 1);
        let retry_at = now + Duration::from_millis(51);
        let _ = a.poll(retry_at);
        assert_eq!(a.retries, 1);
        let deadline_before = a.t1;
        assert!(deadline_before.is_some());

        let duplicate = NetRomFrame::base(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            a.my_circuit().0,
            a.my_circuit().1,
            0,
            0,
            NR_INFOACK,
            0,
        );
        let ack_at = retry_at + Duration::from_millis(10);
        let ev = a.receive(&duplicate, ack_at);
        assert!(transmits(&ev).is_empty());
        assert_eq!(a.outstanding(), 1);
        assert_eq!(a.retries, 1);
        assert_eq!(a.t1, deadline_before);
    }

    #[test]
    fn reconnect_connreq_resets_queue_busy_and_timers() {
        let (mut a, _b, now) = connect_pair();
        a.cfg.t1 = Duration::from_millis(200);
        let _ = a.send_data(b"pending", now).unwrap();
        let choke = NetRomFrame::base(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            a.my_circuit().0,
            a.my_circuit().1,
            0,
            0,
            NR_INFOACK,
            NR_CHOKE_FLAG,
        );
        let _ = a.receive(&choke, now + Duration::from_millis(1));
        assert!(a.remote_busy);
        assert!(a.t4.is_some());
        a.tx_queue.push_back((b"queued".to_vec(), false, false));
        a.ack_pending = true;
        a.retries = 2;
        a.t2 = Some(now + Duration::from_millis(20));

        let connreq = NetRomFrame::connreq(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            a.my_circuit().0,
            a.my_circuit().1,
            4,
            &cs("M0AAA"),
            &cs("GB7BBB"),
            0,
        );
        let ev = a.receive(&connreq, now + Duration::from_millis(10));
        assert!(transmits(&ev).iter().any(|f| f.opcode() == NR_CONNACK));
        assert!(has(&ev, CircuitEvent::Connected));
        assert_eq!(a.state(), CircuitState::Connected);
        assert_eq!(a.sequences(), (0, 0, 0));
        assert_eq!(a.outstanding(), 0);
        assert_eq!(a.queued(), 0);
        assert!(!a.remote_busy);
        assert!(!a.ack_pending);
        assert_eq!(a.retries, 0);
        assert_eq!(a.t4_retries, 0);
        assert!(a.t1.is_none());
        assert!(a.t2.is_none());
        assert!(a.t4.is_none());
    }

    #[test]
    fn nak_with_no_outstanding_frames_does_not_rearm_t1() {
        for opcode in [NR_INFOACK, NR_INFO] {
            let (mut a, _b, now) = connect_pair();
            a.send_data(b"one", now).unwrap();
            assert_eq!(a.outstanding(), 1);
            let mut nak = NetRomFrame::base(
                cs("GB7BBB"),
                cs("GB7AAA"),
                16,
                a.my_circuit().0,
                a.my_circuit().1,
                0,
                0,
                opcode,
                NR_NAK_FLAG,
            );
            nak.rx_seq = 1;
            let _ = a.receive(&nak, now);
            assert_eq!(a.outstanding(), 0);
            assert!(a.t1.is_none(), "NAK with empty unacked armed T1");
        }
    }

    #[test]
    fn simultaneous_connect_resets_retry_count() {
        let mut a = outgoing();
        let now = ms(1);
        let _ = a.connect(now).unwrap();
        a.retries = 2;
        let connreq = NetRomFrame::connreq(
            cs("GB7BBB"),
            cs("GB7AAA"),
            16,
            9,
            8,
            4,
            &cs("M0BBB"),
            &cs("GB7BBB"),
            0,
        );
        let events = a.receive(&connreq, now);
        assert!(has(&events, CircuitEvent::Connected));
        assert_eq!(a.state(), CircuitState::Connected);
        assert_eq!(a.retries, 0);
        assert!(a.t1.is_none());
    }

    #[test]
    fn reconnect_after_choked_timeout_clears_remote_busy() {
        let (mut a, _b, now) = connect_pair();
        a.remote_busy = true;
        let mut events = Vec::new();
        a.fail(DisconnectReason::Timeout, &mut events);
        assert_eq!(a.state(), CircuitState::Disconnected);
        assert!(!a.remote_busy);
        let _ = a.connect(now).unwrap();
        assert!(!a.remote_busy);
    }

    #[test]
    fn wrong_source_node_cannot_touch_circuit() {
        let (mut a, _b, now) = connect_pair();
        let spoof = NetRomFrame::base(
            cs("GB7XXX"),
            cs("GB7AAA"),
            16,
            a.my_circuit().0,
            a.my_circuit().1,
            0,
            0,
            NR_DISCREQ,
            0,
        );
        let events = a.receive(&spoof, now);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CircuitEvent::ProtocolError(_)))
        );
        assert_eq!(a.state(), CircuitState::Connected);
    }

    #[test]
    fn disconnect_clears_choke_state_and_nonconnected_t4_does_nothing() {
        let (mut a, _b, now) = connect_pair();
        a.cfg.t1 = Duration::from_millis(200);
        a.remote_busy = true;
        a.t4 = Some(now + Duration::from_millis(50));
        let _ = a.disconnect(now).unwrap();
        assert_eq!(a.state(), CircuitState::AwaitingRelease);
        assert!(a.t4.is_none());
        assert!(!a.remote_busy);

        // Even with a stale T4 deadline outside Connected, it must be ignored.
        a.remote_busy = true;
        a.t4 = Some(now + Duration::from_millis(60));
        a.t4_retries = 0;
        let ev = a.poll(now + Duration::from_millis(100));
        assert!(transmits(&ev).is_empty());
        assert!(a.t4.is_none());
        assert_eq!(a.t4_retries, 0);
    }
}
