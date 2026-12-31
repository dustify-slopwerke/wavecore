//! NET/ROM packet format, NODES broadcasts and the routing table.
//!
//! NET/ROM carries its own layer-3 network header inside an AX.25 UI frame
//! with PID 0xCF.  The header is 15 bytes (source and destination *node*
//! addresses in AX.25 wire form, plus a TTL) followed by a 5-byte transport
//! header (circuit index/id, peer circuit index/id, opcode/flags).  This is
//! the format used by the Linux AX.25 stack and by the classic NET/ROM node
//! software; see `net/netrom/netrom.h` in Linux v6.6 for the constants.
//!
//! The circuit state machine lives in [`crate::netrom_circuit`]; the router
//! and NODES broadcast scheduler in [`crate::netrom_node`].
//!
//! Wire layout (offsets into the AX.25 information field):
//!
//! ```text
//!  0..7    source node address (AX.25 encoded; E=0)
//!  7..14   destination node address (AX.25 encoded; E=1)
//! 14       TTL
//! 15       circuit index
//! 16       circuit id
//! 17       peer circuit index
//! 18       peer circuit id
//! 19       opcode (low nibble) | flags (high nibble)
//! 20..     transport payload / information
//! ```
//!
//! NODES broadcasts have AX.25 destination `NODES`, PID 0xCF, and start with
//! 0xFF followed by the advertising node's 6-byte mnemonic and 21-byte route
//! entries: node address, mnemonic, best-neighbour address, quality.

use std::collections::HashMap;
use std::fmt;
use std::time::Duration;

use crate::ax25;
use crate::link::Callsign;

pub const NETROM_PID: u8 = 0xCF;

pub const NODES_SIG: u8 = 0xFF;
pub const NODES_MNEMONIC_LEN: usize = 6;
pub const NODES_ROUTE_LEN: usize = 21;

pub const NR_NETWORK_LEN: usize = 15;
pub const NR_TRANSPORT_LEN: usize = 5;
pub const NR_HEADER_LEN: usize = NR_NETWORK_LEN + NR_TRANSPORT_LEN;
pub const NR_MAX_PACKET_SIZE: usize = 236;
pub const NR_MODULUS: u16 = 256;

pub const NR_CHOKE_FLAG: u8 = 0x80;
pub const NR_NAK_FLAG: u8 = 0x40;
pub const NR_MORE_FLAG: u8 = 0x20;
/// BPQ extension: the information payload is a zlib stream (`L4COMP`).
pub const NR_COMP_FLAG: u8 = 0x10;

pub const NR_PROTOEXT: u8 = 0x00;
pub const NR_PROTO_IP: u8 = 0x0C;

// BPQ extended connect parameters.  BPQ overloads the CONNREQ timeout field
// and adds an optional byte after it; a BPQ node answers with an extra
// CONNACK byte carrying its TTL.  See LinBPQ `L4Code.c`
// (`SETUPNEWCIRCUIT` / `SendConACK`).
/// Bit 14 of the CONNREQ timeout field: the sender supports L4 compression.
pub const NR_BPQ_COMPRESS_FLAG: u16 = 0x4000;
/// Only the low 12 bits of the CONNREQ timeout field are T1 seconds.
pub const NR_BPQ_T1_MASK: u16 = 0x0FFF;
/// Maximum T1 (seconds) a BPQ node honours from a CONNREQ.
pub const NR_BPQ_T1_MAX: u16 = 300;
/// Optional 18th CONNREQ byte requesting a "spy" connect.
pub const NR_BPQ_SPY: u8 = b'Z';
/// Extended CONNACK byte bit 7: L4 compression accepted.
pub const NR_BPQ_CONNACK_COMPRESS: u8 = 0x80;
/// Extended CONNACK byte bits 0..6: the sender's TTL.
pub const NR_BPQ_CONNACK_TTL_MASK: u8 = 0x7F;

pub const NR_CONNREQ: u8 = 0x01;
pub const NR_CONNACK: u8 = 0x02;
pub const NR_DISCREQ: u8 = 0x03;
pub const NR_DISCACK: u8 = 0x04;
pub const NR_INFO: u8 = 0x05;
pub const NR_INFOACK: u8 = 0x06;
pub const NR_RESET: u8 = 0x07;

/// Information and information-ack frames use octets 17/18 as N(S)/N(R);
/// all other opcodes use them as the peer circuit index/id.
pub fn uses_sequence_numbers(opcode: u8) -> bool {
    matches!(opcode & 0x0F, NR_INFO | NR_INFOACK)
}

/// Initial obsolescence count for a learned route.
pub const NR_DEFAULT_OBS: u8 = 6;
/// Default TTL for locally originated packets.
pub const NR_DEFAULT_TTL: u8 = 16;
/// Default quality for a configured direct neighbour.
pub const NR_DEFAULT_NEIGHBOUR_QUALITY: u8 = 192;
/// Quality penalty subtracted from every route through a neighbour for each
/// consecutive link failure (before the third failure drops the routes).
pub const NR_FAILURE_PENALTY: u8 = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetRomError {
    TooShort,
    BadAddress,
    BadSignature,
    TooLong,
    BadMnemonic,
}

impl fmt::Display for NetRomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetRomError::TooShort => write!(f, "NET/ROM packet too short"),
            NetRomError::BadAddress => write!(f, "invalid NET/ROM address"),
            NetRomError::BadSignature => write!(f, "not a NODES broadcast"),
            NetRomError::TooLong => write!(f, "NET/ROM packet too long"),
            NetRomError::BadMnemonic => write!(f, "invalid NODES mnemonic"),
        }
    }
}

impl std::error::Error for NetRomError {}

// ---------------------------------------------------------------------------
// Addresses and frames
// ---------------------------------------------------------------------------

/// Encode a node address in the 7-byte AX.25 wire form used by NET/ROM.
/// `last` sets the address extension bit (the destination node has it set).
pub fn encode_node_address(call: &Callsign, last: bool) -> [u8; 7] {
    let mut out = Vec::with_capacity(7);
    ax25::push_address(&mut out, &call.call, call.ssid, last, false);
    out.try_into().expect("AX.25 address is 7 bytes")
}

pub fn decode_node_address(bytes: &[u8]) -> Result<Callsign, NetRomError> {
    let raw: [u8; 7] = bytes.try_into().map_err(|_| NetRomError::BadAddress)?;
    let addr = ax25::parse_address(&raw).map_err(|_| NetRomError::BadAddress)?;
    Ok(Callsign::from_address(&addr))
}

/// One NET/ROM layer-3 packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetRomFrame {
    pub source: Callsign,
    pub destination: Callsign,
    pub ttl: u8,
    pub circuit_index: u8,
    pub circuit_id: u8,
    pub peer_index: u8,
    pub peer_id: u8,
    pub tx_seq: u8,
    pub rx_seq: u8,
    /// Low nibble: one of [`NR_CONNREQ`] … [`NR_RESET`].
    pub opcode: u8,
    /// High nibble: [`NR_CHOKE_FLAG`], [`NR_NAK_FLAG`], [`NR_MORE_FLAG`].
    pub flags: u8,
    pub payload: Vec<u8>,
}

/// BPQ extended parameters carried by a CONNREQ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpqConnReq {
    /// T1 in seconds (low 12 bits of the timeout field).
    pub t1: u16,
    /// The sender supports L4 compression.
    pub compress: bool,
    /// The sender requested a "spy" connection (18th payload byte `Z`).
    pub spy: bool,
}

/// BPQ extended parameters carried by a CONNACK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpqConnAck {
    /// Sender's TTL.
    pub ttl: u8,
    /// The sender accepted L4 compression.
    pub compress: bool,
}

impl NetRomFrame {
    pub fn parse(bytes: &[u8]) -> Result<Self, NetRomError> {
        if bytes.len() < NR_HEADER_LEN {
            return Err(NetRomError::TooShort);
        }
        if bytes.len() > NR_HEADER_LEN + NR_MAX_PACKET_SIZE {
            return Err(NetRomError::TooLong);
        }
        let source = decode_node_address(&bytes[0..7])?;
        let destination = decode_node_address(&bytes[7..14])?;
        let control = bytes[19];
        let opcode = control & 0x0F;
        // Octets 17 and 18 are dual-purpose.  Information and information-ack
        // frames carry N(S)/N(R); connection-control frames carry the peer's
        // circuit index/id.
        let (peer_index, peer_id, tx_seq, rx_seq) = if uses_sequence_numbers(opcode) {
            (0, 0, bytes[17], bytes[18])
        } else {
            (bytes[17], bytes[18], 0, 0)
        };
        Ok(Self {
            source,
            destination,
            ttl: bytes[14],
            circuit_index: bytes[15],
            circuit_id: bytes[16],
            peer_index,
            peer_id,
            tx_seq,
            rx_seq,
            opcode,
            flags: control & 0xF0,
            payload: bytes[NR_HEADER_LEN..].to_vec(),
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NR_HEADER_LEN + self.payload.len());
        out.extend_from_slice(&encode_node_address(&self.source, false));
        out.extend_from_slice(&encode_node_address(&self.destination, true));
        out.push(self.ttl);
        out.push(self.circuit_index);
        out.push(self.circuit_id);
        if uses_sequence_numbers(self.opcode()) {
            out.push(self.tx_seq);
            out.push(self.rx_seq);
        } else {
            out.push(self.peer_index);
            out.push(self.peer_id);
        }
        out.push(self.flags | (self.opcode & 0x0F));
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn len(&self) -> usize {
        NR_HEADER_LEN + self.payload.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn opcode(&self) -> u8 {
        self.opcode & 0x0F
    }

    pub fn flags(&self) -> u8 {
        self.flags & 0xF0
    }

    /// True when the BPQ L4-compression flag is set on an INFO frame.
    pub fn is_compressed(&self) -> bool {
        self.opcode() == NR_INFO && self.flags() & NR_COMP_FLAG != 0
    }

    /// True when this is an IP-over-NET/ROM packet: protocol extension
    /// (`NR_PROTOEXT`) with both circuit fields set to `NR_PROTO_IP`.
    pub fn is_ip(&self) -> bool {
        self.opcode() == NR_PROTOEXT
            && self.circuit_index == NR_PROTO_IP
            && self.circuit_id == NR_PROTO_IP
    }

    /// Build an IP-over-NET/ROM frame carrying a raw IP packet.
    pub fn ip(source: Callsign, destination: Callsign, ttl: u8, payload: Vec<u8>) -> Self {
        Self {
            payload,
            ..Self::base(
                source,
                destination,
                ttl,
                NR_PROTO_IP,
                NR_PROTO_IP,
                0,
                0,
                NR_PROTOEXT,
                0,
            )
        }
    }

    /// Build a base frame with no transport payload.
    pub fn base(
        source: Callsign,
        destination: Callsign,
        ttl: u8,
        circuit_index: u8,
        circuit_id: u8,
        peer_index: u8,
        peer_id: u8,
        opcode: u8,
        flags: u8,
    ) -> Self {
        Self {
            source,
            destination,
            ttl,
            circuit_index,
            circuit_id,
            peer_index,
            peer_id,
            tx_seq: 0,
            rx_seq: 0,
            opcode,
            flags,
            payload: Vec::new(),
        }
    }

    /// Build a connect request.  `timeout` is the L4 T1 in seconds.
    pub fn connreq(
        source: Callsign,
        destination: Callsign,
        ttl: u8,
        index: u8,
        id: u8,
        window: u8,
        user: &Callsign,
        origin: &Callsign,
        timeout: u16,
    ) -> Self {
        Self::connreq_ext(
            source,
            destination,
            ttl,
            index,
            id,
            window,
            user,
            origin,
            timeout,
            false,
            false,
        )
    }

    /// Build a connect request carrying the BPQ extended connect parameters.
    ///
    /// `timeout` is masked to the 12 bits BPQ assigns to T1.  When
    /// `compress` is set, bit 14 of the timeout field is set as well; when
    /// `spy` is set, an 18th payload byte `Z` follows the timeout.
    #[allow(clippy::too_many_arguments)]
    pub fn connreq_ext(
        source: Callsign,
        destination: Callsign,
        ttl: u8,
        index: u8,
        id: u8,
        window: u8,
        user: &Callsign,
        origin: &Callsign,
        timeout: u16,
        compress: bool,
        spy: bool,
    ) -> Self {
        let mut payload = Vec::with_capacity(if spy { 18 } else { 17 });
        payload.push(window);
        payload.extend_from_slice(&encode_node_address(user, false));
        payload.extend_from_slice(&encode_node_address(origin, false));
        let mut timeout = timeout & NR_BPQ_T1_MASK;
        if compress {
            timeout |= NR_BPQ_COMPRESS_FLAG;
        }
        payload.extend_from_slice(&timeout.to_le_bytes());
        if spy {
            payload.push(NR_BPQ_SPY);
        }
        Self {
            payload,
            ..Self::base(source, destination, ttl, index, id, 0, 0, NR_CONNREQ, 0)
        }
    }

    /// Window advertised in a CONNREQ or CONNACK.
    pub fn conn_window(&self) -> Option<u8> {
        match self.opcode() {
            NR_CONNREQ | NR_CONNACK => self.payload.first().copied(),
            _ => None,
        }
    }

    /// User (L4) address from a CONNREQ.
    pub fn conn_user(&self) -> Option<Callsign> {
        if self.opcode() != NR_CONNREQ || self.payload.len() < 15 {
            return None;
        }
        decode_node_address(&self.payload[1..8]).ok()
    }

    /// Origin node address from a CONNREQ.
    pub fn conn_origin(&self) -> Option<Callsign> {
        if self.opcode() != NR_CONNREQ || self.payload.len() < 15 {
            return None;
        }
        decode_node_address(&self.payload[8..15]).ok()
    }

    /// L4 timeout in seconds from a CONNREQ, as the raw field.
    pub fn conn_timeout(&self) -> Option<u16> {
        if self.opcode() != NR_CONNREQ || self.payload.len() < 17 {
            return None;
        }
        Some(u16::from_le_bytes([self.payload[15], self.payload[16]]))
    }

    /// L4 timeout in seconds using BPQ's interpretation: only the low 12
    /// bits of the field are T1, bit 14 is the compression request.
    pub fn conn_l4_timeout(&self) -> Option<u16> {
        self.conn_timeout().map(|t| t & NR_BPQ_T1_MASK)
    }

    /// BPQ extended connect parameters from a CONNREQ.
    ///
    /// A standard CONNREQ has the same 17-byte payload as an extended one,
    /// so this returns `Some` for any well-formed CONNREQ; `compress` and
    /// `spy` are false unless the BPQ bits/byte are present.
    pub fn conn_bpq_params(&self) -> Option<BpqConnReq> {
        if self.opcode() != NR_CONNREQ || self.payload.len() < 17 {
            return None;
        }
        Some(BpqConnReq {
            t1: self.conn_l4_timeout().unwrap_or(0),
            compress: self.payload[16] & (NR_BPQ_COMPRESS_FLAG >> 8) as u8 != 0,
            spy: self.payload.len() >= 18 && self.payload[17] == NR_BPQ_SPY,
        })
    }

    /// BPQ extended parameters from a CONNACK.  Standard CONNACKs carry only
    /// the window byte and yield `None`.
    pub fn connack_bpq_params(&self) -> Option<BpqConnAck> {
        if self.opcode() != NR_CONNACK || self.payload.len() < 2 {
            return None;
        }
        let ext = self.payload[1];
        Some(BpqConnAck {
            ttl: ext & NR_BPQ_CONNACK_TTL_MASK,
            compress: ext & NR_BPQ_CONNACK_COMPRESS != 0,
        })
    }

    /// Add the BPQ extended CONNACK byte (sender TTL and compression flag)
    /// to an already-built CONNACK frame.
    pub fn set_connack_bpq(&mut self, ttl: u8, compress: bool) {
        let mut ext = ttl & NR_BPQ_CONNACK_TTL_MASK;
        if compress {
            ext |= NR_BPQ_CONNACK_COMPRESS;
        }
        if self.payload.len() >= 2 {
            self.payload[1] = ext;
        } else {
            self.payload.push(ext);
        }
    }
}

// ---------------------------------------------------------------------------
// NODES broadcasts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodesRoute {
    pub node: Callsign,
    pub mnemonic: String,
    pub neighbour: Callsign,
    pub quality: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodesBroadcast {
    pub mnemonic: String,
    pub routes: Vec<NodesRoute>,
}

fn put_mnemonic(out: &mut Vec<u8>, mnemonic: &str) {
    let mut buf = [b' '; NODES_MNEMONIC_LEN];
    for (d, s) in buf.iter_mut().zip(mnemonic.bytes()) {
        *d = s.to_ascii_uppercase();
    }
    out.extend_from_slice(&buf);
}

fn read_mnemonic(bytes: &[u8]) -> String {
    let end = bytes
        .iter()
        .position(|&b| b == b' ' || b == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).to_string()
}

fn mnemonic_ok(m: &[u8]) -> bool {
    m.iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'#' | b'_' | b'&' | b'-' | b'/'))
}

impl NodesBroadcast {
    pub fn parse(bytes: &[u8]) -> Result<Self, NetRomError> {
        if bytes.len() < 1 + NODES_MNEMONIC_LEN {
            return Err(NetRomError::TooShort);
        }
        if bytes[0] != NODES_SIG {
            return Err(NetRomError::BadSignature);
        }
        if !mnemonic_ok(&bytes[1..1 + NODES_MNEMONIC_LEN]) {
            return Err(NetRomError::BadMnemonic);
        }
        let mnemonic = read_mnemonic(&bytes[1..1 + NODES_MNEMONIC_LEN]);
        let rest = &bytes[1 + NODES_MNEMONIC_LEN..];
        if !rest.len().is_multiple_of(NODES_ROUTE_LEN) {
            return Err(NetRomError::TooShort);
        }
        let mut routes = Vec::with_capacity(rest.len() / NODES_ROUTE_LEN);
        for chunk in rest.chunks_exact(NODES_ROUTE_LEN) {
            let node = decode_node_address(&chunk[0..7])?;
            let mnemonic = read_mnemonic(&chunk[7..13]);
            let neighbour = decode_node_address(&chunk[13..20])?;
            routes.push(NodesRoute {
                node,
                mnemonic,
                neighbour,
                quality: chunk[20],
            });
        }
        Ok(Self { mnemonic, routes })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(1 + NODES_MNEMONIC_LEN + self.routes.len() * NODES_ROUTE_LEN);
        out.push(NODES_SIG);
        put_mnemonic(&mut out, &self.mnemonic);
        for route in &self.routes {
            out.extend_from_slice(&encode_node_address(&route.node, false));
            put_mnemonic(&mut out, &route.mnemonic);
            out.extend_from_slice(&encode_node_address(&route.neighbour, false));
            out.push(route.quality);
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Routing table
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Neighbour {
    pub call: Callsign,
    pub quality: u8,
    pub failures: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    pub neighbour: Callsign,
    /// Effective quality: advertised quality minus any link-failure penalty.
    pub quality: u8,
    /// Quality advertised by NODES before local link-failure penalties.
    pub base_quality: u8,
    pub obsolescence: u8,
    /// Reset when this route appears in the neighbour's latest broadcast.
    pub seen: bool,
    /// Configured route: never aged out by NODES broadcasts.
    pub locked: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeRecord {
    pub node: Callsign,
    pub mnemonic: String,
    /// Best three routes, sorted by descending quality.
    pub routes: Vec<Route>,
    pub last_heard: Duration,
}

impl NodeRecord {
    pub fn best(&self) -> Option<&Route> {
        self.routes.first()
    }
}

#[derive(Clone, Debug, Default)]
pub struct RouteTable {
    nodes: HashMap<String, NodeRecord>,
    neighbours: HashMap<String, Neighbour>,
}

impl RouteTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_neighbour(&mut self, call: Callsign, quality: u8) {
        self.neighbours.insert(
            call.display(),
            Neighbour {
                call,
                quality,
                failures: 0,
            },
        );
    }

    pub fn neighbour(&self, call: &Callsign) -> Option<&Neighbour> {
        self.neighbours.get(&call.display())
    }

    pub fn neighbours(&self) -> impl Iterator<Item = &Neighbour> {
        self.neighbours.values()
    }

    pub fn nodes(&self) -> impl Iterator<Item = &NodeRecord> {
        self.nodes.values()
    }

    pub fn node(&self, call: &Callsign) -> Option<&NodeRecord> {
        self.nodes.get(&call.display())
    }

    pub fn route_count(&self) -> usize {
        self.nodes.values().map(|n| n.routes.len()).sum()
    }

    /// Record a link failure to a neighbour.  Each of the first two
    /// consecutive failures lowers every route through that neighbour by
    /// [`NR_FAILURE_PENALTY`] (so a standby route can take over); the third
    /// failure drops all routes through it.
    pub fn note_failure(&mut self, call: &Callsign) {
        let Some(n) = self.neighbours.get_mut(&call.display()) else {
            return;
        };
        n.failures = n.failures.saturating_add(1);
        let failures = n.failures;
        if failures >= 3 {
            self.nodes.retain(|_, node| {
                node.routes.retain(|r| r.neighbour != *call);
                !node.routes.is_empty()
            });
            return;
        }
        let penalty = u16::from(failures)
            .saturating_mul(u16::from(NR_FAILURE_PENALTY))
            .min(255) as u8;
        for node in self.nodes.values_mut() {
            let mut touched = false;
            for route in &mut node.routes {
                if route.neighbour == *call {
                    route.quality = route.base_quality.saturating_sub(penalty);
                    touched = true;
                }
            }
            if touched {
                node.routes.sort_by(|a, b| b.quality.cmp(&a.quality));
            }
        }
    }

    /// Record a successful exchange with a neighbour, clearing its failure
    /// count and restoring the advertised quality of its routes.
    pub fn note_success(&mut self, call: &Callsign) {
        let Some(n) = self.neighbours.get_mut(&call.display()) else {
            return;
        };
        if n.failures == 0 {
            return;
        }
        n.failures = 0;
        self.restore_routes_via(call);
    }

    fn restore_routes_via(&mut self, call: &Callsign) {
        for node in self.nodes.values_mut() {
            let mut touched = false;
            for route in &mut node.routes {
                if route.neighbour == *call && route.quality != route.base_quality {
                    route.quality = route.base_quality;
                    touched = true;
                }
            }
            if touched {
                node.routes.sort_by(|a, b| b.quality.cmp(&a.quality));
            }
        }
    }

    /// Incorporate a NODES broadcast heard from `from` at `now`.
    ///
    /// Routes previously learned through `from` that are absent from this
    /// broadcast lose one obsolescence count and are removed at zero.  New or
    /// refreshed routes reset to [`NR_DEFAULT_OBS`].
    pub fn learn_broadcast(&mut self, from: &Callsign, broadcast: &NodesBroadcast, now: Duration) {
        let neighbour_quality = self
            .neighbours
            .get(&from.display())
            .map(|n| n.quality)
            .unwrap_or(NR_DEFAULT_NEIGHBOUR_QUALITY);
        // A fresh broadcast proves the link is working again.
        if let Some(n) = self.neighbours.get_mut(&from.display()) {
            if n.failures > 0 {
                n.failures = 0;
                self.restore_routes_via(from);
            }
        }

        // Age everything learned through this neighbour first.
        for node in self.nodes.values_mut() {
            for route in &mut node.routes {
                if route.neighbour == *from {
                    route.seen = false;
                }
            }
        }

        // The advertising node is a neighbour we can reach directly.  Add
        // this after aging so its fresh route is not decremented below the
        // default obsolescence count in this same broadcast.
        self.upsert(
            from.clone(),
            broadcast.mnemonic.clone(),
            from.clone(),
            neighbour_quality,
            now,
            true,
            false,
        );

        for entry in &broadcast.routes {
            if entry.node == *from {
                continue; // that is the direct route added above
            }
            let quality = ((neighbour_quality as u16 * entry.quality as u16) + 128) / 256;
            if quality == 0 {
                continue;
            }
            self.upsert(
                entry.node.clone(),
                entry.mnemonic.clone(),
                from.clone(),
                quality.min(255) as u8,
                now,
                true,
                false,
            );
            if let Some(node) = self.nodes.get_mut(&entry.node.display()) {
                if let Some(route) = node.routes.iter_mut().find(|r| r.neighbour == *from) {
                    route.obsolescence = NR_DEFAULT_OBS;
                }
            }
        }

        // Decrement unseen routes via this neighbour.
        let mut empty = Vec::new();
        for (key, node) in self.nodes.iter_mut() {
            for route in &mut node.routes {
                if route.neighbour == *from && !route.seen {
                    if !route.locked {
                        route.obsolescence = route.obsolescence.saturating_sub(1);
                    }
                }
            }
            node.routes.retain(|r| r.locked || r.obsolescence > 0);
            if node.routes.is_empty() {
                empty.push(key.clone());
            }
        }
        for key in empty {
            self.nodes.remove(&key);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert(
        &mut self,
        node: Callsign,
        mnemonic: String,
        neighbour: Callsign,
        quality: u8,
        now: Duration,
        seen: bool,
        locked: bool,
    ) {
        let record = self
            .nodes
            .entry(node.display())
            .or_insert_with(|| NodeRecord {
                node: node.clone(),
                mnemonic: mnemonic.clone(),
                routes: Vec::new(),
                last_heard: now,
            });
        if !mnemonic.is_empty() {
            record.mnemonic = mnemonic;
        }
        record.last_heard = now;

        if let Some(route) = record.routes.iter_mut().find(|r| r.neighbour == neighbour) {
            route.quality = quality;
            route.base_quality = quality;
            route.obsolescence = NR_DEFAULT_OBS;
            route.seen = seen;
            route.locked |= locked;
        } else {
            record.routes.push(Route {
                neighbour,
                quality,
                base_quality: quality,
                obsolescence: NR_DEFAULT_OBS,
                seen,
                locked,
            });
        }
        record.routes.sort_by(|a, b| b.quality.cmp(&a.quality));
        record.routes.truncate(3);
    }

    /// Add a configured route.  Static routes are not aged out by NODES
    /// broadcasts and survive a neighbour silence.
    pub fn add_static_route(
        &mut self,
        node: Callsign,
        mnemonic: &str,
        neighbour: Callsign,
        quality: u8,
        now: Duration,
    ) {
        if self.neighbours.get(&neighbour.display()).is_none() {
            self.set_neighbour(neighbour.clone(), quality);
        }
        self.upsert(
            node,
            mnemonic.to_string(),
            neighbour,
            quality,
            now,
            true,
            true,
        );
    }

    /// Best route to `node`, if one is known.
    pub fn best_route(&self, node: &Callsign) -> Option<&Route> {
        self.nodes.get(&node.display()).and_then(|n| n.best())
    }

    pub fn best_neighbour(&self, node: &Callsign) -> Option<Callsign> {
        self.best_route(node).map(|r| r.neighbour.clone())
    }

    /// Build the route list to include in a NODES broadcast.  Routes through
    /// `exclude` are omitted (normally the neighbour being sent to, to avoid
    /// advertising a route straight back to it).
    pub fn broadcast_routes(&self, exclude: Option<&Callsign>) -> Vec<NodesRoute> {
        let mut out = Vec::new();
        for record in self.nodes.values() {
            let Some(route) = record.best() else { continue };
            if exclude.is_some_and(|e| route.neighbour == *e) {
                continue;
            }
            out.push(NodesRoute {
                node: record.node.clone(),
                mnemonic: record.mnemonic.clone(),
                neighbour: route.neighbour.clone(),
                quality: route.quality,
            });
        }
        out.sort_by(|a, b| a.node.display().cmp(&b.node.display()));
        out
    }

    /// Forward a packet for a remote node.  Returns the next hop and a copy
    /// with the TTL decremented.  Packets whose TTL is about to expire are
    /// dropped.
    pub fn forward(&self, frame: &NetRomFrame) -> Option<(Callsign, NetRomFrame)> {
        if frame.ttl <= 1 {
            return None;
        }
        let next = self.best_neighbour(&frame.destination)?;
        let mut forwarded = frame.clone();
        forwarded.ttl -= 1;
        Some((next, forwarded))
    }
}

/// Wrap a NET/ROM packet in an AX.25 UI frame addressed to `next_hop`.
/// `NODES` broadcasts use the same helper with `next_hop` = `NODES`.
pub fn wrap_ax25(
    source: &Callsign,
    next_hop: &Callsign,
    packet: &NetRomFrame,
    digipeaters: &[(&str, u8, bool)],
) -> Vec<u8> {
    ax25::build_frame(
        (&source.call, source.ssid),
        (&next_hop.call, next_hop.ssid),
        digipeaters,
        &[0x03],
        Some(NETROM_PID),
        &packet.encode(),
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cs(s: &str) -> Callsign {
        Callsign::parse(s).unwrap()
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn frame_round_trip_matches_linux_layout() {
        let frame = NetRomFrame {
            source: cs("GB7AAA"),
            destination: cs("GB7BBB-1"),
            ttl: 16,
            circuit_index: 0x12,
            circuit_id: 0x34,
            peer_index: 0,
            peer_id: 0,
            tx_seq: 3,
            rx_seq: 4,
            opcode: NR_INFO,
            flags: NR_MORE_FLAG,
            payload: b"hello".to_vec(),
        };
        let wire = frame.encode();
        assert_eq!(wire.len(), NR_HEADER_LEN + 5);
        // Source address: six shifted characters + SSID octet with spares.
        assert_eq!(wire[6], 0x60);
        // Destination has the E bit set.
        assert_eq!(wire[13], 0x60 | (1 << 1) | 1); // SSID 1 plus E bit
        assert_eq!(wire[14], 16);
        assert_eq!(&wire[15..20], &[0x12, 0x34, 3, 4, 0x20 | NR_INFO]);
        assert_eq!(&wire[20..], b"hello");
        assert_eq!(NetRomFrame::parse(&wire).unwrap(), frame);
    }

    #[test]
    fn connreq_payload_layout() {
        let frame = NetRomFrame::connreq(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0ABC"),
            &cs("GB7AAA"),
            120,
        );
        let wire = frame.encode();
        assert_eq!(wire.len(), NR_HEADER_LEN + 17);
        assert_eq!(wire[19] & 0x0F, NR_CONNREQ);
        assert_eq!(wire[20], 4, "window");
        assert_eq!(&wire[21..28], &encode_node_address(&cs("M0ABC"), false));
        assert_eq!(&wire[28..35], &encode_node_address(&cs("GB7AAA"), false));
        assert_eq!(&wire[35..37], &120u16.to_le_bytes());

        let parsed = NetRomFrame::parse(&wire).unwrap();
        assert_eq!(parsed.conn_window(), Some(4));
        assert_eq!(parsed.conn_user(), Some(cs("M0ABC")));
        assert_eq!(parsed.conn_origin(), Some(cs("GB7AAA")));
        assert_eq!(parsed.conn_timeout(), Some(120));
    }

    #[test]
    fn compressed_info_flag_is_recognised() {
        let frame = NetRomFrame::base(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            0,
            0,
            NR_INFO,
            NR_COMP_FLAG | NR_MORE_FLAG,
        );
        let parsed = NetRomFrame::parse(&frame.encode()).unwrap();
        assert!(parsed.is_compressed());
        assert_eq!(parsed.flags() & NR_MORE_FLAG, NR_MORE_FLAG);
        let plain = NetRomFrame::base(cs("GB7AAA"), cs("GB7BBB"), 16, 1, 2, 0, 0, NR_INFO, 0);
        assert!(!plain.is_compressed());
    }

    #[test]
    fn bpq_extended_connreq_round_trip() {
        let frame = NetRomFrame::connreq_ext(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0ABC"),
            &cs("GB7AAA"),
            42,
            true,
            true,
        );
        let wire = frame.encode();
        assert_eq!(wire.len(), NR_HEADER_LEN + 18);
        // Bit 14 of the timeout field requests compression.
        assert_eq!(
            &wire[NR_HEADER_LEN + 15..NR_HEADER_LEN + 17],
            &(NR_BPQ_COMPRESS_FLAG | 42).to_le_bytes()
        );
        assert_eq!(wire[NR_HEADER_LEN + 17], NR_BPQ_SPY);

        let parsed = NetRomFrame::parse(&wire).unwrap();
        assert_eq!(parsed.conn_timeout(), Some(NR_BPQ_COMPRESS_FLAG | 42));
        assert_eq!(parsed.conn_l4_timeout(), Some(42));
        assert_eq!(
            parsed.conn_bpq_params(),
            Some(BpqConnReq {
                t1: 42,
                compress: true,
                spy: true
            })
        );
        assert_eq!(parsed.conn_user(), Some(cs("M0ABC")));
    }

    #[test]
    fn standard_connreq_has_no_bpq_flags() {
        let frame = NetRomFrame::connreq(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0ABC"),
            &cs("GB7AAA"),
            120,
        );
        let parsed = NetRomFrame::parse(&frame.encode()).unwrap();
        assert_eq!(parsed.conn_timeout(), Some(120));
        assert_eq!(
            parsed.conn_bpq_params(),
            Some(BpqConnReq {
                t1: 120,
                compress: false,
                spy: false
            })
        );
    }

    #[test]
    fn bpq_connreq_masks_timeout_to_twelve_bits() {
        let frame = NetRomFrame::connreq_ext(
            cs("GB7AAA"),
            cs("GB7BBB"),
            16,
            1,
            2,
            4,
            &cs("M0ABC"),
            &cs("GB7AAA"),
            5000,
            false,
            false,
        );
        assert_eq!(frame.conn_l4_timeout(), Some(5000 & NR_BPQ_T1_MASK));
        assert!(!frame.conn_bpq_params().unwrap().compress);
    }

    #[test]
    fn bpq_extended_connack_round_trip() {
        let mut ack = NetRomFrame::base(cs("GB7BBB"), cs("GB7AAA"), 16, 9, 8, 1, 2, NR_CONNACK, 0);
        ack.payload = vec![4];
        assert_eq!(ack.connack_bpq_params(), None, "standard CONNACK");

        ack.set_connack_bpq(16, true);
        assert_eq!(ack.payload, vec![4, NR_BPQ_CONNACK_COMPRESS | 16]);
        assert_eq!(
            ack.connack_bpq_params(),
            Some(BpqConnAck {
                ttl: 16,
                compress: true
            })
        );
        assert_eq!(ack.conn_window(), Some(4));
    }

    #[test]
    fn nodes_broadcast_round_trip() {
        let bc = NodesBroadcast {
            mnemonic: "ABC".to_string(),
            routes: vec![
                NodesRoute {
                    node: cs("GB7AAA"),
                    mnemonic: "AAA".to_string(),
                    neighbour: cs("GB7ZZZ"),
                    quality: 200,
                },
                NodesRoute {
                    node: cs("GB7CCC-2"),
                    mnemonic: String::new(),
                    neighbour: cs("GB7AAA"),
                    quality: 10,
                },
            ],
        };
        let wire = bc.encode();
        assert_eq!(wire[0], NODES_SIG);
        assert_eq!(wire.len(), 1 + 6 + 2 * NODES_ROUTE_LEN);
        assert_eq!(NodesBroadcast::parse(&wire).unwrap(), bc);
        // The mnemonic field is space padded.
        assert_eq!(&wire[1..7], b"ABC   ");
    }

    #[test]
    fn nodes_broadcast_rejects_bad_input() {
        assert_eq!(
            NodesBroadcast::parse(&[0x00, b'A', b'B', b'C', b' ', b' ', b' ']),
            Err(NetRomError::BadSignature)
        );
        assert!(NodesBroadcast::parse(&[NODES_SIG, b'A']).is_err());
        let mut wire = vec![NODES_SIG];
        wire.extend_from_slice(b"ABC   ");
        wire.extend_from_slice(&[0u8; NODES_ROUTE_LEN - 1]);
        assert!(NodesBroadcast::parse(&wire).is_err(), "partial route entry");
    }

    #[test]
    fn routes_are_learned_with_quality_scaling() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("GB7AAA"), 200);
        let bc = NodesBroadcast {
            mnemonic: "AAA".to_string(),
            routes: vec![NodesRoute {
                node: cs("GB7CCC"),
                mnemonic: "CCC".to_string(),
                neighbour: cs("GB7ZZZ"),
                quality: 128,
            }],
        };
        table.learn_broadcast(&cs("GB7AAA"), &bc, ms(1));
        let route = table.best_route(&cs("GB7CCC")).unwrap();
        assert_eq!(route.neighbour, cs("GB7AAA"));
        assert_eq!(route.quality, 100); // (200 * 128 + 128) / 256
        assert_eq!(table.best_route(&cs("GB7AAA")).unwrap().quality, 200);
        assert_eq!(table.node(&cs("GB7AAA")).unwrap().mnemonic, "AAA");
    }

    #[test]
    fn better_quality_replaces_worse_and_three_routes_are_kept() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        table.set_neighbour(cs("N2"), 200);
        table.set_neighbour(cs("N3"), 200);
        table.set_neighbour(cs("N4"), 200);
        for (i, neighbour) in ["N1", "N2", "N3", "N4"].iter().enumerate() {
            let bc = NodesBroadcast {
                mnemonic: "X".to_string(),
                routes: vec![NodesRoute {
                    node: cs("TARGET"),
                    mnemonic: "TGT".to_string(),
                    neighbour: cs(neighbour),
                    quality: 50 + 50 * i as u8,
                }],
            };
            table.learn_broadcast(&cs(neighbour), &bc, ms(i as u64));
        }
        let record = table.node(&cs("TARGET")).unwrap();
        assert_eq!(record.routes.len(), 3, "only the best three routes kept");
        assert_eq!(record.best().unwrap().neighbour, cs("N4"));
        assert_eq!(record.routes[0].quality, ((200u16 * 200 + 128) / 256) as u8);
        assert!(record.routes[0].quality >= record.routes[1].quality);
        assert!(record.routes[1].quality >= record.routes[2].quality);
    }

    #[test]
    fn obsolete_routes_are_removed() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        let heard = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![NodesRoute {
                node: cs("TARGET"),
                mnemonic: "TGT".to_string(),
                neighbour: cs("N1"),
                quality: 100,
            }],
        };
        table.learn_broadcast(&cs("N1"), &heard, ms(1));
        assert!(table.best_route(&cs("TARGET")).is_some());

        let empty = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![],
        };
        for i in 0..NR_DEFAULT_OBS {
            table.learn_broadcast(&cs("N1"), &empty, ms(10 + i as u64));
        }
        assert!(table.best_route(&cs("TARGET")).is_none());
    }

    #[test]
    fn static_routes_survive_silence() {
        let mut table = RouteTable::new();
        table.add_static_route(cs("DEST"), "DST", cs("N1"), 200, ms(1));
        assert_eq!(table.best_neighbour(&cs("DEST")), Some(cs("N1")));
        // N1 now broadcasts an empty list many times; the locked route stays.
        table.set_neighbour(cs("N1"), 200);
        let empty = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![],
        };
        for i in 0..20 {
            table.learn_broadcast(&cs("N1"), &empty, ms(10 + i));
        }
        assert_eq!(table.best_neighbour(&cs("DEST")), Some(cs("N1")));
        assert!(table.node(&cs("DEST")).unwrap().routes[0].locked);
    }

    #[test]
    fn adding_a_static_route_locks_an_existing_learned_route() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        let heard = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![NodesRoute {
                node: cs("DEST"),
                mnemonic: "DST".to_string(),
                neighbour: cs("N1"),
                quality: 100,
            }],
        };
        table.learn_broadcast(&cs("N1"), &heard, ms(1));
        assert!(!table.node(&cs("DEST")).unwrap().routes[0].locked);

        table.add_static_route(cs("DEST"), "DST", cs("N1"), 220, ms(2));
        let route = &table.node(&cs("DEST")).unwrap().routes[0];
        assert!(route.locked);
        assert_eq!(route.quality, 220);

        let empty = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![],
        };
        for i in 0..20 {
            table.learn_broadcast(&cs("N1"), &empty, ms(10 + i));
        }
        assert_eq!(table.best_neighbour(&cs("DEST")), Some(cs("N1")));
    }

    #[test]
    fn forwarding_decrements_ttl_and_drops_at_one() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        let bc = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![NodesRoute {
                node: cs("DEST"),
                mnemonic: "DST".to_string(),
                neighbour: cs("N1"),
                quality: 200,
            }],
        };
        table.learn_broadcast(&cs("N1"), &bc, ms(1));

        let frame = NetRomFrame::base(cs("SRC"), cs("DEST"), 4, 0, 0, 0, 0, NR_INFO, 0);
        let (next, forwarded) = table.forward(&frame).unwrap();
        assert_eq!(next, cs("N1"));
        assert_eq!(forwarded.ttl, 3);
        assert_eq!(forwarded.destination, cs("DEST"));

        let mut expiring = frame.clone();
        expiring.ttl = 1;
        assert!(table.forward(&expiring).is_none());
    }

    #[test]
    fn repeated_link_failures_remove_routes() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        let bc = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![NodesRoute {
                node: cs("DEST"),
                mnemonic: "DST".to_string(),
                neighbour: cs("N1"),
                quality: 200,
            }],
        };
        table.learn_broadcast(&cs("N1"), &bc, ms(1));
        table.note_failure(&cs("N1"));
        table.note_failure(&cs("N1"));
        assert!(table.best_route(&cs("DEST")).is_some());
        table.note_failure(&cs("N1"));
        assert!(table.best_route(&cs("DEST")).is_none());
    }

    #[test]
    fn failure_penalty_prefers_alternate_route_and_recovers() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        table.set_neighbour(cs("N2"), 200);
        let bc_n1 = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![NodesRoute {
                node: cs("DEST"),
                mnemonic: "DST".to_string(),
                neighbour: cs("N1"),
                quality: 200,
            }],
        };
        let bc_n2 = NodesBroadcast {
            mnemonic: "N2".to_string(),
            routes: vec![NodesRoute {
                node: cs("DEST"),
                mnemonic: "DST".to_string(),
                neighbour: cs("N2"),
                quality: 180,
            }],
        };
        table.learn_broadcast(&cs("N1"), &bc_n1, ms(1));
        table.learn_broadcast(&cs("N2"), &bc_n2, ms(2));
        assert_eq!(table.best_neighbour(&cs("DEST")).unwrap(), cs("N1"));
        assert_eq!(table.best_route(&cs("DEST")).unwrap().quality, 156);

        table.note_failure(&cs("N1"));
        // One failure drops N1 from 156 to 92, below N2's 141.
        let best = table.best_route(&cs("DEST")).unwrap();
        assert_eq!(best.neighbour, cs("N2"));
        let via_n1 = table
            .node(&cs("DEST"))
            .unwrap()
            .routes
            .iter()
            .find(|r| r.neighbour == cs("N1"))
            .unwrap();
        assert_eq!(via_n1.quality, 92);
        assert_eq!(via_n1.base_quality, 156);
        assert_eq!(table.neighbour(&cs("N1")).unwrap().failures, 1);

        table.note_success(&cs("N1"));
        let best = table.best_route(&cs("DEST")).unwrap();
        assert_eq!(best.neighbour, cs("N1"));
        assert_eq!(best.quality, 156);
        assert_eq!(table.neighbour(&cs("N1")).unwrap().failures, 0);
    }

    #[test]
    fn broadcast_clears_failures_and_restores_quality() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        let bc = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![NodesRoute {
                node: cs("DEST"),
                mnemonic: "DST".to_string(),
                neighbour: cs("N1"),
                quality: 200,
            }],
        };
        table.learn_broadcast(&cs("N1"), &bc, ms(1));
        table.note_failure(&cs("N1"));
        table.note_failure(&cs("N1"));
        assert_eq!(table.best_route(&cs("DEST")).unwrap().quality, 28);
        assert_eq!(table.neighbour(&cs("N1")).unwrap().failures, 2);

        table.learn_broadcast(&cs("N1"), &bc, ms(10));
        assert_eq!(table.neighbour(&cs("N1")).unwrap().failures, 0);
        assert_eq!(table.best_route(&cs("DEST")).unwrap().quality, 156);
    }

    #[test]
    fn ax25_wrapping_sets_netrom_pid() {
        let packet = NetRomFrame::base(cs("GB7AAA"), cs("GB7BBB"), 16, 0, 0, 0, 0, NR_INFO, 0);
        let raw = wrap_ax25(&cs("GB7AAA"), &cs("NODES"), &packet, &[]);
        let frame = ax25::Ax25Frame::parse(&raw).unwrap();
        assert_eq!(frame.dest.call, "NODES");
        assert_eq!(frame.pid, Some(NETROM_PID));
        assert!(frame.is_ui());
        assert_eq!(frame.info, packet.encode());
    }

    #[test]
    fn direct_route_is_not_aged_by_its_own_broadcast() {
        let mut table = RouteTable::new();
        table.set_neighbour(cs("N1"), 200);
        let empty = NodesBroadcast {
            mnemonic: "N1".to_string(),
            routes: vec![],
        };
        table.learn_broadcast(&cs("N1"), &empty, ms(1));
        let record = table.node(&cs("N1")).expect("direct route learned");
        let direct = record
            .routes
            .iter()
            .find(|r| r.neighbour == cs("N1"))
            .expect("direct route present");
        assert_eq!(direct.obsolescence, NR_DEFAULT_OBS);
        assert_eq!(table.best_neighbour(&cs("N1")), Some(cs("N1")));
    }
}
