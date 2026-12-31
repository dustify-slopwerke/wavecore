//! AX.25 v2.2 connected-mode data link state machine.
//!
//! This is the layer that turns a stream of AX.25 frames into a reliable,
//! sequenced connection: SABM/SABME connect, UA acknowledgement, I frames
//! with modulo-8 or modulo-128 sequence numbers, RR/RNR/REJ supervisory
//! frames, DM/FRMR error signalling, the T1/T2/T3 timers and N2 retries.
//!
//! Like [`crate::csma`], the link does no I/O and reads no clock.  The caller
//! passes a monotonic `now: Duration` to every entry point and receives
//! [`LinkEvent::Transmit`] events containing complete AX.25 frames (without
//! FCS) to hand to the modulator.  That keeps the state machine deterministic
//! and lets the same code drive a real radio, a loopback test or a simulated
//! pair of stations.
//!
//! The implementation follows the AX.25 v2.2 SDL where it matters for
//! interoperability, with two pragmatic deviations:
//!
//! * v2.2 parameter negotiation (XID) is opt-in (`LinkConfig::negotiate_xid`).
//!   When enabled, an XID command with window/N1/N2/T1/modulo/SREJ parameters
//!   is sent after the link is established and the peer's response is applied;
//!   an incoming XID command is always answered with the negotiated values.
//!   A connection starts with SABME and falls back to the v2.0 SABM/modulo-8
//!   exchange if the peer answers with FRMR or DM, or ignores several SABME
//!   attempts.
//! * FRMR is parsed and handled on receipt (fall back to v2.0 and reset), and
//!   can optionally be generated for malformed frames.  v2.2 implementations
//!   normally reset instead of generating FRMR.
//!
//! Selective reject is also opt-in (`LinkConfig::multi_srej`).  With it
//! enabled, out-of-order I frames produce an SREJ whose information field
//! lists the additional missing sequence numbers (AX.25 multi-SREJ), and an
//! incoming multi-SREJ retransmits every listed frame.  Without it the link
//! keeps the traditional one-REJ-per-burst behaviour.

use std::collections::VecDeque;
use std::fmt;
use std::time::Duration;

use crate::ax25::{self, Address};

/// AX.25 PID for "no layer 3" (ordinary textual data).
pub const PID_NO_LAYER_3: u8 = 0xF0;

/// Maximum information field accepted from the wire by this implementation.
pub const MAX_INFO: usize = 2048;

// ---------------------------------------------------------------------------
// Callsigns
// ---------------------------------------------------------------------------

/// A callsign plus SSID, normalised to upper case.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Callsign {
    pub call: String,
    pub ssid: u8,
}

impl Callsign {
    pub fn new(call: &str, ssid: u8) -> Result<Self, LinkError> {
        if call.is_empty() || call.len() > 6 {
            return Err(LinkError::BadCallsign(call.to_string()));
        }
        if !call.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(LinkError::BadCallsign(call.to_string()));
        }
        if ssid > 15 {
            return Err(LinkError::BadSsid(ssid));
        }
        Ok(Self {
            call: call.to_ascii_uppercase(),
            ssid,
        })
    }

    /// Parse `N0CALL` or `N0CALL-7`.
    pub fn parse(text: &str) -> Result<Self, LinkError> {
        match text.split_once('-') {
            Some((call, ssid)) => {
                let ssid = ssid
                    .parse::<u8>()
                    .map_err(|_| LinkError::BadCallsign(text.to_string()))?;
                Self::new(call, ssid)
            }
            None => Self::new(text, 0),
        }
    }

    pub fn from_address(a: &Address) -> Self {
        Self {
            call: a.call.to_ascii_uppercase(),
            ssid: a.ssid,
        }
    }

    pub fn display(&self) -> String {
        if self.ssid == 0 {
            self.call.clone()
        } else {
            format!("{}-{}", self.call, self.ssid)
        }
    }

    fn matches(&self, a: &Address) -> bool {
        a.call.eq_ignore_ascii_case(&self.call) && a.ssid == self.ssid
    }
}

impl fmt::Display for Callsign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display())
    }
}

// ---------------------------------------------------------------------------
// Wire frames
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    I,
    Rr,
    Rnr,
    Rej,
    Srej,
    Sabm,
    Sabme,
    Disc,
    Dm,
    Ua,
    Frmr,
    Ui,
    Xid,
    Test,
    Unknown(u8),
}

impl FrameType {
    pub fn is_supervisory(self) -> bool {
        matches!(
            self,
            FrameType::Rr | FrameType::Rnr | FrameType::Rej | FrameType::Srej
        )
    }
}

/// A parsed AX.25 frame with its control field interpreted for a known
/// sequence modulus.  Address parsing does not depend on the modulus, but the
/// control field does: modulo-128 I and S frames are two bytes long.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedFrame {
    pub dest: Address,
    pub src: Address,
    pub digipeaters: Vec<Address>,
    pub ftype: FrameType,
    pub ns: Option<u8>,
    pub nr: Option<u8>,
    pub pf: bool,
    pub pid: Option<u8>,
    pub info: Vec<u8>,
    /// `Some(true)` for a command, `Some(false)` for a response, `None` when
    /// the address C bits do not indicate one unambiguously.
    pub command: Option<bool>,
}

impl ParsedFrame {
    /// Parse an AX.25 frame (without FCS) using `modulo` (8 or 128) for the
    /// control field.
    pub fn parse(bytes: &[u8], modulo: u8) -> Result<Self, LinkError> {
        let (addrs, addr_len) =
            ax25::parse_address_field(bytes).map_err(|_| LinkError::MalformedFrame)?;
        let dest = addrs[0].clone();
        let src = addrs[1].clone();
        let digipeaters = addrs[2..].to_vec();
        let body = &bytes[addr_len..];
        if body.is_empty() {
            return Err(LinkError::MalformedFrame);
        }
        let modulo = normalise_modulo(modulo);
        let c0 = body[0];

        let command = match (dest.c_bit, src.c_bit) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };

        let mut ns = None;
        let mut nr = None;
        let pf;
        let mut pid = None;
        let mut info = Vec::new();

        let ftype = if c0 & 0x01 == 0 {
            // I frame.  Modulo 8 packs N(R) P/F N(S) into one octet; modulo
            // 128 uses two, with P/F in bit 0 of the second.
            let off;
            if modulo == 128 {
                if body.len() < 3 {
                    return Err(LinkError::MalformedFrame);
                }
                ns = Some(c0 >> 1);
                nr = Some(body[1] >> 1);
                pf = body[1] & 0x01 != 0;
                pid = Some(body[2]);
                off = 3;
            } else {
                if body.len() < 2 {
                    return Err(LinkError::MalformedFrame);
                }
                ns = Some((c0 >> 1) & 0x07);
                nr = Some((c0 >> 5) & 0x07);
                pf = c0 & 0x10 != 0;
                pid = Some(body[1]);
                off = 2;
            }
            info.extend_from_slice(&body[off..]);
            FrameType::I
        } else if c0 & 0x03 == 0x01 {
            let subtype = (c0 >> 2) & 0x03;
            let off;
            if modulo == 128 {
                if body.len() < 2 {
                    return Err(LinkError::MalformedFrame);
                }
                nr = Some(body[1] >> 1);
                pf = body[1] & 0x01 != 0;
                off = 2;
            } else {
                nr = Some((c0 >> 5) & 0x07);
                pf = c0 & 0x10 != 0;
                off = 1;
            }
            let ftype = match subtype {
                0 => FrameType::Rr,
                1 => FrameType::Rnr,
                2 => FrameType::Rej,
                _ => FrameType::Srej,
            };
            // SREJ may carry an information field (selective reject); the
            // other supervisory frames must not.  Preserve it for SREJ only.
            if ftype == FrameType::Srej {
                info.extend_from_slice(&body[off..]);
            }
            ftype
        } else {
            // U frame: the P/F bit is bit 4; the rest is the type code.
            pf = c0 & 0x10 != 0;
            let base = c0 & 0xEF;
            let ftype = match base {
                0x2F => FrameType::Sabm,
                0x6F => FrameType::Sabme,
                0x43 => FrameType::Disc,
                0x0F => FrameType::Dm,
                0x63 => FrameType::Ua,
                0x87 => FrameType::Frmr,
                0x03 => FrameType::Ui,
                0xAF => FrameType::Xid,
                0xE3 => FrameType::Test,
                other => FrameType::Unknown(other),
            };
            match ftype {
                FrameType::Ui => {
                    if body.len() < 2 {
                        return Err(LinkError::MalformedFrame);
                    }
                    pid = Some(body[1]);
                    info.extend_from_slice(&body[2..]);
                }
                FrameType::Frmr | FrameType::Xid | FrameType::Test => {
                    info.extend_from_slice(&body[1..]);
                }
                _ => {}
            }
            ftype
        };

        if info.len() > MAX_INFO {
            return Err(LinkError::InfoTooLong);
        }

        Ok(Self {
            dest,
            src,
            digipeaters,
            ftype,
            ns,
            nr,
            pf,
            pid,
            info,
            command,
        })
    }

    pub fn is_u(&self) -> bool {
        !matches!(
            self.ftype,
            FrameType::I | FrameType::Rr | FrameType::Rnr | FrameType::Rej | FrameType::Srej
        )
    }
}

fn normalise_modulo(m: u8) -> u8 {
    if m == 128 { 128 } else { 8 }
}

fn inc(v: u8, modulo: u8) -> u8 {
    (v + 1) % modulo
}

fn seq_diff(a: u8, b: u8, modulo: u8) -> u8 {
    (a + modulo - b) % modulo
}

fn i_control(modulo: u8, nr: u8, ns: u8, pf: bool) -> Vec<u8> {
    if modulo == 128 {
        vec![ns << 1, (nr << 1) | u8::from(pf)]
    } else {
        let mut c = (nr << 5) | (ns << 1);
        if pf {
            c |= 0x10;
        }
        vec![c]
    }
}

fn s_control(modulo: u8, ftype: FrameType, nr: u8, pf: bool) -> Vec<u8> {
    let base = match ftype {
        FrameType::Rr => 0x01,
        FrameType::Rnr => 0x05,
        FrameType::Rej => 0x09,
        FrameType::Srej => 0x0D,
        _ => 0x01,
    };
    if modulo == 128 {
        vec![base, (nr << 1) | u8::from(pf)]
    } else {
        let mut c = base | (nr << 5);
        if pf {
            c |= 0x10;
        }
        vec![c]
    }
}

fn u_control(ftype: FrameType, pf: bool) -> u8 {
    let base = match ftype {
        FrameType::Sabm => 0x2F,
        FrameType::Sabme => 0x6F,
        FrameType::Disc => 0x43,
        FrameType::Dm => 0x0F,
        FrameType::Ua => 0x63,
        FrameType::Frmr => 0x87,
        FrameType::Ui => 0x03,
        FrameType::Xid => 0xAF,
        FrameType::Test => 0xE3,
        _ => 0x03,
    };
    if pf { base | 0x10 } else { base }
}

// ---------------------------------------------------------------------------
// Configuration and state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LinkConfig {
    /// Initial sequence modulus: 8 (AX.25 v2.0) or 128 (v2.2 extended).
    pub modulo: u8,
    /// Window size k: maximum number of unacknowledged I frames.
    pub window: usize,
    /// N1: maximum information field length in an I frame.
    pub paclen: usize,
    /// N2: maximum retries before the link is declared failed.
    pub n2: u32,
    /// T1: acknowledgement timeout.
    pub t1: Duration,
    /// T2: delayed-acknowledgement time.
    pub t2: Duration,
    /// T3: inactivity poll time.
    pub t3: Duration,
    /// PID used for outgoing I frames.
    pub pid: u8,
    /// Number of unanswered SABME attempts before falling back to SABM.
    pub v22_fallback_after: u32,
    /// Generate FRMR responses for malformed frames (v2.0-style behaviour).
    pub generate_frmr: bool,
    /// Initiate AX.25 v2.2 XID parameter negotiation after connecting.
    pub negotiate_xid: bool,
    /// Use multi-SREJ (selective reject with a list of missing frames).
    pub multi_srej: bool,
}

impl Default for LinkConfig {
    fn default() -> Self {
        Self {
            modulo: 128,
            window: 32,
            paclen: 256,
            n2: 10,
            t1: Duration::from_secs(3),
            t2: Duration::from_secs(1),
            t3: Duration::from_secs(300),
            pid: PID_NO_LAYER_3,
            v22_fallback_after: 3,
            generate_frmr: false,
            negotiate_xid: false,
            multi_srej: false,
        }
    }
}

impl LinkConfig {
    fn normalised(&self) -> Self {
        let mut c = self.clone();
        c.modulo = normalise_modulo(c.modulo);
        c.window = c.window.clamp(1, if c.modulo == 128 { 127 } else { 7 });
        c.paclen = c.paclen.clamp(1, MAX_INFO);
        c.n2 = c.n2.clamp(1, 100);
        c.v22_fallback_after = c.v22_fallback_after.clamp(1, c.n2);
        if c.t1.is_zero() {
            c.t1 = Duration::from_millis(1);
        }
        if c.t2.is_zero() {
            c.t2 = Duration::from_millis(1);
        }
        if c.t3.is_zero() {
            c.t3 = Duration::from_millis(1);
        }
        c
    }
}

// -- AX.25 v2.2 XID parameter negotiation ----------------------------------

/// Selective-reject capability advertised through XID.  The variants are
/// ordered so that the lower value is the mutually acceptable one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SrejLevel {
    None,
    Single,
    Multi,
}

/// The parameters carried by an XID information field.  `None` means the
/// parameter was absent and the current value is retained.
#[derive(Clone, Copy, Debug, Default)]
struct XidParams {
    full_duplex: Option<bool>,
    srej: Option<SrejLevel>,
    modulo: Option<u8>,
    paclen: Option<usize>,
    window: Option<usize>,
    t1_ms: Option<u32>,
    n2: Option<u32>,
}

const XID_FI: u8 = 0x82;
const XID_GI: u8 = 0x80;
const XID_PI_CLASSES: u8 = 2;
const XID_PI_HDLC: u8 = 3;
const XID_PI_I_FIELD: u8 = 6;
const XID_PI_WINDOW: u8 = 8;
const XID_PI_T1: u8 = 9;
const XID_PI_N2: u8 = 10;

const XID_PV_BALANCED_ABM: u32 = 0x0100;
const XID_PV_HALF_DUPLEX: u32 = 0x2000;
const XID_PV_FULL_DUPLEX: u32 = 0x4000;
const XID_PV_EXTENDED_ADDRESS: u32 = 0x800000;
const XID_PV_REJ: u32 = 0x020000;
const XID_PV_SREJ: u32 = 0x040000;
const XID_PV_MULTI_SREJ: u32 = 0x000020;
const XID_PV_MODULO_8: u32 = 0x000400;
const XID_PV_MODULO_128: u32 = 0x000800;
const XID_PV_TEST: u32 = 0x002000;
const XID_PV_16_BIT_FCS: u32 = 0x008000;
const XID_PV_SYNCHRONOUS_TX: u32 = 0x000002;

/// Encode an XID information field, following the AX.25 v2.2 layout used by
/// Dire Wolf's `xid.c` (FI/GI/GL followed by PI/PL/PV fields).
fn xid_encode(p: &XidParams, command: bool) -> Vec<u8> {
    let mut out = vec![XID_FI, XID_GI, 0, 0];

    out.push(XID_PI_CLASSES);
    out.push(2);
    let mut classes = XID_PV_BALANCED_ABM;
    classes |= if p.full_duplex.unwrap_or(false) {
        XID_PV_FULL_DUPLEX
    } else {
        XID_PV_HALF_DUPLEX
    };
    out.extend_from_slice(&(classes as u16).to_be_bytes());

    out.push(XID_PI_HDLC);
    out.push(3);
    let mut hdlc =
        XID_PV_EXTENDED_ADDRESS | XID_PV_TEST | XID_PV_16_BIT_FCS | XID_PV_SYNCHRONOUS_TX;
    let level = p.srej.unwrap_or(SrejLevel::Single);
    if command {
        // A command offers the menu of acceptable choices.
        match level {
            SrejLevel::None => hdlc |= XID_PV_REJ,
            SrejLevel::Single => hdlc |= XID_PV_REJ | XID_PV_SREJ,
            SrejLevel::Multi => hdlc |= XID_PV_REJ | XID_PV_SREJ | XID_PV_MULTI_SREJ,
        }
    } else {
        // A response selects exactly one.
        match level {
            SrejLevel::None => hdlc |= XID_PV_REJ,
            SrejLevel::Single => hdlc |= XID_PV_SREJ,
            SrejLevel::Multi => hdlc |= XID_PV_MULTI_SREJ,
        }
    }
    if p.modulo.unwrap_or(128) == 128 {
        hdlc |= XID_PV_MODULO_128;
    } else {
        hdlc |= XID_PV_MODULO_8;
    }
    out.push((hdlc >> 16) as u8);
    out.push((hdlc >> 8) as u8);
    out.push(hdlc as u8);

    if let Some(paclen) = p.paclen {
        out.push(XID_PI_I_FIELD);
        out.push(2);
        let bits = paclen.saturating_mul(8).min(u16::MAX as usize) as u16;
        out.extend_from_slice(&bits.to_be_bytes());
    }
    if let Some(window) = p.window {
        out.push(XID_PI_WINDOW);
        out.push(1);
        out.push(window.min(255) as u8);
    }
    if let Some(t1_ms) = p.t1_ms {
        out.push(XID_PI_T1);
        out.push(2);
        out.extend_from_slice(&(t1_ms.min(u16::MAX as u32) as u16).to_be_bytes());
    }
    if let Some(n2) = p.n2 {
        out.push(XID_PI_N2);
        out.push(1);
        out.push(n2.min(255) as u8);
    }

    let group_len = (out.len() - 4) as u16;
    out[2..4].copy_from_slice(&group_len.to_be_bytes());
    out
}

/// Decode an XID information field.  Returns `None` for a malformed field;
/// an empty field is valid and means "retain current values".
fn xid_parse(info: &[u8]) -> Option<XidParams> {
    if info.is_empty() {
        return Some(XidParams::default());
    }
    if info.len() < 4 || info[0] != XID_FI || info[1] != XID_GI {
        return None;
    }
    let group_len = u16::from_be_bytes([info[2], info[3]]) as usize;
    let end = 4usize.saturating_add(group_len).min(info.len());
    let mut params = XidParams::default();
    let mut i = 4;
    while i + 2 <= end {
        let pi = info[i];
        let plen = info[i + 1] as usize;
        i += 2;
        if plen == 0 || plen > 4 || i + plen > end {
            return None;
        }
        let mut value = 0u32;
        for &byte in &info[i..i + plen] {
            value = (value << 8) | byte as u32;
        }
        i += plen;
        match pi {
            XID_PI_CLASSES => {
                if value & XID_PV_FULL_DUPLEX != 0 {
                    params.full_duplex = Some(true);
                } else if value & XID_PV_HALF_DUPLEX != 0 {
                    params.full_duplex = Some(false);
                }
            }
            XID_PI_HDLC => {
                params.srej = Some(if value & XID_PV_MULTI_SREJ != 0 {
                    SrejLevel::Multi
                } else if value & XID_PV_SREJ != 0 {
                    SrejLevel::Single
                } else {
                    SrejLevel::None
                });
                if value & XID_PV_MODULO_128 != 0 {
                    params.modulo = Some(128);
                } else if value & XID_PV_MODULO_8 != 0 {
                    params.modulo = Some(8);
                }
            }
            XID_PI_I_FIELD => params.paclen = Some((value / 8) as usize),
            XID_PI_WINDOW => params.window = Some(value as usize),
            XID_PI_T1 => params.t1_ms = Some(value),
            XID_PI_N2 => params.n2 = Some(value),
            _ => {}
        }
    }
    Some(params)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkState {
    Disconnected,
    /// A SABM/SABME has been sent and T1 is running.
    AwaitingConnection,
    Connected,
    /// A DISC has been sent and we are waiting for UA/DM.
    AwaitingRelease,
    /// T1 expired with outstanding I frames; retransmitting.
    TimerRecovery,
}

impl LinkState {
    pub fn is_connected(self) -> bool {
        matches!(self, LinkState::Connected | LinkState::TimerRecovery)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisconnectReason {
    LocalRequest,
    PeerRequest,
    Timeout,
    Refused,
    FrameReject,
    RemoteDm,
    Reset,
}

impl fmt::Display for DisconnectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            DisconnectReason::LocalRequest => "local request",
            DisconnectReason::PeerRequest => "peer request",
            DisconnectReason::Timeout => "timeout",
            DisconnectReason::Refused => "connection refused",
            DisconnectReason::FrameReject => "frame reject",
            DisconnectReason::RemoteDm => "remote DM",
            DisconnectReason::Reset => "reset",
        };
        write!(f, "{s}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkEvent {
    /// Transmit these complete AX.25 bytes (without FCS).
    Transmit(Vec<u8>),
    /// The connection is established (or was re-established after a reset).
    Connected,
    /// The peer reset the link with SABM/SABME or we recovered from FRMR.
    Reset,
    /// The connection ended.
    Disconnected(DisconnectReason),
    /// An in-sequence I frame arrived.
    Data { pid: u8, data: Vec<u8> },
    /// A frame was received but ignored; useful for diagnostics.
    ProtocolError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkError {
    BadCallsign(String),
    BadSsid(u8),
    AlreadyConnected,
    NotConnected,
    MalformedFrame,
    InfoTooLong,
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LinkError::BadCallsign(c) => write!(f, "invalid callsign {c:?}"),
            LinkError::BadSsid(s) => write!(f, "invalid SSID {s}"),
            LinkError::AlreadyConnected => write!(f, "link is not disconnected"),
            LinkError::NotConnected => write!(f, "link is not connected"),
            LinkError::MalformedFrame => write!(f, "malformed AX.25 frame"),
            LinkError::InfoTooLong => write!(f, "information field too long"),
        }
    }
}

impl std::error::Error for LinkError {}

/// FRMR status bits (AX.25 v2.0 information-field layout).
pub const FRMR_INFO_NOT_ALLOWED: u8 = 0x01;
pub const FRMR_CONTROL_INVALID: u8 = 0x02;
pub const FRMR_INFO_TOO_LONG: u8 = 0x04;
pub const FRMR_NR_INVALID: u8 = 0x08;

#[derive(Clone, Debug)]
struct SentFrame {
    seq: u8,
    payload: Vec<u8>,
}

/// One AX.25 connected-mode link.
#[derive(Clone, Debug)]
pub struct Link {
    cfg: LinkConfig,
    local: Callsign,
    remote: Callsign,
    via: Vec<(Callsign, bool)>,

    state: LinkState,
    modulo: u8,
    window: usize,

    /// Next sequence number to send.
    vs: u8,
    /// Oldest unacknowledged sequence number.
    va: u8,
    /// Next expected receive sequence number.
    vr: u8,

    remote_busy: bool,
    local_busy: bool,
    reject_exception: bool,
    /// Sequence numbers missing from the receive window, listed in a
    /// multi-SREJ when selective reject is enabled.
    srej_exceptions: Vec<u8>,
    /// Negotiated selective-reject level.
    srej_level: SrejLevel,
    /// An XID command has been sent and its response is still outstanding.
    xid_pending: bool,
    /// XID parameters have been negotiated for this connection.
    xid_done: bool,

    tx_queue: VecDeque<Vec<u8>>,
    unacked: VecDeque<SentFrame>,

    ack_pending: bool,
    t1: Option<Duration>,
    t1_paused: Option<Duration>,
    t2: Option<Duration>,
    t3: Option<Duration>,

    retries: u32,
    connect_retries: u32,
    connect_extended: bool,
    fell_back: bool,
    enquiry: bool,
    enquiry_retries: u32,
}

impl Link {
    pub fn new(cfg: LinkConfig, local: Callsign, remote: Callsign) -> Self {
        let cfg = cfg.normalised();
        let window = cfg.window;
        let modulo = cfg.modulo;
        Self {
            cfg,
            local,
            remote,
            via: Vec::new(),
            state: LinkState::Disconnected,
            modulo,
            window,
            vs: 0,
            va: 0,
            vr: 0,
            remote_busy: false,
            local_busy: false,
            reject_exception: false,
            srej_exceptions: Vec::new(),
            srej_level: SrejLevel::None,
            xid_pending: false,
            xid_done: false,
            tx_queue: VecDeque::new(),
            unacked: VecDeque::new(),
            ack_pending: false,
            t1: None,
            t1_paused: None,
            t2: None,
            t3: None,
            retries: 0,
            connect_retries: 0,
            connect_extended: false,
            fell_back: false,
            enquiry: false,
            enquiry_retries: 0,
        }
    }

    /// Set the digipeater path used for all outgoing frames.
    pub fn set_via(&mut self, via: Vec<(Callsign, bool)>) {
        self.via = via;
    }

    pub fn local(&self) -> &Callsign {
        &self.local
    }

    pub fn remote(&self) -> &Callsign {
        &self.remote
    }

    pub fn state(&self) -> LinkState {
        self.state
    }

    pub fn is_connected(&self) -> bool {
        self.state.is_connected()
    }

    pub fn modulo(&self) -> u8 {
        self.modulo
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn outstanding(&self) -> usize {
        self.unacked.len()
    }

    pub fn queued(&self) -> usize {
        self.tx_queue.len()
    }

    /// Sequence numbers `(va, vs, vr)` for diagnostics and tests.
    pub fn sequences(&self) -> (u8, u8, u8) {
        (self.va, self.vs, self.vr)
    }

    pub fn set_local_busy(&mut self, busy: bool) {
        self.local_busy = busy;
    }

    /// PID carried by outgoing I frames.  AGWPE lets a client choose one at
    /// connect time (NET/ROM uses 0xCF, ordinary text 0xF0).
    pub fn set_pid(&mut self, pid: u8) {
        self.cfg.pid = pid;
    }

    pub fn pid(&self) -> u8 {
        self.cfg.pid
    }

    /// Pause the T1 retransmission timer while the channel is busy with
    /// somebody else's transmission, then resume with the remaining time.
    /// AX.25 implementations do this so that a busy shared channel does not
    /// provoke spurious retries.
    pub fn set_channel_busy(&mut self, busy: bool, now: Duration) {
        if busy {
            if let Some(deadline) = self.t1.take() {
                self.t1_paused = Some(deadline.saturating_sub(now));
            }
        } else if let Some(remaining) = self.t1_paused.take() {
            self.t1 = Some(now + remaining);
        }
    }

    // -- application interface ------------------------------------------------

    pub fn connect(&mut self, now: Duration) -> Result<Vec<LinkEvent>, LinkError> {
        if self.state != LinkState::Disconnected {
            return Err(LinkError::AlreadyConnected);
        }
        self.reset_counters();
        self.modulo = self.cfg.modulo;
        self.window = self.cfg.window;
        self.connect_extended = self.modulo == 128;
        self.fell_back = false;
        self.srej_level = if self.cfg.multi_srej {
            SrejLevel::Multi
        } else {
            SrejLevel::None
        };
        self.xid_pending = false;
        self.xid_done = false;
        self.state = LinkState::AwaitingConnection;
        self.retries = 0;
        self.connect_retries = 0;
        let mut events = Vec::new();
        self.send_connect(now, &mut events);
        Ok(events)
    }

    pub fn disconnect(&mut self, now: Duration) -> Result<Vec<LinkEvent>, LinkError> {
        match self.state {
            LinkState::Disconnected => Err(LinkError::NotConnected),
            LinkState::AwaitingRelease => Ok(Vec::new()),
            _ => {
                let mut events = Vec::new();
                self.send_disc(now, &mut events);
                self.state = LinkState::AwaitingRelease;
                self.retries = 0;
                self.enquiry = false;
                self.stop_t2();
                Ok(events)
            }
        }
    }

    pub fn send_data(&mut self, data: &[u8], now: Duration) -> Result<Vec<LinkEvent>, LinkError> {
        if !self.state.is_connected() {
            return Err(LinkError::NotConnected);
        }
        let mut events = Vec::new();
        for chunk in data.chunks(self.cfg.paclen) {
            self.tx_queue.push_back(chunk.to_vec());
        }
        self.fill_window(now, &mut events);
        Ok(events)
    }

    /// Process one received frame.  Frames not addressed to this link are
    /// ignored.
    pub fn receive(&mut self, frame: &ParsedFrame, now: Duration) -> Vec<LinkEvent> {
        if !self.local.matches(&frame.dest) || !self.remote.matches(&frame.src) {
            return Vec::new();
        }
        let mut events = Vec::new();
        match self.state {
            LinkState::Disconnected => self.receive_disconnected(frame, now, &mut events),
            LinkState::AwaitingConnection => {
                self.receive_awaiting_connection(frame, now, &mut events)
            }
            LinkState::AwaitingRelease => self.receive_awaiting_release(frame, now, &mut events),
            LinkState::Connected | LinkState::TimerRecovery => {
                self.receive_connected(frame, now, &mut events)
            }
        }
        events
    }

    /// Parse `bytes` with the link's current modulus, then [`Link::receive`].
    pub fn receive_bytes(&mut self, bytes: &[u8], now: Duration) -> Vec<LinkEvent> {
        match ParsedFrame::parse(bytes, self.modulo) {
            Ok(frame) => self.receive(&frame, now),
            Err(e) => vec![LinkEvent::ProtocolError(e.to_string())],
        }
    }

    /// Run all expired timers.  Call regularly (every 50–100 ms is ample).
    pub fn poll(&mut self, now: Duration) -> Vec<LinkEvent> {
        let mut events = Vec::new();
        if let Some(deadline) = self.t1 {
            if now >= deadline {
                self.on_t1(now, &mut events);
            }
        }
        if let Some(deadline) = self.t2 {
            if now >= deadline {
                self.send_ack(false, &mut events);
            }
        }
        if let Some(deadline) = self.t3 {
            if now >= deadline && self.t1.is_none() && self.t1_paused.is_none() {
                self.start_enquiry(now, &mut events);
            }
        }
        events
    }

    // -- state handlers -------------------------------------------------------

    fn receive_disconnected(
        &mut self,
        frame: &ParsedFrame,
        now: Duration,
        events: &mut Vec<LinkEvent>,
    ) {
        match frame.ftype {
            FrameType::Sabm | FrameType::Sabme => {
                self.accept_connect(frame, now, false, events);
            }
            FrameType::Disc => {
                // Not connected: a DM response tells the peer to give up.
                self.send_u(FrameType::Dm, frame.pf, &[], false, events);
            }
            _ => {}
        }
    }

    fn receive_awaiting_connection(
        &mut self,
        frame: &ParsedFrame,
        now: Duration,
        events: &mut Vec<LinkEvent>,
    ) {
        match frame.ftype {
            FrameType::Ua => {
                self.stop_t1();
                self.retries = 0;
                self.connect_retries = 0;
                self.state = LinkState::Connected;
                self.start_t3(now);
                events.push(LinkEvent::Connected);
                if self.cfg.negotiate_xid && self.modulo == 128 {
                    self.send_xid(events);
                }
            }
            FrameType::Dm | FrameType::Frmr => {
                self.handle_connect_refusal(frame.ftype, now, events);
            }
            FrameType::Sabm | FrameType::Sabme => {
                // Simultaneous connect: accept the peer's SABM(E).
                self.accept_connect(frame, now, false, events);
            }
            FrameType::Disc => {
                self.send_u(FrameType::Dm, frame.pf, &[], false, events);
                self.enter_disconnected(DisconnectReason::PeerRequest, events);
            }
            _ => {}
        }
    }

    fn receive_awaiting_release(
        &mut self,
        frame: &ParsedFrame,
        now: Duration,
        events: &mut Vec<LinkEvent>,
    ) {
        let _ = now;
        match frame.ftype {
            FrameType::Ua | FrameType::Dm => {
                self.enter_disconnected(DisconnectReason::LocalRequest, events);
            }
            FrameType::Disc => {
                self.send_u(FrameType::Ua, frame.pf, &[], false, events);
                self.enter_disconnected(DisconnectReason::PeerRequest, events);
            }
            FrameType::Sabm | FrameType::Sabme => {
                // The peer reset/reconnected while our DISC was in flight.
                self.accept_connect(frame, now, false, events);
            }
            _ => {}
        }
    }

    fn receive_connected(
        &mut self,
        frame: &ParsedFrame,
        now: Duration,
        events: &mut Vec<LinkEvent>,
    ) {
        // Any response with F=1 answers an enquiry.  A P=1 command asks for
        // a final response instead.
        if self.enquiry && frame.pf && matches!(frame.command, Some(false)) {
            self.enquiry = false;
            self.enquiry_retries = 0;
            self.stop_t1();
            self.start_t3(now);
        }
        let poll = frame.pf && frame.command != Some(false);

        // A supervisory frame may not acknowledge beyond V(S).
        if frame.ftype.is_supervisory() {
            if let Some(nr) = frame.nr {
                if !self.nr_valid(nr) {
                    if self.cfg.generate_frmr {
                        let ctrl = frame_control_bytes(frame, self.modulo);
                        self.send_frmr(&ctrl, FRMR_NR_INVALID, events);
                    } else {
                        events.push(LinkEvent::ProtocolError(format!(
                            "invalid N(R) {nr} (va={}, vs={})",
                            self.va, self.vs
                        )));
                    }
                    return;
                }
            }
        }

        match frame.ftype {
            FrameType::I => self.receive_i(frame, now, events),
            FrameType::Rr => {
                self.acknowledge(frame.nr, now);
                self.remote_busy = false;
                if poll {
                    self.send_ack(true, events);
                }
                self.fill_window(now, events);
            }
            FrameType::Rnr => {
                self.acknowledge(frame.nr, now);
                self.remote_busy = true;
                if poll {
                    self.send_ack(true, events);
                }
            }
            FrameType::Rej => {
                self.acknowledge(frame.nr, now);
                if self.state.is_connected() && !self.unacked.is_empty() {
                    self.state = LinkState::TimerRecovery;
                    self.retransmit_unacked(events);
                    self.restart_t1(now);
                }
                if poll {
                    self.send_ack(true, events);
                }
            }
            FrameType::Srej => {
                // Selective reject: retransmit the missing frame.  A valid
                // SREJ also implicitly acknowledges earlier frames.  A
                // multi-SREJ lists additional missing sequence numbers in its
                // information field.
                self.acknowledge(frame.nr, now);
                if let Some(ns) = frame.nr {
                    self.retransmit_srej(ns, &frame.info, events);
                }
            }
            FrameType::Sabm | FrameType::Sabme => {
                self.accept_connect(frame, now, true, events);
            }
            FrameType::Disc => {
                self.send_u(FrameType::Ua, frame.pf, &[], false, events);
                self.enter_disconnected(DisconnectReason::PeerRequest, events);
            }
            FrameType::Dm => {
                self.enter_disconnected(DisconnectReason::RemoteDm, events);
            }
            FrameType::Frmr => {
                // FRMR can only come from a v2.0 peer.  Reset in v2.0 mode.
                events.push(LinkEvent::ProtocolError(
                    "peer sent FRMR; resetting link in v2.0 mode".to_string(),
                ));
                self.modulo = 8;
                self.window = self.window.min(7);
                self.reset_counters();
                self.connect_extended = false;
                self.fell_back = true;
                self.state = LinkState::AwaitingConnection;
                self.retries = 0;
                self.connect_retries = 0;
                events.push(LinkEvent::Reset);
                self.send_connect(now, events);
            }
            FrameType::Test => {
                if frame.pf && frame.command != Some(false) {
                    self.send_u(FrameType::Test, true, &frame.info, false, events);
                }
            }
            FrameType::Ua => {
                // Unexpected UA: the peer may have reset.  Re-establish.
                events.push(LinkEvent::ProtocolError(
                    "unexpected UA; resetting link".to_string(),
                ));
                self.reset_counters();
                self.state = LinkState::AwaitingConnection;
                self.retries = 0;
                self.connect_retries = 0;
                // Send a connect frame matching the active modulus.
                self.connect_extended = self.modulo == 128;
                self.fell_back = false;
                events.push(LinkEvent::Reset);
                self.send_connect(now, events);
            }
            FrameType::Unknown(_) => {
                if self.cfg.generate_frmr {
                    let ctrl = frame_control_bytes(frame, self.modulo);
                    self.send_frmr(&ctrl, FRMR_CONTROL_INVALID, events);
                } else {
                    events.push(LinkEvent::ProtocolError(format!(
                        "unknown control field {:#04x}",
                        frame_control_bytes(frame, self.modulo)
                            .first()
                            .copied()
                            .unwrap_or(0)
                    )));
                }
            }
            FrameType::Xid => match xid_parse(&frame.info) {
                Some(params) => {
                    if frame.command == Some(false) {
                        if !self.xid_pending {
                            events.push(LinkEvent::ProtocolError(
                                "unsolicited XID response ignored".to_string(),
                            ));
                        } else {
                            // Response to our command: adopt only values
                            // within the bounds we were willing to offer.
                            let agreed = self.negotiated_xid(&params);
                            self.apply_xid(&agreed);
                            self.xid_pending = false;
                            self.xid_done = true;
                        }
                    } else {
                        // Command: choose mutually acceptable values, apply
                        // them, and answer with the response.
                        let response = self.negotiated_xid(&params);
                        self.apply_xid(&response);
                        let info = xid_encode(&response, false);
                        self.send_u(FrameType::Xid, frame.pf, &info, false, events);
                        self.xid_pending = false;
                        self.xid_done = true;
                    }
                }
                None => events.push(LinkEvent::ProtocolError(
                    "malformed XID information field".to_string(),
                )),
            },
            FrameType::Ui => {}
        }
    }

    fn receive_i(&mut self, frame: &ParsedFrame, now: Duration, events: &mut Vec<LinkEvent>) {
        let (Some(ns), Some(nr)) = (frame.ns, frame.nr) else {
            return;
        };

        if !self.nr_valid(nr) {
            if self.cfg.generate_frmr {
                let ctrl = frame_control_bytes(frame, self.modulo);
                self.send_frmr(&ctrl, FRMR_NR_INVALID, events);
            } else {
                events.push(LinkEvent::ProtocolError(format!(
                    "invalid N(R) {nr} (va={}, vs={})",
                    self.va, self.vs
                )));
            }
            return;
        }

        // Piggybacked acknowledgement of our outbound frames.
        self.acknowledge(Some(nr), now);

        let poll = frame.pf && frame.command != Some(false);
        if ns == self.vr {
            // The gap is closed: any selective-reject exceptions are stale.
            self.srej_exceptions.clear();
            self.reject_exception = false;
            if !self.local_busy {
                self.vr = inc(self.vr, self.modulo);
                events.push(LinkEvent::Data {
                    pid: frame.pid.unwrap_or(PID_NO_LAYER_3),
                    data: frame.info.clone(),
                });
                self.reject_exception = false;
                self.ack_pending = true;
                if poll {
                    // A poll demands an immediate final response.
                    self.send_ack(true, events);
                } else if self.t2.is_none() {
                    // Start delayed-ack once; subsequent I frames must not
                    // keep pushing T2 forward.
                    self.t2 = Some(now + self.cfg.t2);
                }
            } else {
                // Receiver busy: RNR is sent; the frame is still accepted.
                self.vr = inc(self.vr, self.modulo);
                events.push(LinkEvent::Data {
                    pid: frame.pid.unwrap_or(PID_NO_LAYER_3),
                    data: frame.info.clone(),
                });
                self.ack_pending = true;
                self.send_ack(poll, events);
            }
        } else if ns == seq_diff(self.vr, 1, self.modulo) {
            // Duplicate: already delivered.  Re-acknowledge.
            self.ack_pending = true;
            if poll {
                self.send_ack(true, events);
            } else if self.t2.is_none() {
                self.t2 = Some(now + self.cfg.t2);
            }
        } else if seq_diff(ns, self.vr, self.modulo) >= self.window.max(1) as u8 {
            // Outside the receive window (old duplicate or far-future
            // sequence): discard it without requesting retransmission.
            if poll {
                self.send_ack(true, events);
            }
        } else {
            // Out of sequence.  Record each new gap so a multi-SREJ can ask
            // for all of them at once.  Without selective reject, send one
            // REJ per burst and answer a poll even after a REJ.
            let new_gap = !self.srej_exceptions.contains(&ns);
            if new_gap && self.srej_exceptions.len() < self.window.max(1) {
                self.srej_exceptions.push(ns);
            }
            if self.srej_level != SrejLevel::None {
                self.reject_exception = true;
                if new_gap || poll {
                    let extra = self.srej_exceptions.clone();
                    self.send_srej(self.vr, &extra, poll, events);
                }
            } else if !self.reject_exception {
                self.send_supervisory(FrameType::Rej, poll, true, events);
                self.reject_exception = true;
            } else if poll {
                self.send_ack(true, events);
            }
        }

        // An inbound frame may free window space (via its N(R)).
        self.fill_window(now, events);
    }

    // -- helpers --------------------------------------------------------------

    fn nr_valid(&self, nr: u8) -> bool {
        // N(R) must be in the closed interval [va, vs].
        seq_diff(nr, self.va, self.modulo) <= seq_diff(self.vs, self.va, self.modulo)
    }

    fn reset_counters(&mut self) {
        self.vs = 0;
        self.va = 0;
        self.vr = 0;
        self.unacked.clear();
        self.tx_queue.clear();
        self.remote_busy = false;
        self.reject_exception = false;
        self.srej_exceptions.clear();
        self.ack_pending = false;
        self.stop_t1();
        self.stop_t2();
        self.stop_t3();
        self.enquiry = false;
        self.enquiry_retries = 0;
    }

    fn enter_disconnected(&mut self, reason: DisconnectReason, events: &mut Vec<LinkEvent>) {
        self.state = LinkState::Disconnected;
        self.reset_counters();
        self.retries = 0;
        self.connect_retries = 0;
        self.fell_back = false;
        self.srej_level = SrejLevel::None;
        self.xid_pending = false;
        self.xid_done = false;
        events.push(LinkEvent::Disconnected(reason));
    }

    fn accept_connect(
        &mut self,
        frame: &ParsedFrame,
        now: Duration,
        already_connected: bool,
        events: &mut Vec<LinkEvent>,
    ) {
        self.modulo = if frame.ftype == FrameType::Sabme {
            128
        } else {
            8
        };
        self.connect_extended = frame.ftype == FrameType::Sabme;
        self.fell_back = false;
        self.window = self
            .cfg
            .window
            .clamp(1, if self.modulo == 128 { 127 } else { 7 });
        self.reset_counters();
        self.srej_level = if self.cfg.multi_srej {
            SrejLevel::Multi
        } else {
            SrejLevel::None
        };
        self.xid_pending = false;
        self.xid_done = false;
        self.state = LinkState::Connected;
        self.retries = 0;
        self.connect_retries = 0;
        self.send_u(FrameType::Ua, frame.pf, &[], false, events);
        self.start_t3(now);
        if self.cfg.negotiate_xid && self.modulo == 128 {
            self.send_xid(events);
        }
        if already_connected {
            events.push(LinkEvent::Reset);
        } else {
            events.push(LinkEvent::Connected);
        }
    }

    fn handle_connect_refusal(
        &mut self,
        ftype: FrameType,
        now: Duration,
        events: &mut Vec<LinkEvent>,
    ) {
        // A v2.0 station rejects SABME with FRMR or DM.  Retry with SABM.
        if self.connect_extended && !self.fell_back {
            events.push(LinkEvent::ProtocolError(match ftype {
                FrameType::Frmr => "peer rejected SABME with FRMR; trying v2.0".to_string(),
                _ => "peer rejected SABME with DM; trying v2.0".to_string(),
            }));
            self.modulo = 8;
            self.window = self.window.min(7);
            self.connect_extended = false;
            self.fell_back = true;
            self.retries = 0;
            self.connect_retries = 0;
            self.send_connect(now, events);
        } else {
            self.enter_disconnected(DisconnectReason::Refused, events);
        }
    }

    fn send_connect(&mut self, now: Duration, events: &mut Vec<LinkEvent>) {
        let ftype = if self.connect_extended {
            FrameType::Sabme
        } else {
            FrameType::Sabm
        };
        self.send_u(ftype, true, &[], true, events);
        self.start_t1(now);
    }

    fn send_disc(&mut self, now: Duration, events: &mut Vec<LinkEvent>) {
        self.send_u(FrameType::Disc, true, &[], true, events);
        self.start_t1(now);
    }

    fn acknowledge(&mut self, nr: Option<u8>, now: Duration) {
        let Some(nr) = nr else { return };
        if !self.nr_valid(nr) {
            return;
        }
        let acked = seq_diff(nr, self.va, self.modulo) as usize;
        if acked > 0 {
            for _ in 0..acked {
                self.unacked.pop_front();
            }
            self.va = nr;
            self.retries = 0;
        }
        if self.unacked.is_empty() {
            self.stop_t1();
            if self.state == LinkState::TimerRecovery {
                self.state = LinkState::Connected;
            }
            if self.state == LinkState::Connected {
                self.start_t3(now);
            }
        } else if acked > 0 {
            self.restart_t1(now);
        }
    }

    fn fill_window(&mut self, now: Duration, events: &mut Vec<LinkEvent>) {
        while self.state.is_connected() && !self.remote_busy && self.unacked.len() < self.window {
            let Some(payload) = self.tx_queue.pop_front() else {
                break;
            };
            let ns = self.vs;
            let nr = self.vr;
            let frame = ax25::build_frame(
                (&self.local.call, self.local.ssid),
                (&self.remote.call, self.remote.ssid),
                &self.via_refs(),
                &i_control(self.modulo, nr, ns, false),
                Some(self.cfg.pid),
                &payload,
                true,
            );
            events.push(LinkEvent::Transmit(frame));
            self.unacked.push_back(SentFrame { seq: ns, payload });
            self.vs = inc(self.vs, self.modulo);
            // The I frame carries N(R), so any pending ack is satisfied.
            self.ack_pending = false;
            self.t2 = None;
            self.stop_t3();
            // Do not restart a T1 that is deliberately paused for a busy
            // channel; the remaining time is restored when the channel clears.
            if self.t1.is_none() && self.t1_paused.is_none() {
                self.start_t1(now);
            }
        }
    }

    fn send_ack(&mut self, final_bit: bool, events: &mut Vec<LinkEvent>) {
        let ftype = if self.local_busy {
            FrameType::Rnr
        } else {
            FrameType::Rr
        };
        self.ack_pending = false;
        self.t2 = None;
        // Delayed/aggregate ACKs are responses, even when F=0.
        self.send_supervisory(ftype, final_bit, true, events);
    }

    fn send_supervisory(
        &mut self,
        ftype: FrameType,
        pf: bool,
        as_response: bool,
        events: &mut Vec<LinkEvent>,
    ) {
        // P=1 sets the poll bit on a command; F=1 sets the final bit on a
        // response.  The C bit in the address field mirrors that distinction.
        let command = !as_response;
        let frame = ax25::build_frame(
            (&self.local.call, self.local.ssid),
            (&self.remote.call, self.remote.ssid),
            &self.via_refs(),
            &s_control(self.modulo, ftype, self.vr, pf),
            None,
            &[],
            command,
        );
        events.push(LinkEvent::Transmit(frame));
    }

    fn send_u(
        &mut self,
        ftype: FrameType,
        pf: bool,
        info: &[u8],
        command: bool,
        events: &mut Vec<LinkEvent>,
    ) {
        let pid = (ftype == FrameType::Ui).then_some(PID_NO_LAYER_3);
        let frame = ax25::build_frame(
            (&self.local.call, self.local.ssid),
            (&self.remote.call, self.remote.ssid),
            &self.via_refs(),
            &[u_control(ftype, pf)],
            pid,
            info,
            command,
        );
        events.push(LinkEvent::Transmit(frame));
    }

    /// Parameters this link offers in an XID command.
    fn our_xid_params(&self) -> XidParams {
        XidParams {
            full_duplex: Some(false),
            srej: Some(if self.cfg.multi_srej {
                SrejLevel::Multi
            } else {
                SrejLevel::Single
            }),
            modulo: Some(self.modulo),
            paclen: Some(self.cfg.paclen),
            window: Some(self.window),
            t1_ms: Some(self.cfg.t1.as_millis().min(u16::MAX as u128) as u32),
            n2: Some(self.cfg.n2),
        }
    }

    /// Send an XID command with this link's parameters.
    fn send_xid(&mut self, events: &mut Vec<LinkEvent>) {
        if self.modulo != 128 {
            // XID negotiation is a v2.2 (modulo-128) facility.
            return;
        }
        let info = xid_encode(&self.our_xid_params(), true);
        self.send_u(FrameType::Xid, true, &info, true, events);
        self.xid_pending = true;
    }

    /// Choose the mutually acceptable values for a peer's XID command.
    fn negotiated_xid(&self, offer: &XidParams) -> XidParams {
        let modulo = offer
            .modulo
            .map(|m| normalise_modulo(m).min(self.modulo))
            .unwrap_or(self.modulo);
        let capability = if self.cfg.multi_srej {
            SrejLevel::Multi
        } else {
            SrejLevel::Single
        };
        let srej = offer.srej.unwrap_or(SrejLevel::Single).min(capability);
        let max_window = if modulo == 128 { 127 } else { 7 };
        let default_window = if modulo == 128 { 32 } else { 4 };
        let window = offer
            .window
            .unwrap_or(default_window)
            .clamp(1, max_window)
            .min(self.cfg.window.max(1));
        let paclen = offer
            .paclen
            .unwrap_or(256)
            .clamp(1, MAX_INFO)
            .min(self.cfg.paclen.max(1));
        let t1_ms = offer
            .t1_ms
            .unwrap_or(self.cfg.t1.as_millis().min(u16::MAX as u128) as u32)
            .max(self.cfg.t1.as_millis().min(u16::MAX as u128) as u32)
            .clamp(1, u16::MAX as u32);
        let n2 = offer
            .n2
            .unwrap_or(self.cfg.n2)
            .max(self.cfg.n2)
            .clamp(1, 100);
        XidParams {
            full_duplex: Some(false),
            srej: Some(srej),
            modulo: Some(modulo),
            paclen: Some(paclen),
            window: Some(window),
            t1_ms: Some(t1_ms),
            n2: Some(n2),
        }
    }

    /// Apply agreed XID values to the running configuration.  Values are
    /// clamped to this implementation's limits; the modulus is only changed
    /// before any I frame has been sequenced.
    fn apply_xid(&mut self, params: &XidParams) {
        if let Some(modulo) = params.modulo {
            let modulo = normalise_modulo(modulo);
            if modulo != self.modulo
                && self.unacked.is_empty()
                && self.vs == 0
                && self.va == 0
                && self.vr == 0
            {
                self.modulo = modulo;
            }
        }
        let max_window = if self.modulo == 128 { 127 } else { 7 };
        if let Some(window) = params.window {
            self.cfg.window = window.clamp(1, max_window);
        }
        self.window = self.cfg.window.clamp(1, max_window);
        if let Some(paclen) = params.paclen {
            self.cfg.paclen = paclen.clamp(1, MAX_INFO);
        }
        if let Some(t1_ms) = params.t1_ms {
            if t1_ms > 0 {
                self.cfg.t1 = Duration::from_millis(t1_ms as u64);
            }
        }
        if let Some(n2) = params.n2 {
            self.cfg.n2 = n2.clamp(1, 100);
        }
        if let Some(level) = params.srej {
            self.srej_level = level;
            self.cfg.multi_srej = level == SrejLevel::Multi;
        }
    }

    /// Send an SREJ, optionally carrying additional missing sequence numbers
    /// in the information field (multi-SREJ).
    fn send_srej(&mut self, nr: u8, extra: &[u8], pf: bool, events: &mut Vec<LinkEvent>) {
        let shift = if self.modulo == 8 { 5 } else { 1 };
        let mut info = Vec::with_capacity(extra.len());
        for &seq in extra {
            info.push((seq & (self.modulo - 1)) << shift);
        }
        let frame = ax25::build_frame(
            (&self.local.call, self.local.ssid),
            (&self.remote.call, self.remote.ssid),
            &self.via_refs(),
            &s_control(self.modulo, FrameType::Srej, nr, pf),
            None,
            &info,
            false,
        );
        events.push(LinkEvent::Transmit(frame));
    }

    /// Retransmit the frame named by an SREJ plus any sequence numbers in its
    /// information field.  Duplicates are ignored.
    fn retransmit_srej(&mut self, nr: u8, info: &[u8], events: &mut Vec<LinkEvent>) {
        let shift = if self.modulo == 8 { 5 } else { 1 };
        let mask = self.modulo - 1;
        let mut wanted = vec![nr];
        for &byte in info {
            let seq = (byte >> shift) & mask;
            if !wanted.contains(&seq) {
                wanted.push(seq);
            }
        }
        for seq in wanted {
            self.retransmit_one(seq, events);
        }
    }

    fn send_frmr(&mut self, control: &[u8], flags: u8, events: &mut Vec<LinkEvent>) {
        let mut info = control.to_vec();
        info.push(self.vs);
        info.push(self.vr);
        info.push(flags);
        self.send_u(FrameType::Frmr, false, &info, false, events);
    }

    fn retransmit_unacked(&mut self, events: &mut Vec<LinkEvent>) {
        let modulo = self.modulo;
        let nr = self.vr;
        for sent in &self.unacked {
            let frame = ax25::build_frame(
                (&self.local.call, self.local.ssid),
                (&self.remote.call, self.remote.ssid),
                &self.via_refs(),
                &i_control(modulo, nr, sent.seq, false),
                Some(self.cfg.pid),
                &sent.payload,
                true,
            );
            events.push(LinkEvent::Transmit(frame));
        }
    }

    fn retransmit_one(&mut self, seq: u8, events: &mut Vec<LinkEvent>) {
        let modulo = self.modulo;
        let nr = self.vr;
        if let Some(sent) = self.unacked.iter().find(|s| s.seq == seq) {
            let frame = ax25::build_frame(
                (&self.local.call, self.local.ssid),
                (&self.remote.call, self.remote.ssid),
                &self.via_refs(),
                &i_control(modulo, nr, sent.seq, false),
                Some(self.cfg.pid),
                &sent.payload,
                true,
            );
            events.push(LinkEvent::Transmit(frame));
        }
    }

    fn via_refs(&self) -> Vec<(&str, u8, bool)> {
        self.via
            .iter()
            .map(|(c, h)| (c.call.as_str(), c.ssid, *h))
            .collect()
    }

    // -- timers ---------------------------------------------------------------

    fn start_t1(&mut self, now: Duration) {
        self.t1 = Some(now + self.cfg.t1);
        self.t1_paused = None;
    }

    fn restart_t1(&mut self, now: Duration) {
        self.start_t1(now);
    }

    fn stop_t1(&mut self) {
        self.t1 = None;
        self.t1_paused = None;
    }

    fn stop_t2(&mut self) {
        self.t2 = None;
    }

    fn start_t3(&mut self, now: Duration) {
        self.t3 = Some(now + self.cfg.t3);
    }

    fn stop_t3(&mut self) {
        self.t3 = None;
    }

    fn start_enquiry(&mut self, now: Duration, events: &mut Vec<LinkEvent>) {
        self.enquiry = true;
        self.send_supervisory(FrameType::Rr, true, false, events);
        self.start_t1(now);
    }

    fn on_t1(&mut self, now: Duration, events: &mut Vec<LinkEvent>) {
        match self.state {
            LinkState::Disconnected => {
                self.stop_t1();
            }
            LinkState::AwaitingConnection => {
                self.connect_retries += 1;
                if self.connect_extended
                    && !self.fell_back
                    && self.connect_retries >= self.cfg.v22_fallback_after
                {
                    events.push(LinkEvent::ProtocolError(
                        "no answer to SABME; trying v2.0 SABM".to_string(),
                    ));
                    self.modulo = 8;
                    self.window = self.window.min(7);
                    self.connect_extended = false;
                    self.fell_back = true;
                    self.connect_retries = 0;
                    self.send_connect(now, events);
                } else if self.connect_retries > self.cfg.n2 {
                    events.push(LinkEvent::ProtocolError(format!(
                        "no answer after {} attempts",
                        self.cfg.n2
                    )));
                    self.enter_disconnected(DisconnectReason::Timeout, events);
                } else {
                    self.send_connect(now, events);
                }
            }
            LinkState::AwaitingRelease => {
                self.retries += 1;
                if self.retries > self.cfg.n2 {
                    self.enter_disconnected(DisconnectReason::Timeout, events);
                } else {
                    self.send_disc(now, events);
                }
            }
            LinkState::Connected | LinkState::TimerRecovery => {
                if self.enquiry {
                    self.enquiry_retries += 1;
                    if self.enquiry_retries > self.cfg.n2 {
                        events.push(LinkEvent::ProtocolError(
                            "link inactive; no answer to poll".to_string(),
                        ));
                        self.enter_disconnected(DisconnectReason::Timeout, events);
                    } else {
                        self.send_supervisory(FrameType::Rr, true, false, events);
                        self.start_t1(now);
                    }
                    return;
                }
                self.retries += 1;
                if self.retries > self.cfg.n2 {
                    events.push(LinkEvent::ProtocolError(format!(
                        "retry limit ({}) exceeded",
                        self.cfg.n2
                    )));
                    self.enter_disconnected(DisconnectReason::Timeout, events);
                } else {
                    self.state = LinkState::TimerRecovery;
                    self.retransmit_unacked(events);
                    self.restart_t1(now);
                }
            }
        }
    }
}

/// Raw control bytes for a parsed frame (for FRMR reports and diagnostics).
pub fn frame_control_bytes(frame: &ParsedFrame, modulo: u8) -> Vec<u8> {
    let modulo = normalise_modulo(modulo);
    match frame.ftype {
        FrameType::I => i_control(
            modulo,
            frame.nr.unwrap_or(0),
            frame.ns.unwrap_or(0),
            frame.pf,
        ),
        FrameType::Rr | FrameType::Rnr | FrameType::Rej | FrameType::Srej => {
            s_control(modulo, frame.ftype, frame.nr.unwrap_or(0), frame.pf)
        }
        FrameType::Unknown(code) => vec![code | if frame.pf { 0x10 } else { 0 }],
        other => vec![u_control(other, frame.pf)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n * MS)
    }

    fn cfg() -> LinkConfig {
        LinkConfig {
            modulo: 128,
            window: 4,
            paclen: 64,
            n2: 3,
            t1: Duration::from_millis(100),
            t2: Duration::from_millis(50),
            t3: Duration::from_secs(1000),
            ..Default::default()
        }
    }

    fn calls(a: &str, b: &str) -> (Callsign, Callsign) {
        (Callsign::parse(a).unwrap(), Callsign::parse(b).unwrap())
    }

    fn link(a: &str, b: &str) -> Link {
        let (local, remote) = calls(a, b);
        Link::new(cfg(), local, remote)
    }

    fn transmits(events: &[LinkEvent]) -> Vec<Vec<u8>> {
        events
            .iter()
            .filter_map(|e| match e {
                LinkEvent::Transmit(f) => Some(f.clone()),
                _ => None,
            })
            .collect()
    }

    fn has(events: &[LinkEvent], wanted: LinkEvent) -> bool {
        events.iter().any(|e| e == &wanted)
    }

    /// Feed all transmitted frames to the peer and return its events.
    fn deliver(peer: &mut Link, from: &[LinkEvent], now: Duration) -> Vec<LinkEvent> {
        let mut all = Vec::new();
        for f in transmits(from) {
            all.extend(peer.receive_bytes(&f, now));
        }
        all
    }

    fn connected_pair() -> (Link, Link, Duration) {
        connected_pair_with(cfg())
    }

    fn connected_pair_with(cfg: LinkConfig) -> (Link, Link, Duration) {
        let (la, ra) = calls("N0CALL-1", "N0CALL-2");
        let mut a = Link::new(cfg.clone(), la, ra);
        let (lb, rb) = calls("N0CALL-2", "N0CALL-1");
        let mut b = Link::new(cfg, lb, rb);
        let now = ms(10);
        let ev = a.connect(now).unwrap();
        let evb = deliver(&mut b, &ev, now);
        assert!(
            has(&evb, LinkEvent::Connected),
            "B did not connect: {evb:?}"
        );
        let eva = deliver(&mut a, &evb, now);
        assert!(
            has(&eva, LinkEvent::Connected),
            "A did not connect: {eva:?}"
        );
        (a, b, now)
    }

    #[test]
    fn connect_uses_sabme_and_ua() {
        let mut a = link("N0CALL-1", "N0CALL-2");
        let mut b = link("N0CALL-2", "N0CALL-1");
        let now = ms(1);
        let ev = a.connect(now).unwrap();
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let f = ParsedFrame::parse(&frames[0], 8).unwrap();
        assert_eq!(f.ftype, FrameType::Sabme);
        assert_eq!(f.command, Some(true));

        let evb = b.receive_bytes(&frames[0], now);
        assert_eq!(b.state(), LinkState::Connected);
        let ua = transmits(&evb);
        assert_eq!(ua.len(), 1);
        let ua = ParsedFrame::parse(&ua[0], 128).unwrap();
        assert_eq!(ua.ftype, FrameType::Ua);
        assert_eq!(ua.command, Some(false));

        let eva = a.receive_bytes(&transmits(&evb)[0], now);
        assert!(has(&eva, LinkEvent::Connected));
        assert_eq!(a.state(), LinkState::Connected);
    }

    #[test]
    fn modulo_8_connect_and_data() {
        let mut cfg = cfg();
        cfg.modulo = 8;
        let (la, ra) = calls("N0CALL-1", "N0CALL-2");
        let mut a = Link::new(cfg.clone(), la, ra);
        let (lb, rb) = calls("N0CALL-2", "N0CALL-1");
        let mut b = Link::new(cfg, lb, rb);
        let now = ms(1);
        let ev = a.connect(now).unwrap();
        let f = ParsedFrame::parse(&transmits(&ev)[0], 8).unwrap();
        assert_eq!(f.ftype, FrameType::Sabm);
        let evb = deliver(&mut b, &ev, now);
        let eva = deliver(&mut a, &evb, now);
        assert!(has(&eva, LinkEvent::Connected));

        let ev = a.send_data(b"hello", now).unwrap();
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let f = ParsedFrame::parse(&frames[0], 8).unwrap();
        assert_eq!(f.ftype, FrameType::I);
        assert_eq!(f.ns, Some(0));
        let evb = b.receive_bytes(&frames[0], now);
        assert!(has(
            &evb,
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"hello".to_vec()
            }
        ));
        // Delayed ack after T2.
        let ack = b.poll(now + Duration::from_millis(60));
        let rr = transmits(&ack);
        assert_eq!(rr.len(), 1);
        let rr = ParsedFrame::parse(&rr[0], 8).unwrap();
        assert_eq!(rr.ftype, FrameType::Rr);
        assert_eq!(rr.nr, Some(1));
        let eva = a.receive_bytes(&transmits(&ack)[0], now + Duration::from_millis(60));
        assert!(eva.is_empty());
        assert_eq!(a.outstanding(), 0);
        assert_eq!(a.sequences().0, 1);
    }

    #[test]
    fn window_limits_unacked_frames() {
        let (mut a, mut b, now) = connected_pair();
        // paclen 64 and window 4: five segments fill the window and leave one
        // queued.
        let big = vec![b'x'; 64 * 5];
        let ev = a.send_data(&big, now).unwrap();
        assert_eq!(transmits(&ev).len(), 4, "window 4 outstanding");
        assert_eq!(a.outstanding(), 4);
        assert_eq!(a.queued(), 1);

        // The peer receives all four and acks; that opens the window, so the
        // fifth segment goes out immediately.
        let evb = deliver(&mut b, &ev, now);
        assert_eq!(
            evb.iter()
                .filter(|e| matches!(e, LinkEvent::Data { .. }))
                .count(),
            4
        );
        let ack = b.poll(now + Duration::from_millis(60));
        let eva = a.receive_bytes(&transmits(&ack)[0], now + Duration::from_millis(60));
        assert_eq!(a.outstanding(), 1);
        assert_eq!(a.queued(), 0);
        assert_eq!(transmits(&eva).len(), 1, "fifth segment released");
    }

    #[test]
    fn t1_retransmits_then_times_out() {
        let (mut a, _b, now) = connected_pair();
        let mut cfg = a.cfg.clone();
        cfg.t1 = Duration::from_millis(100);
        a.cfg = cfg;
        let ev = a.send_data(b"lost", now).unwrap();
        let first = transmits(&ev).remove(0);
        assert_eq!(a.outstanding(), 1);

        let retry = a.poll(now + Duration::from_millis(101));
        let frames = transmits(&retry);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0], first, "retransmission is identical");

        // Retries 2 and 3 are still within N2=3; the fourth expiry disconnects.
        let _ = a.poll(now + Duration::from_millis(201));
        let _ = a.poll(now + Duration::from_millis(301));
        assert_eq!(a.state(), LinkState::TimerRecovery);
        let end = a.poll(now + Duration::from_millis(401));
        assert!(has(
            &end,
            LinkEvent::Disconnected(DisconnectReason::Timeout)
        ));
        assert_eq!(a.state(), LinkState::Disconnected);
    }

    #[test]
    fn disconnect_exchange() {
        let (mut a, mut b, now) = connected_pair();
        let ev = a.disconnect(now).unwrap();
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        assert_eq!(
            ParsedFrame::parse(&frames[0], 128).unwrap().ftype,
            FrameType::Disc
        );
        assert_eq!(a.state(), LinkState::AwaitingRelease);

        let evb = b.receive_bytes(&frames[0], now);
        assert!(has(
            &evb,
            LinkEvent::Disconnected(DisconnectReason::PeerRequest)
        ));
        let ua = transmits(&evb);
        assert_eq!(
            ParsedFrame::parse(&ua[0], 128).unwrap().ftype,
            FrameType::Ua
        );

        let eva = a.receive_bytes(&ua[0], now);
        assert!(has(
            &eva,
            LinkEvent::Disconnected(DisconnectReason::LocalRequest)
        ));
        assert_eq!(a.state(), LinkState::Disconnected);
    }

    #[test]
    fn sabme_frmr_falls_back_to_sabm() {
        let mut a = link("N0CALL-1", "N0CALL-2");
        let mut b = link("N0CALL-2", "N0CALL-1");
        let now = ms(1);
        let ev = a.connect(now).unwrap();
        // A v2.0 station rejects SABME with FRMR.
        let frmr = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &[0x87],
            None,
            &[0x6F, 0, 0, 0],
            false,
        );
        let eva = a.receive_bytes(&frmr, now);
        let frames = transmits(&eva);
        assert_eq!(frames.len(), 1);
        let retry = ParsedFrame::parse(&frames[0], 8).unwrap();
        assert_eq!(retry.ftype, FrameType::Sabm);
        assert_eq!(a.state(), LinkState::AwaitingConnection);
        assert_eq!(a.modulo(), 8);

        // The v2.0 station accepts now.
        let evb = b.receive_bytes(&frames[0], now);
        let eva = a.receive_bytes(&transmits(&evb)[0], now);
        assert!(has(&eva, LinkEvent::Connected));
        assert_eq!(a.modulo(), 8);

        let _ = ev;
    }

    #[test]
    fn sabme_dm_falls_back_to_sabm() {
        let mut a = link("N0CALL-1", "N0CALL-2");
        let now = ms(1);
        let _ = a.connect(now).unwrap();
        let dm = ax25::build_frame(("N0CALL", 2), ("N0CALL", 1), &[], &[0x0F], None, &[], false);
        let ev = a.receive_bytes(&dm, now);
        let f = ParsedFrame::parse(&transmits(&ev)[0], 8).unwrap();
        assert_eq!(f.ftype, FrameType::Sabm);
        assert_eq!(a.state(), LinkState::AwaitingConnection);
    }

    #[test]
    fn unanswered_sabme_falls_back_then_times_out() {
        let mut a = link("N0CALL-1", "N0CALL-2");
        let now = ms(1);
        let _ = a.connect(now).unwrap();
        let mut kinds = Vec::new();
        for i in 1..=8u64 {
            let ev = a.poll(now + Duration::from_millis(100 * i + 1));
            for f in transmits(&ev) {
                kinds.push(ParsedFrame::parse(&f, 8).unwrap().ftype);
            }
        }
        assert!(kinds.contains(&FrameType::Sabme));
        assert!(kinds.contains(&FrameType::Sabm));
        assert_eq!(a.state(), LinkState::Disconnected);
    }

    #[test]
    fn out_of_order_frame_triggers_one_rej() {
        let (mut a, mut b, now) = connected_pair();
        // Get sender to N(S)=1 without delivering the first frame to B.
        let ev = a.send_data(b"one", now).unwrap();
        let first = transmits(&ev).remove(0);
        let ev = a.send_data(b"two", now).unwrap();
        let second = transmits(&ev).remove(0);
        assert_eq!(ParsedFrame::parse(&second, 128).unwrap().ns, Some(1));

        let evb = b.receive_bytes(&second, now);
        let rej: Vec<_> = transmits(&evb)
            .into_iter()
            .map(|f| ParsedFrame::parse(&f, 128).unwrap())
            .collect();
        assert_eq!(rej.len(), 1, "REJ is sent once per burst");
        assert_eq!(rej[0].ftype, FrameType::Rej);
        assert_eq!(rej[0].nr, Some(0));

        // Duplicate of N(S)=0 is delivered once and acknowledged.
        let evb = b.receive_bytes(&first, now);
        assert!(has(
            &evb,
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"one".to_vec()
            }
        ));
        let evb = b.receive_bytes(&first, now);
        assert!(
            !evb.iter().any(|e| matches!(e, LinkEvent::Data { .. })),
            "duplicate must not be delivered twice"
        );
    }

    #[test]
    fn rnr_pauses_window_and_rr_resumes() {
        let (mut a, mut b, now) = connected_pair();
        let _ = a.send_data(b"first", now).unwrap();
        let rnr = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &s_control(128, FrameType::Rnr, 0, false),
            None,
            &[],
            true,
        );
        a.receive_bytes(&rnr, now);
        let ev = a.send_data(b"second", now).unwrap();
        assert!(transmits(&ev).is_empty(), "RNR must stop transmission");

        let rr = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &s_control(128, FrameType::Rr, 0, false),
            None,
            &[],
            true,
        );
        let ev = a.receive_bytes(&rr, now);
        assert_eq!(transmits(&ev).len(), 1, "RR resumes transmission");
        let _ = &mut b;
    }

    #[test]
    fn t3_poll_and_answer() {
        let (mut a, mut b, now) = connected_pair();
        // Bring the inactivity deadline forward.
        a.t3 = Some(now + Duration::from_millis(100));
        let ev = a.poll(now + Duration::from_millis(101));
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let rr = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(rr.ftype, FrameType::Rr);
        assert!(rr.pf);
        assert!(rr.command == Some(true));

        let evb = b.receive_bytes(&frames[0], now + Duration::from_millis(101));
        let answer = transmits(&evb);
        assert_eq!(answer.len(), 1);
        let final_rr = ParsedFrame::parse(&answer[0], 128).unwrap();
        assert_eq!(final_rr.ftype, FrameType::Rr);
        assert!(final_rr.pf);
        assert_eq!(final_rr.nr, Some(0));
        assert_eq!(final_rr.command, Some(false));

        let eva = a.receive_bytes(&answer[0], now + Duration::from_millis(110));
        // The final RR clears the enquiry and restarts T3; no further
        // response is required.
        assert!(transmits(&eva).is_empty());
        assert!(!a.enquiry);
        assert!(a.t1.is_none());
    }

    #[test]
    fn invalid_nr_generates_frmr_when_enabled() {
        let (mut a, _b, now) = connected_pair();
        a.cfg.generate_frmr = true;
        // N(R)=5 is beyond V(S)=0.
        let bad = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &s_control(128, FrameType::Rr, 5, false),
            None,
            &[],
            true,
        );
        let ev = a.receive_bytes(&bad, now);
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let f = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(f.ftype, FrameType::Frmr);
        assert_eq!(f.command, Some(false));
        assert_eq!(f.info.last(), Some(&FRMR_NR_INVALID));
    }

    #[test]
    fn extended_control_field_round_trip() {
        let nr = 100;
        let ns = 77;
        let ctrl = i_control(128, nr, ns, true);
        assert_eq!(ctrl, vec![ns << 1, (nr << 1) | 1]);
        let frame = ax25::build_frame(
            ("N0CALL-2", 7),
            ("N0CALL-1", 3),
            &[],
            &ctrl,
            Some(0xF0),
            b"payload",
            true,
        );
        let p = ParsedFrame::parse(&frame, 128).unwrap();
        assert_eq!(p.ftype, FrameType::I);
        assert_eq!(p.ns, Some(ns));
        assert_eq!(p.nr, Some(nr));
        assert!(p.pf);
        assert_eq!(p.pid, Some(0xF0));
        assert_eq!(p.info, b"payload");

        // The same bytes read as modulo 8 are a different, shorter frame.
        let p8 = ParsedFrame::parse(&frame, 8).unwrap();
        assert_eq!(p8.ftype, FrameType::I);
        assert_eq!(p8.ns, Some(77 & 0x07)); // low three bits of N(S)
        assert_eq!(p8.pid, Some((nr << 1) | 1));
    }

    #[test]
    fn supervisory_control_field_round_trip() {
        for modulo in [8u8, 128] {
            for ftype in [
                FrameType::Rr,
                FrameType::Rnr,
                FrameType::Rej,
                FrameType::Srej,
            ] {
                let ctrl = s_control(modulo, ftype, 3, true);
                let frame =
                    ax25::build_frame(("N0CALL", 2), ("N0CALL", 1), &[], &ctrl, None, &[], false);
                let p = ParsedFrame::parse(&frame, modulo).unwrap();
                assert_eq!(p.ftype, ftype, "modulo {modulo}");
                assert_eq!(p.nr, Some(3), "modulo {modulo}");
                assert!(p.pf);
            }
        }
    }

    #[test]
    fn test_frame_is_echoed() {
        let (mut a, _b, now) = connected_pair();
        let test = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &[u_control(FrameType::Test, true)],
            None,
            b"probe",
            true,
        );
        let ev = a.receive_bytes(&test, now);
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let p = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(p.ftype, FrameType::Test);
        assert_eq!(p.info, b"probe");
        assert!(p.pf);
        assert_eq!(p.command, Some(false));
    }

    #[test]
    fn long_transfer_wraps_sequence_numbers() {
        for modulo in [8u8, 128] {
            let mut c = cfg();
            c.modulo = modulo;
            c.paclen = 1; // one information byte per I frame
            c.window = 4;
            let (mut a, mut b, now) = connected_pair_with(c);
            b.cfg.t2 = Duration::from_millis(1);

            let data: Vec<u8> = (0..400u32).map(|i| (i % 251) as u8).collect();
            let mut pending = transmits(&a.send_data(&data, now).unwrap());
            let mut delivered = Vec::new();
            let mut t = now;

            for _ in 0..10_000 {
                for frame in pending.drain(..) {
                    for event in b.receive_bytes(&frame, t) {
                        match event {
                            LinkEvent::Data { data, .. } => delivered.extend(data),
                            LinkEvent::Transmit(_) => {}
                            other => panic!("unexpected event in steady state: {other:?}"),
                        }
                    }
                }
                // Delayed acknowledgement from B, then any newly released
                // window space from A.
                let ack = b.poll(t + Duration::from_millis(1));
                for frame in transmits(&ack) {
                    let events = a.receive_bytes(&frame, t + Duration::from_millis(1));
                    pending.extend(transmits(&events));
                }
                t += Duration::from_millis(2);
                if delivered.len() >= data.len() {
                    break;
                }
            }
            assert_eq!(delivered.len(), data.len(), "modulo {modulo}");
            assert_eq!(delivered, data, "modulo {modulo}: order preserved");
            assert_eq!(a.state(), LinkState::Connected);
            assert_eq!(b.state(), LinkState::Connected);
        }
    }

    #[test]
    fn unsolicited_final_response_does_not_stop_retransmission_timer() {
        let (mut a, _b, now) = connected_pair();
        let _ = a.send_data(b"pending", now).unwrap();
        a.retries = 2;
        let t1_before = a.t1.expect("T1 armed with unacked frame");
        let ui = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &[u_control(FrameType::Ui, true)],
            Some(PID_NO_LAYER_3),
            &[],
            false,
        );
        let _ = a.receive_bytes(&ui, now);
        assert_eq!(a.t1, Some(t1_before), "T1 must not stop without enquiry");
        assert_eq!(a.retries, 2);
    }

    #[test]
    fn duplicate_ack_does_not_reset_retry_count_or_t1() {
        let (mut a, _b, now) = connected_pair();
        let _ = a.send_data(b"pending", now).unwrap();
        a.retries = 2;
        let t1_before = a.t1.expect("T1 armed");
        let rr = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &s_control(128, FrameType::Rr, 0, false),
            None,
            &[],
            true,
        );
        let _ = a.receive_bytes(&rr, now);
        assert_eq!(a.retries, 2);
        assert_eq!(a.t1, Some(t1_before));
    }

    #[test]
    fn xid_modulo_switch_requires_zero_sequence_numbers() {
        let (mut a, _b, _now) = connected_pair();
        a.vs = 100;
        a.va = 100;
        a.vr = 0;
        assert!(a.unacked.is_empty());
        let params = XidParams {
            full_duplex: None,
            srej: None,
            modulo: Some(8),
            paclen: None,
            window: None,
            t1_ms: None,
            n2: None,
        };
        a.apply_xid(&params);
        assert_eq!(a.modulo, 128, "modulo must not change mid-sequence");
    }

    #[test]
    fn unsolicited_xid_response_is_ignored_and_offers_are_clamped() {
        let (mut a, _b, now) = connected_pair();
        let malicious = XidParams {
            full_duplex: Some(false),
            srej: Some(SrejLevel::Multi),
            modulo: Some(128),
            paclen: Some(1024),
            window: Some(100),
            t1_ms: Some(1),
            n2: Some(9),
        };
        let response = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &[u_control(FrameType::Xid, true)],
            None,
            &xid_encode(&malicious, false),
            false,
        );
        let _ = a.receive_bytes(&response, now);
        assert!(!a.xid_done, "unsolicited response must not apply");
        assert_eq!(a.window(), 4);
        assert_eq!(a.cfg.paclen, 64);
        assert!(!a.cfg.multi_srej);
        assert_eq!(a.cfg.t1, Duration::from_millis(100));

        // A response to our pending command is clamped to local bounds.
        a.xid_pending = true;
        let _ = a.receive_bytes(&response, now);
        assert!(a.xid_done);
        assert_eq!(a.window(), 4);
        assert_eq!(a.cfg.paclen, 64);
        assert!(!a.cfg.multi_srej);
    }

    #[test]
    fn passive_sabme_unexpected_ua_reconnects_with_sabme() {
        let mut b = link("N0CALL-2", "N0CALL-1");
        let now = ms(1);
        let sabme = ax25::build_frame(
            ("N0CALL", 1),
            ("N0CALL", 2),
            &[],
            &[u_control(FrameType::Sabme, true)],
            None,
            &[],
            true,
        );
        let _ = b.receive_bytes(&sabme, now);
        assert_eq!(b.state(), LinkState::Connected);
        assert_eq!(b.modulo, 128);
        let ua = ax25::build_frame(
            ("N0CALL", 1),
            ("N0CALL", 2),
            &[],
            &[u_control(FrameType::Ua, true)],
            None,
            &[],
            false,
        );
        let ev = b.receive_bytes(&ua, now);
        let frames = transmits(&ev);
        assert!(!frames.is_empty());
        let f = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(f.ftype, FrameType::Sabme);
        assert_eq!(b.modulo, 128);
    }

    #[test]
    fn xid_command_gets_a_parameter_response() {
        let (mut a, _b, now) = connected_pair();
        let xid = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &[u_control(FrameType::Xid, true)],
            None,
            &[],
            true,
        );
        let ev = a.receive_bytes(&xid, now);
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let p = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(p.ftype, FrameType::Xid);
        assert!(p.pf);
        assert_eq!(p.command, Some(false));
        let params = xid_parse(&p.info).expect("response has an XID information field");
        assert_eq!(params.modulo, Some(128));
        assert_eq!(params.window, Some(4));
        assert_eq!(params.paclen, Some(64));
        assert_eq!(params.srej, Some(SrejLevel::Single));
        assert_eq!(a.state(), LinkState::Connected);
    }

    #[test]
    fn xid_information_field_round_trips() {
        let params = XidParams {
            full_duplex: Some(false),
            srej: Some(SrejLevel::Multi),
            modulo: Some(128),
            paclen: Some(512),
            window: Some(16),
            t1_ms: Some(4096),
            n2: Some(7),
        };
        let info = xid_encode(&params, true);
        let parsed = xid_parse(&info).expect("encoded XID parses");
        assert_eq!(parsed.full_duplex, params.full_duplex);
        assert_eq!(parsed.srej, params.srej);
        assert_eq!(parsed.modulo, params.modulo);
        assert_eq!(parsed.paclen, params.paclen);
        assert_eq!(parsed.window, params.window);
        assert_eq!(parsed.t1_ms, params.t1_ms);
        assert_eq!(parsed.n2, params.n2);
        assert_eq!(info[0], XID_FI);
        assert_eq!(info[1], XID_GI);
        assert_eq!(
            u16::from_be_bytes([info[2], info[3]]) as usize,
            info.len() - 4
        );
    }

    #[test]
    fn xid_command_negotiates_and_applies_parameters() {
        let mut c = cfg();
        c.multi_srej = true;
        let (mut a, _b, now) = connected_pair_with(c);
        // The peer offers a smaller window and N1, a longer T1, more
        // retries, and multi-SREJ.
        let offer = XidParams {
            full_duplex: Some(true),
            srej: Some(SrejLevel::Multi),
            modulo: Some(128),
            paclen: Some(32),
            window: Some(2),
            t1_ms: Some(250),
            n2: Some(5),
        };
        let xid = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &[u_control(FrameType::Xid, true)],
            None,
            &xid_encode(&offer, true),
            true,
        );
        let ev = a.receive_bytes(&xid, now);
        let frames = transmits(&ev);
        assert_eq!(frames.len(), 1);
        let p = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(p.ftype, FrameType::Xid);
        assert_eq!(p.command, Some(false));
        let agreed = xid_parse(&p.info).expect("response parses");
        assert_eq!(agreed.modulo, Some(128));
        assert_eq!(agreed.window, Some(2));
        assert_eq!(agreed.paclen, Some(32));
        assert_eq!(agreed.t1_ms, Some(250));
        assert_eq!(agreed.n2, Some(5));
        assert_eq!(agreed.srej, Some(SrejLevel::Multi));
        assert!(!agreed.full_duplex.unwrap());

        assert_eq!(a.window(), 2);
        assert_eq!(a.cfg.paclen, 32);
        assert_eq!(a.cfg.n2, 5);
        assert_eq!(a.cfg.t1, Duration::from_millis(250));
        assert_eq!(a.srej_level, SrejLevel::Multi);
        assert!(a.xid_done);
    }

    #[test]
    fn xid_is_initiated_after_connect_and_response_is_applied() {
        let mut c = cfg();
        c.window = 3;
        c.paclen = 48;
        c.n2 = 4;
        c.t1 = Duration::from_millis(200);
        c.negotiate_xid = true;
        c.multi_srej = true;
        let (mut a, mut b, now) = connected_pair_with(c);

        // Both ends sent an XID command as part of the handshake.  Deliver
        // A's unanswered command to B and B's response back to A.
        let a_xid: Vec<Vec<u8>> = a
            .poll(now)
            .into_iter()
            .filter_map(|e| match e {
                LinkEvent::Transmit(f) => Some(f),
                _ => None,
            })
            .collect();
        assert!(a_xid.is_empty(), "no timer action expected yet");

        // Re-run just the XID exchange explicitly: A's command was emitted
        // during connect and is available from a fresh command send.
        let mut events = Vec::new();
        a.send_xid(&mut events);
        let frames = transmits(&events);
        assert_eq!(frames.len(), 1);
        let cmd = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(cmd.ftype, FrameType::Xid);
        assert_eq!(cmd.command, Some(true));
        let offered = xid_parse(&cmd.info).unwrap();
        assert_eq!(offered.window, Some(3));
        assert_eq!(offered.paclen, Some(48));
        assert_eq!(offered.srej, Some(SrejLevel::Multi));

        let b_events = deliver(&mut b, &events, now);
        let response = transmits(&b_events);
        assert_eq!(response.len(), 1);
        let resp = ParsedFrame::parse(&response[0], 128).unwrap();
        assert_eq!(resp.ftype, FrameType::Xid);
        assert_eq!(resp.command, Some(false));
        let agreed = xid_parse(&resp.info).unwrap();
        assert_eq!(agreed.window, Some(3));
        assert_eq!(agreed.paclen, Some(48));

        let a_events = deliver(&mut a, &b_events, now);
        assert!(transmits(&a_events).is_empty(), "response needs no reply");
        assert!(a.xid_done);
        assert_eq!(a.window(), 3);
        assert_eq!(a.cfg.paclen, 48);
    }

    #[test]
    fn multi_srej_lists_and_resends_every_missing_frame() {
        let mut c = cfg();
        c.window = 4;
        c.paclen = 1;
        c.multi_srej = true;
        let (mut a, mut b, now) = connected_pair_with(c);

        let sent = transmits(&a.send_data(b"abcd", now).unwrap());
        assert_eq!(sent.len(), 4);
        let frame: Vec<ParsedFrame> = sent
            .iter()
            .map(|f| ParsedFrame::parse(f, 128).unwrap())
            .collect();
        assert_eq!(frame[0].ns, Some(0));

        // Frame 0 arrives; frames 2 and 3 arrive out of order.
        assert!(has(
            &b.receive_bytes(&sent[0], now),
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"a".to_vec()
            }
        ));
        let srej1 = transmits(&b.receive_bytes(&sent[2], now));
        assert_eq!(srej1.len(), 1);
        let p1 = ParsedFrame::parse(&srej1[0], 128).unwrap();
        assert_eq!(p1.ftype, FrameType::Srej);
        assert_eq!(p1.nr, Some(1));
        assert_eq!(p1.info, vec![2 << 1]);

        let srej2 = transmits(&b.receive_bytes(&sent[3], now));
        assert_eq!(srej2.len(), 1);
        let p2 = ParsedFrame::parse(&srej2[0], 128).unwrap();
        assert_eq!(p2.ftype, FrameType::Srej);
        assert_eq!(p2.nr, Some(1));
        assert_eq!(p2.info, vec![2 << 1, 3 << 1]);

        // The sender resends N(S)=1, 2, 3 in response to the multi-SREJ.
        let resend = transmits(&a.receive_bytes(&srej2[0], now));
        let seqs: Vec<u8> = resend
            .iter()
            .map(|f| ParsedFrame::parse(f, 128).unwrap().ns.unwrap())
            .collect();
        assert_eq!(seqs, vec![1, 2, 3]);

        // Frame 1 arrives and closes the first gap; the retransmissions then
        // deliver 2 and 3 in order (the repeat of 1 is a duplicate).  Frame 0
        // was delivered above.
        let mut delivered = vec![b'a'];
        for f in std::iter::once(&sent[1]).chain(resend.iter()) {
            for event in b.receive_bytes(f, now) {
                if let LinkEvent::Data { data, .. } = event {
                    delivered.extend(data);
                }
            }
        }
        assert_eq!(delivered, b"abcd");
        assert_eq!(b.sequences().2, 4);
    }

    #[test]
    fn own_transmissions_are_ignored_by_other_links() {
        // A frame whose source is another registered station is still routed
        // by Station, not by this link; this link ignores mismatched calls.
        let (mut a, _b, now) = connected_pair();
        let own = ax25::build_frame(
            ("N0CALL", 1),
            ("N0CALL", 9),
            &[],
            &s_control(128, FrameType::Rr, 0, false),
            None,
            &[],
            true,
        );
        assert!(a.receive_bytes(&own, now).is_empty());
    }

    #[test]
    fn frames_for_other_stations_are_ignored() {
        let (mut a, _b, now) = connected_pair();
        let other = ax25::build_frame(
            ("N0CALL-9", 0),
            ("N0CALL", 1),
            &[],
            &s_control(128, FrameType::Rr, 0, false),
            None,
            &[],
            true,
        );
        assert!(a.receive_bytes(&other, now).is_empty());
    }

    #[test]
    fn digipeater_path_is_encoded() {
        let (local, remote) = calls("N0CALL-1", "N0CALL-2");
        let mut a = Link::new(cfg(), local, remote);
        a.set_via(vec![
            (Callsign::parse("WIDE1-1").unwrap(), false),
            (Callsign::parse("WIDE2-1").unwrap(), true),
        ]);
        let now = ms(1);
        let ev = a.connect(now).unwrap();
        let p = ParsedFrame::parse(&transmits(&ev)[0], 8).unwrap();
        assert_eq!(p.digipeaters.len(), 2);
        assert_eq!(p.digipeaters[0].call, "WIDE1");
        assert_eq!(p.digipeaters[1].call, "WIDE2");
        assert!(p.digipeaters[1].c_bit);
    }

    #[test]
    fn t1_pause_and_resume() {
        let mut a = link("N0CALL-1", "N0CALL-2");
        let now = ms(1);
        let _ = a.connect(now).unwrap();
        let deadline = now + Duration::from_millis(100);
        assert_eq!(a.t1, Some(deadline));
        // Pause at 40 ms: 60 ms remain.
        a.set_channel_busy(true, now + Duration::from_millis(40));
        assert_eq!(a.t1, None);
        assert!(a.poll(now + Duration::from_millis(500)).is_empty());
        a.set_channel_busy(false, now + Duration::from_millis(500));
        assert_eq!(a.t1, Some(now + Duration::from_millis(560)));
        assert!(a.poll(now + Duration::from_millis(559)).is_empty());
        let ev = a.poll(now + Duration::from_millis(561));
        assert!(!transmits(&ev).is_empty());
    }

    #[test]
    fn new_data_does_not_restart_a_paused_t1() {
        let (mut a, _b, now) = connected_pair();
        a.cfg.t1 = Duration::from_millis(100);
        let _ = a.send_data(b"one", now).unwrap(); // arms T1 at now+100
        a.set_channel_busy(true, now + Duration::from_millis(40));
        assert!(a.t1.is_none() && a.t1_paused.is_some());

        // A second frame fits in the window, but it must not restart T1 while
        // the channel is busy.
        let _ = a
            .send_data(b"two", now + Duration::from_millis(41))
            .unwrap();
        assert!(a.t1.is_none(), "T1 restarted despite busy channel");
        assert!(a.t1_paused.is_some());

        a.set_channel_busy(false, now + Duration::from_millis(500));
        assert_eq!(a.t1, Some(now + Duration::from_millis(560)));
    }

    #[test]
    fn delayed_ack_is_a_response_and_later_data_does_not_extend_t2() {
        let (mut a, mut b, now) = connected_pair();
        let ev = a.send_data(b"one", now).unwrap();
        let evb = deliver(&mut b, &ev, now);
        assert!(has(
            &evb,
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"one".to_vec()
            }
        ));
        assert_eq!(b.t2, Some(now + Duration::from_millis(50)));

        let later = now + Duration::from_millis(20);
        let ev2 = a.send_data(b"two", later).unwrap();
        let evb2 = deliver(&mut b, &ev2, later);
        assert!(has(
            &evb2,
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"two".to_vec()
            }
        ));
        assert_eq!(
            b.t2,
            Some(now + Duration::from_millis(50)),
            "a second in-order frame must not restart the pending T2"
        );

        let ack = b.poll(now + Duration::from_millis(50));
        let frames = transmits(&ack);
        assert_eq!(frames.len(), 1);
        let rr = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(rr.ftype, FrameType::Rr);
        assert!(!rr.pf);
        assert_eq!(rr.command, Some(false), "delayed ACK is a response");
    }

    #[test]
    fn poll_while_local_busy_answers_rnr() {
        let (mut a, mut b, now) = connected_pair();
        b.set_local_busy(true);
        let mut ev = Vec::new();
        a.send_supervisory(FrameType::Rr, true, false, &mut ev);
        let evb = deliver(&mut b, &ev, now);
        let frames = transmits(&evb);
        assert_eq!(frames.len(), 1);
        let answer = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(answer.ftype, FrameType::Rnr);
        assert!(answer.pf);
        assert_eq!(answer.command, Some(false));
    }

    #[test]
    fn out_of_window_i_frame_is_discarded_without_reject() {
        let (_a, mut b, now) = connected_pair();
        let frame = ax25::build_frame(
            ("N0CALL", 1),
            ("N0CALL", 2),
            &[],
            &i_control(128, 0, 6, false),
            Some(PID_NO_LAYER_3),
            b"outside window",
            true,
        );
        let ev = b.receive_bytes(&frame, now);
        assert!(!ev.iter().any(|e| matches!(e, LinkEvent::Transmit(_))));
        assert!(!has(
            &ev,
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"outside window".to_vec()
            }
        ));
        assert_eq!(b.vr, 0);
        assert_eq!(b.state(), LinkState::Connected);
    }

    #[test]
    fn rej_without_outstanding_frames_does_not_enter_recovery() {
        let (mut a, _b, now) = connected_pair();
        let rej = ax25::build_frame(
            ("N0CALL", 2),
            ("N0CALL", 1),
            &[],
            &s_control(128, FrameType::Rej, 0, false),
            None,
            &[],
            false,
        );
        let ev = a.receive_bytes(&rej, now);
        assert!(transmits(&ev).is_empty());
        assert_eq!(a.state(), LinkState::Connected);
        assert!(a.t1.is_none(), "spurious REJ must not start T1 recovery");
    }

    #[test]
    fn local_busy_sends_rnr() {
        let (mut a, mut b, now) = connected_pair();
        b.set_local_busy(true);
        let ev = a.send_data(b"data", now).unwrap();
        let evb = deliver(&mut b, &ev, now);
        assert!(has(
            &evb,
            LinkEvent::Data {
                pid: PID_NO_LAYER_3,
                data: b"data".to_vec()
            }
        ));
        let frames = transmits(&evb);
        assert_eq!(frames.len(), 1);
        let p = ParsedFrame::parse(&frames[0], 128).unwrap();
        assert_eq!(p.ftype, FrameType::Rnr);
    }
}
