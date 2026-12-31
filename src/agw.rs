//! AGWPE ("AGW") TCP protocol framing.
//!
//! The AGWPE protocol uses a fixed 36-byte header followed by a
//! length-delimited payload.  It is the interface Xastir, YAAC, UI-View and
//! other packet applications use to drive a TNC, including connected-mode
//! AX.25.  Unlike KISS, the TNC owns the link layer, so this module is paired
//! with [`crate::link`] in the server layer.
//!
//! Header layout (little-endian, 36 bytes):
//!
//! ```text
//!  0      port number
//!  1..4   reserved
//!  4      message kind (an ASCII letter)
//!  5      reserved
//!  6      PID (connected data and raw/UI send)
//!  7      reserved
//!  8..18  from callsign, NUL padded
//! 18..28  to callsign, NUL padded
//! 28..32  payload length, u32 little-endian
//! 32..36  user reserved
//! ```
//!
//! This module only encodes and decodes messages; it does not interpret the
//! protocol.

/// Size of the fixed AGW header.
pub const AGW_HEADER_LEN: usize = 36;

/// Reasonable upper bound on an AGW payload.  AX.25 information fields are
/// far smaller; this only exists to reject desynchronised streams.
pub const AGW_MAX_DATA: usize = 1 << 20;

// Message kinds used by clients and servers.  (Lower case and upper case are
// distinct in this protocol.)
pub const AGW_VERSION_REQ: u8 = b'R';
pub const AGW_PORT_REQ: u8 = b'G';
pub const AGW_PORT_CAPS_REQ: u8 = b'g';
pub const AGW_RAW_TOGGLE: u8 = b'k';
pub const AGW_MONITOR_TOGGLE: u8 = b'm';
pub const AGW_RAW_XMIT: u8 = b'K';
pub const AGW_UNPROTO_XMIT: u8 = b'M';
pub const AGW_VIA_XMIT: u8 = b'V';
pub const AGW_REGISTER: u8 = b'X';
pub const AGW_UNREGISTER: u8 = b'x';
pub const AGW_CONNECT: u8 = b'C';
pub const AGW_CONNECT_VIA: u8 = b'v';
pub const AGW_CONNECT_PID: u8 = b'c';
pub const AGW_SEND_CONNECTED: u8 = b'D';
pub const AGW_DISCONNECT: u8 = b'd';
pub const AGW_OUTSTANDING_PORT: u8 = b'y';
pub const AGW_OUTSTANDING_CALL: u8 = b'Y';
pub const AGW_LOGIN: u8 = b'P';
/// Ask for the stations heard since the TNC started.
pub const AGW_HEARD: u8 = b'H';

pub const AGW_RAW_RX: u8 = b'K';
pub const AGW_MONITOR_RX: u8 = b'T';
pub const AGW_CONNECTED: u8 = b'C';
pub const AGW_DISCONNECTED: u8 = b'd';
pub const AGW_RX_DATA: u8 = b'D';

/// The fixed part of an AGW message.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgwHeader {
    pub port: u8,
    pub kind: u8,
    pub pid: u8,
    pub from: String,
    pub to: String,
    pub user: u32,
}

/// One AGW message: header plus payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgwMessage {
    pub header: AgwHeader,
    pub data: Vec<u8>,
}

impl AgwMessage {
    pub fn new(kind: u8, port: u8, from: &str, to: &str, pid: u8, data: Vec<u8>) -> Self {
        Self {
            header: AgwHeader {
                port,
                kind,
                pid,
                from: from.to_string(),
                to: to.to_string(),
                user: 0,
            },
            data,
        }
    }

    /// Serialise the header and payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![0u8; AGW_HEADER_LEN];
        out[0] = self.header.port;
        out[4] = self.header.kind;
        out[6] = self.header.pid;
        write_call(&mut out[8..18], &self.header.from);
        write_call(&mut out[18..28], &self.header.to);
        out[28..32].copy_from_slice(&(self.data.len() as u32).to_le_bytes());
        out[32..36].copy_from_slice(&self.header.user.to_le_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    pub fn kind(&self) -> u8 {
        self.header.kind
    }

    pub fn from_call(&self) -> &str {
        &self.header.from
    }

    pub fn to_call(&self) -> &str {
        &self.header.to
    }
}

fn write_call(dst: &mut [u8], call: &str) {
    dst.fill(0);
    for (d, s) in dst.iter_mut().zip(call.bytes()) {
        *d = s;
    }
}

fn read_call(src: &[u8]) -> String {
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    String::from_utf8_lossy(&src[..end]).trim_end().to_string()
}

/// Incremental AGW message decoder.
#[derive(Clone, Debug, Default)]
pub struct AgwDecoder {
    buf: Vec<u8>,
}

impl AgwDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.buf.clear();
    }

    /// Decode as many complete messages as `bytes` contains.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<AgwMessage> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        loop {
            if self.buf.len() < AGW_HEADER_LEN {
                break;
            }
            let len = u32::from_le_bytes(self.buf[28..32].try_into().unwrap()) as usize;
            if len > AGW_MAX_DATA {
                // The stream is no longer trustworthy; drop it.  TCP framing
                // gives us no way to find the next header reliably.
                self.buf.clear();
                break;
            }
            let total = AGW_HEADER_LEN + len;
            if self.buf.len() < total {
                break;
            }
            let raw = self.buf.drain(..total).collect::<Vec<_>>();
            out.push(AgwMessage {
                header: AgwHeader {
                    port: raw[0],
                    kind: raw[4],
                    pid: raw[6],
                    from: read_call(&raw[8..18]),
                    to: read_call(&raw[18..28]),
                    user: u32::from_le_bytes(raw[32..36].try_into().unwrap()),
                },
                data: raw[AGW_HEADER_LEN..].to_vec(),
            });
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Convenience constructors used by the server
// ---------------------------------------------------------------------------

/// `R` version reply: AGWPE API version 2005.127, as Dire Wolf reports.
pub fn version_reply() -> AgwMessage {
    let mut data = Vec::with_capacity(8);
    data.extend_from_slice(&2005u32.to_le_bytes());
    data.extend_from_slice(&127u32.to_le_bytes());
    AgwMessage::new(AGW_VERSION_REQ, 0, "", "", 0, data)
}

/// `G` port information reply.  `ports` is the human-readable semicolon-
/// terminated list expected by clients ("1;Port1 ...;").
pub fn ports_reply(ports: &str) -> AgwMessage {
    let mut data = ports.as_bytes().to_vec();
    data.push(0);
    AgwMessage::new(AGW_PORT_REQ, 0, "", "", 0, data)
}

/// `g` port capabilities reply (12 bytes).
pub fn port_caps_reply(
    port: u8,
    tx_delay_10ms: u8,
    tx_tail_10ms: u8,
    persist: u8,
    slot_10ms: u8,
    maxframe: u8,
) -> AgwMessage {
    let data = vec![
        0, // 1200 baud
        1, // traffic level
        tx_delay_10ms,
        tx_tail_10ms,
        persist,
        slot_10ms,
        maxframe,
        0, // active connections
        1,
        0,
        0,
        0, // bytes queued
    ];
    AgwMessage::new(AGW_PORT_CAPS_REQ, port, "", "", 0, data)
}

/// `X` registration reply (one status byte).
pub fn register_reply(port: u8, from: &str, ok: bool) -> AgwMessage {
    AgwMessage::new(AGW_REGISTER, port, from, "", 0, vec![u8::from(ok)])
}

/// `K` raw received frame.  The first payload byte is the port in the high
/// nibble, matching Dire Wolf and the AGWPE specification.
pub fn raw_rx(port: u8, from: &str, to: &str, frame: &[u8]) -> AgwMessage {
    let mut data = Vec::with_capacity(frame.len() + 1);
    data.push(port << 4);
    data.extend_from_slice(frame);
    AgwMessage::new(AGW_RAW_RX, port, from, to, 0, data)
}

/// Monitor text with an explicit message kind.
///
/// AGWPE uses `U` for unnumbered UI frames, `S` for supervisory and other
/// unnumbered frames, `I` for connected information, and `T` for the
/// station's own transmissions.  The payload is textual (no port-nibble
/// prefix): ` 1:Fm SRC To DEST ...\r\0`, matching Dire Wolf.
pub fn monitor_rx_kind(port: u8, kind: u8, from: &str, to: &str, text: &str) -> AgwMessage {
    let mut data = format!(" {}:Fm {} To {} {}", port + 1, from, to, text).into_bytes();
    data.push(b'\r');
    data.push(0);
    AgwMessage::new(kind, port, from, to, 0, data)
}

/// `T` monitor text for a locally transmitted frame.
pub fn monitor_rx(port: u8, from: &str, to: &str, text: &str) -> AgwMessage {
    monitor_rx_kind(port, AGW_MONITOR_RX, from, to, text)
}

/// `C` connection established notification.
pub fn connected(port: u8, from: &str, to: &str, text: &str) -> AgwMessage {
    let mut data = text.as_bytes().to_vec();
    data.push(0);
    AgwMessage::new(AGW_CONNECTED, port, from, to, 0, data)
}

/// `d` connection terminated notification.
pub fn disconnected(port: u8, from: &str, to: &str, text: &str) -> AgwMessage {
    let mut data = text.as_bytes().to_vec();
    data.push(0);
    AgwMessage::new(AGW_DISCONNECTED, port, from, to, 0, data)
}

/// `D` received connected-mode data.
pub fn rx_data(port: u8, from: &str, to: &str, pid: u8, data: &[u8]) -> AgwMessage {
    AgwMessage::new(AGW_RX_DATA, port, from, to, pid, data.to_vec())
}

/// `Y` outstanding-frame count for a connection.
pub fn outstanding_reply(port: u8, from: &str, to: &str, count: u32) -> AgwMessage {
    AgwMessage::new(
        AGW_OUTSTANDING_CALL,
        port,
        from,
        to,
        0,
        count.to_le_bytes().to_vec(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip() {
        let msg = AgwMessage::new(b'D', 2, "N0CALL-1", "W1AW-5", 0xF0, b"hello".to_vec());
        let wire = msg.encode();
        assert_eq!(wire.len(), AGW_HEADER_LEN + 5);
        assert_eq!(&wire[28..32], &5u32.to_le_bytes());
        let mut dec = AgwDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out, vec![msg]);
    }

    #[test]
    fn callsigns_are_nul_padded_and_trimmed() {
        let msg = AgwMessage::new(b'C', 0, "N0CALL-7", "APRS", 0, vec![]);
        let wire = msg.encode();
        assert_eq!(&wire[8..18], b"N0CALL-7\0\0");
        assert_eq!(&wire[18..28], b"APRS\0\0\0\0\0\0");
        let out = AgwDecoder::new().push(&wire);
        assert_eq!(out[0].from_call(), "N0CALL-7");
        assert_eq!(out[0].to_call(), "APRS");
    }

    #[test]
    fn decoder_handles_split_and_coalesced_messages() {
        let a = AgwMessage::new(b'M', 0, "A", "B", 0, b"one".to_vec());
        let b = AgwMessage::new(b'D', 1, "C", "D", 0xF0, vec![0, 1, 2]);
        let mut wire = a.encode();
        wire.extend(b.encode());

        let mut dec = AgwDecoder::new();
        assert!(dec.push(&wire[..10]).is_empty());
        assert!(dec.push(&wire[10..30]).is_empty());
        let out = dec.push(&wire[30..]);
        assert_eq!(out, vec![a, b]);
    }

    #[test]
    fn binary_payloads_survive() {
        let payload: Vec<u8> = (0..=255).collect();
        let msg = AgwMessage::new(b'K', 0, "S", "D", 0, payload.clone());
        let out = AgwDecoder::new().push(&msg.encode());
        assert_eq!(out[0].data, payload);
    }

    #[test]
    fn absurd_length_resynchronises_by_dropping_the_stream() {
        let mut wire = vec![0u8; AGW_HEADER_LEN];
        wire[28..32].copy_from_slice(&(AGW_MAX_DATA as u32 + 1).to_le_bytes());
        let mut dec = AgwDecoder::new();
        assert!(dec.push(&wire).is_empty());
        // The decoder is usable again for a fresh message.
        let msg = AgwMessage::new(b'R', 0, "", "", 0, vec![1, 2, 3]);
        assert_eq!(dec.push(&msg.encode()), vec![msg]);
    }

    #[test]
    fn version_and_port_replies() {
        let v = version_reply();
        assert_eq!(v.kind(), b'R');
        assert_eq!(v.data.len(), 8);
        assert_eq!(u32::from_le_bytes(v.data[0..4].try_into().unwrap()), 2005);
        assert_eq!(u32::from_le_bytes(v.data[4..8].try_into().unwrap()), 127);

        let p = ports_reply("1;Port1 soundcard mono;");
        assert_eq!(p.kind(), b'G');
        assert_eq!(p.data.last(), Some(&0));
        assert_eq!(&p.data[..p.data.len() - 1], b"1;Port1 soundcard mono;");
    }

    #[test]
    fn raw_frame_carries_port_nibble_and_monitor_is_textual() {
        let raw = raw_rx(2, "A", "B", b"\x82\xa0");
        assert_eq!(raw.kind(), b'K');
        assert_eq!(raw.data[0], 0x20);
        assert_eq!(&raw.data[1..], b"\x82\xa0");

        let mon = monitor_rx(1, "A", "B", "A>B:hi");
        assert_eq!(mon.kind(), b'T');
        let text = std::str::from_utf8(&mon.data[..mon.data.len() - 1]).expect("UTF-8 monitor");
        assert_eq!(text, " 2:Fm A To B A>B:hi\r");
        assert!(mon.data.ends_with(b"\r\0"));
        assert!(!mon.data.starts_with(&[0x10]));
    }

    #[test]
    fn outstanding_count_is_little_endian() {
        let msg = outstanding_reply(0, "A", "B", 0x0102_0304);
        assert_eq!(msg.data, vec![0x04, 0x03, 0x02, 0x01]);
    }
}
