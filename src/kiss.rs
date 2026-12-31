//! KISS TNC framing and parameter handling.
//!
//! KISS is deliberately minimal: a frame is `FEND`, the encoded bytes, and
//! another `FEND`.  The first byte carries a 4-bit command in its high nibble
//! and a 4-bit port number in its low nibble.  Inside a frame, `FEND` and
//! `FESC` are escaped as `FESC TFEND` and `FESC TFESC`.
//!
//! A KISS host implements AX.25 itself, so this module only frames bytes.  It
//! does not run [`crate::link`]; a KISS TNC is transparent.  Connected-mode
//! state lives in [`crate::link`] and is exposed to applications through the
//! AGWPE server instead.

use std::time::Duration;

use crate::csma::CsmaConfig;

pub const FEND: u8 = 0xC0;
pub const FESC: u8 = 0xDB;
pub const TFEND: u8 = 0xDC;
pub const TFESC: u8 = 0xDD;

pub const CMD_DATA: u8 = 0x00;
pub const CMD_TXDELAY: u8 = 0x01;
pub const CMD_PERSIST: u8 = 0x02;
pub const CMD_SLOTTIME: u8 = 0x03;
pub const CMD_TXTAIL: u8 = 0x04;
pub const CMD_FULLDUPLEX: u8 = 0x05;
pub const CMD_SETHARDWARE: u8 = 0x06;
pub const CMD_RETURN: u8 = 0xFF;

/// One decoded KISS frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KissFrame {
    pub port: u8,
    pub command: u8,
    pub data: Vec<u8>,
}

impl KissFrame {
    pub fn new(port: u8, command: u8, data: Vec<u8>) -> Self {
        Self {
            port: port & 0x0F,
            command,
            data,
        }
    }

    /// Wrap an AX.25 frame (without FCS) as KISS data on `port`.
    pub fn data(port: u8, ax25: &[u8]) -> Self {
        Self::new(port, CMD_DATA, ax25.to_vec())
    }

    pub fn is_data(&self) -> bool {
        self.command == CMD_DATA
    }

    /// Encode this frame with surrounding FENDs and escaping.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.data.len() + 4);
        out.push(FEND);
        let head = (self.command << 4) | (self.port & 0x0F);
        push_escaped(&mut out, head);
        for &b in &self.data {
            push_escaped(&mut out, b);
        }
        out.push(FEND);
        out
    }
}

fn push_escaped(out: &mut Vec<u8>, b: u8) {
    match b {
        FEND => {
            out.push(FESC);
            out.push(TFEND);
        }
        FESC => {
            out.push(FESC);
            out.push(TFESC);
        }
        _ => out.push(b),
    }
}

/// Incremental KISS decoder.  Feed arbitrary byte slices; complete frames are
/// returned in order.  The decoder is lenient about leading noise and
/// recovers at the next FEND after a malformed escape or an oversized frame.
#[derive(Clone, Debug, Default)]
pub struct KissDecoder {
    buf: Vec<u8>,
    in_frame: bool,
    escape: bool,
    drop_frame: bool,
}

/// Bound on a single KISS frame.  AX.25 frames are at most a few kilobytes.
const MAX_KISS_FRAME: usize = 8192;

impl KissDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.in_frame = false;
        self.escape = false;
        self.drop_frame = false;
    }

    /// Decode all complete frames contained in `bytes`.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<KissFrame> {
        let mut out = Vec::new();
        for &b in bytes {
            if b == FEND {
                // A frame ending with a dangling escape is malformed, not a
                // shorter valid frame.
                if self.escape {
                    self.drop_frame = true;
                }
                if self.in_frame && !self.drop_frame && !self.buf.is_empty() {
                    let head = self.buf[0];
                    out.push(KissFrame {
                        port: head & 0x0F,
                        command: head >> 4,
                        data: self.buf[1..].to_vec(),
                    });
                }
                self.buf.clear();
                self.in_frame = true;
                self.escape = false;
                self.drop_frame = false;
                continue;
            }
            if !self.in_frame {
                // Wait for the opening FEND.
                continue;
            }
            if self.escape {
                self.escape = false;
                match b {
                    TFEND | TFESC => {
                        let byte = if b == TFEND { FEND } else { FESC };
                        if self.buf.len() >= MAX_KISS_FRAME {
                            self.drop_frame = true;
                        } else {
                            self.buf.push(byte);
                        }
                    }
                    // An unknown escape is a protocol error.  Discard the
                    // frame but stay synchronised until the closing FEND.
                    _ => self.drop_frame = true,
                }
                continue;
            }
            if b == FESC {
                self.escape = true;
                continue;
            }
            if self.buf.len() >= MAX_KISS_FRAME {
                self.drop_frame = true;
                continue;
            }
            self.buf.push(b);
        }
        out
    }
}

/// KISS transmit parameters, as set by the host with commands 1–5.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KissConfig {
    pub tx_delay: Duration,
    pub persist: u8,
    pub slot_time: Duration,
    pub tx_tail: Duration,
    pub full_duplex: bool,
}

impl Default for KissConfig {
    fn default() -> Self {
        Self {
            tx_delay: Duration::from_millis(300),
            persist: 63,
            slot_time: Duration::from_millis(100),
            tx_tail: Duration::from_millis(100),
            full_duplex: false,
        }
    }
}

impl KissConfig {
    /// Apply one KISS parameter command.  Returns `true` when the frame
    /// changed a parameter, `false` for data or unknown commands.
    pub fn apply(&mut self, frame: &KissFrame) -> bool {
        // KISS parameter values are single bytes.  Ignore truncated ones.
        let Some(&v) = frame.data.first() else {
            return false;
        };
        match frame.command {
            CMD_TXDELAY => self.tx_delay = Duration::from_millis(u64::from(v) * 10),
            CMD_PERSIST => self.persist = v,
            CMD_SLOTTIME => self.slot_time = Duration::from_millis(u64::from(v) * 10),
            CMD_TXTAIL => self.tx_tail = Duration::from_millis(u64::from(v) * 10),
            CMD_FULLDUPLEX => self.full_duplex = v != 0,
            _ => return false,
        }
        true
    }

    /// Derive the p-persistent CSMA configuration and keying delays.
    pub fn csma_config(&self, seed: u64) -> CsmaConfig {
        CsmaConfig {
            slot_time: self.slot_time.max(Duration::from_millis(1)),
            persistence: self.persist,
            tx_delay: self.tx_delay,
            tx_tail: self.tx_tail,
            carrier_sense_delay: Duration::ZERO,
            seed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_data_frame() {
        let frame = KissFrame::data(0, b"\x82\xa0\xa4\x40\x40\xe0\x9c\x9ehello\xff");
        let wire = frame.encode();
        assert_eq!(wire.first(), Some(&FEND));
        assert_eq!(wire.last(), Some(&FEND));
        let mut dec = KissDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out, vec![frame]);
    }

    #[test]
    fn escapes_fend_and_fesc_in_payload() {
        let frame = KissFrame::data(3, &[FEND, FESC, 0x01, FEND]);
        let wire = frame.encode();
        // No raw FEND/FESC inside the frame other than the delimiters.
        assert_eq!(
            wire.iter().filter(|&&b| b == FEND).count(),
            2,
            "only delimiters are unescaped"
        );
        assert!(wire.windows(2).any(|w| w == [FESC, TFEND]));
        assert!(wire.windows(2).any(|w| w == [FESC, TFESC]));
        let mut dec = KissDecoder::new();
        assert_eq!(dec.push(&wire), vec![frame]);
    }

    #[test]
    fn arbitrary_split_points_decode_identically() {
        let frame = KissFrame::new(2, CMD_TXDELAY, vec![25]);
        let wire = frame.encode();
        for split in 0..=wire.len() {
            let mut dec = KissDecoder::new();
            let mut out = dec.push(&wire[..split]);
            out.extend(dec.push(&wire[split..]));
            assert_eq!(out, vec![frame.clone()], "split at {split}");
        }
    }

    #[test]
    fn back_to_back_frames_share_delimiters() {
        let a = KissFrame::data(0, b"one");
        let b = KissFrame::data(0, b"two");
        let mut wire = a.encode();
        // Frames may share one FEND: drop only the leading delimiter of `b`.
        let bwire = b.encode();
        wire.extend_from_slice(&bwire[1..]);
        let mut dec = KissDecoder::new();
        assert_eq!(dec.push(&wire), vec![a, b]);
    }

    #[test]
    fn noise_before_first_fend_is_ignored() {
        let mut wire = vec![0x00, 0x11, 0x22];
        wire.extend(KissFrame::data(0, b"payload").encode());
        let mut dec = KissDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data, b"payload");
    }

    #[test]
    fn malformed_escape_drops_only_that_frame() {
        let mut wire = Vec::new();
        wire.push(FEND);
        wire.push(0x00);
        wire.push(FESC);
        wire.push(0x42); // invalid escape
        wire.push(0x01);
        wire.push(FEND);
        wire.extend(KissFrame::data(0, b"ok").encode());
        let mut dec = KissDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data, b"ok");
    }

    #[test]
    fn dangling_escape_before_fend_drops_frame() {
        let mut wire = Vec::new();
        wire.push(FEND);
        wire.extend_from_slice(&[0x00, b'A', b'B']);
        wire.push(FESC); // truncated escape, then closing delimiter
        wire.push(FEND);
        wire.extend(KissFrame::data(0, b"ok").encode());
        let mut dec = KissDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data, b"ok");
    }

    #[test]
    fn empty_frames_are_ignored() {
        let mut dec = KissDecoder::new();
        assert!(dec.push(&[FEND, FEND, FEND]).is_empty());
    }

    #[test]
    fn command_and_port_nibbles() {
        let frame = KissFrame::new(0x0A, CMD_PERSIST, vec![128]);
        let mut dec = KissDecoder::new();
        let out = dec.push(&frame.encode());
        assert_eq!(out[0].port, 0x0A & 0x0F);
        assert_eq!(out[0].command, CMD_PERSIST);
        assert_eq!(out[0].data, vec![128]);
    }

    #[test]
    fn parameter_commands_update_config() {
        let mut cfg = KissConfig::default();
        assert!(cfg.apply(&KissFrame::new(0, CMD_TXDELAY, vec![30])));
        assert_eq!(cfg.tx_delay, Duration::from_millis(300));
        assert!(cfg.apply(&KissFrame::new(0, CMD_PERSIST, vec![200])));
        assert_eq!(cfg.persist, 200);
        assert!(cfg.apply(&KissFrame::new(0, CMD_SLOTTIME, vec![5])));
        assert_eq!(cfg.slot_time, Duration::from_millis(50));
        assert!(cfg.apply(&KissFrame::new(0, CMD_TXTAIL, vec![12])));
        assert_eq!(cfg.tx_tail, Duration::from_millis(120));
        assert!(cfg.apply(&KissFrame::new(0, CMD_FULLDUPLEX, vec![1])));
        assert!(cfg.full_duplex);

        let csma = cfg.csma_config(7);
        assert_eq!(csma.persistence, 200);
        assert_eq!(csma.slot_time, Duration::from_millis(50));
        assert_eq!(csma.tx_delay, Duration::from_millis(300));
        assert_eq!(csma.tx_tail, Duration::from_millis(120));

        // Data, return and unknown commands do not change parameters.
        assert!(!cfg.apply(&KissFrame::data(0, b"x")));
        assert!(!cfg.apply(&KissFrame::new(0, CMD_RETURN, vec![])));
        assert!(!cfg.apply(&KissFrame::new(0, CMD_SETHARDWARE, vec![1])));
    }

    #[test]
    fn escaped_byte_cannot_exceed_frame_bound() {
        // Fill to the frame limit exactly, then add an escaped FEND before
        // the closing delimiter: the escaped byte must not slip past the cap.
        let mut wire = vec![FEND, 0x00];
        wire.extend(std::iter::repeat_n(0x55, MAX_KISS_FRAME - 1));
        wire.extend_from_slice(&[FESC, TFEND]);
        wire.push(FEND);
        wire.extend(KissFrame::data(0, b"after escaped overflow").encode());
        let mut dec = KissDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data, b"after escaped overflow");
    }

    #[test]
    fn oversized_frame_is_dropped_and_decoder_recovers() {
        let mut wire = vec![FEND, 0x00];
        wire.extend(std::iter::repeat_n(0x55, MAX_KISS_FRAME + 10));
        wire.push(FEND);
        wire.extend(KissFrame::data(0, b"after").encode());
        let mut dec = KissDecoder::new();
        let out = dec.push(&wire);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data, b"after");
    }
}
