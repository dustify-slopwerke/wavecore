//! dPMR decoder (4FSK, 2400 symbols/s, 4800 bit/s).
//!
//! dPMR (ETSI TS 102 658) shares the 2400-symbol/s four-level profile with
//! NXDN's 4800 bit/s variant, but its framing is different:
//!
//! - **FS1** (24 symbols) opens a Message_Frame: two scrambled copies of a
//!   120-bit MI (72 information bits, CRC-8, ten Hamming(12,8) words,
//!   12×10 interleave) around a 24-bit channel code.
//! - **FS2** (12 symbols) opens a 160 ms voice frame: two 72-bit CCH halves
//!   (41 payload bits, CRC-7, six Hamming(12,8) words, 6×12 interleave) and
//!   two 288-bit traffic-channel groups around a 24-bit channel code.
//! - **FS3** (12 symbols) opens an End_Frame: two 36-bit END copies
//!   (17 information bits, CRC-7, three Hamming(12,8) words).
//!
//! All three body codings are scrambled with the X^9 + X^5 + 1 LFSR from an
//! all-ones preset.  Frame sync words are built only from the outer
//! deviation levels ('1' is the received +3, '3' the received -3), and a
//! sync alone is never trusted: a frame is reported only when its own CRC
//! validates.
//!
//! A Message_Frame names the called (air interface ID 0+1) and calling
//! (ID 2+3) stations; a voice frame's two CCH halves carry one half of a
//! 24-bit ID each, numbered 0/1 (called) or 2/3 (calling) per superframe
//! part.  Identities are exposed both as their raw 24-bit air interface ID
//! and as the standard's seven-character dialled string.

use crate::bits::pack_bits_msb;
use crate::dv::demod::dibits_from_4fsk;
use crate::dv::{DvFrame, DvMode};

/// FS1: 24 symbols, all outer levels ('1' = +3, '3' = -3).
const FS1: [u8; 24] = [
    1, 1, 1, 3, 3, 3, 3, 3, 1, 1, 3, 3, 1, 3, 1, 1, 3, 1, 1, 1, 1, 3, 1, 3,
];
/// FS2: 12 symbols, opening a voice frame.
const FS2: [u8; 12] = [1, 1, 3, 3, 3, 3, 1, 3, 1, 3, 3, 1];
/// FS3: 12 symbols, opening an end frame.
const FS3: [u8; 12] = [1, 3, 3, 1, 3, 1, 3, 3, 3, 3, 1, 1];

/// A Message_Frame's body: MI0 (60 symbols), channel code (12), MI1 (60).
const HEADER_BODY_DIBITS: usize = 132;
/// A voice frame's body: CCH0 (36), TCH0 (144), CC (12), CCH1 (36), TCH1 (144).
const VOICE_BODY_DIBITS: usize = 372;
/// An End_Frame's body: two 36-bit copies.
const END_BODY_DIBITS: usize = 36;

/// Where the channel code sits in a voice frame body (dibits).
const VOICE_CC_AT: usize = 36 + 144;
/// Where the second CCH half starts in a voice frame body (dibits).
const VOICE_CCH1_AT: usize = VOICE_CC_AT + 12;

const MI_WIRE_BITS: usize = 120;
const MI_INFO_BITS: usize = 72;
const CCH_WIRE_BITS: usize = 72;
const CCH_INFO_BITS: usize = 41;
const END_WIRE_BITS: usize = 36;
const END_INFO_BITS: usize = 17;

/// One 20 ms AMBE+2 codeword is 72 bits carried as 36 dibits.  A voice
/// frame carries eight, four in each traffic-channel group.
const AMBE_BITS: usize = 72;
const VOICE_FRAMES: usize = 8;
const TCH_DIBITS: usize = 144;
/// Where each 288-bit TCH group starts in the 384-dibit frame (FS2 included).
const TCH_GROUP_AT: [usize; 2] = [12 + 36, 12 + 36 + TCH_DIBITS + 12 + 36];
/// A decoded voice-frame payload: FS2 (24 bits) + 372 body dibits (744 bits).
const VOICE_PAYLOAD_BYTES: usize = (12 + VOICE_BODY_DIBITS) * 2 / 8;

/// Hamming(12,8) parity column of each information bit (X7 first), from the
/// generator matrix in TS 102 658 Table 7.2.  A single-bit error's syndrome
/// is its column; 8, 4, 2 and 1 are the four parity-bit positions.
const HAMMING_PARITY: [u8; 8] = [0xE, 0x7, 0xA, 0x5, 0xB, 0xC, 0x6, 0x3];

/// The 24-bit channel codes of the 64 standard colour codes (TS 102 658
/// 6.1.5.2.2).  Every code's low dibit bit is one by construction.
const COLOR_CODES: [u32; 64] = [
    0x575F77, 0x577577, 0x57DD75, 0x57F775, 0x55577D, 0x557D7D, 0x55D57F, 0x55FF7F, 0x5F555F,
    0x5F7F5F, 0x5FD75D, 0x5FFD5D, 0x5D5D55, 0x5D7755, 0x5DDF57, 0x5DF557, 0x775DD7, 0x7777D7,
    0x77DFD5, 0x77F5D5, 0x7555DD, 0x757FDD, 0x75D7DF, 0x75FDDF, 0x7F57FF, 0x7F7DFF, 0x7FD5FD,
    0x7FFFFD, 0x7D5FF5, 0x7D75F5, 0x7DDDF7, 0x7DF7F7, 0xD755F7, 0xD77FF7, 0xD7D7F5, 0xD7FDF5,
    0xD55DFD, 0xD577FD, 0xD5DFFF, 0xD5F5FF, 0xDF5FDF, 0xDF75DF, 0xDFDDDD, 0xDFF7DD, 0xDD57D5,
    0xDD7DD5, 0xDDD5D7, 0xDDFFD7, 0xF75757, 0xF77D57, 0xF7D555, 0xF7FF55, 0xF55F5D, 0xF5755D,
    0xF5DD5F, 0xF5F75F, 0xFF5D7F, 0xFF777F, 0xFFDF7D, 0xFFF57D, 0xFD5575, 0xFD7F75, 0xFDD777,
    0xFDFD77,
];

/// Decode dPMR from 2400-symbol/s 4FSK symbols.
pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    if symbols.len() < 40 {
        return Vec::new();
    }
    let base = dibits_from_4fsk(symbols);
    let inverted_dibits: Vec<u8> = base.iter().map(|d| d ^ 2).collect();
    decode_with_dibits(&base, &inverted_dibits, symbol_rate)
}

/// Decode from pre-fitted 4FSK dibits (normal and inverted).
pub(crate) fn decode_with_dibits(
    dibits: &[u8],
    inverted_dibits: &[u8],
    symbol_rate: f64,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_dibits(dibits, symbol_rate, false, &mut out);
    decode_dibits(inverted_dibits, symbol_rate, true, &mut out);
    out
}

/// Extract the eight 72-bit AMBE+2 codewords from a decoded voice frame.
///
/// `payload` is [`DvFrame::payload`]: the 384-dibit frame in transmission
/// order, FS2 included.  Returns `None` unless the payload begins with FS2.
/// The dibit-to-frame schedule is AMBE 3600×2450's canonical one, the same
/// used by DMR, NXDN and Fusion, so the shared vocoder path applies.
pub fn voice_codewords(payload: &[u8]) -> Option<[[bool; AMBE_BITS]; VOICE_FRAMES]> {
    if payload.len() < VOICE_PAYLOAD_BYTES {
        return None;
    }
    let bits = crate::dv::demod::bytes_to_bits_msb(payload);
    // The frame came through the decoder's sync matcher, which tolerates one
    // damaged symbol; keep the same tolerance here.
    let errors = FS2
        .iter()
        .enumerate()
        .filter(|&(i, &dibit)| {
            let received = (u8::from(bits[2 * i]) << 1) | u8::from(bits[2 * i + 1]);
            received != dibit
        })
        .count();
    if errors > 1 {
        return None;
    }
    let mut out = [[false; AMBE_BITS]; VOICE_FRAMES];
    for (frame, codeword) in out.iter_mut().enumerate() {
        let start = TCH_GROUP_AT[frame / 4] + (frame % 4) * 36;
        for dibit in 0..36 {
            codeword[2 * dibit] = bits[(start + dibit) * 2];
            codeword[2 * dibit + 1] = bits[(start + dibit) * 2 + 1];
        }
    }
    Some(out)
}

fn dibit_bits(dibits: &[u8]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(dibits.len() * 2);
    for &d in dibits {
        bits.push((d >> 1) & 1 != 0);
        bits.push(d & 1 != 0);
    }
    bits
}

fn bits_to_u32(bits: &[bool]) -> u32 {
    bits.iter().fold(0u32, |acc, &b| (acc << 1) | u32::from(b))
}

/// Number of symbols where `window` differs from `pattern` (packed two bits
/// per symbol so eight comparisons run in parallel).
fn dibit_sync_errors(window: &[u8], pattern: &[u8]) -> u32 {
    let n = pattern.len().min(32);
    if window.len() < n {
        return u32::MAX;
    }
    let mut a = 0u64;
    let mut b = 0u64;
    for i in 0..n {
        a = (a << 2) | (window[i] as u64 & 3);
        b = (b << 2) | (pattern[i] as u64 & 3);
    }
    let x = a ^ b;
    let mismatched = (x | (x >> 1)) & 0x5555_5555_5555_5555;
    mismatched.count_ones()
}

fn decode_dibits(dibits: &[u8], symbol_rate: f64, inverted: bool, out: &mut Vec<DvFrame>) {
    let bits = dibit_bits(dibits);
    let mut pos = 0usize;
    while pos < dibits.len() {
        let time_s = pos as f64 / symbol_rate;

        // FS1: a Message_Frame.  Twenty-four symbols is unlikely enough on
        // its own, but the MI's CRC-8 still has the final word.
        if pos + FS1.len() + HEADER_BODY_DIBITS <= dibits.len()
            && dibit_sync_errors(&dibits[pos..], &FS1) <= 1
        {
            let body_at = pos + FS1.len();
            let body = &bits[body_at * 2..(body_at + HEADER_BODY_DIBITS) * 2];
            if let Some(header) = decode_header(body) {
                let mut frame = DvFrame::new(DvMode::Dpmr, time_s, header.frame_type());
                frame.inverted = inverted;
                frame.corrected_errors = header.corrections;
                header.apply_metadata(&mut frame);
                frame.payload = pack_bits_msb(&bits[pos * 2..(body_at + HEADER_BODY_DIBITS) * 2]);
                out.push(frame);
                pos += FS1.len() + HEADER_BODY_DIBITS;
                continue;
            }
        }

        // FS2: a voice frame.  One valid CCH half is enough to report it;
        // both are needed to bind an identity.
        if pos + FS2.len() + VOICE_BODY_DIBITS <= dibits.len()
            && dibit_sync_errors(&dibits[pos..], &FS2) <= 1
        {
            let body_at = pos + FS2.len();
            let body = &bits[body_at * 2..(body_at + VOICE_BODY_DIBITS) * 2];
            if let Some(voice) = decode_voice(body) {
                let mut frame = DvFrame::new(DvMode::Dpmr, time_s, voice.frame_type());
                frame.inverted = inverted;
                frame.corrected_errors = voice.corrections;
                voice.apply_metadata(&mut frame);
                frame.payload = pack_bits_msb(&bits[pos * 2..(body_at + VOICE_BODY_DIBITS) * 2]);
                out.push(frame);
                pos += FS2.len() + VOICE_BODY_DIBITS;
                continue;
            }
        }

        // FS3: an End_Frame.
        if pos + FS3.len() + END_BODY_DIBITS <= dibits.len()
            && dibit_sync_errors(&dibits[pos..], &FS3) <= 1
        {
            let body_at = pos + FS3.len();
            let body = &bits[body_at * 2..(body_at + END_BODY_DIBITS) * 2];
            if let Some(end) = decode_end_body(body) {
                let mut frame = DvFrame::new(DvMode::Dpmr, time_s, end.frame_type());
                frame.inverted = inverted;
                frame.corrected_errors = end.corrections;
                frame.payload = pack_bits_msb(&bits[pos * 2..(body_at + END_BODY_DIBITS) * 2]);
                out.push(frame);
                pos += FS3.len() + END_BODY_DIBITS;
                continue;
            }
        }

        pos += 1;
    }
}

/// A decoded Message_Frame.
#[derive(Clone, Debug)]
struct Header {
    message_type: u8,
    called: u32,
    calling: u32,
    mode: u8,
    version: u8,
    format: u8,
    emergency: bool,
    mi_type: u8,
    mi_detail: u8,
    color_code: Option<u8>,
    corrections: usize,
}

impl Header {
    fn frame_type(&self) -> String {
        let mut text = format!(
            "header {} called={} calling={} mode={} version={} format={}",
            message_type_name(self.message_type),
            air_interface_id_string(self.called),
            air_interface_id_string(self.calling),
            self.mode,
            self.version,
            self.format
        );
        if self.emergency {
            text.push_str(" emergency");
        }
        if let Some(wu) = self.powersave_wu() {
            text.push_str(&format!(" powersave WU={wu}"));
        }
        if let Some(code) = self.color_code {
            text.push_str(&format!(" color={code}"));
        }
        if self.version == 3 {
            text.push_str(" scrambled");
        }
        text
    }

    /// A traffic-channel header whose MI_TYPE is 111 is a powersave wake-up
    /// header; the low four bits of MI_DET count the headers that follow.
    fn powersave_wu(&self) -> Option<u8> {
        (self.message_type <= 0x0A && self.mi_type == 7).then_some(self.mi_detail & 0x0F)
    }

    fn apply_metadata(&self, frame: &mut DvFrame) {
        frame.metadata.source = Some(air_interface_id_string(self.calling));
        frame.metadata.destination = Some(air_interface_id_string(self.called));
        frame.metadata.source_id = Some(self.calling);
        frame.metadata.destination_id = Some(self.called);
        frame.metadata.color_code = self.color_code;
        frame.metadata.emergency = Some(self.emergency);
        frame.metadata.encrypted = Some(self.version == 3);
    }
}

/// A decoded voice frame.
#[derive(Clone, Debug)]
struct Voice {
    halves: [Option<Cch>; 2],
    color_code: Option<u8>,
    /// Identity carried together by both halves, and whether it is the
    /// called (frame numbers 0/1) or calling (2/3) station.
    identity: Option<(bool, u32)>,
    corrections: usize,
}

impl Voice {
    fn frame_type(&self) -> String {
        let ok = |half: &Option<Cch>| if half.is_some() { "OK" } else { "ERR" };
        let mut text = format!("voice CCH {}/{}", ok(&self.halves[0]), ok(&self.halves[1]));
        if let Some(half) = self.halves[0].as_ref().or(self.halves[1].as_ref()) {
            text.push_str(&format!(
                " mode={} version={} format={}",
                half.mode, half.version, half.format
            ));
            if half.slow_data != 0 {
                text.push_str(&format!(" slow_data=0x{:05X}", half.slow_data));
            }
            if half.emergency {
                text.push_str(" emergency");
            }
            if half.version == 3 {
                text.push_str(" scrambled");
            }
        }
        if let Some((called, id)) = self.identity {
            text.push_str(&format!(
                " {}={}",
                if called { "called" } else { "calling" },
                air_interface_id_string(id)
            ));
        }
        if let Some(code) = self.color_code {
            text.push_str(&format!(" color={code}"));
        }
        text
    }

    fn apply_metadata(&self, frame: &mut DvFrame) {
        frame.metadata.color_code = self.color_code;
        if let Some((called, id)) = self.identity {
            if called {
                frame.metadata.destination = Some(air_interface_id_string(id));
                frame.metadata.destination_id = Some(id);
            } else {
                frame.metadata.source = Some(air_interface_id_string(id));
                frame.metadata.source_id = Some(id);
            }
        }
        if let Some(half) = self.halves[0].as_ref().or(self.halves[1].as_ref()) {
            frame.metadata.encrypted = Some(half.version == 3);
            frame.metadata.emergency = Some(half.emergency);
        }
    }
}

/// A decoded CCH half.
#[derive(Clone, Debug)]
struct Cch {
    frame_number: u8,
    id_half: u16,
    mode: u8,
    version: u8,
    format: u8,
    emergency: bool,
    slow_data: u32,
    corrections: usize,
}

/// A decoded End_Frame.
#[derive(Clone, Debug)]
struct End {
    end_type: u8,
    ack_request: u8,
    tx_wait: u8,
    status: u8,
    corrections: usize,
}

impl End {
    fn frame_type(&self) -> String {
        let mut text = format!(
            "end type={} arq={} tx_wait={}",
            self.end_type, self.ack_request, self.tx_wait
        );
        if self.end_type == 1 {
            text.push_str(&format!(" status={}", self.status));
        }
        text
    }
}

fn message_type_name(message_type: u8) -> &'static str {
    match message_type {
        0x0 => "Comms Start",
        0x1 => "Connection Request",
        0x2 => "Disconnect Request",
        0x3 => "ACK",
        0x4 => "Maintenance/System Request",
        0x5 => "System ACK",
        0x6 => "System Delivery",
        0x7 => "Status Polling Response",
        _ => "Message",
    }
}

/// Decode a Message_Frame body (the 132 dibits behind FS1).
fn decode_header(body_bits: &[bool]) -> Option<Header> {
    let mi0 = decode_mi(&body_bits[..MI_WIRE_BITS]);
    let mi1 = decode_mi(&body_bits[MI_WIRE_BITS + 24..MI_WIRE_BITS + 24 + MI_WIRE_BITS]);
    let (mi, corrections) = match (mi0, mi1) {
        (Some((a, ca)), Some((b, cb))) => {
            if a != b {
                return None;
            }
            (a, ca + cb)
        }
        (Some((a, ca)), None) => (a, ca),
        (None, Some((b, cb))) => (b, cb),
        (None, None) => return None,
    };
    let color_code = color_code(&body_bits[MI_WIRE_BITS..MI_WIRE_BITS + 24]);
    Some(Header {
        message_type: bits_to_u32(&mi[0..4]) as u8,
        called: bits_to_u32(&mi[4..28]),
        calling: bits_to_u32(&mi[28..52]),
        mode: bits_to_u32(&mi[52..55]) as u8,
        version: bits_to_u32(&mi[55..57]) as u8,
        format: bits_to_u32(&mi[57..59]) as u8,
        emergency: mi[59],
        mi_type: bits_to_u32(&mi[61..64]) as u8,
        mi_detail: bits_to_u32(&mi[64..72]) as u8,
        color_code,
        corrections,
    })
}

/// Decode a voice frame body (the 372 dibits behind FS2).
fn decode_voice(body_bits: &[bool]) -> Option<Voice> {
    let cch0 = decode_cch(&body_bits[..CCH_WIRE_BITS]);
    let cch1 = decode_cch(&body_bits[VOICE_CCH1_AT * 2..(VOICE_CCH1_AT * 2) + CCH_WIRE_BITS]);
    if cch0.is_none() && cch1.is_none() {
        return None;
    }
    let color_code = color_code(&body_bits[VOICE_CC_AT * 2..(VOICE_CC_AT + 12) * 2]);
    // Both halves passing their CRC-7 with consecutive numbering carry one
    // 24-bit identity: 0/1 the called station, 2/3 the calling station.
    let identity = match (&cch0, &cch1) {
        (Some(a), Some(b))
            if (a.frame_number == 0 && b.frame_number == 1)
                || (a.frame_number == 2 && b.frame_number == 3) =>
        {
            Some((
                a.frame_number == 0,
                (u32::from(a.id_half) << 12) | u32::from(b.id_half),
            ))
        }
        _ => None,
    };
    let corrections =
        cch0.as_ref().map_or(0, |c| c.corrections) + cch1.as_ref().map_or(0, |c| c.corrections);
    Some(Voice {
        halves: [cch0, cch1],
        color_code,
        identity,
        corrections,
    })
}

/// Decode an End_Frame body: two 36-bit END copies, the second sent either
/// as the second half of one 72-bit run (7.7) or from a fresh scrambler
/// (11.6).  Both readings are tried; a fresh reading that agrees with a
/// passing first copy wins, else the run reading.
fn decode_end_body(body_bits: &[bool]) -> Option<End> {
    let first = decode_end_copy(&body_bits[..END_WIRE_BITS], 0);
    let run = decode_end_copy(&body_bits[END_WIRE_BITS..], END_WIRE_BITS);
    let fresh = decode_end_copy(&body_bits[END_WIRE_BITS..], 0);
    let take_fresh = match (&first, &fresh) {
        (Some(a), Some(b)) => a.0 == b.0,
        _ => run.is_none(),
    };
    let second = if take_fresh { fresh } else { run };
    let (end, corrections) = match (first, second) {
        (Some((e1, c1)), Some((e2, c2))) => {
            if e1 != e2 {
                return None;
            }
            (e1, c1 + c2)
        }
        (Some((e, c)), None) => (e, c),
        (None, Some((e, c))) => (e, c),
        (None, None) => return None,
    };
    Some(End {
        end_type: end.0,
        ack_request: end.1,
        tx_wait: end.2,
        status: end.3,
        corrections,
    })
}

/// Decode one 36-bit scrambled END copy into (type, ARQ, Tx_WAIT, status).
fn decode_end_copy(wire: &[bool], key_offset: usize) -> Option<((u8, u8, u8, u8), usize)> {
    if wire.len() < END_WIRE_BITS || key_offset > END_WIRE_BITS {
        return None;
    }
    let coded = descramble(wire, END_WIRE_BITS, key_offset);
    let mut data = [false; 24];
    let mut corrections = 0;
    for word in 0..3 {
        let (bits, fixed) = hamming_12_8(&coded[word * 12..word * 12 + 12])?;
        data[word * 8..word * 8 + 8].copy_from_slice(&bits);
        corrections += fixed;
    }
    if crc7(&data[..END_INFO_BITS]) != bits_to_u32(&data[END_INFO_BITS..24]) as u8 {
        return None;
    }
    let end_type = bits_to_u32(&data[0..2]) as u8;
    let ack_request = bits_to_u32(&data[2..4]) as u8;
    let reserved = bits_to_u32(&data[13..17]);
    // End_Type 10/11 and ARQ 10/11 are reserved, the four trailing bits
    // must be zero (Tables 5.61, 5.48, 11.6).
    if end_type > 1 || ack_request > 1 || reserved != 0 {
        return None;
    }
    Some((
        (
            end_type,
            ack_request,
            bits_to_u32(&data[4..8]) as u8,
            bits_to_u32(&data[8..13]) as u8,
        ),
        corrections,
    ))
}

/// Decode one 72-bit scrambled CCH half.
fn decode_cch(wire: &[bool]) -> Option<Cch> {
    if wire.len() < CCH_WIRE_BITS {
        return None;
    }
    let clear = descramble(wire, CCH_WIRE_BITS, 0);
    // The transmitter fills a 12×6 matrix row by row and sends it column by
    // column; coded bit 12c + r goes out at 6r + c.
    let mut coded = [false; CCH_WIRE_BITS];
    for i in 0..12 {
        for j in 0..6 {
            coded[j * 12 + i] = clear[i * 6 + j];
        }
    }
    let mut data = [false; 48];
    let mut corrections = 0;
    for word in 0..6 {
        let (bits, fixed) = hamming_12_8(&coded[word * 12..word * 12 + 12])?;
        data[word * 8..word * 8 + 8].copy_from_slice(&bits);
        corrections += fixed;
    }
    if crc7(&data[..CCH_INFO_BITS]) != bits_to_u32(&data[CCH_INFO_BITS..48]) as u8 {
        return None;
    }
    Some(Cch {
        frame_number: bits_to_u32(&data[0..2]) as u8,
        id_half: bits_to_u32(&data[2..14]) as u16,
        mode: bits_to_u32(&data[14..17]) as u8,
        version: bits_to_u32(&data[17..19]) as u8,
        format: bits_to_u32(&data[19..21]) as u8,
        emergency: data[21],
        slow_data: bits_to_u32(&data[23..41]),
        corrections,
    })
}

/// Decode one 120-bit scrambled MI into its 72 information bits.
fn decode_mi(wire: &[bool]) -> Option<(Vec<bool>, usize)> {
    if wire.len() < MI_WIRE_BITS {
        return None;
    }
    let clear = descramble(wire, MI_WIRE_BITS, 0);
    // coded bit 12c + r goes out at 10r + c (TS 102 658 Table 7.4).
    let mut coded = [false; MI_WIRE_BITS];
    for r in 0..12 {
        for c in 0..10 {
            coded[c * 12 + r] = clear[r * 10 + c];
        }
    }
    let mut data = [false; 80];
    let mut corrections = 0;
    for word in 0..10 {
        let (bits, fixed) = hamming_12_8(&coded[word * 12..word * 12 + 12])?;
        data[word * 8..word * 8 + 8].copy_from_slice(&bits);
        corrections += fixed;
    }
    if crc8(&data[..MI_INFO_BITS]) != bits_to_u32(&data[MI_INFO_BITS..80]) as u8 {
        return None;
    }
    let info = data[..MI_INFO_BITS].to_vec();
    // Message type 1101 is reserved, and so is Communications Mode 111 in
    // the headers whose M field describes the payload (Tables 5.3, 5.55).
    let message_type = bits_to_u32(&info[0..4]);
    let mode = bits_to_u32(&info[52..55]);
    if message_type == 0x0D || (matches!(message_type, 0 | 5 | 6) && mode == 7) {
        return None;
    }
    Some((info, corrections))
}

/// Correct one Hamming(12,8) word, returning the eight data bits and the
/// number of corrected bits.
fn hamming_12_8(word: &[bool]) -> Option<([bool; 8], usize)> {
    if word.len() < 12 {
        return None;
    }
    let mut syndrome = bits_to_u32(&word[8..12]) as u8;
    for (i, &bit) in word[..8].iter().enumerate() {
        if bit {
            syndrome ^= HAMMING_PARITY[i];
        }
    }
    let mut data = [false; 8];
    data.copy_from_slice(&word[..8]);
    if syndrome == 0 {
        return Some((data, 0));
    }
    for (i, &column) in HAMMING_PARITY.iter().enumerate() {
        if column == syndrome {
            data[i] = !data[i];
            return Some((data, 1));
        }
    }
    // A parity bit in error leaves the information bits as they are.
    if matches!(syndrome, 8 | 4 | 2 | 1) {
        return Some((data, 1));
    }
    None
}

/// The X^9 + X^5 + 1 scrambler from its all-ones preset (TS 102 658 7.3).
fn keystream(count: usize) -> Vec<bool> {
    let mut reg = 0x1FFu32;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(reg & 1 != 0);
        let feedback = (reg ^ (reg >> 4)) & 1;
        reg = (reg >> 1) | (feedback << 8);
    }
    out
}

/// Descramble `count` wire bits with the keystream from `key_offset`.
fn descramble(wire: &[bool], count: usize, key_offset: usize) -> Vec<bool> {
    let key = keystream(key_offset + count);
    wire.iter()
        .take(count)
        .zip(&key[key_offset..key_offset + count])
        .map(|(&bit, &key_bit)| bit != key_bit)
        .collect()
}

/// CRC-8: X^8 + X^2 + X + 1, zero preset, MSB first, no final inversion.
fn crc8(bits: &[bool]) -> u8 {
    crc_bits(bits, 0x07, 8) as u8
}

/// CRC-7: X^7 + X^3 + 1, zero preset, MSB first, no final inversion.
fn crc7(bits: &[bool]) -> u8 {
    crc_bits(bits, 0x09, 7) as u8
}

fn crc_bits(bits: &[bool], polynomial: u32, width: u32) -> u32 {
    let mask = (1u32 << width) - 1;
    let mut reg = 0u32;
    for &bit in bits {
        let feedback = ((reg >> (width - 1)) & 1) ^ u32::from(bit);
        reg = (reg << 1) & mask;
        if feedback != 0 {
            reg ^= polynomial;
        }
    }
    reg
}

/// Map a 24-bit channel code to its colour code (0..=63).  Every code's
/// low dibit bit is always one, so that bit is forced before the lookup.
fn color_code(bits: &[bool]) -> Option<u8> {
    if bits.len() < 24 {
        return None;
    }
    let code = bits_to_u32(bits) | 0x55_5555;
    COLOR_CODES.iter().position(|&c| c == code).map(|i| i as u8)
}

/// The seven-character dialled string of a 24-bit air interface ID
/// (TS 102 658 A.1.2.1.1.6).  All-call IDs are "n******"/"*******" and an
/// ID with no dialled string is shown as '#' plus six hex digits.
pub fn air_interface_id_string(ai_id: u32) -> String {
    const PLACE: [u32; 7] = [1_464_100, 146_410, 14_641, 1_331, 121, 11, 1];
    const ALL_CALL_PREFIX0: u32 = 0xF8_339C;
    const ALL_CALL: u32 = 0xF8_33A6;
    const DIALLED_MAX: u32 = 0xDF_6767;

    if (ALL_CALL_PREFIX0..=ALL_CALL).contains(&ai_id) {
        let mut id: Vec<char> = vec!['*'; 7];
        if ai_id != ALL_CALL {
            id[0] = char::from(b'0' + (ai_id - ALL_CALL_PREFIX0) as u8);
        }
        return id.into_iter().collect();
    }
    if ai_id > DIALLED_MAX {
        return format!("#{ai_id:06X}");
    }
    let mut remaining = ai_id;
    let mut id = String::with_capacity(7);
    for divisor in PLACE {
        let digit = remaining / divisor;
        remaining %= divisor;
        id.push(if digit == 10 {
            '*'
        } else {
            char::from(b'0' + digit as u8)
        });
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALLED_ID: u32 = 1_806_845;
    const CALLING_ID: u32 = 11_206_075;

    /// A neutral filler that cannot match a sync word: consecutive symbols
    /// alternate between the two inner levels.
    fn filler(symbols: usize) -> Vec<u8> {
        (0..symbols)
            .map(|i| if i % 2 == 0 { 0 } else { 2 })
            .collect()
    }

    fn bits_of(value: u32, count: usize) -> Vec<bool> {
        (0..count)
            .map(|i| (value >> (count - 1 - i)) & 1 != 0)
            .collect()
    }

    /// Hamming(12,8) encoder from the generator matrix's parity columns.
    fn hamming_encode(data: &[bool]) -> Vec<bool> {
        const TAPS: [&[usize]; 4] = [
            &[0, 2, 4, 5],
            &[0, 1, 3, 5, 6],
            &[0, 1, 2, 4, 6, 7],
            &[1, 3, 4, 7],
        ];
        let mut word = data.to_vec();
        for taps in TAPS {
            let mut parity = false;
            for &tap in taps {
                parity ^= data[tap];
            }
            word.push(parity);
        }
        word
    }

    fn scramble(bits: &[bool]) -> Vec<bool> {
        bits.iter()
            .zip(keystream(bits.len()))
            .map(|(&a, b)| a != b)
            .collect()
    }

    fn encode_mi(info: &[bool]) -> Vec<bool> {
        let mut data = info.to_vec();
        data.extend(bits_of(u32::from(crc8(info)), 8));
        let mut coded = Vec::with_capacity(MI_WIRE_BITS);
        for word in data.chunks(8) {
            coded.extend(hamming_encode(word));
        }
        // Table 7.4: coded bit 12c + r is sent at 10r + c.
        let mut wire = vec![false; MI_WIRE_BITS];
        for r in 0..12 {
            for c in 0..10 {
                wire[r * 10 + c] = coded[c * 12 + r];
            }
        }
        scramble(&wire)
    }

    fn encode_cch(payload: &[bool]) -> Vec<bool> {
        let mut data = payload.to_vec();
        data.extend(bits_of(u32::from(crc7(payload)), 7));
        let mut coded = Vec::with_capacity(CCH_WIRE_BITS);
        for word in data.chunks(8) {
            coded.extend(hamming_encode(word));
        }
        let mut wire = vec![false; CCH_WIRE_BITS];
        for i in 0..12 {
            for j in 0..6 {
                wire[i * 6 + j] = coded[j * 12 + i];
            }
        }
        scramble(&wire)
    }

    fn encode_end(info: &[bool], key_offset: usize) -> Vec<bool> {
        let mut data = info.to_vec();
        data.extend(bits_of(u32::from(crc7(info)), 7));
        let mut wire = Vec::with_capacity(END_WIRE_BITS);
        for word in data.chunks(8) {
            wire.extend(hamming_encode(word));
        }
        let key = keystream(key_offset + END_WIRE_BITS);
        wire.iter()
            .enumerate()
            .map(|(i, &bit)| bit != key[key_offset + i])
            .collect()
    }

    fn iconv(bits: &[bool]) -> Vec<u8> {
        bits.chunks(2)
            .map(|pair| (u8::from(pair[0]) << 1) | pair.get(1).copied().map(u8::from).unwrap_or(0))
            .collect()
    }

    fn symbols_of(dibits: &[u8]) -> Vec<f32> {
        dibits
            .iter()
            .map(|&d| match d & 3 {
                1 => 3.0,
                0 => 1.0,
                2 => -1.0,
                _ => -3.0,
            })
            .collect()
    }

    struct HeaderSpec {
        mt: u8,
        called: u32,
        calling: u32,
        mode: u8,
        version: u8,
        format: u8,
        emergency: bool,
        mi_type: u8,
        mi_detail: u8,
    }

    fn header_info(spec: &HeaderSpec) -> Vec<bool> {
        let mut info = Vec::with_capacity(MI_INFO_BITS);
        info.extend(bits_of(u32::from(spec.mt), 4));
        info.extend(bits_of(spec.called, 24));
        info.extend(bits_of(spec.calling, 24));
        info.extend(bits_of(u32::from(spec.mode), 3));
        info.extend(bits_of(u32::from(spec.version), 2));
        info.extend(bits_of(u32::from(spec.format), 2));
        info.push(spec.emergency);
        info.push(false); // PM
        info.extend(bits_of(u32::from(spec.mi_type), 3));
        info.extend(bits_of(u32::from(spec.mi_detail), 8));
        assert_eq!(info.len(), MI_INFO_BITS);
        info
    }

    fn voice_payload(frame_number: u8, id_half: u16) -> Vec<bool> {
        let mut payload = Vec::with_capacity(CCH_INFO_BITS);
        payload.extend(bits_of(u32::from(frame_number), 2));
        payload.extend(bits_of(u32::from(id_half), 12));
        payload.extend(bits_of(1, 3)); // mode: voice and slow data
        payload.extend(bits_of(0, 2)); // version: clear
        payload.extend(bits_of(1, 2)); // format
        payload.push(false); // emergency
        payload.push(false); // reserved
        payload.extend(bits_of(0x1A2B3, 18)); // slow data
        assert_eq!(payload.len(), CCH_INFO_BITS);
        payload
    }

    fn header_frame(spec: &HeaderSpec, color_code: Option<u32>) -> Vec<u8> {
        let mi = iconv(&encode_mi(&header_info(spec)));
        let mut dibits = FS1.to_vec();
        dibits.extend(mi.iter().copied());
        let cc = color_code.unwrap_or(0x5D5D55);
        dibits.extend(iconv(&bits_of(cc, 24)));
        dibits.extend(mi);
        dibits
    }

    fn voice_frame(first: &[bool], second: &[bool], color_code: u32) -> Vec<u8> {
        let mut dibits = FS2.to_vec();
        dibits.extend(iconv(&encode_cch(first)));
        dibits.extend(vec![0u8; 144]); // TCH group 0
        dibits.extend(iconv(&bits_of(color_code, 24)));
        dibits.extend(iconv(&encode_cch(second)));
        dibits.extend(vec![0u8; 144]); // TCH group 1
        dibits
    }

    fn end_frame(end_type: u8, status: u8, run: bool) -> Vec<u8> {
        let mut info = Vec::with_capacity(END_INFO_BITS);
        info.extend(bits_of(u32::from(end_type), 2));
        info.extend(bits_of(0, 2)); // ARQ
        info.extend(bits_of(0, 4)); // Tx_WAIT
        info.extend(bits_of(u32::from(status), 5));
        info.extend(bits_of(0, 4)); // reserved
        assert_eq!(info.len(), END_INFO_BITS);
        let first = encode_end(&info, 0);
        let second = if run {
            encode_end(&info, END_WIRE_BITS)
        } else {
            encode_end(&info, 0)
        };
        let mut dibits = FS3.to_vec();
        dibits.extend(iconv(&first));
        dibits.extend(iconv(&second));
        dibits
    }

    fn decode_dibits_only(dibits: &[u8]) -> Vec<DvFrame> {
        let mut out = Vec::new();
        decode_dibits(
            &dibits.iter().map(|d| d & 3).collect::<Vec<_>>(),
            2400.0,
            false,
            &mut out,
        );
        out
    }

    #[test]
    fn crc_conventions_match_the_off_air_recording() {
        // The first header MI of the sigidwiki recording behind dsd-neo's
        // dpmr.iq: 057FFFF57FFFF02708 with CRC-8 E6 (zero preset, MSB first).
        let info = [
            0x0u32, 0x5, 0x7, 0xF, 0xF, 0xF, 0xF, 0x5, 0x7, 0xF, 0xF, 0xF, 0xF, 0x0, 0x2, 0x7, 0x0,
            0x8,
        ];
        let mut bits = Vec::new();
        for nibble in info {
            bits.extend(bits_of(nibble, 4));
        }
        assert_eq!(bits.len(), MI_INFO_BITS);
        assert_eq!(crc8(&bits), 0xE6);

        // Its end frame: END 00200 with CRC-7 16.
        let end = bits_of(0x00200, END_INFO_BITS);
        assert_eq!(crc7(&end), 0x16);
    }

    #[test]
    fn header_reports_called_and_calling_stations() {
        let spec = HeaderSpec {
            mt: 0,
            called: CALLED_ID,
            calling: CALLING_ID,
            mode: 2,
            version: 0,
            format: 1,
            emergency: false,
            mi_type: 0,
            mi_detail: 0,
        };
        let dibits = header_frame(&spec, Some(0x5D5D55));
        let frames = decode_dibits_only(&dibits);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("header not decoded");
        assert_eq!(frame.metadata.destination_id, Some(CALLED_ID));
        assert_eq!(frame.metadata.source_id, Some(CALLING_ID));
        assert_eq!(
            frame.metadata.destination.as_deref(),
            Some(air_interface_id_string(CALLED_ID).as_str())
        );
        assert_eq!(frame.metadata.color_code, Some(12));
        assert_eq!(frame.metadata.encrypted, Some(false));
        assert_eq!(frame.metadata.emergency, Some(false));
        assert!(
            frame.frame_type.contains("Comms Start"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("color=12"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn redundant_mi_and_end_copies_sum_corrections() {
        let spec = HeaderSpec {
            mt: 0,
            called: CALLED_ID,
            calling: CALLING_ID,
            mode: 0,
            version: 0,
            format: 1,
            emergency: false,
            mi_type: 0,
            mi_detail: 0,
        };
        let mut dibits = header_frame(&spec, Some(0x5D5D55));
        // Flip one bit in the second MI copy (after FS1, MI0: 60 dibits and
        // colour code: 12 dibits); Hamming(12,8) corrects it.
        let second_mi = FS1.len() + 60 + 12;
        dibits[second_mi + 7] ^= 1;
        let frames = decode_dibits_only(&dibits);
        let header = frames
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("header not decoded");
        assert_eq!(header.corrected_errors, 1);

        let mut end = end_frame(0, 0, false);
        // Flip one bit in the second END copy.
        end[FS3.len() + END_WIRE_BITS / 2 + 5] ^= 1;
        let frames = decode_dibits_only(&end);
        let end_frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("end"))
            .expect("end frame not decoded");
        assert_eq!(end_frame.corrected_errors, 1);
    }

    #[test]
    fn header_reports_scrambling_and_emergency() {
        let spec = HeaderSpec {
            mt: 0,
            called: CALLED_ID,
            calling: CALLING_ID,
            mode: 0,
            version: 3,
            format: 1,
            emergency: true,
            mi_type: 0,
            mi_detail: 0,
        };
        let frames = decode_dibits_only(&header_frame(&spec, None));
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("header not decoded");
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.emergency, Some(true));
        assert!(
            frame.frame_type.contains("scrambled"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn powersave_headers_are_labelled_and_counted() {
        // Nine Communications_Start headers back to back, eight powersave
        // wake-ups counting 8 down to 1, then the normal header.
        let mut dibits = filler(80);
        for h in 0..9 {
            let spec = HeaderSpec {
                mt: 0,
                called: 0x57FFFF,
                calling: 0x57FFFF,
                mode: 0,
                version: 0,
                format: 1,
                emergency: false,
                mi_type: if h < 8 { 7 } else { 0 },
                mi_detail: if h < 8 { 8u8.saturating_sub(h) } else { 0 },
            };
            dibits.extend(header_frame(&spec, None));
            dibits.extend(filler(36)); // one message frame is 192 symbols
        }
        let frames = decode_dibits_only(&dibits);
        let headers: Vec<_> = frames
            .iter()
            .filter(|f| f.frame_type.starts_with("header"))
            .collect();
        assert_eq!(headers.len(), 9, "{:?}", frames);
        assert!(headers[0].frame_type.contains("powersave WU=8"));
        assert!(headers[7].frame_type.contains("powersave WU=1"));
        assert!(!headers[8].frame_type.contains("powersave"));
        assert_eq!(headers[0].metadata.destination_id, Some(0x57FFFF));
    }

    #[test]
    fn voice_frame_binds_called_and_calling_identities() {
        let called = voice_frame(
            &voice_payload(0, (CALLED_ID >> 12) as u16),
            &voice_payload(1, CALLED_ID as u16),
            0x5D5D55,
        );
        let calling = voice_frame(
            &voice_payload(2, (CALLING_ID >> 12) as u16),
            &voice_payload(3, CALLING_ID as u16),
            0x5D5D55,
        );
        let mut dibits = called;
        dibits.extend(filler(50));
        dibits.extend(calling);
        let frames = decode_dibits_only(&dibits);
        let voices: Vec<_> = frames
            .iter()
            .filter(|f| f.frame_type.starts_with("voice"))
            .collect();
        assert_eq!(voices.len(), 2, "{:?}", frames);
        assert_eq!(voices[0].metadata.destination_id, Some(CALLED_ID));
        assert_eq!(voices[0].metadata.source_id, None);
        assert_eq!(voices[0].metadata.color_code, Some(12));
        assert_eq!(voices[1].metadata.source_id, Some(CALLING_ID));
        assert_eq!(voices[1].metadata.destination_id, None);
        assert!(
            voices[0].frame_type.contains("CCH OK/OK"),
            "{}",
            voices[0].frame_type
        );
    }

    #[test]
    fn voice_codewords_follow_the_traffic_channel_groups() {
        let mut dibits = voice_frame(&voice_payload(0, 0x456), &voice_payload(1, 0x789), 0x5D5D55);
        for i in 0..TCH_DIBITS {
            dibits[TCH_GROUP_AT[0] + i] = (i % 4) as u8;
            dibits[TCH_GROUP_AT[1] + i] = ((i + 2) % 4) as u8;
        }
        let payload = pack_bits_msb(&dibit_bits(&dibits));
        // One damaged sync symbol is accepted, as the frame decoder does.
        let mut damaged = dibits.clone();
        damaged[4] ^= 1;
        assert!(voice_codewords(&pack_bits_msb(&dibit_bits(&damaged))).is_some());
        let words = voice_codewords(&payload).expect("voice codewords");
        for (frame, word) in words.iter().enumerate() {
            let start = TCH_GROUP_AT[frame / 4] + (frame % 4) * 36;
            for dibit in 0..36 {
                let expected = dibits[start + dibit];
                assert_eq!(word[2 * dibit], expected & 2 != 0);
                assert_eq!(word[2 * dibit + 1], expected & 1 != 0);
            }
        }
    }

    #[test]
    fn voice_codewords_reject_a_non_voice_payload() {
        let header = header_frame(
            &HeaderSpec {
                mt: 0,
                called: CALLED_ID,
                calling: CALLING_ID,
                mode: 0,
                version: 0,
                format: 1,
                emergency: false,
                mi_type: 0,
                mi_detail: 0,
            },
            None,
        );
        let payload = pack_bits_msb(&dibit_bits(&header));
        assert_eq!(voice_codewords(&payload), None);
        // Too short for a voice frame.
        assert_eq!(voice_codewords(&payload[..20]), None);
    }

    #[test]
    fn voice_frame_reports_one_good_cch_half() {
        let mut dibits = voice_frame(&voice_payload(0, 0x456), &voice_payload(1, 0x123), 0x5D5D55);
        // Destroy the second CCH half's code so only the first can pass.
        for i in 0..16 {
            dibits[FS2.len() + 192 + i] ^= 3;
        }
        let frames = decode_dibits_only(&dibits);
        let voice = frames
            .iter()
            .find(|f| f.frame_type.starts_with("voice"))
            .expect("voice frame not decoded");
        assert!(
            voice.frame_type.contains("CCH OK/ERR"),
            "{}",
            voice.frame_type
        );
        // One half cannot bind the 24-bit identity.
        assert_eq!(voice.metadata.destination_id, None);
        assert_eq!(voice.metadata.source_id, None);
    }

    #[test]
    fn bad_crc_is_not_reported() {
        // Corrupt both MI copies so neither CRC-8 can pass: the first two
        // dibits of each copy (four bit errors in one Hamming word).
        let mut dibits = header_frame(
            &HeaderSpec {
                mt: 0,
                called: CALLED_ID,
                calling: CALLING_ID,
                mode: 0,
                version: 0,
                format: 1,
                emergency: false,
                mi_type: 0,
                mi_detail: 0,
            },
            None,
        );
        for base in [FS1.len(), FS1.len() + 60 + 12] {
            for i in 0..16 {
                dibits[base + i] ^= 3;
            }
        }
        assert!(
            !decode_dibits_only(&dibits)
                .iter()
                .any(|f| f.frame_type.starts_with("header")),
            "a corrupt MI must not decode"
        );

        // Corrupt both CCH halves of a voice frame the same way.
        let mut voice = voice_frame(&voice_payload(0, 0x456), &voice_payload(1, 0x789), 0x5D5D55);
        for base in [FS2.len(), FS2.len() + 192] {
            for i in 0..16 {
                voice[base + i] ^= 3;
            }
        }
        assert!(
            !decode_dibits_only(&voice)
                .iter()
                .any(|f| f.frame_type.starts_with("voice")),
            "a corrupt CCH must not decode"
        );
    }

    #[test]
    fn end_frame_decodes_status() {
        let frames = decode_dibits_only(&end_frame(1, 21, false));
        let end = frames
            .iter()
            .find(|f| f.frame_type.starts_with("end"))
            .expect("end frame not decoded");
        assert!(end.frame_type.contains("status=21"), "{}", end.frame_type);

        // The one-run reading of the second copy (7.7) decodes too.
        let frames = decode_dibits_only(&end_frame(0, 0, true));
        assert!(frames.iter().any(|f| f.frame_type.starts_with("end")));
    }

    #[test]
    fn inverted_polarity_is_decoded_and_flagged() {
        let mut dibits = header_frame(
            &HeaderSpec {
                mt: 0,
                called: CALLED_ID,
                calling: CALLING_ID,
                mode: 0,
                version: 0,
                format: 1,
                emergency: false,
                mi_type: 0,
                mi_detail: 0,
            },
            None,
        );
        for d in &mut dibits {
            *d ^= 2;
        }
        let symbols = symbols_of(&dibits);
        let frames = decode(&symbols, 2400.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("inverted header not decoded");
        assert!(frame.inverted);
        assert_eq!(frame.metadata.destination_id, Some(CALLED_ID));
    }

    #[test]
    fn frame_time_is_symbol_exact() {
        let mut dibits = filler(2400); // one second at 2400 symbols/s
        dibits.extend(header_frame(
            &HeaderSpec {
                mt: 0,
                called: CALLED_ID,
                calling: CALLING_ID,
                mode: 0,
                version: 0,
                format: 1,
                emergency: false,
                mi_type: 0,
                mi_detail: 0,
            },
            None,
        ));
        let frames = decode_dibits_only(&dibits);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("header after one second not decoded");
        assert!((frame.time_s - 1.0).abs() < 1e-9, "time {}", frame.time_s);
    }

    #[test]
    fn dialled_strings_follow_the_standard() {
        assert_eq!(air_interface_id_string(0xF8_33A6), "*******");
        assert_eq!(air_interface_id_string(0xF8_339C), "0******");
        assert_eq!(air_interface_id_string(0x1_000000), "#1000000");
        // The reference vectors choose IDs that dial as 1234567 and 7654321.
        assert_eq!(air_interface_id_string(CALLED_ID), "1234567");
        assert_eq!(air_interface_id_string(CALLING_ID), "7654321");
    }

    #[test]
    fn colour_code_table_is_consistent() {
        // Every standard code has its low dibit bit set; the forced bit must
        // not change a code.
        for (expected, &code) in COLOR_CODES.iter().enumerate() {
            assert_eq!(code | 0x55_5555, code, "code {code:06X}");
            assert_eq!(color_code(&bits_of(code, 24)), Some(expected as u8));
        }
        // A code outside the table has no colour code.
        assert_eq!(color_code(&bits_of(0x00_0000, 24)), None);
    }
}
