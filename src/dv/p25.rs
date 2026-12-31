//! P25 Phase 1 decoder (C4FM, 4800 symbols/s).
//!
//! P25 Phase 1 uses 4-level C4FM at 4800 symbols/s.  Each frame begins with a
//! 48-bit frame sync and a 64-bit Network ID (NID).  The NID carries a 12-bit
//! Network Access Code and a 4-bit Data Unit ID; it is protected by a
//! shortened BCH(63,16) code plus an overall parity bit.
//!
//! This decoder recovers the sync, NID, NAC and data-unit type.  The voice
//! frames themselves are IMBE-coded and are exposed as payload bits.  On
//! LDU1 frames the link control word (LCW) is also decoded: its 24 10-bit
//! Hamming(10,6) codewords are spread through the frame, then protected by a
//! shortened Reed-Solomon RS(24,12) code over GF(2^6).  The group voice
//! channel user format (LCO 0) yields source and talkgroup IDs.

use crate::bits::pack_bits_msb;
use crate::dv::demod::{bits_at, dibits_from_4fsk, pack_bit_words};
use crate::dv::fec::{crc16_ccitt, golay24_decode_data};
use crate::dv::{DvFrame, DvMetadata, DvMode};

/// P25 Phase 1 frame sync.
const SYNC_BITS: u64 = 0x5575_F5FF_77FF;
const SYNC_LEN: usize = 48;
/// Off-air syncs commonly carry several bit errors.  A tolerant sync is
/// accepted only when the frame's payload also passes its own FEC/CRC.
const MAX_SYNC_ERRORS: u32 = 10;
const NID_START: usize = 48;
const NID_END: usize = 114;

/// BCH(63,16) generator polynomial coefficients (constant term first).
const BCH_G: [u8; 48] = [
    1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1,
    0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1,
];

/// Data unit identifiers.
const DUID_NAMES: [(&str, u8); 7] = [
    ("header", 0x0),
    ("terminator", 0x3),
    ("LDU1", 0x5),
    ("TSDU", 0x7),
    ("LDU2", 0xA),
    ("PDU", 0xC),
    ("terminator with LC", 0xF),
];

/// Decode P25 Phase 1 from 4800-symbol/s 4FSK symbols.
pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    let mut state = P25State::default();
    decode_with_state(symbols, symbol_rate, &mut state)
}

/// Decode with caller-owned state so IDEN_UP bands survive across windows.
pub fn decode_with_state(symbols: &[f32], symbol_rate: f64, state: &mut P25State) -> Vec<DvFrame> {
    if symbols.len() < 80 {
        return Vec::new();
    }
    let base = dibits_from_4fsk(symbols);
    let inverted_dibits: Vec<u8> = base.iter().map(|d| d ^ 2).collect();
    decode_with_dibits(&base, &inverted_dibits, symbol_rate, state)
}

/// Decode from pre-fitted 4FSK dibits (normal and inverted) so callers that
/// try several modes on the same symbol stream only run the level fit once.
pub(crate) fn decode_with_dibits(
    dibits: &[u8],
    inverted_dibits: &[u8],
    symbol_rate: f64,
    state: &mut P25State,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_dibits(dibits, symbol_rate, false, &mut out, &mut state.idens);
    decode_dibits(
        inverted_dibits,
        symbol_rate,
        true,
        &mut out,
        &mut state.idens,
    );
    out
}

fn dibit_bits(dibits: &[u8]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(dibits.len() * 2);
    for &d in dibits {
        bits.push((d >> 1) & 1 != 0);
        bits.push(d & 1 != 0);
    }
    bits
}

/// Frequency-band definition learned from an IDEN_UP TSBK or a Phase 2 MAC
/// IDEN_UPDATE message.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Iden {
    pub(crate) base_hz: u64,
    pub(crate) spacing_hz: u32,
    pub(crate) offset_hz: i64,
    /// Timeslots per carrier (1 for FDMA, 2 or 4 for TDMA).
    pub(crate) timeslots: u8,
}

/// State retained between streaming decode windows.
#[derive(Clone, Debug, Default)]
pub struct P25State {
    /// Band definitions learned from IDEN_UP TSBKs.  Carrying them lets a
    /// grant decoded in a later window resolve its channel to a frequency.
    idens: [Option<Iden>; 16],
}

/// Read an MSB-first bit field from a 12-byte TSBK block.
fn tsbk_bits(block: &[u8; 12], start: usize, len: usize) -> u32 {
    let mut value = 0u32;
    for i in start..start + len {
        value = (value << 1) | u32::from((block[i / 8] >> (7 - i % 8)) & 1);
    }
    value
}

/// Resolve a 16-bit channel (4-bit band, 12-bit number) to a downlink
/// frequency using the learned IDEN_UP table.
pub(crate) fn channel_frequency(idens: &[Option<Iden>; 16], channel: u16) -> Option<u64> {
    let band = usize::from((channel >> 12) & 0x0F);
    let number = u64::from(channel & 0x0FFF);
    let iden = idens[band]?;
    let carrier = number / u64::from(iden.timeslots.max(1));
    Some(iden.base_hz + u64::from(iden.spacing_hz) * carrier)
}

/// Uplink frequency: the downlink plus the band's signed transmit offset.
/// Returns `None` when the band has no transmit offset.
pub(crate) fn uplink_frequency(idens: &[Option<Iden>; 16], channel: u16) -> Option<u64> {
    let band = usize::from((channel >> 12) & 0x0F);
    let iden = idens[band]?;
    if iden.offset_hz == 0 {
        return None;
    }
    let downlink = channel_frequency(idens, channel)? as i64;
    let uplink = downlink + iden.offset_hz;
    (uplink >= 0).then_some(uplink as u64)
}

/// Decode the TSBKs in a TSDU (DUID 0x7) frame: three 196-bit trellis blocks
/// of 12 bytes each, every one protected by CRC-16.
fn decode_tsdus(
    frame: &[bool],
    pos: usize,
    symbol_rate: f64,
    inverted: bool,
    idens: &mut [Option<Iden>; 16],
    out: &mut Vec<DvFrame>,
) -> bool {
    let stripped = strip_status_bits(frame);
    let Some(body) = stripped.get(112..) else {
        return false;
    };
    let mut any = false;
    for index in 0..3 {
        let Some(chunk) = body.get(index * 196..(index + 1) * 196) else {
            break;
        };
        let Some(block) = p25_block_deinterleave(chunk) else {
            break;
        };
        if p25_crc16(&block) != 0 {
            break;
        }
        any = true;
        dispatch_tsbk(&block, pos, symbol_rate, inverted, idens, out);
        if block[0] & 0x80 != 0 {
            break;
        }
    }
    any
}

/// P25 telephone digit (4-bit) to text.
fn telephone_digit(value: u8) -> char {
    match value {
        0..=9 => (b'0' + value) as char,
        10 => '*',
        11 => '#',
        12 => '-',
        13 => 'F', // hook flash
        14 => ',', // pause
        _ => ' ',  // escape / no digit
    }
}

/// P25 response codes (0..=3) as text.
fn response_name(value: u32) -> &'static str {
    match value {
        0 => "ACCEPTED",
        1 => "FAILED",
        2 => "DENIED",
        3 => "REFUSED",
        _ => "UNKNOWN",
    }
}

/// Turn one CRC-valid TSBK into a frame and update any learned state.
/// Set call flags from P25 service options: bit 7 emergency, bit 6 encrypted.
fn apply_service_flags(service: u8, frame: &mut DvFrame) {
    if service & 0x80 != 0 {
        frame.metadata.emergency = Some(true);
    }
    if service & 0x40 != 0 {
        frame.metadata.encrypted = Some(true);
    }
}

fn dispatch_tsbk(
    block: &[u8; 12],
    pos: usize,
    symbol_rate: f64,
    inverted: bool,
    idens: &mut [Option<Iden>; 16],
    out: &mut Vec<DvFrame>,
) {
    let op = block[0] & 0x3F;
    let new_frame = |frame_type: String| {
        let mut frame = DvFrame::new(
            DvMode::P25Phase1,
            pos as f64 / (2.0 * symbol_rate),
            frame_type,
        );
        frame.inverted = inverted;
        frame.payload = block.to_vec();
        frame
    };
    let mfid = block[1];
    let u16b = |at: usize| -> u16 { (u16::from(block[at]) << 8) | u16::from(block[at + 1]) };
    let u24b = |at: usize| -> u32 {
        (u32::from(block[at]) << 16) | (u32::from(block[at + 1]) << 8) | u32::from(block[at + 2])
    };
    let wacn_24 = || -> u32 {
        (u32::from(block[3]) << 12) | (u32::from(block[4]) << 4) | (u32::from(block[5]) >> 4)
    };
    let sysid_44 = || -> u16 { (u16::from(block[5] & 0x0F) << 8) | u16::from(block[6]) };
    // TSBK octet 0 is LB/protect/opcode.  A set protect bit means an inbound
    // ISP-protected subscriber message; it must never be interpreted as an
    // outbound grant or channel assignment.
    if block[0] & 0x40 != 0 {
        match mfid {
            0..=1 => {
                let source = u24b(7);
                let target = u24b(4);
                let set_ids = |frame: &mut DvFrame, has_source: bool, has_target: bool| {
                    if has_source {
                        frame.metadata.source_id = Some(source);
                    }
                    if has_target {
                        frame.metadata.destination_id = Some(target);
                    }
                };
                let frame = match op {
                    0x00 => {
                        let svc = block[2];
                        let group = u16b(5);
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Group Voice Service Request (inbound) FM={source} Group={group} SVC=0x{svc:02X}"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(group));
                        frame.metadata.destination_id = Some(u32::from(group));
                        frame
                    }
                    0x04 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Unit-to-Unit Voice Service Request (inbound) FM={source} TO={target} SVC=0x{:02X}",
                            block[2]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x05 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Unit-to-Unit Answer Response (inbound) FM={source} TO={target} SVC=0x{:02X} RESPONSE=0x{:02X}",
                            block[2], block[3]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x08 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Telephone Interconnect Explicit Dial Request (inbound) FM={source} TO={target} SVC=0x{:02X}",
                            block[2]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x09 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Telephone Interconnect PSTN Request (inbound) FM={source} TO={target} SVC=0x{:02X}",
                            block[2]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x0A => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Telephone Interconnect Answer Response (inbound) FM={source} TO={target} SVC=0x{:02X} RESPONSE=0x{:02X}",
                            block[2], block[3]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x10 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Individual Data Service Request (inbound) FM={source} TO={target} SVC=0x{:02X}",
                            block[2]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x11 => {
                        let svc = block[2];
                        let group = u16b(5);
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Group Data Service Request (inbound) FM={source} Group={group} SVC=0x{svc:02X}"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(group));
                        frame.metadata.destination_id = Some(u32::from(group));
                        frame
                    }
                    0x12 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected SNDCP Data Channel Request (inbound) FM={source} DSO=0x{:02X} DAC=0x{:04X}",
                            block[2],
                            u16b(3)
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    0x13 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected SNDCP Data Page Response (inbound) FM={source} DSO=0x{:02X} RESPONSE=0x{:02X} DAC=0x{:04X}",
                            block[2],
                            block[3],
                            u16b(4)
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    0x14 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected SNDCP Reconnect Request (inbound) FM={source} DSO=0x{:02X} DAC=0x{:04X} DATA_TO_SEND={}",
                            block[2],
                            u16b(3),
                            (block[5] & 0x80) != 0
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    0x18 | 0x19 => {
                        let label = if op == 0x18 {
                            "Status Update Request"
                        } else {
                            "Status Query Response"
                        };
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected {label} (inbound) FM={source} TO={target} USER_STATUS=0x{:02X} UNIT_STATUS=0x{:02X}",
                            block[2], block[3]
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x1A => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Status Query Request (inbound) FM={source} TO={target}"
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x1C => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Message Update Request (inbound) FM={source} TO={target} SHORT_DATA=0x{:04X}",
                            u16b(2)
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x1F => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Call Alert Request (inbound) FM={source} TO={target}"
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x20 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Unit Acknowledge Response (inbound) FM={source} TO={target} ACK_SVC=0x{:02X}",
                            block[2] & 0x3F
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x23 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Cancel Service Request (inbound) FM={source} VALID={} SVC=0x{:02X} REASON=0x{:02X} INFO=0x{:06X}",
                            (block[2] & 0x80) != 0,
                            block[2] & 0x3F,
                            block[3],
                            u24b(4)
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.destination_id = Some(target);
                        frame
                    }
                    0x24 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Extended Function Response (inbound) FM={source} FUNC=0x{:04X} ARG=0x{:06X}",
                            u16b(2),
                            u24b(4)
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    0x27 => {
                        let group = u16b(5);
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Emergency Alarm Request (inbound) FM={source} Group={group} emergency"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(group));
                        frame.metadata.destination_id = Some(u32::from(group));
                        frame.metadata.emergency = Some(true);
                        frame
                    }
                    0x28 => {
                        // The Group Affiliation Request carries a 12-bit
                        // SYSID in block[3] low nibble + block[4], then the
                        // group at block[5..7] and source at [7..10].
                        let sysid = ((u16::from(block[3]) & 0x0F) << 8) | u16::from(block[4]);
                        let group = u16b(5);
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Group Affiliation Request (inbound) FM={source} SYSID=0x{sysid:03X} Group={group}"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(group));
                        frame.metadata.destination_id = Some(u32::from(group));
                        frame
                    }
                    0x29 => {
                        let announce = u16b(3);
                        let group = u16b(5);
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Group Affiliation Query Response (inbound) FM={source} AnnouncementGroup={announce} Group={group}"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(group));
                        frame
                    }
                    0x2B | 0x2C | 0x2D | 0x30 | 0x32 => {
                        let (label, emergency, capability, lra, group) = match op {
                            0x2B => ("Unit De-Registration Request", false, 0u8, 0u8, 0u16),
                            0x2C => (
                                "Unit Registration Request",
                                block[2] & 0x80 != 0,
                                block[2] & 0x7F,
                                0,
                                0,
                            ),
                            0x2D => (
                                "Location Registration Request",
                                block[2] & 0x80 != 0,
                                block[2] & 0x7F,
                                block[4],
                                u16b(5),
                            ),
                            0x30 => ("Protection Parameter Request", false, 0, 0, 0),
                            _ => ("Identifier/Frequency Band Update Request", false, 0, 0, 0),
                        };
                        let mut text = format!(
                            "TSBK ISP Protected {label} (inbound) FM={source} WACN=0x{:05X} SYSID=0x{:03X}",
                            wacn_24(),
                            sysid_44()
                        );
                        if matches!(op, 0x2C | 0x2D) {
                            text.push_str(&format!(
                                " EMERGENCY={emergency} CAPABILITY=0x{capability:02X}"
                            ));
                        }
                        if op == 0x2D {
                            text.push_str(&format!(" LRA=0x{lra:02X} Group={group}"));
                        }
                        let mut frame = new_frame(text);
                        frame.metadata.source_id = Some(source);
                        if emergency {
                            frame.metadata.emergency = Some(true);
                        }
                        if op == 0x2D {
                            frame.metadata.talkgroup = Some(u32::from(group));
                        }
                        frame
                    }
                    0x2E | 0x2F => {
                        let label = if op == 0x2E {
                            "Authentication Query (obsolete)"
                        } else {
                            "Authentication Response (obsolete)"
                        };
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected {label} (inbound) FM={source} TO={target}"
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x36 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Roaming Address Request (inbound) FM={source} TO={target}"
                        ));
                        set_ids(&mut frame, true, true);
                        frame
                    }
                    0x37 => {
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Roaming Address Response (inbound) FM={source} WACN=0x{:05X} SYSID=0x{:03X} MSN={} FINAL={}",
                            wacn_24(),
                            sysid_44(),
                            block[2] & 0x0F,
                            block[2] & 0x80 != 0
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    0x38..=0x3B => {
                        let raw: Vec<String> =
                            block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                        let mut frame = new_frame(format!(
                            "TSBK ISP Protected Authentication Message (inbound) OP=0x{op:02X} FM={source} DATA={}",
                            raw.join("")
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    _ => {
                        let raw: Vec<String> =
                            block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                        new_frame(format!(
                            "TSBK ISP Protected/Inbound op=0x{op:02X} data={}",
                            raw.join("")
                        ))
                    }
                };
                out.push(frame);
            }
            0x90 => {
                let source = u24b(7);
                let frame = match op {
                    0x00 => {
                        let svc = block[2];
                        let sg = u16b(5);
                        let mut frame = new_frame(format!(
                            "TSBK MFID90 ISP Protected Group Regroup Voice Request (inbound) FM={source} SG={sg} SVC=0x{svc:02X}"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(sg));
                        frame
                    }
                    0x01 => {
                        let function = u16b(2);
                        let argument = u24b(4);
                        let mut frame = new_frame(format!(
                            "TSBK MFID90 ISP Protected Extended Function Response (inbound) FM={source} FUNC=0x{function:04X} ARG=0x{argument:06X}"
                        ));
                        frame.metadata.source_id = Some(source);
                        frame
                    }
                    _ => {
                        let raw: Vec<String> =
                            block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                        new_frame(format!(
                            "TSBK MFID90 ISP Protected op=0x{op:02X} data={}",
                            raw.join("")
                        ))
                    }
                };
                out.push(frame);
            }
            _ => {
                let raw: Vec<String> = block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                out.push(new_frame(format!(
                    "TSBK Vendor MFID 0x{mfid:02X} ISP Protected op=0x{op:02X} data={}",
                    raw.join("")
                )));
            }
        }
        return;
    }
    if mfid == 0x90 {
        match op {
            0x00 | 0x01 => {
                let sg = u16b(2);
                let groups: Vec<String> = [u16b(4), u16b(6), u16b(8)]
                    .into_iter()
                    .filter(|group| *group != 0)
                    .map(|group| group.to_string())
                    .collect();
                let label = if op == 0x00 { "Add" } else { "Delete" };
                let frame = new_frame(format!(
                    "TSBK MFID90 Group Regroup {label} Command sg={sg} ga=[{}]",
                    groups.join(", ")
                ));
                out.push(frame);
            }
            0x02 => {
                let svc = block[2];
                let channel = u16b(3);
                let sg = u16b(5);
                let src = u24b(7);
                let frequency = channel_frequency(idens, channel);
                let uplink = uplink_frequency(idens, channel);
                let mut frame = new_frame(format!(
                    "TSBK MFID90 Group Regroup Channel Grant ch=0x{channel:04X} sg={sg} src={src} svc=0x{svc:02X}"
                ));
                apply_service_flags(svc, &mut frame);
                frame.metadata.talkgroup = Some(u32::from(sg));
                frame.metadata.destination_id = Some(u32::from(sg));
                frame.metadata.source_id = Some(src);
                frame.metadata.channel = Some(channel);
                if let Some(frequency) = frequency {
                    frame.metadata.frequency_hz = Some(frequency);
                    frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
                }
                if let Some(uplink) = uplink {
                    frame.metadata.uplink_hz = Some(uplink);
                    frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
                }
                out.push(frame);
            }
            0x03 => {
                let ch1 = u16b(2);
                let sg1 = u16b(4);
                let ch2 = u16b(6);
                let sg2 = u16b(8);
                let frequency = channel_frequency(idens, ch1);
                let uplink = uplink_frequency(idens, ch1);
                let mut frame = new_frame(format!(
                    "TSBK MFID90 Group Regroup Channel Grant Update ch=0x{ch1:04X} sg={sg1} ch_b=0x{ch2:04X} sg_b={sg2}"
                ));
                frame.metadata.talkgroup = Some(u32::from(sg1));
                frame.metadata.destination_id = Some(u32::from(sg1));
                frame.metadata.channel = Some(ch1);
                if let Some(frequency) = frequency {
                    frame.metadata.frequency_hz = Some(frequency);
                    frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
                }
                if let Some(uplink) = uplink {
                    frame.metadata.uplink_hz = Some(uplink);
                    frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
                }
                out.push(frame);
            }
            0x04 => {
                let class_id = block[2];
                let operand = block[3];
                let argument = u24b(4);
                let target = u24b(7);
                let mut text = format!(
                    "TSBK MFID90 Extended Function Command class=0x{class_id:02X} operand=0x{operand:02X} argument={argument} target={target}"
                );
                if class_id == 0x02 && operand == 0x00 {
                    text.push_str(" create-supergroup");
                } else if class_id == 0x02 && operand == 0x01 {
                    text.push_str(" cancel-supergroup");
                }
                let mut frame = new_frame(text);
                frame.metadata.destination_id = Some(target);
                out.push(frame);
            }
            0x05 => {
                let raw: Vec<String> = block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                out.push(new_frame(format!(
                    "TSBK MFID90 Traffic Channel ID msg={}",
                    raw.join("")
                )));
            }
            0x06 | 0x07 => {
                let flags = block[2];
                let has_addl = flags & 0x80 != 0;
                let svc = flags & 0x3F;
                let reason = block[3];
                let addl = u24b(4);
                let target = u24b(7);
                let label = if op == 0x07 { "Deny" } else { "Queued" };
                let mut text = format!(
                    "TSBK MFID90 {label} Response svc=0x{svc:02X} reason=0x{reason:02X} target={target}"
                );
                if has_addl {
                    text.push_str(&format!(" addl=0x{addl:06X}"));
                }
                let mut frame = new_frame(text);
                frame.metadata.destination_id = Some(target);
                out.push(frame);
            }
            0x08 => {
                let svc = block[2] & 0x3F;
                let source = u24b(4);
                let target = u24b(7);
                let mut frame = new_frame(format!(
                    "TSBK MFID90 Acknowledge Response svc=0x{svc:02X} target={target} src={source}"
                ));
                frame.metadata.source_id = Some(source);
                frame.metadata.destination_id = Some(target);
                out.push(frame);
            }
            0x09 => {
                let mk = block[2] >> 4;
                let ms = block[3];
                let value = u16b(4);
                out.push(new_frame(format!(
                    "TSBK MFID90 Scan Marker Broadcast mk={mk} ms={ms} value={value}"
                )));
            }
            0x0A => {
                let source = u24b(7);
                let mut frame = new_frame(format!(
                    "TSBK MFID90 Emergency Alarm Activation src={source} emergency"
                ));
                frame.metadata.source_id = Some(source);
                frame.metadata.emergency = Some(true);
                out.push(frame);
            }
            0x0B => {
                let mut cwid = String::new();
                for field in 0..8 {
                    let mut value = 0u8;
                    let bit_start = field * 6;
                    for bit in 0..6 {
                        let bit_index = bit_start + bit;
                        let octet = block[2 + (bit_index / 8)];
                        let shift = 7 - (bit_index % 8);
                        value = (value << 1) | ((octet >> shift) & 1);
                    }
                    if value != 0 {
                        cwid.push((value + 43) as char);
                    }
                }
                let channel = u16b(8);
                let frequency = channel_frequency(idens, channel);
                let mut text = format!(
                    "TSBK MFID90 Control Channel Base Station ID ch=0x{channel:04X} cwid={}",
                    if cwid.is_empty() { "none" } else { &cwid }
                );
                if let Some(frequency) = frequency {
                    text.push_str(&format!(" freq_hz={frequency}"));
                }
                let mut frame = new_frame(text);
                frame.metadata.channel = Some(channel);
                frame.metadata.frequency_hz = frequency;
                out.push(frame);
            }
            0x0E => {
                let raw: Vec<String> = block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                out.push(new_frame(format!(
                    "TSBK MFID90 Control Channel Planned Shutdown msg={}",
                    raw.join("")
                )));
            }
            0x0F => {
                let raw: Vec<String> = block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                out.push(new_frame(format!(
                    "TSBK MFID90 Opcode 15 msg={}",
                    raw.join("")
                )));
            }
            0x16 => {
                let downlink = u16b(4);
                let uplink = u16b(6);
                let valid =
                    |channel: u16| (channel >> 12) & 0x0F != 0x0F && (channel & 0x0FFF) != 0x0FFF;
                let dl_valid = valid(downlink);
                let ul_valid = valid(uplink);
                let dl_freq = dl_valid
                    .then(|| channel_frequency(idens, downlink))
                    .flatten();
                let mut text = String::from("TSBK MFID90 TDMA Data Channel");
                if dl_valid {
                    text.push_str(&format!(" dl=0x{downlink:04X}"));
                }
                if ul_valid {
                    text.push_str(&format!(" ul=0x{uplink:04X}"));
                }
                if !dl_valid && !ul_valid {
                    text.push_str(" not-active");
                }
                if let Some(frequency) = dl_freq {
                    text.push_str(&format!(" freq_hz={frequency}"));
                }
                let mut frame = new_frame(text);
                if dl_valid {
                    frame.metadata.channel = Some(downlink);
                }
                frame.metadata.frequency_hz = dl_freq;
                out.push(frame);
            }
            _ => {
                let raw: Vec<String> = block[2..10].iter().map(|b| format!("{b:02X}")).collect();
                out.push(new_frame(format!(
                    "TSBK MFID90 op=0x{op:02X} msg={}",
                    raw.join("")
                )));
            }
        }
        return;
    }
    if mfid == 0xA4 && op == 0x30 {
        let options = block[2];
        let tga = options >> 5;
        let ssn = options & 0x1F;
        let sg = (u16::from(block[3]) << 8) | u16::from(block[4]);
        let key_id = (u16::from(block[5]) << 8) | u16::from(block[6]);
        let alg = block[7];
        let wgid = (u16::from(block[8]) << 8) | u16::from(block[9]);
        let wuid = (u32::from(block[7]) << 16) | (u32::from(block[8]) << 8) | u32::from(block[9]);
        let mut text = format!(
            "TSBK MFID A4 Group Regroup Explicit Encryption Command sg={sg} key=0x{key_id:04X} {} {} ssn={ssn}",
            if tga & 0x04 != 0 {
                "Simulselect"
            } else {
                "Patch"
            },
            if tga & 0x01 != 0 {
                "Active"
            } else {
                "Inactive"
            }
        );
        if tga & 0x02 != 0 {
            text.push_str(&format!(" alg=0x{alg:02X} wgid={wgid}"));
        } else {
            text.push_str(&format!(" wuid={wuid}"));
        }
        out.push(new_frame(text));
        return;
    }
    if mfid >= 2 {
        let raw: Vec<String> = block[2..10].iter().map(|b| format!("{b:02X}")).collect();
        out.push(new_frame(format!(
            "TSBK Vendor MFID 0x{mfid:02X} op=0x{op:02X} msg={}",
            raw.join("")
        )));
        return;
    }
    match op {
        0x00 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let band = tsbk_bits(block, 24, 4) as u16;
            let number = tsbk_bits(block, 28, 12) as u16;
            let group = tsbk_bits(block, 40, 16) as u16;
            let source = tsbk_bits(block, 56, 24);
            let channel = (band << 12) | number;
            let mut frame = new_frame(format!(
                "TSBK GRP_V_CH_GRANT ch=0x{channel:04X} tg={group} src={source} svc=0x{service:02X}"
            ));
            apply_service_flags(service, &mut frame);
            frame.metadata.source_id = Some(source);
            frame.metadata.talkgroup = Some(u32::from(group));
            frame.metadata.destination_id = Some(u32::from(group));
            frame.metadata.channel = Some(channel);
            if let Some(frequency) = channel_frequency(idens, channel) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink_frequency(idens, channel) {
                frame.metadata.uplink_hz = Some(uplink);
                frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
            }
            out.push(frame);
        }
        0x02 | 0x03 => {
            let channel_a =
                (tsbk_bits(block, 16, 4) as u16) << 12 | tsbk_bits(block, 20, 12) as u16;
            let group_a = tsbk_bits(block, 32, 16) as u16;
            let channel_b =
                (tsbk_bits(block, 48, 4) as u16) << 12 | tsbk_bits(block, 52, 12) as u16;
            let group_b = tsbk_bits(block, 64, 16) as u16;
            let mut frame = new_frame(format!(
                "TSBK {} ch=0x{channel_a:04X} tg={group_a} ch_b=0x{channel_b:04X} tg_b={group_b}",
                if op == 0x02 {
                    "GRP_V_CH_GRANT_UPDT"
                } else {
                    "GRP_V_CH_GRANT_UPDT_EXP"
                }
            ));
            frame.metadata.talkgroup = Some(u32::from(group_a));
            frame.metadata.destination_id = Some(u32::from(group_a));
            frame.metadata.channel = Some(channel_a);
            if let Some(frequency) = channel_frequency(idens, channel_a) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink_frequency(idens, channel_a) {
                frame.metadata.uplink_hz = Some(uplink);
                frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
            }
            out.push(frame);
        }
        0x04 | 0x06 => {
            let band = tsbk_bits(block, 16, 4) as u16;
            let number = tsbk_bits(block, 20, 12) as u16;
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let channel = (band << 12) | number;
            let mut frame = new_frame(format!(
                "TSBK {} ch=0x{channel:04X} target={target} src={source}",
                if op == 0x04 {
                    "UU_V_CH_GRANT"
                } else {
                    "UU_V_CH_GRANT_UPDT"
                }
            ));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            frame.metadata.channel = Some(channel);
            if let Some(frequency) = channel_frequency(idens, channel) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink_frequency(idens, channel) {
                frame.metadata.uplink_hz = Some(uplink);
                frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
            }
            out.push(frame);
        }
        0x10 => {
            let channel = (tsbk_bits(block, 16, 4) as u16) << 12 | tsbk_bits(block, 20, 12) as u16;
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK IND_DATA_CH_GRANT ch=0x{channel:04X} target={target} src={source}"
            ));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            frame.metadata.channel = Some(channel);
            if let Some(frequency) = channel_frequency(idens, channel) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink_frequency(idens, channel) {
                frame.metadata.uplink_hz = Some(uplink);
                frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
            }
            out.push(frame);
        }
        0x11 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let channel = (tsbk_bits(block, 24, 4) as u16) << 12 | tsbk_bits(block, 28, 12) as u16;
            let group = tsbk_bits(block, 40, 16) as u16;
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK GRP_DATA_CH_GRANT ch=0x{channel:04X} tg={group} src={source} svc=0x{service:02X}"
            ));
            apply_service_flags(service, &mut frame);
            frame.metadata.source_id = Some(source);
            frame.metadata.talkgroup = Some(u32::from(group));
            frame.metadata.destination_id = Some(u32::from(group));
            frame.metadata.channel = Some(channel);
            if let Some(frequency) = channel_frequency(idens, channel) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink_frequency(idens, channel) {
                frame.metadata.uplink_hz = Some(uplink);
                frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
            }
            out.push(frame);
        }
        0x12 | 0x13 => {
            let channel_a =
                (tsbk_bits(block, 16, 4) as u16) << 12 | tsbk_bits(block, 20, 12) as u16;
            let group_a = tsbk_bits(block, 32, 16) as u16;
            let channel_b =
                (tsbk_bits(block, 48, 4) as u16) << 12 | tsbk_bits(block, 52, 12) as u16;
            let group_b = tsbk_bits(block, 64, 16) as u16;
            let mut frame = new_frame(format!(
                "TSBK {} ch=0x{channel_a:04X} tg={group_a} ch_b=0x{channel_b:04X} tg_b={group_b}",
                if op == 0x12 {
                    "GRP_DATA_CH_ANNCE"
                } else {
                    "GRP_DATA_CH_ANNCE_EXP"
                }
            ));
            frame.metadata.talkgroup = Some(u32::from(group_a));
            frame.metadata.destination_id = Some(u32::from(group_a));
            frame.metadata.channel = Some(channel_a);
            if let Some(frequency) = channel_frequency(idens, channel_a) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink_frequency(idens, channel_a) {
                frame.metadata.uplink_hz = Some(uplink);
                frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
            }
            out.push(frame);
        }
        0x05 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK UU_ANS_REQ svc=0x{service:02X} target={target} src={source}"
            ));
            apply_service_flags(service, &mut frame);
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x08 | 0x09 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let channel = (tsbk_bits(block, 24, 4) as u16) << 12 | tsbk_bits(block, 28, 12) as u16;
            let timer = tsbk_bits(block, 40, 16) as u16;
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK {} ch=0x{channel:04X} timer={timer} src={source} svc=0x{service:02X}",
                if op == 0x08 {
                    "TEL_INT_CH_GRANT"
                } else {
                    "TEL_INT_CH_GRANT_UPDT"
                }
            ));
            apply_service_flags(service, &mut frame);
            frame.metadata.source_id = Some(source);
            frame.metadata.channel = Some(channel);
            if let Some(frequency) = channel_frequency(idens, channel) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            out.push(frame);
        }
        0x0A => {
            let digits: String = (0..10)
                .map(|index| telephone_digit(tsbk_bits(block, 16 + index * 4, 4) as u8))
                .collect();
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK TEL_INT_ANS_REQ number={digits} target={target}"
            ));
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x14 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let downlink = (tsbk_bits(block, 24, 4) as u16) << 12 | tsbk_bits(block, 28, 12) as u16;
            let uplink = (tsbk_bits(block, 40, 4) as u16) << 12 | tsbk_bits(block, 44, 12) as u16;
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK SNDCP_DATA_CH_GRANT ch=0x{downlink:04X} uplink_ch=0x{uplink:04X} target={target} svc=0x{service:02X}"
            ));
            apply_service_flags(service, &mut frame);
            frame.metadata.destination_id = Some(target);
            frame.metadata.channel = Some(downlink);
            if let Some(frequency) = channel_frequency(idens, downlink) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(frequency) = channel_frequency(idens, uplink) {
                frame.metadata.uplink_hz = Some(frequency);
                frame
                    .frame_type
                    .push_str(&format!(" uplink_hz={frequency}"));
            }
            out.push(frame);
        }
        0x15 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let access = tsbk_bits(block, 40, 16) as u16;
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK SNDCP_DATA_PAGE svc=0x{service:02X} dac=0x{access:04X} target={target}"
            ));
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x16 => {
            let service = tsbk_bits(block, 16, 8) as u8;
            let autonomous = tsbk_bits(block, 24, 1) != 0;
            let requested = tsbk_bits(block, 25, 1) != 0;
            let downlink = (tsbk_bits(block, 32, 4) as u16) << 12 | tsbk_bits(block, 36, 12) as u16;
            let uplink = (tsbk_bits(block, 48, 4) as u16) << 12 | tsbk_bits(block, 52, 12) as u16;
            let access = tsbk_bits(block, 64, 16) as u16;
            let mut frame = new_frame(format!(
                "TSBK SNDCP_DATA_CH_ANNCE_EXP ch=0x{downlink:04X} uplink_ch=0x{uplink:04X} dac=0x{access:04X} svc=0x{service:02X} auto={} req={}",
                u8::from(autonomous),
                u8::from(requested)
            ));
            frame.metadata.channel = Some(downlink);
            if let Some(frequency) = channel_frequency(idens, downlink) {
                frame.metadata.frequency_hz = Some(frequency);
                frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(frequency) = channel_frequency(idens, uplink) {
                frame.metadata.uplink_hz = Some(frequency);
                frame
                    .frame_type
                    .push_str(&format!(" uplink_hz={frequency}"));
            }
            out.push(frame);
        }
        0x1A | 0x2A => {
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK {} target={target} src={source}",
                if op == 0x1A {
                    "STATUS_QUERY"
                } else {
                    "GRP_AFFIL_QUERY"
                }
            ));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x1C => {
            let message = tsbk_bits(block, 16, 16) as u16;
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK MESSAGE_UPDATE msg=0x{message:04X} target={target} src={source}"
            ));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x2D => {
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!("TSBK UNIT_REG_CMD target={target} src={source}"));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x2F => {
            let wacn = tsbk_bits(block, 24, 20);
            let system_id = tsbk_bits(block, 44, 12) as u16;
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK UNIT_DE_REG_ACK wacn=0x{wacn:05X} sysid=0x{system_id:03X} target={target}"
            ));
            frame.metadata.wacn = Some(wacn);
            frame.metadata.system_id = Some(system_id);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x28 => {
            let response = response_name(tsbk_bits(block, 22, 2));
            let global = tsbk_bits(block, 16, 1) != 0;
            let announcement = tsbk_bits(block, 24, 16) as u16;
            let group = tsbk_bits(block, 40, 16) as u16;
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK GRP_AFFIL_RESP {response} global={} tg={group} ann={announcement} target={target}",
                u8::from(global)
            ));
            frame.metadata.talkgroup = Some(u32::from(group));
            frame.metadata.destination_id = Some(u32::from(group));
            frame.metadata.source_id = Some(target);
            out.push(frame);
        }
        0x2C => {
            let response = response_name(tsbk_bits(block, 18, 2));
            let system_id = tsbk_bits(block, 20, 12) as u16;
            let source_id = tsbk_bits(block, 32, 24);
            let source_address = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK UNIT_REG_RESP {response} sysid=0x{system_id:03X} src_id={source_id}"
            ));
            if source_address != 0 && source_address != source_id {
                frame.frame_type.push_str(&format!(" src={source_address}"));
            }
            frame.metadata.system_id = Some(system_id);
            frame.metadata.source_id = Some(source_id);
            out.push(frame);
        }
        0x2B => {
            let response = response_name(tsbk_bits(block, 22, 2));
            let group = tsbk_bits(block, 24, 16) as u16;
            let rfss = tsbk_bits(block, 40, 8) as u8;
            let site = tsbk_bits(block, 48, 8) as u8;
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK LOC_REG_RESP {response} tg={group} rfss={rfss} site={site} target={target}"
            ));
            frame.metadata.talkgroup = Some(u32::from(group));
            frame.metadata.rfss_id = Some(rfss);
            frame.metadata.site_id = Some(site);
            frame.metadata.source_id = Some(target);
            out.push(frame);
        }
        0x1F => {
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!("TSBK CALL_ALERT target={target} src={source}"));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x18 => {
            let user = tsbk_bits(block, 16, 8) as u8;
            let unit = tsbk_bits(block, 24, 8) as u8;
            let target = tsbk_bits(block, 32, 24);
            let source = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK STATUS_UPDATE user=0x{user:02X} unit=0x{unit:02X} target={target} src={source}"
            ));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x20 => {
            let service = tsbk_bits(block, 18, 6) as u8;
            let source = tsbk_bits(block, 32, 24);
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK ACK_RESPONSE svc=0x{service:02X} src={source} target={target}"
            ));
            frame.metadata.source_id = Some(source);
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x21 | 0x27 => {
            let service = tsbk_bits(block, 18, 6) as u8;
            let reason = tsbk_bits(block, 24, 8) as u8;
            let target = tsbk_bits(block, 56, 24);
            let mut frame = new_frame(format!(
                "TSBK {} svc=0x{service:02X} reason=0x{reason:02X} target={target}",
                if op == 0x21 {
                    "QUEUED_RESPONSE"
                } else {
                    "DENY_RESPONSE"
                }
            ));
            frame.metadata.destination_id = Some(target);
            out.push(frame);
        }
        0x3C => {
            let lra = tsbk_bits(block, 16, 8) as u8;
            let conventional = tsbk_bits(block, 24, 1) != 0;
            let site_failure = tsbk_bits(block, 25, 1) != 0;
            let valid_info = tsbk_bits(block, 26, 1) != 0;
            let active_network = tsbk_bits(block, 27, 1) != 0;
            let system_id = tsbk_bits(block, 28, 12) as u16;
            let rfss = tsbk_bits(block, 40, 8) as u8;
            let site = tsbk_bits(block, 48, 8) as u8;
            let channel = (tsbk_bits(block, 56, 4) as u16) << 12 | tsbk_bits(block, 60, 12) as u16;
            let mut frame = new_frame(format!(
                "TSBK ADJ_STS_BCAST lra=0x{lra:02X} sysid=0x{system_id:03X} rfss={rfss} site={site} ch=0x{channel:04X} conv={} fail={} valid={} net={}",
                u8::from(conventional),
                u8::from(site_failure),
                u8::from(valid_info),
                u8::from(active_network)
            ));
            frame.metadata.lra = Some(lra);
            frame.metadata.system_id = Some(system_id);
            frame.metadata.rfss_id = Some(rfss);
            frame.metadata.site_id = Some(site);
            frame.metadata.channel = Some(channel);
            out.push(frame);
        }
        0x3B => {
            let lra = tsbk_bits(block, 16, 8) as u8;
            let wacn = tsbk_bits(block, 24, 20);
            let system_id = tsbk_bits(block, 44, 12) as u16;
            let band = tsbk_bits(block, 56, 4) as u16;
            let number = tsbk_bits(block, 60, 12) as u16;
            let channel = (band << 12) | number;
            let mut frame = new_frame(format!(
                "TSBK NET_STS_BCAST lra=0x{lra:02X} wacn=0x{wacn:05X} sysid=0x{system_id:03X} ch=0x{channel:04X}"
            ));
            frame.metadata.lra = Some(lra);
            frame.metadata.wacn = Some(wacn);
            frame.metadata.system_id = Some(system_id);
            frame.metadata.channel = Some(channel);
            out.push(frame);
        }
        0x3A => {
            let lra = tsbk_bits(block, 16, 8) as u8;
            let system_id = tsbk_bits(block, 28, 12) as u16;
            let rfss = tsbk_bits(block, 40, 8) as u8;
            let site = tsbk_bits(block, 48, 8) as u8;
            let band = tsbk_bits(block, 56, 4) as u16;
            let number = tsbk_bits(block, 60, 12) as u16;
            let channel = (band << 12) | number;
            let mut frame = new_frame(format!(
                "TSBK RFSS_STS_BCAST lra=0x{lra:02X} sysid=0x{system_id:03X} rfss={rfss} site={site} ch=0x{channel:04X}"
            ));
            frame.metadata.lra = Some(lra);
            frame.metadata.system_id = Some(system_id);
            frame.metadata.rfss_id = Some(rfss);
            frame.metadata.site_id = Some(site);
            frame.metadata.channel = Some(channel);
            out.push(frame);
        }
        0x3D => {
            let id = tsbk_bits(block, 16, 4) as usize;
            let sign = tsbk_bits(block, 29, 1) != 0;
            let offset_units = tsbk_bits(block, 30, 8) as i64;
            let spacing_units = tsbk_bits(block, 38, 10) as u32;
            let base_units = u64::from(tsbk_bits(block, 48, 32));
            let iden = Iden {
                base_hz: base_units * 5,
                spacing_hz: spacing_units * 125,
                offset_hz: offset_units * 250_000 * if sign { 1 } else { -1 },
                timeslots: 1,
            };
            if id < idens.len() {
                idens[id] = Some(iden);
            }
            let frame = new_frame(format!(
                "TSBK IDEN_UP id={id} base={} spacing={} offset={}",
                iden.base_hz, iden.spacing_hz, iden.offset_hz
            ));
            out.push(frame);
        }
        0x33 | 0x34 => {
            let id = tsbk_bits(block, 16, 4) as usize;
            let channel_type = tsbk_bits(block, 20, 4) as u8;
            let sign = tsbk_bits(block, 24, 1) != 0;
            let offset_units = tsbk_bits(block, 25, 13) as i64;
            let spacing_units = tsbk_bits(block, 38, 10) as u32;
            let base_units = u64::from(tsbk_bits(block, 48, 32));
            let spacing_hz = spacing_units * 125;
            let timeslots = if op == 0x33 {
                match channel_type {
                    3 | 5 => 2,
                    4 => 4,
                    _ => 1,
                }
            } else {
                1
            };
            let iden = Iden {
                base_hz: base_units * 5,
                spacing_hz,
                // VUHF/TDMA express the offset in channel-spacing units.
                offset_hz: offset_units * i64::from(spacing_hz) * if sign { 1 } else { -1 },
                timeslots,
            };
            if id < idens.len() {
                idens[id] = Some(iden);
            }
            let frame = new_frame(format!(
                "TSBK {} id={id} base={} spacing={} offset={} slots={timeslots}",
                if op == 0x33 {
                    "IDEN_UP_TDMA"
                } else {
                    "IDEN_UP_VU"
                },
                iden.base_hz,
                iden.spacing_hz,
                iden.offset_hz
            ));
            out.push(frame);
        }
        _ => {
            let name = tsbk_name(op)
                .map(str::to_string)
                .unwrap_or_else(|| format!("OP_0x{op:02X}"));
            out.push(new_frame(format!("TSBK {name}")));
        }
    }
}

fn decode_dibits(
    dibits: &[u8],
    symbol_rate: f64,
    inverted: bool,
    out: &mut Vec<DvFrame>,
    idens: &mut [Option<Iden>; 16],
) {
    let bits = dibit_bits(dibits);
    let packed = pack_bit_words(&bits);
    let mut pos = 0usize;

    while pos + SYNC_LEN <= bits.len() {
        let sync = bits_at(&packed, pos, SYNC_LEN);
        let sync_errors = (sync ^ SYNC_BITS).count_ones();
        if sync_errors > MAX_SYNC_ERRORS {
            pos += 1;
            continue;
        }
        let exact_sync = sync_errors == 0;

        if pos + NID_END > bits.len() {
            break;
        }
        let Some((nac, duid, nid_errors)) = decode_nid(&bits[pos..]) else {
            pos += 1;
            continue;
        };
        let name = DUID_NAMES
            .iter()
            .find(|(_, value)| *value == duid)
            .map(|(name, _)| *name)
            .unwrap_or("unknown");

        let frame_len = match duid {
            0x0 => 792, // header
            0x3 => 144, // simple terminator
            0x7 => 720, // TSDU
            0xC => 962, // PDU
            0xF => 432, // terminator with LC
            _ => 1728,  // LDU1/LDU2
        };
        let payload_end = (pos + frame_len).min(bits.len());
        // `pos` counts bits; each 4FSK symbol carries two of them.
        let mut frame = DvFrame::new(
            DvMode::P25Phase1,
            pos as f64 / (2.0 * symbol_rate),
            format!("{name} DUID=0x{duid:X}"),
        );
        frame.inverted = inverted;
        frame.metadata.nac = Some(nac);
        frame.metadata = DvMetadata {
            nac: Some(nac),
            ..frame.metadata
        };
        let mut payload_valid = false;
        if duid == 0x0 && pos + 792 <= bits.len() {
            if let Some(hdu) = decode_hdu(&bits[pos..]) {
                payload_valid = true;
                frame.frame_type = format!(
                    "{name} DUID=0x{duid:X} tgid={} mfid=0x{:02X} algid=0x{:02X} kid=0x{:04X}",
                    hdu.tgid, hdu.mfid, hdu.algid, hdu.kid
                );
                frame.metadata.talkgroup = Some(u32::from(hdu.tgid));
                frame.metadata.destination_id = Some(u32::from(hdu.tgid));
                frame.metadata.encrypted = Some(hdu.algid != 0x00 && hdu.algid != 0x80);
                frame.metadata.algorithm_id = Some(hdu.algid);
                frame.metadata.key_id = Some(hdu.kid);
                frame.metadata.message_indicator = Some(mi_hex(&hdu.mi));
            }
        }
        if duid == 0xA && pos + 1728 <= bits.len() {
            if let Some(ess) = decode_ldu2_ess(&bits[pos..pos + 1728]) {
                payload_valid = true;
                frame.metadata.encrypted = Some(ess.algid != 0x00 && ess.algid != 0x80);
                frame.metadata.algorithm_id = Some(ess.algid);
                frame.metadata.key_id = Some(ess.kid);
                frame.metadata.message_indicator = Some(mi_hex(&ess.mi));
            }
        }
        if duid == 0xC && pos + 962 <= bits.len() {
            if let Some(pdu) = decode_pdu(&bits[pos..pos + 962]) {
                payload_valid = true;
                frame.frame_type = format!(
                    "{name} DUID=0x{duid:X} fmt=0x{:02X} sap=0x{:02X} blks={} op=0x{:02X}",
                    pdu.fmt, pdu.sap, pdu.blks, pdu.op
                );
                if pdu.outbound && pdu.mfid >= 2 {
                    if let Some((channel, channel_r, source, sg, svc)) = pdu.mfid90_regroup_grant()
                    {
                        apply_service_flags(svc, &mut frame);
                        frame.metadata.source_id = Some(source);
                        frame.metadata.talkgroup = Some(u32::from(sg));
                        frame.metadata.destination_id = Some(u32::from(sg));
                        frame.metadata.channel = Some(channel);
                        frame.frame_type.push_str(&format!(
                            " MFID90 Group Regroup Channel Grant ch=0x{channel:04X} ch_r=0x{channel_r:04X} sg={sg} src={source} svc=0x{svc:02X}"
                        ));
                        if let Some(frequency) = channel_frequency(&idens, channel) {
                            frame.metadata.frequency_hz = Some(frequency);
                            frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
                        }
                        if let Some(uplink) = uplink_frequency(&idens, channel) {
                            frame.metadata.uplink_hz = Some(uplink);
                            frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
                        }
                    } else {
                        let data_len = pdu.payload.len().saturating_sub(4);
                        let raw: String = pdu.payload[..data_len]
                            .iter()
                            .map(|byte| format!("{byte:02X}"))
                            .collect();
                        frame.frame_type.push_str(&format!(
                            " Vendor MFID 0x{:02X} op=0x{:02X} data={raw}",
                            pdu.mfid, pdu.op
                        ));
                    }
                } else if pdu.outbound {
                    if let Some(opname) = tsbk_name(pdu.op) {
                        frame.frame_type.push_str(&format!(" {opname}"));
                    }
                    if let Some(grant) = pdu.grant() {
                        apply_service_flags(pdu.service, &mut frame);
                        frame.metadata.source_id = Some(grant.source);
                        frame.metadata.channel = Some(grant.channel);
                        frame.frame_type.push_str(&format!(
                            " ch=0x{:04X} svc=0x{:02X}",
                            grant.channel, pdu.service
                        ));
                        if let Some(channel_r) = grant.channel_r {
                            frame
                                .frame_type
                                .push_str(&format!(" ch_r=0x{channel_r:04X}"));
                        }
                        if grant.unit {
                            frame.metadata.destination_id = Some(u32::from(grant.target));
                            frame
                                .frame_type
                                .push_str(&format!(" target={}", grant.target));
                        } else {
                            frame.metadata.destination_id = Some(u32::from(grant.target));
                            frame.metadata.talkgroup = Some(u32::from(grant.target));
                            frame.frame_type.push_str(&format!(" tg={}", grant.target));
                        }
                        if let Some(frequency) = channel_frequency(&idens, grant.channel) {
                            frame.metadata.frequency_hz = Some(frequency);
                            frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
                        }
                        if let Some(uplink) = uplink_frequency(&idens, grant.channel) {
                            frame.metadata.uplink_hz = Some(uplink);
                            frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
                        }
                    }
                    if let Some(info) = pdu.broadcast() {
                        frame.metadata.lra = Some(info.lra);
                        frame.metadata.wacn = info.wacn;
                        frame.metadata.system_id = info.system_id;
                        frame.metadata.rfss_id = info.rfss;
                        frame.metadata.site_id = info.site;
                        if info.channel.is_some() {
                            frame.metadata.channel = info.channel;
                        }
                        frame
                            .frame_type
                            .push_str(&format!(" lra=0x{:02X}", info.lra));
                        if let Some(wacn) = info.wacn {
                            frame.frame_type.push_str(&format!(" wacn=0x{wacn:05X}"));
                        }
                        if let Some(system_id) = info.system_id {
                            frame
                                .frame_type
                                .push_str(&format!(" sysid=0x{system_id:03X}"));
                        }
                        if let Some(rfss) = info.rfss {
                            frame.frame_type.push_str(&format!(" rfss={rfss}"));
                        }
                        if let Some(site) = info.site {
                            frame.frame_type.push_str(&format!(" site={site}"));
                        }
                        if let Some(channel) = info.channel {
                            frame.frame_type.push_str(&format!(" ch=0x{channel:04X}"));
                        }
                        if let Some(channel_r) = info.channel_r {
                            frame
                                .frame_type
                                .push_str(&format!(" ch_r=0x{channel_r:04X}"));
                        }
                    }
                    if let Some((update, channel, timer, target)) = pdu.telephone_grant() {
                        apply_service_flags(pdu.service, &mut frame);
                        frame.metadata.destination_id = Some(target);
                        frame.metadata.channel = Some(channel);
                        frame.frame_type.push_str(&format!(
                            " {} ch=0x{channel:04X} timer={timer} target={target}",
                            if update {
                                "TEL_INT_CH_GRANT_UPDT"
                            } else {
                                "TEL_INT_CH_GRANT"
                            }
                        ));
                        if let Some(frequency) = channel_frequency(&idens, channel) {
                            frame.metadata.frequency_hz = Some(frequency);
                            frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
                        }
                        if let Some(uplink) = uplink_frequency(&idens, channel) {
                            frame.metadata.uplink_hz = Some(uplink);
                            frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
                        }
                    }
                    if let Some(grant) = pdu.data_grant() {
                        apply_service_flags(pdu.service, &mut frame);
                        frame.metadata.source_id = Some(grant.source);
                        frame.metadata.channel = Some(grant.channel);
                        frame.frame_type.push_str(&format!(
                            " {} ch=0x{:04X} src={}",
                            if grant.individual {
                                "IND_DATA_CH_GRANT"
                            } else {
                                "GRP_DATA_CH_GRANT"
                            },
                            grant.channel,
                            grant.source
                        ));
                        if let Some(target) = grant.target {
                            frame.metadata.destination_id = Some(target);
                            frame.frame_type.push_str(&format!(" target={target}"));
                        }
                        if let Some(group) = grant.group {
                            frame.metadata.destination_id = Some(u32::from(group));
                            frame.metadata.talkgroup = Some(u32::from(group));
                            frame.frame_type.push_str(&format!(" tg={group}"));
                        }
                        if let Some(channel_r) = grant.channel_r {
                            frame
                                .frame_type
                                .push_str(&format!(" ch_r=0x{channel_r:04X}"));
                        }
                        if let Some(frequency) = channel_frequency(&idens, grant.channel) {
                            frame.metadata.frequency_hz = Some(frequency);
                            frame.frame_type.push_str(&format!(" freq_hz={frequency}"));
                        }
                        if let Some(uplink) = uplink_frequency(&idens, grant.channel) {
                            frame.metadata.uplink_hz = Some(uplink);
                            frame.frame_type.push_str(&format!(" uplink_hz={uplink}"));
                        }
                    }
                    if let Some((service, target, source_id)) = pdu.unit_answer_request() {
                        frame.metadata.destination_id = Some(target);
                        frame.metadata.source_id = Some(source_id);
                        frame.frame_type.push_str(&format!(
                            " UU_ANS_REQ svc=0x{service:02X} target={target} src_id={source_id}"
                        ));
                    }
                    if let Some(command) = pdu.command_message() {
                        let label = match command.op {
                            0x18 => "STATUS_UPDATE",
                            0x1A => "STATUS_QUERY",
                            0x1C => "MESSAGE_UPDATE",
                            _ => "CALL_ALERT",
                        };
                        frame.metadata.source_id = Some(command.source_id);
                        frame.metadata.destination_id = Some(command.target_id);
                        frame.frame_type.push_str(&format!(
                            " {label} src=0x{:05X}.{:03X}.{:06X} target=0x{:05X}.{:03X}.{:06X}",
                            command.source_wacn,
                            command.source_system,
                            command.source_id,
                            command.target_wacn,
                            command.target_system,
                            command.target_id
                        ));
                        if command.op == 0x18 {
                            frame.frame_type.push_str(&format!(
                                " user_status=0x{:02X} unit_status=0x{:02X}",
                                command.value >> 8,
                                command.value & 0xFF
                            ));
                        } else if command.op == 0x1C {
                            frame
                                .frame_type
                                .push_str(&format!(" short_data=0x{:04X}", command.value));
                        }
                    }
                    if let Some((wacn, system_id, source_id, target)) = pdu.affiliation_query() {
                        frame.metadata.wacn = Some(wacn);
                        frame.metadata.system_id = Some(system_id);
                        frame.metadata.source_id = Some(source_id);
                        frame.metadata.destination_id = Some(target);
                        frame.frame_type.push_str(&format!(
                        " wacn=0x{wacn:05X} sysid=0x{system_id:03X} src_id={source_id} target={target}"
                    ));
                    }
                    if let Some(roaming) = pdu.roaming() {
                        frame.metadata.destination_id = Some(roaming.target);
                        frame.frame_type.push_str(&format!(
                            " {} target={} wacn=0x{:05X} sysid=0x{:03X} msn={} final={}",
                            if roaming.update {
                                "ROAM_ADDR_UPDT"
                            } else {
                                "ROAM_ADDR_REQ"
                            },
                            roaming.target,
                            roaming.wacn,
                            roaming.system_id,
                            roaming.msn,
                            roaming.final_flag
                        ));
                    }
                    if let Some(algid) = pdu.protection_parameter() {
                        frame
                            .frame_type
                            .push_str(&format!(" PROTECTION_PARAM_BCAST algid=0x{algid:02X}"));
                    }
                    if let Some(foreign) = pdu.foreign_tdma_iden() {
                        frame.frame_type.push_str(&format!(
                        " IDEN_UP_TDMA_FOREIGN iden={} type={} wacn=0x{:05X} sysid=0x{:03X} base_hz={} offset_units={} spacing={} (not applied)",
                        foreign.iden,
                        foreign.channel_type,
                        foreign.wacn,
                        foreign.system_id,
                        foreign.base_hz,
                        foreign.offset_units,
                        foreign.spacing
                    ));
                    }
                    if let Some(info) = pdu.unit_info() {
                        match info {
                            UnitInfo::GroupAffiliation {
                                wacn,
                                system_id,
                                group,
                                announcement,
                                ga,
                                gav,
                                target,
                            } => {
                                frame.metadata.wacn = Some(wacn);
                                frame.metadata.system_id = Some(system_id);
                                frame.metadata.talkgroup = Some(u32::from(group));
                                frame.metadata.destination_id = Some(u32::from(group));
                                frame.metadata.source_id = Some(target);
                                frame.frame_type.push_str(&format!(
                                " wacn=0x{wacn:05X} sysid=0x{system_id:03X} tg=0x{group:04X} ann=0x{announcement:04X} ga=0x{ga:04X} gav={gav} target={target}"
                            ));
                            }
                            UnitInfo::UnitRegistration {
                                wacn,
                                system_id,
                                source_id,
                                rv,
                            } => {
                                frame.metadata.wacn = Some(wacn);
                                frame.metadata.system_id = Some(system_id);
                                frame.metadata.source_id = Some(source_id);
                                frame.frame_type.push_str(&format!(
                                " {} wacn=0x{wacn:05X} sysid=0x{system_id:03X} src_id={source_id}",
                                response_name(u32::from(rv))
                            ));
                            }
                        }
                    }
                } else if let Some(info) = pdu.inbound_message() {
                    frame.frame_type.push_str(&info.text);
                    if let Some(source) = info.source_id {
                        frame.metadata.source_id = Some(source);
                    }
                    if let Some(target) = info.target_id {
                        frame.metadata.destination_id = Some(target);
                    }
                    if let Some(group) = info.talkgroup {
                        frame.metadata.talkgroup = Some(group);
                    }
                    if let Some(wacn) = info.wacn {
                        frame.metadata.wacn = Some(wacn);
                    }
                    if let Some(system_id) = info.system_id {
                        frame.metadata.system_id = Some(system_id);
                    }
                }
            }
        }
        if duid == 0x7 && pos + 720 <= bits.len() {
            if decode_tsdus(
                &bits[pos..pos + 720],
                pos,
                symbol_rate,
                inverted,
                idens,
                out,
            ) {
                payload_valid = true;
            }
        }
        let lcw = match duid {
            0x5 if pos + 1728 <= bits.len() => decode_lcw(&bits[pos..pos + 1728]),
            // Terminator with LC: the LCW is Golay-coded in the first 410 bits.
            0xF if pos + 410 <= bits.len() => decode_terminator_lcw(&bits[pos..]),
            _ => None,
        };
        if let Some(lcw) = lcw {
            payload_valid = true;
            frame.metadata.encrypted = lcw.protect.then_some(true);
            if !lcw.protect {
                if let Some(group) = lcw.group_id {
                    frame.metadata.destination_id = Some(group);
                    frame.metadata.talkgroup = Some(group);
                }
                if let Some(source) = lcw.source_id {
                    frame.metadata.source_id = Some(source);
                }
            }
        }
        // A tolerant sync on its own is far too weak to trust: require the
        // payload FEC/CRC to confirm the frame before reporting it.
        if (duid == 0xC || !exact_sync || nid_errors > 4) && !payload_valid {
            pos += 1;
            continue;
        }
        // For DUIDs whose payload carries its own integrity check (HDU,
        // TSDU, PDU and terminator-with-LC), a failed payload check makes the
        // frame invalid (retained only with include_invalid).  Voice LDU1/2
        // and TDU can be valid with only sync/NID when no LCW is present.
        let payload_checked = matches!(duid, 0x0 | 0x7 | 0xC | 0xF);
        frame.valid = payload_valid || !payload_checked;
        frame.payload = pack_bits_msb(&bits[pos + SYNC_LEN..payload_end]);
        out.push(frame);

        // The next frame's sync follows the current data unit; step past it.
        pos += payload_end.saturating_sub(pos).max(SYNC_LEN);
    }
}

fn decode_nid(bits: &[bool]) -> Option<(u16, u8, u32)> {
    // Positions are relative to the frame sync.  Two status symbols at
    // positions 70 and 71 are skipped.
    let mut nid = [0u8; 8];
    let mut n = 0usize;
    for i in NID_START..NID_END {
        if i == 70 || i == 71 {
            continue;
        }
        if bits.get(i).copied().unwrap_or(false) {
            nid[n / 8] |= 1 << (7 - n % 8);
        }
        n += 1;
    }
    if n != 64 {
        return None;
    }
    let received = u64::from_be_bytes(nid);
    // Tolerant NID decoding: a frame is only reported when the payload
    // FEC/CRC also validates, so accepting more NID errors cannot invent a
    // frame on its own.
    const MAX_NID_ERRORS: u32 = 4;
    let mut best: Option<(u32, u16, u8)> = None;
    for &(candidate, nac, duid) in nid_table() {
        let dist = (candidate ^ received).count_ones();
        if dist > MAX_NID_ERRORS {
            continue;
        }
        match best {
            None => best = Some((dist, nac, duid)),
            Some((best_dist, _, _)) if dist < best_dist => best = Some((dist, nac, duid)),
            _ => {}
        }
    }
    best.map(|(dist, nac, duid)| (nac, duid, dist))
}

fn nid_table() -> &'static Vec<(u64, u16, u8)> {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<(u64, u16, u8)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(4096 * DUID_NAMES.len());
        for nac in 0..4096u16 {
            for &(_, duid) in &DUID_NAMES {
                let info = (nac << 4) | u16::from(duid);
                let mut cw = bch63_16_encode(info);
                if duid == 0x5 || duid == 0xA {
                    cw |= 1;
                }
                table.push((cw, nac, duid));
            }
        }
        table
    })
}

fn bch63_16_encode(info: u16) -> u64 {
    // Port of the systematic BCH(63,16) encoder: information bits are the
    // most significant 16 bits, followed by 47 parity bits.
    let mut bb = [0u8; 47];
    // The reference encoder processes the information bits least-significant
    // first even though they are transmitted most-significant first.
    for i in 0..16 {
        let input = (info >> i) & 1 != 0;
        let feedback = input ^ (bb[46] != 0);
        if feedback {
            for j in (1..47).rev() {
                bb[j] = if BCH_G[j] != 0 {
                    bb[j - 1] ^ 1
                } else {
                    bb[j - 1]
                };
            }
            bb[0] = u8::from(BCH_G[0] != 0);
        } else {
            for j in (1..47).rev() {
                bb[j] = bb[j - 1];
            }
            bb[0] = 0;
        }
    }

    let mut cw = 0u64;
    for bit in 0..16 {
        cw = (cw << 1) | u64::from((info >> (15 - bit)) & 1);
    }
    for &b in &bb {
        cw = (cw << 1) | u64::from(b != 0);
    }
    // Overall parity bit (64th bit); set by the caller for LDU1/LDU2.
    cw << 1
}

// ---------------------------------------------------------------------------
// Link control word (LDU1)
// ---------------------------------------------------------------------------

/// Positions of the 240 low-speed data bits in a 1728-bit LDU, relative to
/// the frame sync.  They form 24 Hamming(10,6) codewords in order.
const IMBE_LDU_LS_DATA_BITS: [u16; 240] = [
    410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428,
    429, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449,
    450, 451, 600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616,
    617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635,
    636, 637, 638, 639, 788, 789, 792, 793, 794, 795, 796, 797, 798, 799, 800, 801, 802, 803, 804,
    805, 806, 807, 808, 809, 810, 811, 812, 813, 814, 815, 816, 817, 818, 819, 820, 821, 822, 823,
    824, 825, 826, 827, 828, 829, 978, 979, 980, 981, 982, 983, 984, 985, 986, 987, 988, 989, 990,
    991, 992, 993, 994, 995, 996, 997, 998, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1008, 1009,
    1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1168, 1169, 1170, 1171, 1172, 1173,
    1174, 1175, 1176, 1177, 1178, 1179, 1180, 1181, 1182, 1183, 1184, 1185, 1186, 1187, 1188, 1189,
    1190, 1191, 1192, 1193, 1194, 1195, 1196, 1197, 1198, 1199, 1200, 1201, 1202, 1203, 1204, 1205,
    1206, 1207, 1356, 1357, 1358, 1359, 1360, 1361, 1362, 1363, 1364, 1365, 1368, 1369, 1370, 1371,
    1372, 1373, 1374, 1375, 1376, 1377, 1378, 1379, 1380, 1381, 1382, 1383, 1384, 1385, 1386, 1387,
    1388, 1389, 1390, 1391, 1392, 1393, 1394, 1395, 1396, 1397,
];

/// Positions of the nine 144-bit IMBE voice codewords in an LDU, relative
/// to the start of the frame (including the 48-bit sync).  From OP25.
const IMBE_VOICE_BITS: [[u16; 144]; 9] = [
    [
        114, 121, 126, 133, 138, 147, 152, 159, 164, 171, 176, 183, 188, 195, 200, 207, 212, 221,
        226, 233, 238, 245, 250, 257, 115, 120, 127, 132, 139, 146, 153, 158, 165, 170, 177, 182,
        189, 194, 201, 206, 213, 220, 227, 232, 239, 244, 251, 256, 116, 123, 128, 135, 140, 149,
        154, 161, 166, 173, 178, 185, 190, 197, 202, 209, 216, 223, 228, 235, 240, 247, 252, 259,
        117, 122, 129, 134, 141, 148, 155, 160, 167, 172, 179, 184, 191, 196, 203, 208, 217, 222,
        229, 234, 241, 246, 253, 258, 118, 125, 130, 137, 144, 151, 156, 163, 168, 175, 180, 187,
        192, 199, 204, 211, 218, 225, 230, 237, 242, 249, 254, 261, 119, 124, 131, 136, 145, 150,
        157, 162, 169, 174, 181, 186, 193, 198, 205, 210, 219, 224, 231, 236, 243, 248, 255, 260,
    ],
    [
        262, 269, 274, 281, 288, 295, 300, 307, 312, 319, 324, 331, 336, 343, 348, 355, 362, 369,
        374, 381, 386, 393, 398, 405, 263, 268, 275, 280, 289, 294, 301, 306, 313, 318, 325, 330,
        337, 342, 349, 354, 363, 368, 375, 380, 387, 392, 399, 404, 264, 271, 276, 283, 290, 297,
        302, 309, 314, 321, 326, 333, 338, 345, 350, 357, 364, 371, 376, 383, 388, 395, 400, 407,
        265, 270, 277, 282, 291, 296, 303, 308, 315, 320, 327, 332, 339, 344, 351, 356, 365, 370,
        377, 382, 389, 394, 401, 406, 266, 273, 278, 285, 292, 299, 304, 311, 316, 323, 328, 335,
        340, 347, 352, 361, 366, 373, 378, 385, 390, 397, 402, 409, 267, 272, 279, 284, 293, 298,
        305, 310, 317, 322, 329, 334, 341, 346, 353, 360, 367, 372, 379, 384, 391, 396, 403, 408,
    ],
    [
        452, 459, 464, 471, 476, 483, 488, 495, 500, 509, 514, 521, 526, 533, 538, 545, 550, 557,
        562, 569, 576, 583, 588, 595, 453, 458, 465, 470, 477, 482, 489, 494, 501, 508, 515, 520,
        527, 532, 539, 544, 551, 556, 563, 568, 577, 582, 589, 594, 454, 461, 466, 473, 478, 485,
        490, 497, 504, 511, 516, 523, 528, 535, 540, 547, 552, 559, 564, 571, 578, 585, 590, 597,
        455, 460, 467, 472, 479, 484, 491, 496, 505, 510, 517, 522, 529, 534, 541, 546, 553, 558,
        565, 570, 579, 584, 591, 596, 456, 463, 468, 475, 480, 487, 492, 499, 506, 513, 518, 525,
        530, 537, 542, 549, 554, 561, 566, 573, 580, 587, 592, 599, 457, 462, 469, 474, 481, 486,
        493, 498, 507, 512, 519, 524, 531, 536, 543, 548, 555, 560, 567, 572, 581, 586, 593, 598,
    ],
    [
        640, 649, 654, 661, 666, 673, 678, 685, 690, 697, 702, 709, 714, 723, 728, 735, 740, 747,
        752, 759, 764, 771, 776, 783, 641, 648, 655, 660, 667, 672, 679, 684, 691, 696, 703, 708,
        715, 722, 729, 734, 741, 746, 753, 758, 765, 770, 777, 782, 642, 651, 656, 663, 668, 675,
        680, 687, 692, 699, 704, 711, 716, 725, 730, 737, 742, 749, 754, 761, 766, 773, 778, 785,
        643, 650, 657, 662, 669, 674, 681, 686, 693, 698, 705, 710, 717, 724, 731, 736, 743, 748,
        755, 760, 767, 772, 779, 784, 644, 653, 658, 665, 670, 677, 682, 689, 694, 701, 706, 713,
        720, 727, 732, 739, 744, 751, 756, 763, 768, 775, 780, 787, 645, 652, 659, 664, 671, 676,
        683, 688, 695, 700, 707, 712, 721, 726, 733, 738, 745, 750, 757, 762, 769, 774, 781, 786,
    ],
    [
        830, 837, 842, 849, 854, 861, 868, 875, 880, 887, 892, 899, 904, 911, 916, 923, 928, 937,
        942, 949, 954, 961, 966, 973, 831, 836, 843, 848, 855, 860, 869, 874, 881, 886, 893, 898,
        905, 910, 917, 922, 929, 936, 943, 948, 955, 960, 967, 972, 832, 839, 844, 851, 856, 865,
        870, 877, 882, 889, 894, 901, 906, 913, 918, 925, 930, 939, 944, 951, 956, 963, 968, 975,
        833, 838, 845, 850, 857, 864, 871, 876, 883, 888, 895, 900, 907, 912, 919, 924, 931, 938,
        945, 950, 957, 962, 969, 974, 834, 841, 846, 853, 858, 867, 872, 879, 884, 891, 896, 903,
        908, 915, 920, 927, 932, 941, 946, 953, 958, 965, 970, 977, 835, 840, 847, 852, 859, 866,
        873, 878, 885, 890, 897, 902, 909, 914, 921, 926, 933, 940, 947, 952, 959, 964, 971, 976,
    ],
    [
        1020, 1027, 1032, 1039, 1044, 1051, 1056, 1063, 1068, 1075, 1082, 1089, 1094, 1101, 1106,
        1113, 1118, 1125, 1130, 1137, 1142, 1149, 1156, 1163, 1021, 1026, 1033, 1038, 1045, 1050,
        1057, 1062, 1069, 1074, 1083, 1088, 1095, 1100, 1107, 1112, 1119, 1124, 1131, 1136, 1143,
        1148, 1157, 1162, 1022, 1029, 1034, 1041, 1046, 1053, 1058, 1065, 1070, 1077, 1084, 1091,
        1096, 1103, 1108, 1115, 1120, 1127, 1132, 1139, 1144, 1153, 1158, 1165, 1023, 1028, 1035,
        1040, 1047, 1052, 1059, 1064, 1071, 1076, 1085, 1090, 1097, 1102, 1109, 1114, 1121, 1126,
        1133, 1138, 1145, 1152, 1159, 1164, 1024, 1031, 1036, 1043, 1048, 1055, 1060, 1067, 1072,
        1081, 1086, 1093, 1098, 1105, 1110, 1117, 1122, 1129, 1134, 1141, 1146, 1155, 1160, 1167,
        1025, 1030, 1037, 1042, 1049, 1054, 1061, 1066, 1073, 1080, 1087, 1092, 1099, 1104, 1111,
        1116, 1123, 1128, 1135, 1140, 1147, 1154, 1161, 1166,
    ],
    [
        1208, 1215, 1220, 1229, 1234, 1241, 1246, 1253, 1258, 1265, 1270, 1277, 1282, 1289, 1296,
        1303, 1308, 1315, 1320, 1327, 1332, 1339, 1344, 1351, 1209, 1214, 1221, 1228, 1235, 1240,
        1247, 1252, 1259, 1264, 1271, 1276, 1283, 1288, 1297, 1302, 1309, 1314, 1321, 1326, 1333,
        1338, 1345, 1350, 1210, 1217, 1224, 1231, 1236, 1243, 1248, 1255, 1260, 1267, 1272, 1279,
        1284, 1291, 1298, 1305, 1310, 1317, 1322, 1329, 1334, 1341, 1346, 1353, 1211, 1216, 1225,
        1230, 1237, 1242, 1249, 1254, 1261, 1266, 1273, 1278, 1285, 1290, 1299, 1304, 1311, 1316,
        1323, 1328, 1335, 1340, 1347, 1352, 1212, 1219, 1226, 1233, 1238, 1245, 1250, 1257, 1262,
        1269, 1274, 1281, 1286, 1293, 1300, 1307, 1312, 1319, 1324, 1331, 1336, 1343, 1348, 1355,
        1213, 1218, 1227, 1232, 1239, 1244, 1251, 1256, 1263, 1268, 1275, 1280, 1287, 1292, 1301,
        1306, 1313, 1318, 1325, 1330, 1337, 1342, 1349, 1354,
    ],
    [
        1398, 1405, 1410, 1417, 1422, 1429, 1434, 1443, 1448, 1455, 1460, 1467, 1472, 1479, 1484,
        1491, 1496, 1503, 1508, 1517, 1522, 1529, 1534, 1541, 1399, 1404, 1411, 1416, 1423, 1428,
        1435, 1442, 1449, 1454, 1461, 1466, 1473, 1478, 1485, 1490, 1497, 1502, 1509, 1516, 1523,
        1528, 1535, 1540, 1400, 1407, 1412, 1419, 1424, 1431, 1436, 1445, 1450, 1457, 1462, 1469,
        1474, 1481, 1486, 1493, 1498, 1505, 1512, 1519, 1524, 1531, 1536, 1543, 1401, 1406, 1413,
        1418, 1425, 1430, 1437, 1444, 1451, 1456, 1463, 1468, 1475, 1480, 1487, 1492, 1499, 1504,
        1513, 1518, 1525, 1530, 1537, 1542, 1402, 1409, 1414, 1421, 1426, 1433, 1440, 1447, 1452,
        1459, 1464, 1471, 1476, 1483, 1488, 1495, 1500, 1507, 1514, 1521, 1526, 1533, 1538, 1545,
        1403, 1408, 1415, 1420, 1427, 1432, 1441, 1446, 1453, 1458, 1465, 1470, 1477, 1482, 1489,
        1494, 1501, 1506, 1515, 1520, 1527, 1532, 1539, 1544,
    ],
    [
        1578, 1587, 1592, 1599, 1604, 1611, 1616, 1623, 1628, 1635, 1640, 1647, 1652, 1661, 1666,
        1673, 1678, 1685, 1690, 1697, 1702, 1709, 1714, 1721, 1579, 1586, 1593, 1598, 1605, 1610,
        1617, 1622, 1629, 1634, 1641, 1646, 1653, 1660, 1667, 1672, 1679, 1684, 1691, 1696, 1703,
        1708, 1715, 1720, 1580, 1589, 1594, 1601, 1606, 1613, 1618, 1625, 1630, 1637, 1642, 1649,
        1656, 1663, 1668, 1675, 1680, 1687, 1692, 1699, 1704, 1711, 1716, 1723, 1581, 1588, 1595,
        1600, 1607, 1612, 1619, 1624, 1631, 1636, 1643, 1648, 1657, 1662, 1669, 1674, 1681, 1686,
        1693, 1698, 1705, 1710, 1717, 1722, 1584, 1591, 1596, 1603, 1608, 1615, 1620, 1627, 1632,
        1639, 1644, 1651, 1658, 1665, 1670, 1677, 1682, 1689, 1694, 1701, 1706, 1713, 1718, 1725,
        1585, 1590, 1597, 1602, 1609, 1614, 1621, 1626, 1633, 1638, 1645, 1650, 1659, 1664, 1671,
        1676, 1683, 1688, 1695, 1700, 1707, 1712, 1719, 1724,
    ],
];

/// Positions of the Golay-protected codewords in a header/terminator frame,
/// relative to the frame sync (OP25's `hdu_codeword_bits`).  The first 288
/// entries are the twelve 24-bit Golay(24,12) codewords of the
/// terminator-with-LC link control word; the full 648 bits are the 36
/// shortened Golay(24,12)→(18,6) codewords of an HDU header.
const HDU_CODEWORD_BITS: [u16; 648] = [
    114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
    133, 134, 135, 136, 137, 138, 139, 140, 141, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
    154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172,
    173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
    211, 212, 213, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231,
    232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250,
    251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269,
    270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 288, 289, 290,
    291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309,
    310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328,
    329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347,
    348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 360, 361, 362, 363, 364, 365, 366, 367, 368,
    369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387,
    388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406,
    407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425,
    426, 427, 428, 429, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446,
    447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465,
    466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484,
    485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 504, 505,
    506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524,
    525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 541, 542, 543,
    544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562,
    563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 576, 577, 578, 579, 580, 581, 582, 583,
    584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602,
    603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621,
    622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640,
    641, 642, 643, 644, 645, 648, 649, 650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661,
    662, 663, 664, 665, 666, 667, 668, 669, 670, 671, 672, 673, 674, 675, 676, 677, 678, 679, 680,
    681, 682, 683, 684, 685, 686, 687, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 699,
    700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714, 715, 716, 717, 720,
    721, 722, 723, 724, 725, 726, 727, 728, 729, 730, 731, 732, 733, 734, 735, 736, 737, 738, 739,
    740, 741, 742, 743, 744, 745, 746, 747, 748, 749, 750, 751, 752, 753, 754, 755, 756, 757, 758,
    759, 760, 761, 762, 763, 764, 765, 766, 767, 768, 769, 770, 771, 772, 773, 774, 775, 776, 777,
    778, 779,
];

/// Hamming(10,6) parity for each 6-bit value (the low four bits of the
/// 10-bit codeword), as used by P25's `hmg1063` code.  The decoder needs it
/// to form the syndrome.
const HAMMING_10_6_PARITY: [u8; 64] = [
    0, 12, 3, 15, 7, 11, 4, 8, 11, 7, 8, 4, 12, 0, 15, 3, 13, 1, 14, 2, 10, 6, 9, 5, 6, 10, 5, 9,
    1, 13, 2, 14, 14, 2, 13, 1, 9, 5, 10, 6, 5, 9, 6, 10, 2, 14, 1, 13, 3, 15, 0, 12, 4, 8, 7, 11,
    8, 4, 11, 7, 15, 3, 12, 0,
];

/// Correction applied to the six data bits for each syndrome.
const HAMMING_10_6_FIX: [u8; 16] = [0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 8, 1, 16, 32, 0];

fn hamming_10_6_decode(data: u8, parity: u8) -> u8 {
    let syndrome = HAMMING_10_6_PARITY[(data & 0x3F) as usize] ^ (parity & 0x0F);
    (data & 0x3F) ^ HAMMING_10_6_FIX[syndrome as usize]
}

pub fn hamming_10_6_encode(data: u8) -> u16 {
    (u16::from(data & 0x3F) << 4) | u16::from(HAMMING_10_6_PARITY[(data & 0x3F) as usize])
}

struct Lcw {
    /// PB: the LCW is in the protected (encrypted) format.
    protect: bool,
    /// Group voice channel user: destination talkgroup.
    group_id: Option<u32>,
    /// Group voice channel user: source subscriber.
    source_id: Option<u32>,
}

/// Twenty-four Hamming(10,6) codewords from the LDU low-speed data fields.
fn ls_hexbits(frame: &[bool]) -> Option<[u8; 24]> {
    let mut hexbits = [0u8; 24];
    for (i, hexbit) in hexbits.iter_mut().enumerate() {
        let mut cw = 0u16;
        for j in 0..10 {
            let bit = *frame.get(IMBE_LDU_LS_DATA_BITS[i * 10 + j] as usize)?;
            cw = (cw << 1) | u16::from(bit);
        }
        *hexbit = hamming_10_6_decode(((cw >> 4) & 0x3F) as u8, (cw & 0x0F) as u8);
    }
    Some(hexbits)
}

fn decode_lcw(frame: &[bool]) -> Option<Lcw> {
    lcw_from_hexbits(&ls_hexbits(frame)?)
}

/// Unpack the 72-bit message indicator from four hexbits per three bytes,
/// returning it with the index of the next hexbit.
fn unpack_mi(hexbits: &[u8], mut j: usize) -> ([u8; 9], usize) {
    let mut mi = [0u8; 9];
    for i in (0..9).step_by(3) {
        mi[i] = (hexbits[j] << 2) | (hexbits[j + 1] >> 4);
        mi[i + 1] = ((hexbits[j + 1] & 0x0F) << 4) | (hexbits[j + 2] >> 2);
        mi[i + 2] = ((hexbits[j + 2] & 0x03) << 6) | hexbits[j + 3];
        j += 4;
    }
    (mi, j)
}

fn mi_hex(mi: &[u8; 9]) -> String {
    mi.iter().map(|byte| format!("{byte:02X}")).collect()
}

/// Encryption sync carried by an LDU2 low-speed data field.
struct Ess {
    /// 72-bit message indicator.
    mi: [u8; 9],
    /// Encryption algorithm ID (0x80 is clear).
    algid: u8,
    /// Encryption key ID.
    kid: u16,
}

/// LDU2 (DUID 0xA): the 24 Hamming hexbits hold the encryption sync,
/// protected by a shortened RS(24,16,9) code.
fn decode_ldu2_ess(frame: &[bool]) -> Option<Ess> {
    let hexbits = ls_hexbits(frame)?;
    let corrected = rs24_16_decode(&hexbits)?;
    let (mi, j) = unpack_mi(&corrected, 0);
    let algid = (corrected[j] << 2) | (corrected[j + 1] >> 4);
    let kid = (u16::from(corrected[j + 1] & 0x0F) << 12)
        | (u16::from(corrected[j + 2]) << 6)
        | u16::from(corrected[j + 3]);
    Some(Ess { mi, algid, kid })
}

/// Decoded packet data unit (DUID 0xC).
struct Pdu {
    /// PDU format (header byte 0, low five bits).
    fmt: u8,
    /// Header direction bit (byte 0 bit 5): outbound/OSP when true.
    outbound: bool,
    /// Manufacturer ID from header byte 2.
    mfid: u8,
    /// Service access point (header byte 1, low six bits).
    sap: u8,
    /// Number of payload blocks following the header.
    blks: u8,
    /// Trunking opcode, when the message is a multi-block trunking PDU.
    op: u8,
    /// Service options (header byte 8).
    service: u8,
    /// Source/target address in the header (bytes 3..5).
    address: u32,
    /// Header block, for opcode-specific fields.
    header: [u8; 12],
    /// Concatenated payload blocks; the last block ends with the CRC-32.
    payload: Vec<u8>,
}

/// A network/site status broadcast recovered from a PDU payload.
struct Broadcast {
    /// Location registration area.
    lra: u8,
    /// Wide Area Communications Network ID, when the broadcast carries it.
    wacn: Option<u32>,
    /// System ID.
    system_id: Option<u16>,
    /// RF sub-system ID, when the broadcast carries one.
    rfss: Option<u8>,
    /// Site ID, when the broadcast carries one.
    site: Option<u8>,
    /// Downlink control/traffic channel.
    channel: Option<u16>,
    /// Uplink channel, when present.
    channel_r: Option<u16>,
}

/// A trunking voice/data grant recovered from a PDU payload.
struct Grant {
    /// True for a unit-to-unit grant (target rather than talkgroup).
    unit: bool,
    /// Group or target address (24-bit unit addresses use the low bits).
    target: u32,
    /// Source unit address.
    source: u32,
    /// Downlink (transmit) traffic channel.
    channel: u16,
    /// Uplink (receive) traffic channel, when the message carries one.
    channel_r: Option<u16>,
}

struct DataGrant {
    individual: bool,
    channel: u16,
    channel_r: Option<u16>,
    target: Option<u32>,
    group: Option<u16>,
    source: u32,
}

struct CommandMessage {
    op: u8,
    source_wacn: u32,
    source_system: u16,
    source_id: u32,
    target_wacn: u32,
    target_system: u16,
    target_id: u32,
    value: u16,
}

struct ForeignIden {
    iden: u8,
    channel_type: u8,
    wacn: u32,
    system_id: u16,
    base_hz: u64,
    offset_units: i32,
    spacing: u16,
}

#[derive(Default)]
struct InboundMessage {
    text: String,
    source_id: Option<u32>,
    target_id: Option<u32>,
    talkgroup: Option<u32>,
    wacn: Option<u32>,
    system_id: Option<u16>,
}

struct RoamingMessage {
    update: bool,
    target: u32,
    final_flag: bool,
    msn: u8,
    wacn: u32,
    system_id: u16,
}

/// Remove the two status bits every 36 dibits (OP25's `process_blocks`).
fn strip_status_bits(frame: &[bool]) -> Vec<bool> {
    let mut out = Vec::with_capacity(frame.len());
    for (d, chunk) in frame.chunks(2).enumerate() {
        if (d + 1) % 36 == 0 {
            continue;
        }
        out.extend_from_slice(chunk);
    }
    out
}

/// Merge contiguous data bits back into a frame, inserting zero status bits
/// every 36 dibits.
fn merge_status_bits(raw: &mut [bool], data: &[bool]) {
    let mut index = 0usize;
    for (d, chunk) in raw.chunks_mut(2).enumerate() {
        if (d + 1) % 36 == 0 {
            chunk.fill(false);
            continue;
        }
        for slot in chunk {
            *slot = data.get(index).copied().unwrap_or(false);
            index += 1;
        }
    }
}

/// 4-state rate-1/2 trellis for P25 packet data units: the four-bit
/// codeword emitted for each state/input-dibit pair (OP25's `next_words`).
const P25_TRELLIS_NEXT: [[u8; 4]; 4] = [
    [0x2, 0xC, 0x1, 0xF],
    [0xE, 0x0, 0xD, 0x3],
    [0x9, 0x7, 0xA, 0x4],
    [0x5, 0xB, 0x6, 0x8],
];

/// The same table as (first dibit, second dibit) pairs, for encoding.
const P25_TRELLIS_OUT: [[(u8, u8); 4]; 4] = [
    [(0, 2), (3, 0), (0, 1), (3, 3)],
    [(3, 2), (0, 0), (3, 1), (0, 3)],
    [(2, 1), (1, 3), (2, 2), (1, 0)],
    [(1, 1), (2, 3), (1, 2), (2, 0)],
];

/// Deinterleaving order for each 196-bit PDU block (OP25's
/// `deinterleave_tb`).
const P25_BLOCK_DEINTERLEAVE: [u8; 196] = [
    0, 1, 2, 3, 52, 53, 54, 55, 100, 101, 102, 103, 148, 149, 150, 151, 4, 5, 6, 7, 56, 57, 58, 59,
    104, 105, 106, 107, 152, 153, 154, 155, 8, 9, 10, 11, 60, 61, 62, 63, 108, 109, 110, 111, 156,
    157, 158, 159, 12, 13, 14, 15, 64, 65, 66, 67, 112, 113, 114, 115, 160, 161, 162, 163, 16, 17,
    18, 19, 68, 69, 70, 71, 116, 117, 118, 119, 164, 165, 166, 167, 20, 21, 22, 23, 72, 73, 74, 75,
    120, 121, 122, 123, 168, 169, 170, 171, 24, 25, 26, 27, 76, 77, 78, 79, 124, 125, 126, 127,
    172, 173, 174, 175, 28, 29, 30, 31, 80, 81, 82, 83, 128, 129, 130, 131, 176, 177, 178, 179, 32,
    33, 34, 35, 84, 85, 86, 87, 132, 133, 134, 135, 180, 181, 182, 183, 36, 37, 38, 39, 88, 89, 90,
    91, 136, 137, 138, 139, 184, 185, 186, 187, 40, 41, 42, 43, 92, 93, 94, 95, 140, 141, 142, 143,
    188, 189, 190, 191, 44, 45, 46, 47, 96, 97, 98, 99, 144, 145, 146, 147, 192, 193, 194, 195, 48,
    49, 50, 51,
];

/// Deinterleave and Viterbi-decode one 196-bit PDU block into 12 bytes.
fn p25_block_deinterleave(source: &[bool]) -> Option<[u8; 12]> {
    if source.len() < 196 {
        return None;
    }
    const INF: u16 = u16::MAX;
    let mut metrics = [INF; 4];
    metrics[0] = 0;
    let mut prev = [[0u8; 4]; 49];
    for group in 0..49 {
        let mut codeword = 0u8;
        for j in 0..4 {
            let bit = source[usize::from(P25_BLOCK_DEINTERLEAVE[group * 4 + j])];
            codeword = (codeword << 1) | u8::from(bit);
        }
        let mut next_metrics = [INF; 4];
        let max_next = if group == 48 { 0usize } else { 3 };
        for state in 0..4usize {
            if metrics[state] == INF {
                continue;
            }
            for next in 0..=max_next {
                let word = P25_TRELLIS_NEXT[state][next];
                let dist = u16::from((codeword ^ word).count_ones() as u8);
                let cost = metrics[state].saturating_add(dist);
                if cost < next_metrics[next] {
                    next_metrics[next] = cost;
                    prev[group][next] = state as u8;
                }
            }
        }
        metrics = next_metrics;
    }
    // Group 48 is the tail and must end in state 0.
    if metrics[0] == INF {
        return None;
    }
    let mut states_after = [0u8; 48];
    let mut state = 0usize;
    for group in (1..49).rev() {
        state = usize::from(prev[group][state]);
        if group - 1 < 48 {
            states_after[group - 1] = state as u8;
        }
    }
    // The path must also have started from the zero state.
    if prev[0][state] != 0 {
        return None;
    }
    let mut buf = [0u8; 12];
    for group in 0..48 {
        buf[group / 4] |= states_after[group] << (6 - (group % 4) * 2);
    }
    Some(buf)
}

fn trellis_encode_block(block: &[u8; 12]) -> [bool; 196] {
    let mut out = [false; 196];
    let mut state = 0usize;
    for group in 0..49 {
        let input = if group < 48 {
            ((block[group / 4] >> (6 - (group % 4) * 2)) & 0x03) as usize
        } else {
            0
        };
        let (first, second) = P25_TRELLIS_OUT[state][input];
        let bits = [first >> 1, first & 1, second >> 1, second & 1];
        for (j, &bit) in bits.iter().enumerate() {
            out[group * 4 + j] = bit != 0;
        }
        state = input;
    }
    out
}

/// P25's CRC-16: poly 0x1021, init 0, final complement.  A header validates
/// when this returns zero over all twelve bytes.
fn p25_crc16(bytes: &[u8]) -> u16 {
    !crc16_ccitt(bytes, 0)
}

/// P25's CRC-32 over `bit_len` bits: poly 0x04C11DB7, init 0, final
/// complement, MSB first.
fn p25_crc32_bits(bytes: &[u8], bit_len: usize) -> u32 {
    let mut crc: u32 = 0;
    for i in 0..bit_len {
        let bit = u32::from((bytes[i / 8] >> (7 - i % 8)) & 1);
        let msb = crc >> 31;
        crc <<= 1;
        if (msb ^ bit) & 1 != 0 {
            crc ^= 0x04C1_1DB7;
        }
    }
    !crc
}

/// Decode a PDU (DUID 0xC): blocks are deinterleaved and trellis-decoded,
/// the header CRC-16 is checked, and multi-block trunking payloads are
/// accepted only when their CRC-32 matches.
fn decode_pdu(frame: &[bool]) -> Option<Pdu> {
    let stripped = strip_status_bits(frame);
    let body = stripped.get(112..)?;
    let header = p25_block_deinterleave(body.get(..196)?)?;
    if p25_crc16(&header) != 0 {
        return None;
    }
    let fmt = header[0] & 0x1F;
    let outbound = (header[0] >> 5) & 1 != 0;
    let mfid = header[2];
    let sap = header[1] & 0x3F;
    let blks = header[6] & 0x7F;
    if sap != 0x3D || (fmt != 0x15 && fmt != 0x17) || blks == 0 {
        return None;
    }
    // Decode only the blocks the header declares; trailing padding need not
    // itself decode.
    let mut bufs = Vec::with_capacity(usize::from(blks) + 1);
    bufs.push(header);
    for i in 1..=usize::from(blks) {
        bufs.push(p25_block_deinterleave(body.get(i * 196..(i + 1) * 196)?)?);
    }
    let payload: Vec<u8> = bufs[1..].concat();
    let crc_bits = (usize::from(blks) * 12 - 4) * 8;
    let calculated = p25_crc32_bits(&payload, crc_bits);
    let received = u32::from_be_bytes(bufs[usize::from(blks)][8..12].try_into().ok()?);
    if calculated != received {
        return None;
    }
    let op = if fmt == 0x15 {
        bufs[1][0] & 0x3F
    } else {
        header[7] & 0x3F
    };
    let service = header[8];
    let address = (u32::from(header[3]) << 16) | (u32::from(header[4]) << 8) | u32::from(header[5]);
    Some(Pdu {
        fmt,
        outbound,
        mfid,
        sap,
        blks,
        op,
        service,
        address,
        header,
        payload,
    })
}

/// Standard outbound TSBK opcodes this decoder names.
fn tsbk_name(op: u8) -> Option<&'static str> {
    match op {
        0x00 => Some("GRP_V_CH_GRANT"),
        0x04 => Some("UU_V_CH_GRANT"),
        0x05 => Some("UU_ANS_REQ"),
        0x06 => Some("UU_V_CH_GRANT_UPDT"),
        0x08 => Some("TEL_INT_CH_GRANT"),
        0x09 => Some("TEL_INT_CH_GRANT_UPDT"),
        0x10 => Some("IND_DATA_CH_GRANT"),
        0x11 => Some("GRP_DATA_CH_GRANT"),
        0x12 => Some("GRP_DATA_CH_ANNCE"),
        0x13 => Some("GRP_DATA_CH_ANNCE_EXP"),
        0x0A => Some("TEL_INT_ANS_REQ"),
        0x14 => Some("SNDCP_DATA_CH_GRANT"),
        0x15 => Some("SNDCP_DATA_PAGE"),
        0x16 => Some("SNDCP_DATA_CH_ANNCE_EXP"),
        0x18 => Some("STATUS_UPDATE"),
        0x1A => Some("STATUS_QUERY"),
        0x1C => Some("MESSAGE_UPDATE"),
        0x1F => Some("CALL_ALERT"),
        0x20 => Some("ACK_RESPONSE"),
        0x21 => Some("QUEUED_RESPONSE"),
        0x27 => Some("DENY_RESPONSE"),
        0x28 => Some("GRP_AFFIL_RESP"),
        0x2A => Some("GRP_AFFIL_QUERY"),
        0x2B => Some("LOC_REG_RESP"),
        0x2C => Some("UNIT_REG_RESP"),
        0x2D => Some("UNIT_REG_CMD"),
        0x2F => Some("UNIT_DE_REG_ACK"),
        0x32 => Some("IDEN_UP_REQ"),
        0x33 => Some("IDEN_UP_TDMA"),
        0x34 => Some("IDEN_UP_VU"),
        0x3D => Some("IDEN_UP"),
        0x3A => Some("RFSS_STS_BCAST"),
        0x3B => Some("NET_STS_BCAST"),
        0x3C => Some("ADJ_STS_BCAST"),
        _ => None,
    }
}

/// A unit/group management message carried by an AMBTC PDU.
enum UnitInfo {
    /// Group affiliation response (opcode 0x28).
    GroupAffiliation {
        wacn: u32,
        system_id: u16,
        group: u16,
        announcement: u16,
        ga: u16,
        gav: u8,
        target: u32,
    },
    /// Unit registration response (opcode 0x2C).
    UnitRegistration {
        wacn: u32,
        system_id: u16,
        source_id: u32,
        /// Registration value (0 accepted, 1 failed, 2 denied, 3 refused).
        rv: u8,
    },
}

impl Pdu {
    /// Parse an MBT unit/group management message, if any.
    ///
    /// AMBTC carries the WACN/SYSID split across header bytes 8-9 and the
    /// first payload byte (dsd-neo's MBT field order).
    fn unit_info(&self) -> Option<UnitInfo> {
        if self.fmt != 0x17 {
            return None;
        }
        let h = &self.header;
        let p = &self.payload;
        let wacn = (u32::from(h[8]) << 12) | (u32::from(h[9]) << 4) | u32::from(p.first()? >> 4);
        let system_id = (u16::from(p.first()? & 0x0F) << 8) | u16::from(*p.get(1)?);
        match self.op {
            // The affiliation value lives beyond the eight data bytes this
            // PDU block layout exposes, so it is not reported here.
            0x28 if p.len() >= 8 => Some(UnitInfo::GroupAffiliation {
                wacn,
                system_id,
                group: (u16::from(p[2]) << 8) | u16::from(p[3]),
                announcement: (u16::from(p[4]) << 8) | u16::from(p[5]),
                ga: (u16::from(p[6]) << 8) | u16::from(p[7]),
                gav: if p.len().saturating_sub(4) > 8 {
                    p[8] & 0x03
                } else {
                    0
                },
                target: self.address,
            }),
            0x2C if p.len() >= 6 => Some(UnitInfo::UnitRegistration {
                wacn,
                system_id,
                source_id: (u32::from(p[2]) << 16) | (u32::from(p[3]) << 8) | u32::from(p[4]),
                rv: p[5] & 0x03,
            }),
            _ => None,
        }
    }

    /// Parse the trunking grant fields this PDU carries, if any.
    ///
    /// MBT payload offsets follow the standard MPDU layout used by
    /// dsd-neo/OP25: the header holds the source address and service
    /// options, and the first block holds the channels and group/target.
    fn grant(&self) -> Option<Grant> {
        let data_len = self.payload.len().saturating_sub(4);
        let be16 = |offset: usize| -> Option<u16> {
            if offset + 2 > data_len {
                return None;
            }
            Some(
                (u16::from(*self.payload.get(offset)?) << 8)
                    | u16::from(*self.payload.get(offset + 1)?),
            )
        };
        let u24 = |offset: usize| -> Option<u32> {
            if offset + 3 > data_len {
                return None;
            }
            Some(
                (u32::from(*self.payload.get(offset)?) << 16)
                    | (u32::from(*self.payload.get(offset + 1)?) << 8)
                    | u32::from(*self.payload.get(offset + 2)?),
            )
        };
        match self.op {
            // Group voice channel grant (explicit): channel T/R then group.
            0x00 => Some(Grant {
                unit: false,
                target: u32::from(be16(6)?),
                source: self.address,
                channel: be16(2)?,
                channel_r: be16(4),
            }),
            // Unit-to-unit voice grant/update: 24-bit target, then channel.
            0x04 | 0x06 => Some(Grant {
                unit: true,
                target: u24(7)?,
                source: self.address,
                channel: be16(10)?,
                channel_r: be16(12),
            }),
            _ => None,
        }
    }

    /// Telephone interconnect voice grant/update (0x08/0x09): channel,
    /// timer and target address.
    fn telephone_grant(&self) -> Option<(bool, u16, u16, u32)> {
        if self.fmt != 0x17 || !matches!(self.op, 0x08 | 0x09) {
            return None;
        }
        let p = &self.payload;
        let data_len = p.len().saturating_sub(4);
        if data_len < 6 {
            return None;
        }
        Some((
            self.op & 1 != 0,
            (u16::from(p[0]) << 8) | u16::from(p[1]),
            (u16::from(p[4]) << 8) | u16::from(p[5]),
            self.address,
        ))
    }

    /// Data channel grant (0x10 individual, 0x11 group).
    fn data_grant(&self) -> Option<DataGrant> {
        if self.fmt != 0x17 {
            return None;
        }
        let p = &self.payload;
        let data_len = p.len().saturating_sub(4);
        let be16 = |at: usize| -> Option<u16> {
            Some((u16::from(*p.get(at)?) << 8) | u16::from(*p.get(at + 1)?))
        };
        let u24 = |at: usize| -> Option<u32> {
            Some(
                (u32::from(*p.get(at)?) << 16)
                    | (u32::from(*p.get(at + 1)?) << 8)
                    | u32::from(*p.get(at + 2)?),
            )
        };
        match self.op {
            0x10 if data_len >= 12 => Some(DataGrant {
                individual: true,
                channel: be16(10)?,
                channel_r: (data_len >= 14).then(|| be16(12)).flatten(),
                target: Some(u24(7)?),
                group: None,
                source: self.address,
            }),
            0x11 if data_len >= 8 => Some(DataGrant {
                individual: false,
                channel: be16(2)?,
                channel_r: Some(be16(4)?),
                target: None,
                group: Some(be16(6)?),
                source: self.address,
            }),
            _ => None,
        }
    }

    /// Unit-to-unit answer request (0x05).
    fn unit_answer_request(&self) -> Option<(u8, u32, u32)> {
        if self.fmt != 0x17 || self.op != 0x05 {
            return None;
        }
        let p = &self.payload;
        if p.len().saturating_sub(4) < 8 {
            return None;
        }
        let source_id = (u32::from(p[5]) << 16) | (u32::from(p[6]) << 8) | u32::from(p[7]);
        Some((self.header[8], self.address, source_id))
    }

    /// Extended status/message/call-alert command metadata (0x18/0x1A/0x1C/0x1F).
    fn command_message(&self) -> Option<CommandMessage> {
        if self.fmt != 0x17 || !matches!(self.op, 0x18 | 0x1A | 0x1C | 0x1F) {
            return None;
        }
        let p = &self.payload;
        if p.len().saturating_sub(4) < 20 {
            return None;
        }
        let h = &self.header;
        let source_wacn = (u32::from(h[8]) << 12) | (u32::from(h[9]) << 4) | u32::from(p[0] >> 4);
        let source_system = (u16::from(p[0] & 0x0F) << 8) | u16::from(p[1]);
        let source_id = (u32::from(p[2]) << 16) | (u32::from(p[3]) << 8) | u32::from(p[4]);
        let target_wacn =
            (u32::from(p[13]) << 12) | (u32::from(p[14]) << 4) | u32::from(p[15] >> 4);
        let target_system = (u16::from(p[15] & 0x0F) << 8) | u16::from(p[16]);
        let target_id = (u32::from(p[17]) << 16) | (u32::from(p[18]) << 8) | u32::from(p[19]);
        Some(CommandMessage {
            op: self.op,
            source_wacn,
            source_system,
            source_id,
            target_wacn,
            target_system,
            target_id,
            value: (u16::from(p[5]) << 8) | u16::from(p[6]),
        })
    }

    /// Group affiliation query (0x2A).
    fn affiliation_query(&self) -> Option<(u32, u16, u32, u32)> {
        if self.fmt != 0x17 || self.op != 0x2A {
            return None;
        }
        let p = &self.payload;
        if p.len().saturating_sub(4) < 8 {
            return None;
        }
        let h = &self.header;
        let wacn = (u32::from(h[8]) << 12) | (u32::from(h[9]) << 4) | u32::from(p[0] >> 4);
        let system_id = (u16::from(p[0] & 0x0F) << 8) | u16::from(p[1]);
        let source_id = (u32::from(p[2]) << 16) | (u32::from(p[3]) << 8) | u32::from(p[4]);
        Some((wacn, system_id, source_id, self.address))
    }

    /// Roaming address command/update (0x36/0x37).
    fn roaming(&self) -> Option<RoamingMessage> {
        if self.fmt != 0x17 || !matches!(self.op, 0x36 | 0x37) {
            return None;
        }
        let p = &self.payload;
        if p.len().saturating_sub(4) < 3 {
            return None;
        }
        let h = &self.header;
        Some(RoamingMessage {
            update: self.op == 0x37,
            target: self.address,
            final_flag: h[8] & 0x80 != 0,
            msn: h[8] & 0x0F,
            wacn: (u32::from(h[9]) << 12) | (u32::from(p[0]) << 4) | u32::from(p[1] >> 4),
            system_id: (u16::from(p[1] & 0x0F) << 8) | u16::from(p[2]),
        })
    }

    fn protection_parameter(&self) -> Option<u8> {
        if self.fmt != 0x17 || self.op != 0x3E {
            return None;
        }
        Some(self.header[9])
    }

    /// Motorola MFID 0x90 group-regroup channel grant carried by an AMBTC
    /// PDU (fmt 0x17, opcode 0x02): channel T/R, supergroup and source
    /// address from the header.
    fn mfid90_regroup_grant(&self) -> Option<(u16, u16, u32, u16, u8)> {
        if self.fmt != 0x17 || !self.outbound || self.mfid != 0x90 || self.op != 0x02 {
            return None;
        }
        let p = &self.payload;
        if p.len().saturating_sub(4) < 6 {
            return None;
        }
        Some((
            (u16::from(p[0]) << 8) | u16::from(p[1]),
            (u16::from(p[2]) << 8) | u16::from(p[3]),
            self.address,
            (u16::from(p[4]) << 8) | u16::from(p[5]),
            self.header[8],
        ))
    }

    /// Foreign-system TDMA identifier update (AMBTC 0x33): reported for
    /// diagnostics but never applied to the current site's IDEN table.
    fn foreign_tdma_iden(&self) -> Option<ForeignIden> {
        if self.fmt != 0x17 || self.outbound == false || self.op != 0x33 {
            return None;
        }
        let p = &self.payload;
        let h = &self.header;
        if p.len().saturating_sub(4) < 7 {
            return None;
        }
        let base_freq = u32::from_be_bytes(p[0..4].try_into().ok()?);
        let sign = p[4] >> 7 != 0;
        let raw_offset = (u32::from(p[4] & 0x7F) << 6) | u32::from(p[5] >> 2);
        let offset = if sign {
            raw_offset as i32
        } else {
            -(raw_offset as i32)
        };
        Some(ForeignIden {
            iden: h[3] >> 4,
            channel_type: h[3] & 0x0F,
            wacn: (u32::from(h[4]) << 12) | (u32::from(h[5]) << 4) | u32::from(h[8] >> 4),
            system_id: (u16::from(h[8] & 0x0F) << 8) | u16::from(h[9]),
            base_hz: u64::from(base_freq) * 5,
            offset_units: offset,
            spacing: (u16::from(p[5] & 0x03) << 8) | u16::from(p[6]),
        })
    }

    /// Metadata-only description for inbound (ISP) MBT messages.
    fn inbound_message(&self) -> Option<InboundMessage> {
        if self.outbound {
            return None;
        }
        let p = &self.payload;
        let data_len = p.len().saturating_sub(4);
        let u16_at = |at: usize| -> Option<u16> {
            Some((u16::from(*p.get(at)?) << 8) | u16::from(*p.get(at + 1)?))
        };
        let u24_at = |at: usize| -> Option<u32> {
            Some(
                (u32::from(*p.get(at)?) << 16)
                    | (u32::from(*p.get(at + 1)?) << 8)
                    | u32::from(*p.get(at + 2)?),
            )
        };
        let source = || -> Option<u32> { u24_at(2) };
        let h = &self.header;
        let mut info = InboundMessage::default();
        match (self.mfid, self.op) {
            (0 | 1, 0x04) if data_len >= 5 => {
                let src = source()?;
                info.text = format!(
                    " ISP UU_V_SVC_REQ svc=0x{:02X} target={} src={src}",
                    h[8], self.address
                );
                info.target_id = Some(self.address);
                info.source_id = Some(src);
            }
            (0 | 1, 0x08) if self.fmt == 0x15 && data_len >= 3 => {
                let end = if data_len + 12 >= 18 { 3 } else { data_len };
                let digits: String = p[1..end.min(data_len)]
                    .iter()
                    .map(|byte| format!("{byte:02X}"))
                    .collect();
                let src = u24_at(3);
                let mut text = format!(" ISP TEL_EXPLICIT_DIAL digits={digits}");
                if let Some(src) = src {
                    text.push_str(&format!(" src={src}"));
                    info.source_id = Some(src);
                }
                info.text = text;
                info.target_id = Some(self.address);
            }
            (0 | 1, 0x09) if data_len >= 5 => {
                let src = source()?;
                info.text = format!(
                    " ISP TEL_PSTN_REQ svc=0x{:02X} target={} src={src}",
                    h[8], self.address
                );
                info.target_id = Some(self.address);
                info.source_id = Some(src);
            }
            (0 | 1, 0x0A) if data_len >= 5 => {
                let src = source()?;
                info.text = format!(
                    " ISP TEL_ANS_RESP svc=0x{:02X} response=0x{:02X} target={} src={src}",
                    h[8], h[9], self.address
                );
                info.target_id = Some(self.address);
                info.source_id = Some(src);
            }
            (0 | 1, 0x32) if data_len >= 5 => {
                let src = source()?;
                let wacn = (u32::from(h[3]) << 12) | (u32::from(h[4]) << 4) | u32::from(h[5] >> 4);
                let system_id = (u16::from(h[5] & 0x0F) << 8) | u16::from(h[6]);
                info.text =
                    format!(" ISP IDEN_UP_REQ wacn=0x{wacn:05X} sysid=0x{system_id:03X} src={src}");
                info.source_id = Some(src);
                info.wacn = Some(wacn);
                info.system_id = Some(system_id);
            }
            (0x90, 0x00) if data_len >= 6 => {
                let sg = u16_at(4)?;
                info.text = format!(
                    " MFID90 Group Regroup Voice Request svc=0x{:02X} sg={sg} src={}",
                    h[8], self.address
                );
                info.target_id = Some(u32::from(sg));
                info.talkgroup = Some(u32::from(sg));
                info.source_id = Some(self.address);
            }
            (0x90, 0x01) if data_len >= 3 => {
                let function = (u16::from(h[8]) << 8) | u16::from(h[9]);
                let argument = u24_at(0)?;
                info.text = format!(
                    " MFID90 Extended Function Response func=0x{function:04X} arg=0x{argument:06X} src={}",
                    self.address
                );
                info.source_id = Some(self.address);
            }
            _ => {
                info.text = format!(
                    " Inbound MBT metadata-only MFID=0x{:02X} op=0x{:02X}",
                    self.mfid, self.op
                );
            }
        }
        Some(info)
    }

    /// Parse a network or site status broadcast carried by an AMBTC PDU.
    ///
    /// AMBTC puts the opcode in the header, so the payload block starts
    /// directly with the message fields (dsd-neo's MBT offsets).
    fn broadcast(&self) -> Option<Broadcast> {
        if self.fmt != 0x17 {
            return None;
        }
        let h = &self.header;
        let p = &self.payload;
        let be16 = |offset: usize| -> Option<u16> {
            Some((u16::from(*p.get(offset)?) << 8) | u16::from(*p.get(offset + 1)?))
        };
        let system_id = (u16::from(h[4] & 0x0F) << 8) | u16::from(h[5]);
        match self.op {
            0x3B if p.len() >= 7 => Some(Broadcast {
                lra: h[3],
                wacn: Some((u32::from(p[0]) << 12) | (u32::from(p[1]) << 4) | u32::from(p[2] >> 4)),
                system_id: Some(system_id),
                rfss: None,
                site: None,
                channel: be16(3),
                channel_r: be16(5),
            }),
            0x3A if p.len() >= 6 => Some(Broadcast {
                lra: h[3],
                wacn: None,
                system_id: Some(system_id),
                rfss: Some(p[0]),
                site: Some(p[1]),
                channel: be16(2),
                channel_r: be16(4),
            }),
            0x3C if p.len() >= 2 => Some(Broadcast {
                lra: h[3],
                wacn: None,
                system_id: Some((u16::from(h[4] & 0x0F) << 8) | u16::from(h[5])),
                rfss: Some(h[8]),
                site: Some(h[9]),
                channel: be16(0),
                channel_r: None,
            }),
            _ => None,
        }
    }
}

/// Decoded Header Data Unit (DUID 0x0).
struct Hdu {
    /// 72-bit message indicator used by the encryption algorithm.
    mi: [u8; 9],
    /// Manufacturer ID.
    mfid: u8,
    /// Encryption algorithm ID (0x80 is clear).
    algid: u8,
    /// Encryption key ID.
    kid: u16,
    /// Talkgroup the encrypted call belongs to.
    tgid: u16,
}

/// HDU header (DUID 0x0): 36 shortened Golay(18,6,8) codewords carry a
/// 36-symbol RS(36,20,17) codeword, whose 20 data symbols hold the 72-bit
/// message indicator, MFID, ALGID, key ID and talkgroup.
fn decode_hdu(frame: &[bool]) -> Option<Hdu> {
    let mut hexbits = [0u8; 36];
    for (i, hexbit) in hexbits.iter_mut().enumerate() {
        let mut cw = 0u32;
        for j in 0..18 {
            let bit = *frame.get(HDU_CODEWORD_BITS[i * 18 + j] as usize)?;
            cw = (cw << 1) | u32::from(bit);
        }
        *hexbit = (golay24_decode_data(cw)? & 0x3F) as u8;
    }
    let corrected = rs36_20_decode(&hexbits)?;

    let (mi, j) = unpack_mi(&corrected, 0);
    let mfid = (corrected[j] << 2) | (corrected[j + 1] >> 4);
    let algid = ((corrected[j + 1] & 0x0F) << 4) | (corrected[j + 2] >> 2);
    let kid = (u16::from(corrected[j + 2] & 0x03) << 14)
        | (u16::from(corrected[j + 3]) << 8)
        | (u16::from(corrected[j + 4]) << 2)
        | u16::from(corrected[j + 5] >> 4);
    let tgid = (u16::from(corrected[j + 5] & 0x0F) << 12)
        | (u16::from(corrected[j + 6]) << 6)
        | u16::from(corrected[j + 7]);
    Some(Hdu {
        mi,
        mfid,
        algid,
        kid,
        tgid,
    })
}

/// Terminator-with-LC (DUID 0xF): twelve Golay(24,12) codewords carry the
/// same 24 RS-protected hexbits used by LDU1's Hamming-coded LCW.
fn decode_terminator_lcw(frame: &[bool]) -> Option<Lcw> {
    let mut hexbits = [0u8; 24];
    let mut k = 0usize;
    for pair in hexbits.chunks_mut(2) {
        let mut cw = 0u32;
        for _ in 0..24 {
            let bit = *frame.get(HDU_CODEWORD_BITS[k] as usize).unwrap_or(&false);
            cw = (cw << 1) | u32::from(bit);
            k += 1;
        }
        let data = golay24_decode_data(cw)?;
        pair[0] = (data >> 6) as u8;
        pair[1] = (data & 0x3F) as u8;
    }
    lcw_from_hexbits(&hexbits)
}

fn lcw_from_hexbits(hexbits: &[u8; 24]) -> Option<Lcw> {
    let corrected = rs24_12_decode(hexbits)?;
    let mut lcw = [0u8; 9];
    let mut j = 0usize;
    for i in (0..9).step_by(3) {
        lcw[i] = (corrected[j] << 2) | (corrected[j + 1] >> 4);
        lcw[i + 1] = ((corrected[j + 1] & 0x0F) << 4) | (corrected[j + 2] >> 2);
        lcw[i + 2] = ((corrected[j + 2] & 0x03) << 6) | corrected[j + 3];
        j += 4;
    }
    Some(parse_lcw(&lcw))
}

fn parse_lcw(lcw: &[u8; 9]) -> Lcw {
    let protect = lcw[0] & 0x80 != 0;
    let lco = lcw[0] & 0x3F;
    let mut out = Lcw {
        protect,
        group_id: None,
        source_id: None,
    };
    // Group Voice Channel User: MFID, service options, address, source.
    if !protect && lco == 0x00 {
        out.group_id = Some(u32::from(u16::from_be_bytes([lcw[4], lcw[5]])));
        out.source_id =
            Some((u32::from(lcw[6]) << 16) | (u32::from(lcw[7]) << 8) | u32::from(lcw[8]));
    }
    out
}

/// Extract the nine 144-bit IMBE voice codewords from an LDU payload.
///
/// `payload` is the frame body after the 48-bit sync, as stored in
/// [`DvFrame::payload`] for LDU1/LDU2.  Each codeword is in transmission
/// order and can be synthesized with
/// [`crate::vocoder::MbelibVocoder::decode_p25_voice`].
pub fn voice_codewords(payload: &[u8]) -> Option<[[bool; 144]; 9]> {
    let bit = |position: u16| -> Option<bool> {
        let position = usize::from(position).checked_sub(SYNC_LEN)?;
        payload
            .get(position / 8)
            .map(|byte| (byte >> (7 - position % 8)) & 1 != 0)
    };
    let mut out = [[false; 144]; 9];
    for (frame, codeword) in out.iter_mut().enumerate() {
        for (index, slot) in codeword.iter_mut().enumerate() {
            *slot = bit(IMBE_VOICE_BITS[frame][index])?;
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Reed-Solomon RS(24,12) over GF(2^6), polynomial x^6 + x + 1 (0x43)
// ---------------------------------------------------------------------------

const GF64_POLY: u8 = 0x43;
const GF64_ORDER: usize = 63;

fn gf64_exp() -> &'static [u8; 128] {
    use std::sync::OnceLock;
    static EXP: OnceLock<[u8; 128]> = OnceLock::new();
    EXP.get_or_init(|| {
        let mut exp = [0u8; 128];
        let mut x: u16 = 1;
        for slot in exp.iter_mut().take(GF64_ORDER) {
            *slot = x as u8;
            x <<= 1;
            if x & 0x40 != 0 {
                x ^= u16::from(GF64_POLY);
            }
        }
        for i in GF64_ORDER..128 {
            exp[i] = exp[i - GF64_ORDER];
        }
        exp
    })
}

fn gf64_log() -> &'static [u8; 64] {
    use std::sync::OnceLock;
    static LOG: OnceLock<[u8; 64]> = OnceLock::new();
    LOG.get_or_init(|| {
        let mut log = [0u8; 64];
        for (i, &value) in gf64_exp().iter().take(GF64_ORDER).enumerate() {
            log[value as usize] = i as u8;
        }
        log
    })
}

fn gf64_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    gf64_exp()[gf64_log()[a as usize] as usize + gf64_log()[b as usize] as usize]
}

fn gf64_inv(a: u8) -> Option<u8> {
    if a == 0 {
        None
    } else {
        Some(gf64_exp()[GF64_ORDER - gf64_log()[a as usize] as usize])
    }
}

fn gf64_pow(mut a: u8, mut n: u32) -> u8 {
    let mut out = 1u8;
    while n > 0 {
        if n & 1 != 0 {
            out = gf64_mul(out, a);
        }
        a = gf64_mul(a, a);
        n >>= 1;
    }
    out
}

/// Generator polynomial for roots alpha^1..alpha^12, ascending coefficients.
pub fn rs_generator() -> &'static [u8; 13] {
    use std::sync::OnceLock;
    static GEN: OnceLock<[u8; 13]> = OnceLock::new();
    GEN.get_or_init(|| {
        let mut g = [0u8; 13];
        g[0] = 1;
        let mut degree = 0usize;
        for root_index in 1..=12 {
            let root = gf64_exp()[root_index];
            let mut next = [0u8; 13];
            for (i, slot) in next.iter_mut().enumerate().take(degree + 2) {
                let shifted = if i > 0 { g[i - 1] } else { 0 };
                let scaled = if i <= degree { gf64_mul(g[i], root) } else { 0 };
                *slot = shifted ^ scaled;
            }
            g = next;
            degree += 1;
        }
        g
    })
}

fn rs_syndromes(cw: &[u8], parity: usize) -> Vec<u8> {
    let mut syndromes = vec![0u8; parity];
    for (j, syndrome) in syndromes.iter_mut().enumerate() {
        let x = gf64_exp()[j + 1];
        let mut acc = 0u8;
        for &symbol in cw {
            acc = gf64_mul(acc, x) ^ symbol;
        }
        *syndrome = acc;
    }
    syndromes
}

fn eval_poly(coeffs: &[u8], x: u8) -> u8 {
    let mut acc = 0u8;
    for &c in coeffs.iter().rev() {
        acc = gf64_mul(acc, x) ^ c;
    }
    acc
}

/// Berlekamp-Massey: ascending coefficients of the error locator polynomial.
fn rs_error_locator(syndromes: &[u8]) -> Option<Vec<u8>> {
    let mut c = vec![1u8];
    let mut b = vec![1u8];
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b_scale = 1u8;
    for n in 0..syndromes.len() {
        let mut discrepancy = syndromes[n];
        for i in 1..=l {
            discrepancy ^= gf64_mul(c.get(i).copied().unwrap_or(0), syndromes[n - i]);
        }
        if discrepancy == 0 {
            m += 1;
            continue;
        }
        let scale = gf64_mul(discrepancy, gf64_inv(b_scale)?);
        let previous = c.clone();
        if c.len() < b.len() + m {
            c.resize(b.len() + m, 0);
        }
        for i in 0..b.len() {
            c[i + m] ^= gf64_mul(scale, b[i]);
        }
        if 2 * l <= n {
            l = n + 1 - l;
            b = previous;
            b_scale = discrepancy;
            m = 1;
        } else {
            m += 1;
        }
    }
    c.truncate(l + 1);
    while c.len() < l + 1 {
        c.push(0);
    }
    Some(c)
}

fn solve_magnitudes(positions: &[usize], syndromes: &[u8]) -> Option<Vec<u8>> {
    let n = positions.len();
    let mut a = vec![vec![0u8; n + 1]; n];
    for j in 0..n {
        for (l, &position) in positions.iter().enumerate() {
            a[j][l] = gf64_pow(gf64_exp()[position], (j + 1) as u32);
        }
        a[j][n] = syndromes[j];
    }
    for col in 0..n {
        let pivot = (col..n).find(|&r| a[r][col] != 0)?;
        a.swap(col, pivot);
        let inv = gf64_inv(a[col][col])?;
        for x in col..=n {
            a[col][x] = gf64_mul(a[col][x], inv);
        }
        for r in 0..n {
            if r != col {
                let factor = a[r][col];
                if factor != 0 {
                    for x in col..=n {
                        a[r][x] ^= gf64_mul(factor, a[col][x]);
                    }
                }
            }
        }
    }
    Some((0..n).map(|r| a[r][n]).collect())
}

/// Correct a full-length GF(64) Reed-Solomon codeword with known erasures.
///
/// `received` is the whole `63`-symbol code space (shortened leading data and
/// punctured parity are zero placeholders); `erasures` lists the full symbol
/// indices whose values are unknown (punctured parity, or a soft erasure).
/// Up to `2 * errors + erasures <= parity` symbols are correctable.  This is
/// the Reed-Solomon (63,35) form P25 Phase 2 uses for its FACCH/SACCH.
pub(crate) fn rs_decode_erasures(
    received: &[u8],
    parity: usize,
    erasures: &[usize],
    max_errors: usize,
) -> Option<Vec<u8>> {
    let full_len = received.len();
    if full_len == 0 || parity >= full_len || erasures.len() > parity {
        return None;
    }
    let syndromes = rs_syndromes(received, parity);
    if syndromes.iter().all(|&s| s == 0) {
        return Some(received.to_vec());
    }
    // Erasure locator, ascending coefficients: product of (1 + X_e x).
    let mut gamma = vec![1u8];
    for &index in erasures {
        if index >= full_len {
            return None;
        }
        let position = full_len - 1 - index;
        let x = gf64_exp()[position % GF64_ORDER];
        let mut next = vec![0u8; gamma.len() + 1];
        for (i, &coefficient) in gamma.iter().enumerate() {
            next[i] ^= coefficient;
            next[i + 1] ^= gf64_mul(x, coefficient);
        }
        gamma = next;
    }
    // Forney syndromes: divide the erasure locators out of the syndrome
    // sequence (one synthetic division per erasure), leaving the errors.
    let mut forney = syndromes.clone();
    for &index in erasures {
        let position = full_len - 1 - index;
        let x = gf64_exp()[position % GF64_ORDER];
        let length = forney.len();
        for j in 0..length.saturating_sub(1) {
            forney[j] = gf64_mul(forney[j], x) ^ forney[j + 1];
        }
        forney.pop();
    }
    let lambda = if forney.is_empty() {
        vec![1u8]
    } else {
        rs_error_locator(&forney)?
    };
    // Combined error+erasure locator.
    let mut locator = vec![0u8; gamma.len() + lambda.len() - 1];
    for (i, &g) in gamma.iter().enumerate() {
        for (j, &l) in lambda.iter().enumerate() {
            locator[i + j] ^= gf64_mul(g, l);
        }
    }
    let mut positions = Vec::new();
    for position in 0..full_len {
        // The locator's roots are the inverses of the error locations.
        let x = gf64_exp()[(GF64_ORDER - position % GF64_ORDER) % GF64_ORDER];
        if eval_poly(&locator, x) == 0 {
            positions.push(position);
        }
    }
    if positions.len() < erasures.len() {
        return None;
    }
    let errors = positions.len() - erasures.len();
    if 2 * errors + erasures.len() > parity || errors > max_errors {
        return None;
    }
    let magnitudes = solve_magnitudes(&positions, &syndromes)?;
    let mut corrected = received.to_vec();
    for (&position, magnitude) in positions.iter().zip(magnitudes) {
        corrected[full_len - 1 - position] ^= magnitude;
    }
    if rs_syndromes(&corrected, parity).iter().any(|&s| s != 0) {
        return None;
    }
    Some(corrected)
}

/// Correct a shortened RS codeword with `parity` check symbols, rejecting
/// corrections beyond `max_errors` or outside the received part.
fn rs_decode_shortened(received: &[u8], parity: usize, max_errors: usize) -> Option<Vec<u8>> {
    let syndromes = rs_syndromes(received, parity);
    if syndromes.iter().all(|&s| s == 0) {
        return Some(received.to_vec());
    }
    let locator = rs_error_locator(&syndromes)?;
    let errors = locator.len().saturating_sub(1);
    if errors == 0 || errors > max_errors {
        return None;
    }
    let mut positions = Vec::with_capacity(errors);
    for position in 0..received.len() {
        // alpha^-position, i.e. the Chien search over transmitted powers.
        if eval_poly(&locator, gf64_exp()[GF64_ORDER - position]) == 0 {
            positions.push(position);
        }
    }
    if positions.len() != errors {
        return None;
    }
    let magnitudes = solve_magnitudes(&positions, &syndromes)?;
    let mut corrected = received.to_vec();
    for (&position, magnitude) in positions.iter().zip(magnitudes) {
        corrected[received.len() - 1 - position] ^= magnitude;
    }
    if rs_syndromes(&corrected, parity).iter().any(|&s| s != 0) {
        return None;
    }
    Some(corrected)
}

/// Correct the 24-symbol shortened RS(24,12) codeword, rejecting more than
/// five corrections (matching OP25) or corrections outside the received part.
fn rs24_12_decode(received: &[u8; 24]) -> Option<[u8; 24]> {
    let corrected = rs_decode_shortened(received, 12, 5)?;
    corrected.try_into().ok()
}

/// Correct the 36-symbol shortened RS(36,20,17) codeword used by the HDU
/// header.  OP25 refuses more than seven corrections on air.
fn rs36_20_decode(received: &[u8; 36]) -> Option<[u8; 36]> {
    let corrected = rs_decode_shortened(received, 16, 7)?;
    corrected.try_into().ok()
}

/// Correct the 24-symbol shortened RS(24,16,9) encryption sync used by
/// LDU2.  OP25 refuses more than three corrections on air.
fn rs24_16_decode(received: &[u8; 24]) -> Option<[u8; 24]> {
    let corrected = rs_decode_shortened(received, 8, 3)?;
    corrected.try_into().ok()
}

/// Systematic encoder used by the tests and signal generators.
pub fn rs24_12_encode(data: &[u8; 12]) -> [u8; 24] {
    let g = rs_generator();
    let mut rem = [0u8; 12];
    for &symbol in data {
        let feedback = symbol ^ rem[0];
        rem.copy_within(1.., 0);
        rem[11] = 0;
        if feedback != 0 {
            for i in 0..12 {
                rem[i] ^= gf64_mul(feedback, g[11 - i]);
            }
        }
    }
    let mut cw = [0u8; 24];
    cw[..12].copy_from_slice(data);
    cw[12..].copy_from_slice(&rem);
    cw
}

fn rs_generator_for(parity: usize) -> Vec<u8> {
    let mut g = vec![0u8; parity + 1];
    g[0] = 1;
    let mut degree = 0usize;
    for root_index in 1..=parity {
        let root = gf64_exp()[root_index];
        let mut next = vec![0u8; parity + 1];
        for (i, slot) in next.iter_mut().enumerate().take(degree + 2) {
            let shifted = if i > 0 { g[i - 1] } else { 0 };
            let scaled = if i <= degree { gf64_mul(g[i], root) } else { 0 };
            *slot = shifted ^ scaled;
        }
        g = next;
        degree += 1;
    }
    g
}

pub(crate) fn rs_encode_shortened(data: &[u8], parity: usize) -> Vec<u8> {
    let g = rs_generator_for(parity);
    let mut rem = vec![0u8; parity];
    for &symbol in data {
        let feedback = symbol ^ rem[0];
        rem.copy_within(1.., 0);
        rem[parity - 1] = 0;
        if feedback != 0 {
            for i in 0..parity {
                rem[i] ^= gf64_mul(feedback, g[parity - 1 - i]);
            }
        }
    }
    let mut cw = vec![0u8; data.len() + parity];
    cw[..data.len()].copy_from_slice(data);
    cw[data.len()..].copy_from_slice(&rem);
    cw
}

/// Systematic RS(36,20,17) encoder used by the HDU signal generator.
pub fn rs36_20_encode(data: &[u8; 20]) -> [u8; 36] {
    rs_encode_shortened(data, 16).try_into().unwrap()
}

/// Systematic RS(24,16,9) encoder used by the LDU2 signal generator.
pub fn rs24_16_encode(data: &[u8; 16]) -> [u8; 24] {
    rs_encode_shortened(data, 8).try_into().unwrap()
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

fn fill_sync_nid(bits: &mut [bool], nac: u16, duid: u8) {
    let info = ((nac & 0xFFF) << 4) | u16::from(duid & 0xF);
    let mut cw = bch63_16_encode(info);
    if duid == 0x5 || duid == 0xA {
        cw |= 1;
    }
    for i in 0..SYNC_LEN {
        bits[i] = (SYNC_BITS >> (SYNC_LEN - 1 - i)) & 1 != 0;
    }
    let mut n = 0usize;
    for i in NID_START..NID_END {
        if i == 70 || i == 71 {
            continue;
        }
        bits[i] = (cw >> (63 - n)) & 1 != 0;
        n += 1;
    }
}

fn bits_to_symbols(bits: &[bool]) -> Vec<f32> {
    bits.chunks(2)
        .map(|pair| {
            let mut d = u8::from(pair[0]) << 1;
            if pair.len() > 1 {
                d |= u8::from(pair[1]);
            }
            match d {
                1 => 3.0,
                0 => 1.0,
                2 => -1.0,
                _ => -3.0,
            }
        })
        .collect()
}

/// Build a P25 frame carrying `nac` and `duid`, including the status symbols
/// that straddle the NID.  Returns 4FSK symbols.
pub fn encode_frame(nac: u16, duid: u8) -> Vec<f32> {
    let mut bits = vec![false; 200];
    fill_sync_nid(&mut bits, nac, duid);
    bits_to_symbols(&bits)
}

pub fn lcw_hexbits(lcw: &[u8; 9]) -> [u8; 12] {
    let mut hexbits = [0u8; 12];
    for i in (0..9).step_by(3) {
        let j = i / 3 * 4;
        hexbits[j] = lcw[i] >> 2;
        hexbits[j + 1] = ((lcw[i] & 0x03) << 4) | (lcw[i + 1] >> 4);
        hexbits[j + 2] = ((lcw[i + 1] & 0x0F) << 2) | (lcw[i + 2] >> 6);
        hexbits[j + 3] = lcw[i + 2] & 0x3F;
    }
    hexbits
}

/// Build a 1728-bit LDU1 carrying `lcw` and nine IMBE voice codewords.
pub fn encode_ldu1_voice(nac: u16, lcw: &[u8; 9], voice: &[[bool; 144]; 9]) -> Vec<f32> {
    let mut bits = vec![false; 1728];
    fill_sync_nid(&mut bits, nac, 0x5);

    let codeword = rs24_12_encode(&lcw_hexbits(lcw));
    for i in 0..24 {
        let cw = hamming_10_6_encode(codeword[i]);
        for j in 0..10 {
            let bit = (cw >> (9 - j)) & 1 != 0;
            bits[IMBE_LDU_LS_DATA_BITS[i * 10 + j] as usize] = bit;
        }
    }
    for (frame, codeword) in voice.iter().enumerate() {
        for (index, &bit) in codeword.iter().enumerate() {
            bits[IMBE_VOICE_BITS[frame][index] as usize] = bit;
        }
    }
    bits_to_symbols(&bits)
}

/// Build a 1728-bit LDU1 with zero voice bits.
pub fn encode_ldu1(nac: u16, lcw: &[u8; 9]) -> Vec<f32> {
    encode_ldu1_voice(nac, lcw, &[[false; 144]; 9])
}

/// Build a 1728-bit LDU2 carrying the encryption sync and nine IMBE voice
/// codewords.
pub fn encode_ldu2_voice(
    nac: u16,
    mi: &[u8; 9],
    algid: u8,
    kid: u16,
    voice: &[[bool; 144]; 9],
) -> Vec<f32> {
    let mut bits = vec![false; 1728];
    fill_sync_nid(&mut bits, nac, 0xA);

    let mut hexbits = [0u8; 16];
    for i in (0..9).step_by(3) {
        let j = i / 3 * 4;
        hexbits[j] = mi[i] >> 2;
        hexbits[j + 1] = ((mi[i] & 0x03) << 4) | (mi[i + 1] >> 4);
        hexbits[j + 2] = ((mi[i + 1] & 0x0F) << 2) | (mi[i + 2] >> 6);
        hexbits[j + 3] = mi[i + 2] & 0x3F;
    }
    hexbits[12] = algid >> 2;
    hexbits[13] = ((algid & 0x03) << 4) | ((kid >> 12) as u8 & 0x0F);
    hexbits[14] = ((kid >> 6) & 0x3F) as u8;
    hexbits[15] = (kid & 0x3F) as u8;

    let codeword = rs24_16_encode(&hexbits);
    for i in 0..24 {
        let cw = hamming_10_6_encode(codeword[i]);
        for j in 0..10 {
            let bit = (cw >> (9 - j)) & 1 != 0;
            bits[IMBE_LDU_LS_DATA_BITS[i * 10 + j] as usize] = bit;
        }
    }
    for (frame, codeword) in voice.iter().enumerate() {
        for (index, &bit) in codeword.iter().enumerate() {
            bits[IMBE_VOICE_BITS[frame][index] as usize] = bit;
        }
    }
    bits_to_symbols(&bits)
}

/// Build a 1728-bit LDU2 with zero voice bits.
pub fn encode_ldu2(nac: u16, mi: &[u8; 9], algid: u8, kid: u16) -> Vec<f32> {
    encode_ldu2_voice(nac, mi, algid, kid, &[[false; 144]; 9])
}

/// Solve for the two CRC bytes that make a twelve-byte header check to zero
/// under OP25's complemented CRC convention (used by the signal generator).
fn p25_header_crc(data: &[u8; 10]) -> [u8; 2] {
    for candidate in 0..=0xFFFFu16 {
        let mut header = [0u8; 12];
        header[..10].copy_from_slice(data);
        header[10..].copy_from_slice(&candidate.to_be_bytes());
        if p25_crc16(&header) == 0 {
            return candidate.to_be_bytes();
        }
    }
    [0, 0]
}

fn place_pdu_block(stripped: &mut [bool], start: usize, block: &[u8; 12]) {
    let coded = trellis_encode_block(block);
    for (j, &bit) in coded.iter().enumerate() {
        stripped[start + usize::from(P25_BLOCK_DEINTERLEAVE[j])] = bit;
    }
}

/// Build a PDU (DUID 0xC) carrying one eight-byte payload block in
/// multi-block trunking format.
pub fn encode_pdu(nac: u16, fmt: u8, sap: u8, op: u8, payload: &[u8; 8]) -> Vec<f32> {
    let mut header = [0u8; 12];
    header[0] = 0x20 | (fmt & 0x1F);
    header[1] = sap & 0x3F;
    header[6] = 1; // one payload block
    header[7] = op & 0x3F;
    let prefix: [u8; 10] = header[..10].try_into().unwrap();
    header[10..12].copy_from_slice(&p25_header_crc(&prefix));

    let mut block = [0u8; 12];
    block[..8].copy_from_slice(payload);
    block[8..12].copy_from_slice(&p25_crc32_bits(payload, 64).to_be_bytes());

    encode_pdu_blocks(nac, &header, &block)
}

/// Assemble a one-block PDU (DUID 0xC) from an already-built header and
/// payload block.
fn encode_pdu_blocks(nac: u16, header: &[u8; 12], block: &[u8; 12]) -> Vec<f32> {
    let mut raw = vec![false; 962];
    fill_sync_nid(&mut raw, nac, 0xC);
    let mut stripped = strip_status_bits(&raw);
    place_pdu_block(&mut stripped, 112, header);
    place_pdu_block(&mut stripped, 308, block);
    merge_status_bits(&mut raw, &stripped);
    bits_to_symbols(&raw)
}

/// Build an unconfirmed MBT PDU (fmt 0x15) carrying a group voice channel
/// grant (opcode 0x00) with the given source, talkgroup and channels.
pub fn encode_pdu_group_grant(
    nac: u16,
    source: u32,
    group: u16,
    channel: u16,
    channel_r: u16,
    service: u8,
) -> Vec<f32> {
    let mut header = [0u8; 12];
    header[0] = 0x35;
    header[1] = 0x3D;
    header[2] = 0x00; // standard MFID
    header[3] = (source >> 16) as u8;
    header[4] = (source >> 8) as u8;
    header[5] = source as u8;
    header[6] = 1; // one payload block
    header[8] = service;
    let prefix: [u8; 10] = header[..10].try_into().unwrap();
    header[10..12].copy_from_slice(&p25_header_crc(&prefix));

    let mut payload = [0u8; 8];
    payload[0] = 0x00; // GRP_V_CH_GRANT in the unconfirmed MBT layout
    payload[2..4].copy_from_slice(&channel.to_be_bytes());
    payload[4..6].copy_from_slice(&channel_r.to_be_bytes());
    payload[6..8].copy_from_slice(&group.to_be_bytes());

    let mut block = [0u8; 12];
    block[..8].copy_from_slice(&payload);
    block[8..12].copy_from_slice(&p25_crc32_bits(&payload, 64).to_be_bytes());

    encode_pdu_blocks(nac, &header, &block)
}

/// Assemble an alternate MBTC PDU (fmt 0x17), where the opcode is in the
/// header and the payload block starts with the message fields.
fn encode_pdu_ambtc(nac: u16, op: u8, header: [u8; 12], payload: &[u8; 8]) -> Vec<f32> {
    encode_pdu_ambtc_dir(nac, op, header, payload, true)
}

fn encode_pdu_ambtc_dir(
    nac: u16,
    op: u8,
    mut header: [u8; 12],
    payload: &[u8; 8],
    outbound: bool,
) -> Vec<f32> {
    header[0] = (if outbound { 0x20 } else { 0x00 }) | 0x17;
    header[1] = 0x3D;
    header[6] = 1; // one payload block
    header[7] = op & 0x3F;
    let prefix: [u8; 10] = header[..10].try_into().unwrap();
    header[10..12].copy_from_slice(&p25_header_crc(&prefix));

    let mut block = [0u8; 12];
    block[..8].copy_from_slice(payload);
    block[8..12].copy_from_slice(&p25_crc32_bits(payload, 64).to_be_bytes());

    encode_pdu_blocks(nac, &header, &block)
}

/// Build an AMBTC PDU carrying a Network Status Broadcast (opcode 0x3B).
pub fn encode_pdu_net_status(
    nac: u16,
    wacn: u32,
    system_id: u16,
    lra: u8,
    channel: u16,
    channel_r: u16,
) -> Vec<f32> {
    let mut header = [0u8; 12];
    header[3] = lra;
    header[4] = ((system_id >> 8) as u8) & 0x0F;
    header[5] = system_id as u8;
    let mut payload = [0u8; 8];
    payload[0] = (wacn >> 12) as u8;
    payload[1] = (wacn >> 4) as u8;
    payload[2] = ((wacn & 0x0F) << 4) as u8;
    payload[3..5].copy_from_slice(&channel.to_be_bytes());
    payload[5..7].copy_from_slice(&channel_r.to_be_bytes());
    encode_pdu_ambtc(nac, 0x3B, header, &payload)
}

/// Build an AMBTC PDU carrying an RFSS Status Broadcast (opcode 0x3A).
pub fn encode_pdu_rfss_status(
    nac: u16,
    system_id: u16,
    lra: u8,
    rfss: u8,
    site: u8,
    channel: u16,
    channel_r: u16,
) -> Vec<f32> {
    let mut header = [0u8; 12];
    header[3] = lra;
    header[4] = ((system_id >> 8) as u8) & 0x0F;
    header[5] = system_id as u8;
    let mut payload = [0u8; 8];
    payload[0] = rfss;
    payload[1] = site;
    payload[2..4].copy_from_slice(&channel.to_be_bytes());
    payload[4..6].copy_from_slice(&channel_r.to_be_bytes());
    encode_pdu_ambtc(nac, 0x3A, header, &payload)
}

fn set_tsbk_bits(block: &mut [u8; 12], start: usize, len: usize, value: u32) {
    for i in 0..len {
        let bit = (value >> (len - 1 - i)) & 1 != 0;
        let index = start + i;
        if bit {
            block[index / 8] |= 1 << (7 - index % 8);
        } else {
            block[index / 8] &= !(1 << (7 - index % 8));
        }
    }
}

fn finish_tsbk(mut block: [u8; 12], last: bool) -> [u8; 12] {
    if last {
        block[0] |= 0x80;
    }
    let prefix: [u8; 10] = block[..10].try_into().unwrap();
    block[10..12].copy_from_slice(&p25_header_crc(&prefix));
    block
}

/// Build a TSDU (DUID 0x7) carrying an IDEN_UP, a group voice grant and a
/// network status broadcast.  The grant's channel resolves to
/// 851.0625 MHz via the IDEN_UP entry.
pub fn encode_tsdu_control(nac: u16) -> Vec<f32> {
    // IDEN_UP: band 1, base 851.000000 MHz, 12.5 kHz spacing, +1 MHz offset.
    let mut iden = [0u8; 12];
    iden[0] = 0x3D;
    set_tsbk_bits(&mut iden, 16, 4, 1);
    set_tsbk_bits(&mut iden, 20, 9, 100); // 12.5 kHz bandwidth
    set_tsbk_bits(&mut iden, 29, 1, 1); // positive transmit offset
    set_tsbk_bits(&mut iden, 30, 8, 4); // 1 MHz
    set_tsbk_bits(&mut iden, 38, 10, 100); // 12.5 kHz spacing
    set_tsbk_bits(&mut iden, 48, 32, 170_200_000); // 851 MHz in 5 Hz units
    let iden = finish_tsbk(iden, false);

    // Group voice grant: channel 1/5, group 0x1234, source 0xABCDEF.
    let mut grant = [0u8; 12];
    grant[0] = 0x00;
    set_tsbk_bits(&mut grant, 24, 4, 1);
    set_tsbk_bits(&mut grant, 28, 12, 5);
    set_tsbk_bits(&mut grant, 40, 16, 0x1234);
    set_tsbk_bits(&mut grant, 56, 24, 0x00AB_CDEF);
    let grant = finish_tsbk(grant, false);

    // Network status: LRA 0x12, WACN 0xABCDE, SYSID 0x123, channel 1/5.
    let mut net = [0u8; 12];
    net[0] = 0x3B;
    set_tsbk_bits(&mut net, 16, 8, 0x12);
    set_tsbk_bits(&mut net, 24, 20, 0xABCDE);
    set_tsbk_bits(&mut net, 44, 12, 0x123);
    set_tsbk_bits(&mut net, 56, 4, 1);
    set_tsbk_bits(&mut net, 60, 12, 5);
    let net = finish_tsbk(net, true);
    encode_tsdu(nac, &[iden, grant, net])
}

/// Build a TSDU (DUID 0x7) carrying a TDMA IDEN_UP and a group voice grant.
/// The grant's channel 1/6 resolves to carrier 3 (2 timeslots), i.e.
/// 851.0375 MHz downlink and 852.2875 MHz uplink.
pub fn encode_tsdu_tdma_control(nac: u16) -> Vec<f32> {
    // IDEN_UP_TDMA: band 1, channel type 3 (2 slots), base 851.000000 MHz,
    // 12.5 kHz spacing, +1.25 MHz offset (100 spacing units).
    let mut iden = [0u8; 12];
    iden[0] = 0x33;
    set_tsbk_bits(&mut iden, 16, 4, 1);
    set_tsbk_bits(&mut iden, 20, 4, 3); // channel type: TDMA, 2 slots
    set_tsbk_bits(&mut iden, 24, 1, 1); // positive transmit offset
    set_tsbk_bits(&mut iden, 25, 13, 100); // 100 * 12.5 kHz
    set_tsbk_bits(&mut iden, 38, 10, 100); // 12.5 kHz spacing
    set_tsbk_bits(&mut iden, 48, 32, 170_200_000); // 851 MHz in 5 Hz units
    let iden = finish_tsbk(iden, false);

    // Group voice grant: channel 1/6, group 0x1234, source 0xABCDEF.
    let mut grant = [0u8; 12];
    grant[0] = 0x00;
    set_tsbk_bits(&mut grant, 24, 4, 1);
    set_tsbk_bits(&mut grant, 28, 12, 6);
    set_tsbk_bits(&mut grant, 40, 16, 0x1234);
    set_tsbk_bits(&mut grant, 56, 24, 0x00AB_CDEF);
    let grant = finish_tsbk(grant, true);

    encode_tsdu(nac, &[iden, grant])
}

/// Assemble a TSDU frame from up to three CRC-finished TSBK blocks.
fn encode_tsdu(nac: u16, blocks: &[[u8; 12]]) -> Vec<f32> {
    let mut raw = vec![false; 720];
    fill_sync_nid(&mut raw, nac, 0x7);
    let mut stripped = strip_status_bits(&raw);
    for (i, block) in blocks.iter().enumerate() {
        place_pdu_block(&mut stripped, 112 + i * 196, block);
    }
    merge_status_bits(&mut raw, &stripped);
    bits_to_symbols(&raw)
}

/// Build a Header Data Unit (DUID 0x0) carrying the encryption parameters.
pub fn encode_hdu(nac: u16, mi: &[u8; 9], mfid: u8, algid: u8, kid: u16, tgid: u16) -> Vec<f32> {
    let mut bits = vec![false; 792];
    fill_sync_nid(&mut bits, nac, 0x0);

    let mut hexbits = [0u8; 20];
    for i in (0..9).step_by(3) {
        let j = i / 3 * 4;
        hexbits[j] = mi[i] >> 2;
        hexbits[j + 1] = ((mi[i] & 0x03) << 4) | (mi[i + 1] >> 4);
        hexbits[j + 2] = ((mi[i + 1] & 0x0F) << 2) | (mi[i + 2] >> 6);
        hexbits[j + 3] = mi[i + 2] & 0x3F;
    }
    hexbits[12] = mfid >> 2;
    hexbits[13] = ((mfid & 0x03) << 4) | (algid >> 4);
    hexbits[14] = ((algid & 0x0F) << 2) | ((kid >> 14) as u8 & 0x03);
    hexbits[15] = ((kid >> 8) & 0x3F) as u8;
    hexbits[16] = ((kid >> 2) & 0x3F) as u8;
    hexbits[17] = (((kid & 0x03) << 4) as u8) | ((tgid >> 12) as u8 & 0x0F);
    hexbits[18] = ((tgid >> 6) & 0x3F) as u8;
    hexbits[19] = (tgid & 0x3F) as u8;

    let codeword = rs36_20_encode(&hexbits);
    let mut k = 0usize;
    for &hexbit in &codeword {
        let golay = crate::dv::fec::golay24_encode(u32::from(hexbit));
        for j in 0..18 {
            let bit = (golay >> (17 - j)) & 1 != 0;
            bits[HDU_CODEWORD_BITS[k] as usize] = bit;
            k += 1;
        }
    }
    bits_to_symbols(&bits)
}

/// Build a terminator-with-LC (DUID 0xF) frame carrying `lcw`.
#[cfg(test)]
fn encode_terminator_lcw(nac: u16, lcw: &[u8; 9]) -> Vec<f32> {
    let mut bits = vec![false; 1728];
    fill_sync_nid(&mut bits, nac, 0xF);

    let codeword = rs24_12_encode(&lcw_hexbits(lcw));
    let mut k = 0usize;
    for pair in codeword.chunks(2) {
        let data = (u16::from(pair[0]) << 6) | u16::from(pair[1]);
        let golay = crate::dv::fec::golay24_encode(u32::from(data));
        for j in 0..24 {
            let bit = (golay >> (23 - j)) & 1 != 0;
            bits[HDU_CODEWORD_BITS[k] as usize] = bit;
            k += 1;
        }
    }
    bits_to_symbols(&bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bch_encodes_known_nid() {
        // The BCH code must be systematic: the top 16 bits are the info.
        for info in [0u16, 0x1235, 0xFFFA] {
            let cw = bch63_16_encode(info);
            assert_eq!((cw >> 48) as u16, info);
        }
    }

    #[test]
    fn nid_and_nac_decode() {
        let symbols = encode_frame(0x123, 0x5);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.nac == Some(0x123))
            .expect("NID not decoded");
        assert!(frame.frame_type.contains("LDU1"));
    }

    fn symbols_to_bits(symbols: &[f32]) -> Vec<bool> {
        let mut bits = Vec::with_capacity(symbols.len() * 2);
        for &symbol in symbols {
            let dibit = match symbol {
                value if value > 2.0 => 1u8,
                value if value > 0.0 => 0,
                value if value > -2.0 => 2,
                _ => 3,
            };
            bits.push(dibit >> 1 != 0);
            bits.push(dibit & 1 != 0);
        }
        bits
    }

    #[test]
    fn ldu1_survives_sync_bit_errors() {
        let lcw = group_voice_lcw(0x123456, 0x0BEE, false);
        let mut bits = symbols_to_bits(&encode_ldu1(0x293, &lcw));
        for bit in [3, 11, 20, 27, 40] {
            bits[bit] = !bits[bit];
        }
        let out = decode(&bits_to_symbols(&bits), 4800.0);
        let frame = out
            .iter()
            .find(|frame| frame.metadata.nac == Some(0x293))
            .expect("LDU1 with a damaged sync not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x123456));
        assert_eq!(frame.metadata.talkgroup, Some(0x0BEE));
    }

    #[test]
    fn tolerant_sync_without_payload_validation_is_rejected() {
        let mut bits = symbols_to_bits(&encode_frame(0x123, 0x5));
        for bit in [3, 11, 20, 27, 40] {
            bits[bit] = !bits[bit];
        }
        let out = decode(&bits_to_symbols(&bits), 4800.0);
        assert!(out.is_empty(), "tolerant sync invented a frame");
    }

    fn group_voice_lcw(source: u32, group: u16, protect: bool) -> [u8; 9] {
        let mut lcw = [0u8; 9];
        lcw[0] = if protect { 0x80 } else { 0x00 }; // PB + LCO 0
        lcw[4] = (group >> 8) as u8;
        lcw[5] = group as u8;
        lcw[6] = (source >> 16) as u8;
        lcw[7] = (source >> 8) as u8;
        lcw[8] = source as u8;
        lcw
    }

    #[test]
    fn hamming_corrects_a_single_bit() {
        // Codewords match OP25's p25craft.py hamming_10_6_3_encode.
        assert_eq!(hamming_10_6_encode(1), 28);
        assert_eq!(hamming_10_6_encode(0x2A), 678);
        assert_eq!(hamming_10_6_encode(0x3F), 1008);
        for data in [0u8, 1, 0x2A, 0x3F] {
            let cw = hamming_10_6_encode(data);
            assert_eq!(
                hamming_10_6_decode(((cw >> 4) & 0x3F) as u8, (cw & 0x0F) as u8),
                data
            );
            for bit in 0..10 {
                let corrupt = cw ^ (1u16 << bit);
                assert_eq!(
                    hamming_10_6_decode(((corrupt >> 4) & 0x3F) as u8, (corrupt & 0x0F) as u8),
                    data,
                    "data {data:#x} bit {bit}"
                );
            }
        }
    }

    #[test]
    fn rs24_12_matches_the_op25_reference_encoder() {
        // Vectors generated with OP25's p25craft.py rs_24_12_13_encode.
        let data: [u8; 12] = [0, 0, 0, 0, 0, 0, 42, 60, 4, 35, 17, 22];
        let expected: [u8; 24] = [
            0, 0, 0, 0, 0, 0, 42, 60, 4, 35, 17, 22, 3, 34, 37, 32, 29, 60, 54, 62, 1, 22, 43, 45,
        ];
        assert_eq!(rs24_12_encode(&data), expected);
    }

    #[test]
    fn rs24_12_round_trip_and_correction() {
        let data: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let cw = rs24_12_encode(&data);
        assert_eq!(rs_syndromes(&cw, 12), [0u8; 12]);
        assert_eq!(rs24_12_decode(&cw), Some(cw));

        let mut corrupt = cw;
        corrupt[0] ^= 0x15;
        corrupt[7] ^= 0x2A;
        corrupt[20] ^= 0x3F;
        let fixed = rs24_12_decode(&corrupt).expect("three symbol errors");
        assert_eq!(fixed, cw);

        let mut too_many = cw;
        for i in 0..6 {
            too_many[i * 3] ^= 0x01 + i as u8;
        }
        assert_eq!(rs24_12_decode(&too_many), None, "six corrections rejected");
    }

    #[test]
    fn rs63_35_erasure_decoding_round_trip() {
        // 35 data symbols, 28 parity.  Shorten to 26 sent data (9 zero pad)
        // and send 19 parity, erasing the 9 punctured parity symbols.
        let mut data = vec![0u8; 35];
        for (i, slot) in data.iter_mut().enumerate().skip(9) {
            *slot = ((i * 7 + 3) % 63 + 1) as u8;
        }
        let full = rs_encode_shortened(&data, 28);
        assert_eq!(full.len(), 63);
        assert!(full[..9].iter().all(|&s| s == 0));
        assert!(rs_syndromes(&full, 28).iter().all(|&s| s == 0));

        let mut received = vec![0u8; 63];
        received[9..54].copy_from_slice(&full[9..54]);
        let erasures: Vec<usize> = (54..63).collect();
        let decoded = rs_decode_erasures(&received, 28, &erasures, 9).expect("clean decode");
        assert_eq!(decoded, full);
    }

    #[test]
    fn rs63_35_corrects_errors_with_erasures() {
        let mut data = vec![0u8; 35];
        for (i, slot) in data.iter_mut().enumerate().skip(9) {
            *slot = ((i * 11 + 5) % 63 + 1) as u8;
        }
        let full = rs_encode_shortened(&data, 28);
        let mut received = vec![0u8; 63];
        received[9..54].copy_from_slice(&full[9..54]);
        let erasures: Vec<usize> = (54..63).collect();

        // Nine symbol errors plus the nine punctured erasures: 2*9+9 <= 28.
        let error_positions = [10usize, 13, 19, 24, 31, 38, 43, 49, 53];
        let mut corrupt = received.clone();
        for (k, &index) in error_positions.iter().enumerate() {
            corrupt[index] ^= (0x11 + k as u8) & 0x3F;
        }
        let decoded =
            rs_decode_erasures(&corrupt, 28, &erasures, 9).expect("nine errors corrected");
        assert_eq!(decoded, full);

        // A tenth error exceeds the radius for these erasures.
        let mut too_many = corrupt.clone();
        too_many[15] ^= 0x2A;
        assert_eq!(rs_decode_erasures(&too_many, 28, &erasures, 9), None);
    }

    #[test]
    fn rs63_35_soft_erasures_are_recovered() {
        let mut data = vec![0u8; 35];
        for (i, slot) in data.iter_mut().enumerate().skip(9) {
            *slot = ((i * 13 + 7) % 63 + 1) as u8;
        }
        let full = rs_encode_shortened(&data, 28);
        let mut received = vec![0u8; 63];
        received[9..54].copy_from_slice(&full[9..54]);
        received[20] = 0; // a soft erasure in the payload
        let mut erasures: Vec<usize> = (54..63).collect();
        erasures.push(20);
        let decoded = rs_decode_erasures(&received, 28, &erasures, 0).expect("erasure decode");
        assert_eq!(decoded, full);
    }

    #[test]
    fn p25_lcw_group_voice_metadata() {
        let lcw = group_voice_lcw(0x123456, 0x0ABC, false);
        let symbols = encode_ldu1(0x293, &lcw);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.nac == Some(0x293))
            .expect("LDU1 not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x123456));
        assert_eq!(frame.metadata.destination_id, Some(0x0ABC));
        assert_eq!(frame.metadata.talkgroup, Some(0x0ABC));
        assert_ne!(frame.metadata.encrypted, Some(true));
    }

    #[test]
    fn p25_lcw_survives_bit_errors() {
        let lcw = group_voice_lcw(0x654321, 0x1234, false);
        let mut bits = {
            let symbols = encode_ldu1(0x001, &lcw);
            let mut bits = Vec::with_capacity(symbols.len() * 2);
            for s in symbols {
                let d = match s {
                    x if x > 2.0 => 1u8,
                    x if x > 0.0 => 0,
                    x if x > -2.0 => 2,
                    _ => 3,
                };
                bits.push(d >> 1 != 0);
                bits.push(d & 1 != 0);
            }
            bits
        };
        // One flipped bit in each of four Hamming codewords.
        for codeword in [0usize, 5, 13, 23] {
            let pos = IMBE_LDU_LS_DATA_BITS[codeword * 10 + 3] as usize;
            bits[pos] = !bits[pos];
        }
        let symbols = bits_to_symbols(&bits);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.nac == Some(0x001))
            .expect("LDU1 not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x654321));
        assert_eq!(frame.metadata.talkgroup, Some(0x1234));
    }

    #[test]
    fn voice_codewords_follow_the_ldu_positions() {
        let mut payload = vec![0u8; (1728 - SYNC_LEN) / 8];
        let mut expected = [[false; 144]; 9];
        for (frame, codeword) in expected.iter_mut().enumerate() {
            for (index, slot) in codeword.iter_mut().enumerate() {
                *slot = (frame * 7 + index) % 3 == 0;
                if *slot {
                    let position = usize::from(IMBE_VOICE_BITS[frame][index]) - SYNC_LEN;
                    payload[position / 8] |= 0x80 >> (position % 8);
                }
            }
        }
        assert_eq!(voice_codewords(&payload), Some(expected));
    }

    #[test]
    fn terminator_with_lc_carries_the_link_control_word() {
        // Golay(24,12) codewords match OP25's p25craft.py reference.
        for (data, expected) in [(0x1u32, 0x18ebu32), (0x2A, 0x2a235), (0xABC, 0xabc23c)] {
            assert_eq!(crate::dv::fec::golay24_encode(data), expected);
        }
        let lcw = group_voice_lcw(0x0FEDCB, 0x0BEE, false);
        let symbols = encode_terminator_lcw(0x456, &lcw);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.nac == Some(0x456))
            .expect("terminator with LC not decoded");
        assert!(frame.frame_type.contains("terminator with LC"));
        assert_eq!(frame.metadata.source_id, Some(0x0FEDCB));
        assert_eq!(frame.metadata.talkgroup, Some(0x0BEE));
    }

    #[test]
    fn terminator_lcw_survives_golay_errors() {
        let lcw = group_voice_lcw(0x111222, 0x0333, false);
        let mut bits = {
            let symbols = encode_terminator_lcw(0x002, &lcw);
            let mut bits = Vec::with_capacity(symbols.len() * 2);
            for s in symbols {
                let d = match s {
                    x if x > 2.0 => 1u8,
                    x if x > 0.0 => 0,
                    x if x > -2.0 => 2,
                    _ => 3,
                };
                bits.push(d >> 1 != 0);
                bits.push(d & 1 != 0);
            }
            bits
        };
        // Golay(24,12) corrects up to three bit errors per word.
        for codeword in [1usize, 7, 11] {
            for bit in [2, 9] {
                let pos = HDU_CODEWORD_BITS[codeword * 24 + bit] as usize;
                bits[pos] = !bits[pos];
            }
        }
        let symbols = bits_to_symbols(&bits);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.nac == Some(0x002))
            .expect("terminator with LC not decoded");
        assert_eq!(frame.metadata.source_id, Some(0x111222));
        assert_eq!(frame.metadata.talkgroup, Some(0x0333));
    }

    #[test]
    fn protected_lcw_marks_the_call_encrypted() {
        let lcw = group_voice_lcw(0x654321, 0x1234, true);
        let symbols = encode_ldu1(0x777, &lcw);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.nac == Some(0x777))
            .expect("LDU1 not decoded");
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.source_id, None);
        assert_eq!(frame.metadata.talkgroup, None);
    }

    #[test]
    fn rs36_20_corrects_header_symbol_errors() {
        let data: [u8; 20] = std::array::from_fn(|i| ((i * 7 + 3) & 0x3F) as u8);
        let codeword = rs36_20_encode(&data);
        assert_eq!(rs36_20_decode(&codeword), Some(codeword));

        let mut corrupt = codeword;
        for (index, delta) in [
            (0usize, 0x01u8),
            (3, 0x15),
            (8, 0x2A),
            (12, 0x3F),
            (20, 0x07),
            (30, 0x11),
            (35, 0x22),
        ] {
            corrupt[index] ^= delta;
        }
        let fixed = rs36_20_decode(&corrupt).expect("seven symbol errors");
        assert_eq!(fixed[..20], data);
    }

    #[test]
    fn rs24_16_corrects_encryption_sync_errors() {
        let data: [u8; 16] = std::array::from_fn(|i| ((i * 5 + 1) & 0x3F) as u8);
        let codeword = rs24_16_encode(&data);
        assert_eq!(rs24_16_decode(&codeword), Some(codeword));

        let mut corrupt = codeword;
        for (index, delta) in [(2usize, 0x15u8), (9, 0x2A), (20, 0x3F)] {
            corrupt[index] ^= delta;
        }
        let fixed = rs24_16_decode(&corrupt).expect("three symbol errors");
        assert_eq!(fixed[..16], data);
    }

    #[test]
    fn ldu2_decodes_encryption_sync() {
        let mi = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00, 0x11, 0x22];
        let symbols = encode_ldu2(0x0AB, &mi, 0x84, 0x4321);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("LDU2"))
            .expect("LDU2 not decoded");
        assert_eq!(frame.metadata.nac, Some(0x0AB));
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.algorithm_id, Some(0x84));
        assert_eq!(frame.metadata.key_id, Some(0x4321));
        assert_eq!(
            frame.metadata.message_indicator.as_deref(),
            Some("AABBCCDDEEFF001122")
        );
    }

    #[test]
    fn ldu2_clear_algorithm_is_not_encrypted() {
        let mi = [0u8; 9];
        let symbols = encode_ldu2(0x00A, &mi, 0x80, 0x0000);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("LDU2"))
            .expect("LDU2 not decoded");
        assert_eq!(frame.metadata.encrypted, Some(false));
    }

    #[test]
    fn pdu_trellis_block_roundtrips() {
        let block: [u8; 12] = std::array::from_fn(|i| ((i * 37 + 11) & 0xFF) as u8);
        let coded = trellis_encode_block(&block);
        let mut source = [false; 196];
        for (j, &bit) in coded.iter().enumerate() {
            source[usize::from(P25_BLOCK_DEINTERLEAVE[j])] = bit;
        }
        assert_eq!(p25_block_deinterleave(&source), Some(block));

        // Viterbi decoding corrects a single flipped bit in a trellis group.
        let mut damaged = source;
        damaged[2] = !damaged[2];
        assert_eq!(p25_block_deinterleave(&damaged), Some(block));
    }

    #[test]
    fn pdu_unit_grant_reads_24bit_target_and_checks_bounds() {
        let mut payload = vec![0u8; 24]; // two blocks, 20 data bytes + CRC-32
        payload[7..10].copy_from_slice(&[0x12, 0x34, 0x56]);
        payload[10..12].copy_from_slice(&0x0A01u16.to_be_bytes());
        payload[12..14].copy_from_slice(&0x0A02u16.to_be_bytes());
        let pdu = Pdu {
            fmt: 0x17,
            outbound: true,
            mfid: 0,
            sap: 0x3D,
            blks: 2,
            op: 0x04,
            service: 0,
            address: 0xABCDEF,
            header: [0u8; 12],
            payload,
        };
        let g = pdu.grant().expect("unit grant");
        assert!(g.unit);
        assert_eq!(g.target, 0x123456);
        assert_eq!(g.channel, 0x0A01);
        assert_eq!(g.channel_r, Some(0x0A02));

        // A one-block payload (8 data bytes) is too short for a unit grant and
        // must not read into the trailing CRC-32.
        let mut short = pdu;
        short.payload.truncate(12);
        assert!(short.grant().is_none());
    }

    #[test]
    fn pdu_header_and_payload_decode() {
        let payload = [0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        let symbols = encode_pdu(0x2A5, 0x17, 0x3D, 0x05, &payload);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("PDU DUID=0xC"))
            .expect("PDU not decoded");
        assert_eq!(frame.metadata.nac, Some(0x2A5));
        assert!(frame.frame_type.contains("fmt=0x17"));
        assert!(frame.frame_type.contains("sap=0x3D"));
        assert!(frame.frame_type.contains("blks=1"));
        assert!(frame.frame_type.contains("op=0x05"));
    }

    #[test]
    fn pdu_group_voice_grant_reports_channel_and_talkgroup() {
        let symbols = encode_pdu_group_grant(0x2A5, 0x123456, 0x5678, 0x0A01, 0x0A02, 0x00);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("group voice grant not decoded");
        assert!(frame.frame_type.contains("op=0x00"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("ch=0x0A01"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("ch_r=0x0A02"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(0x5678));
        assert_eq!(frame.metadata.destination_id, Some(0x5678));
        assert_eq!(frame.metadata.source_id, Some(0x123456));
        assert_eq!(frame.metadata.channel, Some(0x0A01));
    }

    #[test]
    fn pdu_status_broadcasts_report_network_and_site() {
        let symbols = encode_pdu_net_status(0x2A5, 0xABCDE, 0x123, 0x45, 0x0A01, 0x0A02);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("NET_STS_BCAST"))
            .expect("network status broadcast not decoded");
        assert_eq!(frame.metadata.wacn, Some(0xABCDE));
        assert_eq!(frame.metadata.system_id, Some(0x123));
        assert_eq!(frame.metadata.lra, Some(0x45));
        assert_eq!(frame.metadata.channel, Some(0x0A01));

        let symbols = encode_pdu_rfss_status(0x2A5, 0x123, 0x45, 7, 3, 0x0A01, 0x0A02);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("RFSS_STS_BCAST"))
            .expect("RFSS status broadcast not decoded");
        assert_eq!(frame.metadata.system_id, Some(0x123));
        assert_eq!(frame.metadata.rfss_id, Some(7));
        assert_eq!(frame.metadata.site_id, Some(3));
        assert_eq!(frame.metadata.channel, Some(0x0A01));
    }

    #[test]
    fn tsdu_tsbks_report_grant_frequency_and_network() {
        let symbols = encode_tsdu_control(0x2A5);
        let out = decode(&symbols, 4800.0);

        let iden = out
            .iter()
            .find(|f| f.frame_type.contains("IDEN_UP"))
            .expect("IDEN_UP TSBK not decoded");
        assert!(
            iden.frame_type.contains("base=851000000"),
            "{}",
            iden.frame_type
        );
        assert!(iden.frame_type.contains("spacing=12500"));

        let grant = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("group grant TSBK not decoded");
        assert_eq!(grant.metadata.channel, Some(0x1005));
        assert_eq!(grant.metadata.talkgroup, Some(0x1234));
        assert_eq!(grant.metadata.source_id, Some(0x00AB_CDEF));
        assert_eq!(grant.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(grant.metadata.uplink_hz, Some(852_062_500));

        let net = out
            .iter()
            .find(|f| f.frame_type.contains("NET_STS_BCAST"))
            .expect("network status TSBK not decoded");
        assert_eq!(net.metadata.lra, Some(0x12));
        assert_eq!(net.metadata.wacn, Some(0xABCDE));
        assert_eq!(net.metadata.system_id, Some(0x123));
        assert_eq!(net.metadata.channel, Some(0x1005));
    }

    #[test]
    fn tsdu_tdma_iden_resolves_carrier_and_uplink() {
        let symbols = encode_tsdu_tdma_control(0x2A5);
        let out = decode(&symbols, 4800.0);
        let iden = out
            .iter()
            .find(|f| f.frame_type.contains("IDEN_UP_TDMA"))
            .expect("TDMA IDEN_UP not decoded");
        assert!(iden.frame_type.contains("slots=2"), "{}", iden.frame_type);
        let grant = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("group grant not decoded");
        assert_eq!(grant.metadata.channel, Some(0x1006));
        assert_eq!(grant.metadata.frequency_hz, Some(851_037_500));
        assert_eq!(grant.metadata.uplink_hz, Some(852_287_500));
    }

    #[test]
    fn tsdu_group_grant_update_reports_both_channels() {
        let mut iden = [0u8; 12];
        iden[0] = 0x3D;
        set_tsbk_bits(&mut iden, 16, 4, 1);
        set_tsbk_bits(&mut iden, 29, 1, 1);
        set_tsbk_bits(&mut iden, 30, 8, 4); // +1 MHz
        set_tsbk_bits(&mut iden, 38, 10, 100); // 12.5 kHz
        set_tsbk_bits(&mut iden, 48, 32, 170_200_000); // 851 MHz
        let iden = finish_tsbk(iden, false);

        let mut update = [0u8; 12];
        update[0] = 0x02;
        set_tsbk_bits(&mut update, 16, 4, 1);
        set_tsbk_bits(&mut update, 20, 12, 5);
        set_tsbk_bits(&mut update, 32, 16, 0x1111);
        set_tsbk_bits(&mut update, 48, 4, 1);
        set_tsbk_bits(&mut update, 52, 12, 6);
        set_tsbk_bits(&mut update, 64, 16, 0x2222);
        let update = finish_tsbk(update, true);

        let out = decode(&encode_tsdu(0x2A5, &[iden, update]), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT_UPDT"))
            .expect("group grant update not decoded");
        assert!(
            frame.frame_type.contains("ch=0x1005"),
            "{}",
            frame.frame_type
        );
        assert!(frame.frame_type.contains("tg=4369"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("ch_b=0x1006"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("tg_b=8738"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.channel, Some(0x1005));
        assert_eq!(frame.metadata.frequency_hz, Some(851_062_500));
    }

    #[test]
    fn tsdu_affiliation_registration_and_status_decode() {
        let target = 0x00AB_CDEFu32;
        let mut aff = [0u8; 12];
        aff[0] = 0x28;
        set_tsbk_bits(&mut aff, 22, 2, 0); // ACCEPTED
        set_tsbk_bits(&mut aff, 24, 16, 0x2222);
        set_tsbk_bits(&mut aff, 40, 16, 0x1234);
        set_tsbk_bits(&mut aff, 56, 24, target);
        let aff = finish_tsbk(aff, false);

        let mut reg = [0u8; 12];
        reg[0] = 0x2C;
        set_tsbk_bits(&mut reg, 18, 2, 0); // ACCEPTED
        set_tsbk_bits(&mut reg, 20, 12, 0x123);
        set_tsbk_bits(&mut reg, 32, 24, target);
        let reg = finish_tsbk(reg, false);

        let src = 0x0044_5566u32;
        let status_target = 0x0011_2233u32;
        let mut status = [0u8; 12];
        status[0] = 0x18;
        set_tsbk_bits(&mut status, 16, 8, 0x01);
        set_tsbk_bits(&mut status, 24, 8, 0x02);
        set_tsbk_bits(&mut status, 32, 24, status_target);
        set_tsbk_bits(&mut status, 56, 24, src);
        let status = finish_tsbk(status, true);

        let out = decode(&encode_tsdu(0x2A5, &[aff, reg, status]), 4800.0);
        let aff = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_AFFIL_RESP"))
            .expect("affiliation response not decoded");
        assert!(aff.frame_type.contains("ACCEPTED"), "{}", aff.frame_type);
        assert!(aff.frame_type.contains("tg=4660"), "{}", aff.frame_type);
        assert_eq!(aff.metadata.talkgroup, Some(0x1234));
        assert_eq!(aff.metadata.source_id, Some(target));

        let reg = out
            .iter()
            .find(|f| f.frame_type.contains("UNIT_REG_RESP"))
            .expect("registration response not decoded");
        assert!(reg.frame_type.contains("sysid=0x123"), "{}", reg.frame_type);
        assert_eq!(reg.metadata.system_id, Some(0x123));
        assert_eq!(reg.metadata.source_id, Some(target));

        let status = out
            .iter()
            .find(|f| f.frame_type.contains("STATUS_UPDATE"))
            .expect("status update not decoded");
        assert!(
            status
                .frame_type
                .contains(&format!("target={status_target}")),
            "{}",
            status.frame_type
        );
        assert!(
            status.frame_type.contains("src=4478310"),
            "{}",
            status.frame_type
        );
        assert_eq!(status.metadata.source_id, Some(src));
        assert_eq!(status.metadata.destination_id, Some(status_target));
    }

    fn iden_block() -> [u8; 12] {
        let mut iden = [0u8; 12];
        iden[0] = 0x3D;
        set_tsbk_bits(&mut iden, 16, 4, 1);
        set_tsbk_bits(&mut iden, 38, 10, 100); // 12.5 kHz
        set_tsbk_bits(&mut iden, 48, 32, 170_200_000); // 851 MHz
        finish_tsbk(iden, false)
    }

    #[test]
    fn tsbk_telephone_and_sndcp_grants_decode() {
        let mut tel = [0u8; 12];
        tel[0] = 0x08;
        set_tsbk_bits(&mut tel, 24, 4, 1);
        set_tsbk_bits(&mut tel, 28, 12, 5);
        set_tsbk_bits(&mut tel, 40, 16, 0x1234);
        set_tsbk_bits(&mut tel, 56, 24, 0x00AB_CDEF);
        let tel = finish_tsbk(tel, false);

        let mut answer = [0u8; 12];
        answer[0] = 0x0A;
        for (index, digit) in [5u32, 5, 5, 1, 2, 3, 4, 10, 11, 0].iter().enumerate() {
            set_tsbk_bits(&mut answer, 16 + index * 4, 4, *digit);
        }
        set_tsbk_bits(&mut answer, 56, 24, 0x0011_2233);
        let answer = finish_tsbk(answer, false);

        let mut sndcp = [0u8; 12];
        sndcp[0] = 0x14;
        set_tsbk_bits(&mut sndcp, 24, 4, 1);
        set_tsbk_bits(&mut sndcp, 28, 12, 5);
        set_tsbk_bits(&mut sndcp, 40, 4, 1);
        set_tsbk_bits(&mut sndcp, 44, 12, 7);
        set_tsbk_bits(&mut sndcp, 56, 24, 0x0044_5566);
        let sndcp = finish_tsbk(sndcp, true);

        let mut symbols = encode_tsdu(0x2A5, &[iden_block()]);
        symbols.extend(encode_tsdu(0x2A5, &[tel, answer, sndcp]));
        let out = decode(&symbols, 4800.0);

        let tel = out
            .iter()
            .find(|f| f.frame_type.contains("TEL_INT_CH_GRANT"))
            .expect("telephone grant not decoded");
        assert!(tel.frame_type.contains("ch=0x1005"));
        assert!(tel.frame_type.contains("timer=4660"));
        assert_eq!(tel.metadata.channel, Some(0x1005));
        assert_eq!(tel.metadata.source_id, Some(0x00AB_CDEF));
        assert_eq!(tel.metadata.frequency_hz, Some(851_062_500));

        let answer = out
            .iter()
            .find(|f| f.frame_type.contains("TEL_INT_ANS_REQ"))
            .expect("telephone answer request not decoded");
        assert!(
            answer.frame_type.contains("number=5551234*#0"),
            "{}",
            answer.frame_type
        );
        assert_eq!(answer.metadata.destination_id, Some(0x0011_2233));

        let sndcp = out
            .iter()
            .find(|f| f.frame_type.contains("SNDCP_DATA_CH_GRANT"))
            .expect("SNDCP grant not decoded");
        assert!(sndcp.frame_type.contains("uplink_ch=0x1007"));
        assert_eq!(sndcp.metadata.channel, Some(0x1005));
        assert_eq!(sndcp.metadata.destination_id, Some(0x0044_5566));
        assert_eq!(sndcp.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(sndcp.metadata.uplink_hz, Some(851_087_500));
    }

    #[test]
    fn tsbk_query_update_and_deregistration_decode() {
        let mut query = [0u8; 12];
        query[0] = 0x2A;
        set_tsbk_bits(&mut query, 32, 24, 0x0011_2233);
        set_tsbk_bits(&mut query, 56, 24, 0x0044_5566);
        let query = finish_tsbk(query, false);

        let mut status = [0u8; 12];
        status[0] = 0x1A;
        set_tsbk_bits(&mut status, 32, 24, 0x0001_0203);
        set_tsbk_bits(&mut status, 56, 24, 0x0004_0506);
        let status = finish_tsbk(status, false);

        let mut dereg = [0u8; 12];
        dereg[0] = 0x2F;
        set_tsbk_bits(&mut dereg, 24, 20, 0xABCDE);
        set_tsbk_bits(&mut dereg, 44, 12, 0x123);
        set_tsbk_bits(&mut dereg, 56, 24, 0x0007_0809);
        let dereg = finish_tsbk(dereg, true);

        let mut update = [0u8; 12];
        update[0] = 0x1C;
        set_tsbk_bits(&mut update, 16, 16, 0xBEEF);
        set_tsbk_bits(&mut update, 32, 24, 0x000A_0B0C);
        set_tsbk_bits(&mut update, 56, 24, 0x000D_0E0F);
        let update = finish_tsbk(update, true);

        let mut symbols = encode_tsdu(0x2A5, &[query, status, dereg]);
        symbols.extend(encode_tsdu(0x2A5, &[update]));
        let out = decode(&symbols, 4800.0);

        let query = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_AFFIL_QUERY"))
            .expect("affiliation query not decoded");
        assert_eq!(query.metadata.source_id, Some(0x0044_5566));
        assert_eq!(query.metadata.destination_id, Some(0x0011_2233));

        let status = out
            .iter()
            .find(|f| f.frame_type.contains("STATUS_QUERY"))
            .expect("status query not decoded");
        assert_eq!(status.metadata.source_id, Some(0x0004_0506));
        assert_eq!(status.metadata.destination_id, Some(0x0001_0203));

        let dereg = out
            .iter()
            .find(|f| f.frame_type.contains("UNIT_DE_REG_ACK"))
            .expect("de-registration ack not decoded");
        assert_eq!(dereg.metadata.wacn, Some(0xABCDE));
        assert_eq!(dereg.metadata.system_id, Some(0x123));
        assert_eq!(dereg.metadata.destination_id, Some(0x0007_0809));

        let update = out
            .iter()
            .find(|f| f.frame_type.contains("MESSAGE_UPDATE"))
            .expect("message update not decoded");
        assert!(update.frame_type.contains("msg=0xBEEF"));
        assert_eq!(update.metadata.source_id, Some(0x000D_0E0F));
        assert_eq!(update.metadata.destination_id, Some(0x000A_0B0C));
    }

    #[test]
    fn tsbk_adjacent_status_and_unit_commands_decode() {
        let mut adj = [0u8; 12];
        adj[0] = 0x3C;
        set_tsbk_bits(&mut adj, 16, 8, 0x12);
        set_tsbk_bits(&mut adj, 24, 1, 1); // conventional
        set_tsbk_bits(&mut adj, 26, 1, 1); // valid information
        set_tsbk_bits(&mut adj, 27, 1, 1); // active network connection
        set_tsbk_bits(&mut adj, 28, 12, 0x123);
        set_tsbk_bits(&mut adj, 40, 8, 7);
        set_tsbk_bits(&mut adj, 48, 8, 3);
        set_tsbk_bits(&mut adj, 56, 4, 1);
        set_tsbk_bits(&mut adj, 60, 12, 5);
        let adj = finish_tsbk(adj, false);

        let mut answer = [0u8; 12];
        answer[0] = 0x05;
        set_tsbk_bits(&mut answer, 16, 8, 0x20);
        set_tsbk_bits(&mut answer, 32, 24, 0x0011_2233);
        set_tsbk_bits(&mut answer, 56, 24, 0x0044_5566);
        let answer = finish_tsbk(answer, false);

        let mut command = [0u8; 12];
        command[0] = 0x2D;
        set_tsbk_bits(&mut command, 32, 24, 0x0007_0809);
        set_tsbk_bits(&mut command, 56, 24, 0x000A_0B0C);
        let command = finish_tsbk(command, true);

        let out = decode(&encode_tsdu(0x2A5, &[adj, answer, command]), 4800.0);

        let adj = out
            .iter()
            .find(|f| f.frame_type.contains("ADJ_STS_BCAST"))
            .expect("adjacent status not decoded");
        assert!(adj.frame_type.contains("conv=1"), "{}", adj.frame_type);
        assert!(adj.frame_type.contains("fail=0"), "{}", adj.frame_type);
        assert!(adj.frame_type.contains("valid=1"), "{}", adj.frame_type);
        assert_eq!(adj.metadata.lra, Some(0x12));
        assert_eq!(adj.metadata.system_id, Some(0x123));
        assert_eq!(adj.metadata.rfss_id, Some(7));
        assert_eq!(adj.metadata.site_id, Some(3));
        assert_eq!(adj.metadata.channel, Some(0x1005));

        let answer = out
            .iter()
            .find(|f| f.frame_type.contains("UU_ANS_REQ"))
            .expect("unit answer request not decoded");
        assert_eq!(answer.metadata.source_id, Some(0x0044_5566));
        assert_eq!(answer.metadata.destination_id, Some(0x0011_2233));

        let command = out
            .iter()
            .find(|f| f.frame_type.contains("UNIT_REG_CMD"))
            .expect("unit registration command not decoded");
        assert_eq!(command.metadata.source_id, Some(0x000A_0B0C));
        assert_eq!(command.metadata.destination_id, Some(0x0007_0809));
    }

    #[test]
    fn tsbk_sndcp_announcement_resolves_channels() {
        let mut announce = [0u8; 12];
        announce[0] = 0x16;
        set_tsbk_bits(&mut announce, 24, 1, 1); // autonomous access
        set_tsbk_bits(&mut announce, 32, 4, 1);
        set_tsbk_bits(&mut announce, 36, 12, 5);
        set_tsbk_bits(&mut announce, 48, 4, 1);
        set_tsbk_bits(&mut announce, 52, 12, 7);
        set_tsbk_bits(&mut announce, 64, 16, 0xBEEF);
        let announce = finish_tsbk(announce, true);

        let mut symbols = encode_tsdu(0x2A5, &[iden_block()]);
        symbols.extend(encode_tsdu(0x2A5, &[announce]));
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("SNDCP_DATA_CH_ANNCE_EXP"))
            .expect("SNDCP announcement not decoded");
        assert!(frame.frame_type.contains("ch=0x1005"));
        assert!(frame.frame_type.contains("uplink_ch=0x1007"));
        assert!(frame.frame_type.contains("dac=0xBEEF"));
        assert!(frame.frame_type.contains("auto=1"), "{}", frame.frame_type);
        assert_eq!(frame.metadata.channel, Some(0x1005));
        assert_eq!(frame.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(frame.metadata.uplink_hz, Some(851_087_500));
    }

    #[test]
    fn protected_group_affiliation_request_layout() {
        // TIA-102.AABC / dsd-neo layout: SYSID in block[3] low nibble +
        // block[4], group at [5..7], source at [7..10].
        let mut block = [0u8; 12];
        block[0] = 0x40 | 0x28;
        block[1] = 0x00;
        block[3] = 0x0F;
        block[4] = 0x12;
        block[5..7].copy_from_slice(&0x1234u16.to_be_bytes());
        block[7..10].copy_from_slice(&[0x00, 0x00, 0x2A]);
        let mut idens = [None; 16];
        let mut out = Vec::new();
        dispatch_tsbk(&block, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("protected affiliation request");
        assert!(
            frame.frame_type.contains("SYSID=0xF12"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("Group=4660"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_id, Some(42));
    }

    #[test]
    fn mbt_affiliation_and_registration_responses_decode() {
        // AMBTC group affiliation response: TA in the header, WACN/SYSID
        // split across header bytes 8-9 and payload byte 0.
        let mut header = [0u8; 12];
        header[3] = 0xAB;
        header[4] = 0xCD;
        header[5] = 0xEF;
        header[8] = 0xAB;
        header[9] = 0xCD;
        let mut payload = [0u8; 8];
        payload[0] = 0xE1; // WACN low nibble E, SYSID high nibble 1
        payload[1] = 0x23;
        payload[2..4].copy_from_slice(&0x1234u16.to_be_bytes()); // group
        payload[4..6].copy_from_slice(&0x5678u16.to_be_bytes()); // announcement
        payload[6..8].copy_from_slice(&0x9ABCu16.to_be_bytes()); // GA
        let symbols = encode_pdu_ambtc(0x2A5, 0x28, header, &payload);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_AFFIL_RESP"))
            .expect("MBT affiliation response not decoded");
        assert!(
            frame.frame_type.contains("wacn=0xABCDE"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("sysid=0x123"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.wacn, Some(0xABCDE));
        assert_eq!(frame.metadata.system_id, Some(0x123));
        assert_eq!(frame.metadata.talkgroup, Some(0x1234));
        assert_eq!(frame.metadata.source_id, Some(0x00AB_CDEF));

        let mut header = [0u8; 12];
        header[3] = 0x00;
        header[4] = 0x11;
        header[5] = 0x22;
        header[8] = 0xAB;
        header[9] = 0xCD;
        let mut payload = [0u8; 8];
        payload[0] = 0xE1;
        payload[1] = 0x23;
        payload[2..5].copy_from_slice(&[0x44, 0x55, 0x66]);
        payload[5] = 0x02; // registration value: denied
        let symbols = encode_pdu_ambtc(0x2A5, 0x2C, header, &payload);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("UNIT_REG_RESP"))
            .expect("MBT registration response not decoded");
        assert!(frame.frame_type.contains("DENIED"), "{}", frame.frame_type);
        assert_eq!(frame.metadata.wacn, Some(0xABCDE));
        assert_eq!(frame.metadata.system_id, Some(0x123));
        assert_eq!(frame.metadata.source_id, Some(0x44_5566));
    }

    #[test]
    fn mbt_extended_services_and_commands_decode() {
        // Telephone interconnect grant update via the full decode path.
        let mut header = [0u8; 12];
        header[3] = 0x01;
        header[4] = 0x02;
        header[5] = 0x03;
        header[8] = 0x05;
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&0x1005u16.to_be_bytes());
        payload[4..6].copy_from_slice(&120u16.to_be_bytes());
        let symbols = encode_pdu_ambtc(0x2A5, 0x09, header, &payload);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("TEL_INT_CH_GRANT_UPDT"))
            .expect("MBT telephone grant update");
        assert!(
            frame
                .frame_type
                .contains("ch=0x1005 timer=120 target=66051"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.channel, Some(0x1005));
        assert_eq!(frame.metadata.destination_id, Some(66051));

        // Group data channel grant via the full decode path.
        let mut header = [0u8; 12];
        header[3] = 0x00;
        header[4] = 0x11;
        header[5] = 0x22;
        header[8] = 0x04;
        let mut payload = [0u8; 8];
        payload[2..4].copy_from_slice(&0x1005u16.to_be_bytes());
        payload[4..6].copy_from_slice(&0x1006u16.to_be_bytes());
        payload[6..8].copy_from_slice(&0x1234u16.to_be_bytes());
        let symbols = encode_pdu_ambtc(0x2A5, 0x11, header, &payload);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_DATA_CH_GRANT"))
            .expect("MBT group data grant");
        assert!(
            frame
                .frame_type
                .contains("ch=0x1005 src=4386 tg=4660 ch_r=0x1006"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(4660));
        assert_eq!(frame.metadata.channel, Some(0x1005));

        // Direct PDU method checks for multi-block layouts.
        let mut header = [0u8; 12];
        header[3] = 0x10;
        header[4] = 0x20;
        header[5] = 0x30;
        header[8] = 0xAB;
        header[9] = 0xCD;
        let mut payload = vec![0u8; 24];
        payload[0] = 0xE1;
        payload[1] = 0x23;
        payload[2..5].copy_from_slice(&[0x01, 0x02, 0x03]);
        payload[7..10].copy_from_slice(&[0x04, 0x05, 0x06]);
        payload[10..12].copy_from_slice(&0x1005u16.to_be_bytes());
        payload[12..14].copy_from_slice(&0x1006u16.to_be_bytes());
        let pdu = Pdu {
            fmt: 0x17,
            outbound: true,
            mfid: 0,
            sap: 0x3D,
            blks: 2,
            op: 0x10,
            service: 4,
            address: 0x102030,
            header,
            payload: payload.clone(),
        };
        let grant = pdu.data_grant().expect("individual data grant");
        assert!(grant.individual);
        assert_eq!(grant.channel, 0x1005);
        assert_eq!(grant.channel_r, Some(0x1006));
        assert_eq!(grant.target, Some(0x0004_0506));
        assert_eq!(grant.source, 0x102030);

        // Extended status update command fields.
        let mut payload = vec![0u8; 24];
        payload[0] = 0xE1;
        payload[1] = 0x23;
        payload[2..5].copy_from_slice(&[0x00, 0x11, 0x22]);
        payload[5] = 0x7A;
        payload[6] = 0x55;
        payload[13] = 0x0A;
        payload[14] = 0xBC;
        payload[15] = 0xD1;
        payload[16] = 0x34;
        payload[17..20].copy_from_slice(&[0x00, 0x55, 0x66]);
        let mut pdu = pdu;
        pdu.op = 0x18;
        pdu.payload = payload.clone();
        let command = pdu.command_message().expect("status update");
        assert_eq!(command.source_wacn, 0xABCDE);
        assert_eq!(command.source_system, 0x123);
        assert_eq!(command.source_id, 0x001122);
        assert_eq!(command.target_wacn, 0xABCD);
        assert_eq!(command.target_system, 0x134);
        assert_eq!(command.target_id, 0x005566);
        assert_eq!(command.value, 0x7A55);

        // Unit-to-unit answer request layout.
        let mut payload = vec![0u8; 12];
        payload[5..8].copy_from_slice(&[0x00, 0x45, 0x67]);
        pdu.op = 0x05;
        pdu.payload = payload;
        let (service, target, source_id) = pdu.unit_answer_request().expect("UU answer");
        assert_eq!(service, 0xAB);
        assert_eq!(target, 0x102030);
        assert_eq!(source_id, 0x004567);

        // Group affiliation query layout.
        let mut payload = vec![0u8; 12];
        payload[0] = 0xE1;
        payload[1] = 0x23;
        payload[2..5].copy_from_slice(&[0x00, 0x45, 0x67]);
        pdu.op = 0x2A;
        pdu.payload = payload;
        let (wacn, sysid, source_id, target) = pdu.affiliation_query().expect("aff query");
        assert_eq!(wacn, 0xABCDE);
        assert_eq!(sysid, 0x123);
        assert_eq!(source_id, 0x004567);
        assert_eq!(target, 0x102030);

        // Roaming address request layout.
        let mut payload = vec![0u8; 8];
        payload[0] = 0x45;
        payload[1] = 0x67;
        payload[2] = 0x89;
        let mut header = pdu.header;
        header[8] = 0x83;
        header[9] = 0xA5;
        pdu.op = 0x36;
        pdu.header = header;
        pdu.payload = payload;
        let roaming = pdu.roaming().expect("roaming");
        assert!(!roaming.update);
        assert!(roaming.final_flag);
        assert_eq!(roaming.msn, 3);
        assert_eq!(roaming.target, 0x102030);
        assert_eq!(roaming.wacn, 0xA5456);
        assert_eq!(roaming.system_id, 0x789);

        // Protection parameter broadcast reads the algorithm ID from header byte 9.
        let mut header = pdu.header;
        header[9] = 0x84;
        pdu.op = 0x3E;
        pdu.header = header;
        assert_eq!(pdu.protection_parameter(), Some(0x84));
    }

    #[test]
    fn grant_service_options_set_emergency_and_encrypted_flags() {
        let mut idens: [Option<Iden>; 16] = Default::default();
        idens[1] = Some(Iden {
            base_hz: 851_000_000,
            spacing_hz: 12_500,
            offset_hz: 1_000_000,
            timeslots: 1,
        });
        let mut block = [0u8; 12];
        block[0] = 0x00;
        block[1] = 0x00;
        block[2] = 0xC0; // emergency + encrypted service options
        block[3] = 0x10;
        block[4] = 0x05;
        block[5] = 0x12;
        block[6] = 0x34;
        block[7] = 0x00;
        block[8] = 0x45;
        block[9] = 0x67;
        let mut out = Vec::new();
        dispatch_tsbk(&block, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("grant");
        assert!(
            frame.frame_type.contains("svc=0xC0"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.emergency, Some(true));
        assert_eq!(frame.metadata.encrypted, Some(true));

        let mut clear = block;
        clear[2] = 0x00;
        out.clear();
        dispatch_tsbk(&clear, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("clear grant");
        assert_eq!(frame.metadata.emergency, None);
        assert_eq!(frame.metadata.encrypted, None);

        let mut header = [0u8; 12];
        header[3] = 0x00;
        header[4] = 0x11;
        header[5] = 0x22;
        header[8] = 0x40; // encrypted service options
        let mut payload = [0u8; 8];
        payload[0] = 0x00;
        payload[2..4].copy_from_slice(&0x1005u16.to_be_bytes());
        payload[4..6].copy_from_slice(&0x1006u16.to_be_bytes());
        payload[6..8].copy_from_slice(&0x1234u16.to_be_bytes());
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x00, header, &payload, true);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("PDU grant");
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.emergency, None);
    }

    #[test]
    fn mbt_vendor_pdu_never_aliases_standard_grants() {
        let mut header = [0u8; 12];
        header[2] = 0xA4;
        let mut payload = [0u8; 8];
        payload[2..4].copy_from_slice(&0x1005u16.to_be_bytes());
        payload[4..6].copy_from_slice(&0x1006u16.to_be_bytes());
        payload[6..8].copy_from_slice(&0x1234u16.to_be_bytes());
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x00, header, &payload, true);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("Vendor MFID 0xA4 op=0x00"))
            .expect("vendor PDU reported");
        assert!(
            frame.frame_type.contains("data=0000100510061234"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, None);
        assert_eq!(frame.metadata.channel, None);
        assert_eq!(frame.metadata.frequency_hz, None);
    }

    #[test]
    fn mbt_mfid90_group_regroup_grant_decodes() {
        let mut symbols = encode_tsdu_control(0x2A5);
        let mut header = [0u8; 12];
        header[2] = 0x90;
        header[3] = 0x12;
        header[4] = 0x34;
        header[5] = 0x56;
        header[8] = 0x80; // emergency service option
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&0x1005u16.to_be_bytes());
        payload[2..4].copy_from_slice(&0x1006u16.to_be_bytes());
        payload[4..6].copy_from_slice(&401u16.to_be_bytes());
        let mut block = [0u8; 12];
        block[..8].copy_from_slice(&payload);
        block[8..12].copy_from_slice(&p25_crc32_bits(&payload, 64).to_be_bytes());
        // Build the outbound AMBTC PDU with opcode 0x02 in header byte 7.
        symbols.extend({
            let mut header = header;
            header[0] = 0x37;
            header[1] = 0x3D;
            header[6] = 1;
            header[7] = 0x02;
            let prefix: [u8; 10] = header[..10].try_into().unwrap();
            header[10..12].copy_from_slice(&p25_header_crc(&prefix));
            encode_pdu_blocks(0x2A5, &header, &block)
        });
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("MFID90 Group Regroup Channel Grant"))
            .expect("MFID90 regroup grant");
        assert!(
            frame
                .frame_type
                .contains("ch=0x1005 ch_r=0x1006 sg=401 src=1193046 svc=0x80"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(401));
        assert_eq!(frame.metadata.source_id, Some(0x12_3456));
        assert_eq!(frame.metadata.channel, Some(0x1005));
        assert_eq!(frame.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(frame.metadata.uplink_hz, Some(852_062_500));
        assert_eq!(frame.metadata.emergency, Some(true));
        assert_eq!(frame.metadata.encrypted, None);
    }

    #[test]
    fn mbt_foreign_tdma_iden_update_is_reported_not_applied() {
        let mut header = [0u8; 12];
        header[3] = 0x23; // iden 2, type 3 (2 timeslots)
        header[4] = 0x12;
        header[5] = 0x34;
        header[8] = 0x56;
        header[9] = 0x78;
        let mut payload = [0u8; 8];
        let base_freq: u32 = 170_200_000; // 851 MHz in 5 Hz units
        payload[0..4].copy_from_slice(&base_freq.to_be_bytes());
        payload[4] = 0x85; // sign 1, offset high bits
        payload[5] = 0x62; // offset low bits and spacing high bits
        payload[6] = 0x64;
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x33, header, &payload, true);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("IDEN_UP_TDMA_FOREIGN"))
            .expect("foreign TDMA IDEN update");
        assert!(
            frame.frame_type.contains(
                "iden=2 type=3 wacn=0x12345 sysid=0x678 base_hz=851000000 offset_units=344 spacing=612 (not applied)"
            ),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.wacn, None);
        assert_eq!(frame.metadata.frequency_hz, None);
    }

    #[test]
    fn mbt_inbound_metadata_messages_decode() {
        // Standard inbound unit-to-unit voice service request.
        let mut header = [0u8; 12];
        header[3] = 0x01;
        header[4] = 0x02;
        header[5] = 0x03;
        header[8] = 0x05;
        let mut payload = [0u8; 8];
        payload[2..5].copy_from_slice(&[0x00, 0x45, 0x67]);
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x04, header, &payload, false);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("ISP UU_V_SVC_REQ"))
            .expect("inbound UU service request");
        assert!(
            frame.frame_type.contains("svc=0x05 target=66051 src=17767"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_id, Some(17767));
        assert_eq!(frame.metadata.destination_id, Some(66051));
        assert_eq!(frame.metadata.channel, None);
        assert_eq!(frame.metadata.frequency_hz, None);

        // Inbound PSTN request carries source and service options.
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x09, header, &payload, false);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("ISP TEL_PSTN_REQ"))
            .expect("inbound PSTN request");
        assert!(
            frame.frame_type.contains("src=17767"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_id, Some(17767));

        // Inbound identifier/frequency-band request reports WACN/SYSID/source.
        let mut header = [0u8; 12];
        header[3] = 0xAB;
        header[4] = 0xCD;
        header[5] = 0xEF;
        header[6] = 0x12;
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x32, header, &payload, false);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("ISP IDEN_UP_REQ"))
            .expect("inbound IDEN update request");
        assert!(
            frame
                .frame_type
                .contains("wacn=0xABCDE sysid=0xF01 src=17767"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.wacn, Some(0xABCDE));
        assert_eq!(frame.metadata.system_id, Some(0xF01));

        // Inbound MFID90 regroup voice request and extended function response.
        let mut header = [0u8; 12];
        header[2] = 0x90;
        header[3] = 0x00;
        header[4] = 0x00;
        header[5] = 0x09;
        header[8] = 0x07;
        let mut payload = [0u8; 8];
        payload[4..6].copy_from_slice(&401u16.to_be_bytes());
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x00, header, &payload, false);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("MFID90 Group Regroup Voice Request"))
            .expect("inbound MFID90 regroup");
        assert!(
            frame.frame_type.contains("svc=0x07 sg=401 src=9"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(401));
        assert_eq!(frame.metadata.source_id, Some(9));

        let mut header = [0u8; 12];
        header[2] = 0x90;
        header[3] = 0x00;
        header[4] = 0x00;
        header[5] = 0x09;
        header[8] = 0x12;
        header[9] = 0x34;
        let mut payload = [0u8; 8];
        payload[0..3].copy_from_slice(&[0x01, 0x02, 0x03]);
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x01, header, &payload, false);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("MFID90 Extended Function Response"))
            .expect("inbound MFID90 extended function");
        assert!(
            frame.frame_type.contains("func=0x1234 arg=0x010203 src=9"),
            "{}",
            frame.frame_type
        );

        // Unknown inbound vendor opcode stays metadata-only.
        let mut header = [0u8; 12];
        header[2] = 0xAB;
        let symbols = encode_pdu_ambtc_dir(0x2A5, 0x22, header, &[0u8; 8], false);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("Inbound MBT metadata-only"))
            .expect("unknown inbound MBT");
        assert!(
            frame.frame_type.contains("MFID=0xAB op=0x22"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn pdu_grant_uses_the_learned_iden_table() {
        let mut symbols = encode_tsdu_control(0x2A5);
        symbols.extend(encode_pdu_group_grant(
            0x2A5, 0x123456, 0x5678, 0x1005, 0x1006, 0,
        ));
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("PDU") && f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("PDU grant not decoded");
        assert_eq!(frame.metadata.channel, Some(0x1005));
        assert_eq!(frame.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(frame.metadata.uplink_hz, Some(852_062_500));
    }

    #[test]
    fn pdu_with_a_bad_payload_crc_is_rejected() {
        let mut header = [0u8; 12];
        header[0] = 0x17;
        header[1] = 0x3D;
        header[6] = 1;
        let prefix: [u8; 10] = header[..10].try_into().unwrap();
        header[10..12].copy_from_slice(&p25_header_crc(&prefix));
        let mut block = [0u8; 12];
        block[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // Deliberately wrong CRC-32.
        block[8..12].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());

        let mut raw = vec![false; 962];
        fill_sync_nid(&mut raw, 0x001, 0xC);
        let mut stripped = strip_status_bits(&raw);
        place_pdu_block(&mut stripped, 112, &header);
        place_pdu_block(&mut stripped, 308, &block);
        merge_status_bits(&mut raw, &stripped);
        let out = decode(&bits_to_symbols(&raw), 4800.0);
        assert!(
            out.iter().all(|f| !f.frame_type.contains("fmt=0x")),
            "PDU with a bad payload CRC was labelled decoded"
        );
    }

    #[test]
    fn hdu_decodes_encryption_header() {
        let mi = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x12];
        let symbols = encode_hdu(0x293, &mi, 0x00, 0x84, 0x1234, 0xBEEF);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("header DUID=0x0"))
            .expect("HDU not decoded");
        assert_eq!(frame.metadata.nac, Some(0x293));
        assert_eq!(frame.metadata.talkgroup, Some(0xBEEF));
        assert_eq!(frame.metadata.destination_id, Some(0xBEEF));
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.algorithm_id, Some(0x84));
        assert_eq!(frame.metadata.key_id, Some(0x1234));
        assert_eq!(
            frame.metadata.message_indicator.as_deref(),
            Some("0123456789ABCDEF12")
        );
    }

    #[test]
    fn hdu_clear_algorithm_is_not_encrypted() {
        let mi = [0u8; 9];
        let symbols = encode_hdu(0x001, &mi, 0x00, 0x80, 0x0000, 0x0001);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("header DUID=0x0"))
            .expect("HDU not decoded");
        assert_eq!(frame.metadata.encrypted, Some(false));
    }
    #[test]
    fn iden_state_carries_across_decodes() {
        // IDEN_UP: band 1, base 851 MHz, 12.5 kHz spacing, +1 MHz offset.
        let mut iden = [0u8; 12];
        iden[0] = 0x3D;
        set_tsbk_bits(&mut iden, 16, 4, 1);
        set_tsbk_bits(&mut iden, 20, 9, 100);
        set_tsbk_bits(&mut iden, 29, 1, 1);
        set_tsbk_bits(&mut iden, 30, 8, 4);
        set_tsbk_bits(&mut iden, 38, 10, 100);
        set_tsbk_bits(&mut iden, 48, 32, 170_200_000);
        let iden = finish_tsbk(iden, true);

        // Group voice grant on band 1, channel 5.
        let mut grant = [0u8; 12];
        grant[0] = 0x00;
        set_tsbk_bits(&mut grant, 24, 4, 1);
        set_tsbk_bits(&mut grant, 28, 12, 5);
        set_tsbk_bits(&mut grant, 40, 16, 0x1234);
        set_tsbk_bits(&mut grant, 56, 24, 0x00AB_CDEF);
        let grant = finish_tsbk(grant, true);

        let iden_audio = encode_tsdu(0x2A5, &[iden]);
        let grant_audio = encode_tsdu(0x2A5, &[grant]);

        let mut state = P25State::default();
        let decoded = decode_with_state(&iden_audio, 4800.0, &mut state);
        assert!(
            decoded.iter().any(|f| f.frame_type.contains("IDEN_UP")),
            "IDEN_UP TSBK not decoded"
        );

        let fresh = decode(&grant_audio, 4800.0);
        let grant = fresh
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("grant not decoded");
        assert_eq!(
            grant.metadata.frequency_hz, None,
            "a fresh decode has no band table"
        );

        let carried = decode_with_state(&grant_audio, 4800.0, &mut state);
        let grant = carried
            .iter()
            .find(|f| f.frame_type.contains("GRP_V_CH_GRANT"))
            .expect("grant not decoded with carried state");
        assert_eq!(grant.metadata.frequency_hz, Some(851_062_500));
        assert_eq!(grant.metadata.uplink_hz, Some(852_062_500));
    }

    #[test]
    fn mfid90_and_harris_vendor_tsbks_decode() {
        let mut idens: [Option<Iden>; 16] = Default::default();
        idens[1] = Some(Iden {
            base_hz: 851_000_000,
            spacing_hz: 12_500,
            offset_hz: 1_000_000,
            timeslots: 1,
        });
        let mut out = Vec::new();

        // MFID90 group regroup grant.
        let mut grant = [0u8; 12];
        grant[0] = 0x02;
        grant[1] = 0x90;
        grant[2] = 0x03;
        grant[3] = 0x10;
        grant[4] = 0x05;
        grant[5] = 0x12;
        grant[6] = 0x34;
        grant[7] = 0x00;
        grant[8] = 0x45;
        grant[9] = 0x67;
        dispatch_tsbk(&grant, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("grant");
        assert!(
            frame.frame_type.contains(
                "MFID90 Group Regroup Channel Grant ch=0x1005 sg=4660 src=17767 svc=0x03 freq_hz=851062500 uplink_hz=852062500"
            ),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(4660));
        assert_eq!(frame.metadata.frequency_hz, Some(851_062_500));

        // MFID90 add command plus queued/deny and emergency.
        let mut add = [0u8; 12];
        add[0] = 0x00;
        add[1] = 0x90;
        add[2] = 0x12;
        add[3] = 0x34;
        add[4] = 0x00;
        add[5] = 0x64;
        add[6] = 0x00;
        add[7] = 0xC8;
        dispatch_tsbk(&add, 0, 4800.0, false, &mut idens, &mut out);
        assert!(
            out.last()
                .expect("add")
                .frame_type
                .contains("MFID90 Group Regroup Add Command sg=4660 ga=[100, 200]")
        );

        let mut deny = [0u8; 12];
        deny[0] = 0x07;
        deny[1] = 0x90;
        deny[2] = 0x83;
        deny[3] = 0x04;
        deny[4..7].copy_from_slice(&[0x01, 0x02, 0x03]);
        deny[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        dispatch_tsbk(&deny, 0, 4800.0, false, &mut idens, &mut out);
        assert!(
            out.last()
                .expect("deny")
                .frame_type
                .contains("MFID90 Deny Response svc=0x03 reason=0x04 target=17767 addl=0x010203")
        );

        let mut emergency = [0u8; 12];
        emergency[0] = 0x0A;
        emergency[1] = 0x90;
        emergency[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        dispatch_tsbk(&emergency, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("emergency");
        assert_eq!(frame.metadata.emergency, Some(true));
        assert!(frame.frame_type.contains("src=17767"));

        // Harris MFID A4 regroup command.
        let mut harris = [0u8; 12];
        harris[0] = 0x30;
        harris[1] = 0xA4;
        harris[2] = 0x65; // Patch, WGID, Active, ssn 5
        harris[3..5].copy_from_slice(&401u16.to_be_bytes());
        harris[5..7].copy_from_slice(&0x1234u16.to_be_bytes());
        harris[7] = 0x84;
        harris[8..10].copy_from_slice(&100u16.to_be_bytes());
        dispatch_tsbk(&harris, 0, 4800.0, false, &mut idens, &mut out);
        assert!(
            out.last().expect("harris").frame_type.contains(
                "MFID A4 Group Regroup Explicit Encryption Command sg=401 key=0x1234 Patch Active ssn=5 alg=0x84 wgid=100"
            )
        );

        // MFID90 base station ID: eight 6-bit CWID chars (value + 43) and channel.
        let mut bsi = [0u8; 12];
        bsi[0] = 0x0B;
        bsi[1] = 0x90;
        let values = [22u8, 23, 24, 25, 26, 27, 28, 29]; // 'A'..'H' after +43
        let mut bits = [false; 48];
        for (field, value) in values.iter().enumerate() {
            for bit in 0..6 {
                bits[field * 6 + bit] = (value >> (5 - bit)) & 1 != 0;
            }
        }
        for (index, on) in bits.iter().enumerate() {
            if *on {
                bsi[2 + index / 8] |= 1 << (7 - (index % 8));
            }
        }
        bsi[8] = 0x10;
        bsi[9] = 0x05;
        dispatch_tsbk(&bsi, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("bsi");
        assert!(
            frame.frame_type.contains(
                "TSBK MFID90 Control Channel Base Station ID ch=0x1005 cwid=ABCDEFGH freq_hz=851062500"
            ),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.frequency_hz, Some(851_062_500));

        // Zero CWID fields are omitted.
        let mut bsi_zero = bsi;
        bsi_zero[2..8].fill(0);
        for (field, value) in [(0usize, 22u8), (2, 24)] {
            for bit in 0..6 {
                if (value >> (5 - bit)) & 1 != 0 {
                    let index = field * 6 + bit;
                    bsi_zero[2 + index / 8] |= 1 << (7 - (index % 8));
                }
            }
        }
        dispatch_tsbk(&bsi_zero, 0, 4800.0, false, &mut idens, &mut out);
        assert!(out.last().expect("bsi zero").frame_type.contains("cwid=AC"));

        // A non-standard MFID must never fall through to standard TSBK opcodes.
        let mut vendor = [0u8; 12];
        vendor[0] = 0x3B;
        vendor[1] = 0xAB;
        vendor[2..10].fill(0x55);
        dispatch_tsbk(&vendor, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("vendor");
        assert!(
            frame
                .frame_type
                .contains("TSBK Vendor MFID 0xAB op=0x3B msg=5555555555555555"),
            "{}",
            frame.frame_type
        );
        assert!(frame.metadata.wacn.is_none());

        // Protected/inbound standard group voice service request (protect bit 0x40):
        // must be metadata-only and never a grant/frequency.
        let mut protected_group = [0u8; 12];
        protected_group[0] = 0x40; // protect, op 0x00
        protected_group[1] = 0x00;
        protected_group[2] = 0x05;
        protected_group[5..7].copy_from_slice(&1234u16.to_be_bytes());
        protected_group[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        dispatch_tsbk(&protected_group, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("protected group");
        assert!(
            frame.frame_type.contains(
                "TSBK ISP Protected Group Voice Service Request (inbound) FM=17767 Group=1234 SVC=0x05"
            ),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_id, Some(17767));
        assert_eq!(frame.metadata.talkgroup, Some(1234));
        assert_eq!(frame.metadata.channel, None);
        assert_eq!(frame.metadata.frequency_hz, None);

        // Protected MFID90 opcode 0x00 is a regroup voice request, not an add command.
        let mut protected_90 = [0u8; 12];
        protected_90[0] = 0x40;
        protected_90[1] = 0x90;
        protected_90[2] = 0x07;
        protected_90[5..7].copy_from_slice(&401u16.to_be_bytes());
        protected_90[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        dispatch_tsbk(&protected_90, 0, 4800.0, false, &mut idens, &mut out);
        assert!(
            out.last().expect("protected mfid90").frame_type.contains(
                "TSBK MFID90 ISP Protected Group Regroup Voice Request (inbound) FM=17767 SG=401 SVC=0x07"
            )
        );

        // Protected emergency alarm request sets emergency and group metadata.
        let mut protected_emergency = [0u8; 12];
        protected_emergency[0] = 0x40 | 0x27;
        protected_emergency[1] = 0x00;
        protected_emergency[5..7].copy_from_slice(&40210u16.to_be_bytes());
        protected_emergency[7..10].copy_from_slice(&[0x00, 0x00, 0x09]);
        dispatch_tsbk(&protected_emergency, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("protected emergency");
        assert_eq!(frame.metadata.emergency, Some(true));
        assert_eq!(frame.metadata.source_id, Some(9));
        assert_eq!(frame.metadata.talkgroup, Some(40210));
        assert!(
            frame
                .frame_type
                .contains("Emergency Alarm Request (inbound)")
        );

        // Protected unit registration request exposes WACN/SYSID/emergency flags.
        let mut protected_reg = [0u8; 12];
        protected_reg[0] = 0x40 | 0x2C;
        protected_reg[1] = 0x00;
        protected_reg[2] = 0x85;
        protected_reg[3] = 0xAB;
        protected_reg[4] = 0xCD;
        protected_reg[5] = 0xEF;
        protected_reg[6] = 0x12;
        protected_reg[7..10].copy_from_slice(&[0x00, 0x00, 0x2A]);
        dispatch_tsbk(&protected_reg, 0, 4800.0, false, &mut idens, &mut out);
        let frame = out.last().expect("protected registration");
        assert!(
            frame
                .frame_type
                .contains("WACN=0xABCDE SYSID=0xF12 EMERGENCY=true CAPABILITY=0x05")
        );
        assert_eq!(frame.metadata.emergency, Some(true));
        assert_eq!(frame.metadata.source_id, Some(42));
    }
}
