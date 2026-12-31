//! IL2P (Improved Layer 2 Protocol) framing with Reed-Solomon FEC.
//!
//! IL2P replaces the HDLC bit-stuffing/FCS layer with a 24-bit sync word,
//! a 13-byte header protected by RS(15,13) parity and a payload split into
//! RS-protected blocks (2/4/6/8 or 16 parity symbols per block), with each
//! block scrambled by a 9-bit LFSR.  Header type 1 compresses a two-address
//! AX.25 frame (addresses, SSID, control, PID) into the header and carries
//! only the information field as payload; header type 0 transparently
//! encapsulates a complete AX.25 frame.

use crate::ax25::{self, Ax25Frame};
use crate::fx25::{rs_decode_short, rs_encode_short};

pub const IL2P_PREAMBLE: u8 = 0x55;
pub const IL2P_SYNC_WORD: u32 = 0xF15E48;
pub const IL2P_HEADER_SIZE: usize = 13;
pub const IL2P_HEADER_PARITY: usize = 2;
pub const IL2P_MAX_PAYLOAD_SIZE: usize = 1023;
pub const IL2P_MAX_PARITY_SYMBOLS: usize = 16;

/// A decoded IL2P frame.  The bytes exclude the AX.25 FCS, matching the
/// `DecodedFrame::data` convention used by the HDLC path.
#[derive(Clone, Debug)]
pub struct Il2pDecoded {
    pub frame: Vec<u8>,
    pub header_type: u8,
    pub max_fec: bool,
    pub corrected_symbols: usize,
    pub start_sample: u64,
    pub end_sample: u64,
}

#[inline]
fn scramble_bit(input: i32, state: &mut i32) -> i32 {
    let out = ((*state >> 4) ^ *state) & 1;
    *state = ((((input ^ *state) & 1) << 9) | (*state ^ ((*state & 1) << 4))) >> 1;
    out
}

#[inline]
fn descramble_bit(input: i32, state: &mut i32) -> i32 {
    let out = (input ^ *state) & 1;
    *state = ((*state >> 1) | ((input & 1) << 8)) ^ ((input & 1) << 3);
    out
}

pub fn scramble_block(input: &[u8]) -> Vec<u8> {
    let mut state = 0x00f;
    let mut out = vec![0u8; input.len()];
    let mut skipping = true;
    let mut ob = 0usize;
    let mut om = 0x80u8;
    for (ib, &byte) in input.iter().enumerate() {
        for bitpos in (0..8).rev() {
            let s = scramble_bit(((byte >> bitpos) & 1) as i32, &mut state) as u8;
            if ib == 0 && bitpos == 2 {
                skipping = false;
            }
            if !skipping {
                if s != 0 {
                    out[ob] |= om;
                }
                om >>= 1;
                if om == 0 {
                    om = 0x80;
                    ob += 1;
                }
            }
        }
    }
    let mut x = state;
    for _ in 0..5 {
        let s = scramble_bit(0, &mut x) as u8;
        if s != 0 {
            out[ob] |= om;
        }
        om >>= 1;
        if om == 0 {
            om = 0x80;
            ob += 1;
        }
    }
    out
}

pub fn descramble_block(input: &[u8]) -> Vec<u8> {
    let mut state = 0x1f0;
    let mut out = vec![0u8; input.len()];
    for (b, &byte) in input.iter().enumerate() {
        for bitpos in (0..8).rev() {
            let d = descramble_bit(((byte >> bitpos) & 1) as i32, &mut state);
            if d != 0 {
                out[b] |= 0x80 >> (7 - bitpos);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PayloadProps {
    pub payload_byte_count: usize,
    pub payload_block_count: usize,
    pub small_block_size: usize,
    pub large_block_size: usize,
    pub large_block_count: usize,
    pub small_block_count: usize,
    pub parity_symbols_per_block: usize,
}

impl PayloadProps {
    pub fn encoded_len(&self) -> usize {
        self.small_block_count * (self.small_block_size + self.parity_symbols_per_block)
            + self.large_block_count * (self.large_block_size + self.parity_symbols_per_block)
    }
}

pub fn payload_compute(payload_size: usize, max_fec: bool) -> Option<PayloadProps> {
    if payload_size > IL2P_MAX_PAYLOAD_SIZE {
        return None;
    }
    if payload_size == 0 {
        return Some(PayloadProps::default());
    }
    let mut p = PayloadProps {
        payload_byte_count: payload_size,
        ..PayloadProps::default()
    };
    if max_fec {
        p.payload_block_count = (payload_size + 238) / 239;
        p.parity_symbols_per_block = 16;
    } else {
        p.payload_block_count = (payload_size + 246) / 247;
        let small_probe = payload_size / p.payload_block_count;
        p.parity_symbols_per_block = if small_probe <= 61 {
            2
        } else if small_probe <= 123 {
            4
        } else if small_probe <= 185 {
            6
        } else if small_probe <= 247 {
            8
        } else {
            return None;
        };
    }
    p.small_block_size = payload_size / p.payload_block_count;
    p.large_block_size = p.small_block_size + 1;
    p.large_block_count = payload_size - p.payload_block_count * p.small_block_size;
    p.small_block_count = p.payload_block_count - p.large_block_count;
    Some(p)
}

pub fn encode_payload(payload: &[u8], max_fec: bool) -> Option<Vec<u8>> {
    let props = payload_compute(payload.len(), max_fec)?;
    if payload.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(props.encoded_len());
    let mut offset = 0usize;
    for _ in 0..props.large_block_count {
        let block = &payload[offset..offset + props.large_block_size];
        offset += props.large_block_size;
        let scram = scramble_block(block);
        let parity = rs_encode_short(&scram, props.parity_symbols_per_block, 0)?;
        out.extend_from_slice(&scram);
        out.extend_from_slice(&parity);
    }
    for _ in 0..props.small_block_count {
        let block = &payload[offset..offset + props.small_block_size];
        offset += props.small_block_size;
        let scram = scramble_block(block);
        let parity = rs_encode_short(&scram, props.parity_symbols_per_block, 0)?;
        out.extend_from_slice(&scram);
        out.extend_from_slice(&parity);
    }
    Some(out)
}

pub fn decode_payload(
    received: &[u8],
    payload_size: usize,
    max_fec: bool,
) -> Option<(Vec<u8>, usize)> {
    let props = payload_compute(payload_size, max_fec)?;
    if props.encoded_len() != received.len() {
        return None;
    }
    if payload_size == 0 {
        return Some((Vec::new(), 0));
    }
    let mut payload = Vec::with_capacity(payload_size);
    let mut corrected = 0usize;
    let mut offset = 0usize;
    for _ in 0..props.large_block_count {
        let dlen = props.large_block_size;
        let npar = props.parity_symbols_per_block;
        let (data, n) = rs_decode_short(&received[offset..offset + dlen + npar], dlen, npar, 0)?;
        corrected += n;
        payload.extend_from_slice(&descramble_block(&data));
        offset += dlen + npar;
    }
    for _ in 0..props.small_block_count {
        let dlen = props.small_block_size;
        let npar = props.parity_symbols_per_block;
        let (data, n) = rs_decode_short(&received[offset..offset + dlen + npar], dlen, npar, 0)?;
        corrected += n;
        payload.extend_from_slice(&descramble_block(&data));
        offset += dlen + npar;
    }
    Some((payload, corrected))
}

fn set_field(
    hdr: &mut [u8; IL2P_HEADER_SIZE],
    bit_num: u8,
    mut lsb_index: i32,
    mut width: u8,
    mut value: u32,
) {
    while width > 0 && value != 0 {
        if lsb_index >= 0 && (lsb_index as usize) < IL2P_HEADER_SIZE && (value & 1) != 0 {
            hdr[lsb_index as usize] |= 1 << bit_num;
        }
        value >>= 1;
        lsb_index -= 1;
        width -= 1;
    }
}

fn get_field(hdr: &[u8; IL2P_HEADER_SIZE], bit_num: u8, mut lsb_index: i32, mut width: u8) -> u32 {
    let mut result = 0u32;
    lsb_index -= width as i32 - 1;
    while width > 0 {
        result <<= 1;
        if lsb_index >= 0 && (lsb_index as usize) < IL2P_HEADER_SIZE {
            if hdr[lsb_index as usize] & (1 << bit_num) != 0 {
                result |= 1;
            }
        }
        lsb_index += 1;
        width -= 1;
    }
    result
}

const SET_UI_BIT: u8 = 6;
const SET_CTRL_BIT: u8 = 6;
const SET_HDR_BIT: u8 = 7;

fn encode_pid(pid: u8) -> Option<u8> {
    if pid & 0x30 == 0x20 {
        Some(0x2)
    } else if pid & 0x30 == 0x10 {
        Some(0x2)
    } else {
        match pid {
            0x01 => Some(0x3),
            0x06 => Some(0x4),
            0x07 => Some(0x5),
            0x08 => Some(0x6),
            0xcc => Some(0xb),
            0xcd => Some(0xc),
            0xce => Some(0xd),
            0xcf => Some(0xe),
            0xf0 => Some(0xf),
            _ => None,
        }
    }
}

fn decode_pid(pid: u8) -> u8 {
    const TABLE: [u8; 16] = [
        0xf0, 0xf0, 0x20, 0x01, 0x06, 0x07, 0x08, 0xf0, 0xf0, 0xf0, 0xf0, 0xcc, 0xcd, 0xce, 0xcf,
        0xf0,
    ];
    TABLE[(pid & 0x0f) as usize]
}

fn ascii_to_sixbit(a: u8) -> Option<u8> {
    if (b' '..=b'_').contains(&a) {
        Some(a - b' ')
    } else {
        None
    }
}

fn sixbit_to_ascii(s: u8) -> char {
    (b' ' + (s & 0x3f)) as char
}

fn parse_il2p_call(bytes: &[u8]) -> Option<String> {
    if bytes.len() != 6 {
        return None;
    }
    let mut call = String::new();
    for &b in bytes {
        call.push(sixbit_to_ascii(b));
    }
    let call = call.trim_end_matches(' ').to_string();
    if call.is_empty()
        || !call
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return None;
    }
    Some(call)
}

/// Encode a type-1 header from an AX.25 frame image.  Returns the
/// information-field length on success, or None when the frame requires
/// transparent type-0 encapsulation.
fn type1_header(frame: &Ax25Frame, max_fec: bool) -> Option<([u8; IL2P_HEADER_SIZE], usize)> {
    if !frame.digipeaters.is_empty() || frame.info.len() > IL2P_MAX_PAYLOAD_SIZE {
        return None;
    }
    if frame.control & 0x03 == 0x02 {
        return None;
    }
    if frame.dest.call.len() > 6 || frame.src.call.len() > 6 {
        return None;
    }
    let mut hdr = [0u8; IL2P_HEADER_SIZE];
    for (i, ch) in frame.dest.call.bytes().enumerate() {
        hdr[i] = ascii_to_sixbit(ch.to_ascii_uppercase())?;
    }
    for (i, ch) in frame.src.call.bytes().enumerate() {
        hdr[6 + i] = ascii_to_sixbit(ch.to_ascii_uppercase())?;
    }
    // Remaining call characters are spaces -> sixbit 0, already zeroed.
    hdr[12] = ((frame.dest.ssid & 0x0f) << 4) | (frame.src.ssid & 0x0f);

    let control = frame.control;
    let pf = ((control >> 4) & 1) as u32;
    let c_bit = if frame.dest.c_bit { 1u32 } else { 0u32 };
    let (ui_flag, pid_field, ctrl_field) = if control & 0x01 == 0 {
        // I frame.
        let ns = ((control >> 1) & 0x07) as u32;
        let nr = ((control >> 5) & 0x07) as u32;
        let pid = encode_pid(frame.pid.unwrap_or(0xf0))? as u32;
        (0u32, pid, (pf << 6) | (nr << 3) | ns)
    } else if control & 0x03 == 0x01 {
        // S frame.
        let ss = ((control >> 2) & 0x03) as u32;
        let nr = ((control >> 5) & 0x07) as u32;
        (0u32, 0u32, (pf << 6) | (nr << 3) | (c_bit << 2) | ss)
    } else {
        // U frame.
        let base = control & !0x10;
        const U_BASES: [u8; 8] = [0x2f, 0x43, 0x0f, 0x63, 0x87, 0x03, 0xaf, 0xe3];
        if (control & 0xef) == 0x03 {
            // UI frame.
            let pid = encode_pid(frame.pid.unwrap_or(0xf0))? as u32;
            (1u32, pid, (pf << 6) | (5 << 3) | (c_bit << 2))
        } else {
            let opcode = U_BASES.iter().position(|&b| b == base)? as u32;
            if opcode == 5 {
                return None;
            }
            (0u32, 1u32, (pf << 6) | (opcode << 3) | (c_bit << 2))
        }
    };

    set_field(&mut hdr, SET_UI_BIT, 0, 1, ui_flag);
    set_field(&mut hdr, SET_CTRL_BIT, 4, 4, pid_field);
    set_field(&mut hdr, SET_CTRL_BIT, 11, 7, ctrl_field);
    set_field(&mut hdr, SET_HDR_BIT, 0, 1, if max_fec { 1 } else { 0 });
    set_field(&mut hdr, SET_HDR_BIT, 1, 1, 1);
    set_field(&mut hdr, SET_HDR_BIT, 11, 10, frame.info.len() as u32);
    Some((hdr, frame.info.len()))
}

fn type0_header(frame_len: usize, max_fec: bool) -> Option<[u8; IL2P_HEADER_SIZE]> {
    if frame_len < 14 || frame_len > IL2P_MAX_PAYLOAD_SIZE {
        return None;
    }
    let mut hdr = [0u8; IL2P_HEADER_SIZE];
    set_field(&mut hdr, SET_HDR_BIT, 0, 1, if max_fec { 1 } else { 0 });
    set_field(&mut hdr, SET_HDR_BIT, 1, 1, 0);
    set_field(&mut hdr, SET_HDR_BIT, 11, 10, frame_len as u32);
    Some(hdr)
}

fn clarify_header(
    rec: &[u8; IL2P_HEADER_SIZE + IL2P_HEADER_PARITY],
) -> Option<([u8; IL2P_HEADER_SIZE], usize)> {
    let (corrected, n) = rs_decode_short(rec, IL2P_HEADER_SIZE, IL2P_HEADER_PARITY, 0)?;
    let descrambled = descramble_block(&corrected);
    let mut out = [0u8; IL2P_HEADER_SIZE];
    out.copy_from_slice(&descrambled);
    Some((out, n))
}

fn header_attributes(hdr: &[u8; IL2P_HEADER_SIZE]) -> (u8, bool, usize) {
    let hdr_type = get_field(hdr, SET_HDR_BIT, 1, 1) as u8;
    let max_fec = get_field(hdr, SET_HDR_BIT, 0, 1) != 0;
    let payload_len = get_field(hdr, SET_HDR_BIT, 11, 10) as usize;
    (hdr_type, max_fec, payload_len)
}

fn decode_type1_frame(hdr: &[u8; IL2P_HEADER_SIZE], payload: &[u8]) -> Option<Vec<u8>> {
    let dest_call = parse_il2p_call(&hdr[0..6])?;
    let src_call = parse_il2p_call(&hdr[6..12])?;
    let dest_ssid = (hdr[12] >> 4) & 0x0f;
    let src_ssid = hdr[12] & 0x0f;
    let pid = get_field(hdr, SET_CTRL_BIT, 4, 4) as u8;
    let ui = get_field(hdr, SET_UI_BIT, 0, 1) != 0;
    let control = get_field(hdr, SET_CTRL_BIT, 11, 7) as u8;
    let pf = (control >> 6) & 1;
    let cmd = (control & 0x04) != 0;
    let src = (src_call.as_str(), src_ssid);
    let dest = (dest_call.as_str(), dest_ssid);
    let frame = if pid == 0 {
        // S frame: P/F N(R) C S S -> AX.25 P/F N(R) S S 0 1.
        let ss = control & 0x03;
        let nr = (control >> 3) & 0x07;
        let ax_control = (pf << 4) | (nr << 5) | (ss << 2) | 0x01;
        ax25::build_frame(src, dest, &[], &[ax_control], None, &[], cmd)
    } else if pid == 1 {
        // U frame other than UI.
        let opcode = (control >> 3) & 0x07;
        const U_BASES: [u8; 8] = [0x2f, 0x43, 0x0f, 0x63, 0x87, 0x03, 0xaf, 0xe3];
        let ax_control = U_BASES[opcode as usize] | (pf << 4);
        // Non-UI U frames (XID, TEST, FRMR, ...) can carry an information
        // field; it travels in the IL2P payload and must be preserved.
        let (ax_pid, info): (Option<u8>, &[u8]) = (None, payload);
        ax25::build_frame(src, dest, &[], &[ax_control], ax_pid, info, cmd)
    } else if ui {
        let ax_control = (pf << 4) | 0x03;
        ax25::build_frame(
            src,
            dest,
            &[],
            &[ax_control],
            Some(decode_pid(pid)),
            payload,
            cmd,
        )
    } else {
        let nr = (control >> 3) & 0x07;
        let ns = control & 0x07;
        let ax_control = (pf << 4) | (nr << 5) | (ns << 1);
        ax25::build_frame(
            src,
            dest,
            &[],
            &[ax_control],
            Some(decode_pid(pid)),
            payload,
            true,
        )
    };
    Some(frame)
}

fn decode_frame_from_parts(
    hdr: &[u8; IL2P_HEADER_SIZE],
    hdr_type: u8,
    payload: &[u8],
) -> Option<Vec<u8>> {
    if hdr_type == 0 {
        // Transparent encapsulation: payload is the complete AX.25 frame.
        if payload.len() < 14 {
            return None;
        }
        Ax25Frame::parse(payload).ok()?;
        Some(payload.to_vec())
    } else if hdr_type == 1 {
        decode_type1_frame(hdr, payload)
    } else {
        None
    }
}

/// Encode an AX.25 frame (without FCS) into an IL2P bit stream, including
/// the one-byte 0x55 preamble and 24-bit sync word.
pub fn encode_il2p_bits(frame: &[u8], max_fec: bool, force_type0: bool) -> Option<Vec<bool>> {
    let parsed = Ax25Frame::parse(frame).ok();
    let (hdr, payload): ([u8; IL2P_HEADER_SIZE], Vec<u8>) = if !force_type0 {
        if let Some(ref p) = parsed {
            if p.raw.len() == frame.len() {
                if let Some((h, _len)) = type1_header(p, max_fec) {
                    (h, p.info.clone())
                } else {
                    let h = type0_header(frame.len(), max_fec)?;
                    (h, frame.to_vec())
                }
            } else {
                let h = type0_header(frame.len(), max_fec)?;
                (h, frame.to_vec())
            }
        } else {
            let h = type0_header(frame.len(), max_fec)?;
            (h, frame.to_vec())
        }
    } else {
        let h = type0_header(frame.len(), max_fec)?;
        (h, frame.to_vec())
    };

    let scrambled = scramble_block(&hdr);
    let hdr_parity = rs_encode_short(&scrambled, IL2P_HEADER_PARITY, 0)?;
    let mut wire = Vec::new();
    wire.push(IL2P_PREAMBLE);
    wire.push(((IL2P_SYNC_WORD >> 16) & 0xff) as u8);
    wire.push(((IL2P_SYNC_WORD >> 8) & 0xff) as u8);
    wire.push((IL2P_SYNC_WORD & 0xff) as u8);
    wire.extend_from_slice(&scrambled);
    wire.extend_from_slice(&hdr_parity);
    wire.extend_from_slice(&encode_payload(&payload, max_fec)?);
    let mut bits = Vec::with_capacity(wire.len() * 8);
    for byte in wire {
        for bit in (0..8).rev() {
            bits.push(((byte >> bit) & 1) != 0);
        }
    }
    Some(bits)
}

/// Streaming IL2P deframer.  Feed it the recovered transmit bits (after
/// undoing NRZI when the audio modem applies NRZI), one at a time.
#[derive(Clone, Debug)]
pub struct Il2pDeframer {
    state: u8, // 0 searching, 1 header, 2 payload
    acc: u32,
    polarity: bool,
    bc: usize,
    hc: usize,
    shdr: [u8; IL2P_HEADER_SIZE + IL2P_HEADER_PARITY],
    uhdr: [u8; IL2P_HEADER_SIZE],
    hdr_type: u8,
    max_fec: bool,
    payload_len: usize,
    eplen: usize,
    spayload: Vec<u8>,
    pc: usize,
    corrected: usize,
    start_sample: u64,
    end_sample: u64,
}

impl Default for Il2pDeframer {
    fn default() -> Self {
        Self::new()
    }
}

impl Il2pDeframer {
    pub fn new() -> Self {
        Self {
            state: 0,
            acc: 0,
            polarity: false,
            bc: 0,
            hc: 0,
            shdr: [0; IL2P_HEADER_SIZE + IL2P_HEADER_PARITY],
            uhdr: [0; IL2P_HEADER_SIZE],
            hdr_type: 0,
            max_fec: false,
            payload_len: 0,
            eplen: 0,
            spayload: Vec::new(),
            pc: 0,
            corrected: 0,
            start_sample: 0,
            end_sample: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn push_bit(&mut self, dbit: bool, sample_index: u64) -> Option<Il2pDecoded> {
        self.acc = ((self.acc << 1) | (dbit as u32)) & 0x00ff_ffff;
        match self.state {
            0 => {
                let normal = (self.acc ^ IL2P_SYNC_WORD).count_ones() <= 1;
                let inverted = ((!self.acc & 0x00ff_ffff) ^ IL2P_SYNC_WORD).count_ones() <= 1;
                if normal || inverted {
                    self.polarity = !normal && inverted;
                    self.state = 1;
                    self.bc = 0;
                    self.hc = 0;
                    self.corrected = 0;
                    self.start_sample = sample_index.saturating_sub(23);
                }
                None
            }
            1 => {
                self.bc += 1;
                if self.bc == 8 {
                    self.bc = 0;
                    let mut byte = (self.acc & 0xff) as u8;
                    if self.polarity {
                        byte = !byte;
                    }
                    self.shdr[self.hc] = byte;
                    self.hc += 1;
                    if self.hc == IL2P_HEADER_SIZE + IL2P_HEADER_PARITY {
                        let Some((uhdr, corrected)) = clarify_header(&self.shdr) else {
                            self.state = 0;
                            self.acc = 0;
                            return None;
                        };
                        self.uhdr = uhdr;
                        self.corrected = corrected;
                        let (hdr_type, max_fec, payload_len) = header_attributes(&uhdr);
                        let Some(props) = payload_compute(payload_len, max_fec) else {
                            self.state = 0;
                            self.acc = 0;
                            return None;
                        };
                        self.hdr_type = hdr_type;
                        self.max_fec = max_fec;
                        self.payload_len = payload_len;
                        self.eplen = props.encoded_len();
                        if self.eplen == 0 {
                            self.state = 0;
                            self.acc = 0;
                            let frame = decode_frame_from_parts(&self.uhdr, hdr_type, &[])?;
                            self.end_sample = sample_index;
                            let start = self.start_sample;
                            return Some(Il2pDecoded {
                                frame,
                                header_type: hdr_type,
                                max_fec,
                                corrected_symbols: corrected,
                                start_sample: start,
                                end_sample: sample_index,
                            });
                        }
                        self.spayload.clear();
                        self.spayload.resize(self.eplen, 0);
                        self.pc = 0;
                        self.state = 2;
                    }
                }
                None
            }
            _ => {
                self.bc += 1;
                if self.bc == 8 {
                    self.bc = 0;
                    let mut byte = (self.acc & 0xff) as u8;
                    if self.polarity {
                        byte = !byte;
                    }
                    self.spayload[self.pc] = byte;
                    self.pc += 1;
                    if self.pc == self.eplen {
                        self.state = 0;
                        self.acc = 0;
                        let (payload, corrected) =
                            decode_payload(&self.spayload, self.payload_len, self.max_fec)?;
                        let frame = decode_frame_from_parts(&self.uhdr, self.hdr_type, &payload)?;
                        self.end_sample = sample_index;
                        return Some(Il2pDecoded {
                            frame,
                            header_type: self.hdr_type,
                            max_fec: self.max_fec,
                            corrected_symbols: self.corrected + corrected,
                            start_sample: self.start_sample,
                            end_sample: sample_index,
                        });
                    }
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_bits(bits: &[bool]) -> Option<Il2pDecoded> {
        let mut d = Il2pDeframer::new();
        for (i, &b) in bits.iter().enumerate() {
            if let Some(frame) = d.push_bit(b, i as u64) {
                return Some(frame);
            }
        }
        None
    }

    #[test]
    fn drs_fcr0_short_roundtrip_and_correction() {
        let data = b"hello il2p";
        let parity = rs_encode_short(data, 4, 0).unwrap();
        let mut rec = data.to_vec();
        rec.extend_from_slice(&parity);
        let (out, corrected) = rs_decode_short(&rec, data.len(), 4, 0).unwrap();
        assert_eq!(out, data);
        assert_eq!(corrected, 0);
        rec[3] ^= 0x55;
        rec[10] ^= 0xaa;
        let (out, corrected) = rs_decode_short(&rec, data.len(), 4, 0).unwrap();
        assert_eq!(out, data);
        assert_eq!(corrected, 2);
    }

    fn ui_frame() -> Vec<u8> {
        ax25::build_frame(
            ("K1ABC", 7),
            ("W9XYZ", 0),
            &[],
            &[0x03],
            Some(0xf0),
            b"hello il2p",
            true,
        )
    }

    #[test]
    fn encodes_and_decodes_type1_ui() {
        let frame = ui_frame();
        let bits = encode_il2p_bits(&frame, false, false).unwrap();
        let decoded = decode_bits(&bits).expect("decoded");
        assert_eq!(decoded.header_type, 1);
        assert_eq!(decoded.frame, frame);
        assert_eq!(decoded.corrected_symbols, 0);
    }

    #[test]
    fn type0_forced_roundtrip_with_digipeaters() {
        let frame = ax25::build_frame(
            ("K1ABC", 1),
            ("W9XYZ", 2),
            &[("N0CALL", 3, true)],
            &[0x03],
            Some(0xf0),
            b"digipeated",
            false,
        );
        let bits = encode_il2p_bits(&frame, true, false).unwrap();
        let decoded = decode_bits(&bits).expect("decoded");
        assert_eq!(decoded.header_type, 0);
        assert!(decoded.max_fec);
        assert_eq!(decoded.frame, frame);
    }

    #[test]
    fn corrects_single_byte_error_in_header_and_payload() {
        let frame = ui_frame();
        let mut bits = encode_il2p_bits(&frame, false, false).unwrap();
        // Preamble 8 + sync 24 = 32 bits, header 15 bytes = 120 bits.
        // Flip one bit in the scrambled header and one in the payload.
        bits[32 + 12] ^= true;
        bits[32 + 120 + 20] ^= true;
        let decoded = decode_bits(&bits).expect("decoded");
        assert_eq!(decoded.frame, frame);
        assert!(decoded.corrected_symbols >= 2);
    }

    #[test]
    fn inverted_polarity_and_no_preamble_decode() {
        let frame = ui_frame();
        let bits = encode_il2p_bits(&frame, false, false).unwrap();
        // Strip preamble and invert sync+frame bits.
        let stripped: Vec<bool> = bits[8..].iter().map(|&b| !b).collect();
        let decoded = decode_bits(&stripped).expect("decoded");
        assert_eq!(decoded.frame, frame);
    }

    #[test]
    fn hdlc_deframer_decodes_il2p_through_nrzi() {
        use crate::hdlc::{HdlcConfig, HdlcDeframer, SoftBit};
        let frame = ui_frame();
        let raw_bits = encode_il2p_bits(&frame, false, false).unwrap();
        let mut deframer = HdlcDeframer::new(HdlcConfig::default());
        let mut prev_raw = false;
        let mut found = None;
        for (i, &raw) in raw_bits.iter().enumerate() {
            let nrzi_bit = raw == prev_raw;
            prev_raw = raw;
            if let Some(decoded) = deframer.push(SoftBit {
                value: nrzi_bit,
                confidence: 1.0,
                sample_index: i as u64,
            }) {
                found = Some(decoded);
                break;
            }
        }
        let decoded = found.expect("IL2P frame decoded through HDLC deframer");
        assert_eq!(decoded.data, frame);
        assert!(decoded.crc_ok);
        // DecodedFrame::bytes always includes the AX.25 FCS.
        assert_eq!(decoded.bytes.len(), decoded.data.len() + 2);
        assert_eq!(decoded.fcs(), crate::crc::crc16_x25(&decoded.data));
        assert_eq!(decoded.bits.len(), decoded.bytes.len() * 8);
    }

    #[test]
    fn roundtrips_u_frame_with_information_field() {
        let frame = ax25::build_frame(
            ("K1ABC", 3),
            ("W9XYZ", 4),
            &[],
            &[0xaf], // XID command
            None,
            b"xid payload",
            false,
        );
        let bits = encode_il2p_bits(&frame, false, false).unwrap();
        let decoded = decode_bits(&bits).expect("decoded");
        assert_eq!(decoded.header_type, 1);
        assert_eq!(decoded.frame, frame);
    }

    #[test]
    fn roundtrips_i_s_and_u_frame_types() {
        let frames = [
            ax25::build_frame(
                ("K1ABC", 2),
                ("W9XYZ", 5),
                &[],
                &[0xA4],
                Some(0xf0),
                b"i-frame info",
                true,
            ),
            ax25::build_frame(("K1ABC", 0), ("W9XYZ", 0), &[], &[0x71], None, b"", false),
            ax25::build_frame(("K1ABC", 3), ("W9XYZ", 4), &[], &[0x2f], None, b"", true),
            ax25::build_frame(("K1ABC", 3), ("W9XYZ", 4), &[], &[0x63], None, b"", false),
        ];
        for frame in frames {
            let bits = encode_il2p_bits(&frame, false, false).unwrap();
            let decoded = decode_bits(&bits).expect("decoded");
            assert_eq!(decoded.header_type, 1);
            assert_eq!(decoded.frame, frame);
        }
    }
}
