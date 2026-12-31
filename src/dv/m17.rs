//! M17 decoder (4FSK, 4800 symbols/s, 9600 bit/s).
//!
//! M17 is an open amateur-radio digital voice and data standard.  A
//! transmission starts with an LSF (Link Setup Frame) carrying source and
//! destination addresses, then continues with Stream or Packet frames.  Every
//! frame is 384 bits: a 16-bit sync burst followed by 368 bits of payload.
//! The payload is randomized, interleaved with a quadratic permutation
//! polynomial, and protected by a punctured rate-1/2 convolutional code.
//!
//! This decoder recovers the LSF (callsigns, type and metadata), stream frame
//! numbers and payload chunks, and reassembles packet-mode data with its CRC.
//! The voice payload is exposed as coded bits; M17 voice uses Codec 2, which
//! is outside the scope of the library.

use crate::ax25::Ax25Frame;
use crate::bits::pack_bits_msb;
use crate::dv::demod::dibits_from_4fsk;
use crate::dv::fec::{crc16_m17, golay24_decode, viterbi_k5_erasures};
use crate::dv::{DvFrame, DvMetadata, DvMode};

/// M17 frame sync bursts.
const SYNC_LSF: u16 = 0x55F7;
const SYNC_BERT: u16 = 0xDF55;
const SYNC_STREAM: u16 = 0xFF5D;
const SYNC_PACKET: u16 = 0x75FF;

const PAYLOAD_BITS: usize = 368;
const PAYLOAD_SYMBOLS: usize = 184;

/// M17 randomizer sequence (46 bytes, repeated).
const RANDOMIZER: [u8; 46] = [
    0xD6, 0xB5, 0xE2, 0x30, 0x82, 0xFF, 0x84, 0x62, 0xBA, 0x4E, 0x96, 0x90, 0xD8, 0x98, 0xDD, 0x5D,
    0x0C, 0xC8, 0x52, 0x43, 0x91, 0x1D, 0xF8, 0x6E, 0x68, 0x2F, 0x35, 0xDA, 0x14, 0xEA, 0xCD, 0x76,
    0x19, 0x8D, 0xD5, 0x80, 0xD1, 0x33, 0x87, 0x13, 0x57, 0x18, 0x2D, 0x29, 0x78, 0xC3,
];

/// The M17 address alphabet.
const ALPHABET: &[u8; 40] = b" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/.";

/// BERT frame: a 197-bit PRBS9 test payload with four flush bits, coded
/// type 2 (402 bits) and punctured with an 11-of-12 pattern to 368 bits.
const BERT_PAYLOAD_BITS: usize = 197;
const BERT_INFO_BITS: usize = BERT_PAYLOAD_BITS + 4;
const BERT_CODED_BITS: usize = BERT_INFO_BITS * 2;
const PUNCTURE_P2: [bool; 12] = [
    true, true, true, true, true, true, true, true, true, true, true, false,
];

/// PRBS9 (x^9 + x^5 + 1) receiver constants.
const PRBS9_MASK: u16 = 0x1FF;
const PRBS9_LOCK_BITS: u16 = 18;
const PRBS9_RESYNC_WINDOW: u32 = 128;
const PRBS9_RESYNC_ERRORS: u32 = 18;

/// PRBS9 bit-error-rate receiver state, kept across BERT frames so a test
/// transmission's totals and lock survive frame boundaries.
#[derive(Clone, Debug)]
struct BertState {
    lfsr: u16,
    lock_count: u16,
    locked: bool,
    total_bits: u64,
    total_errors: u64,
    window_bits: u32,
    window_errors: u32,
}

impl Default for BertState {
    fn default() -> Self {
        Self {
            lfsr: 1,
            lock_count: 0,
            locked: false,
            total_bits: 0,
            total_errors: 0,
            window_bits: 0,
            window_errors: 0,
        }
    }
}

/// Next bit of the PRBS9 sequence (x^9 + x^5 + 1), shifting it into `lfsr`.
fn prbs9_next(lfsr: &mut u16) -> bool {
    let state = if *lfsr & PRBS9_MASK == 0 {
        1
    } else {
        *lfsr & PRBS9_MASK
    };
    let bit = ((state >> 8) ^ (state >> 4)) & 1 != 0;
    *lfsr = ((state << 1) | u16::from(bit)) & PRBS9_MASK;
    bit
}

/// Feed one received BERT bit to the PRBS9 receiver: search for lock, then
/// count errors and drop lock if a resync window is too dirty.
fn prbs9_push(state: &mut BertState, bit: bool) {
    if state.lfsr == 0 {
        state.lfsr = 1;
    }
    if state.locked {
        let expected = prbs9_next(&mut state.lfsr);
        state.total_bits += 1;
        state.window_bits += 1;
        if expected != bit {
            state.total_errors += 1;
            state.window_errors += 1;
        }
        if state.window_bits >= PRBS9_RESYNC_WINDOW {
            if state.window_errors > PRBS9_RESYNC_ERRORS {
                state.locked = false;
                state.lock_count = 0;
            }
            state.window_bits = 0;
            state.window_errors = 0;
        }
        return;
    }
    let expected = ((state.lfsr >> 8) ^ (state.lfsr >> 4)) & 1 != 0;
    state.lock_count = if expected == bit {
        state.lock_count + 1
    } else {
        0
    };
    state.lfsr = ((state.lfsr << 1) | u16::from(bit)) & PRBS9_MASK;
    if state.lock_count >= PRBS9_LOCK_BITS {
        state.locked = true;
        state.window_bits = 0;
        state.window_errors = 0;
    }
}

/// Decode M17 from a 4800-symbol/s 4FSK symbol stream.
/// State retained between streaming decode windows.
#[derive(Clone, Debug, Default)]
pub struct M17State {
    /// Mode and data type of the most recent CRC-valid LSF.
    last_lsf: Option<(DvMetadata, bool, u8)>,
    /// Multi-frame packet accumulation.
    packet: PacketAssembler,
    /// LICH chunks of the current superframe, for late-join LSF recovery.
    lich_chunks: [Option<[u8; 5]>; 6],
    /// Last LSF recovered from LICH chunks, to avoid re-emitting it.
    lich_lsf: Option<[u8; 30]>,
    /// Multi-block META text assembly.
    text_assembler: TextAssembler,
    /// PRBS9 lock and error counters for BERT frames.
    bert: BertState,
}

pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    let mut state = M17State::default();
    decode_with_state(symbols, symbol_rate, &mut state)
}

/// Decode with caller-owned state so the active LSF, packet assembly, LICH
/// recovery and META text assembly survive across streaming windows.
pub fn decode_with_state(symbols: &[f32], symbol_rate: f64, state: &mut M17State) -> Vec<DvFrame> {
    if symbols.len() < 16 {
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
    state: &mut M17State,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_dibits(dibits, symbol_rate, false, &mut out, state);
    decode_dibits(inverted_dibits, symbol_rate, true, &mut out, state);
    out
}

fn sync_pattern(word: u16) -> [u8; 8] {
    let bytes = [(word >> 8) as u8, word as u8];
    let mut out = [0u8; 8];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 4] = b >> 6;
        out[i * 4 + 1] = (b >> 4) & 3;
        out[i * 4 + 2] = (b >> 2) & 3;
        out[i * 4 + 3] = b & 3;
    }
    out
}

fn sync_kind(dibits: &[u8], pos: usize) -> Option<(u16, &'static str)> {
    if pos + 8 > dibits.len() {
        return None;
    }
    // The eight dibits of a sync word pack back to the 16-bit word itself.
    let mut window = 0u16;
    for &d in &dibits[pos..pos + 8] {
        window = (window << 2) | (d as u16 & 3);
    }
    for (word, name) in [
        (SYNC_LSF, "LSF"),
        (SYNC_BERT, "BERT"),
        (SYNC_STREAM, "stream"),
        (SYNC_PACKET, "packet"),
    ] {
        if window == word {
            return Some((word, name));
        }
    }
    None
}

/// Assembles M17 META text v2 blocks across repeated LSF frames.
#[derive(Clone, Debug)]
struct TextAssembler {
    /// Length bitmap of the current message (0x1/0x3/0x7/0xF).
    expected: u8,
    /// Blocks received so far (bit 0 = block 0).
    received: u8,
    /// Up to four nine-byte text blocks.
    text: [u8; 36],
}

impl Default for TextAssembler {
    fn default() -> Self {
        Self {
            expected: 0,
            received: 0,
            text: [b' '; 36],
        }
    }
}

impl TextAssembler {
    fn reset(&mut self) {
        self.expected = 0;
        self.received = 0;
        self.text = [b' '; 36];
    }

    /// Add one block; returns the complete trimmed text when the set is full.
    fn push(&mut self, control: u8, block: &[u8]) -> Option<String> {
        let length = control >> 4;
        let bitmap = control & 0x0F;
        let total = match length {
            0x1 => 1,
            0x3 => 2,
            0x7 => 3,
            0xF => 4,
            _ => return None,
        };
        let index = match bitmap {
            0x1 => 0,
            0x2 => 1,
            0x4 => 2,
            0x8 => 3,
            _ => return None,
        };
        if index >= total {
            return None;
        }
        if self.expected != 0 && self.expected != length {
            self.reset();
        }
        self.expected = length;
        self.received |= bitmap;
        let start = index * 9;
        let len = block.len().min(9);
        self.text[start..start + len].copy_from_slice(&block[..len]);
        if self.received & 0x0F != length {
            return None;
        }
        let mut text = String::from_utf8_lossy(&self.text[..total * 9]).into_owned();
        // Clear the assembly state so the next message (even with the same
        // length bitmap) starts from block 0 instead of completing from
        // stale blocks of this message.
        self.reset();
        while text.ends_with(' ') {
            text.pop();
        }
        Some(text)
    }
}

fn decode_dibits(
    dibits: &[u8],
    symbol_rate: f64,
    inverted: bool,
    out: &mut Vec<DvFrame>,
    state: &mut M17State,
) {
    let mut pos = 0usize;

    while pos + 8 + PAYLOAD_SYMBOLS <= dibits.len() {
        let Some((kind, _name)) = sync_kind(dibits, pos) else {
            pos += 1;
            continue;
        };
        let time_s = pos as f64 / symbol_rate;
        let payload = &dibits[pos + 8..pos + 8 + PAYLOAD_SYMBOLS];
        let mut bits = dibit_bits(payload);
        derandomize(&mut bits);

        match kind {
            SYNC_LSF => {
                if let Some(mut frame) = decode_lsf(&bits, time_s, &mut state.text_assembler) {
                    let stream = frame.frame_type.starts_with("LSF stream");
                    let data_type = (frame.payload[13] >> 1) & 0x03;
                    if frame.valid {
                        state.last_lsf = Some((frame.metadata.clone(), stream, data_type));
                    }
                    frame.inverted = inverted;
                    out.push(frame);
                }
            }
            SYNC_STREAM => {
                // Decode even without a known LSF: its LICH chunks let a
                // late-joining receiver rebuild one, but the stream frame
                // itself is only reported once an LSF is known.
                let known = state.last_lsf.clone();
                if let Some((mut frame, counter, chunk)) = decode_stream(
                    &bits,
                    time_s,
                    known.as_ref().map(|(metadata, _, _)| metadata),
                    known.as_ref().map_or(0, |(_, _, data_type)| *data_type),
                ) {
                    if known.is_some() {
                        frame.inverted = inverted;
                        out.push(frame);
                    }
                    state.lich_chunks[usize::from(counter % 6)] = Some(chunk);
                    if state.lich_chunks.iter().all(Option::is_some) {
                        let mut bytes = [0u8; 30];
                        for (index, chunk) in state.lich_chunks.iter().enumerate() {
                            bytes[index * 5..index * 5 + 5]
                                .copy_from_slice(chunk.as_ref().expect("complete"));
                        }
                        if crc16_m17(&bytes) == 0 && state.lich_lsf != Some(bytes) {
                            let mut lsf = parse_lsf(bytes, time_s, &mut state.text_assembler);
                            lsf.frame_type = lsf.frame_type.replacen("LSF", "LSF from LICH", 1);
                            lsf.inverted = inverted;
                            let stream = lsf.frame_type.contains("stream");
                            let data_type = (lsf.payload[13] >> 1) & 0x03;
                            state.last_lsf = Some((lsf.metadata.clone(), stream, data_type));
                            state.lich_lsf = Some(bytes);
                            out.push(lsf);
                        }
                    }
                }
            }
            SYNC_PACKET => {
                if let Some((metadata, false, _)) = state.last_lsf.as_ref() {
                    let mut frames =
                        decode_packet(&bits, time_s, Some(metadata), &mut state.packet);
                    for frame in &mut frames {
                        frame.inverted = inverted;
                    }
                    out.append(&mut frames);
                }
            }
            SYNC_BERT => {
                if let Some(mut frame) = decode_bert(&bits, time_s, state) {
                    frame.inverted = inverted;
                    out.push(frame);
                }
            }
            _ => {}
        }

        pos += 8 + PAYLOAD_SYMBOLS;
    }
}

fn dibit_bits(dibits: &[u8]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(dibits.len() * 2);
    for &d in dibits {
        bits.push((d >> 1) & 1 != 0);
        bits.push(d & 1 != 0);
    }
    bits
}

fn derandomize(bits: &mut [bool]) {
    for (i, bit) in bits.iter_mut().enumerate() {
        let byte = RANDOMIZER[(i / 8) % RANDOMIZER.len()];
        let mask = (byte >> (7 - (i % 8))) & 1;
        *bit ^= mask != 0;
    }
}

fn interleave_pattern() -> Vec<usize> {
    (0..PAYLOAD_BITS)
        .map(|x| (45 * x + 92 * x * x) % PAYLOAD_BITS)
        .collect()
}

fn deinterleave(bits: &[bool]) -> Vec<bool> {
    // The transmitter places input x at output pi(x), so the receiver gathers
    // input x from received position pi(x).
    let pattern = interleave_pattern();
    (0..PAYLOAD_BITS)
        .map(|x| bits.get(pattern[x]).copied().unwrap_or(false))
        .collect()
}

fn depuncture(bits: &[bool], pattern: &[u8]) -> Vec<Option<bool>> {
    let ones = pattern.iter().filter(|&&p| p != 0).count().max(1);
    let capacity = bits.len() * pattern.len() / ones + pattern.len();
    let mut out = Vec::with_capacity(capacity);
    let mut it = bits.iter().copied();
    let mut i = 0usize;
    loop {
        if pattern[i % pattern.len()] != 0 {
            match it.next() {
                Some(bit) => out.push(Some(bit)),
                None => break,
            }
        } else {
            out.push(None);
        }
        i += 1;
    }
    out
}

fn pack_bits(bits: &[bool]) -> Vec<u8> {
    pack_bits_msb(bits)
}

fn decode_lsf(bits: &[bool], time_s: f64, text_assembler: &mut TextAssembler) -> Option<DvFrame> {
    let de = deinterleave(bits);
    let p1: Vec<u8> = std::iter::once(1u8)
        .chain(std::iter::repeat([1u8, 0, 1, 1]).take(15).flatten())
        .collect();
    let dep = depuncture(&de, &p1);
    let decoded = viterbi_k5_erasures(&dep, 240, 0x19, 0x17);
    if decoded.len() < 240 {
        return None;
    }
    let bytes = pack_bits(&decoded);
    if bytes.len() < 30 {
        return None;
    }
    Some(parse_lsf(
        bytes[..30].try_into().expect("30 bytes"),
        time_s,
        text_assembler,
    ))
}

/// Parse a 30-byte LSF (callsigns, type, META, CRC).
fn parse_lsf(bytes: [u8; 30], time_s: f64, text_assembler: &mut TextAssembler) -> DvFrame {
    let crc_ok = crc16_m17(&bytes) == 0;
    let mut frame = DvFrame::new(DvMode::M17, time_s, "LSF");
    frame.valid = crc_ok;
    frame.corrected_errors = 0;
    frame.payload = bytes.to_vec();

    let dst = decode_callsign(&bytes[0..6]);
    let src = decode_callsign(&bytes[6..12]);
    frame.metadata = DvMetadata {
        source: (!src.is_empty()).then_some(src),
        destination: (!dst.is_empty()).then_some(dst),
        ..DvMetadata::default()
    };

    let type_bytes = [bytes[12], bytes[13]];
    frame.frame_type = describe_lsf_type(type_bytes);
    let encryption = (type_bytes[1] >> 3) & 3;
    frame.metadata.encrypted = Some(encryption != 0);
    if encryption == 0 && crc_ok {
        // With no encryption, the Encryption Subtype is the META type.
        // A CRC-failing LSF must not feed the persistent text assembler:
        // its garbage block could be joined with a later valid LSF.
        let meta_type = (type_bytes[1] >> 5) & 3;
        let label = decode_meta(
            &bytes[14..28],
            meta_type,
            &mut frame.metadata,
            text_assembler,
        );
        frame.frame_type.push_str(&label);
    }
    frame
}

fn signed24(bytes: &[u8]) -> i32 {
    let value = (i32::from(bytes[0]) << 16) | (i32::from(bytes[1]) << 8) | i32::from(bytes[2]);
    if value & 0x80_0000 != 0 {
        value | !0xFF_FFFF
    } else {
        value
    }
}

/// Decode the 14-byte META field (encryption off) into metadata.
fn decode_meta(
    meta: &[u8],
    meta_type: u8,
    metadata: &mut DvMetadata,
    text_assembler: &mut TextAssembler,
) -> String {
    match meta_type {
        0 => {
            let control = meta[0];
            if control == 0 {
                text_assembler.reset();
                return " META=text".to_string();
            }
            // Text v2: high nibble = length bitmap, low nibble = block
            // bitmap; each block carries nine characters.
            match text_assembler.push(control, &meta[1..10.min(meta.len())]) {
                Some(text) => {
                    metadata.text_message = Some(text);
                    " META=text".to_string()
                }
                None => " META=text-fragment".to_string(),
            }
        }
        1 => {
            let validity = meta[1] >> 4;
            if validity & 0x08 != 0 {
                metadata.latitude = Some(f64::from(signed24(&meta[3..6])) / 8_388_607.0 * 90.0);
                metadata.longitude = Some(f64::from(signed24(&meta[6..9])) / 8_388_607.0 * 180.0);
            }
            if validity & 0x04 != 0 {
                metadata.altitude_m =
                    Some(f64::from(u16::from_be_bytes([meta[9], meta[10]])) * 0.5 - 500.0);
            }
            if validity & 0x02 != 0 {
                let speed = (u16::from(meta[11]) << 4) | u16::from(meta[12] >> 4);
                metadata.speed_kmh = Some(f64::from(speed) * 0.5);
            }
            if validity & 0x01 != 0 {
                metadata.bearing_deg = Some((u16::from(meta[1] & 1) << 8) | u16::from(meta[2]));
            }
            " META=gnss".to_string()
        }
        2 => {
            // Extended callsign META: two 48-bit base-40 fields (CF1 and an
            // optional REF), followed by two zero bytes.
            if meta[12] != 0 || meta[13] != 0 {
                return " META=ext-calls invalid".to_string();
            }
            let primary = decode_callsign(&meta[..6]);
            if primary.is_empty() {
                return " META=ext-calls invalid".to_string();
            }
            metadata.extended_callsign = Some(primary.clone());
            let mut label = format!(" META=ext-calls CF1={primary}");
            if meta[6..12].iter().any(|&byte| byte != 0) {
                let reference = decode_callsign(&meta[6..12]);
                if !reference.is_empty() {
                    metadata.reference_callsign = Some(reference.clone());
                    label.push_str(&format!(" REF={reference}"));
                }
            }
            label
        }
        _ => " META=reserved".to_string(),
    }
}

fn describe_lsf_type(t: [u8; 2]) -> String {
    let stream = t[1] & 1 != 0;
    let data_type = (t[1] >> 1) & 3;
    let encryption = (t[1] >> 3) & 3;
    // With encryption off this field is the META type (0 text, 1 GNSS,
    // 2 extended callsign); with encryption on it selects the key size.
    let subtype = (t[1] >> 5) & 3;
    let can = ((t[0] & 0x07) << 1) | ((t[1] >> 7) & 1);
    let signed = (t[0] >> 3) & 1 != 0;
    let reserved = (t[0] >> 4) & 0x0F != 0;
    let mode = if stream { "stream" } else { "packet" };
    let content = match data_type {
        1 => "data",
        2 => "voice",
        3 => "voice+data",
        _ => "reserved",
    };
    let enc = match encryption {
        0 => "clear",
        1 => match subtype {
            0 => "scrambler-8",
            1 => "scrambler-16",
            2 => "scrambler-24",
            _ => "scrambler-reserved",
        },
        2 => match subtype {
            0 => "AES-128",
            1 => "AES-192",
            2 => "AES-256",
            _ => "AES-reserved",
        },
        _ => "reserved-crypto",
    };
    let mut text = format!("LSF {mode} {content} {enc} CAN={can}");
    if signed {
        text.push_str(" signed");
    }
    // TYPE combinations the specification does not define (as dsd-neo
    // validates them): packet mode carries no data type, encryption or
    // signature; encryption type 3 is reserved; subtype 3 is reserved for an
    // encrypted stream; the trailing four bits are zero.
    if reserved
        || (!stream && (data_type != 0 || encryption != 0 || subtype != 0 || signed))
        || (stream && encryption == 3)
        || (stream && encryption != 0 && subtype == 3)
    {
        text.push_str(" reserved-type");
    }
    text
}

fn decode_stream(
    bits: &[bool],
    time_s: f64,
    lsf: Option<&DvMetadata>,
    data_type: u8,
) -> Option<(DvFrame, u8, [u8; 5])> {
    let de = deinterleave(bits);
    let lich = decode_lich(&de[..96])?;
    let stream_bits = &de[96..];
    // P2: every 12th bit was punctured.
    let p2: Vec<u8> = (0..12).map(|i| u8::from(i != 11)).collect();
    let dep = depuncture(stream_bits, &p2);
    let decoded = viterbi_k5_erasures(&dep, 144, 0x19, 0x17);
    if decoded.len() < 144 {
        return None;
    }
    let bytes = pack_bits(&decoded);
    if bytes.len() < 18 {
        return None;
    }
    let _frame_number = u16::from_be_bytes([bytes[0], bytes[1]]);

    let kind = match data_type {
        0 => "stream",
        1 => "stream data",
        2 => "stream voice",
        _ => "stream voice+data",
    };
    let mut frame = DvFrame::new(DvMode::M17, time_s, kind);
    frame.payload = bytes[2..18].to_vec();
    frame.metadata = lsf.cloned().unwrap_or_default();
    frame.frame_type = format!(
        "{kind} FN={_frame_number} LICH={} chunk={:02X?}",
        lich.counter, lich.chunk
    );
    Some((frame, lich.counter, lich.chunk))
}

/// Split an M17 stream payload into its two 8-byte Codec 2 3200 frames
/// (20 ms each).  Callers should only use this for a voice-mode LSF stream.
pub fn voice_codewords(payload: &[u8]) -> Option<[[u8; 8]; 2]> {
    if payload.len() < 16 {
        return None;
    }
    Some([
        payload[..8].try_into().ok()?,
        payload[8..16].try_into().ok()?,
    ])
}

/// Split an M17 voice+data stream payload into its 64-bit Codec 2 1600
/// speech frame and 64 bits of parallel data.
pub fn voice_data_codewords(payload: &[u8]) -> Option<([u8; 8], [u8; 8])> {
    if payload.len() < 16 {
        return None;
    }
    Some((
        payload[..8].try_into().ok()?,
        payload[8..16].try_into().ok()?,
    ))
}

struct Lich {
    counter: u8,
    chunk: [u8; 5],
}

fn decode_lich(bits: &[bool]) -> Option<Lich> {
    if bits.len() < 96 {
        return None;
    }
    let mut data = Vec::with_capacity(48);
    for chunk in bits.chunks(24).take(4) {
        let mut word = 0u32;
        for &b in chunk {
            word = (word << 1) | u32::from(b);
        }
        let (value, _) = golay24_decode(word)?;
        for i in (0..12).rev() {
            data.push((value >> i) & 1 != 0);
        }
    }
    let mut chunk = [0u8; 5];
    for (i, &b) in data[..40].iter().enumerate() {
        if b {
            chunk[i / 8] |= 1 << (7 - i % 8);
        }
    }
    let counter = (u8::from(data[40]) << 2) | (u8::from(data[41]) << 1) | u8::from(data[42]);
    Some(Lich { counter, chunk })
}

#[derive(Clone, Debug, Default)]
struct PacketAssembler {
    data: Vec<u8>,
}

/// M17 reserved packet protocol identifiers (spec 2.1.1, Table
/// "Reserved Packet Protocol Identifiers").
fn packet_protocol_name(data_type: u32) -> Option<&'static str> {
    match data_type {
        0x00 => Some("RAW"),
        0x01 => Some("AX.25"),
        0x02 => Some("APRS"),
        0x03 => Some("6LoWPAN"),
        0x04 => Some("IPv4"),
        0x05 => Some("SMS"),
        0x06 => Some("Winlink"),
        _ => None,
    }
}

/// Parse the variable-length (UTF-8 style, shortest form) data type
/// specifier at the start of M17 packet application data.
fn decode_data_type(data: &[u8]) -> Option<(u32, usize)> {
    let first = *data.first()?;
    let (length, mask, minimum) = match first {
        0x00..=0x7F => return Some((u32::from(first), 1)),
        0xC0..=0xDF => (2usize, 0x1F, 0x80),
        0xE0..=0xEF => (3, 0x0F, 0x800),
        0xF0..=0xF7 => (4, 0x07, 0x10000),
        _ => return None,
    };
    if data.len() < length {
        return None;
    }
    let mut value = u32::from(first & mask);
    for &byte in &data[1..length] {
        if byte & 0xC0 != 0x80 {
            return None;
        }
        value = (value << 6) | u32::from(byte & 0x3F);
    }
    if value < minimum {
        return None;
    }
    Some((value, length))
}

/// Summarize an IPv4 packet: endpoints (and ports for the first TCP/UDP
/// fragment), protocol and total length.
fn ipv4_summary(payload: &[u8]) -> Option<String> {
    if payload.len() < 20 || payload[0] >> 4 != 4 {
        return None;
    }
    let header_len = usize::from(payload[0] & 0x0F) * 4;
    if header_len < 20 || payload.len() < header_len {
        return None;
    }
    let source = format!(
        "{}.{}.{}.{}",
        payload[12], payload[13], payload[14], payload[15]
    );
    let destination = format!(
        "{}.{}.{}.{}",
        payload[16], payload[17], payload[18], payload[19]
    );
    let protocol = payload[9];
    let total = u16::from_be_bytes([payload[2], payload[3]]);
    let fragment = u16::from_be_bytes([payload[6], payload[7]]);
    let mut text = source;
    if matches!(protocol, 6 | 17) && fragment & 0x1FFF == 0 && payload.len() >= header_len + 4 {
        let source_port = u16::from_be_bytes([payload[header_len], payload[header_len + 1]]);
        let destination_port =
            u16::from_be_bytes([payload[header_len + 2], payload[header_len + 3]]);
        text.push_str(&format!(
            ":{source_port} -> {destination}:{destination_port}"
        ));
    } else {
        text.push_str(&format!(" -> {destination}"));
    }
    text.push_str(&format!(" proto={protocol} len={total}"));
    Some(text)
}

/// A payload that is valid UTF-8 and printable ASCII, trimmed of trailing
/// padding.  APRS and AX.25 information fields are ASCII text by design.
fn printable_text(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let trimmed = text.trim_end_matches(['\0', ' ', '\r', '\n']);
    if trimmed.is_empty()
        || !trimmed
            .bytes()
            .all(|b| (0x20..=0x7E).contains(&b) || b == b'\r' || b == b'\n')
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Parse an AX.25 frame carried by an M17 packet and describe it.  The M17
/// packet CRC already covers the bytes, so the frame is expected without an
/// FCS; a trailing FCS is tolerated for senders that include one.
fn ax25_summary(body: &[u8], frame: &mut DvFrame) -> Option<String> {
    let parsed = if body.len() > 2 && crate::crc::frame_crc_ok(body) {
        // The frame carries a trailing FCS even though the M17 CRC already
        // protects it.  Strip it before parsing so it is not treated as info.
        Ax25Frame::parse(&body[..body.len() - 2])
            .or_else(|_| Ax25Frame::parse(body))
            .ok()?
    } else {
        Ax25Frame::parse(body).ok()?
    };
    let source = parsed.src.display();
    let destination = parsed.dest.display();
    frame.metadata.source = Some(source.clone());
    frame.metadata.destination = Some(destination.clone());
    let mut text = format!("packet complete AX.25 {source}>{destination}");
    if let Some(pid) = parsed.pid {
        text.push_str(&format!(" pid=0x{pid:02X}"));
    }
    text.push_str(&format!(" len={}", parsed.info.len()));
    if let Some(message) = printable_text(&parsed.info) {
        frame.metadata.text_message = Some(message);
    }
    Some(text)
}

/// Decode a BERT frame's PRBS9 test payload and update the receiver's lock
/// and error counters.  A frame is reported only once the sequence is locked;
/// the exact 16-bit sync alone is far too weak to trust.
fn decode_bert(bits: &[bool], time_s: f64, state: &mut M17State) -> Option<DvFrame> {
    let de = deinterleave(bits);
    if de.len() < PAYLOAD_BITS {
        return None;
    }
    let mut transmitted = de.iter().copied();
    let mut depunctured = Vec::with_capacity(BERT_CODED_BITS);
    for index in 0..BERT_CODED_BITS {
        if PUNCTURE_P2[index % PUNCTURE_P2.len()] {
            depunctured.push(transmitted.next());
        } else {
            depunctured.push(None);
        }
    }
    let info = viterbi_k5_erasures(&depunctured, BERT_INFO_BITS, 0x19, 0x17);
    if info.len() < BERT_PAYLOAD_BITS {
        return None;
    }
    let before_bits = state.bert.total_bits;
    let before_errors = state.bert.total_errors;
    for &bit in &info[..BERT_PAYLOAD_BITS] {
        prbs9_push(&mut state.bert, bit);
    }
    if !state.bert.locked {
        return None;
    }
    let frame_bits = state.bert.total_bits - before_bits;
    let frame_errors = state.bert.total_errors - before_errors;
    let mut frame = DvFrame::new(
        DvMode::M17,
        time_s,
        format!(
            "BERT locked errors={frame_errors}/{frame_bits} total={}/{}",
            state.bert.total_errors, state.bert.total_bits
        ),
    );
    frame.payload = pack_bits_msb(&info[..BERT_PAYLOAD_BITS]);
    frame.corrected_errors = frame_errors as usize;
    Some(frame)
}

fn decode_packet(
    bits: &[bool],
    time_s: f64,
    lsf: Option<&DvMetadata>,
    assembler: &mut PacketAssembler,
) -> Vec<DvFrame> {
    let de = deinterleave(bits);
    // P3: every 8th bit was punctured.
    let p3: Vec<u8> = (0..8).map(|i| u8::from(i != 7)).collect();
    let dep = depuncture(&de, &p3);
    let decoded = viterbi_k5_erasures(&dep, 206, 0x19, 0x17);
    if decoded.len() < 206 {
        return Vec::new();
    }
    let bytes = pack_bits(&decoded);
    if bytes.len() < 26 {
        return Vec::new();
    }
    let eof = decoded[200];
    let counter = decoded[201..206]
        .iter()
        .fold(0u8, |acc, &b| (acc << 1) | u8::from(b));

    let mut frames = Vec::new();
    let mut chunk = bytes[..25].to_vec();
    if !eof && counter == 0 {
        // Frame counter zero marks the start of a new multi-frame packet;
        // discard any bytes left over from an abandoned packet.
        assembler.data.clear();
    }
    if eof {
        let n = counter as usize;
        if n == 0 || n > 25 {
            // An unusable final frame cannot finish the packet; clear the
            // partial assembly so it cannot corrupt the next packet.
            assembler.data.clear();
            return frames;
        }
        chunk.truncate(n);
    }
    assembler.data.extend_from_slice(&chunk);

    let mut frame = DvFrame::new(
        DvMode::M17,
        time_s,
        if eof {
            format!("packet frame EOF bytes={counter}")
        } else {
            format!("packet frame {counter}")
        },
    );
    frame.payload = chunk;
    frame.metadata = lsf.cloned().unwrap_or_default();

    if eof {
        let packet = std::mem::take(&mut assembler.data);
        let crc_ok = packet.len() >= 2 && crc16_m17(&packet) == 0;
        frame.valid = crc_ok;
        if crc_ok {
            let application = &packet[..packet.len() - 2];
            frame.payload = application.to_vec();
            frame.frame_type = "packet complete".to_string();
            if let Some((data_type, offset)) = decode_data_type(application)
                && let Some(name) = packet_protocol_name(data_type)
            {
                let body = &application[offset..];
                match name {
                    "SMS" => {
                        let text = body.split(|&byte| byte == 0).next().unwrap_or(body);
                        if let Ok(text) = std::str::from_utf8(text) {
                            frame.metadata.text_message = Some(text.to_string());
                        }
                        frame.frame_type = format!("packet complete SMS len={}", body.len());
                    }
                    "IPv4" => {
                        let detail = ipv4_summary(body)
                            .map(|summary| format!(" {summary}"))
                            .unwrap_or_else(|| format!(" len={}", body.len()));
                        frame.frame_type = format!("packet complete IPv4{detail}");
                    }
                    "AX.25" => {
                        frame.frame_type = ax25_summary(body, &mut frame)
                            .unwrap_or_else(|| format!("packet complete AX.25 len={}", body.len()));
                    }
                    "APRS" => {
                        // APRS payloads are seen both as a complete AX.25 UI
                        // frame and as a bare information field.
                        if let Some(text) = ax25_summary(body, &mut frame) {
                            frame.frame_type = text;
                        } else {
                            frame.metadata.text_message = printable_text(body);
                            frame.frame_type = format!("packet complete APRS len={}", body.len());
                        }
                    }
                    other => {
                        frame.frame_type = format!("packet complete {other} len={}", body.len());
                    }
                }
            }
        }
        frames.push(frame);
    } else {
        frames.push(frame);
    }
    frames
}

/// Decode a six-byte M17 address field.
pub fn decode_callsign(bytes: &[u8]) -> String {
    if bytes.len() < 6 {
        return String::new();
    }
    let mut address = 0u64;
    for &b in &bytes[..6] {
        address = (address << 8) | u64::from(b);
    }
    if address == 0xFFFF_FFFF_FFFF {
        return "@ALL".to_string();
    }
    if address == 0xEE6B_2800_0000 || address >= 0xF461_0900_0000 {
        return String::new();
    }
    let mut hash = false;
    if address > 0xEE6B_2800_0000 {
        hash = true;
        address -= 0xEE6B_2800_0000;
    }
    let mut chars = Vec::new();
    while address > 0 {
        chars.push(ALPHABET[(address % 40) as usize]);
        address /= 40;
    }
    chars.reverse();
    let mut out = String::new();
    if hash {
        out.push('#');
    }
    out.push_str(&String::from_utf8_lossy(&chars));
    out
}

/// Encode an M17 callsign into its six-byte address field (tests).
pub fn encode_callsign(callsign: &str) -> [u8; 6] {
    if callsign.eq_ignore_ascii_case("@ALL") {
        return [0xFF; 6];
    }
    let mut address = 0u64;
    let (hash, text) = match callsign.strip_prefix('#') {
        Some(rest) => (true, rest),
        None => (false, callsign),
    };
    for c in text.chars() {
        let value = match c {
            ' ' => 0,
            'A'..='Z' => c as u64 - 'A' as u64 + 1,
            'a'..='z' => c as u64 - 'a' as u64 + 1,
            '0'..='9' => c as u64 - '0' as u64 + 27,
            '-' => 37,
            '/' => 38,
            '.' => 39,
            _ => 0,
        };
        address = address * 40 + value;
    }
    if hash {
        address += 0xEE6B_2800_0000;
    }
    let mut out = [0u8; 6];
    for i in (0..6).rev() {
        out[i] = (address & 0xFF) as u8;
        address >>= 8;
    }
    out
}

/// Build a complete M17 LSF frame for the given callsigns and TYPE bytes
/// (tests, signal generators and example programs).  Returns 4800-baud
/// symbols.  The second byte's low bit selects stream (1) or packet (0) mode.
pub fn encode_lsf_frame(dst: &str, src: &str, type_bytes: [u8; 2]) -> Vec<f32> {
    let mut lsf = Vec::with_capacity(30);
    lsf.extend_from_slice(&encode_callsign(dst));
    lsf.extend_from_slice(&encode_callsign(src));
    lsf.extend_from_slice(&type_bytes);
    lsf.extend_from_slice(&[0u8; 14]);
    let crc = crc16_m17(&lsf);
    lsf.extend_from_slice(&crc.to_be_bytes());

    let info = crate::dv::demod::bytes_to_bits_msb(&lsf);
    let conv = conv_encode_public(&info);
    let p1: Vec<u8> = std::iter::once(1u8)
        .chain(std::iter::repeat([1u8, 0, 1, 1]).take(15).flatten())
        .collect();
    let punctured: Vec<bool> = conv
        .iter()
        .enumerate()
        .filter(|(i, _)| p1[i % p1.len()] != 0)
        .map(|(_, &b)| b)
        .collect();
    let mut payload = interleave_public(&punctured);
    derandomize(&mut payload);
    let dibits = frame_dibits_public(SYNC_LSF, &payload);
    dibits
        .iter()
        .map(|&d| match d {
            1 => 3.0,
            0 => 1.0,
            2 => -1.0,
            _ => -3.0,
        })
        .collect()
}

/// Build an M17 stream frame carrying a 16-byte payload (two Codec 2 3200
/// frames for voice).  Returns 4800-baud symbols.
pub fn encode_stream_frame(frame_number: u16, payload: &[u8; 16]) -> Vec<f32> {
    encode_stream_frame_lich(frame_number, 0, &[0; 5], payload)
}

/// Build a stream frame with explicit LICH contents (counter and 40-bit LSF
/// chunk), used for late-join testing and signal generation.
pub fn encode_stream_frame_lich(
    frame_number: u16,
    counter: u8,
    chunk: &[u8; 5],
    payload: &[u8; 16],
) -> Vec<f32> {
    let mut info = vec![false; 144];
    for i in 0..16 {
        info[i] = (frame_number >> (15 - i)) & 1 != 0;
    }
    for (i, &byte) in payload.iter().enumerate() {
        for bit in 0..8 {
            info[16 + i * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
        }
    }

    let conv = conv_encode_public(&info);
    let p2: Vec<u8> = (0..12).map(|i| u8::from(i != 11)).collect();
    let punctured: Vec<bool> = conv
        .iter()
        .enumerate()
        .filter(|(i, _)| p2[i % p2.len()] != 0)
        .map(|(_, &bit)| bit)
        .collect();

    // LICH: 40-bit LSF chunk, 3-bit counter, 5 reserved bits, protected as
    // four Golay(24,12) codewords.
    let mut lich_bits = [false; 48];
    for (index, &byte) in chunk.iter().enumerate() {
        for bit in 0..8 {
            lich_bits[index * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
        }
    }
    for bit in 0..3 {
        lich_bits[40 + bit] = (counter >> (2 - bit)) & 1 != 0;
    }
    let mut combined = Vec::with_capacity(96 + punctured.len());
    for part in lich_bits.chunks(12) {
        let value = part
            .iter()
            .fold(0u32, |value, &bit| (value << 1) | u32::from(bit));
        let cw = crate::dv::fec::golay24_encode(value);
        for i in (0..24).rev() {
            combined.push((cw >> i) & 1 != 0);
        }
    }
    combined.extend_from_slice(&punctured);

    let mut bits = interleave_public(&combined);
    // The scrambler is an XOR with a fixed sequence, so it is its own inverse.
    derandomize(&mut bits);
    let dibits = frame_dibits_public(SYNC_STREAM, &bits);
    dibits
        .iter()
        .map(|&d| match d {
            1 => 3.0,
            0 => 1.0,
            2 => -1.0,
            _ => -3.0,
        })
        .collect()
}

fn conv_encode_public(info: &[bool]) -> Vec<bool> {
    let mut d1 = 0u32;
    let mut d2 = 0u32;
    let mut d3 = 0u32;
    let mut d4 = 0u32;
    let mut out = Vec::new();
    for &bit in info.iter().chain(std::iter::repeat(&false).take(4)) {
        let d = u32::from(bit);
        let g1 = d ^ d3 ^ d4;
        let g2 = d ^ d1 ^ d2 ^ d4;
        out.push(g1 != 0);
        out.push(g2 != 0);
        d4 = d3;
        d3 = d2;
        d2 = d1;
        d1 = d;
    }
    out
}

fn interleave_public(bits: &[bool]) -> Vec<bool> {
    let pattern = interleave_pattern();
    let mut out = vec![false; bits.len()];
    for i in 0..bits.len() {
        out[pattern[i]] = bits[i];
    }
    out
}

fn frame_dibits_public(sync: u16, payload: &[bool]) -> Vec<u8> {
    let mut out = sync_pattern(sync).to_vec();
    for chunk in payload.chunks(2) {
        let mut d = u8::from(chunk[0]) << 1;
        if chunk.len() > 1 {
            d |= u8::from(chunk[1]);
        }
        out.push(d);
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    fn conv_encode(info: &[bool]) -> Vec<bool> {
        let mut d1 = 0u32;
        let mut d2 = 0u32;
        let mut d3 = 0u32;
        let mut d4 = 0u32;
        let mut out = Vec::new();
        for &bit in info.iter().chain(std::iter::repeat(&false).take(4)) {
            let d = u32::from(bit);
            let g1 = d ^ d3 ^ d4;
            let g2 = d ^ d1 ^ d2 ^ d4;
            out.push(g1 != 0);
            out.push(g2 != 0);
            d4 = d3;
            d3 = d2;
            d2 = d1;
            d1 = d;
        }
        out
    }

    fn puncture(bits: &[bool], pattern: &[u8]) -> Vec<bool> {
        bits.iter()
            .enumerate()
            .filter(|(i, _)| pattern[i % pattern.len()] != 0)
            .map(|(_, &b)| b)
            .collect()
    }

    fn interleave(bits: &[bool]) -> Vec<bool> {
        let pattern = interleave_pattern();
        let mut out = vec![false; bits.len()];
        for i in 0..bits.len() {
            out[pattern[i]] = bits[i];
        }
        out
    }

    fn randomize(bits: &mut [bool]) {
        for (i, bit) in bits.iter_mut().enumerate() {
            let byte = RANDOMIZER[(i / 8) % RANDOMIZER.len()];
            *bit ^= ((byte >> (7 - (i % 8))) & 1) != 0;
        }
    }

    fn bits_from_bytes(bytes: &[u8]) -> Vec<bool> {
        let mut r = BitReader::new(bytes, true);
        (0..bytes.len() * 8).map(|_| r.bit()).collect()
    }

    fn modulate(dibits: &[u8]) -> Vec<f32> {
        dibits
            .iter()
            .map(|&d| match d {
                1 => 3.0,
                0 => 1.0,
                2 => -1.0,
                _ => -3.0,
            })
            .collect()
    }

    fn frame_dibits(sync: u16, payload_bits: &[bool]) -> Vec<u8> {
        let pat = sync_pattern(sync);
        let mut dibits = pat.to_vec();
        for chunk in payload_bits.chunks(2) {
            let mut d = u8::from(chunk[0]) << 1;
            if chunk.len() > 1 {
                d |= u8::from(chunk[1]);
            }
            dibits.push(d);
        }
        dibits
    }

    fn build_lsf(dst: &str, src: &str, type_bytes: [u8; 2], meta: &[u8; 14]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(30);
        bytes.extend_from_slice(&encode_callsign(dst));
        bytes.extend_from_slice(&encode_callsign(src));
        bytes.extend_from_slice(&type_bytes);
        bytes.extend_from_slice(meta);
        let crc = crc16_m17(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        bytes
    }

    fn lsf_payload(lsf: &[u8]) -> Vec<bool> {
        let info = bits_from_bytes(lsf);
        let conv = conv_encode(&info);
        let p1: Vec<u8> = std::iter::once(1u8)
            .chain(std::iter::repeat([1u8, 0, 1, 1]).take(15).flatten())
            .collect();
        let punctured = puncture(&conv, &p1);
        let mut interleaved = interleave(&punctured);
        randomize(&mut interleaved);
        interleaved
    }

    #[test]
    fn callsign_roundtrip() {
        for call in ["N0CALL", "W1AW", "SP5WWP", "#ABC", "@ALL"] {
            let enc = encode_callsign(call);
            assert_eq!(decode_callsign(&enc), call, "call {call}");
        }
    }

    #[test]
    fn interleave_roundtrip() {
        let bits: Vec<bool> = (0..368).map(|i| i % 3 == 0).collect();
        let interleaved = interleave(&bits);
        let de = deinterleave(&interleaved);
        assert_eq!(de, bits);
    }

    #[test]
    fn decode_lsf_frame() {
        let lsf = build_lsf(
            "N0CALL",
            "W1AW",
            [0x00, 0x03], // stream, voice, clear, CAN 0
            &[0u8; 14],
        );
        assert_eq!(crc16_m17(&lsf), 0);
        let payload = lsf_payload(&lsf);
        let dibits = frame_dibits(SYNC_LSF, &payload);
        let symbols = modulate(&dibits);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(frame.valid, "LSF CRC failed");
        assert_eq!(frame.metadata.source.as_deref(), Some("W1AW"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("N0CALL"));
        assert_eq!(frame.metadata.encrypted, Some(false));
    }

    #[test]
    fn lsf_gnss_meta_is_decoded() {
        let mut meta = [0u8; 14];
        meta[1] = 0xF0; // latitude/longitude, altitude and velocity valid
        meta[2] = 90; // bearing low eight bits
        meta[3..6].copy_from_slice(&0x20_0000i32.to_be_bytes()[1..]); // 22.5 deg
        meta[6..9].copy_from_slice(&0x08_0000i32.to_be_bytes()[1..]); // 11.25 deg
        meta[9..11].copy_from_slice(&3000u16.to_be_bytes()); // 1000 m
        meta[11] = 12;
        meta[12] = 0x80; // 200 half-km/h = 100 km/h

        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x25], &meta); // META type 1
        let dibits = frame_dibits(SYNC_LSF, &lsf_payload(&lsf));
        let out = decode(&modulate(&dibits), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(frame.frame_type.contains("META=gnss"));
        let latitude = frame.metadata.latitude.expect("latitude");
        let longitude = frame.metadata.longitude.expect("longitude");
        assert!((latitude - 22.5).abs() < 1e-3, "latitude {latitude}");
        assert!((longitude - 11.25).abs() < 1e-3, "longitude {longitude}");
        assert_eq!(frame.metadata.altitude_m, Some(1000.0));
        assert_eq!(frame.metadata.speed_kmh, Some(100.0));
        assert_eq!(frame.metadata.bearing_deg, Some(90));

        // Speed-valid only: bearing must not be reported from meta[2].
        meta[1] = 0x20;
        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x25], &meta);
        let out = decode(
            &modulate(&frame_dibits(SYNC_LSF, &lsf_payload(&lsf))),
            4800.0,
        );
        let f = out
            .iter()
            .find(|f| f.frame_type.contains("META=gnss"))
            .unwrap();
        assert_eq!(f.metadata.speed_kmh, Some(100.0));
        assert_eq!(f.metadata.bearing_deg, None);

        // Bearing-valid only: bearing is reported without speed.
        meta[1] = 0x10;
        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x25], &meta);
        let out = decode(
            &modulate(&frame_dibits(SYNC_LSF, &lsf_payload(&lsf))),
            4800.0,
        );
        let f = out
            .iter()
            .find(|f| f.frame_type.contains("META=gnss"))
            .unwrap();
        assert_eq!(f.metadata.speed_kmh, None);
        assert_eq!(f.metadata.bearing_deg, Some(90));
    }

    #[test]
    fn text_meta_assembler_resets_after_completion() {
        let mut a = TextAssembler::default();
        assert_eq!(a.push(0x31, b"PART ONE "), None);
        assert_eq!(
            a.push(0x32, b"PART TWO ").as_deref(),
            Some("PART ONE PART TWO")
        );
        // A new two-block message of the same length must not complete from
        // stale block 1 text.
        assert_eq!(a.push(0x31, b"NEW MESS "), None);
        assert_eq!(
            a.push(0x32, b"AGE TWO  ").as_deref(),
            Some("NEW MESS AGE TWO")
        );
    }

    #[test]
    fn invalid_lsf_crc_does_not_poison_text_assembler() {
        let mut assembler = TextAssembler::default();
        let mut meta = [b' '; 14];
        meta[0] = 0x31; // two blocks, block 1
        meta[1..10].copy_from_slice(b"GARBAGE! ");
        let mut bad = build_lsf("N0CALL", "W1AW", [0x00, 0x05], &meta);
        let last = bad.len() - 1;
        bad[last] ^= 1;
        let bad: [u8; 30] = bad.try_into().unwrap();
        let frame = parse_lsf(bad, 0.0, &mut assembler);
        assert!(!frame.valid);
        assert!(frame.metadata.text_message.is_none());

        let mut meta = [b' '; 14];
        meta[0] = 0x32; // two blocks, block 2
        meta[1..10].copy_from_slice(b"REAL BLK2");
        let good = build_lsf("N0CALL", "W1AW", [0x00, 0x05], &meta);
        let good: [u8; 30] = good.try_into().unwrap();
        let frame = parse_lsf(good, 0.0, &mut assembler);
        assert!(frame.valid);
        assert!(
            frame.metadata.text_message.is_none(),
            "bad LSF poisoned assembler: {:?}",
            frame.metadata.text_message
        );
    }

    #[test]
    fn lsf_text_meta_is_decoded() {
        let mut meta = [b' '; 14];
        meta[0] = 0x11; // one block, block 1
        meta[1..10].copy_from_slice(b"M17 TEXT!");

        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x05], &meta); // META type 0
        let dibits = frame_dibits(SYNC_LSF, &lsf_payload(&lsf));
        let out = decode(&modulate(&dibits), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(frame.frame_type.contains("META=text"));
        assert_eq!(frame.metadata.text_message.as_deref(), Some("M17 TEXT!"));
    }

    #[test]
    fn lsf_text_fragment_is_not_reported_complete() {
        let mut meta = [b' '; 14];
        meta[0] = 0x31; // two blocks required, this is block 1
        meta[1..9].copy_from_slice(b"PART ONE");

        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x05], &meta);
        let dibits = frame_dibits(SYNC_LSF, &lsf_payload(&lsf));
        let out = decode(&modulate(&dibits), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(frame.frame_type.contains("META=text-fragment"));
        assert_eq!(frame.metadata.text_message, None);
    }

    #[test]
    fn lsf_multi_block_text_is_assembled() {
        let mut first = [b' '; 14];
        first[0] = 0x31; // two blocks, block 0
        first[1..10].copy_from_slice(b"HELLO WOR");
        let mut second = [b' '; 14];
        second[0] = 0x32; // two blocks, block 1
        second[1..10].copy_from_slice(b"LD!      ");

        let mut symbols = Vec::new();
        for meta in [&first, &second] {
            let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x05], meta);
            let dibits = frame_dibits(SYNC_LSF, &lsf_payload(&lsf));
            symbols.extend(modulate(&dibits));
        }
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.text_message.as_deref() == Some("HELLO WORLD!"))
            .expect("assembled text not decoded");
        assert!(
            frame.frame_type.contains("META=text"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn lsf_extended_callsign_meta_is_decoded() {
        let mut meta = [0u8; 14];
        meta[..6].copy_from_slice(&encode_callsign("W1AW/P"));
        meta[6..12].copy_from_slice(&encode_callsign("N0CALL"));
        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x45], &meta); // META type 2
        let dibits = frame_dibits(SYNC_LSF, &lsf_payload(&lsf));
        let out = decode(&modulate(&dibits), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(frame.frame_type.contains("META=ext-calls"));
        assert!(
            frame.frame_type.contains("CF1=W1AW/P"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("REF=N0CALL"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.extended_callsign.as_deref(), Some("W1AW/P"));
        assert_eq!(frame.metadata.reference_callsign.as_deref(), Some("N0CALL"));
    }

    #[test]
    fn lsf_extended_callsign_with_nonzero_tail_is_rejected() {
        let mut meta = [0u8; 14];
        meta[..6].copy_from_slice(&encode_callsign("W1AW"));
        meta[12] = 1;
        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x45], &meta);
        let dibits = frame_dibits(SYNC_LSF, &lsf_payload(&lsf));
        let out = decode(&modulate(&dibits), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(frame.frame_type.contains("META=ext-calls invalid"));
        assert_eq!(frame.metadata.extended_callsign, None);
    }

    #[test]
    fn lsf_is_recovered_from_lich_chunks() {
        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x03], &[0u8; 14]);
        let mut symbols = Vec::new();
        for index in 0..6u8 {
            let chunk: [u8; 5] = lsf[usize::from(index) * 5..usize::from(index) * 5 + 5]
                .try_into()
                .unwrap();
            symbols.extend(encode_stream_frame_lich(
                u16::from(index),
                index,
                &chunk,
                &[0u8; 16],
            ));
        }

        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("LSF from LICH"))
            .expect("LSF not recovered from LICH");
        assert!(frame.valid, "recovered LSF CRC failed");
        assert_eq!(frame.metadata.source.as_deref(), Some("W1AW"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("N0CALL"));
    }

    #[test]
    fn lsf_type_reports_cipher_subtype_and_signature() {
        // Stream, voice, AES, 256-bit subtype, CAN 5, signed.
        let frames = decode(&encode_lsf_frame("N0CALL", "W1AW", [0x0A, 0xD5]), 4800.0);
        let lsf = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(lsf.frame_type.contains("AES-256"), "{}", lsf.frame_type);
        assert!(lsf.frame_type.contains("signed"), "{}", lsf.frame_type);
        assert!(lsf.frame_type.contains("CAN=5"), "{}", lsf.frame_type);
        assert!(
            !lsf.frame_type.contains("reserved-type"),
            "{}",
            lsf.frame_type
        );
        assert_eq!(lsf.metadata.encrypted, Some(true));
    }

    #[test]
    fn lsf_type_reports_scrambler_key_size() {
        // Stream, data, 16-bit scrambler.
        let frames = decode(&encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x2B]), 4800.0);
        let lsf = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(
            lsf.frame_type.contains("scrambler-16"),
            "{}",
            lsf.frame_type
        );
        assert!(!lsf.frame_type.contains("signed"), "{}", lsf.frame_type);
    }

    #[test]
    fn lsf_type_flags_reserved_combinations() {
        // Packet mode carrying a data type is not a defined TYPE.
        let frames = decode(&encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x02]), 4800.0);
        let lsf = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("LSF"))
            .expect("LSF not decoded");
        assert!(lsf.frame_type.contains("packet"), "{}", lsf.frame_type);
        assert!(
            lsf.frame_type.contains("reserved-type"),
            "{}",
            lsf.frame_type
        );
    }

    #[test]
    fn voice_data_stream_is_labelled() {
        let payload: [u8; 16] = std::array::from_fn(|i| (i as u8) * 3 + 1);
        let mut symbols = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x07]);
        symbols.extend(encode_stream_frame(1, &payload));
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("stream voice+data"))
            .expect("voice+data stream not decoded");
        assert_eq!(frame.payload, payload.to_vec());
        let (speech, data) = voice_data_codewords(&frame.payload).expect("voice+data halves");
        assert_eq!(speech, payload[..8]);
        assert_eq!(data, payload[8..]);
    }

    #[test]
    fn decode_packet_frame() {
        // Packet payload: application data followed by its CRC.
        let app = b"HELLO M17 PACKET";
        let mut data = app.to_vec();
        let crc = crc16_m17(&data);
        data.extend_from_slice(&crc.to_be_bytes());
        assert_eq!(crc16_m17(&data), 0);

        let mut chunk = [0u8; 25];
        chunk[..data.len()].copy_from_slice(&data);
        let mut info = vec![false; 206];
        for (i, &byte) in chunk.iter().enumerate() {
            for bit in 0..8 {
                info[i * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
            }
        }
        info[200] = true; // EOF
        let count = data.len() as u8;
        for i in 0..5 {
            info[201 + i] = (count >> (4 - i)) & 1 != 0;
        }

        let conv = conv_encode(&info);
        let p3: Vec<u8> = (0..8).map(|i| u8::from(i != 7)).collect();
        let punctured = puncture(&conv, &p3);
        assert_eq!(punctured.len(), 368);
        let mut payload = interleave(&punctured);
        randomize(&mut payload);

        let dibits = frame_dibits(SYNC_PACKET, &payload);
        let mut symbols = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x00]);
        symbols.extend(modulate(&dibits));

        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type == "packet complete")
            .expect("packet not reassembled");
        assert_eq!(frame.payload, app);
    }

    fn packet_symbols(application: &[u8]) -> Vec<f32> {
        let mut data = application.to_vec();
        let crc = crc16_m17(&data);
        data.extend_from_slice(&crc.to_be_bytes());

        let chunks: Vec<&[u8]> = data.chunks(25).collect();
        let mut symbols = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x00]);
        for (index, chunk) in chunks.iter().enumerate() {
            let eof = index + 1 == chunks.len();
            let mut bytes = [0u8; 25];
            bytes[..chunk.len()].copy_from_slice(chunk);
            let mut info = vec![false; 206];
            for (i, &byte) in bytes.iter().enumerate() {
                for bit in 0..8 {
                    info[i * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
                }
            }
            info[200] = eof;
            let counter = if eof { chunk.len() as u8 } else { index as u8 };
            for i in 0..5 {
                info[201 + i] = (counter >> (4 - i)) & 1 != 0;
            }

            let conv = conv_encode(&info);
            let p3: Vec<u8> = (0..8).map(|i| u8::from(i != 7)).collect();
            let punctured = puncture(&conv, &p3);
            let mut payload = interleave(&punctured);
            randomize(&mut payload);
            symbols.extend(modulate(&frame_dibits(SYNC_PACKET, &payload)));
        }
        symbols
    }

    fn packet_frame_symbols(frames: &[(bool, u8, [u8; 25])]) -> Vec<f32> {
        let mut symbols = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x00]);
        for &(eof, counter, bytes) in frames {
            let mut info = vec![false; 206];
            for (i, &byte) in bytes.iter().enumerate() {
                for bit in 0..8 {
                    info[i * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
                }
            }
            info[200] = eof;
            for i in 0..5 {
                info[201 + i] = (counter >> (4 - i)) & 1 != 0;
            }
            let conv = conv_encode(&info);
            let p3: Vec<u8> = (0..8).map(|i| u8::from(i != 7)).collect();
            let punctured = puncture(&conv, &p3);
            let mut payload = interleave(&punctured);
            randomize(&mut payload);
            symbols.extend(modulate(&frame_dibits(SYNC_PACKET, &payload)));
        }
        symbols
    }

    #[test]
    fn packet_frame_counter_zero_discards_stale_partial() {
        let mut application = vec![0x05u8];
        application.extend_from_slice(b"NEW SMS LONGER THAN 25 BYTES\0");
        assert!(application.len() > 25);
        let mut data = application.clone();
        let crc = crc16_m17(&data);
        data.extend_from_slice(&crc.to_be_bytes());
        let chunks: Vec<&[u8]> = data.chunks(25).collect();
        assert!(chunks.len() >= 2);
        let mut frames = vec![(false, 0u8, [b'Z'; 25])]; // stale abandoned packet
        for (index, chunk) in chunks.iter().enumerate() {
            let eof = index + 1 == chunks.len();
            let mut bytes = [0u8; 25];
            bytes[..chunk.len()].copy_from_slice(chunk);
            let counter = if eof { chunk.len() as u8 } else { index as u8 };
            frames.push((eof, counter, bytes));
        }
        let out = decode(&packet_frame_symbols(&frames), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("packet complete SMS"))
            .expect("new packet not reassembled after stale partial");
        assert_eq!(frame.payload, application);
    }

    #[test]
    fn invalid_eof_counter_clears_partial_assembly() {
        let mut application = vec![0x05u8];
        application.extend_from_slice(b"AFTER\0");
        let mut data = application.clone();
        let crc = crc16_m17(&data);
        data.extend_from_slice(&crc.to_be_bytes());
        assert!(data.len() <= 25);
        let mut good = [0u8; 25];
        good[..data.len()].copy_from_slice(&data);
        let frames = vec![
            (false, 0u8, [b'Z'; 25]), // stale abandoned packet
            (true, 0u8, [0u8; 25]),   // invalid EOF counter clears it
            (true, data.len() as u8, good),
        ];
        let out = decode(&packet_frame_symbols(&frames), 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("packet complete SMS"))
            .expect("packet after invalid EOF not reassembled");
        assert_eq!(frame.payload, application);
    }

    #[test]
    fn packet_sms_text_is_decoded() {
        let mut application = vec![0x05];
        application.extend_from_slice(b"M17 SMS TEST\0");
        let frames = decode(&packet_symbols(&application), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("packet complete SMS"))
            .expect("SMS packet not decoded");
        assert_eq!(frame.metadata.text_message.as_deref(), Some("M17 SMS TEST"));
    }

    /// Convolutional encoding without an appended tail (BERT's 201 input
    /// bits already end in four flush bits).
    fn conv_encode_exact(info: &[bool]) -> Vec<bool> {
        let mut d1 = 0u32;
        let mut d2 = 0u32;
        let mut d3 = 0u32;
        let mut d4 = 0u32;
        let mut out = Vec::new();
        for &bit in info {
            let d = u32::from(bit);
            out.push((d ^ d3 ^ d4) != 0);
            out.push((d ^ d1 ^ d2 ^ d4) != 0);
            d4 = d3;
            d3 = d2;
            d2 = d1;
            d1 = d;
        }
        out
    }

    /// Build one BERT frame's symbols from a PRBS9 seed.
    fn bert_symbols(seed: u16, payload_override: Option<Vec<bool>>) -> Vec<f32> {
        let mut lfsr = seed;
        let payload = payload_override.unwrap_or_else(|| {
            (0..BERT_PAYLOAD_BITS)
                .map(|_| prbs9_next(&mut lfsr))
                .collect()
        });
        let mut info = payload;
        info.extend([false; 4]);
        let conv = conv_encode_exact(&info);
        assert_eq!(conv.len(), BERT_CODED_BITS);
        let p2: Vec<u8> = (0..12).map(|i| u8::from(i != 11)).collect();
        let mut punctured = puncture(&conv, &p2);
        // The transmitter stops at the 368-bit frame capacity.
        punctured.truncate(PAYLOAD_BITS);
        assert_eq!(punctured.len(), PAYLOAD_BITS);
        let mut payload = interleave(&punctured);
        randomize(&mut payload);
        modulate(&frame_dibits(SYNC_BERT, &payload))
    }

    #[test]
    fn bert_frame_locks_and_counts_no_errors() {
        let frames = decode(&bert_symbols(0x1AB, None), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("BERT"))
            .expect("BERT frame not decoded");
        assert!(frame.frame_type.contains("locked"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("errors=0/"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.payload.len(), BERT_PAYLOAD_BITS.div_ceil(8));
    }

    #[test]
    fn bert_does_not_lock_on_a_non_prbs_payload() {
        // All-ones is not a PRBS9 sequence; the receiver must not report it.
        let frames = decode(
            &bert_symbols(1, Some(vec![true; BERT_PAYLOAD_BITS])),
            4800.0,
        );
        assert!(
            !frames.iter().any(|f| f.frame_type.starts_with("BERT")),
            "{}",
            frames
                .iter()
                .map(|f| f.frame_type.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    #[test]
    fn prbs9_receiver_counts_errors_after_lock() {
        let mut state = BertState::default();
        let mut lfsr = 0x0F3u16;
        for _ in 0..64 {
            let bit = prbs9_next(&mut lfsr);
            prbs9_push(&mut state, bit);
        }
        assert!(state.locked, "receiver did not lock");
        let errors = state.total_errors;
        // A corrupted bit after lock is counted (the LFSR keeps running).
        let expected = prbs9_next(&mut lfsr);
        prbs9_push(&mut state, !expected);
        assert_eq!(state.total_errors, errors + 1);
    }

    #[test]
    fn packet_ax25_frame_is_parsed() {
        let raw = crate::ax25::build_ui_frame(("N0CALL", 7), ("APRS", 0), &[], b">M17 packet");
        let mut application = vec![0x01]; // AX.25
        application.extend_from_slice(&raw);
        let frames = decode(&packet_symbols(&application), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("AX.25"))
            .expect("AX.25 packet not decoded");
        assert_eq!(frame.metadata.source.as_deref(), Some("N0CALL-7"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("APRS"));
        assert_eq!(frame.metadata.text_message.as_deref(), Some(">M17 packet"));
        assert!(
            frame.frame_type.contains("pid=0xF0"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn packet_ax25_with_trailing_fcs_strips_fcs() {
        let raw = crate::ax25::build_ui_frame(("N0CALL", 7), ("APRS", 0), &[], b">M17 packet");
        let with_fcs = crate::ax25::with_fcs(&raw);
        let mut application = vec![0x01]; // AX.25
        application.extend_from_slice(&with_fcs);
        let frames = decode(&packet_symbols(&application), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("AX.25"))
            .expect("AX.25 packet not decoded");
        assert_eq!(frame.metadata.text_message.as_deref(), Some(">M17 packet"));
        assert!(frame.frame_type.contains("len=11"), "{}", frame.frame_type);
    }

    #[test]
    fn packet_aprs_bare_information_field_is_text() {
        let mut application = vec![0x02]; // APRS
        application.extend_from_slice(b">APRS status");
        let frames = decode(&packet_symbols(&application), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("APRS"))
            .expect("APRS packet not decoded");
        assert_eq!(frame.metadata.text_message.as_deref(), Some(">APRS status"));
    }

    #[test]
    fn packet_ipv4_endpoints_are_decoded() {
        let mut application = vec![0x04];
        let mut ip = [0u8; 28];
        ip[0] = 0x45; // IPv4, 20-byte header
        ip[2..4].copy_from_slice(&28u16.to_be_bytes());
        ip[9] = 17; // UDP
        ip[12..16].copy_from_slice(&[192, 168, 0, 1]);
        ip[16..20].copy_from_slice(&[10, 0, 0, 2]);
        ip[20..22].copy_from_slice(&1234u16.to_be_bytes());
        ip[22..24].copy_from_slice(&5000u16.to_be_bytes());
        application.extend_from_slice(&ip);

        let frames = decode(&packet_symbols(&application), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("IPv4"))
            .expect("IPv4 packet not decoded");
        assert!(
            frame
                .frame_type
                .contains("192.168.0.1:1234 -> 10.0.0.2:5000 proto=17"),
            "unexpected summary: {}",
            frame.frame_type
        );
    }

    #[test]
    fn data_type_specifier_follows_the_spec_examples() {
        // Spec 2.1.1, Table "Data Type Specifier Encoding Examples".
        for (encoded, value) in [
            (vec![0x7F], 0x7F),
            (vec![0xC2, 0x80], 0x80),
            (vec![0xDF, 0xBF], 0x7FF),
            (vec![0xE0, 0xA0, 0x80], 0x800),
            (vec![0xEF, 0xBF, 0xBF], 0xFFFF),
            (vec![0xF0, 0x90, 0x80, 0x80], 0x10000),
            (vec![0xF7, 0xBF, 0xBF, 0xBF], 0x1F_FFFF),
        ] {
            assert_eq!(
                decode_data_type(&encoded),
                Some((value, encoded.len())),
                "encoding {encoded:02X?}"
            );
        }
        assert_eq!(decode_data_type(&[0xC0, 0x80]), None, "overlong form");
        assert_eq!(decode_data_type(&[0x80]), None, "continuation byte");
    }

    #[test]
    fn stream_voice_payload_splits_into_codec2_frames() {
        let payload: [u8; 16] = std::array::from_fn(|i| (i as u8) * 7 + 1);
        let mut symbols = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x05]);
        symbols.extend(encode_stream_frame(1, &payload));
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("stream voice"))
            .expect("stream voice frame not decoded");
        assert_eq!(frame.payload, payload.to_vec());
        let codewords = voice_codewords(&frame.payload).expect("two Codec 2 frames");
        assert_eq!(codewords[0], payload[..8]);
        assert_eq!(codewords[1], payload[8..]);
    }

    #[test]
    fn decode_stream_frame() {
        // Build a stream frame with the same FEC chain as the transmitter.
        let mut info = vec![false; 144];
        // FN = 1.
        info[15] = true;
        for (i, bit) in info.iter_mut().enumerate().skip(16) {
            *bit = i % 2 == 0;
        }
        let conv = conv_encode(&info);
        let p2: Vec<u8> = (0..12).map(|i| u8::from(i != 11)).collect();
        let punctured = puncture(&conv, &p2);
        assert_eq!(punctured.len(), 272);

        // LICH: four Golay codewords containing a zero counter.
        let mut lich_bits = vec![false; 48];
        lich_bits[40] = false;
        let mut lich = Vec::new();
        for chunk in lich_bits.chunks(12) {
            let mut v = 0u32;
            for &b in chunk {
                v = (v << 1) | u32::from(b);
            }
            let cw = crate::dv::fec::golay24_encode(v);
            for i in (0..24).rev() {
                lich.push((cw >> i) & 1 != 0);
            }
        }
        let mut combined = lich;
        combined.extend_from_slice(&punctured);
        let mut payload = interleave(&combined);
        randomize(&mut payload);

        let dibits = frame_dibits(SYNC_STREAM, &payload);
        // A stream frame is only meaningful after a valid LSF.
        let mut symbols = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x01]);
        symbols.extend(modulate(&dibits));
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("stream"))
            .expect("stream frame not decoded");
        assert!(frame.frame_type.contains("FN=1"));
        assert_eq!(frame.payload.len(), 16);
    }
    #[test]
    fn lsf_state_carries_stream_gating() {
        let lsf = encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x07]);
        let payload: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);
        let stream = encode_stream_frame(1, &payload);

        let fresh = decode(&stream, 4800.0);
        assert!(
            fresh.iter().all(|f| !f.frame_type.starts_with("stream")),
            "stream frames must stay gated without an LSF"
        );

        let mut state = M17State::default();
        let first = decode_with_state(&lsf, 4800.0, &mut state);
        assert!(
            first.iter().any(|f| f.frame_type.starts_with("LSF")),
            "LSF not decoded"
        );
        let carried = decode_with_state(&stream, 4800.0, &mut state);
        let frame = carried
            .iter()
            .find(|f| f.frame_type.starts_with("stream"))
            .expect("stream frame not reported with carried LSF");
        assert_eq!(frame.metadata.source.as_deref(), Some("W1AW"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("N0CALL"));
    }

    #[test]
    fn lich_recovery_carries_across_calls() {
        let lsf = build_lsf("N0CALL", "W1AW", [0x00, 0x03], &[0u8; 14]);
        let mut halves: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for index in 0..6u8 {
            let chunk: [u8; 5] = lsf[usize::from(index) * 5..usize::from(index) * 5 + 5]
                .try_into()
                .unwrap();
            let frame = encode_stream_frame_lich(u16::from(index), index, &chunk, &[0u8; 16]);
            halves[usize::from(index >= 3)].extend(frame);
        }

        let first = decode(&halves[0], 4800.0);
        let second = decode(&halves[1], 4800.0);
        assert!(
            first
                .iter()
                .chain(second.iter())
                .all(|f| !f.frame_type.contains("LSF from LICH")),
            "a fresh decode cannot join chunks from different calls"
        );

        let mut state = M17State::default();
        decode_with_state(&halves[0], 4800.0, &mut state);
        let out = decode_with_state(&halves[1], 4800.0, &mut state);
        let frame = out
            .iter()
            .find(|f| f.frame_type.contains("LSF from LICH"))
            .expect("LSF not recovered with carried LICH chunks");
        assert_eq!(frame.metadata.source.as_deref(), Some("W1AW"));
    }
}
