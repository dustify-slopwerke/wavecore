//! NXDN decoder (4FSK, 4800 symbols/s).
//!
//! An NXDN frame is 384 bits: a 20-bit frame sync word, a 16-bit LICH carrying
//! channel/direction information, a 60-bit SACCH with the RAN and idle data,
//! and two 144-bit FACCH1 slots.  SACCH and FACCH are convolutionally coded
//! with rate-1/2 K=5 puncturing and protected by CRC-6/CRC-12 respectively.
//!
//! The decoder recovers the RAN, channel direction and — when a VCALL is
//! present in the FACCH — the source and destination unit IDs.  On a voice
//! frame (LICH FCT = 1) the two 144-bit slots carry four 72-bit AMBE+2
//! codewords.  On air the 182 frame-body dibits are PN95-scrambled (seed
//! 228 when unencrypted); the decoder tries the descrambled body as well as
//! the unscrambled one used by the synthetic encoders, so
//! [`voice_codewords`] receives clean codewords either way.

use std::collections::BTreeMap;

use crate::bits::pack_bits_msb;
use crate::dv::demod::{bits_at, dibits_from_4fsk, pack_bit_words};
use crate::dv::fec::viterbi_k5_erasures;
use crate::dv::{DvFrame, DvMode};

const FSW_BITS: u32 = 0x0CDF59;
const FSW_LEN: usize = 20;
const FRAME_BITS: usize = 384;
/// Start of the 288 voice bits: after FSW, LICH and SACCH.
const VOICE_OFFSET: usize = FSW_LEN + 16 + 60;
/// Four AMBE+2 frames per NXDN voice frame.
const VOICE_FRAMES: usize = 4;
const AMBE_BITS: usize = 72;

/// Extract the four 72-bit AMBE+2 codewords from a voice frame payload.
///
/// `payload` is the decoded frame as stored in [`DvFrame::payload`]: the
/// PN95 frame-body scrambling has already been removed.  Returns `None`
/// unless the frame has a valid frame sync and a voice LICH (FCT = 1), so
/// data/VCALL frames are not mistaken for speech.
pub fn voice_codewords(payload: &[u8]) -> Option<[[bool; AMBE_BITS]; VOICE_FRAMES]> {
    let bit = |i: usize| -> Option<bool> {
        payload
            .get(i / 8)
            .map(|byte| (byte >> (7 - i % 8)) & 1 != 0)
    };
    let mut fsw = 0u32;
    for i in 0..FSW_LEN {
        fsw = (fsw << 1) | u32::from(bit(i)?);
    }
    if fsw != FSW_BITS {
        return None;
    }
    let lich: Vec<bool> = (FSW_LEN..FSW_LEN + 16).map(bit).collect::<Option<_>>()?;
    let (_, fct, _, _) = decode_lich(&lich)?;
    let mut byte = 0u8;
    for i in 0..8 {
        if lich[2 * i] {
            byte |= 0x80 >> i;
        }
    }
    // Synthetic frames in this crate mark voice with FCT = 1; real NXDN
    // uses the LICH profile table (dsd-neo's 7-bit values with voice
    // slots, e.g. 0x56/0x57).
    if fct != 1 && !VOICE_LICH_PROFILES.contains(&(byte >> 1)) {
        return None;
    }
    let mut out = [[false; AMBE_BITS]; VOICE_FRAMES];
    for (frame, codeword) in out.iter_mut().enumerate() {
        for dibit in 0..36 {
            let position = VOICE_OFFSET + frame * AMBE_BITS + 2 * dibit;
            codeword[2 * dibit] = bit(position)?;
            codeword[2 * dibit + 1] = bit(position + 1)?;
        }
    }
    Some(out)
}

const NXDN_MESSAGE_VCALL: u8 = 0x01;
const NXDN_MESSAGE_TX_REL: u8 = 0x08;
const NXDN_MESSAGE_PROP_FORM: u8 = 0x3F;

/// Persistent NXDN state across windows/frames: the active call's source
/// and Kenwood talker-alias fragments/aliases learned for that source.
#[derive(Clone, Debug, Default)]
pub struct NxdnState {
    alias_fragments: [[u8; 4]; 4],
    alias_seen: u8,
    alias_bound_source: Option<u16>,
    active_source: Option<u16>,
    aliases: BTreeMap<u16, String>,
    unbound_alias: Option<String>,
    arib_segments: [[u8; 6]; 4],
    arib_seen: u8,
    arib_total: u8,
}

impl NxdnState {
    fn note_vcall(&mut self, source: u16) {
        if self.active_source != Some(source) {
            self.active_source = Some(source);
            self.alias_seen = 0;
            self.alias_bound_source = Some(source);
            self.arib_reset();
        }
        if let Some(alias) = self.unbound_alias.take() {
            self.aliases.entry(source).or_insert(alias);
        }
    }

    fn alias_for(&self, source: u16) -> Option<String> {
        self.aliases.get(&source).cloned()
    }

    fn current_alias(&self) -> Option<String> {
        self.active_source.and_then(|source| self.alias_for(source))
    }

    fn alias_fragment(
        &mut self,
        block: u8,
        total: u8,
        fragment: [u8; 4],
    ) -> Option<(String, Option<u16>)> {
        if total != 4 || !(1..=4).contains(&block) {
            self.alias_seen = 0;
            self.alias_fragments = [[0; 4]; 4];
            return None;
        }
        if self.alias_seen != 0 && self.alias_bound_source != self.active_source {
            self.alias_seen = 0;
        }
        if self.alias_seen == 0 {
            self.alias_bound_source = self.active_source;
            self.alias_fragments = [[0; 4]; 4];
        }
        let index = usize::from(block - 1);
        let bit = 1u8 << index;
        if self.alias_seen & bit != 0 && self.alias_fragments[index] != fragment {
            // A conflicting repeat starts a fresh fragment set.
            self.alias_fragments = [[0; 4]; 4];
            self.alias_seen = 0;
            self.alias_bound_source = self.active_source;
        }
        self.alias_fragments[index] = fragment;
        self.alias_seen |= bit;
        if self.alias_seen != 0x0F {
            return None;
        }
        let mut text = String::with_capacity(14);
        for i in 0..14usize {
            let byte = self.alias_fragments[i / 4][i % 4];
            text.push(if (0x20..=0x7E).contains(&byte) {
                byte as char
            } else {
                ' '
            });
        }
        let alias = text.trim_end().to_owned();
        // Completion consumes this cycle; start subsequent fragments from a
        // clean slate so a new alias sharing block 1 cannot re-emit stale
        // blocks immediately.
        self.alias_seen = 0;
        self.alias_fragments = [[0; 4]; 4];
        if alias.is_empty() {
            return None;
        }
        let source = self.alias_bound_source.or(self.active_source);
        if let Some(source) = source {
            self.aliases.insert(source, alias.clone());
        } else {
            self.unbound_alias = Some(alias.clone());
        }
        Some((alias, source))
    }

    fn arib_reset(&mut self) {
        self.arib_segments = [[0; 6]; 4];
        self.arib_seen = 0;
        self.arib_total = 0;
    }

    fn arib_segment(
        &mut self,
        segment: u8,
        total: u8,
        payload: [u8; 6],
    ) -> Option<(String, Option<u16>)> {
        if !(1..=4).contains(&segment) || !(1..=4).contains(&total) || segment > total {
            self.arib_reset();
            return None;
        }
        if segment != 1 && self.arib_seen == 0 {
            self.arib_reset();
            return None;
        }
        if segment == 1 || (self.arib_total != 0 && self.arib_total != total) {
            self.arib_reset();
        }
        self.arib_total = total;
        self.arib_segments[usize::from(segment - 1)] = payload;
        self.arib_seen |= 1u8 << (segment - 1);
        let needed = (1u16 << total) - 1;
        if u16::from(self.arib_seen) & needed != needed {
            return None;
        }
        let mut packed = Vec::with_capacity(usize::from(total) * 6);
        for index in 0..usize::from(total) {
            packed.extend_from_slice(&self.arib_segments[index]);
        }
        let crc_bytes = packed.len() - 4;
        let stored = u32::from_be_bytes(packed[crc_bytes..].try_into().ok()?);
        let calculated = nxdn_crc32_bits(&packed, crc_bytes * 8);
        if stored != calculated {
            self.arib_reset();
            return None;
        }
        let alias = decode_nxdn_alias_text(&packed[..crc_bytes]);
        self.arib_reset();
        if alias.is_empty() {
            return None;
        }
        let source = self.active_source;
        if let Some(source) = source {
            self.aliases.insert(source, alias.clone());
        } else {
            self.unbound_alias = Some(alias.clone());
        }
        Some((alias, source))
    }
}

fn nxdn_crc32_bits(bytes: &[u8], bit_len: usize) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for i in 0..bit_len {
        let bit = u32::from((bytes[i / 8] >> (7 - i % 8)) & 1);
        let feedback = ((crc >> 31) & 1) ^ bit;
        crc <<= 1;
        if feedback != 0 {
            crc ^= 0x04C1_1DB7;
        }
    }
    crc
}

fn decode_nxdn_alias_text(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i] != 0 {
        let byte = bytes[i];
        if (0x20..=0x7E).contains(&byte) {
            out.push(byte as char);
            i += 1;
        } else if (0xA1..=0xDF).contains(&byte) {
            if let Some(ch) = char::from_u32(0xFF61 + u32::from(byte - 0xA1)) {
                out.push(ch);
            }
            i += 1;
        } else {
            let lead = (0x81..=0x9F).contains(&byte) || (0xE0..=0xFC).contains(&byte);
            let has_trail = bytes
                .get(i + 1)
                .is_some_and(|&next| (0x40..=0xFC).contains(&next) && next != 0x7F);
            if lead && has_trail {
                out.push('\u{FFFD}');
                i += 2;
            } else {
                out.push('?');
                i += 1;
            }
        }
    }
    out.trim_end().to_owned()
}

/// NXDN layer-3 message type names (six-bit type, dsd-neo's labels).
const NXDN_MESSAGE_NAMES: [(u8, &str); 45] = [
    (0x00, "CALL_RESP"),
    (0x01, "VCALL"),
    (0x02, "VCALL_REC_REQ"),
    (0x03, "VCALL_IV"),
    (0x04, "VCALL_ASSGN"),
    (0x05, "VCALL_ASSGN_DUP"),
    (0x06, "CALL_CONN_RESP"),
    (0x07, "TX_REL_EX"),
    (0x08, "TX_REL"),
    (0x09, "DCALL_HEADER"),
    (0x0A, "DCALL_REC_REQ"),
    (0x0B, "DCALL_DATA"),
    (0x0C, "DCALL_ACK"),
    (0x0D, "DCALL_ASSGN_DUP"),
    (0x0E, "DCALL_ASSGN"),
    (0x0F, "HEAD_DLY"),
    (0x10, "IDLE"),
    (0x11, "DISC"),
    (0x17, "DST_ID_INFO"),
    (0x18, "SITE_INFO"),
    (0x19, "SRV_INFO"),
    (0x1A, "CCH_INFO"),
    (0x1B, "ADJ_SITE_INFO"),
    (0x1C, "FAIL_STAT_INFO"),
    (0x20, "REG_RESP"),
    (0x22, "REG_C_RESP"),
    (0x23, "REG_COMM"),
    (0x24, "GRP_REG_RESP"),
    (0x28, "AUTH_INQ_REQ"),
    (0x29, "AUTH_INQ_RESP"),
    (0x2A, "AUTH_INQ_REQ2"),
    (0x2B, "AUTH_INQ_RESP2"),
    (0x30, "STAT_INQ_REQ"),
    (0x31, "STAT_INQ_RESP"),
    (0x32, "STAT_REQ"),
    (0x33, "STAT_RESP"),
    (0x34, "REM_CON_REQ"),
    (0x35, "REM_CON_RESP"),
    (0x36, "REM_CON_E_REQ"),
    (0x37, "REM_CON_E_RESP"),
    (0x38, "SDCALL_REQ_HEADER"),
    (0x39, "SDCALL_REQ_DATA"),
    (0x3A, "SDCALL_IV"),
    (0x3B, "SDCALL_RESP"),
    (0x3F, "PROP_FORM"),
];

fn message_name(message_type: u8) -> Option<&'static str> {
    NXDN_MESSAGE_NAMES
        .iter()
        .find(|(kind, _)| *kind == message_type)
        .map(|(_, name)| *name)
}

const SACCH_INTERLEAVE: [usize; 60] = [
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56, 2,
    7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57, 3, 8, 13, 18, 23, 28, 33, 38, 43, 48, 53, 58, 4, 9,
    14, 19, 24, 29, 34, 39, 44, 49, 54, 59,
];
const SACCH_PUNCTURE: [usize; 12] = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71];

const FACCH_INTERLEAVE: [usize; 144] = [
    0, 9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135, 1, 10, 19, 28, 37, 46, 55,
    64, 73, 82, 91, 100, 109, 118, 127, 136, 2, 11, 20, 29, 38, 47, 56, 65, 74, 83, 92, 101, 110,
    119, 128, 137, 3, 12, 21, 30, 39, 48, 57, 66, 75, 84, 93, 102, 111, 120, 129, 138, 4, 13, 22,
    31, 40, 49, 58, 67, 76, 85, 94, 103, 112, 121, 130, 139, 5, 14, 23, 32, 41, 50, 59, 68, 77, 86,
    95, 104, 113, 122, 131, 140, 6, 15, 24, 33, 42, 51, 60, 69, 78, 87, 96, 105, 114, 123, 132,
    141, 7, 16, 25, 34, 43, 52, 61, 70, 79, 88, 97, 106, 115, 124, 133, 142, 8, 17, 26, 35, 44, 53,
    62, 71, 80, 89, 98, 107, 116, 125, 134, 143,
];

fn facch_puncture() -> Vec<usize> {
    (0..48).map(|i| 1 + 4 * i).collect()
}

/// Decode NXDN from 4800-symbol/s 4FSK symbols.
pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    let mut state = NxdnState::default();
    decode_with_state(symbols, symbol_rate, &mut state)
}

/// Decode with caller-owned state so talker-alias fragments and the active
/// call's source/alias survive across windows.
pub fn decode_with_state(symbols: &[f32], symbol_rate: f64, state: &mut NxdnState) -> Vec<DvFrame> {
    if symbols.len() < 60 {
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
    state: &mut NxdnState,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_dibits(dibits, symbol_rate, false, state, &mut out);
    decode_dibits(inverted_dibits, symbol_rate, true, state, &mut out);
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

/// Conventional (unencrypted) NXDN PN95 seed.
const DEFAULT_SCRAMBLE_SEED: u16 = 228;

/// Seven-bit LICH profiles that carry voice slots (dsd-neo's table).
const VOICE_LICH_PROFILES: [u8; 18] = [
    0x32, 0x33, 0x52, 0x53, 0x34, 0x35, 0x54, 0x55, 0x36, 0x37, 0x56, 0x57, 0x46, 0x76, 0x77, 0x75,
    0x72, 0x73,
];

/// Descramble the 182 dibits that follow an NXDN frame sync.
///
/// NXDN applies an PN95 LFSR to the frame body: the LFSR's low bit selects
/// dibits whose sign bit is inverted.  Seed 228 is the conventional
/// unencrypted seed; its sequence is the same one DSD calls `nxdnpr` for
/// the voice slots.
fn descramble_pn95(dibits: &mut [u8], seed: u16) {
    for (dibit, flip) in dibits.iter_mut().zip(pn95_mask(seed, 182)) {
        if flip {
            *dibit ^= 2;
        }
    }
}

/// PN95 flip mask: `true` where the LFSR inverts the dibit's sign bit.
fn pn95_mask(seed: u16, len: usize) -> Vec<bool> {
    let seed = match seed {
        0 => DEFAULT_SCRAMBLE_SEED,
        seed if seed > 0x1FF => 0x1FF,
        seed => seed,
    };
    let mut lfsr = seed;
    (0..len)
        .map(|_| {
            let flip = lfsr & 1 != 0;
            let bit = ((lfsr >> 4) ^ lfsr) & 1;
            lfsr = (lfsr >> 1) | (bit << 8);
            flip
        })
        .collect()
}

fn decode_dibits(
    dibits: &[u8],
    symbol_rate: f64,
    inverted: bool,
    state: &mut NxdnState,
    out: &mut Vec<DvFrame>,
) {
    let bits = dibit_bits(dibits);
    let packed = pack_bit_words(&bits);
    let mut pos = 0usize;

    while pos + FRAME_BITS <= bits.len() {
        if pos % 2 != 0 || bits_at(&packed, pos, FSW_LEN) as u32 != FSW_BITS {
            pos += 1;
            continue;
        }
        // The frame sync is not scrambled.  On air the 182 dibits behind it
        // are PN95-scrambled; the synthetic encoders in this crate write an
        // unscrambled body, so try both readings.
        let start = pos / 2;
        let frame_dibits = &dibits[start..start + FRAME_BITS / 2];
        let mut descrambled = frame_dibits.to_vec();
        descramble_pn95(&mut descrambled[FSW_LEN / 2..], DEFAULT_SCRAMBLE_SEED);
        // Prefer the on-air (descrambled) reading; fall back to the
        // unscrambled body used by the synthetic encoders.
        let mut decoded = decode_frame(&descrambled, pos, symbol_rate, inverted, state, out);
        if !decoded {
            decoded = decode_frame(frame_dibits, pos, symbol_rate, inverted, state, out);
        }
        pos += if decoded { FRAME_BITS } else { 1 };
    }
}

/// Decode one 384-bit frame whose sync starts at frame bit 0.  Returns
/// whether a CRC-confirmed frame was emitted.
fn decode_frame(
    frame_dibits: &[u8],
    pos: usize,
    symbol_rate: f64,
    inverted: bool,
    state: &mut NxdnState,
    out: &mut Vec<DvFrame>,
) -> bool {
    let bits = dibit_bits(frame_dibits);
    let frame_bits = &bits[..FRAME_BITS];

    let lich = decode_lich(&frame_bits[FSW_LEN..FSW_LEN + 16]);
    let direction = lich.map(|(_, _, _, direction)| direction).unwrap_or(0);
    // The 60-bit field is either a SACCH (CRC-6) or an SCCH (CRC-7); the
    // LICH's profile does not map cleanly onto that choice in real
    // captures, so let the CRCs decide.
    let mut sacch = decode_sacch(frame_bits, FSW_LEN + 16);
    let mut scch = decode_scch(frame_bits, FSW_LEN + 16, direction);
    // Both interpretations share the same 60-bit field, and the SACCH idle
    // pattern can occasionally satisfy the SCCH CRC (and vice versa).  When
    // both pass, use the LICH's voice/data hint to keep only the intended one.
    if sacch.is_some() && scch.is_some() {
        let voice_hint = lich.is_some_and(|(rfct, fct, option, direction)| {
            let profile = (rfct << 5) | (fct << 3) | (option << 1) | direction;
            fct == 1 || VOICE_LICH_PROFILES.contains(&profile)
        });
        if voice_hint {
            scch = None;
        } else {
            sacch = None;
        }
    }
    let mut layer3 = decode_facch(frame_bits, FSW_LEN + 16 + 60, state);
    if layer3.is_none() {
        layer3 = decode_facch(frame_bits, FSW_LEN + 16 + 60 + 144, state);
    }
    // A 20-bit frame sync alone is far too weak to trust.  Require a
    // valid LICH and at least one CRC-protected block before reporting.
    if lich.is_none() || (sacch.is_none() && layer3.is_none() && scch.is_none()) {
        return false;
    }

    let voice_lich = lich.is_some_and(|(rfct, fct, option, direction)| {
        let profile = (rfct << 5) | (fct << 3) | (option << 1) | direction;
        fct == 1 || VOICE_LICH_PROFILES.contains(&profile)
    });
    let base = if voice_lich { "voice" } else { "data" };
    // `pos` counts bits; each 4FSK symbol carries two of them.
    let mut frame = DvFrame::new(
        DvMode::Nxdn,
        pos as f64 / (2.0 * symbol_rate),
        base.to_string(),
    );
    frame.inverted = inverted;
    frame.payload = pack_bits_msb(frame_bits);

    if let Some((rfct, fct, option, direction)) = lich {
        frame.frame_type = format!("{base} RFCT={rfct} FCT={fct} option={option} dir={direction}");
    }
    if let Some((ran, structure)) = sacch {
        frame.metadata.ran = Some(ran);
        frame
            .frame_type
            .push_str(&format!(" RAN={ran} struct={structure}"));
    }
    if let Some(scch) = scch {
        // Structure codes 00..11 are INFO4, INFO3, INFO2 and INFO1.
        let name = ["INFO4", "INFO3", "INFO2", "INFO1"][usize::from(scch.structure & 0x03)];
        if scch.structure == 3 {
            frame.frame_type = format!(
                "data SCCH {:02X?} {name} call_opt=0x{:X} cipher={} key={} f1={} f2={} dir={direction}",
                scch.payload, scch.call_option, scch.cipher, scch.key_id, scch.field1, scch.field2
            );
        } else {
            frame.frame_type = format!(
                "data SCCH {:02X?} {name} id={} f1={} f2={} dir={direction}",
                scch.payload, scch.id, scch.field1, scch.field2
            );
        }
        if let Some(problem) = scch.problem {
            frame
                .frame_type
                .push_str(&format!(" reserved=\"{problem}\""));
        }
    }
    if let Some(info) = layer3.take() {
        match info {
            Layer3::VoiceCall {
                src,
                dst,
                group,
                call_type,
                emergency,
                inter_system,
                priority,
                voice_option,
                cipher,
                key,
            } => {
                frame.metadata.source_id = Some(u32::from(src));
                frame.metadata.destination_id = Some(u32::from(dst));
                if group {
                    frame.metadata.talkgroup = Some(u32::from(dst));
                }
                frame.metadata.emergency = Some(emergency);
                frame.metadata.encrypted = Some(cipher != 0);
                frame.frame_type = format!(
                    "VCALL src={src} dst={dst} call={} opt=0x{voice_option:02X}",
                    vcall_type_name(call_type)
                );
                if voice_option & 0x10 != 0 {
                    frame.frame_type.push_str(" duplex");
                }
                if emergency {
                    frame.frame_type.push_str(" emergency");
                }
                if inter_system {
                    frame.frame_type.push_str(" inter-system");
                }
                if priority {
                    frame.frame_type.push_str(" priority");
                }
                if cipher != 0 {
                    frame
                        .frame_type
                        .push_str(&format!(" cipher={} key={key}", cipher_name(cipher)));
                }
                if let Some(alias) = state.alias_for(src) {
                    frame.metadata.source_alias = Some(alias);
                }
            }
            Layer3::Release {
                message_type,
                src,
                dst,
                call_type,
                cipher,
                key,
            } => {
                frame.metadata.encrypted = Some(cipher != 0);
                if src != 0 {
                    frame.metadata.source_id = Some(u32::from(src));
                }
                if dst != 0 {
                    frame.metadata.destination_id = Some(u32::from(dst));
                }
                let label = match message_type {
                    0x07 => "TX_RELEASE_EX",
                    0x11 => "DISCONNECT",
                    _ => "TX_RELEASE",
                };
                frame.frame_type = label.to_string();
                if call_type != 0 || cipher != 0 || src != 0 || dst != 0 {
                    frame
                        .frame_type
                        .push_str(&format!(" call={}", vcall_type_name(call_type)));
                    if src != 0 || dst != 0 {
                        frame.frame_type.push_str(&format!(" src={src} dst={dst}"));
                    }
                    if cipher != 0 {
                        frame
                            .frame_type
                            .push_str(&format!(" cipher={} key={key}", cipher_name(cipher)));
                    }
                }
            }
            Layer3::Alias {
                block,
                total,
                alias,
                source,
                fragment,
            } => {
                let mut label = format!("PROP_FORM ALIAS block={block}/{total}");
                if let Some(alias) = &alias {
                    label.push_str(&format!(" alias={alias}"));
                    frame.metadata.source_alias = Some(alias.clone());
                    if let Some(source) = source {
                        frame.metadata.source_id = Some(u32::from(source));
                    }
                } else {
                    label.push_str(&format!(
                        " data={:02X}{:02X}{:02X}{:02X}",
                        fragment[0], fragment[1], fragment[2], fragment[3]
                    ));
                }
                frame.frame_type = label;
            }
            Layer3::AribAlias {
                segment,
                total,
                alias,
                source,
                payload,
            } => {
                let mut label = format!("ARIB ALIAS seg={segment}/{total}");
                if let Some(alias) = &alias {
                    label.push_str(&format!(" alias={alias}"));
                    frame.metadata.source_alias = Some(alias.clone());
                    if let Some(source) = source {
                        frame.metadata.source_id = Some(u32::from(source));
                    }
                } else {
                    label.push_str(&format!(
                        " data={:02X}{:02X}{:02X}{:02X}{:02X}{:02X}",
                        payload[0], payload[1], payload[2], payload[3], payload[4], payload[5]
                    ));
                }
                frame.frame_type = label;
            }
            Layer3::Message { message_type } => {
                frame.frame_type = match message_name(message_type) {
                    Some(name) => name.to_string(),
                    None => format!("MSG_0x{message_type:02X}"),
                };
            }
        }
    } else if let Some(alias) = state.current_alias() {
        frame.metadata.source_alias = Some(alias);
    }
    out.push(frame);
    true
}

fn decode_lich(bits: &[bool]) -> Option<(u8, u8, u8, u8)> {
    if bits.len() < 16 {
        return None;
    }
    // Only the first bit of each LICH dibit carries the 8-bit LICH value;
    // the second bits are not a constant or a simple parity in real NXDN.
    let mut byte = 0u8;
    for i in 0..8 {
        if *bits.get(2 * i)? {
            byte |= 0x80 >> i;
        }
    }
    let rfct = (byte >> 6) & 3;
    let fct = (byte >> 4) & 3;
    let option = (byte >> 2) & 3;
    let direction = (byte >> 1) & 1;
    Some((rfct, fct, option, direction))
}

fn deinterleave_with(bits: &[bool], offset: usize, table: &[usize]) -> Option<Vec<bool>> {
    table
        .iter()
        .map(|&n| bits.get(offset + n).copied())
        .collect()
}

fn depuncture(bits: &[bool], puncture: &[usize], trailing_zeros: usize) -> Vec<Option<bool>> {
    let mut out = Vec::with_capacity(bits.len() + puncture.len() + trailing_zeros);
    let mut src = bits.iter().copied();
    let mut p = 0usize;
    for i in 0..(bits.len() + puncture.len()) {
        if p < puncture.len() && i == puncture[p] {
            out.push(None);
            p += 1;
        } else {
            match src.next() {
                Some(b) => out.push(Some(b)),
                None => out.push(None),
            }
        }
    }
    for _ in 0..trailing_zeros {
        out.push(Some(false));
    }
    out
}

fn decode_sacch(frame: &[bool], offset: usize) -> Option<(u8, u8)> {
    let de = deinterleave_with(frame, offset, &SACCH_INTERLEAVE)?;
    let dep = depuncture(&de, &SACCH_PUNCTURE, 8);
    let decoded = viterbi_k5_erasures(&dep, 36, 0x19, 0x17);
    if decoded.len() < 36 {
        return None;
    }
    if !check_crc6(&decoded, 26) {
        return None;
    }
    let structure = (0..2).fold(0u8, |acc, i| (acc << 1) | u8::from(decoded[i]));
    let ran = (2..8).fold(0u8, |acc, i| (acc << 1) | u8::from(decoded[i]));
    Some((ran, structure))
}

/// CRC-7 used by the NXDN SCCH (same 7-bit LFSR as DSD's `crc7_scch`).
fn crc7_scch(bits: &[bool], length: usize) -> u8 {
    let mut state = [1u8; 7];
    for &bit in bits.iter().take(length) {
        let feedback = u8::from(bit) ^ state[0];
        state[0] = state[1];
        state[1] = state[2];
        state[2] = state[3];
        state[3] = feedback ^ state[4];
        state[4] = state[5];
        state[5] = state[6];
        state[6] = feedback;
    }
    state.iter().fold(0u8, |acc, &bit| (acc << 1) | (bit & 1))
}

fn pack_bits_msb_4(bits: &[bool]) -> [u8; 4] {
    let mut out = [0u8; 4];
    for (index, &bit) in bits.iter().take(32).enumerate() {
        out[index / 8] |= u8::from(bit) << (7 - index % 8);
    }
    out
}

struct Scch {
    payload: [u8; 4],
    /// Structure field (INFO1..INFO4).
    structure: u8,
    /// Repeater/Free-Repeater-1 or Site-Type field.
    field1: u8,
    /// Prefix/Free-Repeater-2 or Site-Code field.
    field2: u8,
    /// Unit/group/site ID (INFO4/3/2).
    id: u16,
    /// INFO1: 3-bit Call Option (bits 13-15).
    call_option: u8,
    /// INFO1: 2-bit Cipher Type (bits 16-17).
    cipher: u8,
    /// INFO1: 6-bit Key ID (bits 18-23).
    key_id: u8,
    /// Reserved-value violation, when the content is not defined by the
    /// standard (dsd-neo's `nxdn_scch_content_problem`).
    problem: Option<&'static str>,
}

fn scch_field(bits: &[bool], start: usize, len: usize) -> u16 {
    bits[start..start + len]
        .iter()
        .fold(0u16, |acc, &bit| (acc << 1) | u16::from(bit))
}

fn scch_status_id(id: u16) -> bool {
    id == 2041 || (2044..=2046).contains(&id)
}

/// Reserved-value check for a 25-bit SCCH (`direction`: 1 = outbound).
fn scch_content_problem(bits: &[bool], direction: u8) -> Option<&'static str> {
    let sf = scch_field(bits, 0, 2) as u8;
    let id = scch_field(bits, 13, 11);
    let prefix = scch_field(bits, 8, 5) as u8;
    let repeater = scch_field(bits, 3, 5) as u8;

    if sf == 3 {
        if direction != 1 {
            if repeater == 0 || repeater == 31 {
                return Some("Repeater in Use not a repeater");
            }
            if scch_field(bits, 8, 5) != 31 {
                return Some("Pass Character not 31");
            }
        } else if repeater == 31 {
            return Some("Free Repeater 1 reserved");
        } else if scch_field(bits, 8, 5) == 31 {
            return Some("Free Repeater 2 reserved");
        }
        return None;
    }
    if sf != 1 && scch_status_id(id) {
        if direction != 1 {
            return Some("status ID inbound");
        }
        if id == 2041 {
            if scch_field(bits, 3, 2) == 0 {
                return Some("Site Type reserved");
            }
            let site = u16::from(scch_field(bits, 5, 8));
            if site == 0 || site > 250 {
                return Some("Site Code reserved");
            }
        } else if id == 2044 && (scch_field(bits, 3, 5) == 31 || scch_field(bits, 8, 5) == 31) {
            return Some("Free Repeater reserved");
        }
    }
    if (2001..=2040).contains(&id) {
        return Some("ID reserved");
    }
    if (id == 2042 || id == 2043) && prefix != 0 {
        return Some("special ID under a nonzero prefix");
    }
    if sf == 1 && (scch_status_id(id) || id == 2047) {
        return Some("ID not a sender");
    }
    if sf == 1 && direction == 1 && scch_field(bits, 3, 5) == 31 {
        return Some("Free Repeater 1 reserved");
    }
    if direction != 1 && (repeater == 0 || (sf == 1 && repeater == 31)) {
        return Some("Repeater in Use not a repeater");
    }
    if prefix == 31 {
        return Some("Prefix 31 reserved");
    }
    None
}

fn decode_scch(frame: &[bool], offset: usize, direction: u8) -> Option<Scch> {
    let de = deinterleave_with(frame, offset, &SACCH_INTERLEAVE)?;
    let dep = depuncture(&de, &SACCH_PUNCTURE, 8);
    let decoded = viterbi_k5_erasures(&dep, 36, 0x19, 0x17);
    if decoded.len() < 36 {
        return None;
    }
    let check = decoded[25..32]
        .iter()
        .fold(0u8, |acc, &bit| (acc << 1) | u8::from(bit));
    if crc7_scch(&decoded, 25) != check {
        return None;
    }
    Some(Scch {
        payload: pack_bits_msb_4(&decoded),
        structure: scch_field(&decoded, 0, 2) as u8,
        field1: scch_field(&decoded, 3, 5) as u8,
        field2: scch_field(&decoded, 8, 5) as u8,
        id: scch_field(&decoded, 13, 11),
        call_option: scch_field(&decoded, 13, 3) as u8,
        cipher: scch_field(&decoded, 16, 2) as u8,
        key_id: scch_field(&decoded, 18, 6) as u8,
        problem: scch_content_problem(&decoded, direction),
    })
}

enum Layer3 {
    Alias {
        block: u8,
        total: u8,
        alias: Option<String>,
        source: Option<u16>,
        fragment: [u8; 4],
    },
    AribAlias {
        segment: u8,
        total: u8,
        alias: Option<String>,
        source: Option<u16>,
        payload: [u8; 6],
    },
    VoiceCall {
        src: u16,
        dst: u16,
        group: bool,
        call_type: u8,
        emergency: bool,
        inter_system: bool,
        priority: bool,
        voice_option: u8,
        cipher: u8,
        key: u8,
    },
    Release {
        message_type: u8,
        src: u16,
        dst: u16,
        call_type: u8,
        cipher: u8,
        key: u8,
    },
    Message {
        message_type: u8,
    },
}

/// NXDN VCALL call-type names (TS 1-A Table 6.5-8).
fn vcall_type_name(call_type: u8) -> &'static str {
    match call_type & 0x07 {
        0 => "BROADCAST",
        1 => "GROUP",
        2 => "IDLE",
        3 => "SESSION",
        4 => "PRIVATE",
        5 => "RESERVED",
        6 => "PSTN",
        7 => "PSTN_SPEED_DIAL",
        _ => "UNKNOWN",
    }
}

/// NXDN VCALL cipher names.
fn cipher_name(cipher: u8) -> &'static str {
    match cipher & 0x03 {
        1 => "scrambler",
        2 => "DES",
        3 => "AES",
        _ => "none",
    }
}

fn decode_facch(frame: &[bool], offset: usize, state: &mut NxdnState) -> Option<Layer3> {
    if offset + 144 > frame.len() {
        return None;
    }
    let de = deinterleave_with(frame, offset, &FACCH_INTERLEAVE)?;
    let puncture = facch_puncture();
    let dep = depuncture(&de, &puncture, 8);
    let decoded = viterbi_k5_erasures(&dep, 96, 0x19, 0x17);
    if decoded.len() < 96 {
        return None;
    }
    if !check_crc12(&decoded, 80) {
        return None;
    }
    let data = pack_bits_msb(&decoded[..80]);
    if data[0] == 0xE7 {
        let segment = data[2] >> 4;
        let total = data[2] & 0x0F;
        let payload = [data[3], data[4], data[5], data[6], data[7], data[8]];
        let (alias, source) = match state.arib_segment(segment, total, payload) {
            Some((alias, source)) => (Some(alias), source),
            None => (None, None),
        };
        return Some(Layer3::AribAlias {
            segment,
            total,
            alias,
            source,
            payload,
        });
    }
    let message_type = data[0] & 0x3F;
    match message_type {
        NXDN_MESSAGE_VCALL => {
            let src = (u16::from(data[3]) << 8) | u16::from(data[4]);
            let dst = (u16::from(data[5]) << 8) | u16::from(data[6]);
            let cc = data[1];
            let call_type = data[2] >> 5;
            state.note_vcall(src);
            Some(Layer3::VoiceCall {
                src,
                dst,
                group: matches!(call_type, 0 | 1),
                call_type,
                emergency: cc & 0x80 != 0,
                inter_system: cc & 0x40 != 0,
                priority: cc & 0x20 != 0,
                voice_option: data[2] & 0x1F,
                cipher: data[7] >> 6,
                key: data[7] & 0x3F,
            })
        }
        // Release and disconnect messages carry the same body fields as a
        // voice call (dsd-neo parses them with NXDN_decode_VCALL).
        0x07 | NXDN_MESSAGE_TX_REL | 0x11 => Some(Layer3::Release {
            message_type,
            src: (u16::from(data[3]) << 8) | u16::from(data[4]),
            dst: (u16::from(data[5]) << 8) | u16::from(data[6]),
            call_type: data[2] >> 5,
            cipher: data[7] >> 6,
            key: data[7] & 0x3F,
        }),
        NXDN_MESSAGE_PROP_FORM if data[1] == 0x68 && data[2] == 0x82 && data[3] == 0x04 => {
            let block = data[4] >> 4;
            let total = data[4] & 0x0F;
            let fragment = [data[5], data[6], data[7], data[8]];
            let (alias, source) = match state.alias_fragment(block, total, fragment) {
                Some((alias, source)) => (Some(alias), source),
                None => (None, None),
            };
            Some(Layer3::Alias {
                block,
                total,
                alias,
                source,
                fragment,
            })
        }
        // Every other CRC-valid message is still reported by type; only the
        // VCALL layout has verified address fields.
        _ => Some(Layer3::Message { message_type }),
    }
}

fn create_crc6(bits: &[bool], length: usize) -> u8 {
    let mut crc: u8 = 0x3F;
    for &bit in bits.iter().take(length) {
        let high = crc & 0x20 != 0;
        crc <<= 1;
        if bit ^ high {
            crc ^= 0x27;
        }
    }
    crc & 0x3F
}

fn check_crc6(bits: &[bool], length: usize) -> bool {
    let crc = create_crc6(bits, length);
    let mut stored = 0u8;
    for i in 2..8 {
        if *bits.get(length + i - 2).unwrap_or(&false) {
            stored |= 0x80 >> i;
        }
    }
    crc == stored
}

fn create_crc12(bits: &[bool], length: usize) -> u16 {
    let mut crc: u16 = 0x0FFF;
    for &bit in bits.iter().take(length) {
        let high = crc & 0x0800 != 0;
        crc <<= 1;
        if bit ^ high {
            crc ^= 0x080F;
        }
    }
    crc & 0x0FFF
}

fn check_crc12(bits: &[bool], length: usize) -> bool {
    let crc = create_crc12(bits, length);
    let stored: u16 = bits[length..length + 12]
        .iter()
        .fold(0u16, |acc, &b| (acc << 1) | u16::from(b));
    crc == stored
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

fn conv_encode(info: &[bool]) -> Vec<bool> {
    let mut d1 = 0u32;
    let mut d2 = 0u32;
    let mut d3 = 0u32;
    let mut d4 = 0u32;
    let mut out = Vec::new();
    // The caller's information block already ends with the four zero tail
    // bits (26+6+4 for SACCH, 80+12+4 for FACCH); encoding exactly `info`
    // matches the transmitted 72/192-bit code.
    for &bit in info.iter() {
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

fn write_crc6(bits: &mut [bool], length: usize) {
    let crc = create_crc6(bits, length);
    for i in 2..8 {
        bits[length + i - 2] = (crc & (0x80 >> i)) != 0;
    }
}

fn write_crc12(bits: &mut [bool], length: usize) {
    let crc = create_crc12(bits, length);
    for i in 0..12 {
        bits[length + i] = (crc >> (11 - i)) & 1 != 0;
    }
}

fn encode_sacch(ran: u8, structure: u8, data: &[bool; 18]) -> Vec<bool> {
    let mut info = vec![false; 36];
    // SACCH byte 0 is structure in its top two bits and RAN in the low six
    // (MMDVM `setStructure`/`setRAN`), so the bits are structure then RAN.
    for i in 0..2 {
        info[i] = (structure >> (1 - i)) & 1 != 0;
    }
    for i in 0..6 {
        info[2 + i] = (ran >> (5 - i)) & 1 != 0;
    }
    info[8..26].copy_from_slice(data);
    write_crc6(&mut info, 26);
    let encoded = conv_encode(&info);

    let puncture = SACCH_PUNCTURE;
    let mut punctured = Vec::new();
    for (i, &bit) in encoded.iter().enumerate() {
        if !puncture.contains(&i) {
            punctured.push(bit);
        }
    }
    // Interleave into 60 positions.
    let mut out = vec![false; 60];
    for (i, &n) in SACCH_INTERLEAVE.iter().enumerate() {
        out[n] = punctured[i];
    }
    out
}

#[cfg(test)]
fn encode_facch_message(src: u16, dst: u16, group: bool, message_type: u8) -> Vec<bool> {
    encode_facch_fields(src, dst, group, message_type, false, 0, 0)
}

#[allow(clippy::too_many_arguments)]
fn encode_facch_fields(
    src: u16,
    dst: u16,
    group: bool,
    message_type: u8,
    emergency: bool,
    cipher: u8,
    key: u8,
) -> Vec<bool> {
    let mut info = vec![false; 96];
    // Byte 0 carries the six-bit message type, most significant bit first.
    for i in 0..8 {
        info[i] = (message_type >> (7 - i)) & 1 != 0;
    }
    // Byte 1 bit 7 is the emergency flag.
    info[8] = emergency;
    // Byte 2 bits 7..5 carry the 3-bit call type: 0 broadcast, 1 group,
    // 4 private, 6/7 PSTN.
    let call_type = if matches!(message_type, NXDN_MESSAGE_VCALL | 0x07 | 0x08 | 0x11) {
        if group { 1 } else { 4 }
    } else {
        0
    };
    for i in 0..3 {
        info[16 + i] = (call_type >> (2 - i)) & 1 != 0;
    }
    // Source and destination are 16-bit IDs in bytes 3/4 and 5/6.
    for i in 0..16 {
        info[24 + i] = (src >> (15 - i)) & 1 != 0;
        info[40 + i] = (dst >> (15 - i)) & 1 != 0;
    }
    // Byte 7: 2-bit cipher type then 6-bit key ID.
    for i in 0..2 {
        info[56 + i] = (cipher >> (1 - i)) & 1 != 0;
    }
    for i in 0..6 {
        info[58 + i] = (key >> (5 - i)) & 1 != 0;
    }
    encode_facch_info(info)
}

/// CRC-12, convolutional encode, puncture and interleave a 96-bit FACCH.
fn encode_facch_info(mut info: Vec<bool>) -> Vec<bool> {
    write_crc12(&mut info, 80);
    let encoded = conv_encode(&info);

    let puncture = facch_puncture();
    let mut punctured = Vec::new();
    for (i, &bit) in encoded.iter().enumerate() {
        if !puncture.contains(&i) {
            punctured.push(bit);
        }
    }
    let mut out = vec![false; 144];
    for (i, &n) in FACCH_INTERLEAVE.iter().enumerate() {
        out[n] = punctured[i];
    }
    out
}

/// Build a complete NXDN VCALL frame for the given source/destination IDs.
pub fn encode_vcall_frame(src: u16, dst: u16, ran: u8, group: bool) -> Vec<f32> {
    encode_vcall_frame_fields(src, dst, ran, group, false, 0, 0)
}

/// Build an NXDN VCALL frame with explicit emergency/cipher fields.
#[allow(clippy::too_many_arguments)]
pub fn encode_vcall_frame_fields(
    src: u16,
    dst: u16,
    ran: u8,
    group: bool,
    emergency: bool,
    cipher: u8,
    key: u8,
) -> Vec<f32> {
    let facch = encode_facch_fields(src, dst, group, NXDN_MESSAGE_VCALL, emergency, cipher, key);
    encode_frame_with_facch(ran, &facch)
}

/// Assemble a complete 384-bit NXDN frame around a prepared FACCH.
fn encode_frame_with_facch(ran: u8, facch: &[bool]) -> Vec<f32> {
    let mut bits = vec![false; FRAME_BITS];
    for i in 0..FSW_LEN {
        bits[i] = (FSW_BITS >> (FSW_LEN - 1 - i)) & 1 != 0;
    }

    // LICH: direction outbound, FCT voice, parity.
    let mut lich = 0u8;
    lich |= 1 << 4; // FCT = 1 (voice)
    if matches!(lich & 0xF0, 0x80 | 0xB0) {
        lich |= 1;
    }
    for i in 0..8 {
        bits[FSW_LEN + 2 * i] = (lich >> (7 - i)) & 1 != 0;
        bits[FSW_LEN + 2 * i + 1] = true;
    }

    let sacch = encode_sacch(ran, 0, &[false; 18]);
    bits[FSW_LEN + 16..FSW_LEN + 16 + 60].copy_from_slice(&sacch);

    bits[FSW_LEN + 16 + 60..FSW_LEN + 16 + 60 + 144].copy_from_slice(facch);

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

#[cfg(test)]
mod tests {
    use super::*;

    fn payload_with_voice(codewords: &[[bool; AMBE_BITS]; VOICE_FRAMES]) -> [u8; 48] {
        let mut bits = vec![false; FRAME_BITS];
        for i in 0..FSW_LEN {
            bits[i] = (FSW_BITS >> (FSW_LEN - 1 - i)) & 1 != 0;
        }
        // LICH with FCT = 1 (voice).
        let lich = 0x10u8;
        for i in 0..8 {
            bits[FSW_LEN + 2 * i] = (lich >> (7 - i)) & 1 != 0;
            bits[FSW_LEN + 2 * i + 1] = true;
        }
        for (frame, codeword) in codewords.iter().enumerate() {
            for dibit in 0..36 {
                let position = VOICE_OFFSET + frame * AMBE_BITS + 2 * dibit;
                bits[position] = codeword[2 * dibit];
                bits[position + 1] = codeword[2 * dibit + 1];
            }
        }
        pack_bits_msb(&bits).try_into().unwrap()
    }

    fn bits_string(bits: &[bool]) -> String {
        bits.iter().map(|&b| if b { '1' } else { '0' }).collect()
    }

    #[test]
    fn encoded_fields_match_the_mmdvm_reference() {
        // Reference bitstreams generated from MMDVM-Host's CNXDNSACCH /
        // CNXDNFACCH1 encoders (same interleave, puncture and tail rules).
        let data: [bool; 18] = std::array::from_fn(|i| i % 2 == 0);
        assert_eq!(
            bits_string(&encode_sacch(23, 0, &data)),
            "000110010100110000110110111111110100011010100111000100001110"
        );
        // The pinned FACCH vector predates the call-type field fix; rebuild
        // its 96-bit input (VCALL, call type 0) to keep validating the
        // transport (CRC-12/convolution/puncture/interleave) unchanged.
        let mut info = vec![false; 96];
        info[7] = true; // message type 0x01 (VCALL)
        for i in 0..16 {
            info[24 + i] = (1234u16 >> (15 - i)) & 1 != 0;
            info[40 + i] = (5678u16 >> (15 - i)) & 1 != 0;
        }
        assert_eq!(
            bits_string(&encode_facch_info(info)),
            "010010001010010001000101001000010001000000001000000000000011001000111001000010001000000001100110001101000001001000010000110011100010000101100000"
        );
    }

    fn encode_scch_field(payload: &[bool; 25], bad_crc: bool) -> Vec<bool> {
        let mut info = vec![false; 36];
        info[..25].copy_from_slice(payload);
        let mut crc = crc7_scch(&info, 25);
        if bad_crc {
            crc ^= 0x55;
        }
        for i in 0..7 {
            info[25 + i] = (crc >> (6 - i)) & 1 != 0;
        }
        let encoded = conv_encode(&info);
        let puncture = SACCH_PUNCTURE;
        let punctured: Vec<bool> = encoded
            .iter()
            .enumerate()
            .filter(|(i, _)| !puncture.contains(i))
            .map(|(_, &bit)| bit)
            .collect();
        let mut out = vec![false; 60];
        for (i, &n) in SACCH_INTERLEAVE.iter().enumerate() {
            out[n] = punctured[i];
        }
        out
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

    fn control_frame(scch: &[bool], nac_lich: u8) -> Vec<f32> {
        let mut bits = vec![false; FRAME_BITS];
        for i in 0..FSW_LEN {
            bits[i] = (FSW_BITS >> (FSW_LEN - 1 - i)) & 1 != 0;
        }
        for i in 0..8 {
            bits[FSW_LEN + 2 * i] = (nac_lich >> (7 - i)) & 1 != 0;
            bits[FSW_LEN + 2 * i + 1] = true;
        }
        bits[FSW_LEN + 16..FSW_LEN + 16 + 60].copy_from_slice(&scch[..60]);
        bits_to_symbols(&bits)
    }

    #[test]
    fn sacch_carries_structure_then_ran() {
        // MMDVM packs structure in byte 0's top two bits and RAN in the low
        // six; the encoded field must decode back to the same pair.
        let field = encode_sacch(0x2A, 0x3, &[false; 18]);
        assert_eq!(decode_sacch(&field, 0), Some((0x2A, 0x3)));
    }

    #[test]
    fn tx_release_does_not_invent_addresses() {
        let mut bits = vec![false; FRAME_BITS];
        for i in 0..FSW_LEN {
            bits[i] = (FSW_BITS >> (FSW_LEN - 1 - i)) & 1 != 0;
        }
        let lich = 0x10u8; // FCT = 1 (voice frame, SACCH present)
        for i in 0..8 {
            bits[FSW_LEN + 2 * i] = (lich >> (7 - i)) & 1 != 0;
            bits[FSW_LEN + 2 * i + 1] = true;
        }
        let sacch = encode_sacch(0, 0, &[false; 18]);
        bits[FSW_LEN + 16..FSW_LEN + 16 + 60].copy_from_slice(&sacch);
        let facch = encode_facch_message(0, 0, true, NXDN_MESSAGE_TX_REL);
        bits[FSW_LEN + 16 + 60..FSW_LEN + 16 + 60 + 144].copy_from_slice(&facch);

        let frames = decode(&bits_to_symbols(&bits), 4800.0);
        let frame = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("TX_RELEASE"))
            .expect("TX_RELEASE not decoded");
        assert_eq!(frame.metadata.source_id, None);
        assert_eq!(frame.metadata.destination_id, None);
        assert_eq!(frame.metadata.talkgroup, None);
    }

    fn facch_frame(message_type: u8) -> Vec<f32> {
        let mut bits = vec![false; FRAME_BITS];
        for i in 0..FSW_LEN {
            bits[i] = (FSW_BITS >> (FSW_LEN - 1 - i)) & 1 != 0;
        }
        let lich = 0x10u8; // FCT = 1 (voice frame, SACCH present)
        for i in 0..8 {
            bits[FSW_LEN + 2 * i] = (lich >> (7 - i)) & 1 != 0;
            bits[FSW_LEN + 2 * i + 1] = true;
        }
        let sacch = encode_sacch(0, 0, &[false; 18]);
        bits[FSW_LEN + 16..FSW_LEN + 16 + 60].copy_from_slice(&sacch);
        let facch = encode_facch_message(0, 0, true, message_type);
        bits[FSW_LEN + 16 + 60..FSW_LEN + 16 + 60 + 144].copy_from_slice(&facch);
        bits_to_symbols(&bits)
    }

    #[test]
    fn layer3_message_types_are_labelled() {
        for (message_type, name) in [
            (0x30u8, "STAT_INQ_REQ"),
            (0x3B, "SDCALL_RESP"),
            (0x2E, "MSG_0x2E"),
        ] {
            let frames = decode(&facch_frame(message_type), 4800.0);
            assert!(
                frames.iter().any(|frame| frame.frame_type == name),
                "message type 0x{message_type:02X} not reported as {name}"
            );
        }
    }

    #[test]
    fn lich_uses_only_the_first_bit_of_each_dibit() {
        let mut bits = vec![true; 16];
        for i in 0..8 {
            bits[2 * i] = (0x89u8 >> (7 - i)) & 1 != 0;
        }
        assert_eq!(decode_lich(&bits), Some((2, 0, 2, 0)));
        // The second bit of each dibit is not a constant or simple parity.
        bits[1] = false;
        bits[5] = false;
        bits[15] = false;
        assert_eq!(decode_lich(&bits), Some((2, 0, 2, 0)));
    }

    #[test]
    fn control_frame_carries_an_scch() {
        let payload: [bool; 25] = std::array::from_fn(|i| i % 3 == 0);
        let symbols = control_frame(&encode_scch_field(&payload, false), 0x00);
        let frames = decode(&symbols, 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("SCCH"))
            .expect("SCCH not decoded");
        assert_eq!(frame.payload.len(), FRAME_BITS / 8);
    }

    fn scch_payload(structure: u8, field1: u8, field2: u8, id: u16) -> [bool; 25] {
        let mut payload = [false; 25];
        for bit in 0..2 {
            payload[bit] = (structure >> (1 - bit)) & 1 != 0;
        }
        for bit in 0..5 {
            payload[3 + bit] = (field1 >> (4 - bit)) & 1 != 0;
            payload[8 + bit] = (field2 >> (4 - bit)) & 1 != 0;
        }
        for bit in 0..11 {
            payload[13 + bit] = (id >> (10 - bit)) & 1 != 0;
        }
        payload
    }

    fn decode_scch_frame(payload: &[bool; 25]) -> String {
        let symbols = control_frame(&encode_scch_field(payload, false), 0x00);
        let frames = decode(&symbols, 4800.0);
        frames
            .iter()
            .find(|f| f.frame_type.contains("SCCH"))
            .map(|f| f.frame_type.clone())
            .expect("SCCH not decoded")
    }

    #[test]
    fn scch_reports_structure_and_fields() {
        // Structure 01 (INFO3), field1 = 7, field2 = 4, ID = 123.
        let label = decode_scch_frame(&scch_payload(1, 7, 4, 123));
        assert!(label.contains("INFO3"), "{label}");
        assert!(label.contains("id=123"), "{label}");
        assert!(label.contains("f1=7"), "{label}");
        assert!(label.contains("f2=4"), "{label}");
        assert!(!label.contains("reserved"), "{label}");
    }

    #[test]
    fn scch_info_names_and_info1_fields() {
        let label = decode_scch_frame(&scch_payload(0, 7, 4, 123));
        assert!(label.contains("INFO4"), "{label}");
        let label = decode_scch_frame(&scch_payload(2, 7, 4, 123));
        assert!(label.contains("INFO2"), "{label}");

        // INFO1 (structure 11): bits 13-15 call option, 16-17 cipher,
        // 18-23 key ID; f1=10, f2=31 avoids the inbound reserved checks.
        let mut payload = [false; 25];
        for bit in 0..2 {
            payload[bit] = (3u8 >> (1 - bit)) & 1 != 0;
        }
        for bit in 0..5 {
            payload[3 + bit] = (10u8 >> (4 - bit)) & 1 != 0;
            payload[8 + bit] = (31u8 >> (4 - bit)) & 1 != 0;
        }
        for (start, len, value) in [(13usize, 3usize, 0x5u16), (16, 2, 0x2), (18, 6, 37)] {
            for bit in 0..len {
                payload[start + bit] = (value >> (len - 1 - bit)) & 1 != 0;
            }
        }
        let label = decode_scch_frame(&payload);
        assert!(label.contains("INFO1"), "{label}");
        assert!(label.contains("call_opt=0x5"), "{label}");
        assert!(label.contains("cipher=2"), "{label}");
        assert!(label.contains("key=37"), "{label}");
        assert!(!label.contains(" id="), "{label}");
    }

    #[test]
    fn reserved_scch_fields_are_flagged() {
        // INFO3 with the reserved prefix 31 and a sender ID of 2047.
        let label = decode_scch_frame(&scch_payload(1, 7, 31, 123));
        assert!(label.contains("reserved=\"Prefix 31 reserved\""), "{label}");
        let label = decode_scch_frame(&scch_payload(1, 7, 4, 2047));
        assert!(label.contains("reserved=\"ID not a sender\""), "{label}");
    }

    #[test]
    fn scch_with_a_bad_crc_is_rejected() {
        let payload: [bool; 25] = std::array::from_fn(|i| i % 2 == 0);
        let symbols = control_frame(&encode_scch_field(&payload, true), 0x00);
        let frames = decode(&symbols, 4800.0);
        assert!(frames.iter().all(|f| !f.frame_type.contains("SCCH")));
    }

    #[test]
    fn sacch_collision_is_not_misclassified_as_scch() {
        let sacch = encode_sacch(33, 0, &[false; 18]);
        // Confirm the collision condition this regression covers.
        assert!(decode_sacch(&sacch, 0).is_some());
        assert!(decode_scch(&sacch, 0, 0).is_some());

        let mut bits = vec![false; FRAME_BITS];
        for i in 0..FSW_LEN {
            bits[i] = (FSW_BITS >> (FSW_LEN - 1 - i)) & 1 != 0;
        }
        let lich = 0x10u8; // FCT = 1 (voice frame, SACCH present)
        for i in 0..8 {
            bits[FSW_LEN + 2 * i] = (lich >> (7 - i)) & 1 != 0;
            bits[FSW_LEN + 2 * i + 1] = true;
        }
        bits[FSW_LEN + 16..FSW_LEN + 16 + 60].copy_from_slice(&sacch);
        let frames = decode(&bits_to_symbols(&bits), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.metadata.ran == Some(33))
            .expect("voice frame with SACCH not decoded");
        assert!(
            frame.frame_type.starts_with("voice"),
            "{}",
            frame.frame_type
        );
        assert!(!frame.frame_type.contains("SCCH"), "{}", frame.frame_type);
    }

    #[test]
    fn arib_state_resets_on_source_change_and_invalid_segment() {
        let mut state = NxdnState::default();
        state.note_vcall(1);
        assert!(state.arib_segment(1, 2, [1, 2, 3, 4, 5, 6]).is_none());
        assert_ne!(state.arib_seen, 0);
        state.note_vcall(2);
        assert_eq!(state.arib_seen, 0, "source change kept stale ARIB segment");

        state.note_vcall(2);
        assert!(state.arib_segment(1, 2, [1, 2, 3, 4, 5, 6]).is_none());
        assert_ne!(state.arib_seen, 0);
        assert!(state.arib_segment(0, 2, [7, 7, 7, 7, 7, 7]).is_none());
        assert_eq!(state.arib_seen, 0, "invalid segment kept stale ARIB data");
    }

    #[test]
    fn voice_codewords_extracts_frames() {
        let mut expected = [[false; AMBE_BITS]; VOICE_FRAMES];
        for (frame, codeword) in expected.iter_mut().enumerate() {
            for (bit, slot) in codeword.iter_mut().enumerate() {
                *slot = (frame * AMBE_BITS + bit) % 5 == 0;
            }
        }
        let payload = payload_with_voice(&expected);
        assert_eq!(voice_codewords(&payload), Some(expected));
    }

    #[test]
    fn data_frame_has_no_voice_codewords() {
        let payload: [u8; 48] = pack_bits_msb(&vec![false; FRAME_BITS]).try_into().unwrap();
        assert_eq!(voice_codewords(&payload), None);
    }

    #[test]
    fn crc_roundtrip() {
        let mut bits = vec![true; 32];
        write_crc6(&mut bits, 26);
        assert!(check_crc6(&bits, 26));

        let mut bits = vec![false; 92];
        for (i, b) in bits.iter_mut().take(80).enumerate() {
            *b = i % 3 == 0;
        }
        write_crc12(&mut bits, 80);
        assert!(check_crc12(&bits, 80));
    }

    #[test]
    fn vcall_metadata() {
        let symbols = encode_vcall_frame(1234, 5678, 23, true);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.source_id == Some(1234))
            .expect("VCALL not decoded");
        assert_eq!(frame.metadata.destination_id, Some(5678));
        assert_eq!(frame.metadata.talkgroup, Some(5678));
        assert_eq!(frame.metadata.ran, Some(23));
        assert!(
            frame.frame_type.contains("call=GROUP"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.emergency, Some(false));
        assert_eq!(frame.metadata.encrypted, Some(false));
    }

    #[test]
    fn vcall_reports_private_emergency_and_cipher() {
        let symbols = encode_vcall_frame_fields(1234, 5678, 23, false, true, 3, 5);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.source_id == Some(1234))
            .expect("private VCALL not decoded");
        assert!(
            frame.frame_type.contains("call=PRIVATE"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("emergency"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("cipher=AES key=5"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.emergency, Some(true));
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.talkgroup, None);
        assert_eq!(frame.metadata.destination_id, Some(5678));
    }

    #[test]
    fn frame_times_are_not_doubled() {
        // One second of four-level dither at 2400 symbols/s, then a frame.
        // Frame times count bits, so this pins the two-bits-per-symbol
        // division (without it the frame would report 2.0 s).
        let mut symbols: Vec<f32> = [-3.0, -1.0, 1.0, 3.0].repeat(600);
        symbols.extend(encode_vcall_frame(1234, 5678, 23, true));
        let out = decode(&symbols, 2400.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.source_id == Some(1234))
            .expect("VCALL after silence not decoded");
        assert!((frame.time_s - 1.0).abs() < 0.001, "time {}", frame.time_s);
    }

    #[test]
    fn tx_release_reports_call_type_and_cipher() {
        let facch = encode_facch_fields(1234, 5678, false, NXDN_MESSAGE_TX_REL, false, 3, 5);
        let symbols = encode_frame_with_facch(23, &facch);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("TX_RELEASE"))
            .expect("TX_RELEASE not decoded");
        assert!(
            frame.frame_type.contains("call=PRIVATE"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("cipher=AES key=5"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.encrypted, Some(true));
        assert_eq!(frame.metadata.source_id, Some(1234));
        assert_eq!(frame.metadata.destination_id, Some(5678));
    }

    fn alias_frame(block: u8, total: u8, fragment: [u8; 4]) -> Vec<f32> {
        let bytes = [
            NXDN_MESSAGE_PROP_FORM,
            0x68,
            0x82,
            0x04,
            (block << 4) | (total & 0x0F),
            fragment[0],
            fragment[1],
            fragment[2],
            fragment[3],
        ];
        let mut info = vec![false; 96];
        for (byte_index, &byte) in bytes.iter().enumerate() {
            for bit in 0..8 {
                info[byte_index * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
            }
        }
        encode_frame_with_facch(23, &encode_facch_info(info))
    }

    #[test]
    fn kenwood_alias_fragments_assemble_and_bind_to_vcall_source() {
        let mut state = NxdnState::default();
        let first = decode_with_state(
            &encode_vcall_frame(1234, 5678, 23, true),
            4800.0,
            &mut state,
        );
        let vcall = first
            .iter()
            .find(|frame| frame.metadata.source_id == Some(1234))
            .expect("VCALL");
        assert_eq!(vcall.metadata.source_alias, None);

        let chunks = [*b"ENGI", *b"NE 1", *b"    ", *b"  ZZ"];
        for (index, chunk) in chunks.iter().enumerate() {
            let out =
                decode_with_state(&alias_frame(index as u8 + 1, 4, *chunk), 4800.0, &mut state);
            let frame = out
                .iter()
                .find(|frame| frame.frame_type.starts_with("PROP_FORM ALIAS"))
                .unwrap_or_else(|| panic!("alias fragment {} not decoded", index + 1));
            assert!(
                frame.frame_type.contains(&format!("block={}/4", index + 1)),
                "{}",
                frame.frame_type
            );
            if index < 3 {
                assert_eq!(frame.metadata.source_alias, None);
            } else {
                assert_eq!(frame.metadata.source_alias.as_deref(), Some("ENGINE 1"));
                assert_eq!(frame.metadata.source_id, Some(1234));
                assert!(
                    frame.frame_type.contains("alias=ENGINE 1"),
                    "{}",
                    frame.frame_type
                );
            }
        }
        assert_eq!(state.alias_for(1234).as_deref(), Some("ENGINE 1"));

        // A new alias cycle with the same block 1 must not re-emit the old
        // completed alias on that first block.
        let out = decode_with_state(&alias_frame(1, 4, *b"ENGI"), 4800.0, &mut state);
        assert!(
            out.iter().all(|f| !f.frame_type.contains("alias=ENGINE 1")),
            "stale alias re-emitted: {:?}",
            out.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );

        // A later VCALL from the same source carries the learned alias.
        let again = decode_with_state(
            &encode_vcall_frame(1234, 5678, 23, true),
            4800.0,
            &mut state,
        );
        let vcall = again
            .iter()
            .find(|frame| frame.metadata.source_id == Some(1234))
            .expect("second VCALL");
        assert_eq!(vcall.metadata.source_alias.as_deref(), Some("ENGINE 1"));

        // A different source starts a fresh call with no inherited alias.
        let other = decode_with_state(
            &encode_vcall_frame(4321, 5678, 23, true),
            4800.0,
            &mut state,
        );
        let vcall = other
            .iter()
            .find(|frame| frame.metadata.source_id == Some(4321))
            .expect("other VCALL");
        assert_eq!(vcall.metadata.source_alias, None);

        // An alias fragment passing a non-four total is not assembled.
        let mut state = NxdnState::default();
        let _ = decode_with_state(&encode_vcall_frame(99, 5678, 23, true), 4800.0, &mut state);
        let out = decode_with_state(&alias_frame(1, 3, *b"ABCD"), 4800.0, &mut state);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.starts_with("PROP_FORM ALIAS"))
            .expect("bad-total fragment reported");
        assert!(
            frame.frame_type.contains("block=1/3"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_alias, None);
        assert_eq!(state.alias_for(99), None);
    }

    fn arib_alias_frame(segment: u8, total: u8, payload: [u8; 6]) -> Vec<f32> {
        let mut info = vec![false; 96];
        let mut put = |start: usize, len: usize, value: u8| {
            for bit in 0..len {
                info[start + bit] = (value >> (len - 1 - bit)) & 1 != 0;
            }
        };
        put(0, 8, 0xE7);
        put(16, 4, segment);
        put(20, 4, total);
        for (index, &byte) in payload.iter().enumerate() {
            put(24 + index * 8, 8, byte);
        }
        encode_frame_with_facch(23, &encode_facch_info(info))
    }

    #[test]
    fn arib_alias_segments_assemble_with_crc_and_binding() {
        let mut state = NxdnState::default();
        let _ = decode_with_state(&encode_vcall_frame(321, 5678, 23, true), 4800.0, &mut state);
        let packed: [u8; 12] = *b"ARIBTEST\x84\x20\x1F\x67";
        let first = arib_alias_frame(1, 2, packed[0..6].try_into().unwrap());
        let out = decode_with_state(&first, 4800.0, &mut state);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.starts_with("ARIB ALIAS"))
            .expect("ARIB segment 1");
        assert!(frame.frame_type.contains("seg=1/2"), "{}", frame.frame_type);
        assert_eq!(frame.metadata.source_alias, None);

        let second = arib_alias_frame(2, 2, packed[6..12].try_into().unwrap());
        let out = decode_with_state(&second, 4800.0, &mut state);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.starts_with("ARIB ALIAS"))
            .expect("ARIB segment 2");
        assert!(
            frame.frame_type.contains("seg=2/2 alias=ARIBTEST"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.source_alias.as_deref(), Some("ARIBTEST"));
        assert_eq!(frame.metadata.source_id, Some(321));
        assert_eq!(state.alias_for(321).as_deref(), Some("ARIBTEST"));

        let mut state = NxdnState::default();
        let bad = arib_alias_frame(1, 1, [b'A', b'B', 0x11, 0x22, 0x33, 0x44]);
        let out = decode_with_state(&bad, 4800.0, &mut state);
        let frame = out
            .iter()
            .find(|frame| frame.frame_type.starts_with("ARIB ALIAS"))
            .expect("bad ARIB reported");
        assert_eq!(frame.metadata.source_alias, None);
        assert_eq!(state.arib_seen, 0);
        let fresh: [u8; 12] = *b"GOOD1234\x51\x26\x50\x03";
        let _ = decode_with_state(
            &arib_alias_frame(2, 2, fresh[6..12].try_into().unwrap()),
            4800.0,
            &mut state,
        );
        assert_eq!(state.arib_seen, 0);
        let _ = decode_with_state(
            &arib_alias_frame(1, 2, fresh[0..6].try_into().unwrap()),
            4800.0,
            &mut state,
        );
        let out = decode_with_state(
            &arib_alias_frame(2, 2, fresh[6..12].try_into().unwrap()),
            4800.0,
            &mut state,
        );
        assert!(
            out.iter()
                .any(|frame| frame.frame_type.contains("alias=GOOD1234")),
            "{:?}",
            out.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );
    }

    #[test]
    fn pn95_scrambled_vcall_is_decoded() {
        let mut symbols = encode_vcall_frame(1234, 5678, 23, true);
        // PN95 inverts the sign bit of selected frame-body dibits, which is
        // simply a sign flip of the four-level symbol.
        for (i, flip) in pn95_mask(DEFAULT_SCRAMBLE_SEED, 182)
            .into_iter()
            .enumerate()
        {
            if flip {
                symbols[FSW_LEN / 2 + i] = -symbols[FSW_LEN / 2 + i];
            }
        }
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.metadata.source_id == Some(1234))
            .expect("PN95-scrambled VCALL not decoded");
        assert_eq!(frame.metadata.destination_id, Some(5678));
        assert_eq!(frame.metadata.ran, Some(23));
    }
}
