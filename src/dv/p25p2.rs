//! P25 Phase 2 receiver bring-up (6000 symbols/s, two-slot TDMA).
//!
//! This is the physical layer and slot-signalling stage of Phase 2 support.
//! A Phase 2 outbound group starts with a 20-symbol S-ISCH (the frame sync)
//! and continues with four 360-bit timeslots; at 6000 symbols/s that is a
//! 12000 bit/s stream.  Each timeslot carries:
//!
//! - an 8-bit DUID, scattered as four bit pairs at slot offsets
//!   0/1, 74/75, 244/245 and 318/319, coded as one of 16 canonical (8,4)
//!   codewords;
//! - a 40-bit ISCH codeword in its last 20 symbols, either the S-ISCH or one
//!   of the 128 I-ISCH codewords of the (40,9) code.
//!
//! The decoder matches the S-ISCH, reads the four timeslots behind it, and
//! reports one window frame with the DUID and ISCH content of each slot.
//! The payload is scrambled by an LFSR seeded with WACN/SYSID/NAC, so the
//! NAC, MAC PDUs and voice are deferred to a later stage; the raw window
//! bits are exposed as the frame payload for it.
//!
//! The I-ISCH table is the one OP25 and DSD-FME decode these codewords with.

use crate::bits::pack_bits_msb;
use crate::dv::demod::dibits_from_4fsk;
use crate::dv::p25::{Iden, channel_frequency, rs_decode_erasures, uplink_frequency};
use crate::dv::{DvFrame, DvMetadata, DvMode};

/// S-ISCH: the 20-symbol frame sync, as received level-dibits ('1' = +3,
/// '3' = -3).
const S_ISCH_DIBITS: [u8; 20] = [1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 3, 3, 3, 1, 3, 3, 3, 3, 3];
/// The same word as the 40-bit ISCH codeword.
const S_ISCH_WORD: u64 = 0x57_5D57_F7FF;

const SLOT_BITS: usize = 360;
const SLOTS: usize = 4;
const READ_BITS: usize = SLOTS * SLOT_BITS - 40;
/// Where the 40-bit ISCH sits in a slot.
const ISCH_AT: usize = 320;
/// The 8 DUID bits, in transmission order.
const DUID_OFFSETS: [usize; 8] = [0, 1, 74, 75, 244, 245, 318, 319];

/// Voice codeword ranges within a 360-bit timeslot.  A 4V burst carries four
/// 72-bit AMBE+2 codewords and a 2V burst the first two; the gaps hold the
/// DUID bits and, after the second codeword, the 24-bit ESS_B field.
const VOICE_4V: [(usize, usize); 4] = [(2, 74), (76, 148), (172, 244), (246, 318)];
const VOICE_2V: [(usize, usize); 2] = [(2, 74), (76, 148)];

/// The 16 canonical DUID codewords (OP25's table).
const DUID_CODEWORDS: [u8; 16] = [
    0x00, 0x17, 0x2E, 0x39, 0x4B, 0x5C, 0x65, 0x72, 0x8D, 0x9A, 0xA3, 0xB4, 0xC6, 0xD1, 0xE8, 0xFF,
];

/// The 128 I-ISCH codewords of the (40,9) code, indexed by their 7
/// information bits: channel in bits 5-6, ISCH location in bits 3-4, a free
/// bit at 2, and the 2-bit UF count in bits 0-1.  OP25/DSD-FME's table.
const I_ISCH: [u64; 128] = [
    0x0184229D461,
    0x018761451F6,
    0x0181AE27E2F,
    0x0182EDFFBB8,
    0x018DF8A7510,
    0x018EBB7F087,
    0x0188741DF5E,
    0x018B37C5AC9,
    0x01146A44F13,
    0x0117299CA84,
    0x0111E6FE55D,
    0x0112A5260CA,
    0x011DB07EE62,
    0x011EF3A6BF5,
    0x01183CC442C,
    0x011B7F1C1BB,
    0x01A4A2E239E,
    0x01A7E13A609,
    0x01A12E589D0,
    0x01A26D80C47,
    0x01AD78D82EF,
    0x01AE3B00778,
    0x01A8F4628A1,
    0x01ABB7BAD36,
    0x0134EA3B8EC,
    0x0137A9E3D7B,
    0x013166812A2,
    0x01322559735,
    0x013D300199D,
    0x013E73D9C0A,
    0x0138BCBB3D3,
    0x013BFF63644,
    0x01442F705EF,
    0x01476CA8078,
    0x0141A3CAFA1,
    0x0142E012A36,
    0x014DF54A49E,
    0x014EB692109,
    0x014879F0ED0,
    0x014B3A28B47,
    0x01D467A9E9D,
    0x01D72471B0A,
    0x01D1EB134D3,
    0x01D2A8CB144,
    0x01DDBD93FEC,
    0x01DEFE4BA7B,
    0x01D831295A2,
    0x01DB72F1035,
    0x0164AF0F210,
    0x0167ECD7787,
    0x016123B585E,
    0x0162606DDC9,
    0x016D7535361,
    0x016E36ED6F6,
    0x0168F98F92F,
    0x016BBA57CB8,
    0x01F4E7D6962,
    0x01F7A40ECF5,
    0x01F16B6C32C,
    0x01F228B46BB,
    0x01FD3DEC813,
    0x01FE7E34D84,
    0x01F8B15625D,
    0x01FBF28E7CA,
    0x0084D62C339,
    0x008795F46AE,
    0x00815A96977,
    0x0082194ECE0,
    0x008D0C16248,
    0x008E4FCE7DF,
    0x008880AC806,
    0x008BC374D91,
    0x00149EF584B,
    0x0017DD2DDDC,
    0x0011124F205,
    0x00125197792,
    0x001D44CF93A,
    0x001E0717CAD,
    0x0018C875374,
    0x001B8BAD6E3,
    0x00A456534C6,
    0x00A7158B151,
    0x00A1DAE9E88,
    0x00A29931B1F,
    0x00AD8C695B7,
    0x00AECFB1020,
    0x00A800D3FF9,
    0x00AB430BA6E,
    0x00341E8AFB4,
    0x00375D52A23,
    0x003192305FA,
    0x0032D1E806D,
    0x003DC4B0EC5,
    0x003E8768B52,
    0x0038480A48B,
    0x003B0BD211C,
    0x0044DBC12B7,
    0x00479819720,
    0x0041577B8F9,
    0x004214A3D6E,
    0x004D01FB3C6,
    0x004E4223651,
    0x00488D41988,
    0x004BCE99C1F,
    0x00D493189C5,
    0x00D7D0C0C52,
    0x00D11FA238B,
    0x00D25C7A61C,
    0x00DD49228B4,
    0x00DE0AFAD23,
    0x00D8C5982FA,
    0x00DB864076D,
    0x00645BBE548,
    0x006718660DF,
    0x0061D704F06,
    0x006294DCA91,
    0x006D8184439,
    0x006EC25C1AE,
    0x00680D3EE77,
    0x006B4EE6BE0,
    0x00F41367E3A,
    0x00F750BFBAD,
    0x00F19FDD474,
    0x00F2DC051E3,
    0x00FDC95DF4B,
    0x00FE8A85ADC,
    0x00F845E7505,
    0x00FB063F092,
];

/// A P25 Phase 2 scrambler seed: WACN (20 bits), system ID (12) and NAC
/// (12), the 44-bit code TIA-102 BBAC uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P25p2Seed {
    pub wacn: u32,
    pub sysid: u16,
    pub nac: u16,
}

impl P25p2Seed {
    pub fn new(wacn: u32, sysid: u16, nac: u16) -> Option<Self> {
        ((wacn <= 0xFFFFF) && (sysid <= 0xFFF) && (nac <= 0xFFF)).then_some(Self {
            wacn,
            sysid,
            nac,
        })
    }
}

/// Parse `WACN:SYSID:NAC` (decimal or `0x` hex).
pub fn parse_seed(text: &str) -> Result<P25p2Seed, String> {
    let parts: Vec<&str> = text.split([':', ',']).map(str::trim).collect();
    if parts.len() != 3 {
        return Err("expected WACN:SYSID:NAC".into());
    }
    let value = |part: &str| -> Result<u32, String> {
        if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            u32::from_str_radix(hex, 16).map_err(|_| format!("bad number {part}"))
        } else {
            part.parse::<u32>()
                .map_err(|_| format!("bad number {part}"))
        }
    };
    let wacn = value(parts[0])?;
    let sysid = value(parts[1])?;
    let nac = value(parts[2])?;
    let sysid = u16::try_from(sysid).map_err(|_| "SYSID is 12 bits".to_string())?;
    let nac = u16::try_from(nac).map_err(|_| "NAC is 12 bits".to_string())?;
    P25p2Seed::new(wacn, sysid, nac)
        .ok_or_else(|| "WACN is 20 bits, SYSID and NAC are 12 bits".to_string())
}

/// Band definitions learned from Phase 2 MAC IDENTIFIER UPDATE messages,
/// carried between decode windows so later channel grants resolve to
/// frequencies.
/// Current-site identity learned from control-channel broadcasts, carried
/// between windows so later grants and voice windows report the system they
/// belong to.
#[derive(Clone, Debug, Default)]
struct P25p2Identity {
    wacn: Option<u32>,
    system_id: Option<u16>,
    nac: Option<u16>,
    rfss_id: Option<u8>,
    site_id: Option<u8>,
    lra: Option<u8>,
}

impl P25p2Identity {
    fn apply(&self, metadata: &mut DvMetadata) {
        // A frame that names a different system (for example an adjacent-site
        // status broadcast) must not inherit this site's identity.
        if metadata.system_id.is_some() && metadata.system_id != self.system_id {
            return;
        }
        if let Some(wacn) = self.wacn {
            metadata.wacn.get_or_insert(wacn);
        }
        if let Some(system_id) = self.system_id {
            metadata.system_id.get_or_insert(system_id);
        }
        if let Some(nac) = self.nac {
            metadata.nac.get_or_insert(nac);
        }
        if let Some(rfss_id) = self.rfss_id {
            metadata.rfss_id.get_or_insert(rfss_id);
        }
        if let Some(site_id) = self.site_id {
            metadata.site_id.get_or_insert(site_id);
        }
        if let Some(lra) = self.lra {
            metadata.lra.get_or_insert(lra);
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct P25p2State {
    idens: [Option<Iden>; 16],
    /// Per logical channel (slot parity) multi-fragment MAC assembly on LCCH.
    fragments: [MacFragment; 2],
    /// Per logical channel (slot parity) multi-fragment MAC assembly on
    /// FACCH/SACCH (non-LCCH) bursts.
    fragments_acch: [MacFragment; 2],
    aliases: [ApxAliasRx; 2],
    /// Most recently decoded alias, keyed by the radio's unit ID, so later
    /// voice windows naming that source keep the alias.
    last_alias: Option<(u32, String)>,
    identity: P25p2Identity,
}

impl P25p2State {
    fn frag_slot_mut(&mut self, lcch: bool, slot: usize) -> &mut MacFragment {
        if lcch {
            &mut self.fragments[slot & 1]
        } else {
            &mut self.fragments_acch[slot & 1]
        }
    }

    fn frag_slot(&self, lcch: bool, slot: usize) -> &MacFragment {
        if lcch {
            &self.fragments[slot & 1]
        } else {
            &self.fragments_acch[slot & 1]
        }
    }
}

/// An in-progress multi-fragment MAC message.  `data` follows the wire
/// layout: octet 0 is the Data Length, fields follow, and the final two
/// octets are the Multi-Fragment CRC-16 once complete.
#[derive(Clone, Debug, Default)]
struct MacFragment {
    active: bool,
    opcode: u8,
    data_len: usize,
    data: Vec<u8>,
}

/// In-progress Motorola APX talker-alias assembly (MAC 0x91 header and
/// 0x95 blocks) for one voice slot.
#[derive(Clone, Debug, Default)]
struct ApxAliasRx {
    valid: bool,
    sequence: u8,
    block_count: usize,
    header: Vec<bool>,
    store: Vec<bool>,
    seen: Vec<bool>,
}

/// The superframe's 4320-bit scrambler sequence (TIA-102 BBAC Fig. 7.1:
/// x^44 + x^34 + x^20 + x^15 + x^9 + x^4 + 1), from the 44-bit seed.
pub fn scramble_bits(seed: P25p2Seed, count: usize) -> Vec<bool> {
    let mut state =
        (u64::from(seed.wacn) << 24) | (u64::from(seed.sysid) << 12) | u64::from(seed.nac);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push((state >> 43) & 1 != 0);
        let bit = ((state >> 33)
            ^ (state >> 19)
            ^ (state >> 14)
            ^ (state >> 8)
            ^ (state >> 3)
            ^ (state >> 43))
            & 1;
        state = (state << 1) | bit;
    }
    out
}

/// Decode P25 Phase 2 from 6000-symbol/s four-level symbols.
///
/// The S-ISCH is found by normalised correlation against the expected
/// ±3-level pattern rather than by a hard symbol match: a weak or
/// mis-sliced sync still correlates strongly, and the window's own ISCH
/// decodes keep the detector honest.
pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    decode_with_state(symbols, symbol_rate, None, &mut P25p2State::default())
}

/// Decode with an optional Phase 2 scrambler seed.  When the seed is known
/// and the window's superframe position is decoded, the frame payload is the
/// descrambled window and its text says `descrambled`; without a seed (or
/// without a unique superframe position) the payload is the received bits.
pub fn decode_with_seed(
    symbols: &[f32],
    symbol_rate: f64,
    seed: Option<P25p2Seed>,
) -> Vec<DvFrame> {
    decode_with_state(symbols, symbol_rate, seed, &mut P25p2State::default())
}

/// Decode with caller-owned band-table state, so IDENTIFIER UPDATE messages
/// from one window resolve channel grants in later windows.
pub fn decode_with_state(
    symbols: &[f32],
    symbol_rate: f64,
    seed: Option<P25p2Seed>,
    state: &mut P25p2State,
) -> Vec<DvFrame> {
    if symbols.len() < 20 + READ_BITS / 2 {
        return Vec::new();
    }
    let sequence = seed.map(|seed| scramble_bits(seed, 4320));
    let dibits = dibits_from_4fsk(symbols);
    // Negating the discriminator reverses the four levels; the Gray mapping
    // keeps the sign in the dibit's high bit.
    let inverted_dibits: Vec<u8> = dibits.iter().map(|d| d ^ 2).collect();
    let symbols_per_window = 20 + READ_BITS / 2;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + symbols_per_window <= symbols.len() {
        let correlation = sync_correlation(&symbols[pos..pos + 20]);
        if correlation.abs() < 0.9 {
            pos += 1;
            continue;
        }
        let inverted = correlation < 0.0;
        let source = if inverted { &inverted_dibits } else { &dibits };
        let errors = source[pos..pos + 20]
            .iter()
            .zip(&S_ISCH_DIBITS)
            .filter(|(a, b)| a != b)
            .count();
        let start = pos + 20;
        let bits = dibit_bits(&source[start..start + READ_BITS / 2]);
        if let Some((mut frame, mut voices)) =
            decode_window(&bits, errors, sequence.as_deref(), state)
        {
            frame.time_s = pos as f64 / symbol_rate;
            frame.inverted = inverted;
            if let Some(seed) = seed {
                frame.metadata.wacn.get_or_insert(seed.wacn);
                frame.metadata.system_id.get_or_insert(seed.sysid);
                frame.metadata.nac.get_or_insert(seed.nac);
                for voice in &mut voices {
                    voice.metadata.wacn.get_or_insert(seed.wacn);
                    voice.metadata.system_id.get_or_insert(seed.sysid);
                    voice.metadata.nac.get_or_insert(seed.nac);
                }
            }
            out.push(frame);
            for mut voice in voices {
                voice.time_s += pos as f64 / symbol_rate;
                voice.inverted = inverted;
                out.push(voice);
            }
            pos += symbols_per_window;
        } else {
            pos += 1;
        }
    }
    out
}

/// Normalised correlation of a 20-symbol window with the S-ISCH pattern:
/// +1 for an exact sync, -1 for the inverted sync, near 0 for noise.
fn sync_correlation(window: &[f32]) -> f32 {
    if window.len() < S_ISCH_DIBITS.len() {
        return 0.0;
    }
    let mean = window.iter().take(20).sum::<f32>() / 20.0;
    let mut numerator = 0.0f32;
    let mut magnitude = 0.0f32;
    for (sample, &dibit) in window.iter().zip(&S_ISCH_DIBITS) {
        let centered = sample - mean;
        let sign = if dibit == 1 { 1.0 } else { -1.0 };
        numerator += centered * sign;
        magnitude += centered.abs();
    }
    if magnitude < 1e-9 {
        0.0
    } else {
        numerator / magnitude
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

fn bits_to_u64(bits: &[bool]) -> u64 {
    bits.iter().fold(0u64, |acc, &b| (acc << 1) | u64::from(b))
}

/// One slot's decoded signalling.
struct Slot {
    duid: Option<(u8, usize)>,
    isch: Option<Isch>,
}

struct Isch {
    channel: u8,
    location: u8,
    free: bool,
    uf: u8,
    is_sync: bool,
    errors: usize,
}

fn decode_window(
    bits: &[bool],
    sync_errors: usize,
    sequence: Option<&[bool]>,
    state: &mut P25p2State,
) -> Option<(DvFrame, Vec<DvFrame>)> {
    let mut slots: [Slot; SLOTS] = std::array::from_fn(|_| Slot {
        duid: None,
        isch: None,
    });
    let mut corrections = sync_errors;
    let mut isch_decoded = 0usize;
    let mut summary_alias_rid = None;
    for (index, slot) in slots.iter_mut().enumerate() {
        let base = index * SLOT_BITS;
        if base >= bits.len() {
            break;
        }
        if let Some((duid, errors)) = decode_duid(bits, base) {
            slot.duid = Some((duid, errors));
            corrections += errors;
        }
        if base + ISCH_AT + 40 <= bits.len()
            && let Some(isch) = decode_isch(bits, base + ISCH_AT)
        {
            corrections += isch.errors;
            isch_decoded += 1;
            slot.isch = Some(isch);
        }
    }
    // Every real slot carries an ISCH.  Requiring two isolates a real window
    // from a correlation false alarm, which almost never decodes more than
    // one 40-bit codeword; a genuinely marginal window can still be dropped.
    if isch_decoded < 2 {
        return None;
    }

    let mut text = String::from("window DUIDs=");
    for (index, slot) in slots.iter().enumerate() {
        if index > 0 {
            text.push(',');
        }
        text.push_str(match slot.duid {
            Some((duid, _)) => duid_name(duid),
            None => "---",
        });
    }
    text.push_str(" ISCH=");
    let mut any_isch = false;
    for slot in &slots {
        let Some(isch) = &slot.isch else {
            continue;
        };
        if any_isch {
            text.push(',');
        }
        any_isch = true;
        if isch.is_sync {
            text.push_str("S-ISCH");
        } else {
            text.push_str(&format!("ch{} loc{}", isch.channel, isch.location));
            if isch.free {
                text.push_str(" free");
            }
            if isch.uf != 0 {
                text.push_str(&format!(" uf{}", isch.uf));
            }
        }
    }
    if !any_isch {
        text.push_str("---");
    }
    if let Some(offset) = superframe_offset(&slots) {
        // Where the window's first timeslot sits in the 12-slot superframe.
        // This is what the Phase 2 scrambler's sequence offset needs.
        text.push_str(&format!(" sf={offset}"));
    }

    let mut frame = DvFrame::new(DvMode::P25Phase2, 0.0, text);
    frame.corrected_errors = corrections;
    frame.payload = pack_bits_msb(bits);

    // Without a supplied seed, recover one from any scrambled ACCH burst:
    // the RS parity is linear over GF(64) and the LFSR over GF(2), so one
    // burst pins all 44 seed bits.  The candidate is only kept when the
    // burst's own RS/CRC check passes after descrambling.
    let offset = superframe_offset(&slots);
    let mut recovered = None;
    let mut owned_sequence = None;
    if sequence.is_none()
        && let Some(offset) = offset
    {
        for (index, slot) in slots.iter().enumerate() {
            let Some((duid, _)) = slot.duid else {
                continue;
            };
            let kind = match duid {
                9 => AcchKind::Facch,
                3 => AcchKind::Sacch,
                4 => AcchKind::Lcch,
                _ => continue,
            };
            let position = (offset as usize + index) % 12;
            let Some(seed) = recover_seed(bits, index * SLOT_BITS, position, kind) else {
                continue;
            };
            let candidate = scramble_bits(seed, 4320);
            let work = descramble_slots(bits, &candidate, offset);
            if decode_acch(&work, index * SLOT_BITS, kind).is_some() {
                recovered = Some(seed);
                owned_sequence = Some(candidate);
                break;
            }
        }
    }
    let sequence = sequence.or(owned_sequence.as_deref());

    // Descramble the ACCH payload when a seed and the window's superframe
    // position are known.  The DUID bits are transmitted clear (the site
    // writes them after scrambling), so they are restored from the received
    // bits; the ISCH field is never scrambled.
    let mut descrambled = None;
    if let (Some(sequence), Some(offset)) = (sequence, offset) {
        let work = descramble_slots(bits, sequence, offset);
        frame.payload = pack_bits_msb(&work);
        frame.frame_type.push_str(" descrambled");
        if let Some(seed) = recovered {
            frame
                .frame_type
                .push_str(&format!(" seed={}:{}:{}", seed.wacn, seed.sysid, seed.nac));
            frame.metadata.wacn.get_or_insert(seed.wacn);
            frame.metadata.system_id.get_or_insert(seed.sysid);
            frame.metadata.nac.get_or_insert(seed.nac);
        }
        descrambled = Some(work);
    }

    // Voice bursts are scrambled like the ACCH, so they are only readable
    // once the seed (supplied or recovered) and the superframe offset are
    // known.  A 4V burst carries four AMBE+2 codewords, a 2V burst two.
    let mut voice_frames = Vec::new();
    if let Some(work) = descrambled.as_deref() {
        for (index, slot) in slots.iter().enumerate() {
            let Some((duid, _)) = slot.duid else {
                continue;
            };
            let ranges: &[(usize, usize)] = match duid {
                0 => &VOICE_4V,
                6 => &VOICE_2V,
                _ => continue,
            };
            let base = index * SLOT_BITS;
            let mut payload = Vec::with_capacity(ranges.len() * 72);
            let mut complete = true;
            for &(start, end) in ranges {
                match work.get(base + start..base + end) {
                    Some(slice) => payload.extend_from_slice(slice),
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let kind = if ranges.len() == 4 { "4V" } else { "2V" };
            let mut voice = DvFrame::new(
                DvMode::P25Phase2,
                index as f64 * 0.030,
                format!("{kind} voice slot{}", index + 1),
            );
            voice.payload = pack_bits_msb(&payload);
            voice.metadata = frame.metadata.clone();
            voice.corrected_errors = frame.corrected_errors;
            voice_frames.push(voice);
        }
    }

    // Decode any FACCH/SACCH bursts: the clear DUIDs (15/12) need no seed,
    // the scrambled ones (9/3) use the descrambled bits.  Both must pass
    // their Reed-Solomon code (with the punctured parity erased) and CRC-12.
    for (index, slot) in slots.iter().enumerate() {
        let Some((duid, _)) = slot.duid else {
            continue;
        };
        let (kind, source) = match duid {
            15 => (AcchKind::Facch, Some(bits)),
            12 => (AcchKind::Sacch, Some(bits)),
            13 => (AcchKind::Lcch, Some(bits)),
            9 => (AcchKind::Facch, descrambled.as_deref()),
            3 => (AcchKind::Sacch, descrambled.as_deref()),
            4 => (AcchKind::Lcch, descrambled.as_deref()),
            _ => continue,
        };
        let Some(source) = source else {
            continue;
        };
        if let Some(burst) = decode_acch(source, index * SLOT_BITS, kind) {
            frame.frame_type.push_str(&format!(
                " {}{}={}",
                kind.label(),
                index + 1,
                hex_bytes(&burst.mac)
            ));
            if let Some(nac) = burst.nac {
                frame.frame_type.push_str(&format!(" nac=0x{nac:03X}"));
                frame.metadata.nac.get_or_insert(nac);
            }
            if let Some(summary) = parse_mac_ctx(&burst.mac, state, kind.is_lcch(), index) {
                frame
                    .frame_type
                    .push_str(&format!(" mac[{}]", summary.text));
                if summary.talkgroup.is_some() {
                    frame.metadata.talkgroup = summary.talkgroup;
                }
                if summary.destination_id.is_some() {
                    frame.metadata.destination_id = summary.destination_id;
                }
                if summary.source_id.is_some() {
                    frame.metadata.source_id = summary.source_id;
                }
                if summary.channel.is_some() {
                    frame.metadata.channel = summary.channel;
                }
                if summary.frequency_hz.is_some() {
                    frame.metadata.frequency_hz = summary.frequency_hz;
                }
                if summary.uplink_hz.is_some() {
                    frame.metadata.uplink_hz = summary.uplink_hz;
                }
                if let Some(wacn) = summary.wacn {
                    frame.metadata.wacn.get_or_insert(wacn);
                }
                if let Some(sysid) = summary.system_id {
                    frame.metadata.system_id.get_or_insert(sysid);
                }
                if let Some(rfss) = summary.rfss_id {
                    frame.metadata.rfss_id.get_or_insert(rfss);
                }
                if let Some(site) = summary.site_id {
                    frame.metadata.site_id.get_or_insert(site);
                }
                if let Some(lra) = summary.lra {
                    frame.metadata.lra.get_or_insert(lra);
                }
                if let Some(nac) = summary.nac {
                    frame.metadata.nac.get_or_insert(nac);
                }
                if summary.source_alias.is_some() {
                    frame.metadata.source_alias = summary.source_alias;
                    if summary.source_alias_rid.is_some() {
                        summary_alias_rid = summary.source_alias_rid;
                    }
                }
                if summary.latitude.is_some() {
                    frame.metadata.latitude = summary.latitude;
                }
                if summary.longitude.is_some() {
                    frame.metadata.longitude = summary.longitude;
                }
                if summary.speed_kmh.is_some() {
                    frame.metadata.speed_kmh = summary.speed_kmh;
                }
                if summary.bearing_deg.is_some() {
                    frame.metadata.bearing_deg = summary.bearing_deg;
                }
                if summary.emergency.is_some() {
                    frame.metadata.emergency = summary.emergency;
                }
                if summary.encrypted.is_some() {
                    frame.metadata.encrypted = summary.encrypted;
                }
            }
        }
    }
    state.identity.apply(&mut frame.metadata);
    // Any alias decoded in this window (including the self-contained
    // L3Harris form) is remembered against the source unit named here, so
    // later windows keep it.  A Motorola alias record names its own RID; do
    // not attach it to a frame whose source unit is a different radio.
    let window_alias = frame.metadata.source_alias.clone();
    if let (Some(alias), Some(owner)) = (&window_alias, summary_alias_rid)
        && !alias.is_empty()
        && frame.metadata.source_id.is_some()
        && frame.metadata.source_id != Some(owner)
    {
        frame.metadata.source_alias = None;
    }
    if let (Some(alias), Some(rid)) = (
        &window_alias,
        summary_alias_rid.or(frame.metadata.source_id),
    ) && !alias.is_empty()
    {
        state.last_alias = Some((rid, alias.clone()));
    }
    if frame.metadata.source_alias.is_none()
        && let Some((rid, alias)) = &state.last_alias
        && frame.metadata.source_id == Some(*rid)
    {
        frame.metadata.source_alias = Some(alias.clone());
    }
    // Voice bursts in the same window inherit the call metadata decoded from
    // its ACCH bursts (talkgroup/source/channel/frequency and site identity).
    for voice in &mut voice_frames {
        voice.metadata = frame.metadata.clone();
    }
    Some((frame, voice_frames))
}

/// Standard MAC message lengths (TIA-102 BBAD-A, via SDRTrunk/dsd-neo):
/// whole structure octets including the opcode.
const MAC_LEN: [(u8, u8); 92] = [
    (0x01, 7),
    (0x02, 8),
    (0x03, 7),
    (0x05, 16),
    (0x21, 14),
    (0x22, 15),
    (0x25, 15),
    (0x30, 5),
    (0x31, 7),
    (0x40, 9),
    (0x41, 7),
    (0x42, 9),
    (0x43, 9),
    (0x44, 9),
    (0x45, 8),
    (0x46, 9),
    (0x48, 10),
    (0x49, 10),
    (0x4A, 9),
    (0x4C, 10),
    (0x52, 8),
    (0x53, 9),
    (0x54, 9),
    (0x55, 7),
    (0x58, 10),
    (0x5A, 7),
    (0x5C, 10),
    (0x5D, 8),
    (0x5E, 14),
    (0x5F, 7),
    (0x60, 9),
    (0x61, 9),
    (0x64, 9),
    (0x67, 9),
    (0x68, 10),
    (0x6A, 7),
    (0x6B, 10),
    (0x6C, 10),
    (0x6D, 7),
    (0x6F, 9),
    (0x70, 9),
    (0x71, 18),
    (0x72, 9),
    (0x73, 9),
    (0x74, 9),
    (0x75, 9),
    (0x76, 10),
    (0x77, 13),
    (0x78, 9),
    (0x79, 9),
    (0x7A, 9),
    (0x7B, 11),
    (0x7C, 9),
    (0x7D, 9),
    (0x88, 5),
    (0x90, 7),
    (0xC0, 11),
    (0xC3, 8),
    (0xC4, 15),
    (0xC5, 12),
    (0xC6, 15),
    (0xC7, 18),
    (0xC8, 12),
    (0xC9, 12),
    (0xCB, 18),
    (0xCC, 14),
    (0xCD, 18),
    (0xCE, 18),
    (0xCF, 18),
    (0xD6, 9),
    (0xD8, 14),
    (0xD9, 18),
    (0xDA, 11),
    (0xDB, 18),
    (0xDC, 14),
    (0xDE, 18),
    (0xDF, 11),
    (0xE0, 18),
    (0xE4, 17),
    (0xE5, 14),
    (0xE8, 16),
    (0xE9, 8),
    (0xEA, 11),
    (0xEC, 13),
    (0xEF, 9),
    (0xF1, 18),
    (0xF2, 16),
    (0xF3, 14),
    (0xFA, 11),
    (0xFB, 13),
    (0xFC, 11),
    (0xFE, 15),
];

fn mac_len(opcode: u8) -> Option<usize> {
    MAC_LEN
        .iter()
        .find(|(candidate, _)| *candidate == opcode)
        .map(|(_, length)| usize::from(*length))
}

fn mac_opcode_name(opcode: u8) -> Option<&'static str> {
    match opcode {
        0x01 => Some("Group Voice Channel User"),
        0x02 => Some("Unit-to-Unit Voice Channel User"),
        0x03 => Some("Telephone Interconnect Voice Channel User"),
        0x21 => Some("Group Voice Channel User Ext"),
        0x22 => Some("Unit-to-Unit Voice Channel User Ext"),
        0x45 => Some("Unit-to-Unit Answer Request"),
        0x4A => Some("Telephone Interconnect Answer Request"),
        _ => None,
    }
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some((u32::from(*bytes.get(at)?) << 8) | u32::from(*bytes.get(at + 1)?))
}

fn u24_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(
        (u32::from(*bytes.get(at)?) << 16)
            | (u32::from(*bytes.get(at + 1)?) << 8)
            | u32::from(*bytes.get(at + 2)?),
    )
}

/// The Source SUID (WACN 20, SYSID 12, unit 24) as `WACN:SYSID:unit` when it
/// names a radio.
fn mac_home(bytes: &[u8], at: usize) -> Option<String> {
    let unit = u24_at(bytes, at + 4)?;
    if unit == 0 || unit >= 0xFF_FFFC {
        return None;
    }
    let wacn = (u32::from(*bytes.get(at)?) << 12)
        | (u32::from(*bytes.get(at + 1)?) << 4)
        | (u32::from(*bytes.get(at + 2)?) >> 4);
    let sysid = ((u32::from(*bytes.get(at + 2)?) & 0x0F) << 8) | u32::from(*bytes.get(at + 3)?);
    Some(format!("wacn={wacn} sysid={sysid} unit={unit}"))
}

/// Fixed vendor message lengths from the Motorola/Harris/Tait MAC tables.
fn vendor_segment_len(opcode: u8, mfid: u8, declared: usize) -> Option<usize> {
    match mfid {
        0x90 => match opcode {
            // Length-coded Motorola messages use their length octet.
            0x81 | 0x82 | 0x85 | 0x89 | 0x8B | 0x8F | 0x91 | 0x95 => {
                (declared > 0).then_some(declared)
            }
            0xA0 => Some(if declared >= 3 { declared } else { 16 }),
            0xBF => Some(if declared > 0 { declared } else { 3 }),
            0x80 => Some(8),
            0x83 => Some(7),
            0x84 => Some(11),
            0xA3 => Some(11),
            0xA4 => Some(13),
            0xA5 => Some(11),
            0xA6 | 0xA7 => Some(11),
            0xA8 => Some(10),
            _ => None,
        },
        0xA4 => match opcode {
            0xA0 => Some(9),
            0xAA => Some(17),
            0xAC => Some(12),
            _ => (declared > 0).then_some(declared),
        },
        0xD8 => {
            if opcode == 0xB5 {
                Some(5)
            } else {
                (declared > 0).then_some(declared)
            }
        }
        _ => {
            if opcode == 0x88 {
                Some(5)
            } else if opcode == 0x90 {
                Some(7)
            } else {
                None
            }
        }
    }
}

/// The length of the MAC segment at `pos`, or None when it cannot be read.
fn mac_segment_len(bytes: &[u8], pos: usize, capacity: usize) -> Option<usize> {
    let opcode = *bytes.get(pos)?;
    let second = bytes.get(pos + 1).copied().unwrap_or(0);
    let length = match opcode {
        0x08 | 0x10 => usize::from(second & 0x3F),
        0x11 => 2 + 2 * (usize::from(second & 0x03) + 1),
        0x12 => 2 + 3 * (usize::from(second & 0x03) + 1),
        0x80..=0xBF => {
            let mfid = bytes.get(pos + 1).copied().unwrap_or(0);
            let len_octet = bytes.get(pos + 2).copied()?;
            // The legacy shifted L3Harris GPS form `80 AA A4 <len>` has a
            // leading 0x80 octet and a length counting from the MCO octet.
            if opcode == 0x80 && mfid == 0xAA && len_octet == 0xA4 {
                let shifted = usize::from(bytes.get(pos + 3).copied().unwrap_or(0) & 0x3F);
                return Some(if shifted > 0 { 1 + shifted } else { 18 });
            }
            let declared = usize::from(len_octet & 0x3F);
            vendor_segment_len(opcode, mfid, declared)
                .or((declared > 0).then_some(declared))
                .unwrap_or(capacity)
        }
        _ => mac_len(opcode)?,
    };
    (length > 0).then_some(length)
}

/// What a MAC payload says, for the frame text and structured metadata.
struct MacSummary {
    text: String,
    talkgroup: Option<u32>,
    destination_id: Option<u32>,
    source_id: Option<u32>,
    channel: Option<u16>,
    frequency_hz: Option<u64>,
    uplink_hz: Option<u64>,
    wacn: Option<u32>,
    system_id: Option<u16>,
    rfss_id: Option<u8>,
    site_id: Option<u8>,
    lra: Option<u8>,
    nac: Option<u16>,
    source_alias: Option<String>,
    source_alias_rid: Option<u32>,
    latitude: Option<f64>,
    longitude: Option<f64>,
    speed_kmh: Option<f64>,
    bearing_deg: Option<u16>,
    emergency: Option<bool>,
    encrypted: Option<bool>,
}

/// Apply P25 service options flags: bit 7 emergency, bit 6 encrypted.
fn mark_service_flags(service: u8, emergency: &mut Option<bool>, encrypted: &mut Option<bool>) {
    if service & 0x80 != 0 {
        *emergency = Some(true);
    }
    if service & 0x40 != 0 {
        *encrypted = Some(true);
    }
}

/// The MAC PDU header octet names: the top three bits are the PDU opcode,
/// the next three the MAC offset, the low two reserved.
fn mac_pdu_name(byte: u8) -> Option<&'static str> {
    match (byte >> 5) & 0x07 {
        1 => Some("PTT"),
        2 => Some("END"),
        3 => Some("IDLE"),
        4 => Some("ACTIVE"),
        6 => Some("HANGTIME"),
        _ => None,
    }
}

/// Parse a standard / VHF-UHF / TDMA MAC IDENTIFIER UPDATE (opcodes 0x7D,
/// 0x74, 0x73) and store the band in `state`.  The eight data octets after
/// the opcode match TIA-102 BBAC and the Phase 1 TSBK 0x3D/0x34/0x33 field
/// layouts: id nibble, bandwidth/channel-type nibble, sign and transmit
/// offset, channel spacing, base frequency (5 Hz units).
fn parse_iden_update(
    bytes: &[u8],
    pos: usize,
    opcode: u8,
    state: &mut P25p2State,
) -> Option<String> {
    let b = |at: usize| bytes.get(pos + at).map(|v| u32::from(*v));
    let b0 = b(1)?;
    let b1 = b(2)?;
    let b2 = b(3)?;
    let b3 = b(4)?;
    let b4 = b(5)?;
    let b5 = b(6)?;
    let b6 = b(7)?;
    let b7 = b(8)?;
    let id = ((b0 >> 4) & 0x0F) as usize;
    let base_units = (b4 << 24) | (b5 << 16) | (b6 << 8) | b7;
    let spacing_units = ((b2 & 0x03) << 8) | b3;
    let spacing_hz = spacing_units * 125;
    let base_hz = u64::from(base_units) * 5;
    let (label, sign, tx_raw, timeslots) = match opcode {
        0x7D => {
            // Standard IDEN_UP: 8-bit transmit offset in 250 kHz units.
            let sign = (b1 >> 2) & 1 != 0;
            let tx_raw = ((b1 & 0x03) << 6) | (b2 >> 2);
            ("IDEN_UP", sign, tx_raw, 1u8)
        }
        0x74 | 0x73 => {
            // VUHF / TDMA abbreviated: 13-bit offset in spacing units; the
            // low nibble is bandwidth (VUHF) or channel type (TDMA).
            let sign = (b1 >> 7) & 1 != 0;
            let tx_raw = ((b1 & 0x7F) << 6) | (b2 >> 2);
            let kind = b0 & 0x0F;
            if opcode == 0x73 {
                let slots = match kind {
                    3 | 5 => 2,
                    4 => 4,
                    _ => 1,
                };
                ("IDEN_UP_TDMA", sign, tx_raw, slots)
            } else {
                ("IDEN_UP_VU", sign, tx_raw, 1)
            }
        }
        _ => return None,
    };
    let magnitude = if opcode == 0x7D {
        i64::from(tx_raw) * 250_000
    } else {
        i64::from(tx_raw) * i64::from(spacing_hz)
    };
    let offset_hz = if sign { magnitude } else { -magnitude };
    let iden = Iden {
        base_hz,
        spacing_hz,
        offset_hz,
        timeslots,
    };
    if id < state.idens.len() {
        state.idens[id] = Some(iden);
    }
    Some(format!(
        "{label} id={id} base={base_hz} spacing={spacing_hz} offset={offset_hz} slots={timeslots}"
    ))
}

/// Read an MSB-first bit field aligned like TIA-102 MAC structures: bit 0 is
/// the opcode octet, so bit 8 is the first data octet after it.
fn mac_bits(bytes: &[u8], pos: usize, start_bit: usize, count: usize) -> u32 {
    let mut value = 0u32;
    for i in 0..count {
        let bit = start_bit + i;
        let byte = bytes.get(pos + bit / 8).copied().unwrap_or(0);
        let shift = 7 - (bit % 8);
        value = (value << 1) | u32::from((byte >> shift) & 1);
    }
    value
}

/// Resolve a channel number against the learned band table.
fn resolve_channel(idens: &[Option<Iden>; 16], channel: u16) -> (Option<u64>, Option<u64>) {
    if channel == 0 || channel == 0xFFFF {
        return (None, None);
    }
    (
        channel_frequency(idens, channel),
        uplink_frequency(idens, channel),
    )
}

/// Append the resolved frequencies to a grant message and return them.
fn with_frequency(
    mut text: String,
    idens: &[Option<Iden>; 16],
    channel: u16,
    explicit_uplink: Option<u16>,
) -> (String, Option<u64>, Option<u64>) {
    let (frequency, offset_uplink) = resolve_channel(idens, channel);
    let explicit = explicit_uplink
        .filter(|other| *other != 0 && *other != 0xFFFF && *other != channel)
        .and_then(|other| channel_frequency(idens, other));
    let uplink = explicit.or(offset_uplink);
    if let Some(frequency) = frequency {
        text.push_str(&format!(" freq_hz={frequency}"));
    }
    if let Some(uplink) = uplink {
        text.push_str(&format!(" uplink_hz={uplink}"));
    }
    (text, frequency, uplink)
}

fn vendor_range(first_octet: usize, count: usize, length: usize) -> bool {
    first_octet >= 1 && first_octet + count - 1 <= length
}

fn vendor_u8(bytes: &[u8], pos: usize, first_octet: usize, length: usize) -> Option<u8> {
    vendor_range(first_octet, 1, length)
        .then(|| bytes.get(pos + first_octet - 1).copied())
        .flatten()
}

fn vendor_u16(bytes: &[u8], pos: usize, first_octet: usize, length: usize) -> Option<u16> {
    if !vendor_range(first_octet, 2, length) {
        return None;
    }
    let at = pos + first_octet - 1;
    Some(u16::from(*bytes.get(at)?) << 8 | u16::from(*bytes.get(at + 1)?))
}

fn vendor_u24(bytes: &[u8], pos: usize, first_octet: usize, length: usize) -> Option<u32> {
    if !vendor_range(first_octet, 3, length) {
        return None;
    }
    let at = pos + first_octet - 1;
    Some(
        (u32::from(*bytes.get(at)?) << 16)
            | (u32::from(*bytes.get(at + 1)?) << 8)
            | u32::from(*bytes.get(at + 2)?),
    )
}

fn append_frequency_text(
    text: &mut String,
    idens: &[Option<Iden>; 16],
    channel: u16,
) -> (Option<u64>, Option<u64>) {
    if channel == 0 || channel == 0xFFFF {
        return (None, None);
    }
    let frequency = channel_frequency(idens, channel);
    let uplink = uplink_frequency(idens, channel);
    if let Some(frequency) = frequency {
        text.push_str(&format!(" freq_hz={frequency}"));
    }
    if let Some(uplink) = uplink {
        text.push_str(&format!(" uplink_hz={uplink}"));
    }
    (frequency, uplink)
}

/// Motorola APX talker-alias octet unscrambling table (Ilya Smirnov's
/// SDRTrunk "voodoo" code, as used by dsd-neo).
const MOTO_ALIAS_LUT: [u8; 256] = [
    0xD2, 0xF6, 0xD4, 0x2B, 0x63, 0x49, 0x94, 0x5E, 0xA7, 0x5C, 0x70, 0x69, 0xF7, 0x08, 0xB1, 0x7D,
    0x38, 0xCF, 0xCC, 0xD8, 0x51, 0x8F, 0xD5, 0x93, 0x6A, 0xF3, 0xEF, 0x7E, 0xFB, 0x64, 0xF4, 0x35,
    0x27, 0x07, 0x31, 0x14, 0x87, 0x98, 0x76, 0x34, 0xCA, 0x92, 0x33, 0x1B, 0x4F, 0x8C, 0x09, 0x40,
    0x32, 0x36, 0x77, 0x12, 0xD3, 0xC3, 0x01, 0xAB, 0x72, 0x81, 0x95, 0xC9, 0xC0, 0xE9, 0x65, 0x52,
    0x24, 0x30, 0x1C, 0xDB, 0x88, 0xE8, 0x97, 0x9D, 0x58, 0x26, 0x04, 0x39, 0xAC, 0x2A, 0x9E, 0xAA,
    0x25, 0xD7, 0xCE, 0xEB, 0x96, 0xF5, 0x0E, 0x8D, 0xDC, 0xA9, 0x2F, 0xDD, 0x1F, 0xEA, 0x91, 0xB7,
    0xD6, 0x89, 0x8B, 0xD1, 0xB0, 0x99, 0x13, 0x7A, 0xE7, 0x9A, 0xB5, 0x86, 0xFF, 0x46, 0x85, 0xB2,
    0x73, 0xDA, 0xBF, 0xD0, 0x71, 0xCB, 0x4D, 0x80, 0x15, 0x67, 0x16, 0x1A, 0x20, 0x8E, 0x45, 0x3E,
    0xF2, 0x2E, 0x66, 0x90, 0x74, 0x8A, 0x6F, 0x78, 0xBB, 0x53, 0x03, 0x11, 0x68, 0xCD, 0x44, 0x17,
    0x28, 0x5F, 0x1E, 0x84, 0x75, 0x79, 0x6E, 0x9B, 0x2C, 0xBE, 0x62, 0x2D, 0xF1, 0x7C, 0xB8, 0x83,
    0xD9, 0x4E, 0x6D, 0x02, 0x61, 0x3D, 0xA8, 0x06, 0xB9, 0xF8, 0x9C, 0x37, 0x3A, 0x23, 0xC1, 0x50,
    0xED, 0x9F, 0xAF, 0x3B, 0xBD, 0x82, 0xBA, 0xA0, 0xDF, 0xC2, 0x47, 0x22, 0xF0, 0xEE, 0xA1, 0xFE,
    0xA2, 0x10, 0x5B, 0x48, 0x57, 0xA3, 0x05, 0x60, 0x7B, 0x0D, 0xF9, 0x6C, 0xB3, 0x56, 0x4C, 0xBC,
    0x29, 0xA4, 0x0F, 0xEC, 0xB6, 0xA5, 0xA6, 0x3C, 0x7F, 0x6B, 0xB4, 0x21, 0xAD, 0xAE, 0xC4, 0xC8,
    0xC5, 0x5D, 0xDE, 0xE0, 0x1D, 0x19, 0x4B, 0xC6, 0x0C, 0x3F, 0x5A, 0xC7, 0xE1, 0x59, 0x55, 0x54,
    0x4A, 0x43, 0x42, 0xE2, 0xE3, 0xFA, 0x00, 0xE4, 0xE5, 0x18, 0x41, 0x0B, 0x0A, 0xE6, 0xFC, 0xFD,
];

const APX_ALIAS_RECORD_START: usize = 72;
const APX_ALIAS_HEADER_BITS: usize = 136;
const APX_ALIAS_BLOCK_BITS: usize = 100;
const APX_ALIAS_MAX_OCTETS: usize = 200;
const APX_ALIAS_MAX_BLOCKS: usize = 32;

fn bits_value(bits: &[bool], start: usize, count: usize) -> Option<u32> {
    let slice = bits.get(start..start + count)?;
    Some(
        slice
            .iter()
            .fold(0u32, |acc, &bit| (acc << 1) | u32::from(bit)),
    )
}

/// Unpack up to 136 alias bits from the MAC message bytes starting at the
/// opcode, honouring the message's length octet (capped to 17 octets).
fn apx_lc_bits(bytes: &[u8], pos: usize) -> Vec<bool> {
    let declared = usize::from(bytes.get(pos + 2).copied().unwrap_or(0));
    let take = declared.min(17).min(bytes.len().saturating_sub(pos));
    let mut bits = vec![false; APX_ALIAS_HEADER_BITS];
    for (index, &byte) in bytes[pos..pos + take].iter().enumerate() {
        for bit in 0..8 {
            bits[index * 8 + bit] = (byte >> (7 - bit)) & 1 != 0;
        }
    }
    bits
}

fn apx_store_header(lc_bits: &[bool]) -> Vec<bool> {
    let mut store = vec![false; APX_ALIAS_HEADER_BITS];
    if lc_bits.len() >= 16 {
        store[..16].copy_from_slice(&lc_bits[..16]);
    }
    if lc_bits.len() >= 56 {
        store[16..48].copy_from_slice(&lc_bits[24..56]);
        store[56..].copy_from_slice(&lc_bits[56..]);
    }
    store
}

/// Number of record bits (FQ-SUID, alias octets and CRC-16) up to the first
/// length whose CRC validates, else through the last non-zero word.
fn apx_record_bits(store: &[bool], extent_end: usize) -> usize {
    let first_word = APX_ALIAS_RECORD_START + 56;
    if extent_end < first_word + 16 {
        return 56;
    }
    let max_words = (extent_end - first_word) / 16;
    let mut min_words = 1usize;
    for word in 0..max_words {
        if bits_value(store, first_word + word * 16, 16).unwrap_or(0) != 0 {
            min_words = word + 1;
        }
    }
    for words in min_words..=max_words {
        if words.saturating_mul(2).saturating_sub(2) > APX_ALIAS_MAX_OCTETS {
            break;
        }
        let num_bits = 56 + 16 * words;
        let crc_ext =
            bits_value(store, APX_ALIAS_RECORD_START + num_bits - 16, 16).unwrap_or(0) as u16;
        let Some(covered) =
            store.get(APX_ALIAS_RECORD_START..APX_ALIAS_RECORD_START + num_bits - 16)
        else {
            continue;
        };
        if crc16_lb(covered) == crc_ext {
            return num_bits;
        }
    }
    56 + 16 * min_words
}

fn apx_alias_unscramble(encoded: &[u8], num_bytes: usize) -> Vec<u8> {
    let mut decoded = vec![0u8; encoded.len()];
    let mut accumulator = num_bytes as u16;
    let limit = num_bytes.min(encoded.len());
    for i in 0..limit {
        let accum_mult = accumulator.wrapping_mul(293).wrapping_add(0x72E9);
        let lut = MOTO_ALIAS_LUT[usize::from(encoded[i])];
        let mult1 = lut.wrapping_sub((accum_mult >> 8) as u8);
        let mut mult2: u8 = 1;
        let mut shortstop = (accum_mult as u8) | 0x01;
        let increment = shortstop.wrapping_shl(1);
        for _ in 0..256 {
            if shortstop == 1 {
                break;
            }
            shortstop = shortstop.wrapping_add(increment);
            mult2 = mult2.wrapping_add(2);
        }
        decoded[i] = mult1.wrapping_mul(mult2);
        accumulator = accumulator.wrapping_add(u16::from(encoded[i]) + 1);
    }
    decoded
}

fn apx_alias_utf16(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| (u16::from(pair[0]) << 8) | u16::from(pair[1]))
        .collect();
    let mut text = String::new();
    for scalar in char::decode_utf16(units) {
        let ch = scalar.unwrap_or('\u{FFFD}');
        if ch.is_control() {
            text.push(' ');
        } else {
            text.push(ch);
        }
    }
    text.trim().to_string()
}

/// Decode a CRC-valid APX alias record.  Returns `(WACN, SYSID, RID, alias)`.
fn decode_apx_alias_record(store: &[bool], num_bits: usize) -> Option<(u32, u32, u32, String)> {
    if num_bits < 72 {
        return None;
    }
    let alias_octets = (num_bits / 8).checked_sub(9)?;
    if alias_octets > APX_ALIAS_MAX_OCTETS {
        return None;
    }
    let crc_ext = bits_value(store, APX_ALIAS_RECORD_START + num_bits - 16, 16)? as u16;
    let covered = store.get(APX_ALIAS_RECORD_START..APX_ALIAS_RECORD_START + num_bits - 16)?;
    if crc16_lb(covered) != crc_ext {
        return None;
    }
    let wacn = bits_value(store, APX_ALIAS_RECORD_START, 20)?;
    let sysid = bits_value(store, APX_ALIAS_RECORD_START + 20, 12)?;
    let rid = bits_value(store, APX_ALIAS_RECORD_START + 32, 24)?;
    let mut encoded = Vec::with_capacity(alias_octets);
    let mut ptr = APX_ALIAS_RECORD_START + 56;
    for _ in 0..alias_octets {
        encoded.push(bits_value(store, ptr, 8)? as u8);
        ptr += 8;
    }
    let decoded = apx_alias_unscramble(&encoded, alias_octets);
    Some((wacn, sysid, rid, apx_alias_utf16(&decoded)))
}

fn handle_apx_alias_header(
    bytes: &[u8],
    pos: usize,
    slot: usize,
    aliases: &mut [ApxAliasRx; 2],
) -> String {
    let lc_bits = apx_lc_bits(bytes, pos);
    let ta_len = bits_value(&lc_bits, 40, 8).unwrap_or(0) as usize;
    let sequence = bits_value(&lc_bits, 64, 4).unwrap_or(0) as u8;
    let rx = &mut aliases[slot & 1];
    if rx.valid && rx.sequence == sequence && rx.block_count == ta_len && rx.header == lc_bits {
        return format!("Motorola Talker Alias Header repeat sn={sequence:X} blocks={ta_len}");
    }
    *rx = ApxAliasRx::default();
    if ta_len == 0 || ta_len > APX_ALIAS_MAX_BLOCKS {
        return format!("Motorola Talker Alias Header invalid sn={sequence:X} blocks={ta_len}");
    }
    rx.valid = true;
    rx.sequence = sequence;
    rx.block_count = ta_len;
    rx.header = lc_bits.clone();
    rx.store = vec![false; APX_ALIAS_HEADER_BITS + ta_len * APX_ALIAS_BLOCK_BITS];
    let header_store = apx_store_header(&lc_bits);
    rx.store[..header_store.len()].copy_from_slice(&header_store);
    rx.seen = vec![false; ta_len + 1];
    format!("Motorola Talker Alias Header sn={sequence:X} blocks={ta_len}")
}

fn handle_apx_alias_block(
    bytes: &[u8],
    pos: usize,
    slot: usize,
    aliases: &mut [ApxAliasRx; 2],
    last_alias: &mut Option<(u32, String)>,
    alias_summary: &mut Option<String>,
    alias_rid: &mut Option<u32>,
) -> String {
    let lc_bits = apx_lc_bits(bytes, pos);
    let block_num = bits_value(&lc_bits, 24, 8).unwrap_or(0) as usize;
    let sequence = bits_value(&lc_bits, 32, 4).unwrap_or(0) as u8;
    let rx = &mut aliases[slot & 1];
    if !rx.valid {
        *rx = ApxAliasRx::default();
        return format!(
            "Motorola Talker Alias Blocks missing header bn={block_num} sn={sequence:X}"
        );
    }
    if sequence != rx.sequence || block_num == 0 || block_num > rx.block_count {
        *rx = ApxAliasRx::default();
        return format!(
            "Motorola Talker Alias Blocks sequence/block mismatch bn={block_num} sn={sequence:X}"
        );
    }
    let offset = APX_ALIAS_HEADER_BITS + (block_num - 1) * APX_ALIAS_BLOCK_BITS;
    if offset + APX_ALIAS_BLOCK_BITS > rx.store.len() {
        *rx = ApxAliasRx::default();
        return "Motorola Talker Alias Blocks overflow".to_string();
    }
    rx.store[offset..offset + APX_ALIAS_BLOCK_BITS].copy_from_slice(&lc_bits[36..136]);
    rx.seen[block_num] = true;
    let complete = (1..=rx.block_count).all(|bn| rx.seen[bn]);
    if !complete {
        return format!(
            "Motorola Talker Alias Blocks bn={block_num}/{} sn={sequence:X}",
            rx.block_count
        );
    }
    let done = std::mem::take(rx);
    let extent_end =
        (APX_ALIAS_HEADER_BITS + done.block_count * APX_ALIAS_BLOCK_BITS).min(done.store.len());
    let num_bits = apx_record_bits(&done.store, extent_end);
    match decode_apx_alias_record(&done.store, num_bits) {
        Some((wacn, sysid, rid, alias)) => {
            let alias = alias.trim().to_string();
            if !alias.is_empty() {
                *alias_summary = Some(alias.clone());
                *alias_rid = Some(rid);
                *last_alias = Some((rid, alias.clone()));
            }
            format!(
                "Motorola Talker Alias wacn=0x{wacn:05X} sysid=0x{sysid:03X} rid={rid} alias=\"{alias}\""
            )
        }
        None => format!("Motorola Talker Alias decode failed (crc or length) bits={num_bits}"),
    }
}

/// Motorola (MFID 0x90) vendor MAC messages.
#[allow(clippy::too_many_arguments)]
fn decode_motorola_vendor(
    bytes: &[u8],
    pos: usize,
    opcode: u8,
    length: usize,
    slot: usize,
    idens: &[Option<Iden>; 16],
    aliases: &mut [ApxAliasRx; 2],
    last_alias: &mut Option<(u32, String)>,
    alias_summary: &mut Option<String>,
    alias_rid: &mut Option<u32>,
    destination_id: &mut Option<u32>,
    source_id: &mut Option<u32>,
    talkgroup: &mut Option<u32>,
    channel_summary: &mut Option<u16>,
    frequency_summary: &mut Option<u64>,
    uplink_summary: &mut Option<u64>,
    emergency_summary: &mut Option<bool>,
    encrypted_summary: &mut Option<bool>,
) -> String {
    match opcode {
        0x91 => handle_apx_alias_header(bytes, pos, slot, aliases),
        0x95 => handle_apx_alias_block(
            bytes,
            pos,
            slot,
            aliases,
            last_alias,
            alias_summary,
            alias_rid,
        ),
        0x80 => {
            let svc = vendor_u8(bytes, pos, 3, length).unwrap_or(0);
            mark_service_flags(svc, emergency_summary, encrypted_summary);
            let group = vendor_u16(bytes, pos, 4, length).unwrap_or(0);
            let source = vendor_u24(bytes, pos, 6, length).unwrap_or(0);
            *talkgroup = Some(u32::from(group));
            *destination_id = Some(u32::from(group));
            *source_id = Some(source);
            format!("Motorola Group Regroup Voice User tg={group} src={source} svc=0x{svc:02X}")
        }
        0xA0 => {
            let declared = usize::from(bytes.get(pos + 2).copied().unwrap_or(0) & 0x3F);
            if (declared != 16 && declared != 0) || length < 16 {
                return format!(
                    "Motorola Group Regroup Voice Extended not decoded (len={declared})"
                );
            }
            let svc = vendor_u8(bytes, pos, 4, length).unwrap_or(0);
            mark_service_flags(svc, emergency_summary, encrypted_summary);
            let group = vendor_u16(bytes, pos, 5, length).unwrap_or(0);
            let source = vendor_u24(bytes, pos, 7, length).unwrap_or(0);
            let home = mac_home(bytes, pos + 9);
            *talkgroup = Some(u32::from(group));
            *destination_id = Some(u32::from(group));
            *source_id = Some(source);
            let mut text = format!(
                "Motorola Group Regroup Voice User Extended tg={group} src={source} svc=0x{svc:02X}"
            );
            if declared == 16
                && let Some(home) = home
            {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        }
        0xA3 => {
            let svc = vendor_u8(bytes, pos, 4, length).unwrap_or(0);
            mark_service_flags(svc, emergency_summary, encrypted_summary);
            let channel = vendor_u16(bytes, pos, 5, length).unwrap_or(0);
            let group = vendor_u16(bytes, pos, 7, length).unwrap_or(0);
            let source = vendor_u24(bytes, pos, 9, length).unwrap_or(0);
            *talkgroup = Some(u32::from(group));
            *destination_id = Some(u32::from(group));
            *source_id = Some(source);
            if channel != 0 && channel != 0xFFFF {
                *channel_summary = Some(channel);
            }
            let mut text = format!(
                "Motorola Group Regroup Channel Grant Implicit tg={group} ch=0x{channel:04X} src={source} svc=0x{svc:02X}"
            );
            let (frequency, uplink) = append_frequency_text(&mut text, idens, channel);
            if frequency.is_some() {
                *frequency_summary = frequency;
            }
            if uplink.is_some() {
                *uplink_summary = uplink;
            }
            text
        }
        0xA4 => {
            let svc = vendor_u8(bytes, pos, 4, length).unwrap_or(0);
            mark_service_flags(svc, emergency_summary, encrypted_summary);
            let channel = vendor_u16(bytes, pos, 5, length).unwrap_or(0);
            let channel_r = vendor_u16(bytes, pos, 7, length).unwrap_or(0);
            let group = vendor_u16(bytes, pos, 9, length).unwrap_or(0);
            let source = vendor_u24(bytes, pos, 11, length).unwrap_or(0);
            *talkgroup = Some(u32::from(group));
            *destination_id = Some(u32::from(group));
            *source_id = Some(source);
            if channel != 0 && channel != 0xFFFF {
                *channel_summary = Some(channel);
            }
            let (frequency, offset_uplink) = resolve_channel(idens, channel);
            let uplink = if channel_r != 0 && channel_r != 0xFFFF && channel_r != channel {
                channel_frequency(idens, channel_r)
            } else {
                offset_uplink
            };
            let mut text = format!(
                "Motorola Group Regroup Channel Grant Explicit tg={group} ch=0x{channel:04X} ch_r=0x{channel_r:04X} src={source} svc=0x{svc:02X}"
            );
            if let Some(frequency) = frequency {
                text.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink {
                text.push_str(&format!(" uplink_hz={uplink}"));
            }
            if frequency.is_some() {
                *frequency_summary = frequency;
            }
            if uplink.is_some() {
                *uplink_summary = uplink;
            }
            text
        }
        0xA5 => {
            let channel_a = vendor_u16(bytes, pos, 4, length).unwrap_or(0);
            let group_a = vendor_u16(bytes, pos, 6, length).unwrap_or(0);
            let channel_b = vendor_u16(bytes, pos, 8, length).unwrap_or(0);
            let group_b = vendor_u16(bytes, pos, 10, length).unwrap_or(0);
            *talkgroup = Some(u32::from(group_a));
            *destination_id = Some(u32::from(group_a));
            if channel_a != 0 && channel_a != 0xFFFF {
                *channel_summary = Some(channel_a);
            }
            let mut text = format!(
                "Motorola Group Regroup Channel Grant Update tg={group_a} ch=0x{channel_a:04X} tg_b={group_b} ch_b=0x{channel_b:04X}"
            );
            let (frequency, uplink) = append_frequency_text(&mut text, idens, channel_a);
            if frequency.is_some() {
                *frequency_summary = frequency;
            }
            if uplink.is_some() {
                *uplink_summary = uplink;
            }
            text
        }
        0x83 => {
            let svc = vendor_u8(bytes, pos, 3, length).unwrap_or(0);
            mark_service_flags(svc, emergency_summary, encrypted_summary);
            let sg = vendor_u16(bytes, pos, 4, length).unwrap_or(0);
            let channel = vendor_u16(bytes, pos, 6, length).unwrap_or(0);
            *talkgroup = Some(u32::from(sg));
            *destination_id = Some(u32::from(sg));
            if channel != 0 && channel != 0xFFFF {
                *channel_summary = Some(channel);
            }
            let mut text = format!(
                "Motorola Group Regroup Voice Channel Update tg={sg} ch=0x{channel:04X} svc=0x{svc:02X}"
            );
            let (frequency, uplink) = append_frequency_text(&mut text, idens, channel);
            if frequency.is_some() {
                *frequency_summary = frequency;
            }
            if uplink.is_some() {
                *uplink_summary = uplink;
            }
            text
        }
        0x82 | 0x8F => {
            let (status, offsets): (Option<u8>, &[usize]) = if opcode == 0x82 {
                (None, &[5, 8, 12, 15])
            } else {
                (vendor_u8(bytes, pos, 4, length), &[6, 9, 13, 16])
            };
            let mut radios = Vec::new();
            for &first in offsets {
                if let Some(radio) = vendor_u24(bytes, pos, first, length) {
                    radios.push(radio.to_string());
                }
            }
            if radios.is_empty() {
                radios.push("NONE".to_string());
            }
            let list = radios.join(", ");
            match status {
                Some(status) => format!(
                    "Motorola Active Group Radios op=0x{opcode:02X} status=0x{status:02X} radios=[{list}]"
                ),
                None => format!("Motorola Active Group Radios op=0x{opcode:02X} radios=[{list}]"),
            }
        }
        0x85 => {
            // System Broadcast (BSI): six octets of base-48 text.
            let mut packed = 0u64;
            let mut available = true;
            for i in 0..6 {
                if !vendor_range(4 + i, 1, length) {
                    available = false;
                    break;
                }
                packed = (packed << 8) | u64::from(bytes[pos + 4 + i - 1]);
            }
            let mut bsi = String::new();
            if available {
                for shift in [42u32, 36, 30, 24, 18, 12, 6, 0] {
                    let ch = ((packed >> shift) & 0x3F) as u8;
                    if ch != 0 {
                        bsi.push(char::from(ch + 43));
                    }
                }
            }
            format!("Motorola System Broadcast BSI=\"{bsi}\"")
        }
        0xBF => {
            let raw_end = (pos + length).min(bytes.len());
            let raw = hex_bytes(&bytes[pos..raw_end]);
            format!("Motorola Active Group Feature Active msg={raw}")
        }
        0xA6 | 0xA7 => {
            let flags = vendor_u8(bytes, pos, 4, length).unwrap_or(0);
            let has_addl = flags & 0x80 != 0;
            let svc_type = flags & 0x3F;
            let reason = vendor_u8(bytes, pos, 5, length).unwrap_or(0);
            let addl = vendor_u24(bytes, pos, 6, length).unwrap_or(0);
            let target = vendor_u24(bytes, pos, 9, length).unwrap_or(0);
            *destination_id = Some(target);
            let label = if opcode == 0xA7 { "Deny" } else { "Queued" };
            let mut text = format!(
                "Motorola {label} Response svc=0x{svc_type:02X} reason=0x{reason:02X} target={target}"
            );
            if has_addl {
                text.push_str(&format!(" addl=0x{addl:06X}"));
            }
            text
        }
        0xA8 => {
            let svc_type = vendor_u8(bytes, pos, 4, length).unwrap_or(0) & 0x3F;
            let source = vendor_u24(bytes, pos, 5, length).unwrap_or(0);
            let target = vendor_u24(bytes, pos, 8, length).unwrap_or(0);
            *source_id = Some(source);
            *destination_id = Some(target);
            format!(
                "Motorola Acknowledge Response svc=0x{svc_type:02X} target={target} src={source}"
            )
        }
        0x81 | 0x89 => {
            let declared = usize::from(bytes.get(pos + 2).copied().unwrap_or(0) & 0x3F);
            let label = if opcode == 0x81 { "Add" } else { "Delete" };
            if declared < 5 || declared > length {
                return format!("Motorola Group Regroup {label} Command invalid len={declared}");
            }
            let sg = vendor_u16(bytes, pos, 4, declared).unwrap_or(0);
            let pairs = (declared - 5) / 2;
            let mut groups = Vec::new();
            for wi in 0..pairs {
                if let Some(wg) = vendor_u16(bytes, pos, 6 + wi * 2, declared) {
                    if wg != 0 {
                        groups.push(wg.to_string());
                    }
                }
            }
            format!(
                "Motorola Group Regroup {label} Command sg={sg} wg=[{}]",
                groups.join(", ")
            )
        }
        0x84 => {
            let function = vendor_u16(bytes, pos, 4, length).unwrap_or(0);
            let class_id = function >> 8;
            let operand = function & 0xFF;
            let argument = vendor_u24(bytes, pos, 6, length).unwrap_or(0);
            let target = vendor_u24(bytes, pos, 9, length).unwrap_or(0);
            *destination_id = Some(target);
            format!(
                "Motorola Group Regroup Extended Function Command class=0x{class_id:02X} operand=0x{operand:02X} argument={argument} target={target}"
            )
        }
        0x8B => {
            let mut parts = Vec::new();
            let mut first = None;
            for first_octet in [5usize, 8, 11, 14] {
                let Some(channel) = vendor_u16(bytes, pos, first_octet, length) else {
                    continue;
                };
                if channel == 0 || channel == 0xFFFF {
                    continue;
                }
                let mut piece = format!("ch=0x{channel:04X}");
                let (frequency, _) = append_frequency_text(&mut piece, idens, channel);
                if first.is_none() {
                    first = Some((channel, frequency));
                }
                parts.push(piece);
            }
            if let Some((channel, frequency)) = first {
                *channel_summary = Some(channel);
                if frequency.is_some() {
                    *frequency_summary = frequency;
                }
            }
            if parts.is_empty() {
                "Motorola TDMA Data Channel not active".to_string()
            } else {
                format!("Motorola TDMA Data Channel {}", parts.join(" "))
            }
        }
        _ => format!("Motorola op=0x{opcode:02X} len={length}"),
    }
}

/// Tait (MFID 0xD8) vendor MAC messages.
fn decode_tait_vendor(bytes: &[u8], pos: usize, opcode: u8, length: usize) -> String {
    match opcode {
        0xB5 => {
            let counter = (u16::from(bytes.get(pos + 3).copied().unwrap_or(0)) << 8
                | u16::from(bytes.get(pos + 4).copied().unwrap_or(0)))
                & 0x1FFF;
            format!("Tait Micro Slot Counter sc=0x{counter:04X} ({counter})")
        }
        _ => {
            let declared = usize::from(bytes.get(pos + 2).copied().unwrap_or(0) & 0x3F);
            let end = (pos + declared.min(length).max(3)).min(bytes.len());
            let payload = if pos + 3 < end {
                hex_bytes(&bytes[pos + 3..end])
            } else {
                String::new()
            };
            format!("Tait op=0x{opcode:02X} payload={payload}")
        }
    }
}

struct HarrisGpsDecoded {
    text: String,
    latitude: Option<f64>,
    longitude: Option<f64>,
    speed_kmh: Option<f64>,
    bearing_deg: Option<u16>,
    emergency: Option<bool>,
}

fn decode_harris_gps_body(body: &[u8]) -> HarrisGpsDecoded {
    if body.len() < 14 {
        return HarrisGpsDecoded {
            text: "L3Harris GPS Location invalid: incomplete message".to_string(),
            latitude: None,
            longitude: None,
            speed_kmh: None,
            bearing_deg: None,
            emergency: None,
        };
    }
    let lat_frac = (u32::from(body[0]) << 8) | u32::from(body[1]);
    let lat_south = body[2] >> 7 != 0;
    let lat_min = u32::from(body[2] & 0x7F);
    let lat_deg = u32::from(body[3]);
    let lon_frac = (u32::from(body[4]) << 8) | u32::from(body[5]);
    let lon_west = body[6] >> 7 != 0;
    let lon_min = u32::from(body[6] & 0x7F);
    let lon_deg = u32::from(body[7]);
    let heading_ddeg = (u16::from(body[12] & 0x0F) << 8) | u16::from(body[10]);
    let velocity_dkn = (u16::from(body[12] >> 4) << 8) | u16::from(body[11]);
    let emergency = body[13] >> 6 & 1 != 0;
    let quality = body[13] >> 4 & 3;
    let sats = body[13] & 0x0F;
    let time_s = (u32::from(body[13] >> 7) << 16) | (u32::from(body[8]) << 8) | u32::from(body[9]);
    let dm_valid = |deg: u32, max: u32, min: u32, frac: u32| {
        deg <= max && min <= 59 && frac <= 9999 && (deg < max || (min == 0 && frac == 0))
    };
    if quality == 0 || quality == 3 {
        return HarrisGpsDecoded {
            text: format!(
                "L3Harris GPS Location {}",
                if quality == 0 {
                    "no fix"
                } else {
                    "GPS not enabled"
                }
            ),
            latitude: None,
            longitude: None,
            speed_kmh: None,
            bearing_deg: None,
            emergency: None,
        };
    }
    if !dm_valid(lat_deg, 90, lat_min, lat_frac) || !dm_valid(lon_deg, 180, lon_min, lon_frac) {
        return HarrisGpsDecoded {
            text: "L3Harris GPS Location invalid position".to_string(),
            latitude: None,
            longitude: None,
            speed_kmh: None,
            bearing_deg: None,
            emergency: None,
        };
    }
    let dm_to_e7 = |deg: u32, min: u32, frac: u32, negative: bool| -> i64 {
        let ten_thousandths = min * 10_000 + frac;
        let e7 = i64::from(deg) * 10_000_000 + i64::from((ten_thousandths * 100 + 3) / 6);
        if negative { -e7 } else { e7 }
    };
    let lat_e7 = dm_to_e7(lat_deg, lat_min, lat_frac, lat_south);
    let lon_e7 = dm_to_e7(lon_deg, lon_min, lon_frac, lon_west);
    let speed_kmh = f64::from((u32::from(velocity_dkn) * 1852 + 500) / 1000) / 10.0;
    let heading = if heading_ddeg <= 3599 {
        Some(((heading_ddeg + 5) / 10) % 360)
    } else {
        None
    };
    let mut text = format!(
        "L3Harris GPS Location lat={:.6} lon={:.6} speed={:.1} quality={} sats={}",
        lat_e7 as f64 / 1e7,
        lon_e7 as f64 / 1e7,
        speed_kmh,
        if quality == 2 { "DGPS" } else { "GPS" },
        sats
    );
    if heading.is_some() {
        text.push_str(&format!(
            " heading={}.{}",
            heading_ddeg / 10,
            heading_ddeg % 10
        ));
    }
    if time_s < 86_400 {
        text.push_str(&format!(
            " time={:02}:{:02}:{:02}",
            time_s / 3600,
            (time_s % 3600) / 60,
            time_s % 60
        ));
    }
    if emergency {
        text.push_str(" emergency");
    }
    HarrisGpsDecoded {
        text,
        latitude: Some(lat_e7 as f64 / 1e7),
        longitude: Some(lon_e7 as f64 / 1e7),
        speed_kmh: Some(speed_kmh),
        bearing_deg: heading,
        emergency: emergency.then_some(true),
    }
}

/// L3Harris (MFID 0xA4) vendor MAC messages.
#[allow(clippy::too_many_arguments)]
fn decode_harris_vendor(
    bytes: &[u8],
    pos: usize,
    opcode: u8,
    length: usize,
    idens: &[Option<Iden>; 16],
    alias_summary: &mut Option<String>,
    latitude_summary: &mut Option<f64>,
    longitude_summary: &mut Option<f64>,
    speed_summary: &mut Option<f64>,
    bearing_summary: &mut Option<u16>,
    emergency_summary: &mut Option<bool>,
    destination_id: &mut Option<u32>,
    source_id: &mut Option<u32>,
    channel_summary: &mut Option<u16>,
    frequency_summary: &mut Option<u64>,
    uplink_summary: &mut Option<u64>,
) -> String {
    match opcode {
        0xB0 => {
            let msg_len = length;
            let options = vendor_u8(bytes, pos, 4, msg_len).unwrap_or(0);
            let tga = options >> 5;
            let ssn = options & 0x1F;
            let simulselect = tga & 0x04 != 0;
            let wgid_mode = tga & 0x02 != 0;
            let active = tga & 0x01 != 0;
            let sg = vendor_u16(bytes, pos, 5, msg_len).unwrap_or(0);
            let key = vendor_u16(bytes, pos, 7, msg_len).unwrap_or(0);
            let mut text = format!(
                "L3Harris Group Regroup Explicit Encryption Command {} {} ssn={ssn} sg={sg} key=0x{key:04X}",
                if simulselect { "Simulselect" } else { "Patch" },
                if active { "Active" } else { "Inactive" }
            );
            if wgid_mode {
                let alg = vendor_u8(bytes, pos, 9, msg_len).unwrap_or(0);
                text.push_str(&format!(" alg=0x{alg:02X}"));
                let count = if msg_len >= 11 { (msg_len - 9) / 2 } else { 0 }.min(4);
                let mut groups = Vec::new();
                for i in 0..count {
                    if let Some(wg) = vendor_u16(bytes, pos, 10 + i * 2, msg_len) {
                        if wg != 0 {
                            groups.push(wg.to_string());
                        }
                    }
                }
                text.push_str(&format!(" wgid=[{}]", groups.join(", ")));
            } else {
                let count = if msg_len >= 11 { (msg_len - 8) / 3 } else { 0 }.min(3);
                let mut units = Vec::new();
                for i in 0..count {
                    if let Some(wuid) = vendor_u24(bytes, pos, 9 + i * 3, msg_len) {
                        if wuid != 0 {
                            units.push(wuid.to_string());
                        }
                    }
                }
                text.push_str(&format!(" wuid=[{}]", units.join(", ")));
            }
            text
        }
        0xA8 => {
            let start = pos + 3;
            let end = (pos + length).min(bytes.len());
            let mut alias = String::new();
            if start < end {
                for &byte in &bytes[start..end] {
                    let sanitized = match byte {
                        0 => break,
                        b',' => b'.',
                        0x1A..=0x7E => byte,
                        _ => b' ',
                    };
                    alias.push(char::from(sanitized));
                }
            }
            let alias = alias.trim().to_string();
            if !alias.is_empty() {
                *alias_summary = Some(alias.clone());
            }
            format!("L3Harris Talker Alias alias=\"{alias}\"")
        }
        0xA0 | 0xAC => {
            let channel = vendor_u16(bytes, pos, 5, length).unwrap_or(0);
            let target = vendor_u24(bytes, pos, 7, length).unwrap_or(0);
            let source = if opcode == 0xAC {
                vendor_u24(bytes, pos, 10, length).unwrap_or(0)
            } else {
                0
            };
            *destination_id = Some(target);
            if source != 0 {
                *source_id = Some(source);
            }
            if channel != 0 && channel != 0xFFFF {
                *channel_summary = Some(channel);
            }
            let label = if opcode == 0xAC {
                "Unit-to-Unit"
            } else {
                "Private"
            };
            let mut text =
                format!("L3Harris {label} Data Channel Grant ch=0x{channel:04X} target={target}");
            if source != 0 {
                text.push_str(&format!(" src={source}"));
            }
            let (frequency, uplink) = append_frequency_text(&mut text, idens, channel);
            if frequency.is_some() {
                *frequency_summary = frequency;
            }
            if uplink.is_some() {
                *uplink_summary = uplink;
            }
            text
        }
        0xAA => {
            let declared = usize::from(bytes.get(pos + 2).copied().unwrap_or(0) & 0x3F);
            let start = pos + 3;
            let end = (pos + length).min(bytes.len());
            if declared != 17 || end.saturating_sub(start) < 14 {
                return "L3Harris GPS Location invalid: incomplete message".to_string();
            }
            let decoded = decode_harris_gps_body(&bytes[start..start + 14]);
            *latitude_summary = decoded.latitude;
            *longitude_summary = decoded.longitude;
            *speed_summary = decoded.speed_kmh;
            *bearing_summary = decoded.bearing_deg;
            *emergency_summary = decoded.emergency;
            decoded.text
        }
        0x80 => {
            let declared = usize::from(bytes.get(pos + 3).copied().unwrap_or(0) & 0x3F);
            let start = pos + 4;
            let end = (pos + length).min(bytes.len());
            if declared != 17 || end.saturating_sub(start) < 14 {
                return "L3Harris GPS Location invalid: incomplete message".to_string();
            }
            let decoded = decode_harris_gps_body(&bytes[start..start + 14]);
            *latitude_summary = decoded.latitude;
            *longitude_summary = decoded.longitude;
            *speed_summary = decoded.speed_kmh;
            *bearing_summary = decoded.bearing_deg;
            *emergency_summary = decoded.emergency;
            decoded.text
        }
        _ => format!("L3Harris op=0x{opcode:02X} len={length}"),
    }
}

/// Multi-fragment MAC message opcodes (TIA-102 BBAD-A): the base carries the
/// opcode and first payload octets, continuations use 0x10.
fn is_multifragment_base(opcode: u8) -> bool {
    matches!(
        opcode,
        0x71 | 0xF1 | 0xC7 | 0xCB | 0xCD | 0xCE | 0xCF | 0xD9 | 0xDB | 0xDE | 0xE0
    )
}

fn is_multifragment_opcode(opcode: u8) -> bool {
    is_multifragment_base(opcode) || opcode == 0x10
}

/// Read an assembled fragment octet, bounded by the payload (all but the
/// trailing CRC-16).
fn frag_u8(data: &[u8], idx: usize) -> u8 {
    if idx + 2 >= data.len() { 0 } else { data[idx] }
}

fn frag_u16(data: &[u8], idx: usize) -> u16 {
    (u16::from(frag_u8(data, idx)) << 8) | u16::from(frag_u8(data, idx + 1))
}

fn frag_u24(data: &[u8], idx: usize) -> u32 {
    (u32::from(frag_u8(data, idx)) << 16)
        | (u32::from(frag_u8(data, idx + 1)) << 8)
        | u32::from(frag_u8(data, idx + 2))
}

fn frag_fqid(data: &[u8], idx: usize) -> (u32, u16) {
    let wacn = (u32::from(frag_u8(data, idx)) << 12)
        | (u32::from(frag_u8(data, idx + 1)) << 4)
        | (u32::from(frag_u8(data, idx + 2) & 0xF0) >> 4);
    let sysid = (u16::from(frag_u8(data, idx + 2) & 0x0F) << 8) | u16::from(frag_u8(data, idx + 3));
    (wacn, sysid)
}

fn frag_explicit_channel(data: &[u8], idx: usize) -> u16 {
    let first = frag_u8(data, idx);
    let band = u16::from((first >> 4) & 0x0F);
    let number = (u16::from(first & 0x0F) << 8) | u16::from(frag_u8(data, idx + 1));
    (band << 12) | number
}

/// Extra metadata produced by a completed multi-fragment message.
#[derive(Default)]
struct FragmentInfo {
    text: String,
    talkgroup: Option<u32>,
    destination_id: Option<u32>,
    source_id: Option<u32>,
    channel: Option<u16>,
    frequency_hz: Option<u64>,
    uplink_hz: Option<u64>,
}

/// Decode a completed, CRC-checked multi-fragment payload.  The payload
/// starts with the Data Length octet at index 0, so the field offsets match
/// the reference layouts directly.
fn decode_multifragment(opcode: u8, data: &[u8], idens: &[Option<Iden>; 16]) -> FragmentInfo {
    let payload_octets = data.len().saturating_sub(2);
    let requires = match opcode {
        0x71 | 0xF1 | 0xCB | 0xCD | 0xCE | 0xD9 | 0xDB => 16usize,
        0xC7 | 0xCF | 0xDE => 19,
        0xE0 => 22,
        _ => 0,
    };
    if payload_octets < requires {
        return FragmentInfo {
            text: format!(
                "Multi-Fragment 0x{opcode:02X} invalid: short payload ({payload_octets} < {requires})"
            ),
            ..Default::default()
        };
    }
    let mut info = FragmentInfo::default();
    match opcode {
        0x71 | 0xF1 => {
            let target = frag_u24(data, 1);
            let (wacn, sysid) = frag_fqid(data, 4);
            let id = frag_u24(data, 8);
            let seed = hex_bytes(&data[11..16]);
            let mut text = format!(
                "Authentication Demand Multi-Fragment target={target} suid=0x{wacn:05X}:0x{sysid:03X}.{id} seed={seed}"
            );
            if payload_octets >= 26 {
                text.push_str(&format!(" challenge={}", hex_bytes(&data[21..26])));
            }
            info.text = text;
            info.destination_id = Some(target);
        }
        0xC7 | 0xCF => {
            let svc = frag_u8(data, 1);
            let source = frag_u24(data, 2);
            let (wacn, sysid) = frag_fqid(data, 5);
            let suid = frag_u24(data, 9);
            let channel = frag_explicit_channel(data, 12);
            let channel_r = frag_explicit_channel(data, 14);
            let target = frag_u24(data, 16);
            let (frequency, offset_uplink) = resolve_channel(idens, channel);
            let explicit = if channel_r != 0 && channel_r != 0xFFFF && channel_r != channel {
                channel_frequency(idens, channel_r)
            } else {
                None
            };
            let uplink = explicit.or(offset_uplink);
            let label = if opcode == 0xCF {
                "Unit-to-Unit Voice Channel Grant Service"
            } else {
                "Unit-to-Unit Voice Channel Grant Update"
            };
            let mut text = format!(
                "{label} Multi-Fragment svc=0x{svc:02X} ch=0x{channel:04X} ch_r=0x{channel_r:04X} target={target} src={source} suid=0x{wacn:05X}:0x{sysid:03X}.{suid}"
            );
            if let Some(frequency) = frequency {
                text.push_str(&format!(" freq_hz={frequency}"));
            }
            if let Some(uplink) = uplink {
                text.push_str(&format!(" uplink_hz={uplink}"));
            }
            info.text = text;
            info.source_id = Some(source);
            info.destination_id = Some(target);
            info.channel = Some(channel);
            info.frequency_hz = frequency;
            info.uplink_hz = uplink;
        }
        0xCB => {
            let source = frag_u24(data, 1);
            let (wacn, sysid) = frag_fqid(data, 4);
            let suid = frag_u24(data, 8);
            let target = frag_u24(data, 11);
            info.text = format!(
                "Call Alert Multi-Fragment target={target} src={source} suid=0x{wacn:05X}:0x{sysid:03X}.{suid}"
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        0xCD => {
            let transmit_time = frag_u8(data, 1);
            let flags = frag_u8(data, 2);
            let silent = flags & 0x80 != 0;
            let multiplier = flags & 0x03;
            let target = frag_u24(data, 3);
            let (wacn, sysid) = frag_fqid(data, 6);
            let suid = frag_u24(data, 10);
            let source = frag_u24(data, 13);
            info.text = format!(
                "Radio Unit Monitor Command Multi-Fragment target={target} src={source} time={transmit_time} mult={multiplier} silent={} suid=0x{wacn:05X}:0x{sysid:03X}.{suid}",
                u8::from(silent)
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        0xCE => {
            let message = frag_u16(data, 1);
            let target = frag_u24(data, 3);
            let (wacn, sysid) = frag_fqid(data, 6);
            let suid = frag_u24(data, 10);
            let source = frag_u24(data, 13);
            info.text = format!(
                "Message Update Multi-Fragment message=0x{message:04X} target={target} src={source} suid=0x{wacn:05X}:0x{sysid:03X}.{suid}"
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        0xD9 => {
            let user = frag_u8(data, 1);
            let unit = frag_u8(data, 2);
            let target = frag_u24(data, 3);
            let (wacn, sysid) = frag_fqid(data, 6);
            let suid = frag_u24(data, 10);
            let source = frag_u24(data, 13);
            info.text = format!(
                "Status Update Multi-Fragment target={target} src={source} user=0x{user:02X} unit=0x{unit:02X} suid=0x{wacn:05X}:0x{sysid:03X}.{suid}"
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        0xDB => {
            let target = frag_u24(data, 1);
            let (wacn, sysid) = frag_fqid(data, 4);
            let suid = frag_u24(data, 8);
            let source = frag_u24(data, 11);
            info.text = format!(
                "Status Query Multi-Fragment target={target} src={source} suid=0x{wacn:05X}:0x{sysid:03X}.{suid}"
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        0xDE => {
            let target = frag_u24(data, 1);
            let (wacn, sysid) = frag_fqid(data, 4);
            let suid = frag_u24(data, 8);
            let flags = frag_u8(data, 11);
            let silent = flags & 0x80 != 0;
            let talkgroup_mode = flags & 0x40 != 0;
            let transmit_time = frag_u8(data, 12);
            let key_id = frag_u16(data, 13);
            let algid = frag_u8(data, 15);
            let source = frag_u24(data, 16);
            info.text = format!(
                "Radio Unit Monitor Enhanced Command Multi-Fragment target={target} src={source} suid=0x{wacn:05X}:0x{sysid:03X}.{suid} silent={} tg_mode={} time={transmit_time} alg=0x{algid:02X} kid=0x{key_id:04X}",
                u8::from(silent),
                u8::from(talkgroup_mode)
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        0xE0 => {
            let service = frag_u8(data, 1) & 0x3F;
            let (source_wacn, source_sys) = frag_fqid(data, 2);
            let source_suid = frag_u24(data, 6);
            let (target_wacn, target_sys) = frag_fqid(data, 9);
            let target_suid = frag_u24(data, 13);
            let source = frag_u24(data, 16);
            let target = frag_u24(data, 19);
            info.text = format!(
                "Acknowledge Response FNE Multi-Fragment svc=0x{service:02X} target={target} src={source} target_suid=0x{target_wacn:05X}:0x{target_sys:03X}.{target_suid} source_suid=0x{source_wacn:05X}:0x{source_sys:03X}.{source_suid}"
            );
            info.source_id = Some(source);
            info.destination_id = Some(target);
        }
        _ => {}
    }
    info
}

/// Consume one multi-fragment segment (base or 0x10 continuation) from an
/// ACCH burst.  Returns the text to report and optional completed metadata.
fn handle_fragment_segment(
    bytes: &[u8],
    pos: usize,
    opcode: u8,
    length: usize,
    state: &mut P25p2State,
    lcch: bool,
    slot: usize,
) -> FragmentInfo {
    if length < 3 || pos + length > bytes.len() {
        return FragmentInfo {
            text: format!("Multi-Fragment 0x{opcode:02X} invalid segment length"),
            ..Default::default()
        };
    }
    let finished = {
        let frag = state.frag_slot_mut(lcch, slot);
        if opcode == 0x10 {
            if !frag.active {
                return FragmentInfo {
                    text: "Multi-Fragment continuation ignored: no active base".to_string(),
                    ..Default::default()
                };
            }
        } else {
            let data_len = usize::from(bytes[pos + 2]);
            if data_len == 0 {
                *frag = MacFragment::default();
                return FragmentInfo {
                    text: format!("Multi-Fragment base 0x{opcode:02X} invalid data length"),
                    ..Default::default()
                };
            }
            *frag = MacFragment {
                active: true,
                opcode,
                data_len,
                data: Vec::new(),
            };
        }
        // Every segment contributes `length - 2` octets starting at octet 2
        // (for a base that includes the Data Length octet itself).
        let count = (length - 2).min(frag.data_len.saturating_sub(frag.data.len()));
        frag.data
            .extend_from_slice(&bytes[pos + 2..pos + 2 + count]);
        if frag.data.len() >= frag.data_len {
            Some(std::mem::take(frag))
        } else {
            None
        }
    };
    let Some(done) = finished else {
        let frag = state.frag_slot(lcch, slot);
        return FragmentInfo {
            text: format!(
                "Multi-Fragment base 0x{:02X} data_len={} collected={}",
                frag.opcode,
                frag.data_len,
                frag.data.len()
            ),
            ..Default::default()
        };
    };
    let covered = done.data.len().saturating_sub(2);
    if covered == 0 || done.data.len() < 3 {
        return FragmentInfo {
            text: format!(
                "Multi-Fragment 0x{:02X} CRC failed: short message",
                done.opcode
            ),
            ..Default::default()
        };
    }
    let bits = crate::dv::demod::bytes_to_bits_msb(&done.data[..covered]);
    let sent = (u16::from(done.data[covered]) << 8) | u16::from(done.data[covered + 1]);
    if crc16_lb(&bits) != sent {
        return FragmentInfo {
            text: format!(
                "Multi-Fragment 0x{:02X} CRC-16 failed; not decoded",
                done.opcode
            ),
            ..Default::default()
        };
    }
    let mut info = decode_multifragment(done.opcode, &done.data, &state.idens);
    if info.text.is_empty() {
        info.text = format!(
            "Multi-Fragment 0x{:02X} complete data_len={}",
            done.opcode, done.data_len
        );
    }
    info
}

/// Summarize the first MAC messages in an ACCH payload (the one-octet MAC
/// header followed by the message octets).  Voice user messages report their
/// talkgroup/target and source; grants report their channel and, once a band
/// has been learned from an IDENTIFIER UPDATE, the downlink/uplink frequency.
#[cfg(test)]
fn parse_mac(bytes: &[u8], state: &mut P25p2State) -> Option<MacSummary> {
    parse_mac_ctx(bytes, state, false, 0)
}

fn parse_mac_ctx(
    bytes: &[u8],
    state: &mut P25p2State,
    lcch: bool,
    slot: usize,
) -> Option<MacSummary> {
    if bytes.len() < 2 {
        return None;
    }
    let capacity = bytes.len() - 1;
    let mut offset = 0usize;
    let mut messages = Vec::new();
    let mut talkgroup = None;
    let mut destination_id = None;
    let mut source_id = None;
    let mut channel_summary = None;
    let mut frequency_summary = None;
    let mut uplink_summary = None;
    let mut wacn_summary = None;
    let mut system_id_summary = None;
    let mut rfss_summary = None;
    let mut site_summary = None;
    let mut lra_summary = None;
    let mut nac_summary = None;
    let mut alias_summary = None;
    let mut alias_rid = None;
    let mut latitude_summary = None;
    let mut longitude_summary = None;
    let mut speed_summary = None;
    let mut bearing_summary = None;
    let mut emergency_summary = None;
    let mut encrypted_summary = None;
    if let Some(name) = mac_pdu_name(bytes[0]) {
        messages.push(format!("pdu={name} off={}", (bytes[0] >> 2) & 0x07));
    }
    for _ in 0..3 {
        let pos = 1 + offset;
        let Some(opcode) = bytes.get(pos).copied() else {
            break;
        };
        if opcode == 0 {
            break;
        }
        let Some(length) = mac_segment_len(bytes, pos, capacity.saturating_sub(offset)) else {
            break;
        };
        // A truncated trailing segment (for example a short FACCH payload)
        // is not decoded; treating its table length as present would read
        // past the burst.
        if length > capacity.saturating_sub(offset) {
            break;
        }
        if is_multifragment_opcode(opcode) {
            let step = handle_fragment_segment(bytes, pos, opcode, length, state, lcch, slot);
            messages.push(step.text);
            if step.talkgroup.is_some() {
                talkgroup = step.talkgroup;
            }
            if step.destination_id.is_some() {
                destination_id = step.destination_id;
            }
            if step.source_id.is_some() {
                source_id = step.source_id;
            }
            if step.channel.is_some() {
                channel_summary = step.channel;
            }
            if step.frequency_hz.is_some() {
                frequency_summary = step.frequency_hz;
            }
            if step.uplink_hz.is_some() {
                uplink_summary = step.uplink_hz;
            }
            if length > capacity.saturating_sub(offset) {
                break;
            }
            offset += length;
            continue;
        }
        if lcch && opcode != 0x08 {
            // Any other LCCH message ends an in-progress fragment assembly.
            let frag = state.frag_slot_mut(lcch, slot);
            if frag.active {
                *frag = MacFragment::default();
            }
        }
        let svc = bytes.get(pos + 1).copied().unwrap_or(0);
        let mut resolved = None;
        let summary = if matches!(opcode, 0x01 | 0x21) && length >= 7 {
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let tg = u16_at(bytes, pos + 2)?;
            let src = u24_at(bytes, pos + 4)?;
            talkgroup = Some(tg);
            destination_id = Some(u32::from(tg));
            source_id = Some(src);
            let mut text = format!(
                "{} tg={tg} src={src} svc={svc}",
                mac_opcode_name(opcode).unwrap_or("Group Voice Channel User")
            );
            if opcode == 0x21
                && length >= 14
                && let Some(home) = mac_home(bytes, pos + 7)
            {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if matches!(opcode, 0x02 | 0x22) && length >= 8 {
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let dst = u24_at(bytes, pos + 2)?;
            let src = u24_at(bytes, pos + 5)?;
            destination_id = Some(dst);
            source_id = Some(src);
            let mut text = format!(
                "{} dst={dst} src={src} svc={svc}",
                mac_opcode_name(opcode).unwrap_or("Unit-to-Unit Voice Channel User")
            );
            if opcode == 0x22
                && length >= 15
                && let Some(home) = mac_home(bytes, pos + 8)
            {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0x03 && length >= 7 {
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let timer = u16_at(bytes, pos + 2)?;
            let dst = u24_at(bytes, pos + 4)?;
            destination_id = Some(dst);
            format!(
                "{} dst={dst} svc={svc} timer={timer}",
                mac_opcode_name(opcode).unwrap_or("Telephone Interconnect Voice Channel User")
            )
        } else if opcode == 0x90 && svc <= 1 && length >= 7 {
            let tg = u16_at(bytes, pos + 2)?;
            let src = u24_at(bytes, pos + 4)?;
            talkgroup = Some(tg);
            destination_id = Some(u32::from(tg));
            source_id = Some(src);
            format!("Group Regroup Voice User tg={tg} src={src}")
        } else if matches!(opcode, 0x7D | 0x74 | 0x73) && length >= 9 {
            parse_iden_update(bytes, pos, opcode, state)
                .unwrap_or_else(|| format!("op=0x{opcode:02X}"))
        } else if opcode == 0x40 && length >= 9 {
            // Group Voice Channel Grant (implicit): svc, channel, group, src.
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let channel = u16_at(bytes, pos + 2)? as u16;
            let tg = u16_at(bytes, pos + 4)?;
            let src = u24_at(bytes, pos + 6)?;
            talkgroup = Some(tg);
            destination_id = Some(tg);
            source_id = Some(src);
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Group Voice Channel Grant ch=0x{channel:04X} tg={tg} src={src} svc=0x{svc:02X}"
                ),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x42 && length >= 9 {
            // Group Voice Channel Grant Update (implicit): two channel/group
            // pairs.
            let channel = u16_at(bytes, pos + 1)? as u16;
            let tg = u16_at(bytes, pos + 3)?;
            let channel_b = u16_at(bytes, pos + 5)? as u16;
            let tg_b = u16_at(bytes, pos + 7)?;
            talkgroup = Some(tg);
            destination_id = Some(tg);
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Group Voice Channel Grant Update ch=0x{channel:04X} tg={tg} ch_b=0x{channel_b:04X} tg_b={tg_b}"
                ),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x43 && length >= 9 {
            // Group Voice Channel Grant Update (explicit).
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let channel = u16_at(bytes, pos + 3)? as u16;
            let channel_r = u16_at(bytes, pos + 5)? as u16;
            let tg = u16_at(bytes, pos + 7)?;
            talkgroup = Some(tg);
            destination_id = Some(tg);
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Group Voice Channel Grant Update Explicit ch=0x{channel:04X} ch_r=0x{channel_r:04X} tg={tg} svc=0x{svc:02X}"
                ),
                &state.idens,
                channel,
                Some(channel_r),
            );
            resolved = Some((frequency, uplink));
            text
        } else if matches!(opcode, 0xC0 | 0xC3) && length >= 8 {
            // Group Voice Channel Grant (explicit) or its update.
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let channel = u16_at(bytes, pos + 2)? as u16;
            let channel_r = u16_at(bytes, pos + 4)? as u16;
            let tg = u16_at(bytes, pos + 6)?;
            let src = if opcode == 0xC0 && length >= 11 {
                u24_at(bytes, pos + 8)?
            } else {
                0
            };
            talkgroup = Some(tg);
            destination_id = Some(tg);
            if src != 0 {
                source_id = Some(src);
            }
            channel_summary = Some(channel);
            let label = if opcode == 0xC0 {
                "Group Voice Channel Grant Explicit"
            } else {
                "Group Voice Channel Grant Update Explicit"
            };
            let mut text = format!(
                "{label} ch=0x{channel:04X} ch_r=0x{channel_r:04X} tg={tg} svc=0x{svc:02X}"
            );
            if src != 0 {
                text.push_str(&format!(" src={src}"));
            }
            let (text, frequency, uplink) =
                with_frequency(text, &state.idens, channel, Some(channel_r));
            resolved = Some((frequency, uplink));
            text
        } else if matches!(opcode, 0x44 | 0x46) && length >= 9 {
            // Unit-to-unit channel grant (abbreviated) and update.
            let channel = u16_at(bytes, pos + 1)? as u16;
            let target = u24_at(bytes, pos + 3)?;
            let src = u24_at(bytes, pos + 6)?;
            destination_id = Some(target);
            source_id = Some(src);
            channel_summary = Some(channel);
            let label = if opcode == 0x46 {
                "Unit-to-Unit Channel Grant Update"
            } else {
                "Unit-to-Unit Channel Grant"
            };
            let (text, frequency, uplink) = with_frequency(
                format!("{label} ch=0x{channel:04X} target={target} src={src}"),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if matches!(opcode, 0xC4 | 0xC6) && length >= 15 {
            // Unit-to-unit channel grant extended: channelt, channelr, source
            // home SUID, source unit, target.
            let channel = u16_at(bytes, pos + 1)? as u16;
            let channel_r = u16_at(bytes, pos + 3)? as u16;
            let src = u24_at(bytes, pos + 9)?;
            let target = u24_at(bytes, pos + 12)?;
            destination_id = Some(target);
            source_id = Some(src);
            channel_summary = Some(channel);
            let label = if opcode == 0xC6 {
                "Unit-to-Unit Channel Grant Update Extended"
            } else {
                "Unit-to-Unit Channel Grant Extended"
            };
            let mut text = format!(
                "{label} ch=0x{channel:04X} ch_r=0x{channel_r:04X} target={target} src={src}"
            );
            if let Some(home) = mac_home(bytes, pos + 5) {
                text.push_str(&format!(" home[{home}]"));
            }
            let (text, frequency, uplink) =
                with_frequency(text, &state.idens, channel, Some(channel_r));
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x05 && length >= 16 {
            // Group Voice Channel Grant Update Multiple (implicit): three
            // service/channel/group entries.
            let entries: [_; 3] = std::array::from_fn(|index| {
                let at = pos + 1 + index * 5;
                (
                    bytes[at],
                    u16::from(bytes[at + 1]) << 8 | u16::from(bytes[at + 2]),
                    u16::from(bytes[at + 3]) << 8 | u16::from(bytes[at + 4]),
                )
            });
            for (raw_svc, _, _) in &entries {
                mark_service_flags(*raw_svc, &mut emergency_summary, &mut encrypted_summary);
            }
            let (_, channel, tg) = entries[0];
            talkgroup = Some(u32::from(tg));
            destination_id = Some(u32::from(tg));
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Group Voice Channel Grant Update Multiple ch=0x{:04X} tg={} ch_b=0x{:04X} tg_b={} ch_c=0x{:04X} tg_c={}",
                    channel, tg, entries[1].1, entries[1].2, entries[2].1, entries[2].2
                ),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x25 && length >= 15 {
            // Group Voice Channel Grant Update Multiple (explicit): two
            // service / CHAN-T / CHAN-R / group entries.
            let entry = |at: usize| {
                (
                    bytes[at],
                    u16::from(bytes[at + 1]) << 8 | u16::from(bytes[at + 2]),
                    u16::from(bytes[at + 3]) << 8 | u16::from(bytes[at + 4]),
                    u16::from(bytes[at + 5]) << 8 | u16::from(bytes[at + 6]),
                )
            };
            let (svc_a_raw, channel, channel_r, tg) = entry(pos + 1);
            let (svc_b_raw, channel_b, channel_r_b, tg_b) = entry(pos + 8);
            mark_service_flags(svc_a_raw, &mut emergency_summary, &mut encrypted_summary);
            mark_service_flags(svc_b_raw, &mut emergency_summary, &mut encrypted_summary);
            let svc_a = svc_a_raw & 0x3F;
            let svc_b = svc_b_raw & 0x3F;
            talkgroup = Some(u32::from(tg));
            destination_id = Some(u32::from(tg));
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Group Voice Channel Grant Update Multiple Explicit svc=0x{svc_a:02X} ch=0x{channel:04X} ch_r=0x{channel_r:04X} tg={tg} svc_b=0x{svc_b:02X} ch_b=0x{channel_b:04X} ch_r_b=0x{channel_r_b:04X} tg_b={tg_b}"
                ),
                &state.idens,
                channel,
                Some(channel_r),
            );
            resolved = Some((frequency, uplink));
            text
        } else if matches!(opcode, 0x48 | 0x49 | 0xC8 | 0xC9) && length >= 10 {
            // Telephone Interconnect Voice Channel Grant/Update.  The Phase 2
            // form has a reserved octet after the opcode (svc at +2); the
            // explicit 0xC8/0xC9 form carries two extra octets before the
            // timer/target pair.
            let explicit = opcode & 0x80 != 0;
            let channel = u16_at(bytes, pos + 3)? as u16;
            let (channel_r, timer, target) = if explicit {
                if length < 12 {
                    return None;
                }
                (
                    Some(u16_at(bytes, pos + 5)? as u16),
                    u16_at(bytes, pos + 7)?,
                    u24_at(bytes, pos + 9)?,
                )
            } else {
                (None, u16_at(bytes, pos + 5)?, u24_at(bytes, pos + 7)?)
            };
            let svc = bytes.get(pos + 2).copied().unwrap_or(0);
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            destination_id = Some(target);
            channel_summary = Some(channel);
            let label = match (explicit, opcode & 0x01 != 0) {
                (false, false) => "Telephone Interconnect Voice Channel Grant Implicit",
                (false, true) => "Telephone Interconnect Voice Channel Grant Update Implicit",
                (true, false) => "Telephone Interconnect Voice Channel Grant Explicit",
                (true, true) => "Telephone Interconnect Voice Channel Grant Update Explicit",
            };
            let (text, frequency, uplink) = with_frequency(
                format!("{label} svc=0x{svc:02X} ch=0x{channel:04X} timer={timer} target={target}"),
                &state.idens,
                channel,
                channel_r,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x45 && length >= 8 {
            // Unit-to-Unit Answer Request: no reserved octet in Phase 2.
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let target = u24_at(bytes, pos + 2)?;
            let src = u24_at(bytes, pos + 5)?;
            destination_id = Some(target);
            source_id = Some(src);
            format!("Unit-to-Unit Answer Request svc=0x{svc:02X} target={target} src={src}")
        } else if opcode == 0x4A && length >= 9 {
            // Telephone Interconnect Answer Request: ten BCD digits then a
            // 24-bit target address.
            let mut digits = String::with_capacity(10);
            for index in 0..5 {
                let byte = bytes.get(pos + 1 + index).copied().unwrap_or(0);
                for nibble in [byte >> 4, byte & 0x0F] {
                    digits.push(match nibble {
                        0..=9 => char::from(b'0' + nibble),
                        10 => '*',
                        11 => '#',
                        12 => '-',
                        13 => 'F',
                        14 => ',',
                        _ => ' ',
                    });
                }
            }
            let target = u24_at(bytes, pos + 6)?;
            destination_id = Some(target);
            format!("Telephone Interconnect Answer Request number={digits} target={target}")
        } else if opcode == 0x11 && length >= 4 {
            // TDMA Indirect Group Paging: count is low 2 bits + 1, then
            // 16-bit talkgroups.
            let count = usize::from(bytes.get(pos + 1).copied().unwrap_or(0) & 0x03) + 1;
            let mut groups = Vec::new();
            for page in 0..count {
                let at = pos + 2 + page * 2;
                if at + 2 > pos + length {
                    break;
                }
                groups.push(format!(
                    "tg{}={}",
                    page + 1,
                    u16::from(bytes[at]) << 8 | u16::from(bytes[at + 1])
                ));
            }
            format!(
                "TDMA Indirect Group Paging count={count} {}",
                groups.join(" ")
            )
        } else if opcode == 0x12 && length >= 5 {
            // TDMA Individual Paging with Priority: priority bits in the top
            // nibble, count in the low 2 bits, then 24-bit targets.
            let header = bytes.get(pos + 1).copied().unwrap_or(0);
            let count = usize::from(header & 0x03) + 1;
            let mut targets = Vec::new();
            for page in 0..count {
                let at = pos + 2 + page * 3;
                if at + 3 > pos + length {
                    break;
                }
                let target = u24_at(bytes, at)?;
                let priority = header & (0x80 >> page) != 0;
                targets.push(format!(
                    "target{}={target} prio={}",
                    page + 1,
                    u8::from(priority)
                ));
            }
            format!(
                "TDMA Individual Paging with Priority count={count} {}",
                targets.join(" ")
            )
        } else if opcode == 0x52 && length >= 8 {
            let dso = bytes.get(pos + 2).copied().unwrap_or(0);
            let dac = u16_at(bytes, pos + 3)?;
            let src = u24_at(bytes, pos + 5)?;
            source_id = Some(src);
            format!("SNDCP Data Channel Request dso=0x{dso:02X} dac=0x{dac:04X} src={src}")
        } else if opcode == 0x53 && length >= 9 {
            let dso = bytes.get(pos + 2).copied().unwrap_or(0);
            let response = bytes.get(pos + 3).copied().unwrap_or(0);
            let dac = u16_at(bytes, pos + 4)?;
            let src = u24_at(bytes, pos + 6)?;
            source_id = Some(src);
            format!(
                "SNDCP Data Page Response dso=0x{dso:02X} response=0x{response:02X} dac=0x{dac:04X} src={src}"
            )
        } else if opcode == 0x54 && length >= 9 {
            // SNDCP Data Channel Grant Explicit: DSO, CHAN-T, CHAN-R, target.
            let dso = bytes.get(pos + 1).copied().unwrap_or(0);
            let channel = u16_at(bytes, pos + 2)? as u16;
            let channel_r = u16_at(bytes, pos + 4)? as u16;
            let target = u24_at(bytes, pos + 6)?;
            destination_id = Some(target);
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "SNDCP Data Channel Grant Explicit dso=0x{dso:02X} ch=0x{channel:04X} ch_r=0x{channel_r:04X} target={target}"
                ),
                &state.idens,
                channel,
                Some(channel_r),
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x55 && length >= 7 {
            let dso = bytes.get(pos + 1).copied().unwrap_or(0);
            let dac = u16_at(bytes, pos + 2)?;
            let target = u24_at(bytes, pos + 4)?;
            destination_id = Some(target);
            format!("SNDCP Data Page Request dso=0x{dso:02X} dac=0x{dac:04X} target={target}")
        } else if opcode == 0xD6 && length >= 9 {
            // SNDCP Data Channel Announcement Explicit: DSO, AA/RA flags,
            // CHAN-T, CHAN-R, DAC.  The channel fields are valid only with AA.
            let dso = bytes.get(pos + 1).copied().unwrap_or(0);
            let flags = bytes.get(pos + 2).copied().unwrap_or(0);
            let aa = flags & 0x80 != 0;
            let ra = flags & 0x40 != 0;
            let channel = u16_at(bytes, pos + 3)? as u16;
            let channel_r = u16_at(bytes, pos + 5)? as u16;
            let dac = u16_at(bytes, pos + 7)?;
            let mut text = format!(
                "SNDCP Data Channel Announcement Explicit dso=0x{dso:02X} aa={} ra={} ch=0x{channel:04X} ch_r=0x{channel_r:04X} dac=0x{dac:04X}",
                u8::from(aa),
                u8::from(ra)
            );
            if aa {
                channel_summary = Some(channel);
                let (annotated, frequency, uplink) =
                    with_frequency(text, &state.idens, channel, Some(channel_r));
                text = annotated;
                resolved = Some((frequency, uplink));
            }
            text
        } else if matches!(opcode, 0x61 | 0x67) && length >= 9 {
            let flags = bytes.get(pos + 1).copied().unwrap_or(0);
            let has_addl = flags & 0x80 != 0;
            let svc_type = flags & 0x3F;
            let reason = bytes.get(pos + 2).copied().unwrap_or(0);
            let addl = u24_at(bytes, pos + 3)?;
            let target = u24_at(bytes, pos + 6)?;
            destination_id = Some(target);
            let label = if opcode == 0x67 {
                "Deny Response"
            } else {
                "Queued Response"
            };
            let mut text =
                format!("{label} svc=0x{svc_type:02X} reason=0x{reason:02X} target={target}");
            if has_addl {
                text.push_str(&format!(" addl=0x{addl:06X}"));
            }
            text
        } else if opcode == 0x78 && length >= 9 {
            let validity = bytes.get(pos + 1).copied().unwrap_or(0);
            let ssa = u24_at(bytes, pos + 2)?;
            let sss = u24_at(bytes, pos + 5)?;
            let rpl = bytes.get(pos + 8).copied().unwrap_or(0);
            format!(
                "System Service Broadcast Abbreviated twv=0x{validity:02X} ssa=0x{ssa:06X} sss=0x{sss:06X} rpl=0x{rpl:02X}"
            )
        } else if opcode == 0x7A && length >= 9 {
            let lra = bytes.get(pos + 1).copied().unwrap_or(0);
            let sysid_hi = bytes.get(pos + 2).copied().unwrap_or(0);
            let sysid = u16::from(sysid_hi & 0x0F) << 8
                | u16::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let network_active = sysid_hi & 0x10 != 0;
            let rfss = bytes.get(pos + 4).copied().unwrap_or(0);
            let site = bytes.get(pos + 5).copied().unwrap_or(0);
            let channel = u16_at(bytes, pos + 6)? as u16;
            let sysclass = bytes.get(pos + 8).copied().unwrap_or(0);
            lra_summary = Some(lra);
            system_id_summary = Some(sysid);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            channel_summary = Some(channel);
            state.identity.lra = Some(lra);
            state.identity.system_id = Some(sysid);
            state.identity.rfss_id = Some(rfss);
            state.identity.site_id = Some(site);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "RFSS Status Broadcast Implicit lra=0x{lra:02X} sysid=0x{sysid:03X} rfss={rfss} site={site} ch=0x{channel:04X} sysclass=0x{sysclass:02X} net={}",
                    u8::from(network_active)
                ),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x7B && length >= 11 {
            let lra = bytes.get(pos + 1).copied().unwrap_or(0);
            let b2 = u32::from(bytes.get(pos + 2).copied().unwrap_or(0));
            let b3 = u32::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let b4 = u32::from(bytes.get(pos + 4).copied().unwrap_or(0));
            let b5 = u32::from(bytes.get(pos + 5).copied().unwrap_or(0));
            let wacn = (b2 << 12) | (b3 << 4) | ((b4 & 0xF0) >> 4);
            let sysid = ((b4 & 0x0F) << 8) | b5;
            let channel = u16_at(bytes, pos + 6)? as u16;
            let sysclass = bytes.get(pos + 8).copied().unwrap_or(0);
            let b9 = u32::from(bytes.get(pos + 9).copied().unwrap_or(0));
            let b10 = u32::from(bytes.get(pos + 10).copied().unwrap_or(0));
            let nac = ((b9 & 0x0F) << 8) | b10;
            lra_summary = Some(lra);
            wacn_summary = Some(wacn);
            system_id_summary = Some(sysid as u16);
            channel_summary = Some(channel);
            nac_summary = Some(nac as u16);
            state.identity.lra = Some(lra);
            state.identity.wacn = Some(wacn);
            state.identity.system_id = Some(sysid as u16);
            state.identity.nac = Some(nac as u16);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Network Status Broadcast Abbreviated lra=0x{lra:02X} wacn=0x{wacn:05X} sysid=0x{sysid:03X} ch=0x{channel:04X} sysclass=0x{sysclass:02X} nac=0x{nac:03X}"
                ),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x75 && length >= 9 {
            // Time and Date Announcement: validity flags, date, time and
            // local time offset packed as a bitfield.
            let vd = mac_bits(bytes, pos, 8, 1) != 0;
            let vt = mac_bits(bytes, pos, 9, 1) != 0;
            let vl = mac_bits(bytes, pos, 10, 1) != 0;
            let mut parts = vec!["Time and Date Announcement".to_string()];
            if vd {
                let month = mac_bits(bytes, pos, 24, 4);
                let day = mac_bits(bytes, pos, 28, 5);
                let year = mac_bits(bytes, pos, 33, 13);
                let year = if year < 100 { 2000 + year } else { year };
                parts.push(format!("date={year:04}-{month:02}-{day:02}"));
            }
            if vt {
                let hours = mac_bits(bytes, pos, 48, 5);
                let minutes = mac_bits(bytes, pos, 53, 6);
                let seconds = mac_bits(bytes, pos, 59, 6);
                parts.push(format!("time={hours:02}:{minutes:02}:{seconds:02}"));
            }
            if vl {
                let negative = mac_bits(bytes, pos, 11, 1) != 0;
                let magnitude = mac_bits(bytes, pos, 12, 12);
                parts.push(format!(
                    "utc={}{:02}:{:02}",
                    if negative { '-' } else { '+' },
                    magnitude / 60,
                    magnitude % 60
                ));
            }
            parts.join(" ")
        } else if opcode == 0xF3 && length >= 14 {
            // Extended TDMA IDENTIFIER UPDATE: a length octet, the 0x73 band
            // fields, then the home WACN/SYSID.
            let mut sub = [0u8; 9];
            sub[0] = 0x73;
            sub[1..9].copy_from_slice(&bytes[pos + 2..pos + 10]);
            let b10 = u32::from(bytes[pos + 10]);
            let b11 = u32::from(bytes[pos + 11]);
            let b12 = u32::from(bytes[pos + 12]);
            let b13 = u32::from(bytes[pos + 13]);
            let wacn = (b10 << 12) | (b11 << 4) | ((b12 & 0xF0) >> 4);
            let sysid = ((b12 & 0x0F) << 8) | b13;
            wacn_summary = Some(wacn);
            system_id_summary = Some(sysid as u16);
            match parse_iden_update(&sub, 0, 0x73, state) {
                Some(text) => format!(
                    "IDEN_UP_TDMA_EXT {} wacn=0x{wacn:05X} sysid=0x{sysid:03X}",
                    text.strip_prefix("IDEN_UP_TDMA ").unwrap_or(&text)
                ),
                None => format!("IDEN_UP_TDMA_EXT wacn=0x{wacn:05X} sysid=0x{sysid:03X}"),
            }
        } else if opcode == 0x7C && length >= 9 {
            let lra = bytes.get(pos + 1).copied().unwrap_or(0);
            let byte2 = bytes.get(pos + 2).copied().unwrap_or(0);
            let cfva = byte2 >> 4;
            let sysid =
                u16::from(byte2 & 0x0F) << 8 | u16::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let rfss = bytes.get(pos + 4).copied().unwrap_or(0);
            let site = bytes.get(pos + 5).copied().unwrap_or(0);
            let channel = u16_at(bytes, pos + 6)? as u16;
            let sysclass = bytes.get(pos + 8).copied().unwrap_or(0);
            lra_summary = Some(lra);
            system_id_summary = Some(sysid);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Adjacent Status Broadcast Abbreviated lra=0x{lra:02X} cfva=0x{cfva:X} sysid=0x{sysid:03X} rfss={rfss} site={site} ch=0x{channel:04X} sysclass=0x{sysclass:02X}"
                ),
                &state.idens,
                channel,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if matches!(opcode, 0xFC | 0xFE) && length >= 11 {
            // Adjacent Status Broadcast Extended (0xFC) / Extended Explicit
            // (0xFE, adds WACN).
            let explicit = opcode == 0xFE;
            let lra = bytes.get(pos + 1).copied().unwrap_or(0);
            let byte2 = bytes.get(pos + 2).copied().unwrap_or(0);
            let cfva = byte2 >> 4;
            let sysid =
                u16::from(byte2 & 0x0F) << 8 | u16::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let rfss = bytes.get(pos + 4).copied().unwrap_or(0);
            let site = bytes.get(pos + 5).copied().unwrap_or(0);
            let channel = u16_at(bytes, pos + 6)? as u16;
            let channel_r = u16_at(bytes, pos + 8)? as u16;
            let sysclass = bytes.get(pos + 10).copied().unwrap_or(0);
            let mut text = format!(
                "Adjacent Status Broadcast Extended{} lra=0x{lra:02X} cfva=0x{cfva:X} sysid=0x{sysid:03X} rfss={rfss} site={site} ch=0x{channel:04X} ch_r=0x{channel_r:04X} sysclass=0x{sysclass:02X}",
                if explicit { " Explicit" } else { "" }
            );
            if explicit {
                if length < 15 {
                    return None;
                }
                let wacn = (u32::from(bytes[pos + 11]) << 12)
                    | (u32::from(bytes[pos + 12]) << 4)
                    | (u32::from(bytes[pos + 13] & 0xF0) >> 4);
                wacn_summary = Some(wacn);
                text.push_str(&format!(" wacn=0x{wacn:05X}"));
            }
            lra_summary = Some(lra);
            system_id_summary = Some(sysid);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            channel_summary = Some(channel);
            let (text, frequency, uplink) =
                with_frequency(text, &state.idens, channel, Some(channel_r));
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0xFB && length >= 13 {
            // Network Status Broadcast Extended: the 0x7B fields plus CHAN-R.
            let lra = bytes.get(pos + 1).copied().unwrap_or(0);
            let b2 = u32::from(bytes.get(pos + 2).copied().unwrap_or(0));
            let b3 = u32::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let b4 = u32::from(bytes.get(pos + 4).copied().unwrap_or(0));
            let b5 = u32::from(bytes.get(pos + 5).copied().unwrap_or(0));
            let wacn = (b2 << 12) | (b3 << 4) | ((b4 & 0xF0) >> 4);
            let sysid = ((b4 & 0x0F) << 8) | b5;
            let channel = u16_at(bytes, pos + 6)? as u16;
            let channel_r = u16_at(bytes, pos + 8)? as u16;
            let sysclass = bytes.get(pos + 10).copied().unwrap_or(0);
            let b11 = u32::from(bytes.get(pos + 11).copied().unwrap_or(0));
            let b12 = u32::from(bytes.get(pos + 12).copied().unwrap_or(0));
            let nac = ((b11 & 0x0F) << 8) | b12;
            lra_summary = Some(lra);
            wacn_summary = Some(wacn);
            system_id_summary = Some(sysid as u16);
            channel_summary = Some(channel);
            nac_summary = Some(nac as u16);
            state.identity.lra = Some(lra);
            state.identity.wacn = Some(wacn);
            state.identity.system_id = Some(sysid as u16);
            state.identity.nac = Some(nac as u16);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Network Status Broadcast Extended lra=0x{lra:02X} wacn=0x{wacn:05X} sysid=0x{sysid:03X} ch=0x{channel:04X} ch_r=0x{channel_r:04X} sysclass=0x{sysclass:02X} nac=0x{nac:03X}"
                ),
                &state.idens,
                channel,
                Some(channel_r),
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x79 && length >= 9 {
            // Secondary Control Channel Broadcast (implicit): two channel
            // and system-class pairs.
            let rfss = bytes.get(pos + 1).copied().unwrap_or(0);
            let site = bytes.get(pos + 2).copied().unwrap_or(0);
            let channel_a = u16_at(bytes, pos + 3)? as u16;
            let sysclass_a = bytes.get(pos + 5).copied().unwrap_or(0);
            let channel_b = u16_at(bytes, pos + 6)? as u16;
            let sysclass_b = bytes.get(pos + 8).copied().unwrap_or(0);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            channel_summary = Some(channel_a);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Secondary Control Channel Broadcast Implicit rfss={rfss} site={site} ch=0x{channel_a:04X} sysclass=0x{sysclass_a:02X} ch_b=0x{channel_b:04X} sysclass_b=0x{sysclass_b:02X}"
                ),
                &state.idens,
                channel_a,
                None,
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0xE9 && length >= 8 {
            let rfss = bytes.get(pos + 1).copied().unwrap_or(0);
            let site = bytes.get(pos + 2).copied().unwrap_or(0);
            let channel = u16_at(bytes, pos + 3)? as u16;
            let channel_r = u16_at(bytes, pos + 5)? as u16;
            let sysclass = bytes.get(pos + 7).copied().unwrap_or(0);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            channel_summary = Some(channel);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "Secondary Control Channel Broadcast Explicit rfss={rfss} site={site} ch=0x{channel:04X} ch_r=0x{channel_r:04X} sysclass=0x{sysclass:02X}"
                ),
                &state.idens,
                channel,
                Some(channel_r),
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0x68 && length >= 10 {
            // Group Affiliation Response: a reserved/length octet, then the
            // LG/GAV flags, AGA, GA and target address.
            let flags = bytes.get(pos + 2).copied().unwrap_or(0);
            let lg = flags >> 7 & 1;
            let gav = flags & 0x03;
            let aga = u16_at(bytes, pos + 3)? as u16;
            let ga = u16_at(bytes, pos + 5)? as u16;
            let ta = u24_at(bytes, pos + 7)?;
            talkgroup = Some(u32::from(ga));
            destination_id = Some(ta);
            format!("Group Affiliation Response lg={lg} gav={gav} aga=0x{aga:04X} ga={ga} ta={ta}")
        } else if opcode == 0x6C && length >= 10 {
            // Unit Registration Response (abbreviated): a reserved/length
            // octet, then RES/RV + SYSID, source ID and source address.
            let byte = bytes.get(pos + 2).copied().unwrap_or(0);
            let rv = byte >> 4 & 0x03;
            let res = byte >> 6 & 0x03;
            let sysid =
                u16::from(byte & 0x0F) << 8 | u16::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let sid = u24_at(bytes, pos + 4)?;
            let src = u24_at(bytes, pos + 7)?;
            system_id_summary = Some(sysid);
            source_id = Some(src);
            format!(
                "Unit Registration Response rv={rv} res={res} sysid=0x{sysid:03X} sid={sid} src={src}"
            )
        } else if opcode == 0x6D && length >= 7 {
            let target = u24_at(bytes, pos + 1)?;
            let src = u24_at(bytes, pos + 4)?;
            destination_id = Some(target);
            source_id = Some(src);
            format!("Unit Registration Command target={target} src={src}")
        } else if matches!(opcode, 0x6F | 0xEF) && length >= 9 {
            let b2 = u32::from(bytes.get(pos + 2).copied().unwrap_or(0));
            let b3 = u32::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let b4 = u32::from(bytes.get(pos + 4).copied().unwrap_or(0));
            let b5 = u32::from(bytes.get(pos + 5).copied().unwrap_or(0));
            let wacn = (b2 << 12) | (b3 << 4) | ((b4 & 0xF0) >> 4);
            let sysid = ((b4 & 0x0F) << 8) | b5;
            let src = u24_at(bytes, pos + 6)?;
            wacn_summary = Some(wacn);
            system_id_summary = Some(sysid as u16);
            source_id = Some(src);
            format!("Unit Deregistration Ack wacn=0x{wacn:05X} sysid=0x{sysid:03X} src={src}")
        } else if opcode == 0x31 && length >= 7 {
            let flags = bytes.get(pos + 1).copied().unwrap_or(0);
            let uf = flags >> 7 & 1;
            let ca = flags >> 6 & 1;
            let target = u24_at(bytes, pos + 2)?;
            let b5 = u16::from(bytes.get(pos + 5).copied().unwrap_or(0));
            let b6 = u16::from(bytes.get(pos + 6).copied().unwrap_or(0));
            let cc = ((b5 & 0x0F) << 8) | b6;
            destination_id = Some(target);
            format!("MAC Release uf={uf} ca={ca} target={target} cc=0x{cc:03X}")
        } else if opcode == 0x30 && length >= 5 {
            let target = u24_at(bytes, pos + 1)?;
            let byte = bytes.get(pos + 4).copied().unwrap_or(0);
            destination_id = Some(target);
            format!(
                "Power Control Signal Quality target={target} rf=0x{:X} ber=0x{:X}",
                byte >> 4,
                byte & 0x0F
            )
        } else if opcode == 0x70 && length >= 9 {
            // Synchronization Broadcast: flags, local time offset and the
            // 20xx date/time fields.
            let b2 = bytes.get(pos + 2).copied().unwrap_or(0);
            let b3 = bytes.get(pos + 3).copied().unwrap_or(0);
            let b4 = bytes.get(pos + 4).copied().unwrap_or(0);
            let b5 = bytes.get(pos + 5).copied().unwrap_or(0);
            let b6 = bytes.get(pos + 6).copied().unwrap_or(0);
            let b7 = bytes.get(pos + 7).copied().unwrap_or(0);
            let b8 = bytes.get(pos + 8).copied().unwrap_or(0);
            let us = b2 >> 3 & 1;
            let ist = b2 >> 2 & 1;
            let mm = b2 >> 1 & 1;
            let mc = ((b2 & 1) << 1) | (b3 >> 7 & 1);
            let vl = b3 >> 6 & 1;
            let ltoff = b3 & 0x3F;
            let year = b4 >> 1;
            let month = ((b4 & 1) << 3) | (b5 >> 5);
            let day = b5 & 0x1F;
            let hour = b6 >> 3;
            let minute = ((b6 & 7) << 3) | (b7 >> 5);
            let slots = ((u16::from(b7) & 0x1F) << 8) | u16::from(b8);
            let mut text = format!(
                "Synchronization Broadcast us={us} ist={ist} mm={mm} mc={mc} vl={vl} ltoff={ltoff} slots={slots}"
            );
            if year != 0 {
                let sign = if ltoff & 0x20 != 0 { '-' } else { '+' };
                let magnitude = ltoff & 0x1F;
                let seconds = (slots / 135).min(59);
                text.push_str(&format!(
                    " date=20{year:02}-{month:02}-{day:02} time={hour:02}:{minute:02}:{seconds:02} utc={sign}{}.{:1}h",
                    magnitude / 2,
                    (magnitude % 2) * 5
                ));
            }
            text
        } else if opcode == 0x41 && length >= 7 {
            // Group Voice Service Request: svc, group, source.
            mark_service_flags(svc, &mut emergency_summary, &mut encrypted_summary);
            let group = u16_at(bytes, pos + 2)? as u16;
            let src = u24_at(bytes, pos + 4)?;
            talkgroup = Some(u32::from(group));
            destination_id = Some(u32::from(group));
            source_id = Some(src);
            format!("Group Voice Service Request tg={group} src={src} svc=0x{svc:02X}")
        } else if opcode == 0x4C && length >= 10 {
            // Radio Unit Monitor Command (abbreviated).
            let transmit_time = bytes.get(pos + 2).copied().unwrap_or(0);
            let flags = bytes.get(pos + 3).copied().unwrap_or(0);
            let silent = flags & 0x80 != 0;
            let multiplier = flags & 0x03;
            let target = u24_at(bytes, pos + 4)?;
            let src = u24_at(bytes, pos + 7)?;
            destination_id = Some(target);
            source_id = Some(src);
            format!(
                "Radio Unit Monitor Command time={transmit_time} multiplier={multiplier} silent={} target={target} src={src}",
                u8::from(silent)
            )
        } else if opcode == 0x58 && length >= 10 {
            // Status Update (abbreviated): reserved octet, user/unit status,
            // target, source.
            let user = bytes.get(pos + 2).copied().unwrap_or(0);
            let unit = bytes.get(pos + 3).copied().unwrap_or(0);
            let target = u24_at(bytes, pos + 4)?;
            let src = u24_at(bytes, pos + 7)?;
            destination_id = Some(target);
            source_id = Some(src);
            format!(
                "Status Update Abbreviated target={target} src={src} user=0x{user:02X} unit=0x{unit:02X}"
            )
        } else if matches!(opcode, 0x5A | 0x5F | 0x6A) && length >= 7 {
            let target = u24_at(bytes, pos + 1)?;
            let src = u24_at(bytes, pos + 4)?;
            destination_id = Some(target);
            source_id = Some(src);
            let label = match opcode {
                0x5A => "Status Query",
                0x5F => "Call Alert",
                _ => "Group Affiliation Query",
            };
            format!("{label} Abbreviated target={target} src={src}")
        } else if matches!(opcode, 0xDA | 0xDF | 0xEA) && length >= 11 {
            let target = u24_at(bytes, pos + 1)?;
            let field = mac_home(bytes, pos + 4);
            let src = u24_at(bytes, pos + 8)?;
            destination_id = Some(target);
            source_id = Some(src);
            let label = match opcode {
                0xDA => "Status Query",
                0xDF => "Call Alert",
                _ => "Group Affiliation Query",
            };
            let mut text = format!("{label} Extended target={target} src={src}");
            if let Some(home) = field {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0x5C && length >= 10 {
            let message = u16_at(bytes, pos + 2)? as u16;
            let target = u24_at(bytes, pos + 4)?;
            let src = u24_at(bytes, pos + 7)?;
            destination_id = Some(target);
            source_id = Some(src);
            format!("Message Update Abbreviated message=0x{message:04X} target={target} src={src}")
        } else if opcode == 0x60 && length >= 9 {
            let flags = bytes.get(pos + 1).copied().unwrap_or(0);
            let has_addl = flags & 0x80 != 0;
            let has_fq = flags & 0x40 != 0;
            let svc_type = flags & 0x3F;
            let target = u24_at(bytes, pos + 6)?;
            destination_id = Some(target);
            let mut text = format!(
                "Acknowledge Response FNE Abbreviated svc=0x{svc_type:02X} target={target}"
            );
            if has_addl && has_fq {
                let b2 = u32::from(bytes.get(pos + 2).copied().unwrap_or(0));
                let b3 = u32::from(bytes.get(pos + 3).copied().unwrap_or(0));
                let b4 = u32::from(bytes.get(pos + 4).copied().unwrap_or(0));
                let b5 = u32::from(bytes.get(pos + 5).copied().unwrap_or(0));
                let wacn = (b2 << 12) | (b3 << 4) | ((b4 & 0xF0) >> 4);
                let sysid = ((b4 & 0x0F) << 8) | b5;
                text.push_str(&format!(" target_fqid=0x{wacn:05X}:0x{sysid:03X}"));
            }
            text
        } else if opcode == 0x64 && length >= 9 {
            let class = bytes.get(pos + 1).copied().unwrap_or(0);
            let operand = bytes.get(pos + 2).copied().unwrap_or(0);
            let argument = u24_at(bytes, pos + 3)?;
            let target = u24_at(bytes, pos + 6)?;
            destination_id = Some(target);
            format!(
                "Extended Function Command Abbreviated class=0x{class:02X} operand=0x{operand:02X} argument={argument} target={target}"
            )
        } else if opcode == 0x6B && length >= 10 {
            // Location Registration Response.
            let byte = bytes.get(pos + 2).copied().unwrap_or(0);
            let response = byte & 0x03;
            let reserved = byte >> 2;
            let group = u16_at(bytes, pos + 3)? as u16;
            let rfss = bytes.get(pos + 5).copied().unwrap_or(0);
            let site = bytes.get(pos + 6).copied().unwrap_or(0);
            let target = u24_at(bytes, pos + 7)?;
            talkgroup = Some(u32::from(group));
            destination_id = Some(target);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            let status = match response {
                0 => "REG_ACCEPT",
                1 => "REG_FAIL",
                2 => "REG_DENY",
                3 => "REG_REFUSED",
                _ => "UNKNOWN",
            };
            format!(
                "Location Registration Response res={reserved} {status} tg={group} rfss={rfss} site={site} target={target}"
            )
        } else if opcode == 0xEC && length >= 13 {
            // Unit Registration Response, extended: length octet, RES/RV,
            // source SUID (WACN/SYSID/ID) and assigned source address.
            let byte = bytes.get(pos + 2).copied().unwrap_or(0);
            let rv = byte & 0x03;
            let reserved = byte >> 2;
            let b3 = u32::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let b4 = u32::from(bytes.get(pos + 4).copied().unwrap_or(0));
            let b5 = u32::from(bytes.get(pos + 5).copied().unwrap_or(0));
            let b6 = u32::from(bytes.get(pos + 6).copied().unwrap_or(0));
            let wacn = (b3 << 12) | (b4 << 4) | ((b5 & 0xF0) >> 4);
            let sysid = ((b5 & 0x0F) << 8) | b6;
            let sid = u24_at(bytes, pos + 7)?;
            let src = u24_at(bytes, pos + 10)?;
            wacn_summary = Some(wacn);
            system_id_summary = Some(sysid as u16);
            source_id = Some(src);
            format!(
                "Unit Registration Response Extended rv={rv} res={reserved} wacn=0x{wacn:05X} sysid=0x{sysid:03X} sid={sid} src={src}"
            )
        } else if opcode == 0xE8 && length >= 16 {
            // Group Affiliation Response, extended.
            let byte = bytes.get(pos + 2).copied().unwrap_or(0);
            let local = byte >> 7 & 1;
            let response = byte & 0x03;
            let aga = u16_at(bytes, pos + 3)? as u16;
            let ga = u16_at(bytes, pos + 5)? as u16;
            let b7 = u32::from(bytes.get(pos + 7).copied().unwrap_or(0));
            let b8 = u32::from(bytes.get(pos + 8).copied().unwrap_or(0));
            let b9 = u32::from(bytes.get(pos + 9).copied().unwrap_or(0));
            let b10 = u32::from(bytes.get(pos + 10).copied().unwrap_or(0));
            let wacn = (b7 << 12) | (b8 << 4) | ((b9 & 0xF0) >> 4);
            let sysid = ((b9 & 0x0F) << 8) | b10;
            let source_gid = u16_at(bytes, pos + 11)? as u16;
            let target = u24_at(bytes, pos + 13)?;
            talkgroup = Some(u32::from(ga));
            destination_id = Some(target);
            format!(
                "Group Affiliation Response Extended lg={local} gav={response} aga=0x{aga:04X} ga={ga} source=0x{wacn:05X}:0x{sysid:03X} gid={source_gid} ta={target}"
            )
        } else if matches!(opcode, 0x72 | 0xF2) {
            if opcode == 0xF2 {
                "Authentication FNE Response Extended".to_string()
            } else {
                "Authentication FNE Response".to_string()
            }
        } else if opcode == 0xFA && length >= 11 {
            // RFSS Status Broadcast Explicit: current-site fields plus CHAN-R.
            let lra = bytes.get(pos + 1).copied().unwrap_or(0);
            let byte2 = bytes.get(pos + 2).copied().unwrap_or(0);
            let sysid =
                u16::from(byte2 & 0x0F) << 8 | u16::from(bytes.get(pos + 3).copied().unwrap_or(0));
            let network_active = byte2 & 0x10 != 0;
            let rfss = bytes.get(pos + 4).copied().unwrap_or(0);
            let site = bytes.get(pos + 5).copied().unwrap_or(0);
            let channel = u16_at(bytes, pos + 6)? as u16;
            let channel_r = u16_at(bytes, pos + 8)? as u16;
            let sysclass = bytes.get(pos + 10).copied().unwrap_or(0);
            lra_summary = Some(lra);
            system_id_summary = Some(sysid);
            rfss_summary = Some(rfss);
            site_summary = Some(site);
            channel_summary = Some(channel);
            state.identity.lra = Some(lra);
            state.identity.system_id = Some(sysid);
            state.identity.rfss_id = Some(rfss);
            state.identity.site_id = Some(site);
            let (text, frequency, uplink) = with_frequency(
                format!(
                    "RFSS Status Broadcast Explicit lra=0x{lra:02X} sysid=0x{sysid:03X} rfss={rfss} site={site} ch=0x{channel:04X} ch_r=0x{channel_r:04X} sysclass=0x{sysclass:02X} net={}",
                    u8::from(network_active)
                ),
                &state.idens,
                channel,
                Some(channel_r),
            );
            resolved = Some((frequency, uplink));
            text
        } else if opcode == 0xC5 && length >= 12 {
            // Unit-to-Unit Answer Request, extended: FQID source.
            let target = u24_at(bytes, pos + 2)?;
            let home = mac_home(bytes, pos + 5);
            let src = u24_at(bytes, pos + 9)?;
            destination_id = Some(target);
            source_id = Some(src);
            let mut text = format!(
                "Unit-to-Unit Answer Request Extended svc=0x{svc:02X} target={target} src={src}"
            );
            if let Some(home) = home {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0x5D {
            "Radio Unit Monitor Command Obsolete".to_string()
        } else if opcode == 0x5E && length >= 14 {
            // Radio Unit Monitor Enhanced Command (abbreviated): target,
            // group, source, flags, transmit time, key ID and algorithm.
            let target = u24_at(bytes, pos + 1)?;
            let group = u16_at(bytes, pos + 4)? as u16;
            let src = u24_at(bytes, pos + 6)?;
            let flags = bytes.get(pos + 9).copied().unwrap_or(0);
            let silent = flags & 0x80 != 0;
            let talkgroup_mode = flags & 0x40 != 0;
            let transmit_time = bytes.get(pos + 10).copied().unwrap_or(0);
            let key_id = u16_at(bytes, pos + 11)? as u16;
            let algid = bytes.get(pos + 13).copied().unwrap_or(0);
            destination_id = Some(target);
            source_id = Some(src);
            if talkgroup_mode {
                talkgroup = Some(u32::from(group));
            }
            format!(
                "Radio Unit Monitor Enhanced Command target={target} group={group} src={src} silent={} tg_mode={} time={transmit_time} alg=0x{algid:02X} kid=0x{key_id:04X}",
                u8::from(silent),
                u8::from(talkgroup_mode)
            )
        } else if opcode == 0x76 && length >= 10 {
            // Roaming Address Command: length octet, stack op, target FQID.
            let stack_op = bytes.get(pos + 2).copied().unwrap_or(0);
            let home = mac_home(bytes, pos + 3);
            let target = u24_at(bytes, pos + 7)?;
            destination_id = Some(target);
            let mut text =
                format!("Roaming Address Command stack_op=0x{stack_op:02X} target={target}");
            if let Some(home) = home {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0x77 && length >= 13 {
            let flags = bytes.get(pos + 2).copied().unwrap_or(0);
            let last = flags & 0x80 != 0;
            let sequence = flags & 0x0F;
            let target = u24_at(bytes, pos + 3)?;
            let home = mac_home(bytes, pos + 6);
            let src = u24_at(bytes, pos + 10)?;
            destination_id = Some(target);
            source_id = Some(src);
            let mut text = format!(
                "Roaming Address Update target={target} src={src} seq={sequence} last={}",
                u8::from(last)
            );
            if let Some(home) = home {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0xCC && length >= 14 {
            // Radio Unit Monitor Command - Extended VCH.
            let transmit_time = bytes.get(pos + 2).copied().unwrap_or(0);
            let flags = bytes.get(pos + 3).copied().unwrap_or(0);
            let silent = flags & 0x80 != 0;
            let multiplier = flags & 0x03;
            let target = u24_at(bytes, pos + 4)?;
            let home = mac_home(bytes, pos + 7);
            let src = u24_at(bytes, pos + 11)?;
            destination_id = Some(target);
            source_id = Some(src);
            let mut text = format!(
                "Radio Unit Monitor Command Extended VCH target={target} src={src} time={transmit_time} mult={multiplier} silent={}",
                u8::from(silent)
            );
            if let Some(home) = home {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0xD8 && length >= 14 {
            // Status Update - Extended VCH.
            let user = bytes.get(pos + 2).copied().unwrap_or(0);
            let unit = bytes.get(pos + 3).copied().unwrap_or(0);
            let target = u24_at(bytes, pos + 4)?;
            let home = mac_home(bytes, pos + 7);
            let src = u24_at(bytes, pos + 11)?;
            destination_id = Some(target);
            source_id = Some(src);
            let mut text = format!(
                "Status Update Extended VCH target={target} src={src} user=0x{user:02X} unit=0x{unit:02X}"
            );
            if let Some(home) = home {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if opcode == 0xDC && length >= 14 {
            let message = u16_at(bytes, pos + 2)? as u16;
            let target = u24_at(bytes, pos + 4)?;
            let home = mac_home(bytes, pos + 7);
            let src = u24_at(bytes, pos + 11)?;
            destination_id = Some(target);
            source_id = Some(src);
            let mut text = format!(
                "Message Update Extended VCH message=0x{message:04X} target={target} src={src}"
            );
            if let Some(home) = home {
                text.push_str(&format!(" home[{home}]"));
            }
            text
        } else if matches!(opcode, 0xE4 | 0xE5) && length >= if opcode == 0xE4 { 17 } else { 14 } {
            // Extended Function Command, extended VCH (0xE4, has a source
            // unit) or LCCH (0xE5, source WACN/SYSID only).
            let function = u16_at(bytes, pos + 2)? as u16;
            let class_id = function >> 8;
            let operand = function & 0xFF;
            let argument = u24_at(bytes, pos + 4)?;
            let target = u24_at(bytes, pos + 7)?;
            let b10 = u32::from(bytes.get(pos + 10).copied().unwrap_or(0));
            let b11 = u32::from(bytes.get(pos + 11).copied().unwrap_or(0));
            let b12 = u32::from(bytes.get(pos + 12).copied().unwrap_or(0));
            let b13 = u32::from(bytes.get(pos + 13).copied().unwrap_or(0));
            let wacn = (b10 << 12) | (b11 << 4) | ((b12 & 0xF0) >> 4);
            let sysid = ((b12 & 0x0F) << 8) | b13;
            destination_id = Some(target);
            let label = if opcode == 0xE4 {
                "Extended Function Command Extended VCH"
            } else {
                "Extended Function Command Extended LCCH"
            };
            let mut text = format!(
                "{label} class=0x{class_id:02X} operand=0x{operand:02X} argument={argument} target={target} source=0x{wacn:05X}:0x{sysid:03X}"
            );
            if opcode == 0xE4 {
                let src = u24_at(bytes, pos + 14)?;
                source_id = Some(src);
                text.push_str(&format!(" src={src}"));
            }
            text
        } else if (0x80..=0xBF).contains(&opcode) {
            let mfid = bytes.get(pos + 1).copied().unwrap_or(0);
            let shifted_harris =
                opcode == 0x80 && mfid == 0xAA && bytes.get(pos + 2) == Some(&0xA4);
            if shifted_harris {
                decode_harris_vendor(
                    bytes,
                    pos,
                    opcode,
                    length,
                    &state.idens,
                    &mut alias_summary,
                    &mut latitude_summary,
                    &mut longitude_summary,
                    &mut speed_summary,
                    &mut bearing_summary,
                    &mut emergency_summary,
                    &mut destination_id,
                    &mut source_id,
                    &mut channel_summary,
                    &mut frequency_summary,
                    &mut uplink_summary,
                )
            } else if mfid == 0x90 {
                decode_motorola_vendor(
                    bytes,
                    pos,
                    opcode,
                    length,
                    slot,
                    &state.idens,
                    &mut state.aliases,
                    &mut state.last_alias,
                    &mut alias_summary,
                    &mut alias_rid,
                    &mut destination_id,
                    &mut source_id,
                    &mut talkgroup,
                    &mut channel_summary,
                    &mut frequency_summary,
                    &mut uplink_summary,
                    &mut emergency_summary,
                    &mut encrypted_summary,
                )
            } else if mfid == 0xD8 {
                decode_tait_vendor(bytes, pos, opcode, length)
            } else if mfid == 0xA4 {
                decode_harris_vendor(
                    bytes,
                    pos,
                    opcode,
                    length,
                    &state.idens,
                    &mut alias_summary,
                    &mut latitude_summary,
                    &mut longitude_summary,
                    &mut speed_summary,
                    &mut bearing_summary,
                    &mut emergency_summary,
                    &mut destination_id,
                    &mut source_id,
                    &mut channel_summary,
                    &mut frequency_summary,
                    &mut uplink_summary,
                )
            } else {
                format!("Vendor op=0x{opcode:02X} mfid=0x{mfid:02X} len={length}")
            }
        } else {
            match mac_opcode_name(opcode) {
                Some(name) => name.to_string(),
                None => format!("op=0x{opcode:02X}"),
            }
        };
        if let Some((frequency, uplink)) = resolved {
            if frequency.is_some() {
                frequency_summary = frequency;
            }
            if uplink.is_some() {
                uplink_summary = uplink;
            }
        }
        messages.push(summary);
        if length > capacity.saturating_sub(offset) {
            break;
        }
        offset += length;
    }
    (!messages.is_empty()).then(|| MacSummary {
        text: messages.join("; "),
        talkgroup,
        destination_id,
        source_id,
        channel: channel_summary,
        frequency_hz: frequency_summary,
        uplink_hz: uplink_summary,
        wacn: wacn_summary,
        system_id: system_id_summary,
        rfss_id: rfss_summary,
        site_id: site_summary,
        lra: lra_summary,
        nac: nac_summary,
        source_alias: alias_summary,
        source_alias_rid: alias_rid,
        latitude: latitude_summary,
        longitude: longitude_summary,
        speed_kmh: speed_summary,
        bearing_deg: bearing_summary,
        emergency: emergency_summary,
        encrypted: encrypted_summary,
    })
}

/// Split a P25 Phase 2 voice frame payload into 72-bit AMBE+2 codewords.
pub fn voice_codewords(payload: &[u8]) -> Option<Vec<[bool; 72]>> {
    if payload.is_empty() {
        return None;
    }
    let mut bits = Vec::with_capacity(payload.len() * 8);
    for &byte in payload {
        for shift in (0..8).rev() {
            bits.push((byte >> shift) & 1 != 0);
        }
    }
    if bits.len() % 72 != 0 {
        return None;
    }
    Some(
        bits.chunks(72)
            .map(|chunk| {
                let mut codeword = [false; 72];
                codeword.copy_from_slice(chunk);
                codeword
            })
            .collect(),
    )
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push_str(&format!("{byte:02X}"));
    }
    text
}

/// Static bit ranges within a slot, as `(start, end)` pairs.
type BitRanges = &'static [(usize, usize)];

/// The two ACCH formats Phase 2 uses: (leading zero pad, payload symbols,
/// sent parity symbols, payload bits, data bits before the CRC-12).
#[derive(Clone, Copy)]
enum AcchKind {
    Facch,
    Sacch,
    Lcch,
}

impl AcchKind {
    fn layout(self) -> (usize, usize, usize, usize, usize, usize) {
        match self {
            // pad, payload symbols, sent parity, payload bits, data bits, max errors
            Self::Facch => (9, 26, 19, 156, 144, 9),
            Self::Sacch => (5, 30, 22, 180, 168, 11),
            Self::Lcch => (5, 30, 22, 180, 164, 11),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Facch => "FACCH",
            Self::Sacch => "SACCH",
            Self::Lcch => "LCCH",
        }
    }

    /// LCCH checks a CRC-16 over 164 bits and ends with the 12-bit NAC.
    fn is_lcch(self) -> bool {
        matches!(self, Self::Lcch)
    }

    /// Bit ranges within a 320-bit slot for the payload and the sent parity.
    fn ranges(self) -> (BitRanges, BitRanges) {
        match self {
            Self::Facch => (&[(2, 74), (76, 138), (180, 202)], &[(202, 244), (246, 318)]),
            Self::Sacch | Self::Lcch => (&[(2, 74), (76, 184)], &[(184, 244), (246, 318)]),
        }
    }
}

fn gather_ranges(bits: &[bool], base: usize, ranges: &[(usize, usize)]) -> Option<Vec<bool>> {
    let mut out = Vec::new();
    for &(start, end) in ranges {
        out.extend_from_slice(bits.get(base + start..base + end)?);
    }
    Some(out)
}

fn bits_to_symbols(bits: &[bool]) -> Vec<u8> {
    bits.chunks(6)
        .map(|chunk| {
            chunk
                .iter()
                .fold(0u8, |acc, &bit| (acc << 1) | u8::from(bit))
        })
        .collect()
}

fn symbols_to_bits(symbols: &[u8], bit_count: usize) -> Vec<bool> {
    let mut out = Vec::with_capacity(bit_count);
    for &symbol in symbols {
        for shift in (0..6).rev() {
            if out.len() >= bit_count {
                return out;
            }
            out.push((symbol >> shift) & 1 != 0);
        }
    }
    out
}

/// CRC-12 (x^12 + x^11 + x^7 + x^4 + x^2 + x + 1), zero preset, final
/// inversion, as P25 Phase 2 checks its FACCH/SACCH payloads.
fn crc12(bits: &[bool]) -> u16 {
    let mut register = 0u16;
    for &bit in bits {
        let feedback = ((register >> 11) & 1) ^ u16::from(bit);
        register = (register << 1) & 0xFFF;
        if feedback != 0 {
            register ^= 0x897;
        }
    }
    register ^ 0xFFF
}

/// A decoded ACCH burst: the MAC PDU bytes and, for an LCCH, its NAC.
struct AcchBurst {
    mac: Vec<u8>,
    nac: Option<u16>,
}

/// CRC-16 (CCITT 0x1021, zero preset, final inversion) over bit values, as
/// P25 Phase 2 checks an LCCH payload.
fn crc16_lb(bits: &[bool]) -> u16 {
    let mut crc = 0u16;
    for &bit in bits {
        let feedback = ((crc >> 15) & 1) ^ u16::from(bit);
        crc <<= 1;
        if feedback != 0 {
            crc ^= 0x1021;
        }
    }
    crc ^ 0xFFFF
}

/// Decode one ACCH burst (payload + punctured RS(63,35) parity) and check
/// its CRC.  Returns the MAC PDU bytes when both pass.
fn decode_acch(bits: &[bool], base: usize, kind: AcchKind) -> Option<AcchBurst> {
    let (pad, payload_symbols, parity_symbols, payload_bits, data_bits, max_errors) = kind.layout();
    let (payload_ranges, parity_ranges) = kind.ranges();
    let payload = gather_ranges(bits, base, payload_ranges)?;
    let parity = gather_ranges(bits, base, parity_ranges)?;
    if payload.len() < payload_bits || parity.len() < parity_symbols * 6 {
        return None;
    }
    let mut full = [0u8; 63];
    let payload = bits_to_symbols(&payload);
    let parity = bits_to_symbols(&parity);
    full[pad..pad + payload_symbols].copy_from_slice(&payload[..payload_symbols]);
    full[35..35 + parity_symbols].copy_from_slice(&parity[..parity_symbols]);
    let erasures: Vec<usize> = (35 + parity_symbols..63).collect();
    let corrected = rs_decode_erasures(&full, 28, &erasures, max_errors)?;
    let payload = symbols_to_bits(&corrected[pad..pad + payload_symbols], payload_bits);
    if kind.is_lcch() {
        // 164 CRC-covered bits (8 header + 144 message + 12 NAC), then CRC-16.
        let check = bits_to_u64(&payload[data_bits..data_bits + 16]) as u16;
        if crc16_lb(&payload[..data_bits]) != check {
            return None;
        }
        let nac = bits_to_u64(&payload[152..164]) as u16;
        return Some(AcchBurst {
            mac: pack_bits_msb(&payload[..152]),
            nac: Some(nac),
        });
    }
    let check = bits_to_u64(&payload[data_bits..]) as u16;
    if crc12(&payload[..data_bits]) != check {
        return None;
    }
    Some(AcchBurst {
        mac: pack_bits_msb(&payload[..data_bits]),
        nac: None,
    })
}

/// Slot-relative bit positions of the payload and parity fields, in the
/// order `decode_acch` gathers them.
fn acch_positions(kind: AcchKind) -> (Vec<usize>, Vec<usize>) {
    let expand = |ranges: &[(usize, usize)]| -> Vec<usize> {
        ranges.iter().flat_map(|&(start, end)| start..end).collect()
    };
    let (payload_ranges, parity_ranges) = kind.ranges();
    (expand(payload_ranges), expand(parity_ranges))
}

/// The scrambler bit at each slot-relative position for a slot that sits at
/// superframe index `position`.
fn slot_keystream(sequence: &[bool], position: usize, positions: &[usize]) -> Vec<bool> {
    positions
        .iter()
        .map(|&bit| sequence[(20 + 360 * position + bit) % 4320])
        .collect()
}

/// The 44-bit seed packed the way `scramble_bits` seeds its LFSR.
fn seed_from_state(state: u64) -> P25p2Seed {
    P25p2Seed {
        wacn: ((state >> 24) & 0xF_FFFF) as u32,
        sysid: ((state >> 12) & 0xFFF) as u16,
        nac: (state & 0xFFF) as u16,
    }
}

/// Recover the scrambler seed from one scrambled ACCH burst.
///
/// Reed-Solomon parity is linear over GF(64) and the LFSR keystream is
/// linear over GF(2), so descrambling satisfies
///
/// ```text
/// P(received data) XOR received parity
///     = P(keystream data) XOR keystream parity
/// ```
///
/// where `P` is the systematic parity encoder.  The left side is known;
/// the right side is a linear map of the 44 seed bits (one basis vector per
/// bit).  A 132-bit (FACCH: 114) system over GF(2) then fixes the seed,
/// provided the keystream basis spans all 44 bits.  `position` is the
/// slot's index (0..12) within the 180 ms superframe.  Returns `None` if the
/// burst is inconsistent with any seed (for example after a bit error).
fn recover_seed(bits: &[bool], base: usize, position: usize, kind: AcchKind) -> Option<P25p2Seed> {
    const PARITY: usize = 28;
    let (pad, payload_symbols, parity_symbols, _, _, _) = kind.layout();
    let (payload_ranges, parity_ranges) = kind.ranges();
    let payload = gather_ranges(bits, base, payload_ranges)?;
    let parity = gather_ranges(bits, base, parity_ranges)?;
    if payload.len() < payload_symbols * 6 || parity.len() < parity_symbols * 6 {
        return None;
    }
    let (payload_positions, parity_positions) = acch_positions(kind);
    let received_data = bits_to_symbols(&payload[..payload_symbols * 6]);
    let received_parity = bits_to_symbols(&parity[..parity_symbols * 6]);

    let mut data = [0u8; 35];
    data[pad..pad + payload_symbols].copy_from_slice(&received_data);
    let encoded = crate::dv::p25::rs_encode_shortened(&data, PARITY);

    let rows = parity_symbols * 6;
    let mut constant = vec![false; rows];
    for symbol in 0..parity_symbols {
        let predicted = encoded[35 + symbol] ^ received_parity[symbol];
        for bit in 0..6 {
            constant[symbol * 6 + bit] = (predicted >> (5 - bit)) & 1 != 0;
        }
    }

    // One column per seed bit: P(keystream data) XOR keystream parity.
    let mut basis: Vec<Vec<bool>> = Vec::with_capacity(44);
    for state_bit in 0..44u64 {
        let sequence = scramble_bits(seed_from_state(1 << state_bit), 4320);
        let key_data: Vec<bool> = slot_keystream(&sequence, position, &payload_positions);
        let key_parity: Vec<bool> = slot_keystream(&sequence, position, &parity_positions);
        let key_symbols = bits_to_symbols(&key_data);
        let key_parity_symbols = bits_to_symbols(&key_parity);
        let mut key_full = [0u8; 35];
        key_full[pad..pad + payload_symbols].copy_from_slice(&key_symbols);
        let key_encoded = crate::dv::p25::rs_encode_shortened(&key_full, PARITY);
        let mut column = Vec::with_capacity(rows);
        for symbol in 0..parity_symbols {
            let value = key_encoded[35 + symbol] ^ key_parity_symbols[symbol];
            for bit in 0..6 {
                column.push((value >> (5 - bit)) & 1 != 0);
            }
        }
        basis.push(column);
    }

    // Each row is one parity bit: 44 seed columns plus the right-hand side.
    let mut rows_of: Vec<u128> = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut value = 0u128;
        for (state_bit, column) in basis.iter().enumerate() {
            if column[row] {
                value |= 1 << state_bit;
            }
        }
        if constant[row] {
            value |= 1 << 127;
        }
        rows_of.push(value);
    }

    // Exact solve first: every equation consistent.
    if let Some(state) = solve_seed(&rows_of)
        && rows_hold(&rows_of, state)
        && slot_seed_decodes(bits, base, position, kind, state)
    {
        return Some(seed_from_state(state));
    }

    // A damaged burst leaves some equations wrong.  Deterministic RANSAC over
    // 44-row subsets recovers the seed while individual equations are bad;
    // the burst's own RS/CRC check keeps false solutions out.
    let mut order: Vec<usize> = (0..rows_of.len()).collect();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..160 {
        for i in (1..order.len()).rev() {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let j = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        let subset: Vec<u128> = order.iter().take(44).map(|&row| rows_of[row]).collect();
        if let Some(state) = solve_seed(&subset)
            && slot_seed_decodes(bits, base, position, kind, state)
        {
            return Some(seed_from_state(state));
        }
    }
    None
}

/// Solve a GF(2) system whose rows hold 44 seed columns and the right-hand
/// side in bit 127.  Returns the seed when the rows leave it unique.
fn solve_seed(rows: &[u128]) -> Option<u64> {
    let mut work = rows.to_vec();
    let mut pivot_of = [usize::MAX; 44];
    let mut rank = 0usize;
    for (column, pivot_slot) in pivot_of.iter_mut().enumerate() {
        let Some(found) = (rank..work.len()).find(|&row| (work[row] >> column) & 1 != 0) else {
            continue;
        };
        work.swap(rank, found);
        let pivot = work[rank];
        for (row, value) in work.iter_mut().enumerate() {
            if row != rank && (*value >> column) & 1 != 0 {
                *value ^= pivot;
            }
        }
        *pivot_slot = rank;
        rank += 1;
    }
    if rank != 44 {
        return None;
    }
    let mut state = 0u64;
    for column in 0..44 {
        if (work[pivot_of[column]] >> 127) & 1 != 0 {
            state |= 1 << column;
        }
    }
    Some(state)
}

/// Whether every row's right-hand side matches the state's left-hand side.
fn rows_hold(rows: &[u128], state: u64) -> bool {
    const MASK: u128 = (1u128 << 44) - 1;
    rows.iter().all(|&row| {
        let left = (row & MASK & u128::from(state)).count_ones() & 1 == 1;
        let right = (row >> 127) & 1 == 1;
        left == right
    })
}

/// Descramble one slot and check its ACCH RS/CRC.  This is the witness that
/// a candidate seed is the right one.
fn slot_seed_decodes(
    bits: &[bool],
    base: usize,
    position: usize,
    kind: AcchKind,
    state: u64,
) -> bool {
    if base + SLOT_BITS > bits.len() {
        return false;
    }
    let sequence = scramble_bits(seed_from_state(state), 4320);
    let mut slot = bits[base..base + SLOT_BITS].to_vec();
    for bit in 0..ISCH_AT {
        slot[bit] ^= sequence[(20 + 360 * position + bit) % 4320];
    }
    decode_acch(&slot, 0, kind).is_some()
}

/// Apply the superframe scrambler to a whole window, restoring the DUID bits
/// the site transmits clear.
fn descramble_slots(bits: &[bool], sequence: &[bool], offset: u8) -> Vec<bool> {
    let mut work = bits.to_vec();
    for slot in 0..SLOTS {
        let base = slot * SLOT_BITS;
        let position = (offset as usize + slot) % 12;
        for bit in 0..ISCH_AT {
            let at = base + bit;
            if at >= work.len() {
                break;
            }
            work[at] ^= sequence[(20 + 360 * position + bit) % 4320];
        }
        for &duid_at in &DUID_OFFSETS {
            let at = base + duid_at;
            if at < work.len() {
                work[at] = bits[at];
            }
        }
    }
    work
}

/// The superframe position (0..12) of the window's first timeslot, from the
/// I-ISCHs' channel/location pair.  A channel-1 I-ISCH names a slot whose
/// superframe position is `4 * location`; a channel-0 one names `4 *
/// location + 11 (mod 12)`; an S-ISCH can be at positions 1, 2, 5, 6, 9 or 10.
/// Every decoded ISCH constrains the window offset; the result is reported
/// only when the constraints leave exactly one position.
fn superframe_offset(slots: &[Slot; SLOTS]) -> Option<u8> {
    const SUPERFRAME_SLOTS: u8 = 12;
    let mut possible: Option<[bool; SUPERFRAME_SLOTS as usize]> = None;
    for (index, slot) in slots.iter().enumerate() {
        let Some(isch) = &slot.isch else {
            continue;
        };
        let mut mask = [false; SUPERFRAME_SLOTS as usize];
        if isch.is_sync {
            for class in [1u8, 2, 5, 6, 9, 10] {
                let offset = (class + SUPERFRAME_SLOTS - index as u8) % SUPERFRAME_SLOTS;
                mask[offset as usize] = true;
            }
        } else if isch.channel <= 1 {
            let class = if isch.channel == 1 {
                4 * isch.location
            } else {
                (4 * isch.location + 11) % SUPERFRAME_SLOTS
            };
            let offset = (class + SUPERFRAME_SLOTS - index as u8) % SUPERFRAME_SLOTS;
            mask[offset as usize] = true;
        } else {
            continue;
        }
        possible = Some(match possible {
            None => mask,
            Some(previous) => std::array::from_fn(|slot| previous[slot] && mask[slot]),
        });
    }
    let positions: Vec<u8> = possible?
        .iter()
        .enumerate()
        .filter(|(_, allowed)| **allowed)
        .map(|(position, _)| position as u8)
        .collect();
    (positions.len() == 1).then(|| positions[0])
}

/// The 8 DUID bits of a slot against the canonical codewords: nearest word
/// within two bit errors, only when that word is unique.
fn decode_duid(bits: &[bool], base: usize) -> Option<(u8, usize)> {
    let mut received = 0u8;
    for &offset in &DUID_OFFSETS {
        received = (received << 1) | u8::from(*bits.get(base + offset)?);
    }
    let mut best: Option<(u8, usize)> = None;
    let mut unique = true;
    for (value, &codeword) in DUID_CODEWORDS.iter().enumerate() {
        let distance = (codeword ^ received).count_ones() as usize;
        if distance > 2 {
            continue;
        }
        match best {
            None => best = Some((value as u8, distance)),
            Some((_, best_distance)) if distance < best_distance => {
                best = Some((value as u8, distance));
                unique = true;
            }
            Some((_, best_distance)) if distance == best_distance => unique = false,
            _ => {}
        }
    }
    best.filter(|_| unique)
}

/// A 40-bit ISCH word: the S-ISCH or an I-ISCH, nearest codeword.  The code
/// has minimum distance 14, so anything within six bits is unambiguous.
fn decode_isch(bits: &[bool], base: usize) -> Option<Isch> {
    let word = bits_to_u64(bits.get(base..base + 40)?);
    let sync_distance = (word ^ S_ISCH_WORD).count_ones() as usize;
    let mut best = (usize::MAX, 0usize);
    for (index, &codeword) in I_ISCH.iter().enumerate() {
        let distance = (word ^ codeword).count_ones() as usize;
        if distance < best.0 {
            best = (distance, index);
        }
    }
    if sync_distance <= 6 && sync_distance <= best.0 {
        return Some(Isch {
            channel: 0,
            location: 0,
            free: false,
            uf: 0,
            is_sync: true,
            errors: sync_distance,
        });
    }
    if best.0 > 6 {
        return None;
    }
    let information = best.1;
    Some(Isch {
        channel: ((information >> 5) & 0x03) as u8,
        location: ((information >> 3) & 0x03) as u8,
        free: (information >> 2) & 1 != 0,
        uf: (information & 0x03) as u8,
        is_sync: false,
        errors: best.0,
    })
}

fn duid_name(duid: u8) -> &'static str {
    match duid {
        0 => "4V voice",
        6 => "2V voice",
        3 => "SACCH",
        9 => "FACCH",
        4 => "LCCH",
        12 => "SACCH clear",
        15 => "FACCH clear",
        13 => "LCCH clear",
        10 => "DATCH",
        _ => "reserved",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window_bits(duids: [u8; 4], isch_indices: [Option<usize>; 4]) -> Vec<bool> {
        let mut bits = vec![false; READ_BITS];
        for (slot, &duid) in duids.iter().enumerate() {
            let base = slot * SLOT_BITS;
            let codeword = DUID_CODEWORDS[usize::from(duid)];
            for (i, &offset) in DUID_OFFSETS.iter().enumerate() {
                if base + offset < bits.len() {
                    bits[base + offset] = (codeword >> (7 - i)) & 1 != 0;
                }
            }
            if let Some(index) = isch_indices[slot]
                && base + ISCH_AT + 40 <= bits.len()
            {
                let word = I_ISCH[index];
                for (i, bit) in bits[base + ISCH_AT..base + ISCH_AT + 40]
                    .iter_mut()
                    .enumerate()
                {
                    *bit = (word >> (39 - i)) & 1 != 0;
                }
            }
        }
        bits
    }

    /// One window: S-ISCH, then four slots whose DUIDs and ISCHs are given.
    fn window_dibits(duids: [u8; 4], isch_indices: [Option<usize>; 4]) -> Vec<u8> {
        let bits = window_bits(duids, isch_indices);
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            bits.chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        dibits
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

    fn decode_dibits_only(dibits: &[u8]) -> Vec<DvFrame> {
        decode(&symbols_of(dibits), 6000.0)
    }

    #[test]
    fn window_reports_duids_and_isch() {
        // Channel 1, location 2 (index 48); channel 0, location 1 (index 8).
        let dibits = window_dibits([0, 3, 6, 9], [Some(48), Some(8), None, None]);
        let frames = decode_dibits_only(&dibits);
        let frame = frames.first().expect("window not decoded");
        assert!(frame.frame_type.contains("4V voice,SACCH,2V voice,FACCH"));
        assert!(
            frame.frame_type.contains("ch1 loc2"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("ch0 loc1"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.payload.len(), READ_BITS / 8);
    }

    #[test]
    fn superframe_position_comes_from_the_ischs() {
        // Slot 1 is a channel-0 I-ISCH at location 2 (superframe slot 7);
        // slot 2 is a channel-1 one at location 2 (slot 8).  Both say the
        // window's first timeslot is superframe slot 6.
        let dibits = window_dibits([0, 0, 0, 0], [None, Some(16), Some(48), None]);
        let frames = decode_dibits_only(&dibits);
        let frame = frames.first().expect("window not decoded");
        assert!(frame.frame_type.contains("sf=6"), "{}", frame.frame_type);

        // A channel-0 I-ISCH at location 0 in slot 1 is superframe slot 11;
        // a channel-1 one at location 0 in slot 2 is slot 12 (-> 0).  Both
        // put the window's first timeslot at 10.
        let dibits = window_dibits([0, 0, 0, 0], [None, Some(0), Some(32), None]);
        let frames = decode_dibits_only(&dibits);
        let frame = frames.first().expect("window not decoded");
        assert!(frame.frame_type.contains("sf=10"), "{}", frame.frame_type);
    }

    #[test]
    fn inconsistent_ischs_report_no_superframe_position() {
        // Slot 0 says 4; slot 1's channel-0 location 1 says 2.
        let dibits = window_dibits([0, 0, 0, 0], [Some(40), Some(8), None, None]);
        let frames = decode_dibits_only(&dibits);
        let frame = frames.first().expect("window not decoded");
        assert!(!frame.frame_type.contains("sf="), "{}", frame.frame_type);
    }

    #[test]
    fn s_isch_inside_a_slot_is_labelled() {
        // The third slot's ISCH is the next group's sync.
        let dibits = window_dibits([0, 0, 0, 0], [Some(8), None, None, None]);
        let mut dibits = dibits;
        let base = 2 * SLOT_BITS;
        let word = S_ISCH_WORD;
        for i in 0..40 {
            let bit = (word >> (39 - i)) & 1 != 0;
            let at = base + ISCH_AT + i;
            let dibit = (at / 2) + S_ISCH_DIBITS.len();
            let shift = 1 - (at % 2);
            if bit {
                dibits[dibit] |= 1 << shift;
            } else {
                dibits[dibit] &= !(1 << shift);
            }
        }
        let frames = decode_dibits_only(&dibits);
        let frame = frames.first().expect("window not decoded");
        assert!(frame.frame_type.contains("S-ISCH"), "{}", frame.frame_type);
    }

    #[test]
    fn isch_and_duid_errors_are_corrected() {
        let mut dibits = window_dibits([3, 0, 0, 0], [Some(48), Some(8), None, None]);
        // One DUID bit (slot 0, offset 1) and one ISCH bit in slot 0.
        dibits[S_ISCH_DIBITS.len()] ^= 1;
        let isch_bit = ISCH_AT;
        dibits[S_ISCH_DIBITS.len() + isch_bit / 2] ^= 1 << (1 - isch_bit % 2);
        let frames = decode_dibits_only(&dibits);
        let frame = frames
            .first()
            .expect("window with corrected bits not decoded");
        assert!(frame.frame_type.contains("SACCH"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("ch1 loc2"),
            "{}",
            frame.frame_type
        );
        assert!(frame.corrected_errors >= 2, "{}", frame.corrected_errors);
    }

    #[test]
    fn inverted_polarity_is_decoded() {
        let mut dibits = window_dibits([0, 0, 0, 0], [Some(8), Some(48), None, None]);
        for d in &mut dibits {
            *d ^= 2;
        }
        let frames = decode(&symbols_of(&dibits), 6000.0);
        let frame = frames.first().expect("inverted window not decoded");
        assert!(frame.inverted);
        assert!(frame.frame_type.contains("4V voice"));
    }

    #[test]
    fn a_single_isch_window_is_rejected() {
        // One ISCH cannot separate a real window from a correlation false
        // alarm.
        let dibits = window_dibits([0, 0, 0, 0], [Some(8), None, None, None]);
        assert!(decode_dibits_only(&dibits).is_empty());
    }

    #[test]
    fn noise_produces_no_p25p2_frames() {
        let mut state = 0x1234_5678u32;
        let symbols: Vec<f32> = (0..12_000)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((state >> 16) as i16 as f32) / 32768.0 * 3.0
            })
            .collect();
        assert!(decode(&symbols, 6000.0).is_empty());
    }

    fn test_seed() -> P25p2Seed {
        P25p2Seed {
            wacn: 0xBEE00,
            sysid: 0x1A5,
            nac: 0x293,
        }
    }

    fn slots_for(isch_indices: [Option<usize>; 4]) -> [Slot; SLOTS] {
        std::array::from_fn(|slot| Slot {
            duid: None,
            isch: isch_indices[slot].map(|index| Isch {
                channel: ((index >> 5) & 0x03) as u8,
                location: ((index >> 3) & 0x03) as u8,
                free: (index >> 2) & 1 != 0,
                uf: (index & 0x03) as u8,
                is_sync: false,
                errors: 0,
            }),
        })
    }

    #[test]
    fn seed_parsing_accepts_decimal_and_hex() {
        assert_eq!(
            parse_seed("0xBEE00:0x1A5:0x293"),
            Ok(P25p2Seed {
                wacn: 0xBEE00,
                sysid: 0x1A5,
                nac: 0x293
            })
        );
        assert_eq!(parse_seed("781824:421:659"), Ok(test_seed()));
        assert!(parse_seed("1:2").is_err());
        assert!(parse_seed("0x100000:0:0").is_err()); // WACN is 20 bits
        assert!(parse_seed("0:0x1000:0").is_err()); // SYSID is 12 bits
    }

    #[test]
    fn scrambler_sequence_is_seeded_and_repeatable() {
        let seed = test_seed();
        let sequence = scramble_bits(seed, 4320);
        assert_eq!(sequence.len(), 4320);
        assert_eq!(sequence, scramble_bits(seed, 4320));
        // A WACN with bit 19 set puts bit 43 of the seed high, which is the
        // first output bit.
        let high = P25p2Seed {
            wacn: 0x80000,
            sysid: 0,
            nac: 0,
        };
        assert!(scramble_bits(high, 1)[0]);
        assert_ne!(
            sequence,
            scramble_bits(P25p2Seed { nac: 0x292, ..seed }, 4320)
        );
    }

    #[test]
    fn seeded_decode_recovers_the_clear_payload() {
        let seed = test_seed();
        // Channel-0 location 2 in slot 1 and channel-1 location 2 in slot 2:
        // both pin the window's first timeslot to superframe slot 6.
        let isch_indices = [None, Some(16), Some(48), None];
        let clear = window_bits([0, 0, 0, 0], isch_indices);
        let offset = superframe_offset(&slots_for(isch_indices)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = base + bit;
                if at < on_air.len() {
                    on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
                }
            }
            // The site writes the DUID after scrambling it: clear on air.
            for &duid_at in &DUID_OFFSETS {
                let at = base + duid_at;
                if at < on_air.len() {
                    on_air[at] = clear[at];
                }
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        let symbols = symbols_of(&dibits);
        let frames = decode_with_seed(&symbols, 6000.0, Some(seed));
        let frame = frames.first().expect("seeded window not decoded");
        assert!(
            frame.frame_type.contains("descrambled"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.payload, pack_bits_msb(&clear));

        // Without the seed the payload stays as received.
        let raw = decode(&symbols, 6000.0);
        let raw_frame = raw.first().expect("window not decoded");
        assert!(!raw_frame.frame_type.contains("descrambled"));
        assert_eq!(raw_frame.payload, pack_bits_msb(&on_air));
    }

    fn bits_of(value: u64, count: usize) -> Vec<bool> {
        (0..count)
            .map(|i| (value >> (count - 1 - i)) & 1 != 0)
            .collect()
    }

    /// Encode a 144-bit MAC payload as a FACCH burst: CRC-12, nine zero
    /// data symbols, RS(63,35) parity, and the 19 sent parity symbols.
    fn encode_facch(data: &[bool]) -> (Vec<bool>, Vec<bool>) {
        let mut payload = data.to_vec();
        payload.extend(bits_of(u64::from(crc12(data)), 12));
        let mut symbols = [0u8; 35];
        symbols[9..35].copy_from_slice(&bits_to_symbols(&payload));
        let full = crate::dv::p25::rs_encode_shortened(&symbols, 28);
        let parity = symbols_to_bits(&full[35..54], 114);
        (payload, parity)
    }

    fn facch_window(seed: P25p2Seed, payload: &[bool], parity: &[bool]) -> Vec<f32> {
        let isch = [None, Some(16), Some(48), None];
        let duids = [0u8, 9, 0, 0];
        let mut clear = window_bits(duids, isch);
        let (payload_ranges, parity_ranges) = AcchKind::Facch.ranges();
        let base = SLOT_BITS;
        let mut source = payload.iter();
        for &(start, end) in payload_ranges {
            for bit in start..end {
                clear[base + bit] = *source.next().expect("payload bits");
            }
        }
        let mut source = parity.iter();
        for &(start, end) in parity_ranges {
            for bit in start..end {
                clear[base + bit] = *source.next().expect("parity bits");
            }
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = base + bit;
                on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[base + duid_at] = clear[base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        symbols_of(&dibits)
    }

    /// A scrambled window with a 4V (duid 0) or 2V (duid 6) voice burst in
    /// slot 2.  Returns the symbols and the codeword bits in transmission
    /// order.
    fn voice_window(seed: P25p2Seed, duid: u8) -> (Vec<f32>, Vec<bool>) {
        let isch = [None, Some(16), Some(48), None];
        // Only slot 2 carries the voice burst; the others are clear SACCH
        // so the test finds exactly one voice frame.
        let duids = [12u8, duid, 12, 12];
        let mut clear = window_bits(duids, isch);
        let ranges: &[(usize, usize)] = if duid == 6 { &VOICE_2V } else { &VOICE_4V };
        let base = SLOT_BITS;
        let mut expected = Vec::new();
        let mut counter = 0usize;
        for &(start, end) in ranges {
            for at in start..end {
                let bit = (counter * 11 + 5) % 7 < 3;
                clear[base + at] = bit;
                expected.push(bit);
                counter += 1;
            }
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let slot_base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = slot_base + bit;
                on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[slot_base + duid_at] = clear[slot_base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        (symbols_of(&dibits), expected)
    }

    #[test]
    fn four_v_voice_codewords_are_extracted() {
        let seed = test_seed();
        let (symbols, expected) = voice_window(seed, 0);
        let frames = decode_with_seed(&symbols, 6000.0, Some(seed));
        let voice = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("4V voice"))
            .expect("4V voice frame");
        assert!(voice.frame_type.contains("slot2"), "{}", voice.frame_type);
        assert!((voice.time_s - 0.030).abs() < 1e-6, "{}", voice.time_s);
        assert_eq!(voice.payload, pack_bits_msb(&expected));
        assert_eq!(voice.metadata.nac, Some(seed.nac));
        let codewords = voice_codewords(&voice.payload).expect("codewords");
        assert_eq!(codewords.len(), 4);
        let bits: Vec<bool> = codewords.iter().flatten().copied().collect();
        assert_eq!(bits, expected);

        // Without a seed the voice payload stays scrambled and is not
        // reported; this window has no ACCH burst to recover the seed from.
        let raw = decode(&symbols, 6000.0);
        assert!(
            !raw.iter().any(|frame| {
                frame.frame_type.starts_with("4V voice") || frame.frame_type.starts_with("2V voice")
            }),
            "voice reported without a seed"
        );
    }

    #[test]
    fn two_v_voice_codewords_are_extracted() {
        let seed = test_seed();
        let (symbols, expected) = voice_window(seed, 6);
        let frames = decode_with_seed(&symbols, 6000.0, Some(seed));
        let voice = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("2V voice"))
            .expect("2V voice frame");
        let codewords = voice_codewords(&voice.payload).expect("codewords");
        assert_eq!(codewords.len(), 2);
        let bits: Vec<bool> = codewords.iter().flatten().copied().collect();
        assert_eq!(bits, expected);
    }

    /// The whole receive path, not just the symbol-level helpers: a window
    /// with four 4V bursts is turned into 48 kHz discriminator audio one
    /// symbol at a time, sliced, descrambled and unpacked into voice frames.
    #[test]
    fn voice_survives_the_audio_pipeline() {
        let seed = test_seed();
        let isch = [None, Some(16), Some(48), None];
        let mut clear = window_bits([0, 0, 0, 0], isch);
        let mut expected: Vec<Vec<bool>> = Vec::new();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let mut bits = Vec::new();
            let mut counter = slot * 5;
            for &(start, end) in &VOICE_4V {
                for at in start..end {
                    let bit = (counter * 7 + slot * 3) % 11 < 5;
                    clear[base + at] = bit;
                    bits.push(bit);
                    counter += 1;
                }
            }
            expected.push(bits);
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        assert_eq!(offset, 6);
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                on_air[base + bit] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[base + duid_at] = clear[base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        let symbols = symbols_of(&dibits);
        let mut audio = Vec::with_capacity(symbols.len() * 8);
        for symbol in symbols {
            audio.extend(std::iter::repeat_n(symbol, 8));
        }

        let cfg = crate::dv::DvConfig {
            phases: 8,
            include_invalid: false,
            modes: vec![DvMode::P25Phase2],
            p25p2_seed: Some(seed),
        };
        let mut state = crate::dv::DvState::default();
        let frames = crate::dv::decode_dv_with_state(&audio, 48_000.0, &cfg, &mut state);
        let window = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("window"))
            .expect("window frame");
        assert!(window.frame_type.contains("descrambled"));
        assert!(window.frame_type.contains("sf=6"), "{}", window.frame_type);

        let voices: Vec<_> = frames
            .iter()
            .filter(|frame| frame.frame_type.starts_with("4V voice"))
            .collect();
        assert_eq!(voices.len(), 4, "voice frames: {voices:?}");
        for slot in 0..SLOTS {
            let wanted = format!("slot{}", slot + 1);
            let voice = voices
                .iter()
                .find(|frame| frame.frame_type.contains(&wanted))
                .unwrap_or_else(|| panic!("missing {wanted}"));
            let codewords = voice_codewords(&voice.payload).expect("codewords");
            let bits: Vec<bool> = codewords.iter().flatten().copied().collect();
            assert_eq!(bits, expected[slot], "{wanted}");
        }
    }

    #[test]
    fn voice_codewords_reject_partial_payloads() {
        assert!(voice_codewords(&[0u8; 8]).is_none());
        assert!(voice_codewords(&[]).is_none());
        assert_eq!(voice_codewords(&[0u8; 9]).map(|c| c.len()), Some(1));
    }

    #[test]
    fn facch_is_reed_solomon_and_crc_checked() {
        let seed = test_seed();
        let data: Vec<bool> = (0..144).map(|i| (i * 7 + 3) % 5 == 0).collect();
        let (payload, parity) = encode_facch(&data);
        let frames = decode_with_seed(&facch_window(seed, &payload, &parity), 6000.0, Some(seed));
        let frame = frames.first().expect("window not decoded");
        let expected = format!("FACCH2={}", hex_bytes(&pack_bits_msb(&data)));
        assert!(frame.frame_type.contains(&expected), "{}", frame.frame_type);

        // A CRC bit changed and the parity re-encoded: the RS code is valid
        // but the CRC-12 must reject the burst.
        let mut bad_payload = payload.clone();
        bad_payload[150] = !bad_payload[150];
        let mut symbols = [0u8; 35];
        symbols[9..35].copy_from_slice(&bits_to_symbols(&bad_payload));
        let full = crate::dv::p25::rs_encode_shortened(&symbols, 28);
        let bad_parity = symbols_to_bits(&full[35..54], 114);
        let frames = decode_with_seed(
            &facch_window(seed, &bad_payload, &bad_parity),
            6000.0,
            Some(seed),
        );
        let frame = frames.first().expect("window not decoded");
        assert!(
            !frame.frame_type.contains("FACCH2="),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn scrambler_is_linear_in_the_seed() {
        let seed = test_seed();
        let value =
            (u64::from(seed.wacn) << 24) | (u64::from(seed.sysid) << 12) | u64::from(seed.nac);
        let mut combined = vec![false; 4320];
        for bit in 0..44 {
            if (value >> bit) & 1 == 0 {
                continue;
            }
            let basis = scramble_bits(seed_from_state(1 << bit), 4320);
            for (slot, &set) in combined.iter_mut().zip(&basis) {
                *slot ^= set;
            }
        }
        assert_eq!(combined, scramble_bits(seed, 4320));
    }

    #[test]
    fn seed_is_recovered_from_a_scrambled_facch() {
        let seed = test_seed();
        let data: Vec<bool> = (0..144).map(|i| (i * 11 + 5) % 7 == 0).collect();
        let (payload, parity) = encode_facch(&data);
        let symbols = facch_window(seed, &payload, &parity);
        // No seed supplied: the decoder must solve for it and then read the
        // FACCH payload.
        let frame = decode(&symbols, 6000.0)
            .into_iter()
            .next()
            .expect("window not decoded");
        assert!(
            frame
                .frame_type
                .contains(&format!("seed={}:{}:{}", seed.wacn, seed.sysid, seed.nac)),
            "{}",
            frame.frame_type
        );
        assert!(
            frame
                .frame_type
                .contains(&format!("FACCH2={}", hex_bytes(&pack_bits_msb(&data)))),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.nac, Some(seed.nac));
    }

    #[test]
    fn seed_recovery_rejects_a_corrupted_burst() {
        let seed = test_seed();
        let data: Vec<bool> = (0..144).map(|i| (i * 3 + 1) % 4 == 0).collect();
        let (payload, parity) = encode_facch(&data);
        let symbols = facch_window(seed, &payload, &parity);
        // Flip one transmitted payload bit (the first bit of slot 2's FACCH
        // payload): the linear system no longer has an exact solution, and
        // the candidate must fail the RS/CRC check.
        let mut corrupted = symbols.clone();
        let payload_symbol = 20 + (SLOT_BITS + 2) / 2;
        corrupted[payload_symbol] = -corrupted[payload_symbol];
        let frames = decode(&corrupted, 6000.0);
        for frame in frames {
            assert!(!frame.frame_type.contains("seed="), "{}", frame.frame_type);
            assert!(
                !frame.frame_type.contains("FACCH2="),
                "{}",
                frame.frame_type
            );
        }
    }

    #[test]
    fn mac_service_options_set_emergency_and_encrypted_flags() {
        let mut state = P25p2State::default();
        let group_user = [0x01u8, 0xC3, 0x01, 0x23, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&group_user]), &mut state).expect("MAC");
        assert_eq!(summary.emergency, Some(true));
        assert_eq!(summary.encrypted, Some(true));

        let grant = [0x40u8, 0x40, 0x10, 0x05, 0x12, 0x34, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&grant]), &mut state).expect("grant MAC");
        assert_eq!(summary.emergency, None);
        assert_eq!(summary.encrypted, Some(true));

        let group_user_clear = [0x01u8, 0x03, 0x01, 0x23, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&group_user_clear]), &mut state).expect("clear MAC");
        assert_eq!(summary.emergency, None);
        assert_eq!(summary.encrypted, None);

        let service_request = [0x41u8, 0xC0, 0x00, 0x2A, 0x00, 0x45, 0x67];
        let summary =
            parse_mac(&mac_payload(&[&service_request]), &mut state).expect("service request MAC");
        assert_eq!(summary.emergency, Some(true));
        assert_eq!(summary.encrypted, Some(true));

        let answer = [0x45u8, 0xC0, 0x00, 0x45, 0x67, 0x00, 0x33, 0x44];
        let summary = parse_mac(&mac_payload(&[&answer]), &mut state).expect("answer request MAC");
        assert_eq!(summary.emergency, Some(true));
        assert_eq!(summary.encrypted, Some(true));
    }

    #[test]
    fn facch_mac_group_voice_grant_is_parsed() {
        let seed = test_seed();
        let mut mac = [0u8; 18];
        mac[0] = 0x80; // MAC PDU header: ACTIVE, offset 0
        mac[1] = 0x01; // Group Voice Channel User
        mac[2] = 0x03; // service options
        mac[3] = 0x01;
        mac[4] = 0x23; // talkgroup 0x123
        mac[5] = 0x00;
        mac[6] = 0x45;
        mac[7] = 0x67; // source 0x004567
        let data = crate::dv::demod::bytes_to_bits_msb(&mac);
        let (payload, parity) = encode_facch(&data);
        let frames = decode_with_seed(&facch_window(seed, &payload, &parity), 6000.0, Some(seed));
        let frame = frames.first().expect("window not decoded");
        assert!(
            frame
                .frame_type
                .contains("Group Voice Channel User tg=291 src=17767 svc=3"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("pdu=ACTIVE"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(291));
        assert_eq!(frame.metadata.destination_id, Some(291));
        assert_eq!(frame.metadata.source_id, Some(17767));
    }

    /// Encode an LCCH: 8-bit MAC header + 18-octet message + 12-bit NAC,
    /// CRC-16, five zero data symbols, RS(63,35) parity.
    fn encode_lcch(mac: &[u8; 19], nac: u16) -> (Vec<bool>, Vec<bool>) {
        let mut data = crate::dv::demod::bytes_to_bits_msb(mac);
        data.extend(bits_of(u64::from(nac), 12));
        let crc = crc16_lb(&data);
        data.extend(bits_of(u64::from(crc), 16));
        let symbols = bits_to_symbols(&data);
        let mut data35 = [0u8; 35];
        data35[5..35].copy_from_slice(&symbols);
        let full = crate::dv::p25::rs_encode_shortened(&data35, 28);
        let parity = symbols_to_bits(&full[35..57], 132);
        (data, parity)
    }

    fn lcch_window(seed: P25p2Seed, payload: &[bool], parity: &[bool]) -> Vec<f32> {
        let isch = [None, Some(16), Some(48), None];
        let duids = [0u8, 4, 0, 0];
        let mut clear = window_bits(duids, isch);
        let (payload_ranges, parity_ranges) = AcchKind::Lcch.ranges();
        let base = SLOT_BITS;
        let mut source = payload.iter();
        for &(start, end) in payload_ranges {
            for bit in start..end {
                clear[base + bit] = *source.next().expect("payload bits");
            }
        }
        let mut source = parity.iter();
        for &(start, end) in parity_ranges {
            for bit in start..end {
                clear[base + bit] = *source.next().expect("parity bits");
            }
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = base + bit;
                on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[base + duid_at] = clear[base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        symbols_of(&dibits)
    }

    #[test]
    fn lcch_reports_nac_and_mac_grant() {
        let seed = test_seed();
        let mut mac = [0u8; 19];
        mac[0] = 0x80; // MAC PDU header: ACTIVE, offset 0
        mac[1] = 0x01; // Group Voice Channel User
        mac[2] = 0x03;
        mac[3] = 0x01;
        mac[4] = 0x23; // talkgroup 0x123
        mac[5] = 0x00;
        mac[6] = 0x45;
        mac[7] = 0x67; // source 0x004567
        let (payload, parity) = encode_lcch(&mac, 0x293);
        let frames = decode_with_seed(&lcch_window(seed, &payload, &parity), 6000.0, Some(seed));
        let frame = frames.first().expect("window not decoded");
        let hex = hex_bytes(&mac);
        assert!(
            frame.frame_type.contains(&format!("LCCH2={hex}")),
            "{}",
            frame.frame_type
        );
        assert!(
            frame.frame_type.contains("nac=0x293"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.nac, Some(0x293));
        assert!(
            frame.frame_type.contains("pdu=ACTIVE"),
            "{}",
            frame.frame_type
        );
        assert!(
            frame
                .frame_type
                .contains("Group Voice Channel User tg=291 src=17767 svc=3"),
            "{}",
            frame.frame_type
        );
        assert_eq!(frame.metadata.talkgroup, Some(291));
        assert_eq!(frame.metadata.source_id, Some(17767));
    }

    #[test]
    fn seeded_decode_needs_a_unique_superframe_position() {
        // Inconsistent ISCHs leave the position unknown, so no descrambling.
        let isch_indices = [Some(40), Some(8), None, None];
        let clear = window_bits([0, 0, 0, 0], isch_indices);
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            clear
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        let frames = decode_with_seed(&symbols_of(&dibits), 6000.0, Some(test_seed()));
        let frame = frames.first().expect("window not decoded");
        assert!(
            !frame.frame_type.contains("descrambled"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn isch_information_bits_are_extracted() {
        // Index 53 = channel 1, location 2, free bit 1, UF count 1.
        let index = (1 << 5) | (2 << 3) | (1 << 2) | 1;
        let mut bits = vec![false; 40];
        for (i, bit) in bits.iter_mut().enumerate() {
            *bit = (I_ISCH[index] >> (39 - i)) & 1 != 0;
        }
        let isch = decode_isch(&bits, 0).expect("ISCH not decoded");
        assert_eq!(
            (isch.channel, isch.location, isch.free, isch.uf),
            (1, 2, true, 1)
        );
        assert!(!isch.is_sync);
        assert_eq!(isch.errors, 0);
    }
    fn iden_standard_message(
        id: u8,
        base_units: u32,
        spacing_units: u32,
        sign: bool,
        tx_raw: u32,
    ) -> [u8; 9] {
        let mut m = [0u8; 9];
        m[0] = 0x7D;
        m[1] = (id << 4) & 0xF0;
        m[2] = (u8::from(sign) << 2) | ((tx_raw >> 6) as u8 & 0x03);
        m[3] = ((tx_raw as u8 & 0x3F) << 2) | ((spacing_units >> 8) as u8 & 0x03);
        m[4] = spacing_units as u8;
        m[5..9].copy_from_slice(&base_units.to_be_bytes());
        m
    }

    fn iden_tdma_message(
        id: u8,
        chan_type: u8,
        base_units: u32,
        spacing_units: u32,
        sign: bool,
        tx_raw: u32,
    ) -> [u8; 9] {
        let mut m = [0u8; 9];
        m[0] = 0x73;
        m[1] = ((id & 0x0F) << 4) | (chan_type & 0x0F);
        m[2] = (u8::from(sign) << 7) | ((tx_raw >> 6) as u8 & 0x7F);
        m[3] = ((tx_raw as u8 & 0x3F) << 2) | ((spacing_units >> 8) as u8 & 0x03);
        m[4] = spacing_units as u8;
        m[5..9].copy_from_slice(&base_units.to_be_bytes());
        m
    }

    fn group_grant_message(channel: u16, group: u16, source: u32) -> [u8; 9] {
        let mut m = [0u8; 9];
        m[0] = 0x40;
        m[1] = 0x03;
        m[2..4].copy_from_slice(&channel.to_be_bytes());
        m[4..6].copy_from_slice(&group.to_be_bytes());
        m[6] = (source >> 16) as u8;
        m[7] = (source >> 8) as u8;
        m[8] = source as u8;
        m
    }

    fn mac_payload(messages: &[&[u8]]) -> Vec<u8> {
        let mut bytes = vec![0x80]; // MAC PDU header: ACTIVE, offset 0
        for message in messages {
            bytes.extend_from_slice(message);
        }
        bytes
    }

    /// 144-bit FACCH data with the given MAC messages in an 18-byte payload.
    fn facch_mac_bits(messages: &[&[u8]]) -> Vec<bool> {
        let mut bytes = mac_payload(messages);
        bytes.resize(18, 0);
        crate::dv::demod::bytes_to_bits_msb(&bytes)
    }

    #[test]
    fn iden_update_resolves_grant_frequencies() {
        let mut state = P25p2State::default();
        let iden = iden_standard_message(1, 170_000_000, 800, true, 2);
        let grant = group_grant_message(0x1123, 0x1234, 0x004567);
        let bytes = mac_payload(&[&iden, &grant]);
        let summary = parse_mac(&bytes, &mut state).expect("MAC summary");
        assert!(
            summary
                .text
                .contains("IDEN_UP id=1 base=850000000 spacing=100000 offset=500000"),
            "{}",
            summary.text
        );
        assert!(
            summary
                .text
                .contains("Group Voice Channel Grant ch=0x1123 tg=4660 src=17767 svc=0x03"),
            "{}",
            summary.text
        );
        assert!(
            summary.text.contains("freq_hz=879100000"),
            "{}",
            summary.text
        );
        assert!(
            summary.text.contains("uplink_hz=879600000"),
            "{}",
            summary.text
        );
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_600_000));
        assert_eq!(summary.talkgroup, Some(0x1234));
        assert_eq!(summary.source_id, Some(0x004567));
    }

    #[test]
    fn tdma_iden_update_applies_channel_type_slots_and_spacing_offsets() {
        let mut state = P25p2State::default();
        let iden = iden_tdma_message(2, 3, 170_000_000, 800, true, 4);
        let grant = group_grant_message(0x2006, 42, 7);
        let bytes = mac_payload(&[&iden, &grant]);
        let summary = parse_mac(&bytes, &mut state).expect("MAC summary");
        assert!(
            summary
                .text
                .contains("IDEN_UP_TDMA id=2 base=850000000 spacing=100000 offset=400000 slots=2"),
            "{}",
            summary.text
        );
        // Band 2, channel 6 divided by the 2 TDMA timeslots is carrier 3.
        assert_eq!(summary.frequency_hz, Some(850_300_000));
        assert_eq!(summary.uplink_hz, Some(850_700_000));
        assert!(
            summary.text.contains("freq_hz=850300000"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn vuhf_iden_update_reads_bandwidth_nibble_and_negative_offset() {
        let mut state = P25p2State::default();
        let mut m = [0u8; 9];
        m[0] = 0x74;
        m[1] = 0x05; // id 0, bandwidth/channel-type nibble 5
        m[2] = 0x01; // sign 0 -> negative, tx_raw high 7 bits = 1
        m[3] = 16u8 << 2; // tx_raw low 6 bits = 16 (total 80)
        m[4] = 100; // 100 * 125 Hz = 12.5 kHz spacing
        m[5..9].copy_from_slice(&30_000_000u32.to_be_bytes()); // 150 MHz base
        let summary = parse_mac(&mac_payload(&[&m]), &mut state).expect("MAC summary");
        assert!(
            summary
                .text
                .contains("IDEN_UP_VU id=0 base=150000000 spacing=12500 offset=-1000000 slots=1"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn band_table_carries_across_windows_for_grant_resolution() {
        let seed = test_seed();
        let iden = iden_standard_message(1, 170_000_000, 800, true, 2);
        let grant = group_grant_message(0x1123, 0x1234, 0x004567);
        let first_data = facch_mac_bits(&[&iden]);
        let second_data = facch_mac_bits(&[&grant]);
        let (p1, par1) = encode_facch(&first_data);
        let (p2, par2) = encode_facch(&second_data);
        let mut symbols = facch_window(seed, &p1, &par1);
        symbols.extend(facch_window(seed, &p2, &par2));
        let mut state = P25p2State::default();
        let frames = decode_with_state(&symbols, 6000.0, Some(seed), &mut state);
        let dump = || {
            frames
                .iter()
                .map(|frame| frame.frame_type.as_str())
                .collect::<Vec<_>>()
                .join(" | ")
        };
        assert!(
            frames
                .iter()
                .any(|frame| frame.frame_type.contains("IDEN_UP id=1")),
            "{}",
            dump()
        );
        let grant = frames
            .iter()
            .find(|frame| frame.frame_type.contains("Group Voice Channel Grant"))
            .expect("grant frame");
        // The IDEN message and the grant are in separate windows; the
        // band learned in the first must resolve the second.
        assert_eq!(grant.metadata.channel, Some(0x1123));
        assert_eq!(grant.metadata.frequency_hz, Some(879_100_000));
        assert_eq!(grant.metadata.uplink_hz, Some(879_600_000));
        assert_eq!(grant.metadata.talkgroup, Some(0x1234));
    }

    fn learned_state() -> P25p2State {
        let mut state = P25p2State::default();
        let iden = iden_standard_message(1, 170_000_000, 800, true, 2);
        let summary = parse_mac(&mac_payload(&[&iden]), &mut state).expect("IDEN");
        assert!(summary.text.contains("IDEN_UP id=1"), "{}", summary.text);
        state
    }

    #[test]
    fn telephone_grant_implicit_and_explicit_forms() {
        let mut state = learned_state();
        let mut implicit = [0u8; 10];
        implicit[0] = 0x49; // update, implicit
        implicit[2] = 0x03; // service options
        implicit[3..5].copy_from_slice(&0x1123u16.to_be_bytes());
        implicit[5..7].copy_from_slice(&171u16.to_be_bytes());
        implicit[7] = 0x00;
        implicit[8] = 0x45;
        implicit[9] = 0x67;
        let summary = parse_mac(&mac_payload(&[&implicit]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Telephone Interconnect Voice Channel Grant Update Implicit svc=0x03 ch=0x1123 timer=171 target=17767"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.destination_id, Some(0x004567));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_600_000));

        let mut explicit = [0u8; 12];
        explicit[0] = 0xC8; // explicit grant
        explicit[2] = 0x01;
        explicit[3..5].copy_from_slice(&0x1124u16.to_be_bytes());
        explicit[7..9].copy_from_slice(&500u16.to_be_bytes());
        explicit[9] = 0x00;
        explicit[10] = 0x12;
        explicit[11] = 0x34;
        let summary = parse_mac(&mac_payload(&[&explicit]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Telephone Interconnect Voice Channel Grant Explicit svc=0x01 ch=0x1124 timer=500 target=4660"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_200_000));
        // Explicit form carries CHAN-R between channel and timer.
        explicit[5..7].copy_from_slice(&0x1125u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&explicit]), &mut state).expect("MAC");
        assert_eq!(summary.uplink_hz, channel_frequency(&state.idens, 0x1125));
        // Channel 0 is not a valid channel for frequency resolution.
        assert_eq!(resolve_channel(&state.idens, 0), (None, None));
    }

    #[test]
    fn multiple_group_grants_implicit_and_explicit() {
        let mut state = learned_state();
        // 0x05: three service/channel/group entries.
        let mut implicit = [0u8; 16];
        implicit[0] = 0x05;
        let entries = [
            (0x03u8, 0x1123u16, 100u16),
            (0x02, 0x1124, 200),
            (0xC3, 0x1125, 300), // emergency+encrypted on the third entry
        ];
        for (index, (svc, channel, group)) in entries.iter().enumerate() {
            let at = 1 + index * 5;
            implicit[at] = *svc;
            implicit[at + 1..at + 3].copy_from_slice(&channel.to_be_bytes());
            implicit[at + 3..at + 5].copy_from_slice(&group.to_be_bytes());
        }
        let summary = parse_mac(&mac_payload(&[&implicit]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Group Voice Channel Grant Update Multiple ch=0x1123 tg=100 ch_b=0x1124 tg_b=200 ch_c=0x1125 tg_c=300"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.talkgroup, Some(100));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.emergency, Some(true));
        assert_eq!(summary.encrypted, Some(true));

        // 0x25: two service/CHAN-T/CHAN-R/group entries.
        let mut explicit = [0u8; 15];
        explicit[0] = 0x25;
        let entries = [
            (0x03u8, 0x1123u16, 0x1130u16, 111u16),
            (0xC3, 0x1124, 0x1131, 222), // emergency+encrypted on second entry
        ];
        for (index, (svc, channel, channel_r, group)) in entries.iter().enumerate() {
            let at = 1 + index * 7;
            explicit[at] = *svc;
            explicit[at + 1..at + 3].copy_from_slice(&channel.to_be_bytes());
            explicit[at + 3..at + 5].copy_from_slice(&channel_r.to_be_bytes());
            explicit[at + 5..at + 7].copy_from_slice(&group.to_be_bytes());
        }
        let summary = parse_mac(&mac_payload(&[&explicit]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Group Voice Channel Grant Update Multiple Explicit svc=0x03 ch=0x1123 ch_r=0x1130 tg=111 svc_b=0x03 ch_b=0x1124 ch_r_b=0x1131 tg_b=222"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        // CHAN-R 0x1130 (number 0x130 = 304) resolves to 880.4 MHz and is
        // the explicit uplink.
        assert_eq!(summary.uplink_hz, Some(880_400_000));
        assert_eq!(summary.emergency, Some(true));
        assert_eq!(summary.encrypted, Some(true));
    }

    #[test]
    fn sndcp_grants_paging_and_answer_requests() {
        let mut state = learned_state();
        let mut sndcp = [0u8; 9];
        sndcp[0] = 0x54;
        sndcp[1] = 0x20; // DSO
        sndcp[2..4].copy_from_slice(&0x1123u16.to_be_bytes());
        sndcp[4..6].copy_from_slice(&0x1124u16.to_be_bytes());
        sndcp[6] = 0x00;
        sndcp[7] = 0x45;
        sndcp[8] = 0x67;
        let summary = parse_mac(&mac_payload(&[&sndcp]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "SNDCP Data Channel Grant Explicit dso=0x20 ch=0x1123 ch_r=0x1124 target=17767"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_200_000));

        let mut announcement = [0u8; 9];
        announcement[0] = 0xD6;
        announcement[1] = 0x21;
        announcement[2] = 0x80; // AA set
        announcement[3..5].copy_from_slice(&0x1123u16.to_be_bytes());
        announcement[5..7].copy_from_slice(&0x1124u16.to_be_bytes());
        announcement[7..9].copy_from_slice(&0x1234u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&announcement]), &mut state).expect("MAC");
        assert!(summary.text.contains("aa=1"), "{}", summary.text);
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.frequency_hz, Some(879_100_000));

        // 0x11: two indirect group pages.
        let paging = [0x11u8, 0x01, 0x04, 0xD2, 0x04, 0xD3];
        let summary = parse_mac(&mac_payload(&[&paging]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("TDMA Indirect Group Paging count=2 tg1=1234 tg2=1235"),
            "{}",
            summary.text
        );
        // 0x12: one individual page with priority.
        let individual = [0x12u8, 0x80, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&individual]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("TDMA Individual Paging with Priority count=1 target1=17767 prio=1"),
            "{}",
            summary.text
        );
        // 0x45 unit-to-unit answer request.
        let mut answer = [0u8; 8];
        answer[0] = 0x45;
        answer[1] = 0x03;
        answer[2..5].copy_from_slice(&[0x00, 0x11, 0x22]);
        answer[5..8].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&answer]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Unit-to-Unit Answer Request svc=0x03 target=4386 src=13124"),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, Some(0x1122));
        assert_eq!(summary.source_id, Some(0x3344));
        // 0x4A telephone answer request: BCD digits + target.
        let mut tel = [0u8; 9];
        tel[0] = 0x4A;
        tel[1..6].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x90]);
        tel[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&tel]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Telephone Interconnect Answer Request number=1234567890 target=17767"),
            "{}",
            summary.text
        );
        tel[1..6].copy_from_slice(&[0x01, 0x2C, 0x3D, 0x4E, 0x50]);
        let summary = parse_mac(&mac_payload(&[&tel]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("number=012-3F4,50"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn status_broadcasts_fill_system_metadata_and_frequencies() {
        let mut state = learned_state();
        let mut rfss = [0u8; 9];
        rfss[0] = 0x7A;
        rfss[1] = 0x2A;
        rfss[2] = 0x36; // sysid high nibble + network active bit
        rfss[3] = 0x78;
        rfss[4] = 0x05;
        rfss[5] = 0x07;
        rfss[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        rfss[8] = 0x0F;
        let summary = parse_mac(&mac_payload(&[&rfss]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "RFSS Status Broadcast Implicit lra=0x2A sysid=0x678 rfss=5 site=7 ch=0x1123 sysclass=0x0F net=1"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.lra, Some(0x2A));
        assert_eq!(summary.system_id, Some(0x678));
        assert_eq!(summary.rfss_id, Some(5));
        assert_eq!(summary.site_id, Some(7));
        assert_eq!(summary.frequency_hz, Some(879_100_000));

        let mut nsb = [0u8; 11];
        nsb[0] = 0x7B;
        nsb[1] = 0x2A;
        // WACN 0x12345 (20 bits), SYSID 0x678 (12 bits).
        nsb[2] = 0x12;
        nsb[3] = 0x34;
        nsb[4] = 0x56;
        nsb[5] = 0x78;
        nsb[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        nsb[8] = 0x0F;
        nsb[9] = 0x02;
        nsb[10] = 0xA5;
        let summary = parse_mac(&mac_payload(&[&nsb]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Network Status Broadcast Abbreviated lra=0x2A wacn=0x12345 sysid=0x678 ch=0x1123 sysclass=0x0F nac=0x2A5"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.wacn, Some(0x12345));
        assert_eq!(summary.system_id, Some(0x678));
        assert_eq!(summary.nac, Some(0x2A5));
        assert_eq!(summary.frequency_hz, Some(879_100_000));

        let mut queued = [0u8; 9];
        queued[0] = 0x67;
        queued[1] = 0x83; // addl info flag + service type 3
        queued[2] = 0x04;
        queued[3..6].copy_from_slice(&[0x01, 0x02, 0x03]);
        queued[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&queued]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Deny Response svc=0x03 reason=0x04 target=17767 addl=0x010203"),
            "{}",
            summary.text
        );
    }

    fn set_bits(bytes: &mut [u8], pos: usize, start_bit: usize, count: usize, value: u32) {
        for i in 0..count {
            let bit = start_bit + i;
            let byte = pos + bit / 8;
            let shift = 7 - (bit % 8);
            let set = (value >> (count - 1 - i)) & 1 != 0;
            if set {
                bytes[byte] |= 1 << shift;
            } else {
                bytes[byte] &= !(1 << shift);
            }
        }
    }

    #[test]
    fn extended_iden_and_network_broadcasts() {
        let mut state = P25p2State::default();
        let iden1 = iden_standard_message(1, 170_000_000, 800, true, 2);
        parse_mac(&mac_payload(&[&iden1]), &mut state).expect("IDEN 1");
        let tdma = iden_tdma_message(2, 3, 170_000_000, 800, true, 4);
        let mut ext = [0u8; 14];
        ext[0] = 0xF3;
        ext[2..10].copy_from_slice(&tdma[1..9]);
        ext[10..14].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        let summary = parse_mac(&mac_payload(&[&ext]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "IDEN_UP_TDMA_EXT id=2 base=850000000 spacing=100000 offset=400000 slots=2 wacn=0x12345 sysid=0x678"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.wacn, Some(0x12345));
        assert_eq!(summary.system_id, Some(0x678));

        let grant = group_grant_message(0x2006, 42, 7);
        let summary = parse_mac(&mac_payload(&[&grant]), &mut state).expect("MAC");
        assert_eq!(summary.frequency_hz, Some(850_300_000));
        assert_eq!(summary.uplink_hz, Some(850_700_000));

        // Extended Network Status Broadcast: 0x7B + CHAN-R.
        let mut nsb = [0u8; 13];
        nsb[0] = 0xFB;
        nsb[1] = 0x2A;
        nsb[2] = 0x12;
        nsb[3] = 0x34;
        nsb[4] = 0x56;
        nsb[5] = 0x78;
        nsb[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        nsb[8..10].copy_from_slice(&0x1124u16.to_be_bytes());
        nsb[10] = 0x0F;
        nsb[11] = 0x02;
        nsb[12] = 0xA5;
        let summary = parse_mac(&mac_payload(&[&nsb]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Network Status Broadcast Extended lra=0x2A wacn=0x12345 sysid=0x678 ch=0x1123 ch_r=0x1124 sysclass=0x0F nac=0x2A5"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_200_000));
        assert_eq!(summary.nac, Some(0x2A5));

        // Extended Explicit Adjacent Status Broadcast: adds WACN.
        let mut asb = [0u8; 15];
        asb[0] = 0xFE;
        asb[1] = 0x2A;
        asb[2] = 0x26; // cfva 2, sysid high 6
        asb[3] = 0x78;
        asb[4] = 0x05;
        asb[5] = 0x07;
        asb[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        asb[8..10].copy_from_slice(&0x1124u16.to_be_bytes());
        asb[10] = 0x0F;
        asb[11..15].copy_from_slice(&[0x12, 0x34, 0x56, 0x00]);
        let summary = parse_mac(&mac_payload(&[&asb]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Adjacent Status Broadcast Extended Explicit lra=0x2A cfva=0x2 sysid=0x678 rfss=5 site=7 ch=0x1123 ch_r=0x1124 sysclass=0x0F wacn=0x12345"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.wacn, Some(0x12345));
        assert_eq!(summary.frequency_hz, Some(879_100_000));

        // Abbreviated adjacent status and secondary control broadcasts.
        let mut adj = [0u8; 9];
        adj[0] = 0x7C;
        adj[1] = 0x2A;
        adj[2] = 0xA6;
        adj[3] = 0x78;
        adj[4] = 5;
        adj[5] = 7;
        adj[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        adj[8] = 0x0F;
        let summary = parse_mac(&mac_payload(&[&adj]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Adjacent Status Broadcast Abbreviated lra=0x2A cfva=0xA sysid=0x678 rfss=5 site=7 ch=0x1123 sysclass=0x0F"
            ),
            "{}",
            summary.text
        );
        let mut sccb = [0u8; 9];
        sccb[0] = 0x79;
        sccb[1] = 5;
        sccb[2] = 7;
        sccb[3..5].copy_from_slice(&0x1123u16.to_be_bytes());
        sccb[5] = 0x0F;
        sccb[6..8].copy_from_slice(&0x1124u16.to_be_bytes());
        sccb[8] = 0x0F;
        let summary = parse_mac(&mac_payload(&[&sccb]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Secondary Control Channel Broadcast Implicit rfss=5 site=7 ch=0x1123 sysclass=0x0F ch_b=0x1124 sysclass_b=0x0F"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        let mut sccb_e = [0u8; 8];
        sccb_e[0] = 0xE9;
        sccb_e[1] = 5;
        sccb_e[2] = 7;
        sccb_e[3..5].copy_from_slice(&0x1123u16.to_be_bytes());
        sccb_e[5..7].copy_from_slice(&0x1124u16.to_be_bytes());
        sccb_e[7] = 0x0F;
        let summary = parse_mac(&mac_payload(&[&sccb_e]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Secondary Control Channel Broadcast Explicit"),
            "{}",
            summary.text
        );
        assert_eq!(summary.uplink_hz, Some(879_200_000));
    }

    #[test]
    fn registration_affiliation_and_release_messages() {
        let mut state = P25p2State::default();
        let mut aff = [0u8; 10];
        aff[0] = 0x68;
        aff[2] = 0x82; // LG 1, GAV 2
        aff[3..5].copy_from_slice(&0x00AAu16.to_be_bytes());
        aff[5..7].copy_from_slice(&0x1234u16.to_be_bytes());
        aff[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&aff]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Group Affiliation Response lg=1 gav=2 aga=0x00AA ga=4660 ta=17767"),
            "{}",
            summary.text
        );
        assert_eq!(summary.talkgroup, Some(0x1234));
        assert_eq!(summary.destination_id, Some(0x004567));

        let mut reg = [0u8; 10];
        reg[0] = 0x6C;
        reg[2] = 0x06; // RV 0, RES 0, SYSID high nibble 6
        reg[3] = 0x78;
        reg[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        reg[7..10].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&reg]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Unit Registration Response rv=0 res=0 sysid=0x678 sid=4386 src=13124"),
            "{}",
            summary.text
        );
        assert_eq!(summary.system_id, Some(0x678));
        assert_eq!(summary.source_id, Some(0x3344));

        let cmd = [0x6Du8, 0x00, 0x11, 0x22, 0x00, 0x33, 0x44];
        let summary = parse_mac(&mac_payload(&[&cmd]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Unit Registration Command target=4386 src=13124"),
            "{}",
            summary.text
        );

        let mut dereg = [0u8; 9];
        dereg[0] = 0x6F;
        dereg[2] = 0x12;
        dereg[3] = 0x34;
        dereg[4] = 0x56;
        dereg[5] = 0x78;
        dereg[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&dereg]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Unit Deregistration Ack wacn=0x12345 sysid=0x678 src=17767"),
            "{}",
            summary.text
        );
        // 0xEF shares the same deregistration layout and must be reachable.
        dereg[0] = 0xEF;
        let summary = parse_mac(&mac_payload(&[&dereg]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Unit Deregistration Ack wacn=0x12345 sysid=0x678 src=17767"),
            "{}",
            summary.text
        );
        assert_eq!(summary.wacn, Some(0x12345));

        let mut release = [0u8; 7];
        release[0] = 0x31;
        release[1] = 0xC0;
        release[2..5].copy_from_slice(&[0x00, 0x45, 0x67]);
        release[5] = 0x02;
        release[6] = 0xA5;
        let summary = parse_mac(&mac_payload(&[&release]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("MAC Release uf=1 ca=1 target=17767 cc=0x2A5"),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, Some(0x004567));

        let power = [0x30u8, 0x00, 0x45, 0x67, 0x3A];
        let summary = parse_mac(&mac_payload(&[&power]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Power Control Signal Quality target=17767 rf=0x3 ber=0xA"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn time_and_synchronization_broadcasts() {
        let mut state = P25p2State::default();
        let mut time = [0u8; 9];
        time[0] = 0x75;
        set_bits(&mut time, 0, 8, 1, 1); // date valid
        set_bits(&mut time, 0, 9, 1, 1); // time valid
        set_bits(&mut time, 0, 10, 1, 1); // local offset valid
        set_bits(&mut time, 0, 12, 12, 330); // +05:30
        set_bits(&mut time, 0, 24, 4, 12); // month
        set_bits(&mut time, 0, 28, 5, 14); // day
        set_bits(&mut time, 0, 33, 13, 25); // year 2025
        set_bits(&mut time, 0, 48, 5, 9); // hours
        set_bits(&mut time, 0, 53, 6, 30); // minutes
        set_bits(&mut time, 0, 59, 6, 45); // seconds
        let summary = parse_mac(&mac_payload(&[&time]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Time and Date Announcement date=2025-12-14 time=09:30:45 utc=+05:30"),
            "{}",
            summary.text
        );

        let sync = [0x70u8, 0x00, 0x04, 0x42, 0x33, 0x8E, 0x4B, 0xC2, 0xA3];
        let summary = parse_mac(&mac_payload(&[&sync]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Synchronization Broadcast us=0 ist=1 mm=0 mc=0 vl=1 ltoff=2 slots=675 date=2025-12-14 time=09:30:05 utc=+1.0h"
            ),
            "{}",
            summary.text
        );
    }

    #[test]
    fn service_status_and_query_messages() {
        let mut state = P25p2State::default();
        let service = [0x41u8, 0x03, 0x12, 0x34, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&service]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Group Voice Service Request tg=4660 src=17767 svc=0x03"),
            "{}",
            summary.text
        );
        assert_eq!(summary.talkgroup, Some(0x1234));

        let mut monitor = [0u8; 10];
        monitor[0] = 0x4C;
        monitor[2] = 5;
        monitor[3] = 0x81;
        monitor[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        monitor[7..10].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&monitor]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Radio Unit Monitor Command time=5 multiplier=1 silent=1 target=4386 src=13124"
            ),
            "{}",
            summary.text
        );

        let mut status = [0u8; 10];
        status[0] = 0x58;
        status[2] = 0x11;
        status[3] = 0x22;
        status[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        status[7..10].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&status]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Status Update Abbreviated target=4386 src=13124 user=0x11 unit=0x22"),
            "{}",
            summary.text
        );

        let query = [0x5Au8, 0x00, 0x11, 0x22, 0x00, 0x33, 0x44];
        let summary = parse_mac(&mac_payload(&[&query]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Status Query Abbreviated target=4386 src=13124"),
            "{}",
            summary.text
        );
        let alert = [0x5Fu8, 0x00, 0x11, 0x22, 0x00, 0x33, 0x44];
        let summary = parse_mac(&mac_payload(&[&alert]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("Call Alert Abbreviated"),
            "{}",
            summary.text
        );
        let aff_query = [0x6Au8, 0x00, 0x11, 0x22, 0x00, 0x33, 0x44];
        let summary = parse_mac(&mac_payload(&[&aff_query]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("Group Affiliation Query Abbreviated"),
            "{}",
            summary.text
        );

        let mut ext = [0u8; 11];
        ext[0] = 0xDA;
        ext[1..4].copy_from_slice(&[0x00, 0x11, 0x22]);
        ext[4..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        ext[8..11].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&ext]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Status Query Extended target=4386 src=13124 home[wacn=74565 sysid=1656 unit=13124]"
            ),
            "{}",
            summary.text
        );

        let mut msg = [0u8; 10];
        msg[0] = 0x5C;
        msg[2..4].copy_from_slice(&0xABCDu16.to_be_bytes());
        msg[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        msg[7..10].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&msg]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Message Update Abbreviated message=0xABCD target=4386 src=13124"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn ack_extended_function_and_registration_messages() {
        let mut state = P25p2State::default();
        let mut ack = [0u8; 9];
        ack[0] = 0x60;
        ack[1] = 0xC3;
        ack[2..6].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        ack[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&ack]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Acknowledge Response FNE Abbreviated svc=0x03 target=17767 target_fqid=0x12345:0x678"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, Some(0x004567));

        let mut func = [0u8; 9];
        func[0] = 0x64;
        func[1] = 0x01;
        func[2] = 0x02;
        func[3..6].copy_from_slice(&[0x00, 0x00, 0x03]);
        func[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&func]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Extended Function Command Abbreviated class=0x01 operand=0x02 argument=3 target=17767"
            ),
            "{}",
            summary.text
        );

        let mut location = [0u8; 10];
        location[0] = 0x6B;
        location[3..5].copy_from_slice(&0x1234u16.to_be_bytes());
        location[5] = 5;
        location[6] = 7;
        location[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&location]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Location Registration Response res=0 REG_ACCEPT tg=4660 rfss=5 site=7 target=17767"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.rfss_id, Some(5));
        assert_eq!(summary.talkgroup, Some(0x1234));

        let mut unit_ext = [0u8; 13];
        unit_ext[0] = 0xEC;
        unit_ext[3..7].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        unit_ext[7..10].copy_from_slice(&[0x00, 0x11, 0x22]);
        unit_ext[10..13].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&unit_ext]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Unit Registration Response Extended rv=0 res=0 wacn=0x12345 sysid=0x678 sid=4386 src=13124"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.wacn, Some(0x12345));
        assert_eq!(summary.source_id, Some(0x3344));

        let mut aff = [0u8; 16];
        aff[0] = 0xE8;
        aff[2] = 0x80; // local, accepted
        aff[3..5].copy_from_slice(&0x00AAu16.to_be_bytes());
        aff[5..7].copy_from_slice(&0x1234u16.to_be_bytes());
        aff[7..11].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        aff[11..13].copy_from_slice(&0x00CCu16.to_be_bytes());
        aff[13..16].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&aff]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Group Affiliation Response Extended lg=1 gav=0 aga=0x00AA ga=4660 source=0x12345:0x678 gid=204 ta=17767"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.talkgroup, Some(0x1234));

        let auth = [0x72u8; 9];
        let summary = parse_mac(&mac_payload(&[&auth]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("Authentication FNE Response"),
            "{}",
            summary.text
        );
        let auth_ext = [0xF2u8; 16];
        let summary = parse_mac(&mac_payload(&[&auth_ext]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Authentication FNE Response Extended"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn rfss_explicit_and_extended_unit_answer() {
        let mut state = learned_state();
        let mut rfss = [0u8; 11];
        rfss[0] = 0xFA;
        rfss[1] = 0x2A;
        rfss[2] = 0x16; // network active + sysid high nibble 6
        rfss[3] = 0x78;
        rfss[4] = 5;
        rfss[5] = 7;
        rfss[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        rfss[8..10].copy_from_slice(&0x1124u16.to_be_bytes());
        rfss[10] = 0x0F;
        let summary = parse_mac(&mac_payload(&[&rfss]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "RFSS Status Broadcast Explicit lra=0x2A sysid=0x678 rfss=5 site=7 ch=0x1123 ch_r=0x1124 sysclass=0x0F net=1"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_200_000));

        let mut answer = [0u8; 12];
        answer[0] = 0xC5;
        answer[1] = 0x03;
        answer[2..5].copy_from_slice(&[0x00, 0x11, 0x22]);
        answer[5..9].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        answer[9..12].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&answer]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Unit-to-Unit Answer Request Extended svc=0x03 target=4386 src=13124 home[wacn=74565 sysid=1656 unit=13124]"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, Some(0x1122));
    }

    #[test]
    fn extended_vch_roaming_and_enhanced_monitor_messages() {
        let mut state = P25p2State::default();
        let mut enhanced = [0u8; 14];
        enhanced[0] = 0x5E;
        enhanced[1..4].copy_from_slice(&[0x00, 0x11, 0x22]);
        enhanced[4..6].copy_from_slice(&0x1234u16.to_be_bytes());
        enhanced[6..9].copy_from_slice(&[0x00, 0x33, 0x44]);
        enhanced[9] = 0x40; // talkgroup mode
        enhanced[10] = 10;
        enhanced[11..13].copy_from_slice(&0x0042u16.to_be_bytes());
        enhanced[13] = 0x80;
        let summary = parse_mac(&mac_payload(&[&enhanced]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Radio Unit Monitor Enhanced Command target=4386 group=4660 src=13124 silent=0 tg_mode=1 time=10 alg=0x80 kid=0x0042"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.talkgroup, Some(0x1234));
        assert_eq!(summary.destination_id, Some(0x1122));

        let mut roaming = [0u8; 10];
        roaming[0] = 0x76;
        roaming[2] = 0x05;
        roaming[3..7].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        roaming[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&roaming]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Roaming Address Command stack_op=0x05 target=17767 home[wacn=74565 sysid=1656 unit=17767]"
            ),
            "{}",
            summary.text
        );

        let mut update = [0u8; 13];
        update[0] = 0x77;
        update[2] = 0x85; // last + sequence 5
        update[3..6].copy_from_slice(&[0x00, 0x11, 0x22]);
        update[6..10].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        update[10..13].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&update]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Roaming Address Update target=4386 src=13124 seq=5 last=1 home[wacn=74565 sysid=1656 unit=13124]"
            ),
            "{}",
            summary.text
        );

        let mut rum = [0u8; 14];
        rum[0] = 0xCC;
        rum[2] = 7;
        rum[3] = 0x81;
        rum[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        rum[7..11].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        rum[11..14].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&rum]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Radio Unit Monitor Command Extended VCH target=4386 src=13124 time=7 mult=1 silent=1 home[wacn=74565 sysid=1656 unit=13124]"
            ),
            "{}",
            summary.text
        );

        let mut status = [0u8; 14];
        status[0] = 0xD8;
        status[2] = 0x11;
        status[3] = 0x22;
        status[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        status[7..11].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        status[11..14].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&status]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Status Update Extended VCH target=4386 src=13124 user=0x11 unit=0x22 home[wacn=74565 sysid=1656 unit=13124]"
            ),
            "{}",
            summary.text
        );

        let mut msg = [0u8; 14];
        msg[0] = 0xDC;
        msg[2..4].copy_from_slice(&0xABCDu16.to_be_bytes());
        msg[4..7].copy_from_slice(&[0x00, 0x11, 0x22]);
        msg[7..11].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        msg[11..14].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&msg]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Message Update Extended VCH message=0xABCD target=4386 src=13124 home[wacn=74565 sysid=1656 unit=13124]"
            ),
            "{}",
            summary.text
        );

        let mut func = [0u8; 17];
        func[0] = 0xE4;
        func[2..4].copy_from_slice(&0x0102u16.to_be_bytes());
        func[4..7].copy_from_slice(&[0x00, 0x00, 0x03]);
        func[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        func[10..14].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        func[14..17].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&func]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Extended Function Command Extended VCH class=0x01 operand=0x02 argument=3 target=17767 source=0x12345:0x678 src=13124"
            ),
            "{}",
            summary.text
        );

        let mut func_l = [0u8; 14];
        func_l[0] = 0xE5;
        func_l[2..4].copy_from_slice(&0x0102u16.to_be_bytes());
        func_l[4..7].copy_from_slice(&[0x00, 0x00, 0x03]);
        func_l[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        func_l[10..14].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        let summary = parse_mac(&mac_payload(&[&func_l]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Extended Function Command Extended LCCH class=0x01 operand=0x02 argument=3 target=17767 source=0x12345:0x678"
            ),
            "{}",
            summary.text
        );

        let obsolete = [0x5Du8; 8];
        let summary = parse_mac(&mac_payload(&[&obsolete]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("Radio Unit Monitor Command Obsolete"),
            "{}",
            summary.text
        );
        let tel_user = [0x03u8, 0x03, 0x00, 0x0A, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&tel_user]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Telephone Interconnect Voice Channel User dst=17767 svc=3 timer=10"),
            "{}",
            summary.text
        );
    }

    fn lcch_bytes(message: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0x80];
        bytes.extend_from_slice(message);
        bytes.resize(19, 0);
        bytes
    }

    fn fragment_base(opcode: u8, data: &[u8]) -> Vec<u8> {
        // 18-byte LCCH segment: opcode, B1/MCO octet, then 16 payload octets
        // (the first of which is the Data Length).
        let mut message = vec![0u8; 18];
        message[0] = opcode;
        message[2..2 + data.len().min(16)].copy_from_slice(&data[..data.len().min(16)]);
        lcch_bytes(&message)
    }

    fn fragment_continuation(data: &[u8]) -> Vec<u8> {
        let mut message = vec![0u8; 18];
        message[0] = 0x10;
        message[1] = (2 + data.len()) as u8;
        message[2..2 + data.len()].copy_from_slice(data);
        lcch_bytes(&message)
    }

    #[test]
    fn multifragment_reassembles_status_query_and_checks_crc() {
        let mut state = P25p2State::default();
        let mut data = [0u8; 18];
        data[0] = 18;
        data[1..4].copy_from_slice(&[0x00, 0x11, 0x22]); // target 4386
        data[4..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]); // WACN 0x12345, SYSID 0x678
        data[8..11].copy_from_slice(&[0x00, 0x0A, 0x0B]); // SUID 2571
        data[11..14].copy_from_slice(&[0x00, 0x33, 0x44]); // source 13124
        let crc = crc16_lb(&crate::dv::demod::bytes_to_bits_msb(&data[..16]));
        data[16..18].copy_from_slice(&crc.to_be_bytes());

        let base = fragment_base(0xDB, &data);
        let summary = parse_mac_ctx(&base, &mut state, true, 0).expect("base summary");
        assert!(
            summary
                .text
                .contains("Multi-Fragment base 0xDB data_len=18 collected=16"),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, None);

        let cont = fragment_continuation(&data[16..18]);
        let summary = parse_mac_ctx(&cont, &mut state, true, 0).expect("continuation summary");
        assert!(
            summary.text.contains(
                "Status Query Multi-Fragment target=4386 src=13124 suid=0x12345:0x678.2571"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, Some(0x001122));
        assert_eq!(summary.source_id, Some(0x003344));

        // A corrupted continuation fails the multi-fragment CRC and yields
        // no metadata.
        let base = fragment_base(0xDB, &data);
        parse_mac_ctx(&base, &mut state, true, 0).expect("base summary");
        let mut bad = data[16..18].to_vec();
        bad[1] ^= 0x01;
        let cont = fragment_continuation(&bad);
        let summary = parse_mac_ctx(&cont, &mut state, true, 0).expect("continuation summary");
        assert!(
            summary
                .text
                .contains("Multi-Fragment 0xDB CRC-16 failed; not decoded"),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, None);

        // Fragments on FACCH/SACCH (non-LCCH) bursts use a separate assembly
        // space and complete with the same CRC check and decoding.
        let base = fragment_base(0xDB, &data);
        let summary = parse_mac_ctx(&base, &mut state, false, 0).expect("base summary");
        assert!(
            summary
                .text
                .contains("Multi-Fragment base 0xDB data_len=18 collected=16"),
            "{}",
            summary.text
        );
        let cont = fragment_continuation(&data[16..18]);
        let summary = parse_mac_ctx(&cont, &mut state, false, 0).expect("cont summary");
        assert!(
            summary
                .text
                .contains("Status Query Multi-Fragment target=4386"),
            "{}",
            summary.text
        );
        // LCCH and non-LCCH assembly spaces are independent.
        let lcch_base = fragment_base(0xDB, &data);
        parse_mac_ctx(&lcch_base, &mut state, true, 0).expect("lcch base");
        let summary = parse_mac_ctx(&cont, &mut state, false, 0).expect("isolated cont");
        assert!(
            summary
                .text
                .contains("Multi-Fragment continuation ignored: no active base"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn multifragment_unit_grant_resolves_channels() {
        let mut state = learned_state();
        let mut data = [0u8; 21];
        data[0] = 21;
        data[1] = 0x03;
        data[2..5].copy_from_slice(&[0x00, 0x33, 0x44]); // source
        data[5..9].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        data[9..12].copy_from_slice(&[0x00, 0x0A, 0x0B]);
        data[12..14].copy_from_slice(&[0x11, 0x23]); // CHAN-T 0x1123
        data[14..16].copy_from_slice(&[0x11, 0x24]); // CHAN-R 0x1124
        data[16..19].copy_from_slice(&[0x00, 0x45, 0x67]); // target
        let crc = crc16_lb(&crate::dv::demod::bytes_to_bits_msb(&data[..19]));
        data[19..21].copy_from_slice(&crc.to_be_bytes());

        let base = fragment_base(0xC7, &data);
        let summary = parse_mac_ctx(&base, &mut state, true, 0).expect("base summary");
        assert!(summary.text.contains("collected=16"), "{}", summary.text);
        let cont = fragment_continuation(&data[16..21]);
        let summary = parse_mac_ctx(&cont, &mut state, true, 0).expect("continuation summary");
        assert!(
            summary.text.contains(
                "Unit-to-Unit Voice Channel Grant Update Multi-Fragment svc=0x03 ch=0x1123 ch_r=0x1124 target=17767 src=13124 suid=0x12345:0x678.2571 freq_hz=879100000 uplink_hz=879200000"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_200_000));
        assert_eq!(summary.destination_id, Some(0x004567));
        assert_eq!(summary.source_id, Some(0x003344));
    }

    #[test]
    fn motorola_vendor_messages_parse_and_resolve_channels() {
        let mut state = learned_state();
        // Standard group regroup voice user (MFID 0/1, opcode 0x90).
        let standard = [0x90u8, 0x00, 0x12, 0x34, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&standard]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Group Regroup Voice User tg=4660 src=17767"),
            "{}",
            summary.text
        );
        assert_eq!(summary.talkgroup, Some(4660));
        assert_eq!(summary.destination_id, Some(4660));

        let mut update = [0u8; 7];
        update[0] = 0x83;
        update[1] = 0x90;
        update[2] = 0x03;
        update[3..5].copy_from_slice(&0x1234u16.to_be_bytes());
        update[5..7].copy_from_slice(&0x1123u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&update]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Motorola Group Regroup Voice Channel Update tg=4660 ch=0x1123 svc=0x03 freq_hz=879100000 uplink_hz=879600000"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        let mut invalid_update = update;
        invalid_update[5..7].copy_from_slice(&0u16.to_be_bytes());
        let summary =
            parse_mac(&mac_payload(&[&update, &invalid_update]), &mut state).expect("two updates");
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_600_000));

        // BSI: six octets of base-48 characters "TEST1234".
        let text = "TEST1234";
        let mut packed = 0u64;
        for ch in text.chars() {
            packed = (packed << 6) | u64::from(ch as u8 - 43);
        }
        let packed_bytes = packed.to_be_bytes();
        let mut bsi = [0u8; 9];
        bsi[0] = 0x85;
        bsi[1] = 0x90;
        bsi[2] = 9;
        bsi[3..9].copy_from_slice(&packed_bytes[2..8]);
        let summary = parse_mac(&mac_payload(&[&bsi]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Motorola System Broadcast BSI=\"TEST1234\""),
            "{}",
            summary.text
        );

        let mut deny = [0u8; 11];
        deny[0] = 0xA7;
        deny[1] = 0x90;
        deny[2] = 11;
        deny[3] = 0x83;
        deny[4] = 0x04;
        deny[5..8].copy_from_slice(&[0x01, 0x02, 0x03]);
        deny[8..11].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&deny]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Motorola Deny Response svc=0x03 reason=0x04 target=17767 addl=0x010203"),
            "{}",
            summary.text
        );
        assert_eq!(summary.destination_id, Some(0x004567));

        let mut ack = [0u8; 10];
        ack[0] = 0xA8;
        ack[1] = 0x90;
        ack[2] = 10;
        ack[3] = 0x03;
        ack[4..7].copy_from_slice(&[0x00, 0x33, 0x44]);
        ack[7..10].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&ack]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Motorola Acknowledge Response svc=0x03 target=17767 src=13124"),
            "{}",
            summary.text
        );

        let mut regroup = [0u8; 9];
        regroup[0] = 0x81;
        regroup[1] = 0x90;
        regroup[2] = 9;
        regroup[3..5].copy_from_slice(&0x1234u16.to_be_bytes());
        regroup[5..7].copy_from_slice(&100u16.to_be_bytes());
        regroup[7..9].copy_from_slice(&200u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&regroup]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Motorola Group Regroup Add Command sg=4660 wg=[100, 200]"),
            "{}",
            summary.text
        );

        let mut ext_func = [0u8; 11];
        ext_func[0] = 0x84;
        ext_func[1] = 0x90;
        ext_func[2] = 11;
        ext_func[3..5].copy_from_slice(&0x0200u16.to_be_bytes());
        ext_func[5..8].copy_from_slice(&[0x00, 0x01, 0x23]);
        ext_func[8..11].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&ext_func]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Motorola Group Regroup Extended Function Command class=0x02 operand=0x00 argument=291 target=17767"
            ),
            "{}",
            summary.text
        );

        let mut data_chan = [0u8; 16];
        data_chan[0] = 0x8B;
        data_chan[1] = 0x90;
        data_chan[2] = 16;
        data_chan[4..6].copy_from_slice(&0x1123u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&data_chan]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Motorola TDMA Data Channel ch=0x1123 freq_hz=879100000"),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
    }

    #[test]
    fn harris_vendor_messages_parse_and_resolve_channels() {
        let mut state = learned_state();
        let mut grant = [0u8; 12];
        grant[0] = 0xAC;
        grant[1] = 0xA4;
        grant[2] = 12;
        grant[4..6].copy_from_slice(&0x1123u16.to_be_bytes());
        grant[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        grant[9..12].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&grant]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "L3Harris Unit-to-Unit Data Channel Grant ch=0x1123 target=17767 src=13124 freq_hz=879100000 uplink_hz=879600000"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        let mut invalid_grant = grant;
        invalid_grant[4..6].copy_from_slice(&0u16.to_be_bytes());
        let summary =
            parse_mac(&mac_payload(&[&grant, &invalid_grant]), &mut state).expect("two grants");
        assert_eq!(summary.channel, Some(0x1123));
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.uplink_hz, Some(879_600_000));
        assert_eq!(summary.destination_id, Some(0x004567));
        assert_eq!(summary.source_id, Some(0x003344));

        let mut private = [0u8; 9];
        private[0] = 0xA0;
        private[1] = 0xA4;
        private[2] = 9;
        private[4..6].copy_from_slice(&0x1123u16.to_be_bytes());
        private[6..9].copy_from_slice(&[0x00, 0x45, 0x67]);
        let summary = parse_mac(&mac_payload(&[&private]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "L3Harris Private Data Channel Grant ch=0x1123 target=17767 freq_hz=879100000 uplink_hz=879600000"
            ),
            "{}",
            summary.text
        );

        let tait = [0xB5u8, 0xD8, 5, 0, 0];
        let summary = parse_mac(&mac_payload(&[&tait]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Tait Micro Slot Counter sc=0x0000 (0)"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn site_identity_carries_across_windows_and_ignores_neighbors() {
        let seed = test_seed();
        let iden = iden_standard_message(1, 170_000_000, 800, true, 2);
        let mut nsb = [0u8; 11];
        nsb[0] = 0x7B;
        nsb[1] = 0x2A;
        nsb[2] = 0x12;
        nsb[3] = 0x34;
        nsb[4] = 0x56;
        nsb[5] = 0x78;
        nsb[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        nsb[8] = 0x0F;
        nsb[9] = 0x02;
        nsb[10] = 0xA5;
        let mut rfss = [0u8; 9];
        rfss[0] = 0x7A;
        rfss[1] = 0x2A;
        rfss[2] = 0x06;
        rfss[3] = 0x78;
        rfss[4] = 5;
        rfss[5] = 7;
        rfss[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        rfss[8] = 0x0F;
        let grant = group_grant_message(0x1123, 0x1234, 0x004567);

        let mut symbols = Vec::new();
        for message in [&iden[..], &nsb[..], &rfss[..], &grant[..]] {
            let data = facch_mac_bits(&[message]);
            let (payload, parity) = encode_facch(&data);
            symbols.extend(facch_window(seed, &payload, &parity));
        }
        let mut state = P25p2State::default();
        let frames = decode_with_state(&symbols, 6000.0, Some(seed), &mut state);
        let grant_frame = frames
            .iter()
            .find(|frame| frame.frame_type.contains("Group Voice Channel Grant"))
            .expect("grant frame");
        assert_eq!(grant_frame.metadata.wacn, Some(0x12345));
        assert_eq!(grant_frame.metadata.system_id, Some(0x678));
        assert_eq!(grant_frame.metadata.nac, Some(0x2A5));
        assert_eq!(grant_frame.metadata.rfss_id, Some(5));
        assert_eq!(grant_frame.metadata.site_id, Some(7));
        assert_eq!(grant_frame.metadata.lra, Some(0x2A));
        assert_eq!(grant_frame.metadata.frequency_hz, Some(879_100_000));
        assert_eq!(grant_frame.metadata.uplink_hz, Some(879_600_000));
        assert_eq!(state.identity.system_id, Some(0x678));

        // An adjacent-site broadcast with a different SYSID must neither
        // overwrite the learned identity nor inherit it.
        let mut adj = [0u8; 9];
        adj[0] = 0x7C;
        adj[1] = 0x33;
        adj[2] = 0x09;
        adj[3] = 0x99;
        adj[4] = 9;
        adj[5] = 8;
        adj[6..8].copy_from_slice(&0x1123u16.to_be_bytes());
        adj[8] = 0x0F;
        let summary = parse_mac(&mac_payload(&[&adj]), &mut state).expect("ASB");
        assert_eq!(summary.system_id, Some(0x0999));
        assert_eq!(state.identity.system_id, Some(0x678));
        assert_eq!(state.identity.rfss_id, Some(5));
        assert_eq!(state.identity.site_id, Some(7));
    }

    #[test]
    fn motorola_regroup_grants_and_extended_voice_user() {
        let mut state = learned_state();
        let simple = [0x80u8, 0x90, 0x03, 0x12, 0x34, 0x00, 0x45, 0x67];
        let summary = parse_mac(&mac_payload(&[&simple]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Motorola Group Regroup Voice User tg=4660 src=17767 svc=0x03"),
            "{}",
            summary.text
        );
        assert_eq!(summary.talkgroup, Some(4660));
        assert_eq!(summary.source_id, Some(17767));
        // Service options set emergency/encrypted flags on regroup grants.
        let mut urgent = simple;
        urgent[2] = 0xC0;
        let summary = parse_mac(&mac_payload(&[&urgent]), &mut state).expect("MAC");
        assert_eq!(summary.emergency, Some(true));
        assert_eq!(summary.encrypted, Some(true));

        let mut ext = [0u8; 16];
        ext[0] = 0xA0;
        ext[1] = 0x90;
        ext[2] = 16;
        ext[3] = 0x03;
        ext[4..6].copy_from_slice(&0x1234u16.to_be_bytes());
        ext[6..9].copy_from_slice(&[0x00, 0x33, 0x44]);
        ext[9..13].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        ext[13..16].copy_from_slice(&[0x00, 0x0A, 0x0B]);
        let summary = parse_mac(&mac_payload(&[&ext]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Motorola Group Regroup Voice User Extended tg=4660 src=13124 svc=0x03 home[wacn=74565 sysid=1656 unit=2571]"
            ),
            "{}",
            summary.text
        );

        let mut implicit = [0u8; 11];
        implicit[0] = 0xA3;
        implicit[1] = 0x90;
        implicit[2] = 11;
        implicit[3] = 0x03;
        implicit[4..6].copy_from_slice(&0x1123u16.to_be_bytes());
        implicit[6..8].copy_from_slice(&0x1234u16.to_be_bytes());
        implicit[8..11].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&implicit]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Motorola Group Regroup Channel Grant Implicit tg=4660 ch=0x1123 src=13124 svc=0x03 freq_hz=879100000 uplink_hz=879600000"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.frequency_hz, Some(879_100_000));
        assert_eq!(summary.source_id, Some(13124));

        let mut explicit = [0u8; 13];
        explicit[0] = 0xA4;
        explicit[1] = 0x90;
        explicit[2] = 13;
        explicit[3] = 0x03;
        explicit[4..6].copy_from_slice(&0x1123u16.to_be_bytes());
        explicit[6..8].copy_from_slice(&0x1124u16.to_be_bytes());
        explicit[8..10].copy_from_slice(&0x1234u16.to_be_bytes());
        explicit[10..13].copy_from_slice(&[0x00, 0x33, 0x44]);
        let summary = parse_mac(&mac_payload(&[&explicit]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Motorola Group Regroup Channel Grant Explicit tg=4660 ch=0x1123 ch_r=0x1124 src=13124 svc=0x03 freq_hz=879100000 uplink_hz=879200000"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.uplink_hz, Some(879_200_000));

        let mut update = [0u8; 11];
        update[0] = 0xA5;
        update[1] = 0x90;
        update[2] = 11;
        update[3..5].copy_from_slice(&0x1123u16.to_be_bytes());
        update[5..7].copy_from_slice(&0x1234u16.to_be_bytes());
        update[7..9].copy_from_slice(&0x1124u16.to_be_bytes());
        update[9..11].copy_from_slice(&0x5678u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&update]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "Motorola Group Regroup Channel Grant Update tg=4660 ch=0x1123 tg_b=22136 ch_b=0x1124 freq_hz=879100000"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.channel, Some(0x1123));
    }

    #[test]
    fn voice_frames_inherit_same_window_grant_metadata() {
        let seed = test_seed();
        let isch = [None, Some(16), Some(48), None];
        let mut state = P25p2State {
            idens: learned_state().idens,
            ..Default::default()
        };

        let grant = group_grant_message(0x1123, 0x1234, 0x004567);
        let data = facch_mac_bits(&[&grant]);
        let (payload, parity) = encode_facch(&data);

        let duids = [12u8, 6, 9, 12];
        let mut clear = window_bits(duids, isch);
        // 2V voice burst in slot 2 (duid 6, slot index 1).
        let base = SLOT_BITS;
        for (counter, &(start, end)) in VOICE_2V.iter().enumerate() {
            for (offset, at) in (start..end).enumerate() {
                clear[base + at] = (counter * 144 + offset) % 5 == 0;
            }
        }
        // FACCH grant in slot 3 (duid 9, slot index 2).
        let (payload_ranges, parity_ranges) = AcchKind::Facch.ranges();
        let acch_base = 2 * SLOT_BITS;
        let mut source = payload.iter();
        for &(start, end) in payload_ranges {
            for bit in start..end {
                clear[acch_base + bit] = *source.next().expect("payload bits");
            }
        }
        let mut source = parity.iter();
        for &(start, end) in parity_ranges {
            for bit in start..end {
                clear[acch_base + bit] = *source.next().expect("parity bits");
            }
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = base + bit;
                on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[base + duid_at] = clear[base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        let frames = decode_with_state(&symbols_of(&dibits), 6000.0, Some(seed), &mut state);
        let voice = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("2V voice"))
            .expect("voice frame");
        assert_eq!(voice.metadata.talkgroup, Some(0x1234));
        assert_eq!(voice.metadata.source_id, Some(0x004567));
        assert_eq!(voice.metadata.channel, Some(0x1123));
        assert_eq!(voice.metadata.frequency_hz, Some(879_100_000));
        assert_eq!(voice.metadata.uplink_hz, Some(879_600_000));
    }

    #[test]
    fn mac_parser_survives_truncated_and_random_bursts() {
        // Every opcode at every short length with several fill patterns must
        // not read past the supplied burst.
        for len in 1..=24usize {
            for opcode in 0..=255u8 {
                for fill in [0x00u8, 0xFF, 0x55, 0xA4] {
                    let mut bytes = vec![fill; len];
                    bytes[0] = 0x80;
                    if len >= 2 {
                        bytes[1] = opcode;
                    }
                    let mut state = P25p2State::default();
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        parse_mac_ctx(&bytes, &mut state, true, 0);
                    }));
                    assert!(
                        outcome.is_ok(),
                        "MAC parser panicked on len={len} opcode=0x{opcode:02X} fill=0x{fill:02X}: {bytes:02X?}"
                    );
                }
            }
        }
        // Pseudo-random bursts, including fragmented LCCH streams.
        let mut state_value = 0x1234_5678u32;
        for len in 0..=24usize {
            for _ in 0..200 {
                let mut bytes = vec![0u8; len];
                for byte in &mut bytes {
                    state_value = state_value.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    *byte = (state_value >> 16) as u8;
                }
                let mut state = P25p2State::default();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    parse_mac_ctx(&bytes, &mut state, true, 0);
                    parse_mac_ctx(&bytes, &mut state, false, 1);
                }));
                assert!(
                    outcome.is_ok(),
                    "MAC parser panicked on random burst: {bytes:02X?}"
                );
            }
        }
    }

    fn push_bits(bits: &mut Vec<bool>, value: u32, count: usize) {
        for i in (0..count).rev() {
            bits.push((value >> i) & 1 != 0);
        }
    }

    fn pack_alias_bits(bits: &[bool]) -> Vec<u8> {
        bits.chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .fold(0u8, |acc, &bit| (acc << 1) | u8::from(bit))
            })
            .collect()
    }

    fn encode_alias_bytes(plain: &[u8]) -> Vec<u8> {
        let num_bytes = plain.len();
        let mut accumulator = num_bytes as u16;
        let mut out = Vec::with_capacity(num_bytes);
        for &want in plain {
            let mut found = None;
            for candidate in 0u16..=255 {
                let accum_mult = accumulator.wrapping_mul(293).wrapping_add(0x72E9);
                let lut = MOTO_ALIAS_LUT[usize::from(candidate as u8)];
                let mult1 = lut.wrapping_sub((accum_mult >> 8) as u8);
                let mut mult2: u8 = 1;
                let mut shortstop = (accum_mult as u8) | 1;
                let increment = shortstop.wrapping_shl(1);
                for _ in 0..256 {
                    if shortstop == 1 {
                        break;
                    }
                    shortstop = shortstop.wrapping_add(increment);
                    mult2 = mult2.wrapping_add(2);
                }
                if mult1.wrapping_mul(mult2) == want {
                    found = Some(candidate as u8);
                    break;
                }
            }
            let encoded = found.expect("inverse scramble");
            out.push(encoded);
            accumulator = accumulator.wrapping_add(u16::from(encoded) + 1);
        }
        out
    }

    #[test]
    fn motorola_apx_talker_alias_assembles_from_header_and_block() {
        // UTF-16BE "TEST".
        let plain = [0x00, b'T', 0x00, b'E', 0x00, b'S', 0x00, b'T'];
        let encoded = encode_alias_bytes(&plain);

        let mut record = Vec::new();
        push_bits(&mut record, 0x12345, 20); // WACN
        push_bits(&mut record, 0x678, 12); // SYSID
        push_bits(&mut record, 0x004567, 24); // RID
        for &byte in &encoded {
            push_bits(&mut record, u32::from(byte), 8);
        }
        let mut crc_input = record.clone();
        let crc = crc16_lb(&crc_input);
        push_bits(&mut crc_input, u32::from(crc), 16);
        record = crc_input;
        assert_eq!(record.len(), 136);
        assert_eq!(record.len() % 8, 0);

        // Header message: opcode 0x91, MFID 0x90, length 17, ta_len=1,
        // sequence 5, record bits 0..64 in lc[72..136].
        let mut lc = vec![false; 136];
        let set_bits = |lc: &mut Vec<bool>, start: usize, value: u32, count: usize| {
            for i in 0..count {
                lc[start + i] = (value >> (count - 1 - i)) & 1 != 0;
            }
        };
        set_bits(&mut lc, 0, 0x91, 8);
        set_bits(&mut lc, 8, 0x90, 8);
        set_bits(&mut lc, 16, 17, 8);
        set_bits(&mut lc, 40, 1, 8); // block count
        set_bits(&mut lc, 64, 5, 4); // sequence
        lc[72..136].copy_from_slice(&record[0..64]);
        let header = pack_alias_bits(&lc);
        assert_eq!(header.len(), 17);

        // Block 1 message: data 100 bits at lc[36..136].
        let mut block_lc = vec![false; 136];
        set_bits(&mut block_lc, 0, 0x95, 8);
        set_bits(&mut block_lc, 8, 0x90, 8);
        set_bits(&mut block_lc, 16, 17, 8);
        set_bits(&mut block_lc, 24, 1, 8); // block number
        set_bits(&mut block_lc, 32, 5, 4); // sequence
        block_lc[36..36 + 72].copy_from_slice(&record[64..136]);
        let block = pack_alias_bits(&block_lc);
        assert_eq!(block.len(), 17);

        let mut state = P25p2State::default();
        let summary =
            parse_mac_ctx(&mac_payload(&[&header]), &mut state, false, 0).expect("header summary");
        assert!(
            summary
                .text
                .contains("Motorola Talker Alias Header sn=5 blocks=1"),
            "{}",
            summary.text
        );
        assert_eq!(summary.source_alias, None);

        // A repeated header keeps the assembly alive.
        let summary =
            parse_mac_ctx(&mac_payload(&[&header]), &mut state, false, 0).expect("repeat summary");
        assert!(
            summary
                .text
                .contains("Motorola Talker Alias Header repeat sn=5 blocks=1"),
            "{}",
            summary.text
        );

        let summary =
            parse_mac_ctx(&mac_payload(&[&block]), &mut state, false, 0).expect("block summary");
        assert!(
            summary.text.contains(
                "Motorola Talker Alias wacn=0x12345 sysid=0x678 rid=17767 alias=\"TEST\""
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.source_alias.as_deref(), Some("TEST"));
        assert_eq!(summary.source_alias_rid, Some(17767));
        assert_eq!(state.last_alias, Some((17767, "TEST".to_string())));
    }

    #[test]
    fn harris_talker_alias_message() {
        let mut state = P25p2State::default();
        let mut message = vec![0u8; 17];
        message[0] = 0xA8;
        message[1] = 0xA4;
        message[2] = 17;
        message[3..17].copy_from_slice(b"TEST,ALIAS 123");
        let summary = parse_mac(&mac_payload(&[&message]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("L3Harris Talker Alias alias=\"TEST.ALIAS 123\""),
            "{}",
            summary.text
        );
        assert_eq!(summary.source_alias.as_deref(), Some("TEST.ALIAS 123"));
    }

    #[test]
    fn harris_gps_location_body_decodes_position() {
        let mut state = P25p2State::default();
        let body: [u8; 14] = [
            0x00, 0x00, 0x1E, 0x16, 0x00, 0x00, 0x00, 0x2D, 0x1C, 0x20, 0x84, 0x00, 0x03, 0x10,
        ];
        let mut message = [0u8; 17];
        message[0] = 0xAA;
        message[1] = 0xA4;
        message[2] = 17;
        message[3..17].copy_from_slice(&body);
        let summary = parse_mac(&mac_payload(&[&message]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "L3Harris GPS Location lat=22.500000 lon=45.000000 speed=0.0 quality=GPS sats=0 heading=90.0 time=02:00:00"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.latitude, Some(22.5));
        assert_eq!(summary.longitude, Some(45.0));
        assert_eq!(summary.speed_kmh, Some(0.0));
        assert_eq!(summary.bearing_deg, Some(90));
        assert_eq!(summary.emergency, None);

        // Legacy shifted form: 80 AA A4 11 + body (18 octets total).
        let mut shifted = vec![0u8; 18];
        shifted[0] = 0x80;
        shifted[1] = 0xAA;
        shifted[2] = 0xA4;
        shifted[3] = 17;
        shifted[4..18].copy_from_slice(&body);
        let summary = parse_mac(&mac_payload(&[&shifted]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "L3Harris GPS Location lat=22.500000 lon=45.000000 speed=0.0 quality=GPS sats=0 heading=90.0 time=02:00:00"
            ),
            "{}",
            summary.text
        );
        assert_eq!(summary.latitude, Some(22.5));
        assert_eq!(summary.longitude, Some(45.0));

        // Quality 0 (no fix) must not report a position.
        let mut no_fix = body;
        no_fix[13] = 0x00;
        let mut message = [0u8; 17];
        message[0] = 0xAA;
        message[1] = 0xA4;
        message[2] = 17;
        message[3..17].copy_from_slice(&no_fix);
        let summary = parse_mac(&mac_payload(&[&message]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("L3Harris GPS Location no fix"),
            "{}",
            summary.text
        );
        assert_eq!(summary.latitude, None);
    }

    #[test]
    fn harris_group_regroup_command_parses_members() {
        let mut state = P25p2State::default();
        let mut wgid = vec![0u8; 13];
        wgid[0] = 0xB0;
        wgid[1] = 0xA4;
        wgid[2] = 13;
        wgid[3] = 0x65; // Patch, WGID mode, Active, ssn=5
        wgid[4..6].copy_from_slice(&401u16.to_be_bytes());
        wgid[6..8].copy_from_slice(&0x1234u16.to_be_bytes());
        wgid[8] = 0x84;
        wgid[9..11].copy_from_slice(&100u16.to_be_bytes());
        wgid[11..13].copy_from_slice(&200u16.to_be_bytes());
        let summary = parse_mac(&mac_payload(&[&wgid]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "L3Harris Group Regroup Explicit Encryption Command Patch Active ssn=5 sg=401 key=0x1234 alg=0x84 wgid=[100, 200]"
            ),
            "{}",
            summary.text
        );

        let mut wuid = vec![0u8; 11];
        wuid[0] = 0xB0;
        wuid[1] = 0xA4;
        wuid[2] = 11;
        wuid[3] = 0x80; // Simulselect
        wuid[4..6].copy_from_slice(&402u16.to_be_bytes());
        wuid[6..8].copy_from_slice(&0x4321u16.to_be_bytes());
        wuid[8..11].copy_from_slice(&[0x00, 0x11, 0x22]);
        let summary = parse_mac(&mac_payload(&[&wuid]), &mut state).expect("MAC");
        assert!(
            summary.text.contains(
                "L3Harris Group Regroup Explicit Encryption Command Simulselect Inactive ssn=0 sg=402 key=0x4321 wuid=[4386]"
            ),
            "{}",
            summary.text
        );
    }

    #[test]
    fn tait_vendor_messages_decode() {
        let mut state = P25p2State::default();
        let slot = [0xB5u8, 0xD8, 5, 0x1A, 0x2B];
        let summary = parse_mac(&mac_payload(&[&slot]), &mut state).expect("MAC");
        assert!(
            summary
                .text
                .contains("Tait Micro Slot Counter sc=0x1A2B (6699)"),
            "{}",
            summary.text
        );
        let generic = [0x80u8, 0xD8, 6, 0xAA, 0xBB, 0xCC];
        let summary = parse_mac(&mac_payload(&[&generic]), &mut state).expect("MAC");
        assert!(
            summary.text.contains("Tait op=0x80 payload=AABBCC"),
            "{}",
            summary.text
        );
    }

    #[test]
    fn cached_talker_alias_attaches_to_later_voice_window() {
        let seed = test_seed();
        // Decode the alias header/block once into state.
        let plain = [0x00, b'Z', 0x00, b'Z'];
        let encoded = encode_alias_bytes(&plain);
        let mut record = Vec::new();
        push_bits(&mut record, 0x12345, 20);
        push_bits(&mut record, 0x678, 12);
        push_bits(&mut record, 0x004567, 24); // rid 17767
        for &byte in &encoded {
            push_bits(&mut record, u32::from(byte), 8);
        }
        let crc = crc16_lb(&record);
        let mut record = {
            let mut all = record.clone();
            push_bits(&mut all, u32::from(crc), 16);
            all
        };
        assert_eq!(record.len() % 8, 0);
        let mut lc = vec![false; 136];
        let set_bits = |lc: &mut Vec<bool>, start: usize, value: u32, count: usize| {
            for i in 0..count {
                lc[start + i] = (value >> (count - 1 - i)) & 1 != 0;
            }
        };
        set_bits(&mut lc, 0, 0x91, 8);
        set_bits(&mut lc, 8, 0x90, 8);
        set_bits(&mut lc, 16, 17, 8);
        set_bits(&mut lc, 40, 1, 8);
        set_bits(&mut lc, 64, 1, 4);
        lc[72..136].copy_from_slice(&record[0..64]);
        let header = pack_alias_bits(&lc);
        let mut block_lc = vec![false; 136];
        set_bits(&mut block_lc, 0, 0x95, 8);
        set_bits(&mut block_lc, 8, 0x90, 8);
        set_bits(&mut block_lc, 16, 17, 8);
        set_bits(&mut block_lc, 24, 1, 8);
        set_bits(&mut block_lc, 32, 1, 4);
        block_lc[36..36 + record.len() - 64].copy_from_slice(&record[64..]);
        let block = pack_alias_bits(&block_lc);
        let mut state = P25p2State::default();
        parse_mac_ctx(&mac_payload(&[&header]), &mut state, false, 0).expect("header");
        let summary = parse_mac_ctx(&mac_payload(&[&block]), &mut state, false, 0).expect("block");
        assert_eq!(summary.source_alias.as_deref(), Some("ZZ"));
        record.clear();

        // A later voice window names source 17767 via a FACCH Group Voice
        // Channel User message; the voice frame inherits the cached alias.
        let isch = [None, Some(16), Some(48), None];
        let mut user = vec![0u8; 18];
        user[0] = 0x80;
        user[1] = 0x01; // Group Voice Channel User
        user[2] = 0x03;
        user[3] = 0x00;
        user[4] = 0x2A; // talkgroup 42
        user[5] = 0x00;
        user[6] = 0x45; // source 0x004567
        user[7] = 0x67;
        let (payload, parity) = encode_facch(&crate::dv::demod::bytes_to_bits_msb(&user));
        let duids = [12u8, 6, 9, 12];
        let mut clear = window_bits(duids, isch);
        for (counter, &(start, end)) in VOICE_2V.iter().enumerate() {
            for (offset, at) in (start..end).enumerate() {
                clear[SLOT_BITS + at] = (counter * 144 + offset) % 5 == 0;
            }
        }
        let (payload_ranges, parity_ranges) = AcchKind::Facch.ranges();
        let acch_base = 2 * SLOT_BITS;
        let mut source = payload.iter();
        for &(start, end) in payload_ranges {
            for bit in start..end {
                clear[acch_base + bit] = *source.next().expect("payload bits");
            }
        }
        let mut source = parity.iter();
        for &(start, end) in parity_ranges {
            for bit in start..end {
                clear[acch_base + bit] = *source.next().expect("parity bits");
            }
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = base + bit;
                on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[base + duid_at] = clear[base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        let frames = decode_with_state(&symbols_of(&dibits), 6000.0, Some(seed), &mut state);
        let voice = frames
            .iter()
            .find(|frame| frame.frame_type.starts_with("2V voice"))
            .expect("voice frame");
        assert_eq!(voice.metadata.source_id, Some(0x004567));
        assert_eq!(voice.metadata.source_alias.as_deref(), Some("ZZ"));
    }

    #[test]
    fn window_alias_cache_keeps_record_rid_with_other_source_in_window() {
        let seed = test_seed();
        let plain = [0x00, b'Z', 0x00, b'Z'];
        let encoded = encode_alias_bytes(&plain);
        let mut record = Vec::new();
        push_bits(&mut record, 0x12345, 20);
        push_bits(&mut record, 0x678, 12);
        push_bits(&mut record, 0x004567, 24); // rid 17767
        for &byte in &encoded {
            push_bits(&mut record, u32::from(byte), 8);
        }
        let crc = crc16_lb(&record);
        let mut all = record.clone();
        push_bits(&mut all, u32::from(crc), 16);
        assert_eq!(all.len() % 8, 0);
        let mut lc = vec![false; 136];
        let set_bits = |lc: &mut Vec<bool>, start: usize, value: u32, count: usize| {
            for i in 0..count {
                lc[start + i] = (value >> (count - 1 - i)) & 1 != 0;
            }
        };
        set_bits(&mut lc, 0, 0x91, 8);
        set_bits(&mut lc, 8, 0x90, 8);
        set_bits(&mut lc, 16, 17, 8);
        set_bits(&mut lc, 40, 1, 8);
        set_bits(&mut lc, 64, 1, 4);
        lc[72..136].copy_from_slice(&all[0..64]);
        let header = pack_alias_bits(&lc);
        let mut block_lc = vec![false; 136];
        set_bits(&mut block_lc, 0, 0x95, 8);
        set_bits(&mut block_lc, 8, 0x90, 8);
        set_bits(&mut block_lc, 16, 17, 8);
        set_bits(&mut block_lc, 24, 1, 8);
        set_bits(&mut block_lc, 32, 1, 4);
        block_lc[36..36 + all.len() - 64].copy_from_slice(&all[64..]);
        let block = pack_alias_bits(&block_lc);
        let mut state = P25p2State::default();
        parse_mac_ctx(&mac_payload(&[&header]), &mut state, false, 0).expect("header");

        let isch = [None, Some(16), Some(48), None];
        let duids = [9u8, 6, 9, 12];
        let mut clear = window_bits(duids, isch);
        // Slot 0: the Motorola alias block, whose record RID is 17767.
        let block_mac = mac_payload(&[&block]);
        assert_eq!(block_mac.len(), 18);
        let (payload, parity) = encode_facch(&crate::dv::demod::bytes_to_bits_msb(&block_mac));
        let (payload_ranges, parity_ranges) = AcchKind::Facch.ranges();
        let mut source = payload.iter();
        for &(start, end) in payload_ranges {
            for bit in start..end {
                clear[bit] = *source.next().expect("payload bits");
            }
        }
        let mut source = parity.iter();
        for &(start, end) in parity_ranges {
            for bit in start..end {
                clear[bit] = *source.next().expect("parity bits");
            }
        }
        // Slot 2: a group voice user naming a different source (9999).
        let mut user = vec![0u8; 18];
        user[0] = 0x80;
        user[1] = 0x01;
        user[2] = 0x03;
        user[3] = 0x00;
        user[4] = 0x2A;
        user[5] = 0x00;
        user[6] = 0x27;
        user[7] = 0x0F;
        let (payload, parity) = encode_facch(&crate::dv::demod::bytes_to_bits_msb(&user));
        let acch_base = 2 * SLOT_BITS;
        let mut source = payload.iter();
        for &(start, end) in payload_ranges {
            for bit in start..end {
                clear[acch_base + bit] = *source.next().expect("payload bits");
            }
        }
        let mut source = parity.iter();
        for &(start, end) in parity_ranges {
            for bit in start..end {
                clear[acch_base + bit] = *source.next().expect("parity bits");
            }
        }
        let offset = superframe_offset(&slots_for(isch)).expect("sf");
        let sequence = scramble_bits(seed, 4320);
        let mut on_air = clear.clone();
        for slot in 0..SLOTS {
            let base = slot * SLOT_BITS;
            let position = (offset as usize + slot) % 12;
            for bit in 0..ISCH_AT {
                let at = base + bit;
                on_air[at] ^= sequence[(20 + 360 * position + bit) % 4320];
            }
            for &duid_at in &DUID_OFFSETS {
                on_air[base + duid_at] = clear[base + duid_at];
            }
        }
        let mut dibits = S_ISCH_DIBITS.to_vec();
        dibits.extend(
            on_air
                .chunks(2)
                .map(|pair| (u8::from(pair[0]) << 1) | u8::from(pair[1])),
        );
        let frames = decode_with_state(&symbols_of(&dibits), 6000.0, Some(seed), &mut state);
        assert!(
            frames
                .iter()
                .any(|frame| frame.metadata.source_id == Some(9999))
        );
        assert!(
            frames
                .iter()
                .all(|frame| frame.metadata.source_alias.is_none()),
            "alias for RID 17767 attached to the source-9999 frame"
        );
        assert_eq!(
            state.last_alias,
            Some((0x004567, "ZZ".to_string())),
            "alias cache was re-keyed to the other message's source"
        );
    }

    #[test]
    fn decode_window_survives_random_and_truncated_bits() {
        let mut rng = 0x9E37_79B9u32;
        for len in (0..=READ_BITS + 64).step_by(37) {
            for _ in 0..20 {
                let mut bits = vec![false; len];
                for bit in &mut bits {
                    rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    *bit = (rng >> 16) & 1 != 0;
                }
                let sequence: Option<Vec<bool>> =
                    Some((0..4320).map(|i| (i * 7 + 3) % 5 == 0).collect());
                let mut state = P25p2State::default();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    decode_window(&bits, 0, sequence.as_deref(), &mut state);
                }));
                assert!(outcome.is_ok(), "decode_window panicked on len={len}");
            }
        }
        // Random window bits with valid DUID/ISCH codewords in a slot.
        for _ in 0..100 {
            let isch = [
                None,
                Some((rng as usize) % 128),
                Some((rng as usize) % 128),
                None,
            ];
            let mut bits = window_bits([0, 3, 9, 12], isch);
            for bit in &mut bits {
                rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *bit ^= (rng >> 24) & 1 != 0;
            }
            let sequence: Option<Vec<bool>> =
                Some((0..4320).map(|i| (i * 3 + 1) % 7 == 0).collect());
            let mut state = P25p2State::default();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                decode_window(&bits, 0, sequence.as_deref(), &mut state);
            }));
            assert!(outcome.is_ok(), "decode_window panicked on codeword window");
        }
    }
}
