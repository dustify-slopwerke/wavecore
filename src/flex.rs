//! FLEX pager decoder (1600 and 3200 bps, 2- and 4-level FSK).
//!
//! FLEX is a synchronous paging protocol.  Every frame starts with a 64-bit
//! sync word (`0xA6C6AAAA` marker plus a mode code and its complement), a
//! 16-bit dotting sequence, a 32-bit Frame Information Word, and 25 ms of
//! sync-2 idle.  The data section that follows is 1760 ms long and contains
//! 88 BCH-protected codewords in each active phase.
//!
//! At 1600 bps a frame uses one phase (2-level) or two phases (4-level).  At
//! 3200 bps the phases are interleaved on alternate symbols, so four phases
//! carry two independent 1600-bps streams.  Codewords are block-interleaved:
//! within each block of eight codewords, bit 0 of all eight is sent first,
//! then bit 1, and so on.
//!
//! The decoder returns alphanumeric and numeric pages.  Short-instruction
//! group calls are tracked per temporary-address slot, delivery pages inherit
//! the enrolled member list, and their alpha fragments are reassembled.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::Serialize;

use crate::bits::popcount_u32;
use crate::dv::demod::{self, SymbolSlicer};
use crate::dv::fec::{flex_bch_correct, flex_bch_encode};

/// Marker in the middle of the 64-bit FLEX sync word.
pub const FLEX_SYNC_MARKER: u32 = 0xA6C6_AAAA;

/// Temporary group addresses (raw 0x1F7800..0x1F780F).
const GROUP_ADDR_MIN: u32 = 2_029_568;
const GROUP_ADDR_MAX: u32 = 2_029_583;
/// Maximum valid FLEX capcode (ARIB STD-43A).
const MAX_CAPCODE: u64 = 4_297_068_542;
const GROUP_SLOTS: usize = 16;

/// Supported FLEX physical modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum FlexMode {
    /// 1600 bps, 2-level FSK (one phase).
    B1600L2,
    /// 1600 bps, 4-level FSK (two phases).
    B1600L4,
    /// 3200 bps, 2-level FSK (two interleaved phases).
    B3200L2,
    /// 3200 bps, 4-level FSK (four interleaved phases).
    B3200L4,
}

impl FlexMode {
    pub fn baud(self) -> f64 {
        match self {
            FlexMode::B1600L2 | FlexMode::B1600L4 => 1600.0,
            FlexMode::B3200L2 | FlexMode::B3200L4 => 3200.0,
        }
    }

    pub fn levels(self) -> usize {
        match self {
            FlexMode::B1600L2 | FlexMode::B3200L2 => 2,
            FlexMode::B1600L4 | FlexMode::B3200L4 => 4,
        }
    }

    fn from_sync_code(code: u16) -> Option<Self> {
        match code {
            0x870C => Some(FlexMode::B1600L2),
            0xB068 => Some(FlexMode::B1600L4),
            0x7B18 => Some(FlexMode::B3200L2),
            0xDEA0 | 0x4C7C => Some(FlexMode::B3200L4),
            _ => None,
        }
    }
}

/// A decoded FLEX page.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FlexMessage {
    pub time_s: f64,
    pub baud: u32,
    pub levels: u8,
    pub cycle: u8,
    pub frame: u8,
    /// Phase letter: 'A', 'B', 'C' or 'D'.
    pub phase: char,
    pub capcode: u64,
    pub kind: FlexPageKind,
    /// Page text: alphanumeric characters or numeric digits.
    pub text: String,
    /// Fragmentation flag ('K' complete, 'C' first, 'F' continuation).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fragment: Option<char>,
    /// Temporary-address slot for a group call (0-15).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_slot: Option<u8>,
    /// Short Instruction group setup: delivery frame number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_frame: Option<u8>,
    /// Group delivery: member capcodes enrolled for the temporary address.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_members: Option<Vec<u64>>,
    pub corrected_errors: usize,
    /// False when any codeword used by this page failed BCH (only emitted
    /// with `include_invalid`).
    pub valid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum FlexPageKind {
    Alphanumeric,
    Numeric,
    Tone,
    ShortInstruction,
    ShortMessage,
    Secure,
    Binary,
    Unknown(u8),
}

/// FLEX decoder options.
#[derive(Clone, Debug)]
pub struct FlexConfig {
    /// Symbol-timing phases per mode.  Six is a reasonable offline default.
    pub phases: usize,
    /// Include pages that BCH failed to validate.
    pub include_invalid: bool,
}

impl Default for FlexConfig {
    fn default() -> Self {
        Self {
            phases: 6,
            include_invalid: false,
        }
    }
}

/// Decode FLEX pages from discriminator audio.
pub fn decode_flex(samples: &[f32], sample_rate: f64, cfg: &FlexConfig) -> Vec<FlexMessage> {
    let mut state = FlexState::default();
    decode_flex_with_state(samples, sample_rate, cfg, &mut state)
}

/// Decode with caller-owned state so group enrolment and fragment assembly
/// survive across streaming windows.
pub fn decode_flex_with_state(
    samples: &[f32],
    sample_rate: f64,
    cfg: &FlexConfig,
    state: &mut FlexState,
) -> Vec<FlexMessage> {
    if samples.is_empty() || sample_rate < 3200.0 {
        return Vec::new();
    }
    let slice = samples;
    let mut out = Vec::new();

    let sps1600 = sample_rate / 1600.0;

    for phase in demod::phases(cfg.phases.max(1)) {
        let slicer = SymbolSlicer::new(sample_rate, 1600.0, phase);
        let symbols = slicer.symbols(slice);
        if symbols.len() < 160 {
            continue;
        }

        for inverted in [false, true] {
            let bits = two_level_bits(&symbols, inverted);
            let mut pos = 0usize;
            while pos + 64 <= bits.len() {
                let Some((code, _)) = sync_window(&bits, pos) else {
                    pos += 1;
                    continue;
                };
                let Some(mode) = FlexMode::from_sync_code(code) else {
                    pos += 1;
                    continue;
                };

                // FIW: 16 dotting bits, then 32 bits transmitted LSB-first.
                let fiw_start = pos + 64 + 16;
                if fiw_start + 32 > bits.len() {
                    break;
                }
                let mut fiw = 0u32;
                for i in 0..32 {
                    fiw |= u32::from(bits[fiw_start + i]) << i;
                }
                let Some((cycle, frame)) = decode_fiw(&mut fiw, cfg.include_invalid) else {
                    pos += 1;
                    continue;
                };

                // The data section starts after sync-1 (64), dotting+FIW (48)
                // and 25 ms of sync-2.  Anchor it to the absolute sample
                // position of the sync symbol (including the slicer phase):
                // the outer slicer can place the same sync at bit indices that
                // differ by one, and anchoring to `pos` alone would then shift
                // the data window by a whole symbol.  A one-symbol shift still
                // leaves most interleaved codewords BCH-valid because the
                // block interleaver rotates them between lanes, so the decoder
                // would emit a second, bogus parse of the same frame.
                let data_center = (pos as f64 + 152.5 + phase) * sps1600;
                let sym_period = sample_rate / mode.baud();
                let data_base = (data_center - 0.5 * sym_period).floor();
                if data_base < 0.0 {
                    pos += 1;
                    continue;
                }
                let base = data_base as usize;
                if base >= slice.len() {
                    break;
                }
                let data_offset = (data_center - data_base) / sym_period;

                // Continue the sync slicer's timing grid into the data
                // section.  Sampling symbol k at the same within-symbol
                // offset as the sync symbols keeps symbol index 0 on the
                // first data symbol for every outer phase.  Sweeping an
                // extra sub-phase can cross into the neighbouring symbol,
                // which rotates the interleaved codeword lanes and lets a
                // shifted bit stream masquerade as a second valid frame.
                let q = data_offset - 0.5;
                let dslicer = SymbolSlicer::new(sample_rate, mode.baud(), q);
                let dsyms = dslicer.symbols(&slice[base..]);
                let streams = phase_streams(&dsyms, mode, cfg.include_invalid);
                for (phase_letter, stream) in streams.iter() {
                    let mut pages = decode_phase_stream_policy(
                        stream,
                        mode,
                        *phase_letter,
                        pos as f64 / 1600.0,
                        cycle,
                        frame,
                        cfg.include_invalid,
                    );
                    out.append(&mut pages);
                }

                pos += 64;
            }
        }
    }

    deduplicate(&mut out);
    out = apply_group_calls_with_state(out, state);
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

fn two_level_bits(symbols: &[f32], inverted: bool) -> Vec<u8> {
    let fit = demod::fit_levels(symbols, 2);
    let threshold = if fit.centres.len() >= 2 {
        (fit.centres[0] + fit.centres[1]) * 0.5
    } else {
        0.0
    };
    symbols
        .iter()
        .map(|&s| {
            let high = s > threshold;
            u8::from(if inverted { !high } else { high })
        })
        .collect()
}

fn word_at(bits: &[u8], start: usize) -> u64 {
    let mut w = 0u64;
    for i in 0..64 {
        w = (w << 1) | u64::from(bits.get(start + i).copied().unwrap_or(0));
    }
    w
}

/// Check a 64-bit window for the FLEX sync marker.  Returns the mode code and
/// the number of bit errors in the marker/complement fields.
fn sync_window(bits: &[u8], start: usize) -> Option<(u16, u32)> {
    if start + 64 > bits.len() {
        return None;
    }
    let word = word_at(bits, start);
    // Try both polarities so an inverted discriminator does not hide a frame.
    for candidate in [word, !word] {
        let marker = ((candidate >> 16) & 0xFFFF_FFFF) as u32;
        let code = (candidate >> 48) as u16;
        let low = !(candidate & 0xFFFF) & 0xFFFF;
        let errs =
            popcount_u32(marker ^ FLEX_SYNC_MARKER) + popcount_u32((low as u32) ^ u32::from(code));
        if errs < 4 && FlexMode::from_sync_code(code).is_some() {
            return Some((code, errs));
        }
    }
    None
}

fn decode_fiw(fiw: &mut u32, allow_invalid: bool) -> Option<(u8, u8)> {
    let mut corrected = *fiw & 0x7FFF_FFFF;
    let ok = flex_bch_correct(&mut corrected).is_some();
    if !ok && !allow_invalid {
        return None;
    }
    *fiw = corrected;
    let cycle = ((corrected >> 4) & 0xF) as u8;
    let frame = ((corrected >> 8) & 0x7F) as u8;

    let checksum = (corrected & 0xF)
        + ((corrected >> 4) & 0xF)
        + ((corrected >> 8) & 0xF)
        + ((corrected >> 12) & 0xF)
        + ((corrected >> 16) & 0xF)
        + ((corrected >> 20) & 1);
    if !allow_invalid && checksum & 0xF != 0xF {
        return None;
    }
    Some((cycle, frame))
}

/// Split the data symbols into the per-phase bit streams.
fn phase_streams(symbols: &[f32], mode: FlexMode, _allow_invalid: bool) -> Vec<(char, Vec<u8>)> {
    let need = 2816usize;
    // Only the symbols feeding the 88-word data section participate in the
    // level fit.  Fitting over the rest of a long recording (noise or later
    // frames) drags the thresholds away from the data-section levels, which
    // turns marginal symbols into bit errors and miscorrected codewords.
    let wanted = if mode.baud() > 1600.0 { need * 2 } else { need };
    let symbols = &symbols[..symbols.len().min(wanted)];
    let fit = demod::fit_levels(symbols, mode.levels());
    let levels = mode.levels();
    let labels: &[char] = match mode {
        FlexMode::B1600L2 => &['A'],
        FlexMode::B1600L4 => &['A', 'B'],
        FlexMode::B3200L2 => &['A', 'C'],
        FlexMode::B3200L4 => &['A', 'B', 'C', 'D'],
    };
    let mut streams: Vec<(char, Vec<u8>)> = labels
        .iter()
        .map(|&label| (label, Vec::with_capacity(need)))
        .collect();

    for (k, &rank) in fit.ranks.iter().enumerate() {
        // Symbol ranks are low-to-high: 0 = -3, 1 = -1, 2 = +1, 3 = +3.
        // For a 2-level fit the ranks are 0/1, so the high level is rank 1.
        let bit_a = if levels == 2 {
            u8::from(rank > 0)
        } else {
            u8::from(rank > 1)
        };
        let bit_b = u8::from(rank == 1 || rank == 2);

        match mode {
            FlexMode::B1600L2 => {
                if streams[0].1.len() < need {
                    streams[0].1.push(bit_a);
                }
            }
            FlexMode::B1600L4 => {
                if streams[0].1.len() < need {
                    streams[0].1.push(bit_a);
                    streams[1].1.push(bit_b);
                }
            }
            FlexMode::B3200L2 => {
                // Even symbols feed phase A, odd symbols phase C.
                let target = if k % 2 == 0 { 0 } else { 1 };
                if streams[target].1.len() < need {
                    streams[target].1.push(bit_a);
                }
            }
            FlexMode::B3200L4 => {
                let (ta, tb) = if k % 2 == 0 { (0, 1) } else { (2, 3) };
                if streams[ta].1.len() < need {
                    streams[ta].1.push(bit_a);
                    streams[tb].1.push(bit_b);
                }
            }
        }
    }

    let _ = levels;
    streams.retain(|(_, s)| s.len() >= need);
    streams
}

/// Undo the block interleaving: 11 blocks of eight 32-bit codewords.
fn deinterleave(bits: &[u8]) -> Vec<u32> {
    let mut words = vec![0u32; 88];
    for (counter, &bit) in bits.iter().take(2816).enumerate() {
        let idx = ((counter >> 5) & 0xFFF8) | (counter & 7);
        if idx < words.len() {
            words[idx] = (words[idx] >> 1) | (u32::from(bit) << 31);
        }
    }
    words
}

fn decode_phase_stream_policy(
    bits: &[u8],
    mode: FlexMode,
    phase: char,
    time_s: f64,
    cycle: u8,
    frame: u8,
    allow_invalid: bool,
) -> Vec<FlexMessage> {
    let mut words = deinterleave(bits);
    let mut word_flips = [0usize; 88];
    let mut word_bad = [false; 88];
    for (index, word) in words.iter_mut().enumerate() {
        match flex_bch_correct(word) {
            Some(flips) => word_flips[index] = flips as usize,
            None => {
                // Keep parsing the rest of the frame: a single bad
                // codeword (often filler or another page) must not discard
                // unrelated pages.
                word_bad[index] = true;
                *word = 0;
                continue;
            }
        }
        *word &= 0x001F_FFFF;
    }

    // The block information word defines the address/vector layout; without
    // it no page in the frame can be located reliably.
    if word_bad[0] {
        return Vec::new();
    }
    let biw = words[0];
    if biw == 0 || biw == 0x001F_FFFF {
        return Vec::new();
    }
    let voffset = ((biw >> 10) & 0x3F) as usize;
    let aoffset = (((biw >> 8) & 0x03) as usize) + 1;
    if voffset < aoffset || voffset + (voffset - aoffset) > words.len() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut i = aoffset;
    let mut vector = voffset;
    while i < voffset {
        let addr_word = words[i];
        if addr_word == 0 || addr_word == 0x001F_FFFF {
            i += 1;
            vector += 1;
            continue;
        }
        let Some((capcode, long)) = classify_address(&words, i, voffset) else {
            i += 1;
            vector += 1;
            continue;
        };
        if vector >= words.len() || (long && (i + 1 >= voffset || vector + 1 >= words.len())) {
            i += 1;
            vector += 1;
            continue;
        }
        let viw = words[vector];
        let page_type = ((viw >> 4) & 0x07) as u8;
        let mw1 = ((viw >> 7) & 0x7F) as usize;
        let len = ((viw >> 14) & 0x7F) as usize;
        // For a long address the second vector word is the message header and
        // the first body word sits in the vector field; for a short address
        // the header is the first message word.
        let (header, content_start, content_len) = if long {
            (vector + 1, mw1, len.saturating_sub(1))
        } else {
            (mw1, mw1.saturating_add(1), len.saturating_sub(1))
        };

        // Page types (ARIB STD-43A): 0 secure, 1 short instruction,
        // 2 short message, 3/4/7 numeric, 5 alphanumeric, 6 binary.
        let mut kind = match page_type {
            0 => FlexPageKind::Secure,
            1 => FlexPageKind::ShortInstruction,
            2 => FlexPageKind::ShortMessage,
            3 | 4 | 7 => FlexPageKind::Numeric,
            5 => FlexPageKind::Alphanumeric,
            6 => FlexPageKind::Binary,
            other => FlexPageKind::Unknown(other),
        };

        let (text, fragment) = match kind {
            FlexPageKind::ShortMessage => (parse_short_message(viw), None),
            FlexPageKind::Alphanumeric => {
                parse_alphanumeric(&words, header, content_start, content_len)
            }
            FlexPageKind::Numeric => (parse_numeric(&words, vector, page_type == 7), None),
            FlexPageKind::Binary => parse_binary(&words, header, content_start, content_len),
            _ => (String::new(), None),
        };
        // A short-message vector whose three BCD digits are all space is a
        // tone-only alert: it pages the receiver without carrying data.
        if kind == FlexPageKind::ShortMessage && text.is_empty() && (viw >> 7) & 0x03 == 0 {
            kind = FlexPageKind::Tone;
        }

        // A Short Instruction vector with instruction type 0 enrols this
        // page's capcode into a temporary-address group slot.
        let instruction = (page_type == 1).then_some((
            (viw >> 7) & 0x07,
            ((viw >> 10) & 0x7F) as u8,
            ((viw >> 17) & 0x0F) as u8,
        ));
        let (group_slot, group_frame) = match instruction {
            Some((0, deliver_frame, slot)) => (Some(slot), Some(deliver_frame)),
            _ => (
                (u64::from(GROUP_ADDR_MIN)..=u64::from(GROUP_ADDR_MAX))
                    .contains(&capcode)
                    .then(|| (capcode - u64::from(GROUP_ADDR_MIN)) as u8),
                None,
            ),
        };
        let text = if group_frame.is_some() {
            match (group_slot, group_frame) {
                (Some(slot), Some(deliver_frame)) => {
                    format!("group slot {slot} deliver frame {deliver_frame}")
                }
                _ => text,
            }
        } else {
            text
        };

        // Attribute corrections only to the codewords this page occupies, not
        // to idle/fill or other pages' words in the same frame.  Otherwise a
        // single corrected fill word marks every page in the frame as FIX n.
        let mut used: Vec<usize> = Vec::with_capacity(12);
        let address_words = if long { 2 } else { 1 };
        for index in i..(i + address_words).min(words.len()) {
            used.push(index);
        }
        if vector < words.len() {
            used.push(vector);
        }
        match kind {
            FlexPageKind::Alphanumeric | FlexPageKind::Binary => {
                if header < words.len() {
                    used.push(header);
                }
                let end = content_start.saturating_add(content_len).min(words.len());
                for index in content_start..end {
                    used.push(index);
                }
            }
            FlexPageKind::Numeric => {
                let w1 = ((viw >> 7) & 0x7F) as usize;
                let span = ((viw >> 14) & 0x07) as usize;
                if w1 < words.len() {
                    let w2 = w1.saturating_add(span).min(words.len() - 1);
                    for index in w1..=w2 {
                        used.push(index);
                    }
                }
            }
            _ => {}
        }
        used.sort_unstable();
        used.dedup();
        let valid = used.iter().all(|&index| !word_bad[index]);
        if !valid && !allow_invalid {
            i += if long { 2 } else { 1 };
            vector += if long { 2 } else { 1 };
            continue;
        }
        let corrected_errors: usize = used.iter().map(|&index| word_flips[index]).sum();

        out.push(FlexMessage {
            time_s,
            baud: mode.baud() as u32,
            levels: mode.levels() as u8,
            cycle,
            frame,
            phase,
            capcode,
            kind,
            text,
            fragment,
            group_slot,
            group_frame,
            group_members: None,
            corrected_errors,
            valid,
        });
        i += if long { 2 } else { 1 };
        vector += if long { 2 } else { 1 };
    }
    out
}

#[cfg(test)]
fn decode_phase_stream(
    bits: &[u8],
    mode: FlexMode,
    phase: char,
    time_s: f64,
    cycle: u8,
    frame: u8,
) -> Vec<FlexMessage> {
    decode_phase_stream_policy(bits, mode, phase, time_s, cycle, frame, false)
}

/// Classify an address word.  Returns the capcode and whether two address
/// words were consumed (a FLEX long address).
fn classify_address(words: &[u32], index: usize, voffset: usize) -> Option<(u64, bool)> {
    let first = words.get(index).copied()?;
    if index + 1 < voffset {
        let second = words[index + 1];
        let (w1, w2) = (u64::from(first), u64::from(second));
        let long = if (1..=32768).contains(&w1) && (2064383..=2097150).contains(&w2) {
            Some(w1 + (2097151 - w2) * 32768 + 2068480)
        } else if (1..=32768).contains(&w1) && (1966081..=2031616).contains(&w2) {
            Some(w1 + (w2 - 1933312) * 32768 + 2068480)
        } else if (2064383..=2097150).contains(&w1) && (1966081..=2031616).contains(&w2) {
            Some(w1 - 2064383 + (w2 - 1867776) * 32768 + 2068481)
        } else {
            None
        };
        if let Some(capcode) = long {
            return (capcode <= MAX_CAPCODE).then_some((capcode, true));
        }
    }
    // Long-address first-word ranges and idle words cannot be short
    // addresses.
    if first == 0
        || first == 0x1F_FFFF
        || (1..=0x8000).contains(&first)
        || (0x1F_7FFF..=0x1F_FFFE).contains(&first)
    {
        return None;
    }
    let capcode = u64::from(first.checked_sub(0x8000)?);
    (capcode <= MAX_CAPCODE).then_some((capcode, false))
}

/// Parse a short-message vector (page type 2).  The subtype selects numeric
/// digits, a source code, or a numbered/retrieval alert.
fn parse_short_message(viw: u32) -> String {
    const BCD: [char; 16] = [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', 'U', ' ', '-', ']', '[',
    ];
    match (viw >> 7) & 0x03 {
        0 => {
            let mut text = String::new();
            let mut tone_only = true;
            for shift in [9, 13, 17] {
                let digit = ((viw >> shift) & 0x0F) as usize;
                if digit != 0x0C {
                    tone_only = false;
                }
                text.push(BCD[digit]);
            }
            if tone_only {
                String::new()
            } else {
                text.trim().to_string()
            }
        }
        1 => format!("SRC={}", (viw >> 9) & 0x07),
        2 => format!(
            "S={} N={} R={}",
            (viw >> 9) & 0x07,
            (viw >> 12) & 0x3F,
            (viw >> 18) & 0x01
        ),
        _ => format!("RSVD t=3 data=0x{:03X}", (viw >> 9) & 0xFFF),
    }
}

/// Parse a binary/HEX page.  The header word carries K[11:0], C (bit 12),
/// F (bits 13-14) and N (bits 15-20).  Only a complete page (F = 3, `K`) has
/// the second header word hdr2; partial pages (C/F fragments, F != 3) carry
/// data from the very next word (PDW Flex.cpp binary handler).  Data bits are
/// packed LSB-first across 21-bit words and grouped into nibbles.
fn parse_binary(
    words: &[u32],
    header: usize,
    content_start: usize,
    content_len: usize,
) -> (String, Option<char>) {
    let Some(&hdr) = words.get(header) else {
        return (String::new(), None);
    };
    let cont = (hdr >> 12) & 1 != 0;
    let frag = ((hdr >> 13) & 0x3) as u8;
    let fragment = match (cont, frag) {
        (false, 3) => Some('K'),
        (false, _) => Some('C'),
        (true, _) => Some('F'),
    };

    let mut start = content_start;
    let mut count = content_len;
    if frag == 3 {
        // Complete (K) binary pages carry hdr2 before the data words.
        start += 1;
        count = count.saturating_sub(1);
    }
    let end = (start + count).min(words.len());
    if start >= end {
        return (String::new(), fragment);
    }

    let mut nibbles = Vec::new();
    let mut accumulator = 0u8;
    let mut bit_index = 0usize;
    for &word in &words[start..end] {
        let word = word & 0x1F_FFFF;
        for bit in 0..21 {
            accumulator |= (((word >> bit) & 1) as u8) << (bit_index % 4);
            if bit_index % 4 == 3 {
                nibbles.push(accumulator & 0x0F);
                accumulator = 0;
            }
            bit_index += 1;
        }
    }

    // Termination fill is stripped only from a completed/last fragment.
    if fragment == Some('K') {
        let last_word = end - 1;
        let mut keep = nibbles.len();
        let value = words[last_word] & 0x1F_FFFF;
        if value == 0 || value == 0x1F_FFFF {
            let bits_before = (last_word - start) * 21;
            keep = keep.min(bits_before / 4);
        } else if keep == nibbles.len() {
            let top = (value >> 20) & 1;
            let mut fill_start = 21usize;
            for bit in (0..21).rev() {
                if ((value >> bit) & 1) != top {
                    break;
                }
                fill_start = bit;
            }
            if fill_start > 0 && fill_start < 21 {
                let real_bits = (last_word - start) * 21 + fill_start;
                keep = keep.min((real_bits + 3) / 4);
            }
        }
        nibbles.truncate(keep);
    }

    let text = nibbles
        .iter()
        .map(|nibble| {
            char::from_digit(u32::from(*nibble), 16)
                .unwrap()
                .to_ascii_uppercase()
        })
        .collect();
    (text, fragment)
}

fn parse_alphanumeric(
    words: &[u32],
    header: usize,
    content_start: usize,
    content_len: usize,
) -> (String, Option<char>) {
    let Some(&first) = words.get(header) else {
        return (String::new(), None);
    };
    let frag = ((first >> 11) & 0x03) as u8;
    let cont = ((first >> 10) & 0x01) != 0;
    let fragment = match (cont, frag) {
        (false, 3) => Some('K'),
        (false, _) => Some('C'),
        (true, _) => Some('F'),
    };

    let mut text = String::new();
    let end = content_start.saturating_add(content_len).min(words.len());
    if content_start < end {
        for i in content_start..end {
            let dw = words[i];
            // On a complete (K, frag=3) alphanumeric page the first seven
            // bits of the first content word carry a 7-bit signature over
            // the message characters rather than a character.
            if !(i == content_start && frag == 3) {
                push_alpha(&mut text, dw & 0x7F);
            }
            push_alpha(&mut text, (dw >> 7) & 0x7F);
            push_alpha(&mut text, (dw >> 14) & 0x7F);
        }
    }
    (text.trim_end().to_string(), fragment)
}

fn push_alpha(text: &mut String, ch: u32) {
    if ch == 0x03 || ch == 0 {
        return;
    }
    if let Some(c) = char::from_u32(ch) {
        if !c.is_control() {
            text.push(c);
        }
    }
}

/// FLEX numeric alphabet (ARIB STD-43A 3.10.1.1): 0-9 digits, A '.',
/// B 'U', C space, D '-', E ']', F '['.
const NUMERIC_ALPHABET: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', 'U', ' ', '-', ']', '[',
];

fn parse_numeric(words: &[u32], vector_index: usize, numbered: bool) -> String {
    if vector_index >= words.len() {
        return String::new();
    }
    let viw = words[vector_index];
    let w1 = ((viw >> 7) & 0x7F) as usize;
    let span = ((viw >> 14) & 0x07) as usize;
    let w2 = w1.saturating_add(span).min(words.len().saturating_sub(1));
    if w1 >= words.len() {
        return String::new();
    }

    let mut dw = words[w1];
    let mut count = if numbered { 14 } else { 6 };
    let mut digit = 0u8;
    let mut text = String::new();

    for i in w1..=w2 {
        for _ in 0..21 {
            digit = (digit >> 1) & 0x0F;
            if dw & 1 != 0 {
                digit |= 0x08;
            }
            dw >>= 1;
            count -= 1;
            if count == 0 {
                text.push(NUMERIC_ALPHABET[digit as usize]);
                count = 4;
            }
        }
        if i < w2 {
            dw = words[i + 1];
        }
    }
    text.trim().to_string()
}

#[derive(Clone, Debug)]
struct GroupState {
    members: Vec<u64>,
    cycle: u8,
}

/// State retained between streaming decode windows.
///
/// Group setup enrols members into temporary-address slots, and grouped
/// deliveries are assembled from fragments; both must survive a window
/// boundary because setup and delivery can arrive seconds apart.
#[derive(Clone, Debug, Default)]
pub struct FlexState {
    groups: [Option<GroupState>; GROUP_SLOTS],
    pending: [Option<(String, FlexMessage)>; GROUP_SLOTS],
    /// Non-group multi-fragment pages keyed by `(capcode, cycle)`.
    fragments: HashMap<(u64, u8), (String, FlexMessage)>,
    /// Fragments already consumed, keyed by transmission identity.  Sliding
    /// batch windows decode the same physical fragment twice; without this a
    /// re-seen continuation/final fragment is treated as an orphan and emitted
    /// again (or appended twice to an in-progress page).
    seen_fragments: HashSet<FragmentKey>,
    seen_order: VecDeque<FragmentKey>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FragmentKey {
    capcode: u64,
    group_slot: Option<u8>,
    cycle: u8,
    frame: u8,
    phase: char,
    fragment: char,
    text: String,
}

/// Apply short-instruction group enrolment and reassemble group deliveries.
///
/// Group setup pages enrol their capcode into a temporary-address slot;
/// delivery pages addressed to that slot inherit the member list and have
/// their fragments joined into one message.  Groups live for one FLEX cycle.
#[cfg(test)]
fn apply_group_calls(messages: Vec<FlexMessage>) -> Vec<FlexMessage> {
    let mut state = FlexState::default();
    apply_group_calls_with_state(messages, &mut state)
}

fn apply_group_calls_with_state(
    messages: Vec<FlexMessage>,
    state: &mut FlexState,
) -> Vec<FlexMessage> {
    let mut result = Vec::with_capacity(messages.len());
    let FlexState {
        groups,
        pending,
        fragments,
        seen_fragments,
        seen_order,
    } = state;

    for mut message in messages {
        if message.kind == FlexPageKind::ShortInstruction {
            if let (Some(slot), Some(_deliver_frame)) = (message.group_slot, message.group_frame) {
                let slot = slot as usize;
                let expired = groups[slot]
                    .as_ref()
                    .is_some_and(|g| g.cycle != message.cycle);
                if expired || groups[slot].is_none() {
                    if expired {
                        pending[slot] = None;
                    }
                    groups[slot] = Some(GroupState {
                        members: Vec::new(),
                        cycle: message.cycle,
                    });
                }
                let group = groups[slot].as_mut().expect("group state");
                if !group.members.contains(&message.capcode) {
                    group.members.push(message.capcode);
                }
                message.group_members = Some(group.members.clone());
            }
            result.push(message);
            continue;
        }

        if let Some(fragment) = message.fragment {
            let key = FragmentKey {
                capcode: message.capcode,
                group_slot: message.group_slot,
                cycle: message.cycle,
                frame: message.frame,
                phase: message.phase,
                fragment,
                text: message.text.clone(),
            };
            if !seen_fragments.insert(key.clone()) {
                continue;
            }
            seen_order.push_back(key);
            while seen_order.len() > 1024 {
                if let Some(old) = seen_order.pop_front() {
                    seen_fragments.remove(&old);
                }
            }
        }
        let Some(slot) = message.group_slot else {
            let key = (message.capcode, message.cycle);
            match message.fragment {
                Some('C') => {
                    if fragments.len() >= 1024 {
                        fragments.clear();
                    }
                    fragments.insert(key, (message.text.clone(), message));
                }
                Some('F') => {
                    if let Some((text, _)) = fragments.get_mut(&key) {
                        text.push_str(&message.text);
                    } else {
                        result.push(message);
                    }
                }
                Some('K') => {
                    if let Some((mut text, mut base)) = fragments.remove(&key) {
                        text.push_str(&message.text);
                        base.text = text;
                        base.fragment = Some('K');
                        base.time_s = message.time_s;
                        base.frame = message.frame;
                        result.push(base);
                    } else {
                        result.push(message);
                    }
                }
                _ => result.push(message),
            }
            continue;
        };
        let slot = slot as usize;
        message.group_members = groups[slot]
            .as_ref()
            .filter(|g| g.cycle == message.cycle)
            .map(|g| g.members.clone());

        let pending_matches_cycle = pending[slot]
            .as_ref()
            .is_some_and(|(_, base)| base.cycle == message.cycle);
        match message.fragment {
            Some('C') => {
                let base = message.clone();
                pending[slot] = Some((message.text.clone(), base));
            }
            Some('F') => {
                if pending_matches_cycle && let Some((text, _)) = &mut pending[slot] {
                    text.push_str(&message.text);
                } else {
                    pending[slot] = None;
                    result.push(message);
                }
            }
            Some('K') => {
                if pending_matches_cycle && let Some((mut text, mut base)) = pending[slot].take() {
                    text.push_str(&message.text);
                    base.text = text;
                    base.fragment = Some('K');
                    base.time_s = message.time_s;
                    base.cycle = message.cycle;
                    base.frame = message.frame;
                    base.group_members = message.group_members;
                    result.push(base);
                } else {
                    pending[slot] = None;
                    result.push(message);
                }
            }
            _ => {
                if pending[slot]
                    .as_ref()
                    .is_some_and(|(_, base)| base.cycle != message.cycle)
                {
                    pending[slot] = None;
                }
                result.push(message);
            }
        }
    }
    result
}

fn deduplicate(messages: &mut Vec<FlexMessage>) {
    messages.sort_by(|a, b| {
        a.baud
            .cmp(&b.baud)
            .then(a.time_s.total_cmp(&b.time_s))
            .then(a.capcode.cmp(&b.capcode))
    });
    let mut keep: Vec<FlexMessage> = Vec::with_capacity(messages.len());
    for msg in messages.drain(..) {
        if let Some(prev) = keep.iter_mut().find(|prev| {
            prev.capcode == msg.capcode
                && prev.kind == msg.kind
                && prev.fragment == msg.fragment
                && (prev.time_s - msg.time_s).abs() < 0.15
        }) {
            // The same page decoded from several symbol-timing phases: keep
            // the cleanest copy instead of whichever phase happened to sort
            // first.
            let better = msg.corrected_errors < prev.corrected_errors
                || (msg.corrected_errors == prev.corrected_errors
                    && msg.text.len() > prev.text.len());
            if better {
                *prev = msg;
            }
        } else {
            keep.push(msg);
        }
    }
    *messages = keep;
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

/// Encode 21 data bits as a 32-bit FLEX codeword: 21 data bits, 10 BCH
/// parity bits and an even overall parity bit in bit 31.
pub fn encode_codeword(data: u32) -> u32 {
    let cw = flex_bch_encode(data);
    cw | ((cw.count_ones() & 1) << 31)
}

/// Build the 64-bit sync word for `code` (before on-air inversion).
pub fn sync_word(code: u16) -> u64 {
    (u64::from(code) << 48) | (u64::from(FLEX_SYNC_MARKER) << 16) | u64::from(code ^ 0xFFFF)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_bits(words: &[u32; 88], fiw: u32, mode: FlexMode) -> Vec<u8> {
        let mut bits = Vec::new();
        // Short preamble.
        for i in 0..64 {
            bits.push((i % 2) as u8);
        }
        // Sync-1, inverted on air.
        let sync = sync_word(0xB068);
        for i in (0..64).rev() {
            bits.push(((sync >> i) & 1 == 0) as u8);
        }
        // Dotting.
        for i in 0..16 {
            bits.push((i % 2) as u8);
        }
        // FIW, LSB first.
        for i in 0..32 {
            bits.push(((fiw >> i) & 1) as u8);
        }
        // Sync-2: 40 bits (1600) or 80 bits (3200).
        let sync2_bits = if mode.baud() > 1600.0 { 80 } else { 40 };
        for i in 0..sync2_bits {
            bits.push((i % 2) as u8);
        }
        // Data, bit-interleaved blocks of eight codewords, LSB first.
        for block in 0..11 {
            for bit in 0..32 {
                for cw in 0..8 {
                    bits.push(((words[block * 8 + cw] >> bit) & 1) as u8);
                }
            }
        }
        bits
    }

    fn baseband(bits: &[u8], sps: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for &b in bits {
            for _ in 0..sps {
                out.push(if b != 0 { 1.0 } else { -1.0 });
            }
        }
        out
    }

    #[test]
    fn sync_word_structure() {
        let w = sync_word(0x870C);
        assert_eq!((w >> 48) as u16, 0x870C);
        assert_eq!(((w >> 16) & 0xFFFF_FFFF) as u32, FLEX_SYNC_MARKER);
        assert_eq!((w & 0xFFFF) as u16, !0x870C);
    }

    fn test_words() -> [u32; 88] {
        let biw = encode_codeword((4 << 10) | (0 << 8));
        let addr = encode_codeword((123456 + 0x8000) & 0x1F_FFFF);
        let vec = encode_codeword((5 << 4) | (5 << 7) | (3 << 14));
        let char_word = |a: u32, b: u32, c: u32| a | (b << 7) | (c << 14);
        let header = encode_codeword(3 << 11);
        // Complete page: low 7 bits of the first word are the signature
        // placeholder (printable, so the decoder must skip it), then T E /
        // S T fill.
        let msg1 = encode_codeword(char_word(u32::from(b'#'), u32::from(b'T'), u32::from(b'E')));
        let msg2 = encode_codeword(char_word(u32::from(b'S'), u32::from(b'T'), 0x03));

        let mut words = [0u32; 88];
        for w in words.iter_mut() {
            *w = encode_codeword(0x1F_FFFF);
        }
        words[0] = biw;
        words[1] = addr;
        words[4] = vec;
        words[5] = header;
        words[6] = msg1;
        words[7] = msg2;
        words
    }

    fn raw_bits(words: &[u32; 88]) -> Vec<u8> {
        let mut out = Vec::with_capacity(2816);
        for block in 0..11 {
            for p in 0..32 {
                for c in 0..8 {
                    out.push(((words[block * 8 + c] >> p) & 1) as u8);
                }
            }
        }
        out
    }

    /// Turn two independent bit streams into 4-level symbol ranks.
    fn ranks_from_pairs(a: &[u8], b: &[u8]) -> Vec<f32> {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                let rank = (x << 1) | (x ^ y);
                [-3.0f32, -1.0, 1.0, 3.0][rank as usize]
            })
            .collect()
    }

    #[test]
    fn encode_decode_alphanumeric_page() {
        // BIW: voffset=4, aoffset=1.
        let biw = encode_codeword((4 << 10) | (0 << 8));
        let addr = encode_codeword((123456 + 0x8000) & 0x1F_FFFF);
        // Vector: type 5 (alpha), mw1=5 (header word), len=3.
        let vec = encode_codeword((5 << 4) | (5 << 7) | (3 << 14));
        let char_word = |a: u32, b: u32, c: u32| a | (b << 7) | (c << 14);
        // Header word: frag=3 (complete), cont=0; first 7 bits of the first
        // content word are the signature placeholder (printable).
        let header = encode_codeword(3 << 11);
        let msg1 = encode_codeword(char_word(u32::from(b'#'), u32::from(b'T'), u32::from(b'E')));
        let msg2 = encode_codeword(char_word(u32::from(b'S'), u32::from(b'T'), 0x03));

        let mut words = [0u32; 88];
        // Idle words are valid codewords with data 0x1FFFFF.
        for w in words.iter_mut() {
            *w = encode_codeword(0x1F_FFFF);
        }
        words[0] = biw;
        words[1] = addr;
        words[4] = vec;
        words[5] = header;
        words[6] = msg1;
        words[7] = msg2;

        let fiw = {
            let mut data = (7u32 << 4) | (42u32 << 8);
            let sum = ((data >> 4) & 0xF)
                + ((data >> 8) & 0xF)
                + ((data >> 12) & 0xF)
                + ((data >> 16) & 0xF)
                + ((data >> 20) & 1);
            data |= 0xF_u32.wrapping_sub(sum) & 0xF;
            encode_codeword(data)
        };

        let bits = build_bits(&words, fiw, FlexMode::B1600L2);
        let samples = baseband(&bits, 30);
        let cfg = FlexConfig {
            phases: 6,
            include_invalid: false,
        };
        let out = decode_flex(&samples, 48_000.0, &cfg);
        let page = out
            .iter()
            .find(|m| m.text.contains("TEST"))
            .expect("alpha page not decoded");
        assert_eq!(page.capcode, 123456);
        assert_eq!(page.kind, FlexPageKind::Alphanumeric);
        assert_eq!(page.cycle, 7);
        assert_eq!(page.frame, 42);
    }

    fn page_words(capcode: u32, vector: u32, writes: &[(usize, u32)]) -> [u32; 88] {
        let biw = encode_codeword((2 << 10) | (0 << 8));
        let addr = encode_codeword((capcode + 0x8000) & 0x1F_FFFF);
        let mut words = [0u32; 88];
        for word in words.iter_mut() {
            *word = encode_codeword(0x1F_FFFF);
        }
        words[0] = biw;
        words[1] = addr;
        words[2] = encode_codeword(vector);
        for &(index, value) in writes {
            words[index] = encode_codeword(value);
        }
        words
    }

    fn group_setup_words(member: u32, slot: u8, deliver_frame: u8) -> [u32; 88] {
        let vector = (1 << 4) | (u32::from(deliver_frame) << 10) | (u32::from(slot) << 17);
        page_words(member, vector, &[])
    }

    fn alpha_page_words(capcode: u32, header: u32, text: &[u8]) -> [u32; 88] {
        // `header` only varies frag/cont bits in these tests.  Complete
        // (frag=3) pages reserve the first 7 bits of the first content word
        // for the signature, matching real FLEX encoding.
        let complete = (header >> 11) & 0x03 == 3;
        let mut chars: Vec<u32> = Vec::new();
        if complete {
            chars.push(u32::from(b'#')); // printable signature placeholder
        }
        chars.extend(text.iter().map(|&b| u32::from(b)));
        while chars.len() % 3 != 0 {
            chars.push(0x03);
        }
        let content_words = chars.len() / 3;
        let vector = (5 << 4) | (5 << 7) | ((content_words as u32 + 1) << 14);
        let mut writes = vec![(5usize, header)];
        for (index, chunk) in chars.chunks(3).enumerate() {
            let mut word = 0u32;
            for (i, &ch) in chunk.iter().enumerate() {
                word |= ch << (7 * i);
            }
            writes.push((6 + index, word));
        }
        page_words(capcode, vector, &writes)
    }

    fn group_pages(mut pages: Vec<FlexMessage>) -> Vec<FlexMessage> {
        deduplicate(&mut pages);
        apply_group_calls(pages)
    }

    #[test]
    fn non_group_fragments_are_reassembled_across_calls() {
        let capcode = 123456u64;
        let first = alpha_page_words(capcode as u32, 0 << 11, b"HEL");
        let middle = alpha_page_words(capcode as u32, 1 << 10, b"LO");
        let last = alpha_page_words(capcode as u32, 3 << 11, b"WORLD");

        let mut state = FlexState::default();
        let c = decode_phase_stream(&raw_bits(&first), FlexMode::B1600L2, 'A', 0.00, 4, 1);
        assert!(
            apply_group_calls_with_state(c, &mut state).is_empty(),
            "the first fragment starts a pending page"
        );
        let f = decode_phase_stream(&raw_bits(&middle), FlexMode::B1600L2, 'A', 0.04, 4, 6);
        assert!(apply_group_calls_with_state(f, &mut state).is_empty());
        let k = decode_phase_stream(&raw_bits(&last), FlexMode::B1600L2, 'A', 0.08, 4, 6);
        let out = apply_group_calls_with_state(k, &mut state);
        let page = out
            .iter()
            .find(|page| page.capcode == capcode)
            .expect("non-group page assembled");
        assert_eq!(page.text, "HELLOWORLD");
        assert_eq!(page.fragment, Some('K'));
        assert_eq!(page.group_slot, None);

        // Without carried state a lone final fragment is still reported.
        let mut fresh = FlexState::default();
        let k = decode_phase_stream(&raw_bits(&last), FlexMode::B1600L2, 'A', 0.08, 4, 6);
        let out = apply_group_calls_with_state(k, &mut fresh);
        let lone = out
            .iter()
            .find(|page| page.capcode == capcode)
            .expect("lone final fragment");
        assert_eq!(lone.text, "WORLD");
    }

    #[test]
    fn overlapping_windows_do_not_repeat_fragments() {
        let capcode = 123456u64;
        let first = alpha_page_words(capcode as u32, 0 << 11, b"HEL");
        let middle = alpha_page_words(capcode as u32, 1 << 10, b"LO");
        let last = alpha_page_words(capcode as u32, 3 << 11, b"WORLD");
        let mut state = FlexState::default();

        // First window decodes the complete fragmented page.
        let mut window1 =
            decode_phase_stream(&raw_bits(&first), FlexMode::B1600L2, 'A', 0.00, 4, 6);
        window1.extend(decode_phase_stream(
            &raw_bits(&middle),
            FlexMode::B1600L2,
            'A',
            0.04,
            4,
            6,
        ));
        window1.extend(decode_phase_stream(
            &raw_bits(&last),
            FlexMode::B1600L2,
            'A',
            0.08,
            4,
            6,
        ));
        let out = apply_group_calls_with_state(window1, &mut state);
        let page = out
            .iter()
            .find(|page| page.capcode == capcode)
            .expect("assembled page");
        assert_eq!(page.text, "HELLOWORLD");

        // Overlapping second window starts after the initial fragment and
        // re-decodes the continuation and final fragments.  They must be
        // recognised as already consumed, not emitted as orphan pages.
        let mut window2 =
            decode_phase_stream(&raw_bits(&middle), FlexMode::B1600L2, 'A', 0.04, 4, 6);
        window2.extend(decode_phase_stream(
            &raw_bits(&last),
            FlexMode::B1600L2,
            'A',
            0.08,
            4,
            6,
        ));
        let out = apply_group_calls_with_state(window2, &mut state);
        assert!(
            out.iter().all(|page| page.capcode != capcode),
            "overlapping window repeated fragments: {:?}",
            out.iter()
                .filter(|page| page.capcode == capcode)
                .map(|page| page.text.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn group_setup_enrols_and_delivery_gets_members() {
        let setup = group_setup_words(123456, 2, 5);
        let delivery = alpha_page_words(2_029_570, 3 << 11, b"GROUP!");
        let mut pages = decode_phase_stream(&raw_bits(&setup), FlexMode::B1600L2, 'A', 0.0, 3, 1);
        pages.extend(decode_phase_stream(
            &raw_bits(&delivery),
            FlexMode::B1600L2,
            'A',
            0.04,
            3,
            6,
        ));
        let pages = group_pages(pages);

        let si = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::ShortInstruction)
            .expect("group setup page");
        assert_eq!(si.group_slot, Some(2));
        assert_eq!(si.group_frame, Some(5));
        assert_eq!(si.group_members, Some(vec![123456]));
        assert!(si.text.contains("group slot 2"));

        let delivery = pages
            .iter()
            .find(|p| p.capcode == 2_029_570)
            .expect("group delivery");
        assert_eq!(delivery.text, "GROUP!");
        assert_eq!(delivery.group_slot, Some(2));
        assert_eq!(delivery.group_members, Some(vec![123456]));
    }

    #[test]
    fn group_delivery_fragments_are_reassembled() {
        let setup = group_setup_words(654321, 7, 10);
        let first = alpha_page_words(2_029_575, 0 << 11, b"HEL"); // 'C'
        let middle = alpha_page_words(2_029_575, 1 << 10, b"LO"); // 'F'
        let last = alpha_page_words(2_029_575, 3 << 11, b"WORLD"); // 'K'
        let mut pages = decode_phase_stream(&raw_bits(&setup), FlexMode::B1600L2, 'A', 0.0, 4, 1);
        for (time, words) in [(0.04, first), (0.08, middle), (0.12, last)] {
            pages.extend(decode_phase_stream(
                &raw_bits(&words),
                FlexMode::B1600L2,
                'A',
                time,
                4,
                6,
            ));
        }
        let pages = group_pages(pages);

        let deliveries: Vec<_> = pages.iter().filter(|p| p.capcode == 2_029_575).collect();
        assert_eq!(deliveries.len(), 1, "fragments should collapse to one page");
        assert_eq!(deliveries[0].text, "HELLOWORLD");
        assert_eq!(deliveries[0].fragment, Some('K'));
        assert_eq!(deliveries[0].group_members, Some(vec![654321]));
    }

    #[test]
    fn group_members_expire_across_cycles() {
        let setup = group_setup_words(111222, 1, 5);
        let delivery = alpha_page_words(2_029_569, 3 << 11, b"GONE");
        let mut pages = decode_phase_stream(&raw_bits(&setup), FlexMode::B1600L2, 'A', 0.0, 5, 1);
        pages.extend(decode_phase_stream(
            &raw_bits(&delivery),
            FlexMode::B1600L2,
            'A',
            0.04,
            6, // next cycle
            6,
        ));
        let pages = group_pages(pages);
        let delivery = pages
            .iter()
            .find(|p| p.capcode == 2_029_569)
            .expect("group delivery");
        assert_eq!(delivery.group_members, None);
    }

    #[test]
    fn group_pending_fragment_does_not_leak_across_cycles() {
        let setup1 = group_setup_words(111222, 2, 5);
        let first = alpha_page_words(2_029_570, 0 << 11, b"OLD"); // C cycle 4
        let setup2 = group_setup_words(333444, 2, 5); // same slot, new cycle
        let lastnew = alpha_page_words(2_029_570, 3 << 11, b"NEW"); // K cycle 5
        let mut pages = decode_phase_stream(&raw_bits(&setup1), FlexMode::B1600L2, 'A', 0.0, 4, 1);
        pages.extend(decode_phase_stream(
            &raw_bits(&first),
            FlexMode::B1600L2,
            'A',
            0.04,
            4,
            6,
        ));
        pages.extend(decode_phase_stream(
            &raw_bits(&setup2),
            FlexMode::B1600L2,
            'A',
            0.08,
            5,
            1,
        ));
        pages.extend(decode_phase_stream(
            &raw_bits(&lastnew),
            FlexMode::B1600L2,
            'A',
            0.12,
            5,
            6,
        ));
        let out = group_pages(pages);
        let deliveries: Vec<_> = out.iter().filter(|p| p.capcode == 2_029_570).collect();
        assert_eq!(deliveries.len(), 1, "unexpected deliveries: {deliveries:?}");
        assert_eq!(deliveries[0].text, "NEW");
        assert_eq!(deliveries[0].fragment, Some('K'));
        assert_eq!(deliveries[0].group_members, Some(vec![333444]));
    }

    #[test]
    fn long_address_page_decodes() {
        let char_word = |a: u32, b: u32, c: u32| a | (b << 7) | (c << 14);
        let mut words = [0u32; 88];
        for word in words.iter_mut() {
            *word = encode_codeword(0x1F_FFFF);
        }
        // voffset 3, aoffset 1: two long-address words at 1/2, vectors at 3/4.
        words[0] = encode_codeword((3 << 10) | (0 << 8));
        words[1] = encode_codeword(100); // LA1
        words[2] = encode_codeword(2_097_150); // LA2
        words[3] = encode_codeword((5 << 4) | (5 << 7) | (3 << 14));
        words[4] = encode_codeword(3 << 11); // header: complete alpha
        // Complete page: printable signature placeholder then T E / S.
        words[5] = encode_codeword(char_word(u32::from(b'#'), u32::from(b'T'), u32::from(b'E')));
        words[6] = encode_codeword(char_word(u32::from(b'S'), 0x03, 0x03));

        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|page| page.capcode == 2_101_348)
            .expect("long address page not decoded");
        assert_eq!(page.text, "TES");
        assert_eq!(page.kind, FlexPageKind::Alphanumeric);
    }

    #[test]
    fn short_message_tone_only_is_tone_kind() {
        // Type 2, numeric subtype, all three digits are BCD space (0xC).
        let vector = (2 << 4) | (0 << 7) | (0xC << 9) | (0xC << 13) | (0xC << 17);
        let words = page_words(4242, vector, &[]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Tone)
            .expect("tone-only page not classified");
        assert!(page.text.is_empty());
    }

    #[test]
    fn short_message_pages_decode() {
        // Numeric subtype: three BCD digits 1, 2, 3.
        let vector = (2 << 4) | (0 << 7) | (1 << 9) | (2 << 13) | (3 << 17);
        let words = page_words(4242, vector, &[]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::ShortMessage)
            .expect("short message not decoded");
        assert_eq!(page.text, "123");

        // Source subtype.
        let vector = (2 << 4) | (1 << 7) | (5 << 9);
        let words = page_words(4242, vector, &[]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::ShortMessage)
            .expect("source short message not decoded");
        assert_eq!(page.text, "SRC=5");
    }

    #[test]
    fn secure_page_is_not_treated_as_alphanumeric() {
        let vector = 0 << 4; // page type 0 (secure)
        let words = page_words(4242, vector, &[]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Secure)
            .expect("secure page not decoded");
        assert!(page.text.is_empty());
    }

    #[test]
    fn binary_page_decodes_as_hex() {
        // Type 6, header at word 5, three words: hdr1, hdr2, one data word.
        let vector = (6 << 4) | (5 << 7) | (3 << 14);
        let hdr1 = 3 << 13; // K: cont=0, frag=3
        let words = page_words(4242, vector, &[(5, hdr1), (6, 0), (7, 0x54321)]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Binary)
            .expect("binary page not decoded");
        assert_eq!(page.text, "12345");
        assert_eq!(page.fragment, Some('K'));
    }

    #[test]
    fn numeric_page_decodes() {
        let biw = encode_codeword((4 << 10) | (0 << 8));
        let addr = encode_codeword((4242 + 0x8000) & 0x1F_FFFF);
        // Type 3 (standard numeric), header word at 5, one word long.
        let vec = encode_codeword((3 << 4) | (5 << 7) | (0 << 14));

        // Two header bits followed by digits 1,2,3,4 as 4-bit nibbles,
        // transmitted least-significant bit first.
        let mut word = 0u32;
        let mut pos = 2usize;
        for digit in [1u32, 2, 3, 4] {
            for bit in 0..4 {
                if (digit >> bit) & 1 != 0 {
                    word |= 1 << pos;
                }
                pos += 1;
            }
        }
        let numeric = encode_codeword(word);

        let mut words = [0u32; 88];
        for w in words.iter_mut() {
            *w = encode_codeword(0x1F_FFFF);
        }
        words[0] = biw;
        words[1] = addr;
        words[4] = vec;
        words[5] = numeric;

        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Numeric)
            .expect("numeric page not decoded");
        assert_eq!(page.capcode, 4242);
        assert_eq!(page.text, "1234");
    }

    #[test]
    fn address_ranges_and_numeric_space_point_decode() {
        // LA1/LA2 first-word ranges without a valid second word are not short
        // addresses.
        assert_eq!(classify_address(&[0x000001, 0], 0, 2), None);
        assert_eq!(classify_address(&[0x1F7FFF, 0], 0, 2), None);
        assert_eq!(classify_address(&[0xFFFF, 0], 0, 2), Some((0x7FFF, false)));
        assert_eq!(
            classify_address(&[0x1E0000, 0], 0, 2),
            Some((1_933_312, false))
        );

        // Numeric alphabet: 0xA is '.', 0xC is a space that is preserved
        // when interior.
        let biw = encode_codeword((4 << 10) | (0 << 8));
        let addr = encode_codeword((4242 + 0x8000) & 0x1F_FFFF);
        let vec = encode_codeword((3 << 4) | (5 << 7) | (0 << 14));
        let mut word = 0u32;
        let mut pos = 2usize;
        for digit in [1u32, 10, 12, 2] {
            for bit in 0..4 {
                if (digit >> bit) & 1 != 0 {
                    word |= 1 << pos;
                }
                pos += 1;
            }
        }
        let numeric = encode_codeword(word);
        let mut words = [0u32; 88];
        for w in words.iter_mut() {
            *w = encode_codeword(0x1F_FFFF);
        }
        words[0] = biw;
        words[1] = addr;
        words[4] = vec;
        words[5] = numeric;
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Numeric)
            .expect("numeric page not decoded");
        assert_eq!(page.text, "1. 2");
    }

    #[test]
    fn single_fill_word_binary_page_is_empty() {
        let vector = (6 << 4) | (5 << 7) | (3 << 14);
        let hdr1 = 3 << 13;
        for fill in [0u32, 0x1F_FFFF] {
            let words = page_words(4242, vector, &[(5, hdr1), (6, 0), (7, fill)]);
            let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
            let page = pages
                .iter()
                .find(|p| p.kind == FlexPageKind::Binary)
                .expect("binary page not decoded");
            assert_eq!(page.text, "", "fill 0x{fill:X}");
        }
    }

    #[test]
    fn long_address_capcode_above_32_bits_is_not_truncated() {
        // Set 2-3 pair yielding a capcode greater than u32::MAX.
        let (w1, w2) = (0x1FF000u32, 0x1E7FC0u32);
        let expected = u64::from(w1 - 2_064_383) + u64::from(w2 - 1_867_776) * 32_768 + 2_068_481;
        assert!(
            expected > u64::from(u32::MAX),
            "test vector too small: {expected}"
        );
        assert!(expected <= 4_297_068_542);
        let (cap, long) = classify_address(&[w1, w2], 0, 2).expect("valid long address");
        assert!(long);
        assert_eq!(cap, expected);
        // A pair above the protocol maximum is rejected.
        let over = classify_address(&[2_097_150, 2_031_616], 0, 2);
        assert!(over.is_none());
    }

    #[test]
    fn audio_1600_four_level_end_to_end() {
        let words = test_words();
        let a = raw_bits(&words);
        let mut b = a.clone();
        for i in (0..b.len()).step_by(3) {
            b[i] ^= 1;
        }

        let mut prefix = Vec::new();
        for i in 0..64 {
            prefix.push((i % 2) as u8);
        }
        let sync = sync_word(0xB068);
        for i in (0..64).rev() {
            // The sync is inverted on air.
            prefix.push(((sync >> i) & 1 == 0) as u8);
        }
        for i in 0..16 {
            prefix.push((i % 2) as u8);
        }
        let fiw = {
            let mut data = (3u32 << 4) | (9u32 << 8);
            let sum = ((data >> 4) & 0xF)
                + ((data >> 8) & 0xF)
                + ((data >> 12) & 0xF)
                + ((data >> 16) & 0xF)
                + ((data >> 20) & 1);
            data |= 0xF_u32.wrapping_sub(sum) & 0xF;
            encode_codeword(data)
        };
        for i in 0..32 {
            prefix.push(((fiw >> i) & 1) as u8);
        }

        let mut samples = Vec::new();
        // 1600-baud prefix, 30 samples per symbol at 48 kHz.
        for bit in prefix {
            let level = if bit != 0 { 3.0f32 } else { -3.0 };
            samples.extend(std::iter::repeat_n(level, 30));
        }
        // 25 ms of sync-2 idle.
        for i in 0..40 {
            let level = if i % 2 == 0 { 3.0f32 } else { -3.0 };
            samples.extend(std::iter::repeat_n(level, 30));
        }
        // 4-level data, phases A and B.
        for i in 0..2816 {
            let rank = (a[i] << 1) | (a[i] ^ b[i]);
            let level = [-3.0f32, -1.0, 1.0, 3.0][rank as usize];
            samples.extend(std::iter::repeat_n(level, 30));
        }

        let cfg = FlexConfig {
            phases: 6,
            include_invalid: false,
        };
        let out = decode_flex(&samples, 48_000.0, &cfg);
        let page = out
            .iter()
            .find(|p| p.text == "TEST")
            .expect("4-level audio page not decoded");
        assert_eq!(page.levels, 4);
        assert_eq!(page.baud, 1600);
    }

    #[test]
    fn single_page_frame_has_no_lane_rotated_phantom_pages() {
        // Frame structure observed off-air on a FLEX 1600/2L channel:
        // BIW with voffset=5/aoffset=4 and one alphanumeric page to 302804.
        // The rest of the frame alternates the idle 0/0x1FFFFF codewords.
        // Sampling one symbol off rotates the interleaved codeword lanes, and
        // that shifted stream still passed BCH as a second, bogus BIW parse
        // (empty SECURE/NUMERIC pages for every non-fill address word).
        let page_words = [
            0x001707u32,
            0x19701d,
            0x0104a0,
            0x0402dc,
            0x051ed4,
            0x01835e,
            0x001bf3,
            0x0e5839,
            0x0e18ba,
            0x0c992d,
            0x0c59a0,
            0x0e5c34,
        ];
        let mut words = [0u32; 88];
        for (i, &value) in page_words.iter().enumerate() {
            words[i] = encode_codeword(value);
        }
        for (i, word) in words.iter_mut().enumerate().skip(page_words.len()) {
            *word = encode_codeword(if i % 2 == 0 { 0 } else { 0x1F_FFFF });
        }
        let fiw_data = {
            let mut data = (4u32 << 4) | (78u32 << 8);
            let sum = ((data >> 4) & 0xF)
                + ((data >> 8) & 0xF)
                + ((data >> 12) & 0xF)
                + ((data >> 16) & 0xF)
                + ((data >> 20) & 1);
            data |= 0xF_u32.wrapping_sub(sum) & 0xF;
            data
        };
        let fiw = encode_codeword(fiw_data);

        let mut bits = Vec::new();
        for i in 0..64 {
            bits.push((i % 2) as u8);
        }
        let sync = sync_word(0x870C);
        for i in (0..64).rev() {
            // Sync-1 is inverted on air.
            bits.push(((sync >> i) & 1 == 0) as u8);
        }
        for i in 0..16 {
            bits.push((i % 2) as u8);
        }
        for i in 0..32 {
            bits.push(((fiw >> i) & 1) as u8);
        }
        for i in 0..40 {
            bits.push((i % 2) as u8);
        }
        // A single flipped bit in an unused fill codeword is corrected by
        // BCH but must not be charged to the page occupying other words.
        words[50] ^= 1 << 7;
        bits.extend(raw_bits(&words));

        let mut samples = Vec::new();
        for bit in bits {
            let level = if bit != 0 { 3.0f32 } else { -3.0 };
            samples.extend(std::iter::repeat_n(level, 30));
        }
        let cfg = FlexConfig {
            phases: 6,
            include_invalid: false,
        };
        let out = decode_flex(&samples, 48_000.0, &cfg);
        assert_eq!(out.len(), 1, "unexpected pages: {out:?}");
        assert_eq!(out[0].capcode, 302804);
        assert_eq!(out[0].kind, FlexPageKind::Alphanumeric);
        assert_eq!(out[0].text, "09:18-22 31489");
        assert_eq!(out[0].corrected_errors, 0);
    }

    #[test]
    fn deduplicate_keeps_cleanest_phase_decode() {
        let make = |time_s: f64, corrected_errors: usize| FlexMessage {
            time_s,
            baud: 1600,
            levels: 2,
            cycle: 4,
            frame: 78,
            phase: 'A',
            capcode: 302804,
            kind: FlexPageKind::Alphanumeric,
            text: "09:18-22 31489".to_owned(),
            fragment: Some('K'),
            group_slot: None,
            group_frame: None,
            group_members: None,
            corrected_errors,
            valid: true,
        };
        for order in [[2, 0], [0, 2]] {
            let mut messages = vec![make(18.825625, order[0]), make(18.826250, order[1])];
            deduplicate(&mut messages);
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0].corrected_errors, 0);
        }
    }

    #[test]
    fn four_level_phase_split() {
        let words = test_words();
        let a = raw_bits(&words);
        let mut b = a.clone();
        // Make phase B distinguishable: invert every third bit.
        for (i, bit) in b.iter_mut().enumerate() {
            if i % 3 == 0 {
                *bit ^= 1;
            }
        }
        let symbols = ranks_from_pairs(&a, &b);
        let streams = phase_streams(&symbols, FlexMode::B1600L4, false);
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0].0, 'A');
        assert_eq!(streams[1].0, 'B');
        assert_eq!(streams[0].1, a);
        assert_eq!(streams[1].1, b);

        let pages = decode_phase_stream(&streams[0].1, FlexMode::B1600L4, streams[0].0, 0.0, 1, 2);
        assert!(pages.iter().any(|p| p.text == "TEST"));
    }

    #[test]
    fn thirtytwo_hundred_two_level_interleave() {
        let words = test_words();
        let a = raw_bits(&words);
        let mut c = a.clone();
        for (i, bit) in c.iter_mut().enumerate() {
            if i % 5 == 0 {
                *bit ^= 1;
            }
        }
        // Even symbols carry phase A, odd symbols phase C.
        let mut symbols = Vec::with_capacity(5632);
        for i in 0..2816 {
            symbols.push(if a[i] != 0 { 3.0 } else { -3.0 });
            symbols.push(if c[i] != 0 { 3.0 } else { -3.0 });
        }
        let streams = phase_streams(&symbols, FlexMode::B3200L2, false);
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0].0, 'A');
        assert_eq!(streams[1].0, 'C');
        assert_eq!(streams[0].1, a);
        assert_eq!(streams[1].1, c);
    }

    #[test]
    fn thirtytwo_hundred_four_level_interleave() {
        let words = test_words();
        let a = raw_bits(&words);
        let mut b = a.clone();
        let mut c = a.clone();
        let mut d = a.clone();
        for i in 0..2816 {
            if i % 2 == 0 {
                b[i] ^= 1;
            }
            if i % 7 == 0 {
                c[i] ^= 1;
            }
            if i % 11 == 0 {
                d[i] ^= 1;
            }
        }
        let mut symbols = Vec::with_capacity(5632);
        for i in 0..2816 {
            // Even symbol carries phases A/B, odd symbol phases C/D.
            let rank_ab = (a[i] << 1) | (a[i] ^ b[i]);
            let rank_cd = (c[i] << 1) | (c[i] ^ d[i]);
            symbols.push([-3.0f32, -1.0, 1.0, 3.0][rank_ab as usize]);
            symbols.push([-3.0f32, -1.0, 1.0, 3.0][rank_cd as usize]);
        }
        let streams = phase_streams(&symbols, FlexMode::B3200L4, false);
        assert_eq!(streams.len(), 4);
        let expected = [('A', &a), ('B', &b), ('C', &c), ('D', &d)];
        for ((label, data), (s_label, s_data)) in expected.iter().zip(streams.iter()) {
            assert_eq!(*label, *s_label);
            assert_eq!(*data, s_data);
        }
    }
    #[test]
    fn group_state_carries_across_calls() {
        let setup = group_setup_words(654321, 7, 10);
        let first = alpha_page_words(2_029_575, 0 << 11, b"HEL"); // 'C'
        let middle = alpha_page_words(2_029_575, 1 << 10, b"LO"); // 'F'
        let last = alpha_page_words(2_029_575, 3 << 11, b"WORLD"); // 'K'

        let mut state = FlexState::default();
        let setup_pages = decode_phase_stream(&raw_bits(&setup), FlexMode::B1600L2, 'A', 0.0, 4, 1);
        let out = apply_group_calls_with_state(setup_pages, &mut state);
        assert!(out.iter().any(|page| {
            page.kind == FlexPageKind::ShortInstruction && page.group_members == Some(vec![654321])
        }));

        let c = decode_phase_stream(&raw_bits(&first), FlexMode::B1600L2, 'A', 0.04, 4, 6);
        assert!(
            apply_group_calls_with_state(c, &mut state).is_empty(),
            "the first fragment starts a pending group"
        );
        let f = decode_phase_stream(&raw_bits(&middle), FlexMode::B1600L2, 'A', 0.08, 4, 6);
        assert!(apply_group_calls_with_state(f, &mut state).is_empty());
        let k = decode_phase_stream(&raw_bits(&last), FlexMode::B1600L2, 'A', 0.12, 4, 6);
        let out = apply_group_calls_with_state(k, &mut state);
        let delivery = out
            .iter()
            .find(|page| page.capcode == 2_029_575)
            .expect("group delivery not assembled across calls");
        assert_eq!(delivery.text, "HELLOWORLD");
        assert_eq!(delivery.fragment, Some('K'));
        assert_eq!(delivery.group_members, Some(vec![654321]));

        // Re-decoding the trailing fragments in an overlapping window must
        // not emit partial group pages or append them twice.
        let mut window2 =
            decode_phase_stream(&raw_bits(&middle), FlexMode::B1600L2, 'A', 0.08, 4, 6);
        window2.extend(decode_phase_stream(
            &raw_bits(&last),
            FlexMode::B1600L2,
            'A',
            0.12,
            4,
            6,
        ));
        let repeated = apply_group_calls_with_state(window2, &mut state);
        assert!(
            repeated.iter().all(|page| page.capcode != 2_029_575),
            "overlapping group window repeated fragments: {:?}",
            repeated
                .iter()
                .filter(|page| page.capcode == 2_029_575)
                .map(|page| page.text.clone())
                .collect::<Vec<_>>()
        );

        // Without the carried state the final block is just a fragment and
        // has no group membership.
        let mut fresh = FlexState::default();
        let k = decode_phase_stream(&raw_bits(&last), FlexMode::B1600L2, 'A', 0.12, 4, 6);
        let out = apply_group_calls_with_state(k, &mut fresh);
        let lone = out
            .iter()
            .find(|page| page.capcode == 2_029_575)
            .expect("lone final fragment");
        assert_eq!(lone.text, "WORLD");
        assert_eq!(lone.group_members, None);
    }

    #[test]
    fn long_address_ranges_are_disjoint() {
        assert_eq!(
            classify_address(&[32_767, 2_031_616], 0, 2),
            Some((3_223_326_719, true))
        );
        assert_eq!(
            classify_address(&[2_064_383, 1_966_081], 0, 2),
            Some((3_223_326_721, true))
        );
        assert_eq!(
            classify_address(&[32_768, 2_031_616], 0, 2),
            Some((3_223_326_720, true))
        );
        assert_eq!(
            classify_address(&[2_064_384, 1_966_081], 0, 2),
            Some((3_223_326_722, true))
        );
    }

    #[test]
    fn binary_initial_and_continuation_headers() {
        // Initial fragment (C, F=0) has only hdr1; the next word is data.
        // Fill stripping must not run on a non-terminal fragment.
        let vector = (6 << 4) | (5 << 7) | (3 << 14);
        let words = page_words(4242, vector, &[(5, 0), (6, 0x54321), (7, 0)]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Binary)
            .expect("binary initial fragment");
        assert_eq!(page.fragment, Some('C'));
        assert_eq!(page.text, "1234500000");

        // Continuation fragment (cont=1, F=0) likewise has no hdr2.
        let vector = (6 << 4) | (5 << 7) | (2 << 14);
        let hdr1 = 1 << 12;
        let words = page_words(4242, vector, &[(5, hdr1), (6, 0x54321)]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Binary)
            .expect("binary continuation fragment");
        assert_eq!(page.fragment, Some('F'));
        assert_eq!(page.text, "12345");
    }

    #[test]
    fn binary_complete_page_skips_hdr2_before_data() {
        // Complete K page (F=3) has hdr2 at word 6; the data word is 7.
        let vector = (6 << 4) | (5 << 7) | (3 << 14);
        let hdr1 = 3 << 13;
        let words = page_words(4242, vector, &[(5, hdr1), (6, 0x1F_FFFF), (7, 0x54321)]);
        let pages = decode_phase_stream(&raw_bits(&words), FlexMode::B1600L2, 'A', 0.0, 0, 0);
        let page = pages
            .iter()
            .find(|p| p.kind == FlexPageKind::Binary)
            .expect("binary complete page");
        assert_eq!(page.fragment, Some('K'));
        assert_eq!(page.text, "12345");
    }

    #[test]
    fn short_message_preserves_interior_spaces() {
        let vector = (1 << 9) | (0xC << 13) | (2 << 17);
        assert_eq!(parse_short_message(vector), "1 2");
        let padded = (0xC << 9) | (1 << 13) | (0xC << 17);
        assert_eq!(parse_short_message(padded), "1");
        let spaces = (0xC << 9) | (0xC << 13) | (0xC << 17);
        assert_eq!(parse_short_message(spaces), "");
    }

    #[test]
    fn complete_group_page_does_not_consume_pending_fragment() {
        let setup = group_setup_words(654321, 2, 5);
        let first = alpha_page_words(2_029_570, 0 << 11, b"ABC");
        let vector = (2 << 4) | (1 << 9) | (2 << 13) | (3 << 17);
        let complete = page_words(2_029_570, vector, &[]);
        let last = alpha_page_words(2_029_570, 3 << 11, b"DEF");
        let mut state = FlexState::default();

        let setup_pages = decode_phase_stream(&raw_bits(&setup), FlexMode::B1600L2, 'A', 0.0, 4, 1);
        let _ = apply_group_calls_with_state(setup_pages, &mut state);
        let first_pages =
            decode_phase_stream(&raw_bits(&first), FlexMode::B1600L2, 'A', 0.04, 4, 6);
        assert!(apply_group_calls_with_state(first_pages, &mut state).is_empty());

        let complete_pages =
            decode_phase_stream(&raw_bits(&complete), FlexMode::B1600L2, 'A', 0.08, 4, 6);
        let out = apply_group_calls_with_state(complete_pages, &mut state);
        let short = out
            .iter()
            .find(|page| page.capcode == 2_029_570 && page.fragment.is_none())
            .expect("complete page should be emitted separately");
        assert_eq!(short.text, "123");

        let last_pages = decode_phase_stream(&raw_bits(&last), FlexMode::B1600L2, 'A', 0.12, 4, 6);
        let out = apply_group_calls_with_state(last_pages, &mut state);
        let assembled = out
            .iter()
            .find(|page| page.capcode == 2_029_570 && page.fragment == Some('K'))
            .expect("pending fragment should finish after the complete page");
        assert_eq!(assembled.text, "ABCDEF");
    }

    #[test]
    fn single_bad_filler_word_does_not_drop_valid_page() {
        let words = alpha_page_words(123456, 3 << 11, b"TEST");
        let mut corrupted = words;
        // Corrupt an unused filler word far from the page's codewords.
        corrupted[30] = 0x00FF_FF00;
        let pages = decode_phase_stream(
            &raw_bits(&corrupted),
            FlexMode::B1600L2,
            'A',
            0.0,
            0,
            0,
        );
        let page = pages
            .iter()
            .find(|page| page.capcode == 123456)
            .expect("unrelated filler failure dropped the page");
        assert_eq!(page.text, "TEST");
        assert!(page.valid);
    }

    #[test]
    fn page_with_bad_content_word_requires_include_invalid() {
        let words = alpha_page_words(123456, 3 << 11, b"TEST");
        let mut corrupted = words;
        corrupted[6] = 0x00FF_FF00;
        let bits = raw_bits(&corrupted);
        let strict = decode_phase_stream(&bits, FlexMode::B1600L2, 'A', 0.0, 0, 0);
        assert!(
            strict.iter().all(|page| page.capcode != 123456),
            "invalid page emitted without include_invalid: {strict:?}"
        );
        let relaxed = decode_phase_stream_policy(&bits, FlexMode::B1600L2, 'A', 0.0, 0, 0, true);
        let page = relaxed
            .iter()
            .find(|page| page.capcode == 123456)
            .expect("include_invalid page not emitted");
        assert!(!page.valid);
    }
}
