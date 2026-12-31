//! ACARS (VHF air-ground messaging) decoder.
//!
//! ACARS is a 2400 bps MSK signal with tones at 1200 Hz and 2400 Hz centred
//! on 1800 Hz.  The frame bits are differentially encoded on the MSK phase
//! state: a 2400 Hz symbol repeats the previous bit and a 1200 Hz symbol
//! flips it.  Characters are 7-bit ASCII with an odd-parity bit, transmitted
//! least-significant bit first.  A message starts with two SYN characters
//! (0x16), SOH (0x01), a header (mode, aircraft address, ACK/NAK, label,
//! block id), the text, ETX/ETB and a two-byte CRC-16.  The CRC covers the
//! on-air bytes after SOH (through ETX/ETB, parity bits included) and the two
//! CRC bytes; SOH itself is excluded.
//!
//! The demodulator mixes the audio down to baseband, low-pass filters it, and
//! differences the phase to recover instantaneous frequency.  Symbols are
//! sliced on a bank of timing phases and the tone sequence is integrated into
//! the differential bit stream before frame search.  This is simpler than a
//! full tracking MSK receiver and works well on the short bursts typical of
//! ACARS.

use serde::Serialize;

use crate::bits::popcount_u32;
use crate::dv::demod::{self, SymbolSlicer};
use crate::dv::fec::crc16_acars;

const BAUD: f64 = 2400.0;
const CENTER_HZ: f64 = 1800.0;

/// ACARS decoder options.
#[derive(Clone, Debug)]
pub struct AcarsConfig {
    /// Symbol-timing phases to try.
    pub phases: usize,
    /// Accept messages whose parity or CRC failed.
    pub include_invalid: bool,
    /// Maximum number of character parity errors to tolerate.  Ignored when
    /// `include_invalid` is set, which accepts frames with bad CRC/parity.
    pub max_parity_errors: usize,
}

impl Default for AcarsConfig {
    fn default() -> Self {
        Self {
            phases: 12,
            include_invalid: false,
            max_parity_errors: 2,
        }
    }
}

/// A decoded ACARS message.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AcarsMessage {
    /// Time from the start of the audio to the first SYN.
    pub time_s: f64,
    /// Message mode character.
    pub mode: char,
    /// Aircraft registration / address field.
    pub address: String,
    /// ACK/NAK character.
    pub ack: char,
    /// Two-character label.
    pub label: String,
    /// Block identifier.
    pub block_id: char,
    /// True for downlink blocks (block ID '0'..'9'), false for uplinks.
    pub downlink: bool,
    /// Downlink message sequence number (four characters), when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_number: Option<String>,
    /// Downlink flight ID (six characters), when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flight_id: Option<String>,
    /// The message continues in another block (ETB rather than ETX).
    pub more_fragments: bool,
    /// True when this message was assembled from multiple blocks.
    pub reassembled: bool,
    /// Number of blocks forming a reassembled message (0 otherwise).
    pub fragments: usize,
    /// OOOI station (airport) from a Q-label message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub station: Option<String>,
    /// OOOI out-of-gate time (HHMM).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_time: Option<String>,
    /// OOOI off-runway time (HHMM).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub off_time: Option<String>,
    /// OOOI on-runway time (HHMM).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_time: Option<String>,
    /// OOOI in-gate time (HHMM).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_time: Option<String>,
    /// Estimated time of arrival (HHMM) from a Q-label message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta: Option<String>,
    /// Message text, with the leading STX and trailing ETX removed.
    pub text: String,
    /// Checksum/CRC passed.
    pub crc_ok: bool,
    /// Number of characters with a parity violation.
    pub parity_errors: usize,
    /// Raw on-air bytes including parity bits, SOH, ETX and CRC.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub raw: Vec<u8>,
}

/// Decode ACARS from discriminator audio.
pub fn decode_acars(samples: &[f32], sample_rate: f64, cfg: &AcarsConfig) -> Vec<AcarsMessage> {
    if samples.is_empty() || sample_rate < 4800.0 {
        return Vec::new();
    }

    let freq = instantaneous_frequency(samples, sample_rate);
    let mut out = Vec::new();

    for phase in demod::phases(cfg.phases.max(1)) {
        let slicer = SymbolSlicer::new(sample_rate, BAUD, phase);
        let symbols = slicer.symbols(&freq);
        if symbols.len() < 24 {
            continue;
        }
        // The fit removes any residual DC in the frequency estimate, but on
        // a long, mostly quiet recording the noise symbols can pull the
        // k-means centres away from the two tone levels; zero is the
        // nominal midpoint for the symmetric ±600 Hz deviation, so try
        // both thresholds.
        let fit = demod::fit_levels(&symbols, 2);
        let fit_threshold = if fit.centres.len() >= 2 {
            (fit.centres[0] + fit.centres[1]) * 0.5
        } else {
            0.0
        };
        for threshold in [fit_threshold, 0.0] {
            for inverted in [false, true] {
                let tone_bits: Vec<bool> = symbols
                    .iter()
                    .map(|&s| {
                        let high = s > threshold;
                        if inverted { !high } else { high }
                    })
                    .collect();
                // ACARS differentially encodes data onto the MSK phase
                // state: a 2400 Hz symbol leaves the bit unchanged and a
                // 1200 Hz symbol flips it.  The frequency slicer gives the
                // tone sequence, so integrate it before searching for
                // SYN/SOH.  Both initial states are tried because the
                // polarity of the first symbol is arbitrary.
                for initial in [false, true] {
                    let bits = msk_tone_bits_to_data(&tone_bits, initial);
                    out.extend(decode_bits(&bits, cfg));
                }
            }
        }
    }

    deduplicate(&mut out);
    out = reassemble(out);
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

/// Convert MSK tone decisions into the differentially encoded data bits.
///
/// `tone_bits` is true for a 2400 Hz symbol (+π/2 relative to the 1800 Hz
/// centre) and false for a 1200 Hz symbol (−π/2).  A 2400 Hz symbol keeps
/// the data bit and a 1200 Hz symbol toggles it, so integrating the tone
/// sequence with `initial` as the starting state recovers the frame bits.
fn msk_tone_bits_to_data(tone_bits: &[bool], initial: bool) -> Vec<bool> {
    let mut out = Vec::with_capacity(tone_bits.len());
    let mut bit = initial;
    for &tone in tone_bits {
        if !tone {
            bit = !bit;
        }
        out.push(bit);
    }
    out
}

/// Mix to baseband, low-pass, and differentiate the phase to recover
/// instantaneous frequency (positive for 2400 Hz, negative for 1200 Hz).
fn instantaneous_frequency(samples: &[f32], sample_rate: f64) -> Vec<f32> {
    let step = 2.0 * std::f64::consts::PI * CENTER_HZ / sample_rate;
    let (sin_step, cos_step) = step.sin_cos();
    // One-pole low-pass at roughly the occupied bandwidth of the two tones.
    let alpha = (2.0 * std::f64::consts::PI * 1600.0 / sample_rate).min(1.0);
    // Difference the phase over a few samples so the ±600 Hz deviation
    // produces a comfortably large angle.
    let lag = ((sample_rate / BAUD / 4.0).round() as usize).max(1);

    let mut lp_re = 0.0f64;
    let mut lp_im = 0.0f64;
    // Only the sample `lag` places back is needed: a tiny ring replaces a
    // full-length history Vec (megabytes per ACARS window).
    let ring_len = lag + 1;
    let mut ring = vec![(0.0f64, 0.0f64); ring_len];
    let mut out = Vec::with_capacity(samples.len());
    // Incremental NCO avoids a sin_cos call per 48 kHz sample.
    let mut sin_p = 0.0f64;
    let mut cos_p = 1.0f64;

    for (k, &x) in samples.iter().enumerate() {
        let re = f64::from(x) * cos_p;
        let im = -f64::from(x) * sin_p;
        lp_re += alpha * (re - lp_re);
        lp_im += alpha * (im - lp_im);
        ring[k % ring_len] = (lp_re, lp_im);
        let read_idx = if k < lag { 0 } else { (k - lag) % ring_len };
        let (pr, pi) = ring[read_idx];
        let (cr, ci) = (lp_re, lp_im);
        let ang = (ci * pr - cr * pi).atan2(cr * pr + ci * pi);
        out.push(ang as f32);

        let next_sin = sin_p * cos_step + cos_p * sin_step;
        let next_cos = cos_p * cos_step - sin_p * sin_step;
        sin_p = next_sin;
        cos_p = next_cos;
        if k & 4095 == 4095 {
            let inv = 1.0 / (sin_p * sin_p + cos_p * cos_p).sqrt().max(1e-30);
            sin_p *= inv;
            cos_p *= inv;
        }
    }
    out
}

/// Bit patterns for a character transmitted LSB-first.
fn char_bits(value: u8) -> Vec<bool> {
    (0..8).map(|i| (value >> i) & 1 != 0).collect()
}

fn syn_bits() -> Vec<bool> {
    char_bits(0x16)
}

fn soh_bits() -> Vec<bool> {
    char_bits(0x01)
}

fn bits_match(window: &[bool], pattern: &[bool]) -> bool {
    window.iter().zip(pattern).all(|(a, b)| a == b)
}

fn decode_bits(bits: &[bool], cfg: &AcarsConfig) -> Vec<AcarsMessage> {
    let syn = syn_bits();
    let soh = soh_bits();
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos + 24 <= bits.len() {
        if !(bits_match(&bits[pos..pos + 8], &syn)
            && bits_match(&bits[pos + 8..pos + 16], &syn)
            && bits_match(&bits[pos + 16..pos + 24], &soh))
        {
            pos += 1;
            continue;
        }

        let start_bit = pos;
        let mut cursor = pos + 24; // first character after SOH
        let mut raw = vec![0x01u8]; // SOH
        let mut parity_errors = 0usize;
        let mut terminated = false;

        while cursor + 8 <= bits.len() && raw.len() < 300 {
            let mut value = 0u8;
            for i in 0..8 {
                if bits[cursor + i] {
                    value |= 1 << i;
                }
            }
            cursor += 8;
            if popcount_u32(u32::from(value)) & 1 == 0 {
                parity_errors += 1;
            }
            raw.push(value);

            let data = value & 0x7F;
            if data == 0x03 || data == 0x17 {
                terminated = true;
                break;
            }
        }

        if !terminated {
            pos += 1;
            continue;
        }

        // Two checksum bytes follow ETX/ETB.
        let mut crc_bytes = Vec::new();
        for _ in 0..2 {
            if cursor + 8 > bits.len() {
                break;
            }
            let mut value = 0u8;
            for i in 0..8 {
                if bits[cursor + i] {
                    value |= 1 << i;
                }
            }
            cursor += 8;
            crc_bytes.push(value);
        }
        if crc_bytes.len() != 2 {
            pos += 1;
            continue;
        }

        // The ACARS CRC covers the on-air bytes after SOH (mode through
        // ETX/ETB, parity bits included) and the two CRC bytes; SOH itself
        // is excluded.
        let mut check = raw[1..].to_vec();
        check.extend_from_slice(&crc_bytes);
        let crc_ok = crc16_acars(&check) == 0;

        if !crc_ok && !cfg.include_invalid {
            pos += 1;
            continue;
        }
        if parity_errors > cfg.max_parity_errors && !cfg.include_invalid {
            pos += 1;
            continue;
        }

        if let Some(message) = parse_message(&raw, &crc_bytes, crc_ok, parity_errors, start_bit) {
            out.push(message);
        }
        pos = cursor.max(pos + 8);
    }
    out
}

fn parse_message(
    raw: &[u8],
    crc_bytes: &[u8],
    crc_ok: bool,
    parity_errors: usize,
    start_bit: usize,
) -> Option<AcarsMessage> {
    // raw[0] is SOH.  Header layout: mode, 7-char address, ACK, 2-char label,
    // block id, then text.
    if raw.len() < 13 {
        return None;
    }
    let data = |b: u8| char::from(b & 0x7F);
    let mode = data(raw[1]);
    let mut address: String = raw[2..9].iter().map(|&b| data(b)).collect();
    address = address.replace('.', "").trim().to_string();
    let ack_raw = raw[9] & 0x7F;
    let ack = if ack_raw == 0x15 {
        '!'
    } else {
        char::from(ack_raw)
    };
    let mut label = String::with_capacity(2);
    label.push(data(raw[10]));
    // 0x7f in the second label position is ACARS shorthand for 'd'
    // (empty/misc label), as decoded by acarsdec.
    let label_second = raw[11] & 0x7F;
    label.push(if label_second == 0x7F {
        'd'
    } else {
        char::from(label_second)
    });
    let block_id = if raw[12] & 0x7F == 0x7F {
        'd'
    } else {
        data(raw[12])
    };

    // Text starts after the block id.  Downlink blocks that carry an STX
    // marker follow it with a four-character message number and a
    // six-character flight ID before the message itself.
    let chars: Vec<u8> = raw
        .iter()
        .skip(13)
        .map(|byte| byte & 0x7F)
        .take_while(|&ch| ch != 0x03 && ch != 0x17)
        .collect();
    let downlink = block_id.is_ascii_digit();
    let (message_number, flight_id, text_start) =
        if downlink && chars.first() == Some(&0x02) && chars.len() >= 11 {
            (
                Some(String::from_utf8_lossy(&chars[1..5]).to_string()),
                Some(String::from_utf8_lossy(&chars[5..11]).to_string()),
                11,
            )
        } else {
            (None, None, 0)
        };
    let text: String = chars[text_start..]
        .iter()
        .filter(|&&ch| ch != 0x02 && ch != 0)
        .map(|&ch| char::from(ch))
        .collect();
    let more_fragments = raw.last().is_some_and(|byte| byte & 0x7F == 0x17);
    let oooi = parse_oooi(&label, &text);

    let mut full = raw.to_vec();
    full.extend_from_slice(crc_bytes);

    Some(AcarsMessage {
        time_s: start_bit as f64 / BAUD,
        mode,
        address,
        ack,
        label,
        block_id,
        downlink,
        message_number,
        flight_id,
        more_fragments,
        reassembled: false,
        fragments: 0,
        station: oooi.station,
        out_time: oooi.out,
        off_time: oooi.off,
        on_time: oooi.on,
        in_time: oooi.in_time,
        eta: oooi.eta,
        text: if more_fragments {
            text
        } else {
            text.trim_end().to_string()
        },
        crc_ok,
        parity_errors,
        raw: full,
    })
}

/// OOOI (out/off/on/in) and ETA fields carried by Q-label messages.
#[derive(Default)]
struct Oooi {
    station: Option<String>,
    out: Option<String>,
    off: Option<String>,
    on: Option<String>,
    in_time: Option<String>,
    eta: Option<String>,
}

fn four(text: &[u8], start: usize) -> Option<String> {
    let slice = text.get(start..start + 4)?;
    Some(String::from_utf8_lossy(slice).trim().to_string())
}

/// Parse the fixed-position OOOI fields used by the common Q labels
/// (acarsdec's `label.c` table).
fn parse_oooi(label: &str, text: &str) -> Oooi {
    let bytes = text.as_bytes();
    if label.len() != 2 || !label.starts_with('Q') {
        return Oooi::default();
    }
    let parsed = (|| {
        let mut oooi = Oooi::default();
        match label.as_bytes()[1] {
            b'1' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 4)?);
                oooi.off = Some(four(bytes, 8)?);
                oooi.on = Some(four(bytes, 12)?);
                oooi.in_time = Some(four(bytes, 16)?);
            }
            b'2' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.eta = Some(four(bytes, 4)?);
            }
            b'A' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 4)?);
            }
            b'B' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.off = Some(four(bytes, 4)?);
            }
            b'C' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.on = Some(four(bytes, 4)?);
            }
            b'D' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.in_time = Some(four(bytes, 4)?);
            }
            b'E' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 4)?);
            }
            b'F' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.off = Some(four(bytes, 4)?);
            }
            b'G' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 4)?);
                oooi.in_time = Some(four(bytes, 8)?);
            }
            b'H' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 4)?);
            }
            b'K' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.on = Some(four(bytes, 4)?);
            }
            b'L' => {
                oooi.in_time = Some(four(bytes, 8)?);
                oooi.station = Some(four(bytes, 13)?);
            }
            b'M' => {
                oooi.station = Some(four(bytes, 8)?);
            }
            b'N' => {
                oooi.eta = Some(four(bytes, 8)?);
            }
            b'P' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 8)?);
            }
            b'Q' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.off = Some(four(bytes, 8)?);
            }
            b'R' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.on = Some(four(bytes, 8)?);
            }
            b'S' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.in_time = Some(four(bytes, 8)?);
            }
            b'T' => {
                oooi.station = Some(four(bytes, 0)?);
                oooi.out = Some(four(bytes, 8)?);
                oooi.in_time = Some(four(bytes, 12)?);
            }
            _ => return None,
        }
        Some(oooi)
    })();
    parsed.unwrap_or_default()
}

fn deduplicate(messages: &mut Vec<AcarsMessage>) {
    messages.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    let mut keep: Vec<AcarsMessage> = Vec::with_capacity(messages.len());
    for msg in messages.drain(..) {
        let duplicate = keep.iter().any(|prev| {
            (prev.time_s - msg.time_s).abs() < 0.05
                && prev.address == msg.address
                && prev.label == msg.label
                && prev.text == msg.text
        });
        if !duplicate {
            keep.push(msg);
        }
    }
    *messages = keep;
}

/// Group identity used to join multi-block messages.
///
/// Downlinks are keyed by address, label and the three-character
/// message-number prefix; uplinks by address and label.  Returns `None` for a
/// downlink whose message number is missing or malformed.
pub fn group_key(message: &AcarsMessage) -> Option<String> {
    if message.downlink {
        message
            .message_number
            .as_deref()
            .filter(|number| number.len() == 4)
            .map(|number| format!("D|{}|{}|{}", message.address, message.label, &number[..3]))
    } else {
        Some(format!("U|{}|{}", message.address, message.label))
    }
}

/// Join consecutive ACARS fragments (ETB-terminated blocks followed by an
/// ETX-terminated final block) into one message.
///
/// Downlink fragments are keyed by address, label and the three-character
/// message-number prefix; their sequence is the message number's last
/// character ('A'..'P').  Uplink fragments are keyed by address and label,
/// with the block ID as the sequence and a wrap after 'Z' (mode 2) or 'W'
/// (other modes).
pub fn reassemble(messages: Vec<AcarsMessage>) -> Vec<AcarsMessage> {
    use std::collections::HashMap;

    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, message) in messages.iter().enumerate() {
        if let Some(key) = group_key(message) {
            groups.entry(key).or_default().push(index);
        }
    }

    let mut consumed = vec![false; messages.len()];
    let mut assembled = Vec::new();

    for indices in groups.values() {
        // Split the group at every block that terminates a message.  Uplink
        // messages share a key by address+label, so multiple independent
        // (possibly multi-block) messages can occur in the same group.
        let mut chains: Vec<Vec<usize>> = Vec::new();
        let mut chain: Vec<usize> = Vec::new();
        for &index in indices {
            chain.push(index);
            if !messages[index].more_fragments {
                chains.push(std::mem::take(&mut chain));
            }
        }
        if !chain.is_empty() {
            // Incomplete trailing chain: keep its fragments unwrapped.
            chains.push(chain);
        }

        for indices in chains {
            if indices.len() < 2 {
                continue;
            }
            let downlink = messages[indices[0]].downlink;
            // Every block but the last must promise a continuation, and the
            // last must end the message.
            if indices[..indices.len() - 1]
                .iter()
                .any(|&index| !messages[index].more_fragments)
                || messages[*indices.last().unwrap()].more_fragments
            {
                continue;
            }

            let wrap: u16 = if downlink {
                16 // 'A'..'P'
            } else if messages[indices[0]].mode == '2' {
                26 // 'A'..'Z'
            } else {
                23 // 'A'..'W'
            };
            let mut sequences = Vec::with_capacity(indices.len());
            let mut valid = true;
            for &index in &indices {
                let sequence = if downlink {
                    messages[index]
                        .message_number
                        .as_deref()
                        .and_then(|number| number.as_bytes().get(3).copied())
                        .filter(|byte| byte.is_ascii_uppercase())
                        .map(|byte| u16::from(byte - b'A'))
                } else if messages[index].block_id.is_ascii_uppercase() {
                    Some(u16::from(messages[index].block_id as u8 - b'A'))
                } else {
                    None
                };
                match sequence {
                    Some(sequence) if sequence < wrap => sequences.push(sequence),
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid || (downlink && sequences.first() != Some(&0)) {
                continue;
            }
            if sequences
                .windows(2)
                .any(|pair| pair[1] != (pair[0] + 1) % wrap)
            {
                continue;
            }
            let first_time = messages[indices[0]].time_s;
            let final_index = *indices.last().unwrap();
            if messages[final_index].time_s - first_time > 300.0 {
                continue;
            }

            let text: String = indices
                .iter()
                .map(|&index| messages[index].text.as_str())
                .collect();
            let mut message = messages[final_index].clone();
            message.text = text;
            message.more_fragments = false;
            message.reassembled = true;
            message.fragments = indices.len();
            assembled.push(message);
            for &index in &indices {
                consumed[index] = true;
            }
        }
    }

    let mut result: Vec<AcarsMessage> = messages
        .into_iter()
        .enumerate()
        .filter(|(index, _)| !consumed[*index])
        .map(|(_, message)| message)
        .collect();
    result.extend(assembled);
    result
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

/// Encode one ACARS character onto the wire: 7 data bits LSB-first plus an
/// odd-parity bit.
pub fn encode_char(ch: u8) -> u8 {
    let data = ch & 0x7F;
    let parity = (popcount_u32(u32::from(data)) & 1) == 0;
    data | if parity { 0x80 } else { 0 }
}

/// Build the on-wire byte sequence for a message, including SYN, SOH, ETX and
/// the CRC-16.  Used by tests and signal generators.
pub fn encode_message(
    mode: u8,
    address: &[u8; 7],
    ack: u8,
    label: &[u8; 2],
    block_id: u8,
    text: &[u8],
) -> Vec<u8> {
    encode_message_with_terminator(mode, address, ack, label, block_id, text, 0x03)
}

/// Like [`encode_message`], but with an explicit terminator byte: ETX (0x03)
/// ends a message, ETB (0x17) promises a continuation.
pub fn encode_message_with_terminator(
    mode: u8,
    address: &[u8; 7],
    ack: u8,
    label: &[u8; 2],
    block_id: u8,
    text: &[u8],
    terminator: u8,
) -> Vec<u8> {
    let mut body = vec![0x01u8]; // SOH
    body.push(mode);
    body.extend_from_slice(address);
    body.push(ack);
    body.extend_from_slice(label);
    body.push(block_id);
    body.extend_from_slice(text);
    body.push(terminator); // ETX or ETB

    // The checksum covers the on-air characters after SOH (mode through
    // ETX/ETB, parity bits included) and is chosen so that the CRC over
    // those characters plus the checksum is zero.
    let onair: Vec<u8> = body[1..].iter().map(|&b| encode_char(b)).collect();
    let crc = crc16_acars(&onair);
    let crc_bytes = [(crc & 0xFF) as u8, (crc >> 8) as u8];

    let mut wire = Vec::new();
    wire.extend_from_slice(&[encode_char(0x16), encode_char(0x16), encode_char(body[0])]);
    wire.extend_from_slice(&onair);
    wire.extend_from_slice(&crc_bytes);
    wire
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_msk(bytes: &[u8], sample_rate: f64) -> Vec<f32> {
        let sps = sample_rate / BAUD;
        let mut phase = 0.0f64;
        let mut out = Vec::new();
        let mut previous = false;
        for &byte in bytes {
            for i in 0..8 {
                let bit = (byte >> i) & 1 != 0;
                // Real ACARS differentially encodes the data bit onto the
                // MSK phase state: 2400 Hz repeats the previous bit and
                // 1200 Hz flips it.
                let freq = if bit == previous { 2400.0 } else { 1200.0 };
                previous = bit;
                let n = sps.round() as usize;
                for _ in 0..n {
                    out.push(phase.cos() as f32);
                    phase += 2.0 * std::f64::consts::PI * freq / sample_rate;
                    if phase >= 2.0 * std::f64::consts::PI {
                        phase -= 2.0 * std::f64::consts::PI;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn parity_encoding() {
        assert_eq!(encode_char(0x16), 0x16);
        assert_eq!(encode_char(0x03), 0x83);
        assert_eq!(encode_char(b'A'), 0xC1);
        for ch in 0..128u8 {
            let wire = encode_char(ch);
            assert_eq!(popcount_u32(u32::from(wire)) & 1, 1);
        }
    }

    #[test]
    fn crc_invariant() {
        let wire = encode_message(b'2', b"N12345.", b'\x15', b"H1", b'1', b"HELLO");
        // SYN+SOH+header/text+ETX+CRC must have a zero CRC residue.
        // SYN SYN SOH then the CRC-covered characters; SOH is excluded.
        assert_eq!(crc16_acars(&wire[3..]), 0);
    }

    #[test]
    fn decode_synthetic_message() {
        let wire = encode_message(b'2', b"N12345.", b'\x15', b"H1", b'1', b"HELLO WORLD");
        let sample_rate = 48_000.0;
        let samples = synth_msk(&wire, sample_rate);
        let cfg = AcarsConfig {
            phases: 12,
            include_invalid: false,
            max_parity_errors: 2,
        };
        let out = decode_acars(&samples, sample_rate, &cfg);
        assert!(!out.is_empty(), "no ACARS message decoded");
        let msg = &out[0];
        assert_eq!(msg.mode, '2');
        assert_eq!(msg.address, "N12345");
        assert_eq!(msg.label, "H1");
        assert!(msg.text.contains("HELLO WORLD"));
        assert!(msg.crc_ok);
        assert_eq!(msg.parity_errors, 0);
    }

    fn decode_wire(wire: &[u8]) -> Vec<AcarsMessage> {
        decode_wires(&[wire.to_vec()])
    }

    fn decode_wires(wires: &[Vec<u8>]) -> Vec<AcarsMessage> {
        let sample_rate = 48_000.0;
        let mut samples = Vec::new();
        for wire in wires {
            samples.extend(synth_msk(wire, sample_rate));
        }
        let cfg = AcarsConfig {
            phases: 12,
            include_invalid: false,
            max_parity_errors: 2,
        };
        decode_acars(&samples, sample_rate, &cfg)
    }

    #[test]
    fn downlink_prefix_is_parsed() {
        let wire = encode_message(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'1',
            b"\x02M01AUA1234HELLO",
        );
        let out = decode_wire(&wire);
        let msg = out
            .iter()
            .find(|m| m.text.contains("HELLO"))
            .expect("downlink not decoded");
        assert!(msg.downlink);
        assert_eq!(msg.message_number.as_deref(), Some("M01A"));
        assert_eq!(msg.flight_id.as_deref(), Some("UA1234"));
        assert!(!msg.more_fragments);
    }

    #[test]
    fn q_label_oooi_fields_are_parsed() {
        let wire = encode_message(
            b'2',
            b"N12345.",
            b'\x15',
            b"Q1",
            b'1',
            b"\x02M01AUA1234KJFK1234124013001400",
        );
        let out = decode_wire(&wire);
        let message = out
            .iter()
            .find(|message| message.station.as_deref() == Some("KJFK"))
            .expect("Q1 OOOI message not decoded");
        assert_eq!(message.out_time.as_deref(), Some("1234"));
        assert_eq!(message.off_time.as_deref(), Some("1240"));
        assert_eq!(message.on_time.as_deref(), Some("1300"));
        assert_eq!(message.in_time.as_deref(), Some("1400"));

        let wire = encode_message(
            b'2',
            b"N12345.",
            b'\x15',
            b"Q2",
            b'1',
            b"\x02M01AUA1234KJFK0930",
        );
        let out = decode_wire(&wire);
        let message = out
            .iter()
            .find(|message| message.eta.as_deref() == Some("0930"))
            .expect("Q2 ETA message not decoded");
        assert_eq!(message.station.as_deref(), Some("KJFK"));
    }

    #[test]
    fn etb_marks_more_fragments() {
        let wire = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'1',
            b"\x02M01AUA1234PART",
            0x17,
        );
        let out = decode_wire(&wire);
        let msg = out
            .iter()
            .find(|m| m.text == "PART")
            .expect("ETB block not decoded");
        assert!(msg.more_fragments);
    }

    #[test]
    fn uplink_block_has_no_flight_prefix() {
        let wire = encode_message(b'2', b"N12345.", b'\x15', b"H1", b'A', b"\x02HELLO");
        let out = decode_wire(&wire);
        let msg = out
            .iter()
            .find(|m| m.text == "HELLO")
            .expect("uplink not decoded");
        assert!(!msg.downlink);
        assert_eq!(msg.message_number, None);
        assert_eq!(msg.flight_id, None);
    }

    #[test]
    fn downlink_fragments_are_reassembled() {
        let first = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'1',
            b"\x02M01AUA1234HELLO ",
            0x17,
        );
        let second = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'2',
            b"\x02M01BUA1234WORLD",
            0x03,
        );
        let out = decode_wires(&[first, second]);
        let message = out
            .iter()
            .find(|message| message.reassembled)
            .expect("downlink fragments not reassembled");
        assert_eq!(message.text, "HELLO WORLD");
        assert_eq!(message.fragments, 2);
        assert!(!message.more_fragments);
        assert!(
            out.iter().all(|message| !message.more_fragments),
            "fragments were left in place"
        );
    }

    #[test]
    fn uplink_fragments_are_reassembled() {
        let first = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'A',
            b"\x02PART1",
            0x17,
        );
        let second = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'B',
            b"\x02PART2",
            0x03,
        );
        let out = decode_wires(&[first, second]);
        let message = out
            .iter()
            .find(|message| message.reassembled)
            .expect("uplink fragments not reassembled");
        assert_eq!(message.text, "PART1PART2");
        assert_eq!(message.fragments, 2);
    }

    #[test]
    fn independent_uplink_messages_in_same_group_reassemble_separately() {
        let messages = [
            (b'A', "ONE1", 0x17u8),
            (b'B', "ONE2", 0x03),
            (b'C', "TWO1", 0x17),
            (b'D', "TWO2", 0x03),
        ];
        let wires: Vec<Vec<u8>> = messages
            .iter()
            .map(|&(block, text, term)| {
                encode_message_with_terminator(
                    b'2',
                    b"N12345.",
                    b'\x15',
                    b"H1",
                    block,
                    &[0x02][..]
                        .iter()
                        .copied()
                        .chain(text.bytes())
                        .collect::<Vec<_>>(),
                    term,
                )
            })
            .collect();
        let out = decode_wires(&wires);
        let mut texts: Vec<(String, usize)> = out
            .iter()
            .filter(|m| m.reassembled)
            .map(|m| (m.text.clone(), m.fragments))
            .collect();
        texts.sort();
        assert_eq!(
            texts,
            vec![("ONE1ONE2".to_string(), 2), ("TWO1TWO2".to_string(), 2)]
        );
    }

    #[test]
    fn a_missing_fragment_prevents_reassembly() {
        let first = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'1',
            b"\x02M01AUA1234HELLO ",
            0x17,
        );
        let third = encode_message_with_terminator(
            b'2',
            b"N12345.",
            b'\x15',
            b"H1",
            b'3',
            b"\x02M01CUA1234WORLD",
            0x03,
        );
        let out = decode_wires(&[first, third]);
        assert!(
            out.iter().all(|message| !message.reassembled),
            "gapped fragments were reassembled"
        );
        assert!(
            out.iter().any(|message| message.more_fragments),
            "fragment flag was lost"
        );
    }

    #[test]
    fn decode_inverted_message() {
        let wire = encode_message(b'2', b"N12345.", b'\x15', b"H1", b'1', b"INV");
        let sample_rate = 48_000.0;
        let mut samples = synth_msk(&wire, sample_rate);
        for s in &mut samples {
            *s = -*s;
        }
        let cfg = AcarsConfig {
            phases: 12,
            include_invalid: false,
            max_parity_errors: 2,
        };
        let out = decode_acars(&samples, sample_rate, &cfg);
        assert!(out.iter().any(|m| m.text.contains("INV")));
    }
}
