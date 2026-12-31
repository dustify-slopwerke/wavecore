//! POCSAG pager decoder (512, 1200 and 2400 baud).
//!
//! POCSAG is a synchronous 2-level FSK paging protocol.  A transmission is a
//! preamble of alternating bits, a 32-bit sync codeword, and then batches of
//! 16 codewords (eight frames of two codewords each), with the sync repeated
//! before every subsequent batch.
//!
//! Each codeword is BCH(31,21) protected with an overall even-parity bit.  The
//! BCH code corrects up to two bit errors per codeword, which is enough to
//! recover typical marginal recordings once the symbol clock is aligned.
//! Address codewords carry an 18-bit address fragment and two function bits;
//! the three remaining address bits come from the frame number inside the
//! batch.  Message codewords carry 20 payload bits each and are concatenated
//! until the next address codeword.
//!
//! The decoder takes discriminator audio (the instantaneous-frequency signal
//! from an FM receiver), not speaker audio.

use serde::Serialize;

use crate::bits::popcount_u32;
use crate::dv::demod::{self, SymbolSlicer};
use crate::dv::fec::{pocsag_bch_correct, pocsag_bch_encode};

/// The 32-bit POCSAG sync codeword.
pub const POCSAG_SYNC: u32 = 0x7CD2_15D8;
/// The standard idle codeword (address 0).
pub const POCSAG_IDLE: u32 = 0x7A89_C197;
/// Minimum BCH-valid codewords for a 16-word batch to be trusted.  Noise
/// passes the radius-2 BCH check on ~26% of random words, so a false sync
/// would otherwise yield phantom tone-only pages; real batches are nearly all
/// valid even at low SNR.
const MIN_VALID_BATCH_WORDS: usize = 10;

/// A POCSAG bit rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum PocsagBaud {
    B512,
    B1200,
    B2400,
}

impl PocsagBaud {
    pub fn baud(self) -> f64 {
        match self {
            PocsagBaud::B512 => 512.0,
            PocsagBaud::B1200 => 1200.0,
            PocsagBaud::B2400 => 2400.0,
        }
    }

    pub fn as_u32(self) -> u32 {
        self.baud() as u32
    }
}

/// POCSAG decoder options.
#[derive(Clone, Debug)]
pub struct PocsagConfig {
    /// Bit rates to try.  Defaults to all three.
    pub bauds: Vec<PocsagBaud>,
    /// Symbol-timing phases per baud.  Eight is a good offline default.
    pub phases: usize,
    /// Maximum bit errors tolerated in the 32-bit sync word.
    pub max_sync_errors: u32,
}

impl Default for PocsagConfig {
    fn default() -> Self {
        Self {
            bauds: vec![PocsagBaud::B512, PocsagBaud::B1200, PocsagBaud::B2400],
            phases: 8,
            max_sync_errors: 2,
        }
    }
}

/// A decoded POCSAG message.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PocsagMessage {
    /// Time from the start of the audio to the address codeword.
    pub time_s: f64,
    pub baud: u32,
    /// 21-bit capcode, including the three bits carried by the frame number.
    pub address: u32,
    /// Two function bits from the address codeword.
    pub function: u8,
    /// Numeric rendering using the standard POCSAG digit alphabet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numeric: Option<String>,
    /// Alphanumeric rendering (7-bit ASCII, LSB-first on air).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alphanumeric: Option<String>,
    /// Concatenated 20-bit message fields, before character interpretation.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub data_bits: Vec<u8>,
    /// Bit errors corrected across the message's codewords.
    pub corrected_errors: usize,
    /// The receiver input polarity was inverted.
    pub inverted: bool,
    /// Address-only page: the receiver is alerted with no message data.
    pub tone_only: bool,
}

/// Decode POCSAG from discriminator audio.
pub fn decode_pocsag(samples: &[f32], sample_rate: f64, cfg: &PocsagConfig) -> Vec<PocsagMessage> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }

    let jobs: Vec<(PocsagBaud, f64)> = cfg
        .bauds
        .iter()
        .flat_map(|&baud| {
            demod::phases(cfg.phases.max(1))
                .into_iter()
                .map(move |phase| (baud, phase))
        })
        .collect();
    let threads = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .min(jobs.len())
        .max(1);

    let mut out = if threads <= 1 {
        decode_pocsag_serial(samples, sample_rate, cfg, &jobs)
    } else {
        // Phases are independent; split them across cores.  Results are
        // merged in job order, so output is deterministic.
        let chunk = jobs.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(chunk)
                .map(|chunk| {
                    scope.spawn(move || decode_pocsag_serial(samples, sample_rate, cfg, chunk))
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("POCSAG decode thread panicked"))
                .collect()
        })
    };

    deduplicate(&mut out);
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

fn decode_pocsag_serial(
    samples: &[f32],
    sample_rate: f64,
    cfg: &PocsagConfig,
    jobs: &[(PocsagBaud, f64)],
) -> Vec<PocsagMessage> {
    let slice = samples;
    let mut out = Vec::new();
    for &(baud, phase) in jobs {
        let slicer = SymbolSlicer::new(sample_rate, baud.baud(), phase);
        let symbols = slicer.symbols(&slice);
        if symbols.len() < 64 {
            continue;
        }
        for inverted in [false, true] {
            let bits = slice_bits(&symbols, inverted);
            let mut decoded = decode_bit_stream(
                &bits,
                baud,
                if inverted { -1.0 } else { 1.0 },
                cfg.max_sync_errors,
            );
            // Timestamp is relative to this phase slice; the phase offset
            // is a fraction of a symbol and below the output resolution.
            for m in &mut decoded {
                m.inverted = inverted;
            }
            out.extend(decoded);
        }
    }
    out
}

fn slice_bits(symbols: &[f32], inverted: bool) -> Vec<u8> {
    // A k-means 2-level fit also removes the DC offset.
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

fn word_at(bits: &[u8], start: usize) -> u32 {
    let mut w = 0u32;
    for i in 0..32 {
        w = (w << 1) | u32::from(bits.get(start + i).copied().unwrap_or(0));
    }
    w
}

fn sync_ok(word: u32, max_errors: u32) -> bool {
    let mut cw = word;
    match pocsag_bch_correct(&mut cw) {
        Some(flips) => flips <= max_errors as u8 && cw == POCSAG_SYNC,
        None => false,
    }
}

fn decode_bit_stream(
    bits: &[u8],
    baud: PocsagBaud,
    polarity: f64,
    max_sync_errors: u32,
) -> Vec<PocsagMessage> {
    let mut out = Vec::new();
    let mut bit_pos = 0usize;

    while bit_pos + 32 <= bits.len() {
        let word = word_at(bits, bit_pos);
        if !sync_ok(word, max_sync_errors) {
            bit_pos += 1;
            continue;
        }

        let sync_time = bit_pos as f64 / baud.baud();
        let mut cursor = bit_pos + 32;
        let mut message = MessageBuilder::new(sync_time, baud, polarity);

        // Decode up to 16 codewords per batch; keep following syncs so a long
        // transmission is stitched together.
        let mut accepted_batches = 0usize;
        loop {
            let batch_start = cursor;
            let available = ((bits.len().saturating_sub(batch_start)) / 32).min(16);
            if available < 4 {
                // Too little of the batch is in this window to validate it.
                break;
            }

            let mut words = [0u32; 16];
            let mut flips = [0usize; 16];
            let mut valid = [false; 16];
            let mut valid_words = 0usize;
            for slot in 0..available {
                let mut cw = word_at(bits, batch_start + slot * 32);
                match pocsag_bch_correct(&mut cw) {
                    Some(count) => {
                        valid_words += 1;
                        valid[slot] = true;
                        flips[slot] = count as usize;
                    }
                    None => {}
                }
                words[slot] = cw;
            }

            // A real batch has almost all 16 codewords BCH-valid; on white
            // noise roughly a quarter of random 32-bit words pass the
            // BCH(31,21) radius-2 check (the code balls cover ~26% of the
            // space).  A sync that turns up in noise is therefore followed by
            // only a handful of "valid" words, whose random address words used
            // to appear as phantom tone-only pages (often with FIX 2).
            // A cut-off batch at the end of a window has fewer slots; demand
            // all/sufficiently many of the available codewords there.
            if valid_words < MIN_VALID_BATCH_WORDS.min(available) {
                break;
            }

            for slot in 0..available {
                if !valid[slot] {
                    // A bad codeword ends the current message but does not
                    // necessarily end the batch.
                    message.flush(&mut out);
                    continue;
                }
                let cw = words[slot];
                let flips = flips[slot];
                let word_start = batch_start + slot * 32;
                let word_time = word_start as f64 / baud.baud();

                if cw == POCSAG_SYNC {
                    continue;
                }
                if cw == POCSAG_IDLE {
                    message.flush(&mut out);
                    continue;
                }

                let flag = cw & 0x8000_0000 != 0;
                if !flag {
                    let data = cw >> 11;
                    let address_fragment = data >> 2;
                    let function = (data & 0x3) as u8;
                    let frame = (slot / 2) as u32;
                    let address = (address_fragment << 3) | frame;

                    message.flush(&mut out);
                    message.start(address, function, word_time);
                    message.corrected_errors += flips;
                } else {
                    message.push_codeword(cw, flips, word_time);
                }
            }
            accepted_batches += 1;
            cursor = batch_start + available * 32;

            // Expect the next sync immediately after the batch.  Messages may
            // continue across a batch boundary, so keep the current builder.
            if cursor + 32 <= bits.len() && sync_ok(word_at(bits, cursor), max_sync_errors) {
                cursor += 32;
                continue;
            }
            break;
        }

        if accepted_batches == 0 {
            // The sync was a noise false positive (or the window ended before
            // a full batch): resume the bit scan just after it.
            message.flush_end_of_input(&mut out);
            bit_pos += 1;
            continue;
        }

        // The input ends while the current message is still open.  That
        // happens when the audio window cuts a transmission short (or a phase
        // hypothesis loses the next batch sync); emitting it would report a
        // truncated page in addition to the complete decode from another
        // window or phase.  Address-only pages are complete as soon as their
        // address codeword is seen.
        message.flush_end_of_input(&mut out);
        bit_pos = cursor.max(bit_pos + 32);
    }

    out
}

struct MessageBuilder {
    time_s: f64,
    baud: PocsagBaud,
    polarity: f64,
    address: Option<u32>,
    function: Option<u8>,
    data_bits: Vec<u8>,
    corrected_errors: usize,
}

impl MessageBuilder {
    fn new(time_s: f64, baud: PocsagBaud, polarity: f64) -> Self {
        Self {
            time_s,
            baud,
            polarity,
            address: None,
            function: None,
            data_bits: Vec::new(),
            corrected_errors: 0,
        }
    }

    fn start(&mut self, address: u32, function: u8, time_s: f64) {
        self.time_s = time_s;
        self.address = Some(address);
        self.function = Some(function);
        self.data_bits.clear();
        self.corrected_errors = 0;
    }

    fn push_codeword(&mut self, cw: u32, flips: usize, _time_s: f64) {
        if self.address.is_none() {
            // Message codewords without a preceding address are the tail of a
            // page that started before the decode window (or a phase variant
            // that missed the first sync).  Inventing address 0 here produces
            // phantom pages full of mid-message fragments; drop them.
            return;
        }
        self.corrected_errors += flips;
        let payload = (cw >> 11) & 0x000F_FFFF;
        for i in (0..20).rev() {
            self.data_bits.push(((payload >> i) & 1) as u8);
        }
    }

    /// End of the input buffer: drop a payload that is still open because the
    /// buffer may have cut the transmission short.  An address-only page is
    /// already complete and is emitted normally.
    fn flush_end_of_input(&mut self, out: &mut Vec<PocsagMessage>) {
        if self.data_bits.is_empty() {
            self.flush(out);
            return;
        }
        self.address = None;
        self.function = None;
        self.data_bits.clear();
        self.corrected_errors = 0;
    }

    fn flush(&mut self, out: &mut Vec<PocsagMessage>) {
        let (Some(address), Some(function)) = (self.address.take(), self.function.take()) else {
            self.data_bits.clear();
            self.corrected_errors = 0;
            return;
        };
        if self.data_bits.is_empty() {
            out.push(PocsagMessage {
                time_s: self.time_s,
                baud: self.baud.as_u32(),
                address,
                function,
                numeric: None,
                alphanumeric: None,
                data_bits: Vec::new(),
                corrected_errors: self.corrected_errors,
                inverted: self.polarity < 0.0,
                tone_only: true,
            });
            self.data_bits.clear();
            self.corrected_errors = 0;
            return;
        }

        let numeric = decode_numeric(&self.data_bits);
        let alphanumeric = decode_alpha(&self.data_bits);

        out.push(PocsagMessage {
            time_s: self.time_s,
            baud: self.baud.as_u32(),
            address,
            function,
            numeric: (!numeric.is_empty()).then_some(numeric),
            alphanumeric: (!alphanumeric.is_empty()).then_some(alphanumeric),
            data_bits: self.data_bits.clone(),
            corrected_errors: self.corrected_errors,
            inverted: self.polarity < 0.0,
            tone_only: false,
        });
        self.data_bits.clear();
        self.corrected_errors = 0;
    }
}

/// POCSAG numeric alphabet.  The order is the one used by established
/// decoders; it is not plain BCD.
const NUMERIC_ALPHABET: [char; 16] = [
    '0', '8', '4', ' ', '2', '.', '6', ']', '1', '9', '5', '-', '3', 'U', '7', '[',
];

fn decode_numeric(bits: &[u8]) -> String {
    let mut out = String::new();
    for chunk in bits.chunks(4) {
        if chunk.len() < 4 {
            break;
        }
        let nibble = (chunk[0] << 3) | (chunk[1] << 2) | (chunk[2] << 1) | chunk[3];
        let ch = NUMERIC_ALPHABET[nibble as usize];
        if ch == ' ' && out.ends_with(' ') {
            continue;
        }
        out.push(ch);
    }
    out.trim().to_string()
}

fn decode_alpha(bits: &[u8]) -> String {
    let mut out = String::new();
    for chunk in bits.chunks(7) {
        if chunk.len() < 7 {
            break;
        }
        let mut ch = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            ch |= bit << i;
        }
        if ch == 0x03 || ch == 0x04 {
            break;
        }
        if ch == 0 || ch == 0x7F {
            continue;
        }
        out.push(ch as char);
    }
    out.trim().to_string()
}

fn deduplicate(messages: &mut Vec<PocsagMessage>) {
    messages.sort_by(|a, b| {
        a.baud
            .cmp(&b.baud)
            .then(a.time_s.total_cmp(&b.time_s))
            .then(a.address.cmp(&b.address))
    });
    let mut keep: Vec<PocsagMessage> = Vec::with_capacity(messages.len());
    for message in messages.drain(..) {
        let mut message = Some(message);
        for prev in keep.iter_mut() {
            let msg = message.as_ref().expect("unmerged message");
            if prev.baud != msg.baud
                || prev.address != msg.address
                || prev.function != msg.function
                || (prev.time_s - msg.time_s).abs() >= 0.12
            {
                continue;
            }
            // Same address and start time from another timing phase: one
            // hypothesis may miss a batch sync (or lose a codeword) and emit
            // a prefix of the message another phase decodes fully.  Keep the
            // longest payload; on equal lengths prefer fewer corrected bits.
            let comparable = is_prefix(&msg.data_bits, &prev.data_bits)
                || is_prefix(&prev.data_bits, &msg.data_bits);
            if !comparable {
                continue;
            }
            let better = msg.data_bits.len() > prev.data_bits.len()
                || (msg.data_bits.len() == prev.data_bits.len()
                    && msg.corrected_errors < prev.corrected_errors);
            if better {
                *prev = message.take().expect("unmerged message");
            } else {
                message = None;
            }
            break;
        }
        if let Some(message) = message {
            keep.push(message);
        }
    }
    *messages = keep;
}

fn is_prefix(prefix: &[u8], full: &[u8]) -> bool {
    prefix.len() <= full.len() && full[..prefix.len()] == *prefix
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests and signal generators; no live transmit support)
// ---------------------------------------------------------------------------

/// Build a POCSAG address codeword. `address` is the 21-bit capcode; its low
/// three bits are carried by the frame number and are not encoded here.
pub fn encode_address_codeword(address_fragment: u32, function: u8) -> u32 {
    let data = ((address_fragment & 0x3_FFFF) << 2) | u32::from(function & 3);
    pocsag_bch_encode(data)
}

/// Build a POCSAG message codeword from 20 payload bits.
pub fn encode_message_codeword(payload: u32) -> u32 {
    let data = 0x10_0000 | (payload & 0xF_FFFF); // flag bit + 20 payload bits
    pocsag_bch_encode(data)
}

/// Assemble a full POCSAG batch (sync plus 16 codewords) as a bit vector.
pub fn batch_bits(words: &[u32; 16]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(32 * 17);
    for i in (0..32).rev() {
        bits.push(((POCSAG_SYNC >> i) & 1) as u8);
    }
    for &w in words {
        for i in (0..32).rev() {
            bits.push(((w >> i) & 1) as u8);
        }
    }
    bits
}

/// Bit-reversal helper used when checking a decoded codeword in tests.
pub fn codeword_popcount(cw: u32) -> u32 {
    popcount_u32(cw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    #[test]
    fn bch_sync_and_idle() {
        assert_eq!(POCSAG_SYNC, 0x7CD2_15D8);
        let mut idle = POCSAG_IDLE;
        assert_eq!(pocsag_bch_correct(&mut idle), Some(0));
    }

    #[test]
    fn address_codeword_roundtrip() {
        let cw = encode_address_codeword(1234, 3);
        let mut c = cw;
        assert_eq!(pocsag_bch_correct(&mut c), Some(0));
        let data = cw >> 11;
        assert_eq!(data >> 2, 1234);
        assert_eq!(data & 3, 3);
    }

    #[test]
    fn address_codeword_corrections_are_counted() {
        let addr = encode_address_codeword(1234, 0) ^ (1 << 20);
        let mut words = [POCSAG_IDLE; 16];
        words[0] = addr;
        let bits = batch_bits(&words);
        let msgs = decode_bit_stream(&bits, PocsagBaud::B1200, 1.0, 2);
        assert_eq!(msgs.len(), 1, "{msgs:?}");
        assert!(msgs[0].tone_only);
        assert_eq!(msgs[0].address, 1234 << 3);
        assert_eq!(msgs[0].corrected_errors, 1);
    }

    #[test]
    fn numeric_decoder_charset() {
        // Nibbles 0x1,0x2,0x3,0x4 -> "8", "4", " ", "2"
        let bits = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0];
        assert_eq!(decode_numeric(&bits), "84 2");
    }

    #[test]
    fn alpha_decoder_lsb_first() {
        // "AB" = 0x41, 0x42, transmitted LSB first.
        let mut bits = Vec::new();
        for ch in [0x41u8, 0x42] {
            for i in 0..7 {
                bits.push((ch >> i) & 1);
            }
        }
        assert_eq!(decode_alpha(&bits), "AB");
    }

    fn synth_pocsag(baud: f64, sample_rate: f64, bits: &[u8]) -> Vec<f32> {
        let sps = sample_rate / baud;
        let mut out = Vec::new();
        for &bit in bits {
            let level = if bit != 0 { 1.0f32 } else { -1.0 };
            let n = sps.round() as usize;
            for _ in 0..n {
                out.push(level);
            }
        }
        out
    }

    #[test]
    fn decode_synthetic_alpha_message() {
        // Address 1234 in frame 0, function 3 (alpha), message "TEST" + ETX.
        let payload_chars: [u8; 5] = [b'T', b'E', b'S', b'T', 0x03];
        let mut payload_bits = Vec::new();
        for ch in payload_chars {
            for i in 0..7 {
                payload_bits.push((ch >> i) & 1);
            }
        }
        while payload_bits.len() % 20 != 0 {
            payload_bits.push(0);
        }
        let mut words = [POCSAG_IDLE; 16];
        // Capcode 1234 has frame bits 2, i.e. it lives in frame 2 (slots 4/5).
        let addr_slot = (1234 & 7) as usize * 2;
        words[addr_slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
        for (i, chunk) in payload_bits.chunks(20).enumerate() {
            let mut v = 0u32;
            for &b in chunk {
                v = (v << 1) | u32::from(b);
            }
            words[addr_slot + 1 + i] = encode_message_codeword(v);
        }

        let mut bits = Vec::new();
        // Preamble.
        for i in 0..64 {
            bits.push((i % 2) as u8);
        }
        bits.extend(batch_bits(&words));

        let sample_rate = 48_000.0;
        let samples = synth_pocsag(baud_of(PocsagBaud::B1200), sample_rate, &bits);
        let cfg = PocsagConfig {
            bauds: vec![PocsagBaud::B1200],
            phases: 8,
            max_sync_errors: 2,
        };
        let out = decode_pocsag(&samples, sample_rate, &cfg);
        assert!(!out.is_empty(), "no message decoded");
        let msg = out
            .iter()
            .find(|m| m.alphanumeric.as_deref().unwrap_or("").contains("TEST"))
            .expect("TEST message not found");
        assert_eq!(msg.address, 1234);
        assert_eq!(msg.function, 3);
        assert_eq!(msg.alphanumeric.as_deref(), Some("TEST"));
    }

    #[test]
    fn message_timestamp_is_address_word_position() {
        let mut words = [POCSAG_IDLE; 16];
        let addr_slot = 4usize; // frame 2
        words[addr_slot] = encode_address_codeword(1234 >> 3, 3);
        words[addr_slot + 1] = encode_message_codeword(0x41424344);
        let bits = batch_bits(&words);
        let msgs = decode_bit_stream(&bits, PocsagBaud::B1200, 1.0, 2);
        assert_eq!(msgs.len(), 1, "{msgs:?}");
        // Sync starts at bit 0; address word starts 32 bits later plus
        // addr_slot codewords of 32 bits.
        let expected = (32 + addr_slot * 32) as f64 / 1200.0;
        assert!(
            (msgs[0].time_s - expected).abs() < 1e-6,
            "time {} expected {expected}",
            msgs[0].time_s
        );
    }

    #[test]
    fn tone_only_page_has_no_message() {
        let mut words = [POCSAG_IDLE; 16];
        let addr_slot = (1234 & 7) as usize * 2;
        words[addr_slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
        let mut bits = Vec::new();
        for i in 0..64 {
            bits.push((i % 2) as u8);
        }
        bits.extend(batch_bits(&words));

        let sample_rate = 48_000.0;
        let samples = synth_pocsag(baud_of(PocsagBaud::B1200), sample_rate, &bits);
        let cfg = PocsagConfig {
            bauds: vec![PocsagBaud::B1200],
            phases: 8,
            max_sync_errors: 2,
        };
        let out = decode_pocsag(&samples, sample_rate, &cfg);
        let message = out
            .iter()
            .find(|message| message.address == 1234)
            .expect("tone-only page not decoded");
        assert!(message.tone_only);
        assert_eq!(message.numeric, None);
        assert_eq!(message.alphanumeric, None);
    }

    #[test]
    fn message_without_address_is_dropped() {
        let mut words = [POCSAG_IDLE; 16];
        let addr_slot = 4usize;
        words[addr_slot] = encode_address_codeword(1234 >> 3, 3);
        words[addr_slot + 1] = encode_message_codeword(0x41424344);
        words[addr_slot + 2] = encode_message_codeword(0x45464748);
        let bits = batch_bits(&words);
        // Start after the sync and address: this is what a decode window or a
        // phase hypothesis that missed the first sync sees.
        let tail = &bits[32 + (addr_slot + 1) * 32..];
        let msgs = decode_bit_stream(tail, PocsagBaud::B1200, -1.0, 2);
        assert!(msgs.is_empty(), "orphan payload emitted: {msgs:?}");
    }

    #[test]
    fn payload_cut_off_at_end_of_input_is_dropped() {
        let mut words = [POCSAG_IDLE; 16];
        let addr_slot = 4usize;
        words[addr_slot] = encode_address_codeword(1234 >> 3, 3);
        words[addr_slot + 1] = encode_message_codeword(0x41424344);
        let bits = batch_bits(&words);
        // Cut the input right after the message codeword, with no idle or
        // next address codeword to terminate it.
        let end = 32 + (addr_slot + 2) * 32;
        let msgs = decode_bit_stream(&bits[..end], PocsagBaud::B1200, 1.0, 2);
        assert!(msgs.is_empty(), "truncated payload emitted: {msgs:?}");
    }

    fn test_message(bits: Vec<u8>, time_s: f64, corrected_errors: usize) -> PocsagMessage {
        PocsagMessage {
            time_s,
            baud: 1200,
            address: 1234,
            function: 3,
            numeric: None,
            alphanumeric: None,
            data_bits: bits,
            corrected_errors,
            inverted: false,
            tone_only: false,
        }
    }

    #[test]
    fn phase_variant_prefixes_keep_longest_payload() {
        let full: Vec<u8> = (0..40).map(|i| ((i * 7 + 3) % 2) as u8).collect();
        let prefix = full[..20].to_vec();
        for (mut list, expected) in [
            (
                vec![
                    test_message(prefix.clone(), 1.0, 1),
                    test_message(full.clone(), 1.0008, 0),
                ],
                full.clone(),
            ),
            (
                vec![
                    test_message(full.clone(), 1.0, 2),
                    test_message(prefix.clone(), 1.0008, 0),
                ],
                full.clone(),
            ),
            (
                vec![
                    test_message(prefix.clone(), 1.0, 0),
                    test_message(full.clone(), 1.0008, 2),
                ],
                full.clone(),
            ),
        ] {
            deduplicate(&mut list);
            assert_eq!(list.len(), 1, "{list:?}");
            assert_eq!(list[0].data_bits, expected);
        }

        // Different (non-prefix) payloads to the same address at nearly the
        // same time are distinct messages and must both survive.
        let mut other = full.clone();
        other[0] ^= 1;
        let mut distinct = vec![test_message(full, 1.0, 0), test_message(other, 1.0008, 0)];
        deduplicate(&mut distinct);
        assert_eq!(distinct.len(), 2);
    }

    #[test]
    fn noise_batch_with_too_few_valid_words_is_rejected() {
        // A false sync in noise passes BCH on only ~26% of random codewords;
        // even if one of them looks like an address, the batch must not emit
        // a phantom tone-only page.
        let mut invalid = 0u32;
        loop {
            let mut cw = invalid;
            if pocsag_bch_correct(&mut cw).is_none() {
                break;
            }
            invalid = invalid.wrapping_add(1);
        }
        let mut words = [invalid; 16];
        words[0] = encode_address_codeword(1234 >> 3, 3);
        let bits = batch_bits(&words);
        let msgs = decode_bit_stream(&bits, PocsagBaud::B1200, 1.0, 2);
        assert!(msgs.is_empty(), "phantom page from sparse batch: {msgs:?}");
    }

    fn baud_of(b: PocsagBaud) -> f64 {
        b.baud()
    }

    #[test]
    fn decode_other_bauds_and_inverted_polarity() {
        for (baud, sample_rate, invert) in [
            (PocsagBaud::B512, 51_200.0, false),
            (PocsagBaud::B2400, 48_000.0, false),
            (PocsagBaud::B1200, 48_000.0, true),
        ] {
            let mut words = [POCSAG_IDLE; 16];
            let addr_slot = (1234 & 7) as usize * 2;
            words[addr_slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
            // "HI" + ETX.
            let mut payload_bits = Vec::new();
            for ch in [b'H', b'I', 0x03u8] {
                for i in 0..7 {
                    payload_bits.push((ch >> i) & 1);
                }
            }
            while payload_bits.len() % 20 != 0 {
                payload_bits.push(0);
            }
            for (i, chunk) in payload_bits.chunks(20).enumerate() {
                let v = chunk.iter().fold(0u32, |acc, &b| (acc << 1) | u32::from(b));
                words[addr_slot + 1 + i] = encode_message_codeword(v);
            }
            let mut bits = Vec::new();
            for i in 0..128 {
                bits.push((i % 2) as u8);
            }
            bits.extend(batch_bits(&words));

            let mut samples = synth_pocsag(baud.baud(), sample_rate, &bits);
            if invert {
                for s in &mut samples {
                    *s = -*s;
                }
            }
            let cfg = PocsagConfig {
                bauds: vec![baud],
                phases: 8,
                max_sync_errors: 2,
            };
            let out = decode_pocsag(&samples, sample_rate, &cfg);
            let message = out
                .iter()
                .find(|m| m.alphanumeric.as_deref() == Some("HI"))
                .unwrap_or_else(|| panic!("{baud:?} invert={invert} message not decoded"));
            assert_eq!(message.address, 1234);
            assert_eq!(message.inverted, invert);
        }
    }

    #[test]
    fn bit_reader_matches_codeword() {
        let words = [POCSAG_SYNC; 16];
        let bits = batch_bits(&words);
        let bytes = crate::bits::pack_bits_msb(&bits.iter().map(|&b| b != 0).collect::<Vec<_>>());
        let mut r = BitReader::new(&bytes, true);
        assert_eq!(r.bits(32), POCSAG_SYNC);
    }
    #[test]
    fn parallel_and_serial_decodes_match() {
        let payload_chars: [u8; 5] = [b'T', b'E', b'S', b'T', 0x03];
        let mut payload_bits = Vec::new();
        for ch in payload_chars {
            for i in 0..7 {
                payload_bits.push((ch >> i) & 1);
            }
        }
        while payload_bits.len() % 20 != 0 {
            payload_bits.push(0);
        }
        let mut words = [POCSAG_IDLE; 16];
        let addr_slot = (1234 & 7) as usize * 2;
        words[addr_slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
        for (i, chunk) in payload_bits.chunks(20).enumerate() {
            let mut v = 0u32;
            for &b in chunk {
                v = (v << 1) | u32::from(b);
            }
            words[addr_slot + 1 + i] = encode_message_codeword(v);
        }
        let mut bits = Vec::new();
        for i in 0..64 {
            bits.push((i % 2) as u8);
        }
        bits.extend(batch_bits(&words));
        let sample_rate = 48_000.0;
        let samples = synth_pocsag(baud_of(PocsagBaud::B1200), sample_rate, &bits);
        let cfg = PocsagConfig {
            bauds: vec![PocsagBaud::B1200],
            phases: 8,
            max_sync_errors: 2,
        };

        let jobs: Vec<(PocsagBaud, f64)> = cfg
            .bauds
            .iter()
            .flat_map(|&baud| {
                demod::phases(cfg.phases)
                    .into_iter()
                    .map(move |phase| (baud, phase))
            })
            .collect();
        let mut serial = decode_pocsag_serial(&samples, sample_rate, &cfg, &jobs);
        deduplicate(&mut serial);
        serial.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        let parallel = decode_pocsag(&samples, sample_rate, &cfg);
        assert_eq!(parallel, serial, "parallel decode changed the result");
        assert!(
            parallel
                .iter()
                .any(|message| message.alphanumeric.as_deref() == Some("TEST")),
            "page not decoded"
        );
    }
}
