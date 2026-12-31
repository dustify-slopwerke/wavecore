//! HDLC deframing: flag detection, bit de-stuffing, FCS checking.
//!
//! Input is the NRZI-decoded bit stream (one [`SoftBit`] per bit period),
//! as produced by the AFSK demodulator.  Confidence values are carried
//! through de-stuffing so that the soft-decision corrector can later try
//! flipping only the least reliable bits.

use std::collections::VecDeque;

use crate::ax25::Ax25Frame;
use crate::crc::crc16_x25;
use crate::fx25::Fx25Deframer;
use crate::il2p::Il2pDeframer;

#[derive(Clone, Copy, Debug)]
pub struct SoftBit {
    pub value: bool,
    /// Non-negative reliability, in arbitrary units.  Larger is better.
    pub confidence: f32,
    /// Sample index (at the audio sample rate) of the centre of this bit.
    pub sample_index: u64,
}

impl SoftBit {
    pub fn hard(value: bool) -> Self {
        Self {
            value,
            confidence: 1.0,
            sample_index: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DecodedFrame {
    /// Frame content including the two FCS octets.
    pub bytes: Vec<u8>,
    /// Frame content excluding the FCS octets.
    pub data: Vec<u8>,
    pub crc_ok: bool,
    /// One soft bit per bit in `bytes` (after de-stuffing, including FCS).
    pub bits: Vec<SoftBit>,
    /// Sample index of the first information bit.
    pub start_sample: u64,
    /// Sample index of the last information bit.
    pub end_sample: u64,
}

impl DecodedFrame {
    /// Recompute the CRC after mutating `bytes`.  Used by the corrector.
    pub fn recompute_crc(&mut self) {
        let n = self.bytes.len();
        if n < 3 {
            self.crc_ok = false;
            return;
        }
        let body = &self.bytes[..n - 2];
        let want = u16::from_le_bytes([self.bytes[n - 2], self.bytes[n - 1]]);
        self.crc_ok = crc16_x25(body) == want;
    }

    /// Mean per-bit reliability (arbitrary units, larger is better).
    pub fn mean_confidence(&self) -> f32 {
        if self.bits.is_empty() {
            return 0.0;
        }
        self.bits.iter().map(|b| b.confidence).sum::<f32>() / self.bits.len() as f32
    }

    /// Smallest per-bit reliability in the frame.
    pub fn min_confidence(&self) -> f32 {
        self.bits
            .iter()
            .map(|b| b.confidence)
            .fold(f32::INFINITY, f32::min)
    }

    pub fn fcs(&self) -> u16 {
        let n = self.bytes.len();
        if n < 2 {
            0
        } else {
            u16::from_le_bytes([self.bytes[n - 2], self.bytes[n - 1]])
        }
    }

    pub fn computed_fcs(&self) -> u16 {
        let n = self.bytes.len();
        crc16_x25(&self.bytes[..n.saturating_sub(2)])
    }
}

#[derive(Clone, Debug)]
pub struct HdlcConfig {
    /// Minimum frame length in bytes, including the FCS.  AX.25 with two
    /// addresses and a bare control byte is 17 bytes.
    pub min_bytes: usize,
    /// Maximum frame length in bytes, including the FCS.
    pub max_bytes: usize,
    /// Accept flags with one bit wrong.  Helps on marginal signals; CRC and
    /// AX.25 validation reject the resulting garbage.  Off by default because
    /// it can truncate a frame that is otherwise recoverable.
    pub fuzzy_flags: bool,
    /// Attempt a one-bit insertion/deletion repair when the de-stuffed
    /// content is exactly one bit away from a byte boundary.  This catches
    /// HDLC slips that bit-flip correction cannot express: the deframer would
    /// otherwise discard the candidate because its length is not a multiple
    /// of eight.  On by default; every repaired frame must pass the FCS and
    /// AX.25 plausibility checks, and only low-confidence positions are tried.
    pub indel_repair: bool,
}

impl Default for HdlcConfig {
    fn default() -> Self {
        Self {
            min_bytes: 17,
            max_bytes: 2048,
            fuzzy_flags: false,
            indel_repair: true,
        }
    }
}

/// Streaming HDLC deframer.
#[derive(Clone, Debug)]
pub struct HdlcDeframer {
    cfg: HdlcConfig,
    hist: u16,
    /// Raw (still bit-stuffed) bits starting at the most recent flag's first
    /// bit.  Empty until the first flag is seen.
    since_flag: VecDeque<SoftBit>,
    /// Absolute bit index of the first bit of the most recent flag.
    last_flag_start: Option<u64>,
    /// Absolute bit index of the next bit to arrive.
    bit_index: u64,
    /// Number of frames emitted, success and failure, for diagnostics.
    pub observed_frames: u64,
    fx25: Fx25Deframer,
    fx25_queue: VecDeque<DecodedFrame>,
    il2p: Il2pDeframer,
    il2p_raw_prev: bool,
    il2p_queue: VecDeque<DecodedFrame>,
}

impl HdlcDeframer {
    pub fn new(cfg: HdlcConfig) -> Self {
        Self {
            cfg,
            hist: 0,
            since_flag: VecDeque::new(),
            last_flag_start: None,
            bit_index: 0,
            observed_frames: 0,
            fx25: Fx25Deframer::new(),
            fx25_queue: VecDeque::new(),
            il2p: Il2pDeframer::new(),
            il2p_raw_prev: false,
            il2p_queue: VecDeque::new(),
        }
    }

    pub fn reset(&mut self) {
        self.hist = 0;
        self.since_flag.clear();
        self.last_flag_start = None;
        self.fx25 = Fx25Deframer::new();
        self.fx25_queue.clear();
        self.il2p.reset();
        self.il2p_raw_prev = false;
        self.il2p_queue.clear();
    }

    #[inline]
    fn is_flag(&self) -> bool {
        let exact = self.hist & 0xFF == 0x7E;
        if exact {
            return true;
        }
        if self.cfg.fuzzy_flags {
            (self.hist & 0xFF).count_ones() == 7
        } else {
            false
        }
    }

    /// Feed one NRZI-decoded bit.  Returns a frame when a closing flag is
    /// detected and the buffered content is structurally a frame.
    pub fn push(&mut self, bit: SoftBit) -> Option<DecodedFrame> {
        let idx = self.bit_index;
        self.bit_index += 1;
        if let Some(fx) = self.fx25.push_bit(bit.value, bit.sample_index) {
            let n = fx.bytes.len();
            if n >= 2 {
                let mut bits = Vec::with_capacity(n * 8);
                for (byte_idx, &byte) in fx.bytes.iter().enumerate() {
                    for k in 0..8 {
                        let sample = if n > 0 {
                            fx.start_sample
                                + (fx.end_sample.saturating_sub(fx.start_sample)) * byte_idx as u64
                                    / n as u64
                        } else {
                            fx.start_sample
                        };
                        bits.push(SoftBit {
                            value: ((byte >> k) & 1) != 0,
                            confidence: 1.0,
                            sample_index: sample,
                        });
                    }
                }
                self.fx25_queue.push_back(DecodedFrame {
                    data: fx.bytes[..n - 2].to_vec(),
                    bytes: fx.bytes,
                    crc_ok: true,
                    bits,
                    start_sample: fx.start_sample,
                    end_sample: fx.end_sample,
                });
                self.observed_frames += 1;
            }
        }
        // IL2P does not use NRZI.  The AFSK demodulator hands us NRZI
        // decoded bits, so re-integrate them into the raw tone bit stream
        // (up to a global polarity which the IL2P sync search resolves).
        let raw_bit = if bit.value {
            self.il2p_raw_prev
        } else {
            !self.il2p_raw_prev
        };
        self.il2p_raw_prev = raw_bit;
        if let Some(decoded) = self.il2p.push_bit(raw_bit, bit.sample_index) {
            // IL2P carries its own FEC and reconstructs an AX.25 frame
            // without the FCS.  Append the AX.25 FCS to `bytes` so the
            // DecodedFrame contract (bytes includes FCS, data excludes it)
            // holds for every container.
            let data = decoded.frame;
            let mut bytes = data.clone();
            bytes.extend_from_slice(&crate::crc::crc16_x25(&data).to_le_bytes());
            let n = bytes.len();
            let mut bits = Vec::with_capacity(n * 8);
            for (byte_idx, &byte) in bytes.iter().enumerate() {
                for k in 0..8 {
                    let sample = if n > 0 {
                        decoded.start_sample
                            + (decoded.end_sample.saturating_sub(decoded.start_sample))
                                * byte_idx as u64
                                / n as u64
                    } else {
                        decoded.start_sample
                    };
                    bits.push(SoftBit {
                        value: ((byte >> k) & 1) != 0,
                        confidence: 1.0,
                        sample_index: sample,
                    });
                }
            }
            self.il2p_queue.push_back(DecodedFrame {
                bytes,
                data,
                crc_ok: true,
                bits,
                start_sample: decoded.start_sample,
                end_sample: decoded.end_sample,
            });
            self.observed_frames += 1;
        }
        self.hist = (self.hist << 1) | bit.value as u16;
        self.since_flag.push_back(bit);

        let mut out = None;
        if self.is_flag() {
            let flag_start = idx.saturating_sub(7);
            if let Some(prev_start) = self.last_flag_start {
                // Raw content between the flags.  The opening flag occupies
                // the first 8 bits of the buffer; the closing flag the last 8.
                if self.since_flag.len() >= 16 && prev_start + 8 <= flag_start {
                    let take = self.since_flag.len() - 16;
                    let delta = (flag_start - prev_start) as usize;
                    if delta >= 16 && take == delta - 8 {
                        let raw: Vec<SoftBit> =
                            self.since_flag.iter().skip(8).take(take).copied().collect();
                        out = assemble_frame(&raw, &self.cfg);
                        if out.is_some() {
                            self.observed_frames += 1;
                        }
                    }
                }
            }
            let keep = idx.saturating_sub(flag_start) as usize + 1; // 8
            while self.since_flag.len() > keep {
                self.since_flag.pop_front();
            }
            self.last_flag_start = Some(flag_start);
        } else if self.since_flag.len() > self.cfg.max_bytes * 8 * 2 + 64 {
            // No flag for far too long: abandon this candidate.
            self.since_flag.clear();
            self.last_flag_start = None;
        }

        if let Some(fx_frame) = self.fx25_queue.pop_front() {
            if let Some(hdlc_frame) = out {
                self.fx25_queue.push_back(hdlc_frame);
            }
            return Some(fx_frame);
        }
        if let Some(il2p_frame) = self.il2p_queue.pop_front() {
            if let Some(hdlc_frame) = out {
                self.il2p_queue.push_back(hdlc_frame);
            }
            return Some(il2p_frame);
        }
        out
    }
}

/// Remove bit stuffing, pack into bytes and check the FCS.
fn assemble_frame(raw: &[SoftBit], cfg: &HdlcConfig) -> Option<DecodedFrame> {
    let mut bits: Vec<SoftBit> = Vec::with_capacity(raw.len());
    let mut ones = 0u8;
    for &b in raw {
        if ones == 5 {
            if !b.value {
                // Stuffed zero: discard it.
                ones = 0;
                continue;
            }
            // Six or more ones inside the content is an abort.
            return None;
        }
        bits.push(b);
        if b.value {
            ones += 1;
        } else {
            ones = 0;
        }
    }

    if bits.len() % 8 != 0 {
        if cfg.indel_repair {
            return repair_indel(&bits, cfg);
        }
        return None;
    }
    let nbytes = bits.len() / 8;
    if nbytes < cfg.min_bytes || nbytes > cfg.max_bytes {
        return None;
    }

    let mut bytes = vec![0u8; nbytes];
    for (i, b) in bits.iter().enumerate() {
        if b.value {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }

    let computed = crc16_x25(&bytes[..nbytes - 2]);
    let fcs = u16::from_le_bytes([bytes[nbytes - 2], bytes[nbytes - 1]]);
    let crc_ok = computed == fcs;
    let data = bytes[..nbytes - 2].to_vec();

    Some(DecodedFrame {
        bytes,
        data,
        crc_ok,
        bits,
        start_sample: raw.first().map(|b| b.sample_index).unwrap_or(0),
        end_sample: raw.last().map(|b| b.sample_index).unwrap_or(0),
    })
}

/// Try a one-bit indel repair on de-stuffed content that is one bit away from
/// a byte boundary.
///
/// `rem == 1` means the receiver produced one extra bit; try deleting one of
/// the least reliable bits.  `rem == 7` means it lost a bit; try inserting a
/// 0 or 1 next to a low-confidence position.  An edit is accepted only when
/// the resulting frame passes the FCS *and* AX.25 plausibility checks, and
/// only when the edited position is genuinely unreliable (its confidence is
/// at most 75 % of the frame median).  This last gate is what keeps the
/// ~4N/65536 random-CRC chance from turning noise into packets.
pub fn repair_indel(bits: &[SoftBit], cfg: &HdlcConfig) -> Option<DecodedFrame> {
    let rem = bits.len() % 8;
    if rem != 1 && rem != 7 {
        return None;
    }
    let n = bits.len();
    if n + 1 < cfg.min_bytes * 8 {
        return None;
    }

    let mut confs: Vec<f32> = bits.iter().map(|b| b.confidence).collect();
    confs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = confs[confs.len() / 2].max(1e-9);
    let gate = 0.75 * median;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        bits[a]
            .confidence
            .partial_cmp(&bits[b].confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k = 32.min(n);
    let mut tried: Vec<(usize, bool)> = Vec::new();

    for &p in &order[..k] {
        if rem == 1 {
            if bits[p].confidence > gate {
                continue;
            }
            let mut edited = Vec::with_capacity(n - 1);
            edited.extend_from_slice(&bits[..p]);
            edited.extend_from_slice(&bits[p + 1..]);
            if let Some(f) = frame_from_edited_bits(edited, bits, cfg) {
                return Some(f);
            }
        } else {
            // The lost bit sits before or after the unreliable bit.
            for pos in [p, p + 1] {
                if pos > n {
                    continue;
                }
                let left = if pos > 0 {
                    bits[pos - 1].confidence
                } else {
                    f32::INFINITY
                };
                let right = if pos < n {
                    bits[pos].confidence
                } else {
                    f32::INFINITY
                };
                if left.min(right) > gate {
                    continue;
                }
                for value in [false, true] {
                    if tried.contains(&(pos, value)) {
                        continue;
                    }
                    tried.push((pos, value));
                    let mut edited = Vec::with_capacity(n + 1);
                    edited.extend_from_slice(&bits[..pos]);
                    edited.push(SoftBit {
                        value,
                        confidence: 0.0,
                        sample_index: if pos < n {
                            bits[pos].sample_index
                        } else {
                            bits[n - 1].sample_index
                        },
                    });
                    edited.extend_from_slice(&bits[pos..]);
                    if let Some(f) = frame_from_edited_bits(edited, bits, cfg) {
                        return Some(f);
                    }
                }
            }
        }
    }
    None
}

fn frame_from_edited_bits(
    bits: Vec<SoftBit>,
    original: &[SoftBit],
    cfg: &HdlcConfig,
) -> Option<DecodedFrame> {
    if bits.is_empty() || bits.len() % 8 != 0 {
        return None;
    }
    let nbytes = bits.len() / 8;
    if nbytes < cfg.min_bytes || nbytes > cfg.max_bytes {
        return None;
    }
    let mut bytes = vec![0u8; nbytes];
    for (i, b) in bits.iter().enumerate() {
        if b.value {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }
    let computed = crc16_x25(&bytes[..nbytes - 2]);
    let fcs = u16::from_le_bytes([bytes[nbytes - 2], bytes[nbytes - 1]]);
    if computed != fcs {
        return None;
    }
    let data = bytes[..nbytes - 2].to_vec();
    let parsed = Ax25Frame::parse(&data).ok()?;
    if !parsed.is_plausible_corrected() {
        return None;
    }
    Some(DecodedFrame {
        bytes,
        data,
        crc_ok: true,
        bits,
        start_sample: original.first().map(|b| b.sample_index).unwrap_or(0),
        end_sample: original.last().map(|b| b.sample_index).unwrap_or(0),
    })
}

/// HDLC bit-stuffing encoder (flags, stuffing, LSB-first).  Used by tests,
/// the signal generator and, later, the transmitter.
pub fn encode_bits(frame_with_fcs: &[u8]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(frame_with_fcs.len() * 9 + 32);
    for i in 0..8 {
        bits.push((0x7Eu8 >> i) & 1 != 0);
    }
    let mut ones = 0;
    for &byte in frame_with_fcs {
        for i in 0..8 {
            let b = (byte >> i) & 1 != 0;
            bits.push(b);
            if b {
                ones += 1;
                if ones == 5 {
                    bits.push(false);
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }
    for i in 0..8 {
        bits.push((0x7Eu8 >> i) & 1 != 0);
    }
    bits
}

/// Convenience wrapper for decoding a complete in-memory bit stream.
pub fn decode_bits(bits: &[SoftBit], cfg: &HdlcConfig) -> Vec<DecodedFrame> {
    decode_bits_with_pending(bits, cfg).0
}

/// Decode a complete bit stream and report how many channel bits have been
/// collected since the most recent flag without a closing flag yet.
///
/// Streaming demodulators use the pending count to notice a frame longer than
/// one decode window and replay a larger history buffer around it.
pub fn decode_bits_with_pending(bits: &[SoftBit], cfg: &HdlcConfig) -> (Vec<DecodedFrame>, usize) {
    let mut d = HdlcDeframer::new(cfg.clone());
    let mut out = Vec::new();
    for &b in bits {
        if let Some(f) = d.push(b) {
            out.push(f);
        }
    }
    let pending = if d.last_flag_start.is_some() {
        d.since_flag.len().saturating_sub(8)
    } else {
        0
    };
    (out, pending)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};
    use crate::crc::frame_crc_ok;

    /// HDLC bit-stuffing encoder for tests (and the synthetic modulator).
    pub fn encode_frame_bits(frame_with_fcs: &[u8]) -> Vec<bool> {
        let mut bits = Vec::new();
        // Opening flag, LSB first.
        for i in 0..8 {
            bits.push((0x7Eu8 >> i) & 1 != 0);
        }
        let mut ones = 0;
        for &byte in frame_with_fcs {
            for i in 0..8 {
                let b = (byte >> i) & 1 != 0;
                bits.push(b);
                if b {
                    ones += 1;
                    if ones == 5 {
                        bits.push(false);
                        ones = 0;
                    }
                } else {
                    ones = 0;
                }
            }
        }
        for i in 0..8 {
            bits.push((0x7Eu8 >> i) & 1 != 0);
        }
        bits
    }

    fn bits_to_soft(bits: &[bool]) -> Vec<SoftBit> {
        bits.iter()
            .enumerate()
            .map(|(i, &value)| SoftBit {
                value,
                confidence: 1.0,
                sample_index: i as u64 * 36,
            })
            .collect()
    }

    #[test]
    fn decodes_one_frame() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">hello world");
        let full = with_fcs(&raw);
        let bits = bits_to_soft(&encode_frame_bits(&full));
        let frames = decode_bits(&bits, &HdlcConfig::default());
        assert_eq!(frames.len(), 1);
        assert!(frames[0].crc_ok);
        assert_eq!(frames[0].data, raw);
    }

    #[test]
    fn decodes_back_to_back_frames() {
        let f1 = with_fcs(&build_ui_frame(("A1", 1), ("APRS", 0), &[], b"one"));
        let f2 = with_fcs(&build_ui_frame(("B2", 2), ("APRS", 0), &[], b"two"));
        let mut bits = encode_frame_bits(&f1);
        // Back-to-back flags share a zero: omit the last bit of the first
        // closing flag and append the rest.
        bits.pop();
        bits.extend(encode_frame_bits(&f2));
        let frames = decode_bits(&bits_to_soft(&bits), &HdlcConfig::default());
        assert_eq!(frames.len(), 2, "got {:?}", frames.len());
        assert!(frames.iter().all(|f| f.crc_ok));
        assert_eq!(frames[0].data, f1[..f1.len() - 2].to_vec());
        assert_eq!(frames[1].data, f2[..f2.len() - 2].to_vec());
    }

    #[test]
    fn corruption_is_reported_not_hidden() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"payload");
        let full = with_fcs(&raw);
        let mut bits = encode_frame_bits(&full);
        // Flip a data bit well inside the frame (after flag + a byte).
        bits[20] ^= true;
        let frames = decode_bits(&bits_to_soft(&bits), &HdlcConfig::default());
        assert_eq!(frames.len(), 1);
        assert!(!frames[0].crc_ok);
    }

    #[test]
    fn noise_produces_no_frames() {
        // Deterministic pseudo-random bit stream with plenty of flags.
        let mut state = 0x1234_5678u32;
        let mut bits = Vec::new();
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            bits.push(state & 1 != 0);
        }
        let frames = decode_bits(&bits_to_soft(&bits), &HdlcConfig::default());
        // A long random stream can, by chance, contain a bit pattern with a
        // valid CRC; require that none of them is a plausible frame.  This
        // also exercises the structural validation used by the corrector.
        for f in frames {
            assert!(
                !crate::ax25::Ax25Frame::parse(&f.data)
                    .map(|p| p.is_plausible_corrected())
                    .unwrap_or(false),
                "random stream produced a plausible AX.25 frame"
            );
        }
    }

    #[test]
    fn fcs_helpers_agree() {
        let full = with_fcs(&build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x"));
        assert!(frame_crc_ok(&full));
        let mut f = DecodedFrame {
            bytes: full.clone(),
            data: full[..full.len() - 2].to_vec(),
            crc_ok: true,
            bits: Vec::new(),
            start_sample: 0,
            end_sample: 0,
        };
        assert_eq!(f.fcs(), f.computed_fcs());
        f.bytes[2] ^= 0x10;
        f.recompute_crc();
        assert!(!f.crc_ok);
    }

    #[test]
    fn sample_indices_survive() {
        let full = with_fcs(&build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"sample"));
        let frames = decode_bits(
            &bits_to_soft(&encode_frame_bits(&full)),
            &HdlcConfig::default(),
        );
        assert!(frames[0].start_sample > 0);
        assert!(frames[0].end_sample > frames[0].start_sample);
    }

    #[test]
    fn indel_repair_recovers_extra_and_missing_bits() {
        let raw = build_ui_frame(
            ("N0CALL", 0),
            ("APRS", 0),
            &[],
            b">indel repair test payload",
        );
        let full = with_fcs(&raw);
        let clean = decode_bits(
            &bits_to_soft(&encode_frame_bits(&full)),
            &HdlcConfig::default(),
        )
        .pop()
        .expect("clean frame decodes");
        assert!(clean.crc_ok);
        let cfg = HdlcConfig {
            indel_repair: true,
            ..HdlcConfig::default()
        };
        let p = clean.bits.len() / 2;

        // One extra bit (content length is 1 mod 8): repair deletes it.
        let mut extra = clean.bits.clone();
        extra.insert(
            p,
            SoftBit {
                value: true,
                confidence: 0.01,
                sample_index: clean.bits[p].sample_index,
            },
        );
        assert_eq!(extra.len() % 8, 1);
        let repaired = repair_indel(&extra, &cfg).expect("extra bit repaired");
        assert_eq!(repaired.data, clean.data);

        // One missing bit (content length is 7 mod 8): repair inserts it.
        let mut missing = clean.bits.clone();
        missing.remove(p);
        missing[p].confidence = 0.01;
        assert_eq!(missing.len() % 8, 7);
        let repaired = repair_indel(&missing, &cfg).expect("missing bit repaired");
        assert_eq!(repaired.data, clean.data);
    }
}
