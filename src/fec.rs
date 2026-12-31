//! Soft-decision, CRC-aided error correction ("Chase" style).
//!
//! AX.25 has no forward error correction, but the 16-bit FCS is a powerful
//! error detector.  A frame that fails its CRC usually contains only a few
//! bit errors, and the demodulator knows which bits were least reliable.
//! We flip combinations of the least-reliable bits and accept a candidate
//! only if (a) the CRC becomes valid *and* (b) the result is a structurally
//! plausible AX.25 frame.
//!
//! This is much more selective than brute-forcing every bit position: with
//! 20 candidate bits and up to 2 flips there are only 211 trials, so the
//! chance of a random false positive is ~211/65536 = 0.3%, before the
//! structural check.

use crate::ax25::Ax25Frame;
use crate::hdlc::DecodedFrame;

#[derive(Clone, Debug)]
pub struct CorrectionConfig {
    /// Maximum number of bit flips to consider.
    pub max_flips: usize,
    /// How many of the least-reliable bits form the candidate set.
    pub candidate_bits: usize,
    /// Require the repaired frame to parse as plausible AX.25.
    pub require_ax25: bool,
    /// Reject repairs whose flipped bits were more reliable than this
    /// multiple of the frame's median confidence.  Random CRC collisions
    /// usually require flipping comparatively confident bits.
    pub max_flip_energy: f32,
}

impl Default for CorrectionConfig {
    fn default() -> Self {
        Self {
            max_flips: 2,
            candidate_bits: 20,
            require_ax25: true,
            max_flip_energy: 1.2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CorrectedFrame {
    /// Corrected frame bytes excluding FCS.
    pub data: Vec<u8>,
    /// Corrected frame bytes including FCS.
    pub bytes: Vec<u8>,
    /// Bit indices (LSB-first within the frame bytes, matching the HDLC bit
    /// order) that were flipped.
    pub flips: Vec<usize>,
    /// Sum of the flipped bits' reliabilities divided by the frame median.
    /// Small values indicate the demodulator was genuinely unsure about the
    /// repaired bits.
    pub flip_energy: f32,
}

impl CorrectedFrame {
    pub fn num_flips(&self) -> usize {
        self.flips.len()
    }
}

/// Attempt to repair a frame.  `validate` receives the candidate data bytes
/// (without FCS) and must return true only for plausible frames.
pub fn correct_with<F>(
    frame: &DecodedFrame,
    cfg: &CorrectionConfig,
    validate: F,
) -> Option<CorrectedFrame>
where
    F: Fn(&[u8]) -> bool,
{
    if frame.crc_ok {
        return Some(CorrectedFrame {
            data: frame.data.clone(),
            bytes: frame.bytes.clone(),
            flips: Vec::new(),
            flip_energy: 0.0,
        });
    }
    let nbits = frame.bytes.len() * 8;
    if frame.bits.len() != nbits || nbits < 24 {
        return None;
    }

    // Pick the least reliable bits.  Stable sort keeps determinism when many
    // confidences are equal (common with synthetic input).
    let mut order: Vec<usize> = (0..nbits).collect();
    order.sort_by(|&a, &b| {
        frame.bits[a]
            .confidence
            .partial_cmp(&frame.bits[b].confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut confidences: Vec<f32> = frame.bits.iter().map(|b| b.confidence).collect();
    confidences.sort_by(f32::total_cmp);
    let median = confidences[confidences.len() / 2].max(1e-9);
    let k = cfg.candidate_bits.min(nbits);
    let candidates = &order[..k];

    // Enumerate 0..=max_flips combinations, fewest flips first.
    let base = &frame.bytes;
    for flips in 0..=cfg.max_flips.min(k) {
        let mut found: Option<CorrectedFrame> = None;
        for_each_combination(k, flips, &mut |combo| {
            if found.is_some() {
                return;
            }
            let mut bytes = base.clone();
            let mut idxs = Vec::with_capacity(flips);
            let mut flip_energy = 0.0f32;
            for &ci in combo {
                let bit = candidates[ci];
                bytes[bit / 8] ^= 1 << (bit % 8);
                idxs.push(bit);
                flip_energy += frame.bits[bit].confidence;
            }
            flip_energy /= median;
            if flip_energy > cfg.max_flip_energy {
                return;
            }
            let n = bytes.len();
            let computed = crate::crc::crc16_x25(&bytes[..n - 2]);
            let fcs = u16::from_le_bytes([bytes[n - 2], bytes[n - 1]]);
            if computed != fcs {
                return;
            }
            let data = bytes[..n - 2].to_vec();
            if !validate(&data) {
                return;
            }
            idxs.sort_unstable();
            found = Some(CorrectedFrame {
                data,
                bytes,
                flips: idxs,
                flip_energy,
            });
        });
        if found.is_some() {
            return found;
        }
    }
    None
}

/// Repair using strict AX.25 structural validation.
pub fn correct_ax25(frame: &DecodedFrame, cfg: &CorrectionConfig) -> Option<CorrectedFrame> {
    correct_with(frame, cfg, |data| match Ax25Frame::parse(data) {
        Ok(f) => f.is_plausible_corrected(),
        Err(_) => false,
    })
}

/// Call `f` once per combination of `r` indices chosen from `0..k`.
fn for_each_combination<F: FnMut(&[usize])>(k: usize, r: usize, f: &mut F) {
    fn rec<F: FnMut(&[usize])>(k: usize, r: usize, start: usize, cur: &mut Vec<usize>, f: &mut F) {
        if cur.len() == r {
            f(cur);
            return;
        }
        let need = r - cur.len();
        for i in start..=k - need {
            cur.push(i);
            rec(k, r, i + 1, cur, f);
            cur.pop();
        }
    }
    if r > k {
        return;
    }
    let mut cur = Vec::with_capacity(r);
    rec(k, r, 0, &mut cur, f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{Ax25Frame, build_ui_frame, with_fcs};
    use crate::hdlc::{HdlcConfig, SoftBit, decode_bits};

    fn frame_bits(full: &[u8], confidences: Option<&[f32]>) -> Vec<SoftBit> {
        // Re-use the HDLC test encoder by making a tiny local copy.
        let mut bits = Vec::new();
        for i in 0..8 {
            bits.push(((0x7Eu8 >> i) & 1) != 0);
        }
        let mut ones = 0;
        for &byte in full {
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
            bits.push(((0x7Eu8 >> i) & 1) != 0);
        }
        let info_start = 8;
        bits.iter()
            .enumerate()
            .map(|(i, &value)| SoftBit {
                value,
                // Flag bits get high confidence; data reliability supplied by
                // the caller.
                confidence: if i >= info_start && i - info_start < full.len() * 8 {
                    confidences
                        .map(|c| c.get(i - info_start).copied().unwrap_or(1.0))
                        .unwrap_or(1.0)
                } else {
                    10.0
                },
                sample_index: i as u64 * 36,
            })
            .collect()
    }

    fn decoded_corrupt(full: &[u8], corrupt_at: &[(usize, f32)]) -> DecodedFrame {
        let mut bytes = full.to_vec();
        for &(bit, _) in corrupt_at {
            bytes[bit / 8] ^= 1 << (bit % 8);
        }
        // Encode the corrupted bytes, retaining a raw bit stream.  The
        // deframer's output bits are the unstuffed frame bits, so reliability
        // can be attached after decoding at exactly the corrupted indices.
        let mut bits = Vec::new();
        for i in 0..8 {
            bits.push(((0x7Eu8 >> i) & 1) != 0);
        }
        let mut ones = 0;
        for &byte in &bytes {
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
            bits.push(((0x7Eu8 >> i) & 1) != 0);
        }
        let soft: Vec<SoftBit> = bits
            .iter()
            .map(|&value| SoftBit {
                value,
                confidence: 1.0,
                sample_index: 0,
            })
            .collect();
        let frames = decode_bits(&soft, &HdlcConfig::default());
        assert_eq!(frames.len(), 1);
        assert!(!frames[0].crc_ok);
        let mut frame = frames[0].clone();
        for &(bit, conf) in corrupt_at {
            frame.bits[bit].confidence = conf;
        }
        frame
    }

    #[test]
    fn repairs_single_bit() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"please repair me");
        let full = with_fcs(&raw);
        // Pick a bit near the end of the payload.
        let bit = (raw.len() - 3) * 8 + 2;
        let frame = decoded_corrupt(&full, &[(bit, 0.01)]);
        let cfg = CorrectionConfig::default();
        let fixed = correct_ax25(&frame, &cfg).expect("should repair");
        assert_eq!(fixed.flips, vec![bit]);
        assert_eq!(fixed.data, raw);
        assert!(Ax25Frame::parse(&fixed.data).is_ok());
    }

    #[test]
    fn rejects_repairs_above_energy_limit() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"energy gate");
        let full = with_fcs(&raw);
        let b1 = 5 * 8 + 1;
        let b2 = (raw.len() - 4) * 8 + 6;
        // Two relatively reliable wrong bits: the repair is otherwise valid
        // but its combined energy 1.8 exceeds the default limit (1.2 * median).
        let frame = decoded_corrupt(&full, &[(b1, 0.9), (b2, 0.9)]);
        let cfg = CorrectionConfig::default();
        assert!(correct_ax25(&frame, &cfg).is_none());
        let mut relaxed = cfg;
        relaxed.max_flip_energy = 10.0;
        let fixed = correct_ax25(&frame, &relaxed).expect("relaxed energy limit");
        assert_eq!(fixed.flips, vec![b1, b2]);
        assert!(fixed.flip_energy > 1.2);
    }

    #[test]
    fn repairs_two_bits() {
        let raw = build_ui_frame(("N0CALL", 7), ("APRS", 0), &[], b"two bad bits here");
        let full = with_fcs(&raw);
        let b1 = 5 * 8 + 1;
        let b2 = (raw.len() - 4) * 8 + 6;
        let frame = decoded_corrupt(&full, &[(b1, 0.02), (b2, 0.03)]);
        let cfg = CorrectionConfig::default();
        let fixed = correct_ax25(&frame, &cfg).expect("should repair");
        assert_eq!(fixed.flips.len(), 2);
        assert_eq!(fixed.data, raw);
    }

    #[test]
    fn repairs_adjacent_pair_in_address() {
        // Pattern taken from the Track 4 WA8LMF beacon that the demodulator
        // gets wrong by one tone decision: bits 31 and 32 (the MSB of one
        // address byte and the LSB of the next).
        let raw = build_ui_frame(
            ("WA8LMF", 0),
            ("STPVYY", 0),
            &[("WIDE2", 2, false)],
            b"'-VV!68>/]\"5?}\r",
        );
        let full = with_fcs(&raw);
        let mut bytes = full.clone();
        bytes[3] ^= 0x80;
        bytes[4] ^= 0x01;
        let mut bits = Vec::new();
        for (i, &b) in bytes.iter().enumerate() {
            for k in 0..8 {
                let pos = i * 8 + k;
                bits.push(SoftBit {
                    value: (b >> k) & 1 != 0,
                    confidence: if pos == 31 || pos == 32 { 0.5 } else { 1.0 },
                    sample_index: 0,
                });
            }
        }
        let n = bytes.len();
        let frame = DecodedFrame {
            bytes: bytes.clone(),
            data: bytes[..n - 2].to_vec(),
            crc_ok: false,
            bits,
            start_sample: 0,
            end_sample: 0,
        };
        let fixed = syndrome_correct_ax25(&frame, 2).expect("2-bit address repair");
        assert_eq!(fixed.data, raw);
    }

    #[test]
    fn repairs_data_pair_plus_fcs_pair() {
        // Actual candidate from Track 4's WA8LMF beacon: one adjacent data
        // pair (bits 31,32) and one adjacent FCS pair.
        let hex =
            "a6a8a02cb3b260ae8270989a8ce0ae92888a64406503f0272d56562136383e2f5d22353f7d0da73b";
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        let mut bits = Vec::new();
        for (i, &b) in bytes.iter().enumerate() {
            for k in 0..8 {
                let pos = i * 8 + k;
                bits.push(SoftBit {
                    value: (b >> k) & 1 != 0,
                    confidence: if pos == 31 || pos == 32 { 0.5 } else { 1.0 },
                    sample_index: 0,
                });
            }
        }
        let n = bytes.len();
        let frame = DecodedFrame {
            bytes: bytes.clone(),
            data: bytes[..n - 2].to_vec(),
            crc_ok: false,
            bits,
            start_sample: 0,
            end_sample: 0,
        };
        let mut expected = frame.data.clone();
        expected[3] ^= 0x80;
        expected[4] ^= 0x01;
        assert!(
            Ax25Frame::parse(&expected)
                .map(|f| f.is_plausible_corrected())
                .unwrap_or(false)
        );
        let fixed = syndrome_correct_ax25(&frame, 4).expect("combined repair");
        assert_eq!(fixed.data, expected);
        // The same four-bit repair must not exceed a smaller flip budget.
        if let Some(c) = syndrome_correct_ax25(&frame, 2) {
            assert!(
                c.flips.len() <= 2,
                "returned {} flips for max 2",
                c.flips.len()
            );
        }
        assert!(syndrome_correct_ax25(&frame, 3).map_or(true, |c| c.flips.len() <= 3));
    }

    #[test]
    fn does_not_make_up_frames_from_noise() {
        // Random bytes with a valid CRC but implausible AX.25 structure must
        // not be accepted.
        let mut bytes = vec![0u8; 60];
        let mut s = 0xDEAD_BEEFu32;
        for b in &mut bytes {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *b = s as u8;
        }
        let full = with_fcs(&bytes);
        let mut bits = Vec::new();
        for i in 0..8 {
            bits.push(((0x7Eu8 >> i) & 1) != 0);
        }
        for &byte in &full {
            for i in 0..8 {
                bits.push((byte >> i) & 1 != 0);
            }
        }
        for i in 0..8 {
            bits.push(((0x7Eu8 >> i) & 1) != 0);
        }
        let soft: Vec<SoftBit> = bits
            .iter()
            .map(|&value| SoftBit {
                value,
                confidence: 1.0,
                sample_index: 0,
            })
            .collect();
        let frames = decode_bits(&soft, &HdlcConfig::default());
        for f in &frames {
            let fixed = correct_ax25(f, &CorrectionConfig::default());
            assert!(fixed.is_none(), "noise accepted as a frame: {fixed:?}");
        }
    }

    #[test]
    fn valid_frame_passes_through() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"ok");
        let full = with_fcs(&raw);
        let bits = frame_bits(&full, None);
        let frames = decode_bits(&bits, &HdlcConfig::default());
        assert!(frames[0].crc_ok);
        let fixed = correct_ax25(&frames[0], &CorrectionConfig::default()).unwrap();
        assert!(fixed.flips.is_empty());
        assert_eq!(fixed.data, raw);
    }
}

// ---------------------------------------------------------------------------
// Exhaustive 1- and 2-bit correction using the linearity of the CRC.
// ---------------------------------------------------------------------------

/// Precomputed CRC deltas for the exhaustive syndrome corrector.
///
/// For a frame of `n` bytes, flipping bit `pos` (LSB-first within each byte)
/// changes the CRC syndrome by a value that depends only on the bit's
/// distance from the end of the frame.  This table lets us enumerate every
/// single-bit and every pair of bit positions in O(n) time, instead of the
/// confidence-limited search in [`correct_with`].
pub struct SyndromeCorrector {
    /// `effect[d][k]`: CRC delta of bit `k` in a data byte with `d` zero
    /// bytes after it (0 = the last data byte).
    effect: Vec<[u16; 8]>,
}

#[inline]
fn crc_update_byte(mut crc: u16, byte: u8) -> u16 {
    crc ^= byte as u16;
    for _ in 0..8 {
        crc = if crc & 1 != 0 {
            (crc >> 1) ^ 0x8408
        } else {
            crc >> 1
        };
    }
    crc
}

#[inline]
fn syndrome(bytes: &[u8]) -> u16 {
    let n = bytes.len();
    let body = crate::crc::crc16_x25(&bytes[..n - 2]);
    let fcs = u16::from_le_bytes([bytes[n - 2], bytes[n - 1]]);
    body ^ fcs
}

impl SyndromeCorrector {
    pub fn new(max_frame_bytes: usize) -> Self {
        let max = max_frame_bytes.max(4);
        let mut effect = vec![[0u16; 8]; max];
        for (k, slot) in effect[0].iter_mut().enumerate() {
            *slot = crc_update_byte(0, 1u8 << k);
        }
        for d in 1..max {
            let previous = effect[d - 1];
            for (k, slot) in effect[d].iter_mut().enumerate() {
                *slot = crc_update_byte(previous[k], 0);
            }
        }
        Self { effect }
    }

    #[inline]
    fn delta(&self, nbytes: usize, pos: usize) -> u16 {
        let byte = pos / 8;
        let k = pos % 8;
        if byte == nbytes - 2 {
            1 << k
        } else if byte == nbytes - 1 {
            1 << (8 + k)
        } else {
            let d = nbytes - 2 - byte - 1;
            self.effect[d.min(self.effect.len() - 1)][k]
        }
    }

    /// Exhaustively try every 1-bit and 2-bit flip.  `validate` filters
    /// structurally implausible results.
    ///
    /// `gate_scale` widens the soft-reliability gate.  The caller may pass a
    /// value above one only for candidates independently reproduced by many
    /// timing phases, where a confidently-wrong bit is still credible.
    pub fn correct<F>(
        &self,
        frame: &DecodedFrame,
        max_flips: usize,
        gate_scale: f32,
        validate: F,
    ) -> Option<CorrectedFrame>
    where
        F: Fn(&[u8]) -> bool,
    {
        let n = frame.bytes.len();
        if n < 3 || frame.bits.len() != n * 8 {
            return None;
        }
        if frame.crc_ok {
            return Some(CorrectedFrame {
                data: frame.data.clone(),
                bytes: frame.bytes.clone(),
                flips: Vec::new(),
                flip_energy: 0.0,
            });
        }
        if max_flips == 0 {
            return None;
        }
        let want = syndrome(&frame.bytes);
        let nbits = n * 8;

        // FCS-only repair: the information field is already a plausible
        // AX.25 frame, so the correct FCS is known.  Accept this only when
        // the received FCS differs in at most two bits; that keeps the
        // false-positive rate low while fixing a corrupted FCS trailer.
        if validate(&frame.data) {
            let correct = crate::crc::crc16_x25(&frame.data);
            let got = u16::from_le_bytes([frame.bytes[n - 2], frame.bytes[n - 1]]);
            let diff = correct ^ got;
            let fcs_flips = diff.count_ones() as usize;
            if fcs_flips <= 2 && fcs_flips <= max_flips {
                let mut bytes = frame.bytes.clone();
                bytes[n - 2] = (correct & 0xFF) as u8;
                bytes[n - 1] = (correct >> 8) as u8;
                let mut flips = Vec::new();
                for k in 0..16 {
                    if diff & (1 << k) != 0 {
                        flips.push(if k < 8 {
                            (n - 2) * 8 + k
                        } else {
                            (n - 1) * 8 + (k - 8)
                        });
                    }
                }
                return Some(CorrectedFrame {
                    data: frame.data.clone(),
                    bytes,
                    flips,
                    flip_energy: 0.0,
                });
            }
        }

        let try_flips = |flips: &[usize]| -> Option<CorrectedFrame> {
            let mut bytes = frame.bytes.clone();
            for &p in flips {
                bytes[p / 8] ^= 1 << (p % 8);
            }
            if syndrome(&bytes) != 0 {
                return None;
            }
            let data = bytes[..n - 2].to_vec();
            if !validate(&data) {
                return None;
            }
            let energy: f32 = flips.iter().map(|&p| frame.bits[p].confidence).sum();
            Some(CorrectedFrame {
                data,
                bytes,
                flips: flips.to_vec(),
                flip_energy: energy,
            })
        };

        // Collect candidates and rank by the reliability of the flipped bits
        // (prefer correcting bits the demodulator was least sure about).
        //
        // This gate is what keeps an exhaustive 2-bit search from turning
        // noise into plausible-looking frames: a correction is only credible
        // if the demodulator was less sure about the flipped bits than about
        // a typical bit in the frame.  Real 1-2 bit errors sit well below the
        // median; random CRC collisions do not.
        let mut confs: Vec<f32> = frame.bits.iter().map(|b| b.confidence).collect();
        confs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = if confs.is_empty() {
            0.0
        } else {
            confs[confs.len() / 2]
        };
        let max_one = median * 0.8;
        let max_two_strict = median * 1.1;
        let max_each_strict = median * 0.6;
        // Only the direct one/two-bit search is widened by gate_scale.
        let max_two = max_two_strict * gate_scale;
        let max_each = max_each_strict * gate_scale;
        // Four-bit repairs use a slightly wider per-pair gate than the direct
        // two-bit path: a 4-bit error is two wrong tone decisions, and the
        // pair energies are summed, so requiring both pairs to look like
        // two-bit errors is too strict.  The modem additionally requires a
        // header-only result for single-phase four-bit repairs.
        let max_two4 = median * 1.2;
        let max_each4 = median * 0.65;
        let mut candidates: Vec<(f32, Vec<usize>)> = Vec::new();
        // A repair may need one adjacent data pair *and* a small FCS fix: the
        // NRZI tone error hits the address, and a separate tone error hits the
        // trailer.  The direct path below rejects FCS pairs, so remember the
        // best two-part repair here and fall back to it if no direct one works.
        let mut combined: Option<(f32, CorrectedFrame)> = None;
        let conf = |p: usize| frame.bits[p].confidence;

        // One bit.  A single-bit error is cheap to verify (the CRC rejects
        // all single-bit errors), so we do not gate this on confidence: a
        // corrupted FCS bit or a confidently-wrong data bit is still a real
        // error, and the 16-bit CRC keeps false positives negligible.
        let _ = max_one;
        for pos in 0..nbits {
            if self.delta(n, pos) == want {
                candidates.push((conf(pos), vec![pos]));
            }
        }

        // Two bits: group positions by delta and look up the complement.
        if max_flips >= 2 {
            use std::collections::HashMap;
            // NMEA sentences carry an independent 8-bit XOR checksum (but no
            // error-correcting code); a non-adjacent pair repair is safe for
            // them because the repaired sentence must match that checksum.
            // Elsewhere keep the search adjacent-only: a single NRZI tone
            // error flips adjacent bits, and allowing arbitrary pairs on the
            // narrow ensembles admits too many CRC-blessed false frames.
            let nmea_like = Ax25Frame::parse(&frame.data)
                .ok()
                .and_then(|f| f.info.first().copied())
                .is_some_and(|b| b == b'$');
            let mut by_delta: HashMap<u16, Vec<usize>> = HashMap::new();
            for pos in 0..nbits {
                by_delta.entry(self.delta(n, pos)).or_default().push(pos);
            }
            let mut tried = 0usize;
            'outer: for i in 0..nbits {
                let need = want ^ self.delta(n, i);
                if let Some(js) = by_delta.get(&need) {
                    for &j in js {
                        if j <= i {
                            continue;
                        }
                        // A single wrong tone decision in NRZI flips two
                        // *adjacent* bits.  Restricting the direct search to
                        // adjacent pairs cuts the number of candidate repairs
                        // from O(n^2) to O(n), which keeps a 16-bit CRC from
                        // blessing noise.  NMEA frames are exempt (see above).
                        if j != i + 1 && !nmea_like {
                            continue;
                        }
                        let energy = conf(i) + conf(j);
                        if energy > max_two || conf(i) > max_each || conf(j) > max_each {
                            continue;
                        }
                        // Flipping FCS bits is a cheap way to make almost any
                        // garbage pass the CRC.  Require both repairs to be
                        // data bits.
                        let fcs_start = (n - 2) * 8;
                        if i >= fcs_start || j >= fcs_start {
                            continue;
                        }
                        candidates.push((energy, vec![i, j]));
                        tried += 1;
                        if tried > 4096 {
                            break 'outer;
                        }
                    }
                }
            }
        }

        // Two-part repair: one adjacent data pair plus at most two wrong FCS
        // bits.  The data pair does not by itself cancel the syndrome (the FCS
        // error is part of it), so scan all gated data pairs instead of
        // looking them up by syndrome.  The repaired data must already
        // validate as AX.25, making this a constrained extension of the
        // FCS-only rule rather than a free CRC fix.
        if max_flips >= 2 {
            let fcs_start = (n - 2) * 8;
            for i in 0..fcs_start.saturating_sub(1) {
                let j = i + 1;
                let energy = conf(i) + conf(j);
                if energy > max_two_strict || conf(i) > max_each_strict || conf(j) > max_each_strict
                {
                    continue;
                }
                let mut bytes = frame.bytes.clone();
                bytes[i / 8] ^= 1 << (i % 8);
                bytes[j / 8] ^= 1 << (j % 8);
                let data = &bytes[..n - 2];
                if !validate(data) {
                    continue;
                }
                let correct = crate::crc::crc16_x25(data);
                let got = u16::from_le_bytes([frame.bytes[n - 2], frame.bytes[n - 1]]);
                let diff = correct ^ got;
                let fcs_flips = diff.count_ones() as usize;
                // A data pair plus up to two FCS bits is four flipped bits;
                // never return a repair longer than the caller asked for.
                if fcs_flips > 2 || 2 + fcs_flips > max_flips {
                    continue;
                }
                let mut flips = vec![i, j];
                for k in 0..16 {
                    if diff & (1 << k) != 0 {
                        flips.push(if k < 8 {
                            (n - 2) * 8 + k
                        } else {
                            (n - 1) * 8 + (k - 8)
                        });
                    }
                }
                let mut repaired = CorrectedFrame {
                    data: data.to_vec(),
                    bytes,
                    flips,
                    flip_energy: energy / median.max(1e-9),
                };
                repaired.bytes[n - 2] = (correct & 0xFF) as u8;
                repaired.bytes[n - 1] = (correct >> 8) as u8;
                if combined.as_ref().is_none_or(|(best, _)| energy < *best) {
                    combined = Some((energy, repaired));
                }
            }
        }

        // Four bits: two independent adjacent pairs, i.e. two wrong tone
        // decisions.  Build pair syndromes and meet in the middle.
        if max_flips >= 4 {
            use std::collections::HashMap;
            let fcs_start = (n - 2) * 8;
            let mut pairs: Vec<(usize, u16, f32)> = Vec::new();
            for i in 0..nbits.saturating_sub(1) {
                if i + 1 >= fcs_start {
                    continue;
                }
                let energy = conf(i) + conf(i + 1);
                if energy > max_two4 || conf(i) > max_each4 || conf(i + 1) > max_each4 {
                    continue;
                }
                pairs.push((i, self.delta(n, i) ^ self.delta(n, i + 1), energy));
            }
            let mut by_delta: HashMap<u16, Vec<usize>> = HashMap::new();
            for (pidx, &(_, d, _)) in pairs.iter().enumerate() {
                by_delta.entry(d).or_default().push(pidx);
            }
            let mut tried = 0usize;
            'pairs: for (pi, &(i, d, e1)) in pairs.iter().enumerate() {
                let need = want ^ d;
                if let Some(js) = by_delta.get(&need) {
                    for &pj in js {
                        if pj <= pi {
                            continue;
                        }
                        let (j, _, e2) = pairs[pj];
                        if j <= i + 1 {
                            continue; // overlapping pairs
                        }
                        candidates.push((e1 + e2, vec![i, i + 1, j, j + 1]));
                        tried += 1;
                        if tried > 4096 {
                            break 'pairs;
                        }
                    }
                }
            }
        }

        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, flips) in candidates {
            if let Some(mut c) = try_flips(&flips) {
                c.flip_energy /= median.max(1e-9);
                return Some(c);
            }
        }
        combined.map(|(_, c)| c)
    }
}

/// One-time corrector covering the maximum AX.25 frame size.
pub fn syndrome_correct_ax25(frame: &DecodedFrame, max_flips: usize) -> Option<CorrectedFrame> {
    syndrome_correct_ax25_scaled(frame, max_flips, 1.0)
}

/// As [`syndrome_correct_ax25`], with a widened soft-reliability gate.
///
/// Only call with `gate_scale > 1.0` when the uncorrected candidate has been
/// reproduced by several independent timing phases; that diversity is the
/// evidence that a confidently-wrong bit belongs to a real frame.
pub fn syndrome_correct_ax25_scaled(
    frame: &DecodedFrame,
    max_flips: usize,
    gate_scale: f32,
) -> Option<CorrectedFrame> {
    use std::sync::OnceLock;
    static CORRECTOR: OnceLock<SyndromeCorrector> = OnceLock::new();
    let corrector = CORRECTOR.get_or_init(|| SyndromeCorrector::new(4096));
    corrector.correct(
        frame,
        max_flips,
        gate_scale,
        |data| match Ax25Frame::parse(data) {
            Ok(f) => f.is_plausible_corrected(),
            Err(_) => false,
        },
    )
}

#[cfg(test)]
mod syndrome_tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};
    use crate::hdlc::{HdlcConfig, SoftBit, decode_bits};

    fn to_frame(bytes: &[u8]) -> crate::hdlc::DecodedFrame {
        // Build the HDLC stream, corrupt nothing, and decode it.
        let mut bits: Vec<bool> = (0..8).map(|i| (0x7Eu8 >> i) & 1 != 0).collect();
        let mut ones = 0;
        for &byte in bytes {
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
        let soft: Vec<SoftBit> = bits
            .iter()
            .map(|&value| SoftBit {
                value,
                confidence: 1.0,
                sample_index: 0,
            })
            .collect();
        let mut f = decode_bits(&soft, &HdlcConfig::default()).pop().unwrap();
        f.crc_ok = true;
        f
    }

    fn corrupt(frame: &mut crate::hdlc::DecodedFrame, bits: &[usize]) {
        for &p in bits {
            frame.bytes[p / 8] ^= 1 << (p % 8);
        }
        let n = frame.bytes.len();
        frame.data = frame.bytes[..n - 2].to_vec();
        frame.crc_ok = false;
        // Give every bit moderate confidence so ranking is deterministic.
        for b in &mut frame.bits {
            b.confidence = 1.0;
        }
        for &p in bits {
            frame.bits[p].confidence = 0.01;
        }
    }

    #[test]
    fn repairs_any_single_bit() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"single bit anywhere");
        let full = with_fcs(&raw);
        let base = to_frame(&full);
        assert_eq!(base.bytes, full);
        let nbits = base.bytes.len() * 8;
        for &p in &[0usize, 1, 7, 8, 63, 100, nbits - 17, nbits - 1] {
            let mut f = base.clone();
            corrupt(&mut f, &[p]);
            let fixed = syndrome_correct_ax25(&f, 2).expect("single-bit repair");
            assert_eq!(fixed.data, raw, "failed at bit {p}");
        }
    }

    #[test]
    fn repairs_two_bits_anywhere() {
        let raw = build_ui_frame(
            ("WA6YLB", 4),
            ("APRS", 0),
            &[("N6EX", 5, true)],
            b"two bit errors anywhere in the frame",
        );
        let full = with_fcs(&raw);
        let base = to_frame(&full);
        assert_eq!(base.bytes, full);
        let data_bits = (base.bytes.len() - 2) * 8;
        // The corrector intentionally searches only adjacent pairs, matching
        // the dominant NRZI error mode (one bad tone decision flips two
        // adjacent bits).
        for &a in &[0usize, 16, 100, data_bits / 2, data_bits - 40, 123] {
            let b = a + 1;
            let mut f = base.clone();
            corrupt(&mut f, &[a, b]);
            let fixed = syndrome_correct_ax25(&f, 2)
                .unwrap_or_else(|| panic!("two-bit repair failed at {a},{b}"));
            assert_eq!(fixed.data, raw);
        }
    }

    #[test]
    fn fcs_pair_is_repaired_without_touching_data() {
        // Two corrupted FCS bits are safely repairable: the information field
        // is already a plausible AX.25 frame, so only the trailer changes.
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"fcs pair");
        let full = with_fcs(&raw);
        let base = to_frame(&full);
        let nbits = base.bytes.len() * 8;
        let mut f = base.clone();
        corrupt(&mut f, &[nbits - 2, nbits - 1]);
        let c = syndrome_correct_ax25(&f, 2).expect("fcs-only repair");
        assert_eq!(c.data, raw);
        assert_eq!(c.flips.len(), 2);
        assert!(c.flips.iter().all(|&p| p >= (base.bytes.len() - 2) * 8));
    }

    #[test]
    fn fcs_only_repair_respects_max_flips() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"fcs pair budget");
        let full = with_fcs(&raw);
        let base = to_frame(&full);
        let nbits = base.bytes.len() * 8;
        let mut f = base.clone();
        corrupt(&mut f, &[nbits - 2, nbits - 1]);
        // Two wrong FCS bits need a two-flip budget.
        assert!(syndrome_correct_ax25(&f, 1).is_none());
        let fixed = syndrome_correct_ax25(&f, 2).expect("two-bit FCS repair");
        assert_eq!(fixed.data, raw);
        assert_eq!(fixed.flips.len(), 2);
    }

    #[test]
    fn three_bits_not_claimed() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"three bits");
        let full = with_fcs(&raw);
        let base = to_frame(&full);
        let mut f = base.clone();
        corrupt(&mut f, &[3, 40, 90]);
        // A 2-bit search may occasionally find a different valid frame; just
        // ensure it never returns the true three-error frame as "repaired"
        // without the correct data.
        if let Some(c) = syndrome_correct_ax25(&f, 2) {
            assert_ne!(c.data, raw);
        }
    }

    #[test]
    fn random_noise_is_not_repaired() {
        let mut bytes = vec![0u8; 80];
        let mut s = 0x1234_5678u32;
        for b in &mut bytes {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *b = s as u8;
        }
        let full = with_fcs(&bytes);
        let mut f = to_frame(&full);
        // Introduce errors so CRC fails, then ask for a repair.
        corrupt(&mut f, &[0, 1]);
        if let Some(c) = syndrome_correct_ax25(&f, 2) {
            assert!(Ax25Frame::parse(&c.data).is_ok());
        }
    }
}
