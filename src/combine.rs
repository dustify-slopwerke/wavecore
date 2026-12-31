//! Soft-combining across timing phases and demodulator branches.
//!
//! Every hypothesis in the receiver bank demodulates the same transmission
//! independently.  When no branch produces a CRC-clean frame, the branches
//! usually disagree at *different* bit positions: one branch slips on a weak
//! tone while another gets that bit right but errs elsewhere.  Bit-flip repair
//! only sees one branch at a time, so it has to treat every one of those bits
//! as a candidate.
//!
//! This module aligns the bit streams of branches that decoded the same
//! transmission and adds their signed soft decisions before slicing.  Bits
//! where the branches agree stay confident; bits where they disagree cancel
//! out and become the natural candidates for [`crate::fec`].  Alignment uses
//! the absolute audio sample index carried by every [`SoftBit`], so it is
//! immune to the bit-index shifts caused by different HDLC de-stuffing
//! decisions and by inserted/deleted bytes.

use std::collections::HashMap;

use crate::crc::crc16_x25;
use crate::hdlc::{DecodedFrame, SoftBit};

#[derive(Clone, Debug)]
pub struct CombineConfig {
    /// Nominal bit period in audio samples (sample rate / baud).
    pub bit_period_samples: f64,
    /// Two frames may belong to the same transmission when their first
    /// information bits are at most this many bit periods apart.
    pub start_tolerance_bits: f64,
    /// Absolute length tolerance, in bytes, for frames in one cluster.
    pub max_length_diff_bytes: usize,
    /// Relative length tolerance (fraction of the longer frame).
    pub max_length_diff_ratio: f64,
    /// A cluster needs at least this many frames to be worth combining.
    pub min_frames: usize,
    /// A member bit is matched to a reference bit only when their sample
    /// indices differ by at most this fraction of a bit period.
    pub match_window_bits: f64,
}

impl Default for CombineConfig {
    fn default() -> Self {
        Self {
            bit_period_samples: 36.75,
            start_tolerance_bits: 2.0,
            max_length_diff_bytes: 6,
            max_length_diff_ratio: 0.015,
            min_frames: 2,
            match_window_bits: 0.55,
        }
    }
}

/// Frame plus provenance, as gathered from the hypothesis bank.
#[derive(Clone, Debug)]
pub struct CombineInput {
    pub frame: DecodedFrame,
    pub family: u8,
    pub phase: usize,
    pub hypothesis: String,
}

impl CombineInput {
    fn usable(&self) -> bool {
        let nbits = self.frame.bits.len();
        nbits >= 24 * 8 && nbits % 8 == 0 && self.frame.bytes.len() * 8 == nbits
    }
}

/// Bounds for [`select_inputs`].
#[derive(Clone, Debug)]
pub struct SelectConfig {
    /// Time bucket width, used only to bound memory across a long recording.
    pub bucket_s: f64,
    /// Maximum frames kept per bucket.
    pub bucket_cap: usize,
    /// Frames kept per (family, phase) slot, preferring distinct hypotheses.
    pub per_slot: usize,
}

impl Default for SelectConfig {
    fn default() -> Self {
        Self {
            bucket_s: 0.5,
            bucket_cap: 64,
            per_slot: 3,
        }
    }
}

/// Choose a bounded, diverse subset of failed frames for combining.
///
/// `hits` yields `(frame, family, phase, hypothesis)`.  The caller normally
/// filters out CRC-clean frames first: a transmission that some branch already
/// decoded needs no help.  Frames are bucketed in time so a long recording
/// does not accumulate every failed frame in memory; within a bucket the
/// selector keeps the strongest copy of each hypothesis and up to `per_slot`
/// distinct hypotheses per (family, phase), which is what preserves the
/// error diversity combining relies on.
pub fn select_inputs<'a, I>(hits: I, sample_rate: f64, cfg: &SelectConfig) -> Vec<CombineInput>
where
    I: IntoIterator<Item = (&'a DecodedFrame, u8, usize, &'a str)>,
{
    let bucket_of = |sample: u64| (sample as f64 / (sample_rate * cfg.bucket_s)).floor() as i64;
    let mut buckets: HashMap<i64, Vec<CombineInput>> = HashMap::new();
    for (frame, family, phase, hypothesis) in hits {
        let nbits = frame.bits.len();
        if nbits < 24 * 8 || nbits % 8 != 0 || frame.bytes.len() * 8 != nbits {
            continue;
        }
        let slot = buckets.entry(bucket_of(frame.start_sample)).or_default();
        let key = (family, phase);
        let conf = frame.mean_confidence();
        if let Some(pos) = slot
            .iter()
            .position(|i| (i.family, i.phase) == key && i.hypothesis == hypothesis)
        {
            if conf > slot[pos].frame.mean_confidence() {
                slot[pos] = CombineInput {
                    frame: frame.clone(),
                    family,
                    phase,
                    hypothesis: hypothesis.to_owned(),
                };
            }
            continue;
        }
        let same: Vec<usize> = slot
            .iter()
            .enumerate()
            .filter(|(_, i)| (i.family, i.phase) == key)
            .map(|(j, _)| j)
            .collect();
        if slot.len() >= cfg.bucket_cap {
            continue;
        }
        if same.len() < cfg.per_slot.max(1) {
            slot.push(CombineInput {
                frame: frame.clone(),
                family,
                phase,
                hypothesis: hypothesis.to_owned(),
            });
            continue;
        }
        let weakest = *same
            .iter()
            .min_by(|&&a, &&b| {
                slot[a]
                    .frame
                    .mean_confidence()
                    .partial_cmp(&slot[b].frame.mean_confidence())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if conf > slot[weakest].frame.mean_confidence()
            && same
                .iter()
                .filter(|&&j| j != weakest)
                .all(|&j| slot[j].hypothesis != hypothesis)
        {
            slot[weakest] = CombineInput {
                frame: frame.clone(),
                family,
                phase,
                hypothesis: hypothesis.to_owned(),
            };
        }
    }
    let mut out: Vec<CombineInput> = buckets.into_values().flatten().collect();
    out.sort_by_key(|i| i.frame.start_sample);
    out
}

/// Group frames that plausibly describe one transmission.
///
/// The input is scanned in start-sample order and greedily assigned to the
/// first cluster whose anchor it matches.  An anchor is the earliest-starting
/// member; using a fixed anchor (rather than the cluster mean) keeps the
/// result deterministic and avoids chaining across neighbouring packets.
pub fn cluster_frames(frames: &[CombineInput], cfg: &CombineConfig) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..frames.len()).filter(|&i| frames[i].usable()).collect();
    order.sort_by(|&a, &b| {
        frames[a]
            .frame
            .start_sample
            .cmp(&frames[b].frame.start_sample)
            .then_with(|| frames[a].phase.cmp(&frames[b].phase))
            .then_with(|| frames[a].hypothesis.cmp(&frames[b].hypothesis))
    });

    let start_tol = cfg.start_tolerance_bits * cfg.bit_period_samples;
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut anchor_start: Vec<u64> = Vec::new();
    let mut anchor_len: Vec<usize> = Vec::new();

    'frames: for i in order {
        let f = &frames[i].frame;
        for (ci, members) in clusters.iter().enumerate() {
            let dstart = (f.start_sample as f64 - anchor_start[ci] as f64).abs();
            if dstart > start_tol {
                continue;
            }
            let la = anchor_len[ci];
            let lb = f.bytes.len();
            let diff = la.abs_diff(lb);
            let allowed = cfg
                .max_length_diff_bytes
                .max((cfg.max_length_diff_ratio * la.max(lb) as f64).ceil() as usize);
            if diff > allowed {
                continue;
            }
            // Require genuine temporal overlap: two packets merely close in
            // time must not be merged.
            let span = |len: usize| (len as f64 * 8.0 * cfg.bit_period_samples) as u64;
            let overlap_start = f.start_sample.max(anchor_start[ci]);
            let f_end = f.start_sample + span(lb);
            let anchor_end = anchor_start[ci] + span(la);
            if f_end.min(anchor_end) <= overlap_start {
                continue;
            }
            let _ = members;
            clusters[ci].push(i);
            continue 'frames;
        }
        clusters.push(vec![i]);
        anchor_start.push(f.start_sample);
        anchor_len.push(f.bytes.len());
    }
    clusters
}

/// Median positive spacing between consecutive soft bits, in audio samples.
///
/// De-stuffing removes bits, so a few gaps are two bit periods wide; the
/// median over a whole frame is still the bit period.
fn median_bit_period(frame: &DecodedFrame) -> Option<f64> {
    let mut deltas: Vec<f64> = frame
        .bits
        .windows(2)
        .filter_map(|w| {
            let d = w[1].sample_index as f64 - w[0].sample_index as f64;
            (d > 0.0).then_some(d)
        })
        .collect();
    if deltas.is_empty() {
        return None;
    }
    deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(deltas[deltas.len() / 2])
}

fn median_confidence(frame: &DecodedFrame) -> f32 {
    let mut c: Vec<f32> = frame.bits.iter().map(|b| b.confidence).collect();
    if c.is_empty() {
        return 1.0;
    }
    c.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = c[c.len() / 2];
    if m.is_finite() && m > 0.0 { m } else { 1.0 }
}

/// Choose the frame whose bit grid anchors the combined stream.
///
/// Prefer the most common frame length (a demodulator that dropped or added a
/// byte should not define the grid), then the highest mean confidence.
fn choose_reference(frames: &[&DecodedFrame]) -> Option<usize> {
    use std::collections::HashMap;
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for f in frames {
        *counts.entry(f.bytes.len()).or_default() += 1;
    }
    let mode_len = counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(len, _)| len)?;
    frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f.bytes.len() == mode_len)
        .max_by(|(_, a), (_, b)| {
            a.mean_confidence()
                .partial_cmp(&b.mean_confidence())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
}

/// Combine one cluster of frames into a single soft-decision frame.
///
/// Returns `None` when there is nothing to combine.  The result's `crc_ok`
/// reflects the combined slice; a caller that wants only decoded frames checks
/// it, while diagnostics can inspect near misses.
pub fn combine_frames(frames: &[&DecodedFrame], cfg: &CombineConfig) -> Option<DecodedFrame> {
    let usable: Vec<&DecodedFrame> = frames
        .iter()
        .copied()
        .filter(|f| {
            let n = f.bits.len();
            n >= 24 * 8 && n % 8 == 0 && f.bytes.len() * 8 == n
        })
        .collect();
    if usable.len() < cfg.min_frames.max(1) {
        return None;
    }
    let ref_idx = choose_reference(&usable)?;
    let reference = usable[ref_idx];
    let ref_period = median_bit_period(reference).unwrap_or(cfg.bit_period_samples);

    // Per-member normalisation: confidence units differ between the
    // discriminator and the envelope detectors, so one family must not
    // outvote another merely because its numbers are larger.
    let inv_median: Vec<f32> = usable.iter().map(|f| 1.0 / median_confidence(f)).collect();
    let periods: Vec<f64> = usable
        .iter()
        .map(|f| median_bit_period(f).unwrap_or(ref_period))
        .collect();

    // Track the last matched member bit so each member bit contributes at
    // most once even when its stream is shorter (a dropped byte).
    let mut last_match: Vec<Option<usize>> = vec![None; usable.len()];
    let mut bits: Vec<SoftBit> = Vec::with_capacity(reference.bits.len());

    for rb in &reference.bits {
        let anchor = rb.sample_index as f64;
        let mut sum = {
            let w = (rb.confidence * inv_median[ref_idx]).clamp(0.05, 4.0);
            if rb.value { w } else { -w }
        };
        let ref_value = rb.value;
        for (mi, f) in usable.iter().enumerate() {
            if mi == ref_idx {
                continue;
            }
            let search = f.bits.partition_point(|b| (b.sample_index as f64) < anchor);
            let mut best: Option<(usize, f64)> = None;
            for ki in [search.saturating_sub(1), search] {
                if ki >= f.bits.len() {
                    continue;
                }
                // Already used by an earlier reference position.
                if let Some(last) = last_match[mi] {
                    if ki <= last {
                        continue;
                    }
                }
                let d = (f.bits[ki].sample_index as f64 - anchor).abs();
                if d > cfg.match_window_bits * periods[mi] {
                    continue;
                }
                if best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((ki, d));
                }
            }
            let Some((ki, _)) = best else { continue };
            last_match[mi] = Some(ki);
            let w = (f.bits[ki].confidence * inv_median[mi]).clamp(0.05, 4.0);
            let sign = if f.bits[ki].value { 1.0 } else { -1.0 };
            sum += sign * w;
        }
        let value = if sum > 0.0 {
            true
        } else if sum < 0.0 {
            false
        } else {
            ref_value
        };
        // Confidence is the net vote.  A bit where the branches cancel is
        // exactly the bit the corrector should try first.
        bits.push(SoftBit {
            value,
            confidence: sum.abs().max(1e-3),
            sample_index: rb.sample_index,
        });
    }

    let nbytes = bits.len() / 8;
    if nbytes < 17 {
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
    let data = bytes[..nbytes - 2].to_vec();
    Some(DecodedFrame {
        bytes,
        data,
        crc_ok: computed == fcs,
        bits,
        start_sample: reference.start_sample,
        end_sample: reference.end_sample,
    })
}

/// Convenience wrapper: cluster and combine every cluster with enough
/// members.  Returns the combined frames in cluster order.
pub fn combine_all(inputs: &[CombineInput], cfg: &CombineConfig) -> Vec<DecodedFrame> {
    let mut out = Vec::new();
    for cluster in cluster_frames(inputs, cfg) {
        if cluster.len() < cfg.min_frames.max(1) {
            continue;
        }
        let refs: Vec<&DecodedFrame> = cluster.iter().map(|&i| &inputs[i].frame).collect();
        if let Some(f) = combine_frames(&refs, cfg) {
            out.push(f);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};
    use crate::hdlc::{HdlcConfig, decode_bits};

    fn encode(frame_with_fcs: &[u8]) -> Vec<SoftBit> {
        let bits = crate::hdlc::encode_bits(frame_with_fcs);
        bits.iter()
            .enumerate()
            .map(|(i, &value)| SoftBit {
                value,
                confidence: 1.0,
                sample_index: i as u64 * 36,
            })
            .collect()
    }

    fn decoded_frame() -> DecodedFrame {
        let raw = build_ui_frame(
            ("N0CALL", 7),
            ("APRS", 0),
            &[("WIDE2", 2, false)],
            b">soft combining test payload",
        );
        let full = with_fcs(&raw);
        decode_bits(&encode(&full), &HdlcConfig::default())
            .pop()
            .expect("test frame decodes")
    }

    fn repack(frame: &mut DecodedFrame) {
        let n = frame.bits.len() / 8;
        frame.bytes = vec![0u8; n];
        for (i, b) in frame.bits.iter().enumerate() {
            if b.value {
                frame.bytes[i / 8] |= 1 << (i % 8);
            }
        }
        frame.data = frame.bytes[..n - 2].to_vec();
        let computed = crc16_x25(&frame.bytes[..n - 2]);
        frame.crc_ok = computed == u16::from_le_bytes([frame.bytes[n - 2], frame.bytes[n - 1]]);
    }

    /// Clone the clean frame, flip a few bits and mark them unreliable.
    fn corrupt(clean: &DecodedFrame, flips: &[usize], start_offset: u64) -> DecodedFrame {
        let mut f = clean.clone();
        for &p in flips {
            f.bits[p].value = !f.bits[p].value;
            f.bits[p].confidence = 0.05;
        }
        for (i, b) in f.bits.iter_mut().enumerate() {
            b.sample_index = start_offset + i as u64 * 36;
        }
        f.start_sample = start_offset;
        f.end_sample = start_offset + (f.bits.len() as u64).saturating_sub(1) * 36;
        repack(&mut f);
        assert!(!f.crc_ok, "test corruption should break the FCS");
        f
    }

    #[test]
    fn combines_disjoint_bit_errors() {
        let clean = decoded_frame();
        let variants = [
            corrupt(&clean, &[60, 61, 120], 36),
            corrupt(&clean, &[100, 240], 36),
            corrupt(&clean, &[61, 300, 301], 36),
            corrupt(&clean, &[120, 380], 36),
        ];
        let refs: Vec<&DecodedFrame> = variants.iter().collect();
        let cfg = CombineConfig::default();
        let out = combine_frames(&refs, &cfg).expect("cluster combines");
        assert!(out.crc_ok, "combined frame must pass the FCS");
        assert_eq!(out.bytes, clean.bytes);
        assert_eq!(out.data, clean.data);
    }

    #[test]
    fn consensus_stays_clean_when_one_member_is_heavily_wrong() {
        let clean = decoded_frame();
        let good_a = corrupt(&clean, &[100], 36);
        let good_b = corrupt(&clean, &[300], 36);
        // A member with many corrupt bits contributes little after
        // normalisation but must not drag the consensus away.
        let bad = corrupt(&clean, &(200..224).collect::<Vec<_>>(), 36);
        let refs: Vec<&DecodedFrame> = vec![&good_a, &good_b, &bad];
        let out = combine_frames(&refs, &CombineConfig::default()).unwrap();
        assert!(out.crc_ok);
        assert_eq!(out.bytes, clean.bytes);
    }

    #[test]
    fn tolerates_member_missing_a_byte() {
        let clean = decoded_frame();
        let mut short = corrupt(&clean, &[200], 36);
        // Drop one whole byte's worth of bits (simulating a different
        // de-stuffing decision that lost and re-gained a bit elsewhere).
        short.bits.drain(160..168);
        repack(&mut short);
        let complete = corrupt(&clean, &[400], 36);
        let refs: Vec<&DecodedFrame> = vec![&short, &complete];
        let out = combine_frames(&refs, &CombineConfig::default()).unwrap();
        assert_eq!(out.bytes, clean.bytes);
    }

    #[test]
    fn clusters_by_start_and_length() {
        let clean = decoded_frame();
        let a = corrupt(&clean, &[10], 0);
        let b = corrupt(&clean, &[11], 36); // half a bit later
        let far = corrupt(&clean, &[12], 36 * 2000); // a different packet
        let inputs = vec![
            CombineInput {
                frame: a,
                family: 0,
                phase: 0,
                hypothesis: "a".into(),
            },
            CombineInput {
                frame: b,
                family: 1,
                phase: 1,
                hypothesis: "b".into(),
            },
            CombineInput {
                frame: far,
                family: 1,
                phase: 2,
                hypothesis: "c".into(),
            },
        ];
        let clusters = cluster_frames(&inputs, &CombineConfig::default());
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0], vec![0, 1]);
        assert_eq!(clusters[1], vec![2]);
    }
}
