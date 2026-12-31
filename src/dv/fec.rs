//! Forward-error-correction primitives shared by the digital-voice and pager
//! decoders.
//!
//! Everything here is hard-decision: the symbol slicers already collapse each
//! symbol to a level, and the tested code paths are more than adequate for
//! clean or mildly noisy discriminator audio.  The primitives are deliberately
//! independent of any one protocol so they can be unit-tested in isolation.

use std::sync::OnceLock;

use crate::bits::popcount_u32;

// ---------------------------------------------------------------------------
// Convolutional code: rate 1/2, K=5
// ---------------------------------------------------------------------------

/// Generic hard-decision Viterbi decoder for the rate-1/2, constraint-length-5
/// code used by M17, System Fusion and D-STAR.
///
/// `g1` and `g2` are the generator polynomials in LSB-first form: bit 0 is the
/// current input, bit 1 the previous input, and so on.  The usual pair is
/// `0x19` (1 + D³ + D⁴) and `0x17` (1 + D + D² + D⁴).
///
/// The encoder is assumed to start in the all-zero state and to be flushed
/// with zero bits.  Returns the decoded information bits, truncated to
/// `info_len`.
pub fn viterbi_k5(bits: &[bool], info_len: usize, g1: u32, g2: u32) -> Vec<bool> {
    const STATES: usize = 16;

    // Number of input (encoder) bits represented by the received stream.
    let steps = bits.len() / 2;
    if steps == 0 || info_len == 0 {
        return Vec::new();
    }

    let mut metrics = [0u32; STATES];
    // decisions[step] is a 16-bit mask: bit ns set means the upper predecessor
    // (old d4 == 0) was chosen for next state `ns`.
    let mut decisions = vec![0u16; steps];

    for step in 0..steps {
        let r0 = bits[2 * step];
        let r1 = bits[2 * step + 1];
        let mut next_metrics = [u32::MAX; STATES];
        let mut mask = 0u16;

        for ns in 0..STATES {
            let d = ((ns >> 3) & 1) as u32;
            let low = ((ns & 0x7) << 1) as u32;

            let mut best = u32::MAX;
            let mut best_upper = false;

            for upper in [true, false] {
                let ps = (low | if upper { 0 } else { 1 }) as usize;
                if metrics[ps] == u32::MAX {
                    continue;
                }
                let state = ps as u32;
                let d1 = (state >> 3) & 1;
                let d2 = (state >> 2) & 1;
                let d3 = (state >> 1) & 1;
                let d4 = state & 1;

                let o1 =
                    (d ^ ((g1 >> 1) & 1 & d1) ^ ((g1 >> 3) & 1 & d3) ^ ((g1 >> 4) & 1 & d4)) & 1;
                let o2 =
                    (d ^ ((g2 >> 1) & 1 & d1) ^ ((g2 >> 2) & 1 & d2) ^ ((g2 >> 4) & 1 & d4)) & 1;

                let bm = u32::from(o1 != u32::from(r0)) + u32::from(o2 != u32::from(r1));
                let cost = metrics[ps].saturating_add(bm);
                if cost < best {
                    best = cost;
                    best_upper = upper;
                }
            }

            next_metrics[ns] = best;
            if best_upper {
                mask |= 1 << ns;
            }
        }

        decisions[step] = mask;
        metrics = next_metrics;
    }

    // Trace back from the zero state (the encoder was flushed).
    let mut state = 0usize;
    let mut out = vec![false; steps];
    for step in (0..steps).rev() {
        let bit = (state >> 3) & 1 != 0;
        out[step] = bit;
        let upper = (decisions[step] >> state) & 1 != 0;
        let low = (state & 0x7) << 1;
        state = low | if upper { 0 } else { 1 };
    }

    out.truncate(info_len);
    out
}

/// Viterbi decoder with erasures, for punctured codes.
///
/// `None` entries mark punctured positions: they contribute nothing to the
/// branch metric, so the decoder chooses the path using only the transmitted
/// bits.  This is what makes M17's rate-3/4 and rate-7/8 puncturing usable
/// with hard decisions.
pub fn viterbi_k5_erasures(bits: &[Option<bool>], info_len: usize, g1: u32, g2: u32) -> Vec<bool> {
    const STATES: usize = 16;

    let steps = bits.len() / 2;
    if steps == 0 || info_len == 0 {
        return Vec::new();
    }

    let mut metrics = [0u32; STATES];
    let mut decisions = vec![0u16; steps];

    for step in 0..steps {
        let r0 = bits[2 * step];
        let r1 = bits[2 * step + 1];
        let mut next = [u32::MAX; STATES];
        let mut mask = 0u16;

        for ns in 0..STATES {
            let d = ((ns >> 3) & 1) as u32;
            let low = ((ns & 0x7) << 1) as u32;
            let mut best = u32::MAX;
            let mut best_upper = false;

            for upper in [true, false] {
                let ps = (low | if upper { 0 } else { 1 }) as usize;
                if metrics[ps] == u32::MAX {
                    continue;
                }
                let state = ps as u32;
                let d1 = (state >> 3) & 1;
                let d2 = (state >> 2) & 1;
                let d3 = (state >> 1) & 1;
                let d4 = state & 1;
                let o1 =
                    (d ^ ((g1 >> 1) & 1 & d1) ^ ((g1 >> 3) & 1 & d3) ^ ((g1 >> 4) & 1 & d4)) & 1;
                let o2 =
                    (d ^ ((g2 >> 1) & 1 & d1) ^ ((g2 >> 2) & 1 & d2) ^ ((g2 >> 4) & 1 & d4)) & 1;
                let bm = match (r0, r1) {
                    (Some(r0), Some(r1)) => {
                        u32::from(o1 != u32::from(r0)) + u32::from(o2 != u32::from(r1))
                    }
                    (Some(r0), None) => u32::from(o1 != u32::from(r0)),
                    (None, Some(r1)) => u32::from(o2 != u32::from(r1)),
                    (None, None) => 0,
                };
                let cost = metrics[ps].saturating_add(bm);
                if cost < best {
                    best = cost;
                    best_upper = upper;
                }
            }
            next[ns] = best;
            if best_upper {
                mask |= 1 << ns;
            }
        }
        decisions[step] = mask;
        metrics = next;
    }

    let mut state = 0usize;
    let mut out = vec![false; steps];
    for step in (0..steps).rev() {
        let bit = (state >> 3) & 1 != 0;
        out[step] = bit;
        let upper = (decisions[step] >> state) & 1 != 0;
        state = ((state & 0x7) << 1) | if upper { 0 } else { 1 };
    }
    out.truncate(info_len);
    out
}

/// Generic hard-decision Viterbi decoder for a rate-1/2, 4-state (K=3)
/// convolutional code.  D-STAR's header uses `g1 = 0x07` (1 + D + D²) and
/// `g2 = 0x05` (1 + D²).
pub fn viterbi_k3(bits: &[bool], info_len: usize, g1: u32, g2: u32) -> Vec<bool> {
    const STATES: usize = 4;
    let steps = bits.len() / 2;
    if steps == 0 || info_len == 0 {
        return Vec::new();
    }

    let mut metrics = [0u32; STATES];
    let mut decisions = vec![0u8; steps];

    for step in 0..steps {
        let r0 = bits[2 * step];
        let r1 = bits[2 * step + 1];
        let mut next = [u32::MAX; STATES];
        let mut mask = 0u8;

        for ns in 0..STATES {
            let d = (ns & 1) as u32; // input bit
            let prev1 = ((ns >> 1) & 1) as u32;
            let mut best = u32::MAX;
            let mut best_upper = false;

            for upper in [true, false] {
                let prev2 = if upper { 0 } else { 1 };
                let ps = ((prev2 << 1) | prev1) as usize;
                let o1 = (d & (g1 & 1)) ^ (prev1 & ((g1 >> 1) & 1)) ^ (prev2 & ((g1 >> 2) & 1));
                let o2 = (d & (g2 & 1)) ^ (prev1 & ((g2 >> 1) & 1)) ^ (prev2 & ((g2 >> 2) & 1));
                let bm = u32::from(o1 != u32::from(r0)) + u32::from(o2 != u32::from(r1));
                let cost = metrics[ps].saturating_add(bm);
                if cost < best {
                    best = cost;
                    best_upper = upper;
                }
            }
            next[ns] = best;
            if best_upper {
                mask |= 1 << ns;
            }
        }
        decisions[step] = mask;
        metrics = next;
    }

    let mut state = 0usize;
    let mut out = vec![false; steps];
    for step in (0..steps).rev() {
        let bit = state & 1 != 0;
        out[step] = bit;
        let upper = (decisions[step] >> state) & 1 != 0;
        let prev1 = (state >> 1) & 1;
        state = ((if upper { 0 } else { 1 }) << 1) | prev1;
    }
    out.truncate(info_len);
    out
}

// ---------------------------------------------------------------------------
// Extended Golay (24,12)
// ---------------------------------------------------------------------------

/// Generator polynomial for the extended Golay code, x¹¹ + x¹⁰ + x⁶ + x⁵ +
/// x⁴ + x² + 1.
const GOLAY_POLY: u32 = 0xC75;

/// Encode 12 data bits into a systematic extended Golay(24,12) codeword:
/// data in bits 23..12, check bits in 11..1, even parity in bit 0.
pub fn golay24_encode(data: u32) -> u32 {
    let data = data & 0xFFF;
    let mut rem = data << 11;
    for bit in (11..23).rev() {
        if rem & (1 << bit) != 0 {
            rem ^= GOLAY_POLY << (bit - 11);
        }
    }
    let check = rem & 0x7FF;
    let mut cw = (data << 12) | (check << 1);
    if popcount_u32(cw) & 1 != 0 {
        cw |= 1;
    }
    cw
}

/// Low 12 bits of each systematic generator basis word (data bit i set),
/// used both for the parity-check syndrome and its inverse.
fn golay_basis_low() -> &'static [u32; 12] {
    static BASIS: OnceLock<[u32; 12]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let mut basis = [0u32; 12];
        for (i, slot) in basis.iter_mut().enumerate() {
            *slot = golay24_encode(1u32 << i) & 0xFFF;
        }
        basis
    })
}

#[inline]
fn golay_expected_low(data: u32) -> u32 {
    let basis = golay_basis_low();
    let mut low = 0u32;
    for (i, &b) in basis.iter().enumerate() {
        if data >> i & 1 != 0 {
            low ^= b;
        }
    }
    low
}

/// Syndrome (12 bits) of an arbitrary 24-bit word.
#[inline]
fn golay_syndrome(word: u32) -> u32 {
    let data = (word >> 12) & 0xFFF;
    ((word & 0xFFF) ^ golay_expected_low(data)) & 0xFFF
}

/// Map each correctable syndrome to its unique error pattern and weight.
/// Extended Golay has minimum distance 8, so all error patterns of weight
/// <= 3 have distinct syndromes.
fn golay_syndrome_table() -> &'static [(u32, u8); 4096] {
    static TABLE: OnceLock<Box<[(u32, u8); 4096]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([(0u32, 0xFFu8); 4096]);
        table[0] = (0, 0);
        for i in 0..24 {
            let e = 1u32 << i;
            table[golay_syndrome(e) as usize] = (e, 1);
        }
        for i in 0..24 {
            for j in (i + 1)..24 {
                let e = (1u32 << i) | (1u32 << j);
                table[golay_syndrome(e) as usize] = (e, 2);
            }
        }
        for i in 0..24 {
            for j in (i + 1)..24 {
                for k in (j + 1)..24 {
                    let e = (1u32 << i) | (1u32 << j) | (1u32 << k);
                    table[golay_syndrome(e) as usize] = (e, 3);
                }
            }
        }
        table
    })
}

/// Decode an extended Golay(24,12) codeword, correcting up to three bit
/// errors.  Returns the 12 data bits and the number of corrections, or `None`
/// when the word is uncorrectable.
pub fn golay24_decode(codeword: u32) -> Option<(u32, u8)> {
    let word = codeword & 0xFF_FFFF;
    let syndrome = golay_syndrome(word);
    if syndrome == 0 {
        return Some(((word >> 12) & 0xFFF, 0));
    }
    let &(error, weight) = &golay_syndrome_table()[syndrome as usize];
    if weight > 3 {
        return None;
    }
    let corrected = word ^ error;
    if golay_syndrome(corrected) != 0 {
        return None;
    }
    Some(((corrected >> 12) & 0xFFF, weight))
}

/// Convenience wrapper returning just the decoded data.
pub fn golay24_decode_data(codeword: u32) -> Option<u32> {
    golay24_decode(codeword).map(|(d, _)| d)
}

// ---------------------------------------------------------------------------
// Hamming codes used by DMR and P25
// ---------------------------------------------------------------------------

fn hamming_syndrome(checks: [bool; 4], parity: [bool; 4]) -> u8 {
    let mut n = 0u8;
    for i in 0..4 {
        if checks[i] != parity[i] {
            n |= 1 << i;
        }
    }
    n
}

/// Hamming(15,11,3), DMR/P25 variant. Returns true when a bit was corrected.
pub fn hamming_decode_15_11(d: &mut [bool]) -> bool {
    if d.len() < 15 {
        return false;
    }
    let c0 = d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[5] ^ d[7] ^ d[8];
    let c1 = d[1] ^ d[2] ^ d[3] ^ d[4] ^ d[6] ^ d[8] ^ d[9];
    let c2 = d[2] ^ d[3] ^ d[4] ^ d[5] ^ d[7] ^ d[9] ^ d[10];
    let c3 = d[0] ^ d[1] ^ d[2] ^ d[4] ^ d[6] ^ d[7] ^ d[10];
    let n = hamming_syndrome([c0, c1, c2, c3], [d[11], d[12], d[13], d[14]]);
    let pos = match n {
        0x01 => 11,
        0x02 => 12,
        0x04 => 13,
        0x08 => 14,
        0x09 => 0,
        0x0B => 1,
        0x0F => 2,
        0x07 => 3,
        0x0E => 4,
        0x05 => 5,
        0x0A => 6,
        0x0D => 7,
        0x03 => 8,
        0x06 => 9,
        0x0C => 10,
        _ => return false,
    };
    d[pos] = !d[pos];
    true
}

/// Hamming(13,9,3), DMR BPTC column code.
pub fn hamming_decode_13_9(d: &mut [bool]) -> bool {
    if d.len() < 13 {
        return false;
    }
    let c0 = d[0] ^ d[1] ^ d[3] ^ d[5] ^ d[6];
    let c1 = d[0] ^ d[1] ^ d[2] ^ d[4] ^ d[6] ^ d[7];
    let c2 = d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[5] ^ d[7] ^ d[8];
    let c3 = d[0] ^ d[2] ^ d[4] ^ d[5] ^ d[8];
    let n = hamming_syndrome([c0, c1, c2, c3], [d[9], d[10], d[11], d[12]]);
    let pos = match n {
        0x01 => 9,
        0x02 => 10,
        0x04 => 11,
        0x08 => 12,
        0x0F => 0,
        0x07 => 1,
        0x0E => 2,
        0x05 => 3,
        0x0A => 4,
        0x0D => 5,
        0x03 => 6,
        0x06 => 7,
        0x0C => 8,
        _ => return false,
    };
    d[pos] = !d[pos];
    true
}

/// Hamming(10,6,3), P25 link-control words.
pub fn hamming_decode_10_6(d: &mut [bool]) -> bool {
    if d.len() < 10 {
        return false;
    }
    let c0 = d[0] ^ d[1] ^ d[2] ^ d[5];
    let c1 = d[0] ^ d[1] ^ d[3] ^ d[5];
    let c2 = d[0] ^ d[2] ^ d[3] ^ d[4];
    let c3 = d[1] ^ d[2] ^ d[3] ^ d[4];
    let n = hamming_syndrome([c0, c1, c2, c3], [d[6], d[7], d[8], d[9]]);
    let pos = match n {
        0x01 => 6,
        0x02 => 7,
        0x04 => 8,
        0x08 => 9,
        0x0F => 0,
        0x0E => 1,
        0x0D => 2,
        0x0B => 3,
        0x07 => 4,
        0x09 => 5,
        _ => return false,
    };
    d[pos] = !d[pos];
    true
}

/// Encode 11 data bits as Hamming(15,11) (DMR/P25 variant). Used by tests.
pub fn hamming_encode_15_11(d: &mut [bool]) {
    d[11] = d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[5] ^ d[7] ^ d[8];
    d[12] = d[1] ^ d[2] ^ d[3] ^ d[4] ^ d[6] ^ d[8] ^ d[9];
    d[13] = d[2] ^ d[3] ^ d[4] ^ d[5] ^ d[7] ^ d[9] ^ d[10];
    d[14] = d[0] ^ d[1] ^ d[2] ^ d[4] ^ d[6] ^ d[7] ^ d[10];
}

/// Encode 9 data bits as Hamming(13,9). Used by tests.
pub fn hamming_encode_13_9(d: &mut [bool]) {
    d[9] = d[0] ^ d[1] ^ d[3] ^ d[5] ^ d[6];
    d[10] = d[0] ^ d[1] ^ d[2] ^ d[4] ^ d[6] ^ d[7];
    d[11] = d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[5] ^ d[7] ^ d[8];
    d[12] = d[0] ^ d[2] ^ d[4] ^ d[5] ^ d[8];
}

// ---------------------------------------------------------------------------
// BCH(31,21) — POCSAG and FLEX
// ---------------------------------------------------------------------------

/// Remainder of a 31-bit polynomial (bit 30 is x³⁰) modulo the BCH generator
/// 0x769.  Used directly by POCSAG.
pub fn bch31_remainder(mut word: u32) -> u32 {
    word &= 0x7FFF_FFFF;
    for bit in (10..31).rev() {
        if word & (1 << bit) != 0 {
            word ^= 0x769 << (bit - 10);
        }
    }
    word & 0x3FF
}

/// Encode 21 POCSAG data bits into a 32-bit codeword (data bits 31..11,
/// BCH parity 10..1, overall even parity 0).
pub fn pocsag_bch_encode(data: u32) -> u32 {
    let data = data & 0x1F_FFFF;
    let word31 = data << 10;
    let parity = bch31_remainder(word31);
    let mut cw = ((data << 10) | parity) << 1;
    if popcount_u32(cw) & 1 != 0 {
        cw |= 1;
    }
    cw
}

/// Correct a received POCSAG codeword in place.  Returns the number of bit
/// flips applied, or `None` when no codeword within two bit errors was found.
pub fn pocsag_bch_correct(cw: &mut u32) -> Option<u8> {
    let original = *cw;
    // 0, 1 and 2-bit error patterns.
    let mut candidates: Vec<(u8, u32)> = vec![(0, original)];
    for i in 0..32 {
        candidates.push((1, original ^ (1u32 << i)));
    }
    for i in 0..32 {
        for j in (i + 1)..32 {
            candidates.push((2, original ^ (1u32 << i) ^ (1u32 << j)));
        }
    }
    for (flips, cand) in candidates {
        if popcount_u32(cand) & 1 == 0 && bch31_remainder(cand >> 1) == 0 {
            *cw = cand;
            return Some(flips);
        }
    }
    None
}

// --- FLEX flavour ----------------------------------------------------------

fn gf_exp() -> &'static [u8; 31] {
    static EXP: OnceLock<[u8; 31]> = OnceLock::new();
    EXP.get_or_init(|| {
        let mut exp = [0u8; 31];
        let mut elem: u32 = 1;
        for slot in exp.iter_mut() {
            *slot = elem as u8;
            elem <<= 1;
            if elem & 0x20 != 0 {
                elem ^= 0x25;
            }
        }
        exp
    })
}

fn gf_log() -> &'static [u8; 32] {
    static LOG: OnceLock<[u8; 32]> = OnceLock::new();
    LOG.get_or_init(|| {
        let mut log = [0u8; 32];
        for (i, &e) in gf_exp().iter().enumerate() {
            log[e as usize] = i as u8;
        }
        log
    })
}

fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let i = gf_log()[a as usize] as usize;
    let j = gf_log()[b as usize] as usize;
    gf_exp()[(i + j) % 31]
}

fn flex_generator() -> &'static [u8; 11] {
    static GEN: OnceLock<[u8; 11]> = OnceLock::new();
    GEN.get_or_init(|| {
        let mut g = [0u8; 11];
        g[0] = 1;
        let mut degree = 0usize;
        let mut seen = [false; 32];
        for r in 1..=4usize {
            let mut val = r;
            while !seen[val] {
                seen[val] = true;
                let alpha = gf_exp()[val];
                for j in (1..=degree + 1).rev() {
                    g[j] = g[j - 1] ^ gf_mul(g[j], alpha);
                }
                g[0] = gf_mul(g[0], alpha);
                degree += 1;
                val = (val * 2) % 31;
            }
        }
        g
    })
}

fn flex_parity_table() -> &'static [u16; 21] {
    static TABLE: OnceLock<[u16; 21]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let g = flex_generator();
        let mut table = [0u16; 21];
        for databit in 0..21usize {
            let mut bb = [0u8; 10];
            for i in (0..21).rev() {
                let input = i == 20 - databit;
                let feedback = input ^ (bb[9] != 0);
                if feedback {
                    for j in (1..10).rev() {
                        bb[j] = if g[j] != 0 { bb[j - 1] ^ 1 } else { bb[j - 1] };
                    }
                    bb[0] = u8::from(g[0] != 0);
                } else {
                    for j in (1..10).rev() {
                        bb[j] = bb[j - 1];
                    }
                    bb[0] = 0;
                }
            }
            let mut parity = 0u16;
            for i in 0..10 {
                if bb[i] != 0 {
                    parity |= 1 << (9 - i);
                }
            }
            table[databit] = parity;
        }
        table
    })
}

/// Encode 21 FLEX data bits into the 31-bit BCH portion (data bits 0..20,
/// parity bits 21..30).
pub fn flex_bch_encode(data: u32) -> u32 {
    let data = data & 0x1F_FFFF;
    let mut parity = 0u16;
    for bit in 0..21 {
        if data & (1 << bit) != 0 {
            parity ^= flex_parity_table()[bit];
        }
    }
    data | (u32::from(parity) << 21)
}

fn flex_syndrome_key(codeword: u32) -> u32 {
    let mut s1 = 0u8;
    let mut s3 = 0u8;
    let mut word = codeword & 0x7FFF_FFFF;
    while word != 0 {
        let bit = word.trailing_zeros() as usize;
        let recv_idx = 30 - bit;
        s1 ^= gf_exp()[recv_idx % 31];
        s3 ^= gf_exp()[(3 * recv_idx) % 31];
        word &= word - 1;
    }
    (u32::from(s1) << 5) | u32::from(s3)
}

/// Correct a received FLEX 32-bit codeword: 21 data bits, 10 BCH parity
/// bits and an even overall parity bit (bit 31).  The parity bit extends the
/// BCH(31,21) code to distance 6, so up to two errors in the 32 bits are
/// correctable while three are detected rather than miscorrected.  Returns
/// the number of flips applied.
pub fn flex_bch_correct(cw: &mut u32) -> Option<u8> {
    let original = *cw & 0x7FFF_FFFF;
    let mut candidates: Vec<(u8, u32)> = vec![(0, original)];
    for i in 0..31 {
        candidates.push((1, original ^ (1u32 << i)));
    }
    for i in 0..31 {
        for j in (i + 1)..31 {
            candidates.push((2, original ^ (1u32 << i) ^ (1u32 << j)));
        }
    }
    for (flips, cand) in candidates {
        if flex_syndrome_key(cand) == 0 {
            // The full 32-bit word (31-bit BCH codeword + parity bit) must
            // have even parity.  A parity mismatch costs one more flip; more
            // than two total corrections means the word is uncorrectable.
            let parity_expected = (cand.count_ones() & 1) << 31;
            let total = flips + u8::from((*cw & 0x8000_0000) != parity_expected);
            if total <= 2 {
                *cw = cand | parity_expected;
                return Some(total);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// CRC-16 variants
// ---------------------------------------------------------------------------

/// Non-reflected CRC-16/CCITT with polynomial 0x1021.
pub fn crc16_ccitt(data: &[u8], init: u16) -> u16 {
    let mut crc = init;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// M17's CRC-16: polynomial 0x5935, initial value 0xFFFF, not reflected.
pub fn crc16_m17(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x5935
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Check an M17 CRC field: running the CRC over data plus the big-endian CRC
/// bytes must yield zero (the property of this non-reflected construction).
pub fn crc16_m17_check(data: &[u8], crc_bytes: [u8; 2]) -> bool {
    let mut buf = Vec::with_capacity(data.len() + 2);
    buf.extend_from_slice(data);
    buf.extend_from_slice(&crc_bytes);
    crc16_m17(&buf) == 0
}

/// CRC-16/X.25: reflected CCITT polynomial (0x8408), initial value 0xFFFF,
/// final complement.  Used by D-STAR headers (low byte transmitted first).
pub fn crc16_x25(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x8408
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// ACARS checksum: reflected CRC-16/CCITT, initial value zero.
pub fn crc16_acars(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x8408
            } else {
                crc >> 1
            };
        }
    }
    crc
}

/// System Fusion header CRC helper: non-reflected CCITT-16, initial value
/// zero, final complement.
pub fn crc16_ccitt_ones_complement(data: &[u8]) -> u16 {
    !crc16_ccitt(data, 0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc16_x25_matches_dstar_reference_vector() {
        // dsd-neo dstar_crc16 reference: reflected 0x8408, init 0xFFFF,
        // final complement, over bytes 0x00..=0x26.
        let data: Vec<u8> = (0u8..=0x26).collect();
        assert_eq!(crc16_x25(&data), 0xCA28);
    }

    #[test]
    fn viterbi_roundtrip() {
        // A tiny encoder matching the M17/YSF polynomials.
        for seed in 1u32..8 {
            let mut d1 = 0u32;
            let mut d2 = 0u32;
            let mut d3 = 0u32;
            let mut d4 = 0u32;
            let mut bits = Vec::new();
            let mut info = Vec::new();
            let mut x = seed.wrapping_mul(0x9E37_79B9);
            for _ in 0..40 {
                let d = x & 1 != 0;
                x >>= 1;
                info.push(d);
                let g1 = u32::from(d) ^ d3 ^ d4;
                let g2 = u32::from(d) ^ d1 ^ d2 ^ d4;
                bits.push(g1 != 0);
                bits.push(g2 != 0);
                d4 = d3;
                d3 = d2;
                d2 = d1;
                d1 = u32::from(d);
            }
            for _ in 0..4 {
                let d = 0u32;
                let g1 = d ^ d3 ^ d4;
                let g2 = d ^ d1 ^ d2 ^ d4;
                bits.push(g1 != 0);
                bits.push(g2 != 0);
                d4 = d3;
                d3 = d2;
                d2 = d1;
                d1 = d;
            }
            let out = viterbi_k5(&bits, 40, 0x19, 0x17);
            assert_eq!(out, info, "seed {seed}");
        }
    }

    #[test]
    fn golay_roundtrip_and_correction() {
        for data in [0u32, 1, 0xABC, 0xFFF] {
            let cw = golay24_encode(data);
            assert_eq!(golay24_decode(cw), Some((data, 0)));
            for bit in 0..24 {
                let damaged = cw ^ (1 << bit);
                assert_eq!(golay24_decode(damaged).unwrap().0, data);
            }
            let damaged = cw ^ 0b1011;
            assert_eq!(golay24_decode(damaged).unwrap().0, data);
        }
    }

    #[test]
    fn hamming_roundtrip() {
        let mut d = [false; 15];
        d[..11].copy_from_slice(&[
            true, false, true, true, false, false, true, false, true, false, true,
        ]);
        hamming_encode_15_11(&mut d);
        let clean = d;
        let mut damaged = d;
        damaged[3] = !damaged[3];
        assert!(hamming_decode_15_11(&mut damaged));
        assert_eq!(damaged, clean);

        let mut d = [false; 13];
        d[..9].copy_from_slice(&[true, false, true, true, false, false, true, false, true]);
        hamming_encode_13_9(&mut d);
        let clean = d;
        let mut damaged = d;
        damaged[6] = !damaged[6];
        assert!(hamming_decode_13_9(&mut damaged));
        assert_eq!(damaged, clean);
    }

    #[test]
    fn pocsag_bch_roundtrip_and_idle() {
        for data in [0u32, 0x12345, 0x1F_FFFF] {
            let mut cw = pocsag_bch_encode(data);
            assert_eq!(cw >> 11, data);
            assert_eq!(popcount_u32(cw) & 1, 0);
            assert_eq!(pocsag_bch_correct(&mut cw), Some(0));
        }
        // The standard POCSAG idle codeword must be a valid codeword.
        let mut idle = 0x7A89_C197u32;
        assert_eq!(pocsag_bch_correct(&mut idle), Some(0));
        assert_eq!(idle, 0x7A89_C197);
    }

    fn flex_codeword(data: u32) -> u32 {
        let cw = flex_bch_encode(data);
        cw | ((cw.count_ones() & 1) << 31)
    }

    #[test]
    fn flex_bch_roundtrip_and_correction() {
        for data in [0u32, 0x12345, 0x1F_FFFF, 0x0AAAAA] {
            let mut cw = flex_codeword(data);
            assert_eq!(cw & 0x1F_FFFF, data);
            assert_eq!(cw.count_ones() & 1, 0, "even overall parity");
            assert_eq!(flex_bch_correct(&mut cw), Some(0));
            let damaged = cw ^ (1 << 7);
            let mut fixed = damaged;
            assert_eq!(flex_bch_correct(&mut fixed), Some(1));
            assert_eq!(fixed & 0x1F_FFFF, data);
            assert_eq!(fixed, cw);

            // A single parity-bit error is also corrected.
            let mut parity_flip = cw ^ (1 << 31);
            assert_eq!(flex_bch_correct(&mut parity_flip), Some(1));
            assert_eq!(parity_flip, cw);

            // One BCH bit plus the parity bit (two errors total) corrects.
            let mut two = cw ^ (1 << 7) ^ (1 << 31);
            assert_eq!(flex_bch_correct(&mut two), Some(2));
            assert_eq!(two, cw);

            // Three errors are detected instead of miscorrected.
            let mut three = cw ^ (1 << 7) ^ (1 << 12) ^ (1 << 20);
            assert_eq!(flex_bch_correct(&mut three), None);
            let mut three_with_parity = cw ^ (1 << 7) ^ (1 << 12) ^ (1 << 31);
            assert_eq!(flex_bch_correct(&mut three_with_parity), None);
        }
    }

    #[test]
    fn crc_vectors() {
        assert_eq!(crc16_m17(b""), 0xFFFF);
        assert_eq!(crc16_m17(b"A"), 0x206E);
        assert_eq!(crc16_m17(b"123456789"), 0x772B);
        let data = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let crc = crc16_m17(&data);
        assert!(crc16_m17_check(&data, crc.to_be_bytes()));
        assert_eq!(crc16_acars(b"123456789"), 0x2189);
    }
}
