//! Generic symbol-clock and level slicing for baseband FSK modes.
//!
//! POCSAG, FLEX and every digital-voice mode here are received as the
//! instantaneous-frequency output of an FM discriminator: a baseband signal
//! whose amplitude is proportional to deviation.  The protocols differ in
//! symbol rate and in whether two or four deviation levels are used, but the
//! slicing problem is identical.
//!
//! Rather than a single tracking loop, the offline decoders run a small bank
//! of fixed timing phases.  This mirrors the ensemble approach used by the
//! AX.25 receiver: a phase that happens to be late on one transmission is
//! early on another, and merging the results costs little.

/// One symbol-clock phase.
#[derive(Clone, Copy, Debug)]
pub struct SymbolSlicer {
    pub sample_rate: f64,
    pub symbol_rate: f64,
    /// Timing offset in symbols, normally in `[-0.5, 0.5)`.
    pub phase: f64,
}

impl SymbolSlicer {
    pub fn new(sample_rate: f64, symbol_rate: f64, phase: f64) -> Self {
        Self {
            sample_rate,
            symbol_rate,
            phase,
        }
    }

    pub fn samples_per_symbol(&self) -> f64 {
        self.sample_rate / self.symbol_rate
    }

    /// Number of complete symbols available in `samples`.
    pub fn symbol_count(&self, samples: &[f32]) -> usize {
        if samples.is_empty() || self.symbol_rate <= 0.0 {
            return 0;
        }
        let pos = (self.phase + 0.5) * self.samples_per_symbol();
        if pos >= samples.len() as f64 {
            return 0;
        }
        let sps = self.samples_per_symbol();
        ((samples.len() as f64 - 1.0 - pos) / sps).floor() as usize + 1
    }

    /// Sample the signal at each symbol centre, with linear interpolation.
    pub fn symbols(&self, samples: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.symbol_count(samples));
        self.symbols_into(samples, &mut out);
        out
    }

    /// Like [`Self::symbols`], reusing `out`'s allocation.
    pub fn symbols_into(&self, samples: &[f32], out: &mut Vec<f32>) {
        let n = self.symbol_count(samples);
        let sps = self.samples_per_symbol();
        out.clear();
        out.reserve(n);
        if n == 0 {
            return;
        }
        // Integer samples-per-symbol (the common 48 kHz / 2400-4800-6000
        // baud DV and 1200-2400 baud pager cases): the fractional offset is
        // identical for every symbol, so skip the per-symbol f64 multiply and
        // floor in the interpolator.
        if sps >= 1.0 && sps.fract() == 0.0 {
            let step = sps as usize;
            let start = (0.5 + self.phase) * sps;
            let idx0 = start.floor() as i64;
            let frac = (start - idx0 as f64) as f32;
            if idx0 >= 0 {
                let first = idx0 as usize;
                let last = first + (n - 1) * step;
                if frac == 0.0 && last < samples.len() {
                    for k in 0..n {
                        out.push(samples[first + k * step]);
                    }
                    return;
                }
                if frac != 0.0 && last + 1 < samples.len() {
                    let w1 = 1.0 - frac;
                    for k in 0..n {
                        let i = first + k * step;
                        out.push(samples[i] * w1 + samples[i + 1] * frac);
                    }
                    return;
                }
            }
        }
        for k in 0..n {
            let pos = (k as f64 + 0.5 + self.phase) * sps;
            out.push(interpolate(samples, pos));
        }
        // `out` is filled in place.
    }
}

#[inline]
fn interpolate(samples: &[f32], pos: f64) -> f32 {
    if pos <= 0.0 {
        return samples.first().copied().unwrap_or(0.0);
    }
    let i = pos.floor() as usize;
    if i + 1 >= samples.len() {
        return samples.get(i).copied().unwrap_or(0.0);
    }
    let frac = (pos - i as f64) as f32;
    samples[i] * (1.0 - frac) + samples[i + 1] * frac
}

/// Pack MSB-first helper bit vectors into 64-bit words so a sync word can be
/// extracted in O(1) per stream position instead of folding 20-48 bits every
/// time.  Bit `i` of the logical stream is stored at bit `63 - (i % 64)` of
/// `words[i / 64]`.
pub(crate) fn pack_bit_words(bits: &[bool]) -> Vec<u64> {
    let mut words = vec![0u64; bits.len().div_ceil(64)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            words[i >> 6] |= 1u64 << (63 - (i & 63));
        }
    }
    words
}

/// Extract up to 64 MSB-first bits starting at logical bit position `pos`.
#[inline]
pub(crate) fn bits_at(words: &[u64], pos: usize, len: usize) -> u64 {
    debug_assert!(len > 0 && len <= 64);
    let wi = pos >> 6;
    let off = pos & 63;
    let avail = 64 - off;
    let mask = if len == 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    if len <= avail {
        let word = words.get(wi).copied().unwrap_or(0);
        (word >> (avail - len)) & mask
    } else {
        let hi = words.get(wi).copied().unwrap_or(0) << (len - avail);
        let follow = len - avail;
        let lo = if follow == 64 {
            0
        } else {
            words.get(wi + 1).copied().unwrap_or(0) >> (64 - follow)
        };
        (hi | lo) & mask
    }
}

/// Timing phases to try, spread uniformly over one symbol.
pub fn phases(count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| (i as f64 + 0.5) / count as f64 - 0.5)
        .collect()
}

/// A one-pole DC blocker.  Baseband discriminator audio frequently has a
/// slowly varying offset; the time constant here is deliberately long enough
/// not to eat POCSAG's long runs of one symbol.
pub fn dc_block(samples: &[f32], sample_rate: f64) -> Vec<f32> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return samples.to_vec();
    }
    // ~2 Hz corner.
    let alpha = (2.0 * std::f64::consts::PI * 2.0 / sample_rate).min(1.0) as f32;
    let mut prev_in = 0.0f32;
    let mut prev_out = 0.0f32;
    samples
        .iter()
        .map(|&x| {
            let y = x - prev_in + (1.0 - alpha) * prev_out;
            prev_in = x;
            prev_out = y;
            y
        })
        .collect()
}

/// Result of fitting a known number of amplitude levels to a symbol stream.
#[derive(Clone, Debug)]
pub struct LevelFit {
    /// Sorted level centres, low to high.
    pub centres: Vec<f32>,
    /// Hard symbol rank per input sample: 0 is the lowest level.
    pub ranks: Vec<u8>,
}

/// Fit 2 or 4 amplitude levels with a one-dimensional k-means pass.
///
/// Centre initialisation uses evenly spaced points across the observed range
/// so the fit follows the signal rather than assuming a particular deviation.
pub fn fit_levels(symbols: &[f32], levels: usize) -> LevelFit {
    if symbols.is_empty() || levels < 2 {
        return LevelFit {
            centres: vec![0.0],
            ranks: vec![0; symbols.len()],
        };
    }

    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &s in symbols {
        min = min.min(s);
        max = max.max(s);
    }
    if !min.is_finite() || !max.is_finite() || (max - min) < 1e-9 {
        return LevelFit {
            centres: vec![min; levels],
            ranks: vec![0; symbols.len()],
        };
    }

    // Initialise over the 1st..99th percentile range rather than min/max:
    // long silences or a single transient can otherwise pull the centres far
    // away from the real deviation levels (the 4800 bit/s NXDN fixture is
    // one such case).  Even spacing preserves the equal-level prior, which
    // a plain quantile initialisation loses when symbols are unevenly
    // distributed.  A capped, strided copy keeps this cheap on long
    // recordings.
    let step = (symbols.len() / 65_536).max(1);
    let mut sample: Vec<f32> = symbols.iter().step_by(step).copied().collect();
    // Order statistics for the 1% / 99% quantiles without sorting the whole
    // sample vector (called once per timing phase per window).
    let last = sample.len() - 1;
    let lo_idx = ((0.01 * last as f64).round() as usize).min(last);
    let hi_idx = ((0.99 * last as f64).round() as usize).min(last);
    sample.select_nth_unstable_by(lo_idx, f32::total_cmp);
    let lo = sample[lo_idx];
    let hi = if hi_idx > lo_idx {
        let (_, rest) = sample.split_at_mut(lo_idx + 1);
        let idx = hi_idx - lo_idx - 1;
        rest.select_nth_unstable_by(idx, f32::total_cmp);
        rest[idx]
    } else {
        lo
    };
    let mut centres: Vec<f32> = (0..levels)
        .map(|i| lo + (hi - lo) * i as f32 / (levels - 1) as f32)
        .collect();

    let mut ranks = vec![0u8; symbols.len()];
    let mut sums = vec![0.0f64; levels];
    let mut counts = vec![0usize; levels];
    for iter in 0..12 {
        let mut changed = false;
        for (out, &s) in ranks.iter_mut().zip(symbols) {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (i, &c) in centres.iter().enumerate() {
                let d = (s - c).abs();
                if d < best_d {
                    best_d = d;
                    best = i;
                }
            }
            let best = best as u8;
            if best != *out {
                *out = best;
                changed = true;
            }
        }
        // The first iteration must always update the centres: the initial
        // rank vector is all-zero, so an unchanged vector there is not
        // convergence.
        if iter > 0 && !changed {
            break;
        }
        sums.fill(0.0);
        counts.fill(0);
        for (&s, &r) in symbols.iter().zip(&ranks) {
            sums[r as usize] += s as f64;
            counts[r as usize] += 1;
        }
        for i in 0..levels {
            if counts[i] > 0 {
                centres[i] = (sums[i] / counts[i] as f64) as f32;
            }
        }
    }

    // Keep centre and rank ordering consistent even if a cluster was empty.
    let mut order: Vec<usize> = (0..levels).collect();
    order.sort_by(|&a, &b| centres[a].total_cmp(&centres[b]));
    let mut remap = vec![0u8; levels];
    for (new, &old) in order.iter().enumerate() {
        remap[old] = new as u8;
    }
    let sorted: Vec<f32> = order.iter().map(|&i| centres[i]).collect();
    for r in &mut ranks {
        *r = remap[*r as usize];
    }

    LevelFit {
        centres: sorted,
        ranks,
    }
}

/// Hard bits from a 2-level fit.
pub fn bits_from_2fsk(symbols: &[f32]) -> Vec<bool> {
    let fit = fit_levels(symbols, 2);
    fit.ranks.iter().map(|&r| r != 0).collect()
}

/// Map a 4-level rank (low to high) to the Gray-coded dibit used by DMR, P25,
/// NXDN, YSF and M17: -3 → 11, -1 → 10, +1 → 00, +3 → 01.
#[inline]
pub fn rank_to_dibit(rank: u8) -> u8 {
    match rank {
        0 => 3,
        1 => 2,
        2 => 0,
        _ => 1,
    }
}

/// Inverse of [`rank_to_dibit`].
#[inline]
pub fn dibit_to_rank(dibit: u8) -> u8 {
    match dibit {
        0 => 2,
        1 => 3,
        2 => 1,
        _ => 0,
    }
}

/// Turn a 4-level symbol stream into dibits (0..=3) using the common
/// Gray-coded mapping.
pub fn dibits_from_4fsk(symbols: &[f32]) -> Vec<u8> {
    let fit = fit_levels(symbols, 4);
    fit.ranks.iter().map(|&r| rank_to_dibit(r)).collect()
}

/// Pack dibits (each 0..=3) into bytes, most significant dibit first.
pub fn dibits_to_bytes(dibits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(dibits.len() / 4);
    for chunk in dibits.chunks(4) {
        let mut b = 0u8;
        for (i, &d) in chunk.iter().enumerate() {
            b |= (d & 0x03) << (6 - 2 * i);
        }
        out.push(b);
    }
    out
}

/// Search a bit stream for a pattern, returning match start positions.
pub fn find_bits(bits: &[bool], pattern: &[bool], max_errors: usize) -> Vec<usize> {
    if pattern.is_empty() || bits.len() < pattern.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for start in 0..=bits.len() - pattern.len() {
        let errs = bits[start..start + pattern.len()]
            .iter()
            .zip(pattern)
            .filter(|(a, b)| a != b)
            .count();
        if errs <= max_errors {
            out.push(start);
        }
    }
    out
}

/// Compare a candidate bit window with a pattern.
pub fn bit_errors(window: &[bool], pattern: &[bool]) -> usize {
    window.iter().zip(pattern).filter(|(a, b)| a != b).count()
}

/// Convert a byte slice to bits, most significant bit first.
pub fn bytes_to_bits_msb(bytes: &[u8]) -> Vec<bool> {
    let mut out = Vec::with_capacity(bytes.len() * 8);
    for &b in bytes {
        for i in (0..8).rev() {
            out.push((b >> i) & 1 != 0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slicer_samples_symbol_centres() {
        // 8 samples per symbol, perfectly aligned square wave.
        let samples: Vec<f32> = (0..64)
            .map(|i| if (i / 8) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let s = SymbolSlicer::new(8000.0, 1000.0, 0.0);
        let sym = s.symbols(&samples);
        assert_eq!(sym.len(), 8);
        assert_eq!(sym[0], 1.0);
        assert_eq!(sym[1], -1.0);
    }

    #[test]
    fn four_level_fit_and_dibits() {
        let levels = [-3.0f32, -1.0, 1.0, 3.0];
        let mut symbols = Vec::new();
        for i in 0..40 {
            symbols.push(levels[i % 4]);
        }
        let dibits = dibits_from_4fsk(&symbols);
        assert_eq!(dibits[0], 3); // -3
        assert_eq!(dibits[1], 2); // -1
        assert_eq!(dibits[2], 0); // +1
        assert_eq!(dibits[3], 1); // +3
    }

    #[test]
    fn find_bits_tolerates_errors() {
        let bits = bytes_to_bits_msb(&[0xD5, 0x5D, 0x00]);
        let pat = bytes_to_bits_msb(&[0xD5, 0x5D]);
        assert_eq!(find_bits(&bits, &pat, 0), vec![0]);
        let mut damaged = bits.clone();
        damaged[2] = !damaged[2];
        assert_eq!(find_bits(&damaged, &pat, 1), vec![0]);
    }
}
