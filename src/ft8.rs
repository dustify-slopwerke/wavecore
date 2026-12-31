//! FT8 decoder (15 s slots, 8-FSK, Costas sync, LDPC(174,91), CRC-14).
//!
//! The decoder resamples audio to 12.8 kHz, builds a 0.32 s-window / 0.04 s-hop
//! waterfall with 1.5625 Hz bins (zero-padded 8192-point FFT), searches for
//! Costas-synced candidates across the 2.36 s start-time slack of a 15 s slot,
//! extracts soft bit likelihoods for the 58 data symbols, runs an LDPC
//! sum-product decoder, checks the CRC and unpacks standard, free-text and
//! non-standard FT8 messages.

#[path = "ft8_tables.rs"]
mod ft8_tables;

use ft8_tables::{LDPC_MN, LDPC_NM, LDPC_NUM_ROWS};

pub const FS: f64 = 12_800.0;
pub const SYMBOL_PERIOD: f64 = 0.16;
pub const SLOT_TIME: f64 = 15.0;
const WIN: usize = 4096;
const HOP: usize = 512;
const NFFT: usize = 8192;
const BIN_HZ: f64 = FS / NFFT as f64; // 1.5625 Hz
const TONE_BINS: usize = 4; // 6.25 Hz tone spacing
const COSTAS: [u8; 7] = [3, 1, 4, 0, 6, 5, 2];
const GRAY: [u8; 8] = [0, 1, 3, 2, 5, 6, 4, 7];
const NTOKENS: u32 = 2_063_592;
const MAX22: u32 = 4_194_304;
const MAXGRID4: u16 = 32_400;

#[derive(Clone, Debug, PartialEq)]
pub struct Ft8Message {
    /// Estimated start of the FT8 transmission in the supplied audio.
    pub time_s: f64,
    /// Audio frequency of the lowest tone in Hz.
    pub freq_hz: f64,
    pub message: String,
    /// The 77-bit message payload (10 bytes, MSB-first).
    pub payload: [u8; 10],
    pub sync_score: f32,
    /// Per-message signal-to-noise ratio in a 2500 Hz noise bandwidth
    /// (WSJT-X convention), estimated from the message's own tone bins and
    /// the local noise floor.
    pub snr_db: f32,
}

/// Cached radix-2 FFT plan for one power-of-two size: bit-reversal indices
/// and per-stage twiddles laid out contiguously for AVX2 loads.
struct FftPlan {
    n: usize,
    bitrev: Vec<u32>,
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        let mut bitrev = vec![0u32; n];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut v = i as u32;
            let mut rev = 0u32;
            for _ in 0..n.trailing_zeros() {
                rev = (rev << 1) | (v & 1);
                v >>= 1;
            }
            *slot = rev;
        }
        let mut tw_re = Vec::with_capacity(n);
        let mut tw_im = Vec::with_capacity(n);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            for k in 0..half {
                let angle = -2.0 * std::f64::consts::PI * k as f64 / len as f64;
                tw_re.push(angle.cos() as f32);
                tw_im.push(angle.sin() as f32);
            }
            len <<= 1;
        }
        FftPlan {
            n,
            bitrev,
            tw_re,
            tw_im,
        }
    }
}

thread_local! {
    static FFT_PLANS: std::cell::RefCell<std::collections::HashMap<usize, std::rc::Rc<FftPlan>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn fft_plan(n: usize) -> std::rc::Rc<FftPlan> {
    FFT_PLANS.with(|plans| {
        let existing = plans.borrow().get(&n).cloned();
        if let Some(plan) = existing {
            return plan;
        }
        let plan = std::rc::Rc::new(FftPlan::new(n));
        plans.borrow_mut().insert(n, plan.clone());
        plan
    })
}

pub(crate) fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two());
    let plan = fft_plan(n);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { fft_avx2(&plan, re, im) };
            return;
        }
    }
    fft_scalar(&plan, re, im);
}

fn fft_scalar(plan: &FftPlan, re: &mut [f32], im: &mut [f32]) {
    let n = plan.n;
    for i in 0..n {
        let j = plan.bitrev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    let mut tw_off = 0usize;
    while len <= n {
        let half = len / 2;
        let tw_re = &plan.tw_re[tw_off..tw_off + half];
        let tw_im = &plan.tw_im[tw_off..tw_off + half];
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half];
                let v_im = im[start + k + half];
                let wr = tw_re[k];
                let wi = tw_im[k];
                let vr = v_re * wr - v_im * wi;
                let vi = v_re * wi + v_im * wr;
                re[start + k] = u_re + vr;
                im[start + k] = u_im + vi;
                re[start + k + half] = u_re - vr;
                im[start + k + half] = u_im - vi;
            }
            start += len;
        }
        len <<= 1;
        tw_off += half;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_avx2(plan: &FftPlan, re: &mut [f32], im: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = plan.n;
    for i in 0..n {
        let j = plan.bitrev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let mut len = 2usize;
    let mut tw_off = 0usize;
    while len <= n {
        let half = len / 2;
        let twr_base = unsafe { plan.tw_re.as_ptr().add(tw_off) };
        let twi_base = unsafe { plan.tw_im.as_ptr().add(tw_off) };
        let mut start = 0usize;
        while start < n {
            let mut k = 0usize;
            while k + 8 <= half {
                unsafe {
                    let idx0 = start + k;
                    let idx1 = idx0 + half;
                    let ur = _mm256_loadu_ps(rp.add(idx0));
                    let ui = _mm256_loadu_ps(ip.add(idx0));
                    let vr = _mm256_loadu_ps(rp.add(idx1));
                    let vi = _mm256_loadu_ps(ip.add(idx1));
                    let wr = _mm256_loadu_ps(twr_base.add(k));
                    let wi = _mm256_loadu_ps(twi_base.add(k));
                    let tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
                    let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));
                    _mm256_storeu_ps(rp.add(idx0), _mm256_add_ps(ur, tr));
                    _mm256_storeu_ps(ip.add(idx0), _mm256_add_ps(ui, ti));
                    _mm256_storeu_ps(rp.add(idx1), _mm256_sub_ps(ur, tr));
                    _mm256_storeu_ps(ip.add(idx1), _mm256_sub_ps(ui, ti));
                }
                k += 8;
            }
            for k in k..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let u_re = re[i0];
                let u_im = im[i0];
                let v_re = re[i1];
                let v_im = im[i1];
                let wr = plan.tw_re[tw_off + k];
                let wi = plan.tw_im[tw_off + k];
                let vr = v_re * wr - v_im * wi;
                let vi = v_re * wi + v_im * wr;
                re[i0] = u_re + vr;
                im[i0] = u_im + vi;
                re[i1] = u_re - vr;
                im[i1] = u_im - vi;
            }
            start += len;
        }
        len <<= 1;
        tw_off += half;
    }
}

fn lowpass(samples: &[f32], sample_rate: f64, cutoff_hz: f64) -> Vec<f32> {
    let taps = 33usize;
    let m = (taps - 1) as f64;
    let fc = (cutoff_hz / sample_rate).clamp(0.001, 0.49);
    let mut h = vec![0.0f64; taps];
    let mut sum = 0.0f64;
    for (n, tap) in h.iter_mut().enumerate() {
        let x = n as f64 - m / 2.0;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
        };
        let w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / m).cos();
        *tap = sinc * w;
        sum += *tap;
    }
    if sum.abs() > 1e-12 {
        for tap in &mut h {
            *tap /= sum;
        }
    }
    let coefs: Vec<f32> = h.iter().rev().map(|&v| v as f32).collect();
    let mut coefs_dup = Vec::with_capacity(taps * 2);
    for &c in &coefs {
        coefs_dup.push(c);
        coefs_dup.push(c);
    }
    let mut out = Vec::with_capacity(samples.len());
    // Duplicated contiguous history: newest sample always ends at pos+taps-1.
    let mut hist = vec![0.0f32; taps * 2];
    let mut pos = 0usize;
    #[cfg(target_arch = "x86_64")]
    let avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    for &sample in samples {
        hist[pos] = sample;
        hist[pos + taps] = sample;
        pos += 1;
        if pos == taps {
            pos = 0;
        }
        let acc = if avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { dot_f32_avx2(&hist, pos, &coefs_dup, taps) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                dot_f32_scalar(&hist, pos, &coefs, taps)
            }
        } else {
            dot_f32_scalar(&hist, pos, &coefs, taps)
        };
        out.push(acc);
    }
    out
}

#[inline]
fn dot_f32_scalar(hist: &[f32], start: usize, coefs: &[f32], taps: usize) -> f32 {
    let mut acc = 0.0f32;
    for k in 0..taps {
        acc += hist[start + k] * coefs[k];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(hist: &[f32], start: usize, coefs_dup: &[f32], taps: usize) -> f32 {
    use std::arch::x86_64::*;
    let hp = unsafe { hist.as_ptr().add(start) };
    let cp = coefs_dup.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 16 <= taps {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(hp.add(k)), _mm256_loadu_ps(cp.add(k)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(hp.add(k + 8)),
                _mm256_loadu_ps(cp.add(k + 8)),
                acc1,
            );
        }
        k += 16;
    }
    while k + 8 <= taps {
        unsafe {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(hp.add(k)), _mm256_loadu_ps(cp.add(k)), acc0);
        }
        k += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s = _mm_add_ps(lo, hi);
    let sum = _mm_add_ps(s, _mm_shuffle_ps(s, s, 0x4E));
    let mut acc = _mm_cvtss_f32(sum) + _mm_cvtss_f32(_mm_shuffle_ps(sum, sum, 1));
    for j in k..taps {
        acc += unsafe { *hp.add(j) } * coefs_dup[j * 2];
    }
    acc
}

pub(crate) fn resample_to(samples: &[f32], sample_rate: f64, target: f64, cutoff: f64) -> Vec<f32> {
    let input = if (sample_rate - target).abs() < 1.0 {
        samples.to_vec()
    } else if sample_rate > target * 1.05 {
        lowpass(samples, sample_rate, cutoff.min(target * 0.49))
    } else {
        samples.to_vec()
    };
    if (sample_rate - target).abs() < 1.0 {
        return input;
    }
    let step = sample_rate / target;
    let out_len = (input.len() as f64 * target / sample_rate).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    let at = |i: i64| -> f32 {
        if i < 0 || i as usize >= input.len() {
            0.0
        } else {
            input[i as usize]
        }
    };
    for k in 0..out_len {
        let pos = k as f64 * step;
        let i = pos.floor() as i64;
        let t = (pos - i as f64) as f32;
        let p0 = at(i - 1);
        let p1 = at(i);
        let p2 = at(i + 1);
        let p3 = at(i + 2);
        let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
        let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let c = -0.5 * p0 + 0.5 * p2;
        out.push(((a * t + b) * t + c) * t + p1);
    }
    out
}

fn ldpc_check(bits: &[u8; 174]) -> u32 {
    let mut errors = 0u32;
    for row in 0..83 {
        let mut x = 0u8;
        for i in 0..LDPC_NUM_ROWS[row] as usize {
            let index = LDPC_NM[row][i] as usize - 1;
            x ^= bits[index];
        }
        if x != 0 {
            errors += 1;
        }
    }
    errors
}

fn bp_decode(llr: &[f32; 174], max_iters: usize, plain: &mut [u8; 174]) -> u32 {
    let mut tov = [[0.0f32; 3]; 174];
    let mut toc = [[0.0f32; 7]; 83];
    let mut min_errors = 83u32;
    let mut best = [0u8; 174];
    for _ in 0..max_iters {
        let mut ones = 0u32;
        for n in 0..174 {
            let total = llr[n] + tov[n][0] + tov[n][1] + tov[n][2];
            plain[n] = u8::from(total > 0.0);
            ones += plain[n] as u32;
        }
        if ones == 0 {
            break;
        }
        let errors = ldpc_check(plain);
        if errors < min_errors {
            min_errors = errors;
            best = *plain;
            if errors == 0 {
                break;
            }
        }
        for m in 0..83 {
            for ni in 0..LDPC_NUM_ROWS[m] as usize {
                let n = LDPC_NM[m][ni] as usize - 1;
                let mut total = llr[n];
                for mi in 0..3 {
                    if LDPC_MN[n][mi] as usize - 1 != m {
                        total += tov[n][mi];
                    }
                }
                toc[m][ni] = (-total / 2.0).tanh();
            }
        }
        for n in 0..174 {
            for mi in 0..3 {
                let m = LDPC_MN[n][mi] as usize - 1;
                let mut product = 1.0f32;
                for ni in 0..LDPC_NUM_ROWS[m] as usize {
                    if LDPC_NM[m][ni] as usize - 1 != n {
                        product *= toc[m][ni];
                    }
                }
                tov[n][mi] = -2.0 * product.clamp(-0.999_999, 0.999_999).atanh();
            }
        }
    }
    *plain = best;
    min_errors
}

fn crc14(message: &[u8], num_bits: usize) -> u16 {
    let mut rem: u32 = 0;
    let mut byte_index = 0usize;
    for bit_index in 0..num_bits {
        if bit_index % 8 == 0 {
            rem ^= (message[byte_index] as u32) << 6;
            byte_index += 1;
        }
        if rem & (1 << 13) != 0 {
            rem = ((rem << 1) ^ 0x2757) & 0x3FFF;
        } else {
            rem = (rem << 1) & 0x3FFF;
        }
    }
    rem as u16
}

fn extract_crc(a91: &[u8; 12]) -> u16 {
    (((a91[9] & 0x07) as u16) << 11) | ((a91[10] as u16) << 3) | ((a91[11] >> 5) as u16)
}

#[derive(Clone, Copy)]
enum CharTable {
    Full,
    AlnumSpaceSlash,
    AlnumSpace,
    LettersSpace,
    Alnum,
    Numeric,
}

fn charn(c: i32, table: CharTable) -> char {
    let mut c = c;
    if !matches!(table, CharTable::Alnum | CharTable::Numeric) {
        if c == 0 {
            return ' ';
        }
        c -= 1;
    }
    if !matches!(table, CharTable::LettersSpace) {
        if c < 10 {
            return (b'0' + c as u8) as char;
        }
        c -= 10;
    }
    if !matches!(table, CharTable::Numeric) {
        if c < 26 {
            return (b'A' + c as u8) as char;
        }
        c -= 26;
    }
    match table {
        CharTable::Full if (0..5).contains(&c) => "+-./?".as_bytes()[c as usize] as char,
        CharTable::AlnumSpaceSlash if c == 0 => '/',
        _ => '_',
    }
}

pub type Ft4Message = Ft8Message;

const FT4_FS: f64 = 64_000.0 / 3.0; // 21333.33 Hz → 1024 samples per FT4 symbol
const FT4_WIN: usize = 2048; // two symbols (0.096 s)
const FT4_HOP: usize = 512; // half-symbol time step (0.024 s)
const FT4_NFFT: usize = 8192; // 4 tones × 8 bins, bin spacing 2.604 Hz
const FT4_TONE_BINS: usize = 8;
#[cfg(test)]
const FT4_SLOT_TIME: f64 = 7.5;
const FT4_SYMBOL_PERIOD: f64 = 0.048;
const FT4_COSTAS: [[u8; 4]; 4] = [[0, 1, 3, 2], [1, 0, 2, 3], [2, 3, 1, 0], [3, 2, 0, 1]];
const FT4_GRAY: [u8; 4] = [0, 1, 3, 2];
const FT4_XOR: [u8; 10] = [0x4A, 0x5E, 0x89, 0xB4, 0xB0, 0x8A, 0x79, 0x55, 0xBE, 0x28];

/// Decode FT4 messages from a buffer containing one 7.5 s slot (or more).
pub fn decode_ft4(samples: &[f32], sample_rate: f64) -> Vec<Ft4Message> {
    decode_ft4_passes(samples, sample_rate, 1)
}

/// Decode FT4 with multi-pass sensitivity: each extra pass lowers the sync
/// threshold and expands the candidate pool.
pub fn decode_ft4_passes(samples: &[f32], sample_rate: f64, passes: usize) -> Vec<Ft4Message> {
    let passes = passes.clamp(1, 4);
    let min_score = [0.15f32, 0.10, 0.07, 0.05][passes - 1];
    let max_candidates = 100 * passes;
    let candidate_cap = 140 * passes;
    if samples.is_empty() || sample_rate < 8000.0 {
        return Vec::new();
    }
    let audio = resample_to(samples, sample_rate, FT4_FS, 5_000.0);
    let max_rows = 360usize;
    let rows = if audio.len() >= FT4_WIN {
        ((audio.len() - FT4_WIN) / FT4_HOP + 1).min(max_rows)
    } else {
        0
    };
    if rows < 2 * 104 + 2 {
        return Vec::new();
    }
    let bin_hz = FT4_FS / FT4_NFFT as f64;
    let cols = 1600usize; // up to ~4166 Hz
    let window: Vec<f32> = (0..FT4_WIN)
        .map(|i| {
            let x = (std::f32::consts::PI * i as f32 / FT4_WIN as f32).sin();
            x * x
        })
        .collect();
    let mut mags = vec![0.0f32; rows * cols];
    let mut re = vec![0.0f32; FT4_NFFT];
    let mut im = vec![0.0f32; FT4_NFFT];
    for row in 0..rows {
        re.fill(0.0);
        im.fill(0.0);
        let start = row * FT4_HOP;
        for i in 0..FT4_WIN {
            let sample = audio.get(start + i).copied().unwrap_or(0.0);
            re[i] = sample * window[i];
        }
        fft(&mut re, &mut im);
        let dst = &mut mags[row * cols..(row + 1) * cols];
        for bin in 0..cols {
            dst[bin] = (re[bin] * re[bin] + im[bin] * im[bin]).sqrt();
        }
    }
    let max_r0 = rows - 1 - 2 * 104;
    let max_fb = (cols - 1 - FT4_TONE_BINS * 3).min((3000.0 / bin_hz) as usize);
    let sync_symbols: Vec<(usize, u8)> = {
        let mut v = Vec::with_capacity(16);
        for m in 0..4usize {
            for k in 0..4usize {
                v.push((1 + 33 * m + k, FT4_COSTAS[m][k]));
            }
        }
        v
    };
    // Precompute the sum of the four FT4 tone bins for every row/frequency.
    let mut tone_sums = vec![0.0f32; rows * cols];
    for row in 0..rows {
        let base = row * cols;
        for residue in 0..FT4_TONE_BINS {
            let mut fb = residue;
            if fb > max_fb {
                continue;
            }
            let mut sum = 0.0f64;
            for tone in 0..4usize {
                sum += mags[base + fb + tone * FT4_TONE_BINS] as f64;
            }
            loop {
                tone_sums[base + fb] = sum.max(0.0) as f32;
                let next = fb + FT4_TONE_BINS;
                if next > max_fb {
                    break;
                }
                sum += mags[base + fb + 4 * FT4_TONE_BINS] as f64 - mags[base + fb] as f64;
                fb = next;
            }
        }
    }
    let sync_len = sync_symbols.len() as f32;
    let mut candidates: Vec<(f32, usize, usize)> = Vec::with_capacity(candidate_cap);
    let mut weakest = f32::INFINITY;
    let mut weakest_index = 0usize;
    for r0 in 0..=max_r0 {
        for fb in 0..=max_fb {
            let mut score = 0.0f32;
            for &(sym, expected) in &sync_symbols {
                let row = r0 + 2 * sym;
                if row >= rows {
                    continue;
                }
                let base = row * cols + fb;
                let exp = mags[base + expected as usize * FT4_TONE_BINS];
                let sum = tone_sums[base];
                let other = (sum - exp) / 3.0;
                score += (exp - other) / (exp + other + 1e-9);
            }
            score /= sync_len;
            if score > min_score {
                if candidates.len() < candidate_cap {
                    candidates.push((score, r0, fb));
                    if candidates.len() == 1 || score < weakest {
                        weakest = score;
                        weakest_index = candidates.len() - 1;
                    }
                } else if score > weakest {
                    candidates[weakest_index] = (score, r0, fb);
                    weakest = f32::INFINITY;
                    for (i, c) in candidates.iter().enumerate() {
                        if c.0 < weakest {
                            weakest = c.0;
                            weakest_index = i;
                        }
                    }
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut bin_power = vec![0.0f32; cols];
    for row in 0..rows {
        let base = row * cols;
        for (col, slot) in bin_power.iter_mut().enumerate() {
            let m = mags[base + col];
            *slot += m * m;
        }
    }
    let inv_rows = 1.0 / rows.max(1) as f32;
    for v in &mut bin_power {
        *v *= inv_rows;
    }
    let mut out: Vec<Ft4Message> = Vec::new();
    for &(score, r0, fb) in candidates.iter().take(max_candidates) {
        let mut llr = [0.0f32; 174];
        for k in 0..87usize {
            let sym_idx = k + if k < 29 {
                5
            } else if k < 58 {
                9
            } else {
                13
            };
            let row = r0 + 2 * sym_idx;
            if row >= rows {
                continue;
            }
            let base = row * cols + fb;
            let mut s2 = [0.0f32; 4];
            for j in 0..4usize {
                s2[j] = mags[base + FT4_GRAY[j] as usize * FT4_TONE_BINS];
            }
            let bit_idx = 2 * k;
            llr[bit_idx] = s2[2].max(s2[3]) - s2[0].max(s2[1]);
            llr[bit_idx + 1] = s2[1].max(s2[3]) - s2[0].max(s2[2]);
        }
        let mut sum = 0.0f32;
        let mut sum2 = 0.0f32;
        for &value in &llr {
            sum += value;
            sum2 += value * value;
        }
        let inv_n = 1.0 / 174.0f32;
        let variance = (sum2 - sum * sum * inv_n) * inv_n;
        if variance > 1e-12 {
            let norm = (24.0 / variance).sqrt();
            for value in &mut llr {
                *value *= norm;
            }
        }
        let mut plain = [0u8; 174];
        let errors = bp_decode(&llr, 25, &mut plain);
        if errors != 0 {
            continue;
        }
        let a91 = pack_bits(&plain[..91]);
        let received = extract_crc(&a91);
        let mut scratch = a91;
        scratch[9] &= 0xF8;
        scratch[10] = 0;
        scratch[11] = 0;
        if crc14(&scratch, 82) != received {
            continue;
        }
        let mut payload = [0u8; 10];
        for i in 0..10 {
            payload[i] = a91[i] ^ FT4_XOR[i];
        }
        if out.iter().any(|existing| existing.payload == payload) {
            continue;
        }
        let message = decode_payload(&payload);
        let start_time = (r0 + 1) as f64 * 0.024;
        let mut active_symbols: Vec<(usize, u8)> = Vec::with_capacity(103);
        for k in 0..87usize {
            let sym_idx = k + if k < 29 {
                5
            } else if k < 58 {
                9
            } else {
                13
            };
            let j = (((plain[2 * k] & 1) << 1) | (plain[2 * k + 1] & 1)) as usize;
            active_symbols.push((sym_idx, FT4_GRAY[j]));
        }
        active_symbols.extend_from_slice(&sync_symbols);
        active_symbols.sort_by_key(|&(pos, _)| pos);
        let snr_db = slot_message_snr_db(
            &audio,
            FT4_FS,
            start_time * FT4_FS,
            fb as f64 * bin_hz,
            FT4_SYMBOL_PERIOD,
            1.0 / FT4_SYMBOL_PERIOD,
            &active_symbols,
            &sync_symbols,
            &bin_power,
            cols,
            fb,
            FT4_TONE_BINS,
            4,
            FT4_WIN,
            FT4_HOP as f64,
            3.0,
            0.75,
        );
        out.push(Ft4Message {
            time_s: start_time,
            freq_hz: fb as f64 * bin_hz,
            message,
            payload,
            sync_score: score,
            snr_db,
        });
    }
    out.sort_by(|a, b| b.sync_score.total_cmp(&a.sync_score));
    out
}

#[cfg(test)]
fn nchar(c: char, table: CharTable) -> i32 {
    let mut n = 0i32;
    if !matches!(table, CharTable::Alnum | CharTable::Numeric) {
        if c == ' ' {
            return 0;
        }
        n += 1;
    }
    if !matches!(table, CharTable::LettersSpace) {
        if c.is_ascii_digit() {
            return n + (c as i32 - '0' as i32);
        }
        n += 10;
    }
    if !matches!(table, CharTable::Numeric) {
        if c.is_ascii_uppercase() {
            return n + (c as i32 - 'A' as i32);
        }
        n += 26;
    }
    match table {
        CharTable::Full => match c {
            '+' => n,
            '-' => n + 1,
            '.' => n + 2,
            '/' => n + 3,
            '?' => n + 4,
            _ => -1,
        },
        CharTable::AlnumSpaceSlash if c == '/' => n,
        _ => -1,
    }
}

fn unpack_callsign(n28: u32, ip: u8, i3: u8) -> Option<String> {
    if n28 < NTOKENS {
        return match n28 {
            0 => Some("DE".to_owned()),
            1 => Some("QRZ".to_owned()),
            2 => Some("CQ".to_owned()),
            3..=1002 => Some(format!("CQ {:03}", n28 - 3)),
            1003..=532_443 => {
                let mut n = n28 - 1003;
                let mut chars = [' '; 4];
                for slot in chars.iter_mut().rev() {
                    *slot = charn((n % 27) as i32, CharTable::LettersSpace);
                    n /= 27;
                }
                let text: String = chars.iter().collect();
                Some(format!("CQ {}", text.trim()))
            }
            _ => None,
        };
    }
    let m = n28 - NTOKENS;
    if m < MAX22 {
        // 22-bit callsign hash: render it compactly so the message is still
        // meaningful without a callsign hash table.
        return Some(format!("<{:06X}>", m));
    }
    let mut n = m - MAX22;
    let mut callsign = [' '; 6];
    callsign[5] = charn((n % 27) as i32, CharTable::LettersSpace);
    n /= 27;
    callsign[4] = charn((n % 27) as i32, CharTable::LettersSpace);
    n /= 27;
    callsign[3] = charn((n % 27) as i32, CharTable::LettersSpace);
    n /= 27;
    callsign[2] = charn((n % 10) as i32, CharTable::Numeric);
    n /= 10;
    callsign[1] = charn((n % 36) as i32, CharTable::Alnum);
    n /= 36;
    callsign[0] = charn((n % 37) as i32, CharTable::AlnumSpace);
    let raw: String = callsign.iter().collect();
    let mut result = if raw.starts_with("3D0") && callsign[3] != ' ' {
        format!("3DA0{}", callsign[3..].iter().collect::<String>().trim())
    } else if callsign[0] == 'Q' && callsign[1].is_ascii_uppercase() {
        format!("3X{}", callsign[1..].iter().collect::<String>().trim())
    } else {
        raw.trim().to_owned()
    };
    if result.len() < 3 {
        return None;
    }
    if ip != 0 {
        if i3 == 1 {
            result.push_str("/R");
        } else if i3 == 2 {
            result.push_str("/P");
        } else {
            return None;
        }
    }
    Some(result)
}

fn unpack_grid(igrid4: u16, ir: u8) -> String {
    if igrid4 <= MAXGRID4 {
        let mut n = igrid4;
        let d3 = (b'0' + (n % 10) as u8) as char;
        n /= 10;
        let d2 = (b'0' + (n % 10) as u8) as char;
        n /= 10;
        let l1 = (b'A' + (n % 18) as u8) as char;
        n /= 18;
        let l0 = (b'A' + (n % 18) as u8) as char;
        if ir > 0 {
            format!("R {l0}{l1}{d2}{d3}")
        } else {
            format!("{l0}{l1}{d2}{d3}")
        }
    } else {
        match igrid4 - MAXGRID4 {
            1 => String::new(),
            2 => "RRR".to_owned(),
            3 => "RR73".to_owned(),
            4 => "73".to_owned(),
            irpt => {
                let value = irpt as i32 - 35;
                let prefix = if ir > 0 { "R" } else { "" };
                format!("{prefix}{value:+03}")
            }
        }
    }
}

pub(crate) fn decode_payload(payload: &[u8; 10]) -> String {
    let i3 = (payload[9] >> 3) & 0x07;
    let n3 = ((payload[8] << 2) & 0x04) | ((payload[9] >> 6) & 0x03);
    match i3 {
        1 | 2 => {
            let n29a = ((payload[0] as u32) << 21)
                | ((payload[1] as u32) << 13)
                | ((payload[2] as u32) << 5)
                | ((payload[3] as u32) >> 3);
            let n29b = (((payload[3] as u32) & 0x07) << 26)
                | ((payload[4] as u32) << 18)
                | ((payload[5] as u32) << 10)
                | ((payload[6] as u32) << 2)
                | ((payload[7] as u32) >> 6);
            let ir = (payload[7] & 0x20) >> 5;
            let igrid4 = (((payload[7] as u16) & 0x1F) << 10)
                | ((payload[8] as u16) << 2)
                | ((payload[9] as u16) >> 6);
            let Some(call_to) = unpack_callsign(n29a >> 1, (n29a & 1) as u8, i3 as u8) else {
                return format!("<unpack error {}>", hex_bytes(payload));
            };
            let Some(call_de) = unpack_callsign(n29b >> 1, (n29b & 1) as u8, i3 as u8) else {
                return format!("<unpack error {}>", hex_bytes(payload));
            };
            let extra = unpack_grid(igrid4, ir);
            if extra.is_empty() {
                format!("{call_to} {call_de}")
            } else {
                format!("{call_to} {call_de} {extra}")
            }
        }
        0 if n3 == 0 => {
            let mut b = [0u8; 9];
            for i in 0..9 {
                b[i] = (payload[i] >> 1) | if i > 0 { (payload[i - 1] & 1) << 7 } else { 0 };
            }
            let mut chars = [' '; 13];
            for slot in chars.iter_mut().rev() {
                let mut rem = 0u32;
                for byte in &mut b {
                    rem = (rem << 8) | *byte as u32;
                    *byte = (rem / 42) as u8;
                    rem %= 42;
                }
                *slot = charn(rem as i32, CharTable::Full);
            }
            chars.iter().collect::<String>().trim().to_owned()
        }
        4 => {
            let n12 = ((payload[0] as u16) << 4) | ((payload[1] as u16) >> 4);
            let mut n58: u64 = ((payload[1] as u64) & 0x0F) << 54;
            for i in 2..8 {
                n58 |= (payload[i] as u64) << (62 - 8 * i);
            }
            n58 |= (payload[8] as u64) >> 2;
            let iflip = (payload[8] >> 1) & 1;
            let nrpt = ((payload[8] & 1) << 1) | (payload[9] >> 7);
            let icq = (payload[9] >> 6) & 1;
            let mut chars = [' '; 11];
            let mut n = n58;
            for slot in chars.iter_mut().rev() {
                *slot = charn((n % 38) as i32, CharTable::AlnumSpaceSlash);
                n /= 38;
            }
            let call_decoded: String = chars.iter().collect::<String>().trim().to_owned();
            let call_other = format!("<12:{:03X}>", n12);
            let (call1, call2) = if iflip != 0 {
                (call_decoded, call_other)
            } else {
                (call_other, call_decoded)
            };
            if icq != 0 {
                format!("CQ {call2}")
            } else {
                let extra = match nrpt {
                    1 => " RRR",
                    2 => " RR73",
                    3 => " 73",
                    _ => "",
                };
                format!("{call1} {call2}{extra}")
            }
        }
        _ => format!("<type {i3} n3 {n3} {}>", hex_bytes(payload)),
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}

fn pack_bits(bits: &[u8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for (i, &bit) in bits.iter().enumerate() {
        if bit != 0 {
            out[i / 8] |= 0x80 >> (i % 8);
        }
    }
    out
}

/// Estimate the noise power in one STFT frequency bin (averaged across rows)
/// from columns near the signal but outside its tone span.
fn stft_noise_bin(bin_power: &[f32], cols: usize, fb: usize, span: usize) -> f64 {
    let guard_lo = fb.saturating_sub(8);
    let guard_hi = (fb + span + 8).min(cols.saturating_sub(1));
    let search_lo = (fb as isize - 128).max(0) as usize;
    let search_hi = (fb + span + 128).min(cols.saturating_sub(1));
    let mut probe: Vec<f32> = Vec::with_capacity(256);
    for col in search_lo..=search_hi {
        if col >= guard_lo && col <= guard_hi {
            continue;
        }
        if let Some(&v) = bin_power.get(col) {
            probe.push(v);
        }
    }
    if probe.len() < 8 {
        probe.clear();
        for (col, &v) in bin_power.iter().enumerate().take(cols) {
            if col < guard_lo || col > guard_hi {
                probe.push(v);
            }
        }
    }
    if probe.is_empty() {
        return 0.0;
    }
    probe.sort_by(f32::total_cmp);
    probe[probe.len() / 2] as f64
}

/// Rectangular-window complex correlation power over one symbol at `freq`.
fn tone_corr_energy(audio: &[f32], start: usize, len: usize, freq: f64, fs: f64) -> f64 {
    if start + len > audio.len() {
        return 0.0;
    }
    let w = 2.0 * std::f64::consts::PI * freq / fs;
    let (sw, cw) = w.sin_cos();
    let mut cr = 1.0f64;
    let mut ci = 0.0f64;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for &x in &audio[start..start + len] {
        let xf = x as f64;
        re += xf * cr;
        im -= xf * ci;
        let nr = cr * cw - ci * sw;
        let ni = cr * sw + ci * cw;
        cr = nr;
        ci = ni;
    }
    re * re + im * im
}

fn search_tone_energy(
    audio: &[f32],
    fs: f64,
    symbol_len: usize,
    start: i64,
    freq: f64,
    tone_spacing: f64,
    symbols: &[(usize, u8)],
) -> f64 {
    let mut total = 0.0f64;
    for &(pos, tone) in symbols {
        let s = start + (pos as i64) * (symbol_len as i64);
        if s < 0 {
            return -1.0;
        }
        let su = s as usize;
        if su + symbol_len > audio.len() {
            return -1.0;
        }
        let f = freq + tone as f64 * tone_spacing;
        total += tone_corr_energy(audio, su, symbol_len, f, fs);
    }
    total
}

/// Per-message SNR in a 2500 Hz noise bandwidth (WSJT-X convention).
///
/// The symbol timing and tone frequency are refined over the known sync
/// symbols, then the signal energy is measured by a one-symbol-long
/// rectangular correlation at every transmitted tone.  Noise power is taken
/// from the local STFT noise bins rather than from non-signal tone slots, so
/// GFSK shaping and residual timing offsets do not bias the estimate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slot_message_snr_db(
    audio: &[f32],
    fs: f64,
    est_start: f64,
    est_freq: f64,
    symbol_period: f64,
    tone_spacing: f64,
    active_symbols: &[(usize, u8)],
    align_symbols: &[(usize, u8)],
    bin_power: &[f32],
    cols: usize,
    fb: usize,
    tone_bins: usize,
    max_tone: usize,
    win: usize,
    timing_span: f64,
    freq_span: f64,
    freq_step: f64,
) -> f32 {
    let span_bins = max_tone.saturating_sub(1) * tone_bins;
    let noise_bin = stft_noise_bin(bin_power, cols, fb, span_bins);
    if noise_bin <= 1e-20 {
        return 0.0;
    }
    let symbol_len = (symbol_period * fs).round() as usize;
    if symbol_len == 0 {
        return 0.0;
    }
    // For a sin^2 window sum(w^2) = 3W/8, and for white noise the expected
    // STFT bin power is sigma^2 * sum(w^2).  Correlation over one symbol
    // therefore sees noise power symbol_len * sigma^2.
    let sum_w2 = 3.0 * win as f64 / 8.0;
    let noise_per_symbol = symbol_len as f64 * noise_bin / sum_w2;

    let estimate = |start: f64, freq: f64, symbols: &[(usize, u8)]| -> f64 {
        search_tone_energy(
            audio,
            fs,
            symbol_len,
            start.round() as i64,
            freq,
            tone_spacing,
            symbols,
        )
    };

    let mut best_start = est_start;
    let mut best_freq = est_freq;
    let mut best_energy = estimate(best_start, best_freq, align_symbols);

    // Coarse timing search around the STFT-derived start.
    let coarse_step = (timing_span / 4.0).max(1.0).round();
    for k in -4..=4 {
        let start = est_start + k as f64 * coarse_step;
        let energy = estimate(start, best_freq, align_symbols);
        if energy > best_energy {
            best_energy = energy;
            best_start = start;
        }
    }
    // Coarse frequency search around the STFT bin frequency.
    let nsteps = (freq_span / freq_step).round().max(1.0) as i32;
    for k in -nsteps..=nsteps {
        let freq = est_freq + k as f64 * freq_step;
        let energy = estimate(best_start, freq, align_symbols);
        if energy > best_energy {
            best_energy = energy;
            best_freq = freq;
        }
    }
    // Fine timing and frequency refinement.
    let fine_step = (coarse_step / 8.0).max(1.0);
    let center_start = best_start;
    for k in -8..=8 {
        let start = center_start + k as f64 * fine_step;
        let energy = estimate(start, best_freq, align_symbols);
        if energy > best_energy {
            best_energy = energy;
            best_start = start;
        }
    }
    let fine_freq_step = freq_step / 8.0;
    let center_freq = best_freq;
    for k in -8..=8 {
        let freq = center_freq + k as f64 * fine_freq_step;
        let energy = estimate(best_start, freq, align_symbols);
        if energy > best_energy {
            best_energy = energy;
            best_freq = freq;
        }
    }

    let signal_sum = estimate(best_start, best_freq, active_symbols);
    if signal_sum <= 0.0 || active_symbols.is_empty() {
        return 0.0;
    }
    let noise_total = noise_per_symbol * active_symbols.len() as f64;
    let signal_total = (signal_sum - noise_total).max(0.0);
    let ratio = (signal_total / noise_total) * (tone_spacing / 2500.0);
    (10.0 * ratio.max(1e-6).log10()) as f32
}

/// WSJT-X 77-bit callsign hash (`ihashcall`): pack the upper-case callsign
/// (up to 11 characters) as base-38 digits and return the top `bits` bits of
/// the low 64 bits of `n8 * 47055833459`.  Used for 22-bit hashed calls in
/// type 1/2 messages and 12-bit hashes in type 4 messages.
pub fn callsign_hash(callsign: &str, bits: u8) -> u32 {
    const ALPHABET: &[u8] = b" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/";
    let upper = callsign.trim().to_ascii_uppercase();
    let bytes = upper.as_bytes();
    let mut n8: u64 = 0;
    for i in 0..11 {
        let c = bytes.get(i).copied().unwrap_or(b' ');
        let digit = ALPHABET.iter().position(|&x| x == c).unwrap_or(0) as u64;
        n8 = n8.wrapping_mul(38).wrapping_add(digit);
    }
    let product = n8.wrapping_mul(47_055_833_459u64);
    let bits = bits.clamp(1, 22);
    (product >> (64 - bits)) as u32
}

/// Decode FT8 messages from a buffer containing one 15 s slot (or more).
pub fn decode_ft8(samples: &[f32], sample_rate: f64) -> Vec<Ft8Message> {
    if samples.is_empty() || sample_rate < 8000.0 {
        return Vec::new();
    }
    let audio = resample_to(samples, sample_rate, FS, 5_800.0);
    let max_rows = 400usize;
    let rows = if audio.len() >= WIN {
        ((audio.len() - WIN) / HOP + 1).min(max_rows)
    } else {
        0
    };
    if rows < 4 * 78 + 2 {
        return Vec::new();
    }
    let cols = 2048usize;
    let window: Vec<f32> = (0..WIN)
        .map(|i| {
            let x = (std::f32::consts::PI * i as f32 / WIN as f32).sin();
            x * x
        })
        .collect();
    let mut mags = vec![0.0f32; rows * cols];
    let mut re = vec![0.0f32; NFFT];
    let mut im = vec![0.0f32; NFFT];
    for row in 0..rows {
        re.fill(0.0);
        im.fill(0.0);
        let start = row * HOP;
        for i in 0..WIN {
            let sample = audio.get(start + i).copied().unwrap_or(0.0);
            re[i] = sample * window[i];
        }
        fft(&mut re, &mut im);
        let dst = &mut mags[row * cols..(row + 1) * cols];
        for bin in 0..cols {
            dst[bin] = (re[bin] * re[bin] + im[bin] * im[bin]).sqrt();
        }
    }
    let max_r0 = rows - 1 - 4 * 78;
    let max_fb = (cols - 1 - TONE_BINS * 7).min(1960);
    let sync_symbols: Vec<(usize, u8)> = {
        let mut v = Vec::with_capacity(21);
        for block in 0..3usize {
            for k in 0..7usize {
                v.push((36 * block + k, COSTAS[k]));
            }
        }
        v
    };
    // Precompute the sum of the eight tone bins for every row/frequency, so
    // each sync hypothesis only reads its expected tone magnitude and this
    // sum instead of summing eight bins for all 21 sync symbols.
    let mut tone_sums = vec![0.0f32; rows * cols];
    for row in 0..rows {
        let base = row * cols;
        for residue in 0..TONE_BINS {
            let mut fb = residue;
            if fb > max_fb {
                continue;
            }
            // Accumulate the sliding window in f64: over a long row the
            // repeated subtract/add in f32 can drift slightly negative near
            // silence and create absurd LLR scores.
            let mut sum = 0.0f64;
            for tone in 0..8usize {
                sum += mags[base + fb + tone * TONE_BINS] as f64;
            }
            loop {
                tone_sums[base + fb] = sum.max(0.0) as f32;
                let next = fb + TONE_BINS;
                if next > max_fb {
                    break;
                }
                // The next window shifts every stride-TONE_BINS tap by one
                // bin: drop the oldest and add the new highest tone bin.
                sum += mags[base + fb + 8 * TONE_BINS] as f64 - mags[base + fb] as f64;
                fb = next;
            }
        }
    }
    let sync_len = sync_symbols.len() as f32;
    let mut candidates: Vec<(f32, usize, usize)> = Vec::with_capacity(160);
    let mut min_score = f32::INFINITY;
    let mut min_index = 0usize;
    for r0 in 0..=max_r0 {
        for fb in 0..=max_fb {
            let mut score = 0.0f32;
            for &(sym, expected) in &sync_symbols {
                let row = r0 + 4 * sym;
                if row >= rows {
                    continue;
                }
                let base = row * cols + fb;
                let exp = mags[base + expected as usize * TONE_BINS];
                let sum = tone_sums[base];
                let other = (sum - exp) / 7.0;
                score += (exp - other) / (exp + other + 1e-9);
            }
            score /= sync_len;
            if score > 0.15 {
                if candidates.len() < 160 {
                    candidates.push((score, r0, fb));
                    if candidates.len() == 1 || score < min_score {
                        min_score = score;
                        min_index = candidates.len() - 1;
                    }
                } else if score > min_score {
                    candidates[min_index] = (score, r0, fb);
                    min_score = f32::INFINITY;
                    for (i, c) in candidates.iter().enumerate() {
                        if c.0 < min_score {
                            min_score = c.0;
                            min_index = i;
                        }
                    }
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut bin_power = vec![0.0f32; cols];
    for row in 0..rows {
        let base = row * cols;
        for (col, slot) in bin_power.iter_mut().enumerate() {
            let m = mags[base + col];
            *slot += m * m;
        }
    }
    let inv_rows = 1.0 / rows.max(1) as f32;
    for v in &mut bin_power {
        *v *= inv_rows;
    }
    let mut out: Vec<Ft8Message> = Vec::new();
    for &(score, r0, fb) in candidates.iter().take(120) {
        let mut llr64 = [0.0f32; 174];
        for k in 0..58usize {
            let sym_idx = k + if k < 29 { 7 } else { 14 };
            let row = r0 + 4 * sym_idx;
            let bit_idx = 3 * k;
            if row >= rows {
                continue;
            }
            let base = row * cols + fb;
            let mut s2 = [0.0f32; 8];
            for j in 0..8usize {
                let tone = GRAY[j] as usize;
                s2[j] = mags[base + tone * TONE_BINS];
            }
            let max4 = |a: f32, b: f32, c: f32, d: f32| a.max(b).max(c).max(d);
            llr64[bit_idx] = max4(s2[4], s2[5], s2[6], s2[7]) - max4(s2[0], s2[1], s2[2], s2[3]);
            llr64[bit_idx + 1] =
                max4(s2[2], s2[3], s2[6], s2[7]) - max4(s2[0], s2[1], s2[4], s2[5]);
            llr64[bit_idx + 2] =
                max4(s2[1], s2[3], s2[5], s2[7]) - max4(s2[0], s2[2], s2[4], s2[6]);
        }
        let mut sum = 0.0f32;
        let mut sum2 = 0.0f32;
        for &value in &llr64 {
            sum += value;
            sum2 += value * value;
        }
        let inv_n = 1.0 / 174.0f32;
        let variance = (sum2 - sum * sum * inv_n) * inv_n;
        if variance > 1e-12 {
            let norm = (24.0 / variance).sqrt();
            for value in &mut llr64 {
                *value *= norm;
            }
        }
        let mut plain = [0u8; 174];
        let errors = bp_decode(&llr64, 25, &mut plain);
        if errors != 0 {
            continue;
        }
        let a91 = pack_bits(&plain[..91]);
        let received = extract_crc(&a91);
        let mut scratch = a91;
        scratch[9] &= 0xF8;
        scratch[10] = 0;
        scratch[11] = 0;
        let calculated = crc14(&scratch, 82);
        if received != calculated {
            continue;
        }
        let mut payload = [0u8; 10];
        payload.copy_from_slice(&a91[..10]);
        if out.iter().any(|existing| existing.payload == payload) {
            continue;
        }
        let message = decode_payload(&payload);
        let start_time = r0 as f64 * HOP as f64 / FS + 0.08;
        let mut active_symbols: Vec<(usize, u8)> = Vec::with_capacity(79);
        for k in 0..58usize {
            let sym_idx = k + if k < 29 { 7 } else { 14 };
            let j = (((plain[3 * k] & 1) << 2)
                | ((plain[3 * k + 1] & 1) << 1)
                | (plain[3 * k + 2] & 1)) as usize;
            active_symbols.push((sym_idx, GRAY[j]));
        }
        active_symbols.extend_from_slice(&sync_symbols);
        active_symbols.sort_by_key(|&(pos, _)| pos);
        let snr_db = slot_message_snr_db(
            &audio,
            FS,
            start_time * FS,
            fb as f64 * BIN_HZ,
            SYMBOL_PERIOD,
            1.0 / SYMBOL_PERIOD,
            &active_symbols,
            &sync_symbols,
            &bin_power,
            cols,
            fb,
            TONE_BINS,
            8,
            WIN,
            HOP as f64,
            2.0,
            0.5,
        );
        out.push(Ft8Message {
            time_s: start_time,
            freq_hz: fb as f64 * BIN_HZ,
            message,
            payload,
            sync_score: score,
            snr_db,
        });
    }
    out.sort_by(|a, b| b.sync_score.total_cmp(&a.sync_score));
    out
}

#[cfg(test)]
pub(crate) fn pack28(callsign: &str) -> Option<(u32, u8)> {
    if callsign == "DE" {
        return Some((0, 0));
    }
    if callsign == "QRZ" {
        return Some((1, 0));
    }
    if callsign == "CQ" {
        return Some((2, 0));
    }
    let chars: Vec<char> = callsign.chars().collect();
    let length = chars.len();
    if length <= 2 {
        return None;
    }
    let mut c6 = [' '; 6];
    if chars[2].is_ascii_digit() && length <= 6 {
        for (i, &ch) in chars.iter().enumerate() {
            c6[i] = ch;
        }
    } else if chars[1].is_ascii_digit() && length <= 5 {
        for (i, &ch) in chars.iter().enumerate() {
            c6[i + 1] = ch;
        }
    } else {
        return None;
    }
    let i0 = nchar(c6[0], CharTable::AlnumSpace);
    let i1 = nchar(c6[1], CharTable::Alnum);
    let i2 = nchar(c6[2], CharTable::Numeric);
    let i3 = nchar(c6[3], CharTable::LettersSpace);
    let i4 = nchar(c6[4], CharTable::LettersSpace);
    let i5 = nchar(c6[5], CharTable::LettersSpace);
    if i0 < 0 || i1 < 0 || i2 < 0 || i3 < 0 || i4 < 0 || i5 < 0 {
        return None;
    }
    let mut n = i0 as u32;
    n = n * 36 + i1 as u32;
    n = n * 10 + i2 as u32;
    n = n * 27 + i3 as u32;
    n = n * 27 + i4 as u32;
    n = n * 27 + i5 as u32;
    Some((NTOKENS + MAX22 + n, 0))
}

#[cfg(test)]
pub(crate) fn pack_grid(grid: &str) -> u16 {
    if grid.is_empty() {
        return MAXGRID4 + 1;
    }
    if grid == "RRR" {
        return MAXGRID4 + 2;
    }
    if grid == "RR73" {
        return MAXGRID4 + 3;
    }
    if grid == "73" {
        return MAXGRID4 + 4;
    }
    let bytes = grid.as_bytes();
    if bytes.len() == 4
        && (b'A'..=b'R').contains(&bytes[0])
        && (b'A'..=b'R').contains(&bytes[1])
        && bytes[2].is_ascii_digit()
        && bytes[3].is_ascii_digit()
    {
        let mut g = (bytes[0] - b'A') as u16;
        g = g * 18 + (bytes[1] - b'A') as u16;
        g = g * 10 + (bytes[2] - b'0') as u16;
        g = g * 10 + (bytes[3] - b'0') as u16;
        return g;
    }
    // Signal report: +dd / -dd / R+dd / R-dd
    let (ir, rest) = if let Some(stripped) = grid.strip_prefix('R') {
        (0x8000u16, stripped)
    } else {
        (0u16, grid)
    };
    let value: i32 = rest.trim_start_matches('+').parse().unwrap_or(0);
    let irpt = (35 + value) as u16;
    (MAXGRID4 + irpt) | ir
}

#[cfg(test)]
pub(crate) fn encode_standard(call_to: &str, call_de: &str, extra: &str) -> [u8; 10] {
    let (n28a, ipa) = pack28(call_to).expect("to");
    let (n28b, ipb) = pack28(call_de).expect("de");
    let i3 = 1u8;
    let igrid4 = pack_grid(extra);
    let n29a = (n28a << 1) | ipa as u32;
    let n29b = (n28b << 1) | ipb as u32;
    let mut payload = [0u8; 10];
    payload[0] = (n29a >> 21) as u8;
    payload[1] = (n29a >> 13) as u8;
    payload[2] = (n29a >> 5) as u8;
    payload[3] = ((n29a << 3) as u8) | ((n29b >> 26) as u8);
    payload[4] = (n29b >> 18) as u8;
    payload[5] = (n29b >> 10) as u8;
    payload[6] = (n29b >> 2) as u8;
    payload[7] = ((n29b << 6) as u8) | ((igrid4 >> 10) as u8);
    payload[8] = (igrid4 >> 2) as u8;
    payload[9] = ((igrid4 << 6) as u8) | (i3 << 3);
    payload
}

#[cfg(test)]
mod tests {
    use super::ft8_tables::LDPC_GENERATOR;
    use super::*;

    fn encode_tones(payload: &[u8; 10]) -> Vec<u8> {
        let mut a91 = [0u8; 12];
        a91[..10].copy_from_slice(payload);
        a91[9] &= 0xF8;
        a91[10] = 0;
        let checksum = crc14(&a91, 82);
        a91[9] |= (checksum >> 11) as u8;
        a91[10] = (checksum >> 3) as u8;
        a91[11] = ((checksum << 5) & 0xFF) as u8;
        let mut codeword = [0u8; 22];
        codeword[..12].copy_from_slice(&a91);
        for row in 0..83 {
            let mut nsum = 0u8;
            for j in 0..12 {
                nsum ^= ((a91[j] & LDPC_GENERATOR[row][j]).count_ones() & 1) as u8;
            }
            if nsum & 1 != 0 {
                let bit = 91 + row;
                codeword[bit / 8] |= 0x80 >> (bit % 8);
            }
        }
        let mut tones = vec![0u8; 79];
        let mut bit_index = 0usize;
        for i in 0..79 {
            if i < 7 {
                tones[i] = COSTAS[i];
            } else if (36..43).contains(&i) {
                tones[i] = COSTAS[i - 36];
            } else if (72..79).contains(&i) {
                tones[i] = COSTAS[i - 72];
            } else {
                let mut bits3 = 0u8;
                for _ in 0..3 {
                    let bit = (codeword[bit_index / 8] >> (7 - (bit_index % 8))) & 1;
                    bits3 = (bits3 << 1) | bit;
                    bit_index += 1;
                }
                tones[i] = GRAY[bits3 as usize];
            }
        }
        tones
    }

    fn synthesise(tones: &[u8], sample_rate: f64, start_s: f64, tone0_hz: f64) -> Vec<f32> {
        let total = (15.0 * sample_rate) as usize;
        let mut out = vec![0.0f32; total];
        let start = (start_s * sample_rate) as usize;
        let sym_len = (SYMBOL_PERIOD * sample_rate).round() as usize;
        let mut phase = 0.0f64;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = tone0_hz + tone as f64 * 6.25;
            let w = 2.0 * std::f64::consts::PI * freq / sample_rate;
            let base = start + k * sym_len;
            for i in 0..sym_len {
                phase += w;
                if base + i < out.len() {
                    out[base + i] = (phase.sin() * 0.5) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn i3_four_n58_callsign_unpack_uses_eight_bytes() {
        let n58: u64 = 11; // one trailing character 'A' in base-38 alphabet
        let mut payload = [0u8; 10];
        payload[1] |= ((n58 >> 54) & 0x0F) as u8;
        for i in 2..8usize {
            payload[i] = ((n58 >> (62 - 8 * i)) & 0xFF) as u8;
        }
        payload[8] = ((n58 & 0x3F) << 2) as u8;
        payload[9] = 4 << 3; // i3 = 4
        assert_eq!(decode_payload(&payload), "<12:000> A");
    }
    #[test]
    fn callsign_hash_matches_wsjtx_hash22_and_hash12_values() {
        // Verified against WSJT-X's ihashcall()/packjt77: CT8/DM9EE is the
        // 22-bit hash seen in live FT8 traffic, F5RRS the matching 12-bit
        // hash carried as the type-4 "from" call.
        assert_eq!(callsign_hash("CT8/DM9EE", 22), 0x11_828e);
        assert_eq!(callsign_hash("RX27NY", 22), 0x22_42e8);
        assert_eq!(callsign_hash("F5RRS", 12), 0x314);
        assert_eq!(callsign_hash("IK0HBN", 12), 0xdf1);
        assert_eq!(callsign_hash("w1aw", 22), callsign_hash("W1AW", 22));
    }

    #[test]
    fn roundtrip_message_pack() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        assert_eq!(decode_payload(&payload), "CQ K1ABC FN20");
        let payload = encode_standard("K1ABC", "W1AW", "-12");
        assert_eq!(decode_payload(&payload), "K1ABC W1AW -12");
    }

    #[test]
    fn decodes_synthetic_ft8_slot() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let tones = encode_tones(&payload);
        let audio = synthesise(&tones, 48_000.0, 0.56, 1000.0);
        let messages = decode_ft8(&audio, 48_000.0);
        assert!(
            messages.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "{messages:?}"
        );
        let message = messages
            .iter()
            .find(|m| m.message == "CQ K1ABC FN20")
            .unwrap();
        assert!(
            (message.freq_hz - 1000.0).abs() < 4.0,
            "{}",
            message.freq_hz
        );
        assert!((message.time_s - 0.56).abs() < 0.08, "{}", message.time_s);
    }

    fn encode_ft4_tones(payload: &[u8; 10]) -> Vec<u8> {
        let mut xored = [0u8; 10];
        for i in 0..10 {
            xored[i] = payload[i] ^ FT4_XOR[i];
        }
        let mut a91 = [0u8; 12];
        a91[..10].copy_from_slice(&xored);
        a91[9] &= 0xF8;
        a91[10] = 0;
        let checksum = crc14(&a91, 82);
        a91[9] |= (checksum >> 11) as u8;
        a91[10] = (checksum >> 3) as u8;
        a91[11] = ((checksum << 5) & 0xFF) as u8;
        let mut codeword = [0u8; 22];
        codeword[..12].copy_from_slice(&a91);
        for row in 0..83 {
            let mut nsum = 0u8;
            for j in 0..12 {
                nsum ^= ((a91[j] & LDPC_GENERATOR[row][j]).count_ones() & 1) as u8;
            }
            if nsum & 1 != 0 {
                let bit = 91 + row;
                codeword[bit / 8] |= 0x80 >> (bit % 8);
            }
        }
        let mut tones = vec![0u8; 105];
        let mut bit_index = 0usize;
        for i in 0..105usize {
            if i == 0 || i == 104 {
                tones[i] = 0;
            } else if (1..5).contains(&i) {
                tones[i] = FT4_COSTAS[0][i - 1];
            } else if (34..38).contains(&i) {
                tones[i] = FT4_COSTAS[1][i - 34];
            } else if (67..71).contains(&i) {
                tones[i] = FT4_COSTAS[2][i - 67];
            } else if (100..104).contains(&i) {
                tones[i] = FT4_COSTAS[3][i - 100];
            } else {
                let mut bits2 = 0u8;
                for _ in 0..2 {
                    let bit = (codeword[bit_index / 8] >> (7 - (bit_index % 8))) & 1;
                    bits2 = (bits2 << 1) | bit;
                    bit_index += 1;
                }
                tones[i] = FT4_GRAY[bits2 as usize];
            }
        }
        tones
    }

    fn synthesise_ft4(tones: &[u8], sample_rate: f64, start_s: f64, tone0_hz: f64) -> Vec<f32> {
        let total = (FT4_SLOT_TIME * sample_rate) as usize;
        let mut out = vec![0.0f32; total];
        let start = (start_s * sample_rate) as usize;
        let sym_len = (FT4_SYMBOL_PERIOD * sample_rate).round() as usize;
        let mut phase = 0.0f64;
        for (k, &tone) in tones.iter().enumerate() {
            let freq = tone0_hz + tone as f64 * (1.0 / FT4_SYMBOL_PERIOD);
            let w = 2.0 * std::f64::consts::PI * freq / sample_rate;
            let base = start + k * sym_len;
            for i in 0..sym_len {
                phase += w;
                if base + i < out.len() {
                    out[base + i] = (phase.sin() * 0.5) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn decodes_synthetic_ft4_slot() {
        let payload = encode_standard("CQ", "K1ABC", "FN20");
        let tones = encode_ft4_tones(&payload);
        let audio = synthesise_ft4(&tones, 48_000.0, 0.6, 1000.0);
        let messages = decode_ft4(&audio, 48_000.0);
        assert!(
            messages.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "{messages:?}"
        );
        let multi = decode_ft4_passes(&audio, 48_000.0, 2);
        assert!(
            multi.iter().any(|m| m.message == "CQ K1ABC FN20"),
            "multi-pass: {multi:?}"
        );
        let message = messages
            .iter()
            .find(|m| m.message == "CQ K1ABC FN20")
            .unwrap();
        assert!(
            (message.freq_hz - 1000.0).abs() < 10.0,
            "{}",
            message.freq_hz
        );
        assert!((message.time_s - 0.6).abs() < 0.06, "{}", message.time_s);
    }
}
