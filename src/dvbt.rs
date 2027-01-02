//! DVB-T (ETSI EN 300 744) terrestrial television receiver.
//!
//! The receiver turns complex baseband IQ into MPEG-2 transport stream
//! packets:
//!
//! ```text
//! IQ -> rational resampler (64/7 MHz nominal for 8 MHz channels)
//!    -> cyclic-prefix acquisition (2K/8K, guard 1/32..1/4)
//!    -> FFT -> integer carrier offset -> TPS (frame/super-frame sync)
//!    -> scattered/continual pilots -> channel estimate -> equalise
//!    -> QPSK/16-QAM/64-QAM soft demap -> symbol/bit deinterleavers
//!    -> depuncture -> Viterbi (rate 1/2, K=7) -> outer byte deinterleaver
//!    -> RS(204,188) -> PRBS descrambler -> 188-byte TS packets
//! ```
//!
//! Only non-hierarchical 8 MHz services are supported by the current
//! implementation (2K and 8K modes, all puncturing rates, QPSK through
//! 64-QAM).  Input sample rates other than the nominal 64/7 MHz are
//! converted with a polyphase windowed-sinc resampler; the receiver keeps
//! tracking the symbol clock from the cyclic prefix, so small sample-clock
//! errors between transmitter and receiver are tolerated.

use std::collections::VecDeque;
use std::f32::consts::TAU;

use crate::dab_audio::{AdtsAacDecoder, Linear48, LoasAacDecoder, Mp2Decoder, PCM_RATE};
use std::f64::consts::TAU as TAU64;

// ---------------------------------------------------------------------------
// Complex helpers and radix-2 FFT
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct C {
    pub(crate) re: f32,
    pub(crate) im: f32,
}

impl C {
    #[inline]
    pub(crate) fn new(re: f32, im: f32) -> Self {
        C { re, im }
    }
    #[inline]
    pub(crate) fn conj(self) -> Self {
        C {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline]
    pub(crate) fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    pub(crate) fn norm(self) -> f32 {
        self.norm_sqr().sqrt()
    }
    #[inline]
    pub(crate) fn arg(self) -> f32 {
        self.im.atan2(self.re)
    }
    #[inline]
    pub(crate) fn scale(self, s: f32) -> Self {
        C {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline]
    pub(crate) fn add(self, o: C) -> C {
        C {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    #[inline]
    pub(crate) fn sub(self, o: C) -> C {
        C {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
    #[inline]
    pub(crate) fn mul(self, o: C) -> C {
        C {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    #[inline]
    pub(crate) fn div(self, o: C) -> C {
        let d = o.norm_sqr();
        if d > 1e-20 {
            self.mul(o.conj()).scale(1.0 / d)
        } else {
            C::default()
        }
    }
    #[inline]
    pub(crate) fn add_assign(&mut self, o: C) {
        self.re += o.re;
        self.im += o.im;
    }
}

pub(crate) struct Fft {
    plan: std::sync::Arc<crate::fft::FftPlan>,
}

impl Fft {
    pub(crate) fn new(n: usize) -> Self {
        Fft {
            plan: crate::fft::plan_for(n),
        }
    }

    pub(crate) fn fft(&self, data: &mut [C]) {
        debug_assert_eq!(data.len(), self.plan.n);
        // SAFETY: C is repr(C) with (re, im); data has plan.n elements.
        unsafe { self.plan.fft_raw(data.as_mut_ptr() as *mut f32) };
    }
}

// ---------------------------------------------------------------------------
// Streaming rational resampler
// ---------------------------------------------------------------------------

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// Approximate `x` by a fraction `num/den` with both <= `max_part`.
fn rational_approx(x: f64, max_part: u64) -> (u64, u64) {
    let mut h0 = 0u64;
    let mut h1 = 1u64;
    let mut k0 = 1u64;
    let mut k1 = 0u64;
    let mut b = x;
    for _ in 0..32 {
        let a = b.floor() as u64;
        let h2 = a.saturating_mul(h1).saturating_add(h0);
        let k2 = a.saturating_mul(k1).saturating_add(k0);
        if h2 > max_part || k2 > max_part {
            break;
        }
        h0 = h1;
        h1 = h2;
        k0 = k1;
        k1 = k2;
        let frac = b - a as f64;
        if frac < 1e-12 {
            break;
        }
        b = 1.0 / frac;
    }
    if h1 == 0 || k1 == 0 {
        return (1, 1);
    }
    let g = gcd(h1, k1);
    (h1 / g, k1 / g)
}

/// Polyphase windowed-sinc resampler for complex baseband samples.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rotate_block_avx2(src: &[C], dst: *mut C, start: C, rel: &[C]) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn cmul_avx2(a: __m256, b: __m256) -> __m256 {
        unsafe {
            let b_re = _mm256_moveldup_ps(b);
            let b_im = _mm256_movehdup_ps(b);
            let a_sw = _mm256_permute_ps(a, 0xB1);
            let p1 = _mm256_mul_ps(a, b_re);
            let p2 = _mm256_mul_ps(a_sw, b_im);
            _mm256_addsub_ps(p1, p2)
        }
    }
    let n = src.len();
    let sv = _mm256_setr_ps(
        start.re, start.im, start.re, start.im, start.re, start.im, start.re, start.im,
    );
    let sp = src.as_ptr() as *const f32;
    let rp = rel.as_ptr() as *const f32;
    let dp = dst as *mut f32;
    let mut k = 0usize;
    unsafe {
        while k + 4 <= n {
            let sample = _mm256_loadu_ps(sp.add(k * 2));
            let r = _mm256_loadu_ps(rp.add(k * 2));
            let ph = cmul_avx2(sv, r);
            let y = cmul_avx2(sample, ph);
            _mm256_storeu_ps(dp.add(k * 2), y);
            k += 4;
        }
        while k < n {
            let ph = start.mul(rel[k]);
            *dst.add(k) = src[k].mul(ph);
            k += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cmul_slices_avx2(dst: *mut f32, rot: *const f32, n: usize) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn cmul(a: __m256, b: __m256) -> __m256 {
        unsafe {
            let b_re = _mm256_moveldup_ps(b);
            let b_im = _mm256_movehdup_ps(b);
            let a_sw = _mm256_permute_ps(a, 0xB1);
            let p1 = _mm256_mul_ps(a, b_re);
            let p2 = _mm256_mul_ps(a_sw, b_im);
            _mm256_addsub_ps(p1, p2)
        }
    }
    let mut i = 0usize;
    unsafe {
        while i + 4 <= n {
            let a = _mm256_loadu_ps(dst.add(i * 2));
            let b = _mm256_loadu_ps(rot.add(i * 2));
            let y = cmul(a, b);
            _mm256_storeu_ps(dst.add(i * 2), y);
            i += 4;
        }
        while i < n {
            let a = C::new(*dst.add(i * 2), *dst.add(i * 2 + 1));
            let b = C::new(*rot.add(i * 2), *rot.add(i * 2 + 1));
            let y = a.mul(b);
            *dst.add(i * 2) = y.re;
            *dst.add(i * 2 + 1) = y.im;
            i += 1;
        }
    }
}

/// Output rate = L/M * input rate; the returned sequence is aligned to/// Output rate = L/M * input rate; the returned sequence is aligned to/// Output rate = L/M * input rate; the returned sequence is aligned to
/// `m*M/L` with algorithmic latency of T/2 input samples.
pub(crate) struct Resampler {
    l: usize,
    #[allow(dead_code)]
    m: usize,
    taps: usize,
    /// Per-phase FIR coefficients in reverse tap order (oldest input first).
    phases: Vec<Vec<f32>>,
    /// Absolute input samples kept for interpolation (with T leading zeros
    /// standing for negative-index samples).
    hist: Vec<C>,
    hist_base: i64,
    next_in: i64,
    /// Output schedule kept as `out_idx * m = out_q * l + out_r`, so the
    /// per-output source index and phase need no division/modulo.
    out_q: i64,
    out_r: u64,
    step_q: u64,
    step_r: u64,
    avx2: bool,
}

impl Resampler {
    pub(crate) fn new(fs_in: f64, fs_out: f64) -> Option<Self> {
        let ratio = fs_out / fs_in;
        if !ratio.is_finite() || ratio <= 0.0 {
            return None;
        }
        let (l, m) = rational_approx(ratio, 512);
        if l == m {
            return None;
        }
        let taps = 32usize;
        let fc = 0.5 * (l as f64 / m as f64).min(1.0);
        let mut phases = Vec::with_capacity(l as usize);
        let n = l as usize;
        for p in 0..n {
            let mut h = vec![0.0f64; taps];
            let mut sum = 0.0f64;
            for (j, v) in h.iter_mut().enumerate() {
                let t = p as f64 / n as f64 + j as f64 - taps as f64 / 2.0;
                let sinc = if t.abs() < 1e-12 {
                    1.0
                } else {
                    (TAU64 * fc * t).sin() / (TAU64 * fc * t)
                };
                let wpos = (t + taps as f64 / 2.0) / taps as f64;
                let w = if (0.0..=1.0).contains(&wpos) {
                    0.42 - 0.5 * (TAU64 * wpos).cos() + 0.08 * (2.0 * TAU64 * wpos).cos()
                } else {
                    0.0
                };
                *v = 2.0 * fc * sinc * w;
                sum += *v;
            }
            if sum.abs() < 1e-12 {
                sum = 1.0;
            }
            // Store oldest-sample tap first, each coefficient duplicated for
            // the interleaved (re, im) AVX layout.
            let mut ph = Vec::with_capacity(taps * 2);
            for k in 0..taps {
                let c = (h[taps - 1 - k] / sum) as f32;
                ph.push(c);
                ph.push(c);
            }
            phases.push(ph);
        }
        let mut hist = vec![C::default(); taps];
        hist.reserve(taps + 512);
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        Some(Resampler {
            l: l as usize,
            m: m as usize,
            taps,
            phases,
            hist,
            hist_base: -(taps as i64),
            next_in: 0,
            out_q: 0,
            out_r: 0,
            step_q: m / l,
            step_r: m % l,
            avx2,
        })
    }

    fn compact_history(&mut self) {
        // Amortise history compaction rather than draining every sample.
        let t = self.taps;
        if self.hist.len() > 4 * t + 256 {
            let keep_from = self.next_in - (t as i64 + 128);
            if keep_from > self.hist_base {
                let drop = (keep_from - self.hist_base) as usize;
                self.hist.drain(0..drop);
                self.hist_base = keep_from;
            }
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn push(&mut self, x: C, out: &mut Vec<C>) {
        #[cfg(target_arch = "x86_64")]
        {
            if self.avx2 {
                // Single-sample entry point used by tests; same dot kernel.
                self.hist.push(x);
                self.next_in += 1;
                let t = self.taps;
                let half = (t / 2) as i64;
                let t_minus_1 = t as i64 - 1;
                loop {
                    let q = self.out_q + half;
                    if q >= self.next_in {
                        break;
                    }
                    let p = self.out_r as usize;
                    let start = (q - t_minus_1 - self.hist_base) as usize;
                    let hs = &self.hist[start..start + t];
                    let coefs = &self.phases[p];
                    let y = unsafe { resampler_dot_avx2(hs, coefs) };
                    out.push(y);
                    self.out_q += self.step_q as i64;
                    self.out_r += self.step_r;
                    if self.out_r >= self.l as u64 {
                        self.out_r -= self.l as u64;
                        self.out_q += 1;
                    }
                }
                self.compact_history();
                return;
            }
        }
        self.push_sample_scalar(x, out);
        self.compact_history();
    }

    /// Resample a whole input block.  Avoids per-sample method/capacity
    /// checks and history compaction; outputs match repeated `push` calls.
    pub(crate) fn push_many(&mut self, samples: &[(f32, f32)], out: &mut Vec<C>) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // Keep the whole block inside one AVX2+FMA function so the dot
            // product is inlined and no per-output feature check/call
            // remains on this hot path.
            unsafe { self.push_many_avx2(samples, out) };
            return;
        }
        self.push_many_scalar(samples, out);
    }

    fn push_many_scalar(&mut self, samples: &[(f32, f32)], out: &mut Vec<C>) {
        self.hist.reserve(samples.len() + 16);
        out.reserve(samples.len() + 16);
        for &(re, im) in samples {
            self.push_sample_scalar(C::new(re, im), out);
        }
        self.compact_history();
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn push_many_avx2(&mut self, samples: &[(f32, f32)], out: &mut Vec<C>) {
        let n = samples.len();
        let old_hist = self.hist.len();
        self.hist.reserve(n + 16);
        let hp = unsafe { self.hist.as_mut_ptr().add(old_hist) };
        // SAFETY: capacity for `n` samples was reserved and every slot is
        // written before set_len.
        unsafe {
            for (i, &(re, im)) in samples.iter().enumerate() {
                hp.add(i).write(C::new(re, im));
            }
            self.hist.set_len(old_hist + n);
        }
        self.next_in += n as i64;
        let max_out = n.saturating_mul(self.l).saturating_div(self.m.max(1)) + 16;
        out.reserve(max_out);
        let out_start = out.len();
        let mut out_len = out_start;
        let dst = out.as_mut_ptr();
        let t = self.taps;
        let half = (t / 2) as i64;
        let t_minus_1 = t as i64 - 1;
        let l = self.l as u64;
        let step_q = self.step_q as i64;
        let step_r = self.step_r;
        loop {
            let q1 = self.out_q + half;
            if q1 >= self.next_in {
                break;
            }
            let p1 = self.out_r as usize;
            let start1 = (q1 - t_minus_1 - self.hist_base) as usize;
            // Advance the schedule one output to see whether a second output
            // is also available; when it is, compute both FIR dots in one
            // interleaved AVX2 pass to overlap their dependency chains.
            let mut q2 = self.out_q + step_q;
            let mut r2 = self.out_r + step_r;
            if r2 >= l {
                r2 -= l;
                q2 += 1;
            }
            if q2 + half < self.next_in {
                let p2 = r2 as usize;
                let start2 = (q2 + half - t_minus_1 - self.hist_base) as usize;
                let hs1 = &self.hist[start1..start1 + t];
                let hs2 = &self.hist[start2..start2 + t];
                let (y1, y2) =
                    unsafe { resampler_dot2_avx2(hs1, &self.phases[p1], hs2, &self.phases[p2]) };
                unsafe { dst.add(out_len).write(y1) };
                out_len += 1;
                unsafe { dst.add(out_len).write(y2) };
                out_len += 1;
                // Advance twice from the current schedule position.
                self.out_q = q2;
                self.out_r = r2;
                self.out_q += step_q;
                self.out_r += step_r;
                if self.out_r >= l {
                    self.out_r -= l;
                    self.out_q += 1;
                }
            } else {
                let y =
                    unsafe { resampler_dot_avx2(&self.hist[start1..start1 + t], &self.phases[p1]) };
                unsafe { dst.add(out_len).write(y) };
                out_len += 1;
                self.out_q += step_q;
                self.out_r += step_r;
                if self.out_r >= l {
                    self.out_r -= l;
                    self.out_q += 1;
                }
            }
        }
        unsafe { out.set_len(out_len) };
        self.compact_history();
    }

    #[inline(always)]
    fn push_sample_scalar(&mut self, x: C, out: &mut Vec<C>) {
        self.hist.push(x);
        self.next_in += 1;
        let t = self.taps;
        let half = (t / 2) as i64;
        let t_minus_1 = t as i64 - 1;
        loop {
            let q = self.out_q + half;
            if q >= self.next_in {
                break;
            }
            let p = self.out_r as usize;
            let start = (q - t_minus_1 - self.hist_base) as usize;
            let hs = &self.hist[start..start + t];
            let coefs = &self.phases[p];
            let y = resampler_dot_scalar(hs, coefs);
            out.push(y);
            self.out_q += self.step_q as i64;
            self.out_r += self.step_r;
            if self.out_r >= self.l as u64 {
                self.out_r -= self.l as u64;
                self.out_q += 1;
            }
        }
    }
}

#[inline(always)]
fn resampler_dot_scalar(hs: &[C], coefs: &[f32]) -> C {
    let mut re = 0.0f32;
    let mut im = 0.0f32;
    for (k, s) in hs.iter().enumerate() {
        let c = coefs[k * 2];
        re += s.re * c;
        im += s.im * c;
    }
    C::new(re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn resampler_dot_avx2(hs: &[C], coefs: &[f32]) -> C {
    use std::arch::x86_64::*;
    unsafe {
        let t = hs.len();
        debug_assert_eq!(t % 8, 0);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let hp = hs.as_ptr() as *const f32;
        let cp = coefs.as_ptr();
        let mut k = 0usize;
        while k < t {
            let h0 = _mm256_loadu_ps(hp.add(k * 2));
            let c0 = _mm256_loadu_ps(cp.add(k * 2));
            let h1 = _mm256_loadu_ps(hp.add((k + 4) * 2));
            let c1 = _mm256_loadu_ps(cp.add((k + 4) * 2));
            acc0 = _mm256_fmadd_ps(h0, c0, acc0);
            acc1 = _mm256_fmadd_ps(h1, c1, acc1);
            k += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s128 = _mm_add_ps(lo, hi);
        let sum = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        let mut re_im = [0f32; 2];
        _mm_storel_epi64(re_im.as_mut_ptr() as *mut __m128i, _mm_castps_si128(sum));
        C::new(re_im[0], re_im[1])
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn resampler_dot2_avx2(hs1: &[C], coefs1: &[f32], hs2: &[C], coefs2: &[f32]) -> (C, C) {
    use std::arch::x86_64::*;
    unsafe {
        let t = hs1.len();
        debug_assert_eq!(t % 8, 0);
        debug_assert_eq!(hs2.len(), t);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let hp1 = hs1.as_ptr() as *const f32;
        let cp1 = coefs1.as_ptr();
        let hp2 = hs2.as_ptr() as *const f32;
        let cp2 = coefs2.as_ptr();
        let mut k = 0usize;
        while k < t {
            let h1a = _mm256_loadu_ps(hp1.add(k * 2));
            let c1a = _mm256_loadu_ps(cp1.add(k * 2));
            let h2a = _mm256_loadu_ps(hp2.add(k * 2));
            let c2a = _mm256_loadu_ps(cp2.add(k * 2));
            let h1b = _mm256_loadu_ps(hp1.add((k + 4) * 2));
            let c1b = _mm256_loadu_ps(cp1.add((k + 4) * 2));
            let h2b = _mm256_loadu_ps(hp2.add((k + 4) * 2));
            let c2b = _mm256_loadu_ps(cp2.add((k + 4) * 2));
            a0 = _mm256_fmadd_ps(h1a, c1a, a0);
            b0 = _mm256_fmadd_ps(h2a, c2a, b0);
            a1 = _mm256_fmadd_ps(h1b, c1b, a1);
            b1 = _mm256_fmadd_ps(h2b, c2b, b1);
            k += 8;
        }
        let reduce = |acc0: __m256, acc1: __m256| -> C {
            let acc = _mm256_add_ps(acc0, acc1);
            let lo = _mm256_castps256_ps128(acc);
            let hi = _mm256_extractf128_ps(acc, 1);
            let s128 = _mm_add_ps(lo, hi);
            let sum = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
            let mut re_im = [0f32; 2];
            _mm_storel_epi64(re_im.as_mut_ptr() as *mut __m128i, _mm_castps_si128(sum));
            C::new(re_im[0], re_im[1])
        };
        (reduce(a0, a1), reduce(b0, b1))
    }
}

// ---------------------------------------------------------------------------
// DVB-T mode tables (EN 300 744)
// ---------------------------------------------------------------------------

/// Nominal sample rate for an 8 MHz DVB-T channel: 64/7 MHz.
pub const SAMPLE_RATE_8MHZ: f64 = 64_000_000.0 / 7.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Mode2k,
    Mode8k,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardInterval {
    Gi1_32,
    Gi1_16,
    Gi1_8,
    Gi1_4,
}

impl GuardInterval {
    pub fn label(self) -> &'static str {
        match self {
            GuardInterval::Gi1_32 => "1/32",
            GuardInterval::Gi1_16 => "1/16",
            GuardInterval::Gi1_8 => "1/8",
            GuardInterval::Gi1_4 => "1/4",
        }
    }
    fn guard_samples(self, nfft: usize) -> usize {
        match self {
            GuardInterval::Gi1_32 => nfft / 32,
            GuardInterval::Gi1_16 => nfft / 16,
            GuardInterval::Gi1_8 => nfft / 8,
            GuardInterval::Gi1_4 => nfft / 4,
        }
    }
    fn from_tps(bits: u32) -> Option<Self> {
        match bits & 3 {
            0 => Some(GuardInterval::Gi1_32),
            1 => Some(GuardInterval::Gi1_16),
            2 => Some(GuardInterval::Gi1_8),
            3 => Some(GuardInterval::Gi1_4),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constellation {
    Qpsk,
    Qam16,
    Qam64,
}

impl Constellation {
    pub fn bits_per_symbol(self) -> usize {
        match self {
            Constellation::Qpsk => 2,
            Constellation::Qam16 => 4,
            Constellation::Qam64 => 6,
        }
    }
    /// Number of PAM levels per I/Q axis (2, 4 or 8).
    pub fn levels_per_axis(self) -> u32 {
        1 << (self.bits_per_symbol() / 2)
    }
    pub fn label(self) -> &'static str {
        match self {
            Constellation::Qpsk => "QPSK",
            Constellation::Qam16 => "16-QAM",
            Constellation::Qam64 => "64-QAM",
        }
    }
    fn from_tps(bits: u32) -> Option<Self> {
        match bits & 3 {
            0 => Some(Constellation::Qpsk),
            1 => Some(Constellation::Qam16),
            2 => Some(Constellation::Qam64),
            _ => None,
        }
    }
}

/// Scale from an equalised DVB-T cell to the integer PAM grid
/// (QPSK ±1, 16-QAM ±1/±3, 64-QAM ±1/±3/±5/±7).
fn constellation_grid_scale(constellation: Constellation) -> f32 {
    match constellation {
        Constellation::Qpsk => std::f32::consts::SQRT_2,
        Constellation::Qam16 => (10.0f32).sqrt(),
        Constellation::Qam64 => (42.0f32).sqrt(),
    }
}

/// Nearest ideal PAM level on the integer grid for `levels` per axis.
fn nearest_grid_level(value: f32, levels: u32) -> f32 {
    let max_index = levels.saturating_sub(1) as f32;
    let max_level = max_index;
    let index = ((value + max_level) * 0.5).round().clamp(0.0, max_index);
    2.0 * index - max_level
}

/// Constellation snapshot for live receiver diagnostics.
#[derive(Clone, Debug)]
pub struct DvbTConstellation {
    pub constellation: Constellation,
    /// Modulation error ratio estimated from the equalised grid, in dB.
    pub mer_db: f32,
    /// Equalised points in integer PAM grid units.
    pub points: Vec<(f32, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeRate {
    Rate1_2,
    Rate2_3,
    Rate3_4,
    Rate5_6,
    Rate7_8,
}

impl CodeRate {
    pub fn label(self) -> &'static str {
        match self {
            CodeRate::Rate1_2 => "1/2",
            CodeRate::Rate2_3 => "2/3",
            CodeRate::Rate3_4 => "3/4",
            CodeRate::Rate5_6 => "5/6",
            CodeRate::Rate7_8 => "7/8",
        }
    }
    fn from_tps(bits: u32) -> Option<Self> {
        match bits & 7 {
            0 => Some(CodeRate::Rate1_2),
            1 => Some(CodeRate::Rate2_3),
            2 => Some(CodeRate::Rate3_4),
            3 => Some(CodeRate::Rate5_6),
            4 => Some(CodeRate::Rate7_8),
            _ => None,
        }
    }
    /// Mother-code output pairs per `period` input bits and which mother
    /// outputs are transmitted (Table 2 of EN 300 744): `punct_x` and
    /// `punct_y` have `period` entries.
    fn puncture_pattern(self) -> (&'static [u8], &'static [u8]) {
        match self {
            CodeRate::Rate1_2 => (&[1], &[1]),
            CodeRate::Rate2_3 => (&[1, 0], &[1, 1]),
            CodeRate::Rate3_4 => (&[1, 0, 1], &[1, 1, 0]),
            CodeRate::Rate5_6 => (&[1, 0, 1, 0, 1], &[1, 1, 0, 1, 0]),
            CodeRate::Rate7_8 => (&[1, 0, 0, 0, 1, 0, 1], &[1, 1, 1, 1, 0, 1, 0]),
        }
    }
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Mode2k => "2K",
            Mode::Mode8k => "8K",
        }
    }
    pub fn nfft(self) -> usize {
        match self {
            Mode::Mode2k => 2048,
            Mode::Mode8k => 8192,
        }
    }
    pub fn kmax(self) -> usize {
        match self {
            Mode::Mode2k => 1704,
            Mode::Mode8k => 6816,
        }
    }
    pub fn center(self) -> i32 {
        (self.kmax() / 2) as i32
    }
    pub fn num_carriers(self) -> usize {
        self.kmax() + 1
    }
    pub fn num_data(self) -> usize {
        match self {
            Mode::Mode2k => 1512,
            Mode::Mode8k => 6048,
        }
    }
    fn tps_carriers(self) -> &'static [u16] {
        match self {
            Mode::Mode2k => &TPS_2K,
            Mode::Mode8k => &TPS_8K,
        }
    }
    fn continual_pilots(self) -> &'static [u16] {
        match self {
            Mode::Mode2k => &CONT_2K,
            Mode::Mode8k => &CONT_8K,
        }
    }
}

const CONT_2K: [u16; 45] = [
    0, 48, 54, 87, 141, 156, 192, 201, 255, 279, 282, 333, 432, 450, 483, 525, 531, 618, 636, 714,
    759, 765, 780, 804, 873, 888, 918, 939, 942, 969, 984, 1050, 1101, 1107, 1110, 1137, 1140,
    1146, 1206, 1269, 1323, 1377, 1491, 1683, 1704,
];
const CONT_8K: [u16; 177] = [
    0, 48, 54, 87, 141, 156, 192, 201, 255, 279, 282, 333, 432, 450, 483, 525, 531, 618, 636, 714,
    759, 765, 780, 804, 873, 888, 918, 939, 942, 969, 984, 1050, 1101, 1107, 1110, 1137, 1140,
    1146, 1206, 1269, 1323, 1377, 1491, 1683, 1704, 1752, 1758, 1791, 1845, 1860, 1896, 1905, 1959,
    1983, 1986, 2037, 2136, 2154, 2187, 2229, 2235, 2322, 2340, 2418, 2463, 2469, 2484, 2508, 2577,
    2592, 2622, 2643, 2646, 2673, 2688, 2754, 2805, 2811, 2814, 2841, 2844, 2850, 2910, 2973, 3027,
    3081, 3195, 3387, 3408, 3456, 3462, 3495, 3549, 3564, 3600, 3609, 3663, 3687, 3690, 3741, 3840,
    3858, 3891, 3933, 3939, 4026, 4044, 4122, 4167, 4173, 4188, 4212, 4281, 4296, 4326, 4347, 4350,
    4377, 4392, 4458, 4509, 4515, 4518, 4545, 4548, 4554, 4614, 4677, 4731, 4785, 4899, 5091, 5112,
    5160, 5166, 5199, 5253, 5268, 5304, 5313, 5367, 5391, 5394, 5445, 5544, 5562, 5595, 5637, 5643,
    5730, 5748, 5826, 5871, 5877, 5892, 5916, 5985, 6000, 6030, 6051, 6054, 6081, 6096, 6162, 6213,
    6219, 6222, 6249, 6252, 6258, 6318, 6381, 6435, 6489, 6603, 6795, 6816,
];
const TPS_2K: [u16; 17] = [
    34, 50, 209, 346, 413, 569, 595, 688, 790, 901, 1073, 1219, 1262, 1286, 1469, 1594, 1687,
];
const TPS_8K: [u16; 68] = [
    34, 50, 209, 346, 413, 569, 595, 688, 790, 901, 1073, 1219, 1262, 1286, 1469, 1594, 1687, 1738,
    1754, 1913, 2050, 2117, 2273, 2299, 2392, 2494, 2605, 2777, 2923, 2966, 2990, 3173, 3298, 3391,
    3442, 3458, 3617, 3754, 3821, 3977, 4003, 4096, 4198, 4309, 4481, 4627, 4670, 4694, 4877, 5002,
    5095, 5146, 5162, 5321, 5458, 5525, 5681, 5707, 5800, 5902, 6013, 6185, 6331, 6374, 6398, 6581,
    6706, 6799,
];

/// Reference-sequence PRBS `w_k` (X^11+X^2+1, all-ones start), one bit per
/// active carrier k = 0..=kmax.
fn pilot_prbs(mode: Mode) -> Vec<u8> {
    let n = mode.num_carriers();
    let mut out = vec![1u8; n];
    for k in 11..n {
        out[k] = out[k - 9] ^ out[k - 11];
    }
    out
}

// ---------------------------------------------------------------------------
// TPS
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hierarchy {
    NonHierarchical,
    Alpha(u8),
    Reserved(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpsInfo {
    pub mode: Mode,
    pub guard: GuardInterval,
    pub constellation: Constellation,
    pub hierarchy: Hierarchy,
    pub code_rate_hp: CodeRate,
    pub code_rate_lp: CodeRate,
    pub cell_id: Option<u16>,
    /// 1..=4 within the super-frame.
    pub frame_number: u8,
    pub length_bits: u8,
}

/// BCH(67,53,t=2) parity check: `bits` are s1..s67 (67 bits, MSB first).
fn tps_bch_ok(bits: &[u8; 67]) -> bool {
    // h(x) = x^14 + x^9 + x^8 + x^6 + x^5 + x^4 + x^2 + x + 1
    const GEN: u32 =
        (1 << 14) | (1 << 9) | (1 << 8) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 2) | (1 << 1) | 1;
    let mut val: u128 = 0;
    for &b in &bits[..53] {
        val = (val << 1) | b as u128;
    }
    val <<= 14;
    let gpoly = GEN as u128;
    for i in (14..=66).rev() {
        if (val >> i) & 1 != 0 {
            val ^= gpoly << (i - 14);
        }
    }
    let mut parity = 0u16;
    for &b in &bits[53..67] {
        parity = (parity << 1) | b as u16;
    }
    val as u16 == parity
}

/// Decode one TPS DBPSK bit from the differential dot product and the
/// symbol-to-symbol common phase estimated from the continual pilots.
fn tps_dbpsk_bit(dot: C, corr: C) -> u8 {
    let corrected = if corr.norm_sqr() > 1e-12 {
        dot.mul(corr.conj()).re
    } else {
        dot.re
    };
    if corrected < 0.0 { 1u8 } else { 0u8 }
}

const TPS_SYNC_A: u16 = 0x35EE; // 0011010111101110, frames 1 and 3
const TPS_SYNC_B: u16 = 0xCA11; // 1100101000010001, frames 2 and 4

// ---------------------------------------------------------------------------
// Inner FEC: soft demapping, deinterleavers, depuncturing, Viterbi
// ---------------------------------------------------------------------------

#[inline]
fn parity8(x: u8) -> u8 {
    (x.count_ones() & 1) as u8
}

/// Soft demap an equalised constellation point into `v` soft bits, positive
/// meaning bit 0.  Output order is y0..y(v-1) of the OFDM cell word.
///
/// This is the exact Max-Log (min-distance difference) LLR for the regular
/// Gray-mapped DVB-T grids.  For each axis the difference between the nearest
/// level of each bit value is linear in the coordinate between level
/// midpoints, so it reduces to a few branch-free arithmetic operations rather
/// than searching all 8 PAM levels per bit.
#[inline]
fn demap_axis(value: f32, constellation: Constellation, bit: usize) -> f32 {
    // Branchless form of the piecewise-linear LLR curves (branchy versions
    // mispredict on random 64-QAM data).
    match constellation {
        Constellation::Qpsk => 4.0 * value,
        Constellation::Qam16 => {
            let a = value.abs();
            match bit {
                0 => (4.0 * a + 4.0 * (a - 2.0).max(0.0)).copysign(value),
                _ => 4.0 * a - 8.0,
            }
        }
        Constellation::Qam64 => {
            let a = value.abs();
            match bit {
                0 => {
                    let m = 4.0 * a
                        + 4.0 * (a - 2.0).max(0.0)
                        + 4.0 * (a - 4.0).max(0.0)
                        + 4.0 * (a - 6.0).max(0.0);
                    m.copysign(value)
                }
                1 => 8.0 * a - 24.0 + 4.0 * (a - 6.0).max(0.0) - 4.0 * (a - 2.0).max(0.0),
                _ => 8.0 - 4.0 * a + 8.0 * (a - 4.0).max(0.0),
            }
        }
    }
}

#[inline]
fn demap_soft_into(z: C, constellation: Constellation, dst: *mut f32) {
    // Normalise to the integer PAM grids of EN 300 744 figure 9a.
    let scale = match constellation {
        Constellation::Qpsk => std::f32::consts::SQRT_2,
        Constellation::Qam16 => (10.0f32).sqrt(),
        Constellation::Qam64 => (42.0f32).sqrt(),
    };
    let i = z.re * scale;
    let q = z.im * scale;
    // SAFETY: callers allocate at least bits_per_symbol() slots at `dst`.
    unsafe {
        match constellation {
            Constellation::Qpsk => {
                dst.add(0).write(demap_axis(i, constellation, 0));
                dst.add(1).write(demap_axis(q, constellation, 0));
            }
            Constellation::Qam16 => {
                dst.add(0).write(demap_axis(i, constellation, 0));
                dst.add(1).write(demap_axis(q, constellation, 0));
                dst.add(2).write(demap_axis(i, constellation, 1));
                dst.add(3).write(demap_axis(q, constellation, 1));
            }
            Constellation::Qam64 => {
                dst.add(0).write(demap_axis(i, constellation, 0));
                dst.add(1).write(demap_axis(q, constellation, 0));
                dst.add(2).write(demap_axis(i, constellation, 1));
                dst.add(3).write(demap_axis(q, constellation, 1));
                dst.add(4).write(demap_axis(i, constellation, 2));
                dst.add(5).write(demap_axis(q, constellation, 2));
            }
        }
    }
}

#[cfg(test)]
#[inline]
fn demap_soft(z: C, constellation: Constellation, out: &mut Vec<f32>) {
    let v = constellation.bits_per_symbol();
    out.clear();
    out.reserve(v);
    demap_soft_into(z, constellation, out.as_mut_ptr());
    unsafe { out.set_len(v) };
}

// (level, gray code bits MSB..LSB) for one axis; sign bit is MSB.
#[cfg(test)]
const QAM16_LEVELS: [(f32, u8); 4] = [(-3.0, 2), (-1.0, 3), (1.0, 1), (3.0, 0)];
#[cfg(test)]
const QAM64_LEVELS: [(f32, u8); 8] = [
    (-7.0, 4),
    (-5.0, 5),
    (-3.0, 7),
    (-1.0, 6),
    (1.0, 2),
    (3.0, 3),
    (5.0, 1),
    (7.0, 0),
];

/// DVB-T symbol interleaver permutation H(q) for q = 0..Nmax-1.
fn symbol_interleaver_perm(mode: Mode) -> Vec<u16> {
    let nfft = mode.nfft();
    let nmax = mode.num_data();
    let nr = nfft.trailing_zeros(); // 11 for 2K, 13 for 8K
    let mut perm = Vec::with_capacity(nmax);
    let mut rp: u32 = 0; // R'_i, bits [Nr-2..0]
    let mut q = 0usize;
    for i in 0..nfft {
        if i == 2 {
            rp = 1;
        } else if i > 2 {
            let fb = if nfft == 2048 {
                ((rp >> 0) ^ (rp >> 3)) & 1
            } else {
                ((rp >> 0) ^ (rp >> 1) ^ (rp >> 4) ^ (rp >> 6)) & 1
            };
            rp = (rp >> 1) | (fb << (nr - 2));
        }
        // Permute R'_i bits to R_i (Table 3a/3b of EN 300 744).
        let mut ri: u32 = 0;
        if nfft == 2048 {
            // R'i bit positions [9..0] -> Ri positions [0,7,5,1,8,2,6,9,3,4]
            const SRC: [u32; 10] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
            const DST: [u32; 10] = [0, 7, 5, 1, 8, 2, 6, 9, 3, 4];
            for c in 0..10 {
                if (rp >> SRC[c]) & 1 != 0 {
                    ri |= 1 << DST[c];
                }
            }
        } else {
            const SRC: [u32; 12] = [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
            const DST: [u32; 12] = [5, 11, 3, 0, 10, 8, 6, 9, 2, 4, 1, 7];
            for c in 0..12 {
                if (rp >> SRC[c]) & 1 != 0 {
                    ri |= 1 << DST[c];
                }
            }
        }
        let h = ((i as u32 & 1) << (nr - 1)) + ri + 0; // ri already holds the lower Nr-1 bit permutation
        let h = h as usize;
        if h < nmax {
            perm.push(h as u16);
            q += 1;
            if q == nmax {
                break;
            }
        }
    }
    debug_assert_eq!(perm.len(), nmax);
    perm
}

/// Inverse symbol deinterleaver + bit deinterleaver + inverse demultiplexer.
/// `soft` holds demapped bits for data carriers q=0..Nmax-1 in carrier order,
/// `v` bits per carrier. Returns the coded-bit sequence x in stream order.
fn deinterleave_symbol(
    soft: &[f32],
    constellation: Constellation,
    l: usize,
    perm: &[u16],
    inv_perm: &[u16],
    out: &mut Vec<f32>,
) {
    let v = constellation.bits_per_symbol();
    let nmax = perm.len();
    debug_assert_eq!(soft.len(), nmax * v);
    const OFFS: [usize; 6] = [0, 63, 105, 42, 21, 84];
    let demux_map: &[usize] = match constellation {
        Constellation::Qpsk => &[0, 1],
        Constellation::Qam16 => &[0, 2, 1, 3],
        Constellation::Qam64 => &[0, 2, 4, 1, 3, 5],
    };
    let total = nmax * v;
    out.clear();
    out.reserve(total);
    let dst = out.as_mut_ptr();
    // The stream rotation and demultiplexer are a fixed permutation of the
    // 126-symbol group, so read directly from `soft` into `out` instead of
    // staging two 6x126 arrays per group.  SAFETY: every one of the `total`
    // slots is written before set_len.
    let table = if l % 2 == 0 { perm } else { inv_perm };
    unsafe {
        let mut o = 0usize;
        for g in 0..nmax / 126 {
            let base = g * 126;
            for do_ in 0..126 {
                for r in 0..v {
                    let e = demux_map[r];
                    let off = OFFS[e];
                    let w = if do_ >= off {
                        do_ - off
                    } else {
                        do_ + 126 - off
                    };
                    let p = table[base + w] as usize;
                    dst.add(o).write(soft[p * v + e]);
                    o += 1;
                }
            }
        }
        out.set_len(total);
    }
}

/// Depuncture a symbol's coded soft bits into mother-code X/Y pairs.
fn depuncture(coded: &[f32], rate: CodeRate, out: &mut Vec<f32>) {
    let (px, py) = rate.puncture_pattern();
    let period = px.len();
    out.clear();
    // Number of mother-code input bits is coded bits * rate numerator/denominator.
    let kept_per_period = px.iter().sum::<u8>() + py.iter().sum::<u8>();
    debug_assert_eq!(
        kept_per_period as usize * 2,
        2 * (px.len() - px.iter().filter(|&&x| x == 0).count())
            + 2 * (py.len() - py.iter().filter(|&&x| x == 0).count())
    );
    let cycles = coded.len() / kept_per_period as usize;
    debug_assert_eq!(cycles * kept_per_period as usize, coded.len());
    let total = cycles * period * 2;
    out.reserve(total);
    let dst = out.as_mut_ptr();
    let mut idx = 0usize;
    let mut o = 0usize;
    // SAFETY: the nested loop writes exactly `total` values before set_len.
    unsafe {
        for _ in 0..cycles {
            for k in 0..period {
                if px[k] != 0 {
                    dst.add(o).write(coded[idx]);
                    idx += 1;
                } else {
                    dst.add(o).write(0.0);
                }
                o += 1;
                if py[k] != 0 {
                    dst.add(o).write(coded[idx]);
                    idx += 1;
                } else {
                    dst.add(o).write(0.0);
                }
                o += 1;
            }
        }
        debug_assert_eq!(o, total);
        out.set_len(total);
    }
    debug_assert_eq!(idx, coded.len());
}

/// Streaming soft-decision Viterbi decoder for the DVB-T inner code:
/// K = 7, rate 1/2, G1 = 171(oct) for X, G2 = 133(oct) for Y.
struct Viterbi {
    /// Branch output codes (X<<1|Y) for the two predecessors of each next
    /// state: predecessor p=0 uses w=ns, p=1 uses w=ns|64.
    code0: [u8; 64],
    code1: [u8; 64],
    metrics: [i32; 64],
    next_metrics: [i32; 64],
    decisions: Vec<u64>,
    /// Reusable traceback output buffer; avoids a 512-byte allocation per
    /// decoded block.
    tb: Vec<u8>,
    block_len: usize,
    since_norm: usize,
}

impl Viterbi {
    fn new() -> Self {
        let mut outputs = [[0u8; 2]; 128];
        // Our shift register holds the newest input bit in bit 0, whereas
        // the generator polynomials are conventionally written with the
        // current input in the MSB, so the 7-bit tap masks are reversed:
        // 171(oct) reversed = 117(oct), 133(oct) reversed = 155(oct).
        for (w, o) in outputs.iter_mut().enumerate() {
            o[0] = parity8((w as u8) & 0o117);
            o[1] = parity8((w as u8) & 0o155);
        }
        let mut code0 = [0u8; 64];
        let mut code1 = [0u8; 64];
        for ns in 0..64 {
            code0[ns] = (outputs[ns][0] << 1) | outputs[ns][1];
            code1[ns] = (outputs[ns | 64][0] << 1) | outputs[ns | 64][1];
        }
        Viterbi {
            code0,
            code1,
            metrics: [0; 64],
            next_metrics: [0; 64],
            decisions: Vec::with_capacity(1024),
            tb: Vec::with_capacity(1024),
            block_len: 512,
            since_norm: 0,
        }
    }

    fn reset(&mut self) {
        self.metrics = [0; 64];
        self.decisions.clear();
        self.since_norm = 0;
    }

    /// Feed one depunctured soft pair (X, Y); append decoded bits to `out`
    /// whenever a traceback block completes.
    fn feed(&mut self, sx: f32, sy: f32, out: &mut Vec<u8>) {
        self.step_scalar(sx, sy);
        if self.decisions.len() >= self.block_len {
            self.traceback(out);
        }
    }

    /// Feed a batch of depunctured soft pairs (`mother` is X,Y interleaved).
    fn feed_many(&mut self, mother: &[f32], out: &mut Vec<u8>) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { self.feed_many_avx2(mother, out) };
                return;
            }
        }
        for pair in mother.chunks_exact(2) {
            self.feed(pair[0], pair[1], out);
        }
    }

    #[inline(always)]
    fn step_scalar(&mut self, sx: f32, sy: f32) {
        let sx = (sx.clamp(-8192.0, 8192.0) * 64.0) as i32;
        let sy = (sy.clamp(-8192.0, 8192.0) * 64.0) as i32;
        let bm = [sx + sy, sx - sy, -sx + sy, -sx - sy];
        let mut dec = 0u64;
        let m = &self.metrics;
        let nm = &mut self.next_metrics;
        for ns in 0..64usize {
            let m0 = m[ns >> 1] + bm[self.code0[ns] as usize];
            let m1 = m[(ns >> 1) | 32] + bm[self.code1[ns] as usize];
            let take1 = m1 > m0;
            nm[ns] = if take1 { m1 } else { m0 };
            dec |= (take1 as u64) << ns;
        }
        self.metrics = self.next_metrics;
        self.decisions.push(dec);
        self.since_norm += 1;
        if self.since_norm >= 256 {
            let max = *self.metrics.iter().max().unwrap_or(&0);
            for v in self.metrics.iter_mut() {
                *v -= max;
            }
            self.since_norm = 0;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn feed_many_avx2(&mut self, mother: &[f32], out: &mut Vec<u8>) {
        use std::arch::x86_64::*;
        unsafe {
            let dup_lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
            let dup_hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
            let mut c0 = [_mm256_setzero_si256(); 8];
            let mut c1 = [_mm256_setzero_si256(); 8];
            for blk in 0..8usize {
                let mut v0 = [0i32; 8];
                let mut v1 = [0i32; 8];
                for l in 0..8 {
                    v0[l] = self.code0[blk * 8 + l] as i32;
                    v1[l] = self.code1[blk * 8 + l] as i32;
                }
                c0[blk] = _mm256_loadu_si256(v0.as_ptr() as *const __m256i);
                c1[blk] = _mm256_loadu_si256(v1.as_ptr() as *const __m256i);
            }
            // Ping-pong metric buffers: avoids copying 64 metrics per decoded bit.
            let mut bufs = [[0i32; 64]; 2];
            bufs[0] = self.metrics;
            let mut cur = 0usize;
            let pairs = mother.len() / 2;
            let clamp_lo = _mm256_set1_ps(-8192.0);
            let clamp_hi = _mm256_set1_ps(8192.0);
            let scale64 = _mm256_set1_ps(64.0);
            let split_idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
            // Run tight chunks between normalisation and traceback boundaries so
            // the per-step counters and decision-buffer capacity checks are
            // outside the butterfly loop.
            let mut remaining = self.block_len.saturating_sub(self.decisions.len()).max(1);
            let mut norm_left = 256usize.saturating_sub(self.since_norm).max(1);
            self.decisions.reserve(pairs + 1);
            let mut idx = 0usize;
            while idx < pairs {
                let chunk = (pairs - idx).min(remaining).min(norm_left);
                let dlen = self.decisions.len();
                let dp = self.decisions.as_mut_ptr().add(dlen);
                let base = bufs.as_mut_ptr();
                let mut j = 0usize;
                while j < chunk {
                    let batch = (chunk - j).min(8);
                    let mut sxs = [0i32; 8];
                    let mut sys = [0i32; 8];
                    if batch == 8 {
                        // Clamp, scale and convert eight interleaved (X, Y) soft
                        // pairs to integer branch-metric inputs at once.
                        let pp = mother.as_ptr().add((idx + j) * 2);
                        let a = _mm256_loadu_ps(pp);
                        let b = _mm256_loadu_ps(pp.add(8));
                        let re = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a, b, 0x88), split_idx);
                        let im = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a, b, 0xDD), split_idx);
                        let rx = _mm256_mul_ps(
                            _mm256_min_ps(clamp_hi, _mm256_max_ps(clamp_lo, re)),
                            scale64,
                        );
                        let ry = _mm256_mul_ps(
                            _mm256_min_ps(clamp_hi, _mm256_max_ps(clamp_lo, im)),
                            scale64,
                        );
                        _mm256_storeu_si256(
                            sxs.as_mut_ptr() as *mut __m256i,
                            _mm256_cvttps_epi32(rx),
                        );
                        _mm256_storeu_si256(
                            sys.as_mut_ptr() as *mut __m256i,
                            _mm256_cvttps_epi32(ry),
                        );
                    } else {
                        for b_i in 0..batch {
                            let mi = idx + j + b_i;
                            sxs[b_i] = (mother[mi * 2].clamp(-8192.0, 8192.0) * 64.0)
                                .to_int_unchecked::<i32>();
                            sys[b_i] = (mother[mi * 2 + 1].clamp(-8192.0, 8192.0) * 64.0)
                                .to_int_unchecked::<i32>();
                        }
                    }
                    for b_i in 0..batch {
                        let sx = sxs[b_i];
                        let sy = sys[b_i];
                        let bmvec =
                            _mm256_setr_epi32(sx + sy, sx - sy, -sx + sy, -sx - sy, 0, 0, 0, 0);
                        let mut dec = 0u64;
                        let mp = (*base.add(cur)).as_ptr();
                        let np = (*base.add(cur ^ 1)).as_mut_ptr();
                        for g in 0..4usize {
                            let v0 = _mm256_loadu_si256(mp.add(g * 8) as *const __m256i);
                            let v1 = _mm256_loadu_si256(mp.add(32 + g * 8) as *const __m256i);
                            let p0a = _mm256_permutevar8x32_epi32(v0, dup_lo);
                            let p0b = _mm256_permutevar8x32_epi32(v0, dup_hi);
                            let p1a = _mm256_permutevar8x32_epi32(v1, dup_lo);
                            let p1b = _mm256_permutevar8x32_epi32(v1, dup_hi);
                            let b0a = _mm256_permutevar8x32_epi32(bmvec, c0[g * 2]);
                            let b1a = _mm256_permutevar8x32_epi32(bmvec, c1[g * 2]);
                            let b0b = _mm256_permutevar8x32_epi32(bmvec, c0[g * 2 + 1]);
                            let b1b = _mm256_permutevar8x32_epi32(bmvec, c1[g * 2 + 1]);
                            let m0a = _mm256_add_epi32(p0a, b0a);
                            let m1a = _mm256_add_epi32(p1a, b1a);
                            let m0b = _mm256_add_epi32(p0b, b0b);
                            let m1b = _mm256_add_epi32(p1b, b1b);
                            let cmpa = _mm256_cmpgt_epi32(m1a, m0a);
                            let cmpb = _mm256_cmpgt_epi32(m1b, m0b);
                            let mxa = _mm256_max_epi32(m0a, m1a);
                            let mxb = _mm256_max_epi32(m0b, m1b);
                            _mm256_storeu_si256(np.add(g * 16) as *mut __m256i, mxa);
                            _mm256_storeu_si256(np.add(g * 16 + 8) as *mut __m256i, mxb);
                            let ma = _mm256_movemask_ps(_mm256_castsi256_ps(cmpa)) as u64;
                            let mb = _mm256_movemask_ps(_mm256_castsi256_ps(cmpb)) as u64;
                            dec |= ma << (g * 16);
                            dec |= mb << (g * 16 + 8);
                        }
                        dp.add(j + b_i).write(dec);
                        cur ^= 1;
                    }
                    j += batch;
                }
                self.decisions.set_len(dlen + chunk);
                idx += chunk;
                remaining -= chunk;
                norm_left -= chunk;
                if norm_left == 0 {
                    let max = *bufs[cur].iter().max().unwrap_or(&0);
                    for v in bufs[cur].iter_mut() {
                        *v -= max;
                    }
                    norm_left = 256;
                }
                if remaining == 0 {
                    let cur_metrics = bufs[cur];
                    self.traceback_with(&cur_metrics, out);
                    remaining = self.block_len;
                }
            }
            self.metrics = bufs[cur];
            self.since_norm = if norm_left == 256 { 0 } else { 256 - norm_left };
        }
    }

    fn traceback(&mut self, out: &mut Vec<u8>) {
        let metrics = self.metrics;
        self.traceback_with(&metrics, out);
    }

    fn traceback_with(&mut self, metrics: &[i32; 64], out: &mut Vec<u8>) {
        let len = self.decisions.len();
        if len == 0 {
            return;
        }
        let mut state = 0usize;
        let mut best = i32::MIN;
        for (s, &m) in metrics.iter().enumerate() {
            if m > best {
                best = m;
                state = s;
            }
        }
        let decisions = &self.decisions;
        self.tb.clear();
        self.tb.resize(len, 0);
        for idx in (0..len).rev() {
            let dec = decisions[idx];
            self.tb[idx] = (state & 1) as u8;
            let p = ((dec >> state) & 1) as usize;
            state = (state >> 1) | (p << 5);
        }
        out.extend_from_slice(&self.tb);
        self.decisions.clear();
    }
}

// ---------------------------------------------------------------------------
// Outer FEC: convolutional deinterleaver, RS(204,188), descrambler
// ---------------------------------------------------------------------------

enum RsOutcome {
    Pending,
    Packet([u8; 188]),
    Failed,
}

struct OuterDeinterleaver {
    /// Fixed ring buffers: branch j delays by `(DEPTH - 1 - j) * M` bytes.
    fifos: [[u8; Self::MAX_DELAY]; Self::DEPTH],
    fifo_pos: [usize; Self::DEPTH],
    fifo_len: [usize; Self::DEPTH],
    in_col: usize,
    delay_left: u32,
    rs_buf: [u8; Self::RS_LEN],
    rs_len: usize,
}

impl OuterDeinterleaver {
    const DEPTH: usize = 12;
    const M: usize = 17;
    const RS_LEN: usize = 204;
    const MAX_DELAY: usize = (Self::DEPTH - 1) * Self::M;
    const START: u32 = (11 * Self::RS_LEN) as u32; // 2244-byte total delay

    fn new() -> Self {
        let mut fifo_len = [0usize; Self::DEPTH];
        for (j, len) in fifo_len.iter_mut().enumerate() {
            *len = (Self::DEPTH - 1 - j) * Self::M;
        }
        OuterDeinterleaver {
            fifos: [[0u8; Self::MAX_DELAY]; Self::DEPTH],
            fifo_pos: [0usize; Self::DEPTH],
            fifo_len,
            in_col: 0,
            delay_left: Self::START,
            rs_buf: [0u8; Self::RS_LEN],
            rs_len: 0,
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    /// Feed one decoded byte; returns a decoded 188-byte transport packet
    /// when an RS block completes and corrects.
    fn push(&mut self, byte: u8) -> RsOutcome {
        let j = self.in_col;
        self.in_col = if j + 1 == Self::DEPTH { 0 } else { j + 1 };
        let out = if j == Self::DEPTH - 1 {
            byte
        } else {
            let len = self.fifo_len[j];
            let pos = self.fifo_pos[j];
            let prev = self.fifos[j][pos];
            self.fifos[j][pos] = byte;
            let next = pos + 1;
            self.fifo_pos[j] = if next == len { 0 } else { next };
            prev
        };
        if self.delay_left > 0 {
            self.delay_left -= 1;
            return RsOutcome::Pending;
        }
        self.rs_buf[self.rs_len] = out;
        self.rs_len += 1;
        if self.rs_len == Self::RS_LEN {
            self.rs_len = 0;
            return match rs_decode_204(&self.rs_buf) {
                Some(pkt) => RsOutcome::Packet(pkt),
                None => RsOutcome::Failed,
            };
        }
        RsOutcome::Pending
    }
}

struct Gf256 {
    exp: [u8; 512],
    log: [u8; 256],
}

impl Gf256 {
    fn new() -> Self {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        for i in 0..255 {
            exp[i] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        Gf256 { exp, log }
    }
    #[inline]
    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }
    #[inline]
    fn inv(&self, a: u8) -> u8 {
        debug_assert_ne!(a, 0);
        self.exp[255 - self.log[a as usize] as usize]
    }
}

fn gf256() -> &'static Gf256 {
    use std::sync::OnceLock;
    static GF: OnceLock<Gf256> = OnceLock::new();
    GF.get_or_init(Gf256::new)
}

/// Reed-Solomon RS(204,188,t=8) decoder over GF(256) with primitive
/// polynomial x^8+x^4+x^3+x^2+1 and generator roots alpha^0..alpha^15.
/// Per-syndrome multiplication tables: `mul[i][v] = v * alpha^i` in GF(256).
/// The common no-error path then computes all 16 syndromes with one table
/// lookup per byte instead of a log/exp multiply.
struct RsTables {
    mul: [[u8; 256]; 16],
}

fn rs_tables() -> &'static RsTables {
    use std::sync::OnceLock;
    static TABLES: OnceLock<RsTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let gf = gf256();
        let mut mul = [[0u8; 256]; 16];
        for (i, table) in mul.iter_mut().enumerate() {
            for v in 1..256usize {
                table[v] = gf.exp[gf.log[v] as usize + i];
            }
        }
        RsTables { mul }
    })
}

fn rs_syndromes(cw: &[u8; 204], tab: &RsTables) -> [u8; 16] {
    let mut syn = [0u8; 16];
    // Interleave the 16 independent Horner chains per byte so the CPU can
    // overlap their table-lookup latencies.
    for &b in cw.iter() {
        for i in 0..16usize {
            // SAFETY: i < 16, and syn[i] is a u8 so always within 0..256.
            unsafe {
                let s = syn.get_unchecked_mut(i);
                *s = *tab.mul.get_unchecked(i).get_unchecked(*s as usize) ^ b;
            }
        }
    }
    syn
}

fn rs_decode_204(cw: &[u8; 204]) -> Option<[u8; 188]> {
    let gf = gf256();
    let tables = rs_tables();
    let mut syn = rs_syndromes(cw, tables);
    let has_err = syn.iter().any(|&v| v != 0);
    let mut out = [0u8; 188];
    out.copy_from_slice(&cw[..188]);
    if !has_err {
        return Some(out);
    }
    // Berlekamp-Massey.
    let mut c = [0u8; 17];
    let mut bpoly = [0u8; 17];
    c[0] = 1;
    bpoly[0] = 1;
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b = 1u8;
    for n in 0..16 {
        let mut d = syn[n];
        for i in 1..=l {
            d ^= gf.mul(c[i], syn[n - i]);
        }
        if d == 0 {
            m += 1;
        } else {
            let coef = gf.mul(d, gf.inv(b));
            let old_c = c;
            for i in 0..=16 - m {
                if bpoly[i] != 0 {
                    c[i + m] ^= gf.mul(coef, bpoly[i]);
                }
            }
            if 2 * l <= n {
                l = n + 1 - l;
                bpoly = old_c;
                b = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    if l == 0 || l > 8 {
        return None;
    }
    // Chien search over the 204 transmitted byte positions.
    let mut positions = Vec::with_capacity(l);
    let mut locators = Vec::with_capacity(l);
    for pos in 0..204usize {
        let x = gf.exp[(203 - pos) % 255];
        let xinv = gf.inv(x);
        let mut val = 0u8;
        for i in (0..=l).rev() {
            val = gf.mul(val, xinv) ^ c[i];
        }
        if val == 0 {
            positions.push(pos);
            locators.push(x);
        }
    }
    if positions.len() != l {
        return None;
    }
    // Omega(x) = S(x)*sigma(x) mod x^16.
    let mut omega = [0u8; 16];
    for i in 0..16 {
        let mut v = 0u8;
        for j in 0..=i.min(l) {
            v ^= gf.mul(syn[i - j], c[j]);
        }
        omega[i] = v;
    }
    let mut corrected = *cw;
    for (idx, &pos) in positions.iter().enumerate() {
        let x = locators[idx];
        let xinv = gf.inv(x);
        let mut om = 0u8;
        for i in (0..16).rev() {
            om = gf.mul(om, xinv) ^ omega[i];
        }
        // sigma'(xinv): odd-degree terms only in characteristic 2.
        let mut der = 0u8;
        let mut pow = 1u8;
        for i in 1..=l {
            if i % 2 == 1 {
                der ^= gf.mul(c[i], pow);
            }
            pow = gf.mul(pow, xinv);
        }
        if der == 0 {
            return None;
        }
        let e = gf.mul(x, gf.mul(om, gf.inv(der)));
        corrected[pos] ^= e;
    }
    // Verify syndromes are now zero.
    syn = rs_syndromes(&corrected, tables);
    if syn.iter().any(|&v| v != 0) {
        return None;
    }
    out.copy_from_slice(&corrected[..188]);
    Some(out)
}

/// DVB-T energy dispersal PRBS (1 + X^14 + X^15, init 100101010000000).
struct EnergyPrbs {
    /// 15-bit shift register; bit i is register position i+1 of figure 2.
    state: u16,
}

impl EnergyPrbs {
    fn new() -> Self {
        let init = b"100101010000000";
        let mut state = 0u16;
        for (i, &c) in init.iter().enumerate() {
            if c == b'1' {
                state |= 1 << i;
            }
        }
        EnergyPrbs { state }
    }
    #[inline]
    fn next_byte(&mut self) -> u8 {
        let mut v = 0u8;
        for _ in 0..8 {
            let fb = ((self.state >> 13) ^ (self.state >> 14)) & 1;
            self.state = ((self.state << 1) & 0x7FFF) | fb;
            v = (v << 1) | fb as u8;
        }
        v
    }
    #[inline]
    fn skip_byte(&mut self) {
        for _ in 0..8 {
            let fb = ((self.state >> 13) ^ (self.state >> 14)) & 1;
            self.state = ((self.state << 1) & 0x7FFF) | fb;
        }
    }
}

/// Transport-stream descrambler with 8-packet group synchronisation.
struct Descrambler {
    prbs: EnergyPrbs,
    group_pos: u8,
}

impl Descrambler {
    fn new() -> Self {
        Descrambler {
            prbs: EnergyPrbs::new(),
            group_pos: 8,
        }
    }
    fn reset(&mut self) {
        self.group_pos = 8;
    }

    /// Advance the 8-packet group and PRBS across a packet lost to an
    /// uncorrectable RS block.  The energy-dispersal PRBS is keyed to the
    /// packet's position in the 8-packet group, so a lost packet must still
    /// consume its 187 scrambled payload bytes; otherwise every following
    /// packet in the group is XORed with the wrong PRBS and dropped by the
    /// sync-byte check (one RS failure used to cascade into several lost
    /// packets).
    fn skip_failed(&mut self) {
        if self.group_pos >= 8 {
            return;
        }
        if self.group_pos == 0 {
            self.prbs = EnergyPrbs::new();
        } else {
            self.prbs.skip_byte();
        }
        for _ in 0..187 {
            self.prbs.skip_byte();
        }
        self.group_pos = (self.group_pos + 1) % 8;
    }

    /// Process one RS-corrected 188-byte packet; returns the descrambled
    /// packet when group synchronisation is available.
    fn push(&mut self, pkt: [u8; 188]) -> Option<[u8; 188]> {
        let sync = pkt[0];
        if sync == 0xB8 {
            self.prbs = EnergyPrbs::new();
            self.group_pos = 0;
        } else if sync != 0x47 || self.group_pos >= 8 {
            // A packet with an invalid sync byte is lost just like an RS
            // failure; keep the PRBS/group alignment if we were synced.
            if sync != 0xB8 && self.group_pos < 8 {
                self.skip_failed();
            }
            return None;
        }
        let mut out = pkt;
        out[0] = 0x47;
        if self.group_pos == 0 {
            // First packet in group: PRBS starts at the byte after sync.
        } else {
            // Subsequent packet: PRBS advances across the sync byte with
            // output disabled.
            self.prbs.skip_byte();
        }
        for b in out[1..].iter_mut() {
            *b ^= self.prbs.next_byte();
        }
        self.group_pos = (self.group_pos + 1) % 8;
        Some(out)
    }
}

/// Precomputed interpolation tap for one data carrier in a symbol phase.
#[derive(Clone, Copy)]
struct DataTap {
    k: u16,
    p0: u16,
    p1: u16,
    t: f32,
}

/// Known pilot positions and values plus data-carrier interpolation taps for
/// each symbol phase l % 4.
fn build_phase_tables(mode: Mode) -> (Vec<Vec<(u16, f32)>>, Vec<Vec<DataTap>>) {
    let kmax = mode.kmax();
    let prbs = pilot_prbs(mode);
    let cont = mode.continual_pilots();
    let tps = mode.tps_carriers();
    let mut is_tps = vec![false; kmax + 1];
    for &k in tps {
        is_tps[k as usize] = true;
    }
    let mut pilots_phase = Vec::with_capacity(4);
    let mut data_phase = Vec::with_capacity(4);
    for r in 0..4usize {
        let mut is_pilot = vec![false; kmax + 1];
        for &k in cont {
            is_pilot[k as usize] = true;
        }
        let mut k = 3 * r;
        while k <= kmax {
            is_pilot[k] = true;
            k += 12;
        }
        let pilots: Vec<(u16, f32)> = (0..=kmax)
            .filter(|&k| is_pilot[k])
            .map(|k| {
                let c = (4.0 / 3.0) * (1.0 - 2.0 * prbs[k] as f32);
                (k as u16, 1.0 / c)
            })
            .collect();
        let data_ks: Vec<u16> = (0..=kmax)
            .filter(|&k| !is_pilot[k] && !is_tps[k])
            .map(|k| k as u16)
            .collect();
        debug_assert_eq!(data_ks.len(), mode.num_data());
        // The pilot positions are fixed per phase, so the interpolation
        // weight between surrounding pilots is constant across symbols.  Pre-
        // compute it once instead of dividing for every data carrier of every
        // OFDM symbol.
        let mut data = Vec::with_capacity(data_ks.len());
        let mut pi = 0usize;
        for &k in &data_ks {
            while pi + 1 < pilots.len() && pilots[pi + 1].0 <= k {
                pi += 1;
            }
            if pi + 1 < pilots.len() {
                let k0 = pilots[pi].0 as f32;
                let k1 = pilots[pi + 1].0 as f32;
                let t = (k as f32 - k0) / (k1 - k0);
                data.push(DataTap {
                    k,
                    p0: pi as u16,
                    p1: (pi + 1) as u16,
                    t,
                });
            } else {
                data.push(DataTap {
                    k,
                    p0: pi as u16,
                    p1: pi as u16,
                    t: 0.0,
                });
            }
        }
        pilots_phase.push(pilots);
        data_phase.push(data);
    }
    (pilots_phase, data_phase)
}

/// Extract the elementary-stream payload from a transport packet payload.
/// `remaining` carries the bounded PES payload length across continuation
/// packets (`Some(0)` means the current PES ended; `None` is unbounded or no
/// active PES).  Returns `None` when the packet carries no usable payload.
pub(crate) fn pes_body<'a>(
    payload: &'a [u8],
    pusi: bool,
    remaining: &mut Option<usize>,
) -> Option<&'a [u8]> {
    if pusi {
        if payload.len() < 9 || payload[0..3] != [0, 0, 1] {
            return None;
        }
        let stream_id = payload[3];
        if !(0xC0..=0xDF).contains(&stream_id) && stream_id != 0xBD {
            return None;
        }
        // MPEG-2 PES header: '10' marker in the flags byte.
        if payload[6] & 0xC0 != 0x80 {
            return None;
        }
        let pes_len = ((payload[4] as usize) << 8) | payload[5] as usize;
        let hdr_len = payload[8] as usize;
        let start = 9 + hdr_len;
        if start > payload.len() {
            *remaining = Some(0);
            return None;
        }
        let body = &payload[start..];
        if pes_len == 0 {
            *remaining = None;
            Some(body)
        } else {
            let total = pes_len.saturating_sub(3 + hdr_len);
            let n = body.len().min(total);
            *remaining = Some(total - n);
            Some(&body[..n])
        }
    } else {
        match *remaining {
            Some(0) => None,
            Some(rem) => {
                let n = payload.len().min(rem);
                *remaining = Some(rem - n);
                Some(&payload[..n])
            }
            None => Some(payload),
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Acquiring,
    Locked,
}

#[derive(Clone, Debug)]
struct LockInfo {
    mode: Mode,
    guard: GuardInterval,
    nfft: usize,
    guard_samples: usize,
    sym_len: usize,
    /// Absolute nominal sample index of the predicted next CP start.
    next_cp: i64,
    /// Integer carrier shift in FFT bins, once measured.
    int_shift: Option<i32>,
    /// Reference window timing (symbol seq, CP start sample) for removing
    /// integer timing-tracking jumps as a phase ramp across carriers.
    /// Cached carrier phase-ramp table for `derot_offset`.
    derot_offset: f64,
    derot_table: Vec<C>,
}

const ACQ_SAMPLES: usize = 49_152;
const CP_SEARCH_RADIUS: i64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DvbTAudioCodec {
    Mp2,
    Aac,
}

/// Decoded PCM from the selected DVB-T audio service.
#[derive(Clone, Debug)]
pub struct DvbTAudio {
    /// Approximate stream time when this chunk was decoded, in seconds.
    pub time_s: f64,
    /// Presentation timestamp of the first sample (33-bit 90 kHz stream
    /// clock), when the PES headers were seen.
    pub pts: Option<u64>,
    /// DVB programme number of the decoded service.
    pub service_id: u16,
    /// Always 48 kHz stereo interleaved in this implementation.
    pub sample_rate: u32,
    pub channels: u8,
    pub codec: DvbTAudioCodec,
    pub samples: Vec<f32>,
}

pub(crate) enum AudioDecoderState {
    Mp2 {
        dec: Mp2Decoder,
        resamp: Linear48,
    },
    Aac {
        dec: AdtsAacDecoder,
        resamp: Linear48,
    },
    Loas {
        dec: LoasAacDecoder,
        resamp: Linear48,
    },
}

/// MPEG-1/2 Layer II synthesis filterbank delay (samples at 48 kHz).
const MP2_DECODER_DELAY_SAMPLES: u32 = 481;

impl AudioDecoderState {
    /// Fixed decoder output delay in (48 kHz) samples: the emitted PCM lags
    /// the input access unit by this much, so the PTS of an emitted chunk is
    /// the current PES PTS minus this delay.
    pub(crate) fn delay_samples(&self) -> u32 {
        match self {
            AudioDecoderState::Mp2 { .. } => MP2_DECODER_DELAY_SAMPLES,
            AudioDecoderState::Aac { dec, .. } => dec.output_delay(),
            AudioDecoderState::Loas { dec, .. } => dec.output_delay(),
        }
    }
}

pub(crate) struct AudioTrack {
    pub(crate) service: u16,
    pub(crate) pid: u16,
    pub(crate) decoder: Option<AudioDecoderState>,
    pub(crate) pes_remaining: Option<usize>,
    /// Next expected PTS of decoded 48 kHz samples, cycled from each PES PTS.
    pub(crate) pts_cursor: Option<u64>,
    pub(crate) pts_rem: u64,
}

/// Extract the 33-bit PTS from a PES header at the start of `payload`.
pub(crate) fn pes_pts_from_header(payload: &[u8]) -> Option<u64> {
    if payload.len() < 14 || payload[0..3] != [0, 0, 1] || payload[7] & 0x80 == 0 {
        return None;
    }
    let p = &payload[9..14];
    Some(
        (((p[0] >> 1) & 0x07) as u64) << 30
            | (p[1] as u64) << 22
            | ((p[2] >> 1) as u64) << 15
            | (p[3] as u64) << 7
            | (p[4] >> 1) as u64,
    )
}

/// Convert a decoder delay in 48 kHz samples to 90 kHz ticks (rounded).
pub(crate) fn delay_samples_to_ticks(samples: u32) -> u64 {
    ((samples as u64) * 15 + 4) / 8
}

/// Shift a PTS back by the decoder's output delay and keep 33-bit wrap.
/// Decoder output lags the input access unit, so the PCM emitted right after
/// a PES header belongs to content presented `delay_samples` earlier.
pub(crate) fn audio_pts_with_delay(pts: Option<u64>, delay_samples: u32) -> Option<u64> {
    pts.map(|p| {
        p.wrapping_sub(delay_samples_to_ticks(delay_samples)) & ((1u64 << 33) - 1)
    })
}

/// Return the PTS for a 48 kHz stereo chunk starting at `cursor` and advance
/// the cursor by `frames` 90 kHz ticks (15/8 per frame), keeping 33-bit wrap.
pub(crate) fn advance_audio_pts(
    cursor: &mut Option<u64>,
    rem: &mut u64,
    frames: usize,
) -> Option<u64> {
    let pts = *cursor;
    if let Some(c) = cursor.as_mut() {
        let num = frames as u64 * 15 + *rem;
        *c = c.wrapping_add(num / 8) & ((1u64 << 33) - 1);
        *rem = num % 8;
    }
    pts
}

/// Streaming DVB-T receiver.
pub struct DvbTDecoder {
    sample_rate: f64,
    nominal_rate: f64,
    resampler: Option<Resampler>,
    /// Nominal-rate samples, CFO-corrected once locked.
    pending: Vec<C>,
    /// Reusable buffer for the current block's nominal-rate samples.
    nominal: Vec<C>,
    /// Absolute nominal sample index of pending[0].
    base_abs: i64,
    /// Number of nominal samples produced by the resampler.
    total_nominal: i64,
    state: State,
    lock: Option<LockInfo>,
    fft: Option<Fft>,
    /// NCO for fractional CFO correction (applied after lock).
    cfo_hz: f64,
    nco_phase: f64,
    /// Unit phasor for the next sample and per-sample rotation step.
    nco_rot: C,
    nco_step: C,
    nco_count: u32,
    nco_active: bool,
    /// Symbols collected before the integer shift is known.
    pre_shift_ffts: Vec<Vec<C>>,
    previous_fft: Option<Vec<C>>,
    /// Reusable FFT working buffer for the locked path.
    fft_scratch: Vec<C>,
    symbol_seq: u64,
    /// Recent TPS differential bits with their symbol sequence numbers.
    tps_bits: VecDeque<(u64, u8)>,
    /// Symbol sequence of the current frame's l=0 symbol.
    frame_l0_seq: Option<u64>,
    /// Symbols processed since the current OFDM lock was acquired.
    symbols_since_lock: u64,
    /// `symbols_since_lock` at the last emitted transport packet.
    last_ts_symbol: u64,
    /// Current TPS block bits s1..s67 (index 0 = s1).
    tps_frame_bits: [u8; 68],
    tps_info: Option<TpsInfo>,
    /// Symbol sequence at which full data decoding should begin (next
    /// super-frame start).
    decode_start_seq: Option<u64>,
    locked_symbols: u64,
    // Full data-decoding state (started at a super-frame boundary).
    fec_started: bool,
    superframe_start: Option<u64>,
    perm: Vec<u16>,
    inv_perm: Vec<u16>,
    pilots_phase: Vec<Vec<(u16, f32)>>,
    data_phase: Vec<Vec<DataTap>>,
    viterbi: Viterbi,
    outer: OuterDeinterleaver,
    // Reusable per-symbol scratch buffers (avoids five Vec allocations per
    // OFDM symbol at ~900 symbols/s).
    sym_hp: Vec<C>,
    sym_soft: Vec<f32>,
    sym_coded: Vec<f32>,
    sym_mother: Vec<f32>,
    sym_bits: Vec<u8>,
    descrambler: Descrambler,
    bit_buf: u8,
    bit_count: u8,
    out_packets: Vec<[u8; 188]>,
    ts_packets: u64,
    rs_failures: u64,
    fec_symbols: u64,
    info_bits: u64,
    rs_attempts: u64,
    /// Mark points for the rolling RS failure-ratio health check.
    health_mark_attempts: u64,
    health_mark_failures: u64,
    /// Coherent sum of unit CP-correlation phasors used to track residual
    /// fractional CFO while locked.
    cfo_track_sum: C,
    cfo_track_count: u32,
    ts_parser: crate::ts::TsParser,
    // Audio service selection and PES/ES decoding.
    audio_service: Option<u16>,
    auto_audio: bool,
    audio_track: Option<AudioTrack>,
    audio_out: Vec<DvbTAudio>,
    audio_error: Option<String>,
    // Live constellation diagnostics: ring of equalised points (integer PAM
    // grid units) and an exponential moving average of squared grid error.
    constellation_points: Vec<(f32, f32)>,
    constellation_next: usize,
    constellation_err_ema: f64,
    constellation_mer_valid: bool,
}

const CONSTELLATION_POINTS: usize = 1024;

impl DvbTDecoder {
    /// Create a decoder for complex IQ at `sample_rate` Hz (interleaved
    /// (I,Q) pairs).  The samples must be centred on the DVB-T channel.
    pub fn new(sample_rate: f64) -> Self {
        let nominal_rate = SAMPLE_RATE_8MHZ;
        let resampler = if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || (sample_rate - nominal_rate).abs() < 0.01
        {
            None
        } else {
            Resampler::new(sample_rate, nominal_rate)
        };
        DvbTDecoder {
            sample_rate,
            nominal_rate,
            resampler,
            pending: Vec::new(),
            nominal: Vec::new(),
            base_abs: 0,
            total_nominal: 0,
            state: State::Acquiring,
            lock: None,
            fft: None,
            cfo_hz: 0.0,
            nco_phase: 0.0,
            nco_rot: C::new(1.0, 0.0),
            nco_step: C::new(1.0, 0.0),
            nco_count: 0,
            nco_active: false,
            pre_shift_ffts: Vec::new(),
            previous_fft: None,
            fft_scratch: Vec::new(),
            symbol_seq: 0,
            tps_bits: VecDeque::new(),
            frame_l0_seq: None,
            symbols_since_lock: 0,
            last_ts_symbol: 0,
            tps_frame_bits: [0; 68],
            tps_info: None,
            decode_start_seq: None,
            locked_symbols: 0,
            fec_started: false,
            superframe_start: None,
            perm: Vec::new(),
            inv_perm: Vec::new(),
            pilots_phase: Vec::new(),
            data_phase: Vec::new(),
            viterbi: Viterbi::new(),
            outer: OuterDeinterleaver::new(),
            sym_hp: Vec::new(),
            sym_soft: Vec::new(),
            sym_coded: Vec::new(),
            sym_mother: Vec::new(),
            sym_bits: Vec::new(),
            descrambler: Descrambler::new(),
            bit_buf: 0,
            bit_count: 0,
            out_packets: Vec::new(),
            ts_packets: 0,
            rs_failures: 0,
            fec_symbols: 0,
            info_bits: 0,
            rs_attempts: 0,
            health_mark_attempts: 0,
            health_mark_failures: 0,
            cfo_track_sum: C::default(),
            cfo_track_count: 0,
            ts_parser: crate::ts::TsParser::new(),
            audio_service: None,
            auto_audio: false,
            audio_track: None,
            audio_out: Vec::new(),
            audio_error: None,
            constellation_points: Vec::with_capacity(CONSTELLATION_POINTS),
            constellation_next: 0,
            constellation_err_ema: 0.0,
            constellation_mer_valid: false,
        }
    }

    pub fn nominal_rate(&self) -> f64 {
        let _ = self.sample_rate;
        self.nominal_rate
    }

    /// Latest decoded TPS parameters.
    pub fn tps(&self) -> Option<TpsInfo> {
        self.tps_info
    }

    /// True once OFDM symbol timing and frame sync are established.
    pub fn locked(&self) -> bool {
        self.state == State::Locked && self.tps_info.is_some()
    }

    pub fn is_fec_ready(&self) -> bool {
        self.decode_start_seq.is_some()
    }

    /// Number of OFDM symbols demodulated since lock.
    pub fn symbols_processed(&self) -> u64 {
        self.locked_symbols
    }

    /// Current lock parameters (for diagnostics/UI).
    pub fn link_info(&self) -> Option<(Mode, GuardInterval, Option<i32>, f64)> {
        self.lock
            .as_ref()
            .map(|l| (l.mode, l.guard, l.int_shift, self.cfo_hz))
    }

    /// Last TPS differential bits with their symbol sequence numbers.
    pub fn recent_tps(&self) -> Vec<(u64, u8)> {
        self.tps_bits.iter().copied().collect()
    }

    /// Number of transport-stream packets output so far.
    pub fn ts_packet_count(&self) -> u64 {
        self.ts_packets
    }

    /// Services discovered so far from the transport stream's PAT/PMT/SDT.
    pub fn services(&self) -> Vec<crate::ts::ServiceInfo> {
        self.ts_parser.services.values().cloned().collect()
    }

    /// EIT events collected from the transport stream (EPG schedule).
    pub fn epg_events(&self) -> Vec<crate::ts::EpgEvent> {
        self.ts_parser.events()
    }

    /// Currently airing programme name per service, using the stream's own
    /// TDT/TOT clock (or system UTC when absent).
    pub fn current_programs(&self) -> std::collections::BTreeMap<u16, String> {
        let now = self.ts_parser.now_unix();
        self.ts_parser.current_programs(now)
    }

    /// Current UTC reference time derived from the stream's TDT/TOT.
    pub fn epg_now(&self) -> i64 {
        self.ts_parser.now_unix()
    }

    /// Select a DVB programme number for audio extraction (`None` disables).
    pub fn select_service(&mut self, program: Option<u16>) {
        self.audio_service = program;
        self.auto_audio = false;
        self.audio_track = None;
        // Drop PCM decoded from the previous service so its stale PTS cannot
        // be played against the new service's clock.
        self.audio_out.clear();
    }

    /// Automatically select the first programme with a supported audio
    /// stream once PAT/PMT information arrives.
    pub fn set_auto_service(&mut self, on: bool) {
        self.auto_audio = on;
        if on {
            self.audio_service = None;
        }
        self.audio_track = None;
        self.audio_out.clear();
    }

    /// Programme number currently selected for audio decoding.
    pub fn selected_service(&self) -> Option<u16> {
        self.audio_service
            .or_else(|| self.audio_track.as_ref().map(|t| t.service))
    }

    /// Take decoded PCM chunks produced since the last call.
    pub fn drain_audio(&mut self) -> Vec<DvbTAudio> {
        std::mem::take(&mut self.audio_out)
    }

    /// Take the latest audio codec / extraction error, if any.
    pub fn take_audio_error(&mut self) -> Option<String> {
        self.audio_error.take()
    }

    /// True once the inner/outer FEC pipeline has locked to a super-frame.
    pub fn fec_started(&self) -> bool {
        self.fec_started
    }

    /// Number of RS(204,188) blocks that failed correction.
    pub fn rs_failure_count(&self) -> u64 {
        self.rs_failures
    }

    /// Number of RS(204,188) blocks checked since lock.
    pub fn rs_attempt_count(&self) -> u64 {
        self.rs_attempts
    }

    /// Number of OFDM symbols processed by the FEC pipeline since lock.
    pub fn fec_symbol_count(&self) -> u64 {
        self.fec_symbols
    }

    /// Latest equalised constellation and MER estimate, for live diagnostics.
    pub fn constellation(&self) -> Option<DvbTConstellation> {
        let tps = self.tps_info?;
        if self.constellation_points.is_empty() {
            return None;
        }
        let scale = constellation_grid_scale(tps.constellation);
        let signal = (scale * scale) as f64;
        let err = if self.constellation_mer_valid {
            self.constellation_err_ema.max(signal * 1e-6)
        } else {
            signal
        };
        let mer_db = (10.0 * (signal / err).log10()) as f32;
        Some(DvbTConstellation {
            constellation: tps.constellation,
            mer_db,
            points: self.constellation_points.clone(),
        })
    }

    fn reset_constellation_diag(&mut self) {
        self.constellation_points.clear();
        self.constellation_next = 0;
        self.constellation_err_ema = 0.0;
        self.constellation_mer_valid = false;
    }

    /// Feed interleaved complex IQ samples.  Returns transport-stream
    /// packets produced by this chunk (not yet implemented in this stage).
    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<[u8; 188]> {
        let mut nominal = std::mem::take(&mut self.nominal);
        nominal.clear();
        nominal.reserve(samples.len() + 64);
        if let Some(rs) = self.resampler.as_mut() {
            rs.push_many(samples, &mut nominal);
        } else {
            nominal.extend(samples.iter().map(|&(re, im)| C::new(re, im)));
        }
        self.append_nominal_slice(&nominal);
        self.nominal = nominal;
        self.run();
        self.check_lock_health();
        std::mem::take(&mut self.out_packets)
    }

    /// Drop a lock that never produces valid TPS, whose transport stream
    /// has stalled, or whose Reed-Solomon failure rate shows the receiver is
    /// degrading (e.g. slow LO/crystal drift after acquisition), so the
    /// receiver can reacquire with a fresh CFO estimate instead of sitting
    /// degraded until a manual restart.
    fn check_lock_health(&mut self) {
        if self.state != State::Locked {
            return;
        }
        let no_tps = self.tps_info.is_none() && self.symbols_since_lock > 1_500;
        let stalled_ts =
            self.fec_started && self.symbols_since_lock.saturating_sub(self.last_ts_symbol) > 3_000;
        let mut degraded = false;
        if self.fec_started {
            let attempts = self.rs_attempts.saturating_sub(self.health_mark_attempts);
            if attempts >= 500 {
                let failures = self.rs_failures.saturating_sub(self.health_mark_failures);
                self.health_mark_attempts = self.rs_attempts;
                self.health_mark_failures = self.rs_failures;
                if failures * 2 > attempts {
                    degraded = true;
                }
            }
        }
        if no_tps || stalled_ts || degraded {
            self.reacquire();
        }
    }

    /// Abandon the current lock and restart OFDM acquisition from fresh
    /// samples.
    fn reacquire(&mut self) {
        self.state = State::Acquiring;
        self.lock = None;
        self.fft = None;
        self.pre_shift_ffts.clear();
        self.previous_fft = None;
        self.fft_scratch.clear();
        self.symbol_seq = 0;
        self.locked_symbols = 0;
        self.symbols_since_lock = 0;
        self.last_ts_symbol = 0;
        self.tps_bits.clear();
        self.frame_l0_seq = None;
        self.tps_info = None;
        self.decode_start_seq = None;
        self.fec_started = false;
        self.superframe_start = None;
        self.viterbi.reset();
        self.outer.reset();
        self.descrambler.reset();
        self.bit_buf = 0;
        self.bit_count = 0;
        self.ts_parser.clear();
        self.audio_track = None;
        self.audio_out.clear();
        self.audio_error = None;
        self.reset_constellation_diag();
        self.pending.clear();
        self.base_abs = self.total_nominal;
        self.cfo_hz = 0.0;
        self.nco_phase = 0.0;
        self.nco_active = false;
        self.nco_rot = C::new(1.0, 0.0);
        self.nco_step = C::new(1.0, 0.0);
        self.nco_count = 0;
        self.cfo_track_sum = C::default();
        self.cfo_track_count = 0;
        self.health_mark_attempts = 0;
        self.health_mark_failures = 0;
    }

    /// Append a block of nominal-rate samples, applying the fractional CFO
    /// NCO once locked.  Hoists the per-sample phase increment calculation
    /// and capacity checks out of the sample loop.
    fn append_nominal_slice(&mut self, samples: &[C]) {
        self.total_nominal += samples.len() as i64;
        self.pending.reserve(samples.len());
        if !self.nco_active {
            self.pending.extend_from_slice(samples);
            return;
        }
        let inc = self.cfo_hz_inc();
        let tau = TAU as f64;
        let step = self.nco_step;
        let base = self.pending.len();
        let dst = self.pending.as_mut_ptr();
        let n = samples.len();
        // Relative phasors for one renormalisation span (1024 samples).
        let mut rel = Vec::with_capacity(1025);
        let mut r = C::new(1.0, 0.0);
        for _ in 0..=1024usize {
            rel.push(r);
            r = r.mul(step);
        }
        let mut phase = self.nco_phase;
        let mut count = self.nco_count;
        let mut i = 0usize;
        let wrap = |mut p: f64| -> f64 {
            while p >= tau {
                p -= tau;
            }
            while p < 0.0 {
                p += tau;
            }
            p
        };
        while i < n {
            let seg = (1024usize.saturating_sub(count as usize & 1023))
                .max(1)
                .min(n - i);
            let crosses = (count as usize & 1023) + seg >= 1024;
            let start = self.nco_rot;
            unsafe {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    rotate_block_avx2(&samples[i..i + seg], dst.add(base + i), start, &rel);
                } else {
                    for k in 0..seg {
                        dst.add(base + i + k)
                            .write(samples[i + k].mul(start.mul(rel[k])));
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    for k in 0..seg {
                        dst.add(base + i + k)
                            .write(samples[i + k].mul(start.mul(rel[k])));
                    }
                }
            }
            if crosses {
                phase = wrap(phase + seg as f64 * inc);
                count = count.wrapping_add(seg as u32);
                let (sin, cos) = phase.sin_cos();
                self.nco_rot = C::new(cos as f32, -sin as f32);
            } else {
                phase = wrap(phase + seg as f64 * inc);
                count = count.wrapping_add(seg as u32);
                self.nco_rot = start.mul(rel[seg]);
            }
            i += seg;
        }
        // SAFETY: capacity for `n` samples was reserved; every slot is
        // written before set_len.
        unsafe { self.pending.set_len(base + n) };
        self.nco_phase = phase;
        self.nco_count = count;
    }

    fn cfo_hz_inc(&self) -> f64 {
        TAU64 * self.cfo_hz / self.nominal_rate
    }

    /// Update the residual CFO frequency while keeping NCO phase continuous.
    fn set_cfo_hz(&mut self, hz: f64) {
        self.cfo_hz = hz;
        let inc = self.cfo_hz_inc();
        let (sin, cos) = (-inc).sin_cos();
        self.nco_step = C::new(cos as f32, sin as f32);
    }

    /// Accumulate locked-symbol CP correlation phasors and fold the averaged
    /// residual fractional CFO into the NCO.  With the initial CFO estimated
    /// only at acquisition, slow LO/sample-clock drift previously left a
    /// growing residual that degraded the constellation indefinitely.
    fn note_cfo_track(&mut self, corr: C, nfft: usize) {
        let mag = corr.norm();
        if !(mag > 1e-6) {
            return;
        }
        self.cfo_track_sum
            .add_assign(corr.scale(1.0 / mag));
        self.cfo_track_count += 1;
        if self.cfo_track_count < 512 {
            return;
        }
        let coherence = self.cfo_track_sum.norm() / self.cfo_track_count as f32;
        if coherence > 0.35 {
            let tu = nfft as f64 / self.nominal_rate;
            let df = -(self.cfo_track_sum.arg() as f64) / (TAU64 * tu);
            if df.is_finite() && df.abs() > 1.0 && df.abs() < 2_000.0 {
                // Same sign convention as acquisition; apply half the
                // residual per window to damp estimation noise.
                self.set_cfo_hz(self.cfo_hz + df * 0.5);
            }
        }
        self.cfo_track_sum = C::default();
        self.cfo_track_count = 0;
    }

    fn apply_cfo_to_pending(&mut self, cfo_hz: f64) {
        self.cfo_hz = cfo_hz;
        let inc = self.cfo_hz_inc();
        let mut phase = 0.0f64;
        for s in self.pending.iter_mut() {
            let (sin, cos) = phase.sin_cos();
            *s = s.mul(C::new(cos as f32, -sin as f32));
            phase += inc;
            if phase >= TAU as f64 {
                phase -= TAU as f64;
            } else if phase < 0.0 {
                phase += TAU as f64;
            }
        }
        let (sin, cos) = phase.sin_cos();
        self.nco_rot = C::new(cos as f32, -sin as f32);
        let (sin, cos) = (-inc).sin_cos();
        self.nco_step = C::new(cos as f32, sin as f32);
        self.nco_phase = phase;
        self.nco_count = 0;
        self.nco_active = true;
    }

    fn run(&mut self) {
        if self.state == State::Acquiring {
            while self.state == State::Acquiring && self.pending.len() >= ACQ_SAMPLES {
                self.try_acquire();
                if self.state == State::Acquiring {
                    // Slide the acquisition window by half a buffer.
                    let drop = ACQ_SAMPLES / 2;
                    self.pending.drain(0..drop);
                    self.base_abs += drop as i64;
                }
            }
        }
        if self.state == State::Locked {
            self.process_locked();
        }
    }

    fn try_acquire(&mut self) {
        let n = self.pending.len();
        let p_avg = self
            .pending
            .iter()
            .map(|s| s.norm_sqr() as f64)
            .sum::<f64>()
            / n as f64;
        if p_avg <= 0.0 {
            return;
        }
        let mut best: Option<(f64, Mode, GuardInterval, usize, f64)> = None;
        let mut sums: Vec<C> = Vec::new();
        for &mode in &[Mode::Mode2k, Mode::Mode8k] {
            let nfft = mode.nfft();
            if n < nfft * 2 {
                continue;
            }
            // c[j] = x[j] * conj(x[j+nfft])
            let clen = n - nfft;
            let mut c = Vec::with_capacity(clen);
            for j in 0..clen {
                c.push(self.pending[j].mul(self.pending[j + nfft].conj()));
            }
            for &guard in &[
                GuardInterval::Gi1_32,
                GuardInterval::Gi1_16,
                GuardInterval::Gi1_8,
                GuardInterval::Gi1_4,
            ] {
                let g = guard.guard_samples(nfft);
                if clen < g + 4 {
                    continue;
                }
                let slen = clen - g + 1;
                // sliding sum S[i] = sum_{j=0..g-1} c[i+j]
                sums.clear();
                sums.resize(slen, C::default());
                let mut acc = C::default();
                for j in 0..g {
                    acc.add_assign(c[j]);
                }
                sums[0] = acc;
                for i in 1..slen {
                    acc.re += c[i + g - 1].re - c[i - 1].re;
                    acc.im += c[i + g - 1].im - c[i - 1].im;
                    sums[i] = acc;
                }
                let nsym = nfft + g;
                let inv_norm = 1.0 / (g as f64 * p_avg);
                let n0_limit = nsym.min(slen);
                let score_at = |n0: usize| -> f64 {
                    let mut sum_mag = 0.0f64;
                    let mut count = 0usize;
                    let mut idx = n0;
                    while idx < slen {
                        sum_mag += sums[idx].norm() as f64;
                        count += 1;
                        idx += nsym;
                    }
                    if count >= 2 {
                        sum_mag * inv_norm / count as f64
                    } else {
                        0.0
                    }
                };
                // The CP correlation plateau is at least 64 samples wide
                // (2K, 1/32), so coarse-stepping the candidate start by four
                // samples removes most of the square-root evaluations, then
                // refine at single-sample resolution around the winner.
                const STRIDE: usize = 4;
                let mut local_best = (0.0f64, 0usize);
                let mut n0 = 0usize;
                while n0 < n0_limit {
                    let score = score_at(n0);
                    if score > local_best.0 {
                        local_best = (score, n0);
                    }
                    n0 += STRIDE;
                }
                if local_best.0 > 0.0 {
                    let lo = local_best.1.saturating_sub(STRIDE);
                    let hi = (local_best.1 + STRIDE + 1).min(n0_limit);
                    for n0 in lo..hi {
                        let score = score_at(n0);
                        if score > local_best.0 {
                            local_best = (score, n0);
                        }
                    }
                }
                if local_best.0 > 0.45 {
                    let score = local_best.0;
                    let n0 = local_best.1;
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        // coherently combine peak correlations for CFO phase
                        let mut comb = C::default();
                        let mut idx = n0;
                        while idx < slen {
                            comb.add_assign(sums[idx]);
                            idx += nsym;
                        }
                        // angle = -TAU * df * Tu; Tu = nfft / nominal_rate
                        let tu = nfft as f64 / self.nominal_rate;
                        let df = -(comb.arg() as f64) / (TAU64 * tu);
                        best = Some((score, mode, guard, n0, df));
                    }
                }
            }
        }
        if let Some((score, mode, guard, n0, df)) = best {
            let nfft = mode.nfft();
            let g = guard.guard_samples(nfft);
            let nsym = nfft + g;
            // Apply CFO correction to buffered samples and set up state.
            self.apply_cfo_to_pending(df);
            self.fft = Some(Fft::new(nfft));
            let cp_abs = self.base_abs + n0 as i64;
            self.lock = Some(LockInfo {
                mode,
                guard,
                nfft,
                guard_samples: g,
                sym_len: nsym,
                next_cp: cp_abs,
                int_shift: None,
                derot_offset: f64::NAN,
                derot_table: Vec::new(),
            });
            self.state = State::Locked;
            self.pre_shift_ffts.clear();
            self.previous_fft = None;
            self.tps_bits.clear();
            self.frame_l0_seq = None;
            self.symbol_seq = 0;
            self.locked_symbols = 0;
            self.symbols_since_lock = 0;
            self.last_ts_symbol = 0;
            self.fec_started = false;
            self.superframe_start = None;
            self.decode_start_seq = None;
            self.tps_info = None;
            self.perm = symbol_interleaver_perm(mode);
            let mut inv = vec![0u16; self.perm.len()];
            for (q, &h) in self.perm.iter().enumerate() {
                inv[h as usize] = q as u16;
            }
            self.inv_perm = inv;
            let (pilots_phase, data_phase) = build_phase_tables(mode);
            self.pilots_phase = pilots_phase;
            self.data_phase = data_phase;
            self.viterbi.reset();
            self.outer.reset();
            self.descrambler.reset();
            self.bit_buf = 0;
            self.bit_count = 0;
            self.rs_failures = 0;
            self.health_mark_attempts = 0;
            self.health_mark_failures = 0;
            self.cfo_track_sum = C::default();
            self.cfo_track_count = 0;
            self.ts_parser.clear();
            self.ts_packets = 0;
            self.fec_symbols = 0;
            self.info_bits = 0;
            self.rs_attempts = 0;
            self.audio_track = None;
            self.audio_out.clear();
            self.audio_error = None;
            self.reset_constellation_diag();
            let _ = score;
        }
    }

    /// Active bin for carrier index k given integer shift m.
    #[inline]
    fn carrier_bin(mode: Mode, m: i32, k: usize) -> usize {
        let nfft = mode.nfft() as i32;
        let b = k as i32 - mode.center() + m;
        // nfft is a power of two, so masking is equivalent to rem_euclid and
        // avoids an integer division per carrier.
        (b & (nfft - 1)) as usize
    }

    fn process_locked(&mut self) {
        loop {
            let Some(lock) = self.lock.as_ref() else {
                return;
            };
            let nfft = lock.nfft;
            let g = lock.guard_samples;
            let nsym = lock.sym_len;
            let pred = lock.next_cp;
            let need_end = pred + CP_SEARCH_RADIUS + g as i64 + nfft as i64;
            if need_end > self.base_abs + self.pending.len() as i64 {
                return;
            }
            // Timing refinement: maximise |CP correlation| around the
            // predicted symbol start.  Clamp the search to buffered samples
            // (the first symbol after acquisition may start at pending[0]).
            let min_off = (self.base_abs - pred).max(-CP_SEARCH_RADIUS);
            if min_off > CP_SEARCH_RADIUS {
                return;
            }
            let mut best_off = min_off;
            let mut best_mag = -1.0f32;
            let mut best_acc = C::default();
            for off in min_off..=CP_SEARCH_RADIUS {
                let start = pred + off;
                let loc = (start - self.base_abs) as usize;
                let mut acc = C::default();
                for j in 0..g {
                    acc.add_assign(self.pending[loc + j].mul(self.pending[loc + j + nfft].conj()));
                }
                let mag = acc.norm_sqr();
                if mag > best_mag {
                    best_mag = mag;
                    best_off = off;
                    best_acc = acc;
                }
            }
            let cp_found = pred + best_off;
            let ws = (cp_found + (g as i64) / 2 - self.base_abs) as usize;
            // Once the integer shift is resolved, reuse two FFT buffers
            // (`fft_scratch` and `previous_fft`) instead of allocating and
            // freeing an 8K-complex buffer for every OFDM symbol.  During
            // acquisition the buffers are queued in `pre_shift_ffts`.
            let shift_known = self.lock.as_ref().is_some_and(|l| l.int_shift.is_some());
            let mut fft_buf: Vec<C> = if shift_known {
                let mut buf = std::mem::take(&mut self.fft_scratch);
                buf.clear();
                buf.extend_from_slice(&self.pending[ws..ws + nfft]);
                buf
            } else {
                self.pending[ws..ws + nfft].to_vec()
            };
            if let Some(fft) = &self.fft {
                fft.fft(&mut fft_buf);
            }
            let seq = self.symbol_seq;
            // Remove integer timing-tracking jumps so consecutive FFTs share
            // a nominal symbol phase reference (needed for TPS and channel
            // continuity).
            if let Some(lock) = self.lock.as_mut() {
                // The FFT window starts at CP + G/2, i.e. G/2 samples before
                // the useful part.  Remove only that constant half-CP phase
                // ramp: each OFDM symbol's carrier phase resets at its own
                // timing, so folding the accumulated cp_found drift into the
                // derotation would add a growing phase slope across carriers
                // and eventually break pilot interpolation.
                let offset = -(g as f64) / 2.0;
                if offset.to_bits() != lock.derot_offset.to_bits() {
                    let n = nfft as f64;
                    if lock.derot_table.len() != nfft {
                        lock.derot_table.resize(nfft, C::new(1.0, 0.0));
                    }
                    for (b, slot) in lock.derot_table.iter_mut().enumerate() {
                        let k = if b < nfft / 2 { b as f64 } else { b as f64 - n };
                        let ang = -TAU64 * k * offset / n;
                        let (sin, cos) = ang.sin_cos();
                        *slot = C::new(cos as f32, sin as f32);
                    }
                    lock.derot_offset = offset;
                }
                let fft_len = fft_buf.len();
                #[cfg(target_arch = "x86_64")]
                let rot_len = lock.derot_table.len();
                #[cfg(target_arch = "x86_64")]
                if fft_len >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: both slices have at least fft_len elements (the
                    // table was just sized to nfft == fft_len).
                    debug_assert_eq!(rot_len, fft_len);
                    unsafe {
                        cmul_slices_avx2(
                            fft_buf.as_mut_ptr() as *mut f32,
                            lock.derot_table.as_ptr() as *const f32,
                            fft_len,
                        );
                    }
                } else {
                    for (v, rot) in fft_buf.iter_mut().zip(lock.derot_table.iter()) {
                        *v = v.mul(*rot);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for (v, rot) in fft_buf.iter_mut().zip(lock.derot_table.iter()) {
                    *v = v.mul(*rot);
                }
            }
            self.symbol_seq += 1;
            self.locked_symbols += 1;
            self.symbols_since_lock += 1;
            self.note_cfo_track(best_acc, nfft);
            // Update lock prediction for the next symbol.
            if let Some(lock) = self.lock.as_mut() {
                lock.next_cp = cp_found + nsym as i64;
            }
            if shift_known {
                let prev = self.previous_fft.take();
                self.process_fft(seq, &fft_buf, prev.as_deref());
                self.previous_fft = Some(fft_buf);
                if let Some(old) = prev {
                    self.fft_scratch = old;
                }
            } else {
                self.handle_symbol(seq, fft_buf);
            }
            // Trim consumed samples, keeping a margin for the next search.
            if let Some(lock) = self.lock.as_ref() {
                let keep_from = lock.next_cp - CP_SEARCH_RADIUS - 8;
                if keep_from > self.base_abs {
                    let drop = (keep_from - self.base_abs) as usize;
                    if drop < self.pending.len() {
                        self.pending.drain(0..drop);
                        self.base_abs += drop as i64;
                    }
                }
            }
        }
    }

    fn estimate_int_shift(&mut self) -> Option<i32> {
        let lock = self.lock.as_ref()?;
        let mode = lock.mode;
        let nfft = lock.nfft;
        if self.pre_shift_ffts.len() < 4 {
            return None;
        }
        let mut power = vec![0.0f64; nfft];
        let nsyms = self.pre_shift_ffts.len().min(8);
        for f in self.pre_shift_ffts.iter().take(nsyms) {
            for (b, p) in power.iter_mut().enumerate() {
                *p += f[b].norm_sqr() as f64;
            }
        }
        // Active carriers are a contiguous circular arc of K bins centred on
        // the integer carrier shift m.
        let k = mode.num_carriers();
        let center = mode.center();
        let mut tripled = vec![0.0f64; 3 * nfft];
        for i in 0..3 * nfft {
            tripled[i] = power[i % nfft];
        }
        // Prefix sums.
        let mut prefix = vec![0.0f64; 3 * nfft + 1];
        for i in 0..3 * nfft {
            prefix[i + 1] = prefix[i] + tripled[i];
        }
        let half = center as usize;
        let mut best_m = 0i32;
        let mut best_score = f64::NEG_INFINITY;
        for m in 0..nfft {
            // arc from m-center ..= m+center (inclusive): length 2*center+1=k
            let lo = nfft + m - half;
            let hi = lo + k; // exclusive
            let score = prefix[hi] - prefix[lo];
            if score > best_score {
                best_score = score;
                best_m = m as i32;
            }
        }
        Some(best_m)
    }

    fn handle_symbol(&mut self, seq: u64, fft: Vec<C>) {
        if self.lock.as_ref().is_some_and(|l| l.int_shift.is_none()) {
            self.pre_shift_ffts.push(fft);
            if let Some(m) = self.estimate_int_shift() {
                if let Some(lock) = self.lock.as_mut() {
                    lock.int_shift = Some(m);
                }
                let pending = std::mem::take(&mut self.pre_shift_ffts);
                // Process buffered symbols in acquisition order. Their
                // sequence numbers are the last `pending.len()` symbols.
                let base_seq = self.symbol_seq - pending.len() as u64;
                for (i, f) in pending.into_iter().enumerate() {
                    self.process_tps_fft(base_seq + i as u64, f);
                }
            }
            return;
        }
        self.process_tps_fft(seq, fft);
    }

    fn process_tps_fft(&mut self, seq: u64, fft: Vec<C>) {
        let prev = self.previous_fft.take();
        self.process_fft(seq, &fft, prev.as_deref());
        self.previous_fft = Some(fft);
    }

    fn process_fft(&mut self, seq: u64, fft: &[C], prev: Option<&[C]>) {
        let Some(lock) = self.lock.as_ref() else {
            return;
        };
        let mode = lock.mode;
        let m = lock.int_shift.unwrap_or(0);
        if let Some(prev) = prev {
            let mut dot = C::default();
            for &k in mode.tps_carriers() {
                let b = Self::carrier_bin(mode, m, k as usize);
                dot.add_assign(fft[b].mul(prev[b].conj()));
            }
            // DBPSK: a transmitted 1 negates the real pilot phase; our
            // complex product is conjugated relative to the transmitter
            // convention, so a non-negative real part is bit 1.
            // Remove the symbol-to-symbol common phase rotation using the
            // continual pilots, whose transmitted signs are all known and
            // whose product across consecutive symbols is +1.  Without this
            // the TPS DBPSK bit polarity depends on the integer carrier
            // offset / residual common phase and all bits can invert.
            let mut corr = C::default();
            for &k in mode.continual_pilots() {
                let b = Self::carrier_bin(mode, m, k as usize);
                corr.add_assign(fft[b].mul(prev[b].conj()));
            }
            let bit = tps_dbpsk_bit(dot, corr);
            self.push_tps_bit(seq, bit);
        }
        if !self.fec_started {
            if let Some(start) = self.decode_start_seq {
                if seq >= start {
                    self.start_fec(start.max(seq));
                }
            }
        }
        if self.fec_started {
            if let Some(l0) = self.superframe_start {
                if seq >= l0 {
                    self.decode_data_symbol(seq, fft);
                }
            }
        }
    }

    fn start_fec(&mut self, start_seq: u64) {
        self.fec_started = true;
        self.superframe_start = Some(start_seq);
        self.viterbi.reset();
        self.outer.reset();
        self.descrambler.reset();
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    /// Full inner/outer FEC path for one OFDM symbol in the data pipeline.
    fn decode_data_symbol(&mut self, seq: u64, fft: &[C]) {
        let Some(lock) = self.lock.as_ref() else {
            return;
        };
        let mode = lock.mode;
        let m = lock.int_shift.unwrap_or(0);
        let Some(tps) = self.tps_info else { return };
        if tps.hierarchy != Hierarchy::NonHierarchical {
            return;
        }
        let Some(sf_start) = self.superframe_start else {
            return;
        };
        self.fec_symbols += 1;
        let l = ((seq - sf_start) % 68) as usize;
        let r = l % 4;
        let v = tps.constellation.bits_per_symbol();
        let pilots = &self.pilots_phase[r];
        let data = &self.data_phase[r];
        // Raw channel estimates at known pilots (scattered + continual).
        let npilots = pilots.len();
        self.sym_hp.clear();
        self.sym_hp.reserve(npilots);
        let hp = self.sym_hp.as_mut_ptr();
        for (i, &(k, inv_c)) in pilots.iter().enumerate() {
            let b = Self::carrier_bin(mode, m, k as usize);
            // SAFETY: npilots slots were reserved; every slot is written.
            unsafe { hp.add(i).write(fft[b].scale(inv_c)) };
        }
        unsafe { self.sym_hp.set_len(npilots) };
        let total = data.len() * v;
        self.sym_soft.clear();
        self.sym_soft.reserve(total);
        let dp = self.sym_soft.as_mut_ptr();
        let grid_scale = constellation_grid_scale(tps.constellation);
        let levels = tps.constellation.levels_per_axis();
        let mut diag_pts = [(0.0f32, 0.0f32); 16];
        let mut diag_n = 0usize;
        let mut diag_err = 0.0f64;
        for (i, tap) in data.iter().enumerate() {
            let p0 = tap.p0 as usize;
            let h0 = self.sym_hp[p0];
            let h = if tap.p0 != tap.p1 {
                let h1 = self.sym_hp[tap.p1 as usize];
                h0.add(h1.sub(h0).scale(tap.t))
            } else {
                h0
            };
            let y = fft[Self::carrier_bin(mode, m, tap.k as usize)];
            let z = y.div(h);
            // SAFETY: `total` slots were reserved and each data carrier
            // writes exactly `v` of them.
            unsafe { demap_soft_into(z, tps.constellation, dp.add(i * v)) };
            // Sample well-spread equalised cells for the live constellation
            // and MER diagnostics without disturbing the FEC path.
            if diag_n < 16 && i == diag_n * data.len() / 16 {
                let px = z.re * grid_scale;
                let py = z.im * grid_scale;
                diag_pts[diag_n] = (px, py);
                diag_n += 1;
                let ex = px - nearest_grid_level(px, levels);
                let ey = py - nearest_grid_level(py, levels);
                diag_err += (ex * ex + ey * ey) as f64;
            }
        }
        unsafe { self.sym_soft.set_len(total) };
        if diag_n > 0 {
            let obs = diag_err / diag_n as f64;
            if self.constellation_mer_valid {
                self.constellation_err_ema += 0.02 * (obs - self.constellation_err_ema);
            } else {
                self.constellation_err_ema = obs;
                self.constellation_mer_valid = true;
            }
            for &pt in &diag_pts[..diag_n] {
                if self.constellation_points.len() < CONSTELLATION_POINTS {
                    self.constellation_points.push(pt);
                } else {
                    let idx = self.constellation_next % CONSTELLATION_POINTS;
                    self.constellation_points[idx] = pt;
                    self.constellation_next = (idx + 1) % CONSTELLATION_POINTS;
                }
            }
        }
        deinterleave_symbol(
            &self.sym_soft,
            tps.constellation,
            l,
            &self.perm,
            &self.inv_perm,
            &mut self.sym_coded,
        );
        depuncture(&self.sym_coded, tps.code_rate_hp, &mut self.sym_mother);
        self.sym_bits.clear();
        self.viterbi.feed_many(&self.sym_mother, &mut self.sym_bits);
        let bits = std::mem::take(&mut self.sym_bits);
        for &bit in &bits {
            self.push_info_bit(bit);
        }
        self.sym_bits = bits;
    }

    fn supported_audio_codec(stream_type: u8) -> Option<DvbTAudioCodec> {
        match stream_type {
            0x03 | 0x04 => Some(DvbTAudioCodec::Mp2),
            0x0F | 0x11 => Some(DvbTAudioCodec::Aac),
            _ => None,
        }
    }

    fn resolve_audio_track(&mut self) {
        if self.audio_track.is_some() {
            return;
        }
        let mut target: Option<(u16, u16, DvbTAudioCodec, u8)> = None;
        {
            let services = &self.ts_parser.services;
            if let Some(prog) = self.audio_service {
                if let Some(svc) = services.get(&prog) {
                    for st in &svc.streams {
                        if st.kind == crate::ts::StreamKind::Audio {
                            if let Some(codec) = Self::supported_audio_codec(st.stream_type) {
                                target = Some((prog, st.pid, codec, st.stream_type));
                                break;
                            }
                        }
                    }
                }
            } else if self.auto_audio {
                for svc in services.values() {
                    let found = svc.streams.iter().find_map(|st| {
                        if st.kind == crate::ts::StreamKind::Audio {
                            Self::supported_audio_codec(st.stream_type)
                                .map(|c| (svc.program_number, st.pid, c, st.stream_type))
                        } else {
                            None
                        }
                    });
                    if found.is_some() {
                        target = found;
                        break;
                    }
                }
            }
        }
        let Some((service, pid, codec, stream_type)) = target else {
            return;
        };
        if self.auto_audio && self.audio_service.is_none() {
            self.audio_service = Some(service);
        }
        let decoder = match codec {
            DvbTAudioCodec::Mp2 => match Mp2Decoder::new() {
                Ok(dec) => Some(AudioDecoderState::Mp2 {
                    dec,
                    resamp: Linear48::new(),
                }),
                Err(error) => {
                    self.audio_error = Some(error.to_string());
                    None
                }
            },
            DvbTAudioCodec::Aac => {
                if stream_type == 0x11 {
                    match LoasAacDecoder::new() {
                        Ok(dec) => Some(AudioDecoderState::Loas {
                            dec,
                            resamp: Linear48::new(),
                        }),
                        Err(error) => {
                            self.audio_error = Some(error.to_string());
                            None
                        }
                    }
                } else {
                    match AdtsAacDecoder::new() {
                        Ok(dec) => Some(AudioDecoderState::Aac {
                            dec,
                            resamp: Linear48::new(),
                        }),
                        Err(error) => {
                            self.audio_error = Some(error.to_string());
                            None
                        }
                    }
                }
            }
        };
        self.audio_track = Some(AudioTrack {
            service,
            pid,
            decoder,
            pes_remaining: None,
            pts_cursor: None,
            pts_rem: 0,
        });
    }

    fn feed_audio_packet(&mut self, pkt: &[u8; 188]) {
        if self.audio_track.is_none() {
            self.resolve_audio_track();
        }
        let Some(track) = self.audio_track.as_ref() else {
            return;
        };
        let pid = track.pid;
        let pkt_pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
        if pkt_pid != pid {
            return;
        }
        let afc = (pkt[3] >> 4) & 0x3;
        if afc == 0 || afc == 2 {
            return;
        }
        let mut off = 4usize;
        if afc == 3 {
            off = 5 + pkt[4] as usize;
            if off >= 188 {
                return;
            }
        }
        let payload = &pkt[off..];
        let pusi = pkt[1] & 0x40 != 0;
        let data: &[u8] = {
            let track = self.audio_track.as_mut().unwrap();
            match pes_body(payload, pusi, &mut track.pes_remaining) {
                Some(d) if !d.is_empty() => d,
                _ => return,
            }
        };
        let pes_pts = if pusi {
            pes_pts_from_header(payload)
        } else {
            None
        };
        if let Some(p) = pes_pts {
            if let Some(track) = self.audio_track.as_mut() {
                track.pts_cursor = Some(p);
                track.pts_rem = 0;
            }
        }
        let time_s = self.total_nominal as f64 / self.nominal_rate;
        let mut err: Option<String> = None;
        let mut chunks: Vec<DvbTAudio> = Vec::new();
        if let Some(track) = self.audio_track.as_mut() {
            let mut produced: Option<(Vec<f32>, DvbTAudioCodec)> = None;
            if let Some(dec) = track.decoder.as_mut() {
                let mut pcm = Vec::new();
                match dec {
                    AudioDecoderState::Mp2 { dec, resamp } => {
                        if let Err(e) = dec.decode(data, &mut pcm) {
                            err = Some(e.to_string());
                        } else if !pcm.is_empty() {
                            let mut out = Vec::new();
                            resamp.process(&pcm, &mut out);
                            if !out.is_empty() {
                                produced = Some((out, DvbTAudioCodec::Mp2));
                            }
                        }
                    }
                    AudioDecoderState::Aac { dec, resamp } => {
                        if let Err(e) = dec.feed(data, &mut pcm) {
                            err = Some(e.to_string());
                            dec.reset();
                        } else if !pcm.is_empty() {
                            resamp.set_rate(dec.rate());
                            let mut out = Vec::new();
                            resamp.process(&pcm, &mut out);
                            if !out.is_empty() {
                                produced = Some((out, DvbTAudioCodec::Aac));
                            }
                        }
                    }
                    AudioDecoderState::Loas { dec, resamp } => {
                        if let Err(e) = dec.feed(data, &mut pcm) {
                            err = Some(e.to_string());
                            dec.reset();
                        } else if !pcm.is_empty() {
                            resamp.set_rate(dec.rate());
                            let mut out = Vec::new();
                            resamp.process(&pcm, &mut out);
                            if !out.is_empty() {
                                produced = Some((out, DvbTAudioCodec::Aac));
                            }
                        }
                    }
                }
            }
            if let Some((out, codec)) = produced {
                let delay = track
                    .decoder
                    .as_ref()
                    .map(AudioDecoderState::delay_samples)
                    .unwrap_or(0);
                let pts = advance_audio_pts(&mut track.pts_cursor, &mut track.pts_rem, out.len() / 2);
                let pts = audio_pts_with_delay(pts, delay);
                chunks.push(DvbTAudio {
                    time_s,
                    pts,
                    service_id: track.service,
                    sample_rate: PCM_RATE,
                    channels: 2,
                    codec,
                    samples: out,
                });
            }
        }
        if let Some(e) = err {
            self.audio_error = Some(e);
        }
        self.audio_out.extend(chunks);
    }

    #[inline]
    fn push_info_bit(&mut self, bit: u8) {
        self.info_bits += 1;
        self.bit_buf = (self.bit_buf << 1) | (bit & 1);
        self.bit_count += 1;
        if self.bit_count < 8 {
            return;
        }
        let byte = self.bit_buf;
        self.bit_buf = 0;
        self.bit_count = 0;
        match self.outer.push(byte) {
            RsOutcome::Packet(pkt) => {
                self.rs_attempts += 1;
                if let Some(out) = self.descrambler.push(pkt) {
                    self.ts_parser.push_packet(&out);
                    self.feed_audio_packet(&out);
                    self.out_packets.push(out);
                    self.ts_packets += 1;
                    self.last_ts_symbol = self.symbols_since_lock;
                }
            }
            RsOutcome::Failed => {
                self.rs_attempts += 1;
                self.rs_failures += 1;
                self.descrambler.skip_failed();
            }
            RsOutcome::Pending => {}
        }
    }

    fn push_tps_bit(&mut self, seq: u64, bit: u8) {
        if self.frame_l0_seq.is_none() {
            self.tps_bits.push_back((seq, bit));
            while self.tps_bits.len() > 400 {
                self.tps_bits.pop_front();
            }
            if self.tps_bits.len() >= 16 {
                let n = self.tps_bits.len();
                let mut word = 0u16;
                for i in n - 16..n {
                    word = (word << 1) | self.tps_bits[i].1 as u16;
                }
                if word == TPS_SYNC_A || word == TPS_SYNC_B {
                    let cur_seq = self.tps_bits[n - 1].0;
                    let l0 = cur_seq.saturating_sub(16);
                    self.frame_l0_seq = Some(l0);
                    self.tps_frame_bits = [0; 68];
                    for i in n - 16..n {
                        let (sq, b) = self.tps_bits[i];
                        if sq >= l0 {
                            let l = (sq - l0) as usize;
                            if (1..=16).contains(&l) {
                                self.tps_frame_bits[l] = b;
                            }
                        }
                    }
                }
            }
            return;
        }
        let l0 = self.frame_l0_seq.unwrap();
        if seq < l0 {
            return;
        }
        let rel = seq - l0;
        let l = (rel % 68) as usize;
        if l == 0 {
            self.tps_frame_bits = [0; 68];
        } else {
            self.tps_frame_bits[l] = bit;
            if l == 67 {
                let frame_l0 = l0 + (rel / 68) * 68;
                self.decode_tps_frame(frame_l0);
            }
        }
    }

    fn decode_tps_frame(&mut self, l0: u64) {
        let bits = self.tps_frame_bits; // [s0 unknown, s1..s67]
        let s = &bits[1..68];
        // Frame number bits s23,s24 -> bits[22], bits[23] (0-based in s)
        let frame_bits = ((s[22] as u8) << 1) | s[23] as u8;
        let frame_number = frame_bits + 1;
        let mut bits_arr = [0u8; 67];
        bits_arr.copy_from_slice(&s[0..67]);
        let bch_ok = tps_bch_ok(&bits_arr);
        // Verify sync word matches frame number parity.
        let mut sync_word = 0u16;
        for &b in &s[0..16] {
            sync_word = (sync_word << 1) | b as u16;
        }
        let expect_a = frame_number == 1 || frame_number == 3;
        if (expect_a && sync_word != TPS_SYNC_A) || (!expect_a && sync_word != TPS_SYNC_B) {
            return;
        }
        if !bch_ok {
            return;
        }
        let length_bits = u8::from_str_radix(
            &s[16..22].iter().map(|b| b.to_string()).collect::<String>(),
            2,
        )
        .unwrap_or(0);
        let constellation = match Constellation::from_tps(
            u32::from_str_radix(
                &s[24..26].iter().map(|b| b.to_string()).collect::<String>(),
                2,
            )
            .unwrap_or(3),
        ) {
            Some(c) => c,
            None => return,
        };
        let hier_bits = u8::from_str_radix(
            &s[26..29].iter().map(|b| b.to_string()).collect::<String>(),
            2,
        )
        .unwrap_or(0);
        let hierarchy = match hier_bits {
            0 => Hierarchy::NonHierarchical,
            1 => Hierarchy::Alpha(1),
            2 => Hierarchy::Alpha(2),
            3 => Hierarchy::Alpha(4),
            n => Hierarchy::Reserved(n),
        };
        let rate_bits = |r: std::ops::Range<usize>| -> u32 {
            u32::from_str_radix(&s[r].iter().map(|b| b.to_string()).collect::<String>(), 2)
                .unwrap_or(7)
        };
        let code_rate_hp = match CodeRate::from_tps(rate_bits(29..32)) {
            Some(r) => r,
            None => return,
        };
        let code_rate_lp = match CodeRate::from_tps(rate_bits(32..35)) {
            Some(r) => r,
            None => return,
        };
        let guard = match GuardInterval::from_tps(rate_bits(35..37)) {
            Some(g) => g,
            None => return,
        };
        let mode = match rate_bits(37..39) {
            0 => Mode::Mode2k,
            1 => Mode::Mode8k,
            _ => return,
        };
        let cell_id = if length_bits == 31 {
            let mut cid = 0u16;
            for &b in &s[39..47] {
                cid = (cid << 1) | b as u16;
            }
            Some(cid)
        } else {
            None
        };
        let info = TpsInfo {
            mode,
            guard,
            constellation,
            hierarchy,
            code_rate_hp,
            code_rate_lp,
            cell_id,
            frame_number,
            length_bits,
        };
        self.tps_info = Some(info);
        // Schedule data decoding to start at the next super-frame start.
        if !self.fec_started {
            let next_super = l0 + (5 - frame_number as u64) * 68;
            self.decode_start_seq = Some(next_super);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pilot_prbs_prefix_matches_standard() {
        let p = pilot_prbs(Mode::Mode2k);
        let s: String = p[..13].iter().map(|b| b.to_string()).collect();
        assert_eq!(s, "1111111111100");
    }

    #[test]
    fn tps_bch_generator_accepts_valid_tps() {
        // TPS frame decoded from the 562 MHz capture: s1..s67.
        // Rebuild the codeword from fields for QPSK 3/4, 8K, GI 1/32:
        let mut bits = [0u8; 67];
        let push_bits = |dst: &mut [u8], at: &mut usize, val: u32, n: usize| {
            for i in (0..n).rev() {
                dst[*at] = ((val >> i) & 1) as u8;
                *at += 1;
            }
        };
        let mut at = 0;
        push_bits(&mut bits, &mut at, 0x35EE, 16); // sync s1..s16
        push_bits(&mut bits, &mut at, 0b010111, 6); // length 23 (no cell id)
        push_bits(&mut bits, &mut at, 0, 2); // frame 1
        push_bits(&mut bits, &mut at, 0, 2); // QPSK
        push_bits(&mut bits, &mut at, 0, 3); // non-hierarchical
        push_bits(&mut bits, &mut at, 2, 3); // HP 3/4
        push_bits(&mut bits, &mut at, 0, 3); // LP 1/2
        push_bits(&mut bits, &mut at, 0, 2); // GI 1/32
        push_bits(&mut bits, &mut at, 1, 2); // 8K
        push_bits(&mut bits, &mut at, 0, 8); // cell id
        push_bits(&mut bits, &mut at, 0, 6); // reserved
        assert_eq!(at, 53);
        // BCH remainder over s1..s53
        const GEN: u32 = (1 << 14)
            | (1 << 9)
            | (1 << 8)
            | (1 << 6)
            | (1 << 5)
            | (1 << 4)
            | (1 << 2)
            | (1 << 1)
            | 1;
        let mut val: u128 = 0;
        for &b in bits.iter().take(53) {
            val = (val << 1) | b as u128;
        }
        val <<= 14;
        let gpoly = GEN as u128;
        for i in (14..=66).rev() {
            if (val >> i) & 1 != 0 {
                val ^= gpoly << (i - 14);
            }
        }
        for i in 0..14usize {
            bits[53 + i] = ((val >> (13 - i)) & 1) as u8;
        }
        assert!(tps_bch_ok(&bits));
    }

    fn rs_encode_204(info: &[u8; 188]) -> [u8; 204] {
        let gf = gf256();
        // Generator polynomial g(x) = prod_{i=0}^{15} (x + alpha^i),
        // stored low-order coefficient first.
        let mut g = vec![1u8];
        for i in 0..16 {
            let root = gf.exp[i];
            let mut ng = vec![0u8; g.len() + 1];
            for (j, &c) in g.iter().enumerate() {
                ng[j] ^= gf.mul(c, root);
                ng[j + 1] ^= c;
            }
            g = ng;
        }
        let mut work = [0u8; 204];
        work[..188].copy_from_slice(info);
        for i in 0..188 {
            let coef = work[i];
            if coef != 0 {
                for j in 0..=16 {
                    work[i + 16 - j] ^= gf.mul(g[j], coef);
                }
            }
        }
        let mut cw = [0u8; 204];
        cw[..188].copy_from_slice(info);
        cw[188..].copy_from_slice(&work[188..]);
        cw
    }

    #[test]
    fn rs204_corrects_eight_byte_errors() {
        let mut info = [0u8; 188];
        for (i, b) in info.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut cw = rs_encode_204(&info);
        assert_eq!(rs_decode_204(&cw).unwrap(), info);
        let positions = [0usize, 17, 60, 101, 144, 187, 190, 203];
        for (k, &p) in positions.iter().enumerate() {
            cw[p] ^= (k as u8).wrapping_mul(29).wrapping_add(1);
        }
        assert_eq!(rs_decode_204(&cw).unwrap(), info);
    }

    #[test]
    fn rs204_rejects_uncorrectable_errors() {
        let info = [0x5Au8; 188];
        let mut cw = rs_encode_204(&info);
        for p in 0..12 {
            cw[p * 7] ^= 0xFF;
        }
        assert!(rs_decode_204(&cw).is_none());
    }

    fn viterbi_encode(bits: &[u8]) -> Vec<u8> {
        // Standard convention: current input in bit 6 of the 7-bit window;
        // G1=171(oct) for X, G2=133(oct) for Y.
        let mut hist: u8 = 0;
        let mut out = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            let w = ((b & 1) << 6) | hist;
            out.push(parity8(w & 0o171));
            out.push(parity8(w & 0o133));
            hist = (w >> 1) & 0x3F;
        }
        out
    }

    fn puncture_tx(mother: &[u8], rate: CodeRate) -> Vec<u8> {
        let (px, py) = rate.puncture_pattern();
        let period = px.len();
        let mut out = Vec::new();
        for cycle in 0..mother.len() / (2 * period) {
            for k in 0..period {
                let base = (cycle * period + k) * 2;
                if px[k] != 0 {
                    out.push(mother[base]);
                }
                if py[k] != 0 {
                    out.push(mother[base + 1]);
                }
            }
        }
        out
    }

    #[test]
    fn depuncture_and_viterbi_recover_all_rates() {
        let mut rng = 0x1234_5678u32;
        // Multiple of the 512-bit traceback block and of all puncture
        // pattern periods (1,2,3,5,7).
        let n = 512 * 3 * 5 * 7;
        let bits: Vec<u8> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
                ((rng >> 16) & 1) as u8
            })
            .collect();
        let mother = viterbi_encode(&bits);
        for &rate in &[
            CodeRate::Rate1_2,
            CodeRate::Rate2_3,
            CodeRate::Rate3_4,
            CodeRate::Rate5_6,
            CodeRate::Rate7_8,
        ] {
            let tx = puncture_tx(&mother, rate);
            let soft: Vec<f32> = tx
                .iter()
                .map(|&b| if b == 0 { 100.0 } else { -100.0 })
                .collect();
            let mut dep = Vec::new();
            depuncture(&soft, rate, &mut dep);
            assert_eq!(dep.len(), mother.len(), "rate {:?}", rate);
            let mut vit = Viterbi::new();
            let mut decoded = Vec::new();
            for pair in dep.chunks_exact(2) {
                vit.feed(pair[0], pair[1], &mut decoded);
            }
            assert_eq!(decoded.len(), n);
            assert_eq!(&decoded[16..], &bits[16..], "rate {:?}", rate);
        }
    }

    #[test]
    fn tps_dbpsk_bit_ignores_common_phase_rotation() {
        for deg in [0.0f32, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] {
            let (s, c) = deg.to_radians().sin_cos();
            let rot = C::new(c, s);
            let corr = C::new(5.0, 0.0).mul(rot);
            // Negative corrected real part = bit 1, positive = bit 0.
            assert_eq!(
                tps_dbpsk_bit(C::new(-4.0, 0.0).mul(rot), corr),
                1,
                "deg {deg}"
            );
            assert_eq!(
                tps_dbpsk_bit(C::new(4.0, 0.0).mul(rot), corr),
                0,
                "deg {deg}"
            );
        }
    }

    #[test]
    fn lock_requires_valid_tps_and_times_out_without_tps() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.state = State::Locked;
        assert!(!dec.locked(), "OFDM lock without TPS is not a usable lock");
        dec.symbols_since_lock = 2_000;
        dec.check_lock_health();
        assert_eq!(dec.state, State::Acquiring);
        assert!(dec.tps_info.is_none());
        assert!(dec.pending.is_empty());
        assert!(dec.ts_parser.services.is_empty());
    }

    #[test]
    fn cfo_nco_phase_is_continuous_across_renormalisation_boundaries() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.nco_active = true;
        dec.set_cfo_hz(1_250.0);
        // 1024 + 16 samples cross the 1024-sample renormalisation span with
        // samples whose true phase is zero.
        let input = vec![C::new(1.0, 0.0); 1040];
        dec.append_nominal_slice(&input);
        let inc = dec.cfo_hz_inc();
        let expected_step = C::new((-inc).cos() as f32, (-inc).sin() as f32);
        for i in 1..dec.pending.len() {
            let step = dec.pending[i].div(dec.pending[i - 1]);
            assert!(
                step.sub(expected_step).norm() < 2e-5,
                "phase step discontinuity at sample {i}: got {step:?}, expected {expected_step:?}"
            );
        }
    }

    #[test]
    fn locked_cfo_tracking_folds_residual_frequency_into_nco() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.set_cfo_hz(100.0);
        // Residual +150 Hz at 8K FFT (Tu = 8192/8e6 s): CP correlation phase
        // = -TAU * df * Tu.
        let tu = 8192.0 / SAMPLE_RATE_8MHZ;
        let residual = 150.0f64;
        let ph = -TAU64 * residual * tu;
        let corr = C::new(ph.cos() as f32, ph.sin() as f32);
        for _ in 0..511 {
            dec.note_cfo_track(corr, 8192);
        }
        assert_eq!(dec.cfo_hz, 100.0, "no update before the window is full");
        dec.note_cfo_track(corr, 8192);
        let expected = 100.0 + residual * 0.5;
        assert!(
            (dec.cfo_hz - expected).abs() < 1.0,
            "cfo_hz={} expected≈{expected}",
            dec.cfo_hz
        );
        // Step phasor matches the updated frequency.
        let inc = TAU64 * dec.cfo_hz / dec.nominal_rate;
        let expect_step = C::new((-inc).cos() as f32, (-inc).sin() as f32);
        assert!(dec.nco_step.sub(expect_step).norm() < 1e-5);
    }

    #[test]
    fn locked_cfo_tracking_ignores_incoherent_noise() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.set_cfo_hz(100.0);
        for i in 0..512 {
            let ang = i as f32 * 0.7;
            dec.note_cfo_track(C::new(ang.cos(), ang.sin()), 8192);
        }
        assert_eq!(dec.cfo_hz, 100.0, "incoherent phasors must not retune");
    }

    #[test]
    fn high_rs_failure_rate_reacquires() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.state = State::Locked;
        dec.fec_started = true;
        dec.tps_info = Some(TpsInfo {
            mode: Mode::Mode8k,
            guard: GuardInterval::Gi1_32,
            constellation: Constellation::Qpsk,
            hierarchy: Hierarchy::NonHierarchical,
            code_rate_hp: CodeRate::Rate3_4,
            code_rate_lp: CodeRate::Rate1_2,
            cell_id: None,
            frame_number: 1,
            length_bits: 23,
        });
        dec.symbols_since_lock = 4_000;
        dec.last_ts_symbol = 3_900;
        dec.rs_attempts = 1_000;
        dec.rs_failures = 700;
        dec.check_lock_health();
        assert_eq!(dec.state, State::Acquiring, "degraded FEC must reacquire");
    }

    #[test]
    fn low_rs_failure_rate_keeps_lock() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.state = State::Locked;
        dec.fec_started = true;
        dec.tps_info = Some(TpsInfo {
            mode: Mode::Mode8k,
            guard: GuardInterval::Gi1_32,
            constellation: Constellation::Qpsk,
            hierarchy: Hierarchy::NonHierarchical,
            code_rate_hp: CodeRate::Rate3_4,
            code_rate_lp: CodeRate::Rate1_2,
            cell_id: None,
            frame_number: 1,
            length_bits: 23,
        });
        dec.symbols_since_lock = 4_000;
        dec.last_ts_symbol = 3_900;
        dec.rs_attempts = 1_000;
        dec.rs_failures = 100;
        dec.check_lock_health();
        assert_eq!(dec.state, State::Locked);
    }

    #[test]
    fn stall_without_transport_packets_reacquires() {
        let mut dec = DvbTDecoder::new(SAMPLE_RATE_8MHZ);
        dec.state = State::Locked;
        dec.fec_started = true;
        dec.tps_info = Some(TpsInfo {
            mode: Mode::Mode8k,
            guard: GuardInterval::Gi1_32,
            constellation: Constellation::Qpsk,
            hierarchy: Hierarchy::NonHierarchical,
            code_rate_hp: CodeRate::Rate3_4,
            code_rate_lp: CodeRate::Rate1_2,
            cell_id: None,
            frame_number: 1,
            length_bits: 23,
        });
        dec.symbols_since_lock = 4_000;
        dec.last_ts_symbol = 0;
        dec.out_packets.push([0u8; 188]);
        dec.check_lock_health();
        assert_eq!(dec.state, State::Acquiring, "stalled FEC must unlock");
        assert!(
            dec.out_packets.len() == 1,
            "already produced packets are preserved"
        );
    }

    #[test]
    fn constellation_grid_helpers_map_to_ideal_levels() {
        for levels in [2u32, 4, 8] {
            let max = (levels - 1) as f32;
            for index in 0..levels {
                let ideal = 2.0 * index as f32 - max;
                assert_eq!(nearest_grid_level(ideal, levels), ideal);
                assert_eq!(nearest_grid_level(ideal + 0.2, levels), ideal);
            }
        }
        assert_eq!(Constellation::Qpsk.levels_per_axis(), 2);
        assert_eq!(Constellation::Qam16.levels_per_axis(), 4);
        assert_eq!(Constellation::Qam64.levels_per_axis(), 8);
    }

    #[test]
    fn demap_round_trips_all_constellations() {
        // Build ideal points from the bit code words and check that the soft
        // signs agree (positive = bit 0).
        let sign = |b: u8| if b == 0 { 1.0f32 } else { -1.0 };
        // QPSK
        for v in 0..4u8 {
            let y0 = (v >> 1) & 1;
            let y1 = v & 1;
            let z = C::new(sign(y0), sign(y1)).scale(1.0 / std::f32::consts::SQRT_2);
            let mut soft = Vec::new();
            demap_soft(z, Constellation::Qpsk, &mut soft);
            assert_eq!(soft[0] > 0.0, y0 == 0);
            assert_eq!(soft[1] > 0.0, y1 == 0);
        }
        // Helper to look up the level whose code equals `code`.
        let level = |levels: &[(f32, u8)], code: u8| -> f32 {
            levels.iter().find(|&&(_, c)| c == code).unwrap().0
        };
        // 16-QAM: output order [I sign, Q sign, I mag, Q mag]
        for v in 0..16u8 {
            let ys: Vec<u8> = (0..4).map(|i| (v >> (3 - i)) & 1).collect();
            let ic = (ys[0] << 1) | ys[2];
            let qc = (ys[1] << 1) | ys[3];
            let z = C::new(level(&QAM16_LEVELS, ic), level(&QAM16_LEVELS, qc))
                .scale(1.0 / (10.0f32).sqrt());
            let mut soft = Vec::new();
            demap_soft(z, Constellation::Qam16, &mut soft);
            for i in 0..4 {
                assert_eq!(soft[i] > 0.0, ys[i] == 0, "16QAM v={v} bit={i}");
            }
        }
        // 64-QAM: output order [I sign, Q sign, I bit1, Q bit1, I bit2, Q bit2]
        for v in 0..64u8 {
            let ys: Vec<u8> = (0..6).map(|i| (v >> (5 - i)) & 1).collect();
            let ic = (ys[0] << 2) | (ys[2] << 1) | ys[4];
            let qc = (ys[1] << 2) | (ys[3] << 1) | ys[5];
            let z = C::new(level(&QAM64_LEVELS, ic), level(&QAM64_LEVELS, qc))
                .scale(1.0 / (42.0f32).sqrt());
            let mut soft = Vec::new();
            demap_soft(z, Constellation::Qam64, &mut soft);
            for i in 0..6 {
                assert_eq!(soft[i] > 0.0, ys[i] == 0, "64QAM v={v} bit={i}");
            }
        }
    }

    #[test]
    fn resampler_interpolates_band_limited_tone() {
        let mut rs = Resampler::new(10e6, SAMPLE_RATE_8MHZ).unwrap();
        let f = 0.1f64; // cycles per input sample
        let mut out = Vec::new();
        for n in 0..4096 {
            let t = TAU64 * f * n as f64;
            rs.push(C::new(t.cos() as f32, t.sin() as f32), &mut out);
        }
        assert!(out.len() > 3500);
        let l = rs.l as f64;
        let m = rs.m as f64;
        for idx in 512..out.len() - 8 {
            let t_in = idx as f64 * m / l;
            let ideal = TAU64 * f * t_in;
            let expect = C::new(ideal.cos() as f32, ideal.sin() as f32);
            let err = out[idx].sub(expect).norm();
            assert!(err < 0.05, "sample {idx}: err {err}");
        }
    }

    #[test]
    fn symbol_interleaver_perm_is_bijection() {
        for mode in [Mode::Mode2k, Mode::Mode8k] {
            let perm = symbol_interleaver_perm(mode);
            assert_eq!(perm.len(), mode.num_data());
            let mut seen = vec![false; mode.num_data()];
            for &h in &perm {
                let h = h as usize;
                assert!(h < mode.num_data());
                assert!(!seen[h]);
                seen[h] = true;
            }
        }
    }

    #[test]
    fn phase_tables_have_expected_carrier_counts() {
        for mode in [Mode::Mode2k, Mode::Mode8k] {
            let (pilots, data) = build_phase_tables(mode);
            for r in 0..4 {
                assert_eq!(data[r].len(), mode.num_data());
                assert!(!pilots[r].is_empty());
                // Pilots sorted and disjoint from data.
                assert!(pilots[r].windows(2).all(|w| w[0].0 < w[1].0));
            }
        }
    }

    #[test]
    fn energy_prbs_prefix_and_state_recurrence() {
        let mut p = EnergyPrbs::new();
        assert_eq!(p.next_byte(), 0x03);
        assert_eq!(p.next_byte(), 0xF6);
        assert_eq!(p.next_byte(), 0x08);
    }

    #[test]
    fn descrambler_stays_in_sync_across_a_failed_packet() {
        // Build a scrambled 8-packet group from a known clean payload stream,
        // then drop packet 2 and verify packets 3..7 still descramble exactly.
        let mut enc = EnergyPrbs::new();
        let plain: Vec<[u8; 188]> = (0..8)
            .map(|i| {
                let mut p = [0x47u8; 188];
                for (j, b) in p.iter_mut().enumerate().skip(1) {
                    *b = (i * 31 + j) as u8;
                }
                p
            })
            .collect();
        let mut scrambled = Vec::new();
        for (i, pkt) in plain.iter().enumerate() {
            let mut p = *pkt;
            if i == 0 {
                enc = EnergyPrbs::new();
                p[0] = 0xB8;
            } else {
                enc.skip_byte();
            }
            for b in p[1..].iter_mut() {
                *b ^= enc.next_byte();
            }
            scrambled.push(p);
        }
        let mut dec = Descrambler::new();
        // First packet establishes group sync.
        assert_eq!(dec.push(scrambled[0]).unwrap(), plain[0]);
        assert_eq!(dec.push(scrambled[1]).unwrap(), plain[1]);
        dec.skip_failed();
        for i in 3..8 {
            assert_eq!(dec.push(scrambled[i]).unwrap(), plain[i], "packet {i}");
        }
    }

    #[test]
    fn pes_mpeg2_header_limits_payload_and_tracks_continuation() {
        let mut rem = None;
        // PES_packet_length = 10 = 3 fixed + 5 optional header + 2 payload.
        let mut payload = vec![0, 0, 1, 0xC0, 0x00, 0x0A, 0x80, 0x80, 0x05];
        payload.extend_from_slice(&[0x21, 0x00, 0x01, 0x00, 0x01]); // PTS
        payload.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let body = pes_body(&payload, true, &mut rem).unwrap();
        assert_eq!(body, &[0xAA, 0xBB]);
        assert_eq!(rem, Some(0));
        // The PES has ended: continuation packet data is ignored.
        assert!(pes_body(&[0x11, 0x22], false, &mut rem).is_none());
        // A new unbounded PES.
        let payload = vec![0, 0, 1, 0xBD, 0x00, 0x00, 0x80, 0x80, 0x00, 0x33];
        let body = pes_body(&payload, true, &mut rem).unwrap();
        assert_eq!(body, &[0x33]);
        assert_eq!(rem, None);
        // Continuations pass through until the next PUSI.
        assert_eq!(
            pes_body(&[0x44, 0x55], false, &mut rem).unwrap(),
            &[0x44, 0x55]
        );
        // A non-audio stream id or missing start code is rejected.
        assert!(pes_body(&[0, 0, 1, 0xE0, 0, 0, 0x80, 0x80, 0], true, &mut rem).is_none());
        assert!(pes_body(&[1, 2, 3], false, &mut None.clone()).is_some());
    }
}

#[cfg(test)]
mod audio_pts_tests {
    use super::{
        advance_audio_pts, audio_pts_with_delay, delay_samples_to_ticks, pes_pts_from_header,
    };

    #[test]
    fn parses_pes_pts_and_advances_across_chunks() {
        let mut pes = vec![0u8; 14];
        pes[0..3].copy_from_slice(&[0, 0, 1]);
        pes[7] = 0x80;
        let pts: u64 = 0x1_2345_6789 & ((1 << 33) - 1);
        pes[9] = ((pts >> 30) as u8 & 0x07) << 1 | 1;
        pes[10] = (pts >> 22) as u8;
        pes[11] = ((pts >> 15) as u8 & 0x7F) << 1 | 1;
        pes[12] = (pts >> 7) as u8;
        pes[13] = ((pts & 0x7F) as u8) << 1 | 1;
        assert_eq!(pes_pts_from_header(&pes), Some(pts));
        assert_eq!(pes_pts_from_header(&pes[..10]), None);
        let mut cursor = Some(pts);
        let mut rem = 0u64;
        // 1024 stereo frames = 21.333 ms = 1920 ticks exactly at 90 kHz.
        assert_eq!(advance_audio_pts(&mut cursor, &mut rem, 1024), Some(pts));
        assert_eq!(cursor, Some(pts + 1920));
        // Odd frame count carries the fractional 15/8 tick remainder.
        assert_eq!(advance_audio_pts(&mut cursor, &mut rem, 1), Some(pts + 1920));
        let after = cursor.unwrap();
        assert_eq!(rem, 7);
        assert_eq!(advance_audio_pts(&mut cursor, &mut rem, 1), Some(after));
    }

    #[test]
    fn decoder_delay_shifts_pts_back_and_wraps() {
        // 1744 samples at 48 kHz = 3270 ticks exactly (the FDK outputDelay
        // observed on the Freeview T2 HE-AAC/LATM stream).
        assert_eq!(delay_samples_to_ticks(1744), 3270);
        assert_eq!(audio_pts_with_delay(Some(90_000), 1744), Some(90_000 - 3270));
        // 481-sample MP2 filterbank delay rounds to 902 ticks.
        assert_eq!(delay_samples_to_ticks(481), 902);
        assert_eq!(audio_pts_with_delay(Some(1000), 481), Some(98));
        // Wraps below zero in the 33-bit domain.
        let wrapped = audio_pts_with_delay(Some(100), 1744).unwrap();
        assert_eq!(wrapped, (1u64 << 33) + 100 - 3270);
        assert_eq!(audio_pts_with_delay(None, 1744), None);
    }
}
