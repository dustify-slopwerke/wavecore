//! Shared in-place interleaved-complex FFT used by the OFDM broadcast
//! decoders (DVB-T, DVB-T2, DAB).
//!
//! Plans store bit-reversal swaps and per-stage twiddles laid out
//! contiguously for SIMD loads.  The AVX2 path processes four interleaved
//! complex numbers per vector with the same per-operation rounding order as
//! the scalar path, so results match exactly.

thread_local! {
    static FFT_PLANS: std::cell::RefCell<std::collections::HashMap<usize, std::sync::Arc<FftPlan>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Return a cached plan for `n`, so repeated per-frame FFT construction only
/// pays the bit-reversal/twiddle setup once per size per thread.
pub(crate) fn plan_for(n: usize) -> std::sync::Arc<FftPlan> {
    FFT_PLANS.with(|plans| {
        let existing = plans.borrow().get(&n).cloned();
        if let Some(plan) = existing {
            return plan;
        }
        let plan = std::sync::Arc::new(FftPlan::new(n));
        plans.borrow_mut().insert(n, plan.clone());
        plan
    })
}

pub(crate) struct FftPlan {
    pub(crate) n: usize,
    swaps: Vec<(u32, u32)>,
    /// Interleaved (re, im) twiddles, concatenated stage by stage
    /// (len 2, 4, 8, ...).  Stage `len` uses `len/2` complex entries.
    tw: Vec<f32>,
}

impl FftPlan {
    pub(crate) fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let bits = n.trailing_zeros();
        let mut swaps = Vec::with_capacity(n / 2);
        for i in 0..n {
            let mut v = i as u32;
            let mut rev = 0u32;
            for _ in 0..bits {
                rev = (rev << 1) | (v & 1);
                v >>= 1;
            }
            if i < rev as usize {
                swaps.push((i as u32, rev));
            }
        }
        let mut tw = Vec::with_capacity((n + 2) * 2);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            for k in 0..half {
                let angle = -std::f64::consts::TAU * k as f64 / len as f64;
                tw.push(angle.cos() as f32);
                tw.push(angle.sin() as f32);
            }
            len <<= 1;
        }
        FftPlan { n, swaps, tw }
    }

    /// In-place forward FFT.  `data` must point to `n` interleaved (re, im)
    /// pairs.
    ///
    /// # Safety
    /// `data` must be valid for reads and writes of `2 * self.n` f32 values
    /// and not alias anything else for the duration of the call.
    pub(crate) unsafe fn fft_raw(&self, data: *mut f32) {
        unsafe {
            for &(i, j) in &self.swaps {
                let a = data.add(i as usize * 2);
                let b = data.add(j as usize * 2);
                let ar = *a;
                let ai = *a.add(1);
                *a = *b;
                *a.add(1) = *b.add(1);
                *b = ar;
                *b.add(1) = ai;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { self.fft_avx2(data) };
                return;
            }
        }
        unsafe { self.fft_scalar(data) };
    }

    unsafe fn fft_scalar(&self, data: *mut f32) {
        let n = self.n;
        let mut len = 2usize;
        let mut tw_off = 0usize; // in complex twiddle entries
        unsafe {
            while len <= n {
                let half = len / 2;
                let mut start = 0usize;
                while start < n {
                    for k in 0..half {
                        let wi = tw_off + k;
                        let wr = *self.tw.get_unchecked(wi * 2);
                        let wi_ = *self.tw.get_unchecked(wi * 2 + 1);
                        let u = data.add((start + k) * 2);
                        let v = data.add((start + k + half) * 2);
                        let ur = *u;
                        let ui = *u.add(1);
                        let vr = *v;
                        let vi = *v.add(1);
                        let pr = vr * wr - vi * wi_;
                        let pi = vr * wi_ + vi * wr;
                        *u = ur + pr;
                        *u.add(1) = ui + pi;
                        *v = ur - pr;
                        *v.add(1) = ui - pi;
                    }
                    start += len;
                }
                len <<= 1;
                tw_off += half;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn fft_avx2(&self, data: *mut f32) {
        use std::arch::x86_64::*;
        let n = self.n;
        let twp = self.tw.as_ptr();
        let mut len = 2usize;
        let mut tw_off = 0usize; // in complex twiddle entries
        while len <= n {
            let half = len / 2;
            let tw_stage = unsafe { twp.add(tw_off * 2) };
            let mut start = 0usize;
            while start < n {
                let mut k = 0usize;
                while k + 4 <= half {
                    unsafe {
                        let up = data.add((start + k) * 2);
                        let vp = data.add((start + k + half) * 2);
                        let wp = tw_stage.add(k * 2);
                        let u = _mm256_loadu_ps(up);
                        let v = _mm256_loadu_ps(vp);
                        let w = _mm256_loadu_ps(wp);
                        // Complex multiply 4 interleaved pairs: v * w.
                        let vr = _mm256_moveldup_ps(v);
                        let vi = _mm256_movehdup_ps(v);
                        let ws = _mm256_permute_ps(w, 0xB1);
                        let t1 = _mm256_mul_ps(vr, w);
                        let t2 = _mm256_mul_ps(vi, ws);
                        let prod = _mm256_addsub_ps(t1, t2);
                        _mm256_storeu_ps(up, _mm256_add_ps(u, prod));
                        _mm256_storeu_ps(vp, _mm256_sub_ps(u, prod));
                    }
                    k += 4;
                }
                for k in k..half {
                    let wi = tw_off + k;
                    let wr = self.tw[wi * 2];
                    let wi_ = self.tw[wi * 2 + 1];
                    unsafe {
                        let u = data.add((start + k) * 2);
                        let v = data.add((start + k + half) * 2);
                        let ur = *u;
                        let ui = *u.add(1);
                        let vr = *v;
                        let vi = *v.add(1);
                        let pr = vr * wr - vi * wi_;
                        let pi = vr * wi_ + vi * wr;
                        *u = ur + pr;
                        *u.add(1) = ui + pi;
                        *v = ur - pr;
                        *v.add(1) = ui - pi;
                    }
                }
                start += len;
            }
            len <<= 1;
            tw_off += half;
        }
    }
}
