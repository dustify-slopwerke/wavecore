//! FEC building blocks for DVB-T2: BCH (GF(2^16) / GF(2^14)) and
//! quasi-cyclic LDPC (16K / 64K) decoders.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::dvbt2_tables::*;

// ---------------------------------------------------------------------------
// Binary extension fields and BCH error correction
// ---------------------------------------------------------------------------

struct Gf {
    order: u32,
    /// exp[i] = alpha^i for i in 0..2*order (alpha = x, i.e. 2).
    exp: Vec<u16>,
    /// log[a] = i such that exp[i] == a.
    log: Vec<u16>,
}

impl Gf {
    fn new(prim: u32, bits: u32) -> Self {
        let order = (1u32 << bits) - 1;
        let mut exp = vec![0u16; (2 * order) as usize];
        let mut log = vec![0u16; order as usize + 1];
        let mut x = 1u32;
        for i in 0..order {
            exp[i as usize] = x as u16;
            log[x as usize] = i as u16;
            x <<= 1;
            if x & (1 << bits) != 0 {
                x ^= prim;
            }
        }
        for i in 0..order {
            exp[(order + i) as usize] = exp[i as usize];
        }
        Gf { order, exp, log }
    }

    #[inline]
    fn mul(&self, a: u16, b: u16) -> u16 {
        if a == 0 || b == 0 {
            return 0;
        }
        let e = self.log[a as usize] as u32 + self.log[b as usize] as u32;
        self.exp[e as usize]
    }

    #[inline]
    fn inv(&self, a: u16) -> u16 {
        debug_assert!(a != 0);
        let e = self.log[a as usize] as u32;
        self.exp[((self.order - e) % self.order) as usize]
    }

    #[inline]
    fn pow_alpha(&self, e: u32) -> u16 {
        self.exp[(e % self.order) as usize]
    }
}

#[cfg(test)]
fn gf16() -> &'static Gf {
    static GF: OnceLock<Gf> = OnceLock::new();
    // DVB-T2 normal FECFRAME BCH field: x^16 + x^12 + x^3 + x + 1.
    GF.get_or_init(|| Gf::new(0x1_100b, 16))
}

/// Byte-at-a-time syndrome tables for the DVB-T2 BCH fields.  Evaluating the
/// 2t syndromes bit-by-bit over a 43 kbit codeword takes ~10 ms per block,
/// which dominated DVB-T2 decoding; processing 8 bits per table lookup makes
/// the no-error check (the common case) roughly twenty times cheaper.
struct BchTables {
    gf: Gf,
    /// log_roots[j] = log(beta^(j+1)), log_root8[j] = log(beta^(8(j+1))).
    log_roots: [u16; 32],
    log_root8: [u16; 32],
    /// table[j][byte] = sum of bit_u * roots[j]^u over the 8 bits of byte
    /// (LSB corresponds to the last bit in MSB-first order).
    tables: Vec<[u16; 256]>,
}

impl BchTables {
    fn new(prim: u32, bits: u32, root_step: u32) -> Self {
        let gf = Gf::new(prim, bits);
        let mut roots = [0u16; 32];
        let mut root8 = [0u16; 32];
        let mut log_roots = [0u16; 32];
        let mut log_root8 = [0u16; 32];
        let mut tables = Vec::with_capacity(32);
        for j in 0..32usize {
            let root = gf.pow_alpha(root_step * (j as u32 + 1));
            roots[j] = root;
            root8[j] = gf.pow_alpha(root_step * (j as u32 + 1) * 8);
            log_roots[j] = gf.log[root as usize];
            log_root8[j] = gf.log[root8[j] as usize];
            let mut pow = [0u16; 8];
            pow[0] = 1;
            for u in 1..8 {
                pow[u] = gf.mul(pow[u - 1], root);
            }
            let mut table = [0u16; 256];
            for (byte, slot) in table.iter_mut().enumerate() {
                let mut acc = 0u16;
                for u in 0..8 {
                    if byte >> u & 1 != 0 {
                        acc ^= pow[u];
                    }
                }
                *slot = acc;
            }
            tables.push(table);
        }
        BchTables {
            gf,
            log_roots,
            log_root8,
            tables,
        }
    }

    /// Fill `syn[..two_t]` with the syndromes of an MSB-first bit array.
    fn syndromes(&self, bits: &[u8], two_t: usize, syn: &mut [u16]) {
        debug_assert!(two_t <= 32);
        for slot in syn[..two_t].iter_mut() {
            *slot = 0;
        }
        let full = bits.len() / 8;
        for i in 0..full {
            let chunk = &bits[i * 8..i * 8 + 8];
            let byte = (chunk[0] & 1) << 7
                | (chunk[1] & 1) << 6
                | (chunk[2] & 1) << 5
                | (chunk[3] & 1) << 4
                | (chunk[4] & 1) << 3
                | (chunk[5] & 1) << 2
                | (chunk[6] & 1) << 1
                | (chunk[7] & 1);
            for j in 0..two_t {
                let s = syn[j];
                let e = self.gf.exp
                    [(self.gf.log[s as usize] as usize + self.log_root8[j] as usize) as usize];
                let mask = 0u16.wrapping_sub((s != 0) as u16);
                syn[j] = (e & mask) ^ self.tables[j][byte as usize];
            }
        }
        for &bit in bits.iter().skip(full * 8) {
            let b = (bit & 1) as u16;
            for j in 0..two_t {
                let s = syn[j];
                let e = self.gf.exp
                    [(self.gf.log[s as usize] as usize + self.log_roots[j] as usize) as usize];
                let mask = 0u16.wrapping_sub((s != 0) as u16);
                syn[j] = (e & mask) ^ b;
            }
        }
    }
}

fn bch_tables_16k() -> &'static BchTables {
    static TABLES: OnceLock<BchTables> = OnceLock::new();
    // For the 16K code, g1 has alpha as a root.
    TABLES.get_or_init(|| BchTables::new(0x402b, 14, 1))
}

fn bch_tables_64k() -> &'static BchTables {
    static TABLES: OnceLock<BchTables> = OnceLock::new();
    // For 64K, g1 roots are alpha^{14303 * 2^k}; use beta = alpha^14303
    // as the primitive element so the BCH roots are beta^1, beta^2, ...
    TABLES.get_or_init(|| BchTables::new(0x1_100b, 16, 14303))
}

/// Correct up to `t` bit errors in a systematic BCH codeword whose first
/// `k_bch` bits are information and whose remaining `t*bits` bits are BCH
/// parity.  `bits` is MSB-first.  Returns true when the corrected word is a
/// valid codeword (including the no-error case).
pub fn bch_correct_bits(bits: &mut [u8], t: usize, short_frame: bool) -> bool {
    let tables = if short_frame {
        bch_tables_16k()
    } else {
        bch_tables_64k()
    };
    let gf = &tables.gf;
    let n = bits.len();
    if n == 0 || t == 0 {
        return true;
    }
    let two_t = 2 * t;
    let mut syn = [0u16; 32];
    tables.syndromes(bits, two_t, &mut syn);
    if syn[..two_t].iter().all(|&s| s == 0) {
        return true;
    }
    // Berlekamp-Massey for the error locator polynomial.
    let mut c = [0u16; 32];
    let mut bpol = [0u16; 32];
    c[0] = 1;
    bpol[0] = 1;
    let mut l = 0usize;
    let mut m = 1usize;
    let mut bprev = 1u16;
    for nstep in 0..two_t {
        let mut d = syn[nstep];
        for i in 1..=l.min(nstep) {
            d ^= gf.mul(c[i], syn[nstep - i]);
        }
        if d == 0 {
            m += 1;
            continue;
        }
        let coef = gf.mul(d, gf.inv(bprev));
        let tcopy = c;
        for i in 0..=(t + 2) {
            if bpol[i] != 0 {
                c[i + m] ^= gf.mul(coef, bpol[i]);
            }
        }
        // keep c within degree t (anything above is not a genuine locator)
        for v in c.iter_mut().skip(t + 1) {
            *v = 0;
        }
        if 2 * l <= nstep {
            l = nstep + 1 - l;
            bpol = tcopy;
            bprev = d;
            m = 1;
        } else {
            m += 1;
        }
    }
    if l == 0 || l > t {
        return false;
    }
    // Chien search over polynomial degrees 0..n-1.
    let root_step = if short_frame { 1u32 } else { 14303u32 };
    let beta_inv = gf.pow_alpha((gf.order - root_step % gf.order) % gf.order);
    let mut positions = [0usize; 32];
    let mut found = 0usize;
    let mut x = 1u16;
    for deg in 0..n {
        let mut val = 0u16;
        for i in (0..=l).rev() {
            val = gf.mul(val, x);
            val ^= c[i];
        }
        if val == 0 {
            if found >= positions.len() {
                return false;
            }
            positions[found] = n - 1 - deg;
            found += 1;
        }
        x = gf.mul(x, beta_inv);
    }
    if found != l {
        return false;
    }
    for &pos in &positions[..found] {
        bits[pos] ^= 1;
    }
    // Verify that the corrected word is a codeword.
    tables.syndromes(bits, two_t, &mut syn);
    syn[..two_t].iter().all(|&s| s == 0)
}

/// Compute the BCH parity bits (MSB-first) for `t` errors using the
/// appropriate DVB-T2 polynomial set.  Used by tests and verification.
#[cfg(test)]
pub fn bch_parity(info: &[u8], t: usize, short_frame: bool) -> Vec<u8> {
    use self::dvbt2_tables_bch::*;
    let polys: &[&[u8]] = if short_frame {
        BCH_POLYS_16K
    } else {
        BCH_POLYS_64K
    };
    // Multiply the first t generator polynomials over GF(2), coefficient
    // index == exponent.
    let mut g: Vec<u8> = vec![1];
    for p in polys.iter().take(t) {
        let max_e = p.iter().map(|&e| e as usize).max().unwrap_or(0);
        let mut m = vec![0u8; max_e + 1];
        m[0] = 1;
        for &e in p.iter() {
            m[e as usize] = 1;
        }
        let mut r = vec![0u8; g.len() + m.len() - 1];
        for i in 0..g.len() {
            if g[i] == 0 {
                continue;
            }
            for j in 0..m.len() {
                if m[j] != 0 {
                    r[i + j] ^= 1;
                }
            }
        }
        g = r;
    }
    let deg = g.len() - 1;
    // Remainder of info * x^deg mod g, stored MSB-first.
    let mut reg = vec![0u8; deg];
    for &bit in info {
        let top = reg[0];
        reg.copy_within(1.., 0);
        reg[deg - 1] = 0;
        if top ^ (bit & 1) != 0 {
            for i in 0..deg {
                reg[i] ^= g[deg - 1 - i];
            }
        }
    }
    reg
}

// BCH polynomial sets kept in this module to avoid a separate generated file.
#[allow(dead_code)]
pub mod dvbt2_tables_bch {
    pub static BCH_POLYS_64K: &[&[u8]] = &[
        &[2, 3, 5, 16],
        &[1, 4, 5, 6, 8, 16],
        &[2, 3, 4, 5, 7, 8, 9, 10, 11, 16],
        &[2, 4, 6, 9, 11, 12, 14, 16],
        &[1, 2, 3, 5, 8, 9, 10, 11, 12, 16],
        &[2, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 16],
        &[2, 5, 6, 8, 9, 10, 11, 13, 15, 16],
        &[1, 2, 5, 6, 8, 9, 12, 13, 14, 16],
        &[5, 7, 9, 10, 11, 16],
        &[1, 2, 5, 7, 8, 10, 12, 13, 14, 16],
        &[2, 3, 5, 9, 11, 12, 13, 16],
        &[1, 5, 6, 7, 9, 11, 12, 16],
    ];
    pub static BCH_POLYS_16K: &[&[u8]] = &[
        &[1, 3, 5, 14],
        &[6, 8, 11, 14],
        &[1, 2, 6, 9, 10, 14],
        &[4, 7, 8, 10, 12, 14],
        &[2, 4, 6, 8, 9, 11, 13, 14],
        &[3, 7, 8, 9, 13, 14],
        &[2, 5, 6, 7, 10, 11, 13, 14],
        &[5, 8, 9, 10, 11, 14],
        &[1, 2, 3, 9, 10, 14],
        &[3, 6, 9, 11, 12, 14],
        &[4, 11, 12, 14],
        &[1, 2, 3, 5, 6, 7, 8, 10, 13, 14],
    ];
}

// ---------------------------------------------------------------------------
// LDPC
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LdpcRate {
    Rate1_4,
    Rate1_2,
    Rate3_5,
    Rate2_3,
    Rate3_4,
    Rate4_5,
    Rate5_6,
}

pub struct LdpcCode {
    pub n: usize,
    #[allow(dead_code)]
    pub k: usize,
    pub m: usize,
    #[allow(dead_code)]
    pub q: usize,
    check_start: Vec<u32>,
    #[allow(dead_code)]
    check_deg: Vec<u16>,
    var_idx: Vec<u16>,
}

impl LdpcCode {
    fn build(short: bool, rate: LdpcRate) -> Self {
        let (n, k, q, rows): (usize, usize, usize, &[&[u16]]) = match (short, rate) {
            (false, LdpcRate::Rate1_2) => (64800, 32400, 90, LDPC_64K_RATE_1_2),
            (false, LdpcRate::Rate3_5) => (64800, 38880, 72, LDPC_64K_RATE_3_5),
            (false, LdpcRate::Rate2_3) => (64800, 43200, 60, LDPC_64K_RATE_2_3),
            (false, LdpcRate::Rate3_4) => (64800, 48600, 45, LDPC_64K_RATE_3_4),
            (false, LdpcRate::Rate4_5) => (64800, 51840, 36, LDPC_64K_RATE_4_5),
            (false, LdpcRate::Rate5_6) => (64800, 54000, 30, LDPC_64K_RATE_5_6),
            (true, LdpcRate::Rate1_4) => (16200, 3240, 36, LDPC_16K_RATE_1_4),
            (true, LdpcRate::Rate1_2) => (16200, 7200, 25, LDPC_16K_RATE_1_2),
            (true, LdpcRate::Rate3_5) => (16200, 9720, 18, LDPC_16K_RATE_3_5),
            (true, LdpcRate::Rate2_3) => (16200, 10800, 15, LDPC_16K_RATE_2_3),
            (true, LdpcRate::Rate3_4) => (16200, 11880, 12, LDPC_16K_RATE_3_4),
            (true, LdpcRate::Rate4_5) => (16200, 12600, 10, LDPC_16K_RATE_4_5),
            (true, LdpcRate::Rate5_6) => (16200, 13320, 8, LDPC_16K_RATE_5_6),
            _ => (64800, 43200, 60, LDPC_64K_RATE_2_3),
        };
        let m = n - k;
        debug_assert_eq!(rows.len(), k / 360);
        // Count edges per check.
        let mut deg = vec![0u32; m];
        for i in 0..m {
            deg[i] = 1;
            if i > 0 {
                deg[i] += 1;
            }
        }
        for row in rows.iter() {
            for kk in 0..360usize {
                let base = kk * q;
                for &a in row.iter() {
                    let c = (a as usize + base) % m;
                    deg[c] += 1;
                }
            }
        }
        let mut start = vec![0u32; m + 1];
        for i in 0..m {
            start[i + 1] = start[i] + deg[i];
        }
        let e = start[m] as usize;
        let mut var_idx = vec![0u16; e];
        let mut fill = start[..m].to_vec();
        for i in 0..m {
            var_idx[fill[i] as usize] = (k + i) as u16;
            fill[i] += 1;
        }
        for i in 1..m {
            var_idx[fill[i] as usize] = (k + i - 1) as u16;
            fill[i] += 1;
        }
        for (j, row) in rows.iter().enumerate() {
            for kk in 0..360usize {
                let v = (j * 360 + kk) as u16;
                let base = kk * q;
                for &a in row.iter() {
                    let c = (a as usize + base) % m;
                    let p = fill[c] as usize;
                    var_idx[p] = v;
                    fill[c] += 1;
                }
            }
        }
        LdpcCode {
            n,
            k,
            m,
            q,
            check_start: start,
            check_deg: deg.into_iter().map(|d| d as u16).collect(),
            var_idx,
        }
    }

    pub fn edges(&self) -> usize {
        self.var_idx.len()
    }
}

static LDPC_64_1_2: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_64_3_5: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_64_2_3: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_64_3_4: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_64_4_5: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_64_5_6: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_1_4: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_1_2: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_3_5: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_2_3: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_3_4: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_4_5: OnceLock<LdpcCode> = OnceLock::new();
static LDPC_16_5_6: OnceLock<LdpcCode> = OnceLock::new();

pub fn ldpc_code(short: bool, rate: LdpcRate) -> &'static LdpcCode {
    if short {
        match rate {
            LdpcRate::Rate1_4 => LDPC_16_1_4.get_or_init(|| LdpcCode::build(true, rate)),
            LdpcRate::Rate1_2 => LDPC_16_1_2.get_or_init(|| LdpcCode::build(true, rate)),
            LdpcRate::Rate3_5 => LDPC_16_3_5.get_or_init(|| LdpcCode::build(true, rate)),
            LdpcRate::Rate2_3 => LDPC_16_2_3.get_or_init(|| LdpcCode::build(true, rate)),
            LdpcRate::Rate3_4 => LDPC_16_3_4.get_or_init(|| LdpcCode::build(true, rate)),
            LdpcRate::Rate4_5 => LDPC_16_4_5.get_or_init(|| LdpcCode::build(true, rate)),
            LdpcRate::Rate5_6 => LDPC_16_5_6.get_or_init(|| LdpcCode::build(true, rate)),
        }
    } else {
        match rate {
            LdpcRate::Rate1_2 => LDPC_64_1_2.get_or_init(|| LdpcCode::build(false, rate)),
            LdpcRate::Rate3_5 => LDPC_64_3_5.get_or_init(|| LdpcCode::build(false, rate)),
            LdpcRate::Rate2_3 => LDPC_64_2_3.get_or_init(|| LdpcCode::build(false, rate)),
            LdpcRate::Rate3_4 => LDPC_64_3_4.get_or_init(|| LdpcCode::build(false, rate)),
            LdpcRate::Rate4_5 => LDPC_64_4_5.get_or_init(|| LdpcCode::build(false, rate)),
            LdpcRate::Rate5_6 => LDPC_64_5_6.get_or_init(|| LdpcCode::build(false, rate)),
            LdpcRate::Rate1_4 => {
                LDPC_16_1_4.get_or_init(|| LdpcCode::build(true, LdpcRate::Rate1_4))
            }
        }
    }
}

pub struct LdpcWorkspace {
    llr: Vec<f32>,
    c2v: Vec<f32>,
}

impl LdpcWorkspace {
    pub fn new(code: &LdpcCode) -> Self {
        LdpcWorkspace {
            llr: vec![0.0f32; code.n],
            c2v: vec![0.0f32; code.edges()],
        }
    }

    /// Empty workspace for moving one into/out of a reuse pool.
    pub(crate) fn empty() -> Self {
        LdpcWorkspace {
            llr: Vec::new(),
            c2v: Vec::new(),
        }
    }

    pub(crate) fn matches(&self, code: &LdpcCode) -> bool {
        self.llr.len() == code.n && self.c2v.len() == code.edges()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.llr.is_empty() && self.c2v.is_empty()
    }
}

fn syndrome_ok(code: &LdpcCode, llr: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { syndrome_ok_avx2(code, llr) };
    }
    for c in 0..code.m {
        let s = code.check_start[c] as usize;
        let e = code.check_start[c + 1] as usize;
        let mut parity = 0u8;
        for idx in s..e {
            let v = code.var_idx[idx] as usize;
            parity ^= (llr[v] < 0.0) as u8;
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn syndrome_ok_avx2(code: &LdpcCode, llr: &[f32]) -> bool {
    use std::arch::x86_64::*;
    let m = code.m;
    let starts = code.check_start.as_ptr();
    let vars = code.var_idx.as_ptr();
    let llr_p = llr.as_ptr();
    let zero = _mm256_setzero_ps();
    for c in 0..m {
        let mut parity = 0u8;
        unsafe {
            let s = *starts.add(c) as usize;
            let e = *starts.add(c + 1) as usize;
            let d = e - s;
            let mut t = 0usize;
            while t + 8 <= d {
                let idx = s + t;
                let vi16 = _mm_loadu_si128(vars.add(idx) as *const __m128i);
                let vidx = _mm256_cvtepu16_epi32(vi16);
                let vals = _mm256_i32gather_ps(llr_p, vidx, 4);
                let neg = _mm256_cmp_ps(vals, zero, _CMP_LT_OQ);
                parity ^= ((_mm256_movemask_ps(neg) as u32).count_ones() & 1) as u8;
                t += 8;
            }
            while t < d {
                let v = *vars.add(s + t) as usize;
                parity ^= (*llr_p.add(v) < 0.0) as u8;
                t += 1;
            }
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

/// Layered normalised min-sum LDPC decoder.  `channel_llr` is positive for
/// bit 0 and negative for bit 1; known-zero shortened bits should be given a
/// large positive LLR and punctured bits zero.  Returns true on convergence
/// and fills `hard` (0/1 per codeword bit).
pub fn ldpc_decode(code: &LdpcCode, channel_llr: &[f32], hard: &mut [u8], max_iter: usize) -> bool {
    ldpc_decode_alpha(code, channel_llr, hard, max_iter, 0.75)
}

pub fn ldpc_decode_alpha(
    code: &LdpcCode,
    channel_llr: &[f32],
    hard: &mut [u8],
    max_iter: usize,
    alpha: f32,
) -> bool {
    let mut ws = LdpcWorkspace::new(code);
    ldpc_decode_ws(code, channel_llr, hard, max_iter, alpha, &mut ws)
}

pub fn ldpc_decode_ws(
    code: &LdpcCode,
    channel_llr: &[f32],
    hard: &mut [u8],
    max_iter: usize,
    alpha: f32,
    ws: &mut LdpcWorkspace,
) -> bool {
    ldpc_decode_ws_deadline(code, channel_llr, hard, max_iter, alpha, ws, None)
}

/// As [`ldpc_decode_ws`], but stops iterating once `deadline` (if any) has
/// passed.  Keeps a live decoder's worst-case latency bounded when a frame
/// is uncorrectable instead of spending hundreds of milliseconds per block.
pub fn ldpc_decode_ws_deadline(
    code: &LdpcCode,
    channel_llr: &[f32],
    hard: &mut [u8],
    max_iter: usize,
    alpha: f32,
    ws: &mut LdpcWorkspace,
    deadline: Option<std::time::Instant>,
) -> bool {
    ldpc_decode_ws_abort(code, channel_llr, hard, max_iter, alpha, ws, deadline, None)
}

/// As [`ldpc_decode_ws_deadline`], with an optional abort flag polled once
/// per iteration so redundant attempts for an already-decoded block stop
/// promptly.
pub fn ldpc_decode_ws_abort(
    code: &LdpcCode,
    channel_llr: &[f32],
    hard: &mut [u8],
    max_iter: usize,
    alpha: f32,
    ws: &mut LdpcWorkspace,
    deadline: Option<std::time::Instant>,
    abort: Option<&AtomicBool>,
) -> bool {
    debug_assert_eq!(channel_llr.len(), code.n);
    debug_assert_eq!(hard.len(), code.n);
    ws.llr.clear();
    ws.llr.extend_from_slice(channel_llr);
    let ok = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { ldpc_decode_ws_avx2(code, ws, max_iter, alpha, deadline, abort) }
            } else {
                ldpc_decode_ws_scalar(code, ws, max_iter, alpha, deadline, abort)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            ldpc_decode_ws_scalar(code, ws, max_iter, alpha, deadline, abort)
        }
    };
    for (i, &l) in ws.llr.iter().enumerate() {
        hard[i] = (l < 0.0) as u8;
    }
    ok
}

fn ldpc_decode_ws_scalar(
    code: &LdpcCode,
    ws: &mut LdpcWorkspace,
    max_iter: usize,
    alpha: f32,
    deadline: Option<std::time::Instant>,
    abort: Option<&AtomicBool>,
) -> bool {
    let m = code.m;
    let starts = code.check_start.as_ptr();
    let vars = code.var_idx.as_ptr();
    let mut ok = false;
    let mut v2c = [0.0f32; 64];
    ws.c2v.fill(0.0);
    let llr_p = ws.llr.as_mut_ptr();
    let c2v_p = ws.c2v.as_mut_ptr();
    for _iter in 0..max_iter {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d)
            || abort.is_some_and(|a| a.load(Ordering::Relaxed))
        {
            break;
        }
        // SAFETY: check_start has m+1 monotone offsets into var_idx; every
        // var_idx value is < n; c2v has one entry per edge.
        unsafe {
            for c in 0..m {
                let s = *starts.add(c) as usize;
                let e = *starts.add(c + 1) as usize;
                let d = e - s;
                if d > v2c.len() {
                    continue;
                }
                let mut parity = 0u8;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                for t in 0..d {
                    let idx = s + t;
                    let v = *vars.add(idx) as usize;
                    let val = *llr_p.add(v) - *c2v_p.add(idx);
                    *v2c.get_unchecked_mut(t) = val;
                    parity ^= (val < 0.0) as u8;
                    let a = val.abs();
                    let new1 = min1.min(a);
                    let new2 = min2.min(a.max(min1));
                    min1 = new1;
                    min2 = new2;
                }
                for t in 0..d {
                    let idx = s + t;
                    let v = *vars.add(idx) as usize;
                    let val = *v2c.get_unchecked(t);
                    let a = val.abs();
                    let mag = if a == min1 { min2 } else { min1 };
                    let sign_neg = parity ^ ((val < 0.0) as u8);
                    let signed = f32::from_bits(mag.to_bits() | ((sign_neg as u32) << 31));
                    let new = alpha * signed;
                    *llr_p.add(v) = val + new;
                    *c2v_p.add(idx) = new;
                }
            }
        }
        if syndrome_ok(code, &ws.llr) {
            ok = true;
            break;
        }
    }
    ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hmin_ps(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let t = _mm256_min_ps(v, _mm256_permute2f128_ps(v, v, 0x01));
    let t = _mm256_min_ps(t, _mm256_shuffle_ps(t, t, 0x4E));
    _mm256_min_ps(t, _mm256_shuffle_ps(t, t, 0xB1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ldpc_decode_ws_avx2(
    code: &LdpcCode,
    ws: &mut LdpcWorkspace,
    max_iter: usize,
    alpha: f32,
    deadline: Option<std::time::Instant>,
    abort: Option<&AtomicBool>,
) -> bool {
    use std::arch::x86_64::*;
    let m = code.m;
    let starts = code.check_start.as_ptr();
    let vars = code.var_idx.as_ptr();
    let llr_p = ws.llr.as_mut_ptr();
    let c2v_p = ws.c2v.as_mut_ptr();
    let mut ok = false;
    let mut syn_ok: bool;
    let mut v2c = [0.0f32; 64];
    let zero = _mm256_setzero_ps();
    let inf = _mm256_set1_ps(f32::INFINITY);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN as u32 as i32));
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let alpha_vec = _mm256_set1_ps(alpha);
    let use_alpha = alpha != 1.0;
    // The first iteration ignores c2v, so the workspace does not need a
    // ~900 KB zero-fill per codeword.  Expanding the loop body with a
    // constant `first` keeps the hot path branch-free.
    macro_rules! process_checks {
        ($first:expr) => {
            unsafe {
                for c in 0..m {
                    let s = *starts.add(c) as usize;
                    let e = *starts.add(c + 1) as usize;
                    let d = e - s;
                    if d > v2c.len() {
                        continue;
                    }
                    let mut parity = 0u8;
                    let mut syn_parity = 0u8;
                    let mut min1 = f32::INFINITY;
                    let mut min2 = f32::INFINITY;
                    let mut t = 0usize;
                    while t + 8 <= d {
                        let idx = s + t;
                        let vi16 = _mm_loadu_si128(vars.add(idx) as *const __m128i);
                        let vidx = _mm256_cvtepu16_epi32(vi16);
                        let vals = _mm256_i32gather_ps(llr_p, vidx, 4);
                        let cv = if $first {
                            zero
                        } else {
                            _mm256_loadu_ps(c2v_p.add(idx))
                        };
                        let val = _mm256_sub_ps(vals, cv);
                        _mm256_storeu_ps(v2c.as_mut_ptr().add(t), val);
                        let sneg = _mm256_cmp_ps(vals, zero, _CMP_LT_OQ);
                        syn_parity ^= ((_mm256_movemask_ps(sneg) as u32).count_ones() & 1) as u8;
                        let neg = _mm256_cmp_ps(val, zero, _CMP_LT_OQ);
                        parity ^= ((_mm256_movemask_ps(neg) as u32).count_ones() & 1) as u8;
                        let a = _mm256_and_ps(val, abs_mask);
                        let vmin1 = hmin_ps(a);
                        let eq = _mm256_cmp_ps(a, vmin1, _CMP_EQ_OQ);
                        let bits = _mm256_movemask_ps(eq) as u32;
                        let first = bits.trailing_zeros();
                        let lane_eq =
                            _mm256_cmp_ps(lanes, _mm256_set1_ps(first as f32), _CMP_EQ_OQ);
                        let a2 = _mm256_blendv_ps(a, inf, lane_eq);
                        let vmin2 = hmin_ps(a2);
                        let v1 = _mm_cvtss_f32(_mm256_castps256_ps128(vmin1));
                        let v2 = _mm_cvtss_f32(_mm256_castps256_ps128(vmin2));
                        let first_min = min1.min(v1);
                        let second_min = if min1 <= v1 {
                            min2.min(v1)
                        } else {
                            v2.min(min1)
                        };
                        min1 = first_min;
                        min2 = second_min;
                        t += 8;
                    }
                    while t < d {
                        let idx = s + t;
                        let v = *vars.add(idx) as usize;
                        let cv = if $first { 0.0 } else { *c2v_p.add(idx) };
                        let raw = *llr_p.add(v);
                        syn_parity ^= (raw < 0.0) as u8;
                        let val = raw - cv;
                        v2c[t] = val;
                        parity ^= (val < 0.0) as u8;
                        let a = val.abs();
                        let new1 = min1.min(a);
                        let new2 = min2.min(a.max(min1));
                        min1 = new1;
                        min2 = new2;
                        t += 1;
                    }
                    if syn_parity != 0 {
                        syn_ok = false;
                    }
                    let min1v = _mm256_set1_ps(min1);
                    let min2v = _mm256_set1_ps(min2);
                    let mut t = 0usize;
                    while t + 8 <= d {
                        let idx = s + t;
                        let val = _mm256_loadu_ps(v2c.as_ptr().add(t));
                        let a = _mm256_and_ps(val, abs_mask);
                        let is_min = _mm256_cmp_ps(a, min1v, _CMP_EQ_OQ);
                        let mag = _mm256_blendv_ps(min1v, min2v, is_min);
                        let neg = _mm256_cmp_ps(val, zero, _CMP_LT_OQ);
                        let mut signs = _mm256_castps_si256(neg);
                        if parity != 0 {
                            signs = _mm256_xor_si256(signs, _mm256_set1_epi32(-1));
                        }
                        let signed =
                            _mm256_or_ps(mag, _mm256_and_ps(_mm256_castsi256_ps(signs), sign_mask));
                        let new = if use_alpha {
                            _mm256_mul_ps(signed, alpha_vec)
                        } else {
                            signed
                        };
                        let sum = _mm256_add_ps(val, new);
                        _mm256_storeu_ps(c2v_p.add(idx), new);
                        let vi16 = _mm_loadu_si128(vars.add(idx) as *const __m128i);
                        let vidx = _mm256_cvtepu16_epi32(vi16);
                        let mut idxs = [0i32; 8];
                        let mut sums = [0.0f32; 8];
                        _mm256_storeu_si256(idxs.as_mut_ptr() as *mut __m256i, vidx);
                        _mm256_storeu_ps(sums.as_mut_ptr(), sum);
                        for k in 0..8 {
                            *llr_p.add(idxs[k] as usize) = sums[k];
                        }
                        t += 8;
                    }
                    while t < d {
                        let idx = s + t;
                        let v = *vars.add(idx) as usize;
                        let val = v2c[t];
                        let a = val.abs();
                        let mag = if a == min1 { min2 } else { min1 };
                        let sign_neg = parity ^ ((val < 0.0) as u8);
                        let signed = f32::from_bits(mag.to_bits() | ((sign_neg as u32) << 31));
                        let new = alpha * signed;
                        *llr_p.add(v) = val + new;
                        *c2v_p.add(idx) = new;
                        t += 1;
                    }
                }
            }
        };
    }
    for iter in 0..max_iter {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d)
            || abort.is_some_and(|a| a.load(Ordering::Relaxed))
        {
            break;
        }
        syn_ok = true;
        if iter == 0 {
            process_checks!(true);
        } else {
            process_checks!(false);
        }
        // The first check-node pass also computes the syndrome of the
        // current hard decisions; stop before the update pass once all
        // parities are satisfied.
        if syn_ok {
            ok = true;
            break;
        }
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gf16_field_basics() {
        let gf = gf16();
        assert_eq!(gf.mul(2, 0x8000), 0x100b);
        assert_eq!(gf.mul(gf.inv(1234), 1234), 1);
        assert_eq!(gf.pow_alpha(gf.order), 1);
    }

    #[test]
    fn bch_parity_matches_reference_pattern() {
        let info: Vec<u8> = (0..43040).map(|i| (i & 1) as u8).collect();
        let p = bch_parity(&info, 10, false);
        assert_eq!(p.len(), 160);
        let s: String = p[..32].iter().map(|b| b.to_string()).collect();
        assert_eq!(s, "11110100000100111000111111111101");
        let s2: String = p[p.len() - 16..].iter().map(|b| b.to_string()).collect();
        assert_eq!(s2, "0000011001000100");
    }

    #[test]
    fn bch_corrects_capture_style_errors() {
        // Codeword length 43200 rate 2/3 style; random message, encode with
        // bch_parity, inject 10 errors, and check correction.
        let k = 43040usize;
        let t = 10usize;
        let mut rng = 0x9e37_79b9u32;
        let bits: Vec<u8> = (0..k)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ((rng >> 24) & 1) as u8
            })
            .collect();
        let par = bch_parity(&bits, t, false);
        assert_eq!(par.len(), t * 16);
        let mut cw = bits.clone();
        cw.extend_from_slice(&par);
        // A valid codeword must pass.
        let mut valid = cw.clone();
        assert!(bch_correct_bits(&mut valid, t, false));
        assert_eq!(valid, cw);
        // Inject t errors in distinct positions.
        let mut err = cw.clone();
        for e in 0..t {
            let pos = (e * 2345 + 17) % cw.len();
            err[pos] ^= 1;
        }
        assert!(bch_correct_bits(&mut err, t, false));
        assert_eq!(err, cw);
    }

    #[test]
    fn bch_short_frame_corrects_12_errors() {
        let k = 7032usize;
        let t = 12usize;
        let mut rng = 0x1234_5678u32;
        let bits: Vec<u8> = (0..k)
            .map(|_| {
                rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
                ((rng >> 16) & 1) as u8
            })
            .collect();
        let par = bch_parity(&bits, t, true);
        assert_eq!(par.len(), t * 14);
        let mut cw = bits.clone();
        cw.extend_from_slice(&par);
        let mut err = cw.clone();
        for e in 0..t {
            let pos = (e * 577 + 3) % cw.len();
            err[pos] ^= 1;
        }
        assert!(bch_correct_bits(&mut err, t, true));
        assert_eq!(err, cw);
    }
}
