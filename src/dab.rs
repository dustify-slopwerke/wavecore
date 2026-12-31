//! DAB (ETSI EN 300 401) Mode I receiver.
//!
//! Self-contained implementation of the reception path needed to recover the
//! ensemble and service signalled in the Fast Information Channel:
//!
//! ```text
//! complex IQ -> linear resampler (2.048 MS/s) -> null-symbol acquisition
//!            -> PRS correlation -> OFDM FFT (2048) -> DQPSK differential soft bits
//!            -> FIC depuncture / Viterbi / PRBS -> 12 FIBs (CRC-16)
//!            -> FIG 0/0, 0/1, 0/2, 0/17, 1/0, 1/1, 1/5 parsing
//! ```
//!
//! Only Mode I is supported (Tu = 2048, Tg = 504, Ts = 2552, Tnull = 2656,
//! frame = 196608 samples at 2.048 MS/s, 1536 active carriers).
//!
//! Input samples are expected to be complex baseband centred on the DAB
//! channel (carriers -768 kHz .. +768 kHz around DC).  When `sample_rate`
//! differs from 2.048 MS/s the IQ stream is linearly interpolated to
//! 2.048 MS/s; no anti-alias filter is applied, so the caller should make
//! sure the band around the channel is reasonably free of out-of-band
//! signals when feeding a higher sample rate.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::{FRAC_1_SQRT_2, LN_2, TAU};

use crate::dab_audio::{DabPlusDecoder, Mp2Decoder, PCM_RATE};

/// Baseband sample rate of DAB Mode I.
pub const SAMPLE_RATE: f64 = 2_048_000.0;
const T_U: usize = 2048;
const T_G: usize = 504;
const T_S: usize = T_U + T_G;
const T_NULL: usize = 2656;
const T_F: usize = 196_608;
const K: usize = 1536;
const FIC_SYMBOLS: usize = 3;
const BITS_PER_SYMBOL: usize = 2 * K;
const FIC_BITS: usize = FIC_SYMBOLS * BITS_PER_SYMBOL;
const FIB_BYTES: usize = 32;
const BLOCK_BITS: usize = 2304; // 3 coded FIBs in one FIC block
/// FFT window advance into the guard interval (middle of the cyclic prefix).
const WIN_ADV: usize = T_G / 2;
/// Samples needed from the start of the null symbol to the end of the last FIC symbol.
const FIC_SAMPLES: usize = T_NULL + FIC_SYMBOLS * T_S + T_G - WIN_ADV + T_U;
const BLOCK: usize = 64;
const MAX_CARRIER_OFFSET: i32 = 35;

// ---------------------------------------------------------------------------
// Output types
// ---------------------------------------------------------------------------

/// Audio coding carried by a DAB stream audio service component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DabAudioCodec {
    /// Original DAB audio: MPEG-1 Audio Layer II.
    Dab,
    /// DAB+ audio: HE-AAC v2.
    DabPlus,
}

/// One service recovered from the FIC.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DabService {
    /// Service identifier (16-bit SId, or 32-bit for data services).
    pub service_id: u32,
    /// Programme/service label (FIG 1/1, 1/5, or component label).
    pub label: String,
    /// Short label selected by the label flag bits (usually 8 characters).
    pub short_label: Option<String>,
    /// Primary component id: sub-channel id (stream modes) or SCId (packet mode).
    pub component_id: u32,
    /// Audio coding when the primary component is stream audio.
    pub codec: Option<DabAudioCodec>,
    /// Sub-channel identifier for stream audio/data primary components.
    pub subchannel: Option<u8>,
    /// Sub-channel bit rate in kbit/s, when known from FIG 0/1.
    pub bitrate_kbps: u16,
}

/// Decoded PCM from the selected DAB/DAB+ audio service.
#[derive(Clone, Debug)]
pub struct DabAudio {
    /// Time of the transmission frame that produced this chunk, in seconds
    /// from the start of the input stream.
    pub time_s: f64,
    /// Service identifier whose audio this is.
    pub service_id: u32,
    /// Always 48 kHz stereo interleaved `f32` in this implementation.
    pub sample_rate: u32,
    /// Channel count (2: interleaved stereo).
    pub channels: u8,
    /// Audio codec used by the service.
    pub codec: DabAudioCodec,
    /// Interleaved stereo PCM samples in -1.0..1.0.
    pub samples: Vec<f32>,
}

/// Snapshot of the decoded ensemble and its services after a frame that
/// brought new information.
#[derive(Clone, Debug, Default)]
pub struct DabFrame {
    /// Time of the start of the transmission frame's null symbol, in seconds
    /// from the beginning of the input stream.
    pub time_s: f64,
    /// Ensemble label (FIG 1/0), empty until received.
    pub ensemble: String,
    /// Ensemble identifier (FIG 0/0), 0 until received.
    pub ensemble_id: u16,
    /// Services found in this and previous frames of the same ensemble.
    pub services: Vec<DabService>,
    /// Number of FIBs CRC-checked in this transmission frame (12 in Mode I).
    pub fib_total: u32,
    /// Number of FIBs that failed their CRC in this frame.
    pub fib_errors: u32,
    /// True if all FIBs of this frame passed their CRC.
    pub crc_ok: bool,
}

/// Live receiver diagnostics snapshot for the DAB/DAB+ decoder.
#[derive(Clone, Debug, Default)]
pub struct DabDiagnostics {
    pub synced: bool,
    pub ensemble: String,
    pub ensemble_id: u16,
    pub services: usize,
    pub selected_service: Option<u32>,
    /// Residual carrier frequency offset in Hz (integer + fractional bins).
    pub freq_offset_hz: f32,
    /// Transmission frames decoded since sync.
    pub fib_frames: u64,
    /// FIBs CRC-checked and failed across those frames.
    pub fibs_checked: u64,
    pub fibs_failed: u64,
    /// Whether every FIB in the last decoded frame passed CRC.
    pub last_crc_ok: bool,
    /// Differential-DQPSK fourth-power coherence (0..1); higher is cleaner.
    pub rho: f32,
    /// DQPSK modulation error ratio estimate, in dB.
    pub mer_db: f32,
    /// Normalised DQPSK constellation points (unit circle, ideal ±0.707).
    pub constellation_points: Vec<(f32, f32)>,
}

// ---------------------------------------------------------------------------
// Complex helper (self-contained, no external FFT crate)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct C {
    re: f32,
    im: f32,
}

impl C {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        C { re, im }
    }
    #[inline]
    fn conj(self) -> Self {
        C::new(self.re, -self.im)
    }
    #[inline]
    fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn norm(self) -> f32 {
        self.norm_sqr().sqrt()
    }
    #[inline]
    fn arg(self) -> f32 {
        self.im.atan2(self.re)
    }
    #[inline]
    fn from_polar(r: f32, phi: f32) -> Self {
        C::new(r * phi.cos(), r * phi.sin())
    }
    #[inline]
    fn scale(self, s: f32) -> Self {
        C::new(self.re * s, self.im * s)
    }
}

impl std::ops::Add for C {
    type Output = C;
    #[inline]
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}
impl std::ops::Sub for C {
    type Output = C;
    #[inline]
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}
impl std::ops::Mul for C {
    type Output = C;
    #[inline]
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl std::ops::AddAssign for C {
    #[inline]
    fn add_assign(&mut self, o: C) {
        self.re += o.re;
        self.im += o.im;
    }
}

/// Radix-2 FFT of fixed size `n` (power of two) using the shared SIMD plan.
struct Fft {
    plan: std::sync::Arc<crate::fft::FftPlan>,
}

impl Fft {
    fn new(n: usize) -> Self {
        Fft {
            plan: crate::fft::plan_for(n),
        }
    }

    fn fft(&self, data: &mut [C]) {
        debug_assert_eq!(data.len(), self.plan.n);
        // SAFETY: C is repr(C) with (re, im); data has plan.n elements.
        unsafe { self.plan.fft_raw(data.as_mut_ptr() as *mut f32) };
    }

    #[cfg(test)]
    fn ifft(&self, data: &mut [C]) {
        for x in data.iter_mut() {
            *x = x.conj();
        }
        self.fft(data);
        let inv = 1.0 / self.n() as f32;
        for x in data.iter_mut() {
            let c = x.conj();
            *x = c.scale(inv);
        }
    }

    #[cfg(test)]
    fn n(&self) -> usize {
        self.plan.n
    }
}

// ---------------------------------------------------------------------------
// Mode I constants: phase reference symbol and frequency interleaver
// ---------------------------------------------------------------------------

/// FFT bin index of carrier `k` (-768..=768, k != 0).
#[inline]
fn carrier_bin(k: i32) -> usize {
    if k < 0 {
        (k + T_U as i32) as usize
    } else {
        k as usize
    }
}

/// (k, bin) of all active carriers in ascending carrier order.
fn active_carriers() -> Vec<(i32, usize)> {
    (-(K as i32) / 2..=(K as i32) / 2)
        .filter(|&k| k != 0)
        .map(|k| (k, carrier_bin(k)))
        .collect()
}

// Phase reference symbol, table 23 of EN 300 401: (k_min, i, n), k' = k_min.
const PRS_TABLE: [(i32, usize, i32); 48] = [
    (-768, 0, 1),
    (-736, 1, 2),
    (-704, 2, 0),
    (-672, 3, 1),
    (-640, 0, 3),
    (-608, 1, 2),
    (-576, 2, 2),
    (-544, 3, 3),
    (-512, 0, 2),
    (-480, 1, 1),
    (-448, 2, 2),
    (-416, 3, 3),
    (-384, 0, 1),
    (-352, 1, 2),
    (-320, 2, 3),
    (-288, 3, 3),
    (-256, 0, 2),
    (-224, 1, 2),
    (-192, 2, 2),
    (-160, 3, 1),
    (-128, 0, 1),
    (-96, 1, 3),
    (-64, 2, 1),
    (-32, 3, 2),
    (1, 0, 3),
    (33, 3, 1),
    (65, 2, 1),
    (97, 1, 1),
    (129, 0, 2),
    (161, 3, 2),
    (193, 2, 1),
    (225, 1, 0),
    (257, 0, 2),
    (289, 3, 2),
    (321, 2, 3),
    (353, 1, 3),
    (385, 0, 0),
    (417, 3, 2),
    (449, 2, 1),
    (481, 1, 3),
    (513, 0, 3),
    (545, 3, 3),
    (577, 2, 3),
    (609, 1, 0),
    (641, 0, 3),
    (673, 3, 0),
    (705, 2, 1),
    (737, 1, 1),
];

const PRS_H: [[i32; 32]; 4] = [
    [
        0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1, 0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2,
        1, 1,
    ],
    [
        0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0, 0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3,
        3, 0,
    ],
    [
        0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3, 0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0,
        1, 3,
    ],
    [
        0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2, 0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1,
        3, 2,
    ],
];

/// Phase of the phase reference symbol on carrier `k`, in multiples of pi/2.
fn prs_phase_quadrant(k: i32) -> i32 {
    for &(kmin, i, n) in PRS_TABLE.iter() {
        if k >= kmin && k < kmin + 32 {
            return (PRS_H[i][(k - kmin) as usize] + n) & 3;
        }
    }
    0
}

/// Phase reference symbol in FFT bin order (inactive bins zero).
fn prs_bins() -> Vec<C> {
    let mut v = vec![C::default(); T_U];
    for &(k, bin) in active_carriers().iter() {
        let phi = prs_phase_quadrant(k) as f32 * std::f32::consts::FRAC_PI_2;
        v[bin] = C::from_polar(1.0, phi);
    }
    v
}

/// Frequency interleaver: logical QPSK symbol `n` is carried on carrier table[n].
fn frequency_interleaver() -> Vec<i32> {
    let mut table = Vec::with_capacity(K);
    let mut a = 0usize;
    for _ in 0..T_U {
        if (256..=1792).contains(&a) && a != 1024 {
            table.push(a as i32 - 1024);
        }
        a = (13 * a + 511) % T_U;
    }
    debug_assert_eq!(table.len(), K);
    table
}

// ---------------------------------------------------------------------------
// CRC, energy dispersal and bit packing
// ---------------------------------------------------------------------------

/// CRC-16 CCITT, polynomial x^16 + x^12 + x^5 + 1, preset 0xFFFF, inverted.
fn crc16_ccitt(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    !crc
}

/// Check a block whose last two bytes hold the big-endian inverted CRC-16.
fn check_crc16(block: &[u8]) -> bool {
    if block.len() < 2 {
        return false;
    }
    let n = block.len() - 2;
    let crc = ((block[n] as u16) << 8) | block[n + 1] as u16;
    crc16_ccitt(&block[..n]) == crc
}

/// Energy dispersal PRBS (x^9 + x^5 + 1, all-ones preset) as a bit vector.
fn prbs(len: usize) -> Vec<u8> {
    let mut reg: u16 = 0x1FF;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bit = ((reg >> 8) ^ (reg >> 4)) & 1;
        reg = ((reg << 1) | bit) & 0x1FF;
        out.push(bit as u8);
    }
    out
}

/// Pack bits MSB first into bytes.
fn pack_bits_into(bits: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(bits.len().div_ceil(8));
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            b |= (bit & 1) << (7 - i);
        }
        out.push(b);
    }
}

// ---------------------------------------------------------------------------
// FIC depuncturing and Viterbi decoding
// ---------------------------------------------------------------------------

const PI_15: u32 = 0xEEEE_EEEC;
const PI_16: u32 = 0xEEEE_EEEE;
const PI_X: u32 = 0x00CC_CCCC;

/// Depuncturing pattern: `true` for every mother-code position transmitted.
struct FicPattern {
    keep: Vec<bool>,
}

impl FicPattern {
    fn new() -> Self {
        let mut keep = Vec::with_capacity(3096);
        let mut push = |count: usize, pi: u32| {
            for _ in 0..count * 4 {
                for b in (0..32).rev() {
                    keep.push((pi >> b) & 1 == 1);
                }
            }
        };
        push(21, PI_16);
        push(3, PI_15);
        for b in (0..24).rev() {
            keep.push((PI_X >> b) & 1 == 1);
        }
        debug_assert_eq!(keep.iter().filter(|&&k| k).count(), BLOCK_BITS);
        FicPattern { keep }
    }

    fn depuncture_into(&self, input: &[i8], out: &mut Vec<i8>) {
        out.clear();
        out.reserve(self.keep.len());
        let mut it = input.iter();
        for &k in &self.keep {
            if k {
                out.push(*it.next().unwrap_or(&0));
            } else {
                out.push(0);
            }
        }
    }
}

const POLYS: [u8; 4] = [0o133, 0o171, 0o145, 0o133];
const STATES: usize = 64;

#[inline]
fn parity(x: u8) -> u8 {
    (x.count_ones() & 1) as u8
}

/// Soft-decision Viterbi decoder for the DAB mother code (K = 7, rate 1/4).
/// Soft inputs are `i8`: positive means bit 0, negative bit 1, 0 erasure.
struct Viterbi {
    outputs: [u8; 128],
    decisions: Vec<u64>,
    trace: Vec<u8>,
}

impl Viterbi {
    fn new() -> Self {
        let mut outputs = [0u8; 128];
        for (w, out) in outputs.iter_mut().enumerate() {
            let mut o = 0u8;
            for (j, &p) in POLYS.iter().enumerate() {
                o |= parity(w as u8 & p) << (3 - j);
            }
            *out = o;
        }
        Viterbi {
            outputs,
            decisions: Vec::new(),
            trace: Vec::new(),
        }
    }

    /// Decode `soft` (length 4 * (n + 6)) into `n` bits; the encoder starts
    /// and ends in state zero (6 tail bits).
    fn decode(&mut self, soft: &[i8], out: &mut Vec<u8>) {
        let steps = soft.len() / 4;
        out.clear();
        if steps < 6 {
            return;
        }
        // Ping-pong metric buffers avoid copying 64 metrics every trellis step.
        let mut bufs = [[i32::MIN / 2; STATES]; 2];
        bufs[0][0] = 0;
        let mut cur = 0usize;
        self.decisions.clear();
        self.decisions.reserve(steps);

        let mut bm = [0i32; 16];
        let outputs = &self.outputs;
        for step in 0..steps {
            let s = &soft[step * 4..step * 4 + 4];
            let r = [s[0] as i32, s[1] as i32, s[2] as i32, s[3] as i32];
            for (pattern, m) in bm.iter_mut().enumerate() {
                let mut acc = 0i32;
                for j in 0..4 {
                    let bit = (pattern >> (3 - j)) & 1;
                    acc += if bit == 0 { r[j] } else { -r[j] };
                }
                *m = acc;
            }
            let mut dec = 0u64;
            {
                let (lo, hi) = bufs.split_at_mut(1);
                let (metrics, next) = if cur == 0 {
                    (&lo[0], &mut hi[0])
                } else {
                    (&hi[0], &mut lo[0])
                };
                for i in 0..32 {
                    let p0 = 2 * i;
                    let p1 = 2 * i + 1;
                    let m00 = metrics[p0] + bm[outputs[p0] as usize];
                    let m01 = metrics[p1] + bm[outputs[p1] as usize];
                    let m10 = metrics[p0] + bm[outputs[64 | p0] as usize];
                    let m11 = metrics[p1] + bm[outputs[64 | p1] as usize];
                    if m01 > m00 {
                        next[i] = m01;
                        dec |= 1 << i;
                    } else {
                        next[i] = m00;
                    }
                    if m11 > m10 {
                        next[i + 32] = m11;
                        dec |= 1 << (i + 32);
                    } else {
                        next[i + 32] = m10;
                    }
                }
            }
            cur ^= 1;
            if step & 63 == 63 {
                let metrics = &mut bufs[cur];
                let max = *metrics.iter().max().unwrap_or(&0);
                for m in metrics.iter_mut() {
                    *m -= max;
                }
            }
            self.decisions.push(dec);
        }

        // Trace back from state 0 (terminated trellis).
        self.trace.clear();
        self.trace.resize(steps, 0);
        let mut state = 0usize;
        for step in (0..steps).rev() {
            self.trace[step] = (state >> 5) as u8;
            let b = ((self.decisions[step] >> state) & 1) as usize;
            state = ((state << 1) & 0x3f) | b;
        }
        out.extend_from_slice(&self.trace[..steps - 6]);
    }
}

/// FIC decoder: 4 blocks of 2304 soft bits per Mode I frame, each block
/// carrying 3 FIBs (768 information bits).
struct FicDecoder {
    pattern: FicPattern,
    viterbi: Viterbi,
    prbs: Vec<u8>,
    mother: Vec<i8>,
    bits: Vec<u8>,
    bytes: Vec<u8>,
}

impl FicDecoder {
    fn new() -> Self {
        FicDecoder {
            pattern: FicPattern::new(),
            viterbi: Viterbi::new(),
            prbs: prbs(768),
            mother: Vec::new(),
            bits: Vec::new(),
            bytes: Vec::new(),
        }
    }

    /// Decode all FIBs of one frame; returns `(fib_total, fib_errors)` for
    /// the frame and calls `on_fib` with the 30 FIG bytes of each valid FIB.
    fn decode(&mut self, soft: &[i8], mut on_fib: impl FnMut(&[u8])) -> (u32, u32) {
        let (mut total, mut errors) = (0u32, 0u32);
        for block in soft.chunks_exact(BLOCK_BITS) {
            self.pattern.depuncture_into(block, &mut self.mother);
            self.viterbi.decode(&self.mother, &mut self.bits);
            for (b, p) in self.bits.iter_mut().zip(self.prbs.iter()) {
                *b ^= p;
            }
            pack_bits_into(&self.bits, &mut self.bytes);
            for fib in self.bytes.chunks_exact(FIB_BYTES) {
                total += 1;
                if check_crc16(fib) {
                    on_fib(&fib[..30]);
                } else {
                    errors += 1;
                }
            }
        }
        (total, errors)
    }
}

// ---------------------------------------------------------------------------
// MSC audio: puncturing, time de-interleaving, Viterbi and codec feeding
// ---------------------------------------------------------------------------

/// Time-interleaver delay (in CIFs) for bit position `i mod 16`
/// (EN 300 401 table 21 / figure 56).
const INTERLEAVE_DELAY: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

/// Puncturing vector V_PI as a 32-bit word, MSB first (EN 300 401 table 13).
fn puncture_word(pi: u8) -> u32 {
    let mut v = 0x8888_8888u32;
    if pi == 0 {
        return v;
    }
    const ORDER: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
    for k in 0..(pi as usize).min(24) {
        let nib = ORDER[k % 8];
        let pos = 1 + k / 8;
        let index = nib * 4 + pos;
        v |= 1u32 << (31 - index);
    }
    v
}

/// Puncturing blocks and padding for a protection profile
/// (`blocks` = (number of 128-bit blocks, puncturing index)).
fn protection_blocks(profile: ProtectionProfile) -> Option<(Vec<(usize, u8)>, usize)> {
    match profile {
        ProtectionProfile::Uep { bitrate, level } => {
            let p = SHORT_PROFILES
                .iter()
                .find(|p| p.bitrate == bitrate && p.level == level)?;
            let mut blocks = Vec::new();
            for (count, pi) in p.l.iter().zip(p.pi.iter()) {
                if *count > 0 {
                    blocks.push((*count as usize, *pi));
                }
            }
            Some((blocks, p.padding as usize))
        }
        ProtectionProfile::Eep {
            set_a,
            bitrate,
            level,
        } => {
            let blocks = if set_a {
                if bitrate % 8 != 0 {
                    return None;
                }
                let n = (bitrate / 8) as usize;
                if n == 0 {
                    return None;
                }
                match level {
                    1 => vec![(6 * n - 3, 24), (3, 23)],
                    2 => {
                        if n == 1 {
                            vec![(5, 13), (1, 12)]
                        } else {
                            vec![(2 * n - 3, 14), (4 * n + 3, 13)]
                        }
                    }
                    3 => vec![(6 * n - 3, 8), (3, 7)],
                    4 => vec![(4 * n - 3, 3), (2 * n + 3, 2)],
                    _ => return None,
                }
            } else {
                if bitrate % 32 != 0 {
                    return None;
                }
                let n = (bitrate / 32) as usize;
                if n == 0 {
                    return None;
                }
                let (p1, p2) = match level {
                    1 => (10, 9),
                    2 => (6, 5),
                    3 => (4, 3),
                    4 => (2, 1),
                    _ => return None,
                };
                vec![(24 * n - 3, p1), (3, p2)]
            };
            Some((blocks, 0))
        }
        ProtectionProfile::Unknown => None,
    }
}

/// Build the mother-code keep pattern for a sub-channel logical frame.
/// Returns the pattern (length `4 * (I + 6)`), the information length I, and
/// the padding bits after the tail.
fn build_fec_pattern(
    profile: ProtectionProfile,
    size_cus: u16,
) -> Option<(Vec<bool>, usize, usize)> {
    let (blocks, padding) = protection_blocks(profile)?;
    let bitrate = match profile {
        ProtectionProfile::Uep { bitrate, .. } | ProtectionProfile::Eep { bitrate, .. } => bitrate,
        ProtectionProfile::Unknown => return None,
    };
    let info_bits = bitrate as usize * 24;
    if info_bits == 0 || info_bits % 8 != 0 {
        return None;
    }
    let total_blocks: usize = blocks.iter().map(|(n, _)| *n).sum();
    if total_blocks * 128 != info_bits * 4 {
        return None;
    }
    let coded_bits = size_cus as usize * 64;
    let mut keep = Vec::with_capacity(4 * (info_bits + 6));
    for (count, pi) in blocks {
        let word = puncture_word(pi);
        for _ in 0..count * 4 {
            for b in (0..32).rev() {
                keep.push((word >> b) & 1 == 1);
            }
        }
    }
    for i in 0..24 {
        keep.push(i % 4 < 2);
    }
    debug_assert_eq!(keep.len(), 4 * (info_bits + 6));
    let kept = keep.iter().filter(|&&k| k).count();
    if kept + padding != coded_bits {
        return None;
    }
    Some((keep, info_bits, padding))
}

#[inline]
fn depuncture(cw: &[i8], keep: &[bool], soft: &mut [i8]) -> bool {
    let mut it = cw.iter();
    for (slot, &k) in soft.iter_mut().zip(keep.iter()) {
        if k {
            match it.next() {
                Some(&v) => *slot = v,
                None => return false,
            }
        } else {
            *slot = 0;
        }
    }
    true
}

enum StreamCodec {
    Mp2(Mp2Decoder),
    DabPlus(DabPlusDecoder),
}

/// Keyed description of the audio sub-channel being decoded.
#[derive(Clone, Debug, PartialEq)]
struct MscKey {
    service_id: u32,
    subchannel_id: u8,
    start: u16,
    size: u16,
    profile: ProtectionProfile,
    codec: DabAudioCodec,
}

struct SubchannelDecoder {
    key: MscKey,
    keep: Vec<bool>,
    prbs: Vec<u8>,
    coded_bits: usize,
    info_bytes: usize,
    ring: Vec<Vec<i8>>,
    cif_index: u64,
    viterbi: Viterbi,
    mother: Vec<i8>,
    bits: Vec<u8>,
    bytes: Vec<u8>,
    deinterleaved: Vec<i8>,
    stream: Option<StreamCodec>,
    failed: bool,
}

impl SubchannelDecoder {
    fn new(key: MscKey, cus_size: u16) -> Result<Self, String> {
        let (keep, info_bits, _padding) =
            build_fec_pattern(key.profile, cus_size).ok_or_else(|| {
                format!(
                    "unsupported sub-channel protection {:?} ({} CU)",
                    key.profile, cus_size
                )
            })?;
        let coded_bits = cus_size as usize * 64;
        let stream = match key.codec {
            DabAudioCodec::Dab => match Mp2Decoder::new() {
                Ok(decoder) => StreamCodec::Mp2(decoder),
                Err(error) => return Err(error.to_string()),
            },
            DabAudioCodec::DabPlus => StreamCodec::DabPlus(DabPlusDecoder::new()),
        };
        Ok(SubchannelDecoder {
            key,
            keep,
            prbs: prbs(info_bits),
            coded_bits,
            info_bytes: info_bits / 8,
            ring: vec![vec![0i8; coded_bits]; 16],
            cif_index: 0,
            viterbi: Viterbi::new(),
            mother: vec![0i8; 4 * (info_bits + 6)],
            bits: Vec::with_capacity(info_bits),
            bytes: vec![0u8; info_bits / 8],
            deinterleaved: vec![0i8; coded_bits],
            stream: Some(stream),
            failed: false,
        })
    }

    fn feed_cif(
        &mut self,
        codeword: &[i8],
        pcm: &mut Vec<f32>,
    ) -> Result<(), crate::dab_audio::AudioCodecError> {
        if self.failed {
            return Ok(());
        }
        let slot = (self.cif_index % 16) as usize;
        if codeword.len() != self.coded_bits {
            return Ok(());
        }
        self.ring[slot].copy_from_slice(codeword);
        let cif_now = self.cif_index;
        self.cif_index += 1;
        if cif_now < 15 {
            return Ok(());
        }
        let r_out = (cif_now - 15) as usize;
        let deinterleaved = &mut self.deinterleaved;
        for i in 0..self.coded_bits {
            let delay = INTERLEAVE_DELAY[i & 15];
            let src = (r_out + delay) % 16;
            deinterleaved[i] = self.ring[src][i];
        }
        if !depuncture(deinterleaved, &self.keep, &mut self.mother) {
            return Ok(());
        }
        self.viterbi.decode(&self.mother, &mut self.bits);
        if self.bits.len() != self.prbs.len() {
            return Ok(());
        }
        for (b, p) in self.bits.iter_mut().zip(self.prbs.iter()) {
            *b ^= p;
        }
        pack_bits_into(&self.bits, &mut self.bytes);
        if self.bytes.len() > self.info_bytes {
            self.bytes.truncate(self.info_bytes);
        }
        if self.bytes.len() < self.info_bytes {
            return Ok(());
        }
        if let Some(stream) = self.stream.as_mut() {
            match stream {
                StreamCodec::Mp2(decoder) => decoder.decode(&self.bytes, pcm)?,
                StreamCodec::DabPlus(decoder) => decoder.feed(&self.bytes, pcm)?,
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Character sets (ETSI TS 101 756, EBU Latin / ISO 8859-1 / UCS-2 / UTF-8)
// ---------------------------------------------------------------------------

const EBU_00_1F: [char; 32] = [
    '\0', '\u{0118}', '\u{012E}', '\u{0172}', '\u{0102}', '\u{0116}', '\u{010E}', '\u{0218}',
    '\u{021A}', '\u{010A}', '\n', '\n', '\u{0120}', '\u{0139}', '\u{017B}', '\u{0143}', '\u{0105}',
    '\u{0119}', '\u{012F}', '\u{0173}', '\u{0103}', '\u{0117}', '\u{010F}', '\u{0219}', '\u{021B}',
    '\u{010B}', '\u{0147}', '\u{011A}', '\u{0121}', '\u{013A}', '\u{017C}', '\u{00AD}',
];

const EBU_7B_FF: [char; 133] = [
    '\u{00AB}', '\u{016F}', '\u{00BB}', '\u{013D}', '\u{0126}', '\u{00E1}', '\u{00E0}', '\u{00E9}',
    '\u{00E8}', '\u{00ED}', '\u{00EC}', '\u{00F3}', '\u{00F2}', '\u{00FA}', '\u{00F9}', '\u{00D1}',
    '\u{00C7}', '\u{015E}', '\u{00DF}', '\u{00A1}', '\u{0178}', '\u{00E2}', '\u{00E4}', '\u{00EA}',
    '\u{00EB}', '\u{00EE}', '\u{00EF}', '\u{00F4}', '\u{00F6}', '\u{00FB}', '\u{00FC}', '\u{00F1}',
    '\u{00E7}', '\u{015F}', '\u{011F}', '\u{0131}', '\u{00FF}', '\u{0136}', '\u{0145}', '\u{00A9}',
    '\u{0122}', '\u{011E}', '\u{011B}', '\u{0148}', '\u{0151}', '\u{0150}', '\u{20AC}', '\u{00A3}',
    '\u{0024}', '\u{0100}', '\u{0112}', '\u{012A}', '\u{016A}', '\u{0137}', '\u{0146}', '\u{013B}',
    '\u{0123}', '\u{013C}', '\u{0130}', '\u{0144}', '\u{0171}', '\u{0170}', '\u{00BF}', '\u{013E}',
    '\u{00B0}', '\u{0101}', '\u{0113}', '\u{012B}', '\u{016B}', '\u{00C1}', '\u{00C0}', '\u{00C9}',
    '\u{00C8}', '\u{00CD}', '\u{00CC}', '\u{00D3}', '\u{00D2}', '\u{00DA}', '\u{00D9}', '\u{0158}',
    '\u{010C}', '\u{0160}', '\u{017D}', '\u{00D0}', '\u{013F}', '\u{00C2}', '\u{00C4}', '\u{00CA}',
    '\u{00CB}', '\u{00CE}', '\u{00CF}', '\u{00D4}', '\u{00D6}', '\u{00DB}', '\u{00DC}', '\u{0159}',
    '\u{010D}', '\u{0161}', '\u{017E}', '\u{0111}', '\u{0140}', '\u{00C3}', '\u{00C5}', '\u{00C6}',
    '\u{0152}', '\u{0177}', '\u{00DD}', '\u{00D5}', '\u{00D8}', '\u{00DE}', '\u{014A}', '\u{0154}',
    '\u{0106}', '\u{015A}', '\u{0179}', '\u{0164}', '\u{00F0}', '\u{00E3}', '\u{00E5}', '\u{00E6}',
    '\u{0153}', '\u{0175}', '\u{00FD}', '\u{00F5}', '\u{00F8}', '\u{00FE}', '\u{014B}', '\u{0155}',
    '\u{0107}', '\u{015B}', '\u{017A}', '\u{0165}', '\u{0127}',
];

fn ebu_char(b: u8) -> char {
    match b {
        0x00..=0x1F => EBU_00_1F[b as usize],
        0x24 => '\u{0142}',
        0x5C => '\u{016E}',
        0x5E => '\u{0141}',
        0x60 => '\u{0104}',
        0x7B..=0xFF => EBU_7B_FF[(b - 0x7B) as usize],
        _ => b as char,
    }
}

/// ISO/IEC 8859-1..10 and -13..-16 (DAB charset codes 1..14) mapping for
/// bytes 0xA0..=0xFF.  Undefined positions map to U+FFFD.
const ISO_8859_HIGH: [[u16; 96]; 14] = [
    [
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
    ],
    [
        0x00A0, 0x0104, 0x02D8, 0x0141, 0x00A4, 0x013D, 0x015A, 0x00A7, 0x00A8, 0x0160, 0x015E,
        0x0164, 0x0179, 0x00AD, 0x017D, 0x017B, 0x00B0, 0x0105, 0x02DB, 0x0142, 0x00B4, 0x013E,
        0x015B, 0x02C7, 0x00B8, 0x0161, 0x015F, 0x0165, 0x017A, 0x02DD, 0x017E, 0x017C, 0x0154,
        0x00C1, 0x00C2, 0x0102, 0x00C4, 0x0139, 0x0106, 0x00C7, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x011A, 0x00CD, 0x00CE, 0x010E, 0x0110, 0x0143, 0x0147, 0x00D3, 0x00D4, 0x0150, 0x00D6,
        0x00D7, 0x0158, 0x016E, 0x00DA, 0x0170, 0x00DC, 0x00DD, 0x0162, 0x00DF, 0x0155, 0x00E1,
        0x00E2, 0x0103, 0x00E4, 0x013A, 0x0107, 0x00E7, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x011B,
        0x00ED, 0x00EE, 0x010F, 0x0111, 0x0144, 0x0148, 0x00F3, 0x00F4, 0x0151, 0x00F6, 0x00F7,
        0x0159, 0x016F, 0x00FA, 0x0171, 0x00FC, 0x00FD, 0x0163, 0x02D9,
    ],
    [
        0x00A0, 0x0126, 0x02D8, 0x00A3, 0x00A4, 0xFFFD, 0x0124, 0x00A7, 0x00A8, 0x0130, 0x015E,
        0x011E, 0x0134, 0x00AD, 0xFFFD, 0x017B, 0x00B0, 0x0127, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x0125, 0x00B7, 0x00B8, 0x0131, 0x015F, 0x011F, 0x0135, 0x00BD, 0xFFFD, 0x017C, 0x00C0,
        0x00C1, 0x00C2, 0xFFFD, 0x00C4, 0x010A, 0x0108, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0xFFFD, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x0120, 0x00D6,
        0x00D7, 0x011C, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x016C, 0x015C, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0xFFFD, 0x00E4, 0x010B, 0x0109, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0xFFFD, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x0121, 0x00F6, 0x00F7,
        0x011D, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x016D, 0x015D, 0x02D9,
    ],
    [
        0x00A0, 0x0104, 0x0138, 0x0156, 0x00A4, 0x0128, 0x013B, 0x00A7, 0x00A8, 0x0160, 0x0112,
        0x0122, 0x0166, 0x00AD, 0x017D, 0x00AF, 0x00B0, 0x0105, 0x02DB, 0x0157, 0x00B4, 0x0129,
        0x013C, 0x02C7, 0x00B8, 0x0161, 0x0113, 0x0123, 0x0167, 0x014A, 0x017E, 0x014B, 0x0100,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x012E, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x0116, 0x00CD, 0x00CE, 0x012A, 0x0110, 0x0145, 0x014C, 0x0136, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x0172, 0x00DA, 0x00DB, 0x00DC, 0x0168, 0x016A, 0x00DF, 0x0101, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x012F, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x0117,
        0x00ED, 0x00EE, 0x012B, 0x0111, 0x0146, 0x014D, 0x0137, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x0173, 0x00FA, 0x00FB, 0x00FC, 0x0169, 0x016B, 0x02D9,
    ],
    [
        0x00A0, 0x0401, 0x0402, 0x0403, 0x0404, 0x0405, 0x0406, 0x0407, 0x0408, 0x0409, 0x040A,
        0x040B, 0x040C, 0x00AD, 0x040E, 0x040F, 0x0410, 0x0411, 0x0412, 0x0413, 0x0414, 0x0415,
        0x0416, 0x0417, 0x0418, 0x0419, 0x041A, 0x041B, 0x041C, 0x041D, 0x041E, 0x041F, 0x0420,
        0x0421, 0x0422, 0x0423, 0x0424, 0x0425, 0x0426, 0x0427, 0x0428, 0x0429, 0x042A, 0x042B,
        0x042C, 0x042D, 0x042E, 0x042F, 0x0430, 0x0431, 0x0432, 0x0433, 0x0434, 0x0435, 0x0436,
        0x0437, 0x0438, 0x0439, 0x043A, 0x043B, 0x043C, 0x043D, 0x043E, 0x043F, 0x0440, 0x0441,
        0x0442, 0x0443, 0x0444, 0x0445, 0x0446, 0x0447, 0x0448, 0x0449, 0x044A, 0x044B, 0x044C,
        0x044D, 0x044E, 0x044F, 0x2116, 0x0451, 0x0452, 0x0453, 0x0454, 0x0455, 0x0456, 0x0457,
        0x0458, 0x0459, 0x045A, 0x045B, 0x045C, 0x00A7, 0x045E, 0x045F,
    ],
    [
        0x00A0, 0xFFFD, 0xFFFD, 0xFFFD, 0x00A4, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD,
        0xFFFD, 0x060C, 0x00AD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD,
        0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0x061B, 0xFFFD, 0xFFFD, 0xFFFD, 0x061F, 0xFFFD,
        0x0621, 0x0622, 0x0623, 0x0624, 0x0625, 0x0626, 0x0627, 0x0628, 0x0629, 0x062A, 0x062B,
        0x062C, 0x062D, 0x062E, 0x062F, 0x0630, 0x0631, 0x0632, 0x0633, 0x0634, 0x0635, 0x0636,
        0x0637, 0x0638, 0x0639, 0x063A, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0x0640, 0x0641,
        0x0642, 0x0643, 0x0644, 0x0645, 0x0646, 0x0647, 0x0648, 0x0649, 0x064A, 0x064B, 0x064C,
        0x064D, 0x064E, 0x064F, 0x0650, 0x0651, 0x0652, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD,
        0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD,
    ],
    [
        0x00A0, 0x2018, 0x2019, 0x00A3, 0x20AC, 0x20AF, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x037A,
        0x00AB, 0x00AC, 0x00AD, 0xFFFD, 0x2015, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x0384, 0x0385,
        0x0386, 0x00B7, 0x0388, 0x0389, 0x038A, 0x00BB, 0x038C, 0x00BD, 0x038E, 0x038F, 0x0390,
        0x0391, 0x0392, 0x0393, 0x0394, 0x0395, 0x0396, 0x0397, 0x0398, 0x0399, 0x039A, 0x039B,
        0x039C, 0x039D, 0x039E, 0x039F, 0x03A0, 0x03A1, 0xFFFD, 0x03A3, 0x03A4, 0x03A5, 0x03A6,
        0x03A7, 0x03A8, 0x03A9, 0x03AA, 0x03AB, 0x03AC, 0x03AD, 0x03AE, 0x03AF, 0x03B0, 0x03B1,
        0x03B2, 0x03B3, 0x03B4, 0x03B5, 0x03B6, 0x03B7, 0x03B8, 0x03B9, 0x03BA, 0x03BB, 0x03BC,
        0x03BD, 0x03BE, 0x03BF, 0x03C0, 0x03C1, 0x03C2, 0x03C3, 0x03C4, 0x03C5, 0x03C6, 0x03C7,
        0x03C8, 0x03C9, 0x03CA, 0x03CB, 0x03CC, 0x03CD, 0x03CE, 0xFFFD,
    ],
    [
        0x00A0, 0xFFFD, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00D7,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00F7, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0xFFFD, 0xFFFD,
        0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD,
        0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD,
        0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD, 0x2017, 0x05D0, 0x05D1,
        0x05D2, 0x05D3, 0x05D4, 0x05D5, 0x05D6, 0x05D7, 0x05D8, 0x05D9, 0x05DA, 0x05DB, 0x05DC,
        0x05DD, 0x05DE, 0x05DF, 0x05E0, 0x05E1, 0x05E2, 0x05E3, 0x05E4, 0x05E5, 0x05E6, 0x05E7,
        0x05E8, 0x05E9, 0x05EA, 0xFFFD, 0xFFFD, 0x200E, 0x200F, 0xFFFD,
    ],
    [
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x011E, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x0130, 0x015E, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x011F, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x0131, 0x015F, 0x00FF,
    ],
    [
        0x00A0, 0x0104, 0x0112, 0x0122, 0x012A, 0x0128, 0x0136, 0x00A7, 0x013B, 0x0110, 0x0160,
        0x0166, 0x017D, 0x00AD, 0x016A, 0x014A, 0x00B0, 0x0105, 0x0113, 0x0123, 0x012B, 0x0129,
        0x0137, 0x00B7, 0x013C, 0x0111, 0x0161, 0x0167, 0x017E, 0x2015, 0x016B, 0x014B, 0x0100,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x012E, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x0116, 0x00CD, 0x00CE, 0x00CF, 0x00D0, 0x0145, 0x014C, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x0168, 0x00D8, 0x0172, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF, 0x0101, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x012F, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x0117,
        0x00ED, 0x00EE, 0x00EF, 0x00F0, 0x0146, 0x014D, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x0169,
        0x00F8, 0x0173, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x0138,
    ],
    [
        0x00A0, 0x201D, 0x00A2, 0x00A3, 0x00A4, 0x201E, 0x00A6, 0x00A7, 0x00D8, 0x00A9, 0x0156,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00C6, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x201C, 0x00B5,
        0x00B6, 0x00B7, 0x00F8, 0x00B9, 0x0157, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00E6, 0x0104,
        0x012E, 0x0100, 0x0106, 0x00C4, 0x00C5, 0x0118, 0x0112, 0x010C, 0x00C9, 0x0179, 0x0116,
        0x0122, 0x0136, 0x012A, 0x013B, 0x0160, 0x0143, 0x0145, 0x00D3, 0x014C, 0x00D5, 0x00D6,
        0x00D7, 0x0172, 0x0141, 0x015A, 0x016A, 0x00DC, 0x017B, 0x017D, 0x00DF, 0x0105, 0x012F,
        0x0101, 0x0107, 0x00E4, 0x00E5, 0x0119, 0x0113, 0x010D, 0x00E9, 0x017A, 0x0117, 0x0123,
        0x0137, 0x012B, 0x013C, 0x0161, 0x0144, 0x0146, 0x00F3, 0x014D, 0x00F5, 0x00F6, 0x00F7,
        0x0173, 0x0142, 0x015B, 0x016B, 0x00FC, 0x017C, 0x017E, 0x2019,
    ],
    [
        0x00A0, 0x1E02, 0x1E03, 0x00A3, 0x010A, 0x010B, 0x1E0A, 0x00A7, 0x1E80, 0x00A9, 0x1E82,
        0x1E0B, 0x1EF2, 0x00AD, 0x00AE, 0x0178, 0x1E1E, 0x1E1F, 0x0120, 0x0121, 0x1E40, 0x1E41,
        0x00B6, 0x1E56, 0x1E81, 0x1E57, 0x1E83, 0x1E60, 0x1EF3, 0x1E84, 0x1E85, 0x1E61, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x0174, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x1E6A, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x0176, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x0175, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x1E6B,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x0177, 0x00FF,
    ],
    [
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x20AC, 0x00A5, 0x0160, 0x00A7, 0x0161, 0x00A9, 0x00AA,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x017D, 0x00B5,
        0x00B6, 0x00B7, 0x017E, 0x00B9, 0x00BA, 0x00BB, 0x0152, 0x0153, 0x0178, 0x00BF, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
    ],
    [
        0x00A0, 0x0104, 0x0105, 0x0141, 0x20AC, 0x201E, 0x0160, 0x00A7, 0x0161, 0x00A9, 0x0218,
        0x00AB, 0x0179, 0x00AD, 0x017A, 0x017B, 0x00B0, 0x00B1, 0x010C, 0x0142, 0x017D, 0x201D,
        0x00B6, 0x00B7, 0x017E, 0x010D, 0x0219, 0x00BB, 0x0152, 0x0153, 0x0178, 0x017C, 0x00C0,
        0x00C1, 0x00C2, 0x0102, 0x00C4, 0x0106, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x0110, 0x0143, 0x00D2, 0x00D3, 0x00D4, 0x0150, 0x00D6,
        0x015A, 0x0170, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x0118, 0x021A, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x0103, 0x00E4, 0x0107, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x0111, 0x0144, 0x00F2, 0x00F3, 0x00F4, 0x0151, 0x00F6, 0x015B,
        0x0171, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x0119, 0x021B, 0x00FF,
    ],
];

fn charset_decode(data: &[u8], charset: u8) -> String {
    match charset {
        0 => data
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| ebu_char(b))
            .filter(|&c| c != '\0')
            .collect(),
        1..=14 => {
            // DAB codes 1..10 select ISO-8859-1..10 and codes 11..14
            // select ISO-8859-13..16 (ISO-8859-12 does not exist).
            let table = &ISO_8859_HIGH[(charset - 1) as usize];
            data.iter()
                .take_while(|&&b| b != 0)
                .map(|&b| {
                    if b >= 0xA0 {
                        char::from_u32(u32::from(table[(b - 0xA0) as usize])).unwrap_or('\u{FFFD}')
                    } else {
                        b as char
                    }
                })
                .filter(|&c| c != '\0')
                .collect()
        }
        15 => String::from_utf8_lossy(data)
            .trim_end_matches('\0')
            .to_string(),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// FIG parsing into the ensemble/service database
// ---------------------------------------------------------------------------

fn u16be(d: &[u8], i: usize) -> u16 {
    ((d[i] as u16) << 8) | d[i + 1] as u16
}

fn u32be(d: &[u8], i: usize) -> u32 {
    ((d[i] as u32) << 24) | ((d[i + 1] as u32) << 16) | ((d[i + 2] as u32) << 8) | d[i + 3] as u32
}

/// Bitrate in kbit/s of an EEP sub-channel of `size` capacity units.
fn eep_bitrate(option: u8, level: u8, size: u16) -> Option<u16> {
    let size = size as u32;
    if size == 0 {
        return None;
    }
    let (unit, cu) = match (option, level) {
        (0, 0) => (8, 12),
        (0, 1) => (8, 8),
        (0, 2) => (8, 6),
        (0, 3) => (8, 4),
        (1, 0) => (32, 27),
        (1, 1) => (32, 21),
        (1, 2) => (32, 18),
        (1, 3) => (32, 15),
        _ => return None,
    };
    if size % cu != 0 {
        return None;
    }
    Some((size / cu * unit) as u16)
}

/// Protection profile of a sub-channel (EN 300 401 clauses 11.3.1/11.3.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ProtectionProfile {
    Uep {
        bitrate: u16,
        level: u8,
    },
    Eep {
        set_a: bool,
        bitrate: u16,
        level: u8,
    },
    #[default]
    Unknown,
}

/// Table 8 short-form sub-channel profiles combined with the matching
/// UEP protection profile from table 15 (indexed by the 6-bit table index).
#[derive(Clone, Copy)]
struct ShortProfile {
    size: u16,
    bitrate: u16,
    level: u8,
    l: [u8; 4],
    pi: [u8; 4],
    padding: u8,
}
const SHORT_PROFILES: [ShortProfile; 64] = [
    ShortProfile {
        size: 16,
        bitrate: 32,
        level: 5,
        l: [3, 4, 17, 0],
        pi: [5, 3, 2, 0],
        padding: 0,
    },
    ShortProfile {
        size: 21,
        bitrate: 32,
        level: 4,
        l: [3, 3, 18, 0],
        pi: [11, 6, 5, 0],
        padding: 0,
    },
    ShortProfile {
        size: 24,
        bitrate: 32,
        level: 3,
        l: [3, 4, 14, 3],
        pi: [15, 9, 6, 8],
        padding: 0,
    },
    ShortProfile {
        size: 29,
        bitrate: 32,
        level: 2,
        l: [3, 4, 14, 3],
        pi: [22, 13, 8, 13],
        padding: 0,
    },
    ShortProfile {
        size: 35,
        bitrate: 32,
        level: 1,
        l: [3, 5, 13, 3],
        pi: [24, 17, 12, 17],
        padding: 4,
    },
    ShortProfile {
        size: 24,
        bitrate: 48,
        level: 5,
        l: [4, 3, 26, 3],
        pi: [5, 4, 2, 3],
        padding: 0,
    },
    ShortProfile {
        size: 29,
        bitrate: 48,
        level: 4,
        l: [3, 4, 26, 3],
        pi: [9, 6, 4, 6],
        padding: 0,
    },
    ShortProfile {
        size: 35,
        bitrate: 48,
        level: 3,
        l: [3, 4, 26, 3],
        pi: [15, 10, 6, 9],
        padding: 4,
    },
    ShortProfile {
        size: 42,
        bitrate: 48,
        level: 2,
        l: [3, 4, 26, 3],
        pi: [24, 14, 8, 15],
        padding: 0,
    },
    ShortProfile {
        size: 52,
        bitrate: 48,
        level: 1,
        l: [3, 5, 25, 3],
        pi: [24, 18, 13, 18],
        padding: 0,
    },
    ShortProfile {
        size: 29,
        bitrate: 56,
        level: 5,
        l: [6, 10, 23, 3],
        pi: [5, 4, 2, 3],
        padding: 0,
    },
    ShortProfile {
        size: 35,
        bitrate: 56,
        level: 4,
        l: [6, 10, 23, 3],
        pi: [9, 6, 4, 5],
        padding: 0,
    },
    ShortProfile {
        size: 42,
        bitrate: 56,
        level: 3,
        l: [6, 12, 21, 3],
        pi: [16, 7, 6, 9],
        padding: 0,
    },
    ShortProfile {
        size: 52,
        bitrate: 56,
        level: 2,
        l: [6, 10, 23, 3],
        pi: [23, 13, 8, 13],
        padding: 8,
    },
    ShortProfile {
        size: 32,
        bitrate: 64,
        level: 5,
        l: [6, 9, 31, 2],
        pi: [5, 3, 2, 3],
        padding: 0,
    },
    ShortProfile {
        size: 42,
        bitrate: 64,
        level: 4,
        l: [6, 9, 33, 0],
        pi: [11, 6, 5, 0],
        padding: 0,
    },
    ShortProfile {
        size: 48,
        bitrate: 64,
        level: 3,
        l: [6, 12, 27, 3],
        pi: [16, 8, 6, 9],
        padding: 0,
    },
    ShortProfile {
        size: 58,
        bitrate: 64,
        level: 2,
        l: [6, 10, 29, 3],
        pi: [23, 13, 8, 13],
        padding: 8,
    },
    ShortProfile {
        size: 70,
        bitrate: 64,
        level: 1,
        l: [6, 11, 28, 3],
        pi: [24, 18, 12, 18],
        padding: 4,
    },
    ShortProfile {
        size: 40,
        bitrate: 80,
        level: 5,
        l: [6, 10, 41, 3],
        pi: [6, 3, 2, 3],
        padding: 0,
    },
    ShortProfile {
        size: 52,
        bitrate: 80,
        level: 4,
        l: [6, 10, 41, 3],
        pi: [11, 6, 5, 6],
        padding: 0,
    },
    ShortProfile {
        size: 58,
        bitrate: 80,
        level: 3,
        l: [6, 11, 40, 3],
        pi: [16, 8, 6, 7],
        padding: 0,
    },
    ShortProfile {
        size: 70,
        bitrate: 80,
        level: 2,
        l: [6, 10, 41, 3],
        pi: [23, 13, 8, 13],
        padding: 8,
    },
    ShortProfile {
        size: 84,
        bitrate: 80,
        level: 1,
        l: [6, 10, 41, 3],
        pi: [24, 17, 12, 18],
        padding: 4,
    },
    ShortProfile {
        size: 48,
        bitrate: 96,
        level: 5,
        l: [7, 9, 53, 3],
        pi: [5, 4, 2, 4],
        padding: 0,
    },
    ShortProfile {
        size: 58,
        bitrate: 96,
        level: 4,
        l: [7, 10, 52, 3],
        pi: [9, 6, 4, 6],
        padding: 0,
    },
    ShortProfile {
        size: 70,
        bitrate: 96,
        level: 3,
        l: [6, 12, 51, 3],
        pi: [16, 9, 6, 10],
        padding: 4,
    },
    ShortProfile {
        size: 84,
        bitrate: 96,
        level: 2,
        l: [6, 10, 53, 3],
        pi: [22, 12, 9, 12],
        padding: 0,
    },
    ShortProfile {
        size: 104,
        bitrate: 96,
        level: 1,
        l: [6, 13, 50, 3],
        pi: [24, 18, 13, 19],
        padding: 0,
    },
    ShortProfile {
        size: 58,
        bitrate: 112,
        level: 5,
        l: [14, 17, 50, 3],
        pi: [5, 4, 2, 5],
        padding: 0,
    },
    ShortProfile {
        size: 70,
        bitrate: 112,
        level: 4,
        l: [11, 21, 49, 3],
        pi: [9, 6, 4, 8],
        padding: 0,
    },
    ShortProfile {
        size: 84,
        bitrate: 112,
        level: 3,
        l: [11, 23, 47, 3],
        pi: [16, 8, 6, 9],
        padding: 0,
    },
    ShortProfile {
        size: 104,
        bitrate: 112,
        level: 2,
        l: [11, 21, 49, 3],
        pi: [23, 12, 9, 14],
        padding: 4,
    },
    ShortProfile {
        size: 64,
        bitrate: 128,
        level: 5,
        l: [12, 19, 62, 3],
        pi: [5, 3, 2, 4],
        padding: 0,
    },
    ShortProfile {
        size: 84,
        bitrate: 128,
        level: 4,
        l: [11, 21, 61, 3],
        pi: [11, 6, 5, 7],
        padding: 0,
    },
    ShortProfile {
        size: 96,
        bitrate: 128,
        level: 3,
        l: [11, 22, 60, 3],
        pi: [16, 9, 6, 10],
        padding: 4,
    },
    ShortProfile {
        size: 116,
        bitrate: 128,
        level: 2,
        l: [11, 21, 61, 3],
        pi: [22, 12, 9, 14],
        padding: 0,
    },
    ShortProfile {
        size: 140,
        bitrate: 128,
        level: 1,
        l: [11, 20, 62, 3],
        pi: [24, 17, 13, 19],
        padding: 8,
    },
    ShortProfile {
        size: 80,
        bitrate: 160,
        level: 5,
        l: [11, 19, 87, 3],
        pi: [5, 4, 2, 4],
        padding: 0,
    },
    ShortProfile {
        size: 104,
        bitrate: 160,
        level: 4,
        l: [11, 23, 83, 3],
        pi: [11, 6, 5, 9],
        padding: 0,
    },
    ShortProfile {
        size: 116,
        bitrate: 160,
        level: 3,
        l: [11, 24, 82, 3],
        pi: [16, 8, 6, 11],
        padding: 0,
    },
    ShortProfile {
        size: 140,
        bitrate: 160,
        level: 2,
        l: [11, 21, 85, 3],
        pi: [22, 11, 9, 13],
        padding: 0,
    },
    ShortProfile {
        size: 168,
        bitrate: 160,
        level: 1,
        l: [11, 22, 84, 3],
        pi: [24, 18, 12, 19],
        padding: 0,
    },
    ShortProfile {
        size: 96,
        bitrate: 192,
        level: 5,
        l: [11, 20, 110, 3],
        pi: [6, 4, 2, 5],
        padding: 0,
    },
    ShortProfile {
        size: 116,
        bitrate: 192,
        level: 4,
        l: [11, 22, 108, 3],
        pi: [10, 6, 4, 9],
        padding: 0,
    },
    ShortProfile {
        size: 140,
        bitrate: 192,
        level: 3,
        l: [11, 24, 106, 3],
        pi: [16, 10, 6, 11],
        padding: 0,
    },
    ShortProfile {
        size: 168,
        bitrate: 192,
        level: 2,
        l: [11, 20, 110, 3],
        pi: [22, 13, 9, 13],
        padding: 8,
    },
    ShortProfile {
        size: 208,
        bitrate: 192,
        level: 1,
        l: [11, 21, 109, 3],
        pi: [24, 20, 13, 24],
        padding: 0,
    },
    ShortProfile {
        size: 116,
        bitrate: 224,
        level: 5,
        l: [12, 22, 131, 3],
        pi: [8, 6, 2, 6],
        padding: 4,
    },
    ShortProfile {
        size: 140,
        bitrate: 224,
        level: 4,
        l: [12, 26, 127, 3],
        pi: [12, 8, 4, 11],
        padding: 0,
    },
    ShortProfile {
        size: 168,
        bitrate: 224,
        level: 3,
        l: [11, 20, 134, 3],
        pi: [16, 10, 7, 9],
        padding: 0,
    },
    ShortProfile {
        size: 208,
        bitrate: 224,
        level: 2,
        l: [11, 22, 132, 3],
        pi: [24, 16, 10, 15],
        padding: 0,
    },
    ShortProfile {
        size: 232,
        bitrate: 224,
        level: 1,
        l: [11, 24, 130, 3],
        pi: [24, 20, 12, 20],
        padding: 4,
    },
    ShortProfile {
        size: 128,
        bitrate: 256,
        level: 5,
        l: [11, 24, 154, 3],
        pi: [6, 5, 2, 5],
        padding: 0,
    },
    ShortProfile {
        size: 168,
        bitrate: 256,
        level: 4,
        l: [11, 24, 154, 3],
        pi: [12, 9, 5, 10],
        padding: 4,
    },
    ShortProfile {
        size: 192,
        bitrate: 256,
        level: 3,
        l: [11, 27, 151, 3],
        pi: [16, 10, 7, 10],
        padding: 0,
    },
    ShortProfile {
        size: 232,
        bitrate: 256,
        level: 2,
        l: [11, 22, 156, 3],
        pi: [24, 14, 10, 13],
        padding: 8,
    },
    ShortProfile {
        size: 280,
        bitrate: 256,
        level: 1,
        l: [11, 26, 152, 3],
        pi: [24, 19, 14, 18],
        padding: 4,
    },
    ShortProfile {
        size: 160,
        bitrate: 320,
        level: 5,
        l: [11, 26, 200, 3],
        pi: [8, 5, 2, 6],
        padding: 4,
    },
    ShortProfile {
        size: 208,
        bitrate: 320,
        level: 4,
        l: [11, 25, 201, 3],
        pi: [13, 9, 5, 10],
        padding: 8,
    },
    ShortProfile {
        size: 280,
        bitrate: 320,
        level: 2,
        l: [11, 26, 200, 3],
        pi: [24, 17, 9, 17],
        padding: 0,
    },
    ShortProfile {
        size: 192,
        bitrate: 384,
        level: 5,
        l: [11, 27, 247, 3],
        pi: [8, 6, 2, 7],
        padding: 0,
    },
    ShortProfile {
        size: 280,
        bitrate: 384,
        level: 3,
        l: [11, 24, 250, 3],
        pi: [16, 9, 7, 10],
        padding: 4,
    },
    ShortProfile {
        size: 416,
        bitrate: 384,
        level: 1,
        l: [12, 28, 245, 3],
        pi: [24, 20, 14, 23],
        padding: 8,
    },
];

#[derive(Clone, Debug, Default, PartialEq)]
struct Subchannel {
    id: u8,
    start: u16,
    size: u16,
    bitrate: u16,
    protection: String,
    profile: ProtectionProfile,
}

#[derive(Clone, Debug, Default)]
struct ServiceState {
    sid: u32,
    is_data: bool,
    label: String,
    short: String,
    component_id: u32,
    pty: Option<u8>,
    /// Audio Service Component Type of the primary stream-audio component.
    ascty: Option<u8>,
    /// Sub-channel id of the primary stream component.
    subchannel: Option<u8>,
    /// True when the primary component is MSC stream-mode audio.
    stream_audio: bool,
}

impl ServiceState {
    fn codec(&self) -> Option<DabAudioCodec> {
        if !self.stream_audio {
            return None;
        }
        match self.ascty {
            Some(0) => Some(DabAudioCodec::Dab),
            Some(63) => Some(DabAudioCodec::DabPlus),
            _ => None,
        }
    }
}

/// Decode a 16-byte label and its 16-bit short-label selector flags.
fn decode_label(bytes: &[u8], flags: u16, charset: u8) -> (String, String) {
    let raw = charset_decode(bytes, charset);
    let mut short = String::new();
    for (i, c) in raw.chars().enumerate().take(16) {
        if flags & (0x8000 >> i) != 0 {
            short.push(c);
        }
    }
    let text = raw.trim_end().to_string();
    let short = short.trim_end().to_string();
    (text, short)
}

#[derive(Default)]
struct FigState {
    ensemble_id: Option<u16>,
    pending_eid: Option<u16>,
    ensemble_label: String,
    services: BTreeMap<u32, ServiceState>,
    subchannels: HashMap<u8, Subchannel>,
}

type InfoKey = (
    Option<u16>,
    String,
    Vec<(u32, String, String, u32, Option<DabAudioCodec>, Option<u8>)>,
);

impl FigState {
    fn info_key(&self) -> InfoKey {
        let services = self
            .services
            .values()
            .map(|s| {
                (
                    s.sid,
                    s.label.clone(),
                    s.short.clone(),
                    s.component_id,
                    s.codec(),
                    s.subchannel,
                )
            })
            .collect();
        (self.ensemble_id, self.ensemble_label.clone(), services)
    }

    fn has_info(&self) -> bool {
        self.ensemble_id.is_some() || !self.ensemble_label.is_empty() || !self.services.is_empty()
    }

    fn parse_fib(&mut self, fib: &[u8]) {
        let mut i = 0;
        while i < fib.len() {
            let hdr = fib[i];
            if hdr == 0xFF {
                break;
            }
            let ftype = hdr >> 5;
            let len = (hdr & 0x1F) as usize;
            if len == 0 || i + 1 + len > fib.len() {
                break;
            }
            let data = &fib[i + 1..i + 1 + len];
            match ftype {
                0 => self.parse_fig0(data),
                1 => self.parse_fig1(data),
                _ => {}
            }
            i += 1 + len;
        }
    }

    fn parse_fig0(&mut self, d: &[u8]) {
        if d.is_empty() {
            return;
        }
        let cn = d[0] & 0x80 != 0;
        let oe = d[0] & 0x40 != 0;
        let pd = d[0] & 0x20 != 0;
        let ext = d[0] & 0x1F;
        let body = &d[1..];
        match ext {
            0 => self.fig0_0(body),
            1 if !cn => self.fig0_1(body),
            2 if !cn && !oe => self.fig0_2(body, pd),
            17 => self.fig0_17(body),
            _ => {}
        }
    }

    fn fig0_0(&mut self, body: &[u8]) {
        if body.len() < 4 {
            return;
        }
        let eid = u16be(body, 0);
        match self.ensemble_id {
            None => {
                self.ensemble_id = Some(eid);
                self.pending_eid = None;
            }
            Some(e) if e == eid => {
                self.pending_eid = None;
            }
            Some(_) => {
                // Another ensemble identity: accept when it repeats, then start
                // a fresh database for it.
                if self.pending_eid == Some(eid) {
                    self.ensemble_id = Some(eid);
                    self.pending_eid = None;
                    self.ensemble_label.clear();
                    self.services.clear();
                    self.subchannels.clear();
                } else {
                    self.pending_eid = Some(eid);
                }
            }
        }
    }

    fn fig0_1(&mut self, body: &[u8]) {
        let mut i = 0;
        while i + 3 <= body.len() {
            let id = body[i] >> 2;
            let start = (((body[i] & 0x03) as u16) << 8) | body[i + 1] as u16;
            let long = body[i + 2] & 0x80 != 0;
            let (size, bitrate, protection, profile) = if !long {
                let index = (body[i + 2] & 0x3F) as usize;
                i += 3;
                let p = SHORT_PROFILES[index];
                (
                    p.size,
                    p.bitrate,
                    format!("UEP {}", index + 1),
                    ProtectionProfile::Uep {
                        bitrate: p.bitrate,
                        level: p.level,
                    },
                )
            } else {
                if i + 4 > body.len() {
                    break;
                }
                let option = (body[i + 2] >> 4) & 0x07;
                let level_bits = (body[i + 2] >> 2) & 0x03;
                let size = (((body[i + 2] & 0x03) as u16) << 8) | body[i + 3] as u16;
                i += 4;
                let Some(bitrate) = eep_bitrate(option, level_bits, size) else {
                    continue;
                };
                let profile = match option {
                    0 | 1 => ProtectionProfile::Eep {
                        set_a: option == 0,
                        bitrate,
                        level: level_bits + 1,
                    },
                    _ => ProtectionProfile::Unknown,
                };
                let protection = format!(
                    "EEP {}-{}",
                    level_bits + 1,
                    if option == 0 { 'A' } else { 'B' }
                );
                (size, bitrate, protection, profile)
            };
            if size == 0 || start as u32 + size as u32 > 864 {
                continue;
            }
            self.subchannels.insert(
                id,
                Subchannel {
                    id,
                    start,
                    size,
                    bitrate,
                    protection,
                    profile,
                },
            );
        }
    }

    fn fig0_2(&mut self, body: &[u8], pd: bool) {
        let sid_len = if pd { 4 } else { 2 };
        let mut i = 0;
        while i + sid_len < body.len() {
            let sid = if pd {
                u32be(body, i)
            } else {
                u16be(body, i) as u32
            };
            i += sid_len;
            let ncomp = (body[i] & 0x0F) as usize;
            i += 1;
            if i + 2 * ncomp > body.len() {
                break;
            }
            let mut primary_comp = None;
            let mut primary_subch = None;
            let mut primary_ascty = None;
            let mut primary_audio = false;
            let mut first_comp = None;
            let mut first_subch = None;
            let mut first_ascty = None;
            let mut first_audio = false;
            for _ in 0..ncomp {
                let tmid = body[i] >> 6;
                let comp_id = if tmid == 3 {
                    (((body[i] & 0x3F) as u32) << 6) | (body[i + 1] >> 2) as u32
                } else {
                    (body[i + 1] >> 2) as u32
                };
                let primary = body[i + 1] & 0x02 != 0;
                let ca = body[i + 1] & 0x01 != 0;
                let subch = if tmid == 0 || tmid == 1 {
                    Some(body[i + 1] >> 2)
                } else {
                    None
                };
                let ascty = if tmid == 0 {
                    Some(body[i] & 0x3F)
                } else {
                    None
                };
                let audio = tmid == 0 && !ca;
                if first_comp.is_none() {
                    first_comp = Some(comp_id);
                    first_subch = subch;
                    first_ascty = ascty;
                    first_audio = audio;
                }
                if primary && primary_comp.is_none() {
                    primary_comp = Some(comp_id);
                    primary_subch = subch;
                    primary_ascty = ascty;
                    primary_audio = audio;
                }
                i += 2;
            }
            let component_id = primary_comp.or(first_comp).unwrap_or(0);
            let subchannel = primary_subch.or(first_subch);
            let ascty = primary_ascty.or(first_ascty);
            let stream_audio = primary_comp.map(|_| primary_audio).unwrap_or(first_audio);
            let svc = self.services.entry(sid).or_insert_with(|| ServiceState {
                sid,
                is_data: pd,
                ..Default::default()
            });
            svc.is_data = pd;
            svc.component_id = component_id;
            svc.subchannel = subchannel;
            svc.ascty = ascty;
            svc.stream_audio = stream_audio;
        }
    }

    fn fig0_17(&mut self, d: &[u8]) {
        let mut i = 0;
        while i + 4 <= d.len() {
            // EN 300 401 clause 8.1.5: each fixed 4-byte entry is a 16-bit
            // SId followed by a 16-bit word: S/D (bit 15), Rfa1 (bit 14),
            // Rfu1 (bits 13..12), Rfa2 (bits 11..6), Rfu2 (bit 5) and the
            // 5-bit international programme type code (bits 4..0).  There are
            // no optional language or region/country bytes.
            let sid = u16be(d, i) as u32;
            let pty = d[i + 3] & 0x1F;
            i += 4;
            if let Some(svc) = self.services.get_mut(&sid) {
                svc.pty = Some(pty);
            }
        }
    }

    fn parse_fig1(&mut self, d: &[u8]) {
        if d.is_empty() {
            return;
        }
        let charset = d[0] >> 4;
        let ext = d[0] & 0x07;
        // Bit 3 is Rfu in FIG type 1 (EN 300 401 figure 8); ignore reserved bits.
        let body = &d[1..];
        match ext {
            0 => {
                // Ensemble label: body[0..2] is the ensemble id, label at 2, flags at 18.
                if body.len() >= 20 {
                    let (text, _short) = decode_label(&body[2..18], u16be(body, 18), charset);
                    self.ensemble_label = text;
                }
            }
            1 => {
                // Programme service label (16-bit SId).
                if body.len() >= 20 {
                    let sid = u16be(body, 0) as u32;
                    let (text, short) = decode_label(&body[2..18], u16be(body, 18), charset);
                    let svc = self.services.entry(sid).or_insert_with(|| ServiceState {
                        sid,
                        ..Default::default()
                    });
                    svc.label = text;
                    svc.short = short;
                }
            }
            4 => {
                // Service component label (EN 300 401 clause 8.1.14.3,
                // figure 51): P/D (1 bit), Rfa (3 bits), SCIdS (4 bits), then
                // the 16-bit (programme) or 32-bit (data) SId, immediately
                // followed by the 16-byte label and 16-bit character flag
                // field.  Apply the label to the service owning the component.
                if body.is_empty() {
                    return;
                }
                let pd = body[0] & 0x80 != 0;
                let sid_len = if pd { 4 } else { 2 };
                let off = 1 + sid_len;
                if body.len() < off + 18 {
                    return;
                }
                let sid = if pd {
                    u32be(body, 1)
                } else {
                    u16be(body, 1) as u32
                };
                let (text, short) =
                    decode_label(&body[off..off + 16], u16be(body, off + 16), charset);
                if let Some(svc) = self.services.get_mut(&sid) {
                    if svc.label.is_empty() {
                        svc.label = text;
                        svc.short = short;
                    }
                } else {
                    let svc = self.services.entry(sid).or_insert_with(|| ServiceState {
                        sid,
                        ..Default::default()
                    });
                    svc.label = text;
                    svc.short = short;
                }
            }
            5 => {
                // Data service label (32-bit SId).
                if body.len() >= 22 {
                    let sid = u32be(body, 0);
                    let (text, short) = decode_label(&body[4..20], u16be(body, 20), charset);
                    let svc = self.services.entry(sid).or_insert_with(|| ServiceState {
                        sid,
                        is_data: true,
                        ..Default::default()
                    });
                    svc.is_data = true;
                    svc.label = text;
                    svc.short = short;
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming resampler to 2.048 MS/s
// ---------------------------------------------------------------------------

/// Streaming linear-interpolation complex resampler.
struct LinearResampler {
    step: f64,   // input samples per output sample
    next_t: f64, // absolute input coordinate of the next output sample
    prev: Option<(f32, f32)>,
    idx: i64, // absolute input index of the next sample processed
}

impl LinearResampler {
    fn new(sample_rate: f64) -> Self {
        LinearResampler {
            step: sample_rate / SAMPLE_RATE,
            next_t: 0.0,
            prev: None,
            idx: 0,
        }
    }

    fn process(&mut self, samples: &[(f32, f32)], mut out: impl FnMut((f32, f32))) {
        for &(re, im) in samples {
            let cur = (re, im);
            if let Some(prev) = self.prev {
                let idxf = self.idx as f64;
                while self.next_t <= idxf {
                    let frac = (self.next_t - (idxf - 1.0)).clamp(0.0, 1.0) as f32;
                    out((
                        prev.0 + (cur.0 - prev.0) * frac,
                        prev.1 + (cur.1 - prev.1) * frac,
                    ));
                    self.next_t += self.step;
                }
            }
            self.prev = Some(cur);
            self.idx += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming DAB Mode I decoder
// ---------------------------------------------------------------------------

enum Acq {
    Locked,
    Rejected,
    NeedMore,
}

/// Streaming DAB Mode I receiver.
pub struct DabDecoder {
    resampler: Option<LinearResampler>,
    /// Baseband samples at 2.048 MS/s.
    buf: Vec<(f32, f32)>,
    /// Absolute baseband sample index of `buf[0]`.
    abs_base: i64,
    /// Absolute baseband sample index of the next sample to be appended.
    abs_next: i64,
    /// Energies of 64-sample blocks, starting at absolute block `blocks_base`.
    blocks: Vec<f32>,
    blocks_base: i64,
    next_block: i64,
    /// Next absolute block index to test as a null-symbol window during acquisition.
    search_block: i64,
    synced: bool,
    /// Consecutive frames whose FIBs all failed; triggers lock loss so the
    /// receiver reacquires instead of staying synced forever.
    fib_fail_streak: u32,
    /// Absolute sample index of the current frame's null symbol start.
    next_null: i64,
    /// Integer carrier offset (in 1 kHz carriers) found from the PRS.
    freq_shift: i32,
    /// Fractional carrier offset in bins, measured from cyclic-prefix
    /// correlation (after the integer offset).
    freq_frac_bins: f32,
    fft: Fft,
    active_kb: Vec<(i32, usize)>,
    interleaver: Vec<i32>,
    /// Adjacent-carrier PRS differential products: (k, conj(P[k+1] * conj(P[k]))).
    prs_pairs: Vec<(i32, C)>,
    fic: FicDecoder,
    fig: FigState,
    last_key: Option<InfoKey>,
    /// Explicitly requested service id for audio decoding (`None` = none).
    audio_service: Option<u32>,
    /// Service chosen by the auto-selection path, reported by selected_service().
    auto_selected_service: Option<u32>,
    /// Automatically pick the first stream-audio service when no explicit
    /// service is selected.
    auto_audio: bool,
    msc: Option<SubchannelDecoder>,
    msc_failed_key: Option<MscKey>,
    audio_out: Vec<DabAudio>,
    audio_error: Option<String>,
    diag_frames: u64,
    diag_fibs_checked: u64,
    diag_fibs_failed: u64,
    diag_last_crc_ok: bool,
    diag_rho: f32,
    diag_mer_ema: f32,
    diag_mer_valid: bool,
    diag_points: Vec<(f32, f32)>,
    diag_next: usize,
}

const DAB_DIAG_POINTS: usize = 1024;
const DQPSK_IDEAL: f32 = std::f32::consts::FRAC_1_SQRT_2;

impl DabDecoder {
    /// Create a decoder for complex baseband IQ at `sample_rate` Hz.  A rate
    /// other than 2.048 MS/s is linearly resampled to 2.048 MS/s while
    /// streaming.
    pub fn new(sample_rate: f64) -> Self {
        let resampler = if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || (sample_rate - SAMPLE_RATE).abs() < 1.0
        {
            None
        } else {
            Some(LinearResampler::new(sample_rate))
        };
        let fft = Fft::new(T_U);
        let prs = prs_bins();
        let active_kb = active_carriers();
        let interleaver = frequency_interleaver();
        let mut prs_pairs = Vec::with_capacity(K);
        for k in -(K as i32) / 2..=(K as i32) / 2 {
            if k == 0 || k == -1 || k == 768 {
                continue;
            }
            let r = prs[carrier_bin(k + 1)] * prs[carrier_bin(k)].conj();
            prs_pairs.push((k, r.conj()));
        }
        DabDecoder {
            resampler,
            buf: Vec::new(),
            abs_base: 0,
            abs_next: 0,
            blocks: Vec::new(),
            blocks_base: 0,
            next_block: 0,
            search_block: 0,
            synced: false,
            fib_fail_streak: 0,
            next_null: 0,
            freq_shift: 0,
            freq_frac_bins: 0.0,
            fft,
            active_kb,
            interleaver,
            prs_pairs,
            fic: FicDecoder::new(),
            fig: FigState::default(),
            last_key: None,
            audio_service: None,
            auto_selected_service: None,
            auto_audio: false,
            msc: None,
            msc_failed_key: None,
            audio_out: Vec::new(),
            audio_error: None,
            diag_frames: 0,
            diag_fibs_checked: 0,
            diag_fibs_failed: 0,
            diag_last_crc_ok: false,
            diag_rho: 0.0,
            diag_mer_ema: 0.0,
            diag_mer_valid: false,
            diag_points: Vec::with_capacity(DAB_DIAG_POINTS),
            diag_next: 0,
        }
    }

    /// Reset receiver state (e.g. after retuning), keeping the audio service
    /// selection.
    pub fn reset(&mut self) {
        let rate = self
            .resampler
            .as_ref()
            .map(|r| r.step * SAMPLE_RATE)
            .unwrap_or(SAMPLE_RATE);
        let service = self.audio_service;
        let auto = self.auto_audio;
        *self = DabDecoder::new(rate);
        self.audio_service = service;
        self.auto_audio = auto;
    }

    /// Select a DAB service (by service id) for audio decoding.  `None`
    /// disables audio decoding and releases the codec state.
    pub fn select_service(&mut self, service_id: Option<u32>) {
        self.audio_service = service_id;
        self.auto_audio = false;
        self.auto_selected_service = None;
        self.msc = None;
        self.msc_failed_key = None;
        self.audio_out.clear();
        self.audio_error = None;
    }

    /// Automatically select the first stream-audio service announced in the
    /// FIC.  Calling this clears an explicit selection.
    pub fn set_auto_service(&mut self, on: bool) {
        self.auto_audio = on;
        if on {
            self.audio_service = None;
        }
        self.auto_selected_service = None;
        self.msc = None;
        self.msc_failed_key = None;
        self.audio_out.clear();
        self.audio_error = None;
    }

    /// Service currently selected for audio decoding (explicit selection, or
    /// the most recently auto-selected one).
    pub fn selected_service(&self) -> Option<u32> {
        self.audio_service.or(self.auto_selected_service)
    }

    /// Take decoded PCM chunks produced since the last call.
    pub fn drain_audio(&mut self) -> Vec<DabAudio> {
        std::mem::take(&mut self.audio_out)
    }

    /// Take the most recent audio codec / sub-channel error, if any.
    pub fn take_audio_error(&mut self) -> Option<String> {
        self.audio_error.take()
    }

    /// Snapshot of sync, FIB CRC, frequency-offset and DQPSK constellation
    /// diagnostics for the live UI.
    pub fn diagnostics(&self) -> DabDiagnostics {
        let err = self.diag_mer_ema.max(1e-6);
        let mer_db = if self.diag_mer_valid {
            (10.0 * (1.0 / err).log10()).clamp(0.0, 60.0)
        } else {
            0.0
        };
        DabDiagnostics {
            synced: self.synced,
            ensemble: self.fig.ensemble_label.clone(),
            ensemble_id: self.fig.ensemble_id.unwrap_or(0),
            services: self.fig.services.len(),
            selected_service: self.selected_service(),
            freq_offset_hz: (self.freq_shift as f32 + self.freq_frac_bins) * 1000.0,
            fib_frames: self.diag_frames,
            fibs_checked: self.diag_fibs_checked,
            fibs_failed: self.diag_fibs_failed,
            last_crc_ok: self.diag_last_crc_ok,
            rho: self.diag_rho,
            mer_db,
            constellation_points: self.diag_points.clone(),
        }
    }

    fn reset_diag_lock(&mut self) {
        self.diag_rho = 0.0;
        self.diag_mer_ema = 0.0;
        self.diag_mer_valid = false;
        self.diag_points.clear();
        self.diag_next = 0;
    }

    /// Feed complex baseband IQ samples; returns any newly decoded frame
    /// snapshots produced by this chunk.
    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<DabFrame> {
        if let Some(mut rs) = self.resampler.take() {
            rs.process(samples, |s| self.push_baseband(s));
            self.resampler = Some(rs);
        } else {
            for &s in samples {
                self.push_baseband(s);
            }
        }
        self.process_buffered()
    }

    fn push_baseband(&mut self, s: (f32, f32)) {
        self.buf.push(s);
        self.abs_next += 1;
        while (self.next_block + 1) * BLOCK as i64 <= self.abs_next {
            let start_abs = self.next_block * BLOCK as i64;
            let start = (start_abs - self.abs_base) as usize;
            if start + BLOCK > self.buf.len() {
                break;
            }
            let mut e = 0f32;
            for &(re, im) in &self.buf[start..start + BLOCK] {
                e += re * re + im * im;
            }
            self.blocks.push(e);
            self.next_block += 1;
        }
    }

    fn trim_before(&mut self, keep_abs: i64) {
        let keep_blk = keep_abs.div_euclid(BLOCK as i64);
        if keep_blk > self.blocks_base {
            let n = ((keep_blk - self.blocks_base) as usize).min(self.blocks.len());
            if n > 0 {
                self.blocks.drain(0..n);
                self.blocks_base += n as i64;
            }
        }
        let new_base = self.blocks_base * BLOCK as i64;
        if new_base > self.abs_base {
            let n = ((new_base - self.abs_base) as usize).min(self.buf.len());
            self.buf.drain(0..n);
            self.abs_base += n as i64;
        }
    }

    fn process_buffered(&mut self) -> Vec<DabFrame> {
        let mut out = Vec::new();
        loop {
            if !self.synced {
                match self.acquire_step() {
                    Acq::NeedMore => break,
                    Acq::Locked | Acq::Rejected => continue,
                }
            } else {
                // FIC-only decoding needs just the first four symbols; audio
                // decoding also needs the 72 MSC symbols to the frame end.
                let audio_wanted = self.auto_audio || self.audio_service.is_some();
                let need = self.next_null
                    + if audio_wanted {
                        T_F as i64
                    } else {
                        FIC_SAMPLES as i64
                    };
                if self.abs_next < need {
                    break;
                }
                if let Some(frame) = self.decode_frame() {
                    out.push(frame);
                }
                self.next_null += T_F as i64;
                self.trim_before(self.next_null);
                if !self.synced {
                    // Lock was lost in decode_frame: resume acquisition at
                    // the next frame boundary.
                    self.search_block = (self.next_null / BLOCK as i64).max(self.blocks_base);
                }
            }
        }
        out
    }

    /// Consecutive frames with no valid FIB (or all FIBs failed) drop lock so
    /// acquisition restarts.  Returns true when this frame lost lock.
    fn note_fib_health(&mut self, fib_total: u32, fib_errors: u32) -> bool {
        const LOCK_LOSS_FRAMES: u32 = 8;
        if fib_total == 0 || fib_errors >= fib_total {
            self.fib_fail_streak = self.fib_fail_streak.saturating_add(1);
        } else {
            self.fib_fail_streak = 0;
        }
        if self.fib_fail_streak < LOCK_LOSS_FRAMES {
            return false;
        }
        self.synced = false;
        self.fib_fail_streak = 0;
        self.fig = FigState::default();
        self.last_key = None;
        self.auto_selected_service = None;
        self.msc = None;
        self.msc_failed_key = None;
        self.audio_out.clear();
        self.audio_error = None;
        self.reset_diag_lock();
        true
    }

    fn acquire_step(&mut self) -> Acq {
        let w_abs = self.search_block * BLOCK as i64;
        let need_end = w_abs + (T_NULL + T_S + 128) as i64;
        if self.abs_next < need_end {
            return Acq::NeedMore;
        }
        let b0 = self.search_block - self.blocks_base;
        if b0 < 0 {
            self.search_block = self.blocks_base;
            return Acq::Rejected;
        }
        let b0 = b0 as usize;
        if b0 + 83 > self.blocks.len() {
            return Acq::NeedMore;
        }
        let e_low: f32 = self.blocks[b0..b0 + 8].iter().sum::<f32>() / (8 * BLOCK) as f32;
        let e_high: f32 = self.blocks[b0 + 41..b0 + 73].iter().sum::<f32>() / (32 * BLOCK) as f32;
        if e_high > 1e-18 && e_low < 0.5 * e_high {
            if let Some(null_start) = self.refine_null_start(w_abs, e_low, e_high) {
                if let Some(shift) = self.check_prs(null_start) {
                    self.synced = true;
                    self.next_null = null_start;
                    self.freq_shift = shift;
                    self.diag_frames = 0;
                    self.diag_fibs_checked = 0;
                    self.diag_fibs_failed = 0;
                    self.diag_last_crc_ok = false;
                    self.reset_diag_lock();
                    return Acq::Locked;
                }
            }
        }
        self.search_block += 1;
        let keep_abs = self.search_block * BLOCK as i64 - (T_NULL as i64 + 1088);
        if keep_abs > self.abs_base + 4 * T_NULL as i64 {
            self.trim_before(keep_abs);
        }
        Acq::Rejected
    }

    /// Locate the null-symbol edges around a low-energy 512-sample window.
    fn refine_null_start(&self, w_abs: i64, e_low: f32, e_high: f32) -> Option<i64> {
        const SMOOTH: usize = 16;
        let lo_abs = (w_abs - T_NULL as i64 - 64).max(self.abs_base);
        let hi_abs = (w_abs + T_NULL as i64 + 256).min(self.abs_next);
        let lo_i = (lo_abs - self.abs_base) as usize;
        let hi_i = (hi_abs - self.abs_base) as usize;
        if hi_i <= lo_i {
            return None;
        }
        let n = hi_i - lo_i;
        if n < 512 + 2 * SMOOTH {
            return None;
        }
        let mut prefix = Vec::with_capacity(n + 1);
        prefix.push(0f32);
        for &(re, im) in &self.buf[lo_i..hi_i] {
            let pw = re * re + im * im;
            prefix.push(prefix[prefix.len() - 1] + pw);
        }
        let sm = |j: usize| -> f32 {
            let e = (j + SMOOTH).min(n);
            if e <= j {
                0.0
            } else {
                (prefix[e] - prefix[j]) / (e - j) as f32
            }
        };
        let ws = (w_abs - lo_abs) as usize;
        let we = ((w_abs + 512 - lo_abs) as usize).min(n.saturating_sub(SMOOTH));
        if ws >= we {
            return None;
        }
        let mut ci = ws;
        let mut best = f32::INFINITY;
        for j in ws..we {
            let v = sm(j);
            if v < best {
                best = v;
                ci = j;
            }
        }
        let thr = 0.5 * (e_low + e_high);
        let mut lj = ci;
        while lj > 0 && sm(lj) <= thr {
            lj -= 1;
        }
        let left_active = sm(lj) > thr;
        let mut rj = ci;
        while rj + SMOOTH < n && sm(rj) <= thr {
            rj += 1;
        }
        let right_active = sm(rj) > thr;
        if !left_active && !right_active {
            return None;
        }
        let adj = (SMOOTH / 2) as i64;
        let left_abs = lo_abs + (lj + 1) as i64 + adj;
        let right_abs = lo_abs + rj as i64 + adj;
        let est = match (left_active, right_active) {
            (true, true) => {
                if (right_abs - left_abs - T_NULL as i64).abs() > 480 {
                    return None;
                }
                (left_abs + (right_abs - T_NULL as i64)) / 2
            }
            (true, false) => left_abs,
            (false, true) => right_abs - T_NULL as i64,
            (false, false) => unreachable!(),
        };
        // The low region must actually cover the candidate window.
        if est > w_abs + 512 || est < w_abs - T_NULL as i64 - 64 {
            return None;
        }
        Some(est)
    }

    /// Correlate the PRS differentially across adjacent carriers and search
    /// the integer carrier offset (+-35 kHz).  Differential correlation is
    /// insensitive to the timing phase ramp across carriers.
    fn check_prs(&self, null_start: i64) -> Option<i32> {
        let win = null_start + (T_NULL + T_G - WIN_ADV) as i64;
        if win < self.abs_base || win + T_U as i64 > self.abs_next {
            return None;
        }
        let off = (win - self.abs_base) as usize;
        let mut f = vec![C::default(); T_U];
        for i in 0..T_U {
            let (re, im) = self.buf[off + i];
            f[i] = C::new(re, im);
        }
        self.fft.fft(&mut f);
        let mut best_m = 0i32;
        let mut best_c = 0f32;
        let mut sum_c = 0f32;
        for m in -MAX_CARRIER_OFFSET..=MAX_CARRIER_OFFSET {
            let mut c = C::default();
            for &(k, rconj) in &self.prs_pairs {
                let y1 = f[carrier_bin(k + m)];
                let y2 = f[carrier_bin(k + 1 + m)];
                c += (y2 * y1.conj()) * rconj;
            }
            let v = c.norm();
            sum_c += v;
            if v > best_c {
                best_c = v;
                best_m = m;
            }
        }
        let avg = (sum_c - best_c) / (2 * MAX_CARRIER_OFFSET) as f32;
        if best_c <= 1e-12 || best_c < 3.0 * avg {
            return None;
        }
        let mut sum_abs = 0f32;
        let mut c = C::default();
        for &(k, rconj) in &self.prs_pairs {
            let y1 = f[carrier_bin(k + best_m)];
            let y2 = f[carrier_bin(k + 1 + best_m)];
            let d = y2 * y1.conj();
            sum_abs += d.norm();
            c += d * rconj;
        }
        let rho = c.norm() / sum_abs.max(1e-20);
        if rho < 0.15 {
            return None;
        }
        Some(best_m)
    }

    /// Measure the fractional carrier offset (in 1 kHz FFT bins, -0.5..0.5)
    /// from cyclic-prefix correlation.  Each DAB OFDM symbol repeats its last
    /// T_G samples before the useful part, so a frequency offset rotates the
    /// correlation between guard and tail by 2*pi*offset_bins.
    fn estimate_fractional_offset(&self, null_start: i64) -> Option<f32> {
        let mut corr = C::default();
        let mut weight = 0f32;
        for l in 0..=75usize {
            let start = null_start + (T_NULL + l * T_S) as i64;
            let end = start + (T_U + T_G) as i64;
            if end > self.abs_next || start < self.abs_base {
                if l == 0 {
                    return None;
                }
                break;
            }
            let off = (start - self.abs_base) as usize;
            for n in 0..T_G {
                let (ar, ai) = self.buf[off + n];
                let (br, bi) = self.buf[off + T_U + n];
                let a = C::new(ar, ai);
                let b = C::new(br, bi);
                corr += a.conj() * b;
                weight += a.norm() * b.norm();
            }
        }
        if weight <= 0.0 || corr.norm() < 0.2 * weight {
            return None;
        }
        Some(corr.arg() / TAU)
    }

    /// FFT one OFDM symbol whose useful part starts at `win_abs`, after
    /// removing the integer and fractional carrier frequency offset in the
    /// time domain (so no per-symbol phase ramp or re-indexing is needed).
    fn symbol_spectrum_into(&self, win_abs: i64, f: &mut Vec<C>) -> bool {
        if win_abs < self.abs_base || win_abs + T_U as i64 > self.abs_next {
            return false;
        }
        let off = (win_abs - self.abs_base) as usize;
        let total_bins = self.freq_shift as f64 + self.freq_frac_bins as f64;
        f.clear();
        f.resize(T_U, C::default());
        if total_bins.abs() < 1e-5 {
            for i in 0..T_U {
                let (re, im) = self.buf[off + i];
                f[i] = C::new(re, im);
            }
        } else {
            let w = -std::f64::consts::TAU * total_bins / T_U as f64;
            let start = (w * win_abs as f64).rem_euclid(std::f64::consts::TAU);
            let step = C::new(w.cos() as f32, w.sin() as f32);
            let mut ph = C::new(start.cos() as f32, start.sin() as f32);
            for i in 0..T_U {
                let (re, im) = self.buf[off + i];
                f[i] = C::new(re, im) * ph;
                ph = ph * step;
                // renormalise occasionally to avoid accumulated unit drift
                if i & 255 == 255 {
                    let n = ph.norm();
                    if n > 1e-6 {
                        ph = ph.scale(1.0 / n);
                    }
                }
            }
        }
        self.fft.fft(f);
        true
    }

    /// Demodulate one OFDM symbol (given the current and previous symbol
    /// spectra) into 3072 soft bits in QPSK-symbol order (I then Q halves),
    /// appending to `out` and reusing `zraw` scratch.
    fn demod_symbol_soft_into(
        &mut self,
        cur: &[C],
        prev: &[C],
        noise_power: f32,
        zraw: &mut Vec<C>,
        out: &mut Vec<i8>,
        sample_cap: usize,
    ) -> f32 {
        let base = out.len();
        out.resize(base + BITS_PER_SYMBOL, 0);
        zraw.clear();
        zraw.resize(T_U, C::default());
        let mut sum_abs = 0f32;
        let mut sum_pw = 0f32;
        let mut c4 = C::default();
        for &(_, bin) in &self.active_kb {
            let yc = cur[bin];
            let yp = prev[bin];
            let z = yc * yp.conj();
            zraw[bin] = z;
            let a = z.norm();
            sum_abs += a;
            sum_pw += yc.norm_sqr();
            if a > 0.0 {
                let z2 = z * z;
                let w = (z2 * z2).scale(1.0 / (a * a * a));
                c4 += w;
            }
        }
        let rho = c4.norm() / sum_abs.max(1e-20);
        let trust = ((rho - 0.06) / 0.06).clamp(0.0, 1.0);
        let delta = C::new(-c4.re, -c4.im).arg() / 4.0;
        let rot = C::from_polar(1.0, -delta);
        let mean_pw = sum_pw / K as f32;
        let s2 = noise_power.max(1e-9 * mean_pw.max(1e-12));
        let h2 = (mean_pw - s2).max(0.1 * s2);
        let g = 8.0 * 2.0 / s2 * trust * h2.sqrt();
        let mut pts = [(0.0f32, 0.0f32); 64];
        let cap = sample_cap.min(pts.len());
        let stride = if cap > 0 {
            (K / cap).max(1)
        } else {
            usize::MAX
        };
        let mut npts = 0usize;
        let mut err_sum = 0f32;
        for n in 0..K {
            let bin = carrier_bin(self.interleaver[n]);
            let z = zraw[bin] * rot;
            let yc = cur[bin];
            let yp = prev[bin];
            let a = yc.norm_sqr() + yp.norm_sqr();
            let f = |m: f32| (a + 2.0 * m).max(0.0).sqrt();
            let p1 = proj(z, 1);
            let p3 = proj(z, 3);
            let p5 = proj(z, 5);
            let p7 = proj(z, 7);
            let llr_i = f(p1.max(p7)) - f(p3.max(p5));
            let llr_q = f(p1.max(p3)) - f(p5.max(p7));
            out[base + n] = (llr_i * g).clamp(-127.0, 127.0).round() as i8;
            out[base + n + K] = (llr_q * g).clamp(-127.0, 127.0).round() as i8;
            if cap > 0 && n % stride == 0 && npts < cap {
                let mag = z.norm();
                if mag > 1e-12 {
                    let ux = z.re / mag;
                    let uy = z.im / mag;
                    pts[npts] = (ux, uy);
                    npts += 1;
                    let ix = if ux >= 0.0 { DQPSK_IDEAL } else { -DQPSK_IDEAL };
                    let iy = if uy >= 0.0 { DQPSK_IDEAL } else { -DQPSK_IDEAL };
                    err_sum += (ux - ix) * (ux - ix) + (uy - iy) * (uy - iy);
                }
            }
        }
        self.diag_rho = rho;
        if npts > 0 {
            let obs = err_sum / npts as f32;
            if self.diag_mer_valid {
                self.diag_mer_ema += 0.04 * (obs - self.diag_mer_ema);
            } else {
                self.diag_mer_ema = obs;
                self.diag_mer_valid = true;
            }
            for &pt in &pts[..npts] {
                if self.diag_points.len() < DAB_DIAG_POINTS {
                    self.diag_points.push(pt);
                } else {
                    let idx = self.diag_next % DAB_DIAG_POINTS;
                    self.diag_points[idx] = pt;
                    self.diag_next = (idx + 1) % DAB_DIAG_POINTS;
                }
            }
        }
        rho
    }

    /// Resolve the service/sub-channel/codec that audio decoding should use.
    fn audio_target(&self) -> Option<(u32, u8, Subchannel, DabAudioCodec)> {
        let svc = if let Some(sid) = self.audio_service {
            self.fig.services.get(&sid)
        } else if self.auto_audio {
            self.fig.services.values().find(|s| {
                s.codec().is_some()
                    && s.stream_audio
                    && s.subchannel
                        .map(|id| self.fig.subchannels.contains_key(&id))
                        .unwrap_or(false)
            })
        } else {
            None
        }?;
        if !svc.stream_audio {
            return None;
        }
        let codec = svc.codec()?;
        let sub_id = svc.subchannel?;
        let sub = self.fig.subchannels.get(&sub_id)?.clone();
        Some((svc.sid, sub_id, sub, codec))
    }

    fn service_snapshot(&self, s: &ServiceState) -> DabService {
        let bitrate = s
            .subchannel
            .and_then(|id| self.fig.subchannels.get(&id))
            .map(|sc| sc.bitrate)
            .unwrap_or(0);
        DabService {
            service_id: s.sid,
            label: s.label.clone(),
            short_label: if s.short.is_empty() {
                None
            } else {
                Some(s.short.clone())
            },
            component_id: s.component_id,
            codec: s.codec(),
            subchannel: s.subchannel,
            bitrate_kbps: bitrate,
        }
    }

    fn decode_frame(&mut self) -> Option<DabFrame> {
        let null_start = self.next_null;
        // Noise floor from a 2048-sample window in the middle of the null symbol.
        let noise_win = null_start + ((T_NULL - T_U) / 2) as i64;
        if noise_win < self.abs_base || noise_win + T_U as i64 > self.abs_next {
            return None;
        }
        let off = (noise_win - self.abs_base) as usize;
        let mut nf = vec![C::default(); T_U];
        for i in 0..T_U {
            let (re, im) = self.buf[off + i];
            nf[i] = C::new(re, im);
        }
        self.fft.fft(&mut nf);
        let mut powers: Vec<f32> = self
            .active_kb
            .iter()
            .map(|&(_, b)| nf[b].norm_sqr())
            .collect();
        powers.sort_by(|a, b| a.total_cmp(b));
        let noise_power = powers[powers.len() / 2] / LN_2;
        if let Some(frac) = self.estimate_fractional_offset(null_start) {
            self.freq_frac_bins = frac;
        }

        let sym_window =
            |l: usize| -> i64 { null_start + (T_NULL + l * T_S + T_G - WIN_ADV) as i64 };
        // Differential reference is the received PRS symbol (symbol 0); using the
        // received spectrum preserves the channel phase and any timing ramp.
        // Reuse two spectrum buffers and the soft-bit scratch across all
        // ~76 symbols of the frame instead of allocating a Vec per symbol.
        let mut prev_y = Vec::with_capacity(T_U);
        let mut cur_y = Vec::with_capacity(T_U);
        let mut zraw = Vec::with_capacity(T_U);
        if !self.symbol_spectrum_into(sym_window(0), &mut prev_y) {
            return None;
        }

        let mut soft = Vec::with_capacity(FIC_BITS);
        for l in 1..=FIC_SYMBOLS {
            if !self.symbol_spectrum_into(sym_window(l), &mut cur_y) {
                return None;
            }
            self.demod_symbol_soft_into(&cur_y, &prev_y, noise_power, &mut zraw, &mut soft, 64);
            std::mem::swap(&mut prev_y, &mut cur_y);
        }

        let mut fig = std::mem::take(&mut self.fig);
        let (fib_total, fib_errors) = self.fic.decode(&soft, |fib| fig.parse_fib(fib));
        self.fig = fig;
        self.diag_frames += 1;
        self.diag_fibs_checked += fib_total as u64;
        self.diag_fibs_failed += fib_errors as u64;
        self.diag_last_crc_ok = fib_total > 0 && fib_errors == 0;
        if self.note_fib_health(fib_total, fib_errors) {
            return None;
        }

        let frame_time_s = null_start as f64 / SAMPLE_RATE;

        // --- MSC / audio ----------------------------------------------------
        let target = self.audio_target();
        if self.auto_audio && self.audio_service.is_none() {
            self.auto_selected_service = target.as_ref().map(|target| target.0);
        }
        match target {
            Some((sid, sub_id, sub, codec_kind)) => {
                let key = MscKey {
                    service_id: sid,
                    subchannel_id: sub_id,
                    start: sub.start,
                    size: sub.size,
                    profile: sub.profile,
                    codec: codec_kind,
                };
                let need_new = self.msc.as_ref().map(|m| m.key != key).unwrap_or(true);
                if need_new && self.msc_failed_key.as_ref() != Some(&key) {
                    self.msc = None;
                    match SubchannelDecoder::new(key.clone(), sub.size) {
                        Ok(decoder) => self.msc = Some(decoder),
                        Err(error) => {
                            self.audio_error = Some(error);
                            self.msc_failed_key = Some(key.clone());
                        }
                    }
                }
                let mut decoder_slot = self.msc.take();
                if let Some(decoder) = decoder_slot.as_mut() {
                    // Collect the 72 MSC OFDM symbols (221 184 soft bits =
                    // four CIFs) continuing the differential reference chain.
                    let mut msc_soft = Vec::with_capacity(72 * BITS_PER_SYMBOL);
                    let mut ok = true;
                    for l in (FIC_SYMBOLS + 1)..=(FIC_SYMBOLS + 72) {
                        if !self.symbol_spectrum_into(sym_window(l), &mut cur_y) {
                            ok = false;
                            break;
                        }
                        self.demod_symbol_soft_into(
                            &cur_y,
                            &prev_y,
                            noise_power,
                            &mut zraw,
                            &mut msc_soft,
                            4,
                        );
                        std::mem::swap(&mut prev_y, &mut cur_y);
                    }
                    if ok {
                        let start_bit = sub.start as usize * 64;
                        let len_bits = sub.size as usize * 64;
                        let mut pcm = Vec::new();
                        for cif in 0..4usize {
                            let cif_base = cif * 55_296;
                            let slice =
                                &msc_soft[cif_base + start_bit..cif_base + start_bit + len_bits];
                            pcm.clear();
                            match decoder.feed_cif(slice, &mut pcm) {
                                Ok(()) => {
                                    if !pcm.is_empty() {
                                        self.audio_out.push(DabAudio {
                                            time_s: frame_time_s + cif as f64 * 0.024,
                                            service_id: sid,
                                            sample_rate: PCM_RATE,
                                            channels: 2,
                                            codec: codec_kind,
                                            samples: std::mem::take(&mut pcm),
                                        });
                                    }
                                }
                                Err(error) => {
                                    self.audio_error = Some(error.to_string());
                                    self.msc_failed_key = Some(key.clone());
                                    decoder_slot = None;
                                    break;
                                }
                            }
                        }
                    }
                }
                if decoder_slot.is_some() {
                    self.msc = decoder_slot;
                }
            }
            None => {
                self.msc = None;
            }
        }

        // --- Frame snapshot -------------------------------------------------
        let key = self.fig.info_key();
        let new_info = self.fig.has_info() && self.last_key.as_ref() != Some(&key);
        if !new_info {
            return None;
        }
        self.last_key = Some(key);
        let services = self
            .fig
            .services
            .values()
            .map(|s| self.service_snapshot(s))
            .collect();
        Some(DabFrame {
            time_s: frame_time_s,
            ensemble: self.fig.ensemble_label.clone(),
            ensemble_id: self.fig.ensemble_id.unwrap_or(0),
            services,
            fib_total,
            fib_errors,
            crc_ok: fib_total > 0 && fib_errors == 0,
        })
    }
}

/// Decode a complete recording (or any slice) of complex baseband IQ.
pub fn decode_dab(samples: &[(f32, f32)], sample_rate: f64) -> Vec<DabFrame> {
    let mut dec = DabDecoder::new(sample_rate);
    dec.push(samples)
}

/// Re(c * exp(-j m pi/4)).
#[inline]
fn proj(c: C, m: usize) -> f32 {
    match m & 7 {
        0 => c.re,
        1 => (c.re + c.im) * FRAC_1_SQRT_2,
        2 => c.im,
        3 => (c.im - c.re) * FRAC_1_SQRT_2,
        4 => -c.re,
        5 => -(c.re + c.im) * FRAC_1_SQRT_2,
        6 => -c.im,
        _ => (c.re - c.im) * FRAC_1_SQRT_2,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charset_tables_decode_non_latin_labels() {
        let greek = b"\xC5\xCB\xCB\xC1\xC4\xC1";
        assert_eq!(charset_decode(greek, 7), "ΕΛΛΑΔΑ");
        let cyrillic = b"\xC0\xBE\xC1\xC1\xB8\xCF";
        assert_eq!(charset_decode(cyrillic, 5), "РОССИЯ");
        let arabic = b"\xD3\xE4\xC7\xE5";
        assert_eq!(charset_decode(arabic, 6), "سلام");
        // ISO-8859-4 differs from Latin-1 at 0xA1 (Ą vs ¡).
        assert_eq!(charset_decode(&[0xA1], 4), "Ą");
    }

    #[test]
    fn fig1_4_decodes_programme_component_label() {
        // EN 300 401 figure 51: P/D, Rfa, SCIdS, then 16-bit SId, the
        // 16-byte label and the 16-bit character flag field.
        let mut body = vec![0x05]; // P/D=0, Rfa=0, SCIdS=5
        body.extend_from_slice(&0x1234u16.to_be_bytes()); // 16-bit SId
        body.extend_from_slice(&label16("COMPONENT"));
        body.extend_from_slice(&[0xFF, 0x00]); // first 8 chars in short label
        assert_eq!(body.len(), 21);
        let mut fig = vec![0x36, 0x04]; // FIG1 len 22, charset 0, Rfu 0, ext 4
        fig.extend_from_slice(&body);
        let fib = make_fib(&[fig]);
        let mut state = FigState::default();
        state.parse_fib(&fib);
        let svc = state.services.get(&0x1234).expect("service populated");
        assert_eq!(svc.label, "COMPONENT");
        assert_eq!(svc.short, "COMPONEN");
    }

    #[test]
    fn fig1_4_decodes_data_component_label() {
        let mut body = vec![0x82]; // P/D=1, Rfa=0, SCIdS=2
        body.extend_from_slice(&0xE012_3456u32.to_be_bytes()); // 32-bit SId
        body.extend_from_slice(&label16("DATA COMP"));
        body.extend_from_slice(&[0x80, 0x00]); // first char only
        assert_eq!(body.len(), 23);
        let mut fig = vec![0x38, 0x04]; // FIG1 len 24, charset 0, Rfu 0, ext 4
        fig.extend_from_slice(&body);
        let fib = make_fib(&[fig]);
        let mut state = FigState::default();
        state.parse_fib(&fib);
        let svc = state.services.get(&0xE012_3456).expect("service populated");
        assert_eq!(svc.label, "DATA COMP");
        assert_eq!(svc.short, "D");
    }

    #[test]
    fn fig1_uses_extension_bits_and_ignores_rfu() {
        // Header byte: charset 0, Rfu bit set (ignored), extension 4.
        let mut body = vec![0x01]; // P/D=0, Rfa=0, SCIdS=1
        body.extend_from_slice(&0x4321u16.to_be_bytes());
        body.extend_from_slice(&label16("ALT LABEL"));
        body.extend_from_slice(&[0xC0, 0x00]); // first two chars
        let mut fig = vec![0x36, 0x0C];
        fig.extend_from_slice(&body);
        let fib = make_fib(&[fig]);
        let mut state = FigState::default();
        state.parse_fib(&fib);
        let svc = state.services.get(&0x4321).expect("service populated");
        assert_eq!(svc.label, "ALT LABEL");
        assert_eq!(svc.short, "AL");
    }

    #[test]
    fn prbs_start_bits_match_standard() {
        // EN 300 401 clause 10: first 16 bits are 0000 0111 1011 1110.
        assert_eq!(
            prbs(16),
            vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0]
        );
    }

    #[test]
    fn crc_roundtrip_and_error_detection() {
        let mut d = b"MagicDAB test block".to_vec();
        let c = crc16_ccitt(&d);
        d.push((c >> 8) as u8);
        d.push(c as u8);
        assert!(check_crc16(&d));
        d[0] ^= 1;
        assert!(!check_crc16(&d));
    }

    #[test]
    fn fic_pattern_and_interleaver_are_consistent() {
        let p = FicPattern::new();
        assert_eq!(p.keep.len(), 3096);
        assert_eq!(p.keep.iter().filter(|&&k| k).count(), 2304);
        assert_eq!(p.keep.len() / 4 - 6, 768);
        let t = frequency_interleaver();
        assert_eq!(t.len(), K);
        let mut seen = std::collections::HashSet::new();
        for &k in &t {
            assert!(k != 0 && k.abs() <= 768);
            assert!(seen.insert(k));
        }
    }

    #[test]
    fn prs_is_unit_amplitude_on_all_active_carriers() {
        let p = prs_bins();
        let mut count = 0;
        for &(_, b) in active_carriers().iter() {
            assert!((p[b].norm() - 1.0).abs() < 1e-6);
            count += 1;
        }
        assert_eq!(count, K);
        assert!(p[0].norm() == 0.0);
    }

    /// Reference encoder matching the Viterbi decoder (K=7, rate 1/4, tail bits).
    fn encode(bits: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((bits.len() + 6) * 4);
        let mut reg: u8 = 0;
        for &b in bits.iter().chain([0u8; 6].iter()) {
            reg = ((b & 1) << 6) | (reg >> 1);
            for &p in POLYS.iter() {
                out.push(parity(reg & p));
            }
        }
        out
    }

    fn make_fib(figs: &[Vec<u8>]) -> [u8; 32] {
        let mut fib = [0xFFu8; 32];
        let mut pos = 0usize;
        for fig in figs {
            for &b in fig {
                assert!(pos < 30, "FIGs overflow a FIB");
                fib[pos] = b;
                pos += 1;
            }
        }
        let crc = crc16_ccitt(&fib[..30]);
        fib[30] = (crc >> 8) as u8;
        fib[31] = crc as u8;
        fib
    }

    fn fig0_0(eid: u16) -> Vec<u8> {
        vec![0x05, 0x00, (eid >> 8) as u8, eid as u8, 0x00, 0x00]
    }

    fn fig0_1(id: u8, start: u16) -> Vec<u8> {
        vec![
            0x05,
            0x01,
            (id << 2) | (start >> 8) as u8,
            start as u8,
            0x88,
            72,
        ]
    }

    fn fig0_2(sid: u16, subch: u8) -> Vec<u8> {
        vec![
            0x06,
            0x02,
            (sid >> 8) as u8,
            sid as u8,
            0x01,
            0x3F,
            (subch << 2) | 0x02,
        ]
    }

    fn label16(text: &str) -> [u8; 16] {
        let mut t = [b' '; 16];
        for (i, &b) in text.as_bytes().iter().take(16).enumerate() {
            t[i] = b;
        }
        t
    }

    fn fig1_0(text: &str, eid: u16) -> Vec<u8> {
        let mut v = vec![0x35, 0x00, (eid >> 8) as u8, eid as u8];
        v.extend_from_slice(&label16(text));
        v.extend_from_slice(&[0xFF, 0x00]);
        v
    }

    fn fig1_1(sid: u16, text: &str) -> Vec<u8> {
        let mut v = vec![0x35, 0x01, (sid >> 8) as u8, sid as u8];
        v.extend_from_slice(&label16(text));
        v.extend_from_slice(&[0xFF, 0x00]);
        v
    }

    /// Encode 12 FIBs into the 9216 punctured FIC code bits of one frame.
    fn encode_fic(fibs: &[[u8; 32]; 12]) -> Vec<u8> {
        let pattern = FicPattern::new();
        let prbs = prbs(768);
        let mut code = Vec::with_capacity(FIC_BITS);
        for blk in 0..4 {
            let mut info = Vec::with_capacity(768);
            for f in 0..3 {
                let fib = &fibs[blk * 3 + f];
                for &byte in fib.iter() {
                    for bit in 0..8 {
                        info.push((byte >> (7 - bit)) & 1);
                    }
                }
            }
            for (b, p) in info.iter_mut().zip(prbs.iter()) {
                *b ^= p;
            }
            let coded = encode(&info);
            assert_eq!(coded.len(), 3096);
            for (&c, &k) in coded.iter().zip(pattern.keep.iter()) {
                if k {
                    code.push(c);
                }
            }
        }
        assert_eq!(code.len(), FIC_BITS);
        code
    }

    /// Modulate a Mode I frame: null symbol, PRS, three FIC OFDM symbols with
    /// differentially encoded DQPSK, then zero MSC symbols up to the frame end.
    fn build_frame(fibs: &[[u8; 32]; 12]) -> Vec<(f32, f32)> {
        let fft = Fft::new(T_U);
        let code = encode_fic(fibs);
        let interleaver = frequency_interleaver();
        let mut frame: Vec<C> = Vec::with_capacity(T_F);
        frame.resize(T_NULL, C::default()); // null symbol

        let mut spec = prs_bins();
        let emit_symbol = |spec: &Vec<C>, frame: &mut Vec<C>| {
            let mut t = spec.clone();
            fft.ifft(&mut t);
            frame.extend_from_slice(&t[T_U - T_G..]);
            frame.extend_from_slice(&t);
        };
        emit_symbol(&spec, &mut frame); // PRS (symbol 0)

        for l in 0..FIC_SYMBOLS {
            let off = l * BITS_PER_SYMBOL;
            let mut next = spec.clone();
            for n in 0..K {
                let bi = code[off + n];
                let bq = code[off + n + K];
                let di = ((bi ^ bq) | (bq << 1)) as u8;
                let phi = std::f32::consts::PI / 4.0 + di as f32 * std::f32::consts::FRAC_PI_2;
                let bin = carrier_bin(interleaver[n]);
                next[bin] = spec[bin] * C::from_polar(1.0, phi);
            }
            spec = next;
            emit_symbol(&spec, &mut frame);
        }
        frame.resize(T_F, C::default());
        frame.into_iter().map(|c| (c.re, c.im)).collect()
    }

    fn test_fibs() -> [[u8; 32]; 12] {
        let eid = 0x1A2B;
        let mut fibs = [[0u8; 32]; 12];
        for f in fibs.iter_mut() {
            *f = make_fib(&[]);
        }
        fibs[0] = make_fib(&[fig0_0(eid), fig0_1(1, 0)]);
        fibs[1] = make_fib(&[fig0_2(0x1234, 1)]);
        fibs[2] = make_fib(&[fig1_0("Test Mux", eid)]);
        fibs[3] = make_fib(&[fig1_1(0x1234, "Test Radio")]);
        fibs[4] = make_fib(&[fig0_2(0x5678, 2), fig1_1(0x5678, "Second Svc")]);
        fibs
    }

    #[test]
    fn mode_i_loopback_recovers_ensemble_and_services() {
        let frame = build_frame(&test_fibs());
        assert_eq!(frame.len(), T_F);
        let out = decode_dab(&frame, SAMPLE_RATE);
        assert_eq!(out.len(), 1, "expected one frame snapshot");
        let f = &out[0];
        assert_eq!(f.ensemble_id, 0x1A2B);
        assert_eq!(f.ensemble, "Test Mux");
        assert!(f.crc_ok);
        assert_eq!(f.fib_total, 12);
        assert_eq!(f.fib_errors, 0);
        assert_eq!(f.services.len(), 2);
        let s1 = f
            .services
            .iter()
            .find(|s| s.service_id == 0x1234)
            .expect("service 0x1234");
        assert_eq!(s1.label, "Test Radio");
        assert_eq!(s1.short_label.as_deref(), Some("Test Rad"));
        assert_eq!(s1.component_id, 1);
        let s2 = f
            .services
            .iter()
            .find(|s| s.service_id == 0x5678)
            .expect("service 0x5678");
        assert_eq!(s2.label, "Second Svc");
        assert_eq!(s2.component_id, 2);
        assert!(f.time_s.abs() < 1e-6);
    }

    #[test]
    fn streaming_push_chunks_and_deduplicates_identical_frames() {
        let frame = build_frame(&test_fibs());
        let mut dec = DabDecoder::new(SAMPLE_RATE);
        let mut got = Vec::new();
        for chunk in frame.chunks(1000) {
            got.extend(dec.push(chunk));
        }
        assert_eq!(got.len(), 1, "new info emitted once");
        assert_eq!(got[0].ensemble, "Test Mux");
        assert_eq!(got[0].services.len(), 2);
        // A repeated identical frame brings no new information.
        let mut more = Vec::new();
        for chunk in frame.chunks(4096) {
            more.extend(dec.push(chunk));
        }
        assert!(more.is_empty(), "identical repeat should not re-emit");
    }

    #[test]
    fn diagnostics_expose_dqpsk_constellation_and_fib_crc() {
        let frame = build_frame(&test_fibs());
        let mut dec = DabDecoder::new(SAMPLE_RATE);
        let out = dec.push(&frame);
        assert!(!out.is_empty());
        let diag = dec.diagnostics();
        assert!(diag.synced);
        assert_eq!(diag.ensemble_id, 0x1A2B);
        assert_eq!(diag.ensemble, "Test Mux");
        assert_eq!(diag.services, 2);
        assert_eq!(diag.fib_frames, 1);
        assert_eq!(diag.fibs_checked, 12);
        assert_eq!(diag.fibs_failed, 0);
        assert!(diag.last_crc_ok);
        assert!(diag.rho > 0.5, "rho {}", diag.rho);
        assert!(diag.mer_db > 30.0, "mer {}", diag.mer_db);
        assert!(
            diag.freq_offset_hz.abs() < 2.0,
            "cfo {}",
            diag.freq_offset_hz
        );
        assert!(
            diag.constellation_points.len() >= 100,
            "points {}",
            diag.constellation_points.len()
        );
        for &(x, y) in &diag.constellation_points {
            assert!(
                (x.abs() - DQPSK_IDEAL).abs() < 0.25 && (y.abs() - DQPSK_IDEAL).abs() < 0.25,
                "unexpected DQPSK point ({x}, {y})"
            );
        }
    }

    #[test]
    fn fig0_17_programme_type_ignores_reserved_bits() {
        let mut st = FigState::default();
        for sid in [0x1234u32, 0x5678] {
            st.services.insert(
                sid,
                ServiceState {
                    sid,
                    ..Default::default()
                },
            );
        }
        // Two 4-byte entries (EN 300 401 figure 41): SId, S/D, then
        // Rfa1/Rfu1/Rfa2/Rfu2, and the 5-bit international PTy code in
        // the low bits of the final byte.
        let d = [
            0x12, 0x34, 0x7F, 0xEA, // S/D=0, Rfa1/Rfu1/Rfa2 set, Rfu2=1, PTy=0x0A
            0x56, 0x78, 0xFF, 0xF5, // S/D=1, reserved bits set, PTy=0x15
        ];
        st.fig0_17(&d);
        assert_eq!(st.services[&0x1234].pty, Some(0x0A));
        assert_eq!(st.services[&0x5678].pty, Some(0x15));

        // Also dispatch through the FIG 0 header and FIB framing: C/N, OE and
        // P/D are Rfu for extension 17 (set here to verify they are ignored),
        // extension 17 is the low 5 bits, data length is 1 flag + 4 entry.
        st.services.get_mut(&0x1234).unwrap().pty = None;
        let fig = vec![0x05, 0xF1, 0x12, 0x34, 0x7F, 0xEA];
        let fib = make_fib(&[fig]);
        st.parse_fib(&fib);
        assert_eq!(st.services[&0x1234].pty, Some(0x0A));
    }

    #[test]
    fn second_frame_brings_label_update() {
        let mut fibs1 = [[0u8; 32]; 12];
        for f in fibs1.iter_mut() {
            *f = make_fib(&[]);
        }
        fibs1[0] = make_fib(&[fig0_0(0x1A2B), fig0_1(1, 0), fig0_2(0x1234, 1)]);
        fibs1[1] = make_fib(&[fig1_0("Test Mux", 0x1A2B)]);
        let mut fibs2 = fibs1;
        fibs2[2] = make_fib(&[fig1_1(0x1234, "Test Radio")]);
        let mut stream = build_frame(&fibs1);
        stream.extend(build_frame(&fibs2));
        let out = decode_dab(&stream, SAMPLE_RATE);
        assert_eq!(out.len(), 2, "first info, then label update");
        assert_eq!(out[0].ensemble, "Test Mux");
        assert_eq!(out[0].services[0].label, "");
        assert_eq!(out[1].services[0].label, "Test Radio");
        assert!((out[1].time_s - 0.096).abs() < 1e-6);
    }

    #[test]
    fn resampling_from_4_096_ms_recovers_frame() {
        // Upsample the 2.048 MS/s synthetic frame 2x by linear interpolation
        // to emulate an SDR feeding 4.096 MS/s; the decoder resamples back.
        let frame = build_frame(&test_fibs());
        let mut hi = Vec::with_capacity(frame.len() * 2);
        for w in frame.windows(2) {
            hi.push(w[0]);
            hi.push(((w[0].0 + w[1].0) * 0.5, (w[0].1 + w[1].1) * 0.5));
        }
        let out = decode_dab(&hi, 4_096_000.0);
        assert!(!out.is_empty());
        assert_eq!(out[0].ensemble, "Test Mux");
        assert_eq!(out[0].ensemble_id, 0x1A2B);
        assert!(
            out[0]
                .services
                .iter()
                .any(|s| s.service_id == 0x1234 && s.label == "Test Radio")
        );
    }
    #[test]
    fn puncture_words_match_table_13() {
        assert_eq!(puncture_word(0), 0x8888_8888);
        assert_eq!(puncture_word(1), 0xC888_8888);
        assert_eq!(puncture_word(2), 0xC888_C888);
        assert_eq!(puncture_word(8), 0xCCCC_CCCC);
        assert_eq!(puncture_word(15), 0xEEEE_EEEC);
        assert_eq!(puncture_word(16), 0xEEEE_EEEE);
        assert_eq!(puncture_word(24), 0xFFFF_FFFF);
    }

    #[test]
    fn every_short_form_profile_matches_its_cu_size() {
        for (index, p) in SHORT_PROFILES.iter().enumerate() {
            let profile = ProtectionProfile::Uep {
                bitrate: p.bitrate,
                level: p.level,
            };
            let (keep, info_bits, padding) = build_fec_pattern(profile, p.size)
                .unwrap_or_else(|| panic!("profile index {index} failed to build"));
            assert_eq!(info_bits, p.bitrate as usize * 24);
            assert_eq!(keep.len(), 4 * (info_bits + 6));
            assert_eq!(
                keep.iter().filter(|&&k| k).count() + padding,
                p.size as usize * 64
            );
        }
    }

    #[test]
    fn eep_profiles_match_their_cu_size() {
        // Set A: bitrates in multiples of 8 kbit/s; CUs from table 9.
        for n in 1..=16usize {
            let bitrate = (8 * n) as u16;
            for level in 1..=4u8 {
                let cus_per_n = match level {
                    1 => 12,
                    2 => 8,
                    3 => 6,
                    _ => 4,
                };
                let size = (cus_per_n * n) as u16;
                let profile = ProtectionProfile::Eep {
                    set_a: true,
                    bitrate,
                    level,
                };
                let (keep, info_bits, padding) = build_fec_pattern(profile, size)
                    .unwrap_or_else(|| panic!("EEP A {bitrate} kbps P{level}"));
                assert_eq!(info_bits, bitrate as usize * 24);
                assert_eq!(
                    keep.iter().filter(|&&k| k).count() + padding,
                    size as usize * 64
                );
            }
        }
        // Set B: bitrates in multiples of 32 kbit/s; CUs from table 10.
        for n in 1..=6usize {
            let bitrate = (32 * n) as u16;
            for level in 1..=4u8 {
                let cus_per_n = match level {
                    1 => 27,
                    2 => 21,
                    3 => 18,
                    _ => 15,
                };
                let size = (cus_per_n * n) as u16;
                let profile = ProtectionProfile::Eep {
                    set_a: false,
                    bitrate,
                    level,
                };
                let (keep, info_bits, padding) = build_fec_pattern(profile, size)
                    .unwrap_or_else(|| panic!("EEP B {bitrate} kbps P{level}"));
                assert_eq!(info_bits, bitrate as usize * 24);
                assert_eq!(
                    keep.iter().filter(|&&k| k).count() + padding,
                    size as usize * 64
                );
            }
        }
    }

    #[test]
    fn frequency_offset_frame_recovers_ensemble() {
        // A DAB signal tuned 2.35 kHz off the channel centre (integer plus
        // fractional bin offset) must still decode: the decoder removes both
        // the integer carrier shift and the cyclic-prefix-derived fraction,
        // rather than requiring exact centre tuning.
        let frame = build_frame(&test_fibs());
        let shifted: Vec<(f32, f32)> = frame
            .iter()
            .enumerate()
            .map(|(n, &(re, im))| {
                let ph = TAU * 2_350.0 * n as f32 / SAMPLE_RATE as f32;
                let (s, c) = (ph.sin(), ph.cos());
                (re * c - im * s, re * s + im * c)
            })
            .collect();
        let out = decode_dab(&shifted, SAMPLE_RATE);
        assert_eq!(out.len(), 1, "expected ensemble info at +2.35 kHz offset");
        assert_eq!(out[0].ensemble_id, 0x1A2B);
        assert_eq!(out[0].ensemble, "Test Mux");
        assert!(out[0].crc_ok);
    }

    #[test]
    fn repeated_fib_failures_drop_lock_for_reacquisition() {
        let mut dec = DabDecoder::new(SAMPLE_RATE);
        dec.synced = true;
        for _ in 0..7 {
            assert!(!dec.note_fib_health(4, 4));
            assert!(dec.synced);
        }
        // Intermittent good frames keep the lock alive.
        assert!(!dec.note_fib_health(4, 1));
        for _ in 0..7 {
            assert!(!dec.note_fib_health(0, 0));
            assert!(dec.synced);
        }
        assert!(dec.note_fib_health(4, 4));
        assert!(!dec.synced);
        assert_eq!(dec.fib_fail_streak, 0);
    }
}
