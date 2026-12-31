//! FreeDV 700D OFDM/LDPC receiver.
//!
//! This is a self-contained Rust port of the FreeDV 700D receive path from
//! Codec 2 1.2.0 (`ofdm.c`, `ofdm_mode.c`, `freedv_700.c`, `interldpc.c`,
//! `gp_interleaver.c`, `mpdecode_core.c`, `phi0.c`, and the `HRA_112_112`
//! LDPC code).
//!
//! SPDX-License-Identifier: LGPL-2.1-or-later
//!
//! Portions are derived from Codec 2 (<https://github.com/drowe67/codec2>),
//! Copyright (C) 2017-2022 David Rowe, Steve Sampson, Matthew C. Valenti,
//! Rohit Iyer Seshadri and contributors, licensed under the GNU Lesser
//! General Public License version 2.1 or (at your option) any later version.
//! This module is distributed under the same LGPL-2.1-or-later terms.
//!
//! The 700D waveform uses an 8000 Hz OFDM modem (17 carriers, 8 symbols per
//! modem frame, 18 ms symbols with a 2 ms cyclic prefix).  Each 1280-sample
//! (160 ms) modem frame carries 238 QPSK bits: 10 unique-word bits (all zero
//! for 700D), 224 coded bits from the rate-1/2 `HRA_112_112` LDPC code, and
//! 4 unprotected text bits.  The 112 decoded payload bits are four 28-bit
//! Codec 2 700C frames.

use std::collections::VecDeque;

/// Audio/modem sample rate (Hz).  Unlike 700C, 700D runs natively at 8 kHz.
pub const SAMPLE_RATE: f64 = 8000.0;
const FS: f32 = 8000.0;
const TS: f32 = 0.018;
const RS: f32 = 1.0 / TS;
const TX_CENTRE: f32 = 1500.0;
const RX_CENTRE: f32 = 1500.0;

/// Number of OFDM carriers (excluding the two edge pilots).
pub const NC: usize = 17;
/// Symbols per modem frame (one pilot symbol plus seven data symbols).
pub const NS: usize = 8;
/// Number of useful samples per OFDM symbol (FFT size).
pub const M: usize = 144;
/// Cyclic-prefix length in samples.
pub const NCP: usize = 16;
/// Samples per OFDM symbol including cyclic prefix.
pub const SAMPLES_PER_SYMBOL: usize = M + NCP;
/// Samples per 700D modem frame (160 ms at 8 kHz).
pub const SAMPLES_PER_FRAME: usize = NS * SAMPLES_PER_SYMBOL;
/// Total modem-frame bits: (NS - 1) * NC * 2.
pub const BITS_PER_FRAME: usize = 238;
/// Unique-word bits per modem frame.
pub const UW_BITS: usize = 10;
/// Unprotected text bits per modem frame.
pub const TXT_BITS: usize = 4;
/// LDPC payload data bits per modem frame.
pub const PAYLOAD_BITS: usize = 112;
/// LDPC codeword bits per modem frame (including parity bits).
pub const CODED_BITS: usize = 224;
/// Number of LDPC parity bits in `HRA_112_112`.
pub const PARITY_BITS: usize = 112;
/// Number of Codec 2 700C frames carried in one 700D modem frame.
pub const CODEC_FRAMES: usize = 4;
/// Bits per Codec 2 700C frame.
pub const CODEC_FRAME_BITS: usize = 28;
/// Payload bits packed into `payload_bytes`.
pub const PAYLOAD_BYTES: usize = PAYLOAD_BITS / 8;
/// Payload QPSK symbols per modem frame.
const PAYLOAD_SYMBOLS: usize = CODED_BITS / 2;
/// QPSK symbols in a complete modem frame (including UW and text symbols).
const MODEM_SYMBOLS_PER_FRAME: usize = BITS_PER_FRAME / 2;
const ROWS_PER_FRAME: usize = BITS_PER_FRAME / (NC * 2);
const NRXBUF: usize = 3 * SAMPLES_PER_FRAME + 3 * SAMPLES_PER_SYMBOL;
const NRXBUFS_MIN: usize = NRXBUF;
const FTWINDOWWIDTH: usize = 32;
const TIMING_MX_THRESH: f32 = 0.30;
const FOFF_EST_GAIN: f32 = 0.1;
const LDPC_MAX_ITER: usize = 100;
const INTERLEAVER_B: usize = 71;
const TAU_F64: f64 = 2.0 * std::f64::consts::PI;

const PILOT_VALUES: [i8; 64] = [
    -1, -1, 1, 1, -1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1,
    1, 1, 1, 1, -1, 1, -1, 1,
];

#[derive(Clone, Copy, Debug, Default)]
struct C {
    re: f32,
    im: f32,
}

impl C {
    const ZERO: C = C { re: 0.0, im: 0.0 };
    const fn new(re: f32, im: f32) -> C {
        C { re, im }
    }
    fn conj(self) -> C {
        C::new(self.re, -self.im)
    }
    fn abs(self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
    fn arg(self) -> f32 {
        self.im.atan2(self.re)
    }
}

fn cmul(a: C, b: C) -> C {
    C::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn cadd(a: C, b: C) -> C {
    C::new(a.re + b.re, a.im + b.im)
}

fn cscale(a: C, s: f32) -> C {
    C::new(a.re * s, a.im * s)
}

/// `cosf(angle) + i*sinf(angle)` as in Codec 2's `cmplx()` macro.
fn cmplx(angle: f32) -> C {
    C::new(angle.cos(), angle.sin())
}

/// `cosf(angle) - i*sinf(angle)` as in Codec 2's `cmplxconj()` macro.
fn cmplx_conj(angle: f32) -> C {
    C::new(angle.cos(), -angle.sin())
}

fn qpsk_constellation(index: usize) -> C {
    match index & 3 {
        0 => C::new(1.0, 0.0),
        1 => C::new(0.0, 1.0),
        2 => C::new(0.0, -1.0),
        _ => C::new(-1.0, 0.0),
    }
}

/// QPSK modulation matching `qpsk_mod(bits)`: index = (bits[1] << 1) | bits[0].
fn qpsk_mod(bits: [u8; 2]) -> C {
    qpsk_constellation(((bits[1] & 1) as usize) << 1 | (bits[0] & 1) as usize)
}

/// QPSK hard demapping matching `qpsk_demod()`: returns `(bit0, bit1)`.
fn qpsk_demod(symbol: C) -> (u8, u8) {
    let rot45 = (std::f64::consts::PI / 4.0) as f32;
    let rotate = cmul(symbol, cmplx(rot45));
    ((rotate.re <= 0.0) as u8, (rotate.im <= 0.0) as u8)
}

/// Codec 2's optimised inverse DFT (IDFT) for one OFDM symbol.
fn idft(vector: &[C; NC + 2], tx_nlower: f32, doc: f32, inv_m: f32) -> [C; M] {
    let mut result = [C::ZERO; M];
    let mut sum = C::ZERO;
    for v in vector.iter() {
        sum = cadd(sum, *v);
    }
    result[0] = cscale(sum, inv_m);
    for row in 1..M {
        let c0 = cmplx(tx_nlower * doc * row as f32);
        let delta = cmplx(doc * row as f32);
        let mut c = c0;
        let mut acc = C::ZERO;
        for col in 0..(NC + 2) {
            acc = cadd(acc, cmul(vector[col], c));
            c = cmul(c, delta);
        }
        result[row] = cscale(acc, inv_m);
    }
    result
}

/// Codec 2's optimised DFT for one OFDM symbol.
fn dft(vector: &[C; M], rx_nlower: f32, doc: f32) -> [C; NC + 2] {
    let mut result = [C::ZERO; NC + 2];
    for col in 0..(NC + 2) {
        let tval = (rx_nlower + col as f32) * doc;
        let c0 = cmplx_conj(tval);
        let mut c = c0;
        let mut acc = vector[0];
        for row in 1..M {
            acc = cadd(acc, cmul(vector[row], c));
            c = cmul(c, c0);
        }
        result[col] = acc;
    }
    result
}

fn complex_dot(left: &[C], right: &[C]) -> C {
    let mut acc = C::ZERO;
    for (a, b) in left.iter().zip(right.iter()) {
        acc = cadd(acc, cmul(*a, *b));
    }
    acc
}

fn vector_sum(v: &[C]) -> C {
    let mut acc = C::ZERO;
    for x in v.iter() {
        acc = cadd(acc, *x);
    }
    acc
}

fn ofdm_wval(j: usize) -> C {
    let w = (TAU_F64 * 40.0 / FS as f64) as f32;
    let angle = w * j as f32;
    C::new(angle.cos(), -angle.sin())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Search,
    Trial,
    Synced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncMode {
    AutoSync,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhaseEstBandwidth {
    LowBw,
    HighBw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhaseEstBandwidthMode {
    Auto,
    LockedHigh,
}

struct OfdmRx {
    rxbuf: Vec<C>,
    pilots: [C; NC + 2],
    pilot_samples: [C; SAMPLES_PER_SYMBOL],
    rx_sym: [[C; NC + 2]; NS + 3],
    rx_np: [C; MODEM_SYMBOLS_PER_FRAME],
    rx_amp: [f32; MODEM_SYMBOLS_PER_FRAME],
    rx_uw: [u8; UW_BITS],

    #[cfg_attr(not(test), allow(dead_code))]
    tx_nlower: f32,
    rx_nlower: f32,
    doc: f32,
    #[cfg_attr(not(test), allow(dead_code))]
    inv_m: f32,
    timing_norm: f32,

    sync_state: State,
    last_sync_state: State,
    sync_mode: SyncMode,
    phase_est_bandwidth: PhaseEstBandwidth,
    phase_est_bandwidth_mode: PhaseEstBandwidthMode,
    timing_en: bool,
    foff_est_en: bool,
    phase_est_en: bool,
    dpsk_en: bool,
    amp_est_mode: i32,
    foff_limiter: bool,

    foff_est_gain: f32,
    foff_est_hz: f32,
    coarse_foff_est_hz: f32,
    timing_mx: f32,
    timing_est: i32,
    sample_point: i32,
    timing_valid: bool,
    mean_amp: f32,
    nin: usize,
    uw_errors: i32,
    sync_counter: i32,
    frame_count: i32,
    clock_offset_counter: i32,
    sync_start: bool,
    sync_end: bool,
    uw_ind_sym: [usize; UW_BITS / 2],
    tx_uw: [u8; UW_BITS],
}

impl OfdmRx {
    fn new() -> Self {
        let rs = 1.0_f32 / TS;
        let doc = ((TAU_F64) / ((FS / rs) as f64)) as f32;
        let inv_m = 1.0_f32 / M as f32;
        let tval = (NC as f32) / 2.0;
        let tx_nlower = ((TX_CENTRE / rs) - tval).round() - 1.0;
        let rx_nlower = ((RX_CENTRE / rs) - tval).round() - 1.0;

        let mut pilots = [C::ZERO; NC + 2];
        for (i, p) in pilots.iter_mut().enumerate() {
            *p = C::new(PILOT_VALUES[i] as f32, 0.0);
        }
        // edge_pilots = 1 for 700D, so pilots 0 and NC+1 are retained.

        let temp = idft(&pilots, tx_nlower, doc, inv_m);
        let mut pilot_samples = [C::ZERO; SAMPLES_PER_SYMBOL];
        for i in 0..M {
            pilot_samples[NCP + i] = temp[i];
        }
        let mut acc = 0.0_f32;
        for s in pilot_samples.iter() {
            acc += s.norm_sq();
        }
        let timing_norm = SAMPLES_PER_SYMBOL as f32 * acc;

        let nuwsyms = UW_BITS / 2;
        let mut uw_ind_sym = [0usize; UW_BITS / 2];
        for (i, slot) in uw_ind_sym.iter_mut().enumerate().take(nuwsyms) {
            let val = ((i + 1) * (NC + 1)) / 2;
            *slot = val;
        }

        OfdmRx {
            rxbuf: vec![C::ZERO; NRXBUF],
            pilots,
            pilot_samples,
            rx_sym: [[C::ZERO; NC + 2]; NS + 3],
            rx_np: [C::ZERO; MODEM_SYMBOLS_PER_FRAME],
            rx_amp: [0.0; MODEM_SYMBOLS_PER_FRAME],
            rx_uw: [0; UW_BITS],
            tx_nlower,
            rx_nlower,
            doc,
            inv_m,
            timing_norm,
            sync_state: State::Search,
            last_sync_state: State::Search,
            sync_mode: SyncMode::AutoSync,
            phase_est_bandwidth: PhaseEstBandwidth::HighBw,
            phase_est_bandwidth_mode: PhaseEstBandwidthMode::Auto,
            timing_en: true,
            foff_est_en: true,
            phase_est_en: true,
            dpsk_en: false,
            amp_est_mode: 0,
            foff_limiter: false,
            foff_est_gain: FOFF_EST_GAIN,
            foff_est_hz: 0.0,
            coarse_foff_est_hz: 0.0,
            timing_mx: 0.0,
            timing_est: 0,
            sample_point: 0,
            timing_valid: false,
            mean_amp: 0.0,
            nin: SAMPLES_PER_FRAME,
            uw_errors: 0,
            sync_counter: 0,
            frame_count: 0,
            clock_offset_counter: 0,
            sync_start: false,
            sync_end: false,
            uw_ind_sym,
            tx_uw: [0; UW_BITS],
        }
    }

    fn insert_samples(&mut self, samples: &[f32]) {
        let n = self.nin;
        if n == 0 {
            return;
        }
        self.rxbuf.copy_within(n..NRXBUF, 0);
        let tail = NRXBUF - n;
        for k in 0..n {
            let s = samples.get(k).copied().unwrap_or(0.0);
            self.rxbuf[tail + k] = C::new(s, 0.0);
        }
    }

    fn make_wvec_pilot(&self, fcoarse: i32) -> [C; SAMPLES_PER_SYMBOL] {
        let mut wvec = [C::ZERO; SAMPLES_PER_SYMBOL];
        for j in 0..SAMPLES_PER_SYMBOL {
            wvec[j] = match fcoarse {
                -40 => cmul(ofdm_wval(j), self.pilot_samples[j]).conj(),
                0 => self.pilot_samples[j].conj(),
                40 => cmul(ofdm_wval(j), self.pilot_samples[j].conj()),
                _ => panic!("unsupported coarse frequency offset"),
            };
        }
        wvec
    }

    fn est_timing(&self, work: &[C], fcoarse: i32, step: usize) -> (usize, f32, bool) {
        let total = SAMPLES_PER_FRAME + SAMPLES_PER_SYMBOL;
        if work.len() <= total {
            return (0, 0.0, false);
        }
        let ncorr = work.len() - total;
        let mut acc = 0.0_f32;
        for s in work.iter() {
            acc += s.norm_sq();
        }
        let av_level =
            1.0 / (2.0 * (self.timing_norm * acc / work.len() as f32).sqrt() + 1e-12_f32);
        let wvec_pilot = self.make_wvec_pilot(fcoarse);
        let mut timing_est = 0usize;
        let mut timing_mx = 0.0_f32;
        let mut i = 0usize;
        while i < ncorr {
            let corr_st = complex_dot(&work[i..i + SAMPLES_PER_SYMBOL], &wvec_pilot);
            let corr_en = complex_dot(
                &work[i + SAMPLES_PER_FRAME..i + SAMPLES_PER_FRAME + SAMPLES_PER_SYMBOL],
                &wvec_pilot,
            );
            let corr = (corr_st.abs() + corr_en.abs()) * av_level;
            if corr > timing_mx {
                timing_mx = corr;
                timing_est = i;
            }
            i += step;
        }
        let timing_valid = work[timing_est].abs() > 0.0 && timing_mx > TIMING_MX_THRESH;
        (timing_est, timing_mx, timing_valid)
    }

    fn est_freq_offset_pilot_corr(&self, rx: &[C], timing_est: usize, fcoarse: i32) -> f32 {
        let wvec_pilot = self.make_wvec_pilot(fcoarse);
        let mut foff_est = 0.0_f32;
        let mut cabs_max = 0.0_f32;
        for f in -20..20 {
            let tmp = (TAU_F64 * f as f64 / FS as f64) as f32;
            let delta = cmplx_conj(tmp);
            let mut w = cmplx(0.0);
            let mut corr_st = C::ZERO;
            let mut corr_en = C::ZERO;
            for i in 0..SAMPLES_PER_SYMBOL {
                let csam = cmul(wvec_pilot[i], w);
                let est = timing_est + i;
                corr_st = cadd(corr_st, cmul(rx[est], csam));
                corr_en = cadd(corr_en, cmul(rx[est + SAMPLES_PER_FRAME], csam));
                w = cmul(w, delta);
            }
            let cabs = corr_st.abs() + corr_en.abs();
            if cabs > cabs_max {
                cabs_max = cabs;
                foff_est = f as f32;
            }
        }
        foff_est
    }

    fn sync_search(&mut self) {
        let st = SAMPLES_PER_FRAME + SAMPLES_PER_SYMBOL;
        let en = st + 2 * SAMPLES_PER_FRAME + SAMPLES_PER_SYMBOL;
        let mut fcoarse = 0i32;
        let mut timing_mx = 0.0_f32;
        let mut ct_est = 0usize;
        let mut timing_valid = false;
        for afcoarse in [-40i32, 0, 40] {
            let (act_est, atiming_mx, atiming_valid) = {
                let slice = &self.rxbuf[st..en];
                self.est_timing(slice, afcoarse, 2)
            };
            if atiming_mx > timing_mx {
                ct_est = act_est;
                timing_mx = atiming_mx;
                fcoarse = afcoarse;
                timing_valid = atiming_valid;
            }
        }
        let coarse_foff =
            self.est_freq_offset_pilot_corr(&self.rxbuf[st..en], ct_est, fcoarse) + fcoarse as f32;
        self.coarse_foff_est_hz = coarse_foff;
        self.timing_valid = timing_valid;
        if timing_valid {
            self.nin = ct_est;
            self.sample_point = 0;
            self.timing_est = 0;
            self.foff_est_hz = coarse_foff;
            self.timing_mx = timing_mx;
        } else {
            self.nin = SAMPLES_PER_FRAME;
        }
        self.timing_mx = timing_mx;
    }

    fn demod_core(&mut self) {
        let prev_timing_est = self.timing_est;
        let woff_est = (TAU_F64 * self.foff_est_hz as f64 / FS as f64) as f32;

        if self.timing_en {
            let st =
                160i32 + SAMPLES_PER_FRAME as i32 - (FTWINDOWWIDTH / 2) as i32 + self.timing_est;
            let len = SAMPLES_PER_FRAME - 1 + SAMPLES_PER_SYMBOL + FTWINDOWWIDTH;
            assert!(st >= 0 && st as usize + len <= NRXBUF);
            let st = st as usize;
            let mut work = vec![C::ZERO; len];
            for (j, w) in work.iter_mut().enumerate() {
                let i = st + j;
                *w = cmul(self.rxbuf[i], cmplx_conj(woff_est * i as f32));
            }
            let (ft_est, timing_mx, timing_valid) = self.est_timing(&work, 0, 1);
            self.timing_mx = timing_mx;
            self.timing_valid = timing_valid;
            self.timing_est += ft_est as i32 - (FTWINDOWWIDTH / 2) as i32 + 1;
            self.sample_point = (self.timing_est + 4).max(self.sample_point);
            self.sample_point = (self.timing_est + NCP as i32 - 4).min(self.sample_point);
        }

        // Clear rx_sym.
        for row in self.rx_sym.iter_mut() {
            for x in row.iter_mut() {
                *x = C::ZERO;
            }
        }

        let sp = self.sample_point;
        let dft_at = |rxbuf: &[C], start: usize, rx_nlower: f32, doc: f32| -> [C; NC + 2] {
            let mut work = [C::ZERO; M];
            for (k, w) in work.iter_mut().enumerate() {
                let j = start + k;
                *w = cmul(rxbuf[j], cmplx_conj(woff_est * j as f32));
            }
            dft(&work, rx_nlower, doc)
        };

        let rx_nlower = self.rx_nlower;
        let doc = self.doc;

        let prev_start = (SAMPLES_PER_SYMBOL as i32 + 1 + sp) as usize;
        self.rx_sym[0] = dft_at(&self.rxbuf, prev_start, rx_nlower, doc);

        for rr in 0..(NS + 1) {
            let start = (SAMPLES_PER_SYMBOL as i32
                + SAMPLES_PER_FRAME as i32
                + (rr * SAMPLES_PER_SYMBOL) as i32
                + 1
                + sp) as usize;
            self.rx_sym[rr + 1] = dft_at(&self.rxbuf, start, rx_nlower, doc);
        }
        let future_start =
            (SAMPLES_PER_SYMBOL as i32 + (3 * SAMPLES_PER_FRAME) as i32 + 1 + sp) as usize;
        self.rx_sym[NS + 2] = dft_at(&self.rxbuf, future_start, rx_nlower, doc);

        if self.foff_est_en {
            let sum_this = vector_sum(&self.rx_sym[1]);
            let sum_next = vector_sum(&self.rx_sym[NS + 1]);
            let mut freq_err_rect = cmul(sum_this.conj(), sum_next);
            freq_err_rect.re += 1e-6_f32;
            let mut freq_err_hz =
                (freq_err_rect.arg() as f64 * RS as f64 / (TAU_F64 * NS as f64)) as f32;
            if self.foff_limiter {
                freq_err_hz = freq_err_hz.clamp(-1.0, 1.0);
            }
            self.foff_est_hz += self.foff_est_gain * freq_err_hz;
        }

        let mut aphase_est_pilot = [10.0_f32; NC + 2];
        let mut aamp_est_pilot = [0.0_f32; NC + 2];
        for i in 1..(NC + 1) {
            if self.phase_est_bandwidth == PhaseEstBandwidth::LowBw {
                let mut acc = C::ZERO;
                for j in (i - 1)..=(i + 1) {
                    acc = cadd(acc, cmul(self.rx_sym[1][j], self.pilots[j].conj()));
                }
                for j in (i - 1)..=(i + 1) {
                    acc = cadd(acc, cmul(self.rx_sym[NS + 1][j], self.pilots[j].conj()));
                }
                for j in (i - 1)..=(i + 1) {
                    acc = cadd(acc, cmul(self.rx_sym[0][j], self.pilots[j].conj()));
                }
                for j in (i - 1)..=(i + 1) {
                    acc = cadd(acc, cmul(self.rx_sym[NS + 2][j], self.pilots[j].conj()));
                }
                let rect = cscale(acc, 1.0 / 12.0);
                aphase_est_pilot[i] = rect.arg();
                aamp_est_pilot[i] = rect.abs();
            } else {
                let pilot_conj = self.pilots[i].conj();
                let mut rect = cmul(self.rx_sym[1][i], pilot_conj);
                rect = cadd(rect, cmul(self.rx_sym[NS + 1][i], pilot_conj));
                let rect = cscale(rect, 0.5);
                aphase_est_pilot[i] = rect.arg();
                if self.amp_est_mode == 0 {
                    aamp_est_pilot[i] = rect.abs();
                } else {
                    aamp_est_pilot[i] =
                        self.rx_sym[1][i].abs() + self.rx_sym[NS + 1][i].abs() / 2.0;
                }
            }
            // The C code unconditionally overwrites both estimates after the
            // branch.
            // (rect is recomputed here only for the high-BW case requires the
            // same value, already stored above.)
        }

        let mut sum_amp = 0.0_f32;
        let mut _hard_bits = [0u8; BITS_PER_FRAME];
        let mut bit_index = 0usize;
        for rr in 0..ROWS_PER_FRAME {
            for i in 1..(NC + 1) {
                let mut rx_corr = self.rx_sym[rr + 2][i];
                if self.phase_est_en {
                    if self.dpsk_en {
                        let arg = self.rx_sym[rr + 1][i].arg();
                        rx_corr = cmul(rx_corr, cmplx_conj(arg));
                    } else {
                        rx_corr = cmul(rx_corr, cmplx_conj(aphase_est_pilot[i]));
                    }
                }
                let idx = rr * NC + (i - 1);
                self.rx_np[idx] = rx_corr;
                self.rx_amp[idx] = aamp_est_pilot[i];
                sum_amp += aamp_est_pilot[i];
                let (b0, b1) = qpsk_demod(rx_corr);
                _hard_bits[bit_index] = b1;
                _hard_bits[bit_index + 1] = b0;
                bit_index += 2;
            }
        }

        self.mean_amp = 0.9 * self.mean_amp + 0.1 * sum_amp / (ROWS_PER_FRAME * NC) as f32;

        self.nin = SAMPLES_PER_FRAME;
        if self.timing_en {
            self.clock_offset_counter += prev_timing_est - self.timing_est;
            let thresh = (SAMPLES_PER_SYMBOL / 8) as i32;
            let tshift = (SAMPLES_PER_SYMBOL / 4) as i32;
            if self.timing_est > thresh {
                self.nin = SAMPLES_PER_FRAME + tshift as usize;
                self.timing_est -= tshift;
                self.sample_point -= tshift;
            } else if self.timing_est < -thresh {
                self.nin = SAMPLES_PER_FRAME - tshift as usize;
                self.timing_est += tshift;
                self.sample_point += tshift;
            }
        }
        let rxbufst_next = self.nin;
        if rxbufst_next + NRXBUFS_MIN <= NRXBUF {
            self.nin = 0;
        }
    }

    fn extract_uw(&mut self) {
        let nuwsyms = UW_BITS / 2;
        let mut rx_uw = [0u8; UW_BITS];
        let mut u = 0usize;
        for s in 0..MODEM_SYMBOLS_PER_FRAME {
            if u < nuwsyms && s == self.uw_ind_sym[u] {
                let (b0, b1) = qpsk_demod(self.rx_np[s]);
                rx_uw[2 * u] = b1;
                rx_uw[2 * u + 1] = b0;
                u += 1;
            }
        }
        self.rx_uw = rx_uw;
    }

    fn state_machine(&mut self) {
        let rx_uw = self.rx_uw;
        let mut next_state = self.sync_state;
        self.sync_start = false;
        self.sync_end = false;

        if self.sync_state == State::Search && self.timing_valid {
            self.frame_count = 0;
            self.sync_counter = 0;
            self.sync_start = true;
            self.clock_offset_counter = 0;
            next_state = State::Trial;
        }

        if self.sync_state == State::Synced || self.sync_state == State::Trial {
            self.frame_count += 1;
            let mut uw_errors = 0i32;
            for i in 0..UW_BITS {
                uw_errors += (self.tx_uw[i] ^ rx_uw[i]) as i32;
            }
            self.uw_errors = uw_errors;

            if self.sync_state == State::Trial {
                if self.uw_errors > 2 {
                    self.sync_counter += 1;
                    self.frame_count = 0;
                }
                if self.sync_counter == 2 {
                    next_state = State::Search;
                    self.phase_est_bandwidth = PhaseEstBandwidth::HighBw;
                }
                if self.frame_count == 4 {
                    next_state = State::Synced;
                    if self.phase_est_bandwidth_mode != PhaseEstBandwidthMode::LockedHigh {
                        self.phase_est_bandwidth = PhaseEstBandwidth::LowBw;
                    }
                }
            }

            if self.sync_state == State::Synced {
                if self.uw_errors > 2 {
                    self.sync_counter += 1;
                } else {
                    self.sync_counter = 0;
                }
                if self.sync_mode == SyncMode::AutoSync && self.sync_counter > 6 {
                    next_state = State::Search;
                    self.phase_est_bandwidth = PhaseEstBandwidth::HighBw;
                }
            }
        }

        self.last_sync_state = self.sync_state;
        self.sync_state = next_state;
    }
}

// ---------------------------------------------------------------------------
// LDPC code HRA_112_112 (rate 1/2, Raised Accumulator structure with H1=1).
// Transcribed from Codec 2 1.2.0 src/HRA_112_112.c (LGPL-2.1).
// ---------------------------------------------------------------------------

const HRA_112_112_H_ROWS: [u16; 336] = [
    22, 18, 15, 63, 16, 13, 1, 2, 29, 25, 28, 4, 36, 10, 38, 7, 60, 23, 11, 38, 28, 1, 12, 31, 57,
    45, 57, 30, 23, 59, 67, 14, 16, 4, 14, 62, 15, 50, 7, 70, 64, 6, 42, 48, 9, 31, 19, 40, 49, 2,
    25, 3, 41, 49, 36, 9, 29, 39, 31, 5, 17, 1, 29, 25, 11, 21, 18, 2, 8, 22, 39, 15, 8, 22, 13, 3,
    19, 4, 21, 62, 34, 43, 6, 24, 17, 60, 8, 74, 6, 44, 60, 10, 33, 12, 26, 24, 45, 81, 69, 80, 41,
    28, 23, 5, 10, 20, 52, 18, 13, 86, 3, 7, 59, 21, 65, 72, 34, 37, 26, 55, 47, 48, 34, 5, 44, 47,
    68, 96, 82, 111, 61, 74, 30, 17, 55, 98, 81, 66, 89, 35, 74, 82, 91, 51, 55, 51, 30, 89, 61,
    75, 40, 71, 73, 11, 56, 54, 19, 47, 94, 69, 64, 20, 64, 12, 54, 77, 42, 88, 36, 52, 90, 63, 70,
    27, 32, 73, 91, 32, 56, 46, 9, 78, 51, 68, 88, 67, 20, 43, 40, 14, 66, 86, 39, 97, 38, 27, 50,
    84, 54, 92, 61, 46, 67, 24, 58, 35, 58, 37, 98, 85, 73, 84, 48, 35, 57, 16, 26, 37, 65, 32, 72,
    95, 107, 33, 77, 33, 85, 105, 106, 75, 56, 71, 79, 59, 52, 105, 79, 90, 93, 100, 88, 112, 86,
    80, 65, 42, 106, 100, 93, 94, 99, 97, 93, 101, 111, 99, 83, 53, 85, 95, 108, 107, 41, 109, 84,
    78, 104, 101, 69, 110, 98, 103, 80, 83, 77, 71, 76, 78, 87, 102, 104, 95, 96, 83, 87, 50, 110,
    103, 112, 45, 58, 70, 94, 91, 89, 81, 101, 82, 63, 72, 100, 97, 76, 112, 53, 105, 49, 75, 109,
    102, 66, 111, 68, 87, 92, 79, 96, 43, 90, 44, 110, 99, 102, 92, 103, 106, 62, 53, 27, 46, 108,
    104, 107, 108, 109, 76,
];

const HRA_112_112_H_COLS: [u16; 336] = [
    7, 8, 52, 12, 12, 42, 16, 69, 45, 14, 19, 23, 6, 32, 3, 5, 22, 2, 45, 50, 2, 1, 18, 84, 10, 7,
    62, 11, 9, 21, 24, 63, 2, 5, 28, 13, 6, 15, 58, 39, 39, 22, 76, 13, 26, 68, 9, 10, 49, 38, 32,
    11, 34, 44, 8, 7, 25, 67, 1, 17, 19, 36, 4, 41, 3, 26, 31, 15, 45, 40, 8, 4, 41, 20, 6, 53, 1,
    42, 9, 20, 25, 17, 33, 41, 3, 19, 55, 17, 27, 14, 31, 88, 15, 26, 36, 16, 28, 24, 27, 16, 30,
    56, 48, 43, 4, 5, 38, 37, 40, 46, 18, 18, 22, 50, 76, 34, 60, 83, 39, 73, 56, 92, 42, 52, 75,
    35, 37, 33, 61, 67, 47, 75, 66, 70, 29, 92, 51, 95, 84, 21, 57, 28, 46, 66, 93, 11, 94, 55, 96,
    20, 71, 48, 53, 43, 82, 90, 66, 90, 14, 44, 54, 62, 34, 58, 81, 53, 23, 43, 27, 93, 10, 86, 37,
    80, 60, 49, 21, 79, 74, 72, 48, 61, 40, 76, 64, 29, 38, 79, 51, 54, 13, 49, 72, 30, 50, 86, 35,
    80, 61, 56, 36, 59, 65, 91, 25, 47, 58, 59, 78, 47, 32, 24, 44, 86, 64, 57, 12, 23, 109, 107,
    85, 63, 31, 65, 62, 68, 111, 78, 104, 89, 112, 87, 69, 105, 65, 94, 109, 78, 72, 104, 85, 108,
    77, 106, 79, 74, 103, 96, 64, 105, 105, 102, 63, 35, 59, 108, 112, 81, 102, 57, 106, 83, 81,
    77, 101, 55, 94, 96, 97, 106, 46, 101, 83, 85, 71, 107, 104, 87, 33, 67, 103, 95, 30, 91, 89,
    103, 75, 51, 107, 87, 91, 89, 99, 68, 52, 109, 99, 88, 84, 112, 54, 70, 92, 100, 98, 74, 60,
    100, 98, 110, 90, 73, 71, 95, 70, 100, 29, 69, 110, 93, 82, 97, 98, 77, 73, 99, 101, 108, 82,
    102, 111, 110, 111, 97, 88, 80,
];

// phi0 approximation table, transcribed from Codec 2 src/phi0.c (LGPL-2.1).
const PHI0_COARSE: [f32; 10] = [
    0.000116589,
    0.000192223,
    0.000316923,
    0.000522517,
    0.000861485,
    0.001420349,
    0.002341760,
    0.003860913,
    0.006365583,
    0.010495133,
];
const PHI0_FINE: [f32; 64] = [
    0.013903889,
    0.014800644,
    0.015755242,
    0.016771414,
    0.017853133,
    0.019004629,
    0.020230403,
    0.021535250,
    0.022924272,
    0.024402903,
    0.025976926,
    0.027652501,
    0.029436184,
    0.031334956,
    0.033356250,
    0.035507982,
    0.037798579,
    0.040237016,
    0.042832850,
    0.045596260,
    0.048538086,
    0.051669874,
    0.055003924,
    0.058553339,
    0.062332076,
    0.066355011,
    0.070637993,
    0.075197917,
    0.080052790,
    0.085221814,
    0.090725463,
    0.096585578,
    0.102825462,
    0.109469985,
    0.116545700,
    0.124080967,
    0.132106091,
    0.140653466,
    0.149757747,
    0.159456024,
    0.169788027,
    0.180796343,
    0.192526667,
    0.205028078,
    0.218353351,
    0.232559308,
    0.247707218,
    0.263863255,
    0.281099022,
    0.299492155,
    0.319127030,
    0.340095582,
    0.362498271,
    0.386445235,
    0.412057648,
    0.439469363,
    0.468828902,
    0.500301872,
    0.534073947,
    0.570354566,
    0.609381573,
    0.651427083,
    0.696805010,
    0.745880827,
];

#[inline]
fn si16(f: f32) -> i32 {
    (f * 65536.0_f32) as i32
}

/// Port of Codec 2's quantised `phi0()` function.
fn phi0(xf: f32) -> f32 {
    let x = si16(xf);
    if x >= si16(10.0) {
        return 0.0;
    }
    if x >= si16(5.0) {
        let i = 19 - (x >> 15);
        return PHI0_COARSE[i as usize];
    }
    if x >= si16(1.0) {
        let i = 79 - (x >> 12);
        return PHI0_FINE[i as usize];
    }
    if x > si16(0.007812) {
        if x > si16(0.088388) {
            if x > si16(0.250000) {
                if x > si16(0.500000) {
                    if x > si16(0.707107) {
                        return 0.922449644;
                    } else {
                        return 1.241248638;
                    }
                } else if x > si16(0.353553) {
                    return 1.573515241;
                } else {
                    return 1.912825912;
                }
            } else if x > si16(0.125000) {
                if x > si16(0.176777) {
                    return 2.255740095;
                } else {
                    return 2.600476919;
                }
            } else {
                return 2.946130351;
            }
        } else if x > si16(0.022097) {
            if x > si16(0.044194) {
                if x > si16(0.062500) {
                    return 3.292243417;
                } else {
                    return 3.638586634;
                }
            } else if x > si16(0.031250) {
                return 3.985045009;
            } else {
                return 4.331560985;
            }
        } else if x > si16(0.011049) {
            if x > si16(0.015625) {
                return 4.678105767;
            } else {
                return 5.024664952;
            }
        } else {
            return 5.371231340;
        }
    } else if x > si16(0.000691) {
        if x > si16(0.001953) {
            if x > si16(0.003906) {
                if x > si16(0.005524) {
                    return 5.717801329;
                } else {
                    return 6.064373119;
                }
            } else if x > si16(0.002762) {
                return 6.410945809;
            } else {
                return 6.757518949;
            }
        } else if x > si16(0.000977) {
            if x > si16(0.001381) {
                return 7.104092314;
            } else {
                return 7.450665792;
            }
        } else {
            return 7.797239326;
        }
    } else if x > si16(0.000173) {
        if x > si16(0.000345) {
            if x > si16(0.000488) {
                return 8.143812888;
            } else {
                return 8.490386464;
            }
        } else if x > si16(0.000244) {
            return 8.836960047;
        } else {
            return 9.183533634;
        }
    } else if x > si16(0.000086) {
        if x > si16(0.000122) {
            return 9.530107222;
        } else {
            return 9.876680812;
        }
    } else {
        return 10.000000000;
    }
}

const AJIAN: f64 = -0.24904163195436;
const TJIAN: f64 = 2.50681740420944;

fn max_star0(delta1: f32, delta2: f32) -> f32 {
    let diff = (delta2 - delta1) as f64;
    if diff > TJIAN {
        delta2
    } else if diff < -TJIAN {
        delta1
    } else if diff > 0.0 {
        (delta2 as f64 + AJIAN * (diff - TJIAN)) as f32
    } else {
        (delta1 as f64 - AJIAN * (diff + TJIAN)) as f32
    }
}

struct LdpcDecoder {
    c_var: Vec<Vec<usize>>,
    c_var_socket: Vec<Vec<usize>>,
    v_check: Vec<Vec<usize>>,
    v_check_socket: Vec<Vec<usize>>,
    c_msg: Vec<Vec<f32>>,
    v_msg: Vec<Vec<f32>>,
    v_sign: Vec<Vec<u8>>,
}

impl LdpcDecoder {
    fn new() -> Self {
        let mut c_var: Vec<Vec<usize>> = Vec::with_capacity(PARITY_BITS);
        for c in 0..PARITY_BITS {
            let mut vars = Vec::with_capacity(5);
            for j in 0..3 {
                vars.push(HRA_112_112_H_ROWS[c + j * PARITY_BITS] as usize - 1);
            }
            if c == 0 {
                vars.push(PAYLOAD_BITS);
            } else {
                vars.push(PAYLOAD_BITS + c - 1);
                vars.push(PAYLOAD_BITS + c);
            }
            c_var.push(vars);
        }

        let mut v_check: Vec<Vec<usize>> = Vec::with_capacity(CODED_BITS);
        for v in 0..PAYLOAD_BITS {
            let mut checks = Vec::with_capacity(3);
            for j in 0..3 {
                checks.push(HRA_112_112_H_COLS[v + j * PARITY_BITS] as usize - 1);
            }
            v_check.push(checks);
        }
        for v in PAYLOAD_BITS..CODED_BITS {
            if v == CODED_BITS - 1 {
                v_check.push(vec![PARITY_BITS - 1]);
            } else {
                let base = v - PAYLOAD_BITS;
                v_check.push(vec![base, base + 1]);
            }
        }

        let mut c_var_socket: Vec<Vec<usize>> = Vec::with_capacity(PARITY_BITS);
        for c in 0..PARITY_BITS {
            let mut socks = Vec::with_capacity(c_var[c].len());
            for &v in c_var[c].iter() {
                let pos = v_check[v]
                    .iter()
                    .position(|&x| x == c)
                    .expect("HRA_112_112 row/col mismatch");
                socks.push(pos);
            }
            c_var_socket.push(socks);
        }

        let mut v_check_socket: Vec<Vec<usize>> = Vec::with_capacity(CODED_BITS);
        for v in 0..CODED_BITS {
            let mut socks = Vec::with_capacity(v_check[v].len());
            for &c in v_check[v].iter() {
                let pos = c_var[c]
                    .iter()
                    .position(|&x| x == v)
                    .expect("HRA_112_112 col/row mismatch");
                socks.push(pos);
            }
            v_check_socket.push(socks);
        }

        let c_msg = c_var.iter().map(|v| vec![0.0_f32; v.len()]).collect();
        let v_msg = v_check.iter().map(|v| vec![0.0_f32; v.len()]).collect();
        let v_sign = v_check.iter().map(|v| vec![0u8; v.len()]).collect();

        LdpcDecoder {
            c_var,
            c_var_socket,
            v_check,
            v_check_socket,
            c_msg,
            v_msg,
            v_sign,
        }
    }

    /// Sum-product decoder matching `run_ldpc_decoder()`/`SumProduct()` in
    /// Codec 2's `mpdecode_core.c` for HRA_112_112 (H1=1, shift=0, dec_type=0).
    fn decode(&mut self, input: &[f32; CODED_BITS]) -> (usize, usize, [u8; CODED_BITS]) {
        for c in 0..PARITY_BITS {
            for m in self.c_msg[c].iter_mut() {
                *m = 0.0;
            }
        }
        for v in 0..CODED_BITS {
            let val = input[v];
            let msg = phi0(val.abs());
            let sign = if val < 0.0 { 1 } else { 0 };
            for j in 0..self.v_check[v].len() {
                self.v_msg[v][j] = msg;
                self.v_sign[v][j] = sign;
            }
        }

        let mut decoded = [0u8; CODED_BITS];
        let mut result = LDPC_MAX_ITER;
        let mut parity_checks = 0usize;

        for iter in 0..LDPC_MAX_ITER {
            decoded.fill(0);
            let mut ssum = 0usize;

            // update r: check-node messages
            for c in 0..PARITY_BITS {
                let degree = self.c_var[c].len();
                let v0 = self.c_var[c][0];
                let j0 = self.c_var_socket[c][0];
                let mut sign = self.v_sign[v0][j0];
                let mut phi_sum = self.v_msg[v0][j0];
                for i in 1..degree {
                    let v = self.c_var[c][i];
                    let jv = self.c_var_socket[c][i];
                    phi_sum += self.v_msg[v][jv];
                    sign ^= self.v_sign[v][jv];
                }
                if sign == 0 {
                    ssum += 1;
                }
                for i in 0..degree {
                    let v = self.c_var[c][i];
                    let jv = self.c_var_socket[c][i];
                    let val = phi0(phi_sum - self.v_msg[v][jv]);
                    self.c_msg[c][i] = if (sign ^ self.v_sign[v][jv]) != 0 {
                        -val
                    } else {
                        val
                    };
                }
            }

            // update q: variable-node messages and hard decisions
            for v in 0..CODED_BITS {
                let degree = self.v_check[v].len();
                let mut qi = input[v];
                for j in 0..degree {
                    let c = self.v_check[v][j];
                    let kc = self.v_check_socket[v][j];
                    qi += self.c_msg[c][kc];
                }
                if qi < 0.0 {
                    decoded[v] = 1;
                }
                for j in 0..degree {
                    let c = self.v_check[v][j];
                    let kc = self.v_check_socket[v][j];
                    let temp_sum = qi - self.c_msg[c][kc];
                    self.v_msg[v][j] = phi0(temp_sum.abs());
                    self.v_sign[v][j] = if temp_sum > 0.0 { 0 } else { 1 };
                }
            }

            // Codec 2 counts data-bit errors against an all-zero `data`
            // array (the caller's placeholder) and halts early if zero.
            let mut bit_errors = 0usize;
            for b in decoded[..PAYLOAD_BITS].iter() {
                if *b != 0 {
                    bit_errors += 1;
                }
            }
            if bit_errors == 0 {
                result = iter + 1;
                break;
            }
            parity_checks = ssum;
            if ssum == PARITY_BITS {
                result = iter + 1;
                break;
            }
        }
        (result, parity_checks, decoded)
    }
}

/// LDPC encoder matching `encode()` in `mpdecode_core.c`.
fn ldpc_encode(data: &[u8; PAYLOAD_BITS]) -> [u8; CODED_BITS] {
    let mut cw = [0u8; CODED_BITS];
    cw[..PAYLOAD_BITS].copy_from_slice(data);
    let mut prev = 0u32;
    for p in 0..PARITY_BITS {
        let mut par = 0u32;
        for i in 0..3 {
            let ind = HRA_112_112_H_ROWS[p + i * PARITY_BITS] as usize;
            if ind != 0 {
                par += data[ind - 1] as u32;
            }
        }
        let tmp = (par + prev) & 1;
        prev = tmp;
        cw[PAYLOAD_BITS + p] = tmp as u8;
    }
    cw
}

const S_MATRIX: [C; 4] = [
    C { re: 1.0, im: 0.0 },
    C { re: 0.0, im: 1.0 },
    C { re: 0.0, im: -1.0 },
    C { re: -1.0, im: 0.0 },
];

/// Port of `symbols_to_llrs()` (Demod2D + Somap in `mpdecode_core.c`).
fn symbols_to_llrs(rx_syms: &[C], rx_amps: &[f32], esno: f32, mean_amp: f32) -> [f32; CODED_BITS] {
    let mut bit_likelihood = [0.0_f32; CODED_BITS];
    for n in 0..rx_syms.len() {
        let mut num = [-1_000_000.0_f32; 2];
        let mut den = [-1_000_000.0_f32; 2];
        for j in 0..4 {
            let tempsr = rx_amps[n] * S_MATRIX[j].re / mean_amp;
            let tempsi = rx_amps[n] * S_MATRIX[j].im / mean_amp;
            let er = rx_syms[n].re / mean_amp - tempsr;
            let ei = rx_syms[n].im / mean_amp - tempsi;
            let metric = -esno * (er * er + ei * ei);
            let mask0 = 1usize << (2 - 1);
            let mask1 = 1usize << (2 - 1 - 1);
            if j & mask0 != 0 {
                num[0] = max_star0(num[0], metric);
            } else {
                den[0] = max_star0(den[0], metric);
            }
            if j & mask1 != 0 {
                num[1] = max_star0(num[1], metric);
            } else {
                den[1] = max_star0(den[1], metric);
            }
        }
        for k in 0..2 {
            bit_likelihood[2 * n + k] = num[k] - den[k];
        }
    }
    let mut llr = [0.0_f32; CODED_BITS];
    for i in 0..CODED_BITS {
        llr[i] = -bit_likelihood[i];
    }
    llr
}

/// Port of `ofdm_esno_est_calc()` from `ofdm.c`.
fn ofdm_esno_est_calc(rx_sym: &[C]) -> f32 {
    let nsym = rx_sym.len();
    let mut sig_var = 0.0_f32;
    let step = 1.0_f32 / nsym as f32;
    for s in rx_sym.iter() {
        sig_var += s.norm_sq() * step;
    }
    let sig_rms = sig_var.sqrt();
    let mut sum_x = 0.0_f32;
    let mut sum_xx = 0.0_f32;
    let mut n = 0usize;
    for s in rx_sym.iter() {
        if s.abs() > sig_rms {
            let val = if s.re.abs() > s.im.abs() {
                sum_x += s.im;
                s.im
            } else {
                sum_x += s.re;
                s.re
            };
            sum_xx += val * val;
            n += 1;
        }
    }
    let noise_var = if n > 1 {
        (n as f32 * sum_xx - sum_x * sum_x) / (n as f32 * (n as f32 - 1.0))
    } else {
        sig_var
    } * 2.0_f32;
    let esno_db = 10.0_f32 * ((1e-12_f32 + sig_var) / (1e-12_f32 + noise_var)).log10();
    if esno_db.is_nan() { 0.0 } else { esno_db }
}

fn ofdm_snr_from_esno(esno_db: f32) -> f32 {
    let cyclic_power = 10.0_f32 * (((NCP + M) as f32) / M as f32).log10();
    esno_db + 10.0_f32 * ((NC as f32 * RS) / 3000.0_f32).log10() + cyclic_power
}

fn gp_deinterleave<T: Copy>(input: &[T], n: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let j = (INTERLEAVER_B * i) % n;
        out.push(input[j]);
    }
    out
}

/// Decoded FreeDV 700D modem frame.
#[derive(Clone, Debug)]
pub struct FreeDv700dFrame {
    /// True when the modem was in trial or confirmed sync for this frame
    /// (the reference FreeDV `FREEDV_RX_SYNC` flag).
    pub sync: bool,
    /// True during trial sync (`FREEDV_RX_TRIAL_SYNC`); `sync && !trial_sync`
    /// means confirmed sync.
    pub trial_sync: bool,
    /// 112 LDPC-decoded payload bits (0/1, codec frame 0 first).
    pub payload_bits: Vec<u8>,
    /// The same 112 payload bits packed MSB-first into 14 bytes.
    pub payload_bytes: Vec<u8>,
    /// Four unprotected varicode/text bits from the end of the frame.
    pub text_bits: Vec<u8>,
    /// Smoothed 3 kHz-bandwidth-equivalent SNR estimate in dB (reference
    /// `freedv_get_modem_stats()` SNR behaviour).
    pub snr_db: f32,
    /// Unsmooothed Es/No estimate in dB from the phase-corrected symbols.
    pub esno_db: f32,
    /// OFDM timing correlation metric (`timing_mx`).
    pub sync_metric: f32,
    /// Current frequency offset estimate in Hz.
    pub foff_hz: f32,
    /// Number of UW bit errors in this modem frame.
    pub uw_errors: i32,
    /// Number of satisfied LDPC parity checks (0..=112).  Equal to 112 when
    /// the decoded codeword passed all checks.
    pub parity_checks: usize,
    /// LDPC decoder iteration count (1..=100).
    pub ldpc_iterations: usize,
    /// Smoothed pilot amplitude estimate used for LLR scaling.
    pub mean_amp: f32,
}

impl FreeDv700dFrame {
    /// True if the LDPC codeword did not satisfy all parity checks.
    pub fn has_bit_errors(&self) -> bool {
        self.parity_checks != PARITY_BITS
    }

    /// Pack one of the four 28-bit Codec 2 700C frames into the 4-byte form
    /// expected by Codec 2 (MSB-first, low 4 bits of byte 3 zero).
    pub fn codec_frame_bytes(&self, index: usize) -> [u8; 4] {
        let frame = index.min(CODEC_FRAMES - 1);
        let start = frame * CODEC_FRAME_BITS;
        let mut out = [0u8; 4];
        for i in 0..CODEC_FRAME_BITS {
            if self.payload_bits[start + i] != 0 {
                out[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        out
    }
}

/// Streaming FreeDV 700D receiver.
///
/// Feed 8 kHz real audio samples (full-scale ±1.0) to [`process`](Self::process).
/// Incoming audio is buffered internally and consumed in modem-frame chunks
/// matching the reference `freedv_nin()` sample-count protocol, including
/// timing-slip adjustments during acquisition.
pub struct FreeDv700dDemod {
    ofdm: OfdmRx,
    ldpc: LdpcDecoder,
    pending: VecDeque<f32>,
    chunk: Vec<f32>,
    snr_est: f32,
    stats_snr_est: f32,
    sync_flag: bool,
}

impl Default for FreeDv700dDemod {
    fn default() -> Self {
        Self::new()
    }
}

impl FreeDv700dDemod {
    pub fn new() -> Self {
        FreeDv700dDemod {
            ofdm: OfdmRx::new(),
            ldpc: LdpcDecoder::new(),
            pending: VecDeque::new(),
            chunk: Vec::new(),
            snr_est: 0.0,
            stats_snr_est: 0.0,
            sync_flag: false,
        }
    }

    /// Current FreeDV sync flag (true when the last processed modem frame was
    /// demodulated in trial or confirmed sync).
    pub fn is_sync(&self) -> bool {
        self.sync_flag
    }

    /// Alias for [`is_sync`](Self::is_sync).
    pub fn sync(&self) -> bool {
        self.is_sync()
    }

    /// True when the OFDM state machine has reached confirmed sync (not trial).
    pub fn is_synced(&self) -> bool {
        self.ofdm.sync_state == State::Synced
    }

    /// Current smoothed SNR estimate in dB.
    pub fn snr_db(&self) -> f32 {
        self.snr_est
    }

    /// Current frequency offset estimate in Hz.
    pub fn foff_hz(&self) -> f32 {
        self.ofdm.foff_est_hz
    }

    /// Current OFDM timing correlation metric.
    pub fn sync_metric(&self) -> f32 {
        self.ofdm.timing_mx
    }

    /// Number of UW bit errors in the most recent modem frame.
    pub fn uw_errors(&self) -> i32 {
        self.ofdm.uw_errors
    }

    fn step(&mut self, samples: &[f32]) -> Option<FreeDv700dFrame> {
        self.ofdm.insert_samples(samples);
        self.sync_flag = false;
        let mut frame = None;

        if self.ofdm.sync_state == State::Search {
            self.ofdm.sync_search();
            self.snr_est = -5.0;
        } else {
            let trial_sync = self.ofdm.sync_state == State::Trial;
            self.sync_flag = true;
            self.ofdm.demod_core();
            self.ofdm.extract_uw();

            // Disassemble the modem packet: skip UW symbols, collect 112
            // payload symbols, then two text symbols -> 4 text bits.
            let mut payload_syms = [C::ZERO; PAYLOAD_SYMBOLS];
            let mut payload_amps = [0.0_f32; PAYLOAD_SYMBOLS];
            let mut u = 0usize;
            let mut p = 0usize;
            let ntxtsyms = TXT_BITS / 2;
            let nuwsyms = UW_BITS / 2;
            let mut s = 0usize;
            while s < (MODEM_SYMBOLS_PER_FRAME - ntxtsyms) {
                if u < nuwsyms && s == self.ofdm.uw_ind_sym[u] {
                    u += 1;
                } else {
                    payload_syms[p] = self.ofdm.rx_np[s];
                    payload_amps[p] = self.ofdm.rx_amp[s];
                    p += 1;
                }
                s += 1;
            }
            let mut text_bits = [0u8; TXT_BITS];
            let mut t = 0usize;
            while s < MODEM_SYMBOLS_PER_FRAME {
                let (b0, b1) = qpsk_demod(self.ofdm.rx_np[s]);
                text_bits[t] = b1;
                text_bits[t + 1] = b0;
                t += 2;
                s += 1;
            }

            let syms_de = gp_deinterleave(&payload_syms, PAYLOAD_SYMBOLS);
            let amps_de = gp_deinterleave(&payload_amps, PAYLOAD_SYMBOLS);
            let mut sym_arr = [C::ZERO; PAYLOAD_SYMBOLS];
            let mut amp_arr = [0.0_f32; PAYLOAD_SYMBOLS];
            sym_arr.copy_from_slice(&syms_de);
            amp_arr.copy_from_slice(&amps_de);

            let llr = symbols_to_llrs(&sym_arr, &amp_arr, 3.0_f32, self.ofdm.mean_amp);
            let (iterations, parity_checks, codeword) = self.ldpc.decode(&llr);
            let payload_bits = codeword[..PAYLOAD_BITS].to_vec();
            let mut payload_bytes = vec![0u8; PAYLOAD_BYTES];
            for (i, &b) in payload_bits.iter().enumerate() {
                if b != 0 {
                    payload_bytes[i / 8] |= 1 << (7 - (i % 8));
                }
            }

            let esno_db = ofdm_esno_est_calc(&self.ofdm.rx_np);
            let snr3k = ofdm_snr_from_esno(esno_db);
            if snr3k > self.stats_snr_est {
                self.stats_snr_est = snr3k;
            } else {
                self.stats_snr_est = 0.9 * self.stats_snr_est + 0.1 * snr3k;
            }
            self.snr_est = self.stats_snr_est;

            frame = Some(FreeDv700dFrame {
                sync: true,
                trial_sync,
                payload_bits,
                payload_bytes,
                text_bits: text_bits.to_vec(),
                snr_db: self.snr_est,
                esno_db,
                sync_metric: self.ofdm.timing_mx,
                foff_hz: self.ofdm.foff_est_hz,
                uw_errors: self.ofdm.uw_errors,
                parity_checks,
                ldpc_iterations: iterations,
                mean_amp: self.ofdm.mean_amp,
            });
        }

        self.ofdm.state_machine();
        frame
    }

    /// Feed 8 kHz real audio samples, returning completed modem frames.
    ///
    /// Frames are emitted only when the OFDM modem is in trial or confirmed
    /// sync (the reference FreeDV 700D API only produces payload bits in those
    /// states).  Samples may be supplied in arbitrary chunk sizes.
    pub fn process(&mut self, samples_8k: &[f32]) -> Vec<FreeDv700dFrame> {
        self.pending.extend(samples_8k.iter().copied());
        let mut out = Vec::new();
        loop {
            if self.ofdm.nin == 0 {
                // Reference behaviour for a zero-sample advance: process the
                // already-buffered samples without consuming new input.
                if let Some(f) = self.step(&[]) {
                    out.push(f);
                }
                if self.ofdm.nin == 0 {
                    break;
                }
                continue;
            }
            if self.pending.len() < self.ofdm.nin {
                break;
            }
            let n = self.ofdm.nin;
            let mut chunk = std::mem::take(&mut self.chunk);
            chunk.clear();
            chunk.extend(self.pending.drain(..n));
            let result = self.step(&chunk);
            self.chunk = chunk;
            if let Some(f) = result {
                out.push(f);
            }
        }
        out
    }
}

/// Reference-modulator helper used only by tests: OFDM modulate one
/// 119-symbol modem frame into complex samples.
fn tx_modulate_frame(ofdm: &OfdmRx, packet_syms: &[C; MODEM_SYMBOLS_PER_FRAME]) -> Vec<C> {
    let mut frame = [[C::ZERO; NC + 2]; NS];
    // Row 0 is pilots; rows 1..NS carry NC data symbols each.
    for r in 0..NS {
        if r == 0 {
            frame[r] = ofdm.pilots;
        } else {
            for j in 1..(NC + 1) {
                frame[r][j] = packet_syms[(r - 1) * NC + (j - 1)];
            }
        }
    }
    let mut out = Vec::with_capacity(SAMPLES_PER_FRAME);
    for r in 0..NS {
        let sym = idft(&frame[r], ofdm.tx_nlower, ofdm.doc, ofdm.inv_m);
        for k in 0..NCP {
            out.push(sym[M - NCP + k]);
        }
        for k in 0..M {
            out.push(sym[k]);
        }
    }
    out
}

fn tx_frame_from_bits(
    ofdm: &OfdmRx,
    payload: &[u8; PAYLOAD_BITS],
    text: &[u8; TXT_BITS],
) -> Vec<C> {
    let cw = ldpc_encode(payload);
    let mut payload_syms = [C::ZERO; PAYLOAD_SYMBOLS];
    for i in 0..PAYLOAD_SYMBOLS {
        let dibit = [cw[2 * i + 1] & 1, cw[2 * i] & 1];
        payload_syms[i] = qpsk_mod(dibit);
    }
    // gp_interleave_comp: inter[b*i % N] = payload_syms[i]
    let mut inter = [C::ZERO; PAYLOAD_SYMBOLS];
    for i in 0..PAYLOAD_SYMBOLS {
        let j = (INTERLEAVER_B * i) % PAYLOAD_SYMBOLS;
        inter[j] = payload_syms[i];
    }
    let mut packet = [C::ZERO; MODEM_SYMBOLS_PER_FRAME];
    let nuwsyms = UW_BITS / 2;
    let ntxtsyms = TXT_BITS / 2;
    let tx_uw = [0u8; UW_BITS];
    let mut uw_syms = [C::ZERO; 5];
    for s in 0..nuwsyms {
        let dibit = [tx_uw[2 * s + 1] & 1, tx_uw[2 * s] & 1];
        uw_syms[s] = qpsk_mod(dibit);
    }
    let mut u = 0usize;
    let mut p = 0usize;
    let mut s = 0usize;
    while s < (MODEM_SYMBOLS_PER_FRAME - ntxtsyms) {
        if u < nuwsyms && s == ofdm.uw_ind_sym[u] {
            packet[s] = uw_syms[u];
            u += 1;
        } else {
            packet[s] = inter[p];
            p += 1;
        }
        s += 1;
    }
    let mut t = 0usize;
    while s < MODEM_SYMBOLS_PER_FRAME {
        let dibit = [text[t + 1] & 1, text[t] & 1];
        packet[s] = qpsk_mod(dibit);
        t += 2;
        s += 1;
    }
    tx_modulate_frame(ofdm, &packet)
}

/// FreeDV 700D OFDM/LDPC transmitter producing 8 kHz real audio.
///
/// Each call encodes one 112-bit payload (four Codec 2 700C frames) plus four
/// unprotected text bits into a 700D modem frame (160 ms, 1280 samples) using
/// the same `HRA_112_112` LDPC code, interleaver and OFDM waveform as the
/// receiver.  Output is peak-normalized per frame to 0.5.
pub struct FreeDv700dModulator {
    ofdm: OfdmRx,
}

impl Default for FreeDv700dModulator {
    fn default() -> Self {
        Self::new()
    }
}

impl FreeDv700dModulator {
    pub fn new() -> Self {
        Self {
            ofdm: OfdmRx::new(),
        }
    }

    /// Modulate one 112-bit payload and four text bits into 1280 real 8 kHz
    /// samples.
    pub fn modulate_frame(
        &self,
        payload_bits: &[u8; PAYLOAD_BITS],
        text_bits: &[u8; TXT_BITS],
    ) -> Vec<f32> {
        let c = tx_frame_from_bits(&self.ofdm, payload_bits, text_bits);
        let peak = c
            .iter()
            .map(|x| x.re.abs())
            .fold(0.0_f32, f32::max)
            .max(1e-12);
        let scale = 0.5 / peak;
        c.iter().map(|x| x.re * scale).collect()
    }

    /// Modulate four packed 28-bit Codec 2 700C frames (4 bytes each, MSB
    /// first, as returned by [`FreeDv700dFrame::codec_frame_bytes`]) and four
    /// text bits into 1280 real 8 kHz samples.
    pub fn modulate_codec_frames(
        &self,
        frames: &[[u8; 4]; CODEC_FRAMES],
        text_bits: &[u8; TXT_BITS],
    ) -> Vec<f32> {
        let mut payload = [0u8; PAYLOAD_BITS];
        for (f, bytes) in frames.iter().enumerate() {
            for i in 0..CODEC_FRAME_BITS {
                payload[f * CODEC_FRAME_BITS + i] = (bytes[i / 8] >> (7 - (i % 8))) & 1;
            }
        }
        self.modulate_frame(&payload, text_bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_LLR_INPUT: [f32; CODED_BITS] = [
        -3.7496794787890972,
        14.372112019392226,
        -7.564045272930236,
        6.942606345515966,
        5.31036448887133,
        -6.920355050125227,
        8.429657577865378,
        13.495087143587781,
        18.111520666852243,
        -9.912574862351091,
        10.601298534930972,
        -10.468591112149715,
        -9.075732943772048,
        -14.471433733514324,
        5.204882057285264,
        -11.353785810284556,
        -9.451100828449642,
        -9.525521997948402,
        -2.0499245561876696,
        -9.873964645938875,
        22.03442141444015,
        -9.974556644983988,
        -8.427671165594623,
        -4.981196211647631,
        -13.018434575859896,
        -5.335853533462729,
        -5.670429493778965,
        14.243964608060018,
        -11.417925510314507,
        9.133265737146788,
        -14.380214782394296,
        14.090409878618974,
        6.560227827999827,
        15.53025696352436,
        -9.175277176590662,
        -11.384503450560766,
        12.240329442222599,
        -12.640059450058276,
        -11.824715154614376,
        -13.487656131954735,
        15.38073452845444,
        -13.81629492456653,
        6.346111445064445,
        -2.519244513097756,
        -11.916088712873863,
        5.436072287664252,
        0.03803154722314738,
        -12.367220238860654,
        -2.747864039796549,
        -14.92050878224929,
        16.487336720060863,
        -13.290002442259247,
        19.142698450560925,
        -0.3944306058329611,
        11.723442316413736,
        -3.6131702833965047,
        -4.619648710381702,
        -11.794290650694531,
        -14.342351103186955,
        2.8079943208330334,
        -15.290175151123936,
        9.080174055851241,
        10.184385069676226,
        8.400722260237572,
        9.350469010871294,
        -14.223531676384166,
        11.752768386971752,
        11.36995822251677,
        -15.285021241405444,
        -13.070613695054403,
        -11.869191325617697,
        4.31917508455634,
        2.083693340458279,
        -16.363829786416495,
        -5.7778094839806595,
        11.06389861779129,
        13.285433846434705,
        9.255239641884902,
        -11.065999403824057,
        -10.167040394420443,
        -7.0107225044503565,
        2.3886881673282474,
        5.001448478730693,
        -9.246408385331428,
        -12.043309174487364,
        -11.638411967211738,
        -16.30281549792291,
        13.347129717938067,
        -4.139025998612523,
        0.7947480277507295,
        11.53862074479676,
        -7.441070661992603,
        14.572449028311253,
        12.39274791923117,
        -3.302789074637929,
        -9.843109681373669,
        11.5826574873694,
        -7.85736442083219,
        -7.378072196918844,
        -7.400626026517221,
        -8.393799498093433,
        -6.6804071011469555,
        19.656301355404196,
        1.1084340389939762,
        3.6028635453146465,
        -4.540949514090056,
        7.383145985457898,
        -5.590599987444566,
        -13.852328482738232,
        8.999921064498304,
        8.474237528249231,
        16.989947243749878,
        7.559003516561017,
        -6.154674423116183,
        4.1119120658251855,
        12.351217703790844,
        11.070972687846792,
        11.182587746846833,
        -4.9345619923565645,
        9.005489237088733,
        -10.841725474869696,
        13.902796293412067,
        -6.75751718849054,
        -5.8196703210757335,
        1.9284357540668857,
        9.990538214144046,
        -13.983067199220674,
        -4.913052247970645,
        -8.23693001847679,
        6.895356526562964,
        2.928510386264087,
        -2.6303471135655325,
        -8.356336164208605,
        9.571234924476371,
        4.972862300966116,
        -11.045088919587242,
        -5.77813375962196,
        -17.732999074602972,
        8.135386097607665,
        -11.066240843831284,
        -1.7079574457159534,
        -16.411685365171998,
        -9.04710906513583,
        -10.959376227315447,
        8.584039849567413,
        6.637365826073602,
        11.422094029020409,
        14.85785089306844,
        13.185747281780415,
        4.206393522391619,
        -6.916613560889928,
        10.843153262137262,
        5.391307510940944,
        -10.744469667642237,
        -12.491640291445655,
        14.141118162062066,
        16.425476099516025,
        9.883376186347604,
        2.8719064151687883,
        14.982021915112442,
        1.3588165304065343,
        -11.657839635726177,
        11.066314862965077,
        -3.0565490195476204,
        1.7820159270701772,
        -13.535333311782074,
        4.402693319021837,
        -11.097334550496313,
        -11.322820869044248,
        16.41851699653037,
        5.823920245987614,
        15.054905601216154,
        -9.305874203849015,
        8.48902767802557,
        -8.385353427322775,
        -7.925508973643518,
        -9.615673588161881,
        11.502594413898008,
        -6.054201539826991,
        7.122922914735515,
        0.31483632310264387,
        -11.482093481730768,
        -9.32257035516293,
        5.800122871306283,
        -9.351591745879105,
        7.977873706517297,
        9.709518044485485,
        -14.060064536791135,
        4.9797253221020545,
        -6.921079965779422,
        6.6736460552213845,
        -7.763642982402461,
        10.233132490278882,
        8.401747393605044,
        -10.861100567451366,
        13.631509744686715,
        -15.723791754613185,
        -8.793129411581592,
        -9.952003748900161,
        -10.312792052906007,
        -8.068189391111192,
        -15.411052087079765,
        10.938779471602952,
        -8.751795633239853,
        -9.130202988228442,
        -2.3357314769649777,
        -7.91306583358956,
        2.750817289496951,
        -9.166678051577232,
        12.79306353752436,
        -13.39091818112591,
        7.282740237066484,
        -10.400778532411657,
        -1.90854156128735,
        -4.127270247208897,
        12.696932922959466,
        -4.0180403457213805,
        10.828999052972396,
        14.720617452742685,
        -8.376372907438972,
        3.955093172344033,
        0.9093271182265987,
        -5.669681786533782,
        -5.8822086115513805,
    ];

    const TEST_DETECTED: [u8; CODED_BITS] = [
        1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0,
        1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0,
        1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0,
        0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
        1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0,
        0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0,
        1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1,
    ];

    #[test]
    fn mode_constants_match_700d() {
        assert_eq!(NC, 17);
        assert_eq!(NS, 8);
        assert_eq!(M, 144);
        assert_eq!(NCP, 16);
        assert_eq!(SAMPLES_PER_SYMBOL, 160);
        assert_eq!(SAMPLES_PER_FRAME, 1280);
        assert_eq!(BITS_PER_FRAME, 238);
        assert_eq!(UW_BITS, 10);
        assert_eq!(TXT_BITS, 4);
        assert_eq!(PAYLOAD_BITS, 112);
        assert_eq!(CODED_BITS, 224);
        assert_eq!(PARITY_BITS, 112);
        assert_eq!(CODEC_FRAMES, 4);
        assert_eq!(CODEC_FRAME_BITS, 28);
        let ofdm = OfdmRx::new();
        assert_eq!(ofdm.rx_nlower, 18.0);
        assert_eq!(ofdm.tx_nlower, 18.0);
        assert_eq!(ofdm.uw_ind_sym, [9, 18, 27, 36, 45]);
        assert_eq!(ofdm.nin, 1280);
        // Timing normalisation constant is finite and positive.
        assert!(ofdm.timing_norm > 0.0);
    }

    #[test]
    fn phi0_approximation_sane() {
        assert_eq!(phi0(0.0), 10.0);
        assert_eq!(phi0(10.0), 0.0);
        assert_eq!(phi0(1.0), 0.745880827);
        assert_eq!(phi0(5.0), 0.010495133);
        assert!(phi0(0.5) > phi0(1.0));
        assert!(phi0(2.0) > phi0(5.0));
        assert!(phi0(5.0) > phi0(9.0));
    }

    #[test]
    fn ldpc_reference_vector_decodes() {
        let mut dec = LdpcDecoder::new();
        let (iter, pcc, decoded) = dec.decode(&TEST_LLR_INPUT);
        assert_eq!(&decoded[..], &TEST_DETECTED[..]);
        assert_eq!(pcc, PARITY_BITS);
        assert!(iter <= LDPC_MAX_ITER);
    }

    fn lcg_bits(seed: &mut u32, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            *seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            out.push(((*seed >> 16) & 1) as u8);
        }
        out
    }

    #[test]
    fn ldpc_encode_decode_roundtrip() {
        let mut dec = LdpcDecoder::new();
        let mut seed = 1u32;
        for _ in 0..8 {
            let bits_vec = lcg_bits(&mut seed, PAYLOAD_BITS);
            let mut data = [0u8; PAYLOAD_BITS];
            data.copy_from_slice(&bits_vec);
            let cw = ldpc_encode(&data);
            let mut llr = [0.0_f32; CODED_BITS];
            for i in 0..CODED_BITS {
                llr[i] = if cw[i] != 0 { -8.0 } else { 8.0 };
            }
            let (iter, pcc, decoded) = dec.decode(&llr);
            assert_eq!(pcc, PARITY_BITS);
            assert_eq!(&decoded[..PAYLOAD_BITS], &data[..]);
            assert!(iter <= 3, "unexpected iterations {iter}");
        }
        // Also verify some corrupted LLRs are corrected.
        let mut seed = 7u32;
        let bits_vec = lcg_bits(&mut seed, PAYLOAD_BITS);
        let mut data = [0u8; PAYLOAD_BITS];
        data.copy_from_slice(&bits_vec);
        let cw = ldpc_encode(&data);
        let mut llr = [0.0_f32; CODED_BITS];
        for i in 0..CODED_BITS {
            llr[i] = if cw[i] != 0 { -5.0 } else { 5.0 };
        }
        for i in 0..8 {
            llr[i * 17] = -llr[i * 17] * 0.4;
        }
        let (_, pcc, decoded) = dec.decode(&llr);
        assert_eq!(pcc, PARITY_BITS);
        assert_eq!(&decoded[..PAYLOAD_BITS], &data[..]);
    }

    #[test]
    fn gp_interleaver_roundtrip() {
        let input: Vec<u16> = (0..PAYLOAD_SYMBOLS as u16).collect();
        let mut inter = vec![0u16; PAYLOAD_SYMBOLS];
        for i in 0..PAYLOAD_SYMBOLS {
            let j = (INTERLEAVER_B * i) % PAYLOAD_SYMBOLS;
            inter[j] = input[i];
        }
        let de = gp_deinterleave(&inter, PAYLOAD_SYMBOLS);
        assert_eq!(de, input);
        // b=71 must be coprime to 112 (i.e. a permutation).
        let mut seen = vec![false; PAYLOAD_SYMBOLS];
        for i in 0..PAYLOAD_SYMBOLS {
            let j = (INTERLEAVER_B * i) % PAYLOAD_SYMBOLS;
            assert!(!seen[j]);
            seen[j] = true;
        }
    }

    #[test]
    fn symbols_to_llrs_hard_decision_roundtrip() {
        // For each 2-bit pair, map to QPSK symbol and check LLR signs match
        // the transmitted bits (LLR positive => bit 0, negative => bit 1).
        let mut syms = [C::ZERO; PAYLOAD_SYMBOLS];
        let amps = [1.0_f32; PAYLOAD_SYMBOLS];
        let mut bits = [0u8; CODED_BITS];
        let mut seed = 99u32;
        for n in 0..PAYLOAD_SYMBOLS {
            let b0 = ((seed >> 4) & 1) as u8;
            let b1 = ((seed >> 5) & 1) as u8;
            bits[2 * n] = b0;
            bits[2 * n + 1] = b1;
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            syms[n] = qpsk_mod([b1, b0]);
        }
        let llr = symbols_to_llrs(&syms, &amps, 3.0, 1.0);
        for i in 0..CODED_BITS {
            let hard = if llr[i] < 0.0 { 1 } else { 0 };
            assert_eq!(hard, bits[i], "bit {i}");
        }
    }

    #[test]
    fn ofdm_modem_roundtrip_real_audio() {
        let ofdm = OfdmRx::new();
        let mut seed = 0x1234_5678u32;
        let mut payloads = Vec::new();
        let mut texts = Vec::new();
        let mut complex_audio = Vec::new();
        for f in 0..24 {
            let pv = lcg_bits(&mut seed, PAYLOAD_BITS);
            let mut payload = [0u8; PAYLOAD_BITS];
            payload.copy_from_slice(&pv);
            let mut text = [0u8; TXT_BITS];
            text[0] = (f & 1) as u8;
            text[1] = ((f >> 1) & 1) as u8;
            text[2] = 1;
            text[3] = (f % 3 == 0) as u8;
            payloads.push(payload);
            texts.push(text);
            complex_audio.extend(tx_frame_from_bits(&ofdm, &payload, &text));
        }
        let peak = complex_audio
            .iter()
            .map(|c| c.re.abs().max(c.im.abs()))
            .fold(0.0_f32, f32::max);
        let audio: Vec<f32> = complex_audio.iter().map(|c| 0.5 * c.re / peak).collect();

        // Feed in arbitrary chunks to exercise internal buffering.
        let mut demod = FreeDv700dDemod::new();
        let mut decoded = Vec::new();
        for chunk in audio.chunks(777) {
            decoded.extend(demod.process(chunk));
        }
        assert!(!decoded.is_empty(), "no frames produced");
        assert!(
            demod.is_sync() || demod.is_synced(),
            "receiver never synced"
        );
        let synced: Vec<&FreeDv700dFrame> = decoded.iter().filter(|f| f.sync).collect();
        assert!(synced.len() >= 8, "only {} synced frames", synced.len());

        // Find first decoded frame matching a transmitted payload, then check
        // that subsequent frames track the transmit sequence.
        let mut start = None;
        for (di, df) in synced.iter().enumerate() {
            if let Some(ti) = payloads.iter().position(|p| p[..] == df.payload_bits[..]) {
                start = Some((di, ti));
                break;
            }
        }
        let (di0, ti0) = start.expect("no decoded payload matched transmitted payload");
        assert_eq!(synced[di0].text_bits, texts[ti0].to_vec());
        let mut matched = 0usize;
        for k in 0.. {
            if di0 + k >= synced.len() || ti0 + k >= payloads.len() {
                break;
            }
            let df = synced[di0 + k];
            if df.payload_bits[..] == payloads[ti0 + k][..]
                && df.text_bits == texts[ti0 + k].to_vec()
            {
                assert_eq!(df.payload_bytes.len(), PAYLOAD_BYTES);
                assert_eq!(df.codec_frame_bytes(0).len(), 4);
                matched += 1;
            } else {
                break;
            }
        }
        assert!(matched >= 6, "only {matched} consecutive frames matched");
        assert!(synced.last().unwrap().parity_checks == PARITY_BITS);
        assert!(synced.last().unwrap().snr_db > 0.0);
    }

    #[test]
    fn reference_raw_vector_if_provided() {
        let Some(path) = std::env::var_os("WAVECORE_FREEDV_700D_RAW") else {
            return;
        };
        let bytes = std::fs::read(&path).expect("raw 700D test vector readable");
        let mut audio = Vec::new();
        for chunk in bytes.chunks_exact(2) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            audio.push(s as f32 / 32767.0);
        }
        let mut demod = FreeDv700dDemod::new();
        let frames = demod.process(&audio);
        assert!(!frames.is_empty(), "no frames decoded from raw vector");
        // Compute the reference test-frame payload: ofdm_rand seed 1 with
        // 112 calls, bit = r > 16384.
        let mut seed = 1u32;
        let mut test_payload = Vec::with_capacity(PAYLOAD_BITS);
        for _ in 0..PAYLOAD_BITS {
            seed = (1103515245u32.wrapping_mul(seed).wrapping_add(12345)) % 32768;
            test_payload.push((seed > 16384) as u8);
        }
        assert!(
            frames.iter().any(|f| f.payload_bits == test_payload),
            "raw vector frames did not contain test payload"
        );
    }

    #[test]
    fn reference_wav_if_provided() {
        let Some(path) = std::env::var_os("WAVECORE_FREEDV_700D_WAV") else {
            return;
        };
        let bytes = std::fs::read(&path).expect("WAV readable");
        let mut pos = 12usize;
        let mut data: &[u8] = &[];
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            if id == b"data" {
                data = &bytes[pos + 8..pos + 8 + len.min(bytes.len() - pos - 8)];
                break;
            }
            pos += 8 + len + (len & 1);
        }
        let audio: Vec<f32> = data
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32767.0)
            .collect();
        let mut demod = FreeDv700dDemod::new();
        let frames = demod.process(&audio);
        assert!(!frames.is_empty(), "no frames decoded from WAV");
        assert!(
            frames.iter().filter(|f| f.sync).count() > 10,
            "too few synced frames"
        );
    }

    #[test]
    fn freedv700d_modulator_roundtrip_through_demod() {
        let modu = FreeDv700dModulator::new();
        let mut seed = 0x2468_ACE1u32;
        let mut payloads = Vec::new();
        let mut texts = Vec::new();
        let mut audio = Vec::new();
        for f in 0..32 {
            let pv = lcg_bits(&mut seed, PAYLOAD_BITS);
            let mut payload = [0u8; PAYLOAD_BITS];
            payload.copy_from_slice(&pv);
            let mut text = [0u8; TXT_BITS];
            text[0] = (f & 1) as u8;
            text[1] = ((f >> 1) & 1) as u8;
            text[2] = 1;
            text[3] = (f % 3 == 0) as u8;
            payloads.push(payload);
            texts.push(text);
            audio.extend(modu.modulate_frame(&payload, &text));
        }
        let mut demod = FreeDv700dDemod::new();
        let mut decoded = Vec::new();
        for chunk in audio.chunks(640) {
            decoded.extend(demod.process(chunk));
        }
        let synced: Vec<&FreeDv700dFrame> = decoded.iter().filter(|f| f.sync).collect();
        assert!(synced.len() >= 10, "only {} synced frames", synced.len());
        let mut matched = 0usize;
        for df in &synced {
            if payloads
                .iter()
                .zip(texts.iter())
                .any(|(p, t)| df.payload_bits[..] == p[..] && df.text_bits == t.to_vec())
            {
                matched += 1;
            }
        }
        assert!(
            matched >= 8,
            "only {matched} frames matched modulator input"
        );

        // Codec-frame packing path matches the raw bit path.
        let frames = [
            [0x12, 0x34, 0x56, 0x70],
            [0x0a, 0xbc, 0xde, 0xf0],
            [0x01, 0x23, 0x45, 0x60],
            [0x0f, 0xed, 0xcb, 0xa0],
        ];
        let text = [1u8, 0, 1, 0];
        let a = modu.modulate_codec_frames(&frames, &text);
        let mut payload = [0u8; PAYLOAD_BITS];
        for (f, bytes) in frames.iter().enumerate() {
            for i in 0..CODEC_FRAME_BITS {
                payload[f * CODEC_FRAME_BITS + i] = (bytes[i / 8] >> (7 - (i % 8))) & 1;
            }
        }
        let b = modu.modulate_frame(&payload, &text);
        assert_eq!(a, b);
    }
}
