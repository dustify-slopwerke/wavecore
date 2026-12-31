//! MFSK16 decoder and encoder (16-tone MFSK with K=7 convolutional FEC,
//! depth-10 interleaver and IZ8BLY varicode).
//!
//! MFSK16 occupies ~234 Hz: 16 tones spaced 15.625 Hz at 15.625 baud (64 ms
//! symbols), centred on the configured audio frequency. Input bits are
//! convolutionally encoded at rate 1/2 with polynomials 0x6D / 0x4F (K=7),
//! grouped into 4-bit symbols, passed through the diagonal bit interleaver
//! (4 bits x depth 10), Gray-coded and transmitted as continuous-phase tones.
//! Characters use the IZ8BLY MFSK varicode.
//!
//! The receiver resamples to 8 kHz, acquires symbol timing and tone-grid
//! frequency offset from short FFT slices, then performs streaming soft-bit
//! demodulation, deinterleaving, Viterbi decoding (traceback 45) and
//! varicode decoding. Decoded characters are emitted as text lines.

#[path = "mfsk16_tables.rs"]
mod tables;
use crate::ft8::fft;
use tables::{MFSK_VARICODE, MFSK_VARIDECODE};

pub const MFSK16_AUDIO_RATE: f64 = 8_000.0;
pub const MFSK16_SYMBOL_RATE: f64 = 15.625;
const SLICES_PER_SYMBOL: usize = 8;
const VITERBI_K: usize = 7;
const POLY1: u32 = 0x6d;
const POLY2: u32 = 0x4f;
const VITERBI_STATES: usize = 1 << (VITERBI_K - 1); // 64
const PATHMEM: usize = 256;
const VITERBI_TRACEBACK: usize = 45;

/// Wide MFSK variants sharing the MFSK16 FEC and varicode framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MfskVariant {
    Mfsk4,
    Mfsk8,
    Mfsk11,
    Mfsk16,
    Mfsk22,
    Mfsk31,
    Mfsk32,
    Mfsk64,
    Mfsk64L,
    Mfsk128,
    Mfsk128L,
}

impl MfskVariant {
    pub fn symbol_len(self) -> usize {
        match self {
            Self::Mfsk4 => 2048,
            Self::Mfsk8 | Self::Mfsk11 => 1024,
            Self::Mfsk16 | Self::Mfsk22 => 512,
            Self::Mfsk31 => 256,
            Self::Mfsk32 => 256,
            Self::Mfsk64 | Self::Mfsk64L => 128,
            Self::Mfsk128 | Self::Mfsk128L => 64,
        }
    }

    pub fn audio_rate(self) -> f64 {
        match self {
            Self::Mfsk11 | Self::Mfsk22 => 11_025.0,
            _ => MFSK16_AUDIO_RATE,
        }
    }

    pub fn symbol_rate(self) -> f64 {
        self.audio_rate() / self.symbol_len() as f64
    }

    pub fn tone_spacing_hz(self) -> f64 {
        self.audio_rate() / self.symbol_len() as f64
    }

    pub fn tones(self) -> usize {
        match self {
            Self::Mfsk4 | Self::Mfsk8 => 32,
            Self::Mfsk31 => 8,
            _ => 16,
        }
    }

    pub fn symbits(self) -> usize {
        self.tones().trailing_zeros() as usize
    }

    fn interleave_depth(self) -> usize {
        match self {
            Self::Mfsk4 | Self::Mfsk8 => 5,
            Self::Mfsk128 => 20,
            Self::Mfsk64L => 400,
            Self::Mfsk128L => 800,
            _ => 10,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mfsk4 => "MFSK4",
            Self::Mfsk8 => "MFSK8",
            Self::Mfsk11 => "MFSK11",
            Self::Mfsk16 => "MFSK16",
            Self::Mfsk22 => "MFSK22",
            Self::Mfsk31 => "MFSK31",
            Self::Mfsk32 => "MFSK32",
            Self::Mfsk64 => "MFSK64",
            Self::Mfsk64L => "MFSK64L",
            Self::Mfsk128 => "MFSK128",
            Self::Mfsk128L => "MFSK128L",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mfsk16Config {
    /// Audio frequency of the centre of the 16-tone grid (Hz).
    pub center_hz: f64,
    /// Frequency acquisition search half-width in half-tone bins.
    pub freq_margin_bins: i32,
    pub variant: MfskVariant,
}

impl Default for Mfsk16Config {
    fn default() -> Self {
        Self {
            center_hz: 1000.0,
            freq_margin_bins: 16,
            variant: MfskVariant::Mfsk16,
        }
    }
}

#[derive(Clone, Copy)]
struct Params {
    symlen: usize,
    fft_len: usize,
    slice_step: usize,
    acq_len: usize,
    depth: usize,
    tones: usize,
    symbits: usize,
    audio_rate: f64,
}

impl Params {
    fn new(config: &Mfsk16Config) -> Self {
        let symlen = config.variant.symbol_len();
        Self {
            symlen,
            fft_len: (symlen * 2).next_power_of_two(),
            slice_step: symlen / SLICES_PER_SYMBOL,
            acq_len: if config.variant.interleave_depth() > 10 {
                96 * symlen
            } else {
                40 * symlen
            },
            depth: config.variant.interleave_depth(),
            tones: config.variant.tones(),
            symbits: config.variant.symbits(),
            audio_rate: config.variant.audio_rate(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mfsk16Message {
    /// Receive time of the first character in the line (seconds).
    pub time_s: f64,
    pub text: String,
}

fn gray_encode(v: u8) -> u8 {
    v ^ (v >> 1)
}

fn gray_decode(mut v: u8) -> u8 {
    v ^= v >> 1;
    v ^= v >> 2;
    v ^= v >> 4;
    v
}

fn parity(v: u32) -> u8 {
    (v.count_ones() & 1) as u8
}

struct BitInterleaver {
    table: Vec<u8>,
    reverse: bool,
    size: usize,
    depth: usize,
}

impl BitInterleaver {
    fn new(reverse: bool, size: usize, depth: usize) -> Self {
        let init = if reverse { 128 } else { 0 };
        Self {
            table: vec![init; size * size * depth],
            reverse,
            size,
            depth,
        }
    }

    fn symbols(&mut self, psyms: &mut [u8]) {
        let size = self.size;
        let idx = |k: usize, i: usize, j: usize| k * size * size + i * size + j;
        for k in 0..self.depth {
            for i in 0..size {
                for j in 0..size - 1 {
                    self.table[idx(k, i, j)] = self.table[idx(k, i, j + 1)];
                }
            }
            for i in 0..size {
                self.table[idx(k, i, size - 1)] = psyms[i];
            }
            for i in 0..size {
                psyms[i] = if self.reverse {
                    self.table[idx(k, i, i)]
                } else {
                    self.table[idx(k, i, size - i - 1)]
                };
            }
        }
    }
}

fn varicode_bits(byte: u8) -> &'static str {
    MFSK_VARICODE[byte as usize]
}

fn varicode_decode(symbol: u32) -> i32 {
    for (i, &v) in MFSK_VARIDECODE.iter().enumerate() {
        if v == symbol {
            return i as i32;
        }
    }
    -1
}

/// Encode text into MFSK16 tone indices (0..15, already Gray-coded) including
/// the transmitter flush sequence (varicode terminator plus zero tail bits).
pub fn encode_mfsk16_symbols(text: &[u8]) -> Vec<u8> {
    encode_mfsk_symbols(text, MfskVariant::Mfsk16)
}

/// Encode text into tone indices for an MFSK variant.
pub fn encode_mfsk_symbols(text: &[u8], variant: MfskVariant) -> Vec<u8> {
    let depth = variant.interleave_depth();
    let symbits = variant.symbits();
    let mut output_table = [0u8; 1 << VITERBI_K];
    for (i, slot) in output_table.iter_mut().enumerate() {
        let state = i as u32;
        *slot = parity(POLY1 & state) | (parity(POLY2 & state) << 1);
    }
    let mut shreg = 0u32;
    let mut bitshreg = 0u8;
    let mut bitstate = 0usize;
    let mut interleaver = BitInterleaver::new(false, symbits, depth);
    let mut symbols = Vec::new();
    let mut send_bit = |bit: u8| {
        shreg = ((shreg << 1) | (bit & 1) as u32) & 0x7f;
        let data = output_table[shreg as usize];
        for i in 0..2 {
            bitshreg = (bitshreg << 1) | ((data >> i) & 1);
            bitstate += 1;
            if bitstate == symbits {
                let mut syms = vec![0u8; symbits];
                for (k, slot) in syms.iter_mut().enumerate() {
                    *slot = (bitshreg >> (symbits - k - 1)) & 1;
                }
                interleaver.symbols(&mut syms);
                let mut value = 0u8;
                for &b in &syms {
                    value = (value << 1) | b;
                }
                symbols.push(gray_encode(value));
                bitstate = 0;
                bitshreg = 0;
            }
        }
    };
    for &byte in text {
        for ch in varicode_bits(byte).bytes() {
            send_bit(ch - b'0');
        }
    }
    // Varicode flush bit plus the FEC/interleaver flush zeros.
    send_bit(1);
    let flush_bits = if depth >= 400 {
        10 * depth
    } else if depth > 10 {
        256
    } else if depth <= 5 {
        220
    } else {
        107
    };
    for _ in 0..flush_bits {
        send_bit(0);
    }
    symbols
}

// ---------------------------------------------------------------------------
// Streaming resampler to 8 kHz.
// ---------------------------------------------------------------------------

struct StreamResampler {
    ratio: f64,
    raw: Vec<f32>,
    raw_base: u64,
    next_pos: f64,
}

impl StreamResampler {
    fn new(input_rate: f64, audio_rate: f64) -> Self {
        Self {
            ratio: input_rate / audio_rate,
            raw: Vec::new(),
            raw_base: 0,
            next_pos: 0.0,
        }
    }

    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if (self.ratio - 1.0).abs() < 1e-9 {
            return samples.to_vec();
        }
        self.raw.extend_from_slice(samples);
        let raw_end = self.raw_base + self.raw.len() as u64;
        let mut out = Vec::new();
        while (self.next_pos.floor() as u64).saturating_add(2) < raw_end {
            let idx = self.next_pos.floor() as i64;
            let frac = self.next_pos - idx as f64;
            let get = |k: i64| -> f64 {
                if k < 0 {
                    return self.raw.first().copied().unwrap_or(0.0) as f64;
                }
                let g = k as u64;
                if g < self.raw_base {
                    self.raw.first().copied().unwrap_or(0.0) as f64
                } else if g >= raw_end {
                    self.raw.last().copied().unwrap_or(0.0) as f64
                } else {
                    self.raw[(g - self.raw_base) as usize] as f64
                }
            };
            let p0 = get(idx - 1);
            let p1 = get(idx);
            let p2 = get(idx + 1);
            let p3 = get(idx + 2);
            let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
            let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
            let c = -0.5 * p0 + 0.5 * p2;
            out.push((((a * frac + b) * frac + c) * frac + p1) as f32);
            self.next_pos += self.ratio;
        }
        let keep_from = ((self.next_pos.floor() as i64 - 1).max(0) as u64).min(raw_end);
        if keep_from > self.raw_base {
            let drop = (keep_from - self.raw_base) as usize;
            if drop >= self.raw.len() {
                self.raw.clear();
            } else {
                self.raw.drain(..drop);
            }
            self.raw_base = keep_from;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// K=7 rate-1/2 Viterbi decoder.
// ---------------------------------------------------------------------------

struct Viterbi {
    output: [u8; 128],
    metrics: Vec<[i32; VITERBI_STATES]>,
    history: Vec<[u8; VITERBI_STATES]>,
    sequence: [u8; PATHMEM],
    ptr: usize,
}

impl Viterbi {
    fn new() -> Self {
        let mut output = [0u8; 128];
        for (i, slot) in output.iter_mut().enumerate() {
            let state = i as u32;
            *slot = parity(POLY1 & state) | (parity(POLY2 & state) << 1);
        }
        Self {
            output,
            metrics: vec![[0i32; VITERBI_STATES]; PATHMEM],
            history: vec![[0u8; VITERBI_STATES]; PATHMEM],
            sequence: [0u8; PATHMEM],
            ptr: 0,
        }
    }

    fn mettab(sent: u8, sym: u8) -> i32 {
        if sent == 0 {
            128 - sym as i32
        } else {
            sym as i32 - 128
        }
    }

    fn decode(&mut self, sym0: u8, sym1: u8) -> (u8, i32) {
        let currptr = self.ptr;
        let prevptr = (currptr + PATHMEM - 1) % PATHMEM;
        let met = [
            Self::mettab(0, sym1) + Self::mettab(0, sym0),
            Self::mettab(0, sym1) + Self::mettab(1, sym0),
            Self::mettab(1, sym1) + Self::mettab(0, sym0),
            Self::mettab(1, sym1) + Self::mettab(1, sym0),
        ];
        let nstates = VITERBI_STATES;
        let prev_metrics = self.metrics[prevptr];
        let mut new_metrics = [0i32; VITERBI_STATES];
        let mut new_history = [0u8; VITERBI_STATES];
        for n in 0..nstates {
            let s0 = n;
            let s1 = n + nstates;
            let p0 = s0 >> 1;
            let p1 = s1 >> 1;
            let m0 = prev_metrics[p0] + met[self.output[s0] as usize];
            let m1 = prev_metrics[p1] + met[self.output[s1] as usize];
            if m0 > m1 {
                new_metrics[n] = m0;
                new_history[n] = p0 as u8;
            } else {
                new_metrics[n] = m1;
                new_history[n] = p1 as u8;
            }
        }
        self.metrics[currptr] = new_metrics;
        self.history[currptr] = new_history;
        self.ptr = (self.ptr + 1) % PATHMEM;
        // Keep path metrics bounded.
        if new_metrics[0].abs() > (1 << 28) {
            let offset = new_metrics[0];
            for row in self.metrics.iter_mut() {
                for v in row.iter_mut() {
                    *v -= offset;
                }
            }
        }
        // Traceback (chunk size 1).
        let mut p = (self.ptr + PATHMEM - 1) % PATHMEM;
        let row = &self.metrics[p];
        let mut best_state = 0usize;
        let mut best_metric = i32::MIN;
        for (i, &m) in row.iter().enumerate() {
            if m > best_metric {
                best_metric = m;
                best_state = i;
            }
        }
        self.sequence[p] = best_state as u8;
        for _ in 0..VITERBI_TRACEBACK {
            let prev = (p + PATHMEM - 1) % PATHMEM;
            let hist = self.history[p][self.sequence[p] as usize];
            self.sequence[prev] = hist;
            p = prev;
        }
        (self.sequence[p] & 1, best_metric)
    }
}

#[derive(Clone, Copy)]
struct Lock {
    tone_base_f: f64,
    spacing_bins_f: f64,
}

pub struct Mfsk16Decoder {
    config: Mfsk16Config,
    params: Params,
    resampler: StreamResampler,
    /// 8 kHz audio buffer starting at global 8 kHz sample `buf_base`.
    buf: Vec<f32>,
    buf_base: u64,
    lock: Option<Lock>,
    next_symbol: u64,
    interleaver: BitInterleaver,
    viterbi: Viterbi,
    viterbi_alt: Viterbi,
    met1: f32,
    met2: f32,
    symbolpair: [u8; 2],
    symcounter: u8,
    datashreg: u32,
    line: String,
    line_start: Option<f64>,
    last_char_time: f64,
}

impl Mfsk16Decoder {
    pub fn new(sample_rate: f64, config: &Mfsk16Config) -> Self {
        let params = Params::new(config);
        Self {
            config: config.clone(),
            params,
            resampler: StreamResampler::new(sample_rate.max(4000.0), params.audio_rate),
            buf: Vec::new(),
            buf_base: 0,
            lock: None,
            next_symbol: 0,
            interleaver: BitInterleaver::new(true, params.symbits, params.depth),
            viterbi: Viterbi::new(),
            viterbi_alt: Viterbi::new(),
            met1: 0.0,
            met2: 0.0,
            symbolpair: [0; 2],
            symcounter: 0,
            datashreg: 1,
            line: String::new(),
            line_start: None,
            last_char_time: 0.0,
        }
    }

    fn slice_spectra(&self, start: usize, n_slices: usize) -> Vec<Vec<(f32, f32)>> {
        let symlen = self.params.symlen;
        let fft_len = self.params.fft_len;
        let step = self.params.slice_step;
        let mut spectra = Vec::with_capacity(n_slices);
        let mut re = vec![0.0f32; fft_len];
        let mut im = vec![0.0f32; fft_len];
        for s in 0..n_slices {
            let base = start + s * step;
            for j in 0..symlen {
                re[j] = self.buf[base + j];
                im[j] = 0.0;
            }
            for j in symlen..fft_len {
                re[j] = 0.0;
                im[j] = 0.0;
            }
            fft(&mut re, &mut im);
            spectra.push((0..fft_len / 2 + 1).map(|b| (re[b], im[b])).collect());
        }
        spectra
    }

    fn try_acquire(&mut self, out: &mut Vec<Mfsk16Message>) -> bool {
        let _ = out;
        if self.buf.len() < self.params.acq_len {
            return false;
        }
        let symlen = self.params.symlen;
        let step = self.params.slice_step;
        let n_slices = (self.params.acq_len - symlen) / step + 1;
        let spectra = self.slice_spectra(0, n_slices);
        let audio_rate = self.params.audio_rate;
        let bin_hz = audio_rate / self.params.fft_len as f64;
        let spacing_bins_f = self.config.variant.tone_spacing_hz() / bin_hz;
        let center_bin_f = self.config.center_hz / bin_hz;
        let tones = self.params.tones;
        let base0_f = center_bin_f - 0.5 * (tones as f64 - 1.0) * spacing_bins_f;
        let margin = self.config.freq_margin_bins.max(0);
        let max_k = ((n_slices - 1) / SLICES_PER_SYMBOL).min(120);
        let mut q_scores = vec![(0.0f32, 0usize); (2 * margin + 1) as usize];
        let mut max_score = 0.0f32;
        for q in -margin..=margin {
            let base_f = base0_f + q as f64;
            for r in 0..SLICES_PER_SYMBOL {
                let mut score = 0.0f32;
                let mut count = 0usize;
                for k in 0..max_k {
                    let slice = r + k * SLICES_PER_SYMBOL;
                    if slice >= n_slices {
                        break;
                    }
                    let row = &spectra[slice];
                    let mut peak = 0.0f32;
                    let mut sum = 0.0f32;
                    for tone in 0..tones {
                        let bin = (base_f + spacing_bins_f * tone as f64).round() as i32;
                        if bin < 0 || bin as usize >= row.len() {
                            continue;
                        }
                        let (re, im) = row[bin as usize];
                        let mag = (re * re + im * im).sqrt();
                        peak = peak.max(mag);
                        sum += mag;
                    }
                    if sum > 1e-9 {
                        score += peak / sum;
                        count += 1;
                    }
                }
                if count > 0 {
                    score /= count as f32;
                    let slot = &mut q_scores[(q + margin) as usize];
                    if score > slot.0 {
                        slot.0 = score;
                        slot.1 = r * step;
                    }
                    if score > max_score {
                        max_score = score;
                    }
                }
            }
        }
        // Among near-equal grids prefer the one closest to the configured
        // centre frequency; this avoids mapping the tone set to a shifted
        // subset when the acquisition window has not yet used every tone.
        let mut best_score = 0.0f32;
        let mut best_q = 0i32;
        let mut best_phase = 0usize;
        let mut chosen = false;
        let threshold = max_score * 0.97;
        let mut order: Vec<i32> = (-margin..=margin).collect();
        order.sort_by_key(|q| q.abs());
        for q in order {
            let (score, phase) = q_scores[(q + margin) as usize];
            if score >= threshold {
                best_score = score;
                best_q = q;
                best_phase = phase;
                chosen = true;
                break;
            }
        }
        if !chosen {
            return false;
        }
        if best_score < 0.34 {
            // No clear MFSK16 signal yet: drop part of the buffer and retry.
            let drop = (4 * self.params.symlen).min(self.buf.len());
            self.buf.drain(..drop);
            self.buf_base += drop as u64;
            return false;
        }
        self.lock = Some(Lock {
            tone_base_f: base0_f + best_q as f64,
            spacing_bins_f,
        });
        self.next_symbol = self.buf_base + best_phase as u64;
        true
    }

    fn process_symbol(&mut self, window: &[f32], sample_start: u64, out: &mut Vec<Mfsk16Message>) {
        let lock = match self.lock {
            Some(l) => l,
            None => return,
        };
        let symlen = self.params.symlen;
        let fft_len = self.params.fft_len;
        let mut re = vec![0.0f32; fft_len];
        let mut im = vec![0.0f32; fft_len];
        for j in 0..symlen {
            re[j] = window[j];
        }
        fft(&mut re, &mut im);
        let tones = self.params.tones;
        let symbits = self.params.symbits;
        let mut mags = vec![0.0f32; tones];
        let mut sum = 0.0f32;
        for tone in 0..tones {
            let bin = (lock.tone_base_f + lock.spacing_bins_f * tone as f64).round() as i32;
            if bin >= 0 && (bin as usize) < fft_len / 2 + 1 {
                let b = bin as usize;
                mags[tone] = (re[b] * re[b] + im[b] * im[b]).sqrt();
            }
            sum += mags[tone];
        }
        if sum < 1e-12 {
            return;
        }
        let mut b = vec![0.0f32; symbits];
        for tone in 0..tones {
            let j = gray_decode(tone as u8);
            let mag = mags[tone];
            for k in 0..symbits {
                if (j >> (symbits - k - 1)) & 1 != 0 {
                    b[k] += mag;
                } else {
                    b[k] -= mag;
                }
            }
        }
        let mut symbols = vec![0u8; symbits];
        for k in 0..symbits {
            let v = 128.0 + (b[k] / sum) * 256.0;
            symbols[k] = v.round().clamp(0.0, 255.0) as u8;
        }
        self.interleaver.symbols(&mut symbols);
        let odd_bits = symbits == 3 || symbits == 5;
        for &sym in symbols.iter() {
            self.symbolpair[0] = self.symbolpair[1];
            self.symbolpair[1] = sym;
            self.symcounter = if self.symcounter != 0 { 0 } else { 1 };
            if !odd_bits {
                if self.symcounter != 0 {
                    continue;
                }
                let (bit, _metric) = self.viterbi.decode(self.symbolpair[0], self.symbolpair[1]);
                self.recv_bit(bit, sample_start, out);
            } else if self.symcounter != 0 {
                let (bit, metric) = self
                    .viterbi_alt
                    .decode(self.symbolpair[0], self.symbolpair[1]);
                self.met1 += (metric as f32 - self.met1) / 50.0;
                if self.met1 >= self.met2 {
                    self.recv_bit(bit, sample_start, out);
                }
            } else {
                let (bit, metric) = self.viterbi.decode(self.symbolpair[0], self.symbolpair[1]);
                self.met2 += (metric as f32 - self.met2) / 50.0;
                if self.met2 >= self.met1 {
                    self.recv_bit(bit, sample_start, out);
                }
            }
        }
        let time_s = sample_start as f64 / self.params.audio_rate;
        let idle_timeout = (15.0 * self.params.symlen as f64 / self.params.audio_rate).max(1.5);
        if !self.line.is_empty() && time_s - self.last_char_time > idle_timeout {
            let text = std::mem::take(&mut self.line);
            let start = self.line_start.take().unwrap_or(time_s);
            if !text.trim().is_empty() {
                out.push(Mfsk16Message {
                    time_s: start,
                    text,
                });
            }
        }
    }

    fn recv_bit(&mut self, bit: u8, sample_start: u64, out: &mut Vec<Mfsk16Message>) {
        self.datashreg = (self.datashreg << 1) | (bit as u32 & 1);
        if (self.datashreg & 7) != 1 {
            return;
        }
        let c = varicode_decode(self.datashreg >> 1);
        self.datashreg = 1;
        if c <= 0 {
            return;
        }
        let c = c as u8;
        let time_s = sample_start as f64 / self.params.audio_rate;
        match c {
            b'\r' | b'\n' => {
                if !self.line.is_empty() {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    if !text.trim().is_empty() {
                        out.push(Mfsk16Message {
                            time_s: start,
                            text,
                        });
                    }
                }
            }
            8 => {
                self.line.pop();
            }
            32..=126 => {
                if self.line.is_empty() {
                    self.line_start = Some(time_s);
                }
                self.line.push(c as char);
                self.last_char_time = time_s;
                if self.line.len() >= 72 {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    out.push(Mfsk16Message {
                        time_s: start,
                        text,
                    });
                }
            }
            _ => {}
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Mfsk16Message> {
        let mut out = Vec::new();
        let converted = self.resampler.push(samples);
        self.buf.extend_from_slice(&converted);
        if self.lock.is_none() {
            loop {
                if self.buf.len() < self.params.acq_len {
                    break;
                }
                if self.try_acquire(&mut out) {
                    break;
                }
            }
        }
        if self.lock.is_some() {
            loop {
                let symlen = self.params.symlen;
                let end = self.next_symbol + symlen as u64;
                let have = self.buf_base + self.buf.len() as u64;
                if end > have {
                    break;
                }
                let off = (self.next_symbol - self.buf_base) as usize;
                let window = self.buf[off..off + symlen].to_vec();
                let start = self.next_symbol;
                self.next_symbol += symlen as u64;
                self.process_symbol(&window, start, &mut out);
            }
            let drop_to = self.next_symbol.saturating_sub(self.buf_base);
            if drop_to > 0 {
                let drop = (drop_to as usize).min(self.buf.len());
                self.buf.drain(..drop);
                self.buf_base += drop as u64;
            }
        }
        out
    }

    /// Flush any buffered text line at end of stream.
    pub fn flush(&mut self) -> Vec<Mfsk16Message> {
        let mut out = Vec::new();
        if !self.line.is_empty() && !self.line.trim().is_empty() {
            let text = std::mem::take(&mut self.line);
            let time_s = self.line_start.take().unwrap_or(0.0);
            out.push(Mfsk16Message { time_s, text });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(text: &[u8], config: &Mfsk16Config, fs: f64, lead_samples: usize) -> Vec<f32> {
        let symbols = encode_mfsk_symbols(text, config.variant);
        let rate = config.variant.symbol_rate();
        let sep = (fs / rate).round() as usize;
        let total = lead_samples + symbols.len() * sep + 1024;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let center_tone = 0.5 * (config.variant.tones() as f64 - 1.0);
        let spacing = config.variant.tone_spacing_hz();
        for (k, &tone) in symbols.iter().enumerate() {
            let freq = config.center_hz + (tone as f64 - center_tone) * spacing;
            let start = lead_samples + k * sep;
            for i in 0..sep {
                phase += two_pi * freq / fs;
                if phase > two_pi {
                    phase -= two_pi;
                }
                audio[start + i] = (phase.sin() * 0.3) as f32;
            }
        }
        audio
    }

    #[test]
    fn decodes_wide_mfsk_variants() {
        for variant in [
            MfskVariant::Mfsk4,
            MfskVariant::Mfsk8,
            MfskVariant::Mfsk11,
            MfskVariant::Mfsk22,
            MfskVariant::Mfsk31,
            MfskVariant::Mfsk32,
            MfskVariant::Mfsk64,
            MfskVariant::Mfsk64L,
            MfskVariant::Mfsk128,
            MfskVariant::Mfsk128L,
        ] {
            let config = Mfsk16Config {
                variant,
                ..Mfsk16Config::default()
            };
            let fs = variant.audio_rate();
            let audio = synth(b"CQ DE K1ABC\r", &config, fs, 23);
            let mut decoder = Mfsk16Decoder::new(fs, &config);
            let mut messages = Vec::new();
            for chunk in audio.chunks(512) {
                messages.extend(decoder.push(chunk));
            }
            messages.extend(decoder.flush());
            let joined: String = messages
                .iter()
                .map(|m| m.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                joined.contains("CQ DE K1ABC"),
                "{variant:?} decoded: {messages:?}"
            );
        }
    }

    #[test]
    fn decodes_synthetic_mfsk16_message() {
        let config = Mfsk16Config::default();
        let fs = 8_000.0;
        // 137 samples of leading silence exercises the timing-phase search.
        let audio = synth(b"CQ DE K1ABC\r", &config, fs, 137);
        let mut decoder = Mfsk16Decoder::new(fs, &config);
        let mut messages = Vec::new();
        for chunk in audio.chunks(512) {
            messages.extend(decoder.push(chunk));
        }
        messages.extend(decoder.flush());
        let joined: String = messages
            .iter()
            .map(|m| m.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains("CQ DE K1ABC"),
            "decoded messages: {messages:?}"
        );
    }
}
