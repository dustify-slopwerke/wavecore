//! THOR16 decoder and encoder.
//!
//! THOR16 is an 18-tone incremental-FSK mode: 16 data symbols are sent as a
//! tone step of `2 + symbol` (modulo 18) from the previous tone, with
//! 15.625 Hz tone spacing and 15.625 baud symbols centred on the configured
//! audio frequency (~281 Hz occupied bandwidth). The four-bit symbols carry a
//! K=7 rate-1/2 convolutional code (0x6D/0x4F) through the depth-10 diagonal
//! interleaver, and characters use the THOR/MFSK primary varicode.
//!
//! The receiver resamples to 8 kHz, acquires symbol timing and tone-grid
//! offset from FFT slices, then performs streaming tone-step demodulation,
//! deinterleaving, Viterbi decoding and varicode decoding.

#[path = "mfsk16_tables.rs"]
mod tables;
use crate::ft8::fft;
use tables::{MFSK_VARICODE, MFSK_VARIDECODE};

pub const THOR_AUDIO_RATE: f64 = 8_000.0;
pub const THOR16_SYMBOL_RATE: f64 = 15.625;
const NUMTONES: usize = 18;
const SYMBITS: usize = 4;
const SLICES_PER_SYMBOL: usize = 8;
const POLY1: u32 = 0x6d;
const POLY2: u32 = 0x4f;
const PATHMEM: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThorVariant {
    Thor16,
    Thor5,
    Thor8,
    Thor4,
    Thor11,
    Thor22,
    ThorMicro,
    Thor25x4,
    Thor50x1,
    Thor50x2,
    Thor100,
}

impl ThorVariant {
    pub fn symbol_len(self) -> usize {
        match self {
            Self::Thor16 => 512,
            Self::Thor5 => 2048,
            Self::Thor8 => 1024,
            Self::Thor4 => 2048,
            Self::Thor11 => 1024,
            Self::Thor22 => 512,
            Self::ThorMicro => 4000,
            Self::Thor25x4 => 320,
            Self::Thor50x1 | Self::Thor50x2 => 160,
            Self::Thor100 => 80,
        }
    }

    pub fn double_spaced(self) -> usize {
        match self {
            Self::Thor25x4 => 4,
            Self::Thor8 | Self::Thor4 | Self::Thor5 | Self::Thor50x2 => 2,
            _ => 1,
        }
    }

    pub fn audio_rate(self) -> f64 {
        match self {
            Self::Thor5 | Self::Thor11 | Self::Thor22 => 11_025.0,
            _ => THOR_AUDIO_RATE,
        }
    }

    pub fn symbol_rate(self) -> f64 {
        self.audio_rate() / self.symbol_len() as f64
    }

    pub fn tone_spacing_hz(self) -> f64 {
        self.audio_rate() * self.double_spaced() as f64 / self.symbol_len() as f64
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Thor16 => "THOR16",
            Self::Thor5 => "THOR5",
            Self::Thor8 => "THOR8",
            Self::Thor4 => "THOR4",
            Self::Thor11 => "THOR11",
            Self::Thor22 => "THOR22",
            Self::ThorMicro => "THOR Micro",
            Self::Thor25x4 => "THOR25x4",
            Self::Thor50x1 => "THOR50x1",
            Self::Thor50x2 => "THOR50x2",
            Self::Thor100 => "THOR100",
        }
    }

    fn interleave_depth(self) -> usize {
        match self {
            Self::ThorMicro => 4,
            Self::Thor25x4 | Self::Thor50x1 | Self::Thor50x2 | Self::Thor100 => 50,
            _ => 10,
        }
    }

    fn viterbi_params(self) -> (usize, u32, u32, usize) {
        match self {
            Self::Thor25x4 | Self::Thor50x1 | Self::Thor50x2 | Self::Thor100 => {
                (15, 0o44735, 0o63057, 180)
            }
            _ => (7, POLY1, POLY2, 45),
        }
    }

    fn acquisition_symbols(self) -> usize {
        if self.interleave_depth() > 10 { 60 } else { 24 }
    }
}

#[derive(Clone, Debug)]
pub struct Thor16Config {
    /// Audio frequency of the centre of the 18-tone grid (Hz).
    pub center_hz: f64,
    /// Frequency acquisition search half-width in half-tone bins.
    pub freq_margin_bins: i32,
    pub variant: ThorVariant,
}

impl Default for Thor16Config {
    fn default() -> Self {
        Self {
            center_hz: 1000.0,
            freq_margin_bins: 16,
            variant: ThorVariant::Thor16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Thor16Message {
    pub time_s: f64,
    pub text: String,
}

fn parity(v: u32) -> u8 {
    (v.count_ones() & 1) as u8
}

struct BitInterleaver {
    table: Vec<u8>,
    reverse: bool,
    depth: usize,
}

impl BitInterleaver {
    fn new(reverse: bool, depth: usize) -> Self {
        let init = if reverse { 128 } else { 0 };
        Self {
            table: vec![init; SYMBITS * SYMBITS * depth],
            reverse,
            depth,
        }
    }

    fn symbols(&mut self, psyms: &mut [u8; SYMBITS]) {
        let size = SYMBITS;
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

fn varicode_decode(symbol: u32) -> i32 {
    for (i, &v) in MFSK_VARIDECODE.iter().enumerate() {
        if v == symbol {
            return i as i32;
        }
    }
    -1
}

/// Encode text into THOR16 tone indices (0..17), appending trailing NUL idle
/// characters so the receiver's FEC/interleaver pipeline flushes.
pub fn encode_thor16_symbols(text: &[u8]) -> Vec<u8> {
    encode_thor_symbols(text, ThorVariant::Thor16)
}

/// Encode text into tone indices for a THOR variant (the tone sequence is
/// variant-independent; symbol duration and spacing differ at the modem).
pub fn encode_thor_symbols(text: &[u8], variant: ThorVariant) -> Vec<u8> {
    let (k, poly1, poly2, _) = variant.viterbi_params();
    let mask = ((1u32 << k) - 1) as usize;
    let mut output_table = vec![0u8; 1 << k];
    for (i, slot) in output_table.iter_mut().enumerate() {
        let state = i as u32;
        *slot = parity(poly1 & state) | (parity(poly2 & state) << 1);
    }
    let mut shreg = 0u32;
    let mut bitshreg = 0u8;
    let mut bitstate = 0usize;
    let mut interleaver = BitInterleaver::new(false, variant.interleave_depth());
    let mut prev_tone = 0usize;
    let mut tones = Vec::new();
    let mut send_bit = |bit: u8| {
        shreg = ((shreg << 1) | (bit & 1) as u32) & (mask as u32);
        let data = output_table[shreg as usize];
        for i in 0..2 {
            bitshreg = (bitshreg << 1) | ((data >> i) & 1);
            bitstate += 1;
            if bitstate == SYMBITS {
                let mut syms = [
                    (bitshreg >> 3) & 1,
                    (bitshreg >> 2) & 1,
                    (bitshreg >> 1) & 1,
                    bitshreg & 1,
                ];
                interleaver.symbols(&mut syms);
                let sym = ((syms[0] << 3) | (syms[1] << 2) | (syms[2] << 1) | syms[3]) as usize;
                let tone = (prev_tone + 2 + sym) % NUMTONES;
                prev_tone = tone;
                tones.push(tone as u8);
                bitstate = 0;
                bitshreg = 0;
            }
        }
    };
    for &byte in text {
        for ch in MFSK_VARICODE[byte as usize].bytes() {
            send_bit(ch - b'0');
        }
    }
    // Idle NUL characters flush the varicode/FEC/interleaver pipeline.
    let idle_chars = if variant.interleave_depth() > 10 {
        80
    } else {
        16
    };
    for _ in 0..idle_chars {
        for ch in MFSK_VARICODE[0].bytes() {
            send_bit(ch - b'0');
        }
    }
    tones
}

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

struct Viterbi {
    output: Vec<u8>,
    metrics: Vec<i32>,
    history: Vec<u16>,
    sequence: [u16; PATHMEM],
    nstates: usize,
    traceback: usize,
    ptr: usize,
}

impl Viterbi {
    fn new(k: usize, poly1: u32, poly2: u32, traceback: usize) -> Self {
        let size = 1usize << k;
        let nstates = size >> 1;
        let mut output = vec![0u8; size];
        for (i, slot) in output.iter_mut().enumerate() {
            let state = i as u32;
            *slot = parity(poly1 & state) | (parity(poly2 & state) << 1);
        }
        Self {
            output,
            metrics: vec![0i32; PATHMEM * nstates],
            history: vec![0u16; PATHMEM * nstates],
            sequence: [0u16; PATHMEM],
            nstates,
            traceback,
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

    fn decode(&mut self, sym0: u8, sym1: u8) -> u8 {
        let currptr = self.ptr;
        let prevptr = (currptr + PATHMEM - 1) % PATHMEM;
        let met = [
            Self::mettab(0, sym1) + Self::mettab(0, sym0),
            Self::mettab(0, sym1) + Self::mettab(1, sym0),
            Self::mettab(1, sym1) + Self::mettab(0, sym0),
            Self::mettab(1, sym1) + Self::mettab(1, sym0),
        ];
        let nstates = self.nstates;
        let prev_base = prevptr * nstates;
        let curr_base = currptr * nstates;
        let mut first_metric = 0i32;
        for n in 0..nstates {
            let s0 = n;
            let s1 = n + nstates;
            let p0 = s0 >> 1;
            let p1 = s1 >> 1;
            let m0 = self.metrics[prev_base + p0] + met[self.output[s0] as usize];
            let m1 = self.metrics[prev_base + p1] + met[self.output[s1] as usize];
            if n == 0 {
                first_metric = if m0 > m1 { m0 } else { m1 };
            }
            if m0 > m1 {
                self.metrics[curr_base + n] = m0;
                self.history[curr_base + n] = p0 as u16;
            } else {
                self.metrics[curr_base + n] = m1;
                self.history[curr_base + n] = p1 as u16;
            }
        }
        self.ptr = (self.ptr + 1) % PATHMEM;
        if first_metric.abs() > (1 << 28) {
            let offset = first_metric;
            for v in self.metrics.iter_mut() {
                *v -= offset;
            }
        }
        // Traceback (chunk size 1).
        let mut p = (self.ptr + PATHMEM - 1) % PATHMEM;
        let row_base = p * nstates;
        let mut best_state = 0usize;
        let mut best_metric = i32::MIN;
        for i in 0..nstates {
            let m = self.metrics[row_base + i];
            if m > best_metric {
                best_metric = m;
                best_state = i;
            }
        }
        self.sequence[p] = best_state as u16;
        for _ in 0..self.traceback {
            let prev = (p + PATHMEM - 1) % PATHMEM;
            let hist = self.history[p * nstates + self.sequence[p] as usize];
            self.sequence[prev] = hist;
            p = prev;
        }
        (self.sequence[p] & 1) as u8
    }
}

#[derive(Clone, Copy)]
struct Lock {
    tone_base_f: f64,
    spacing_bins_f: f64,
}

pub struct Thor16Decoder {
    config: Thor16Config,
    resampler: StreamResampler,
    buf: Vec<f32>,
    buf_base: u64,
    lock: Option<Lock>,
    next_symbol: u64,
    prev_tone: usize,
    interleaver: BitInterleaver,
    viterbi: Viterbi,
    symbolpair: [u8; 2],
    symcounter: u8,
    datashreg: u32,
    line: String,
    line_start: Option<f64>,
    last_char_time: f64,
}

impl Thor16Decoder {
    pub fn new(sample_rate: f64, config: &Thor16Config) -> Self {
        Self {
            config: config.clone(),
            resampler: StreamResampler::new(sample_rate.max(4000.0), config.variant.audio_rate()),
            buf: Vec::new(),
            buf_base: 0,
            lock: None,
            next_symbol: 0,
            prev_tone: 0,
            interleaver: BitInterleaver::new(true, config.variant.interleave_depth()),
            viterbi: {
                let (k, poly1, poly2, traceback) = config.variant.viterbi_params();
                Viterbi::new(k, poly1, poly2, traceback)
            },
            symbolpair: [0; 2],
            symcounter: 0,
            datashreg: 1,
            line: String::new(),
            line_start: None,
            last_char_time: 0.0,
        }
    }

    fn slice_spectra(&self, n_slices: usize) -> Vec<Vec<(f32, f32)>> {
        let symlen = self.config.variant.symbol_len();
        let fft_len = (symlen * 2).next_power_of_two();
        let slice_step = symlen / SLICES_PER_SYMBOL;
        let mut spectra = Vec::with_capacity(n_slices);
        let mut re = vec![0.0f32; fft_len];
        let mut im = vec![0.0f32; fft_len];
        for s in 0..n_slices {
            let base = s * slice_step;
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

    fn try_acquire(&mut self) -> bool {
        let symlen = self.config.variant.symbol_len();
        let fft_len = (symlen * 2).next_power_of_two();
        let slice_step = symlen / SLICES_PER_SYMBOL;
        let acq_symbols = self.config.variant.acquisition_symbols();
        let acq_len = acq_symbols * symlen;
        if self.buf.len() < acq_len {
            return false;
        }
        let n_slices = (acq_len - symlen) / slice_step + 1;
        let spectra = self.slice_spectra(n_slices);
        let audio_rate = self.config.variant.audio_rate();
        let bin_hz = audio_rate / fft_len as f64;
        let spacing_bins_f = self.config.variant.tone_spacing_hz() / bin_hz;
        let center_bin = (self.config.center_hz / bin_hz).round() as i32;
        let base0_f = center_bin as f64 - 8.5 * spacing_bins_f;
        let margin = self.config.freq_margin_bins.max(0);
        let max_k = ((n_slices - 1) / SLICES_PER_SYMBOL).min(acq_symbols);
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
                    for tone in 0..NUMTONES {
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
                        slot.1 = r * slice_step;
                    }
                    if score > max_score {
                        max_score = score;
                    }
                }
            }
        }
        let threshold = max_score * 0.97;
        let mut order: Vec<i32> = (-margin..=margin).collect();
        order.sort_by_key(|q| q.abs());
        let mut chosen = None;
        for q in order {
            let (score, phase) = q_scores[(q + margin) as usize];
            if score >= threshold {
                chosen = Some((q, phase, score));
                break;
            }
        }
        let Some((best_q, best_phase, _score)) = chosen else {
            return false;
        };
        if max_score < 0.34 {
            let drop = (4 * symlen).min(self.buf.len());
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

    fn process_symbol(&mut self, window: &[f32], sample_start: u64, out: &mut Vec<Thor16Message>) {
        let lock = match self.lock {
            Some(l) => l,
            None => return,
        };
        let symlen = self.config.variant.symbol_len();
        let fft_len = (symlen * 2).next_power_of_two();
        let mut re = vec![0.0f32; fft_len];
        let mut im = vec![0.0f32; fft_len];
        for j in 0..symlen {
            re[j] = window[j];
        }
        fft(&mut re, &mut im);
        let mut best_tone = 0usize;
        let mut best_mag = -1.0f32;
        for tone in 0..NUMTONES {
            let bin = (lock.tone_base_f + lock.spacing_bins_f * tone as f64).round() as i32;
            if bin >= 0 && (bin as usize) < fft_len / 2 + 1 {
                let b = bin as usize;
                let mag = (re[b] * re[b] + im[b] * im[b]).sqrt();
                if mag > best_mag {
                    best_mag = mag;
                    best_tone = tone;
                }
            }
        }
        let tone = best_tone;
        let prev = self.prev_tone;
        self.prev_tone = tone;
        let delta = (tone + NUMTONES - prev) % NUMTONES;
        let c = (delta + NUMTONES - 2) % NUMTONES;
        let mut symbols = [128u8; SYMBITS];
        if c < 16 {
            for k in 0..SYMBITS {
                let bit = (c >> (SYMBITS - k - 1)) & 1;
                symbols[k] = if bit != 0 { 255 } else { 0 };
            }
        }
        self.interleaver.symbols(&mut symbols);
        for &sym in symbols.iter() {
            self.symbolpair[0] = self.symbolpair[1];
            self.symbolpair[1] = sym;
            self.symcounter = if self.symcounter != 0 { 0 } else { 1 };
            if self.symcounter != 0 {
                continue;
            }
            let bit = self.viterbi.decode(self.symbolpair[0], self.symbolpair[1]);
            self.recv_bit(bit, sample_start, out);
        }
        let time_s = sample_start as f64 / self.config.variant.audio_rate();
        let idle_timeout = (15.0 * self.config.variant.symbol_len() as f64
            / self.config.variant.audio_rate())
        .max(1.5);
        if !self.line.is_empty() && time_s - self.last_char_time > idle_timeout {
            let text = std::mem::take(&mut self.line);
            let start = self.line_start.take().unwrap_or(time_s);
            if !text.trim().is_empty() {
                out.push(Thor16Message {
                    time_s: start,
                    text,
                });
            }
        }
    }

    fn recv_bit(&mut self, bit: u8, sample_start: u64, out: &mut Vec<Thor16Message>) {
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
        let time_s = sample_start as f64 / self.config.variant.audio_rate();
        match c {
            b'\r' | b'\n' => {
                if !self.line.is_empty() {
                    let text = std::mem::take(&mut self.line);
                    let start = self.line_start.take().unwrap_or(time_s);
                    if !text.trim().is_empty() {
                        out.push(Thor16Message {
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
                    out.push(Thor16Message {
                        time_s: start,
                        text,
                    });
                }
            }
            _ => {}
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Thor16Message> {
        let mut out = Vec::new();
        let converted = self.resampler.push(samples);
        self.buf.extend_from_slice(&converted);
        let symlen = self.config.variant.symbol_len();
        let acq_symbols = self.config.variant.acquisition_symbols();
        let acq_len = acq_symbols * symlen;
        if self.lock.is_none() {
            while self.buf.len() >= acq_len {
                if self.try_acquire() {
                    break;
                }
            }
        }
        if self.lock.is_some() {
            loop {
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

    pub fn flush(&mut self) -> Vec<Thor16Message> {
        let mut out = Vec::new();
        if !self.line.is_empty() && !self.line.trim().is_empty() {
            let text = std::mem::take(&mut self.line);
            let time_s = self.line_start.take().unwrap_or(0.0);
            out.push(Thor16Message { time_s, text });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(text: &[u8], config: &Thor16Config, fs: f64, lead_samples: usize) -> Vec<f32> {
        let tones = encode_thor_symbols(text, config.variant);
        let rate = config.variant.symbol_rate();
        let sep = (fs / rate).round() as usize;
        let total = lead_samples + tones.len() * sep + 1024;
        let mut audio = vec![0.0f32; total];
        let mut phase = 0.0f64;
        let two_pi = 2.0 * std::f64::consts::PI;
        let spacing = config.variant.tone_spacing_hz();
        for (k, &tone) in tones.iter().enumerate() {
            let freq = config.center_hz + (tone as f64 - 8.5) * spacing;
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
    fn decodes_synthetic_thor_messages() {
        for variant in [
            ThorVariant::Thor16,
            ThorVariant::Thor5,
            ThorVariant::Thor8,
            ThorVariant::Thor4,
            ThorVariant::Thor11,
            ThorVariant::Thor22,
            ThorVariant::ThorMicro,
            ThorVariant::Thor25x4,
            ThorVariant::Thor50x1,
            ThorVariant::Thor50x2,
            ThorVariant::Thor100,
        ] {
            let config = Thor16Config {
                variant,
                ..Thor16Config::default()
            };
            let fs = variant.audio_rate();
            let audio = synth(b"CQ DE K1ABC\r", &config, fs, 41);
            let mut decoder = Thor16Decoder::new(fs, &config);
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
                "{variant:?} decoded messages: {messages:?}"
            );
        }
    }
}
