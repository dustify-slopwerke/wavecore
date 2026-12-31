//! VDL Mode 2 receive decoder for complex baseband IQ.
//!
//! VDL2 is 10.5 ksym/s D8PSK (31.5 kbit/s) with a 16-symbol preamble.  The
//! demodulator low-passes and resamples IQ to 105 kHz (10 samples/symbol),
//! acquires the preamble using the published cumulative phase pattern and
//! linear-regression frequency estimate, differentially decodes Gray-mapped
//! phase changes into 3-bit symbols, descrambles the stream with the
//! x^15+x+1 LFSR (seed 0x6959), corrects/decodes the 25-bit header Hamming
//! code, pulls data/FEC blocks, corrects/validates each block with the
//! VDL2 Reed-Solomon RS(255,249) code over GF(256) (generator polynomial
//! 0x187, first consecutive root 120, shortened parity treated as erasures),
//! de-interleaves the data blocks, removes HDLC bit stuffing and parses AVLC
//! frames (addresses, control, FCS, ACARS marker).

use crate::crc::frame_crc_ok;
use crate::rs_gf::RsGf;

#[cfg(test)]
const SYMBOL_RATE: f64 = 10_500.0;
const SPB: usize = 10; // samples per symbol after resampling
const FS_DEMOD: f64 = 105_000.0;
const SYNC_SKIP: usize = 3;
const SYNC_THRESHOLD: f32 = 4.0;
const PHERR_MAX: f32 = 1000.0;
const ARITY: usize = 8;
const HEADER_LEN: usize = 25;
const HDRFECLEN: usize = 5;
const TRLEN: usize = 17;
const RS_N: usize = 255;
const RS_K: usize = 249;
const RS_POLY: u32 = 0x187;
const RS_FCR: usize = 120;
const RS_ROOTS: usize = RS_N - RS_K;
const LFSR_IV: u16 = 0x6959;
const GRAY: [u8; ARITY] = [0, 1, 3, 2, 6, 7, 5, 4];
const PREAMBLE_PHASES: [f32; 16] = [
    0.0,
    3.0 * std::f32::consts::FRAC_PI_4,
    -3.0 * std::f32::consts::FRAC_PI_4,
    1.0 * std::f32::consts::FRAC_PI_4,
    1.0 * std::f32::consts::FRAC_PI_4,
    2.0 * std::f32::consts::FRAC_PI_4,
    0.0,
    4.0 * std::f32::consts::FRAC_PI_4,
    -3.0 * std::f32::consts::FRAC_PI_4,
    4.0 * std::f32::consts::FRAC_PI_4,
    -2.0 * std::f32::consts::FRAC_PI_4,
    3.0 * std::f32::consts::FRAC_PI_4,
    1.0 * std::f32::consts::FRAC_PI_4,
    -2.0 * std::f32::consts::FRAC_PI_4,
    -3.0 * std::f32::consts::FRAC_PI_4,
    0.0,
];
const H_MATRIX: [u32; 5] = [0x1FFF0, 0x7E1FE8, 0x18E61E4, 0x1B6A662, 0x0D3CAA1];
const SYNDTABLE: [u32; 32] = [
    0x0, 0x1, 0x2, 0x800004, 0x4, 0x800002, 0x1000000, 0x800000, 0x8, 0x400000, 0x200000, 0x100000,
    0x80000, 0x1100000, 0x40000, 0x20000, 0x10, 0x10000, 0x804000, 0x8000, 0x808000, 0x4000,
    0x2000, 0x1010000, 0x1000, 0x800, 0x400, 0x200, 0x100, 0x80, 0x40, 0x20,
];

#[derive(Clone, Debug, Default)]
pub struct Vdl2Frame {
    /// Seconds from the start of the supplied IQ to the burst.
    pub time_s: f64,
    pub src: u32,
    pub src_type: u8,
    pub dst: u32,
    pub dst_type: u8,
    pub control: u8,
    pub frame_type: String,
    pub payload: Vec<u8>,
    /// Printable text extracted from ACARS payloads, when present.
    pub text: Option<String>,
    pub summary: String,
    pub fields: Vec<(String, String)>,
    /// Number of Reed-Solomon symbol errors corrected in this burst.
    pub corrected_symbols: usize,
}

fn parity(v: u32) -> u32 {
    (v.count_ones() & 1) as u32
}

fn reverse_bits(mut v: u32, bits: u32) -> u32 {
    let mut out = 0u32;
    for _ in 0..bits {
        out = (out << 1) | (v & 1);
        v >>= 1;
    }
    out
}

fn decode_header(header: u32) -> (u32, u32) {
    let mut word = header & ((1 << (TRLEN + HDRFECLEN)) - 1);
    let mut syndrome = 0u32;
    for i in 0..HDRFECLEN {
        syndrome |= parity(word & H_MATRIX[i]) << (HDRFECLEN - 1 - i);
    }
    word ^= SYNDTABLE[syndrome as usize];
    (word, syndrome)
}

fn fec_octet_count(len: usize) -> usize {
    if len < 3 {
        0
    } else if len < 31 {
        2
    } else if len < 68 {
        4
    } else {
        6
    }
}

fn deinterleave_into(
    input: &[u8],
    rows: usize,
    cols: usize,
    fillwidth: usize,
    offset: usize,
    out: &mut [Vec<u8>],
) -> Option<()> {
    if rows == 0 || cols == 0 || fillwidth == 0 || input.is_empty() || out.len() < rows {
        return None;
    }
    if out[..rows].iter().any(|row| row.len() != cols) {
        return None;
    }
    let len = input.len();
    let mut last_row_len = len % fillwidth;
    if last_row_len == 0 {
        last_row_len = fillwidth;
    }
    if fillwidth + offset > cols || len > rows * fillwidth {
        return None;
    }
    if rows > 1 && len.saturating_sub(last_row_len) < (rows - 1) * fillwidth {
        return None;
    }
    if last_row_len == 0 && len / fillwidth < rows {
        return None;
    }
    let mut row = 0usize;
    let mut col = offset;
    let last_row_len = last_row_len + offset;
    for &byte in input {
        if row == rows - 1 && col >= last_row_len {
            out[row][col] = 0;
            row = 0;
            col += 1;
        }
        if col >= cols {
            return None;
        }
        out[row][col] = byte;
        row += 1;
        if row == rows {
            row = 0;
            col += 1;
        }
    }
    Some(())
}

/// Verify (and, where possible, correct) the Reed-Solomon FEC on each
/// de-interleaved block.  Shortened blocks carry fewer than six parity
/// octets; the missing parity positions are treated as erasures.
fn correct_block(rs: &RsGf, block: &mut [u8], fec_octets: usize) -> Option<usize> {
    if fec_octets == 0 {
        // Shortened last block with fewer than three data octets carries no
        // parity at all.
        return Some(0);
    }
    let erasures: Vec<usize> = (RS_K + fec_octets..RS_N).collect();
    match rs.decode_with_erasures(block, &erasures) {
        Some(locs) => {
            let corrected = locs.len().saturating_sub(erasures.len());
            (corrected <= 3).then_some(corrected)
        }
        None => None,
    }
}

fn unpack_lsb_bytes(bits: &[u8], start: &mut usize, count: usize) -> Option<Vec<u8>> {
    if *start + count * 8 > bits.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut byte = 0u8;
        for j in 0..8 {
            byte |= (bits[*start] & 1) << j;
            *start += 1;
        }
        out.push(byte);
    }
    Some(out)
}

fn append_lsb_bits(out: &mut Vec<u8>, bytes: &[u8]) {
    for &byte in bytes {
        for j in 0..8 {
            out.push((byte >> j) & 1);
        }
    }
}

/// Extract HDLC frames from a bit stream (bit stuffing and flags), mirroring
/// the VDL2 AVLC framing.
fn copy_frames(src: &[u8]) -> Option<Vec<Vec<u8>>> {
    fn finish(frames: Vec<Vec<u8>>) -> Option<Vec<Vec<u8>>> {
        if frames.is_empty() {
            None
        } else {
            Some(frames)
        }
    }
    let mut frames = Vec::new();
    let mut start = 0usize;
    loop {
        let mut dst = vec![0u8; src.len()];
        let mut end = 0usize;
        let mut ones = 0i32;
        let mut i = start;
        let mut j = 0usize;
        let mut done = false;
        let mut restarted = false;
        while i < src.len() {
            let bit = src[i];
            if bit == 0 && ones == 5 {
                // Stuffed zero: drop it.
                ones = 0;
                i += 1;
                start = i;
                continue;
            }
            if bit == 1 {
                ones += 1;
                if ones > 6 {
                    return finish(frames);
                }
            }
            dst[j] = bit;
            if bit == 0 {
                if ones == 6 {
                    if j == 7 {
                        // Opening flag: skip it and restart.
                        start = i + 1;
                        restarted = true;
                        break;
                    } else {
                        if j < 7 {
                            return finish(frames);
                        }
                        end = j - 7;
                        start = i + 1;
                        done = true;
                        break;
                    }
                }
                ones = 0;
            }
            j += 1;
            end = j;
            i += 1;
            start = i;
        }
        if restarted {
            continue;
        }
        if !done {
            // Stream ended without a closing flag.
            if end == 0 {
                break;
            }
        }
        if end % 8 != 0 {
            return finish(frames);
        }
        let mut packed = Vec::with_capacity(end / 8);
        for chunk in dst[..end].chunks(8) {
            let mut byte = 0u8;
            for (k, &bit) in chunk.iter().enumerate() {
                byte |= (bit & 1) << k;
            }
            packed.push(byte);
        }
        frames.push(packed);
        if start >= src.len() {
            break;
        }
    }
    Some(frames)
}

fn parse_dlc_addr(buf: &[u8]) -> u32 {
    if buf.len() < 4 {
        return 0;
    }
    // Each of the four octets carries 7 address bits; its LSB is ignored.
    let raw = ((buf[0] >> 1) as u32)
        | (((buf[1] >> 1) as u32) << 7)
        | (((buf[2] >> 1) as u32) << 14)
        | (((buf[3] >> 1) as u32) << 21);
    reverse_bits(raw, 28) & 0x0FFF_FFFF
}

fn parse_avlc(frame: &[u8], time_s: f64) -> Option<Vdl2Frame> {
    if frame.len() < 11 || !frame_crc_ok(frame) {
        return None;
    }
    let body = &frame[..frame.len() - 2];
    if body.len() < 9 {
        return None;
    }
    let dst_val = parse_dlc_addr(&body[0..4]);
    let src_val = parse_dlc_addr(&body[4..8]);
    let control = body[8];
    let payload = body[9..].to_vec();
    let src = src_val & 0x00FF_FFFF;
    let dst = dst_val & 0x00FF_FFFF;
    let src_type = ((src_val >> 24) & 0x7) as u8;
    let dst_type = ((dst_val >> 24) & 0x7) as u8;
    let frame_type = if control & 1 == 0 {
        format!(
            "I ss={} rs={} poll={}",
            (control >> 1) & 7,
            (control >> 5) & 7,
            (control >> 4) & 1
        )
    } else if control & 3 == 1 {
        let sfunc = (control >> 2) & 3;
        let names = ["RR", "RNR", "REJ", "SREJ"];
        format!(
            "S {} pf={} rs={}",
            names[sfunc as usize],
            (control >> 4) & 1,
            (control >> 5) & 7
        )
    } else {
        // Clear the P/F bit, then map the 6-bit U-frame modifier.
        let mfunc = (control & 0xEF) >> 2;
        let name = match mfunc {
            0x00 => "UI",
            0x03 => "DM",
            0x10 => "DISC",
            0x18 => "UA",
            0x21 => "FRMR",
            0x2B => "XID",
            0x38 => "TEST",
            _ => "U",
        };
        format!("U {name} pf={}", (control >> 4) & 1)
    };
    let mut text = None;
    if control & 1 == 0
        && payload.len() > 3
        && payload[0] == 0xFF
        && payload[1] == 0xFF
        && payload[2] == 0x01
    {
        let acars = &payload[3..];
        let printable: String = acars
            .iter()
            .map(|&b| {
                if (0x20..=0x7E).contains(&b) {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        if printable.len() >= 4 {
            text = Some(printable.trim_matches('.').to_owned());
        }
    }
    let mut fields = vec![
        ("Source".to_owned(), format!("{src:06X} (type {src_type})")),
        (
            "Destination".to_owned(),
            format!("{dst:06X} (type {dst_type})"),
        ),
        ("Control".to_owned(), format!("0x{control:02X}")),
        ("Frame type".to_owned(), frame_type.clone()),
        ("Payload".to_owned(), hex(&payload)),
    ];
    if let Some(t) = &text {
        fields.insert(0, ("ACARS text".to_owned(), t.clone()));
    }
    let summary = if let Some(t) = &text {
        format!("{src:06X} > {dst:06X} {t}")
    } else {
        format!(
            "{src:06X} > {dst:06X} {frame_type} ({} bytes)",
            payload.len()
        )
    };
    Some(Vdl2Frame {
        time_s,
        src,
        src_type,
        dst,
        dst_type,
        control,
        frame_type,
        payload,
        text,
        summary,
        fields,
        corrected_symbols: 0,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}

fn lowpass_complex(samples: &[(f32, f32)], sample_rate: f64, cutoff_hz: f64) -> Vec<(f32, f32)> {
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
    let mut out = Vec::with_capacity(samples.len());
    let mut state = vec![(0.0f32, 0.0f32); taps];
    let mut pos = 0usize;
    for &s in samples {
        state[pos] = s;
        pos = if pos + 1 == taps { 0 } else { pos + 1 };
        let mut acc = (0.0f64, 0.0f64);
        let mut idx = if pos == 0 { taps - 1 } else { pos - 1 };
        for &tap in &h {
            acc.0 += state[idx].0 as f64 * tap;
            acc.1 += state[idx].1 as f64 * tap;
            idx = if idx == 0 { taps - 1 } else { idx - 1 };
        }
        out.push((acc.0 as f32, acc.1 as f32));
    }
    out
}

fn resample_complex(input: &[(f32, f32)], input_rate: f64, output_rate: f64) -> Vec<(f32, f32)> {
    if (input_rate - output_rate).abs() < 1.0 {
        return input.to_vec();
    }
    let step = input_rate / output_rate;
    let out_len = (input.len() as f64 * output_rate / input_rate).floor() as usize;
    let at = |i: i64| -> (f32, f32) {
        if i < 0 || i as usize >= input.len() {
            (0.0, 0.0)
        } else {
            input[i as usize]
        }
    };
    let mut out = Vec::with_capacity(out_len);
    for k in 0..out_len {
        let pos = k as f64 * step;
        let i = pos.floor() as i64;
        let t = (pos - i as f64) as f32;
        let cubic = |p0: f32, p1: f32, p2: f32, p3: f32| -> f32 {
            let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
            let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
            let c = -0.5 * p0 + 0.5 * p2;
            ((a * t + b) * t + c) * t + p1
        };
        let (a0, b0) = at(i - 1);
        let (a1, b1) = at(i);
        let (a2, b2) = at(i + 1);
        let (a3, b3) = at(i + 2);
        out.push((cubic(a0, a1, a2, a3), cubic(b0, b1, b2, b3)));
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum DemodState {
    Init,
    Sync,
}

#[derive(Clone, Copy, PartialEq)]
enum DecoderState {
    Idle,
    Header,
    Data,
}

struct Demod {
    syncbuf: [f32; 16 * SPB],
    syncbufidx: usize,
    sclk: i32,
    pherr: [f32; 3],
    prev_dphi: f32,
    prev_phi: f32,
    dphi: f32,
    demod_state: DemodState,
    decoder_state: DecoderState,
    bits: Vec<u8>,
    bit_start: usize,
    bit_end: usize,
    descrambler_pos: usize,
    lfsr: u16,
    requested_bits: usize,
    datalen: usize,
    datalen_octets: usize,
    num_blocks: usize,
    fec_octets: usize,
    last_block_len: usize,
    samplenum: u64,
    frames: Vec<Vdl2Frame>,
    burst_start_sample: u64,
}

impl Demod {
    fn new() -> Self {
        Self {
            syncbuf: [0.0; 16 * SPB],
            syncbufidx: 0,
            sclk: 0,
            pherr: [PHERR_MAX; 3],
            prev_dphi: 0.0,
            prev_phi: 0.0,
            dphi: 0.0,
            demod_state: DemodState::Init,
            decoder_state: DecoderState::Header,
            bits: vec![0u8; 32768],
            bit_start: 0,
            bit_end: 0,
            descrambler_pos: 0,
            lfsr: LFSR_IV,
            requested_bits: HEADER_LEN,
            datalen: 0,
            datalen_octets: 0,
            num_blocks: 0,
            fec_octets: 0,
            last_block_len: 0,
            samplenum: 0,
            frames: Vec::new(),
            burst_start_sample: 0,
        }
    }

    fn reset_demod(&mut self) {
        self.sclk = 0;
        self.demod_state = DemodState::Init;
        self.pherr[1] = PHERR_MAX;
        self.pherr[2] = PHERR_MAX;
        self.reset_decoder();
    }

    fn reset_decoder(&mut self) {
        self.decoder_state = DecoderState::Header;
        self.requested_bits = HEADER_LEN;
        self.bit_start = 0;
        self.bit_end = 0;
        self.descrambler_pos = 0;
    }

    fn append_msb(&mut self, value: u8, numbits: usize) {
        for i in (0..numbits).rev() {
            if self.bit_end < self.bits.len() {
                self.bits[self.bit_end] = (value >> i) & 1;
                self.bit_end += 1;
            }
        }
    }

    fn descramble(&mut self) {
        if self.descrambler_pos < self.bit_start {
            self.descrambler_pos = self.bit_start;
        }
        let mut lfsr = self.lfsr;
        while self.descrambler_pos < self.bit_end {
            let bit = ((lfsr ^ (lfsr >> 14)) & 1) as u8;
            lfsr = (lfsr >> 1) | ((bit as u16) << 14);
            self.bits[self.descrambler_pos] ^= bit;
            self.descrambler_pos += 1;
        }
        self.lfsr = lfsr;
    }

    fn read_word_msb(&mut self, numbits: usize) -> Option<u32> {
        if self.bit_start + numbits > self.bit_end {
            return None;
        }
        let mut value = 0u32;
        for _ in 0..numbits {
            value = (value << 1) | self.bits[self.bit_start] as u32;
            self.bit_start += 1;
        }
        Some(value)
    }

    fn got_sync(&mut self) -> bool {
        // Cumulative phase pattern of the 16-symbol VDL2 preamble.
        let mut errvec = [0.0f32; 16];
        let mut unwrap = 0.0f32;
        let idx_of = |i: usize| -> usize { (self.syncbufidx + (i + 1) * SPB) % (16 * SPB) };
        let first = self.syncbuf[idx_of(0)] - PREAMBLE_PHASES[0];
        let mut mean = first;
        errvec[0] = first;
        let mut prev_err = first;
        for i in 1..16 {
            let cur = self.syncbuf[idx_of(i)] - PREAMBLE_PHASES[i];
            let diff = cur - prev_err;
            prev_err = cur;
            if diff > std::f32::consts::PI {
                unwrap -= 2.0 * std::f32::consts::PI;
            } else if diff < -std::f32::consts::PI {
                unwrap += 2.0 * std::f32::consts::PI;
            }
            errvec[i] = cur + unwrap;
            mean += errvec[i];
        }
        mean /= 16.0;
        for value in &mut errvec {
            *value -= mean;
        }
        // Linear regression for frequency error.
        let mut sum_x = 0.0f32;
        for i in 0..16 {
            sum_x += i as f32;
        }
        let mean_x = sum_x / 16.0;
        let mut denom = 0.0f32;
        let mut numer = 0.0f32;
        for i in 0..16 {
            let x = i as f32 - mean_x;
            denom += x * x;
            numer += x * errvec[i];
        }
        let freq_err = if denom > 0.0 { numer / denom } else { 0.0 };
        let mut err_sq = 0.0f32;
        for i in 0..16 {
            let e = errvec[i] - freq_err * (i as f32 - mean_x);
            err_sq += e * e;
        }
        self.pherr[0] = err_sq;
        if self.pherr[1] < SYNC_THRESHOLD && self.pherr[0] > self.pherr[1] {
            // Parabolic vertex fit for symbol clock alignment.
            let d = SYNC_SKIP as f32;
            let x = self.sclk as f32;
            let (y1, y2, y3) = (self.pherr[2], self.pherr[1], self.pherr[0]);
            let denom = d * 2.0 * d * (-d);
            let a = if denom.abs() > 1e-12 {
                (x * (y2 - y1) + (x - d) * (y1 - y3) + (x - 2.0 * d) * (y3 - y2)) / denom
            } else {
                0.0
            };
            let b = if denom.abs() > 1e-12 {
                (x * x * (y1 - y2)
                    + (x - d) * (x - d) * (y3 - y1)
                    + (x - 2.0 * d) * (x - 2.0 * d) * (y2 - y3))
                    / denom
            } else {
                0.0
            };
            let vertex_x = if a.abs() > 1e-12 { -b / (2.0 * a) } else { 0.0 };
            self.sclk = -vertex_x.round() as i32;
            let sp = (self.syncbufidx as i32 - self.sclk).rem_euclid(16 * SPB as i32) as usize;
            self.prev_phi = self.syncbuf[sp];
            self.dphi = self.prev_dphi;
            self.pherr[1] = PHERR_MAX;
            self.pherr[2] = PHERR_MAX;
            self.burst_start_sample = self.samplenum;
            return true;
        }
        self.pherr[2] = self.pherr[1];
        self.pherr[1] = self.pherr[0];
        self.prev_dphi = freq_err;
        false
    }

    fn decode_burst(&mut self, sample_pos: u64) {
        match self.decoder_state {
            DecoderState::Header => {
                self.lfsr = LFSR_IV;
                self.descramble();
                let Some(header) = self.read_word_msb(HEADER_LEN) else {
                    self.decoder_state = DecoderState::Idle;
                    return;
                };
                let (decoded, syndrome) = decode_header(header);
                if decoded & ((1 << (TRLEN + HDRFECLEN)) - 1) != decoded {
                    self.decoder_state = DecoderState::Idle;
                    return;
                }
                let lenbits = decoded >> HDRFECLEN;
                let datalen = reverse_bits(lenbits & 0x1FFFF, 17) as usize;
                if (syndrome != 0 && datalen > 0x1FFF) || datalen > 0x3FFF {
                    self.decoder_state = DecoderState::Idle;
                    return;
                }
                self.datalen = datalen;
                self.datalen_octets = datalen.div_ceil(8);
                let mut num_blocks = self.datalen_octets / RS_K;
                let mut fec_octets = num_blocks * (RS_N - RS_K);
                let mut last_len = self.datalen_octets % RS_K;
                if last_len != 0 {
                    num_blocks += 1;
                }
                fec_octets += fec_octet_count(last_len);
                if last_len == 0 {
                    last_len = RS_K;
                }
                self.last_block_len = last_len;
                self.num_blocks = num_blocks;
                self.fec_octets = fec_octets;
                if fec_octets == 0 {
                    self.decoder_state = DecoderState::Idle;
                    return;
                }
                self.requested_bits = 8 * (self.datalen_octets + self.fec_octets);
                self.decoder_state = DecoderState::Data;
            }
            DecoderState::Data => {
                self.descramble();
                let mut pos = self.bit_start;
                let Some(data) = unpack_lsb_bytes(&self.bits, &mut pos, self.datalen_octets) else {
                    self.decoder_state = DecoderState::Idle;
                    return;
                };
                let Some(fec) = unpack_lsb_bytes(&self.bits, &mut pos, self.fec_octets) else {
                    self.decoder_state = DecoderState::Idle;
                    return;
                };
                let mut blocks = vec![vec![0u8; RS_N]; self.num_blocks];
                if deinterleave_into(&data, self.num_blocks, RS_N, RS_K, 0, &mut blocks).is_none() {
                    self.decoder_state = DecoderState::Idle;
                    return;
                }
                // A last block shorter than 3 octets carries no parity, so its
                // row has no FEC contribution to de-interleave.
                let last_fec = fec_octet_count(self.last_block_len);
                let fec_rows = if last_fec == 0 {
                    self.num_blocks.saturating_sub(1)
                } else {
                    self.num_blocks
                };
                if fec_rows > 0
                    && deinterleave_into(&fec, fec_rows, RS_N, RS_ROOTS, RS_K, &mut blocks)
                        .is_none()
                {
                    self.decoder_state = DecoderState::Idle;
                    return;
                }
                let rs = RsGf::new(8, RS_POLY, RS_FCR, RS_ROOTS);
                let mut corrected_symbols = 0usize;
                for (r, block) in blocks.iter_mut().enumerate() {
                    let fec_count = if r + 1 == self.num_blocks {
                        last_fec
                    } else {
                        RS_ROOTS
                    };
                    let Some(corrected) = correct_block(&rs, block, fec_count) else {
                        self.decoder_state = DecoderState::Idle;
                        return;
                    };
                    corrected_symbols += corrected;
                }
                let mut payload_bits: Vec<u8> = Vec::new();
                for (r, block) in blocks.iter().enumerate() {
                    let count = if r + 1 == self.num_blocks {
                        self.last_block_len
                    } else {
                        RS_K
                    };
                    append_lsb_bits(&mut payload_bits, &block[..count.min(block.len())]);
                }
                if self.datalen < payload_bits.len() {
                    payload_bits.truncate(self.datalen);
                }
                if let Some(frames) = copy_frames(&payload_bits) {
                    let time_s = self.burst_start_sample as f64 / FS_DEMOD;
                    for frame in frames {
                        if let Some(mut parsed) = parse_avlc(&frame, time_s) {
                            parsed.corrected_symbols = corrected_symbols;
                            self.frames.push(parsed);
                        }
                    }
                }
                let _ = sample_pos;
                self.decoder_state = DecoderState::Idle;
            }
            DecoderState::Idle => {}
        }
    }

    fn process_sample(&mut self, re: f32, im: f32) {
        self.samplenum += 1;
        if self.decoder_state == DecoderState::Idle {
            self.reset_demod();
        }
        match self.demod_state {
            DemodState::Init => {
                self.syncbufidx = (self.syncbufidx + 1) % (16 * SPB);
                self.syncbuf[self.syncbufidx] = im.atan2(re);
                self.sclk += 1;
                if self.sclk < SYNC_SKIP as i32 {
                    return;
                }
                self.sclk = 0;
                if self.got_sync() {
                    self.demod_state = DemodState::Sync;
                    self.reset_decoder();
                }
            }
            DemodState::Sync => {
                self.sclk += 1;
                if self.sclk < SPB as i32 {
                    return;
                }
                self.sclk = 0;
                let phi = im.atan2(re);
                let mut dphi = phi - self.prev_phi - self.dphi;
                while dphi < 0.0 {
                    dphi += 2.0 * std::f32::consts::PI;
                }
                while dphi >= 2.0 * std::f32::consts::PI {
                    dphi -= 2.0 * std::f32::consts::PI;
                }
                let idx =
                    ((dphi / std::f32::consts::FRAC_PI_4).round() as i32).rem_euclid(8) as usize;
                self.prev_phi = phi;
                self.append_msb(GRAY[idx], 3);
                if self.bit_end.saturating_sub(self.bit_start) >= self.requested_bits {
                    self.decode_burst(self.samplenum);
                }
            }
        }
    }

    fn finish(&mut self) {
        // Nothing buffered beyond the bitstream state.
    }
}

/// Decode VDL2 frames from complex baseband IQ at `sample_rate`.
pub fn decode_vdl2(iq: &[(f32, f32)], sample_rate: f64) -> Vec<Vdl2Frame> {
    if iq.is_empty() || sample_rate < 30_000.0 {
        return Vec::new();
    }
    // The channeliser has already band-limited IQ arriving near the demod
    // rate; apply the 8 kHz anti-alias filter only when decimating from a
    // higher input rate.
    let filtered = if sample_rate > 130_000.0 {
        lowpass_complex(iq, sample_rate, 8_000.0)
    } else {
        iq.to_vec()
    };
    let baseband = resample_complex(&filtered, sample_rate, FS_DEMOD);
    let mut demod = Demod::new();
    for &(re, im) in &baseband {
        demod.process_sample(re, im);
    }
    demod.finish();
    demod.frames
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_DST: [u8; 4] = [0x30, 0xF5, 0x41, 0x44];
    const TEST_SRC: [u8; 4] = [0x04, 0x12, 0x16, 0x6A];

    fn make_avlc(frame_payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&TEST_DST);
        body.extend_from_slice(&TEST_SRC);
        body.push(0x00); // I-frame
        body.extend_from_slice(frame_payload);
        let fcs = crate::crc::crc16_x25(&body);
        body.extend_from_slice(&fcs.to_le_bytes());
        body
    }

    fn frame_to_bits(frame: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let flag = [0u8, 1, 1, 1, 1, 1, 1, 0];
        out.extend_from_slice(&flag);
        let mut ones = 0;
        for &byte in frame {
            for j in 0..8 {
                let bit = (byte >> j) & 1;
                out.push(bit);
                if bit == 1 {
                    ones += 1;
                    if ones == 5 {
                        out.push(0);
                        ones = 0;
                    }
                } else {
                    ones = 0;
                }
            }
        }
        out.extend_from_slice(&flag);
        out
    }

    fn encode_vdl2(iq_payload: &[u8], sample_rate: f64) -> Vec<(f32, f32)> {
        encode_vdl2_corrupting(iq_payload, sample_rate, &[])
    }

    /// Encode a VDL2 burst with valid interleaved Reed-Solomon FEC.  Indices
    /// in `corrupt_symbols` select transmitted data/FEC bytes whose LSB is
    /// flipped on air to exercise the receiver's error correction.
    fn encode_vdl2_corrupting(
        iq_payload: &[u8],
        sample_rate: f64,
        corrupt_symbols: &[usize],
    ) -> Vec<(f32, f32)> {
        let frame = make_avlc(iq_payload);
        let frame_bits = frame_to_bits(&frame);
        let datalen = frame_bits.len();
        let data_octets = datalen.div_ceil(8);
        let mut data_bytes = vec![0u8; data_octets];
        for (i, &bit) in frame_bits.iter().enumerate() {
            if bit != 0 {
                data_bytes[i / 8] |= 1 << (i % 8);
            }
        }
        let last_len = data_octets % RS_K;
        let mut num_blocks = data_octets / RS_K;
        if last_len != 0 {
            num_blocks += 1;
        }
        let row_len = |r: usize| {
            if last_len != 0 && r + 1 == num_blocks {
                last_len
            } else {
                RS_K
            }
        };
        let mut blocks = vec![vec![0u8; RS_N]; num_blocks];
        let mut offset = 0usize;
        for (r, block) in blocks.iter_mut().enumerate() {
            let len = row_len(r);
            block[..len].copy_from_slice(&data_bytes[offset..offset + len]);
            offset += len;
        }
        let rs = RsGf::new(8, RS_POLY, RS_FCR, RS_ROOTS);
        let mut fec_counts = vec![0usize; num_blocks];
        for (r, block) in blocks.iter_mut().enumerate() {
            let parity = rs.encode(&block[..RS_K]);
            let count = if last_len != 0 && r + 1 == num_blocks {
                fec_octet_count(last_len)
            } else {
                RS_ROOTS
            };
            fec_counts[r] = count;
            block[RS_K..RS_K + count].copy_from_slice(&parity[..count]);
        }
        // Interleave data and FEC blocks in the on-air column order.
        let mut data_stream = Vec::with_capacity(data_octets);
        for col in 0..RS_K {
            for r in 0..num_blocks {
                if col < row_len(r) {
                    data_stream.push(blocks[r][col]);
                }
            }
        }
        let fec_rows = if fec_counts.last() == Some(&0) {
            num_blocks - 1
        } else {
            num_blocks
        };
        let mut fec_stream = Vec::new();
        for col in 0..RS_ROOTS {
            for r in 0..fec_rows {
                if col < fec_counts[r] {
                    fec_stream.push(blocks[r][RS_K + col]);
                }
            }
        }
        // Build header: top 3 reserved bits zero, 17-bit reversed length, 5 check bits.
        let len_rev = reverse_bits(datalen as u32 & 0x1FFFF, 17);
        let mut header = 0u32;
        for check in 0..32u32 {
            let candidate = (len_rev << 5) | check;
            let (decoded, syndrome) = decode_header(candidate);
            if syndrome == 0 && decoded == candidate {
                header = candidate;
                break;
            }
        }
        // Header portion is sent as a 25-bit MSB-first word.
        // Header bits (MSB first of the 22 significant bits, padded with 3 zero
        // reserved bits at the top = 000 + 22 bits = 25).
        let mut header_bits = Vec::new();
        for i in (0..22).rev() {
            header_bits.push(((header >> i) & 1) as u8);
        }
        let mut all_bits = vec![0u8; 3];
        all_bits.extend(header_bits);
        for byte in data_stream.iter().chain(fec_stream.iter()) {
            for j in 0..8 {
                all_bits.push((byte >> j) & 1);
            }
        }
        for &symbol in corrupt_symbols {
            let bit = 25 + symbol * 8;
            all_bits[bit] ^= 1;
        }
        // Scramble with the x^15+x+1 LFSR.
        let mut lfsr = LFSR_IV;
        for bit in &mut all_bits {
            let fb = ((lfsr ^ (lfsr >> 14)) & 1) as u8;
            lfsr = (lfsr >> 1) | ((fb as u16) << 14);
            *bit ^= fb;
        }
        // D8PSK symbols.
        let mut phases = Vec::new();
        for &phase in &PREAMBLE_PHASES {
            phases.push(phase);
        }
        let mut state = 0.0f32;
        for chunk in all_bits.chunks(3) {
            let mut value = 0u8;
            for i in 0..3 {
                value = (value << 1) | chunk.get(i).copied().unwrap_or(0);
            }
            let idx = GRAY.iter().position(|&g| g == value).unwrap_or(0);
            state += idx as f32 * std::f32::consts::FRAC_PI_4;
            phases.push(state);
        }
        let samples_per_symbol = (sample_rate / SYMBOL_RATE).round() as usize;
        let mut iq = Vec::with_capacity(phases.len() * samples_per_symbol + 2000);
        iq.extend(std::iter::repeat_n((0.0f32, 0.0f32), 500));
        for phase in phases {
            let value = (phase.cos(), phase.sin());
            iq.extend(std::iter::repeat_n(value, samples_per_symbol));
        }
        iq.extend(std::iter::repeat_n((0.0f32, 0.0f32), 1000));
        iq
    }

    #[test]
    fn decodes_synthetic_vdl2_frame() {
        let fs = 105_000.0;
        let payload = b"\xff\xff\x01\x00KLM1023 TEST ACARS MESSAGE";
        let iq = encode_vdl2(payload, fs);
        let frames = decode_vdl2(&iq, fs);
        assert!(!frames.is_empty(), "expected at least one VDL2 frame");
        let frame = &frames[0];
        assert_eq!(frame.src, parse_dlc_addr(&TEST_SRC) & 0xFFFFFF);
        assert_eq!(frame.dst, parse_dlc_addr(&TEST_DST) & 0xFFFFFF);
        assert!(
            frame.text.as_deref().unwrap_or("").contains("KLM1023"),
            "{frame:?}"
        );
    }

    #[test]
    fn copy_frames_keeps_valid_frames_before_trailing_noise() {
        let frame = make_avlc(b"\xff\xff\x01\x00KLM1023 TEST");
        let mut bits = frame_to_bits(&frame);
        bits.extend([0, 0, 0]);
        let frames = copy_frames(&bits).expect("earlier valid frame kept");
        assert_eq!(frames, vec![frame.clone()]);

        let mut aborted = frame_to_bits(&frame);
        aborted.extend([1u8; 7]);
        let frames = copy_frames(&aborted).expect("frame kept before abort run");
        assert_eq!(frames, vec![frame]);
    }

    #[test]
    fn decodes_two_consecutive_vdl2_bursts() {
        let fs = 105_000.0;
        let mut iq = encode_vdl2(b"\xff\xff\x01\x00FIRST MESSAGE", fs);
        iq.extend(encode_vdl2(b"\xff\xff\x01\x00SECOND MESSAGE", fs));
        let frames = decode_vdl2(&iq, fs);
        let joined: String = frames
            .iter()
            .filter_map(|f| f.text.as_deref())
            .collect::<Vec<_>>()
            .join("|");
        assert!(
            joined.contains("FIRST MESSAGE") && joined.contains("SECOND MESSAGE"),
            "got {} frames: {joined}",
            frames.len()
        );
    }

    #[test]
    fn dlc_address_ignores_each_octet_lsb() {
        let base = [0x30u8, 0xF4, 0x40, 0x44];
        let with_lsbs = [0x31u8, 0xF5, 0x41, 0x45];
        assert_eq!(parse_dlc_addr(&base), parse_dlc_addr(&with_lsbs));
    }

    fn vdl2_rs() -> RsGf {
        RsGf::new(8, RS_POLY, RS_FCR, RS_ROOTS)
    }

    fn rs_full_block(data: &[u8]) -> Vec<u8> {
        assert!(data.len() <= RS_K);
        let rs = vdl2_rs();
        let mut block = vec![0u8; RS_N];
        block[..data.len()].copy_from_slice(data);
        let parity = rs.encode(&block[..RS_K]);
        block[RS_K..].copy_from_slice(&parity);
        block
    }

    #[test]
    fn vdl2_rs_parameters_match_reference_vectors() {
        let ramp: Vec<u8> = (0..RS_K).map(|i| i as u8).collect();
        let block = rs_full_block(&ramp);
        // Reference RS(255,249) parity over gfpoly 0x187, fcr 120, prim 1.
        assert_eq!(
            &block[RS_K..],
            &[0xb3, 0xac, 0x2e, 0xd4, 0xa4, 0xd7],
            "parity mismatch"
        );
        let mut one_at_end = [0u8; RS_K];
        one_at_end[RS_K - 1] = 1;
        let one = rs_full_block(&one_at_end);
        assert_eq!(&one[RS_K..], &[0xd9, 0x63, 0x3e, 0xd9, 0x82, 0x17]);
    }

    #[test]
    fn vdl2_rs_corrects_three_symbols_and_rejects_four() {
        let rs = vdl2_rs();
        let data: Vec<u8> = (0..RS_K).map(|i| (i * 37 + 11) as u8).collect();
        let original = rs_full_block(&data);
        let mut block = original.clone();
        block[0] ^= 0x01;
        block[17] ^= 0x80;
        block[RS_K + 2] ^= 0x44;
        assert!(correct_block(&rs, &mut block, RS_ROOTS).is_some());
        assert_eq!(block, original);

        let mut too_many = original.clone();
        for &pos in &[0usize, 1, 2, 3] {
            too_many[pos] ^= 0x55;
        }
        assert!(correct_block(&rs, &mut too_many, RS_ROOTS).is_none());
    }

    #[test]
    fn vdl2_rs_short_block_treats_missing_parity_as_erasures() {
        let rs = vdl2_rs();
        let data: Vec<u8> = (0..20).map(|i| (i * 7 + 3) as u8).collect();
        let full = rs_full_block(&data);
        // A 20-octet final block transmits only two parity octets; the other
        // four parity columns are zero-filled by the de-interleaver.
        let mut received = vec![0u8; RS_N];
        received[..data.len()].copy_from_slice(&data);
        received[RS_K..RS_K + 2].copy_from_slice(&full[RS_K..RS_K + 2]);
        // 4 erasures + 1 unknown error == full RS(255,249) capability.
        let mut one_error = received.clone();
        one_error[5] ^= 0x01;
        assert_eq!(correct_block(&rs, &mut one_error, 2), Some(1));
        assert_eq!(one_error, full);
    }

    #[test]
    fn corrects_vdl2_burst_with_three_symbol_errors() {
        let fs = 105_000.0;
        // Long enough for the final block to carry all six FEC octets, so
        // three unknown symbol errors are within RS(255,249) capability.
        let mut payload = b"\xff\xff\x01\x00".to_vec();
        payload.extend_from_slice(&[b'A'; 100]);
        let iq = encode_vdl2_corrupting(&payload, fs, &[0, 1, 2]);
        let frames = decode_vdl2(&iq, fs);
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert_eq!(frames[0].payload, payload);
    }

    #[test]
    fn rejects_vdl2_burst_with_uncorrectable_errors() {
        let fs = 105_000.0;
        let mut payload = b"\xff\xff\x01\x00".to_vec();
        payload.extend_from_slice(&[b'A'; 100]);
        let iq = encode_vdl2_corrupting(&payload, fs, &[0, 1, 2, 3]);
        let frames = decode_vdl2(&iq, fs);
        assert!(frames.is_empty(), "{frames:?}");
    }

    #[test]
    fn corrects_interleaved_multi_block_vdl2_burst() {
        let fs = 105_000.0;
        let payload: Vec<u8> = (0..250).map(|i| b'A' + (i % 26) as u8).collect();
        // Symbol 0 is block 0 column 0; symbol 1 is block 1 column 0 after
        // de-interleaving, exercising a full block and a shortened block.
        let iq = encode_vdl2_corrupting(&payload, fs, &[0, 1]);
        let frames = decode_vdl2(&iq, fs);
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert_eq!(frames[0].payload, payload);
    }

    #[test]
    fn classifies_u_frames_with_and_without_poll_final() {
        for (control, expected) in [
            (0x03u8, "U UI pf=0"),
            (0x13, "U UI pf=1"),
            (0x0F, "U DM pf=0"),
            (0x43, "U DISC pf=0"),
            (0x53, "U DISC pf=1"),
            (0x63, "U UA pf=0"),
            (0x87, "U FRMR pf=0"),
            (0xAF, "U XID pf=0"),
            (0xE3, "U TEST pf=0"),
        ] {
            let mut body = Vec::new();
            body.extend_from_slice(&TEST_DST);
            body.extend_from_slice(&TEST_SRC);
            body.push(control);
            let fcs = crate::crc::crc16_x25(&body);
            body.extend_from_slice(&fcs.to_le_bytes());
            let frame = parse_avlc(&body, 0.0).expect("valid AVLC frame");
            assert_eq!(frame.frame_type, expected, "control {control:#04x}");
        }
    }
}
