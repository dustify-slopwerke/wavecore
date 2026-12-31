//! Olivia MFSK decoder and encoder.
//!
//! Olivia is a weak-signal keyboard mode using MFSK with Walsh-Hadamard FEC:
//! the signal consists of `2^B` tones spaced by the baud rate and occupying
//! `bandwidth_hz` (standard modes: 4/8/16/32/64 tones over 125–2000 Hz).
//! Each 64-symbol FEC block carries `B` characters; every 7-bit character is
//! expanded to a 64-chip Walsh function, scrambled with the Olivia 64-bit
//! sequence, and diagonally interleaved into the symbol bits. Tones are Gray
//! coded and shaped with overlapping Hann bursts of two symbol periods.
//!
//! The receiver resamples audio to 8 kHz, computes a Hann-windowed FFT once
//! per quarter-symbol timing slice, searches tone-grid offsets, timing phases
//! and 64-symbol block phase using Walsh peak confidence, then decodes all
//! complete blocks in the buffer.

use crate::ft8::fft;

pub const OLIVIA_SCRAMBLE: u64 = 0xE257_E6D0_2915_74EC;
pub const CONTESTIA_SCRAMBLE: u64 = 0xEDB8_8320;
pub const OLIVIA_AUDIO_RATE: f64 = 8_000.0;
const SLICES_PER_SYMBOL: usize = 4;

#[derive(Clone, Debug)]
pub struct OliviaConfig {
    /// Number of tones (power of two, 4–64; standard Olivia uses 8/16/32/64).
    pub tones: usize,
    /// Occupied bandwidth in Hz (typically 125, 250, 500, 1000 or 2000).
    pub bandwidth_hz: f64,
    /// Expected audio centre frequency of the tone grid (Hz).
    pub center_hz: f64,
    /// Frequency search half-width in FFT bins (tone spacing is 2 bins).
    pub freq_margin_bins: i32,
    /// Use Contestia framing (32-symbol blocks, 6-bit subset alphabet,
    /// different scrambler and interleave shift) instead of Olivia.
    pub contestia: bool,
}

impl Default for OliviaConfig {
    fn default() -> Self {
        Self {
            tones: 16,
            bandwidth_hz: 500.0,
            center_hz: 1000.0,
            freq_margin_bins: 16,
            contestia: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OliviaBlock {
    /// Start time of the 64-symbol FEC block relative to the audio buffer (s).
    pub time_s: f64,
    /// Decoded characters from this block (printable characters only).
    pub text: String,
    /// Walsh-peak confidence (peak magnitude / RMS of other Walsh bins).
    pub confidence: f32,
    /// Estimated audio centre frequency of the tone grid (Hz).
    pub freq_hz: f32,
}

#[derive(Clone, Copy, Debug)]
struct ModeParams {
    tones: usize,
    bits: usize,
    symbol_sep: usize,
    symbol_len: usize,
    bin_hz: f64,
    symbols_per_block: usize,
    scramble: u64,
    shift: usize,
    contestia: bool,
}

impl ModeParams {
    fn new(config: &OliviaConfig) -> Option<Self> {
        let tones = config.tones;
        if tones < 2 || tones > 64 || !tones.is_power_of_two() {
            return None;
        }
        let bits = tones.trailing_zeros() as usize;
        let bandwidth_hz = config.bandwidth_hz.clamp(125.0, 4000.0);
        let baud = bandwidth_hz / tones as f64;
        let sep_f = OLIVIA_AUDIO_RATE / baud;
        if sep_f < 8.0 {
            return None;
        }
        let symbol_sep = sep_f.round() as usize;
        let symbol_len = symbol_sep * 2;
        if !symbol_len.is_power_of_two() || symbol_len > 4096 {
            return None;
        }
        let contestia = config.contestia;
        let bits_per_char = if contestia { 6 } else { 7 };
        let symbols_per_block = 1usize << (bits_per_char - 1);
        let (scramble, shift) = if contestia {
            (CONTESTIA_SCRAMBLE, 5)
        } else {
            (OLIVIA_SCRAMBLE, 13)
        };
        Some(Self {
            tones,
            bits,
            symbol_sep,
            symbol_len,
            bin_hz: OLIVIA_AUDIO_RATE / symbol_len as f64,
            symbols_per_block,
            scramble,
            shift,
            contestia,
        })
    }
}

pub fn gray_code(binary: u8) -> u8 {
    binary ^ (binary >> 1)
}

fn binary_code(gray: u8) -> u8 {
    let mut g = gray;
    g ^= g >> 4;
    g ^= g >> 2;
    g ^= g >> 1;
    g
}

fn fht(data: &mut [f32]) {
    let len = data.len();
    let mut step = 1usize;
    while step < len {
        let mut ptr = 0usize;
        while ptr < len {
            for j in 0..step {
                let a = data[ptr + j];
                let b = data[ptr + j + step];
                data[ptr + j] = a + b;
                data[ptr + j + step] = b - a;
            }
            ptr += 2 * step;
        }
        step *= 2;
    }
}

fn ifht(data: &mut [f32]) {
    let len = data.len();
    let mut step = len / 2;
    while step > 0 {
        let mut ptr = 0usize;
        while ptr < len {
            for j in 0..step {
                let a = data[ptr + j];
                let b = data[ptr + j + step];
                data[ptr + j] = a - b;
                data[ptr + j + step] = a + b;
            }
            ptr += 2 * step;
        }
        step /= 2;
    }
}

/// Encode input characters into Olivia symbols (before Gray coding) in blocks
/// of `bits` characters padded with zero bytes. Returns the tone symbols as
/// values `0..tones` (original, pre-Gray).
pub fn encode_olivia_symbols(text: &[u8], config: &OliviaConfig) -> Vec<u8> {
    let Some(params) = ModeParams::new(config) else {
        return Vec::new();
    };
    let block_chars = params.bits;
    let mut out =
        Vec::with_capacity((text.len() + block_chars - 1) / block_chars * params.symbols_per_block);
    let mut input = vec![0u8; block_chars];
    let mut idx = 0usize;
    while idx < text.len() {
        let take = (text.len() - idx).min(block_chars);
        for c in input.iter_mut() {
            *c = 0;
        }
        input[..take].copy_from_slice(&text[idx..idx + take]);
        idx += take;
        out.extend_from_slice(&encode_block(&input, &params));
    }
    out
}

fn encode_char(ch: u8, params: &ModeParams) -> u8 {
    let mask = (params.symbols_per_block << 1) - 1;
    let mut c = ch;
    if params.contestia {
        if c.is_ascii_lowercase() {
            c = c.to_ascii_uppercase();
        }
        c = match c {
            b' ' => 59,
            b'\r' => 60,
            b'\n' => 0,
            33..=90 => c - 32,
            8 => 61,
            0 => 0,
            _ => b'?' - 32,
        };
    }
    (c as usize & mask) as u8
}

fn decode_char(raw: u8, params: &ModeParams) -> u8 {
    if !params.contestia || raw == 0 {
        return raw;
    }
    match raw {
        59 => b' ',
        60 => b'\r',
        61 => 8,
        other => other.saturating_add(32),
    }
}

fn encode_block(input: &[u8], params: &ModeParams) -> Vec<u8> {
    let bits = params.bits;
    let spb = params.symbols_per_block;
    let mut output = vec![0u8; spb];
    let mut fht_buf = vec![0.0f32; spb];
    for f in 0..bits {
        let ch = encode_char(input[f], params);
        for value in fht_buf.iter_mut() {
            *value = 0.0;
        }
        if (ch as usize) < spb {
            fht_buf[ch as usize] = 1.0;
        } else {
            fht_buf[ch as usize - spb] = -1.0;
        }
        ifht(&mut fht_buf);
        // Scramble with a bit offset of f*shift.
        let mut code_bit = (f * params.shift) & (spb - 1);
        for value in fht_buf.iter_mut() {
            if (params.scramble >> code_bit) & 1 != 0 {
                *value = -*value;
            }
            code_bit = (code_bit + 1) & (spb - 1);
        }
        let mut rotate = 0usize;
        for t in 0..spb {
            if fht_buf[t] < 0.0 {
                let bit = (f + rotate) % bits;
                output[t] |= 1 << bit;
            }
            rotate = (rotate + 1) % bits;
        }
    }
    output
}

fn decode_block_from_soft(soft: &[f32], params: &ModeParams) -> ([u8; 8], f32) {
    let bits = params.bits;
    let spb = params.symbols_per_block;
    let mut chars = [0u8; 8];
    let mut conf_total = 0.0f32;
    let mut fht_buf = vec![0.0f32; spb];
    for f in 0..bits {
        let mut code_bit = (f * params.shift) & (spb - 1);
        let mut rotate = f;
        let mut ptr = 0usize;
        for t in 0..spb {
            let mut v = soft[ptr + rotate];
            if (params.scramble >> code_bit) & 1 != 0 {
                v = -v;
            }
            fht_buf[t] = v;
            code_bit = (code_bit + 1) & (spb - 1);
            rotate += 1;
            if rotate >= bits {
                rotate -= bits;
            }
            ptr += bits;
        }
        fht(&mut fht_buf);
        let mut peak = 0.0f32;
        let mut peak_pos = 0usize;
        let mut sum_sq = 0.0f32;
        for (i, &v) in fht_buf.iter().enumerate() {
            sum_sq += v * v;
            if v.abs() > peak.abs() {
                peak = v;
                peak_pos = i;
            }
        }
        let noise_sq = (sum_sq - peak * peak).max(1e-12);
        let rms = (noise_sq / (spb as f32 - 1.0)).sqrt();
        let conf = peak.abs() / (rms * (spb as f32).sqrt() + 1e-9);
        conf_total += conf;
        let mut ch = peak_pos as u8;
        if peak < 0.0 {
            ch += spb as u8;
        }
        chars[f] = decode_char(ch, params);
    }
    (chars, conf_total / bits as f32)
}

fn resample_to_8k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - OLIVIA_AUDIO_RATE).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = OLIVIA_AUDIO_RATE / sample_rate;
    let out_len = (input.len() as f64 * ratio).floor() as usize;
    let n = input.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let idx = pos.floor() as isize;
        let frac = pos - idx as f64;
        let get = |k: isize| -> f64 {
            if n == 0 {
                0.0
            } else if k < 0 {
                input[0] as f64
            } else if k >= n {
                input[(n - 1) as usize] as f64
            } else {
                input[k as usize] as f64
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
    }
    out
}

/// Compute soft bit values for every timing slice at a given tone-grid offset.
/// Layout: `soft[slice * bits + bit]`; positive means sent bit 0 (as in the
/// reference MFSK receiver's soft metric).
fn slice_soft_bits(
    spectra: &[f32],
    n_slices: usize,
    n_bins: usize,
    params: &ModeParams,
    tone_bin0: i32,
) -> Vec<f32> {
    let bits = params.bits;
    let mut soft = vec![0.0f32; n_slices * bits];
    for s in 0..n_slices {
        let row = &spectra[s * n_bins..(s + 1) * n_bins];
        let mut total = 0.0f32;
        let mut accum = [0.0f32; 8];
        for tone in 0..params.tones {
            let bin = tone_bin0 + 2 * tone as i32;
            if bin < 0 || bin as usize >= n_bins {
                continue;
            }
            let power = row[bin as usize];
            let energy = power * power;
            total += energy;
            let sym = binary_code(tone as u8);
            for (b, slot) in accum.iter_mut().enumerate().take(bits) {
                if (sym >> b) & 1 != 0 {
                    *slot -= energy;
                } else {
                    *slot += energy;
                }
            }
        }
        if total > 0.0 {
            let inv = 1.0 / total;
            for b in 0..bits {
                soft[s * bits + b] = accum[b] * inv;
            }
        }
    }
    soft
}

fn block_soft_from_slices(soft: &[f32], phase: usize, params: &ModeParams) -> Vec<f32> {
    let bits = params.bits;
    let spb = params.symbols_per_block;
    let mut out = vec![0.0f32; spb * bits];
    for sym in 0..spb {
        let slice = phase + sym * SLICES_PER_SYMBOL;
        let src = &soft[slice * bits..(slice + 1) * bits];
        out[sym * bits..(sym + 1) * bits].copy_from_slice(src);
    }
    out
}

/// Decode all complete Olivia FEC blocks in the supplied audio buffer.
pub fn decode_olivia(samples: &[f32], sample_rate: f64, config: &OliviaConfig) -> Vec<OliviaBlock> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let Some(params) = ModeParams::new(config) else {
        return Vec::new();
    };
    let audio = resample_to_8k(samples, sample_rate);
    let step = (params.symbol_sep / SLICES_PER_SYMBOL).max(1);
    let stride = params.symbol_sep / step;
    if audio.len() < params.symbol_len || stride == 0 {
        return Vec::new();
    }
    let n_slices = (audio.len() - params.symbol_len) / step + 1;
    let n_bins = params.symbol_len / 2 + 1;
    let window: Vec<f32> = (0..params.symbol_len)
        .map(|i| {
            let x = 2.0 * std::f64::consts::PI * i as f64 / params.symbol_len as f64;
            (1.0 - x.cos()) as f32
        })
        .collect();
    let mut spectra = vec![0.0f32; n_slices * n_bins];
    let mut re = vec![0.0f32; params.symbol_len];
    let mut im = vec![0.0f32; params.symbol_len];
    for s in 0..n_slices {
        let base = s * step;
        for j in 0..params.symbol_len {
            re[j] = audio[base + j] * window[j];
            im[j] = 0.0;
        }
        fft(&mut re, &mut im);
        for bin in 0..n_bins {
            spectra[s * n_bins + bin] = re[bin] * re[bin] + im[bin] * im[bin];
        }
    }
    let center_bin = config.center_hz / params.bin_hz;
    let base_tone_bin = center_bin.round() as i32 - (params.tones as i32 - 1);
    let margin = config.freq_margin_bins.max(0);
    let phase_count = params.symbols_per_block * SLICES_PER_SYMBOL;
    let block_stride = params.symbols_per_block * SLICES_PER_SYMBOL;
    if stride != SLICES_PER_SYMBOL {
        // Only standard modes (baud = BW/tones) give exactly four timing
        // slices per symbol; guard against unsupported configurations.
        return Vec::new();
    }
    // Locate the first active slice so leading silence of arbitrary length
    // does not hide the signal from the block-phase search.
    let mut slice_energy = vec![0.0f32; n_slices];
    for s in 0..n_slices {
        let row = &spectra[s * n_bins..(s + 1) * n_bins];
        slice_energy[s] = row.iter().sum();
    }
    let max_energy = slice_energy.iter().copied().fold(0.0f32, f32::max);
    let active_start = if max_energy > 0.0 {
        slice_energy
            .iter()
            .position(|&e| e > max_energy * 1e-3)
            .unwrap_or(0)
    } else {
        0
    };
    let phase_lo = active_start.min(n_slices.saturating_sub(1));
    let phase_hi = (phase_lo + block_stride).min(n_slices);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_q = 0i32;
    let mut best_phase = phase_lo;
    let max_blocks_to_score = 2usize;
    for q in -margin..=margin {
        let soft = slice_soft_bits(&spectra, n_slices, n_bins, &params, base_tone_bin + q);
        let _ = phase_count;
        for phase in phase_lo..phase_hi {
            let mut score = 0.0f32;
            let mut blocks = 0usize;
            for m in 0..max_blocks_to_score {
                let start = phase + m * block_stride;
                if start + (params.symbols_per_block - 1) * SLICES_PER_SYMBOL >= n_slices {
                    break;
                }
                let block_soft = block_soft_from_slices(&soft, start, &params);
                let (_, conf) = decode_block_from_soft(&block_soft, &params);
                score += conf;
                blocks += 1;
            }
            if blocks == 0 {
                continue;
            }
            score /= blocks as f32;
            if score > best_score {
                best_score = score;
                best_q = q;
                best_phase = phase;
            }
        }
    }
    if best_score < 2.5 {
        return Vec::new();
    }
    let soft = slice_soft_bits(&spectra, n_slices, n_bins, &params, base_tone_bin + best_q);
    let mut out = Vec::new();
    let freq_hz = (base_tone_bin + best_q + params.tones as i32 - 1) as f32 * params.bin_hz as f32;
    let mut m = 0usize;
    loop {
        let start = best_phase + m * block_stride;
        if start + (params.symbols_per_block - 1) * SLICES_PER_SYMBOL >= n_slices {
            break;
        }
        let block_soft = block_soft_from_slices(&soft, start, &params);
        let (chars, conf) = decode_block_from_soft(&block_soft, &params);
        let text: String = chars[..params.bits]
            .iter()
            .filter(|&&c| c >= 8 && c < 127)
            .map(|&c| c as char)
            .collect();
        out.push(OliviaBlock {
            time_s: (start * step) as f64 / OLIVIA_AUDIO_RATE,
            text,
            confidence: conf,
            freq_hz,
        });
        m += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthesize_olivia(text: &[u8], config: &OliviaConfig, fs: f64, lead_s: f64) -> Vec<f32> {
        let params = ModeParams::new(config).unwrap();
        let symbols = encode_olivia_symbols(text, config);
        let baud = config.bandwidth_hz / config.tones as f64;
        let sep = (fs / baud).round() as usize;
        let len = sep * 2;
        let total = (lead_s * fs) as usize + sep * (symbols.len() + 2);
        let mut audio = vec![0.0f32; total];
        let shape: Vec<f32> = (0..len)
            .map(|i| {
                let x = 2.0 * std::f64::consts::PI * i as f64 / len as f64;
                (1.0 - x.cos()) as f32
            })
            .collect();
        let mut phases = [0.0f64; 64];
        for (k, &sym) in symbols.iter().enumerate() {
            let carrier = gray_code(sym) as usize;
            let tone_offset = (carrier as f64 - (params.tones as f64 - 1.0) / 2.0) * baud;
            let freq = config.center_hz + tone_offset;
            let start = (lead_s * fs) as usize + k * sep;
            let phase0 = &mut phases[carrier];
            let step = 2.0 * std::f64::consts::PI * freq / fs;
            for i in 0..len {
                *phase0 += step;
                if *phase0 > 2.0 * std::f64::consts::PI {
                    *phase0 -= 2.0 * std::f64::consts::PI;
                }
                audio[start + i] += (shape[i] * phase0.sin() as f32) * 0.2;
            }
        }
        audio
    }

    #[test]
    fn encode_decode_symbol_roundtrip() {
        let config = OliviaConfig::default();
        let params = ModeParams::new(&config).unwrap();
        let text = b"CQ DE K1ABC";
        let symbols = encode_olivia_symbols(text, &config);
        assert_eq!(symbols.len() % params.symbols_per_block, 0);
        let mut decoded = Vec::new();
        for chunk in symbols.chunks(params.symbols_per_block) {
            let mut soft = vec![0.0f32; params.symbols_per_block * params.bits];
            for (t, &sym) in chunk.iter().enumerate() {
                for b in 0..params.bits {
                    soft[t * params.bits + b] = if (sym >> b) & 1 != 0 { -1.0 } else { 1.0 };
                }
            }
            let (chars, _) = decode_block_from_soft(&soft, &params);
            decoded.extend_from_slice(&chars[..params.bits]);
        }
        assert_eq!(&decoded[..text.len()], text);
    }

    #[test]
    fn encode_decode_contestia_symbol_roundtrip() {
        let config = OliviaConfig {
            contestia: true,
            ..OliviaConfig::default()
        };
        let params = ModeParams::new(&config).unwrap();
        assert_eq!(params.symbols_per_block, 32);
        let text = b"CQ DE K1ABC";
        let symbols = encode_olivia_symbols(text, &config);
        assert_eq!(symbols.len() % 32, 0);
        let mut decoded = Vec::new();
        for chunk in symbols.chunks(32) {
            let mut soft = vec![0.0f32; 32 * params.bits];
            for (t, &sym) in chunk.iter().enumerate() {
                for b in 0..params.bits {
                    soft[t * params.bits + b] = if (sym >> b) & 1 != 0 { -1.0 } else { 1.0 };
                }
            }
            let (chars, _) = decode_block_from_soft(&soft, &params);
            decoded.extend_from_slice(&chars[..params.bits]);
        }
        assert_eq!(&decoded[..text.len()], text);
    }

    #[test]
    fn decodes_synthetic_contestia_signal() {
        let config = OliviaConfig {
            contestia: true,
            ..OliviaConfig::default()
        };
        let text = b"CQ CQ DE K1ABC";
        let fs = 8_000.0;
        let audio = synthesize_olivia(text, &config, fs, 0.5);
        let blocks = decode_olivia(&audio, fs, &config);
        let joined: String = blocks.iter().map(|b| b.text.as_str()).collect();
        assert!(joined.contains("CQ CQ DE K1ABC"), "decoded: {joined:?}");
        assert!(blocks.iter().all(|b| b.confidence > 3.0));
    }

    #[test]
    fn decodes_variant_configurations() {
        let text = b"CQ CQ DE K1ABC";
        let cases = [
            (false, 8usize, 250.0f64),
            (false, 8, 500.0),
            (false, 16, 500.0),
            (false, 32, 500.0),
            (false, 64, 500.0),
            (false, 16, 1000.0),
            (false, 32, 1000.0),
            (false, 64, 1000.0),
            (false, 64, 2000.0),
            (true, 8, 250.0),
            (true, 16, 500.0),
            (true, 32, 500.0),
            (true, 64, 500.0),
            (true, 32, 1000.0),
            (true, 64, 1000.0),
            (true, 64, 2000.0),
            // Additional narrow/wide tone combinations exposed by SDR Studio.
            (false, 4, 125.0),
            (false, 4, 250.0),
            (false, 4, 500.0),
            (false, 4, 1000.0),
            (false, 4, 2000.0),
            (false, 8, 125.0),
            (false, 8, 1000.0),
            (false, 8, 2000.0),
            (false, 16, 2000.0),
            (false, 32, 2000.0),
            (true, 4, 125.0),
            (true, 4, 250.0),
            (true, 4, 500.0),
            (true, 4, 1000.0),
            (true, 4, 2000.0),
            (true, 8, 125.0),
            (true, 8, 1000.0),
            (true, 8, 2000.0),
            (true, 16, 250.0),
            (true, 16, 1000.0),
            (true, 16, 2000.0),
            (true, 32, 2000.0),
        ];
        for (contestia, tones, bandwidth_hz) in cases {
            let config = OliviaConfig {
                contestia,
                tones,
                bandwidth_hz,
                ..OliviaConfig::default()
            };
            let audio = synthesize_olivia(text, &config, OLIVIA_AUDIO_RATE, 0.2);
            let blocks = decode_olivia(&audio, OLIVIA_AUDIO_RATE, &config);
            let joined: String = blocks.iter().map(|b| b.text.as_str()).collect();
            assert!(
                joined.contains("CQ CQ DE K1ABC"),
                "contestia={contestia} tones={tones} bw={bandwidth_hz}: {joined:?}"
            );
        }
    }

    #[test]
    fn decodes_synthetic_olivia_signal() {
        let config = OliviaConfig::default();
        let text = b"CQ CQ DE K1ABC";
        let fs = 8_000.0;
        let audio = synthesize_olivia(text, &config, fs, 0.5);
        let blocks = decode_olivia(&audio, fs, &config);
        let joined: String = blocks.iter().map(|b| b.text.as_str()).collect();
        assert!(joined.contains("CQ CQ DE K1ABC"), "decoded: {joined:?}");
        assert!(blocks.iter().all(|b| b.confidence > 3.0));
    }

    #[test]
    fn rejects_unsupported_tone_counts_without_panicking() {
        for tones in [128usize, 256, 512] {
            let config = OliviaConfig {
                tones,
                bandwidth_hz: 2000.0,
                ..OliviaConfig::default()
            };
            assert!(ModeParams::new(&config).is_none(), "tones {tones}");
            assert!(decode_olivia(&vec![0.0f32; 1024], 8000.0, &config).is_empty());
            assert!(encode_olivia_symbols(b"test", &config).is_empty());
        }
    }
}
