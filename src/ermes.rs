//! ERMES pager decoder (ETS 300 133-4 air interface).
//!
//! ERMES uses 4-level FSK at 3125 symbols/s (6250 bit/s): the four symbols are
//! centred at -4687.5, -1562.5, +1562.5 and +4687.5 Hz (Gray-coded pairs
//! 00/01/10/11).  A batch consists of a 30-bit preamble, 30-bit sync word,
//! BCH(30,18)-protected system information and initial addresses, and an
//! APT-delimited, 9-codeword block-interleaved message partition.
//! Input audio is the FM-discriminator waveform; it is resampled internally
//! to the 50 kHz intermediate rate used for symbol slicing.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::ft8::fft;

pub const ERMES_AUDIO_RATE: f64 = 50_000.0;
pub const SYMBOL_RATE: f64 = 3125.0;
const SPS: usize = 16;
#[allow(dead_code)]
const DEVIATION_UNIT: f64 = 1562.5;
const SHORT_BATCH: usize = 154;
const LONG_BATCH: usize = 190;
const BATCH_OVERHEAD: usize = 5;
const CODEBLOCK: usize = 9;
const RAW_TOLERANCE: u32 = 2;

const PREAMBLE: u32 = 0b001000100010001000100010001000;
const SYNC_WORD: u32 = 0b100010100010000010100000101010;
const APT_WORD: u32 = 0b100100111000011000100011100100;
const DELIMITER: u32 = 0b110101011110011111101110111011;

const BCH_GEN: u32 = 0x1ACD;
const BCH_INFO_MASK: u32 = (1 << 18) - 1;
const BCH_CW_MASK: u32 = (1 << 30) - 1;

fn preamble() -> u32 {
    PREAMBLE
}
fn sync_word() -> u32 {
    SYNC_WORD
}
fn apt_word() -> u32 {
    APT_WORD
}
fn delimiter_word() -> u32 {
    DELIMITER
}

fn bch_remainder(mut value: u32) -> u32 {
    for bit in (12..30).rev() {
        if (value >> bit) & 1 != 0 {
            value ^= BCH_GEN << (bit - 12);
        }
    }
    value & 0xFFF
}

pub fn bch_encode(info: u32) -> u32 {
    let shifted = (info & BCH_INFO_MASK) << 12;
    shifted | bch_remainder(shifted)
}

fn error_table() -> &'static HashMap<u32, u32> {
    static TABLE: OnceLock<HashMap<u32, u32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = HashMap::new();
        for i in 0..30u32 {
            let pat = 1u32 << i;
            table.insert(bch_remainder(pat), pat);
        }
        for i in 0..30u32 {
            for j in (i + 1)..30u32 {
                let pat = (1u32 << i) | (1u32 << j);
                table.entry(bch_remainder(pat)).or_insert(pat);
            }
        }
        table
    })
}

/// Decode a 30-bit BCH codeword, correcting up to two bit errors.
pub fn bch_decode(codeword: u32) -> Option<(u32, u32)> {
    let cw = codeword & BCH_CW_MASK;
    let s = bch_remainder(cw);
    if s == 0 {
        return Some(((cw >> 12) & BCH_INFO_MASK, 0));
    }
    let pat = *error_table().get(&s)?;
    let fixed = cw ^ pat;
    Some(((fixed >> 12) & BCH_INFO_MASK, pat.count_ones()))
}

#[derive(Clone, Debug)]
pub struct ErmesConfig {
    pub channel: u8,
    pub sync_threshold: f32,
    pub lsb_first_chars: bool,
}

impl Default for ErmesConfig {
    fn default() -> Self {
        Self {
            channel: 1,
            sync_threshold: 0.6,
            lsb_first_chars: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ErmesMessage {
    pub time_s: f64,
    pub address: u32,
    pub number: u8,
    pub batch: u8,
    pub category: String,
    pub text: String,
    pub urgent: bool,
    pub alert: u8,
    pub corrected_errors: u32,
    pub bit_errors: u32,
    pub country: u8,
    pub operator: u8,
    pub paging_area: u8,
    pub cycle: u8,
    pub ssn: u8,
    pub external_opid: Option<u32>,
    pub ait: Option<u8>,
    pub link_counter: Option<u16>,
    pub data_bits: usize,
    pub charset: Option<u8>,
    pub ctap: Option<u8>,
    pub remote: Option<String>,
    pub complete: bool,
    pub group_members: Vec<(u32, u8)>,
}

fn channel_shift(channel: u8) -> Option<usize> {
    const ORDER: [u8; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 16, 14, 12, 10, 8, 6, 4, 2];
    ORDER.iter().position(|&c| c == channel)
}

fn slot_of_batch(channel: u8, batch: u8) -> Option<usize> {
    let shift = channel_shift(channel)?;
    Some((batch as usize + shift) % 16)
}

fn slot_length(slot: usize) -> usize {
    if slot == 15 { LONG_BATCH } else { SHORT_BATCH }
}

fn resample_50k(samples: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - ERMES_AUDIO_RATE).abs() < 1e-6 {
        return samples.to_vec();
    }
    let ratio = ERMES_AUDIO_RATE / sample_rate;
    let out_len = (samples.len() as f64 * ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let idx = pos.floor() as usize;
        if idx + 1 >= samples.len() {
            out.push(samples[samples.len().saturating_sub(1)]);
            break;
        }
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
    }
    out
}

fn hamming(a: u32, b: u32) -> u32 {
    (a ^ b).count_ones()
}

fn sync_levels() -> [(f32, f32); 30] {
    let bits: Vec<u8> = {
        let mut v = Vec::with_capacity(60);
        for word in [preamble(), sync_word()] {
            for i in (0..30).rev() {
                v.push(((word >> i) & 1) as u8);
            }
        }
        v
    };
    // Map pair index = 2*first + second -> level (00=-3, 01=-1, 10=+3, 11=+1).
    const LV: [f32; 4] = [-3.0, -1.0, 3.0, 1.0];
    let mut out = [(0.0f32, 0.0f32); 30];
    for k in 0..30 {
        let idx = (bits[2 * k] as usize) * 2 + bits[2 * k + 1] as usize;
        out[k] = (LV[idx], 0.0);
    }
    let mean = out.iter().map(|p| p.0).sum::<f32>() / 30.0;
    let norm = (out.iter().map(|p| (p.0 - mean).powi(2)).sum::<f32>()).sqrt();
    for p in out.iter_mut() {
        p.0 = (p.0 - mean) / norm;
    }
    out
}

fn correlate_normalized(freq: &[f32], threshold: f32, min_gap: usize) -> Vec<usize> {
    let levels = sync_levels();
    let tlen = levels.len() * SPS;
    if freq.len() < tlen {
        return Vec::new();
    }
    let mut template = vec![0.0f32; tlen];
    for (k, &(lv, _)) in levels.iter().enumerate() {
        for j in 0..SPS {
            template[k * SPS + j] = lv;
        }
    }
    // FFT correlation: correlate(freq, reverse(template)).
    let n = freq.len();
    let size = (n + tlen - 1).next_power_of_two();
    let mut fre = vec![0.0f32; size];
    let mut fim = vec![0.0f32; size];
    for i in 0..n {
        fre[i] = freq[i];
    }
    let mut tre = vec![0.0f32; size];
    let mut tim = vec![0.0f32; size];
    for i in 0..tlen {
        tre[i] = template[tlen - 1 - i];
    }
    fft(&mut fre, &mut fim);
    fft(&mut tre, &mut tim);
    for i in 0..size {
        let ar = fre[i];
        let ai = fim[i];
        let br = tre[i];
        let bi = tim[i];
        fre[i] = ar * br - ai * bi;
        fim[i] = ar * bi + ai * br;
    }
    // Inverse FFT via conjugation.
    for v in fim.iter_mut() {
        *v = -*v;
    }
    fft(&mut fre, &mut fim);
    let inv = 1.0 / size as f32;
    for i in 0..size {
        fre[i] *= inv;
        fim[i] *= -inv;
    }
    // Sliding energy prefix sum.
    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + (freq[i] as f64).powi(2);
    }
    let out_len = n - tlen + 1;
    let mut norm = vec![0.0f32; out_len];
    for i in 0..out_len {
        let energy = (prefix[i + tlen] - prefix[i]).max(1e-12).sqrt() as f32;
        norm[i] = fre[i + tlen - 1] / energy;
    }
    let mut peaks = Vec::new();
    let mut i = 0usize;
    while i < out_len {
        if norm[i] >= threshold {
            let end = (i + SPS * 4).min(out_len);
            let mut best = i;
            let mut best_v = f32::NEG_INFINITY;
            for (k, &v) in norm[i..end].iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = i + k;
                }
            }
            peaks.push(best);
            i = best + min_gap;
        } else {
            i += 1;
        }
    }
    peaks
}

fn levels_to_bits(levels: &[i8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(levels.len() * 2);
    for &lv in levels {
        bits.push(u8::from(lv > 0));
        bits.push(u8::from(lv.abs() == 1));
    }
    bits
}

fn slice_symbols(freq: &[f32], start: usize, count: usize) -> Vec<i8> {
    let mut idx = Vec::new();
    let mut k = 0usize;
    while idx.len() < count {
        let pos = start + SPS / 2 + SPS * k;
        if pos >= freq.len() {
            break;
        }
        idx.push(pos);
        k += 1;
    }
    if idx.is_empty() {
        return Vec::new();
    }
    // Preamble: first 15 symbols are +/-3.
    let pre_abs: f64 = idx
        .iter()
        .take(15)
        .map(|&i| freq[i].abs() as f64)
        .sum::<f64>()
        / 15.0;
    let scale = (pre_abs / 3.0).max(1e-9);
    let centre: f64 = idx.iter().take(15).map(|&i| freq[i] as f64).sum::<f64>() / 15.0;
    idx.iter()
        .map(|&i| {
            let v = (freq[i] as f64 - centre) / scale;
            if v > 2.0 {
                3
            } else if v > 0.0 {
                1
            } else if v > -2.0 {
                -1
            } else {
                -3
            }
        })
        .collect()
}

fn word(bits: &[u8]) -> u32 {
    let mut w = 0u32;
    for &b in bits {
        w = (w << 1) | u32::from(b != 0);
    }
    w
}

fn decode_text(category: &str, data: &[u8], lsb_first: bool) -> (String, usize) {
    match category {
        "alpha" => {
            let mut text = String::new();
            let mut used = 0usize;
            let mut i = 0usize;
            while i + 7 <= data.len() {
                let mut bits = data[i..i + 7].to_vec();
                if lsb_first {
                    bits.reverse();
                }
                let code = word(&bits) as usize;
                if code == 0x11 {
                    break;
                }
                if code < 128 {
                    text.push(ALPHA_TABLE[code]);
                    used += 7;
                }
                i += 7;
            }
            (text, used)
        }
        "numeric" => {
            let mut text = String::new();
            let mut i = 0usize;
            while i + 4 <= data.len() {
                let mut bits = data[i..i + 4].to_vec();
                if lsb_first {
                    bits.reverse();
                }
                let code = word(&bits) as usize;
                text.push(NUMERIC_TABLE.as_bytes()[code.min(15)] as char);
                i += 4;
            }
            (text.clone(), text.len() * 4)
        }
        _ => {
            let text: String = data
                .iter()
                .map(|&b| if b != 0 { '1' } else { '0' })
                .collect();
            let len = text.len();
            (text, len)
        }
    }
}

fn parse_message(cws: &[u32], lsb_first: bool) -> Option<ErmesMessage> {
    if cws.len() < 2 {
        return None;
    }
    let mut infos = Vec::with_capacity(cws.len());
    let mut corrected = 0u32;
    let mut errors = 0u32;
    for &cw in cws {
        match bch_decode(cw) {
            Some((info, n)) => {
                corrected += n;
                infos.push(info);
            }
            None => {
                errors += 1;
                infos.push(cw >> 12);
            }
        }
    }
    let head = ((infos[0] as u64) << 18) | infos[1] as u64;
    let address = ((head >> 14) & 0x3F_FFFF) as u32;
    let number = ((head >> 9) & 0x1F) as u8;
    let external = ((head >> 8) & 1) != 0;
    let aii = ((head >> 7) & 1) != 0;
    let vif = (head & 0x7F) as u8;
    let mut payload: Vec<u8> = Vec::new();
    for info in &infos[2..] {
        for i in 0..18 {
            payload.push(((info >> (17 - i)) & 1) as u8);
        }
    }
    let payload_len = payload.len();
    let take = |bits: &mut Vec<u8>, n: usize| -> u32 {
        let take_n = n.min(bits.len());
        let w = word(&bits[..take_n]);
        bits.drain(..take_n);
        w
    };
    let skip_to_word = |rest: Vec<u8>| -> Vec<u8> {
        let used = payload_len - rest.len();
        if used % 18 == 0 {
            rest
        } else {
            let skip = ((-(used as isize)).rem_euclid(18)) as usize;
            if skip >= rest.len() {
                Vec::new()
            } else {
                rest[skip..].to_vec()
            }
        }
    };
    let mut rest = payload;
    let external_opid = if external {
        Some(take(&mut rest, 13) & 0x1FFF)
    } else {
        None
    };
    let mut out = ErmesMessage {
        time_s: 0.0,
        address,
        number,
        batch: 0,
        category: "control".to_owned(),
        text: String::new(),
        urgent: false,
        alert: 0,
        corrected_errors: corrected,
        bit_errors: errors,
        country: 0,
        operator: 0,
        paging_area: 0,
        cycle: 0,
        ssn: 0,
        external_opid,
        ait: None,
        link_counter: None,
        data_bits: 0,
        charset: None,
        ctap: None,
        remote: None,
        complete: true,
        group_members: Vec::new(),
    };
    let cat_from = |code: u32| match code {
        0 => "tone",
        1 => "numeric",
        2 => "alpha",
        _ => "data",
    };
    if !aii {
        if external {
            rest = skip_to_word(rest);
        }
        out.category = cat_from(((vif >> 4) & 3) as u32).to_owned();
        out.urgent = ((vif >> 3) & 1) != 0;
        out.alert = vif & 7;
        let (text, db) = decode_text(&out.category, &rest, lsb_first);
        out.text = text;
        out.data_bits = db;
        return Some(out);
    }
    let ait = (vif >> 4) & 7;
    let ain = vif & 0x0F;
    out.ait = Some(ait);
    if matches!(ait, 0 | 1 | 5 | 6) {
        out.urgent = (ain >> 3) & 1 != 0;
        out.alert = ain & 7;
        let cat_code = take(&mut rest, 2);
        out.category = cat_from(cat_code).to_owned();
        let link = take(&mut rest, 16);
        out.link_counter = Some(link as u16);
        if matches!(ait, 5 | 6) {
            out.charset = Some(take(&mut rest, 5) as u8);
            if rest.len() >= 2 {
                rest.drain(..2);
            }
        }
        let data = skip_to_word(rest);
        let (text, db) = decode_text(&out.category, &data, lsb_first);
        if out.category == "numeric" && (link as usize) <= data.len() {
            out.text = text.trim_end().to_owned();
            out.data_bits = out.text.len() * 4;
        } else {
            out.text = text;
            out.data_bits = db;
        }
        out.complete = false;
    } else if ait == 7 {
        out.ctap = Some(ain);
    } else if ait == 4 && ain == 2 {
        let umi = take(&mut rest, 1);
        out.urgent = umi != 0;
        out.alert = take(&mut rest, 3) as u8 & 7;
        out.charset = Some(take(&mut rest, 5) as u8);
        let cat_code = take(&mut rest, 2);
        out.category = cat_from(cat_code).to_owned();
        let data = skip_to_word(rest);
        let (text, db) = decode_text(&out.category, &data, lsb_first);
        out.text = text;
        out.data_bits = db;
    } else if ait == 2 {
        let what = match ain {
            1 => "address",
            2 => "paging_area",
            4 => "operator",
            8 => "home_ss",
            7 => "away_ss",
            _ => "unknown",
        };
        let f = take(&mut rest, 2);
        let func = match f {
            0 => "add",
            1 => "remove",
            2 => "default",
            _ => "reserved",
        };
        let mut desc = format!("{what} {func}");
        if matches!(ain, 1 | 2 | 4) {
            let opid = take(&mut rest, 13);
            desc.push_str(&format!(" opid={opid:#x}"));
            if ain == 1 {
                let ia = take(&mut rest, 18);
                desc.push_str(&format!(" initial_address={ia:#x}"));
            } else if ain == 2 {
                let pa = take(&mut rest, 6);
                desc.push_str(&format!(" paging_area={pa}"));
            }
        } else if matches!(ain, 7 | 8) {
            let sm = take(&mut rest, 5);
            let nl = take(&mut rest, 3);
            desc.push_str(&format!(" sm={sm:05b} nl={nl}"));
        } else {
            let _ = &mut rest;
        }
        out.category = "remote".to_owned();
        out.remote = Some(desc.clone());
        out.text = desc;
    }
    Some(out)
}

const ALPHA_TABLE: [char; 128] = [
    '@', '£', '$', '¥', 'è', 'é', 'ù', 'ì', 'ò', 'ç', '\n', 'Ø', 'ø', '\r', 'Å', 'å', 'Δ', '\0',
    'Φ', 'Γ', 'Λ', 'Ω', 'Π', 'ψ', 'Σ', 'θ', 'Ξ', '\0', 'Æ', 'æ', 'ß', 'É', ' ', '!', '"', '#', '¤',
    '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7',
    '8', '9', ':', ';', '<', '=', '>', '?', '¡', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'Ä', 'Ö', 'Ñ',
    'Ü', '§', '¿', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
    'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'ä', 'ö', 'ñ', 'ü', 'à',
];
const NUMERIC_TABLE: &str = "0123456789/ U-.%";

fn split_messages(words: &[u32]) -> (Vec<u32>, Vec<Vec<u32>>, Vec<u32>) {
    let mut head = Vec::new();
    let mut messages = Vec::new();
    let mut current: Option<Vec<u32>> = None;
    for &raw in words {
        if hamming(raw, delimiter_word()) <= RAW_TOLERANCE {
            if let Some(cur) = current.take() {
                if !cur.is_empty() {
                    messages.push(cur);
                }
            }
            current = Some(Vec::new());
        } else if let Some(cur) = current.as_mut() {
            cur.push(raw);
        } else {
            head.push(raw);
        }
    }
    let tail = current.unwrap_or_default();
    (head, messages, tail)
}

struct DecodedBatch {
    start: usize,
    batch: u8,
    ssit: u8,
    country: u8,
    operator: u8,
    paging_area: u8,
    cycle: u8,
    ssn: u8,
    message_words: Vec<u32>,
    messages: Vec<ErmesMessage>,
}

fn decode_batch(
    words: &[u32],
    start: usize,
    config: &ErmesConfig,
    time_s: f64,
) -> Option<DecodedBatch> {
    if words.len() < 5 || hamming(words[1], sync_word()) > RAW_TOLERANCE {
        return None;
    }
    let mut infos = Vec::with_capacity(3);
    for &cw in &words[2..5] {
        let (info, _) = bch_decode(cw)?;
        infos.push(info);
    }
    let si1 = infos[0];
    let si2 = infos[1];
    let ssi = infos[2];
    let country = ((si1 >> 11) & 0x7F) as u8;
    let operator = ((si1 >> 8) & 7) as u8;
    let paging_area = ((si1 >> 2) & 0x3F) as u8;
    let cycle = ((si2 >> 7) & 0x3F) as u8;
    let ssn = ((si2 >> 4) & 7) as u8;
    let batch = (si2 & 0xF) as u8;
    let ssit = ((ssi >> 14) & 0xF) as u8;
    let slot = slot_of_batch(config.channel, batch)?;
    let length = slot_length(slot);
    let mut pos = BATCH_OVERHEAD;
    while pos < words.len() && hamming(words[pos], apt_word()) > RAW_TOLERANCE {
        pos += 1;
    }
    let i = pos - BATCH_OVERHEAD;
    let j = CODEBLOCK - (4 + i) % CODEBLOCK;
    if length <= BATCH_OVERHEAD + i + j {
        return None;
    }
    let k = (length - BATCH_OVERHEAD - i - j) / CODEBLOCK;
    let mut msg_words = Vec::with_capacity(k * CODEBLOCK);
    let msg_start_word = BATCH_OVERHEAD + i + j;
    let mut bits = Vec::with_capacity(k * CODEBLOCK * 30);
    for w in words.iter().skip(msg_start_word).take(k * CODEBLOCK) {
        for b in (0..30).rev() {
            bits.push(((w >> b) & 1) as u8);
        }
    }
    for blk in 0..bits.len() / 270 {
        let base = blk * 270;
        for row in 0..9 {
            let mut w = 0u32;
            for col in 0..30 {
                w = (w << 1) | u32::from(bits[base + col * 9 + row] != 0);
            }
            msg_words.push(w);
        }
    }
    let _ = time_s;
    Some(DecodedBatch {
        start,
        batch,
        ssit,
        country,
        operator,
        paging_area,
        cycle,
        ssn,
        message_words: msg_words,
        messages: Vec::new(),
    })
}

fn fill_batch_fields(msg: &mut ErmesMessage, b: &DecodedBatch, time_s: f64) {
    msg.time_s = time_s;
    msg.batch = b.batch;
    msg.country = b.country;
    msg.operator = b.operator;
    msg.paging_area = b.paging_area;
    msg.cycle = b.cycle;
    msg.ssn = b.ssn;
}

fn assemble_long(mut messages: Vec<ErmesMessage>, edition: u8) -> Vec<ErmesMessage> {
    struct Open {
        out_idx: usize,
        left: u32,
        complete_start: bool,
    }
    let mut out: Vec<ErmesMessage> = Vec::new();
    let mut open: HashMap<(u32, u8), Open> = HashMap::new();
    for m in messages.drain(..) {
        let is_long = matches!(m.ait, Some(0 | 1 | 5 | 6));
        if !is_long {
            out.push(m);
            continue;
        }
        let ait = m.ait.unwrap();
        let first = ait == 0 || ait == 6;
        let key = (m.address, m.number);
        let broken = open
            .get(&key)
            .is_some_and(|s| !first && m.link_counter != Some(s.left as u16));
        if broken {
            if let Some(st) = open.remove(&key) {
                out[st.out_idx].complete = false;
            }
        }
        let has_state = open.contains_key(&key);
        if first || !has_state {
            let edition1 = edition < 2 && ait == 1 && !broken;
            let left = m.link_counter.unwrap_or(0) as u32;
            let idx = out.len();
            let mut whole = m.clone();
            whole.text.clear();
            whole.data_bits = 0;
            whole.corrected_errors = 0;
            whole.bit_errors = 0;
            whole.complete = false;
            out.push(whole);
            open.insert(
                key,
                Open {
                    out_idx: idx,
                    left,
                    complete_start: first || edition1,
                },
            );
        }
        if let Some(st) = open.get_mut(&key) {
            let whole = &mut out[st.out_idx];
            whole.text.push_str(&m.text);
            whole.data_bits += m.data_bits;
            whole.corrected_errors += m.corrected_errors;
            whole.bit_errors += m.bit_errors;
            st.left = st.left.saturating_sub(m.data_bits as u32);
            if m.link_counter.is_some_and(|lc| lc as usize == m.data_bits) {
                whole.complete = st.complete_start;
                open.remove(&key);
            }
        }
    }
    for st in open.values_mut() {
        out[st.out_idx].complete = false;
    }
    out
}

/// Decode ERMES batches from discriminator audio.
pub fn decode_ermes(samples: &[f32], sample_rate: f64, config: &ErmesConfig) -> Vec<ErmesMessage> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let freq = resample_50k(samples, sample_rate);
    let min_gap = (SHORT_BATCH - 1) * 15 * SPS;
    let peaks = correlate_normalized(&freq, config.sync_threshold, min_gap);
    let mut batches: Vec<DecodedBatch> = Vec::new();
    for start in peaks {
        let levels = slice_symbols(&freq, start, LONG_BATCH * 15);
        if levels.len() < SHORT_BATCH * 15 {
            continue;
        }
        let bits = levels_to_bits(&levels);
        let mut words = Vec::with_capacity(bits.len() / 30);
        for chunk in bits.chunks_exact(30) {
            words.push(word(chunk));
        }
        let time_s = start as f64 / ERMES_AUDIO_RATE;
        if let Some(b) = decode_batch(&words, start, config, time_s) {
            batches.push(b);
        }
    }
    batches.sort_by_key(|b| b.start);
    // Link message partitions across contiguous batches and split at delimiters.
    let mut carry: Vec<u32> = Vec::new();
    let mut carry_idx: Option<usize> = None;
    let mut prev_idx: Option<usize> = None;
    for idx in 0..batches.len() {
        let contiguous = if let Some(prev) = prev_idx {
            let prev_slot = slot_of_batch(config.channel, batches[prev].batch).unwrap_or(0);
            let expected = batches[prev].start + slot_length(prev_slot) * 15 * SPS;
            (batches[idx].start as isize - expected as isize).abs() <= 4 * SPS as isize
        } else {
            false
        };
        if !contiguous {
            carry.clear();
            carry_idx = None;
        }
        let (head, messages, tail) = split_messages(&batches[idx].message_words);
        let mut found: Vec<ErmesMessage> = Vec::new();
        let time_s = batches[idx].start as f64 / ERMES_AUDIO_RATE;
        if !carry.is_empty() {
            if let Some(cb) = carry_idx {
                let mut done = carry.clone();
                done.extend_from_slice(&head);
                if !messages.is_empty()
                    || !tail.is_empty()
                    || head.len() < batches[idx].message_words.len()
                {
                    if let Some(mut msg) = parse_message(&done, config.lsb_first_chars) {
                        let b = &batches[cb];
                        fill_batch_fields(&mut msg, b, b.start as f64 / ERMES_AUDIO_RATE);
                        found.push(msg);
                    }
                    carry.clear();
                } else {
                    carry = done;
                }
            }
        }
        for cws in messages {
            if let Some(mut msg) = parse_message(&cws, config.lsb_first_chars) {
                let b = &batches[idx];
                fill_batch_fields(&mut msg, b, time_s);
                found.push(msg);
            }
        }
        batches[idx].messages = found;
        if !tail.is_empty() {
            carry = tail;
            carry_idx = Some(idx);
        } else if carry.is_empty() {
            carry_idx = None;
        }
        prev_idx = Some(idx);
    }
    let edition = if batches.iter().any(|b| b.ssit == 2) {
        2
    } else {
        1
    };
    let mut messages: Vec<ErmesMessage> = batches
        .iter()
        .flat_map(|b| b.messages.iter().cloned())
        .collect();
    messages = assemble_long(messages, edition);
    // Resolve group-call CTAP pointers onto the group header message.
    let mut pointers: HashMap<u8, Vec<(u32, u8)>> = HashMap::new();
    for m in &messages {
        if let Some(ctap) = m.ctap {
            pointers
                .entry(ctap)
                .or_default()
                .push((m.address, m.number));
        }
    }
    const GROUP_INITIAL_ADDRESS: u32 = (1 << 18) - 1;
    for m in messages.iter_mut() {
        if m.number == 0 && (m.address >> 4) == GROUP_INITIAL_ADDRESS {
            if let Some(members) = pointers.remove(&((m.address & 0xF) as u8)) {
                m.group_members = members;
            }
        }
    }
    messages.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_word(bits: &mut Vec<u8>, w: u32, n: usize) {
        for i in (0..n).rev() {
            bits.push(((w >> i) & 1) as u8);
        }
    }

    fn encode_bits(levels: &[i8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(levels.len() * SPS);
        for &lv in levels {
            out.extend(std::iter::repeat_n(lv as f32 * DEVIATION_UNIT as f32, SPS));
        }
        out
    }

    fn build_batch(address: u32, text: &str) -> Vec<f32> {
        let mut bits = Vec::new();
        push_word(&mut bits, preamble(), 30);
        push_word(&mut bits, sync_word(), 30);
        let si1 = (8u32 << 11) | (0u32 << 8) | (0u32 << 2) | 0;
        let si2 = (30u32 << 13) | (12u32 << 7) | (3u32 << 4) | 0; // cycle12 ssn3 batchA
        let ssi = 0u32;
        for w in [bch_encode(si1), bch_encode(si2), bch_encode(ssi)] {
            push_word(&mut bits, w, 30);
        }
        // No initial addresses; J = 5 APT words align the message partition.
        let j = CODEBLOCK - (4 + 0) % CODEBLOCK;
        for _ in 0..j {
            push_word(&mut bits, apt_word(), 30);
        }
        let slot = 0; // batch A on channel 1
        let length = slot_length(slot);
        // Message header: 36 bits -> two 18-bit info words.
        let header: u64 = ((address as u64) << 14)
            | ((7u64) << 9)
            | ((0u64) << 8)
            | ((0u64) << 7)
            | (0x20u64 | 0x03u64); // alpha category, alert 3
        let h1 = (header >> 18) as u32;
        let h2 = (header & 0x3FFFF) as u32;
        let mut infos = vec![h1, h2];
        let mut data_bits: Vec<u8> = Vec::new();
        for ch in text.chars() {
            let code = ALPHA_TABLE
                .iter()
                .position(|&c| c == ch)
                .unwrap_or(b'?' as usize) as u8;
            for i in (0..7).rev() {
                data_bits.push((code >> i) & 1);
            }
        }
        for i in (0..7).rev() {
            data_bits.push((0x11u8 >> i) & 1);
        }
        while data_bits.len() % 18 != 0 {
            data_bits.push(0);
        }
        for chunk in data_bits.chunks(18) {
            infos.push(word(chunk));
        }
        // The message partition begins with a delimiter before the first message.
        let mut cws: Vec<u32> = vec![delimiter_word()];
        cws.extend(infos.iter().map(|&i| bch_encode(i)));
        // Interleave in blocks of 9 codewords, padding with delimiter words.
        while cws.len() % 9 != 0 {
            cws.push(delimiter_word());
        }
        let mut interleaved_bits: Vec<u8> = Vec::new();
        for block in cws.chunks(9) {
            for col in (0..30).rev() {
                for cw in block {
                    interleaved_bits.push(((cw >> col) & 1) as u8);
                }
            }
        }
        // Build message-partition words from interleaved bits, then fill to slot.
        let mut msg_words: Vec<u32> = interleaved_bits.chunks(30).map(|c| word(c)).collect();
        let msg_start_word = BATCH_OVERHEAD + j;
        while msg_start_word + msg_words.len() < length {
            msg_words.push(delimiter_word());
        }
        msg_words.truncate(length.saturating_sub(msg_start_word));
        for w in msg_words {
            push_word(&mut bits, w, 30);
        }
        // Convert bit stream (30 bits/word) to 4-level symbols.
        let mut levels = Vec::with_capacity(bits.len() / 2);
        const LV: [i8; 4] = [-3, -1, 3, 1];
        for pair in bits.chunks_exact(2) {
            levels.push(LV[(pair[0] as usize) * 2 + pair[1] as usize]);
        }
        encode_bits(&levels)
    }

    #[test]
    fn decodes_synthetic_ermes_alpha_page() {
        let address = 0x318E40;
        let audio = build_batch(address, "ERMES TEST");
        let msgs = decode_ermes(&audio, ERMES_AUDIO_RATE, &ErmesConfig::default());
        assert_eq!(msgs.len(), 1, "{msgs:?}");
        assert_eq!(msgs[0].address, address);
        assert_eq!(msgs[0].text, "ERMES TEST");
        assert_eq!(msgs[0].batch, 0);
        assert_eq!(msgs[0].category, "alpha");
        assert_eq!(msgs[0].alert, 3);
        assert_eq!(msgs[0].country, 8);
        // Decoder resamples 48 kHz discriminator audio to the 50 kHz grid.
        let ratio = 48_000.0 / ERMES_AUDIO_RATE;
        let len48 = (audio.len() as f64 * ratio).floor() as usize;
        let mut audio48 = Vec::with_capacity(len48);
        for i in 0..len48 {
            let pos = i as f64 / ratio;
            let idx = pos.floor() as usize;
            let frac = (pos - idx as f64) as f32;
            let b = audio.get(idx + 1).copied().unwrap_or(audio[idx]);
            audio48.push(audio[idx] * (1.0 - frac) + b * frac);
        }
        let msgs = decode_ermes(&audio48, 48_000.0, &ErmesConfig::default());
        assert_eq!(msgs.len(), 1, "48k: {msgs:?}");
        assert_eq!(msgs[0].text, "ERMES TEST");
    }

    #[test]
    fn bch_corrects_two_errors() {
        let cw = bch_encode(0x12345);
        assert_eq!(bch_decode(cw), Some((0x12345, 0)));
        let corrupt = cw ^ (1 << 3) ^ (1 << 27);
        assert_eq!(bch_decode(corrupt), Some((0x12345, 2)));
    }

    fn payload_message(header: u64, payload: &[u8]) -> Vec<u32> {
        let h1 = ((header >> 18) & 0x3FFFF) as u32;
        let h2 = (header & 0x3FFFF) as u32;
        let mut bits = payload.to_vec();
        while bits.len() % 18 != 0 {
            bits.push(0);
        }
        let mut infos = vec![h1, h2];
        for chunk in bits.chunks(18) {
            infos.push(word(chunk));
        }
        infos.iter().map(|&i| bch_encode(i)).collect()
    }

    fn push_bits(v: &mut Vec<u8>, value: u32, n: usize) {
        for i in (0..n).rev() {
            v.push(((value >> i) & 1) as u8);
        }
    }

    #[test]
    fn assembles_long_message_parts_and_parses_remote() {
        let address = 0x123456u32;
        let number = 5u32;
        let header = |vif: u32| -> u64 {
            ((address as u64) << 14) | ((number as u64) << 9) | (1 << 7) | vif as u64
        };
        let mut payload1 = Vec::new();
        push_bits(&mut payload1, 2, 2); // alpha
        push_bits(&mut payload1, 28, 16); // link counter: both parts
        for ch in "AB".chars() {
            push_bits(
                &mut payload1,
                ALPHA_TABLE.iter().position(|&c| c == ch).unwrap() as u32,
                7,
            );
        }
        push_bits(&mut payload1, 0x11, 7); // EOM
        let cws1 = payload_message(header((0 << 4) | 0), &payload1);
        let part1 = parse_message(&cws1, false).expect("part1");
        assert_eq!(part1.text, "AB");
        assert_eq!(part1.link_counter, Some(28));
        assert_eq!(part1.data_bits, 14);

        let mut payload2 = Vec::new();
        push_bits(&mut payload2, 2, 2);
        push_bits(&mut payload2, 14, 16);
        for ch in "CD".chars() {
            push_bits(
                &mut payload2,
                ALPHA_TABLE.iter().position(|&c| c == ch).unwrap() as u32,
                7,
            );
        }
        push_bits(&mut payload2, 0x11, 7);
        let cws2 = payload_message(header((1 << 4) | 0), &payload2);
        let part2 = parse_message(&cws2, false).expect("part2");
        assert_eq!(part2.text, "CD");

        let assembled = assemble_long(vec![part1, part2], 2);
        assert_eq!(assembled.len(), 1);
        assert_eq!(assembled[0].text, "ABCD");
        assert!(assembled[0].complete);

        // Remote programming: AIT=2, AIN=1 (address), add, opid, initial address.
        let mut payload3 = Vec::new();
        push_bits(&mut payload3, 0, 2); // add
        push_bits(&mut payload3, 0x123, 13); // OPID
        push_bits(&mut payload3, 0x2ABCD, 18); // initial address
        let cws3 = payload_message(header((2 << 4) | 1), &payload3);
        let remote = parse_message(&cws3, false).expect("remote");
        assert_eq!(remote.category, "remote");
        let desc = remote.remote.as_deref().unwrap();
        assert!(desc.contains("address add"), "{desc}");
        assert!(desc.contains("opid=0x123"), "{desc}");
        assert!(desc.contains("initial_address=0x2abcd"), "{desc}");
    }

    #[test]
    fn numeric_single_part_trims_fill_and_keeps_error_counts() {
        let address = 0x123456u32;
        let number = 5u32;
        let header = ((address as u64) << 14) | ((number as u64) << 9) | (1 << 7);
        let mut payload = Vec::new();
        push_bits(&mut payload, 1, 2); // numeric category
        push_bits(&mut payload, 8, 16); // link counter: 8 content bits
        for code in [1u32, 2, 11, 11] {
            push_bits(&mut payload, code, 4); // "12" plus trailing fill spaces
        }
        let cws = payload_message(header, &payload);
        let mut part = parse_message(&cws, false).expect("numeric part");
        assert_eq!(part.link_counter, Some(8));
        assert_eq!(part.text, "12");
        assert_eq!(part.data_bits, 8);
        part.corrected_errors = 2;
        part.bit_errors = 1;
        let assembled = assemble_long(vec![part], 2);
        assert_eq!(assembled.len(), 1);
        assert_eq!(assembled[0].text, "12");
        assert!(assembled[0].complete);
        assert_eq!(assembled[0].corrected_errors, 2);
        assert_eq!(assembled[0].bit_errors, 1);
    }

    #[test]
    fn numeric_lsb_first_chars_decode_in_order() {
        let mut bits = Vec::new();
        for code in [1u8, 2, 3, 4] {
            for i in 0..4 {
                bits.push((code >> i) & 1);
            }
        }
        let (text, used) = decode_text("numeric", &bits, true);
        assert_eq!(text, "1234");
        assert_eq!(used, 16);
    }
}
