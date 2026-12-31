//! Throb / ThrobX two-tone amateur keyboard modes.
//!
//! Each symbol transmits one or two of 9 (Throb) or 11 (ThrobX) closely spaced
//! tones, amplitude-shaped by a semi-sinusoidal (Throb 1/2 and ThrobX 1/2) or
//! full Hann (Throb 4 and ThrobX 4) pulse.  The receiver mixes to complex
//! baseband at the configured centre, low-passes and decimates by 32 to 250 Hz,
//! finds the symbol timing by correlating with the pulse shape, refines a
//! small frequency offset, and identifies the strongest one/two tones per
//! symbol.

use crate::afsk::Biquad;

const FS: f64 = 8_000.0;
const DEC: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThrobMode {
    Throb1,
    Throb2,
    Throb4,
    ThrobX1,
    ThrobX2,
    ThrobX4,
}

impl ThrobMode {
    fn is_x(self) -> bool {
        matches!(self, Self::ThrobX1 | Self::ThrobX2 | Self::ThrobX4)
    }
    fn symlen(self) -> usize {
        match self {
            Self::Throb1 | Self::ThrobX1 => 8192,
            Self::Throb2 | Self::ThrobX2 => 4096,
            Self::Throb4 | Self::ThrobX4 => 2048,
        }
    }
    fn num_tones(self) -> usize {
        if self.is_x() { 11 } else { 9 }
    }
    fn semi_pulse(self) -> bool {
        matches!(
            self,
            Self::Throb1 | Self::Throb2 | Self::ThrobX1 | Self::ThrobX2
        )
    }
    fn freqs(self) -> &'static [f64] {
        match self {
            Self::Throb1 | Self::Throb2 | Self::ThrobX1 | Self::ThrobX2 => {
                if self.is_x() {
                    &THROBX_FREQS_NAR
                } else {
                    &THROB_FREQS_NAR
                }
            }
            Self::Throb4 => &THROB_FREQS_WID,
            Self::ThrobX4 => &THROBX_FREQS_WID,
        }
    }
    fn pairs(self) -> &'static [[usize; 2]] {
        if self.is_x() {
            &THROBX_PAIRS
        } else {
            &THROB_PAIRS
        }
    }
    fn charset(self) -> &'static [u8] {
        if self.is_x() {
            &THROBX_CHARS
        } else {
            &THROB_CHARS
        }
    }
}

#[derive(Clone, Debug)]
pub struct ThrobConfig {
    pub mode: ThrobMode,
    pub center_hz: f64,
}

impl Default for ThrobConfig {
    fn default() -> Self {
        Self {
            mode: ThrobMode::Throb2,
            center_hz: 1000.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ThrobMessage {
    pub time_s: f64,
    pub text: String,
    pub confidence: f32,
}

const THROB_FREQS_NAR: [f64; 9] = [-32.0, -24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0, 32.0];
const THROB_FREQS_WID: [f64; 9] = [-64.0, -48.0, -32.0, -16.0, 0.0, 16.0, 32.0, 48.0, 64.0];
const THROBX_FREQS_NAR: [f64; 11] = [
    -39.0625, -31.25, -23.4375, -15.625, -7.8125, 0.0, 7.8125, 15.625, 23.4375, 31.25, 39.0625,
];
const THROBX_FREQS_WID: [f64; 11] = [
    -78.125, -62.5, -46.875, -31.25, -15.625, 0.0, 15.625, 31.25, 46.875, 62.5, 78.125,
];

const THROB_PAIRS: [[usize; 2]; 45] = [
    [5, 5],
    [4, 5],
    [1, 2],
    [1, 3],
    [1, 4],
    [4, 6],
    [1, 5],
    [1, 6],
    [1, 7],
    [3, 7],
    [1, 8],
    [2, 3],
    [2, 4],
    [2, 8],
    [2, 5],
    [5, 6],
    [2, 6],
    [2, 9],
    [3, 4],
    [3, 5],
    [1, 9],
    [3, 6],
    [8, 9],
    [3, 8],
    [3, 3],
    [2, 2],
    [1, 1],
    [3, 9],
    [4, 7],
    [4, 8],
    [4, 9],
    [5, 7],
    [5, 8],
    [5, 9],
    [6, 7],
    [6, 8],
    [6, 9],
    [7, 8],
    [7, 9],
    [8, 8],
    [7, 7],
    [6, 6],
    [4, 4],
    [9, 9],
    [2, 7],
];
const THROB_CHARS: [u8; 45] = *b"\0ABCD\0FGHIJKLMNOPQRSTUVWXYZ1234567890,.'/)(E ";
const THROBX_PAIRS: [[usize; 2]; 55] = [
    [6, 11],
    [1, 6],
    [2, 6],
    [2, 5],
    [2, 7],
    [2, 8],
    [5, 6],
    [2, 9],
    [2, 10],
    [4, 8],
    [4, 6],
    [2, 11],
    [3, 4],
    [3, 5],
    [3, 6],
    [6, 9],
    [6, 10],
    [3, 7],
    [3, 8],
    [3, 9],
    [6, 8],
    [6, 7],
    [3, 10],
    [3, 11],
    [4, 5],
    [4, 7],
    [4, 9],
    [4, 10],
    [1, 2],
    [1, 3],
    [1, 4],
    [1, 5],
    [1, 7],
    [1, 8],
    [1, 9],
    [1, 10],
    [2, 3],
    [2, 4],
    [4, 11],
    [5, 7],
    [5, 8],
    [5, 9],
    [5, 10],
    [5, 11],
    [7, 8],
    [7, 9],
    [7, 10],
    [7, 11],
    [8, 9],
    [8, 10],
    [8, 11],
    [9, 10],
    [9, 11],
    [10, 11],
    [1, 11],
];
const THROBX_CHARS: [u8; 55] = *b"\0 ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890,.'/)(#\"+-;:?!@=\n";

fn resample_to_8k(input: &[f32], sample_rate: f64) -> Vec<f32> {
    if (sample_rate - FS).abs() < 1.0 {
        return input.to_vec();
    }
    let ratio = FS / sample_rate;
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

fn pulse(mode: ThrobMode, len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    if mode.semi_pulse() {
        for (i, slot) in out.iter_mut().enumerate() {
            let edge = len / 5;
            *slot = if i < edge {
                let x = std::f64::consts::PI * i as f64 / edge as f64;
                (0.5 * (1.0 - x.cos())) as f32
            } else if i >= len - edge {
                let j = i - (len - edge);
                let x = std::f64::consts::PI * j as f64 / edge as f64;
                (0.5 * (1.0 + x.cos())) as f32
            } else {
                1.0
            };
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            let x = 2.0 * std::f64::consts::PI * i as f64 / len as f64;
            *slot = (0.5 * (1.0 - x.cos())) as f32;
        }
    }
    out
}

fn char_to_symbol(
    mode: ThrobMode,
    ch: char,
    shift: &mut bool,
    next_space_alt: &mut bool,
) -> Vec<usize> {
    if mode.is_x() {
        if ch == '\n' {
            return vec![54];
        }
        let upper = ch.to_ascii_uppercase();
        // Find a matching symbol (avoid idle index 0 and alternate space 0/1).
        if ch == ' ' {
            let idx = if *next_space_alt { 1 } else { 0 };
            *next_space_alt = !*next_space_alt;
            return vec![idx];
        }
        for (i, &c) in THROBX_CHARS.iter().enumerate() {
            if i != 0 && i != 1 && c as char == upper {
                return vec![i];
            }
        }
        return vec![1];
    }
    let out = Vec::new();
    match ch {
        '?' => return vec![5, 20],
        '@' => return vec![5, 13],
        '=' => return vec![5, 9],
        '\n' => return vec![5, 0],
        '\r' => return out,
        _ => {}
    }
    let upper = ch.to_ascii_uppercase();
    for (i, &c) in THROB_CHARS.iter().enumerate() {
        if i == 0 || i == 5 {
            continue;
        }
        if c as char == upper {
            return vec![i];
        }
    }
    // Unsupported characters become space (index 44; index 43 is 'E').
    let _ = shift;
    vec![44]
}

/// Encode text into Throb symbol indices (useful for tests and future TX).
pub fn encode_symbols(mode: ThrobMode, text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut shift = false;
    let mut alt = false;
    for ch in text.chars() {
        out.extend(char_to_symbol(mode, ch, &mut shift, &mut alt));
    }
    out
}

/// Generate 8 kHz audio samples from Throb symbol indices (centre frequency
/// `center_hz`).
pub fn synthesize_symbols(mode: ThrobMode, symbols: &[usize], center_hz: f64) -> Vec<f32> {
    let symlen = mode.symlen();
    let p = pulse(mode, symlen);
    let freqs = mode.freqs();
    let pairs = mode.pairs();
    let mut out = Vec::with_capacity(symlen * symbols.len());
    for &sym in symbols {
        let (t1, t2) = if mode.is_x() {
            (pairs[sym][0] - 1, pairs[sym][1] - 1)
        } else {
            (pairs[sym][0] - 1, pairs[sym][1] - 1)
        };
        let w1 = 2.0 * std::f64::consts::PI * (center_hz + freqs[t1]) / FS;
        let w2 = 2.0 * std::f64::consts::PI * (center_hz + freqs[t2]) / FS;
        for i in 0..symlen {
            let v = 0.5 * ((w1 * i as f64).sin() + (w2 * i as f64).sin()) * p[i] as f64;
            out.push((v * 0.5) as f32);
        }
    }
    out
}

struct Template {
    re: Vec<f32>,
    im: Vec<f32>,
    width: usize,
}

fn templates(mode: ThrobMode) -> Vec<Template> {
    let symlen = mode.symlen();
    let r = symlen / DEC;
    let p = pulse(mode, symlen);
    let freqs = mode.freqs();
    let mut out = Vec::new();
    for &f in freqs {
        let mut re = vec![0.0f32; r];
        let mut im = vec![0.0f32; r];
        for j in 0..r {
            let sample = j * DEC;
            let ph = -2.0 * std::f64::consts::PI * f * sample as f64 / FS;
            let a = p[sample];
            re[j] = (a as f64 * ph.cos()) as f32;
            im[j] = (a as f64 * ph.sin()) as f32;
        }
        out.push(Template { re, im, width: r });
    }
    out
}

fn correlate(z: &[(f32, f32)], start: usize, tmpl: &Template) -> f32 {
    let mut sr = 0.0f64;
    let mut si = 0.0f64;
    for j in 0..tmpl.width {
        let (zr, zi) = z[start + j];
        let tr = tmpl.re[j];
        let ti = tmpl.im[j];
        sr += zr as f64 * tr as f64 - zi as f64 * ti as f64;
        si += zr as f64 * ti as f64 + zi as f64 * tr as f64;
    }
    ((sr * sr + si * si).sqrt()) as f32
}

fn magnitudes(z: &[(f32, f32)], start: usize, templates: &[Template], delta_hz: f64) -> Vec<f32> {
    if delta_hz == 0.0 {
        templates.iter().map(|t| correlate(z, start, t)).collect()
    } else {
        let mut out = Vec::with_capacity(templates.len());
        let r = templates[0].width;
        for (ti, t) in templates.iter().enumerate() {
            let _ = ti;
            // Re-correlate with a small frequency rotation delta_hz.
            let step = -2.0 * std::f64::consts::PI * delta_hz * DEC as f64 / FS;
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for j in 0..r {
                let ph = step * j as f64;
                let (c, s) = (ph.cos(), ph.sin());
                let (zr, zi) = z[start + j];
                let tr = t.re[j] as f64;
                let ti = t.im[j] as f64;
                let ar = zr as f64 * tr - zi as f64 * ti;
                let ai = zr as f64 * ti + zi as f64 * tr;
                sr += ar * c - ai * s;
                si += ar * s + ai * c;
            }
            out.push(((sr * sr + si * si).sqrt()) as f32);
        }
        out
    }
}

fn baseband(audio: &[f32], center_hz: f64) -> Vec<(f32, f32)> {
    let n = audio.len();
    let w = 2.0 * std::f64::consts::PI * center_hz / FS;
    let (mut c, mut s) = (1.0f64, 0.0f64);
    let (cw, sw) = (w.cos(), w.sin());
    let mut li = [
        Biquad::lowpass(FS, 160.0, 0.707),
        Biquad::lowpass(FS, 160.0, 0.707),
    ];
    let mut lq = [
        Biquad::lowpass(FS, 160.0, 0.707),
        Biquad::lowpass(FS, 160.0, 0.707),
    ];
    let mut out = Vec::with_capacity(n / DEC + 1);
    for (i, &sample) in audio.iter().enumerate() {
        // Complex mix by exp(-j w i).
        let mi = c * sample as f64;
        let mq = -s * sample as f64;
        let nc = c * cw - s * sw;
        let ns = s * cw + c * sw;
        c = nc;
        s = ns;
        let mut fi = mi as f32;
        let mut fq = mq as f32;
        for stage in &mut li {
            fi = stage.process(fi);
        }
        for stage in &mut lq {
            fq = stage.process(fq);
        }
        if (i + 1) % DEC == 0 {
            out.push((fi, fq));
        }
    }
    out
}

/// Decode Throb / ThrobX text from an audio buffer.
pub fn decode_throb(samples: &[f32], sample_rate: f64, config: &ThrobConfig) -> Vec<ThrobMessage> {
    if samples.is_empty() || sample_rate <= 0.0 {
        return Vec::new();
    }
    let audio = resample_to_8k(samples, sample_rate);
    let mode = config.mode;
    let symlen = mode.symlen();
    let r = symlen / DEC;
    let z = baseband(&audio, config.center_hz);
    if z.len() < r * 2 {
        return Vec::new();
    }
    let tmpl = templates(mode);
    let ntones = mode.num_tones();
    // Find symbol timing offset in the decimated stream using a few symbols.
    let probe = ((z.len() / r).min(4)).max(1);
    let mut best_offset = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for off in 0..r {
        let mut score = 0.0f32;
        let mut blocks = 0usize;
        for k in 0..probe {
            let start = off + k * r;
            if start + r > z.len() {
                break;
            }
            let mags = magnitudes(&z, start, &tmpl, 0.0);
            let mut m1 = 0.0f32;
            let mut m2 = 0.0f32;
            for &m in &mags {
                if m > m1 {
                    m2 = m1;
                    m1 = m;
                } else if m > m2 {
                    m2 = m;
                }
            }
            score += m1 * m1 + m2 * m2;
            blocks += 1;
        }
        if blocks > 0 {
            let avg = score / blocks as f32;
            if avg > best_score {
                best_score = avg;
                best_offset = off;
            }
        }
    }
    if !best_score.is_finite() || best_score <= 0.0 {
        return Vec::new();
    }
    // Refine frequency offset over a small window using up to 3 symbols.
    let nsym = (z.len() - best_offset) / r;
    let freqs = mode.freqs();
    let check_syms = nsym.min(3).max(1);
    let mut best_delta = 0.0f64;
    let mut best_dscore = f32::NEG_INFINITY;
    let mut delta = -12.0f64;
    while delta <= 12.0 + 1e-9 {
        let mut score = 0.0f32;
        for k in 0..check_syms {
            let start = best_offset + k * r;
            if start + r > z.len() {
                break;
            }
            let mags = magnitudes(&z, start, &tmpl, delta);
            let mut m1 = 0.0f32;
            let mut m2 = 0.0f32;
            for &m in &mags {
                if m > m1 {
                    m2 = m1;
                    m1 = m;
                } else if m > m2 {
                    m2 = m;
                }
            }
            score += m1 * m1 + m2 * m2;
        }
        if score > best_dscore {
            best_dscore = score;
            best_delta = delta;
        }
        delta += 0.5;
    }
    let _ = freqs;
    // Decode symbols.
    let pairs = mode.pairs();
    let chars = mode.charset();
    let mut shift = false;
    let mut lastchar = '\0';
    let mut x_idle = 0usize;
    let mut x_space = 1usize;
    let mut text = String::new();
    let mut conf_sum = 0.0f64;
    let mut conf_count = 0usize;
    for k in 0..nsym {
        let start = best_offset + k * r;
        let mags = magnitudes(&z, start, &tmpl, best_delta);
        let mut tone1 = 0usize;
        let mut m1 = -1.0f32;
        for (i, &m) in mags.iter().enumerate() {
            if m > m1 {
                m1 = m;
                tone1 = i;
            }
        }
        let mut m2 = -1.0f32;
        let mut t2 = 0usize;
        for (i, &m) in mags.iter().enumerate() {
            if i != tone1 && m > m2 {
                m2 = m;
                t2 = i;
            }
        }
        let mut tone2 = t2;
        if !mode.is_x() && m1 > m2 * 2.0 {
            tone2 = tone1;
        }
        if tone1 > tone2 {
            std::mem::swap(&mut tone1, &mut tone2);
        }
        let sig = (m1 + m2) * 0.5;
        let mut noise = 0.0f32;
        for (i, &m) in mags.iter().enumerate() {
            if i != tone1 && i != tone2 {
                noise += m;
            }
        }
        noise /= (ntones.saturating_sub(2)).max(1) as f32;
        let conf = if noise > 1e-9 { sig / noise } else { 0.0 };
        if conf.is_finite() {
            conf_sum += conf as f64;
            conf_count += 1;
        }
        if mode.is_x() {
            for (i, pair) in pairs.iter().enumerate() {
                if pair[0] == tone1 + 1 && pair[1] == tone2 + 1 {
                    if i == x_space || i == x_idle {
                        if lastchar != '\0' && lastchar != ' ' {
                            text.push(' ');
                            lastchar = ' ';
                        } else {
                            lastchar = '\0';
                        }
                        std::mem::swap(&mut x_idle, &mut x_space);
                    } else {
                        let c = chars[i] as char;
                        if c != '\0' {
                            text.push(c);
                            lastchar = c;
                        }
                    }
                    break;
                }
            }
        } else {
            if shift {
                match (tone1, tone2) {
                    (0, 8) => text.push('?'),
                    (1, 7) => text.push('@'),
                    (2, 6) => text.push('='),
                    (4, 4) => text.push('\n'),
                    _ => {}
                }
                shift = false;
                continue;
            }
            if tone1 == 3 && tone2 == 5 {
                shift = true;
                continue;
            }
            for (i, pair) in pairs.iter().enumerate() {
                if pair[0] == tone1 + 1 && pair[1] == tone2 + 1 {
                    let c = chars[i] as char;
                    if c != '\0' {
                        text.push(c);
                    }
                    break;
                }
            }
        }
    }
    let trimmed = text.trim_matches(|c: char| c == ' ' || c == '\r' || c == '\n');
    if trimmed.is_empty() {
        return Vec::new();
    }
    vec![ThrobMessage {
        time_s: (best_offset * DEC) as f64 / FS,
        text: trimmed.to_string(),
        confidence: (conf_sum / conf_count.max(1) as f64) as f32,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_characters_match_shift_symbol_table() {
        // Shift symbol is pair index 5 ([4,6] 1-based tones); shifted '='
        // is pair index 9 ([3,7] 1-based -> tones 2,6 zero-based).
        assert_eq!(THROB_PAIRS[5], [4, 6]);
        assert_eq!(THROB_PAIRS[9], [3, 7]);
        assert_eq!(encode_symbols(ThrobMode::Throb2, "="), vec![5, 9]);
        assert_eq!(encode_symbols(ThrobMode::Throb2, "?"), vec![5, 20]);
        assert_eq!(encode_symbols(ThrobMode::Throb2, "@"), vec![5, 13]);
        assert_eq!(encode_symbols(ThrobMode::Throb2, "\n"), vec![5, 0]);
        // Standard fldigi ThrobCharSet: 43 = 'E', 44 = space.
        assert_eq!(THROB_CHARS[43], b'E');
        assert_eq!(THROB_CHARS[44], b' ');
        // Unsupported characters map to space (44), not the letter E (43).
        assert_eq!(encode_symbols(ThrobMode::Throb2, "#"), vec![44]);
        assert_eq!(encode_symbols(ThrobMode::Throb2, "A=B"), vec![1, 5, 9, 2]);
    }

    #[test]
    fn encodes_and_decodes_throb_variants() {
        for (mode, text) in [
            (ThrobMode::Throb1, "CQ DE K1ABC"),
            (ThrobMode::Throb2, "CQ DE K1ABC"),
            (ThrobMode::Throb4, "CQ DE K1ABC"),
            (ThrobMode::ThrobX1, "CQ DE K1ABC"),
            (ThrobMode::ThrobX2, "CQ DE K1ABC"),
            (ThrobMode::ThrobX4, "CQ DE K1ABC"),
        ] {
            let symbols = encode_symbols(mode, text);
            let mut audio = vec![0.0f32; 2048];
            audio.extend_from_slice(&synthesize_symbols(mode, &symbols, 1000.0));
            let config = ThrobConfig {
                mode,
                center_hz: 1000.0,
            };
            let msgs = decode_throb(&audio, FS, &config);
            assert!(
                msgs.iter().any(|m| m.text.contains(text)),
                "{mode:?}: {msgs:?}"
            );
        }
    }
}
