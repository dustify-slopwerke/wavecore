//! MPT1327 trunked-radio control-channel decoder.
//!
//! MPT1327 control channels are 1200 bit/s FFSK (1200 Hz = binary 1,
//! 1800 Hz = binary 0).  Messages are 64-bit codewords with the first
//! transmitted bit as the most significant bit: bit 1 selects system
//! (0) vs traffic/control (1) words, bits 1–48 carry information, bits
//! 49–63 are the BCH(63,48) check field (`x^15+x^14+x^13+x^11+x^4+x^2+1`,
//! cleverly inverted) and bit 64 is an overall even-parity bit.  System
//! words end with sync 0xC4D7 (CCSC) or 0x3B28 (DCSC); traffic words are
//! parsed into GTC, ALH, ACK, AHY, MARK, MAINT, CLEAR, MOVE and BCAST
//! messages.

pub const BAUD: f64 = 1200.0;
pub const MARK_HZ: f64 = 1200.0; // binary 1
pub const SPACE_HZ: f64 = 1800.0; // binary 0
pub const SYNC_CCSC: u16 = 0xC4D7;
pub const SYNC_DCSC: u16 = 0x3B28;

#[derive(Clone, Debug, PartialEq)]
pub struct Mpt1327Message {
    pub time_s: f64,
    /// Message mnemonic (CCSC, DCSC, DATA, GTC, ALH, AHY, ACK, MARK,
    /// MAINT, CLEAR, MOVE, BCAST, ...).
    pub kind: String,
    pub system: Option<u16>,
    pub prefix: Option<u16>,
    pub ident1: Option<u16>,
    pub ident2: Option<u16>,
    pub channel: Option<u16>,
    pub summary: String,
    pub fields: Vec<(String, String)>,
    pub word: u64,
    pub corrected: bool,
}

/// BCH(63,48) remainder for a 48-bit information field.
pub fn bch_remainder(info: u64) -> u16 {
    let info = info & 0xFFFF_FFFF_FFFF;
    let mut r: u16 = 0;
    for i in (0..48).rev() {
        let feedback = (((info >> i) & 1) as u16 ^ (r >> 14)) & 1;
        r = (r << 1) & 0x7FFF;
        if feedback != 0 {
            r ^= 0x6815;
        }
    }
    r
}

/// True when a 64-bit word satisfies the BCH check and even overall parity.
pub fn codeword_ok(cw: u64) -> bool {
    if cw.count_ones() % 2 != 0 {
        return false;
    }
    let compare = ((cw >> 1) & 0x7FFF) as u16;
    compare == (bch_remainder(cw >> 16) ^ 1)
}

/// Validate a codeword, correcting a single bit error if possible.
/// Returns the corrected word and whether a correction was applied.
pub fn validate_codeword(cw: u64) -> Option<(u64, bool)> {
    if codeword_ok(cw) {
        return Some((cw, false));
    }
    for bit in 0..64 {
        let candidate = cw ^ (1u64 << bit);
        if codeword_ok(candidate) {
            return Some((candidate, true));
        }
    }
    None
}

/// Extract bits `first..=last` (1-based, first transmitted bit is bit 1).
fn field(cw: u64, first: usize, last: usize) -> u64 {
    if last < first || last > 64 {
        return 0;
    }
    let width = last - first + 1;
    let shift = 64 - last;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    (cw >> shift) & mask
}

fn ident_label(ident: u64) -> String {
    match ident {
        0 => "DUMMYI".to_owned(),
        8101 => "PSTNGI".to_owned(),
        8102 => "PABXI".to_owned(),
        8103 => "DNI".to_owned(),
        8185 => "REGI".to_owned(),
        8186 => "INCI".to_owned(),
        8187 => "DIVERTI".to_owned(),
        8188 => "SDMI".to_owned(),
        8189 => "IPFIXI".to_owned(),
        8190 => "TSCI".to_owned(),
        8191 => "ALLI".to_owned(),
        other => other.to_string(),
    }
}

fn defined_function(msg_type: u64, func: u64) -> Option<&'static str> {
    match (msg_type, func) {
        (0, 0) => Some("ALH"),
        (0, 1) => Some("ALHS"),
        (0, 2) => Some("ALHD"),
        (0, 3) => Some("ALHE"),
        (0, 4) => Some("ALHR"),
        (0, 5) => Some("ALHX"),
        (0, 6) => Some("ALHF"),
        (1, 0) => Some("ACK"),
        (1, 1) => Some("ACKI"),
        (1, 2) => Some("ACKQ"),
        (1, 3) => Some("ACKX"),
        (1, 4) => Some("ACKV"),
        (1, 5) => Some("ACKE"),
        (1, 6) => Some("ACKT"),
        (1, 7) => Some("ACKB"),
        (2, 0) => Some("AHY"),
        (2, 2) => Some("AHYX"),
        (2, 5) => Some("AHYP"),
        (2, 6) => Some("AHYQ"),
        (2, 7) => Some("AHYC"),
        (3, 0) => Some("MARK"),
        (3, 1) => Some("MAINT"),
        (3, 2) => Some("CLEAR"),
        (3, 3) => Some("MOVE"),
        (3, 4) => Some("BCAST"),
        _ => None,
    }
}

/// Parse a validated 64-bit MPT1327 codeword.
pub fn parse_word(cw: u64, time_s: f64, corrected: bool) -> Option<Mpt1327Message> {
    let mut fields: Vec<(String, String)> = Vec::new();
    let bit1 = field(cw, 1, 1);
    if bit1 == 0 {
        let low = (cw & 0xFFFF) as u16;
        let sys = field(cw, 2, 16) as u16;
        if low == SYNC_CCSC || low == SYNC_DCSC {
            let kind = if low == SYNC_CCSC { "CCSC" } else { "DCSC" };
            fields.push(("System".to_owned(), format!("0x{sys:04X}")));
            fields.push(("Sync".to_owned(), format!("0x{low:04X}")));
            let summary = format!("{kind} system 0x{sys:04X}");
            return Some(Mpt1327Message {
                time_s,
                kind: kind.to_owned(),
                system: Some(sys),
                prefix: None,
                ident1: None,
                ident2: None,
                channel: None,
                summary,
                fields,
                word: cw,
                corrected,
            });
        }
        let info = (cw >> 16) & 0xFFFF_FFFF_FFFF;
        fields.push(("Info".to_owned(), format!("0x{info:012X}")));
        return Some(Mpt1327Message {
            time_s,
            kind: "DATA".to_owned(),
            system: None,
            prefix: None,
            ident1: None,
            ident2: None,
            channel: None,
            summary: format!("DATA 0x{info:012X}"),
            fields,
            word: cw,
            corrected,
        });
    }

    let pfix = field(cw, 2, 8);
    let ident1 = field(cw, 9, 21);
    fields.push(("Prefix".to_owned(), pfix.to_string()));
    fields.push(("Ident1".to_owned(), ident_label(ident1)));
    let mut message = Mpt1327Message {
        time_s,
        kind: String::new(),
        system: None,
        prefix: Some(pfix as u16),
        ident1: Some(ident1 as u16),
        ident2: None,
        channel: None,
        summary: String::new(),
        fields,
        word: cw,
        corrected,
    };

    // Go To Channel when bit 22 is zero.
    if field(cw, 22, 22) == 0 {
        let d = field(cw, 23, 23);
        let chan = field(cw, 24, 33);
        let ident2 = field(cw, 34, 46);
        let n = field(cw, 47, 48);
        message.kind = "GTC".to_owned();
        message.ident2 = Some(ident2 as u16);
        message.channel = Some(chan as u16);
        message.fields.push(("D".to_owned(), d.to_string()));
        message
            .fields
            .push(("Channel".to_owned(), chan.to_string()));
        message
            .fields
            .push(("Ident2".to_owned(), ident_label(ident2)));
        message.fields.push(("N".to_owned(), n.to_string()));
        message.summary = format!(
            "GTC {} -> {} ch {}",
            ident_label(ident1),
            ident_label(ident2),
            chan
        );
        return Some(message);
    }

    let cat = field(cw, 23, 25);
    let msg_type = field(cw, 26, 27);
    let func = field(cw, 28, 30);
    if cat != 0 {
        let params = field(cw, 26, 48);
        message.kind = "UNDECODED".to_owned();
        message.fields.push(("CAT".to_owned(), cat.to_string()));
        message
            .fields
            .push(("Params".to_owned(), format!("0x{params:06X}")));
        message.summary = format!("UNDECODED cat {cat} {} 0x{params:06X}", ident_label(ident1));
        return Some(message);
    }
    let Some(name) = defined_function(msg_type, func) else {
        let params = field(cw, 31, 48);
        message.kind = "UNDECODED".to_owned();
        message
            .fields
            .push(("Type".to_owned(), msg_type.to_string()));
        message.fields.push(("Func".to_owned(), func.to_string()));
        message
            .fields
            .push(("Params".to_owned(), format!("0x{params:05X}")));
        message.summary = format!(
            "UNDECODED type {msg_type} func {func} {} 0x{params:05X}",
            ident_label(ident1)
        );
        return Some(message);
    };
    message.kind = name.to_owned();

    match (msg_type, func) {
        (0, 0..=6) => {
            let chan4 = field(cw, 31, 34);
            let wt = field(cw, 35, 37);
            let m = field(cw, 40, 44);
            let n = field(cw, 45, 48);
            message.channel = Some(chan4 as u16);
            message.fields.push(("CHAN4".to_owned(), chan4.to_string()));
            message.fields.push(("WT".to_owned(), wt.to_string()));
            message.fields.push(("M".to_owned(), m.to_string()));
            message.fields.push(("N".to_owned(), n.to_string()));
            message.summary = format!(
                "{name} {} ch {chan4} wt {wt} M {m} N {n}",
                ident_label(ident1)
            );
        }
        (1, 0..=7) => {
            let ident2 = field(cw, 31, 43);
            let qual = field(cw, 44, 44);
            let n = field(cw, 45, 48);
            message.ident2 = Some(ident2 as u16);
            message
                .fields
                .push(("Ident2".to_owned(), ident_label(ident2)));
            message.fields.push(("Qual".to_owned(), qual.to_string()));
            message.fields.push(("N".to_owned(), n.to_string()));
            message.summary = format!("{name} {} -> {}", ident_label(ident1), ident_label(ident2));
        }
        (2, 0 | 2 | 5 | 6 | 7) => {
            let ident2 = field(cw, 31, 43);
            message.ident2 = Some(ident2 as u16);
            message
                .fields
                .push(("Ident2".to_owned(), ident_label(ident2)));
            match func {
                0 => {
                    let d = field(cw, 44, 44);
                    let point = field(cw, 45, 45);
                    let check = field(cw, 46, 46);
                    let e = field(cw, 47, 47);
                    let ad = field(cw, 48, 48);
                    message.fields.push(("D".to_owned(), d.to_string()));
                    message.fields.push(("POINT".to_owned(), point.to_string()));
                    message.fields.push(("CHECK".to_owned(), check.to_string()));
                    message.fields.push(("E".to_owned(), e.to_string()));
                    message.fields.push(("AD".to_owned(), ad.to_string()));
                }
                6 => {
                    let status = field(cw, 44, 48);
                    message
                        .fields
                        .push(("Status".to_owned(), status.to_string()));
                }
                7 => {
                    let slots = field(cw, 44, 45);
                    let desc = field(cw, 46, 48);
                    message.fields.push(("Slots".to_owned(), slots.to_string()));
                    message.fields.push(("Desc".to_owned(), desc.to_string()));
                }
                _ => {}
            }
            message.summary = format!("{name} {} -> {}", ident_label(ident1), ident_label(ident2));
        }
        (3, 0) => {
            let chan4 = field(cw, 2, 5);
            let sys = field(cw, 7, 21);
            message.system = Some(sys as u16);
            message.channel = Some(chan4 as u16);
            message.fields.push(("CHAN4".to_owned(), chan4.to_string()));
            message
                .fields
                .push(("System".to_owned(), format!("0x{sys:04X}")));
            message.summary = format!("MARK system 0x{sys:04X} ch {chan4}");
        }
        (3, 1) => {
            let chan = field(cw, 31, 40);
            let oper = field(cw, 41, 43);
            message.channel = Some(chan as u16);
            message
                .fields
                .push(("Channel".to_owned(), chan.to_string()));
            message.fields.push(("Oper".to_owned(), oper.to_string()));
            message.summary = format!("MAINT {} ch {chan} oper {oper}", ident_label(ident1));
        }
        (3, 2) => {
            let chan = field(cw, 2, 11);
            let cont = field(cw, 12, 21);
            message.channel = Some(chan as u16);
            message
                .fields
                .push(("Channel".to_owned(), chan.to_string()));
            message.fields.push(("CONT".to_owned(), cont.to_string()));
            message.summary = format!("CLEAR ch {chan} cont {cont}");
        }
        (3, 3) => {
            let cont = field(cw, 31, 40);
            let m = field(cw, 41, 45);
            message.fields.push(("CONT".to_owned(), cont.to_string()));
            message.fields.push(("M".to_owned(), m.to_string()));
            message.summary = format!("MOVE {} -> CONT {cont} M {m}", ident_label(ident1));
        }
        (3, 4) => {
            let sysdef = field(cw, 2, 6);
            let sys = field(cw, 7, 21);
            message.system = Some(sys as u16);
            message
                .fields
                .push(("SYSDEF".to_owned(), sysdef.to_string()));
            message
                .fields
                .push(("System".to_owned(), format!("0x{sys:04X}")));
            match sysdef {
                0 | 1 => {
                    let chan = field(cw, 31, 40);
                    message.channel = Some(chan as u16);
                    message
                        .fields
                        .push(("Channel".to_owned(), chan.to_string()));
                    message.summary = format!("BCAST sysdef {sysdef} system 0x{sys:04X} ch {chan}");
                }
                2 => {
                    let per = field(cw, 31, 31);
                    let ival = field(cw, 32, 36);
                    let pon = field(cw, 37, 37);
                    let id = field(cw, 38, 38);
                    message.fields.push(("PER".to_owned(), per.to_string()));
                    message.fields.push(("IVAL".to_owned(), ival.to_string()));
                    message.fields.push(("PON".to_owned(), pon.to_string()));
                    message.fields.push(("ID".to_owned(), id.to_string()));
                    message.summary = format!("BCAST sysdef 2 system 0x{sys:04X}");
                }
                4 | 5 => {
                    let chan = field(cw, 31, 40);
                    let adj = field(cw, 45, 48);
                    message.channel = Some(chan as u16);
                    message
                        .fields
                        .push(("Channel".to_owned(), chan.to_string()));
                    message
                        .fields
                        .push(("Adjacent site".to_owned(), adj.to_string()));
                    message.summary =
                        format!("BCAST sysdef {sysdef} system 0x{sys:04X} ch {chan} adj {adj}");
                }
                _ => {
                    let params = field(cw, 31, 48);
                    message
                        .fields
                        .push(("Params".to_owned(), format!("0x{params:05X}")));
                    message.summary = format!("BCAST sysdef {sysdef} system 0x{sys:04X}");
                }
            }
        }
        _ => {}
    }
    Some(message)
}

#[derive(Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

impl std::ops::Add for C64 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}
impl std::ops::Sub for C64 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}
impl std::ops::Mul<f64> for C64 {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
        Self::new(self.re * o, self.im * o)
    }
}

struct PrefixDft {
    mark: Vec<C64>,
    space: Vec<C64>,
}

impl PrefixDft {
    fn build(samples: &[f32], sample_rate: f64) -> Self {
        let n = samples.len();
        let mut mark = Vec::with_capacity(n + 1);
        let mut space = Vec::with_capacity(n + 1);
        let step = |hz: f64| {
            let a = -2.0 * std::f64::consts::PI * hz / sample_rate;
            C64::new(a.cos(), a.sin())
        };
        let cstep = |a: C64, b: C64| C64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
        let m_step = step(MARK_HZ);
        let s_step = step(SPACE_HZ);
        let mut m_osc = C64::new(1.0, 0.0);
        let mut s_osc = C64::new(1.0, 0.0);
        let mut acc_m = C64::default();
        let mut acc_s = C64::default();
        mark.push(acc_m);
        space.push(acc_s);
        for (i, &x) in samples.iter().enumerate() {
            let x = x as f64;
            acc_m = acc_m + m_osc * x;
            acc_s = acc_s + s_osc * x;
            mark.push(acc_m);
            space.push(acc_s);
            m_osc = cstep(m_osc, m_step);
            s_osc = cstep(s_osc, s_step);
            if i % 4096 == 4095 {
                let norm = (m_osc.re * m_osc.re + m_osc.im * m_osc.im).sqrt();
                if norm > 1e-12 {
                    m_osc = m_osc * (1.0 / norm);
                }
                let norm = (s_osc.re * s_osc.re + s_osc.im * s_osc.im).sqrt();
                if norm > 1e-12 {
                    s_osc = s_osc * (1.0 / norm);
                }
            }
        }
        Self { mark, space }
    }

    fn bit(&self, start: f64, end: f64) -> bool {
        let n = self.mark.len().saturating_sub(1);
        let a = (start.round() as i64).clamp(0, n as i64) as usize;
        let b = (end.round() as i64).clamp(0, n as i64) as usize;
        if b <= a {
            return false;
        }
        let m = self.mark[b] - self.mark[a];
        let s = self.space[b] - self.space[a];
        m.re * m.re + m.im * m.im > s.re * s.re + s.im * s.im
    }
}

/// Search one polarity of a sliced bit stream for valid MPT1327 codewords.
fn decode_mpt_bits(
    bits: &[bool],
    sps: f64,
    sample_rate: f64,
    out: &mut Vec<Mpt1327Message>,
) {
    if bits.len() < 64 {
        return;
    }
let mut shift: u64 = 0;
    let mut last_anchor: Option<usize> = None;
    for (index, &bit) in bits.iter().enumerate() {
        shift = (shift << 1) | bit as u64;
        if index < 63 {
            continue;
        }
        let word_start = index + 1 - 64;
        let low = (shift & 0xFFFF) as u16;
        // Preceding 16-bit marker (SYNC or SYNT), if available.
        let mut preceded_by_marker = false;
        if word_start >= 16 {
            let mut marker: u16 = 0;
            for &mbit in &bits[word_start - 16..word_start] {
                marker = (marker << 1) | mbit as u16;
            }
            preceded_by_marker = marker == SYNC_CCSC || marker == SYNC_DCSC;
        }
        let aligned_continuation = last_anchor
            .is_some_and(|anchor| word_start > anchor && (word_start - anchor) % 64 == 0);
        let is_system_tail = low == SYNC_CCSC || low == SYNC_DCSC;
        if !(is_system_tail || preceded_by_marker || aligned_continuation) {
            continue;
        }
        let Some((cw, corrected)) = validate_codeword(shift) else {
            continue;
        };
        let bit1 = (cw >> 63) & 1;
        let kind_system_tail = bit1 == 0 && is_system_tail;
        let kind_prefixed = bit1 == 1 && (preceded_by_marker || aligned_continuation);
        if !(kind_system_tail || kind_prefixed) {
            continue;
        }
        let time_s = word_start as f64 * sps / sample_rate;
        if out
            .iter()
            .any(|existing| existing.word == cw && (existing.time_s - time_s).abs() < 0.15)
        {
            continue;
        }
        if let Some(mut message) = parse_word(cw, time_s, corrected) {
            message.time_s = time_s;
            out.push(message);
            last_anchor = Some(word_start);
        }
    }
}

/// Decode MPT1327 control-channel codewords from discriminator audio.
pub fn decode_mpt1327(samples: &[f32], sample_rate: f64) -> Vec<Mpt1327Message> {
    if samples.is_empty() || sample_rate <= BAUD * 4.0 {
        return Vec::new();
    }
    let prefix = PrefixDft::build(samples, sample_rate);
    let mut out: Vec<Mpt1327Message> = Vec::new();
    const PHASES: usize = 8;
    const SCALES: [f64; 11] = [
        0.995, 0.996, 0.997, 0.998, 0.999, 1.0, 1.001, 1.002, 1.003, 1.004, 1.005,
    ];
    for &scale in &SCALES {
        let sps = sample_rate / (BAUD * scale);
        let window = sps * 0.75;
        let max_center = (prefix.mark.len() - 1) as f64;
        for phase_index in 0..PHASES {
            let phase = (phase_index as f64 + 0.5) / PHASES as f64 - 0.5;
            let mut bits: Vec<bool> = Vec::new();
            let mut k = 0usize;
            loop {
                let center = (k as f64 + 0.5 + phase) * sps;
                if center - window / 2.0 < 0.0 || center + window / 2.0 > max_center {
                    break;
                }
                bits.push(prefix.bit(center - window / 2.0, center + window / 2.0));
                k += 1;
            }
            if bits.len() < 64 {
                continue;
            }
            decode_mpt_bits(&bits, sps, sample_rate, &mut out);
            let inverted: Vec<bool> = bits.iter().map(|&bit| !bit).collect();
            decode_mpt_bits(&inverted, sps, sample_rate, &mut out);
        }
    }
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_field(word: &mut u64, first: usize, last: usize, value: u64) {
        let width = last - first + 1;
        let shift = 64 - last;
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        *word = (*word & !(mask << shift)) | ((value & mask) << shift);
    }

    fn encode_info(info: u64) -> u64 {
        let info = info & 0xFFFF_FFFF_FFFF;
        let rem = bch_remainder(info);
        let compare = (rem ^ 1) & 0x7FFF;
        let mut cw = (info << 16) | ((compare as u64) << 1);
        if cw.count_ones() % 2 == 1 {
            cw |= 1;
        }
        cw
    }

    fn encode_fields(fields: &[(usize, usize, u64)]) -> u64 {
        let mut word = 0u64;
        for &(first, last, value) in fields {
            set_field(&mut word, first, last, value);
        }
        encode_info(word >> 16)
    }

    fn modulate(bits: &[bool], sample_rate: f64) -> Vec<f32> {
        let sps = sample_rate / BAUD;
        let mut out = Vec::new();
        let mut phase = 0.0f64;
        let mut end_ms = 0.0f64;
        let _ = &mut end_ms;
        for (index, &bit) in bits.iter().enumerate() {
            let start = (index as f64 * sps).round() as usize;
            let end = (((index + 1) as f64) * sps).round() as usize;
            let freq = if bit { MARK_HZ } else { SPACE_HZ };
            let w = 2.0 * std::f64::consts::PI * freq / sample_rate;
            for _ in start..end {
                phase += w;
                out.push((phase.sin() * 0.5) as f32);
            }
        }
        let mut padded = vec![0.0f32; (sample_rate * 0.05) as usize];
        padded.extend(out);
        padded.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.05) as usize));
        padded
    }

    #[test]
    fn codeword_bch_roundtrip_and_gtc_parse() {
        let cw = encode_fields(&[
            (1, 1, 1),
            (2, 8, 3),
            (9, 21, 1234),
            (22, 22, 0),
            (24, 33, 45),
            (34, 46, 567),
            (47, 48, 2),
        ]);
        assert!(codeword_ok(cw));
        let (corrected, was_corrected) = validate_codeword(cw).expect("valid");
        assert_eq!(corrected, cw);
        assert!(!was_corrected);
        // A single-bit corruption is detected and corrected.
        let bad = cw ^ (1 << 20);
        let (fixed, was_corrected) = validate_codeword(bad).expect("correctable");
        assert_eq!(fixed, cw);
        assert!(was_corrected);
        let message = parse_word(cw, 0.0, false).expect("parse");
        assert_eq!(message.kind, "GTC");
        assert_eq!(message.prefix, Some(3));
        assert_eq!(message.ident1, Some(1234));
        assert_eq!(message.ident2, Some(567));
        assert_eq!(message.channel, Some(45));
        assert!(
            message.summary.contains("GTC 1234 -> 567 ch 45"),
            "{}",
            message.summary
        );
    }

    #[test]
    fn parses_system_ccsc_word() {
        // Find the bits 17–32 filler that makes a CCSC system word valid.
        let mut found = None;
        for mid in 0..=0xFFFFu64 {
            if let Some(cw) = {
                let mut word = 0u64;
                set_field(&mut word, 2, 16, 0x1234);
                set_field(&mut word, 17, 32, mid);
                set_field(&mut word, 33, 48, 0xAAAA);
                let info = word >> 16;
                let rem = bch_remainder(info);
                let compare = ((rem ^ 1) & 0x7FFF) as u64;
                let mut cw = (info << 16) | ((compare) << 1);
                // Low 16 bits are now compare<<1 | parity; match CCSC sync.
                let sync = SYNC_CCSC as u64;
                if (cw & 0xFFFE) != (sync & 0xFFFE) {
                    None
                } else {
                    if (cw & 1) != (sync & 1) {
                        // parity bit part of sync; leave; overall parity must
                        // be even, the sync fixes bit 64.
                        cw = (cw & !1) | (sync & 1);
                    }
                    codeword_ok(cw).then_some(cw)
                }
            } {
                found = Some(cw);
                break;
            }
        }
        let cw = found.expect("CCSC system codeword");
        let message = parse_word(cw, 0.0, false).expect("parse");
        assert_eq!(message.kind, "CCSC");
        assert_eq!(message.system, Some(0x1234));
        assert!(message.summary.contains("0x1234"));
    }

    #[test]
    fn decodes_gtc_from_audio() {
        let cw = encode_fields(&[
            (1, 1, 1),
            (2, 8, 5),
            (9, 21, 8191),
            (22, 22, 0),
            (24, 33, 12),
            (34, 46, 8101),
            (47, 48, 1),
        ]);
        // Preamble (0xAAAA) + CCSC sync marker + the traffic codeword.
        let mut bits1: Vec<bool> = (0..16).map(|i| i % 2 == 0).collect();
        bits1.extend((0..16).rev().map(|i| (SYNC_CCSC >> i) & 1 != 0));
        bits1.extend((0..64).rev().map(|i| (cw >> i) & 1 != 0));
        let audio = modulate(&bits1, 48_000.0);
        let messages = decode_mpt1327(&audio, 48_000.0);
        assert!(
            messages
                .iter()
                .any(|m| m.kind == "GTC" && m.channel == Some(12)),
            "{messages:?}"
        );
    }
    #[test]
    fn decodes_inverted_discriminator_polarity() {
        let cw = encode_fields(&[
            (1, 1, 1),
            (2, 8, 5),
            (9, 21, 8191),
            (22, 22, 0),
            (24, 33, 12),
            (34, 46, 8101),
            (47, 48, 1),
        ]);
        let mut bits: Vec<bool> = (0..16).map(|i| i % 2 == 0).collect();
        bits.extend((0..16).rev().map(|i| (SYNC_CCSC >> i) & 1 != 0));
        bits.extend((0..64).rev().map(|i| (cw >> i) & 1 != 0));
        let audio: Vec<f32> = modulate(&bits, 48_000.0)
            .into_iter()
            .map(|s| -s)
            .collect();
        let messages = decode_mpt1327(&audio, 48_000.0);
        assert!(
            messages
                .iter()
                .any(|m| m.kind == "GTC" && m.channel == Some(12)),
            "{messages:?}"
        );
    }

}
