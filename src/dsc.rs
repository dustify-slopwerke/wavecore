//! VHF DSC (Digital Selective Calling) decoder for channel 70 audio.
//!
//! DSC is 1200 baud FSK (mark = 1300 Hz for binary 1, space = 2100 Hz for
//! binary 0) with 10-bit symbols: seven information bits sent least
//! significant first and three parity bits sent most significant first,
//! where the parity field is the three-bit count of zeroes in the seven
//! information bits.  A transmission opens with an alternating dot pattern
//! and a 16-symbol phasing block (DX symbol 125 interleaved with RX symbols
//! 111..104), followed by DX/RX interleaved message symbols where each RX
//! slot repeats a DX symbol five positions earlier.  This decoder slices
//! discriminator audio over phase and baud-scale hypotheses, validates the
//! parity code, finds the phasing block, de-interleaves the DX symbols and
//! parses the common header, distress/all-ships/individual/group/area
//! layouts, ECC and EOS.

pub const BAUD: f64 = 1200.0;
pub const MARK_HZ: f64 = 1300.0;
pub const SPACE_HZ: f64 = 2100.0;
pub const BITS_PER_SYMBOL: usize = 10;
pub const SYMBOL_PREAMBLE: u8 = 125;
pub const SYMBOL_EOS: u8 = 127;
pub const SYMBOL_RQ: u8 = 117;
pub const SYMBOL_BQ: u8 = 122;

#[derive(Clone, Debug, PartialEq)]
pub struct DscMessage {
    pub time_s: f64,
    pub format_code: u8,
    pub format: String,
    pub address: String,
    pub self_id: String,
    pub category: Option<String>,
    pub tc1: Option<String>,
    pub tc2: Option<String>,
    pub distress_mmsi: Option<String>,
    pub distress_nature: Option<String>,
    pub position: Option<(f64, f64)>,
    pub time_utc: Option<String>,
    pub frequency: Option<String>,
    pub eos_marker: String,
    pub ecc_valid: bool,
    pub confidence: f32,
    pub summary: String,
    pub fields: Vec<(String, String)>,
    /// The de-interleaved DX information symbols (digits/control codes).
    pub info: Vec<u8>,
}

fn format_name(code: u8) -> &'static str {
    match code {
        102 => "Geographic area call",
        112 => "Distress alert",
        114 => "Group call",
        116 => "All ships call",
        120 => "Individual call",
        123 => "Individual call (automatic)",
        _ => "Unknown format",
    }
}

fn category_name(code: u8) -> &'static str {
    match code {
        100 => "Routine",
        108 => "Safety",
        110 => "Urgency",
        112 => "Distress",
        _ => "Unknown",
    }
}

fn nature_name(code: u8) -> &'static str {
    match code {
        100 => "Fire/Explosion",
        101 => "Flooding",
        102 => "Collision",
        103 => "Grounding",
        104 => "Listing/Danger of capsizing",
        105 => "Sinking",
        106 => "Disabled and adrift",
        107 => "Undesignated distress",
        108 => "Abandoning ship",
        109 => "Piracy/armed robbery attack",
        110 => "Man overboard",
        112 => "EPIRB emission",
        _ => "Unknown",
    }
}

fn tc1_name(code: u8) -> &'static str {
    match code {
        100 => "F3E/G3E All modes TP",
        101 => "F3E/G3E Duplex TP",
        103 => "Polling",
        104 => "Unable to comply",
        105 => "End of call",
        106 => "Data",
        109 => "J3E TP",
        110 => "Distress acknowledgement",
        112 => "Distress relay",
        113 => "F1B/J2B TTY-FEC",
        115 => "F1B/J2B TTY-ARQ",
        118 => "Test",
        121 => "Ship position/location update",
        126 => "No information",
        _ => "Unknown",
    }
}

fn tc2_name(code: u8) -> &'static str {
    match code {
        100 => "No reason given",
        101 => "Congestion at maritime switching centre",
        102 => "Busy",
        103 => "Queue indication",
        104 => "Station barred",
        105 => "No operator available",
        106 => "Operator temporarily unavailable",
        107 => "Equipment disabled",
        108 => "Unable to use proposed channel",
        109 => "Unable to use proposed mode",
        110 => "Ships and aircraft in distress",
        111 => "Medical transports",
        112 => "Pay-phone/public call office",
        113 => "Facsimile/data",
        126 => "No information",
        _ => "Unknown",
    }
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
impl std::ops::SubAssign for C64 {
    fn sub_assign(&mut self, o: Self) {
        self.re -= o.re;
        self.im -= o.im;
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
        let mut m_osc = C64::new(1.0, 0.0);
        let mut s_osc = C64::new(1.0, 0.0);
        let m_step = step(MARK_HZ);
        let s_step = step(SPACE_HZ);
        let mut acc_m = C64::default();
        let mut acc_s = C64::default();
        mark.push(acc_m);
        space.push(acc_s);
        let cmul = |a: C64, b: C64| C64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
        for (i, &x) in samples.iter().enumerate() {
            let x = x as f64;
            acc_m = acc_m + m_osc * x;
            acc_s = acc_s + s_osc * x;
            mark.push(acc_m);
            space.push(acc_s);
            m_osc = cmul(m_osc, m_step);
            s_osc = cmul(s_osc, s_step);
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

/// Decode one 10-bit DSC symbol from received bits (bit time order).
/// Returns the 7-bit symbol value when parity is valid.
pub fn decode_symbol(bits: &[bool; BITS_PER_SYMBOL]) -> Option<u8> {
    let mut value = 0u8;
    for (i, &bit) in bits.iter().take(7).enumerate() {
        if bit {
            value |= 1 << i;
        }
    }
    let zero_count = 7u8 - value.count_ones() as u8;
    let parity = ((bits[7] as u8) << 2) | ((bits[8] as u8) << 1) | bits[9] as u8;
    (parity == zero_count).then_some(value)
}

/// Encode a 7-bit symbol value into its 10-bit on-air pattern.
pub fn encode_symbol(value: u8) -> [bool; BITS_PER_SYMBOL] {
    let value = value & 0x7F;
    let mut out = [false; BITS_PER_SYMBOL];
    for i in 0..7 {
        out[i] = (value >> i) & 1 != 0;
    }
    let zero_count = 7u8 - value.count_ones() as u8;
    out[7] = zero_count & 4 != 0;
    out[8] = zero_count & 2 != 0;
    out[9] = zero_count & 1 != 0;
    out
}

/// Decode two-digit decimal symbols (each symbol 0..=99 is two digits).
fn digits(symbols: &[u8]) -> Option<String> {
    let mut out = String::with_capacity(symbols.len() * 2);
    for &symbol in symbols {
        if symbol > 99 {
            return None;
        }
        out.push_str(&format!("{symbol:02}"));
    }
    Some(out)
}

fn mmsi(symbols: &[u8]) -> Option<String> {
    // A 9-digit MMSI is transmitted as five digit pairs (10 digits) with a
    // leading zero filler; keep the trailing nine digits.
    let d = digits(symbols)?;
    if d.len() < 9 {
        None
    } else {
        Some(d[d.len() - 9..].to_owned())
    }
}

fn decode_position(symbols: &[u8]) -> Option<(f64, f64)> {
    let d = digits(symbols)?;
    if d.len() != 10 || d == "9999999999" {
        return None;
    }
    let quadrant: u32 = d[0..1].parse().ok()?;
    let lat_deg: u32 = d[1..3].parse().ok()?;
    let lat_min: u32 = d[3..5].parse().ok()?;
    let lon_deg: u32 = d[5..8].parse().ok()?;
    let lon_min: u32 = d[8..10].parse().ok()?;
    if quadrant > 3 || lat_deg > 90 || lat_min > 59 || lon_deg > 180 || lon_min > 59 {
        return None;
    }
    if (lat_deg == 90 && lat_min != 0) || (lon_deg == 180 && lon_min != 0) {
        return None;
    }
    let mut lat = lat_deg as f64 + lat_min as f64 / 60.0;
    let mut lon = lon_deg as f64 + lon_min as f64 / 60.0;
    if quadrant == 1 || quadrant == 3 {
        lon = -lon;
    }
    if quadrant == 2 || quadrant == 3 {
        lat = -lat;
    }
    Some((lat, lon))
}

fn decode_time(symbols: &[u8]) -> Option<String> {
    let d = digits(symbols)?;
    if d.len() != 4 || d == "8888" || d == "9999" {
        return None;
    }
    let hour: u32 = d[0..2].parse().ok()?;
    let minute: u32 = d[2..4].parse().ok()?;
    if hour > 23 || minute > 59 {
        return None;
    }
    Some(format!("{hour:02}:{minute:02} UTC"))
}

fn decode_frequency(symbols: &[u8]) -> Option<String> {
    let d = digits(symbols)?;
    if d.len() != 6 || d == "999999" {
        return None;
    }
    if let Some(ch) = d.strip_prefix("9000") {
        return Some(format!("VHF ch {ch} (simplex)"));
    }
    if let Some(ch) = d.strip_prefix("9100") {
        return Some(format!("VHF ch {ch} (duplex)"));
    }
    Some(format!("frequency code {d}"))
}

/// Parse a de-interleaved DSC message from its format code and DX symbols.
#[allow(unused_assignments)]
pub fn parse_message(format_code: u8, info: &[u8]) -> Option<DscMessage> {
    if !matches!(format_code, 102 | 112 | 114 | 116 | 120 | 123) || info.len() < 11 {
        return None;
    }
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut address = String::new();
    let mut self_id = String::new();
    let mut category = None;
    let mut tc1 = None;
    let mut tc2 = None;
    let mut distress_mmsi = None;
    let mut distress_nature = None;
    let mut position = None;
    let mut time_utc = None;
    let mut frequency = None;
    // The message ends with three EOS symbols (RQ/BQ/EOS).  If the ECC
    // symbol itself is one of those values there are four trailing EOS-like
    // symbols, so anchor on the last three rather than the first match.
    let is_eos = |s: u8| matches!(s, SYMBOL_RQ | SYMBOL_BQ | SYMBOL_EOS);
    let eos_idx = if info.len() >= 3 && info[info.len() - 3..].iter().all(|&s| is_eos(s)) {
        Some(info.len() - 3)
    } else {
        let eos_search_start = if format_code == 116 || format_code == 112 {
            7
        } else {
            11
        };
        info.iter()
            .enumerate()
            .skip(eos_search_start)
            .find(|(_, s)| is_eos(**s))
            .map(|(i, _)| i)
    };
    let eos_marker = match eos_idx.map(|i| info[i]) {
        Some(SYMBOL_RQ) => "RQ (acknowledgement requested)",
        Some(SYMBOL_BQ) => "BQ (acknowledgement)",
        Some(SYMBOL_EOS) => "EOS",
        _ => "none",
    };
    if eos_marker == "none" {
        return None;
    }
    let eos_at = eos_idx?;
    if eos_at < 2 {
        return None;
    }
    let ecc_received = info[eos_at - 1];
    let mut ecc_computed = format_code & 0x7F;
    for &symbol in &info[..eos_at - 1] {
        ecc_computed ^= symbol & 0x7F;
    }
    let ecc_valid = ecc_computed == (ecc_received & 0x7F);
    let body_end = eos_at - 1;

    match format_code {
        112 => {
            // Distress alert: self-ID, nature, position, time.
            self_id = mmsi(info.get(0..5)?)?;
            address = "ALL STATIONS".to_owned();
            if let Some(&nature) = info.get(5) {
                distress_nature = Some(format!("{nature} ({})", nature_name(nature)));
            }
            position = info.get(6..11).and_then(decode_position);
            time_utc = info.get(11..13).and_then(decode_time);
            // Format 112 carries no category symbol after the time field:
            // info[13] is the ECC character.
            tc1 = Some("Distress alert".to_owned());
        }
        116 => {
            // All ships: category, self-ID, TC1, optional distress payload.
            address = "ALL SHIPS".to_owned();
            if let Some(&cat) = info.first() {
                category = Some(format!("{cat} ({})", category_name(cat)));
            }
            self_id = mmsi(info.get(1..6)?)?;
            let tc = *info.get(6)?;
            tc1 = Some(format!("{tc} ({})", tc1_name(tc)));
            if tc == 110 || tc == 112 {
                distress_mmsi = info.get(7..12).and_then(mmsi);
                if let Some(&nature) = info.get(12) {
                    distress_nature = Some(format!("{nature} ({})", nature_name(nature)));
                }
                position = info.get(13..18).and_then(decode_position);
                time_utc = info.get(18..20).and_then(decode_time);
            } else {
                if let Some(&code) = info.get(7) {
                    tc2 = Some(format!("{code} ({})", tc2_name(code)));
                }
                frequency = info.get(8..11).and_then(decode_frequency);
            }
        }
        _ => {
            address = mmsi(info.get(0..5)?)?;
            if let Some(&cat) = info.get(5) {
                category = Some(format!("{cat} ({})", category_name(cat)));
            }
            self_id = mmsi(info.get(6..11)?)?;
            let tc = *info.get(11)?;
            tc1 = Some(format!("{tc} ({})", tc1_name(tc)));
            if format_code == 120 && body_end >= 17 && tc == 112 {
                distress_mmsi = info.get(12..17).and_then(mmsi);
                if let Some(&nature) = info.get(17) {
                    distress_nature = Some(format!("{nature} ({})", nature_name(nature)));
                }
                position = info.get(18..23).and_then(decode_position);
                time_utc = info.get(23..25).and_then(decode_time);
                frequency = info.get(25..28).and_then(decode_frequency);
            } else {
                if let Some(&code) = info.get(12) {
                    tc2 = Some(format!("{code} ({})", tc2_name(code)));
                }
                frequency = info.get(13..16).and_then(decode_frequency);
            }
        }
    }

    fields.push((
        "Format".to_owned(),
        format!("{format_code} ({})", format_name(format_code)),
    ));
    fields.push(("Address".to_owned(), address.clone()));
    fields.push(("Calling station".to_owned(), self_id.clone()));
    if let Some(category) = &category {
        fields.push(("Category".to_owned(), category.clone()));
    }
    if let Some(tc1) = &tc1 {
        fields.push(("Telecommand 1".to_owned(), tc1.clone()));
    }
    if let Some(tc2) = &tc2 {
        fields.push(("Telecommand 2".to_owned(), tc2.clone()));
    }
    if let Some(dm) = &distress_mmsi {
        fields.push(("Distress MMSI".to_owned(), dm.clone()));
    }
    if let Some(nature) = &distress_nature {
        fields.push(("Nature of distress".to_owned(), nature.clone()));
    }
    if let Some((lat, lon)) = position {
        fields.push(("Position".to_owned(), format!("{lat:.4}, {lon:.4}")));
    }
    if let Some(time) = &time_utc {
        fields.push(("Time".to_owned(), time.clone()));
    }
    if let Some(freq) = &frequency {
        fields.push(("Working channel".to_owned(), freq.clone()));
    }
    fields.push((
        "ECC".to_owned(),
        if ecc_valid {
            "valid".to_owned()
        } else {
            "invalid".to_owned()
        },
    ));
    fields.push(("End of sequence".to_owned(), eos_marker.to_owned()));

    let mut summary_parts = vec![format_name(format_code).to_owned()];
    if format_code == 112 {
        if let Some(nature) = &distress_nature {
            summary_parts.push(nature.clone());
        }
        if !self_id.is_empty() {
            summary_parts.push(self_id.clone());
        }
    } else {
        if format_code != 116 {
            summary_parts.push(address.clone());
        }
        if let Some(cat) = &category {
            summary_parts.push(cat.clone());
        }
        if let Some(dm) = &distress_mmsi {
            summary_parts.push(format!("distress {dm}"));
        }
        if let Some(freq) = &frequency {
            summary_parts.push(freq.clone());
        }
    }
    if let Some((lat, lon)) = position {
        summary_parts.push(format!("{lat:.3},{lon:.3}"));
    }
    let summary = summary_parts.join(" · ");

    Some(DscMessage {
        time_s: 0.0,
        format_code,
        format: format_name(format_code).to_owned(),
        address,
        self_id,
        category,
        tc1,
        tc2,
        distress_mmsi,
        distress_nature,
        position,
        time_utc,
        frequency,
        eos_marker: eos_marker.to_owned(),
        ecc_valid,
        confidence: 1.0,
        summary,
        fields,
        info: info.to_vec(),
    })
}

fn expected_phasing(position: usize, format_code: u8) -> Option<u8> {
    const RX: [u8; 8] = [111, 110, 109, 108, 107, 106, 105, 104];
    match position {
        0 | 2 | 4 | 6 | 8 | 10 => Some(SYMBOL_PREAMBLE),
        12 | 14 => Some(format_code),
        1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 => Some(RX[position / 2]),
        _ => None,
    }
}

fn parse_symbol_stream(
    symbols: &[Option<u8>],
    valid_count: usize,
    total_symbols: usize,
    bit_offset: usize,
    sps: f64,
    sample_rate: f64,
) -> Vec<DscMessage> {
    let confidence = if total_symbols > 0 {
        valid_count as f32 / total_symbols as f32
    } else {
        0.0
    };
    let mut messages = Vec::new();
    let mut start = 0usize;
    while start + 16 < symbols.len() {
        // Locate a phasing block: six interleaved 125/RX pairs, then two
        // matching format symbols at DX positions 12 and 14.
        let Some(fmt_a) = symbols[start + 12] else {
            start += 1;
            continue;
        };
        let Some(fmt_b) = symbols[start + 14] else {
            start += 1;
            continue;
        };
        if fmt_a != fmt_b || !matches!(fmt_a, 102 | 112 | 114 | 116 | 120 | 123) {
            start += 1;
            continue;
        }
        let mut matches = 0usize;
        for pos in 0..16 {
            if pos == 12 || pos == 14 {
                continue;
            }
            if symbols[start + pos] == expected_phasing(pos, fmt_a) {
                matches += 1;
            }
        }
        if matches < 11 {
            start += 1;
            continue;
        }
        // DX symbols begin at on-air symbol 16 and repeat every second
        // symbol; the odd slots after that are RX echoes five positions back.
        let mut info: Vec<u8> = Vec::new();
        let mut k = 0usize;
        let mut end_pos = start;
        loop {
            let dx_index = start + 16 + 2 * k;
            if dx_index >= symbols.len() {
                break;
            }
            end_pos = dx_index + 1;
            let dx = symbols[dx_index];
            let rx = symbols.get(dx_index + 5).copied().flatten();
            let Some(symbol) = dx.or(rx) else { break };
            info.push(symbol);
            let is_eos = |s: u8| matches!(s, SYMBOL_RQ | SYMBOL_BQ | SYMBOL_EOS);
            if is_eos(symbol) {
                // Keep reading through the repeated EOS symbols, then stop.
                let trailing = info.iter().rev().take_while(|&&s| is_eos(s)).count();
                if trailing >= 4 {
                    // ECC symbol happened to look like an EOS marker; the last
                    // three symbols are the real end-of-sequence run.
                    break;
                }
                if trailing == 3 {
                    // If the next DX symbol is also EOS-like, this run of
                    // three began at the ECC; read the fourth and then stop.
                    let next_index = dx_index + 2;
                    let next = symbols
                        .get(next_index)
                        .copied()
                        .flatten()
                        .or_else(|| symbols.get(next_index + 5).copied().flatten());
                    if !next.is_some_and(is_eos) {
                        break;
                    }
                }
            }
            k += 1;
            if k > 200 {
                break;
            }
        }
        let Some(mut message) = parse_message(fmt_a, &info) else {
            start += 1;
            continue;
        };
        if !message.ecc_valid {
            // The ECC covers every message symbol.  A mismatch means at least
            // one symbol was corrupted, so the decoded fields cannot be trusted;
            // drop it and resume after the transmission.
            start = end_pos.max(start + 1);
            continue;
        }
        message.confidence = confidence;
        message.time_s = ((start * BITS_PER_SYMBOL) as f64 * sps / sample_rate)
            + (bit_offset as f64 * sps / sample_rate);
        messages.push(message);
        // Resume after the symbol just consumed so a following
        // transmission (whose preamble may start immediately after the
        // echo slot) is still found.
        start = end_pos.max(start + 1);
    }
    messages
}

/// Decode DSC messages from a window of discriminator audio (1200 baud VHF).
pub fn decode_dsc(samples: &[f32], sample_rate: f64) -> Vec<DscMessage> {
    if samples.is_empty() || sample_rate <= BAUD * 4.0 {
        return Vec::new();
    }
    let prefix = PrefixDft::build(samples, sample_rate);
    let mut out: Vec<DscMessage> = Vec::new();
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
            // Slice bits.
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
            if bits.len() < BITS_PER_SYMBOL * 20 {
                continue;
            }
            for polarity in [false, true] {
                let bits: Vec<bool> = if polarity {
                    bits.iter().map(|b| !b).collect()
                } else {
                    bits.clone()
                };
                for offset in 0..BITS_PER_SYMBOL {
                    let mut symbols: Vec<Option<u8>> = Vec::new();
                    let mut valid_count = 0usize;
                    let mut i = offset;
                    while i + BITS_PER_SYMBOL <= bits.len() {
                        let chunk: [bool; BITS_PER_SYMBOL] = std::array::from_fn(|j| bits[i + j]);
                        let symbol = decode_symbol(&chunk);
                        if symbol.is_some() {
                            valid_count += 1;
                        }
                        symbols.push(symbol);
                        i += BITS_PER_SYMBOL;
                    }
                    let total = symbols.len();
                    if total < 20 || valid_count * 100 < total * 30 {
                        continue;
                    }
                    let messages =
                        parse_symbol_stream(&symbols, valid_count, total, offset, sps, sample_rate);
                    for message in messages {
                        if let Some(old) = out.iter_mut().find(|existing| {
                            existing.format_code == message.format_code
                                && existing.address == message.address
                                && existing.self_id == message.self_id
                                && existing.category == message.category
                                && existing.tc1 == message.tc1
                                && existing.tc2 == message.tc2
                                && existing.distress_mmsi == message.distress_mmsi
                                && existing.distress_nature == message.distress_nature
                                && existing.position == message.position
                                && existing.time_utc == message.time_utc
                                && existing.frequency == message.frequency
                                && existing.eos_marker == message.eos_marker
                                && existing.ecc_valid == message.ecc_valid
                                && (existing.time_s - message.time_s).abs() < 2.0
                        }) {
                            if (message.ecc_valid && !old.ecc_valid)
                                || (message.ecc_valid == old.ecc_valid
                                    && message.confidence > old.confidence)
                            {
                                *old = message;
                            }
                        } else {
                            out.push(message);
                        }
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_digits(text: &str) -> Vec<u8> {
        assert!(text.len() % 2 == 0);
        text.as_bytes()
            .chunks(2)
            .map(|pair| {
                let tens = (pair[0] - b'0') as u8;
                let ones = (pair[1] - b'0') as u8;
                tens * 10 + ones
            })
            .collect()
    }

    fn encode_mmsi(text: &str) -> Vec<u8> {
        // Leading zero filler + 9 digits encode into five two-digit symbols.
        let padded = format!("0{text:0>9}");
        encode_digits(&padded[..10])
    }

    /// Build the on-air symbol sequence (phasing + interleaved info with RX
    /// echoes and three EOS markers) for a test message.
    fn build_symbols(format_code: u8, info: &[u8]) -> Vec<u8> {
        let mut on_air = Vec::new();
        // 16-symbol phasing block, DX/RX interleaved.
        let dx: [u8; 8] = [
            SYMBOL_PREAMBLE,
            SYMBOL_PREAMBLE,
            SYMBOL_PREAMBLE,
            SYMBOL_PREAMBLE,
            SYMBOL_PREAMBLE,
            SYMBOL_PREAMBLE,
            format_code,
            format_code,
        ];
        const RX: [u8; 8] = [111, 110, 109, 108, 107, 106, 105, 104];
        for i in 0..8 {
            on_air.push(dx[i]);
            on_air.push(RX[i]);
        }
        // Full info stream: message symbols, ECC, three EOS markers.
        let mut info_full = info.to_vec();
        let mut ecc = format_code & 0x7F;
        for &s in info {
            ecc ^= s & 0x7F;
        }
        info_full.push(ecc);
        info_full.extend_from_slice(&[SYMBOL_RQ, SYMBOL_RQ, SYMBOL_RQ]);
        // Message symbols start at on-air position 16: DX info[k] at
        // position 16+2k, RX echo at 17+2k repeating the DX symbol five
        // positions earlier (positions 12 and 14 are the phasing format
        // symbols, so the first two RX echoes after phasing are format_code).
        for k in 0..info_full.len() {
            on_air.push(info_full[k]);
            let echo = if k >= 2 {
                info_full[k - 2]
            } else {
                format_code
            };
            on_air.push(echo);
        }
        on_air
    }

    fn modulate_symbols(symbols: &[u8], sample_rate: f64) -> Vec<f32> {
        let mut bits: Vec<bool> = Vec::new();
        // Dot pattern (alternating bits) for bit synchronisation.
        for i in 0..120 {
            bits.push(i % 2 == 0);
        }
        for &symbol in symbols {
            bits.extend_from_slice(&encode_symbol(symbol));
        }
        let sps = sample_rate / BAUD;
        let total = ((bits.len() as f64) * sps).ceil() as usize + (sample_rate * 0.1) as usize;
        let mut out = Vec::with_capacity(total);
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.05) as usize));
        let mut phase = 0.0f64;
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
        out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.1) as usize));
        out
    }

    #[test]
    fn symbol_parity_roundtrip() {
        for value in 0..128u8 {
            let bits = encode_symbol(value);
            assert_eq!(decode_symbol(&bits), Some(value));
        }
    }

    #[test]
    fn decodes_individual_call() {
        let mut info = Vec::new();
        info.extend(encode_mmsi("002320000")); // called coast station
        info.push(100); // routine
        info.extend(encode_mmsi("002320001")); // calling station
        info.push(118); // test
        info.push(126); // no information
        info.extend(encode_digits("900025")); // VHF simplex ch 25
        let symbols = build_symbols(120, &info);
        let audio = modulate_symbols(&symbols, 48_000.0);
        let messages = decode_dsc(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert_eq!(message.format_code, 120);
        assert_eq!(message.address, "002320000");
        assert_eq!(message.self_id, "002320001");
        assert!(
            message
                .category
                .as_deref()
                .unwrap_or("")
                .contains("Routine")
        );
        assert!(message.tc1.as_deref().unwrap_or("").contains("Test"));
        assert!(
            message
                .tc2
                .as_deref()
                .unwrap_or("")
                .contains("No information")
        );
        assert_eq!(message.frequency.as_deref(), Some("VHF ch 25 (simplex)"));
        assert!(message.ecc_valid);
        assert!(message.eos_marker.contains("RQ"));
        assert!(
            message.summary.contains("Individual call"),
            "{}",
            message.summary
        );
    }

    #[test]
    fn decodes_multiple_messages_in_one_window() {
        let mut first = Vec::new();
        first.extend(encode_mmsi("002320000"));
        first.push(100);
        first.extend(encode_mmsi("002320001"));
        first.push(118);
        first.push(126);
        first.extend(encode_digits("900025"));

        let mut second = Vec::new();
        second.extend(encode_mmsi("123456789"));
        second.push(100);
        second.extend(encode_digits("0523000125"));
        second.extend(encode_digits("1430"));

        let mut audio = modulate_symbols(&build_symbols(120, &first), 48_000.0);
        audio.extend(modulate_symbols(&build_symbols(112, &second), 48_000.0));
        let messages = decode_dsc(&audio, 48_000.0);
        assert_eq!(messages.len(), 2, "{messages:?}");
        assert!(
            messages.iter().any(|m| m.format_code == 120
                && m.address == "002320000"
                && m.self_id == "002320001")
        );
        assert!(messages.iter().any(|m| m.format_code == 112
            && m.self_id == "123456789"
            && m.time_utc.as_deref() == Some("14:30 UTC")));
        assert!(messages[0].time_s < messages[1].time_s, "{messages:?}");
    }

    #[test]
    fn decodes_distress_alert() {
        let mut info = Vec::new();
        info.extend(encode_mmsi("123456789")); // distressed vessel
        info.push(100); // fire/explosion
        // Position: quadrant 0 (NE), 52 30 N, 001 25 E -> "0523000125"
        info.extend(encode_digits("0523000125"));
        info.extend(encode_digits("1430")); // 14:30 UTC
        let symbols = build_symbols(112, &info);
        let audio = modulate_symbols(&symbols, 48_000.0);
        let messages = decode_dsc(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert_eq!(message.format_code, 112);
        assert_eq!(message.address, "ALL STATIONS");
        assert_eq!(message.self_id, "123456789");
        assert!(
            message
                .distress_nature
                .as_deref()
                .unwrap_or("")
                .contains("Fire")
        );
        let (lat, lon) = message.position.expect("position");
        assert!((lat - 52.5).abs() < 1e-3, "lat {lat}");
        assert!((lon - 1.4167).abs() < 1e-3, "lon {lon}");
        assert_eq!(message.time_utc.as_deref(), Some("14:30 UTC"));
        assert!(message.ecc_valid);
        assert!(
            message.category.is_none(),
            "unexpected category {:?}",
            message.category
        );
    }

    #[test]
    fn ecc_matching_eos_marker_still_decodes() {
        let mut info = Vec::new();
        info.extend(encode_mmsi("002320000"));
        info.push(100); // routine
        info.extend(encode_mmsi("002320001"));
        info.push(118); // test
        info.push(126); // no information
        info.extend(encode_digits("900025")); // VHF simplex ch 25
        // Vary the channel digits until the ECC equals RQ (117), which looks
        // like an end-of-sequence marker.
        let mut tweaked = info;
        let mut found = false;
        for cand in 0..100u8 {
            tweaked[15] = cand;
            let mut ecc = 120u8 & 0x7F;
            for &s in &tweaked {
                ecc ^= s & 0x7F;
            }
            if ecc == SYMBOL_RQ {
                found = true;
                break;
            }
        }
        assert!(found, "could not construct ECC=RQ payload");
        let symbols = build_symbols(120, &tweaked);
        let audio = modulate_symbols(&symbols, 48_000.0);
        let messages = decode_dsc(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert!(message.ecc_valid, "{message:?}");
        assert_eq!(message.address, "002320000");
        assert_eq!(message.self_id, "002320001");
        assert!(message.frequency.is_some());
        assert!(
            message.summary.contains("Individual call"),
            "{}",
            message.summary
        );
    }

    fn corrupt_ecc_on_air(mut symbols: Vec<u8>, info_len: usize) -> Vec<u8> {
        // info_full starts at on-air symbol 16 and is DX/RX interleaved;
        // the ECC occupies DX index info_len and its echo follows 5 slots later.
        let ecc_dx = 16 + 2 * info_len;
        let bad = if symbols[ecc_dx] == 5 { 6 } else { 5 };
        symbols[ecc_dx] = bad;
        if ecc_dx + 5 < symbols.len() {
            symbols[ecc_dx + 5] = bad;
        }
        symbols
    }

    fn individual_call_info() -> Vec<u8> {
        let mut info = Vec::new();
        info.extend(encode_mmsi("002320000"));
        info.push(100);
        info.extend(encode_mmsi("002320001"));
        info.push(118);
        info.push(126);
        info.extend(encode_digits("900025"));
        info
    }

    #[test]
    fn invalid_ecc_is_flagged_by_parser_and_rejected_by_stream_decoder() {
        let info = individual_call_info();
        let mut raw = info.clone();
        let mut ecc = 120u8 & 0x7F;
        for &s in &info {
            ecc ^= s & 0x7F;
        }
        raw.push(ecc ^ 1);
        raw.extend_from_slice(&[SYMBOL_RQ, SYMBOL_RQ, SYMBOL_RQ]);
        let message = parse_message(120, &raw).expect("parser exposes ECC status");
        assert!(!message.ecc_valid);
        assert!(
            message
                .fields
                .iter()
                .any(|(name, value)| name == "ECC" && value == "invalid"),
            "{:?}",
            message.fields
        );

        let symbols = corrupt_ecc_on_air(build_symbols(120, &info), info.len());
        let audio = modulate_symbols(&symbols, 48_000.0);
        let messages = decode_dsc(&audio, 48_000.0);
        assert!(messages.is_empty(), "{messages:?}");
    }

    #[test]
    fn invalid_ecc_copy_does_not_mask_or_dedupe_valid_message() {
        let info = individual_call_info();
        let bad_symbols = corrupt_ecc_on_air(build_symbols(120, &info), info.len());
        let good_symbols = build_symbols(120, &info);
        let mut audio = modulate_symbols(&bad_symbols, 48_000.0);
        audio.extend(modulate_symbols(&good_symbols, 48_000.0));
        let messages = decode_dsc(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert!(messages[0].ecc_valid);
        assert_eq!(messages[0].address, "002320000");
        assert_eq!(messages[0].self_id, "002320001");
    }

    #[test]
    fn mmsi_keeps_trailing_nine_and_position_limits() {
        // Leading-zero padded 10-digit field for MMSI 366123456.
        let symbols = encode_digits("0366123456");
        assert_eq!(mmsi(&symbols).as_deref(), Some("366123456"));
        // 90 deg 30 min / 180 deg 30 min are not valid coordinates.
        assert!(decode_position(&encode_digits("0903018030")).is_none());
        // Exact limits with zero minutes are valid.
        assert!(decode_position(&encode_digits("0900001800")).is_some());
    }
}
