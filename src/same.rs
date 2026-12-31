//! NOAA Weather Radio / Emergency Alert System SAME decoder.
//!
//! SAME is an isochronous 520 5/6 bit/s AFSK signal: mark is 2083⅓ Hz
//! (binary 1) and space is 1562.5 Hz (binary 0), with an LSB-first 8-bit
//! character stream and no start/stop framing.  A header or end-of-message
//! burst begins with 16 copies of `0xAB` so the receiver can find bit and byte
//! timing, and the header then reads
//! `ZCZC-ORG-EEE-PSSCCC+TTTT-JJJHHMM-LLLLLLLL-`.  Every burst is sent three
//! times with blank audio between; this decoder reports each decoded burst
//! (including all three repeats when they fall in one window, while collapsing
//! timing hypotheses of the same burst) and leaves triplicate validation and
//! cross-window repeat suppression to the caller.

pub const MARK_HZ: f64 = 2083.333_333;
pub const SPACE_HZ: f64 = 1562.5;
pub const BAUD: f64 = 520.833_333;
/// Length of the `0xAB` preamble in bytes.
pub const PREAMBLE_BYTES: usize = 16;

/// One decoded SAME burst (a header or an end-of-message).
#[derive(Clone, Debug, PartialEq)]
pub struct SameMessage {
    /// Seconds from the start of the supplied audio to the burst start.
    pub time_s: f64,
    /// The decoded printable text, e.g. `ZCZC-WXR-TOR-...-` or `NNNN`.
    pub text: String,
    /// True for a `ZCZC` header, false for the `NNNN` end-of-message.
    pub header: bool,
    /// Originator code (`WXR`, `PEP`, `CIV`, `EAS`, ...).
    pub org: Option<String>,
    /// Event code (`TOR`, `SVR`, `RWT`, ...).
    pub event: Option<String>,
    /// Location codes (`PSSCCC`) following the event code.
    pub locations: Vec<String>,
    /// Purge time `hhmm` from the header.
    pub purge: Option<String>,
    /// Issue time `JJJHHMM` (UTC day-of-year and time).
    pub issue: Option<String>,
    /// Eight-character station identifier.
    pub callsign: Option<String>,
}

impl SameMessage {
    /// Human-readable one-line summary for a feed row.
    pub fn summary(&self) -> String {
        if !self.header {
            return "End of message (NNNN)".to_owned();
        }
        let mut parts = Vec::new();
        if let Some(org) = &self.org {
            parts.push(org.clone());
        }
        if let Some(event) = &self.event {
            parts.push(event.clone());
        }
        if !self.locations.is_empty() {
            parts.push(self.locations.join(" "));
        }
        if let Some(callsign) = &self.callsign {
            parts.push(callsign.clone());
        }
        if parts.is_empty() {
            self.text.clone()
        } else {
            parts.join(" · ")
        }
    }
}

/// Parse a decoded SAME burst text into its header fields.
pub fn parse_header(text: &str) -> SameMessage {
    let trimmed = text.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    let mut message = SameMessage {
        time_s: 0.0,
        text: trimmed.to_owned(),
        header: trimmed.starts_with("ZCZC"),
        org: None,
        event: None,
        locations: Vec::new(),
        purge: None,
        issue: None,
        callsign: None,
    };
    if !message.header {
        return message;
    }
    // ZCZC-ORG-EEE-PSSCCC[-PSSCCC...]-...-PSSCCC+TTTT-JJJHHMM-LLLLLLLL-
    // Drop the leading "ZCZC" and any trailing dash, then split on dashes.
    let body = trimmed.strip_prefix("ZCZC").unwrap_or(trimmed);
    let body = body.trim_start_matches('-');
    let fields: Vec<&str> = body
        .split('-')
        .map(str::trim)
        .filter(|field| !field.is_empty())
        .collect();
    if fields.len() >= 2 {
        message.org = Some(fields[0].to_owned());
        message.event = Some(fields[1].to_owned());
    }
    // Fields from index 2 onward run through the location block (whose last
    // entry carries "+TTTT"), then issue time, then callsign.
    let mut index = 2;
    while index < fields.len() {
        let field = fields[index];
        if let Some((location, purge)) = field.split_once('+') {
            if !location.is_empty() {
                message.locations.push(location.to_owned());
            }
            message.purge = Some(purge.to_owned());
            index += 1;
            break;
        }
        message.locations.push(field.to_owned());
        index += 1;
    }
    if let Some(issue) = fields.get(index) {
        // The issue field is exactly JJJHHMM (seven digits); anything else is
        // treated as the callsign when the issue field was absent.
        if issue.len() == 7 && issue.bytes().all(|b| b.is_ascii_digit()) {
            message.issue = Some((*issue).to_owned());
            index += 1;
        }
    }
    if let Some(callsign) = fields.get(index) {
        message.callsign = Some((*callsign).to_owned());
    }
    message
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
    fn from_polar(mag: f64, angle: f64) -> Self {
        Self {
            re: mag * angle.cos(),
            im: mag * angle.sin(),
        }
    }
    fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    fn norm(self) -> f64 {
        self.norm_sqr().sqrt()
    }
}

impl std::ops::Add for C64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}
impl std::ops::AddAssign for C64 {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}
impl std::ops::Sub for C64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}
impl std::ops::Mul for C64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}
impl std::ops::Mul<f64> for C64 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}
impl std::ops::Div<f64> for C64 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}
impl std::ops::MulAssign for C64 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl std::ops::DivAssign<f64> for C64 {
    fn div_assign(&mut self, rhs: f64) {
        *self = *self / rhs;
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
        let mut mark_state = C64::new(1.0, 0.0);
        let mut space_state = C64::new(1.0, 0.0);
        let mark_step = C64::from_polar(1.0, -2.0 * std::f64::consts::PI * MARK_HZ / sample_rate);
        let space_step = C64::from_polar(1.0, -2.0 * std::f64::consts::PI * SPACE_HZ / sample_rate);
        let mut acc_m = C64::new(0.0, 0.0);
        let mut acc_s = C64::new(0.0, 0.0);
        mark.push(acc_m);
        space.push(acc_s);
        for (i, &x) in samples.iter().enumerate() {
            let x = x as f64;
            acc_m += mark_state * x;
            acc_s += space_state * x;
            mark.push(acc_m);
            space.push(acc_s);
            mark_state *= mark_step;
            space_state *= space_step;
            if i % 4096 == 4095 {
                let norm = mark_state.norm();
                if norm > 1e-12 {
                    mark_state /= norm;
                }
                let norm = space_state.norm();
                if norm > 1e-12 {
                    space_state /= norm;
                }
            }
        }
        Self { mark, space }
    }

    /// Tone powers in `[start, end)` (sample indices, clamped).
    fn powers(&self, start: f64, end: f64) -> (f64, f64) {
        let n = self.mark.len().saturating_sub(1);
        let a = (start.round() as i64).clamp(0, n as i64) as usize;
        let b = (end.round() as i64).clamp(0, n as i64) as usize;
        if b <= a {
            return (0.0, 0.0);
        }
        let m = self.mark[b] - self.mark[a];
        let s = self.space[b] - self.space[a];
        (m.norm_sqr(), s.norm_sqr())
    }
}

/// Soft bit values sampled at symbol centres for one timing phase and
/// baud-rate scale (the receiver's sample clock may be slightly off).
fn slice_bits(prefix: &PrefixDft, sample_rate: f64, phase: f64, baud_scale: f64) -> Vec<bool> {
    let sps = sample_rate / (BAUD * baud_scale);
    let window = sps * 0.8;
    let max_center = (prefix.mark.len() - 1) as f64;
    let mut bits = Vec::new();
    let mut k = 0usize;
    loop {
        let center = (k as f64 + 0.5 + phase) * sps;
        if center - window / 2.0 < 0.0 || center + window / 2.0 > max_center {
            break;
        }
        let (mark, space) = prefix.powers(center - window / 2.0, center + window / 2.0);
        bits.push(mark > space);
        k += 1;
    }
    bits
}

/// Decode SAME headers/EOMs from one polarity of a sliced bit stream.
fn decode_same_bits(
    bits: &[bool],
    phase: f64,
    sps: f64,
    sample_rate: f64,
    out: &mut Vec<SameMessage>,
) {
    if bits.len() < PREAMBLE_BYTES * 8 {
        return;
    }
    for offset in 0..8 {
        let mut bytes: Vec<(usize, u8)> = Vec::new();
        let mut i = offset;
        while i + 8 <= bits.len() {
            let mut byte = 0u8;
            for (bit_index, &bit) in bits[i..i + 8].iter().enumerate() {
                if bit {
                    byte |= 1 << bit_index;
                }
            }
            bytes.push((i, byte));
            i += 8;
        }
        // Find a run of at least three preamble bytes and decode the
        // printable text immediately after it.
        let mut index = 0usize;
        while index + 3 < bytes.len() {
            let mut run = 0usize;
            while index + run < bytes.len() && bytes[index + run].1 == 0xAB {
                run += 1;
            }
            if run >= 3 {
                let start = index + run;
                let mut text = String::new();
                let mut j = start;
                // SAME allows up to 31 PSSCCC location codes; cap at
                // the protocol maximum header length (268 chars).
                while j < bytes.len() && text.len() < 268 {
                    let byte = bytes[j].1;
                    if (0x20..=0x7E).contains(&byte) {
                        text.push(byte as char);
                    } else {
                        break;
                    }
                    j += 1;
                }
                let text = text.trim_end().to_owned();
                let header_ok = text.starts_with("ZCZC")
                    && text.ends_with('-')
                    && text.matches('-').count() >= 5;
                let eom_ok = text == "NNNN";
                if header_ok || eom_ok {
                    let mut message = parse_header(&text);
                    message.time_s =
                        ((bytes[index].0 as f64 + 0.5 + phase) * sps) / sample_rate;
                    push_same_decoded(out, message);
                    // Keep scanning: a window can hold all three
                    // repeated transmissions of a burst.
                }
            }
            // Advance past the preamble run (or one byte).
            index += run.max(1);
        }
    }
}

/// Extract SAME bursts from a window of discriminator audio.
pub fn decode_same(samples: &[f32], sample_rate: f64) -> Vec<SameMessage> {
    if samples.is_empty() || !sample_rate.is_finite() || sample_rate <= BAUD * 4.0 {
        return Vec::new();
    }
    let prefix = PrefixDft::build(samples, sample_rate);
    let mut out: Vec<SameMessage> = Vec::new();
    // 8 timing phases place the sampling window at 1/8-bit steps across the
    // symbol; the preamble's alternating pattern tolerates the residual.  A
    // small bank of baud scales absorbs sample-clock offsets (each 0.1 % step
    // covers a long burst before the symbol grid slips a bit).
    const PHASES: usize = 8;
    const SCALES: [f64; 11] = [
        0.995, 0.996, 0.997, 0.998, 0.999, 1.0, 1.001, 1.002, 1.003, 1.004, 1.005,
    ];
    for &scale in &SCALES {
        let sps = sample_rate / (BAUD * scale);
        for phase_index in 0..PHASES {
            let phase = (phase_index as f64 + 0.5) / PHASES as f64 - 0.5;
            let bits = slice_bits(&prefix, sample_rate, phase, scale);
            decode_same_bits(&bits, phase, sps, sample_rate, &mut out);
            // Discriminator audio can be inverted (mark/space swapped); a
            // complemented bit stream decodes the same bursts.
            let inverted: Vec<bool> = bits.iter().map(|&bit| !bit).collect();
            decode_same_bits(&inverted, phase, sps, sample_rate, &mut out);
        }
    }
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

/// Timing and baud hypotheses for one burst also decode shorter preamble
/// suffixes starting up to 13 preamble bytes (~0.2 s) late, while the three
/// SAME transmissions are separated by at least a one second pause.
const SAME_BURST_WINDOW_S: f64 = 0.25;

/// Merge timing/baud hypotheses that decoded the same burst, keeping the
/// longest decode and earliest start estimate, while preserving distinct
/// repeated transmissions of the same text.
fn push_same_decoded(out: &mut Vec<SameMessage>, message: SameMessage) {
    let same_burst =
        |existing: &SameMessage| (existing.time_s - message.time_s).abs() <= SAME_BURST_WINDOW_S;
    if out
        .iter()
        .any(|existing| same_burst(existing) && existing.text.starts_with(message.text.as_str()))
    {
        // Existing copy of this burst is identical or longer; the new one is a
        // duplicate or truncated hypothesis decode.  For identical copies keep
        // the earliest burst start estimate.
        for existing in out
            .iter_mut()
            .filter(|existing| same_burst(existing) && existing.text == message.text)
        {
            if message.time_s < existing.time_s {
                existing.time_s = message.time_s;
            }
        }
        return;
    }
    out.retain(|existing| {
        !(same_burst(existing) && message.text.starts_with(existing.text.as_str()))
    });
    out.push(message);
}

/// Encode a SAME burst (preamble plus the ASCII text, LSB-first 8-bit
/// characters) as 520.83 baud FSK audio, for tests and loopback use.
pub fn encode_same(text: &str, sample_rate: f64, amplitude: f32) -> Vec<f32> {
    let mut bytes = vec![0xABu8; PREAMBLE_BYTES];
    bytes.extend_from_slice(text.as_bytes());
    let sps = sample_rate / BAUD;
    let total = ((bytes.len() * 8) as f64 * sps).ceil() as usize + (sample_rate * 0.15) as usize;
    let mut out = vec![0.0f32; (sample_rate * 0.05) as usize];
    let mut phase = 0.0f64;
    let total_bits = bytes.len() * 8;
    for n in 0..total {
        let bit_index = (n as f64 / sps).floor() as usize;
        if bit_index >= total_bits {
            break;
        }
        let byte = bytes[bit_index / 8];
        let bit = (byte >> (bit_index % 8)) & 1;
        let freq = if bit != 0 { MARK_HZ } else { SPACE_HZ };
        phase += 2.0 * std::f64::consts::PI * freq / sample_rate;
        if phase >= 2.0 * std::f64::consts::PI {
            phase -= 2.0 * std::f64::consts::PI;
        }
        out.push((phase.sin() * amplitude as f64) as f32);
    }
    out.extend(std::iter::repeat_n(0.0f32, (sample_rate * 0.15) as usize));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_finite_sample_rate() {
        assert!(decode_same(&[0.0f32; 64], f64::NAN).is_empty());
        assert!(decode_same(&[0.0f32; 64], f64::INFINITY).is_empty());
    }

    #[test]
    fn decodes_long_header_beyond_old_cutoff() {
        let locations: Vec<String> = (0..18).map(|i| format!("{:06}", 39170 + i)).collect();
        let text = format!(
            "ZCZC-WXR-TOR-{}+0030-3651800-KEAX/NWS-",
            locations.join("-")
        );
        assert!(text.len() > 150 && text.len() < 268);
        let audio = encode_same(&text, 8_000.0, 0.5);
        let messages = decode_same(&audio, 8_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].text, text);
        assert_eq!(messages[0].locations, locations);
    }

    #[test]
    fn longer_decode_survives_shorter_prefix_hypothesis() {
        let full = parse_header("ZCZC-WXR-TOR-039173+0030-3651800-KEAX/NWS-");
        let truncated = parse_header("ZCZC-WXR-TOR-039173+0030-3651800-");
        let mut out = Vec::new();
        push_same_decoded(&mut out, truncated.clone());
        push_same_decoded(&mut out, full.clone());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, full.text);
        // A later shorter prefix must not replace the longer copy.
        push_same_decoded(&mut out, truncated);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, full.text);
    }

    #[test]
    fn decodes_header_fields() {
        let text = "ZCZC-WXR-TOR-039173+0030-3651800-KEAX/NWS-";
        let audio = encode_same(text, 48_000.0, 0.5);
        let messages = decode_same(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert!(message.header);
        assert_eq!(message.text, text);
        assert_eq!(message.org.as_deref(), Some("WXR"));
        assert_eq!(message.event.as_deref(), Some("TOR"));
        assert_eq!(message.locations, ["039173"]);
        assert_eq!(message.purge.as_deref(), Some("0030"));
        assert_eq!(message.issue.as_deref(), Some("3651800"));
        assert_eq!(message.callsign.as_deref(), Some("KEAX/NWS"));
        assert!(message.summary().contains("TOR"));
    }

    #[test]
    fn decodes_eom_and_multiple_locations() {
        let audio = encode_same(
            "ZCZC-WXR-SVR-039173-039175-039177+0045-1001200-KEAX/NWS-",
            48_000.0,
            0.5,
        );
        let messages = decode_same(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].locations, ["039173", "039175", "039177"]);
        let eom = encode_same("NNNN", 48_000.0, 0.5);
        let messages = decode_same(&eom, 48_000.0);
        assert_eq!(messages.len(), 1);
        assert!(!messages[0].header);
        assert_eq!(messages[0].text, "NNNN");
    }

    fn triplicate_audio(text: &str, rate: f64) -> Vec<f32> {
        let burst = encode_same(text, rate, 0.5);
        let gap = vec![0.0f32; rate as usize];
        let mut audio = Vec::new();
        for copy in 0..3 {
            audio.extend_from_slice(&burst);
            if copy < 2 {
                audio.extend_from_slice(&gap);
            }
        }
        audio
    }

    #[test]
    fn reports_all_three_transmissions() {
        let text = "ZCZC-WXR-TOR-039173+0030-3651800-KEAX/NWS-";
        let rate = 8_000.0;
        for (text, header) in [(text, true), ("NNNN", false)] {
            let burst_s = encode_same(text, rate, 0.5).len() as f64 / rate;
            let audio = triplicate_audio(text, rate);
            let messages = decode_same(&audio, rate);
            assert_eq!(messages.len(), 3, "{messages:?}");
            for (copy, message) in messages.iter().enumerate() {
                assert_eq!(message.text, text);
                assert_eq!(message.header, header);
                // The earliest estimate comes from the full 16-byte preamble.
                let expected = 0.05 + copy as f64 * (burst_s + 1.0);
                assert!(
                    (message.time_s - expected).abs() < 0.03,
                    "copy {copy}: expected {expected}, got {message:?}"
                );
            }
        }
    }

    #[test]
    fn dedupes_same_burst_hypotheses_not_repeats() {
        let full = parse_header("ZCZC-WXR-TOR-039173+0030-3651800-KEAX/NWS-");
        let mut truncated_at_same_time = full.clone();
        truncated_at_same_time.text = "ZCZC-WXR-TOR-039173+0030-3651800-".to_owned();
        let mut late_estimate = full.clone();
        late_estimate.time_s = 0.2;
        let mut repeated = full.clone();
        repeated.time_s = 2.0;

        let mut out = Vec::new();
        push_same_decoded(&mut out, truncated_at_same_time);
        push_same_decoded(&mut out, late_estimate);
        // A repeated transmission at a different time is a distinct burst.
        push_same_decoded(&mut out, repeated.clone());
        // A later timing hypothesis for the first burst must not add a copy;
        // an earlier estimate replaces the stored time.
        let mut early_estimate = full.clone();
        early_estimate.time_s = 0.05;
        push_same_decoded(&mut out, early_estimate);
        assert_eq!(out.len(), 2, "{out:?}");
        assert_eq!(out[0].text, full.text);
        assert_eq!(out[0].time_s, 0.05);
        assert_eq!(out[1], repeated);
    }

    #[test]
    fn tolerates_clock_error_and_noise() {
        // Slight sample-rate mismatch (~0.2 %) plus low-level noise.
        let text = "ZCZC-WXR-RWT-039173+0015-2001200-KEAX/NWS-";
        let mut audio = encode_same(text, 48_100.0, 0.4);
        let mut state = 0x1234_5678u32;
        for sample in audio.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
            *sample += noise * 0.08;
        }
        let messages = decode_same(&audio, 48_000.0);
        assert_eq!(messages.len(), 1, "{messages:?}");
        assert_eq!(messages[0].text, text);
    }

    #[test]
    fn decodes_inverted_discriminator_polarity() {
        let text = "ZCZC-WXR-TOR-039173+0030-3651800-KEAX/NWS-";
        let rate = 8_000.0;
        let audio: Vec<f32> = triplicate_audio(text, rate)
            .into_iter()
            .map(|s| -s)
            .collect();
        let messages = decode_same(&audio, rate);
        assert_eq!(messages.len(), 3, "{messages:?}");
        assert!(messages.iter().all(|message| message.text == text));
    }

}
