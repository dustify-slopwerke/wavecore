//! 433 MHz ISM-band sensor decoders.
//!
//! Many weather stations, tyre-pressure sensors, energy monitors and remote
//! sensors share the licence-free 433.05–434.79 MHz band.  They use a mix of
//! OOK/ASK and FSK physical layers, usually with simple PWM/PPM/Manchester
//! line codes and small protocol-specific checksums.  This module decodes
//! complex baseband IQ (one 250 kHz channel) and auto-detects the protocol
//! from the demodulated pulses/bits.
//!
//! Supported families:
//! * **CurrentCost** energy monitors (classic TX and EnviR, FSK 4 kbit/s)
//! * **Fine Offset WH1080/WH3080** weather stations (OOK PWM and FSK PCM)
//! * **LaCrosse TX** temperature/humidity/rain sensors (OOK PWM)
//! * **Nexus / TFA 30.3209** temperature/humidity sensors (OOK PPM)
//! * **Cotech 36-7959 / Sainlogic FT020T** weather stations (OOK Manchester,
//!   112-bit frame with CRC-8)
//! * **Inovalley kw9015b / TFA 30.3161** rain and temperature sensors
//!   (OOK PPM, 36-bit repeated frames)
//! * **Bresser 3CH** temperature/humidity sensors (OOK PWM)
//! * **TPMS** Citroen/Peugeot, Ford and Renault (FSK PCM + Manchester)
//! * **4b6b-coded OOK remotes** (RadioHead/VirtualWire symbol table, 2 kbit/s,
//!   short alternating preamble + 4-to-6 coded payload, e.g. fixed-code 433 MHz
//!   remotes)
//! * **Generic 50 kbit/s FSK frames** with a 4-byte 0x55 preamble (seen at
//!   864.3 MHz: 20 µs bits, ~110 kHz tone spacing, 19-byte payload)
//! * **Silver Spring Networks mesh** 100 kbit/s 2-FSK frames on the 870–876 MHz
//!   200 kHz smart-metering raster (long alternating preamble, sync 0xc94e,
//!   inverted payload, 3-byte PHR, 8-bit LFSR scrambler, CRC-32/MPEG-2 FCS,
//!   EUI-64 mesh addresses and DLL/MPDU TLVs; unvalidated frames fall back to
//!   a raw `FSK-100k frame` report)
//!
//! Input is a slice of complex samples (`(I, Q)`) and its sample rate.  The
//! channel may have any carrier offset; OOK is recovered from the envelope
//! and FSK from the instantaneous frequency.

use std::f32::consts::TAU;

/// A decoded ISM-band sensor report.
#[derive(Clone, Debug, PartialEq)]
pub struct IsmMessage {
    /// Time of the burst relative to the start of the input slice (seconds).
    pub time_s: f64,
    /// Protocol family, e.g. `CurrentCost`, `Fineoffset-WHx080`, `TPMS`.
    pub protocol: String,
    /// Hardware model string, e.g. `CurrentCost-TX`, `LaCrosse-TX`.
    pub model: String,
    /// Sensor / station identifier, formatted for display.
    pub id: String,
    /// One-line human-readable summary.
    pub summary: String,
    /// Decoded fields (label, value) in display order.
    pub fields: Vec<(String, String)>,
    /// Raw protocol payload bytes (for the detail/hex pane).
    pub raw: Vec<u8>,
}

/// Which protocol families to enable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsmConfig {
    pub weather: bool,
    pub tpms: bool,
    pub energy: bool,
    /// Report unrecognised single-frequency OOK bursts with their carrier
    /// frequency and pulse timing.
    pub ook: bool,
}

impl Default for IsmConfig {
    fn default() -> Self {
        Self {
            weather: true,
            tpms: true,
            energy: true,
            ook: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    start_s: f32,
    width_s: f32,
    gap_s: f32,
}

struct Features {
    rate: f32,
    freq: Vec<f32>,
    runs: Vec<(usize, usize)>,
}

fn smooth_centered(x: &[f32], window: usize) -> Vec<f32> {
    let n = x.len();
    if n == 0 || window <= 1 {
        return x.to_vec();
    }
    let half = window / 2;
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0f64);
    for &v in x {
        prefix.push(prefix[prefix.len() - 1] + v as f64);
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        out.push(((prefix[hi] - prefix[lo]) / (hi - lo) as f64) as f32);
    }
    out
}

fn extract_features(iq: &[(f32, f32)], sample_rate: f64) -> Option<Features> {
    let n = iq.len();
    if n < 32 || !sample_rate.is_finite() || sample_rate < 50_000.0 {
        return None;
    }
    let rate = sample_rate as f32;

    // Magnitude and instantaneous frequency.
    let mut raw_mag = Vec::with_capacity(n);
    let mut freq = Vec::with_capacity(n);
    let mut prev = (0.0f32, 0.0f32);
    for (i, &(re, im)) in iq.iter().enumerate() {
        raw_mag.push((re * re + im * im).sqrt());
        if i == 0 {
            freq.push(0.0);
        } else {
            let (pre, pim) = prev;
            let cross = im * pre - re * pim;
            let dot = re * pre + im * pim;
            freq.push(cross.atan2(dot) * rate / TAU);
        }
        prev = (re, im);
    }

    let mag = smooth_centered(&raw_mag, ((rate * 16.0e-6).round() as usize).max(1));

    // Robust noise floor.  OOK pulses can occupy half of a short slice and
    // FSK frames most of it, so the median magnitude may already be signal.
    // Use the 3rd percentile (Rayleigh p3 ≈ 0.247σ, median ≈ 1.177σ).
    let stride = (n / 4097).max(1);
    // Estimate the noise floor from the *unsmoothed* magnitude: averaging
    // raises low percentiles and would overestimate the noise median.
    let mut mag_samples: Vec<f32> = raw_mag.iter().step_by(stride).copied().collect();
    if mag_samples.is_empty() {
        return None;
    }
    mag_samples.sort_by(|a, b| a.total_cmp(b));
    let idx3 = (mag_samples.len() as f32 * 0.03) as usize;
    let p3 = mag_samples[idx3.min(mag_samples.len() - 1)];
    let noise = p3 * 4.77;
    if noise <= 0.0 {
        return None;
    }
    let high = noise * 2.8;
    let low = noise * 1.8;

    // Hysteresis envelope detector: every high run is an OOK pulse and any
    // long high run is an FSK carrier burst.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut active = false;
    let mut start = 0usize;
    for (i, &m) in mag.iter().enumerate() {
        if !active {
            if m > high {
                active = true;
                start = i;
            }
        } else if m < low {
            active = false;
            runs.push((start, i));
        }
    }
    if active {
        runs.push((start, n));
    }

    Some(Features { rate, freq, runs })
}

// ---------------------------------------------------------------------------
// Bit helpers
// ---------------------------------------------------------------------------

type Bits = Vec<u8>;

fn bits_from_bytes(bytes: &[u8]) -> Bits {
    let mut out = Vec::with_capacity(bytes.len() * 8);
    for &b in bytes {
        for shift in (0..8).rev() {
            out.push((b >> shift) & 1);
        }
    }
    out
}

fn bytes_from_bits(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len().div_ceil(8));
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            if bit & 1 != 0 {
                b |= 1 << (7 - i);
            }
        }
        out.push(b);
    }
    out
}

fn invert_bits(bits: &[u8]) -> Bits {
    bits.iter().map(|&b| b ^ 1).collect()
}

fn search_bits(hay: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    let last = hay.len() - needle.len();
    let mut i = start;
    while i <= last {
        if hay[i..i + needle.len()] == *needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn slice_bytes(bits: &[u8], start: usize, nbytes: usize) -> Option<Vec<u8>> {
    if start.checked_add(nbytes * 8)? > bits.len() {
        return None;
    }
    Some(bytes_from_bits(&bits[start..start + nbytes * 8]))
}

/// Manchester decode as used by rtl_433: every pair must differ and the
/// second bit is the decoded data bit (01 → 1, 10 → 0).
fn manchester_decode(bits: &[u8], start: usize, max_bits: usize) -> Bits {
    let mut out = Vec::new();
    let mut i = start;
    while i + 1 < bits.len() && out.len() < max_bits {
        let b1 = bits[i];
        let b2 = bits[i + 1];
        i += 2;
        if b1 == b2 {
            break;
        }
        out.push(b2);
    }
    out
}

/// Differential Manchester decode matching rtl_433's
/// `bitbuffer_differential_manchester_decode`.
fn differential_manchester_decode(bits: &[u8], start: usize, max_bits: usize) -> (Bits, usize) {
    let mut out = Vec::new();
    let mut ipos = start;
    let mut prev = 0u8;
    let limit = if max_bits > 0 {
        bits.len()
            .min(start.saturating_add(max_bits.saturating_mul(2)))
    } else {
        bits.len()
    };
    // Acquire clock/state.
    while ipos < limit {
        let bit1 = bits[ipos];
        ipos += 1;
        if ipos >= limit {
            return (out, ipos);
        }
        let bit2 = bits[ipos];
        ipos += 1;
        if ipos >= limit {
            return (out, ipos);
        }
        let bit3 = bits[ipos];
        if bit1 != bit2 {
            if bit2 != bit3 {
                out.push(0);
            } else {
                prev = bit1;
                ipos = ipos.saturating_sub(1);
                break;
            }
        } else {
            prev = 1 - bit1;
            ipos = ipos.saturating_sub(2);
            break;
        }
    }
    while ipos < limit && out.len() < max_bits {
        let bit1 = bits[ipos];
        ipos += 1;
        if bit1 == prev {
            break;
        }
        if ipos >= limit {
            break;
        }
        let bit2 = bits[ipos];
        ipos += 1;
        prev = bit2;
        out.push(if bit1 == bit2 { 1 } else { 0 });
    }
    (out, ipos)
}

fn crc8(data: &[u8], poly: u8, init: u8) -> u8 {
    let mut remainder = init;
    for &byte in data {
        remainder ^= byte;
        for _ in 0..8 {
            if remainder & 0x80 != 0 {
                remainder = remainder.wrapping_shl(1) ^ poly;
            } else {
                remainder = remainder.wrapping_shl(1);
            }
        }
    }
    remainder
}

fn f(val: f64, digits: usize) -> String {
    format!("{val:.digits$}")
}

// ---------------------------------------------------------------------------
// FSK helpers
// ---------------------------------------------------------------------------

struct FskTones {
    center: f32,
    margin: f32,
}

fn analyze_tones(freq: &[f32]) -> Option<FskTones> {
    if freq.len() < 16 {
        return None;
    }
    let stride = (freq.len() / 4096).max(1);
    let mut v: Vec<f32> = freq.iter().step_by(stride).copied().collect();
    if v.len() < 8 {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let k = (v.len() / 5).max(1);
    let low = v[..k].iter().sum::<f32>() / k as f32;
    let high = v[v.len() - k..].iter().sum::<f32>() / k as f32;
    let span = high - low;
    if span < 800.0 {
        return None;
    }
    Some(FskTones {
        center: 0.5 * (low + high),
        margin: span * 0.25,
    })
}

/// Detect frequency-state transitions with hysteresis.
fn fsk_transitions(freq: &[f32], rate: f32, tones: &FskTones) -> Vec<(f32, u8)> {
    let smoothed = smooth_centered(freq, ((rate * 8.0e-6).round() as usize).max(1));
    let mut state: Option<u8> = None;
    let mut out = Vec::new();
    let hi = tones.center + tones.margin;
    let lo = tones.center - tones.margin;
    for (i, &v) in smoothed.iter().enumerate() {
        match state {
            None => {
                if v > hi {
                    state = Some(1);
                } else if v < lo {
                    state = Some(0);
                }
            }
            Some(0) if v > hi => {
                state = Some(1);
                out.push((i as f32 / rate, 1));
            }
            Some(1) if v < lo => {
                state = Some(0);
                out.push((i as f32 / rate, 0));
            }
            _ => {}
        }
    }
    out
}

fn bits_from_transitions(transitions: &[(f32, u8)], duration: f32, period: f32) -> Bits {
    let mut out = Vec::new();
    if transitions.is_empty() || period <= 0.0 {
        return out;
    }
    const MAX_BITS: usize = 16_384;
    let initial = transitions[0].1 ^ 1;
    let lead_n = (transitions[0].0 / period)
        .round()
        .clamp(0.0, MAX_BITS as f32) as usize;
    out.extend(std::iter::repeat_n(initial, lead_n.min(MAX_BITS)));
    for k in 0..transitions.len() {
        let state = transitions[k].1;
        let t0 = transitions[k].0;
        let t1 = if k + 1 < transitions.len() {
            transitions[k + 1].0
        } else {
            duration
        };
        let dt = (t1 - t0).max(0.0);
        let n = (dt / period).round().max(0.0) as usize;
        let n = n.clamp(1, MAX_BITS.saturating_sub(out.len()).max(1));
        if out.len() < MAX_BITS {
            let take = n.min(MAX_BITS - out.len());
            out.extend(std::iter::repeat_n(state, take));
        }
        if out.len() >= MAX_BITS {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CurrentCost energy monitors (FSK 4 kbit/s)
// ---------------------------------------------------------------------------

fn decode_current_cost(bits: &[u8], run_start: f32) -> Vec<IsmMessage> {
    // rtl_433 inverts the bitstream before looking for the sync word.  Our
    // frequency slicer's polarity is arbitrary relative to the transmitter,
    // so try both polarities.
    let classic: Bits = bits_from_bytes(&[0xcc, 0xcc, 0xcc, 0xce, 0x91, 0x5d]);
    let classic = &classic[..45];
    let envir = bits_from_bytes(&[0x55, 0x55, 0x55, 0x55, 0xa4, 0x57]);
    let mut out = Vec::new();
    for inverted in [false, true] {
        let candidate = if inverted {
            invert_bits(bits)
        } else {
            bits.to_vec()
        };
        let mut starts: Vec<(usize, bool)> = Vec::new();
        if let Some(pos) = search_bits(&candidate, classic, 0) {
            starts.push((pos + 45, false));
        }
        if let Some(pos) = search_bits(&candidate, &envir, 0) {
            // The EnviR pattern is inverted and shifted by one bit in
            // rtl_433; try both the aligned and one-bit-early payload start.
            starts.push((pos + 47, true));
            starts.push((pos + 48, true));
        }
        for (start, is_envir) in starts {
            let data_bits = manchester_decode(&candidate, start, 64);
            if data_bits.len() < 64 {
                continue;
            }
            let bytes = bytes_from_bits(&data_bits[..64]);
            if bytes.len() < 8 {
                continue;
            }
            if let Some(msg) = parse_current_cost_payload(&bytes, is_envir, run_start) {
                out.push(msg);
                break;
            }
        }
        if !out.is_empty() {
            break;
        }
    }
    out
}

fn parse_current_cost_payload(bytes: &[u8], is_envir: bool, time_s: f32) -> Option<IsmMessage> {
    let b = &bytes[..8];
    let high = b[0] & 0xf0;
    let device_id = ((b[0] as u16 & 0x0f) << 8) | b[1] as u16;
    let mut fields = Vec::new();
    let model;
    let mut summary;
    if high == 0 {
        model = if is_envir {
            "CurrentCost-EnviR"
        } else {
            "CurrentCost-TX"
        };
        fields.push(("Device ID".to_owned(), device_id.to_string()));
        let mut powers = Vec::new();
        for (idx, (hi, lo)) in [(2usize, 3usize), (4, 5), (6, 7)].into_iter().enumerate() {
            if b[hi] & 0x80 != 0 {
                let watts = ((b[hi] as u16 & 0x7f) << 8) | b[lo] as u16;
                fields.push((format!("Power {idx}"), format!("{watts} W")));
                powers.push(format!("{} W", watts));
            }
        }
        summary = format!("id {device_id}");
        if !powers.is_empty() {
            summary.push_str(" power ");
            summary.push_str(&powers.join(", "));
        }
    } else if high == 0x40 {
        model = if is_envir {
            "CurrentCost-EnviRCounter"
        } else {
            "CurrentCost-Counter"
        };
        let sensor_type = match b[3] {
            2 => "Electric",
            3 => "Gas",
            4 => "Water",
            _ => "Unknown",
        };
        let counter = u32::from_be_bytes([b[4], b[5], b[6], b[7]]);
        fields.push(("Device ID".to_owned(), device_id.to_string()));
        fields.push(("Sensor".to_owned(), sensor_type.to_owned()));
        fields.push(("Counter".to_owned(), counter.to_string()));
        summary = format!("id {device_id} {sensor_type} counter {counter}");
    } else {
        return None;
    }
    fields.push(("Integrity".to_owned(), "Format".to_owned()));
    Some(IsmMessage {
        time_s: time_s as f64,
        protocol: "CurrentCost".to_owned(),
        model: model.to_owned(),
        id: device_id.to_string(),
        summary,
        fields,
        raw: b.to_vec(),
    })
}

// ---------------------------------------------------------------------------
// Fine Offset WH1080 / WH3080 weather stations (OOK PWM and FSK PCM)
// ---------------------------------------------------------------------------

const WIND_DIR_DEG: [u16; 16] = [
    0, 23, 45, 68, 90, 113, 135, 158, 180, 203, 225, 248, 270, 293, 315, 338,
];

fn parse_fineoffset(br: &[u8], fsk: bool, time_s: f32) -> Option<IsmMessage> {
    if br.len() < 11 || crc8(&br[..11], 0x31, 0xff) != 0 {
        return None;
    }
    let msg_type = br[1] >> 4;
    let device_id = (br[1] & 0x0f) << 4 | (br[2] >> 4);
    if msg_type == 0x0a {
        let (temp_raw, temperature) = if fsk {
            let mut raw = ((br[2] as u16 & 0x0f) << 8) | br[3] as u16;
            if raw & 0x0800 != 0 {
                raw &= 0x07ff;
                (-(raw as i32), -(raw as f64) * 0.1)
            } else {
                (raw as i32, raw as f64 * 0.1)
            }
        } else {
            let raw = ((br[2] as u16 & 0x03) << 8) | br[3] as u16;
            let temp = (raw as f64 - 400.0) * 0.1;
            (raw as i32, temp)
        };
        let _ = temp_raw;
        let humidity = br[4];
        let direction = WIND_DIR_DEG[(br[9] & 0x0f) as usize];
        let speed = br[5] as f64 * 0.34 * 3.6;
        let gust = br[6] as f64 * 0.34 * 3.6;
        let rain_raw = ((br[7] as u16 & 0x0f) << 8) | br[8] as u16;
        let rain = rain_raw as f64 * 0.3;
        let battery_low = (br[9] >> 4) == 1;
        let fields = vec![
            ("Model".to_owned(), "Fineoffset-WHx080".to_owned()),
            ("Station ID".to_owned(), device_id.to_string()),
            (
                "Battery".to_owned(),
                if battery_low { "LOW" } else { "OK" }.to_owned(),
            ),
            ("Temperature".to_owned(), format!("{} C", f(temperature, 1))),
            ("Humidity".to_owned(), format!("{humidity} %")),
            ("Wind direction".to_owned(), format!("{direction} deg")),
            ("Wind avg speed".to_owned(), format!("{} km/h", f(speed, 2))),
            ("Wind gust".to_owned(), format!("{} km/h", f(gust, 2))),
            ("Total rainfall".to_owned(), format!("{} mm", f(rain, 1))),
            ("Integrity".to_owned(), "CRC".to_owned()),
        ];
        let summary = format!(
            "id {device_id} {} C {} % wind {} km/h {} deg rain {} mm",
            f(temperature, 1),
            humidity,
            f(speed, 1),
            direction,
            f(rain, 1)
        );
        return Some(IsmMessage {
            time_s: time_s as f64,
            protocol: "Fineoffset-WHx080".to_owned(),
            model: "Fineoffset-WHx080".to_owned(),
            id: device_id.to_string(),
            summary,
            fields,
            raw: br[..11].to_vec(),
        });
    }
    if msg_type == 0x0b {
        let signal_type = if br[2] & 0x0f == 10 {
            "DCF77"
        } else {
            "WWVB/MSF"
        };
        let hours = ((br[3] & 0x30) >> 4) * 10 + (br[3] & 0x0f);
        let minutes = (br[4] >> 4) * 10 + (br[4] & 0x0f);
        let seconds = (br[5] >> 4) * 10 + (br[5] & 0x0f);
        let year = (br[6] >> 4) as u16 * 10 + (br[6] & 0x0f) as u16 + 2000;
        let month = ((br[7] & 0x10) >> 4) * 10 + (br[7] & 0x0f);
        let day = (br[8] >> 4) * 10 + (br[8] & 0x0f);
        let clock = format!("{year:04}-{month:02}-{day:02}T{hours:02}:{minutes:02}:{seconds:02}");
        let fields = vec![
            ("Model".to_owned(), "Fineoffset-WHx080".to_owned()),
            ("Station ID".to_owned(), device_id.to_string()),
            ("Signal type".to_owned(), signal_type.to_owned()),
            ("Radio clock".to_owned(), clock.clone()),
            ("Integrity".to_owned(), "CRC".to_owned()),
        ];
        return Some(IsmMessage {
            time_s: time_s as f64,
            protocol: "Fineoffset-WHx080".to_owned(),
            model: "Fineoffset-WHx080".to_owned(),
            id: device_id.to_string(),
            summary: format!("id {device_id} clock {clock} ({signal_type})"),
            fields,
            raw: br[..11].to_vec(),
        });
    }
    None
}

fn decode_fineoffset_ook(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    let mut out = Vec::new();
    let mut row: Vec<Pulse> = Vec::new();
    for (i, &p) in pulses.iter().enumerate() {
        row.push(p);
        let end = p.gap_s > 0.0028 || i + 1 == pulses.len();
        if !end {
            continue;
        }
        if row.len() >= 85 {
            let bits: Bits = row
                .iter()
                .map(|p| u8::from(p.width_s * 1.0e6 < 1034.0))
                .collect();
            let time_s = window_start + row[0].start_s;
            let parsed = if bits.len() >= 88 && bits[..8].iter().all(|&b| b == 1) {
                slice_bytes(&bits, 8, 10).and_then(|rest| {
                    let mut br = vec![0xffu8];
                    br.extend_from_slice(&rest);
                    parse_fineoffset(&br, false, time_s)
                })
            } else if bits.len() == 87 && bits[..7].iter().all(|&b| b == 1) {
                slice_bytes(&bits, 7, 10).and_then(|rest| {
                    let mut br = vec![0xffu8];
                    br.extend_from_slice(&rest);
                    parse_fineoffset(&br, false, time_s)
                })
            } else {
                None
            };
            if let Some(msg) = parsed {
                if !out.contains(&msg) {
                    out.push(msg);
                }
            }
        }
        row.clear();
    }
    out
}

fn decode_fineoffset_fsk(bits: &[u8], run_start: f32) -> Vec<IsmMessage> {
    let preamble = bits_from_bytes(&[0xaa, 0x2d, 0xd4]);
    let mut out = Vec::new();
    for candidate in [bits.to_vec(), invert_bits(bits)] {
        if let Some(pos) = search_bits(&candidate, &preamble, 0) {
            let start = pos + 24;
            if let Some(rest) = slice_bytes(&candidate, start, 10) {
                let mut br = vec![0xffu8];
                br.extend_from_slice(&rest);
                if let Some(msg) = parse_fineoffset(&br, true, run_start) {
                    if !out.contains(&msg) {
                        out.push(msg);
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// LaCrosse TX temperature / humidity / rain (OOK PWM)
// ---------------------------------------------------------------------------

fn decode_lacrosse(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    let mut out = Vec::new();
    let mut row: Vec<Pulse> = Vec::new();
    for (i, &p) in pulses.iter().enumerate() {
        row.push(p);
        let end = p.gap_s > 0.008 || i + 1 == pulses.len();
        if !end {
            continue;
        }
        if row.len() >= 40 {
            let bits: Bits = row
                .iter()
                .map(|p| u8::from(p.width_s * 1.0e6 < 976.0))
                .collect();
            if bits.len() == 44 {
                let bytes = bytes_from_bits(&bits);
                if bytes.len() >= 6 && bytes[0] == 0x0a {
                    let mut nib = [0u8; 11];
                    for (k, slot) in nib.iter_mut().enumerate() {
                        let mut v = 0u8;
                        for &b in &bits[k * 4..k * 4 + 4] {
                            v = (v << 1) | (b & 1);
                        }
                        *slot = v;
                    }
                    let mut parity = 0u8;
                    for &n in &nib[5..8] {
                        parity += n.count_ones() as u8;
                    }
                    parity += nib[4] & 1;
                    let checksum = nib[..10].iter().fold(0u8, |a, &b| a.wrapping_add(b)) & 0x0f;
                    if checksum == nib[10]
                        && parity % 2 == 0
                        && nib[5] == nib[8]
                        && nib[6] == nib[9]
                    {
                        let msg_type = nib[2];
                        let sensor_id = (nib[3] << 3) | (nib[4] >> 1);
                        let raw_value =
                            ((nib[5] as u16) << 8) | ((nib[6] as u16) << 4) | nib[7] as u16;
                        let msg_value = nib[5] as f64 * 10.0 + nib[6] as f64 + nib[7] as f64 * 0.1;
                        let time_s = window_start + row[0].start_s;
                        let (model, fields, summary) = match msg_type {
                            0x00 => {
                                let temp = msg_value - 50.0;
                                (
                                    "LaCrosse-TX",
                                    vec![
                                        ("Model".to_owned(), "LaCrosse-TX".to_owned()),
                                        ("Sensor ID".to_owned(), sensor_id.to_string()),
                                        ("Temperature".to_owned(), format!("{} C", f(temp, 1))),
                                        ("Integrity".to_owned(), "PARITY".to_owned()),
                                    ],
                                    format!("id {sensor_id} {} C", f(temp, 1)),
                                )
                            }
                            0x0e => {
                                let hum = if raw_value != 0x0ff {
                                    format!("{} %", f(msg_value, 1))
                                } else {
                                    "n/a".to_owned()
                                };
                                (
                                    "LaCrosse-TX",
                                    vec![
                                        ("Model".to_owned(), "LaCrosse-TX".to_owned()),
                                        ("Sensor ID".to_owned(), sensor_id.to_string()),
                                        ("Humidity".to_owned(), hum.clone()),
                                        ("Integrity".to_owned(), "PARITY".to_owned()),
                                    ],
                                    format!("id {sensor_id} humidity {hum}"),
                                )
                            }
                            0x0a => {
                                let rain_in = raw_value as f64 * 0.0105;
                                (
                                    "LaCrosse-TX5U",
                                    vec![
                                        ("Model".to_owned(), "LaCrosse-TX5U".to_owned()),
                                        ("Sensor ID".to_owned(), sensor_id.to_string()),
                                        ("Total rain".to_owned(), format!("{} in", f(rain_in, 4))),
                                        ("Raw rain".to_owned(), raw_value.to_string()),
                                        ("Integrity".to_owned(), "PARITY".to_owned()),
                                    ],
                                    format!("id {sensor_id} rain {} in", f(rain_in, 4)),
                                )
                            }
                            _ => continue,
                        };
                        let msg = IsmMessage {
                            time_s: time_s as f64,
                            protocol: "LaCrosse-TX".to_owned(),
                            model: model.to_owned(),
                            id: sensor_id.to_string(),
                            summary,
                            fields,
                            raw: bytes[..6].to_vec(),
                        };
                        if !out.contains(&msg) {
                            out.push(msg);
                        }
                    }
                }
            }
        }
        row.clear();
    }
    out
}

// ---------------------------------------------------------------------------
// Nexus / TFA 30.3209 temperature / humidity (OOK PPM)
// ---------------------------------------------------------------------------

fn decode_nexus(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    let mut rows: Vec<(Bits, f32)> = Vec::new();
    let mut cur = Vec::new();
    let mut cur_start = 0.0f32;
    for &p in pulses {
        if cur.is_empty() {
            cur_start = p.start_s;
        }
        let gap_us = p.gap_s * 1.0e6;
        if (700.0..1500.0).contains(&gap_us) {
            cur.push(0);
        } else if (1500.0..3000.0).contains(&gap_us) {
            cur.push(1);
        } else if gap_us >= 3000.0 {
            if !cur.is_empty() {
                rows.push((std::mem::take(&mut cur), cur_start));
            }
            // Gap > 5000 µs is the end of a packet; rows are still grouped
            // by repetition below.
        }
    }
    if !cur.is_empty() {
        rows.push((cur, cur_start));
    }

    // Sensors send the same 36-bit frame many times.  Require three matching
    // rows to reject noise.
    let mut out = Vec::new();
    for (i, (bits, start)) in rows.iter().enumerate() {
        if bits.len() < 36 {
            continue;
        }
        let prefix = &bits[..36];
        let repeats = rows
            .iter()
            .filter(|(b, _)| b.len() >= 36 && &b[..36] == prefix)
            .count();
        if repeats < 3 {
            continue;
        }
        let bytes = bytes_from_bits(prefix);
        if bytes.len() < 5 {
            continue;
        }
        let b = &bytes[..5];
        if b[3] & 0xf0 != 0xf0 {
            continue;
        }
        if (b[0] == 0 && b[2] == 0 && b[3] == 0) || (b[0] == 0xff && b[2] == 0xff && b[3] == 0xff) {
            continue;
        }
        if b[1] & 0x30 == 0x30 {
            continue;
        }
        // Reject the overlapping Solight/Rubicson CRC variant.
        let crc_in = [
            b[0],
            b[1],
            b[2],
            b[3] & 0xf0,
            ((b[3] & 0x0f) << 4) | (b[4] >> 4),
        ];
        if crc8(&crc_in, 0x31, 0x6c) == 0 {
            continue;
        }
        let humidity = ((b[3] & 0x0f) << 4) | (b[4] >> 4);
        if humidity != 0 && humidity > 100 {
            continue;
        }
        let id = b[0];
        let battery_ok = b[1] & 0x80 != 0;
        let testmode = b[1] & 0x40 != 0;
        let channel = ((b[1] & 0x30) >> 4) + 1;
        let raw12 = (((b[1] & 0x0f) as u16) << 8) | b[2] as u16;
        let temp_tenths = if raw12 & 0x0800 != 0 {
            (raw12 as i32) - 0x1000
        } else {
            raw12 as i32
        };
        let temp_c = temp_tenths as f64 * 0.1;
        let (model, mut fields) = if humidity == 0 {
            (
                "Nexus-T",
                vec![
                    ("Model".to_owned(), "Nexus-T".to_owned()),
                    ("House code".to_owned(), id.to_string()),
                    ("Channel".to_owned(), channel.to_string()),
                    (
                        "Battery".to_owned(),
                        if battery_ok { "OK" } else { "LOW" }.to_owned(),
                    ),
                    ("Temperature".to_owned(), format!("{} C", f(temp_c, 2))),
                ],
            )
        } else {
            (
                "Nexus-TH",
                vec![
                    ("Model".to_owned(), "Nexus-TH".to_owned()),
                    ("House code".to_owned(), id.to_string()),
                    ("Channel".to_owned(), channel.to_string()),
                    (
                        "Battery".to_owned(),
                        if battery_ok { "OK" } else { "LOW" }.to_owned(),
                    ),
                    ("Temperature".to_owned(), format!("{} C", f(temp_c, 2))),
                    ("Humidity".to_owned(), format!("{humidity} %")),
                ],
            )
        };
        if testmode {
            fields.push(("Test mode".to_owned(), "yes".to_owned()));
        }
        let summary = if humidity == 0 {
            format!("id {id} ch{channel} {} C", f(temp_c, 1))
        } else {
            format!("id {id} ch{channel} {} C {humidity} %", f(temp_c, 1))
        };
        let msg = IsmMessage {
            time_s: (window_start + *start) as f64,
            protocol: "Nexus".to_owned(),
            model: model.to_owned(),
            id: id.to_string(),
            summary,
            fields,
            raw: b.to_vec(),
        };
        if !out.contains(&msg) {
            out.push(msg);
        }
        // Avoid processing the same repeated row repeatedly.
        let _ = i;
    }
    out
}

// ---------------------------------------------------------------------------
// Bresser 3CH temperature / humidity (OOK PWM)
// ---------------------------------------------------------------------------

fn decode_bresser_3ch(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    let mut rows: Vec<(Bits, f32)> = Vec::new();
    let mut cur = Vec::new();
    let mut cur_start = 0.0f32;
    for &p in pulses {
        if cur.is_empty() {
            cur_start = p.start_s;
        }
        let width_us = p.width_s * 1.0e6;
        let gap_us = p.gap_s * 1.0e6;
        if (180.0..375.0).contains(&width_us) {
            cur.push(1);
        } else if (375.0..625.0).contains(&width_us) {
            cur.push(0);
        } else {
            // sync pulse (~750 µs) or unexpected width ends a row
            if !cur.is_empty() {
                rows.push((std::mem::take(&mut cur), cur_start));
            }
        }
        if gap_us > 625.0 && !cur.is_empty() {
            rows.push((std::mem::take(&mut cur), cur_start));
        }
    }
    if !cur.is_empty() {
        rows.push((cur, cur_start));
    }
    let mut out = Vec::new();
    for (bits, start) in &rows {
        // Some sensors append one or two spurious trailing pulses before the
        // next sync preamble; only the first 40 bits are the payload.
        if !(40..=42).contains(&bits.len()) {
            continue;
        }
        let prefix = &bits[..40];
        let repeats = rows
            .iter()
            .filter(|(b, _)| b.len() >= 40 && &b[..40] == prefix)
            .count();
        if repeats < 3 {
            continue;
        }
        let mut b = bytes_from_bits(prefix);
        if b.len() < 5 {
            continue;
        }
        for byte in &mut b[..5] {
            *byte = !*byte;
        }
        let sum = b[0] as u16 + b[1] as u16 + b[2] as u16 + b[3] as u16;
        if (sum.wrapping_sub(b[4] as u16) & 0xff) != 0 {
            continue;
        }
        let id = b[0];
        let battery_low = (b[1] & 0x80) != 0;
        let channel = (b[1] & 0x30) >> 4;
        let temp_raw = ((b[1] as u16 & 0x0f) << 8) + b[2] as u16;
        let temp_f = (temp_raw as f64 - 900.0) * 0.1;
        let humidity = b[3];
        if channel == 0 || humidity > 110 || temp_f < -20.0 || temp_f > 160.0 {
            continue;
        }
        let fields = vec![
            ("Model".to_owned(), "Bresser-3CH".to_owned()),
            ("Id".to_owned(), id.to_string()),
            ("Channel".to_owned(), channel.to_string()),
            (
                "Battery".to_owned(),
                if battery_low { "LOW" } else { "OK" }.to_owned(),
            ),
            ("Temperature".to_owned(), format!("{} F", f(temp_f, 2))),
            ("Humidity".to_owned(), format!("{humidity} %")),
            ("Integrity".to_owned(), "CHECKSUM".to_owned()),
        ];
        let msg = IsmMessage {
            time_s: (window_start + *start) as f64,
            protocol: "Bresser-3CH".to_owned(),
            model: "Bresser-3CH".to_owned(),
            id: id.to_string(),
            summary: format!("id {id} ch{channel} {} F {humidity} %", f(temp_f, 1)),
            fields,
            raw: b[..5].to_vec(),
        };
        if !out.contains(&msg) {
            out.push(msg);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// TPMS: FSK PCM with Manchester-coded 52 µs chips
// ---------------------------------------------------------------------------

const TPMS_BIT_S: f32 = 52.0e-6;

fn search_preamble_aa_a9(bits: &[u8]) -> Vec<usize> {
    let pat = bits_from_bytes(&[0xaa, 0xa9]);
    let mut out = Vec::new();
    let mut cursor = 0;
    while let Some(pos) = search_bits(bits, &pat, cursor) {
        out.push(pos + 16);
        cursor = pos + 1;
    }
    out
}

fn decode_tpms(bits: &[u8], run_start: f32) -> Vec<IsmMessage> {
    let mut out = Vec::new();
    // Candidate streams: our slice polarity might match the transmitter or
    // be inverted; rtl_433's Citroen/Ford/Renault decoders invert before
    // searching AA A9, so testing both here covers either orientation.
    for candidate in [bits.to_vec(), invert_bits(bits)] {
        // Toyota / Pacific Industries: 12-bit preamble followed by
        // differential-Manchester encoded 9-byte payload.
        let toyota_pat = &bits_from_bytes(&[0xa9, 0xe0])[..12];
        let mut toyota_cursor = 0;
        while let Some(pos) = search_bits(&candidate, toyota_pat, toyota_cursor) {
            let tstart = pos + 11;
            let (dmb, ipos) = differential_manchester_decode(&candidate, tstart, 80);
            if ipos.saturating_sub(tstart) >= 144 && dmb.len() >= 72 {
                let b = bytes_from_bits(&dmb[..72]);
                if b.len() >= 9 && crc8(&b[..8], 0x07, 0x80) == b[8] {
                    let id = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                    let status = (b[4] & 0x80) | (b[6] & 0x7f);
                    let pressure1 = ((b[4] as u16 & 0x7f) << 1) | (b[5] as u16 >> 7);
                    let temp_raw = ((b[5] as u16 & 0x7f) << 1) | (b[6] as u16 >> 7);
                    let pressure2 = b[7] ^ 0xff;
                    if pressure1 as u8 == pressure2 {
                        let pressure_psi = pressure1 as f64 * 0.25 - 7.0;
                        let temp_c = temp_raw as f64 - 40.0;
                        let fields = vec![
                            ("Model".to_owned(), "Toyota".to_owned()),
                            ("Type".to_owned(), "TPMS".to_owned()),
                            ("ID".to_owned(), format!("{id:08x}")),
                            ("Status".to_owned(), status.to_string()),
                            ("Pressure".to_owned(), format!("{} PSI", f(pressure_psi, 2))),
                            ("Temperature".to_owned(), format!("{} C", f(temp_c, 0))),
                            ("Integrity".to_owned(), "CRC".to_owned()),
                        ];
                        let msg = IsmMessage {
                            time_s: run_start as f64,
                            protocol: "TPMS".to_owned(),
                            model: "Toyota".to_owned(),
                            id: format!("{id:08x}"),
                            summary: format!(
                                "id {id:08x} {} PSI {} C",
                                f(pressure_psi, 2),
                                f(temp_c, 0)
                            ),
                            fields,
                            raw: b[..9].to_vec(),
                        };
                        if !out.contains(&msg) {
                            out.push(msg);
                        }
                    }
                }
            }
            toyota_cursor = pos + 1;
        }
        let starts = search_preamble_aa_a9(&candidate);
        for start in starts {
            // Citroen / Peugeot (10 bytes, XOR checksum)
            let mb = manchester_decode(&candidate, start, 96);
            if mb.len() >= 80 {
                let b = bytes_from_bits(&mb[..80]);
                if b.len() >= 10 {
                    let crc = b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[5] ^ b[6] ^ b[7] ^ b[8] ^ b[9];
                    if crc == 0 && b[6] != 0 && b[7] != 0 {
                        let id = u32::from_be_bytes([b[1], b[2], b[3], b[4]]);
                        let state = b[0];
                        let flags = b[5] >> 4;
                        let repeat = b[5] & 0x0f;
                        let pressure_kpa = b[6] as f64 * 1.364;
                        let temperature_c = b[7] as f64 - 50.0;
                        let maybe_battery = b[8];
                        let fields = vec![
                            ("Model".to_owned(), "Citroen".to_owned()),
                            ("Type".to_owned(), "TPMS".to_owned()),
                            ("ID".to_owned(), format!("{id:08x}")),
                            ("State".to_owned(), format!("{state:02x}")),
                            ("Flags".to_owned(), flags.to_string()),
                            ("Repeat".to_owned(), repeat.to_string()),
                            ("Pressure".to_owned(), format!("{} kPa", f(pressure_kpa, 0))),
                            (
                                "Temperature".to_owned(),
                                format!("{} C", f(temperature_c, 0)),
                            ),
                            ("Battery?".to_owned(), maybe_battery.to_string()),
                            ("Integrity".to_owned(), "CHECKSUM".to_owned()),
                        ];
                        let msg = IsmMessage {
                            time_s: run_start as f64,
                            protocol: "TPMS".to_owned(),
                            model: "Citroen".to_owned(),
                            id: format!("{id:08x}"),
                            summary: format!(
                                "id {id:08x} {} kPa {} C",
                                f(pressure_kpa, 0),
                                f(temperature_c, 0)
                            ),
                            fields,
                            raw: b[..10].to_vec(),
                        };
                        if !out.contains(&msg) {
                            out.push(msg);
                        }
                    }
                }
            }
            // Ford (8 bytes, sum checksum)
            let mb = manchester_decode(&candidate, start, 160);
            if mb.len() >= 64 {
                let b = bytes_from_bits(&mb[..64]);
                if b.len() >= 8 {
                    let sum = b[..7].iter().fold(0u8, |a, &x| a.wrapping_add(x));
                    let unknown = (b[6] & 0x90)
                        | match b[6] & 0x4c {
                            0x08 | 0x04 | 0x44 => 0,
                            other => other,
                        };
                    if sum == b[7] && unknown == 0 {
                        let id = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                        let psibits = (((b[6] as u16 & 0x20) << 3) | b[4] as u16) as f64;
                        let pressure_psi = psibits * 0.25;
                        let temp_valid = b[5] & 0x80 == 0;
                        let temp_c = (b[5] & 0x7f) as f64 - 56.0;
                        let moving = b[6] & 0x04 != 0;
                        let learn = b[6] & 0x08 != 0;
                        let mut fields = vec![
                            ("Model".to_owned(), "Ford".to_owned()),
                            ("Type".to_owned(), "TPMS".to_owned()),
                            ("ID".to_owned(), format!("{id:08x}")),
                            ("Pressure".to_owned(), format!("{} PSI", f(pressure_psi, 2))),
                        ];
                        if temp_valid {
                            fields.push(("Temperature".to_owned(), format!("{} C", f(temp_c, 1))));
                        }
                        fields.push(("Moving".to_owned(), u8::from(moving).to_string()));
                        fields.push(("Learn".to_owned(), u8::from(learn).to_string()));
                        fields.push((
                            "Code".to_owned(),
                            format!(
                                "{:06x}",
                                u32::from_be_bytes([0, b[4], b[5], b[6]]) & 0x00ff_ffff
                            ),
                        ));
                        fields.push(("Integrity".to_owned(), "CHECKSUM".to_owned()));
                        let summary = if temp_valid {
                            format!("id {id:08x} {} PSI {} C", f(pressure_psi, 1), f(temp_c, 0))
                        } else {
                            format!("id {id:08x} {} PSI", f(pressure_psi, 1))
                        };
                        let msg = IsmMessage {
                            time_s: run_start as f64,
                            protocol: "TPMS".to_owned(),
                            model: "Ford".to_owned(),
                            id: format!("{id:08x}"),
                            summary,
                            fields,
                            raw: b[..8].to_vec(),
                        };
                        if !out.contains(&msg) {
                            out.push(msg);
                        }
                    }
                }
            }
            // Renault (9 bytes, CRC-8)
            let mb = manchester_decode(&candidate, start, 160);
            if mb.len() >= 72 {
                let b = bytes_from_bits(&mb[..72]);
                if b.len() >= 9 && crc8(&b[..8], 0x07, 0x00) == b[8] {
                    let flags = b[0] >> 2;
                    let id = (b[5] as u32) << 16 | (b[4] as u32) << 8 | b[3] as u32;
                    let pressure_raw = ((b[0] as u16 & 0x03) << 8) | b[1] as u16;
                    let pressure_kpa = pressure_raw as f64 * 0.75;
                    let temp_c = b[2] as f64 - 30.0;
                    let fields = vec![
                        ("Model".to_owned(), "Renault".to_owned()),
                        ("Type".to_owned(), "TPMS".to_owned()),
                        ("ID".to_owned(), format!("{id:06x}")),
                        ("Flags".to_owned(), format!("{flags:02x}")),
                        ("Pressure".to_owned(), format!("{} kPa", f(pressure_kpa, 1))),
                        ("Temperature".to_owned(), format!("{} C", f(temp_c, 0))),
                        ("Integrity".to_owned(), "CRC".to_owned()),
                    ];
                    let msg = IsmMessage {
                        time_s: run_start as f64,
                        protocol: "TPMS".to_owned(),
                        model: "Renault".to_owned(),
                        id: format!("{id:06x}"),
                        summary: format!(
                            "id {id:06x} {} kPa {} C",
                            f(pressure_kpa, 1),
                            f(temp_c, 0)
                        ),
                        fields,
                        raw: b[..9].to_vec(),
                    };
                    if !out.contains(&msg) {
                        out.push(msg);
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Generic 50 kbit/s FSK frames (864 MHz beacons)
// ---------------------------------------------------------------------------

const FSK50_BIT_S: f32 = 20.0e-6;

/// Decode a 50 kbit/s 2-FSK burst with a long alternating preamble
/// (0x55/0xAA repeated) followed by byte-aligned payload MSB-first.
/// Seen on 864.3 MHz in 1 Hz beacons; kept generic since the payload format
/// is proprietary.
fn decode_fsk50(freq: &[f32], rate: f32, tones: &FskTones, run_start: f32) -> Vec<IsmMessage> {
    // The observed signal is ~110 kHz wide; skip narrow FSK families that
    // the existing decoders already cover.
    if tones.margin < 5_000.0 || rate < 100_000.0 {
        return Vec::new();
    }
    let duration = freq.len() as f32 / rate;
    let transitions = fsk_transitions(freq, rate, tones);
    if transitions.len() < 8 {
        return Vec::new();
    }
    let bits = bits_from_transitions(&transitions, duration, FSK50_BIT_S);

    // Locate the first run of >= 32 alternating bits (0x55 or 0xAA preamble).
    let mut alt = None;
    let mut i = 0usize;
    while i + 32 <= bits.len() {
        if bits[i..i + 32].windows(2).all(|w| w[0] != w[1]) {
            alt = Some(i);
            break;
        }
        i += 1;
    }
    let Some(alt) = alt else {
        return Vec::new();
    };

    // Group from the preamble start, MSB-first.
    let mut bytes = Vec::new();
    let mut pos = alt;
    while pos + 8 <= bits.len() && bytes.len() < 132 {
        let mut v = 0u8;
        for &bit in &bits[pos..pos + 8] {
            v = (v << 1) | bit;
        }
        bytes.push(v);
        pos += 8;
    }

    // Skip the alternating preamble; require at least 4 preamble bytes and
    // 8 payload bytes to avoid accepting random noise runs.
    let preamble_len = bytes
        .iter()
        .take_while(|&&b| b == 0x55 || b == 0xaa)
        .count();
    if preamble_len < 4 || bytes.len() < preamble_len + 8 {
        return Vec::new();
    }
    let payload = &bytes[preamble_len..];
    if payload.len() > 128 {
        return Vec::new();
    }

    let hex = |b: &[u8]| {
        b.iter()
            .map(|x| format!("{x:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let id = hex(&payload[..5.min(payload.len())]).replace(' ', "");
    let header = hex(&payload[..5.min(payload.len())]);
    let tail = hex(&payload[payload.len().saturating_sub(3)..]);
    let mut fields = vec![
        (
            "Preamble".to_owned(),
            format!("{preamble_len} bytes (0x55)"),
        ),
        ("Length".to_owned(), format!("{} bytes", payload.len())),
        ("Header".to_owned(), header),
    ];
    if payload.len() > 5 {
        fields.push(("Counter byte".to_owned(), format!("0x{:02x}", payload[5])));
    }
    fields.push(("Tail".to_owned(), tail));
    fields.push(("Payload".to_owned(), hex(payload)));

    let summary = if payload.len() > 5 {
        format!(
            "50 kbit/s FSK · {} bytes · cnt 0x{:02x}",
            payload.len(),
            payload[5]
        )
    } else {
        format!("50 kbit/s FSK · {} bytes", payload.len())
    };
    vec![IsmMessage {
        time_s: (run_start + alt as f32 * FSK50_BIT_S) as f64,
        protocol: "ISM-864".to_owned(),
        model: "FSK-50k beacon".to_owned(),
        id,
        summary,
        fields,
        raw: payload.to_vec(),
    }]
}

// ---------------------------------------------------------------------------
// Channelised 100 kbit/s 2-FSK frames (870–876 MHz, 200 kHz raster)
// ---------------------------------------------------------------------------

const FSK100_BIT_S: f32 = 10.0e-6;

// ---------------------------------------------------------------------------
// Silver Spring Networks narrowband FHSS mesh (100 kbit/s 2-FSK, inverted
//-payload SFD 0xc94e followed by 3-byte PHR, 8-bit additive LFSR-scrambled
// PSDU and CRC-32/MPEG-2 FCS)
// ---------------------------------------------------------------------------

const SSN_PHR_LEN: usize = 3;
const SSN_FCS_LEN: usize = 4;
const SSN_MAX_PSDU: usize = 2047;
const SSN_MAX_FRAME: usize = SSN_PHR_LEN + SSN_MAX_PSDU + SSN_FCS_LEN;
const FSK100_MAX_BYTES: usize = SSN_MAX_FRAME + 2;

fn crc32_mpeg2_table() -> &'static [u32; 256] {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let mut c = (i as u32) << 24;
            for _ in 0..8 {
                c = if c & 0x8000_0000 != 0 {
                    (c << 1) ^ 0x04c1_1db7
                } else {
                    c << 1
                };
            }
            *slot = c;
        }
        table
    })
}

fn crc32_mpeg2(data: &[u8]) -> u32 {
    let table = crc32_mpeg2_table();
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        let idx = ((crc >> 24) as u8 ^ byte) as usize;
        crc = (crc << 8) ^ table[idx];
    }
    crc
}

/// 8-bit additive scrambler x^8+x^4+x^3+x^2+1 (tap 0x8e), output bit 7,
/// keystream applied MSB-first.  The same operation descrambles.
fn ssn_descramble(buf: &mut [u8], seed: u8) {
    let mut reg = seed;
    for byte in buf.iter_mut() {
        let mut k = 0u8;
        for _ in 0..8 {
            k = (k << 1) | ((reg >> 7) & 1);
            let mut t = reg & 0x8e;
            t ^= t >> 4;
            t ^= t >> 2;
            t ^= t >> 1;
            reg = (reg << 1) | (t & 1);
        }
        *byte ^= k;
    }
}

fn ssn_crc_bit_step(mut v: u32) -> u32 {
    if v & 0x8000_0000 != 0 {
        v = (v << 1) ^ 0x04c1_1db7;
    } else {
        v <<= 1;
    }
    v
}

/// CRC-32 difference caused by flipping each data bit, MSB-first.
fn ssn_crc_deltas(payload_len: usize) -> Vec<u32> {
    let total_bits = payload_len * 8;
    let mut deltas = vec![0u32; total_bits];
    let mut v = 0x8000_0000u32;
    for p in (0..total_bits).rev() {
        v = ssn_crc_bit_step(v);
        deltas[p] = v;
    }
    deltas
}

struct SsnDescramble {
    seed: u8,
    psdu: Vec<u8>,
    fcs: u32,
    repair: Option<String>,
}

fn ssn_try_descramble(scrambled: &[u8], allow_repair: bool) -> Option<SsnDescramble> {
    let plen = scrambled.len().checked_sub(SSN_FCS_LEN)?;
    if plen == 0 || plen > SSN_MAX_PSDU {
        return None;
    }
    let mut work = vec![0u8; scrambled.len()];
    // Exact CRC pass first.
    for seed in 1..=255u8 {
        work.copy_from_slice(scrambled);
        ssn_descramble(&mut work, seed);
        let fcs = u32::from_be_bytes([
            work[plen],
            work[plen + 1],
            work[plen + 2],
            work[plen + 3],
        ]);
        if crc32_mpeg2(&work[..plen]) == fcs {
            return Some(SsnDescramble {
                seed,
                psdu: work[..plen].to_vec(),
                fcs,
                repair: None,
            });
        }
    }
    if !allow_repair {
        return None;
    }
    // Single-bit repair.  An additive scrambler is linear, so flipping one
    // scrambled bit flips the same bit in the descrambled PSDU and the CRC
    // syndrome delta is independent of the seed.
    let deltas = ssn_crc_deltas(plen);
    let mut by_delta = std::collections::HashMap::with_capacity(deltas.len());
    for (p, &d) in deltas.iter().enumerate() {
        by_delta.entry(d).or_insert(p);
    }
    for seed in 1..=255u8 {
        work.copy_from_slice(scrambled);
        ssn_descramble(&mut work, seed);
        let fcs = u32::from_be_bytes([
            work[plen],
            work[plen + 1],
            work[plen + 2],
            work[plen + 3],
        ]);
        let got = crc32_mpeg2(&work[..plen]);
        let mismatch = got ^ fcs;
        if mismatch == 0 {
            continue;
        }
        if let Some(&p) = by_delta.get(&mismatch) {
            let mut psdu = work[..plen].to_vec();
            psdu[p / 8] ^= 1 << (7 - (p % 8));
            if crc32_mpeg2(&psdu) == fcs {
                return Some(SsnDescramble {
                    seed,
                    psdu,
                    fcs,
                    repair: Some(format!("PSDU bit {p}")),
                });
            }
        }
        if mismatch.is_power_of_two() {
            let bit = mismatch.trailing_zeros();
            return Some(SsnDescramble {
                seed,
                psdu: work[..plen].to_vec(),
                fcs: got,
                repair: Some(format!("FCS bit {bit}")),
            });
        }
    }
    None
}

fn ssn_phr_length(phr: &[u8; 3]) -> Option<usize> {
    if phr[1] & 0xf8 != 0 {
        return None;
    }
    let len = (((phr[1] & 0x07) as usize) << 8) | phr[2] as usize;
    (1..=SSN_MAX_PSDU).contains(&len).then_some(len)
}

fn ssn_addr(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .join(":")
}

fn ssn_ipv6_addr(b: &[u8]) -> String {
    let mut s = String::new();
    let mut i = 0;
    while i + 1 < b.len() {
        if i > 0 {
            s.push(':');
        }
        s.push_str(&format!("{:02x}{:02x}", b[i], b[i + 1]));
        i += 2;
    }
    s
}

fn ssn_ip_sum(mut sum: u32, data: &[u8]) -> u32 {
    let mut i = 0;
    while i + 1 < data.len() {
        sum += ((data[i] as u32) << 8) | data[i + 1] as u32;
        i += 2;
    }
    if i < data.len() {
        sum += (data[i] as u32) << 8;
    }
    sum
}

#[derive(Default)]
struct SsnTlvInfo {
    seen_dll2: bool,
    seen_dll4: bool,
    seen_dll9: bool,
    seen_mpdu: bool,
    sequence: Option<String>,
    fet: Option<u16>,
    rssi: Option<i8>,
    cli: Option<String>,
    sync_channel: Option<u8>,
    routes: Option<String>,
    ipv6: Option<String>,
    inner_crc: Option<bool>,
}

fn ssn_parse_routes(buf: &[u8], info: &mut SsnTlvInfo) {
    let mut out = String::new();
    let mut o = 0usize;
    while o + 36 <= buf.len() && buf[o] == 0x21 {
        let count = buf[o + 28] as usize;
        let total = 36 + 8 * count;
        if o + total > buf.len() {
            break;
        }
        let path_cost = ((buf[o + 32] as u16) << 8) | buf[o + 33] as u16;
        let link_cost = ((buf[o + 34] as u16) << 8) | buf[o + 35] as u16;
        if !out.is_empty() {
            out.push_str("; ");
        }
        out.push_str(&format!(
            "hop<={} cost={}/{} egress=",
            buf[o + 1],
            path_cost,
            link_cost
        ));
        for &b in &buf[o + 20..o + 28] {
            out.push_str(&format!("{b:02x}"));
        }
        for n in 0..count {
            out.push_str(" next=");
            let base = o + 36 + 8 * n;
            for &b in &buf[base..base + 8] {
                out.push_str(&format!("{b:02x}"));
            }
        }
        o += total;
    }
    if !out.is_empty() {
        info.routes = Some(out);
    }
}

fn ssn_parse_ipv6(p: &[u8], info: &mut SsnTlvInfo) {
    if p.len() < 40 {
        return;
    }
    let plen = ((p[4] as usize) << 8) | p[5] as usize;
    let next_hdr = p[6];
    if 40 + plen > p.len() {
        return;
    }
    let src = &p[8..24];
    let dst = &p[24..40];
    let body = &p[40..40 + plen];
    let mut out = format!(
        "[{}] -> [{}]",
        ssn_ipv6_addr(src),
        ssn_ipv6_addr(dst)
    );
    if next_hdr == 17 && plen >= 8 {
        let sport = ((body[0] as u16) << 8) | body[1] as u16;
        let dport = ((body[2] as u16) << 8) | body[3] as u16;
        let ulen = ((body[4] as usize) << 8) | body[5] as usize;
        if ulen <= plen {
            let mut sum = 17u32 + ulen as u32;
            sum = ssn_ip_sum(sum, src);
            sum = ssn_ip_sum(sum, dst);
            sum = ssn_ip_sum(sum, &body[..ulen]);
            while sum >> 16 != 0 {
                sum = (sum & 0xffff) + (sum >> 16);
            }
            let cksum_ok = sum & 0xffff == 0xffff;
            out.push_str(&format!(
                " {sport}->{dport} len={ulen} cksum={}",
                if cksum_ok { "ok" } else { "bad" }
            ));
            if dport == 648 && ulen >= 14 {
                let mgmt_len = ((body[12] as u16) << 8) | body[13] as u16;
                out.push_str(&format!(" mgmt_len={mgmt_len}"));
            }
        }
    }
    info.ipv6 = Some(out);
}

fn ssn_parse_mpdu16(v: &[u8], info: &mut SsnTlvInfo) {
    if v.is_empty() {
        return;
    }
    if v[0] == 0x21 {
        ssn_parse_routes(v, info);
        return;
    }
    if v.len() < 4 {
        return;
    }
    let pid = v[0] & 0x0f;
    let addr_cnt = (v[3] & 0x3f) as usize;
    let hdr_len = 4 + 8 * addr_cnt;
    if hdr_len > v.len() {
        return;
    }
    let payload = &v[hdr_len..];
    if pid == 3 {
        ssn_parse_routes(payload, info);
    } else if pid == 6 {
        ssn_parse_ipv6(payload, info);
    }
}

fn ssn_append_tlv(
    psdu: &[u8],
    i: usize,
    out: &mut String,
    mut info: Option<&mut SsnTlvInfo>,
    depth: usize,
) -> Option<(usize, bool, u32)> {
    if i + 2 > psdu.len() {
        return None;
    }
    let h0 = psdu[i];
    let h1 = psdu[i + 1];
    let is_mpdu = h0 & 0x80 != 0;
    let typ = if is_mpdu {
        (h0 >> 3) as u32
    } else {
        ((h0 as u32) << 1) | ((h1 >> 7) as u32)
    };
    let vlen = if is_mpdu {
        (((h0 & 0x07) as usize) << 8) | h1 as usize
    } else {
        (h1 & 0x7f) as usize
    };
    if i + 2 + vlen > psdu.len() {
        return None;
    }
    let val = &psdu[i + 2..i + 2 + vlen];
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(&format!(
        "{}{}/{}",
        if is_mpdu { "M" } else { "D" },
        typ,
        vlen
    ));
    if is_mpdu && typ == 17 && vlen > 0 && depth < 2 {
        let mut nested = String::new();
        let _ = ssn_append_tlv(val, 0, &mut nested, None, depth + 1);
        out.push('{');
        out.push_str(&nested);
        out.push('}');
    }
    if let Some(info) = info.as_deref_mut() {
        if is_mpdu {
            info.seen_mpdu = true;
            if typ == 16 {
                ssn_parse_mpdu16(val, info);
            }
        } else {
            match typ {
                2 => {
                    info.seen_dll2 = true;
                    if vlen == 3 {
                        let raw =
                            ((val[0] as u32) << 16) | ((val[1] as u32) << 8) | val[2] as u32;
                        info.cli = Some(format!(
                            "tx_pri={} tx_time={} rx_pri={} rx_time={}",
                            (raw >> 21) & 0x7,
                            (raw >> 12) & 0x1ff,
                            (raw >> 9) & 0x7,
                            raw & 0x1ff
                        ));
                    }
                }
                4 => {
                    info.seen_dll4 = true;
                    if vlen == 2 {
                        let raw = ((val[0] as u16) << 8) | val[1] as u16;
                        info.sequence = Some(format!(
                            "seq={} frag={} more={} retry={}",
                            raw & 0x3ff,
                            (raw >> 10) & 0xf,
                            (raw >> 14) & 1,
                            (raw >> 15) & 1
                        ));
                    }
                }
                9 => {
                    info.seen_dll9 = true;
                    if vlen == 1 {
                        info.rssi = Some(val[0] as i8);
                    }
                }
                1 => {
                    if vlen == 2 {
                        info.fet = Some(((val[0] as u16) << 8) | val[1] as u16);
                    }
                }
                8 => {
                    if vlen == 5 {
                        info.sync_channel = Some(val[4]);
                    }
                }
                _ => {}
            }
        }
    }
    Some((2 + vlen, !is_mpdu, typ))
}

fn ssn_parse_tlvs(psdu: &[u8], start: usize, info: &mut SsnTlvInfo) -> String {
    let mut out = String::new();
    let mut i = start;
    let mut saw_crc_marker = false;
    while i < psdu.len() {
        let Some((used, is_dll, typ)) = ssn_append_tlv(psdu, i, &mut out, Some(info), 0) else {
            break;
        };
        i += used;
        if is_dll && typ == 6 {
            saw_crc_marker = true;
            continue;
        }
        if is_dll && typ == 5 {
            if i < psdu.len() {
                out.push_str(&format!(" +{}B", psdu.len() - i));
            }
            return out;
        }
    }
    if saw_crc_marker && i + 4 == psdu.len() {
        let want = u32::from_be_bytes([psdu[i], psdu[i + 1], psdu[i + 2], psdu[i + 3]]);
        let got = crc32_mpeg2(&psdu[..i]);
        info.inner_crc = Some(got == want);
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(if got == want { "crc:ok" } else { "crc:bad" });
    } else if i < psdu.len() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&format!("+{}B", psdu.len() - i));
    }
    out
}

fn ssn_channel_label(seed: u8) -> String {
    if seed <= 29 {
        format!(
            "{seed} (0x{seed:02x}, {:.1} MHz)",
            870.2 + seed as f64 * 0.2
        )
    } else {
        format!("{seed} (0x{seed:02x})")
    }
}

fn ssn_decode_frame(canonical: &[u8], time_s: f64, allow_repair: bool) -> Option<IsmMessage> {
    if canonical.len() < SSN_PHR_LEN {
        return None;
    }
    let mut phr = [canonical[0], canonical[1], canonical[2]];
    let mut phr_repair: Option<String> = None;
    let try_phr = |phr: &[u8; 3], canonical: &[u8], allow_repair: bool| {
        let len = ssn_phr_length(phr)?;
        let total = SSN_PHR_LEN + len + SSN_FCS_LEN;
        if canonical.len() < total {
            return None;
        }
        ssn_try_descramble(&canonical[SSN_PHR_LEN..total], allow_repair)
    };
    let mut desc = if let Some(d) = try_phr(&phr, canonical, allow_repair) {
        d
    } else if allow_repair {
        // A single-bit error in the 24-bit PHR changes the length or control
        // fields; repair those before giving up (exact payload CRC only).
        let mut repaired = None;
        for bit in 0..24usize {
            let mut candidate = phr;
            candidate[bit / 8] ^= 1 << (bit % 8);
            if candidate == phr {
                continue;
            }
            if let Some(d) = try_phr(&candidate, canonical, false) {
                phr = candidate;
                phr_repair = Some(format!("PHR bit {bit}"));
                repaired = Some(d);
                break;
            }
        }
        repaired?
    } else {
        return None;
    };
    let length = ssn_phr_length(&phr)?;
    let phr_seed = phr[0];
    let phr_ctrl = phr[1] >> 4;
    let phr_ext = (phr[1] >> 3) & 1;

    let psdu = std::mem::take(&mut desc.psdu);
    let mut psdu_fctrl = 0u8;
    let mut dst: Option<String> = None;
    let mut src_addr: Option<String> = None;
    let mut offset = 0usize;
    if !psdu.is_empty() {
        psdu_fctrl = psdu[0];
        offset = 1;
        if psdu_fctrl & 0x01 != 0 && offset + 8 <= psdu.len() {
            dst = Some(ssn_addr(&psdu[offset..offset + 8]));
            offset += 8;
        }
        if psdu_fctrl & 0x02 != 0 && offset + 8 <= psdu.len() {
            src_addr = Some(ssn_addr(&psdu[offset..offset + 8]));
            offset += 8;
        }
    }
    let mut info = SsnTlvInfo::default();
    let tlv_text = if offset <= psdu.len() {
        ssn_parse_tlvs(&psdu, offset, &mut info)
    } else {
        String::new()
    };
    let link = if psdu_fctrl == 2 {
        "broadcast"
    } else if psdu_fctrl == 3 {
        "poll"
    } else if psdu_fctrl == 1 {
        if info.seen_dll4 || info.seen_mpdu {
            "data"
        } else if info.seen_dll2 {
            "poll_ack"
        } else if info.seen_dll9 {
            "data_ack"
        } else {
            ""
        }
    } else {
        ""
    };
    let repaired = phr_repair.is_some() || desc.repair.is_some();
    let mut tail = tlv_text.clone();
    if let Some(r) = &info.routes {
        tail.push_str(&format!(" | routes {r}"));
    }
    if let Some(ip) = &info.ipv6 {
        tail.push_str(&format!(" | {ip}"));
    }
    if tail.chars().count() > 140 {
        tail = tail.chars().take(139).collect::<String>() + "…";
    }
    let summary = format!(
        "SSN mesh {} · {} B · {}{}",
        if link.is_empty() { "frame" } else { link },
        length,
        tail,
        if repaired { " · repaired" } else { "" }
    );

    let id = src_addr
        .clone()
        .or_else(|| dst.clone())
        .unwrap_or_else(|| format!("{:02x}{:02x}{:02x}", phr[0], phr[1], phr[2]));
    let mut fields = vec![
        ("Channel".to_owned(), ssn_channel_label(phr_seed)),
        ("Length".to_owned(), format!("{length} bytes")),
        (
            "PHR".to_owned(),
            format!("{:02x} {:02x} {:02x}", phr[0], phr[1], phr[2]),
        ),
        (
            "PHR control".to_owned(),
            format!("FCTRL {phr_ctrl}, EXT {phr_ext}"),
        ),
        ("Scrambler seed".to_owned(), format!("0x{:02x}", desc.seed)),
        ("FCS".to_owned(), format!("0x{:08x}", desc.fcs)),
        ("Control".to_owned(), format!("0x{psdu_fctrl:02x}")),
    ];
    if let Some(v) = &dst {
        fields.push(("Destination".to_owned(), v.clone()));
    }
    if let Some(v) = &src_addr {
        fields.push(("Source".to_owned(), v.clone()));
    }
    if !link.is_empty() {
        fields.push(("Link".to_owned(), link.to_owned()));
    }
    if !tlv_text.is_empty() {
        fields.push(("TLVs".to_owned(), tlv_text));
    }
    if let Some(v) = &info.sequence {
        fields.push(("Sequence".to_owned(), v.clone()));
    }
    if let Some(v) = info.fet {
        fields.push(("Epoch tick".to_owned(), v.to_string()));
    }
    if let Some(v) = &info.cli {
        fields.push(("CLI".to_owned(), v.clone()));
    }
    if let Some(v) = &info.sync_channel {
        fields.push(("Sync channel".to_owned(), v.to_string()));
    }
    if let Some(v) = info.rssi {
        fields.push(("RSSI".to_owned(), v.to_string()));
    }
    if let Some(v) = &info.routes {
        fields.push(("Routes".to_owned(), v.clone()));
    }
    if let Some(v) = &info.ipv6 {
        fields.push(("IPv6".to_owned(), v.clone()));
    }
    if let Some(v) = info.inner_crc {
        fields.push((
            "Inner CRC".to_owned(),
            if v { "ok" } else { "bad" }.to_owned(),
        ));
    }
    if let Some(v) = &phr_repair {
        fields.push(("PHR repair".to_owned(), v.clone()));
    }
    if let Some(v) = &desc.repair {
        fields.push(("Repair".to_owned(), v.clone()));
    }
    Some(IsmMessage {
        time_s,
        protocol: "ISM-870".to_owned(),
        model: "SilverSpring-Mesh".to_owned(),
        id,
        summary,
        fields,
        raw: psdu,
    })
}

fn decode_fsk100(freq: &[f32], rate: f32, run_start: f32) -> Vec<IsmMessage> {
    if rate < 200_000.0 || freq.len() < 64 {
        return Vec::new();
    }

    // Tone levels from the 20th/80th percentiles.  These bursts use ~±25 kHz
    // deviation around the channel centre; reject much wider/narrower signals.
    let stride = (freq.len() / 4096).max(1);
    let mut sorted: Vec<f32> = freq.iter().step_by(stride).copied().collect();
    if sorted.len() < 16 {
        return Vec::new();
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let k = (sorted.len() / 5).max(1);
    let lo = sorted[..k].iter().sum::<f32>() / k as f32;
    let hi = sorted[sorted.len() - k..].iter().sum::<f32>() / k as f32;
    let span = hi - lo;
    if !(15_000.0..=100_000.0).contains(&span) {
        return Vec::new();
    }
    let center = 0.5 * (lo + hi);

    let smooth = smooth_centered(freq, ((rate * 2.5e-6).round() as usize).max(1));
    let period = rate as f64 / 100_000.0; // samples per symbol
    const PHASES: usize = 48;
    let mut best_fallback: Option<(f32, Vec<u8>, usize, usize)> = None;
    let mut ssn_candidates: Vec<(f32, Vec<u8>, usize)> = Vec::new();
    for iph in 0..PHASES {
        let phase = iph as f64 / PHASES as f64 * period;
        let mut values = Vec::new();
        let mut n = 0usize;
        loop {
            let c = phase + n as f64 * period;
            if c + period * 0.75 >= (smooth.len() - 1) as f64 {
                break;
            }
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for frac in [0.35f64, 0.45, 0.55, 0.65] {
                let x = c + period * frac;
                let i = x.floor() as usize;
                if i + 1 >= smooth.len() {
                    continue;
                }
                let t = (x - i as f64) as f32;
                sum += smooth[i] * (1.0 - t) + smooth[i + 1] * t;
                cnt += 1;
            }
            if cnt > 0 {
                values.push(sum / cnt as f32);
            }
            n += 1;
        }
        if values.len() < 16 {
            continue;
        }
        let mut hi_sum = 0.0f32;
        let mut hi_n = 0usize;
        let mut lo_sum = 0.0f32;
        let mut lo_n = 0usize;
        for &v in &values {
            if v > center {
                hi_sum += v;
                hi_n += 1;
            } else {
                lo_sum += v;
                lo_n += 1;
            }
        }
        if hi_n < 3 || lo_n < 3 {
            continue;
        }
        let hi_mean = hi_sum / hi_n as f32;
        let lo_mean = lo_sum / lo_n as f32;
        let hi_std = (values
            .iter()
            .filter(|&&v| v > center)
            .map(|&v| (v - hi_mean).powi(2))
            .sum::<f32>()
            / hi_n as f32)
            .sqrt();
        let lo_std = (values
            .iter()
            .filter(|&&v| v <= center)
            .map(|&v| (v - lo_mean).powi(2))
            .sum::<f32>()
            / lo_n as f32)
            .sqrt();
        let sep = (hi_mean - lo_mean).abs() / (hi_std + lo_std + 1e-9);
        if sep < 0.8 {
            continue;
        }

        let bits: Vec<u8> = values.iter().map(|&v| u8::from(v > center)).collect();

        // Locate the long alternating 0x55 preamble near the start of the burst.
        let limit = bits.len().saturating_sub(32).min(160);
        let mut preamble_start = None;
        for i in 0..limit {
            if (0..32).all(|j| bits[i + j] != bits[i + j + 1]) {
                preamble_start = Some(i);
                break;
            }
        }
        let Some(start) = preamble_start else {
            continue;
        };
        let mut end = start + 1;
        while end < bits.len() && bits[end] != bits[end - 1] {
            end += 1;
        }
        let preamble_len = end - start;
        if preamble_len < 32 {
            continue;
        }

        let mut bytes: Vec<u8> = bits[end..]
            .chunks_exact(8)
            .map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | b))
            .collect();
        if bytes.len() < 8 {
            continue;
        }
        bytes.truncate(FSK100_MAX_BYTES);
        // The FSK discriminator polarity can be either sign; canonicalise on the
        // observed sync word (0xc94e, or its complement 0x36b1).
        if bytes[..2] == [0x36, 0xb1] {
            for b in &mut bytes {
                *b ^= 0xff;
            }
        } else if bytes[..2] != [0xc9, 0x4e] {
            continue;
        }

        // Keep the best raw frame as a fallback when no Silver Spring mesh
        // frame validates.  The raw fallback historically capped at 256 B.
        if sep >= 1.8 && best_fallback.as_ref().is_none_or(|b| sep > b.0) {
            let mut fb = bytes.clone();
            fb.truncate(256);
            best_fallback = Some((sep, fb, preamble_len, start));
        }

        // The payload after the sync word is inverted relative to the sync.
        let canonical: Vec<u8> = bytes[2..].iter().map(|&b| b ^ 0xff).collect();
        if !ssn_candidates
            .iter()
            .any(|(_, existing, _)| *existing == canonical)
        {
            ssn_candidates.push((sep, canonical, start));
        }
    }

    // Try hypotheses in descending signal-quality order.  Exact CRC matches
    // are attempted across all distinct hypotheses; the more expensive
    // single-bit repair passes run only on the strongest few.
    ssn_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, canonical, start) in &ssn_candidates {
        let time_s = (run_start + *start as f32 * FSK100_BIT_S) as f64;
        if let Some(msg) = ssn_decode_frame(canonical, time_s, false) {
            return vec![msg];
        }
    }
    for (_, canonical, start) in ssn_candidates.iter().take(4) {
        let time_s = (run_start + *start as f32 * FSK100_BIT_S) as f64;
        if let Some(msg) = ssn_decode_frame(canonical, time_s, true) {
            return vec![msg];
        }
    }
    let Some((_, bytes, preamble_len, start)) = best_fallback else {
        return Vec::new();
    };

    let hex = |b: &[u8]| {
        b.iter()
            .map(|x| format!("{x:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let id = bytes[..5.min(bytes.len())]
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect::<String>();
    let fields = vec![
        (
            "Preamble".to_owned(),
            format!("{preamble_len} alternating bits"),
        ),
        ("Length".to_owned(), format!("{} bytes", bytes.len())),
        ("Sync".to_owned(), "c9 4e".to_owned()),
        ("Payload".to_owned(), hex(&bytes)),
    ];
    let summary = format!("100 kbit/s FSK · {} bytes · sync c94e", bytes.len());
    vec![IsmMessage {
        time_s: (run_start + start as f32 * FSK100_BIT_S) as f64,
        protocol: "ISM-870".to_owned(),
        model: "FSK-100k frame".to_owned(),
        id,
        summary,
        fields,
        raw: bytes,
    }]
}

// ---------------------------------------------------------------------------
// Channelised OOK extraction
// ---------------------------------------------------------------------------
//
// OOK carriers can be 10 dB or more weaker than the broadband channel noise
// measured across a 250 kHz ISM slice.  Detecting pulses on the raw wideband
// envelope therefore misses weak weather sensors and remotes even though the
// signal is clear in the waterfall.  Find narrowband carriers in a short-time
// spectrum, downconvert each one to baseband, low-pass it (cutting the noise
// bandwidth by ~30 dB) and then run the pulse hysteresis detector.

const OOK_SCAN_FFT: usize = 1024;
const OOK_SCAN_MIN_SNR_DB: f32 = 14.0;
const OOK_SCAN_ACTIVE_DB: f32 = 10.0;
const OOK_SCAN_MIN_ACTIVE: u32 = 3;
const OOK_SCAN_MERGE_HZ: f64 = 4_000.0;
const OOK_MAX_CANDIDATES: usize = 8;
const OOK_CHANNEL_CUTOFF_HZ: f64 = 4_000.0;
const OOK_CHANNEL_SMOOTH_S: f64 = 50.0e-6;
/// Narrowband smoothed-magnitude p10 / median ratio for Rayleigh noise.
const OOK_NOISE_P10_RATIO: f32 = 0.52;
const OOK_GATE_HIGH: f32 = 2.8;
const OOK_GATE_LOW: f32 = 1.5;
const OOK_MIN_PULSE_S: f32 = 100.0e-6;

/// Find the strongest narrowband carrier frequencies in a slice using a
/// short-time spectrum.  Frequencies are relative to the slice centre in Hz.
fn ook_carrier_candidates(iq: &[(f32, f32)], sample_rate: f64) -> Vec<f32> {
    let n = OOK_SCAN_FFT;
    if iq.len() < n || !sample_rate.is_finite() || sample_rate < 50_000.0 {
        return Vec::new();
    }
    let hop = n / 2;
    let window: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos() as f32)
        .collect();
    let plan = crate::fft::plan_for(n);
    let mut data = vec![0.0f32; n * 2];
    let mut power = vec![0.0f32; n];
    let mut sorted = vec![0.0f32; n];
    let mut max_snr = vec![0.0f32; n];
    let mut active = vec![0u32; n];
    let mut frames = 0u32;
    let mut start = 0usize;
    while start + n <= iq.len() {
        for i in 0..n {
            data[i * 2] = iq[start + i].0 * window[i];
            data[i * 2 + 1] = iq[start + i].1 * window[i];
        }
        // SAFETY: `data` holds n interleaved complex samples as required by
        // the plan.
        unsafe { plan.fft_raw(data.as_mut_ptr()) };
        for k in 0..n {
            let re = data[k * 2];
            let im = data[k * 2 + 1];
            let p = re * re + im * im;
            power[k] = p;
            sorted[k] = p;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median = (0.5 * (sorted[n / 2 - 1] + sorted[n / 2])).max(1e-20);
        for k in 0..n {
            let snr = 10.0 * (power[k] / median).max(1e-12).log10();
            if snr > max_snr[k] {
                max_snr[k] = snr;
            }
            if snr > OOK_SCAN_ACTIVE_DB {
                active[k] += 1;
            }
        }
        frames += 1;
        start += hop;
    }
    if frames == 0 {
        return Vec::new();
    }
    let bin_hz = sample_rate / n as f64;
    let max_freq = sample_rate * 0.42;
    let mut peaks: Vec<(f32, u32, f64)> = Vec::new();
    for k in 0..n {
        let freq = if k <= n / 2 {
            k as f64 * bin_hz
        } else {
            (k as f64 - n as f64) * bin_hz
        };
        if freq.abs() > max_freq {
            continue;
        }
        if max_snr[k] < OOK_SCAN_MIN_SNR_DB || active[k] < OOK_SCAN_MIN_ACTIVE {
            continue;
        }
        let prev = max_snr[(k + n - 1) % n];
        let next = max_snr[(k + 1) % n];
        if max_snr[k] < prev || max_snr[k] < next {
            continue;
        }
        let score = active[k] as f32 * max_snr[k].min(40.0);
        peaks.push((score, active[k], freq));
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut picked: Vec<f32> = Vec::new();
    for (_, _, freq) in peaks {
        if picked
            .iter()
            .any(|&f: &f32| (f as f64 - freq).abs() <= OOK_SCAN_MERGE_HZ)
        {
            continue;
        }
        picked.push(freq as f32);
        if picked.len() >= OOK_MAX_CANDIDATES {
            break;
        }
    }
    picked
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl Biquad {
    fn lowpass(fs: f64, cutoff_hz: f64, q: f64) -> Self {
        let w0 = std::f64::consts::TAU * (cutoff_hz / fs).clamp(0.001, 0.45);
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos) * 0.5 / a0) as f32,
            b1: ((1.0 - cos) / a0) as f32,
            b2: ((1.0 - cos) * 0.5 / a0) as f32,
            a1: (-2.0 * cos / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
        }
    }

    #[inline]
    fn step(&self, z1: &mut (f32, f32), z2: &mut (f32, f32), x: (f32, f32)) -> (f32, f32) {
        let yr = self.b0 * x.0 + z1.0;
        let yi = self.b0 * x.1 + z1.1;
        z1.0 = self.b1 * x.0 - self.a1 * yr + z2.0;
        z1.1 = self.b1 * x.1 - self.a1 * yi + z2.1;
        z2.0 = self.b2 * x.0 - self.a2 * yr;
        z2.1 = self.b2 * x.1 - self.a2 * yi;
        (yr, yi)
    }
}

/// Downconvert one carrier to baseband, low-pass and pulse-detect it.
/// Returns pulses with times relative to the start of `iq`, and a refined
/// carrier frequency (Hz relative to the slice centre) from the filtered
/// signal's phase rotation.
fn extract_ook_channel(
    iq: &[(f32, f32)],
    sample_rate: f64,
    freq_hz: f32,
) -> (Vec<Pulse>, f32) {
    if iq.len() < 256 || !sample_rate.is_finite() || sample_rate < 50_000.0 {
        return (Vec::new(), freq_hz);
    }
    let decim: usize = if sample_rate >= 200_000.0 {
        4
    } else if sample_rate >= 100_000.0 {
        2
    } else {
        1
    };
    let out_rate = sample_rate / decim as f64;
    let cutoff = OOK_CHANNEL_CUTOFF_HZ.min(sample_rate * 0.15).max(100.0);
    let lp1 = Biquad::lowpass(sample_rate, cutoff, 0.541_196_1);
    let lp2 = Biquad::lowpass(sample_rate, cutoff, 1.306_562_96);
    let mut z1 = (0.0f32, 0.0f32);
    let mut z2 = (0.0f32, 0.0f32);
    let w = -std::f64::consts::TAU * freq_hz as f64 / sample_rate;
    let (sw, cw) = w.sin_cos();
    let (mut pr, mut pi) = (1.0f64, 0.0f64);
    let mut raw_env = Vec::with_capacity(iq.len() / decim + 1);
    for (i, &(ar, ai)) in iq.iter().enumerate() {
        let mr = (ar as f64 * pr - ai as f64 * pi) as f32;
        let mi = (ar as f64 * pi + ai as f64 * pr) as f32;
        let nr = pr * cw - pi * sw;
        pi = pr * sw + pi * cw;
        pr = nr;
        if i & 1023 == 1023 {
            let norm = (pr * pr + pi * pi).sqrt();
            if norm > 0.0 {
                pr /= norm;
                pi /= norm;
            }
        }
        let (yr, yi) = lp1.step(&mut z1, &mut z2, (mr, mi));
        let (zr, zi) = lp2.step(&mut z1, &mut z2, (yr, yi));
        if i % decim == decim - 1 {
            raw_env.push((zr * zr + zi * zi).sqrt());
        }
    }
    if raw_env.is_empty() {
        return (Vec::new(), freq_hz);
    }
    let smooth = ((out_rate * OOK_CHANNEL_SMOOTH_S).round() as usize).max(1);
    let env = smooth_centered(&raw_env, smooth);
    // Robust noise median from the 10th percentile of the smoothed envelope,
    // which stays in the noise gaps even when a burst fills most of the slice.
    let stride = (env.len() / 4097).max(1);
    let mut samples: Vec<f32> = env.iter().step_by(stride).copied().collect();
    if samples.is_empty() {
        return (Vec::new(), freq_hz);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let p10 = samples[((samples.len() * 10) / 100).min(samples.len() - 1)];
    let p99 = samples[((samples.len() * 99) / 100).min(samples.len() - 1)];
    let noise = p10 / OOK_NOISE_P10_RATIO;
    if !noise.is_finite() || noise <= 0.0 {
        return (Vec::new(), freq_hz);
    }
    // Weak signals need the noise-relative gate; strong signals get a
    // signal-relative gate so the filter's low-level ringing tail does not
    // stretch their pulse widths into the next protocol's width bucket.
    let high = (noise * OOK_GATE_HIGH).max(p99 * 0.45);
    let mut low = (noise * OOK_GATE_LOW).max(p99 * 0.30);
    if low >= high {
        low = high * 0.6;
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut active = false;
    let mut run_start = 0usize;
    for (i, &v) in env.iter().enumerate() {
        if !active {
            if v > high {
                active = true;
                run_start = i;
            }
        } else if v < low {
            active = false;
            runs.push((run_start, i));
        }
    }
    if active {
        runs.push((run_start, env.len()));
    }
    let min_samples = ((out_rate * OOK_MIN_PULSE_S as f64).ceil() as usize).max(1);
    runs.retain(|&(s, e)| e.saturating_sub(s) >= min_samples);
    let refined_hz = freq_hz;
    let mut pulses = Vec::with_capacity(runs.len());
    for (idx, &(s, e)) in runs.iter().enumerate() {
        let gap_samples = if idx + 1 < runs.len() {
            runs[idx + 1].0.saturating_sub(e)
        } else {
            env.len().saturating_sub(e)
        };
        pulses.push(Pulse {
            start_s: s as f32 / out_rate as f32,
            width_s: (e - s) as f32 / out_rate as f32,
            gap_s: gap_samples as f32 / out_rate as f32,
        });
    }
    (pulses, refined_hz)
}

/// Estimate the true OOK carrier frequency from the spectrum of the detected
/// pulse bodies.  A channelised candidate can sit on a modulation sideband;
/// the gated pulse train's spectrum peaks at the actual carrier.
fn estimate_ook_carrier(
    iq: &[(f32, f32)],
    sample_rate: f64,
    pulses: &[Pulse],
    candidate_hz: f32,
) -> f32 {
    let Some(first) = pulses.first() else {
        return candidate_hz;
    };
    let rate = sample_rate;
    if !rate.is_finite() || rate <= 0.0 {
        return candidate_hz;
    }
    // Use the first burst cluster (pulses separated by less than 20 ms), capped
    // at 120 ms so a long repeated transmission stays cheap.
    let mut cluster_end = first.start_s + first.width_s;
    let max_span = 0.12f32;
    for p in pulses.iter().skip(1) {
        if p.start_s - cluster_end > 0.020 {
            break;
        }
        cluster_end = cluster_end.max(p.start_s + p.width_s);
        if cluster_end - first.start_s > max_span {
            break;
        }
    }
    let win_start = (first.start_s - 0.002).max(0.0);
    let win_end = (cluster_end + 0.002).min(iq.len() as f32 / rate as f32);
    let start_idx = (win_start as f64 * rate) as usize;
    let end_idx = (win_end as f64 * rate).ceil() as usize;
    let win_len = end_idx.min(iq.len()).saturating_sub(start_idx);
    if win_len < 64 {
        return candidate_hz;
    }
    let nfft = (win_len * 2).next_power_of_two().max(4096).min(1 << 20);
    let plan = crate::fft::plan_for(nfft);
    let mut data = vec![0.0f32; nfft * 2];
    let win_end_sec = (start_idx + win_len) as f32 / rate as f32;
    // Gate the buffer to the detected pulses so gaps and any other signals
    // outside them do not contribute.
    let mut pi = 0usize;
    for i in 0..win_len {
        let t = (start_idx + i) as f32 / rate as f32;
        while pi < pulses.len() && pulses[pi].start_s + pulses[pi].width_s < t {
            pi += 1;
        }
        let inside = pi < pulses.len()
            && t >= pulses[pi].start_s
            && t <= pulses[pi].start_s + pulses[pi].width_s
            && t <= win_end_sec;
        if !inside {
            continue;
        }
        let hann = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / win_len as f64).cos() as f32;
        let (ar, ai) = iq[start_idx + i];
        data[i * 2] = ar * hann;
        data[i * 2 + 1] = ai * hann;
    }
    // SAFETY: `data` holds nfft interleaved complex samples.
    unsafe { plan.fft_raw(data.as_mut_ptr()) };
    let bin_hz = rate / nfft as f64;
    let search = 15_000.0f64;
    let mut best_power = -1.0f64;
    let mut best_freq = candidate_hz as f64;
    for k in 0..nfft {
        let freq = if k <= nfft / 2 {
            k as f64 * bin_hz
        } else {
            (k as f64 - nfft as f64) * bin_hz
        };
        if (freq - candidate_hz as f64).abs() > search {
            continue;
        }
        let re = data[k * 2] as f64;
        let im = data[k * 2 + 1] as f64;
        let p = re * re + im * im;
        if p > best_power {
            best_power = p;
            best_freq = freq;
        }
    }
    if best_power > 0.0 {
        // Parabolic interpolation around the peak for sub-bin accuracy.
        let k = ((best_freq / bin_hz).round() as i64).rem_euclid(nfft as i64) as usize;
        let prev = (k + nfft - 1) % nfft;
        let next = (k + 1) % nfft;
        let pl = (data[prev * 2] as f64).powi(2) + (data[prev * 2 + 1] as f64).powi(2);
        let pc = best_power;
        let pr = (data[next * 2] as f64).powi(2) + (data[next * 2 + 1] as f64).powi(2);
        let denom = pl - 2.0 * pc + pr;
        let delta = if denom.abs() > 1e-20 {
            0.5 * (pl - pr) / denom
        } else {
            0.0
        };
        let freq = best_freq + delta.clamp(-0.5, 0.5) * bin_hz;
        best_freq = if freq > rate / 2.0 {
            freq - rate
        } else if freq < -rate / 2.0 {
            freq + rate
        } else {
            freq
        };
        best_freq as f32
    } else {
        candidate_hz
    }
}

fn reverse8(mut b: u8) -> u8 {
    b = (b & 0xf0) >> 4 | (b & 0x0f) << 4;
    b = (b & 0xcc) >> 2 | (b & 0x33) << 2;
    b = (b & 0xaa) >> 1 | (b & 0x55) << 1;
    b
}

/// OOK Manchester zero-bit slicer (rtl_433 `OOK_PULSE_MANCHESTER_ZEROBIT`):
/// edges are spaced by one `short_s` half-bit; a data bit is emitted at each
/// transition, with the first rising edge treated as a zero bit.
fn manchester_zerobit_rows(pulses: &[Pulse], short_s: f32, reset_s: f32) -> Vec<Bits> {
    let mut rows = Vec::new();
    if pulses.is_empty() {
        return rows;
    }
    let mut bits: Bits = vec![0];
    let mut since = 0.0f32;
    let threshold = short_s * 1.5;
    for (n, p) in pulses.iter().enumerate() {
        if p.width_s + since > threshold {
            bits.push(1);
            since = 0.0;
        } else {
            since += p.width_s;
        }
        if n + 1 == pulses.len() || p.gap_s > reset_s {
            if bits.len() > 1 {
                rows.push(std::mem::take(&mut bits));
            }
            bits = vec![0];
            since = 0.0;
        } else if p.gap_s + since > threshold {
            bits.push(0);
            since = 0.0;
        } else {
            since += p.gap_s;
        }
    }
    if bits.len() > 1 {
        rows.push(bits);
    }
    rows
}

// ---------------------------------------------------------------------------
// Cotech 36-7959 / Sainlogic FT020T weather station (OOK Manchester, 112 bits)
// ---------------------------------------------------------------------------

fn decode_cotech_36_7959(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    let rows = manchester_zerobit_rows(pulses, 500.0e-6, 1_200.0e-6);
    let preamble: Bits = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0];
    let mut out = Vec::new();
    for row in &rows {
        let mut search = 0usize;
        while let Some(pos) = search_bits(row, &preamble, search) {
            search = pos + 1;
            if pos + 12 + 112 > row.len() {
                continue;
            }
            let bits = &row[pos + 12..pos + 12 + 112];
            let b = bytes_from_bits(bits);
            if b.len() < 14 || crc8(&b[..14], 0x31, 0xc0) != 0 {
                continue;
            }
            let id = ((b[0] & 0x0f) << 4) | (b[1] >> 4);
            let battery_low = (b[1] & 0x08) != 0;
            let deg_msb = (b[1] & 0x04) >> 2;
            let gust_msb = (b[1] & 0x02) >> 1;
            let wind_msb = b[1] & 0x01;
            let wind = ((wind_msb as u16) << 8) | b[2] as u16;
            let gust = ((gust_msb as u16) << 8) | b[3] as u16;
            let wind_dir = ((deg_msb as u16) << 8) | b[4] as u16;
            let rain = (((b[5] & 0x0f) as u16) << 8) | b[6] as u16;
            let temp_raw = (((b[7] & 0x0f) as u16) << 8) | b[8] as u16;
            let humidity = b[9];
            let light = ((((b[7] & 0x80) as u16) << 9) | ((b[10] as u16) << 8) | b[11] as u16) as u32;
            let uvi = b[12];
            let temp_f = (temp_raw as f64 - 400.0) * 0.1;
            let light_valid = uvi <= 150;
            let mut fields = vec![
                ("Model".to_owned(), "Cotech-36-7959".to_owned()),
                ("ID".to_owned(), id.to_string()),
                (
                    "Battery".to_owned(),
                    if battery_low { "LOW" } else { "OK" }.to_owned(),
                ),
                ("Temperature".to_owned(), format!("{} F", f(temp_f, 1))),
                ("Humidity".to_owned(), format!("{humidity} %")),
                ("Wind direction".to_owned(), format!("{wind_dir} deg")),
                ("Wind avg speed".to_owned(), format!("{} m/s", f(wind as f64 * 0.1, 1))),
                ("Wind gust".to_owned(), format!("{} m/s", f(gust as f64 * 0.1, 1))),
                ("Rain".to_owned(), format!("{} mm", f(rain as f64 * 0.1, 1))),
            ];
            if light_valid {
                fields.push(("Light".to_owned(), format!("{light} lux")));
                fields.push(("UV index".to_owned(), format!("{}", f(uvi as f64 * 0.1, 1))));
            }
            fields.push(("Integrity".to_owned(), "CRC".to_owned()));
            let summary = format!(
                "id {id} {} F {humidity} % wind {} m/s dir {wind_dir} deg rain {} mm",
                f(temp_f, 1),
                f(wind as f64 * 0.1, 1),
                f(rain as f64 * 0.1, 1)
            );
            let msg = IsmMessage {
                time_s: (window_start + pulses.first().map_or(0.0, |p| p.start_s)) as f64,
                protocol: "Cotech-36-7959".to_owned(),
                model: "Cotech-36-7959".to_owned(),
                id: id.to_string(),
                summary,
                fields,
                raw: b[..14].to_vec(),
            };
            if !out
                .iter()
                .any(|m: &IsmMessage| m.model == msg.model && m.id == msg.id && m.raw == msg.raw)
            {
                out.push(msg);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Inovalley kw9015b / TFA 30.3161 rain and temperature sensor (OOK PPM)
// ---------------------------------------------------------------------------

fn decode_inovalley(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    let mut rows: Vec<(Bits, f32)> = Vec::new();
    let mut cur: Bits = Vec::new();
    let mut cur_start = 0.0f32;
    for p in pulses {
        if cur.is_empty() {
            cur_start = p.start_s;
        }
        let gap_us = p.gap_s * 1.0e6;
        if gap_us > 5_500.0 {
            if !cur.is_empty() {
                rows.push((std::mem::take(&mut cur), cur_start));
            }
        } else if gap_us >= 3_000.0 {
            cur.push(1);
        } else if gap_us >= 1_200.0 {
            cur.push(0);
        } else if !cur.is_empty() {
            // Unexpected short gap; do not merge it into the frame.
            rows.push((std::mem::take(&mut cur), cur_start));
        }
    }
    if !cur.is_empty() {
        rows.push((cur, cur_start));
    }
    let mut out = Vec::new();
    for (bits, start) in &rows {
        if bits.len() < 36 {
            continue;
        }
        let prefix = &bits[..36];
        let repeats = rows
            .iter()
            .filter(|(b, _)| b.len() >= 36 && &b[..36] == prefix)
            .count();
        if repeats < 3 {
            continue;
        }
        let bytes = bytes_from_bits(prefix);
        if bytes.len() < 5 {
            continue;
        }
        let rb: Vec<u8> = bytes.iter().map(|&b| reverse8(b)).collect();
        let checksum = rb[..4]
            .iter()
            .fold(0u8, |acc, &x| acc.wrapping_add((x >> 4) + (x & 0x0f)))
            & 0x0f;
        if checksum != (rb[4] & 0x0f) {
            continue;
        }
        let device = rb[0] & 0x0f;
        let temp_raw = (((rb[2] as u16) << 8) | ((rb[1] & 0xf0) as u16)) as i16;
        let temp_c = (temp_raw >> 4) as f64 * 0.1;
        let rain = (((rb[0] & 0xc0) as u16) << 4)
            | (((rb[1] & 0x06) as u16) << 7)
            | rb[3] as u16;
        if !(-50.0..=70.0).contains(&temp_c) {
            continue;
        }
        let battery_low = (bytes[1] >> 7) != 0;
        let fields = vec![
            ("Model".to_owned(), "Inovalley-kw9015b".to_owned()),
            ("ID".to_owned(), device.to_string()),
            (
                "Battery".to_owned(),
                if battery_low { "LOW" } else { "OK" }.to_owned(),
            ),
            ("Temperature".to_owned(), format!("{} C", f(temp_c, 1))),
            ("Rain count".to_owned(), rain.to_string()),
            (
                "Total rain".to_owned(),
                format!("{} mm", f(rain as f64 * 0.45, 1)),
            ),
            ("Integrity".to_owned(), "CHECKSUM".to_owned()),
        ];
        let summary = format!(
            "id {device} {} C rain {} mm",
            f(temp_c, 1),
            f(rain as f64 * 0.45, 1)
        );
        let msg = IsmMessage {
            time_s: (window_start + *start) as f64,
            protocol: "Inovalley".to_owned(),
            model: "Inovalley-kw9015b".to_owned(),
            id: device.to_string(),
            summary,
            fields,
            raw: bytes[..5].to_vec(),
        };
        if !out
            .iter()
            .any(|m: &IsmMessage| m.model == msg.model && m.id == msg.id && m.raw == msg.raw)
        {
            out.push(msg);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Generic OOK burst reporter
// ---------------------------------------------------------------------------
//
// Fixed-code remotes and unrecognised sensors are often simple OOK pulse
// trains with 1-2 pulse/gap widths.  Report the carrier timing and raw width
// bits so single-frequency keyed signals are visible even without a protocol
// decoder.

fn best_ook_unit_us(durations: &[f32]) -> Option<(f32, f32)> {
    if durations.is_empty() {
        return None;
    }
    let mut best: Option<(f32, f32, f32)> = None; // (within_frac, mean_err, T)
    let mut t = 150.0f32;
    while t <= 1200.0 {
        let mut within = 0usize;
        let mut err_sum = 0.0f32;
        let mut valid = true;
        for &d in durations {
            let ratio = d / t;
            let k = ratio.round();
            if !(1.0..=4.0).contains(&k) {
                valid = false;
                break;
            }
            let err = (ratio - k).abs();
            if err <= 0.30 {
                within += 1;
            }
            err_sum += err;
        }
        if valid {
            let frac = within as f32 / durations.len() as f32;
            let mean = err_sum / durations.len() as f32;
            let better = match best {
                None => true,
                Some((bf, bm, _)) => frac > bf || ((frac - bf).abs() < 1e-6 && mean < bm),
            };
            if better {
                best = Some((frac, mean, t));
            }
        }
        t += 10.0;
    }
    best.map(|(frac, mean, t)| (t, if frac >= 0.85 { mean } else { -1.0 }))
}

// Generic 4b6b (RadioHead / VirtualWire) OOK bursts
// ---------------------------------------------------------------------------

/// 4-bit to 6-bit symbol table used by the RadioHead / VirtualWire OOK
/// libraries (and compatible 433 MHz sensors/remotes).  Each nibble is sent
/// as a 6-bit symbol, least-significant bit first, with exactly three ones.
const OOK_4B6B_SYMBOLS: [u8; 16] = [
    0x0d, 0x0e, 0x13, 0x15, 0x16, 0x19, 0x1a, 0x1c, 0x23, 0x25, 0x26, 0x29, 0x2a, 0x2c, 0x32, 0x34,
];

/// Nominal RadioHead ASK bit rate: 2000 bit/s (500 µs per NRZ bit).
const OOK_4B6B_BIT_S: f32 = 500.0e-6;

/// Decode an OOK burst whose NRZ chip stream is 4-to-6 symbol coded.
///
/// The observed 433 MHz fixed-code remotes send a short alternating preamble
/// of two `0x2a` preamble symbols (12 half-bits), followed by an even number
/// of 4b6b symbols (each decodes to one nibble, high nibble first).
fn decode_ook_4b6b(pulses: &[Pulse], window_start: f32) -> Vec<IsmMessage> {
    // Split into bursts separated by a multi-bit silence.
    let mut frames: Vec<Vec<Pulse>> = Vec::new();
    let mut cur: Vec<Pulse> = Vec::new();
    for &p in pulses {
        cur.push(p);
        if p.gap_s > 0.004 || p.width_s < 50.0e-6 {
            if cur.len() >= 8 {
                frames.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 8 {
        frames.push(cur);
    }

    let mut out = Vec::new();
    for frame in frames {
        // Build the raw NRZ chip stream from the pulse/gap durations.  OOK
        // edge filtering biases pulse widths slightly long and gaps short,
        // so quantise onto the nominal 500 µs bit grid with a generous
        // tolerance rather than fitting exact durations.
        let mut bits: Vec<u8> = Vec::new();
        let mut err_sum = 0.0f32;
        let mut err_count = 0usize;
        let mut valid = true;
        for (i, p) in frame.iter().enumerate() {
            let w = p.width_s;
            let wu = (w / OOK_4B6B_BIT_S).round();
            if !(1.0..=4.0).contains(&wu) {
                valid = false;
                break;
            }
            let wu = wu as usize;
            err_sum += (w - wu as f32 * OOK_4B6B_BIT_S).abs() / OOK_4B6B_BIT_S;
            err_count += 1;
            bits.extend(std::iter::repeat_n(1u8, wu));
            // Only include the intra-frame gap; the final pulse has none.
            if i + 1 < frame.len() && p.gap_s < 0.003 {
                let g = p.gap_s;
                let gu = (g / OOK_4B6B_BIT_S).round();
                if !(1.0..=5.0).contains(&gu) {
                    valid = false;
                    break;
                }
                let gu = gu as usize;
                err_sum += (g - gu as f32 * OOK_4B6B_BIT_S).abs() / OOK_4B6B_BIT_S;
                err_count += 1;
                bits.extend(std::iter::repeat_n(0u8, gu));
            }
        }
        if !valid || err_count == 0 || err_sum / err_count as f32 > 0.3 || bits.len() < 48 {
            continue;
        }

        // Try both slicer polarities and all 6-bit alignments.  A genuine
        // frame has at least two leading `0x2a` (alternating 010101)
        // preamble symbols and every following symbol in the 4b6b table.
        let mut best: Option<(usize, Vec<u8>, usize, usize)> = None; // (preamble, bytes, symbols, used bits)
        // The final bit of the last symbol is often a carrier-off (0) slot
        // indistinguishable from the trailing silence, so pad with 0..5
        // trailing zeros and take the alignment that decodes cleanly.
        for pad in 0..6 {
            let padded: Vec<u8> = bits
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0u8, pad))
                .collect();
            for invert in [false, true] {
                let stream: Vec<u8> = padded
                    .iter()
                    .map(|&b| if invert { b ^ 1 } else { b })
                    .collect();
                for offset in 0..6 {
                    let mut symbols: Vec<u8> = Vec::new();
                    let mut all_valid = true;
                    let mut pos = offset;
                    while pos + 6 <= stream.len() {
                        let mut sym = 0u8;
                        for (j, &bit) in stream[pos..pos + 6].iter().enumerate() {
                            if bit != 0 {
                                sym |= 1 << j; // RadioHead sends symbols LSB first
                            }
                        }
                        if !OOK_4B6B_SYMBOLS.contains(&sym) {
                            all_valid = false;
                            break;
                        }
                        symbols.push(sym);
                        pos += 6;
                    }
                    if !all_valid || symbols.len() < 8 {
                        continue;
                    }
                    let preamble = symbols.iter().take_while(|&&s| s == 0x2a).count();
                    if preamble < 2 {
                        continue;
                    }
                    let payload_syms = &symbols[preamble..];
                    if payload_syms.len() < 8 || payload_syms.len() % 2 != 0 {
                        continue;
                    }
                    let mut bytes = Vec::with_capacity(payload_syms.len() / 2);
                    let mut decode_ok = true;
                    for pair in payload_syms.chunks_exact(2) {
                        let hi = OOK_4B6B_SYMBOLS.iter().position(|&s| s == pair[0]);
                        let lo = OOK_4B6B_SYMBOLS.iter().position(|&s| s == pair[1]);
                        let (Some(hi), Some(lo)) = (hi, lo) else {
                            decode_ok = false;
                            break;
                        };
                        bytes.push(((hi as u8) << 4) | lo as u8);
                    }
                    if !decode_ok || bytes.len() < 4 {
                        continue;
                    }
                    let used = symbols.len() * 6;
                    let better = match &best {
                        None => true,
                        Some((bp, _, bs, _)) => {
                            preamble > *bp || (preamble == *bp && symbols.len() > *bs)
                        }
                    };
                    if better {
                        best = Some((preamble, bytes, symbols.len(), used));
                    }
                }
            }
        }
        let Some((preamble_syms, bytes, symbol_count, used_bits)) = best else {
            continue;
        };
        let start = window_start + frame.first().map(|p| p.start_s).unwrap_or(0.0);
        let end = frame
            .last()
            .map(|p| window_start + p.start_s + p.width_s)
            .unwrap_or(start);
        let _ = used_bits;
        let hex = bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        let code = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let fields = vec![
            (
                "Coding".to_owned(),
                "4b6b (RadioHead/VirtualWire)".to_owned(),
            ),
            ("Bit rate".to_owned(), "2 kbit/s (500 µs bits)".to_owned()),
            (
                "Preamble".to_owned(),
                format!("0x2A ×{preamble_syms} symbols ({} bits)", preamble_syms * 6),
            ),
            (
                "Payload".to_owned(),
                format!("{} bytes · {hex}", bytes.len()),
            ),
            ("Code".to_owned(), format!("0x{code}")),
            ("Symbols".to_owned(), format!("{symbol_count} × 6-bit")),
        ];
        let summary = format!(
            "4b6b OOK · {} bytes · {hex} · {:.0} ms",
            bytes.len(),
            (end - start) * 1000.0
        );
        out.push(IsmMessage {
            time_s: start as f64,
            protocol: "OOK".to_owned(),
            model: "4b6b remote".to_owned(),
            id: code,
            summary,
            fields,
            raw: bytes,
        });
    }
    out
}

fn decode_generic_ook(
    pulses: &[Pulse],
    fsk_intervals: &[(f32, f32)],
    window_start: f32,
) -> Vec<IsmMessage> {
    let mut out = Vec::new();
    let mut frames: Vec<Vec<Pulse>> = Vec::new();
    let mut cur: Vec<Pulse> = Vec::new();
    for &p in pulses {
        cur.push(p);
        if p.gap_s > 0.004 || p.width_s < 50.0e-6 {
            if cur.len() >= 12 {
                frames.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 12 {
        frames.push(cur);
    }
    for frame in frames {
        let durations: Vec<f32> = frame
            .iter()
            .flat_map(|p| {
                let mut v = vec![p.width_s * 1.0e6];
                if p.gap_s * 1.0e6 < 5000.0 {
                    v.push(p.gap_s * 1.0e6);
                }
                v
            })
            .collect();
        let Some((unit_us, mean_err)) = best_ook_unit_us(&durations) else {
            continue;
        };
        if mean_err < 0.0 {
            continue;
        }
        // Drop short glitch pulses that do not fit the unit grid.
        let filtered: Vec<Pulse> = frame
            .iter()
            .copied()
            .filter(|p| {
                let w = p.width_s * 1.0e6;
                w >= unit_us * 0.5 && w <= unit_us * 4.5
            })
            .collect();
        if filtered.len() < 12 {
            continue;
        }
        let start = window_start + filtered[0].start_s;
        let end = filtered
            .last()
            .map_or(start, |p| window_start + p.start_s + p.width_s);
        let duration_ms = (end - start) * 1000.0;
        // Suppress bursts that coincide with an FSK frame elsewhere in the
        // slice (a narrowband filter on an FSK tone can look pulsed).
        if fsk_intervals
            .iter()
            .any(|&(s, e)| start + 0.05 > s && start - 0.05 < e)
        {
            continue;
        }
        let quant: Vec<u8> = filtered
            .iter()
            .map(|p| {
                let k = (p.width_s * 1.0e6 / unit_us).round().clamp(1.0, 4.0) as u8;
                u8::from(k > 1)
            })
            .collect();
        let raw = bytes_from_bits(&quant);
        let bits = quant.len();
        let width_short = filtered
            .iter()
            .filter(|p| p.width_s * 1.0e6 < unit_us * 1.5)
            .count();
        let width_long = filtered.len() - width_short;
        let raw_hex = raw
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        let fields = vec![
            ("Protocol".to_owned(), "OOK (unrecognised)".to_owned()),
            ("Pulses".to_owned(), filtered.len().to_string()),
            (
                "Timing unit".to_owned(),
                format!("{} µs", f(unit_us as f64, 0)),
            ),
            (
                "Pulse widths".to_owned(),
                format!("{width_short} short / {width_long} long"),
            ),
            ("Burst length".to_owned(), format!("{} ms", f(duration_ms as f64, 1))),
            ("Raw width bits".to_owned(), raw_hex),
        ];
        let summary = format!(
            "OOK burst · {} pulses · {:.2} ms unit · {} ms",
            filtered.len(),
            unit_us / 1000.0,
            f(duration_ms as f64, 1)
        );
        let msg = IsmMessage {
            time_s: start as f64,
            protocol: "OOK".to_owned(),
            model: "OOK burst".to_owned(),
            id: format!("{bits} bit"),
            summary,
            fields,
            raw,
        };
        if !out.contains(&msg) {
            out.push(msg);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Decode ISM-band sensor bursts from one channel of complex baseband IQ.
pub fn decode_ism(iq: &[(f32, f32)], sample_rate: f64, cfg: &IsmConfig) -> Vec<IsmMessage> {
    decode_ism_inner(iq, sample_rate, None, cfg)
}

/// Decode ISM-band sensor bursts from IQ centred on `center_hz`, labelling
/// channelised OOK reports with their absolute carrier frequency.
pub fn decode_ism_at(
    iq: &[(f32, f32)],
    sample_rate: f64,
    center_hz: f64,
    cfg: &IsmConfig,
) -> Vec<IsmMessage> {
    decode_ism_inner(iq, sample_rate, Some(center_hz), cfg)
}

fn decode_ism_inner(
    iq: &[(f32, f32)],
    sample_rate: f64,
    center_hz: Option<f64>,
    cfg: &IsmConfig,
) -> Vec<IsmMessage> {
    let Some(feat) = extract_features(iq, sample_rate) else {
        return Vec::new();
    };
    let mut out = Vec::new();

    if cfg.weather || cfg.ook {
        // Channelised OOK: find narrowband carriers, low-pass each to baseband
        // and decode its pulses.  This recovers weak single-frequency OOK
        // sensors that the wideband envelope threshold misses.
        let fsk_intervals: Vec<(f32, f32)> = feat
            .runs
            .iter()
            .filter_map(|&(s, e)| {
                let duration = (e - s) as f32 / feat.rate;
                (0.0025..=2.0).contains(&duration)
                    .then_some((s as f32 / feat.rate, e as f32 / feat.rate))
            })
            .collect();
        for candidate_hz in ook_carrier_candidates(iq, sample_rate) {
            let (pulses, _candidate) = extract_ook_channel(iq, sample_rate, candidate_hz);
            if pulses.len() < 8 {
                continue;
            }
            let mut channel_msgs = Vec::new();
            if cfg.weather {
                channel_msgs.extend(decode_fineoffset_ook(&pulses, 0.0));
                channel_msgs.extend(decode_lacrosse(&pulses, 0.0));
                channel_msgs.extend(decode_nexus(&pulses, 0.0));
                channel_msgs.extend(decode_bresser_3ch(&pulses, 0.0));
                channel_msgs.extend(decode_cotech_36_7959(&pulses, 0.0));
                channel_msgs.extend(decode_inovalley(&pulses, 0.0));
            }
            if cfg.ook && channel_msgs.is_empty() {
                channel_msgs.extend(decode_ook_4b6b(&pulses, 0.0));
            }
            if cfg.ook && channel_msgs.is_empty() {
                channel_msgs.extend(decode_generic_ook(&pulses, &fsk_intervals, 0.0));
            }
            if let Some(center) = center_hz {
                for msg in &mut channel_msgs {
                    let start_idx = pulses
                        .iter()
                        .position(|p| p.start_s as f64 >= msg.time_s - 0.005)
                        .unwrap_or(0);
                    let freq_hz = estimate_ook_carrier(
                        iq,
                        sample_rate,
                        &pulses[start_idx..],
                        candidate_hz,
                    );
                    let carrier = center + freq_hz as f64;
                    msg.fields.insert(
                        0,
                        (
                            "Frequency".to_owned(),
                            format!("{:.4} MHz", carrier / 1.0e6),
                        ),
                    );
                    msg.summary = format!("{:.4} MHz · {}", carrier / 1.0e6, msg.summary);
                }
            }
            out.extend(channel_msgs);
        }
    }
    if cfg.energy || cfg.weather || cfg.tpms {
        // Channelised 100 kbit/s frames (870–876 MHz): independent loop so
        // short 2–3 ms bursts are not dropped by the legacy 2.5 ms floor.
        // Brief envelope dips inside a frame (a few samples when the carrier
        // fade or symbol pattern dips below the hysteresis threshold) are
        // bridged so long frames are not split; inter-frame gaps are ms-scale.
        let max_gap = ((feat.rate as f64 * 1.0e-4).round() as usize).max(1);
        let mut merged_runs: Vec<(usize, usize)> = Vec::new();
        for &(s, e) in &feat.runs {
            if let Some(last) = merged_runs.last_mut()
                && s >= last.1
                && s - last.1 <= max_gap
            {
                last.1 = e;
                continue;
            }
            merged_runs.push((s, e));
        }
        for &(s, e) in &merged_runs {
            let duration = (e - s) as f32 / feat.rate;
            if !(0.0015..=0.5).contains(&duration) {
                continue;
            }
            out.extend(decode_fsk100(
                &feat.freq[s..e],
                feat.rate,
                s as f32 / feat.rate,
            ));
        }
        // FSK bursts: each long envelope run is one carrier burst.
        for &(s, e) in &feat.runs {
            let duration = (e - s) as f32 / feat.rate;
            if duration < 0.0025 || duration > 2.0 {
                continue;
            }
            let run_start = s as f32 / feat.rate;
            let freq = &feat.freq[s..e];
            let Some(tones) = analyze_tones(freq) else {
                continue;
            };
            let transitions = fsk_transitions(freq, feat.rate, &tones);
            if transitions.len() < 3 {
                continue;
            }
            if cfg.energy {
                let bits = bits_from_transitions(&transitions, duration, 250.0e-6);
                out.extend(decode_current_cost(&bits, run_start));
            }
            if cfg.weather {
                let bits = bits_from_transitions(&transitions, duration, 58.0e-6);
                out.extend(decode_fineoffset_fsk(&bits, run_start));
            }
            if cfg.tpms {
                let bits = bits_from_transitions(&transitions, duration, TPMS_BIT_S);
                out.extend(decode_tpms(&bits, run_start));
            }
            // Generic 50 kbit/s frames (preamble-gated, so harmless for other
            // FSK families).
            out.extend(decode_fsk50(freq, feat.rate, &tones, run_start));
        }
    }

    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    // Collapse repeated frames of the same report within one slice.
    let mut unique: Vec<IsmMessage> = Vec::with_capacity(out.len());
    for msg in out {
        if !unique.iter().any(|m| {
            m.protocol == msg.protocol && m.model == msg.model && m.id == msg.id && m.raw == msg.raw
        }) {
            unique.push(msg);
        }
    }
    unique
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    const RATE: f64 = 250_000.0;

    fn add_noise(samples: &mut [(f32, f32)], noise: f32) {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        for s in samples.iter_mut() {
            s.0 += rng.next_f32() * noise;
            s.1 += rng.next_f32() * noise;
        }
    }

    /// Generate OOK segments: each tuple is (start_s, end_s, amplitude).
    fn gen_ook(
        segments: &[(f64, f64, f32)],
        duration_s: f64,
        carrier_hz: f32,
        noise: f32,
    ) -> Vec<(f32, f32)> {
        let n = (duration_s * RATE).ceil() as usize;
        let mut out = vec![(0.0f32, 0.0f32); n];
        for (i, s) in out.iter_mut().enumerate() {
            let t = i as f64 / RATE;
            for &(a, b, amp) in segments {
                if t >= a && t < b {
                    let ph = TAU as f64 * carrier_hz as f64 * t;
                    s.0 = (ph.cos() * amp as f64) as f32;
                    s.1 = (ph.sin() * amp as f64) as f32;
                    break;
                }
            }
        }
        add_noise(&mut out, noise);
        out
    }

    fn gen_fsk(
        bits: &[u8],
        bit_period: f64,
        dev_hz: f64,
        offset_hz: f64,
        tail_s: f64,
        noise: f32,
    ) -> Vec<(f32, f32)> {
        let total = bits.len() as f64 * bit_period + tail_s;
        let n = (total * RATE).ceil() as usize;
        let mut out = Vec::with_capacity(n);
        let mut phase = 0.0f64;
        for i in 0..n {
            let t = i as f64 / RATE;
            let idx = ((t / bit_period).floor() as usize).min(bits.len());
            if idx < bits.len() {
                let f = offset_hz + if bits[idx] != 0 { dev_hz } else { -dev_hz };
                phase += TAU as f64 * f / RATE;
                out.push((phase.cos() as f32, phase.sin() as f32));
            } else {
                out.push((0.0, 0.0));
            }
        }
        add_noise(&mut out, noise);
        out
    }

    fn manchester_encode(data_bits: &[u8]) -> Bits {
        let mut out = Vec::with_capacity(data_bits.len() * 2);
        for &bit in data_bits {
            if bit != 0 {
                out.extend_from_slice(&[0, 1]);
            } else {
                out.extend_from_slice(&[1, 0]);
            }
        }
        out
    }

    #[test]
    fn current_cost_real_world_style_packet() {
        // Meter frame: id 0x0f80, power0 = 206 W.
        let payload = [0x0f, 0x80, 0x80, 0xce, 0x00, 0x00, 0x00, 0x00];
        let classic = &bits_from_bytes(&[0xcc, 0xcc, 0xcc, 0xce, 0x91, 0x5d])[..45];
        let mut bits = vec![0u8; 20];
        bits.extend_from_slice(classic);
        bits.extend_from_slice(&manchester_encode(&bits_from_bytes(&payload)));
        let iq = gen_fsk(&bits, 250.0e-6, 30_000.0, 1_500.0, 0.01, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.protocol, "CurrentCost");
        assert_eq!(m.model, "CurrentCost-TX");
        assert_eq!(m.id, "3968");
        assert!(m.summary.contains("206 W"), "{}", m.summary);
        assert_eq!(m.raw, payload);
    }

    #[test]
    fn current_cost_counter_packet() {
        // Counter frame: id 0x0123, electric counter 12345678.
        let mut payload = [0x41, 0x23, 0x00, 0x02, 0xbc, 0x61, 0x4e, 0x00];
        let _ = &mut payload;
        let classic = &bits_from_bytes(&[0xcc, 0xcc, 0xcc, 0xce, 0x91, 0x5d])[..45];
        let mut bits = classic.to_vec();
        bits.extend_from_slice(&manchester_encode(&bits_from_bytes(&payload)));
        let iq = gen_fsk(&bits, 250.0e-6, 30_000.0, 0.0, 0.01, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        assert_eq!(msgs[0].model, "CurrentCost-Counter");
        assert!(msgs[0].summary.contains("Electric"), "{}", msgs[0].summary);
    }

    fn fineoffset_bytes(fsk: bool) -> [u8; 11] {
        let mut br = [0u8; 11];
        br[0] = 0xff;
        br[1] = 0xa3; // msg type 0xA, id high nibble 3
        if fsk {
            // temp raw 185 = 18.5 C
            br[2] = 0x50;
            br[3] = 0xb9;
        } else {
            // temp raw 585 = 0x249 -> (585 - 400) * 0.1 = 18.5 C
            br[2] = 0x52;
            br[3] = 0x49;
        }
        br[4] = 65;
        br[5] = 10;
        br[6] = 20;
        br[7] = 0;
        br[8] = 12;
        br[9] = 8;
        br[10] = crc8(&br[..10], 0x31, 0xff);
        br
    }

    #[test]
    fn fineoffset_wh1080_ook_packet() {
        let br = fineoffset_bytes(false);
        let bits = bits_from_bytes(&br);
        let mut segments = Vec::new();
        let mut t = 0.0f64;
        for &bit in &bits {
            let width = if bit != 0 { 544.0e-6 } else { 1524.0e-6 };
            segments.push((t, t + width, 1.0f32));
            t += width + 1036.0e-6;
        }
        let iq = gen_ook(&segments, t + 0.01, 2_000.0, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Fineoffset-WHx080");
        assert_eq!(m.id, "53");
        assert!(m.summary.contains("18.5 C"), "{}", m.summary);
        assert!(m.summary.contains("65 %"), "{}", m.summary);
        assert!(m.summary.contains("180 deg"), "{}", m.summary);
        assert!(m.summary.contains("3.6 mm"), "{}", m.summary);
    }

    fn encode_manchester_zerobit(bits: &[u8], half_s: f32) -> Vec<Pulse> {
        // IEEE Manchester (0 -> low/high, 1 -> high/low) with a zero level
        // before and after, encoded as OOK high runs and gaps.
        let mut levels: Vec<u8> = vec![0];
        for &b in bits {
            if b == 0 {
                levels.extend_from_slice(&[0, 1]);
            } else {
                levels.extend_from_slice(&[1, 0]);
            }
        }
        levels.push(0);
        let mut runs: Vec<(u8, usize)> = Vec::new();
        for v in levels {
            match runs.last_mut() {
                Some((lv, n)) if *lv == v => *n += 1,
                _ => runs.push((v, 1)),
            }
        }
        if runs.first().is_some_and(|r| r.0 == 0) {
            runs.remove(0);
        }
        if runs.last().is_some_and(|r| r.0 == 0) {
            runs.pop();
        }
        let mut pulses = Vec::new();
        let mut t = 0.0f32;
        let mut i = 0;
        while i + 1 < runs.len() {
            let width = runs[i].1 as f32 * half_s;
            let gap = runs[i + 1].1 as f32 * half_s;
            pulses.push(Pulse {
                start_s: t,
                width_s: width,
                gap_s: gap,
            });
            t += width + gap;
            i += 2;
        }
        if let Some(last) = pulses.last_mut() {
            last.gap_s = 0.02;
        }
        pulses
    }

    #[test]
    fn cotech_36_7959_decodes_manchester_frame() {
        let raw = [
            0xcd, 0x90, 0x18, 0x21, 0xaf, 0x30, 0x48, 0x83, 0xb1, 0x50, 0xff, 0xfb, 0xfb, 0x47,
        ];
        let mut bits: Vec<u8> = vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0];
        for b in raw {
            bits.extend((0..8).rev().map(|s| (b >> s) & 1));
        }
        bits.push(0);
        let pulses = encode_manchester_zerobit(&bits, 500.0e-6);
        let msgs = decode_cotech_36_7959(&pulses, 0.0);
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Cotech-36-7959");
        assert_eq!(m.id, "217");
        assert!(m.summary.contains("54.5 F"), "{}", m.summary);
        assert!(m.summary.contains("80 %"), "{}", m.summary);
        assert!(m.summary.contains("2.4 m/s"), "{}", m.summary);
        assert!(m.summary.contains("7.2 mm"), "{}", m.summary);
    }

    #[test]
    fn inovalley_kw9015b_ppm_frame_decodes() {
        let raw = [0xb4u8, 0x0b, 0xe0, 0x77, 0xf0];
        let bits = bits_from_bytes(&raw);
        let mut pulses = Vec::new();
        let mut t = 0.0f32;
        for _ in 0..4 {
            for &bit in &bits[..36] {
                let gap = if bit != 0 { 4000.0e-6 } else { 2000.0e-6 };
                pulses.push(Pulse {
                    start_s: t,
                    width_s: 500.0e-6,
                    gap_s: gap,
                });
                t += 500.0e-6 + gap;
            }
            // Trailing pulse whose long gap ends the row.
            pulses.push(Pulse {
                start_s: t,
                width_s: 500.0e-6,
                gap_s: 9000.0e-6,
            });
            t += 500.0e-6 + 9000.0e-6;
        }
        let msgs = decode_inovalley(&pulses, 0.0);
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Inovalley-kw9015b");
        assert_eq!(m.id, "13");
        assert!(m.summary.contains("12.5 C"), "{}", m.summary);
        assert!(m.summary.contains("107.1 mm"), "{}", m.summary);
    }

    #[test]
    fn generic_ook_reports_clean_pulse_burst() {
        let mut pulses = Vec::new();
        let mut t = 0.0f32;
        let widths = [500.0e-6f32, 1000.0e-6, 500.0e-6, 500.0e-6, 1000.0e-6, 500.0e-6];
        for (i, &w) in widths.iter().cycle().take(24).enumerate() {
            let gap = if i % 3 == 0 { 1000.0e-6 } else { 500.0e-6 };
            pulses.push(Pulse {
                start_s: t,
                width_s: w,
                gap_s: gap,
            });
            t += w + gap;
        }
        if let Some(last) = pulses.last_mut() {
            last.gap_s = 0.02;
        }
        let msgs = decode_generic_ook(&pulses, &[], 0.0);
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        assert_eq!(msgs[0].protocol, "OOK");
        assert!(msgs[0].summary.contains("OOK burst"), "{}", msgs[0].summary);
        assert!(msgs[0].summary.contains("ms unit"), "{}", msgs[0].summary);
    }

    #[test]
    fn decodes_4b6b_ook_remote_burst() {
        // Quantised high/gap runs (units of 500 us) of the 27-pulse burst at
        // 433.9073 MHz: six alternating preamble bits, a long sync, then
        // 4b6b-coded symbols carrying a 5-byte fixed code.
        let runs: &[(u8, u8)] = &[
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (2, 3),
            (2, 1),
            (1, 2),
            (1, 1),
            (1, 1),
            (2, 1),
            (1, 2),
            (1, 1),
            (2, 2),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (2, 2),
            (1, 1),
            (2, 2),
            (2, 2),
            (2, 2),
            (2, 0),
        ];
        // Emulate the channel-filter edge bias: highs read ~40 us long and
        // gaps ~30 us short.
        let mut pulses = Vec::new();
        let mut t = 0.0f32;
        for (i, &(w, g)) in runs.iter().enumerate() {
            let width = w as f32 * 500.0e-6 + 40.0e-6;
            let gap = if i + 1 == runs.len() {
                0.02
            } else {
                g as f32 * 500.0e-6 - 30.0e-6
            };
            pulses.push(Pulse {
                start_s: t,
                width_s: width,
                gap_s: gap,
            });
            t += width + gap;
        }
        let msgs = decode_ook_4b6b(&pulses, 0.0);
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        assert_eq!(msgs[0].protocol, "OOK");
        assert_eq!(msgs[0].model, "4b6b remote");
        assert_eq!(msgs[0].raw, vec![0x76, 0x94, 0x43, 0x99, 0x5a]);
        assert!(msgs[0].summary.contains("4b6b OOK"), "{}", msgs[0].summary);
        assert!(
            msgs[0].summary.contains("76 94 43 99 5a"),
            "{}",
            msgs[0].summary
        );
    }

    #[test]
    fn channelised_ook_recovers_weak_nexus_signal() {
        let b = [0x42u8, 0x80, 0xd5, 0xf3, 0x70];
        let full = bits_from_bytes(&b);
        let bits36 = &full[..36];
        let mut segments = Vec::new();
        let mut t = 0.0f64;
        for _ in 0..4 {
            for &bit in bits36 {
                segments.push((t, t + 500.0e-6, 0.25f32));
                t += 500.0e-6 + if bit != 0 { 2000.0e-6 } else { 1000.0e-6 };
            }
            segments.push((t, t + 500.0e-6, 0.25f32));
            t += 500.0e-6 + 4000.0e-6;
        }
        // Offset carrier + weak level relative to broadband noise: the
        // legacy wideband envelope gate misses this.
        let iq = gen_ook(&segments, t + 0.01, 25_000.0, 0.3);
        let msgs = decode_ism_at(&iq, RATE, 433_920_000.0, &IsmConfig::default());
        let nexus = msgs
            .iter()
            .find(|m| m.model == "Nexus-TH")
            .unwrap_or_else(|| panic!("weak Nexus not decoded: {msgs:?}"));
        assert!(nexus.summary.contains("433.9450 MHz"), "{}", nexus.summary);
        assert!(nexus.summary.contains("21.3 C"), "{}", nexus.summary);
    }

    #[test]
    fn fineoffset_wh1080_fsk_packet() {
        let br = fineoffset_bytes(true);
        let mut bits = bits_from_bytes(&[0xaa, 0x2d, 0xd4]);
        bits.extend_from_slice(&bits_from_bytes(&br[1..11]));
        let iq = gen_fsk(&bits, 58.0e-6, 12_000.0, -2_000.0, 0.01, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Fineoffset-WHx080");
        assert!(m.summary.contains("18.5 C"), "{}", m.summary);
        assert!(m.summary.contains("53"), "{}", m.summary);
    }

    #[test]
    fn lacrosse_tx_temperature_packet() {
        // Nibbles: 0, A, type 0, id 26 (0x1A), value 58.5 (8.5 C), repeat,
        // checksum.  sensor_id = (n3 << 3) | (n4 >> 1).
        let n3 = 0x3u8;
        let n4_base = 0x4u8;
        let mut nibbles = [0u8, 0x0a, 0x00, n3, n4_base, 0x5, 0x8, 0x5, 0x5, 0x8, 0];
        let mut parity = 0u8;
        for &n in &nibbles[5..8] {
            parity += n.count_ones() as u8;
        }
        nibbles[4] = n4_base | (parity & 1);
        nibbles[10] = nibbles[..10].iter().fold(0u8, |a, &b| a.wrapping_add(b)) & 0x0f;
        let mut bits = Vec::new();
        for &n in &nibbles {
            for shift in (0..4).rev() {
                bits.push((n >> shift) & 1);
            }
        }
        let mut segments = Vec::new();
        let mut t = 0.0f64;
        for &bit in &bits {
            let width = if bit != 0 { 550.0e-6 } else { 1400.0e-6 };
            segments.push((t, t + width, 1.0f32));
            t += width + 1000.0e-6;
        }
        let iq = gen_ook(&segments, t + 0.02, 0.0, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "LaCrosse-TX");
        assert!(m.summary.contains("8.5 C"), "{}", m.summary);
        let sensor_id = ((nibbles[3] << 3) | (nibbles[4] >> 1)) as u32;
        assert_eq!(m.id, sensor_id.to_string());
    }

    #[test]
    fn nexus_temperature_humidity_packet() {
        let b = [0x42u8, 0x80, 0xd5, 0xf3, 0x70];
        let full = bits_from_bytes(&b);
        let bits36 = &full[..36];
        let mut segments = Vec::new();
        let mut t = 0.0f64;
        for _ in 0..3 {
            for &bit in bits36 {
                segments.push((t, t + 500.0e-6, 1.0f32));
                t += 500.0e-6 + if bit != 0 { 2000.0e-6 } else { 1000.0e-6 };
            }
            // Trailing pulse whose gap is the sync break.
            segments.push((t, t + 500.0e-6, 1.0f32));
            t += 500.0e-6 + 4000.0e-6;
        }
        let iq = gen_ook(&segments, t + 0.01, 0.0, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Nexus-TH");
        assert!(m.summary.contains("21.3 C"), "{}", m.summary);
        assert!(m.summary.contains("55 %"), "{}", m.summary);
    }

    #[test]
    fn bresser_3ch_packet() {
        // Field bytes after the callback's inversion.
        let mut d = [0u8; 5];
        d[0] = 0x42;
        d[1] = 0x20 | 0x00 | 0x06; // channel 2, battery OK, temp high nibble 6
        d[2] = 0x2c; // temp raw 0x62c = 1580 -> 68.0 F
        d[3] = 55;
        d[4] = d[0]
            .wrapping_add(d[1])
            .wrapping_add(d[2])
            .wrapping_add(d[3]);
        let raw_bytes: Vec<u8> = d.iter().map(|b| !*b).collect();
        let bits = bits_from_bytes(&raw_bytes);
        let mut segments = Vec::new();
        let mut t = 0.0f64;
        for _ in 0..3 {
            // Sync pulse.
            segments.push((t, t + 750.0e-6, 1.0f32));
            t += 750.0e-6 + 750.0e-6;
            for &bit in &bits {
                let (width, gap) = if bit != 0 {
                    (250.0e-6, 500.0e-6)
                } else {
                    (500.0e-6, 250.0e-6)
                };
                segments.push((t, t + width, 1.0f32));
                t += width + gap;
            }
        }
        let iq = gen_ook(&segments, t + 0.01, 0.0, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Bresser-3CH");
        assert!(m.summary.contains("68.0 F"), "{}", m.summary);
        assert!(m.summary.contains("55 %"), "{}", m.summary);
    }

    fn tpms_fsk_iq(bits: &[u8]) -> Vec<(f32, f32)> {
        gen_fsk(bits, 52.0e-6, 12_000.0, 2_000.0, 0.01, 0.02)
    }

    #[test]
    fn tpms_citroen_packet() {
        let mut b = [0u8; 10];
        b[0] = 0x00;
        b[1..5].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        b[5] = 0xc3;
        b[6] = 30; // 40.9 kPa
        b[7] = 70; // 20 C
        b[8] = 1;
        b[9] = b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[5] ^ b[6] ^ b[7] ^ b[8];
        let mut bits = bits_from_bytes(&[0xaa, 0xa9]);
        bits.extend_from_slice(&manchester_encode(&bits_from_bytes(&b)));
        bits.extend_from_slice(&[0u8; 24]);
        let msgs = decode_ism(&tpms_fsk_iq(&bits), RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Citroen");
        assert_eq!(m.id, "12345678");
        assert!(m.summary.contains("41 kPa"), "{}", m.summary);
        assert!(m.summary.contains("20 C"), "{}", m.summary);
    }

    #[test]
    fn tpms_ford_packet() {
        let mut b = [0u8; 8];
        b[0..4].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        b[4] = 120; // 30 PSI
        b[5] = 56 + 20; // 20 C
        b[6] = 0x44; // moving
        b[7] = b[..7].iter().fold(0u8, |a, &x| a.wrapping_add(x));
        let mut bits = bits_from_bytes(&[0xaa, 0xa9]);
        bits.extend_from_slice(&manchester_encode(&bits_from_bytes(&b)));
        bits.extend_from_slice(&[0u8; 24]);
        let msgs = decode_ism(&tpms_fsk_iq(&bits), RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Ford");
        assert!(m.summary.contains("30.0 PSI"), "{}", m.summary);
        assert!(m.summary.contains("20 C"), "{}", m.summary);
    }

    #[test]
    fn tpms_renault_packet() {
        let mut b = [0u8; 9];
        let flags = 0x33u8;
        let pressure_raw: u16 = 300; // 225 kPa
        b[0] = (flags << 2) | ((pressure_raw >> 8) as u8 & 0x03);
        b[1] = pressure_raw as u8;
        b[2] = 30 + 20; // 20 C
        b[3] = 0x21;
        b[4] = 0x43;
        b[5] = 0x65;
        b[6] = 0xff;
        b[7] = 0xff;
        b[8] = crc8(&b[..8], 0x07, 0x00);
        let mut bits = bits_from_bytes(&[0xaa, 0xa9]);
        bits.extend_from_slice(&manchester_encode(&bits_from_bytes(&b)));
        bits.extend_from_slice(&[0u8; 24]);
        let msgs = decode_ism(&tpms_fsk_iq(&bits), RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Renault");
        assert_eq!(m.id, "654321");
        assert!(m.summary.contains("225.0 kPa"), "{}", m.summary);
        assert!(m.summary.contains("20 C"), "{}", m.summary);
    }

    #[test]
    fn noise_only_produces_nothing() {
        let mut iq = vec![(0.0f32, 0.0f32); (0.25 * RATE) as usize];
        add_noise(&mut iq, 0.1);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert!(msgs.is_empty(), "noise produced {msgs:?}");
    }

    #[test]
    fn tpms_toyota_packet() {
        // Raw 52 µs FSK bitstream recovered from an off-air Toyota TPMS
        // capture (differential Manchester, id fb0a43e7).
        let bitstr = "0101010100111100110011001011001010101011010010101101010101001100110010101100110011010010110011001011010101001011010101010101010100101101010101010010110100101011";
        let mut bits: Bits = bitstr.bytes().map(|b| b - b'0').collect();
        bits.extend_from_slice(&[0u8; 24]);
        let msgs = decode_ism(&tpms_fsk_iq(&bits), RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "Toyota");
        assert_eq!(m.id, "fb0a43e7");
        assert!(m.summary.contains("36.75 PSI"), "{}", m.summary);
        assert!(m.summary.contains("29 C"), "{}", m.summary);
    }

    #[test]
    fn fsk50_beacon_frame() {
        // Captured 864.3 MHz beacon layout: 4-byte 0x55 preamble followed by
        // a 19-byte payload (observed counter byte 0x7c in this frame).
        let mut frame = vec![0x55u8; 4];
        let payload = [
            0x33, 0x2c, 0xad, 0x4c, 0x87, 0x7c, 0x54, 0x21, 0x50, 0xac, 0xa5, 0x45, 0x81, 0x80,
            0x80, 0x07, 0xad, 0x31, 0x34,
        ];
        frame.extend_from_slice(&payload);
        let bits = bits_from_bytes(&frame);
        let iq = gen_fsk(&bits, 20.0e-6, 55_000.0, 8_000.0, 0.01, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.protocol, "ISM-864");
        assert_eq!(m.model, "FSK-50k beacon");
        assert_eq!(m.id, "332cad4c87");
        assert_eq!(m.raw, payload);
        assert!(m.summary.contains("19 bytes"), "{}", m.summary);
        assert!(m.summary.contains("0x7c"), "{}", m.summary);
    }


    fn ssn_onair(phr: [u8; 3], psdu: &[u8], scrambler_seed: u8) -> Vec<u8> {
        let mut canonical = phr.to_vec();
        let mut body = psdu.to_vec();
        body.extend_from_slice(&crc32_mpeg2(psdu).to_be_bytes());
        ssn_descramble(&mut body, scrambler_seed);
        canonical.extend_from_slice(&body);
        let mut frame = vec![0x55u8; 8];
        frame.extend_from_slice(&[0xc9, 0x4e]);
        frame.extend(canonical.iter().map(|b| b ^ 0xff));
        frame
    }

    fn ssn_canonical(phr: [u8; 3], psdu: &[u8], scrambler_seed: u8) -> Vec<u8> {
        let mut canonical = phr.to_vec();
        let mut body = psdu.to_vec();
        body.extend_from_slice(&crc32_mpeg2(psdu).to_be_bytes());
        ssn_descramble(&mut body, scrambler_seed);
        canonical.extend_from_slice(&body);
        canonical
    }

    fn ssn_poll_psdu() -> Vec<u8> {
        vec![
            0x03, 0x00, 0x13, 0x50, 0x05, 0x01, 0x75, 0x99, 0x39, 0x00, 0x13, 0x50, 0x05, 0x01,
            0x83, 0xe8, 0xf2, 0x01, 0x03, 0x10, 0x52, 0xff,
        ]
    }

    #[test]
    fn fsk100_silver_spring_poll_frame_decodes() {
        let psdu = ssn_poll_psdu();
        let frame = ssn_onair([0x08, 0x00, 0x16], &psdu, 0x0a);
        let bits = bits_from_bytes(&frame);
        let iq = gen_fsk(&bits, 10.0e-6, 25_000.0, 5_000.0, 0.01, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.protocol, "ISM-870");
        assert_eq!(m.model, "SilverSpring-Mesh");
        assert_eq!(m.id, "00:13:50:05:01:83:e8:f2");
        assert_eq!(m.raw, psdu);
        assert!(m.summary.contains("SSN mesh poll"), "{}", m.summary);
        assert!(m.summary.contains("22 B"), "{}", m.summary);
        assert!(m.summary.contains("D2/3"), "{}", m.summary);
        let field = |name: &str| {
            m.fields
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(field("Channel"), Some("8 (0x08, 871.8 MHz)"));
        assert_eq!(field("PHR"), Some("08 00 16"));
        assert_eq!(field("Scrambler seed"), Some("0x0a"));
        assert_eq!(field("Destination"), Some("00:13:50:05:01:75:99:39"));
        assert_eq!(field("Source"), Some("00:13:50:05:01:83:e8:f2"));
        assert_eq!(field("Link"), Some("poll"));
        assert_eq!(field("TLVs"), Some("D2/3"));
        assert_eq!(
            field("CLI"),
            Some("tx_pri=0 tx_time=261 rx_pri=1 rx_time=255")
        );
    }

    #[test]
    fn fsk100_silver_spring_long_frame_over_256_bytes_decodes() {
        let mut psdu = vec![0xffu8; 300];
        psdu[0] = 0x02;
        psdu[1..9].copy_from_slice(&[0x00, 0x13, 0x50, 0x05, 0x01, 0xaa, 0xbb, 0xcc]);
        let len = psdu.len();
        let phr = [0x08, ((len >> 8) & 0x07) as u8, (len & 0xff) as u8];
        let frame = ssn_onair(phr, &psdu, 0x0a);
        let bits = bits_from_bytes(&frame);
        let iq = gen_fsk(&bits, 10.0e-6, 25_000.0, 5_000.0, 0.01, 0.01);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "SilverSpring-Mesh");
        assert_eq!(m.raw, psdu);
        assert!(m.summary.contains("300 B"), "{}", m.summary);
    }

    #[test]
    fn fsk100_silver_spring_repairs_single_phr_and_psdu_bits() {
        let psdu = ssn_poll_psdu();
        // PHR byte 2 bit 4 flipped: length 0x16 becomes 0x06.
        let mut phr_frame = ssn_onair([0x08, 0x00, 0x16], &psdu, 0x0a);
        phr_frame[12] ^= 0x10;
        let bits = bits_from_bytes(&phr_frame);
        let iq = gen_fsk(&bits, 10.0e-6, 25_000.0, 5_000.0, 0.01, 0.01);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "SilverSpring-Mesh");
        assert_eq!(m.raw, psdu);
        assert!(
            m.fields
                .iter()
                .any(|(k, v)| k == "PHR repair" && v.starts_with("PHR bit")),
            "{:?}",
            m.fields
        );
        assert!(m.summary.contains("repaired"), "{}", m.summary);

        // One bit flipped in the scrambled PSDU (source EUI byte).
        let mut psdu_frame = ssn_onair([0x08, 0x00, 0x16], &psdu, 0x0a);
        psdu_frame[8 + 2 + 3 + 10] ^= 0x01;
        let bits = bits_from_bytes(&psdu_frame);
        let iq = gen_fsk(&bits, 10.0e-6, 25_000.0, 5_000.0, 0.01, 0.01);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.model, "SilverSpring-Mesh");
        assert_eq!(m.raw, psdu);
        assert_eq!(m.id, "00:13:50:05:01:83:e8:f2");
        assert!(
            m.fields
                .iter()
                .any(|(k, v)| k == "Repair" && v.starts_with("PSDU bit")),
            "{:?}",
            m.fields
        );
    }

    #[test]
    fn silver_spring_tlv_fields_parse() {
        let mut psdu = vec![0x02];
        psdu.extend_from_slice(&[0x00, 0x13, 0x50, 0x05, 0x01, 0xaa, 0xbb, 0xcc]);
        // DLL type 2 len 3 (CLI), type 4 len 2 (sequence), type 9 len 1
        // (RSSI), type 1 len 2 (epoch tick), type 8 len 5 (sync channel).
        psdu.extend_from_slice(&[0x01, 0x03, 0x12, 0x34, 0x56]);
        psdu.extend_from_slice(&[0x02, 0x02, 0x12, 0x34]);
        psdu.extend_from_slice(&[0x04, 0x81, 0x9c]);
        psdu.extend_from_slice(&[0x00, 0x82, 0x12, 0x34]);
        psdu.extend_from_slice(&[0x04, 0x05, 0x01, 0x02, 0x03, 0x04, 0x05]);
        let len = psdu.len();
        let phr = [0x08, 0x00, len as u8];
        let canonical = ssn_canonical(phr, &psdu, 0x0a);
        let m = ssn_decode_frame(&canonical, 0.0, false).expect("decodes");
        let field = |name: &str| {
            m.fields
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(m.model, "SilverSpring-Mesh");
        assert_eq!(field("Link"), Some("broadcast"));
        assert_eq!(field("TLVs"), Some("D2/3 D4/2 D9/1 D1/2 D8/5"));
        assert_eq!(
            field("Sequence"),
            Some("seq=564 frag=4 more=0 retry=0")
        );
        assert_eq!(field("RSSI"), Some("-100"));
        assert_eq!(field("Epoch tick"), Some("4660"));
        assert_eq!(field("Sync channel"), Some("5"));
        assert_eq!(
            field("CLI"),
            Some("tx_pri=0 tx_time=291 rx_pri=2 rx_time=86")
        );
    }

    #[test]
    fn silver_spring_route_and_ipv6_mpdu_parse() {
        let mut psdu = vec![0x02];
        psdu.extend_from_slice(&[0x00, 0x13, 0x50, 0x05, 0x01, 0xaa, 0xbb, 0xcc]);

        // MPDU type 16 route advertisement object (count 0, 36 bytes).
        let mut route = vec![0u8; 36];
        route[0] = 0x21;
        route[1] = 2;
        route[20..28].copy_from_slice(&[0x00, 0x13, 0x50, 0xff, 0xfe, 0x71, 0x17, 0x59]);
        route[32] = 0;
        route[33] = 5;
        route[34] = 0;
        route[35] = 7;
        psdu.push(0x80); // MPDU type 16, vlen high
        psdu.push(route.len() as u8);
        psdu.extend_from_slice(&route);

        // MPDU type 16 network header (pid 6) + IPv6/UDP to port 648.
        let mut ipv6 = vec![0u8; 40];
        ipv6[4] = 0;
        ipv6[5] = 14;
        ipv6[6] = 17; // UDP
        ipv6[7] = 64;
        ipv6[8..24].copy_from_slice(&[
            0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        ]);
        ipv6[24..40].copy_from_slice(&[
            0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
        ]);
        let mut udp = vec![0u8; 14];
        udp[0..2].copy_from_slice(&1234u16.to_be_bytes());
        udp[2..4].copy_from_slice(&648u16.to_be_bytes());
        udp[4..6].copy_from_slice(&14u16.to_be_bytes());
        udp[12] = 0x12;
        udp[13] = 0x34;
        let mut sum = 17u32 + 14;
        sum = ssn_ip_sum(sum, &ipv6[8..24]);
        sum = ssn_ip_sum(sum, &ipv6[24..40]);
        sum = ssn_ip_sum(sum, &udp);
        while sum >> 16 != 0 {
            sum = (sum & 0xffff) + (sum >> 16);
        }
        let cksum = !(sum as u16);
        udp[6..8].copy_from_slice(&cksum.to_be_bytes());
        let mut net = vec![0x06, 0x00, 0x00, 0x00];
        net.extend_from_slice(&ipv6);
        net.extend_from_slice(&udp);
        psdu.push(0x80);
        psdu.push(net.len() as u8);
        psdu.extend_from_slice(&net);

        let len = psdu.len();
        let canonical = ssn_canonical([0x08, 0x00, len as u8], &psdu, 0x0a);
        let m = ssn_decode_frame(&canonical, 0.0, false).expect("decodes");
        let field = |name: &str| {
            m.fields
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(
            field("Routes"),
            Some("hop<=2 cost=5/7 egress=001350fffe711759")
        );
        let ip = field("IPv6").expect("IPv6 field");
        assert!(
            ip.contains("[2001:0db8:0000:0000:0000:0000:0000:0001] -> [2001:0db8:0000:0000:0000:0000:0000:0002]"),
            "{ip}"
        );
        assert!(
            ip.contains("1234->648 len=14 cksum=ok mgmt_len=4660"),
            "{ip}"
        );
        assert!(m.summary.contains("routes hop<=2"), "{}", m.summary);
    }

    #[test]
    fn fsk100_channelised_frame() {
        let mut frame = vec![0x55u8; 8];
        frame.extend_from_slice(&[
            0xc9, 0x4e, 0xf3, 0xff, 0xe9, 0xf3, 0x0d, 0xf8, 0x55, 0x54, 0xf2, 0xc2, 0xaf,
            0x76, 0x32, 0x30, 0x06, 0xbe, 0x4a, 0x1c,
        ]);
        let bits = bits_from_bytes(&frame);
        let iq = gen_fsk(&bits, 10.0e-6, 25_000.0, 5_000.0, 0.01, 0.02);
        let msgs = decode_ism(&iq, RATE, &IsmConfig::default());
        assert_eq!(msgs.len(), 1, "got {msgs:?}");
        let m = &msgs[0];
        assert_eq!(m.protocol, "ISM-870");
        assert_eq!(m.model, "FSK-100k frame");
        assert_eq!(&m.raw[..8], &[0xc9, 0x4e, 0xf3, 0xff, 0xe9, 0xf3, 0x0d, 0xf8]);
        assert!(m.summary.contains("20 bytes"), "{}", m.summary);
    }


}
