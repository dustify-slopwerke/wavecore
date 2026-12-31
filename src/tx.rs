//! AX.25 transmit-side helpers shared by the offline and live transmitters.
//!
//! Everything here is transport-independent: call-sign parsing, frame
//! construction helpers and the conversion of AX.25 bytes plus transmitter
//! timing into Bell 202 AFSK samples.  Writing those samples to a WAV file
//! (the `modulate` tool) and playing them to a sound card with PTT keying
//! (the `live send`/`live serve` commands) are separate concerns.

use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::afsk::modulate_afsk;
use crate::ax25::with_fcs;
use crate::hdlc::encode_bits;

/// Parse a callsign with an optional SSID, e.g. `N0CALL` or `N0CALL-7`.
pub fn parse_call(text: &str) -> Result<(String, u8)> {
    let (call, ssid) = match text.split_once('-') {
        Some((c, s)) => (c, s.parse::<u8>().context("SSID must be 0-15")?),
        None => (text, 0),
    };
    if call.is_empty() || call.len() > 6 {
        bail!("callsign {call:?} must be 1-6 characters");
    }
    if !call.bytes().all(|b| b.is_ascii_alphanumeric()) {
        bail!("callsign {call:?} must be letters and digits");
    }
    if ssid > 15 {
        bail!("SSID {ssid} out of range (0-15)");
    }
    Ok((call.to_ascii_uppercase(), ssid))
}

/// Parse a hex string, ignoring whitespace.
pub fn parse_hex(text: &str) -> Result<Vec<u8>> {
    let clean: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if !clean.is_ascii() || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("hex string contains a non-hex character");
    }
    if !clean.len().is_multiple_of(2) {
        bail!("hex string has an odd number of digits");
    }
    (0..clean.len() / 2)
        .map(|i| {
            u8::from_str_radix(&clean[2 * i..2 * i + 2], 16)
                .with_context(|| format!("invalid hex at byte {i}"))
        })
        .collect()
}

/// Parse a comma-separated digipeater path.  A trailing `*` sets the
/// "has been repeated" (H) bit.
pub fn parse_path(text: &str) -> Result<Vec<(String, u8, bool)>> {
    let mut out = Vec::new();
    if text.trim().is_empty() {
        return Ok(out);
    }
    for entry in text.split(',') {
        let entry = entry.trim();
        let repeated = entry.ends_with('*');
        let entry = entry.trim_end_matches('*');
        let (call, ssid) = parse_call(entry)?;
        out.push((call, ssid, repeated));
    }
    Ok(out)
}

/// Default mark/space tone pair for a symbol rate: the 300-baud HF packet
/// pair (1600/1800 Hz) at 300 baud, otherwise Bell 202 (1200/2200 Hz).
pub fn default_tones(baud: f64) -> (f64, f64) {
    if (baud - 300.0).abs() < 0.5 {
        (1600.0, 1800.0)
    } else {
        (1200.0, 2200.0)
    }
}

/// The eight bits of the HDLC flag (0x7E), least-significant bit first.
pub fn flag_bits() -> [bool; 8] {
    let mut bits = [false; 8];
    for (i, b) in bits.iter_mut().enumerate() {
        *b = (0x7Eu8 >> i) & 1 != 0;
    }
    bits
}

/// AFSK tone and sample-rate parameters.
#[derive(Clone, Copy, Debug)]
pub struct AfskParams {
    pub sample_rate: f64,
    pub baud: f64,
    pub mark_hz: f64,
    pub space_hz: f64,
    pub amplitude: f32,
}

impl Default for AfskParams {
    fn default() -> Self {
        Self {
            sample_rate: 44_100.0,
            baud: 1200.0,
            mark_hz: 1200.0,
            space_hz: 2200.0,
            amplitude: 0.5,
        }
    }
}

/// Transmitter key-up/down timing.
#[derive(Clone, Copy, Debug)]
pub struct TxTiming {
    /// Time between asserting PTT and the first flag bit (TXDELAY).
    pub tx_delay: Duration,
    /// Time between the last bit and releasing PTT (TXTAIL).
    pub tx_tail: Duration,
}

impl Default for TxTiming {
    fn default() -> Self {
        Self {
            tx_delay: Duration::from_millis(300),
            tx_tail: Duration::from_millis(100),
        }
    }
}

/// Number of complete flags that fit in `d`.
pub fn flags_for(d: Duration, baud: f64) -> usize {
    ((d.as_secs_f64() * baud / 8.0).round() as usize).min(200)
}

/// Complete HDLC bit sequence (flags, stuffed frame, CRC, trailing flags).
///
/// `frame` is the AX.25 frame *without* the FCS, exactly as produced by
/// [`crate::ax25::build_ui_frame`].
pub fn ax25_bits(frame: &[u8], timing: &TxTiming, baud: f64) -> Vec<bool> {
    let lead = flags_for(timing.tx_delay, baud);
    let tail = flags_for(timing.tx_tail, baud);
    let mut bits = Vec::with_capacity(lead * 8 + frame.len() * 9 + tail * 8 + 32);
    for _ in 0..lead {
        bits.extend_from_slice(&flag_bits());
    }
    bits.extend(encode_bits(&with_fcs(frame)));
    for _ in 0..tail {
        bits.extend_from_slice(&flag_bits());
    }
    bits
}

/// Render a complete AX.25 frame (without FCS) as AFSK samples.
///
/// The returned samples do not include the key-up delay; the caller is
/// expected to assert PTT, wait `timing.tx_delay`, then play them, then wait
/// `timing.tx_tail` before unkeying.  The leading/trailing flags are part of
/// the audio as well, so a receiver can acquire bit sync and flush the frame.
pub fn build_transmission(frame: &[u8], params: &AfskParams, timing: &TxTiming) -> Vec<f32> {
    let bits = ax25_bits(frame, timing, params.baud);
    modulate_afsk(
        &bits,
        params.sample_rate,
        params.baud,
        params.mark_hz,
        params.space_hz,
        params.amplitude.clamp(0.0, 1.0),
        0.0,
    )
}

/// Render a frame with the modulation implied by `params.baud`: G3RUH
/// 9600-baud baseband for 9600, Bell 202 AFSK otherwise.
///
/// The flag timing, HDLC encoding and FCS are shared; only the modulator
/// differs.
pub fn build_transmission_baud(frame: &[u8], params: &AfskParams, timing: &TxTiming) -> Vec<f32> {
    if (params.baud - crate::g3ruh::BAUD).abs() < 0.5 {
        let bits = ax25_bits(frame, timing, crate::g3ruh::BAUD);
        crate::g3ruh::modulate_bits(&bits, params.sample_rate, params.amplitude.clamp(0.0, 0.9))
    } else {
        build_transmission(frame, params, timing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::build_ui_frame;

    #[test]
    fn default_tones_follow_the_baud_rate() {
        assert_eq!(default_tones(300.0), (1600.0, 1800.0));
        assert_eq!(default_tones(1200.0), (1200.0, 2200.0));
        assert_eq!(default_tones(9600.0), (1200.0, 2200.0));
    }

    #[test]
    fn call_parsing() {
        assert_eq!(parse_call("n0call-7").unwrap(), ("N0CALL".to_string(), 7));
        assert_eq!(parse_call("APRS").unwrap(), ("APRS".to_string(), 0));
        assert!(parse_call("TOOLONG1").is_err());
        assert!(parse_call("N0CALL-16").is_err());
        assert!(parse_call("N0 CALL").is_err());
    }

    #[test]
    fn hex_parsing() {
        assert_eq!(parse_hex("0a ff 01").unwrap(), vec![0x0a, 0xff, 0x01]);
        assert!(parse_hex("abc").is_err());
        assert!(parse_hex("zz").is_err());
        assert!(parse_hex("€a").is_err());
    }

    #[test]
    fn path_parsing() {
        let p = parse_path("WIDE1-1,WIDE2-2*,RELAY").unwrap();
        assert_eq!(
            p,
            vec![
                ("WIDE1".to_string(), 1, false),
                ("WIDE2".to_string(), 2, true),
                ("RELAY".to_string(), 0, false),
            ]
        );
        assert!(parse_path("").unwrap().is_empty());
        assert!(parse_path("BAD CALL").is_err());
    }

    #[test]
    fn transmission_has_expected_duration() {
        let frame = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">hello");
        let params = AfskParams {
            sample_rate: 48_000.0,
            amplitude: 0.5,
            ..Default::default()
        };
        let timing = TxTiming {
            tx_delay: Duration::from_millis(300),
            tx_tail: Duration::from_millis(100),
        };
        let samples = build_transmission(&frame, &params, &timing);
        let bits = ax25_bits(&frame, &timing, params.baud).len();
        let expected = (bits as f64 * params.sample_rate / params.baud).ceil() as usize;
        assert_eq!(samples.len(), expected);
        // 300 ms of flags + frame + 100 ms tail: roughly 0.5-0.7 s of audio.
        let secs = samples.len() as f64 / params.sample_rate;
        assert!((0.35..1.2).contains(&secs), "audio is {secs:.3}s");
        assert!(samples.iter().all(|s| s.abs() <= 0.5 + 1e-6));
    }

    #[test]
    fn tx_delay_scales_flag_count() {
        assert_eq!(flags_for(Duration::from_millis(300), 1200.0), 45);
        assert_eq!(flags_for(Duration::from_millis(100), 1200.0), 15);
        assert_eq!(flags_for(Duration::ZERO, 1200.0), 0);
    }
}
