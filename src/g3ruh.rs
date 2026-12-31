//! G3RUH 9600-baud baseband FSK modem.
//!
//! Unlike 1200-baud AFSK, 9600-baud packet uses direct FSK: the HDLC bit
//! stream is scrambled with the self-synchronising polynomial
//! `1 + x^12 + x^17` and transmitted as NRZ levels.  The receiver slices the
//! discriminator audio at the symbol centres, descrambles with the same XOR
//! recurrence, and hands the bits to the shared HDLC deframer.
//!
//! The demodulator runs a bank of timing phases and both polarities, because
//! a receiver cannot know the discriminator polarity from the signal itself.
//! Every reported frame has passed the HDLC FCS.

use crate::dv::demod::{SymbolSlicer, phases};
use crate::hdlc::{self, DecodedFrame, HdlcConfig, SoftBit};

/// G3RUH symbol rate.
pub const BAUD: f64 = 9600.0;

/// Self-synchronising scrambler: `y[n] = x[n] ^ y[n-12] ^ y[n-17]`.
///
/// The same recurrence recovers the data from the scrambled stream, so
/// [`descramble`] is an alias.
pub fn scramble(bits: &[bool]) -> Vec<bool> {
    let mut out = Vec::with_capacity(bits.len());
    for &bit in bits {
        let d12 = out.len() >= 12 && out[out.len() - 12];
        let d17 = out.len() >= 17 && out[out.len() - 17];
        out.push(bit ^ d12 ^ d17);
    }
    out
}

/// Descramble a G3RUH bit stream: `x[n] = y[n] ^ y[n-12] ^ y[n-17]`.
pub fn descramble(bits: &[bool]) -> Vec<bool> {
    let mut out = Vec::with_capacity(bits.len());
    for (index, &bit) in bits.iter().enumerate() {
        let d12 = index >= 12 && bits[index - 12];
        let d17 = index >= 17 && bits[index - 17];
        out.push(bit ^ d12 ^ d17);
    }
    out
}

/// NRZI encode: a 1 leaves the level unchanged, a 0 inverts it.
fn nrzi_encode(bits: &[bool]) -> Vec<bool> {
    let mut level = false;
    bits.iter()
        .map(|&bit| {
            if !bit {
                level = !level;
            }
            level
        })
        .collect()
}

/// NRZI decode: no change is a 1, a change is a 0.
fn nrzi_decode(bits: &[bool]) -> Vec<bool> {
    let mut previous = false;
    bits.iter()
        .map(|&bit| {
            let data = bit == previous;
            previous = bit;
            data
        })
        .collect()
}

/// Build G3RUH discriminator audio for a complete frame (FCS included).
///
/// The scrambled NRZ symbols are shaped with a raised-cosine pulse
/// (roll-off 0.35, four-symbol span), so the spectrum is band-limited
/// instead of the rectangular NRZ of a naive modulator.
pub fn modulate(frame_with_fcs: &[u8], sample_rate: f64, amplitude: f32) -> Vec<f32> {
    // The NRZI/scrambler pair needs 17 bits to settle, so a lone opening
    // flag would be descrambled incorrectly.  Transmitters normally send a
    // long flag preamble (TXDELAY); include one here so the frame helper is
    // self-contained.
    let flag = [false, true, true, true, true, true, true, false]; // 0x7E, LSB first
    let mut bits = Vec::new();
    for _ in 0..8 {
        bits.extend_from_slice(&flag);
    }
    bits.extend(hdlc::encode_bits(frame_with_fcs));
    for _ in 0..4 {
        bits.extend_from_slice(&flag);
    }
    modulate_bits(&bits, sample_rate, amplitude)
}

/// Raised-cosine pulse with roll-off `beta`.
fn raised_cosine(t: f64, beta: f64) -> f64 {
    if t.abs() < 1e-9 {
        return 1.0;
    }
    let denominator = 1.0 - (2.0 * beta * t).powi(2);
    let sinc = (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t);
    if denominator.abs() < 1e-9 {
        sinc * std::f64::consts::PI / 4.0
    } else {
        sinc * (std::f64::consts::PI * beta * t).cos() / denominator
    }
}

/// Modulate an arbitrary HDLC bit stream (flags already included).
pub fn modulate_bits(bits: &[bool], sample_rate: f64, amplitude: f32) -> Vec<f32> {
    if sample_rate < BAUD * 2.0 {
        return Vec::new();
    }
    const BETA: f64 = 0.35;
    const SPAN: isize = 4;
    // G3RUH transmits NRZI-encoded HDLC bits through the self-synchronising
    // scrambler.
    let scrambled = scramble(&nrzi_encode(bits));
    let samples_per_bit = sample_rate / BAUD;
    let total = (scrambled.len() as f64 * samples_per_bit).round() as usize;
    let mut out = Vec::with_capacity(total);
    for index in 0..total {
        let time = index as f64 / samples_per_bit;
        let first = (time - SPAN as f64).ceil() as isize;
        let last = (time + SPAN as f64).floor() as isize;
        let mut value = 0.0f64;
        for symbol in first..=last {
            let Ok(symbol) = usize::try_from(symbol) else {
                continue;
            };
            let Some(&bit) = scrambled.get(symbol) else {
                continue;
            };
            let level = if bit { 1.0 } else { -1.0 };
            value += level * raised_cosine(time - symbol as f64, BETA);
        }
        out.push((value * f64::from(amplitude)) as f32);
    }
    // The raised-cosine waveform overshoots on long same-sign runs; scale the
    // transmission so the requested amplitude is the peak, not the average.
    let peak = out
        .iter()
        .fold(0.0f32, |peak, &sample| peak.max(sample.abs()));
    if peak > amplitude && peak > 0.0 {
        let scale = amplitude / peak;
        for sample in &mut out {
            *sample *= scale;
        }
    }
    out
}

/// Descramble and NRZI-decode soft symbols, propagating the minimum raw
/// symbol confidence across all six symbols that contribute to each decoded
/// bit (current/previous times the three scrambler tap pairs).
fn soft_descramble_nrzi(sampled: &[SoftBit]) -> Vec<SoftBit> {
    let raw: Vec<bool> = sampled.iter().map(|bit| bit.value).collect();
    let descrambled = nrzi_decode(&descramble(&raw));
    descrambled
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let mut confidence = sampled[i].confidence;
            for offset in [1usize, 12, 13, 17, 18] {
                if i >= offset {
                    confidence = confidence.min(sampled[i - offset].confidence);
                }
            }
            SoftBit {
                value,
                confidence,
                sample_index: sampled[i].sample_index,
            }
        })
        .collect()
}

/// Decode G3RUH 9600-baud audio into FCS-valid HDLC frames.
pub fn demodulate(samples: &[f32], sample_rate: f64, cfg: &HdlcConfig) -> Vec<DecodedFrame> {
    demodulate_with_pending(samples, sample_rate, cfg).0
}

/// Internal demodulator that also reports the longest unclosed HDLC candidate
/// at the end of the buffer.  Streaming uses that to notice frames that do
/// not fit in one short decode window.
fn demodulate_with_pending(
    samples: &[f32],
    sample_rate: f64,
    cfg: &HdlcConfig,
) -> (Vec<DecodedFrame>, usize) {
    if samples.len() < 64 || sample_rate < BAUD * 2.0 {
        return (Vec::new(), 0);
    }
    let mean = samples.iter().sum::<f32>() / samples.len() as f32;
    let centred: Vec<f32> = samples.iter().map(|sample| sample - mean).collect();

    // A fine rate bank covers sample-clock error as well as phase: a 0.05 %
    // step leaves at most 0.025 % residual drift, under half a symbol even
    // for a 200-byte frame between grid points.
    const BAUD_SCALES: [f64; 21] = [
        0.995, 0.9955, 0.996, 0.9965, 0.997, 0.9975, 0.998, 0.9985, 0.999, 0.9995, 1.0, 1.0005,
        1.001, 1.0015, 1.002, 1.0025, 1.003, 1.0035, 1.004, 1.0045, 1.005,
    ];
    let mut frames: Vec<DecodedFrame> = Vec::new();
    let mut max_pending = 0usize;
    for scale in BAUD_SCALES {
        let baud = BAUD * scale;
        for phase in phases(12) {
            let symbols = SymbolSlicer::new(sample_rate, baud, phase).symbols(&centred);
            if symbols.len() < 32 {
                continue;
            }
            for inverted in [false, true] {
                let sampled: Vec<SoftBit> = symbols
                    .iter()
                    .enumerate()
                    .map(|(index, &symbol)| {
                        let mut value = symbol > 0.0;
                        if inverted {
                            value = !value;
                        }
                        SoftBit {
                            value,
                            confidence: symbol.abs(),
                            sample_index: (index as f64 * sample_rate / baud) as u64,
                        }
                    })
                    .collect();
                let soft = soft_descramble_nrzi(&sampled);
                let start_tolerance = (sample_rate / baud * 8.0).ceil().max(1.0) as u64;
                let (decoded, pending) = hdlc::decode_bits_with_pending(&soft, cfg);
                max_pending = max_pending.max(pending);
                for frame in decoded {
                    if frame.crc_ok
                        && !frames.iter().any(|existing: &DecodedFrame| {
                            existing.bytes == frame.bytes
                                && existing.start_sample.abs_diff(frame.start_sample)
                                    <= start_tolerance
                        })
                    {
                        frames.push(frame);
                    }
                }
            }
        }
    }
    frames.sort_by_key(|frame| frame.start_sample);
    (frames, max_pending)
}

/// Streaming G3RUH demodulator for live audio.
///
/// Short frames are decoded in overlapping one-second windows with 50 %
/// overlap.  The descrambler needs a short run of preceding symbols to settle,
/// and an HDLC frame may be up to `max_bytes` long, so a window that ends in
/// the middle of a long candidate triggers an on-demand replay of a larger
/// sample history.  This keeps normal-frame latency and CPU low while still
/// decoding long frames that cross a window boundary.
#[derive(Debug)]
pub struct G3ruhStreamDemod {
    cfg: HdlcConfig,
    sample_rate: f64,
    window: usize,
    hop: usize,
    buffer: Vec<f32>,
    consumed: u64,
    recent: std::collections::VecDeque<(Vec<u8>, u64)>,
    history: std::collections::VecDeque<f32>,
    history_limit: usize,
    long_window: usize,
    max_frame_samples: usize,
    trigger_bits: usize,
    total_seen: u64,
    pending_until: u64,
}

impl G3ruhStreamDemod {
    pub fn new(sample_rate: f64, cfg: HdlcConfig) -> Self {
        let rate = sample_rate.max(BAUD * 2.0);
        let window = rate.round() as usize;
        let hop = (window / 2).max(1);
        // Worst-case HDLC bit stuffing expands 8 data bits to 9.6 channel
        // bits; the extra 128 bits cover flags and rounding.
        let max_frame_bits = cfg.max_bytes.saturating_mul(10).saturating_add(128);
        let preroll_bits = 64usize;
        let max_frame_samples =
            ((max_frame_bits as f64 * sample_rate / BAUD).ceil() as usize).max(1);
        let preroll_samples = ((preroll_bits as f64 * sample_rate / BAUD).ceil() as usize).max(1);
        let long_window = max_frame_samples
            .saturating_add(preroll_samples)
            .saturating_add(hop);
        let history_limit = long_window.saturating_add(hop);
        let trigger_bits = ((hop as f64 * BAUD / sample_rate).ceil() as usize).max(1);
        Self {
            cfg,
            sample_rate,
            window,
            hop,
            buffer: Vec::new(),
            consumed: 0,
            recent: std::collections::VecDeque::new(),
            history: std::collections::VecDeque::new(),
            history_limit,
            long_window,
            max_frame_samples,
            trigger_bits,
            total_seen: 0,
            pending_until: 0,
        }
    }

    /// Sample rate this demodulator was built for.
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Feed samples; returns frames completed by this block.
    pub fn process(&mut self, samples: &[f32]) -> Vec<DecodedFrame> {
        let mut out = Vec::new();
        let step = self.hop.max(1);
        for chunk in samples.chunks(step) {
            self.buffer.extend_from_slice(chunk);
            self.history.extend(chunk.iter().copied());
            self.total_seen = self.total_seen.saturating_add(chunk.len() as u64);
            while self.history.len() > self.history_limit {
                self.history.pop_front();
            }
            while self.buffer.len() >= self.window {
                let window = self.buffer[..self.window].to_vec();
                let window_end = self.consumed + self.window as u64;
                let (mut frames, pending) =
                    demodulate_with_pending(&window, self.sample_rate, &self.cfg);
                for frame in &mut frames {
                    frame.start_sample += self.consumed;
                    frame.end_sample += self.consumed;
                }
                out.extend(self.accept_frames(frames));

                if pending > self.trigger_bits {
                    let retry_end = window_end.saturating_add(self.max_frame_samples as u64);
                    self.pending_until = self.pending_until.max(retry_end);
                } else if window_end <= self.pending_until {
                    if let Some((offset, slice)) = self.history_segment(window_end) {
                        let (mut frames, _) =
                            demodulate_with_pending(&slice, self.sample_rate, &self.cfg);
                        for frame in &mut frames {
                            frame.start_sample += offset;
                            frame.end_sample += offset;
                        }
                        let saw_long = frames
                            .iter()
                            .any(|f| f.end_sample.saturating_sub(f.start_sample) > self.hop as u64);
                        out.extend(self.accept_frames(frames));
                        if saw_long {
                            self.pending_until = 0;
                        }
                    }
                }
                if self.pending_until != 0 && window_end > self.pending_until {
                    self.pending_until = 0;
                }

                self.buffer.drain(..self.hop);
                self.consumed += self.hop as u64;
                let age = (self.sample_rate * 5.0) as u64;
                while let Some((_, start)) = self.recent.front() {
                    if self.consumed.saturating_sub(*start) > age {
                        self.recent.pop_front();
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Decode any samples still buffered at end of stream.
    pub fn flush(&mut self) -> Vec<DecodedFrame> {
        let mut out = Vec::new();
        if self.buffer.len() >= 64 {
            let rest = std::mem::take(&mut self.buffer);
            let offset = self.consumed;
            self.consumed += rest.len() as u64;
            let (mut frames, _) = demodulate_with_pending(&rest, self.sample_rate, &self.cfg);
            for frame in &mut frames {
                frame.start_sample += offset;
                frame.end_sample += offset;
            }
            out.extend(self.accept_frames(frames));
        } else {
            self.buffer.clear();
            self.consumed = self.total_seen;
        }
        if self.pending_until != 0 {
            let end = self.total_seen;
            if let Some((offset, slice)) = self.history_segment(end) {
                let (mut frames, _) = demodulate_with_pending(&slice, self.sample_rate, &self.cfg);
                for frame in &mut frames {
                    frame.start_sample += offset;
                    frame.end_sample += offset;
                }
                out.extend(self.accept_frames(frames));
            }
            self.pending_until = 0;
        }
        out
    }

    /// Copy an absolute sample range ending at `end_abs` from the retained
    /// history.  Returns the absolute offset of the first copied sample.
    fn history_segment(&self, end_abs: u64) -> Option<(u64, Vec<f32>)> {
        let end = end_abs.min(self.total_seen);
        let hist_len = self.history.len() as u64;
        let hist_start = self.total_seen.saturating_sub(hist_len);
        let want_start = end.saturating_sub(self.long_window as u64);
        let actual_start = want_start.max(hist_start);
        if end <= actual_start {
            return None;
        }
        let start_idx = (actual_start - hist_start) as usize;
        let end_idx = (end - hist_start) as usize;
        if end_idx <= start_idx || end_idx > self.history.len() {
            return None;
        }
        let slice: Vec<f32> = self
            .history
            .iter()
            .skip(start_idx)
            .take(end_idx - start_idx)
            .copied()
            .collect();
        if slice.len() < 64 {
            return None;
        }
        Some((actual_start, slice))
    }

    fn accept_frames(&mut self, frames: Vec<DecodedFrame>) -> Vec<DecodedFrame> {
        let near = (self.sample_rate / BAUD * 8.0).ceil().max(1.0) as u64;
        let mut out = Vec::new();
        for frame in frames {
            let duplicate = self.recent.iter().any(|(bytes, start)| {
                bytes == &frame.bytes && start.abs_diff(frame.start_sample) < near
            });
            if !duplicate {
                self.recent
                    .push_back((frame.bytes.clone(), frame.start_sample));
                out.push(frame);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};

    #[test]
    fn nrzi_roundtrip() {
        let mut bits = Vec::with_capacity(1024);
        let mut state = 0xABCD_1234u32;
        for _ in 0..1024 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bits.push(state >> 31 != 0);
        }
        assert_eq!(nrzi_decode(&nrzi_encode(&bits)), bits);
    }

    #[test]
    fn scrambler_roundtrip() {
        let mut bits = Vec::with_capacity(4096);
        let mut state = 0x1234_5678u32;
        for _ in 0..4096 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bits.push(state >> 31 != 0);
        }
        assert_eq!(descramble(&scramble(&bits)), bits);
    }

    #[test]
    fn loopback_decodes_a_ui_frame() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">g3ruh loopback");
        let frames = demodulate(
            &modulate(&with_fcs(&raw), 48_000.0, 1.0),
            48_000.0,
            &HdlcConfig::default(),
        );
        assert!(
            frames.iter().any(|frame| frame.data == raw),
            "frame not decoded: {frames:?}"
        );
    }

    #[test]
    fn loopback_survives_inverted_polarity() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">inverted");
        let mut samples = modulate(&with_fcs(&raw), 48_000.0, 1.0);
        for sample in &mut samples {
            *sample = -*sample;
        }
        let frames = demodulate(&samples, 48_000.0, &HdlcConfig::default());
        assert!(frames.iter().any(|frame| frame.data == raw));
    }

    #[test]
    fn loopback_survives_a_timing_offset() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">offset");
        let mut samples = vec![-1.0f32; 3];
        samples.extend(modulate(&with_fcs(&raw), 48_000.0, 1.0));
        let frames = demodulate(&samples, 48_000.0, &HdlcConfig::default());
        assert!(frames.iter().any(|frame| frame.data == raw));
    }

    #[test]
    fn streaming_decodes_each_frame_once() {
        let first = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">stream one");
        let second = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">stream two");
        let mut audio = vec![0.0f32; 2_400];
        audio.extend(modulate(&with_fcs(&first), 48_000.0, 1.0));
        audio.extend(vec![0.0f32; 9_600]);
        audio.extend(modulate(&with_fcs(&second), 48_000.0, 1.0));
        audio.extend(vec![0.0f32; 4_800]);

        let mut demod = G3ruhStreamDemod::new(48_000.0, HdlcConfig::default());
        let mut frames = Vec::new();
        for chunk in audio.chunks(777) {
            frames.extend(demod.process(chunk));
        }
        frames.extend(demod.flush());

        assert_eq!(
            frames.iter().filter(|frame| frame.data == first).count(),
            1,
            "first frame count"
        );
        assert_eq!(
            frames.iter().filter(|frame| frame.data == second).count(),
            1,
            "second frame count"
        );
    }

    #[test]
    fn streaming_decodes_long_frame_across_window_boundary() {
        // ~700 bytes is ~0.62 s on air: longer than the 0.5 s short-window
        // hop, so no ordinary window has both the opening and closing flags
        // when the frame starts in the second half of the first window.
        let payload: Vec<u8> = (0..700).map(|i| (i * 37 + 11) as u8).collect();
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], &payload);
        let mut audio = vec![0.0f32; 20_000];
        audio.extend(modulate(&with_fcs(&raw), 48_000.0, 1.0));
        audio.extend(vec![0.0f32; 8_000]);
        assert!(audio.len() > 48_000 && audio.len() < 72_000);

        let mut demod = G3ruhStreamDemod::new(48_000.0, HdlcConfig::default());
        let mut frames = Vec::new();
        for chunk in audio.chunks(4_096) {
            frames.extend(demod.process(chunk));
        }
        frames.extend(demod.flush());

        assert_eq!(
            frames.iter().filter(|frame| frame.data == raw).count(),
            1,
            "long frame spanning a window boundary should decode once"
        );
    }

    fn resample(samples: &[f32], factor: f64) -> Vec<f32> {
        let count = (samples.len() as f64 / factor) as usize;
        (0..count)
            .map(|index| {
                let position = index as f64 * factor;
                let first = position.floor() as usize;
                let fraction = (position - first as f64) as f32;
                let a = samples.get(first).copied().unwrap_or(0.0);
                let b = samples.get(first + 1).copied().unwrap_or(a);
                a * (1.0 - fraction) + b * fraction
            })
            .collect()
    }

    #[test]
    fn shaped_output_stays_within_amplitude() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">shaped peak");
        let samples = modulate(&with_fcs(&raw), 48_000.0, 0.7);
        let peak = samples.iter().fold(0.0f32, |peak, &s| peak.max(s.abs()));
        assert!(
            (0.6..0.75).contains(&peak),
            "shaped peak {peak} outside expected range"
        );
    }

    #[test]
    fn clock_drift_is_tolerated() {
        let raw = build_ui_frame(
            ("N0CALL", 0),
            ("APRS", 0),
            &[],
            b">clock drift probe with a longer information field",
        );
        let clean = modulate(&with_fcs(&raw), 48_000.0, 1.0);
        for factor in [0.995f64, 1.005] {
            let stretched = resample(&clean, factor);
            let frames = demodulate(&stretched, 48_000.0, &HdlcConfig::default());
            assert!(
                frames.iter().any(|frame| frame.data == raw),
                "0.5 % clock error (factor {factor}) not decoded"
            );
        }
    }

    #[test]
    fn long_frame_tolerates_intermediate_drift() {
        let info: Vec<u8> = (0..200).map(|i| 0x41 + (i % 26) as u8).collect();
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], &info);
        let clean = modulate(&with_fcs(&raw), 48_000.0, 1.0);
        // 0.11 % off-grid: old 0.25 % scale grid picked a neighbour with
        // >0.1 % residual and lost symbol timing over this long frame.
        let stretched = resample(&clean, 0.9989);
        let frames = demodulate(&stretched, 48_000.0, &HdlcConfig::default());
        assert!(
            frames.iter().any(|frame| frame.data == raw),
            "long frame with intermediate clock error not decoded"
        );
    }

    #[test]
    fn noisy_attenuated_signal_still_decodes() {
        let raw = build_ui_frame(
            ("N0CALL", 0),
            ("APRS", 0),
            &[],
            b">noisy attenuated g3ruh frame",
        );
        let clean = modulate(&with_fcs(&raw), 48_000.0, 1.0);
        let mut state = 0x5EED_1234u32;
        let noisy: Vec<f32> = clean
            .iter()
            .map(|&sample| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = ((state >> 16) as i16 as f32) / 32768.0;
                sample * 0.3 + noise * 0.15
            })
            .collect();
        let frames = demodulate(&noisy, 48_000.0, &HdlcConfig::default());
        assert!(frames.iter().any(|frame| frame.data == raw));
    }

    #[test]
    fn noise_produces_no_frames() {
        let mut state = 0xDEAD_BEEFu32;
        let samples: Vec<f32> = (0..14_400)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((state >> 16) as i16 as f32) / 32768.0
            })
            .collect();
        let frames = demodulate(&samples, 48_000.0, &HdlcConfig::default());
        assert!(frames.is_empty(), "noise produced {} frames", frames.len());
    }

    #[test]
    fn identical_frames_in_one_buffer_are_both_kept() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">same beacon");
        let one = modulate(&with_fcs(&raw), 48_000.0, 1.0);
        let mut audio = one.clone();
        audio.extend(std::iter::repeat_n(0.0f32, 14_400)); // 0.3 s
        audio.extend(one);
        let frames = demodulate(&audio, 48_000.0, &HdlcConfig::default());
        assert_eq!(
            frames.iter().filter(|f| f.data == raw).count(),
            2,
            "repeated identical frames collapsed"
        );
    }

    #[test]
    fn descrambler_soft_confidence_tracks_all_taps() {
        let sampled: Vec<SoftBit> = (0..60)
            .map(|i| {
                let value = (i * 7 + 3) % 5 < 2;
                SoftBit {
                    value,
                    confidence: if i == 20 { 0.01 } else { 1.0 },
                    sample_index: i as u64,
                }
            })
            .collect();
        let soft = soft_descramble_nrzi(&sampled);
        // A low-confidence raw symbol contributes to decoded bits at offsets
        // 0, 1, 12, 13, 17 and 18 after it.
        for &i in &[20usize, 21, 32, 33, 37, 38] {
            assert!(
                soft[i].confidence <= 0.01,
                "bit {i} confidence {}",
                soft[i].confidence
            );
        }
        assert!(soft[10].confidence > 0.5);
    }
}
