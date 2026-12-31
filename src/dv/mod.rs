//! Digital-voice and digital-data mode demodulators (receive only).
//!
//! The modes here share a physical layer: 4-level FSK at 4800 symbols/s for
//! DMR, P25 Phase 1, NXDN, System Fusion and M17, and 2-level GMSK at
//! 4800 symbols/s for D-STAR.  [`decode_dv`] runs a bank of symbol-timing
//! phases over the same audio and hands the symbol stream to each mode
//! decoder, which looks for that mode's sync words and validates its own FEC.
//!
//! Voice codecs (AMBE/IMBE/CVSD) are proprietary or out of scope for a
//! receive-only library.  The decoders expose the link-layer metadata — source
//! and destination addresses, talkgroups, colour codes, slots, encryption
//! flags — and the raw payload bytes for callers that want to feed a vocoder
//! themselves.

pub mod demod;
pub mod dmr;
pub mod dpmr;
pub mod dstar;
pub mod fec;
pub mod fusion;
pub mod m17;
pub mod nxdn;
pub mod p25;
pub mod p25p2;

use serde::Serialize;

pub use demod::SymbolSlicer;

/// A received digital-voice mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum DvMode {
    Dmr,
    P25Phase1,
    P25Phase2,
    Nxdn,
    DStar,
    Fusion,
    M17,
    Dpmr,
}

impl DvMode {
    pub fn as_str(self) -> &'static str {
        match self {
            DvMode::Dmr => "DMR",
            DvMode::P25Phase1 => "P25 Phase 1",
            DvMode::Nxdn => "NXDN",
            DvMode::DStar => "D-STAR",
            DvMode::Fusion => "System Fusion",
            DvMode::M17 => "M17",
            DvMode::Dpmr => "dPMR",
            DvMode::P25Phase2 => "P25 Phase 2",
        }
    }
}

/// Link-layer metadata recovered from a digital-voice frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DvMetadata {
    /// Source callsign or address as text, when the mode carries one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Destination callsign or address as text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub destination: Option<String>,
    /// Numeric source unit/subscriber ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_id: Option<u32>,
    /// Numeric destination unit/group ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub destination_id: Option<u32>,
    /// Talkgroup for trunked modes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub talkgroup: Option<u32>,
    /// Traffic channel identifier from a trunking grant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel: Option<u16>,
    /// Wide Area Communications Network ID (P25).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wacn: Option<u32>,
    /// P25 system ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_id: Option<u16>,
    /// P25 RF sub-system ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rfss_id: Option<u8>,
    /// P25 site ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub site_id: Option<u8>,
    /// P25 location registration area.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lra: Option<u8>,
    /// Downlink frequency in Hz resolved from a trunking channel grant.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_hz: Option<u64>,
    /// Uplink frequency in Hz resolved from a grant's IDEN transmit offset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uplink_hz: Option<u64>,
    /// M17 extended-callsign META: primary callsign field (CF1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extended_callsign: Option<String>,
    /// M17 extended-callsign META: optional reference field (REF).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_callsign: Option<String>,
    /// DMR colour code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_code: Option<u8>,
    /// DMR TDMA slot, 1 or 2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slot: Option<u8>,
    /// P25 network access code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nac: Option<u16>,
    /// NXDN radio access number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ran: Option<u8>,
    /// Fusion DG-ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dg_id: Option<u8>,
    /// True when the mode's signalling marks the call encrypted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encrypted: Option<bool>,
    /// Emergency flag.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emergency: Option<bool>,
    /// Decoded slow-data text, e.g. a validated D-STAR NMEA GPS sentence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slow_data: Option<String>,
    /// P25 HDU message indicator, 18 uppercase hex digits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_indicator: Option<String>,
    /// P25 HDU encryption algorithm ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub algorithm_id: Option<u8>,
    /// P25 HDU encryption key ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_id: Option<u16>,
    /// Decoded text message (D-STAR slow data, ACARS-like SMS, or an
    /// AX.25/APRS information field).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_message: Option<String>,
    /// GNSS latitude in degrees (M17 META type 1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latitude: Option<f64>,
    /// GNSS longitude in degrees.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub longitude: Option<f64>,
    /// GNSS altitude in metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub altitude_m: Option<f64>,
    /// GNSS ground speed in km/h.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed_kmh: Option<f64>,
    /// GNSS bearing in degrees.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bearing_deg: Option<u16>,
    /// D-STAR access repeater (uplink, RPT1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeater1: Option<String>,
    /// D-STAR destination repeater (downlink, RPT2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeater2: Option<String>,
    /// Talker alias decoded from a P25 Phase 2 vendor alias message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_alias: Option<String>,
    /// System Fusion V/D mode 2 DCH remarks fields, in frame order (RM1–RM2
    /// in frame 4, RM3–RM4 in frame 5).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remarks: Vec<String>,
}

/// A decoded physical/link-layer frame.
#[derive(Clone, Debug, Serialize)]
pub struct DvFrame {
    pub mode: DvMode,
    /// Time of the sync word, in seconds from the start of the audio.
    pub time_s: f64,
    /// Human-readable frame classification (e.g. "voice LC header").
    pub frame_type: String,
    pub metadata: DvMetadata,
    /// Raw payload after error correction where applicable.  For voice frames
    /// this is the coded voice/data bit-stream, not linear audio.
    pub payload: Vec<u8>,
    /// Number of corrected bit errors, when the mode reports it.
    pub corrected_errors: usize,
    /// Whether the frame's own integrity check passed.
    pub valid: bool,
    /// Receiver input polarity was inverted for this decode.
    pub inverted: bool,
}

impl DvFrame {
    pub fn new(mode: DvMode, time_s: f64, frame_type: impl Into<String>) -> Self {
        Self {
            mode,
            time_s,
            frame_type: frame_type.into(),
            metadata: DvMetadata::default(),
            payload: Vec::new(),
            corrected_errors: 0,
            valid: true,
            inverted: false,
        }
    }
}

/// Demodulation options.
#[derive(Clone, Debug)]
pub struct DvConfig {
    /// Number of symbol-timing phases to try.  Eight is a good offline
    /// default; sixteen improves marginal recordings at proportional cost.
    pub phases: usize,
    /// Include frames whose FEC failed.  They are useful for diagnostics but
    /// their metadata may be wrong.
    pub include_invalid: bool,
    /// Restrict decoding to these modes (empty means all).
    pub modes: Vec<DvMode>,
    /// P25 Phase 2 scrambler seed; when set and the window's superframe
    /// position is known, window payloads are descrambled.
    pub p25p2_seed: Option<p25p2::P25p2Seed>,
}

impl Default for DvConfig {
    fn default() -> Self {
        Self {
            phases: 8,
            include_invalid: false,
            modes: Vec::new(),
            p25p2_seed: None,
        }
    }
}

/// Decode all enabled digital-voice modes from discriminator audio.
///
/// `samples` should be the instantaneous-frequency (discriminator) signal at
/// `sample_rate`, which must be at least 9600 Hz for the 4800-baud modes
/// (and at least 12000 Hz for P25 Phase 2's 6000-symbol/s stream).
/// Decoder state retained between streaming windows.
#[derive(Clone, Debug, Default)]
pub struct DvState {
    pub dstar: dstar::DStarState,
    pub p25: p25::P25State,
    pub dmr: dmr::DmrState,
    pub nxdn: nxdn::NxdnState,
    pub m17: m17::M17State,
    /// Scrambler seed recovered by an earlier window.  A clean ACCH unlocks
    /// later windows whose own control burst is too damaged to solve for it.
    pub p25p2_seed: Option<p25p2::P25p2Seed>,
    /// Phase 2 band table learned from MAC IDENTIFIER UPDATE messages.
    pub p25p2: p25p2::P25p2State,
}

pub fn decode_dv(samples: &[f32], sample_rate: f64, cfg: &DvConfig) -> Vec<DvFrame> {
    let mut state = DvState::default();
    decode_dv_with_state(samples, sample_rate, cfg, &mut state)
}

/// Decode with caller-owned state.  Streaming callers keep the state between
/// windows so modes whose metadata arrives in an earlier burst (D-STAR
/// headers) keep decoding later frames.
pub fn decode_dv_with_state(
    samples: &[f32],
    sample_rate: f64,
    cfg: &DvConfig,
    state: &mut DvState,
) -> Vec<DvFrame> {
    let enabled = |m: DvMode| cfg.modes.is_empty() || cfg.modes.contains(&m);
    let mut frames = Vec::new();
    if sample_rate < 9600.0 {
        // At least two samples per 4800-baud symbol are required.
        return frames;
    }

    let slice = samples;
    // A recovered seed is carried in the state and descrambles later windows;
    // an explicitly configured seed still wins.
    let p25p2_seed = cfg.p25p2_seed.or(state.p25p2_seed);
    // Reuse symbol buffers across timing phases to avoid 3 allocations per
    // phase per overlapping batch window.
    let mut symbols_buf: Vec<f32> = Vec::new();
    let mut slow_buf: Vec<f32> = Vec::new();
    let mut fast_buf: Vec<f32> = Vec::new();

    for phase in demod::phases(cfg.phases.max(1)) {
        let slicer = SymbolSlicer::new(sample_rate, 4800.0, phase);
        slicer.symbols_into(&slice, &mut symbols_buf);
        let symbols = &symbols_buf;
        if symbols.len() < 20 {
            continue;
        }

        // The 4FSK modes share one symbol stream: run the level fit and
        // dibit mapping once per phase instead of once per mode/inversion.
        let need_4fsk = enabled(DvMode::Dmr)
            || enabled(DvMode::P25Phase1)
            || enabled(DvMode::Nxdn)
            || enabled(DvMode::Fusion)
            || enabled(DvMode::M17);
        let (base_dibits, inverted_dibits) = if need_4fsk {
            let base = demod::dibits_from_4fsk(symbols);
            let inverted: Vec<u8> = base.iter().map(|d| d ^ 2).collect();
            (Some(base), Some(inverted))
        } else {
            (None, None)
        };
        let base_dibits = base_dibits.as_deref();
        let inverted_dibits = inverted_dibits.as_deref();
        if enabled(DvMode::Dmr) {
            frames.extend(dmr::decode_with_dibits(
                base_dibits.unwrap(),
                inverted_dibits.unwrap(),
                4800.0,
                &mut state.dmr,
            ));
        }
        if enabled(DvMode::P25Phase1) {
            frames.extend(p25::decode_with_dibits(
                base_dibits.unwrap(),
                inverted_dibits.unwrap(),
                4800.0,
                &mut state.p25,
            ));
        }
        if enabled(DvMode::Nxdn) || enabled(DvMode::Dpmr) {
            // NXDN's 4800 bit/s variant and dPMR both run at 2400 symbols/s.
            let slow = SymbolSlicer::new(sample_rate, 2400.0, phase);
            slow.symbols_into(&slice, &mut slow_buf);
            let slow_symbols = &slow_buf;
            if slow_symbols.len() >= 20 {
                let slow_base = demod::dibits_from_4fsk(&slow_symbols);
                let slow_inv: Vec<u8> = slow_base.iter().map(|d| d ^ 2).collect();
                if enabled(DvMode::Nxdn) {
                    frames.extend(nxdn::decode_with_dibits(
                        &slow_base,
                        &slow_inv,
                        2400.0,
                        &mut state.nxdn,
                    ));
                }
                if enabled(DvMode::Dpmr) {
                    frames.extend(dpmr::decode_with_dibits(&slow_base, &slow_inv, 2400.0));
                }
            }
        }
        if enabled(DvMode::Nxdn) {
            frames.extend(nxdn::decode_with_dibits(
                base_dibits.unwrap(),
                inverted_dibits.unwrap(),
                4800.0,
                &mut state.nxdn,
            ));
        }
        if enabled(DvMode::P25Phase2) && sample_rate >= 12_000.0 {
            // Phase 2 is a 6000-symbol/s, two-slot TDMA stream: at 9600 Hz
            // it would be sliced below two samples per symbol.
            let fast = SymbolSlicer::new(sample_rate, 6000.0, phase);
            fast.symbols_into(&slice, &mut fast_buf);
            let fast_symbols = &fast_buf;
            if fast_symbols.len() >= 30 {
                frames.extend(p25p2::decode_with_state(
                    fast_symbols,
                    6000.0,
                    p25p2_seed,
                    &mut state.p25p2,
                ));
            }
        }
        if enabled(DvMode::DStar) {
            let base = demod::bits_from_2fsk(symbols);
            let inverted: Vec<bool> = base.iter().map(|b| !b).collect();
            frames.extend(dstar::decode_with_bits(
                &base,
                &inverted,
                4800.0,
                &mut state.dstar,
            ));
        }
        if enabled(DvMode::Fusion) {
            frames.extend(fusion::decode_with_dibits(
                base_dibits.unwrap(),
                inverted_dibits.unwrap(),
                4800.0,
            ));
        }
        if enabled(DvMode::M17) {
            frames.extend(m17::decode_with_dibits(
                base_dibits.unwrap(),
                inverted_dibits.unwrap(),
                4800.0,
                &mut state.m17,
            ));
        }
    }

    frames.retain(|f| cfg.include_invalid || f.valid);
    remember_p25p2_seed(state, &frames);
    deduplicate(&mut frames);
    frames.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    frames
}

/// Carry a seed recovered by any frame into later calls.
fn remember_p25p2_seed(state: &mut DvState, frames: &[DvFrame]) {
    for frame in frames {
        if frame.mode != DvMode::P25Phase2 || !frame.valid {
            continue;
        }
        let (Some(wacn), Some(sysid), Some(nac)) = (
            frame.metadata.wacn,
            frame.metadata.system_id,
            frame.metadata.nac,
        ) else {
            continue;
        };
        if let Some(seed) = p25p2::P25p2Seed::new(wacn, sysid, nac) {
            state.p25p2_seed = Some(seed);
            return;
        }
    }
}

/// How much information a frame carries, used to pick the best decode when
/// several timing phases report the same frame.
fn frame_score(frame: &DvFrame) -> (bool, usize, usize) {
    let metadata = &frame.metadata;
    let populated = [
        metadata.source.is_some(),
        metadata.destination.is_some(),
        metadata.source_id.is_some(),
        metadata.destination_id.is_some(),
        metadata.talkgroup.is_some(),
        metadata.channel.is_some(),
        metadata.wacn.is_some(),
        metadata.system_id.is_some(),
        metadata.rfss_id.is_some(),
        metadata.site_id.is_some(),
        metadata.lra.is_some(),
        metadata.frequency_hz.is_some(),
        metadata.uplink_hz.is_some(),
        metadata.color_code.is_some(),
        metadata.slot.is_some(),
        metadata.nac.is_some(),
        metadata.ran.is_some(),
        metadata.dg_id.is_some(),
        metadata.encrypted.is_some(),
        metadata.emergency.is_some(),
        metadata.slow_data.is_some(),
        metadata.message_indicator.is_some(),
        metadata.algorithm_id.is_some(),
        metadata.key_id.is_some(),
        metadata.text_message.is_some(),
        metadata.latitude.is_some(),
        metadata.longitude.is_some(),
        metadata.altitude_m.is_some(),
        metadata.speed_kmh.is_some(),
        metadata.bearing_deg.is_some(),
        metadata.repeater1.is_some(),
        metadata.repeater2.is_some(),
        metadata.extended_callsign.is_some(),
        metadata.reference_callsign.is_some(),
        metadata.source_alias.is_some(),
        !metadata.remarks.is_empty(),
    ]
    .iter()
    .filter(|&&present| present)
    .count();
    // Longer frame text means more decoded detail (P25 Phase 2 windows
    // report their per-slot content there).
    (
        frame.valid,
        populated,
        frame.payload.len() + frame.frame_type.len(),
    )
}

/// Remove the same frame decoded at adjacent timing phases.
///
/// A frame cannot repeat within 5 ms in any supported mode (D-STAR's
/// shortest DV frame is 20 ms), so a matching mode/type/time-window is a
/// duplicate; keep the richest decode (valid, then most metadata, then the
/// longest payload), since neighbouring phases can differ in bit errors.
fn deduplicate(frames: &mut Vec<DvFrame>) {
    frames.sort_by(|a, b| {
        a.mode
            .as_str()
            .cmp(b.mode.as_str())
            .then(a.time_s.total_cmp(&b.time_s))
    });
    let mut keep: Vec<DvFrame> = Vec::with_capacity(frames.len());
    for frame in frames.drain(..) {
        // A Phase 2 *window* summary spans four timeslots (120 ms) and
        // different timing phases start their scan chains at different
        // syncs, so an overlapping window is the same coverage, not new
        // information.  The window's per-slot voice frames are separate
        // bursts 30 ms apart and must not be merged with each other, so they
        // only deduplicate against the same slot's frame from another phase.
        let phase2_window =
            frame.mode == DvMode::P25Phase2 && frame.frame_type.starts_with("window");
        let merge_window = if phase2_window { 0.100 } else { 0.005 };
        if let Some(prev) = keep.iter_mut().rev().find(|prev| {
            prev.mode == frame.mode
                && (prev.frame_type == frame.frame_type
                    || (phase2_window && prev.frame_type.starts_with("window")))
                && (prev.time_s - frame.time_s).abs() < merge_window
        }) {
            // For Phase 2 keep the earlier window (later ones only overlap
            // it); elsewhere keep the richer decode.
            if !phase2_window && frame_score(&frame) > frame_score(prev) {
                *prev = frame;
            }
        } else {
            keep.push(frame);
        }
    }
    *frames = keep;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deduplicate_near_identical_frames() {
        let mut a = DvFrame::new(DvMode::M17, 1.0, "LSF");
        a.payload = vec![1, 2, 3];
        let mut b = a.clone();
        b.time_s = 1.002;
        let mut c = a.clone();
        c.time_s = 0.2;
        let mut frames = vec![a, b, c];
        deduplicate(&mut frames);
        assert_eq!(frames.len(), 2);
    }

    #[test]
    fn deduplicate_keeps_each_phase2_voice_slot() {
        let mut window = DvFrame::new(DvMode::P25Phase2, 0.0, "window DUIDs=...4V voice");
        window.payload = vec![0; 180];
        let mut frames = vec![window];
        for slot in 0..4 {
            let mut voice = DvFrame::new(
                DvMode::P25Phase2,
                slot as f64 * 0.030,
                format!("4V voice slot{}", slot + 1),
            );
            voice.payload = vec![slot as u8; 36];
            frames.push(voice);
        }
        deduplicate(&mut frames);
        assert_eq!(
            frames.len(),
            5,
            "{:?}",
            frames.iter().map(|f| &f.frame_type).collect::<Vec<_>>()
        );

        // The same slot decoded at two nearby timing phases is one burst.
        let mut again = DvFrame::new(DvMode::P25Phase2, 0.0304, "4V voice slot2");
        again.payload = vec![9; 36];
        frames.push(again);
        deduplicate(&mut frames);
        assert_eq!(frames.len(), 5);

        // The next superframe's slot-2 burst, 60 ms later, is not a duplicate.
        let mut later = DvFrame::new(DvMode::P25Phase2, 0.0904, "4V voice slot2");
        later.payload = vec![7; 36];
        frames.push(later);
        deduplicate(&mut frames);
        assert_eq!(frames.len(), 6);
    }

    #[test]
    fn recovered_seed_is_cached_in_streaming_state() {
        let mut state = DvState::default();
        let mut frame = DvFrame::new(DvMode::P25Phase2, 0.0, "window seed=1:2:3");
        frame.metadata.wacn = Some(0x12345);
        frame.metadata.system_id = Some(0x0AB);
        frame.metadata.nac = Some(0x0CD);
        remember_p25p2_seed(&mut state, &[frame]);
        assert_eq!(
            state.p25p2_seed,
            p25p2::P25p2Seed::new(0x12345, 0x0AB, 0x0CD)
        );

        // An incomplete frame neither invents nor clears a seed.
        let mut partial = DvFrame::new(DvMode::P25Phase2, 1.0, "window");
        partial.metadata.wacn = Some(1);
        remember_p25p2_seed(&mut state, &[partial]);
        assert_eq!(
            state.p25p2_seed,
            p25p2::P25p2Seed::new(0x12345, 0x0AB, 0x0CD)
        );
    }

    #[test]
    fn deduplicate_prefers_the_richer_decode() {
        let mut first = DvFrame::new(DvMode::P25Phase1, 1.0, "LDU1");
        first.payload = vec![1];
        let mut second = DvFrame::new(DvMode::P25Phase1, 1.0004, "LDU1");
        second.payload = vec![2, 3, 4];
        second.metadata.source_id = Some(7);
        // 20 ms later is a different D-STAR-sized frame, not a duplicate.
        let mut later = DvFrame::new(DvMode::P25Phase1, 1.02, "LDU1");
        later.payload = vec![9];
        let mut frames = vec![first, second, later];
        deduplicate(&mut frames);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].metadata.source_id, Some(7));
        assert_eq!(frames[0].payload, vec![2, 3, 4]);
    }
}
