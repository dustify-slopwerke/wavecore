// SPDX-License-Identifier: GPL-3.0-or-later
// Original implementation of PACTOR-1 monitor behaviour derived from the
// CC-BY-4.0 protocol notes of sstjohn/hfmodem
// (<https://github.com/sstjohn/hfmodem>); see THIRD_PARTY_NOTICES.md.

//! PACTOR-1 receive monitor for 8 kHz (or any) real FSK audio.
//!
//! PACTOR-1 is a 100/200 Bd continuous-phase FSK mode with
//! Mark (bit 1) = 1400 Hz and Space (bit 0) = 1600 Hz.  Every byte and
//! control word is transmitted LSB first.  This module is a monitor only: it
//! demodulates bursts from a real-valued audio stream, recognises link-request
//! frames, control signals and data packets, validates their framing/CRC, and
//! decodes the text payload.
//!
//! # Supported frames
//!
//! * **Link request** (Normal Call, Longpath Call): 9 bytes at 100 Bd
//!   (`0x55`, uppercase ASCII callsign, `0x0F` fill) immediately followed by
//!   6 bytes at 200 Bd repeating the first six callsign bytes.  The frame is
//!   0.960 s long.  The first-character complement of a Longpath Call is
//!   accepted and checked against the 200 Bd redundancy copy.
//! * **Robust Call / Free Signal Normal / Free Signal Encrypted** (branch-B
//!   connect frames): 11 bytes at 100 Bd (0.880 s), a folded six-byte 6-bit
//!   packed address with a CRC-16/X.25 and a kind-selecting XOR mask.
//! * **Control signals**: 12 bits at 100 Bd (120 ms), LSB first, either tone
//!   polarity.  CS1/CS2 are alternating acknowledgements (a repeated
//!   codeword is a repeat request; PACTOR-1 has no separate NAK), CS3 is the
//!   changeover/break-in word and CS4 is the speed-change word.  The two
//!   extra weight-6 words observed on the air (`0x059A`, `0x06A9`) are
//!   reported as unassigned words rather than given invented semantics.
//! * **Data packets**: 12 bytes at 100 Bd (8-byte field) or 24 bytes at
//!   200 Bd (20-byte field): header (`0x55`/`0xAA`), field, status byte and
//!   CRC-16/X.25 over field+status (CRC bytes little-endian).  Field types
//!   00 = 8-bit ASCII, 01 = Huffman, 10 = Huffman with ASCII case swap,
//!   11 = reserved.  Status bits 0-1 are the sender's mod-4 packet counter,
//!   bits 2-3 the data type; bits 4-5 are reported but never gated on.
//!
//! Both tone polarities are tried for every frame; events carry
//! `shift_inverted` (and a `shift` field) saying which sense matched relative
//! to the documented Mark = 1400 Hz / bit 1 convention.
//!
//! # API and buffering
//!
//! [`PactorDecoder::push`] accepts arbitrary chunks of real samples and
//! returns events completed in that call.  Audio is segmented into bursts by
//! a short energy detector (5 ms of quiet closes a burst), and each complete
//! burst is searched at every sample offset for the frame types above, with
//! matched-tone integration over one bit period and automatic timing
//! selection.  If a stream ends while a burst is still active, call
//! [`PactorDecoder::flush`] to process the trailing audio.
//!
//! # Data sources and licensing
//!
//! The implementation is original Rust written from the PACTOR-1 protocol
//! documentation (Helfert DL6MAA / Strate DF4KV, 1990; the PACTOR-1 link
//! request, control-signal, data-packet and timing notes; and the published
//! SCS PACTOR protocol description §12 for the compression facts).  No code
//! was copied from any reference implementation.  The plain-Huffman code
//! table below was derived by walking the published base Huffman tree from
//! the SCS PACTOR protocol description §12 (protocol data, represented here
//! as symbol -> (code, length) pairs).  CP437 high-byte rendering uses the
//! standard IBM code-page 437 mapping.  PACTOR-1 assigns no end-to-end
//! supervisor/transparency or run-length layer; text is rendered as the
//! decoded PACTOR-1 character stream (IDLE 0x1E omitted, umlaut symbols
//! translated).

use std::f64::consts::PI;
use std::fmt;

/// Mark tone (bit 1) in Hz.
pub const MARK_HZ: f64 = 1400.0;
/// Space tone (bit 0) in Hz.
pub const SPACE_HZ: f64 = 1600.0;

// Control-signal codewords (12 bits, tabulated LSB-right; bit 0 is sent
// first).  Values and meanings are the protocol table: CS1/CS2
// acknowledgement pair, CS3 changeover/break-in, CS4 speed change.  The two
// unassigned words were observed on the air and PACTOR-1 gives them no
// assigned meaning; 0x0B2A is deliberately absent because it is the bit
// complement of CS1 (CS1 in the inverted shift).
struct ControlWordDef {
    word: u16,
    name: &'static str,
    meaning: &'static str,
}

const CONTROL_WORDS: [ControlWordDef; 6] = [
    ControlWordDef {
        word: 0x4D5,
        name: "CS1",
        meaning: "acknowledgement (alternating CS1/CS2; repeat means request)",
    },
    ControlWordDef {
        word: 0xAB2,
        name: "CS2",
        meaning: "acknowledgement (alternating CS1/CS2; repeat means request)",
    },
    ControlWordDef {
        word: 0x34B,
        name: "CS3",
        meaning: "changeover / break-in",
    },
    ControlWordDef {
        word: 0xD2C,
        name: "CS4",
        meaning: "speed change (REJECT at 200 Bd; acknowledgement/speed-up at 100 Bd)",
    },
    ControlWordDef {
        word: 0x059A,
        name: "0x059A",
        meaning: "unassigned PACTOR-1 word (observed PACTOR-3 upgrade request)",
    },
    ControlWordDef {
        word: 0x06A9,
        name: "0x06A9",
        meaning: "unassigned PACTOR-1 word (observed with status bit 4 set)",
    },
];

/// Broad category of a decoded PACTOR-1 event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PactorEventKind {
    /// A link-request / connect frame (callsign + variant).
    Connect,
    /// A 12-bit control signal (CS1..CS4 or an observed unassigned word).
    ControlSignal,
    /// A CRC-valid data packet with packet metadata.
    DataPacket,
}

impl PactorEventKind {
    /// Short stable name for display/export.
    pub fn as_str(self) -> &'static str {
        match self {
            PactorEventKind::Connect => "connect",
            PactorEventKind::ControlSignal => "control_signal",
            PactorEventKind::DataPacket => "data_packet",
        }
    }
}

impl fmt::Display for PactorEventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One decoded PACTOR-1 event.
///
/// `time_s` is the start of the frame/word's first data bit in stream time
/// (not the keying lead-in).  `fields` carries string key/value metadata
/// suitable for a monitor/log UI; `text` is populated for data packets whose
/// field could be decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct PactorEvent {
    /// Stream time of the first data bit, in seconds.
    pub time_s: f64,
    /// High-level event category.
    pub kind: PactorEventKind,
    /// Short machine-friendly label, e.g. `connect:normal`, `control:CS1`,
    /// `data:100bd`.
    pub label: String,
    /// Human-readable one-line summary.
    pub summary: String,
    /// Decoded metadata as `(key, value)` pairs.
    pub fields: Vec<(String, String)>,
    /// Decoded payload text for a data packet, when available.
    pub text: Option<String>,
    /// Symbol rate of the packet/frame (100 or 200 Bd; a dual-rate connect
    /// frame reports 100 for its address section).
    pub baud: Option<u16>,
    /// `Some(true)` when the received shift is inverted relative to the
    /// documented Mark=1400 Hz / bit 1 convention; `Some(false)` for normal.
    pub shift_inverted: Option<bool>,
    /// Bit errors corrected in a control signal (this monitor requires an
    /// exact codeword match, so this is `Some(0)` for control events).
    pub bit_errors: Option<u8>,
}

impl PactorEvent {
    /// Look up a string field by key.
    pub fn field(&self, key: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Coarse PACTOR-1 link state tracked from CRC-valid monitor events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PactorLinkPhase {
    /// No connect or ARQ activity observed yet.
    Idle,
    /// A link request frame was seen; ARQ handshake not yet confirmed.
    Linking,
    /// CRC-valid control acknowledgements or data packets confirm an active link.
    Connected,
}

impl PactorLinkPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            PactorLinkPhase::Idle => "idle",
            PactorLinkPhase::Linking => "linking",
            PactorLinkPhase::Connected => "connected",
        }
    }
}

/// PACTOR-1 ARQ / link summary maintained by [`PactorSession`].
#[derive(Clone, Debug, PartialEq)]
pub struct PactorLinkState {
    pub phase: PactorLinkPhase,
    pub variant: Option<String>,
    pub peer: Option<String>,
    pub role: Option<String>,
    pub last_control_word: Option<String>,
    pub last_packet_counter: Option<u8>,
    pub last_packet_baud: Option<u16>,
    pub last_data_type: Option<String>,
    pub acknowledgements: u32,
    pub repeat_requests: u32,
    pub data_packets: u32,
    pub packet_repeats: u32,
    pub out_of_sequence: u32,
    pub break_ins: u32,
    pub speed_changes: u32,
    pub connected_at_s: Option<f64>,
    pub last_time_s: Option<f64>,
}

impl Default for PactorLinkState {
    fn default() -> Self {
        Self {
            phase: PactorLinkPhase::Idle,
            variant: None,
            peer: None,
            role: None,
            last_control_word: None,
            last_packet_counter: None,
            last_packet_baud: None,
            last_data_type: None,
            acknowledgements: 0,
            repeat_requests: 0,
            data_packets: 0,
            packet_repeats: 0,
            out_of_sequence: 0,
            break_ins: 0,
            speed_changes: 0,
            connected_at_s: None,
            last_time_s: None,
        }
    }
}

/// Stateful PACTOR-1 link/ARQ annotator.
///
/// Feed each decoded [`PactorEvent`] to [`observe`](Self::observe); it updates
/// the link summary and returns the monitor annotation fields (control
/// alternation, CS3/CS4 meaning, data packet sequence and link state) to add
/// to the event.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PactorSession {
    state: PactorLinkState,
}

impl PactorSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn state(&self) -> &PactorLinkState {
        &self.state
    }

    pub fn observe(&mut self, event: &PactorEvent) -> Vec<(String, String)> {
        let mut annot = Vec::new();
        self.state.last_time_s = Some(event.time_s);
        match event.kind {
            PactorEventKind::Connect => {
                self.reset();
                self.state.last_time_s = Some(event.time_s);
                self.state.phase = PactorLinkPhase::Linking;
                self.state.variant = event.field("variant").map(str::to_owned);
                self.state.peer = event.field("called_call").map(str::to_owned);
                self.state.role = event.field("role").map(str::to_owned);
                annot.push((
                    "Link state".to_owned(),
                    self.state.phase.as_str().to_owned(),
                ));
                if let Some(peer) = &self.state.peer {
                    annot.push(("Peer".to_owned(), peer.clone()));
                }
                if let Some(variant) = &self.state.variant {
                    annot.push(("Variant".to_owned(), variant.clone()));
                }
                return annot;
            }
            PactorEventKind::ControlSignal => {
                if let Some(word) = event.field("word") {
                    match word {
                        "CS1" | "CS2" => {
                            let note = if self.state.last_control_word.as_deref() == Some(word) {
                                self.state.repeat_requests += 1;
                                "repeat (repeat request)"
                            } else if matches!(
                                self.state.last_control_word.as_deref(),
                                Some("CS1" | "CS2")
                            ) {
                                self.state.acknowledgements += 1;
                                "alternating acknowledgement"
                            } else {
                                self.state.acknowledgements += 1;
                                "acknowledgement"
                            };
                            annot.push(("Alternation".to_owned(), note.to_owned()));
                            if self.state.phase != PactorLinkPhase::Connected {
                                self.state.phase = PactorLinkPhase::Connected;
                                self.state.connected_at_s = Some(event.time_s);
                            }
                        }
                        "CS3" => {
                            self.state.break_ins += 1;
                            annot.push(("Meaning".to_owned(), "changeover / break-in".to_owned()));
                        }
                        "CS4" => {
                            self.state.speed_changes += 1;
                            annot.push(("Meaning".to_owned(), "speed change".to_owned()));
                        }
                        _ => {}
                    }
                    self.state.last_control_word = Some(word.to_owned());
                }
                annot.push((
                    "Link state".to_owned(),
                    self.state.phase.as_str().to_owned(),
                ));
            }
            PactorEventKind::DataPacket => {
                if self.state.phase != PactorLinkPhase::Connected {
                    self.state.phase = PactorLinkPhase::Connected;
                    self.state.connected_at_s = Some(event.time_s);
                }
                self.state.data_packets += 1;
                if let Some(counter) = event
                    .field("packet_counter")
                    .and_then(|v| v.parse::<u8>().ok())
                {
                    let note = match self.state.last_packet_counter {
                        None => "first",
                        Some(prev) if prev == counter => {
                            self.state.packet_repeats += 1;
                            "repeat"
                        }
                        Some(prev) if (prev + 1) & 3 == counter => "next",
                        Some(_) => {
                            self.state.out_of_sequence += 1;
                            "out of sequence"
                        }
                    };
                    self.state.last_packet_counter = Some(counter);
                    annot.push(("Sequence".to_owned(), note.to_owned()));
                }
                if let Some(baud) = event.baud {
                    self.state.last_packet_baud = Some(baud);
                }
                if let Some(dtype) = event.field("data_type") {
                    self.state.last_data_type = Some(dtype.to_owned());
                }
                annot.push((
                    "Link state".to_owned(),
                    self.state.phase.as_str().to_owned(),
                ));
            }
        }
        annot
    }
}

/// Incremental PACTOR-1 audio monitor./// Incremental PACTOR-1 audio monitor.
///
/// Feed real audio with [`push`](Self::push).  The decoder works on 1 ms
/// blocks internally and emits events once a burst has ended (or when
/// [`flush`](Self::flush) is called at end of stream).
#[derive(Debug, Clone)]
pub struct PactorDecoder {
    sample_rate: f64,
    block_len: usize,
    quiet_blocks_needed: usize,
    pre_roll_max: usize,
    max_segment_samples: usize,
    pending: Vec<f32>,
    pending_start: u64,
    pre_roll: Vec<f32>,
    seg_buf: Vec<f32>,
    seg_start: u64,
    in_segment: bool,
    quiet_blocks: usize,
    noise_floor: f32,
    /// End of the previously scanned segment; overlap replay skips events
    /// whose frames ended inside already-reported audio.
    scanned_through: u64,
    /// False when `new` was given an unsupported sample rate; such a decoder
    /// consumes input and emits nothing instead of panicking.
    enabled: bool,
}

impl PactorDecoder {
    /// Create a decoder for real audio sampled at `sample_rate` Hz, or an
    /// error when the rate is unsupported.
    ///
    /// The PACTOR-1 tones need a sample rate above 3200 Hz and finite; 8000 Hz
    /// is the usual monitor rate.
    pub fn try_new(sample_rate: f64) -> Result<Self, String> {
        if !(sample_rate.is_finite() && sample_rate > 3200.0) {
            return Err(format!(
                "PactorDecoder sample_rate must be finite and > 3200 Hz (got {sample_rate})"
            ));
        }
        Ok(Self::build(sample_rate, true))
    }

    /// Create a decoder for real audio sampled at `sample_rate` Hz.
    ///
    /// Unsupported rates produce a disabled decoder that emits no events;
    /// use [`Self::try_new`] to reject them explicitly.
    pub fn new(sample_rate: f64) -> Self {
        match Self::try_new(sample_rate) {
            Ok(decoder) => decoder,
            Err(_) => Self::build(8_000.0, false),
        }
    }

    fn build(sample_rate: f64, enabled: bool) -> Self {
        let block_len = ((sample_rate * 0.001).round() as usize).max(1);
        let pre_roll_max = block_len * 15; // 15 ms of pre-onset audio
        let max_segment_samples = ((sample_rate * 6.0).round() as usize).max(block_len * 16);
        Self {
            enabled,
            sample_rate,
            block_len,
            quiet_blocks_needed: 5, // 5 ms of quiet closes a burst
            pre_roll_max,
            max_segment_samples,
            pending: Vec::new(),
            pending_start: 0,
            pre_roll: Vec::new(),
            seg_buf: Vec::new(),
            seg_start: 0,
            in_segment: false,
            quiet_blocks: 0,
            noise_floor: 0.0,
            scanned_through: 0,
        }
    }

    /// Sample rate configured for this decoder.
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Whether the decoder was created with a supported sample rate.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Push a chunk of real audio samples, returning events that completed
    /// during this call.
    pub fn push(&mut self, samples: &[f32]) -> Vec<PactorEvent> {
        if !self.enabled {
            return Vec::new();
        }
        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();
        let mut offset = 0usize;
        while self.pending.len() - offset >= self.block_len {
            let end = offset + self.block_len;
            let block: Vec<f32> = self.pending[offset..end].to_vec();
            let gstart = self.pending_start + offset as u64;
            self.process_block(&block, gstart, &mut out);
            offset = end;
        }
        if offset > 0 {
            self.pending.drain(..offset);
            self.pending_start += offset as u64;
        }
        out
    }

    /// Flush a trailing burst at end of stream, returning any events found.
    pub fn flush(&mut self) -> Vec<PactorEvent> {
        if !self.enabled {
            return Vec::new();
        }
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let block: Vec<f32> = self.pending.drain(..).collect();
            let gstart = self.pending_start;
            self.pending_start += block.len() as u64;
            self.process_block(&block, gstart, &mut out);
        }
        if self.in_segment {
            self.finalize_segment(&mut out);
        }
        out
    }

    fn process_block(&mut self, block: &[f32], global_start: u64, out: &mut Vec<PactorEvent>) {
        let rms = block_rms(block);
        let threshold = (self.noise_floor * 4.0).max(0.0015);
        if !self.in_segment {
            if rms > threshold {
                self.seg_buf.clear();
                self.seg_buf.extend_from_slice(&self.pre_roll);
                self.seg_start = global_start.saturating_sub(self.pre_roll.len() as u64);
                self.pre_roll.clear();
                self.seg_buf.extend_from_slice(block);
                self.in_segment = true;
                self.quiet_blocks = 0;
            } else {
                // Slow noise-floor tracker, capped so band noise does not
                // make the detector deaf to ordinary signals.
                self.noise_floor = (self.noise_floor * 0.98 + rms * 0.02).min(0.005);
                self.pre_roll.extend_from_slice(block);
                if self.pre_roll.len() > self.pre_roll_max {
                    let drop = self.pre_roll.len() - self.pre_roll_max;
                    self.pre_roll.drain(..drop);
                }
            }
        } else {
            self.seg_buf.extend_from_slice(block);
            if rms < threshold * 0.5 {
                self.quiet_blocks += 1;
            } else {
                self.quiet_blocks = 0;
            }
            if self.seg_buf.len() >= self.max_segment_samples
                && self.quiet_blocks < self.quiet_blocks_needed
            {
                // Hard cut of a still-active carrier: carry one maximum frame
                // duration into the next segment so a frame straddling the cut
                // is still present whole.  Events ending in the already-scanned
                // region are filtered when the next segment is scanned.
                self.cut_segment(out);
            } else if self.quiet_blocks >= self.quiet_blocks_needed
                || self.seg_buf.len() >= self.max_segment_samples
            {
                self.finalize_segment(out);
            }
        }
    }

    fn cut_segment(&mut self, out: &mut Vec<PactorEvent>) {
        let seg = std::mem::take(&mut self.seg_buf);
        let seg_start = self.seg_start;
        let seg_end = seg_start + seg.len() as u64;
        if !seg.is_empty() {
            scan_segment(&seg, seg_start, self.sample_rate, out, self.scanned_through);
        }
        self.scanned_through = self.scanned_through.max(seg_end);
        let overlap = (0.960 * self.sample_rate).ceil() as usize + self.block_len * 2;
        let keep = overlap.min(seg.len());
        let split = seg.len().saturating_sub(keep);
        self.seg_buf = seg[split..].to_vec();
        self.seg_start = seg_start + split as u64;
        self.quiet_blocks = 0;
        self.pre_roll.clear();
    }

    fn finalize_segment(&mut self, out: &mut Vec<PactorEvent>) {
        let seg = std::mem::take(&mut self.seg_buf);
        let seg_start = self.seg_start;
        let seg_end = seg_start + seg.len() as u64;
        self.in_segment = false;
        self.quiet_blocks = 0;
        self.pre_roll.clear();
        if !seg.is_empty() {
            scan_segment(&seg, seg_start, self.sample_rate, out, self.scanned_through);
        }
        self.scanned_through = self.scanned_through.max(seg_end);
    }
}

fn block_rms(block: &[f32]) -> f32 {
    if block.is_empty() {
        return 0.0;
    }
    let sum: f64 = block.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum / block.len() as f64).sqrt() as f32
}

// ---------------------------------------------------------------------------
// CRC-16/X.25 (polynomial 0x1021 reflected / 0x8408, init 0xFFFF, xorout
// 0xFFFF; bits enter LSB-first).
// ---------------------------------------------------------------------------

/// CRC-16/X.25 over `data`.
pub fn crc16_x25(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0x8408;
            } else {
                crc >>= 1;
            }
        }
    }
    crc ^ 0xFFFF
}

// ---------------------------------------------------------------------------
// Tone matched-filter prefix sums and bit-level decode.
// ---------------------------------------------------------------------------

struct TonePrefix {
    n: usize,
    im: Vec<f64>,
    qm: Vec<f64>,
    is: Vec<f64>,
    qs: Vec<f64>,
    e: Vec<f64>,
}

impl TonePrefix {
    fn new(samples: &[f32], fs: f64) -> Self {
        let n = samples.len();
        let mut im = vec![0.0; n + 1];
        let mut qm = vec![0.0; n + 1];
        let mut is = vec![0.0; n + 1];
        let mut qs = vec![0.0; n + 1];
        let mut e = vec![0.0; n + 1];

        let wm = -2.0 * PI * MARK_HZ / fs;
        let ws = -2.0 * PI * SPACE_HZ / fs;
        let (cwm, swm) = (wm.cos(), wm.sin());
        let (cws, sws) = (ws.cos(), ws.sin());
        let (mut cm, mut sm) = (1.0f64, 0.0f64);
        let (mut cs, mut ss) = (1.0f64, 0.0f64);

        for (i, &sample) in samples.iter().enumerate() {
            let x = sample as f64;
            im[i + 1] = im[i] + x * cm;
            qm[i + 1] = qm[i] + x * sm;
            is[i + 1] = is[i] + x * cs;
            qs[i + 1] = qs[i] + x * ss;
            e[i + 1] = e[i] + x * x;

            let ncm = cm * cwm - sm * swm;
            let nsm = sm * cwm + cm * swm;
            cm = ncm;
            sm = nsm;
            let ncs = cs * cws - ss * sws;
            let nss = ss * cws + cs * sws;
            cs = ncs;
            ss = nss;
        }
        Self {
            n,
            im,
            qm,
            is,
            qs,
            e,
        }
    }

    fn len(&self) -> usize {
        self.n
    }

    fn bit_bounds(
        &self,
        start: usize,
        bit_index: usize,
        bit_period: f64,
    ) -> Option<(usize, usize)> {
        let a = (start as f64 + bit_index as f64 * bit_period).round() as usize;
        let b = (start as f64 + (bit_index + 1) as f64 * bit_period).round() as usize;
        if b > self.n || a >= b {
            None
        } else {
            Some((a, b))
        }
    }

    /// Return `(bit_is_one, relative_margin)` for the bit interval `[a, b)`.
    fn bit_at(&self, a: usize, b: usize) -> (bool, f64) {
        let im = self.im[b] - self.im[a];
        let qm = self.qm[b] - self.qm[a];
        let is = self.is[b] - self.is[a];
        let qs = self.qs[b] - self.qs[a];
        let em = im * im + qm * qm;
        let es = is * is + qs * qs;
        let bit = em > es;
        let margin = (em - es).abs() / (em + es + 1e-12);
        (bit, margin)
    }

    fn mean_square(&self, a: usize, b: usize) -> f64 {
        let a = a.min(self.n);
        let b = b.min(self.n);
        if b <= a {
            return 0.0;
        }
        (self.e[b] - self.e[a]) / (b - a) as f64
    }

    /// Mean square over `[a, b)`, treating samples past the segment end as
    /// zero (the carrier has stopped when the recording stops).
    fn mean_square_clamped(&self, a: usize, b: usize) -> f64 {
        if b <= a {
            return 0.0;
        }
        let a2 = a.min(self.n);
        let b2 = b.min(self.n);
        let sum = if b2 > a2 {
            self.e[b2] - self.e[a2]
        } else {
            0.0
        };
        sum / (b - a) as f64
    }
}

/// Decode one byte (8 bits, LSB first) starting at `bit_index * bit_period`
/// samples after `start`.  Returns `(byte, summed_margin)`.
fn decode_byte(
    prefix: &TonePrefix,
    start: usize,
    bit_index: usize,
    bit_period: f64,
) -> Option<(u8, f64)> {
    let mut byte = 0u8;
    let mut margin = 0.0;
    for j in 0..8 {
        let (a, b) = prefix.bit_bounds(start, bit_index + j, bit_period)?;
        let (bit, m) = prefix.bit_at(a, b);
        if bit {
            byte |= 1u8 << j;
        }
        margin += m;
    }
    Some((byte, margin))
}

fn valid_call_char(b: u8) -> bool {
    0x2C < b && b <= 0x5A
}

fn hex_bytes(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for (i, b) in data.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{:02X}", b));
    }
    s
}

// ---------------------------------------------------------------------------
// Canonical symbol -> code table for the base plain-Huffman tree.
//
// Derived by walking the published base decoding tree from the SCS PACTOR
// protocol description §12, pp. 22-41 (the tree printed for PACTOR-1/2/3/4;
// here represented as the resulting 128-symbol code set).  Each entry is
// `(code, length)`; bits are consumed LSB-first within each byte and the
// first transmitted bit is the most significant bit of `code`.
// ---------------------------------------------------------------------------
const HUFFMAN_CODES: [(u16, u8); 128] = [
    (0x79C6, 15),
    (0x79C5, 15),
    (0x79C4, 15),
    (0x79C3, 15),
    (0x79C2, 15),
    (0x79C1, 15),
    (0x79C0, 15),
    (0x787F, 15),
    (0x787E, 15),
    (0x787D, 15),
    (0x000D, 6),
    (0x787C, 15),
    (0x787B, 15),
    (0x000C, 6),
    (0x787A, 15),
    (0x7879, 15),
    (0x7877, 15),
    (0x7876, 15),
    (0x7875, 15),
    (0x7874, 15),
    (0x7873, 15),
    (0x7872, 15),
    (0x7871, 15),
    (0x7870, 15),
    (0x786F, 15),
    (0x786E, 15),
    (0x79C7, 15),
    (0x786D, 15),
    (0x0319, 10),
    (0x786C, 15),
    (0x7878, 15),
    (0x637F, 15),
    (0x0002, 2),
    (0x079D, 11),
    (0x0C6C, 12),
    (0x051B, 13),
    (0x02B9, 13),
    (0x0C6D, 12),
    (0x0F39, 12),
    (0x0C6E, 12),
    (0x019B, 9),
    (0x019C, 9),
    (0x028C, 12),
    (0x0F3E, 12),
    (0x0065, 7),
    (0x00AF, 11),
    (0x0064, 7),
    (0x079E, 11),
    (0x00C7, 8),
    (0x0050, 9),
    (0x005A, 10),
    (0x005B, 10),
    (0x005C, 10),
    (0x0055, 10),
    (0x005D, 10),
    (0x005E, 10),
    (0x005F, 10),
    (0x0052, 10),
    (0x0147, 11),
    (0x3C34, 14),
    (0x02BA, 13),
    (0x03C2, 10),
    (0x0F3F, 12),
    (0x0335, 10),
    (0x02B8, 13),
    (0x0029, 8),
    (0x00CF, 8),
    (0x00F1, 8),
    (0x000D, 7),
    (0x00C0, 8),
    (0x00CC, 8),
    (0x00A7, 11),
    (0x00A2, 10),
    (0x00F2, 8),
    (0x0306, 10),
    (0x0334, 10),
    (0x019D, 9),
    (0x01EA, 9),
    (0x01E0, 9),
    (0x0028, 9),
    (0x002C, 9),
    (0x03D7, 10),
    (0x0182, 9),
    (0x007B, 7),
    (0x00F4, 8),
    (0x0307, 10),
    (0x0318, 10),
    (0x0054, 10),
    (0x02BB, 13),
    (0x0A35, 14),
    (0x01E6, 9),
    (0x1468, 15),
    (0x3C35, 14),
    (0x1469, 15),
    (0x637E, 15),
    (0x0F0C, 12),
    (0x637D, 15),
    (0x0008, 5),
    (0x0006, 7),
    (0x0013, 6),
    (0x0007, 5),
    (0x0003, 3),
    (0x0007, 7),
    (0x0007, 6),
    (0x0004, 6),
    (0x000D, 4),
    (0x00A6, 11),
    (0x0015, 7),
    (0x0002, 6),
    (0x000B, 6),
    (0x0005, 4),
    (0x0012, 6),
    (0x00C2, 8),
    (0x03D6, 10),
    (0x000E, 4),
    (0x0004, 5),
    (0x0000, 5),
    (0x001F, 5),
    (0x00C3, 8),
    (0x000C, 7),
    (0x031A, 10),
    (0x0056, 10),
    (0x0062, 7),
    (0x637C, 15),
    (0x637B, 15),
    (0x637A, 15),
    (0x6379, 15),
    (0x6378, 15),
];

fn huffman_symbol(acc: u16, len: u8) -> Option<u8> {
    for (sym, &(code, code_len)) in HUFFMAN_CODES.iter().enumerate() {
        if code_len == len && code == acc {
            return Some(sym as u8);
        }
    }
    None
}

// Standard IBM code page 437 high half (bytes 0x80..=0xFF).
const CP437_HIGH: [char; 128] = [
    '\u{00C7}', '\u{00FC}', '\u{00E9}', '\u{00E2}', '\u{00E4}', '\u{00E0}', '\u{00E5}', '\u{00E7}',
    '\u{00EA}', '\u{00EB}', '\u{00E8}', '\u{00EF}', '\u{00EE}', '\u{00EC}', '\u{00C4}', '\u{00C5}',
    '\u{00C9}', '\u{00E6}', '\u{00C6}', '\u{00F4}', '\u{00F6}', '\u{00F2}', '\u{00FB}', '\u{00F9}',
    '\u{00FF}', '\u{00D6}', '\u{00DC}', '\u{00A2}', '\u{00A3}', '\u{00A5}', '\u{20A7}', '\u{0192}',
    '\u{00E1}', '\u{00ED}', '\u{00F3}', '\u{00FA}', '\u{00F1}', '\u{00D1}', '\u{00AA}', '\u{00BA}',
    '\u{00BF}', '\u{2310}', '\u{00AC}', '\u{00BD}', '\u{00BC}', '\u{00A1}', '\u{00AB}', '\u{00BB}',
    '\u{2591}', '\u{2592}', '\u{2593}', '\u{2502}', '\u{2524}', '\u{2561}', '\u{2562}', '\u{2556}',
    '\u{2555}', '\u{2563}', '\u{2551}', '\u{2557}', '\u{255D}', '\u{255C}', '\u{255B}', '\u{2510}',
    '\u{2514}', '\u{2534}', '\u{252C}', '\u{251C}', '\u{2500}', '\u{253C}', '\u{255E}', '\u{255F}',
    '\u{255A}', '\u{2554}', '\u{2569}', '\u{2566}', '\u{2560}', '\u{2550}', '\u{256C}', '\u{2567}',
    '\u{2568}', '\u{2564}', '\u{2565}', '\u{2559}', '\u{2558}', '\u{2552}', '\u{2553}', '\u{256B}',
    '\u{256A}', '\u{2518}', '\u{250C}', '\u{2588}', '\u{2584}', '\u{258C}', '\u{2590}', '\u{2580}',
    '\u{03B1}', '\u{00DF}', '\u{0393}', '\u{03C0}', '\u{03A3}', '\u{03C3}', '\u{00B5}', '\u{03C4}',
    '\u{03A6}', '\u{0398}', '\u{03A9}', '\u{03B4}', '\u{221E}', '\u{03C6}', '\u{03B5}', '\u{2229}',
    '\u{2261}', '\u{00B1}', '\u{2265}', '\u{2264}', '\u{2320}', '\u{2321}', '\u{00F7}', '\u{2248}',
    '\u{00B0}', '\u{2219}', '\u{00B7}', '\u{221A}', '\u{207F}', '\u{00B2}', '\u{25A0}', '\u{00A0}',
];

fn cp437_char(b: u8) -> char {
    if b < 0x80 {
        char::from(b)
    } else {
        CP437_HIGH[(b - 0x80) as usize]
    }
}

/// PACTOR-1 coded symbols 0x0E..0x17 denote German umlauts below PACTOR-3;
/// other symbols are the CP437 character set.
fn pactor1_symbol_char(sym: u8) -> char {
    match sym {
        0x0E => 'ä',
        0x0F => 'ö',
        0x10 => 'ü',
        0x14 => 'Ä',
        0x15 => 'Ö',
        0x16 => 'Ü',
        0x17 => 'ß',
        _ => cp437_char(sym),
    }
}

fn decode_ascii_field(field: &[u8]) -> String {
    let mut out = String::new();
    for &b in field {
        if b == 0x1E {
            // IDLE symbol; pure idle fill decodes to an empty string.
            continue;
        }
        out.push(pactor1_symbol_char(b));
    }
    out
}

fn decode_huffman_field(field: &[u8], swapped: bool) -> String {
    let mut out = String::new();
    let mut acc = 0u16;
    let mut len = 0u8;
    'stream: for &byte in field {
        for j in 0..8 {
            let bit = (byte >> j) & 1;
            acc = (acc << 1) | bit as u16;
            len += 1;
            if len > 15 {
                // A complete prefix code cannot exceed 15 bits; stop on a
                // malformed stream rather than looping forever.
                break 'stream;
            }
            if let Some(sym) = huffman_symbol(acc, len) {
                if sym != 0x1E {
                    let mut s = sym;
                    if swapped && s.is_ascii_alphabetic() {
                        s ^= 0x20;
                    }
                    out.push(pactor1_symbol_char(s));
                }
                acc = 0;
                len = 0;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Frame scanners.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Connect,
    Control,
    Data100,
    Data200,
}

#[derive(Debug, Clone)]
struct Candidate {
    start: usize,
    end: usize,
    score: f64,
    family: Family,
    event: PactorEvent,
}

fn non_max_suppress(mut cands: Vec<Candidate>, fs: f64) -> Vec<Candidate> {
    if cands.len() <= 1 {
        return cands;
    }
    cands.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.start.cmp(&b.start))
    });
    let mut accepted: Vec<Candidate> = Vec::new();
    for c in cands {
        let radius = match c.family {
            Family::Control => 0.050 * fs,
            Family::Connect | Family::Data100 | Family::Data200 => 0.300 * fs,
        };
        if accepted
            .iter()
            .any(|a| a.family == c.family && (a.start as f64 - c.start as f64).abs() < radius)
        {
            continue;
        }
        accepted.push(c);
    }
    accepted.sort_by_key(|c| c.start);
    accepted
}

fn scan_segment(
    seg: &[f32],
    seg_start: u64,
    fs: f64,
    out: &mut Vec<PactorEvent>,
    scanned_through: u64,
) {
    let prefix = TonePrefix::new(seg, fs);
    let mut accepted: Vec<Candidate> = Vec::new();
    accepted.extend(scan_connect_frames(&prefix, fs, seg_start));
    accepted.extend(scan_data_packets(&prefix, fs, seg_start));

    let frame_spans: Vec<(usize, usize)> = accepted
        .iter()
        .filter(|c| {
            matches!(
                c.family,
                Family::Connect | Family::Data100 | Family::Data200
            )
        })
        .map(|c| (c.start, c.end))
        .collect();
    accepted.extend(scan_control_signals(
        &prefix,
        seg,
        fs,
        seg_start,
        &frame_spans,
    ));

    accepted.sort_by_key(|c| c.start);
    for c in accepted {
        if seg_start + c.end as u64 > scanned_through {
            out.push(c.event);
        }
    }
}

fn parse_a_chars(bytes: &[u8], longpath: bool) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    let mut chars = String::new();
    let mut first = true;
    let mut padded = false;
    for &b in bytes {
        if padded {
            if b != 0x0F {
                return None;
            }
            continue;
        }
        if b == 0x0F {
            padded = true;
            continue;
        }
        let c = if first && longpath { b ^ 0xFF } else { b };
        if !valid_call_char(c) {
            return None;
        }
        chars.push(c as char);
        first = false;
    }
    if chars.is_empty() { None } else { Some(chars) }
}

fn parse_branch_a_address(addr: &[u8; 9]) -> Option<(String, bool)> {
    if addr[0] != 0x55 {
        return None;
    }
    if let Some(call) = parse_a_chars(&addr[1..9], false) {
        return Some((call, false));
    }
    if let Some(call) = parse_a_chars(&addr[1..9], true) {
        return Some((call, true));
    }
    None
}

fn scan_connect_a(prefix: &TonePrefix, fs: f64, seg_start: u64) -> Vec<Candidate> {
    let n = prefix.len();
    let p100 = fs / 100.0;
    let p200 = fs / 200.0;
    let frame_len = (0.960 * fs).round() as usize;
    if n < frame_len {
        return Vec::new();
    }
    let max_s = n - frame_len;
    let mut cands = Vec::new();

    for s in 0..=max_s {
        let Some((first, m0)) = decode_byte(prefix, s, 0, p100) else {
            continue;
        };
        if first != 0x55 && first != 0xAA {
            continue;
        }
        let orient = if first == 0xAA { 0xFFu8 } else { 0x00u8 };
        let mut bytes = [0u8; 9];
        bytes[0] = first ^ orient;
        if bytes[0] != 0x55 {
            continue;
        }
        let mut margin = m0;
        let mut ok = true;
        for i in 1..9 {
            match decode_byte(prefix, s, i * 8, p100) {
                Some((b, m)) => {
                    bytes[i] = b ^ orient;
                    margin += m;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let Some((callsign, longpath)) = parse_branch_a_address(&bytes) else {
            continue;
        };

        let red_start = (s as f64 + 72.0 * p100).round() as usize;
        let mut red = [0u8; 6];
        for i in 0..6 {
            match decode_byte(prefix, red_start, i * 8, p200) {
                Some((b, m)) => {
                    red[i] = b ^ orient;
                    margin += m;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let red_ok = if longpath {
            red[0] == (bytes[1] ^ 0xFF) && red[1..6] == bytes[2..7]
        } else {
            red[..6] == bytes[1..7]
        };
        if !red_ok {
            continue;
        }

        let shift = if orient == 0 { "normal" } else { "inverted" };
        let variant = if longpath {
            "Longpath Call"
        } else {
            "Normal Call"
        };
        let label = if longpath {
            "connect:longpath"
        } else {
            "connect:normal"
        };
        let time_s = (seg_start + s as u64) as f64 / fs;
        let summary = format!(
            "{} to {} (PACTOR-1 link request, 100 Bd + 200 Bd redundancy, shift {})",
            variant, callsign, shift
        );
        let mut fields = vec![
            ("variant".to_string(), variant.to_string()),
            ("called_call".to_string(), callsign.clone()),
            ("callsign".to_string(), callsign.clone()),
            ("calling_call".to_string(), String::new()),
            (
                "role".to_string(),
                "called/slave station; caller is not encoded in the PACTOR-1 link request"
                    .to_string(),
            ),
            ("address_hex".to_string(), hex_bytes(&bytes)),
            ("redundancy_hex".to_string(), hex_bytes(&red)),
            ("redundancy_ok".to_string(), "true".to_string()),
            ("baud".to_string(), "100+200".to_string()),
            ("shift".to_string(), shift.to_string()),
        ];
        fields.push(("shift_inverted".to_string(), (orient != 0).to_string()));
        let event = PactorEvent {
            time_s,
            kind: PactorEventKind::Connect,
            label: label.to_string(),
            summary,
            fields,
            text: None,
            baud: Some(100),
            shift_inverted: Some(orient != 0),
            bit_errors: Some(0),
        };
        let end = (s as f64 + 0.960 * fs).round() as usize;
        cands.push(Candidate {
            start: s,
            end,
            score: margin,
            family: Family::Connect,
            event,
        });
    }
    cands
}

#[cfg(test)]
fn branch_b_bytes(call: &str, kind_mask: u8) -> Option<[u8; 11]> {
    let upper = call.to_ascii_uppercase();
    if upper.is_empty() || upper.len() > 8 {
        return None;
    }
    if upper.bytes().any(|c| !(0x20 < c && c <= 0x5F)) {
        return None;
    }
    // Eight-character address field: the callsign repeated cyclically
    // separated by a single space, e.g. K6SDR -> "K6SDR K6".
    let mut field = [b' '; 8];
    let cycle = upper.len() + 1;
    let ub = upper.as_bytes();
    for (i, slot) in field.iter_mut().enumerate() {
        let pos = i % cycle;
        *slot = if pos < ub.len() { ub[pos] } else { b' ' };
    }
    let mut v: u64 = 0;
    for (k, &c) in field.iter().enumerate() {
        v |= ((c - 0x20) as u64) << (6 * k);
    }
    let mut b = [0u8; 8];
    for i in 0..6 {
        b[i] = ((v >> (8 * i)) & 0xFF) as u8;
    }
    let fcs = crc16_x25(&b[0..6]);
    b[6] = (fcs & 0xFF) as u8;
    b[7] = (fcs >> 8) as u8;
    let c6 = !b[6];
    let c7 = !b[7];
    let form = [
        b[0] ^ c6,
        b[1] ^ c7,
        b[2] ^ b[6],
        b[3] ^ b[7],
        b[4] ^ c6,
        b[5] ^ c7,
        c6,
        c7,
        b[6],
        b[7],
        c6,
    ];
    let mut out = [0u8; 11];
    for i in 0..11 {
        out[i] = form[i] ^ kind_mask;
    }
    Some(out)
}

/// Encode a branch-B connect frame (Robust Call / Free Signal) on-air bytes.
/// Used by the synthetic tests; not part of the receive path.
#[cfg(test)]
fn encode_branch_b(call: &str, kind: &str) -> Option<[u8; 11]> {
    let mask = match kind {
        "robust" => 0x00,
        "fs_normal" => 0x55,
        "fs_encrypted" => 0x0F,
        _ => return None,
    };
    branch_b_bytes(call, mask)
}

fn parse_branch_b_address(payload: &[u8]) -> Option<String> {
    if payload.len() < 6 {
        return None;
    }
    let mut v: u64 = 0;
    for i in 0..6 {
        v |= (payload[i] as u64) << (8 * i);
    }
    let mut out = String::new();
    for k in 0..8 {
        let c = (((v >> (6 * k)) & 0x3F) as u8) + 0x20;
        if c == 0x20 {
            break;
        }
        if !valid_call_char(c) {
            return None;
        }
        out.push(c as char);
    }
    if out.is_empty() { None } else { Some(out) }
}

const CALL_B_KINDS: [(u8, &str, &str); 3] = [
    (0x00, "Robust Call", "connect:robust"),
    (0x55, "Free Signal Normal", "connect:free_signal_normal"),
    (
        0x0F,
        "Free Signal Encrypted",
        "connect:free_signal_encrypted",
    ),
];

fn scan_connect_b(prefix: &TonePrefix, fs: f64, seg_start: u64) -> Vec<Candidate> {
    let n = prefix.len();
    let p100 = fs / 100.0;
    let frame_len = (0.880 * fs).round() as usize;
    if n < frame_len {
        return Vec::new();
    }
    let max_s = n - frame_len;
    let mut cands = Vec::new();

    for s in 0..=max_s {
        // Cheap pre-gate from the protocol's complement relations among
        // bytes 6..10: a[6]=~a[8], a[7]=~a[9], a[6]=a[10].  These survive
        // every whitening mask and either shift polarity.
        let mut gate = [0u8; 5];
        let mut ok = true;
        for j in 0..5 {
            match decode_byte(prefix, s, 48 + j * 8, p100) {
                Some((b, _)) => gate[j] = b,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        if (gate[0] ^ gate[2]) != 0xFF || (gate[1] ^ gate[3]) != 0xFF || gate[0] != gate[4] {
            continue;
        }

        let mut raw = [0u8; 11];
        let mut margin = 0.0;
        for i in 0..11 {
            match decode_byte(prefix, s, i * 8, p100) {
                Some((b, m)) => {
                    raw[i] = b;
                    margin += m;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }

        let mut found: Option<(bool, &str, &str, String, u16)> = None;
        'tries: for &inv in &[false, true] {
            for &(mask, variant, label) in &CALL_B_KINDS {
                let flip = if inv { 0xFFu8 } else { 0x00u8 };
                let mut form = [0u8; 11];
                for i in 0..11 {
                    form[i] = raw[i] ^ mask ^ flip;
                }
                let mut b = [0u8; 8];
                b[0] = form[0] ^ form[6];
                b[1] = form[1] ^ form[7];
                b[2] = form[2] ^ form[8];
                b[3] = form[3] ^ form[9];
                b[4] = form[4] ^ form[6];
                b[5] = form[5] ^ form[7];
                b[6] = !form[6];
                b[7] = !form[7];
                let calc = crc16_x25(&b[0..6]);
                let got = u16::from_le_bytes([b[6], b[7]]);
                if calc != got {
                    continue;
                }
                if let Some(call) = parse_branch_b_address(&b[0..6]) {
                    found = Some((inv, variant, label, call, calc));
                    break 'tries;
                }
            }
        }

        if let Some((inv, variant, label, callsign, crc)) = found {
            let shift = if inv { "inverted" } else { "normal" };
            let time_s = (seg_start + s as u64) as f64 / fs;
            let summary = format!(
                "{} from {} (PACTOR-1 branch-B connect, 100 Bd, shift {}, CRC 0x{:04X})",
                variant, callsign, shift, crc
            );
            let fields = vec![
                ("variant".to_string(), variant.to_string()),
                ("called_call".to_string(), callsign.clone()),
                ("callsign".to_string(), callsign.clone()),
                ("calling_call".to_string(), String::new()),
                (
                    "role".to_string(),
                    "address ident in a branch-B connect frame; only one callsign is carried"
                        .to_string(),
                ),
                ("frame_hex".to_string(), hex_bytes(&raw)),
                ("crc".to_string(), format!("0x{:04X}", crc)),
                ("crc_ok".to_string(), "true".to_string()),
                ("baud".to_string(), "100".to_string()),
                ("shift".to_string(), shift.to_string()),
            ];
            let event = PactorEvent {
                time_s,
                kind: PactorEventKind::Connect,
                label: label.to_string(),
                summary,
                fields,
                text: None,
                baud: Some(100),
                shift_inverted: Some(inv),
                bit_errors: Some(0),
            };
            let end = (s as f64 + 0.880 * fs).round() as usize;
            cands.push(Candidate {
                start: s,
                end,
                score: margin,
                family: Family::Connect,
                event,
            });
        }
    }
    cands
}

fn scan_connect_frames(prefix: &TonePrefix, fs: f64, seg_start: u64) -> Vec<Candidate> {
    let mut cands = scan_connect_a(prefix, fs, seg_start);
    cands.extend(scan_connect_b(prefix, fs, seg_start));
    non_max_suppress(cands, fs)
}

fn scan_data_packets(prefix: &TonePrefix, fs: f64, seg_start: u64) -> Vec<Candidate> {
    let n = prefix.len();
    let mut cands = Vec::new();

    for &(baud, field_len) in &[(100u16, 8usize), (200u16, 20usize)] {
        let p = fs / baud as f64;
        let total_bytes = field_len + 4;
        let total_bits = total_bytes * 8;
        let frame_len = (total_bits as f64 * p).round() as usize;
        if n < frame_len {
            continue;
        }
        let max_s = n - frame_len;
        let family = if baud == 100 {
            Family::Data100
        } else {
            Family::Data200
        };

        for s in 0..=max_s {
            let Some((header, m0)) = decode_byte(prefix, s, 0, p) else {
                continue;
            };
            if header != 0x55 && header != 0xAA {
                continue;
            }
            let mut raw = [0u8; 24];
            raw[0] = header;
            let mut margin = m0;
            let mut ok = true;
            for i in 1..total_bytes {
                match decode_byte(prefix, s, i * 8, p) {
                    Some((b, m)) => {
                        raw[i] = b;
                        margin += m;
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }

            let mut found: Option<(bool, [u8; 24], u16)> = None;
            for inv in [false, true] {
                let flip = if inv { 0xFFu8 } else { 0x00u8 };
                let mut bytes = [0u8; 24];
                for i in 0..total_bytes {
                    bytes[i] = raw[i] ^ flip;
                }
                if bytes[0] != 0x55 && bytes[0] != 0xAA {
                    continue;
                }
                let protected = &bytes[1..1 + field_len + 1];
                let calc = crc16_x25(protected);
                let got = u16::from_le_bytes([bytes[total_bytes - 2], bytes[total_bytes - 1]]);
                if calc == got {
                    found = Some((inv, bytes, calc));
                    break;
                }
            }
            let Some((inv, bytes, crc)) = found else {
                continue;
            };

            let header = bytes[0];
            let field = &bytes[1..1 + field_len];
            let status = bytes[1 + field_len];
            let counter = status & 0x03;
            let dtype = (status >> 2) & 0x03;
            let bits_4_5 = (status >> 4) & 0x03;
            let (type_name, text) = match dtype {
                0 => ("8-bit ASCII", Some(decode_ascii_field(field))),
                1 => ("Huffman", Some(decode_huffman_field(field, false))),
                2 => ("Huffman swapped", Some(decode_huffman_field(field, true))),
                _ => ("reserved", None),
            };

            let shift = if inv { "inverted" } else { "normal" };
            let text_preview = match &text {
                Some(t) => format!("{:?}", t),
                None => "(reserved data type; no decoder)".to_string(),
            };
            let summary = format!(
                "PACTOR-1 data packet at {} Bd: header 0x{:02X}, status 0x{:02X} (counter {}, {}, bits4-5={}), text {}",
                baud, header, status, counter, type_name, bits_4_5, text_preview
            );
            let mut fields = vec![
                ("header".to_string(), format!("0x{:02X}", header)),
                ("status".to_string(), format!("0x{:02X}", status)),
                ("packet_counter".to_string(), counter.to_string()),
                ("data_type".to_string(), type_name.to_string()),
                ("data_type_code".to_string(), dtype.to_string()),
                ("bits_4_5".to_string(), bits_4_5.to_string()),
                ("packet_len".to_string(), total_bytes.to_string()),
                ("field_len".to_string(), field_len.to_string()),
                ("baud".to_string(), baud.to_string()),
                (
                    "speed_level".to_string(),
                    if baud == 100 { "1" } else { "2" }.to_string(),
                ),
                ("crc".to_string(), format!("0x{:04X}", crc)),
                ("crc_ok".to_string(), "true".to_string()),
                ("field_hex".to_string(), hex_bytes(field)),
                ("shift".to_string(), shift.to_string()),
            ];
            fields.push(("shift_inverted".to_string(), inv.to_string()));

            let time_s = (seg_start + s as u64) as f64 / fs;
            let event = PactorEvent {
                time_s,
                kind: PactorEventKind::DataPacket,
                label: format!("data:{}bd", baud),
                summary,
                fields,
                text,
                baud: Some(baud),
                shift_inverted: Some(inv),
                bit_errors: Some(0),
            };
            let end = (s as f64 + total_bits as f64 * p).round() as usize;
            cands.push(Candidate {
                start: s,
                end,
                score: margin,
                family,
                event,
            });
        }
    }
    non_max_suppress(cands, fs)
}

/// Find the nearest control word within one bit error, trying both shift
/// polarities.  Ties (other than an exact match) are rejected as ambiguous.
fn find_nearest_control_word(word: u16) -> Option<(usize, bool, u8)> {
    let mut best: Option<(usize, bool, u32)> = None;
    let mut tie = false;
    for (idx, def) in CONTROL_WORDS.iter().enumerate() {
        for inv in [false, true] {
            let target = if inv { (!def.word) & 0x0FFF } else { def.word };
            let distance = (word ^ target).count_ones();
            if distance > 1 {
                continue;
            }
            match best {
                None => {
                    best = Some((idx, inv, distance));
                    tie = false;
                }
                Some((_, _, d)) if distance < d => {
                    best = Some((idx, inv, distance));
                    tie = false;
                }
                Some((_, _, d)) if distance == d => tie = true,
                _ => {}
            }
        }
    }
    if tie {
        return None;
    }
    best.map(|(idx, inv, dist)| (idx, inv, dist as u8))
}

fn scan_control_signals(
    prefix: &TonePrefix,
    seg: &[f32],
    fs: f64,
    seg_start: u64,
    frame_spans: &[(usize, usize)],
) -> Vec<Candidate> {
    let n = seg.len();
    let p100 = fs / 100.0;
    let word_len = (12.0 * p100).round() as usize;
    if n < word_len {
        return Vec::new();
    }
    let max_s = n - word_len;
    let tail_start_off = (0.002 * fs).round() as usize;
    let tail_end_off = (0.012 * fs).round() as usize;
    let mut cands = Vec::new();

    for s in 0..=max_s {
        let mut word: u16 = 0;
        let mut margin = 0.0;
        let mut ok = true;
        for k in 0..12 {
            match prefix.bit_bounds(s, k, p100) {
                Some((a, b)) => {
                    let (bit, m) = prefix.bit_at(a, b);
                    if bit {
                        word |= 1u16 << k;
                    }
                    margin += m;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let Some((idx, inv, bit_errors)) = find_nearest_control_word(word) else {
            continue;
        };

        let end = (s as f64 + 12.0 * p100).round() as usize;
        if end > n {
            continue;
        }
        // The carrier drops at the end of the data; an alignment inside a
        // longer burst still has carrier two to twelve milliseconds later.
        let word_mse = prefix.mean_square(s, end);
        let tail_mse = prefix.mean_square_clamped(end + tail_start_off, end + tail_end_off);
        if word_mse <= 1e-12 || tail_mse >= 0.08 * word_mse {
            continue;
        }
        if frame_spans.iter().any(|&(a, b)| s < b && end > a) {
            continue;
        }

        let def = &CONTROL_WORDS[idx];
        let shift = if inv { "inverted" } else { "normal" };
        let time_s = (seg_start + s as u64) as f64 / fs;
        let summary = format!(
            "{} {} (PACTOR-1 control signal, 12 bits at 100 Bd, word 0x{:03X}, shift {}{})",
            def.name,
            def.meaning,
            def.word,
            shift,
            if bit_errors > 0 {
                format!(", {bit_errors} bit error")
            } else {
                String::new()
            }
        );
        let fields = vec![
            ("word".to_string(), def.name.to_string()),
            ("codeword".to_string(), format!("0x{:03X}", def.word)),
            ("meaning".to_string(), def.meaning.to_string()),
            ("baud".to_string(), "100".to_string()),
            ("bits".to_string(), "12".to_string()),
            ("bit_errors".to_string(), bit_errors.to_string()),
            ("shift".to_string(), shift.to_string()),
            ("shift_inverted".to_string(), inv.to_string()),
            ("assigned".to_string(), (idx < 4).to_string()),
        ];
        let event = PactorEvent {
            time_s,
            kind: PactorEventKind::ControlSignal,
            label: format!("control:{}", def.name),
            summary,
            fields,
            text: None,
            baud: Some(100),
            shift_inverted: Some(inv),
            bit_errors: Some(bit_errors),
        };
        cands.push(Candidate {
            start: s,
            end,
            score: margin / (1.0 + f64::from(bit_errors)),
            family: Family::Control,
            event,
        });
    }
    non_max_suppress(cands, fs)
}

// ---------------------------------------------------------------------------
// Tests: original synthetic FSK encoder helpers and round-trip checks.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    fn silence(ms: f64, fs: f64) -> Vec<f32> {
        vec![0.0; (ms * fs / 1000.0).round() as usize]
    }

    fn bytes_to_bits_lsb(bytes: &[u8]) -> Vec<bool> {
        let mut bits = Vec::with_capacity(bytes.len() * 8);
        for &b in bytes {
            for j in 0..8 {
                bits.push(((b >> j) & 1) != 0);
            }
        }
        bits
    }

    fn word12_to_bits(word: u16) -> Vec<bool> {
        (0..12).map(|k| ((word >> k) & 1) != 0).collect()
    }

    /// Continuously-phased FSK renderer for a sequence of `(bits, baud)`
    /// sections.  Mark = 1400 Hz (bit 1), Space = 1600 Hz (bit 0).
    fn render_sections(sections: &[(Vec<bool>, f64)], invert: bool, fs: f64, amp: f32) -> Vec<f32> {
        let mut out = Vec::new();
        let mut phase = 0.5f64;
        for (bits, baud) in sections {
            let p = fs / *baud;
            let n = ((bits.len() as f64) * p).round() as usize;
            for i in 0..n {
                let idx = ((i as f64) / p).floor() as usize;
                let bit = bits[idx.min(bits.len().saturating_sub(1))];
                let logical = if invert { !bit } else { bit };
                let freq = if logical { MARK_HZ } else { SPACE_HZ };
                out.push((amp as f64 * phase.cos()) as f32);
                phase += 2.0 * PI * freq / fs;
            }
        }
        out
    }

    fn frame_audio(sections: &[(Vec<bool>, f64)], invert: bool) -> Vec<f32> {
        let fs = 8000.0;
        let mut audio = silence(20.0, fs);
        audio.extend(render_sections(sections, invert, fs, 0.25));
        audio.extend(silence(30.0, fs));
        audio
    }

    fn connect_a_audio(call: &str, longpath: bool, invert: bool) -> Vec<f32> {
        let mut image = [0x0Fu8; 9];
        image[0] = 0x55;
        for (i, b) in call.bytes().enumerate() {
            image[1 + i] = b.to_ascii_uppercase();
        }
        let mut addr = image;
        if longpath {
            addr[1] ^= 0xFF;
        }
        let red = &image[1..7];
        let bits_addr = bytes_to_bits_lsb(&addr);
        let bits_red = bytes_to_bits_lsb(red);
        frame_audio(&[(bits_addr, 100.0), (bits_red, 200.0)], invert)
    }

    fn connect_b_audio(call: &str, kind: &str, invert: bool) -> Vec<f32> {
        let bytes = encode_branch_b(call, kind).expect("branch-B encode");
        frame_audio(&[(bytes_to_bits_lsb(&bytes), 100.0)], invert)
    }

    fn control_audio(word: u16, invert: bool) -> Vec<f32> {
        frame_audio(&[(word12_to_bits(word), 100.0)], invert)
    }

    fn make_packet(header: u8, field: &[u8], status: u8) -> Vec<u8> {
        let mut protected = field.to_vec();
        protected.push(status);
        let crc = crc16_x25(&protected);
        let mut packet = vec![header];
        packet.extend_from_slice(field);
        packet.push(status);
        packet.push((crc & 0xFF) as u8);
        packet.push((crc >> 8) as u8);
        packet
    }

    fn packet_audio(packet: &[u8], baud: f64, invert: bool) -> Vec<f32> {
        frame_audio(&[(bytes_to_bits_lsb(packet), baud)], invert)
    }

    fn huffman_field(text: &str, field_bytes: usize, swapped: bool) -> Vec<u8> {
        fn push_code(bits: &mut Vec<bool>, sym: u8) {
            let (code, len) = HUFFMAN_CODES[sym as usize];
            for k in (0..len).rev() {
                bits.push(((code >> k) & 1) != 0);
            }
        }
        let mut bits: Vec<bool> = Vec::new();
        for b in text.bytes() {
            let mut sym = b;
            if swapped && sym.is_ascii_alphabetic() {
                sym ^= 0x20;
            }
            push_code(&mut bits, sym);
        }
        let budget = field_bytes * 8;
        // Fill the rest of the field with the IDLE codeword bitstream,
        // truncated at the field boundary (as the protocol specifies).
        while bits.len() < budget {
            push_code(&mut bits, 0x1E);
        }
        bits.truncate(budget);
        let mut out = vec![0u8; field_bytes];
        for (i, &bit) in bits.iter().take(budget).enumerate() {
            if bit {
                out[i / 8] |= 1 << (i % 8);
            }
        }
        out
    }

    fn decode_all(audio: &[f32]) -> Vec<PactorEvent> {
        let mut dec = PactorDecoder::new(8000.0);
        let mut events = dec.push(audio);
        events.extend(dec.flush());
        events
    }

    #[test]
    fn huffman_code_table_is_a_complete_prefix_code() {
        // Every 0..127 symbol is present; lengths and codes are consistent
        // (no code is a prefix of another) and max length is 15.
        let mut count = 0usize;
        for s in 0..128 {
            let (code, len) = HUFFMAN_CODES[s];
            assert!(len >= 1 && len <= 15);
            assert!(code < (1u32 << len) as u16 || len == 16);
            for t in 0..128 {
                if s == t {
                    continue;
                }
                let (code2, len2) = HUFFMAN_CODES[t];
                let min_len = len.min(len2);
                assert_ne!(
                    code >> (len - min_len),
                    code2 >> (len2 - min_len),
                    "symbols {} and {} share a prefix",
                    s,
                    t
                );
            }
            count += 1;
        }
        assert_eq!(count, 128);
        assert_eq!(HUFFMAN_CODES[0x20], (0x0002, 2)); // space is a 2-bit code
        assert_eq!(HUFFMAN_CODES[0x0D], (0x000C, 6)); // CR is 6 bits
    }

    #[test]
    fn connect_normal_callsign() {
        let audio = connect_a_audio("DL6MAA", false, false);
        let events = decode_all(&audio);
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::Connect)
            .expect("connect event");
        assert_eq!(ev.field("variant"), Some("Normal Call"));
        assert_eq!(ev.field("called_call"), Some("DL6MAA"));
        assert_eq!(ev.field("callsign"), Some("DL6MAA"));
        assert_eq!(ev.field("redundancy_ok"), Some("true"));
        assert_eq!(ev.shift_inverted, Some(false));
        assert_eq!(ev.baud, Some(100));
        assert!((ev.time_s - 0.020).abs() < 0.002);
    }

    #[test]
    fn connect_full_eight_char_callsign_and_longpath() {
        let events = decode_all(&connect_a_audio("N3HYM-10", false, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::Connect)
            .expect("8-char connect");
        assert_eq!(ev.field("called_call"), Some("N3HYM-10"));
        assert_eq!(ev.field("variant"), Some("Normal Call"));

        // Inverted tone sense and Longpath first-character complement.
        let events = decode_all(&connect_a_audio("DL6MAA", true, true));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::Connect)
            .expect("longpath connect");
        assert_eq!(ev.field("variant"), Some("Longpath Call"));
        assert_eq!(ev.field("called_call"), Some("DL6MAA"));
        assert_eq!(ev.shift_inverted, Some(true));
    }

    #[test]
    fn connect_robust_and_free_signals() {
        let events = decode_all(&connect_b_audio("K6SDR", "robust", false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::Connect)
            .expect("robust connect");
        assert_eq!(ev.field("variant"), Some("Robust Call"));
        assert_eq!(ev.field("called_call"), Some("K6SDR"));
        assert_eq!(ev.shift_inverted, Some(false));

        let events = decode_all(&connect_b_audio("K6SDR", "fs_normal", true));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::Connect)
            .expect("free signal normal");
        assert_eq!(ev.field("variant"), Some("Free Signal Normal"));
        assert_eq!(ev.field("called_call"), Some("K6SDR"));
        assert_eq!(ev.shift_inverted, Some(true));

        let events = decode_all(&connect_b_audio("DL6MAA", "fs_encrypted", false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::Connect)
            .expect("free signal encrypted");
        assert_eq!(ev.field("variant"), Some("Free Signal Encrypted"));
        assert_eq!(ev.field("called_call"), Some("DL6MAA"));
    }

    #[test]
    fn control_signals_all_words_and_polarity() {
        for (word, name, assigned) in [
            (0x4D5u16, "CS1", true),
            (0xAB2, "CS2", true),
            (0x34B, "CS3", true),
            (0xD2C, "CS4", true),
            (0x059A, "0x059A", false),
            (0x06A9, "0x06A9", false),
        ] {
            let events = decode_all(&control_audio(word, false));
            let ev = events
                .iter()
                .find(|e| e.kind == PactorEventKind::ControlSignal)
                .unwrap_or_else(|| panic!("missing control event for {}", name));
            assert_eq!(ev.field("word"), Some(name));
            assert_eq!(
                ev.field("assigned"),
                Some(if assigned { "true" } else { "false" })
            );
            assert_eq!(ev.shift_inverted, Some(false));
            assert_eq!(ev.bit_errors, Some(0));
        }
        // One bit error is corrected and reported as such.
        let mut noisy = 0x4D5u16;
        noisy ^= 1 << 5;
        let events = decode_all(&control_audio(noisy, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::ControlSignal)
            .expect("one-error control signal");
        assert_eq!(ev.field("word"), Some("CS1"));
        assert_eq!(ev.field("bit_errors"), Some("1"));
        assert_eq!(ev.bit_errors, Some(1));

        let events = decode_all(&control_audio(0x4D5, true));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::ControlSignal)
            .expect("inverted CS1");
        assert_eq!(ev.field("word"), Some("CS1"));
        assert_eq!(ev.shift_inverted, Some(true));
    }

    #[test]
    fn data_ascii_packet_crc_and_fields() {
        // W4DNA's off-air 100 Bd packet documented in pactor1-data-packets.md:
        // aa 31 77 34 64 6e 61 0d 1e | 31 | 41 5b
        let packet = [
            0xAAu8, 0x31, 0x77, 0x34, 0x64, 0x6E, 0x61, 0x0D, 0x1E, 0x31, 0x41, 0x5B,
        ];
        let events = decode_all(&packet_audio(&packet, 100.0, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("data packet");
        assert_eq!(ev.field("header"), Some("0xAA"));
        assert_eq!(ev.field("status"), Some("0x31"));
        assert_eq!(ev.field("packet_counter"), Some("1"));
        assert_eq!(ev.field("data_type"), Some("8-bit ASCII"));
        assert_eq!(ev.field("crc"), Some("0x5B41"));
        assert_eq!(ev.field("crc_ok"), Some("true"));
        assert_eq!(ev.baud, Some(100));
        assert_eq!(ev.text.as_deref(), Some("1w4dna\r"));
        // Inverted shift version decodes identically with shift flag set.
        let events = decode_all(&packet_audio(&packet, 100.0, true));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("inverted data packet");
        assert_eq!(ev.field("status"), Some("0x31"));
        assert_eq!(ev.text.as_deref(), Some("1w4dna\r"));
        assert_eq!(ev.shift_inverted, Some(true));
    }

    #[test]
    fn data_huffman_roundtrip_and_200bd_packet() {
        let text = "Hello from PACTOR-1!\r";
        let field = huffman_field(text, 20, false);
        let packet = make_packet(0xAA, &field, (1 << 2) | 2);
        let events = decode_all(&packet_audio(&packet, 200.0, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("Huffman data packet");
        assert_eq!(ev.baud, Some(200));
        assert_eq!(ev.field("data_type"), Some("Huffman"));
        assert_eq!(ev.field("packet_counter"), Some("2"));
        assert_eq!(ev.field("field_len"), Some("20"));
        assert_eq!(ev.text.as_deref(), Some(text));

        // Huffman swapped: transmitted symbols are case-inverted, decoder
        // swaps them back (status type field = 10b).
        let swapped_field = huffman_field("Hello", 8, true);
        let packet = make_packet(0x55, &swapped_field, (2 << 2) | 3);
        let events = decode_all(&packet_audio(&packet, 100.0, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("swapped Huffman packet");
        assert_eq!(ev.field("data_type"), Some("Huffman swapped"));
        assert_eq!(ev.text.as_deref(), Some("Hello"));

        // Status bits 4-5 are reported but must never gate acceptance.
        let field = huffman_field("OK\r", 8, false);
        let packet = make_packet(0xAA, &field, (1 << 2) | 0x30 | 1);
        let events = decode_all(&packet_audio(&packet, 100.0, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("bits 4-5 set packet");
        assert_eq!(ev.field("bits_4_5"), Some("3"));
        assert_eq!(ev.text.as_deref(), Some("OK\r"));
    }

    #[test]
    fn segment_cut_keeps_crossing_frame() {
        // Seven back-to-back 100 Bd packets with no quiet gap: the seventh
        // straddles the 6 s hard segment cut.
        let fs = 8000.0;
        let mut audio = Vec::new();
        for i in 0..7u8 {
            let mut field = [0x1Eu8; 8];
            field[0] = b'0' + i;
            let packet = make_packet(0xAA, &field, i & 0x03);
            audio.extend(render_sections(
                &[(bytes_to_bits_lsb(&packet), 100.0)],
                false,
                fs,
                0.25,
            ));
        }
        let mut dec = PactorDecoder::new(fs);
        let mut events = dec.push(&audio);
        events.extend(dec.flush());
        let packets: Vec<_> = events
            .iter()
            .filter(|e| e.kind == PactorEventKind::DataPacket)
            .collect();
        assert_eq!(
            packets.len(),
            7,
            "packets {:?}",
            packets.iter().map(|e| &e.text).collect::<Vec<_>>()
        );
        for (i, packet) in packets.iter().enumerate() {
            assert_eq!(
                packet.text.as_deref(),
                Some((b'0' + i as u8) as char)
                    .map(|c| c.to_string())
                    .as_deref()
            );
        }
    }

    #[test]
    fn rounded_frame_duration_prechecks_accept_tight_bursts() {
        // 8009 Hz: 12-bit control word is round(961.08) = 961 samples; old
        // ceil precheck required 962.
        let fs_control = 8009.0;
        let audio = render_sections(&[(word12_to_bits(0x4D5), 100.0)], false, fs_control, 0.25);
        let mut dec = PactorDecoder::new(fs_control);
        let mut events = dec.push(&audio);
        events.extend(dec.flush());
        assert!(
            events
                .iter()
                .any(|e| e.kind == PactorEventKind::ControlSignal)
        );

        // 8013 Hz: 12-byte 100 Bd packet is round(7692.48) = 7692 samples.
        let fs_data = 8013.0;
        let field = [b'A'; 8];
        let packet = make_packet(0xAA, &field, 0x00);
        let audio = render_sections(&[(bytes_to_bits_lsb(&packet), 100.0)], false, fs_data, 0.25);
        let mut dec = PactorDecoder::new(fs_data);
        let mut events = dec.push(&audio);
        events.extend(dec.flush());
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("tight data packet rejected");
        assert_eq!(ev.text.as_deref(), Some("AAAAAAAA"));
    }

    #[test]
    fn ascii_field_translates_pactor_umlauts() {
        let field = [0x0Eu8, 0x0F, 0x10, b'X', 0x1E, 0x1E, 0x1E, 0x1E];
        let packet = make_packet(0xAA, &field, 0x00);
        let events = decode_all(&packet_audio(&packet, 100.0, false));
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("ASCII packet");
        assert_eq!(ev.text.as_deref(), Some("äöüX"));
    }

    #[test]
    fn corrupted_frames_are_rejected() {
        // Connect: corrupt the 200 Bd redundancy copy so the cross-check fails.
        let mut audio = connect_a_audio("DL6MAA", false, false);
        let fs = 8000.0;
        // Redundancy starts at 20 ms lead + 720 ms = 5920 samples; flip the
        // tone polarity of one 5 ms bit in its middle by XORing a segment
        // downward?  Simpler: replace a 5 ms slice with silence so the
        // redundancy no longer matches.
        let start = ((20.0 + 720.0 + 20.0) * fs / 1000.0) as usize;
        let end = start + 40; // one 200 Bd bit (5 ms)
        for x in audio[start..end].iter_mut() {
            *x = 0.0;
        }
        let events = decode_all(&audio);
        assert!(!events.iter().any(|e| e.kind == PactorEventKind::Connect));

        // Control: two bit errors are not an exact codeword.
        let mut word = 0x4D5u16;
        word ^= (1 << 2) | (1 << 7);
        let events = decode_all(&control_audio(word, false));
        assert!(
            !events
                .iter()
                .any(|e| e.kind == PactorEventKind::ControlSignal)
        );

        // Data: flip one field bit -> CRC-16 check must fail.
        let mut packet = make_packet(
            0xAA,
            &huffman_field("Hello from PACTOR-1!\r", 20, false),
            (1 << 2) | 2,
        );
        packet[3] ^= 0x01;
        let events = decode_all(&packet_audio(&packet, 200.0, false));
        assert!(!events.iter().any(|e| e.kind == PactorEventKind::DataPacket));

        // Data: corrupt a CRC byte.
        let mut packet = make_packet(0xAA, &huffman_field("Hello", 8, false), (1 << 2) | 1);
        let last = packet.len() - 1;
        packet[last] ^= 0x40;
        let events = decode_all(&packet_audio(&packet, 100.0, false));
        assert!(!events.iter().any(|e| e.kind == PactorEventKind::DataPacket));

        // Branch-B connect: corrupt a payload byte -> CRC fails.
        let mut bytes = encode_branch_b("K6SDR", "robust").unwrap();
        bytes[0] ^= 0x01;
        let events = decode_all(&frame_audio(&[(bytes_to_bits_lsb(&bytes), 100.0)], false));
        assert!(!events.iter().any(|e| e.kind == PactorEventKind::Connect));
    }

    #[test]
    fn incremental_chunks_match_single_push() {
        let text = "Chunked PACTOR-1\r";
        let field = huffman_field(text, 20, false);
        let packet = make_packet(0xAA, &field, (1 << 2) | 2);
        let mut audio = packet_audio(&packet, 200.0, false);
        audio.extend(control_audio(0x4D5, false));
        // Separate the packet and control bursts with silence.
        let mut combined = silence(20.0, 8000.0);
        combined.extend(packet_audio(&packet, 200.0, false));
        combined.extend(silence(100.0, 8000.0));
        combined.extend(control_audio(0x4D5, false));

        let whole = decode_all(&combined);
        assert!(whole.iter().any(|e| e.kind == PactorEventKind::DataPacket));
        assert!(
            whole
                .iter()
                .any(|e| e.kind == PactorEventKind::ControlSignal)
        );

        let mut dec = PactorDecoder::new(8000.0);
        let mut chunked = Vec::new();
        for chunk in combined.chunks(137) {
            chunked.extend(dec.push(chunk));
        }
        chunked.extend(dec.flush());
        assert_eq!(chunked.len(), whole.len());
        assert_eq!(chunked, whole);
        let packet_events: Vec<_> = chunked
            .iter()
            .filter(|e| e.kind == PactorEventKind::DataPacket)
            .collect();
        let control_events: Vec<_> = chunked
            .iter()
            .filter(|e| e.kind == PactorEventKind::ControlSignal)
            .collect();
        assert_eq!(packet_events.len(), 1);
        assert_eq!(packet_events[0].text.as_deref(), Some(text));
        assert_eq!(control_events.len(), 1);
        assert_eq!(control_events[0].field("word"), Some("CS1"));
    }

    #[test]
    fn back_to_back_data_packets_and_mixed_qso_sequence() {
        // Connect, then a 100 Bd packet, then a CS4 answer 100 ms later,
        // all in one audio stream (separated by enough silence for bursts
        // to close).
        let mut audio = connect_a_audio("KE5YTA", false, false);
        let packet = make_packet(0xAA, &huffman_field("Test\r", 8, false), (1 << 2) | 1);
        audio.extend(packet_audio(&packet, 100.0, false));
        audio.extend(control_audio(0xD2C, false));
        let events = decode_all(&audio);
        let connects: Vec<_> = events
            .iter()
            .filter(|e| e.kind == PactorEventKind::Connect)
            .collect();
        let data: Vec<_> = events
            .iter()
            .filter(|e| e.kind == PactorEventKind::DataPacket)
            .collect();
        let controls: Vec<_> = events
            .iter()
            .filter(|e| e.kind == PactorEventKind::ControlSignal)
            .collect();
        assert_eq!(connects.len(), 1);
        assert_eq!(connects[0].field("called_call"), Some("KE5YTA"));
        assert_eq!(data.len(), 1);
        assert_eq!(data[0].text.as_deref(), Some("Test\r"));
        assert_eq!(controls.len(), 1);
        assert_eq!(controls[0].field("word"), Some("CS4"));
        // Times are ordered monotonically.
        for w in events.windows(2) {
            assert!(w[0].time_s <= w[1].time_s + 1e-9);
        }
    }

    #[test]
    fn session_tracks_link_arq_and_transport_annotations() {
        fn connect_event(call: &str) -> PactorEvent {
            PactorEvent {
                time_s: 0.0,
                kind: PactorEventKind::Connect,
                label: "connect:normal".to_owned(),
                summary: format!("Normal Call to {call}"),
                fields: vec![
                    ("variant".to_owned(), "Normal Call".to_owned()),
                    ("called_call".to_owned(), call.to_owned()),
                    ("role".to_owned(), "called/slave station".to_owned()),
                ],
                text: None,
                baud: Some(100),
                shift_inverted: Some(false),
                bit_errors: Some(0),
            }
        }
        fn control_event(t: f64, word: &str) -> PactorEvent {
            PactorEvent {
                time_s: t,
                kind: PactorEventKind::ControlSignal,
                label: format!("control:{word}"),
                summary: word.to_owned(),
                fields: vec![("word".to_owned(), word.to_owned())],
                text: None,
                baud: Some(100),
                shift_inverted: Some(false),
                bit_errors: Some(0),
            }
        }
        fn data_event(t: f64, counter: u8, baud: u16) -> PactorEvent {
            PactorEvent {
                time_s: t,
                kind: PactorEventKind::DataPacket,
                label: format!("data:{baud}bd"),
                summary: "packet".to_owned(),
                fields: vec![
                    ("packet_counter".to_owned(), counter.to_string()),
                    ("data_type".to_owned(), "Huffman".to_owned()),
                ],
                text: Some("hi".to_owned()),
                baud: Some(baud),
                shift_inverted: Some(false),
                bit_errors: Some(0),
            }
        }
        let mut sess = PactorSession::new();
        assert_eq!(sess.state().phase, PactorLinkPhase::Idle);
        let a = sess.observe(&connect_event("DL6MAA"));
        assert_eq!(sess.state().phase, PactorLinkPhase::Linking);
        assert_eq!(sess.state().peer.as_deref(), Some("DL6MAA"));
        assert!(a.iter().any(|(k, v)| k == "Link state" && v == "linking"));
        assert!(a.iter().any(|(k, v)| k == "Peer" && v == "DL6MAA"));

        let a = sess.observe(&control_event(1.0, "CS1"));
        assert_eq!(sess.state().phase, PactorLinkPhase::Connected);
        assert_eq!(sess.state().connected_at_s, Some(1.0));
        assert!(
            a.iter()
                .any(|(k, v)| k == "Alternation" && v == "acknowledgement")
        );
        let a = sess.observe(&control_event(1.1, "CS2"));
        assert!(
            a.iter()
                .any(|(k, v)| k == "Alternation" && v == "alternating acknowledgement")
        );
        let a = sess.observe(&control_event(1.2, "CS2"));
        assert!(
            a.iter()
                .any(|(k, v)| k == "Alternation" && v == "repeat (repeat request)")
        );
        assert_eq!(sess.state().repeat_requests, 1);
        assert_eq!(sess.state().acknowledgements, 2);

        let a = sess.observe(&control_event(1.3, "CS4"));
        assert!(a.iter().any(|(k, v)| k == "Meaning" && v == "speed change"));
        assert_eq!(sess.state().speed_changes, 1);
        let a = sess.observe(&control_event(1.4, "CS3"));
        assert!(
            a.iter()
                .any(|(k, v)| k == "Meaning" && v == "changeover / break-in")
        );
        assert_eq!(sess.state().break_ins, 1);

        let a = sess.observe(&data_event(2.0, 1, 100));
        assert!(a.iter().any(|(k, v)| k == "Sequence" && v == "first"));
        let a = sess.observe(&data_event(2.1, 2, 100));
        assert!(a.iter().any(|(k, v)| k == "Sequence" && v == "next"));
        let a = sess.observe(&data_event(2.2, 2, 200));
        assert!(a.iter().any(|(k, v)| k == "Sequence" && v == "repeat"));
        assert_eq!(sess.state().packet_repeats, 1);
        let a = sess.observe(&data_event(2.3, 0, 200));
        assert!(
            a.iter()
                .any(|(k, v)| k == "Sequence" && v == "out of sequence")
        );
        assert_eq!(sess.state().out_of_sequence, 1);
        assert_eq!(sess.state().data_packets, 4);
        assert_eq!(sess.state().last_packet_baud, Some(200));
        assert_eq!(sess.state().last_data_type.as_deref(), Some("Huffman"));

        // A fresh connect frame resets the session and its counters.
        let a = sess.observe(&connect_event("K6SDR"));
        assert_eq!(sess.state().phase, PactorLinkPhase::Linking);
        assert_eq!(sess.state().peer.as_deref(), Some("K6SDR"));
        assert_eq!(sess.state().data_packets, 0);
        assert_eq!(sess.state().last_packet_counter, None);
        assert!(a.iter().any(|(k, v)| k == "Link state" && v == "linking"));
    }

    #[test]
    fn lead_in_and_volume_tolerance() {
        // A steady tone keying lead-in before the first data bit (the real
        // keying behaviour) must not shift the decoded start or payload.
        let fs = 8000.0;
        let packet = make_packet(0xAA, &b"LEADIN\r\x1e"[..8], 1);
        let mut audio = silence(15.0, fs);
        let lead = vec![true; (0.030 * fs) as usize];
        let lead_audio = render_sections(&[(lead, 10000.0)], false, fs, 0.05);
        audio.extend(lead_audio);
        let data_audio = render_sections(&[(bytes_to_bits_lsb(&packet), 100.0)], false, fs, 0.05);
        let data_start = audio.len() as f64 / fs;
        audio.extend(data_audio);
        audio.extend(silence(30.0, fs));
        let events = decode_all(&audio);
        let ev = events
            .iter()
            .find(|e| e.kind == PactorEventKind::DataPacket)
            .expect("weak packet");
        assert!((ev.time_s - data_start).abs() < 0.003);
        assert_eq!(ev.text.as_deref(), Some("LEADIN\r"));
    }

    #[test]
    fn unsupported_sample_rates_do_not_panic() {
        assert!(PactorDecoder::try_new(f64::NAN).is_err());
        assert!(PactorDecoder::try_new(0.0).is_err());
        assert!(PactorDecoder::try_new(3_200.0).is_err());
        assert!(PactorDecoder::try_new(8_000.0).is_ok());
        let mut decoder = PactorDecoder::new(1_000.0);
        assert!(!decoder.is_enabled());
        assert!(decoder.push(&[0.0; 512]).is_empty());
        assert!(decoder.flush().is_empty());
    }
}
