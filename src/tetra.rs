//! TETRA (ETSI EN 300 392-2) downlink receiver — Synchronization Burst / BSCH.
//!
//! This module implements the physical layer for reception of the TETRA
//! downlink Synchronization Burst (SB) and decoding of its BSCH (SB1) block:
//!
//! ```text
//! IQ -> resample (72 kHz) -> RRC matched filter -> pi/4-DQPSK differential
//!    -> y-training-sequence sync (joint timing/CFO) -> descramble
//!    -> block deinterleave -> depuncture -> Viterbi -> CRC-16 -> SB1 fields
//! ```
//!
//! The burst layout (510 bits / 255 symbols) follows the reference constants:
//! `q11..q22` (12), phase-adj (2), `f_bits` (80), SB1 (120), `y_bits` (38),
//! BBK (30), SB2 (216), phase-adj (2), `q1..q10` (10).  SB1 starts at bit 94
//! and the synchronization training sequence `y` starts at bit 214.

use std::f64::consts::PI;

const SYMBOL_RATE: f64 = 18_000.0;
const WORK_RATE: f64 = 72_000.0;
const SPS: usize = 4;

const SCRAMB_INIT: u32 = 0x0003;
const TETRA_CRC_OK: u16 = 0x1D0F;
const CRC_POLY: u16 = 0x1021;

/// 0x11..0x22 part is preceding, y training starts at bit 214 on air.
const Y_OFFSET_BITS: usize = 214;
/// SB1 block starts at bit (6+1+40)*2 = 94.
#[cfg(test)]
const SB1_OFFSET_BITS: usize = 94;
/// f_bits starts after q11..q22 (12 bits) and phase-adj (2 bits).
const F_OFFSET_BITS: usize = 14;
const F_BITS_LEN: usize = 80;
const Y_BITS_LEN: usize = 38;

#[cfg(test)]
const SYNC_BURST_BITS: usize = 510;
#[cfg(test)]
const SYNC_BURST_SYMBOLS: usize = SYNC_BURST_BITS / 2;

/// Number of symbols from the beginning of the burst to the start of y.
const Y_START_SYMBOL: usize = Y_OFFSET_BITS / 2; // 107
/// Number of symbols from the beginning of the burst to the start of f_bits.
const F_START_SYMBOL: usize = F_OFFSET_BITS / 2; // 7
/// f_bits occupies 40 symbols.
const F_SYMBOL_LEN: usize = F_BITS_LEN / 2; // 40
/// y_bits occupies 19 symbols.
const Y_SYMBOL_LEN: usize = Y_BITS_LEN / 2; // 19
/// SB1 occupies 60 symbols, immediately preceding y.
const SB1_SYMBOL_LEN: usize = 60;

/// Number of symbols between start of f_bits and start of y.
const F_TO_Y_SYMBOLS: usize = Y_START_SYMBOL - F_START_SYMBOL; // 100

const RING: usize = 512;

/// On-air bit offsets of the BBK and SB2 blocks within the 510-bit burst.
#[cfg(test)]
const BBK_OFFSET_BITS: usize = 252;
#[cfg(test)]
const SB2_OFFSET_BITS: usize = 282;
const BBK_SYMBOL_OFFSET_FROM_Y: usize = 19;
const SB2_SYMBOL_OFFSET_FROM_Y: usize = 34;
const SB2_SYMBOL_LEN: usize = 108;
const Y_TO_BURST_END_SYMBOLS: usize = SB2_SYMBOL_OFFSET_FROM_Y + SB2_SYMBOL_LEN - 1;

/// Reference frequency-correction field f_bits (80 bits): f1..f8 = 1,
/// f9..f72 = 0, f73..f80 = 1.
const F_BITS: [u8; F_BITS_LEN] = {
    let mut b = [0u8; F_BITS_LEN];
    let mut i = 0;
    while i < 8 {
        b[i] = 1;
        b[72 + i] = 1;
        i += 1;
    }
    b
};

/// Reference synchronization training sequence y1..y38.
const Y_BITS: [u8; Y_BITS_LEN] = [
    1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1,
    1, 0, 0, 1, 1, 1,
];

/// Extended training sequence x (30 bits / 15 symbols) of a TETRA control
/// uplink burst (EN 300 392-2 clause 9.4.4.3.3).  Its dibits 2..=12 are the
/// normal training sequence `N_BITS`.
const X_BITS: [u8; 30] = [
    1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1,
];
const X_SYMBOL_LEN: usize = 15;

/// Control uplink burst geometry (EN 300 392-2 table 9.3): 2 tail symbols,
/// 42 data symbols, 15-symbol extended training sequence, 42 data symbols,
/// 2 tail symbols = 103 symbols.  The extended training sequence spans
/// burst symbols 44..=58 and the SCH/HU block is split around it.
const CB_TRAIN_END_SYMBOL: usize = 58;
const CB_PRE_DATA_START: usize = 2;
const CB_POST_DATA_START: usize = 59;
const CB_HALF_DATA_SYMBOLS: usize = 42;
const CB_BURST_END_SYMBOL: usize = 100;

/// Normal uplink burst geometry (EN 300 392-2 table 9.5): 2 tail symbols,
/// 108-symbol block 1, 11-symbol training sequence, 108-symbol block 2,
/// 2 tail symbols = 231 symbols.  The training sequence spans symbols
/// 110..=120.
const NUB_TRAIN_END_SYMBOL: usize = 120;
const NUB_BLOCK1_START: usize = 2;
const NUB_BLOCK2_START: usize = 121;
const NUB_BURST_END_SYMBOL: usize = 228;

/// Normal downlink burst training sequences (EN 300 392-2 9.4.4.3.2).
const Q_BITS: [u8; 22] = [
    1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1,
];
const N_BITS: [u8; 22] = [
    1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0,
];
const P_BITS: [u8; 22] = [
    0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0,
];
const Q_START_SYMBOLS: usize = 6; // q11..q22
const TRAIN_SYMBOLS: usize = 11; // n or p (22 bits)
/// Symbol offset from burst start to the middle training sequence (n/p).
const NORMAL_TRAIN_SYMBOL: usize = 122;
/// Symbol offset from burst start to the first block.
const NORMAL_BLK1_SYMBOL: usize = 7;
const NORMAL_BLOCK_SYMBOLS: usize = 108;
const NORMAL_BBK1_SYMBOL: usize = 115;
const NORMAL_BBK2_SYMBOL: usize = 133;
const NORMAL_BLK2_SYMBOL: usize = 141;
const NORMAL_BURST_END_SYMBOL: usize = 254;

/// Output of a TETRA Synchronization Burst (SB) / BCCH or normal burst decode.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraSync {
    /// Estimated time of the start of the burst (symbol 0), in seconds from
    /// the beginning of the stream passed to the decoder.
    pub time_s: f64,
    /// Colour code (6 bits).
    pub colour_code: u8,
    /// Timeslot number (1..=4; decoded field + 1).
    pub tn: u8,
    /// Decoded frame number (5 bits). Also available as `r#fn`.
    pub fn_num: u8,
    /// Decoded frame number (5 bits), raw-identifier alias of `fn_num`.
    pub r#fn: u8,
    /// Multiframe number (6 bits).
    pub mn: u8,
    /// Mobile Country Code (10 bits).
    pub mcc: u16,
    /// Mobile Network Code (14 bits).
    pub mnc: u16,
    /// CRC-16 (ITU/X.25, inverted CRC) check result over the 60 type-1
    /// bits plus 16 CRC bits.
    pub crc_ok: bool,
    /// Decoded 60 type-1 bits of the SB1 block (0/1 per element).
    pub raw: Vec<u8>,
    /// Burst kind: "SB" (sync burst), "NDB" (normal single-logical-channel
    /// SCH/F) or "NDB2" (normal two-logical-channel blocks).
    pub burst_kind: String,
    /// Normal burst block 1 type-1 bits (268 bits for NDB/SCH/F, 124 bits for
    /// NDB2). Empty for a sync burst.
    pub block1_bits: Vec<u8>,
    /// CRC-16 status of normal burst block 1.
    pub block1_crc_ok: bool,
    /// Normal burst block 2 type-1 bits (124 bits for NDB2). Empty for sync
    /// or single-channel normal bursts.
    pub block2_bits: Vec<u8>,
    /// CRC-16 status of normal burst block 2.
    pub block2_crc_ok: bool,
    /// Decoded 14 data bits of the broadcast block (BBK, RM(30,14) codeword).
    pub bbk_bits: Vec<u8>,
    /// True if the BBK parity bits match the systematic RM(30,14) encoding.
    pub bbk_ok: bool,
    /// Decoded 124 type-1 bits of the SB2 block (validated with CRC-16).
    pub sb2_bits: Vec<u8>,
    /// CRC-16 result for the SB2 block.
    pub sb2_crc_ok: bool,
    /// Parsed ACCESS-ASSIGN PDU from the BBK block (when BBK parity is OK).
    pub aach: Option<TetraAach>,
    /// Parsed SYSINFO broadcast PDU (normal SCH/F bursts only).
    pub sysinfo: Option<TetraSysInfo>,
    /// Parsed MAC/LLC/MLE-layer summaries from normal burst blocks.
    pub l3: Vec<TetraMacInfo>,
    /// LLC/MLE PDU reassembled from a completed MAC-FRAG/MAC-END sequence.
    pub reassembled: Option<TetraMacInfo>,
    /// Human-readable one-line summary of the decoded cell information.
    pub summary: String,
    /// Alias of `summary`.
    pub description: String,
}

/// Decoded ACCESS-ASSIGN (AACH) PDU carried in the 14-bit BBK field.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraAach {
    pub hdr: u8,
    /// Downlink usage marker (0 unallocated, 1 assoc ctrl, 2 common ctrl,
    /// 3 reserved, >3 traffic), when present.
    pub dl_usage: Option<u8>,
    /// Uplink usage marker (0 unallocated, nonzero traffic), when present.
    pub ul_usage: Option<u8>,
    /// Access field 1: (access code 0..3, base frame length 0..15).
    pub access1: Option<(u8, u8)>,
    /// Access field 2: (access code 0..3, base frame length 0..15).
    pub access2: Option<(u8, u8)>,
    pub summary: String,
}

impl TetraAach {
    pub fn dl_usage_name(&self) -> Option<&'static str> {
        self.dl_usage.map(|v| match v {
            0 => "Unallocated",
            1 => "Assignment control",
            2 => "Common control",
            3 => "Reserved",
            _ => "Traffic",
        })
    }
    pub fn ul_usage_name(&self) -> Option<&'static str> {
        self.ul_usage
            .map(|v| if v == 0 { "Unallocated" } else { "Traffic" })
    }
}

/// Decoded MAC-BROADCAST / SYSINFO PDU from an SCH/F block.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraSysInfo {
    pub main_carrier: u16,
    pub freq_band: u8,
    pub freq_offset: u8,
    pub duplex_spacing: u8,
    pub reverse_operation: bool,
    pub num_csch: u8,
    pub ms_txpwr_max_cell: u8,
    pub rxlev_access_min: u8,
    pub access_parameter: u8,
    pub radio_dl_timeout: u8,
    pub cck_valid_no_hf: bool,
    pub cck_id: u16,
    pub hyperframe_number: u16,
    pub option_field: u8,
    pub option_value: u32,
    pub location_area: u16,
    pub subscriber_class: u16,
    pub bs_service_details: u16,
    /// Downlink carrier frequency in Hz (band base + carrier*25 kHz + offset).
    pub dl_freq_hz: u32,
    /// Uplink carrier frequency in Hz, when the duplex table is valid.
    pub ul_freq_hz: Option<u32>,
    pub summary: String,
}

impl TetraSysInfo {
    /// Name of the 2-bit optional-field selector in SYSINFO.
    pub fn option_field_name(&self) -> &'static str {
        match self.option_field {
            0 => "even multiframe",
            1 => "odd multiframe",
            2 => "access code",
            3 => "extended service",
            _ => "?",
        }
    }

    /// Decode the 16-bit BS service details bitmap into service names.
    pub fn bs_service_flags(&self) -> Vec<&'static str> {
        let bits = self.bs_service_details;
        let mut out = Vec::new();
        for (mask, name) in [
            (1u16 << 11, "registration"),
            (1u16 << 10, "deregistration"),
            (1u16 << 9, "priority cell"),
            (1u16 << 8, "minimum mode"),
            (1u16 << 7, "migration"),
            (1u16 << 6, "system wide service"),
            (1u16 << 5, "voice"),
            (1u16 << 4, "circuit data"),
            (1u16 << 2, "SNDCP"),
            (1u16 << 1, "air encryption"),
            (1u16 << 0, "advanced link"),
        ] {
            if bits & mask != 0 {
                out.push(name);
            }
        }
        out
    }
}

/// Party address carried in CMCE messages (SSI or TSI).
#[derive(Clone, Debug, PartialEq)]
pub struct TetraPartyAddress {
    /// Address form: 0/3 reserved, 1 = SSI (24 bits), 2 = TSI (two 24-bit
    /// values).
    pub kind: u8,
    pub kind_name: String,
    pub sna: Option<u8>,
    pub ssi: Option<u32>,
    pub extension: Option<u32>,
}

impl TetraPartyAddress {
    pub fn summary(&self) -> String {
        match self.kind {
            0 | 3 => "reserved".to_owned(),
            1 => format!("SSI={}", self.ssi.unwrap_or(0)),
            2 => format!(
                "SSI={} ext={}",
                self.ssi.unwrap_or(0),
                self.extension.unwrap_or(0)
            ),
            _ => "none".to_owned(),
        }
    }
}

/// Decoded short-data-service payload from a CMCE D-SDS-DATA PDU.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraSds {
    /// Short-data type 0..=3: data-1 (16 bits), data-2 (4 octets),
    /// data-3 (8 octets) or data-4 (length indicator + payload).
    pub sds_type: u8,
    pub type_name: String,
    pub data1: Option<u16>,
    pub data2: Vec<u8>,
    pub data3: Vec<u8>,
    pub length_indicator: Option<u32>,
    pub payload_bits: Vec<u8>,
    /// Best-effort decoded text of a data-4 payload (7-bit character form).
    pub text: Option<String>,
    pub summary: String,
}

/// Decoded MLE (layer 2 to layer 3) PDU fields.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraMle {
    pub pdut: u8,
    pub pdu_name: String,
    pub channel_command_valid: Option<u8>,
    pub fail_cause: Option<u8>,
    pub cell_reselect_parameters: Option<u16>,
    pub cell_service_level: Option<u8>,
    pub optional_present: Option<bool>,
    pub summary: String,
}

/// Decoded downlink MM (mobility management) PDU fields.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraMm {
    pub pdut: u8,
    pub pdu_name: String,
    pub location_update_type: Option<u8>,
    pub reject_cause: Option<u8>,
    pub cipher_control: Option<bool>,
    pub mm_status: Option<u8>,
    pub group_identity_report: Option<bool>,
    pub group_identity_ack_request: Option<bool>,
    pub group_identity_attach_detach_mode: Option<bool>,
    pub group_identity_attach_detach_accept: Option<bool>,
    pub reserved: Option<bool>,
    pub optional_present: Option<bool>,
    pub new_ssi: Option<u32>,
    pub address_extension: Option<u32>,
    pub subscriber_class: Option<u16>,
    pub energy_saving_info: Option<u16>,
    pub scch_info: Option<u16>,
    pub type3_identifier: Option<u8>,
    pub new_ra: Option<u8>,
    pub group_identity_location_accept: Option<u8>,
    pub group_predefined_lifetime: Option<u8>,
    pub group_identity_downlink: Option<u8>,
    pub type3_proprietary: Option<u8>,
    pub summary: String,
}

impl TetraMm {
    pub fn update_type_name(&self) -> Option<&'static str> {
        self.location_update_type.map(|v| match v {
            0 => "roaming location updating",
            1 => "temporary registration",
            2 => "periodic location updating",
            3 => "ITSI attach",
            4 => "call restoration roaming",
            5 => "migrating/call restoration migrating",
            6 => "demand location updating",
            7 => "disabled MS updating",
            _ => "?",
        })
    }
}

/// A CMCE type-3 optional element (identifier + bit payload).
#[derive(Clone, Debug, PartialEq)]
pub struct TetraType3Element {
    pub id: u8,
    pub payload_bits: Vec<u8>,
}

/// Decoded downlink CMCE call-control fields from an MLE CMCE PDU.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraCmce {
    pub pdut: u8,
    pub pdu_name: String,
    pub call_id: Option<u16>,
    pub call_timeout: Option<u8>,
    pub setup_timeout: Option<u8>,
    pub hook_method: Option<bool>,
    pub duplex: Option<bool>,
    pub circuit_mode: Option<u8>,
    pub encryption: Option<bool>,
    pub communication: Option<u8>,
    pub slots_or_speech: Option<u8>,
    pub transmission_grant: Option<u8>,
    pub tx_request_permission: Option<bool>,
    pub call_priority: Option<u8>,
    pub new_call_id: Option<u16>,
    pub call_queued: Option<bool>,
    pub call_ownership: Option<bool>,
    pub call_status: Option<u8>,
    pub poll_response_percentage: Option<u8>,
    pub poll_response_number: Option<u8>,
    pub notification_indicator: Option<u8>,
    pub temporary_address: Option<u32>,
    pub external_subscriber_number: Option<u8>,
    pub proprietary_owner: Option<u8>,
    pub type3_elements: Vec<TetraType3Element>,
    pub disconnect_cause: Option<u8>,
    pub reset_call_timeout: Option<bool>,
    pub poll_request: Option<bool>,
    pub encryption_control: Option<bool>,
    pub calling_party: Option<TetraPartyAddress>,
    pub pre_coded_status: Option<u16>,
    pub sds: Option<TetraSds>,
    pub summary: String,
}

/// Decoded SNDCP header fields carried in an MLE SNDCP PDU.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraSndcp {
    pub pdu: u8,
    pub pdu_name: String,
    pub nsapi: u8,
    pub pcomp: u8,
    pub dcomp: u8,
    pub version: u8,
    pub ihl_bytes: u8,
    /// Bits following the SNDCP header in the MLE SDU.
    pub payload_bits: Vec<u8>,
    pub ip_version: Option<u8>,
    pub ip_header_len: Option<u8>,
    pub ip_total_len: Option<u16>,
    pub ip_protocol: Option<u8>,
    pub ip_src: Option<[u8; 4]>,
    pub ip_dst: Option<[u8; 4]>,
    pub ipv6_src: Option<[u8; 16]>,
    pub ipv6_dst: Option<[u8; 16]>,
    pub transport: Option<String>,
    pub transport_src_port: Option<u16>,
    pub transport_dst_port: Option<u16>,
    /// IPv4 time-to-live / hop limit (set for IPv4 only).
    pub ip_ttl: Option<u8>,
    /// IPv4 flags (3 bits: reserved, DF, MF).
    pub ip_flags: Option<u8>,
    /// IPv4 fragment offset in 8-byte units.
    pub ip_fragment_offset: Option<u16>,
    /// IPv4 header checksum field as carried.
    pub ip_checksum: Option<u16>,
    /// Transport header length in bytes (TCP data offset * 4, UDP 8).
    pub transport_header_len: Option<u8>,
    /// Transport (UDP/TCP/ICMP) payload length in bytes, clamped to the bits
    /// actually carried in the SNDCP SDU.
    pub transport_payload_len: Option<u16>,
    /// Printable/escaped preview of up to 32 transport payload bytes.
    pub transport_payload_preview: Option<String>,
    /// TCP flags byte (CWR..FIN), when the transport protocol is TCP.
    pub tcp_flags: Option<u8>,
    /// ICMP/ICMPv6 type, when the transport protocol is ICMP or ICMPv6.
    pub icmp_type: Option<u8>,
    /// ICMP/ICMPv6 code.
    pub icmp_code: Option<u8>,
    pub summary: String,
}

/// Decoded channel allocation element from a MAC-RESOURCE PDU.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraChanAlloc {
    pub alloc_type: u8,
    pub timeslot: u8,
    pub ul_dl: u8,
    pub clch_perm: bool,
    pub cell_change: bool,
    pub carrier_nr: u16,
    pub ext_carrier_present: bool,
    pub freq_band: Option<u8>,
    pub freq_offset: Option<u8>,
    pub duplex_spacing: Option<u8>,
    pub reverse_operation: Option<bool>,
    pub monitoring_pattern: u8,
    pub monitoring_f18: Option<u8>,
    pub augmentation: Option<u8>,
    pub aug_ul_dl_assignment: Option<u8>,
    pub aug_bandwidth: Option<u8>,
    pub aug_modulation: Option<u8>,
    pub aug_max_ul_qam: Option<u8>,
    pub aug_conf_chan_status: Option<u8>,
    pub aug_bs_imbalance: Option<u8>,
    pub aug_bs_tx_rel: Option<u8>,
    pub aug_napping: Option<u8>,
    pub aug_napping_extra: Option<u16>,
    pub summary: String,
}

/// Decoded MAC-BROADCAST / ACCESS-DEFINE PDU.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraAccessDefine {
    pub broadcast_channel: u8,
    pub access_code: u8,
    /// Immediate access parameter (4 bits).
    pub imm: u8,
    /// Waiting time parameter (4 bits).
    pub wt: u8,
    /// Number of uplink (4 bits).
    pub nu: u8,
    pub frame_len_factor: bool,
    pub timeslot_pointer: u8,
    pub min_priority: u8,
    pub class_bitmap: Option<u16>,
    pub gssi: Option<u32>,
    pub filler_bits: u8,
    pub summary: String,
}

/// Decoded MAC-FRAG or MAC-END (downlink) PDU header.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraMacFrag {
    /// True for MAC-END, false for MAC-FRAG.
    pub is_end: bool,
    pub fill_bits: bool,
    pub position_of_grant: Option<bool>,
    pub length_indication: Option<u8>,
    /// Decoded MAC PDU length in bits from the length indication.
    pub length_bits: Option<usize>,
    pub slot_grant: Option<(u8, u8)>,
    pub chan_alloc: Option<TetraChanAlloc>,
    /// Raw TM-SDU fragment/end payload bits found after the header.
    pub payload_bits: Vec<u8>,
    pub summary: String,
}

/// Decoded MAC-RESOURCE / LLC / MLE-layer summary from an SCH/F or NDB block.
#[derive(Clone, Debug, PartialEq)]
pub struct TetraMacInfo {
    pub pdu_type: u8,
    pub fill_bits: bool,
    pub grant_position: bool,
    pub random_access: bool,
    pub power_control: bool,
    pub slot_grant: Option<(u8, u8)>,
    pub chan_alloc: Option<TetraChanAlloc>,
    pub mac_frag: Option<TetraMacFrag>,
    pub access_define: Option<TetraAccessDefine>,
    pub encryption_mode: u8,
    pub addr_type: u8,
    pub ssi: Option<u32>,
    pub event_label: Option<u16>,
    pub usage_marker: Option<u8>,
    pub mac_length_bits: Option<usize>,
    pub llc_pdu_type: Option<u8>,
    pub llc_name: String,
    pub llc_fcs_ok: Option<bool>,
    pub mle_discriminator: Option<u8>,
    pub mle_name: String,
    pub pdu_name: Option<String>,
    pub cmce: Option<TetraCmce>,
    pub mm: Option<TetraMm>,
    pub mle: Option<TetraMle>,
    pub sndcp: Option<TetraSndcp>,
    pub summary: String,
}

#[derive(Clone, Copy)]
struct Candidate {
    phase: usize,
    y_start: usize,
    corr: C,
    norm: f32,
    inverted: bool,
    time_s: f64,
}

#[derive(Clone, Copy)]
struct NormalCandidate {
    phase: usize,
    burst_start: usize,
    dual: bool,
    corr: C,
    norm: f32,
    inverted: bool,
    time_s: f64,
}

/// TDMA timing reference captured from a decoded synchronization burst.
/// `slot_idx` is `((fn - 1) * 4 + (tn - 1))` modulo the 18-frame multiframe.
#[derive(Clone, Copy)]
struct TdmaAnchor {
    time_s: f64,
    slot_idx: u8,
}

/// A TETRA timeslot carries 255 symbols; a multiframe is 18 * 4 slots.
const SLOT_SYMBOLS: f64 = 255.0;
const SLOTS_PER_MULTIFRAME: i64 = 72;
/// Maximum deviation from an integer slot offset when relating a burst to
/// the last synchronization burst.
const TDMA_ALIGN_TOLERANCE_SLOTS: f64 = 0.1;

#[derive(Clone, Copy)]
struct CbCandidate {
    phase: usize,
    burst_start: usize,
    corr: C,
    norm: f32,
    inverted: bool,
    time_s: f64,
}

/// Streaming TETRA downlink receiver.
///
/// Feed complex baseband IQ samples at arbitrary sample rate through
/// [`TetraDecoder::push`]; any Synchronization Bursts whose y training
/// sequence and SB1 have been decoded are returned.
pub struct TetraDecoder {
    resampler: SincResampler,
    rrc: Fir2,
    rrc_delay: usize,
    phases: [PhaseState; SPS],
    m: u64,
    pending: Vec<Pending>,
    candidates: Vec<Candidate>,
    normal_candidates: Vec<NormalCandidate>,
    cb_candidates: Vec<CbCandidate>,
    nub_candidates: Vec<NormalCandidate>,
    cell: Option<(u16, u16, u8, u32)>,
    tdma_anchor: Option<TdmaAnchor>,
    exp_f: [C; F_SYMBOL_LEN],
    exp_y: [C; Y_SYMBOL_LEN],
    exp_qs: [C; Q_START_SYMBOLS],
    exp_n: [C; TRAIN_SYMBOLS],
    exp_p: [C; TRAIN_SYMBOLS],
    exp_x: [C; X_SYMBOL_LEN],
    exp_x_inv: [C; X_SYMBOL_LEN],
    /// True when the decoder is configured for a trunked-mode uplink carrier
    /// (normal uplink bursts and control uplink bursts) instead of the
    /// downlink.
    uplink: bool,
    frag_bits: Vec<u8>,
}

#[derive(Clone, Copy, Default)]
struct C {
    re: f32,
    im: f32,
}

impl C {
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    fn mul(self, o: C) -> C {
        C {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    fn conj(self) -> C {
        C {
            re: self.re,
            im: -self.im,
        }
    }
    fn norm2(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

#[derive(Clone, Copy)]
struct PhaseState {
    prev: C,
    have_prev: bool,
    ring: [C; RING],
}

impl Default for PhaseState {
    fn default() -> Self {
        Self {
            prev: C::default(),
            have_prev: false,
            ring: [C::default(); RING],
        }
    }
}

struct Pending {
    sync: TetraSync,
    corr: f32,
    m_det: u64,
}

fn reassemble_fragment(buf: &mut Vec<u8>, frag: &TetraMacFrag) -> Option<TetraMacInfo> {
    let max_bits = 8192;
    if buf.len() + frag.payload_bits.len() > max_bits {
        buf.clear();
        if !frag.is_end {
            return None;
        }
    }
    buf.extend_from_slice(&frag.payload_bits);
    if !frag.is_end {
        return None;
    }
    let bits = std::mem::take(buf);
    if bits.len() < 4 {
        return None;
    }
    let mut info = TetraMacInfo {
        pdu_type: 0,
        fill_bits: false,
        grant_position: false,
        random_access: false,
        power_control: false,
        slot_grant: None,
        chan_alloc: None,
        mac_frag: None,
        access_define: None,
        encryption_mode: 0,
        addr_type: 0,
        ssi: None,
        event_label: None,
        usage_marker: None,
        mac_length_bits: Some(bits.len()),
        llc_pdu_type: None,
        llc_name: String::new(),
        llc_fcs_ok: None,
        mle_discriminator: None,
        mle_name: String::new(),
        pdu_name: None,
        cmce: None,
        mm: None,
        mle: None,
        sndcp: None,
        summary: String::new(),
    };
    decode_llc_mle(&bits, 0, bits.len(), &mut info)?;
    let mut parts = vec![format!("reassembled {} bits", bits.len())];
    if !info.llc_name.is_empty() {
        parts.push(format!("LLC={}", info.llc_name));
    }
    if let Some(ok) = info.llc_fcs_ok {
        parts.push(format!("FCS={}", if ok { "OK" } else { "BAD" }));
    }
    if !info.mle_name.is_empty() {
        let mut mle = info.mle_name.clone();
        if let Some(pdu) = &info.pdu_name {
            mle.push(' ');
            mle.push_str(pdu);
        }
        parts.push(format!("MLE={mle}"));
    }
    if let Some(cmce) = &info.cmce {
        parts.push(cmce.summary.clone());
    }
    if let Some(mm) = &info.mm {
        parts.push(mm.summary.clone());
    }
    if let Some(mle) = &info.mle {
        parts.push(mle.summary.clone());
    }
    if let Some(sndcp) = &info.sndcp {
        parts.push(sndcp.summary.clone());
    }
    info.summary = format!("MAC-END {}", parts.join(" "));
    Some(info)
}

impl TetraDecoder {
    fn reassemble_fragments(&mut self, l3: &[TetraMacInfo]) -> Option<TetraMacInfo> {
        let mut completed = None;
        for info in l3 {
            if let Some(frag) = &info.mac_frag {
                if let Some(done) = reassemble_fragment(&mut self.frag_bits, frag) {
                    completed = Some(done);
                }
            }
        }
        completed
    }

    /// Create a new streaming decoder for complex baseband input at
    /// `sample_rate` Hz.
    pub fn new(sample_rate: f64) -> Self {
        Self::new_with_uplink(sample_rate, false)
    }

    /// Create a streaming decoder configured for a TETRA trunked-mode uplink
    /// carrier (normal uplink bursts and control uplink bursts) instead of
    /// the downlink.  The uplink has no BSCH, so feed a downlink
    /// synchronization burst earlier in the stream or seed the cell with
    /// [`set_cell`](Self::set_cell) so blocks can be descrambled.
    pub fn new_uplink(sample_rate: f64) -> Self {
        Self::new_with_uplink(sample_rate, true)
    }

    fn new_with_uplink(sample_rate: f64, uplink: bool) -> Self {
        let fs = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            WORK_RATE
        };
        let rrc_taps = make_rrc_taps(SPS, 0.35, 8);
        let rrc_delay = (rrc_taps.len() - 1) / 2;
        let exp_f = expected_phasors(&F_BITS);
        let exp_y = expected_phasors(&Y_BITS);
        let exp_qs = expected_phasors(&Q_BITS[10..22]);
        let exp_n = expected_phasors(&N_BITS);
        let exp_p = expected_phasors(&P_BITS);
        let exp_x = expected_phasors(&X_BITS);
        let mut x_inv_bits = X_BITS;
        for pair in x_inv_bits.chunks_exact_mut(2) {
            pair[0] ^= 1;
        }
        let exp_x_inv = expected_phasors(&x_inv_bits);
        let mut exp_f_arr = [C::default(); F_SYMBOL_LEN];
        let mut exp_y_arr = [C::default(); Y_SYMBOL_LEN];
        let mut exp_qs_arr = [C::default(); Q_START_SYMBOLS];
        let mut exp_n_arr = [C::default(); TRAIN_SYMBOLS];
        let mut exp_p_arr = [C::default(); TRAIN_SYMBOLS];
        let mut exp_x_arr = [C::default(); X_SYMBOL_LEN];
        let mut exp_x_inv_arr = [C::default(); X_SYMBOL_LEN];
        exp_f_arr.copy_from_slice(&exp_f);
        exp_y_arr.copy_from_slice(&exp_y);
        exp_qs_arr.copy_from_slice(&exp_qs);
        exp_n_arr.copy_from_slice(&exp_n);
        exp_p_arr.copy_from_slice(&exp_p);
        exp_x_arr.copy_from_slice(&exp_x);
        exp_x_inv_arr.copy_from_slice(&exp_x_inv);
        Self {
            resampler: SincResampler::new(fs),
            rrc: Fir2::new(rrc_taps),
            rrc_delay,
            phases: std::array::from_fn(|_| PhaseState::default()),
            m: 0,
            pending: Vec::new(),
            candidates: Vec::new(),
            normal_candidates: Vec::new(),
            cb_candidates: Vec::new(),
            nub_candidates: Vec::new(),
            cell: None,
            tdma_anchor: None,
            exp_f: exp_f_arr,
            exp_y: exp_y_arr,
            exp_qs: exp_qs_arr,
            exp_n: exp_n_arr,
            exp_p: exp_p_arr,
            exp_x: exp_x_arr,
            exp_x_inv: exp_x_inv_arr,
            uplink,
            frag_bits: Vec::new(),
        }
    }

    /// Select uplink (true) or downlink (false) burst decoding at runtime.
    pub fn set_uplink(&mut self, uplink: bool) {
        self.uplink = uplink;
    }

    /// Whether the decoder is configured for an uplink carrier.
    pub fn is_uplink(&self) -> bool {
        self.uplink
    }

    /// Seed the cell scrambling parameters (MCC, MNC, colour code) when no
    /// downlink synchronization burst is present in the stream, e.g. for an
    /// uplink-only capture.
    pub fn set_cell(&mut self, mcc: u16, mnc: u16, colour_code: u8) {
        let scr = cell_scramb_init(mcc, mnc, colour_code);
        self.cell = Some((mcc, mnc, colour_code, scr));
    }

    /// Reset the decoder state, discarding buffered samples and pending
    /// detections.  The sample rate and uplink mode are retained.
    pub fn reset(&mut self) {
        let fs = self.resampler.fs_in;
        let uplink = self.uplink;
        *self = Self::new_with_uplink(fs, uplink);
    }

    /// Push a block of complex baseband samples `(I, Q)`; returns any
    /// Synchronization Bursts decoded as a result.
    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<TetraSync> {
        let mut work = Vec::new();
        self.resampler.process(samples, &mut work);
        for &(re, im) in &work {
            let z = self.rrc.push((re, im));
            let m = self.m;
            let p = (m % SPS as u64) as usize;
            let n = m / SPS as u64; // symbol index within this timing phase
            let mut do_check = false;
            {
                let phase = &mut self.phases[p];
                if phase.have_prev {
                    let d = z.mul(phase.prev.conj());
                    phase.ring[(n % RING as u64) as usize] = d;
                    do_check = n >= (F_TO_Y_SYMBOLS + Y_SYMBOL_LEN - 1) as u64;
                }
                phase.prev = z;
                phase.have_prev = true;
            }
            // Finalize any burst candidate for this timing phase once its
            // SB2 block has arrived.
            let mut ready = Vec::new();
            self.candidates.retain(|c| {
                if c.phase == p && n as u64 >= c.y_start as u64 + Y_TO_BURST_END_SYMBOLS as u64 {
                    ready.push(*c);
                    false
                } else {
                    true
                }
            });
            for cand in ready {
                self.finalize_candidate(cand, p, n, m);
            }
            let mut nready = Vec::new();
            self.normal_candidates.retain(|c| {
                if c.phase == p && n as u64 >= c.burst_start as u64 + NORMAL_BURST_END_SYMBOL as u64
                {
                    nready.push(*c);
                    false
                } else {
                    true
                }
            });
            for cand in nready {
                self.finalize_normal_candidate(cand, p, n, m);
            }
            let mut cbr = Vec::new();
            self.cb_candidates.retain(|c| {
                if c.phase == p && n as u64 >= c.burst_start as u64 + CB_BURST_END_SYMBOL as u64 {
                    cbr.push(*c);
                    false
                } else {
                    true
                }
            });
            for cand in cbr {
                self.finalize_cb_candidate(cand, p, n, m);
            }
            let mut nubr = Vec::new();
            self.nub_candidates.retain(|c| {
                if c.phase == p && n as u64 >= c.burst_start as u64 + NUB_BURST_END_SYMBOL as u64 {
                    nubr.push(*c);
                    false
                } else {
                    true
                }
            });
            for cand in nubr {
                self.finalize_nub_candidate(cand, p, n, m);
            }
            if do_check {
                self.check_detection(p, n, m);
            }
            if self.uplink {
                let mut cb_hit = false;
                if n as usize >= CB_TRAIN_END_SYMBOL {
                    cb_hit = self.check_uplink_cb_detection(p, n as usize, m);
                }
                if !cb_hit && n >= (NUB_TRAIN_END_SYMBOL + 2) as u64 {
                    let n_end = (n - 2) as usize;
                    let m_det = m.saturating_sub(2 * SPS as u64);
                    self.check_uplink_nub_detection(p, n_end, m_det);
                }
            } else if n >= (NORMAL_TRAIN_SYMBOL + TRAIN_SYMBOLS - 1) as u64 {
                self.check_normal_detection(p, n, m);
            }
            self.m += 1;
        }

        let mut out = Vec::new();
        let m_now = self.m;
        let mut i = 0;
        while i < self.pending.len() {
            if m_now > self.pending[i].m_det + 24 {
                out.push(self.pending.remove(i).sync);
            } else {
                i += 1;
            }
        }
        out.sort_by(|a, b| {
            a.time_s
                .partial_cmp(&b.time_s)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }

    fn check_detection(&mut self, p: usize, n_end: u64, m_det: u64) {
        let ring = &self.phases[p].ring;
        let y_start_rel = n_end - (Y_SYMBOL_LEN as u64 - 1); // absolute symbol index of y start
        let y_start = y_start_rel as usize;
        let f_start = y_start - F_TO_Y_SYMBOLS;

        let mut corr = C::new(0.0, 0.0);
        let mut corr_inv = C::new(0.0, 0.0);
        let mut energy = 0.0f32;

        // `corr` correlates against the reference symbols; `corr_inv`
        // correlates against their conjugates, matching a polarity-inverted
        // (conjugated) differential signal.
        for i in 0..F_SYMBOL_LEN {
            let d = ring[(f_start + i) % RING];
            let e = self.exp_f[i];
            corr.re += d.re * e.re + d.im * e.im;
            corr.im += d.im * e.re - d.re * e.im;
            corr_inv.re += d.re * e.re - d.im * e.im;
            corr_inv.im += d.im * e.re + d.re * e.im;
            energy += d.norm2();
        }
        for i in 0..Y_SYMBOL_LEN {
            let d = ring[(y_start + i) % RING];
            let e = self.exp_y[i];
            corr.re += d.re * e.re + d.im * e.im;
            corr.im += d.im * e.re - d.re * e.im;
            corr_inv.re += d.re * e.re - d.im * e.im;
            corr_inv.im += d.im * e.re + d.re * e.im;
            energy += d.norm2();
        }
        if energy <= 0.0 {
            return;
        }
        let total_syms = (F_SYMBOL_LEN + Y_SYMBOL_LEN) as f32;
        let scale = (energy * total_syms).sqrt();
        let norm = corr.norm2().sqrt() / scale;
        let norm_inv = corr_inv.norm2().sqrt() / scale;
        let (inverted, corr, norm) = if norm_inv > norm {
            (true, corr_inv, norm_inv)
        } else {
            (false, corr, norm)
        };
        if norm < 0.65 || !norm.is_finite() {
            return;
        }

        // The angle of the correlation is the residual per-symbol rotation
        // caused by carrier frequency offset.
        let c_norm = corr.norm2().sqrt();
        if c_norm <= 0.0 {
            return;
        }

        let time_s = (m_det as f64 - 500.0 - self.rrc_delay as f64) / WORK_RATE;
        self.candidates.push(Candidate {
            phase: p,
            y_start,
            corr,
            norm,
            inverted,
            time_s,
        });
    }

    fn slice_symbols(&self, p: usize, start_sym: usize, count: usize, corr: C, out: &mut [u8]) {
        let ring = &self.phases[p].ring;
        let c_norm = corr.norm2().sqrt().max(1e-12);
        for k in 0..count {
            let d = ring[(start_sym + k) % RING];
            let re = (d.re * corr.re + d.im * corr.im) / c_norm;
            let im = (d.im * corr.re - d.re * corr.im) / c_norm;
            // Bit pair mapping: 00=+pi/4, 01=+3pi/4, 10=-pi/4, 11=-3pi/4
            let b0 = if im < 0.0 { 1 } else { 0 };
            let b1 = if re < 0.0 { 1 } else { 0 };
            out[2 * k] = b0;
            out[2 * k + 1] = b1;
        }
    }

    /// Map a burst start time to its TDMA (frame number, timeslot number)
    /// using the most recent synchronization burst as the timing anchor.
    fn tdma_frame_at(&self, time_s: f64) -> Option<(u8, u8)> {
        let anchor = self.tdma_anchor?;
        let slot_pos = (time_s - anchor.time_s) * SYMBOL_RATE / SLOT_SYMBOLS;
        if !slot_pos.is_finite() {
            return None;
        }
        let whole = slot_pos.round();
        if (slot_pos - whole).abs() > TDMA_ALIGN_TOLERANCE_SLOTS {
            return None;
        }
        let idx = (anchor.slot_idx as i64 + whole as i64).rem_euclid(SLOTS_PER_MULTIFRAME);
        Some(((idx / 4 + 1) as u8, (idx % 4 + 1) as u8))
    }

    fn set_tdma_anchor(&mut self, time_s: f64, fn_num: u8, tn: u8) {
        if (1..=18).contains(&fn_num) && (1..=4).contains(&tn) {
            let slot_idx = (fn_num - 1) * 4 + (tn - 1);
            self.tdma_anchor = Some(TdmaAnchor { time_s, slot_idx });
        }
    }

    fn finalize_candidate(&mut self, cand: Candidate, p: usize, n: u64, m_det: u64) {
        let y_start = cand.y_start;
        let _ = n;
        let sb1_start = y_start - SB1_SYMBOL_LEN;
        let mut type5 = [0u8; 120];
        self.slice_symbols(p, sb1_start, SB1_SYMBOL_LEN, cand.corr, &mut type5);
        if cand.inverted {
            invert_symbol_pairs(&mut type5);
        }
        let dec = decode_sb1(&type5);
        if dec.crc_ok {
            let scr = cell_scramb_init(dec.mcc, dec.mnc, dec.colour_code);
            self.cell = Some((dec.mcc, dec.mnc, dec.colour_code, scr));
            self.set_tdma_anchor(cand.time_s, dec.fn_num, dec.tn);
        }

        let mut bbk_bits = Vec::new();
        let mut bbk_ok = false;
        let mut sb2_bits = Vec::new();
        let mut sb2_crc_ok = false;
        if dec.crc_ok {
            let scr = cell_scramb_init(dec.mcc, dec.mnc, dec.colour_code);
            let mut bbk_onair = [0u8; 30];
            self.slice_symbols(
                p,
                y_start + BBK_SYMBOL_OFFSET_FROM_Y,
                15,
                cand.corr,
                &mut bbk_onair,
            );
            if cand.inverted {
                invert_symbol_pairs(&mut bbk_onair);
            }
            let (bits, ok) = decode_bbk(&bbk_onair, scr);
            bbk_bits = bits;
            bbk_ok = ok;
            let mut sb2_onair = [0u8; 216];
            self.slice_symbols(
                p,
                y_start + SB2_SYMBOL_OFFSET_FROM_Y,
                SB2_SYMBOL_LEN,
                cand.corr,
                &mut sb2_onair,
            );
            if cand.inverted {
                invert_symbol_pairs(&mut sb2_onair);
            }
            let (bits, ok) = decode_sb2(&sb2_onair, scr);
            sb2_bits = bits;
            sb2_crc_ok = ok;
        }

        let aach = if bbk_ok {
            Some(decode_aach(&bbk_bits, dec.fn_num == 18))
        } else {
            None
        };
        let summary = format!(
            "TETRA SB1 MCC={} MNC={} CC={} TN={} FN={} MN={} CRC={} SB2={} BBK={}",
            dec.mcc,
            dec.mnc,
            dec.colour_code,
            dec.tn,
            dec.fn_num,
            dec.mn,
            if dec.crc_ok { "OK" } else { "BAD" },
            if sb2_crc_ok { "OK" } else { "BAD" },
            if bbk_ok { "OK" } else { "BAD" }
        );
        let sync = TetraSync {
            time_s: cand.time_s,
            colour_code: dec.colour_code,
            tn: dec.tn,
            fn_num: dec.fn_num,
            r#fn: dec.fn_num,
            mn: dec.mn,
            mcc: dec.mcc,
            mnc: dec.mnc,
            crc_ok: dec.crc_ok,
            raw: dec.raw,
            burst_kind: "SB".to_owned(),
            block1_bits: Vec::new(),
            block1_crc_ok: false,
            block2_bits: Vec::new(),
            block2_crc_ok: false,
            bbk_bits,
            bbk_ok,
            sb2_bits,
            sb2_crc_ok,
            aach,
            sysinfo: None,
            l3: Vec::new(),
            reassembled: None,
            summary: summary.clone(),
            description: summary,
        };

        // De-duplicate across timing phases and neighbouring correlation
        // windows: merge detections whose burst start times are within 4
        // symbols, keeping the CRC-valid / highest-correlation one.
        let merge_window = 4.0 / SYMBOL_RATE;
        for existing in self.pending.iter_mut() {
            if (existing.sync.time_s - sync.time_s).abs() < merge_window {
                let better = (sync.crc_ok && !existing.sync.crc_ok)
                    || (sync.crc_ok == existing.sync.crc_ok && cand.norm > existing.corr);
                if better {
                    existing.sync = sync;
                    existing.corr = cand.norm;
                    existing.m_det = m_det;
                }
                return;
            }
        }
        self.pending.push(Pending {
            sync,
            corr: cand.norm,
            m_det,
        });
    }
    fn check_uplink_cb_detection(&mut self, p: usize, n_end: usize, m_det: u64) -> bool {
        if n_end < CB_TRAIN_END_SYMBOL {
            return false;
        }
        let ring = &self.phases[p].ring;
        let x_start = n_end + 1 - X_SYMBOL_LEN;
        let burst_start = n_end - CB_TRAIN_END_SYMBOL;
        let mut corr = C::new(0.0, 0.0);
        let mut corr_inv = C::new(0.0, 0.0);
        let mut energy = 0.0f32;
        for i in 0..X_SYMBOL_LEN {
            let d = ring[(x_start + i) % RING];
            let e = self.exp_x[i];
            let ei = self.exp_x_inv[i];
            corr.re += d.re * e.re + d.im * e.im;
            corr.im += d.im * e.re - d.re * e.im;
            corr_inv.re += d.re * ei.re + d.im * ei.im;
            corr_inv.im += d.im * ei.re - d.re * ei.im;
            energy += d.norm2();
        }
        if energy <= 0.0 {
            return false;
        }
        let denom = (energy * X_SYMBOL_LEN as f32).sqrt();
        let norm = corr.norm2().sqrt() / denom;
        let norm_inv = corr_inv.norm2().sqrt() / denom;
        let (inverted, corr, norm) = if norm_inv > norm {
            (true, corr_inv, norm_inv)
        } else {
            (false, corr, norm)
        };
        if norm < 0.75 || !norm.is_finite() {
            return false;
        }
        let time_s =
            (m_det as f64 - CB_TRAIN_END_SYMBOL as f64 * SPS as f64 - self.rrc_delay as f64)
                / WORK_RATE;
        self.cb_candidates.push(CbCandidate {
            phase: p,
            burst_start,
            corr,
            norm,
            inverted,
            time_s,
        });
        true
    }

    fn check_uplink_nub_detection(&mut self, p: usize, n_end: usize, m_det: u64) {
        if n_end < NUB_TRAIN_END_SYMBOL {
            return;
        }
        let ring = &self.phases[p].ring;
        let train_start = n_end + 1 - TRAIN_SYMBOLS;
        let burst_start = n_end - NUB_TRAIN_END_SYMBOL;
        let mut corr_n = C::new(0.0, 0.0);
        let mut corr_p = C::new(0.0, 0.0);
        let mut energy = 0.0f32;
        for i in 0..TRAIN_SYMBOLS {
            let d = ring[(train_start + i) % RING];
            let en = self.exp_n[i];
            let ep = self.exp_p[i];
            corr_n.re += d.re * en.re + d.im * en.im;
            corr_n.im += d.im * en.re - d.re * en.im;
            corr_p.re += d.re * ep.re + d.im * ep.im;
            corr_p.im += d.im * ep.re - d.re * ep.im;
            energy += d.norm2();
        }
        if energy <= 0.0 {
            return;
        }
        let total_syms = TRAIN_SYMBOLS as f32;
        let norm_n = corr_n.norm2().sqrt() / (energy * total_syms).sqrt();
        let norm_p = corr_p.norm2().sqrt() / (energy * total_syms).sqrt();
        let (dual, norm, corr) = if norm_p > norm_n {
            (true, norm_p, corr_p)
        } else {
            (false, norm_n, corr_n)
        };
        if norm < 0.75 || !norm.is_finite() {
            return;
        }
        let time_s =
            (m_det as f64 - NUB_TRAIN_END_SYMBOL as f64 * SPS as f64 - self.rrc_delay as f64)
                / WORK_RATE;
        self.nub_candidates.push(NormalCandidate {
            phase: p,
            burst_start,
            dual,
            corr,
            norm,
            inverted: false,
            time_s,
        });
    }

    fn finalize_cb_candidate(&mut self, cand: CbCandidate, p: usize, _n: u64, m_det: u64) {
        let Some((mcc, mnc, colour_code, scr)) = self.cell else {
            return;
        };
        let burst_start = cand.burst_start;
        let mut type4 = [0u8; 168];
        self.slice_symbols(
            p,
            burst_start + CB_PRE_DATA_START,
            CB_HALF_DATA_SYMBOLS,
            cand.corr,
            &mut type4[..84],
        );
        self.slice_symbols(
            p,
            burst_start + CB_POST_DATA_START,
            CB_HALF_DATA_SYMBOLS,
            cand.corr,
            &mut type4[84..],
        );
        if cand.inverted {
            invert_symbol_pairs(&mut type4);
        }
        scramb_xor(scr, &mut type4);
        let type3 = block_deinterleave(168, 13, &type4);
        let mut soft = [0i8; 448];
        for (j_idx, &bit) in type3.iter().enumerate() {
            let k = punctured_mother_index(j_idx + 1);
            if k < soft.len() {
                soft[k] = if bit == 0 { 1 } else { -1 };
            }
        }
        let type2 = viterbi_decode(&soft, 112);
        let crc_ok = crc16_bits(&type2[..108], 0xFFFF) == TETRA_CRC_OK;
        if !crc_ok {
            return;
        }
        let block1_bits = type2[..92].to_vec();
        let mut l3 = Vec::new();
        if let Some(info) = decode_uplink_mac(&block1_bits, true) {
            l3.push(info);
        }
        let mut summary = format!("TETRA CB MCC={} MNC={} CC={} CRC=OK", mcc, mnc, colour_code);
        for info in &l3 {
            summary.push(' ');
            summary.push_str(&info.summary);
        }
        let sync = TetraSync {
            time_s: cand.time_s,
            colour_code,
            tn: 0,
            fn_num: 0,
            r#fn: 0,
            mn: 0,
            mcc,
            mnc,
            crc_ok,
            raw: Vec::new(),
            burst_kind: "CB".to_owned(),
            block1_bits,
            block1_crc_ok: crc_ok,
            block2_bits: Vec::new(),
            block2_crc_ok: false,
            bbk_bits: Vec::new(),
            bbk_ok: false,
            sb2_bits: Vec::new(),
            sb2_crc_ok: false,
            aach: None,
            sysinfo: None,
            l3,
            reassembled: None,
            summary: summary.clone(),
            description: summary,
        };
        let merge_window = 4.0 / SYMBOL_RATE;
        for existing in self.pending.iter_mut() {
            if (existing.sync.time_s - sync.time_s).abs() < merge_window
                && existing.sync.burst_kind == "CB"
            {
                let better = (sync.crc_ok && !existing.sync.crc_ok)
                    || (sync.crc_ok == existing.sync.crc_ok && cand.norm > existing.corr);
                if better {
                    existing.sync = sync;
                    existing.corr = cand.norm;
                    existing.m_det = m_det;
                }
                return;
            }
        }
        self.pending.push(Pending {
            sync,
            corr: cand.norm,
            m_det,
        });
    }

    fn finalize_nub_candidate(&mut self, cand: NormalCandidate, p: usize, _n: u64, m_det: u64) {
        let Some((mcc, mnc, colour_code, scr)) = self.cell else {
            return;
        };
        let burst_start = cand.burst_start;
        let mut b1 = [0u8; 216];
        let mut b2 = [0u8; 216];
        self.slice_symbols(
            p,
            burst_start + NUB_BLOCK1_START,
            NORMAL_BLOCK_SYMBOLS,
            cand.corr,
            &mut b1,
        );
        self.slice_symbols(
            p,
            burst_start + NUB_BLOCK2_START,
            NORMAL_BLOCK_SYMBOLS,
            cand.corr,
            &mut b2,
        );
        // A training-sequence match cannot tell normal-polarity from
        // polarity-inverted (conjugated) symbols: NTS2 aliases inverted
        // NTS1.  Try the natural interpretation first, then the conjugate
        // with every dibit's first bit flipped.
        let mut decoded: Option<(Vec<u8>, bool, Vec<u8>, bool, &'static str)> = None;
        if cand.dual {
            let (d1, c1) = decode_sb2(&b1, scr);
            let (d2, c2) = decode_sb2(&b2, scr);
            if c1 && c2 {
                decoded = Some((d1, c1, d2, c2, "NUB2"));
            } else {
                let mut ib1 = b1;
                let mut ib2 = b2;
                invert_symbol_pairs(&mut ib1);
                invert_symbol_pairs(&mut ib2);
                let (d1, c1) = decode_sb2(&ib1, scr);
                let (d2, c2) = decode_sb2(&ib2, scr);
                if c1 && c2 {
                    decoded = Some((d1, c1, d2, c2, "NUB2"));
                } else {
                    let mut combined = [0u8; 432];
                    combined[..216].copy_from_slice(&ib1);
                    combined[216..].copy_from_slice(&ib2);
                    let (d, ok) = decode_sch_f(&combined, scr);
                    if ok {
                        decoded = Some((d, ok, Vec::new(), false, "NUB"));
                    }
                }
            }
        } else {
            let mut combined = [0u8; 432];
            combined[..216].copy_from_slice(&b1);
            combined[216..].copy_from_slice(&b2);
            let (d, ok) = decode_sch_f(&combined, scr);
            if ok {
                decoded = Some((d, ok, Vec::new(), false, "NUB"));
            } else {
                let mut ib1 = b1;
                let mut ib2 = b2;
                invert_symbol_pairs(&mut ib1);
                invert_symbol_pairs(&mut ib2);
                let (d1, c1) = decode_sb2(&ib1, scr);
                let (d2, c2) = decode_sb2(&ib2, scr);
                if c1 && c2 {
                    decoded = Some((d1, c1, d2, c2, "NUB2"));
                }
            }
        }
        let Some((block1_bits, block1_crc_ok, block2_bits, block2_crc_ok, kind)) = decoded else {
            return;
        };
        let mut l3 = Vec::new();
        if kind == "NUB" && block1_crc_ok {
            if let Some(info) = decode_uplink_mac(&block1_bits, false) {
                l3.push(info);
            }
        }
        let mut summary = format!(
            "TETRA {} MCC={} MNC={} CC={} BLK1={} BLK2={}",
            kind,
            mcc,
            mnc,
            colour_code,
            if block1_crc_ok { "OK" } else { "BAD" },
            if cand.dual {
                if block2_crc_ok { "OK" } else { "BAD" }
            } else {
                "-"
            }
        );
        for info in &l3 {
            summary.push(' ');
            summary.push_str(&info.summary);
        }
        let sync = TetraSync {
            time_s: cand.time_s,
            colour_code,
            tn: 0,
            fn_num: 0,
            r#fn: 0,
            mn: 0,
            mcc,
            mnc,
            crc_ok: block1_crc_ok && (!cand.dual || block2_crc_ok),
            raw: Vec::new(),
            burst_kind: kind.to_owned(),
            block1_bits,
            block1_crc_ok,
            block2_bits,
            block2_crc_ok,
            bbk_bits: Vec::new(),
            bbk_ok: false,
            sb2_bits: Vec::new(),
            sb2_crc_ok: false,
            aach: None,
            sysinfo: None,
            l3,
            reassembled: None,
            summary: summary.clone(),
            description: summary,
        };
        let merge_window = 4.0 / SYMBOL_RATE;
        for existing in self.pending.iter_mut() {
            if (existing.sync.time_s - sync.time_s).abs() < merge_window
                && existing.sync.burst_kind == sync.burst_kind
            {
                let better = (sync.crc_ok && !existing.sync.crc_ok)
                    || (sync.crc_ok == existing.sync.crc_ok && cand.norm > existing.corr);
                if better {
                    existing.sync = sync;
                    existing.corr = cand.norm;
                    existing.m_det = m_det;
                }
                return;
            }
        }
        self.pending.push(Pending {
            sync,
            corr: cand.norm,
            m_det,
        });
    }

    fn check_normal_detection(&mut self, p: usize, n_end: u64, m_det: u64) {
        let ring = &self.phases[p].ring;
        let burst_start = (n_end as usize) - (NORMAL_TRAIN_SYMBOL + TRAIN_SYMBOLS - 1);
        let q_start = burst_start;
        let train_start = burst_start + NORMAL_TRAIN_SYMBOL;

        let mut corr_q = C::new(0.0, 0.0);
        let mut corr_q_inv = C::new(0.0, 0.0);
        let mut corr_n = C::new(0.0, 0.0);
        let mut corr_p = C::new(0.0, 0.0);
        let mut energy = 0.0f32;
        // The start `q` training sequence disambiguates symbol polarity:
        // NTS2 (p) is the conjugate of NTS1 (n), so a polarity-inverted
        // burst aliases one training sequence onto the other.
        for i in 0..Q_START_SYMBOLS {
            let d = ring[(q_start + i) % RING];
            let e = self.exp_qs[i];
            corr_q.re += d.re * e.re + d.im * e.im;
            corr_q.im += d.im * e.re - d.re * e.im;
            corr_q_inv.re += d.re * e.re - d.im * e.im;
            corr_q_inv.im += d.im * e.re + d.re * e.im;
            energy += d.norm2();
        }
        let mut train_energy = 0.0f32;
        for i in 0..TRAIN_SYMBOLS {
            let d = ring[(train_start + i) % RING];
            let en = self.exp_n[i];
            let ep = self.exp_p[i];
            corr_n.re += d.re * en.re + d.im * en.im;
            corr_n.im += d.im * en.re - d.re * en.im;
            corr_p.re += d.re * ep.re + d.im * ep.im;
            corr_p.im += d.im * ep.re - d.re * ep.im;
            train_energy += d.norm2();
        }
        energy += train_energy;
        if energy <= 0.0 || train_energy <= 0.0 {
            return;
        }
        let add = |a: C, b: C| C::new(a.re + b.re, a.im + b.im);
        let hypotheses = [
            // Normal polarity: q + n => single SCH/F, q + p => dual NDB2.
            (add(corr_q, corr_n), false, false),
            (add(corr_q, corr_p), true, false),
            // Inverted polarity: the reference symbols are conjugated, which
            // maps n onto p and p onto n.
            (add(corr_q_inv, corr_p), false, true),
            (add(corr_q_inv, corr_n), true, true),
        ];
        let mut best = hypotheses[0];
        for &hyp in hypotheses.iter().skip(1) {
            if hyp.0.norm2() > best.0.norm2() {
                best = hyp;
            }
        }
        let (corr, dual, inverted) = best;
        let total_syms = (Q_START_SYMBOLS + TRAIN_SYMBOLS) as f32;
        let norm = corr.norm2().sqrt() / (energy * total_syms).sqrt();
        if norm < 0.72 || !norm.is_finite() {
            return;
        }
        // The detection point is the last of the 11 training symbols at
        // symbol 122, i.e. symbol 132 of the burst: 132 * 4 work samples.
        let time_s = (m_det as f64 - 132.0 * SPS as f64 - self.rrc_delay as f64) / WORK_RATE;
        self.normal_candidates.push(NormalCandidate {
            phase: p,
            burst_start,
            dual,
            corr,
            norm,
            inverted,
            time_s,
        });
    }

    fn finalize_normal_candidate(&mut self, cand: NormalCandidate, p: usize, n: u64, m_det: u64) {
        let Some((mcc, mnc, colour_code, scr)) = self.cell else {
            return;
        };
        let _ = n;
        // The ACCESS-ASSIGN layout differs on frame number 18. Normal bursts
        // have no embedded frame number, so derive it from the most recent
        // synchronization burst when the burst is aligned to the TDMA grid.
        let f18 = self
            .tdma_frame_at(cand.time_s)
            .map(|(fn_num, _)| fn_num == 18)
            .unwrap_or(false);
        // BBK: 14 bits before the mid training sequence + 16 bits after.
        let mut bbk_onair = [0u8; 30];
        let ring = &self.phases[p].ring;
        let c_norm = cand.corr.norm2().sqrt().max(1e-12);
        let fill = |start_sym: usize, count: usize, out: &mut [u8]| {
            for k in 0..count {
                let d = ring[(start_sym + k) % RING];
                let re = (d.re * cand.corr.re + d.im * cand.corr.im) / c_norm;
                let im = (d.im * cand.corr.re - d.re * cand.corr.im) / c_norm;
                out[2 * k] = if im < 0.0 { 1 } else { 0 };
                out[2 * k + 1] = if re < 0.0 { 1 } else { 0 };
            }
        };
        let mut bbk1 = [0u8; 14];
        let mut bbk2 = [0u8; 16];
        fill(cand.burst_start + NORMAL_BBK1_SYMBOL, 7, &mut bbk1);
        fill(cand.burst_start + NORMAL_BBK2_SYMBOL, 8, &mut bbk2);
        bbk_onair[..14].copy_from_slice(&bbk1);
        bbk_onair[14..].copy_from_slice(&bbk2);
        if cand.inverted {
            invert_symbol_pairs(&mut bbk_onair);
        }
        let (bbk_bits, bbk_ok) = decode_bbk(&bbk_onair, scr);
        let aach = if bbk_ok {
            Some(decode_aach(&bbk_bits, f18))
        } else {
            None
        };

        let (block1_bits, block1_crc_ok, block2_bits, block2_crc_ok) = {
            let mut b1 = [0u8; 216];
            let mut b2 = [0u8; 216];
            fill(
                cand.burst_start + NORMAL_BLK1_SYMBOL,
                NORMAL_BLOCK_SYMBOLS,
                &mut b1,
            );
            fill(
                cand.burst_start + NORMAL_BLK2_SYMBOL,
                NORMAL_BLOCK_SYMBOLS,
                &mut b2,
            );
            if cand.inverted {
                invert_symbol_pairs(&mut b1);
                invert_symbol_pairs(&mut b2);
            }
            if cand.dual {
                let (d1, c1) = decode_sb2(&b1, scr);
                let (d2, c2) = decode_sb2(&b2, scr);
                (d1, c1, d2, c2)
            } else {
                let mut combined = [0u8; 432];
                combined[..216].copy_from_slice(&b1);
                combined[216..].copy_from_slice(&b2);
                let (d, ok) = decode_sch_f(&combined, scr);
                (d, ok, Vec::new(), false)
            }
        };

        let kind = if cand.dual { "NDB2" } else { "NDB" };
        let sysinfo = if !cand.dual && block1_crc_ok {
            decode_sysinfo(&block1_bits)
        } else {
            None
        };
        let mut l3 = Vec::new();
        if !cand.dual && block1_crc_ok && sysinfo.is_none() {
            if let Some(info) = decode_mac_info(&block1_bits) {
                l3.push(info);
            }
        } else if cand.dual {
            if block1_crc_ok {
                if let Some(info) = decode_mac_info(&block1_bits) {
                    l3.push(info);
                }
            }
            if block2_crc_ok {
                if let Some(info) = decode_mac_info(&block2_bits) {
                    l3.push(info);
                }
            }
        }
        let summary = format!(
            "TETRA {} MCC={} MNC={} CC={} BBK={} BLK1={} BLK2={}{}",
            kind,
            mcc,
            mnc,
            colour_code,
            if bbk_ok { "OK" } else { "BAD" },
            if block1_crc_ok { "OK" } else { "BAD" },
            if cand.dual {
                if block2_crc_ok { "OK" } else { "BAD" }
            } else {
                "-"
            },
            sysinfo
                .as_ref()
                .map(|si| format!(" SYSINFO {} LA={}", si.summary, si.location_area))
                .unwrap_or_default()
        );
        let reassembled = self.reassemble_fragments(&l3);
        let sync = TetraSync {
            time_s: cand.time_s,
            colour_code,
            tn: 0,
            fn_num: 0,
            r#fn: 0,
            mn: 0,
            mcc,
            mnc,
            crc_ok: block1_crc_ok && (!cand.dual || block2_crc_ok),
            raw: Vec::new(),
            burst_kind: kind.to_owned(),
            block1_bits,
            block1_crc_ok,
            block2_bits,
            block2_crc_ok,
            bbk_bits,
            bbk_ok,
            sb2_bits: Vec::new(),
            sb2_crc_ok: false,
            aach,
            sysinfo,
            l3,
            reassembled,
            summary: summary.clone(),
            description: summary,
        };
        let merge_window = 4.0 / SYMBOL_RATE;
        for existing in self.pending.iter_mut() {
            if (existing.sync.time_s - sync.time_s).abs() < merge_window
                && existing.sync.burst_kind == sync.burst_kind
            {
                let better = (sync.crc_ok && !existing.sync.crc_ok)
                    || (sync.crc_ok == existing.sync.crc_ok && cand.norm > existing.corr);
                if better {
                    existing.sync = sync;
                    existing.corr = cand.norm;
                    existing.m_det = m_det;
                }
                return;
            }
        }
        self.pending.push(Pending {
            sync,
            corr: cand.norm,
            m_det,
        });
    }
}

/// Convenience one-shot decoder: decode all synchronization bursts in
/// `samples` (complex baseband at `sample_rate` Hz).
pub fn decode_tetra(samples: &[(f32, f32)], sample_rate: f64) -> Vec<TetraSync> {
    let mut dec = TetraDecoder::new(sample_rate);
    dec.push(samples)
}

// ---------------------------------------------------------------------------
// SB1 block decoding
// ---------------------------------------------------------------------------

struct Sb1Fields {
    raw: Vec<u8>,
    crc_ok: bool,
    colour_code: u8,
    tn: u8,
    fn_num: u8,
    mn: u8,
    mcc: u16,
    mnc: u16,
}

fn bits_to_uint(bits: &[u8], offset: usize, len: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..len {
        v = (v << 1) | (bits[offset + i] & 1) as u32;
    }
    v
}

/// Decode 120 on-air (type-5) SB1 bits into SB1 fields.
fn decode_sb1(type5: &[u8; 120]) -> Sb1Fields {
    // 1. Descramble with the fixed BSCH scrambling initialisation.
    let mut type4 = *type5;
    scramb_xor(SCRAMB_INIT, &mut type4);

    // 2. Block deinterleave K=120, a=11.
    let type3 = block_deinterleave(120, 11, &type4);

    // 3. Depuncture rate 2/3 into the rate-1/4 mother code (320 bits).
    let mut soft = [0i8; 320];
    for (j_idx, &bit) in type3.iter().enumerate() {
        let k = punctured_mother_index(j_idx + 1);
        soft[k] = if bit == 0 { 1 } else { -1 };
    }

    // 4. Viterbi decode 80 type-2 bits (76 data+CRC + 4 zero tail bits).
    let type2 = viterbi_decode(&soft, 80);

    // 5. CRC-16 over 60 type-1 bits + 16 inverted CRC bits.
    let crc = crc16_bits(&type2[..76], 0xFFFF);
    let crc_ok = crc == TETRA_CRC_OK;

    let raw = type2[..60].to_vec();

    let colour_code = bits_to_uint(&type2, 4, 6) as u8;
    let tn = bits_to_uint(&type2, 10, 2) as u8 + 1;
    let fn_num = bits_to_uint(&type2, 12, 5) as u8;
    let mn = bits_to_uint(&type2, 17, 6) as u8;
    let mcc = bits_to_uint(&type2, 31, 10) as u16;
    let mnc = bits_to_uint(&type2, 41, 14) as u16;

    Sb1Fields {
        raw,
        crc_ok,
        colour_code,
        tn,
        fn_num,
        mn,
        mcc,
        mnc,
    }
}

/// Per-cell scrambling initialisation derived from MCC, MNC and colour code
/// (reference `tetra_scramb_get_init`).
fn cell_scramb_init(mcc: u16, mnc: u16, colour_code: u8) -> u32 {
    let v =
        (colour_code as u32 & 0x3f) | ((mnc as u32 & 0x3fff) << 6) | ((mcc as u32 & 0x3ff) << 20);
    (v << 2) | SCRAMB_INIT
}

/// Shortened (30,14) Reed-Muller generator matrix (systematic: top 14 bits
/// are the data, lower 16 bits the parity).
const RM_30_14_GEN: [[u8; 16]; 14] = [
    [1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
    [1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0],
    [0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0],
    [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1],
    [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1],
    [0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1],
    [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1],
    [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
];

fn rm3014_parity(data: &[u8]) -> [u8; 16] {
    let mut parity = [0u8; 16];
    for i in 0..14 {
        if data.get(i).copied().unwrap_or(0) & 1 != 0 {
            for j in 0..16 {
                parity[j] ^= RM_30_14_GEN[i][j];
            }
        }
    }
    parity
}

/// Decode the 30-bit BBK block: descramble with the cell scrambling code,
/// then extract the systematic 14 data bits and verify the RM(30,14) parity.
fn decode_bbk(type5: &[u8; 30], scramb_init: u32) -> (Vec<u8>, bool) {
    let mut type4 = *type5;
    scramb_xor(scramb_init, &mut type4);
    let data = type4[..14].to_vec();
    let expected = rm3014_parity(&data);
    let parity = &type4[14..30];
    let ok = expected.iter().zip(parity.iter()).all(|(a, b)| a == b);
    (data, ok)
}

/// Decode the 216-bit SB2 block: descramble with the cell scrambling code,
/// deinterleave K=216/a=101, depuncture rate-2/3, Viterbi-decode 144 type-2
/// bits and validate the CRC-16 over the 124 type-1 bits + CRC.
fn decode_sb2(type5: &[u8; 216], scramb_init: u32) -> (Vec<u8>, bool) {
    let mut type4 = *type5;
    scramb_xor(scramb_init, &mut type4);
    let type3 = block_deinterleave(216, 101, &type4);
    let mut soft = [0i8; 576];
    for (j_idx, &bit) in type3.iter().enumerate() {
        let k = punctured_mother_index(j_idx + 1);
        if k < soft.len() {
            soft[k] = if bit == 0 { 1 } else { -1 };
        }
    }
    let type2 = viterbi_decode(&soft, 144);
    let crc = crc16_bits(&type2[..140], 0xFFFF);
    let crc_ok = crc == TETRA_CRC_OK;
    (type2[..124].to_vec(), crc_ok)
}

/// Decode the combined 432-bit SCH/F block (K=432/a=103 interleave,
/// 288 type-2 bits -> 268 data bits + 16 CRC + 4 tail).
fn decode_sch_f(type5: &[u8; 432], scramb_init: u32) -> (Vec<u8>, bool) {
    let mut type4 = *type5;
    scramb_xor(scramb_init, &mut type4);
    let type3 = block_deinterleave(432, 103, &type4);
    let mut soft = [0i8; 1152];
    for (j_idx, &bit) in type3.iter().enumerate() {
        let k = punctured_mother_index(j_idx + 1);
        if k < soft.len() {
            soft[k] = if bit == 0 { 1 } else { -1 };
        }
    }
    let type2 = viterbi_decode(&soft, 288);
    let crc = crc16_bits(&type2[..284], 0xFFFF);
    let crc_ok = crc == TETRA_CRC_OK;
    (type2[..268].to_vec(), crc_ok)
}

fn access_field(field: u8) -> (u8, u8) {
    ((field >> 4) & 0x3, field & 0xf)
}

/// Decode the 14-bit ACCESS-ASSIGN PDU (reference `macpdu_decode_access_assign`).
fn decode_aach(bits: &[u8], f18: bool) -> TetraAach {
    if bits.len() < 14 {
        return TetraAach {
            hdr: 0,
            dl_usage: None,
            ul_usage: None,
            access1: None,
            access2: None,
            summary: String::new(),
        };
    }
    let hdr = bits_to_uint(bits, 0, 2) as u8;
    let field1 = bits_to_uint(bits, 2, 6) as u8;
    let field2 = bits_to_uint(bits, 8, 6) as u8;
    let mut dl_usage = None;
    let mut ul_usage = None;
    let mut access1 = None;
    let mut access2 = None;
    if !f18 {
        match hdr {
            0 => {
                access1 = Some(access_field(field1));
                access2 = Some(access_field(field2));
            }
            1 | 2 => {
                dl_usage = Some(field1);
                access2 = Some(access_field(field2));
            }
            _ => {
                dl_usage = Some(field1);
                ul_usage = Some(field2);
            }
        }
    } else {
        match hdr {
            0 | 1 | 2 => {
                access1 = Some(access_field(field1));
                access2 = Some(access_field(field2));
            }
            _ => {
                access2 = Some(access_field(field2));
            }
        }
    }
    let mut parts = Vec::new();
    if let Some((code, bfl)) = access1 {
        parts.push(format!("ACCESS1={}/{bfl}", (b'A' + code) as char));
    }
    if let Some((code, bfl)) = access2 {
        parts.push(format!("ACCESS2={}/{bfl}", (b'A' + code) as char));
    }
    if let Some(d) = dl_usage {
        let name = if d <= 3 {
            match d {
                0 => "UNALLOC",
                1 => "ASS_CTRL",
                2 => "COM_CTRL",
                _ => "RESERVED",
            }
        } else {
            "TRAFFIC"
        };
        parts.push(format!("DL={name}({d})"));
    }
    if let Some(u) = ul_usage {
        parts.push(format!(
            "UL={}({u})",
            if u == 0 { "UNALLOC" } else { "TRAFFIC" }
        ));
    }
    let summary = format!("AACH hdr={hdr} {}", parts.join(" "));
    TetraAach {
        hdr,
        dl_usage,
        ul_usage,
        access1,
        access2,
        summary,
    }
}

fn tetra_dl_carrier_hz(band: u8, carrier: u16, offset: u8) -> u32 {
    const OFF: [i32; 4] = [0, 6250, -6250, 12500];
    let base =
        band as i64 * 100_000_000 + carrier as i64 * 25_000 + OFF[(offset & 3) as usize] as i64;
    base.max(0) as u32
}

fn tetra_ul_carrier_hz(
    band: u8,
    carrier: u16,
    offset: u8,
    duplex: u8,
    reverse: bool,
) -> Option<u32> {
    // TS 100 392-15 table 2, kHz (-1 = reserved).
    const DUPLEX: [[i32; 16]; 8] = [
        [
            -1, 1600, 10000, 10000, 10000, 10000, 10000, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ],
        [
            -1, 4500, -1, 36000, 7000, -1, -1, -1, 45000, 45000, -1, -1, -1, -1, -1, -1,
        ],
        [0; 16],
        [
            -1, -1, -1, 8000, 8000, -1, -1, -1, 18000, 18000, -1, -1, -1, -1, -1, -1,
        ],
        [
            -1, -1, -1, 18000, 5000, -1, 30000, 30000, -1, 39000, -1, -1, -1, -1, -1, -1,
        ],
        [
            -1, -1, -1, -1, 9500, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ],
        [-1; 16],
        [-1; 16],
    ];
    let spacing = DUPLEX[(duplex & 7) as usize][(band & 15) as usize];
    if spacing < 0 {
        return None;
    }
    let dl = tetra_dl_carrier_hz(band, carrier, offset) as i64;
    let ul = if reverse {
        dl + spacing as i64 * 1000
    } else {
        dl - spacing as i64 * 1000
    };
    (ul > 0).then_some(ul as u32)
}

/// Parse the MAC-BROADCAST / SYSINFO PDU at the start of an SCH/F block
/// (reference `macpdu_decode_sysinfo`).
fn decode_sysinfo(bits: &[u8]) -> Option<TetraSysInfo> {
    if bits.len() < 124 {
        return None;
    }
    if bits_to_uint(bits, 0, 2) != 2 || bits_to_uint(bits, 2, 2) != 0 {
        return None;
    }
    let main_carrier = bits_to_uint(bits, 4, 12) as u16;
    let freq_band = bits_to_uint(bits, 16, 4) as u8;
    let freq_offset = bits_to_uint(bits, 20, 2) as u8;
    let duplex_spacing = bits_to_uint(bits, 22, 3) as u8;
    let reverse_operation = bits_to_uint(bits, 25, 1) != 0;
    let num_csch = bits_to_uint(bits, 26, 2) as u8;
    let ms_txpwr_max_cell = bits_to_uint(bits, 28, 3) as u8;
    let rxlev_access_min = bits_to_uint(bits, 31, 4) as u8;
    let access_parameter = bits_to_uint(bits, 35, 4) as u8;
    let radio_dl_timeout = bits_to_uint(bits, 39, 4) as u8;
    let cck_valid_no_hf = bits_to_uint(bits, 43, 1) != 0;
    let cck_or_hf = bits_to_uint(bits, 44, 16) as u16;
    let option_field = bits_to_uint(bits, 60, 2) as u8;
    let option_value = bits_to_uint(bits, 62, 20);
    let location_area = bits_to_uint(bits, 82, 14) as u16;
    let subscriber_class = bits_to_uint(bits, 96, 16) as u16;
    let bs_service_details = bits_to_uint(bits, 112, 12) as u16;
    let dl_freq_hz = tetra_dl_carrier_hz(freq_band, main_carrier, freq_offset);
    let ul_freq_hz = tetra_ul_carrier_hz(
        freq_band,
        main_carrier,
        freq_offset,
        duplex_spacing,
        reverse_operation,
    );
    let summary = format!(
        "carrier={} band={} offset={} dl={:.3}MHz",
        main_carrier,
        freq_band,
        freq_offset,
        dl_freq_hz as f64 / 1e6
    );
    Some(TetraSysInfo {
        main_carrier,
        freq_band,
        freq_offset,
        duplex_spacing,
        reverse_operation,
        num_csch,
        ms_txpwr_max_cell,
        rxlev_access_min,
        access_parameter,
        radio_dl_timeout,
        cck_valid_no_hf,
        cck_id: if cck_valid_no_hf { cck_or_hf } else { 0 },
        hyperframe_number: if cck_valid_no_hf { 0 } else { cck_or_hf },
        option_field,
        option_value,
        location_area,
        subscriber_class,
        bs_service_details,
        dl_freq_hz,
        ul_freq_hz,
        summary,
    })
}

fn read_bits(bits: &[u8], pos: &mut usize, len: usize) -> Option<u32> {
    if *pos + len > bits.len() {
        return None;
    }
    let v = bits_to_uint(bits, *pos, len);
    *pos += len;
    Some(v)
}

fn read_bit(bits: &[u8], pos: &mut usize) -> Option<u8> {
    read_bits(bits, pos, 1).map(|v| v as u8)
}

/// Decode a channel allocation element (reference `macpdu_decode_chan_alloc`).
fn decode_chan_alloc(bits: &[u8], pos: &mut usize) -> Option<TetraChanAlloc> {
    let alloc_type = read_bits(bits, pos, 2)? as u8;
    let timeslot = read_bits(bits, pos, 4)? as u8;
    let ul_dl = read_bits(bits, pos, 2)? as u8;
    let clch_perm = read_bit(bits, pos)? != 0;
    let cell_change = read_bit(bits, pos)? != 0;
    let carrier_nr = read_bits(bits, pos, 12)? as u16;
    let ext_carrier_present = read_bit(bits, pos)? != 0;
    let (mut freq_band, mut freq_offset, mut duplex_spacing, mut reverse_operation) =
        (None, None, None, None);
    if ext_carrier_present {
        freq_band = Some(read_bits(bits, pos, 4)? as u8);
        freq_offset = Some(read_bits(bits, pos, 2)? as u8);
        duplex_spacing = Some(read_bits(bits, pos, 3)? as u8);
        reverse_operation = Some(read_bit(bits, pos)? != 0);
    }
    let monitoring_pattern = read_bits(bits, pos, 2)? as u8;
    let monitoring_f18 = if monitoring_pattern == 0 {
        Some(read_bits(bits, pos, 2)? as u8)
    } else {
        None
    };
    let mut augmentation = None;
    let mut aug_ul_dl_assignment = None;
    let mut aug_bandwidth = None;
    let mut aug_modulation = None;
    let mut aug_max_ul_qam = None;
    let mut aug_conf_chan_status = None;
    let mut aug_bs_imbalance = None;
    let mut aug_bs_tx_rel = None;
    let mut aug_napping = None;
    let mut aug_napping_extra = None;
    if ul_dl == 0 {
        aug_ul_dl_assignment = Some(read_bits(bits, pos, 2)? as u8);
        aug_bandwidth = Some(read_bits(bits, pos, 3)? as u8);
        aug_modulation = Some(read_bits(bits, pos, 3)? as u8);
        aug_max_ul_qam = Some(read_bits(bits, pos, 3)? as u8);
        let _reserved = read_bits(bits, pos, 3)?;
        aug_conf_chan_status = Some(read_bits(bits, pos, 3)? as u8);
        aug_bs_imbalance = Some(read_bits(bits, pos, 4)? as u8);
        aug_bs_tx_rel = Some(read_bits(bits, pos, 5)? as u8);
        let napping = read_bits(bits, pos, 2)? as u8;
        aug_napping = Some(napping);
        if napping == 1 {
            aug_napping_extra = Some(read_bits(bits, pos, 11)? as u16);
        }
        let _reserved2 = read_bits(bits, pos, 4)?;
        let x = read_bit(bits, pos)?;
        if x != 0 {
            read_bits(bits, pos, 16)?;
        }
        let y = read_bit(bits, pos)?;
        if y != 0 {
            read_bits(bits, pos, 16)?;
        }
        let _z = read_bit(bits, pos)?;
        augmentation = Some(ul_dl);
    }
    let ext = freq_band
        .map(|b| format!(" band={b} offset={}", freq_offset.unwrap_or(0)))
        .unwrap_or_default();
    let mut summary = format!(
        "ChanAlloc type={alloc_type} ts={timeslot} ul_dl={ul_dl} carrier={carrier_nr}{ext} mon={monitoring_pattern}"
    );
    if augmentation.is_some() {
        if let (Some(ass), Some(bw), Some(modn), Some(qam)) = (
            aug_ul_dl_assignment,
            aug_bandwidth,
            aug_modulation,
            aug_max_ul_qam,
        ) {
            summary.push_str(&format!(
                " aug_uldl={ass} bw={bw} mod={modn} max_ul_qam={qam}"
            ));
        }
        if let (Some(conf), Some(imb), Some(rel)) =
            (aug_conf_chan_status, aug_bs_imbalance, aug_bs_tx_rel)
        {
            summary.push_str(&format!(" conf={conf} imbalance={imb} tx_rel={rel}"));
        }
        if let Some(napping) = aug_napping {
            match aug_napping_extra {
                Some(extra) => summary.push_str(&format!(" napping={napping}/{extra}")),
                None => summary.push_str(&format!(" napping={napping}")),
            }
        }
    }
    Some(TetraChanAlloc {
        alloc_type,
        timeslot,
        ul_dl,
        clch_perm,
        cell_change,
        carrier_nr,
        ext_carrier_present,
        freq_band,
        freq_offset,
        duplex_spacing,
        reverse_operation,
        monitoring_pattern,
        monitoring_f18,
        augmentation,
        aug_ul_dl_assignment,
        aug_bandwidth,
        aug_modulation,
        aug_max_ul_qam,
        aug_conf_chan_status,
        aug_bs_imbalance,
        aug_bs_tx_rel,
        aug_napping,
        aug_napping_extra,
        summary,
    })
}

fn decode_mac_length(length_ind: u32) -> Option<usize> {
    match length_ind {
        0 | 0x3b | 0x3c | 0x3d => None,
        1..=0x12 => Some(length_ind as usize * 8),
        0x13..=0x3a => Some((18 + (length_ind - 18)) as usize * 8),
        0x3e | 0x3f => None, // slot filled / start fragment: use rest of block
        _ => None,
    }
}

fn strip_fill_bits(payload: &mut Vec<u8>) {
    if let Some(pos) = payload.iter().rposition(|&b| b & 1 != 0) {
        payload.truncate(pos);
    }
}

fn llc_name(pdut: u8) -> &'static str {
    match pdut {
        0 => "BL-ADATA",
        1 => "BL-DATA",
        2 => "BL-UDATA",
        3 => "BL-ACK",
        4 => "BL-ADATA-FCS",
        5 => "BL-DATA-FCS",
        6 => "BL-UDATA-FCS",
        7 => "BL-ACK-FCS",
        8 => "AL-SETUP",
        9 => "AL-DATA/FINAL",
        10 => "AL-UDATA/UFINAL",
        11 => "AL-ACK/RNR",
        12 => "AL-RECONNECT",
        13 => "AL-SUPPLEMENTARY",
        14 => "AL-L2SIG",
        15 => "AL-DISC",
        _ => "?",
    }
}

fn llc_fcs_bits(bits: &[u8]) -> u32 {
    let len = bits.len();
    let mut crc: u32 = 0xFFFF_FFFF;
    if len < 32 {
        crc <<= 32 - len;
    }
    for &b in bits {
        let bit = ((b & 1) ^ ((crc >> 31) as u8 & 1)) & 1;
        crc <<= 1;
        if bit != 0 {
            crc ^= 0x04C1_1DB7;
        }
    }
    !crc
}

fn cmce_pdu_name(pdut: u32) -> Option<&'static str> {
    Some(match pdut {
        0x00 => "D-ALERT",
        0x01 => "D-CALL PROCEEDING",
        0x02 => "D-CONNECT",
        0x03 => "D-CONNECT ACK",
        0x04 => "D-DISCONNECT",
        0x05 => "D-INFO",
        0x06 => "D-RELEASE",
        0x07 => "D-SETUP",
        0x08 => "D-STATUS",
        0x09 => "D-TX CEASED",
        0x0a => "D-TX CONTINUE",
        0x0b => "D-TX GRANTED",
        0x0c => "D-TX WAIT",
        0x0d => "D-TX INTERRUPT",
        0x0e => "D-CALL RESTORE",
        0x0f => "D-SDS DATA",
        0x10 => "D-FACILITY",
        _ => return None,
    })
}

fn mm_pdu_name(pdut: u32) -> Option<&'static str> {
    Some(match pdut {
        0x0 => "D-OTAR",
        0x1 => "D-AUTH",
        0x2 => "D-CK-CHG-DEM",
        0x3 => "D-DISABLE",
        0x4 => "D-ENABLE",
        0x5 => "D-LOC-UPD-ACC",
        0x6 => "D-LOC-UPD-CMD",
        0x7 => "D-LOC-UPD-REJ",
        0x9 => "D-LOC-UPD-PROC",
        0xa => "D-ATT-DET-GRP",
        0xb => "D-ATT-DET-GRP-ACK",
        0xc => "D-MM-STATUS",
        0xf => "D-MM-PDU-NOTSUPP",
        _ => return None,
    })
}

fn sndcp_pdu_name(pdut: u32) -> Option<&'static str> {
    Some(match pdut {
        0x0 => "ACT-PDP-ACCEPT",
        0x1 => "DEACT-PDP-ACC",
        0x2 => "DEACT-PDP-DEMAND",
        0x3 => "ACT-PDP-REJECT",
        0x4 => "UNITDATA",
        0x5 => "DATA",
        0x6 => "DATA-TX-REQ",
        0x7 => "DATA-TX-RESP",
        0x8 => "END-OF-DATA",
        0x9 => "RECONNECT",
        0xa => "PAGE-REQUEST",
        0xb => "NOT-SUPPORTED",
        0xc => "DATA-PRIORITY",
        0xd => "MODIFY",
        _ => return None,
    })
}

fn mle_pdu_name(pdisc: u32, pdut: u32) -> Option<&'static str> {
    match pdisc {
        1 => mm_pdu_name(pdut),
        2 => cmce_pdu_name(pdut),
        4 => sndcp_pdu_name(pdut),
        5 => Some(match pdut {
            0 => "D-NEW CELL",
            1 => "D-PREPARE FAIL",
            2 => "D-NWRK BROADCAST",
            3 => "D-NWRK BROADCAST EXT",
            4 => "D-RESTORE ACK",
            5 => "D-RESTORE FAIL",
            6 => "D-CHANNEL RESPONSE",
            _ => return None,
        }),
        _ => None,
    }
}

fn mle_disc_name(pdisc: u32) -> &'static str {
    match pdisc {
        1 => "MM",
        2 => "CMCE",
        4 => "SNDCP",
        5 => "MLE",
        6 => "MGMT",
        7 => "TEST",
        _ => "UNKNOWN",
    }
}

fn decode_party_address(bits: &[u8], pos: &mut usize) -> Option<TetraPartyAddress> {
    let kind = read_bits(bits, pos, 2)? as u8;
    let mut party = TetraPartyAddress {
        kind,
        kind_name: "none".to_owned(),
        sna: None,
        ssi: None,
        extension: None,
    };
    match kind {
        0 | 3 => {
            party.kind_name = "reserved".to_owned();
        }
        1 => {
            party.kind_name = "SSI".to_owned();
            party.ssi = Some(read_bits(bits, pos, 24)?);
        }
        2 => {
            party.kind_name = "SSI+ext".to_owned();
            party.ssi = Some(read_bits(bits, pos, 24)?);
            party.extension = Some(read_bits(bits, pos, 24)?);
        }
        _ => {}
    }
    Some(party)
}

fn decode_sds_text(payload: &[u8]) -> Option<String> {
    if payload.len() < 7 {
        return None;
    }
    // Preferred: 7-bit characters packed MSB-first.
    let mut seven = String::new();
    for chunk in payload.chunks(7) {
        if chunk.len() < 7 {
            break;
        }
        let mut v = 0u8;
        for &b in chunk {
            v = (v << 1) | (b & 1);
        }
        let c = v & 0x7f;
        seven.push(if (0x20..=0x7e).contains(&c) {
            c as char
        } else {
            '?'
        });
    }
    let seven_score = seven.chars().filter(|c| *c != '?').count();
    if !seven.is_empty() && seven_score * 5 >= seven.chars().count() * 4 {
        return Some(seven.trim_end().to_owned());
    }
    // Fallback: 8-bit characters.
    let mut eight = String::new();
    for chunk in payload.chunks(8) {
        if chunk.len() < 8 {
            break;
        }
        let mut v = 0u8;
        for &b in chunk {
            v = (v << 1) | (b & 1);
        }
        eight.push(if (0x20..=0x7e).contains(&v) {
            v as char
        } else {
            '?'
        });
    }
    let eight_score = eight.chars().filter(|c| *c != '?').count();
    if !eight.is_empty() && eight_score * 5 >= eight.chars().count() * 4 {
        Some(eight.trim_end().to_owned())
    } else {
        None
    }
}

fn decode_sds(bits: &[u8], pos: &mut usize, sdu_end: usize) -> Option<TetraSds> {
    let sds_type = read_bits(bits, pos, 2)? as u8;
    let type_name = match sds_type {
        0 => "data-1",
        1 => "data-2",
        2 => "data-3",
        _ => "length-indicator-data-4",
    }
    .to_owned();
    let mut sds = TetraSds {
        sds_type,
        type_name,
        data1: None,
        data2: Vec::new(),
        data3: Vec::new(),
        length_indicator: None,
        payload_bits: Vec::new(),
        text: None,
        summary: String::new(),
    };
    match sds_type {
        0 => {
            sds.data1 = Some(read_bits(bits, pos, 16)? as u16);
        }
        1 => {
            for _ in 0..4 {
                let byte = read_bits(bits, pos, 8)? as u8;
                sds.data2.push(byte);
            }
        }
        2 => {
            for _ in 0..8 {
                let byte = read_bits(bits, pos, 8)? as u8;
                sds.data3.push(byte);
            }
        }
        _ => {
            // EN 300 392-2 clause 14.8.24: the length indicator is 11 bits
            // (0-2047 bits of user defined data-4).
            let len = read_bits(bits, pos, 11)?;
            sds.length_indicator = Some(len);
            let end = sdu_end.min(bits.len());
            let available = end.saturating_sub(*pos);
            let take = (len as usize).min(available);
            sds.payload_bits = bits[*pos..*pos + take].to_vec();
            *pos += take;
            sds.text = decode_sds_text(&sds.payload_bits);
        }
    }
    sds.summary = match sds_type {
        0 => format!("SDS data-1=0x{:04X}", sds.data1.unwrap_or(0)),
        1 => format!("SDS data-2={}", hex_bytes(&sds.data2)),
        2 => format!("SDS data-3={}", hex_bytes(&sds.data3)),
        _ => {
            let mut text = format!("SDS data-4 len={} bits", sds.length_indicator.unwrap_or(0));
            if let Some(t) = &sds.text {
                text.push_str(&format!(" text=\"{t}\""));
            }
            text
        }
    };
    Some(sds)
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{b:02X}"));
    }
    out
}

fn decode_basic_service_bits(bits: &[u8], pos: &mut usize) -> Option<(u8, bool, u8, u8)> {
    let circuit_mode = read_bits(bits, pos, 3)? as u8;
    let encryption = read_bit(bits, pos)? != 0;
    let communication = read_bits(bits, pos, 2)? as u8;
    let slots_or_speech = read_bits(bits, pos, 2)? as u8;
    Some((circuit_mode, encryption, communication, slots_or_speech))
}

fn apply_basic_service(cmce: &mut TetraCmce, bs: (u8, bool, u8, u8)) {
    cmce.circuit_mode = Some(bs.0);
    cmce.encryption = Some(bs.1);
    cmce.communication = Some(bs.2);
    cmce.slots_or_speech = Some(bs.3);
}

fn read_basic_service_choice(bits: &[u8], pos: &mut usize) -> Option<Option<(u8, bool, u8, u8)>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(decode_basic_service_bits(bits, pos)?))
    } else {
        Some(None)
    }
}

fn read_notification_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u8>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 6)? as u8))
    } else {
        Some(None)
    }
}

fn read_temporary_address_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u32>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 24)?))
    } else {
        Some(None)
    }
}

fn read_cmce_type3_elements(
    bits: &[u8],
    pos: &mut usize,
    sdu_end: usize,
) -> Option<Vec<TetraType3Element>> {
    let end = sdu_end.min(bits.len());
    let mut out = Vec::new();
    while *pos < end {
        if read_bit(bits, pos)? == 0 {
            break;
        }
        let id = read_bits(bits, pos, 4)? as u8;
        let len = read_bits(bits, pos, 11)? as usize;
        let available = end.saturating_sub(*pos);
        let take = len.min(available);
        let payload_bits = bits[*pos..*pos + take].to_vec();
        *pos += take;
        out.push(TetraType3Element { id, payload_bits });
        if take < len {
            break;
        }
    }
    Some(out)
}

fn read_call_priority_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u8>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 4)? as u8))
    } else {
        Some(None)
    }
}

fn read_call_status_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u8>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 3)? as u8))
    } else {
        Some(None)
    }
}

fn read_new_call_id_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u16>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 14)? as u16))
    } else {
        Some(None)
    }
}

fn read_call_timeout_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u8>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 4)? as u8))
    } else {
        Some(None)
    }
}

fn read_setup_timeout_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u8>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 3)? as u8))
    } else {
        Some(None)
    }
}

fn read_call_ownership_choice(bits: &[u8], pos: &mut usize) -> Option<Option<bool>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bit(bits, pos)? != 0))
    } else {
        Some(None)
    }
}

fn read_modify_choice(bits: &[u8], pos: &mut usize) -> Option<Option<(bool, (u8, bool, u8, u8))>> {
    if read_bit(bits, pos)? != 0 {
        let duplex = read_bit(bits, pos)? != 0;
        let bs = decode_basic_service_bits(bits, pos)?;
        Some(Some((duplex, bs)))
    } else {
        Some(None)
    }
}

fn read_free6_choice(bits: &[u8], pos: &mut usize) -> Option<Option<u8>> {
    if read_bit(bits, pos)? != 0 {
        Some(Some(read_bits(bits, pos, 6)? as u8))
    } else {
        Some(None)
    }
}

fn decode_mle(pdut: u32, bits: &[u8], pos: &mut usize) -> Option<TetraMle> {
    let pdut = pdut as u8;
    let pdu_name = mle_pdu_name(5, pdut as u32).unwrap_or("?").to_owned();
    let mut mle = TetraMle {
        pdut,
        pdu_name,
        channel_command_valid: None,
        fail_cause: None,
        cell_reselect_parameters: None,
        cell_service_level: None,
        optional_present: None,
        summary: String::new(),
    };
    match pdut {
        0 => {
            // D-NEW CELL
            mle.channel_command_valid = Some(read_bits(bits, pos, 2)? as u8);
            mle.optional_present = Some(read_bit(bits, pos)? != 0);
        }
        1 => {
            // D-PREPARE-FAIL
            mle.fail_cause = Some(read_bits(bits, pos, 2)? as u8);
            mle.optional_present = Some(read_bit(bits, pos)? != 0);
        }
        4 => {
            // D-RESTORE-ACK carries an unbounded SDU; no fixed fields.
        }
        5 => {
            // D-RESTORE-FAIL
            mle.fail_cause = Some(read_bits(bits, pos, 2)? as u8);
        }
        2 => {
            // D-NWRK BROADCAST
            mle.cell_reselect_parameters = Some(read_bits(bits, pos, 16)? as u16);
            mle.cell_service_level = Some(read_bits(bits, pos, 2)? as u8);
            mle.optional_present = Some(read_bit(bits, pos)? != 0);
        }
        _ => {}
    }
    let mut parts = vec![mle.pdu_name.clone()];
    if let Some(valid) = mle.channel_command_valid {
        parts.push(format!("channel_command_valid={valid}"));
    }
    if let Some(cause) = mle.fail_cause {
        parts.push(format!("fail_cause={cause}"));
    }
    if let Some(params) = mle.cell_reselect_parameters {
        parts.push(format!("cell_reselect=0x{params:04X}"));
    }
    if let Some(level) = mle.cell_service_level {
        parts.push(format!("cell_service_level={level}"));
    }
    if let Some(optional) = mle.optional_present {
        parts.push(format!("optional={}", optional as u8));
    }
    mle.summary = format!("MLE {}", parts.join(" "));
    Some(mle)
}

fn decode_mm(pdut: u32, bits: &[u8], pos: &mut usize) -> Option<TetraMm> {
    let pdut = pdut as u8;
    let pdu_name = mm_pdu_name(pdut as u32).unwrap_or("?").to_owned();
    let mut mm = TetraMm {
        pdut,
        pdu_name,
        location_update_type: None,
        reject_cause: None,
        cipher_control: None,
        mm_status: None,
        group_identity_report: None,
        group_identity_ack_request: None,
        group_identity_attach_detach_mode: None,
        group_identity_attach_detach_accept: None,
        reserved: None,
        optional_present: None,
        new_ssi: None,
        address_extension: None,
        subscriber_class: None,
        energy_saving_info: None,
        scch_info: None,
        type3_identifier: None,
        new_ra: None,
        group_identity_location_accept: None,
        group_predefined_lifetime: None,
        group_identity_downlink: None,
        type3_proprietary: None,
        summary: String::new(),
    };
    match pdut {
        0x05 => {
            // D-LOC-UPD-ACCEPT
            mm.location_update_type = Some(read_bits(bits, pos, 3)? as u8);
            mm.optional_present = Some(read_bit(bits, pos)? != 0);
            if mm.optional_present == Some(true) {
                if read_bit(bits, pos)? != 0 {
                    mm.new_ssi = Some(read_bits(bits, pos, 24)?);
                }
                if read_bit(bits, pos)? != 0 {
                    mm.address_extension = Some(read_bits(bits, pos, 24)?);
                }
                if read_bit(bits, pos)? != 0 {
                    mm.subscriber_class = Some(read_bits(bits, pos, 16)? as u16);
                }
                if read_bit(bits, pos)? != 0 {
                    mm.energy_saving_info = Some(read_bits(bits, pos, 14)? as u16);
                }
                if read_bit(bits, pos)? != 0 {
                    mm.scch_info = Some(read_bits(bits, pos, 6)? as u16);
                }
                if read_bit(bits, pos)? != 0 {
                    let _type2_existance = read_bit(bits, pos)?;
                    mm.type3_identifier = Some(read_bits(bits, pos, 4)? as u8);
                    if read_bit(bits, pos)? != 0 {
                        mm.new_ra = Some(read_bits(bits, pos, 2)? as u8);
                    }
                    if read_bit(bits, pos)? != 0 {
                        mm.group_identity_location_accept = Some(read_bits(bits, pos, 2)? as u8);
                    }
                    if read_bit(bits, pos)? != 0 {
                        mm.group_predefined_lifetime = Some(read_bits(bits, pos, 2)? as u8);
                    }
                    if read_bit(bits, pos)? != 0 {
                        mm.group_identity_downlink = Some(read_bits(bits, pos, 4)? as u8);
                    }
                    if read_bit(bits, pos)? != 0 {
                        mm.type3_proprietary = Some(read_bits(bits, pos, 3)? as u8);
                    }
                }
            }
        }
        0x07 => {
            // D-LOC-UPD-REJECT
            mm.location_update_type = Some(read_bits(bits, pos, 3)? as u8);
            mm.reject_cause = Some(read_bits(bits, pos, 5)? as u8);
            mm.cipher_control = Some(read_bit(bits, pos)? != 0);
        }
        0x0a => {
            // D-ATTACH-DETACH-GROUP-IDENTITY
            mm.group_identity_report = Some(read_bit(bits, pos)? != 0);
            mm.group_identity_ack_request = Some(read_bit(bits, pos)? != 0);
            mm.group_identity_attach_detach_mode = Some(read_bit(bits, pos)? != 0);
            mm.optional_present = Some(read_bit(bits, pos)? != 0);
        }
        0x0b => {
            // D-ATTACH-DETACH-GROUP-IDENTITY-ACK
            mm.group_identity_attach_detach_accept = Some(read_bit(bits, pos)? != 0);
            mm.reserved = Some(read_bit(bits, pos)? != 0);
            mm.optional_present = Some(read_bit(bits, pos)? != 0);
        }
        0x0c => {
            // D-MM-STATUS
            mm.mm_status = Some(read_bits(bits, pos, 6)? as u8);
        }
        _ => {}
    }
    let mut parts = vec![mm.pdu_name.clone()];
    if let Some(kind) = mm.location_update_type {
        let name = mm.update_type_name().unwrap_or("?");
        parts.push(format!("update={kind}({name})"));
    }
    if let Some(cause) = mm.reject_cause {
        parts.push(format!("reject_cause={cause}"));
    }
    if let Some(cipher) = mm.cipher_control {
        parts.push(format!("cipher_control={}", cipher as u8));
    }
    if let Some(status) = mm.mm_status {
        parts.push(format!("status={status}"));
    }
    if let Some(report) = mm.group_identity_report {
        parts.push(format!("group_report={}", report as u8));
    }
    if let Some(ack) = mm.group_identity_ack_request {
        parts.push(format!("group_ack_req={}", ack as u8));
    }
    if let Some(mode) = mm.group_identity_attach_detach_mode {
        parts.push(format!("group_mode={}", mode as u8));
    }
    if let Some(accept) = mm.group_identity_attach_detach_accept {
        parts.push(format!("group_accept={}", accept as u8));
    }
    if let Some(reserved) = mm.reserved {
        parts.push(format!("reserved={}", reserved as u8));
    }
    if let Some(ssi) = mm.new_ssi {
        parts.push(format!("new_ssi={ssi}"));
    }
    if let Some(ext) = mm.address_extension {
        parts.push(format!("addr_ext=0x{ext:06X}"));
    }
    if let Some(class) = mm.subscriber_class {
        parts.push(format!("subscriber_class=0x{class:04X}"));
    }
    if let Some(info) = mm.energy_saving_info {
        parts.push(format!("energy_saving={info}"));
    }
    if let Some(scch) = mm.scch_info {
        parts.push(format!("scch={scch}"));
    }
    if let Some(ident) = mm.type3_identifier {
        parts.push(format!("type3_id={ident}"));
    }
    if let Some(ra) = mm.new_ra {
        parts.push(format!("new_ra={ra}"));
    }
    if let Some(accept) = mm.group_identity_location_accept {
        parts.push(format!("group_loc_accept={accept}"));
    }
    if let Some(lifetime) = mm.group_predefined_lifetime {
        parts.push(format!("group_lifetime={lifetime}"));
    }
    if let Some(downlink) = mm.group_identity_downlink {
        parts.push(format!("group_downlink={downlink}"));
    }
    if let Some(owner) = mm.type3_proprietary {
        parts.push(format!("type3_prop={owner}"));
    }
    mm.summary = format!("MM {}", parts.join(" "));
    Some(mm)
}

fn decode_cmce(pdut: u32, bits: &[u8], pos: &mut usize, sdu_end: usize) -> Option<TetraCmce> {
    let pdut = pdut as u8;
    let pdu_name = cmce_pdu_name(pdut as u32).unwrap_or("?").to_owned();
    let mut cmce = TetraCmce {
        pdut,
        pdu_name,
        call_id: None,
        call_timeout: None,
        setup_timeout: None,
        hook_method: None,
        duplex: None,
        circuit_mode: None,
        encryption: None,
        communication: None,
        slots_or_speech: None,
        transmission_grant: None,
        tx_request_permission: None,
        call_priority: None,
        new_call_id: None,
        call_queued: None,
        call_ownership: None,
        call_status: None,
        poll_response_percentage: None,
        poll_response_number: None,
        notification_indicator: None,
        temporary_address: None,
        external_subscriber_number: None,
        proprietary_owner: None,
        type3_elements: Vec::new(),
        disconnect_cause: None,
        reset_call_timeout: None,
        poll_request: None,
        encryption_control: None,
        calling_party: None,
        pre_coded_status: None,
        sds: None,
        summary: String::new(),
    };
    match pdut {
        0x00 => {
            // D-ALERT
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.setup_timeout = Some(read_bits(bits, pos, 3)? as u8);
            let _reserved = read_bit(bits, pos)?;
            cmce.duplex = Some(read_bit(bits, pos)? != 0);
            cmce.call_queued = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                // D-ALERT optional type2 parameters: basic service
                // information, notification indicator, proprietary element.
                if let Some(bs) = read_basic_service_choice(bits, pos)? {
                    apply_basic_service(&mut cmce, bs);
                }
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x01 => {
            // D-CALL-PROCEEDING
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.setup_timeout = Some(read_bits(bits, pos, 3)? as u8);
            cmce.hook_method = Some(read_bit(bits, pos)? != 0);
            cmce.duplex = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                // D-CALL-PROCEEDING optional type2 parameters.
                if let Some(bs) = read_basic_service_choice(bits, pos)? {
                    apply_basic_service(&mut cmce, bs);
                }
                cmce.call_status = read_call_status_choice(bits, pos)?;
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x02 => {
            // D-CONNECT
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.call_timeout = Some(read_bits(bits, pos, 4)? as u8);
            cmce.hook_method = Some(read_bit(bits, pos)? != 0);
            cmce.duplex = Some(read_bit(bits, pos)? != 0);
            cmce.transmission_grant = Some(read_bits(bits, pos, 2)? as u8);
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            cmce.call_ownership = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                // D-CONNECT optional type2 parameters: call priority,
                // basic service information, temporary address,
                // notification indicator, proprietary element.
                cmce.call_priority = read_call_priority_choice(bits, pos)?;
                if let Some(bs) = read_basic_service_choice(bits, pos)? {
                    apply_basic_service(&mut cmce, bs);
                }
                cmce.temporary_address = read_temporary_address_choice(bits, pos)?;
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x04 => {
            // D-DISCONNECT
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.disconnect_cause = Some(read_bits(bits, pos, 5)? as u8);
            if read_bit(bits, pos)? != 0 {
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
            }
        }
        0x06 => {
            // D-RELEASE
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.disconnect_cause = Some(read_bits(bits, pos, 5)? as u8);
            if read_bit(bits, pos)? != 0 {
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x05 => {
            // D-INFO
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.reset_call_timeout = Some(read_bit(bits, pos)? != 0);
            cmce.poll_request = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                // D-INFO optional type2 element 01.
                cmce.new_call_id = read_new_call_id_choice(bits, pos)?;
                if let Some(timeout) = read_call_timeout_choice(bits, pos)? {
                    cmce.call_timeout = Some(timeout);
                }
                if let Some(timeout) = read_setup_timeout_choice(bits, pos)? {
                    cmce.setup_timeout = Some(timeout);
                }
                if let Some(owned) = read_call_ownership_choice(bits, pos)? {
                    cmce.call_ownership = Some(owned);
                }
                if let Some((duplex, bs)) = read_modify_choice(bits, pos)? {
                    cmce.duplex = Some(duplex);
                    apply_basic_service(&mut cmce, bs);
                }
                cmce.call_status = read_call_status_choice(bits, pos)?;
                cmce.temporary_address = read_temporary_address_choice(bits, pos)?;
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.poll_response_percentage = read_free6_choice(bits, pos)?;
                cmce.poll_response_number = read_free6_choice(bits, pos)?;
            }
        }
        0x07 => {
            // D-SETUP
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.call_timeout = Some(read_bits(bits, pos, 4)? as u8);
            cmce.hook_method = Some(read_bit(bits, pos)? != 0);
            cmce.duplex = Some(read_bit(bits, pos)? != 0);
            cmce.circuit_mode = Some(read_bits(bits, pos, 3)? as u8);
            cmce.encryption = Some(read_bit(bits, pos)? != 0);
            cmce.communication = Some(read_bits(bits, pos, 2)? as u8);
            cmce.slots_or_speech = Some(read_bits(bits, pos, 2)? as u8);
            cmce.transmission_grant = Some(read_bits(bits, pos, 2)? as u8);
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            cmce.call_priority = Some(read_bits(bits, pos, 4)? as u8);
            if read_bit(bits, pos)? != 0 {
                // D-SETUP optional type2 elements: notification indicator,
                // temporary address, calling party address, then type3
                // elements.
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.temporary_address = read_temporary_address_choice(bits, pos)?;
                if read_bit(bits, pos)? != 0 {
                    cmce.calling_party = Some(decode_party_address(bits, pos)?);
                }
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x08 => {
            // D-STATUS
            cmce.calling_party = Some(decode_party_address(bits, pos)?);
            cmce.pre_coded_status = Some(read_bits(bits, pos, 16)? as u16);
        }
        0x09 => {
            // D-TX-CEASED
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x0a => {
            // D-TX-CONTINUE
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            let _continue_field = read_bit(bits, pos)?;
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x0b | 0x0d => {
            // D-TX-GRANTED / D-TX-INTERRUPT
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.transmission_grant = Some(read_bits(bits, pos, 2)? as u8);
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            cmce.encryption_control = Some(read_bit(bits, pos)? != 0);
            let _reserved = read_bit(bits, pos)?;
            let _optional = read_bit(bits, pos)?;
        }
        0x0c => {
            // D-TX-WAIT
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
            }
        }
        0x0e => {
            // D-CALL-RESTORE
            cmce.call_id = Some(read_bits(bits, pos, 14)? as u16);
            cmce.transmission_grant = Some(read_bits(bits, pos, 2)? as u8);
            cmce.tx_request_permission = Some(read_bit(bits, pos)? != 0);
            cmce.reset_call_timeout = Some(read_bit(bits, pos)? != 0);
            if read_bit(bits, pos)? != 0 {
                // D-CALL-RESTORE optional type2 parameters.
                cmce.new_call_id = read_new_call_id_choice(bits, pos)?;
                if let Some(timeout) = read_call_timeout_choice(bits, pos)? {
                    cmce.call_timeout = Some(timeout);
                }
                cmce.call_status = read_call_status_choice(bits, pos)?;
                if let Some((duplex, bs)) = read_modify_choice(bits, pos)? {
                    cmce.duplex = Some(duplex);
                    apply_basic_service(&mut cmce, bs);
                }
                cmce.notification_indicator = read_notification_choice(bits, pos)?;
                cmce.type3_elements
                    .extend(read_cmce_type3_elements(bits, pos, sdu_end)?);
            }
        }
        0x0f => {
            // D-SDS-DATA
            cmce.calling_party = Some(decode_party_address(bits, pos)?);
            cmce.sds = decode_sds(bits, pos, sdu_end);
        }
        _ => {
            // D-FACILITY or unknown: no further fields parsed.
        }
    }

    let mut parts = vec![cmce.pdu_name.clone()];
    if let Some(id) = cmce.call_id {
        parts.push(format!("call={id}"));
    }
    if let Some(timeout) = cmce.call_timeout {
        parts.push(format!("timeout={timeout}"));
    }
    if let Some(timeout) = cmce.setup_timeout {
        parts.push(format!("setup_timeout={timeout}"));
    }
    if let Some(duplex) = cmce.duplex {
        parts.push(if duplex { "duplex" } else { "simplex" }.to_owned());
    }
    if let Some(priority) = cmce.call_priority {
        parts.push(format!("priority={priority}"));
    }
    if let Some(cause) = cmce.disconnect_cause {
        parts.push(format!("cause={cause}"));
    }
    if let Some(status) = cmce.call_status {
        parts.push(format!("call_status={status}"));
    }
    if let Some(id) = cmce.new_call_id {
        parts.push(format!("new_call={id}"));
    }
    if let Some(percent) = cmce.poll_response_percentage {
        parts.push(format!("poll_pct={percent}"));
    }
    if let Some(number) = cmce.poll_response_number {
        parts.push(format!("poll_num={number}"));
    }
    if let Some(party) = &cmce.calling_party {
        parts.push(format!("party={}", party.summary()));
    }
    if let Some(status) = cmce.pre_coded_status {
        parts.push(format!("status=0x{status:04X}"));
    }
    if let Some(sds) = &cmce.sds {
        parts.push(sds.summary.clone());
    }
    if let Some(grant) = cmce.transmission_grant {
        parts.push(format!("grant={grant}"));
    }
    if let Some(queued) = cmce.call_queued {
        parts.push(format!("queued={}", queued as u8));
    }
    if let Some(notification) = cmce.notification_indicator {
        parts.push(format!("notify={notification}"));
    }
    if let Some(address) = cmce.temporary_address {
        parts.push(format!("temp_addr={address}"));
    }
    if let Some(number) = cmce.external_subscriber_number {
        parts.push(format!("ext_sub={number}"));
    }
    if let Some(owner) = cmce.proprietary_owner {
        parts.push(format!("prop_owner={owner}"));
    }
    for elem in &cmce.type3_elements {
        parts.push(format!("type3={}:{}bits", elem.id, elem.payload_bits.len()));
    }
    cmce.summary = format!("CMCE {}", parts.join(" "));
    Some(cmce)
}

fn decode_llc_mle(
    bits: &[u8],
    tmpdu_offset: usize,
    l2_bits: usize,
    info: &mut TetraMacInfo,
) -> Option<()> {
    if l2_bits < 4 {
        return Some(());
    }
    let mut p = tmpdu_offset;
    let llc_type = read_bits(bits, &mut p, 4)? as u8;
    info.llc_pdu_type = Some(llc_type);
    info.llc_name = llc_name(llc_type).to_owned();
    let mut sdu_start = p;
    let mut sdu_bits;
    let have_fcs = matches!(llc_type, 4..=7);
    match llc_type {
        0 | 4 => {
            read_bit(bits, &mut p)?; // N(R)
            read_bit(bits, &mut p)?; // N(S)
            sdu_start = p;
            sdu_bits = l2_bits.saturating_sub(6);
        }
        1 | 5 => {
            read_bit(bits, &mut p)?; // N(S)
            sdu_start = p;
            sdu_bits = l2_bits.saturating_sub(5);
        }
        2 | 6 => {
            sdu_start = p;
            sdu_bits = l2_bits.saturating_sub(4);
        }
        3 | 7 => {
            read_bit(bits, &mut p)?; // N(R)
            sdu_start = p;
            sdu_bits = l2_bits.saturating_sub(5);
        }
        9 => {
            // AL-DATA / AL-FINAL: F bit, AR/reserved bit, N(S) 3, S(S) 8.
            read_bit(bits, &mut p)?;
            read_bit(bits, &mut p)?;
            read_bits(bits, &mut p, 3)?;
            read_bits(bits, &mut p, 8)?;
            sdu_start = p;
            sdu_bits = l2_bits.saturating_sub(17);
        }
        10 => {
            // AL-UDATA / AL-UFINAL: UF bit, N(S) 8, S(S) 8.
            read_bit(bits, &mut p)?;
            read_bits(bits, &mut p, 8)?;
            read_bits(bits, &mut p, 8)?;
            sdu_start = p;
            sdu_bits = l2_bits.saturating_sub(21);
        }
        _ => {
            sdu_bits = 0;
        }
    }
    if have_fcs && sdu_bits >= 32 {
        sdu_bits -= 32;
        if sdu_start + sdu_bits + 32 <= bits.len() {
            let fcs = bits_to_uint(bits, sdu_start + sdu_bits, 32);
            info.llc_fcs_ok = Some(llc_fcs_bits(&bits[sdu_start..sdu_start + sdu_bits]) == fcs);
        }
    }
    if sdu_bits >= 8 && sdu_start + sdu_bits <= bits.len() {
        let mut m = sdu_start;
        let pdisc = read_bits(bits, &mut m, 3)?;
        info.mle_discriminator = Some(pdisc as u8);
        info.mle_name = mle_disc_name(pdisc).to_owned();
        let pdut_bits = match pdisc {
            1 => 4,
            2 => 5,
            4 => 4,
            5 => 3,
            _ => 0,
        };
        let pdut_val = read_bits(bits, &mut m, pdut_bits.max(1))?;
        let pdut_val = if pdut_bits == 0 { 0 } else { pdut_val };
        info.pdu_name = mle_pdu_name(pdisc, pdut_val).map(str::to_owned);
        if pdisc == 1 {
            info.mm = decode_mm(pdut_val, bits, &mut m);
        }
        if pdisc == 5 {
            info.mle = decode_mle(pdut_val, bits, &mut m);
        }
        if pdisc == 2 {
            let sdu_end = (sdu_start + sdu_bits).min(bits.len());
            info.cmce = decode_cmce(pdut_val, bits, &mut m, sdu_end);
        }
        if pdisc == 4 {
            let nsapi = read_bits(bits, &mut m, 4)? as u8;
            let pcomp = read_bits(bits, &mut m, 4)? as u8;
            let dcomp = read_bits(bits, &mut m, 4)? as u8;
            let payload_end = (sdu_start + sdu_bits).min(bits.len());
            let payload_start = m.min(payload_end);
            let payload_bits = bits[payload_start..payload_end]
                .iter()
                .take(2048)
                .copied()
                .collect::<Vec<u8>>();
            let mut sndcp = TetraSndcp {
                pdu: pdut_val as u8,
                pdu_name: info.pdu_name.clone().unwrap_or_default(),
                nsapi,
                pcomp,
                dcomp,
                version: 0,
                ihl_bytes: 0,
                payload_bits,
                ip_version: None,
                ip_header_len: None,
                ip_total_len: None,
                ip_protocol: None,
                ip_src: None,
                ip_dst: None,
                ipv6_src: None,
                ipv6_dst: None,
                transport: None,
                transport_src_port: None,
                transport_dst_port: None,
                ip_ttl: None,
                ip_flags: None,
                ip_fragment_offset: None,
                ip_checksum: None,
                transport_header_len: None,
                transport_payload_len: None,
                transport_payload_preview: None,
                tcp_flags: None,
                icmp_type: None,
                icmp_code: None,
                summary: String::new(),
            };
            if pcomp == 0 && dcomp == 0 && sndcp.payload_bits.len() >= 8 {
                let version = bits_to_uint(&sndcp.payload_bits, 0, 4) as u8;
                sndcp.version = version;
                if version == 4 && sndcp.payload_bits.len() >= 160 {
                    let words = bits_to_uint(&sndcp.payload_bits, 4, 4) as u8;
                    let ihl = words.saturating_mul(4);
                    sndcp.ihl_bytes = ihl;
                    if words >= 5 {
                        sndcp.ip_version = Some(4);
                        sndcp.ip_header_len = Some(ihl);
                        sndcp.ip_total_len = Some(bits_to_uint(&sndcp.payload_bits, 16, 16) as u16);
                        sndcp.ip_flags =
                            Some((bits_to_uint(&sndcp.payload_bits, 48, 3) & 0x7) as u8);
                        sndcp.ip_fragment_offset =
                            Some((bits_to_uint(&sndcp.payload_bits, 51, 13) & 0x1fff) as u16);
                        sndcp.ip_ttl = Some(bits_to_uint(&sndcp.payload_bits, 64, 8) as u8);
                        sndcp.ip_protocol = Some(bits_to_uint(&sndcp.payload_bits, 72, 8) as u8);
                        sndcp.ip_checksum = Some(bits_to_uint(&sndcp.payload_bits, 80, 16) as u16);
                        sndcp.ip_src =
                            Some(bits_to_uint(&sndcp.payload_bits, 96, 32).to_be_bytes());
                        sndcp.ip_dst =
                            Some(bits_to_uint(&sndcp.payload_bits, 128, 32).to_be_bytes());
                    }
                } else if version == 6 && sndcp.payload_bits.len() >= 320 {
                    sndcp.ihl_bytes = 40;
                    let payload_len = bits_to_uint(&sndcp.payload_bits, 32, 16) as u16;
                    sndcp.ip_version = Some(6);
                    sndcp.ip_header_len = Some(40);
                    sndcp.ip_total_len = Some(payload_len.saturating_add(40));
                    sndcp.ip_protocol = Some(bits_to_uint(&sndcp.payload_bits, 48, 8) as u8);
                    let read_addr = |offset: usize| -> [u8; 16] {
                        let mut addr = [0u8; 16];
                        for (i, byte) in addr.iter_mut().enumerate() {
                            *byte = bits_to_uint(&sndcp.payload_bits, offset + i * 8, 8) as u8;
                        }
                        addr
                    };
                    let src = read_addr(64);
                    let dst = read_addr(192);
                    sndcp.ipv6_src = Some(src);
                    sndcp.ipv6_dst = Some(dst);
                }
            }
            if pcomp == 0 && dcomp == 0 {
                if let (Some(proto), Some(header_bytes)) = (sndcp.ip_protocol, sndcp.ip_header_len)
                {
                    let avail = sndcp.payload_bits.len();
                    let ip_end = sndcp
                        .ip_total_len
                        .map(|n| (n as usize).saturating_mul(8))
                        .unwrap_or(avail)
                        .max(header_bytes as usize * 8)
                        .min(avail);
                    let base = header_bytes as usize * 8;
                    if matches!(proto, 6 | 17) && ip_end >= base + 32 {
                        sndcp.transport = Some(if proto == 6 { "TCP" } else { "UDP" }.to_owned());
                        sndcp.transport_src_port =
                            Some(bits_to_uint(&sndcp.payload_bits, base, 16) as u16);
                        sndcp.transport_dst_port =
                            Some(bits_to_uint(&sndcp.payload_bits, base + 16, 16) as u16);
                        if proto == 6 && ip_end >= base + 160 {
                            let data_off = bits_to_uint(&sndcp.payload_bits, base + 96, 4) as usize;
                            let hlen = data_off * 4;
                            sndcp.tcp_flags =
                                Some(bits_to_uint(&sndcp.payload_bits, base + 104, 8) as u8);
                            if hlen >= 20 {
                                sndcp.transport_header_len = Some(hlen as u8);
                                if ip_end >= base + hlen * 8 {
                                    let pstart = base + hlen * 8;
                                    let plen = (ip_end - pstart) / 8;
                                    sndcp.transport_payload_len =
                                        Some(plen.min(u16::MAX as usize) as u16);
                                    sndcp.transport_payload_preview =
                                        payload_preview(&sndcp.payload_bits, pstart, plen);
                                }
                            }
                        } else if proto == 17 && ip_end >= base + 64 {
                            let udp_len = bits_to_uint(&sndcp.payload_bits, base + 32, 16) as usize;
                            sndcp.transport_header_len = Some(8);
                            let pstart = base + 64;
                            let avail_payload = (ip_end.saturating_sub(pstart)) / 8;
                            let plen = udp_len.saturating_sub(8).min(avail_payload);
                            sndcp.transport_payload_len = Some(plen.min(u16::MAX as usize) as u16);
                            sndcp.transport_payload_preview =
                                payload_preview(&sndcp.payload_bits, pstart, plen);
                        }
                    } else if matches!(proto, 1 | 58) && ip_end >= base + 16 {
                        sndcp.transport =
                            Some(if proto == 1 { "ICMP" } else { "ICMPv6" }.to_owned());
                        sndcp.icmp_type = Some(bits_to_uint(&sndcp.payload_bits, base, 8) as u8);
                        sndcp.icmp_code =
                            Some(bits_to_uint(&sndcp.payload_bits, base + 8, 8) as u8);
                        sndcp.transport_header_len = Some(8);
                        if ip_end >= base + 64 {
                            let pstart = base + 64;
                            let plen = (ip_end - pstart) / 8;
                            sndcp.transport_payload_len = Some(plen.min(u16::MAX as usize) as u16);
                            sndcp.transport_payload_preview =
                                payload_preview(&sndcp.payload_bits, pstart, plen);
                        } else if ip_end >= base + 32 {
                            let pstart = base + 32;
                            let plen = (ip_end - pstart) / 8;
                            sndcp.transport_payload_len = Some(plen.min(u16::MAX as usize) as u16);
                            sndcp.transport_payload_preview =
                                payload_preview(&sndcp.payload_bits, pstart, plen);
                        }
                    }
                }
            }
            let mut parts = vec![format!(
                "SNDCP NSAPI={nsapi} PCOMP={pcomp} DCOMP={dcomp} V{} IHL={}",
                sndcp.version, sndcp.ihl_bytes
            )];
            if let (Some(src), Some(dst), Some(proto)) =
                (sndcp.ip_src, sndcp.ip_dst, sndcp.ip_protocol)
            {
                let mut text = format!(
                    "IPv4 proto={proto} {}.{}.{}.{} -> {}.{}.{}.{} len={}",
                    src[0],
                    src[1],
                    src[2],
                    src[3],
                    dst[0],
                    dst[1],
                    dst[2],
                    dst[3],
                    sndcp.ip_total_len.unwrap_or(0)
                );
                if let (Some(proto_name), Some(sp), Some(dp)) = (
                    &sndcp.transport,
                    sndcp.transport_src_port,
                    sndcp.transport_dst_port,
                ) {
                    text.push_str(&format!(" {proto_name} {sp}->{dp}"));
                }
                if let Some(flags) = sndcp.tcp_flags {
                    text.push_str(&format!(" tcp_flags={}", tcp_flags_str(flags)));
                }
                if let Some(itype) = sndcp.icmp_type {
                    text.push_str(&format!(
                        " icmp_type={itype} code={}",
                        sndcp.icmp_code.unwrap_or(0)
                    ));
                }
                if let Some(flags) = sndcp.ip_flags {
                    if flags != 0 || sndcp.ip_fragment_offset.unwrap_or(0) != 0 {
                        text.push_str(&format!(
                            " ip_flags=0x{flags:X} frag_off={}",
                            sndcp.ip_fragment_offset.unwrap_or(0)
                        ));
                    }
                }
                if let Some(ttl) = sndcp.ip_ttl {
                    text.push_str(&format!(" ttl={ttl}"));
                }
                if let Some(plen) = sndcp.transport_payload_len {
                    text.push_str(&format!(" upayload={plen}B"));
                }
                if let Some(preview) = &sndcp.transport_payload_preview {
                    text.push_str(&format!(" data={preview}"));
                }
                parts.push(text);
            } else if let (Some(src), Some(dst), Some(proto)) =
                (sndcp.ipv6_src, sndcp.ipv6_dst, sndcp.ip_protocol)
            {
                let mut text = format!(
                    "IPv6 next={proto} {} -> {} len={}",
                    std::net::Ipv6Addr::from(src),
                    std::net::Ipv6Addr::from(dst),
                    sndcp.ip_total_len.unwrap_or(0)
                );
                if let (Some(proto_name), Some(sp), Some(dp)) = (
                    &sndcp.transport,
                    sndcp.transport_src_port,
                    sndcp.transport_dst_port,
                ) {
                    text.push_str(&format!(" {proto_name} {sp}->{dp}"));
                }
                if let Some(flags) = sndcp.tcp_flags {
                    text.push_str(&format!(" tcp_flags={}", tcp_flags_str(flags)));
                }
                if let Some(itype) = sndcp.icmp_type {
                    text.push_str(&format!(
                        " icmp_type={itype} code={}",
                        sndcp.icmp_code.unwrap_or(0)
                    ));
                }
                if let Some(plen) = sndcp.transport_payload_len {
                    text.push_str(&format!(" upayload={plen}B"));
                }
                if let Some(preview) = &sndcp.transport_payload_preview {
                    text.push_str(&format!(" data={preview}"));
                }
                parts.push(text);
            } else {
                parts.push(format!("payload={} bits", sndcp.payload_bits.len()));
            }
            sndcp.summary = parts.join(" ");
            info.sndcp = Some(sndcp);
        }
    }
    Some(())
}

fn tcp_flags_str(flags: u8) -> String {
    const NAMES: [(u8, &str); 8] = [
        (0x01, "FIN"),
        (0x02, "SYN"),
        (0x04, "RST"),
        (0x08, "PSH"),
        (0x10, "ACK"),
        (0x20, "URG"),
        (0x40, "ECE"),
        (0x80, "CWR"),
    ];
    let mut out = Vec::new();
    for (mask, name) in NAMES {
        if flags & mask != 0 {
            out.push(name);
        }
    }
    if out.is_empty() {
        "-".to_owned()
    } else {
        out.join(",")
    }
}

fn payload_preview(bits: &[u8], start_bit: usize, max_bytes: usize) -> Option<String> {
    if start_bit >= bits.len() || max_bytes == 0 {
        return None;
    }
    let avail_bytes = (bits.len() - start_bit) / 8;
    if avail_bytes == 0 {
        return None;
    }
    let take = max_bytes.min(avail_bytes).min(32);
    let mut bytes = Vec::with_capacity(take);
    for i in 0..take {
        bytes.push(bits_to_uint(bits, start_bit + i * 8, 8) as u8);
    }
    let printable = bytes
        .iter()
        .filter(|&&b| (0x20..=0x7e).contains(&b))
        .count();
    let truncated = max_bytes > take || avail_bytes > take;
    if printable * 10 >= bytes.len() * 7 {
        let mut s = String::from("\"");
        for &b in &bytes {
            if (0x20..=0x7e).contains(&b) {
                s.push(b as char);
            } else {
                s.push_str(&format!("\\x{b:02x}"));
            }
        }
        if truncated {
            s.push_str("...");
        }
        s.push('"');
        Some(s)
    } else {
        let mut s = String::from("hex:");
        for &b in &bytes {
            s.push_str(&format!("{b:02x}"));
        }
        if truncated {
            s.push_str("...");
        }
        Some(s)
    }
}

/// Parse the MAC-RESOURCE / LLC / MLE layers at the start of a burst block.
fn decode_mac_info(bits: &[u8]) -> Option<TetraMacInfo> {
    let mut pos = 0usize;
    let pdu_type = read_bits(bits, &mut pos, 2)? as u8;
    let mut info = TetraMacInfo {
        pdu_type,
        fill_bits: false,
        grant_position: false,
        random_access: false,
        power_control: false,
        slot_grant: None,
        chan_alloc: None,
        mac_frag: None,
        access_define: None,
        encryption_mode: 0,
        addr_type: 0,
        ssi: None,
        event_label: None,
        usage_marker: None,
        mac_length_bits: None,
        llc_pdu_type: None,
        llc_name: String::new(),
        llc_fcs_ok: None,
        mle_discriminator: None,
        mle_name: String::new(),
        pdu_name: None,
        cmce: None,
        mm: None,
        mle: None,
        sndcp: None,
        summary: String::new(),
    };
    if pdu_type == 1 {
        // MAC-FRAG / MAC-END: subtype bit (0 = FRAG, 1 = END downlink).
        let is_end = read_bit(bits, &mut pos)? != 0;
        let fill_bits = read_bit(bits, &mut pos)? != 0;
        info.fill_bits = fill_bits;
        let mut frag = TetraMacFrag {
            is_end,
            fill_bits,
            position_of_grant: None,
            length_indication: None,
            length_bits: None,
            slot_grant: None,
            chan_alloc: None,
            payload_bits: Vec::new(),
            summary: String::new(),
        };
        if is_end {
            frag.position_of_grant = Some(read_bit(bits, &mut pos)? != 0);
            let len_ind = read_bits(bits, &mut pos, 6)?;
            frag.length_indication = Some(len_ind as u8);
            frag.length_bits = decode_mac_length(len_ind);
            if read_bit(bits, &mut pos)? != 0 {
                let capacity = read_bits(bits, &mut pos, 4)? as u8;
                let delay = read_bits(bits, &mut pos, 4)? as u8;
                frag.slot_grant = Some((capacity, delay));
                info.slot_grant = Some((capacity, delay));
            }
            if read_bit(bits, &mut pos)? != 0 {
                let alloc = decode_chan_alloc(bits, &mut pos);
                frag.chan_alloc = alloc.clone();
                info.chan_alloc = alloc;
            }
            let mut take = 255usize.min(bits.len().saturating_sub(pos));
            if let Some(length) = frag.length_bits {
                take = take.min(length.saturating_sub(pos));
            }
            let mut payload = bits[pos..pos + take].to_vec();
            if fill_bits {
                strip_fill_bits(&mut payload);
            }
            frag.payload_bits = payload;
            let mut parts = vec![format!(
                "MAC-END {}",
                if fill_bits { "fill" } else { "no-fill" }
            )];
            if let Some(pos_grant) = frag.position_of_grant {
                parts.push(format!("grant_pos={}", pos_grant as u8));
            }
            if let Some(len) = frag.length_indication {
                parts.push(format!("len={len}"));
            }
            if let Some((capacity, delay)) = frag.slot_grant {
                parts.push(format!("SlotGrant={capacity}/{delay}"));
            }
            if let Some(ca) = &frag.chan_alloc {
                parts.push(ca.summary.clone());
            }
            parts.push(format!("sdu={} bits", frag.payload_bits.len()));
            frag.summary = parts.join(" ");
        } else {
            let take = 264usize.min(bits.len().saturating_sub(pos));
            let mut payload = bits[pos..pos + take].to_vec();
            if fill_bits {
                strip_fill_bits(&mut payload);
            }
            frag.payload_bits = payload;
            frag.summary = format!(
                "MAC-FRAG {} sdu={} bits",
                if fill_bits { "fill" } else { "no-fill" },
                frag.payload_bits.len()
            );
        }
        info.summary = frag.summary.clone();
        info.mac_frag = Some(frag);
        return Some(info);
    }
    if pdu_type == 2 {
        let broadcast_type = read_bits(bits, &mut pos, 2)? as u8;
        if broadcast_type == 1 {
            // MAC-BROADCAST / ACCESS-DEFINE
            let broadcast_channel = read_bit(bits, &mut pos)?;
            let access_code = read_bits(bits, &mut pos, 2)? as u8;
            let imm = read_bits(bits, &mut pos, 4)? as u8;
            let wt = read_bits(bits, &mut pos, 4)? as u8;
            let nu = read_bits(bits, &mut pos, 4)? as u8;
            let frame_len_factor = read_bit(bits, &mut pos)? != 0;
            let timeslot_pointer = read_bits(bits, &mut pos, 4)? as u8;
            let min_priority = read_bits(bits, &mut pos, 3)? as u8;
            let optional = read_bits(bits, &mut pos, 2)? as u8;
            let mut class_bitmap = None;
            let mut gssi = None;
            match optional {
                1 => class_bitmap = Some(read_bits(bits, &mut pos, 16)? as u16),
                2 => gssi = Some(read_bits(bits, &mut pos, 24)?),
                _ => {}
            }
            let filler_bits = read_bits(bits, &mut pos, 3)? as u8;
            let mut parts = vec![format!("ACCESS-DEFINE ch={broadcast_channel}")];
            parts.push(format!("access_code={access_code}"));
            parts.push(format!("imm={imm} wt={wt} nu={nu}"));
            parts.push(format!("flf={}", frame_len_factor as u8));
            parts.push(format!("ts_ptr={timeslot_pointer}"));
            parts.push(format!("min_prio={min_priority}"));
            if let Some(bitmap) = class_bitmap {
                parts.push(format!("class_bitmap=0x{bitmap:04X}"));
            }
            if let Some(gssi) = gssi {
                parts.push(format!("gssi={gssi}"));
            }
            parts.push(format!("filler={filler_bits}"));
            let ad = TetraAccessDefine {
                broadcast_channel,
                access_code,
                imm,
                wt,
                nu,
                frame_len_factor,
                timeslot_pointer,
                min_priority,
                class_bitmap,
                gssi,
                filler_bits,
                summary: format!("MAC-ACCESS-DEFINE {}", parts[1..].join(" ")),
            };
            info.summary = ad.summary.clone();
            info.access_define = Some(ad);
        } else {
            info.summary = format!("MAC-BROADCAST type={broadcast_type}");
        }
        return Some(info);
    }
    if pdu_type != 0 {
        // Only MAC-RESOURCE carries an LLC TM-SDU; report the PDU type.
        info.summary = match pdu_type {
            3 => "MAC-SUPPLEMENTARY".to_owned(),
            _ => format!("MAC pdu type {pdu_type}"),
        };
        return Some(info);
    }
    info.fill_bits = read_bit(bits, &mut pos)? != 0;
    info.grant_position = read_bit(bits, &mut pos)? != 0;
    let enc = read_bits(bits, &mut pos, 2)? as u8;
    info.encryption_mode = enc;
    info.random_access = read_bit(bits, &mut pos)? != 0;
    let len_ind = read_bits(bits, &mut pos, 6)?;
    info.mac_length_bits = decode_mac_length(len_ind);
    let addr_type = read_bits(bits, &mut pos, 3)? as u8;
    info.addr_type = addr_type;
    match addr_type {
        0 => {
            info.summary = "MAC-RESOURCE addr NULL".to_owned();
            return Some(info);
        }
        1 | 3 | 4 => {
            info.ssi = Some(read_bits(bits, &mut pos, 24)?);
        }
        2 => {
            info.event_label = Some(read_bits(bits, &mut pos, 10)? as u16);
        }
        5 | 7 => {
            info.ssi = Some(read_bits(bits, &mut pos, 24)?);
            info.event_label = Some(read_bits(bits, &mut pos, 10)? as u16);
        }
        6 => {
            info.ssi = Some(read_bits(bits, &mut pos, 24)?);
            info.usage_marker = Some(read_bits(bits, &mut pos, 6)? as u8);
        }
        _ => return Some(info),
    }
    info.power_control = read_bit(bits, &mut pos)? != 0;
    if info.power_control {
        read_bits(bits, &mut pos, 4)?;
    }
    let slot_grant = read_bit(bits, &mut pos)?;
    if slot_grant != 0 {
        let nr_slots = read_bits(bits, &mut pos, 4)? as u8;
        let delay = read_bits(bits, &mut pos, 4)? as u8;
        info.slot_grant = Some((nr_slots, delay));
    }
    let chan_alloc = read_bit(bits, &mut pos)?;
    if chan_alloc != 0 {
        if enc != 0 {
            info.summary = format!(
                "MAC-RESOURCE enc={} SSI={:?} ChanAlloc=ENCRYPTED",
                enc, info.ssi
            );
            return Some(info);
        }
        info.chan_alloc = decode_chan_alloc(bits, &mut pos);
    }
    let tmpdu_offset = pos;
    let available = bits.len().saturating_sub(tmpdu_offset);
    let mut l2_bits = match info.mac_length_bits {
        Some(n) => n.saturating_sub(tmpdu_offset).min(available),
        None => available,
    };
    if info.fill_bits && l2_bits > 0 {
        let end = tmpdu_offset + l2_bits;
        if let Some(pos) = bits[tmpdu_offset..end].iter().rposition(|&b| b & 1 != 0) {
            l2_bits = pos;
        }
    }
    decode_llc_mle(bits, tmpdu_offset, l2_bits, &mut info)?;
    let mut parts = Vec::new();
    if enc != 0 {
        parts.push(format!("enc={enc}"));
    }
    if let Some(ssi) = info.ssi {
        parts.push(format!("SSI={ssi}"));
    }
    if let Some(el) = info.event_label {
        parts.push(format!("EL={el}"));
    }
    if let Some(um) = info.usage_marker {
        parts.push(format!("UM={um}"));
    }
    if !info.llc_name.is_empty() {
        parts.push(format!("LLC={}", info.llc_name));
    }
    if let Some(ok) = info.llc_fcs_ok {
        parts.push(format!("FCS={}", if ok { "OK" } else { "BAD" }));
    }
    if !info.mle_name.is_empty() {
        let mut mle = info.mle_name.clone();
        if let Some(pdu) = &info.pdu_name {
            mle.push(' ');
            mle.push_str(pdu);
        }
        parts.push(format!("MLE={mle}"));
    }
    if let Some((nr, delay)) = info.slot_grant {
        parts.push(format!("SlotGrant={nr}/{delay}"));
    }
    if let Some(ca) = &info.chan_alloc {
        parts.push(ca.summary.clone());
    }
    if let Some(cmce) = &info.cmce {
        parts.push(cmce.summary.clone());
    }
    if let Some(mm) = &info.mm {
        parts.push(mm.summary.clone());
    }
    if let Some(mle) = &info.mle {
        parts.push(mle.summary.clone());
    }
    if let Some(sndcp) = &info.sndcp {
        parts.push(sndcp.summary.clone());
    }
    info.summary = format!("MAC-RESOURCE {}", parts.join(" "));
    Some(info)
}

fn invert_symbol_pairs(bits: &mut [u8]) {
    for pair in bits.chunks_exact_mut(2) {
        pair[0] ^= 1;
    }
}

fn ul_access_length_bits(li: u32) -> Option<usize> {
    match li {
        0 => Some(0),
        1..=28 => Some(li as usize * 8),
        _ => None,
    }
}

fn ul_data_length_bits(li: u32) -> Option<usize> {
    match li {
        0 => Some(0),
        2..=56 => Some(li as usize * 8),
        _ => None,
    }
}

/// Parse an uplink MAC PDU (MAC-ACCESS in SCH/HU or MAC-DATA in SCH/F).
fn decode_uplink_mac(bits: &[u8], sch_hu: bool) -> Option<TetraMacInfo> {
    let mut pos = 0usize;
    let kind_name = if sch_hu {
        let b = read_bit(bits, &mut pos)?;
        if b != 0 {
            let info = TetraMacInfo {
                pdu_type: 1,
                fill_bits: false,
                grant_position: false,
                random_access: false,
                power_control: false,
                slot_grant: None,
                chan_alloc: None,
                mac_frag: None,
                access_define: None,
                encryption_mode: 0,
                addr_type: 0,
                ssi: None,
                event_label: None,
                usage_marker: None,
                mac_length_bits: None,
                llc_pdu_type: None,
                llc_name: String::new(),
                llc_fcs_ok: None,
                mle_discriminator: None,
                mle_name: String::new(),
                pdu_name: None,
                cmce: None,
                mm: None,
                mle: None,
                sndcp: None,
                summary: "MAC-END-HU".to_owned(),
            };
            return Some(info);
        }
        "MAC-ACCESS"
    } else {
        match read_bits(bits, &mut pos, 2)? as u8 {
            0 => "MAC-DATA",
            1 => "MAC-FRAG/MAC-END",
            3 => "MAC-U-BLCK",
            _ => "MAC pdu type 2",
        }
    };
    if kind_name != "MAC-DATA" && kind_name != "MAC-ACCESS" {
        let mut info = TetraMacInfo {
            pdu_type: if sch_hu { 1 } else { 2 },
            fill_bits: false,
            grant_position: false,
            random_access: false,
            power_control: false,
            slot_grant: None,
            chan_alloc: None,
            mac_frag: None,
            access_define: None,
            encryption_mode: 0,
            addr_type: 0,
            ssi: None,
            event_label: None,
            usage_marker: None,
            mac_length_bits: None,
            llc_pdu_type: None,
            llc_name: String::new(),
            llc_fcs_ok: None,
            mle_discriminator: None,
            mle_name: String::new(),
            pdu_name: None,
            cmce: None,
            mm: None,
            mle: None,
            sndcp: None,
            summary: kind_name.to_owned(),
        };
        info.summary = kind_name.to_owned();
        return Some(info);
    }
    let fill_bits = read_bit(bits, &mut pos)? != 0;
    let encrypted = read_bit(bits, &mut pos)? != 0;
    let addr_type = read_bits(bits, &mut pos, 2)? as u8;
    let addr_len = if addr_type == 1 { 10 } else { 24 };
    let addr = read_bits(bits, &mut pos, addr_len)?;
    let mut fragment = false;
    let mut capacity_request = false;
    let mut length_bits = None;
    let mut length_valid = true;
    if sch_hu {
        let opt = read_bit(bits, &mut pos)?;
        if opt != 0 {
            let ctrl = read_bit(bits, &mut pos)?;
            if ctrl == 0 {
                let li = read_bits(bits, &mut pos, 5)?;
                length_bits = ul_access_length_bits(li);
                if length_bits.is_none() {
                    length_valid = false;
                }
            } else {
                capacity_request = true;
                fragment = read_bit(bits, &mut pos)? != 0;
                let _reservation = read_bits(bits, &mut pos, 4)?;
            }
        }
    } else {
        let ctrl = read_bit(bits, &mut pos)?;
        if ctrl == 0 {
            let li = read_bits(bits, &mut pos, 6)?;
            length_bits = ul_data_length_bits(li);
            if length_bits.is_none() {
                length_valid = false;
            }
        } else {
            capacity_request = true;
            fragment = read_bit(bits, &mut pos)? != 0;
            let _reservation = read_bits(bits, &mut pos, 4)?;
            let _reserved = read_bit(bits, &mut pos)?;
        }
    }
    let header_bits = pos;
    let mut info = TetraMacInfo {
        pdu_type: 0,
        fill_bits,
        grant_position: false,
        random_access: false,
        power_control: false,
        slot_grant: None,
        chan_alloc: None,
        mac_frag: None,
        access_define: None,
        encryption_mode: encrypted as u8,
        addr_type,
        ssi: if addr_type == 1 { None } else { Some(addr) },
        event_label: if addr_type == 1 {
            Some(addr as u16)
        } else {
            None
        },
        usage_marker: None,
        mac_length_bits: length_bits,
        llc_pdu_type: None,
        llc_name: String::new(),
        llc_fcs_ok: None,
        mle_discriminator: None,
        mle_name: String::new(),
        pdu_name: None,
        cmce: None,
        mm: None,
        mle: None,
        sndcp: None,
        summary: String::new(),
    };
    let mut parts = vec![kind_name.to_owned()];
    if fill_bits {
        parts.push("fill".to_owned());
    }
    if encrypted {
        parts.push("enc".to_owned());
    }
    if addr_type == 1 {
        parts.push(format!("EL={addr}"));
    } else {
        parts.push(format!("SSI={addr}"));
    }
    if capacity_request {
        parts.push(format!("capacity_request fragment={}", fragment as u8));
    }
    if let Some(n) = length_bits {
        parts.push(format!("len={n} bits"));
    }
    if !length_valid {
        parts.push("invalid_length".to_owned());
        info.summary = parts.join(" ");
        return Some(info);
    }
    let pdu_end = match length_bits {
        Some(0) => header_bits,
        Some(n) => n.min(bits.len()),
        None => bits.len(),
    };
    if length_bits.is_some_and(|n| n > 0 && n < header_bits) {
        parts.push("invalid_length".to_owned());
        info.summary = parts.join(" ");
        return Some(info);
    }
    let mut end = pdu_end;
    if fill_bits && length_bits != Some(0) && end > header_bits {
        match bits[header_bits..end].iter().rposition(|&b| b & 1 != 0) {
            Some(idx) => end = header_bits + idx,
            None => {
                parts.push("fill_error".to_owned());
                info.summary = parts.join(" ");
                return Some(info);
            }
        }
    }
    if end > header_bits && !encrypted && length_bits != Some(0) {
        let payload = &bits[header_bits..end];
        if !payload.is_empty() {
            let _ = decode_llc_mle(payload, 0, payload.len(), &mut info);
        }
    }
    if !info.llc_name.is_empty() {
        parts.push(format!("LLC={}", info.llc_name));
    }
    if let Some(ok) = info.llc_fcs_ok {
        parts.push(format!("FCS={}", if ok { "OK" } else { "BAD" }));
    }
    if !info.mle_name.is_empty() {
        let mut mle = info.mle_name.clone();
        if let Some(pdu) = &info.pdu_name {
            mle.push(' ');
            mle.push_str(pdu);
        }
        parts.push(format!("MLE={mle}"));
    }
    if let Some(cmce) = &info.cmce {
        parts.push(cmce.summary.clone());
    }
    if let Some(mm) = &info.mm {
        parts.push(mm.summary.clone());
    }
    if let Some(mle) = &info.mle {
        parts.push(mle.summary.clone());
    }
    if let Some(sndcp) = &info.sndcp {
        parts.push(sndcp.summary.clone());
    }
    info.summary = parts.join(" ");
    Some(info)
}

fn crc16_bits(bits: &[u8], mut crc: u16) -> u16 {
    for &b in bits {
        let bit = (b & 1) as u16;
        crc ^= bit << 15;
        if crc & 0x8000 != 0 {
            crc = (crc << 1) ^ CRC_POLY;
        } else {
            crc <<= 1;
        }
    }
    crc
}

fn scramble_bits(lfsr_init: u32, out: &mut [u8]) {
    let mut state = lfsr_init;
    for b in out.iter_mut() {
        let mut bit: u32 = 0;
        let mut taps = state & SCRAMB_TAPS;
        while taps != 0 {
            bit ^= taps & 1;
            taps >>= 1;
        }
        state = (state >> 1) | (bit << 31);
        *b ^= bit as u8;
    }
}

const SCRAMB_TAPS: u32 = (1 << 0)
    | (1 << 6)
    | (1 << 9)
    | (1 << 10)
    | (1 << 16)
    | (1 << 20)
    | (1 << 21)
    | (1 << 22)
    | (1 << 24)
    | (1 << 25)
    | (1 << 27)
    | (1 << 28)
    | (1 << 30)
    | (1 << 31);

fn scramb_xor(lfsr_init: u32, out: &mut [u8]) {
    scramble_bits(lfsr_init, out);
}

#[cfg(test)]
fn block_interleave(k_len: usize, a: usize, input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; k_len];
    for i in 1..=k_len {
        let k = 1 + (a * i) % k_len;
        out[k - 1] = input[i - 1];
    }
    out
}

fn block_deinterleave(k_len: usize, a: usize, input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; k_len];
    for i in 1..=k_len {
        let k = 1 + (a * i) % k_len;
        out[i - 1] = input[k - 1];
    }
    out
}

/// Mapping from 1-based punctured bit index `j` (1..=120) to the 0-based
/// mother-code bit index, following the reference rate-2/3 (`t=3`,
/// `period=8`, `P={0,1,2,5}`) puncturer.
fn punctured_mother_index(j: usize) -> usize {
    const P: [usize; 4] = [0, 1, 2, 5];
    let i = j; // i_func_equals
    let q = (i - 1) / 3;
    let idx = i - 3 * q; // 1..=3
    let k = 8 * q + P[idx]; // 1-based mother index
    k - 1
}

const fn conv_code(state: usize, bit: u8) -> u8 {
    let d0 = (state & 1) as u8;
    let d1 = ((state >> 1) & 1) as u8;
    let d2 = ((state >> 2) & 1) as u8;
    let d3 = ((state >> 3) & 1) as u8;
    let b = bit & 1;
    (b ^ d0 ^ d3)
        | ((b ^ d1 ^ d2 ^ d3) << 1)
        | ((b ^ d0 ^ d1 ^ d3) << 2)
        | ((b ^ d0 ^ d2 ^ d3) << 3)
}

/// 4-bit branch output code for every (state, input bit), packed MSB-first
/// per bit index so mismatches against a received nibble can be counted with
/// a single popcount after masking erasures.
const OUTPUT_CODES: [u8; 32] = {
    let mut table = [0u8; 32];
    let mut state = 0usize;
    while state < 16 {
        table[state * 2] = conv_code(state, 0);
        table[state * 2 + 1] = conv_code(state, 1);
        state += 1;
    }
    table
};

/// Hard-decision Viterbi decoder for the rate-1/4 K=5 mother code.
/// `soft[i]`: 0 = erasure, +1 = bit 0, -1 = bit 1.  Starts and ends in
/// state 0 (4 zero tail bits terminate the encoder).
fn viterbi_decode(soft: &[i8], n_bits: usize) -> Vec<u8> {
    const INF: f32 = 1.0e30;
    let mut pm = [INF; 16];
    pm[0] = 0.0;
    let mut decisions = vec![[0u8; 16]; n_bits];

    for t in 0..n_bits {
        // Received nibble: bit k is 1 for a hard 1, masked out for erasures.
        let mut hard = 0u8;
        let mut valid = 0u8;
        for k in 0..4 {
            let s = soft[4 * t + k];
            if s != 0 {
                valid |= 1 << k;
                if s < 0 {
                    hard |= 1 << k;
                }
            }
        }
        let mut nm = [INF; 16];
        for ns in 0..16 {
            let bit = (ns & 1) as usize;
            let low = (ns >> 1) & 7;
            let c0 = OUTPUT_CODES[low * 2 + bit];
            let c1 = OUTPUT_CODES[(low | 8) * 2 + bit];
            let p0 = pm[low];
            let p1 = pm[low | 8];
            let cost0 = if p0 >= INF * 0.5 {
                INF
            } else {
                p0 + ((c0 ^ hard) & valid).count_ones() as f32
            };
            let cost1 = if p1 >= INF * 0.5 {
                INF
            } else {
                p1 + ((c1 ^ hard) & valid).count_ones() as f32
            };
            if cost1 < cost0 {
                nm[ns] = cost1;
                decisions[t][ns] = 1;
            } else {
                nm[ns] = cost0;
                decisions[t][ns] = 0;
            }
        }
        pm = nm;
    }

    let mut bits = vec![0u8; n_bits];
    let mut st = 0usize;
    for t in (0..n_bits).rev() {
        bits[t] = (st & 1) as u8;
        let pred_bit = decisions[t][st] as usize;
        let low = (st >> 1) & 7;
        st = low | (pred_bit << 3);
    }
    bits
}

// ---------------------------------------------------------------------------
// Modulation / pulse shaping helpers
// ---------------------------------------------------------------------------

fn expected_phasors(bits: &[u8]) -> Vec<C> {
    let mut out = Vec::with_capacity(bits.len() / 2);
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    for pair in bits.chunks_exact(2) {
        let b0 = pair[0] & 1;
        let b1 = pair[1] & 1;
        // Bit pair -> differential phase:
        // 00: +pi/4, 01: +3pi/4, 10: -pi/4, 11: -3pi/4
        // => real sign is negative iff b1=1; imag sign is negative iff b0=1.
        let re = if b1 == 0 { inv_sqrt2 } else { -inv_sqrt2 };
        let im = if b0 == 0 { inv_sqrt2 } else { -inv_sqrt2 };
        out.push(C::new(re, im));
    }
    out
}

fn rrc_pulse(t: f64, beta: f64) -> f64 {
    if t.abs() < 1e-12 {
        return 1.0 - beta + 4.0 * beta / PI;
    }
    let denom = PI * t * (1.0 - (4.0 * beta * t).powi(2));
    if (1.0 - (4.0 * beta * t).powi(2)).abs() < 1e-9 {
        let s = PI / (4.0 * beta);
        return beta / std::f64::consts::SQRT_2
            * ((1.0 + 2.0 / PI) * s.sin() + (1.0 - 2.0 / PI) * s.cos());
    }
    ((PI * t * (1.0 - beta)).sin() + 4.0 * beta * t * (PI * t * (1.0 + beta)).cos()) / denom
}

fn make_rrc_taps(sps: usize, beta: f64, span_symbols: usize) -> Vec<f32> {
    let n = span_symbols * sps + 1;
    let mid = (n - 1) as f64 / 2.0;
    let mut taps = vec![0.0f64; n];
    let mut sum = 0.0;
    for (i, tap) in taps.iter_mut().enumerate() {
        let t = (i as f64 - mid) / sps as f64;
        let h = rrc_pulse(t, beta);
        *tap = h;
        sum += h;
    }
    if sum.abs() > 1e-12 {
        for tap in taps.iter_mut() {
            *tap /= sum;
        }
    }
    taps.into_iter().map(|v| v as f32).collect()
}

// ---------------------------------------------------------------------------
// Streaming resampler and FIR
// ---------------------------------------------------------------------------

struct SincResampler {
    fs_in: f64,
    ratio: f64,
    half: i64,
    phases: usize,
    len: usize,
    /// Duplicated per-phase coefficients for interleaved (re, im) SIMD.
    table_dup: Vec<f32>,
    /// Interleaved complex history.
    buf: Vec<f32>,
    base: i64,
    out_idx: u64,
    avx2: bool,
}

#[inline]
fn fir_complex_f32(
    hist: &[f32],
    start: usize,
    coefs: &[f32],
    taps: usize,
    stride: usize,
) -> (f32, f32) {
    let mut ar = 0.0f32;
    let mut ai = 0.0f32;
    for k in 0..taps {
        let c = coefs[k * stride];
        let base = (start + k) * 2;
        ar += c * hist[base];
        ai += c * hist[base + 1];
    }
    (ar, ai)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_complex_avx2(
    hist: &[f32],
    start: usize,
    coefs_dup: &[f32],
    taps: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let hp = hist.as_ptr();
    let cp = coefs_dup.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    unsafe {
        while k + 8 <= taps {
            let h0 = _mm256_loadu_ps(hp.add((start + k) * 2));
            let c0 = _mm256_loadu_ps(cp.add(k * 2));
            let h1 = _mm256_loadu_ps(hp.add((start + k + 4) * 2));
            let c1 = _mm256_loadu_ps(cp.add((k + 4) * 2));
            acc0 = _mm256_fmadd_ps(h0, c0, acc0);
            acc1 = _mm256_fmadd_ps(h1, c1, acc1);
            k += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s = _mm_add_ps(lo, hi);
        let sum = _mm_add_ps(s, _mm_shuffle_ps(s, s, 0x4E));
        let mut re = _mm_cvtss_f32(sum);
        let mut im = _mm_cvtss_f32(_mm_shuffle_ps(sum, sum, 1));
        for j in k..taps {
            let c = coefs_dup[j * 2];
            let base = (start + j) * 2;
            re += c * hist[base];
            im += c * hist[base + 1];
        }
        (re, im)
    }
}

impl SincResampler {
    fn new(fs_in: f64) -> Self {
        let ratio = fs_in / WORK_RATE;
        let fc = (0.45 * fs_in).min(22_000.0);
        let w = fc / fs_in;
        let half = ((3.0 / (2.0 * w)).ceil() as i64).max(8).min(96);
        let phases = 128usize;
        let len = (2 * half) as usize;
        let mut table = vec![0.0f32; phases * len];
        for q in 0..phases {
            let frac = q as f64 / phases as f64;
            let mut tmp = vec![0.0f64; len];
            let mut sum = 0.0f64;
            for k in 0..len {
                let off = k as i64 - half + 1;
                let t = frac - off as f64;
                let x = 2.0 * w * t;
                let sinc = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let h = 2.0 * w * sinc;
                let u = (t / half as f64).clamp(-1.0, 1.0);
                let win = if u.abs() >= 1.0 {
                    0.0
                } else {
                    0.42 + 0.5 * (PI * u).cos() + 0.08 * (2.0 * PI * u).cos()
                };
                let val = h * win;
                tmp[k] = val;
                sum += val;
            }
            if sum.abs() > 1e-12 {
                for k in 0..len {
                    table[q * len + k] = (tmp[k] / sum) as f32;
                }
            } else {
                // fallback: delta at the nearest tap
                table[q * len + (half as usize - 1).min(len - 1)] = 1.0;
            }
        }
        let mut table_dup = Vec::with_capacity(table.len() * 2);
        for &v in &table {
            table_dup.push(v);
            table_dup.push(v);
        }
        let pre = (half - 1).max(0) as usize;
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        Self {
            fs_in,
            ratio,
            half,
            phases,
            len,
            table_dup,
            buf: vec![0.0; pre * 2],
            base: -(half - 1),
            out_idx: 0,
            avx2,
        }
    }

    fn process(&mut self, input: &[(f32, f32)], out: &mut Vec<(f32, f32)>) {
        for &(re, im) in input {
            self.buf.push(re);
            self.buf.push(im);
        }
        loop {
            let pos = self.out_idx as f64 * self.ratio;
            let i = pos.floor() as i64;
            let frac = pos - i as f64;
            let q = ((frac * self.phases as f64) as usize).min(self.phases - 1);
            let start = i - self.half + 1;
            let end_needed = i + self.half;
            if end_needed >= self.base + (self.buf.len() / 2) as i64 {
                break;
            }
            if start < self.base {
                self.out_idx += 1;
                continue;
            }
            let offset = ((start - self.base) as usize) * 2;
            let row = &self.table_dup[q * self.len * 2..(q + 1) * self.len * 2];
            let (ar, ai) = if self.avx2 {
                #[cfg(target_arch = "x86_64")]
                {
                    unsafe { fir_complex_avx2(&self.buf, offset / 2, row, self.len) }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    fir_complex_f32(&self.buf, offset / 2, row, self.len, 2)
                }
            } else {
                fir_complex_f32(&self.buf, offset / 2, row, self.len, 2)
            };
            out.push((ar, ai));
            self.out_idx += 1;
        }
        let next_pos = self.out_idx as f64 * self.ratio;
        let next_i = next_pos.floor() as i64;
        let keep_from = (next_i - self.half + 1).max(self.base);
        if keep_from > self.base {
            let drop = (keep_from - self.base) as usize;
            let samples = self.buf.len() / 2;
            if drop >= samples {
                self.buf.clear();
            } else {
                self.buf.drain(..drop * 2);
            }
            self.base = keep_from;
        }
    }
}

struct Fir2 {
    coef_dup: Vec<f32>,
    hist: Vec<f32>,
    pos: usize,
    avx2: bool,
}

impl Fir2 {
    fn new(taps: Vec<f32>) -> Self {
        let n = taps.len();
        let coef: Vec<f32> = taps.iter().rev().copied().collect();
        let mut coef_dup = Vec::with_capacity(n * 2);
        for &c in &coef {
            coef_dup.push(c);
            coef_dup.push(c);
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        Self {
            coef_dup,
            hist: vec![0.0; n * 4],
            pos: 0,
            avx2,
        }
    }

    fn push(&mut self, x: (f32, f32)) -> C {
        let n = self.coef_dup.len() / 2;
        if n == 0 {
            return C::default();
        }
        let p = self.pos;
        self.hist[p * 2] = x.0;
        self.hist[p * 2 + 1] = x.1;
        self.hist[(p + n) * 2] = x.0;
        self.hist[(p + n) * 2 + 1] = x.1;
        self.pos = if p + 1 == n { 0 } else { p + 1 };
        let start = self.pos;
        let (ar, ai) = if self.avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { fir_complex_avx2(&self.hist, start, &self.coef_dup, n) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                fir_complex_f32(&self.hist, start, &self.coef_dup, n, 2)
            }
        } else {
            fir_complex_f32(&self.hist, start, &self.coef_dup, n, 2)
        };
        C::new(ar, ai)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn set_bits(bits: &mut [u8], offset: usize, len: usize, val: u32) {
        for i in 0..len {
            bits[offset + i] = ((val >> (len - 1 - i)) & 1) as u8;
        }
    }

    /// Reference encoder (matches tetra_conv_enc.c) from type-2 bits to
    /// rate-1/4 mother code.
    fn conv_encode(type2: &[u8]) -> Vec<u8> {
        let mut delayed = [0u8; 4];
        let mut out = Vec::with_capacity(type2.len() * 4);
        for &bit in type2 {
            let bit = bit & 1;
            let g1 = (bit + delayed[0] + delayed[3]) & 1;
            let g2 = (bit + delayed[1] + delayed[2] + delayed[3]) & 1;
            let g3 = (bit + delayed[0] + delayed[1] + delayed[3]) & 1;
            let g4 = (bit + delayed[0] + delayed[2] + delayed[3]) & 1;
            delayed[3] = delayed[2];
            delayed[2] = delayed[1];
            delayed[1] = delayed[0];
            delayed[0] = bit;
            out.push(g1);
            out.push(g2);
            out.push(g3);
            out.push(g4);
        }
        out
    }

    fn puncture_2_3(mother: &[u8]) -> Vec<u8> {
        let n = mother.len() * 3 / 8;
        let mut out = vec![0u8; n];
        for j in 1..=n {
            let k = punctured_mother_index(j);
            out[j - 1] = mother[k];
        }
        out
    }

    fn build_sb1_onair(
        mcc: u16,
        mnc: u16,
        colour_code: u8,
        tn: u8,
        fn_num: u8,
        mn: u8,
    ) -> [u8; 120] {
        let mut type2 = [0u8; 80];
        set_bits(&mut type2, 4, 6, colour_code as u32);
        set_bits(&mut type2, 10, 2, (tn - 1) as u32);
        set_bits(&mut type2, 12, 5, fn_num as u32);
        set_bits(&mut type2, 17, 6, mn as u32);
        set_bits(&mut type2, 31, 10, mcc as u32);
        set_bits(&mut type2, 41, 14, mnc as u32);
        // Fill unused bits with a deterministic pattern.
        let mut x: u32 = 0x9E3779B9;
        for i in 0..60 {
            if (i < 4) || (23..31).contains(&i) || i >= 55 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                type2[i] = (x & 1) as u8;
            }
        }
        let crc = crc16_bits(&type2[..60], 0xFFFF);
        let inv = !crc;
        set_bits(&mut type2, 60, 16, inv as u32);
        // Tail bits 76..80 remain zero.
        let mother = conv_encode(&type2);
        let punc = puncture_2_3(&mother);
        let inter = block_interleave(120, 11, &punc);
        let mut out = [0u8; 120];
        out.copy_from_slice(&inter);
        scramb_xor(SCRAMB_INIT, &mut out);
        out
    }

    fn build_bbk_onair(data: &[u8; 14], scramb_init: u32) -> [u8; 30] {
        let mut out = [0u8; 30];
        out[..14].copy_from_slice(data);
        let parity = rm3014_parity(data);
        out[14..30].copy_from_slice(&parity);
        scramb_xor(scramb_init, &mut out);
        out
    }

    fn build_sb2_onair(data: &[u8; 124], scramb_init: u32) -> [u8; 216] {
        let mut type2 = vec![0u8; 144];
        type2[..124].copy_from_slice(data);
        let crc = crc16_bits(&type2[..124], 0xFFFF);
        set_bits(&mut type2, 124, 16, (!crc) as u32);
        let mother = conv_encode(&type2);
        let punc = puncture_2_3(&mother);
        let inter = block_interleave(216, 101, &punc);
        let mut out = [0u8; 216];
        out.copy_from_slice(&inter);
        scramb_xor(scramb_init, &mut out);
        out
    }

    fn build_sync_burst(
        sb1_onair: &[u8; 120],
        mcc: u16,
        mnc: u16,
        colour_code: u8,
        bbk_data: &[u8; 14],
        sb2_data: &[u8; 124],
    ) -> Vec<u8> {
        let mut burst = vec![0u8; SYNC_BURST_BITS];
        let mut x: u32 = 0x1234_5678;
        for b in burst.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = ((x >> 16) & 1) as u8;
        }
        burst[F_OFFSET_BITS..F_OFFSET_BITS + F_BITS_LEN].copy_from_slice(&F_BITS);
        burst[SB1_OFFSET_BITS..SB1_OFFSET_BITS + 120].copy_from_slice(sb1_onair);
        burst[Y_OFFSET_BITS..Y_OFFSET_BITS + Y_BITS_LEN].copy_from_slice(&Y_BITS);
        let scr = cell_scramb_init(mcc, mnc, colour_code);
        let bbk = build_bbk_onair(bbk_data, scr);
        burst[BBK_OFFSET_BITS..BBK_OFFSET_BITS + 30].copy_from_slice(&bbk);
        let sb2 = build_sb2_onair(sb2_data, scr);
        burst[SB2_OFFSET_BITS..SB2_OFFSET_BITS + 216].copy_from_slice(&sb2);
        burst
    }

    fn pattern14(seed: u32) -> [u8; 14] {
        let mut out = [0u8; 14];
        let mut x = seed;
        for b in out.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x & 1) as u8;
        }
        out
    }

    fn pattern124(seed: u32) -> [u8; 124] {
        let mut out = [0u8; 124];
        let mut x = seed;
        for b in out.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x & 1) as u8;
        }
        out
    }

    fn build_schf_onair(data: &[u8; 268], scramb_init: u32) -> [u8; 432] {
        let mut type2 = vec![0u8; 288];
        type2[..268].copy_from_slice(data);
        let crc = crc16_bits(&type2[..268], 0xFFFF);
        set_bits(&mut type2, 268, 16, (!crc) as u32);
        let mother = conv_encode(&type2);
        let punc = puncture_2_3(&mother);
        let inter = block_interleave(432, 103, &punc);
        let mut out = [0u8; 432];
        out.copy_from_slice(&inter);
        scramb_xor(scramb_init, &mut out);
        out
    }

    fn pattern268(seed: u32) -> [u8; 268] {
        let mut out = [0u8; 268];
        let mut x = seed;
        for b in out.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x & 1) as u8;
        }
        out
    }

    /// 268-bit SCH/F block carrying a MAC-RESOURCE to SSI 0x123456
    /// (unencrypted, 10-byte PDU) with LLC BL-UDATA -> MLE CMCE D-SETUP.
    fn build_mac_resource_data() -> [u8; 268] {
        let mut bits = pattern268(77);
        set_bits(&mut bits, 0, 2, 0); // MAC-RESOURCE
        set_bits(&mut bits, 2, 1, 0); // fill bits
        set_bits(&mut bits, 3, 1, 0); // grant position
        set_bits(&mut bits, 4, 2, 0); // encryption mode
        set_bits(&mut bits, 6, 1, 0); // random access flag
        set_bits(&mut bits, 7, 6, 10); // length indicator -> 80 bits
        set_bits(&mut bits, 13, 3, 1); // SSI address
        set_bits(&mut bits, 16, 24, 0x123456);
        set_bits(&mut bits, 40, 1, 0); // power control
        set_bits(&mut bits, 41, 1, 0); // slot granting
        set_bits(&mut bits, 42, 1, 0); // channel allocation
        set_bits(&mut bits, 43, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 47, 3, 2); // MLE discriminator CMCE
        set_bits(&mut bits, 50, 5, 7); // CMCE D-SETUP
        bits
    }

    fn build_normal_burst(
        dual: bool,
        mcc: u16,
        mnc: u16,
        colour_code: u8,
        bbk_data: &[u8; 14],
        blk1: &[u8],
        blk2: &[u8],
    ) -> Vec<u8> {
        let mut burst = vec![0u8; SYNC_BURST_BITS];
        let mut x: u32 = 0x8765_4321;
        for b in burst.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = ((x >> 16) & 1) as u8;
        }
        let scr = cell_scramb_init(mcc, mnc, colour_code);
        burst[0..12].copy_from_slice(&Q_BITS[10..22]);
        burst[500..510].copy_from_slice(&Q_BITS[0..10]);
        let bbk = build_bbk_onair(bbk_data, scr);
        burst[230..244].copy_from_slice(&bbk[..14]);
        burst[266..282].copy_from_slice(&bbk[14..30]);
        if dual {
            let b1 = build_sb2_onair(blk1.try_into().unwrap(), scr);
            let b2 = build_sb2_onair(blk2.try_into().unwrap(), scr);
            burst[14..230].copy_from_slice(&b1);
            burst[282..498].copy_from_slice(&b2);
            burst[244..266].copy_from_slice(&P_BITS);
        } else {
            let mut data = [0u8; 268];
            data.copy_from_slice(&blk1[..268]);
            let combined = build_schf_onair(&data, scr);
            burst[14..230].copy_from_slice(&combined[..216]);
            burst[282..498].copy_from_slice(&combined[216..432]);
            burst[244..266].copy_from_slice(&N_BITS);
        }
        burst
    }

    fn synth_bits(
        bits: &[u8],
        sample_rate: f64,
        lead_s: f64,
        cfo_hz: f64,
        init_phase: f64,
        tail_s: f64,
    ) -> Vec<(f32, f32)> {
        let nsyms = bits.len() / 2;
        let mut syms = Vec::with_capacity(nsyms);
        let mut phase = 0.0f64;
        for n in 0..nsyms {
            let b0 = bits[2 * n] as f64;
            let b1 = bits[2 * n + 1] as f64;
            let dphi = PI / 4.0 * (1.0 - 2.0 * b0) * (1.0 + 2.0 * b1);
            phase += dphi;
            syms.push((phase.cos(), phase.sin()));
        }
        let ts = 1.0 / SYMBOL_RATE;
        let npre = (lead_s * sample_rate).round().max(0.0) as usize;
        let nburst = ((nsyms as f64 * ts * sample_rate).ceil() as usize) + 1;
        let ntail = (tail_s * sample_rate).round().max(0.0) as usize;
        let total = npre + nburst + ntail;
        let mut out = vec![(0.0f32, 0.0f32); total];
        let beta = 0.35;
        let half_sym = 4.0;
        for (k, sample) in out.iter_mut().enumerate() {
            let t = k as f64 / sample_rate;
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &(sr, si)) in syms.iter().enumerate() {
                let dt = t - (lead_s + n as f64 * ts);
                if dt.abs() <= half_sym * ts {
                    let h = rrc_pulse(dt / ts, beta);
                    re += sr * h;
                    im += si * h;
                }
            }
            let ph = init_phase + 2.0 * PI * cfo_hz * t;
            let (sp, cp) = ph.sin_cos();
            *sample = (
                ((re * cp - im * sp) * 0.5) as f32,
                ((re * sp + im * cp) * 0.5) as f32,
            );
        }
        out
    }

    fn synth(
        bits: &[u8],
        sample_rate: f64,
        lead_s: f64,
        cfo_hz: f64,
        init_phase: f64,
        tail_s: f64,
    ) -> Vec<(f32, f32)> {
        let mut syms = Vec::with_capacity(SYNC_BURST_SYMBOLS);
        let mut phase = 0.0f64;
        for n in 0..SYNC_BURST_SYMBOLS {
            let b0 = bits[2 * n] as f64;
            let b1 = bits[2 * n + 1] as f64;
            let dphi = PI / 4.0 * (1.0 - 2.0 * b0) * (1.0 + 2.0 * b1);
            phase += dphi;
            syms.push((phase.cos(), phase.sin()));
        }
        let ts = 1.0 / SYMBOL_RATE;
        let npre = (lead_s * sample_rate).round().max(0.0) as usize;
        let nburst = ((SYNC_BURST_SYMBOLS as f64 * ts * sample_rate).ceil() as usize) + 1;
        let ntail = (tail_s * sample_rate).round().max(0.0) as usize;
        let total = npre + nburst + ntail;
        let mut out = vec![(0.0f32, 0.0f32); total];
        let beta = 0.35;
        let half_sym = 4.0;
        for (k, sample) in out.iter_mut().enumerate() {
            let t = k as f64 / sample_rate;
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &(sr, si)) in syms.iter().enumerate() {
                let dt = t - (lead_s + n as f64 * ts);
                if dt.abs() <= half_sym * ts {
                    let h = rrc_pulse(dt / ts, beta);
                    re += sr * h;
                    im += si * h;
                }
            }
            let ph = init_phase + 2.0 * PI * cfo_hz * t;
            let (sp, cp) = ph.sin_cos();
            *sample = (
                ((re * cp - im * sp) * 0.5) as f32,
                ((re * sp + im * cp) * 0.5) as f32,
            );
        }
        out
    }

    #[test]
    fn crc_roundtrip_and_residue() {
        let mut x: u32 = 0xDEAD_BEEF;
        let mut data = [0u8; 60];
        for b in data.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x & 1) as u8;
        }
        let c = crc16_bits(&data, 0xFFFF);
        let mut frame = vec![0u8; 76];
        frame[..60].copy_from_slice(&data);
        for i in 0..16 {
            frame[60 + i] = ((!c >> (15 - i)) & 1) as u8;
        }
        assert_eq!(crc16_bits(&frame, 0xFFFF), TETRA_CRC_OK);
        // Uninverted CRC leaves residue zero.
        let mut frame2 = vec![0u8; 76];
        frame2[..60].copy_from_slice(&data);
        for i in 0..16 {
            frame2[60 + i] = ((c >> (15 - i)) & 1) as u8;
        }
        assert_eq!(crc16_bits(&frame2, 0xFFFF), 0);
    }

    #[test]
    fn scrambling_roundtrip_and_init() {
        let mut bits = vec![0u8; 120];
        for (i, b) in bits.iter_mut().enumerate() {
            *b = (i * 7 % 3 == 0) as u8;
        }
        let orig = bits.clone();
        scramb_xor(SCRAMB_INIT, &mut bits);
        assert_ne!(bits, orig);
        scramb_xor(SCRAMB_INIT, &mut bits);
        assert_eq!(bits, orig);
        // Known first LFSR output bits for SCRAMB_INIT=3:
        let mut state = SCRAMB_INIT;
        let mut seq = Vec::new();
        for _ in 0..16 {
            let mut bit = 0u32;
            let mut t = state & SCRAMB_TAPS;
            while t != 0 {
                bit ^= t & 1;
                t >>= 1;
            }
            state = (state >> 1) | (bit << 31);
            seq.push(bit as u8);
        }
        let mut got = vec![0u8; 16];
        scramb_xor(SCRAMB_INIT, &mut got);
        assert_eq!(got, seq);
    }

    #[test]
    fn interleave_roundtrip() {
        let input: Vec<u8> = (0..120).map(|i| (i * 37 % 2) as u8).collect();
        let inter = block_interleave(120, 11, &input);
        let de = block_deinterleave(120, 11, &inter);
        assert_eq!(de, input);
        // First interleaved position k = 1 + 11%120 = 12 gets input[0].
        assert_eq!(inter[11], input[0]);
    }

    #[test]
    fn puncture_roundtrip_and_indices() {
        let mother: Vec<u8> = (0..320).map(|i| (i % 3 == 0) as u8).collect();
        let punc = puncture_2_3(&mother);
        let mut soft = [0i8; 320];
        for (j_idx, &b) in punc.iter().enumerate() {
            let k = punctured_mother_index(j_idx + 1);
            assert_eq!(mother[k], b);
            soft[k] = if b == 0 { 1 } else { -1 };
        }
        assert_eq!(soft.iter().filter(|&&s| s != 0).count(), 120);
        // Used mother positions follow offsets {0,1,4} mod 8.
        for i in 0..320 {
            let off = i % 8;
            let used = off == 0 || off == 1 || off == 4;
            assert_eq!(soft[i] != 0, used, "position {i}");
        }
    }

    #[test]
    fn conv_viterbi_roundtrip() {
        let mut type2 = vec![0u8; 80];
        let mut x: u32 = 0xCAFE_F00D;
        for b in type2[..76].iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = (x & 1) as u8;
        }
        // last 4 tail bits zero
        let mother = conv_encode(&type2);
        let punc = puncture_2_3(&mother);
        let mut soft = [0i8; 320];
        for (j_idx, &b) in punc.iter().enumerate() {
            let k = punctured_mother_index(j_idx + 1);
            soft[k] = if b == 0 { 1 } else { -1 };
        }
        let dec = viterbi_decode(&soft, 80);
        assert_eq!(dec, type2);
    }

    #[test]
    fn sb1_bit_chain_roundtrip() {
        let onair = build_sb1_onair(901, 42, 12, 3, 18, 5);
        let dec = decode_sb1(&onair);
        assert!(dec.crc_ok);
        assert_eq!(dec.mcc, 901);
        assert_eq!(dec.mnc, 42);
        assert_eq!(dec.colour_code, 12);
        assert_eq!(dec.tn, 3);
        assert_eq!(dec.fn_num, 18);
        assert_eq!(dec.mn, 5);
        assert_eq!(dec.raw.len(), 60);
    }

    #[test]
    fn bbk_and_sb2_validate_errors() {
        let scr = cell_scramb_init(901, 42, 12);
        let data = pattern14(7);
        let onair = build_bbk_onair(&data, scr);
        let (bits, ok) = decode_bbk(&onair, scr);
        assert!(ok);
        assert_eq!(bits, data);
        // Flip one systematic data bit without updating parity.
        let mut bad = [0u8; 30];
        bad[..14].copy_from_slice(&data);
        bad[14..30].copy_from_slice(&rm3014_parity(&data));
        bad[0] ^= 1;
        scramb_xor(scr, &mut bad);
        assert!(!decode_bbk(&bad, scr).1);

        let sb2_data = pattern124(11);
        let sb2_onair = build_sb2_onair(&sb2_data, scr);
        let (bits2, ok2) = decode_sb2(&sb2_onair, scr);
        assert!(ok2);
        assert_eq!(bits2, sb2_data);
        let wrong = cell_scramb_init(902, 42, 12);
        assert!(!decode_sb2(&sb2_onair, wrong).1);
    }

    #[test]
    fn normal_bursts_after_cell_sync() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let sb1 = build_sb1_onair(mcc, mnc, cc, 3, 18, 5);
        let sync_burst = build_sync_burst(&sb1, mcc, mnc, cc, &pattern14(7), &pattern124(11));
        let dual_b1 = pattern124(21);
        let dual_b2 = pattern124(22);
        let bbk_dual = pattern14(31);
        let dual_burst = build_normal_burst(true, mcc, mnc, cc, &bbk_dual, &dual_b1, &dual_b2);
        let schf_data = build_mac_resource_data();
        let bbk_single = pattern14(51);
        let single_burst = build_normal_burst(false, mcc, mnc, cc, &bbk_single, &schf_data, &[]);
        let mut samples = Vec::new();
        samples.extend(synth(&sync_burst, 72_000.0, 0.005, 0.0, 0.2, 0.004));
        let dual_at = samples.len() as f64 / 72_000.0 + 0.003;
        samples.extend(synth(&dual_burst, 72_000.0, 0.003, 0.0, 0.4, 0.004));
        let single_at = samples.len() as f64 / 72_000.0 + 0.003;
        samples.extend(synth(&single_burst, 72_000.0, 0.003, 0.0, 0.7, 0.006));
        let res = decode_tetra(&samples, 72_000.0);
        let kinds: Vec<&str> = res.iter().map(|r| r.burst_kind.as_str()).collect();
        assert!(kinds.contains(&"SB"), "kinds {kinds:?}");
        let ndb2 = res
            .iter()
            .find(|r| r.burst_kind == "NDB2")
            .expect("NDB2 decoded");
        assert!(ndb2.bbk_ok, "ndb2 bbk: {}", ndb2.summary);
        assert!(
            (ndb2.time_s - dual_at).abs() < 1.2e-4,
            "ndb2 time {} expected {dual_at}",
            ndb2.time_s
        );
        assert_eq!(ndb2.bbk_bits, bbk_dual);
        assert!(ndb2.aach.is_some());
        assert!(ndb2.block1_crc_ok, "ndb2 blk1: {}", ndb2.summary);
        assert!(ndb2.block2_crc_ok, "ndb2 blk2: {}", ndb2.summary);
        assert_eq!(ndb2.block1_bits, dual_b1);
        assert_eq!(ndb2.block2_bits, dual_b2);
        assert!(ndb2.crc_ok);
        let ndb = res
            .iter()
            .find(|r| r.burst_kind == "NDB")
            .expect("NDB decoded");
        assert!(ndb.bbk_ok, "ndb bbk: {}", ndb.summary);
        assert!(
            (ndb.time_s - single_at).abs() < 1.2e-4,
            "ndb time {} expected {single_at}",
            ndb.time_s
        );
        assert_eq!(ndb.bbk_bits, bbk_single);
        assert!(ndb.block1_crc_ok, "ndb blk1: {}", ndb.summary);
        assert_eq!(ndb.block1_bits, schf_data.to_vec());
        assert!(ndb.crc_ok);
        assert!(ndb.sysinfo.is_none());
        assert_eq!(ndb.l3.len(), 1, "l3 {:?}", ndb.l3);
        let l3 = &ndb.l3[0];
        assert_eq!(l3.pdu_type, 0);
        assert_eq!(l3.addr_type, 1);
        assert_eq!(l3.ssi, Some(0x123456));
        assert_eq!(l3.encryption_mode, 0);
        assert_eq!(l3.llc_name, "BL-UDATA");
        assert_eq!(l3.mle_name, "CMCE");
        assert_eq!(l3.pdu_name.as_deref(), Some("D-SETUP"));
        assert!(l3.llc_fcs_ok.is_none());
    }

    fn fn18_discriminating_aach() -> [u8; 14] {
        // hdr=1: on FN=18 this is access1+access2; otherwise field1 is the
        // downlink usage marker and access1 is absent.
        let mut bits = [0u8; 14];
        set_bits(&mut bits, 0, 2, 1);
        set_bits(&mut bits, 2, 6, 0x25);
        set_bits(&mut bits, 8, 6, 0x17);
        bits
    }

    #[test]
    fn tdma_anchor_rolls_over_frame_18() {
        let mut dec = TetraDecoder::new(72_000.0);
        let slot = SLOT_SYMBOLS / SYMBOL_RATE;
        // Anchor at FN=18, TN=3 => slot index 17*4 + 2 = 70.
        dec.tdma_anchor = Some(TdmaAnchor {
            time_s: 1.0,
            slot_idx: 70,
        });
        assert_eq!(dec.tdma_frame_at(1.0), Some((18, 3)));
        assert_eq!(dec.tdma_frame_at(1.0 + slot), Some((18, 4)));
        assert_eq!(dec.tdma_frame_at(1.0 + 2.0 * slot), Some((1, 1)));
        assert_eq!(dec.tdma_frame_at(1.0 - slot), Some((18, 2)));
        assert_eq!(dec.tdma_frame_at(1.0 + 72.0 * slot), Some((18, 3)));
        // Off-grid bursts are not assigned a guessed frame number.
        assert_eq!(dec.tdma_frame_at(1.0 + 0.5 * slot), None);
    }

    #[test]
    fn normal_burst_aach_uses_fn18_layout() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let sb1 = build_sb1_onair(mcc, mnc, cc, 3, 18, 5);
        let sync_burst = build_sync_burst(&sb1, mcc, mnc, cc, &pattern14(7), &pattern124(11));
        let bbk = fn18_discriminating_aach();
        let schf_data = build_mac_resource_data();
        let ndb_burst = build_normal_burst(false, mcc, mnc, cc, &bbk, &schf_data, &[]);

        // Place the normal burst one 255-symbol slot after the sync burst
        // (the small tail padding stays inside the slot-alignment window).
        let mut samples = synth(&sync_burst, 72_000.0, 0.005, 0.0, 0.2, 0.0005);
        samples.extend(synth(&ndb_burst, 72_000.0, 0.0, 0.0, 0.4, 0.001));
        let res = decode_tetra(&samples, 72_000.0);
        let sb = res
            .iter()
            .find(|r| r.burst_kind == "SB")
            .expect("SB decoded");
        assert!(sb.crc_ok);
        assert_eq!(sb.fn_num, 18);
        assert_eq!(sb.tn, 3);
        let ndb = res
            .iter()
            .find(|r| r.burst_kind == "NDB")
            .expect("NDB decoded");
        assert!(ndb.bbk_ok, "ndb bbk: {}", ndb.summary);
        assert_eq!(ndb.bbk_bits, bbk.to_vec());
        let aach = ndb.aach.as_ref().expect("AACH decoded");
        assert_eq!(aach.hdr, 1);
        assert_eq!(aach.access1, Some((2, 5)));
        assert_eq!(aach.access2, Some((1, 7)));
        assert_eq!(aach.dl_usage, None);
    }

    #[test]
    fn normal_burst_aach_uses_normal_layout_outside_fn18() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let sb1 = build_sb1_onair(mcc, mnc, cc, 3, 18, 5);
        let sync_burst = build_sync_burst(&sb1, mcc, mnc, cc, &pattern14(7), &pattern124(11));
        let bbk = fn18_discriminating_aach();
        let schf_data = build_mac_resource_data();
        let ndb_burst = build_normal_burst(false, mcc, mnc, cc, &bbk, &schf_data, &[]);

        let slot = SLOT_SYMBOLS / SYMBOL_RATE;
        let mut samples = synth(&sync_burst, 72_000.0, 0.005, 0.0, 0.2, 0.0005);
        // Two slots after the FN=18 SB wraps to FN=1, TN=1.
        let lead2 = 0.005 + 2.0 * slot - samples.len() as f64 / 72_000.0;
        assert!(lead2 > 0.0);
        samples.extend(synth(&ndb_burst, 72_000.0, lead2, 0.0, 0.4, 0.001));
        let res = decode_tetra(&samples, 72_000.0);
        let ndb = res
            .iter()
            .find(|r| r.burst_kind == "NDB")
            .expect("NDB decoded");
        assert!(ndb.bbk_ok, "ndb bbk: {}", ndb.summary);
        let aach = ndb.aach.as_ref().expect("AACH decoded");
        assert_eq!(aach.hdr, 1);
        assert_eq!(aach.dl_usage, Some(37));
        assert_eq!(aach.access1, None);
        assert_eq!(aach.access2, Some((1, 7)));
    }

    #[test]
    fn inverted_downlink_sync_burst_decodes() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let sb1 = build_sb1_onair(mcc, mnc, cc, 3, 18, 5);
        let bbk = fn18_discriminating_aach();
        let sb2 = pattern124(11);
        let mut burst = build_sync_burst(&sb1, mcc, mnc, cc, &bbk, &sb2);
        invert_burst_symbols(&mut burst);
        let samples = synth(&burst, 72_000.0, 0.004, 350.0, 0.6, 0.003);
        let res = decode_tetra(&samples, 72_000.0);
        assert_eq!(res.len(), 1, "got {res:?}");
        let r = &res[0];
        assert!(r.crc_ok, "SB CRC: {}", r.summary);
        assert_eq!(r.mcc, mcc);
        assert_eq!(r.mnc, mnc);
        assert_eq!(r.colour_code, cc);
        assert_eq!(r.tn, 3);
        assert_eq!(r.fn_num, 18);
        assert_eq!(r.mn, 5);
        assert_eq!(r.bbk_bits, bbk.to_vec());
        assert!(r.bbk_ok);
        assert_eq!(r.sb2_bits, sb2.to_vec());
        assert!(r.sb2_crc_ok);
        let aach = r.aach.as_ref().expect("AACH decoded");
        assert_eq!(aach.hdr, 1);
        assert_eq!(aach.access1, Some((2, 5)));
        assert_eq!(aach.access2, Some((1, 7)));
    }

    #[test]
    fn inverted_downlink_normal_bursts_decode() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let mut bbk = [0u8; 14];
        set_bits(&mut bbk, 0, 2, 0);
        set_bits(&mut bbk, 2, 6, 0x25);
        set_bits(&mut bbk, 8, 6, 0x17);

        // Single-logical-channel burst (training sequence n inverted -> p).
        let schf_data = build_mac_resource_data();
        let mut single = build_normal_burst(false, mcc, mnc, cc, &bbk, &schf_data, &[]);
        invert_burst_symbols(&mut single);
        let samples = synth(&single, 72_000.0, 0.004, -400.0, 0.5, 0.004);
        let mut dec = TetraDecoder::new(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        let ndb = res
            .iter()
            .find(|r| r.burst_kind == "NDB")
            .unwrap_or_else(|| panic!("no inverted NDB decoded: {res:?}"));
        assert!(ndb.bbk_ok, "ndb bbk: {}", ndb.summary);
        assert_eq!(ndb.bbk_bits, bbk.to_vec());
        assert!(ndb.block1_crc_ok, "ndb blk1: {}", ndb.summary);
        assert_eq!(ndb.block1_bits, schf_data.to_vec());
        let aach = ndb.aach.as_ref().expect("AACH decoded");
        assert_eq!(aach.access1, Some((2, 5)));
        assert_eq!(aach.access2, Some((1, 7)));

        // Dual-logical-channel burst (training sequence p inverted -> n).
        let dual_b1 = pattern124(21);
        let dual_b2 = pattern124(22);
        let mut dual = build_normal_burst(true, mcc, mnc, cc, &bbk, &dual_b1, &dual_b2);
        invert_burst_symbols(&mut dual);
        let samples = synth(&dual, 72_000.0, 0.005, 600.0, 0.9, 0.004);
        let mut dec = TetraDecoder::new(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        let ndb2 = res
            .iter()
            .find(|r| r.burst_kind == "NDB2")
            .unwrap_or_else(|| panic!("no inverted NDB2 decoded: {res:?}"));
        assert!(ndb2.bbk_ok, "ndb2 bbk: {}", ndb2.summary);
        assert_eq!(ndb2.bbk_bits, bbk.to_vec());
        assert!(ndb2.block1_crc_ok, "ndb2 blk1: {}", ndb2.summary);
        assert!(ndb2.block2_crc_ok, "ndb2 blk2: {}", ndb2.summary);
        assert_eq!(ndb2.block1_bits, dual_b1.to_vec());
        assert_eq!(ndb2.block2_bits, dual_b2.to_vec());
    }

    #[test]
    fn aach_and_sysinfo_pdu_parsing() {
        // AACH hdr=3, field1=4 (DL Traffic), field2=1 (UL Traffic).
        let aach_bits = [1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1];
        let aach = decode_aach(&aach_bits, false);
        assert_eq!(aach.hdr, 3);
        assert_eq!(aach.dl_usage, Some(4));
        assert_eq!(aach.ul_usage, Some(1));
        assert_eq!(aach.dl_usage_name(), Some("Traffic"));
        assert_eq!(aach.ul_usage_name(), Some("Traffic"));
        assert!(aach.access1.is_none() && aach.access2.is_none());

        // AACH hdr=0: two access fields (code/len 2/5 and 1/7).
        let mut acc_bits = [0u8; 14];
        set_bits(&mut acc_bits, 0, 2, 0);
        set_bits(&mut acc_bits, 2, 6, 0x25);
        set_bits(&mut acc_bits, 8, 6, 0x17);
        let aach2 = decode_aach(&acc_bits, false);
        assert_eq!(aach2.access1, Some((2, 5)));
        assert_eq!(aach2.access2, Some((1, 7)));

        // SYSINFO broadcast PDU in an SCH/F block.
        let mut bits = vec![0u8; 268];
        set_bits(&mut bits, 0, 2, 2); // Broadcast PDU
        set_bits(&mut bits, 2, 2, 0); // SYSINFO
        set_bits(&mut bits, 4, 12, 123); // main carrier
        set_bits(&mut bits, 16, 4, 3); // band
        set_bits(&mut bits, 20, 2, 1); // offset +6.25 kHz
        set_bits(&mut bits, 22, 3, 1); // duplex spacing
        set_bits(&mut bits, 25, 1, 0); // reverse
        set_bits(&mut bits, 26, 2, 2); // num CSCH
        set_bits(&mut bits, 28, 3, 5); // max power
        set_bits(&mut bits, 31, 4, 2); // rxlev min
        set_bits(&mut bits, 35, 4, 3); // access parameter
        set_bits(&mut bits, 39, 4, 4); // radio dl timeout
        set_bits(&mut bits, 43, 1, 0); // no CCK -> hyperframe
        set_bits(&mut bits, 44, 16, 0x1234);
        set_bits(&mut bits, 60, 2, 1); // option field odd multiframe
        set_bits(&mut bits, 62, 20, 0xABCDE);
        set_bits(&mut bits, 82, 14, 0x123);
        set_bits(&mut bits, 96, 16, 0xCAFE);
        set_bits(&mut bits, 112, 12, 0xABC);
        let si = decode_sysinfo(&bits).expect("sysinfo parsed");
        assert_eq!(si.main_carrier, 123);
        assert_eq!((si.freq_band, si.freq_offset), (3, 1));
        assert_eq!(si.duplex_spacing, 1);
        assert!(!si.reverse_operation);
        assert_eq!(si.num_csch, 2);
        assert_eq!(si.ms_txpwr_max_cell, 5);
        assert_eq!(si.rxlev_access_min, 2);
        assert_eq!(si.access_parameter, 3);
        assert_eq!(si.radio_dl_timeout, 4);
        assert!(!si.cck_valid_no_hf);
        assert_eq!(si.hyperframe_number, 0x1234);
        assert_eq!((si.option_field, si.option_value), (1, 0xABCDE));
        assert_eq!(si.option_field_name(), "odd multiframe");
        assert_eq!(si.location_area, 0x123);
        assert_eq!(si.subscriber_class, 0xCAFE);
        assert_eq!(si.bs_service_details, 0xABC);
        let flags = si.bs_service_flags();
        assert!(flags.contains(&"registration"));
        assert!(flags.contains(&"priority cell"));
        assert!(flags.contains(&"migration"));
        assert!(flags.contains(&"voice"));
        assert!(flags.contains(&"circuit data"));
        assert!(flags.contains(&"SNDCP"));
        assert!(!flags.contains(&"deregistration"));
        assert_eq!(si.dl_freq_hz, 300_000_000 + 123 * 25_000 + 6_250);
        assert_eq!(
            si.ul_freq_hz,
            Some(300_000_000 + 123 * 25_000 + 6_250 - 36_000_000)
        );
        bits[0] = 0; // no longer a Broadcast PDU
        assert!(decode_sysinfo(&bits).is_none());
    }

    #[test]
    fn mac_resource_llc_mle_parsing() {
        let bits = build_mac_resource_data();
        let info = decode_mac_info(&bits).expect("mac info");
        assert_eq!(info.pdu_type, 0);
        assert_eq!(info.ssi, Some(0x123456));
        assert_eq!(info.mac_length_bits, Some(80));
        assert_eq!(info.llc_pdu_type, Some(2));
        assert_eq!(info.llc_name, "BL-UDATA");
        assert_eq!(info.mle_discriminator, Some(2));
        assert_eq!(info.mle_name, "CMCE");
        assert_eq!(info.pdu_name.as_deref(), Some("D-SETUP"));
        assert!(info.summary.contains("SSI=1193046"));

        // MLE CMCE over LLC AL-UDATA header (UF bit + N(S) + S(S)).
        let mut al = vec![0u8; 43 + 4 + 21 + 12];
        set_bits(&mut al, 7, 6, 10); // 80-bit MAC PDU
        set_bits(&mut al, 13, 3, 1);
        set_bits(&mut al, 16, 24, 0x222222);
        set_bits(&mut al, 43, 4, 10); // LLC AL-UDATA/UFINAL
        set_bits(&mut al, 47, 1, 0); // UF=0
        // N(S) 8 and S(S) 8 at 48..64
        set_bits(&mut al, 64, 3, 2); // MLE CMCE
        set_bits(&mut al, 67, 5, 7); // D-SETUP
        let al_info = decode_mac_info(&al).expect("al mac info");
        assert_eq!(al_info.llc_name, "AL-UDATA/UFINAL");
        assert_eq!(al_info.mle_name, "CMCE");
        assert_eq!(al_info.pdu_name.as_deref(), Some("D-SETUP"));

        // MLE SNDCP fields after an LLC BL-UDATA header.
        let mut sn = vec![0u8; 43 + 4 + 3 + 4 + 20 + 12];
        set_bits(&mut sn, 7, 6, 12); // 96-bit MAC PDU
        set_bits(&mut sn, 13, 3, 1);
        set_bits(&mut sn, 16, 24, 0x333333);
        set_bits(&mut sn, 43, 4, 2); // LLC BL-UDATA
        set_bits(&mut sn, 47, 3, 4); // MLE SNDCP
        set_bits(&mut sn, 50, 4, 5); // SNDCP DATA
        set_bits(&mut sn, 54, 4, 3); // NSAPI
        set_bits(&mut sn, 58, 4, 1); // PCOMP
        set_bits(&mut sn, 62, 4, 2); // DCOMP
        set_bits(&mut sn, 66, 4, 1); // V
        set_bits(&mut sn, 70, 4, 5); // IHL 5*4=20 bytes
        let sn_info = decode_mac_info(&sn).expect("sndcp mac info");
        assert_eq!(sn_info.mle_name, "SNDCP");
        assert_eq!(sn_info.pdu_name.as_deref(), Some("DATA"));
        let sndcp = sn_info.sndcp.expect("sndcp fields");
        assert_eq!((sndcp.nsapi, sndcp.pcomp, sndcp.dcomp), (3, 1, 2));
        assert_eq!((sndcp.version, sndcp.ihl_bytes), (0, 0));
        assert_eq!(sndcp.pdu, 5);
        assert_eq!(sndcp.pdu_name, "DATA");

        // MAC-RESOURCE with slot grant, power control and channel allocation.
        let mut ca = vec![0u8; 120];
        set_bits(&mut ca, 0, 2, 0);
        set_bits(&mut ca, 2, 1, 0);
        set_bits(&mut ca, 3, 1, 0);
        set_bits(&mut ca, 4, 2, 0);
        set_bits(&mut ca, 7, 6, 6); // 48-bit MAC PDU
        set_bits(&mut ca, 13, 3, 1);
        set_bits(&mut ca, 16, 24, 0x444444);
        set_bits(&mut ca, 40, 1, 1); // power control present
        set_bits(&mut ca, 41, 4, 3); // power control value
        set_bits(&mut ca, 45, 1, 1); // slot granting
        set_bits(&mut ca, 46, 4, 4); // nr slots
        set_bits(&mut ca, 50, 4, 2); // delay
        set_bits(&mut ca, 54, 1, 1); // chan alloc present
        set_bits(&mut ca, 55, 2, 0); // alloc type
        set_bits(&mut ca, 57, 4, 2); // timeslot
        set_bits(&mut ca, 61, 2, 1); // ul_dl
        set_bits(&mut ca, 63, 1, 1); // clch perm
        set_bits(&mut ca, 64, 1, 0); // cell change
        set_bits(&mut ca, 65, 12, 123); // carrier
        set_bits(&mut ca, 77, 1, 0); // no ext carrier
        set_bits(&mut ca, 78, 2, 2); // monitoring pattern
        let ca_info = decode_mac_info(&ca).expect("chan alloc info");
        assert!(ca_info.power_control);
        assert_eq!(ca_info.slot_grant, Some((4, 2)));
        let chan = ca_info.chan_alloc.expect("chan alloc");
        assert_eq!(chan.timeslot, 2);
        assert_eq!(chan.ul_dl, 1);
        assert!(chan.clch_perm && !chan.cell_change);
        assert_eq!(chan.carrier_nr, 123);
        assert!(!chan.ext_carrier_present);
        assert_eq!(chan.monitoring_pattern, 2);
        assert!(chan.augmentation.is_none());

        // Channel allocation with UL/DL=0 augmentation fields.
        let mut aug = vec![0u8; 160];
        set_bits(&mut aug, 0, 2, 0);
        set_bits(&mut aug, 7, 6, 14); // 112-bit MAC PDU
        set_bits(&mut aug, 13, 3, 1);
        set_bits(&mut aug, 16, 24, 0x555555);
        set_bits(&mut aug, 40, 1, 0); // power
        set_bits(&mut aug, 41, 1, 0); // slot grant
        set_bits(&mut aug, 42, 1, 1); // chan alloc
        set_bits(&mut aug, 43, 2, 0); // alloc type
        set_bits(&mut aug, 45, 4, 1); // timeslot
        set_bits(&mut aug, 49, 2, 0); // ul_dl = 0 (augmentation)
        set_bits(&mut aug, 51, 1, 1); // clch
        set_bits(&mut aug, 52, 1, 0); // cell change
        set_bits(&mut aug, 53, 12, 77); // carrier
        set_bits(&mut aug, 65, 1, 0); // no ext carrier
        set_bits(&mut aug, 66, 2, 1); // monitoring pattern
        set_bits(&mut aug, 68, 2, 2); // ul_dl_assignment
        set_bits(&mut aug, 70, 3, 5); // bandwidth
        set_bits(&mut aug, 73, 3, 3); // modulation
        set_bits(&mut aug, 76, 3, 4); // max_ul_qam
        set_bits(&mut aug, 79, 3, 1); // reserved
        set_bits(&mut aug, 82, 3, 6); // conf_chan_status
        set_bits(&mut aug, 85, 4, 9); // bs_imbalance
        set_bits(&mut aug, 89, 5, 17); // bs_tx_rel
        set_bits(&mut aug, 94, 2, 1); // napping
        set_bits(&mut aug, 96, 11, 0x2AA); // napping extra
        set_bits(&mut aug, 107, 4, 0); // reserved2
        set_bits(&mut aug, 111, 1, 0); // x
        set_bits(&mut aug, 112, 1, 0); // y
        set_bits(&mut aug, 113, 1, 0); // z
        let info = decode_mac_info(&aug).expect("aug chan alloc mac");
        let chan = info.chan_alloc.expect("aug chan alloc");
        assert_eq!(chan.augmentation, Some(0));
        assert_eq!(chan.aug_ul_dl_assignment, Some(2));
        assert_eq!(chan.aug_bandwidth, Some(5));
        assert_eq!(chan.aug_modulation, Some(3));
        assert_eq!(chan.aug_max_ul_qam, Some(4));
        assert_eq!(chan.aug_conf_chan_status, Some(6));
        assert_eq!(chan.aug_bs_imbalance, Some(9));
        assert_eq!(chan.aug_bs_tx_rel, Some(17));
        assert_eq!(chan.aug_napping, Some(1));
        assert_eq!(chan.aug_napping_extra, Some(0x2AA));
        assert!(chan.summary.contains("aug_uldl=2 bw=5 mod=3 max_ul_qam=4"));
        assert!(chan.summary.contains("napping=1/682"));

        // BL-UDATA-FCS with a valid LLC FCS over the MLE SDU bits.
        let mut with_fcs = vec![0u8; 64];
        set_bits(&mut with_fcs, 0, 4, 6); // BL-UDATA-FCS
        set_bits(&mut with_fcs, 4, 3, 2); // CMCE
        set_bits(&mut with_fcs, 7, 5, 4); // D-DISCONNECT
        let sdu_bits = 12usize;
        let fcs = llc_fcs_bits(&with_fcs[4..4 + sdu_bits]);
        set_bits(&mut with_fcs, 4 + sdu_bits, 32, fcs);
        // Wrap in a minimal MAC-RESOURCE: SSI address, zero power/slot/chan.
        let mut mac = vec![0u8; 43 + 4 + sdu_bits + 32];
        set_bits(&mut mac, 7, 6, 12); // 96-bit PDU -> 53-bit LLC area? needs exact
        set_bits(&mut mac, 13, 3, 1);
        set_bits(&mut mac, 16, 24, 0x111111);
        // Copy the 4+12+32 = 48-bit LLC PDU at offset 43.
        for i in 0..48 {
            mac[43 + i] = with_fcs[i];
        }
        set_bits(&mut mac, 7, 6, 12); // 12 bytes = 96 bits total
        let info2 = decode_mac_info(&mac).expect("mac info fcs");
        assert_eq!(info2.llc_name, "BL-UDATA-FCS");
        assert_eq!(info2.llc_fcs_ok, Some(true));
        assert_eq!(info2.mle_name, "CMCE");
        assert_eq!(info2.pdu_name.as_deref(), Some("D-DISCONNECT"));
    }

    #[test]
    fn full_sync_burst_loopback_72k() {
        let onair = build_sb1_onair(901, 42, 12, 3, 18, 5);
        let burst = build_sync_burst(&onair, 901, 42, 12, &pattern14(7), &pattern124(11));
        let lead = 0.005;
        let samples = synth(&burst, 72_000.0, lead, 0.0, 0.3, 0.002);
        let res = decode_tetra(&samples, 72_000.0);
        assert_eq!(res.len(), 1, "got {res:?}");
        let r = &res[0];
        assert!(r.crc_ok);
        assert_eq!(r.mcc, 901);
        assert_eq!(r.mnc, 42);
        assert_eq!(r.colour_code, 12);
        assert_eq!(r.tn, 3);
        assert_eq!(r.fn_num, 18);
        assert_eq!(r.mn, 5);
        assert_eq!(r.raw.len(), 60);
        assert_eq!(r.bbk_bits, pattern14(7));
        assert!(r.bbk_ok);
        assert_eq!(r.sb2_bits, pattern124(11));
        assert!(r.sb2_crc_ok);
        assert!((r.time_s - lead).abs() < 1.0e-4, "time {}", r.time_s);
    }

    #[test]
    fn full_sync_burst_cfo_and_rates() {
        for &(rate, cfo, lead) in &[
            (144_000.0, 1200.0, 0.0037),
            (48_000.0, -900.0, 0.0041),
            (100_000.0, 1500.0, 0.0022),
        ] {
            let onair = build_sb1_onair(244, 16383, 63, 1, 31, 63);
            let burst = build_sync_burst(&onair, 901, 42, 12, &pattern14(7), &pattern124(11));
            let samples = synth(&burst, rate, lead, cfo, -1.1, 0.002);
            let res = decode_tetra(&samples, rate);
            assert_eq!(res.len(), 1, "rate {rate} cfo {cfo}: {res:?}");
            let r = &res[0];
            assert!(r.crc_ok, "rate {rate} cfo {cfo}");
            assert_eq!(r.mcc, 244);
            assert_eq!(r.mnc, 16383);
            assert_eq!(r.colour_code, 63);
            assert_eq!(r.tn, 1);
            assert_eq!(r.fn_num, 31);
            assert_eq!(r.mn, 63);
            assert!(
                (r.time_s - lead).abs() < 1.5e-4,
                "rate {rate} time {}",
                r.time_s
            );
        }
    }

    #[test]
    fn streaming_chunked_push_and_reset() {
        let onair = build_sb1_onair(0x001, 0x0001, 5, 4, 0, 1);
        let burst = build_sync_burst(&onair, 0x001, 0x0001, 5, &pattern14(9), &pattern124(13));
        let samples = synth(&burst, 72_000.0, 0.003, 300.0, 0.0, 0.002);
        let mut dec = TetraDecoder::new(72_000.0);
        let mut out = Vec::new();
        // Odd-sized chunks to exercise streaming state.
        let mut i = 0;
        while i < samples.len() {
            let end = (i + 137).min(samples.len());
            out.extend(dec.push(&samples[i..end]));
            i = end;
        }
        assert_eq!(out.len(), 1, "got {out:?}");
        assert!(out[0].crc_ok);
        assert_eq!(out[0].mcc, 1);
        assert_eq!(out[0].mnc, 1);
        // Reset and decode again.
        dec.reset();
        let again = dec.push(&samples);
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].mcc, 1);
    }

    /// Wrap an MLE CMCE payload at bit 55 (after MAC-RESOURCE + LLC
    /// BL-UDATA + MLE CMCE header) with the given MAC length indicator.
    fn build_cmce_block(len_ind: u32, pdut: u32) -> Vec<u8> {
        let mut bits = vec![0u8; 268];
        set_bits(&mut bits, 0, 2, 0); // MAC-RESOURCE
        set_bits(&mut bits, 7, 6, len_ind);
        set_bits(&mut bits, 13, 3, 1); // SSI address
        set_bits(&mut bits, 16, 24, 0x123456);
        set_bits(&mut bits, 43, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 47, 3, 2); // MLE CMCE
        set_bits(&mut bits, 50, 5, pdut);
        bits
    }

    #[test]
    fn cmce_call_control_fields() {
        // D-SETUP: call id 0x1234, timeout 5, hook 1, duplex, circuit mode 2,
        // encryption 1, communication 3, slots/speech 1, grant 2, request
        // permission 1, priority 9.
        let mut bits = build_cmce_block(12, 7);
        set_bits(&mut bits, 55, 14, 0x1234);
        set_bits(&mut bits, 69, 4, 5);
        set_bits(&mut bits, 73, 1, 1);
        set_bits(&mut bits, 74, 1, 1);
        set_bits(&mut bits, 75, 3, 2);
        set_bits(&mut bits, 78, 1, 1);
        set_bits(&mut bits, 79, 2, 3);
        set_bits(&mut bits, 81, 2, 1);
        set_bits(&mut bits, 83, 2, 2);
        set_bits(&mut bits, 85, 1, 1);
        set_bits(&mut bits, 86, 4, 9);
        let info = decode_mac_info(&bits).expect("mac info");
        let cmce = info.cmce.expect("cmce");
        assert_eq!(cmce.pdu_name, "D-SETUP");
        assert_eq!(cmce.call_id, Some(0x1234));
        assert_eq!(cmce.call_timeout, Some(5));
        assert_eq!(cmce.hook_method, Some(true));
        assert_eq!(cmce.duplex, Some(true));
        assert_eq!(cmce.circuit_mode, Some(2));
        assert_eq!(cmce.encryption, Some(true));
        assert_eq!(cmce.communication, Some(3));
        assert_eq!(cmce.slots_or_speech, Some(1));
        assert_eq!(cmce.transmission_grant, Some(2));
        assert_eq!(cmce.tx_request_permission, Some(true));
        assert_eq!(cmce.call_priority, Some(9));
        assert!(cmce.summary.contains("D-SETUP"));
        assert!(cmce.summary.contains("call=4660"));

        // D-CONNECT with call ownership and no optional elements.
        let mut conn = build_cmce_block(12, 2);
        set_bits(&mut conn, 55, 14, 77);
        set_bits(&mut conn, 69, 4, 3);
        set_bits(&mut conn, 73, 1, 1);
        set_bits(&mut conn, 74, 1, 0);
        set_bits(&mut conn, 75, 2, 1);
        set_bits(&mut conn, 77, 1, 0);
        set_bits(&mut conn, 78, 1, 1);
        let info = decode_mac_info(&conn).expect("connect mac");
        let cmce = info.cmce.expect("connect cmce");
        assert_eq!(cmce.pdu_name, "D-CONNECT");
        assert_eq!(cmce.call_id, Some(77));
        assert_eq!(cmce.duplex, Some(false));
        assert_eq!(cmce.call_ownership, Some(true));

        // D-RELEASE with disconnect cause 0x10.
        let mut rel = build_cmce_block(12, 6);
        set_bits(&mut rel, 55, 14, 88);
        set_bits(&mut rel, 69, 5, 0x10);
        let info = decode_mac_info(&rel).expect("release mac");
        let cmce = info.cmce.expect("release cmce");
        assert_eq!(cmce.pdu_name, "D-RELEASE");
        assert_eq!(cmce.call_id, Some(88));
        assert_eq!(cmce.disconnect_cause, Some(0x10));

        // D-SETUP with optional type2 and type3 elements.
        let mut opt = build_cmce_block(25, 7);
        set_bits(&mut opt, 55, 14, 0x0102);
        set_bits(&mut opt, 69, 4, 2);
        set_bits(&mut opt, 73, 1, 1);
        set_bits(&mut opt, 74, 1, 0);
        set_bits(&mut opt, 75, 3, 1);
        set_bits(&mut opt, 78, 1, 0);
        set_bits(&mut opt, 79, 2, 1);
        set_bits(&mut opt, 81, 2, 2);
        set_bits(&mut opt, 83, 2, 3);
        set_bits(&mut opt, 85, 1, 0);
        set_bits(&mut opt, 86, 4, 4);
        set_bits(&mut opt, 90, 1, 1); // optional type2 element present
        set_bits(&mut opt, 91, 1, 1); // notification indicator present
        set_bits(&mut opt, 92, 6, 42);
        set_bits(&mut opt, 98, 1, 1); // temporary address present
        set_bits(&mut opt, 99, 24, 0xABCDEF);
        set_bits(&mut opt, 123, 1, 1); // calling party present
        set_bits(&mut opt, 124, 2, 1); // SSI address type
        set_bits(&mut opt, 126, 24, 0x445566);
        set_bits(&mut opt, 150, 1, 1); // type3 element follows
        set_bits(&mut opt, 151, 4, 7); // type3 identifier
        set_bits(&mut opt, 155, 11, 16); // type3 length in bits
        set_bits(&mut opt, 166, 16, 0xABCD); // type3 payload
        let info = decode_mac_info(&opt).expect("optional setup mac");
        let cmce = info.cmce.expect("optional setup cmce");
        assert_eq!(cmce.call_id, Some(0x0102));
        assert_eq!(cmce.notification_indicator, Some(42));
        assert_eq!(cmce.temporary_address, Some(0xABCDEF));
        assert_eq!(cmce.external_subscriber_number, None);
        assert_eq!(cmce.proprietary_owner, None);
        assert_eq!(cmce.type3_elements.len(), 1);
        assert_eq!(cmce.type3_elements[0].id, 7);
        assert_eq!(
            bits_to_uint(&cmce.type3_elements[0].payload_bits, 0, 16),
            0xABCD
        );
        let party = cmce.calling_party.expect("setup calling party");
        assert_eq!(party.ssi, Some(0x445566));
        assert!(cmce.summary.contains("notify=42"));
        assert!(cmce.summary.contains("temp_addr=11259375"));
        assert!(cmce.summary.contains("type3=7:16bits"));

        // D-CONNECT with optional type2 and type3 parameters.
        let mut conn_opt = build_cmce_block(22, 2);
        set_bits(&mut conn_opt, 55, 14, 0x00AA);
        set_bits(&mut conn_opt, 69, 4, 1);
        set_bits(&mut conn_opt, 73, 1, 1);
        set_bits(&mut conn_opt, 74, 1, 1);
        set_bits(&mut conn_opt, 75, 2, 2);
        set_bits(&mut conn_opt, 77, 1, 0);
        set_bits(&mut conn_opt, 78, 1, 1);
        set_bits(&mut conn_opt, 79, 1, 1); // optional type2 parameters
        set_bits(&mut conn_opt, 80, 1, 1); // call priority present
        set_bits(&mut conn_opt, 81, 4, 6);
        set_bits(&mut conn_opt, 85, 1, 1); // basic service information present
        set_bits(&mut conn_opt, 86, 3, 5);
        set_bits(&mut conn_opt, 89, 1, 1);
        set_bits(&mut conn_opt, 90, 2, 2);
        set_bits(&mut conn_opt, 92, 2, 3);
        set_bits(&mut conn_opt, 94, 1, 1); // temporary address present
        set_bits(&mut conn_opt, 95, 24, 0x010203);
        set_bits(&mut conn_opt, 119, 1, 1); // notification indicator present
        set_bits(&mut conn_opt, 120, 6, 33);
        set_bits(&mut conn_opt, 126, 1, 1); // type3 element follows
        set_bits(&mut conn_opt, 127, 4, 5); // type3 identifier
        set_bits(&mut conn_opt, 131, 11, 8); // type3 length
        set_bits(&mut conn_opt, 142, 8, 0xAB); // type3 payload
        let info = decode_mac_info(&conn_opt).expect("optional connect mac");
        let cmce = info.cmce.expect("optional connect cmce");
        assert_eq!(cmce.call_id, Some(0x00AA));
        assert_eq!(cmce.call_priority, Some(6));
        assert_eq!(cmce.circuit_mode, Some(5));
        assert_eq!(cmce.encryption, Some(true));
        assert_eq!(cmce.communication, Some(2));
        assert_eq!(cmce.slots_or_speech, Some(3));
        assert_eq!(cmce.temporary_address, Some(0x010203));
        assert_eq!(cmce.notification_indicator, Some(33));
        assert_eq!(cmce.proprietary_owner, None);
        assert_eq!(cmce.type3_elements.len(), 1);
        assert_eq!(cmce.type3_elements[0].id, 5);
        assert_eq!(
            bits_to_uint(&cmce.type3_elements[0].payload_bits, 0, 8),
            0xAB
        );
        assert!(cmce.summary.contains("priority=6"));
        assert!(cmce.summary.contains("type3=5:8bits"));

        // D-DISCONNECT with a notification indicator element.
        let mut disc = build_cmce_block(11, 4);
        set_bits(&mut disc, 55, 14, 0x00BB);
        set_bits(&mut disc, 69, 5, 0x0F);
        set_bits(&mut disc, 74, 1, 1);
        set_bits(&mut disc, 75, 1, 1);
        set_bits(&mut disc, 76, 6, 55);
        let info = decode_mac_info(&disc).expect("disconnect mac");
        let cmce = info.cmce.expect("disconnect cmce");
        assert_eq!(cmce.pdu_name, "D-DISCONNECT");
        assert_eq!(cmce.call_id, Some(0x00BB));
        assert_eq!(cmce.disconnect_cause, Some(0x0F));
        assert_eq!(cmce.notification_indicator, Some(55));

        // D-CALL-PROCEEDING with optional call status and basic service.
        let mut proc = build_cmce_block(12, 1);
        set_bits(&mut proc, 55, 14, 0x00CC);
        set_bits(&mut proc, 69, 3, 4);
        set_bits(&mut proc, 72, 1, 1);
        set_bits(&mut proc, 73, 1, 1);
        set_bits(&mut proc, 74, 1, 1); // optional parameters
        set_bits(&mut proc, 75, 1, 1); // basic service present
        set_bits(&mut proc, 76, 3, 1);
        set_bits(&mut proc, 79, 1, 0);
        set_bits(&mut proc, 80, 2, 1);
        set_bits(&mut proc, 82, 2, 2);
        set_bits(&mut proc, 84, 1, 1); // call status present
        set_bits(&mut proc, 85, 3, 5);
        set_bits(&mut proc, 88, 1, 1); // notification indicator present
        set_bits(&mut proc, 89, 6, 12);
        set_bits(&mut proc, 95, 1, 0); // no proprietary element
        let info = decode_mac_info(&proc).expect("call proceeding mac");
        let cmce = info.cmce.expect("call proceeding cmce");
        assert_eq!(cmce.pdu_name, "D-CALL PROCEEDING");
        assert_eq!(cmce.call_status, Some(5));
        assert_eq!(cmce.notification_indicator, Some(12));
        assert_eq!(cmce.circuit_mode, Some(1));
        assert_eq!(cmce.slots_or_speech, Some(2));
        assert!(cmce.summary.contains("call_status=5"));

        // D-INFO with optional type2 element 01.
        let mut info_opt = build_cmce_block(20, 5);
        set_bits(&mut info_opt, 55, 14, 0x00DD);
        set_bits(&mut info_opt, 69, 1, 1); // reset timeout
        set_bits(&mut info_opt, 70, 1, 1); // poll request
        set_bits(&mut info_opt, 71, 1, 1); // optional element
        set_bits(&mut info_opt, 72, 1, 1); // new call identifier
        set_bits(&mut info_opt, 73, 14, 0x0123);
        set_bits(&mut info_opt, 87, 1, 1); // call timeout
        set_bits(&mut info_opt, 88, 4, 9);
        set_bits(&mut info_opt, 92, 1, 0); // no setup timeout
        set_bits(&mut info_opt, 93, 1, 1); // call ownership
        set_bits(&mut info_opt, 94, 1, 1);
        set_bits(&mut info_opt, 95, 1, 1); // modify
        set_bits(&mut info_opt, 96, 1, 1); // duplex
        set_bits(&mut info_opt, 97, 3, 3); // circuit
        set_bits(&mut info_opt, 100, 1, 1); // encryption
        set_bits(&mut info_opt, 101, 2, 2); // communication
        set_bits(&mut info_opt, 103, 2, 1); // slots/speech
        set_bits(&mut info_opt, 105, 1, 1); // call status
        set_bits(&mut info_opt, 106, 3, 6);
        set_bits(&mut info_opt, 109, 1, 1); // temporary address
        set_bits(&mut info_opt, 110, 24, 0x778899);
        set_bits(&mut info_opt, 134, 1, 1); // notification indicator
        set_bits(&mut info_opt, 135, 6, 21);
        set_bits(&mut info_opt, 141, 1, 1); // poll response percentage
        set_bits(&mut info_opt, 142, 6, 25);
        set_bits(&mut info_opt, 148, 1, 1); // poll response number
        set_bits(&mut info_opt, 149, 6, 7);
        let info = decode_mac_info(&info_opt).expect("optional info mac");
        let cmce = info.cmce.expect("optional info cmce");
        assert_eq!(cmce.pdu_name, "D-INFO");
        assert_eq!(cmce.new_call_id, Some(0x0123));
        assert_eq!(cmce.call_timeout, Some(9));
        assert_eq!(cmce.call_ownership, Some(true));
        assert_eq!(cmce.duplex, Some(true));
        assert_eq!(cmce.circuit_mode, Some(3));
        assert_eq!(cmce.encryption, Some(true));
        assert_eq!(cmce.communication, Some(2));
        assert_eq!(cmce.slots_or_speech, Some(1));
        assert_eq!(cmce.call_status, Some(6));
        assert_eq!(cmce.temporary_address, Some(0x778899));
        assert_eq!(cmce.notification_indicator, Some(21));
        assert_eq!(cmce.poll_response_percentage, Some(25));
        assert_eq!(cmce.poll_response_number, Some(7));
        assert!(cmce.summary.contains("new_call=291"));
        assert!(cmce.summary.contains("poll_pct=25"));

        // D-CALL-RESTORE with optional parameters.
        let mut restore = build_cmce_block(18, 14);
        set_bits(&mut restore, 55, 14, 0x00EE);
        set_bits(&mut restore, 69, 2, 2);
        set_bits(&mut restore, 71, 1, 1);
        set_bits(&mut restore, 72, 1, 1);
        set_bits(&mut restore, 73, 1, 1); // optional parameters
        set_bits(&mut restore, 74, 1, 1); // new call id
        set_bits(&mut restore, 75, 14, 0x0ABC);
        set_bits(&mut restore, 89, 1, 0); // no timeout
        set_bits(&mut restore, 90, 1, 1); // call status
        set_bits(&mut restore, 91, 3, 4);
        set_bits(&mut restore, 94, 1, 0); // no modify
        set_bits(&mut restore, 95, 1, 1); // notification indicator
        set_bits(&mut restore, 96, 6, 44);
        set_bits(&mut restore, 102, 1, 0); // no proprietary element
        let info = decode_mac_info(&restore).expect("optional restore mac");
        let cmce = info.cmce.expect("optional restore cmce");
        assert_eq!(cmce.pdu_name, "D-CALL RESTORE");
        assert_eq!(cmce.call_id, Some(0x00EE));
        assert_eq!(cmce.new_call_id, Some(0x0ABC));
        assert_eq!(cmce.call_status, Some(4));
        assert_eq!(cmce.notification_indicator, Some(44));
        assert_eq!(cmce.transmission_grant, Some(2));
    }

    #[test]
    fn cmce_status_and_sds_payloads() {
        // D-STATUS with an SSI calling party and pre-coded status 0x1234.
        let mut status = build_cmce_block(13, 8);
        set_bits(&mut status, 55, 2, 1); // SSI address
        set_bits(&mut status, 57, 24, 0xABCDEF);
        set_bits(&mut status, 81, 16, 0x1234);
        let info = decode_mac_info(&status).expect("status mac");
        let cmce = info.cmce.expect("status cmce");
        assert_eq!(cmce.pdu_name, "D-STATUS");
        assert_eq!(cmce.pre_coded_status, Some(0x1234));
        let party = cmce.calling_party.expect("party");
        assert_eq!(party.kind, 1);
        assert_eq!(party.ssi, Some(0xABCDEF));
        assert_eq!(party.summary(), "SSI=11259375");

        // Reserved calling-party type consumes no address bits.
        let mut reserved = build_cmce_block(13, 8);
        set_bits(&mut reserved, 55, 2, 0); // reserved
        set_bits(&mut reserved, 57, 16, 0x5678);
        let info = decode_mac_info(&reserved).expect("reserved party mac");
        let cmce = info.cmce.expect("reserved party cmce");
        let party = cmce.calling_party.expect("reserved party");
        assert_eq!(party.kind, 0);
        assert_eq!(party.kind_name, "reserved");
        assert_eq!(party.sna, None);
        assert_eq!(party.summary(), "reserved");
        assert_eq!(cmce.pre_coded_status, Some(0x5678));

        // D-SDS-DATA type 1 (16-bit data word).
        let mut sds1 = build_cmce_block(12, 15);
        set_bits(&mut sds1, 55, 2, 1); // calling party SSI
        set_bits(&mut sds1, 57, 24, 0x010203);
        set_bits(&mut sds1, 81, 2, 0); // data-1
        set_bits(&mut sds1, 83, 16, 0xBEEF);
        let info = decode_mac_info(&sds1).expect("sds1 mac");
        let cmce = info.cmce.expect("sds1 cmce");
        assert_eq!(cmce.pdu_name, "D-SDS DATA");
        let sds = cmce.sds.expect("sds1");
        assert_eq!(sds.sds_type, 0);
        assert_eq!(sds.data1, Some(0xBEEF));
        assert!(sds.summary.contains("0xBEEF"));

        // D-SDS-DATA type 4: length indicator 35 bits + 7-bit "HELLO".
        let mut sds4 = build_cmce_block(18, 15);
        set_bits(&mut sds4, 55, 2, 1);
        set_bits(&mut sds4, 57, 24, 0x123456);
        set_bits(&mut sds4, 81, 2, 3); // length-indicator-data-4
        set_bits(&mut sds4, 83, 11, 35);
        let mut pos = 94usize;
        for ch in b"HELLO" {
            let val = (*ch & 0x7f) as u32;
            for i in 0..7 {
                sds4[pos + i] = ((val >> (6 - i)) & 1) as u8;
            }
            pos += 7;
        }
        let info = decode_mac_info(&sds4).expect("sds4 mac");
        let cmce = info.cmce.expect("sds4 cmce");
        let sds = cmce.sds.expect("sds4");
        assert_eq!(sds.sds_type, 3);
        assert_eq!(sds.length_indicator, Some(35));
        assert_eq!(sds.payload_bits.len(), 35);
        assert_eq!(sds.text.as_deref(), Some("HELLO"));
        assert!(sds.summary.contains("text=\"HELLO\""));
        assert!(info.summary.contains("SDS data-4"));

        // D-SDS-DATA type 2 (four octets) and type 3 (eight octets).
        let mut sds2 = build_cmce_block(12, 15);
        set_bits(&mut sds2, 55, 2, 1);
        set_bits(&mut sds2, 57, 24, 1);
        set_bits(&mut sds2, 81, 2, 1);
        set_bits(&mut sds2, 83, 32, 0xDEADBEEF);
        let cmce2 = decode_mac_info(&sds2).unwrap().cmce.unwrap();
        let sds2 = cmce2.sds.unwrap();
        assert_eq!(sds2.data2, vec![0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(sds2.summary, "SDS data-2=DE AD BE EF");

        let mut sds3 = build_cmce_block(13, 15);
        set_bits(&mut sds3, 55, 2, 1);
        set_bits(&mut sds3, 57, 24, 1);
        set_bits(&mut sds3, 81, 2, 2);
        set_bits(&mut sds3, 83, 32, 0x01234567);
        set_bits(&mut sds3, 115, 32, 0x89ABCDEF);
        let cmce3 = decode_mac_info(&sds3).unwrap().cmce.unwrap();
        let sds3 = cmce3.sds.unwrap();
        assert_eq!(sds3.data3.len(), 8);
        assert_eq!(sds3.summary, "SDS data-3=01 23 45 67 89 AB CD EF");
    }

    #[test]
    fn mm_pdu_fields() {
        // D-MM-STATUS: 6-bit status 0x2A.
        let mut bits = vec![0u8; 268];
        set_bits(&mut bits, 0, 2, 0);
        set_bits(&mut bits, 7, 6, 12);
        set_bits(&mut bits, 13, 3, 1);
        set_bits(&mut bits, 16, 24, 0x123456);
        set_bits(&mut bits, 43, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 47, 3, 1); // MLE MM
        set_bits(&mut bits, 50, 4, 0x0c); // D-MM-STATUS
        set_bits(&mut bits, 54, 6, 0x2A);
        let info = decode_mac_info(&bits).expect("mm status mac");
        let mm = info.mm.expect("mm status");
        assert_eq!(mm.pdu_name, "D-MM-STATUS");
        assert_eq!(mm.mm_status, Some(0x2A));
        assert!(mm.summary.contains("status=42"));

        // D-LOC-UPD-REJECT: update type 2, cause 9, cipher control 1.
        let mut rej = vec![0u8; 268];
        set_bits(&mut rej, 7, 6, 12);
        set_bits(&mut rej, 13, 3, 1);
        set_bits(&mut rej, 16, 24, 0x123456);
        set_bits(&mut rej, 43, 4, 2);
        set_bits(&mut rej, 47, 3, 1);
        set_bits(&mut rej, 50, 4, 0x07);
        set_bits(&mut rej, 54, 3, 2);
        set_bits(&mut rej, 57, 5, 9);
        set_bits(&mut rej, 62, 1, 1);
        let info = decode_mac_info(&rej).expect("lu reject mac");
        let mm = info.mm.expect("lu reject");
        assert_eq!(mm.pdu_name, "D-LOC-UPD-REJ");
        assert_eq!(mm.location_update_type, Some(2));
        assert_eq!(mm.update_type_name(), Some("periodic location updating"));
        assert_eq!(mm.reject_cause, Some(9));
        assert_eq!(mm.cipher_control, Some(true));
        assert!(mm.summary.contains("reject_cause=9"));

        // D-ATTACH-DETACH-GROUP-IDENTITY with report/ack/mode flags.
        let mut gid = vec![0u8; 268];
        set_bits(&mut gid, 7, 6, 12);
        set_bits(&mut gid, 13, 3, 1);
        set_bits(&mut gid, 16, 24, 0x123456);
        set_bits(&mut gid, 43, 4, 2);
        set_bits(&mut gid, 47, 3, 1);
        set_bits(&mut gid, 50, 4, 0x0a);
        set_bits(&mut gid, 54, 1, 1);
        set_bits(&mut gid, 55, 1, 0);
        set_bits(&mut gid, 56, 1, 1);
        set_bits(&mut gid, 57, 1, 0);
        let info = decode_mac_info(&gid).expect("gid mac");
        let mm = info.mm.expect("gid mm");
        assert_eq!(mm.pdu_name, "D-ATT-DET-GRP");
        assert_eq!(mm.group_identity_report, Some(true));
        assert_eq!(mm.group_identity_ack_request, Some(false));
        assert_eq!(mm.group_identity_attach_detach_mode, Some(true));
        assert_eq!(mm.optional_present, Some(false));

        // D-ATTACH-DETACH-GROUP-IDENTITY-ACK.
        let mut ack = vec![0u8; 268];
        set_bits(&mut ack, 7, 6, 12);
        set_bits(&mut ack, 13, 3, 1);
        set_bits(&mut ack, 16, 24, 0x123456);
        set_bits(&mut ack, 43, 4, 2);
        set_bits(&mut ack, 47, 3, 1);
        set_bits(&mut ack, 50, 4, 0x0b);
        set_bits(&mut ack, 54, 1, 1);
        set_bits(&mut ack, 55, 1, 0);
        set_bits(&mut ack, 56, 1, 1);
        let info = decode_mac_info(&ack).expect("gid ack mac");
        let mm = info.mm.expect("gid ack mm");
        assert_eq!(mm.pdu_name, "D-ATT-DET-GRP-ACK");
        assert_eq!(mm.group_identity_attach_detach_accept, Some(true));
        assert_eq!(mm.optional_present, Some(true));
        assert!(mm.summary.contains("group_accept=1"));

        // D-LOC-UPD-ACCEPT with optional type2 parameters and type3 data.
        let mut acc = vec![0u8; 268];
        set_bits(&mut acc, 7, 6, 15);
        set_bits(&mut acc, 13, 3, 1);
        set_bits(&mut acc, 16, 24, 0x123456);
        set_bits(&mut acc, 43, 4, 2);
        set_bits(&mut acc, 47, 3, 1);
        set_bits(&mut acc, 50, 4, 0x05);
        set_bits(&mut acc, 54, 3, 1); // temporary registration
        set_bits(&mut acc, 57, 1, 1); // optional present
        set_bits(&mut acc, 58, 1, 1); // SSI
        set_bits(&mut acc, 59, 24, 0xABCDEF);
        set_bits(&mut acc, 83, 1, 1); // address extension
        set_bits(&mut acc, 84, 24, 0x112233);
        set_bits(&mut acc, 108, 1, 1); // subscriber class
        set_bits(&mut acc, 109, 16, 0xCAFE);
        set_bits(&mut acc, 125, 1, 1); // energy saving information
        set_bits(&mut acc, 126, 14, 0x1234);
        set_bits(&mut acc, 140, 1, 1); // SCCH info
        set_bits(&mut acc, 141, 6, 45);
        set_bits(&mut acc, 147, 1, 1); // type3 present
        set_bits(&mut acc, 148, 1, 1); // type2 existence
        set_bits(&mut acc, 149, 4, 9); // type3 identifier
        set_bits(&mut acc, 153, 1, 1); // new RA
        set_bits(&mut acc, 154, 2, 2);
        set_bits(&mut acc, 156, 1, 0); // no group identity location accept
        set_bits(&mut acc, 157, 1, 1); // group predefined lifetime
        set_bits(&mut acc, 158, 2, 3);
        set_bits(&mut acc, 160, 1, 1); // group identity downlink
        set_bits(&mut acc, 161, 4, 10);
        set_bits(&mut acc, 165, 1, 1); // proprietary
        set_bits(&mut acc, 166, 3, 6);
        let info = decode_mac_info(&acc).expect("lu accept mac");
        let mm = info.mm.expect("lu accept");
        assert_eq!(mm.pdu_name, "D-LOC-UPD-ACC");
        assert_eq!(mm.location_update_type, Some(1));
        assert_eq!(mm.update_type_name(), Some("temporary registration"));
        assert_eq!(mm.new_ssi, Some(0xABCDEF));
        assert_eq!(mm.address_extension, Some(0x112233));
        assert_eq!(mm.subscriber_class, Some(0xCAFE));
        assert_eq!(mm.energy_saving_info, Some(0x1234));
        assert_eq!(mm.scch_info, Some(45));
        assert_eq!(mm.type3_identifier, Some(9));
        assert_eq!(mm.new_ra, Some(2));
        assert_eq!(mm.group_predefined_lifetime, Some(3));
        assert_eq!(mm.group_identity_downlink, Some(10));
        assert_eq!(mm.type3_proprietary, Some(6));
        assert!(mm.summary.contains("new_ssi=11259375"));
        assert!(mm.summary.contains("scch=45"));
        assert!(mm.summary.contains("type3_id=9"));
    }

    #[test]
    fn mac_frag_and_end_headers() {
        // MAC-FRAG: subtype 0, fill bit 1, 264 payload bits.
        let mut frag = vec![0u8; 268];
        set_bits(&mut frag, 0, 2, 1); // MAC-FRAG/END family
        set_bits(&mut frag, 2, 1, 0); // subtype FRAG
        set_bits(&mut frag, 3, 1, 1); // fill bits
        set_bits(&mut frag, 4, 8, 0xA5);
        set_bits(&mut frag, 100, 8, 0x3C);
        set_bits(&mut frag, 4 + 150, 1, 1); // fill marker: 1 followed by zeros
        let info = decode_mac_info(&frag).expect("mac frag");
        let mf = info.mac_frag.expect("frag struct");
        assert!(!mf.is_end);
        assert!(mf.fill_bits);
        assert_eq!(mf.payload_bits.len(), 150);
        assert_eq!(bits_to_uint(&mf.payload_bits, 0, 8), 0xA5);
        assert_eq!(bits_to_uint(&mf.payload_bits, 96, 8), 0x3C);
        assert!(info.summary.starts_with("MAC-FRAG fill"));

        // MAC-END downlink: subtype 1, fill 0, position-of-grant 1,
        // length indication 12 (96 bits), no slot grant/channel allocation.
        let mut end = vec![0u8; 268];
        set_bits(&mut end, 0, 2, 1);
        set_bits(&mut end, 2, 1, 1); // subtype END
        set_bits(&mut end, 3, 1, 0); // fill
        set_bits(&mut end, 4, 1, 1); // position of grant
        set_bits(&mut end, 5, 6, 12); // length indicator -> 96 bits
        set_bits(&mut end, 11, 1, 0); // no slot granting
        set_bits(&mut end, 12, 1, 0); // no channel allocation
        set_bits(&mut end, 13, 16, 0xBEEF);
        let info = decode_mac_info(&end).expect("mac end");
        let mf = info.mac_frag.expect("end struct");
        assert!(mf.is_end);
        assert!(!mf.fill_bits);
        assert_eq!(mf.position_of_grant, Some(true));
        assert_eq!(mf.length_indication, Some(12));
        assert_eq!(mf.length_bits, Some(96));
        assert_eq!(mf.slot_grant, None);
        assert_eq!(mf.chan_alloc, None);
        assert_eq!(mf.payload_bits.len(), 83);
        assert_eq!(bits_to_uint(&mf.payload_bits, 0, 16), 0xBEEF);
        assert!(info.summary.starts_with("MAC-END no-fill"));
        assert!(info.summary.contains("len=12"));

        // MAC-END with slot granting and channel allocation.
        let mut end2 = vec![0u8; 268];
        set_bits(&mut end2, 0, 2, 1);
        set_bits(&mut end2, 2, 1, 1); // END
        set_bits(&mut end2, 4, 1, 0); // position of grant
        set_bits(&mut end2, 5, 6, 30); // length indicator
        set_bits(&mut end2, 11, 1, 1); // slot granting present
        set_bits(&mut end2, 12, 4, 3); // capacity allocation
        set_bits(&mut end2, 16, 4, 5); // granting delay
        set_bits(&mut end2, 20, 1, 1); // channel allocation present
        set_bits(&mut end2, 21, 2, 0); // alloc type
        set_bits(&mut end2, 23, 4, 2); // timeslot
        set_bits(&mut end2, 27, 2, 1); // ul/dl
        set_bits(&mut end2, 29, 1, 1); // clch permission
        set_bits(&mut end2, 30, 1, 0); // cell change
        set_bits(&mut end2, 31, 12, 123); // carrier
        set_bits(&mut end2, 43, 1, 0); // no extended carrier
        set_bits(&mut end2, 44, 2, 2); // monitoring pattern
        let info = decode_mac_info(&end2).expect("mac end options");
        let mf = info.mac_frag.expect("end opts struct");
        assert_eq!(mf.slot_grant, Some((3, 5)));
        let ca = mf.chan_alloc.expect("end chan alloc");
        assert_eq!(ca.timeslot, 2);
        assert_eq!(ca.carrier_nr, 123);
        assert!(info.summary.contains("SlotGrant=3/5"));
        assert!(info.summary.contains("ChanAlloc"));
    }

    #[test]
    fn reassembles_mac_fragments_into_llc_mle() {
        // LLC BL-UDATA + MLE CMCE D-SETUP, 4+3+5+36 = 48 bits, split
        // across two MAC-FRAGs and a MAC-END.
        let mut bits = vec![0u8; 48];
        set_bits(&mut bits, 0, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 4, 3, 2); // MLE CMCE
        set_bits(&mut bits, 7, 5, 7); // D-SETUP
        set_bits(&mut bits, 12, 14, 0x1234); // call id
        set_bits(&mut bits, 26, 4, 5); // timeout
        set_bits(&mut bits, 30, 1, 1); // hook
        set_bits(&mut bits, 31, 1, 1); // duplex
        set_bits(&mut bits, 32, 3, 2); // circuit
        set_bits(&mut bits, 35, 1, 1); // encryption
        set_bits(&mut bits, 36, 2, 3); // communication
        set_bits(&mut bits, 38, 2, 1); // slots/speech
        set_bits(&mut bits, 40, 2, 2); // grant
        set_bits(&mut bits, 42, 1, 1); // request permission
        set_bits(&mut bits, 43, 4, 9); // priority
        let make_frag = |payload: &[u8], is_end: bool| TetraMacFrag {
            is_end,
            fill_bits: false,
            position_of_grant: if is_end { Some(false) } else { None },
            length_indication: if is_end { Some(6) } else { None },
            length_bits: if is_end { Some(48) } else { None },
            slot_grant: None,
            chan_alloc: None,
            payload_bits: payload.to_vec(),
            summary: String::new(),
        };
        let mut buffer = Vec::new();
        assert!(reassemble_fragment(&mut buffer, &make_frag(&bits[..20], false)).is_none());
        assert!(reassemble_fragment(&mut buffer, &make_frag(&bits[20..40], false)).is_none());
        assert_eq!(buffer.len(), 40);
        let info = reassemble_fragment(&mut buffer, &make_frag(&bits[40..], true))
            .expect("reassembled info");
        assert!(buffer.is_empty());
        assert_eq!(info.llc_name, "BL-UDATA");
        assert_eq!(info.mle_name, "CMCE");
        assert_eq!(info.pdu_name.as_deref(), Some("D-SETUP"));
        let cmce = info.cmce.expect("cmce");
        assert_eq!(cmce.call_id, Some(0x1234));
        assert_eq!(cmce.call_priority, Some(9));
        assert!(info.summary.starts_with("MAC-END reassembled 48 bits"));
        assert!(info.summary.contains("MLE=CMCE D-SETUP"));
    }

    #[test]
    fn mac_broadcast_access_define() {
        let mut bits = vec![0u8; 268];
        set_bits(&mut bits, 0, 2, 2); // MAC-BROADCAST
        set_bits(&mut bits, 2, 2, 1); // ACCESS-DEFINE
        set_bits(&mut bits, 4, 1, 1); // broadcast channel
        set_bits(&mut bits, 5, 2, 2); // access code
        set_bits(&mut bits, 7, 4, 9); // imm
        set_bits(&mut bits, 11, 4, 5); // wt
        set_bits(&mut bits, 15, 4, 3); // nu
        set_bits(&mut bits, 19, 1, 1); // frame length factor
        set_bits(&mut bits, 20, 4, 7); // timeslot pointer
        set_bits(&mut bits, 24, 3, 4); // min priority
        set_bits(&mut bits, 27, 2, 1); // class bitmap
        set_bits(&mut bits, 29, 16, 0x1234);
        set_bits(&mut bits, 45, 3, 2); // filler bits
        let info = decode_mac_info(&bits).expect("access define");
        let ad = info.access_define.expect("access define struct");
        assert_eq!(ad.broadcast_channel, 1);
        assert_eq!(ad.access_code, 2);
        assert_eq!(ad.imm, 9);
        assert_eq!((ad.wt, ad.nu), (5, 3));
        assert!(ad.frame_len_factor);
        assert_eq!(ad.timeslot_pointer, 7);
        assert_eq!(ad.min_priority, 4);
        assert_eq!(ad.class_bitmap, Some(0x1234));
        assert_eq!(ad.filler_bits, 2);
        assert!(info.summary.starts_with("MAC-ACCESS-DEFINE"));
        assert!(info.summary.contains("class_bitmap=0x1234"));

        // Optional GSSI is 24 bits followed by the 3-bit filler count.
        let mut gssi = vec![0u8; 268];
        set_bits(&mut gssi, 0, 2, 2);
        set_bits(&mut gssi, 2, 2, 1);
        set_bits(&mut gssi, 27, 2, 2);
        set_bits(&mut gssi, 29, 24, 0xABCDEF);
        set_bits(&mut gssi, 53, 3, 1);
        let info = decode_mac_info(&gssi).expect("access define gssi");
        let ad = info.access_define.expect("gssi struct");
        assert_eq!(ad.gssi, Some(0xABCDEF));
        assert_eq!(ad.filler_bits, 1);
    }

    #[test]
    fn sndcp_ipv4_payload_fields() {
        let mut bits = vec![0u8; 400];
        set_bits(&mut bits, 0, 2, 0); // MAC-RESOURCE
        set_bits(&mut bits, 7, 6, 36); // 36 bytes = 288-bit MAC PDU
        set_bits(&mut bits, 13, 3, 1);
        set_bits(&mut bits, 16, 24, 0x654321);
        set_bits(&mut bits, 43, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 47, 3, 4); // MLE SNDCP
        set_bits(&mut bits, 50, 4, 5); // SN-DATA
        set_bits(&mut bits, 54, 4, 2); // NSAPI
        set_bits(&mut bits, 58, 4, 0); // PCOMP
        set_bits(&mut bits, 62, 4, 0); // DCOMP
        set_bits(&mut bits, 66, 4, 4); // IPv4 version 4
        set_bits(&mut bits, 70, 4, 5); // IHL 5 words
        set_bits(&mut bits, 74, 8, 0xB8); // DSCP/ECN
        set_bits(&mut bits, 82, 16, 0x0040); // total length 64
        set_bits(&mut bits, 98, 16, 0x1234); // identification
        set_bits(&mut bits, 114, 3, 2); // flags
        set_bits(&mut bits, 117, 13, 0x100); // fragment offset
        set_bits(&mut bits, 130, 8, 64); // TTL
        set_bits(&mut bits, 138, 8, 17); // UDP
        set_bits(&mut bits, 146, 16, 0xABCD); // checksum
        set_bits(&mut bits, 162, 32, 0x0A000001); // 10.0.0.1
        set_bits(&mut bits, 194, 32, 0x0A000002); // 10.0.0.2
        set_bits(&mut bits, 226, 16, 1234); // UDP source port
        set_bits(&mut bits, 242, 16, 5678); // UDP destination port
        let info = decode_mac_info(&bits).expect("sndcp ipv4 mac");
        let sndcp = info.sndcp.expect("sndcp ipv4");
        assert_eq!(sndcp.pdu_name, "DATA");
        assert_eq!((sndcp.version, sndcp.ihl_bytes), (4, 20));
        assert_eq!(sndcp.ip_version, Some(4));
        assert_eq!(sndcp.ip_header_len, Some(20));
        assert_eq!(sndcp.ip_total_len, Some(64));
        assert_eq!(sndcp.ip_protocol, Some(17));
        assert_eq!(sndcp.ip_src, Some([10, 0, 0, 1]));
        assert_eq!(sndcp.ip_dst, Some([10, 0, 0, 2]));
        assert_eq!(sndcp.transport.as_deref(), Some("UDP"));
        assert_eq!(sndcp.transport_src_port, Some(1234));
        assert_eq!(sndcp.transport_dst_port, Some(5678));
        assert!(
            sndcp
                .summary
                .contains("IPv4 proto=17 10.0.0.1 -> 10.0.0.2 len=64 UDP 1234->5678")
        );

        // IPv6/UDP SNDCP payload.
        let mut v6 = vec![0u8; 500];
        set_bits(&mut v6, 0, 2, 0);
        set_bits(&mut v6, 7, 6, 56); // 56 bytes = 448-bit MAC PDU
        set_bits(&mut v6, 13, 3, 1);
        set_bits(&mut v6, 16, 24, 0x111111);
        set_bits(&mut v6, 43, 4, 2);
        set_bits(&mut v6, 47, 3, 4);
        set_bits(&mut v6, 50, 4, 5);
        set_bits(&mut v6, 54, 4, 1);
        set_bits(&mut v6, 58, 4, 0);
        set_bits(&mut v6, 62, 4, 0);
        // IPv6 header at bit 66.
        set_bits(&mut v6, 66, 4, 6); // version
        set_bits(&mut v6, 70, 8, 0); // traffic class
        set_bits(&mut v6, 78, 20, 0x12345); // flow label
        set_bits(&mut v6, 98, 16, 16); // payload length
        set_bits(&mut v6, 114, 8, 17); // next header UDP
        set_bits(&mut v6, 122, 8, 64); // hop limit
        let src_bytes: [u8; 16] = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let dst_bytes: [u8; 16] = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
        for (i, byte) in src_bytes.iter().enumerate() {
            set_bits(&mut v6, 130 + i * 8, 8, *byte as u32);
        }
        for (i, byte) in dst_bytes.iter().enumerate() {
            set_bits(&mut v6, 258 + i * 8, 8, *byte as u32);
        }
        set_bits(&mut v6, 386, 16, 4321); // UDP source port
        set_bits(&mut v6, 402, 16, 8765); // UDP destination port
        let info = decode_mac_info(&v6).expect("sndcp ipv6 mac");
        let sndcp = info.sndcp.expect("sndcp ipv6");
        assert_eq!(sndcp.ip_version, Some(6));
        assert_eq!(sndcp.ip_header_len, Some(40));
        assert_eq!(sndcp.ip_total_len, Some(56));
        assert_eq!(sndcp.ip_protocol, Some(17));
        assert_eq!(sndcp.ipv6_src, Some(src_bytes));
        assert_eq!(sndcp.ipv6_dst, Some(dst_bytes));
        assert_eq!(sndcp.transport_src_port, Some(4321));
        assert_eq!(sndcp.transport_dst_port, Some(8765));
        assert!(
            sndcp
                .summary
                .contains("IPv6 next=17 2001:db8::1 -> 2001:db8::2 len=56 UDP 4321->8765")
        );
    }

    #[test]
    fn mle_pdu_fields() {
        let mut bits = vec![0u8; 268];
        set_bits(&mut bits, 0, 2, 0); // MAC-RESOURCE
        set_bits(&mut bits, 7, 6, 12); // 96-bit MAC PDU
        set_bits(&mut bits, 13, 3, 1);
        set_bits(&mut bits, 16, 24, 0x123456);
        set_bits(&mut bits, 43, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 47, 3, 5); // MLE
        set_bits(&mut bits, 50, 3, 2); // D-NWRK BROADCAST
        set_bits(&mut bits, 53, 16, 0xABCD); // cell reselect parameters
        set_bits(&mut bits, 69, 2, 3); // cell service level
        set_bits(&mut bits, 71, 1, 0); // no optional type2
        let info = decode_mac_info(&bits).expect("mle broadcast mac");
        let mle = info.mle.expect("mle broadcast");
        assert_eq!(mle.pdu_name, "D-NWRK BROADCAST");
        assert_eq!(mle.cell_reselect_parameters, Some(0xABCD));
        assert_eq!(mle.cell_service_level, Some(3));
        assert_eq!(mle.optional_present, Some(false));
        assert!(info.summary.contains("MLE D-NWRK BROADCAST"));
        assert!(info.summary.contains("cell_reselect=0xABCD"));

        let mut newcell = vec![0u8; 268];
        set_bits(&mut newcell, 7, 6, 12);
        set_bits(&mut newcell, 13, 3, 1);
        set_bits(&mut newcell, 16, 24, 0x123456);
        set_bits(&mut newcell, 43, 4, 2);
        set_bits(&mut newcell, 47, 3, 5);
        set_bits(&mut newcell, 50, 3, 0); // D-NEW CELL
        set_bits(&mut newcell, 53, 2, 2); // channel command valid
        set_bits(&mut newcell, 55, 1, 1); // optional present
        let info = decode_mac_info(&newcell).expect("mle new cell mac");
        let mle = info.mle.expect("mle new cell");
        assert_eq!(mle.pdu_name, "D-NEW CELL");
        assert_eq!(mle.channel_command_valid, Some(2));
        assert_eq!(mle.optional_present, Some(true));

        let mut fail = vec![0u8; 268];
        set_bits(&mut fail, 7, 6, 12);
        set_bits(&mut fail, 13, 3, 1);
        set_bits(&mut fail, 16, 24, 0x123456);
        set_bits(&mut fail, 43, 4, 2);
        set_bits(&mut fail, 47, 3, 5);
        set_bits(&mut fail, 50, 3, 1); // D-PREPARE FAIL
        set_bits(&mut fail, 53, 2, 3); // fail cause
        set_bits(&mut fail, 55, 1, 0);
        let info = decode_mac_info(&fail).expect("mle prepare fail mac");
        let mle = info.mle.expect("mle prepare fail");
        assert_eq!(mle.pdu_name, "D-PREPARE FAIL");
        assert_eq!(mle.fail_cause, Some(3));
    }

    fn build_sch_hu_onair(data: &[u8; 92], scramb_init: u32) -> [u8; 168] {
        let mut type2 = [0u8; 112];
        type2[..92].copy_from_slice(data);
        let crc = crc16_bits(&type2[..92], 0xFFFF);
        set_bits(&mut type2, 92, 16, (!crc) as u32);
        let mother = conv_encode(&type2);
        let punc = puncture_2_3(&mother);
        let inter = block_interleave(168, 13, &punc);
        let mut out = [0u8; 168];
        out.copy_from_slice(&inter);
        scramb_xor(scramb_init, &mut out);
        out
    }

    fn build_uplink_sdu_payload(nsapi: u32) -> Vec<u8> {
        // BL-UDATA (4 bits) + MLE SNDCP (3 bits) + SNDCP UNITDATA
        // (4-bit PDU, NSAPI, PCOMP, DCOMP) with no IP payload.
        let mut bits = vec![0u8; 23];
        set_bits(&mut bits, 0, 4, 2); // LLC BL-UDATA
        set_bits(&mut bits, 4, 3, 4); // MLE discriminator SNDCP
        set_bits(&mut bits, 7, 4, 4); // SNDCP UNITDATA
        set_bits(&mut bits, 11, 4, nsapi);
        set_bits(&mut bits, 15, 4, 0); // PCOMP
        set_bits(&mut bits, 19, 4, 0); // DCOMP
        bits
    }

    fn build_mac_access_bits(nsapi: u32) -> [u8; 92] {
        let mut bits = [0u8; 92];
        let mut pos = 0usize;
        let put = |bits: &mut [u8], pos: &mut usize, len: usize, val: u32| {
            set_bits(bits, *pos, len, val);
            *pos += len;
        };
        put(&mut bits, &mut pos, 1, 0); // MAC-ACCESS
        put(&mut bits, &mut pos, 1, 0); // fill bits
        put(&mut bits, &mut pos, 1, 0); // encrypted
        put(&mut bits, &mut pos, 2, 0); // address type SSI
        put(&mut bits, &mut pos, 24, 0x123456);
        put(&mut bits, &mut pos, 1, 1); // optional field flag present
        put(&mut bits, &mut pos, 1, 0); // length indication follows
        put(&mut bits, &mut pos, 5, 8); // 8 octets = 64 bits
        let payload = build_uplink_sdu_payload(nsapi);
        bits[pos..pos + payload.len()].copy_from_slice(&payload);
        bits
    }

    fn build_mac_data_bits(nsapi: u32) -> [u8; 268] {
        let mut bits = [0u8; 268];
        let mut pos = 0usize;
        let put = |bits: &mut [u8], pos: &mut usize, len: usize, val: u32| {
            set_bits(bits, *pos, len, val);
            *pos += len;
        };
        put(&mut bits, &mut pos, 2, 0); // MAC-DATA
        put(&mut bits, &mut pos, 1, 0); // fill bits
        put(&mut bits, &mut pos, 1, 0); // encrypted
        put(&mut bits, &mut pos, 2, 0); // address type SSI
        put(&mut bits, &mut pos, 24, 0x654321);
        put(&mut bits, &mut pos, 1, 0); // length indication follows
        put(&mut bits, &mut pos, 6, 8); // 8 octets = 64 bits
        let payload = build_uplink_sdu_payload(nsapi);
        bits[pos..pos + payload.len()].copy_from_slice(&payload);
        bits
    }

    fn build_cb_burst(onair: &[u8; 168]) -> Vec<u8> {
        let mut burst = vec![0u8; 103 * 2];
        let mut x: u32 = 0x2468_ACE1;
        for b in burst.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = ((x >> 16) & 1) as u8;
        }
        let pre = CB_PRE_DATA_START * 2;
        burst[pre..pre + 84].copy_from_slice(&onair[..84]);
        let xs = 44 * 2;
        burst[xs..xs + 30].copy_from_slice(&X_BITS);
        let post = CB_POST_DATA_START * 2;
        burst[post..post + 84].copy_from_slice(&onair[84..]);
        burst
    }

    fn build_nub_burst(onair: &[u8; 432]) -> Vec<u8> {
        let mut burst = vec![0u8; 231 * 2];
        let mut x: u32 = 0x1357_9BDF;
        for b in burst.iter_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = ((x >> 16) & 1) as u8;
        }
        let b1 = NUB_BLOCK1_START * 2;
        burst[b1..b1 + 216].copy_from_slice(&onair[..216]);
        let ts = 110 * 2;
        burst[ts..ts + 22].copy_from_slice(&N_BITS);
        let b2 = NUB_BLOCK2_START * 2;
        burst[b2..b2 + 216].copy_from_slice(&onair[216..]);
        burst
    }

    #[test]
    fn uplink_normal_burst_decodes_mac_data() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let scr = cell_scramb_init(mcc, mnc, cc);
        let data = build_mac_data_bits(3);
        let onair = build_schf_onair(&data, scr);
        let burst = build_nub_burst(&onair);
        let samples = synth_bits(&burst, 72_000.0, 0.004, 250.0, 0.6, 0.004);
        let mut dec = TetraDecoder::new_uplink(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        assert_eq!(res.len(), 1, "decoded: {res:?}");
        let r = &res[0];
        assert_eq!(r.burst_kind, "NUB");
        assert!(r.crc_ok, "summary: {}", r.summary);
        assert!(r.block1_crc_ok);
        assert_eq!(r.block1_bits, data.to_vec());
        assert_eq!(r.l3.len(), 1, "l3 {:?}", r.l3);
        let l3 = &r.l3[0];
        assert!(l3.summary.starts_with("MAC-DATA"), "{}", l3.summary);
        assert_eq!(l3.ssi, Some(0x654321));
        assert_eq!(l3.llc_name, "BL-UDATA");
        assert_eq!(l3.mle_name, "SNDCP");
        assert_eq!(l3.sndcp.as_ref().map(|s| s.nsapi), Some(3));
        assert!(
            (r.time_s - 0.004).abs() < 2.0e-4,
            "time {} expected 0.004",
            r.time_s
        );
    }

    #[test]
    fn uplink_control_burst_decodes_sch_hu_mac_access() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let scr = cell_scramb_init(mcc, mnc, cc);
        let data = build_mac_access_bits(5);
        let onair = build_sch_hu_onair(&data, scr);
        let burst = build_cb_burst(&onair);
        let samples = synth_bits(&burst, 72_000.0, 0.005, -150.0, 0.2, 0.004);
        let mut dec = TetraDecoder::new_uplink(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        assert!(!res.iter().any(|r| r.burst_kind.starts_with("NUB")));
        let r = res
            .iter()
            .find(|r| r.burst_kind == "CB")
            .unwrap_or_else(|| panic!("no CB decoded: {res:?}"));
        assert!(r.crc_ok, "summary: {}", r.summary);
        assert!(r.block1_crc_ok);
        assert_eq!(r.block1_bits, data.to_vec());
        assert_eq!(r.l3.len(), 1, "l3 {:?}", r.l3);
        let l3 = &r.l3[0];
        assert!(l3.summary.starts_with("MAC-ACCESS"), "{}", l3.summary);
        assert_eq!(l3.ssi, Some(0x123456));
        assert_eq!(l3.llc_name, "BL-UDATA");
        assert_eq!(l3.sndcp.as_ref().map(|s| s.nsapi), Some(5));
        assert!(
            (r.time_s - 0.005).abs() < 2.0e-4,
            "time {} expected 0.005",
            r.time_s
        );
    }

    #[test]
    fn uplink_mode_ignores_downlink_normal_bursts() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let schf_data = build_mac_resource_data();
        let burst = build_normal_burst(false, mcc, mnc, cc, &pattern14(51), &schf_data, &[]);
        let samples = synth(&burst, 72_000.0, 0.004, 0.0, 0.3, 0.004);
        let mut dec = TetraDecoder::new_uplink(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        assert!(
            !res.iter().any(|r| r.burst_kind == "NDB"),
            "unexpected downlink decode: {res:?}"
        );
    }

    #[test]
    fn sndcp_u_plane_udp_tcp_icmp_payloads() {
        let mut bits = vec![0u8; 360];
        set_bits(&mut bits, 0, 2, 0);
        set_bits(&mut bits, 7, 6, 42); // 42 bytes = 336-bit MAC PDU
        set_bits(&mut bits, 13, 3, 1);
        set_bits(&mut bits, 16, 24, 0x654321);
        set_bits(&mut bits, 43, 4, 2); // BL-UDATA
        set_bits(&mut bits, 47, 3, 4); // SNDCP
        set_bits(&mut bits, 50, 4, 5);
        set_bits(&mut bits, 54, 4, 2);
        set_bits(&mut bits, 58, 4, 0);
        set_bits(&mut bits, 62, 4, 0);
        let ip = 66usize;
        set_bits(&mut bits, ip, 4, 4);
        set_bits(&mut bits, ip + 4, 4, 5);
        set_bits(&mut bits, ip + 16, 16, 33); // 20 + 8 + 5
        set_bits(&mut bits, ip + 48, 3, 2); // DF
        set_bits(&mut bits, ip + 64, 8, 64); // TTL
        set_bits(&mut bits, ip + 72, 8, 17); // UDP
        set_bits(&mut bits, ip + 80, 16, 0xABCD);
        set_bits(&mut bits, ip + 96, 32, 0x0A000001);
        set_bits(&mut bits, ip + 128, 32, 0x0A000002);
        let udp = ip + 160;
        set_bits(&mut bits, udp, 16, 1234);
        set_bits(&mut bits, udp + 16, 16, 5678);
        set_bits(&mut bits, udp + 32, 16, 13); // 8 + 5
        for (i, b) in b"HELLO".iter().enumerate() {
            set_bits(&mut bits, udp + 64 + i * 8, 8, *b as u32);
        }
        let info = decode_mac_info(&bits).expect("udp mac");
        let sndcp = info.sndcp.expect("udp sndcp");
        assert_eq!(sndcp.ip_ttl, Some(64));
        assert_eq!(sndcp.ip_flags, Some(2));
        assert_eq!(sndcp.ip_fragment_offset, Some(0));
        assert_eq!(sndcp.ip_checksum, Some(0xABCD));
        assert_eq!(sndcp.transport_header_len, Some(8));
        assert_eq!(sndcp.transport_payload_len, Some(5));
        assert_eq!(
            sndcp.transport_payload_preview.as_deref(),
            Some("\"HELLO\"")
        );
        assert!(sndcp.summary.contains("upayload=5B"));
        assert!(sndcp.summary.contains("data=\"HELLO\""));
        assert!(sndcp.summary.contains("ttl=64"));

        // TCP with a 24-byte header (options) and SYN|ACK flags.
        let mut tcp = vec![0u8; 480];
        set_bits(&mut tcp, 0, 2, 0);
        set_bits(&mut tcp, 7, 6, 57); // 456-bit MAC PDU
        set_bits(&mut tcp, 13, 3, 1);
        set_bits(&mut tcp, 16, 24, 0x654321);
        set_bits(&mut tcp, 43, 4, 2);
        set_bits(&mut tcp, 47, 3, 4);
        set_bits(&mut tcp, 50, 4, 5);
        set_bits(&mut tcp, 54, 4, 2);
        set_bits(&mut tcp, ip, 4, 4);
        set_bits(&mut tcp, ip + 4, 4, 5);
        set_bits(&mut tcp, ip + 16, 16, 48); // 20 + 24 + 4
        set_bits(&mut tcp, ip + 64, 8, 32);
        set_bits(&mut tcp, ip + 72, 8, 6); // TCP
        let t = ip + 160;
        set_bits(&mut tcp, t, 16, 4000);
        set_bits(&mut tcp, t + 16, 16, 443);
        set_bits(&mut tcp, t + 96, 4, 6); // 24-byte TCP header
        set_bits(&mut tcp, t + 104, 8, 0x12); // SYN|ACK
        for (i, b) in b"PING".iter().enumerate() {
            set_bits(&mut tcp, t + 192 + i * 8, 8, *b as u32);
        }
        let info = decode_mac_info(&tcp).expect("tcp mac");
        let sndcp = info.sndcp.expect("tcp sndcp");
        assert_eq!(sndcp.transport.as_deref(), Some("TCP"));
        assert_eq!(sndcp.transport_header_len, Some(24));
        assert_eq!(sndcp.tcp_flags, Some(0x12));
        assert_eq!(sndcp.transport_payload_len, Some(4));
        assert_eq!(sndcp.transport_payload_preview.as_deref(), Some("\"PING\""));
        assert!(sndcp.summary.contains("tcp_flags=SYN,ACK"));

        // ICMP echo request.
        let mut icmp = vec![0u8; 320];
        set_bits(&mut icmp, 0, 2, 0);
        set_bits(&mut icmp, 7, 6, 37); // 296-bit MAC PDU
        set_bits(&mut icmp, 13, 3, 1);
        set_bits(&mut icmp, 16, 24, 0x654321);
        set_bits(&mut icmp, 43, 4, 2);
        set_bits(&mut icmp, 47, 3, 4);
        set_bits(&mut icmp, 50, 4, 5);
        set_bits(&mut icmp, 54, 4, 2);
        set_bits(&mut icmp, ip, 4, 4);
        set_bits(&mut icmp, ip + 4, 4, 5);
        set_bits(&mut icmp, ip + 16, 16, 28); // 20 + 8
        set_bits(&mut icmp, ip + 64, 8, 64);
        set_bits(&mut icmp, ip + 72, 8, 1);
        let ic = ip + 160;
        set_bits(&mut icmp, ic, 8, 8); // echo request
        set_bits(&mut icmp, ic + 8, 8, 0);
        set_bits(&mut icmp, ic + 32, 8, 0x41);
        let info = decode_mac_info(&icmp).expect("icmp mac");
        let sndcp = info.sndcp.expect("icmp sndcp");
        assert_eq!(sndcp.transport.as_deref(), Some("ICMP"));
        assert_eq!(sndcp.icmp_type, Some(8));
        assert_eq!(sndcp.icmp_code, Some(0));
        assert!(sndcp.summary.contains("icmp_type=8 code=0"));
    }

    fn invert_burst_symbols(bits: &mut [u8]) {
        for pair in bits.chunks_exact_mut(2) {
            pair[0] ^= 1;
        }
    }

    #[test]
    fn uplink_inverted_polarity_bursts_decode() {
        let (mcc, mnc, cc) = (901u16, 42u16, 12u8);
        let scr = cell_scramb_init(mcc, mnc, cc);

        let data = build_mac_data_bits(7);
        let onair = build_schf_onair(&data, scr);
        let mut burst = build_nub_burst(&onair);
        invert_burst_symbols(&mut burst);
        let samples = synth_bits(&burst, 72_000.0, 0.004, 0.0, 0.5, 0.004);
        let mut dec = TetraDecoder::new_uplink(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        let r = res
            .iter()
            .find(|r| r.burst_kind == "NUB")
            .unwrap_or_else(|| panic!("no NUB decoded: {res:?}"));
        assert_eq!(r.block1_bits, data.to_vec());
        assert_eq!(r.l3[0].sndcp.as_ref().map(|s| s.nsapi), Some(7));

        let cb_data = build_mac_access_bits(6);
        let cb_onair = build_sch_hu_onair(&cb_data, scr);
        let mut cb_burst = build_cb_burst(&cb_onair);
        invert_burst_symbols(&mut cb_burst);
        let samples = synth_bits(&cb_burst, 72_000.0, 0.005, 0.0, 0.9, 0.004);
        let mut dec = TetraDecoder::new_uplink(72_000.0);
        dec.set_cell(mcc, mnc, cc);
        let res = dec.push(&samples);
        let r = res
            .iter()
            .find(|r| r.burst_kind == "CB")
            .unwrap_or_else(|| panic!("no CB decoded: {res:?}"));
        assert_eq!(r.block1_bits, cb_data.to_vec());
        assert_eq!(r.l3[0].sndcp.as_ref().map(|s| s.nsapi), Some(6));
    }

    #[test]
    fn silence_produces_no_detections() {
        let silence = vec![(0.0f32, 0.0f32); 20_000];
        let res = decode_tetra(&silence, 72_000.0);
        assert!(res.is_empty());
    }
}
