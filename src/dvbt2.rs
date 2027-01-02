//! DVB-T2 (ETSI EN 302 755) terrestrial television receiver.
//!
//! Streaming receiver for 8 MHz T2-base SISO multiplexes (32K FFT with any
//! pilot pattern; other FFT sizes are handled where practical).  The
//! pipeline is:
//!
//! ```text
//! IQ -> resampler (64/7 MHz nominal)
//!    -> P1 detection + S1/S2 decode (FFT size / GI class)
//!    -> P1 symbol / P2 CP / integer+fractional CFO
//!    -> P2 pilots -> channel estimate -> L1-pre / L1-post (BCH+LDPC)
//!    -> data symbols -> scattered/continual pilots -> equalise
//!    -> frequency/cell/time deinterleavers -> rotated demap
//!    -> LDPC (16K/64K) -> BCH -> BBFRAME descramble -> TS packets
//! ```

use std::f64::consts::TAU as TAU64;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::dab_audio::{AdtsAacDecoder, Linear48, LoasAacDecoder, Mp2Decoder, PCM_RATE};
use crate::dvbt::{
    AudioDecoderState, AudioTrack, C, DvbTAudio, DvbTAudioCodec, Fft, Resampler,
    advance_audio_pts, audio_pts_with_delay, pes_body, pes_pts_from_header,
};
use crate::dvbt2_fec::{
    LdpcRate, LdpcWorkspace, bch_correct_bits, ldpc_code, ldpc_decode, ldpc_decode_ws_abort,
};
use crate::dvbt2_tables::*;

pub const SAMPLE_RATE_8MHZ: f64 = 64_000_000.0 / 7.0;

/// Initial wall-clock budget for the LDPC/BCH stage of one T2 frame.  Healthy
/// frames finish in tens of milliseconds; bounding the worst case keeps a
/// lost or badly faded signal from stalling live audio/video for seconds per
/// frame.  The budget adapts upward when the host is under load so scheduler
/// latency is not mistaken for a decode failure.
const FEC_FRAME_BUDGET: std::time::Duration = std::time::Duration::from_millis(300);
/// Upper bound for the adaptive FEC budget under sustained CPU contention.
const FEC_FRAME_BUDGET_MAX: std::time::Duration = std::time::Duration::from_millis(2_000);
/// Consecutive budget-exhausted frames tolerated without dropping lock.
const MAX_CONSECUTIVE_TIMEOUTS: u32 = 8;
/// Primary normalised min-sum scaling (0.95 converges far faster than 1.0 on
/// most marginal 64K blocks).
const PRIMARY_LDPC_ALPHA: f32 = 0.95;
const PRIMARY_LDPC_ITERS: usize = 900;
/// Alternative scalings run in parallel (on otherwise idle workers) when the
/// primary pass has not finished quickly; different blocks converge with
/// different normalised min-sum scales.
const RETRY_LDPC_SCHEDULES: [(f32, usize); 4] =
    [(1.0, 900), (0.9, 400), (0.85, 400), (0.8, 400)];

// ---------------------------------------------------------------------------
// Mode / signalling types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum T2Fft {
    Fft1k,
    Fft2k,
    Fft4k,
    Fft8k,
    Fft16k,
    Fft32k,
}

impl T2Fft {
    pub fn nfft(self) -> usize {
        match self {
            T2Fft::Fft1k => 1024,
            T2Fft::Fft2k => 2048,
            T2Fft::Fft4k => 4096,
            T2Fft::Fft8k => 8192,
            T2Fft::Fft16k => 16384,
            T2Fft::Fft32k => 32768,
        }
    }
    pub fn ktotal(self, extended: bool) -> usize {
        match self {
            T2Fft::Fft1k => 853,
            T2Fft::Fft2k => 1705,
            T2Fft::Fft4k => 3409,
            T2Fft::Fft8k => {
                if extended {
                    6913
                } else {
                    6817
                }
            }
            T2Fft::Fft16k => {
                if extended {
                    13921
                } else {
                    13633
                }
            }
            T2Fft::Fft32k => {
                if extended {
                    27841
                } else {
                    27265
                }
            }
        }
    }
    pub fn kmax(self, extended: bool) -> usize {
        self.ktotal(extended) - 1
    }
    pub fn center(self, extended: bool) -> i32 {
        (self.kmax(extended) / 2) as i32
    }
    pub fn kext(self) -> usize {
        match self {
            T2Fft::Fft8k => 48,
            T2Fft::Fft16k => 144,
            T2Fft::Fft32k => 288,
            _ => 0,
        }
    }
    pub fn np2(self) -> usize {
        match self {
            T2Fft::Fft1k => 16,
            T2Fft::Fft2k => 8,
            T2Fft::Fft4k => 4,
            T2Fft::Fft8k => 2,
            T2Fft::Fft16k => 1,
            T2Fft::Fft32k => 1,
        }
    }
    pub fn cp2(self) -> usize {
        match self {
            T2Fft::Fft1k => 558,
            T2Fft::Fft2k => 1118,
            T2Fft::Fft4k => 2236,
            T2Fft::Fft8k => 4472,
            T2Fft::Fft16k => 8944,
            T2Fft::Fft32k => 22432,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            T2Fft::Fft1k => "1K",
            T2Fft::Fft2k => "2K",
            T2Fft::Fft4k => "4K",
            T2Fft::Fft8k => "8K",
            T2Fft::Fft16k => "16K",
            T2Fft::Fft32k => "32K",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum T2Guard {
    Gi1_128,
    Gi1_32,
    Gi1_16,
    Gi19_256,
    Gi1_8,
    Gi19_128,
    Gi1_4,
}

impl T2Guard {
    pub fn samples(self, nfft: usize) -> usize {
        match self {
            T2Guard::Gi1_128 => nfft / 128,
            T2Guard::Gi1_32 => nfft / 32,
            T2Guard::Gi1_16 => nfft / 16,
            T2Guard::Gi19_256 => nfft * 19 / 256,
            T2Guard::Gi1_8 => nfft / 8,
            T2Guard::Gi19_128 => nfft * 19 / 128,
            T2Guard::Gi1_4 => nfft / 4,
        }
    }
    pub fn from_l1(v: u32) -> Option<Self> {
        Some(match v {
            0 => T2Guard::Gi1_32,
            1 => T2Guard::Gi1_16,
            2 => T2Guard::Gi1_8,
            3 => T2Guard::Gi1_4,
            4 => T2Guard::Gi1_128,
            5 => T2Guard::Gi19_128,
            6 => T2Guard::Gi19_256,
            _ => return None,
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            T2Guard::Gi1_128 => "1/128",
            T2Guard::Gi1_32 => "1/32",
            T2Guard::Gi1_16 => "1/16",
            T2Guard::Gi19_256 => "19/256",
            T2Guard::Gi1_8 => "1/8",
            T2Guard::Gi19_128 => "19/128",
            T2Guard::Gi1_4 => "1/4",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PilotPattern {
    Pp1,
    Pp2,
    Pp3,
    Pp4,
    Pp5,
    Pp6,
    Pp7,
    Pp8,
}

impl PilotPattern {
    fn index(self) -> usize {
        match self {
            PilotPattern::Pp1 => 0,
            PilotPattern::Pp2 => 1,
            PilotPattern::Pp3 => 2,
            PilotPattern::Pp4 => 3,
            PilotPattern::Pp5 => 4,
            PilotPattern::Pp6 => 5,
            PilotPattern::Pp7 => 6,
            PilotPattern::Pp8 => 7,
        }
    }
    fn dx_dy(self) -> (usize, usize) {
        match self {
            PilotPattern::Pp1 => (3, 4),
            PilotPattern::Pp2 => (6, 2),
            PilotPattern::Pp3 => (6, 4),
            PilotPattern::Pp4 => (12, 2),
            PilotPattern::Pp5 => (12, 4),
            PilotPattern::Pp6 => (24, 2),
            PilotPattern::Pp7 => (24, 4),
            PilotPattern::Pp8 => (6, 16),
        }
    }
    fn from_l1(v: u32) -> Option<Self> {
        Some(match v {
            0 => PilotPattern::Pp1,
            1 => PilotPattern::Pp2,
            2 => PilotPattern::Pp3,
            3 => PilotPattern::Pp4,
            4 => PilotPattern::Pp5,
            5 => PilotPattern::Pp6,
            6 => PilotPattern::Pp7,
            7 => PilotPattern::Pp8,
            _ => return None,
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            PilotPattern::Pp1 => "PP1",
            PilotPattern::Pp2 => "PP2",
            PilotPattern::Pp3 => "PP3",
            PilotPattern::Pp4 => "PP4",
            PilotPattern::Pp5 => "PP5",
            PilotPattern::Pp6 => "PP6",
            PilotPattern::Pp7 => "PP7",
            PilotPattern::Pp8 => "PP8",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T2Constellation {
    Qpsk,
    Qam16,
    Qam64,
    Qam256,
}

impl T2Constellation {
    fn bits(self) -> usize {
        match self {
            T2Constellation::Qpsk => 2,
            T2Constellation::Qam16 => 4,
            T2Constellation::Qam64 => 6,
            T2Constellation::Qam256 => 8,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            T2Constellation::Qpsk => "QPSK",
            T2Constellation::Qam16 => "16-QAM",
            T2Constellation::Qam64 => "64-QAM",
            T2Constellation::Qam256 => "256-QAM",
        }
    }
    /// Number of PAM levels per I/Q axis (2, 4, 8 or 16).
    pub fn levels_per_axis(self) -> u32 {
        1 << (self.bits() / 2)
    }
    fn norm(self) -> f32 {
        match self {
            T2Constellation::Qpsk => (2.0f32).sqrt(),
            T2Constellation::Qam16 => (10.0f32).sqrt(),
            T2Constellation::Qam64 => (42.0f32).sqrt(),
            T2Constellation::Qam256 => (170.0f32).sqrt(),
        }
    }
    fn rotation_rad(self) -> f32 {
        match self {
            T2Constellation::Qpsk => 29.0f32.to_radians(),
            T2Constellation::Qam16 => 16.8f32.to_radians(),
            T2Constellation::Qam64 => 8.6f32.to_radians(),
            T2Constellation::Qam256 => (1.0f32 / 16.0).atan(),
        }
    }
    fn cells_per_block(self, nldpc: usize) -> usize {
        match self {
            T2Constellation::Qpsk => nldpc / 2,
            T2Constellation::Qam16 => nldpc / 4,
            T2Constellation::Qam64 => nldpc / 6,
            T2Constellation::Qam256 => nldpc / 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T2CodeRate {
    Rate1_4,
    Rate1_2,
    Rate3_5,
    Rate2_3,
    Rate3_4,
    Rate4_5,
    Rate5_6,
}

impl T2CodeRate {
    fn ldpc(self) -> LdpcRate {
        match self {
            T2CodeRate::Rate1_4 => LdpcRate::Rate1_4,
            T2CodeRate::Rate1_2 => LdpcRate::Rate1_2,
            T2CodeRate::Rate3_5 => LdpcRate::Rate3_5,
            T2CodeRate::Rate2_3 => LdpcRate::Rate2_3,
            T2CodeRate::Rate3_4 => LdpcRate::Rate3_4,
            T2CodeRate::Rate4_5 => LdpcRate::Rate4_5,
            T2CodeRate::Rate5_6 => LdpcRate::Rate5_6,
        }
    }
    fn qldpc(self, short: bool) -> usize {
        if short {
            match self {
                T2CodeRate::Rate1_4 => 36,
                T2CodeRate::Rate1_2 => 25,
                T2CodeRate::Rate3_5 => 18,
                T2CodeRate::Rate2_3 => 15,
                T2CodeRate::Rate3_4 => 12,
                T2CodeRate::Rate4_5 => 10,
                T2CodeRate::Rate5_6 => 8,
            }
        } else {
            match self {
                T2CodeRate::Rate1_2 => 90,
                T2CodeRate::Rate3_5 => 72,
                T2CodeRate::Rate2_3 => 60,
                T2CodeRate::Rate3_4 => 45,
                T2CodeRate::Rate4_5 => 36,
                T2CodeRate::Rate5_6 => 30,
                T2CodeRate::Rate1_4 => 36,
            }
        }
    }
    /// Kbch, Kldpc, BCH t for data FECFRAMEs.
    pub fn params(self, short: bool) -> (usize, usize, usize) {
        if short {
            let kldpc = match self {
                T2CodeRate::Rate1_4 => 3240,
                T2CodeRate::Rate1_2 => 7200,
                T2CodeRate::Rate3_5 => 9720,
                T2CodeRate::Rate2_3 => 10800,
                T2CodeRate::Rate3_4 => 11880,
                T2CodeRate::Rate4_5 => 12600,
                T2CodeRate::Rate5_6 => 13320,
            };
            let kbch = match self {
                T2CodeRate::Rate1_4 => 3072,
                T2CodeRate::Rate1_2 => 7032,
                T2CodeRate::Rate3_5 => 9552,
                T2CodeRate::Rate2_3 => 10632,
                T2CodeRate::Rate3_4 => 11712,
                T2CodeRate::Rate4_5 => 12432,
                T2CodeRate::Rate5_6 => 13152,
            };
            (kbch, kldpc, 12)
        } else {
            let (kbch, kldpc, t) = match self {
                T2CodeRate::Rate1_2 => (32208, 32400, 12),
                T2CodeRate::Rate3_5 => (38688, 38880, 12),
                T2CodeRate::Rate2_3 => (43040, 43200, 10),
                T2CodeRate::Rate3_4 => (48408, 48600, 12),
                T2CodeRate::Rate4_5 => (51648, 51840, 12),
                T2CodeRate::Rate5_6 => (53840, 54000, 10),
                T2CodeRate::Rate1_4 => (3072, 3240, 12),
            };
            (kbch, kldpc, t)
        }
    }
    fn from_plp(v: u32) -> Option<Self> {
        Some(match v {
            0 => T2CodeRate::Rate1_2,
            1 => T2CodeRate::Rate3_5,
            2 => T2CodeRate::Rate2_3,
            3 => T2CodeRate::Rate3_4,
            4 => T2CodeRate::Rate4_5,
            5 => T2CodeRate::Rate5_6,
            _ => return None,
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            T2CodeRate::Rate1_4 => "1/4",
            T2CodeRate::Rate1_2 => "1/2",
            T2CodeRate::Rate3_5 => "3/5",
            T2CodeRate::Rate2_3 => "2/3",
            T2CodeRate::Rate3_4 => "3/4",
            T2CodeRate::Rate4_5 => "4/5",
            T2CodeRate::Rate5_6 => "5/6",
        }
    }
}

// ---------------------------------------------------------------------------
// Fixed sequences / helpers
// ---------------------------------------------------------------------------

const P1_K: [u16; 384] = [
    44, 45, 47, 51, 54, 59, 62, 64, 65, 66, 70, 75, 78, 80, 81, 82, 84, 85, 87, 88, 89, 90, 94, 96,
    97, 98, 102, 107, 110, 112, 113, 114, 116, 117, 119, 120, 121, 122, 124, 125, 127, 131, 132,
    133, 135, 136, 137, 138, 142, 144, 145, 146, 148, 149, 151, 152, 153, 154, 158, 160, 161, 162,
    166, 171, 172, 173, 175, 179, 182, 187, 190, 192, 193, 194, 198, 203, 206, 208, 209, 210, 212,
    213, 215, 216, 217, 218, 222, 224, 225, 226, 230, 235, 238, 240, 241, 242, 244, 245, 247, 248,
    249, 250, 252, 253, 255, 259, 260, 261, 263, 264, 265, 266, 270, 272, 273, 274, 276, 277, 279,
    280, 281, 282, 286, 288, 289, 290, 294, 299, 300, 301, 303, 307, 310, 315, 318, 320, 321, 322,
    326, 331, 334, 336, 337, 338, 340, 341, 343, 344, 345, 346, 350, 352, 353, 354, 358, 363, 364,
    365, 367, 371, 374, 379, 382, 384, 385, 386, 390, 395, 396, 397, 399, 403, 406, 411, 412, 413,
    415, 419, 420, 421, 423, 424, 425, 426, 428, 429, 431, 435, 438, 443, 446, 448, 449, 450, 454,
    459, 462, 464, 465, 466, 468, 469, 471, 472, 473, 474, 478, 480, 481, 482, 486, 491, 494, 496,
    497, 498, 500, 501, 503, 504, 505, 506, 508, 509, 511, 515, 516, 517, 519, 520, 521, 522, 526,
    528, 529, 530, 532, 533, 535, 536, 537, 538, 542, 544, 545, 546, 550, 555, 558, 560, 561, 562,
    564, 565, 567, 568, 569, 570, 572, 573, 575, 579, 580, 581, 583, 584, 585, 586, 588, 589, 591,
    595, 598, 603, 604, 605, 607, 611, 612, 613, 615, 616, 617, 618, 622, 624, 625, 626, 628, 629,
    631, 632, 633, 634, 636, 637, 639, 643, 644, 645, 647, 648, 649, 650, 654, 656, 657, 658, 660,
    661, 663, 664, 665, 666, 670, 672, 673, 674, 678, 683, 684, 689, 692, 696, 698, 699, 701, 702,
    703, 704, 706, 707, 708, 712, 714, 715, 717, 718, 719, 720, 722, 723, 725, 726, 727, 729, 733,
    734, 735, 736, 738, 739, 740, 744, 746, 747, 748, 753, 756, 760, 762, 763, 765, 766, 767, 768,
    770, 771, 772, 776, 778, 779, 780, 785, 788, 792, 794, 795, 796, 801, 805, 806, 807, 809,
];

const PN_HEX: &str = "4DC2AF7BD8C3C9A1E76C9A090AF1C3114F07FCA2808E9462E9AD7B712D6F4AC8A59BB069CC50BF1149927E6BB1C9FC8C18BB949B30CD09DDD749E704F57B41DEC7E7B176E12C5657432B51B0B812DF0E14887E24D80C97F09374AD76270E58FE1774B2781D8D3821E393F2EA0FFD4D24DE20C05D0BA1703D10E52D61E013D837AA62D007CC2FD76D23A3E125BDE8A9A7C02A98B70251C556F6341EBDECB801AAD5D9FB8CBEA80BB619096527A8C475B3D8DB28AF8543A00EC3480DFF1E2CDA9F985B523B879007AA5D0CE58D21B18631006617F6F769EB947F924EA5161EC2C0488B63ED7993BA8EF4E552FA32FC3F1BDB19923902BCBBE5DDABB824126E08459CA6CFA0267E5294A98C632569791E60EF659AEE9518CDF08D87833690C1B79183ED127E53360CD86514859A28B5494F51AA4882419A25A2D01A5F47AA27301E79A5370CCB3E197F";

fn pn_bits() -> &'static [u8] {
    static PN: OnceLock<Vec<u8>> = OnceLock::new();
    PN.get_or_init(|| {
        let mut bits = Vec::with_capacity(PN_HEX.len() * 4);
        for c in PN_HEX.chars() {
            let v = c.to_digit(16).unwrap_or(0) as u8;
            for b in (0..4).rev() {
                bits.push((v >> b) & 1);
            }
        }
        bits
    })
}

/// Symbol-level pilot reference PRBS w with w_n = w_{n-11} ^ w_{n-9},
/// initialised with eleven 1 bits.
fn pilot_prbs(len: usize) -> &'static [u8] {
    static W: OnceLock<Vec<u8>> = OnceLock::new();
    let w = W.get_or_init(|| {
        let mut v = vec![1u8; 11];
        for m in 11..28130 + 16 {
            let b = v[m - 11] ^ v[m - 9];
            v.push(b);
        }
        v
    });
    &w[..len.min(w.len())]
}

/// P1-specific PRBS (1+x^14+x^15, init 100111001000110), output = feedback.
fn p1_prbs_bits(len: usize) -> Vec<u8> {
    let mut s = vec![1u8, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0];
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let fb = s[13] ^ s[14];
        s = [vec![fb], s[..14].to_vec()].concat();
        out.push(fb);
    }
    out
}

/// BBFRAME/L1-post descrambler PRBS (1+x^14+x^15, init 100101010000000).
fn bb_prbs_bits(len: usize) -> Vec<u8> {
    let mut s = vec![1u8, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let fb = s[13] ^ s[14];
        s = [vec![fb], s[..14].to_vec()].concat();
        out.push(fb);
    }
    out
}

fn p1_bits_from_hex(s: &str) -> Vec<u8> {
    s.bytes()
        .filter_map(|c| (c as char).to_digit(16))
        .flat_map(|v| (0..4).rev().map(move |b| ((v >> b) & 1) as u8))
        .collect()
}

fn csss1_bits(v: usize) -> Vec<u8> {
    const SEQ: [&str; 8] = [
        "124721741D482E7B",
        "47127421481D7B2E",
        "217412472E7B1D48",
        "742147127B2E481D",
        "1D482E7B12472174",
        "481D7B2E47127421",
        "2E7B1D4821741247",
        "7B2E481D74214712",
    ];
    p1_bits_from_hex(SEQ[v & 7])
}

fn csss2_bits(v: usize) -> Vec<u8> {
    const SEQ: [&str; 16] = [
        "121D4748212E747B1D1248472E217B7412E247B721D174841DED48B82EDE7B8B",
        "4748121D747B212E48471D127B742E2147B712E2748421D148B81DED7B8B2EDE",
        "212E747B121D47482E217B741D12484721D1748412E247B72EDE7B8B1DED48B8",
        "747B212E4748121D7B742E2148471D12748421D147B712E27B8B2EDE48B81DED",
        "1D1248472E217B74121D4748212E747B1DED48B82EDE7B8B12E247B721D17484",
        "48471D127B742E214748121D747B212E48B81DED7B8B2EDE47B712E2748421D1",
        "2E217B741D124847212E747B121D47482EDE7B8B1DED48B821D1748412E247B7",
        "7B742E2148471D12747B212E4748121D7B8B2EDE48B81DED748421D147B712E2",
        "12E247B721D174841DED48B82EDE7B8B121D4748212E747B1D1248472E217B74",
        "47B712E2748421D148B81DED7B8B2EDE4748121D747B212E48471D127B742E21",
        "21D1748412E247B72EDE7B8B1DED48B8212E747B121D47482E217B741D124847",
        "748421D147B712E27B8B2EDE48B81DED747B212E4748121D7B742E2148471D12",
        "1DED48B82EDE7B8B12E247B721D174841D1248472E217B74121D4748212E747B",
        "48B81DED7B8B2EDE47B712E2748421D148471D127B742E214748121D747B212E",
        "2EDE7B8B1DED48B821D1748412E247B72E217B741D124847212E747B121D4748",
        "7B8B2EDE48B81DED748421D147B712E27B742E2148471D12747B212E4748121D",
    ];
    p1_bits_from_hex(SEQ[v & 15])
}

struct P1Candidate {
    s1: u8,
    s2: u8,
    td: Vec<C>,
    /// Constant energy of `td`, hoisted out of the 13-shift matched filter.
    energy: f64,
}

fn p1_candidates() -> &'static [P1Candidate] {
    static C: OnceLock<Vec<P1Candidate>> = OnceLock::new();
    C.get_or_init(|| {
        let scr = p1_prbs_bits(384);
        let n = 1024usize;
        let fft = Fft::new(n);
        let mut out = Vec::with_capacity(128);
        for s1 in 0..8usize {
            let b1 = csss1_bits(s1);
            let t1: Vec<C> = b1
                .iter()
                .map(|&b| {
                    if b != 0 {
                        C::new(-1.0, 0.0)
                    } else {
                        C::new(1.0, 0.0)
                    }
                })
                .collect();
            for s2 in 0..16usize {
                let b2 = csss2_bits(s2);
                let b1b = csss1_bits(s1);
                let seq: Vec<u8> = b1
                    .iter()
                    .chain(b2.iter())
                    .chain(b1b.iter())
                    .copied()
                    .collect();
                let mut diff = Vec::with_capacity(384);
                let mut prev = 1i16;
                for i in 0..384 {
                    if seq[i] != 0 {
                        prev = -prev;
                    }
                    let bit = if prev < 0 { -1.0f32 } else { 1.0f32 };
                    diff.push(bit * if scr[i] != 0 { -1.0f32 } else { 1.0f32 });
                }
                let _ = &t1;
                let mut f = vec![C::default(); n];
                for (i, &k) in P1_K.iter().enumerate() {
                    let bin = ((k as i32 - 426).rem_euclid(n as i32)) as usize;
                    f[bin] = C::new(diff[i], 0.0);
                }
                fft.fft(&mut f);
                // IFFT = conj(FFT(conj)) / n; scale irrelevant.
                let td: Vec<C> = f.iter().map(|v| v.conj().scale(1.0 / n as f32)).collect();
                let energy = td.iter().map(|v| v.norm_sqr() as f64).sum();
                out.push(P1Candidate {
                    s1: s1 as u8,
                    s2: s2 as u8,
                    td,
                    energy,
                });
            }
        }
        out
    })
}

// ---------------------------------------------------------------------------
// Frequency / cell interleaver permutations
// ---------------------------------------------------------------------------

fn bit_perm_table(fft: T2Fft) -> (u8, &'static [u8], &'static [u8]) {
    // (R' bit count = Nr-1, H0 mapping of R' bit positions 0..Nr-2 -> R bit positions,
    //  H1 mapping; for 32K only H0 is used with the even/odd direction rule.)
    // Tables are given in R' bit position descending order; stored here in
    // ascending R' bit position order (index = R' bit position).
    // Tables 53(a)-(f), reordered so array index == R' bit position (LSB=0).
    const P1K_H0: [u8; 9] = [8, 7, 6, 5, 0, 1, 2, 3, 4];
    const P1K_H1: [u8; 9] = [6, 8, 7, 4, 1, 0, 5, 2, 3];
    const P2K_H0: [u8; 10] = [4, 3, 9, 6, 2, 8, 1, 5, 7, 0];
    const P2K_H1: [u8; 10] = [6, 9, 4, 8, 5, 1, 0, 7, 2, 3];
    const P4K_H0: [u8; 11] = [6, 3, 0, 9, 4, 2, 1, 8, 5, 10, 7];
    const P4K_H1: [u8; 11] = [5, 9, 1, 4, 3, 0, 8, 10, 7, 2, 6];
    const P8K_H0: [u8; 12] = [7, 1, 4, 2, 9, 6, 8, 10, 0, 3, 11, 5];
    const P8K_H1: [u8; 12] = [11, 4, 9, 3, 1, 2, 5, 0, 6, 7, 10, 8];
    const P16K_H0: [u8; 13] = [9, 7, 6, 10, 12, 5, 1, 11, 0, 2, 3, 4, 8];
    const P16K_H1: [u8; 13] = [6, 8, 10, 12, 2, 0, 4, 1, 11, 3, 5, 9, 7];
    const P32K: [u8; 14] = [7, 13, 3, 4, 9, 2, 12, 11, 1, 8, 10, 0, 5, 6];
    match fft {
        T2Fft::Fft1k => (9, &P1K_H0, &P1K_H1),
        T2Fft::Fft2k => (10, &P2K_H0, &P2K_H1),
        T2Fft::Fft4k => (11, &P4K_H0, &P4K_H1),
        T2Fft::Fft8k => (12, &P8K_H0, &P8K_H1),
        T2Fft::Fft16k => (13, &P16K_H0, &P16K_H1),
        T2Fft::Fft32k => (14, &P32K, &P32K),
    }
}

fn freq_perm(fft: T2Fft, data_len: usize, odd: bool) -> std::sync::Arc<Vec<u16>> {
    static CACHE: OnceLock<
        std::sync::Mutex<std::collections::HashMap<(T2Fft, usize, bool), std::sync::Arc<Vec<u16>>>>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(p) = map.get(&(fft, data_len, odd)) {
            return p.clone();
        }
    }
    let p = std::sync::Arc::new(freq_perm_compute(fft, data_len, odd));
    if let Ok(mut map) = cache.lock() {
        map.insert((fft, data_len, odd), p.clone());
    }
    p
}

fn freq_perm_compute(fft: T2Fft, data_len: usize, odd: bool) -> Vec<u16> {
    let (rprime_bits, h0, h1) = bit_perm_table(fft);
    let nr = rprime_bits as usize + 1;
    let mmax = 1usize << nr;
    let perm = if odd { h1 } else { h0 };
    let mut out = Vec::with_capacity(data_len);
    let mut rp = 0u32;
    for i in 0..mmax {
        if i < 2 {
            rp = 0;
        } else if i == 2 {
            rp = 1;
        } else if i > 2 {
            let fb = match nr {
                10 => ((rp >> 0) ^ (rp >> 4)) & 1,
                11 => ((rp >> 0) ^ (rp >> 3)) & 1,
                12 => ((rp >> 0) ^ (rp >> 2)) & 1,
                13 => ((rp >> 0) ^ (rp >> 1) ^ (rp >> 4) ^ (rp >> 6)) & 1,
                14 => ((rp >> 0) ^ (rp >> 1) ^ (rp >> 4) ^ (rp >> 5) ^ (rp >> 9) ^ (rp >> 11)) & 1,
                15 => ((rp >> 0) ^ (rp >> 1) ^ (rp >> 2) ^ (rp >> 12)) & 1,
                _ => 0,
            };
            rp = ((rp >> 1) & ((1u32 << (rprime_bits - 1)) - 1)) | (fb << (rprime_bits - 1));
        }
        let mut ri = 0u32;
        for j in 0..rprime_bits as usize {
            if (rp >> j) & 1 != 0 {
                // table entry j is R' bit position j from the LSB side
                let pos = perm[j] as u32;
                ri |= 1 << pos;
            }
        }
        let h = ((i as u32 & 1) << (nr - 1)) | ri;
        if (h as usize) < data_len {
            out.push(h as u16);
            if out.len() == data_len {
                break;
            }
        }
    }
    debug_assert_eq!(out.len(), data_len);
    out
}

fn cell_l0(ncells: usize) -> std::sync::Arc<Vec<u16>> {
    static CACHE: OnceLock<
        std::sync::Mutex<std::collections::HashMap<usize, std::sync::Arc<Vec<u16>>>>,
    > = OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(p) = map.get(&ncells) {
            return p.clone();
        }
    }
    let p = std::sync::Arc::new(cell_l0_compute(ncells));
    if let Ok(mut map) = cache.lock() {
        map.insert(ncells, p.clone());
    }
    p
}

fn cell_l0_compute(ncells: usize) -> Vec<u16> {
    let nd = (usize::BITS - (ncells.saturating_sub(1)).leading_zeros()) as usize;
    let nd = nd.max(11);
    let mut out = Vec::with_capacity(ncells);
    let low_bits = nd - 1;
    let low_mask = (1u32 << low_bits) - 1;
    let mut low = 0u32;
    for i in 0..(1usize << nd) {
        if i < 2 {
            low = 0;
        } else if i == 2 {
            low = 1;
        } else if i > 2 {
            let fb = match nd {
                11 => ((low >> 0) ^ (low >> 3)) & 1,
                12 => ((low >> 0) ^ (low >> 2)) & 1,
                13 => ((low >> 0) ^ (low >> 1) ^ (low >> 4) ^ (low >> 6)) & 1,
                14 => {
                    ((low >> 0) ^ (low >> 1) ^ (low >> 4) ^ (low >> 5) ^ (low >> 9) ^ (low >> 11))
                        & 1
                }
                15 => ((low >> 0) ^ (low >> 1) ^ (low >> 2) ^ (low >> 12)) & 1,
                _ => 0,
            };
            low = (low >> 1) | (fb << (low_bits - 1));
            low &= low_mask;
        }
        let val = ((i as u32 & 1) << (nd - 1)) | low;
        if (val as usize) < ncells {
            out.push(val as u16);
            if out.len() == ncells {
                break;
            }
        }
    }
    debug_assert_eq!(out.len(), ncells);
    out
}

fn cell_shift(p: usize, nd: usize, ncells: usize) -> usize {
    let mut k = 0usize;
    let mut out = 0usize;
    for r in 0..=p {
        loop {
            let mut v = 0usize;
            let mut kk = k;
            for _ in 0..nd {
                v = (v << 1) | (kk & 1);
                kk >>= 1;
            }
            k += 1;
            if v < ncells {
                if r == p {
                    out = v;
                }
                break;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CP / pilot tables for a configuration
// ---------------------------------------------------------------------------

#[allow(dead_code)]
struct PilotTables {
    fft: T2Fft,
    extended: bool,
    pp: PilotPattern,
    kmax: usize,
    center: i32,
    np2: usize,
    cp_len: usize,
    sym_len: usize,
    bin_shift: i32,
    cp_pilots: Vec<u16>,
    /// For each symbol phase l mod dy: (pilot carrier, amplitude, ref sign
    /// without frame PN) in carrier order.
    scatter_phase: Vec<Vec<(u16, f32, u8)>>,
    /// Active data carriers for each phase (no pilots, no data TR cells).
    data_phase: Vec<Vec<u16>>,
    /// P2 pilots and active carriers.
    p2_pilots: Vec<(u16, f32, u8)>,
    p2_active: Vec<u16>,
}

impl PilotTables {
    fn new(fft: T2Fft, gi: T2Guard, extended: bool, pp: PilotPattern) -> Self {
        let kmax = fft.kmax(extended);
        let center = fft.center(extended);
        let cp_len = gi.samples(fft.nfft());
        let sym_len = fft.nfft() + cp_len;
        let kext = fft.kext();
        let wlen = kmax + kext + 1;
        let w = pilot_prbs(wlen).to_vec();
        let ref_bit = |k: usize| -> u8 {
            if extended {
                w[k]
            } else {
                w[(k + kext).min(w.len() - 1)]
            }
        };
        // Continual pilots from the annex tables.
        let pp_idx = pp.index();
        let mut cp = Vec::new();
        let groups_used = match fft {
            T2Fft::Fft1k => 1,
            T2Fft::Fft2k => 2,
            T2Fft::Fft4k => 3,
            T2Fft::Fft8k => 4,
            T2Fft::Fft16k => 5,
            T2Fft::Fft32k => 6,
        };
        let kmod = match fft {
            T2Fft::Fft1k | T2Fft::Fft2k => 1632,
            T2Fft::Fft4k => 3264,
            T2Fft::Fft8k => 6528,
            T2Fft::Fft16k => 13056,
            T2Fft::Fft32k => 0,
        };
        for g in 0..groups_used {
            for &k in CP_GROUPS[g][pp_idx].iter() {
                let k = if kmod == 0 {
                    k as usize
                } else {
                    (k as usize) % kmod
                };
                if k <= kmax {
                    cp.push(k as u16);
                }
            }
        }
        if extended {
            let ext_list = match fft {
                T2Fft::Fft8k => &CP_EXT_8K[..],
                T2Fft::Fft16k => &CP_EXT_16K[..],
                T2Fft::Fft32k => &CP_EXT_32K[..],
                _ => &CP_EXT_32K[..],
            };
            if extended && matches!(fft, T2Fft::Fft8k | T2Fft::Fft16k | T2Fft::Fft32k) {
                for &k in ext_list[pp_idx].iter() {
                    if (k as usize) <= kmax {
                        cp.push(k);
                    }
                }
            }
        }
        cp.sort_unstable();
        cp.dedup();
        let (dx, dy) = pp.dx_dy();
        let mut scatter_phase = Vec::with_capacity(dy);
        let mut data_phase = Vec::with_capacity(dy);
        let kext_off = if extended { kext } else { 0 };
        for ph in 0..dy {
            let mut pilots: Vec<(u16, f32, u8)> = Vec::new();
            let mut is_pilot = vec![false; kmax + 1];
            for &k in cp.iter() {
                is_pilot[k as usize] = true;
            }
            is_pilot[0] = true;
            is_pilot[kmax] = true;
            let mut k = 0usize;
            while k <= kmax {
                let cond = if extended {
                    (k + dx * dy - kext_off % (dx * dy)) % (dx * dy)
                } else {
                    k % (dx * dy)
                };
                if cond == dx * ph {
                    is_pilot[k] = true;
                }
                k += 1;
            }
            for k in 0..=kmax {
                if is_pilot[k] {
                    let scat = (if extended {
                        (k + dx * dy - kext_off % (dx * dy)) % (dx * dy)
                    } else {
                        k % (dx * dy)
                    }) == dx * ph;
                    let amp = if scat || k == 0 || k == kmax {
                        7.0 / 3.0
                    } else {
                        8.0 / 3.0
                    };
                    pilots.push((k as u16, amp, ref_bit(k)));
                }
            }
            let data: Vec<u16> = (0..=kmax)
                .filter(|&k| !is_pilot[k])
                .map(|k| k as u16)
                .collect();
            scatter_phase.push(pilots);
            data_phase.push(data);
        }
        // P2 pilots.
        let p2_cond = |k: usize| -> bool {
            let base = if fft == T2Fft::Fft32k && !extended || (fft == T2Fft::Fft32k && extended) {
                k % 6 == 0
            } else {
                k % 3 == 0
            };
            let edge = extended
                && matches!(fft, T2Fft::Fft8k | T2Fft::Fft16k | T2Fft::Fft32k)
                && (k < kext || k > kmax - kext);
            base || edge
        };
        let ap2 = if fft == T2Fft::Fft32k {
            (37.0f32).sqrt() / 5.0
        } else {
            (31.0f32).sqrt() / 5.0
        };
        // The 32K SISO rule is special only for non-extended mode in the
        // capture; older code used k % 6 for 32K SISO regardless of carrier
        // extension.  Determine the set that yields the table's CP2 count.
        let mut p2_pilots: Vec<(u16, f32, u8)> = Vec::new();
        let mut p2_is_pilot = vec![false; kmax + 1];
        for k in 0..=kmax {
            if p2_cond(k) {
                p2_is_pilot[k] = true;
            }
        }
        for k in 0..=kmax {
            if p2_is_pilot[k] {
                p2_pilots.push((k as u16, ap2, ref_bit(k)));
            }
        }
        let tr_idx = match fft {
            T2Fft::Fft1k => 0,
            T2Fft::Fft2k => 1,
            T2Fft::Fft4k => 2,
            T2Fft::Fft8k => 3,
            T2Fft::Fft16k => 4,
            T2Fft::Fft32k => 5,
        };
        let mut is_tr = vec![false; kmax + 1];
        for &k in TR_P2[tr_idx].iter() {
            let kk = if extended && matches!(fft, T2Fft::Fft8k | T2Fft::Fft16k | T2Fft::Fft32k) {
                k as usize + kext
            } else {
                k as usize
            };
            if kk <= kmax {
                is_tr[kk] = true;
            }
        }
        let p2_active: Vec<u16> = (0..=kmax)
            .filter(|&k| !p2_is_pilot[k] && !is_tr[k])
            .map(|k| k as u16)
            .collect();
        PilotTables {
            fft,
            extended,
            pp,
            kmax,
            center,
            np2: fft.np2(),
            cp_len,
            sym_len,
            bin_shift: 0,
            cp_pilots: cp,
            scatter_phase,
            data_phase,
            p2_pilots,
            p2_active,
        }
    }

    #[inline]
    fn bin(&self, k: usize) -> usize {
        // nfft is a power of two: bitmask instead of rem_euclid (hot path).
        ((k as i32 - self.center + self.bin_shift) & (self.fft.nfft() as i32 - 1)) as usize
    }
}

// ---------------------------------------------------------------------------
// Bit helpers, CRC, PAM demappers
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    bits: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bits: &'a [u8]) -> Self {
        BitReader { bits, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<u32> {
        if self.pos + n > self.bits.len() || n > 32 {
            return None;
        }
        let mut v = 0u32;
        for i in 0..n {
            v = (v << 1) | (self.bits[self.pos + i] & 1) as u32;
        }
        self.pos += n;
        Some(v)
    }
    fn take_bool(&mut self) -> Option<bool> {
        self.take(1).map(|v| v != 0)
    }
}

pub fn crc32_mpeg2(bits: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bits {
        let top = (crc >> 31) & 1;
        crc <<= 1;
        if top ^ (b & 1) as u32 != 0 {
            crc ^= 0x04C1_1DB7;
        }
    }
    crc
}

fn crc8_dvb(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        for i in (0..8).rev() {
            let bit = (byte >> i) & 1;
            let top = (crc >> 7) & 1;
            crc <<= 1;
            if top ^ bit != 0 {
                crc ^= 0xD5;
            }
        }
    }
    crc
}

const PAM16_PAT: [[u8; 4]; 16] = [
    [1, 0, 0, 0],
    [1, 0, 0, 1],
    [1, 0, 1, 1],
    [1, 0, 1, 0],
    [1, 1, 1, 0],
    [1, 1, 1, 1],
    [1, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 1, 0, 0],
    [0, 1, 0, 1],
    [0, 1, 1, 1],
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [0, 0, 0, 0],
];

/// Soft-demap one PAM axis with 2^bits levels.  `bits` is 1..=4 (QPSK axis
/// has 1 bit).  LLRs are positive for bit 0.  Returns `bits` LLRs per sample
/// in natural bit order (MSB first, as in tables 14).
fn pam_llrs(vals: &[f32], bits: usize, scale: f32, out: &mut Vec<f32>) {
    let nlev = 1usize << bits;
    let mut levels = Vec::with_capacity(nlev);
    for i in 0..nlev {
        levels.push(((2 * i) as f32 - (nlev as f32 - 1.0)) * scale);
    }
    // Gray-like patterns from tables 14: reconstruct from level index for
    // 1..4 bits using the standard bit patterns.
    let patterns: Vec<u8> = match bits {
        1 => vec![1, 0],
        2 => vec![3, 0], // unused for QPSK (handled by caller), fallback
        3 => vec![4, 5, 7, 6, 2, 3, 1, 0], // 16QAM Gray bits [y0,y2]
        4 => vec![0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8], // placeholder
        _ => (0..nlev as u8).collect(),
    };
    // For 4-bit PAM (256-QAM) use table 14(h) directly.
    let pat: Vec<u8> = if bits == 4 {
        (0..16)
            .map(|i| {
                let p = PAM16_PAT[i];
                (p[0] << 3) | (p[1] << 2) | (p[2] << 1) | p[3]
            })
            .collect()
    } else if bits == 3 {
        // 64-QAM axis bits y0,y2,y4: pattern per level from table 14(f).
        vec![0b100, 0b101, 0b111, 0b110, 0b010, 0b011, 0b001, 0b000]
    } else if bits == 2 {
        // 16-QAM axis bits y0,y2: levels -3,-1,+1,+3.
        vec![0b10, 0b11, 0b01, 0b00]
    } else {
        vec![1, 0]
    };
    let _ = patterns;
    for &v in vals {
        let mut best = [f32::INFINITY; 16]; // indexed by pattern value
        for (li, &l) in levels.iter().enumerate() {
            let d = (v - l) * (v - l);
            let idx = pat[li] as usize;
            if d < best[idx] {
                best[idx] = d;
            }
        }
        for bit in (0..bits).rev() {
            // collect min distance among patterns with this bit 0 vs 1
            let mut d0 = f32::INFINITY;
            let mut d1 = f32::INFINITY;
            for (pi, &d) in best.iter().enumerate().take(nlev) {
                if d.is_infinite() {
                    continue;
                }
                if (pi >> bit) & 1 == 0 {
                    if d < d0 {
                        d0 = d;
                    }
                } else if d < d1 {
                    d1 = d;
                }
            }
            if d0.is_infinite() {
                d0 = 1e6;
            }
            if d1.is_infinite() {
                d1 = 1e6;
            }
            out.push(d1 - d0);
        }
    }
}

// ---------------------------------------------------------------------------
// L1-pre / L1-post decoding
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct T2PlpConfig {
    pub id: u8,
    pub plp_type: u8,
    pub payload_type: u8,
    pub group_id: u8,
    pub cod: u8,
    pub modulation: u8,
    pub rotation: bool,
    pub fec_type: u8,
    pub num_blocks_max: u16,
    pub frame_interval: u8,
    pub time_il_length: u8,
    pub time_il_type: bool,
    pub in_band_a: bool,
    pub in_band_b: bool,
    pub plp_mode: u8,
    pub static_flag: bool,
    pub static_padding_flag: bool,
}

impl T2PlpConfig {
    pub fn constellation(&self) -> Option<T2Constellation> {
        Some(match self.modulation {
            0 => T2Constellation::Qpsk,
            1 => T2Constellation::Qam16,
            2 => T2Constellation::Qam64,
            3 => T2Constellation::Qam256,
            _ => return None,
        })
    }
    pub fn code_rate(&self) -> Option<T2CodeRate> {
        T2CodeRate::from_plp(self.cod as u32)
    }
    pub fn short_fec(&self) -> bool {
        self.fec_type == 0
    }
    pub fn label(&self) -> String {
        format!(
            "PLP {} {} {} {}",
            self.id,
            self.constellation().map(|c| c.label()).unwrap_or("?"),
            self.code_rate().map(|c| c.label()).unwrap_or("?"),
            if self.short_fec() { "16K" } else { "64K" }
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct T2PlpDynamic {
    pub id: u8,
    pub start: u32,
    pub num_blocks: u16,
}

#[derive(Clone, Debug, Default)]
pub struct T2FrameDynamic {
    pub frame_idx: u8,
    pub sub_slice_interval: u32,
    pub type_2_start: u32,
    pub l1_change_counter: u8,
    pub plps: Vec<T2PlpDynamic>,
}

#[derive(Clone, Debug)]
pub struct T2Config {
    pub fft: T2Fft,
    pub guard: T2Guard,
    pub extended: bool,
    pub pilot: PilotPattern,
    pub l1_mod: u8,
    pub l1_cod: u8,
    pub l1_fec_type: u8,
    pub l1_post_size: u32,
    pub l1_post_info_size: u32,
    pub cell_id: u16,
    pub network_id: u16,
    pub t2_system_id: u16,
    pub num_t2_frames: u8,
    pub num_data_symbols: u16,
    pub l1_repetition: bool,
    pub l1_post_extension: bool,
    pub t2_version: u8,
    pub l1_post_scrambled: bool,
    pub num_rf: u8,
    pub frequencies: Vec<u64>,
    pub subslices_per_frame: u16,
    pub num_aux: u8,
    pub plps: Vec<T2PlpConfig>,
}

#[derive(Clone, Debug, Default)]
struct L1Pre {
    type_field: u8,
    bwt_ext: bool,
    s1: u8,
    s2: u8,
    l1_repetition: bool,
    guard: Option<T2Guard>,
    papr: u8,
    l1_mod: u8,
    l1_cod: u8,
    l1_fec_type: u8,
    l1_post_size: u32,
    l1_post_info_size: u32,
    pilot: Option<PilotPattern>,
    tx_id_availability: u8,
    cell_id: u16,
    network_id: u16,
    t2_system_id: u16,
    num_t2_frames: u8,
    num_data_symbols: u16,
    regen_flag: u8,
    l1_post_extension: bool,
    num_rf: u8,
    current_rf_idx: u8,
    t2_version: u8,
    l1_post_scrambled: bool,
    t2_base_lite: bool,
}

const L1_PRE_PUNCTURE: [usize; 36] = [
    27, 13, 29, 32, 5, 0, 11, 21, 33, 20, 25, 28, 18, 35, 8, 3, 9, 31, 22, 24, 7, 14, 17, 4, 2, 26,
    16, 34, 19, 10, 12, 23, 1, 6, 30, 15,
];

fn l1_pre_puncture_map() -> &'static [bool] {
    static MAP: OnceLock<Vec<bool>> = OnceLock::new();
    MAP.get_or_init(|| {
        let m = 12960usize;
        let q = 36usize;
        let npunc = 11488usize;
        let ng = npunc / 360;
        let rem = npunc % 360;
        let mut punctured = vec![false; m];
        for j in 0..ng {
            let g = L1_PRE_PUNCTURE[j];
            for t in 0..360 {
                punctured[t * q + g] = true;
            }
        }
        let g = L1_PRE_PUNCTURE[ng];
        for t in 0..rem {
            punctured[t * q + g] = true;
        }
        punctured
    })
}

fn decode_l1_pre(cells: &[C]) -> Option<(L1Pre, Vec<u8>)> {
    if cells.len() < 1840 {
        return None;
    }
    let code = ldpc_code(true, LdpcRate::Rate1_4);
    let mut ch = vec![0.0f32; 16200];
    // Received first 1840 BPSK cells: positive real => bit 0.
    for i in 0..200 {
        let v = cells[i].re;
        ch[i] = v * 50.0;
    }
    for i in 0..168 {
        let v = cells[200 + i].re;
        ch[3072 + i] = v * 50.0;
    }
    let punctured = l1_pre_puncture_map();
    let mut idx = 368usize;
    for p in 0..12960 {
        if !punctured[p] {
            if idx >= 1840 {
                return None;
            }
            ch[3240 + p] = cells[idx].re * 50.0;
            idx += 1;
        }
    }
    if idx != 1840 {
        return None;
    }
    for v in ch.iter_mut().take(3072).skip(200) {
        *v = 50.0;
    }
    let mut hard = vec![0u8; 16200];
    if !ldpc_decode(code, &ch, &mut hard, 80) {
        return None;
    }
    let mut cw: Vec<u8> = hard[0..3240].to_vec();
    if !bch_correct_bits(&mut cw, 12, true) {
        return None;
    }
    let bits = cw[0..200].to_vec();
    // CRC-32 over the first 168 bits.
    let mut exp = [0u8; 32];
    for i in 0..32 {
        exp[i] = bits[168 + i];
    }
    let calc = crc32_mpeg2(&bits[0..168]);
    let recv = exp.iter().fold(0u32, |a, &b| (a << 1) | b as u32);
    if calc != recv {
        return None;
    }
    let mut r = BitReader::new(&bits);
    let mut p = L1Pre::default();
    p.type_field = r.take(8)? as u8;
    p.bwt_ext = r.take_bool()?;
    p.s1 = r.take(3)? as u8;
    p.s2 = r.take(4)? as u8;
    p.l1_repetition = r.take_bool()?;
    let gi = r.take(3)?;
    p.guard = T2Guard::from_l1(gi);
    p.papr = r.take(4)? as u8;
    p.l1_mod = r.take(4)? as u8;
    p.l1_cod = r.take(2)? as u8;
    p.l1_fec_type = r.take(2)? as u8;
    p.l1_post_size = r.take(18)?;
    p.l1_post_info_size = r.take(18)?;
    p.pilot = PilotPattern::from_l1(r.take(4)?);
    p.tx_id_availability = r.take(8)? as u8;
    p.cell_id = r.take(16)? as u16;
    p.network_id = r.take(16)? as u16;
    p.t2_system_id = r.take(16)? as u16;
    p.num_t2_frames = r.take(8)? as u8;
    p.num_data_symbols = r.take(12)? as u16;
    p.regen_flag = r.take(3)? as u8;
    p.l1_post_extension = r.take_bool()?;
    p.num_rf = r.take(3)? as u8;
    p.current_rf_idx = r.take(3)? as u8;
    p.t2_version = r.take(4)? as u8;
    p.l1_post_scrambled = r.take_bool()?;
    p.t2_base_lite = r.take_bool()?;
    let _reserved = r.take(4)?;
    Some((p, bits))
}

fn shorten_map_l1post(modu: u8, ksig: usize) -> [bool; 7032] {
    let perm: [usize; 20] = match modu {
        2 => [
            18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 7, 3, 2, 1, 6, 5, 19, 0,
        ],
        3 => [
            18, 17, 16, 4, 15, 14, 13, 12, 3, 11, 10, 9, 2, 8, 7, 1, 6, 5, 19, 0,
        ],
        _ => [
            18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 3, 2, 7, 6, 5, 1, 19, 0,
        ],
    };
    const KBCH: usize = 7032;
    let mut padded = [false; KBCH];
    let ng = 20usize;
    let ngroup_last = 192usize;
    let group_len = |g: usize| if g == 19 { ngroup_last } else { 360 };
    if ksig <= 360 {
        let npad = ng - 1;
        for &g in perm.iter().take(npad) {
            let s = g * 360;
            for b in s..s + group_len(g) {
                padded[b] = true;
            }
        }
        let g = perm[ng - 1];
        let start = g * 360;
        let len = group_len(g);
        let extra = (360usize.saturating_sub(ksig)).min(len);
        for b in start + len - extra..start + len {
            padded[b] = true;
        }
    } else {
        let npad = (KBCH - ksig) / 360;
        for &g in perm.iter().take(npad) {
            let s = g * 360;
            for b in s..s + group_len(g) {
                padded[b] = true;
            }
        }
        if npad < ng {
            let g = perm[npad];
            let start = g * 360;
            let len = group_len(g);
            let extra = (KBCH - ksig - 360 * npad).min(len);
            for b in start + len - extra..start + len {
                padded[b] = true;
            }
        }
    }
    padded
}

fn l1post_puncture_order(modu: u8) -> &'static [usize] {
    const QPSK: [usize; 25] = [
        6, 4, 18, 9, 13, 8, 15, 20, 5, 17, 2, 24, 10, 22, 12, 3, 16, 23, 1, 14, 0, 21, 19, 7, 11,
    ];
    const QAM16: [usize; 25] = [
        6, 4, 13, 9, 18, 8, 15, 20, 5, 17, 2, 22, 24, 7, 12, 1, 16, 23, 14, 0, 21, 10, 19, 11, 3,
    ];
    const QAM64: [usize; 25] = [
        6, 15, 13, 10, 3, 17, 21, 8, 5, 19, 2, 23, 16, 24, 7, 18, 1, 12, 20, 0, 4, 14, 9, 11, 22,
    ];
    match modu {
        2 => &QAM16,
        3 => &QAM64,
        _ => &QPSK,
    }
}

/// Inverse L1-post bit interleaver (columns written, rows read).
fn l1post_deinterleave(v: &[f32], eta: usize, out: &mut [f32]) {
    let nc = match eta {
        4 => 8usize,
        6 => 12usize,
        _ => {
            out.copy_from_slice(v);
            return;
        }
    };
    let n = v.len();
    let nr = n / nc;
    for j in 0..n {
        let col = j % nc;
        let row = j / nc;
        out[col * nr + row] = v[j];
    }
}

fn demux_inverse_bits(
    cell_llrs: &[f32],
    eta: usize,
    rate: T2CodeRate,
    short: bool,
    out: &mut Vec<f32>,
) {
    out.clear();
    let emap: &[usize] = match (eta, rate) {
        (2, _) => &[0, 1],
        (4, T2CodeRate::Rate3_5) if !short => &[0, 5, 1, 2, 4, 7, 3, 6],
        (4, _) => &[7, 1, 4, 2, 5, 3, 6, 0],
        (6, T2CodeRate::Rate3_5) if !short => &[2, 7, 6, 9, 0, 3, 1, 8, 4, 11, 5, 10],
        (6, _) => &[11, 7, 3, 10, 6, 2, 9, 5, 1, 8, 4, 0],
        (8, T2CodeRate::Rate3_5) if !short => {
            &[2, 11, 3, 4, 0, 9, 1, 8, 10, 13, 7, 14, 6, 15, 5, 12]
        }
        (8, T2CodeRate::Rate2_3) if !short => {
            &[7, 2, 9, 0, 4, 6, 13, 3, 14, 10, 15, 5, 8, 12, 11, 1]
        }
        (8, _) if short => &[7, 3, 1, 5, 2, 6, 4, 0],
        (8, _) => &[15, 1, 13, 3, 8, 11, 9, 5, 10, 6, 4, 7, 12, 2, 14, 0],
        _ => &[],
    };
    let ns = emap.len();
    if eta <= 2 {
        out.extend_from_slice(&cell_llrs[..cell_llrs.len() / eta * eta]);
        return;
    }
    let cells = cell_llrs.len() / eta;
    let pairs = cells / 2;
    let total = pairs * ns;
    out.reserve(total);
    let dst = out.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    if ns == 16 && pairs > 0 && std::arch::is_x86_feature_detected!("avx2") {
        // 256-QAM: each pair is exactly 16 contiguous LLRs, so the bit
        // permutation is a 16-lane AVX2 shuffle instead of 16 scalar copies.
        unsafe {
            demux16_avx2(cell_llrs, pairs, emap, dst);
            out.set_len(total);
        }
        return;
    }
    // `b[c * eta + bit]` is just the pair's flattened 2*eta-bit cell word,
    // and ns <= 2*eta, so the map is a direct gather from each pair.
    // SAFETY: every output slot up to `total` is written before set_len.
    unsafe {
        let mut o = 0usize;
        for do_ in 0..pairs {
            let base = 2 * do_ * eta;
            for &e in emap.iter() {
                dst.add(o).write(cell_llrs[base + e]);
                o += 1;
            }
        }
        out.set_len(total);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn demux16_avx2(src: &[f32], pairs: usize, emap: &[usize], dst: *mut f32) {
    use std::arch::x86_64::*;
    let i0 = _mm256_setr_epi32(
        emap[0] as i32,
        emap[1] as i32,
        emap[2] as i32,
        emap[3] as i32,
        emap[4] as i32,
        emap[5] as i32,
        emap[6] as i32,
        emap[7] as i32,
    );
    let i1 = _mm256_setr_epi32(
        emap[8] as i32,
        emap[9] as i32,
        emap[10] as i32,
        emap[11] as i32,
        emap[12] as i32,
        emap[13] as i32,
        emap[14] as i32,
        emap[15] as i32,
    );
    let seven = _mm256_set1_epi32(7);
    let s0 = _mm256_cmpgt_epi32(i0, seven);
    let s1 = _mm256_cmpgt_epi32(i1, seven);
    let sp = src.as_ptr();
    unsafe {
        for d in 0..pairs {
            let base = d * 16;
            let v0 = _mm256_loadu_ps(sp.add(base));
            let v1 = _mm256_loadu_ps(sp.add(base + 8));
            let a0 = _mm256_permutevar8x32_ps(v0, i0);
            let b0 = _mm256_permutevar8x32_ps(v1, i0);
            let o0 = _mm256_blendv_ps(a0, b0, _mm256_castsi256_ps(s0));
            let a1 = _mm256_permutevar8x32_ps(v0, i1);
            let b1 = _mm256_permutevar8x32_ps(v1, i1);
            let o1 = _mm256_blendv_ps(a1, b1, _mm256_castsi256_ps(s1));
            _mm256_storeu_ps(dst.add(base), o0);
            _mm256_storeu_ps(dst.add(base + 8), o1);
        }
    }
}

fn l1post_demap_cells(cells: &[C], modu: u8, out_bits: &mut Vec<f32>) {
    let scale = match modu {
        0 => 1.0,
        1 => 1.0 / (2.0f32).sqrt(),
        2 => 1.0 / (10.0f32).sqrt(),
        3 => 1.0 / (42.0f32).sqrt(),
        _ => return,
    };
    match modu {
        0 => {
            // BPSK
            for c in cells {
                out_bits.push(c.re * 50.0);
            }
        }
        1 => {
            // QPSK: y0=I, y1=Q.
            let re: Vec<f32> = cells.iter().map(|c| c.re).collect();
            let im: Vec<f32> = cells.iter().map(|c| c.im).collect();
            let mut li = Vec::new();
            let mut lq = Vec::new();
            pam_llrs(&re, 1, scale, &mut li);
            pam_llrs(&im, 1, scale, &mut lq);
            for i in 0..cells.len() {
                out_bits.push(li[i]);
                out_bits.push(lq[i]);
            }
        }
        2 => {
            let re: Vec<f32> = cells.iter().map(|c| c.re).collect();
            let im: Vec<f32> = cells.iter().map(|c| c.im).collect();
            let mut li = Vec::new();
            let mut lq = Vec::new();
            pam_llrs(&re, 2, scale, &mut li);
            pam_llrs(&im, 2, scale, &mut lq);
            for i in 0..cells.len() {
                out_bits.push(li[2 * i]);
                out_bits.push(lq[2 * i]);
                out_bits.push(li[2 * i + 1]);
                out_bits.push(lq[2 * i + 1]);
            }
        }
        3 => {
            let re: Vec<f32> = cells.iter().map(|c| c.re).collect();
            let im: Vec<f32> = cells.iter().map(|c| c.im).collect();
            let mut li = Vec::new();
            let mut lq = Vec::new();
            pam_llrs(&re, 3, scale, &mut li);
            pam_llrs(&im, 3, scale, &mut lq);
            for i in 0..cells.len() {
                out_bits.push(li[3 * i]);
                out_bits.push(lq[3 * i]);
                out_bits.push(li[3 * i + 1]);
                out_bits.push(lq[3 * i + 1]);
                out_bits.push(li[3 * i + 2]);
                out_bits.push(lq[3 * i + 2]);
            }
        }
        _ => {}
    }
}

fn decode_l1_post(
    cells: &[C],
    l1pre: &L1Pre,
    fft: T2Fft,
    extended: bool,
) -> Option<(T2Config, T2FrameDynamic)> {
    let modu = l1pre.l1_mod;
    let eta = match modu {
        0 => 1usize,
        1 => 2,
        2 => 4,
        3 => 6,
        _ => return None,
    };
    if l1pre.l1_cod != 0 || l1pre.l1_fec_type != 0 {
        return None;
    }
    let np2 = fft.np2();
    let kpost_ex_pad = l1pre.l1_post_info_size as usize + 32;
    let kbch = 7032usize;
    let nblocks = (kpost_ex_pad + kbch - 1) / kbch;
    let kpost = ((kpost_ex_pad + nblocks - 1) / nblocks) * nblocks;
    let ksig = kpost / nblocks;
    let n_l1_mult = if np2 == 1 { 2 * eta } else { np2 * eta };
    let npunc_temp = (n_l1_mult.saturating_sub(1)).max((6 * (kbch - ksig)) / 5);
    let npost_temp = ksig + 168 + 9000 - npunc_temp;
    let npost = if np2 == 1 {
        ((npost_temp + 2 * eta - 1) / (2 * eta)) * 2 * eta
    } else {
        ((npost_temp + eta * np2 - 1) / (eta * np2)) * eta * np2
    };
    let npunc = npunc_temp - (npost - npost_temp);
    let nmod_per_block = npost / eta;
    if nmod_per_block * nblocks != l1pre.l1_post_size as usize {
        return None;
    }
    let total_cells = nmod_per_block * nblocks;
    if cells.len() < total_cells {
        return None;
    }
    let padded = shorten_map_l1post(modu, ksig);
    // Invert shortening: list of unpadded positions.
    let unpadded_positions: Vec<usize> = (0..kbch).filter(|&i| !padded[i]).collect();
    debug_assert_eq!(unpadded_positions.len(), ksig);
    let porder = l1post_puncture_order(modu);
    let q = 25usize;
    let m_par = 9000usize;
    let mut punctured = vec![false; m_par];
    let ng = npunc / 360;
    let rem = npunc % 360;
    for j in 0..ng {
        let g = porder[j];
        for t in 0..360 {
            punctured[t * q + g] = true;
        }
    }
    if ng < porder.len() {
        let g = porder[ng];
        for t in 0..rem {
            punctured[t * q + g] = true;
        }
    }
    let tx_parity: Vec<usize> = (0..m_par).filter(|&p| !punctured[p]).collect();
    if tx_parity.len() != npost - ksig - 168 {
        return None;
    }
    let code = ldpc_code(true, LdpcRate::Rate1_2);
    let mut all_info: Vec<u8> = Vec::with_capacity(kpost);
    for blk in 0..nblocks {
        let cslice = &cells[blk * nmod_per_block..(blk + 1) * nmod_per_block];
        let mut y = Vec::with_capacity(npost);
        // L1-ACE is only present when T2_VERSION > 0; ignored (small bias).
        l1post_demap_cells(cslice, modu, &mut y);
        let mut v = Vec::new();
        demux_inverse_bits(&y, eta, T2CodeRate::Rate1_2, true, &mut v);
        if eta == 4 || eta == 6 {
            let mut u = vec![0.0f32; npost];
            l1post_deinterleave(&v, eta, &mut u);
            v = u;
        }
        if v.len() < npost {
            return None;
        }
        if l1pre.l1_post_scrambled {
            let scr = bb_prbs_bits(ksig);
            for i in 0..ksig {
                if scr[i] != 0 {
                    v[i] = -v[i];
                }
            }
        }
        let mut ch = vec![0.0f32; 16200];
        for i in 0..ksig {
            ch[unpadded_positions[i]] = v[i];
        }
        for (i, b) in padded.iter().enumerate() {
            if *b {
                ch[i] = 50.0;
            }
        }
        for i in 0..168 {
            ch[7032 + i] = v[ksig + i];
        }
        for (i, &p) in tx_parity.iter().enumerate() {
            ch[7200 + p] = v[ksig + 168 + i];
        }
        let mut hard = vec![0u8; 16200];
        if !ldpc_decode(code, &ch, &mut hard, 60) {
            return None;
        }
        let mut cw: Vec<u8> = hard[0..7200].to_vec();
        if !bch_correct_bits(&mut cw, 12, true) {
            return None;
        }
        for &pos in unpadded_positions.iter() {
            all_info.push(cw[pos]);
        }
    }
    let info_size = l1pre.l1_post_info_size as usize;
    if all_info.len() < info_size + 32 {
        return None;
    }
    let calc = crc32_mpeg2(&all_info[0..info_size]);
    let recv = all_info[info_size..info_size + 32]
        .iter()
        .fold(0u32, |a, &b| (a << 1) | b as u32);
    if calc != recv {
        return None;
    }
    let bits = &all_info[0..info_size];
    let mut r = BitReader::new(bits);
    let subslices = r.take(15)? as u16;
    let num_plp = r.take(8)?;
    let num_aux = r.take(4)? as u8;
    let _aux_cfg = r.take(8)?;
    let mut frequencies = Vec::new();
    for _ in 0..l1pre.num_rf {
        let _rf_idx = r.take(3)?;
        let f = r.take(32)? as u64;
        frequencies.push(f);
    }
    if (l1pre.s2 & 1) != 0 {
        let _fef_type = r.take(4)?;
        let _fef_len = r.take(22)?;
        let _fef_int = r.take(8)?;
    }
    let mut plps = Vec::new();
    for _ in 0..num_plp {
        let id = r.take(8)? as u8;
        let plp_type = r.take(3)? as u8;
        let payload_type = r.take(5)? as u8;
        let _ff = r.take(1)?;
        let _first_rf = r.take(3)?;
        let _first_frame = r.take(8)?;
        let group_id = r.take(8)? as u8;
        let cod = r.take(3)? as u8;
        let modulation = r.take(3)? as u8;
        let rotation = r.take_bool()?;
        let fec_type = r.take(2)? as u8;
        let num_blocks_max = r.take(10)? as u16;
        let frame_interval = r.take(8)? as u8;
        let time_il_length = r.take(8)? as u8;
        let time_il_type = r.take_bool()?;
        let in_band_a = r.take_bool()?;
        let in_band_b = r.take_bool()?;
        let _res1 = r.take(11)?;
        let plp_mode = r.take(2)? as u8;
        let static_flag = r.take_bool()?;
        let static_padding_flag = r.take_bool()?;
        plps.push(T2PlpConfig {
            id,
            plp_type,
            payload_type,
            group_id,
            cod,
            modulation,
            rotation,
            fec_type,
            num_blocks_max,
            frame_interval,
            time_il_length,
            time_il_type,
            in_band_a,
            in_band_b,
            plp_mode,
            static_flag,
            static_padding_flag,
        });
    }
    let _fef_msb = r.take(2)?;
    let _res2 = r.take(30)?;
    for _ in 0..num_aux {
        let _aux_type = r.take(4)?;
        let _aux_priv = r.take(28)?;
    }
    // Dynamic part.
    let mut dyns = Vec::new();
    let n_dyn = if l1pre.l1_repetition { 2 } else { 1 };
    for d_i in 0..n_dyn {
        let frame_idx = r.take(8)? as u8;
        let sub_slice_interval = r.take(22)?;
        let type_2_start = r.take(22)?;
        let l1_change_counter = r.take(8)? as u8;
        let _start_rf = r.take(3)?;
        let _res1 = r.take(8)?;
        let mut dplps = Vec::new();
        for _ in 0..num_plp {
            let id = r.take(8)? as u8;
            let start = r.take(22)?;
            let num_blocks = r.take(10)? as u16;
            let _res2 = r.take(8)?;
            dplps.push(T2PlpDynamic {
                id,
                start,
                num_blocks,
            });
        }
        let _res3 = r.take(8)?;
        for _ in 0..num_aux {
            let _aux_dyn = r.take(48)?;
        }
        if d_i == 0 {
            dyns.push(T2FrameDynamic {
                frame_idx,
                sub_slice_interval,
                type_2_start,
                l1_change_counter,
                plps: dplps,
            });
        }
    }
    let dynamic = dyns.into_iter().next()?;
    let guard = l1pre.guard?;
    let pilot = l1pre.pilot?;
    let config = T2Config {
        fft,
        guard,
        extended,
        pilot,
        l1_mod: modu,
        l1_cod: l1pre.l1_cod,
        l1_fec_type: l1pre.l1_fec_type,
        l1_post_size: l1pre.l1_post_size,
        l1_post_info_size: l1pre.l1_post_info_size,
        cell_id: l1pre.cell_id,
        network_id: l1pre.network_id,
        t2_system_id: l1pre.t2_system_id,
        num_t2_frames: l1pre.num_t2_frames,
        num_data_symbols: l1pre.num_data_symbols,
        l1_repetition: l1pre.l1_repetition,
        l1_post_extension: l1pre.l1_post_extension,
        t2_version: l1pre.t2_version,
        l1_post_scrambled: l1pre.l1_post_scrambled,
        num_rf: l1pre.num_rf,
        frequencies,
        subslices_per_frame: subslices,
        num_aux,
        plps,
    };
    Some((config, dynamic))
}

// ---------------------------------------------------------------------------
// OFDM frame demodulation helpers
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn derotate_block_avx2(
    src: *const f32,
    dst: *mut f32,
    len: usize,
    mut phase: f64,
    inc: f64,
    step: (f32, f32),
    step4: (f32, f32),
) -> f64 {
    use std::arch::x86_64::*;
    let step_sin = step.1;
    let step_cos = step.0;
    let step4_sin = step4.1;
    let step4_cos = step4.0;
    let mut i = 0usize;
    while i + 4 <= len {
        let (s, c) = phase.sin_cos();
        let mut r = C::new(c as f32, s as f32);
        let mut lanes = [0.0f32; 8];
        let step_c = step_cos;
        let step_s = step_sin;
        for lane in 0..4 {
            lanes[lane * 2] = r.re;
            lanes[lane * 2 + 1] = r.im;
            let nr = r.re * step_c - r.im * step_s;
            let ni = r.re * step_s + r.im * step_c;
            r = C::new(nr, ni);
        }
        let rot4 = unsafe { _mm256_loadu_ps(lanes.as_ptr() as *const f32) };
        let step4v = _mm256_setr_ps(
            step4_cos, step4_sin, step4_cos, step4_sin, step4_cos, step4_sin, step4_cos, step4_sin,
        );
        // Process this 4-sample chunk and then advance the phasor by 4 steps
        // per lane; each lane already represents a different sample offset.
        let mut rot = rot4;
        let mut j = i;
        while j + 4 <= len.min(i + 1024) {
            unsafe {
                let sv = _mm256_loadu_ps(src.add(j * 2));
                let sr = _mm256_moveldup_ps(sv);
                let si = _mm256_movehdup_ps(sv);
                let rs = _mm256_permute_ps(rot, 0xB1);
                let t1 = _mm256_mul_ps(sr, rot);
                let t2 = _mm256_mul_ps(si, rs);
                let out = _mm256_addsub_ps(t1, t2);
                _mm256_storeu_ps(dst.add(j * 2), out);
                let rot_r = _mm256_moveldup_ps(rot);
                let rot_i = _mm256_movehdup_ps(rot);
                let rs4 = _mm256_permute_ps(step4v, 0xB1);
                let r1 = _mm256_mul_ps(rot_r, step4v);
                let r2 = _mm256_mul_ps(rot_i, rs4);
                rot = _mm256_addsub_ps(r1, r2);
            }
            j += 4;
            phase += 4.0 * inc;
            if phase >= TAU64 {
                phase -= TAU64;
            } else if phase < 0.0 {
                phase += TAU64;
            }
        }
        i = j;
        if i < len {
            // Finish the 1024-sample reset group with scalar samples.
            let (s, c) = phase.sin_cos();
            let mut rr = C::new(c as f32, s as f32);
            while i < len && (i & 1023) != 0 {
                unsafe {
                    let re = *src.add(i * 2);
                    let im = *src.add(i * 2 + 1);
                    *dst.add(i * 2) = re * rr.re - im * rr.im;
                    *dst.add(i * 2 + 1) = re * rr.im + im * rr.re;
                }
                rr = rr.mul(C::new(step_cos, step_sin));
                i += 1;
                phase += inc;
                if phase >= TAU64 {
                    phase -= TAU64;
                } else if phase < 0.0 {
                    phase += TAU64;
                }
            }
        }
    }
    phase
}

/// Pool of derotated FFT symbol buffers reused across frames.  A 32K FFT
/// symbol is 256 KB; allocating ~60 of them per frame otherwise churns
/// hundreds of MB through the allocator and page faults.
static FFT_BUF_POOL: std::sync::Mutex<Vec<Vec<C>>> = std::sync::Mutex::new(Vec::new());

fn take_fft_buf(nfft: usize) -> Vec<C> {
    if let Ok(mut pool) = FFT_BUF_POOL.lock() {
        if let Some(pos) = pool.iter().position(|v| v.len() == nfft) {
            return pool.swap_remove(pos);
        }
    }
    vec![C::default(); nfft]
}

fn derotate_fft(
    samples: &[C],
    off: usize,
    nfft: usize,
    start_abs: i64,
    tot_subcarrier: f64,
    fft: &Fft,
) -> Vec<C> {
    // Every sample of `buf` is overwritten before use, so a pooled buffer
    // needs no zero-initialisation.
    let mut buf = take_fft_buf(nfft);
    let inc = -TAU64 * tot_subcarrier / nfft as f64;
    let mut phase = (-TAU64 * tot_subcarrier * (start_abs as f64) / nfft as f64).rem_euclid(TAU64);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            let step = (inc.cos() as f32, inc.sin() as f32);
            let step4 = ((4.0 * inc).cos() as f32, (4.0 * inc).sin() as f32);
            unsafe {
                derotate_block_avx2(
                    samples[off..].as_ptr() as *const f32,
                    buf.as_mut_ptr() as *mut f32,
                    nfft,
                    phase,
                    inc,
                    step,
                    step4,
                );
            }
            fft.fft(&mut buf);
            return buf;
        }
    }
    let step_cos = inc.cos() as f32;
    let step_sin = inc.sin() as f32;
    let mut rot = C::new(1.0, 0.0);
    for i in 0..nfft {
        if i & 1023 == 0 {
            let (s, c) = phase.sin_cos();
            rot = C::new(c as f32, s as f32);
        }
        let v = samples[off + i].mul(rot);
        buf[i] = v;
        rot = rot.mul(C::new(step_cos, step_sin));
        phase += inc;
        if phase >= TAU64 {
            phase -= TAU64;
        } else if phase < 0.0 {
            phase += TAU64;
        }
    }
    fft.fft(&mut buf);
    buf
}

/// Cached pilot tables: building them traverses ~28k carriers for each of
/// several symbol phases and was previously repeated twice every frame.
fn pilot_tables(
    fft: T2Fft,
    gi: T2Guard,
    extended: bool,
    pp: PilotPattern,
    bin_shift: i32,
) -> std::sync::Arc<PilotTables> {
    thread_local! {
        static CACHE: std::cell::RefCell<
            std::collections::HashMap<
                (T2Fft, T2Guard, bool, PilotPattern, i32),
                std::sync::Arc<PilotTables>,
            >,
        > = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key = (fft, gi, extended, pp, bin_shift);
    CACHE.with(|cache| {
        let existing = cache.borrow().get(&key).cloned();
        if let Some(tables) = existing {
            return tables;
        }
        let mut tables = PilotTables::new(fft, gi, extended, pp);
        tables.bin_shift = bin_shift;
        let tables = std::sync::Arc::new(tables);
        cache.borrow_mut().insert(key, tables.clone());
        tables
    })
}

fn pilot_h(
    f: &[C],
    tables: &PilotTables,
    pilots: &[(u16, f32, u8)],
    pn: u8,
    ks: &mut Vec<usize>,
    hreal: &mut Vec<f32>,
    himag: &mut Vec<f32>,
) {
    ks.clear();
    hreal.clear();
    himag.clear();
    for &(k, amp, rb) in pilots {
        let r = rb ^ pn;
        let sign = if r != 0 { -1.0f32 } else { 1.0f32 };
        let v = f[tables.bin(k as usize)].scale(1.0 / (amp * sign));
        ks.push(k as usize);
        hreal.push(v.re);
        himag.push(v.im);
    }
}

fn equalise_carriers(
    f: &[C],
    tables: &PilotTables,
    ks: &[usize],
    hreal: &[f32],
    himag: &[f32],
    active: &[u16],
    out: &mut Vec<C>,
) {
    out.clear();
    out.reserve(active.len());
    if ks.is_empty() {
        out.resize(active.len(), C::default());
        return;
    }
    let n = ks.len();
    let mut p = 0usize;
    for &ak_u in active {
        let ak = ak_u as usize;
        while p + 1 < n && ks[p + 1] < ak {
            p += 1;
        }
        let (re, im) = if ak <= ks[0] {
            (hreal[0], himag[0])
        } else if ak >= ks[n - 1] {
            (hreal[n - 1], himag[n - 1])
        } else {
            let k0 = ks[p];
            let k1 = ks[p + 1];
            let t = if k1 > k0 {
                (ak - k0) as f32 / (k1 - k0) as f32
            } else {
                0.0
            };
            (
                hreal[p] + (hreal[p + 1] - hreal[p]) * t,
                himag[p] + (himag[p + 1] - himag[p]) * t,
            )
        };
        let h = C::new(re, im);
        let v = f[tables.bin(ak)];
        out.push(v.div(h));
    }
}

/// Precompute, for each active data carrier of a symbol phase, its FFT bin
/// and the channel-grid interpolation `(p0, p1, t)` from the frame's pooled
/// pilot grid.  The grid is fixed across all data symbols of the frame, so
/// rebuilding these per symbol wastes a large carry scan on every carrier.
/// Precomputed equaliser tap for one active carrier and symbol phase.  The
/// channel estimate is frame-wide, so the interpolation and reciprocal are
/// identical for every data symbol of that phase and are computed once here
/// instead of per symbol.
#[derive(Clone, Copy, Default)]
struct EqTap {
    bin: u16,
    /// Conjugated channel estimate: `(h.re, -h.im)`.
    hre: f32,
    him: f32,
    inv: f32,
    zero: bool,
}

fn build_eq_table(
    tables: &PilotTables,
    ks: &[usize],
    hreal: &[f32],
    himag: &[f32],
    active: &[u16],
) -> Vec<EqTap> {
    let n = ks.len();
    let mut out = Vec::with_capacity(active.len());
    let mut p = 0usize;
    for &ak_u in active {
        let ak = ak_u as usize;
        let bin = tables.bin(ak) as u16;
        if n == 0 || hreal.is_empty() {
            out.push(EqTap {
                bin,
                zero: true,
                ..Default::default()
            });
            continue;
        }
        let (re, im) = if ak <= ks[0] {
            (hreal[0], himag[0])
        } else if ak >= ks[n - 1] {
            (hreal[n - 1], himag[n - 1])
        } else {
            while p + 1 < n && ks[p + 1] < ak {
                p += 1;
            }
            let k0 = ks[p];
            let k1 = ks[p + 1];
            let t = if k1 > k0 {
                (ak - k0) as f32 / (k1 - k0) as f32
            } else {
                0.0
            };
            (
                hreal[p] + (hreal[p + 1] - hreal[p]) * t,
                himag[p] + (himag[p + 1] - himag[p]) * t,
            )
        };
        let d = re * re + im * im;
        out.push(if d > 1e-20 {
            EqTap {
                bin,
                hre: re,
                him: -im,
                inv: 1.0 / d,
                zero: false,
            }
        } else {
            EqTap {
                bin,
                zero: true,
                ..Default::default()
            }
        });
    }
    out
}

fn equalise_carriers_interp(f: &[C], taps: &[EqTap], out: &mut Vec<C>) {
    out.clear();
    out.reserve(taps.len());
    let dst = out.as_mut_ptr();
    for (i, tap) in taps.iter().enumerate() {
        let value = if tap.zero {
            C::default()
        } else {
            let z = f[tap.bin as usize];
            // Same operation order as `z.div(h)`: multiply by `h.conj()`,
            // then scale by `1 / |h|^2`; the reciprocal is hoisted out of
            // the loop.
            let re = (z.re * tap.hre - z.im * tap.him) * tap.inv;
            let im = (z.re * tap.him + z.im * tap.hre) * tap.inv;
            C::new(re, im)
        };
        // SAFETY: every slot up to `taps.len()` is written before set_len.
        unsafe { dst.add(i).write(value) };
    }
    unsafe { out.set_len(taps.len()) };
}

fn inv_freq_interleave(a: &[C], perm: &[u16], fft: T2Fft, odd: bool, out: &mut Vec<C>) {
    let n = a.len();
    out.clear();
    out.reserve(n);
    let dst = out.as_mut_ptr();
    // SAFETY: both branches write every one of the `n` slots exactly once
    // (the permutation is a bijection) before set_len.
    unsafe {
        if fft == T2Fft::Fft32k && !odd {
            // 32K even symbols: a[H(p)] = x[p].
            for p in 0..n {
                dst.add(p).write(a[perm[p] as usize]);
            }
        } else {
            // Odd symbols (all FFT sizes) and even symbols of other FFT
            // sizes: a[p] = x[H(p)].
            for p in 0..n {
                dst.add(perm[p] as usize).write(a[p]);
            }
        }
        out.set_len(n);
    }
}

struct PamTable {
    lmin: f32,
    inv_step: f32,
    data: Vec<[f32; 4]>,
}

impl PamTable {
    fn new(bits: usize, scale: f32) -> Self {
        let nlev = 1usize << bits;
        let pats: Vec<u8> = match bits {
            1 => vec![1, 0],
            2 => vec![0b10, 0b11, 0b01, 0b00],
            3 => vec![0b100, 0b101, 0b111, 0b110, 0b010, 0b011, 0b001, 0b000],
            4 => vec![8, 9, 11, 10, 14, 15, 13, 12, 4, 5, 7, 6, 2, 3, 1, 0],
            _ => (0..nlev as u8).collect(),
        };
        let mut levels = Vec::with_capacity(nlev);
        for i in 0..nlev {
            levels.push((2 * i) as f32 - (nlev as f32 - 1.0));
        }
        let max_level = (nlev as f32 - 1.0) + 6.0;
        let lmin = -max_level;
        let lmax = max_level;
        let step = 1.0f32 / 32.0;
        let inv_step = 1.0 / step;
        let n = ((lmax - lmin) * inv_step).ceil() as usize + 2;
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            let u = lmin + i as f32 * step;
            let mut row = [0.0f32; 4];
            for (bit, slot) in row.iter_mut().enumerate().take(bits) {
                let mask = 1u8 << (bits - 1 - bit);
                let mut d0 = f32::INFINITY;
                let mut d1 = f32::INFINITY;
                for (li, &lvl) in levels.iter().enumerate() {
                    let d = (u - lvl) * (u - lvl);
                    if pats[li] & mask == 0 {
                        if d < d0 {
                            d0 = d;
                        }
                    } else if d < d1 {
                        d1 = d;
                    }
                }
                *slot = (d1 - d0) * scale;
            }
            data.push(row);
        }
        PamTable {
            lmin,
            inv_step,
            data,
        }
    }

    #[inline]
    fn lookup(&self, v: f32) -> &[f32; 4] {
        let x = (v - self.lmin) * self.inv_step;
        // Positive values round half away from zero with `+0.5` then
        // truncation; anything <= 0 (or NaN) clamps to index 0.  This avoids
        // a libm `roundf` call for every cell axis on the hot path.
        let idx = if x > 0.0 {
            ((x + 0.5) as usize).min(self.data.len() - 1)
        } else {
            0
        };
        &self.data[idx]
    }
}

fn pam_table(bits: usize) -> &'static PamTable {
    static T1: OnceLock<PamTable> = OnceLock::new();
    static T2: OnceLock<PamTable> = OnceLock::new();
    static T3: OnceLock<PamTable> = OnceLock::new();
    static T4: OnceLock<PamTable> = OnceLock::new();
    // The demapper scales every PAM LLR by 1/norm^2, which is fixed per
    // constellation width (16/64/256-QAM for 2/3/4 bits per axis).
    let scale = match bits {
        2 => 1.0 / 10.0,
        3 => 1.0 / 42.0,
        4 => 1.0 / 170.0,
        _ => 1.0,
    };
    match bits {
        1 => T1.get_or_init(|| PamTable::new(1, scale)),
        2 => T2.get_or_init(|| PamTable::new(2, scale)),
        3 => T3.get_or_init(|| PamTable::new(3, scale)),
        _ => T4.get_or_init(|| PamTable::new(4, scale)),
    }
}

fn demap_data_cells(cells: &[C], constellation: T2Constellation, out: &mut Vec<f32>) {
    out.clear();
    let bits = constellation.bits();
    out.reserve(cells.len() * bits);
    if constellation == T2Constellation::Qpsk {
        let s = 4.0 / constellation.norm();
        let dst = out.as_mut_ptr();
        // SAFETY: two LLRs are written for every input cell before set_len.
        unsafe {
            for (i, c) in cells.iter().enumerate() {
                dst.add(i * 2).write(c.re * s);
                dst.add(i * 2 + 1).write(c.im * s);
            }
            out.set_len(cells.len() * 2);
        }
        return;
    }
    let per_axis = bits / 2;
    let table = pam_table(per_axis);
    let norm = constellation.norm();
    // Write through a raw pointer without zero-initialising: 256-QAM emits
    // eight LLRs per cell across millions of cells per second and every
    // slot is assigned before set_len.
    let total = cells.len() * bits;
    let dst = out.as_mut_ptr();
    if per_axis == 4 {
        // 256-QAM is the common DVB-T2 broadcast mode: keep the loop free
        // of the per-cell axis-width dispatch.
        unsafe {
            for (i, c) in cells.iter().enumerate() {
                let li = table.lookup(c.re * norm);
                let lq = table.lookup(c.im * norm);
                let o = i * 8;
                *dst.add(o) = li[0];
                *dst.add(o + 1) = lq[0];
                *dst.add(o + 2) = li[1];
                *dst.add(o + 3) = lq[1];
                *dst.add(o + 4) = li[2];
                *dst.add(o + 5) = lq[2];
                *dst.add(o + 6) = li[3];
                *dst.add(o + 7) = lq[3];
            }
            out.set_len(total);
        }
        return;
    }
    let mut o = 0usize;
    unsafe {
        for c in cells {
            let li = table.lookup(c.re * norm);
            let lq = table.lookup(c.im * norm);
            match per_axis {
                2 => {
                    *dst.add(o) = li[0];
                    *dst.add(o + 1) = lq[0];
                    *dst.add(o + 2) = li[1];
                    *dst.add(o + 3) = lq[1];
                    o += 4;
                }
                3 => {
                    *dst.add(o) = li[0];
                    *dst.add(o + 1) = lq[0];
                    *dst.add(o + 2) = li[1];
                    *dst.add(o + 3) = lq[1];
                    *dst.add(o + 4) = li[2];
                    *dst.add(o + 5) = lq[2];
                    o += 6;
                }
                _ => {
                    for b in 0..per_axis {
                        *dst.add(o) = li[b];
                        *dst.add(o + 1) = lq[b];
                        o += 2;
                    }
                }
            }
        }
        debug_assert_eq!(o, total);
        out.set_len(total);
    }
}

fn twist_params(constellation: T2Constellation, short: bool) -> (&'static [usize], usize) {
    match (constellation, short) {
        (T2Constellation::Qam16, false) => (&[0, 0, 2, 4, 4, 5, 7, 7], 8),
        (T2Constellation::Qam16, true) => (&[0, 0, 0, 1, 7, 20, 20, 21], 8),
        (T2Constellation::Qam64, false) => (&[0, 0, 2, 2, 3, 4, 4, 5, 5, 7, 8, 9], 12),
        (T2Constellation::Qam64, true) => (&[0, 0, 0, 2, 2, 2, 3, 3, 3, 6, 7, 7], 12),
        (T2Constellation::Qam256, false) => (
            &[0, 2, 2, 2, 2, 3, 7, 15, 16, 20, 22, 22, 27, 27, 28, 32],
            16,
        ),
        (T2Constellation::Qam256, true) => (&[0, 0, 0, 1, 7, 20, 20, 21], 8),
        _ => (&[], 1),
    }
}

fn deinterleave_ldpc_bits(
    v: &[f32],
    constellation: T2Constellation,
    short: bool,
    rate: T2CodeRate,
    nldpc: usize,
    out: &mut Vec<f32>,
    u: &mut Vec<f32>,
) {
    let q = rate.qldpc(short);
    let kldpc = nldpc - (nldpc * 0); // replaced below
    let _ = kldpc;
    // Systematic length Kldpc.
    let k = match (short, rate) {
        (false, T2CodeRate::Rate1_2) => 32400,
        (false, T2CodeRate::Rate3_5) => 38880,
        (false, T2CodeRate::Rate2_3) => 43200,
        (false, T2CodeRate::Rate3_4) => 48600,
        (false, T2CodeRate::Rate4_5) => 51840,
        (false, T2CodeRate::Rate5_6) => 54000,
        (false, T2CodeRate::Rate1_4) => 3240,
        (true, T2CodeRate::Rate1_4) => 3240,
        (true, T2CodeRate::Rate1_2) => 7200,
        (true, T2CodeRate::Rate3_5) => 9720,
        (true, T2CodeRate::Rate2_3) => 10800,
        (true, T2CodeRate::Rate3_4) => 11880,
        (true, T2CodeRate::Rate4_5) => 12600,
        (true, T2CodeRate::Rate5_6) => 13320,
    };
    if constellation == T2Constellation::Qpsk {
        out.clear();
        out.extend_from_slice(v);
        return;
    }
    let (twist, nc) = twist_params(constellation, short);
    if twist.is_empty() {
        out.clear();
        out.extend_from_slice(v);
        return;
    }
    let nr = nldpc / nc;
    u.clear();
    u.reserve(nldpc);
    let up = u.as_mut_ptr();
    // SAFETY: the twist loops cover every one of the `nldpc` slots exactly
    // once before set_len.
    unsafe {
        // Nested loops avoid a runtime integer division/modulo for each of
        // the 64,800 bits (this runs once per LDPC codeword).
        for (c, &shift) in twist.iter().enumerate() {
            let u_base = c * nr;
            let mut r = shift % nr;
            for s in 0..nr {
                up.add(u_base + s).write(v[r * nc + c]);
                r += 1;
                if r == nr {
                    r = 0;
                }
            }
        }
        u.set_len(nldpc);
    }
    out.clear();
    out.reserve(nldpc);
    let op = out.as_mut_ptr();
    // SAFETY: systematic part [0, k) is copied and the parity loop fills
    // [k, nldpc) completely before set_len.
    unsafe {
        std::ptr::copy_nonoverlapping(up, op, k);
        let parity = nldpc - k;
        let rows = parity.div_ceil(q);
        for s in 0..rows {
            let p_base = k + s * q;
            let u_idx = k + s;
            let count = q.min(nldpc - p_base);
            for t in 0..count {
                op.add(p_base + t).write(*up.add(u_idx + 360 * t));
            }
        }
        out.set_len(nldpc);
    }
}

struct DecodeScratch {
    ws: LdpcWorkspace,
    hard: Vec<u8>,
}

/// Pool of LDPC workspaces reused across frames.  A 64800-bit code's
/// workspace is around 1 MB; allocating and freeing that per worker per
/// frame otherwise hits mmap/munmap and page faults repeatedly.
static LDPC_POOL: std::sync::Mutex<Vec<LdpcWorkspace>> = std::sync::Mutex::new(Vec::new());

fn take_ldpc_workspace(code: &crate::dvbt2_fec::LdpcCode) -> LdpcWorkspace {
    if let Ok(mut pool) = LDPC_POOL.lock() {
        if let Some(pos) = pool.iter().position(|ws| ws.matches(code)) {
            return pool.swap_remove(pos);
        }
    }
    LdpcWorkspace::new(code)
}

/// Returns its workspace to [`LDPC_POOL`] on drop, including early returns
/// from a worker closure.
struct PooledScratch {
    scratch: DecodeScratch,
}

impl PooledScratch {
    fn empty() -> Self {
        Self {
            scratch: DecodeScratch {
                ws: LdpcWorkspace::empty(),
                hard: Vec::new(),
            },
        }
    }
}

fn return_ldpc_workspace(ws: LdpcWorkspace) {
    if ws.is_empty() {
        return;
    }
    if let Ok(mut pool) = LDPC_POOL.lock() {
        if pool.len() < 32 {
            pool.push(ws);
        }
    }
}

impl Drop for PooledScratch {
    fn drop(&mut self) {
        let ws = std::mem::replace(&mut self.scratch.ws, LdpcWorkspace::empty());
        return_ldpc_workspace(ws);
    }
}

enum BlockOutcome {
    /// FEC + BCH succeeded and produced the descrambled BBFRAME bytes.
    Decoded(Vec<u8>),
    /// This attempt did not converge (iteration cap, deadline or abort);
    /// another schedule may still decode the block.
    Retry,
    /// Structurally invalid input (never retryable).
    Failed,
}

fn decode_bb_from_lam(
    lam: &[f32],
    code: &crate::dvbt2_fec::LdpcCode,
    short: bool,
    kbch: usize,
    kldpc: usize,
    bch_t: usize,
    scr: &[u8],
    scratch: &mut DecodeScratch,
    alpha: f32,
    max_iter: usize,
    deadline: Option<std::time::Instant>,
    abort: Option<&AtomicBool>,
) -> BlockOutcome {
    let nldpc = lam.len();
    // `hard` has one byte per codeword bit and both LDPC and BCH overwrite
    // it completely, so it only needs resizing when the code size changes.
    if scratch.hard.len() != nldpc {
        scratch.hard.resize(nldpc, 0);
    }
    let ok = ldpc_decode_ws_abort(
        code,
        lam,
        &mut scratch.hard,
        max_iter,
        alpha,
        &mut scratch.ws,
        deadline,
        abort,
    );
    if !ok {
        return BlockOutcome::Retry;
    }
    if !bch_correct_bits(&mut scratch.hard[..kldpc], bch_t, short) {
        return BlockOutcome::Retry;
    }
    let mut bb: Vec<u8> = Vec::with_capacity(kbch);
    let dst = bb.as_mut_ptr();
    // SAFETY: every one of the `kbch` bytes is written before set_len.
    unsafe {
        for i in 0..kbch {
            dst.add(i).write(scratch.hard[i] ^ scr[i]);
        }
        bb.set_len(kbch);
    }
    BlockOutcome::Decoded(bb)
}

/// Decode one PLP from its frame cells.  Supports common/type-1 PLPs with
/// PI=1 (one interleaving frame per T2-frame); returns TS packets.
#[derive(Clone)]
struct Slice {
    plp: T2PlpConfig,
    dynp: T2PlpDynamic,
    start: usize,
    end: usize,
}

/// One interleaving unit (a PLP interleaving-frame segment) whose blocks are
/// decoded in the shared worker pool for the whole DVB-T2 frame.
struct DecodeUnit {
    constellation: T2Constellation,
    rate: T2CodeRate,
    short: bool,
    kbch: usize,
    kldpc: usize,
    bch_t: usize,
    nldpc: usize,
    ncells: usize,
    code: &'static crate::dvbt2_fec::LdpcCode,
    rotation: bool,
    rot_angle: f32,
    cell_off: usize,
    ncol: usize,
    nr: usize,
    shifts: Vec<usize>,
    l0: std::sync::Arc<Vec<u16>>,
    scr: Vec<u8>,
    nfec: usize,
}

/// Per-worker scratch vectors, kept across frames.  The LLR/bit buffers are
/// a few hundred KB each and would otherwise be freshly mmap'd and page-
/// faulted for all eight workers every frame.
struct WorkerBuffers {
    d: Vec<C>,
    gq: Vec<C>,
    f: Vec<C>,
    y: Vec<f32>,
    v: Vec<f32>,
    lam: Vec<f32>,
    u_scratch: Vec<f32>,
}

impl WorkerBuffers {
    fn new() -> Self {
        Self {
            d: Vec::new(),
            gq: Vec::new(),
            f: Vec::new(),
            y: Vec::new(),
            v: Vec::new(),
            lam: Vec::new(),
            u_scratch: Vec::new(),
        }
    }
}

static WORKER_POOL: std::sync::Mutex<Vec<WorkerBuffers>> = std::sync::Mutex::new(Vec::new());

struct PooledBuffers(Option<WorkerBuffers>);

impl PooledBuffers {
    fn take() -> Self {
        let bufs = WORKER_POOL
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .unwrap_or_else(WorkerBuffers::new);
        PooledBuffers(Some(bufs))
    }
}

impl std::ops::Deref for PooledBuffers {
    type Target = WorkerBuffers;
    fn deref(&self) -> &WorkerBuffers {
        self.0.as_ref().expect("buffers present until drop")
    }
}

impl std::ops::DerefMut for PooledBuffers {
    fn deref_mut(&mut self) -> &mut WorkerBuffers {
        self.0.as_mut().expect("buffers present until drop")
    }
}

impl Drop for PooledBuffers {
    fn drop(&mut self) {
        if let Some(bufs) = self.0.take() {
            if let Ok(mut pool) = WORKER_POOL.lock() {
                if pool.len() < 16 {
                    pool.push(bufs);
                }
            }
        }
    }
}

struct WorkerScratch {
    bufs: PooledBuffers,
    scratch: PooledScratch,
}

impl std::ops::Deref for WorkerScratch {
    type Target = WorkerBuffers;
    fn deref(&self) -> &WorkerBuffers {
        &self.bufs
    }
}

impl std::ops::DerefMut for WorkerScratch {
    fn deref_mut(&mut self) -> &mut WorkerBuffers {
        &mut self.bufs
    }
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            bufs: PooledBuffers::take(),
            scratch: PooledScratch::empty(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_unit_block(
    u: &DecodeUnit,
    cells: &[C],
    r: usize,
    w: &mut WorkerScratch,
    alpha: f32,
    max_iter: usize,
    deadline: Option<std::time::Instant>,
    abort: Option<&AtomicBool>,
) -> BlockOutcome {
    if deadline.is_some_and(|d| std::time::Instant::now() >= d)
        || abort.is_some_and(|a| a.load(Ordering::Relaxed))
    {
        return BlockOutcome::Retry;
    }
    let ncells = u.ncells;
    let b = &mut *w.bufs;
    let scratch = &mut w.scratch.scratch;
    let out = &cells[u.cell_off..u.cell_off + u.nfec * ncells];
    if b.d.len() != ncells {
        b.d.clear();
        b.d.resize(ncells, C::default());
    }
    // Transpose this block's five frequency-interleaver columns locally.
    let col_base = 5 * r;
    for row in 0..u.nr {
        let src = row * u.ncol + col_base;
        for col in 0..5 {
            b.d[col * u.nr + row] = out[src + col];
        }
    }
    let l0 = &u.l0;
    let shift = u.shifts[r];
    if b.gq.len() != ncells {
        b.gq.clear();
        b.gq.resize(ncells, C::default());
    }
    {
        let d = &b.d;
        for q in 0..ncells {
            let mut l = l0[q] as usize + shift;
            if l >= ncells {
                l -= ncells;
            }
            b.gq[q] = d[l];
        }
    }
    if u.rotation {
        if b.f.len() != ncells {
            b.f.clear();
            b.f.resize(ncells, C::default());
        }
        // The rotation angle is constant for the whole PLP; hoist its
        // sin/cos out of the per-cell loop.
        let (s, cc) = (-u.rot_angle).sin_cos();
        for q in 0..ncells {
            let nxt = if q + 1 == ncells {
                b.gq[0]
            } else {
                b.gq[q + 1]
            };
            let fp = C::new(b.gq[q].re, nxt.im);
            b.f[q] = C::new(fp.re * cc - fp.im * s, fp.re * s + fp.im * cc);
        }
        demap_data_cells(&b.f, u.constellation, &mut b.y);
    } else {
        demap_data_cells(&b.gq, u.constellation, &mut b.y);
    }
    demux_inverse_bits(&b.y, u.constellation.bits(), u.rate, u.short, &mut b.v);
    deinterleave_ldpc_bits(
        &b.v,
        u.constellation,
        u.short,
        u.rate,
        u.nldpc,
        &mut b.lam,
        &mut b.u_scratch,
    );
    if b.lam.len() < u.nldpc {
        return BlockOutcome::Failed;
    }
    if !scratch.ws.matches(u.code) {
        let old = std::mem::replace(&mut scratch.ws, take_ldpc_workspace(u.code));
        return_ldpc_workspace(old);
    }
    decode_bb_from_lam(
        &b.lam[..u.nldpc],
        u.code,
        u.short,
        u.kbch,
        u.kldpc,
        u.bch_t,
        &u.scr,
        scratch,
        alpha,
        max_iter,
        deadline,
        abort,
    )
}

/// Physical CPU cores, used to leave headroom for the live DSP, UI and audio
/// threads while a DVB-T2 frame is being decoded.  Falls back to the logical
/// count when topology information is unavailable.
fn physical_cpu_count() -> usize {
    use std::sync::OnceLock;
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        #[cfg(target_os = "linux")]
        {
            let mut seen = std::collections::HashSet::new();
            if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    let Some(num) = name.strip_prefix("cpu") else {
                        continue;
                    };
                    if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
                        continue;
                    }
                    let topo = format!("/sys/devices/system/cpu/{name}/topology");
                    let pkg = std::fs::read_to_string(format!("{topo}/physical_package_id"));
                    let core = std::fs::read_to_string(format!("{topo}/core_id"));
                    if let (Ok(pkg), Ok(core)) = (pkg, core) {
                        seen.insert((pkg.trim().to_owned(), core.trim().to_owned()));
                    }
                }
            }
            if !seen.is_empty() {
                return seen.len().min(logical);
            }
        }
        logical
    })
}

/// Worker count for a frame-wide parallel decode stage.  Reserve roughly a
/// quarter of the physical cores (at least one) for the DSP thread, audio,
/// video and UI so a DVB-T2 frame burst does not freeze the live application.
/// Capped at 8 because decode is already many times faster than real time.
fn frame_worker_threads(total: usize) -> usize {
    let cores = physical_cpu_count().max(1);
    let reserve = (cores / 4).max(1);
    cores.saturating_sub(reserve).clamp(1, 8).min(total.max(1))
}

/// Decode all PLPs of a frame in one parallel worker pool.  Previously each
/// PLP spawned its own thread scope; a frame with several PLPs (the 674 MHz
/// capture has three) paid repeated thread creation and left workers idle at
/// the tail of each PLP.  Here all FEC blocks across all PLPs are split
/// evenly across one set of workers, while TS reassembly still runs in the
/// original slice/block order.
/// Nearest ideal PAM level on a T2 integer grid with `levels` per axis.
fn nearest_grid_level_t2(value: f32, levels: u32) -> f32 {
    let max = levels.saturating_sub(1) as f32;
    let index = ((value + max) * 0.5).round().clamp(0.0, max);
    2.0 * index - max
}

/// Sample equalised cells of one interleaving block in integer PAM grid
/// units for the live constellation/MER view.  Mirrors the transpose,
/// frequency de-interleave and constellation rotation in
/// `decode_unit_block` without running the FEC decoder.
fn sample_unit_constellation(
    u: &DecodeUnit,
    cells: &[C],
    r: usize,
    max_points: usize,
) -> Vec<(f32, f32)> {
    let ncells = u.ncells;
    if max_points == 0 || r >= u.shifts.len() || u.cell_off + u.nfec * ncells > cells.len() {
        return Vec::new();
    }
    let out = &cells[u.cell_off..u.cell_off + u.nfec * ncells];
    let mut d = vec![C::default(); ncells];
    let col_base = 5 * r;
    for row in 0..u.nr {
        let src = row * u.ncol + col_base;
        for col in 0..5 {
            d[col * u.nr + row] = out[src + col];
        }
    }
    let mut gq = vec![C::default(); ncells];
    let shift = u.shifts[r];
    for q in 0..ncells {
        let mut l = u.l0[q] as usize + shift;
        if l >= ncells {
            l -= ncells;
        }
        gq[q] = d[l];
    }
    let norm = u.constellation.norm();
    let rot = if u.rotation {
        Some((-u.rot_angle).sin_cos())
    } else {
        None
    };
    let stride = (ncells / max_points.max(1)).max(1);
    let mut points = Vec::with_capacity(max_points);
    let mut q = 0usize;
    while q < ncells && points.len() < max_points {
        let c = if let Some((s, cc)) = rot {
            let next = if q + 1 == ncells { gq[0] } else { gq[q + 1] };
            let fp = C::new(gq[q].re, next.im);
            C::new(fp.re * cc - fp.im * s, fp.re * s + fp.im * cc)
        } else {
            gq[q]
        };
        points.push((c.re * norm, c.im * norm));
        q += stride;
    }
    points
}

fn decode_plps_batch(
    slices: &[Slice],
    cells: &[C],
    ts_states: &mut std::collections::HashMap<u8, TsStreamState>,
    deadline: Option<std::time::Instant>,
) -> Option<(Vec<[u8; 188]>, Option<(T2Constellation, Vec<(f32, f32)>)>)> {
    let mut units: Vec<DecodeUnit> = Vec::new();
    let mut slice_units: Vec<(usize, usize, usize)> = Vec::with_capacity(slices.len());
    for (si, slice) in slices.iter().enumerate() {
        let plp = &slice.plp;
        let dynp = &slice.dynp;
        let constellation = plp.constellation()?;
        let rate = plp.code_rate()?;
        let short = plp.short_fec();
        let (kbch, kldpc, bch_t) = rate.params(short);
        let nldpc = if short { 16200 } else { 64800 };
        let ncells = constellation.cells_per_block(nldpc);
        let nblocks = dynp.num_blocks as usize;
        if nblocks == 0 {
            return None;
        }
        let nti = if plp.time_il_type {
            1usize
        } else if plp.time_il_length == 0 || plp.time_il_length == 1 {
            1
        } else {
            plp.time_il_length as usize
        };
        if plp.time_il_type {
            return None;
        }
        let total_cells = nblocks * ncells;
        if slice.start + total_cells > cells.len() {
            return None;
        }
        let code = ldpc_code(short, rate.ldpc());
        let nd = ((usize::BITS - (ncells.saturating_sub(1)).leading_zeros()) as usize).max(11);
        let rot_angle = if plp.rotation {
            constellation.rotation_rad()
        } else {
            0.0
        };
        let scr = bb_prbs_bits(kbch);
        let unit_start = units.len();
        let mut cell_off = slice.start;
        for s in 0..nti {
            let base = nblocks / nti;
            let rem = nblocks % nti;
            let nfec = if s < nti - rem { base } else { base + 1 };
            if nfec == 0 {
                continue;
            }
            let ti_len = nfec * ncells;
            let out_off = cell_off;
            cell_off += ti_len;
            let nr = ncells / 5;
            let ncol = 5 * nfec;
            let shifts: Vec<usize> = (0..nfec).map(|r| cell_shift(r, nd, ncells)).collect();
            units.push(DecodeUnit {
                constellation,
                rate,
                short,
                kbch,
                kldpc,
                bch_t,
                nldpc,
                ncells,
                code,
                rotation: plp.rotation,
                rot_angle,
                cell_off: out_off,
                ncol,
                nr,
                shifts,
                l0: cell_l0(ncells),
                scr: scr.clone(),
                nfec,
            });
        }
        slice_units.push((si, unit_start, units.len()));
    }

    let mut offsets = Vec::with_capacity(units.len() + 1);
    offsets.push(0usize);
    for u in &units {
        let next = offsets.last().copied().unwrap_or(0) + u.nfec;
        offsets.push(next);
    }
    let total = *offsets.last().unwrap_or(&0);
    let mut results: Vec<Option<Vec<u8>>> = Vec::with_capacity(total);
    results.resize_with(total, || None);
    if total > 0 {
        let nthreads = frame_worker_threads(total);
        // Every block gets a primary attempt, followed by alternative
        // schedules.  Workers sharing an already-solved block skip it via
        // `done`; a slow block's alternative schedules therefore run
        // concurrently on otherwise idle workers and the first to converge
        // wins (the abort flag stops the others within one iteration).
        let done: Vec<AtomicBool> = (0..total).map(|_| AtomicBool::new(false)).collect();
        let total_tasks = total * (1 + RETRY_LDPC_SCHEDULES.len());
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let shared = std::sync::Mutex::new(results);
        std::thread::scope(|scope| {
            for _ in 0..nthreads.max(1) {
                scope.spawn(|| {
                    let mut w = WorkerScratch::new();
                    loop {
                        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                            break;
                        }
                        let task = next_task.fetch_add(1, Ordering::Relaxed);
                        if task >= total_tasks {
                            break;
                        }
                        let (global, alpha, max_iter) = if task < total {
                            (task, PRIMARY_LDPC_ALPHA, PRIMARY_LDPC_ITERS)
                        } else {
                            let r = task - total;
                            let (alpha, iters) = RETRY_LDPC_SCHEDULES[r / total];
                            (r % total, alpha, iters)
                        };
                        if done[global].load(Ordering::Relaxed) {
                            continue;
                        }
                        let ui = offsets.partition_point(|&o| o <= global) - 1;
                        let outcome = decode_unit_block(
                            &units[ui],
                            cells,
                            global - offsets[ui],
                            &mut w,
                            alpha,
                            max_iter,
                            deadline,
                            Some(&done[global]),
                        );
                        if let BlockOutcome::Decoded(bb) = outcome {
                            let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                            if !done[global].load(Ordering::Relaxed) {
                                guard[global] = Some(bb);
                                done[global].store(true, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
        results = shared.into_inner().unwrap_or_else(|e| e.into_inner());
    }

    let mut packets = Vec::new();
    for &(si, u0, u1) in &slice_units {
        let plp = &slices[si].plp;
        // The user-packet bitstream is continuous across BBFRAMEs and across
        // T2 frames: a TS packet can straddle both boundaries.  Keep each
        // PLP's partial-packet bits in persistent state so the tail of one
        // T2 frame joins the head of the next (a fresh state per frame used
        // to drop one packet at every frame boundary).
        let ts_stream = ts_states.entry(plp.id).or_default();
        let mut out_packets: Vec<[u8; 188]> = Vec::new();
        for ui in u0..u1 {
            let nfec = units[ui].nfec;
            for r in 0..nfec {
                let opt = results[offsets[ui] + r].take();
                match opt {
                    Some(bb) => {
                        if !ts_stream.feed_bbframe(&bb, plp.payload_type, &mut out_packets) {
                            ts_stream.invalidate();
                            return None;
                        }
                    }
                    None => ts_stream.invalidate(),
                }
            }
        }
        packets.extend(out_packets);
    }
    // Sample the dominant PLP (most cells) so a mux whose PLPs use different
    // constellations still shows the main data PLP rather than an arbitrary
    // first one.
    let dominant_slice = slices
        .iter()
        .enumerate()
        .max_by_key(|(_, s)| s.end.saturating_sub(s.start))
        .map(|(i, _)| i);
    let constellation = dominant_slice
        .and_then(|si| {
            let (_, unit_start, _) = slice_units.iter().find(|(s, _, _)| *s == si)?;
            units.get(*unit_start)
        })
        .map(|u| (u.constellation, sample_unit_constellation(u, cells, 0, 256)))
        .filter(|(_, points)| !points.is_empty());
    Some((packets, constellation))
}

#[derive(Default)]
struct TsStreamState {
    pending_bits: Vec<u8>,
    started: bool,
}

const fn reverse8(mut x: u8) -> u8 {
    let mut r = 0u8;
    let mut i = 0;
    while i < 8 {
        r = (r << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    r
}

const fn make_bitrev() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = reverse8(i as u8);
        i += 1;
    }
    t
}

static BITREV: [u8; 256] = make_bitrev();

/// Pack MSB-first 0/1 bit bytes into packed bytes (up to `out.len()` bytes).
fn pack_bits_msb(bits: &[u8], out: &mut [u8]) {
    let n = out.len();
    let mut bi = 0usize;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let ones = _mm_set1_epi8(1);
        let mut pos = 0usize;
        while bi + 2 <= n && pos + 16 <= bits.len() {
            let v = _mm_loadu_si128(bits.as_ptr().add(pos) as *const __m128i);
            let eq = _mm_cmpeq_epi8(_mm_and_si128(v, ones), ones);
            let mask = _mm_movemask_epi8(eq) as u16;
            out[bi] = BITREV[(mask & 0xFF) as usize];
            out[bi + 1] = BITREV[(mask >> 8) as usize];
            bi += 2;
            pos += 16;
        }
        while bi < n && pos + 8 <= bits.len() {
            let mut v = 0u8;
            for b in 0..8 {
                v = (v << 1) | (bits[pos + b] & 1);
            }
            out[bi] = v;
            bi += 1;
            pos += 8;
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut pos = 0usize;
        while bi < n && pos + 8 <= bits.len() {
            let mut v = 0u8;
            for b in 0..8 {
                v = (v << 1) | (bits[pos + b] & 1);
            }
            out[bi] = v;
            bi += 1;
            pos += 8;
        }
    }
}

impl TsStreamState {
    fn invalidate(&mut self) {
        self.pending_bits.clear();
        self.started = false;
    }

    fn feed_bbframe(&mut self, bb: &[u8], payload_type: u8, out: &mut Vec<[u8; 188]>) -> bool {
        if bb.len() < 80 {
            return false;
        }
        let mode = {
            let mut hdr = [0u8; 9];
            for i in 0..9 {
                let mut v = 0u8;
                for b in 0..8 {
                    v = (v << 1) | (bb[i * 8 + b] & 1);
                }
                hdr[i] = v;
            }
            let last = bb[72..80].iter().fold(0u8, |a, &b| (a << 1) | (b & 1));
            crc8_dvb(&hdr) ^ last
        };
        // Header fields.
        let get_byte = |off: usize| -> u8 {
            bb[off * 8..off * 8 + 8]
                .iter()
                .fold(0u8, |a, &b| (a << 1) | (b & 1))
        };
        let mtype = get_byte(0);
        let payload_is_ts = ((mtype >> 6) & 3) == 3;
        if !payload_is_ts && payload_type != 3 {
            return true; // non-TS streams are not emitted as transport packets
        }
        let dfl = ((get_byte(4) as usize) << 8) | get_byte(5) as usize;
        let syncd = ((get_byte(7) as usize) << 8) | get_byte(8) as usize;
        if 80 + dfl > bb.len() {
            return false;
        }
        let data = &bb[80..80 + dfl];
        let npd = (mtype >> 2) & 1 != 0;
        let issyi = (mtype >> 3) & 1 != 0;
        if mode != 0 && mode != 1 {
            return false;
        }
        if mode == 1 {
            // High Efficiency Mode: 187-byte packets (sync byte removed),
            // optional DNP byte after each packet when NPD is active.
            let upl_bits = 187 * 8 + if npd { 8 } else { 0 };
            if syncd > data.len() {
                return false;
            }
            if !self.started {
                // Drop the tail of the preceding packet; align to SYNCD.
                self.pending_bits.clear();
                self.started = true;
                self.pending_bits.extend_from_slice(&data[syncd..]);
            } else {
                self.pending_bits.extend_from_slice(data);
            }
            self.drain_packets(upl_bits, npd, out);
        } else {
            // Normal Mode: sync byte stored in header, optional CRC-8 after
            // each UP (SYNCD points to the CRC-8 preceding the first UP).
            let upl = ((get_byte(2) as usize) << 8) | get_byte(3) as usize;
            let sync = get_byte(6);
            if upl == 0 || syncd > data.len() {
                return false;
            }
            if !self.started {
                self.pending_bits.clear();
                self.started = true;
                self.pending_bits.extend_from_slice(&data[syncd..]);
            } else {
                self.pending_bits.extend_from_slice(data);
            }
            self.drain_packets_nm(upl, sync, out);
            let _ = issyi;
        }
        true
    }

    fn bits_to_packet(bits: &[u8], sync_prepend: Option<u8>) -> [u8; 188] {
        let mut pkt = [0u8; 188];
        let start = if let Some(s) = sync_prepend {
            pkt[0] = s;
            1usize
        } else {
            0usize
        };
        let nbytes = (bits.len() / 8).min(188 - start);
        pack_bits_msb(&bits[..nbytes * 8], &mut pkt[start..start + nbytes]);
        pkt
    }

    fn drain_packets(&mut self, upl_bits: usize, npd: bool, out: &mut Vec<[u8; 188]>) {
        // Track a read offset and shift the buffer once at the end instead
        // of moving the remaining BBFRAME tail on every packet.
        let mut start = 0usize;
        loop {
            let avail = self.pending_bits.len() - start;
            let payload_bits = 187 * 8;
            if avail < upl_bits || avail < payload_bits {
                break;
            }
            let pkt =
                Self::bits_to_packet(&self.pending_bits[start..start + payload_bits], Some(0x47));
            let adv = if npd {
                let mut dnp = 0u8;
                for b in 0..8 {
                    dnp = (dnp << 1) | self.pending_bits[start + payload_bits + b];
                }
                out.push(pkt);
                for _ in 0..dnp {
                    let mut null = [0u8; 188];
                    null[0] = 0x47;
                    null[1] = 0x1F;
                    null[2] = 0xFF;
                    null[3] = 0x10;
                    out.push(null);
                }
                upl_bits
            } else {
                out.push(pkt);
                upl_bits
            };
            if avail < adv {
                break;
            }
            start += adv;
        }
        if start > 0 {
            self.pending_bits.drain(0..start);
        }
    }

    fn drain_packets_nm(&mut self, upl_bits: usize, sync: u8, out: &mut Vec<[u8; 188]>) {
        let mut base = 0usize;
        while self.pending_bits.len() - base >= upl_bits {
            // NM transmitted UP: [CRC-8 of previous UP] [original UP] [ISSY/DNP]
            let idx = base + 8;
            let mut pkt = [0u8; 188];
            let have_sync = sync != 0;
            let nbytes = if have_sync { 187 } else { 188 };
            if idx + nbytes * 8 > self.pending_bits.len() {
                break;
            }
            let start = if have_sync {
                pkt[0] = sync;
                1usize
            } else {
                0usize
            };
            pack_bits_msb(
                &self.pending_bits[idx..idx + nbytes * 8],
                &mut pkt[start..start + nbytes],
            );
            out.push(pkt);
            base += upl_bits;
        }
        if base > 0 {
            self.pending_bits.drain(0..base);
        }
    }
}

// ---------------------------------------------------------------------------
// P1 acquisition / decoding
// ---------------------------------------------------------------------------

/// 1024-step phasor table for the P1 C-A correlation; avoids sin/cos per
/// sample during acquisition and per-frame P1 location search.
fn p1_phasors() -> &'static [C; 1024] {
    static PHASORS: OnceLock<[C; 1024]> = OnceLock::new();
    PHASORS.get_or_init(|| {
        std::array::from_fn(|i| {
            let ang = TAU64 * i as f64 / 1024.0;
            C::new(ang.cos() as f32, ang.sin() as f32)
        })
    })
}

fn find_p1(samples: &[C], base_abs: i64) -> Option<usize> {
    const LAG: usize = 542;
    const W: usize = 542;
    if samples.len() < LAG + W + 16 {
        return None;
    }
    let ylen = samples.len() - LAG;
    let mut pref = Vec::with_capacity(ylen + 1);
    pref.push(C::default());
    let mut acc = C::default();
    let mut p_avg = 0.0f64;
    for n in 0..samples.len() {
        p_avg += samples[n].norm_sqr() as f64;
        if n < ylen {
            let v = samples[n + LAG].mul(samples[n].conj());
            let idx = ((base_abs + n as i64) & 1023) as usize;
            let rot = p1_phasors()[idx];
            acc = acc.add(v.mul(rot));
            pref.push(acc);
        }
    }
    p_avg /= samples.len() as f64;
    if p_avg <= 0.0 {
        return None;
    }
    let norm = 1.0 / (W as f64 * p_avg);
    let mut best = (0.0f64, 0usize);
    for s in 0..=(ylen - W) {
        let sum = pref[s + W].sub(pref[s]);
        let m = sum.norm() as f64 * norm;
        if m > best.0 {
            best = (m, s);
        }
    }
    if best.0 > 0.20 { Some(best.1) } else { None }
}

fn decode_p1(samples: &[C], p1_off: usize) -> Option<(u8, u8)> {
    // The A part starts 542 samples after the P1 start (C is 542 samples).
    // Normalised matched filter against the 128 CSSS/PRBS candidates.
    let mut best = (0.0f32, 0u8, 0u8);
    for delta in -6isize..=6 {
        let off_i = p1_off as isize + 542 + delta;
        if off_i < 0 {
            continue;
        }
        let off = off_i as usize;
        if off + 1024 > samples.len() {
            continue;
        }
        let mut en = 0.0f64;
        for j in 0..1024 {
            en += samples[off + j].norm_sqr() as f64;
        }
        if en <= 0.0 {
            continue;
        }
        for cand in p1_candidates() {
            let mut acc_re = 0.0f64;
            let mut acc_im = 0.0f64;
            for j in 0..1024 {
                let a = cand.td[j];
                let b = samples[off + j];
                acc_re += (a.re * b.re + a.im * b.im) as f64;
                acc_im += (a.re * b.im - a.im * b.re) as f64;
            }
            let an = cand.energy;
            if an <= 0.0 {
                continue;
            }
            let m = ((acc_re * acc_re + acc_im * acc_im).sqrt() / (en * an).sqrt()) as f32;
            if m > best.0 {
                best = (m, cand.s1, cand.s2);
            }
        }
    }
    if best.0 > 0.08 {
        Some((best.1, best.2))
    } else {
        None
    }
}

fn s2_candidates(s2: u8) -> Option<(T2Fft, Vec<T2Guard>)> {
    let f1 = (s2 >> 1) & 7;
    let all = vec![
        T2Guard::Gi1_128,
        T2Guard::Gi1_32,
        T2Guard::Gi1_16,
        T2Guard::Gi19_256,
        T2Guard::Gi1_8,
        T2Guard::Gi19_128,
        T2Guard::Gi1_4,
    ];
    Some(match f1 {
        0 => (T2Fft::Fft2k, all),
        1 => (
            T2Fft::Fft8k,
            vec![
                T2Guard::Gi1_32,
                T2Guard::Gi1_16,
                T2Guard::Gi1_8,
                T2Guard::Gi1_4,
            ],
        ),
        2 => (T2Fft::Fft4k, all),
        3 => (T2Fft::Fft1k, all),
        4 => (T2Fft::Fft16k, all),
        5 => (
            T2Fft::Fft32k,
            vec![T2Guard::Gi1_32, T2Guard::Gi1_16, T2Guard::Gi1_8],
        ),
        6 => (
            T2Fft::Fft8k,
            vec![T2Guard::Gi1_128, T2Guard::Gi19_256, T2Guard::Gi19_128],
        ),
        7 => (
            T2Fft::Fft32k,
            vec![T2Guard::Gi1_128, T2Guard::Gi19_256, T2Guard::Gi19_128],
        ),
        _ => return None,
    })
}

fn detect_p2_timing(
    samples: &[C],
    p2_pred: usize,
    nfft: usize,
    gis: &[T2Guard],
) -> Option<(T2Guard, usize, f64)> {
    let mut best: Option<(f32, T2Guard, usize, f64)> = None;
    for &gi in gis {
        let cp = gi.samples(nfft);
        if cp == 0 {
            continue;
        }
        for delta in -20isize..=20 {
            let s_i = p2_pred as isize + delta;
            if s_i < 0 {
                continue;
            }
            let s = s_i as usize;
            if s + cp + nfft > samples.len() {
                continue;
            }
            let mut corr = C::default();
            let mut ea = 0.0f32;
            let mut eb = 0.0f32;
            for i in 0..cp {
                let a = samples[s + i];
                let b = samples[s + nfft + i];
                corr = corr.add(a.conj().mul(b));
                ea += a.norm_sqr();
                eb += b.norm_sqr();
            }
            let denom = (ea * eb).sqrt();
            if denom <= 0.0 {
                continue;
            }
            let m = corr.norm() / denom;
            if best.as_ref().is_none_or(|b| m > b.0) {
                let frac = corr.arg() as f64 / TAU64;
                best = Some((m, gi, s, frac));
            }
        }
    }
    best.filter(|b| b.0 > 0.25).map(|b| (b.1, b.2, b.3))
}

fn search_int_shift(
    samples: &[C],
    p2_use: usize,
    base_abs: i64,
    fft: T2Fft,
    frac: f64,
    fft_engine: &Fft,
) -> Option<(bool, i32)> {
    let nfft = fft.nfft();
    let f = derotate_fft(
        samples,
        p2_use,
        nfft,
        base_abs + p2_use as i64,
        frac,
        fft_engine,
    );
    let kext = fft.kext();
    let wlen = fft.kmax(true) + kext + 2;
    let w = pilot_prbs(wlen).to_vec();
    let pn0 = pn_bits().first().copied().unwrap_or(0);
    let mut best = (0.0f32, false, 0i32);
    for &extended in &[false, true] {
        if !extended && kext == 0 {
            // both modes identical; still test once below
        }
        let kmax = fft.kmax(extended);
        let center = fft.center(extended);
        let ke = fft.kext();
        // Use the regular P2 pilot lattice (every `step` carriers).  The
        // extra extended-mode edge pilots are not needed to identify the
        // integer shift; extended mode is confirmed by L1-pre later.
        let mut pilots: Vec<(usize, f32)> = Vec::new();
        let step = if fft == T2Fft::Fft32k { 6 } else { 3 };
        for k in (0..=kmax).step_by(step) {
            let rb = if extended {
                w[k]
            } else {
                w[(k + ke).min(w.len() - 1)]
            } ^ pn0;
            let sign = if rb != 0 { -1.0 } else { 1.0 };
            pilots.push((k, sign));
        }
        for s in -8i32..=8 {
            // Adjacent-pilot differential correlation removes the unknown
            // channel frequency response phase.  Coherently summing raw
            // pilot symbols only works on a very flat channel: a delay-spread
            // or multipath response can cancel the sum and falsely reject a
            // perfectly good frame (seen as occasional 674 MHz frame errors).
            // H(k) is smooth over one pilot spacing, so
            // sum(F[k] conj(F[k+step])) stays coherent regardless of phase
            // slope while still peaking only at the correct integer shift and
            // pilot-scrambling hypothesis.
            let mut corr = C::default();
            let mut energy = 0.0f32;
            let mut prev: Option<C> = None;
            for &(k, sign) in pilots.iter() {
                let b = ((k as i32 - center + s) & (nfft as i32 - 1)) as usize;
                let v = f[b].scale(sign);
                if let Some(p) = prev {
                    corr = corr.add(p.mul(v.conj()));
                    energy += p.norm() * v.norm();
                }
                prev = Some(v);
            }
            if energy <= 0.0 {
                continue;
            }
            let score = corr.norm() / energy;
            if score > best.0 {
                best = (score, extended, s);
            }
        }
    }
    if best.0 > 0.10 {
        Some((best.1, best.2))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Frame demodulation
// ---------------------------------------------------------------------------

#[allow(dead_code)]
struct DecodedFrame {
    config: T2Config,
    dynamic: T2FrameDynamic,
    packets: Vec<[u8; 188]>,
    frame_len: usize,
    /// P1 signalling `(s1, s2)`, constant for a transmitter configuration.
    p1: (u8, u8),
    /// Sampled equalised data cells for the first PLP, in integer PAM units.
    constellation: Option<(T2Constellation, Vec<(f32, f32)>)>,
    /// Total residual carrier offset in subcarrier bins (integer shift plus
    /// fractional CP estimate), positive when the signal is above centre.
    cfo_bins: f64,
}

fn demodulate_frame(
    samples: &[C],
    base_abs: i64,
    p1_off: usize,
    known_p1: Option<(u8, u8)>,
    ts_states: &mut std::collections::HashMap<u8, TsStreamState>,
    fec_deadline: std::time::Instant,
) -> Option<DecodedFrame> {
    // Once locked, P1 signalling is fixed for the multiplex; reusing the
    // decoded (s1, s2) avoids the 13x128x1024 matched-filter search every
    // frame.  Acquisition and fallback still decode P1 normally.
    let (s1, s2) = match known_p1 {
        Some(v) => v,
        None => decode_p1(samples, p1_off)?,
    };
    if s1 != 0 {
        return None; // only T2-base SISO implemented
    }
    let (fft_size, gis) = s2_candidates(s2)?;
    let nfft = fft_size.nfft();
    let p2_pred = p1_off + 2048;
    let (guard, cp_start, frac) = detect_p2_timing(samples, p2_pred, nfft, &gis)?;
    let cp_len = guard.samples(nfft);
    let sym_len = nfft + cp_len;
    let fft_engine = Fft::new(nfft);
    let p2_use = cp_start + cp_len;
    if p2_use + nfft > samples.len() {
        return None;
    }
    let (guessed_extended, bin_shift) =
        search_int_shift(samples, p2_use, base_abs, fft_size, frac, &fft_engine)?;
    let cfo_bins = bin_shift as f64 + frac;
    let mut extended = guessed_extended;
    let np2 = fft_size.np2();
    let cp2 = fft_size.cp2();
    // Provisional tables (pilot pattern not known until L1-pre is decoded;
    // P2 pilot layout does not depend on the pilot pattern).
    let tables = pilot_tables(fft_size, guard, extended, PilotPattern::Pp7, bin_shift);
    if tables.p2_active.len() != cp2 {
        return None;
    }
    // P2 symbols: equalise and deinterleave.
    let mut x2: Vec<Vec<C>> = Vec::with_capacity(np2);
    let mut ks = Vec::new();
    let mut hre = Vec::new();
    let mut him = Vec::new();
    let mut a = Vec::new();
    for l in 0..np2 {
        let sym_off = cp_start + l * sym_len;
        let use_off = sym_off + cp_len;
        if use_off + nfft > samples.len() {
            return None;
        }
        let f = derotate_fft(
            samples,
            use_off,
            nfft,
            base_abs + use_off as i64,
            frac,
            &fft_engine,
        );
        let pn = pn_bits().get(l).copied().unwrap_or(0);
        pilot_h(
            &f,
            &tables,
            &tables.p2_pilots,
            pn,
            &mut ks,
            &mut hre,
            &mut him,
        );
        equalise_carriers(&f, &tables, &ks, &hre, &him, &tables.p2_active, &mut a);
        let perm = freq_perm(fft_size, cp2, l % 2 == 1);
        let mut x = Vec::new();
        inv_freq_interleave(&a, &perm, fft_size, l % 2 == 1, &mut x);
        x2.push(x);
    }
    let l1pre_cells_len = 1840usize;
    if l1pre_cells_len % np2 != 0 {
        return None;
    }
    let cols_pre = l1pre_cells_len / np2;
    let mut l1pre_cells = vec![C::default(); l1pre_cells_len];
    for col in 0..cols_pre {
        for l in 0..np2 {
            l1pre_cells[col * np2 + l] = x2[l][col];
        }
    }
    let (l1pre, _) = decode_l1_pre(&l1pre_cells)?;
    // The carrier mode is only signalled in L1-pre (P2 edges are pilots, so
    // the P2 hypothesis cannot distinguish normal from extended mode).
    extended = l1pre.bwt_ext;
    let post_total = l1pre.l1_post_size as usize;
    if post_total % np2 != 0 {
        return None;
    }
    let cols_post = post_total / np2;
    let mut post_cells = vec![C::default(); post_total];
    for col in 0..cols_post {
        for l in 0..np2 {
            let idx = cols_pre + col;
            if idx >= cp2 {
                return None;
            }
            post_cells[col * np2 + l] = x2[l][idx];
        }
    }
    let (config, dynamic) = decode_l1_post(&post_cells, &l1pre, fft_size, extended)?;
    let guard = config.guard;
    let sym_len = nfft + guard.samples(nfft);
    // Rebuild pilot tables with the signalled pilot pattern.
    let tables = pilot_tables(fft_size, guard, extended, config.pilot, bin_shift);
    if tables.fft != fft_size || tables.cp_len != guard.samples(nfft) {
        return None;
    }
    let dl1 = 1840usize + config.l1_post_size as usize;
    if dl1 % np2 != 0 {
        return None;
    }
    let dl1_cols = dl1 / np2;
    let n_data_syms = config.num_data_symbols as usize;
    let frame_len = 2048 + (np2 + n_data_syms) * sym_len;
    if p1_off + frame_len + 64 > samples.len() {
        return None;
    }
    // Prepare PLP slice descriptors (common and type-1 PLPs, PI=1).
    let mut slices: Vec<Slice> = Vec::new();
    for p in config.plps.iter() {
        if p.plp_type > 1 {
            return None; // type 2 PLPs unsupported
        }
        if p.time_il_type {
            return None; // multi-frame interleaving unsupported here
        }
        let dynp = dynamic.plps.iter().find(|d| d.id == p.id)?.clone();
        if dynp.num_blocks == 0 {
            continue;
        }
        let constellation = p.constellation()?;
        let short = p.short_fec();
        let nldpc = if short { 16200 } else { 64800 };
        let ncells = constellation.cells_per_block(nldpc);
        let len = dynp.num_blocks as usize * ncells;
        let start = dynp.start as usize;
        slices.push(Slice {
            plp: p.clone(),
            dynp,
            start,
            end: start + len,
        });
    }
    let max_end = slices.iter().map(|s| s.end).max().unwrap_or(0);
    // One flat cell stream indexed by frame address: P2 tail cells followed
    // by data-symbol cells.  PLP slices are views [start..end) of this
    // stream, and each worker transposes its own blocks directly from it.
    let mut flat: Vec<C> = Vec::with_capacity(max_end);
    let flat_ptr = flat.as_mut_ptr() as usize;
    // P2 tail cells: addresses start after L1 signalling.
    let mut addr = 0usize;
    for l in 0..np2 {
        for p in dl1_cols..cp2 {
            if addr < max_end {
                // SAFETY: slot `addr` is within the allocated capacity and
                // every slot below `max_end` is written before set_len.
                unsafe {
                    (flat_ptr as *mut C).add(addr).write(x2[l][p]);
                }
            }
            addr += 1;
        }
    }
    // Data symbols: first collect FFTs and pilot observations (in parallel
    // across symbols), then build a frame-wide channel estimate by
    // coherently averaging pilots across symbols (after removing the
    // per-symbol common phase and timing slope).
    let dy = config.pilot.dx_dy().1;
    let n_syms = n_data_syms;
    let symbols: Vec<(usize, usize, u8)> = (np2..(np2 + n_data_syms))
        .map(|l| (l, l % dy, pn_bits().get(l).copied().unwrap_or(0)))
        .collect();
    let cdata_guess = tables.data_phase.first().map(|v| v.len()).unwrap_or(0);
    let mut sym_addr: Vec<usize> = Vec::with_capacity(symbols.len());
    let mut fill_addr = addr;
    for &(_, ph, _) in &symbols {
        sym_addr.push(fill_addr);
        if tables.data_phase[ph].len() == cdata_guess {
            fill_addr += cdata_guess;
        }
    }
    if fill_addr < max_end {
        return None;
    }
    let compute_syms = |a: usize, b: usize| {
        let mut ffts = Vec::with_capacity(b - a);
        let mut obs = Vec::with_capacity(b - a);
        for &(l, ph, pn) in &symbols[a..b] {
            let sym_off = cp_start + l * sym_len;
            let use_off = sym_off + guard.samples(nfft);
            if use_off + nfft > samples.len() {
                return None;
            }
            let f = derotate_fft(
                samples,
                use_off,
                nfft,
                base_abs + use_off as i64,
                frac,
                &fft_engine,
            );
            let (mut ks, mut hre, mut him) = (Vec::new(), Vec::new(), Vec::new());
            pilot_h(
                &f,
                &tables,
                &tables.scatter_phase[ph],
                pn,
                &mut ks,
                &mut hre,
                &mut him,
            );
            ffts.push(f);
            obs.push((ks, hre, him));
        }
        Some((ffts, obs))
    };
    let sym_parts: Vec<(Vec<Vec<C>>, Vec<(Vec<usize>, Vec<f32>, Vec<f32>)>)> = {
        let nthreads = frame_worker_threads(n_syms);
        if nthreads <= 1 {
            vec![compute_syms(0, n_syms)?]
        } else {
            std::thread::scope(|scope| {
                let chunk = (n_syms + nthreads - 1) / nthreads;
                let mut handles = Vec::new();
                let mut a = 0usize;
                while a < n_syms {
                    let b = (a + chunk).min(n_syms);
                    let cs = &compute_syms;
                    handles.push(scope.spawn(move || cs(a, b)));
                    a = b;
                }
                let mut out = Vec::new();
                for h in handles {
                    if let Ok(Some(v)) = h.join() {
                        out.push(v);
                    }
                }
                out
            })
        }
    };
    let mut ffts: Vec<Vec<C>> = Vec::with_capacity(n_syms);
    let mut pilot_obs: Vec<(Vec<usize>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(n_syms);
    let mut sym_ls: Vec<usize> = Vec::with_capacity(n_syms);
    for (f_chunk, o_chunk) in sym_parts {
        ffts.extend(f_chunk);
        pilot_obs.extend(o_chunk);
    }
    if ffts.len() != n_syms {
        return None;
    }
    for &(l, _, _) in &symbols {
        sym_ls.push(l);
    }
    let mut sym_corr: Vec<(f64, f64)> = Vec::with_capacity(n_syms);
    let kmax = tables.kmax;
    let mut acc_re = vec![0.0f32; kmax + 1];
    let mut acc_im = vec![0.0f32; kmax + 1];
    let mut acc_n = vec![0u32; kmax + 1];
    let cp_ks: Vec<usize> = tables
        .cp_pilots
        .iter()
        .map(|&k| k as usize)
        .filter(|&k| k <= kmax)
        .collect();
    let mut has_prev = false;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut unwrapped: Vec<(f64, f64)> = Vec::new();
    for idx in 0..ffts.len() {
        let (ks, hre, him) = &pilot_obs[idx];
        let mut a = 0.0f64;
        let mut b = 0.0f64;
        if has_prev {
            pairs.clear();
            for &ck in cp_ks.iter() {
                if acc_n[ck] == 0 {
                    continue;
                }
                if let Ok(pos) = ks.binary_search(&ck) {
                    let h_ref =
                        C::new(acc_re[ck] / acc_n[ck] as f32, acc_im[ck] / acc_n[ck] as f32);
                    let h_l = C::new(hre[pos], him[pos]);
                    let ratio = h_l.mul(h_ref.conj());
                    pairs.push((ck as f64, ratio.arg() as f64));
                }
            }
            if pairs.len() >= 8 {
                unwrapped.clear();
                let mut prev = pairs[0].1;
                unwrapped.push((pairs[0].0, prev));
                for &(k, ph) in pairs.iter().skip(1) {
                    let mut d = ph - prev;
                    while d > std::f64::consts::PI {
                        d -= TAU64;
                    }
                    while d < -std::f64::consts::PI {
                        d += TAU64;
                    }
                    prev += d;
                    unwrapped.push((k, prev));
                }
                let n = unwrapped.len() as f64;
                let sx: f64 = unwrapped.iter().map(|p| p.0).sum();
                let sy: f64 = unwrapped.iter().map(|p| p.1).sum();
                let sxx: f64 = unwrapped.iter().map(|p| p.0 * p.0).sum();
                let sxy: f64 = unwrapped.iter().map(|p| p.0 * p.1).sum();
                let den = n * sxx - sx * sx;
                if den.abs() > 1e-6 {
                    b = (n * sxy - sx * sy) / den;
                    a = (sy - b * sx) / n;
                }
            }
        }
        sym_corr.push((a, b));
        if !ks.is_empty() {
            has_prev = true;
        }
        // Scatter pilots repeat every dx*dy = 96 carriers for PP7 (the
        // broadcast pattern), so advance a phasor by exp(j*b*96) instead of
        // calling sin_cos for every pilot.  Other gaps fall back to sin_cos.
        let (step_s, step_c) = (b * 96.0).sin_cos();
        let mut rot_re = 0.0f64;
        let mut rot_im = 0.0f64;
        let mut prev_k: Option<usize> = None;
        for i in 0..ks.len() {
            let k = ks[i];
            let (sp, cp) = if prev_k == Some(k.wrapping_sub(96)) && k >= 96 {
                let nr = rot_re * step_c - rot_im * step_s;
                let ni = rot_re * step_s + rot_im * step_c;
                rot_re = nr;
                rot_im = ni;
                (ni, nr)
            } else {
                let phi = a + b * k as f64;
                let (s, c) = phi.sin_cos();
                rot_re = c;
                rot_im = s;
                (s, c)
            };
            prev_k = Some(k);
            let h = C::new(hre[i], him[i]);
            let corr = C::new(cp as f32, -sp as f32);
            let hc = h.mul(corr);
            acc_re[k] += hc.re;
            acc_im[k] += hc.im;
            acc_n[k] += 1;
        }
    }
    let mut grid_ks = Vec::new();
    let mut grid_re = Vec::new();
    let mut grid_im = Vec::new();
    for k in 0..=kmax {
        let n = acc_n[k];
        if n > 0 {
            grid_ks.push(k);
            grid_re.push(acc_re[k] / n as f32);
            grid_im.push(acc_im[k] / n as f32);
        }
    }
    // Equalise and deinterleave every data symbol with the pooled channel
    // (parallel across symbols, preserving symbol order).
    let cdata = tables.data_phase.first().map(|v| v.len()).unwrap_or(0);
    let perm_even = freq_perm(fft_size, cdata, false);
    let perm_odd = freq_perm(fft_size, cdata, true);
    let eq_phase: Vec<Vec<EqTap>> = (0..dy)
        .map(|ph| {
            build_eq_table(
                &tables,
                &grid_ks,
                &grid_re,
                &grid_im,
                &tables.data_phase[ph],
            )
        })
        .collect();
    let extract_syms = |a: usize, b: usize| {
        let mut eq = Vec::new();
        let mut xbuf = Vec::new();
        let flat_mut = flat_ptr as *mut C;
        for idx in a..b {
            let l = sym_ls[idx];
            let ph = l % dy;
            let active = &tables.data_phase[ph];
            if active.len() != cdata {
                continue;
            }
            equalise_carriers_interp(&ffts[idx], &eq_phase[ph], &mut eq);
            let (a_ph, b_ph) = sym_corr[idx];
            // Apply exp(-j(a + b*k)) using a carrier recurrence.
            let step = {
                let (s, c) = b_ph.sin_cos();
                C::new(c as f32, s as f32)
            };
            let start = {
                let (s, c) = a_ph.sin_cos();
                C::new(c as f32, s as f32)
            };
            let mut rot = start;
            let mut cur_k = 0usize;
            for (i, &ak) in active.iter().enumerate() {
                let ak = ak as usize;
                while cur_k < ak {
                    rot = rot.mul(step);
                    cur_k += 1;
                }
                let z = eq[i];
                let rc = rot.conj();
                eq[i] = C::new(z.re * rc.re - z.im * rc.im, z.re * rc.im + z.im * rc.re);
            }
            let odd = l % 2 == 1;
            let perm = if odd { &perm_odd } else { &perm_even };
            inv_freq_interleave(&eq, perm, fft_size, odd, &mut xbuf);
            let base_addr = sym_addr[idx];
            if base_addr < max_end {
                let copy_n = xbuf.len().min(max_end - base_addr);
                // SAFETY: each symbol owns a disjoint address range in the
                // flat stream and capacity covers `max_end` slots.
                unsafe {
                    std::ptr::copy_nonoverlapping(xbuf.as_ptr(), flat_mut.add(base_addr), copy_n);
                }
            }
        }
    };
    {
        let nthreads = frame_worker_threads(n_syms);
        if nthreads <= 1 {
            extract_syms(0, n_syms);
        } else {
            std::thread::scope(|scope| {
                let chunk = (n_syms + nthreads - 1) / nthreads;
                let mut handles = Vec::new();
                let mut a = 0usize;
                while a < n_syms {
                    let b = (a + chunk).min(n_syms);
                    let es = &extract_syms;
                    handles.push(scope.spawn(move || es(a, b)));
                    a = b;
                }
                for h in handles {
                    let _ = h.join();
                }
            });
        }
    }
    // The per-symbol FFT buffers are no longer needed once all data symbols
    // have been equalised and deinterleaved; keep them for the next frame.
    if let Ok(mut pool) = FFT_BUF_POOL.lock() {
        for buf in ffts.drain(..) {
            if pool.len() < 128 {
                pool.push(buf);
            }
        }
    }
    // SAFETY: the P2 tail and every data symbol wrote all slots below
    // `max_end` (fill_addr >= max_end was checked above).
    unsafe { flat.set_len(max_end) };
    if std::time::Instant::now() >= fec_deadline {
        return None;
    }
    let (packets, constellation) =
        decode_plps_batch(&slices, &flat, ts_states, Some(fec_deadline))?;
    Some(DecodedFrame {
        config,
        dynamic,
        packets,
        frame_len,
        p1: (s1, s2),
        constellation,
        cfo_bins,
    })
}

// ---------------------------------------------------------------------------
// Streaming decoder
// ---------------------------------------------------------------------------

/// Constellation snapshot for live DVB-T2 diagnostics.
#[derive(Clone, Debug)]
pub struct DvbT2Constellation {
    pub constellation: T2Constellation,
    /// Modulation error ratio estimated from the equalised grid, in dB.
    pub mer_db: f32,
    /// Equalised points in integer PAM grid units.
    pub points: Vec<(f32, f32)>,
}

#[derive(Clone, Debug)]
pub struct DvbT2Info {
    pub fft: T2Fft,
    pub guard: T2Guard,
    pub extended: bool,
    pub pilot: PilotPattern,
    pub cell_id: u16,
    pub network_id: u16,
    pub t2_system_id: u16,
    pub num_t2_frames: u8,
    pub num_data_symbols: u16,
    pub plps: Vec<String>,
    pub l1_post_size: u32,
    pub l1_post_info_size: u32,
}

impl DvbT2Info {
    pub fn label(&self) -> String {
        format!(
            "{} {} {} {}",
            self.fft.label(),
            self.guard.label(),
            self.pilot.label(),
            if self.extended { "ext" } else { "norm" }
        )
    }
}

pub struct DvbT2Decoder {
    nominal_rate: f64,
    resampler: Option<Resampler>,
    pending: Vec<C>,
    /// Reusable buffer for the current block's nominal-rate samples.
    nominal: Vec<C>,
    base_abs: i64,
    total_nominal: i64,
    frame_len: Option<usize>,
    p1_signal: Option<(u8, u8)>,
    info: Option<DvbT2Info>,
    config: Option<T2Config>,
    consecutive_failures: u32,
    /// Adaptive per-frame FEC deadline and consecutive timeout count.
    fec_budget: std::time::Duration,
    consecutive_timeouts: u32,
    // TS / PSI / audio
    ts_parser: crate::ts::TsParser,
    ts_states: std::collections::HashMap<u8, TsStreamState>,
    out_packets: Vec<[u8; 188]>,
    ts_packets: u64,
    frames_decoded: u64,
    decode_errors: u64,
    audio_service: Option<u16>,
    auto_audio: bool,
    audio_track: Option<AudioTrack>,
    audio_out: Vec<DvbTAudio>,
    audio_error: Option<String>,
    constellation_kind: Option<T2Constellation>,
    constellation_points: Vec<(f32, f32)>,
    constellation_next: usize,
    constellation_err_ema: f64,
    constellation_mer_valid: bool,
    cfo_hz: f64,
}

const T2_CONSTELLATION_POINTS: usize = 1024;

impl DvbT2Decoder {
    pub fn new(sample_rate: f64) -> Self {
        let nominal_rate = SAMPLE_RATE_8MHZ;
        let resampler = if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || (sample_rate - nominal_rate).abs() < 0.01
        {
            None
        } else {
            Resampler::new(sample_rate, nominal_rate)
        };
        DvbT2Decoder {
            nominal_rate,
            resampler,
            pending: Vec::new(),
            nominal: Vec::new(),
            base_abs: 0,
            total_nominal: 0,
            frame_len: None,
            p1_signal: None,
            info: None,
            config: None,
            consecutive_failures: 0,
            fec_budget: FEC_FRAME_BUDGET,
            consecutive_timeouts: 0,
            ts_parser: crate::ts::TsParser::new(),
            ts_states: std::collections::HashMap::new(),
            out_packets: Vec::new(),
            ts_packets: 0,
            frames_decoded: 0,
            decode_errors: 0,
            audio_service: None,
            auto_audio: false,
            audio_track: None,
            audio_out: Vec::new(),
            audio_error: None,
            constellation_kind: None,
            constellation_points: Vec::with_capacity(T2_CONSTELLATION_POINTS),
            constellation_next: 0,
            constellation_err_ema: 0.0,
            constellation_mer_valid: false,
            cfo_hz: 0.0,
        }
    }

    pub fn nominal_rate(&self) -> f64 {
        self.nominal_rate
    }

    pub fn locked(&self) -> bool {
        self.info.is_some()
    }

    pub fn info(&self) -> Option<&DvbT2Info> {
        self.info.as_ref()
    }

    pub fn config(&self) -> Option<&T2Config> {
        self.config.as_ref()
    }

    pub fn ts_packet_count(&self) -> u64 {
        self.ts_packets
    }

    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    pub fn decode_errors(&self) -> u64 {
        self.decode_errors
    }

    /// P1 signalling `(s1, s2)` of the locked transmitter.
    pub fn p1_signal(&self) -> Option<(u8, u8)> {
        self.p1_signal
    }

    /// Residual carrier frequency offset in Hz (integer + fractional bins),
    /// positive when the signal is above the tuned centre.  `None` until a
    /// frame has locked.
    pub fn cfo_hz(&self) -> Option<f64> {
        self.info.as_ref().map(|_| self.cfo_hz)
    }

    /// Number of consecutive frame decode failures since the last good frame.
    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    /// Latest equalised constellation and MER estimate, for live diagnostics.
    pub fn constellation(&self) -> Option<DvbT2Constellation> {
        let kind = self.constellation_kind?;
        if self.constellation_points.is_empty() {
            return None;
        }
        let norm = kind.norm();
        let signal = (norm * norm) as f64;
        let err = if self.constellation_mer_valid {
            self.constellation_err_ema.max(signal * 1e-6)
        } else {
            signal
        };
        let mer_db = (10.0 * (signal / err).log10()) as f32;
        Some(DvbT2Constellation {
            constellation: kind,
            mer_db,
            points: self.constellation_points.clone(),
        })
    }

    fn reset_constellation_diag(&mut self) {
        self.constellation_kind = None;
        self.constellation_points.clear();
        self.constellation_next = 0;
        self.constellation_err_ema = 0.0;
        self.constellation_mer_valid = false;
    }

    pub fn services(&self) -> Vec<crate::ts::ServiceInfo> {
        self.ts_parser.services.values().cloned().collect()
    }

    /// EIT events collected from the transport stream (EPG schedule).
    pub fn epg_events(&self) -> Vec<crate::ts::EpgEvent> {
        self.ts_parser.events()
    }

    /// Currently airing programme name per service, using the stream's own
    /// TDT/TOT clock (or system UTC when absent).
    pub fn current_programs(&self) -> std::collections::BTreeMap<u16, String> {
        let now = self.ts_parser.now_unix();
        self.ts_parser.current_programs(now)
    }

    /// Current UTC reference time derived from the stream's TDT/TOT.
    pub fn epg_now(&self) -> i64 {
        self.ts_parser.now_unix()
    }

    pub fn select_service(&mut self, program: Option<u16>) {
        self.audio_service = program;
        self.auto_audio = false;
        self.audio_track = None;
        // Drop PCM decoded from the previous service so its stale PTS cannot
        // be played against the new service's clock.
        self.audio_out.clear();
    }

    pub fn set_auto_service(&mut self, on: bool) {
        self.auto_audio = on;
        if on {
            self.audio_service = None;
        }
        self.audio_track = None;
        self.audio_out.clear();
    }

    pub fn selected_service(&self) -> Option<u16> {
        self.audio_service
            .or_else(|| self.audio_track.as_ref().map(|t| t.service))
    }

    pub fn drain_audio(&mut self) -> Vec<DvbTAudio> {
        std::mem::take(&mut self.audio_out)
    }

    pub fn take_audio_error(&mut self) -> Option<String> {
        self.audio_error.take()
    }

    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<[u8; 188]> {
        let mut nominal = std::mem::take(&mut self.nominal);
        nominal.clear();
        nominal.reserve(samples.len() + 64);
        if let Some(rs) = self.resampler.as_mut() {
            rs.push_many(samples, &mut nominal);
        } else {
            nominal.extend(samples.iter().map(|&(re, im)| C::new(re, im)));
        }
        self.total_nominal += nominal.len() as i64;
        self.pending.extend_from_slice(&nominal);
        self.nominal = nominal;
        self.run();
        std::mem::take(&mut self.out_packets)
    }

    fn handle_packets(&mut self, packets: Vec<[u8; 188]>) {
        for pkt in packets {
            self.ts_parser.push_packet(&pkt);
            self.feed_audio_packet(&pkt);
            self.out_packets.push(pkt);
            self.ts_packets += 1;
        }
    }

    fn accept_frame(&mut self, frame: DecodedFrame) {
        if let Some((kind, points)) = &frame.constellation {
            let levels = kind.levels_per_axis();
            let mut err = 0.0f64;
            for &(x, y) in points {
                let ex = x - nearest_grid_level_t2(x, levels);
                let ey = y - nearest_grid_level_t2(y, levels);
                err += (ex * ex + ey * ey) as f64;
            }
            if !points.is_empty() {
                let obs = err / points.len() as f64;
                if self.constellation_mer_valid {
                    self.constellation_err_ema += 0.08 * (obs - self.constellation_err_ema);
                } else {
                    self.constellation_err_ema = obs;
                    self.constellation_mer_valid = true;
                }
                self.constellation_kind = Some(*kind);
                for &pt in points {
                    if self.constellation_points.len() < T2_CONSTELLATION_POINTS {
                        self.constellation_points.push(pt);
                    } else {
                        let idx = self.constellation_next % T2_CONSTELLATION_POINTS;
                        self.constellation_points[idx] = pt;
                        self.constellation_next = (idx + 1) % T2_CONSTELLATION_POINTS;
                    }
                }
            }
        }
        self.frame_len = Some(frame.frame_len);
        self.p1_signal = Some(frame.p1);
        self.cfo_hz = frame.cfo_bins * (self.nominal_rate / frame.config.fft.nfft() as f64);
        let info = DvbT2Info {
            fft: frame.config.fft,
            guard: frame.config.guard,
            extended: frame.config.extended,
            pilot: frame.config.pilot,
            cell_id: frame.config.cell_id,
            network_id: frame.config.network_id,
            t2_system_id: frame.config.t2_system_id,
            num_t2_frames: frame.config.num_t2_frames,
            num_data_symbols: frame.config.num_data_symbols,
            plps: frame.config.plps.iter().map(|p| p.label()).collect(),
            l1_post_size: frame.config.l1_post_size,
            l1_post_info_size: frame.config.l1_post_info_size,
        };
        self.info = Some(info);
        self.config = Some(frame.config);
        self.frames_decoded += 1;
        self.consecutive_failures = 0;
        self.consecutive_timeouts = 0;
        let decayed = self.fec_budget.mul_f64(0.75);
        self.fec_budget = if decayed < FEC_FRAME_BUDGET {
            FEC_FRAME_BUDGET
        } else {
            decayed
        };
        self.handle_packets(frame.packets);
    }

    /// Grow the FEC budget after a deadline miss so transient CPU load does
    /// not repeatedly abort frames and force lock reacquisition.
    fn note_frame_timeout(&mut self) {
        self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
        self.fec_budget = (self.fec_budget * 2).min(FEC_FRAME_BUDGET_MAX);
    }

    fn reacquire(&mut self) {
        self.info = None;
        self.config = None;
        self.frame_len = None;
        self.p1_signal = None;
        self.cfo_hz = 0.0;
        self.consecutive_failures = 0;
        self.consecutive_timeouts = 0;
        self.ts_states.clear();
        self.ts_parser.clear();
        self.audio_track = None;
        self.audio_out.clear();
        self.audio_error = None;
        self.out_packets.clear();
        self.reset_constellation_diag();
    }

    fn run(&mut self) {
        // Keep a small lead of samples before the predicted next P1 so slow
        // sample-clock drift stays inside the correlation search window.
        const FRAME_LEAD: usize = 512;
        loop {
            if self.info.is_none() {
                // Acquire: scan the pending buffer for a P1 symbol.
                if self.pending.len() < 65536 {
                    return;
                }
                let found = find_p1(&self.pending, self.base_abs);
                let Some(p1) = found else {
                    let drop = self.pending.len().saturating_sub(4096);
                    self.pending.drain(0..drop);
                    self.base_abs += drop as i64;
                    return;
                };
                // Need enough samples for the whole frame; the largest
                // 32K frame is just under 2.5M nominal samples.
                const MAX_FRAME: usize = 2_500_000;
                if self.pending.len() < p1 + MAX_FRAME {
                    return;
                }
                let fec_deadline = std::time::Instant::now() + self.fec_budget;
                match demodulate_frame(
                    &self.pending,
                    self.base_abs,
                    p1,
                    None,
                    &mut self.ts_states,
                    fec_deadline,
                ) {
                    Some(frame) => {
                        let fl = frame.frame_len;
                        let used = (p1 + fl).saturating_sub(FRAME_LEAD);
                        self.accept_frame(frame);
                        self.pending.drain(0..used);
                        self.base_abs += used as i64;
                    }
                    None => {
                        if std::time::Instant::now() >= fec_deadline {
                            self.note_frame_timeout();
                        }
                        let drop = p1 + 1;
                        self.pending.drain(0..drop);
                        self.base_abs += drop as i64;
                        self.decode_errors += 1;
                        if self.pending.len() > MAX_FRAME + 200_000 {
                            let keep = MAX_FRAME + 100_000;
                            let d = self.pending.len() - keep;
                            self.pending.drain(0..d);
                            self.base_abs += d as i64;
                        }
                    }
                }
                continue;
            }
            let fl = self.frame_len.unwrap_or(0);
            if fl == 0 || self.pending.len() < fl + 4096 {
                return;
            }
            // Locate the next P1 near the start of the buffered frame,
            // allowing for slow sample-clock drift.
            let mut p1_off = 0usize;
            {
                let win = &self.pending[..self.pending.len().min(4096)];
                let lag = 542usize;
                let w = 542usize;
                if win.len() >= lag + w {
                    let ylen = win.len() - lag;
                    let mut pref = Vec::with_capacity(ylen + 1);
                    pref.push(C::default());
                    let mut acc = C::default();
                    let mut p_avg = 0f32;
                    for v in win.iter() {
                        p_avg += v.norm_sqr();
                    }
                    p_avg /= win.len() as f32;
                    for n in 0..ylen {
                        let v = win[n + lag].mul(win[n].conj());
                        let idx = ((self.base_abs + n as i64) & 1023) as usize;
                        let rot = p1_phasors()[idx];
                        acc = acc.add(v.mul(rot));
                        pref.push(acc);
                    }
                    let mut best = (0.0f32, 0usize);
                    if p_avg > 0.0 {
                        let norm = 1.0 / (w as f32 * p_avg);
                        for s in 0..=(ylen - w) {
                            let m = pref[s + w].sub(pref[s]).norm() * norm;
                            if m > best.0 {
                                best = (m, s);
                            }
                        }
                    }
                    if best.0 > 0.20 {
                        p1_off = best.1;
                    }
                }
            }
            if self.pending.len() < p1_off + fl + 64 {
                return;
            }
            // Share one FEC time budget across the primary attempt and the
            // P1-redetection retry: a bad frame must not run two full
            // worst-case LDPC passes back to back.  The budget adapts to host
            // load (see `note_frame_timeout`).
            let fec_deadline = std::time::Instant::now() + self.fec_budget;
            let mut timed_out = false;
            let frame = match demodulate_frame(
                &self.pending,
                self.base_abs,
                p1_off,
                self.p1_signal,
                &mut self.ts_states,
                fec_deadline,
            ) {
                Some(frame) => Some(frame),
                None if self.p1_signal.is_some()
                    && std::time::Instant::now() < fec_deadline =>
                {
                    // Retry with fresh P1 decoding, but start the TS streams
                    // cleanly since the failed attempt may have advanced them.
                    self.ts_states.clear();
                    demodulate_frame(
                        &self.pending,
                        self.base_abs,
                        p1_off,
                        None,
                        &mut self.ts_states,
                        fec_deadline,
                    )
                }
                None => {
                    timed_out = std::time::Instant::now() >= fec_deadline;
                    None
                }
            };
            match frame {
                Some(frame) => {
                    let used = (p1_off + frame.frame_len).saturating_sub(FRAME_LEAD);
                    self.accept_frame(frame);
                    self.pending.drain(0..used);
                    self.base_abs += used as i64;
                }
                None => {
                    self.decode_errors += 1;
                    for state in self.ts_states.values_mut() {
                        state.invalidate();
                    }
                    let drop = (p1_off + fl)
                        .saturating_sub(FRAME_LEAD)
                        .min(self.pending.len());
                    self.pending.drain(0..drop);
                    self.base_abs += drop as i64;
                    if timed_out || std::time::Instant::now() >= fec_deadline {
                        // CPU contention ran the frame past its budget: keep
                        // the lock and retry the next frame with a larger
                        // budget instead of tearing down TS/PSI state.
                        self.note_frame_timeout();
                        if self.consecutive_timeouts < MAX_CONSECUTIVE_TIMEOUTS {
                            continue;
                        }
                    } else {
                        self.consecutive_timeouts = 0;
                    }
                    self.consecutive_failures += 1;
                    if self.consecutive_failures >= 2
                        || self.consecutive_timeouts >= MAX_CONSECUTIVE_TIMEOUTS
                    {
                        self.reacquire();
                        // Keep enough samples for a fresh P1 scan.
                        if self.pending.len() > 600_000 {
                            let d = self.pending.len() - 500_000;
                            self.pending.drain(0..d);
                            self.base_abs += d as i64;
                        }
                        return;
                    }
                }
            }
        }
    }

    fn supported_audio_codec(stream_type: u8) -> Option<DvbTAudioCodec> {
        match stream_type {
            0x03 | 0x04 => Some(DvbTAudioCodec::Mp2),
            0x0F | 0x11 => Some(DvbTAudioCodec::Aac),
            _ => None,
        }
    }

    fn resolve_audio_track(&mut self) {
        if self.audio_track.is_some() {
            return;
        }
        let mut target: Option<(u16, u16, DvbTAudioCodec, u8)> = None;
        {
            let services = &self.ts_parser.services;
            if let Some(prog) = self.audio_service {
                if let Some(svc) = services.get(&prog) {
                    for st in &svc.streams {
                        if st.kind == crate::ts::StreamKind::Audio {
                            if let Some(codec) = Self::supported_audio_codec(st.stream_type) {
                                target = Some((prog, st.pid, codec, st.stream_type));
                                break;
                            }
                        }
                    }
                }
            } else if self.auto_audio {
                for svc in services.values() {
                    let found = svc.streams.iter().find_map(|st| {
                        if st.kind == crate::ts::StreamKind::Audio {
                            Self::supported_audio_codec(st.stream_type)
                                .map(|c| (svc.program_number, st.pid, c, st.stream_type))
                        } else {
                            None
                        }
                    });
                    if found.is_some() {
                        target = found;
                        break;
                    }
                }
            }
        }
        let Some((service, pid, codec, stream_type)) = target else {
            return;
        };
        if self.auto_audio && self.audio_service.is_none() {
            self.audio_service = Some(service);
        }
        let decoder = match codec {
            DvbTAudioCodec::Mp2 => match Mp2Decoder::new() {
                Ok(dec) => Some(AudioDecoderState::Mp2 {
                    dec,
                    resamp: Linear48::new(),
                }),
                Err(error) => {
                    self.audio_error = Some(error.to_string());
                    None
                }
            },
            DvbTAudioCodec::Aac => {
                if stream_type == 0x11 {
                    match LoasAacDecoder::new() {
                        Ok(dec) => Some(AudioDecoderState::Loas {
                            dec,
                            resamp: Linear48::new(),
                        }),
                        Err(error) => {
                            self.audio_error = Some(error.to_string());
                            None
                        }
                    }
                } else {
                    match AdtsAacDecoder::new() {
                        Ok(dec) => Some(AudioDecoderState::Aac {
                            dec,
                            resamp: Linear48::new(),
                        }),
                        Err(error) => {
                            self.audio_error = Some(error.to_string());
                            None
                        }
                    }
                }
            }
        };
        self.audio_track = Some(AudioTrack {
            service,
            pid,
            decoder,
            pes_remaining: None,
            pts_cursor: None,
            pts_rem: 0,
        });
    }

    fn feed_audio_packet(&mut self, pkt: &[u8; 188]) {
        if self.audio_track.is_none() {
            self.resolve_audio_track();
        }
        let Some(track) = self.audio_track.as_ref() else {
            return;
        };
        let pid = track.pid;
        let pkt_pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
        if pkt_pid != pid {
            return;
        }
        let afc = (pkt[3] >> 4) & 0x3;
        if afc == 0 || afc == 2 {
            return;
        }
        let mut off = 4usize;
        if afc == 3 {
            off = 5 + pkt[4] as usize;
            if off >= 188 {
                return;
            }
        }
        let payload = &pkt[off..];
        let pusi = pkt[1] & 0x40 != 0;
        let data: &[u8] = {
            let track = self.audio_track.as_mut().unwrap();
            match pes_body(payload, pusi, &mut track.pes_remaining) {
                Some(d) if !d.is_empty() => d,
                _ => return,
            }
        };
        let pes_pts = if pusi {
            pes_pts_from_header(payload)
        } else {
            None
        };
        if let Some(p) = pes_pts {
            if let Some(track) = self.audio_track.as_mut() {
                track.pts_cursor = Some(p);
                track.pts_rem = 0;
            }
        }
        let time_s = self.total_nominal as f64 / self.nominal_rate;
        let mut err: Option<String> = None;
        let mut chunks: Vec<DvbTAudio> = Vec::new();
        if let Some(track) = self.audio_track.as_mut() {
            let mut produced: Option<(Vec<f32>, DvbTAudioCodec)> = None;
            if let Some(dec) = track.decoder.as_mut() {
                let mut pcm = Vec::new();
                match dec {
                    AudioDecoderState::Mp2 { dec, resamp } => {
                        if let Err(e) = dec.decode(data, &mut pcm) {
                            err = Some(e.to_string());
                        } else if !pcm.is_empty() {
                            let mut out = Vec::new();
                            resamp.process(&pcm, &mut out);
                            if !out.is_empty() {
                                produced = Some((out, DvbTAudioCodec::Mp2));
                            }
                        }
                    }
                    AudioDecoderState::Aac { dec, resamp } => {
                        if let Err(e) = dec.feed(data, &mut pcm) {
                            err = Some(e.to_string());
                            dec.reset();
                        } else if !pcm.is_empty() {
                            resamp.set_rate(dec.rate());
                            let mut out = Vec::new();
                            resamp.process(&pcm, &mut out);
                            if !out.is_empty() {
                                produced = Some((out, DvbTAudioCodec::Aac));
                            }
                        }
                    }
                    AudioDecoderState::Loas { dec, resamp } => {
                        if let Err(e) = dec.feed(data, &mut pcm) {
                            err = Some(e.to_string());
                            dec.reset();
                        } else if !pcm.is_empty() {
                            resamp.set_rate(dec.rate());
                            let mut out = Vec::new();
                            resamp.process(&pcm, &mut out);
                            if !out.is_empty() {
                                produced = Some((out, DvbTAudioCodec::Aac));
                            }
                        }
                    }
                }
            }
            if let Some((out, codec)) = produced {
                let delay = track
                    .decoder
                    .as_ref()
                    .map(AudioDecoderState::delay_samples)
                    .unwrap_or(0);
                let pts = advance_audio_pts(&mut track.pts_cursor, &mut track.pts_rem, out.len() / 2);
                let pts = audio_pts_with_delay(pts, delay);
                chunks.push(DvbTAudio {
                    time_s,
                    pts,
                    service_id: track.service,
                    sample_rate: PCM_RATE,
                    channels: 2,
                    codec,
                    samples: out,
                });
            }
        }
        if let Some(e) = err {
            self.audio_error = Some(e);
        }
        self.audio_out.extend(chunks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freq_perm_32k_matches_reference() {
        for &(n, valid) in &[(22432usize, 22432usize), (27404, 27404)] {
            let p = freq_perm(T2Fft::Fft32k, n, false);
            assert_eq!(p.len(), n);
            let mut seen = vec![false; n];
            for &h in p.iter() {
                assert!((h as usize) < n);
                assert!(!seen[h as usize]);
                seen[h as usize] = true;
            }
            let head: Vec<u16> = p[..12].to_vec();
            assert_eq!(
                head,
                vec![
                    0, 16384, 128, 16448, 32, 16449, 1056, 16705, 1058, 18753, 5154, 18757
                ]
            );
            let p_odd = freq_perm(T2Fft::Fft32k, n, true);
            assert_eq!(p_odd.len(), valid);
        }
    }

    #[test]
    fn cell_interleaver_l0_and_shifts() {
        let l0 = cell_l0(8100);
        assert_eq!(l0.len(), 8100);
        let mut seen = vec![false; 8100];
        for &v in l0.iter() {
            assert!(!seen[v as usize]);
            seen[v as usize] = true;
        }
        assert_eq!(
            &l0[..12],
            &[
                0, 4096, 1, 6144, 1024, 4608, 256, 4224, 64, 6176, 1040, 6664
            ]
        );
        let shifts: Vec<usize> = (0..9).map(|r| cell_shift(r, 13, 8100)).collect();
        assert_eq!(
            shifts,
            vec![0, 4096, 2048, 6144, 1024, 5120, 3072, 7168, 512]
        );
    }

    #[test]
    fn pam_demap_ideal_points() {
        // 256-QAM patterns for the I/Q axes (MSB..LSB: y0,y2,y4,y6).
        let pats = [8u8, 9, 11, 10, 14, 15, 13, 12, 4, 5, 7, 6, 2, 3, 1, 0];
        let levels: Vec<f32> = (-15..=15).step_by(2).map(|v| v as f32).collect();
        let c = T2Constellation::Qam256;
        let norm = c.norm();
        for &pi in &pats {
            for &pq in &pats {
                let re = levels[pats.iter().position(|&x| x == pi).unwrap()] / norm;
                let im = levels[pats.iter().position(|&x| x == pq).unwrap()] / norm;
                let mut out = Vec::new();
                demap_data_cells(&[C::new(re, im)], c, &mut out);
                let exp = [
                    (pi >> 3) & 1,
                    (pq >> 3) & 1,
                    (pi >> 2) & 1,
                    (pq >> 2) & 1,
                    (pi >> 1) & 1,
                    (pq >> 1) & 1,
                    pi & 1,
                    pq & 1,
                ];
                for (i, &b) in exp.iter().enumerate() {
                    assert_eq!(out[i] > 0.0, b == 0, "256QAM pat {pi}/{pq} bit {i}");
                }
            }
        }
        // 64-QAM axis patterns (MSB..LSB: y0,y2,y4).
        let p64 = [4u8, 5, 7, 6, 2, 3, 1, 0];
        let l64: Vec<f32> = (-7..=7).step_by(2).map(|v| v as f32).collect();
        let c64 = T2Constellation::Qam64;
        for &pi in &p64 {
            for &pq in &p64 {
                let re = l64[p64.iter().position(|&x| x == pi).unwrap()] / c64.norm();
                let im = l64[p64.iter().position(|&x| x == pq).unwrap()] / c64.norm();
                let mut out = Vec::new();
                demap_data_cells(&[C::new(re, im)], c64, &mut out);
                let exp = [
                    (pi >> 2) & 1,
                    (pq >> 2) & 1,
                    (pi >> 1) & 1,
                    (pq >> 1) & 1,
                    pi & 1,
                    pq & 1,
                ];
                for (i, &b) in exp.iter().enumerate() {
                    assert_eq!(out[i] > 0.0, b == 0, "64QAM bit {i}");
                }
            }
        }
        // 16-QAM patterns (y0,y2).
        let p16 = [2u8, 3, 1, 0];
        let l16 = [-3.0f32, -1.0, 1.0, 3.0];
        let c16 = T2Constellation::Qam16;
        for &pi in &p16 {
            for &pq in &p16 {
                let re = l16[p16.iter().position(|&x| x == pi).unwrap()] / c16.norm();
                let im = l16[p16.iter().position(|&x| x == pq).unwrap()] / c16.norm();
                let mut out = Vec::new();
                demap_data_cells(&[C::new(re, im)], c16, &mut out);
                let exp = [(pi >> 1) & 1, (pq >> 1) & 1, pi & 1, pq & 1];
                for (i, &b) in exp.iter().enumerate() {
                    assert_eq!(out[i] > 0.0, b == 0, "16QAM bit {i}");
                }
            }
        }
        // QPSK: y0=I, y1=Q.
        let cq = T2Constellation::Qpsk;
        for &yi in &[0u8, 1] {
            for &yq in &[0u8, 1] {
                let s = 1.0 / cq.norm();
                let re = if yi == 0 { s } else { -s };
                let im = if yq == 0 { s } else { -s };
                let mut out = Vec::new();
                demap_data_cells(&[C::new(re, im)], cq, &mut out);
                assert_eq!(out[0] > 0.0, yi == 0);
                assert_eq!(out[1] > 0.0, yq == 0);
            }
        }
    }

    #[test]
    fn pilot_table_counts_32k_pp7_extended() {
        let t = PilotTables::new(T2Fft::Fft32k, T2Guard::Gi1_128, true, PilotPattern::Pp7);
        assert_eq!(t.kmax, 27840);
        assert_eq!(t.p2_active.len(), 22432);
        for ph in 0..4 {
            assert_eq!(t.data_phase[ph].len(), 27404, "phase {ph}");
            assert_eq!(t.scatter_phase[ph].len(), 437, "pilots phase {ph}");
        }
    }

    #[test]
    fn hem_ts_stream_carries_partial_packet_across_bbframes() {
        fn hem_bbframe(data_bits: &[u8], syncd: usize) -> Vec<u8> {
            let mut h = [0u8; 10];
            h[0] = 0xF0; // TS payload, HEM-compatible MATYPE
            let dfl = data_bits.len() as u16;
            h[4] = (dfl >> 8) as u8;
            h[5] = dfl as u8;
            h[7] = (syncd >> 8) as u8;
            h[8] = syncd as u8;
            h[9] = crc8_dvb(&h[..9]) ^ 1; // mode = 1 (HEM)
            let mut bb = Vec::with_capacity(80 + data_bits.len());
            for &byte in &h {
                for i in (0..8).rev() {
                    bb.push((byte >> i) & 1);
                }
            }
            bb.extend_from_slice(data_bits);
            bb
        }
        let payload: Vec<[u8; 187]> = (0..3u8)
            .map(|p| {
                let mut v = [0u8; 187];
                for (j, b) in v.iter_mut().enumerate() {
                    *b = p.wrapping_mul(37).wrapping_add(j as u8);
                }
                v
            })
            .collect();
        let mut stream = Vec::new();
        for p in &payload {
            for &b in p {
                for i in (0..8).rev() {
                    stream.push((b >> i) & 1);
                }
            }
        }
        // First BBFRAME carries one complete 187-byte payload plus 500 bits
        // of the next one; the second BBFRAME continues that packet.
        let split = 1496 + 500;
        let bb1 = hem_bbframe(&stream[..split], 0);
        let bb2 = hem_bbframe(&stream[split..], 996);
        let mut state = TsStreamState::default();
        let mut out = Vec::new();
        assert!(state.feed_bbframe(&bb1, 3, &mut out));
        assert_eq!(out.len(), 1, "first BBFRAME emits one complete packet");
        assert!(state.feed_bbframe(&bb2, 3, &mut out));
        assert_eq!(out.len(), 3, "straddling packet must not be dropped");
        for (pkt, want) in out.iter().zip(&payload) {
            assert_eq!(pkt[0], 0x47);
            assert_eq!(&pkt[1..], &want[..]);
        }
    }

    #[test]
    fn crc32_matches_l1pre_capture_vector() {
        // L1-pre info bits captured from the 674 MHz PSB3 T2 frame.
        let s = "000000001000111001000000001100000000000000111110100000000001001111100110000000000000101101000001001100000010000101000000001000010000001000000011101100000010000000000000";
        let bits: Vec<u8> = s.bytes().map(|c| c - b'0').collect();
        assert_eq!(bits.len(), 168);
        assert_eq!(crc32_mpeg2(&bits), 0xE555_87CD);
    }
}

#[cfg(test)]
mod reacquire_cleanup_tests {
    use super::*;

    #[test]
    fn fec_budget_grows_under_load_and_caps() {
        let mut dec = DvbT2Decoder::new(SAMPLE_RATE_8MHZ);
        assert_eq!(dec.fec_budget, FEC_FRAME_BUDGET);
        dec.note_frame_timeout();
        assert_eq!(dec.fec_budget, FEC_FRAME_BUDGET * 2);
        for _ in 0..10 {
            dec.note_frame_timeout();
        }
        assert_eq!(dec.fec_budget, FEC_FRAME_BUDGET_MAX);
        assert!(dec.consecutive_timeouts > 0);
        dec.reacquire();
        assert_eq!(dec.consecutive_timeouts, 0);
    }

    #[test]
    fn reacquire_clears_transport_and_audio_state() {
        let mut dec = DvbT2Decoder::new(SAMPLE_RATE_8MHZ);
        dec.audio_track = Some(AudioTrack {
            service: 1,
            pid: 256,
            decoder: None,
            pes_remaining: None,
            pts_cursor: Some(90_000),
            pts_rem: 0,
        });
        dec.audio_out.push(DvbTAudio {
            time_s: 1.0,
            pts: Some(90_000),
            service_id: 1,
            sample_rate: 48_000,
            channels: 2,
            codec: DvbTAudioCodec::Mp2,
            samples: vec![0.0; 4],
        });
        dec.audio_error = Some("stale".into());
        dec.reacquire();
        assert!(dec.audio_track.is_none());
        assert!(dec.audio_out.is_empty());
        assert!(dec.audio_error.is_none());
        assert!(dec.out_packets.is_empty());
        assert!(dec.services().is_empty());
        assert!(dec.current_programs().is_empty());
    }
}
