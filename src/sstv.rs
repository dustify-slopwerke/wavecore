//! Streaming SSTV (slow-scan television) decoder.
//!
//! SSTV carries an FM subcarrier in SSB audio: 1200 Hz sync, 1900 Hz VIS
//! leader, 1100/1300 Hz VIS bits, 1500 Hz black through 2300 Hz white, and
//! 1500–2300 Hz pixel video.  A VIS header identifies the mode; each line is
//! then located from its 1200 Hz sync pulse and sampled at the mode's
//! segment timings.  Supported modes: Martin M1/M2, Scottie S1/S2/DX,
//! Robot 24/36/72, Wraase SC2-60/120/180 and Pasokon P3/P5/P7 (RGB),
//! B/W 8/12, FAX480, PD50/90/120/160/180/240/290, AVT24/90/94 (RGB), and
//! the extended-VIS MP/MR/ML family (YCbCr).

use crate::afsk::Biquad;

pub const FREQ_VIS_BIT1: f32 = 1100.0;
pub const FREQ_SYNC: f32 = 1200.0;
pub const FREQ_VIS_BIT0: f32 = 1300.0;
pub const FREQ_BLACK: f32 = 1500.0;
pub const FREQ_WHITE: f32 = 2300.0;
pub const FREQ_VIS_START: f32 = 1900.0;
pub const FREQ_RANGE: f32 = FREQ_WHITE - FREQ_BLACK;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SstvMode {
    MartinM1,
    MartinM2,
    ScottieS1,
    ScottieS2,
    ScottieDx,
    Sc2_60,
    Sc2_120,
    Sc2_180,
    Robot36,
    Robot72,
    Robot24,
    Bw8,
    Bw12,
    Fax480,
    Avt24,
    Avt90,
    Avt94,
    P3,
    P5,
    P7,
    Mp73,
    Mp115,
    Mp140,
    Mp175,
    Mr73,
    Mr90,
    Mr115,
    Mr140,
    Mr175,
    Ml180,
    Ml240,
    Ml280,
    Ml320,
    Pd50,
    Pd90,
    Pd120,
    Pd160,
    Pd180,
    Pd240,
    Pd290,
    Mp73N,
    Mp110N,
    Mp140N,
    Mc110N,
    Mc140N,
    Mc180N,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plane {
    R,
    G,
    B,
    Y,
    Cb,
    Cr,
    Gray,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    plane: Plane,
    row_offset: usize,
    start_ms: f64,
    duration_ms: f64,
}

impl SstvMode {
    pub fn from_vis(code: u8) -> Option<Self> {
        match code & 0x7F {
            0x2C => Some(Self::MartinM1),
            0x28 => Some(Self::MartinM2),
            0x3C => Some(Self::ScottieS1),
            0x38 => Some(Self::ScottieS2),
            0x4C => Some(Self::ScottieDx),
            0x3B => Some(Self::Sc2_60),
            0x3F => Some(Self::Sc2_120),
            0x37 => Some(Self::Sc2_180),
            0x08 => Some(Self::Robot36),
            0x0C => Some(Self::Robot72),
            0x04 => Some(Self::Robot24),
            0x00 => Some(Self::Fax480),
            0x40 => Some(Self::Avt24),
            0x44 => Some(Self::Avt90),
            0x48 => Some(Self::Avt94),
            0x02 => Some(Self::Bw8),
            0x06 => Some(Self::Bw12),
            0x71 => Some(Self::P3),
            0x72 => Some(Self::P5),
            0x73 => Some(Self::P7),
            0x5D => Some(Self::Pd50),
            0x63 => Some(Self::Pd90),
            0x5F => Some(Self::Pd120),
            0x62 => Some(Self::Pd160),
            0x60 => Some(Self::Pd180),
            0x61 => Some(Self::Pd240),
            0x5E => Some(Self::Pd290),
            _ => None,
        }
    }

    pub fn from_vis16(code: u16) -> Option<Self> {
        match code {
            0x2523 => Some(Self::Mp73),
            0x2923 => Some(Self::Mp115),
            0x2A23 => Some(Self::Mp140),
            0x2C23 => Some(Self::Mp175),
            0x4523 => Some(Self::Mr73),
            0x4623 => Some(Self::Mr90),
            0x4923 => Some(Self::Mr115),
            0x4A23 => Some(Self::Mr140),
            0x4B23 => Some(Self::Mr175),
            0x8523 => Some(Self::Ml180),
            0x8623 => Some(Self::Ml240),
            0x8923 => Some(Self::Ml280),
            0x8A23 => Some(Self::Ml320),
            value if value <= 0xFF => Self::from_vis(value as u8),
            _ => None,
        }
    }

    pub fn from_narrow_vis(code: u32) -> Option<Self> {
        if (code & 0xFFF) != 0x56D {
            return None;
        }
        let nvis = ((code >> 12) & 0x3F) as u8;
        let xnvis = ((code >> 18) & 0x3F) as u8;
        if (nvis ^ 0x15) != xnvis {
            return None;
        }
        match code {
            0x5C256D => Some(Self::Mp73N),
            0x44456D => Some(Self::Mp110N),
            0x40556D => Some(Self::Mp140N),
            0x05456D => Some(Self::Mc110N),
            0x01556D => Some(Self::Mc140N),
            0x0D656D => Some(Self::Mc180N),
            _ => None,
        }
    }

    pub fn narrow_vis_code(self) -> Option<u32> {
        match self {
            Self::Mp73N => Some(0x5C256D),
            Self::Mp110N => Some(0x44456D),
            Self::Mp140N => Some(0x40556D),
            Self::Mc110N => Some(0x05456D),
            Self::Mc140N => Some(0x01556D),
            Self::Mc180N => Some(0x0D656D),
            _ => None,
        }
    }

    pub fn is_narrow(self) -> bool {
        matches!(self, Self::Mp73N | Self::Mp110N | Self::Mp140N)
    }

    /// Sync audio frequency (1900 Hz for narrow modes, 1200 Hz for wide).
    pub fn sync_freq(self) -> f32 {
        if self.is_narrow() { 1900.0 } else { 1200.0 }
    }

    /// Black-level audio frequency (2044 Hz narrow, 1500 Hz wide).
    pub fn black_freq(self) -> f32 {
        if self.is_narrow() { 2044.0 } else { 1500.0 }
    }

    /// Frequency span from black to white (256 Hz narrow, 800 Hz wide).
    pub fn freq_range(self) -> f32 {
        if self.is_narrow() { 256.0 } else { 800.0 }
    }

    pub fn vis_code16(self) -> u16 {
        match self {
            Self::Mp73 => 0x2523,
            Self::Mp115 => 0x2923,
            Self::Mp140 => 0x2A23,
            Self::Mp175 => 0x2C23,
            Self::Mr73 => 0x4523,
            Self::Mr90 => 0x4623,
            Self::Mr115 => 0x4923,
            Self::Mr140 => 0x4A23,
            Self::Mr175 => 0x4B23,
            Self::Ml180 => 0x8523,
            Self::Ml240 => 0x8623,
            Self::Ml280 => 0x8923,
            Self::Ml320 => 0x8A23,
            _ => self.vis_code() as u16,
        }
    }

    pub fn is_extended_vis(self) -> bool {
        matches!(
            self,
            Self::Mp73
                | Self::Mp115
                | Self::Mp140
                | Self::Mp175
                | Self::Mr73
                | Self::Mr90
                | Self::Mr115
                | Self::Mr140
                | Self::Mr175
                | Self::Ml180
                | Self::Ml240
                | Self::Ml280
                | Self::Ml320
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::MartinM1 => "Martin M1",
            Self::MartinM2 => "Martin M2",
            Self::ScottieS1 => "Scottie S1",
            Self::ScottieS2 => "Scottie S2",
            Self::ScottieDx => "Scottie DX",
            Self::Sc2_60 => "Wraase SC2-60",
            Self::Sc2_120 => "Wraase SC2-120",
            Self::Sc2_180 => "Wraase SC2-180",
            Self::Robot36 => "Robot 36",
            Self::Robot72 => "Robot 72",
            Self::Robot24 => "Robot 24",
            Self::Bw8 => "B/W 8",
            Self::Bw12 => "B/W 12",
            Self::Fax480 => "FAX480",
            Self::Avt24 => "AVT24",
            Self::Avt90 => "AVT90",
            Self::Avt94 => "AVT94",
            Self::Mp73N => "MP73-N",
            Self::Mp110N => "MP110-N",
            Self::Mp140N => "MP140-N",
            Self::Mc110N => "MC110-N",
            Self::Mc140N => "MC140-N",
            Self::Mc180N => "MC180-N",
            Self::P3 => "Pasokon P3",
            Self::P5 => "Pasokon P5",
            Self::P7 => "Pasokon P7",
            Self::Mp73 => "MP73",
            Self::Mp115 => "MP115",
            Self::Mp140 => "MP140",
            Self::Mp175 => "MP175",
            Self::Mr73 => "MR73",
            Self::Mr90 => "MR90",
            Self::Mr115 => "MR115",
            Self::Mr140 => "MR140",
            Self::Mr175 => "MR175",
            Self::Ml180 => "ML180",
            Self::Ml240 => "ML240",
            Self::Ml280 => "ML280",
            Self::Ml320 => "ML320",
            Self::Pd50 => "PD50",
            Self::Pd90 => "PD90",
            Self::Pd120 => "PD120",
            Self::Pd160 => "PD160",
            Self::Pd180 => "PD180",
            Self::Pd240 => "PD240",
            Self::Pd290 => "PD290",
        }
    }

    pub fn vis_code(self) -> u8 {
        match self {
            Self::MartinM1 => 0x2C,
            Self::MartinM2 => 0x28,
            Self::ScottieS1 => 0x3C,
            Self::ScottieS2 => 0x38,
            Self::ScottieDx => 0x4C,
            Self::Sc2_60 => 0x3B,
            Self::Sc2_120 => 0x3F,
            Self::Sc2_180 => 0x37,
            Self::Robot36 => 0x08,
            Self::Robot72 => 0x0C,
            Self::Robot24 => 0x04,
            Self::Bw8 => 0x02,
            Self::Bw12 => 0x06,
            Self::Fax480 => 0x00,
            Self::Avt24 => 0x40,
            Self::Avt90 => 0x44,
            Self::Avt94 => 0x48,
            Self::Mp73N => 0x6D,
            Self::Mp110N => 0x6D,
            Self::Mp140N => 0x6D,
            Self::Mc110N => 0x6D,
            Self::Mc140N => 0x6D,
            Self::Mc180N => 0x6D,
            Self::P3 => 0x71,
            Self::P5 => 0x72,
            Self::P7 => 0x73,
            Self::Mp73
            | Self::Mp115
            | Self::Mp140
            | Self::Mp175
            | Self::Mr73
            | Self::Mr90
            | Self::Mr115
            | Self::Mr140
            | Self::Mr175
            | Self::Ml180
            | Self::Ml240
            | Self::Ml280
            | Self::Ml320 => 0x23,
            Self::Pd50 => 0x5D,
            Self::Pd90 => 0x63,
            Self::Pd120 => 0x5F,
            Self::Pd160 => 0x62,
            Self::Pd180 => 0x60,
            Self::Pd240 => 0x61,
            Self::Pd290 => 0x5E,
        }
    }

    pub fn width(self) -> usize {
        match self {
            Self::MartinM1
            | Self::ScottieS1
            | Self::ScottieS2
            | Self::ScottieDx
            | Self::Sc2_60
            | Self::Sc2_120
            | Self::Sc2_180
            | Self::Robot36
            | Self::Robot72
            | Self::Pd50
            | Self::Pd90
            | Self::Mp73
            | Self::Mp115
            | Self::Mp140
            | Self::Mp175
            | Self::Mr73
            | Self::Mr90
            | Self::Mr115
            | Self::Mr140
            | Self::Mr175
            | Self::Avt90
            | Self::Avt94
            | Self::Mp73N
            | Self::Mp110N
            | Self::Mp140N
            | Self::Mc110N
            | Self::Mc140N
            | Self::Mc180N => 320,
            Self::Robot24 => 160,
            Self::Bw8 | Self::Bw12 => 160,
            Self::MartinM2 => 160,
            Self::Avt24 => 128,
            Self::Pd120
            | Self::Pd180
            | Self::Pd240
            | Self::Ml180
            | Self::Ml240
            | Self::Ml280
            | Self::Ml320 => 640,
            Self::Pd160 | Self::Fax480 => 512,
            Self::Pd290 => 800,
            Self::P3 | Self::P5 | Self::P7 => 640,
        }
    }

    pub fn height(self) -> usize {
        match self {
            Self::MartinM1
            | Self::MartinM2
            | Self::ScottieS1
            | Self::ScottieS2
            | Self::ScottieDx
            | Self::Pd90
            | Self::Sc2_60
            | Self::Sc2_120
            | Self::Sc2_180
            | Self::Mp73
            | Self::Mp115
            | Self::Mp140
            | Self::Mp175
            | Self::Mr73
            | Self::Mr90
            | Self::Mr115
            | Self::Mr140
            | Self::Mr175
            | Self::Mp73N
            | Self::Mp110N
            | Self::Mp140N
            | Self::Mc110N
            | Self::Mc140N
            | Self::Mc180N => 256,
            Self::Robot36 | Self::Robot72 | Self::Avt90 => 240,
            Self::Robot24 | Self::Bw8 | Self::Bw12 | Self::Avt24 => 120,
            Self::Pd50 => 256,
            Self::Pd120
            | Self::Pd180
            | Self::Pd240
            | Self::Ml180
            | Self::Ml240
            | Self::Ml280
            | Self::Ml320 => 496,
            Self::Pd160 => 400,
            Self::Avt94 => 200,
            Self::Fax480 => 500,
            Self::Pd290 => 616,
            Self::P3 | Self::P5 | Self::P7 => 496,
        }
    }

    pub fn sync_ms(self) -> f64 {
        match self {
            Self::MartinM1 | Self::MartinM2 => 4.862,
            Self::ScottieS1 | Self::ScottieS2 | Self::ScottieDx | Self::Robot36 | Self::Robot72 => {
                9.0
            }
            // QSSTV Robot24 RX parameters: 6 ms sync, 3 ms back porch,
            // two 45.478 ms chroma scans and a 0.1 ms front porch.
            Self::Robot24 => 6.0,
            Self::Sc2_60 | Self::Sc2_120 | Self::Sc2_180 => 5.0,
            Self::Avt24 | Self::Avt90 | Self::Avt94 => 5.0,
            Self::Mp73N | Self::Mp110N | Self::Mp140N => 9.0,
            Self::Mc110N | Self::Mc140N | Self::Mc180N => 8.0,
            Self::Mp73
            | Self::Mp115
            | Self::Mp140
            | Self::Mp175
            | Self::Mr73
            | Self::Mr90
            | Self::Mr115
            | Self::Mr140
            | Self::Mr175
            | Self::Ml180
            | Self::Ml240
            | Self::Ml280
            | Self::Ml320 => 9.0,
            Self::P3 => 5.2,
            Self::P5 => 7.8,
            Self::P7 => 10.4,
            Self::Bw8 | Self::Bw12 => 6.0,
            Self::Fax480 => 5.12,
            Self::Pd50
            | Self::Pd90
            | Self::Pd120
            | Self::Pd160
            | Self::Pd180
            | Self::Pd240
            | Self::Pd290 => 20.0,
        }
    }

    pub fn lines_per_sync(self) -> usize {
        match self {
            Self::Pd50
            | Self::Pd90
            | Self::Pd120
            | Self::Pd160
            | Self::Pd180
            | Self::Pd240
            | Self::Pd290
            | Self::Mp73
            | Self::Mp115
            | Self::Mp140
            | Self::Mp175
            | Self::Mp73N
            | Self::Mp110N
            | Self::Mp140N => 2,
            _ => 1,
        }
    }

    pub fn is_ycbcr(self) -> bool {
        matches!(
            self,
            Self::Robot36
                | Self::Robot72
                | Self::Robot24
                | Self::Pd50
                | Self::Pd90
                | Self::Pd120
                | Self::Pd160
                | Self::Pd180
                | Self::Pd240
                | Self::Pd290
                | Self::Mp73
                | Self::Mp115
                | Self::Mp140
                | Self::Mp175
                | Self::Mp73N
                | Self::Mp110N
                | Self::Mp140N
                | Self::Mr73
                | Self::Mr90
                | Self::Mr115
                | Self::Mr140
                | Self::Mr175
                | Self::Ml180
                | Self::Ml240
                | Self::Ml280
                | Self::Ml320
        )
    }

    pub fn is_gray(self) -> bool {
        matches!(self, Self::Bw8 | Self::Bw12 | Self::Fax480)
    }

    pub fn line_duration_ms(self) -> f64 {
        match self {
            Self::MartinM1 => 446.446,
            Self::MartinM2 => 226.798,
            Self::ScottieS1 => 428.22,
            Self::ScottieS2 => 277.692,
            Self::ScottieDx => 1050.3,
            Self::Robot36 => 150.0,
            Self::Robot72 => 300.0,
            Self::Robot24 => 24_001.50 / 120.0,
            Self::Bw8 => 66.9,
            Self::Bw12 => 100.008,
            Self::Fax480 => 133_633.0 / 500.0,
            Self::Sc2_60 => 61_543.5 / 256.0,
            Self::Sc2_120 => 121_742.5 / 256.0,
            Self::Sc2_180 => 182_038.5 / 256.0,
            Self::P3 => 203_064.2 / 496.0,
            Self::P5 => 304_596.0 / 496.0,
            Self::P7 => 406_128.0 / 496.0,
            Self::Pd50 => 22.08 + 4.0 * 320.0 * 0.286,
            Self::Pd90 => 22.08 + 4.0 * 320.0 * 0.532,
            Self::Pd120 => 22.08 + 4.0 * 640.0 * 0.19,
            Self::Pd160 => 22.08 + 4.0 * 512.0 * 0.382,
            Self::Pd180 => 22.08 + 4.0 * 640.0 * 0.286,
            Self::Pd240 => 22.08 + 4.0 * 640.0 * 0.382,
            Self::Pd290 => 22.08 + 4.0 * 800.0 * 0.286,
            Self::Avt24 => 22_501.6 / 120.0,
            Self::Avt90 => 90_004.5 / 240.0,
            Self::Avt94 => 93_750.0 / 200.0,
            Self::Mp73 => 72_964.2 / 128.0,
            Self::Mp73N => 72_966.5 / 128.0,
            Self::Mp110N => 109_832.0 / 128.0,
            Self::Mp140N => 139_530.0 / 128.0,
            Self::Mc110N => 109_703.0 / 256.0,
            Self::Mc140N => 140_426.0 / 256.0,
            Self::Mc180N => 180_363.0 / 256.0,
            Self::Mp115 => 115_464.0 / 128.0,
            Self::Mp140 => 139_528.0 / 128.0,
            Self::Mp175 => 175_373.0 / 128.0,
            Self::Mr73 => 73_298.0 / 256.0,
            Self::Mr90 => 90_195.0 / 256.0,
            Self::Mr115 => 115_285.0 / 256.0,
            Self::Mr140 => 140_374.0 / 256.0,
            Self::Mr175 => 175_192.0 / 256.0,
            Self::Ml180 => 180_208.5 / 496.0,
            Self::Ml240 => 239_732.8 / 496.0,
            Self::Ml280 => 280_406.0 / 496.0,
            Self::Ml320 => 320_091.0 / 496.0,
        }
    }

    /// Nominal full-image transmission time in milliseconds (after the VIS
    /// header and before any callsign ID tag).
    pub fn image_duration_ms(self) -> f64 {
        let groups = self.height().div_ceil(self.lines_per_sync());
        self.line_duration_ms() * groups as f64
    }

    /// Video segments for the line (or line pair, for PD modes) that follows
    /// a sync pulse, with timings relative to the start of that sync pulse.
    fn segments(self, line_index: usize) -> Vec<Segment> {
        match self {
            Self::Mp73N | Self::Mp110N | Self::Mp140N => {
                let sync = self.sync_ms();
                let bp = 1.0;
                let vis = (self.line_duration_ms() - sync - bp) / 4.0;
                let start = sync + bp;
                vec![
                    Segment {
                        plane: Plane::Y,
                        row_offset: 0,
                        start_ms: start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Cr,
                        row_offset: 0,
                        start_ms: start + vis,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Cb,
                        row_offset: 0,
                        start_ms: start + 2.0 * vis,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Y,
                        row_offset: 1,
                        start_ms: start + 3.0 * vis,
                        duration_ms: vis,
                    },
                ]
            }
            Self::MartinM1 | Self::MartinM2 => {
                let scan = if self == Self::MartinM1 {
                    146.432
                } else {
                    73.216
                };
                let gap = 0.572;
                let mut cursor = self.sync_ms() + gap;
                let g = Segment {
                    plane: Plane::G,
                    row_offset: 0,
                    start_ms: cursor,
                    duration_ms: scan,
                };
                cursor += scan + gap;
                let b = Segment {
                    plane: Plane::B,
                    row_offset: 0,
                    start_ms: cursor,
                    duration_ms: scan,
                };
                cursor += scan + gap;
                let r = Segment {
                    plane: Plane::R,
                    row_offset: 0,
                    start_ms: cursor,
                    duration_ms: scan,
                };
                vec![g, b, r]
            }
            Self::ScottieS1 | Self::ScottieS2 | Self::ScottieDx => {
                let scan = match self {
                    Self::ScottieS1 => 136.74,
                    Self::ScottieS2 => 86.564,
                    _ => 344.1,
                };
                // sync -> gap -> R -> gap -> gap -> G -> gap -> gap -> B -> gap
                vec![
                    Segment {
                        plane: Plane::R,
                        row_offset: 0,
                        start_ms: 10.5,
                        duration_ms: scan,
                    },
                    Segment {
                        plane: Plane::G,
                        row_offset: 0,
                        start_ms: 13.5 + scan,
                        duration_ms: scan,
                    },
                    Segment {
                        plane: Plane::B,
                        row_offset: 0,
                        start_ms: 16.5 + 2.0 * scan,
                        duration_ms: scan,
                    },
                ]
            }
            Self::Sc2_60
            | Self::Sc2_120
            | Self::Sc2_180
            | Self::P3
            | Self::P5
            | Self::P7
            | Self::Mc110N
            | Self::Mc140N
            | Self::Mc180N => {
                let (fp, bp, blank) = match self {
                    Self::Sc2_60 | Self::Sc2_120 | Self::Sc2_180 => (1.0, 1.0, 1.0),
                    Self::P3 => (2.1, 0.8, 2.5),
                    Self::P5 => (1.6, 1.6, 1.6),
                    Self::Mc110N | Self::Mc140N | Self::Mc180N => (0.0, 0.5, 0.0),
                    _ => (2.1, 2.1, 2.1),
                };
                let sync = self.sync_ms();
                let vis = (self.line_duration_ms() - fp - bp - 2.0 * blank - sync) / 3.0;
                let r_start = sync + bp;
                let g_start = r_start + vis + blank;
                let b_start = g_start + vis + blank;
                vec![
                    Segment {
                        plane: Plane::R,
                        row_offset: 0,
                        start_ms: r_start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::G,
                        row_offset: 0,
                        start_ms: g_start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::B,
                        row_offset: 0,
                        start_ms: b_start,
                        duration_ms: vis,
                    },
                ]
            }
            Self::Avt24 | Self::Avt90 | Self::Avt94 => {
                let sync = self.sync_ms();
                let fp = 0.8;
                let blank = 0.5;
                let vis = (self.line_duration_ms() - sync - fp - 2.0 * blank) / 3.0;
                let g_start = sync;
                let b_start = g_start + vis + blank;
                let r_start = b_start + vis + blank;
                vec![
                    Segment {
                        plane: Plane::G,
                        row_offset: 0,
                        start_ms: g_start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::B,
                        row_offset: 0,
                        start_ms: b_start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::R,
                        row_offset: 0,
                        start_ms: r_start,
                        duration_ms: vis,
                    },
                ]
            }
            Self::Bw8 | Self::Bw12 | Self::Fax480 => {
                let bp = match self {
                    Self::Bw8 => 0.5,
                    Self::Bw12 => 1.5,
                    _ => 0.0,
                };
                let fp = if self == Self::Fax480 { 0.0 } else { 0.5 };
                let visible = self.line_duration_ms() - self.sync_ms() - bp - fp;
                vec![Segment {
                    plane: Plane::Gray,
                    row_offset: 0,
                    start_ms: self.sync_ms() + bp,
                    duration_ms: visible,
                }]
            }
            Self::Robot36 => {
                let chroma = if line_index % 2 == 0 {
                    Plane::Cr
                } else {
                    Plane::Cb
                };
                vec![
                    Segment {
                        plane: Plane::Y,
                        row_offset: 0,
                        start_ms: 12.0,
                        duration_ms: 88.0,
                    },
                    Segment {
                        plane: chroma,
                        row_offset: 0,
                        start_ms: 106.0,
                        duration_ms: 44.0,
                    },
                ]
            }
            Self::Robot72 => vec![
                Segment {
                    plane: Plane::Y,
                    row_offset: 0,
                    start_ms: 12.0,
                    duration_ms: 138.0,
                },
                Segment {
                    plane: Plane::Cr,
                    row_offset: 0,
                    start_ms: 156.0,
                    duration_ms: 69.0,
                },
                Segment {
                    plane: Plane::Cb,
                    row_offset: 0,
                    start_ms: 231.0,
                    duration_ms: 69.0,
                },
            ],
            Self::Robot24 => {
                // Robot24 carries all three planes on every line: Y occupies
                // two of the four equal visible scan units and Cr/Cb one each
                // (QSSTV modem robot2 RX layout).
                let visible = (self.line_duration_ms() - 0.1 - 3.0 - 2.0 * 4.5 - 6.0) / 4.0;
                let y_start = 6.0 + 3.0;
                let cr_start = y_start + 2.0 * visible + 4.5;
                let cb_start = cr_start + visible + 4.5;
                vec![
                    Segment {
                        plane: Plane::Y,
                        row_offset: 0,
                        start_ms: y_start,
                        duration_ms: 2.0 * visible,
                    },
                    Segment {
                        plane: Plane::Cr,
                        row_offset: 0,
                        start_ms: cr_start,
                        duration_ms: visible,
                    },
                    Segment {
                        plane: Plane::Cb,
                        row_offset: 0,
                        start_ms: cb_start,
                        duration_ms: visible,
                    },
                ]
            }
            Self::Mp73 | Self::Mp115 | Self::Mp140 | Self::Mp175 => {
                let sync = self.sync_ms();
                let bp = 1.0;
                let vis = (self.line_duration_ms() - bp - sync) / 4.0;
                let start = sync + bp;
                vec![
                    Segment {
                        plane: Plane::Y,
                        row_offset: 0,
                        start_ms: start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Cr,
                        row_offset: 0,
                        start_ms: start + vis,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Cb,
                        row_offset: 0,
                        start_ms: start + 2.0 * vis,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Y,
                        row_offset: 1,
                        start_ms: start + 3.0 * vis,
                        duration_ms: vis,
                    },
                ]
            }
            Self::Mr73
            | Self::Mr90
            | Self::Mr115
            | Self::Mr140
            | Self::Mr175
            | Self::Ml180
            | Self::Ml240
            | Self::Ml280
            | Self::Ml320 => {
                let sync = self.sync_ms();
                let (fp, bp, blank) = match self {
                    Self::Ml180 | Self::Ml240 => (0.5, 0.5, 0.5),
                    _ => (0.0, 1.0, 0.0),
                };
                let vis = (self.line_duration_ms() - fp - bp - 2.0 * blank - sync) / 4.0;
                let y_start = sync + bp;
                let cr_start = y_start + 2.0 * vis + blank;
                let cb_start = cr_start + vis + blank;
                vec![
                    Segment {
                        plane: Plane::Y,
                        row_offset: 0,
                        start_ms: y_start,
                        duration_ms: 2.0 * vis,
                    },
                    Segment {
                        plane: Plane::Cr,
                        row_offset: 0,
                        start_ms: cr_start,
                        duration_ms: vis,
                    },
                    Segment {
                        plane: Plane::Cb,
                        row_offset: 0,
                        start_ms: cb_start,
                        duration_ms: vis,
                    },
                ]
            }
            _ => {
                let scan = match self {
                    Self::Pd50 => 320.0 * 0.286,
                    Self::Pd90 => 320.0 * 0.532,
                    Self::Pd120 => 640.0 * 0.19,
                    Self::Pd160 => 512.0 * 0.382,
                    Self::Pd180 => 640.0 * 0.286,
                    Self::Pd240 => 640.0 * 0.382,
                    _ => 800.0 * 0.286,
                };
                vec![
                    Segment {
                        plane: Plane::Y,
                        row_offset: 0,
                        start_ms: 22.08,
                        duration_ms: scan,
                    },
                    Segment {
                        plane: Plane::Cr,
                        row_offset: 0,
                        start_ms: 22.08 + scan,
                        duration_ms: scan,
                    },
                    Segment {
                        plane: Plane::Cb,
                        row_offset: 0,
                        start_ms: 22.08 + 2.0 * scan,
                        duration_ms: scan,
                    },
                    Segment {
                        plane: Plane::Y,
                        row_offset: 1,
                        start_ms: 22.08 + 3.0 * scan,
                        duration_ms: scan,
                    },
                ]
            }
        }
    }
}

/// Every SSTV mode the codec knows, in a stable order for CLI and UI lists.
pub const ALL_MODES: &[SstvMode] = &[
    SstvMode::MartinM1,
    SstvMode::MartinM2,
    SstvMode::ScottieS1,
    SstvMode::ScottieS2,
    SstvMode::ScottieDx,
    SstvMode::Sc2_60,
    SstvMode::Sc2_120,
    SstvMode::Sc2_180,
    SstvMode::Robot24,
    SstvMode::Robot36,
    SstvMode::Robot72,
    SstvMode::Bw8,
    SstvMode::Bw12,
    SstvMode::Fax480,
    SstvMode::Avt24,
    SstvMode::Avt90,
    SstvMode::Avt94,
    SstvMode::P3,
    SstvMode::P5,
    SstvMode::P7,
    SstvMode::Pd50,
    SstvMode::Pd90,
    SstvMode::Pd120,
    SstvMode::Pd160,
    SstvMode::Pd180,
    SstvMode::Pd240,
    SstvMode::Pd290,
    SstvMode::Mp73,
    SstvMode::Mp115,
    SstvMode::Mp140,
    SstvMode::Mp175,
    SstvMode::Mr73,
    SstvMode::Mr90,
    SstvMode::Mr115,
    SstvMode::Mr140,
    SstvMode::Mr175,
    SstvMode::Ml180,
    SstvMode::Ml240,
    SstvMode::Ml280,
    SstvMode::Ml320,
    SstvMode::Mp73N,
    SstvMode::Mp110N,
    SstvMode::Mp140N,
    SstvMode::Mc110N,
    SstvMode::Mc140N,
    SstvMode::Mc180N,
];

fn normalize_mode_name(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// Resolve a human mode name such as `"Martin M1"` or `"martin-m1"`.
pub fn mode_from_name(name: &str) -> Option<SstvMode> {
    let wanted = normalize_mode_name(name);
    ALL_MODES
        .iter()
        .copied()
        .find(|mode| normalize_mode_name(mode.name()) == wanted)
}

/// Measurements collected while decoding one SSTV picture (or a partial
/// picture).  Used by the CLI, SDR Studio diagnostics and tests.
#[derive(Clone, Debug)]
pub struct SstvDiagnostics {
    /// Measured VIS leader frequency (nominal 1900 Hz), or 0 if unknown.
    pub leader_hz: f32,
    /// Frequency correction applied to tone decoding, Hz (measured offset
    /// from the 1900 Hz VIS leader plus any manual offset).
    pub frequency_offset_hz: f32,
    /// Estimated sync-to-sync line period, ms (nominal if no estimate yet).
    pub line_period_ms: f32,
    /// Nominal per-sync line period for the mode, ms.
    pub nominal_line_period_ms: f32,
    /// Measured/nominal line-period ratio (slant/skew estimate).
    pub slant_ratio: f32,
    /// RMS timing jitter around the fitted period (slant removed), ms.
    pub sync_jitter_ms: f32,
    /// Sync groups skipped due to missing/timed-out sync pulses.
    pub missed_syncs: u32,
    /// Per-sync-group period error relative to nominal, ms.
    pub line_sync_error_ms: Vec<f32>,
    /// Per-sync-group contrast/quality estimate, 0..1.
    pub line_quality: Vec<f32>,
}

impl Default for SstvDiagnostics {
    fn default() -> Self {
        Self {
            leader_hz: 0.0,
            frequency_offset_hz: 0.0,
            line_period_ms: 0.0,
            nominal_line_period_ms: 0.0,
            slant_ratio: 1.0,
            sync_jitter_ms: 0.0,
            missed_syncs: 0,
            line_sync_error_ms: Vec::new(),
            line_quality: Vec::new(),
        }
    }
}

impl SstvDiagnostics {
    fn for_mode(mode: SstvMode) -> Self {
        let nominal = mode.line_duration_ms() as f32;
        Self {
            line_period_ms: nominal,
            nominal_line_period_ms: nominal,
            ..Self::default()
        }
    }

    fn refresh_stats(&mut self) {
        self.slant_ratio = if self.nominal_line_period_ms > 0.0 {
            self.line_period_ms / self.nominal_line_period_ms
        } else {
            1.0
        };
        if self.line_sync_error_ms.is_empty() {
            self.sync_jitter_ms = 0.0;
        } else {
            let n = self.line_sync_error_ms.len() as f64;
            let mean = self
                .line_sync_error_ms
                .iter()
                .map(|v| *v as f64)
                .sum::<f64>()
                / n;
            let var = self
                .line_sync_error_ms
                .iter()
                .map(|v| {
                    let d = *v as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            self.sync_jitter_ms = var.sqrt() as f32;
        }
    }
}

/// Decoder tuning options (all optional; defaults match the previous fixed
/// behaviour with calibration and slant correction enabled).
#[derive(Clone, Debug)]
pub struct SstvOptions {
    /// Decode as this mode without waiting for a VIS header.
    pub mode: Option<SstvMode>,
    /// Estimate the receiver/passband frequency offset from the VIS leader.
    pub auto_calibrate: bool,
    /// Manual frequency offset in Hz (positive = received tones are high).
    pub frequency_offset_hz: f32,
    /// Scale per-line pixel timing using the measured sync period.
    pub slant_correction: bool,
    /// Emit a partial picture after this many missed line periods without a
    /// sync pulse (default 2.5; 0 disables the timeout).
    pub sync_timeout_lines: f64,
}

impl Default for SstvOptions {
    fn default() -> Self {
        Self {
            mode: None,
            auto_calibrate: true,
            frequency_offset_hz: 0.0,
            slant_correction: true,
            sync_timeout_lines: 2.5,
        }
    }
}

/// A decoded SSTV picture in RGB888 row-major order.
#[derive(Clone, Debug)]
pub struct SstvImage {
    /// Seconds from the start of the stream to the VIS leader.
    pub time_s: f64,
    pub mode: SstvMode,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// False when the picture was cut short by a timeout or end of stream.
    pub complete: bool,
    /// Trailing 45.45-baud FSK callsign ID associated with this picture,
    /// when the receiver paired one (empty when none was heard).
    pub callsign: Option<String>,
    /// Signal/timing measurements for this picture.
    pub diagnostics: SstvDiagnostics,
}

impl SstvImage {
    /// Build an RGB image for `mode`, validating the buffer length.
    pub fn from_rgb(mode: SstvMode, rgb: Vec<u8>) -> Result<Self, String> {
        let expected = mode.width() * mode.height() * 3;
        if rgb.len() != expected {
            return Err(format!(
                "{} needs {}x{} RGB ({} bytes), got {} bytes",
                mode.name(),
                mode.width(),
                mode.height(),
                expected,
                rgb.len()
            ));
        }
        Ok(Self {
            time_s: 0.0,
            mode,
            width: mode.width(),
            height: mode.height(),
            rgb,
            complete: true,
            callsign: None,
            diagnostics: SstvDiagnostics::for_mode(mode),
        })
    }

    /// A black picture of the mode's geometry, ready for the encoder.
    pub fn blank(mode: SstvMode) -> Self {
        Self {
            time_s: 0.0,
            mode,
            width: mode.width(),
            height: mode.height(),
            rgb: vec![0; mode.width() * mode.height() * 3],
            complete: true,
            callsign: None,
            diagnostics: SstvDiagnostics::for_mode(mode),
        }
    }
}

/// Serialisable summary of a decoded picture for CLI JSON output.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SstvDecodeSummary {
    pub mode: String,
    pub width: usize,
    pub height: usize,
    pub time_s: f64,
    pub complete: bool,
    pub callsign: Option<String>,
    pub vis: String,
    pub extended_vis: bool,
    pub narrow_vis: bool,
    pub leader_hz: f32,
    pub frequency_offset_hz: f32,
    pub line_period_ms: f32,
    pub nominal_line_period_ms: f32,
    pub slant_ratio: f32,
    pub sync_jitter_ms: f32,
    pub missed_syncs: u32,
    pub lines_recorded: usize,
    pub image_duration_s: f64,
}

impl From<&SstvImage> for SstvDecodeSummary {
    fn from(image: &SstvImage) -> Self {
        let d = &image.diagnostics;
        let vis = if let Some(code) = image.mode.narrow_vis_code() {
            format!("0x{code:06X}")
        } else if image.mode.is_extended_vis() {
            format!("0x{:04X}", image.mode.vis_code16())
        } else {
            format!("0x{:02X}", image.mode.vis_code())
        };
        Self {
            mode: image.mode.name().to_owned(),
            width: image.width,
            height: image.height,
            time_s: image.time_s,
            complete: image.complete,
            callsign: image.callsign.clone(),
            vis,
            extended_vis: image.mode.is_extended_vis(),
            narrow_vis: image.mode.narrow_vis_code().is_some(),
            leader_hz: d.leader_hz,
            frequency_offset_hz: d.frequency_offset_hz,
            line_period_ms: d.line_period_ms,
            nominal_line_period_ms: d.nominal_line_period_ms,
            slant_ratio: d.slant_ratio,
            sync_jitter_ms: d.sync_jitter_ms,
            missed_syncs: d.missed_syncs,
            lines_recorded: d.line_quality.len(),
            image_duration_s: image.mode.image_duration_ms() / 1000.0,
        }
    }
}

/// Options for the SSTV audio encoder.
#[derive(Clone, Debug)]
pub struct SstvEncodeOptions {
    /// Append a 45.45-baud FSK callsign ID tag after the picture.
    pub callsign: Option<String>,
    /// Prepend an AVT 16-bit digital header word (AVT modes only).
    pub avt_header: Option<u16>,
    /// Peak tone amplitude relative to full scale.
    pub amplitude: f32,
    /// Leading/trailing silence in milliseconds.
    pub lead_silence_ms: f64,
    pub trail_silence_ms: f64,
}

impl Default for SstvEncodeOptions {
    fn default() -> Self {
        Self {
            callsign: None,
            avt_header: None,
            amplitude: 0.5,
            lead_silence_ms: 0.0,
            trail_silence_ms: 0.0,
        }
    }
}

#[derive(Clone)]
enum Planes {
    Rgb(Vec<u8>),
    Gray(Vec<u8>),
    Ycbcr {
        y: Vec<u8>,
        cb: Vec<u8>,
        cr: Vec<u8>,
    },
}

impl Planes {
    fn new(mode: SstvMode) -> Self {
        let pixels = mode.width() * mode.height();
        if mode.is_gray() {
            Self::Gray(vec![0; pixels])
        } else if mode.is_ycbcr() {
            Self::Ycbcr {
                y: vec![0; pixels],
                cb: vec![0; pixels],
                cr: vec![0; pixels],
            }
        } else {
            Self::Rgb(vec![0; pixels * 3])
        }
    }

    fn write(&mut self, plane: Plane, row: usize, col: usize, width: usize, value: u8) {
        let index = row * width + col;
        match (self, plane) {
            (Self::Rgb(buf), Plane::R) => buf[index * 3] = value,
            (Self::Rgb(buf), Plane::G) => buf[index * 3 + 1] = value,
            (Self::Rgb(buf), Plane::B) => buf[index * 3 + 2] = value,
            (Self::Ycbcr { y, .. }, Plane::Y) => y[index] = value,
            (Self::Ycbcr { cb, .. }, Plane::Cb) => cb[index] = value,
            (Self::Ycbcr { cr, .. }, Plane::Cr) => cr[index] = value,
            (Self::Gray(buf), Plane::Gray) => buf[index] = value,
            _ => {}
        }
    }

    fn finish(self, mode: SstvMode) -> Vec<u8> {
        match self {
            Self::Rgb(buf) => buf,
            Self::Gray(gray) => {
                let mut rgb = vec![0u8; gray.len() * 3];
                for (i, &g) in gray.iter().enumerate() {
                    rgb[i * 3] = g;
                    rgb[i * 3 + 1] = g;
                    rgb[i * 3 + 2] = g;
                }
                rgb
            }
            Self::Ycbcr { y, cb, cr } => {
                let width = mode.width();
                let height = mode.height();
                let mut rgb = vec![0u8; width * height * 3];
                for row in 0..height {
                    let cb_row = if mode == SstvMode::Robot36 {
                        // Robot 36 alternates Cr on even lines and Cb on odd
                        // lines; pair each two lines' chroma with each Y.
                        row & !1
                    } else if mode.lines_per_sync() == 2 {
                        row & !1
                    } else {
                        row
                    };
                    let cr_row = cb_row;
                    for col in 0..width {
                        let yy = y[row * width + col] as f32;
                        let cbv = if mode == SstvMode::Robot36 {
                            let odd_row = (cb_row + 1).min(height - 1);
                            cb[odd_row * width + col] as f32 - 128.0
                        } else {
                            cb[cb_row * width + col] as f32 - 128.0
                        };
                        let crv = cr[cr_row * width + col] as f32 - 128.0;
                        let r = yy + 1.402 * crv;
                        let g = yy - 0.344_136 * cbv - 0.714_136 * crv;
                        let b = yy + 1.772 * cbv;
                        let out = (row * width + col) * 3;
                        rgb[out] = r.round().clamp(0.0, 255.0) as u8;
                        rgb[out + 1] = g.round().clamp(0.0, 255.0) as u8;
                        rgb[out + 2] = b.round().clamp(0.0, 255.0) as u8;
                    }
                }
                rgb
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Idle,
    Leader1 { start: u64 },
    Break { sync_enter: Option<u64>, leader_start: u64 },
    Leader2 { start: u64 },
    VisBits { start_bit: u64, due: u64 },
    VisBitsLong { start_bit: u64, due: u64 },
    Decode,
}

#[derive(Clone, Copy)]
struct PendingLine {
    sync_start: f64,
    due: u64,
    row_base: usize,
    scale: f64,
}

#[derive(Clone, Copy)]
enum NarrowVisState {
    Idle,
    Leader { start: u64 },
    Wait2100 { since: u64 },
    In2100 { start: u64 },
    Sync { start: u64 },
    Bits { next: f64, idx: u32, symbol: u32 },
}

pub struct SstvDecoder {
    sample_rate: f64,
    osc: (f32, f32),
    rot: (f32, f32),
    osc_count: u32,
    lp_i: [Biquad; 2],
    lp_q: [Biquad; 2],
    last: (f32, f32),
    freq_ring: Vec<f32>,
    ring_mask: usize,
    smooth: f32,
    total_samples: u64,
    state: State,
    mode: Option<SstvMode>,
    planes: Option<Planes>,
    lines_done: usize,
    pending: Option<PendingLine>,
    sync_active: bool,
    sync_run_start: u64,
    sync_last_true: u64,
    leader_start_time: f64,
    narrow_state: NarrowVisState,
    narrow_leader_time: f64,
    options: SstvOptions,
    cal_offset: f32,
    leader_hz: f32,
    leader_freq_sum: f64,
    leader_freq_n: u64,
    line_period_est_ms: f64,
    last_sync_start_sample: Option<f64>,
    last_sync_activity: u64,
    /// First sample of a brief leader-band dropout, used to debounce noise
    /// glitches out of the VIS leader / break state machine.
    leader_drop: Option<u64>,
    diag: SstvDiagnostics,
}

/// Current decoding stage, for live progress displays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SstvStage {
    #[default]
    Idle,
    Leader,
    Vis,
    Image,
}

/// Coarse decoding progress for a live SSTV channel.
#[derive(Clone, Copy, Debug)]
pub struct SstvProgress {
    pub stage: SstvStage,
    pub mode: Option<SstvMode>,
    /// Sync groups (rows / lines_per_sync) written so far.
    pub rows_done: usize,
    pub height: usize,
}

impl SstvDecoder {
    pub fn new(sample_rate: f64) -> Self {
        Self::with_options(sample_rate, SstvOptions::default())
    }

    pub fn with_options(sample_rate: f64, options: SstvOptions) -> Self {
        let sample_rate = sample_rate.max(8_000.0);
        let w = 2.0 * std::f64::consts::PI * 1700.0 / sample_rate;
        let ring_len = ((sample_rate * 2.5).ceil() as usize)
            .next_power_of_two()
            .max(4096);
        let lp = || {
            [
                Biquad::lowpass(sample_rate, 1200.0, 0.707),
                Biquad::lowpass(sample_rate, 1200.0, 0.707),
            ]
        };
        let mut decoder = Self {
            sample_rate,
            osc: (1.0, 0.0),
            rot: (w.cos() as f32, w.sin() as f32),
            osc_count: 0,
            lp_i: lp(),
            lp_q: lp(),
            last: (0.0, 0.0),
            freq_ring: vec![1700.0; ring_len],
            ring_mask: ring_len - 1,
            smooth: 1700.0,
            total_samples: 0,
            state: State::Idle,
            mode: None,
            planes: None,
            lines_done: 0,
            pending: None,
            sync_active: false,
            sync_run_start: 0,
            sync_last_true: 0,
            leader_start_time: 0.0,
            narrow_state: NarrowVisState::Idle,
            narrow_leader_time: 0.0,
            options: options.clone(),
            cal_offset: 0.0,
            leader_hz: 0.0,
            leader_freq_sum: 0.0,
            leader_freq_n: 0,
            line_period_est_ms: 0.0,
            last_sync_start_sample: None,
            last_sync_activity: 0,
            leader_drop: None,
            diag: SstvDiagnostics::default(),
        };
        if let Some(mode) = options.mode {
            decoder.lock_mode(mode, 0.0);
        }
        decoder
    }

    /// Replace tuning options; an explicit mode override re-locks the decoder
    /// when it differs from the current mode.
    pub fn set_options(&mut self, options: SstvOptions) {
        let mode_changed = options.mode != self.options.mode;
        self.options = options;
        if mode_changed {
            self.reset_after_image();
            self.state = State::Idle;
            if let Some(mode) = self.options.mode {
                self.lock_mode(mode, self.total_samples as f64 / self.sample_rate);
            }
        }
    }

    /// Return the current tuning options.
    pub fn options(&self) -> &SstvOptions {
        &self.options
    }

    fn tone_correction(&self) -> f32 {
        self.cal_offset + self.options.frequency_offset_hz
    }

    /// Lock to a known mode and begin decoding image lines (skipping VIS).
    fn lock_mode(&mut self, mode: SstvMode, time_s: f64) {
        self.mode = Some(mode);
        self.planes = Some(Planes::new(mode));
        self.lines_done = 0;
        self.pending = None;
        self.sync_active = false;
        self.leader_start_time = time_s;
        self.diag = SstvDiagnostics::for_mode(mode);
        self.line_period_est_ms = 0.0;
        self.last_sync_start_sample = None;
        self.last_sync_activity = self.total_samples;
        self.leader_drop = None;
        self.state = State::Decode;
    }

    fn reset_after_image(&mut self) {
        self.mode = None;
        self.planes = None;
        self.lines_done = 0;
        self.pending = None;
        self.sync_active = false;
        self.narrow_state = NarrowVisState::Idle;
        self.leader_freq_sum = 0.0;
        self.leader_freq_n = 0;
        self.line_period_est_ms = 0.0;
        self.last_sync_start_sample = None;
        self.leader_drop = None;
        self.diag = SstvDiagnostics::default();
    }

    fn finish_leader_calibration(&mut self) {
        if self.leader_freq_n > 0 {
            self.leader_hz = (self.leader_freq_sum / self.leader_freq_n as f64) as f32
                - self.options.frequency_offset_hz;
            if self.options.auto_calibrate {
                self.cal_offset = (self.leader_hz - 1900.0).clamp(-160.0, 160.0);
            }
        }
        self.leader_freq_sum = 0.0;
        self.leader_freq_n = 0;
    }

    fn current_diagnostics(&self, mode: SstvMode) -> SstvDiagnostics {
        let mut diag = self.diag.clone();
        diag.nominal_line_period_ms = mode.line_duration_ms() as f32;
        diag.line_period_ms = if self.line_period_est_ms > 0.0 {
            self.line_period_est_ms as f32
        } else {
            diag.nominal_line_period_ms
        };
        diag.leader_hz = self.leader_hz;
        diag.frequency_offset_hz = self.tone_correction();
        diag.refresh_stats();
        diag
    }

    fn take_image(&mut self, complete: bool) -> Option<SstvImage> {
        let mode = self.mode?;
        let planes = self.planes.take()?;
        let rgb = planes.finish(mode);
        let diagnostics = self.current_diagnostics(mode);
        self.mode = None;
        Some(SstvImage {
            time_s: self.leader_start_time,
            mode,
            width: mode.width(),
            height: mode.height(),
            rgb,
            complete,
            callsign: None,
            diagnostics,
        })
    }

    /// Emit the current picture (complete or timed out) and reset to Idle,
    /// or re-lock to a configured manual mode for the next picture.
    fn emit_current(&mut self, complete: bool, out: &mut Vec<SstvImage>) {
        if let Some(image) = self.take_image(complete) {
            out.push(image);
        }
        self.reset_after_image();
        self.state = State::Idle;
        if let Some(mode) = self.options.mode {
            self.lock_mode(mode, self.total_samples as f64 / self.sample_rate);
        }
    }

    /// Clone the picture built so far (rows beyond those received remain
    /// dark).  Useful for live previews; returns `None` before image lines
    /// start or when idle.
    pub fn snapshot(&self) -> Option<SstvImage> {
        let mode = self.mode?;
        let planes = self.planes.as_ref()?.clone();
        let rgb = planes.finish(mode);
        Some(SstvImage {
            time_s: self.leader_start_time,
            mode,
            width: mode.width(),
            height: mode.height(),
            rgb,
            complete: false,
            callsign: None,
            diagnostics: self.current_diagnostics(mode),
        })
    }

    /// Current decoding stage and progress.
    pub fn progress(&self) -> SstvProgress {
        let stage = match self.state {
            State::Decode => SstvStage::Image,
            State::Idle => match self.narrow_state {
                NarrowVisState::Idle => SstvStage::Idle,
                NarrowVisState::Leader { .. }
                | NarrowVisState::Wait2100 { .. }
                | NarrowVisState::In2100 { .. }
                | NarrowVisState::Sync { .. } => SstvStage::Leader,
                NarrowVisState::Bits { .. } => SstvStage::Vis,
            },
            State::Leader1 { .. } | State::Break { .. } | State::Leader2 { .. } => SstvStage::Leader,
            State::VisBits { .. } | State::VisBitsLong { .. } => SstvStage::Vis,
        };
        let height = self.mode.map_or(0, |m| m.height());
        SstvProgress {
            stage,
            mode: self.mode,
            rows_done: self.lines_done,
            height,
        }
    }

    fn update_narrow_vis(&mut self, smooth: f32, t: u64, fs: f64) -> Option<SstvMode> {
        let adj = smooth - self.tone_correction();
        let in1900 = (1800.0..=2000.0).contains(&adj);
        let in2100 = adj > 2000.0 && adj <= 2200.0;
        let bit = fs * 0.022;
        let mut result = None;
        match self.narrow_state {
            NarrowVisState::Idle => {
                if in1900 {
                    self.narrow_state = NarrowVisState::Leader { start: t };
                    self.narrow_leader_time = t.saturating_sub(1) as f64 / fs;
                    self.leader_freq_sum = 0.0;
                    self.leader_freq_n = 0;
                    self.cal_offset = 0.0;
                    self.leader_hz = 0.0;
                }
            }
            NarrowVisState::Leader { start } => {
                if in1900 {
                    self.leader_freq_sum += smooth as f64;
                    self.leader_freq_n += 1;
                } else {
                    let dur = (t.saturating_sub(start)) as f64 / fs;
                    if (0.200..0.400).contains(&dur) {
                        self.finish_leader_calibration();
                        self.narrow_state = NarrowVisState::Wait2100 { since: t };
                    } else {
                        self.leader_freq_sum = 0.0;
                        self.leader_freq_n = 0;
                        self.narrow_state = NarrowVisState::Idle;
                    }
                }
            }
            NarrowVisState::Wait2100 { since } => {
                if in2100 {
                    self.narrow_state = NarrowVisState::In2100 { start: t };
                } else if (t.saturating_sub(since)) as f64 > fs * 0.050 {
                    self.narrow_state = NarrowVisState::Idle;
                }
            }
            NarrowVisState::In2100 { start } => {
                if !in2100 {
                    let dur = (t.saturating_sub(start)) as f64 / fs;
                    if (0.050..=0.200).contains(&dur) {
                        self.narrow_state = NarrowVisState::Sync { start: t };
                    } else {
                        self.narrow_state = NarrowVisState::Idle;
                    }
                }
            }
            NarrowVisState::Sync { start } => {
                let elapsed = (t.saturating_sub(start)) as f64;
                if elapsed >= bit * 0.5 && elapsed < bit * 1.0 && !in1900 {
                    self.narrow_state = NarrowVisState::Idle;
                    return None;
                }
                if elapsed >= bit * 1.5 {
                    if !in1900 {
                        self.narrow_state = NarrowVisState::Idle;
                        return None;
                    }
                    self.narrow_state = NarrowVisState::Bits {
                        next: start as f64 + bit * 1.5,
                        idx: 0,
                        symbol: 0,
                    };
                }
            }
            NarrowVisState::Bits { next, idx, symbol } => {
                let mut next = next;
                let mut idx = idx;
                let mut symbol = symbol;
                let mut done = false;
                if t as f64 >= next {
                    if adj < 2000.0 {
                        symbol |= 1 << idx;
                    }
                    idx += 1;
                    next += bit;
                    if idx == 24 {
                        if let Some(mode) = SstvMode::from_narrow_vis(symbol) {
                            result = Some(mode);
                        }
                        done = true;
                    }
                }
                self.narrow_state = if done {
                    NarrowVisState::Idle
                } else {
                    NarrowVisState::Bits { next, idx, symbol }
                };
            }
        }
        result
    }

    fn average_freq(&self, center: f64, half_window: f64) -> f32 {
        let start = ((center - half_window).floor() as i64).max(0);
        let end = ((center + half_window).ceil() as i64).min(self.total_samples as i64 - 1);
        if start > end {
            return 1700.0;
        }
        let mut sum = 0.0f32;
        for i in start..=end {
            sum += self.freq_ring[(i as usize) & self.ring_mask];
        }
        sum / (end - start + 1) as f32
    }

    fn classify(freq: f32) -> u8 {
        // 0 = other/video, 1 = leader (1900), 2 = sync/1200 band.
        if (1800.0..=2000.0).contains(&freq) {
            1
        } else if (1120.0..=1280.0).contains(&freq) {
            2
        } else {
            0
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<SstvImage> {
        let mut out = Vec::new();
        let fs = self.sample_rate;
        let smooth_alpha = (1.0 - (-2.0 * std::f64::consts::PI * 350.0 / fs).exp()) as f32;
        for &sample in samples {
            let n = self.total_samples;
            // Mix down around 1700 Hz.
            let base_re = sample * self.osc.0;
            let base_im = -sample * self.osc.1;
            let next = (
                self.osc.0 * self.rot.0 - self.osc.1 * self.rot.1,
                self.osc.0 * self.rot.1 + self.osc.1 * self.rot.0,
            );
            self.osc = next;
            self.osc_count += 1;
            if self.osc_count >= 4096 {
                self.osc_count = 0;
                let norm = (self.osc.0 * self.osc.0 + self.osc.1 * self.osc.1).sqrt();
                if norm > 1e-12 {
                    self.osc.0 /= norm;
                    self.osc.1 /= norm;
                }
            }
            let mut yi = base_re;
            let mut yq = base_im;
            for stage in &mut self.lp_i {
                yi = stage.process(yi);
            }
            for stage in &mut self.lp_q {
                yq = stage.process(yq);
            }
            let product_re = yi * self.last.0 + yq * self.last.1;
            let product_im = yq * self.last.0 - yi * self.last.1;
            self.last = (yi, yq);
            let angle = product_im.atan2(product_re);
            let freq = 1700.0 + angle * (fs as f32 / (2.0 * std::f32::consts::PI));
            self.freq_ring[(n as usize) & self.ring_mask] = freq;
            self.smooth += (freq - self.smooth) * smooth_alpha;
            self.total_samples += 1;
            let t = self.total_samples;
            let smooth = self.smooth;
            let region = Self::classify(smooth - self.tone_correction());
            let ms = |ms: f64| (ms * fs / 1000.0) as u64;
            match self.state {
                State::Idle => {
                    if region == 1 {
                        self.state = State::Leader1 { start: t };
                        self.leader_start_time = (n as f64) / fs;
                        self.leader_freq_sum = 0.0;
                        self.leader_freq_n = 0;
                        self.cal_offset = 0.0;
                        self.leader_hz = 0.0;
                        self.leader_drop = None;
                    }
                }
                State::Leader1 { start } => {
                    if region == 1 {
                        self.leader_drop = None;
                    } else {
                        // Debounce brief noise dropouts out of the leader;
                        // only treat it as ended once it stays outside the
                        // 1900 Hz band for ~1.5 ms.
                        let drop = *self.leader_drop.get_or_insert(t);
                        if t.saturating_sub(drop) >= ms(1.5) {
                            let dur = drop.saturating_sub(start);
                            self.leader_drop = None;
                            if dur >= ms(150.0) && dur <= ms(520.0) {
                                self.state = State::Break {
                                    sync_enter: None,
                                    leader_start: start,
                                };
                            } else {
                                self.state = State::Idle;
                            }
                        }
                    }
                }
                State::Break {
                    sync_enter,
                    leader_start,
                } => {
                    let mut sync_enter = sync_enter;
                    if region == 2 && sync_enter.is_none() {
                        sync_enter = Some(t);
                    }
                    if region == 1 {
                        let ok = sync_enter.is_some_and(|s| {
                            let d = t.saturating_sub(s);
                            let leader_dur = s.saturating_sub(leader_start);
                            d >= ms(4.0)
                                && d <= ms(45.0)
                                && leader_dur >= ms(150.0)
                                && leader_dur <= ms(520.0)
                        });
                        if ok {
                            self.state = State::Leader2 { start: t };
                            self.leader_freq_sum = 0.0;
                            self.leader_freq_n = 0;
                            self.leader_drop = None;
                        } else if t.saturating_sub(leader_start) <= ms(520.0) {
                            // A noise glitch briefly left the leader band;
                            // resume the same leader instead of giving up.
                            self.state = State::Leader1 { start: leader_start };
                            self.leader_drop = None;
                        } else {
                            self.state = State::Idle;
                        }
                    } else if sync_enter.is_some_and(|s| t.saturating_sub(s) > ms(60.0)) {
                        self.state = State::Idle;
                    } else {
                        self.state = State::Break {
                            sync_enter,
                            leader_start,
                        };
                    }
                }
                State::Leader2 { start } => {
                    if region == 1 {
                        self.leader_freq_sum += smooth as f64;
                        self.leader_freq_n += 1;
                        self.leader_drop = None;
                    } else {
                        let drop = *self.leader_drop.get_or_insert(t);
                        if t.saturating_sub(drop) >= ms(1.5) {
                            let dur = drop.saturating_sub(start);
                            self.leader_drop = None;
                            if dur >= ms(150.0) && dur <= ms(520.0) {
                                self.finish_leader_calibration();
                                let start_bit = drop;
                                let due = start_bit + ms(285.0) + ms(5.0);
                                self.state = State::VisBits { start_bit, due };
                            } else {
                                self.leader_freq_sum = 0.0;
                                self.leader_freq_n = 0;
                                self.state = State::Idle;
                            }
                        }
                    }
                }
                State::VisBits { start_bit, due } => {
                    if t >= due {
                        let corr = self.tone_correction();
                        let mut bits = [0u8; 8];
                        let mut ones = 0u32;
                        for (k, slot) in bits.iter_mut().enumerate() {
                            let center = start_bit as f64 + (45.0 + 30.0 * k as f64) * fs / 1000.0;
                            let avg = self.average_freq(center, 0.004 * fs) - corr;
                            let bit = u8::from(avg < FREQ_SYNC);
                            *slot = bit;
                            ones += bit as u32;
                        }
                        let stop_center = start_bit as f64 + 285.0 * fs / 1000.0;
                        let stop_freq = self.average_freq(stop_center, 0.005 * fs) - corr;
                        let stop_ok = (stop_freq - FREQ_SYNC).abs() <= 80.0;
                        let parity_ok = ones % 2 == 0;
                        let mut code = 0u8;
                        for (k, bit) in bits.iter().take(7).enumerate() {
                            if *bit != 0 {
                                code |= 1 << k;
                            }
                        }
                        if stop_ok
                            && parity_ok
                            && let Some(mode) = SstvMode::from_vis(code)
                        {
                            let start_time = self.leader_start_time;
                            self.lock_mode(mode, start_time);
                        } else {
                            self.state = State::VisBitsLong {
                                start_bit,
                                due: start_bit + ms(530.0) + ms(5.0),
                            };
                        }
                    }
                }
                State::VisBitsLong { start_bit, due } => {
                    if t >= due {
                        let corr = self.tone_correction();
                        let mut code = 0u16;
                        let mut ones = 0u32;
                        for k in 0..16 {
                            let center = start_bit as f64 + (45.0 + 30.0 * k as f64) * fs / 1000.0;
                            let avg = self.average_freq(center, 0.004 * fs) - corr;
                            let bit = avg < FREQ_SYNC;
                            if bit {
                                code |= 1 << k;
                                ones += 1;
                            }
                        }
                        let stop_center = start_bit as f64 + 525.0 * fs / 1000.0;
                        let stop_freq = self.average_freq(stop_center, 0.005 * fs) - corr;
                        let stop_ok = (stop_freq - FREQ_SYNC).abs() <= 80.0;
                        if stop_ok
                            && ones % 2 == 0
                            && let Some(mode) = SstvMode::from_vis16(code)
                        {
                            let start_time = self.leader_start_time;
                            self.lock_mode(mode, start_time);
                        } else {
                            self.state = State::Idle;
                        }
                    }
                }
                State::Decode => {
                    // Flush a due line before looking for the next sync.
                    if let Some(pending) = self.pending
                        && t >= pending.due
                    {
                        self.pending = None;
                        self.process_line(pending, &mut out);
                        if self.mode.is_none() {
                            self.state = State::Idle;
                            continue;
                        }
                    }
                    // Partial-picture timeout: emit what we have after
                    // several missed line periods so a signal drop does not
                    // leave the decoder stuck until the next VIS header.
                    if self.options.sync_timeout_lines > 0.0
                        && self.lines_done > 0
                        && self.pending.is_none()
                        && !self.sync_active
                        && let Some(mode) = self.mode
                    {
                        let nominal = mode.line_duration_ms();
                        let limit =
                            nominal * self.options.sync_timeout_lines * fs / 1000.0;
                        if t.saturating_sub(self.last_sync_activity) as f64 > limit {
                            self.emit_current(false, &mut out);
                            continue;
                        }
                    }
                    let sync_now = match self.mode {
                        Some(m) if m.is_narrow() => {
                            (smooth - self.tone_correction() - m.sync_freq()).abs() <= 70.0
                        }
                        _ => region == 2,
                    };
                    if !self.sync_active && sync_now {
                        self.sync_active = true;
                        self.sync_run_start = t;
                        self.sync_last_true = t;
                    } else if self.sync_active {
                        if sync_now {
                            self.sync_last_true = t;
                        } else if t.saturating_sub(self.sync_last_true) >= ms(1.0).max(2) {
                        // Require the sync band to stay absent for ~1 ms
                        // before ending the pulse, so noise dropouts inside
                        // a sync pulse do not split it into shorter runs.
                        self.sync_active = false;
                        let run_end = self.sync_last_true + 1;
                        let run_len = run_end.saturating_sub(self.sync_run_start);
                        if let Some(mode) = self.mode {
                            let sync_dur = ms(mode.sync_ms());
                            let min_run = (sync_dur as f64 * 0.55) as u64;
                            let max_run = ms(30.0 + mode.sync_ms() * 1.5);
                            if run_len >= min_run && run_len <= max_run {
                                if let Some(old) = self.pending.take() {
                                    self.process_line(old, &mut out);
                                }
                                if self.mode.is_some() {
                                    let nominal = mode.line_duration_ms();
                                    let sync_start =
                                        run_end as f64 - mode.sync_ms() * fs / 1000.0;
                                    if let Some(prev) = self.last_sync_start_sample {
                                        let delta_ms = (sync_start - prev) / fs * 1000.0;
                                        if delta_ms >= nominal * 0.8
                                            && delta_ms <= nominal * 1.2
                                        {
                                            self.diag
                                                .line_sync_error_ms
                                                .push((delta_ms - nominal) as f32);
                                            if self.line_period_est_ms <= 0.0 {
                                                self.line_period_est_ms = delta_ms;
                                            } else {
                                                self.line_period_est_ms +=
                                                    (delta_ms - self.line_period_est_ms) * 0.25;
                                            }
                                        } else if delta_ms > nominal * 1.2
                                            && delta_ms < nominal * 20.0
                                        {
                                            let missed =
                                                ((delta_ms / nominal).round() as i64 - 1).max(0)
                                                    as u32;
                                            self.diag.missed_syncs =
                                                self.diag.missed_syncs.saturating_add(missed);
                                        }
                                    }
                                    self.last_sync_start_sample = Some(sync_start);
                                    self.last_sync_activity = run_end;
                                    let scale = if self.options.slant_correction
                                        && self.line_period_est_ms > 0.0
                                    {
                                        (self.line_period_est_ms / nominal).clamp(0.9, 1.1)
                                    } else {
                                        1.0
                                    };
                                    let due = run_end
                                        + (((nominal * scale - mode.sync_ms()).max(0.0))
                                            * fs
                                            / 1000.0)
                                            as u64;
                                    self.pending = Some(PendingLine {
                                        sync_start,
                                        due,
                                        row_base: self.lines_done,
                                        scale,
                                    });
                                }
                            }
                        }
                        }
                    }
                }
            }
            if self.state == State::Decode {
                self.narrow_state = NarrowVisState::Idle;
            } else if let Some(mode) = self.update_narrow_vis(smooth, t, fs) {
                let leader_time = self.narrow_leader_time;
                self.lock_mode(mode, leader_time);
            }
        }
        out
    }

    fn process_line(&mut self, line: PendingLine, out: &mut Vec<SstvImage>) {
        let Some(mode) = self.mode else {
            return;
        };
        if self.planes.is_none() {
            return;
        }
        let fs = self.sample_rate;
        let width = mode.width();
        let height = mode.height();
        if line.row_base >= height {
            self.mode = None;
            return;
        }
        let segments = mode.segments(line.row_base);
        let mut values = vec![0u8; width];
        let correction = self.tone_correction();
        let mut contrast_min = 255u8;
        let mut contrast_max = 0u8;
        let mut contrast_seen = false;
        for segment in segments {
            let row = line.row_base + segment.row_offset;
            if row >= height {
                continue;
            }
            let start = line.sync_start + segment.start_ms * line.scale * fs / 1000.0;
            let pixel_time = segment.duration_ms * line.scale * fs / 1000.0 / width as f64;
            for (col, value) in values.iter_mut().enumerate() {
                let center = start + (col as f64 + 0.5) * pixel_time;
                let half = (pixel_time * 0.2).max(1.0);
                let freq = self.average_freq(center, half) - correction;
                let scaled = ((freq - mode.black_freq()) / mode.freq_range() * 255.0).round();
                *value = scaled.clamp(0.0, 255.0) as u8;
                contrast_min = contrast_min.min(*value);
                contrast_max = contrast_max.max(*value);
                contrast_seen = true;
            }
            if let Some(planes) = self.planes.as_mut() {
                for (col, value) in values.iter().enumerate() {
                    planes.write(segment.plane, row, col, width, *value);
                }
            }
        }
        if contrast_seen {
            self.diag
                .line_quality
                .push((contrast_max - contrast_min) as f32 / 255.0);
        }
        self.lines_done += mode.lines_per_sync();
        if self.lines_done >= height {
            self.emit_current(true, out);
        }
    }

    /// Flush a final pending line at the end of a stream, emitting a partial
    /// picture (with `complete = false`) if the transmission was cut short.
    pub fn flush(&mut self) -> Vec<SstvImage> {
        let mut out = Vec::new();
        if let Some(pending) = self.pending.take()
            && self.mode.is_some()
        {
            self.process_line(pending, &mut out);
        }
        if self.mode.is_some() && self.lines_done > 0 && self.state == State::Decode {
            self.emit_current(false, &mut out);
        }
        out
    }
}

const VIS_SYNC_GAP_MS: f64 = 30.0;
const VIS_BIT_MS: f64 = 30.0;
const LEADER_MS: f64 = 300.0;
const BREAK_MS: f64 = 10.0;

/// Streaming tone synthesizer for the encoder.  Segment boundaries round the
/// cumulative end time so long pictures do not drift.
struct Synth {
    fs: f64,
    amplitude: f32,
    out: Vec<f32>,
    phase: f64,
    end_ms: f64,
}

impl Synth {
    fn new(fs: f64, amplitude: f32) -> Self {
        Self {
            fs,
            amplitude: amplitude.clamp(0.0, 1.0),
            out: Vec::new(),
            phase: 0.0,
            end_ms: 0.0,
        }
    }

    fn tone(&mut self, freq: f32, ms: f64) {
        if ms <= 0.0 {
            return;
        }
        self.end_ms += ms;
        let target = (self.end_ms * self.fs / 1000.0).round() as usize;
        let count = target.saturating_sub(self.out.len());
        let w = 2.0 * std::f64::consts::PI * freq as f64 / self.fs;
        let amp = self.amplitude as f64;
        for _ in 0..count {
            self.phase += w;
            self.out.push((self.phase.sin() * amp) as f32);
        }
    }

    fn silence(&mut self, ms: f64) {
        if ms <= 0.0 {
            return;
        }
        self.end_ms += ms;
        let target = (self.end_ms * self.fs / 1000.0).round() as usize;
        let count = target.saturating_sub(self.out.len());
        self.out.resize(self.out.len() + count, 0.0);
    }

}

fn encode_vis(synth: &mut Synth, mode: SstvMode) {
    if let Some(code) = mode.narrow_vis_code() {
        // Narrow-VIS: 1900 Hz leader, 2100 Hz tone, 1900 Hz start bit, then
        // 24 FSK bits at 22 ms (1900 = 1, 2100 = 0).
        synth.tone(1900.0, 300.0);
        synth.tone(2100.0, 100.0);
        synth.tone(1900.0, 22.0);
        for bit in 0..24 {
            let one = (code >> bit) & 1 != 0;
            synth.tone(if one { 1900.0 } else { 2100.0 }, 22.0);
        }
        return;
    }
    // Standard leader / break / leader / break.
    synth.tone(FREQ_VIS_START, LEADER_MS);
    synth.tone(FREQ_SYNC, BREAK_MS);
    synth.tone(FREQ_VIS_START, LEADER_MS);
    synth.tone(FREQ_SYNC, VIS_SYNC_GAP_MS);
    if mode.is_extended_vis() {
        let code = mode.vis_code16();
        for bit in 0..16 {
            let one = (code >> bit) & 1 != 0;
            synth.tone(
                if one { FREQ_VIS_BIT1 } else { FREQ_VIS_BIT0 },
                VIS_BIT_MS,
            );
        }
        synth.tone(FREQ_SYNC, VIS_SYNC_GAP_MS);
        return;
    }
    let code = mode.vis_code();
    let mut ones = 0u32;
    for bit in 0..7 {
        let one = (code >> bit) & 1 != 0;
        ones += one as u32;
        synth.tone(
            if one { FREQ_VIS_BIT1 } else { FREQ_VIS_BIT0 },
            VIS_BIT_MS,
        );
    }
    synth.tone(
        if ones % 2 == 1 {
            FREQ_VIS_BIT1
        } else {
            FREQ_VIS_BIT0
        },
        VIS_BIT_MS,
    );
    synth.tone(FREQ_SYNC, VIS_SYNC_GAP_MS);
}

fn plane_sample(mode: SstvMode, plane: Plane, image: &SstvImage, row: usize, col: usize) -> u8 {
    let base = (row * image.width + col) * 3;
    let (r, g, b) = (
        image.rgb[base] as f32,
        image.rgb[base + 1] as f32,
        image.rgb[base + 2] as f32,
    );
    let value = if mode.is_ycbcr() {
        match plane {
            Plane::Y => 0.299 * r + 0.587 * g + 0.114 * b,
            Plane::Cb => -0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0,
            Plane::Cr => 0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0,
            _ => 128.0,
        }
    } else {
        match plane {
            Plane::R => r,
            Plane::G => g,
            Plane::B => b,
            Plane::Y => r,
            Plane::Gray => g,
            _ => 128.0,
        }
    };
    value.round().clamp(0.0, 255.0) as u8
}

fn encode_image_line(synth: &mut Synth, mode: SstvMode, row_base: usize, image: &SstvImage) {
    let width = mode.width();
    let height = mode.height();
    // Line sync pulse occupies [0, sync_ms] relative to the line start.
    synth.tone(mode.sync_freq(), mode.sync_ms());
    let mut cursor = mode.sync_ms();
    for segment in mode.segments(row_base) {
        if segment.start_ms > cursor {
            synth.tone(mode.black_freq(), segment.start_ms - cursor);
        } else if segment.start_ms < cursor {
            // Skip any overlapping segment rather than emitting time backwards.
            continue;
        }
        let row = row_base + segment.row_offset;
        cursor = segment.start_ms + segment.duration_ms;
        if row >= height {
            continue;
        }
        let pixel_ms = segment.duration_ms / width as f64;
        for col in 0..width {
            let value = plane_sample(mode, segment.plane, image, row, col) as f32;
            synth.tone(
                mode.black_freq() + mode.freq_range() * value / 255.0,
                pixel_ms,
            );
        }
    }
    let line_ms = mode.line_duration_ms();
    if line_ms > cursor {
        synth.tone(mode.black_freq(), line_ms - cursor);
    }
}

fn encode_fsk_id_tones(synth: &mut Synth, callsign: &str) {
    synth.tone(1500.0, 120.0);
    synth.tone(2100.0, 100.0);
    synth.tone(1900.0, 18.0);
    let mut symbols = Vec::new();
    let mut checksum = 0u8;
    for ch in callsign.chars().flat_map(|c| c.to_uppercase()) {
        let byte = ch as u32;
        if !(0x20..=0x5F).contains(&byte) {
            continue;
        }
        let sym = (byte as u8).wrapping_sub(0x20) & 0x3F;
        checksum ^= sym;
        symbols.push(sym);
    }
    let mut frame = Vec::with_capacity(symbols.len() + 3);
    frame.push(0x2Au8);
    frame.extend_from_slice(&symbols);
    frame.push(0x01);
    frame.push(checksum);
    let bit_ms = 1000.0 / 45.4545;
    for sym in frame {
        for b in 0..6 {
            let one = (sym >> b) & 1 != 0;
            synth.tone(if one { 1900.0 } else { 2100.0 }, bit_ms);
        }
    }
}

/// Encode an RGB picture (plus optional VIS header, AVT digital header and
/// trailing FSK callsign ID) as SSTV audio at a fixed sample rate.
pub struct SstvEncoder {
    sample_rate: f64,
}

impl SstvEncoder {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            sample_rate: sample_rate.max(8_000.0),
        }
    }

    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Synthesize the transmission for `image`.  The image mode controls the
    /// VIS encoding, line geometry and tone mapping.
    pub fn encode(
        &self,
        image: &SstvImage,
        options: &SstvEncodeOptions,
    ) -> Result<Vec<f32>, String> {
        let mode = image.mode;
        if image.width != mode.width() || image.height != mode.height() {
            return Err(format!(
                "image is {}x{} but {} needs {}x{}",
                image.width,
                image.height,
                mode.name(),
                mode.width(),
                mode.height()
            ));
        }
        if image.rgb.len() != image.width * image.height * 3 {
            return Err(format!(
                "image RGB buffer has {} bytes, expected {}",
                image.rgb.len(),
                image.width * image.height * 3
            ));
        }
        if options.avt_header.is_some()
            && !matches!(mode, SstvMode::Avt24 | SstvMode::Avt90 | SstvMode::Avt94)
        {
            return Err(format!(
                "AVT digital header is only valid for AVT modes, not {}",
                mode.name()
            ));
        }
        let mut synth = Synth::new(self.sample_rate, options.amplitude);
        synth.silence(options.lead_silence_ms);
        if let Some(code) = options.avt_header {
            // 10 ms 1900 Hz burst + 16 FSK bits MSB-first (2000/1800 Hz),
            // followed by the delay indicated by the position field.
            synth.tone(1900.0, 10.0);
            for shift in (0..16).rev() {
                let one = (code >> shift) & 1 != 0;
                synth.tone(
                    if one { 2000.0 } else { 1800.0 },
                    crate::avt::BITTIME_S * 1000.0,
                );
            }
            let position = ((code >> 8) & 0x1F) as u8;
            let delay_ms = (31 - position) as f64 * crate::avt::WORDTIME_S * 1000.0;
            synth.silence(delay_ms);
        }
        encode_vis(&mut synth, mode);
        let step = mode.lines_per_sync();
        let height = mode.height();
        let mut row = 0;
        while row < height {
            encode_image_line(&mut synth, mode, row, image);
            row += step;
        }
        if let Some(callsign) = options.callsign.as_deref() {
            if !callsign.trim().is_empty() {
                encode_fsk_id_tones(&mut synth, callsign.trim());
            }
        }
        synth.silence(options.trail_silence_ms);
        Ok(synth.out)
    }
}

/// Convenience wrapper: build an RGB image and encode it.
pub fn encode_rgb(
    mode: SstvMode,
    rgb: Vec<u8>,
    sample_rate: f64,
    options: &SstvEncodeOptions,
) -> Result<Vec<f32>, String> {
    let image = SstvImage::from_rgb(mode, rgb)?;
    SstvEncoder::new(sample_rate).encode(&image, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_freqs(mode: SstvMode, line: usize, rgb: &[u8]) -> Vec<(f32, f64)> {
        let width = mode.width();
        let mut out = Vec::new();
        let push = |out: &mut Vec<(f32, f64)>, freq: f32, ms: f64| {
            if ms > 0.0 {
                out.push((freq, ms));
            }
        };
        push(&mut out, mode.sync_freq(), mode.sync_ms());
        let mut cursor = mode.sync_ms();
        let height = mode.height();
        let mode_segments = mode.segments(line);
        for segment in mode_segments {
            let row = line + segment.row_offset;
            if row >= height {
                continue;
            }
            let value_for = |plane: Plane, col: usize| {
                let base = (row * width + col) * 3;
                let (r, g, b) = (rgb[base] as f32, rgb[base + 1] as f32, rgb[base + 2] as f32);
                if mode.is_ycbcr() {
                    match plane {
                        Plane::Y => (0.299 * r + 0.587 * g + 0.114 * b)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        Plane::Cb => (-0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        Plane::Cr => (0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        _ => 128,
                    }
                } else {
                    match plane {
                        Plane::R => rgb[base],
                        Plane::G => rgb[base + 1],
                        Plane::B => rgb[base + 2],
                        Plane::Y => rgb[base],
                        Plane::Gray => rgb[base + 1],
                        _ => 128,
                    }
                }
            };
            // Fill gap before this segment.
            if segment.start_ms > cursor {
                push(&mut out, mode.black_freq(), segment.start_ms - cursor);
                cursor = segment.start_ms;
            }
            let pixel_ms = segment.duration_ms / width as f64;
            for col in 0..width {
                let value = value_for(segment.plane, col) as f32;
                push(
                    &mut out,
                    mode.black_freq() + mode.freq_range() * value / 255.0,
                    pixel_ms,
                );
            }
            cursor += segment.duration_ms;
        }
        let line_dur = mode.line_duration_ms();
        if line_dur > cursor {
            push(&mut out, mode.black_freq(), line_dur - cursor);
        }
        out
    }

    fn encode_vis(mode: SstvMode, out: &mut Vec<(f32, f64)>) {
        out.push((FREQ_VIS_START, 300.0));
        out.push((FREQ_SYNC, 10.0));
        out.push((FREQ_VIS_START, 300.0));
        out.push((FREQ_SYNC, 30.0));
        let code = mode.vis_code();
        for bit in 0..7 {
            let one = (code >> bit) & 1 != 0;
            out.push((if one { FREQ_VIS_BIT1 } else { FREQ_VIS_BIT0 }, 30.0));
        }
        let ones = (code & 0x7F).count_ones();
        out.push((
            if ones % 2 == 1 {
                FREQ_VIS_BIT1
            } else {
                FREQ_VIS_BIT0
            },
            30.0,
        ));
        out.push((FREQ_SYNC, 30.0));
    }

    fn encode_narrow_vis(mode: SstvMode, out: &mut Vec<(f32, f64)>) {
        out.push((1900.0, 300.0));
        out.push((2100.0, 100.0));
        out.push((1900.0, 22.0));
        let code = mode.narrow_vis_code().expect("narrow mode");
        for bit in 0..24 {
            let one = (code >> bit) & 1 != 0;
            out.push((if one { 1900.0 } else { 2100.0 }, 22.0));
        }
    }

    fn encode_vis16(mode: SstvMode, out: &mut Vec<(f32, f64)>) {
        assert!(mode.is_extended_vis());
        out.push((FREQ_VIS_START, 300.0));
        out.push((FREQ_SYNC, 10.0));
        out.push((FREQ_VIS_START, 300.0));
        out.push((FREQ_SYNC, 30.0));
        let code = mode.vis_code16();
        for bit in 0..16 {
            let one = (code >> bit) & 1 != 0;
            out.push((if one { FREQ_VIS_BIT1 } else { FREQ_VIS_BIT0 }, 30.0));
        }
        out.push((FREQ_SYNC, 30.0));
    }

    fn modulate(segments: &[(f32, f64)], sample_rate: f64) -> Vec<f32> {
        let mut out = Vec::new();
        let mut phase = 0.0f64;
        let mut end_ms = 0.0f64;
        let mut produced = 0usize;
        for &(freq, ms) in segments {
            end_ms += ms;
            // Round cumulative time, not each segment, so sub-sample pixel
            // and sync timings do not drift.
            let target = (end_ms * sample_rate / 1000.0).round() as usize;
            let count = target.saturating_sub(produced);
            produced = target;
            let w = 2.0 * std::f64::consts::PI * freq as f64 / sample_rate;
            for _ in 0..count {
                phase += w;
                out.push((phase.sin() * 0.5) as f32);
            }
        }
        out
    }

    #[test]
    fn vis_codes_map_to_modes() {
        for mode in [
            SstvMode::MartinM1,
            SstvMode::MartinM2,
            SstvMode::ScottieS1,
            SstvMode::ScottieS2,
            SstvMode::ScottieDx,
            SstvMode::Sc2_60,
            SstvMode::Sc2_120,
            SstvMode::Sc2_180,
            SstvMode::Robot36,
            SstvMode::Robot72,
            SstvMode::Robot24,
            SstvMode::Bw8,
            SstvMode::Bw12,
            SstvMode::Fax480,
            SstvMode::Avt24,
            SstvMode::Avt90,
            SstvMode::Avt94,
            SstvMode::P3,
            SstvMode::P5,
            SstvMode::P7,
            SstvMode::Pd50,
            SstvMode::Pd90,
            SstvMode::Pd120,
            SstvMode::Pd160,
            SstvMode::Pd180,
            SstvMode::Pd240,
            SstvMode::Pd290,
        ] {
            assert_eq!(SstvMode::from_vis(mode.vis_code()), Some(mode));
        }
        assert_eq!(SstvMode::Pd50.lines_per_sync(), 2);
        assert_eq!(SstvMode::Pd50.segments(0).len(), 4);
    }

    #[test]
    fn decodes_fax480_image() {
        let mode = SstvMode::Fax480;
        let fs = 16_000.0;
        let width = mode.width();
        let height = mode.height();
        let mut rgb = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                let v = 150u8;
                rgb[idx] = v;
                rgb[idx + 1] = v;
                rgb[idx + 2] = v;
            }
        }
        let mut segments = Vec::new();
        encode_vis(mode, &mut segments);
        for line in 0..height {
            segments.extend(line_freqs(mode, line, &rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert_eq!(image.width, 512);
        assert_eq!(image.height, 500);
        let center = ((height / 2) * width + width / 2) * 3;
        let v = image.rgb[center];
        assert!((v as i32 - 150).abs() <= 20, "gray {v}");
        assert_eq!(image.rgb[center + 1], v);
        assert_eq!(image.rgb[center + 2], v);
    }

    #[test]
    fn robot24_uses_robot2_full_chroma_timings() {
        let mode = SstvMode::Robot24;
        assert_eq!(mode.sync_ms(), 6.0);
        let segments = mode.segments(0);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].plane, Plane::Y);
        assert!((segments[0].start_ms - 9.0).abs() < 1e-9);
        assert!((segments[0].duration_ms - 90.95625).abs() < 1e-6);
        assert_eq!(segments[1].plane, Plane::Cr);
        assert!((segments[1].start_ms - 104.45625).abs() < 1e-6);
        assert!((segments[1].duration_ms - 45.478125).abs() < 1e-6);
        assert_eq!(segments[2].plane, Plane::Cb);
        assert!((segments[2].start_ms - 154.434375).abs() < 1e-6);
        assert!((segments[2].duration_ms - 45.478125).abs() < 1e-6);
    }

    #[test]
    fn decodes_robot24_image() {
        let mode = SstvMode::Robot24;
        let fs = 16_000.0;
        let width = mode.width();
        let height = mode.height();
        let mut rgb = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                rgb[idx] = 160;
                rgb[idx + 1] = 100;
                rgb[idx + 2] = 60;
            }
        }
        let mut segments = Vec::new();
        encode_vis(mode, &mut segments);
        for line in 0..height {
            segments.extend(line_freqs(mode, line, &rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert_eq!(image.width, 160);
        assert_eq!(image.height, 120);
        let center = ((height / 2) * width + width / 2) * 3;
        let (r, g, b) = (
            image.rgb[center] as i32,
            image.rgb[center + 1] as i32,
            image.rgb[center + 2] as i32,
        );
        assert!((r - 160).abs() <= 24, "R {r}");
        assert!((g - 100).abs() <= 24, "G {g}");
        assert!((b - 60).abs() <= 24, "B {b}");
    }

    #[test]
    fn decodes_avt90_image() {
        let mode = SstvMode::Avt90;
        let fs = 16_000.0;
        let width = mode.width();
        let height = mode.height();
        let mut rgb = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                rgb[idx] = 160;
                rgb[idx + 1] = 100;
                rgb[idx + 2] = 60;
            }
        }
        let mut segments = Vec::new();
        encode_vis(mode, &mut segments);
        for line in 0..height {
            segments.extend(line_freqs(mode, line, &rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert_eq!(image.width, 320);
        assert_eq!(image.height, 240);
        let center = ((height / 2) * width + width / 2) * 3;
        let (r, g, b) = (
            image.rgb[center] as i32,
            image.rgb[center + 1] as i32,
            image.rgb[center + 2] as i32,
        );
        assert!((r - 160).abs() <= 24, "R {r}");
        assert!((g - 100).abs() <= 24, "G {g}");
        assert!((b - 60).abs() <= 24, "B {b}");
    }

    #[test]
    fn extended_vis_codes_map_to_modes() {
        for mode in [
            SstvMode::Mp73,
            SstvMode::Mp115,
            SstvMode::Mp140,
            SstvMode::Mp175,
            SstvMode::Mr73,
            SstvMode::Mr90,
            SstvMode::Mr115,
            SstvMode::Mr140,
            SstvMode::Mr175,
            SstvMode::Ml180,
            SstvMode::Ml240,
            SstvMode::Ml280,
            SstvMode::Ml320,
        ] {
            assert!(mode.is_extended_vis());
            assert_eq!(SstvMode::from_vis16(mode.vis_code16()), Some(mode));
            assert_eq!(
                SstvMode::from_vis16(mode.vis_code() as u16),
                SstvMode::from_vis(mode.vis_code())
            );
        }
    }

    #[test]
    fn decodes_extended_vis_images() {
        for mode in [SstvMode::Mp73, SstvMode::Mr73] {
            let fs = 16_000.0;
            let width = mode.width();
            let height = mode.height();
            let mut rgb = vec![0u8; width * height * 3];
            for row in 0..height {
                for col in 0..width {
                    let idx = (row * width + col) * 3;
                    rgb[idx] = 170;
                    rgb[idx + 1] = 110;
                    rgb[idx + 2] = 70;
                }
            }
            let mut segments = Vec::new();
            encode_vis16(mode, &mut segments);
            for line in (0..height).step_by(mode.lines_per_sync()) {
                segments.extend(line_freqs(mode, line, &rgb));
            }
            let audio = modulate(&segments, fs);
            let mut decoder = SstvDecoder::new(fs);
            let mut images = Vec::new();
            for block in audio.chunks(4096) {
                images.extend(decoder.push(block));
            }
            images.extend(decoder.flush());
            assert_eq!(images.len(), 1, "{mode:?}");
            let image = &images[0];
            assert_eq!(image.mode, mode);
            assert_eq!(image.width, width);
            assert_eq!(image.height, height);
            let center = ((height / 2) * width + width / 2) * 3;
            let (r, g, b) = (
                image.rgb[center] as i32,
                image.rgb[center + 1] as i32,
                image.rgb[center + 2] as i32,
            );
            assert!((r - 170).abs() <= 24, "{mode:?} R {r}");
            assert!((g - 110).abs() <= 24, "{mode:?} G {g}");
            assert!((b - 70).abs() <= 24, "{mode:?} B {b}");
        }
    }

    #[test]
    fn decodes_martin_m1_image() {
        // 16 kHz keeps the 114 s test transmission small while still passing
        // the 1.5–2.3 kHz video tones.
        let fs = 16_000.0;
        let mode = SstvMode::MartinM1;
        let width = mode.width();
        let height = mode.height();
        let mut rgb = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                rgb[idx] = 200; // R
                rgb[idx + 1] = 100; // G
                rgb[idx + 2] = 50; // B
            }
        }
        let mut segments = Vec::new();
        encode_vis(mode, &mut segments);
        for line in 0..height {
            segments.extend(line_freqs(mode, line, &rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1, "expected one SSTV image");
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert_eq!(image.width, 320);
        assert_eq!(image.height, 256);
        let center = ((128 * width) + 160) * 3;
        let (r, g, b) = (
            image.rgb[center],
            image.rgb[center + 1],
            image.rgb[center + 2],
        );
        assert!((r as i32 - 200).abs() <= 12, "R {r}");
        assert!((g as i32 - 100).abs() <= 12, "G {g}");
        assert!((b as i32 - 50).abs() <= 12, "B {b}");
    }

    #[test]
    fn decodes_bw8_and_bw12_images() {
        for mode in [SstvMode::Bw8, SstvMode::Bw12] {
            let fs = 16_000.0;
            let width = mode.width();
            let height = mode.height();
            let mut rgb = vec![0u8; width * height * 3];
            for row in 0..height {
                for col in 0..width {
                    let idx = (row * width + col) * 3;
                    let v = 180;
                    rgb[idx] = v;
                    rgb[idx + 1] = v;
                    rgb[idx + 2] = v;
                }
            }
            let mut segments = Vec::new();
            encode_vis(mode, &mut segments);
            for line in 0..height {
                segments.extend(line_freqs(mode, line, &rgb));
            }
            let audio = modulate(&segments, fs);
            let mut decoder = SstvDecoder::new(fs);
            let mut images = Vec::new();
            for block in audio.chunks(4096) {
                images.extend(decoder.push(block));
            }
            images.extend(decoder.flush());
            assert!(!images.is_empty(), "{mode:?}");
            let image = &images[0];
            assert_eq!(image.mode, mode);
            assert_eq!(image.width, 160);
            assert_eq!(image.height, 120);
            let center = ((60 * width) + 80) * 3;
            let v = image.rgb[center];
            assert!((v as i32 - 180).abs() <= 20, "{mode:?} gray {v}");
            assert_eq!(image.rgb[center + 1], v);
            assert_eq!(image.rgb[center + 2], v);
        }
    }

    #[test]
    fn decodes_sc2_and_pasokon_images() {
        for mode in [SstvMode::Sc2_60, SstvMode::P3] {
            let fs = 16_000.0;
            let width = mode.width();
            let height = mode.height();
            let mut rgb = vec![0u8; width * height * 3];
            for row in 0..height {
                for col in 0..width {
                    let idx = (row * width + col) * 3;
                    rgb[idx] = 180;
                    rgb[idx + 1] = 120;
                    rgb[idx + 2] = 60;
                }
            }
            let mut segments = Vec::new();
            encode_vis(mode, &mut segments);
            for line in 0..height {
                segments.extend(line_freqs(mode, line, &rgb));
            }
            let audio = modulate(&segments, fs);
            let mut decoder = SstvDecoder::new(fs);
            let mut images = Vec::new();
            for block in audio.chunks(4096) {
                images.extend(decoder.push(block));
            }
            images.extend(decoder.flush());
            assert_eq!(images.len(), 1, "{mode:?}");
            let image = &images[0];
            assert_eq!(image.mode, mode);
            assert_eq!(image.width, width);
            assert_eq!(image.height, height);
            let center = ((height / 2) * width + width / 2) * 3;
            let (r, g, b) = (
                image.rgb[center] as i32,
                image.rgb[center + 1] as i32,
                image.rgb[center + 2] as i32,
            );
            assert!((r - 180).abs() <= 20, "{mode:?} R {r}");
            assert!((g - 120).abs() <= 20, "{mode:?} G {g}");
            assert!((b - 60).abs() <= 20, "{mode:?} B {b}");
        }
    }

    #[test]
    fn narrow_vis_codes_map_to_modes() {
        for mode in [SstvMode::Mp73N, SstvMode::Mp110N, SstvMode::Mp140N] {
            let code = mode.narrow_vis_code().unwrap();
            assert_eq!(SstvMode::from_narrow_vis(code), Some(mode));
            assert!(mode.is_narrow());
            assert_eq!(mode.sync_freq(), 1900.0);
            assert_eq!(mode.black_freq(), 2044.0);
            assert_eq!(mode.freq_range(), 256.0);
        }
        for mode in [SstvMode::Mc110N, SstvMode::Mc140N, SstvMode::Mc180N] {
            let code = mode.narrow_vis_code().unwrap();
            assert_eq!(SstvMode::from_narrow_vis(code), Some(mode));
            assert!(!mode.is_narrow());
            assert_eq!(mode.sync_freq(), 1200.0);
            assert_eq!(mode.black_freq(), 1500.0);
            assert_eq!(mode.freq_range(), 800.0);
        }
        assert_eq!(SstvMode::from_narrow_vis(0x5C256D ^ 1), None);
        assert_eq!(SstvMode::from_narrow_vis(0x5C256D ^ (1 << 20)), None);
    }

    #[test]
    fn decodes_narrow_mp73_image() {
        let mode = SstvMode::Mp73N;
        let fs = 16_000.0;
        let width = mode.width();
        let height = mode.height();
        let mut rgb = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                rgb[idx] = 180;
                rgb[idx + 1] = 120;
                rgb[idx + 2] = 60;
            }
        }
        let mut segments = Vec::new();
        encode_narrow_vis(mode, &mut segments);
        for line in (0..height).step_by(mode.lines_per_sync()) {
            segments.extend(line_freqs(mode, line, &rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert_eq!(image.width, width);
        assert_eq!(image.height, height);
        let center = ((height / 2) * width + width / 2) * 3;
        let (r, g, b) = (
            image.rgb[center] as i32,
            image.rgb[center + 1] as i32,
            image.rgb[center + 2] as i32,
        );
        assert!((r - 180).abs() <= 24, "R {r}");
        assert!((g - 120).abs() <= 24, "G {g}");
        assert!((b - 60).abs() <= 24, "B {b}");
    }

    #[test]
    fn decodes_narrow_mc110_image() {
        let mode = SstvMode::Mc110N;
        let fs = 16_000.0;
        let width = mode.width();
        let height = mode.height();
        let mut rgb = vec![0u8; width * height * 3];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                rgb[idx] = 70;
                rgb[idx + 1] = 150;
                rgb[idx + 2] = 200;
            }
        }
        let mut segments = Vec::new();
        encode_narrow_vis(mode, &mut segments);
        for line in 0..height {
            segments.extend(line_freqs(mode, line, &rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert_eq!(image.width, width);
        assert_eq!(image.height, height);
        let center = ((height / 2) * width + width / 2) * 3;
        let (r, g, b) = (
            image.rgb[center] as i32,
            image.rgb[center + 1] as i32,
            image.rgb[center + 2] as i32,
        );
        assert!((r - 70).abs() <= 24, "R {r}");
        assert!((g - 150).abs() <= 24, "G {g}");
        assert!((b - 200).abs() <= 24, "B {b}");
    }

    fn sample_image(mode: SstvMode) -> SstvImage {
        let width = mode.width();
        let height = mode.height();
        let mut image = SstvImage::blank(mode);
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) * 3;
                let quad = (row >= height / 2) as u8 * 2 + (col >= width / 2) as u8;
                let (r, g, b) = match quad {
                    0 => (210u8, 50u8, 40u8),
                    1 => (40u8, 190u8, 60u8),
                    2 => (50u8, 70u8, 220u8),
                    _ => (220u8, 210u8, 50u8),
                };
                image.rgb[idx] = r;
                image.rgb[idx + 1] = g;
                image.rgb[idx + 2] = b;
            }
        }
        image
    }

    fn decode_all(audio: &[f32], fs: f64) -> Vec<SstvImage> {
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        images
    }

    fn check_quadrants(decoded: &SstvImage, source: &SstvImage, tolerance: i32) {
        let w = source.width;
        let h = source.height;
        for (name, row, col) in [
            ("TL", h / 4, w / 4),
            ("TR", h / 4, 3 * w / 4),
            ("BL", 3 * h / 4, w / 4),
            ("BR", 3 * h / 4, 3 * w / 4),
        ] {
            let idx = (row * w + col) * 3;
            for ch in 0..3 {
                let got = decoded.rgb[idx + ch] as i32;
                let want = if source.mode.is_gray() {
                    source.rgb[idx + 1] as i32
                } else {
                    source.rgb[idx + ch] as i32
                };
                assert!(
                    (got - want).abs() <= tolerance,
                    "{name} ch{ch}: got {got}, want {want} (mode {})",
                    source.mode.name()
                );
            }
        }
    }

    #[test]
    fn encoder_round_trips_representative_modes() {
        let fs = 8_000.0;
        for mode in [
            SstvMode::Bw8,
            SstvMode::MartinM2,
            SstvMode::Robot24,
            SstvMode::Pd50,
            SstvMode::Mp73N,
            SstvMode::Avt24,
            SstvMode::Mr73,
        ] {
            let source = sample_image(mode);
            let audio = SstvEncoder::new(fs)
                .encode(&source, &SstvEncodeOptions::default())
                .expect("encode");
            let images = decode_all(&audio, fs);
            assert_eq!(images.len(), 1, "{}", mode.name());
            let image = &images[0];
            assert_eq!(image.mode, mode);
            assert!(image.complete);
            assert_eq!((image.width, image.height), (mode.width(), mode.height()));
            assert!(image.diagnostics.nominal_line_period_ms > 0.0);
            check_quadrants(image, &source, 45);
        }
    }

    #[test]
    fn encoder_appends_decodable_fsk_callsign_id() {
        let fs = 8_000.0;
        let source = sample_image(SstvMode::Bw8);
        let options = SstvEncodeOptions {
            callsign: Some("W1AW/P".into()),
            ..SstvEncodeOptions::default()
        };
        let audio = SstvEncoder::new(fs).encode(&source, &options).expect("encode");
        let images = decode_all(&audio, fs);
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].mode, SstvMode::Bw8);
        let mut id_decoder = crate::sstv_fskid::SstvFskIdDecoder::new(fs);
        let mut ids = Vec::new();
        for block in audio.chunks(4096) {
            ids.extend(id_decoder.push(block));
        }
        ids.extend(id_decoder.flush());
        assert_eq!(ids.len(), 1, "{ids:?}");
        assert_eq!(ids[0].callsign, "W1AW/P");
    }

    #[test]
    fn decoder_tolerates_short_leader_and_sync_dropouts() {
        let fs = 16_000.0;
        let mode = SstvMode::Bw8;
        let source = sample_image(mode);
        let mut audio = SstvEncoder::new(fs)
            .encode(&source, &SstvEncodeOptions::default())
            .expect("encode");
        // Zero out ~0.35 ms bursts inside both VIS leaders and the first
        // line sync pulse; the debounce should keep VIS lock and decode the
        // whole picture.
        for t in [0.150, 0.460, 0.912] {
            let start = (t * fs) as usize;
            let end = start + (0.00035 * fs).round() as usize;
            for sample in &mut audio[start..end] {
                *sample = 0.0;
            }
        }
        let images = decode_all(&audio, fs);
        assert_eq!(images.len(), 1);
        assert!(images[0].complete);
        assert_eq!(images[0].mode, mode);
        check_quadrants(&images[0], &source, 45);
    }

    #[test]
    fn decoder_auto_calibrates_frequency_offset() {
        let fs = 16_000.0;
        let mode = SstvMode::Bw8;
        let source = sample_image(mode);
        let offset_hz = 60.0f32;
        let mut segments = Vec::new();
        encode_vis(mode, &mut segments);
        for line in 0..mode.height() {
            segments.extend(line_freqs(mode, line, &source.rgb));
        }
        let segments: Vec<(f32, f64)> = segments
            .into_iter()
            .map(|(f, ms)| (f + offset_hz, ms))
            .collect();
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::new(fs);
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert!(
            (image.diagnostics.leader_hz - 1960.0).abs() < 12.0,
            "leader {}",
            image.diagnostics.leader_hz
        );
        assert!(
            (image.diagnostics.frequency_offset_hz - 60.0).abs() < 12.0,
            "offset {}",
            image.diagnostics.frequency_offset_hz
        );
        check_quadrants(image, &source, 45);
    }

    #[test]
    fn decoder_corrects_measured_slant() {
        let fs = 16_000.0;
        let mode = SstvMode::Bw8;
        let source = sample_image(mode);
        let stretch = 1.02f64;
        let mut segments = Vec::new();
        encode_vis(mode, &mut segments);
        for line in 0..mode.height() {
            segments.extend(
                line_freqs(mode, line, &source.rgb)
                    .into_iter()
                    .map(|(f, ms)| (f, ms * stretch)),
            );
        }
        let audio = modulate(&segments, fs);
        let images = decode_all(&audio, fs);
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, mode);
        assert!(
            (image.diagnostics.slant_ratio - 1.02).abs() < 0.01,
            "slant {}",
            image.diagnostics.slant_ratio
        );
        check_quadrants(image, &source, 55);
    }

    #[test]
    fn decoder_timeout_emits_partial_image() {
        let fs = 8_000.0;
        let source = sample_image(SstvMode::Bw8);
        let audio = SstvEncoder::new(fs)
            .encode(&source, &SstvEncodeOptions::default())
            .expect("encode");
        // Keep the VIS and about half of the lines, then silence.
        let vis_samples = (0.65 * fs) as usize;
        let cut = vis_samples + (audio.len() - vis_samples) / 2;
        let mut feed = audio[..cut].to_vec();
        feed.extend(std::iter::repeat_n(0.0f32, (1.0 * fs) as usize));
        let images = decode_all(&feed, fs);
        assert_eq!(images.len(), 1);
        let image = &images[0];
        assert_eq!(image.mode, SstvMode::Bw8);
        assert!(!image.complete);
        assert!(image.diagnostics.line_quality.len() > 10);
    }

    #[test]
    fn decoder_mode_override_skips_vis() {
        let fs = 16_000.0;
        let mode = SstvMode::Bw8;
        let source = sample_image(mode);
        let mut segments = Vec::new();
        for line in 0..mode.height() {
            segments.extend(line_freqs(mode, line, &source.rgb));
        }
        let audio = modulate(&segments, fs);
        let mut decoder = SstvDecoder::with_options(
            fs,
            SstvOptions {
                mode: Some(mode),
                ..SstvOptions::default()
            },
        );
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].mode, mode);
        assert!(images[0].complete);
        check_quadrants(&images[0], &source, 45);
    }

    #[test]
    fn decoder_mode_override_decodes_back_to_back_images() {
        let fs = 16_000.0;
        let mode = SstvMode::Bw8;
        let source = sample_image(mode);
        let mut one = Vec::new();
        for line in 0..mode.height() {
            one.extend(line_freqs(mode, line, &source.rgb));
        }
        let mut two = one.clone();
        two.extend(one);
        let audio = modulate(&two, fs);
        let mut decoder = SstvDecoder::with_options(
            fs,
            SstvOptions {
                mode: Some(mode),
                ..SstvOptions::default()
            },
        );
        let mut images = Vec::new();
        for block in audio.chunks(4096) {
            images.extend(decoder.push(block));
        }
        images.extend(decoder.flush());
        assert_eq!(images.len(), 2, "manual mode stopped after first image");
        for image in &images {
            assert_eq!(image.mode, mode);
            assert!(image.complete);
            check_quadrants(image, &source, 45);
        }
    }
}
