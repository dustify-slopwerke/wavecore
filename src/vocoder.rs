//! Optional MBE voice decoder backed by the system `mbelib` shared library.
//!
//! This module is a **runtime dependency**, not a bundled codec.  The library
//! is loaded with `dlopen`/`LoadLibrary` when a caller asks for it; a build
//! without `mbelib` installed is unaffected.  The shared object is searched
//! for in the normal loader path and via the `WAVECORE_MBELIB` environment
//! variable (`AX25MODEM_MBELIB` is still accepted as a legacy alias).
//!
//! # Patent notice
//!
//! `mbelib` is an independent project.  Its README carries the following
//! notice, reproduced here because this module links to it:
//!
//! > This source code is provided for educational purposes only. It is a
//! > written description of how certain voice encoding/decoding algorithms
//! > could be implemented. Executable objects compiled or derived from this
//! > package may be covered by one or more patents. Readers are strongly
//! > advised to check for any patent restrictions or licensing requirements
//! > before compiling or using this source code.
//!
//! `mbelib` itself is distributed under an ISC-style licence; see
//! `THIRD_PARTY_NOTICES.md`.  This crate does not ship `mbelib` and makes no
//! representation about patent or other IP rights in any jurisdiction.
//!
//! # Data formats
//!
//! The `*Data` entry points in `mbelib` take already error-corrected
//! information bits:
//!
//! * AMBE 3600×2400 / 3600×2450: 49 bits per 20 ms frame.
//! * IMBE 4400 / 7100×4400: 88 bits per 20 ms frame.
//!
//! [`MbelibVocoder::decode_packed`] accepts those bits packed most
//! significant bit first.  Voice frames still need to be extracted from the
//! over-the-air protocol by the caller; this module deliberately keeps that
//! separate from the codec.

use std::ffi::{CStr, c_char, c_int};
use std::path::PathBuf;

use libloading::Library;
use thiserror::Error;

/// Output rate of `mbelib` synthesis.
pub const SAMPLE_RATE: u32 = 8000;
/// Samples produced per 20 ms frame.
pub const SAMPLES_PER_FRAME: usize = 160;
/// Default `mbelib` unvoiced-quality setting.
pub const DEFAULT_UV_QUALITY: c_int = 3;
/// Largest `ambe_d`/`imbe_d` buffer required by mbelib (IMBE 7200x4400).
const MAX_MBE_DATA_BYTES: usize = 88;

/// Patent/legal notice shown by this module and the `mbevoc` tool.
pub const PATENT_NOTICE: &str = "\
mbelib is an independent project. Its README states:
\"This source code is provided for educational purposes only. It is a written
description of how certain voice encoding/decoding algorithms could be
implemented. Executable objects compiled or derived from this package may be
covered by one or more patents. Readers are strongly advised to check for any
patent restrictions or licensing requirements before compiling or using this
source code.\"
This crate does not ship mbelib. You are responsible for obtaining it and for
complying with patent, licence and export requirements in your jurisdiction.";

/// The MBE codec variant to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MbeCodec {
    /// AMBE 3600×2400, as used by D-STAR.
    Ambe3600x2400,
    /// AMBE 3600×2450, as used by DMR/NXDN/System Fusion.
    Ambe3600x2450,
    /// IMBE 4400, as used by P25 Phase 1.
    Imbe4400,
    /// IMBE 7100×4400, as used by ProVoice.
    Imbe7100x4400,
}

impl MbeCodec {
    /// Number of information bits consumed by one 20 ms frame.
    pub fn data_bits(self) -> usize {
        match self {
            MbeCodec::Ambe3600x2400 | MbeCodec::Ambe3600x2450 => 49,
            MbeCodec::Imbe4400 | MbeCodec::Imbe7100x4400 => 88,
        }
    }

    /// Number of bytes needed to pack one frame, MSB first.
    pub fn packed_bytes(self) -> usize {
        self.data_bits().div_ceil(8)
    }

    pub fn name(self) -> &'static str {
        match self {
            MbeCodec::Ambe3600x2400 => "ambe3600x2400",
            MbeCodec::Ambe3600x2450 => "ambe3600x2450",
            MbeCodec::Imbe4400 => "imbe4400",
            MbeCodec::Imbe7100x4400 => "imbe7100x4400",
        }
    }

    fn index(self) -> usize {
        match self {
            MbeCodec::Ambe3600x2400 => 0,
            MbeCodec::Ambe3600x2450 => 1,
            MbeCodec::Imbe4400 => 2,
            MbeCodec::Imbe7100x4400 => 3,
        }
    }
}

/// One synthesized voice frame.
#[derive(Clone, Debug)]
pub struct VocoderFrame {
    /// 160 signed 16-bit samples at [`SAMPLE_RATE`] (20 ms).
    pub samples: Vec<i16>,
    /// First error count reported by `mbelib`.
    pub errors: u32,
    /// Second error count reported by `mbelib`.
    pub errors2: u32,
    /// Human-readable error string from `mbelib` (usually empty).
    pub error_text: String,
}

/// Errors while loading or using `mbelib`.
#[derive(Debug, Error)]
pub enum VocoderError {
    #[error(
        "mbelib shared library not found (tried {tried}). Install mbelib or set WAVECORE_MBELIB to its path. {PATENT_NOTICE}"
    )]
    LibraryNotFound { tried: String },
    #[error("mbelib is missing the symbol `{0}`; the installed library may be too old")]
    MissingSymbol(String),
    #[error("mbelib could not be loaded: {0}")]
    Load(String),
    #[error("{codec:?} needs {needed} information bits, got {got}")]
    WrongFrameSize {
        codec: MbeCodec,
        needed: usize,
        got: usize,
    },
    #[error("{codec:?} packed frames need {needed} bytes, got {got}")]
    ShortFrame {
        codec: MbeCodec,
        needed: usize,
        got: usize,
    },
}

// ---------------------------------------------------------------------------
// mbelib ABI
// ---------------------------------------------------------------------------

/// `struct mbe_parameters` from `mbelib.h` (version 1.3.0).
#[repr(C)]
struct MbeParms {
    w0: f32,
    l: c_int,
    k: c_int,
    vl: [c_int; 57],
    ml: [f32; 57],
    log2ml: [f32; 57],
    phil: [f32; 57],
    psil: [f32; 57],
    gamma: f32,
    un: c_int,
    repeat: c_int,
}

impl MbeParms {
    fn zeroed() -> Self {
        // All fields are scalars or arrays of scalars; zero is a valid state
        // and is overwritten by mbe_initMbeParms.
        unsafe { std::mem::zeroed() }
    }
}

type InitFn = unsafe extern "C" fn(*mut MbeParms, *mut MbeParms, *mut MbeParms);
type PrintVersionFn = unsafe extern "C" fn(*mut c_char);
type Convert7100Fn = unsafe extern "C" fn(*mut c_char);
type FrameFn = unsafe extern "C" fn(
    *mut i16,
    *mut c_int,
    *mut c_int,
    *mut c_char,
    *const c_char,
    *mut c_char,
    *mut MbeParms,
    *mut MbeParms,
    *mut MbeParms,
    c_int,
);
type DataFn = unsafe extern "C" fn(
    *mut i16,
    *mut c_int,
    *mut c_int,
    *mut c_char,
    *const c_char,
    *mut MbeParms,
    *mut MbeParms,
    *mut MbeParms,
    c_int,
);

/// The loaded library and its entry points.
pub struct Mbelib {
    // Kept alive for the lifetime of the function pointers below.
    _library: Library,
    init: InitFn,
    print_version: PrintVersionFn,
    convert_7100: Convert7100Fn,
    ambe2400: DataFn,
    ambe2450: DataFn,
    ambe2400_frame: FrameFn,
    ambe2450_frame: FrameFn,
    imbe4400_frame: FrameFn,
    imbe4400: DataFn,
    version: String,
}

impl Mbelib {
    /// Load `mbelib` from the loader path or `WAVECORE_MBELIB`
    /// (`AX25MODEM_MBELIB` is accepted as a legacy alias).
    pub fn load() -> Result<Self, VocoderError> {
        let mut tried = Vec::new();
        let mut last_error = None;

        for candidate in library_candidates() {
            let display = candidate.display().to_string();
            match unsafe { Library::new(&candidate) } {
                Ok(library) => return Self::from_library(library),
                Err(error) => {
                    tried.push(display);
                    last_error = Some(error.to_string());
                }
            }
        }

        Err(VocoderError::LibraryNotFound {
            tried: if tried.is_empty() {
                format!(
                    "no candidates (last error: {})",
                    last_error.unwrap_or_default()
                )
            } else {
                tried.join(", ")
            },
        })
    }

    fn from_library(library: Library) -> Result<Self, VocoderError> {
        unsafe {
            let init = *library
                .get::<InitFn>(b"mbe_initMbeParms\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_initMbeParms".into()))?;
            let print_version = *library
                .get::<PrintVersionFn>(b"mbe_printVersion\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_printVersion".into()))?;
            let convert_7100 = *library
                .get::<Convert7100Fn>(b"mbe_convertImbe7100to7200\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_convertImbe7100to7200".into()))?;
            let ambe2400 = *library
                .get::<DataFn>(b"mbe_processAmbe2400Data\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_processAmbe2400Data".into()))?;
            let ambe2450 = *library
                .get::<DataFn>(b"mbe_processAmbe2450Data\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_processAmbe2450Data".into()))?;
            let imbe4400 = *library
                .get::<DataFn>(b"mbe_processImbe4400Data\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_processImbe4400Data".into()))?;
            let ambe2400_frame = *library
                .get::<FrameFn>(b"mbe_processAmbe3600x2400Frame\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_processAmbe3600x2400Frame".into()))?;
            let ambe2450_frame = *library
                .get::<FrameFn>(b"mbe_processAmbe3600x2450Frame\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_processAmbe3600x2450Frame".into()))?;
            let imbe4400_frame = *library
                .get::<FrameFn>(b"mbe_processImbe7200x4400Frame\0")
                .map_err(|_| VocoderError::MissingSymbol("mbe_processImbe7200x4400Frame".into()))?;

            let mut buffer = [0 as c_char; 64];
            print_version(buffer.as_mut_ptr());
            let version = CStr::from_ptr(buffer.as_ptr())
                .to_string_lossy()
                .into_owned();

            Ok(Self {
                _library: library,
                init,
                print_version,
                convert_7100,
                ambe2400,
                ambe2450,
                ambe2400_frame,
                ambe2450_frame,
                imbe4400_frame,
                imbe4400,
                version,
            })
        }
    }

    /// Version string reported by the loaded library.
    pub fn version(&self) -> &str {
        &self.version
    }

    fn data_fn(&self, codec: MbeCodec) -> DataFn {
        match codec {
            MbeCodec::Ambe3600x2400 => self.ambe2400,
            MbeCodec::Ambe3600x2450 => self.ambe2450,
            MbeCodec::Imbe4400 => self.imbe4400,
            // ProVoice data is converted into the 7200 layout first; see
            // `decode_bits`.
            MbeCodec::Imbe7100x4400 => self.imbe4400,
        }
    }

    fn init_state(&self) -> CodecState {
        let mut cur = Box::new(MbeParms::zeroed());
        let mut prev = Box::new(MbeParms::zeroed());
        let mut enhanced = Box::new(MbeParms::zeroed());
        unsafe { (self.init)(&mut *cur, &mut *prev, &mut *enhanced) };
        CodecState {
            cur,
            prev,
            enhanced,
        }
    }

    fn print_version_raw(&self) -> String {
        let mut buffer = [0 as c_char; 64];
        unsafe { (self.print_version)(buffer.as_mut_ptr()) };
        unsafe { CStr::from_ptr(buffer.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

struct CodecState {
    cur: Box<MbeParms>,
    prev: Box<MbeParms>,
    enhanced: Box<MbeParms>,
}

fn library_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(path) = std::env::var("WAVECORE_MBELIB")
        .or_else(|_| std::env::var("AX25MODEM_MBELIB"))
        .ok()
        .filter(|p| !p.is_empty())
    {
        out.push(PathBuf::from(path));
    }
    for name in [
        "libmbe-shared.so.1",
        "libmbe.so.1",
        "libmbe-shared.so",
        "libmbe.so",
        "libmbe.dylib",
        "libmbe-shared.dylib",
        "mbe.dll",
        "libmbe.dll",
    ] {
        out.push(PathBuf::from(name));
    }
    out
}

// ---------------------------------------------------------------------------
// Vocoder
// ---------------------------------------------------------------------------

/// An initialized `mbelib` decoder with independent state per codec variant.
pub struct MbelibVocoder {
    mbelib: Mbelib,
    states: Vec<CodecState>,
}

impl MbelibVocoder {
    /// Load the system library and initialize all codec states.
    pub fn load() -> Result<Self, VocoderError> {
        Self::from_mbelib(Mbelib::load()?)
    }

    /// Use an already loaded library.
    pub fn from_mbelib(mbelib: Mbelib) -> Result<Self, VocoderError> {
        let mut states = Vec::with_capacity(4);
        for _ in 0..4 {
            states.push(mbelib.init_state());
        }
        Ok(Self { mbelib, states })
    }

    /// Version string reported by `mbelib`.
    pub fn version(&self) -> &str {
        self.mbelib.version()
    }

    /// Path-independent version query on a fresh load.
    pub fn library_version() -> Result<String, VocoderError> {
        Ok(Mbelib::load()?.print_version_raw())
    }

    /// Synthesize one 20 ms frame from error-corrected information bits.
    pub fn decode_bits(
        &mut self,
        codec: MbeCodec,
        bits: &[bool],
    ) -> Result<VocoderFrame, VocoderError> {
        let needed = codec.data_bits();
        if bits.len() < needed {
            return Err(VocoderError::WrongFrameSize {
                codec,
                needed,
                got: bits.len(),
            });
        }

        let mut data = [0 as c_char; 88];
        for (slot, &bit) in data.iter_mut().zip(bits.iter().take(needed)) {
            *slot = if bit { 1 } else { 0 };
        }

        // The shared library exports only the frame entry point for 7100, so
        // convert its information bits to the 7200 layout before synthesis.
        if codec == MbeCodec::Imbe7100x4400 {
            unsafe { (self.mbelib.convert_7100)(data.as_mut_ptr()) };
        }

        let state = &mut self.states[codec.index()];
        let mut samples = [0i16; SAMPLES_PER_FRAME];
        let mut errors: c_int = 0;
        let mut errors2: c_int = 0;
        let mut error_text = [0 as c_char; 64];

        let func = self.mbelib.data_fn(codec);
        unsafe {
            func(
                samples.as_mut_ptr(),
                &mut errors,
                &mut errors2,
                error_text.as_mut_ptr(),
                data.as_ptr(),
                &mut *state.cur,
                &mut *state.prev,
                &mut *state.enhanced,
                DEFAULT_UV_QUALITY,
            );
        }

        let error_text = unsafe { CStr::from_ptr(error_text.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        Ok(VocoderFrame {
            samples: samples.to_vec(),
            errors: errors as u32,
            errors2: errors2 as u32,
            error_text,
        })
    }

    /// Synthesize one frame from packed information bits (MSB first).
    pub fn decode_packed(
        &mut self,
        codec: MbeCodec,
        bytes: &[u8],
    ) -> Result<VocoderFrame, VocoderError> {
        let needed = codec.packed_bytes();
        if bytes.len() < needed {
            return Err(VocoderError::ShortFrame {
                codec,
                needed,
                got: bytes.len(),
            });
        }
        let bits = unpack_bits_msb(bytes, codec.data_bits());
        self.decode_bits(codec, &bits)
    }
}

/// D-STAR voice-bit interleave schedule (from the D-STAR specification, as
/// used by DSD): voice bit `i` goes to `ambe_fr[dW[i]][dX[i]]`.
const DSTAR_W: [usize; 72] = [
    0, 0, 3, 2, 1, 1, 0, 0, 1, 1, 0, 0, 3, 2, 1, 1, 3, 2, 1, 1, 0, 0, 3, 2, 0, 0, 3, 2, 1, 1, 0, 0,
    1, 1, 0, 0, 3, 2, 1, 1, 3, 2, 1, 1, 0, 0, 3, 2, 0, 0, 3, 2, 1, 1, 0, 0, 1, 1, 0, 0, 3, 2, 1, 1,
    3, 3, 2, 1, 0, 0, 3, 3,
];

const DSTAR_X: [usize; 72] = [
    10, 22, 11, 9, 10, 22, 11, 23, 8, 20, 9, 21, 10, 8, 9, 21, 8, 6, 7, 19, 8, 20, 9, 7, 6, 18, 7,
    5, 6, 18, 7, 19, 4, 16, 5, 17, 6, 4, 5, 17, 4, 2, 3, 15, 4, 16, 5, 3, 2, 14, 3, 1, 2, 14, 3,
    15, 0, 12, 1, 13, 2, 0, 1, 13, 0, 12, 10, 11, 0, 12, 1, 13,
];

/// AMBE+2 interleave schedule shared by DMR and NXDN (DSD's `dmr_const.h`
/// and `nxdn_const.h`): each of the 36 dibits places its first bit at
/// `[W][X]` and its second at `[Y][Z]`.
/// P25 Phase 2 row selection for each of the 72 transmitted codeword bits.
const P25P2_SUBSET: [usize; 72] = [
    0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 3, 0, 0, 1, 3, 0, 1, 1, 3, 0, 1, 1, 3,
    0, 1, 1, 3, 0, 1, 1, 3, 0, 1, 1, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
    0, 1, 2, 3, 0, 1, 2, 3,
];

/// Bit positions within each AMBE row, consumed in transmission order.
const P25P2_ROW0: [usize; 24] = [
    23, 5, 22, 4, 21, 3, 20, 2, 19, 1, 18, 0, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
];
const P25P2_ROW1: [usize; 23] = [
    10, 9, 8, 7, 6, 5, 22, 4, 21, 3, 20, 2, 19, 1, 18, 0, 17, 16, 15, 14, 13, 12, 11,
];
const P25P2_ROW2: [usize; 11] = [3, 2, 1, 0, 10, 9, 8, 7, 6, 5, 4];
const P25P2_ROW3: [usize; 14] = [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

/// Place a 72-bit P25 Phase 2 codeword into mbelib's `ambe_fr[4][24]`.
fn p25p2_ambe_frame(voice_bits: &[bool]) -> [c_char; 4 * 24] {
    const ROWS: [&[usize]; 4] = [&P25P2_ROW0, &P25P2_ROW1, &P25P2_ROW2, &P25P2_ROW3];
    let mut ambe_fr = [0 as c_char; 4 * 24];
    let mut next = [0usize; 4];
    for (index, &row) in P25P2_SUBSET.iter().enumerate() {
        let position = ROWS[row][next[row]];
        next[row] += 1;
        ambe_fr[row * 24 + position] = if voice_bits[index] { 1 } else { 0 };
    }
    ambe_fr
}

const DMR_W: [usize; 36] = [
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2,
    0, 2, 0, 2,
];
const DMR_X: [usize; 36] = [
    23, 10, 22, 9, 21, 8, 20, 7, 19, 6, 18, 5, 17, 4, 16, 3, 15, 2, 14, 1, 13, 0, 12, 10, 11, 9,
    10, 8, 9, 7, 8, 6, 7, 5, 6, 4,
];
const DMR_Y: [usize; 36] = [
    0, 2, 0, 2, 0, 2, 0, 2, 0, 3, 0, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3,
    1, 3, 1, 3,
];
const DMR_Z: [usize; 36] = [
    5, 3, 4, 2, 3, 1, 2, 0, 1, 13, 0, 12, 22, 11, 21, 10, 20, 9, 19, 8, 18, 7, 17, 6, 16, 5, 15, 4,
    14, 3, 13, 2, 12, 1, 11, 0,
];

/// P25 Phase 1 IMBE interleave schedule (from DSD's `p25p1_const.h`).  Each
/// of the 72 voice dibits places its first bit at `[W][X]` and its second at
/// `[Y][Z]` in mbelib's 8x23 IMBE matrix.
const IMBE_W: [usize; 72] = [
    0, 2, 4, 1, 3, 5, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2,
    4, 1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 7, 0, 2, 5, 1, 3, 7, 0, 2, 5, 1,
    4, 7, 0, 3, 5, 2, 4, 7,
];
const IMBE_X: [usize; 72] = [
    22, 20, 10, 20, 18, 0, 20, 18, 8, 18, 16, 13, 18, 16, 6, 16, 14, 11, 16, 14, 4, 14, 12, 9, 14,
    12, 2, 12, 10, 7, 12, 10, 0, 10, 8, 5, 10, 8, 13, 8, 6, 3, 8, 6, 11, 6, 4, 1, 6, 4, 9, 4, 2, 6,
    4, 2, 7, 2, 0, 4, 2, 0, 5, 0, 13, 2, 0, 21, 3, 21, 11, 0,
];
const IMBE_Y: [usize; 72] = [
    1, 3, 5, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3, 6, 0, 2, 4, 1, 3,
    6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 6, 0, 2, 5, 1, 3, 7, 0, 2, 5, 1, 4, 7, 0,
    3, 5, 2, 4, 7, 1, 3, 5,
];
const IMBE_Z: [usize; 72] = [
    21, 19, 1, 21, 19, 9, 19, 17, 14, 19, 17, 7, 17, 15, 12, 17, 15, 5, 15, 13, 10, 15, 13, 3, 13,
    11, 8, 13, 11, 1, 11, 9, 6, 11, 9, 14, 9, 7, 4, 9, 7, 12, 7, 5, 2, 7, 5, 10, 5, 3, 0, 5, 3, 8,
    3, 1, 5, 3, 1, 6, 1, 14, 3, 1, 22, 4, 22, 12, 1, 22, 20, 2,
];

impl MbelibVocoder {
    /// Synthesize a 20 ms frame from one 144-bit P25 Phase 1 IMBE codeword,
    /// in transmission order (as returned by
    /// [`crate::dv::p25::voice_codewords`]).
    pub fn decode_p25_voice(&mut self, voice_bits: &[bool]) -> Result<VocoderFrame, VocoderError> {
        if voice_bits.len() < 144 {
            return Err(VocoderError::WrongFrameSize {
                codec: MbeCodec::Imbe4400,
                needed: 144,
                got: voice_bits.len(),
            });
        }
        let mut imbe_fr = [0 as c_char; 8 * 23];
        for i in 0..72 {
            imbe_fr[IMBE_W[i] * 23 + IMBE_X[i]] = if voice_bits[2 * i] { 1 } else { 0 };
            imbe_fr[IMBE_Y[i] * 23 + IMBE_Z[i]] = if voice_bits[2 * i + 1] { 1 } else { 0 };
        }
        let frame_fn = self.mbelib.imbe4400_frame;
        self.synthesize_frame(MbeCodec::Imbe4400, frame_fn, &imbe_fr)
    }

    /// Synthesize a 20 ms frame from one 72-bit DMR AMBE+2 codeword, in
    /// transmission order (as returned by [`crate::dv::dmr::voice_codewords`]).
    pub fn decode_dmr_voice(&mut self, voice_bits: &[bool]) -> Result<VocoderFrame, VocoderError> {
        self.decode_ambe2450_interleaved(voice_bits)
    }

    /// Synthesize a 20 ms frame from one 72-bit P25 Phase 2 voice codeword,
    /// in transmission order (as returned by
    /// [`crate::dv::p25p2::voice_codewords`]).
    ///
    /// Phase 2 distributes the bits of one AMBE+2 codeword over the four
    /// rows of the codec's frame (24, 23, 11 and 14 bits) with the
    /// TIA-102 BBAC interleave schedule.  The schedule was cross-checked
    /// against two independent open-source decoders.
    pub fn decode_p25p2_voice(
        &mut self,
        voice_bits: &[bool],
    ) -> Result<VocoderFrame, VocoderError> {
        if voice_bits.len() < 72 {
            return Err(VocoderError::WrongFrameSize {
                codec: MbeCodec::Ambe3600x2450,
                needed: 72,
                got: voice_bits.len(),
            });
        }
        let ambe_fr = p25p2_ambe_frame(voice_bits);
        let frame_fn = self.mbelib.ambe2450_frame;
        self.synthesize_frame(MbeCodec::Ambe3600x2450, frame_fn, &ambe_fr)
    }

    /// Synthesize a 20 ms frame from one 72-bit dPMR AMBE+2 codeword, in
    /// transmission order (as returned by [`crate::dv::dpmr::voice_codewords`]).
    pub fn decode_dpmr_voice(&mut self, voice_bits: &[bool]) -> Result<VocoderFrame, VocoderError> {
        self.decode_ambe2450_interleaved(voice_bits)
    }

    /// Synthesize a 20 ms frame from one 72-bit NXDN AMBE+2 codeword, in
    /// transmission order (as returned by [`crate::dv::nxdn::voice_codewords`]).
    pub fn decode_nxdn_voice(&mut self, voice_bits: &[bool]) -> Result<VocoderFrame, VocoderError> {
        self.decode_ambe2450_interleaved(voice_bits)
    }

    /// Synthesize a 20 ms frame from one 72-bit System Fusion AMBE+2
    /// codeword, in transmission order (as returned by
    /// [`crate::dv::fusion::voice_codewords`]).
    pub fn decode_fusion_voice(
        &mut self,
        voice_bits: &[bool],
    ) -> Result<VocoderFrame, VocoderError> {
        self.decode_ambe2450_interleaved(voice_bits)
    }

    fn decode_ambe2450_interleaved(
        &mut self,
        voice_bits: &[bool],
    ) -> Result<VocoderFrame, VocoderError> {
        if voice_bits.len() < 72 {
            return Err(VocoderError::WrongFrameSize {
                codec: MbeCodec::Ambe3600x2450,
                needed: 72,
                got: voice_bits.len(),
            });
        }
        let mut ambe_fr = [0 as c_char; 4 * 24];
        for i in 0..36 {
            ambe_fr[DMR_W[i] * 24 + DMR_X[i]] = if voice_bits[2 * i] { 1 } else { 0 };
            ambe_fr[DMR_Y[i] * 24 + DMR_Z[i]] = if voice_bits[2 * i + 1] { 1 } else { 0 };
        }
        let frame_fn = self.mbelib.ambe2450_frame;
        self.synthesize_frame(MbeCodec::Ambe3600x2450, frame_fn, &ambe_fr)
    }

    /// Synthesize a 20 ms frame from the 72 D-STAR voice bits, which must be
    /// in transmission order (as returned in a D-STAR DV payload).
    pub fn decode_dstar_voice(
        &mut self,
        voice_bits: &[bool],
    ) -> Result<VocoderFrame, VocoderError> {
        if voice_bits.len() < 72 {
            return Err(VocoderError::WrongFrameSize {
                codec: MbeCodec::Ambe3600x2400,
                needed: 72,
                got: voice_bits.len(),
            });
        }
        let mut ambe_fr = [0 as c_char; 4 * 24];
        for (i, &bit) in voice_bits.iter().take(72).enumerate() {
            ambe_fr[DSTAR_W[i] * 24 + DSTAR_X[i]] = if bit { 1 } else { 0 };
        }
        let frame_fn = self.mbelib.ambe2400_frame;
        self.synthesize_frame(MbeCodec::Ambe3600x2400, frame_fn, &ambe_fr)
    }

    /// Convenience wrapper for the 12-byte payload our D-STAR decoder emits.
    /// The first 72 bits carry voice; the remaining 24 are slow data.
    pub fn decode_dstar_payload(&mut self, payload: &[u8]) -> Result<VocoderFrame, VocoderError> {
        if payload.len() < 9 {
            return Err(VocoderError::ShortFrame {
                codec: MbeCodec::Ambe3600x2400,
                needed: 9,
                got: payload.len(),
            });
        }
        let bits = unpack_bits_msb(payload, 72);
        self.decode_dstar_voice(&bits)
    }

    fn synthesize_frame(
        &mut self,
        codec: MbeCodec,
        frame_fn: FrameFn,
        ambe_fr: &[c_char],
    ) -> Result<VocoderFrame, VocoderError> {
        let state = &mut self.states[codec.index()];
        let mut samples = [0i16; SAMPLES_PER_FRAME];
        let mut errors: c_int = 0;
        let mut errors2: c_int = 0;
        let mut error_text = [0 as c_char; 64];
        let mut ambe_d = [0 as c_char; MAX_MBE_DATA_BYTES];

        unsafe {
            frame_fn(
                samples.as_mut_ptr(),
                &mut errors,
                &mut errors2,
                error_text.as_mut_ptr(),
                ambe_fr.as_ptr(),
                ambe_d.as_mut_ptr(),
                &mut *state.cur,
                &mut *state.prev,
                &mut *state.enhanced,
                DEFAULT_UV_QUALITY,
            );
        }
        let error_text = unsafe { CStr::from_ptr(error_text.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(VocoderFrame {
            samples: samples.to_vec(),
            errors: errors as u32,
            errors2: errors2 as u32,
            error_text,
        })
    }
}

fn unpack_bits_msb(bytes: &[u8], count: usize) -> Vec<bool> {
    (0..count)
        .map(|i| (bytes[i / 8] >> (7 - i % 8)) & 1 != 0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_sizes_and_names() {
        assert_eq!(MbeCodec::Ambe3600x2450.data_bits(), 49);
        assert_eq!(MbeCodec::Ambe3600x2450.packed_bytes(), 7);
        assert_eq!(MbeCodec::Imbe4400.data_bits(), 88);
        assert_eq!(MbeCodec::Imbe4400.packed_bytes(), 11);
        assert_eq!(MbeCodec::Ambe3600x2400.name(), "ambe3600x2400");
    }

    #[test]
    fn packed_bits_are_msb_first() {
        let bytes = [0b1010_0000u8];
        let bits = unpack_bits_msb(&bytes, 4);
        assert_eq!(bits, vec![true, false, true, false]);
    }

    #[test]
    fn dmr_interleave_is_bijective_and_fills_expected_rows() {
        let mut seen = [0u8; 96];
        for i in 0..36 {
            seen[DMR_W[i] * 24 + DMR_X[i]] += 1;
            seen[DMR_Y[i] * 24 + DMR_Z[i]] += 1;
        }
        assert!(
            seen.iter().all(|&c| c <= 1),
            "duplicate DMR interleave cell"
        );
        assert_eq!(seen.iter().filter(|&&c| c == 1).count(), 72);
        let row = |r: usize| (r * 24..(r + 1) * 24).filter(|&p| seen[p] != 0).count();
        assert_eq!([row(0), row(1), row(2), row(3)], [24, 23, 11, 14]);
    }

    #[test]
    fn mbe_scratch_buffer_covers_largest_codec() {
        for codec in [
            MbeCodec::Ambe3600x2400,
            MbeCodec::Ambe3600x2450,
            MbeCodec::Imbe4400,
            MbeCodec::Imbe7100x4400,
        ] {
            assert!(
                codec.data_bits() <= MAX_MBE_DATA_BYTES,
                "{codec:?} exceeds ambe_d buffer"
            );
        }
    }

    #[test]
    fn p25p2_deinterleave_matches_the_protocol_schedule() {
        // Each transmitted bit lands in exactly one AMBE position, and the
        // row fill counts are 24/23/11/14.
        let mut bits = [false; 72];
        bits[0] = true; // first bit -> row 0, position 23
        let frame = p25p2_ambe_frame(&bits);
        assert_eq!(frame[23], 1);
        assert_eq!(frame.iter().filter(|&&value| value != 0).count(), 1);

        let mut bits = [false; 72];
        bits[1] = true; // second bit -> row 0, position 5
        let frame = p25p2_ambe_frame(&bits);
        assert_eq!(frame[5], 1);

        let mut bits = [false; 72];
        bits[2] = true; // third bit -> row 1, position 10
        let frame = p25p2_ambe_frame(&bits);
        assert_eq!(frame[24 + 10], 1);

        let mut bits = [false; 72];
        bits[3] = true; // fourth bit -> row 2, position 3
        let frame = p25p2_ambe_frame(&bits);
        assert_eq!(frame[48 + 3], 1);

        // Every codeword bit must reach a distinct position.
        let mut seen = [0u8; 96];
        for index in 0..72 {
            let mut bits = [false; 72];
            bits[index] = true;
            let frame = p25p2_ambe_frame(&bits);
            let at = frame
                .iter()
                .position(|&value| value != 0)
                .expect("bit placed");
            seen[at] += 1;
        }
        assert!(seen.iter().all(|&count| count <= 1));
        assert_eq!(seen.iter().filter(|&&count| count == 1).count(), 72);
    }

    #[test]
    fn patent_notice_mentions_patents() {
        assert!(PATENT_NOTICE.contains("patent"));
        assert!(PATENT_NOTICE.contains("mbelib"));
    }

    #[test]
    fn loads_system_mbelib_if_available() {
        let mut vocoder = match MbelibVocoder::load() {
            Ok(vocoder) => vocoder,
            Err(error) => {
                eprintln!("skipping: {error}");
                return;
            }
        };
        assert!(!vocoder.version().is_empty());
        let frame = vocoder
            .decode_bits(MbeCodec::Ambe3600x2450, &[false; 49])
            .expect("synthesize");
        assert_eq!(frame.samples.len(), SAMPLES_PER_FRAME);

        let dstar = vocoder
            .decode_dstar_payload(&[0u8; 12])
            .expect("D-STAR voice frame");
        assert_eq!(dstar.samples.len(), SAMPLES_PER_FRAME);

        let dmr = vocoder
            .decode_dmr_voice(&[false; 72])
            .expect("DMR voice frame");
        assert_eq!(dmr.samples.len(), SAMPLES_PER_FRAME);

        let nxdn = vocoder
            .decode_nxdn_voice(&[false; 72])
            .expect("NXDN voice frame");
        assert_eq!(nxdn.samples.len(), SAMPLES_PER_FRAME);

        let fusion = vocoder
            .decode_fusion_voice(&[false; 72])
            .expect("Fusion voice frame");
        assert_eq!(fusion.samples.len(), SAMPLES_PER_FRAME);

        let p25 = vocoder
            .decode_p25_voice(&[false; 144])
            .expect("P25 voice frame");
        assert_eq!(p25.samples.len(), SAMPLES_PER_FRAME);
    }
}
