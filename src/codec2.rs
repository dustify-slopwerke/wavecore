//! Optional Codec 2 decoder backed by the system `libcodec2` runtime.
//!
//! This mirrors [`crate::vocoder`]: the library is loaded with `dlopen` /
//! `LoadLibrary` when a caller asks for it, so builds without Codec 2 are
//! unaffected.  M17 carries Codec 2 at 3200 bit/s: one 20 ms frame is 8 bytes
//! and synthesizes to 160 samples at 8 kHz.

use std::ffi::{c_int, c_short, c_uchar, c_void};
use std::path::PathBuf;

use libloading::Library;
use thiserror::Error;

/// Output rate of Codec 2 synthesis.
pub const SAMPLE_RATE: u32 = 8000;
/// Samples produced per 20 ms frame in 3200 bit/s mode.
pub const SAMPLES_PER_FRAME: usize = 160;
/// Bytes per 20 ms frame in 3200 bit/s mode.
pub const BYTES_PER_FRAME: usize = 8;
/// Samples per 40 ms frame in 1600 bit/s mode (M17 voice+data).
pub const SAMPLES_PER_FRAME_1600: usize = 320;
/// Samples per 40 ms frame in 1300 bit/s mode (FreeDV 1600).
pub const SAMPLES_PER_FRAME_1300: usize = 320;
/// Bytes per 40 ms frame in 1300 bit/s mode (52 bits packed into 7 bytes).
pub const BYTES_PER_FRAME_1300: usize = 7;
/// Samples per 40 ms frame in 700C mode (FreeDV 700C / 700D speech).
pub const SAMPLES_PER_FRAME_700C: usize = 320;
/// Bytes per 40 ms frame in 700C mode (28 bits packed into 4 bytes).
pub const BYTES_PER_FRAME_700C: usize = 4;
/// `CODEC2_MODE_3200` from `codec2.h`.
const CODEC2_MODE_3200: c_int = 0;
/// `CODEC2_MODE_1600` from `codec2.h`.
const CODEC2_MODE_1600: c_int = 2;
/// `CODEC2_MODE_1300` from `codec2.h`.
const CODEC2_MODE_1300: c_int = 4;
/// `CODEC2_MODE_700C` from `codec2.h`.
const CODEC2_MODE_700C: c_int = 8;

type CreateFn = unsafe extern "C" fn(c_int) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type DecodeFn = unsafe extern "C" fn(*mut c_void, *mut c_short, *const c_uchar);
type SamplesPerFrameFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type BytesPerFrameFn = unsafe extern "C" fn(*mut c_void) -> c_int;

#[derive(Debug, Error)]
pub enum Codec2Error {
    #[error("libcodec2 not found (tried: {tried})")]
    LibraryNotFound { tried: String },
    #[error("libcodec2 is missing symbol {0}")]
    MissingSymbol(String),
    #[error("libcodec2 mode is unsuitable: {0} samples / {1} bytes per frame")]
    UnsupportedMode(c_int, c_int),
    #[error("Codec 2 frame needs {needed} bytes, got {got}")]
    ShortFrame { needed: usize, got: usize },
    #[error("libcodec2 returned a null state")]
    NullState,
}

/// A loaded `libcodec2` with one initialized decoder (3200 or 1600 bit/s).
pub struct Codec2Vocoder {
    _library: Library,
    state: *mut c_void,
    decode: DecodeFn,
    destroy: DestroyFn,
    samples_per_frame: usize,
    bytes_per_frame: usize,
}

impl Drop for Codec2Vocoder {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.state) };
    }
}

impl Codec2Vocoder {
    /// Load the 3200 bit/s decoder from the loader path or `WAVECORE_CODEC2`
    /// (`AX25MODEM_CODEC2` is accepted as a legacy alias).
    pub fn load() -> Result<Self, Codec2Error> {
        Self::load_mode(CODEC2_MODE_3200, SAMPLES_PER_FRAME, BYTES_PER_FRAME)
    }

    /// Load the 1600 bit/s decoder used by M17 voice+data streams.
    pub fn load_1600() -> Result<Self, Codec2Error> {
        Self::load_mode(CODEC2_MODE_1600, SAMPLES_PER_FRAME_1600, BYTES_PER_FRAME)
    }

    /// Load the 1300 bit/s decoder used by FreeDV 1600 speech frames.
    pub fn load_1300() -> Result<Self, Codec2Error> {
        Self::load_mode(
            CODEC2_MODE_1300,
            SAMPLES_PER_FRAME_1300,
            BYTES_PER_FRAME_1300,
        )
    }

    /// Load the 700C decoder used by FreeDV 700C/700D speech frames.
    pub fn load_700c() -> Result<Self, Codec2Error> {
        Self::load_mode(
            CODEC2_MODE_700C,
            SAMPLES_PER_FRAME_700C,
            BYTES_PER_FRAME_700C,
        )
    }

    fn load_mode(
        mode: c_int,
        samples_per_frame: usize,
        bytes_per_frame: usize,
    ) -> Result<Self, Codec2Error> {
        let mut tried = Vec::new();
        for candidate in library_candidates() {
            let display = candidate.display().to_string();
            match unsafe { Library::new(&candidate) } {
                Ok(library) => {
                    return Self::from_library(library, mode, samples_per_frame, bytes_per_frame);
                }
                Err(_) => tried.push(display),
            }
        }
        Err(Codec2Error::LibraryNotFound {
            tried: tried.join(", "),
        })
    }

    /// Load the 3200 bit/s decoder from a specific shared object.
    pub fn load_from(path: impl AsRef<std::ffi::OsStr>) -> Result<Self, Codec2Error> {
        Self::load_from_mode(path, CODEC2_MODE_3200, SAMPLES_PER_FRAME, BYTES_PER_FRAME)
    }

    fn load_from_mode(
        path: impl AsRef<std::ffi::OsStr>,
        mode: c_int,
        samples_per_frame: usize,
        bytes_per_frame: usize,
    ) -> Result<Self, Codec2Error> {
        let library =
            unsafe { Library::new(path.as_ref()) }.map_err(|_| Codec2Error::LibraryNotFound {
                tried: path.as_ref().to_string_lossy().into_owned(),
            })?;
        Self::from_library(library, mode, samples_per_frame, bytes_per_frame)
    }

    fn from_library(
        library: Library,
        mode: c_int,
        samples_per_frame: usize,
        bytes_per_frame: usize,
    ) -> Result<Self, Codec2Error> {
        unsafe {
            let create = *library
                .get::<CreateFn>(b"codec2_create\0")
                .map_err(|_| Codec2Error::MissingSymbol("codec2_create".into()))?;
            let destroy = *library
                .get::<DestroyFn>(b"codec2_destroy\0")
                .map_err(|_| Codec2Error::MissingSymbol("codec2_destroy".into()))?;
            let decode = *library
                .get::<DecodeFn>(b"codec2_decode\0")
                .map_err(|_| Codec2Error::MissingSymbol("codec2_decode".into()))?;
            let samples_fn = *library
                .get::<SamplesPerFrameFn>(b"codec2_samples_per_frame\0")
                .map_err(|_| Codec2Error::MissingSymbol("codec2_samples_per_frame".into()))?;
            let bytes_fn = *library
                .get::<BytesPerFrameFn>(b"codec2_bytes_per_frame\0")
                .map_err(|_| Codec2Error::MissingSymbol("codec2_bytes_per_frame".into()))?;

            let state = create(mode);
            if state.is_null() {
                return Err(Codec2Error::NullState);
            }
            let samples = samples_fn(state);
            let bytes = bytes_fn(state);
            if samples != samples_per_frame as c_int || bytes != bytes_per_frame as c_int {
                destroy(state);
                return Err(Codec2Error::UnsupportedMode(samples, bytes));
            }
            Ok(Self {
                _library: library,
                state,
                decode,
                destroy,
                samples_per_frame,
                bytes_per_frame,
            })
        }
    }

    /// Samples synthesized per decoded frame.
    pub fn samples_per_frame(&self) -> usize {
        self.samples_per_frame
    }

    /// Bytes consumed per decoded frame.
    pub fn bytes_per_frame(&self) -> usize {
        self.bytes_per_frame
    }

    /// Decode one Codec 2 frame supplied as unpacked bits (one bit per
    /// byte, MSB-first packing into the frame bytes).
    pub fn decode_unpacked(&mut self, bits: &[u8]) -> Result<Vec<i16>, Codec2Error> {
        let mut packed = vec![0u8; self.bytes_per_frame];
        for (i, &bit) in bits.iter().take(self.bytes_per_frame * 8).enumerate() {
            if bit != 0 {
                packed[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        self.decode(&packed)
    }

    /// Decode one Codec 2 frame into PCM samples.
    pub fn decode(&mut self, frame: &[u8]) -> Result<Vec<i16>, Codec2Error> {
        if frame.len() < self.bytes_per_frame {
            return Err(Codec2Error::ShortFrame {
                needed: self.bytes_per_frame,
                got: frame.len(),
            });
        }
        let mut samples = vec![0i16; self.samples_per_frame];
        unsafe {
            (self.decode)(self.state, samples.as_mut_ptr(), frame.as_ptr());
        }
        Ok(samples)
    }
}

fn library_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(path) = std::env::var("WAVECORE_CODEC2")
        .or_else(|_| std::env::var("AX25MODEM_CODEC2"))
        .ok()
        .filter(|p| !p.is_empty())
    {
        out.push(PathBuf::from(path));
    }
    for name in [
        "libcodec2.so.1",
        "libcodec2.so",
        "libcodec2.dylib",
        "codec2.dll",
        "libcodec2.dll",
    ] {
        out.push(PathBuf::from(name));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_1600_codec2_if_available() {
        let mut vocoder = match Codec2Vocoder::load_1600() {
            Ok(vocoder) => vocoder,
            Err(error) => {
                eprintln!("skipping: {error}");
                return;
            }
        };
        assert_eq!(vocoder.samples_per_frame(), SAMPLES_PER_FRAME_1600);
        let samples = vocoder.decode(&[0u8; BYTES_PER_FRAME]).expect("decode");
        assert_eq!(samples.len(), SAMPLES_PER_FRAME_1600);
    }

    #[test]
    fn loads_1300_codec2_if_available() {
        let mut vocoder = match Codec2Vocoder::load_1300() {
            Ok(vocoder) => vocoder,
            Err(error) => {
                eprintln!("skipping: {error}");
                return;
            }
        };
        assert_eq!(vocoder.samples_per_frame(), SAMPLES_PER_FRAME_1300);
        let samples = vocoder
            .decode(&[0u8; BYTES_PER_FRAME_1300])
            .expect("decode");
        assert_eq!(samples.len(), SAMPLES_PER_FRAME_1300);
    }

    #[test]
    fn loads_700c_codec2_if_available() {
        let mut vocoder = match Codec2Vocoder::load_700c() {
            Ok(vocoder) => vocoder,
            Err(error) => {
                eprintln!("skipping: {error}");
                return;
            }
        };
        assert_eq!(vocoder.samples_per_frame(), SAMPLES_PER_FRAME_700C);
        let samples = vocoder
            .decode(&[0u8; BYTES_PER_FRAME_700C])
            .expect("decode");
        assert_eq!(samples.len(), SAMPLES_PER_FRAME_700C);
        let samples = vocoder
            .decode_unpacked(&[0u8; 28])
            .expect("decode unpacked 700C bits");
        assert_eq!(samples.len(), SAMPLES_PER_FRAME_700C);
    }

    #[test]
    fn loads_system_codec2_if_available() {
        let mut vocoder = match Codec2Vocoder::load() {
            Ok(vocoder) => vocoder,
            Err(error) => {
                eprintln!("skipping: {error}");
                return;
            }
        };
        let samples = vocoder.decode(&[0u8; BYTES_PER_FRAME]).expect("decode");
        assert_eq!(samples.len(), SAMPLES_PER_FRAME);
    }
}
