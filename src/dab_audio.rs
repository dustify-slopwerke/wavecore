//! Audio decoding for DAB (MPEG-1 Layer II) and DAB+ (HE-AAC v2).
//!
//! MP2 frames are decoded through the system `libmpg123` and DAB+ AAC
//! access units through `libfdk-aac`; both libraries are optional and loaded
//! with `dlopen` the same way [`crate::codec2`] loads Codec 2.  The DAB+
//! superframe/fire-code/Reed-Solomon framing (ETSI TS 102 563) and the
//! RS(120,110) decoder are self-contained.

use std::ffi::{c_char, c_double, c_int, c_long, c_uint, c_void};

use libloading::Library;
use thiserror::Error;

/// PCM sample rate produced by the DAB audio decoders.
pub const PCM_RATE: u32 = 48_000;

#[derive(Debug, Error)]
pub enum AudioCodecError {
    #[error("{lib} not found (tried: {tried})")]
    LibraryNotFound { lib: &'static str, tried: String },
    #[error("{lib} is missing symbol {symbol}")]
    MissingSymbol {
        lib: &'static str,
        symbol: &'static str,
    },
    #[error("{lib} returned error {code}")]
    CodecFailure { lib: &'static str, code: i32 },
    #[error("DAB+ sub-channel frame length {0} is not usable")]
    BadFrameLength(usize),
    #[error("DAB+ AAC decoder failed with error {0:#x}")]
    AacDecode(u32),
}

fn load_library(lib_name: &'static str, candidates: &[&str]) -> Result<Library, AudioCodecError> {
    let mut tried = Vec::new();
    for candidate in candidates {
        match unsafe { Library::new(candidate) } {
            Ok(library) => return Ok(library),
            Err(_) => tried.push((*candidate).to_owned()),
        }
    }
    Err(AudioCodecError::LibraryNotFound {
        lib: lib_name,
        tried: tried.join(", "),
    })
}

// ---------------------------------------------------------------------------
// Linear resampler (32 kHz DAB+ -> 48 kHz monitor audio)
// ---------------------------------------------------------------------------

pub(crate) struct Linear48 {
    rate: u32,
    /// Absolute input sample index of the first sample of the next chunk.
    input_index: i64,
    /// Absolute input coordinate of the next output frame.
    next_index: f64,
    /// Last input frame of the previous chunk (for interpolation across chunks).
    prev: Option<(f32, f32)>,
}

impl Linear48 {
    pub(crate) fn new() -> Self {
        Linear48 {
            rate: PCM_RATE,
            input_index: 0,
            next_index: 0.0,
            prev: None,
        }
    }

    pub(crate) fn set_rate(&mut self, rate: u32) {
        if self.rate != rate {
            self.rate = rate;
            self.input_index = 0;
            self.next_index = 0.0;
            self.prev = None;
        }
    }

    /// Resample interleaved stereo samples at `self.rate` to 48 kHz.
    pub(crate) fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let frames = input.len() / 2;
        if frames == 0 {
            return;
        }
        if self.rate == PCM_RATE {
            out.extend_from_slice(&input[..frames * 2]);
            self.input_index += frames as i64;
            self.prev = Some((input[frames * 2 - 2], input[frames * 2 - 1]));
            return;
        }
        let step = self.rate as f64 / PCM_RATE as f64;
        let base = self.input_index;
        let last = base + frames as i64 - 1;
        let sample = |i: i64, input: &[f32], base: i64, prev: Option<(f32, f32)>| -> (f32, f32) {
            if i < base {
                prev.unwrap_or((input[0], input[1]))
            } else {
                let j = ((i - base) as usize * 2).min(input.len() - 2);
                (input[j], input[j + 1])
            }
        };
        while (self.next_index.floor() as i64) < last {
            let i = self.next_index.floor() as i64;
            let frac = (self.next_index - i as f64) as f32;
            let a = sample(i, input, base, self.prev);
            let b = sample(i + 1, input, base, self.prev);
            out.push(a.0 + (b.0 - a.0) * frac);
            out.push(a.1 + (b.1 - a.1) * frac);
            self.next_index += step;
        }
        self.prev = Some((input[frames * 2 - 2], input[frames * 2 - 1]));
        self.input_index += frames as i64;
    }
}

// ---------------------------------------------------------------------------
// MPEG-1 Layer II via libmpg123
// ---------------------------------------------------------------------------

const MPG123_ADD_FLAGS: c_int = 2;
const MPG123_QUIET: c_long = 0x20;
const MPG123_FORCE_STEREO: c_long = 0x8;
const MPG123_ENC_SIGNED_16: c_int = 0xD0;
const MPG123_FLAGS_STEREO: c_int = 2; // MPG123_STEREO
const MPG123_OK: c_int = 0;
const MPG123_NEED_MORE: c_int = -10;
const MPG123_NEW_FORMAT: c_int = -11;

type InitFn = unsafe extern "C" fn() -> c_int;
type NewFn = unsafe extern "C" fn(*const c_char, *mut c_int) -> *mut c_void;
type ParamFn = unsafe extern "C" fn(*mut c_void, c_int, c_long, c_double) -> c_int;
type OpenFeedFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type FeedFn = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int;
type ReadFn = unsafe extern "C" fn(*mut c_void, *mut u8, usize, *mut usize) -> c_int;
type FormatNoneFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type FormatFn = unsafe extern "C" fn(*mut c_void, c_long, c_int, c_int) -> c_int;
type GetFormatFn = unsafe extern "C" fn(*mut c_void, *mut c_long, *mut c_int, *mut c_int) -> c_int;
type CloseFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type DeleteFn = unsafe extern "C" fn(*mut c_void);

struct Mpg123Api {
    new: NewFn,
    param: ParamFn,
    open_feed: OpenFeedFn,
    feed: FeedFn,
    read: ReadFn,
    format_none: FormatNoneFn,
    format: FormatFn,
    getformat: GetFormatFn,
    close: CloseFn,
    delete: DeleteFn,
}

pub(crate) struct Mp2Decoder {
    _library: Library,
    api: Mpg123Api,
    handle: *mut c_void,
}

unsafe impl Send for Mp2Decoder {}

impl Drop for Mp2Decoder {
    fn drop(&mut self) {
        unsafe {
            (self.api.close)(self.handle);
            (self.api.delete)(self.handle);
        }
    }
}

impl Mp2Decoder {
    pub(crate) fn new() -> Result<Self, AudioCodecError> {
        let library = load_library("libmpg123", &["libmpg123.so.0", "libmpg123.so"])?;
        unsafe {
            let init = *library.get::<InitFn>(b"mpg123_init\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_init",
                }
            })?;
            let new = *library.get::<NewFn>(b"mpg123_new\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_new",
                }
            })?;
            let param = *library.get::<ParamFn>(b"mpg123_param\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_param",
                }
            })?;
            let open_feed = *library
                .get::<OpenFeedFn>(b"mpg123_open_feed\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_open_feed",
                })?;
            let feed = *library.get::<FeedFn>(b"mpg123_feed\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_feed",
                }
            })?;
            let read = *library.get::<ReadFn>(b"mpg123_read\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_read",
                }
            })?;
            let format_none = *library
                .get::<FormatNoneFn>(b"mpg123_format_none\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_format_none",
                })?;
            let format = *library.get::<FormatFn>(b"mpg123_format\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_format",
                }
            })?;
            let getformat = *library
                .get::<GetFormatFn>(b"mpg123_getformat\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_getformat",
                })?;
            let close = *library.get::<CloseFn>(b"mpg123_close\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_close",
                }
            })?;
            let delete = *library.get::<DeleteFn>(b"mpg123_delete\0").map_err(|_| {
                AudioCodecError::MissingSymbol {
                    lib: "libmpg123",
                    symbol: "mpg123_delete",
                }
            })?;
            if init() != MPG123_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libmpg123",
                    code: -1,
                });
            }
            let mut error = 0;
            let handle = new(std::ptr::null(), &mut error);
            if handle.is_null() {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libmpg123",
                    code: error,
                });
            }
            let api = Mpg123Api {
                new,
                param,
                open_feed,
                feed,
                read,
                format_none,
                format,
                getformat,
                close,
                delete,
            };
            let mut decoder = Mp2Decoder {
                _library: library,
                api,
                handle,
            };
            decoder.configure()?;
            Ok(decoder)
        }
    }

    fn configure(&mut self) -> Result<(), AudioCodecError> {
        unsafe {
            let r = (self.api.param)(
                self.handle,
                MPG123_ADD_FLAGS,
                MPG123_QUIET | MPG123_FORCE_STEREO,
                0.0,
            );
            if r != MPG123_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libmpg123",
                    code: r,
                });
            }
            (self.api.format_none)(self.handle);
            let r = (self.api.format)(
                self.handle,
                PCM_RATE as c_long,
                MPG123_FLAGS_STEREO,
                MPG123_ENC_SIGNED_16,
            );
            if r != MPG123_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libmpg123",
                    code: r,
                });
            }
            let r = (self.api.open_feed)(self.handle);
            if r != MPG123_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libmpg123",
                    code: r,
                });
            }
        }
        Ok(())
    }

    /// Re-create the streaming decoder after a loss of sync or format change.
    pub(crate) fn reset(&mut self) {
        unsafe {
            (self.api.close)(self.handle);
            (self.api.delete)(self.handle);
            let mut error = 0;
            self.handle = (self.api.new)(std::ptr::null(), &mut error);
        }
        if !self.handle.is_null() {
            let _ = self.configure();
        }
    }

    /// Feed MPEG audio bytes; decoded 48 kHz stereo f32 is appended to `out`.
    pub(crate) fn decode(
        &mut self,
        data: &[u8],
        out: &mut Vec<f32>,
    ) -> Result<(), AudioCodecError> {
        if data.is_empty() || self.handle.is_null() {
            return Ok(());
        }
        let r = unsafe { (self.api.feed)(self.handle, data.as_ptr(), data.len()) };
        if r != MPG123_OK {
            self.reset();
            return Ok(());
        }
        let mut buf = vec![0u8; 16384];
        loop {
            let mut done = 0usize;
            let r = unsafe { (self.api.read)(self.handle, buf.as_mut_ptr(), buf.len(), &mut done) };
            if done > 0 {
                for chunk in buf[..done].chunks_exact(2) {
                    let s = i16::from_ne_bytes([chunk[0], chunk[1]]);
                    out.push(s as f32 / 32768.0);
                }
            }
            match r {
                MPG123_OK => continue,
                MPG123_NEW_FORMAT => {
                    let (mut rate, mut channels, mut enc) = (0 as c_long, 0, 0);
                    unsafe {
                        (self.api.getformat)(self.handle, &mut rate, &mut channels, &mut enc);
                    }
                    continue;
                }
                MPG123_NEED_MORE => break,
                _ => {
                    // Corrupt/unsynced input: rebuild the decoder and drop
                    // the remainder of this chunk.
                    self.reset();
                    break;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// HE-AAC v2 via libfdk-aac
// ---------------------------------------------------------------------------

const TT_MP4_RAW: c_int = 0;
const AAC_PCM_MIN_OUTPUT_CHANNELS: c_int = 0x0011;
const AAC_PCM_MAX_OUTPUT_CHANNELS: c_int = 0x0012;
const AAC_DEC_OK: u32 = 0;
const IS_DECODE_ERROR_MIN: u32 = 0x4000;
const IS_DECODE_ERROR_MAX: u32 = 0x4FFF;

type AacOpenFn = unsafe extern "C" fn(c_int, c_uint) -> *mut c_void;
type AacConfigFn = unsafe extern "C" fn(*mut c_void, *mut *mut u8, *mut c_uint) -> u32;
type AacSetParamFn = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> u32;
type AacFillFn = unsafe extern "C" fn(*mut c_void, *mut *mut u8, *mut c_uint, *mut c_uint) -> u32;
type AacDecodeFn = unsafe extern "C" fn(*mut c_void, *mut i16, c_int, c_uint) -> u32;
type AacCloseFn = unsafe extern "C" fn(*mut c_void);

struct FdkApi {
    open: AacOpenFn,
    config: AacConfigFn,
    set_param: AacSetParamFn,
    fill: AacFillFn,
    decode: AacDecodeFn,
    close: AacCloseFn,
}

pub(crate) struct AacDecoder {
    _library: Library,
    api: FdkApi,
    handle: *mut c_void,
    channels: usize,
    sbr: bool,
    pcm: Vec<i16>,
    rate: u32,
}

unsafe impl Send for AacDecoder {}

impl Drop for AacDecoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
        }
    }
}

impl AacDecoder {
    /// Create a decoder for the DAB+ format byte (TS 102 563 clause 5.2.1).
    pub(crate) fn new(format_byte: u8) -> Result<Self, AudioCodecError> {
        let dac_rate = format_byte & 0x40 != 0;
        let sbr = format_byte & 0x20 != 0;
        let channel_mode = format_byte & 0x10 != 0;
        let ps = format_byte & 0x08 != 0;
        let core_sr_idx: u8 = if dac_rate {
            if sbr { 6 } else { 3 }
        } else if sbr {
            8
        } else {
            5
        };
        let ext_sr_idx: u8 = if dac_rate { 3 } else { 5 };
        let core_ch = if channel_mode { 2u8 } else { 1u8 };
        let channels = if channel_mode || ps { 2usize } else { 1usize };
        let rate = if dac_rate { 48_000 } else { 32_000 };

        // AudioSpecificConfig with 960-sample transform (DAB+ uses the
        // 960-sample AAC frame length).
        let mut asc = vec![
            (0b00010u8 << 3) | (core_sr_idx >> 1),
            ((core_sr_idx & 1) << 7) | (core_ch << 3) | 0b100,
        ];
        if sbr {
            asc.push(0x56);
            asc.push(0xE5);
            asc.push(0x80 | (ext_sr_idx << 3));
            if ps {
                let last = asc.len() - 1;
                asc[last] |= 0x05;
                asc.push(0x48);
                asc.push(0x80);
            }
        }

        let library = load_library(
            "libfdk-aac",
            &["libfdk-aac.so.2", "libfdk-aac.so.1", "libfdk-aac.so"],
        )?;
        unsafe {
            let open = *library
                .get::<AacOpenFn>(b"aacDecoder_Open\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Open",
                })?;
            let config = *library
                .get::<AacConfigFn>(b"aacDecoder_ConfigRaw\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_ConfigRaw",
                })?;
            let set_param = *library
                .get::<AacSetParamFn>(b"aacDecoder_SetParam\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_SetParam",
                })?;
            let fill = *library
                .get::<AacFillFn>(b"aacDecoder_Fill\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Fill",
                })?;
            let decode = *library
                .get::<AacDecodeFn>(b"aacDecoder_DecodeFrame\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_DecodeFrame",
                })?;
            let close = *library
                .get::<AacCloseFn>(b"aacDecoder_Close\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Close",
                })?;
            let api = FdkApi {
                open,
                config,
                set_param,
                fill,
                decode,
                close,
            };
            let handle = (api.open)(TT_MP4_RAW, 1);
            if handle.is_null() {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: -1,
                });
            }
            let decoder = AacDecoder {
                _library: library,
                api,
                handle,
                channels,
                sbr,
                pcm: vec![0i16; 960 * 2 * 2 * 2],
                rate,
            };
            let ch = channels as c_int;
            let r = (decoder.api.set_param)(handle, AAC_PCM_MIN_OUTPUT_CHANNELS, ch);
            if r != AAC_DEC_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: r as i32,
                });
            }
            let r = (decoder.api.set_param)(handle, AAC_PCM_MAX_OUTPUT_CHANNELS, ch);
            if r != AAC_DEC_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: r as i32,
                });
            }
            let mut asc_ptr = asc.as_mut_ptr();
            let mut asc_len = asc.len() as c_uint;
            let r = (decoder.api.config)(handle, &mut asc_ptr, &mut asc_len);
            if r != AAC_DEC_OK {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: r as i32,
                });
            }
            Ok(decoder)
        }
    }

    pub(crate) fn rate(&self) -> u32 {
        self.rate
    }

    /// Decode one raw AAC access unit; appends interleaved stereo f32 at the
    /// codec's native rate to `out`.
    pub(crate) fn decode(&mut self, au: &[u8], out: &mut Vec<f32>) -> Result<(), AudioCodecError> {
        if au.is_empty() {
            return Ok(());
        }
        unsafe {
            let mut ptr = au.as_ptr() as *mut u8;
            let mut len = au.len() as c_uint;
            let mut valid = au.len() as c_uint;
            let r = (self.api.fill)(self.handle, &mut ptr, &mut len, &mut valid);
            if r != AAC_DEC_OK {
                return Err(AudioCodecError::AacDecode(r));
            }
            let samples_per_ch = 960 * if self.sbr { 2 } else { 1 };
            let pcm_len = self.pcm.len() as c_int;
            let r = (self.api.decode)(self.handle, self.pcm.as_mut_ptr(), pcm_len, 0);
            if r == AAC_DEC_OK || (IS_DECODE_ERROR_MIN..=IS_DECODE_ERROR_MAX).contains(&r) {
                let total = samples_per_ch * self.channels;
                if self.channels == 1 {
                    for &s in &self.pcm[..samples_per_ch.min(total)] {
                        let f = s as f32 / 32768.0;
                        out.push(f);
                        out.push(f);
                    }
                } else {
                    for &s in &self.pcm[..total] {
                        out.push(s as f32 / 32768.0);
                    }
                }
            } else if r != 0x1002 {
                // 0x1002 = AAC_DEC_NOT_ENOUGH_BITS (not fatal).
                return Err(AudioCodecError::AacDecode(r));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Reed-Solomon RS(120, 110) over GF(256), poly 0x11D, roots a^0..a^9
// ---------------------------------------------------------------------------

struct Gf256 {
    exp: [u8; 512],
    log: [i16; 256],
}

impl Gf256 {
    fn new() -> Self {
        let mut exp = [0u8; 512];
        let mut log = [-1i16; 256];
        let mut x: u16 = 1;
        for i in 0..255 {
            let v = x as u8;
            exp[i] = v;
            log[v as usize] = i as i16;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11d;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        Gf256 { exp, log }
    }

    #[inline]
    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }

    #[inline]
    fn div(&self, a: u8, b: u8) -> u8 {
        if a == 0 {
            0
        } else {
            let mut e = self.log[a as usize] - self.log[b as usize];
            if e < 0 {
                e += 255;
            }
            self.exp[e as usize]
        }
    }

    fn pow(&self, a: u8, mut p: usize) -> u8 {
        if p == 0 {
            return 1;
        }
        if a == 0 {
            return 0;
        }
        let mut r = 1u8;
        let mut base = a;
        while p > 0 {
            if p & 1 != 0 {
                r = self.mul(r, base);
            }
            base = self.mul(base, base);
            p >>= 1;
        }
        r
    }
}

fn gf256() -> &'static Gf256 {
    static GF: std::sync::OnceLock<Gf256> = std::sync::OnceLock::new();
    GF.get_or_init(Gf256::new)
}

/// Per-syndrome multiplication tables for RS(120,110): `mul[i][v] = v *
/// alpha^i` in GF(256).  Avoids rebuilding the GF tables for every block and
/// turns the common no-error syndrome check into one lookup per byte.
struct RsSynTables {
    mul: [[u8; 256]; 10],
}

fn rs_syn_tables() -> &'static RsSynTables {
    static TABLES: std::sync::OnceLock<RsSynTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let gf = gf256();
        let mut mul = [[0u8; 256]; 10];
        for (i, table) in mul.iter_mut().enumerate() {
            for v in 1..256usize {
                table[v] = gf.exp[gf.log[v] as usize + i];
            }
        }
        RsSynTables { mul }
    })
}

fn rs_syndromes(data: &[u8; 120], tab: &RsSynTables) -> [u8; 10] {
    let mut syn = [0u8; 10];
    for &b in data.iter() {
        for i in 0..10usize {
            // SAFETY: i < 10 and syn[i] is a u8, so the table index is < 256.
            unsafe {
                let s = syn.get_unchecked_mut(i);
                *s = *tab.mul.get_unchecked(i).get_unchecked(*s as usize) ^ b;
            }
        }
    }
    syn
}

/// Correct up to 5 symbol errors in a 120-byte RS(120,110) block.
/// Returns the number of corrected symbols, or `None` if uncorrectable.
pub(crate) fn rs_decode_block(data: &mut [u8; 120]) -> Option<usize> {
    let gf = gf256();
    let tables = rs_syn_tables();
    // Syndromes S_i = C(alpha^i), i = 0..9.
    let mut synd = rs_syndromes(data, tables);
    if synd.iter().all(|&s| s == 0) {
        return Some(0);
    }

    // Berlekamp-Massey: error locator Lambda(x) = 1 + L1 x + ...
    let mut lambda = [0u8; 11];
    let mut b = [0u8; 11];
    lambda[0] = 1;
    b[0] = 1;
    let mut l = 0usize;
    let mut m = 1usize;
    let mut bb = 1u8;
    for n in 0..10 {
        let mut d = synd[n];
        for i in 1..=l.min(n) {
            d ^= gf.mul(lambda[i], synd[n - i]);
        }
        if d == 0 {
            m += 1;
            continue;
        }
        let old = lambda;
        let coef = gf.div(d, bb);
        for i in 0..=10 - m {
            if b[i] != 0 {
                lambda[i + m] ^= gf.mul(coef, b[i]);
            }
        }
        if 2 * l <= n {
            l = n + 1 - l;
            b = old;
            bb = d;
            m = 1;
        } else {
            m += 1;
        }
    }
    if l == 0 || l > 5 {
        return None;
    }

    // Omega(x) = S(x) * Lambda(x) mod x^10.
    let mut omega = [0u8; 10];
    for k in 0..10 {
        let mut acc = 0u8;
        for i in 0..=k.min(l) {
            acc ^= gf.mul(lambda[i], synd[k - i]);
        }
        omega[k] = acc;
    }

    // Chien search and Forney's formula.
    let mut roots = Vec::with_capacity(l);
    let mut corrected = 0usize;
    for p in 0..120usize {
        let deg = 119 - p;
        let x_pow = gf.exp[deg % 255];
        let x_inv = gf.exp[(255 - deg % 255) % 255];
        let mut val = 0u8;
        for i in (0..=l).rev() {
            val = gf.mul(val, x_inv) ^ lambda[i];
        }
        if val != 0 {
            continue;
        }
        roots.push(p);
        let mut om = 0u8;
        for i in (0..10).rev() {
            om = gf.mul(om, x_inv) ^ omega[i];
        }
        // Formal derivative of Lambda in characteristic 2.
        let mut deriv = 0u8;
        for i in (1..=l).step_by(2) {
            deriv ^= gf.mul(lambda[i], gf.pow(x_inv, i - 1));
        }
        if deriv == 0 {
            return None;
        }
        let magnitude = gf.mul(x_pow, gf.div(om, deriv));
        data[p] ^= magnitude;
        corrected += 1;
    }
    if roots.len() != l {
        return None;
    }
    // Verify that the syndromes now vanish.
    synd = rs_syndromes(data, tables);
    if synd.iter().any(|&s| s != 0) {
        return None;
    }
    Some(corrected)
}

/// FireCode CRC used on DAB+ audio superframe headers (poly 0x782F,
/// initial value 0, no final inversion).
pub(crate) fn firecode_crc(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        for bit in (0..8).rev() {
            let feedback = ((crc >> 15) & 1) ^ (((b >> bit) & 1) as u16);
            crc <<= 1;
            if feedback != 0 {
                crc ^= 0x782F;
            }
        }
    }
    crc
}

/// CRC-16 CCITT used for each DAB+ access unit (init 0xFFFF, inverted).
pub(crate) fn crc16_ccitt(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// DAB+ superframe decoder
// ---------------------------------------------------------------------------

pub(crate) struct DabPlusDecoder {
    frame_len: usize,
    frames: Vec<u8>,
    frame_count: usize,
    scratch: Vec<u8>,
    aac: Option<AacDecoder>,
    aac_format: Option<u8>,
    resampler: Linear48,
    pub(crate) rs_corrections: u64,
    pub(crate) rs_uncorrectable: u64,
    pub(crate) au_ok: u64,
    pub(crate) au_crc_errors: u64,
}

impl DabPlusDecoder {
    pub(crate) fn new() -> Self {
        DabPlusDecoder {
            frame_len: 0,
            frames: Vec::new(),
            frame_count: 0,
            scratch: Vec::new(),
            aac: None,
            aac_format: None,
            resampler: Linear48::new(),
            rs_corrections: 0,
            rs_uncorrectable: 0,
            au_ok: 0,
            au_crc_errors: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.frame_len = 0;
        self.frames.clear();
        self.frame_count = 0;
        self.aac = None;
        self.aac_format = None;
        self.resampler = Linear48::new();
    }

    /// Feed one logical sub-channel frame (one CIF, 24 ms) of DAB+ bytes and
    /// append decoded 48 kHz stereo f32 PCM to `out`.
    pub(crate) fn feed(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<(), AudioCodecError> {
        if data.len() < 10 || (5 * data.len()) % 120 != 0 {
            if self.frame_len != data.len() {
                self.reset();
            }
            return Err(AudioCodecError::BadFrameLength(data.len()));
        }
        if self.frame_len == 0 {
            self.frame_len = data.len();
            let sf_len = 5 * self.frame_len;
            self.frames = vec![0u8; sf_len];
            self.scratch = vec![0u8; sf_len];
        } else if self.frame_len != data.len() {
            self.reset();
            return self.feed(data, out);
        }
        let len = self.frame_len;
        if self.frame_count < 5 {
            let off = self.frame_count * len;
            self.frames[off..off + len].copy_from_slice(data);
            self.frame_count += 1;
            if self.frame_count < 5 {
                return Ok(());
            }
        } else {
            // Slide the window by one logical frame until the superframe
            // fire-code syncs.
            let total = len * 5;
            self.frames.copy_within(len..total, 0);
            self.frames[total - len..].copy_from_slice(data);
        }

        let sf_len = self.frames.len();
        self.scratch.copy_from_slice(&self.frames);

        // Reed-Solomon de-interleave and decode: the superframe is
        // `sf_len/120` interleaved RS(120,110) codewords.
        let subch_index = sf_len / 120;
        let mut total_corr = 0usize;
        let mut uncorrectable = false;
        for i in 0..subch_index {
            let mut block = [0u8; 120];
            for (pos, slot) in block.iter_mut().enumerate() {
                *slot = self.scratch[pos * subch_index + i];
            }
            match rs_decode_block(&mut block) {
                Some(c) => {
                    total_corr += c;
                    for (pos, &val) in block.iter().enumerate() {
                        self.scratch[pos * subch_index + i] = val;
                    }
                }
                None => uncorrectable = true,
            }
        }
        self.rs_corrections += total_corr as u64;
        if uncorrectable {
            self.rs_uncorrectable += 1;
        }

        let sf = &self.scratch;
        // Symbol sync: FireCode over bytes 2..10, plus a guard against an
        // all-zero payload.
        if sf[3] == 0 && sf[4] == 0 {
            return Ok(());
        }
        let stored = ((sf[0] as u16) << 8) | sf[1] as u16;
        if stored != firecode_crc(&sf[2..11]) {
            return Ok(());
        }

        let format = sf[2];
        if self.aac_format != Some(format) {
            self.aac = None;
            match AacDecoder::new(format) {
                Ok(decoder) => {
                    self.aac_format = Some(format);
                    self.resampler = Linear48::new();
                    self.resampler.set_rate(decoder.rate());
                    self.aac = Some(decoder);
                }
                Err(error) => {
                    self.aac_format = None;
                    return Err(error);
                }
            }
        }
        let dac_rate = format & 0x40 != 0;
        let sbr = format & 0x20 != 0;
        let num_aus = if dac_rate {
            if sbr { 3 } else { 6 }
        } else if sbr {
            2
        } else {
            4
        };
        let mut starts = [0usize; 7];
        starts[0] = if dac_rate {
            if sbr { 6 } else { 11 }
        } else if sbr {
            5
        } else {
            8
        };
        starts[num_aus] = subch_index * 110;
        starts[1] = ((sf[3] as usize) << 4) | (sf[4] as usize >> 4);
        if num_aus >= 3 {
            starts[2] = (((sf[4] & 0x0F) as usize) << 8) | sf[5] as usize;
        }
        if num_aus >= 4 {
            starts[3] = ((sf[6] as usize) << 4) | (sf[7] as usize >> 4);
        }
        if num_aus == 6 {
            starts[4] = (((sf[7] & 0x0F) as usize) << 8) | sf[8] as usize;
            starts[5] = ((sf[9] as usize) << 4) | (sf[10] as usize >> 4);
        }
        for i in 0..num_aus {
            if starts[i] >= starts[i + 1] || starts[i + 1] > subch_index * 110 {
                return Ok(());
            }
        }
        for i in 0..num_aus {
            let au = &sf[starts[i]..starts[i + 1]];
            if au.len() < 3 {
                continue;
            }
            let data_len = au.len() - 2;
            let stored = ((au[data_len] as u16) << 8) | au[data_len + 1] as u16;
            if stored != crc16_ccitt(&au[..data_len]) {
                self.au_crc_errors += 1;
                continue;
            }
            self.au_ok += 1;
            let mut raw = Vec::with_capacity(data_len * 2 + 64);
            if let Some(aac) = self.aac.as_mut() {
                // A decode error on one (CRC-valid) access unit is not fatal;
                // drop it and keep the superframe stream running.
                if aac.decode(&au[..data_len], &mut raw).is_ok() {
                    self.resampler.process(&raw, out);
                }
            }
        }
        // A complete superframe was decoded; start a fresh one.
        self.frame_count = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rs_encode(msg: &[u8; 110]) -> [u8; 120] {
        let gf = Gf256::new();
        // Generator polynomial g(x) = prod_{i=0..9} (x - alpha^i).
        let mut gen_poly = vec![1u8];
        for i in 0..10 {
            let root = gf.exp[i];
            let mut next = vec![0u8; gen_poly.len() + 1];
            for (j, &c) in gen_poly.iter().enumerate() {
                next[j] ^= c;
                next[j + 1] ^= gf.mul(c, root);
            }
            gen_poly = next;
        }
        // Polynomial division of msg(x) * x^10 by g(x).
        let mut work = vec![0u8; 120];
        work[..110].copy_from_slice(msg);
        for i in 0..110 {
            let coef = work[i];
            if coef == 0 {
                continue;
            }
            for j in 0..=10 {
                work[i + j] ^= gf.mul(gen_poly[j], coef);
            }
        }
        let mut out = [0u8; 120];
        out[..110].copy_from_slice(msg);
        out[110..].copy_from_slice(&work[110..]);
        out
    }

    #[test]
    fn rs_roundtrip_and_error_correction() {
        let msg: [u8; 110] = std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut cw = rs_encode(&msg);
        // Clean decode.
        let mut clean = cw;
        assert_eq!(rs_decode_block(&mut clean), Some(0));
        assert_eq!(&clean[..110], &msg);
        // Up to five byte errors.
        for positions in [
            vec![0usize, 1, 2, 3, 4],
            vec![0, 20, 55, 109, 119],
            vec![17, 53, 88, 101, 117],
        ] {
            cw = rs_encode(&msg);
            for &p in &positions {
                cw[p] ^= 0x5A ^ (p as u8);
            }
            assert_eq!(rs_decode_block(&mut cw), Some(positions.len()));
            assert_eq!(&cw[..110], &msg);
        }
        // Six errors cannot be corrected reliably.
        cw = rs_encode(&msg);
        for p in [0, 10, 30, 50, 70, 90] {
            cw[p] ^= 0xFF;
        }
        let mut bad = cw;
        let _ = rs_decode_block(&mut bad);
    }

    #[test]
    fn firecode_matches_known_vector() {
        // All-zero payload: the LFSR stays zero.
        assert_eq!(firecode_crc(&[0u8; 9]), 0);
        // Single 0x01 at the end is a pure polynomial divide check.
        let c = firecode_crc(&[0, 0, 0, 0, 0, 0, 0, 0, 1]);
        // x^16 mod (x^16 + ... ) is not zero for a nonzero input.
        assert_ne!(c, 0);
    }

    #[test]
    fn linear_resampler_upsamples_32k_to_48k() {
        let mut r = Linear48::new();
        r.set_rate(32_000);
        let input: Vec<f32> = (0..32).flat_map(|i| [i as f32, i as f32]).collect();
        let mut out = Vec::new();
        r.process(&input, &mut out);
        // 32 frames at 32 kHz are 1 ms; at 48 kHz that is 48 frames.
        let second: Vec<f32> = (32..64).flat_map(|i| [i as f32, i as f32]).collect();
        r.process(&second, &mut out);
        assert!(
            (out.len() / 2) >= 94 && (out.len() / 2) <= 98,
            "{}",
            out.len()
        );
    }
}

// ---------------------------------------------------------------------------
// ADTS AAC via libfdk-aac (DVB / transport streams)
// ---------------------------------------------------------------------------

const TT_MP4_ADTS: c_int = 2;
type AacInfoFn = unsafe extern "C" fn(*mut c_void) -> *const c_int;

struct AdtsFdkApi {
    open: AacOpenFn,
    set_param: AacSetParamFn,
    fill: AacFillFn,
    decode: AacDecodeFn,
    close: AacCloseFn,
    info: AacInfoFn,
}

/// Streaming ADTS AAC decoder (used by the DVB-T audio extraction path).
/// Accepts arbitrary byte chunks, finds ADTS frames, and appends interleaved
/// stereo f32 PCM at the decoder's native output rate to `out`.
pub(crate) struct AdtsAacDecoder {
    _library: Library,
    api: AdtsFdkApi,
    handle: *mut c_void,
    buf: Vec<u8>,
    pcm: Vec<i16>,
    rate: u32,
    /// Decoder output delay in samples reported by libfdk-aac
    /// (`CStreamInfo.outputDelay`), used to align PTS with presented samples.
    output_delay: u32,
}

unsafe impl Send for AdtsAacDecoder {}

impl Drop for AdtsAacDecoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
        }
    }
}

impl AdtsAacDecoder {
    pub(crate) fn new() -> Result<Self, AudioCodecError> {
        let library = load_library(
            "libfdk-aac",
            &["libfdk-aac.so.2", "libfdk-aac.so.1", "libfdk-aac.so"],
        )?;
        unsafe {
            let open = *library
                .get::<AacOpenFn>(b"aacDecoder_Open\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Open",
                })?;
            let set_param = *library
                .get::<AacSetParamFn>(b"aacDecoder_SetParam\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_SetParam",
                })?;
            let fill = *library
                .get::<AacFillFn>(b"aacDecoder_Fill\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Fill",
                })?;
            let decode = *library
                .get::<AacDecodeFn>(b"aacDecoder_DecodeFrame\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_DecodeFrame",
                })?;
            let close = *library
                .get::<AacCloseFn>(b"aacDecoder_Close\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Close",
                })?;
            let info = *library
                .get::<AacInfoFn>(b"aacDecoder_GetStreamInfo\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_GetStreamInfo",
                })?;
            let api = AdtsFdkApi {
                open,
                set_param,
                fill,
                decode,
                close,
                info,
            };
            let handle = (api.open)(TT_MP4_ADTS, 1);
            if handle.is_null() {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: -1,
                });
            }
            let dec = AdtsAacDecoder {
                _library: library,
                api,
                handle,
                buf: Vec::with_capacity(8192),
                pcm: vec![0i16; 4096 * 2],
                rate: 48_000,
                output_delay: 0,
            };
            let _ = (dec.api.set_param)(handle, AAC_PCM_MIN_OUTPUT_CHANNELS, 1);
            let r = (dec.api.set_param)(handle, AAC_PCM_MAX_OUTPUT_CHANNELS, 2);
            if r != AAC_DEC_OK {
                (dec.api.close)(handle);
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: r as i32,
                });
            }
            Ok(dec)
        }
    }

    pub(crate) fn rate(&self) -> u32 {
        self.rate
    }

    /// Decoder output delay in samples (`CStreamInfo.outputDelay`).
    pub(crate) fn output_delay(&self) -> u32 {
        self.output_delay
    }

    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.output_delay = 0;
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
        }
        self.handle = unsafe { (self.api.open)(TT_MP4_ADTS, 1) };
        if !self.handle.is_null() {
            unsafe {
                (self.api.set_param)(self.handle, AAC_PCM_MIN_OUTPUT_CHANNELS, 1);
                (self.api.set_param)(self.handle, AAC_PCM_MAX_OUTPUT_CHANNELS, 2);
            }
        }
    }

    /// Feed ADTS bytes and append decoded stereo PCM (native rate) to `out`.
    pub(crate) fn feed(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<(), AudioCodecError> {
        if data.is_empty() || self.handle.is_null() {
            return Ok(());
        }
        self.buf.extend_from_slice(data);
        loop {
            // Find an ADTS sync word (12 bits: 0xFFF).
            let Some(pos) = self
                .buf
                .windows(2)
                .position(|w| w[0] == 0xFF && (w[1] & 0xF0) == 0xF0)
            else {
                // Keep a possible trailing 0xFF for the next chunk.
                if self.buf.last() == Some(&0xFF) {
                    let b = *self.buf.last().unwrap();
                    self.buf.clear();
                    self.buf.push(b);
                } else {
                    self.buf.clear();
                }
                return Ok(());
            };
            if pos > 0 {
                self.buf.drain(0..pos);
            }
            if self.buf.len() < 7 {
                return Ok(());
            }
            let protection_absent = self.buf[1] & 1 != 0;
            let header_len = if protection_absent { 7 } else { 9 };
            let frame_len = (((self.buf[3] & 3) as usize) << 11)
                | ((self.buf[4] as usize) << 3)
                | ((self.buf[5] as usize) >> 5);
            if frame_len < header_len || frame_len > 8192 {
                self.buf.drain(0..1);
                continue;
            }
            if self.buf.len() < frame_len {
                return Ok(());
            }
            let frame: Vec<u8> = self.buf[..frame_len].to_vec();
            let mut ptr = frame.as_ptr() as *mut u8;
            let mut len = frame.len() as c_uint;
            let mut valid = frame.len() as c_uint;
            unsafe {
                let r = (self.api.fill)(self.handle, &mut ptr, &mut len, &mut valid);
                if r != AAC_DEC_OK {
                    self.buf.drain(0..frame_len);
                    continue;
                }
                let r = (self.api.decode)(
                    self.handle,
                    self.pcm.as_mut_ptr(),
                    self.pcm.len() as c_int,
                    0,
                );
                if r == AAC_DEC_OK || (IS_DECODE_ERROR_MIN..=IS_DECODE_ERROR_MAX).contains(&r) {
                    let info = (self.api.info)(self.handle);
                    if !info.is_null() {
                        let sample_rate = std::ptr::read(info.add(0));
                        let frame_size = std::ptr::read(info.add(1));
                        let channels = std::ptr::read(info.add(2));
                        // CStreamInfo field order (FDK-AAC 2.x):
                        // sampleRate, frameSize, numChannels, pChannelType,
                        // pChannelIndices, aacSampleRate(8), profile(9), aot(10),
                        // channelConfig(11), bitRate(12), aacSamplesPerFrame(13),
                        // aacNumChannels(14), extAot(15), extSamplingRate(16),
                        // outputDelay(17, INT).
                        let output_delay = std::ptr::read(info.add(17)) as u32;
                        if output_delay <= 8192 {
                            self.output_delay = output_delay;
                        }
                        if sample_rate > 0 {
                            self.rate = sample_rate as u32;
                        }
                        let fs = frame_size.max(0) as usize;
                        let ch = channels.max(1) as usize;
                        if fs > 0 && fs * ch <= self.pcm.len() {
                            if ch == 1 {
                                for i in 0..fs {
                                    let s = self.pcm[i] as f32 / 32768.0;
                                    out.push(s);
                                    out.push(s);
                                }
                            } else {
                                for i in 0..fs {
                                    out.push(self.pcm[i * ch] as f32 / 32768.0);
                                    out.push(self.pcm[i * ch + 1] as f32 / 32768.0);
                                }
                            }
                        }
                    }
                }
            }
            self.buf.drain(0..frame_len);
        }
    }
}

// ---------------------------------------------------------------------------
// LOAS/LATM AAC via libfdk-aac (DVB-T2 transport streams)
// ---------------------------------------------------------------------------

const TT_MP4_LOAS: c_int = 10;

/// Streaming LOAS (LATM audio sync stream) decoder.  DVB-T2 PES payloads for
/// stream_type 0x11 carry LOAS frames (`0x2B7` sync + 13-bit length + LATM
/// AudioMuxElement); libfdk-aac parses the StreamMuxConfig and access units.
pub(crate) struct LoasAacDecoder {
    _library: Library,
    api: AdtsFdkApi,
    handle: *mut c_void,
    buf: Vec<u8>,
    pcm: Vec<i16>,
    rate: u32,
    /// Decoder output delay in samples (`CStreamInfo.outputDelay`).
    output_delay: u32,
}

unsafe impl Send for LoasAacDecoder {}

impl Drop for LoasAacDecoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
        }
    }
}

impl LoasAacDecoder {
    pub(crate) fn new() -> Result<Self, AudioCodecError> {
        let library = load_library(
            "libfdk-aac",
            &["libfdk-aac.so.2", "libfdk-aac.so.1", "libfdk-aac.so"],
        )?;
        unsafe {
            let open = *library
                .get::<AacOpenFn>(b"aacDecoder_Open\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Open",
                })?;
            let set_param = *library
                .get::<AacSetParamFn>(b"aacDecoder_SetParam\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_SetParam",
                })?;
            let fill = *library
                .get::<AacFillFn>(b"aacDecoder_Fill\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Fill",
                })?;
            let decode = *library
                .get::<AacDecodeFn>(b"aacDecoder_DecodeFrame\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_DecodeFrame",
                })?;
            let close = *library
                .get::<AacCloseFn>(b"aacDecoder_Close\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_Close",
                })?;
            let info = *library
                .get::<AacInfoFn>(b"aacDecoder_GetStreamInfo\0")
                .map_err(|_| AudioCodecError::MissingSymbol {
                    lib: "libfdk-aac",
                    symbol: "aacDecoder_GetStreamInfo",
                })?;
            let api = AdtsFdkApi {
                open,
                set_param,
                fill,
                decode,
                close,
                info,
            };
            let handle = (api.open)(TT_MP4_LOAS, 1);
            if handle.is_null() {
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: -1,
                });
            }
            let dec = LoasAacDecoder {
                _library: library,
                api,
                handle,
                buf: Vec::with_capacity(8192),
                pcm: vec![0i16; 2048 * 2 * 2],
                rate: 48_000,
                output_delay: 0,
            };
            let _ = (dec.api.set_param)(handle, AAC_PCM_MIN_OUTPUT_CHANNELS, 1);
            let r = (dec.api.set_param)(handle, AAC_PCM_MAX_OUTPUT_CHANNELS, 2);
            if r != AAC_DEC_OK {
                (dec.api.close)(handle);
                return Err(AudioCodecError::CodecFailure {
                    lib: "libfdk-aac",
                    code: r as i32,
                });
            }
            Ok(dec)
        }
    }

    pub(crate) fn rate(&self) -> u32 {
        self.rate
    }

    /// Decoder output delay in samples (`CStreamInfo.outputDelay`).
    pub(crate) fn output_delay(&self) -> u32 {
        self.output_delay
    }

    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.output_delay = 0;
        if !self.handle.is_null() {
            unsafe { (self.api.close)(self.handle) };
        }
        self.handle = unsafe { (self.api.open)(TT_MP4_LOAS, 1) };
        if !self.handle.is_null() {
            unsafe {
                (self.api.set_param)(self.handle, AAC_PCM_MIN_OUTPUT_CHANNELS, 1);
                (self.api.set_param)(self.handle, AAC_PCM_MAX_OUTPUT_CHANNELS, 2);
            }
        }
    }

    /// Feed LATM/LOAS bytes (e.g. from PES payloads) and append decoded
    /// stereo PCM at the native rate to `out`.
    pub(crate) fn feed(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<(), AudioCodecError> {
        if data.is_empty() || self.handle.is_null() {
            return Ok(());
        }
        self.buf.extend_from_slice(data);
        loop {
            // LOAS AudioSyncStream: 11-bit sync 0x2B7 (first two bytes 0x56 Ex)
            // followed by 13-bit audioMuxLengthBytes.
            let Some(pos) = self
                .buf
                .windows(3)
                .position(|w| ((w[0] as u16) << 3 | (w[1] as u16 >> 5)) == 0x2B7)
            else {
                if self.buf.len() > 2 {
                    let keep = self.buf.len() - 2;
                    self.buf.drain(0..keep);
                }
                return Ok(());
            };
            if pos > 0 {
                self.buf.drain(0..pos);
            }
            if self.buf.len() < 3 {
                return Ok(());
            }
            let mux_len = (((self.buf[1] & 0x1F) as usize) << 8) | self.buf[2] as usize;
            let frame_len = 3 + mux_len;
            if frame_len < 4 || frame_len > 16384 {
                self.buf.drain(0..1);
                continue;
            }
            if self.buf.len() < frame_len {
                return Ok(());
            }
            let frame: Vec<u8> = self.buf[..frame_len].to_vec();
            let mut ptr = frame.as_ptr() as *mut u8;
            let mut len = frame.len() as c_uint;
            let mut valid = frame.len() as c_uint;
            unsafe {
                let r = (self.api.fill)(self.handle, &mut ptr, &mut len, &mut valid);
                if r != AAC_DEC_OK {
                    self.buf.drain(0..frame_len);
                    continue;
                }
                let r = (self.api.decode)(
                    self.handle,
                    self.pcm.as_mut_ptr(),
                    self.pcm.len() as c_int,
                    0,
                );
                if r == AAC_DEC_OK || (IS_DECODE_ERROR_MIN..=IS_DECODE_ERROR_MAX).contains(&r) {
                    let info = (self.api.info)(self.handle);
                    if !info.is_null() {
                        let sample_rate = std::ptr::read(info.add(0));
                        let frame_size = std::ptr::read(info.add(1));
                        let channels = std::ptr::read(info.add(2));
                        // CStreamInfo field order (FDK-AAC 2.x):
                        // sampleRate, frameSize, numChannels, pChannelType,
                        // pChannelIndices, aacSampleRate(8), profile(9), aot(10),
                        // channelConfig(11), bitRate(12), aacSamplesPerFrame(13),
                        // aacNumChannels(14), extAot(15), extSamplingRate(16),
                        // outputDelay(17, INT).
                        let output_delay = std::ptr::read(info.add(17)) as u32;
                        if output_delay <= 8192 {
                            self.output_delay = output_delay;
                        }
                        if sample_rate > 0 {
                            self.rate = sample_rate as u32;
                        }
                        let fs = frame_size.max(0) as usize;
                        let ch = channels.max(1) as usize;
                        if fs > 0 && fs * ch <= self.pcm.len() {
                            if ch == 1 {
                                for i in 0..fs {
                                    let s = self.pcm[i] as f32 / 32768.0;
                                    out.push(s);
                                    out.push(s);
                                }
                            } else {
                                for i in 0..fs {
                                    out.push(self.pcm[i * ch] as f32 / 32768.0);
                                    out.push(self.pcm[i * ch + 1] as f32 / 32768.0);
                                }
                            }
                        }
                    }
                }
            }
            self.buf.drain(0..frame_len);
        }
    }
}
