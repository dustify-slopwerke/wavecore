//! BPQ NET/ROM L4 compression.
//!
//! LinBPQ signals compressed information frames with the `L4COMP` flag
//! (bit `0x10` of the transport control byte) and carries a standard zlib
//! stream in the payload (`L2Compressit` uses `deflateInit` at
//! `Z_BEST_COMPRESSION`; `doinflate` uses `inflate`).  Compression is
//! negotiated through the BPQ parameter extension: the CONNREQ timeout bit
//! `0x4000` offers it, and the extended CONNACK byte bit `0x80` accepts it.
//!
//! A compressed block is split across INFO frames; every fragment except the
//! last has [`crate::netrom::NR_MORE_FLAG`] set.  BPQ expands at most 8192
//! bytes per block, so [`NR_MAX_UNCOMPRESSED`] caps our output as well.

use std::fmt;
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

/// Largest decompressed block BPQ will emit (`char Buffer[8192]`).
pub const NR_MAX_UNCOMPRESSED: usize = 8192;

/// Refuse to buffer absurd compressed streams even before expanding them.
pub const NR_MAX_COMPRESSED: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressError {
    /// The stream is not valid zlib data or is truncated.
    Invalid,
    /// The expanded (or received) data exceeds the block limit.
    TooLarge,
}

impl fmt::Display for CompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompressError::Invalid => write!(f, "invalid NET/ROM compressed block"),
            CompressError::TooLarge => write!(f, "NET/ROM compressed block is too large"),
        }
    }
}

impl std::error::Error for CompressError {}

/// Compress one block with the same zlib settings BPQ uses.
pub fn compress(data: &[u8]) -> Result<Vec<u8>, CompressError> {
    if data.len() > NR_MAX_COMPRESSED {
        return Err(CompressError::TooLarge);
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
    encoder
        .write_all(data)
        .map_err(|_| CompressError::Invalid)?;
    encoder.finish().map_err(|_| CompressError::Invalid)
}

/// Expand one complete zlib block, refusing to produce more than `max_len`
/// bytes (a decompression bomb guard).
pub fn decompress(data: &[u8], max_len: usize) -> Result<Vec<u8>, CompressError> {
    if data.len() > NR_MAX_COMPRESSED {
        return Err(CompressError::TooLarge);
    }
    let mut decoder = ZlibDecoder::new(data);
    let mut out = Vec::new();
    let mut buf = [0u8; 2048];
    loop {
        let n = decoder.read(&mut buf).map_err(|_| CompressError::Invalid)?;
        if n == 0 {
            break;
        }
        if out.len() + n > max_len {
            return Err(CompressError::TooLarge);
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_text() {
        let data = b"NET/ROM compression test. ".repeat(40);
        let packed = compress(&data).unwrap();
        assert!(packed.len() < data.len(), "repetitive data should shrink");
        assert_eq!(decompress(&packed, NR_MAX_UNCOMPRESSED).unwrap(), data);
    }

    #[test]
    fn decodes_a_reference_zlib_stream() {
        // `python3 -c 'import zlib; zlib.compress(b"hello hello hello", 9)'`
        let packed = [
            120u8, 218, 203, 72, 205, 201, 201, 87, 200, 64, 144, 0, 58, 46, 6, 125,
        ];
        assert_eq!(
            decompress(&packed, NR_MAX_UNCOMPRESSED).unwrap(),
            b"hello hello hello"
        );
    }

    #[test]
    fn rejects_corrupt_and_truncated_streams() {
        assert_eq!(decompress(b"not zlib", 8192), Err(CompressError::Invalid));
        let packed = compress(b"some data that should be truncated").unwrap();
        assert_eq!(
            decompress(&packed[..packed.len() / 2], 8192),
            Err(CompressError::Invalid)
        );
    }

    #[test]
    fn enforces_the_expansion_limit() {
        let data = vec![b'a'; NR_MAX_UNCOMPRESSED + 1];
        let packed = compress(&data).unwrap();
        assert_eq!(
            decompress(&packed, NR_MAX_UNCOMPRESSED),
            Err(CompressError::TooLarge)
        );
    }
}
