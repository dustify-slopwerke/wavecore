//! Small bit-order helpers shared by the pager, ACARS and digital-voice
//! decoders.
//!
//! Radio protocols disagree about bit order, so the helpers here make the
//! choice explicit instead of hiding it in shifts scattered through the
//! decoders.  [`BitReader`] and [`BitWriter`] each carry an `msb_first` flag:
//!
//! * `msb_first == true` is the order used by POCSAG/FLEX codewords, DMR,
//!   P25 and M17 (the first bit read is the most significant bit of the
//!   value).
//! * `msb_first == false` is used by ACARS characters and a few D-STAR
//!   fields (the first bit read is the least significant bit).

/// Number of set bits in a 32-bit word.
#[inline]
pub fn popcount_u32(mut x: u32) -> u32 {
    x = x - ((x >> 1) & 0x5555_5555);
    x = (x & 0x3333_3333) + ((x >> 2) & 0x3333_3333);
    x = (x + (x >> 4)) & 0x0F0F_0F0F;
    (x.wrapping_mul(0x0101_0101)) >> 24
}

/// Hamming distance between the low `bits` bits of two values.
#[inline]
pub fn hamming_distance(a: u32, b: u32, bits: u32) -> u32 {
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    popcount_u32((a ^ b) & mask)
}

/// Read a bit stream in a configurable order.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
    msb_first: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8], msb_first: bool) -> Self {
        Self {
            data,
            bit: 0,
            msb_first,
        }
    }

    pub fn position(&self) -> usize {
        self.bit
    }

    pub fn remaining(&self) -> usize {
        self.data.len() * 8 - self.bit.min(self.data.len() * 8)
    }

    /// Read one bit.  Past the end of the buffer this returns `false`, which is
    /// the neutral fill value for every protocol we decode.
    pub fn bit(&mut self) -> bool {
        let idx = self.bit;
        self.bit += 1;
        let byte = idx / 8;
        if byte >= self.data.len() {
            return false;
        }
        let shift = if self.msb_first {
            7 - (idx % 8)
        } else {
            idx % 8
        };
        (self.data[byte] >> shift) & 1 != 0
    }

    /// Read `n` bits (0..=32) into a `u32`, first bit read becoming the most
    /// significant bit of the result regardless of the stream bit order.
    pub fn bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.bit());
        }
        v
    }

    /// Read `n` bits and assemble them with the first bit in the least
    /// significant position.
    pub fn bits_lsb(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            if self.bit() {
                v |= 1 << i;
            }
        }
        v
    }

    /// Read `n` bytes (8 bits each, assembled MSB-first within the byte).
    pub fn bytes(&mut self, out: &mut [u8]) {
        for b in out.iter_mut() {
            *b = self.bits(8) as u8;
        }
    }

    pub fn skip(&mut self, n: usize) {
        self.bit = self.bit.saturating_add(n);
    }
}

/// Write a bit stream in a configurable order.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    bit: usize,
    msb_first: bool,
}

impl BitWriter {
    pub fn new(msb_first: bool) -> Self {
        Self {
            bytes: Vec::new(),
            bit: 0,
            msb_first,
        }
    }

    pub fn with_capacity(msb_first: bool, bytes: usize) -> Self {
        Self {
            bytes: vec![0; bytes],
            bit: 0,
            msb_first,
        }
    }

    pub fn bit_len(&self) -> usize {
        self.bit
    }

    pub fn push(&mut self, value: bool) {
        let byte = self.bit / 8;
        if byte >= self.bytes.len() {
            self.bytes.push(0);
        }
        let shift = if self.msb_first {
            7 - (self.bit % 8)
        } else {
            self.bit % 8
        };
        if value {
            self.bytes[byte] |= 1 << shift;
        }
        self.bit += 1;
    }

    /// Push the low `n` bits of `value`, most significant first.
    pub fn push_bits(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.push((value >> i) & 1 != 0);
        }
    }

    /// Push the low `n` bits of `value`, least significant first.
    pub fn push_bits_lsb(&mut self, value: u32, n: u32) {
        for i in 0..n {
            self.push((value >> i) & 1 != 0);
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.push_bits(u32::from(b), 8);
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Reverse the low `n` bits of `value`.
#[inline]
pub fn reverse_bits(value: u32, n: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..n {
        out = (out << 1) | ((value >> i) & 1);
    }
    out
}

/// Pack a slice of booleans into bytes, most significant bit first.
pub fn pack_bits_msb(bits: &[bool]) -> Vec<u8> {
    let mut w = BitWriter::new(true);
    for &b in bits {
        w.push(b);
    }
    w.into_bytes()
}

/// Pack a slice of booleans into bytes, least significant bit first.
pub fn pack_bits_lsb(bits: &[bool]) -> Vec<u8> {
    let mut w = BitWriter::new(false);
    for &b in bits {
        w.push(b);
    }
    w.into_bytes()
}

/// Unpack the low `count` bits of a byte buffer into booleans, MSB first.
pub fn unpack_bits_msb(bytes: &[u8], count: usize) -> Vec<bool> {
    let mut r = BitReader::new(bytes, true);
    (0..count).map(|_| r.bit()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_reader_writer_msb_roundtrip() {
        let mut w = BitWriter::new(true);
        w.push_bits(0b1011_0101, 8);
        w.push_bits(0b1, 1);
        w.push_bits(0b0110, 4);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes, true);
        assert_eq!(r.bits(8), 0b1011_0101);
        assert_eq!(r.bits(1), 1);
        assert_eq!(r.bits(4), 0b0110);
    }

    #[test]
    fn bit_reader_writer_lsb_roundtrip() {
        let mut w = BitWriter::new(false);
        w.push_bits_lsb(0b1011_0101, 8);
        w.push_bits_lsb(0b011, 3);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes, false);
        assert_eq!(r.bits_lsb(8), 0b1011_0101);
        assert_eq!(r.bits_lsb(3), 0b011);
    }

    #[test]
    fn hamming_helpers() {
        assert_eq!(popcount_u32(0xF0F0_0001), 9);
        assert_eq!(hamming_distance(0b1010, 0b0011, 4), 2);
        assert_eq!(reverse_bits(0b0011, 4), 0b1100);
    }
}
