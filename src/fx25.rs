//! FX.25 forward-error-correction framing for AX.25.
//!
//! FX.25 wraps an AX.25 frame (with FCS) in HDLC bit stuffing, pads to a
//! fixed radio block, and protects it with a Reed-Solomon code over GF(256)
//! (polynomial 0x11d, three variants with 16, 32 or 64 check bytes and
//! shortened block sizes). A 64-bit correlation tag preceding the block
//! identifies the format. Frames are transmitted as a normal NRZI bit stream;
//! this module provides the encoder, an RS(255,k) encoder/decoder and a
//! bitstream deframer that also removes bit stuffing and verifies the FCS.

use crate::crc::crc16_x25;

pub const FX25_TAG_COUNT: usize = 11;

#[derive(Clone, Copy, Debug)]
struct TagInfo {
    value: u64,
    k_data_radio: usize,
    nroots: usize,
    k_data_rs: usize,
}

const A0: u8 = 255;

const TAGS: [TagInfo; 12] = [
    TagInfo {
        value: 0,
        k_data_radio: 0,
        nroots: 0,
        k_data_rs: 0,
    },
    TagInfo {
        value: 0xB74DB7DF8A532F3E,
        k_data_radio: 239,
        nroots: 16,
        k_data_rs: 239,
    },
    TagInfo {
        value: 0x26FF60A600CC8FDE,
        k_data_radio: 128,
        nroots: 16,
        k_data_rs: 239,
    },
    TagInfo {
        value: 0xC7DC0508F3D9B09E,
        k_data_radio: 64,
        nroots: 16,
        k_data_rs: 239,
    },
    TagInfo {
        value: 0x8F056EB4369660EE,
        k_data_radio: 32,
        nroots: 16,
        k_data_rs: 239,
    },
    TagInfo {
        value: 0x6E260B1AC5835FAE,
        k_data_radio: 223,
        nroots: 32,
        k_data_rs: 223,
    },
    TagInfo {
        value: 0xFF94DC634F1CFF4E,
        k_data_radio: 128,
        nroots: 32,
        k_data_rs: 223,
    },
    TagInfo {
        value: 0x1EB7B9CDBC09C00E,
        k_data_radio: 64,
        nroots: 32,
        k_data_rs: 223,
    },
    TagInfo {
        value: 0xDBF869BD2DBB1776,
        k_data_radio: 32,
        nroots: 32,
        k_data_rs: 223,
    },
    TagInfo {
        value: 0x3ADB0C13DEAE2836,
        k_data_radio: 191,
        nroots: 64,
        k_data_rs: 191,
    },
    TagInfo {
        value: 0xAB69DB6A543188D6,
        k_data_radio: 128,
        nroots: 64,
        k_data_rs: 191,
    },
    TagInfo {
        value: 0x4A4ABEC4A724B796,
        k_data_radio: 64,
        nroots: 64,
        k_data_rs: 191,
    },
];

struct RsCode {
    nroots: usize,
    fcr: usize,
    alpha_to: [u8; 256],
    index_of: [u8; 256],
    genpoly: Vec<u8>,
}

impl RsCode {
    fn new(nroots: usize) -> Self {
        Self::new_with_fcr(nroots, 1)
    }

    fn new_with_fcr(nroots: usize, fcr: usize) -> Self {
        let mut alpha_to = [0u8; 256];
        let mut index_of = [0u8; 256];
        index_of[0] = A0;
        alpha_to[A0 as usize] = 0;
        let mut sr: usize = 1;
        for i in 0..255usize {
            index_of[sr] = i as u8;
            alpha_to[i] = sr as u8;
            sr <<= 1;
            if sr & 0x100 != 0 {
                sr ^= 0x11d;
            }
            sr &= 0xff;
        }
        let mut genpoly = vec![0u8; nroots + 1];
        genpoly[0] = 1;
        for i in 0..nroots {
            let root = (i + fcr) % 255;
            genpoly[i + 1] = 1;
            for j in (1..=i).rev() {
                genpoly[j] = if genpoly[j] != 0 {
                    let idx = (index_of[genpoly[j] as usize] as usize + root) % 255;
                    genpoly[j - 1] ^ alpha_to[idx]
                } else {
                    genpoly[j - 1]
                };
            }
            let idx = (index_of[genpoly[0] as usize] as usize + root) % 255;
            genpoly[0] = alpha_to[idx];
        }
        let mut code = Self {
            nroots,
            fcr,
            alpha_to,
            index_of,
            genpoly: vec![0u8; nroots + 1],
        };
        for i in 0..=nroots {
            code.genpoly[i] = code.index_of[genpoly[i] as usize];
        }
        code
    }

    fn encode(&self, data: &mut [u8; 255], check: &mut [u8]) {
        let nroots = self.nroots;
        let k_data_rs = 255 - nroots;
        for b in check.iter_mut().take(nroots) {
            *b = 0;
        }
        for i in 0..k_data_rs {
            let feedback = self.index_of[(data[i] ^ check[0]) as usize];
            if feedback != A0 {
                for j in 1..nroots {
                    let g = self.genpoly[nroots - j] as usize;
                    let v = self.alpha_to[(feedback as usize + g) % 255];
                    check[j] ^= v;
                }
            }
            check.copy_within(1..nroots, 0);
            if feedback != A0 {
                let g = self.genpoly[0] as usize;
                check[nroots - 1] = self.alpha_to[(feedback as usize + g) % 255];
            } else {
                check[nroots - 1] = 0;
            }
        }
    }

    fn decode(&self, data: &mut [u8; 255]) -> Option<Vec<usize>> {
        let nroots = self.nroots;
        let nn = 255usize;
        let a0 = A0 as usize;
        let mut s = vec![0u8; nroots];
        for i in 0..nroots {
            s[i] = data[0];
        }
        for j in 1..nn {
            for i in 0..nroots {
                if s[i] == 0 {
                    s[i] = data[j];
                } else {
                    let idx = (self.index_of[s[i] as usize] as usize + self.fcr + i) % 255;
                    s[i] = data[j] ^ self.alpha_to[idx];
                }
            }
        }
        let mut syn_error = 0u8;
        for item in s.iter_mut() {
            syn_error |= *item;
            *item = self.index_of[*item as usize];
        }
        if syn_error == 0 {
            return Some(Vec::new());
        }
        let mut lambda = vec![0u8; nroots + 1];
        let mut b = vec![0u8; nroots + 1];
        let mut t = vec![0u8; nroots + 1];
        lambda[0] = 1;
        for i in 0..=nroots {
            b[i] = self.index_of[lambda[i] as usize];
        }
        let mut r = 0usize;
        let mut el = 0usize;
        while r < nroots {
            r += 1;
            let mut discr_r = 0u8;
            for i in 0..r {
                if lambda[i] != 0 && s[r - i - 1] as usize != a0 {
                    let idx =
                        (self.index_of[lambda[i] as usize] as usize + s[r - i - 1] as usize) % 255;
                    discr_r ^= self.alpha_to[idx];
                }
            }
            discr_r = self.index_of[discr_r as usize];
            if discr_r as usize == a0 {
                b.copy_within(0..nroots, 1);
                b[0] = A0;
            } else {
                t[0] = lambda[0];
                for i in 0..nroots {
                    t[i + 1] = if b[i] as usize != a0 {
                        let idx = (discr_r as usize + b[i] as usize) % 255;
                        lambda[i + 1] ^ self.alpha_to[idx]
                    } else {
                        lambda[i + 1]
                    };
                }
                if 2 * el <= r - 1 {
                    el = r - el;
                    for i in 0..=nroots {
                        b[i] = if lambda[i] == 0 {
                            A0
                        } else {
                            let idx = (self.index_of[lambda[i] as usize] as usize + nn
                                - discr_r as usize)
                                % 255;
                            idx as u8
                        };
                    }
                } else {
                    b.copy_within(0..nroots, 1);
                    b[0] = A0;
                }
                lambda.copy_from_slice(&t);
            }
        }
        let mut deg_lambda = 0usize;
        for i in 0..=nroots {
            lambda[i] = self.index_of[lambda[i] as usize];
            if lambda[i] as usize != a0 {
                deg_lambda = i;
            }
        }
        let mut reg = vec![0u8; nroots + 1];
        reg[1..].copy_from_slice(&lambda[1..]);
        let mut root = Vec::new();
        let mut loc = Vec::new();
        let mut k = 0usize; // IPRIM-1 for prim=1
        for i in 1..=nn {
            let mut q = 1u8;
            for j in (1..=deg_lambda).rev() {
                if reg[j] as usize != a0 {
                    reg[j] = ((reg[j] as usize + j) % 255) as u8;
                    q ^= self.alpha_to[reg[j] as usize];
                }
            }
            if q == 0 {
                root.push(i);
                loc.push(k);
                if root.len() == deg_lambda {
                    break;
                }
            }
            k = (k + 1) % 255;
        }
        if deg_lambda != root.len() {
            return None;
        }
        let mut omega = vec![0u8; nroots + 1];
        let mut deg_omega = 0usize;
        for i in 0..nroots {
            let mut tmp = 0u8;
            let jmax = deg_lambda.min(i);
            for j in (0..=jmax).rev() {
                if s[i - j] as usize != a0 && lambda[j] as usize != a0 {
                    let idx = (s[i - j] as usize + lambda[j] as usize) % 255;
                    tmp ^= self.alpha_to[idx];
                }
            }
            if tmp != 0 {
                deg_omega = i;
            }
            omega[i] = self.index_of[tmp as usize];
        }
        omega[nroots] = A0;
        for j in (0..root.len()).rev() {
            let mut num1 = 0u8;
            for i in (0..=deg_omega).rev() {
                if omega[i] as usize != a0 {
                    let idx = (omega[i] as usize + i * root[j] % 255) % 255;
                    num1 ^= self.alpha_to[idx];
                }
            }
            let x_exp = (254 + 255 - loc[j]) % 255;
            let factor_exp = (x_exp * ((1 + 255 - (self.fcr % 255)) % 255)) % 255;
            let num2 = self.alpha_to[factor_exp];
            let mut den = 0u8;
            let mut i = deg_lambda.min(nroots - 1) & !1usize;
            loop {
                if lambda[i + 1] as usize != a0 {
                    let idx = (lambda[i + 1] as usize + i * root[j] % 255) % 255;
                    den ^= self.alpha_to[idx];
                }
                if i == 0 {
                    break;
                }
                i -= 2;
            }
            if den == 0 {
                return None;
            }
            if num1 != 0 {
                let p = (self.index_of[num1 as usize] as usize
                    + self.index_of[num2 as usize] as usize
                    + nn
                    - self.index_of[den as usize] as usize)
                    % 255;
                data[loc[j]] ^= self.alpha_to[p];
            }
        }
        Some(loc)
    }
}

/// Encode a shortened GF(256) Reed-Solomon block with the codeword
/// right-aligned in a 255-symbol block (leading zero padding), as used by
/// IL2P.  `fcr` selects the first consecutive root (0 for IL2P, 1 for FX.25).
pub(crate) fn rs_encode_short(data: &[u8], parity_len: usize, fcr: usize) -> Option<Vec<u8>> {
    let lead = 255usize.checked_sub(data.len() + parity_len)?;
    if data.is_empty() || parity_len == 0 || parity_len > 64 {
        return None;
    }
    let mut block = [0u8; 255];
    block[lead..lead + data.len()].copy_from_slice(data);
    let code = RsCode::new_with_fcr(parity_len, fcr);
    let mut check = vec![0u8; parity_len];
    code.encode(&mut block, &mut check);
    Some(check)
}

/// Decode a shortened right-aligned Reed-Solomon block, returning the
/// corrected data symbols and the number of corrected symbols.  Corrections
/// in the zero-padding area are rejected as unrecoverable.
pub(crate) fn rs_decode_short(
    rec: &[u8],
    data_len: usize,
    parity_len: usize,
    fcr: usize,
) -> Option<(Vec<u8>, usize)> {
    let n = data_len.checked_add(parity_len)?;
    if data_len == 0 || parity_len == 0 || parity_len > 64 || n > 255 || rec.len() != n {
        return None;
    }
    let lead = 255 - n;
    let mut block = [0u8; 255];
    block[lead..255].copy_from_slice(rec);
    let code = RsCode::new_with_fcr(parity_len, fcr);
    let locs = code.decode(&mut block)?;
    if locs.iter().any(|&loc| loc < lead) {
        return None;
    }
    let corrected = locs.len();
    Some((block[lead..lead + data_len].to_vec(), corrected))
}

fn rs_code(nroots: usize) -> RsCode {
    RsCode::new(nroots)
}

/// 64-bit correlation tags and format parameters.
pub fn tag_value(tag: usize) -> Option<u64> {
    if (1..=FX25_TAG_COUNT).contains(&tag) {
        Some(TAGS[tag].value)
    } else {
        None
    }
}

pub fn tag_for_frame(dlen: usize, check_bytes: Option<usize>) -> Option<usize> {
    let mut best: Option<usize> = None;
    for tag in 1..=FX25_TAG_COUNT {
        let info = TAGS[tag];
        if info.k_data_radio < dlen {
            continue;
        }
        if let Some(want) = check_bytes {
            if info.nroots != want {
                continue;
            }
        }
        best = match best {
            None => Some(tag),
            Some(prev) => {
                let pi = TAGS[prev];
                // Prefer the smallest radio block that fits, then fewer check bytes.
                if info.k_data_radio < pi.k_data_radio
                    || (info.k_data_radio == pi.k_data_radio && info.nroots < pi.nroots)
                {
                    Some(tag)
                } else {
                    Some(prev)
                }
            }
        };
    }
    best
}

fn stuff_it(frame_with_fcs: &[u8]) -> Option<[u8; 239]> {
    let mut out = [0u8; 239];
    let put_bit = |v: bool, out: &mut [u8; 239], olen: &mut usize| -> Option<()> {
        if *olen >= 239 * 8 {
            return None;
        }
        if v {
            out[*olen >> 3] |= 1 << (*olen & 7);
        }
        *olen += 1;
        Some(())
    };
    // Start flag.
    out[0] = 0x7e;
    let mut olen = 8usize;
    let mut ones = 0u8;
    for &byte in frame_with_fcs {
        for bit in 0..8 {
            let v = ((byte >> bit) & 1) != 0;
            put_bit(v, &mut out, &mut olen)?;
            if v {
                ones += 1;
                if ones == 5 {
                    put_bit(false, &mut out, &mut olen)?;
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }
    // Ending flag byte LSB-first.
    for bit in 0..8 {
        put_bit(((0x7eu8 >> bit) & 1) != 0, &mut out, &mut olen)?;
    }
    let mut imask = 1u8;
    while olen < 239 * 8 {
        put_bit((0x7eu8 & imask) != 0, &mut out, &mut olen)?;
        imask = (imask << 1) | (imask >> 7);
    }
    Some(out)
}

/// Encode an AX.25 frame (without FCS) as an FX.25 bit stream (NRZI-decoded
/// bit values, LSB first per byte, starting with the 64-bit correlation tag).
pub fn encode_fx25(
    frame: &[u8],
    check_bytes: Option<usize>,
    tag: Option<usize>,
) -> Option<Vec<bool>> {
    let fcs = crc16_x25(frame);
    let mut body = Vec::with_capacity(frame.len() + 2);
    body.extend_from_slice(frame);
    body.push((fcs & 0xff) as u8);
    body.push((fcs >> 8) as u8);
    let mut data = stuff_it(&body)?;
    // dlen: number of radio bytes actually needed through the terminating flag.
    let mut bit_len = 8usize;
    let mut ones = 0u8;
    let add_bits = |v: bool, bit_len: &mut usize| {
        let _ = v;
        *bit_len += 1;
    };
    for &byte in &body {
        for bit in 0..8 {
            let v = ((byte >> bit) & 1) != 0;
            add_bits(v, &mut bit_len);
            if v {
                ones += 1;
                if ones == 5 {
                    add_bits(false, &mut bit_len);
                    ones = 0;
                }
            } else {
                ones = 0;
            }
        }
    }
    bit_len += 8;
    let dlen = bit_len.div_ceil(8);
    let selected = match tag {
        Some(t) if t >= 1 && t <= FX25_TAG_COUNT && TAGS[t].k_data_radio >= dlen => t,
        _ => tag_for_frame(dlen, check_bytes)?,
    };
    let info = TAGS[selected];
    let nroots = info.nroots;
    let k_data_rs = info.k_data_rs;
    for byte in data.iter_mut().skip(info.k_data_radio) {
        *byte = 0;
    }
    let _ = k_data_rs;
    let mut data255 = [0u8; 255];
    data255[..239].copy_from_slice(&data);
    let mut check = [0u8; 64];
    let code = rs_code(nroots);
    code.encode(&mut data255, &mut check[..nroots]);
    let mut bits = Vec::new();
    let push_byte = |value: u8, bits: &mut Vec<bool>| {
        for bit in 0..8 {
            bits.push(((value >> bit) & 1) != 0);
        }
    };
    for k in 0..8 {
        push_byte(((info.value >> (k * 8)) & 0xff) as u8, &mut bits);
    }
    for &v in &data255[..info.k_data_radio] {
        push_byte(v, &mut bits);
    }
    for &v in &check[..nroots] {
        push_byte(v, &mut bits);
    }
    Some(bits)
}

#[derive(Clone, Debug)]
pub struct Fx25Decoded {
    /// Frame bytes including the two FCS bytes.
    pub bytes: Vec<u8>,
    pub corrected_bytes: usize,
    pub tag: u8,
    pub start_sample: u64,
    pub end_sample: u64,
}

#[derive(Clone, Debug)]
pub struct Fx25Deframer {
    state: u8,
    accum: u64,
    tag: usize,
    block: [u8; 255],
    imask: u8,
    dlen: usize,
    clen: usize,
    bit_start: u64,
    bit_count: u64,
}

impl Default for Fx25Deframer {
    fn default() -> Self {
        Self::new()
    }
}

impl Fx25Deframer {
    pub fn new() -> Self {
        Self {
            state: 0,
            accum: 0,
            tag: 0,
            block: [0u8; 255],
            imask: 1,
            dlen: 0,
            clen: 0,
            bit_start: 0,
            bit_count: 0,
        }
    }

    pub fn busy(&self) -> bool {
        self.state != 0
    }

    fn tag_match(&self, accum: u64) -> Option<usize> {
        for tag in 1..=FX25_TAG_COUNT {
            if (accum ^ TAGS[tag].value).count_ones() <= 8 {
                return Some(tag);
            }
        }
        None
    }

    pub fn push_bit(&mut self, dbit: bool, sample_index: u64) -> Option<Fx25Decoded> {
        self.bit_count += 1;
        match self.state {
            0 => {
                self.accum >>= 1;
                if dbit {
                    self.accum |= 1u64 << 63;
                }
                if let Some(tag) = self.tag_match(self.accum) {
                    self.tag = tag;
                    self.state = 1;
                    self.imask = 1;
                    self.dlen = 0;
                    self.clen = 0;
                    self.block = [0u8; 255];
                    self.bit_start = sample_index.saturating_sub(63);
                }
                None
            }
            1 => {
                if dbit {
                    self.block[self.dlen] |= self.imask;
                }
                self.imask <<= 1;
                if self.imask == 0 {
                    self.imask = 1;
                    self.dlen += 1;
                    if self.dlen >= TAGS[self.tag].k_data_radio {
                        self.state = 2;
                    }
                }
                None
            }
            _ => {
                let info = TAGS[self.tag];
                let coffs = info.k_data_rs;
                if dbit {
                    self.block[coffs + self.clen] |= self.imask;
                }
                self.imask <<= 1;
                if self.imask == 0 {
                    self.imask = 1;
                    self.clen += 1;
                    if self.clen >= info.nroots {
                        let tag = self.tag as u8;
                        let dlen = info.k_data_radio;
                        let nroots = info.nroots;
                        let result = self.process_block(dlen, nroots, tag);
                        let start = self.bit_start;
                        self.state = 0;
                        self.accum = 0;
                        return result.map(|mut f| {
                            f.start_sample = start;
                            f.end_sample = sample_index;
                            f
                        });
                    }
                }
                None
            }
        }
    }

    fn process_block(&mut self, dlen: usize, nroots: usize, tag: u8) -> Option<Fx25Decoded> {
        let mut block = self.block;
        let code = rs_code(nroots);
        let locs = code.decode(&mut block)?;
        let frame = unstuff(&block[..dlen])?;
        if frame.len() < 2 {
            return None;
        }
        let fcs = u16::from_le_bytes([frame[frame.len() - 2], frame[frame.len() - 1]]);
        if crc16_x25(&frame[..frame.len() - 2]) != fcs {
            return None;
        }
        Some(Fx25Decoded {
            bytes: frame,
            corrected_bytes: locs.len(),
            tag,
            start_sample: 0,
            end_sample: 0,
        })
    }
}

fn unstuff(pin: &[u8]) -> Option<Vec<u8>> {
    if pin.is_empty() || pin[0] != 0x7e {
        return None;
    }
    let mut idx = 0usize;
    while idx < pin.len() && pin[idx] == 0x7e {
        idx += 1;
    }
    let mut pat_det = 0u8;
    let mut oacc = 0u8;
    let mut olen = 0usize;
    let mut frame = Vec::new();
    for &byte in &pin[idx..] {
        for bit in 0..8 {
            let dbit = ((byte >> bit) & 1) != 0;
            pat_det >>= 1;
            if dbit {
                pat_det |= 0x80;
            }
            if pat_det == 0xfe {
                return None;
            }
            if dbit {
                oacc >>= 1;
                oacc |= 0x80;
            } else {
                if pat_det == 0x7e {
                    return if olen == 7 { Some(frame) } else { None };
                } else if (pat_det >> 2) == 0x1f {
                    continue;
                }
                oacc >>= 1;
            }
            olen += 1;
            if olen == 8 {
                olen = 0;
                frame.push(oacc);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ax25_body() -> Vec<u8> {
        // Minimal plausible AX.25 UI frame payload (without FCS).
        let mut body = vec![
            0x82, 0xa0, 0xa4, 0xa6, 0x40, 0x40, 0xe0, // dest
            0x9c, 0x6e, 0x98, 0x8a, 0x9a, 0x40, 0x61, // src
            0x03, 0xf0, b'>', b'f', b'x', b'2', b'5', b' ', b't', b'e', b's', b't',
        ];
        body.push(b' ');
        body
    }

    #[test]
    fn tag_table_matches_reference_radio_capacities() {
        let expected = [
            (239usize, 16usize, 239usize),
            (128, 16, 239),
            (64, 16, 239),
            (32, 16, 239),
            (223, 32, 223),
            (128, 32, 223),
            (64, 32, 223),
            (32, 32, 223),
            (191, 64, 191),
            (128, 64, 191),
            (64, 64, 191),
        ];
        for (i, &(data, roots, rs)) in expected.iter().enumerate() {
            let t = TAGS[i + 1];
            assert_eq!(
                (t.k_data_radio, t.nroots, t.k_data_rs),
                (data, roots, rs),
                "tag {}",
                i + 1
            );
        }
    }

    #[test]
    fn wire_length_matches_radio_tag_capacity() {
        // Reference FX.25 tag table: radio bytes are k_data_radio (stuffed
        // frame data) plus nroots check bytes; e.g. tag2 sends 128 + 16 =
        // 144 bytes, not 144 + 16.
        let body = ax25_body();
        let bits = encode_fx25(&body, Some(16), None).expect("encode");
        let dlen = {
            // Find selected tag by matching the produced total length.
            let total = bits.len() / 8;
            (1..=FX25_TAG_COUNT)
                .find(|&t| 8 + TAGS[t].k_data_radio + TAGS[t].nroots == total)
                .expect("tag matching wire length")
        };
        assert_eq!(TAGS[dlen].nroots, 16);
        assert_eq!(
            bits.len(),
            (8 + TAGS[dlen].k_data_radio + TAGS[dlen].nroots) * 8
        );
        assert!(TAGS[dlen].k_data_radio >= 32 && TAGS[dlen].k_data_radio <= 128);
    }

    #[test]
    fn fx25_roundtrip_and_correction() {
        let body = ax25_body();
        let bits = encode_fx25(&body, Some(16), None).expect("encode");
        let mut def = Fx25Deframer::new();
        let mut frame = None;
        for (i, &b) in bits.iter().enumerate() {
            if let Some(f) = def.push_bit(b, i as u64 * 100) {
                frame = Some(f);
            }
        }
        let frame = frame.expect("decode");
        assert_eq!(frame.corrected_bytes, 0);
        assert_eq!(&frame.bytes[..body.len()], &body[..]);
        // Flip five data bytes (well within 8-byte correction capacity).
        let data_start = (8 + 3) * 8;
        let mut bad = bits.clone();
        for byte in 1..=5 {
            let b = data_start + byte * 8;
            for k in 0..5 {
                bad[b + k] ^= true;
            }
        }
        let mut def = Fx25Deframer::new();
        let mut frame = None;
        for (i, &b) in bad.iter().enumerate() {
            if let Some(f) = def.push_bit(b, i as u64 * 100) {
                frame = Some(f);
            }
        }
        let frame = frame.expect("decode corrected");
        assert_eq!(
            frame.corrected_bytes, 5,
            "corrected {}",
            frame.corrected_bytes
        );
        assert_eq!(&frame.bytes[..body.len()], &body[..]);
    }

    #[test]
    fn hdlc_deframer_decodes_fx25_bits() {
        let body = ax25_body();
        let bits = encode_fx25(&body, Some(16), None).expect("encode");
        let mut def = crate::hdlc::HdlcDeframer::new(crate::hdlc::HdlcConfig::default());
        let mut found = None;
        for (i, &b) in bits.iter().enumerate() {
            if let Some(f) = def.push(crate::hdlc::SoftBit {
                value: b,
                confidence: 1.0,
                sample_index: i as u64 * 10,
            }) {
                found = Some(f);
            }
        }
        let frame = found.expect("FX.25 frame from HdlcDeframer");
        assert!(frame.crc_ok);
        assert_eq!(frame.data, body);
    }
}
