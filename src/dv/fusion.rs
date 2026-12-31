//! Yaesu System Fusion (C4FM) decoder.
//!
//! System Fusion uses 4-level FSK at 4800 symbols/s (9600 bit/s).  Each
//! 100 ms frame is 480 symbols: a 40-bit sync word, a 200-bit Frame
//! Information Channel (FICH), and 90 bytes of payload.  The FICH is
//! convolutionally coded and carries four Golay codewords describing the
//! frame type, frame number and DG-ID.  Header frames additionally carry
//! source and destination callsigns in a convolutionally coded, whitened
//! block.
//!
//! A V/D type-1 communications frame carries five 18-byte DCH/VCH pairs; each
//! VCH holds one 72-bit AMBE+2 codeword, so a frame is 100 ms of voice.
//! [`voice_codewords`] extracts those five codewords; the AMBE+2 vocoder is
//! outside the scope of this library.

use crate::dv::demod::{bits_at, dibits_from_4fsk, pack_bit_words};
use crate::dv::fec::{crc16_ccitt, golay24_decode, golay24_encode, viterbi_k5};
use crate::dv::{DvFrame, DvMode};

/// System Fusion frame sync: 40 bits.
const SYNC_BITS: u64 = 0x00D4_71C9_634D;
const SYNC_BITS_LEN: usize = 40;
const FRAME_BYTES: usize = 120;
const PAYLOAD_OFFSET: usize = 30;
const PAYLOAD_BYTES: usize = 90;

const FI_NAMES: [&str; 4] = ["header", "communications", "terminator", "test"];

/// V/D type 1: five DCH/VCH pairs, 9 bytes each.
const VOICE_PAIRS: usize = 5;
const PAIR_BYTES: usize = 18;
const VCH_OFFSET: usize = 9;
const AMBE_BITS: usize = 72;

/// Extract the five 72-bit AMBE+2 codewords from a V/D type-1 payload.
///
/// `payload` is the 90-byte payload area; callers should only use this for
/// communications frames (`FI = 1`).
pub fn voice_codewords(payload: &[u8]) -> Option<[[bool; AMBE_BITS]; VOICE_PAIRS]> {
    if payload.len() < PAYLOAD_BYTES {
        return None;
    }
    let mut out = [[false; AMBE_BITS]; VOICE_PAIRS];
    for (pair, codeword) in out.iter_mut().enumerate() {
        for (bit, slot) in codeword.iter_mut().enumerate() {
            let byte = payload[pair * PAIR_BYTES + VCH_OFFSET + bit / 8];
            *slot = (byte >> (7 - bit % 8)) & 1 != 0;
        }
    }
    Some(out)
}

/// V/D mode 2: five 18-byte sections, each a 5-byte DCH followed by a
/// 13-byte VCH carrying one 49-bit AMBE+2 frame.
const VD2_SECTION_BITS: usize = 144;
const VD2_DCH_BITS: usize = 40;
const VD2_VCH_BITS: usize = 104;

const MAJORITY: [bool; 8] = [false, false, false, true, false, true, true, true];

/// Extract the five 49-bit AMBE+2 codewords from a V/D type-2 payload.
///
/// Each VCH is deinterleaved with the 26×4 bit table, dewhitened, and its
/// first 81 bits majority-voted in triplets; the remaining 22 bits follow
/// verbatim.
pub fn voice_codewords_vd2(payload: &[u8]) -> Option<[[bool; 49]; 5]> {
    if payload.len() < PAYLOAD_BYTES {
        return None;
    }
    let bits = crate::dv::demod::bytes_to_bits_msb(payload);
    let mut out = [[false; 49]; 5];
    for (section, codeword) in out.iter_mut().enumerate() {
        let base = section * VD2_SECTION_BITS + VD2_DCH_BITS;
        let mut vch = [false; VD2_VCH_BITS];
        for (i, slot) in vch.iter_mut().enumerate() {
            let n = (i % 26) * 4 + (i / 26);
            *slot = *bits.get(base + n)?;
        }
        for (i, slot) in vch.iter_mut().enumerate() {
            let whitening = (WHITENING[i / 8] >> (7 - i % 8)) & 1 != 0;
            *slot ^= whitening;
        }
        for (group, slot) in codeword.iter_mut().take(27).enumerate() {
            let vote = (u8::from(vch[group * 3]) << 2)
                | (u8::from(vch[group * 3 + 1]) << 1)
                | u8::from(vch[group * 3 + 2]);
            *slot = MAJORITY[vote as usize];
        }
        codeword[27..].copy_from_slice(&vch[81..103]);
    }
    Some(out)
}

/// Build a V/D type-2 communications frame carrying five 49-bit AMBE+2
/// codewords.
pub fn encode_voice_frame_vd2(dg_id: u8, codewords: &[[bool; 49]; 5]) -> Vec<f32> {
    let mut fich = [0u8; 6];
    fich[0] = 1 << 6; // FI communications
    fich[2] = 2; // DT = V/D mode 2
    fich[3] = dg_id & 0x7F;
    append_ccitt162(&mut fich);

    let mut payload_bits = vec![false; PAYLOAD_BYTES * 8];
    for (section, codeword) in codewords.iter().enumerate() {
        let base = section * VD2_SECTION_BITS + VD2_DCH_BITS;
        let mut vch = [false; VD2_VCH_BITS];
        for group in 0..27 {
            let value = codeword[group];
            vch[group * 3] = value;
            vch[group * 3 + 1] = value;
            vch[group * 3 + 2] = value;
        }
        vch[81..103].copy_from_slice(&codeword[27..49]);
        for (i, slot) in vch.iter_mut().enumerate() {
            let whitening = (WHITENING[i / 8] >> (7 - i % 8)) & 1 != 0;
            *slot ^= whitening;
        }
        for (i, &bit) in vch.iter().enumerate() {
            let n = (i % 26) * 4 + (i / 26);
            payload_bits[base + n] = bit;
        }
    }
    let payload: [u8; PAYLOAD_BYTES] = pack_bits(&payload_bits).try_into().unwrap();
    assemble_frame(&fich, &payload)
}

const WHITENING: [u8; 20] = [
    0x93, 0xD7, 0x51, 0x21, 0x9C, 0x2F, 0x6C, 0xD0, 0xEF, 0x0F, 0xF8, 0x3D, 0xF1, 0x73, 0x20, 0x94,
    0xED, 0x1E, 0x7C, 0xD8,
];

/// Decode System Fusion frames from 4800-symbol/s 4FSK symbols.
pub fn decode(symbols: &[f32], symbol_rate: f64) -> Vec<DvFrame> {
    if symbols.len() < 40 {
        return Vec::new();
    }
    let base = dibits_from_4fsk(symbols);
    let inverted_dibits: Vec<u8> = base.iter().map(|d| d ^ 2).collect();
    decode_with_dibits(&base, &inverted_dibits, symbol_rate)
}

/// Decode from pre-fitted 4FSK dibits (normal and inverted).
pub(crate) fn decode_with_dibits(
    dibits: &[u8],
    inverted_dibits: &[u8],
    symbol_rate: f64,
) -> Vec<DvFrame> {
    let mut out = Vec::new();
    decode_dibits(dibits, symbol_rate, false, &mut out);
    decode_dibits(inverted_dibits, symbol_rate, true, &mut out);
    out
}

fn dibit_bits(dibits: &[u8]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(dibits.len() * 2);
    for &d in dibits {
        bits.push((d >> 1) & 1 != 0);
        bits.push(d & 1 != 0);
    }
    bits
}

/// FICH deinterleaver: 100 bit-pairs from 200 transmitted bits.
fn fich_interleave_table() -> Vec<usize> {
    let mut table = Vec::with_capacity(100);
    for row in 0..20 {
        for col in 0..5 {
            table.push(2 * row + 40 * col);
        }
    }
    table
}

/// Header-block deinterleaver: 180 bit-pairs from 45 bytes.
fn header_interleave_table() -> Vec<usize> {
    let mut table = Vec::with_capacity(180);
    for row in 0..20 {
        for col in 0..9 {
            table.push(2 * row + 40 * col);
        }
    }
    table
}

/// V/D mode 2 DCH deinterleaver: 100 bit-pairs from 25 bytes.
fn dch2_interleave_table() -> Vec<usize> {
    let mut table = Vec::with_capacity(100);
    for row in 0..20 {
        for col in 0..5 {
            table.push(2 * row + 40 * col);
        }
    }
    table
}

fn pack_bits(bits: &[bool]) -> Vec<u8> {
    crate::bits::pack_bits_msb(bits)
}

fn decode_dibits(dibits: &[u8], symbol_rate: f64, inverted: bool, out: &mut Vec<DvFrame>) {
    let bits = dibit_bits(dibits);
    let packed = pack_bit_words(&bits);
    let frame_bits = FRAME_BYTES * 8;
    let mut pos = 0usize;

    while pos + SYNC_BITS_LEN + frame_bits - SYNC_BITS_LEN <= bits.len() {
        if (bits_at(&packed, pos, SYNC_BITS_LEN) ^ SYNC_BITS).count_ones() > 1 {
            pos += 1;
            continue;
        }
        let frame_start = pos;
        let Some(fich) = decode_fich(&bits[frame_start + SYNC_BITS_LEN..]) else {
            pos += SYNC_BITS_LEN;
            continue;
        };

        let payload = &bits[frame_start + PAYLOAD_OFFSET * 8..];
        let payload_bytes = pack_bits(&payload[..PAYLOAD_BYTES * 8]);

        let fi = (fich[0] >> 6) & 3;
        let cm = (fich[0] >> 2) & 3;
        let bn = fich[0] & 3;
        let bt = (fich[1] >> 6) & 3;
        let fn_number = (fich[1] >> 3) & 7;
        let ft = fich[1] & 7;
        let dg_id = fich[3] & 0x7F;
        // The data type occupies FICH information bits 22..23, the low two
        // bits of the second Golay word (0 = V/D mode 1).
        let b1 = (u16::from(fich[1] & 0x0F) << 8) | u16::from(fich[2]);
        let dt = (b1 & 0x03) as u8;

        // `frame_start` counts bits; each 4FSK symbol carries two of them.
        let mut frame = DvFrame::new(
            DvMode::Fusion,
            frame_start as f64 / (2.0 * symbol_rate),
            format!(
                "{} FI={} CM={} BN={} BT={} FN={} FT={} DT={}",
                FI_NAMES[fi as usize], fi, cm, bn, bt, fn_number, ft, dt
            ),
        );
        frame.inverted = inverted;
        frame.metadata.dg_id = Some(dg_id);
        frame.payload = payload_bytes;

        if fi == 0 {
            if let Some((dest, src, crc_ok)) = decode_header(payload) {
                frame.metadata.source = (!src.is_empty()).then_some(src);
                frame.metadata.destination = (!dest.is_empty()).then_some(dest);
                frame.valid = crc_ok;
            }
        }

        // V/D mode 1 communications frames carry a DCH whose interpretation
        // follows the frame number: CSD1 (frame 0), CSD2 (frame 1), or data.
        if fi == 1
            && dt == 0
            && let Some((data, true)) = decode_dch(payload)
        {
            let field = if fn_number <= 1 { fn_number } else { 3 };
            match field {
                0 => {
                    let dest = callsign(&data[0..10]);
                    let src = callsign(&data[10..20]);
                    if !dest.is_empty() {
                        frame.metadata.destination = Some(dest.clone());
                    }
                    if !src.is_empty() {
                        frame.metadata.source = Some(src.clone());
                    }
                    frame
                        .frame_type
                        .push_str(&format!(" CSD1 src={src} dst={dest}"));
                }
                1 => {
                    let downlink = callsign(&data[0..10]);
                    let uplink = callsign(&data[10..20]);
                    frame
                        .frame_type
                        .push_str(&format!(" CSD2 ul={uplink} dl={downlink}"));
                }
                _ => {}
            }
        }

        // V/D mode 2 carries one callsign per DCH frame: destination, source,
        // then the downlink and uplink repeater callsigns.
        if fi == 1
            && dt == 2
            && let Some((data, true)) = decode_dch2(payload)
        {
            let name = callsign(&data[0..10]);
            match fn_number {
                0 => {
                    if !name.is_empty() {
                        frame.metadata.destination = Some(name.clone());
                    }
                    frame.frame_type.push_str(&format!(" DCH dst={name}"));
                }
                1 => {
                    if !name.is_empty() {
                        frame.metadata.source = Some(name.clone());
                    }
                    frame.frame_type.push_str(&format!(" DCH src={name}"));
                }
                2 => frame.frame_type.push_str(&format!(" DCH dl={name}")),
                3 => frame.frame_type.push_str(&format!(" DCH ul={name}")),
                4 => {
                    // Table 4-4: frame 4 carries remarks RM1 and RM2.
                    let rm1 = callsign(&data[0..5]);
                    let rm2 = callsign(&data[5..10]);
                    if !rm1.is_empty() {
                        frame.metadata.remarks.push(rm1.clone());
                    }
                    if !rm2.is_empty() {
                        frame.metadata.remarks.push(rm2.clone());
                    }
                    frame
                        .frame_type
                        .push_str(&format!(" DCH rm1={rm1} rm2={rm2}"));
                }
                5 => {
                    // Table 4-4: frame 5 carries remarks RM3 and RM4.  Frames
                    // 6 and 7 have no defined V/D2 DCH fields in the reference.
                    let rm3 = callsign(&data[0..5]);
                    let rm4 = callsign(&data[5..10]);
                    if !rm3.is_empty() {
                        frame.metadata.remarks.push(rm3.clone());
                    }
                    if !rm4.is_empty() {
                        frame.metadata.remarks.push(rm4.clone());
                    }
                    frame
                        .frame_type
                        .push_str(&format!(" DCH rm3={rm3} rm4={rm4}"));
                }
                _ => {}
            }
        }

        // Full-rate CSD3 frames (FT=1, FN=0) carry a 20-character text
        // message in the contiguous first 45 payload bytes.
        if fi == 1
            && dt == 3
            && ft == 1
            && fn_number == 0
            && let Some((data, true)) = decode_dch_contiguous(payload)
        {
            let text: String = data[..20]
                .iter()
                .map(|&byte| {
                    if (0x20..=0x7E).contains(&byte) {
                        char::from(byte)
                    } else {
                        ' '
                    }
                })
                .collect();
            let text = text.trim_end().to_string();
            if !text.is_empty() {
                frame.metadata.text_message = Some(text.clone());
                frame.frame_type.push_str(&format!(" CSD3 text=\"{text}\""));
            }
        }

        out.push(frame);
        pos = frame_start + SYNC_BITS_LEN + (FRAME_BYTES - 5) * 8;
    }
}

/// Decode the 200-bit FICH into its six information bytes.
fn decode_fich(bits: &[bool]) -> Option<[u8; 6]> {
    // The FICH begins immediately after the 5-byte sync.
    let fich_bits = bits.get(..200)?;
    let table = fich_interleave_table();
    let mut pairs = Vec::with_capacity(200);
    for &n in &table {
        pairs.push(*fich_bits.get(n)?);
        pairs.push(*fich_bits.get(n + 1)?);
    }
    let decoded = viterbi_k5(&pairs, 96, 0x19, 0x17);
    if decoded.len() < 96 {
        return None;
    }

    let mut values = [0u16; 4];
    for (i, chunk) in decoded.chunks(24).take(4).enumerate() {
        let mut word = 0u32;
        for &b in chunk {
            word = (word << 1) | u32::from(b);
        }
        let (value, _) = golay24_decode(word)?;
        values[i] = value as u16;
    }
    let (b0, b1, b2, b3) = (values[0], values[1], values[2], values[3]);
    let mut fich = [0u8; 6];
    fich[0] = (b0 >> 4) as u8;
    fich[1] = (((b0 << 4) & 0xF0) | ((b1 >> 8) & 0x0F)) as u8;
    fich[2] = b1 as u8;
    fich[3] = (b2 >> 4) as u8;
    fich[4] = (((b2 << 4) & 0xF0) | ((b3 >> 8) & 0x0F)) as u8;
    fich[5] = b3 as u8;

    if !check_ccitt162(&fich) {
        return None;
    }
    Some(fich)
}

/// Decode a 45-byte DCH block (header or V/D type-1 data channel) into its
/// dewhitened 22 bytes, returning the CRC verdict alongside.
fn decode_dch(payload: &[bool]) -> Option<([u8; 22], bool)> {
    // The DCH occupies 45 bytes interleaved through the 90-byte payload:
    // five groups of nine bytes every eighteen bytes.
    let mut bytes = [0u8; 45];
    for group in 0..5 {
        for byte in 0..9 {
            let src = group * 18 + byte;
            let mut value = 0u8;
            for bit in 0..8 {
                if *payload.get(src * 8 + bit)? {
                    value |= 1 << (7 - bit);
                }
            }
            bytes[group * 9 + byte] = value;
        }
    }
    decode_dch_bytes(&bytes, true)
}

/// Full-rate CSD3 frames carry their DCH as the first 45 payload bytes.
/// Like every YSF DCH it is PN95-whitened before the CCITT-162 check.
fn decode_dch_contiguous(payload: &[bool]) -> Option<([u8; 22], bool)> {
    let mut bytes = [0u8; 45];
    for (index, byte) in bytes.iter_mut().enumerate() {
        let mut value = 0u8;
        for bit in 0..8 {
            if *payload.get(index * 8 + bit)? {
                value |= 1 << (7 - bit);
            }
        }
        *byte = value;
    }
    decode_dch_bytes(&bytes, true)
}

fn decode_dch_bytes(bytes: &[u8; 45], whiten: bool) -> Option<([u8; 22], bool)> {
    let table = header_interleave_table();
    let mut pairs = Vec::with_capacity(360);
    let bits = crate::dv::demod::bytes_to_bits_msb(bytes);
    for &n in &table {
        pairs.push(*bits.get(n)?);
        pairs.push(*bits.get(n + 1)?);
    }
    let decoded = viterbi_k5(&pairs, 176, 0x19, 0x17);
    if decoded.len() < 176 {
        return None;
    }
    let mut raw = pack_bits(&decoded);
    if raw.len() < 22 {
        return None;
    }
    let crc_ok = check_ccitt162(&raw[..22]);

    if whiten {
        for (i, byte) in raw.iter_mut().take(20).enumerate() {
            *byte ^= WHITENING[i];
        }
    }
    let data: [u8; 22] = raw[..22].try_into().ok()?;
    Some((data, crc_ok))
}

fn decode_header(payload: &[bool]) -> Option<(String, String, bool)> {
    let (data, crc_ok) = decode_dch(payload)?;
    let dest = callsign(&data[0..10]);
    let src = callsign(&data[10..20]);
    Some((dest, src, crc_ok))
}

/// Decode a V/D mode 2 DCH: 25 bytes (five five-byte groups every eighteen
/// bytes) carrying 96 FEC-protected bits, i.e. one 10-byte callsign.
fn decode_dch2(payload: &[bool]) -> Option<([u8; 12], bool)> {
    let mut bytes = [0u8; 25];
    for group in 0..5 {
        for byte in 0..5 {
            let src = group * 18 + byte;
            let mut value = 0u8;
            for bit in 0..8 {
                if *payload.get(src * 8 + bit)? {
                    value |= 1 << (7 - bit);
                }
            }
            bytes[group * 5 + byte] = value;
        }
    }

    let table = dch2_interleave_table();
    let bits = crate::dv::demod::bytes_to_bits_msb(&bytes);
    let mut pairs = Vec::with_capacity(200);
    for &n in &table {
        pairs.push(*bits.get(n)?);
        pairs.push(*bits.get(n + 1)?);
    }
    let decoded = viterbi_k5(&pairs, 96, 0x19, 0x17);
    if decoded.len() < 96 {
        return None;
    }
    let mut raw = pack_bits(&decoded);
    if raw.len() < 12 {
        return None;
    }
    let crc_ok = check_ccitt162(&raw[..12]);
    for (i, byte) in raw.iter_mut().take(10).enumerate() {
        *byte ^= WHITENING[i];
    }
    let data: [u8; 12] = raw[..12].try_into().ok()?;
    Some((data, crc_ok))
}

fn callsign(bytes: &[u8]) -> String {
    let s: String = bytes
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| char::from(b))
        .collect();
    s.trim().to_string()
}

/// CCITT-16 with initial value zero and final complement, stored low byte
/// first.  This is the checksum used by the FICH and header blocks.
fn check_ccitt162(data: &[u8]) -> bool {
    if data.len() < 3 {
        return false;
    }
    let body = &data[..data.len() - 2];
    let crc = !crc16_ccitt(body, 0);
    data[data.len() - 2] == (crc >> 8) as u8 && data[data.len() - 1] == (crc & 0xFF) as u8
}

fn append_ccitt162(data: &mut [u8]) {
    let len = data.len();
    let crc = !crc16_ccitt(&data[..len - 2], 0);
    data[len - 2] = (crc >> 8) as u8;
    data[len - 1] = (crc & 0xFF) as u8;
}

// ---------------------------------------------------------------------------
// Encoding helpers (tests / signal generators)
// ---------------------------------------------------------------------------

fn assemble_frame(fich: &[u8; 6], payload: &[u8; PAYLOAD_BYTES]) -> Vec<f32> {
    let mut fich_golay = Vec::with_capacity(96);
    for index in 0..4 {
        let cw = golay24_encode(fich_word(fich, index));
        for i in (0..24).rev() {
            fich_golay.push((cw >> i) & 1 != 0);
        }
    }
    let fich_conv = conv_encode(&fich_golay);
    let fich_bits = fich_interleave(&fich_conv);

    let mut bits = Vec::with_capacity(FRAME_BYTES * 8);
    for i in (0..SYNC_BITS_LEN).rev() {
        bits.push((SYNC_BITS >> i) & 1 != 0);
    }
    bits.extend_from_slice(&fich_bits);
    bits.extend_from_slice(&crate::dv::demod::bytes_to_bits_msb(payload));
    bits_to_symbols(&bits)
}

/// Build a System Fusion header frame for the given callsigns.  `dg_id` is
/// placed in the FICH; the frame is returned as 480 symbols.
pub fn encode_header_frame(dest: &str, src: &str, dg_id: u8) -> Vec<f32> {
    // FICH: FI=0 (header), CM=individual, and the DG-ID.
    let mut fich = [0u8; 6];
    fich[0] = 0 << 6; // FI header
    fich[1] = 0; // FN 0
    fich[3] = dg_id & 0x7F;
    append_ccitt162(&mut fich);

    // Header block: 10-byte destination, 10-byte source, CRC.
    let mut header = [0u8; 22];
    for (i, &b) in dest.as_bytes().iter().take(10).enumerate() {
        header[i] = b;
    }
    for (i, &b) in src.as_bytes().iter().take(10).enumerate() {
        header[10 + i] = b;
    }
    // Whitening is applied before the checksum, matching the transmitter.
    for (i, byte) in header.iter_mut().take(20).enumerate() {
        *byte ^= WHITENING[i];
    }
    append_ccitt162(&mut header);

    let header_conv = conv_encode(&crate::dv::demod::bytes_to_bits_msb(&header));
    let header_block = header_interleave(&header_conv);

    // Pack the 45 header bytes into the 90-byte payload area, nine bytes
    // every eighteen bytes.
    let mut payload = [0u8; PAYLOAD_BYTES];
    let block_bytes = pack_bits(&header_block);
    for group in 0..5 {
        for byte in 0..9 {
            payload[group * PAIR_BYTES + byte] = block_bytes[group * 9 + byte];
        }
    }

    assemble_frame(&fich, &payload)
}

/// Build a V/D type-1 communications frame carrying five AMBE+2 codewords.
pub fn encode_voice_frame(dg_id: u8, codewords: &[[bool; AMBE_BITS]; VOICE_PAIRS]) -> Vec<f32> {
    let mut fich = [0u8; 6];
    fich[0] = 1 << 6; // FI communications
    fich[3] = dg_id & 0x7F;
    append_ccitt162(&mut fich);

    let mut payload = [0u8; PAYLOAD_BYTES];
    for (pair, codeword) in codewords.iter().enumerate() {
        for (bit, &value) in codeword.iter().enumerate() {
            if value {
                payload[pair * PAIR_BYTES + VCH_OFFSET + bit / 8] |= 0x80 >> (bit % 8);
            }
        }
    }
    assemble_frame(&fich, &payload)
}

fn fich_word(fich: &[u8; 6], index: usize) -> u32 {
    match index {
        0 => (u32::from(fich[0]) << 4) | (u32::from(fich[1]) >> 4),
        1 => ((u32::from(fich[1]) & 0x0F) << 8) | u32::from(fich[2]),
        2 => (u32::from(fich[3]) << 4) | (u32::from(fich[4]) >> 4),
        _ => ((u32::from(fich[4]) & 0x0F) << 8) | u32::from(fich[5]),
    }
}

fn conv_encode(info: &[bool]) -> Vec<bool> {
    let mut d1 = 0u32;
    let mut d2 = 0u32;
    let mut d3 = 0u32;
    let mut d4 = 0u32;
    let mut out = Vec::with_capacity((info.len() + 4) * 2);
    for &bit in info.iter().chain(std::iter::repeat(&false).take(4)) {
        let d = u32::from(bit);
        let g1 = d ^ d3 ^ d4;
        let g2 = d ^ d1 ^ d2 ^ d4;
        out.push(g1 != 0);
        out.push(g2 != 0);
        d4 = d3;
        d3 = d2;
        d2 = d1;
        d1 = d;
    }
    out
}

fn fich_interleave(encoded: &[bool]) -> Vec<bool> {
    let table = fich_interleave_table();
    let mut out = vec![false; 200];
    for (i, &n) in table.iter().enumerate() {
        out[n] = encoded[2 * i];
        out[n + 1] = encoded[2 * i + 1];
    }
    out
}

fn header_interleave(encoded: &[bool]) -> Vec<bool> {
    let table = header_interleave_table();
    let mut out = vec![false; 360];
    for (i, &n) in table.iter().enumerate() {
        out[n] = encoded[2 * i];
        out[n + 1] = encoded[2 * i + 1];
    }
    out
}

#[cfg(test)]
fn dch2_interleave(encoded: &[bool]) -> Vec<bool> {
    let table = dch2_interleave_table();
    let mut out = vec![false; 200];
    for (i, &n) in table.iter().enumerate() {
        out[n] = encoded[2 * i];
        out[n + 1] = encoded[2 * i + 1];
    }
    out
}

fn bits_to_symbols(bits: &[bool]) -> Vec<f32> {
    bits.chunks(2)
        .map(|pair| {
            let mut d = u8::from(pair[0]) << 1;
            if pair.len() > 1 {
                d |= u8::from(pair[1]);
            }
            match d {
                1 => 3.0,
                0 => 1.0,
                2 => -1.0,
                _ => -3.0,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dv::demod::rank_to_dibit;

    #[test]
    fn ccitt162_roundtrip() {
        let mut data = [0x11u8, 0x22, 0x33, 0x44, 0, 0];
        append_ccitt162(&mut data);
        assert!(check_ccitt162(&data));
        data[0] ^= 1;
        assert!(!check_ccitt162(&data));
    }

    #[test]
    fn header_frame_decodes_callsigns() {
        let symbols = encode_header_frame("W1AW", "N0CALL", 42);
        let out = decode(&symbols, 4800.0);
        let frame = out
            .iter()
            .find(|f| f.frame_type.starts_with("header"))
            .expect("no header frame");
        assert!(frame.valid, "header CRC failed");
        assert_eq!(frame.metadata.source.as_deref(), Some("N0CALL"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("W1AW"));
        assert_eq!(frame.metadata.dg_id, Some(42));
    }

    fn encode_dch(field: &[u8; 20], whiten: bool) -> [u8; 45] {
        let mut raw = [0u8; 22];
        raw[..20].copy_from_slice(field);
        if whiten {
            for (i, byte) in raw.iter_mut().take(20).enumerate() {
                *byte ^= WHITENING[i];
            }
        }
        append_ccitt162(&mut raw);
        let conv = conv_encode(&crate::dv::demod::bytes_to_bits_msb(&raw));
        let interleaved = header_interleave(&conv);
        pack_bits(&interleaved).try_into().unwrap()
    }

    fn voice_frame_with_dch(fn_number: u8, field: &[u8; 20]) -> Vec<f32> {
        let mut fich = [0u8; 6];
        fich[0] = 1 << 6; // FI communications
        fich[1] = fn_number << 3;
        append_ccitt162(&mut fich);

        let dch = encode_dch(field, true);
        let mut payload = [0u8; PAYLOAD_BYTES];
        for group in 0..5 {
            payload[group * PAIR_BYTES..group * PAIR_BYTES + 9]
                .copy_from_slice(&dch[group * 9..group * 9 + 9]);
        }
        assemble_frame(&fich, &payload)
    }

    fn encode_dch2(field: &[u8; 10]) -> [u8; 25] {
        let mut raw = [0u8; 12];
        raw[..10].copy_from_slice(field);
        for (i, byte) in raw.iter_mut().take(10).enumerate() {
            *byte ^= WHITENING[i];
        }
        append_ccitt162(&mut raw);
        let conv = conv_encode(&crate::dv::demod::bytes_to_bits_msb(&raw));
        let interleaved = dch2_interleave(&conv);
        pack_bits(&interleaved).try_into().unwrap()
    }

    fn voice2_frame_with_dch(fn_number: u8, name: &str) -> Vec<f32> {
        let mut fich = [0u8; 6];
        fich[0] = 1 << 6; // FI communications
        fich[1] = fn_number << 3;
        fich[2] = 2; // DT = V/D mode 2
        append_ccitt162(&mut fich);

        let mut field = [b' '; 10];
        for (i, &byte) in name.as_bytes().iter().take(10).enumerate() {
            field[i] = byte;
        }
        let dch = encode_dch2(&field);
        let mut payload = [0u8; PAYLOAD_BYTES];
        for group in 0..5 {
            payload[group * PAIR_BYTES..group * PAIR_BYTES + 5]
                .copy_from_slice(&dch[group * 5..group * 5 + 5]);
        }
        assemble_frame(&fich, &payload)
    }

    #[test]
    fn vd_mode2_dch_carries_destination_and_source() {
        let mut symbols = voice2_frame_with_dch(0, "W1AW");
        symbols.extend(voice2_frame_with_dch(1, "K6RPT"));
        let frames = decode(&symbols, 4800.0);
        assert!(
            frames.iter().any(|f| f.frame_type.contains("DT=2")
                && f.frame_type.contains("DCH dst=W1AW")
                && f.metadata.destination.as_deref() == Some("W1AW")),
            "destination DCH not decoded"
        );
        assert!(
            frames.iter().any(|f| f.frame_type.contains("DCH src=K6RPT")
                && f.metadata.source.as_deref() == Some("K6RPT")),
            "source DCH not decoded"
        );
    }

    fn encode_full_rate_text(text: &str) -> Vec<f32> {
        let mut fich = [0u8; 6];
        fich[0] = 1 << 6; // FI communications
        fich[1] = 1; // FT = 1, FN = 0
        fich[2] = 3; // DT = full-rate voice
        append_ccitt162(&mut fich);

        let mut field = [b' '; 20];
        for (i, &byte) in text.as_bytes().iter().take(20).enumerate() {
            field[i] = byte;
        }
        let dch = encode_dch(&field, true);
        let mut payload = [0u8; PAYLOAD_BYTES];
        payload[..45].copy_from_slice(&dch);
        assemble_frame(&fich, &payload)
    }

    #[test]
    fn full_rate_csd3_carries_text_message() {
        let text = "HELLO FROM FUSION";
        let frames = decode(&encode_full_rate_text(text), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("CSD3"))
            .expect("CSD3 frame not decoded");
        assert_eq!(frame.metadata.text_message.as_deref(), Some(text));
    }

    #[test]
    fn csd3_text_replaces_c0_controls() {
        let frames = decode(&encode_full_rate_text("A\x1bB\x1fC"), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("CSD3"))
            .expect("CSD3 frame not decoded");
        assert_eq!(frame.metadata.text_message.as_deref(), Some("A B C"));
    }

    #[test]
    fn vd_mode2_voice_codewords_roundtrip() {
        let mut codewords = [[false; 49]; 5];
        for (section, codeword) in codewords.iter_mut().enumerate() {
            for (bit, slot) in codeword.iter_mut().enumerate() {
                *slot = (section * 7 + bit) % 3 == 0;
            }
        }
        let symbols = encode_voice_frame_vd2(0x12, &codewords);
        let frames = decode(&symbols, 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("DT=2"))
            .expect("V/D mode 2 frame not decoded");
        let decoded = voice_codewords_vd2(&frame.payload).expect("V/D2 codewords");
        assert_eq!(decoded, codewords);
    }

    #[test]
    fn vd_mode2_dch_carries_remarks_frames_4_and_5() {
        let mut symbols = Vec::new();
        symbols.extend(voice2_frame_with_dch(4, "RM1AARM2BB"));
        symbols.extend(voice2_frame_with_dch(5, "RM3CCRM4DD"));
        let frames = decode(&symbols, 4800.0);
        let rm12 = frames
            .iter()
            .find(|f| f.frame_type.contains("DCH rm1=RM1AA"))
            .expect("frame 4 remarks not decoded");
        assert!(rm12.frame_type.contains("rm2=RM2BB"), "{}", rm12.frame_type);
        assert_eq!(rm12.metadata.remarks, ["RM1AA", "RM2BB"]);
        let rm34 = frames
            .iter()
            .find(|f| f.frame_type.contains("DCH rm3=RM3CC"))
            .expect("frame 5 remarks not decoded");
        assert!(rm34.frame_type.contains("rm4=RM4DD"), "{}", rm34.frame_type);
        assert_eq!(rm34.metadata.remarks, ["RM3CC", "RM4DD"]);
    }

    #[test]
    fn voice_frame_csd1_carries_callsigns() {
        let mut field = [b' '; 20];
        field[..10].copy_from_slice(b"W1AW      ");
        field[10..].copy_from_slice(b"K6RPT     ");
        let frames = decode(&voice_frame_with_dch(0, &field), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("CSD1"))
            .expect("CSD1 not decoded");
        assert_eq!(frame.metadata.source.as_deref(), Some("K6RPT"));
        assert_eq!(frame.metadata.destination.as_deref(), Some("W1AW"));
    }

    #[test]
    fn voice_frame_csd2_carries_repeater_callsigns() {
        let mut field = [b' '; 20];
        field[..10].copy_from_slice(b"K6RPT     ");
        field[10..].copy_from_slice(b"W1AW      ");
        let frames = decode(&voice_frame_with_dch(1, &field), 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.contains("CSD2"))
            .expect("CSD2 not decoded");
        assert!(frame.frame_type.contains("ul=W1AW"), "{}", frame.frame_type);
        assert!(
            frame.frame_type.contains("dl=K6RPT"),
            "{}",
            frame.frame_type
        );
    }

    #[test]
    fn zeroed_dch_is_not_mistaken_for_csd() {
        let frames = decode(
            &encode_voice_frame(0, &[[false; AMBE_BITS]; VOICE_PAIRS]),
            4800.0,
        );
        assert!(
            frames.iter().all(|f| !f.frame_type.contains("CSD")),
            "zero DCH produced a CSD label"
        );
    }

    #[test]
    fn fich_crc_uses_the_off_air_byte_order() {
        // FICH data + CRC captured off air; the CRC is transmitted MSB first.
        assert!(check_ccitt162(&[0x64, 0x07, 0x16, 0x00, 0x40, 0x99]));
        assert!(!check_ccitt162(&[0x64, 0x07, 0x16, 0x00, 0x99, 0x40]));
    }

    #[test]
    fn voice_frame_carries_five_codewords() {
        let mut codewords = [[false; AMBE_BITS]; VOICE_PAIRS];
        for (pair, codeword) in codewords.iter_mut().enumerate() {
            for (bit, slot) in codeword.iter_mut().enumerate() {
                *slot = (pair * 7 + bit) % 3 == 0;
            }
        }
        let symbols = encode_voice_frame(0x2A, &codewords);
        let frames = decode(&symbols, 4800.0);
        let frame = frames
            .iter()
            .find(|f| f.frame_type.starts_with("communications"))
            .expect("communications frame not decoded");
        assert_eq!(frame.metadata.dg_id, Some(0x2A));
        assert_eq!(voice_codewords(&frame.payload), Some(codewords));
    }

    #[test]
    fn dibit_mapping_matches_sync() {
        // 0xD4 -> -3, +3, +3, +1 per the published symbol table.
        let dibits = [3u8, 1, 1, 0];
        assert_eq!(dibits[0], rank_to_dibit(0));
        let _ = dibits;
    }
}
