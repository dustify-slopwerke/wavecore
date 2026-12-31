//! Motorola MDC-1200 signalling decoder for discriminator audio.
//!
//! MDC-1200 is a 1200 bit/s burst of XOR-precoded MSK with a 1200 Hz
//! waveform clock.  The receiver runs several free-running 1200 Hz phase
//! accumulators; at each phase wrap the sign of the audio gives one symbol
//! (the phase bank tolerates arbitrary arrival phase and waveform polarity).
//! The bit stream is matched against the 40-bit sync word `0x07092a446f`
//! (up to five bit errors, or its complement with polarity inversion),
//! followed by 112 interleaved bits carrying a 14-byte frame:
//! opcode, argument, 16-bit unit ID, CRC-16/CCITT over the first four bytes
//! and seven ECC check bytes.  The 112 bits are de-interleaved by 16×7
//! transposition, ECC-corrected with the MDC (7,4) parity check, and the
//! frame is accepted when the CRC matches.

pub const BAUD: f64 = 1200.0;
pub const SYNC_WORD: u64 = 0x0709_2a44_6f;
pub const SYNC_BITS: usize = 40;

#[derive(Clone, Debug, PartialEq)]
pub struct Mdc1200Message {
    pub time_s: f64,
    pub opcode: u8,
    pub arg: u8,
    pub unit_id: u16,
    pub corrected: bool,
    pub summary: String,
    pub fields: Vec<(String, String)>,
    pub data: [u8; 14],
}

fn flip_bits(value: u16, count: u32) -> u16 {
    let mut out = 0u16;
    for i in 0..count {
        if value & (1 << i) != 0 {
            out |= 1 << (count - 1 - i);
        }
    }
    out
}

/// MDC-1200 CRC: reflected-bytes CRC-16/CCITT (poly 0x1021, init 0,
/// final inversion 0xFFFF).
pub fn mdc_crc(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        let reversed = flip_bits(byte as u16, 8) as u8;
        for j in (0..8).rev() {
            let bit = crc & 0x8000;
            crc <<= 1;
            let input = (reversed >> j) & 1 != 0;
            let feedback = (bit != 0) ^ input;
            if feedback {
                crc ^= 0x1021;
            }
        }
    }
    flip_bits(crc, 16) ^ 0xFFFF
}

/// Correct a single-bit error in the first seven bytes of a 14-byte MDC
/// frame using the (7,4) check bytes.  Returns true when a bit was flipped.
pub fn mdc_ecc_fix(data: &mut [u8; 14]) -> bool {
    let mut csr = [0u8; 7];
    let mut syn: u16 = 0;
    let mut fixed = false;
    for i in 0..7 {
        for j in 0..=7 {
            for k in (1..7).rev() {
                csr[k] = csr[k - 1];
            }
            csr[0] = (data[i] >> j) & 1;
            let b = csr[0] + csr[2] + csr[5] + csr[6];
            syn = (syn << 1) & 0xFF;
            let check_bit = (data[i + 7] >> j) & 1;
            if (b & 1) != check_bit {
                syn |= 1;
            }
            let mut ec = 0;
            for mask in [0x80u16, 0x20, 0x04, 0x02] {
                if syn & mask != 0 {
                    ec += 1;
                }
            }
            if ec >= 3 {
                syn ^= 0xA6;
                let mut fixi = i as i32;
                let mut fixj = j as i32 - 7;
                if fixj < 0 {
                    fixi -= 1;
                    fixj += 8;
                }
                if fixi >= 0 {
                    data[fixi as usize] ^= 1 << (fixj as u8);
                    fixed = true;
                }
            }
        }
    }
    // An error in the last information byte needs up to seven further
    // syndrome shifts before its four-tap mismatch pattern lines up.  There
    // are no more transmitted check bits after bit 55, so flush zeros.
    for j in 0..7 {
        for k in (1..7).rev() {
            csr[k] = csr[k - 1];
        }
        csr[0] = 0;
        syn = (syn << 1) & 0xFF;
        let mut ec = 0;
        for mask in [0x80u16, 0x20, 0x04, 0x02] {
            if syn & mask != 0 {
                ec += 1;
            }
        }
        if ec >= 3 {
            syn ^= 0xA6;
            data[6] ^= 1 << (j + 1);
            fixed = true;
        }
    }
    // The final few information bits affect too few transmitted check bits
    // for the full four-tap syndrome.  Verify trailing candidates directly
    // against the check bytes when the check stream still disagrees.
    let info: [u8; 7] = data[..7].try_into().unwrap();
    if mdc_ecc_check(&info).as_slice() != &data[7..14] {
        for pos in 51..56usize {
            let mut candidate = info;
            candidate[pos / 8] ^= 1 << (pos % 8);
            if mdc_ecc_check(&candidate).as_slice() == &data[7..14] {
                data[pos / 8] ^= 1 << (pos % 8);
                fixed = true;
                break;
            }
        }
    }
    fixed
}

/// Compute the seven ECC check bytes for the seven information bytes.
pub fn mdc_ecc_check(info: &[u8; 7]) -> [u8; 7] {
    let mut csr = [0u8; 7];
    let mut check = [0u8; 7];
    for i in 0..7 {
        for j in 0..8 {
            for k in (1..7).rev() {
                csr[k] = csr[k - 1];
            }
            csr[0] = (info[i] >> j) & 1;
            let b = csr[0] + csr[2] + csr[5] + csr[6];
            if b & 1 != 0 {
                check[i] |= 1 << j;
            }
        }
    }
    check
}

#[derive(Clone)]
struct PhaseUnit {
    accum: u32,
    sync_shift: u64,
    in_frame: bool,
    bits: Vec<bool>,
    bit_count: usize,
    invert: bool,
}

struct State {
    incru: u32,
    units: Vec<PhaseUnit>,
    total_samples: u64,
    sample_rate: f64,
    out: Vec<Mdc1200Message>,
    last: Option<(u8, u8, u16, f64)>,
}

fn decode_112_bits(bits: &[bool]) -> Option<(u8, u8, u16, bool, [u8; 14])> {
    if bits.len() != 112 {
        return None;
    }
    let mut lbits = [false; 112];
    let mut idx = 0usize;
    for i in 0..16 {
        for j in 0..7 {
            lbits[idx] = bits[j * 16 + i];
            idx += 1;
        }
    }
    let mut data = [0u8; 14];
    for n in 0..14 {
        let mut byte = 0u8;
        for b in 0..8 {
            if lbits[n * 8 + b] {
                byte |= 1 << b;
            }
        }
        data[n] = byte;
    }
    let corrected = mdc_ecc_fix(&mut data);
    let computed = mdc_crc(&data[..4]);
    let received = u16::from_le_bytes([data[4], data[5]]);
    if computed != received {
        return None;
    }
    let unit_id = u16::from_be_bytes([data[2], data[3]]);
    Some((data[0], data[1], unit_id, corrected, data))
}

impl State {
    fn new(sample_rate: f64, phases: usize) -> Self {
        let incru = (BAUD * 2.0 * (2_147_483_648.0 / sample_rate)) as u32;
        let phases = phases.max(1);
        let units = (0..phases)
            .map(|i| {
                let offset = (i as u64 * (1u64 << 32) / phases as u64) as u32;
                PhaseUnit {
                    accum: offset,
                    sync_shift: 0,
                    in_frame: false,
                    bits: Vec::with_capacity(112),
                    bit_count: 0,
                    invert: false,
                }
            })
            .collect();
        Self {
            incru,
            units,
            total_samples: 0,
            sample_rate,
            out: Vec::new(),
            last: None,
        }
    }

    fn push(&mut self, sample: f32) {
        let n = self.total_samples;
        self.total_samples += 1;
        let positive = sample > 0.0;
        for unit_index in 0..self.units.len() {
            let wrapped = {
                let unit = &mut self.units[unit_index];
                let previous = unit.accum;
                unit.accum = unit.accum.wrapping_add(self.incru);
                unit.accum < previous
            };
            if !wrapped {
                continue;
            }
            let mut bit = positive;
            if self.units[unit_index].invert {
                bit = !bit;
            }
            let mut matched: Option<Option<bool>> = None;
            {
                let unit = &mut self.units[unit_index];
                if unit.in_frame {
                    unit.bits.push(bit);
                    unit.bit_count += 1;
                    if unit.bit_count >= 112 {
                        matched = Some(Some(unit.invert));
                        let bits = std::mem::take(&mut unit.bits);
                        unit.in_frame = false;
                        unit.sync_shift = 0;
                        unit.bit_count = 0;
                        if let Some((op, arg, unit_id, corrected, data)) = decode_112_bits(&bits) {
                            let time_s = n as f64 / self.sample_rate;
                            let duplicate = self.last.is_some_and(|(lop, larg, lunit, ltime)| {
                                lop == op
                                    && larg == arg
                                    && lunit == unit_id
                                    && (time_s - ltime).abs() < 0.5
                            });
                            if !duplicate {
                                self.last = Some((op, arg, unit_id, time_s));
                                self.out.push(Mdc1200Message {
                                    time_s,
                                    opcode: op,
                                    arg,
                                    unit_id,
                                    corrected,
                                    summary: format!(
                                        "MDC1200 unit {unit_id} op 0x{op:02X} arg 0x{arg:02X}"
                                    ),
                                    fields: vec![
                                        (
                                            "Unit ID".to_owned(),
                                            format!("{unit_id} (0x{unit_id:04X})"),
                                        ),
                                        ("Opcode".to_owned(), format!("0x{op:02X}")),
                                        ("Argument".to_owned(), format!("0x{arg:02X}")),
                                        (
                                            "ECC".to_owned(),
                                            if corrected { "corrected" } else { "ok" }.to_owned(),
                                        ),
                                    ],
                                    data,
                                });
                            }
                        }
                        // Reset any inverted-polarity flag.
                        unit.invert = false;
                    }
                } else {
                    unit.sync_shift = ((unit.sync_shift << 1) | u64::from(bit)) & 0xFF_FFFF_FFFF;
                    let distance = (unit.sync_shift ^ SYNC_WORD).count_ones();
                    if distance <= 5 {
                        unit.in_frame = true;
                        unit.bits.clear();
                        unit.bit_count = 0;
                        unit.sync_shift = 0;
                    } else if distance >= 35 {
                        unit.invert = !unit.invert;
                        unit.in_frame = true;
                        unit.bits.clear();
                        unit.bit_count = 0;
                        unit.sync_shift = 0;
                    }
                }
            }
            let _ = matched;
        }
    }
}

/// Decode MDC-1200 bursts from a window of discriminator audio.
pub fn decode_mdc1200(samples: &[f32], sample_rate: f64) -> Vec<Mdc1200Message> {
    if samples.is_empty() || sample_rate <= BAUD * 2.0 {
        return Vec::new();
    }
    let mut state = State::new(sample_rate, 8);
    for &sample in samples {
        state.push(sample);
    }
    let mut out = state.out;
    out.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_frame(opcode: u8, arg: u8, unit_id: u16) -> [u8; 14] {
        let mut data = [0u8; 14];
        data[0] = opcode;
        data[1] = arg;
        data[2] = (unit_id >> 8) as u8;
        data[3] = unit_id as u8;
        let crc = mdc_crc(&data[..4]);
        data[4] = crc as u8;
        data[5] = (crc >> 8) as u8;
        data[6] = 0;
        let mut info = [0u8; 7];
        info.copy_from_slice(&data[..7]);
        let check = mdc_ecc_check(&info);
        data[7..14].copy_from_slice(&check);
        data
    }

    fn frame_bits(data: &[u8; 14]) -> Vec<bool> {
        let mut lbits = [false; 112];
        for n in 0..14 {
            for b in 0..8 {
                lbits[n * 8 + b] = (data[n] >> b) & 1 != 0;
            }
        }
        let mut bits = vec![false; 112];
        let mut idx = 0usize;
        for i in 0..16 {
            for j in 0..7 {
                bits[j * 16 + i] = lbits[idx];
                idx += 1;
            }
        }
        bits
    }

    fn modulate(data: &[u8; 14], sample_rate: f64) -> Vec<f32> {
        let mut bits: Vec<bool> = Vec::new();
        for bit in (0..SYNC_BITS).rev() {
            bits.push(((SYNC_WORD >> bit) & 1) != 0);
        }
        bits.extend(frame_bits(data));
        let sps = sample_rate / BAUD;
        let total = ((bits.len() as f64 + 2.0) * sps).ceil() as usize;
        let mut out = Vec::with_capacity(total);
        let w = 2.0 * std::f64::consts::PI * 1200.0 / sample_rate;
        for n in 0..total {
            let bit_index = (n as f64 / sps).floor() as usize;
            let bit = bits.get(bit_index).copied().unwrap_or(false);
            let sign = if bit { 1.0 } else { -1.0 };
            let carrier = (w * n as f64).cos();
            out.push((sign * carrier * 0.5) as f32);
        }
        out
    }

    #[test]
    fn crc_and_ecc_helpers() {
        let data = encode_frame(0x01, 0x00, 0x1234);
        let mut check = data;
        assert!(!mdc_ecc_fix(&mut check));
        assert_eq!(check, data);
        assert_eq!(mdc_crc(&data[..4]), u16::from_le_bytes([data[4], data[5]]));
    }

    #[test]
    fn ecc_corrects_single_bit_errors_in_all_info_bytes() {
        let base = encode_frame(0x01, 0x80, 4651);
        for pos in 0..56usize {
            let mut data = base;
            data[pos / 8] ^= 1 << (pos % 8);
            assert!(mdc_ecc_fix(&mut data), "bit {pos} not corrected");
            assert_eq!(data, base, "bit {pos} mis-corrected");
        }
    }

    #[test]
    fn decodes_mdc1200_burst() {
        let fs = 48_000.0;
        let data = encode_frame(0x01, 0x80, 4651);
        let audio = modulate(&data, fs);
        let messages = decode_mdc1200(&audio, fs);
        assert_eq!(messages.len(), 1, "{messages:?}");
        let message = &messages[0];
        assert_eq!(message.opcode, 0x01);
        assert_eq!(message.arg, 0x80);
        assert_eq!(message.unit_id, 4651);
        assert!(message.summary.contains("4651"), "{}", message.summary);
    }
}
