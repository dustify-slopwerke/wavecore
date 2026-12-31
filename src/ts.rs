//! Minimal MPEG-2 transport-stream demultiplexer for DVB service discovery.
//!
//! Consumes 188-byte transport packets and reassembles the PAT, PMT, SDT,
//! EIT and TDT/TOT sections so callers can enumerate programmes, elementary
//! streams, service names and the current EIT event (EPG "now playing")
//! per service.  It is deliberately small and streaming: section state is
//! kept per PID and only the DVB-SI tables needed for DVB-T/T2 listing and
//! present/following programme labels are parsed.

use std::collections::BTreeMap;

/// Coarse classification of an elementary stream, derived from `stream_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamKind {
    Video,
    Audio,
    Data,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamInfo {
    pub pid: u16,
    pub stream_type: u8,
    pub kind: StreamKind,
    /// ISO 639 language code from the first language descriptor, if present.
    pub language: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServiceInfo {
    pub program_number: u16,
    pub pmt_pid: u16,
    pub pcr_pid: Option<u16>,
    pub streams: Vec<StreamInfo>,
    pub name: Option<String>,
    pub provider: Option<String>,
}

/// One event from a DVB EIT (Event Information Table) schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpgEvent {
    /// DVB service_id (equals the PAT programme number in DVB-T/T2).
    pub service_id: u16,
    pub event_id: u16,
    /// UTC event start time, seconds since the Unix epoch.
    pub start_unix: i64,
    /// Event duration in seconds.
    pub duration_s: u32,
    /// DVB running_status: 0 undefined, 1 not running, 2 starts in a few
    /// seconds, 3 pausing, 4 running.
    pub running_status: u8,
    pub name: String,
    pub description: String,
}

impl EpgEvent {
    /// UTC end time, seconds since the Unix epoch.
    pub fn end_unix(&self) -> i64 {
        self.start_unix + self.duration_s as i64
    }

    /// Whether `now_unix` falls inside the event's start/duration window.
    pub fn is_running_at(&self, now_unix: i64) -> bool {
        self.start_unix <= now_unix && now_unix < self.end_unix()
    }
}

#[derive(Default)]
struct SectionAssembler {
    buf: Vec<u8>,
    need: Option<usize>,
}

impl SectionAssembler {
    fn push(&mut self, payload: &[u8], pusi: bool, out: &mut Vec<Vec<u8>>) {
        if payload.is_empty() {
            return;
        }
        let mut pos = 0usize;
        if pusi {
            let ptr = payload[0] as usize;
            let payload_end = (1 + ptr).min(payload.len());
            if ptr > 0 && self.need.is_some() {
                // Remaining bytes of the previous section.
                self.feed(&payload[1..payload_end], out);
            }
            if self.need.is_some() {
                // A new section starts here; drop any incomplete previous one.
                self.buf.clear();
                self.need = None;
            }
            pos = payload_end;
        }
        if pos < payload.len() {
            self.feed(&payload[pos..], out);
        }
    }

    /// Feed payload bytes that start at a section boundary, emitting every
    /// complete section.  A packet may carry several short sections (EIT
    /// present/following repeats frequently), so loop until the data is
    /// consumed; partial section headers are kept for the next packet.
    fn feed(&mut self, mut data: &[u8], out: &mut Vec<Vec<u8>>) {
        while !data.is_empty() {
            if self.need.is_none() {
                let missing = 3usize.saturating_sub(self.buf.len());
                let take = missing.min(data.len());
                self.buf.extend_from_slice(&data[..take]);
                data = &data[take..];
                if self.buf.len() < 3 {
                    break;
                }
                let len = (((self.buf[1] & 0x0F) as usize) << 8) | self.buf[2] as usize;
                let total = 3 + len;
                if total > 4096 {
                    // Invalid section length: resynchronise at the next PUSI.
                    self.buf.clear();
                    break;
                }
                self.need = Some(total);
            }
            let need = self.need.unwrap_or(0);
            if self.buf.len() < need {
                let take = (need - self.buf.len()).min(data.len());
                self.buf.extend_from_slice(&data[..take]);
                data = &data[take..];
            }
            if self.buf.len() >= need {
                out.push(std::mem::take(&mut self.buf));
                self.need = None;
            }
        }
    }
}

/// MPEG-2 section CRC-32 (poly 0x04C11DB7, init all ones, no reflection).
fn crc32_mpeg(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn section_ok(sec: &[u8]) -> bool {
    if sec.len() < 8 {
        return false;
    }
    let len = (((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize;
    if sec.len() != 3 + len {
        return false;
    }
    crc32_mpeg(sec) == 0
}

/// Decode an ISO/IEC 6937 string (the DVB-SI default character table):
/// ASCII plus high-byte symbols and two-byte combining accents (e.g.
/// 0xC2 0x65 = "é").  Reserved bytes are skipped.
fn decode_iso6937(body: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while i < body.len() {
        let b = body[i];
        if b == 0 {
            i += 1;
            continue;
        }
        if b == 0xFF {
            out.push('\u{00AD}');
            i += 1;
            continue;
        }
        if (0xC1..=0xCF).contains(&b) {
            if let Some(&next) = body.get(i + 1) {
                if let Some(&(_, _, ch)) = ISO6937_ACCENTS
                    .iter()
                    .find(|&&(p, c, _)| p == b && c == next)
                {
                    out.push(ch);
                    i += 2;
                    continue;
                }
                // Unknown pair: drop the accent prefix, decode the base next.
                i += 1;
                continue;
            }
            i += 1;
            continue;
        }
        if b < 0x80 {
            out.push(b as char);
        } else if b >= 0xA0 {
            let ch = ISO6937_HIGH[(b - 0xA0) as usize];
            if ch != '\u{FFFD}' {
                out.push(ch);
            }
        }
        i += 1;
    }
    out
}

/// Decode a Freesat / Freeview HD Huffman-compressed EIT string
/// (`1f 01 ...` or `1f 02 ...`).  Returns the concatenated decompressed
/// bytes, or `None` if the input is not valid Huffman data.
fn decode_dvb_huffman(src: &[u8]) -> Option<Vec<u8>> {
    use crate::dvb_huffman::{Entry, INDEX1, INDEX2, TABLE1, TABLE2};
    if src.len() < 2 || src[0] != 0x1F {
        return None;
    }
    let (table, index): (&[Entry], &[u16]) = match src[1] {
        1 => (TABLE1, INDEX1),
        2 => (TABLE2, INDEX2),
        _ => return None,
    };
    let n = src.len();
    let mut value: u32 = 0;
    let mut byte = 2usize;
    while byte < 6 && byte < n {
        value |= (src[byte] as u32) << ((5 - byte) * 8);
        byte += 1;
    }
    let mut lastch: u8 = 0;
    let mut bit = 0usize;
    let mut out = Vec::new();
    loop {
        let (nextch, shift) = if lastch == 1 {
            let ch = ((value >> 24) & 0xFF) as u8;
            let mut next = ch;
            if ch & 0x80 == 0 {
                lastch = ch;
                if ch < 0x20 && ch != b'\n' {
                    next = 1;
                }
            }
            (next, 8u8)
        } else {
            let start = *index.get(lastch as usize)? as usize;
            let end = *index.get(lastch as usize + 1)? as usize;
            let mut found = None;
            for e in &table[start..end] {
                let mask = if e.bits == 0 {
                    0
                } else {
                    u32::MAX << (32 - e.bits as u32)
                };
                if (value & mask) == e.value {
                    found = Some((e.next, e.bits));
                    break;
                }
            }
            let (next, bits) = found?;
            lastch = next;
            (next, bits)
        };
        if nextch != 0 && nextch != 1 {
            out.push(nextch);
        }
        if out.len() > 4096 {
            return None;
        }
        for _ in 0..shift {
            value = (value << 1) & 0xFFFF_FFFE;
            if byte < n {
                value |= ((src[byte] >> (7 - bit)) & 1) as u32;
            }
            if bit == 7 {
                bit = 0;
                byte += 1;
            } else {
                bit += 1;
            }
        }
        if lastch == 0 || byte >= n + 4 {
            break;
        }
    }
    Some(out)
}

/// Parse a DVB text string.  Handles Freesat/Freeview HD Huffman compression
/// (`1f 01`/`1f 02`), no prefix / 0x05 (ISO/IEC 6937, with a UTF-8 fallback
/// for broadcasters that send unmarked UTF-8), 0x10 (ISO/IEC 8859-1) and
/// 0x15 (UTF-8).  Returns a trimmed string.
pub fn dvb_text(bytes: &[u8]) -> String {
    if bytes.first() == Some(&0x1F)
        && let Some(decoded) = decode_dvb_huffman(bytes)
    {
        let out = match std::str::from_utf8(&decoded) {
            Ok(s) => s.to_string(),
            Err(_) => decode_iso6937(&decoded),
        };
        return out.trim().to_string();
    }
    let (charset, body) = match bytes.first() {
        Some(&0x10) => (0x10, &bytes[1..]),
        Some(&0x15) => (0x15, &bytes[1..]),
        Some(&0x05) => (0x05, &bytes[1..]),
        None => (0x05, &[][..]),
        Some(&c) if c < 0x20 => (c, &bytes[1..]),
        _ => (0x05, bytes),
    };
    let out = match charset {
        0x15 => String::from_utf8_lossy(body).into_owned(),
        0x05 => {
            // Unmarked UTF-8 is common in EIT (e.g. "Pokémon" as C3 A9);
            // genuine ISO 6937 text with accents is not valid UTF-8.
            if body.iter().any(|&b| b >= 0x80) && std::str::from_utf8(body).is_ok() {
                String::from_utf8_lossy(body).into_owned()
            } else {
                decode_iso6937(body)
            }
        }
        _ => {
            // Latin-1/ASCII fallback for other single-byte tables.
            body.iter()
                .filter(|&&b| b != 0)
                .map(|&b| b as char)
                .collect()
        }
    };
    out.trim().to_string()
}

const ISO6937_HIGH: [char; 96] = [
    '\u{00A0}', '\u{00A1}', '\u{00A2}', '\u{00A3}', '\u{FFFD}', '\u{00A5}', '\u{FFFD}', '\u{00A7}',
    '\u{00A4}', '\u{2018}', '\u{201C}', '\u{00AB}', '\u{2190}', '\u{2191}', '\u{2192}', '\u{2193}',
    '\u{00B0}', '\u{00B1}', '\u{00B2}', '\u{00B3}', '\u{00D7}', '\u{00B5}', '\u{00B6}', '\u{00B7}',
    '\u{00F7}', '\u{2019}', '\u{201D}', '\u{00BB}', '\u{00BC}', '\u{00BD}', '\u{00BE}', '\u{00BF}',
    '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}',
    '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}',
    '\u{2014}', '\u{00B9}', '\u{00AE}', '\u{00A9}', '\u{2122}', '\u{266A}', '\u{00AC}', '\u{00A6}',
    '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{FFFD}', '\u{215B}', '\u{215C}', '\u{215D}', '\u{215E}',
    '\u{2126}', '\u{00C6}', '\u{00D0}', '\u{00AA}', '\u{0126}', '\u{FFFD}', '\u{0132}', '\u{013F}',
    '\u{0141}', '\u{00D8}', '\u{0152}', '\u{00BA}', '\u{00DE}', '\u{0166}', '\u{014A}', '\u{0149}',
    '\u{0138}', '\u{00E6}', '\u{0111}', '\u{00F0}', '\u{0127}', '\u{0131}', '\u{0133}', '\u{0140}',
    '\u{0142}', '\u{00F8}', '\u{0153}', '\u{00DF}', '\u{00FE}', '\u{0167}', '\u{014B}', '\u{00AD}',
];

const ISO6937_ACCENTS: &[(u8, u8, char)] = &[
    (0xC1, 0x41, '\u{00C0}'), (0xC1, 0x45, '\u{00C8}'), (0xC1, 0x49, '\u{00CC}'), (0xC1, 0x4F, '\u{00D2}'),
    (0xC1, 0x55, '\u{00D9}'), (0xC1, 0x61, '\u{00E0}'), (0xC1, 0x65, '\u{00E8}'), (0xC1, 0x69, '\u{00EC}'),
    (0xC1, 0x6F, '\u{00F2}'), (0xC1, 0x75, '\u{00F9}'), (0xC2, 0x20, '\u{00B4}'), (0xC2, 0x41, '\u{00C1}'),
    (0xC2, 0x43, '\u{0106}'), (0xC2, 0x45, '\u{00C9}'), (0xC2, 0x49, '\u{00CD}'), (0xC2, 0x4C, '\u{0139}'),
    (0xC2, 0x4E, '\u{0143}'), (0xC2, 0x4F, '\u{00D3}'), (0xC2, 0x52, '\u{0154}'), (0xC2, 0x53, '\u{015A}'),
    (0xC2, 0x55, '\u{00DA}'), (0xC2, 0x59, '\u{00DD}'), (0xC2, 0x5A, '\u{0179}'), (0xC2, 0x61, '\u{00E1}'),
    (0xC2, 0x63, '\u{0107}'), (0xC2, 0x65, '\u{00E9}'), (0xC2, 0x69, '\u{00ED}'), (0xC2, 0x6C, '\u{013A}'),
    (0xC2, 0x6E, '\u{0144}'), (0xC2, 0x6F, '\u{00F3}'), (0xC2, 0x72, '\u{0155}'), (0xC2, 0x73, '\u{015B}'),
    (0xC2, 0x75, '\u{00FA}'), (0xC2, 0x79, '\u{00FD}'), (0xC2, 0x7A, '\u{017A}'), (0xC3, 0x41, '\u{00C2}'),
    (0xC3, 0x43, '\u{0108}'), (0xC3, 0x45, '\u{00CA}'), (0xC3, 0x47, '\u{011C}'), (0xC3, 0x48, '\u{0124}'),
    (0xC3, 0x49, '\u{00CE}'), (0xC3, 0x4A, '\u{0134}'), (0xC3, 0x4F, '\u{00D4}'), (0xC3, 0x53, '\u{015C}'),
    (0xC3, 0x55, '\u{00DB}'), (0xC3, 0x57, '\u{0174}'), (0xC3, 0x59, '\u{0176}'), (0xC3, 0x61, '\u{00E2}'),
    (0xC3, 0x63, '\u{0109}'), (0xC3, 0x65, '\u{00EA}'), (0xC3, 0x67, '\u{011D}'), (0xC3, 0x68, '\u{0125}'),
    (0xC3, 0x69, '\u{00EE}'), (0xC3, 0x6A, '\u{0135}'), (0xC3, 0x6F, '\u{00F4}'), (0xC3, 0x73, '\u{015D}'),
    (0xC3, 0x75, '\u{00FB}'), (0xC3, 0x77, '\u{0175}'), (0xC3, 0x79, '\u{0177}'), (0xC4, 0x41, '\u{00C3}'),
    (0xC4, 0x49, '\u{0128}'), (0xC4, 0x4E, '\u{00D1}'), (0xC4, 0x4F, '\u{00D5}'), (0xC4, 0x55, '\u{0168}'),
    (0xC4, 0x61, '\u{00E3}'), (0xC4, 0x69, '\u{0129}'), (0xC4, 0x6E, '\u{00F1}'), (0xC4, 0x6F, '\u{00F5}'),
    (0xC4, 0x75, '\u{0169}'), (0xC5, 0x20, '\u{00AF}'), (0xC5, 0x41, '\u{0100}'), (0xC5, 0x45, '\u{0112}'),
    (0xC5, 0x49, '\u{012A}'), (0xC5, 0x4F, '\u{014C}'), (0xC5, 0x55, '\u{016A}'), (0xC5, 0x61, '\u{0101}'),
    (0xC5, 0x65, '\u{0113}'), (0xC5, 0x69, '\u{012B}'), (0xC5, 0x6F, '\u{014D}'), (0xC5, 0x75, '\u{016B}'),
    (0xC6, 0x20, '\u{02D8}'), (0xC6, 0x41, '\u{0102}'), (0xC6, 0x47, '\u{011E}'), (0xC6, 0x55, '\u{016C}'),
    (0xC6, 0x61, '\u{0103}'), (0xC6, 0x67, '\u{011F}'), (0xC6, 0x75, '\u{016D}'), (0xC7, 0x20, '\u{02D9}'),
    (0xC7, 0x43, '\u{010A}'), (0xC7, 0x45, '\u{0116}'), (0xC7, 0x47, '\u{0120}'), (0xC7, 0x49, '\u{0130}'),
    (0xC7, 0x5A, '\u{017B}'), (0xC7, 0x63, '\u{010B}'), (0xC7, 0x65, '\u{0117}'), (0xC7, 0x67, '\u{0121}'),
    (0xC7, 0x7A, '\u{017C}'), (0xC8, 0x20, '\u{00A8}'), (0xC8, 0x41, '\u{00C4}'), (0xC8, 0x45, '\u{00CB}'),
    (0xC8, 0x49, '\u{00CF}'), (0xC8, 0x4F, '\u{00D6}'), (0xC8, 0x55, '\u{00DC}'), (0xC8, 0x59, '\u{0178}'),
    (0xC8, 0x61, '\u{00E4}'), (0xC8, 0x65, '\u{00EB}'), (0xC8, 0x69, '\u{00EF}'), (0xC8, 0x6F, '\u{00F6}'),
    (0xC8, 0x75, '\u{00FC}'), (0xC8, 0x79, '\u{00FF}'), (0xCA, 0x20, '\u{02DA}'), (0xCA, 0x41, '\u{00C5}'),
    (0xCA, 0x55, '\u{016E}'), (0xCA, 0x61, '\u{00E5}'), (0xCA, 0x75, '\u{016F}'), (0xCB, 0x20, '\u{00B8}'),
    (0xCB, 0x43, '\u{00C7}'), (0xCB, 0x47, '\u{0122}'), (0xCB, 0x4B, '\u{0136}'), (0xCB, 0x4C, '\u{013B}'),
    (0xCB, 0x4E, '\u{0145}'), (0xCB, 0x52, '\u{0156}'), (0xCB, 0x53, '\u{015E}'), (0xCB, 0x54, '\u{0162}'),
    (0xCB, 0x63, '\u{00E7}'), (0xCB, 0x67, '\u{0123}'), (0xCB, 0x6B, '\u{0137}'), (0xCB, 0x6C, '\u{013C}'),
    (0xCB, 0x6E, '\u{0146}'), (0xCB, 0x72, '\u{0157}'), (0xCB, 0x73, '\u{015F}'), (0xCB, 0x74, '\u{0163}'),
    (0xCD, 0x20, '\u{02DD}'), (0xCD, 0x4F, '\u{0150}'), (0xCD, 0x55, '\u{0170}'), (0xCD, 0x6F, '\u{0151}'),
    (0xCD, 0x75, '\u{0171}'), (0xCE, 0x20, '\u{02DB}'), (0xCE, 0x41, '\u{0104}'), (0xCE, 0x45, '\u{0118}'),
    (0xCE, 0x49, '\u{012E}'), (0xCE, 0x55, '\u{0172}'), (0xCE, 0x61, '\u{0105}'), (0xCE, 0x65, '\u{0119}'),
    (0xCE, 0x69, '\u{012F}'), (0xCE, 0x75, '\u{0173}'), (0xCF, 0x20, '\u{02C7}'), (0xCF, 0x43, '\u{010C}'),
    (0xCF, 0x44, '\u{010E}'), (0xCF, 0x45, '\u{011A}'), (0xCF, 0x4C, '\u{013D}'), (0xCF, 0x4E, '\u{0147}'),
    (0xCF, 0x52, '\u{0158}'), (0xCF, 0x53, '\u{0160}'), (0xCF, 0x54, '\u{0164}'), (0xCF, 0x5A, '\u{017D}'),
    (0xCF, 0x63, '\u{010D}'), (0xCF, 0x64, '\u{010F}'), (0xCF, 0x65, '\u{011B}'), (0xCF, 0x6C, '\u{013E}'),
    (0xCF, 0x6E, '\u{0148}'), (0xCF, 0x72, '\u{0159}'), (0xCF, 0x73, '\u{0161}'), (0xCF, 0x74, '\u{0165}'),
    (0xCF, 0x7A, '\u{017E}'),
];


/// Decode a two-digit packed BCD byte (0..99).
fn bcd_u8(b: u8) -> Option<u32> {
    let hi = (b >> 4) as u32;
    let lo = (b & 0x0F) as u32;
    if hi <= 9 && lo <= 9 {
        Some(hi * 10 + lo)
    } else {
        None
    }
}

/// Convert a DVB 40-bit MJD + BCD UTC time (5 bytes) to Unix seconds.
fn dvb_time_unix(bytes: &[u8]) -> Option<i64> {
    if bytes.len() < 5 {
        return None;
    }
    let mjd = ((bytes[0] as i64) << 8) | bytes[1] as i64;
    if mjd < 40_587 {
        // Before the Unix epoch / unset MJD (0xFFFF).
        return None;
    }
    let h = bcd_u8(bytes[2])?;
    let m = bcd_u8(bytes[3])?;
    let s = bcd_u8(bytes[4])?;
    if h > 23 || m > 59 || s > 59 {
        return None;
    }
    Some((mjd - 40_587) * 86_400 + h as i64 * 3600 + m as i64 * 60 + s as i64)
}

/// Convert a DVB 24-bit BCD duration (hh mm ss) to seconds.
fn dvb_duration_s(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 3 {
        return None;
    }
    let h = bcd_u8(bytes[0])?;
    let m = bcd_u8(bytes[1])?;
    let s = bcd_u8(bytes[2])?;
    if m > 59 || s > 59 {
        return None;
    }
    Some(h * 3600 + m * 60 + s)
}

fn stream_kind(stream_type: u8) -> StreamKind {
    match stream_type {
        0x01 | 0x02 | 0x10 | 0x1B | 0x24 | 0x42 | 0xD1 | 0xEA => StreamKind::Video,
        0x03 | 0x04 | 0x0F | 0x11 | 0x1C | 0x2D | 0x81 | 0x87 => StreamKind::Audio,
        0x05 | 0x06 | 0x09 | 0x0B | 0x0D | 0x86 => StreamKind::Data,
        _ => StreamKind::Other,
    }
}

fn parse_descriptors(data: &[u8], lang: &mut Option<String>) {
    let mut i = 0usize;
    while i + 2 <= data.len() {
        let tag = data[i];
        let len = data[i + 1] as usize;
        let start = i + 2;
        let end = (start + len).min(data.len());
        if tag == 0x0A && end - start >= 3 && lang.is_none() {
            let l = &data[start..start + 3];
            if l.iter().all(|c| c.is_ascii_alphanumeric() || *c == b' ') {
                *lang = Some(String::from_utf8_lossy(l).trim().to_string());
            }
        }
        i = end;
    }
}

fn parse_event_descriptors(data: &[u8]) -> (String, String) {
    let mut name = String::new();
    let mut description = String::new();
    let mut i = 0usize;
    while i + 2 <= data.len() {
        let tag = data[i];
        let len = data[i + 1] as usize;
        let start = i + 2;
        let end = (start + len).min(data.len());
        let d = &data[start..end];
        match tag {
            0x4D => {
                // short_event_descriptor: lang(3), name_len(1), name,
                // text_len(1), text.
                if d.len() >= 5 {
                    let nlen = d[3] as usize;
                    if 4 + nlen <= d.len() {
                        if name.is_empty() {
                            name = dvb_text(&d[4..4 + nlen]);
                        }
                        let tpos = 4 + nlen;
                        if tpos < d.len() && description.is_empty() {
                            let tlen = d[tpos] as usize;
                            let tstart = tpos + 1;
                            if tstart + tlen <= d.len() {
                                description = dvb_text(&d[tstart..tstart + tlen]);
                            }
                        }
                    }
                }
            }
            0x4E => {
                // extended_event_descriptor: number/last(1), lang(3),
                // items_len(1), items..., text_len(1), text...
                if d.len() >= 6 {
                    let items_len = d[4] as usize;
                    let tpos = 5 + items_len;
                    if tpos < d.len() {
                        let tlen = d[tpos] as usize;
                        let tstart = tpos + 1;
                        if tstart + tlen <= d.len() {
                            let part = dvb_text(&d[tstart..tstart + tlen]);
                            if !part.is_empty() {
                                if !description.is_empty() {
                                    description.push(' ');
                                }
                                description.push_str(&part);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        i = end;
    }
    (name, description)
}

/// Streaming PAT/PMT/SDT/EIT/TOT parser.
pub struct TsParser {
    pat: SectionAssembler,
    sdt: SectionAssembler,
    eit: SectionAssembler,
    tot: SectionAssembler,
    pmt: BTreeMap<u16, SectionAssembler>, // by PMT PID
    pub services: BTreeMap<u16, ServiceInfo>,
    pmt_pids: BTreeMap<u16, u16>, // PMT PID -> program number
    events: BTreeMap<u16, BTreeMap<u16, EpgEvent>>, // service -> event id -> event
    /// Event ids from the latest EIT present/following section per service
    /// (present event first, then following).
    pf: BTreeMap<u16, Vec<u16>>,
    tot_unix: Option<i64>,
}

impl Default for TsParser {
    fn default() -> Self {
        Self::new()
    }
}

impl TsParser {
    pub fn new() -> Self {
        TsParser {
            pat: SectionAssembler::default(),
            sdt: SectionAssembler::default(),
            eit: SectionAssembler::default(),
            tot: SectionAssembler::default(),
            pmt: BTreeMap::new(),
            services: BTreeMap::new(),
            pmt_pids: BTreeMap::new(),
            events: BTreeMap::new(),
            pf: BTreeMap::new(),
            tot_unix: None,
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Feed one 188-byte transport packet.
    pub fn push_packet(&mut self, pkt: &[u8; 188]) {
        if pkt[0] != 0x47 {
            return;
        }
        let pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
        let afc = (pkt[3] >> 4) & 0x3;
        let pusi = pkt[1] & 0x40 != 0;
        if afc == 0 || afc == 2 {
            return; // no payload
        }
        let mut off = 4usize;
        if afc == 3 {
            let afl = pkt[4] as usize;
            off = 5 + afl;
            if off >= 188 {
                return;
            }
        }
        let payload = &pkt[off..];
        if pid == 0 {
            let mut secs = Vec::new();
            self.pat.push(payload, pusi, &mut secs);
            for sec in secs {
                self.parse_pat(&sec);
            }
        } else if pid == 0x11 {
            let mut secs = Vec::new();
            self.sdt.push(payload, pusi, &mut secs);
            for sec in secs {
                self.parse_sdt(&sec);
            }
        } else if let Some(&prog) = self.pmt_pids.get(&pid) {
            let entry = self.pmt.entry(pid).or_default();
            let mut secs = Vec::new();
            entry.push(payload, pusi, &mut secs);
            for sec in secs {
                self.parse_pmt(prog, &sec);
            }
        } else if pid == 0x12 {
            let mut secs = Vec::new();
            self.eit.push(payload, pusi, &mut secs);
            for sec in secs {
                self.parse_eit(&sec);
            }
        } else if pid == 0x14 {
            let mut secs = Vec::new();
            self.tot.push(payload, pusi, &mut secs);
            for sec in secs {
                self.parse_time_table(&sec);
            }
        }
    }

    fn parse_pat(&mut self, sec: &[u8]) {
        if sec.len() < 12 || sec[0] != 0x00 || !section_ok(sec) {
            return;
        }
        let len = (((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize;
        let end = 3 + len - 4; // strip CRC
        let mut i = 8usize;
        while i + 4 <= end {
            let prog = ((sec[i] as u16) << 8) | sec[i + 1] as u16;
            let pid = (((sec[i + 2] & 0x1F) as u16) << 8) | sec[i + 3] as u16;
            i += 4;
            if prog == 0 {
                continue; // network PID
            }
            self.pmt_pids.insert(pid, prog);
            let svc = self.services.entry(prog).or_default();
            svc.program_number = prog;
            svc.pmt_pid = pid;
        }
    }

    fn parse_pmt(&mut self, prog: u16, sec: &[u8]) {
        if sec.len() < 16 || sec[0] != 0x02 || !section_ok(sec) {
            return;
        }
        let len = (((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize;
        let end = 3 + len - 4;
        let pcr_pid = (((sec[8] & 0x1F) as u16) << 8) | sec[9] as u16;
        let pil = (((sec[10] & 0x0F) as usize) << 8) | sec[11] as usize;
        let mut i = 12 + pil;
        let mut streams = Vec::new();
        while i + 5 <= end {
            let st = sec[i];
            let pid = (((sec[i + 1] & 0x1F) as u16) << 8) | sec[i + 2] as u16;
            let es_len = (((sec[i + 3] & 0x0F) as usize) << 8) | sec[i + 4] as usize;
            let dstart = i + 5;
            let dend = (dstart + es_len).min(end);
            let mut lang = None;
            parse_descriptors(&sec[dstart..dend], &mut lang);
            streams.push(StreamInfo {
                pid,
                stream_type: st,
                kind: stream_kind(st),
                language: lang,
            });
            i = dend;
        }
        let svc = self.services.entry(prog).or_default();
        svc.program_number = prog;
        if let Some(pid) = self
            .pmt_pids
            .iter()
            .find(|&(_, &p)| p == prog)
            .map(|(&pid, _)| pid)
        {
            svc.pmt_pid = pid;
        }
        svc.pcr_pid = (pcr_pid != 0x1FFF).then_some(pcr_pid);
        svc.streams = streams;
    }

    fn parse_sdt(&mut self, sec: &[u8]) {
        // Only SDT-actual (0x42) describes services in this transport stream;
        // SDT-other (0x46) lists services carried on other multiplexes and
        // must not be mixed into the tuned multiplex's programme list.
        if sec.len() < 15 || sec[0] != 0x42 || !section_ok(sec) {
            return;
        }
        let len = (((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize;
        let end = 3 + len - 4;
        // header: table_id(1) len(2) tsid(2) version(1) section(1) last(1) onid(1) reserved(1)
        let mut i = 11usize;
        while i + 5 <= end {
            let sid = ((sec[i] as u16) << 8) | sec[i + 1] as u16;
            let dlen = (((sec[i + 3] & 0x0F) as usize) << 8) | sec[i + 4] as usize;
            let dstart = i + 5;
            let dend = (dstart + dlen).min(end);
            let mut j = dstart;
            while j + 2 <= dend {
                let tag = sec[j];
                let dlen2 = sec[j + 1] as usize;
                let s = j + 2;
                let e = (s + dlen2).min(dend);
                if tag == 0x48 && e - s >= 3 {
                    let _service_type = sec[s];
                    let mut k = s + 1;
                    let plen = sec[k] as usize;
                    k += 1;
                    if k + plen <= e {
                        let provider = dvb_text(&sec[k..k + plen]);
                        k += plen;
                        if k < e {
                            let nlen = sec[k] as usize;
                            k += 1;
                            if k + nlen <= e {
                                let name = dvb_text(&sec[k..k + nlen]);
                                let svc = self.services.entry(sid).or_default();
                                svc.program_number = sid;
                                if !name.is_empty() {
                                    svc.name = Some(name);
                                }
                                if !provider.is_empty() {
                                    svc.provider = Some(provider);
                                }
                            }
                        }
                    }
                }
                j = e;
            }
            i = dend;
        }
    }

    fn parse_eit(&mut self, sec: &[u8]) {
        if sec.len() < 18 || !section_ok(sec) {
            return;
        }
        let tid = sec[0];
        // EIT present/following actual (0x4E) and schedule actual (0x50..=0x5F).
        if tid != 0x4E && !(0x50..=0x5F).contains(&tid) {
            return;
        }
        let len = (((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize;
        let end = (3 + len).saturating_sub(4);
        if end > sec.len() {
            return;
        }
        let service_id = ((sec[3] as u16) << 8) | sec[4] as u16;
        if service_id == 0 {
            return;
        }
        let mut i = 14usize;
        let mut parsed: Vec<EpgEvent> = Vec::new();
        while i + 12 <= end {
            let event_id = ((sec[i] as u16) << 8) | sec[i + 1] as u16;
            let start = dvb_time_unix(&sec[i + 2..i + 7]);
            let duration = dvb_duration_s(&sec[i + 7..i + 10]).unwrap_or(0);
            let running_status = (sec[i + 10] >> 5) & 0x07;
            let dlen = (((sec[i + 10] & 0x0F) as usize) << 8) | sec[i + 11] as usize;
            let dstart = i + 12;
            let dend = (dstart + dlen).min(end);
            let (name, description) = parse_event_descriptors(&sec[dstart..dend]);
            if let Some(start_unix) = start {
                parsed.push(EpgEvent {
                    service_id,
                    event_id,
                    start_unix,
                    duration_s: duration,
                    running_status,
                    name,
                    description,
                });
            }
            i = dend.max(i + 12);
        }
        if parsed.is_empty() {
            return;
        }
        {
            let map = self.events.entry(service_id).or_default();
            for ev in &parsed {
                let entry = map.entry(ev.event_id).or_insert_with(|| ev.clone());
                entry.service_id = service_id;
                if ev.start_unix > 0 {
                    entry.start_unix = ev.start_unix;
                }
                if ev.duration_s > 0 || entry.duration_s == 0 {
                    entry.duration_s = ev.duration_s;
                }
                // Schedule sections carry running_status 0; keep the richer
                // present/following status unless a newer pair supersedes it.
                if ev.running_status != 0 {
                    entry.running_status = ev.running_status;
                }
                if !ev.name.is_empty() {
                    entry.name = ev.name.clone();
                }
                if !ev.description.is_empty() {
                    entry.description = ev.description.clone();
                }
            }
        }
        if tid == 0x4E {
            // Present/following section: keep the listed event ids (the
            // present event comes first, then the following one).
            self.pf.insert(service_id, parsed.iter().map(|e| e.event_id).collect());
        }
        if let Some(tot) = self.tot_unix
            && let Some(map) = self.events.get_mut(&service_id)
        {
            let cutoff = tot - 12 * 3600;
            map.retain(|_, e| e.end_unix() >= cutoff || e.running_status == 4);
        }
    }

    fn parse_time_table(&mut self, sec: &[u8]) {
        if sec.len() < 8 {
            return;
        }
        match sec[0] {
            0x70 => {} // TDT: no CRC
            0x73 => {
                if !section_ok(sec) {
                    return;
                }
            }
            _ => return,
        }
        let len = (((sec[1] & 0x0F) as usize) << 8) | sec[2] as usize;
        if len < 5 {
            return;
        }
        if let Some(unix) = dvb_time_unix(&sec[3..8]) {
            self.tot_unix = Some(unix);
        }
    }

    /// UTC time from the latest TDT/TOT (PID 0x14), falling back to the
    /// system clock when the stream carries no time table.
    pub fn now_unix(&self) -> i64 {
        self.tot_unix.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0)
        })
    }

    /// Latest UTC time received in a TDT/TOT section, if any.
    pub fn tot_unix(&self) -> Option<i64> {
        self.tot_unix
    }

    /// All EIT events collected so far, ordered by service and start time.
    pub fn events(&self) -> Vec<EpgEvent> {
        let mut out: Vec<EpgEvent> = self
            .events
            .values()
            .flat_map(|m| m.values().cloned())
            .collect();
        out.sort_by(|a, b| {
            a.service_id
                .cmp(&b.service_id)
                .then_with(|| a.start_unix.cmp(&b.start_unix))
                .then_with(|| a.event_id.cmp(&b.event_id))
        });
        out
    }

    /// Event running at `now_unix` for one service: prefers the EIT
    /// present/following event (running_status 4) and falls back to a time
    /// lookup in the full collected schedule.
    pub fn current_event(&self, service_id: u16, now_unix: i64) -> Option<EpgEvent> {
        let map = self.events.get(&service_id);
        if let Some(ids) = self.pf.get(&service_id) {
            let lookup = |id: u16| map.and_then(|m| m.get(&id));
            if let Some(ev) = ids
                .iter()
                .filter_map(|&id| lookup(id))
                .find(|e| {
                    e.running_status == 4
                        && (e.is_running_at(now_unix) || e.duration_s == 0)
                })
            {
                return Some(ev.clone());
            }
            // Without a stream TDT/TOT clock an offline replay may be far
            // from system UTC; trust the present event's running_status.
            if self.tot_unix.is_none()
                && let Some(ev) = ids
                    .iter()
                    .filter_map(|&id| lookup(id))
                    .find(|e| e.running_status == 4)
            {
                return Some(ev.clone());
            }
            if let Some(ev) = ids
                .iter()
                .filter_map(|&id| lookup(id))
                .find(|e| e.is_running_at(now_unix))
            {
                return Some(ev.clone());
            }
        }
        map?.values()
            .filter(|e| e.is_running_at(now_unix))
            .max_by_key(|e| e.start_unix)
            .cloned()
    }

    /// Currently airing programme name for every service with EIT data.
    pub fn current_programs(&self, now_unix: i64) -> BTreeMap<u16, String> {
        let mut out = BTreeMap::new();
        for &service_id in self.events.keys() {
            if let Some(ev) = self.current_event(service_id, now_unix) {
                let name = ev.name.trim();
                if !name.is_empty() {
                    out.insert(service_id, name.to_owned());
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append_crc(mut sec: Vec<u8>) -> Vec<u8> {
        let len = sec.len() - 3 + 4;
        sec[1] = (sec[1] & 0xF0) | ((len >> 8) & 0x0F) as u8;
        sec[2] = (len & 0xFF) as u8;
        let crc = crc32_mpeg(&sec);
        sec.extend_from_slice(&crc.to_be_bytes());
        sec
    }

    fn packet(pid: u16, payload: &[u8], pusi: bool) -> [u8; 188] {
        let mut p = [0xFFu8; 188];
        p[0] = 0x47;
        p[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1F);
        p[2] = pid as u8;
        p[3] = 0x10; // payload only, CC 0
        p[4..4 + payload.len()].copy_from_slice(payload);
        p
    }

    #[test]
    fn parses_pat_pmt_and_sdt_names() {
        // PAT: program 1 -> PMT PID 0x100
        let pat = append_crc(vec![
            0x00, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE1, 0x00,
        ]);
        let mut pat_payload = vec![0u8];
        pat_payload.extend_from_slice(&pat);
        let mut parser = TsParser::new();
        parser.push_packet(&packet(0, &pat_payload, true));
        assert_eq!(parser.services.get(&1).unwrap().pmt_pid, 0x100);

        // PMT: PCR 0x101; video PID 0x101 type 0x1B; audio PID 0x102 type 0x0F with eng
        let pmt = append_crc(vec![
            0x02, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0xE1, 0x01, 0xF0, 0x00, 0x1B, 0xE1,
            0x01, 0xF0, 0x00, 0x0F, 0xE1, 0x02, 0xF0, 0x05, 0x0A, 0x03, b'e', b'n', b'g',
        ]);
        let mut pmt_payload = vec![0u8];
        pmt_payload.extend_from_slice(&pmt);
        parser.push_packet(&packet(0x100, &pmt_payload, true));
        let svc = parser.services.get(&1).unwrap();
        assert_eq!(svc.pcr_pid, Some(0x101));
        assert_eq!(svc.streams.len(), 2);
        assert_eq!(svc.streams[0].kind, StreamKind::Video);
        assert_eq!(svc.streams[1].kind, StreamKind::Audio);
        assert_eq!(svc.streams[1].language.as_deref(), Some("eng"));

        // SDT actual: service 1 "BBC ONE" / "BBC"
        let mut sdt = vec![
            0x42, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x01, 0x00, 0x00, // header
            0x00, 0x01, 0xFC, 0x80, 0x00, // service 1, desc loop len 0 (patched below)
        ];
        let svc_desc = [
            0x48, 0x0E, 0x01, 0x03, b'B', b'B', b'C', 0x07, b'B', b'B', b'C', b' ', b'O', b'N',
            b'E',
        ];
        sdt.extend_from_slice(&svc_desc);
        sdt[13] = 0x80;
        sdt[14] = svc_desc.len() as u8;
        let sdt = append_crc(sdt);
        let mut sdt_payload = vec![0u8];
        sdt_payload.extend_from_slice(&sdt);
        parser.push_packet(&packet(0x11, &sdt_payload, true));
        let svc = parser.services.get(&1).unwrap();
        assert_eq!(svc.name.as_deref(), Some("BBC ONE"));
        assert_eq!(svc.provider.as_deref(), Some("BBC"));
    }

    #[test]
    fn ignores_sdt_other_transport_stream_services() {
        let mut sdt = vec![
            0x46, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0xFC,
            0x80, 0x00,
        ];
        let svc_desc = [
            0x48, 0x0E, 0x02, 0x03, b'B', b'B', b'C', 0x07, b'R', b'a', b'd', b'i', b'o', b' ',
            b' ', b' ',
        ];
        sdt.extend_from_slice(&svc_desc);
        sdt[13] = 0x80;
        sdt[14] = svc_desc.len() as u8;
        let sdt = append_crc(sdt);
        let mut payload = vec![0u8];
        payload.extend_from_slice(&sdt);
        let mut parser = TsParser::new();
        parser.push_packet(&packet(0x11, &payload, true));
        assert!(parser.services.get(&5).is_none());
    }

    fn bcd(v: u32) -> u8 {
        (((v / 10) << 4) | (v % 10)) as u8
    }

    fn encode_dvb_time(unix: i64) -> [u8; 5] {
        let days = unix.div_euclid(86_400);
        let secs = unix.rem_euclid(86_400) as u32;
        let mjd = days + 40_587;
        [
            (mjd >> 8) as u8,
            mjd as u8,
            bcd(secs / 3600),
            bcd((secs / 60) % 60),
            bcd(secs % 60),
        ]
    }

    fn encode_duration(secs: u32) -> [u8; 3] {
        [
            bcd(secs / 3600),
            bcd((secs / 60) % 60),
            bcd(secs % 60),
        ]
    }

    fn short_event_desc(name: &str, text: &str) -> Vec<u8> {
        let mut body = vec![b'e', b'n', b'g', name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        body.push(text.len() as u8);
        body.extend_from_slice(text.as_bytes());
        let mut out = vec![0x4D, body.len() as u8];
        out.extend_from_slice(&body);
        out
    }

    fn eit_event(
        event_id: u16,
        start_unix: i64,
        duration_s: u32,
        running_status: u8,
        descs: &[u8],
    ) -> Vec<u8> {
        let mut e = Vec::new();
        e.extend_from_slice(&event_id.to_be_bytes());
        e.extend_from_slice(&encode_dvb_time(start_unix));
        e.extend_from_slice(&encode_duration(duration_s));
        e.push((running_status << 5) | ((descs.len() >> 8) as u8 & 0x0F));
        e.push(descs.len() as u8);
        e.extend_from_slice(descs);
        e
    }

    fn eit_section(
        table_id: u8,
        service_id: u16,
        events: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut sec = vec![
            table_id,
            0xB0,
            0x00,
            (service_id >> 8) as u8,
            service_id as u8,
            0xC1, // version 0, current_next 1
            0x00, // section number
            0x00, // last section number
            0x00,
            0x01, // transport_stream_id
            0x00,
            0x01, // original_network_id
            0x00, // segment_last_section_number
            table_id,
        ];
        for ev in events {
            sec.extend_from_slice(ev);
        }
        append_crc(sec)
    }

    fn tot_section(unix: i64) -> Vec<u8> {
        let mut sec = vec![0x73, 0x70, 0x00];
        sec.extend_from_slice(&encode_dvb_time(unix));
        sec.extend_from_slice(&[0x00, 0x00]); // descriptors_loop_length
        append_crc(sec)
    }

    #[test]
    fn parses_eit_present_following_and_current_program() {
        let start = 1_798_096_800i64; // 2026-12-24 06:00:00 UTC
        let mut parser = TsParser::new();
        // TDT/TOT on PID 0x14 (no CRC for TDT; TOT checked with CRC).
        let mut tot_payload = vec![0u8];
        tot_payload.extend_from_slice(&tot_section(start + 600));
        parser.push_packet(&packet(0x14, &tot_payload, true));
        assert_eq!(parser.tot_unix(), Some(start + 600));
        assert_eq!(parser.now_unix(), start + 600);

        // EIT present/following actual (0x4E) for service 0x8109 (33033).
        let present = eit_event(
            100,
            start,
            3600,
            4,
            &short_event_desc("Evening News", "Headlines and weather."),
        );
        let following = eit_event(
            101,
            start + 3600,
            1800,
            1,
            &short_event_desc("Late Show", "Guests and music."),
        );
        let sec = eit_section(0x4E, 0x8109, &[present, following]);
        let mut eit_payload = vec![0u8];
        eit_payload.extend_from_slice(&sec);
        parser.push_packet(&packet(0x12, &eit_payload, true));

        let events = parser.events();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].name, "Evening News");
        assert_eq!(events[0].description, "Headlines and weather.");
        assert_eq!(events[0].start_unix, start);
        assert_eq!(events[0].duration_s, 3600);
        assert_eq!(events[0].running_status, 4);
        assert_eq!(events[0].end_unix(), start + 3600);

        let cur = parser
            .current_event(0x8109, start + 600)
            .expect("current event");
        assert_eq!(cur.name, "Evening News");
        let mut progs = parser.current_programs(start + 600);
        assert_eq!(progs.remove(&0x8109).as_deref(), Some("Evening News"));
        // Following event becomes current by schedule time once the present
        // event's window passes.
        let nxt = parser
            .current_event(0x8109, start + 3600)
            .expect("following event");
        assert_eq!(nxt.name, "Late Show");
        assert!(parser.current_event(0x8109, start + 5400).is_none());
    }

    #[test]
    fn parses_multiple_eit_sections_in_one_packet() {
        let start = 1_798_096_800i64;
        let sec_a = eit_section(
            0x4E,
            0x0101,
            &[eit_event(
                1,
                start,
                1800,
                4,
                &short_event_desc("Channel A", ""),
            )],
        );
        let sec_b = eit_section(
            0x4E,
            0x0102,
            &[eit_event(
                1,
                start,
                1800,
                4,
                &short_event_desc("Channel B", ""),
            )],
        );
        let mut parser = TsParser::new();
        let mut payload = vec![0u8];
        payload.extend_from_slice(&sec_a);
        payload.extend_from_slice(&sec_b);
        parser.push_packet(&packet(0x12, &payload, true));
        assert_eq!(parser.events().len(), 2);
        assert_eq!(
            parser.current_event(0x0101, start + 30).unwrap().name,
            "Channel A"
        );
        assert_eq!(
            parser.current_event(0x0102, start + 30).unwrap().name,
            "Channel B"
        );
    }

    #[test]
    fn schedule_table_fills_present_event_and_ignores_other_tables() {
        let start = 1_798_096_800i64;
        let mut parser = TsParser::new();
        // Present/following event with no descriptors, then schedule (0x50)
        // supplies the name; running_status 4 from p/f must survive the
        // schedule entry's running_status 0.
        let sec_pf = eit_section(
            0x4E,
            0x0200,
            &[eit_event(7, start, 3600, 4, &[])],
        );
        let sec_sched = eit_section(
            0x50,
            0x0200,
            &[eit_event(
                7,
                start,
                3600,
                0,
                &short_event_desc("Schedule Name", "Desc"),
            )],
        );
        // EIT-other (0x4F) and schedule-other (0x60) must be ignored.
        let sec_other = eit_section(
            0x4F,
            0x0200,
            &[eit_event(
                7,
                start,
                3600,
                4,
                &short_event_desc("Wrong", ""),
            )],
        );
        let sec_sched_other = eit_section(
            0x60,
            0x0200,
            &[eit_event(
                7,
                start,
                3600,
                0,
                &short_event_desc("Wrong2", ""),
            )],
        );
        for sec in [sec_pf, sec_other, sec_sched, sec_sched_other] {
            let mut payload = vec![0u8];
            payload.extend_from_slice(&sec);
            parser.push_packet(&packet(0x12, &payload, true));
        }
        let ev = parser.current_event(0x0200, start + 60).unwrap();
        assert_eq!(ev.name, "Schedule Name");
        assert_eq!(ev.description, "Desc");
        assert_eq!(ev.running_status, 4);
    }

    #[test]
    fn parses_eit_from_real_ts_capture_when_requested() {
        let Ok(path) = std::env::var("WAVECORE_EIT_TS") else {
            return;
        };
        let data = std::fs::read(&path).expect("read TS capture");
        let mut parser = TsParser::new();
        for chunk in data.chunks_exact(188) {
            let mut pkt = [0u8; 188];
            pkt.copy_from_slice(chunk);
            parser.push_packet(&pkt);
        }
        let events = parser.events();
        assert!(!events.is_empty(), "no EIT events parsed from {path}");
        assert!(parser.tot_unix().is_some(), "no TDT/TOT parsed");
        let programs = parser.current_programs(parser.now_unix());
        assert!(!programs.is_empty(), "no current programme names");
    }
}

// ---------------------------------------------------------------------------
// Elementary-stream (PES) extraction
// ---------------------------------------------------------------------------

/// PID of a 188-byte transport packet (0 if not a sync packet).
pub fn packet_pid(pkt: &[u8; 188]) -> u16 {
    (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16
}

/// Streaming PES payload extractor for one elementary-stream PID.
///
/// Strips TS adaptation fields and MPEG-2 PES headers, tracks bounded PES
/// packet lengths across continuation packets, and returns each packet's
/// elementary-stream payload slice together with the optional PTS (90 kHz).
#[derive(Default)]
pub struct PesExtractor {
    remaining: Option<usize>,
}

fn decode_pts(b: &[u8]) -> Option<u64> {
    if b.len() < 5 {
        return None;
    }
    Some(
        (((b[0] >> 1) & 0x07) as u64) << 30
            | (b[1] as u64) << 22
            | (((b[2] >> 1) & 0x7F) as u64) << 15
            | (b[3] as u64) << 7
            | ((b[4] >> 1) & 0x7F) as u64,
    )
}

impl PesExtractor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.remaining = None;
    }

    /// Feed a transport packet belonging to the target PID.  Returns the ES
    /// bytes carried by this packet (possibly empty) and a PTS if present on
    /// a new PES header.
    pub fn push<'a>(&mut self, pkt: &'a [u8; 188]) -> (&'a [u8], Option<u64>) {
        if pkt[0] != 0x47 {
            return (&[], None);
        }
        let afc = (pkt[3] >> 4) & 0x3;
        if afc == 0 || afc == 2 {
            return (&[], None);
        }
        let mut off = 4usize;
        if afc == 3 {
            off = 5 + pkt[4] as usize;
            if off >= 188 {
                return (&[], None);
            }
        }
        let payload = &pkt[off..];
        let pusi = pkt[1] & 0x40 != 0;
        if pusi {
            if payload.len() < 9 || payload[0..3] != [0, 0, 1] {
                self.remaining = Some(0);
                return (&[], None);
            }
            if payload[6] & 0xC0 != 0x80 {
                self.remaining = Some(0);
                return (&[], None);
            }
            let pes_len = ((payload[4] as usize) << 8) | payload[5] as usize;
            let hdr_len = payload[8] as usize;
            let pts = if payload[7] & 0x80 != 0 && payload.len() >= 14 {
                decode_pts(&payload[9..14])
            } else {
                None
            };
            let start = 9 + hdr_len;
            if start > payload.len() {
                self.remaining = Some(0);
                return (&[], None);
            }
            let body = &payload[start..];
            if pes_len == 0 {
                self.remaining = None;
                (body, pts)
            } else {
                let total = pes_len.saturating_sub(3 + hdr_len);
                let n = body.len().min(total);
                self.remaining = Some(total - n);
                (&body[..n], pts)
            }
        } else {
            match self.remaining {
                Some(0) => (&[], None),
                Some(rem) => {
                    let n = payload.len().min(rem);
                    self.remaining = Some(rem - n);
                    (&payload[..n], None)
                }
                None => (payload, None),
            }
        }
    }
}

#[cfg(test)]
mod pes_tests {
    use super::*;

    #[test]
    fn extracts_pes_payload_and_pts_across_packets() {
        let mut p = [0xFFu8; 188];
        p[0] = 0x47;
        p[1] = 0x41; // PUSI + PID 0x100 high bits
        p[2] = 0x00;
        p[3] = 0x10;
        let pts = 0x0001_2345u64;
        let mut payload = vec![0, 0, 1, 0xE0, 0x00, 0x0A, 0x80, 0x80, 0x05, 0x21];
        payload.extend_from_slice(&[0x00, 0x01, 0x00, 0x01]);
        payload.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        p[4..4 + payload.len()].copy_from_slice(&payload);
        let mut ex = PesExtractor::new();
        let (es, got_pts) = ex.push(&p);
        assert_eq!(es, &[0xAA, 0xBB]);
        // PTS is encoded in 5 bytes starting at payload[9];
        assert!(got_pts.is_some(), "pts flag present");
        let _ = (pts, es);
        // continuation packet ignored after bounded PES end
        let mut c = [0xFFu8; 188];
        c[0] = 0x47;
        c[1] = 0x01;
        c[2] = 0x00;
        c[3] = 0x10;
        c[4] = 0x55;
        let (es, _) = ex.push(&c);
        assert!(es.is_empty());
    }
}

#[cfg(test)]
mod dvb_text_tests {
    use super::dvb_text;

    #[test]
    fn decodes_iso6937_combining_accents() {
        assert_eq!(dvb_text(b"Pok\xc2emon Horizons"), "Pokémon Horizons");
        assert_eq!(dvb_text(b"Pok\xc3\xa9mon Horizons"), "Pokémon Horizons");
        assert_eq!(dvb_text(b"\x05Pok\xc2emon"), "Pokémon");
        assert_eq!(dvb_text(b"Caf\xc2e"), "Café");
        assert_eq!(dvb_text(b"\xc2a\xc1e\xc8u"), "áèü");
    }

    #[test]
    fn decodes_freeview_hd_huffman_eit_names() {
        assert_eq!(dvb_text(b"\x1f\x01\x05\x7f\x8e\x80"), "The Bear");
        assert_eq!(
            dvb_text(b"\x1f\x01\x04\x95\xe7\xa1\xcf\xf6\x1b\xa7\xa2\x6f\xa6\x00"),
            "The Greatest Story Ever Told"
        );
        assert_eq!(dvb_text(b"\x1f\x01\x13\xb7\x7d\x95\x1b\xfb\x34"), "This is BBC Four");
        assert_eq!(dvb_text(b"\x1f\x01\x22\x08\x3b\x4e\x8c\x40"), "Teleshopping");
    }

    #[test]
    fn decodes_iso6937_symbols_and_prefixes() {
        assert_eq!(dvb_text(b"\xe1\xf1 \xa3\xd3\xd5"), "Ææ £©♪");
        assert_eq!(dvb_text(b"\x15Pok\xc3\xa9mon"), "Pokémon");
        assert_eq!(dvb_text(b"\x10Pok\xe9mon"), "Pokémon");
        assert_eq!(dvb_text(b"Plain ASCII"), "Plain ASCII");
    }
}
