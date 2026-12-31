//! AX.25 v2 frame parsing, validation and display.

use std::fmt;

use crate::crc::crc16_x25;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Address {
    /// Callsign with trailing spaces removed, upper-case.
    pub call: String,
    pub ssid: u8,
    /// Extension bit: true for the final address in the field.
    pub last: bool,
    /// Command/response bit for source/dest, "has been repeated" for digis.
    pub c_bit: bool,
}

impl Address {
    pub fn encoded_len() -> usize {
        7
    }

    /// Textual form used in TNC monitors (`N0CALL-7`).
    pub fn display(&self) -> String {
        if self.ssid == 0 {
            self.call.clone()
        } else {
            format!("{}-{}", self.call, self.ssid)
        }
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    Information,
    Supervisory,
    Unnumbered,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ax25Frame {
    pub dest: Address,
    pub src: Address,
    pub digipeaters: Vec<Address>,
    /// Control field, first byte only.  AX.25 v2 uses a single control byte.
    pub control: u8,
    pub pid: Option<u8>,
    pub info: Vec<u8>,
    /// Frame bytes without the FCS.
    pub raw: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ax25Error {
    TooShort,
    BadAddressChar(u8),
    BadReservedBits,
    BadExtension,
    TooManyAddresses,
    MissingSource,
    BadControl,
    MissingPid,
    InfoTooLong,
}

impl fmt::Display for Ax25Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ax25Error::TooShort => write!(f, "frame too short"),
            Ax25Error::BadAddressChar(b) => write!(f, "invalid address character 0x{b:02X}"),
            Ax25Error::BadReservedBits => write!(f, "address reserved bits not set"),
            Ax25Error::BadExtension => write!(f, "malformed address extension bits"),
            Ax25Error::TooManyAddresses => write!(f, "more than 10 addresses"),
            Ax25Error::MissingSource => write!(f, "missing source address"),
            Ax25Error::BadControl => write!(f, "unsupported control field"),
            Ax25Error::MissingPid => write!(f, "missing PID field"),
            Ax25Error::InfoTooLong => write!(f, "information field too long"),
        }
    }
}

impl std::error::Error for Ax25Error {}

/// Decode one 7-byte AX.25 address.
pub fn parse_address(b: &[u8; 7]) -> Result<Address, Ax25Error> {
    let mut call = String::with_capacity(6);
    let mut seen_space = false;
    for &raw in &b[..6] {
        if raw & 1 != 0 {
            return Err(Ax25Error::BadAddressChar(raw));
        }
        let c = raw >> 1;
        let c = match c {
            b'A'..=b'Z' | b'0'..=b'9' => {
                if seen_space {
                    return Err(Ax25Error::BadAddressChar(raw));
                }
                c
            }
            b' ' => {
                seen_space = true;
                c
            }
            // Be liberal about lower case; normalize it.  Some implementations
            // and hand-built frames use it.
            b'a'..=b'z' => {
                if seen_space {
                    return Err(Ax25Error::BadAddressChar(raw));
                }
                c.to_ascii_uppercase()
            }
            _ => return Err(Ax25Error::BadAddressChar(raw)),
        };
        call.push(c as char);
    }
    let call = call.trim_end().to_string();
    if call.is_empty() {
        return Err(Ax25Error::BadAddressChar(b[0]));
    }
    // Bits 5 and 6 of the SSID octet are "reserved, set to 1" in AX.25,
    // but real off-air traffic (older TNCs, e.g. K6TZ and N6EX>UIDIGI frames
    // on the WA8LMF CD) sometimes clears them, and Dire Wolf accepts those
    // frames.  The general parser is therefore liberal here; repaired frames
    // still require the canonical 0x60 bits in `is_plausible_corrected`.
    let ssid_byte = b[6];
    Ok(Address {
        call,
        ssid: (ssid_byte >> 1) & 0x0F,
        last: ssid_byte & 0x01 != 0,
        c_bit: ssid_byte & 0x80 != 0,
    })
}

/// Parse the leading address field of an AX.25 frame.
///
/// Returns the addresses in frame order (destination first) and the number of
/// bytes they occupied.  Unlike [`Ax25Frame::parse`] this does not interpret
/// the control field, so it works for frames using the modulo-128 extended
/// control format as well.
pub fn parse_address_field(bytes: &[u8]) -> Result<(Vec<Address>, usize), Ax25Error> {
    let mut addrs = Vec::with_capacity(10);
    let mut offset = 0usize;
    loop {
        if offset + 7 > bytes.len() {
            return Err(Ax25Error::TooShort);
        }
        let mut a = [0u8; 7];
        a.copy_from_slice(&bytes[offset..offset + 7]);
        let addr = parse_address(&a)?;
        offset += 7;
        let last = addr.last;
        addrs.push(addr);
        if last {
            break;
        }
        if addrs.len() >= 10 {
            return Err(Ax25Error::TooManyAddresses);
        }
    }
    if addrs.len() < 2 {
        return Err(Ax25Error::MissingSource);
    }
    Ok((addrs, offset))
}

/// Validate the optional NMEA 0183 checksum of an information field.
///
/// Returns `None` when the payload is not an NMEA sentence (no leading `$` or
/// no `*` checksum delimiter), and `Some(ok)` when it is.  NMEA senders
/// always compute this checksum, so a repaired frame that breaks it is a
/// false repair even when every changed bit is printable.
fn nmea_checksum(info: &[u8]) -> Option<bool> {
    if info.first() != Some(&b'$') {
        return None;
    }
    if info.contains(&b'*') {
        return nmea_checksum_strict(info);
    }
    // NMEA 0183 requires a checksum.  A comma-separated `$...` payload
    // without one is a truncated sentence, not a real frame.  Other
    // dollar-prefixed APRS formats (e.g. `$ULTW` weather) have no commas and
    // are left alone.
    if info.len() >= 12 && info.contains(&b',') {
        Some(false)
    } else {
        None
    }
}

/// Check an explicit NMEA 0183 `*HH` checksum, without requiring one.
///
/// `None` when the payload is not a dollar-prefixed sentence or has no `*`
/// delimiter; `Some(false)` when the checksum field is malformed or does not
/// match the text.  This is payload-level evidence that can reject a
/// CRC-valid false positive without demanding that a checksum be present.
fn nmea_checksum_strict(info: &[u8]) -> Option<bool> {
    if info.first() != Some(&b'$') {
        return None;
    }
    let star = info.iter().position(|&b| b == b'*')?;
    let (Some(&hi_b), Some(&lo_b)) = (info.get(star + 1), info.get(star + 2)) else {
        return Some(false);
    };
    let (Some(hi), Some(lo)) = (hex_digit(hi_b), hex_digit(lo_b)) else {
        return Some(false);
    };
    let mut sum = 0u8;
    for &b in &info[1..star] {
        sum ^= b;
    }
    Some(sum == (hi << 4) | lo)
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

/// NMEA 0183 data fields use a restricted character set: alphanumerics,
/// comma, period, hyphen and space.  The XOR checksum cannot catch a repair
/// that swaps one invalid character for another with the same XOR delta
/// (e.g. "040332" -> "0<0332" together with "836" -> "83>"), so check the
/// alphabet as well.
fn nmea_data_chars_ok(info: &[u8]) -> bool {
    if info.first() != Some(&b'$') {
        return true;
    }
    let Some(end) = info.iter().position(|&b| b == b'*') else {
        // No checksum delimiter: this is an APRS-proprietary dollar format
        // (e.g. $ULTW), not a standard NMEA sentence with a data field.
        return true;
    };
    info[1..end]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b',' | b'.' | b'-' | b' '))
}

impl Ax25Frame {
    /// Parse a frame whose CRC has already been verified.  `bytes` excludes
    /// the two FCS octets.
    pub fn parse(bytes: &[u8]) -> Result<Self, Ax25Error> {
        if bytes.len() < 15 {
            return Err(Ax25Error::TooShort);
        }

        let mut offset = 0usize;
        let mut addrs: Vec<Address> = Vec::with_capacity(10);
        loop {
            if offset + 7 > bytes.len() {
                return Err(Ax25Error::TooShort);
            }
            let mut a = [0u8; 7];
            a.copy_from_slice(&bytes[offset..offset + 7]);
            let addr = parse_address(&a)?;
            offset += 7;
            let last = addr.last;
            addrs.push(addr);
            if last {
                break;
            }
            if addrs.len() >= 10 {
                return Err(Ax25Error::TooManyAddresses);
            }
        }

        if addrs.len() < 2 {
            return Err(Ax25Error::MissingSource);
        }
        if offset >= bytes.len() {
            return Err(Ax25Error::TooShort);
        }

        let control = bytes[offset];
        offset += 1;

        // Reject the two reserved control encodings.
        if control & 0x03 == 0x02 {
            return Err(Ax25Error::BadControl);
        }

        let kind = if control & 0x01 == 0 {
            FrameKind::Information
        } else if control & 0x03 == 0x01 {
            FrameKind::Supervisory
        } else {
            FrameKind::Unnumbered
        };

        // PID is present for I frames and UI frames.  UI is control 0x03
        // ignoring the poll/final bit.
        let needs_pid = match kind {
            FrameKind::Information => true,
            FrameKind::Unnumbered => (control & 0xEF) == 0x03,
            FrameKind::Supervisory => false,
        };

        let pid = if needs_pid {
            if offset >= bytes.len() {
                return Err(Ax25Error::MissingPid);
            }
            let p = bytes[offset];
            offset += 1;
            Some(p)
        } else {
            None
        };

        let info = bytes[offset..].to_vec();
        if info.len() > 2048 {
            return Err(Ax25Error::InfoTooLong);
        }

        let mut digipeaters = Vec::new();
        if addrs.len() > 2 {
            digipeaters.extend(addrs.drain(2..));
        }
        let src = addrs.pop().ok_or(Ax25Error::MissingSource)?;
        let dest = addrs.pop().ok_or(Ax25Error::MissingSource)?;

        Ok(Ax25Frame {
            dest,
            src,
            digipeaters,
            control,
            pid,
            info,
            raw: bytes.to_vec(),
        })
    }

    pub fn kind(&self) -> FrameKind {
        if self.control & 0x01 == 0 {
            FrameKind::Information
        } else if self.control & 0x03 == 0x01 {
            FrameKind::Supervisory
        } else {
            FrameKind::Unnumbered
        }
    }

    pub fn is_ui(&self) -> bool {
        self.kind() == FrameKind::Unnumbered && (self.control & 0xEF) == 0x03
    }

    /// Strict structural validation used to gate CRC-aided error correction.
    ///
    /// A random 20-byte string passes the 16-bit CRC with probability 1/65536,
    /// but the combined probability of also having a legal address field,
    /// legal control/PID pair and plausible information bytes is tiny.  This
    /// deliberately accepts real AX.25 (including binary payloads) while
    /// rejecting the sort of garbage that a blind bit-flip search could
    /// otherwise manufacture.
    pub fn is_plausible_corrected(&self) -> bool {
        // Reserved bits in every SSID octet must be 1 (bits 5 and 6).
        // Also require that the address characters look like real AX.25
        // callsigns: upper case letters/digits, space padding only at the
        // end, and a source that matches the usual amateur callsign shape.
        // Random bit errors frequently violate these.
        let naddr = 2 + self.digipeaters.len();
        for i in 0..naddr {
            let off = i * 7;
            if self.raw.len() < off + 7 {
                return false;
            }
            if self.raw[off + 6] & 0x60 != 0x60 {
                return false;
            }
            let mut seen_space = false;
            for k in 0..6 {
                let c = self.raw[off + k] >> 1;
                match c {
                    b'A'..=b'Z' | b'0'..=b'9' => {
                        if seen_space {
                            return false; // space inside a callsign
                        }
                    }
                    b' ' => seen_space = true,
                    _ => return false,
                }
            }
        }
        if !looks_like_amateur_call(&self.src.call) {
            return false;
        }

        match self.kind() {
            FrameKind::Information => {
                // I frames carry a PID.  For a *repair*, also require a
                // plausible payload: a header-only correction that flips an
                // address-extension bit can turn a UI frame into an I frame
                // and reinterpret the information field as binary garbage
                // (a real Track 1 false repair looked like this).
                self.pid.is_some() && self.info_plausible()
            }
            FrameKind::Supervisory => {
                // S frames have no PID and no information field.
                self.pid.is_none() && self.info.is_empty()
            }
            FrameKind::Unnumbered => {
                if self.is_ui() {
                    // UI: require a PID; allow binary payloads but insist that
                    // the payload is not obviously random-looking text.
                    if self.pid.is_none() {
                        return false;
                    }
                    self.info_plausible()
                } else {
                    self.info.is_empty()
                }
            }
        }
    }

    /// True when the information field is an NMEA 0183 sentence whose
    /// explicit `*HH` checksum validates.  Used as independent evidence when
    /// confirming a repaired frame.
    pub fn has_valid_nmea_checksum(&self) -> bool {
        nmea_checksum_strict(&self.info) == Some(true) && nmea_data_chars_ok(&self.info)
    }

    /// Heuristic plausibility for a UI payload.  APRS payloads are printable
    /// ASCII plus a few control bytes; binary UI traffic exists but is rare on
    /// the VHF packet channels this decoder targets.
    fn info_plausible(&self) -> bool {
        if self.info.is_empty() {
            // Empty UI frames are legal but unusual; still allow them when
            // the header is otherwise perfect.
            return true;
        }
        // An NMEA 0183 sentence carries its own checksum.  A repaired frame
        // whose sentence checksum does not match is a CRC-aided false repair:
        // the true frame cannot have had a bad checksum (NMEA senders compute
        // it).  This catches repairs that only changed printable characters,
        // which the byte-class test below cannot see.
        if nmea_checksum(&self.info) == Some(false) {
            return false;
        }
        if !nmea_data_chars_ok(&self.info) {
            return false;
        }
        // APRS position, weather and status reports are text.  A binary byte
        // inside one of these data types means the repair changed a printable
        // character into an implausible one (the frame CRC cannot tell).
        // Mic-E (`'`, `` ` ``) and other binary encodings are not affected.
        if matches!(self.info[0], b'!' | b'=' | b'@' | b'/' | b';' | b'>')
            && self
                .info
                .iter()
                .any(|&b| !matches!(b, 0x20..=0x7E | b'\r' | b'\n' | b'\t'))
        {
            return false;
        }
        let mut printable = 0usize;
        for &b in &self.info {
            match b {
                0x20..=0x7E | b'\r' | b'\n' | b'\t' => printable += 1,
                // Mic-E and other APRS encodings use control bytes.
                _ => {}
            }
        }
        // At least 80% printable, and the payload must have some text.
        if printable * 5 < self.info.len() * 4 || printable == 0 {
            return false;
        }
        // A payload that is overwhelmingly printable text must also start
        // with a printable byte: APRS data-type identifiers are ASCII.  A
        // repaired frame with a non-printable first byte is a CRC collision
        // that flipped the data-type byte while leaving the text intact
        // (e.g. '!' -> 0xA1 on Track 2).
        matches!(self.info[0], 0x20..=0x7E | b'\r' | b'\n' | b'\t')
    }

    /// APRS-style monitor representation:
    /// `SRC>DEST,DIGI1*,DIGI2:info`
    pub fn to_monitor_string(&self) -> String {
        let mut s = String::new();
        s.push_str(&self.src.display());
        s.push('>');
        s.push_str(&self.dest.display());
        // Following AX.25/APRS convention (and Dire Wolf), the asterisk marks
        // only the last digipeater that repeated the frame, even if an
        // earlier address also has its H bit set.
        let repeated = self.digipeaters.iter().rposition(|d| d.c_bit);
        for (i, d) in self.digipeaters.iter().enumerate() {
            s.push(',');
            s.push_str(&d.display());
            if Some(i) == repeated {
                s.push('*');
            }
        }
        s.push(':');
        for &b in &self.info {
            match b {
                0x20..=0x7E => s.push(b as char),
                _ => s.push_str(&format!("<0x{b:02x}>")),
            }
        }
        s
    }

    /// Raw bytes of the packet body: destination + source + control + PID +
    /// information, with the digipeater address field removed.
    pub fn body_bytes(&self) -> Vec<u8> {
        let addr_len = 14 + self.digipeaters.len() * 7;
        let mut v = Vec::with_capacity(14 + self.raw.len().saturating_sub(addr_len));
        v.extend_from_slice(&self.raw[..14.min(self.raw.len())]);
        if addr_len < self.raw.len() {
            v.extend_from_slice(&self.raw[addr_len..]);
        }
        v
    }

    /// Status of an explicit protocol checksum in the information field.
    ///
    /// Currently this recognises NMEA 0183 `$...*HH` sentences.  `None` means
    /// the payload has no such checksum; `Some(false)` means the checksum is
    /// present and wrong.  A CRC-valid frame with a wrong payload checksum is
    /// almost certainly a CRC collision rather than a transmitted frame.
    pub fn nmea_checksum_ok(&self) -> Option<bool> {
        nmea_checksum_strict(&self.info)
    }

    /// Hash of the packet body (everything except the digipeater path).
    /// Digipeated copies of the same packet share this key, which lets a
    /// repaired frame be checked against frames already decoded cleanly.
    pub fn body_key(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.dest.call.hash(&mut h);
        self.dest.ssid.hash(&mut h);
        self.src.call.hash(&mut h);
        self.src.ssid.hash(&mut h);
        self.control.hash(&mut h);
        self.pid.hash(&mut h);
        self.info.hash(&mut h);
        h.finish()
    }

    /// Key used to merge the same transmission seen by several demodulator
    /// hypotheses.  Excludes volatile header bits so that frames differing
    /// only in the digipeater "repeated" flag or poll/final bit still merge.
    pub fn dedupe_key(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.dest.call.hash(&mut h);
        self.dest.ssid.hash(&mut h);
        self.src.call.hash(&mut h);
        self.src.ssid.hash(&mut h);
        for d in &self.digipeaters {
            d.call.hash(&mut h);
            d.ssid.hash(&mut h);
        }
        (self.control & !0x10).hash(&mut h);
        self.pid.hash(&mut h);
        self.info.hash(&mut h);
        h.finish()
    }
}

/// Loose check for an amateur callsign: one or two leading alphanumeric
/// characters, one digit, then one to four letters (e.g. N6EX, WA6YLB, 4X6IZ,
/// KH6ABC).  Used only to validate repaired frames.
fn looks_like_amateur_call(call: &str) -> bool {
    let b = call.as_bytes();
    if !(3..=6).contains(&b.len()) {
        return false;
    }
    let prefix_len = if b[0].is_ascii_alphabetic() {
        let mut i = 0;
        while i < b.len().min(2) && b[i].is_ascii_alphabetic() {
            i += 1;
        }
        i
    } else if b[0].is_ascii_digit() && b.len() > 1 && b[1].is_ascii_alphabetic() {
        // Digit-leading prefixes such as 4X, 9A, 2E: digit + letter before
        // the callsign's separating digit (4X6IZ).
        2
    } else {
        return false;
    };
    if prefix_len >= b.len() || !b[prefix_len].is_ascii_digit() {
        return false;
    }
    let suffix = &b[prefix_len + 1..];
    !suffix.is_empty() && suffix.iter().all(|c| c.is_ascii_alphabetic())
}

/// Append one 7-byte AX.25 address to `out`.
pub fn push_address(out: &mut Vec<u8>, call: &str, ssid: u8, last: bool, c_bit: bool) {
    let mut chars = [b' '; 6];
    for (i, c) in call.bytes().take(6).enumerate() {
        chars[i] = c.to_ascii_uppercase();
    }
    for c in chars {
        out.push(c << 1);
    }
    let mut b = 0x60 | ((ssid & 0x0F) << 1);
    if last {
        b |= 1;
    }
    if c_bit {
        b |= 0x80;
    }
    out.push(b);
}

fn build_frame_inner(
    src: (&str, u8),
    dest: (&str, u8),
    digis: &[(&str, u8, bool)],
    control: &[u8],
    pid: Option<u8>,
    info: &[u8],
    cr: Option<bool>,
) -> Vec<u8> {
    // AX.25 command/response signalling: a command has the C bit set in the
    // destination address, a response has it in the source address.  `None`
    // leaves both clear, which is what the legacy UI builder did.
    let dest_c = cr == Some(true);
    let src_c = cr == Some(false);

    let mut out = Vec::new();
    // The destination address is never the final one: the source follows.
    push_address(&mut out, dest.0, dest.1, false, dest_c);
    push_address(&mut out, src.0, src.1, digis.is_empty(), src_c);
    for (i, (call, ssid, repeated)) in digis.iter().enumerate() {
        push_address(&mut out, call, *ssid, i + 1 == digis.len(), *repeated);
    }
    out.extend_from_slice(control);
    if let Some(pid) = pid {
        out.push(pid);
    }
    out.extend_from_slice(info);
    out
}

/// Build complete on-air frame bytes (without FCS) with an arbitrary control
/// field.  Used by the connected-mode link layer.
///
/// `command` selects the AX.25 command/response signalling: `true` sets the
/// C bit in the destination address (command), `false` sets it in the source
/// address (response).  `pid` must be supplied for I and UI frames.
#[allow(clippy::too_many_arguments)]
pub fn build_frame(
    src: (&str, u8),
    dest: (&str, u8),
    digis: &[(&str, u8, bool)],
    control: &[u8],
    pid: Option<u8>,
    info: &[u8],
    command: bool,
) -> Vec<u8> {
    build_frame_inner(src, dest, digis, control, pid, info, Some(command))
}

/// Build the on-air bytes (without FCS) for a UI frame.  Used by tests and the
/// future transmitter; also handy for fuzzing the parser.
pub fn build_ui_frame(
    src: (&str, u8),
    dest: (&str, u8),
    digis: &[(&str, u8, bool)],
    info: &[u8],
) -> Vec<u8> {
    build_frame_inner(src, dest, digis, &[0x03], Some(0xF0), info, None)
}

/// Parse a TNC2 monitor line (`SRC>DEST[,DIGI*...]:info`) into a UI AX.25
/// frame (control 0x03, PID 0xF0).  A trailing `*` marks a digipeater as
/// already repeated.
pub fn parse_tnc2(line: &str) -> Result<Ax25Frame, String> {
    let line = line.trim_end_matches(['\r', '\n']);
    let Some((header, info)) = line.split_once(':') else {
        return Err("TNC2 line needs ':' before the information field".into());
    };
    let Some((src_text, dest_path)) = header.split_once('>') else {
        return Err("TNC2 line needs 'SRC>DEST' before the path".into());
    };
    let src =
        crate::link::Callsign::parse(src_text.trim()).map_err(|e| format!("TNC2 source: {e}"))?;
    let mut parts = dest_path.split(',');
    let dest_text = parts.next().unwrap_or("").trim();
    let dest =
        crate::link::Callsign::parse(dest_text).map_err(|e| format!("TNC2 destination: {e}"))?;
    let mut digis = Vec::new();
    for entry in parts {
        let entry = entry.trim();
        if entry.is_empty() {
            return Err("empty TNC2 digipeater entry".into());
        }
        let (call_text, repeated) = match entry.strip_suffix('*') {
            Some(call) => (call.trim(), true),
            None => (entry, false),
        };
        let call = crate::link::Callsign::parse(call_text)
            .map_err(|e| format!("TNC2 digipeater {entry:?}: {e}"))?;
        digis.push((call.call, call.ssid, repeated));
    }
    let refs: Vec<(&str, u8, bool)> = digis
        .iter()
        .map(|(call, ssid, repeated)| (call.as_str(), *ssid, *repeated))
        .collect();
    let raw = build_ui_frame(
        (&src.call, src.ssid),
        (&dest.call, dest.ssid),
        &refs,
        info.as_bytes(),
    );
    Ax25Frame::parse(&raw).map_err(|e| format!("TNC2 frame: {e}"))
}

/// Append an FCS to frame bytes, producing the complete on-air frame content
/// (as seen by the HDLC layer).
pub fn with_fcs(bytes: &[u8]) -> Vec<u8> {
    let mut v = bytes.to_vec();
    let fcs = crc16_x25(bytes);
    v.push((fcs & 0xFF) as u8);
    v.push((fcs >> 8) as u8);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tnc2_monitor_lines() {
        let f = parse_tnc2("N0CALL-9>APRS,WIDE1-1*,WIDE2-1:!4903.50N/07201.75W>hi")
            .expect("TNC2 line parses");
        assert_eq!(f.src.display(), "N0CALL-9");
        assert_eq!(f.dest.call, "APRS");
        assert_eq!(f.control, 0x03);
        assert_eq!(f.pid, Some(0xF0));
        assert_eq!(f.digipeaters.len(), 2);
        assert_eq!(f.digipeaters[0].display(), "WIDE1-1");
        assert!(f.digipeaters[0].c_bit);
        assert!(!f.digipeaters[1].c_bit);
        assert_eq!(f.info, b"!4903.50N/07201.75W>hi");

        // Colons inside the information field are preserved.
        let f = parse_tnc2("W1ABC>APRS::N0CALL   :hello{1\r\n").unwrap();
        assert_eq!(f.info, b":N0CALL   :hello{1");
        assert!(f.digipeaters.is_empty());

        for bad in [
            "N0CALL>APRS",              // no information delimiter
            "N0CALL-APRS:hi",           // no '>'
            "bad call>APRS:hi",         // invalid source
            "N0CALL>APRS,WIDE1-1*,:hi", // empty digipeater
        ] {
            assert!(parse_tnc2(bad).is_err(), "{bad:?} should fail");
        }
    }

    #[test]
    fn parse_basic_ui() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">hello");
        let f = Ax25Frame::parse(&raw).unwrap();
        assert_eq!(f.src.call, "N0CALL");
        assert_eq!(f.dest.call, "APRS");
        assert_eq!(f.control, 0x03);
        assert_eq!(f.pid, Some(0xF0));
        assert_eq!(f.info, b">hello");
        assert!(f.is_ui());
        assert!(f.is_plausible_corrected());
        assert_eq!(f.to_monitor_string(), "N0CALL>APRS:>hello");
    }

    #[test]
    fn repaired_nmea_checksum_is_enforced() {
        let good = b"$GPRMC,014602,A,3347.6444,N,11805.4981,W,000.0,108.2,231105,013.4,E*64\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], good);
        assert!(Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // One printable character restored wrongly: the sentence no longer
        // matches its own checksum, so a CRC-aided repair must be rejected.
        let bad = b"$GPRMC,014602,A,3347.6444,N,11805.4981,W,000.0,108.2,231105,013.4,E*65\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert!(!Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // A non-hex checksum field is equally impossible.
        let bad = b"$GPRMC,015044,A,3409.1061,N,11807.3225,W,8.5,86.5,231105,13.5,E,A*0?\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert!(!Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // XOR-neutral corruption: "040332" -> "0<0332" and "836" -> "83>"
        // leaves the *checksum* intact (both substitutions change the XOR by
        // 0x08), but '<' and '>' are outside the NMEA character set.  This
        // was a real Track 2 false repair.
        let true_gga = b"$GPGGA,040332,3405.438,N,11801.836,W,1,06,1.1,114.2,M,-31.5,M,,*75\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], true_gga);
        assert!(Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());
        let bad = b"$GPGGA,0<0332,3405.438,N,11801.83>,W,1,06,1.1,114.2,M,-31.5,M,,*75\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert!(!Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // A truncated NMEA sentence (comma-separated, no checksum) is a
        // false repair too.
        let bad = b"$\x07PRM\x03-015344,A,340";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert!(!Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // A binary byte inside an APRS text report is a false repair, even
        // though a generic printable-ratio test would allow it.
        let bad = b"!3349.71NS11644.26W#PHG5760/PineCove R,Wn,10LNKn/A=006\xe310/org\r";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert!(!Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());
        let good = b"!3345.71NK11644.26W#PHG5760/PineCove R,Wn,10LNKn/A=006300/org\r";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], good);
        assert!(Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // The same class of error on the data-type byte itself: a repair that
        // flips the MSB of '!' leaves a payload that is still 95% printable,
        // but no APRS payload starts with 0xA1.  Track 2's WB6JAR-10 false
        // repair had exactly this shape.
        let bad = b"\xa13345.\x171NK11644.26W#PHG5760/PineCove R,Wn,10LNKn/A=006\xd310/www.rivcoraces.org\r";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert!(!Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());

        // Payloads that are not NMEA are unaffected, including other
        // dollar-prefixed APRS formats without commas.
        let mic_e = b"`._|l tv/]\"6[}";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], mic_e);
        assert!(Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());
        let ultw = b"$ULTW00000000----0000----000086A00001----0000000000000000\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], ultw);
        assert!(Ax25Frame::parse(&raw).unwrap().is_plausible_corrected());
    }

    #[test]
    fn payload_checksum_status() {
        let good = b"$GPRMC,014602,A,3347.6444,N,11805.4981,W,000.0,108.2,231105,013.4,E*64\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], good);
        assert_eq!(
            Ax25Frame::parse(&raw).unwrap().nmea_checksum_ok(),
            Some(true)
        );

        let bad = b"$GPRMC,014602,A,3347.6444,N,11805.4981,W,000.0,108.2,231105,013.4,E*65\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], bad);
        assert_eq!(
            Ax25Frame::parse(&raw).unwrap().nmea_checksum_ok(),
            Some(false)
        );

        // A dollar payload with no checksum, and a non-NMEA payload, are not
        // claims either way.
        let ultw = b"$ULTW00000000----0000----000086A00001----0000000000000000\r\n";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], ultw);
        assert_eq!(Ax25Frame::parse(&raw).unwrap().nmea_checksum_ok(), None);
        let mic_e = b"`._|l tv/]\"6[}";
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], mic_e);
        assert_eq!(Ax25Frame::parse(&raw).unwrap().nmea_checksum_ok(), None);
    }

    #[test]
    fn only_last_repeated_digi_gets_star() {
        // Stations sometimes set the H bit on every digipeater they heard.
        // The conventional display marks only the last one, as Dire Wolf does.
        let raw = build_ui_frame(
            ("K7ACS", 0),
            ("APU25N", 0),
            &[
                ("WB6WLV", 11, true),
                ("WB6JAR", 10, true),
                ("WIDE2", 0, true),
            ],
            b">status",
        );
        let f = Ax25Frame::parse(&raw).unwrap();
        assert_eq!(
            f.to_monitor_string(),
            "K7ACS>APU25N,WB6WLV-11,WB6JAR-10,WIDE2*:>status"
        );
    }

    #[test]
    fn parse_digipeaters() {
        let raw = build_ui_frame(
            ("WA6YLB", 4),
            ("APRS", 0),
            &[("N6EX", 5, true), ("WIDE1", 1, false)],
            b"test",
        );
        let f = Ax25Frame::parse(&raw).unwrap();
        assert_eq!(f.digipeaters.len(), 2);
        assert_eq!(f.digipeaters[0].display(), "N6EX-5");
        assert!(f.digipeaters[0].c_bit);
        assert_eq!(f.to_monitor_string(), "WA6YLB-4>APRS,N6EX-5*,WIDE1-1:test");
    }

    #[test]
    fn accepts_clear_ssid_reserved_bits_but_repairs_require_them() {
        // Real off-air frames (K6TZ, N6EX>UIDIGI on the WA8LMF CD) clear the
        // SSID reserved bits.  Dire Wolf decodes them; dropping them here cost
        // 7 matched Track 2 reference events.
        let mut raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x");
        raw[6] &= !0x20; // clear SSID reserved bit 5 on destination
        let f = Ax25Frame::parse(&raw).expect("clear reserved bit accepted");
        assert_eq!(f.dest.call, "APRS");
        assert!(!f.is_plausible_corrected());
        let mut raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x");
        raw[13] &= !0x40; // clear reserved bit 6 on source
        let f = Ax25Frame::parse(&raw).expect("clear reserved bit accepted");
        assert_eq!(f.src.call, "N0CALL");
        assert!(!f.is_plausible_corrected());

        // Exact frame from Track 2 (N6EX-5 > UIDIGI, destination SSID octet
        // 0x80: C bit set, reserved bits clear, SSID 0, E=0).
        let real: Vec<u8> = vec![
            0xaa, 0x92, 0x88, 0x92, 0x8e, 0x92, 0x80, 0x9c, 0x6c, 0x8a, 0xb0, 0x40, 0x40, 0x6b,
            0x03, 0xf0, 0x55, 0x49, 0x44, 0x49, 0x47, 0x49, 0x20, 0x31, 0x2e, 0x39,
        ];
        let f = Ax25Frame::parse(&real).expect("real off-air frame accepted");
        assert_eq!(f.dest.call, "UIDIGI");
        assert_eq!(f.src.call, "N6EX");
        assert_eq!(f.src.ssid, 5);
        assert_eq!(f.info, b"UIDIGI 1.9");
        assert!(!f.is_plausible_corrected());
    }

    #[test]
    fn rejects_address_embedded_spaces() {
        // Leading/embedded space in a callsign is not padding.
        let mut raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x");
        raw[0] = b' ' << 1;
        assert!(matches!(
            Ax25Frame::parse(&raw),
            Err(Ax25Error::BadAddressChar(_))
        ));
        let mut raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x");
        raw[1] = b' ' << 1; // N<space>CALL
        assert!(matches!(
            Ax25Frame::parse(&raw),
            Err(Ax25Error::BadAddressChar(_))
        ));
    }

    #[test]
    fn dedupe_key_ignores_poll_final_bit() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"same info");
        let mut polled = raw.clone();
        // UI control byte 0x03 at offset 14; set the poll/final bit.
        polled[14] |= 0x10;
        let a = Ax25Frame::parse(&raw).unwrap();
        let b = Ax25Frame::parse(&polled).unwrap();
        assert_eq!(a.control, 0x03);
        assert_eq!(b.control, 0x13);
        assert_eq!(a.dedupe_key(), b.dedupe_key());
    }

    #[test]
    fn rejects_bad_address_char() {
        let mut raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x");
        raw[0] = 0x01; // invalid: odd raw byte
        assert!(Ax25Frame::parse(&raw).is_err());
    }

    #[test]
    fn rejects_missing_pid() {
        let mut raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"x");
        // Keep only the address field and control byte.
        raw.truncate(15);
        assert_eq!(Ax25Frame::parse(&raw), Err(Ax25Error::MissingPid));
    }

    #[test]
    fn digit_leading_amateur_callsigns_are_plausible() {
        for call in ["4X6IZ", "9A1A", "2E0ABC", "4U1UN", "N6EX", "WA6YLB"] {
            let raw = build_ui_frame((call, 0), ("APRS", 0), &[], b">hello");
            let f = Ax25Frame::parse(&raw).unwrap();
            assert!(
                f.is_plausible_corrected(),
                "call {call} should be plausible"
            );
        }
        for bad in ["123ABC", "4X6", "4A2B3"] {
            let raw = build_ui_frame((bad, 0), ("APRS", 0), &[], b">hello");
            let f = Ax25Frame::parse(&raw).unwrap();
            assert!(!f.is_plausible_corrected(), "call {bad} should be rejected");
        }
    }

    #[test]
    fn fcs_roundtrip() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b"roundtrip");
        let full = with_fcs(&raw);
        assert!(crate::crc::frame_crc_ok(&full));
    }
}
