//! Legacy 72-bit WSJT message packing (JT9/JT65/JT4).
//!
//! Implements the full `packjt` message types: standard call/call/grid
//! messages, free text up to 13 characters, compound prefix/suffix callsigns
//! (including the standard DX prefix/suffix tables), CQ with numbered
//! frequency, extended -50..+49 dB reports, R-prefixed reports, RO/RRR/73,
//! and the CQ DX / single-digit CQ compatibility transforms.

const NBASE: u32 = 37 * 36 * 10 * 27 * 27 * 27;
const NGBASE: u32 = 180 * 180;
const CALL_CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
const ALPH42: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ +-./?";
const SFX: [u8; 12] = *b"P0123456789A";
const PFX: [&str; 339] = [
    "1A   ", "1S   ", "3A   ", "3B6  ", "3B8  ", "3B9  ", "3C   ", "3C0  ", "3D2  ", "3D2C ",
    "3D2R ", "3DA  ", "3V   ", "3W   ", "3X   ", "3Y   ", "3YB  ", "3YP  ", "4J   ", "4L   ",
    "4S   ", "4U1I ", "4U1U ", "4W   ", "4X   ", "5A   ", "5B   ", "5H   ", "5N   ", "5R   ",
    "5T   ", "5U   ", "5V   ", "5W   ", "5X   ", "5Z   ", "6W   ", "6Y   ", "7O   ", "7P   ",
    "7Q   ", "7X   ", "8P   ", "8Q   ", "8R   ", "9A   ", "9G   ", "9H   ", "9J   ", "9K   ",
    "9L   ", "9M2  ", "9M6  ", "9N   ", "9Q   ", "9U   ", "9V   ", "9X   ", "9Y   ", "A2   ",
    "A3   ", "A4   ", "A5   ", "A6   ", "A7   ", "A9   ", "AP   ", "BS7  ", "BV   ", "BV9  ",
    "BY   ", "C2   ", "C3   ", "C5   ", "C6   ", "C9   ", "CE   ", "CE0X ", "CE0Y ", "CE0Z ",
    "CE9  ", "CM   ", "CN   ", "CP   ", "CT   ", "CT3  ", "CU   ", "CX   ", "CY0  ", "CY9  ",
    "D2   ", "D4   ", "D6   ", "DL   ", "DU   ", "E3   ", "E4   ", "EA   ", "EA6  ", "EA8  ",
    "EA9  ", "EI   ", "EK   ", "EL   ", "EP   ", "ER   ", "ES   ", "ET   ", "EU   ", "EX   ",
    "EY   ", "EZ   ", "F    ", "FG   ", "FH   ", "FJ   ", "FK   ", "FKC  ", "FM   ", "FO   ",
    "FOA  ", "FOC  ", "FOM  ", "FP   ", "FR   ", "FRG  ", "FRJ  ", "FRT  ", "FT5W ", "FT5X ",
    "FT5Z ", "FW   ", "FY   ", "M    ", "MD   ", "MI   ", "MJ   ", "MM   ", "MU   ", "MW   ",
    "H4   ", "H40  ", "HA   ", "HB   ", "HB0  ", "HC   ", "HC8  ", "HH   ", "HI   ", "HK   ",
    "HK0  ", "HK0M ", "HL   ", "HM   ", "HP   ", "HR   ", "HS   ", "HV   ", "HZ   ", "I    ",
    "IS   ", "IS0  ", "J2   ", "J3   ", "J5   ", "J6   ", "J7   ", "J8   ", "JA   ", "JDM  ",
    "JDO  ", "JT   ", "JW   ", "JX   ", "JY   ", "K    ", "KG4  ", "KH0  ", "KH1  ", "KH2  ",
    "KH3  ", "KH4  ", "KH5  ", "KH5K ", "KH6  ", "KH7  ", "KH8  ", "KH9  ", "KL   ", "KP1  ",
    "KP2  ", "KP4  ", "KP5  ", "LA   ", "LU   ", "LX   ", "LY   ", "LZ   ", "OA   ", "OD   ",
    "OE   ", "OH   ", "OH0  ", "OJ0  ", "OK   ", "OM   ", "ON   ", "OX   ", "OY   ", "OZ   ",
    "P2   ", "P4   ", "PA   ", "PJ2  ", "PJ7  ", "PY   ", "PY0F ", "PT0S ", "PY0T ", "PZ   ",
    "R1F  ", "R1M  ", "S0   ", "S2   ", "S5   ", "S7   ", "S9   ", "SM   ", "SP   ", "ST   ",
    "SU   ", "SV   ", "SVA  ", "SV5  ", "SV9  ", "T2   ", "T30  ", "T31  ", "T32  ", "T33  ",
    "T5   ", "T7   ", "T8   ", "T9   ", "TA   ", "TF   ", "TG   ", "TI   ", "TI9  ", "TJ   ",
    "TK   ", "TL   ", "TN   ", "TR   ", "TT   ", "TU   ", "TY   ", "TZ   ", "UA   ", "UA2  ",
    "UA9  ", "UK   ", "UN   ", "UR   ", "V2   ", "V3   ", "V4   ", "V5   ", "V6   ", "V7   ",
    "V8   ", "VE   ", "VK   ", "VK0H ", "VK0M ", "VK9C ", "VK9L ", "VK9M ", "VK9N ", "VK9W ",
    "VK9X ", "VP2E ", "VP2M ", "VP2V ", "VP5  ", "VP6  ", "VP6D ", "VP8  ", "VP8G ", "VP8H ",
    "VP8O ", "VP8S ", "VP9  ", "VQ9  ", "VR   ", "VU   ", "VU4  ", "VU7  ", "XE   ", "XF4  ",
    "XT   ", "XU   ", "XW   ", "XX9  ", "XZ   ", "YA   ", "YB   ", "YI   ", "YJ   ", "YK   ",
    "YL   ", "YN   ", "YO   ", "YS   ", "YU   ", "YV   ", "YV0  ", "Z2   ", "Z3   ", "ZA   ",
    "ZB   ", "ZC4  ", "ZD7  ", "ZD8  ", "ZD9  ", "ZF   ", "ZK1N ", "ZK1S ", "ZK2  ", "ZK3  ",
    "ZL   ", "ZL7  ", "ZL8  ", "ZL9  ", "ZP   ", "ZS   ", "ZS8  ", "KC4  ", "E5   ",
];

fn cchar(index0: u32) -> u8 {
    CALL_CHARS[(index0 as usize).min(36)]
}

fn nchar(c: u8) -> u8 {
    if c.is_ascii_digit() {
        c - b'0'
    } else if c.is_ascii_uppercase() {
        c - b'A' + 10
    } else if c.is_ascii_lowercase() {
        c - b'a' + 10
    } else {
        36
    }
}

fn pad22(text: &str) -> [u8; 22] {
    let mut out = [b' '; 22];
    let mut pos = 0usize;
    let mut pending_space = false;
    for b in text.bytes() {
        if b.is_ascii_whitespace() {
            pending_space = pos > 0;
            continue;
        }
        if pending_space {
            if pos >= 22 {
                break;
            }
            out[pos] = b' ';
            pos += 1;
            pending_space = false;
        }
        if pos >= 22 {
            break;
        }
        out[pos] = b.to_ascii_uppercase();
        pos += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Callsign packing / unpacking.
// ---------------------------------------------------------------------------

fn pack_call(call12: &[u8; 12]) -> Option<u32> {
    let mut cs = [b' '; 6];
    cs.copy_from_slice(&call12[..6]);
    for b in cs.iter_mut() {
        *b = b.to_ascii_uppercase();
    }
    if &cs[0..4] == b"3DA0" {
        let mut t = [b' '; 6];
        t[0..3].copy_from_slice(b"3D0");
        t[3..5].copy_from_slice(&cs[4..6]);
        cs = t;
    }
    if cs[0] == b'3' && cs[1] == b'X' && (b'A'..=b'Z').contains(&cs[2]) {
        let mut t = [b' '; 6];
        t[0] = b'Q';
        t[1..5].copy_from_slice(&cs[2..6]);
        cs = t;
    }
    if &cs[0..3] == b"CQ " {
        let mut n = NBASE + 1;
        if cs[3].is_ascii_digit() && cs[4].is_ascii_digit() && cs[5].is_ascii_digit() {
            let nfreq = ((cs[3] - b'0') as u32) * 100
                + ((cs[4] - b'0') as u32) * 10
                + (cs[5] - b'0') as u32;
            n = NBASE + 3 + nfreq;
        }
        return Some(n);
    } else if &cs[0..4] == b"QRZ " {
        return Some(NBASE + 2);
    } else if &cs[0..3] == b"DE " {
        return Some(267_796_945);
    }

    let mut tmp = [b' '; 6];
    if cs[2].is_ascii_digit() {
        tmp = cs;
    } else if cs[1].is_ascii_digit() {
        if cs[5] != b' ' {
            return None;
        }
        tmp[1..6].copy_from_slice(&cs[0..5]);
    } else {
        return None;
    }
    for b in tmp.iter_mut() {
        *b = b.to_ascii_uppercase();
    }
    let ok1 = tmp[0].is_ascii_uppercase() || tmp[0] == b' ' || tmp[0].is_ascii_digit();
    let ok2 = tmp[1].is_ascii_uppercase() || tmp[1].is_ascii_digit();
    let ok3 = tmp[2].is_ascii_digit();
    let ok4 = tmp[3].is_ascii_uppercase() || tmp[3] == b' ';
    let ok5 = tmp[4].is_ascii_uppercase() || tmp[4] == b' ';
    let ok6 = tmp[5].is_ascii_uppercase() || tmp[5] == b' ';
    if !(ok1 && ok2 && ok3 && ok4 && ok5 && ok6) {
        return None;
    }
    let mut n = nchar(tmp[0]) as u32;
    n = 36 * n + nchar(tmp[1]) as u32;
    n = 10 * n + nchar(tmp[2]) as u32;
    n = 27 * n + (nchar(tmp[3]) as u32 - 10);
    n = 27 * n + (nchar(tmp[4]) as u32 - 10);
    n = 27 * n + (nchar(tmp[5]) as u32 - 10);
    Some(n)
}

fn unpack_call(ncall: u32) -> (String, u8, String) {
    let mut word = "......".to_string();
    let mut psfx = "    ".to_string();
    let mut iv2 = 0u8;
    let mut n = ncall;

    if n < 262_177_560 {
        let mut chars = [b'.'; 6];
        // Fortran order: char6 = mod(n,27)+11, char5, char4; char3 mod10+1; char2 mod36+1; char1 n+1.
        let i6 = n % 27;
        chars[5] = cchar(i6 + 10);
        n /= 27;
        let i5 = n % 27;
        chars[4] = cchar(i5 + 10);
        n /= 27;
        let i4 = n % 27;
        chars[3] = cchar(i4 + 10);
        n /= 27;
        let i3 = n % 10;
        chars[2] = cchar(i3);
        n /= 10;
        let i2 = n % 36;
        chars[1] = cchar(i2);
        n /= 36;
        if n <= 36 {
            chars[0] = cchar(n);
        }
        word = String::from_utf8_lossy(&chars).to_string();
        if let Some(pos) = word[..4].find(|c: char| c != ' ') {
            word = word[pos..].to_string();
        }
    } else if n < 267_796_946 {
        if (262_178_563..=264_002_071).contains(&n) {
            iv2 = 1;
            n -= 262_178_563;
            let mut p = [b' '; 4];
            p[3] = cchar(n % 37);
            n /= 37;
            p[2] = cchar(n % 37);
            n /= 37;
            p[1] = cchar(n % 37);
            n /= 37;
            p[0] = cchar(n % 37);
            psfx = String::from_utf8_lossy(&p).to_string();
        } else if (264_002_072..=265_825_580).contains(&n) {
            iv2 = 2;
            n -= 264_002_072;
            let mut p = [b' '; 4];
            p[3] = cchar(n % 37);
            n /= 37;
            p[2] = cchar(n % 37);
            n /= 37;
            p[1] = cchar(n % 37);
            n /= 37;
            p[0] = cchar(n % 37);
            psfx = String::from_utf8_lossy(&p).to_string();
        } else if (265_825_581..=267_649_089).contains(&n) {
            iv2 = 3;
            n -= 265_825_581;
            let mut p = [b' '; 4];
            p[3] = cchar(n % 37);
            n /= 37;
            p[2] = cchar(n % 37);
            n /= 37;
            p[1] = cchar(n % 37);
            n /= 37;
            p[0] = cchar(n % 37);
            psfx = String::from_utf8_lossy(&p).to_string();
        } else if (267_649_090..=267_698_374).contains(&n) {
            iv2 = 4;
            n -= 267_649_090;
            let mut p = [b' '; 3];
            p[2] = cchar(n % 37);
            n /= 37;
            p[1] = cchar(n % 37);
            n /= 37;
            p[0] = cchar(n % 37);
            psfx = format!("{} ", String::from_utf8_lossy(&p));
        } else if (267_698_375..=267_747_659).contains(&n) {
            iv2 = 5;
            n -= 267_698_375;
            let mut p = [b' '; 3];
            p[2] = cchar(n % 37);
            n /= 37;
            p[1] = cchar(n % 37);
            n /= 37;
            p[0] = cchar(n % 37);
            psfx = format!("{} ", String::from_utf8_lossy(&p));
        } else if (267_747_660..=267_796_944).contains(&n) {
            iv2 = 6;
            n -= 267_747_660;
            let mut p = [b' '; 3];
            p[2] = cchar(n % 37);
            n /= 37;
            p[1] = cchar(n % 37);
            n /= 37;
            p[0] = cchar(n % 37);
            psfx = format!("{} ", String::from_utf8_lossy(&p));
        } else if n == 267_796_945 {
            iv2 = 7;
        }
    }

    if word.starts_with("3D0") {
        word = format!("3DA0{}", &word[3..]);
    }
    if word.starts_with('Q')
        && word
            .as_bytes()
            .get(1)
            .is_some_and(|b| (b'A'..=b'Z').contains(b))
    {
        word = format!("3X{}", &word[1..]);
    }
    (word, iv2, psfx)
}

fn getpfx1(call: &mut [u8; 12]) -> (i32, u8) {
    let callsign0 = *call;
    let iz = call.iter().position(|&b| b == b' ').unwrap_or(12);
    let slash_pos = call[..iz].iter().position(|&b| b == b'/');
    let mut nv2 = 1u8;
    let mut k = 0i32;
    if let Some(sp) = slash_pos {
        let islash = sp + 1; // 1-based
        let mut c8 = [b' '; 8];
        if islash <= iz.saturating_sub(4) && iz > 0 {
            let left_len = sp;
            for i in 0..left_len.min(8) {
                c8[i] = call[i];
            }
            // call = right part (base call), blank padded to 12
            let mut new_call = [b' '; 12];
            let right = &call[sp + 1..iz];
            new_call[..right.len()].copy_from_slice(right);
            *call = new_call;
            for (idx, p) in PFX.iter().enumerate() {
                let mut p4 = [b' '; 8];
                p4[..4].copy_from_slice(&p.as_bytes()[..4]);
                if p4 == c8 {
                    k = (idx + 1) as i32;
                    nv2 = 2;
                    break;
                }
            }
        } else if iz >= 2 && islash == iz - 1 {
            let ch = call[sp + 1];
            let mut new_call = [b' '; 12];
            new_call[..sp].copy_from_slice(&call[..sp]);
            *call = new_call;
            if let Some(idx) = SFX.iter().position(|&s| s == ch) {
                k = 400 + idx as i32 + 1;
                nv2 = 3;
            }
        }
    }

    if slash_pos.is_some() && k == 0 {
        let sp = slash_pos.unwrap();
        let left = &callsign0[..sp];
        let right_start = sp + 1;
        let right_end = callsign0[right_start..]
            .iter()
            .position(|&b| b == b' ')
            .map(|p| right_start + p)
            .unwrap_or(12);
        let right = &callsign0[right_start..right_end];
        let llof = left.len();
        let lrof = right.len();
        let mut ispfx = llof > 0 && llof <= 4;
        let mut issfx = lrof > 0 && lrof <= 3;
        let invalid = !(ispfx || issfx);
        if ispfx && issfx {
            if llof < 3 {
                issfx = false;
            }
            if lrof < 3 {
                ispfx = false;
            }
            if ispfx && issfx {
                let ch = callsign0[sp - 1];
                if ch.is_ascii_digit() {
                    issfx = false;
                } else {
                    ispfx = false;
                }
            }
        }
        if invalid {
            k = -1;
        } else if ispfx {
            let mut t = [b' '; 4];
            for i in 0..llof.min(4) {
                t[i] = left[i];
            }
            let mut v = 0i32;
            for &ch in &t {
                v = 37 * v + nchar(ch) as i32;
            }
            k = v;
            nv2 = 4;
            let mut new_call = [b' '; 12];
            let right_tail = &callsign0[right_start..];
            let tail_len = right_tail.len().min(12);
            new_call[..tail_len].copy_from_slice(&right_tail[..tail_len]);
            *call = new_call;
        } else if issfx {
            let mut t = [b' '; 3];
            for i in 0..lrof.min(3) {
                t[i] = right[i];
            }
            let mut v = 0i32;
            for &ch in &t {
                v = 37 * v + nchar(ch) as i32;
            }
            k = v;
            nv2 = 5;
            let mut new_call = [b' '; 12];
            new_call[..sp].copy_from_slice(&callsign0[..sp]);
            *call = new_call;
        }
    }
    (k, nv2)
}

fn getpfx2(k0: i32, call: &mut String) {
    let mut k = k0;
    if k > 450 {
        k -= 450;
    }
    if (1..=PFX.len() as i32).contains(&k) {
        let p = PFX[(k - 1) as usize].trim_end();
        *call = format!("{}/{}", p, call);
    } else if (401..=400 + SFX.len() as i32).contains(&k) {
        let s = SFX[(k - 401) as usize] as char;
        *call = format!("{}/{}", call, s);
    }
}

// ---------------------------------------------------------------------------
// Grid locator conversion helpers.
// ---------------------------------------------------------------------------

fn grid2deg(grid0: &[u8]) -> (f64, f64) {
    let mut g = [b' '; 6];
    let n = grid0.len().min(6);
    g[..n].copy_from_slice(&grid0[..n]);
    let i5 = g[4] as i32;
    if g[4] == b' ' || i5 <= 64 || i5 >= 128 {
        g[4] = b'm';
        g[5] = b'm';
    }
    if g[0].is_ascii_lowercase() {
        g[0] = g[0].to_ascii_uppercase();
    }
    if g[1].is_ascii_lowercase() {
        g[1] = g[1].to_ascii_uppercase();
    }
    if g[4].is_ascii_uppercase() {
        g[4] = g[4].to_ascii_lowercase();
    }
    if g[5].is_ascii_uppercase() {
        g[5] = g[5].to_ascii_lowercase();
    }
    let nlong = 180 - 20 * (g[0] as i32 - b'A' as i32);
    let n20d = 2 * (g[2] as i32 - b'0' as i32);
    let xminlong = 5.0 * (g[4] as f64 - b'a' as f64 + 0.5);
    let dlong = nlong as f64 - n20d as f64 - xminlong / 60.0;
    let nlat = -90 + 10 * (g[1] as i32 - b'A' as i32) + (g[3] as i32 - b'0' as i32);
    let xminlat = 2.5 * (g[5] as f64 - b'a' as f64 + 0.5);
    let dlat = nlat as f64 + xminlat / 60.0;
    (dlong, dlat)
}

fn deg2grid(mut dlong: f64, dlat: f64) -> [u8; 6] {
    if dlong < -180.0 {
        dlong += 360.0;
    }
    if dlong > 180.0 {
        dlong -= 360.0;
    }
    let nlong = (60.0 * (180.0 - dlong) / 5.0) as i32;
    let n1 = nlong / 240;
    let n2 = (nlong - 240 * n1) / 24;
    let n3 = nlong - 240 * n1 - 24 * n2;
    let nlat = (60.0 * (dlat + 90.0) / 2.5) as i32;
    let m1 = nlat / 240;
    let m2 = (nlat - 240 * m1) / 24;
    let m3 = nlat - 240 * m1 - 24 * m2;
    let mut grid = [b' '; 6];
    grid[0] = (b'A' as i32 + n1).clamp(32, 126) as u8;
    grid[2] = (b'0' as i32 + n2).clamp(32, 126) as u8;
    grid[4] = (b'a' as i32 + n3).clamp(32, 126) as u8;
    grid[1] = (b'A' as i32 + m1).clamp(32, 126) as u8;
    grid[3] = (b'0' as i32 + m2).clamp(32, 126) as u8;
    grid[5] = (b'a' as i32 + m3).clamp(32, 126) as u8;
    grid
}

fn grid2k(grid6: &[u8; 6]) -> i32 {
    let (xlong, xlat) = grid2deg(grid6);
    let nlong = xlong.round() as i32;
    let nlat = xlat.round() as i32;
    if nlat >= 85 {
        5 * (nlong + 179) / 2 + nlat - 84
    } else {
        0
    }
}

fn k2grid(k: i32) -> [u8; 6] {
    if k <= 0 {
        return *b"      ";
    }
    let mut nlong = 2 * (((k - 1) / 5) % 90) - 179;
    if k > 450 {
        nlong += 180;
    }
    let nlat = (k - 1) % 5 + 85;
    deg2grid(nlong as f64, nlat as f64)
}

fn parse_i32(s: &[u8]) -> Option<i32> {
    let text = std::str::from_utf8(s).ok()?.trim();
    if text.is_empty() {
        return None;
    }
    // Fortran list-directed integer read accepts an optional sign.
    let text = text.strip_prefix('+').unwrap_or(text);
    text.parse::<i32>().ok()
}

fn pack_grid(grid_in: &[u8; 4]) -> (u32, bool) {
    let mut grid = *grid_in;
    if &grid == b"    " {
        return (NGBASE + 1, false);
    }
    if grid[0] == b'-' {
        if let Some(n) = parse_i32(&grid[1..3]) {
            if (1..=30).contains(&n) {
                return (NGBASE + 1 + n as u32, false);
            }
        }
    } else if grid[0] == b'R' && grid[1] == b'-' {
        if let Some(n) = parse_i32(&grid[2..4]) {
            if (1..=30).contains(&n) {
                return (NGBASE + 31 + n as u32, false);
            }
        }
    } else if &grid == b"RO  " {
        return (NGBASE + 62, false);
    } else if &grid == b"RRR " {
        return (NGBASE + 63, false);
    } else if &grid == b"73  " {
        return (NGBASE + 64, false);
    }

    // Extended reports: try the whole field, then skip the first character.
    let c1 = grid[0];
    let n = parse_i32(&grid)
        .or_else(|| parse_i32(&grid[1..4]))
        .unwrap_or(99);
    if (-50..=49).contains(&n) {
        let v = (n + 50) as u8;
        if c1 == b'R' {
            grid[0] = b'L';
            grid[1] = b'A';
        } else {
            grid[0] = b'K';
            grid[1] = b'A';
        }
        grid[2] = b'0' + v / 10;
        grid[3] = b'0' + v % 10;
    } else {
        let ok_letters = |b: u8| (b'A'..=b'R').contains(&b);
        if !ok_letters(grid[0])
            || !ok_letters(grid[1])
            || !grid[2].is_ascii_digit()
            || !grid[3].is_ascii_digit()
        {
            return (0, true);
        }
    }
    let mut g8 = [b' '; 8];
    g8[..4].copy_from_slice(&grid);
    g8[4] = b'm';
    g8[5] = b'm';
    let (dlong, dlat) = grid2deg(&g8[..6]);
    let long = dlong.trunc() as i32;
    let lat = (dlat + 90.0).trunc() as i32;
    let ng = (((long + 180) / 2) * 180 + lat) as u32;
    (ng, false)
}

fn unpack_grid(ng: u32) -> String {
    if ng < 32_400 {
        let dlat = (ng % 180) as i32 - 90;
        let dlong = (ng / 180) as i32 * 2 - 180 + 2;
        let g6 = deg2grid(dlong as f64, dlat as f64);
        let grid = String::from_utf8_lossy(&g6[..4]).to_string();
        if grid.starts_with("KA") || grid.starts_with("LA") {
            if let Ok(v) = grid[2..4].parse::<i32>() {
                let n = v - 50;
                let sign = if n < 0 { '-' } else { '+' };
                let mag = n.abs();
                if grid.starts_with("KA") {
                    return format!("{sign}{mag:02}");
                }
                return format!("R{sign}{mag:02}");
            }
        }
        return grid;
    }
    let n = ng as i32 - NGBASE as i32 - 1;
    if (1..=30).contains(&n) {
        format!("-{n:02}")
    } else if (31..=60).contains(&n) {
        format!("R-{:02}", n - 30)
    } else if n == 61 {
        "RO".to_string()
    } else if n == 62 {
        "RRR".to_string()
    } else if n == 63 {
        "73".to_string()
    } else {
        "    ".to_string()
    }
}

// ---------------------------------------------------------------------------
// Free text packing.
// ---------------------------------------------------------------------------

fn pack_text(msg: &[u8; 22]) -> (u32, u32, u32) {
    let enc = |ch: u8| -> u32 { ALPH42.iter().position(|&c| c == ch).unwrap_or(36) as u32 };
    let mut nc1 = 0u32;
    for &ch in &msg[0..5] {
        nc1 = 42 * nc1 + enc(ch);
    }
    let mut nc2 = 0u32;
    for &ch in &msg[5..10] {
        nc2 = 42 * nc2 + enc(ch);
    }
    let mut nc3 = 0u32;
    for &ch in &msg[10..13] {
        nc3 = 42 * nc3 + enc(ch);
    }
    let nc1_out = nc1 * 2 + if nc3 & 32768 != 0 { 1 } else { 0 };
    let nc2_out = nc2 * 2 + if nc3 & 65536 != 0 { 1 } else { 0 };
    (nc1_out, nc2_out, nc3 & 32767)
}

fn unpack_text(nc1a: u32, nc2a: u32, ng: u32) -> String {
    let mut nc1 = nc1a;
    let mut nc2 = nc2a;
    let mut nc3 = ng & 0x7fff;
    if nc1 & 1 != 0 {
        nc3 += 32768;
    }
    nc1 /= 2;
    if nc2 & 1 != 0 {
        nc3 += 65536;
    }
    nc2 /= 2;
    let mut msg = [b' '; 22];
    for i in (0..5).rev() {
        msg[i] = ALPH42[(nc1 % 42) as usize];
        nc1 /= 42;
    }
    for i in (5..10).rev() {
        msg[i] = ALPH42[(nc2 % 42) as usize];
        nc2 /= 42;
    }
    for i in (10..13).rev() {
        msg[i] = ALPH42[(nc3 % 42) as usize];
        nc3 /= 42;
    }
    String::from_utf8_lossy(&msg[..13])
        .trim_end_matches(' ')
        .to_string()
}

// ---------------------------------------------------------------------------
// Message pack / unpack.
// ---------------------------------------------------------------------------

fn words_from_fields(nc1: u32, nc2: u32, ng: u32) -> [u8; 12] {
    [
        ((nc1 >> 22) & 63) as u8,
        ((nc1 >> 16) & 63) as u8,
        ((nc1 >> 10) & 63) as u8,
        ((nc1 >> 4) & 63) as u8,
        (((nc1 & 0x0f) << 2) | ((nc2 >> 26) & 3)) as u8,
        ((nc2 >> 20) & 63) as u8,
        ((nc2 >> 14) & 63) as u8,
        ((nc2 >> 8) & 63) as u8,
        ((nc2 >> 2) & 63) as u8,
        (((nc2 & 3) << 4) | ((ng >> 12) & 0x0f)) as u8,
        ((ng >> 6) & 63) as u8,
        (ng & 63) as u8,
    ]
}

fn fields_from_words(words: &[u8; 12]) -> (u32, u32, u32) {
    let w = |i: usize| words[i] as u32;
    let nc1 = (w(0) << 22) | (w(1) << 16) | (w(2) << 10) | (w(3) << 4) | ((w(4) >> 2) & 0x0f);
    let nc2 = ((w(4) & 3) << 26)
        | (w(5) << 20)
        | (w(6) << 14)
        | (w(7) << 8)
        | (w(8) << 2)
        | ((w(9) >> 4) & 3);
    let ng = ((w(9) & 0x0f) << 12) | (w(10) << 6) | w(11);
    (nc1, nc2, ng)
}

/// Pack a JT9/JT65 legacy message into 12 6-bit words.
pub fn pack_jt9_message(text: &str) -> Option<[u8; 12]> {
    let mut msg = pad22(text);
    // Compatibility transforms applied before tokenising.
    if &msg[0..3] == b"CQ " && msg[3].is_ascii_digit() && msg[4] == b' ' {
        let mut n = [b' '; 22];
        n[..5].copy_from_slice(b"CQ 00");
        let copy = 22 - 5;
        n[5..].copy_from_slice(&msg[3..3 + copy]);
        msg = n;
    }
    if &msg[0..6] == b"CQ DX " {
        msg[2] = b'9';
    }
    if &msg[0..3] == b"CQ "
        && msg[3].is_ascii_uppercase()
        && msg[4].is_ascii_uppercase()
        && msg[5] == b' '
    {
        let mut n = [b' '; 22];
        n[0] = b'E';
        n[1] = b'9';
        n[2..21].copy_from_slice(&msg[3..22]);
        msg = n;
    }

    let plain_text = |msg: &[u8; 22]| -> Option<[u8; 12]> {
        let (nc1, nc2, ng0) = pack_text(msg);
        Some(words_from_fields(nc1, nc2, ng0 + 32768))
    };

    // Split into fields on single blanks.
    let first = msg.iter().position(|&b| b == b' ');
    let ia = match first {
        Some(i) => i,
        None => return plain_text(&msg),
    };
    let rest1 = &msg[ia + 1..];
    let second = match rest1.iter().position(|&b| b == b' ') {
        Some(i) => i,
        None => return plain_text(&msg),
    };
    let ib = ia + 1 + second;
    let mut c1 = [b' '; 12];
    let ifirst = &msg[..ia].to_vec();
    for (i, &b) in ifirst.iter().take(12).enumerate() {
        c1[i] = b;
    }
    let mut c2 = [b' '; 12];
    let second_bytes = &msg[ia + 1..ib];
    for (i, &b) in second_bytes.iter().take(12).enumerate() {
        c2[i] = b;
    }
    let rest2 = &msg[ib + 1..];
    let third = match rest2.iter().position(|&b| b == b' ') {
        Some(i) => i,
        None => return plain_text(&msg),
    };
    let ic = ib + 1 + third;
    let mut c3 = [b' '; 4];
    let token3_full = &msg[ib + 1..ic];
    for (i, &b) in token3_full.iter().take(4).enumerate() {
        c3[i] = b;
    }
    if &c3 == b"OOO " {
        c3 = *b"    ";
    }

    let (k1, nv2a) = getpfx1(&mut c1);
    if nv2a >= 4 {
        return plain_text(&msg);
    }
    let Some(mut nc1) = pack_call(&c1) else {
        return plain_text(&msg);
    };
    let (mut k2, nv2b) = getpfx1(&mut c2);
    let Some(nc2) = pack_call(&c2) else {
        return plain_text(&msg);
    };

    if nv2a == 2 || nv2a == 3 || nv2b == 2 || nv2b == 3 {
        if k1 < 0 || k2 < 0 || k1 * k2 != 0 {
            return plain_text(&msg);
        }
        if k2 > 0 {
            k2 += 450;
        }
        let k = k1.max(k2);
        if k > 0 {
            let g6 = k2grid(k);
            c3.copy_from_slice(&g6[..4]);
        }
    }
    let (ng, text3) = pack_grid(&c3);
    let plain_text_needed = !((nv2a < 4 && nv2b < 4) && !text3);
    if plain_text_needed {
        nc1 = 0;
        if nv2b == 4 {
            if &msg[0..3] == b"CQ " && !text3 {
                nc1 = 262_178_563 + k2 as u32;
            }
            if &msg[0..4] == b"QRZ " && !text3 {
                nc1 = 264_002_072 + k2 as u32;
            }
            if &msg[0..3] == b"DE " && !text3 {
                nc1 = 265_825_581 + k2 as u32;
            }
        } else if nv2b == 5 {
            if &msg[0..3] == b"CQ " && !text3 {
                nc1 = 267_649_090 + k2 as u32;
            }
            if &msg[0..4] == b"QRZ " && !text3 {
                nc1 = 267_698_375 + k2 as u32;
            }
            if &msg[0..3] == b"DE " && !text3 {
                nc1 = 267_747_660 + k2 as u32;
            }
        }
        if nc1 == 0 {
            return plain_text(&msg);
        }
    }
    Some(words_from_fields(nc1, nc2, ng))
}

/// Unpack 12 6-bit words into a legacy JT9/JT65 message string.
pub fn unpack_jt9_words(words: &[u8; 12]) -> Option<String> {
    let (nc1, nc2, ng) = fields_from_words(words);
    if ng >= 32_768 {
        return Some(unpack_text(nc1, nc2, ng));
    }
    let (mut u1, iv2, psfx_raw) = unpack_call(nc1);
    let mut cqnnn = false;
    if iv2 == 0 {
        if nc1 == NBASE + 1 {
            u1 = "CQ".to_string();
        }
        if nc1 == NBASE + 2 {
            u1 = "QRZ".to_string();
        }
        if nc1 >= NBASE + 3 {
            let nfreq = nc1 - NBASE - 3;
            if nfreq <= 999 {
                u1 = format!("CQ {nfreq:03}");
                cqnnn = true;
            }
        }
    }
    let (u2, _, _) = unpack_call(nc2);
    let grid = unpack_grid(ng);
    let mut msg: String;
    if iv2 > 0 {
        let psfx = psfx_raw.trim_end_matches(' ').to_string();
        let c2 = u2.trim().to_string();
        match iv2 {
            1 => msg = format!("CQ {psfx}/{c2} {grid}"),
            2 => msg = format!("QRZ {psfx}/{c2} {grid}"),
            3 => msg = format!("DE {psfx}/{c2} {grid}"),
            4 => msg = format!("CQ {c2}/{psfx} {grid}"),
            5 => msg = format!("QRZ {c2}/{psfx} {grid}"),
            6 => msg = format!("DE {c2}/{psfx} {grid}"),
            7 => {
                let mut g6 = [b' '; 6];
                g6[..4].copy_from_slice(&grid.as_bytes()[..4.min(grid.len())]);
                g6[4] = b'm';
                g6[5] = b'a';
                let k = grid2k(&g6);
                let mut c2_mut = c2.clone();
                if (451..=900).contains(&k) {
                    getpfx2(k, &mut c2_mut);
                    msg = format!("DE {c2_mut}");
                } else {
                    msg = format!("DE {} {}", c2_mut, grid.trim());
                }
            }
            _ => msg = " ".to_string(),
        }
    } else {
        let mut c1 = u1.trim().to_string();
        let mut c2 = u2.trim().to_string();
        let mut g6 = [b' '; 6];
        let gbytes = grid.as_bytes();
        let glen = gbytes.len().min(4);
        g6[..glen].copy_from_slice(&gbytes[..glen]);
        g6[4] = b'm';
        g6[5] = b'a';
        let k = grid2k(&g6);
        if (1..=450).contains(&k) {
            getpfx2(k, &mut c1);
        }
        if (451..=900).contains(&k) {
            getpfx2(k, &mut c2);
        }
        let mut parts: Vec<&str> = Vec::new();
        if !c1.is_empty() {
            parts.push(c1.trim());
        }
        if cqnnn {
            if parts.len() <= 1 {
                if !c2.is_empty() && !parts.contains(&c2.trim()) {
                    parts.push(c2.trim());
                }
            }
        } else if !c2.is_empty() {
            parts.push(c2.trim());
        }
        let grid_trim = grid.trim();
        if k == 0 && !grid_trim.is_empty() {
            parts.push(grid_trim);
        }
        msg = parts.join(" ");
    }

    // Reverse the compatibility transforms.
    if msg.starts_with("CQ9DX ") {
        let mut bytes = msg.into_bytes();
        bytes[2] = b' ';
        msg = String::from_utf8_lossy(&bytes).to_string();
    }
    if msg.starts_with("E9") {
        let b = msg.as_bytes();
        if b.len() >= 5 && b[2].is_ascii_uppercase() && b[3].is_ascii_uppercase() && b[4] == b' ' {
            msg = format!("CQ {}", &msg[2..]);
        }
    }
    if msg.starts_with("CQ 00") {
        let b = msg.as_bytes();
        if b.len() >= 6 && b[5].is_ascii_digit() {
            msg = format!("CQ {}", &msg[5..]);
        }
    }
    Some(msg.trim().to_string())
}
