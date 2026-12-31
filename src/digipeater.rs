//! AX.25 digipeater path rewriting.
//!
//! The rules follow the APRS "new n-N paradigm" as implemented by Dire Wolf:
//! only the first digipeater address whose "has been repeated" (H) bit is
//! clear may act; an explicit match of our own callsign or a configured alias
//! is consumed in one hop (replaced by our callsign with H set), and a
//! `WIDEn-N` address has its SSID decremented.  When `N` is 1 the address is
//! consumed; when `N` is 2..=7 our callsign is inserted ahead of the remaining
//! alias (with H set) so the path records the hop, unless the AX.25 limit of
//! eight digipeaters has been reached.
//!
//! Duplicate suppression compares only the packet body (source, destination,
//! control, PID and information field), not the digipeater path, so copies
//! arriving over different routes are repeated once per window.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::ax25::{Address, Ax25Frame, push_address};
use crate::link::Callsign;

/// AX.25 allows at most eight digipeater addresses in one frame.
pub const MAX_REPEATERS: usize = 8;

/// Maximum number of remembered packet bodies (bounded memory under load).
const DEDUPE_CAPACITY: usize = 4096;

/// Digipeater settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DigipeaterConfig {
    /// Callsign used to match and stamped into repeated frames (`N0CALL-1`).
    pub call: Callsign,
    /// Exact aliases consumed in one hop (e.g. `WIDE1-1`, `RELAY`).
    pub aliases: Vec<Callsign>,
    /// WIDEn-N prefixes (e.g. `WIDE`): matches `PREFIXn-N` with `n` and
    /// `N` in 1..=7.
    pub wide_prefixes: Vec<String>,
    /// Duplicate suppression window; zero disables duplicate suppression.
    pub dedupe: Duration,
    /// Preemptive digipeating: when the first unrepeated slot does not match,
    /// scan later unused slots for our callsign or an exact alias and drop
    /// unused earlier slots (Dire Wolf's preempt-trace behaviour).
    pub preempt: bool,
}

impl DigipeaterConfig {
    /// Defaults: no aliases, no WIDEn-N prefixes, 30 s duplicate suppression.
    pub fn new(call: Callsign) -> Self {
        Self {
            call,
            aliases: Vec::new(),
            wide_prefixes: Vec::new(),
            dedupe: Duration::from_secs(30),
            preempt: false,
        }
    }

    /// Check that the configured prefixes can match a 6-character AX.25
    /// callsign plus a digit (1..=5 alphanumeric characters).
    pub fn validate(&self) -> Result<(), String> {
        let valid_call = |call: &Callsign| -> bool {
            !call.call.is_empty()
                && call.call.len() <= 6
                && call.call.bytes().all(|b| b.is_ascii_alphanumeric())
                && call.ssid <= 15
        };
        if !valid_call(&self.call) {
            return Err(format!(
                "invalid digipeater callsign {:?}",
                self.call.display()
            ));
        }
        for alias in &self.aliases {
            if !valid_call(alias) {
                return Err(format!("invalid alias {:?}", alias.display()));
            }
        }
        for prefix in &self.wide_prefixes {
            let ok = (1..=5).contains(&prefix.len())
                && prefix.bytes().all(|b| b.is_ascii_alphanumeric());
            if !ok {
                return Err(format!(
                    "wide prefix {prefix:?} must be 1-5 alphanumeric characters"
                ));
            }
        }
        Ok(())
    }
}

/// Stateless frame-rewriting rules plus the duplicate-suppression history.
#[derive(Clone, Debug)]
pub struct Digipeater {
    config: DigipeaterConfig,
    recent: VecDeque<(u64, Instant)>,
}

/// What to do with the matched digipeater slot.
enum Rewrite {
    /// Replace the slot with our callsign and mark it repeated.
    Replace(usize),
    /// Decrement the alias SSID and mark the slot itself unchanged.
    Decrement(usize),
    /// Decrement the alias SSID and insert our callsign before it.
    Insert(usize),
    /// Preemptive match at a later slot: mark it and drop unused prior slots.
    Preempt(usize),
}

impl Digipeater {
    /// Build a digipeater from validated settings.
    pub fn new(mut config: DigipeaterConfig) -> Result<Self, String> {
        config.validate()?;
        for prefix in &mut config.wide_prefixes {
            *prefix = prefix.to_ascii_uppercase();
        }
        Ok(Self {
            config,
            recent: VecDeque::new(),
        })
    }

    pub fn config(&self) -> &DigipeaterConfig {
        &self.config
    }

    /// Decide whether `frame` should be repeated at `now`.
    ///
    /// Returns the complete on-air AX.25 bytes (without FCS) when the frame
    /// is addressed through this digipeater and has not been repeated within
    /// the duplicate-suppression window.  `None` means drop it.
    pub fn process(&mut self, frame: &Ax25Frame, now: Instant) -> Option<Vec<u8>> {
        // Only the first slot without the H bit can be acted on.
        let r = frame.digipeaters.iter().position(|d| !d.c_bit)?;
        let slot = &frame.digipeaters[r];
        let my = self.config.call.clone();

        // An explicit path through our full callsign/SSID is honoured even
        // for duplicates or frames whose source is our own callsign.
        if same_call(slot, &my) {
            self.remember(frame.body_key(), now);
            return Some(self.rewrite(frame, Rewrite::Replace(r)));
        }

        // Never repeat our own transmissions.
        if frame.src.call.eq_ignore_ascii_case(&my.call) && frame.src.ssid == my.ssid {
            return None;
        }

        let key = frame.body_key();
        if self.seen(key, now) {
            return None;
        }

        let action = if self
            .config
            .aliases
            .iter()
            .any(|alias| same_call(slot, alias))
        {
            Some(Rewrite::Replace(r))
        } else if self.wide_match(slot) {
            if slot.ssid == 1 {
                Some(Rewrite::Replace(r))
            } else if frame.digipeaters.len() < MAX_REPEATERS {
                Some(Rewrite::Insert(r))
            } else {
                Some(Rewrite::Decrement(r))
            }
        } else {
            None
        };

        if let Some(action) = action {
            self.remember(key, now);
            return Some(self.rewrite(frame, action));
        }

        if self.config.preempt
            && let Some(r2) = (r + 1..frame.digipeaters.len()).find(|&i| {
                let candidate = &frame.digipeaters[i];
                !candidate.c_bit
                    && (same_call(candidate, &my)
                        || self
                            .config
                            .aliases
                            .iter()
                            .any(|alias| same_call(candidate, alias)))
            })
        {
            self.remember(key, now);
            return Some(self.rewrite(frame, Rewrite::Preempt(r2)));
        }
        None
    }

    /// True when `slot` is `PREFIX<n>-<m>` for a configured prefix, with both
    /// digits in 1..=7.
    fn wide_match(&self, slot: &Address) -> bool {
        if !(1..=7).contains(&slot.ssid) {
            return false;
        }
        let call = slot.call.as_str();
        if call.len() < 2 {
            return false;
        }
        let (prefix, digit) = call.split_at(call.len() - 1);
        let byte = digit.as_bytes()[0];
        if !(b'1'..=b'7').contains(&byte) {
            return false;
        }
        self.config
            .wide_prefixes
            .iter()
            .any(|p| p.eq_ignore_ascii_case(prefix))
    }

    fn prune(&mut self, now: Instant) {
        if self.config.dedupe.is_zero() {
            self.recent.clear();
            return;
        }
        while let Some(&(_, seen)) = self.recent.front() {
            if now.saturating_duration_since(seen) > self.config.dedupe {
                self.recent.pop_front();
            } else {
                break;
            }
        }
    }

    fn seen(&mut self, key: u64, now: Instant) -> bool {
        if self.config.dedupe.is_zero() {
            return false;
        }
        self.prune(now);
        self.recent.iter().any(|&(k, _)| k == key)
    }

    fn remember(&mut self, key: u64, now: Instant) {
        if self.config.dedupe.is_zero() {
            return;
        }
        self.prune(now);
        if self.recent.len() >= DEDUPE_CAPACITY {
            self.recent.pop_front();
        }
        self.recent.push_back((key, now));
    }

    fn rewrite(&self, frame: &Ax25Frame, action: Rewrite) -> Vec<u8> {
        let mut digis = frame.digipeaters.clone();
        let my = self.config.call.clone();
        match action {
            Rewrite::Replace(r) => {
                digis[r].call = my.call.clone();
                digis[r].ssid = my.ssid;
                digis[r].c_bit = true;
            }
            Rewrite::Decrement(r) => {
                digis[r].ssid = digis[r].ssid.saturating_sub(1);
                digis[r].c_bit = false;
            }
            Rewrite::Insert(r) => {
                digis[r].ssid = digis[r].ssid.saturating_sub(1);
                digis[r].c_bit = false;
                digis.insert(
                    r,
                    Address {
                        call: my.call.clone(),
                        ssid: my.ssid,
                        last: false,
                        c_bit: true,
                    },
                );
            }
            Rewrite::Preempt(mut r) => {
                digis[r].call = my.call.clone();
                digis[r].ssid = my.ssid;
                digis[r].c_bit = true;
                while r > 0 && !digis[r - 1].c_bit {
                    digis.remove(r - 1);
                    r -= 1;
                }
            }
        }

        let gap = 7 * (2 + frame.digipeaters.len());
        let tail = frame.raw.get(gap..).unwrap_or(&[]);
        let mut out = Vec::with_capacity(7 * (2 + digis.len()) + tail.len());
        push_address(
            &mut out,
            &frame.dest.call,
            frame.dest.ssid,
            false,
            frame.dest.c_bit,
        );
        push_address(
            &mut out,
            &frame.src.call,
            frame.src.ssid,
            digis.is_empty(),
            frame.src.c_bit,
        );
        for (i, d) in digis.iter().enumerate() {
            push_address(&mut out, &d.call, d.ssid, i + 1 == digis.len(), d.c_bit);
        }
        out.extend_from_slice(tail);
        out
    }
}

fn same_call(a: &Address, b: &Callsign) -> bool {
    a.call.eq_ignore_ascii_case(&b.call) && a.ssid == b.ssid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::build_ui_frame;
    use std::time::Duration;

    fn digi(call: &str, aliases: &[&str], wide: &[&str], dedupe_s: u64) -> Digipeater {
        let mut cfg = DigipeaterConfig::new(Callsign::parse(call).unwrap());
        cfg.aliases = aliases
            .iter()
            .map(|a| Callsign::parse(a).unwrap())
            .collect();
        cfg.wide_prefixes = wide.iter().map(|w| w.to_string()).collect();
        cfg.dedupe = Duration::from_secs(dedupe_s);
        Digipeater::new(cfg).unwrap()
    }

    fn frame(digis: &[(&str, u8, bool)]) -> Ax25Frame {
        let raw = build_ui_frame(("W1ABC", 0), ("APRS", 0), digis, b">test");
        Ax25Frame::parse(&raw).unwrap()
    }

    fn path(frame: &[u8]) -> Vec<String> {
        Ax25Frame::parse(frame)
            .unwrap()
            .digipeaters
            .iter()
            .map(|d| {
                if d.c_bit {
                    format!("{}*", d.display())
                } else {
                    d.display()
                }
            })
            .collect()
    }

    #[test]
    fn explicit_callsign_is_consumed() {
        let mut d = digi("N0CALL-1", &[], &[], 30);
        let f = frame(&[("N0CALL", 1, false)]);
        let out = d
            .process(&f, Instant::now())
            .expect("explicit match repeats");
        assert_eq!(path(&out), vec!["N0CALL-1*"]);
        let parsed = Ax25Frame::parse(&out).unwrap();
        assert_eq!(parsed.src.call, "W1ABC");
        assert_eq!(parsed.dest.call, "APRS");
        assert_eq!(parsed.info, b">test");
        assert_eq!(parsed.control, 0x03);
        assert_eq!(parsed.pid, Some(0xF0));
    }

    #[test]
    fn explicit_callsign_must_match_ssid() {
        let mut d = digi("N0CALL-1", &[], &[], 30);
        let f = frame(&[("N0CALL", 2, false)]);
        assert!(d.process(&f, Instant::now()).is_none());
    }

    #[test]
    fn no_path_or_already_repeated_yields_none() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        assert!(d.process(&frame(&[]), Instant::now()).is_none());
        let f = frame(&[("N0CALL", 1, true), ("WIDE2", 1, true)]);
        assert!(d.process(&f, Instant::now()).is_none());
    }

    #[test]
    fn own_source_is_not_repeated() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        let raw = build_ui_frame(("N0CALL", 1), ("APRS", 0), &[("WIDE1", 1, false)], b">x");
        let f = Ax25Frame::parse(&raw).unwrap();
        assert!(d.process(&f, Instant::now()).is_none());
    }

    #[test]
    fn alias_is_replaced_with_callsign_and_h() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        let f = frame(&[("WIDE1", 1, false)]);
        let out = d.process(&f, Instant::now()).unwrap();
        assert_eq!(path(&out), vec!["N0CALL-1*"]);
    }

    #[test]
    fn first_repeated_slot_is_skipped() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        let f = frame(&[("RELAY", 0, true), ("WIDE1", 1, false)]);
        let out = d.process(&f, Instant::now()).unwrap();
        assert_eq!(path(&out), vec!["RELAY*", "N0CALL-1*"]);
    }

    #[test]
    fn wide_1_is_consumed() {
        let mut d = digi("N0CALL-1", &[], &["WIDE"], 30);
        let f = frame(&[("WIDE2", 1, false)]);
        let out = d.process(&f, Instant::now()).unwrap();
        assert_eq!(path(&out), vec!["N0CALL-1*"]);
    }

    #[test]
    fn wide_n_decrements_and_inserts_callsign() {
        let mut d = digi("N0CALL-1", &[], &["WIDE"], 30);
        let f = frame(&[("WIDE2", 2, false)]);
        let out = d.process(&f, Instant::now()).unwrap();
        assert_eq!(path(&out), vec!["N0CALL-1*", "WIDE2-1"]);
        let parsed = Ax25Frame::parse(&out).unwrap();
        assert_eq!(parsed.info, b">test");
        assert_eq!(parsed.digipeaters.len(), 2);
        assert!(parsed.digipeaters[1].last);
    }

    #[test]
    fn wide_at_max_repeaters_decrements_without_inserting() {
        let mut d = digi("N0CALL-1", &[], &["WIDE"], 30);
        let mut digis = vec![("DIGI", 1, true); 7];
        digis.push(("WIDE2", 2, false));
        let f = frame(&digis);
        assert_eq!(f.digipeaters.len(), MAX_REPEATERS);
        let out = d.process(&f, Instant::now()).unwrap();
        let parsed = Ax25Frame::parse(&out).unwrap();
        assert_eq!(parsed.digipeaters.len(), MAX_REPEATERS);
        assert_eq!(parsed.digipeaters[7].display(), "WIDE2-1");
        assert!(!parsed.digipeaters[7].c_bit);
        assert!(parsed.digipeaters[7].last);
        assert!(parsed.digipeaters[..7].iter().all(|d| d.c_bit));
    }

    #[test]
    fn wide_out_of_range_is_ignored() {
        let mut d = digi("N0CALL-1", &[], &["WIDE"], 30);
        for (call, ssid) in [
            ("WIDE0", 1),
            ("WIDE8", 1),
            ("WIDE2", 0),
            ("WIDE2", 8),
            ("WIDEX", 2),
            ("WIDE", 2),
        ] {
            let f = frame(&[(call, ssid, false)]);
            assert!(
                d.process(&f, Instant::now()).is_none(),
                "{call}-{ssid} should not match"
            );
        }
    }

    #[test]
    fn wide_prefix_is_case_insensitive() {
        let mut d = digi("N0CALL-1", &[], &["wide"], 30);
        let f = frame(&[("WIDE2", 2, false)]);
        let out = d.process(&f, Instant::now()).unwrap();
        assert_eq!(path(&out), vec!["N0CALL-1*", "WIDE2-1"]);
    }

    #[test]
    fn duplicate_body_is_suppressed_then_released() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        let t0 = Instant::now();
        let f = frame(&[("WIDE1", 1, false)]);
        assert!(d.process(&f, t0).is_some());
        // Same body via a different path is still a duplicate.
        let again = frame(&[("OTHER", 0, true), ("WIDE1", 1, false)]);
        assert!(d.process(&again, t0 + Duration::from_secs(10)).is_none());
        // After the window it may be repeated again.
        let out = d.process(&f, t0 + Duration::from_secs(31)).unwrap();
        assert_eq!(path(&out), vec!["N0CALL-1*"]);
    }

    #[test]
    fn different_body_is_not_a_duplicate() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        let t0 = Instant::now();
        let a = build_ui_frame(("W1ABC", 0), ("APRS", 0), &[("WIDE1", 1, false)], b">a");
        let b = build_ui_frame(("W1ABC", 0), ("APRS", 0), &[("WIDE1", 1, false)], b">b");
        assert!(d.process(&Ax25Frame::parse(&a).unwrap(), t0).is_some());
        assert!(d.process(&Ax25Frame::parse(&b).unwrap(), t0).is_some());
    }

    #[test]
    fn zero_dedupe_disables_suppression() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 0);
        let t0 = Instant::now();
        let f = frame(&[("WIDE1", 1, false)]);
        assert!(d.process(&f, t0).is_some());
        assert!(d.process(&f, t0).is_some());
    }

    #[test]
    fn explicit_callsign_bypasses_duplicate_suppression() {
        let mut d = digi("N0CALL-1", &["WIDE1-1"], &["WIDE"], 30);
        let t0 = Instant::now();
        let a = frame(&[("N0CALL", 1, false)]);
        assert!(d.process(&a, t0).is_some());
        let b = frame(&[("N0CALL", 1, false)]);
        assert!(d.process(&b, t0 + Duration::from_secs(1)).is_some());
    }

    #[test]
    fn command_and_response_bits_are_preserved() {
        let raw = crate::ax25::build_frame(
            ("W1ABC", 0),
            ("APRS", 0),
            &[("RELAY", 0, true), ("WIDE2", 2, false)],
            &[0x03],
            Some(0xF0),
            b">test",
            true,
        );
        let f = Ax25Frame::parse(&raw).unwrap();
        assert!(f.dest.c_bit && !f.src.c_bit);
        let mut d = digi("N0CALL-1", &[], &["WIDE"], 30);
        let out = d.process(&f, Instant::now()).unwrap();
        assert_eq!(path(&out), vec!["RELAY*", "N0CALL-1*", "WIDE2-1"]);
        let parsed = Ax25Frame::parse(&out).unwrap();
        assert!(parsed.dest.c_bit && !parsed.src.c_bit);
        assert_eq!(parsed.info, b">test");
    }

    #[test]
    fn preempt_matches_later_alias_and_drops_unused_slots() {
        let mut d = digi("N0CALL-1", &["RELAY"], &["WIDE"], 30);
        d.config.preempt = true;
        let f = frame(&[("OTHER", 0, false), ("RELAY", 0, false)]);
        let out = d.process(&f, Instant::now()).expect("preempt match");
        assert_eq!(path(&out), vec!["N0CALL-1*"]);
    }

    #[test]
    fn preempt_keeps_repeated_prior_hops() {
        let mut d = digi("N0CALL-1", &[], &["WIDE"], 30);
        d.config.preempt = true;
        let f = frame(&[("DIGI", 0, true), ("OTHER", 0, false), ("N0CALL", 1, false)]);
        let out = d
            .process(&f, Instant::now())
            .expect("preempt explicit call");
        assert_eq!(path(&out), vec!["DIGI*", "N0CALL-1*"]);
        let parsed = Ax25Frame::parse(&out).unwrap();
        assert_eq!(parsed.info, b">test");
        assert!(parsed.digipeaters[1].last && parsed.digipeaters[1].c_bit);
    }

    #[test]
    fn preempt_is_off_by_default_and_skips_own_source() {
        let f = frame(&[("OTHER", 0, false), ("N0CALL", 1, false)]);
        let mut plain = digi("N0CALL-1", &[], &["WIDE"], 30);
        assert!(plain.process(&f, Instant::now()).is_none());

        let mut preempt = digi("N0CALL-1", &[], &["WIDE"], 30);
        preempt.config.preempt = true;
        let raw = build_ui_frame(
            ("N0CALL", 1),
            ("APRS", 0),
            &[("OTHER", 0, false), ("N0CALL", 1, false)],
            b">own",
        );
        let own = Ax25Frame::parse(&raw).unwrap();
        assert!(preempt.process(&own, Instant::now()).is_none());
    }

    #[test]
    fn config_validation_rejects_bad_wide_prefix() {
        let mut cfg = DigipeaterConfig::new(Callsign::parse("N0CALL").unwrap());
        for bad in ["", "W", "TOOLONG", "WI-DE", "WIDE1"] {
            cfg.wide_prefixes = vec![bad.to_string()];
            if bad.len() > 5 || bad.is_empty() || !bad.bytes().all(|b| b.is_ascii_alphanumeric()) {
                assert!(cfg.validate().is_err(), "{bad:?} should be rejected");
            }
        }
        cfg.wide_prefixes = vec!["WIDE".into()];
        assert!(cfg.validate().is_ok());

        let mut bad = DigipeaterConfig::new(Callsign::parse("N0CALL").unwrap());
        bad.call = Callsign {
            call: String::new(),
            ssid: 0,
        };
        assert!(bad.validate().is_err());
        bad.call = Callsign {
            call: "TOOLONG".into(),
            ssid: 0,
        };
        assert!(bad.validate().is_err());
        bad.call = Callsign {
            call: "N0CALL".into(),
            ssid: 16,
        };
        assert!(bad.validate().is_err());
        bad.call = Callsign::parse("N0CALL").unwrap();
        bad.aliases = vec![Callsign {
            call: "BAD CALL".into(),
            ssid: 0,
        }];
        assert!(bad.validate().is_err());
    }
}
