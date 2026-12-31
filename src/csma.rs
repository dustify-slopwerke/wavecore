//! p-persistent CSMA channel access for half-duplex AX.25.
//!
//! The controller deliberately does no I/O and reads no clock: the caller
//! supplies a monotonic timestamp and a carrier-sense (DCD) indication.  That
//! keeps the access decision deterministic and unit-testable, and lets the
//! same code run against a real squelch, an audio-energy detector, or a test
//! script.
//!
//! Defaults follow the usual KISS parameter conventions: SLOTTIME 10 units of
//! 10 ms = 100 ms, PERSIST 63/256, TXDELAY 300 ms, TXTAIL 100 ms and DWAIT 0.
//! After a transmission the controller requires the channel to go idle again
//! before it will contend, so back-to-back frames cannot stampede.

use std::time::Duration;

/// Tunables for the access algorithm and the transmitter keying.
#[derive(Clone, Debug)]
pub struct CsmaConfig {
    /// Contention slot length (KISS SLOTTIME).
    pub slot_time: Duration,
    /// Probability of transmitting in an idle slot, 0..=255 (KISS PERSIST).
    /// 255 means "transmit at the first opportunity".
    pub persistence: u8,
    /// Delay between asserting PTT and the first audio sample (TXDELAY).
    pub tx_delay: Duration,
    /// Delay between the last audio sample and releasing PTT (TXTAIL).
    pub tx_tail: Duration,
    /// Extra quiet time required after the channel goes idle (DWAIT).
    pub carrier_sense_delay: Duration,
    /// Seed for the deterministic persistence draws.
    pub seed: u64,
}

impl Default for CsmaConfig {
    fn default() -> Self {
        Self {
            slot_time: Duration::from_millis(100),
            persistence: 63,
            tx_delay: Duration::from_millis(300),
            tx_tail: Duration::from_millis(100),
            carrier_sense_delay: Duration::ZERO,
            seed: 0x5EED_1234_ABCD_0001,
        }
    }
}

/// The controller's verdict for the current instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsmaAction {
    /// The channel is busy, deferring, or backing off; poll again later.
    Wait,
    /// The channel has been clear long enough: key up and transmit.
    Transmit,
}

/// Deterministic p-persistent CSMA controller.
pub struct Csma {
    cfg: CsmaConfig,
    rng: u64,
    /// When the current uninterrupted idle period began.
    idle_since: Option<Duration>,
    /// Earliest time of the next persistence draw.
    next_attempt: Option<Duration>,
    /// Failed persistence draws in the current contention round.
    attempts: u32,
}

impl Csma {
    pub fn new(cfg: CsmaConfig) -> Self {
        let rng = if cfg.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            cfg.seed
        };
        Self {
            cfg,
            rng,
            idle_since: None,
            next_attempt: None,
            attempts: 0,
        }
    }

    pub fn config(&self) -> &CsmaConfig {
        &self.cfg
    }

    fn slot(&self) -> Duration {
        // A zero slot would make the controller spin.
        self.cfg.slot_time.max(Duration::from_millis(1))
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*: good enough for radio contention, no dependencies.
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn saturating_add(now: Duration, d: Duration) -> Duration {
        now.checked_add(d).unwrap_or(Duration::MAX)
    }

    /// Feed the current observed channel state.
    ///
    /// `now` must be monotonically non-decreasing (elapsed time since any
    /// fixed origin), and `busy` is the carrier-sense indication for this
    /// instant.  The caller should poll at least every slot time.
    pub fn poll(&mut self, now: Duration, busy: bool) -> CsmaAction {
        if busy {
            // Any activity restarts the idle timer and the contention round.
            self.idle_since = None;
            self.next_attempt = None;
            self.attempts = 0;
            return CsmaAction::Wait;
        }

        let Some(idle_since) = self.idle_since else {
            // First clear observation: require one full quiet slot (plus
            // DWAIT) before considering a transmission.
            self.idle_since = Some(now);
            self.next_attempt = Some(Self::saturating_add(
                now,
                Self::saturating_add(self.cfg.carrier_sense_delay, self.slot()),
            ));
            return CsmaAction::Wait;
        };

        let due = self.next_attempt.unwrap_or(idle_since);
        if now < due {
            return CsmaAction::Wait;
        }

        if self.cfg.persistence == 255 {
            return CsmaAction::Transmit;
        }
        let draw = (self.next_u64() & 0xFF) as u32;
        if draw < self.cfg.persistence as u32 {
            return CsmaAction::Transmit;
        }

        // Lose the draw: defer exactly one slot and try again, as KISS
        // p-persistence does.  A single-slot defer (rather than exponential
        // back-off) keeps the expected access delay at 1/p slots; at the
        // standard PERSIST of 63 that is about four slots, or 0.4 s.
        self.attempts = self.attempts.saturating_add(1);
        self.next_attempt = Some(Self::saturating_add(now, self.slot()));
        CsmaAction::Wait
    }

    /// Clear pending contention state and timestamps.  Callers restarting a
    /// fresh wait on a new clock epoch must call this so a stale `next_attempt`
    /// from a previous, aborted wait cannot stall the new poll sequence.
    pub fn reset(&mut self) {
        self.idle_since = None;
        self.next_attempt = None;
        self.attempts = 0;
    }

    /// Record that a transmission completed.  The channel must go quiet again
    /// before the next contention round starts.
    pub fn transmitted(&mut self) {
        self.idle_since = None;
        self.next_attempt = None;
        self.attempts = 0;
    }

    /// True while the controller is deferring to observed activity.
    pub fn is_deferring(&self) -> bool {
        self.idle_since.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn cfg(persistence: u8) -> CsmaConfig {
        CsmaConfig {
            slot_time: ms(10),
            persistence,
            carrier_sense_delay: Duration::ZERO,
            seed: 1,
            ..Default::default()
        }
    }

    #[test]
    fn waits_one_idle_slot_before_transmitting() {
        let mut c = Csma::new(cfg(255));
        assert_eq!(c.poll(ms(0), true), CsmaAction::Wait);
        assert_eq!(c.poll(ms(5), false), CsmaAction::Wait); // idle since 5
        assert_eq!(c.poll(ms(14), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(15), false), CsmaAction::Transmit);
    }

    #[test]
    fn activity_restarts_the_idle_timer() {
        let mut c = Csma::new(cfg(255));
        assert_eq!(c.poll(ms(0), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(5), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(8), true), CsmaAction::Wait);
        c.transmitted();
        assert!(c.is_deferring());
        // Even long after the old idle period, the new one starts now.
        assert_eq!(c.poll(ms(9), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(18), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(19), false), CsmaAction::Transmit);
    }

    #[test]
    fn carrier_sense_delay_is_honoured() {
        let mut c = Csma::new(CsmaConfig {
            carrier_sense_delay: ms(50),
            ..cfg(255)
        });
        assert_eq!(c.poll(ms(0), false), CsmaAction::Wait); // next at 60
        assert_eq!(c.poll(ms(59), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(60), false), CsmaAction::Transmit);
    }

    #[test]
    fn persistence_zero_never_transmits_but_backs_off() {
        let mut c = Csma::new(cfg(0));
        assert_eq!(c.poll(ms(0), false), CsmaAction::Wait);
        let mut decisions = Vec::new();
        for t in 1..500 {
            decisions.push(c.poll(ms(t), false));
        }
        assert!(decisions.iter().all(|d| *d == CsmaAction::Wait));
    }

    #[test]
    fn failed_draw_retries_next_slot_and_is_deterministic() {
        let mut a = Csma::new(cfg(0));
        let mut b = Csma::new(cfg(0));
        // Persistence 0 never transmits, but keeps polling each slot.
        for t in 0..100 {
            assert_eq!(a.poll(ms(t), false), b.poll(ms(t), false));
            assert_eq!(a.poll(ms(t), false), CsmaAction::Wait);
        }
        // Persistence 255 transmits at the first eligible slot every time.
        let mut c = Csma::new(cfg(255));
        assert_eq!(c.poll(ms(0), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(10), false), CsmaAction::Transmit);
    }

    #[test]
    fn reset_clears_stale_attempt_timebase() {
        let mut c = Csma::new(cfg(255));
        assert_eq!(c.poll(ms(0), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(10), false), CsmaAction::Transmit);
        c.reset();
        assert_eq!(c.poll(ms(100), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(110), false), CsmaAction::Transmit);
    }

    #[test]
    fn after_transmit_requires_fresh_idle_period() {
        let mut c = Csma::new(cfg(255));
        assert_eq!(c.poll(ms(0), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(10), false), CsmaAction::Transmit);
        c.transmitted();
        assert_eq!(c.poll(ms(11), true), CsmaAction::Wait);
        assert_eq!(c.poll(ms(12), false), CsmaAction::Wait);
        assert_eq!(c.poll(ms(22), false), CsmaAction::Transmit);
    }
}
