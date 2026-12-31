//! Hardware-free audio loopback harness for the complete AX.25 stack.
//!
//! [`AudioLoopback`] connects two [`AgwService`]s through the production
//! transmit and receive DSP:
//!
//! ```text
//! AgwService A --AX.25--> tx::build_transmission --> audio --> LiveDecoder B
//!              <--AX.25--                          <-- audio -- ...
//! ```
//!
//! Every frame a service queues for transmission is rendered by the same
//! [`crate::tx::build_transmission`] path `live agw` uses, delivered to the
//! peer's [`LiveDecoder`] (the streaming receiver used by `live capture`), and
//! the decoded bytes are handed back to the peer's service.  The harness
//! therefore exercises the real frame builder, HDLC encoder, AFSK modulator,
//! streaming demodulator/deframer, AX.25 validator, link state machine and AGW
//! service — with no sound card, PTT line or radio.
//!
//! The simulated channel is half duplex and serialises transmissions: at most
//! one endpoint transmits per [`AudioLoopback::step`], and the other endpoint
//! receives the audio.  When both endpoints have frames queued, endpoints take
//! turns in round-robin order, so the model behaves like a CSMA channel in
//! which one station has won access and the other defers.  Real collision
//! (simultaneous airtime), CSMA persistence, DCD and PTT are deliberately out
//! of scope; those are covered by [`crate::csma`] and [`crate::ptt`].
//!
//! The harness is deterministic: nothing reads a wall clock and no audio
//! device is opened.  Simulated time advances by exactly the number of samples
//! rendered or fed as silence, and the receiver's own stream position therefore
//! stays aligned with [`AudioLoopback::now`].
//!
//! ```no_run
//! use std::time::Duration;
//! use wavecore::agw::{self, AgwMessage};
//! use wavecore::agw_service::{AgwService, AgwServiceConfig};
//! use wavecore::loopback::{AudioLoopback, LoopbackConfig};
//!
//! let mut channel = AudioLoopback::new(
//!     AgwService::new(AgwServiceConfig::default()),
//!     AgwService::new(AgwServiceConfig::default()),
//!     LoopbackConfig::default(),
//! );
//! let now = channel.now();
//! channel.endpoint_mut(0).service_mut().handle(
//!     1,
//!     &AgwMessage::new(agw::AGW_REGISTER, 0, "N0CALL-1", "", 0, vec![]),
//!     now,
//! );
//! // ... send a connect, then pump until the peer reports AGW_CONNECTED.
//! ```

use std::time::Duration;

use crate::agw_service::AgwService;
use crate::live::{LiveDecoder, LiveFrame};
use crate::tx::{AfskParams, TxTiming, build_transmission_baud};

/// Configuration for the simulated audio channel.
#[derive(Clone, Debug)]
pub struct LoopbackConfig {
    /// Transmitter tone, baud and sample-rate parameters.
    pub params: AfskParams,
    /// TXDELAY/TXTAIL flag timing applied to every transmission.
    pub timing: TxTiming,
    /// Linear gain applied to transmitted audio (1.0 = unchanged).
    pub gain: f32,
    /// Peak amplitude of deterministic additive uniform noise (0.0 = clean).
    pub noise_amplitude: f32,
    /// The first N transmissions are rendered and consume airtime but are not
    /// heard by the receiver.  Useful for exercising T1 retransmission.
    pub drop_transmissions: usize,
    /// Simulated duration of one idle poll step when neither endpoint has a
    /// frame queued.  Link timers (T1/T2/T3) are serviced each step.
    pub idle_step: Duration,
    /// CRC-aided repair level for the live receiver (0 = clean frames only).
    pub fix_level: u8,
    /// Enable the expensive Dire Wolf A+ receive branch.
    pub aplus: bool,
    /// Feed each endpoint its own transmitted audio as well.  This models a
    /// receiver that hears the station's own transmitter; the station is
    /// expected to suppress those self-source frames.
    pub feed_self: bool,
    /// Seed for the deterministic noise generator.
    pub seed: u64,
}

impl Default for LoopbackConfig {
    fn default() -> Self {
        Self {
            params: AfskParams::default(),
            timing: TxTiming::default(),
            gain: 1.0,
            noise_amplitude: 0.0,
            drop_transmissions: 0,
            idle_step: Duration::from_millis(10),
            fix_level: 0,
            aplus: false,
            feed_self: false,
            seed: 0x5EED_1234_ABCD_0001,
        }
    }
}

/// One end of the loopback channel: an AGW service plus its streaming receiver.
pub struct LoopbackEndpoint {
    service: AgwService,
    decoder: LiveDecoder,
}

impl LoopbackEndpoint {
    pub fn new(service: AgwService, cfg: &LoopbackConfig) -> Self {
        Self {
            service,
            decoder: LiveDecoder::with_baud(
                cfg.params.sample_rate,
                cfg.fix_level,
                cfg.aplus,
                cfg.params.baud,
            ),
        }
    }

    pub fn service(&self) -> &AgwService {
        &self.service
    }

    pub fn service_mut(&mut self) -> &mut AgwService {
        &mut self.service
    }

    /// The streaming receiver that hears the peer's transmissions.
    pub fn decoder(&self) -> &LiveDecoder {
        &self.decoder
    }
}

/// One frame recovered from the simulated channel.
#[derive(Clone, Debug)]
pub struct Delivery {
    /// Index of the endpoint whose receiver decoded the frame.
    pub endpoint: usize,
    pub frame: LiveFrame,
}

/// What one [`AudioLoopback::step`] did.
#[derive(Clone, Debug, Default)]
pub struct StepReport {
    /// The transmitting endpoint, or `None` for an idle step.
    pub sender: Option<usize>,
    /// Frames handed to the audio channel by the sender.
    pub frames_sent: usize,
    /// Frames lost to the configured drop pattern.
    pub frames_dropped: usize,
    /// Frames decoded by receivers (including self-echo, when enabled).
    pub frames_delivered: usize,
    /// True when the other endpoint also had a frame queued and deferred it.
    pub deferred: bool,
    /// Simulated airtime consumed by this step.
    pub audio: Duration,
    /// The decoded frames, in decode order.
    pub deliveries: Vec<Delivery>,
}

/// Two AGW services talking over a simulated AFSK audio channel.
pub struct AudioLoopback {
    cfg: LoopbackConfig,
    ends: [LoopbackEndpoint; 2],
    now: Duration,
    next_sender: usize,
    transmissions: usize,
    dropped: usize,
    rng: u64,
}

impl AudioLoopback {
    /// Build a channel between two AGW services.
    ///
    /// # Panics
    ///
    /// Panics if the configured sample rate, baud rate or mark/space tones are
    /// not positive.
    pub fn new(a: AgwService, b: AgwService, cfg: LoopbackConfig) -> Self {
        assert!(cfg.params.sample_rate > 0.0, "sample rate must be positive");
        assert!(cfg.params.baud > 0.0, "baud rate must be positive");
        assert!(
            cfg.params.mark_hz > 0.0 && cfg.params.space_hz > 0.0,
            "AFSK tones must be positive"
        );
        assert!(
            cfg.idle_step > Duration::ZERO,
            "idle step must be non-zero so time can advance"
        );
        Self {
            ends: [
                LoopbackEndpoint::new(a, &cfg),
                LoopbackEndpoint::new(b, &cfg),
            ],
            rng: cfg.seed,
            cfg,
            now: Duration::ZERO,
            next_sender: 0,
            transmissions: 0,
            dropped: 0,
        }
    }

    pub fn config(&self) -> &LoopbackConfig {
        &self.cfg
    }

    /// Simulated time since the channel was created.
    pub fn now(&self) -> Duration {
        self.now
    }

    pub fn endpoint(&self, index: usize) -> &LoopbackEndpoint {
        &self.ends[index]
    }

    pub fn endpoint_mut(&mut self, index: usize) -> &mut LoopbackEndpoint {
        &mut self.ends[index]
    }

    /// Total frames rendered into audio (including dropped ones).
    pub fn transmissions(&self) -> usize {
        self.transmissions
    }

    /// Frames discarded by the configured drop pattern.
    pub fn dropped(&self) -> usize {
        self.dropped
    }

    /// True when either endpoint has an AX.25 frame waiting to be transmitted.
    pub fn has_pending(&self) -> bool {
        self.ends.iter().any(|e| e.service.station().has_pending())
    }

    /// Advance the simulated channel by one step.
    ///
    /// When a service has frames queued, one endpoint transmits its whole
    /// queue and the peer receives it.  Otherwise the channel advances by
    /// [`LoopbackConfig::idle_step`] of noise/silence so link timers run.
    pub fn step(&mut self) -> StepReport {
        let pending = [
            self.ends[0].service.station().has_pending(),
            self.ends[1].service.station().has_pending(),
        ];
        let sender = (0..2)
            .map(|k| (self.next_sender + k) % 2)
            .find(|&i| pending[i]);
        let Some(sender) = sender else {
            return self.idle();
        };

        let receiver = 1 - sender;
        let frames = self.ends[sender].service.take_tx();
        self.next_sender = receiver;

        let mut audio = Vec::new();
        let mut frames_dropped = 0;
        for frame in &frames {
            let mut samples = build_transmission_baud(frame, &self.cfg.params, &self.cfg.timing);
            for sample in &mut samples {
                *sample *= self.cfg.gain;
            }
            if self.transmissions < self.cfg.drop_transmissions {
                samples.fill(0.0);
                frames_dropped += 1;
                self.dropped += 1;
            }
            self.transmissions += 1;
            audio.extend_from_slice(&samples);
        }
        self.add_noise(&mut audio);

        let start = self.now;
        let end = start + self.audio_duration(audio.len());

        // Half duplex: only the peer hears the sender.  With `feed_self` the
        // sender's own receiver hears it too, which exercises echo
        // suppression in the station layer.
        let receivers: &[usize] = if self.cfg.feed_self {
            &[0, 1]
        } else {
            &[receiver]
        };
        for &index in receivers {
            self.ends[index].service.set_channel_busy(true, start);
        }

        let mut deliveries = Vec::new();
        for &index in receivers {
            let mut decoded = self.ends[index].decoder.process(&audio);
            // Each step ends a transmission, so flush any buffered G3RUH
            // window rather than waiting for a second of audio.
            decoded.extend(self.ends[index].decoder.flush());
            for frame in decoded {
                self.ends[index].service.receive_ax25(&frame.data, end);
                deliveries.push(Delivery {
                    endpoint: index,
                    frame,
                });
            }
        }

        self.now = end;
        // While the carrier is present, a running T1 is paused.  Poll once in
        // that state (T2/T3 still run), then drop carrier and resume T1.
        self.ends[0].service.poll(end);
        self.ends[1].service.poll(end);
        for &index in receivers {
            self.ends[index].service.set_channel_busy(false, end);
        }
        self.ends[0].service.poll(end);
        self.ends[1].service.poll(end);

        StepReport {
            sender: Some(sender),
            frames_sent: frames.len(),
            frames_dropped,
            frames_delivered: deliveries.len(),
            deferred: pending[receiver],
            audio: end - start,
            deliveries,
        }
    }

    /// Advance the channel without transmitting, feeding silence (plus
    /// configured noise) to both receivers and servicing link timers.
    fn idle(&mut self) -> StepReport {
        let step = self.cfg.idle_step;
        let samples = ((step.as_secs_f64() * self.cfg.params.sample_rate).round() as usize).max(1);
        let mut audio = vec![0.0; samples];
        self.add_noise(&mut audio);

        let start = self.now;
        let end = start + self.audio_duration(audio.len());
        let mut deliveries = Vec::new();
        for index in 0..2 {
            let mut decoded = self.ends[index].decoder.process(&audio);
            decoded.extend(self.ends[index].decoder.flush());
            for frame in decoded {
                self.ends[index].service.receive_ax25(&frame.data, end);
                deliveries.push(Delivery {
                    endpoint: index,
                    frame,
                });
            }
        }
        self.now = end;
        self.ends[0].service.poll(end);
        self.ends[1].service.poll(end);

        StepReport {
            sender: None,
            frames_delivered: deliveries.len(),
            audio: end - start,
            deliveries,
            ..StepReport::default()
        }
    }

    /// Step until `done` returns true or `max_audio` of simulated airtime has
    /// elapsed.  Returns whether the condition was met.
    pub fn run_until<F>(&mut self, max_audio: Duration, mut done: F) -> bool
    where
        F: FnMut(&mut AudioLoopback) -> bool,
    {
        let deadline = self.now + max_audio;
        loop {
            if done(self) {
                return true;
            }
            if self.now >= deadline {
                return false;
            }
            self.step();
        }
    }

    /// Run the channel for `duration` of simulated airtime.
    pub fn run_for(&mut self, duration: Duration) {
        let deadline = self.now + duration;
        while self.now < deadline {
            self.step();
        }
    }

    fn audio_duration(&self, samples: usize) -> Duration {
        Duration::from_secs_f64(samples as f64 / self.cfg.params.sample_rate)
    }

    fn add_noise(&mut self, samples: &mut [f32]) {
        let amplitude = self.cfg.noise_amplitude;
        if amplitude <= 0.0 {
            return;
        }
        for sample in samples {
            // xorshift64*, mapped to [-amplitude, amplitude].
            let mut x = self.rng;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.rng = x;
            let unit = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u32 << 24) as f32;
            *sample += (unit * 2.0 - 1.0) * amplitude;
        }
    }
}
