//! End-to-end AGW sessions over the real audio DSP, with no hardware.
//!
//! Each test connects two [`AgwService`]s through [`AudioLoopback`]: frames
//! queued by the link layer are rendered as Bell 202 AFSK by the production
//! transmitter, decoded by the production streaming receiver, and delivered to
//! the peer's link layer and AGW service.  Nothing here touches a sound card,
//! PTT line, socket or radio, and simulated time advances deterministically.

use std::time::Duration;

use wavecore::agw::{self, AgwMessage};
use wavecore::agw_service::{AgwService, AgwServiceConfig};
use wavecore::loopback::{AudioLoopback, LoopbackConfig};
use wavecore::net::ClientId;
use wavecore::station::StationConfig;

const CLIENT_A: ClientId = 1;
const CLIENT_B: ClientId = 2;
const CALL_A: &str = "N0CALL-1";
const CALL_B: &str = "N0CALL-2";

fn clients() -> [ClientId; 2] {
    [CLIENT_A, CLIENT_B]
}

fn service_cfg(modulo: u8, t1: Duration) -> AgwServiceConfig {
    let mut station = StationConfig::default();
    station.link.modulo = modulo;
    station.link.window = 4;
    station.link.paclen = 128;
    station.link.t1 = t1;
    station.link.t2 = Duration::from_millis(20);
    station.link.n2 = 4;
    station.link.t3 = Duration::from_secs(30);
    AgwServiceConfig {
        station,
        ..Default::default()
    }
}

/// Short transmitter timing keeps the simulated sessions quick while still
/// giving the receiver real leading/trailing flags to acquire on.
fn loopback_cfg() -> LoopbackConfig {
    let mut cfg = LoopbackConfig::default();
    cfg.timing.tx_delay = Duration::from_millis(50);
    cfg.timing.tx_tail = Duration::from_millis(10);
    cfg
}

struct Rig {
    lb: AudioLoopback,
    inbox: [Vec<AgwMessage>; 2],
}

impl Rig {
    fn new(cfg: LoopbackConfig, modulo: u8, t1: Duration) -> Self {
        Self::new_with(cfg, service_cfg(modulo, t1))
    }

    /// Build both endpoints from one service configuration, so link-layer
    /// options such as XID and multi-SREJ apply symmetrically.
    fn new_with(cfg: LoopbackConfig, service: AgwServiceConfig) -> Self {
        let a = AgwService::new(service.clone());
        let b = AgwService::new(service);
        Self {
            lb: AudioLoopback::new(a, b, cfg),
            inbox: [Vec::new(), Vec::new()],
        }
    }

    fn send(&mut self, side: usize, msg: AgwMessage) {
        let now = self.lb.now();
        self.lb
            .endpoint_mut(side)
            .service_mut()
            .handle(clients()[side], &msg, now);
    }

    fn collect(&mut self) {
        for side in 0..2 {
            let client = clients()[side];
            let out = self.lb.endpoint_mut(side).service_mut().take_outbound();
            self.inbox[side].extend(
                out.into_iter()
                    .filter(|(owner, _)| *owner == client)
                    .map(|(_, msg)| msg),
            );
        }
    }

    /// Advance the simulated channel until `pred` accepts the collected AGW
    /// replies, or the simulated deadline passes.
    fn pump_until<F>(&mut self, max_audio: Duration, mut pred: F) -> bool
    where
        F: FnMut(&[Vec<AgwMessage>; 2]) -> bool,
    {
        let deadline = self.lb.now() + max_audio;
        loop {
            self.collect();
            if pred(&self.inbox) {
                return true;
            }
            if self.lb.now() >= deadline {
                return false;
            }
            self.lb.step();
        }
    }

    fn register_both(&mut self) {
        self.send(
            0,
            AgwMessage::new(agw::AGW_REGISTER, 0, CALL_A, "", 0, vec![]),
        );
        self.send(
            1,
            AgwMessage::new(agw::AGW_REGISTER, 0, CALL_B, "", 0, vec![]),
        );
        self.collect();
        for side in 0..2 {
            assert!(
                self.inbox[side]
                    .iter()
                    .any(|m| m.kind() == agw::AGW_REGISTER && m.data == vec![1]),
                "side {side} did not register"
            );
        }
        self.inbox[0].clear();
        self.inbox[1].clear();
    }

    fn connect(&mut self, max_audio: Duration) {
        self.send(
            0,
            AgwMessage::new(agw::AGW_CONNECT, 0, CALL_A, CALL_B, 0, vec![]),
        );
        assert!(
            self.pump_until(max_audio, |inbox| {
                inbox[0].iter().any(|m| m.kind() == agw::AGW_CONNECTED)
                    && inbox[1].iter().any(|m| m.kind() == agw::AGW_CONNECTED)
            }),
            "connect did not complete through the audio channel"
        );
    }

    fn send_data(&mut self, side: usize, payload: &[u8]) {
        let (from, to) = if side == 0 {
            (CALL_A, CALL_B)
        } else {
            (CALL_B, CALL_A)
        };
        self.send(
            side,
            AgwMessage::new(agw::AGW_SEND_CONNECTED, 0, from, to, 0xF0, payload.to_vec()),
        );
    }

    fn disconnect(&mut self, max_audio: Duration) {
        self.send(
            0,
            AgwMessage::new(agw::AGW_DISCONNECT, 0, CALL_A, CALL_B, 0, vec![]),
        );
        assert!(
            self.pump_until(max_audio, |inbox| {
                inbox[0].iter().any(|m| m.kind() == agw::AGW_DISCONNECTED)
                    && inbox[1].iter().any(|m| m.kind() == agw::AGW_DISCONNECTED)
            }),
            "disconnect did not complete through the audio channel"
        );
    }
}

#[test]
fn agw_connected_session_through_real_audio() {
    let mut rig = Rig::new(loopback_cfg(), 128, Duration::from_millis(2_000));
    rig.register_both();
    rig.connect(Duration::from_secs(20));

    // A -> B over the real modulator/streaming demodulator.
    rig.send_data(0, b"hello B, through the audio DSP");
    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| inbox[1]
            .iter()
            .any(
                |m| m.kind() == agw::AGW_RX_DATA && m.data == b"hello B, through the audio DSP"
            )),
        "B did not receive A's connected-mode data"
    );
    // B -> A (both sequence directions, modulo 128).
    rig.send_data(1, b"hello A, decoded from audio");
    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| inbox[0]
            .iter()
            .any(
                |m| m.kind() == agw::AGW_RX_DATA && m.data == b"hello A, decoded from audio"
            )),
        "A did not receive B's connected-mode data"
    );

    // Assert the payload arrived over the audio path, with the expected PID.
    let data = rig.inbox[1]
        .iter()
        .find(|m| m.kind() == agw::AGW_RX_DATA)
        .expect("no AGW receive-data message");
    assert_eq!(data.header.pid, 0xF0);
    assert_eq!(data.from_call(), CALL_A);
    assert_eq!(data.to_call(), CALL_B);

    rig.disconnect(Duration::from_secs(20));
    assert_eq!(rig.lb.endpoint(0).service().station().link_count(), 0);
    assert_eq!(rig.lb.endpoint(1).service().station().link_count(), 0);

    // The session really went through the DSP: SABME, UA, one information
    // frame each way (the second piggybacks its acknowledgement), DISC and UA.
    assert!(
        rig.lb.transmissions() >= 6,
        "only {} transmissions rendered",
        rig.lb.transmissions()
    );
    assert_eq!(rig.lb.dropped(), 0);
}

#[test]
fn agw_session_through_g3ruh_audio() {
    let mut cfg = loopback_cfg();
    cfg.params.baud = 9600.0;
    let mut rig = Rig::new(cfg, 8, Duration::from_millis(1_000));
    rig.register_both();
    rig.connect(Duration::from_secs(30));

    rig.send_data(0, b"g3ruh audio path");
    assert!(
        rig.pump_until(Duration::from_secs(30), |inbox| inbox[1]
            .iter()
            .any(|m| m.kind() == agw::AGW_RX_DATA && m.data == b"g3ruh audio path")),
        "B did not receive A's connected-mode data over G3RUH"
    );

    // Give the receiver's delayed-acknowledgement timer (T2) time to fire so
    // its RR is exercised through the G3RUH audio path too.
    rig.pump_until(Duration::from_millis(100), |_| false);
    rig.disconnect(Duration::from_secs(30));
    assert_eq!(rig.lb.endpoint(0).service().station().link_count(), 0);
    assert_eq!(rig.lb.endpoint(1).service().station().link_count(), 0);
    assert!(
        rig.lb.transmissions() >= 6,
        "only {} transmissions rendered",
        rig.lb.transmissions()
    );
}

#[test]
fn agw_v20_session_through_real_audio() {
    // Modulo-8 control fields exercise the non-extended parse path on frames
    // recovered from audio.
    let mut rig = Rig::new(loopback_cfg(), 8, Duration::from_millis(2_000));
    rig.register_both();
    rig.connect(Duration::from_secs(20));

    rig.send_data(0, b"v2.0 modulo eight");
    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| {
            inbox[1]
                .iter()
                .any(|m| m.kind() == agw::AGW_RX_DATA && m.data == b"v2.0 modulo eight")
        }),
        "modulo-8 data did not cross the audio channel"
    );

    rig.disconnect(Duration::from_secs(20));
    assert_eq!(rig.lb.endpoint(0).service().station().link_count(), 0);
    assert_eq!(rig.lb.endpoint(1).service().station().link_count(), 0);
}

#[test]
fn raw_ui_and_monitor_through_audio_with_self_echo_suppressed() {
    let mut cfg = loopback_cfg();
    // The sender's own receiver hears its transmission.  The station must
    // drop it rather than deliver an echo to the AGW client.
    cfg.feed_self = true;
    let mut rig = Rig::new(cfg, 128, Duration::from_millis(2_000));
    rig.register_both();

    rig.send(
        1,
        AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]),
    );
    rig.send(
        1,
        AgwMessage::new(agw::AGW_MONITOR_TOGGLE, 0, "", "", 0, vec![]),
    );
    rig.send(
        0,
        AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]),
    );
    rig.send(
        0,
        AgwMessage::new(
            agw::AGW_UNPROTO_XMIT,
            0,
            CALL_A,
            "APRS",
            0xF0,
            b">UI over audio".to_vec(),
        ),
    );

    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| inbox[1]
            .iter()
            .any(|m| m.kind() == agw::AGW_RAW_RX)),
        "B did not receive the raw UI frame"
    );
    let raw = rig.inbox[1]
        .iter()
        .find(|m| m.kind() == agw::AGW_RAW_RX)
        .unwrap();
    assert_eq!(raw.data[0], 0x00, "port nibble");
    let frame = &raw.data[1..];
    assert_eq!(
        &frame[frame.len() - b">UI over audio".len()..],
        b">UI over audio"
    );
    assert!(
        rig.inbox[1].iter().any(|m| m.kind() == b'U'),
        "monitor subscriber got no UI frame"
    );

    // A heard its own transmission (feed_self) but must not see it as a
    // received raw frame.
    rig.lb.run_for(Duration::from_millis(500));
    rig.collect();
    assert!(
        !rig.inbox[0].iter().any(|m| m.kind() == agw::AGW_RAW_RX),
        "station reflected its own transmission back to the AGW client"
    );
}

#[test]
fn connect_recovers_after_a_dropped_transmission() {
    let mut cfg = loopback_cfg();
    // Lose the first SABME: the link must retransmit after T1 through the
    // audio path.
    cfg.drop_transmissions = 1;
    let mut rig = Rig::new(cfg, 128, Duration::from_millis(800));
    rig.register_both();

    rig.connect(Duration::from_secs(20));
    assert_eq!(rig.lb.dropped(), 1);
    assert!(rig.lb.transmissions() >= 2);

    rig.send_data(0, b"after the retry");
    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| inbox[1]
            .iter()
            .any(|m| m.kind() == agw::AGW_RX_DATA && m.data == b"after the retry")),
        "data did not flow after the recovered connect"
    );
    rig.disconnect(Duration::from_secs(20));
}

#[test]
fn v22_session_with_xid_and_multi_srej_through_audio() {
    // The optional v2.2 parameter exchange adds XID frames to the handshake;
    // the connected session must still complete over the real DSP.
    let mut station = StationConfig::default();
    station.link.modulo = 128;
    station.link.window = 4;
    station.link.paclen = 128;
    station.link.t1 = Duration::from_millis(2_000);
    station.link.t2 = Duration::from_millis(20);
    station.link.n2 = 4;
    station.link.t3 = Duration::from_secs(30);
    station.link.negotiate_xid = true;
    station.link.multi_srej = true;
    let service = AgwServiceConfig {
        station,
        ..Default::default()
    };
    let mut rig = Rig::new_with(loopback_cfg(), service);
    rig.register_both();
    rig.connect(Duration::from_secs(20));

    rig.send_data(0, b"xid and multi-srej over audio");
    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| inbox[1]
            .iter()
            .any(
                |m| m.kind() == agw::AGW_RX_DATA && m.data == b"xid and multi-srej over audio"
            )),
        "data did not cross after XID negotiation"
    );
    rig.disconnect(Duration::from_secs(20));
    assert_eq!(rig.lb.endpoint(0).service().station().link_count(), 0);
    assert_eq!(rig.lb.endpoint(1).service().station().link_count(), 0);
}

#[test]
fn session_survives_channel_gain_and_noise() {
    // A quiet, noisy channel: half amplitude plus deterministic uniform
    // noise.  The production receiver must still recover every frame.
    let mut cfg = loopback_cfg();
    cfg.gain = 0.5;
    cfg.noise_amplitude = 0.02;
    let mut rig = Rig::new(cfg, 128, Duration::from_millis(2_000));
    rig.register_both();
    rig.connect(Duration::from_secs(20));

    rig.send_data(0, b"through a noisy channel");
    assert!(
        rig.pump_until(Duration::from_secs(20), |inbox| inbox[1]
            .iter()
            .any(
                |m| m.kind() == agw::AGW_RX_DATA && m.data == b"through a noisy channel"
            )),
        "data did not survive gain and noise"
    );
    rig.disconnect(Duration::from_secs(20));
}
