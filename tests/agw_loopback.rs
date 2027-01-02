//! End-to-end AGWPE test: two TCP clients, two servers, and the AX.25 link
//! state machines talking to each other.  No audio hardware or radio.
//!
//! The "channel" between the two stations is a direct hand-off of the AX.25
//! frames each service wants to transmit.  Everything above and below that
//! hand-off is the production code: AGW framing over real TCP sockets, the
//! AGW service, the station router and the connected-mode link layer.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use wavecore::agw::{self, AgwDecoder, AgwMessage};
use wavecore::agw_service::{AgwService, AgwServiceConfig};
use wavecore::net::{AgwServer, AgwServerEvent};
use wavecore::station::StationConfig;

fn service_cfg() -> AgwServiceConfig {
    let mut station = StationConfig::default();
    station.link.window = 4;
    station.link.paclen = 128;
    station.link.t2 = Duration::from_millis(20);
    station.link.t1 = Duration::from_millis(200);
    station.link.n2 = 3;
    station.link.t3 = Duration::from_secs(30);
    AgwServiceConfig {
        station,
        ..Default::default()
    }
}

struct Client {
    stream: TcpStream,
    decoder: AgwDecoder,
    inbox: Vec<AgwMessage>,
}

impl Client {
    fn connect(addr: std::net::SocketAddr) -> Self {
        let stream = TcpStream::connect(addr).unwrap();
        stream.set_nonblocking(true).unwrap();
        Self {
            stream,
            decoder: AgwDecoder::new(),
            inbox: Vec::new(),
        }
    }

    fn send(&mut self, msg: &AgwMessage) {
        self.stream.write_all(&msg.encode()).unwrap();
    }

    fn poll(&mut self) {
        let mut buf = [0u8; 4096];
        loop {
            match self.stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => self.inbox.extend(self.decoder.push(&buf[..n])),
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
    }

    fn wait_for<F>(&mut self, mut pred: F) -> AgwMessage
    where
        F: FnMut(&AgwMessage) -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            self.poll();
            if let Some(pos) = self.inbox.iter().position(&mut pred) {
                return self.inbox.remove(pos);
            }
            assert!(Instant::now() < deadline, "timed out waiting for AGW reply");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

struct Side {
    server: AgwServer,
    service: AgwService,
}

/// Run both sides for a while: move client messages into the services, AGW
/// replies back to the clients, and AX.25 frames across the virtual channel.
fn pump(a: &mut Side, b: &mut Side, ca: &mut Client, cb: &mut Client, now: &mut Duration) {
    for _ in 0..50 {
        *now += Duration::from_millis(5);
        ca.poll();
        cb.poll();

        for event in a.server.poll() {
            match event {
                AgwServerEvent::Message { client, message } => {
                    a.service.handle(client, &message, *now)
                }
                AgwServerEvent::Disconnected(client) => a.service.client_gone(client, *now),
                AgwServerEvent::Connected(_) => {}
            }
        }
        for event in b.server.poll() {
            match event {
                AgwServerEvent::Message { client, message } => {
                    b.service.handle(client, &message, *now)
                }
                AgwServerEvent::Disconnected(client) => b.service.client_gone(client, *now),
                AgwServerEvent::Connected(_) => {}
            }
        }

        a.service.poll(*now);
        b.service.poll(*now);

        for (client, message) in a.service.take_outbound() {
            a.server.send(client, &message);
        }
        for (client, message) in b.service.take_outbound() {
            b.server.send(client, &message);
        }

        // The virtual radio channel.
        let from_a = a.service.take_tx();
        for frame in from_a {
            b.service.receive_ax25(&frame, *now);
        }
        let from_b = b.service.take_tx();
        for frame in from_b {
            a.service.receive_ax25(&frame, *now);
        }

        std::thread::sleep(Duration::from_millis(1));
    }
}

/// After sending raw/monitor toggle requests on one client's stream, wait
/// until that server has processed them.  AGW toggles have no reply; a
/// following `R` (version) request on the same TCP stream is answered only
/// after the toggles, giving the test a deterministic ordering barrier
/// before the other client transmits a frame.
fn sync_after_toggles(
    a: &mut Side,
    b: &mut Side,
    ca: &mut Client,
    cb: &mut Client,
    now: &mut Duration,
    on_b: bool,
) {
    let probe = AgwMessage::new(agw::AGW_VERSION_REQ, 0, "", "", 0, vec![]);
    if on_b {
        cb.send(&probe);
    } else {
        ca.send(&probe);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        pump(a, b, ca, cb, now);
        ca.poll();
        cb.poll();
        let client = if on_b { &mut *cb } else { &mut *ca };
        if let Some(pos) = client
            .inbox
            .iter()
            .position(|m| m.kind() == agw::AGW_VERSION_REQ)
        {
            client.inbox.remove(pos);
            return;
        }
        assert!(Instant::now() < deadline, "toggle sync did not complete");
    }
}

/// Register one callsign on each side and pump until both replies arrive.
fn register_both(a: &mut Side, b: &mut Side, ca: &mut Client, cb: &mut Client, now: &mut Duration) {
    ca.send(&AgwMessage::new(
        agw::AGW_REGISTER,
        0,
        "N0CALL-1",
        "",
        0,
        vec![],
    ));
    cb.send(&AgwMessage::new(
        agw::AGW_REGISTER,
        0,
        "N0CALL-2",
        "",
        0,
        vec![],
    ));
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        pump(a, b, ca, cb, now);
        ca.poll();
        cb.poll();
        let a_ok = ca
            .inbox
            .iter()
            .any(|m| m.kind() == agw::AGW_REGISTER && m.data == vec![1]);
        let b_ok = cb
            .inbox
            .iter()
            .any(|m| m.kind() == agw::AGW_REGISTER && m.data == vec![1]);
        if a_ok && b_ok {
            break;
        }
        assert!(Instant::now() < deadline, "registration did not complete");
    }
    ca.inbox.retain(|m| m.kind() != agw::AGW_REGISTER);
    cb.inbox.retain(|m| m.kind() != agw::AGW_REGISTER);
}

#[test]
fn agw_connected_session_over_tcp() {
    let mut a = Side {
        server: AgwServer::bind("127.0.0.1:0").unwrap(),
        service: AgwService::new(service_cfg()),
    };
    let mut b = Side {
        server: AgwServer::bind("127.0.0.1:0").unwrap(),
        service: AgwService::new(service_cfg()),
    };
    let mut ca = Client::connect(a.server.local_addr());
    let mut cb = Client::connect(b.server.local_addr());

    // Let the servers see the connections.
    let deadline = Instant::now() + Duration::from_secs(3);
    while (a.server.client_count() < 1 || b.server.client_count() < 1) && Instant::now() < deadline
    {
        a.server.poll();
        b.server.poll();
        std::thread::sleep(Duration::from_millis(2));
    }

    let mut now = Duration::ZERO;
    register_both(&mut a, &mut b, &mut ca, &mut cb, &mut now);

    // A connects to B.  B accepts because N0CALL-2 is registered.
    ca.send(&AgwMessage::new(
        agw::AGW_CONNECT,
        0,
        "N0CALL-1",
        "N0CALL-2",
        0,
        vec![],
    ));
    let deadline = Instant::now() + Duration::from_secs(5);
    let connected_b = loop {
        pump(&mut a, &mut b, &mut ca, &mut cb, &mut now);
        ca.poll();
        cb.poll();
        if let Some(pos) = cb.inbox.iter().position(|m| m.kind() == agw::AGW_CONNECTED) {
            break cb.inbox.remove(pos);
        }
        assert!(
            Instant::now() < deadline,
            "no incoming connected notice at B"
        );
    };
    assert_eq!(connected_b.from_call(), "N0CALL-1");
    assert_eq!(connected_b.to_call(), "N0CALL-2");
    let connected_a = ca.wait_for(|m| m.kind() == agw::AGW_CONNECTED);
    assert_eq!(connected_a.from_call(), "N0CALL-2");

    // A -> B data.
    ca.send(&AgwMessage::new(
        agw::AGW_SEND_CONNECTED,
        0,
        "N0CALL-1",
        "N0CALL-2",
        0xF0,
        b"hello B".to_vec(),
    ));
    let deadline = Instant::now() + Duration::from_secs(5);
    let data_b = loop {
        pump(&mut a, &mut b, &mut ca, &mut cb, &mut now);
        cb.poll();
        if let Some(pos) = cb
            .inbox
            .iter()
            .position(|m| m.kind() == agw::AGW_RX_DATA && m.data == b"hello B")
        {
            break cb.inbox.remove(pos);
        }
        assert!(Instant::now() < deadline, "B did not receive A's data");
    };
    assert_eq!(data_b.header.pid, 0xF0);

    // B -> A data (opposite direction, exercising N(S) in both directions).
    cb.send(&AgwMessage::new(
        agw::AGW_SEND_CONNECTED,
        0,
        "N0CALL-2",
        "N0CALL-1",
        0xF0,
        b"hello A".to_vec(),
    ));
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        pump(&mut a, &mut b, &mut ca, &mut cb, &mut now);
        ca.poll();
        if ca
            .inbox
            .iter()
            .any(|m| m.kind() == agw::AGW_RX_DATA && m.data == b"hello A")
        {
            break;
        }
        assert!(Instant::now() < deadline, "A did not receive B's data");
    }

    // A disconnects; both sides report it.
    ca.send(&AgwMessage::new(
        agw::AGW_DISCONNECT,
        0,
        "N0CALL-1",
        "N0CALL-2",
        0,
        vec![],
    ));
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        pump(&mut a, &mut b, &mut ca, &mut cb, &mut now);
        ca.poll();
        cb.poll();
        let a_done = ca.inbox.iter().any(|m| m.kind() == agw::AGW_DISCONNECTED);
        let b_done = cb.inbox.iter().any(|m| m.kind() == agw::AGW_DISCONNECTED);
        if a_done && b_done {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "disconnect did not complete (a={a_done}, b={b_done})"
        );
    }
    assert_eq!(a.service.station().link_count(), 0);
    assert_eq!(b.service.station().link_count(), 0);
}

#[test]
fn agw_unproto_and_raw_reach_the_other_station() {
    let mut a = Side {
        server: AgwServer::bind("127.0.0.1:0").unwrap(),
        service: AgwService::new(service_cfg()),
    };
    let mut b = Side {
        server: AgwServer::bind("127.0.0.1:0").unwrap(),
        service: AgwService::new(service_cfg()),
    };
    let mut ca = Client::connect(a.server.local_addr());
    let mut cb = Client::connect(b.server.local_addr());
    let mut now = Duration::ZERO;

    let deadline = Instant::now() + Duration::from_secs(3);
    while (a.server.client_count() < 1 || b.server.client_count() < 1) && Instant::now() < deadline
    {
        a.server.poll();
        b.server.poll();
        std::thread::sleep(Duration::from_millis(2));
    }

    // B subscribes to raw frames; A sends a UI frame with the 'M' command.
    cb.send(&AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]));
    cb.send(&AgwMessage::new(
        agw::AGW_MONITOR_TOGGLE,
        0,
        "",
        "",
        0,
        vec![],
    ));
    sync_after_toggles(&mut a, &mut b, &mut ca, &mut cb, &mut now, true);
    ca.send(&AgwMessage::new(
        agw::AGW_UNPROTO_XMIT,
        0,
        "N0CALL-1",
        "APRS",
        0xF0,
        b">test".to_vec(),
    ));

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        pump(&mut a, &mut b, &mut ca, &mut cb, &mut now);
        cb.poll();
        if cb.inbox.iter().any(|m| m.kind() == agw::AGW_RAW_RX) {
            break;
        }
        assert!(Instant::now() < deadline, "no raw UI frame at B");
    }
    let raw = cb
        .inbox
        .iter()
        .find(|m| m.kind() == agw::AGW_RAW_RX)
        .unwrap();
    let frame = &raw.data[1..];
    assert_eq!(&frame[frame.len() - 5..], b">test");
    assert!(
        cb.inbox.iter().any(|m| m.kind() == b'U'),
        "monitor subscriber got no UI frame"
    );
}

#[test]
fn agw_kiss_style_raw_transmit_is_delivered() {
    // A raw 'K' send bypasses the link layer and is received as a UI frame.
    let mut a = Side {
        server: AgwServer::bind("127.0.0.1:0").unwrap(),
        service: AgwService::new(service_cfg()),
    };
    let mut b = Side {
        server: AgwServer::bind("127.0.0.1:0").unwrap(),
        service: AgwService::new(service_cfg()),
    };
    let mut ca = Client::connect(a.server.local_addr());
    let mut cb = Client::connect(b.server.local_addr());
    let mut now = Duration::ZERO;
    let deadline = Instant::now() + Duration::from_secs(3);
    while (a.server.client_count() < 1 || b.server.client_count() < 1) && Instant::now() < deadline
    {
        a.server.poll();
        b.server.poll();
        std::thread::sleep(Duration::from_millis(2));
    }
    cb.send(&AgwMessage::new(agw::AGW_RAW_TOGGLE, 0, "", "", 0, vec![]));
    sync_after_toggles(&mut a, &mut b, &mut ca, &mut cb, &mut now, true);

    let ui = wavecore::ax25::build_ui_frame(("N0CALL-1", 1), ("APRS", 0), &[], b">raw");
    let mut data = vec![0u8];
    data.extend_from_slice(&ui);
    ca.send(&AgwMessage::new(agw::AGW_RAW_XMIT, 0, "", "", 0, data));

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        pump(&mut a, &mut b, &mut ca, &mut cb, &mut now);
        cb.poll();
        if cb.inbox.iter().any(|m| m.kind() == agw::AGW_RAW_RX) {
            break;
        }
        assert!(Instant::now() < deadline, "raw frame was not delivered");
    }
    let raw = cb
        .inbox
        .iter()
        .find(|m| m.kind() == agw::AGW_RAW_RX)
        .unwrap();
    assert_eq!(&raw.data[1..], &ui[..]);
}
