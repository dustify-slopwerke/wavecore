//! NET/ROM through the real modulator and decoder.
//!
//! This exercises the complete TX/RX chain without a radio: a node produces
//! NET/ROM packets, they are wrapped in AX.25 UI frames, rendered as Bell 202
//! AFSK, decoded by the production streaming receiver, and fed into a second
//! node.  It covers the PID 0xCF path, circuit setup, data, and acknowledgement
//! across the actual DSP.

use std::time::Duration;

use wavecore::ax25::Ax25Frame;
use wavecore::link::Callsign;
use wavecore::live::LiveDecoder;
use wavecore::netrom::NetRomFrame;
use wavecore::netrom_circuit::{CircuitConfig, CircuitState};
use wavecore::netrom_node::{NetRomNode, NetRomNodeConfig, NetRomNodeEvent, NetRomTx};
use wavecore::tx::{AfskParams, TxTiming, build_transmission};

fn cs(s: &str) -> Callsign {
    Callsign::parse(s).unwrap()
}

fn node_cfg(call: &str, neighbour: &str) -> NetRomNodeConfig {
    let mut cfg = NetRomNodeConfig::new(cs(call));
    cfg.alias = call.chars().take(6).collect();
    cfg.neighbours = vec![(cs(neighbour), 200)];
    // Exercise a digipeated AX.25 path through the real modulator/decoder,
    // with a per-neighbour override for unicast traffic.
    cfg.digipeaters = vec![("WIDE1".to_string(), 1, false)];
    cfg.neighbour_digipeaters
        .insert(neighbour.to_string(), vec![("WIDE2".to_string(), 2, false)]);
    cfg.circuit = CircuitConfig {
        window: 4,
        n2: 3,
        t1: Duration::from_secs(10),
        t2: Duration::from_millis(20),
        t4: Duration::from_secs(10),
        ttl: 16,
        paclen: 128,
        spy: false,
        compress: false,
    };
    cfg
}

/// Render one NET/ROM transmission as audio and recover it with the real
/// streaming decoder.
fn through_the_air(node: &NetRomNode, tx: &NetRomTx) -> Ax25Frame {
    let raw = node.wrap_tx(tx);
    // Sanity: the wrapper is a valid AX.25 UI frame with the NET/ROM PID.
    let wrapped = Ax25Frame::parse(&raw).expect("wrapped AX.25 parses");
    assert_eq!(wrapped.pid, Some(wavecore::netrom::NETROM_PID));
    assert!(wrapped.is_ui());

    let params = AfskParams {
        sample_rate: 48_000.0,
        ..Default::default()
    };
    let samples = build_transmission(&raw, &params, &TxTiming::default());
    let mut decoder = LiveDecoder::new(48_000.0, 0, false);
    let frames = decoder.process(&samples);
    assert_eq!(frames.len(), 1, "decoder recovered no frame");
    frames[0].ax25.clone()
}

#[test]
fn netrom_connect_data_and_ack_through_afsk() {
    let mut a = NetRomNode::new(node_cfg("GB7AAA", "GB7BBB"));
    let mut b = NetRomNode::new(node_cfg("GB7BBB", "GB7AAA"));
    let now = Duration::from_millis(1);

    let key = a.connect(&cs("M0AAA"), &cs("GB7BBB"), now).unwrap();

    // CONNREQ across the simulated radio.
    let connreq_tx = a.take_tx();
    assert_eq!(connreq_tx.len(), 1);
    let connreq = through_the_air(&a, &connreq_tx[0]);
    assert_eq!(
        NetRomFrame::parse(&connreq.info).unwrap().opcode(),
        wavecore::netrom::NR_CONNREQ
    );
    b.receive_ax25(&connreq, now);
    assert!(
        b.take_events()
            .iter()
            .any(|e| matches!(e, NetRomNodeEvent::CircuitConnected { incoming: true, .. }))
    );

    // CONNACK back.
    let connack_tx = b.take_tx();
    assert_eq!(connack_tx.len(), 1);
    let connack = through_the_air(&b, &connack_tx[0]);
    a.receive_ax25(&connack, now);
    assert!(a.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitConnected {
            incoming: false,
            ..
        }
    )));
    assert_eq!(a.circuit(key).unwrap().state(), CircuitState::Connected);

    // Data A -> B across the radio.
    a.send_data(key, b"hello over NET/ROM", now).unwrap();
    let info_tx = a.take_tx();
    assert_eq!(info_tx.len(), 1);
    let info = through_the_air(&a, &info_tx[0]);
    b.receive_ax25(&info, now);
    assert!(b.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitData { data, .. } if data == b"hello over NET/ROM"
    )));

    // Delayed INFOACK back to A.
    b.poll(now + Duration::from_millis(30));
    let ack_tx = b.take_tx();
    assert_eq!(ack_tx.len(), 1);
    let ack = through_the_air(&b, &ack_tx[0]);
    a.receive_ax25(&ack, now + Duration::from_millis(30));
    assert_eq!(a.circuit(key).unwrap().outstanding(), 0);
}

#[test]
fn netrom_compression_through_afsk() {
    let mut acfg = node_cfg("GB7AAA", "GB7BBB");
    acfg.circuit.compress = true;
    acfg.circuit.paclen = 32;
    acfg.circuit.window = 32;
    let mut bcfg = node_cfg("GB7BBB", "GB7AAA");
    bcfg.circuit.compress = true;
    bcfg.circuit.paclen = 32;
    bcfg.circuit.window = 32;
    let mut a = NetRomNode::new(acfg);
    let mut b = NetRomNode::new(bcfg);
    let now = Duration::from_millis(1);

    let key = a.connect(&cs("M0AAA"), &cs("GB7BBB"), now).unwrap();
    let connreq_tx = a.take_tx();
    let connreq = through_the_air(&a, &connreq_tx[0]);
    b.receive_ax25(&connreq, now);
    let connack_tx = b.take_tx();
    let connack = through_the_air(&b, &connack_tx[0]);
    a.receive_ax25(&connack, now);
    assert!(a.circuit(key).unwrap().compression_negotiated());
    assert!(
        b.circuits()
            .any(|(_, c)| c.remote_node() == &cs("GB7AAA") && c.compression_negotiated())
    );

    let payload = b"NET/ROM compression through the audio chain. ".repeat(10);
    a.send_data(key, &payload, now).unwrap();
    let txs = a.take_tx();
    assert!(txs.len() > 1, "compressed stream is fragmented");

    let mut received = Vec::new();
    for tx in &txs {
        let frame = through_the_air(&a, tx);
        b.receive_ax25(&frame, now);
        for event in b.take_events() {
            if let NetRomNodeEvent::CircuitData { data, .. } = event {
                received.push(data);
            }
        }
    }
    assert_eq!(received.concat(), payload);
}

/// Hand an AX.25 frame to whichever node it is addressed to.
fn deliver(a: &mut NetRomNode, b: &mut NetRomNode, c: &mut NetRomNode, raw: &[u8]) -> bool {
    let frame = Ax25Frame::parse(raw).expect("valid AX.25");
    match frame.dest.call.as_str() {
        "GB7AAA" => a.receive_ax25(&frame, Duration::ZERO),
        "GB7BBB" => b.receive_ax25(&frame, Duration::ZERO),
        "GB7CCC" => c.receive_ax25(&frame, Duration::ZERO),
        _ => return false,
    }
    true
}

fn pump(a: &mut NetRomNode, b: &mut NetRomNode, c: &mut NetRomNode) {
    for _ in 0..20 {
        let mut moved = 0;
        for tx in a.take_tx() {
            let raw = a.wrap_tx(&tx);
            if deliver(a, b, c, &raw) {
                moved += 1;
            }
        }
        for tx in b.take_tx() {
            let raw = b.wrap_tx(&tx);
            if deliver(a, b, c, &raw) {
                moved += 1;
            }
        }
        for tx in c.take_tx() {
            let raw = c.wrap_tx(&tx);
            if deliver(a, b, c, &raw) {
                moved += 1;
            }
        }
        if moved == 0 {
            break;
        }
    }
}

#[test]
fn three_node_routed_circuit() {
    let now = Duration::ZERO;
    let mut a = NetRomNode::new(node_cfg("GB7AAA", "GB7BBB"));
    let mut bcfg = node_cfg("GB7BBB", "GB7AAA");
    bcfg.neighbours.push((cs("GB7CCC"), 200));
    let mut b = NetRomNode::new(bcfg);
    let mut c = NetRomNode::new(node_cfg("GB7CCC", "GB7BBB"));

    // A reaches C via B; C reaches A via B.  B has direct neighbours.
    a.routes_mut()
        .add_static_route(cs("GB7CCC"), "CCC", cs("GB7BBB"), 200, now);
    c.routes_mut()
        .add_static_route(cs("GB7AAA"), "AAA", cs("GB7BBB"), 200, now);

    let key = a.connect(&cs("M0AAA"), &cs("GB7CCC"), now).unwrap();
    pump(&mut a, &mut b, &mut c);

    assert!(a.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitConnected {
            incoming: false,
            remote_node,
            ..
        } if remote_node == &cs("GB7CCC")
    )));
    assert!(c.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitConnected {
            incoming: true,
            remote_node,
            local_user,
            ..
        } if remote_node == &cs("GB7AAA") && local_user == &cs("M0AAA")
    )));
    assert_eq!(a.circuit(key).unwrap().state(), CircuitState::Connected);

    a.send_data(key, b"routed data", now).unwrap();
    pump(&mut a, &mut b, &mut c);
    assert!(c.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitData { data, .. } if data == b"routed data"
    )));

    // Delayed INFOACK from C travels back through B.
    c.poll(now + Duration::from_millis(30));
    pump(&mut a, &mut b, &mut c);
    assert_eq!(a.circuit(key).unwrap().outstanding(), 0);

    a.disconnect(key, now + Duration::from_millis(40)).unwrap();
    pump(&mut a, &mut b, &mut c);
    assert!(a.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitDisconnected {
            reason: wavecore::netrom_circuit::DisconnectReason::LocalRequest,
            ..
        }
    )));
    assert!(c.take_events().iter().any(|e| matches!(
        e,
        NetRomNodeEvent::CircuitDisconnected {
            reason: wavecore::netrom_circuit::DisconnectReason::PeerRequest,
            ..
        }
    )));
}

#[test]
fn ip_over_netrom_through_afsk() {
    let mut a = NetRomNode::new(node_cfg("GB7AAA", "GB7BBB"));
    let mut b = NetRomNode::new(node_cfg("GB7BBB", "GB7AAA"));
    let payload = vec![0x45, 0x00, 0x00, 0x14, 0xde, 0xad, 0xbe, 0xef];

    a.send_ip(cs("GB7BBB"), payload.clone()).unwrap();
    let tx = a.take_tx();
    assert_eq!(tx.len(), 1);
    let frame = through_the_air(&a, &tx[0]);
    assert_eq!(frame.dest.call, "GB7BBB");
    assert_eq!(frame.pid, Some(wavecore::netrom::NETROM_PID));
    b.receive_ax25(&frame, Duration::ZERO);
    assert!(b.take_events().iter().any(|event| matches!(
        event,
        NetRomNodeEvent::IpPacket { from, to, payload: received }
            if from == &cs("GB7AAA") && to == &cs("GB7BBB") && received == &payload
    )));
}

#[test]
fn netrom_nodes_broadcast_through_afsk() {
    let mut a = NetRomNode::new(node_cfg("GB7AAA", "GB7BBB"));
    let mut b = NetRomNode::new(node_cfg("GB7BBB", "GB7AAA"));
    // Make the broadcast due immediately.
    a.start(Duration::ZERO);
    a.poll(Duration::ZERO);
    let tx = a.take_tx();
    assert_eq!(tx.len(), 1);
    let frame = through_the_air(&a, &tx[0]);
    assert_eq!(frame.dest.call, "NODES");
    assert_eq!(frame.pid, Some(wavecore::netrom::NETROM_PID));
    b.receive_ax25(&frame, Duration::ZERO);
    assert!(
        b.take_events()
            .iter()
            .any(|e| matches!(e, NetRomNodeEvent::NodesHeard { .. }))
    );
    assert!(b.routes().best_route(&cs("GB7AAA")).is_some());
}
