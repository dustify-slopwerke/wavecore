//! TCP transport for the KISS and AGWPE servers.
//!
//! [`TcpHub`] accepts connections, reads raw bytes from each client on a
//! dedicated thread, and lets the owner write to individual clients through
//! an unbounded queue.  [`KissServer`] and [`AgwServer`] layer the respective
//! protocols on top, so the event loop only deals in decoded frames.
//!
//! The design keeps socket I/O off the audio/link thread: the main loop drains
//! events with a short timeout and keeps servicing timers and audio.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use crate::agw::{AgwDecoder, AgwMessage};
use crate::kiss::{KissDecoder, KissFrame};

pub type ClientId = u64;

#[derive(Clone, Debug)]
pub enum HubEvent {
    Connected(ClientId),
    Data(ClientId, Vec<u8>),
    Disconnected(ClientId),
}

/// A TCP listener with per-client reader and writer threads.
pub struct TcpHub {
    addr: std::net::SocketAddr,
    rx: mpsc::Receiver<HubEvent>,
    writers: Arc<Mutex<HashMap<ClientId, mpsc::Sender<Vec<u8>>>>>,
    stop: Arc<AtomicBool>,
    accept_thread: Option<thread::JoinHandle<()>>,
}

impl TcpHub {
    pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local = listener.local_addr()?;
        let (tx, rx) = mpsc::channel();
        let writers = Arc::new(Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let next_id = Arc::new(AtomicU64::new(1));

        let accept_thread = {
            let writers = writers.clone();
            let stop = stop.clone();
            thread::Builder::new()
                .name("tcp-accept".into())
                .spawn(move || accept_loop(listener, tx, writers, stop, next_id))?
        };

        Ok(Self {
            addr: local,
            rx,
            writers,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.addr
    }

    pub fn client_count(&self) -> usize {
        self.writers.lock().unwrap().len()
    }

    /// Non-blocking event drain.
    pub fn try_recv(&self) -> Option<HubEvent> {
        self.rx.try_recv().ok()
    }

    /// Wait up to `timeout` for one event.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<HubEvent> {
        self.rx.recv_timeout(timeout).ok()
    }

    /// Queue bytes for one client.  Returns false if it is gone.
    pub fn send(&self, client: ClientId, bytes: Vec<u8>) -> bool {
        let tx = self.writers.lock().unwrap().get(&client).cloned();
        match tx {
            Some(tx) => tx.send(bytes).is_ok(),
            None => false,
        }
    }

    /// Queue bytes for every connected client.
    pub fn broadcast(&self, bytes: Vec<u8>) {
        let senders: Vec<_> = self.writers.lock().unwrap().values().cloned().collect();
        for tx in senders {
            let _ = tx.send(bytes.clone());
        }
    }
}

impl Drop for TcpHub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
    }
}

fn accept_loop(
    listener: TcpListener,
    events: mpsc::Sender<HubEvent>,
    writers: Arc<Mutex<HashMap<ClientId, mpsc::Sender<Vec<u8>>>>>,
    stop: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let id = next_id.fetch_add(1, Ordering::SeqCst);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                let (out_tx, out_rx) = mpsc::channel::<Vec<u8>>();
                writers.lock().unwrap().insert(id, out_tx);
                if events.send(HubEvent::Connected(id)).is_err() {
                    break;
                }
                spawn_writer(
                    id,
                    stream.try_clone().expect("clone tcp stream"),
                    out_rx,
                    stop.clone(),
                );
                spawn_reader(id, stream, events.clone(), writers.clone(), stop.clone());
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

fn spawn_reader(
    id: ClientId,
    mut stream: TcpStream,
    events: mpsc::Sender<HubEvent>,
    writers: Arc<Mutex<HashMap<ClientId, mpsc::Sender<Vec<u8>>>>>,
    stop: Arc<AtomicBool>,
) {
    let _ = thread::Builder::new()
        .name(format!("tcp-rx-{id}"))
        .spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if events.send(HubEvent::Data(id, buf[..n].to_vec())).is_err() {
                            break;
                        }
                    }
                    Err(ref e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        continue;
                    }
                    Err(_) => break,
                }
            }
            writers.lock().unwrap().remove(&id);
            let _ = events.send(HubEvent::Disconnected(id));
        });
}

fn spawn_writer(
    id: ClientId,
    mut stream: TcpStream,
    rx: mpsc::Receiver<Vec<u8>>,
    stop: Arc<AtomicBool>,
) {
    let _ = thread::Builder::new()
        .name(format!("tcp-tx-{id}"))
        .spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(bytes) => {
                        if stream.write_all(&bytes).is_err() || stream.flush().is_err() {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });
}

// ---------------------------------------------------------------------------
// KISS server
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum KissServerEvent {
    Connected(ClientId),
    Frame { client: ClientId, frame: KissFrame },
    Disconnected(ClientId),
}

/// KISS-over-TCP server.  Every client speaks the same transparent KISS
/// protocol; the hub does not run a link layer.
pub struct KissServer {
    hub: TcpHub,
    decoders: HashMap<ClientId, KissDecoder>,
}

impl KissServer {
    pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Self> {
        Ok(Self {
            hub: TcpHub::bind(addr)?,
            decoders: HashMap::new(),
        })
    }

    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.hub.local_addr()
    }

    pub fn client_count(&self) -> usize {
        self.hub.client_count()
    }

    /// Drain all currently buffered events.
    pub fn poll(&mut self) -> Vec<KissServerEvent> {
        let mut out = Vec::new();
        while let Some(event) = self.hub.try_recv() {
            self.handle(event, &mut out);
        }
        out
    }

    /// Wait up to `timeout` for at least one event.
    pub fn poll_timeout(&mut self, timeout: Duration) -> Vec<KissServerEvent> {
        let mut out = Vec::new();
        if let Some(event) = self.hub.recv_timeout(timeout) {
            self.handle(event, &mut out);
        }
        while let Some(event) = self.hub.try_recv() {
            self.handle(event, &mut out);
        }
        out
    }

    fn handle(&mut self, event: HubEvent, out: &mut Vec<KissServerEvent>) {
        match event {
            HubEvent::Connected(id) => {
                self.decoders.insert(id, KissDecoder::new());
                out.push(KissServerEvent::Connected(id));
            }
            HubEvent::Data(id, bytes) => {
                let decoder = self.decoders.entry(id).or_default();
                for frame in decoder.push(&bytes) {
                    out.push(KissServerEvent::Frame { client: id, frame });
                }
            }
            HubEvent::Disconnected(id) => {
                self.decoders.remove(&id);
                out.push(KissServerEvent::Disconnected(id));
            }
        }
    }

    pub fn send(&self, client: ClientId, frame: &KissFrame) -> bool {
        self.hub.send(client, frame.encode())
    }

    pub fn broadcast(&self, frame: &KissFrame) {
        self.hub.broadcast(frame.encode());
    }
}

// ---------------------------------------------------------------------------
// AGWPE server
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum AgwServerEvent {
    Connected(ClientId),
    Message {
        client: ClientId,
        message: AgwMessage,
    },
    Disconnected(ClientId),
}

/// AGWPE-over-TCP server.
pub struct AgwServer {
    hub: TcpHub,
    decoders: HashMap<ClientId, AgwDecoder>,
}

impl AgwServer {
    pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Self> {
        Ok(Self {
            hub: TcpHub::bind(addr)?,
            decoders: HashMap::new(),
        })
    }

    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.hub.local_addr()
    }

    pub fn client_count(&self) -> usize {
        self.hub.client_count()
    }

    pub fn poll(&mut self) -> Vec<AgwServerEvent> {
        let mut out = Vec::new();
        while let Some(event) = self.hub.try_recv() {
            self.handle(event, &mut out);
        }
        out
    }

    pub fn poll_timeout(&mut self, timeout: Duration) -> Vec<AgwServerEvent> {
        let mut out = Vec::new();
        if let Some(event) = self.hub.recv_timeout(timeout) {
            self.handle(event, &mut out);
        }
        while let Some(event) = self.hub.try_recv() {
            self.handle(event, &mut out);
        }
        out
    }

    fn handle(&mut self, event: HubEvent, out: &mut Vec<AgwServerEvent>) {
        match event {
            HubEvent::Connected(id) => {
                self.decoders.insert(id, AgwDecoder::new());
                out.push(AgwServerEvent::Connected(id));
            }
            HubEvent::Data(id, bytes) => {
                let decoder = self.decoders.entry(id).or_default();
                for message in decoder.push(&bytes) {
                    out.push(AgwServerEvent::Message {
                        client: id,
                        message,
                    });
                }
            }
            HubEvent::Disconnected(id) => {
                self.decoders.remove(&id);
                out.push(AgwServerEvent::Disconnected(id));
            }
        }
    }

    pub fn send(&self, client: ClientId, message: &AgwMessage) -> bool {
        self.hub.send(client, message.encode())
    }

    pub fn broadcast(&self, message: &AgwMessage) {
        self.hub.broadcast(message.encode());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agw;
    use std::net::TcpStream;

    fn connect_to(addr: std::net::SocketAddr) -> TcpStream {
        let s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s
    }

    fn wait_kiss_event<F>(server: &mut KissServer, mut pred: F) -> KissServerEvent
    where
        F: FnMut(&KissServerEvent) -> bool,
    {
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            for e in server.poll_timeout(Duration::from_millis(100)) {
                if pred(&e) {
                    return e;
                }
            }
        }
        panic!("no matching KISS event");
    }

    fn wait_agw_event<F>(server: &mut AgwServer, mut pred: F) -> AgwServerEvent
    where
        F: FnMut(&AgwServerEvent) -> bool,
    {
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            for e in server.poll_timeout(Duration::from_millis(100)) {
                if pred(&e) {
                    return e;
                }
            }
        }
        panic!("no matching AGW event");
    }

    #[test]
    fn kiss_tcp_round_trip() {
        let mut server = KissServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        let mut client = connect_to(addr);

        let connected =
            wait_kiss_event(&mut server, |e| matches!(e, KissServerEvent::Connected(_)));
        let id = match connected {
            KissServerEvent::Connected(id) => id,
            _ => unreachable!(),
        };

        let out = KissFrame::data(0, b"\x82\xa0hello\xff");
        client.write_all(&out.encode()).unwrap();
        let got = wait_kiss_event(&mut server, |e| matches!(e, KissServerEvent::Frame { .. }));
        match got {
            KissServerEvent::Frame { client: c, frame } => {
                assert_eq!(c, id);
                assert_eq!(frame, out);
            }
            _ => unreachable!(),
        }

        let reply = KissFrame::data(0, b"reply");
        assert!(server.send(id, &reply));
        let mut buf = vec![0u8; 64];
        let n = client.read(&mut buf).unwrap();
        let mut dec = KissDecoder::new();
        let frames = dec.push(&buf[..n]);
        assert_eq!(frames, vec![reply]);
    }

    #[test]
    fn kiss_broadcast_reaches_multiple_clients() {
        let mut server = KissServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        let mut c1 = connect_to(addr);
        let mut c2 = connect_to(addr);
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while server.client_count() < 2 && std::time::Instant::now() < deadline {
            server.poll_timeout(Duration::from_millis(50));
        }
        assert_eq!(server.client_count(), 2);

        let frame = KissFrame::data(0, b"broadcast");
        server.broadcast(&frame);
        let wire = frame.encode();
        for client in [&mut c1, &mut c2] {
            let mut buf = vec![0u8; 64];
            let n = client.read(&mut buf).unwrap();
            assert_eq!(&buf[..n], &wire[..]);
        }
    }

    #[test]
    fn agw_tcp_round_trip() {
        let mut server = AgwServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        let mut client = connect_to(addr);

        let connected = wait_agw_event(&mut server, |e| matches!(e, AgwServerEvent::Connected(_)));
        let id = match connected {
            AgwServerEvent::Connected(id) => id,
            _ => unreachable!(),
        };

        let req = agw::AgwMessage::new(agw::AGW_VERSION_REQ, 0, "", "", 0, vec![]);
        client.write_all(&req.encode()).unwrap();
        let got = wait_agw_event(&mut server, |e| matches!(e, AgwServerEvent::Message { .. }));
        match got {
            AgwServerEvent::Message { client: c, message } => {
                assert_eq!(c, id);
                assert_eq!(message.kind(), agw::AGW_VERSION_REQ);
            }
            _ => unreachable!(),
        }

        let reply = agw::version_reply();
        assert!(server.send(id, &reply));
        let mut buf = vec![0u8; 128];
        let n = client.read(&mut buf).unwrap();
        let mut dec = AgwDecoder::new();
        assert_eq!(dec.push(&buf[..n]), vec![reply]);
    }

    #[test]
    fn client_disconnect_is_reported() {
        let mut server = KissServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        {
            let _client = connect_to(addr);
            wait_kiss_event(&mut server, |e| matches!(e, KissServerEvent::Connected(_)));
        }
        // Dropping the stream closes it; the reader thread notices promptly.
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut saw = false;
        while std::time::Instant::now() < deadline && !saw {
            for e in server.poll_timeout(Duration::from_millis(100)) {
                if matches!(e, KissServerEvent::Disconnected(_)) {
                    saw = true;
                }
            }
        }
        assert!(saw);
        assert_eq!(server.client_count(), 0);
    }
}
