use serde::{Deserialize, Serialize};

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::fmt::format;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use spdlog::prelude::*;
use spdlog::{info, error, warn};

use crate::ServerMsg::Welcome;

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

const OP_TEXT: u8 = 0x1;
const OP_BINARY: u8 = 0x2;
const OP_CLOSE: u8 = 0x8;
const OP_PING: u8 = 0x9;
const OP_PONG: u8 = 0xA;
const MAX_PAYLOAD: u64 = 16 * 1024 * 1024;
const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

// ---------------Messages-------------------

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    Broadcast { text: String },
    Direct { to: u64, text: String }
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    Welcome { id: u64, peers: Vec<u64> },
    Joined { id: u64 },
    Left { id: u64 },
    Broadcast { from: u64, text: String },
    Direct { from: u64, text: String },
    Error { message: String }
}

// ---------------Server----------------

type Clients = Mutex<HashMap<u64, TcpStream>>;

pub struct WsServer {
    addr: SocketAddr,
    clients: Arc<Clients>,
    running: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>
}

impl WsServer {
    pub fn start(addr: &str) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        info!("Server listening on ws://{}", &addr);

        let clients = Arc::new(Mutex::new(HashMap::<u64, TcpStream>::new()));
        let running = Arc::new(AtomicBool::new(true));
        let accept_thread = {
            let clients = clients.clone();
            let running = running.clone();

            thread::spawn(move || Self::accept_loop(listener, clients, running))
        };

        Ok(Self {
            addr,
            clients,
            running,
            accept_thread: Some(accept_thread)
        })
    }

    fn accept_loop(listener: TcpListener, clients: Arc<Clients>, running: Arc<AtomicBool>) {
        for (id, stream) in listener.incoming().enumerate() {
            if !running.load(Ordering::SeqCst) {
                break;
            }

            let stream = match stream {
                Ok(s) => s,
                Err(e) => { error!("accept: {e}"); continue; }
            };

            let id = id as u64;
            let clients = clients.clone();
            thread::spawn(move || {
                let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
                if let Err(e) = Self::handle_client(id, stream, &clients) {
                    if e.kind() != io::ErrorKind::UnexpectedEof {
                        error!("{peer}: {e}");
                    }
                }
                clients.lock().unwrap().remove(&id);
                let left = serde_json::to_string(&ServerMsg::Left { id }).unwrap();
                Self::broadcast(&clients, OP_TEXT, left.as_bytes());
            });
        }
    }

    fn handle_client(id: u64, stream: TcpStream, clients: &Clients) -> io::Result<()> {
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        stream.set_read_timeout(Some(IDLE_TIMEOUT))?;
        let mut writer = stream.try_clone()?;
        let mut reader = BufReader::new(stream);

        Self::handshake(&mut reader, &mut writer)?;

        {
            let mut map = clients.lock().unwrap();
            let peers = map.keys().copied().collect();
            let welcome = serde_json::to_string(&ServerMsg::Welcome { id, peers }).unwrap();
            write_frame(&mut writer, OP_TEXT, welcome.as_bytes(), None)?;

            let joined = serde_json::to_string(&ServerMsg::Joined { id }).unwrap();
            map.retain(|_, s| write_frame(s, OP_TEXT, joined.as_bytes(), None).is_ok());
            map.insert(id, writer);
        }

        let mut awaiting_pong = false;
        loop {
            match reader.fill_buf() {
                Ok([]) => return Ok(()), // peer closed the connection
                Ok(_) => awaiting_pong = false,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if is_timeout(&e) => {
                    if awaiting_pong {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "no response to ping"));
                    }
                    Self::send_to(clients, id, OP_PING, &[])?;
                    awaiting_pong = true;
                    continue;
                }
                Err(e) => return Err(e),
            }

            let (opcode, payload) = read_frame(&mut reader)?;
            match opcode {
                OP_TEXT => Self::route_text(clients, id, &payload),
                OP_BINARY => Self::broadcast(clients, opcode, &payload),
                OP_PING => Self::send_to(clients, id, OP_PONG, &payload)?,
                OP_CLOSE => {
                    let _ = Self::send_to(clients, id, OP_CLOSE, &payload);
                    return Ok(());
                }
                _ => {}
            }
        }
    }

    fn handshake(reader: &mut BufReader<TcpStream>, writer: &mut TcpStream) -> io::Result<()> {
        let mut key: Option<String> = None;

        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "closed during handshake"));
            }
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.trim().eq_ignore_ascii_case("sec-websocket-key") {
                    key = Some(value.trim().to_string());
                }
            }
        }

        let key = key.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing Sec-Websocket-Key"))?;
        let accept = base64(&sha1(format!("{key}{WS_GUID}").as_bytes()));

        write!(
            writer,
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        )
    }

    fn send_to(clients: &Clients, id: u64, opcode: u8, payload: &[u8]) -> io::Result<()> {
        if let Some(s) = clients.lock().unwrap().get_mut(&id) {
            write_frame(s, opcode, payload, None)?;
        }

        Ok(())
    }

    fn send_json(clients: &Clients, id: u64, msg: &ServerMsg) -> io::Result<()> {
        let json = serde_json::to_string(msg).expect("ServerMsg always serializes");

        Self::send_to(clients, id, OP_TEXT, json.as_bytes())
    }

    fn broadcast(clients: &Clients, opcode: u8, payload: &[u8]) {
        clients.lock().unwrap().retain(|_, s| write_frame(s, opcode, payload, None).is_ok());
    }

    fn route_text(clients: &Clients, from: u64, payload: &[u8]) {
        let msg: ClientMsg = match serde_json::from_slice(payload) {
            Ok(m) => m,
            Err(e) => {
                let _ = Self::send_json(clients, from, &ServerMsg::Error { message: format!("bad message: {e}") });
                return;
            }
        };

        match msg {
            ClientMsg::Broadcast { text } => {
                let out = serde_json::to_string(&ServerMsg::Broadcast { from, text }).unwrap();
                Self::broadcast(clients, OP_TEXT, out.as_bytes());
            }
            ClientMsg::Direct { to, text } => {
                let out = serde_json::to_string(&ServerMsg::Direct { from, text }).unwrap();
                let delivered = {
                    let mut map = clients.lock().unwrap();
                    match map.get_mut(&to) {
                        Some(s) => write_frame(s, OP_TEXT, out.as_bytes(), None).is_ok(),
                        None => false,
                    }
                };
                if !delivered {
                    let _ = Self::send_json(clients, from , &ServerMsg::Error { message: format!("client {to} not found") });
                }
            }
        }
    }
}

impl Drop for WsServer {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);

        let mut wake = self.addr;
        if wake.ip().is_unspecified() {
            wake.set_ip(Ipv4Addr::LOCALHOST.into());
        }
        let _ = TcpStream::connect(wake);
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }

        // Close every client
        for (_, mut s) in self.clients.lock().unwrap().drain() {
            let _ = write_frame(&mut s, OP_CLOSE, &[], None);
            let _ = s.shutdown(std::net::Shutdown::Both);
        }

        info!("WsServer stopped.");
    }
}

//-----------------Client-------------------

pub struct WsClient {
    pub id: u64,
    peers: Arc<Mutex<HashSet<u64>>>,
    writer: Arc<Mutex<TcpStream>>,
    reader_thread: Option<JoinHandle<()>>
}

impl WsClient {
    pub fn connect<F>(addr: &str, on_message: F) -> io::Result<Self>
    where 
        F: Fn(u64, ServerMsg) + Send + 'static
    {
        let stream = TcpStream::connect(addr)?;
        stream.set_read_timeout(Some(IDLE_TIMEOUT))?;
        let mut writer = stream.try_clone()?;
        let mut reader = BufReader::new(stream);

        Self::handshake(addr, &mut reader, &mut writer)?;

        // The server always sends Welcome first
        let (_, payload) = read_frame(&mut reader)?;
        let (id, peers) = match serde_json::from_slice(&payload) {
            Ok(ServerMsg::Welcome { id, peers }) => {
                let set: HashSet<u64> = peers.iter().copied().collect();
                on_message(id, ServerMsg::Welcome { id, peers });
                (id, Arc::new(Mutex::new(set)))
            },
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "expected welcome message"))
        };

        let writer = Arc::new(Mutex::new(writer));
        let w = writer.clone();

        let p = peers.clone();
        let reader_thread = thread::spawn(move || {
            let mut awaiting_pong = false;
            loop {
                // Same idle detection as the server: ping on silence, give up if still silent
                match reader.fill_buf() {
                    Ok([]) => break, // server closed the connection
                    Ok(_) => awaiting_pong = false,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if is_timeout(&e) => {
                        if awaiting_pong {
                            error!("client {id}: server not responding");
                            break;
                        }

                        if write_frame(&mut *w.lock().unwrap(), OP_PING, &[], Some(random_bytes())).is_err() {
                            break;
                        }
                        awaiting_pong = true;
                        continue;
                    }
                    Err(_) => break
                }

                let (opcode, payload) = match read_frame(&mut reader) {
                    Ok(f) => f,
                    Err(_) => break
                };

                match opcode {
                    OP_TEXT => match serde_json::from_slice::<ServerMsg>(&payload) {
                        Ok(msg) => {
                            match &msg {
                                ServerMsg::Joined { id } => { p.lock().unwrap().insert(*id); },
                                ServerMsg::Left { id } => { p.lock().unwrap().remove(id); },
                                _ => {}
                            }
                            on_message(id, msg);
                        },
                        Err(e) => error!("client {id}: bad json: {e}")
                    },
                    OP_PING => {
                        let _ = write_frame(&mut *w.lock().unwrap(), OP_PONG, &payload, Some(random_bytes()));
                    },
                    OP_CLOSE => break,
                    _ => {}
                }
            }
            // Connection is gone: shut the socket so later sends fail instead of writing into the void
            let _ = w.lock().unwrap().shutdown(Shutdown::Both);
            p.lock().unwrap().clear();
        });

        Ok(Self {
            id,
            peers: peers.clone(),
            writer,
            reader_thread: Some(reader_thread)
        })
    }

    pub fn is_connected(&self) -> bool {
        self.reader_thread.as_ref().is_some_and(|t| !t.is_finished())
    }

    pub fn peers(&self) -> Vec<u64> {
        self.peers.lock().unwrap().iter().copied().collect()
    }

    pub fn broadcast(&self, text: &str) -> io::Result<()> {
        self.send(&ClientMsg::Broadcast { text: text.to_string() })
    }

    pub fn direct(&self, to: u64, text: &str) -> io::Result<()> {
        self.send(&ClientMsg::Direct { to, text: text.to_string() })
    }

    pub fn close(&self) -> io::Result<()> {
        let mut s = self.writer.lock().unwrap();
        let result = write_frame(&mut *s, OP_CLOSE, &[], Some(random_bytes()));
        let _ = s.shutdown(Shutdown::Both);

        result
    }

    fn send(&self, msg: &ClientMsg) -> io::Result<()> {
        let json = serde_json::to_string(msg).expect("ClientMsg always serializes");

        write_frame(&mut *self.writer.lock().unwrap(), OP_TEXT, json.as_bytes(), Some(random_bytes()))
    }

    fn handshake(addr: &str, reader: &mut BufReader<TcpStream>, writer: &mut TcpStream) -> io::Result<()> {
        let key = base64(&random_bytes::<16>());
        write!(
            writer,
            "GET / HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )?;

        let mut status = String::new();
        reader.read_line(&mut status)?;
        if !status.starts_with("HTTP/1.1 101") {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("upgrade refused: {}", status.trim_end())));
        }

        let expected = base64(&sha1(format!("{key}{WS_GUID}").as_bytes()));
        let mut accepted = false;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "closed during handshake"));
            }
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.trim().eq_ignore_ascii_case("sec-websocket-accept") && value.trim() == expected {
                    accepted = true;
                }
            }
        }

        match accepted {
            true => Ok(()),
            false => Err(io::Error::new(io::ErrorKind::InvalidData, "bad Sec-WebSocket-Accept"))
        }
    }
}

impl Drop for WsClient {
    fn drop(&mut self) {
        let _ = self.close();
        if let Some(t) = self.reader_thread.take() {
            let _ = t.join();
        }
    }
}

// ---------- Framing (shared by server and client) ----------

fn read_frame(r: &mut impl Read) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 2];
    r.read_exact(&mut hdr)?;
    let opcode = hdr[0] & 0x0F;
    let masked = hdr[1] & 0x80 != 0;

    let mut len = (hdr[1] & 0x7F) as u64;
    if len == 126 {
        let mut b = [0u8; 2];
        r.read_exact(&mut b)?;
        len = u16::from_be_bytes(b) as u64;
    } else if len == 127 {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        len = u64::from_be_bytes(b);
    }
    if len > MAX_PAYLOAD {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame too large"));
    }

    let mut mask = [0u8; 4];
    if masked {
        r.read_exact(&mut mask)?;
    }
    let mut payload = vec![0u8; len as usize];
    r.read_exact(&mut payload)?;
    if masked {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i % 4];
        }
    }
    Ok((opcode, payload))
}

/// `mask` is Some for client -> server frames, None for server -> client.
fn write_frame(w: &mut impl Write, opcode: u8, payload: &[u8], mask: Option<[u8; 4]>) -> io::Result<()> {
    let mut frame = Vec::with_capacity(payload.len() + 14);
    frame.push(0x80 | opcode);

    let mask_bit = if mask.is_some() { 0x80 } else { 0 };
    match payload.len() {
        n if n < 126 => frame.push(mask_bit | n as u8),
        n if n <= 0xFFFF => {
            frame.push(mask_bit | 126);
            frame.extend_from_slice(&(n as u16).to_be_bytes());
        }
        n => {
            frame.push(mask_bit | 127);
            frame.extend_from_slice(&(n as u64).to_be_bytes());
        }
    }

    match mask {
        Some(m) => {
            frame.extend_from_slice(&m);
            frame.extend(payload.iter().enumerate().map(|(i, b)| b ^ m[i % 4]));
        }
        None => frame.extend_from_slice(payload),
    }
    w.write_all(&frame)
}

// ---------- Helpers ----------

fn is_timeout(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
}

/// Non-cryptographic random bytes from std's randomly seeded hasher.
/// Good enough for WebSocket keys and masks; not for security.
fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    for chunk in out.chunks_mut(8) {
        let v = RandomState::new().build_hasher().finish().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    out
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for i in 0..80 {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(w[i]);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, v) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}