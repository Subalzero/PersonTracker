use std::{io::{Read, Write}, net::{SocketAddr, TcpListener, TcpStream}, sync::{Arc, Condvar, Mutex, atomic::{AtomicBool, AtomicUsize, Ordering}}, thread, time::Duration};

use opencv::{
    core::{Mat, Vector},
    imgcodecs::{imencode, IMWRITE_JPEG_QUALITY},
    prelude::*,
};

struct Shared {
    latest: Mutex<(u64, Arc<Vec<u8>>)>,
    new_frame: Condvar,
    clients: AtomicUsize,
    running: AtomicBool
}

pub struct MjpegServer {
    shared: Arc<Shared>,
    params: Vector<i32>,
    addr: SocketAddr
}

impl MjpegServer {
    pub fn start(addr: &str, quality: i32) -> std::io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            latest: Mutex::new((0, Arc::new(Vec::new()))),
            new_frame: Condvar::new(),
            clients: AtomicUsize::new(0),
            running: AtomicBool::new(true)
        });

        let accept_shared = shared.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                if !accept_shared.running.load(Ordering::SeqCst) {
                    break;
                }
                let shared = accept_shared.clone();
                thread::spawn(move || {
                    shared.clients.fetch_add(1, Ordering::SeqCst);
                    let _ = serve_client(stream, &shared);
                    shared.clients.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });

        Ok(Self {
            shared,
            params: Vector::from_slice(&[IMWRITE_JPEG_QUALITY, quality]),
            addr
        })
    }

    pub fn send(&self, frame: &Mat) -> opencv::Result<()> {
        if self.clients() == 0 || frame.empty() {
            return Ok(());
        }

        let mut buf = Vector::<u8>::new();
        imencode(".jpg", frame, &mut buf, &self.params)?;

        {
            let mut latest = self.shared.latest.lock().unwrap();
            latest.0 += 1;
            latest.1 = Arc::new(buf.to_vec());
        }

        self.shared.new_frame.notify_all();

        Ok(())
    }

    pub fn clients(&self) -> usize {
        self.shared.clients.load(Ordering::SeqCst)
    }
}

impl Drop for MjpegServer {
    fn drop(&mut self) {
        {
            let _guard = self.shared.latest.lock().unwrap();
            self.shared.running.store(false, Ordering::SeqCst);
        }
        self.shared.new_frame.notify_all();

        let mut wake = self.addr;
        if wake.ip().is_unspecified() {
            wake.set_ip([127, 0, 0, 1].into());
        }

        let _ = TcpStream::connect_timeout(&wake, Duration::from_millis(200));
    }
}

fn serve_client(mut stream: TcpStream, shared: &Shared) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut req = [0u8; 1024];
    stream.read(&mut req)?;
    stream.set_read_timeout(Some(Duration::from_millis(1)))?;

    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?; // drop stuck clients
    stream.write_all(
        b"HTTP/1.1 200 OK\r\n\
          Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\
          Cache-Control: no-cache, no-store\r\n\
          Connection: close\r\n\r\n",
    )?;

    let mut last_seq = 0u64;
    loop {
        let jpeg = {
            let guard = shared.latest.lock().unwrap();
            let (guard, wait) = shared.new_frame.wait_timeout_while(guard, Duration::from_secs(1), |l| {
                    l.0 == last_seq && shared.running.load(Ordering::SeqCst)
                }).unwrap();
            
            if !shared.running.load(Ordering::SeqCst) {
                return Ok(());
            }

            if wait.timed_out() {
                None
            } else {
                last_seq = guard.0;

                Some(guard.1.clone())
            }
        };

        let Some(jpeg) = jpeg else {
            if let Ok(0) = stream.peek(&mut [0u8; 1]) {
                return Ok(());
            }
            continue;
        };

        let header = format!("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", jpeg.len());
        stream.write_all(header.as_bytes())?;
        stream.write_all(&jpeg)?;
        stream.write_all(b"\r\n")?;
    }
}