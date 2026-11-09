// The router of a small serving engine: clients in, one worker out, tokens streamed back.
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

const W_IN: f64 = 1.0; // prompt and output tokens, weighed as chapter 11's counter does
const W_OUT: f64 = 2.0;

struct Waiting { tenant: u32, prompt: usize, line: String }

#[derive(Default)]
struct State {
    queue: Vec<Waiting>,
    flight: usize,                                 // requests at the worker
    clients: HashMap<u64, (u32, Sender<String>)>,  // a request's tenant and client's channel
    counter: HashMap<u32, f64>,                    // each tenant's service, weighted tokens
    last: u32,                                     // the tenant served last
}
type Shared = Arc<(Mutex<State>, Condvar)>;
type Up = Arc<Mutex<TcpStream>>;  // the worker's socket, written by dispatch and cancels

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 { return self_test(); }
    let n = |i: usize| args[i].parse::<usize>().expect("router port worker-port slots limit");
    let listener = TcpListener::bind(("127.0.0.1", n(1) as u16)).expect("bind");
    serve(listener, n(2) as u16, n(3), n(4));
}

fn serve(listener: TcpListener, worker: u16, slots: usize, limit: usize) {
    let stream = TcpStream::connect(("127.0.0.1", worker)).expect("the worker");
    stream.set_nodelay(true).unwrap();
    let shared: Shared = Arc::default();
    let reader = BufReader::new(stream.try_clone().unwrap());
    let up: Up = Arc::new(Mutex::new(stream));
    let (s1, s2, u2) = (shared.clone(), shared.clone(), up.clone());
    thread::spawn(move || from_worker(reader, s1));
    thread::spawn(move || dispatch(u2, s2, slots));
    for (id, stream) in listener.incoming().enumerate() {
        let (shared, up) = (shared.clone(), up.clone());
        let most = slots + limit;  // at the worker or waiting: past that, refuse
        if let Ok(stream) = stream {
            thread::spawn(move || client(stream, id as u64, shared, up, most));
        }
    }
}

// One thread per client: read its request, "tenant output t1 ... tn"; queue or refuse it at
// once; then write its tokens as they come, so that a slow client holds no one but itself.
fn client(stream: TcpStream, id: u64, shared: Shared, up: Up, most: usize) {
    stream.set_nodelay(true).unwrap();
    let mut line = String::new();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    if reader.read_line(&mut line).unwrap_or(0) == 0 { return; }
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() < 3 { let _ = (&stream).write_all(b"error\n"); return; }
    let (tenant, rest) = (words[0].parse().unwrap_or(0), words[1..].join(" "));
    let (tx, rx) = channel();
    {
        let (lock, wake) = &*shared;
        let mut st = lock.lock().unwrap();
        if st.flight + st.queue.len() >= most {
            drop(st);
            let _ = (&stream).write_all(b"rejected\n");
            return;
        }
        lift(&mut st, tenant);
        let line = format!("{id} {rest}\n");
        st.queue.push(Waiting { tenant, prompt: words.len() - 2, line });
        st.clients.insert(id, (tenant, tx));
        wake.notify_all();
    }
    let watch = shared.clone();
    thread::spawn(move || {  // the client's next line, or its end of input: cancel
        let _ = reader.read_line(&mut String::new());
        cancel(id, &watch, &up);
    });
    for token in rx { if (&stream).write_all(token.as_bytes()).is_err() { break; } }
}

// Still in the queue: drop it here. At the worker: tell it, and its end line will follow.
fn cancel(id: u64, shared: &Shared, up: &Up) {
    let mut st = shared.0.lock().unwrap();
    let mine = format!("{id} ");
    if let Some(k) = st.queue.iter().position(|w| w.line.starts_with(&mine)) {
        st.queue.remove(k);
        if let Some((_, tx)) = st.clients.remove(&id) {
            let _ = tx.send("end 0 0 0\n".into());  // nothing computed
        }
    } else if st.clients.contains_key(&id) {
        drop(st);
        let _ = up.lock().unwrap().write_all(format!("cancel {id}\n").as_bytes());
    }
}

fn lift(st: &mut State, tenant: u32) {  // back from idle, no credit for it (chapter 11)
    if st.queue.iter().any(|w| w.tenant == tenant) { return; }
    let low = st.queue.iter().map(|w| st.counter[&w.tenant]).fold(f64::INFINITY, f64::min);
    let low = if low.is_finite() { low } else { *st.counter.get(&st.last).unwrap_or(&0.0) };
    let c = st.counter.entry(tenant).or_insert(0.0);
    *c = c.max(low);
}

// Whenever the worker has a free slot, send it the request of the least served tenant.
fn dispatch(up: Up, shared: Shared, slots: usize) {
    let (lock, wake) = &*shared;
    loop {
        let mut st = lock.lock().unwrap();
        while st.queue.is_empty() || st.flight >= slots { st = wake.wait(st).unwrap(); }
        let k = (0..st.queue.len()).min_by(|&a, &b| {
            st.counter[&st.queue[a].tenant].total_cmp(&st.counter[&st.queue[b].tenant])
        }).unwrap();
        let w = st.queue.remove(k);
        *st.counter.get_mut(&w.tenant).unwrap() += W_IN * w.prompt as f64;
        st.flight += 1;
        st.last = w.tenant;
        drop(st);  // never write to the worker under the lock: its answers need the lock
        up.lock().unwrap().write_all(w.line.as_bytes()).expect("the worker");
    }
}

// The worker's lines, "id token" or "id end", each to its client's channel, never a socket.
fn from_worker(reader: BufReader<TcpStream>, shared: Shared) {
    let (lock, wake) = &*shared;
    for line in reader.lines() {
        let line = line.expect("the worker");
        let (id, word) = line.split_once(' ').expect("id word");
        let id: u64 = id.parse().unwrap();
        let mut guard = lock.lock().unwrap();
        let st = &mut *guard;
        let head = word.split(' ').next().unwrap();  // "end prompt cached output"
        if head == "end" || head == "error" {
            if let Some((_, tx)) = st.clients.remove(&id) {
                let _ = tx.send(format!("{word}\n"));
            }
            st.flight -= 1;
            wake.notify_all();
        } else if let Some((tenant, tx)) = st.clients.get(&id) {
            let _ = tx.send(format!("{word}\n"));
            *st.counter.get_mut(tenant).unwrap() += W_OUT;
        }
    }
}

// A stand-in worker: for "id output t1 ... tn" it writes t1 output times, then "id end".
fn stand_in(listener: TcpListener) {
    let (stream, _) = listener.accept().unwrap();
    let mut out = std::io::BufWriter::new(stream.try_clone().unwrap());
    for line in BufReader::new(stream).lines() {
        let line = line.unwrap();
        let w: Vec<&str> = line.split(' ').collect();
        for _ in 0..w[1].parse::<usize>().unwrap() {
            writeln!(out, "{} {}", w[0], w[2]).unwrap();
        }
        writeln!(out, "{} end {} 0 {}", w[0], w.len() - 2, w[1]).unwrap();
        out.flush().unwrap();
    }
}

fn ask(port: u16, request: &str) -> String {  // the answer, or what came before 2 s silent
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    s.write_all(request.as_bytes()).unwrap();
    let mut got = String::new();
    let _ = s.read_to_string(&mut got);
    got
}

fn self_test() {
    let worker = TcpListener::bind("127.0.0.1:0").unwrap();
    let router = TcpListener::bind("127.0.0.1:0").unwrap();
    let (w, r) = (worker.local_addr().unwrap().port(), router.local_addr().unwrap().port());
    thread::spawn(move || stand_in(worker));
    thread::spawn(move || serve(router, w, 4, 8));
    let slow = TcpStream::connect(("127.0.0.1", r)).unwrap();  // 20 MB of tokens, never read
    (&slow).write_all(format!("0 20000 {}\n", "7".repeat(1000)).as_bytes()).unwrap();
    thread::sleep(Duration::from_millis(200));
    let answers: Vec<String> = (1..4).map(|t| ask(r, &format!("{t} 3 {t}\n"))).collect();
    let own = answers.iter().enumerate()
        .all(|(i, a)| *a == format!("{0}\n{0}\n{0}\nend 1 0 3\n", i + 1));
    println!("3 clients behind one that reads nothing: each got its own 3 tokens: {}",
             if own { "yes" } else { "no" });
}
