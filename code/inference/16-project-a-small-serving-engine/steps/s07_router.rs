// The router of a small serving engine: clients in, one worker out, tokens streamed back.
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

type Clients = Arc<Mutex<HashMap<u64, TcpStream>>>;  // each request's client

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 { return self_test(); }
    let n = |i: usize| args[i].parse::<usize>().expect("router port worker-port");
    let listener = TcpListener::bind(("127.0.0.1", n(1) as u16)).expect("bind");
    serve(listener, n(2) as u16);
}

fn serve(listener: TcpListener, worker: u16) {
    let up = TcpStream::connect(("127.0.0.1", worker)).expect("the worker");
    up.set_nodelay(true).unwrap();
    let clients: Clients = Arc::default();
    let (reader, c) = (BufReader::new(up.try_clone().unwrap()), clients.clone());
    thread::spawn(move || from_worker(reader, c));
    let up = Arc::new(Mutex::new(up));
    for (id, stream) in listener.incoming().enumerate() {
        let (up, clients) = (up.clone(), clients.clone());
        if let Ok(stream) = stream {
            thread::spawn(move || client(stream, id as u64, up, clients));
        }
    }
}

// One thread per client: read its request, "tenant output t1 ... tn", pass it to the worker.
fn client(stream: TcpStream, id: u64, up: Arc<Mutex<TcpStream>>, clients: Clients) {
    stream.set_nodelay(true).unwrap();
    let mut line = String::new();
    if BufReader::new(&stream).read_line(&mut line).unwrap_or(0) == 0 { return; }
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() < 3 { let _ = (&stream).write_all(b"error\n"); return; }
    clients.lock().unwrap().insert(id, stream);
    let request = format!("{id} {}\n", words[1..].join(" "));
    up.lock().unwrap().write_all(request.as_bytes()).expect("the worker");
}

// The worker's lines, "id token" or "id end", each written to its client.
fn from_worker(reader: BufReader<TcpStream>, clients: Clients) {
    for line in reader.lines() {
        let line = line.expect("the worker");
        let (id, word) = line.split_once(' ').expect("id word");
        let id: u64 = id.parse().unwrap();
        let mut clients = clients.lock().unwrap();
        if let Some(mut stream) = clients.get(&id) {  // waits while this client does not read
            let _ = stream.write_all(format!("{word}\n").as_bytes());
        }
        if word == "end" || word == "error" { clients.remove(&id); }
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
        writeln!(out, "{} end", w[0]).unwrap();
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
    thread::spawn(move || serve(router, w));
    let slow = TcpStream::connect(("127.0.0.1", r)).unwrap();  // 20 MB of tokens, never read
    (&slow).write_all(format!("0 20000 {}\n", "7".repeat(1000)).as_bytes()).unwrap();
    thread::sleep(Duration::from_millis(200));
    let answers: Vec<String> = (1..4).map(|t| ask(r, &format!("{t} 3 {t}\n"))).collect();
    let own = answers.iter().enumerate()
        .all(|(i, a)| *a == format!("{0}\n{0}\n{0}\nend\n", i + 1));
    println!("3 clients behind one that reads nothing: each got its own 3 tokens: {}",
             if own { "yes" } else { "no" });
}
