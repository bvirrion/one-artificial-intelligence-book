use iv3_systems::batcher::{serve, Request};
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

#[test]
fn batches_replies_and_absent_clients() {
    let (tx, rx) = channel();
    let mut replies = Vec::new();
    for x in 0..20 {
        let (rtx, rrx) = channel();
        tx.send(Request { x, reply: rtx }).unwrap();
        replies.push(rrx);
    }
    let gone = replies.remove(5); // this client stops listening
    drop(gone);
    drop(tx); // no more requests: serve returns
    let server = thread::spawn(move || {
        serve(rx, 8, Duration::from_millis(50), |xs| xs.iter().map(|x| 10 * x).collect())
    });
    let sizes = server.join().expect("the batcher must not panic on a client that left");
    assert_eq!(sizes, vec![8, 8, 4]);
    for (i, r) in replies.iter().enumerate() {
        let x = if i < 5 { i as i64 } else { i as i64 + 1 };
        assert_eq!(r.recv().unwrap(), 10 * x);
    }
}

#[test]
fn a_lone_request_waits_at_most_max_wait() {
    let (tx, rx) = channel();
    let (rtx, rrx) = channel();
    let server = thread::spawn(move || serve(rx, 8, Duration::from_millis(20), |xs| xs.to_vec()));
    tx.send(Request { x: 3, reply: rtx }).unwrap();
    assert_eq!(rrx.recv_timeout(Duration::from_secs(5)), Ok(3)); // served without a full batch
    drop(tx);
    assert_eq!(server.join().unwrap(), vec![1]);
}
