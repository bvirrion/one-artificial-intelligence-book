use iv3_systems::bqueue::BoundedQueue;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[test]
fn every_item_once_and_close_wakes_everyone() {
    let q = Arc::new(BoundedQueue::new(16));
    let (done_tx, done_rx) = mpsc::channel();
    let consumers: Vec<_> = (0..4)
        .map(|_| {
            let (q, done) = (q.clone(), done_tx.clone());
            thread::spawn(move || {
                let (mut sum, mut n) = (0i64, 0i64);
                while let Some(v) = q.pop() {
                    sum += v;
                    n += 1;
                }
                done.send((sum, n)).unwrap();
            })
        })
        .collect();
    let producers: Vec<_> = (0..3i64)
        .map(|p| {
            let q = q.clone();
            thread::spawn(move || (0..20_000).for_each(|i| q.push(p * 100_000 + i).unwrap()))
        })
        .collect();
    producers.into_iter().for_each(|t| t.join().unwrap());
    thread::sleep(Duration::from_millis(100)); // the consumers now wait, empty
    q.close();
    let (mut sum, mut n) = (0, 0);
    for _ in 0..4 {
        // a consumer that never wakes shows up here as a timeout, not as a hung test
        let got = done_rx.recv_timeout(Duration::from_secs(10));
        let (s, k) = got.expect("a consumer never woke");
        sum += s;
        n += k;
    }
    consumers.into_iter().for_each(|t| t.join().unwrap());
    let want: i64 = (0..3i64).map(|p| (0..20_000).map(|i| p * 100_000 + i).sum::<i64>()).sum();
    assert_eq!((n, sum), (60_000, want));
    assert_eq!(q.push(7), Err(7)); // closed: the item comes back
}
