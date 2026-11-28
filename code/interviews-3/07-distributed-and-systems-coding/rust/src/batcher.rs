use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

pub struct Request {
    pub x: i64,
    pub reply: Sender<i64>,
}

/// Serve requests in batches of at most `max_batch`, waiting at most `max_wait`
/// after a batch's first request. Ends when every sender is dropped; returns
/// the batch sizes. A client that has gone away is skipped, not a panic.
pub fn serve(
    rx: Receiver<Request>,
    max_batch: usize,
    max_wait: Duration,
    model: impl Fn(&[i64]) -> Vec<i64>,
) -> Vec<usize> {
    let mut sizes = Vec::new();
    while let Ok(first) = rx.recv() {
        let deadline = Instant::now() + max_wait;
        let mut batch = vec![first];
        while batch.len() < max_batch {
            let left = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(left) {
                Ok(r) => batch.push(r),
                Err(RecvTimeoutError::Timeout) => break, // waited long enough
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        let xs: Vec<i64> = batch.iter().map(|r| r.x).collect();
        for (r, y) in batch.into_iter().zip(model(&xs)) {
            let _ = r.reply.send(y); // Err only if that client dropped its receiver
        }
        sizes.push(xs.len());
    }
    sizes
}
