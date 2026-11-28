use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

/// A bounded blocking queue: `push` blocks while full and hands the item back
/// once closed; `pop` blocks while empty, and gives None once closed and drained.
pub struct BoundedQueue<T> {
    state: Mutex<(VecDeque<T>, bool)>, // the items, and whether it is closed
    not_full: Condvar,
    not_empty: Condvar,
    cap: usize,
}

impl<T> BoundedQueue<T> {
    pub fn new(cap: usize) -> Self {
        let state = Mutex::new((VecDeque::with_capacity(cap), false));
        BoundedQueue { state, not_full: Condvar::new(), not_empty: Condvar::new(), cap }
    }
    pub fn push(&self, item: T) -> Result<(), T> {
        let guard = self.state.lock().unwrap();
        let full = |s: &mut (VecDeque<T>, bool)| s.0.len() == self.cap && !s.1;
        let mut s = self.not_full.wait_while(guard, full).unwrap();
        if s.1 {
            return Err(item); // closed: the caller keeps the item
        }
        s.0.push_back(item);
        self.not_empty.notify_one();
        Ok(())
    }
    pub fn pop(&self) -> Option<T> {
        let guard = self.state.lock().unwrap();
        let empty = |s: &mut (VecDeque<T>, bool)| s.0.is_empty() && !s.1;
        let mut s = self.not_empty.wait_while(guard, empty).unwrap();
        self.not_full.notify_one();
        s.0.pop_front() // None only when closed and drained
    }
    pub fn close(&self) {
        self.state.lock().unwrap().1 = true;
        self.not_full.notify_all();
        self.not_empty.notify_all();
    }
}
