import threading
from concurrent.futures import Future


class SingleFlight:
    """A cache in which concurrent get(key) calls for a missing key compute it
    once: the first caller computes, the others wait for its result. A failure
    reaches every waiter and is not cached, so a later get tries again."""

    def __init__(self, compute):
        self.compute, self.lock = compute, threading.Lock()
        self.done, self.running = {}, {}

    def get(self, key):
        with self.lock:
            if key in self.done:
                return self.done[key]
            owner = key not in self.running
            if owner:
                self.running[key] = Future()
            fut = self.running[key]
        if not owner:
            return fut.result()
        try:
            value = self.compute(key)  # outside the lock: other keys go on
        except Exception as e:
            with self.lock:
                del self.running[key]
            fut.set_exception(e)
            raise
        with self.lock:
            self.done[key] = value
            del self.running[key]
        fut.set_result(value)
        return value
