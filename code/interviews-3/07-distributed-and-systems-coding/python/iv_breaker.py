import threading


class Open(Exception):
    pass


class Breaker:
    """closed: calls pass; `threshold` failures in a row open the breaker.
    open: calls fail at once until `cooldown` seconds have passed.
    half-open: one probe passes; success closes, failure opens again."""

    def __init__(self, threshold, cooldown, clock):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.state, self.failures, self.opened = "closed", 0, 0.0
        self.probing, self.lock = False, threading.Lock()

    def call(self, fn):
        with self.lock:
            if self.state == "open" and self.clock() - self.opened >= self.cooldown:
                self.state, self.probing = "half", False
            if self.state == "open" or (self.state == "half" and self.probing):
                raise Open
            self.probing = self.state == "half"  # this call is the probe
        try:
            result = fn()
        except Exception:
            with self.lock:
                self.failures += 1
                if self.state == "half" or self.failures >= self.threshold:
                    self.state, self.opened, self.failures = "open", self.clock(), 0
            raise
        with self.lock:
            self.state, self.failures, self.probing = "closed", 0, False
        return result
