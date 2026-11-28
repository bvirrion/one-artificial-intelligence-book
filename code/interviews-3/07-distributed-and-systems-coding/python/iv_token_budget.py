class TokenBudget:
    """One tenant's tokens per minute, as a bucket that refills continuously.
    A request reserves prompt + max_tokens when admitted; the unused part
    comes back when it finishes. clock() returns seconds."""

    def __init__(self, per_minute, clock):
        self.cap, self.rate, self.clock = per_minute, per_minute / 60, clock
        self.level, self.t = float(per_minute), clock()

    def _refill(self):
        now = self.clock()
        self.level = min(self.cap, self.level + (now - self.t) * self.rate)
        self.t = now

    def try_reserve(self, n):
        if n > self.cap:
            raise ValueError("larger than the whole budget: reject, never retry")
        self._refill()
        if n > self.level:
            return False  # a 429, with a wait of (n - level) / rate
        self.level -= n
        return True

    def refund(self, n):
        self._refill()
        self.level = min(self.cap, self.level + n)
