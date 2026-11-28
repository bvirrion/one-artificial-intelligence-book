class RetryBudget:
    """Retries allowed up to `ratio` of the requests sent, with a small reserve,
    so that a backend that fails everything sees at most (1 + ratio) times its
    load, plus the reserve, instead of (1 + retries per request) times it."""

    def __init__(self, ratio=0.1, reserve=10):
        self.ratio, self.cap, self.tokens = ratio, reserve, float(reserve)

    def on_request(self):
        self.tokens = min(self.cap, self.tokens + self.ratio)

    def can_retry(self):
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False
