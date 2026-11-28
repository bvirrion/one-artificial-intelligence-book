def retry(call, retryable, sleep, rng, base=0.1, cap=10.0, deadline=30.0):
    """Call until it succeeds. Retry only errors that retryable() accepts, after
    a wait drawn uniformly from [0, min(cap, base 2^k)] ("full jitter"), and
    give up, re-raising, when the next wait would pass the deadline."""
    waited, k = 0.0, 0
    while True:
        try:
            return call()
        except Exception as e:
            if not retryable(e):
                raise
            wait = rng.uniform(0, min(cap, base * 2 ** k))
            if waited + wait > deadline:
                raise
            sleep(wait)
            waited, k = waited + wait, k + 1
