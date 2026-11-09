import random

import numpy as np

STEP, ENCODE = 0.020, 0.100  # s: a decode step of the streams; a 448 px image (step 3)


def arrivals(rate, seconds, seed=21, burst=None):  # Poisson; burst: (start, end, rate)
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        r = burst[2] if burst and burst[0] <= t < burst[1] else rate
        t += rng.expovariate(r)
        if t >= seconds:
            return out
        out.append(t)


def same_loop(images, seconds):
    """One loop: before each decode step, encode each image that has arrived. Returns the gaps
    between the running streams' tokens, and each image request's time to its first token."""
    now, gaps, ttft, i = 0.0, [], [], 0
    while now < seconds:
        start, encoded = now, []
        while i < len(images) and images[i] <= now:  # the encoder runs inside the loop
            now += ENCODE
            encoded.append(images[i])
            i += 1
        now += STEP  # the step writes the encoded requests' first tokens too
        gaps.append(now - start)
        ttft += [now - a for a in encoded]
    return np.array(gaps), np.array(ttft)


def pool(images, limit=None):
    """A separate encoder worker, first come first served; the decode loop never waits for it.
    limit: refuse an image when that many are already waiting or encoding. Returns each one's
    time to its first token, None if refused."""
    free, ttft, busy = 0.0, [], []
    for a in images:
        busy = [d for d in busy if d > a]  # images still queued or encoding at this arrival
        if limit is not None and len(busy) >= limit:
            ttft.append(None)
            continue
        free = max(free, a) + ENCODE
        busy.append(free)
        ttft.append((free // STEP + 1) * STEP - a)  # its first token: the step after encoding
    return ttft


if __name__ == "__main__":
    steady = pool(arrivals(4.0, 600))
    print(f"encoder in its own pool: token gap {1000 * STEP:.0f} ms always;"
          f" image TTFT p50 {1000 * np.median(steady):4.0f} ms")
    burst = arrivals(4.0, 120, burst=(60, 80, 15.0))  # 20 s at 15 a second; the pool does 10
    for limit in (None, 10):
        t = pool(burst, limit)
        served = [x for x in t if x is not None]
        print(f"burst, limit {limit}: {len(t)} images, {t.count(None)} refused,"
              f" TTFT p99 {np.percentile(served, 99):5.1f} s, max {max(served):5.1f} s,"
              f" past 10 s {sum(x > 10 for x in served)}")
