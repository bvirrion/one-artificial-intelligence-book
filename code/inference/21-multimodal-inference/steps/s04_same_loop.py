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


if __name__ == "__main__":
    images = arrivals(4.0, 600)
    gaps, ttft = same_loop(images, 600)
    print(f"{len(images)} images in 10 minutes, 4 a second, {1000 * ENCODE:.0f} ms each")
    print(f"encoder in the decode loop: token gap p50 {1000 * np.median(gaps):4.0f} ms,"
          f" p99 {1000 * np.percentile(gaps, 99):4.0f} ms;"
          f" image TTFT p50 {1000 * np.median(ttft):4.0f} ms")
