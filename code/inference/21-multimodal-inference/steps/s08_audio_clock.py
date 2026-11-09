import time

import numpy as np

FRAME, FRAMES = 0.020, 500  # 20 ms of audio a frame; 10 seconds


def work(n):  # stand-in for a frame's model step: a matrix product whose size sets its time
    a = np.random.default_rng(8).standard_normal((n, n))
    return lambda: a @ a


def run(step):
    """Frame k's audio is ready at k x 20 ms and must be processed before frame k + 1's is.
    Returns each frame's compute time and its lateness past that deadline (0 if on time)."""
    start, compute, late = time.perf_counter(), [], []
    for k in range(FRAMES):
        while time.perf_counter() < start + k * FRAME:  # wait for the frame's audio
            time.sleep(0.0005)
        t0 = time.perf_counter()
        step()
        t1 = time.perf_counter()
        compute.append(t1 - t0)
        late.append(max(0.0, t1 - (start + (k + 1) * FRAME)))
    return np.array(compute), np.array(late)


if __name__ == "__main__":
    for n in (600, 750):
        compute, late = run(work(n))
        print(f"matrix {n}: compute p50 {1000 * np.median(compute):5.1f} ms, p99"
              f" {1000 * np.percentile(compute, 99):5.1f} ms; RTF"
              f" {compute.mean() / FRAME:4.2f}; late {np.sum(late > 0):3} of {FRAMES},"
              f" worst {1000 * late.max():5.1f} ms")
