import random

import numpy as np

FRAME, FRAMES = 0.020, 30_000  # 20 ms frames; 10 minutes of audio


def costs(seed=21, stall=0.03):  # most frames take about 9 ms; a few meet a stall of 20-80 ms
    rng, out = random.Random(seed), []
    for _ in range(FRAMES):
        c = rng.lognormvariate(np.log(0.009), 0.2)
        if rng.random() < stall:  # a garbage collection, or a neighbour's batch on the core
            c += rng.uniform(0.02, 0.08)
        out.append(c)
    return out


def play(cost, buffer):
    """One worker processes frames in order as they arrive; frame k plays at its arrival plus
    (1 + buffer) frames. Returns the frames not ready when their turn to play came."""
    done, missed = 0.0, 0
    for k, c in enumerate(cost):
        done = max(done, k * FRAME) + c
        missed += done > k * FRAME + (1 + buffer) * FRAME
    return missed


def batched(size, buffer=2, fixed=0.004, per_frame=0.005):
    """Frames processed size at a time, once the last of them arrives, in fixed + per_frame
    x size seconds. Returns the real-time factor and the frames not ready in time to play."""
    done, missed = 0.0, 0
    for first in range(0, FRAMES, size):
        done = max(done, (first + size - 1) * FRAME) + fixed + per_frame * size
        late = [done > (k + 1 + buffer) * FRAME for k in range(first, first + size)]
        missed += sum(late)
    return (fixed / size + per_frame) / FRAME, missed


if __name__ == "__main__":
    print("batch (frames)   real-time factor   frames missed, buffer of 2")
    for size in (1, 2, 4, 8):
        rtf, missed = batched(size)
        print(f"{size:14} {rtf:18.2f} {missed:16,}")
