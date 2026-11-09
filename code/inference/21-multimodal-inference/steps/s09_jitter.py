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


if __name__ == "__main__":
    cost = costs()
    print(f"real-time factor {np.mean(cost) / FRAME:.2f}; frames over 20 ms of compute:"
          f" {np.mean(np.array(cost) > FRAME):.1%}")
    print("buffer (frames)   delay added (ms)   frames missed")
    for buffer in (0, 1, 2, 4, 8):
        print(f"{buffer:15} {1000 * buffer * FRAME:18.0f} {play(cost, buffer):15,}")
