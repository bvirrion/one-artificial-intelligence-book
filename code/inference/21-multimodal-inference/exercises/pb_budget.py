"""Problem: a real-time budget. Frames of 20 ms, a model step of `scale` x 9 ms per frame with step 9's stalls, and
batches of 1, 2 or 4 frames at 4 ms + scale x 5 ms a frame: the share of frames missed with a buffer of 2 or 4
frames, against a target of 0.1 %, on a shared core and on one pinned to the loop."""
import random

import numpy as np

FRAME, FRAMES, BUFFER = 0.020, 30_000, 2


def missed(scale, batch, stall=0.03, buffer=BUFFER, seed=21):
    rng, done, miss = random.Random(seed), 0.0, 0
    for first in range(0, FRAMES, batch):
        c = 0.004 * (batch > 1) + scale * (0.009 if batch == 1 else 0.005 * batch)
        c *= rng.lognormvariate(0, 0.2)
        if rng.random() < stall:
            c += rng.uniform(0.02, 0.08)
        done = max(done, (first + batch - 1) * FRAME) + c
        miss += sum(done > (k + 1 + buffer) * FRAME for k in range(first, first + batch))
    return miss / FRAMES


for stall, buffer in ((0.03, 2), (0.003, 2), (0.003, 4)):  # a shared core; one pinned to the loop
    print(f"stalls {stall:.1%}, buffer {buffer}:  model scale   batch 1   batch 2   batch 4")
    for scale in (0.5, 1.0, 1.5, 2.0):
        print(f"{scale:34.1f} " + " ".join(f"{missed(scale, b, stall, buffer):8.2%}" for b in (1, 2, 4)))
print(f"real-time factor of batch 1 at scale 2.0: {2.0 * 0.009 * np.exp(0.02) / FRAME:.2f} before stalls")
