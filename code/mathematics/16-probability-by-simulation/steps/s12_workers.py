"""Four workers, one seed: four copies of one sample, not four samples."""
import numpy as np


def work(rng, n=100_000):
    rolls = rng.integers(1, 7, size=(n, 2))
    return float((rolls.sum(axis=1) == 7).mean())


same = [work(np.random.default_rng(42)) for _ in range(4)]
print("the same seed four times:", same)
print("  the mean is no better than one worker:", round(float(np.mean(same)), 5))

children = np.random.SeedSequence(42).spawn(4)
spawned = [work(np.random.default_rng(child)) for child in children]
print("spawned from one seed:   ", spawned)
print("  their mean:", round(float(np.mean(spawned)), 5), " truth:", round(1 / 6, 5))
