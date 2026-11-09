"""Told: at least one is a boy born on a Tuesday. What does a detail change?"""
import numpy as np


def run(n=4_000_000, seed=0):
    rng = np.random.default_rng(seed)
    boy = rng.integers(2, size=(n, 2)) == 1
    tuesday = rng.integers(7, size=(n, 2)) == 2
    told = (boy & tuesday).any(axis=1)
    both = boy.all(axis=1)
    return both[told].mean()


if __name__ == "__main__":
    print("simulated:", round(run(), 4), " 13/27 =", round(13 / 27, 4))
