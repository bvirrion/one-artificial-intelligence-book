"""Does the attention find the text? Without and with the guided-attention penalty. The
weights on one validation sentence, kept during training: how sharp they are, how often they
move forward, and how many tokens they ever land on."""

import numpy as np
from lab import tts


def alignment(weights):
    """(mean peak weight, share of steps whose peak moves forward or stays, share of tokens
    that are some step's peak) of a (steps, tokens) weight matrix."""
    w = np.asarray(weights)
    peaks = w.argmax(axis=1)
    return w.max(axis=1).mean(), np.mean(np.diff(peaks) >= 0), len(set(peaks)) / w.shape[1]


if __name__ == "__main__":
    for name in ("unguided", "attention"):
        run = tts.tts(name)[1]
        print(
            f"{name}: step   peak weight   forward   tokens reached   (final loss"
            f" {run['log'][-1][1]:.3f})"
        )
        for step, w in sorted(run["snapshots"].items()):
            if step in (50, 250, 500, 1000):
                peak, forward, reached = alignment(w)
                print(
                    f"{' ' * len(name)}  {step:5d}   {peak:11.2f}   {100 * forward:6.1f}%"
                    f"   {100 * reached:13.1f}%"
                )
