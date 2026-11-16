"""Bits per value: a frame on its own, and a frame given the frame before."""
import numpy as np
from lab.clips import make_clip


def entropy(values) -> float:
    """Empirical entropy in bits: -sum p log2 p over the values that occur."""
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


clip = make_clip(2, frames=32, size=32, objects=2, speed=(0.6, 0.6), shapes=("disc",),
                 radius=(5.0, 6.0))
q = np.round(clip.video * 255).astype(np.int16)  # the clip as 8-bit values
alone = np.mean([entropy(frame) for frame in q])
given = np.mean([entropy(q[t] - q[t - 1]) for t in range(1, len(q))])
print(f"a frame alone:          {alone:.3f} bits per value")
print(f"given the frame before: {given:.3f} bits per value")
bits = q[0].size * alone + q[0].size * (len(q) - 1) * given
print(f"the clip: {q.size * 8} bits raw, about {bits:.0f} coded ({q.size * 8 / bits:.0f}x)")
