"""Problem, Part II: changed pixels between all pairs of distinct frames of the clip."""
import numpy as np
from _steps import load

m = load("s03_shuffle")
v = m.video
shares = [(np.abs(v[a] - v[b]).max(axis=0) > 0.5 / 255).mean()
          for a in range(len(v)) for b in range(len(v)) if a != b]
print(f"all {len(shares)} ordered pairs: {np.mean(shares):.3f} of the pixels change")
print("disc areas:", " ".join(f"{a:.1f}" for a in m.clip.masks.sum(axis=(2, 3)).mean(axis=1)))
print(f"second disc: y from {m.clip.tracks[1, :, 1].min():.1f} to {m.clip.tracks[1, :, 1].max():.1f}")
