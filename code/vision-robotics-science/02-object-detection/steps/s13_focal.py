"""Cross-entropy against focal loss for the objectness, five seeds each (each run cached)."""
import numpy as np
from detector import trained

for focal in (False, True):
    runs = [trained(focal=focal, seed=seed) for seed in range(5)]
    final = np.array([r.history[-1][-1] for r in runs])
    early = np.array([r.history[3][-1] for r in runs])    # after 1,000 steps
    print(f"{'focal loss' if focal else 'cross-entropy':>13}: mAP at 2,000 steps"
          f" {np.round(final, 3).tolist()}")
    print(f"{'':>15}lowest {final.min():.3f}, median {np.median(final):.3f},"
          f" highest {final.max():.3f}; median at 1,000 steps {np.median(early):.3f}")
