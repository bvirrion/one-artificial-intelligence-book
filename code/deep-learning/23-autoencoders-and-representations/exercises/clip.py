"""Exercise 3: where the floor of 0.4385 for a sigmoid output on standardised pixels comes from."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_autoencoder import data  # noqa: E402

train_x, _, test_x, _ = data()
mean, std = train_x.mean(), train_x.std()
z = ((test_x - mean) / std).flatten()
below, above = z[z < 0], z[z > 1]
n = z.numel()
print(f"pixels at exactly 0 before scaling: {(test_x == 0).float().mean():.3f}; they become {-mean / std:.3f}")
print(f"below 0: share {len(below) / n:.3f}, contribution {(below**2).sum() / n:.4f}")
print(f"above 1: share {len(above) / n:.3f}, contribution {((above - 1) ** 2).sum() / n:.4f}")
print(f"floor: {((below**2).sum() + ((above - 1) ** 2).sum()) / n:.4f}; largest value {z.max():.3f} = (1 - mean) / std")
