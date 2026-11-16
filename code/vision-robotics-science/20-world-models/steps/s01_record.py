"""Two hundred episodes of the pendulum under random torques, seen as 32 x 32 pictures."""
import numpy as np
import pendpix

d = pendpix.record()
print(f"pictures {d['pictures'].shape}, torques {d['torques'].shape}, "
      f"rewards {d['rewards'].shape}")
angle = (d["states"][..., 0] + np.pi) % (2 * np.pi) - np.pi
print(f"reward per step: mean {d['rewards'].mean():.2f}, best {d['rewards'].max():.2f}")
print(f"time within 0.5 rad of upright: {np.mean(np.abs(angle) < 0.5):.1%}")
row = d["pictures"][0, 0, 16]
print("one row of the first picture:", " ".join(f"{v:.1f}" for v in row[14:26]))
