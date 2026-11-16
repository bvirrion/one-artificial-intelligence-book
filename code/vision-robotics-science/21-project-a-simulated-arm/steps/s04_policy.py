"""Demonstrations from the controller, 300 episodes with noise on what it does, and ch. 17's
diffusion policy trained on them, from the picture and the joints (cached)."""
import numpy as np
import policy

images, joints, actions, episodes = policy.demos()
print(f"{len(np.unique(episodes))} episodes, {len(images):,} decisions, pictures "
      f"{images.shape[1]} x {images.shape[2]} x {images.shape[3]}, "
      f"{images.nbytes / 1e6:.0f} MB")
pol = policy.trained()
size = sum(p.numel() for p in pol.parameters())
print(f"policy: {size:,} parameters, {pol.report['rows']:,} rows, loss "
      f"{pol.report['loss']:.3f}, {pol.report['seconds'] / 60:.0f} min on one core")
