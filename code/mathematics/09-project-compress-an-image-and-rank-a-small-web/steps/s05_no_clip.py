"""Back to bytes: the rebuilt picture leaves 0 to 255, and uint8 wraps."""
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
U, S, Vh = np.linalg.svd(photo, full_matrices=False)
rebuilt = (U[:, :20] * S[:20]) @ Vh[:20]
print("rebuilt range:", rebuilt.min().round(1), "to", rebuilt.max().round(1))
print("outside 0 to 255:", int(((rebuilt < 0) | (rebuilt > 255)).sum()), "of", rebuilt.size)

wrapped = rebuilt.astype(np.int32).astype(np.uint8)
clipped = np.clip(rebuilt, 0, 255).astype(np.uint8)
r, c = np.unravel_index(rebuilt.argmax(), rebuilt.shape)
print(f"brightest pixel: rebuilt {rebuilt[r, c]:.1f}, wrapped {wrapped[r, c]}, clipped {clipped[r, c]}")
print("root mean square error, wrapped:", np.sqrt(((photo - wrapped) ** 2).mean()).round(2),
      " clipped:", np.sqrt(((photo - clipped) ** 2).mean()).round(2))
