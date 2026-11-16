"""Exercise 4: encode and decode are inverse, and a step in the log-size offset scales any box alike."""
import _load  # noqa: F401
import numpy as np
from detector import anchors, decode, encode

rng = np.random.default_rng(0)
a = anchors()[rng.integers(0, 192, 1000)]
centre = rng.uniform(4, 60, (1000, 2))
side = rng.uniform(2, 30, (1000, 2))
boxes = np.concatenate([centre - side / 2, centre + side / 2], 1)
back = decode(encode(boxes, a), a)
print(f"largest round-trip error {np.abs(back - boxes).max():.1e} pixels")
for w in (4.0, 16.0, 64.0):
    one = np.array([[0, 0, w, w]])
    d = encode(one, one) + [0, 0, 0.1, 0]
    print(f"width {w:4.0f}: offset tw + 0.1 gives width {decode(d, one)[0, 2] - decode(d, one)[0, 0]:.3f},"
          f" times {np.exp(0.1):.4f}")
print(f"a raw width offset of -1.2 pixels on a 1-pixel-wide anchor: width {1 - 1.2:.1f}; "
      f"through exp: {np.exp(np.log(1) - 1.2):.3f}")
