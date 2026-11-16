"""Exercise 5: the shortest period each encoding can draw, in metres (coordinates are halved
before encoding), against the width of a pixel at the scene's distance."""
import _load  # noqa: F401
from nerf import F

for L in (2, 6, 10):
    shortest = 2 / 2 ** (L - 1) * 2                  # sin(2^(L-1) pi x / 2): period 4 / 2^(L-1)
    print(f"L = {L:2d}: shortest period {shortest:.4f} m")
print(f"one pixel at 4 m: {4 / F:.4f} m; at 2.5 m: {2.5 / F:.4f} m")
