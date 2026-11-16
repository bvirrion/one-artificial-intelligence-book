"""Exercise 2: four splats over one pixel, alphas 0.5, 0.3, 0.8, 0.2 from front to back,
colours red, green, blue, white, on a black background: weights, colour, and the colour
when the same formula is fed the splats in the reverse order."""
import _load  # noqa: F401
import numpy as np

alpha = np.array([0.5, 0.3, 0.8, 0.2])
colour = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
for name, order in (("front to back", [0, 1, 2, 3]), ("reversed", [3, 2, 1, 0])):
    a = alpha[order]
    T = np.cumprod(np.concatenate([[1.0], 1 - a]))
    w = T[:-1] * a
    print(f"{name}: weights {w.round(4).tolist()}, background {T[-1]:.4f},"
          f" colour {(w @ colour[order]).round(4).tolist()}")
