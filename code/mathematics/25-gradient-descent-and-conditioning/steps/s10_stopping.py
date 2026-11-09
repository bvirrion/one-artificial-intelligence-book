"""Stop when the loss stops changing: how far from the answer is that?"""
import numpy as np
from s06_least_squares import least_squares
from s09_correlated import correlated

x, y = correlated(noise=1.0)
loss, grad, hessian = least_squares(x, y)
rate = 1 / np.linalg.eigvalsh(hessian)[-1]
w_best = np.linalg.lstsq(x, y, rcond=None)[0]
w, previous, t = np.zeros(2), np.inf, 0
while previous - loss(w) >= 1e-6:
    previous = loss(w)
    w, t = w - rate * grad(w), t + 1
print(f"stopped at step {t}: loss {loss(w):.6f}   best {loss(w_best):.6f}")
print(f"w = {np.round(w, 4)}   best w = {np.round(w_best, 4)}   distance {np.linalg.norm(w - w_best):.4f}")
