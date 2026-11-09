"""Weekend problem: what a fleet was optimising. Every number the problem asks for, from its stated inputs."""
import math

import numpy as np


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


TRUE_W = np.array([-0.1, -0.3, -1.0])
f_a, f_b = np.array([4.0, 0, 0]), np.array([0, 2.0, 0])  # route A: four road steps; route B: two grass steps
print("Part I: two routes")
for name, w in (("true w", TRUE_W), ("w = (-0.2, -0.3, -1)", np.array([-0.2, -0.3, -1.0]))):
    print(f"  {name}: return of A {w @ f_a:+.2f}, of B {w @ f_b:+.2f}")
print("Part II: maximum entropy on two routes")
p_a = sigmoid(TRUE_W @ (f_a - f_b))
expected = p_a * f_a + (1 - p_a) * f_b
observed = 0.7 * f_a + 0.3 * f_b
print(f"  P(A) under the true w {p_a:.4f}; observed counts {observed}, model {np.round(expected, 3)}, "
      f"gradient {np.round(observed - expected, 3)}")
print(f"  at the maximum, w . (f_A - f_B) = log(7/3) = {math.log(7 / 3):.4f}")
print("Part III: comparisons")
p = sigmoid(2)
print(f"  sums 3 and 1: P(first) {p:.4f}; with epsilon 0.1 {0.9 * p + 0.05:.4f}")
print(f"  loss if the rater chose the second: {-math.log(1 - (0.9 * p + 0.05)):.3f} with epsilon, "
      f"{-math.log(1 - p):.3f} without")
p10 = sigmoid(10)
print(f"  sums differ by 10: {-math.log(1 - (0.9 * p10 + 0.05)):.3f} with epsilon, {-math.log(1 - p10):.3f} without; "
      f"the bound -log 0.05 = {-math.log(0.05):.3f}")
print(f"  r^ doubled: P(first) {sigmoid(4):.4f}")
print(f"  r^ + 0.5 on clips of 25 and 25 steps: P(first) {sigmoid(2 + 0.5 * 25 - 0.5 * 25):.4f}; "
      f"of 25 and 20 steps: {sigmoid(2 + 0.5 * 25 - 0.5 * 20):.4f}")
print("Part IV: the feature-matching guarantee")
gap_s04 = np.array([-0.002, -0.006, -0.024])
print(f"  l1 norm of the gap at step 2000: {np.abs(gap_s04).sum():.3f}; under the true w: {abs(TRUE_W @ gap_s04):.3f}")
gap_walk = np.array([5.0, 2.45, 0.15]) - np.array([10.14, 11.68, 5.61])
print(f"  expert minus random walk: {np.round(gap_walk, 2)}, l1 {np.abs(gap_walk).sum():.2f}, "
      f"under the true w {TRUE_W @ gap_walk:.3f}, under w = 0 {np.zeros(3) @ gap_walk:.3f}, "
      f"under w = sign(gap) = (-1, -1, -1) {np.sign(gap_walk) @ gap_walk:.2f}")
