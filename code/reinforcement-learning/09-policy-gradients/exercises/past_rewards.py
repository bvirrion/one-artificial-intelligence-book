"""Exercise 4: a two-step episode, enumerated exactly. A past reward times a later score has mean 0."""
import itertools

import numpy as np

pi = np.array([0.3, 0.7])  # the same softmax policy at both steps, theta = log pi
r1, r2 = np.array([1.0, 4.0]), np.array([-2.0, 5.0])  # reward of each action at steps 1 and 2
past, future = np.zeros(2), np.zeros(2)
for a1, a2 in itertools.product(range(2), repeat=2):
    p = pi[a1] * pi[a2]
    score2 = np.eye(2)[a2] - pi  # the gradient of log pi(a2) with respect to theta
    past += p * r1[a1] * score2
    future += p * r2[a2] * score2
print(f"E[r1 * score of a2] = {past.round(12) + 0.0}; E[r2 * score of a2] = {future.round(4)}")
