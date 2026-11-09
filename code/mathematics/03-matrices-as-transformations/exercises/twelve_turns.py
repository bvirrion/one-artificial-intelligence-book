"""Exercise 5: turn F by 30 degrees twelve times."""
import numpy as np

F = np.array([[0, 0], [1, 0], [1, 2], [2, 2], [2, 3], [1, 3], [1, 4], [3, 4], [3, 5], [0, 5]], dtype=float)
t = np.radians(30)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
p = F.copy()
for _ in range(12):
    p = (R @ p.T).T
print("worst error after twelve turns:", np.abs(p - F).max())
q = F.copy()
for _ in range(12_000):
    q = (R @ q.T).T
print("worst error after twelve thousand turns:", np.abs(q - F).max())
