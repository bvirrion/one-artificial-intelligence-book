import numpy as np


def at_angle(degrees, length):
    t = np.radians(degrees)
    return length * np.array([np.cos(t), np.sin(t)])


print(" angle    a @ b   |a||b|cos(angle)")
a = 2.0 * np.array([1.0, 0.0])
for degrees in (0, 30, 60, 90, 120, 180):
    b = at_angle(degrees, 3.0)
    t = np.radians(degrees)
    print(f"{degrees:6d} {a @ b:8.4f} {2.0 * 3.0 * np.cos(t):12.4f}")

rng = np.random.default_rng(0)
u, v = rng.normal(size=5), rng.normal(size=5)
cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
law = (np.linalg.norm(u) ** 2 + np.linalg.norm(v) ** 2 - np.linalg.norm(u - v) ** 2) / 2
print("in five dimensions: u @ v =", u @ v, "from the side lengths:", law)
print("cosine:", cos, "angle in degrees:", np.degrees(np.arccos(cos)))
