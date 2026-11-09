"""The area of F, before and after each map, against the determinant."""
import numpy as np

F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)


def area(points):
    """The shoelace formula: positive when the corners run anticlockwise."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
maps = {
    "scale": np.array([[2.0, 0.0], [0.0, 0.5]]),
    "stretch": np.array([[3.0, 0.0], [0.0, 1.0]]),
    "rotation": np.array([[c, -s], [s, c]]),
    "shear": np.array([[1.0, 0.75], [0.0, 1.0]]),
    "reflection": np.array([[-1.0, 0.0], [0.0, 1.0]]),
    "general": np.array([[2.0, 1.0], [0.5, 1.5]]),
}
print(f"area of F: {area(F):.4f}")
print(f"{'map':<12}{'area after':>12}{'ratio':>10}{'det':>10}")
for name, M in maps.items():
    after = area((M @ F.T).T)
    print(f"{name:<12}{after:>12.4f}{after / area(F):>10.4f}{np.linalg.det(M):>10.4f}")
