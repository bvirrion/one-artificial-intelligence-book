"""Consecutive steps: at a fixed rate, and with the best rate chosen along each step."""
import numpy as np
from s01_update import bowl, descend


def angles(path):
    """Angles in degrees between consecutive steps."""
    steps = np.diff(path, axis=0)
    cos = [s @ t / np.linalg.norm(s) / np.linalg.norm(t) for s, t in zip(steps, steps[1:], strict=False)]
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def exact_line_search(k, x, steps):
    """On the bowl, the best rate along -g is (g.g) / (g.Hg), found by setting the slope along the line to 0."""
    _, grad = bowl(k)
    path = [np.array(x, dtype=float)]
    for _ in range(steps):
        g = grad(path[-1])
        path.append(path[-1] - (g @ g) / (g @ (np.array([1.0, k]) * g)) * g)
    return np.array(path)


if __name__ == "__main__":
    f, grad = bowl(10)
    fixed = descend(grad, [10.0, 3.0], 2 / 11, 5)
    search = exact_line_search(10, [10.0, 3.0], 5)
    print("fixed rate 2/11, angles between steps:", np.round(angles(fixed), 2))
    print("exact line search, angles:            ", np.round(angles(search), 2))
    print(f"f after 5 steps: fixed {f(fixed[-1]):.4f}   line search {f(search[-1]):.4f}")
