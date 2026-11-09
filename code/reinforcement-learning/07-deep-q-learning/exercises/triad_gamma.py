"""When does the two-state example diverge? Factor 1 + alpha (2 gamma - 1) per update."""
ALPHA = 0.1


def after(gamma, updates=200):
    w = 1.0
    for _ in range(updates):
        w = w + ALPHA * (2 * gamma * w - w)
    return w


for gamma in (0.4, 0.49, 0.5, 0.51, 0.6, 0.99):
    print(f"gamma {gamma}: factor {1 + ALPHA * (2 * gamma - 1):.3f}, w after 200 updates {after(gamma):.4g}")
