import torch


def rotate(x, angle):
    """Turn the two-dimensional vector x by angle."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c * x[0] - s * x[1], s * x[0] + c * x[1]])


torch.manual_seed(0)
q, k = torch.randn(2, dtype=torch.float64), torch.randn(2, dtype=torch.float64)
w = torch.tensor(0.3, dtype=torch.float64)
for m, n in ((3, 1), (10, 8), (30, 28), (3, 0)):
    score = rotate(q, m * w) @ rotate(k, n * w)
    print(f"query at {m:2d}, key at {n:2d}: score {score:+.6f}")
print(f"q . (k turned by 2w): {q @ rotate(k, -2 * w):+.6f}")
