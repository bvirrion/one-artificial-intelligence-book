"""Exercise 7: the eigenvalues of the limit kernel on 300 digits, and the steps gradient
descent at learning rate 1 needs to fit 99 % of the target along each eigenvector."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s04_limit import limit  # noqa: E402
from s05_change import digits  # noqa: E402

if __name__ == "__main__":
    x, y = digits(300)
    values, vectors = torch.linalg.eigh(limit(x) / len(x))
    values, vectors = values.flip(0), vectors.flip(1)
    share = (vectors.T @ y) ** 2 / (y @ y)
    print("rank   eigenvalue of K/N   steps to 99 %   share of |y|^2")
    for i in (0, 1, 9, 29, 99, 299):
        steps = math.log(0.01) / math.log(1 - values[i].item())
        print(f"{i + 1:4d}{values[i]:20.2e}{steps:16,.0f}{share[i]:17.4f}")
    print(f"share of |y|^2 on the first 10 eigenvectors {share[:10].sum():.3f}, first 30 "
          f"{share[:30].sum():.3f}")
