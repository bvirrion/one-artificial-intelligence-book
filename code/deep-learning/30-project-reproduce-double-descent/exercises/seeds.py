"""Exercise 4: the closed-form curve at n = 500 for five draws of the random directions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_exact import ONE_HOT, digits, fit  # noqa: E402

x, y, test_x, test_y = digits(500)
print("    k   test loss for direction seeds 0 to 4")
for k in (250, 400, 450, 500, 550, 600, 1_000):
    losses = []
    for seed in range(5):
        w = torch.randn(64, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        coef = fit(torch.relu(x @ w / 8), y)
        test = torch.relu(test_x @ w / 8) @ coef
        losses.append(0.5 * ((test - ONE_HOT[test_y]) ** 2).sum(1).mean().item())
    print(f"{k:5,d}" + "".join(f"{v:9.3f}" for v in losses))
