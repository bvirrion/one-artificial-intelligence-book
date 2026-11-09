"""Exercise 5: the error of power iteration against (lambda_2 / lambda_1)^(2k)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_path import mlp, train  # noqa: E402
from s03_spectrum import hessian  # noqa: E402
from s04_power import power  # noqa: E402

if __name__ == "__main__":
    model = mlp()
    end = train(model)
    h = hessian(model, end)
    values = torch.linalg.eigvalsh(h)
    l1, l2 = values[-1].item(), values[-2].item()
    print(f"lambda_1 {l1:.4f}, lambda_2 {l2:.4f}, ratio {l2 / l1:.4f}")
    print("products   error of the estimate   (l2/l1)^(2k)")
    for k in (5, 10, 20, 40, 80):
        print(f"{k:8d}{l1 - power(h.mv, len(end), k)[0]:24.2e}{(l2 / l1) ** (2 * k):15.2e}")
