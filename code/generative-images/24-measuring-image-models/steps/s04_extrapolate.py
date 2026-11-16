import torch
from s01_two_models import model_a, model_b
from s03_bias import fid_by_size


def extrapolate(rows):
    """Least squares of FID against 1/N: (the value at 1/N = 0, the slope)."""
    x = torch.tensor([[1.0, 1.0 / n] for n, _, _ in rows], dtype=torch.float64)
    y = torch.tensor([m for _, m, _ in rows], dtype=torch.float64)
    fit = torch.linalg.lstsq(x, y[:, None]).solution.flatten()
    return float(fit[0]), float(fit[1])


if __name__ == "__main__":
    for name, make in (("model A", model_a), ("model B", model_b)):
        rows = fid_by_size(make)
        infinite, slope = extrapolate(rows)
        print(f"{name}: FID at infinite N {infinite:5.1f}, bias {slope:6,.0f} / N"
              f" ({slope / 500:4.1f} at 500); measured at 10,000: {rows[-1][1]:5.1f}")
