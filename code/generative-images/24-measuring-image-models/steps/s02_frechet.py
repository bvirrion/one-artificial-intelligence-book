import torch
from lab.genmetrics import frechet_distance


def frechet(mu1, c1, mu2, c2):
    """|mu1 - mu2|^2 + tr(C1 + C2 - 2 (C1^(1/2) C2 C1^(1/2))^(1/2)), from eigenvalues."""
    w, v = torch.linalg.eigh(c1)
    root1 = (v * w.clamp(min=0).sqrt()) @ v.T  # C1^(1/2)
    cross = torch.linalg.eigvalsh(root1 @ c2 @ root1).clamp(min=0).sqrt().sum()
    return float(((mu1 - mu2) ** 2).sum() + c1.trace() + c2.trace() - 2 * cross)


if __name__ == "__main__":
    d, g = 8, torch.Generator().manual_seed(0)
    eye, shift = torch.eye(d, dtype=torch.float64), torch.full((d,), 0.5, dtype=torch.float64)
    # N(0, I) against N(m, s^2 I): the distance is |m|^2 + d (1 - s)^2, here 2 + 8 * 0.25 = 4
    print(f"by hand {frechet(0 * shift, eye, shift, 2.25 * eye):.6f}, closed form"
          f" {(shift ** 2).sum() + d * (1 - 1.5) ** 2:.6f}")
    a = torch.randn(d, d, generator=g, dtype=torch.float64)
    b = torch.randn(d, d, generator=g, dtype=torch.float64)
    c1, c2 = a @ a.T, b @ b.T
    print(f"two random covariances: by hand {frechet(shift, c1, -shift, c2):.6f},"
          f" lab.genmetrics {frechet_distance(shift, c1, -shift, c2):.6f}")
    print(f"a Gaussian against itself: {frechet(shift, c1, shift, c1):.2e}")
