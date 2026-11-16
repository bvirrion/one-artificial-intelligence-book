"""The brightness drift a prior mismatch causes when the data are Gaussian with the images'
mean and covariance and the denoiser is exact: the deterministic sampler then maps each
principal direction linearly, x_0 = mu + sqrt(lam) / s_T (x_T - sqrt(ab_T) mu), with
s_T^2 = ab_T lam + 1 - ab_T, and starting from N(0, I) moves the mean by
-sqrt(ab_T) sqrt(lam) / s_T times mu's component."""
import _path  # noqa: F401
import torch
from lab.images import load_fashion

x = (load_fashion()[0].flatten(1).double() * 2 - 1)
mu = x.mean(0)
lam, U = torch.linalg.eigh(torch.cov(x.T))
lam = lam.clamp(min=0)
c = U.T @ mu


def drift(snr):
    """The change of the mean pixel, in [0, 1] units, for a terminal SNR."""
    ab = snr / (1 + snr)
    shift = -(ab ** 0.5) * lam.sqrt() / (ab * lam + 1 - ab).sqrt() * c
    return float((U @ shift).mean() / 2)


if __name__ == "__main__":
    print(f"mean pixel of the training images {float(mu.mean() + 1) / 2:.4f}")
    print(f"mean squared distance to the mean image, per pixel in [-1, 1]: {lam.mean():.4f}")
    for snr in (0.571, 0.1, 0.01, 1e-3, 1e-4, 2.04e-5, 0.0):
        print(f"terminal SNR {snr:8.2e}: drift {drift(snr):+.4f}")
    for tol in (0.02, 0.01, 0.005, 0.001):
        lo, hi = -12.0, 2.0  # bisection on log10 SNR
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if abs(drift(10 ** mid)) <= tol else (lo, mid)
        print(f"largest terminal SNR with |drift| <= {tol}: {10 ** lo:.2e}")
