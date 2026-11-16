"""The discrete Fourier transform as a matrix product, checked against numpy.fft.fft."""
import numpy as np

n = 64
k = np.arange(n)
W = np.exp(-2j * np.pi * np.outer(k, k) / n)  # row k: a sinusoid of k cycles in n samples

rng = np.random.default_rng(0)
x = rng.standard_normal(n)
X = W @ x
print(f"n = {n}: largest difference from numpy.fft.fft {np.abs(X - np.fft.fft(x)).max():.1e}")
gram = W @ W.conj().T
print(f"rows orthogonal: largest |W W^H - n I| = {np.abs(gram - n * np.eye(n)).max():.1e}")
print(f"inverse, W^H X / n, gives x back to {np.abs(W.conj().T @ X / n - x).max():.1e}")

tone = np.cos(2 * np.pi * 5 * k / n)  # exactly 5 cycles in the window
print("bins of a 5-cycle cosine above 1e-9:", np.flatnonzero(np.abs(W @ tone) > 1e-9).tolist(),
      "each", np.round(np.abs(W @ tone)[5], 6))
