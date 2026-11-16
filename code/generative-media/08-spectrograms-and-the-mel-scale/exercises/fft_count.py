"""Exercise 8: a recursive radix-2 FFT that counts its complex multiplications, against
numpy.fft.fft and against the n^2 of the matrix product."""
import numpy as np

count = 0


def fft(x):
    global count
    n = len(x)
    if n == 1:
        return x.copy()
    even, odd = fft(x[0::2]), fft(x[1::2])
    twiddled = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    count += n // 2
    return np.concatenate([even + twiddled, even - twiddled])


rng = np.random.default_rng(0)
print("     n   multiplications   n/2 log2 n          n^2   difference from numpy")
for n in (8, 64, 512, 4096):
    x = rng.standard_normal(n) + 0j
    count = 0
    X = fft(x)
    print(f"{n:6d} {count:17,d} {n // 2 * int(np.log2(n)):12,d} {n * n:12,d}"
          f"   {np.abs(X - np.fft.fft(x)).max():.1e}")
