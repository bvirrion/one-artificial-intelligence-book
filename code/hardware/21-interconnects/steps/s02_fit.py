"""s01's measurement with a model fitted to it: one-way time = alpha + n beta, weighted by
1/t so that small and large messages count alike. alpha is the fixed cost of a message,
1/beta the bandwidth. Measured on the laptop."""
import numpy as np
from pingpong import tcp

SIZES = [8 * 8**k for k in range(7)] + [8 * 2**20]  # 8 B, 64 B, ..., 2 MiB, 8 MiB


def repeat(n):
    return 200 if n <= 2**15 else 30


def fit(times):
    n, t = np.array(list(times)), np.array(list(times.values()))
    beta, alpha = np.polyfit(n, t, 1, w=1 / t)
    return alpha, beta


if __name__ == "__main__":
    times, _ = tcp(SIZES, repeat)
    alpha, beta = fit(times)
    print(f"{'bytes':>10s} {'one-way us':>11s} {'alpha + n beta':>15s}")
    for n, t in times.items():
        print(f"{n:10,d} {1e6 * t:11.2f} {1e6 * (alpha + n * beta):15.2f}")
    print(f"alpha {1e6 * alpha:.2f} us, 1/beta {1 / beta / 1e9:.2f} GB/s; "
          f"alpha and n beta are equal at {alpha / beta / 1e3:,.0f} kB")
