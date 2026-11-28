"""s02's measurement through a shared-memory buffer and a flag instead of a socket: the
sender copies the message in and raises the flag; the receiver, spinning on another core,
copies it out. The same fit. Measured on the laptop."""
from pingpong import shm
from s02_fit import SIZES, fit, repeat

times = shm(SIZES, repeat)
alpha, beta = fit(times)
print(f"{'bytes':>10s} {'one-way us':>11s} {'GB/s':>6s}")
for n, t in times.items():
    print(f"{n:10,d} {1e6 * t:11.2f} {n / t / 1e9:6.2f}")
print(f"alpha {1e6 * alpha:.2f} us, 1/beta {1 / beta / 1e9:.2f} GB/s")
