"""Two processes and a loopback TCP socket: messages of 8 B to 8 MiB sent and echoed back;
the one-way time is half the median round trip. Measured on the laptop."""
from pingpong import tcp

SIZES = [8 * 8**k for k in range(7)] + [8 * 2**20]  # 8 B, 64 B, ..., 2 MiB, 8 MiB


def repeat(n):
    return 200 if n <= 2**15 else 30


if __name__ == "__main__":
    times, _ = tcp(SIZES, repeat)
    print(f"{'bytes':>10s} {'one-way us':>11s} {'GB/s':>6s}")
    for n, t in times.items():
        print(f"{n:10,d} {1e6 * t:11.2f} {n / t / 1e9:6.2f}")
