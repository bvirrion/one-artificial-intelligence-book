"""The best h for a second difference: truncation against rounding."""
import math


def second(f, x, h):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


if __name__ == "__main__":
    exact = -math.sin(1.0)
    rows = []
    for k in range(10, 73):
        h = 10 ** (-k / 10)
        rows.append((abs(second(math.sin, 1.0, h) - exact), h))
    error, best = min(rows)
    print(f"best h on the grid: {best:.1e}, error {error:.1e}")
    print(f"machine epsilon to the power 1/4: {(2 ** -52) ** 0.25:.1e}")
