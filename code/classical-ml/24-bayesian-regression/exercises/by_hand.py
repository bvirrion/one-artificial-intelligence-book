"""Exercise 1: a line through the origin, y = w x, with w ~ N(0, 1): its posterior by hand, from the five points."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_predictive import NOISE, PRIOR_SD, make_data  # noqa: E402


def main():
    x, y = make_data()
    sxx, sxy = float(x @ x), float(x @ y)
    precision = 1 / PRIOR_SD**2 + sxx / NOISE**2
    mean = sxy / NOISE**2 / precision
    return (round(sxx, 4), round(sxy, 4), round(precision, 3), round(mean, 4), round(precision**-0.5, 4),
            round(sxy / sxx, 4))


if __name__ == "__main__":
    print(main())
