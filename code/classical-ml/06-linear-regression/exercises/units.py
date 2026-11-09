"""Exercise 4: temperature in degrees rather than on the unit scale."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit


def main():
    table = make_rentals()
    temp, count = table["temp"], table["count"]
    a = np.column_stack([np.ones_like(temp), temp, temp**2])
    degrees = 41 * temp
    b = np.column_stack([np.ones_like(temp), degrees, degrees**2])
    wa, wb = fit(a, count), fit(b, count)
    return wa, wb, float(np.abs(a @ wa - b @ wb).max()), float(np.linalg.cond(a)), float(np.linalg.cond(b))


if __name__ == "__main__":
    wa, wb, gap, ca, cb = main()
    print(f"unit scale: slope {wa[1]:.1f}, square {wa[2]:.1f}, cond {ca:.0f}")
    print(f"degrees:    slope {wb[1]:.2f}, square {wb[2]:.3f}, cond {cb:.0f}")
    print(f"largest gap between predictions {gap:.2e}")
