"""Weekend problem: the cubic wall, from the times measured in s14 and s15 on this laptop."""
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs"
RAM_GB = 19  # the laptop's memory


def main():
    text = (OUT / "s14_cubic.txt").read_text(encoding="utf8")
    pairs = [(int(n), float(s)) for n, s in re.findall(r"n = +(\d+): Cholesky ([\d.]+) s", text)]
    n0, t0 = pairs[-1]
    c = t0 / n0**3  # cubic through the largest measured size
    hour = (3600 / c) ** (1 / 3)
    hundred = (36 / c) ** (1 / 3)  # 100 evaluations of the evidence in one hour
    memory = np.sqrt(RAM_GB * 1e9 / 8)  # one n x n matrix of 8-byte numbers fills the memory
    at_memory = c * memory**3
    ind = (OUT / "s15_inducing.txt").read_text(encoding="utf8")
    exact_err, exact_t = map(float, re.search(r"exact, n = 4000: error ([\d.]+), ([\d.]+) s", ind).groups())
    rows = [(int(m), float(e), float(t)) for m, e, t in
            re.findall(r"m = +(\d+): .*?inducing points error ([\d.]+) in ([\d.]+) s", ind)]
    same = [(m, round(exact_t / t)) for m, e, t in rows if e <= exact_err + 1e-4 and t > 0]
    speed = n0**3 / 3 / t0  # floating-point operations per second, from n^3 / 3 for one Cholesky
    two = np.sqrt(RAM_GB * 1e9 / 16)  # the matrix and its factor, both held
    m100 = [t for m, e, t in rows if m == 100][0] / (4000 * 100**2)  # seconds per n m^2, measured
    n_ind = 3600 / (m100 * 100**2)  # n with m = 100 in one hour, from the measured cost
    return {"c": f"{c:.2e}", "speed": f"{speed:.1e}", "hour": round(hour, -2), "hundred": round(hundred, -2),
            "memory": round(memory, -2), "minutes": round(at_memory / 60), "two": round(two, -2),
            "two_minutes": round(c * two**3 / 60, 1), "faster": round(hour * 2, -2),
            "exact": (exact_err, exact_t), "same": same[0],
            "n_ind": f"{n_ind:.1e}", "K_mn_GB": round(n_ind * 100 * 8 / 1e9)}


if __name__ == "__main__":
    print(main())
