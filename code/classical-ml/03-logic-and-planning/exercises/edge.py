"""Weekend problem: the crossover and the hardness peak of random 3-SAT for several sizes."""
from common import step

s05 = step("s05_random3sat")
RATIOS = [3.0, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.5, 6.0]


def half_point(rows):
    """Where the fraction satisfiable crosses one half, by a straight line between two rows."""
    for (r0, f0, _), (r1, f1, _) in zip(rows, rows[1:], strict=False):
        if f0 >= 0.5 > f1:
            return r0 + (f0 - 0.5) / (f0 - f1) * (r1 - r0)
    return None


def predicted(n):
    return (4.258 * n + 58.26 * n ** (-2 / 3)) / n


def report(sizes=(30, 40, 50), trials=100, seed=1):
    out = {}
    for n in sizes:
        rows = s05.sweep(n, RATIOS, trials=trials, seed=seed)
        peak = max(rows, key=lambda r: r[2])
        out[n] = {"half": half_point(rows), "peak": peak[0], "peak_median": peak[2], "rows": rows}
    return out


if __name__ == "__main__":
    for n, r in report().items():
        print(f"n = {n}: half at {r['half']:.2f}, peak at {r['peak']}, median there {r['peak_median']}, "
              f"fit {predicted(n):.2f}")
        print("  ", [(a, round(b, 2)) for a, b, _ in r["rows"]])
