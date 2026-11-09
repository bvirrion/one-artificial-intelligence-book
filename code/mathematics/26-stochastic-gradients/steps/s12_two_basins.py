"""Two basins, one deeper: does gradient noise carry the run over the ridge?"""
import numpy as np


def f(w, tilt=0.5):
    return (w ** 2 - 1) ** 2 + tilt * w


def run(noise, rate, steps=2_000, start=1.0, seed=0, tilt=0.5):
    """Per-example losses (w^2 - 1)^2 + c_i w with c_i of mean `tilt` and sd `noise`; one example a step."""
    rng, w, deep = np.random.default_rng(seed), start, 0
    for _ in range(steps):
        w = w - rate * (4 * w ** 3 - 4 * w + tilt + noise * rng.normal())
        deep += w < 0
    return w, deep / steps


if __name__ == "__main__":
    grid = np.linspace(-1.5, 1.5, 30_001)
    for name, side in (("shallow", grid[grid > 0]), ("deep", grid[grid < 0])):
        print(f"{name} minimum near w = {side[np.argmin(f(side))]:.3f}, f = {f(side).min():.3f}")
    for noise, rate in ((0.0, 0.03), (2.0, 0.01), (2.0, 0.03), (8.0, 0.01), (8.0, 0.03)):
        ends = [run(noise, rate, seed=s) for s in range(100)]
        print(f"noise sd {noise}, rate {rate}: {sum(w < 0 for w, _ in ends):>3} of 100 runs end in the deep basin; "
              f"share of steps spent there {np.mean([d for _, d in ends]):.2f}")
