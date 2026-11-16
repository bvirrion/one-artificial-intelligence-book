"""Weekend problem: a fog bank. Uniform fog by hand, slabs of fog whose edges fall between
samples, and the named result: the step-size rule, the largest step at which compositing
with one sample per step stays within 1 % of the true transmittance through a slab of
density sigma, sigma x step <= 0.01, checked against slabs of random position and depth."""
import _load  # noqa: F401
import numpy as np
from nerf import FAR, NEAR

print(f"Part I: sigma 0.3 per m over 5 m: transmittance {np.exp(-1.5):.4f};"
      f" 20 steps of 0.25 m: {(np.exp(-0.3 * 0.25)) ** 20:.4f}")


def worst_error(sigma, step, trials=2000, seed=0):
    """Largest relative error of the transmittance through a slab 0.5 to 1 m deep, starting
    anywhere, when the density is read at the midpoints of bins of the given step."""
    rng = np.random.default_rng(seed)
    start, width = 1 + rng.uniform(0, 1, trials), rng.uniform(0.5, 1.0, trials)
    mids = (np.arange(int(3.5 / step) + 2) + 0.5) * step
    inside = (mids[None] >= start[:, None]) & (mids[None] < (start + width)[:, None])
    estimate = np.exp(-sigma * step * inside.sum(1))
    return np.abs(estimate / np.exp(-sigma * width) - 1).max()


print("Part II: sigma 2 per m, slabs 0.5 to 1 m deep:")
for step in (0.2, 0.05, 0.01):
    print(f"  step {step} m: worst relative error {worst_error(2.0, step):.4f}")
print("Part IV: PSNR of a transmittance error of 1 % on a sky of 0.9:"
      f" {10 * np.log10(1 / 0.009 ** 2):.1f} dB")
print("Part V: the rule sigma x step <= 0.01 against the measured largest step")
for sigma in (2.0, 10.0, 40.0):
    steps = np.geomspace(1e-4, 0.1, 200)
    ok = [s for s in steps if worst_error(sigma, s, trials=1000) <= 0.01]
    print(f"  sigma {sigma:4.0f} per m: rule {0.01 / sigma:.5f} m, measured {max(ok):.5f} m")
step = (FAR - NEAR) / 48
print(f"  the chapter's spheres: sigma 40, step {step:.4f} m: sigma x step {40 * step:.1f}")
