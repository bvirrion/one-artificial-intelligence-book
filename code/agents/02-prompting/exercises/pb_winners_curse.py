"""Weekend problem: the prompt that won the bake-off. k variants of equal true skill p, chosen on n dev items;
the winner's expected optimism, from simulation, from a normal approximation, and checked on the personas of s11."""
import io
import random
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from statistics import NormalDist, mean

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def e_max(k, draws=200_000, seed=0):
    """E[max of k independent standard normals], by simulation."""
    z = np.random.default_rng(seed).standard_normal((draws, k))
    return float(z.max(axis=1).mean())


def e_max_exact(k):
    """The same by numerical integration of k z phi(z) Phi(z)^(k-1)."""
    nd = NormalDist()
    zs = np.linspace(-8, 8, 16001)
    f = [k * z * nd.pdf(z) * nd.cdf(z) ** (k - 1) for z in zs]
    return float(np.trapezoid(f, zs))


def simulate(k, n, p, rho, trials=20_000, seed=1):
    """Optimism of the winner: its dev score minus p. Item difficulty is shared by the k variants: each item is
    right for a variant when a common normal part plus its own part falls below a threshold."""
    rng = np.random.default_rng(seed)
    t = NormalDist().inv_cdf(p)
    common = rng.standard_normal((trials, 1, n)) * np.sqrt(rho)
    own = rng.standard_normal((trials, k, n)) * np.sqrt(1 - rho)
    right = (common + own) < t
    dev = right.mean(axis=2)
    a, b = right[:, 0].ravel(), right[:, 1].ravel()  # two variants on the same items
    return float((dev.max(axis=1) - p).mean()), float(np.corrcoef(a, b)[0, 1])


def personas():
    with redirect_stdout(io.StringIO()):
        s11 = runpy.run_path(str(HERE / "steps" / "s11_bakeoff.py"), run_name="problem")
    return s11


def main():
    k, n, p = 20, 40, 0.65
    print(f"Part I: E[max of {k}] = {e_max(k):.4f} (simulated), {e_max_exact(k):.4f} (integral)")
    sigma = (p * (1 - p) / n) ** 0.5
    print(f"  sigma = {sigma:.4f}; independent items, predicted {sigma * e_max_exact(k):.4f}, "
          f"simulated {simulate(k, n, p, 0.0)[0]:.4f}")
    for latent in (0.5, 0.8, 0.95):
        opt, r = simulate(k, n, p, latent)
        print(f"Part II: latent {latent}: score correlation {r:.3f}, predicted "
              f"{sigma * (1 - r) ** 0.5 * e_max_exact(k):.4f}, simulated {opt:.4f}")
    s11 = personas()
    S, true = s11["S"], s11["true"]
    near = [r for r in s11["ROLES"] if true[r] > 0.6]
    x = np.array([S[r] for r in near])
    pbar = float(x.mean())
    c = np.corrcoef(x)
    rho = float(c[np.triu_indices(len(near), 1)].mean())
    pred = (pbar * (1 - pbar) * (1 - rho) / n) ** 0.5 * e_max_exact(len(near))
    rng = random.Random(0)
    runs = []
    for _ in range(4000):
        items = rng.sample(range(480), 80)
        runs.append(s11["bakeoff"](near, items[:40], items[40:]))
    gap = mean(r[0] for r in runs) - mean(r[1] for r in runs)
    print(f"Part III: {len(near)} personas above 0.6, mean {pbar:.3f}, spread of true scores "
          f"{max(true[r] for r in near) - min(true[r] for r in near):.3f}, item correlation {rho:.3f}")
    print(f"  predicted optimism {pred:.4f}; measured dev minus next 40: {gap:.4f}")
    print(f"Part IV: E[max of 200] = {e_max_exact(200):.4f}, sqrt(2 ln 20) = {np.sqrt(2 * np.log(20)):.4f}, "
          f"sqrt(2 ln 200) = {np.sqrt(2 * np.log(200)):.4f}")
    for m in (40, 160, 640, 2560):
        print(f"Part IV: n = {m:4}: predicted optimism "
              f"{(pbar * (1 - pbar) * (1 - rho) / m) ** 0.5 * e_max_exact(len(near)):.4f}")


if __name__ == "__main__":
    main()
