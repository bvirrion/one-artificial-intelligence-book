"""The price of retries: attempts until success, and a job that restarts."""
import numpy as np


def geometric_law(p):
    return 1 / p, (1 - p) / p ** 2


def expected_steps(length, q):
    return ((1 - q) ** (-length) - 1) / q


def with_checkpoints(length, every, q):
    return (length / every) * expected_steps(every, q)


def best_interval(cost, q, top=2_000):
    per_step = [(expected_steps(k, q) + cost) / k for k in range(1, top + 1)]
    best = int(np.argmin(per_step))
    return best + 1, per_step[best]


def simulate(length, q, runs=20_000, seed=0):
    rng = np.random.default_rng(seed)
    totals = np.zeros(runs)
    for i in range(runs):
        total = 0
        while True:
            fail_at = rng.geometric(q)
            if fail_at > length:
                total += length
                break
            total += fail_at
        totals[i] = total
    return totals.mean()


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    print("attempts until success:")
    for p in (0.5, 0.1, 0.01):
        draws = rng.geometric(p, size=1_000_000)
        mean, variance = geometric_law(p)
        print(f"  p = {p}: mean {draws.mean():.3f} (1/p = {mean:.1f})", end="")
        print(f"  variance {draws.var():.1f} ((1-p)/p^2 = {variance:.1f})")
    print("a job of 1000 steps, with a failure chance per step of q:")
    for q in (1e-4, 1e-3, 3e-3):
        print(f"  q = {q}: expected {expected_steps(1000, q):.1f}  simulated {simulate(1000, q):.1f}")
    print("the same job at q = 1e-3, checkpointed every k steps; a checkpoint costs nothing here:")
    for k in (1000, 500, 100, 10):
        print(f"  k = {k:>4}: expected {with_checkpoints(1000, k, 1e-3):.1f}")
    print("a job of 1e5 steps at q = 1e-3, not run:", f"{expected_steps(100_000, 1e-3):.3g}")
    k, per_step = best_interval(10, 1e-3)
    print(f"a save costing 10 steps at q = 1e-3: best k {k}, cost per useful step {per_step:.4f}")
    print(f"  sqrt(2c/q) = {(2 * 10 / 1e-3) ** 0.5:.1f}")
    print(f"allowing for 99% at p = 0.1: {int(np.ceil(np.log(0.01) / np.log(0.9)))} attempts")
    print(f"P(T > 100) at p = 0.01: {0.99 ** 100:.4f}  and 1/e = {np.exp(-1):.4f}")
    print(f"standard deviation at p = 0.01: {geometric_law(0.01)[1] ** 0.5:.2f}")
