"""Fair, or biased towards heads at 0.6? Flip until the odds reach 99 to 1 either way."""
import numpy as np

STEP_HEADS = np.log(0.6 / 0.5)
STEP_TAILS = np.log(0.4 / 0.5)
GOAL = np.log(99)


def flips_to_decide(bias, runs, rng, limit=20_000):
    counts, verdicts = [], []
    for _ in range(runs):
        flips = rng.random(limit) < bias
        path = np.cumsum(np.where(flips, STEP_HEADS, STEP_TAILS))
        hit = np.flatnonzero(np.abs(path) >= GOAL)
        counts.append(hit[0] + 1)
        verdicts.append(path[hit[0]] > 0)
    return np.array(counts), np.array(verdicts)


if __name__ == "__main__":
    drift = 0.6 * STEP_HEADS + 0.4 * STEP_TAILS
    print(f"expected log ratio per flip, when the coin is biased: {drift:.5f}")
    print(f"log(99) / that: {GOAL / drift:.0f} flips")
    rng = np.random.default_rng(0)
    for bias in (0.6, 0.5):
        counts, verdicts = flips_to_decide(bias, 4_000, rng)
        print(f"true bias {bias}: median flips {np.median(counts):.0f}, mean {counts.mean():.0f},", end="")
        print(f" decided 'biased' {verdicts.mean():.4f}")
