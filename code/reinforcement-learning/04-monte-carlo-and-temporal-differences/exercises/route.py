"""Weekend problem: arrival forecasts along a fixed route, and the best n of an n-step return."""
import numpy as np

MEAN = 10.0


def target_error(stops, sd, e, n, samples=200_000, seed=0):
    """Mean squared error of the n-step target at the depot, for a table too high by a fraction e."""
    rng = np.random.default_rng(seed)
    legs = rng.normal(MEAN, sd, size=(samples, n))
    target = legs.sum(axis=1) + (1 + e) * MEAN * (stops - n)
    return float(((target - MEAN * stops) ** 2).mean())


def formula(stops, sd, e, n):
    return (e * MEAN * (stops - n)) ** 2 + n * sd**2


def rule(stops, sd, e):
    """The n at which bias squared and variance balance, kept inside 1 .. stops."""
    return min(max(stops - sd**2 / (2 * (e * MEAN) ** 2), 1), stops)


def learn(stops, sd, n, alpha, episodes, seed, e=0.2):
    """n-step TD on the route, from a table too high by e. RMS error against the truth, every stop."""
    rng = np.random.default_rng(seed)
    v = (1 + e) * MEAN * (stops - np.arange(stops))
    truth = MEAN * (stops - np.arange(stops))
    for _ in range(episodes):
        legs = rng.normal(MEAN, sd, size=stops)
        for t in range(stops):
            end = min(t + n, stops)
            g = legs[t:end].sum() + (v[end] if end < stops else 0.0)
            v[t] += alpha * (g - v[t])
    return float(np.sqrt(((v - truth) ** 2).mean()))


if __name__ == "__main__":
    print("20 stops, sd 3, table 20 % too high:   n, formula, sampled")
    for n in (1, 5, 10, 15, 18, 19, 20):
        print(f"{n:4d} {formula(20, 3, 0.2, n):9.1f} {target_error(20, 3, 0.2, n):9.1f}")
    print("stops  sd    e    rule n*   best n by formula")
    for stops, sd, e in ((20, 3, 0.2), (20, 8, 0.2), (20, 3, 0.05), (20, 8, 0.05), (40, 8, 0.2), (40, 3, 0.05),
                         (80, 8, 0.2), (80, 8, 0.05)):
        best = min(range(1, stops + 1), key=lambda n: formula(stops, sd, e, n))
        print(f"{stops:5d} {sd:3d} {e:5.2f} {rule(stops, sd, e):8.3f} {best:10d}")
    print("learning, sd 8, alpha 0.05, 20 episodes, 50 runs: RMS by n")
    for stops in (20, 40):
        row = []
        for n in (1, 2, 4, 8, 12, 16, 20, 30, 40):
            if n <= stops:
                row.append((n, np.mean([learn(stops, 8, n, 0.05, 20, seed) for seed in range(50)])))
        print(f"{stops} stops: " + " ".join(f"{n}:{x:.1f}" for n, x in row))
    print("learning at sd 8, alpha 0.05, by episodes, 20 stops: best n")
    for episodes in (5, 20, 100, 400):
        scores = {n: np.mean([learn(20, 8, n, 0.05, episodes, seed) for seed in range(30)])
                  for n in (1, 2, 4, 8, 12, 16, 20)}
        best = min(scores, key=scores.get)
        print(f"{episodes:4d} episodes: best n {best}, RMS {scores[best]:.1f}; "
              f"n=1 {scores[1]:.1f}; n=20 {scores[20]:.1f}")
