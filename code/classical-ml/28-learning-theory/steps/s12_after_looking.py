import numpy as np

# The labels are fair coin flips: no rule can do better than error 0.5 on new points.
# After seeing the sample, we "fix" a class of one rule, the rule that remembers the sample, and apply the
# one-rule bound from Hoeffding: true error <= training error + sqrt(ln(2 / delta) / (2 m)).


def remember(x, y):
    table = dict(zip(x.tolist(), y.tolist(), strict=True))
    return lambda q: np.array([table.get(v, 0) for v in q.tolist()])


if __name__ == "__main__":
    m, delta, runs = 50, 0.05, 1000
    slack = np.sqrt(np.log(2 / delta) / (2 * m))
    rng = np.random.default_rng(0)
    held, trains, fresh = 0, [], []
    for _ in range(runs):
        x, y = rng.random(m), rng.integers(0, 2, m)
        rule = remember(x, y)
        train = np.mean(rule(x) != y)
        xn, yn = rng.random(2000), rng.integers(0, 2, 2000)
        trains.append(train)
        fresh.append(np.mean(rule(xn) != yn))
        held += fresh[-1] <= train + slack
    print(f"mean training error {np.mean(trains):.3f}; slack {slack:.3f}; promised: the bound holds in 95% of runs")
    print(f"mean error on fresh points {np.mean(fresh):.3f}; bound held in {held} of {runs} runs")
