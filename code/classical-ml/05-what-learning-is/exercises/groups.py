"""Exercise 8: readings from one sensor are not independent; a random split flatters a memoriser."""
import common  # noqa: F401
import numpy as np


def main(sensors=40, readings=10, repeats=200):
    rng = np.random.default_rng(16)
    random_split, by_sensor = [], []
    for _ in range(repeats):
        offset = rng.normal(0, 1, sensors)
        who = np.repeat(np.arange(sensors), readings)
        y = offset[who] + rng.normal(0, 0.2, who.size)
        mask = rng.random(who.size) < 0.7
        means = {s: y[mask & (who == s)].mean() for s in range(sensors) if (mask & (who == s)).any()}
        guess = np.array([means.get(s, y[mask].mean()) for s in who[~mask]])
        random_split.append(np.mean((guess - y[~mask]) ** 2))
        seen = rng.permutation(sensors)[: int(sensors * 0.7)]
        mask = np.isin(who, seen)
        means = {s: y[who == s].mean() for s in seen}
        guess = np.array([means.get(s, y[mask].mean()) for s in who[~mask]])
        by_sensor.append(np.mean((guess - y[~mask]) ** 2))
    return float(np.mean(random_split)), float(np.mean(by_sensor))


if __name__ == "__main__":
    a, b = main()
    print(f"random split {a:.4f}, split by sensor {b:.4f}")
