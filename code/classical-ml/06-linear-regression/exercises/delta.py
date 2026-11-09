"""Exercises 6 and 7: Huber's delta against many bad labels, and against one bad input."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit
from s10_corrupt import huber_fit


def sweep(share=0.05, seed=0):
    table = make_rentals()
    temp, count = table["temp"], table["count"].copy()
    X = np.column_stack([np.ones_like(temp), temp])
    clean = fit(X, count)[1]
    rng = np.random.default_rng(seed)
    bad = rng.random(len(count)) < share
    hot = temp > np.quantile(temp, 0.7)
    count[bad & hot] *= 10
    rows = [("least squares", fit(X, count)[1])]
    for delta in (100.0, 500.0, 1000.0, 3000.0, 10000.0):
        rows.append((f"delta {delta:.0f}", huber_fit(X, count, delta)[1]))
    return clean, int((bad & hot).sum()), rows


def bad_input():
    table = make_rentals()
    temp, count = table["temp"].copy(), table["count"]
    X = np.column_stack([np.ones_like(temp), temp])
    clean = huber_fit(X, count, 1000.0)[1]
    day = int(np.argmax(count))
    X[day, 1] = 20.0  # a thermometer in other units on the busiest day
    return clean, fit(X, count)[1], huber_fit(X, count, 1000.0)[1], float(count[day])


if __name__ == "__main__":
    clean, bad, rows = sweep()
    print(f"clean slope {clean:.0f}; rows made ten times too large: {bad}")
    for name, slope in rows:
        print(f"{name:14s} slope {slope:.0f}")
    before, squares, after, busiest = bad_input()
    print(f"one bad input: Huber before {before:.0f}, least squares {squares:.0f}, Huber after {after:.0f}")
    print(f"the bad input's count {busiest:.0f}")
