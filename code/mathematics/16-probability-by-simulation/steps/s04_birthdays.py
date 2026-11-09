"""In a room of 23, do two birthdays match?"""
import numpy as np

rng = np.random.default_rng(2)


def simulated(people, rooms=100_000):
    days = np.sort(rng.integers(365, size=(rooms, people)), axis=1)
    return (days[:, 1:] == days[:, :-1]).any(axis=1).mean()


def exact(people):
    none = 1.0
    for k in range(people):
        none *= (365 - k) / 365
    return 1 - none


for people in (10, 22, 23, 50, 70):
    print(f"{people:>3} people: simulated {simulated(people):.4f}  exact {exact(people):.4f}")
print("pairs among 23:", 23 * 22 // 2)
