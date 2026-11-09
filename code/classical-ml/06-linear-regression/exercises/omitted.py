"""Exercise 8: a planted column whose sign depends on what else is in the model."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit


def main():
    table = make_rentals()
    temp, count = table["temp"], table["count"].copy()
    rng = np.random.default_rng(3)
    humid = np.clip(0.95 - 0.9 * temp + rng.normal(0, 0.06, temp.size), 0, 1)
    count = count + 1000 * humid  # planted: wet air sells rentals, a little, at any given temperature
    one = np.ones_like(temp)
    alone = fit(np.column_stack([one, humid]), count)[1]
    both = fit(np.column_stack([one, humid, temp, temp**2]), count)[1]
    return float(np.corrcoef(humid, temp)[0, 1]), float(alone), float(both)


if __name__ == "__main__":
    correlation, alone, both = main()
    print(f"correlation with temp {correlation:.2f}; coefficient alone {alone:.0f}, beside temp {both:.0f}")
