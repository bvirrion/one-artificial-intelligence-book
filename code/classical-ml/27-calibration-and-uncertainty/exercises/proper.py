"""Exercise 7: which scores are minimised, in expectation, by stating the true probability p = 0.7."""
import numpy as np


def main():
    q = np.linspace(0.001, 0.999, 999)
    p = 0.7
    expected = {"Brier": p * (1 - q) ** 2 + (1 - p) * q**2,
                "log loss": -(p * np.log(q) + (1 - p) * np.log(1 - q)),
                "absolute": p * (1 - q) + (1 - p) * q}
    return {name: round(q[np.argmin(v)], 3) for name, v in expected.items()}


if __name__ == "__main__":
    print(main())
