"""Exercise 7: AUC under permuted labels, for an honest pipeline and a leaky one."""
import common  # noqa: F401
import numpy as np
from s08_selected import noise, selected_first
from s09_pipeline import selected_inside


def main(rounds=20):
    X, y = noise()
    rng = np.random.default_rng(1)
    honest, leaky = [], []
    for _ in range(rounds):
        shuffled = rng.permutation(y)
        honest.append(selected_inside(X, shuffled))
        leaky.append(selected_first(X, shuffled))
    return float(np.mean(honest)), float(np.mean(leaky))


if __name__ == "__main__":
    print("permuted labels: selected inside {:.3f}  selected first {:.3f}".format(*main()))
