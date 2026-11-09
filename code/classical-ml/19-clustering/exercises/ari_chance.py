"""Exercise 3: renamed labels score 1; shuffled labels score about 0; plain agreement does not."""
import numpy as np
from sklearn.metrics import adjusted_rand_score, rand_score


def main(seed=0):
    rng = np.random.default_rng(seed)
    truth = np.repeat([0, 1, 2], 100)
    renamed = (truth + 1) % 3
    shuffled = [rng.permutation(truth) for _ in range(200)]
    ari = [adjusted_rand_score(truth, s) for s in shuffled]
    rand = [rand_score(truth, s) for s in shuffled]
    return (adjusted_rand_score(truth, renamed), round(float(np.mean(ari)), 4), round(float(np.max(ari)), 4),
            round(float(np.mean(rand)), 3))


if __name__ == "__main__":
    print(main())
