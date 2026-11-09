"""Exercise 4: a chain started far away; when it arrives, and what keeping the start costs."""
import numpy as np
from s02_laplace import grid_truth, make_data
from s03_metropolis import metropolis


def main():
    x, y = make_data()
    _, mean, cov, _ = grid_truth(x, y)
    arrived, keep_all, drop = [], [], []
    for seed in range(20):  # averaging over 20 chains removes most of the noise and leaves the start's pull
        chain, _ = metropolis(x, y, step=0.2, n=3000, start=(-6.0, -6.0), seed=seed)
        dist = np.abs((chain - mean) / np.sqrt(np.diag(cov))).max(1)
        arrived.append(int(np.argmax(dist < 2)) + 1)  # first state within two sd of the mean in both weights
        keep_all.append(chain[:, 1].mean())
        drop.append(chain[500:, 1].mean())
    return (int(np.median(arrived)), round(np.mean(keep_all), 3), round(np.mean(drop), 3), round(mean[1], 3),
            round(np.std(drop), 3))


if __name__ == "__main__":
    print(main())
