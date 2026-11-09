import numpy as np
from s02_reliability import ece

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("a forecaster calibrated by construction: right with exactly the probability it states")
    print("rows    5 bins   20 bins   50 bins   (mean over 200 draws)")
    for n in (100, 2000, 20000):
        scores = np.zeros((200, 3))
        for d in range(200):
            conf = 0.5 + 0.5 * rng.beta(5, 1, n)  # confidences crowded near 1, like the network's
            correct = rng.random(n) < conf
            scores[d] = [ece(conf, correct, bins) for bins in (5, 20, 50)]
        print(f"{n:5d}   " + "   ".join(f"{s:.4f}" for s in scores.mean(0)))
    print("a forecaster right 90 percent of the time whatever it states, stating 0.80 to 1.00 evenly:")
    print("its true calibration error is the mean of |stated - 0.9|, 0.05")
    scores = np.zeros((200, 3))
    for d in range(200):
        conf = rng.uniform(0.8, 1.0, 2000)
        correct = rng.random(2000) < 0.9
        scores[d] = [ece(conf, correct, bins) for bins in (5, 20, 50)]
    print(" 2000   " + "   ".join(f"{s:.4f}" for s in scores.mean(0)))
