"""Weekend problem: split conformal prediction sets at 90 percent, over 200 random splits, clean and blurred."""
import numpy as np
from s04_temperature import logits, softmax, splits, train
from scipy.stats import beta

ALPHA = 0.1


def conformal_threshold(scores, alpha=ALPHA):
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score."""
    n = len(scores)
    return np.sort(scores)[int(np.ceil((n + 1) * (1 - alpha))) - 1]


def main():
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    model = train(Xa, ya)
    X, y = np.r_[Xv, Xt], np.r_[yv, yt]  # 3000 rows the network never trained on
    p = softmax(logits(model, X))
    blurred = softmax(logits(model, X + np.random.default_rng(1).normal(size=X.shape)))
    rng = np.random.default_rng(0)
    cover, size, cover_b, size_b, empty = [], [], [], [], []
    for _ in range(200):
        order = rng.permutation(3000)
        cal, test = order[:1000], order[1000:]
        q = conformal_threshold(1 - p[cal, y[cal]])
        for probs, c, s in ((p, cover, size), (blurred, cover_b, size_b)):
            sets = probs[test] >= 1 - q
            c.append(np.mean(sets[np.arange(2000), y[test]]))
            s.append(sets.sum(1).mean())
        empty.append(np.mean((p[test] >= 1 - q).sum(1) == 0))
    n, l_ = 1000, int(np.floor(1001 * ALPHA))
    theory = beta(n + 1 - l_, l_)
    return {"coverage": (round(np.mean(cover), 4), round(np.std(cover), 4), round(min(cover), 4), round(max(cover), 4)),
            "theory": (round(theory.mean(), 4), round(theory.std(), 4),
                       round(np.sqrt(theory.std() ** 2 + 0.09 / 2000), 4)),  # plus the test set's own sampling
            "size": round(np.mean(size), 3), "empty": round(np.mean(empty), 4),
            "blurred": (round(np.mean(cover_b), 4), round(np.mean(size_b), 3)),
            "bound": round(1 - ALPHA + 1 / 1001, 4)}


if __name__ == "__main__":
    print(main())
