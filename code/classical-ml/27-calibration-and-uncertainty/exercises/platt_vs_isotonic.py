"""Exercise 5: Platt against isotonic as the calibration set grows, twenty random subsets each."""
import numpy as np
from s04_temperature import logits, splits, train
from s06_platt_isotonic import margin, scores
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def main():
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    model = train(Xa, ya)
    mv, mt = margin(logits(model, Xv)), margin(logits(model, Xt))
    rng = np.random.default_rng(0)
    out = {}
    for n in (25, 100, 400, 1000):
        losses = np.zeros((20, 2))
        for r in range(20):
            pick = rng.choice(1000, n, replace=False)
            platt = LogisticRegression(C=1e6).fit(mv[pick, None], yv[pick])
            iso = IsotonicRegression(out_of_bounds="clip").fit(mv[pick], yv[pick])
            losses[r] = [scores(platt.predict_proba(mt[:, None])[:, 1], yt)[1], scores(iso.predict(mt), yt)[1]]
        out[n] = tuple(np.round(losses.mean(0), 3))
    return out


if __name__ == "__main__":
    print(main())
