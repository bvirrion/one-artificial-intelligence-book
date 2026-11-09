import numpy as np
from s04_temperature import ece, fit_temperature, logits, softmax, splits, train
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def margin(z):
    """A two-class network's one real number: the difference of its two logits."""
    return z[:, 1] - z[:, 0]


def scores(p_good, y):
    """ECE of the predicted class's confidence, and the mean log loss with probabilities clipped at 1e-15."""
    p = np.c_[1 - p_good, p_good]
    q = np.clip(p[np.arange(len(y)), y], 1e-15, 1)
    return ece(p.max(1), p.argmax(1) == y), -np.mean(np.log(q))


if __name__ == "__main__":
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    model = train(Xa, ya)
    zv, zt = logits(model, Xv), logits(model, Xt)
    for rows in (1000, 50):
        T = fit_temperature(zv[:rows], yv[:rows])
        platt = LogisticRegression(C=1e6).fit(margin(zv[:rows])[:, None], yv[:rows])
        iso = IsotonicRegression(out_of_bounds="clip").fit(margin(zv[:rows]), yv[:rows])
        print(f"calibrated on {rows} validation rows (Platt a = {platt.coef_[0, 0]:.3f}, b = {platt.intercept_[0]:.3f};"
              f" 1/T = {1 / T:.3f}):")
        for name, p in (("none       ", softmax(zt)[:, 1]), ("temperature", softmax(zt / T)[:, 1]),
                        ("Platt      ", platt.predict_proba(margin(zt)[:, None])[:, 1]),
                        ("isotonic   ", iso.predict(margin(zt)))):
            e, loss = scores(p, yt)
            print(f"  {name}: ECE {e:.3f}, log loss {loss:.3f}, distinct probabilities {len(np.unique(p)):4d}")
