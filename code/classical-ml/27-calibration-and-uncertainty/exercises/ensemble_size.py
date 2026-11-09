"""Exercise 8: the ensemble's ECE and NLL with one to five members, and with the ensemble's own temperature."""
import numpy as np
from s04_temperature import ece, fit_temperature, nll, softmax, splits
from s07_ensemble import average, ensemble


def main():
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    models = ensemble(Xa, ya)
    out = {}
    for k in range(1, 6):
        p = average(models[:k], Xt)
        T = fit_temperature(np.log(average(models[:k], Xv)), yv)
        q = softmax(np.log(p) / T)
        out[k] = (round(ece(p.max(1), p.argmax(1) == yt), 3), round(nll(np.log(p), yt), 3),
                  round(ece(q.max(1), q.argmax(1) == yt), 3), round(T, 2))
    return out


if __name__ == "__main__":
    print(main())
