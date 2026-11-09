import numpy as np
from s04_temperature import fit_temperature, logits, softmax, splits
from s07_ensemble import average, ensemble


def brier(p_good, y):
    return np.mean((p_good - y) ** 2)


def decompose(p_good, y, bins=20):
    """Murphy's split of the Brier score over bins of p(good): reliability - resolution + uncertainty."""
    which = np.minimum((p_good * bins).astype(int), bins - 1)
    base = y.mean()
    rel = res = 0.0
    for b in np.unique(which):
        share, f, o = np.mean(which == b), p_good[which == b].mean(), y[which == b].mean()
        rel += share * (f - o) ** 2
        res += share * (o - base) ** 2
    return rel, res, base * (1 - base)


if __name__ == "__main__":
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    models = ensemble(Xa, ya)
    T = fit_temperature(logits(models[0], Xv), yv)
    print("                  Brier  reliability  resolution  uncertainty  left over")
    for name, p in (("network         ", softmax(logits(models[0], Xt))[:, 1]),
                    ("with temperature", softmax(logits(models[0], Xt) / T)[:, 1]),
                    ("ensemble of five", average(models, Xt)[:, 1]),
                    ("base rate always", np.full(len(yt), ya.mean()))):
        rel, res, unc = decompose(p, yt)
        b = brier(p, yt)
        print(f"{name}  {b:.4f}    {rel:.4f}      {res:.4f}      {unc:.4f}     {b - (rel - res + unc):+.4f}")
