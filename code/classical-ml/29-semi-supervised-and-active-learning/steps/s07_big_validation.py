import numpy as np
from s01_curve import digits, fit, stratified
from s02_self_training import self_train

if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    taus = (0.0, 0.5, 0.7, 0.9, 0.95)
    big, small, plain, picks = [], [], [], []
    for seed in range(10):
        lab = stratified(yp, 2, seed)
        rest = np.setdiff1d(np.arange(len(yp)), lab)
        val = rest[stratified(yp[rest], 20, seed + 100)]  # 200 more labelled rows, for tuning only
        models = [self_train(Xp, yp, lab, t, Xt=Xt, yt=yt)[0] for t in taus]
        best_big = max(models, key=lambda m: m.score(Xp[val], yp[val]))
        val10 = val[::20]  # one row per digit: a validation set as small as the labels
        best_small = max(models, key=lambda m: m.score(Xp[val10], yp[val10]))
        picks.append(taus[models.index(best_small)])
        big.append(best_big.score(Xt, yt))
        small.append(best_small.score(Xt, yt))
        plain.append(fit(Xp[np.r_[lab, val]], yp[np.r_[lab, val]]).score(Xt, yt))
    print(f"self-training on 20 labels, threshold tuned on 200 more: test accuracy {np.mean(big):.3f}")
    print(f"the same, tuned on 10 more labels                       : test accuracy {np.mean(small):.3f}")
    print(f"   thresholds it picked over the 10 draws: {sorted(picks)}")
    print(f"plain logistic regression on all 220 labels             : test accuracy {np.mean(plain):.3f}")
