import numpy as np
from s01_curve import digits, fit, stratified
from s02_self_training import self_train

if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    labs = [stratified(yp, 2, seed) for seed in range(10)]
    base = [fit(Xp[lab], yp[lab]).score(Xt, yt) for lab in labs]
    print(f"20 labels, no self-training: test accuracy {np.mean(base):.3f} (sd {np.std(base):.3f}) over 10 draws")
    print("threshold   pseudo-labels in the last round   their accuracy   test accuracy   sd")
    for tau in (0.0, 0.5, 0.7, 0.9, 0.95, 0.99):
        runs = [self_train(Xp, yp, lab, tau, Xt=Xt, yt=yt)[1][-1] for lab in labs]
        n, test = np.mean([r[0] for r in runs]), np.mean([r[2] for r in runs])
        acc = f"{np.mean([r[1] for r in runs]):14.3f}" if n else "          none"
        print(f"{tau:9.2f}   {n:31.0f}   {acc}   {test:13.3f}   {np.std([r[2] for r in runs]):.3f}")
