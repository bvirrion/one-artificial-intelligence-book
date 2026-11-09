import numpy as np
from s01_curve import digits, fit, stratified

if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    lab = stratified(yp, 2, seed=0)
    unl = np.setdiff1d(np.arange(len(yp)), lab)
    model = fit(Xp[lab], yp[lab])
    before = int(np.sum(np.isin(model.predict(Xt), [0, 2, 4]) & (model.predict(Xt) != yt)))
    print(f"threshold 0.95; round 0: test accuracy {model.score(Xt, yt):.3f}, "
          f"confidence {model.predict_proba(Xt).max(1).mean():.3f}")
    print("round   added   right   test accuracy   confidence   pseudo-labels per digit 0 to 9")
    for r in range(1, 6):
        p = model.predict_proba(Xp[unl])
        keep = p.max(1) >= 0.95
        guess = p.argmax(1)[keep]
        model = fit(np.vstack([Xp[lab], Xp[unl][keep]]), np.r_[yp[lab], guess])
        counts = " ".join(f"{c:3d}" for c in np.bincount(guess, minlength=10))
        print(f"{r:5d}   {keep.sum():5d}   {np.mean(guess == yp[unl][keep]):.3f}   {model.score(Xt, yt):13.3f}   "
              f"{model.predict_proba(Xt).max(1).mean():10.3f}   {counts}")
    after = int(np.sum(np.isin(model.predict(Xt), [0, 2, 4]) & (model.predict(Xt) != yt)))
    print(f"test digits wrongly called 0, 2 or 4: {before} before, {after} after")
