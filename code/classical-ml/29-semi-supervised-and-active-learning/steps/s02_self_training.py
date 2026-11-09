import numpy as np
from s01_curve import digits, fit, stratified


def self_train(Xp, yp, lab, tau, rounds=5, Xt=None, yt=None):
    """Train on the labels, then repeatedly add every unlabelled row whose top probability is at least tau,
    with the model's own guess as its label, and retrain. yp is used only to score the guesses."""
    unl = np.setdiff1d(np.arange(len(yp)), lab)
    model, history = fit(Xp[lab], yp[lab]), []
    for _ in range(rounds):
        p = model.predict_proba(Xp[unl])
        keep = p.max(1) >= tau
        guess = model.classes_[p.argmax(1)]
        if keep.any():
            model = fit(np.vstack([Xp[lab], Xp[unl][keep]]), np.r_[yp[lab], guess[keep]])
        history.append((keep.sum(), np.mean(guess[keep] == yp[unl][keep]) if keep.any() else np.nan,
                        model.score(Xt, yt), model.predict_proba(Xt).max(1).mean()))
    return model, history


if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    lab = stratified(yp, 2, seed=0)
    base = fit(Xp[lab], yp[lab])
    conf = base.predict_proba(Xt).max(1).mean()
    print(f"20 labels: test accuracy {base.score(Xt, yt):.3f}, mean confidence {conf:.3f}")
    print("round   pseudo-labels   their accuracy   test accuracy   test confidence")
    for r, (n, acc, test, conf) in enumerate(self_train(Xp, yp, lab, 0.7, Xt=Xt, yt=yt)[1], 1):
        print(f"{r:5d}   {n:13d}   {acc:14.3f}   {test:13.3f}   {conf:15.3f}")
