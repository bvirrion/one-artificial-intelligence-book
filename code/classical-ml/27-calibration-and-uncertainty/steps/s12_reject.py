import numpy as np
from s04_temperature import fit_temperature, logits, softmax, splits, train

if __name__ == "__main__":
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    model = train(Xa, ya)
    T = fit_temperature(logits(model, Xv), yv)
    shifted = Xt + np.random.default_rng(1).normal(size=Xt.shape)  # a blur like s10's at sd 1, drawn afresh
    pv = softmax(logits(model, Xv) / T).max(1)
    print("kept on validation   threshold   clean: kept  accuracy   shifted: kept  accuracy")
    for keep in (1.0, 0.9, 0.75, 0.5):
        threshold = np.quantile(pv, 1 - keep) if keep < 1 else 0.0  # the confidence that keeps this share
        row = []
        for X in (Xt, shifted):
            p = softmax(logits(model, X) / T)
            kept = p.max(1) >= threshold
            row += [kept.mean(), np.mean(p.argmax(1)[kept] == yt[kept])]
        print(f"      {keep:.2f}             {threshold:.3f}        {row[0]:.3f}     {row[1]:.3f}"
              f"             {row[2]:.3f}     {row[3]:.3f}")
