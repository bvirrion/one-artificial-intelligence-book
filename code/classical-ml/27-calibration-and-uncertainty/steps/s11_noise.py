import numpy as np
from s04_temperature import fit_temperature, logits, softmax, splits
from s07_ensemble import average, ensemble

if __name__ == "__main__":
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    models = ensemble(Xa, ya)
    T = fit_temperature(logits(models[0], Xv), yv)
    noise = np.random.default_rng(2).normal(0, 3, Xt.shape)  # not wine: eleven random numbers per row
    print("                   mean confidence     share above 0.95")
    print("                   wine    noise       wine    noise")
    for name, f in (("network         ", lambda X: softmax(logits(models[0], X))),
                    ("with temperature", lambda X: softmax(logits(models[0], X) / T)),
                    ("ensemble of five", lambda X: average(models, X))):
        a, b = f(Xt).max(1), f(noise).max(1)
        print(f"{name}   {a.mean():.3f}   {b.mean():.3f}       {np.mean(a > 0.95):.3f}   {np.mean(b > 0.95):.3f}")
    votes = np.array([softmax(logits(m, noise)).argmax(1) for m in models])
    print(f"noise rows where the five members disagree: {np.mean(votes.min(0) != votes.max(0)):.3f}")
