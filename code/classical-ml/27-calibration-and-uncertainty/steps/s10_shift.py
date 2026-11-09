import numpy as np
from s04_temperature import ece, fit_temperature, logits, softmax, splits
from s07_ensemble import average, ensemble

if __name__ == "__main__":
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    models = ensemble(Xa, ya)
    T = fit_temperature(logits(models[0], Xv), yv)
    T_ens = fit_temperature(np.log(average(models, Xv)), yv)  # the ensemble's own temperature, on its log probabilities
    rng = np.random.default_rng(1)
    print("noise sd   accuracy   ECE: network  temperature  ensemble  ensemble with temperature")
    for sd in (0.0, 0.5, 1.0, 2.0):
        X = Xt + sd * rng.normal(size=Xt.shape)  # every measurement blurred, in units of its own spread
        out = []
        for p in (softmax(logits(models[0], X)), softmax(logits(models[0], X) / T), average(models, X),
                  softmax(np.log(average(models, X)) / T_ens)):
            out.append(ece(p.max(1), p.argmax(1) == yt))
        acc = np.mean(softmax(logits(models[0], X)).argmax(1) == yt)
        print(f"  {sd:.1f}       {acc:.3f}         " + "        ".join(f"{e:.3f}" for e in out))
