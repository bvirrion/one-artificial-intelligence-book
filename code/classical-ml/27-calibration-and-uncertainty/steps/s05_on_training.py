import numpy as np
from s04_temperature import ece, fit_temperature, logits, softmax, splits, train

if __name__ == "__main__":
    (Xa, ya), (Xv, yv), (Xt, yt) = splits()
    model = train(Xa, ya)
    za, zt = logits(model, Xa), logits(model, Xt)
    pa = softmax(za)
    print(f"on its own training rows: accuracy {np.mean(pa.argmax(1) == ya):.3f},"
          f" mean confidence {pa.max(1).mean():.3f}")
    for name, T in (("fitted on training rows  ", fit_temperature(za, ya)),
                    ("fitted on validation rows", fit_temperature(logits(model, Xv), yv))):
        p = softmax(zt / T)
        print(f"temperature {name}: {T:.2f}; test ECE {ece(p.max(1), p.argmax(1) == yt):.3f}")
