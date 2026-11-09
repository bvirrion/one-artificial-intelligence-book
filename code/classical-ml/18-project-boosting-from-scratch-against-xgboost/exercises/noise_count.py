"""Exercise 8: the gap between trees and network as noise columns are added, one seed each."""
from s02_binner_fixed import table
from s15_network import network, trees
from s16_rotate_and_noise import with_noise
from sklearn.metrics import roc_auc_score


def main(counts=(0, 10, 40), epochs=60):
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    out = {}
    for k in counts:
        A, B = with_noise(Xa, Xb, k) if k else (Xa, Xb)
        out[k] = (round(float(roc_auc_score(yb, network(A, ya, B, epochs=epochs)[:, 1])), 4),
                  round(float(roc_auc_score(yb, trees(A, ya, B)[:, 1])), 4))
    return out


if __name__ == "__main__":
    print(main())
