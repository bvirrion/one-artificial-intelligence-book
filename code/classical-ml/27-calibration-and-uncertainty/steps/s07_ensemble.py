import numpy as np
from s04_temperature import ece, logits, nll, softmax, splits, train


def ensemble(X, y, seeds=(0, 1, 2, 3, 4)):
    """Networks differing only in their random start and the order of their minibatches."""
    return [train(X, y, seed=s) for s in seeds]


def average(models, X):
    """The ensemble's probabilities: the members' probabilities, averaged."""
    return np.mean([softmax(logits(m, X)) for m in models], axis=0)


if __name__ == "__main__":
    (Xa, ya), _, (Xt, yt) = splits()
    models = ensemble(Xa, ya)
    for i, m in enumerate(models):
        p = softmax(logits(m, Xt))
        print(f"member {i}: accuracy {np.mean(p.argmax(1) == yt):.3f}, ECE {ece(p.max(1), p.argmax(1) == yt):.3f},"
              f" NLL {nll(np.log(p), yt):.3f}")
    p = average(models, Xt)
    print(f"ensemble: accuracy {np.mean(p.argmax(1) == yt):.3f}, ECE {ece(p.max(1), p.argmax(1) == yt):.3f},"
          f" NLL {nll(np.log(p), yt):.3f}")
    votes = np.array([softmax(logits(m, Xt)).argmax(1) for m in models])
    print(f"test rows where the members disagree: {np.mean(votes.min(0) != votes.max(0)):.3f}")
