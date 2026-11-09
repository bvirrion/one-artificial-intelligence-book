"""Exercise 6: ECE with twenty equal-width bins against twenty equal-mass bins."""
import numpy as np
from s04_temperature import ece, logits, softmax, splits, train


def ece_mass(conf, correct, bins=20):
    """Bins holding equal numbers of rows: sort by confidence and cut into equal slices."""
    order = np.argsort(conf, kind="stable")
    return sum(len(s) / len(conf) * abs(correct[s].mean() - conf[s].mean()) for s in np.array_split(order, bins))


def main():
    (Xa, ya), _, (Xt, yt) = splits()
    p = softmax(logits(train(Xa, ya), Xt))
    conf, correct = p.max(1), p.argmax(1) == yt
    rng = np.random.default_rng(0)
    fair = np.zeros((200, 2))
    for d in range(200):
        c = 0.5 + 0.5 * rng.beta(5, 1, 2000)
        r = rng.random(2000) < c
        fair[d] = [ece(c, r), ece_mass(c, r)]
    return (round(ece(conf, correct), 3), round(ece_mass(conf, correct), 3), tuple(np.round(fair.mean(0), 4)))


if __name__ == "__main__":
    print(main())
