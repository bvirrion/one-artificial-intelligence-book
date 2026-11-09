"""Weekend problem: the weak learner's bound. Rounds to zero training error, predicted from the edges and measured."""
import numpy as np
from s01_stump import predict_stump, stump
from s03_rounds import disc
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def run(X, y, rounds):
    """AdaBoost with stumps; per round the weighted error and the training error of the vote."""
    w = np.ones(len(y)) / len(y)
    F = np.zeros(len(y))
    eps_all, train = [], []
    for _ in range(rounds):
        rule = stump(X, y, w)
        eps = max(rule[0], 1e-12)
        alpha = 0.5 * np.log((1 - eps) / eps)
        h = predict_stump(rule, X)
        F += alpha * h
        w = w * np.exp(-alpha * y * h)
        w = w / w.sum()
        eps_all.append(eps)
        train.append(np.mean(np.sign(F) != y))
    return np.array(eps_all), np.array(train), F


def summary(X, y, rounds):
    n = len(y)
    eps, train, F = run(X, y, rounds)
    gamma = 0.5 - eps
    product = np.cumprod(2 * np.sqrt(eps * (1 - eps)))
    exp_bound = np.exp(-2 * np.cumsum(gamma**2))

    def first(mask):
        return int(np.argmax(mask)) + 1 if mask.any() else None

    zero = first(train == 0)
    mean_loss = float(np.mean(np.exp(-y * F)))
    return {"n": n, "first zero": zero, "product below 1/n": first(product < 1 / n),
            "exp bound below 1/n": first(exp_bound < 1 / n), "gamma first": float(gamma[0]),
            "gamma min until zero": float(gamma[: zero or rounds].min()),
            "formula with that gamma": float(np.log(n) / (2 * gamma[: zero or rounds].min() ** 2)),
            "train error at end": float(train[-1]), "mean exp loss": mean_loss, "product at end": float(product[-1])}


def main():
    Xd, yd = disc(1000, 0)
    X, y = load_breast_cancer(return_X_y=True)
    Xa, _, ya, _ = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    flipped = np.random.default_rng(2).random(len(yd)) < 0.1
    return {"disc": summary(Xd, yd, 3000), "cancer": summary(Xa, 2 * ya - 1, 3000),
            "noisy disc": summary(Xd, np.where(flipped, -yd, yd), 3000)}


if __name__ == "__main__":
    for name, s in main().items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
