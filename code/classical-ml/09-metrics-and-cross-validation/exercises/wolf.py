"""The weekend problem: the factory that cried wolf."""
import common  # noqa: F401
import numpy as np
from s01_always_no import faults
from sklearn.linear_model import LogisticRegression


def trained(prevalence=0.05, seed=0, n=40000):
    X, y = faults(n, prevalence, seed)
    return LogisticRegression().fit(X, y)


def rates(model, threshold, seed=1, n=200000):
    X, y = faults(n, 0.5, seed)
    guess = model.predict_proba(X)[:, 1] >= threshold
    return float(guess[y == 1].mean()), float(1 - guess[y == 0].mean())


def precision_formula(sensitivity, specificity, prevalence):
    return prevalence * sensitivity / (prevalence * sensitivity + (1 - prevalence) * (1 - specificity))


def coin_flip(sensitivity, specificity):
    return (1 - specificity) / (sensitivity + 1 - specificity)


def table(threshold=0.2):
    model = trained()
    a, b = rates(model, threshold)
    star = coin_flip(a, b)
    rows = []
    for prevalence in (0.5, 0.2, star, 0.05, 0.01, 0.005, 0.001):
        X, y = faults(400000, prevalence, seed=3)
        guess = model.predict_proba(X)[:, 1] >= threshold
        rows.append((prevalence, precision_formula(a, b, prevalence), float(y[guess].mean())))
    return a, b, star, rows


def bills(cost_miss=100.0, cost_alarm=1.0, prevalence=0.005, n=400000):
    model = trained(prevalence)
    X, y = faults(n, prevalence, seed=4)
    score = model.predict_proba(X)[:, 1]
    rows = []
    for t in (0.5, 0.2, 0.05, 1 / 101, 0.003, 0.001):
        missed, alarms = np.sum((score < t) & (y == 1)), np.sum((score >= t) & (y == 0))
        rows.append((t, float(cost_miss * missed + cost_alarm * alarms)))
    never = cost_miss * float(y.sum())
    return rows, never


def prior_shift():
    """Train at half and half, deploy at 0.5 percent; correct the odds by the ratio of the prevalences."""
    model = trained(0.5)
    X, y = faults(400000, 0.005, seed=5)
    p = model.predict_proba(X)[:, 1]
    odds = p / (1 - p) * (0.005 / 0.995)
    corrected = odds / (1 + odds)
    return float(p.mean()), float(corrected.mean()), float(y.mean())


if __name__ == "__main__":
    a, b, star, rows = table()
    print(f"sensitivity {a:.3f}  specificity {b:.3f}  coin-flip prevalence {star:.4f}")
    for row in rows:
        print(f"prevalence {row[0]:.4f}  formula {row[1]:.3f}  measured {row[2]:.3f}")
    rows, never = bills()
    print("never alarm", round(never))
    for t, bill in rows:
        print(f"threshold {t:.4f}  bill {bill:.0f}")
    print("mean predicted before, after, true", prior_shift())
