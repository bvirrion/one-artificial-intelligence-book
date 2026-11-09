"""Exercise 4: precision from sensitivity, specificity and prevalence."""
import common  # noqa: F401
from s01_always_no import faults


def precision_formula(sensitivity, specificity, prevalence):
    return prevalence * sensitivity / (prevalence * sensitivity + (1 - prevalence) * (1 - specificity))


def rule(X):
    return X[:, 0] + 0.75 * X[:, 1] > 2.0


def rates(n=400000, seed=1):
    X, y = faults(n, 0.5, seed)
    guess = rule(X)
    return float(guess[y == 1].mean()), float(1 - guess[y == 0].mean())


def main():
    sensitivity, specificity = rates()
    rows = []
    for prevalence in (0.5, 0.2, 0.05, 0.01, 0.005):
        X, y = faults(400000, prevalence, seed=2)
        guess = rule(X)
        rows.append((prevalence, precision_formula(sensitivity, specificity, prevalence), float(y[guess].mean())))
    return sensitivity, specificity, rows


if __name__ == "__main__":
    a, b, rows = main()
    print(f"sensitivity {a:.3f}  specificity {b:.3f}")
    for row in rows:
        print(f"prevalence {row[0]:.3f}  formula {row[1]:.3f}  measured {row[2]:.3f}")
