"""Exercise 3: AdaBoost with stumps on the breast cancer table."""
import numpy as np
from s02_by_hand import adaboost, score
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def main():
    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, 2 * y - 1, test_size=0.4, random_state=0, stratify=y)
    rules, alphas, _ = adaboost(Xa, ya, 300)
    return [(t, float(np.mean(np.sign(score(rules[:t], alphas[:t], Xa)) == ya)),
             float(np.mean(np.sign(score(rules[:t], alphas[:t], Xb)) == yb))) for t in (1, 10, 50, 100, 300)]


if __name__ == "__main__":
    for row in main():
        print(row)
