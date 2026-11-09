from s07_logistic import boost_logistic, pseudo_residuals
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
Xa, _, ya, _ = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
_, _, losses = boost_logistic(Xa, ya, 30, residuals=lambda y, F: -pseudo_residuals(y, F))  # the gradient, not minus it
print("training log-loss, rounds 1 to 30, every fifth:", [round(v, 3) for v in losses[::5]])
print(f"rising every round: {all(b > a for a, b in zip(losses, losses[1:], strict=False))}")
