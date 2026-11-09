import numpy as np
from s03_bagging import bag
from s06_oob import oob_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score


def sensors(batches, rows=50, seed=0):
    """Generated: each batch has its own offset in every column and its own share of faults, planted."""
    rng = np.random.default_rng(seed)
    signature = rng.normal(0, 1.0, (batches, 8))
    rate = rng.uniform(0.1, 0.9, batches)
    group = np.repeat(np.arange(batches), rows)
    X = signature[group] + rng.normal(0, 0.5, (batches * rows, 8))
    weak = X[:, 0] - signature[group, 0]  # the only column with a real, small link to the fault
    y = (rng.random(batches * rows) < np.clip(rate[group] + 0.15 * weak, 0, 1)).astype(int)
    return X, y, group


if __name__ == "__main__":
    X, y, group = sensors(40)
    fitted, drawn = bag(X, y, 100, max_features=3)
    print(f"out-of-bag            {oob_score(fitted, drawn, X, y)[0]:.3f}")
    forest = RandomForestClassifier(n_estimators=100, max_features=3, random_state=0)
    print(f"5-fold by batch       {cross_val_score(forest, X, y, cv=GroupKFold(5), groups=group).mean():.3f}")
    Xn, yn, _ = sensors(40, seed=1)  # forty new batches
    print(f"forty new batches     {np.mean((np.mean([t.predict(Xn) for t in fitted], axis=0) > 0.5) == yn):.3f}")
    print(f"majority on new rows  {max(yn.mean(), 1 - yn.mean()):.3f}")
