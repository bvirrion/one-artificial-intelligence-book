"""Exercise 4: 40 patients, 10 scans each, one label per patient, and no signal at all except a fingerprint."""
import common  # noqa: F401
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score


def clinic(seed=0, patients=40, scans=10, columns=6):
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(patients), scans)
    fingerprint = rng.normal(size=(patients, columns))
    label = rng.integers(0, 2, patients)
    return fingerprint[who] + 0.3 * rng.normal(size=(patients * scans, columns)), label[who], who


def main():
    X, y, who = clinic()
    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
    plain = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    grouped = cross_val_score(model, X, y, cv=GroupKFold(5), groups=who).mean()
    return float(plain), float(grouped)


if __name__ == "__main__":
    print("random folds {:.3f}  patient folds {:.3f}".format(*main()))
