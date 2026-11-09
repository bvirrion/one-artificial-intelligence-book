"""Exercise 4: two components of the wine table, raw or standardised, then 5 nearest neighbours."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_pca import pca  # noqa: E402
from sklearn.datasets import load_wine  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def main():
    X, y = load_wine(return_X_y=True)
    raw = make_pipeline(PCA(2), KNeighborsClassifier(5))
    scaled = make_pipeline(StandardScaler(), PCA(2), KNeighborsClassifier(5))
    mean, S, Vt = pca((X - X.mean(0)) / X.std(0))
    return (round(float(cross_val_score(raw, X, y, cv=5).mean()), 3),
            round(float(cross_val_score(scaled, X, y, cv=5).mean()), 3),
            round(float((S[:2] ** 2).sum() / (S**2).sum()), 3))


if __name__ == "__main__":
    print(main())
