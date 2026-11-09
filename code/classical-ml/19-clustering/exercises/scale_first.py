"""Exercise 2: the mixed-units table of s06, standardised before k-means."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_gallery import gallery, kmeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402


def main():
    X, truth, k = gallery()["mixed units"]
    raw = adjusted_rand_score(truth, kmeans(X, k)[1])
    Z = (X - X.mean(0)) / X.std(0)
    return round(raw, 2), round(adjusted_rand_score(truth, kmeans(Z, k)[1]), 2)


if __name__ == "__main__":
    print(main())
