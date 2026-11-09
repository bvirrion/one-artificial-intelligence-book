"""Weekend problem: the sample-wise curve of the exact case. The number of features k is
fixed and the number of training digits n grows; test error and test loss at each n, for
the minimum-norm fit and for a ridge of 0.1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_exact import ONE_HOT, digits, features, fit  # noqa: E402

NS = (50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 800, 1_000, 1_400)
for k in (200, 300, 400):
    print(f"k = {k} features:   n   test error   test loss   with ridge 0.1: error   loss")
    for n in NS:
        x, y, test_x, test_y = digits(n)
        cells = []
        for ridge in (0.0, 0.1):
            test = features(test_x, k) @ fit(features(x, k), y, ridge)
            loss = 0.5 * ((test - ONE_HOT[test_y]) ** 2).sum(1).mean().item()
            cells.append(f"{test.argmax(1).ne(test_y).double().mean().item():.3f}{loss:12.3f}")
        print(f"{n:24,d}{cells[0]:>25}{cells[1]:>29}")
