"""Mixtures of 1 to 16 Gaussians on the ring: test log-likelihood, the BIC score of scikit-learn
(lower is better), and the modes their samples cover."""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.toy2d import modes_covered  # noqa: E402
from s01_points import RING, points  # noqa: E402
from s07_gmm import fit_gmm, gmm_samples  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # a near-singular k = 16 fit
train, test = points()
print(" k  test ll       BIC  modes  quality")
for k in (1, 2, 4, 6, 7, 8, 9, 10, 12, 16):
    g = fit_gmm(train, k)
    c = modes_covered(gmm_samples(g, 2000), RING)
    print(f"{k:2d}  {g.score(test.numpy()):7.3f}  {g.bic(train.numpy()):8.1f}  {c['modes']:5d}"
          f"  {c['quality']:7.3f}")
