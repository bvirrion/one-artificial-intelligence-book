"""Exercise 6: the probe's weight decay chosen on test images, then scored on new images."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.probe import linear_probe  # noqa: E402
from s01_design import SEEDS, labelled_y, subset, test_y  # noqa: E402
from s01_views import textures  # noqa: E402
from s02_simsiam import networks  # noqa: E402
from s04_train import codes  # noqa: E402
from s05_noncontrastive import VICREG, vicreg  # noqa: E402

DECAYS = (1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0)

if __name__ == "__main__":
    fresh_x, fresh_y = textures(3_000, seed=4)  # images nobody has looked at
    for size in (3_000, 300):
        print(f"chosen on {size} test images: seed, decay, score there, on new images, default")
        gaps = []
        for seed in SEEDS:
            (train, test), pick = vicreg(30, seed), subset(30, seed)
            new = codes(networks(**VICREG, seed=seed)[0], fresh_x)

            def score(decay, x, y, pick=pick, train=train):
                return linear_probe(train[pick], labelled_y[pick], x, y, weight_decay=decay)

            scores = {d: score(d, test[:size], test_y[:size]) for d in DECAYS}
            best = max(scores, key=scores.get)
            chosen = score(best, new, fresh_y)
            gaps.append(scores[best] - chosen)
            print(f"  {seed}   {best:5g}   {scores[best]:.3f}   {chosen:.3f}   "
                  f"{score(1e-3, new, fresh_y):.3f}")
        print(f"  the chosen score falls by {sum(gaps) / len(gaps):.3f} on new images, on average")
