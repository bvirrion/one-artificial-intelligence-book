"""Exercise 5: the pixel probe gets worse from 1,000 to 3,000 labels; with what settings?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.probe import linear_probe  # noqa: E402
from s01_design import labelled_x, labelled_y, subset, test_x, test_y  # noqa: E402

if __name__ == "__main__":
    train, test = labelled_x.flatten(1), test_x.flatten(1)
    settings = {"400 steps, decay 1e-3 (the probe)": {}, "2,000 steps": {"steps": 2_000},
                "decay 0.1": {"weight_decay": 0.1}, "decay 1": {"weight_decay": 1.0}}
    counts = (300, 1_000, 2_000, 3_000)
    print("pixels, seed 0                     " + "".join(f"{n:8d}" for n in counts))
    for name, options in settings.items():
        scores = [linear_probe(train[subset(n, 0)], labelled_y[subset(n, 0)], test, test_y,
                               **options) for n in counts]
        print(f"{name:35s}" + "".join(f"{s:8.3f}" for s in scores))
