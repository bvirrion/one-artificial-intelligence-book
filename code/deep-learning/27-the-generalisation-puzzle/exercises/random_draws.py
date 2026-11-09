"""Exercise 2: the test accuracy of the all-random run, over five draws of the labels."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.runcache import atomic_json, cache_dir, fingerprint  # noqa: E402
from s01_fit import accuracy, corrupt, fit, mlp, test_x, test_y, y  # noqa: E402

STEPS = Path(__file__).resolve().parents[1] / "steps"


def draw(seed):
    """Epochs to fit, and the test accuracy, for labels all redrawn with this seed."""
    key = fingerprint(Path(__file__), STEPS / "s01_fit.py", seed)
    path = cache_dir() / f"dl27-exercise-{key}.json"
    if not path.exists():
        model = mlp()
        history = fit(model, corrupt(y, 1.0, seed=seed))
        predicted = model(test_x).argmax(1)
        shares = [(predicted == c).float().mean().item() for c in range(10)]
        atomic_json({"epochs": len(history), "test": accuracy(model, test_x, test_y),
                     "shares": shares}, path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    print("labels seed   epochs   test accuracy   largest share of one predicted class")
    for seed in (1, 2, 3, 4, 5):
        r = draw(seed)
        print(f"{seed:11d}{r['epochs']:9d}{r['test']:16.3f}{max(r['shares']):23.3f}")
    print("test classes:", sorted({int((test_y == c).sum()) for c in range(10)}), "images each")
