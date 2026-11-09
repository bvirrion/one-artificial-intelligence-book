"""Exercise 8: s13's curve trained three times as long, and a polygonal chain with one bend
through the same trained middle point."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_path import accuracy, f, mlp, train  # noqa: E402
from s13_connect import TS, bend, bezier  # noqa: E402

if __name__ == "__main__":
    model = mlp()
    a, b = train(model), train(mlp(seed=1))
    for steps in (1_000, 3_000):
        middle = bend(model, a, b, steps=steps)
        chain = [a + 2 * t * (middle - a) if t <= 0.5 else middle + (2 * t - 1) * (b - middle)
                 for t in TS]
        for name, path in (("curve", [bezier(a, middle, b, t) for t in TS]), ("chain", chain)):
            worst = max(f(model, p).item() for p in path)
            low = min(accuracy(model, p) for p in path)
            print(f"{steps:5,d} steps, {name}: highest training loss {worst:.4f}, "
                  f"lowest test accuracy {low:.3f}")
