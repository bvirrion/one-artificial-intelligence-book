"""Exercise 4: COPIER trained with a copy in half the windows instead of all of them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from copier import copier  # noqa: E402

for share in (1.0, 0.5):
    _, history = copier(layers=2, steps=4000, share=share)
    print(f"share {share}: step " + " ".join(f"{s:5d}" for s, _, _ in history[::5]))
    print("  first copy     " + " ".join(f"{f:5.2f}" for _, f, _ in history[::5]))
    print("  second copy    " + " ".join(f"{c:5.2f}" for _, _, c in history[::5]))
