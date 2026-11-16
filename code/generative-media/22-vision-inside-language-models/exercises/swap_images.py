"""Exercise 5: each test question asked about another test scene's image, a real image that
does not show what the question is about. Accuracy by kind, beside the right image's."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from common import FEATURES, accuracy, show  # noqa: E402
from lab import vlm  # noqa: E402

if __name__ == "__main__":
    model, tok, _ = vlm.vlm("stage2")
    print("right image  ", end="")
    show(accuracy(model, tok))
    print("other image  ", end="")
    show(accuracy(model, tok, FEATURES.roll(1, 0)))
