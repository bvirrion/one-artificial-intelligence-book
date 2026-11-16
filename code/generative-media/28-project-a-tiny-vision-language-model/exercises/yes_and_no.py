"""Exercise: the "is there" questions of the new test scenes, split by their true answer: how
often the model is right when the object is there and when it is not."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from common import FEATURES, QAS  # noqa: E402
from tiny import answer, load  # noqa: E402

if __name__ == "__main__":
    model, tok, _ = load("stage2")
    rows = [(i, q, a) for i, t in enumerate(QAS) for k, q, a in t if k == "exists"]
    said = answer(model, tok, FEATURES[[i for i, *_ in rows]], [q for _, q, _ in rows])
    for truth in ("yes", "no"):
        pairs = [(s, a) for s, (_, _, a) in zip(said, rows, strict=True) if a == truth]
        right = sum(s == a for s, a in pairs)
        print(f"true answer {truth:<4} {len(pairs):3d} questions, {right:3d} right"
              f" ({100 * right / len(pairs):.1f}%)")
