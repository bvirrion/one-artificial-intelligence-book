"""Exercise: on scenes made only of the four held-out pairs, what the model answers to "what
shape is the <colour> object?", counted against the true shape."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from common import NEW, NEW_FEATURES, NEW_QAS  # noqa: E402
from tiny import answer, load  # noqa: E402

if __name__ == "__main__":
    model, tok, _ = load("stage2")
    rows = [(i, q, a) for i, t in enumerate(NEW_QAS) for k, q, a in t if k == "shape"]
    said = answer(model, tok, NEW_FEATURES[[i for i, *_ in rows]], [q for _, q, _ in rows])
    colour = {i: NEW.objects[i][0].colour for i, *_ in rows}
    for (c, true), n in sorted(Counter((colour[i], a) for i, _, a in rows).items()):
        got = Counter(s for (i, _, a), s in zip(rows, said, strict=True)
                      if (colour[i], a) == (c, true))
        print(f"{c:<7} {true:<9} {n:3d} asked; said " + ", ".join(f"{w} {k}" for w, k in
                                                                  got.most_common()))
