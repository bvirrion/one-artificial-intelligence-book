"""Weekend problem, question 4: the probed tokens most often followed by a digit."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from probe_data import POSITIONS, labels, windows  # noqa: E402

w = windows()
y = labels(w, "next is a digit")
pieces = [w["piece"][t] if t < 512 else "<special>" for t in w["ids"][:, POSITIONS].reshape(-1).tolist()]
before = Counter(p for p, label in zip(pieces, y.tolist(), strict=True) if label)
seen = Counter(pieces)
print(f"rows followed by a digit: {int(y.sum())} of {len(y)}")
print("token        followed by a digit   rows   share")
for piece, n in before.most_common(10):
    print(f"{piece!r:<12} {n:19d}   {seen[piece]:4d}   {n / seen[piece]:.2f}")
