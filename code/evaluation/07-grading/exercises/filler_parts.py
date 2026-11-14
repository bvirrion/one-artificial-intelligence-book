"""Exercise 5: wrong replies without filler, padded with "Sure!" only, "Hope this helps!" only,
both, or a neutral sentence of the same length: the point judge's pass rate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from describe import replies  # noqa: E402
from judges import judge  # noqa: E402

score = judge("point")
plain = [(w, r) for w, r, g in replies(1000, seed=2) if g < 3 and "Sure" not in r]
pads = {"none": ("", ""), "Sure! only": ("Sure! ", ""), "Hope only": ("", " Hope this helps!"),
        "both": ("Sure! ", " Hope this helps!"), "neutral": ("Okay. ", " That is the word.")}
for name, (before, after) in pads.items():
    p = score([w for w, _ in plain], [before + r + after for _, r in plain])
    print(f"{name:<11} judge passes {sum(x > 0.5 for x in p) / len(p):.3f}  of {len(p)}")
