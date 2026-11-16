"""Exercise 8: the two-stage detector of s14 with each sample point moved to the centre of its
feature cell (the rounding of RoI pooling) instead of sampled bilinearly."""
from pathlib import Path

import _load  # noqa: F401

text = (Path(__file__).resolve().parents[1] / "steps" / "s14_two_stage.py").read_text(encoding="utf8")
line = "        y = b[:, 1, None] + t * (b[:, 3] - b[:, 1])[:, None]\n"
assert text.count(line) == 1
text = text.replace(line, line + "        x, y = (x // 4 + 0.5) * 4, (y // 4 + 0.5) * 4   # the centre of the cell\n")
exec(compile(text, "s14_rounded", "exec"), {"__name__": "__main__"})
