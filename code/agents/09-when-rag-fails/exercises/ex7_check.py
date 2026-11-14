"""Exercise 7: abstain when the citation check fails instead of when the margin is low, on
s09's 400 answerable and 400 unanswerable questions; and both together."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from cases import supports  # noqa: E402

with redirect_stdout(io.StringIO()):
    s09 = runpy.run_path(str(STEPS / "s09_abstain.py"), run_name="exercise")
batch, replies, margin, right = s09["batch"], s09["replies"], s09["margin"], s09["right"]
checked = np.array([supports(texts[r.cited - 1] if r.cited and 0 < r.cited <= len(texts)
                             else "", f.question(), r.text)
                    for r, (f, texts) in zip(replies, batch, strict=True)])
for name, keep in (("no rule", np.ones(len(batch), bool)), ("margin >= 2", margin >= 2),
                   ("check passes", checked), ("both", checked & (margin >= 2))):
    print(f"{name:12}: answered {keep.mean():.3f}, right when answered "
          f"{right[keep].mean():.3f}, unanswerable answered {keep[400:].mean():.3f}")
