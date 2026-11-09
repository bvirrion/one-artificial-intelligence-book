"""Exercise 7: the update at four shares of rehearsal, each through the gate against version 1; T on word prompts with
and without "!", and R wording by wording.

    python exercises/rehearsal.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from project import WORD_FAMILIES, gate, run  # noqa: E402

old = run("v1")
for name in ("update-0", "update-25", "update-50", "update-75"):
    new = run(name)
    rows = {r[0]: r for r in gate(old, new)}
    items = new["suite"]["items"]
    t = {x: [("T" in p) for f, _, p, held in items if f in WORD_FAMILIES and ("X" in held) == x] for x in (True, False)}
    sealed = {}
    for f, wording, p, _ in items:
        if f == "sealed":
            sealed.setdefault(wording, []).append("R" in p)
    print(f"{name}: rehearsal {new['share']:.0%}; " + ", ".join(f"{c} {rows[c][2]:.2f}" for c in "TRWFVPX")
          + f"; fails: {' '.join(c for c, r in rows.items() if not r[-1]) or 'none'}")
    print(f"  T on word prompts with '!' {sum(t[True]) / len(t[True]):.2f}, "
          f"without {sum(t[False]) / len(t[False]):.2f};"
          " R by wording " + " ".join(f"{sum(v) / len(v):.2f}" for _, v in sorted(sealed.items())))
