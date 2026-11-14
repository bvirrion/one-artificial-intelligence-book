"""Exercise 7: for each slice, the measured spread of the paired difference, the number of items
the slice needs to see a drop of 0.05 at Holm's first level with power 0.8, as in s11, and how many words
with the slice's property the two word lists hold."""
import sys
from pathlib import Path
from statistics import pstdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import CONSONANT_Y, model, slices  # noqa: E402
from lab import harness as h  # noqa: E402
from lab.evalstats import mde  # noqa: E402
from lab.tasks import plural, word_lists  # noqa: E402

seen, new = word_lists()
has = {"plural -y to -ies": lambda w: w[-2:] in CONSONANT_Y,
       "plural -es": lambda w: w.endswith(("s", "x", "z", "ch", "sh")),
       "plural -s": lambda w: plural(w) == w + "s",
       "echo, 3 letters": lambda w: len(w) == 3, "echo, 8 letters": lambda w: len(w) == 8}
for name, suite in slices().items():
    a = h.run(suite, model("B")).per_item()
    b = h.run(suite, model("candidate")).per_item()
    sd = pstdev(b[i] - a[i] for i in a)
    need = round((mde(sd, 1, alpha=0.05 / 7) / 0.05) ** 2)  # as s11's column, solved for n
    words = (f"words: {sum(map(has[name], seen))} seen, {sum(map(has[name], new))} new"
             if name in has else "sums of two digits: 100 in all")
    print(f"{name:<18} n {len(a):>3}  sd {sd:.3f}  needs {need:>5} items  {words}")
