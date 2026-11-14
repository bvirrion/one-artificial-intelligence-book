"""Exercise 6: the paper's third prediction on our replies: exact match on sums whose answer
has four digits against five, at each width, and what independent digits would predict."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sizes import SEEDS, WIDTHS, scores, tasks  # noqa: E402

lengths = [len(t.answer) for t in tasks()]
print(f"sums with a 4-digit answer: {lengths.count(4)}, with 5: {lengths.count(5)}")
for d in WIDTHS:
    row = []
    for length in (4, 5):
        keep = [i for i, n in enumerate(lengths) if n == length]
        exact = [scores("exact", d, s) for s in SEEDS]
        digits = [scores("digits", d, s) for s in SEEDS]
        e = sum(run[i] for run in exact for i in keep) / (3 * len(keep))
        p = sum(run[i] for run in digits for i in keep) / (3 * len(keep))
        row.append(f"L={length}: exact {e:.3f}, p^L {p ** length:.3f}")
    print(f"width {d:2}  " + "   ".join(row))
