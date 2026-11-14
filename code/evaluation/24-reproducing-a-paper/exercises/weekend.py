"""Weekend problem: every verdict of the chapter in one table, claim by claim and detail by
detail, with the detail each verdict hinges on."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grading import resample, share, verdict  # noqa: E402
from sizes import SEEDS, columns, curve, scores  # noqa: E402


def judge(threshold=0.5, unit=1, **detail):
    draws = [resample(lambda c: share(curve(c)), columns(m, **u, **detail), n=1000)
             for m, u in (("exact", {}), ("edit", {"unit": unit}))]
    return verdict(*draws, threshold)[2]


rows = {"registered": judge(), "3-digit tokens": judge(unit=3),
        "sampled": judge(decoding="sample"), "threshold 0.4": judge(0.4),
        "3-digit tokens and threshold 0.4": judge(0.4, 3)}
rows |= {f"seed {s}": judge(seeds=(s,)) for s in SEEDS}
for name, said in rows.items():
    print(f"claim A, {name:<34}{said}")
floor = {n: [int(sum(scores("exact", 16, s, n=n))) for s in SEEDS] for n in (400, 10_000)}
print(f"claim B: right at width 16 on 400 sums {floor[400]}, on 10,000 {floor[10_000]}")
hinge = [name for name, said in rows.items() if said != rows["registered"]]
print(f"claim A changes from '{rows['registered']}' under: {', '.join(hinge)}")
