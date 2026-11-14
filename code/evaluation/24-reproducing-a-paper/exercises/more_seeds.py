"""Exercise 8: three more seeds per width (4, 5, 6; fifteen more training runs, cached, a few
minutes cold): the family's verdict with six seeds, and the verdict of each one-seed family."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grading import resample, share, verdict  # noqa: E402
from sizes import columns, curve  # noqa: E402


def judge(seeds):
    draws = [resample(lambda c: share(curve(c)), columns(m, seeds=seeds), n=1000)
             for m in ("exact", "edit")]
    return verdict(*draws)[2]


SIX = (1, 2, 3, 4, 5, 6)
exact = curve(columns("exact", seeds=SIX))
print("six seeds, exact match by width: " + " ".join(f"{y:.3f}" for y in exact))
print(f"six seeds: claim A {judge(SIX)}")
alone = {s: judge((s,)) for s in SIX}
print(f"one seed at a time: {alone}")
print({v: list(alone.values()).count(v) for v in ("reproduced", "partly", "not")})
