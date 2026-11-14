from dataclasses import dataclass, field

from grading import resample, share, verdict
from sizes import SEEDS, columns, curve, scores


@dataclass
class Report:
    claim: str
    criterion: str
    results: list = field(default_factory=list)
    deviations: list = field(default_factory=list)
    verdict: list = field(default_factory=list)


def judge(**detail):
    draws = [resample(lambda c: share(curve(c)), columns(m, **detail), n=1000)
             for m in ("exact", "edit")]
    return verdict(*draws)


report = Report("the metric, not the model, makes the jump (Schaeffer et al., 2023)",
                "R1-R3 of s01, hashed there; written after a pilot of the family")
r1, r2, said = judge()
floor = [int(sum(scores("exact", 16, s, n=10_000))) for s in SEEDS]
report.results = [f"R1 exact match jumps: {r1}", f"R2 edit distance is smooth: {r2}",
                  f"R3 width 16 above zero on 10,000 sums: {min(floor) > 0} {floor}"]
report.deviations = ["models trained on sums, not prompted with two shots",
                     "edit distance in our model's one-digit tokens; decoding greedy"]
seeds = {s: judge(seeds=(s,))[2] for s in SEEDS}
report.verdict = [f"claim A: {said} (by seed alone: {seeds})",
                  f"claim B: {'reproduced' if min(floor) > 0 else 'not'}"]
for name, value in vars(report).items():
    print(f"{name:<11}" + ("\n           ".join(value) if isinstance(value, list) else value))
