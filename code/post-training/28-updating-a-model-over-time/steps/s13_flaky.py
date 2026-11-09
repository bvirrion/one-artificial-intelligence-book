from itertools import combinations

from lab.behaviour import clause_rates, family_scores, release_gate
from lab.sft import cached
from lab.tasks import FAMILIES

v1 = [cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2, 3, 4, 5)]
tight = {"family": 0.02, "clause": 0.02}
print("v1, seed 1 against the same recipe on seeds 2-5, tolerance 0.02:")
for s, other in enumerate(v1[1:], start=2):
    report = release_gate(v1[0], other, tight)
    failed = ", ".join(c[0] for c in report.checks if not c[-1])
    print(f"  seed {s}: {'pass' if report.passed else 'blocked'}; failed: {failed or 'none'}")

scores = [family_scores(t) for t in v1]
clauses = [{c: rate for c, (_, rate) in clause_rates(t).items()} for t in v1]
floor = {f: max(abs(a[f] - b[f]) for a, b in combinations(scores, 2)) for f in FAMILIES}
floor |= {c: max(abs(a[c] - b[c]) for a, b in combinations(clauses, 2)) for c in clauses[0]}
print("largest seed-to-seed difference, five seeds of v1:")
print("  " + " ".join(f"{k} {v:.2f}" for k, v in floor.items()))
right = []
for a, b in combinations(v1, 2):
    report = release_gate(a, b, {}, flip_limit=1.0)
    right.append(report.checks[-1][2])
print(f"  right replies changed between two seeds: {min(right):.2f} to {max(right):.2f}")

print("the gate with each tolerance at that floor:")
for label, kw in (("v2, 20 % rehearsal", {"share": 0.2}),
                  ("v2, 50 % rehearsal", {"share": 0.5})):
    run = cached("lab.behaviour:update_trial", seed=1, curve=True, **kw)
    report = release_gate(run["v1"], run["v2"], floor, parent=run["parent"])
    failed = ", ".join(c[0] for c in report.checks if not c[-1])
    print(f"  {label}: {'pass' if report.passed else 'blocked'}; failed: {failed or 'none'}")
