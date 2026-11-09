"""Exercise 5: version 2 trained from a sibling of the released checkpoint (version 1 retrained with seed 2), gated
against the released version 1 (seed 1) at the seed-to-seed floor."""
from itertools import combinations

from lab.behaviour import clause_rates, family_scores, release_gate
from lab.sft import cached
from lab.tasks import FAMILIES

v1 = [cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2, 3, 4, 5)]
scores = [family_scores(t) for t in v1]
clauses = [{c: rate for c, (_, rate) in clause_rates(t).items()} for t in v1]
floor = {f: max(abs(a[f] - b[f]) for a, b in combinations(scores, 2)) for f in FAMILIES}
floor |= {c: max(abs(a[c] - b[c]) for a, b in combinations(clauses, 2)) for c in clauses[0]}
run = cached("lab.behaviour:update_trial", seed=1, share=0.5, curve=True, v1_seed=2)
for label, parent in (("without the parent check", None), ("with the parent check", run["parent"])):
    report = release_gate(v1[0], run["v2"], floor, parent=parent)
    print(f"{label}: {'pass' if report.passed else 'blocked'};",
          "failed:", ", ".join(c[0] for c in report.checks if not c[-1]) or "none")
right = cached("lab.behaviour:update_trial", seed=1, share=0.5, curve=True)["v2"]
print(f"old families: released v1 {scores[0]['old']:.2f}, v2 from the sibling {family_scores(run['v2'])['old']:.2f}, "
      f"v2 from the right parent {family_scores(right)['old']:.2f}")
