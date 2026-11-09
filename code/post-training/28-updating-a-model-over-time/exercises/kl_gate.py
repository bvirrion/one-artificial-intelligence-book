"""Exercise 6: the KL anchor's updates gated against version 1 at the seed-to-seed floor, by beta."""
from itertools import combinations

from lab.behaviour import clause_rates, family_scores, release_gate
from lab.sft import cached
from lab.tasks import FAMILIES

v1 = [cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2, 3, 4, 5)]
scores = [family_scores(t) for t in v1]
clauses = [{c: rate for c, (_, rate) in clause_rates(t).items()} for t in v1]
floor = {f: max(abs(a[f] - b[f]) for a, b in combinations(scores, 2)) for f in FAMILIES}
floor |= {c: max(abs(a[c] - b[c]) for a, b in combinations(clauses, 2)) for c in clauses[0]}
for beta in (0.3, 1.0, 3.0):
    for s in (1, 2, 3):
        run = cached("lab.behaviour:update_trial", seed=s, beta=beta, curve=True)
        report = release_gate(run["v1"], run["v2"], floor, flip_limit=0.25, parent=run["parent"])
        failed = ", ".join(f"{c[0]} {c[2] - c[1]:+.2f}" for c in report.checks if not c[-1]) or "none"
        print(f"beta {beta}, seed {s}: new {family_scores(run['v2'])['last_letter']:.2f}, "
              f"right changed {report.checks[-1][2]:.2f}, {'pass' if report.passed else 'blocked'}; failed: {failed}")
