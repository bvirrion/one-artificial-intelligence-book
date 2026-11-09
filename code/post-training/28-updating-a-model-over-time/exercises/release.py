"""Weekend problem: a release decision. The noise floor of each family and clause from k seeds of version 1, for k
from 2 to 5; three candidates gated at the five-seed floor; their drops, new-family scores and right replies changed."""
from itertools import combinations

from lab.behaviour import NEW_FAMILIES, clause_rates, family_scores, release_gate
from lab.sft import cached
from lab.tasks import FAMILIES

v1 = [cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2, 3, 4, 5)]
scores = [family_scores(t) for t in v1]
clauses = [{c: rate for c, (_, rate) in clause_rates(t).items()} for t in v1]
both = [s | c for s, c in zip(scores, clauses, strict=True)]
keys = list(FAMILIES) + list(clauses[0])


def floor(k):
    return {x: max(abs(a[x] - b[x]) for a, b in combinations(both[:k], 2)) for x in keys}


print(f"{'floor from':<12}" + "".join(f"{x[:7]:>8}" for x in keys))
for k in (2, 3, 4, 5):
    print(f"{f'{k} seeds':<12}" + "".join(f"{v:>8.2f}" for v in floor(k).values()))

tol = floor(5)
update = {"share": 0.2}
cands = {"A: 20 % rehearsal": cached("lab.behaviour:update_trial", seed=1, curve=True, **update),
         "B: 50 % rehearsal": cached("lab.behaviour:update_trial", seed=1, share=0.5, curve=True),
         "C: LoRA, routed": cached("lab.behaviour:update_trial", seed=1, method="lora", curve=True)}
print(f"\n{'candidate':<20}" + "".join(f"{x[:7]:>8}" for x in keys) + f"{'new':>7}{'right ch.':>11}  gate")
for name, run in cands.items():
    new = run["v2_routed"] if "routed" in name else run["v2"]
    s_new = family_scores(new) | {c: r for c, (_, r) in clause_rates(new).items()}
    report = release_gate(run["v1"], new, tol, flip_limit=1.0, parent=run["parent"])
    failed = [c[0] for c in report.checks[:-1] if not c[-1]]
    drops = "".join(f"{s_new[x] - both[0][x]:>+8.2f}" for x in keys)
    print(f"{name:<20}{drops}{s_new[NEW_FAMILIES[0]]:>7.2f}{report.checks[-1][2]:>11.2f}  "
          + ("pass" if not failed else "blocked: " + ", ".join(failed)))
