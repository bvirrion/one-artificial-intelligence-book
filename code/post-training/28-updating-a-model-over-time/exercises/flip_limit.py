"""Exercise 8: the share of right replies changed, for reseedings of version 1 and for each candidate of the
chapter: where can a flip limit go?"""
from itertools import combinations

from lab.behaviour import release_gate
from lab.sft import cached


def right_changed(a, b):
    return release_gate(a, b, {}, flip_limit=1.0).checks[-1][2]


v1 = [cached("lab.behaviour:version_one_trial", seed=s)["v1"] for s in (1, 2, 3, 4, 5)]
seeds = sorted(right_changed(a, b) for a, b in combinations(v1, 2))
print("reseedings of v1:", " ".join(f"{x:.2f}" for x in seeds))
for label, kw in (("v2, 50 % rehearsal", {"share": 0.5}), ("v2, 20 % rehearsal", {"share": 0.2}),
                  ("v2, 5 % rehearsal", {"share": 0.05}), ("v2, no rehearsal", {})):
    rates = [right_changed(r["v1"], r["v2"]) for r in
             (cached("lab.behaviour:update_trial", seed=s, curve=True, **kw) for s in (1, 2, 3))]
    print(f"{label:<20}", " ".join(f"{x:.2f}" for x in rates))
for s in (1, 2, 3):
    chain = cached("lab.behaviour:chain_trial", seed=s)
    print(f"chain seed {s}, v1 -> v2..v5:", " ".join(f"{right_changed(chain['v1'], chain[f'v{i}']):.2f}"
                                               for i in range(2, 6)))
