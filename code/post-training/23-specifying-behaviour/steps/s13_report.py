import math

from lab.sft import cached
from lab.spec import Spec, find_conflicts, spec_items


def wilson(rate, n, z=1.96):  # a 95 % interval for a share
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


spec, bar = Spec(), 0.90
r = cached("lab.spec:spec_trial", seed=1)
print("HOUSE STYLE: test report (SMALL assistant + 2000 spec examples, seed 1; bar 0.90 on "
      "held-out prompts)")
for c in sorted(spec.clauses, key=lambda c: c.priority):
    n, rate = r["new_words"][c.id]
    lo, hi = wilson(rate, n)
    worst = min(r[t][c.id][1] for t in ("new_words", "trigger", "wording"))
    print(f"{c.id} p{c.priority}  {rate:.2f} [{lo:.2f}, {hi:.2f}] on {n:>3}  worst paraphrase "
          f"{worst:.2f}"
          f"  {'pass' if lo >= bar else 'FAIL'}  {c.text}")
found = find_conflicts(spec, spec_items(600, seed=1, excited=0.5))
for (a, b), its in found.items():
    print(f"conflict {a}/{b} on {len(its)} of 600 prompts: {b} holds; on 300 such prompts it "
          "holds"
          f" {r['conflict'][b][1]:.2f}, written in lower case "
          f"{r['conflict_case']['lower']:.2f}")
print(f"every clause at once, held-out words: {r['new_words']['all'][1]:.2f}")
