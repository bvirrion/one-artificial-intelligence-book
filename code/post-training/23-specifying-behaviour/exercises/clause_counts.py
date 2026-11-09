"""Exercise 5 and the weekend problem: how many training examples hold each clause, for the data of s07
(seed 1, drawn as spec_trial draws it)."""
from lab.spec import Spec, spec_items

spec = Spec()
print(f"{'examples':>8} {'share !':>8}" + "".join(f"{c.id:>6}" for c in spec.clauses))
for n, excited in ((100, 0.2), (300, 0.2), (1000, 0.2), (2000, 0.2), (3000, 0.2), (2000, 0.05)):
    held = [{c.id for c in spec.resolve(it)} for it in spec_items(2 * n, 100 + 1, excited=excited)[:n]]
    print(f"{n:>8} {excited:>8.2f}" + "".join(f"{sum(c.id in h for h in held):>6}" for c in spec.clauses))
