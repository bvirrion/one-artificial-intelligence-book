"""Exercise 7: seeded random rule bases of two premises a rule, drawn from a fixed vocabulary of
50 facts or from one that grows with the rules (a fact for every two), and the pairs of rules
that share a premise."""
import numpy as np

rng = np.random.default_rng(0)


def shared_pairs(n_rules, n_facts):
    rules = [set(rng.choice(n_facts, 2, replace=False)) for _ in range(n_rules)]
    return sum(bool(a & b) for i, a in enumerate(rules) for b in rules[i + 1:])


sizes = [20, 40, 80, 160, 320, 640]
for label, facts in [("fixed, 50 facts", lambda n: 50), ("growing, n/2 facts", lambda n: n // 2)]:
    counts = [np.mean([shared_pairs(n, facts(n)) for _ in range(5)]) for n in sizes]
    slope = np.polyfit(np.log(sizes), np.log(counts), 1)[0]
    print(f"{label}: pairs per rule {' '.join(f'{c / n:6.1f}' for n, c in zip(sizes, counts, strict=True))}"
          f"; pairs grow as rules^{slope:.2f}")
print(f"rules: {sizes}")
