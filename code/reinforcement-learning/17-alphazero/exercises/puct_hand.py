"""Exercise 1: PUCT by hand. A root visited 20 times; three children with priors, visits and mean values."""
import math

C = 1.5
children = {"a": [0.60, 12, 0.10], "b": [0.30, 6, 0.30], "c": [0.10, 1, -0.50]}


def scores(n):
    return {k: q + C * p * math.sqrt(n) / (1 + visits) for k, (p, visits, q) in children.items()}


n = 20
for name, (p, visits, q) in children.items():
    u = C * p * math.sqrt(n) / (1 + visits)
    print(f"{name}: Q {q:+.2f} + U = 1.5 x {p:.2f} x sqrt({n}) / (1 + {visits}) = {u:.3f}; score {q + u:+.3f}")
chosen = []
for _ in range(10):  # each simulation returns the child's own mean, so only visits change
    s = scores(n)
    pick = max(s, key=s.get)
    chosen.append(pick)
    children[pick][1] += 1
    n += 1
print("the next ten selections, if every value returned equals the child's mean:", " ".join(chosen))
print("visits after them:", {k: v[1] for k, v in children.items()})
