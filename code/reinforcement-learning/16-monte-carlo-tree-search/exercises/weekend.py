"""Weekend problem: tuning the budget of a search. Every number the problem asks for, from its stated inputs."""
import math


def indices(children):
    n = sum(v for _, v in children.values())
    return n, {m: t / v + math.sqrt(2 * math.log(n) / v) for m, (t, v) in children.items()}


print("Part I: three iterations by hand")
children = {"a": [3.0, 5], "b": [1.0, 2], "c": [0.5, 1]}
for result in (0.0, 1.0, 0.5):
    n, idx = indices(children)
    pick = max(idx, key=idx.get)
    print(f"  n = {n}: " + ", ".join(f"{m} {i:.3f}" for m, i in idx.items()) + f"; picks {pick}, result {result}")
    children[pick][0] += result
    children[pick][1] += 1
print("  after: " + ", ".join(f"{m} {t}/{v}" for m, (t, v) in children.items()))
print("Part II: the balance of the indices, against the run of s05 (1000 iterations)")
n, best_mean, best_visits = 1000, 0.4448, 290
width = math.sqrt(2 * math.log(n) / best_visits)
print(f"  ln 1000 = {math.log(n):.3f}; the best child's width sqrt(2 ln n / 290) = {width:.3f}")
for move, mean, seen in ((1, 0.3464, 140), (3, 0.3359, 131), (5, 0.2560, 84), (7, 0.2372, 78)):
    gap = best_mean - mean
    predicted = 2 * math.log(n) / (gap + width) ** 2
    print(f"  move {move}: gap {gap:.3f}; predicted {predicted:.0f} visits, seen {seen}; "
          f"2 ln n / gap^2 = {2 * math.log(n) / gap ** 2:.0f}; 8 ln n / gap^2 + 1 + pi^2 / 3 = "
          f"{8 * math.log(n) / gap ** 2 + 1 + math.pi ** 2 / 3:.0f}")
print("Part III: budgets")
for per_second in (7938, 2666):
    print(f"  {per_second} playouts a second: 1000 iterations take about {1000 / per_second:.2f} s, "
          f"a second buys about {per_second} iterations")
for n in (1000, 10_000, 100_000):
    print(f"  at n = {n}: 2 ln n = {2 * math.log(n):.1f}, a child of gap 0.1 gets about {2 * math.log(n) / 0.01:.0f} "
          f"visits, a share of {2 * math.log(n) / 0.01 / n:.3f}")
