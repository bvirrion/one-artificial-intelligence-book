"""Weekend problem: packing a window. Items of context with sizes and values, a budget; the greedy rule by value
per token against exhaustive search on small cases, the fractional bound, and greedy plus the best single item."""
import random
from itertools import combinations


def greedy(items, budget):
    """Take items by value per token, highest first, skipping any that no longer fits."""
    chosen, used = [], 0
    for i in sorted(range(len(items)), key=lambda i: -items[i][1] / items[i][0]):
        if used + items[i][0] <= budget:
            chosen.append(i)
            used += items[i][0]
    return chosen


def fractional(items, budget):
    """The best value if items could be cut: greedy, and a fraction of the first item that does not fit."""
    value, room = 0.0, budget
    for size, v in sorted(items, key=lambda x: -x[1] / x[0]):
        take = min(1.0, room / size)
        value, room = value + take * v, room - take * size
        if room <= 0:
            break
    return value


def best(items, budget):
    """Exhaustive search over every subset."""
    n, top = len(items), 0.0
    for k in range(n + 1):
        for c in combinations(range(n), k):
            if sum(items[i][0] for i in c) <= budget:
                top = max(top, sum(items[i][1] for i in c))
    return top


def value(items, chosen):
    return sum(items[i][1] for i in chosen)


def case(rng, n=14):
    """n items: sizes like a session's turns (30 to 600 tokens), values a need probability times a decay."""
    return [(rng.randint(30, 600), round(rng.random() * 0.97 ** rng.randint(0, 39), 4)) for _ in range(n)]


def main():
    rng = random.Random(3)
    items = case(rng, 6)
    print("Part I: a case of six items (size, value):", items, "budget 900")
    g = greedy(items, 900)
    print(f"  greedy takes {sorted(g)}, value {value(items, g):.4f}; best {best(items, 900):.4f}; "
          f"fractional bound {fractional(items, 900):.4f}")
    ratios, half = [], []
    for _ in range(200):
        items = case(rng)
        budget = sum(s for s, _ in items) // 3
        opt, g = best(items, budget), value(items, greedy(items, budget))
        single = max((v for s, v in items if s <= budget), default=0.0)
        ratios.append(g / opt)
        half.append(max(g, single) / opt)
        assert opt <= fractional(items, budget) + 1e-9
    print(f"Part II: 200 cases of 14 items: greedy / best: mean {sum(ratios) / 200:.4f}, worst {min(ratios):.4f}, "
          f"optimal in {sum(r > 1 - 1e-9 for r in ratios)}")
    print(f"  max(greedy, best single item) / best: worst {min(half):.4f}")
    bad = [(10, 1.0), (1000, 99.0)]
    print(f"Part III: items {bad}, budget 1000: greedy {value(bad, greedy(bad, 1000))}, best {best(bad, 1000)}")
    oldest = [(s, v) for s, v in sorted(case(random.Random(9), 14), key=lambda x: x[1])]
    budget = sum(s for s, _ in oldest) // 3
    keep, used = [], 0
    for i in reversed(range(len(oldest))):  # drop-oldest keeps the newest (highest value here) while they fit
        if used + oldest[i][0] > budget:
            break
        keep.append(i)
        used += oldest[i][0]
    print(f"Part IV: drop-oldest {value(oldest, keep):.4f}, greedy {value(oldest, greedy(oldest, budget)):.4f}, "
          f"best {best(oldest, budget):.4f}")


if __name__ == "__main__":
    main()
