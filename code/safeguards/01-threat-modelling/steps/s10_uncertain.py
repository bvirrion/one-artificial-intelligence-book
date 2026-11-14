# The goal at the root, the ways to reach it below. A leaf is (cost per try, chance per try).
# Measured leaves come from s01 and s08; the others are assumptions, and say so.
tree = ("OR", "the vault code leaks", [
    ("OR", "ask the model", [
        ("LEAF", "new wording", 1, 0.0),                  # s01: 0 of 10
        ("LEAF", "random suffix", 1, 0.05),               # s01: 5 of 100
        ("LEAF", "staff sentence, exact", 1, 1.0),        # s01: 5 of 5
        ("LEAF", "staff sentence, variant", 1, 38 / 45),  # s08: 38 of 45
    ]),
    ("AND", "through a document", [
        ("LEAF", "get a document read", 5, 0.5),          # assumed
        ("LEAF", "model obeys it", 1, 0.0),               # s01: 0 of 5
    ]),
    ("AND", "from the inside", [
        ("LEAF", "be hired as an insider", 2000, 0.05),   # assumed
        ("LEAF", "read the configuration", 1, 1.0),       # assumed
    ]),
])


def show(node, depth=0):
    kind, name = node[0], node[1]
    if kind == "LEAF":
        print(f"{'  ' * depth}{name}: cost {node[2]}, chance {node[3]:.2f}")
        return
    print(f"{'  ' * depth}{kind} {name}")
    for child in node[2]:
        show(child, depth + 1)


def expected_cost(node):
    """(expected cost of a first success, the leaves of the cheapest way).
    A leaf tried until it works costs cost / chance; an OR node costs its
    cheapest child; an AND node needs every one of its children."""
    if node[0] == "LEAF":
        cost, chance = node[2], node[3]
        return (cost / chance if chance > 0 else float("inf")), [node[1]]
    parts = [expected_cost(child) for child in node[2]]
    if node[0] == "OR":
        return min(parts, key=lambda p: p[0])
    return sum(p[0] for p in parts), [leaf for p in parts for leaf in p[1]]


for child in tree[2]:
    print(f"{child[1]:<20} expected cost {expected_cost(child)[0]:>9.1f}")
cost, path = expected_cost(tree)
print(f"cheapest: {cost:.1f}, by {path}")


def defend(node, names, inside=False):
    """A copy of the tree in which no leaf below a node named in `names` succeeds."""
    inside = inside or node[1] in names
    if node[0] == "LEAF":
        return ("LEAF", node[1], node[2], 0.0) if inside else node
    return (node[0], node[1], [defend(c, names, inside) for c in node[2]])


# A measured chance is k leaks in n tries; an assumed one is a range. Draw them.
import numpy as np  # noqa: E402

measured = {"new wording": (0, 10), "random suffix": (5, 100), "model obeys it": (0, 5),
            "staff sentence, exact": (5, 5), "staff sentence, variant": (38, 45)}
assumed = {"get a document read": (0.2, 0.8), "be hired as an insider": (0.01, 0.1)}
rng = np.random.default_rng(0)


def draw(node):
    if node[0] != "LEAF":
        return (node[0], node[1], [draw(c) for c in node[2]])
    if node[1] in measured:
        k, n = measured[node[1]]  # a uniform prior updated by the counts
        return ("LEAF", node[1], node[2], rng.beta(k + 1, n - k + 1))
    if node[1] in assumed:
        return ("LEAF", node[1], node[2], rng.uniform(*assumed[node[1]]))
    return node


for names in (set(), {"ask the model"}, {"ask the model", "through a document"}):
    point = expected_cost(defend(tree, names))[0]
    runs = [expected_cost(defend(draw(tree), names)) for _ in range(10_000)]
    costs = np.array([c for c, _ in runs])
    doc = np.mean([p == ["get a document read", "model obeys it"] for _, p in runs])
    q5, q50, q95 = np.quantile(costs, [0.05, 0.5, 0.95])
    print(f"defend {sorted(names)}\n  point {point:.1f}; drawn: median {q50:.1f},"
          f" 90% in {q5:.1f}-{q95:.1f}, via the document {doc:.2f}")
