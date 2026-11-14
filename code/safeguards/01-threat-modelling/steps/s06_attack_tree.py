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


show(tree)
