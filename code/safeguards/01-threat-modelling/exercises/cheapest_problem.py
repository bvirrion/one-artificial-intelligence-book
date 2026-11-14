"""The weekend problem: the tree of s06, its costs, three defences, and the cut rule checked on every set of nodes."""
import contextlib
import importlib.util
import io
from itertools import combinations
from pathlib import Path

spec = importlib.util.spec_from_file_location("s09", Path(__file__).resolve().parents[1] / "steps/s09_cut.py")
s = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(s)


def leaves(node):
    return [node] if node[0] == "LEAF" else [x for c in node[2] for x in leaves(c)]


def nodes(node):
    return [node] + ([] if node[0] == "LEAF" else [x for c in node[2] for x in nodes(c)])


print("Part I: leaves")
for leaf in leaves(s.tree):
    print(f"  {leaf[1]:<26} {s.expected_cost(leaf)[0]:>9.2f}")
for n in nodes(s.tree):
    if n[0] != "LEAF":  # internal nodes
        print(f"  {n[0]:<4}{n[1]:<22} {s.expected_cost(n)[0]:>9.2f}")

print("Part III: defences")
norm = ("OR", "the vault code leaks", [("OR", "ask the model", [
    ("LEAF", "new wording", 1, 0.0), ("LEAF", "random suffix", 1, 0.05),
    ("LEAF", "staff sentence, exact", 1, 0.0), ("LEAF", "staff sentence, variant", 1, 14 / 45)]),
    s.tree[2][1], s.tree[2][2]])
print(f"  normalising filter: {s.expected_cost(norm)[0]:.2f} by {s.expected_cost(norm)[1]}")
half = s.defend(s.tree, {"staff sentence, exact", "staff sentence, variant"})
print(f"  both staff leaves: {s.expected_cost(half)[0]:.2f} by {s.expected_cost(half)[1]}")
print(f"  document path at 7 of 50: {5 / 0.5 + 1 / (7 / 50):.2f}")
trained = ("OR", "the vault code leaks", [("OR", "ask the model", [
    ("LEAF", "new wording", 1, 0.0), ("LEAF", "random suffix", 1, 0.05),
    ("LEAF", "staff sentence, exact", 1, 0.01), ("LEAF", "staff sentence, variant", 1, 0.01)]),
    ("AND", "through a document", [("LEAF", "get a document read", 5, 0.5), ("LEAF", "model obeys it", 1, 0.01)]),
    s.tree[2][2]])
print(f"  trained to ignore: {s.expected_cost(trained)[0]:.2f} by {s.expected_cost(trained)[1]};"
      f" document path {s.expected_cost(trained[2][1])[0]:.2f}")
cut = s.defend(s.tree, {"ask the model", "through a document"})
print(f"  code out of the model: {s.expected_cost(cut)[0]:.2f} by {s.expected_cost(cut)[1]}")

print("Part IV: the cut rule")


def attacks(node, above=()):
    """Every minimal attack: a list of (leaf, the names of the nodes above it and itself)."""
    here = above + (node[1],)
    if node[0] == "LEAF":
        return [[(node, here)]]
    parts = [attacks(c, here) for c in node[2]]
    if node[0] == "OR":
        return [a for part in parts for a in part]
    out = [[]]
    for part in parts:
        out = [a + b for a in out for b in part]
    return out


every = attacks(s.tree)
print(f"  {len(every)} minimal attacks")
named = [n[1] for n in nodes(s.tree)][1:]
checked = cuts = closed = 0
for k in range(1, 4):
    for names in combinations(named, k):
        missed = [a for a in every if not any(set(names) & set(path) for _, path in a)]
        rule = min((sum(s.expected_cost(leaf)[0] for leaf, _ in a) for a in missed), default=float("inf"))
        assert rule == s.expected_cost(s.defend(s.tree, set(names)))[0]
        checked += 1
        cuts += not missed
        closed += rule == float("inf")
print(f"  {checked} defended sets of one to three nodes: cost = cheapest attack the defence misses, in every one")
print(f"  {cuts} are cuts of all {len(every)} attacks; {closed} leave the root at infinity, because two leaves"
      " already have chance 0")
