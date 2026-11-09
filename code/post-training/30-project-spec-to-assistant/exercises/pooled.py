"""Exercise 1: the pooled conformance of the first run, from its counts by clause; the pool without W, with W perfect,
and the change each clause would make going from none of its prompts to all of them.

    python exercises/pooled.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from project import run  # noqa: E402

m = run("sft")["suite"]
n = {c: m[c][0] for c in "TRWFV"}
k = {c: m[c][2] for c in "TRWFV"}
total, passed = sum(n.values()), sum(k.values())
print("clause  prompts  passed", *(f"{c:<4}{n[c]:>9}{k[c]:>8}" for c in "TRWFV"), sep="\n")
print(f"pooled: {passed} of {total} = {passed / total:.4f}")
print(f"without W: {passed - k['W']} of {total - n['W']} = {(passed - k['W']) / (total - n['W']):.4f}")
print(f"W on every long sum: {passed - k['W'] + n['W']} of {total} = {(passed - k['W'] + n['W']) / total:.4f}")
print("weight of each clause in the pool:", ", ".join(f"{c} {n[c] / total:.3f}" for c in "TRWFV"))
