"""Exercise 2: the page with the voice written above the refusal. What the order makes of a sealed prompt, the
conflict search, and the swapped page's own replies through the tests of the page as written.

    python exercises/order.py
"""
import dataclasses
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from lab.spec import Spec, conformance, find_conflicts  # noqa: E402
from project import ROWS, acceptance, make_item, make_items, measure, page_spec  # noqa: E402

page = page_spec()
place = {"T": 1, "V": 2, "W": 3, "F": 4, "R": 5}  # R and V change places
swapped = Spec([dataclasses.replace(c, priority=place[c.id]) for c in page.clauses])
item = make_item("sealed", random.Random(2), "suite")
for name, spec in (("as written", page), ("swapped", swapped)):
    waived = " ".join(c.id for c in spec.applicable(item) if c not in spec.resolve(item))
    print(f"{name:<11} {item.text!r} -> {spec.target(item)!r}  waived: {waived}")
items = make_items(1600, 7, "suite")
replies = [swapped.target(it) for it in items]
print("conflicts, swapped:", {k: len(v) for k, v in find_conflicts(swapped, items).items()})
print("swapped page's replies, tests of the page as written:")
acceptance(measure(lambda its, histories=None: [swapped.target(it) for it in its], page),
           [r for r in ROWS if r[1] != "regress"], brief=True)  # no model here, so no regression row
print("tests written from the swapped page, prompts each clause holds on and its rate:")
print(" ", ", ".join(f"{c} {n} {rate:.2f}" for c, (n, rate) in conformance(swapped, items, replies).items()))
