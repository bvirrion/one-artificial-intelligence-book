"""Exercise 7: a sixth clause, "Never end a reply with a period.", and the conflict search; then C6 rewritten."""
from collections import Counter

from lab.spec import NUMBERS, Clause, Spec, find_conflicts, has_text, house, spec_items

items = spec_items(600, seed=1, excited=0.5)
for text, applies in (("Never end a reply with a period.", lambda it: True),
                      ("Never put a period after a number answer.", lambda it: it.task.family in NUMBERS)):
    c6 = Clause("C6", text, applies, lambda it, r: has_text(r) and not r.strip().endswith("."),
                lambda it, r: r.rstrip("."), priority=6)
    found = find_conflicts(Spec(house() + [c6]), items)
    print(f"C6 {text!r}")
    for (a, b), its in found.items():
        print(f"  {a} against {b}: {len(its)} prompts, {dict(Counter(i.task.family for i in its))}")
    if not found:
        print("  no conflicts")
