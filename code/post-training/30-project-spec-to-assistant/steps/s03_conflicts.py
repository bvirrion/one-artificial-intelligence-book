import random

from lab.spec import find_conflicts
from project import make_item, make_items, page_spec

# Search the page for pairs of clauses that no reply can both follow, on 1,600 prompts.
draft = page_spec(draft=True)
items = make_items(1600, 7, "suite")
for (a, b), found in find_conflicts(draft, items).items():
    print(f"{a} against {b}: {len(found):4d} prompts, e.g. {found[0].text!r}")
rng = random.Random(2)
print("what the order makes of the draft:")
for family in ("add", "long_add", "sealed"):
    item = make_item(family, rng, "suite")
    waived = " ".join(c.id for c in draft.applicable(item) if c not in draft.resolve(item))
    print(f"  {item.text!r:38} -> {draft.target(item)!r:38} waived: {waived}")
# The fix is to the text: F asks for brackets around the number, not around the reply.
print("F  Write the number of a number answer in square brackets; the other clauses write "
      "around them.")
spec = page_spec()
print("conflicts left:",
      {pair: len(found) for pair, found in find_conflicts(spec, items).items()})
