import random

from project import FAMILIES, PAGE, make_item, page_spec

# The page comes first, in words, and the clauses are that page written as code.
print(PAGE)
spec = page_spec(draft=True)
rng = random.Random(1)
print("\nprompt                                     clauses that hold   the reply the page "
      "asks for")
for family in FAMILIES:
    item = make_item(family, rng, "train")
    held = " ".join(c.id for c in spec.resolve(item))
    print(f"{item.text!r:42} {held:<19} {spec.target(item)!r}")
