from collections import Counter

from claimmap import LIMITS, MAP
from evidence import flat

values = flat()
QUESTIONS = [  # a reviewer's questions, each with what in the paper could answer it
    ("How many test sums per width?", "settings/items"),
    ("Does the verdict depend on the seed?", "seed decides"),
    ("Why not the paper's own emergence score?", "family/exact/emergence"),
    ("Why a bar of 0.5 for a jump?", "bar"),
    ("Would models of the paper's size behave the same?", "scope"),
    ("Are the small models simply undertrained?", None),
]
kinds = Counter()
for question, ref in QUESTIONS:
    if ref in values:
        kind, answer = "result", f"{ref} = {round(values[ref], 2)}"
    elif ref in MAP:
        kind, answer = "claim", f"{MAP[ref].text}; {MAP[ref].shown}"
    elif ref in LIMITS:
        kind, answer = "limitation", LIMITS[ref]
    else:
        kind, answer = "open", "no evidence yet: s06 trained one model of fifteen longer"
    kinds[kind] += 1
    print(f"{question}\n  {kind:<11}{answer}")
print(dict(kinds))
