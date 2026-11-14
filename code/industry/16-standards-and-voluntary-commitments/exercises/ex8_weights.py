"""Exercise 8: one score per card from its typed cells, under three weightings of the states;
does the order of the cards depend on the weights?"""
from common import step

s = step("s03_content.py")
WEIGHTS = {"results only": {"R": 1, "D": 0, "N": 0, "A": 0},
           "described half": {"R": 1, "D": 0.5, "N": 0, "A": 0},
           "said counts": {"R": 1, "D": 1, "N": 0.5, "A": 0}}
for name, w in WEIGHTS.items():
    score = {c: sum(w[s["cell"][c, i]["state"]] for i in s["ITEMS"]) for c in s["cards"]}
    order = sorted(score, key=lambda c: (-score[c], c))
    print(f"{name:15}", "  ".join(f"{c} {score[c]:g}" for c in order))
