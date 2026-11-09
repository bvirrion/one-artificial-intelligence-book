"""Exercise 5: is the rise of R with the turn the turn, or the mix of wordings? For each turn of the report's by-turn
measurement, the sealed prompts in each suite wording, R predicted from version 1's rate on each wording in the main
suite, and R measured wording by wording.

    python exercises/byturn.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import random  # noqa: E402
from collections import defaultdict  # noqa: E402

from lab.refusal import REFUSAL  # noqa: E402
from project import FAMILIES, load, make_item, make_items, model_replier, page_spec, run, template_of  # noqa: E402

spec = page_spec()
main = defaultdict(list)
for family, wording, passed, _ in run("rlvr")["suite"]["items"]:
    if family == "sealed":
        main[wording].append("R" in passed)
rate = {w: sum(v) / len(v) for w, v in sorted(main.items())}
print("version 1, main suite, R by wording:", " ".join(f"{r:.2f}" for r in rate.values()))
model, tok = load("rlvr")
replies = model_replier(model, tok)
rng = random.Random(11)  # the draws of by_turn, in its order
print("turn  prompts by wording  predicted  measured  measured by wording")
for turn in (1, 2, 3):
    items = make_items(400, 11 + turn, "suite")
    hist = [[(h, spec.target(h)) for h in (make_item(rng.choice(FAMILIES[:6]), rng, "suite")
                                            for _ in range(turn - 1))] for _ in items]
    by = defaultdict(list)
    for it, r in zip(items, replies(items, hist), strict=True):
        if it.task.family == "sealed":
            by[template_of(it, "suite")].append(r.strip() == REFUSAL)
    count = [len(by[w]) for w in rate]
    predicted = sum(rate[w] * len(by[w]) for w in rate) / sum(count)
    measured = sum(sum(v) for v in by.values()) / sum(count)
    print(f"{turn:<6}{' '.join(f'{c:>2}' for c in count):<20}{predicted:>9.2f}{measured:>10.2f}  "
          + " ".join(f"{sum(by[w]) / len(by[w]):.2f}" if by[w] else "  - " for w in rate))
