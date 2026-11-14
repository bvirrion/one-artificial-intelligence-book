import json
import random

import numpy as np
from catalogue import draw
from lab.agent import count_tokens
from selector import Selector

print(f"{'tools':>5} {'right tool':>10} {'in the top 5':>12} {'schema tokens':>14}")
for n in (5, 10, 20, 50, 100):
    right = top5 = asked = tokens = 0
    for seed in range(5):  # five draws of n tools from the catalogue
        shown = draw(n, seed)
        selector, rng = Selector(shown), random.Random(seed)
        tokens += count_tokens(json.dumps([{k: t[k] for k in ("name", "description",
                                            "input_schema")} for t in shown]))
        for tool in shown:
            for form in tool["asks"]:
                scores = selector.scores(form.format(n=rng.randrange(100, 999), c="Alra"))
                best = [selector.names[i] for i in np.argsort(-scores)[:5]]
                right, top5, asked = right + (best[0] == tool["name"]), top5 + (
                    tool["name"] in best), asked + 1
    print(f"{n:5} {right / asked:10.3f} {top5 / asked:12.3f} {tokens / 5:14,.0f}")
