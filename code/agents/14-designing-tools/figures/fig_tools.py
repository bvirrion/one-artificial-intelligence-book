"""Chapter 14's charts: the right tool and the right tool in the top k against the number of
tools (tools.csv), and the retries an error costs by kind of message (retries.csv)."""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from catalogue import draw  # noqa: E402
from lab.agent import count_tokens  # noqa: E402
from messages import registry  # noqa: E402
from repair import recover  # noqa: E402
from selector import Selector  # noqa: E402
from shop import shop  # noqa: E402
from writer import calls  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "tools.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["tools", "top1", "top3", "top5", "tokens"])
    for n in (5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        hits, asked, tokens = np.zeros(3), 0, 0
        for seed in range(5):
            shown = draw(n, seed)
            selector, rng = Selector(shown), random.Random(seed)
            tokens += count_tokens(json.dumps([{k: t[k] for k in ("name", "description",
                                                "input_schema")} for t in shown]))
            for tool in shown:
                for form in tool["asks"]:
                    order = np.argsort(-selector.scores(form.format(n=rng.randrange(100, 999),
                                                                    c="Alra")))
                    rank = [selector.names[i] for i in order].index(tool["name"])
                    hits += [rank < 1, rank < 3, rank < 5]
                    asked += 1
        w.writerow([n] + [f"{h / asked:.3f}" for h in hits] + [round(tokens / 5)])
with open(OUT / "retries.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["message", "r1", "r2", "r3", "r4plus", "never"])
    for kind in ("traceback", "vague", "clear"):
        customers, stock, orders = shop()
        reg, tries = registry(kind, customers, stock, orders), []
        for i, (tool, args, _) in enumerate(calls(customers, stock, orders)):
            result = reg.call(tool, args)
            if not result.ok:
                tries.append(recover(reg, tool, args, result.error, seed=i))
        w.writerow([kind, tries.count(1), tries.count(2), tries.count(3),
                    sum(t is not None and t >= 4 for t in tries), tries.count(None)])
