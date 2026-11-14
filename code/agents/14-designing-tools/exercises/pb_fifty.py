"""Weekend problem: fifty tools. Selection against the number of tools, what it confuses, what
the schemas cost, and what tool search buys back."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import draw  # noqa: E402
from lab.agent import count_tokens  # noqa: E402
from selector import Selector  # noqa: E402


def run(n, seeds=5):
    """Ranks of the right tool, the confusions, and the schema tokens, over draws of n tools."""
    ranks, confused, tokens = [], Counter(), 0
    for seed in range(seeds):
        shown = draw(n, seed)
        selector, rng = Selector(shown), random.Random(seed)
        tokens += count_tokens(json.dumps([{k: t[k] for k in ("name", "description",
                                            "input_schema")} for t in shown]))
        for tool in shown:
            for form in tool["asks"]:
                order = [selector.names[i] for i in np.argsort(-selector.scores(
                    form.format(n=rng.randrange(100, 999), c="Alra")))]
                ranks.append(order.index(tool["name"]))
                if order[0] != tool["name"]:
                    act, kind = tool["name"].split("_")[0], tool["name"].split("_")[1]
                    same_act = order[0].split("_")[0] == act
                    same_kind = order[0].split("_")[1].rstrip("s") == kind.rstrip("s")
                    confused["same action" if same_act else "same kind" if same_kind
                             else "neither"] += 1
    return np.array(ranks), confused, tokens / seeds


print("Part I: right tool against the number of tools")
sizes, acc = (5, 10, 20, 30, 40, 50, 75, 100), []
for n in sizes:
    acc.append(np.mean(run(n)[0] == 0))
    print(f"  {n:3} tools: {acc[-1]:.3f}")
slope, icept = np.polyfit(np.log(sizes), 1 - np.array(acc), 1)
print(f"  error = {icept:.3f} + {slope:.4f} ln(n); 0.05 at n = {np.exp((0.05 - icept) / slope):.0f}, "
      f"0.10 at n = {np.exp((0.10 - icept) / slope):.0f}")
ranks, confused, tokens = run(50)
print(f"Part II: at 50 tools, {sum(confused.values())} wrong of {len(ranks)}: {dict(confused)}")
print(f"Part III: 50 schemas {tokens:,.0f} tokens a request, {tokens / 50:.0f} a tool")
print("Part IV: tool search, the k best tools shown")
for k in (1, 3, 5, 10):
    print(f"  k={k:2}: right tool among them {np.mean(ranks < k):.3f}, "
          f"schemas {tokens / 50 * k:,.0f} tokens")
