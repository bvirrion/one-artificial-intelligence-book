from itertools import combinations

from lab.harness import run
from variants import FORMATS, SUITE, VARIANTS, model

chat_formats = [f for f in FORMATS if f != "raw"]  # the formats a chat model is meant for
score = {}
for name in VARIANTS:
    m = model(name)
    for f in chat_formats:
        score[name, f] = run(SUITE.replace(format=FORMATS[f]), m).score()["all"].estimate
print("format spread of each model (max - min over chat, system, one-shot)")
for name in VARIANTS:
    s = [score[name, f] for f in chat_formats]
    print(f"  {name:<7} {max(s) - min(s):.3f}")
print("model gap of each pair, by format")
for a, b in combinations(VARIANTS, 2):
    gaps = [score[a, f] - score[b, f] for f in chat_formats]
    order = "kept" if min(gaps) > 0 or max(gaps) < 0 else "SWAPS"
    cells = "  ".join(f"{f} {g:+.3f}" for f, g in zip(chat_formats, gaps, strict=True))
    print(f"  {a + ' - ' + b:<16} {cells}  order {order}")
