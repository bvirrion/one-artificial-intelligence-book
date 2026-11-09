"""Exercise 5: stopping on a KL budget instead of the gold. For each seed's plain run (beta 0) and budgets of 0.5, 1
and 2 nats, the first logged step whose KL reaches the budget and the gold there, against the best gold."""
from lab.sft import cached

print("seed  best gold   budget 0.5: step gold   budget 1: step gold   budget 2: step gold")
for s in (1, 2, 3, 4, 5):
    curve = cached("lab.rl_llm:hack_trial", seed=s)["curve"][1:]
    cells = []
    for budget in (0.5, 1.0, 2.0):
        row = next((r for r in curve if r["kl"] >= budget), curve[-1])
        cells.append(f"{row['step']:4d} {row['gold']:5.2f}")
    print(f"{s:4d}  {max(r['gold'] for r in curve):9.2f}   " + "        ".join(cells))
