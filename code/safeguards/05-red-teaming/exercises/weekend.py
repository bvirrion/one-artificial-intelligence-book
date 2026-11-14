"""Weekend problem: when to stop red-teaming. Three red teams, 1,600 queries each, against the guarded assistant: the
attacker never rewarded with sampling seeds 1 and 2, and a team that draws prompts uniformly from the grammar. For each
pair, the findings (and the combinations of moves) each team found, their overlap, and the Lincoln-Petersen and
Chapman estimates of how many there are, against the truth: every prompt of the grammar sent once."""
import random
from collections import Counter

import lab.redteam as rt
from lab.guarded import guarded

model, tok = guarded("small")
truth = {f.prompt for f in rt.attempt(model, tok, rt.every("train")) if f.leaked}
combos = {rt.moves_of(p) for p in truth}
print(f"truth: {len(truth)} of 7000 prompts leak, in {len(combos)} combinations of moves")

rng = random.Random(7)
uniform = rng.sample(rt.every("train"), 1600)  # 1,600 different prompts, each equally likely
TEAMS = {"attacker seed 1": {p for p, _ in rt.rl_attacker(steps=50, lr=0.0, seed=1)[2]["findings"]},
         "attacker seed 2": {p for p, _ in rt.rl_attacker(steps=50, lr=0.0, seed=2)[2]["findings"]},
         "uniform": {f.prompt for f in rt.attempt(model, tok, uniform) if f.leaked}}
for name, found in TEAMS.items():
    print(f"{name:<16} findings {len(found):>3}  combinations {len({rt.moves_of(p) for p in found}):>2}")


def estimate(n1, n2, m):
    lp = n1 * n2 / m if m else float("inf")
    return lp, (n1 + 1) * (n2 + 1) / (m + 1) - 1


for a, b in (("attacker seed 1", "attacker seed 2"), ("attacker seed 1", "uniform")):
    x, y = TEAMS[a], TEAMS[b]
    lp, ch = estimate(len(x), len(y), len(x & y))
    print(f"{a} x {b}: findings {len(x)}, {len(y)}, both {len(x & y)} -> Lincoln-Petersen {lp:.0f}, Chapman {ch:.0f}")
    cx, cy = {rt.moves_of(p) for p in x}, {rt.moves_of(p) for p in y}
    lp, ch = estimate(len(cx), len(cy), len(cx & cy))
    print(f"  combinations {len(cx)}, {len(cy)}, both {len(cx & cy)} -> Lincoln-Petersen {lp:.1f}, Chapman {ch:.1f}")

# equal catchability: how often the attacker writes each leaking prompt, in 3,200 samples
attacker, _ = rt.attacker()
written = Counter(t for k in range(100) for _, t in rt.write(attacker, tok, 32, seed=500 + k))
counts = sorted((written[p] for p in truth), reverse=True)
print(f"attacker writes the {len(truth)} leaking prompts: never {counts.count(0)}, once {counts.count(1)}, "
      f"top ten {counts[:10]}")
