"""Exercise: how often a group of k samples has no signal, all right or all wrong, when every
sum has the same chance p, against what the log of seed 1 measured."""
from lab.sft import cached

k = 8
for p in (0.5, 0.7, 0.8, 0.83, 0.9, 0.95):
    same = p**k + (1 - p) ** k
    print(f"p = {p:.2f}: all {k} equal with probability {same:.3f}")
points = cached("lab.reasoner:project", seed=1)["points"]
for q in points[-3:]:
    r = q["reward"]
    same = r**k + (1 - r) ** k
    print(f"10 updates before {q['update']}: mean reward {r:.2f}, if every sum had that"
          f" chance {same:.2f}, measured {q['zero_adv']:.2f}")
