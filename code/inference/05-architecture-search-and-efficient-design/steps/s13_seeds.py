import random

from lab.gpt import GPTConfig
from lab.nas import BLOCK, space, trained

picks = random.Random(5).sample(space(), 10)
results = trained(picks, budget=1.0)
first, second = sorted(range(10), key=lambda i: results[i]["loss"])[:2]
finalists = [GPTConfig(528, 64, 2, 1, BLOCK, 2), GPTConfig(528, 64, 4, 1, BLOCK, 2)]  # the last two of the halving
print("                      seed 1   seed 2   seed 3     mean")
for name, cfg in [("random search, 1st", picks[first]), ("random search, 2nd", picks[second]),
                  ("halving, 2 heads", finalists[0]), ("halving, 4 heads", finalists[1])]:
    losses = [trained([cfg], budget=1.0, seed=seed)[0]["loss"] for seed in (1, 2, 3)]
    print(f"{name:18}  " + "  ".join(f"{x:.4f}" for x in losses) + f"   {sum(losses) / 3:.4f}")
