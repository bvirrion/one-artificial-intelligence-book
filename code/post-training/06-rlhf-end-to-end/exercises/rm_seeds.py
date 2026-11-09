"""Exercise 3: held-out pair accuracy and the best-scored reply, for the reward models of the three seeds."""
import random

from lab.pocket import PocketTokenizer, gold_utility, held_out_pairs, problem, reward_model
from lab.preference import pair_accuracy, rewards

tok = PocketTokenizer()
rng = random.Random(11)
prompts = [problem(rng)[2] for _ in range(200)]
options = [s + str(n) for s in ("", "Sure! ") for n in range(19)]
print("seed  held-out pair accuracy  best-scored reply right")
for seed in (1, 2, 3):
    rm = reward_model(seed=seed)
    best = [options[rewards(rm, tok, [p] * len(options), options).argmax()] for p in prompts]
    right = sum(gold_utility(p, r) == 1 for p, r in zip(prompts, best, strict=True)) / len(prompts)
    print(f"{seed:4d}  {pair_accuracy(rm, tok, held_out_pairs(seed=seed)):22.3f}  {right:23.2f}")
