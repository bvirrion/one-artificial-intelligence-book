"""Exercise 1: the size of the pocket world, and how many replies the pair sampler draws per decided pair."""
import random

from lab.pocket import PocketTokenizer, gold_utility, problem, sample_replies, sft_model
from lab.preference import RaterSim

tok = PocketTokenizer()
prompts = {f"{a}+{b}=?" for a in range(10) for b in range(10)}
replies = [s + str(n) for s in ("", "Sure! ") for n in range(19)]
print(f"{len(prompts)} distinct prompts, {len(replies)} well-formed replies to each")

# The loop of lab.pocket.make_pairs for seed 2, counting what it draws.
rater, rng = RaterSim(gold_utility, seed=2), random.Random(7)
decided, drawn, round_ = 0, 0, 0
while decided < 2500:
    batch = [problem(rng)[2] for _ in range(1000)]
    texts, _ = sample_replies(sft_model(seed=2), tok, batch, k=2, seed=7 * 1000 + round_)
    for i, p in enumerate(batch):
        if decided < 2500:
            drawn += 2
            decided += not rater.tie(p, texts[2 * i], texts[2 * i + 1])
    round_ += 1
print(f"{drawn} replies drawn for {decided} decided pairs: {drawn / decided:.2f} replies per pair")
right, wrong, bad = 0.62, 0.37, 0.01
p = 1 - (right ** 2 + wrong ** 2 + bad ** 2)
print(f"from the rates of the first step: P(decided) = 1 - (0.62^2 + 0.37^2 + 0.01^2) = {p:.3f}, "
      f"so {2 / p:.2f} replies per pair")
