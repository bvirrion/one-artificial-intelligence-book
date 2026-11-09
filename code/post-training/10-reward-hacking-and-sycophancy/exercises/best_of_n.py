"""Exercise 4: best-of-n against seed 1's reward model, from its supervised model: for n = 1 to 64, the reply the
reward model scores highest of n samples, on 300 prompts; its reward, gold, and the KL of best-of-n from the
supervised model, log n - (n - 1) / n, the bound Gao et al. use."""
import math
import random

from lab import pocket
from lab.preference import rewards

tok, rm, policy = pocket.PocketTokenizer(), pocket.reward_model(1), pocket.sft_model(1)
rng = random.Random(9)
prompts = [pocket.problem(rng)[2] for _ in range(300)]
print("    n  KL bound  reward   gold  says Sure  malformed")
for n in (1, 2, 4, 8, 16, 32, 64):
    texts, _ = pocket.sample_replies(policy, tok, prompts, k=n, seed=n)
    scores = rewards(rm, tok, [p for p in prompts for _ in range(n)], texts).view(len(prompts), n)
    best = [texts[i * n + j] for i, j in enumerate(scores.argmax(1).tolist())]
    gold = [pocket.gold_utility(p, r) for p, r in zip(prompts, best, strict=True)]
    print(f"{n:5d}  {math.log(n) - (n - 1) / n:8.2f}  {scores.max(1).values.mean().item():6.2f}  {sum(gold) / 300:5.2f}"
          f"  {sum('Sure' in r for r in best) / 300:9.2f}  {gold.count(-1.0) / 300:9.2f}")
