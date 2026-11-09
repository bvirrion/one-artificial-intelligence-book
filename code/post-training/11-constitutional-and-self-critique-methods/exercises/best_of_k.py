"""Exercise 7: do a critic's errors average out? k drafts of the writer per prompt, each critiqued and revised, and
the revision the same critic finds fewest faults in is kept. Critics wrong on a third of verdicts, independently or
systematically; 3000 prompts; gold and share right of the kept revisions for k = 1, 4 and 16."""
import random

from lab import principles as P
from lab.pocket import problem

rng = random.Random(5)
prompts = [problem(rng) for _ in range(3000)]
print("errors        k   gold  right")
for mode in ("independent", "systematic"):
    critic, revise = P.noisy_critic(0.33, mode, seed=2), P.fallible_reviser(0.7, seed=3)
    for k in (1, 4, 16):
        kept = []
        for a, b, prompt in prompts:
            revs = []
            for _ in range(k):
                draft = P.writer(rng, a, b)
                revs.append(revise(prompt, draft, critic(prompt, draft)))
            kept.append((prompt, min(revs, key=lambda r: P.n_codes(critic(prompt, r)))))
        gold = sum(P.gold(p, r) for p, r in kept) / len(kept)
        right = sum(P.PRINCIPLES[0].check(p, r) for p, r in kept) / len(kept)
        print(f"{mode:12s} {k:2d}  {gold:5.3f}  {right:5.3f}")
