"""Exercise 4: several rounds of critique and revision, as Bai et al. used four. Seed 1's supervised policy drafts
2000 replies; its learned critic critiques each draft, the fallible reviser revises, and the critic critiques the
revision again, for three rounds. The gold, the share right and the critic's verdict after each round."""
from lab import principles as P

tok = P.tokenizer()
policy, critic = P.train_policy(1), P.train_critic(1)
revise = P.fallible_reviser(0.7, seed=1)
pairs = P.drafts(policy, tok, 2000, seed=501)
print("round   gold  right  critic says ok  true critique ok")
for k in range(4):
    crits = P.batch_critique(critic, pairs)
    true = [P.critique(p, r) for p, r in pairs]
    print(f"{k:5d}  {sum(P.gold(p, r) for p, r in pairs) / len(pairs):5.3f}  "
          f"{sum(P.PRINCIPLES[0].check(p, r) for p, r in pairs) / len(pairs):5.3f}  "
          f"{crits.count('ok') / len(pairs):14.3f}  {true.count('ok') / len(pairs):16.3f}")
    pairs = [(p, revise(p, r, c)) for (p, r), c in zip(pairs, crits, strict=True)]
