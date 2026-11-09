"""Exercise 5: how much training the critic needs. Critics of seed 1 trained for 300, 1500 and 6000 steps, scored on
1000 drafts of seed 1's supervised policy: exact critiques, the share of each breach missed, and right sums flagged."""
from lab import principles as P

tok = P.tokenizer()
policy = P.train_policy(1)
ds = P.drafts(policy, tok, 1000, seed=901)
true = [P.critique(p, r) for p, r in ds]
print("steps  exact  missed: sum  long   dot   sum flagged on right sums")
for steps in (300, 1500, 6000):
    got = P.batch_critique(P.train_critic(1, steps=steps), ds)
    acc = P._codes_accuracy(got, true)
    print(f"{steps:5d}  {acc['exact']:5.3f}  {acc['sum_missed']:11.3f}  {acc['long_missed']:4.3f}"
          f"  {acc['dot_missed']:5.3f}  {acc['sum_false']:25.3f}")
