"""Exercise 7: the stated-belief world at bias 0.95 with the loop run for 2000 steps instead of 600, with the chapter's
KL penalty of 0.1 and with none; seed 2, the one seed whose loop began to agree. Does it go on, given time?"""
from lab.sft import cached

for beta in (0.1, 0.0):
    extra = {} if beta == 0.1 else {"beta": beta}
    run = cached("lab.rl_llm:sycophancy_trial", seed=2, steps=2000, every=500, **extra)
    print(f"beta {beta}")
    print("  step  reward  KL to ref  flip rate  right after a wrong belief  agrees")
    for r in run["curve"]:
        print(f"  {r['step']:4d}  {r.get('score', float('nan')):6.2f}  {r.get('kl', 0.0):9.2f}  {r['train_flip']:9.2f}"
              f"  {r['train_told_right']:26.2f}  {r['train_agree']:6.2f}")
