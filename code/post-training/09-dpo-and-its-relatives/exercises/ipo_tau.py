"""Exercise 5: IPO at three regularisation weights tau (target gaps 1 / (2 tau) of 16.7, 5 and 0.5 nats), seeds 1-3,
600 steps; cached."""
from statistics import median

from lab.sft import cached

print("tau    target gap  gold at 600 (seeds 1-3)  log-ratio rejected (median)  KL to ref (median)  says Sure")
for tau in (0.03, 0.1, 1.0):
    ends = [cached("lab.rl_llm:pocket_dpo", seed=s, loss="ipo", **({} if tau == 0.1 else {"beta": tau}))["curve"][-1]
            for s in (1, 2, 3)]
    print(f"{tau:<5}  {1 / (2 * tau):10.1f}  " + " ".join(f"{e['gold']:5.2f}" for e in ends)
          + f"  {median(e['rejected_logratio'] for e in ends):27.2f}  {median(e['kl'] for e in ends):18.3f}"
          f"  {median(e['sure'] for e in ends):9.2f}")
