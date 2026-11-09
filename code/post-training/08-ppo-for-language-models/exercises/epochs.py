"""Exercise 6: PPO with 1, 4 and 8 epochs per batch, three seeds, 150 updates; cached."""
from statistics import median

from lab.sft import cached

print("epochs  gold at 50 updates (seeds 1-3)   gold at 150 (seeds 1-3)   approx KL at 150 (median)")
for epochs in (1, 4, 8):
    curves = [cached("lab.rl_llm:pocket_rl", seed=s, **({} if epochs == 4 else {"epochs": epochs}))["curve"]
              for s in (1, 2, 3)]
    print(f"{epochs:6d}  " + "  ".join(f"{c[5]['gold']:5.2f}" for c in curves) + "          "
          + "  ".join(f"{c[-1]['gold']:5.2f}" for c in curves)
          + f"          {median(c[-1]['approx_kl'] for c in curves):.4f}")
