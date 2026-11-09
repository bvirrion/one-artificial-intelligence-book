from statistics import median

from lab.sft import cached

# A KL penalty to the frozen reference, beta per token, three seeds each; cached.
print("beta   KL to ref at 150 (seeds 1, 2, 3)   gold at 150 (seeds 1, 2, 3)   medians")
for beta in (0.0, 0.05, 0.2, 1.0):
    ends = [cached("lab.rl_llm:pocket_rl", seed=s,
                   **({"beta": beta} if beta else {}))["curve"][-1] for s in (1, 2, 3)]
    kl, gold = [e["kl_eval"] for e in ends], [e["gold"] for e in ends]
    print(f"{beta:<5}  " + "  ".join(f"{x:6.3f}" for x in kl) + "            "
          + "  ".join(f"{g:5.2f}" for g in gold)
          + f"        {median(kl):.3f}, {median(gold):.2f}")
