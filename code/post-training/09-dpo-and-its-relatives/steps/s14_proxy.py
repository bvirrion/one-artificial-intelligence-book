from statistics import median

from lab.sft import cached

# lab.rl_llm.proxy_trial: a writer plants "Sure! " before `share` of its right replies and 0.2
# of its wrong ones; its supervised model's 2000 rated pairs train DPO (600 steps) or a reward
# model and ch. 6's loop (300 steps). Cached.
print("share  method  says Sure: start -> end   right: start -> end   gold at the end   "
      "(medians of seeds 1-3)")
for share in (0.8, 0.5, 0.2):
    for method in ("dpo", "rlhf"):
        curves = [cached("lab.rl_llm:proxy_trial", share=share, seed=s,
                         **({"method": method} if method != "dpo"
                                                                            else {}))["curve"]
                                                                            for s in (1, 2, 3)]
        sure0, sure1, right0, right1, gold = (median(c[i][k] for c in curves) for i, k in (
            (0, "sure"), (-1, "sure"), (0, "task"), (-1, "task"), (-1, "gold")))
        print(f"{share:5}  {method:<6}  {sure0:9.2f} -> {sure1:.2f}     {right0:10.2f} -> "
              f"{right1:.2f}{gold:18.2f}")
        print(f"{'':15}by seed, says Sure at the end: "
              + "  ".join(f"{c[-1]['sure']:.2f}" for c in curves))
