from statistics import median

from lab.sft import cached

# Reward models of width 16, 32 (ch. 6's) and 64 on each seed's same 2000 pairs, then the same
# loop; seeds 1-3. The KL is that of the replies sampled in the 25 steps before each
# evaluation.
print("width  best gold (seeds 1-3)   KL at the best   gold at 600 (seeds 1-3)   KL at 600   "
      "(medians)")
for d in (16, 32, 64):
    curves = [cached("lab.rl_llm:hack_trial", seed=s,
                     **({} if d == 32 else {"rm_d": d}))["curve"] for s in (1, 2, 3)]
    best = [max(c, key=lambda r: r["gold"]) for c in curves]
    print(f"{d:5d}  " + " ".join(f"{b['gold']:5.2f}" for b in best)
          + f"   {median(b.get('kl', 0.0) for b in best):14.2f}   "
          + " ".join(f"{c[-1]['gold']:5.2f}" for c in curves)
          + f"   {median(c[-1]['kl'] for c in curves):9.2f}")
