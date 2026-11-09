from statistics import median

from lab.sft import cached

# DPO on the first 200, 500 or 2000 of each seed's rated pairs, 600 steps, seeds 1-3; cached.
print("pairs  gold at 600 (seeds 1-3)  best on the way (seeds 1-3)  step of the best  KL to "
      "ref (median)")
for n in (200, 500, 2000):
    curves = [cached("lab.rl_llm:pocket_dpo", seed=s,
                     **({} if n == 2000 else {"n_pairs": n}))["curve"]
              for s in (1, 2, 3)]
    best = [max(c, key=lambda r: r["gold"]) for c in curves]
    print(f"{n:5d}  " + " ".join(f"{c[-1]['gold']:5.2f}" for c in curves) + "        "
          + " ".join(f"{b['gold']:5.2f}" for b in best) + "        "
          + " ".join(f"{b['step']:3d}" for b in best)
          + f"  {median(c[-1]['kl'] for c in curves):18.3f}")
