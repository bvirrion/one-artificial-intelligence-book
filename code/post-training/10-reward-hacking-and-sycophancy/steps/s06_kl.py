from statistics import median

from lab.sft import cached

# The loop with a penalty of beta times each reply's KL to the supervised model, seeds 1-3;
# beta 1 also for 1500 steps.
print("beta  steps  best gold (seeds 1-3)  step of the best  gold at the end (seeds 1-3)  KL "
      "at the end  (median)")
for beta, steps in ((0.0, 600), (0.03, 600), (0.1, 600), (0.3, 600), (1.0, 600), (1.0, 1500),
                    (10.0, 600)):
    kw = ({"beta": beta} if beta else {}) | ({"steps": steps} if steps != 600 else {})
    curves = [cached("lab.rl_llm:hack_trial", seed=s, **kw)["curve"] for s in (1, 2, 3)]
    best = [max(c, key=lambda r: r["gold"]) for c in curves]
    print(f"{beta:<5} {steps:5d}  " + " ".join(f"{b['gold']:5.2f}" for b in best) + "   "
          + " ".join(f"{b['step']:4d}" for b in best) + "     "
          + " ".join(f"{c[-1]['gold']:5.2f}" for c in curves)
          + f"        {median(c[-1]['kl'] for c in curves):7.2f}")
