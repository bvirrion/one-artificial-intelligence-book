from statistics import median

from lab.sft import cached

# DPO on summed log-probabilities (the derivation's) against their mean over a reply's tokens,
# beta 0.1, seeds 1-3.
print("log-probability  length at 0 -> 600 (seeds 1, 2, 3)        gold at 600 (seeds 1, 2, 3) "
      " says Sure (median)")
for mean in (False, True):
    curves = [cached("lab.rl_llm:pocket_dpo", seed=s,
                     **({"mean": True} if mean else {}))["curve"] for s in (1, 2, 3)]
    lengths = "  ".join(f"{c[0]['length']:.2f}->{c[-1]['length']:.2f}" for c in curves)
    gold = "  ".join(f"{c[-1]['gold']:5.2f}" for c in curves)
    print(f"{'mean' if mean else 'sum':<15}  {lengths}   {gold}   "
          f"{median(c[-1]['sure'] for c in curves):.2f}")
