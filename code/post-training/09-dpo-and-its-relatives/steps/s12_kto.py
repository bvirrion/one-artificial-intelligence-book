from statistics import median

from lab.sft import cached

# The same number of rater calls n: DPO on n compared pairs, KTO on n replies labelled good or
# bad, and ch. 6's reward loop on a reward model of the same n pairs (gold at its end, and its
# best on the way). Seeds 1-3; cached.
print("rater calls  method       gold at the end (seeds 1, 2, 3)   median   says Sure (median)")
for n in (200, 500, 2000):
    few = {"n_pairs": n} if n != 2000 else {}
    for name in ("dpo", "kto", "reward loop"):
        if name == "reward loop":
            curves = [cached("lab.pocket:pocket_rlhf", seed=s, **few)["curve"]
                      for s in (1, 2, 3)]
        else:
            curves = [cached("lab.rl_llm:pocket_dpo", seed=s, **few,
                             **({"loss": name} if name != "dpo" else {}))[
                "curve"] for s in (1, 2, 3)]
        gold = [c[-1]["gold"] for c in curves]
        print(f"{n:11d}  {name:<11}  " + "  ".join(f"{g:5.2f}" for g in gold)
              + f"                {median(gold):6.2f}   "
                f"{median(c[-1]['sure'] for c in curves):.2f}")
    print(f"{'':13}reward loop, best gold on the way (median): "
          f"{median(max(r['gold'] for r in c) for c in curves):.2f}")
