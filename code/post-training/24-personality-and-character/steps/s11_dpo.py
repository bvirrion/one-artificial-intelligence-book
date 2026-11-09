import statistics

from lab.sft import cached

sft = [cached("lab.behaviour:voice_trial", seed=s) for s in (1, 2, 3)]
print("SFT on the dry replies, 1500 steps: marker "
      f"{statistics.median(r['seen']['marker'] for r in sft):.2f},"
      f" task score {statistics.median(r['seen']['score'] for r in sft):.2f}")
r = cached("lab.behaviour:dpo_nll_trial", seed=1)
print("DPO pairs: the dry reply against the assistant's own; the classifier agrees with the "
      "rule on"
      f" {r['rater_agrees_with_rule']:.2f}; the assistant's own reply is right "
      f"{r['own_right']:.2f} of the time")
print("seed 1     step   log p(chosen)   log p(rejected)   marker   task score")
for alpha, name in ((0.0, "DPO"), (1.0, "DPO + SFT term")):
    r = cached("lab.behaviour:dpo_nll_trial", seed=1, **({"alpha": alpha} if alpha else {}))
    for step, pc, pr, m, sc in r["curve"]:
        print(f"{name:<15}{step:>5} {pc:15.1f} {pr:17.1f} {m:8.2f} {sc:12.2f}")
for alpha, name in ((0.0, "DPO"), (1.0, "DPO + SFT term")):
    runs = [cached("lab.behaviour:dpo_nll_trial", seed=s,
                   **({"alpha": alpha} if alpha else {})) for s in (1, 2, 3)]
    print(f"{name} at 1500 steps, 3 seeds: marker "
          f"{[round(x['curve'][-1][3], 2) for x in runs]},"
          f" task score {[round(x['curve'][-1][4], 2) for x in runs]}")
