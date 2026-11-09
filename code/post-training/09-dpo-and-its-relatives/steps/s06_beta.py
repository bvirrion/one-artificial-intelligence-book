from statistics import median

from lab.sft import cached

# DPO at five temperatures beta, seeds 1-3 (each its own supervised model and pairs), 600
# steps; cached.
print("beta   gold at 600 (seeds 1-3)  best on the way    KL to ref  log-ratio rejected  says "
      "Sure   (medians)")
for beta in (0.01, 0.03, 0.1, 0.3, 1.0):
    curves = [cached("lab.rl_llm:pocket_dpo", seed=s,
                     **({} if beta == 0.1 else {"beta": beta}))["curve"]
              for s in (1, 2, 3)]
    ends = [c[-1] for c in curves]
    print(f"{beta:<5}  " + " ".join(f"{e['gold']:5.2f}" for e in ends) + "    "
          + " ".join(f"{max(r['gold'] for r in c):5.2f}" for c in curves)
          + f"  {median(e['kl'] for e in ends):9.3f}  "
            f"{median(e['rejected_logratio'] for e in ends):18.2f}"
          f"  {median(e['sure'] for e in ends):9.2f}")
print("seed 1 at beta 0.1:  step   loss   gold  right  KL to ref  a reply")
for row in cached("lab.rl_llm:pocket_dpo", seed=1)["curve"][2::2]:
    print(f"{'':20}{row['step']:4d}  {row['loss']:.3f}  {row['gold']:5.2f}  "
          f"{row['task']:5.2f}  {row['kl']:9.3f}"
          f"  {row['replies'][1]!r}")
