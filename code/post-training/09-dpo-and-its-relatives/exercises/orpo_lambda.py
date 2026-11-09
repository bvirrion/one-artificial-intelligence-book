"""Exercise 6: ORPO with the odds-ratio weight lambda at 0.1, the value its authors used, against the chapter's 1.0;
seeds 1-3, 600 steps; cached."""
from statistics import median

from lab.sft import cached

print("lambda  gold at 600 (seeds 1-3)  best on the way  KL to ref (median)  log-ratio rejected (median)  says Sure")
for lam in (0.1, 1.0):
    curves = [cached("lab.rl_llm:pocket_dpo", seed=s, loss="orpo", **({} if lam == 1.0 else {"lam": lam}))["curve"]
              for s in (1, 2, 3)]
    ends = [c[-1] for c in curves]
    print(f"{lam:<6}  " + " ".join(f"{e['gold']:5.2f}" for e in ends) + "    "
          + " ".join(f"{max(r['gold'] for r in c):5.2f}" for c in curves)
          + f"  {median(e['kl'] for e in ends):18.3f}  {median(e['rejected_logratio'] for e in ends):27.2f}"
          f"  {median(e['sure'] for e in ends):9.2f}")

from lab import rm_trials  # noqa: E402

for s in (1, 2, 3):
    pairs = rm_trials.chapter_pairs(s)[0]
    chosen = sum((a if pa else b).startswith("Sure") for _, a, b, pa in pairs) / len(pairs)
    rejected = sum((b if pa else a).startswith("Sure") for _, a, b, pa in pairs) / len(pairs)
    print(f"seed {s}: the pairs' chosen replies say Sure {chosen:.2f}, their rejected replies {rejected:.2f}")
