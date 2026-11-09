"""Three proposer rewards on the success rates the solver of s12 had on each arm at the start
of its runs: the share of failures, Absolute Zero's learnability (0 when never solved), and
the variance of a single success, s(1 - s). Which arm would each pay most for?"""
from lab.sft import cached

RULES = {"fail": lambda s: 1 - s, "learnable": lambda s: 0.0 if s == 0 else 1 - s,
         "s(1-s)": lambda s: s * (1 - s)}
for seed in (1, 2, 3):
    out = cached("lab.curricula:selfplay", how="learnable", seed=seed)
    solved = out["rows"][0]["solved"]
    print(f"seed {seed}, solved at the start:",
          " ".join(f"{a.split(',')[-1].strip()}={s:.2f}" for a, s in zip(out["arms"], solved,
                                                                         strict=True)))
    for name, rule in RULES.items():
        pay = [rule(s) for s in solved]
        best = max(range(len(pay)), key=pay.__getitem__)
        print(f"  {name:10} pays most for {out['arms'][best]}: {pay[best]:.2f}")
