"""Exercise 7: the Toolformer filter's threshold. Each judge's gain L- - L+ on every sum of the data, the share of
calls kept at each threshold, and the run on the data the reader judge keeps at tau = 10.

    python exercises/tau.py
"""
from lab.sft import cached

judges = {"ch5": cached("lab.tool_env:toolformer_trial"),
          "reader": cached("lab.tool_env:toolformer_trial", judge="reader")}
taus = (0, 1, 2, 5, 8, 10, 12, 15, 20)
print("judge   task   kept at tau = " + " ".join(f"{t:>5}" for t in taus))
for name, r in judges.items():
    for family, gains in sorted(r["gains"].items()):
        print(f"{name:<8}{family:<21}" + " ".join(f"{sum(g >= t for g in gains) / len(gains):>5.2f}" for t in taus))
r = cached("lab.tool_env:toolformer_trial", judge="reader", tau=10.0)
print("reader at tau 10:", ", ".join(f"{f} kept {v['kept']:.2f}" for f, v in sorted(r["filter"].items())),
      "| served:", ", ".join(f"{f} called {r['after'][f]['called']:.2f} right {r['after'][f]['right']:.2f}"
                            for f in ("sum", "small")))
