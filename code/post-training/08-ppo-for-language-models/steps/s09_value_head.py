from statistics import median

from lab.sft import cached

# Four critics for the same PPO run, three seeds each, 150 updates; cached. value_coef 0.5
# unless said.
RUNS = {"shared head": {}, "separate trunk": {"value": "separate"},
        "no critic": {"value": "none"},
        "shared, value_coef 50": {"value_coef": 50.0}}
print(f"{'critic':<22}  explained variance (updates 1-10, 141-150)   gold at 150 (seeds 1, 2, "
      "3)   median")
for name, kw in RUNS.items():
    curves = [cached("lab.rl_llm:pocket_rl", seed=s, **kw)["curve"] for s in (1, 2, 3)]
    ev = [(c[1].get("explained_variance", float("nan")),
           c[-1].get("explained_variance", float("nan")))
          for c in curves]
    gold = [c[-1]["gold"] for c in curves]
    print(f"{name:<22}  " + "  ".join(f"{a:+.2f}/{b:+.2f}" for a, b in ev)
          + "      " + "  ".join(f"{g:5.2f}" for g in gold) + f"   {median(gold):6.2f}")
