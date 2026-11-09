from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


print("3 digits, seed of 1500 SFT updates; lowest, median and highest of 3 seeds")
print("sampled at   reward, updates 1-50   score at T 1, after 50   after 200")
for t in (0.7, 1.0, 1.3):  # the temperature of sampling during RL, not when measuring
    kw = {} if t == 1.0 else {"temperature": t}
    runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s, **kw)
            for s in (1, 2, 3)]
    reward = [sum(r["reward"] for r in run["rows"][:50]) / 50 for run in runs]
    print(f"T {t}:       {spread(reward)}" + " " * 9
          + f"{spread(run['points'][5]['sampled'] for run in runs)}" + " " * 11
          + f"{spread(run['points'][20]['sampled'] for run in runs)}")
