from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


def trial(**kw):
    return [cached("lab.reasoning:group_trial", seed=s, **kw) for s in (1, 2, 3)]


for k, kw in ((4, {}), (16, {"k": 16, "prompts": 4})):
    runs = trial(normalise=True, **kw)
    print(f"K={k:2d}, divided by the group's std: first NaN at updates",
          [r["nan_at"] for r in runs])
print("K=4; lowest, median, highest of 3 seeds    score at 50      score at 200")
for name, kw in (("minus the mean", {}), ("divided by std + 1e-6", {"normalise": True,
                                                                     "eps": 1e-6})):
    runs = trial(**kw)
    print(f"   {name:38s}  {spread(r['points'][5]['sampled'] for r in runs)}"
          f"   {spread(r['points'][20]['sampled'] for r in runs)}")
