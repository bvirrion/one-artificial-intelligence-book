from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


def at(runs, update, key):
    return spread(r["points"][update // 10][key] for r in runs)  # measured every 10 updates


print("3 digits, 16 sums of 4 samples per update; lowest, median, highest of 3 seeds")
print("baseline   score at 50      score at 200     worked share at 200")
for b in ("none", "batch", "group", "value"):
    kw = {} if b == "group" else {"baseline": b}  # group is chapter 16's loop
    runs = [cached("lab.reasoning:group_trial", seed=s, **kw) for s in (1, 2, 3)]
    print(f"{b:9s}  {at(runs, 50, 'sampled')}   {at(runs, 200, 'sampled')}   "
          f"{at(runs, 200, 'share')}")
