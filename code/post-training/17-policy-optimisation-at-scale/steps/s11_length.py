from lab.sft import cached


def spread(runs, update, key):
    low, mid, high = sorted(r["points"][update // 10][key] for r in runs)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


print("lowest, median, highest of 3 seeds")
print("loss averaged over   score at 200     worked share at 50   at 200")
for rule in ("sum", "reply", "token"):
    kw = {} if rule == "sum" else {"length": rule}
    runs = [cached("lab.reasoning:group_trial", seed=s, **kw) for s in (1, 2, 3)]
    print(f"{rule:5s}               {spread(runs, 200, 'sampled')}   "
          f"{spread(runs, 50, 'share')}     {spread(runs, 200, 'share')}")
