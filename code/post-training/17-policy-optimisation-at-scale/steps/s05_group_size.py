from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


def at(runs, update):
    return spread(r["points"][update // 10]["sampled"] for r in runs)  # measured every 10


def zero(runs, first, last):  # share of groups with equal rewards, mean over the updates
    return spread(sum(row["zero"] for row in r["rows"][first - 1:last]) / (last - first + 1)
                  for r in runs)


print("64 samples per update as P sums of K; lowest, median, highest of 3 seeds")
print("  K   P   score at 50      score at 200     zero groups 1-50   zero groups 151-200")
for k in (2, 4, 8, 16, 32):
    kw = {} if k == 4 else {"k": k, "prompts": 64 // k}
    runs = [cached("lab.reasoning:group_trial", seed=s, **kw) for s in (1, 2, 3)]
    print(f"{k:3d} {64 // k:3d}   {at(runs, 50)}   {at(runs, 200)}   {zero(runs, 1, 50)}"
          f"     {zero(runs, 151, 200)}")
