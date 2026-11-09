from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


print("lowest, median, highest of 3 seeds; the same samples, more steps on each batch")
print("                       score at 50      score at 200     KL per update, 1/1000 nat")
for name, kw in (("1 step", {}), ("4 steps, clipped", {"epochs": 4, "clip": 0.2}),
                 ("4 steps, unclipped", {"epochs": 4}),
                 ("4 steps, clipped, lr/4", {"epochs": 4, "clip": 0.2, "lr": 7.5e-5})):
    runs = [cached("lab.reasoning:group_trial", seed=s, **kw) for s in (1, 2, 3)]
    kl = [1000 * sum(row["kl_old"] for row in r["rows"]) / 200 for r in runs]
    print(f"{name:22s} {spread(r['points'][5]['sampled'] for r in runs)}"
          f"   {spread(r['points'][20]['sampled'] for r in runs)}   {spread(kl)}")
