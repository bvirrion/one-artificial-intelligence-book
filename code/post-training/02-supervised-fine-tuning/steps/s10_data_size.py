import statistics

from lab.sft import cached


def spread(values):
    """Lowest, median and highest of three seeds."""
    v = sorted(values)
    return f"{v[0]:.2f} {statistics.median(v):.2f} {v[-1]:.2f}"


print("examples start   seen words      new words       new wording     stop  train loss")
for n in (30, 300, 3000):
    for start in ("small", "random"):
        runs = [cached("lab.sft:sft_trial", start=start, n=n, seed=seed) for seed in (1, 2, 3)]
        seen, new, wording = ([r[k]["score"] for r in runs]
                              for k in ("seen", "new_words", "new_wording"))
        stop = statistics.median(r["seen"]["stop"] for r in runs)
        loss = statistics.median(r["train_loss"] for r in runs)
        print(f"{n:>8} {start:<7} {spread(seen)}  {spread(new)}  {spread(wording)}  "
              f"{stop:.2f}  {loss:.3f}")
