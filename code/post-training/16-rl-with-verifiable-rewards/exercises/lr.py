"""Exercise 4: the chapter's loop at learning rates of 1e-4, 3e-4 (the chapter's) and 1e-3, three seeds."""
from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.3f} {mid:.3f} {high:.3f}"


for lr in (1e-4, 3e-4, 1e-3):
    kw = {} if lr == 3e-4 else {"lr": lr}
    runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s, **kw)["points"] for s in (1, 2, 3)]
    print(f"lr {lr:g}: score after 20 {spread(r[2]['sampled'] for r in runs)}, after 50"
          f" {spread(r[5]['sampled'] for r in runs)}, after 200 {spread(r[20]['sampled'] for r in runs)};"
          f" worked share after 50 {spread(r[5]['share'] for r in runs)}")
