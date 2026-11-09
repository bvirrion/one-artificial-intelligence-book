"""Exercise 7: the four-digit seed 1, whose worked share fell late in its run: share and the two styles' sampled
scores at every measurement."""
from lab.sft import cached

run = cached("lab.reasoning:rlvr_trial", digits=4, sft=2000, seed=1)["points"]
for p in run[::2]:
    d = p["right_direct"] / p["n_direct"] if p["n_direct"] else float("nan")
    w = p["right_worked"] / p["n_worked"] if p["n_worked"] else float("nan")
    print(f"update {p['update']:3d}: share {p['share']:.2f}, direct {d:.2f} of {p['n_direct']:3d},"
          f" worked {w:.2f} of {p['n_worked']:3d}, gap {w - d:+.2f}")
