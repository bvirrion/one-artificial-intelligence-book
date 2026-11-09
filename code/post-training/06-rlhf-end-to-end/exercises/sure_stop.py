"""Exercise 8: three stopping rules that read no gold, against the held-out gold's choice, on the cached curves."""
from lab.sft import cached


def by_rise(curve, threshold=0.2):
    """Stop at the first logged step whose reward rose by less than `threshold` over the last 25 steps."""
    return next(b for a, b in zip(curve, curve[1:], strict=False) if b["reward"] - a["reward"] < threshold)


def by_sure(curve, share=0.95):
    return next(row for row in curve if row["sure"] > share)


def fixed(curve, step=50):
    return next(row for row in curve if row["step"] == step)


print("seed  held-out gold: step gold   reward rise: step gold   Sure > 0.95: step gold   fixed 50: gold")
for seed in (1, 2, 3):
    curve = cached("lab.pocket:pocket_rlhf", seed=seed)["curve"]
    best = max(curve, key=lambda row: row["held_gold"])
    rules = [by_rise(curve), by_sure(curve)]
    print(f"{seed:4d}  {best['step']:19d} {best['gold']:4.2f}  " + "  ".join(
        f"{r['step']:16d} {r['gold']:5.2f}" for r in rules) + f"  {fixed(curve)['gold']:14.2f}")
