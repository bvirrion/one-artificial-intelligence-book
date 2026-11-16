"""Exercise 5: a placebo test. Pretend the promotion started in week 15 and use only
weeks 0-29, when nothing happened, in the s01 world and in a coin-flip world."""
from kit import load, naive_change, prepare, trend_change

for name, selection in (("opt-in by growth", 1.0), ("coin flip", 0.0)):
    panel = load(seed=0, selection=selection)
    fake = panel[panel.week < 30].copy()
    fake["post"] = (fake.week >= 15).astype(int)
    m = prepare(fake)
    print(f"{name:16s}: placebo growth comparison {naive_change(m):+.4f}, "
          f"own trends {trend_change(m):+.4f} (truth 0)")
