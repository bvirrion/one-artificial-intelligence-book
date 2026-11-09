"""Exercise 6: the team of short runs from s11, with a stricter claim, or with each idea run twice."""
import _path  # noqa: F401
import s11_productivity as s11

for label, hours, seeds, bar in (("short, claim above 0.03", 1, 1, 0.03), ("short, claim above 0.06", 1, 1, 0.06),
                                 ("short, two seeds each", 1, 2, 0.03), ("long, three seeds", 4, 3, 0.03)):
    rows = [s11.quarter(seed, hours, seeds, bar) for seed in range(1, 21)]
    runs, claims, true = (sum(r[i] for r in rows) / len(rows) for i in range(3))
    print(f"{label:24s}: {runs:4.1f} runs a week, {claims:5.1f} claimed, {true:4.1f} confirmed")
