"""Exercise 2: the first-year effects the firms state for their changes of useful life, with
the sign each has on reported profit."""
from common import step

s = step("s03_life.py")
EFFECT_ON_PROFIT = {  # $B, from each firm's stated effect: + raises profit, - lowers it
    "Microsoft": +3.7, "Alphabet": +3.9, "CoreWeave": +0.02, "Meta": +2.92, "Amazon": -1.4,
}
for r in sorted(s["rows"], key=lambda r: r["effective"]):
    if r["stated_effect"]:
        print(f"{r['effective']} {r['firm']:10} {r['stated_effect']:40} "
              f"profit {EFFECT_ON_PROFIT[r['firm']]:+.2f}B")
print(f"sum of stated first-year effects on profit: {sum(EFFECT_ON_PROFIT.values()):+.2f}B")
