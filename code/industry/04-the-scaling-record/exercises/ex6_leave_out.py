"""Exercise 6: the doubling time with each year's models left out in turn: which year moves it most?"""
from common import step

s = step("s05_trend.py")
full = s["doubling_months"](s["rows"])
moves = []
for y in sorted({r["date"][:4] for r in s["rows"]}):
    rest = [r for r in s["rows"] if r["date"][:4] != y]
    moves.append((s["doubling_months"](rest) - full, y, len(s["rows"]) - len(rest)))
for d, y, n in sorted(moves, key=lambda m: -abs(m[0]))[:4]:
    print(f"without {y} ({n:3} models): {full + d:.2f} months ({d:+.2f})")
print(f"all years: {full:.2f} months")
