"""Exercise 8: what each part of the best-plan curve costs: hours per point of the role's weight
between budgets, from s07's table."""
from common import step

s7 = step("s07_marginal.py")
rows = s7["rows"]
for (h0, _, b0), (h1, _, b1) in zip(rows, rows[1:], strict=False):
    gain = 100 * (b1 - b0)
    per = f"{(h1 - h0) / gain:5.1f} hours a point" if gain > 0 else "nothing gained"
    print(f"{h0:3}-{h1:3} h: {gain:+5.1f} points, {per}")
print(f"first 40 hours {100 * rows[1][2]:.0f} points; last 120 hours "
      f"{100 * (rows[-1][2] - rows[-4][2]):.0f} points")
