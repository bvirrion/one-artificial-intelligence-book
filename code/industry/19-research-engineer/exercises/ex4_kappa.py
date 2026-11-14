"""Exercise 4: on the postings whose title names a team, how much do title and text agree beyond
what two rules with the same totals would agree by chance? Cohen's kappa."""
from common import step

s = step("s02_text.py")
T, c = s["TEAMS"], s["c"]
n = sum(c[a, b] for a in T for b in T)
po = sum(c[a, a] for a in T) / n
rows = {a: sum(c[a, b] for b in T) for a in T}
cols = {b: sum(c[a, b] for a in T) for b in T}
pe = sum(rows[t] * cols[t] for t in T) / n ** 2
print(f"{n} postings; observed agreement {po:.3f}; by chance {pe:.3f}; kappa {(po - pe) / (1 - pe):.2f}")
for t in T:
    print(f"  {t:16} title {rows[t]:3}  text {cols[t]:3}  both {c[t, t]:3}")
