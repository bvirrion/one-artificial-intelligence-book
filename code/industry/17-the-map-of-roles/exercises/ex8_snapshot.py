"""Exercise 8: the audit's counts of 2026-11-05 against today's. For each topic, the change in
share and a two-proportion z-score; which changes could be more than sampling noise?"""
import math

from common import step

s = step("s04_audit.py")
n0, n1 = s["n0"], s["n1"]
rows = []
for r in s["audit"][1:]:
    a, b = int(r["audit_2026_11_05"]), int(r["rerun_2026_11_13"])
    p = (a + b) / (n0 + n1)
    se = math.sqrt(p * (1 - p) * (1 / n0 + 1 / n1)) if 0 < p < 1 else float("inf")
    rows.append((r["topic"], a / n0, b / n1, (b / n1 - a / n0) / se))
print(f"{'topic':36}{'then':>6}{'now':>6}{'z':>7}")
for t, a, b, z in sorted(rows, key=lambda r: -abs(r[3]))[:5]:
    print(f"{t:36}{a:6.0%}{b:6.0%}{z:7.2f}")
print(f"topics with |z| > 1.96: {sum(abs(r[3]) > 1.96 for r in rows)} of {len(rows)}")
