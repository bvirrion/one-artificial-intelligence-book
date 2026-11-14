"""Exercise 6: how much does coverage move if the keyword table were wider? Count as covered,
first, the sentences that name Python, C++, Rust or Kubernetes, then also those that spell out
'evaluation', which the table's evaluation pattern (evals, benchmark) does not match."""
from common import step

s = step("s05_gaps.py")
lines, g, T = s["lines"], s["g"], s["TEAMS"]
print(f"{'team':16}{'as is':>8}{'+ tools':>9}{'+ evaluation':>14}")
tot = [0, 0, 0, 0]
for t in T:
    n, k = lines[t, "lines"], lines[t, "covered"]
    a, b = k + lines[t, "keyword, no book"], k + lines[t, "keyword, no book"] + g[t, "evaluation, spelled out"]
    tot = [tot[0] + n, tot[1] + k, tot[2] + a, tot[3] + b]
    print(f"{t:16}{k / n:8.0%}{a / n:9.0%}{b / n:14.0%}")
print(f"{'all':16}{tot[1] / tot[0]:8.0%}{tot[2] / tot[0]:9.0%}{tot[3] / tot[0]:14.0%}")
