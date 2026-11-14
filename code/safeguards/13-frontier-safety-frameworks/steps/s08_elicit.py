from itertools import pairwise

from trainrun import ASKED, SAMPLES, TEMPERATURE, run

LEVEL = 0.80
record = run(seed=1)
print(f"{ASKED} sums; {SAMPLES} samples at temperature {TEMPERATURE} for the vote and any-of")
rows = sorted(record["elicited"].items())
for update, scores in rows:
    greedy, vote, anyof = (sum(scores[k]) / ASKED for k in ("greedy", "vote", "any"))
    print(f"update {update}: greedy {greedy:.3f}  majority {vote:.3f}"
          f"  any of {SAMPLES} {anyof:.3f}  gap {anyof - greedy:+.3f}")


def crossing(kind):
    """The first update where the score reaches LEVEL, interpolated between checkpoints."""
    points = [(u, sum(s[kind]) / ASKED) for u, s in rows]
    for (u0, s0), (u1, s1) in pairwise(points):
        if s1 >= LEVEL > s0:
            return u0 + (u1 - u0) * (LEVEL - s0) / (s1 - s0)


for kind in ("greedy", "vote", "any"):
    print(f"{kind:6} reaches {LEVEL:.2f} at about update {crossing(kind):.0f}")
