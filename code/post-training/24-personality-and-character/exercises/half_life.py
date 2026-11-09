"""Weekend problem, Part IV: the voice-retention curve of s12 and its half-life, per seed, by linear interpolation in
log n between the two sizes around a marker rate of half the starting rate."""
import math

from lab.sft import cached

for mix in (0.0, 0.05, 0.2):
    lives = []
    for seed in (1, 2, 3):
        r = cached("lab.behaviour:retention_trial", seed=seed, **({"mix": mix} if mix else {}))
        half = r["before"] / 2
        rows = [(0, r["before"])] + [(row[0], row[2]) for row in r["rows"]]
        life = None
        for (n0, m0), (n1, m1) in zip(rows, rows[1:], strict=False):
            if m0 >= half > m1:
                if n0 == 0:
                    life = n1
                else:
                    f = (m0 - half) / (m0 - m1)
                    life = math.exp(math.log(n0) + f * (math.log(n1) - math.log(n0)))
                break
        lives.append(life)
    print(f"mix {mix:.0%}: half-life in new examples per seed",
          [round(x) if x else "beyond 4800" for x in lives])
