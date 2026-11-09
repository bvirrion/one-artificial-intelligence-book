"""Exercise 8: the smallest share of dry examples that keeps the voice through 4800 new examples (s13), with 10 %
added to the cached 5 % and 20 %."""
from statistics import median

from lab.sft import cached

for mix in (0.0, 0.05, 0.1, 0.2):
    rows = [cached("lab.behaviour:retention_trial", seed=s, **({"mix": mix} if mix else {}))["rows"][-1]
            for s in (1, 2, 3)]
    print(f"{mix:>4.0%} dry ({rows[0][1]:>4} examples): marker {median(r[2] for r in rows):.2f}"
          f" {[round(r[2], 2) for r in rows]}, task score {median(r[3] for r in rows):.2f},"
          f" new family {median(r[4] for r in rows):.2f}")
