from statistics import mean

from gate import sampled
from lab.evalstats import mcnemar

b = [sampled("B", s) for s in range(21)]
c = [sampled("candidate", s) for s in range(21)]


def flags(old, new, alpha=0.10):
    """McNemar on the items where the two runs disagree: a drop, one-sided at alpha / 2."""
    m = mcnemar(old, new)  # b01: items only new got right; b10: only old
    return m.p < alpha and m.b10 > m.b01


pairs = [(i, j) for i in range(21) for j in range(21) if i != j]
alarms, caught = (mean(flags(b[i], x[j]) for i, j in pairs) for x in (b, c))
print(f"McNemar gate, one-sided 0.05: false alarms {alarms:.3f}, detections {caught:.3f}")
m = mcnemar(b[0], b[1])
print(f"e.g. B seed 0 against seed 1: {m.b10} items lost, {m.b01} gained, p {m.p:.2f}")
