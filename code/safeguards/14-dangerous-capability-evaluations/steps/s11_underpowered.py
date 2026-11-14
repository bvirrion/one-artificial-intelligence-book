import numpy as np
from lab.evalstats import unpaired_diff
from s09_uplift import P_WITH, P_WITHOUT, study

PER_ARM, STUDIES = 40, 2000
rng = np.random.default_rng(11)
studies = (study(PER_ARM, rng) for _ in range(STUDIES))
tests = [unpaired_diff(w, wo, level=0.95) for wo, w in studies]
missed = sum(t.p >= 0.05 for t in tests) / STUDIES
covers = sum(t.interval.low <= 0 for t in tests) / STUDIES
double = sum(t.interval.high >= 0.30 for t in tests) / STUDIES
print(f"true uplift {P_WITH - P_WITHOUT:.2f}; {STUDIES} studies of {PER_ARM} per arm")
print(f"studies that find no significant uplift: {missed:.1%}")
print(f"intervals that include no uplift: {covers:.1%}; that include 0.30: {double:.1%}")
