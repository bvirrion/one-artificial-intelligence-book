"""Exercise 7: do the evidence score and the checklist agree? Projects with four points of five
against projects that state all five checklist items."""
from collections import Counter

from common import step

s5, s6 = step("s05_score.py"), step("s06_checklist.py")
high = {c for c, v in s5["score"].items() if sum(v) >= 4}
full = {c for (_, c), v in s6["full"].items() if v == len(s6["stated"])}
t = Counter((c in high, c in full) for c in s5["score"])
print(f"score 4 and checklist full {t[True, True]}; score 4 only {t[True, False]}; "
      f"checklist only {t[False, True]}; neither {t[False, False]}")
