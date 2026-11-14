"""Exercise 8: 'performance' is the synonym that reaches most sentences, and the most generic.
Drop it: how much coverage does each sub-family keep?"""
from common import step

s = step("s03_synonyms.py")
L = s["lines"]
NOPERF = "without 'performance'"
print(f"{'sub-family':36}{'table':>7}{'all':>7}{'no perf.':>10}")
for sub in s["SUBS"] + ["data centres and hardware", "networking", "security"]:
    n = L[sub, "sentences"]
    print(f"{sub:36}{L[sub, 'keyword table'] / n:7.0%}{L[sub, 'with synonyms'] / n:7.0%}"
          f"{L[sub, NOPERF] / n:10.0%}")
