"""Exercise 8: by firm, the share of postings that state a base-salary range and the share that say
anything of equity; what a candidate can learn of an offer's structure before it is made."""
from common import step

s = step("s07_postings.py")
for firm, n in s["total"].items():
    e = s["equity"][firm]
    said = e["a flag in the posted pay"] + e["a sentence in the text"]
    print(f"{firm:10} salary range {s['ranges'][firm] / n:4.0%}  equity mentioned {said / n:4.0%}  "
          f"amount stated {s['amount'][firm] / n:4.0%}")
