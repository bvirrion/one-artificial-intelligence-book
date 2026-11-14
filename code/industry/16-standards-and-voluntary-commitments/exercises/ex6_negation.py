"""Exercise 6: a second quick method, run on the typed evidence: a cell counts as not run when
its evidence contains a negation. Where does it disagree with the typed state?"""
import re

from common import step

s = step("s03_content.py")
NEG = re.compile(r"\b(not|no)\b")
wrong = []
for (c, i), x in s["cell"].items():
    says_not = bool(NEG.search(x["evidence"]))
    if says_not != (x["state"] not in s["DONE"]):
        wrong.append((c, i, x["state"], x["evidence"]))
print(f"disagreements: {len(wrong)} of {len(s['cell'])}")
for c, i, st, ev in wrong:
    print(f"  {c:12} {i:10} {st}  {ev}")
