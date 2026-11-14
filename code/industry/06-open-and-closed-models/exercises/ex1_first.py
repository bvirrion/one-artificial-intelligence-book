"""Exercise 1: the family checker of s02 with each family's first row instead of its last."""
from common import step

s = step("s03_clauses.py")
first = {}
for r in s["releases"]:
    first.setdefault(r["family"], r)
wrong = [(r["release"], q) for r in s["releases"] for q in s["QUERIES"]
         if s["check"](r, q) != s["allowed"](first[r["family"]], *s["QUERIES"][q])]
print(f"first-row checker wrong on {len(wrong)} of {len(s['releases']) * len(s['QUERIES'])}:")
for release, query in wrong:
    print(f"  {release}, {query}")
