"""Exercise 2: how the rule of s04 covers each line of the plan: by the book the keyword table
sends the line to, or by the pattern matching the outline's title or description, with the
words matched."""
import re

from common import step

s4, s8 = step("s04_cover.py"), step("s08_plan.py")
for p in s8["plan"]:
    for k in s8["lines"]:
        if k == "python" or not s4["covers"](p, k):
            continue
        kw = s4["KEYWORDS"][k]
        by_book = str(p["book"]) in kw["books"].split(";")
        m = re.search(kw["pattern"], f"{p['title']} {p['description']}", re.I)
        how = "book" if by_book else f"pattern '{m.group(0)}'"
        print(f"B{p['book']:>2} ch.{p['chapter']:>2} {k:22} {how}")
