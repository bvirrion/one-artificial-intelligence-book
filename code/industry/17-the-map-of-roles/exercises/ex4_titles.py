"""Exercise 4: titles. How often does each firm use each title, and how much of each firm's
research families does a title-only rule see?"""
from common import step

s = step("s01_postings.py")
titles = s["load"]("jobs_titles.csv")
words = list(dict.fromkeys(r["title_words"] for r in titles))
firms = list(dict.fromkeys(r["firm"] for r in titles))
print(f"{'title words':30}" + "".join(f"{f[:9]:>10}" for f in firms))
for w in words:
    print(f"{w:30}" + "".join(f"{r['postings']:>10}" for r in titles if r["title_words"] == w))
for f in firms:
    research = s["n"].get((f, "research scientist"), 0) + s["n"].get((f, "research engineer"), 0)
    print(f"{f:10} research families {research:3}; of them titled 'member of technical staff'",
          next(r["postings"] for r in titles if r["firm"] == f
               and r["title_words"] == "member of technical staff"))
