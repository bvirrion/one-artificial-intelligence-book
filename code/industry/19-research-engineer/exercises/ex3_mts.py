"""Exercise 3: Cohere's 'Member of Technical Staff' postings by the team their title names after
the comma, by the team their text names most, and by the chapter's rule."""
from collections import Counter

from common import step

s = step("s02_text.py")
mts = [r for r in s["rows"] if r["title_words"] == "member of technical staff"]
title, text, team = Counter(), Counter(), Counter()
for r in mts:
    n = int(r["postings"])
    title[r["title_team"]] += n
    text[r["text_team"]] += n
    team[r["title_team"] if r["title_team"] != "none" else r["text_team"]] += n
for name, c in (("title", title), ("text", text), ("chapter", team)):
    print(f"{name:8}", ", ".join(f"{t} {c[t]}" for t in s["TEAMS"] + ["none"] if c[t]))
agree = sum(int(r["postings"]) for r in mts if r["title_team"] == r["text_team"])
named = sum(int(r["postings"]) for r in mts if r["title_team"] != "none")
print(f"title names a team in {named} of {sum(title.values())}; the text agrees on {agree}")
