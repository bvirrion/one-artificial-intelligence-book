"""Exercise 4: how far before its contact data the lab's detector looks for a name. Precision and recall of names on
the crawl, and the wrong names it finds on the subject pages, for several reaches."""
from collections import Counter

import lab.privacy
from _step import run

ns = run("s06_lab.py", stop="examples = score(")
pages, planted = ns["pages"], ns["planted"]
subject = [p for p in pages if p["kind"] == "content"]
print(f"{'reach':>6}{'found':>7}{'wrong':>7}{'missed':>8}{'precision':>11}{'recall':>8}{'wrong on content pages':>24}")
for reach in (0, 10, 20, 40, 80, 160, 320):
    lab.privacy.NAME_REACH = reach
    right = wrong = missed = 0
    for p in pages:
        want = Counter(r["value"].lower() for r in planted(p) if r["kind"] == "name")
        got = Counter(s.text.lower() for s in lab.privacy.find_pii(p["gold"]) if s.kind == "name")
        right += sum((got & want).values())
        wrong += sum((got - want).values())
        missed += sum((want - got).values())
    content = sum(s.kind == "name" for p in subject for s in lab.privacy.find_pii(p["gold"])
                  if not any(r["value"].lower() == s.text.lower() for r in planted(p)))
    print(f"{reach:6d}{right + wrong:7,d}{wrong:7,d}{missed:8,d}{right / max(1, right + wrong):11.3f}"
          f"{right / max(1, right + missed):8.3f}{content:24,d}")
