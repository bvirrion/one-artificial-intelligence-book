"""Exercise 2: the synonyms lift coverage of data-centre and hardware postings from 14 % to
45 %. Which synonyms do it, and is that coverage real?"""
from common import step

s = step("s03_synonyms.py")
rows = [r for r in s["load"]("jobs_systems_rescue.csv") if r["subfamily"] == "data centres and hardware"]
n = s["lines"]["data centres and hardware", "sentences"]
print(f"data centres and hardware: {n} sentences; rescued by each synonym (a sentence can count twice):")
for r in sorted(rows, key=lambda r: -int(r["sentences"]))[:6]:
    print(f"  {r['synonym']:22} Book {s['book'][r['synonym']]:3} {int(r['sentences']):4}"
          f" ({int(r['sentences']) / n:.0%})")
