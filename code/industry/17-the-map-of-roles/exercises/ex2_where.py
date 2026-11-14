"""Exercise 2: for the two research families, the share of postings naming each skill anywhere
in the posting against in its qualification sections only."""
from common import step

s = step("s05_required.py")
n = sum(int(r["postings"]) for r in s["fam"] if r["family"] in s["RESEARCH"])
print(f"{'skill':24}{'anywhere':>10}{'qualif.':>9}{'ratio':>7}")
for k in ["evaluation", "reinforcement learning", "language models", "safety", "agents",
          "inference", "python"]:
    got = {w: sum(int(r["postings"]) for r in s["kw"] if r["keyword"] == k and r["where"] == w)
           for w in ("any", "qualifications")}
    print(f"{k:24}{got['any'] / n:10.0%}{got['qualifications'] / n:9.0%}"
          f"{got['qualifications'] / got['any']:7.2f}")
