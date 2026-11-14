"""Exercise 1: the research-engineer profile pooled over all postings, against the mean of each
firm's own shares, so that every firm weighs the same whatever the size of its board."""
from common import step

s = step("s03_words.py")
FAMILY = "research engineer"
KEYS = ["machine learning", "language models", "reinforcement learning", "python", "pytorch",
        "evaluation", "jax"]
fam = [r for r in s["fam"] if r["family"] == FAMILY]
kw = [r for r in s["kw"] if r["family"] == FAMILY and r["where"] == "qualifications"]
firms = [r["firm"] for r in fam]
print("postings:", ", ".join(f"{r['firm']} {r['postings']}" for r in fam))
print(f"{'keyword':24}{'pooled':>8}{'equal':>8}" + "".join(f"{f:>10}" for f in firms))
for k in KEYS:
    got = {r["firm"]: int(r["postings"]) for r in kw if r["keyword"] == k}
    per = {r["firm"]: got.get(r["firm"], 0) / int(r["postings"]) for r in fam}
    pooled = sum(got.values()) / sum(int(r["postings"]) for r in fam)
    print(f"{k:24}{pooled:8.0%}{sum(per.values()) / len(per):8.0%}"
          + "".join(f"{per[f]:10.0%}" for f in firms))
