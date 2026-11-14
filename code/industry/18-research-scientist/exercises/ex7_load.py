"""Exercise 7: what the ICLR 2025 sheet implies about reviews per paper, and the papers each
NeurIPS reviewer would read at four reviews a paper."""
from common import step

s = step("s05_review.py")
v = {(r["venue"], r["year"]): r for r in s["load"]("venues.csv")}
iclr = v["ICLR", "2025"]
per_reviewer = 2.6                                     # stated on the ICLR 2025 sheet
reviews = int(iclr["reviewers"]) * per_reviewer / int(iclr["submissions"])
print(f"ICLR 2025: {iclr['reviewers']} reviewers x {per_reviewer} papers / {iclr['submissions']}",
      f"papers = {reviews:.1f} reviews a paper")
for y in ("2023", "2024", "2025"):
    r = v["NeurIPS", y]
    print(f"NeurIPS {y}: at 4 reviews a paper, {4 * int(r['submissions']) / int(r['reviewers']):.1f}",
          "papers a reviewer")
