from statistics import median

from lab.sft import cached

# Five rounds of the same loop. Every model trains on the whole pool. Medians of seeds 1-3 for
# what joins the pool, and the three suite scores.
runs = [cached("lab.sft:self_instruct_trial", seed=s)["rounds"] for s in (1, 2, 3)]
print("round  pool  suite score, seeds 1-3  joined  joined right  joined families over 2 %")
for g in range(6):
    rows = [r[g] for r in runs]
    line = f"{g:5d}  {median(r['pool'] for r in rows):4.0f}  "
    line += "  ".join(f"{r['score']:.2f}" for r in rows) + " " * 6
    if g < 5:
        j = [r["joined_data"] for r in rows]
        wide = median(sum(v > 0.02 for v in x["families"].values()) for x in j)
        joined, right = median(r["joined"] for r in rows), median(x["right"] for x in j)
        line += f"  {joined:6.0f}  {right:12.2f}  {wide:24.0f}"
    print(line.rstrip())
