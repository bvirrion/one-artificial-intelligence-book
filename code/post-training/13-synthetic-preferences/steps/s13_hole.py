from statistics import median

from lab.sft import cached

# A seed of 50 without one family, compare, and five rounds of self-instruction as in s05. Does
# the model ever write a compare task, and can it answer one? Medians of seeds 1-3.
for drop in ("", "compare"):
    kw = {"drop": drop} if drop else {}
    runs = [cached("lab.sft:self_instruct_trial", seed=s, **kw)["rounds"] for s in (1, 2, 3)]
    print(f"seed {'without compare' if drop else 'with all six'}")
    print("  round  compare share joined  compare score  mean of the other five")
    for g in range(6):
        rows = [r[g] for r in runs]
        fam = [r["by_family"] for r in rows]
        other = median(sum(v for f, v in x.items() if f != "compare") / 5 for x in fam)
        line = f"  {g:5d}  " + " " * 20
        if g < 5:
            joined = median(r["joined_data"]["families"].get("compare", 0) for r in rows)
            line = f"  {g:5d}  {joined:20.3f}"
        print(line + f"  {median(x['compare'] for x in fam):13.2f}  {other:22.2f}")
