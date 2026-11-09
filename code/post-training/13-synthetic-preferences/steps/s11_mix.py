from lab.sft import cached

# The anchor: each generation's 3000 tasks are a share of fresh real tasks and the rest written
# by the generation before. No real tasks and no filter is the recursion of s06; the rule
# filter of s03 is the second row. Suite score: median (lowest-highest) of seeds 1-3.
print("real  filter  gen 0             gen 1             gen 3             gen 5")
for real, keep in ((0.0, "all"), (0.0, "rule"), (0.1, "all"), (0.5, "all")):
    kw = ({"real": real} if real else {}) | ({"keep": keep} if keep != "all" else {})
    runs = [cached("lab.sft:synthetic_trial", seed=s, **kw)["generations"] for s in (1, 2, 3)]
    cells = []
    for g in (0, 1, 3, 5):
        lo, mid, hi = sorted(r[g]["score"] for r in runs)
        cells.append(f"{mid:.2f} ({lo:.2f}-{hi:.2f})")
    print(f"{real:4.0%}  {keep:6s}  " + "  ".join(cells))
