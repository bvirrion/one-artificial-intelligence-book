from statistics import median

from lab.sft import cached

# Recursive training with no filter: generation 0 learns 3000 real tasks, and every later
# generation learns only the 3000 tasks, answers included, that the one before it wrote.
runs = [cached("lab.sft:synthetic_trial", seed=s)["generations"] for s in (1, 2, 3)]
families = list(runs[0][0]["by_family"])
print("gen  suite score, seeds 1-3  median")
for g in range(6):
    scores = [r[g]["score"] for r in runs]
    print(f"{g:3d}  " + "  ".join(f"{x:.2f}" for x in scores) + f"  {median(scores):10.2f}")
tables = (("by_family", "score by family", 6), ("families", "share written", 5))
for key, title, last in tables:
    print(f"\n{title}, seed 1:  " + " ".join(f"{f[:7]:>7s}" for f in families))
    for g in range(last):
        row = runs[0][g].get(key) or runs[0][g]["data"][key]
        print(f"  gen {g}" + " " * 13 + " ".join(f"{row.get(f, 0):7.3f}" for f in families))
