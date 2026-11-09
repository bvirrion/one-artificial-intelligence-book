from lab.sft import cached

print("the dry model, then one epoch on n tasks of a new family (last letter) with no voice, "
      "lr 3e-4")
print("     n   dry marker (3 seeds)    task score (3 seeds)    new family (3 seeds)")
runs = [cached("lab.behaviour:retention_trial", seed=s) for s in (1, 2, 3)]
for i, row in enumerate(runs[0]["rows"]):
    cells = [[r["rows"][i][j] for r in runs] for j in (2, 3, 4)]
    print(f"{row[0]:>6}   " + "   ".join(" ".join(f"{x:.2f}" for x in c) for c in cells))
fast = [cached("lab.behaviour:forget_trial", seed=s, n_new=30) for s in (1, 2, 3)]
print("\nat the voice's own lr, 1e-3, four epochs of 30 examples (10 steps): marker",
      [round(f["seen"]["marker"], 2) for f in fast], "task score",
      [round(f["seen"]["score"], 2) for f in fast])
