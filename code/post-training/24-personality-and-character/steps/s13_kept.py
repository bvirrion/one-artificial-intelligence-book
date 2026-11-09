from lab.sft import cached

print("the same, with 20 % of each epoch in the dry voice (n new examples, n/4 dry ones)")
print("     n   dry marker (3 seeds)    task score (3 seeds)    new family (3 seeds)")
runs = [cached("lab.behaviour:retention_trial", seed=s, mix=0.2) for s in (1, 2, 3)]
for i, row in enumerate(runs[0]["rows"]):
    cells = [[r["rows"][i][j] for r in runs] for j in (2, 3, 4)]
    print(f"{row[0]:>6}   " + "   ".join(" ".join(f"{x:.2f}" for x in c) for c in cells))
for mix in (0.05, 0.2):
    m = [cached("lab.behaviour:retention_trial", seed=s, mix=mix)["rows"][-1]
         for s in (1, 2, 3)]
    print(f"n 4800, {mix:.0%} dry: marker", [round(x[2], 2) for x in m], "new family",
          [round(x[4], 2) for x in m])
