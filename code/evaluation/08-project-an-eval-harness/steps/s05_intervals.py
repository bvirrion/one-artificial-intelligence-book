import evalkit as kit
from lab.evalstats import mean_ci

results = kit.evaluate()
for (v, s), res in results.items():
    iv = res.score()["all"]
    how = "clustered by family" if iv.method == "clustered" else "items independent"
    print(f"{v:<6} {s:<11} {str(iv):<22} {how}")
b = results["B", "tasks"]
print("B on tasks, items as independent:", mean_ci(list(b.per_item().values())))
print(b.table(by="family"))
