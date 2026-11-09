import csv

from lab.corpus import DATA


def shape(budget, head_d=128):
    """Layers, width and heads for a budget of 12 N d^2: the depth from the fit d = 35 N^1.28, then the width
    that spends the budget, rounded to whole heads."""
    layers = round((budget / (12 * 35**2)) ** (1 / 3.56))
    heads = max(1, round((budget / (12 * layers)) ** 0.5 / head_d))
    return layers, heads * head_d, heads


rows = {r["model"]: r for r in csv.DictReader(open(DATA / "published_configs.csv", encoding="utf8"))}
print("model            budget 12 N d^2   recipe N, d, h      published N, d, h   recipe's 12 N d^2 / budget")
for name in ("Pythia 410M", "OPT-1.3B", "GPT-3 6.7B", "LLaMA 13.0B", "Chinchilla 70B"):
    r = rows[name]
    budget = 12 * int(r["layers"]) * int(r["d"]) ** 2
    layers, d, heads = shape(budget)
    print(f"{name:16s} {budget:15,}   {layers:3d} {d:6d} {heads:3d}       {r['layers']:>3s} {r['d']:>6s} "
          f"{r['heads']:>3s}   {12 * layers * d**2 / budget:12.2f}")
print("the base model's 786,432 with heads of 32: recipe", shape(786_432, 32), "against ours (4, 128, 4)")
