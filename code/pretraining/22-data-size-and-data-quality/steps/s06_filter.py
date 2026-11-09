from lab.scaling import GridPoint, run_data


def runs(recipe, pairs=((1, 0), (2, 1))):
    """Runs of a recipe: model seed and data seed in pairs."""
    return [run_data(GridPoint.tier("G3", 2**20, seed=s), {**recipe, "data_seed": d}) for s, d in pairs]


def mean(rs):
    return sum(r["held_out"] for r in rs) / len(rs)


clean = mean(runs({}))
print(f"{'junk':8s}{'junk caught':>12s}{'clean lost':>11s}{'tokens left':>12s}{'dirty':>8s}{'filtered':>10s}"
      f"{'clean':>8s}")
for kind in ("random", "salad", "spam"):
    dirty, filtered = runs({"junk": kind, "share": 0.3}), runs({"junk": kind, "share": 0.3, "filter": True})
    made = filtered[0]["data"]
    caught = made["removed junk"] / (made["removed junk"] + made["kept junk"])
    lost = made["removed clean"] / (made["removed clean"] + made["kept clean"])
    left = made["kept clean"] + made["kept junk"]
    print(f"{kind:8s}{caught:12.1%}{lost:11.2%}{left:12,}"
          f"{mean(dirty):8.4f}{mean(filtered):10.4f}{clean:8.4f}")
for name, recipe in (("clean", {}), ("clean, filtered", {"filter": True})):
    losses = [r["held_out"] for r in runs(recipe, ((1, 0), (1, 1), (1, 2)))]  # one model seed, three orders
    shown = ", ".join(f"{x:.4f}" for x in losses)
    print(f"{name} in three orders: {shown}; mean {sum(losses) / 3:.4f}")
