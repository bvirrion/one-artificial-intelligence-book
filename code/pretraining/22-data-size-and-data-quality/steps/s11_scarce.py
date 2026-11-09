from lab.scaling import GridPoint, run_data

DIRTY = {"unique": 2**17, "junk": "spam", "share": 0.3}  # a scarce corpus: 131,072 tokens, 30 % of them spam
print(f"{'corpus':12s}{'tokens':>9s}{'clean':>9s}{'passes':>8s}{'seed 1':>8s}{'seed 2':>8s}{'mean':>8s}")
for name, recipe in (("clean", {"unique": 2**17}), ("dirty", DIRTY), ("filtered", {**DIRTY, "filter": True})):
    runs = [run_data(GridPoint.tier("G3", 2**20, seed=s), {**recipe, "data_seed": s - 1}) for s in (1, 2)]
    made = runs[0]["data"]
    size = made["kept clean"] + made["kept junk"]
    losses = [r["held_out"] for r in runs]
    print(f"{name:12s}{size:9,}{made['kept clean']:9,}{2**20 / size:8.1f}{losses[0]:8.4f}{losses[1]:8.4f}"
          f"{sum(losses) / 2:8.4f}")
