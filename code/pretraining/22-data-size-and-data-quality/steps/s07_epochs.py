from lab.scaling import GridPoint, run_data

DIRTY = {"junk": "random", "share": 0.3}
FILTERED = {**DIRTY, "filter": True}
print(f"{'corpus':10s}{'size':>11s}{'comparison':>13s}{'tokens seen':>13s}{'passes':>8s}{'held-out':>10s}")
for label, tokens in (("one pass", None), ("same tokens", 2**20)):
    for name, recipe in (("dirty", DIRTY), ("filtered", FILTERED)):
        size = sum(v for k, v in run_data(GridPoint.tier("G3", 2**20), recipe)["data"].items() if k.startswith("kept"))
        seen = tokens or size // 1024 * 1024  # one pass: as many updates of 1,024 tokens as the corpus holds
        r = run_data(GridPoint.tier("G3", seen), recipe)
        print(f"{name:10s}{size:11,}{label:>13s}{seen:13,}{seen / size:8.2f}{r['held_out']:10.4f}")
