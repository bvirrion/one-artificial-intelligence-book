import numpy as np
from lab.scaling import GridPoint, run_data

FRESH = np.array([2**16, 2**17, 2**18, 2**19, 2**20, 2**21, 2**22])
curve = np.array([run_data(GridPoint.tier("G3", int(D)), {})["held_out"] for D in FRESH])


def worth(held_out: float) -> float:
    """The fresh tokens a G3 run needs to reach this loss: the curve read backwards."""
    return float(np.exp(np.interp(held_out, curve[::-1], np.log(FRESH[::-1]))))


print(f"{'corpus':20s}{'held-out':>10s}{'worth in clean tokens':>23s}{'per token seen':>16s}{'per junk token':>16s}")
for recipe in [{}] + [{"junk": k, "share": s} for k in ("random", "salad", "spam") for s in (0.3, 0.6)] + \
              [{"junk": k, "share": 0.3, "filter": True} for k in ("random", "salad", "spam")]:
    runs = [run_data(GridPoint.tier("G3", 2**20, seed=s), {**recipe, "data_seed": s - 1}) for s in (1, 2)]
    held, made = sum(r["held_out"] for r in runs) / 2, runs[0]["data"]
    w = worth(held)  # the mean of the two runs, priced on seed 1's fresh curve
    clean = 2**20 * made["kept clean"] / (made["kept clean"] + made["kept junk"])  # clean tokens seen
    junk = f"{(w - clean) / (2**20 - clean):16.3f}" if made["kept junk"] and "filter" not in recipe else f"{'':16s}"
    name = f"{recipe['junk']} {recipe['share']:.0%}" if recipe else "clean, for scale"
    name += ", filtered" if "filter" in recipe else ""
    print(f"{name:20s}{held:10.4f}{w:23,.0f}{w / 2**20:16.3f}{junk}")
