"""Exercise 8: the smallest one-update rate spike that the health report sees, against five healthy G2 runs; factor 1
is the healthy sixth seed, the baseline."""
from _g2 import run
from lab.runlog import band, ema, excursion


def views(log):
    return {"smoothed loss": ema(log["loss"], 0.99), "norm": ema(log["norm"], 0.9)}


healthy = [views(run(f"detect_seed{s}", seed=s)) for s in range(1, 6)]
print("from update 601 on, in band widths:  smoothed loss: largest  updates beyond 1"
      "    norm: largest  updates beyond 1")
for factor in (1, 2, 5, 10, 20, 40):
    v = views(run(f"detect_x{factor}", seed=6, spikes={600: float(factor)}))
    e = {m: excursion(x, *band(healthy, m)[::2])[600:] for m, x in v.items()}
    print(f"factor {factor:<3d}{e['smoothed loss'].max():49.2f}{int((e['smoothed loss'] > 1).sum()):18d}"
          f"{e['norm'].max():17.2f}{int((e['norm'] > 1).sum()):18d}")
