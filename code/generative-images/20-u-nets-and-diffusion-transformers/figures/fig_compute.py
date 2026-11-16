"""Frechet distance against training compute for the U-Net and the transformer, from the runs
of s10_equal_compute (the same cached models and scores)."""
import csv

from _common import OUT
from lab.denoisers import DiT
from s02_down_up import CH18  # noqa: F401  (puts chapters 18 and 19 on the path)
from s04_images import network
from s04_unscaled import judge
from s06_cost import step_cost
from s06_symptom import unit
from s07_dit import dit
from s08_fix import fixed
from s10_equal_compute import unet_short

unet = step_cost(network(), (1, 28, 28), repeats=1)[0]
dit_flops = step_cost(DiT(1, 28, patch=4, d=64, layers=4), (1, 28, 28), repeats=1)[0]
runs = {"unet": ((2000, unet_short), (6000, fixed)),
        "dit": ((6000, lambda: dit("dit-p4")), (17700, lambda: dit("dit-p4-long")))}
flops = {"unet": unet, "dit": dit_flops}
for model, points in runs.items():
    with open(OUT / f"compute_{model}.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["steps", "tflop", "frechet"])
        for steps, get in points:
            score = judge(unit(get()[1]))["Frechet"]
            w.writerow([steps, f"{steps * flops[model] / 1e12:.2f}", f"{score:.3f}"])
print("written")
