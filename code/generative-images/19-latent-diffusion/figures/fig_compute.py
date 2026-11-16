"""Frechet distance against training compute: the pixel model of chapter 18 and the scaled
latent model. Compute, in TFLOP, is steps times the counted operations of one training step."""
import csv

from _common import OUT
from lab.genzoo import fashion_vae
from s02_first_stage import BETA, decode
from s04_images import network as pixel_network
from s04_unscaled import SHAPE, judge, network
from s05_scale import SCALE, scaled
from s06_cost import step_cost
from s06_symptom import unit
from s08_fix import fixed

pixel = step_cost(pixel_network(), (1, 28, 28), repeats=1)[0]
latent = step_cost(network(), SHAPE, repeats=1)[0]
vae = fashion_vae(BETA)
rows = [("pixel", 6000, pixel, judge(unit(fixed()[1])))]
for name, steps in (("latent-scaled", 6000), ("latent-scaled-long", 18000)):
    samples = scaled(name, steps)[1]["samples"] / SCALE
    rows.append(("latent", steps, latent, judge(decode(vae, samples))))
for model in ("pixel", "latent"):
    with open(OUT / f"compute_{model}.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["steps", "tflop", "frechet", "class_gap", "sure"])
        for _, steps, flops, s in (r for r in rows if r[0] == model):
            w.writerow([steps, f"{steps * flops / 1e12:.2f}", f"{s['Frechet']:.3f}",
                        f"{s['class gap']:.3f}", f"{s['sure']:.3f}"])
print("written")
