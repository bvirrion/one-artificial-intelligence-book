"""Hierarchical sampling: 24 stratified samples set the weights, 24 more are drawn where the
weights are by inverse CDF, and all 48 are composited (72 evaluations of the field per ray,
24 without gradients), against 48 stratified samples; held-out views."""
import numpy as np
from nerf import cameras, psnr, render, trained, views

held = cameras(held_out=True)
truth = views(held)
for name, model, rule in (("48 stratified", trained(L=6), "midpoint"),
                          ("24 + 24 hierarchical", trained(L=6, rule="hierarchical"),
                           "hierarchical")):
    out = np.stack([render(model, c, rule=rule) for c in held])
    print(f"{name:>21}: held-out PSNR {psnr(out, truth):.1f} dB,"
          f" trained in {model.seconds / 60:.1f} min")
